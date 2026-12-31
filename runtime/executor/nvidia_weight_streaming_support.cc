// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/executor/nvidia_weight_streaming_support.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_weight_streaming_options.h"  // from @litert
#include "weight_loader/streaming/stream_packing.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/logging.h"
#include "runtime/util/status_macros.h"
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

// The settings of the process, by model path.
struct SettingsTable {
  absl::Mutex mutex;
  absl::flat_hash_map<std::string, WeightStreamingSettings> settings
      ABSL_GUARDED_BY(mutex);
};

SettingsTable& GetSettingsTable() {
  static absl::NoDestructor<SettingsTable> table;
  return *table;
}

// The key of the model of `executor_settings` in the table.
std::string ModelPath(const LlmExecutorSettings& executor_settings) {
  const auto path = executor_settings.GetModelAssets().GetPath();
  return path.ok() ? std::string(*path) : std::string();
}

struct ExternalBufferGroup {
  std::string name;
  bool has_streamed_buffers = false;
};

// Keep the original indices, including unnamed groups, because ExternalBuffer
// refers to its group by index.
absl::StatusOr<std::vector<ExternalBufferGroup>> GetExternalBufferGroups(
    absl::string_view model_buffer) {
  std::vector<ExternalBufferGroup> groups;
  const tflite::Model* model = tflite::GetModel(model_buffer.data());
  if (model == nullptr) {
    return groups;
  }
  if (model->external_buffer_groups() != nullptr) {
    groups.reserve(model->external_buffer_groups()->size());
    for (const auto* group : *model->external_buffer_groups()) {
      groups.emplace_back();
      if (group != nullptr && group->name() != nullptr) {
        groups.back().name = group->name()->str();
      }
    }
  }
  if (model->external_buffers() == nullptr) {
    return groups;
  }
  for (const auto* buffer : *model->external_buffers()) {
    if (buffer == nullptr) {
      continue;
    }
    const uint32_t index = buffer->group();
    const auto* packing = buffer->packing();
    if (packing != nullptr &&
        weight_loader::streaming::IsStreamedPacking(packing->c_str())) {
      if (index >= groups.size() || groups[index].name.empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Streamed external buffer ", buffer->id(),
            " has no named external buffer group at index ", index, "."));
      }
      groups[index].has_streamed_buffers = true;
    }
  }
  return groups;
}

// Checks that every external buffer group of the prefill-decode model that
// holds streamed buffers has a source: a sidecar bank of its name in the weight
// streaming options, or a TFLiteWeights section of the container. LiteRT reads
// the streamed buffers of a group from its bank when it has one, and from the
// section that SetExternalWeightOptions() attaches otherwise.
absl::Status CheckStreamedGroups(ModelResources& resources,
                                 litert::Options& compilation_options) {
  // A resource format that does not expose its model buffers has no groups to
  // check.
  const auto model_buffer = resources.GetTFLiteModelBuffer(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  if (!model_buffer.ok()) {
    if (absl::IsNotFound(model_buffer.status()) ||
        absl::IsUnimplemented(model_buffer.status())) {
      return absl::OkStatus();
    }
    return model_buffer.status();
  }
  ABSL_ASSIGN_OR_RETURN(const std::vector<ExternalBufferGroup> groups,
                        GetExternalBufferGroups(*model_buffer));
  if (!absl::c_any_of(groups, [](const ExternalBufferGroup& group) {
        return group.has_streamed_buffers;
      })) {
    return absl::OkStatus();
  }

  // GetOptions creates an option on first use. A model with streamed weights
  // gets one whether or not it has settings: the options are part of the key
  // of the compiled model's cache. A model without streamed weights gets none.
  LITERT_ASSIGN_OR_RETURN(
      auto& streaming,
      compilation_options.GetOptions<litert::WeightStreamingOptions>());
  LITERT_ASSIGN_OR_RETURN(const auto banks, streaming.GetBanks());

  const std::string model_type_str =
      TfLiteModelTypeToWireString(proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  for (const auto& group : groups) {
    const std::string& group_name = group.name;
    if (!group.has_streamed_buffers ||
        absl::c_any_of(banks, [&](const auto& bank) {
          return bank.group_name == group_name;
        })) {
      continue;
    }
    // The section of the group, as GetExternalWeightResources() resolves it.
    absl::StatusOr<std::pair<size_t, size_t>> section_offset =
        absl::NotFoundError("Unsupported external buffer group");
    absl::string_view other_model_type = group_name;
    if (group_name == kModelWeightGroupName) {
      section_offset = resources.GetWeightsSectionOffset(
          proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
    } else if (absl::ConsumePrefix(&other_model_type, kModelWeightGroupName) &&
               absl::ConsumePrefix(&other_model_type,
                                   kWeightGroupModelTypeSeparator)) {
      section_offset = resources.GetWeightsSectionOffset(other_model_type);
    }
    if (section_offset.ok()) {
      continue;
    }
    if (!absl::IsNotFound(section_offset.status()) &&
        !absl::IsUnimplemented(section_offset.status())) {
      return section_offset.status();
    }
    return absl::NotFoundError(absl::StrCat(
        "Model ", model_type_str,
        " references streamed external buffer "
        "group '",
        group_name,
        "' with no sidecar bank or matching TFLiteWeights section."));
  }
  return absl::OkStatus();
}

}  // namespace

std::ostream& operator<<(std::ostream& os,
                         const WeightStreamingSettings& settings) {
  os << "device_cache_bytes: " << settings.device_cache_bytes << "\n";
  os << "host_staging_bytes: " << settings.host_staging_bytes << "\n";
  os << "io_threads: " << settings.io_threads << "\n";
  if (settings.direct_io.has_value()) {
    switch (*settings.direct_io) {
      case WeightStreamingSettings::DirectIo::kAuto:
        os << "direct_io: auto\n";
        break;
      case WeightStreamingSettings::DirectIo::kRequired:
        os << "direct_io: required\n";
        break;
      case WeightStreamingSettings::DirectIo::kOff:
        os << "direct_io: off\n";
        break;
    }
  } else {
    os << "direct_io: Not set\n";
  }
  for (const auto& bank : settings.banks) {
    os << "bank: " << bank.group_name << ", path: " << bank.path
       << ", offset: " << bank.offset << ", length: " << bank.length << "\n";
  }
  return os;
}

void SetNvidiaWeightStreamingSettings(absl::string_view model_path,
                                      WeightStreamingSettings settings) {
  SettingsTable& table = GetSettingsTable();
  absl::MutexLock lock(&table.mutex);
  table.settings.insert_or_assign(std::string(model_path), std::move(settings));
}

void ClearNvidiaWeightStreamingSettings(absl::string_view model_path) {
  SettingsTable& table = GetSettingsTable();
  absl::MutexLock lock(&table.mutex);
  table.settings.erase(model_path);
}

std::optional<WeightStreamingSettings> GetNvidiaWeightStreamingSettings(
    absl::string_view model_path) {
  SettingsTable& table = GetSettingsTable();
  absl::MutexLock lock(&table.mutex);
  const auto it = table.settings.find(model_path);
  if (it == table.settings.end()) {
    return std::nullopt;
  }
  return it->second;
}

absl::Status SetWeightStreamingOptions(const WeightStreamingSettings& settings,
                                       litert::Options& options) {
  LITERT_ASSIGN_OR_RETURN(auto& streaming,
                          options.GetOptions<litert::WeightStreamingOptions>());
  if (settings.device_cache_bytes.has_value()) {
    LITERT_RETURN_IF_ERROR(
        streaming.SetDeviceCacheBytes(*settings.device_cache_bytes));
  }
  if (settings.host_staging_bytes.has_value()) {
    LITERT_RETURN_IF_ERROR(
        streaming.SetHostStagingBytes(*settings.host_staging_bytes));
  }
  if (settings.io_threads.has_value()) {
    LITERT_RETURN_IF_ERROR(streaming.SetIoThreads(*settings.io_threads));
  }
  if (settings.direct_io.has_value()) {
    LITERT_RETURN_IF_ERROR(streaming.SetDirectIo(*settings.direct_io));
  }
  for (const auto& bank : settings.banks) {
    LITERT_RETURN_IF_ERROR(streaming.AddBank(bank.group_name, bank.path,
                                             bank.offset, bank.length));
  }
  return absl::OkStatus();
}

absl::Status AddNvidiaWeightStreamingOptions(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    litert::Options& compilation_options) {
  if (const auto streaming =
          GetNvidiaWeightStreamingSettings(ModelPath(executor_settings))) {
    ABSL_RETURN_IF_ERROR(
        SetWeightStreamingOptions(*streaming, compilation_options));
  }
  return CheckStreamedGroups(resources, compilation_options);
}

}  // namespace litert::lm
