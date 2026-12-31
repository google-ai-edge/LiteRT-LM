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

#include <optional>
#include <ostream>
#include <string>
#include <utility>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_weight_streaming_options.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/util/logging.h"
#include "runtime/util/status_macros.h"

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
  return absl::OkStatus();
}

}  // namespace litert::lm
