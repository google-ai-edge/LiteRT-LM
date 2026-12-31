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

#include "runtime/executor/nvidia_vision_executor_support.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/cancellation_latch.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/nvidia_vision_init_order_latch.h"
#include "runtime/executor/vision_litert_compiled_model_executor.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/nvidia_cache_env.h"
#include "runtime/util/nvidia_dispatch_library.h"
#include "runtime/util/status_macros.h"  // NOLINT

namespace litert::lm {
namespace {

// The values of vision_litert_compiled_model_executor.cc for the same names:
// the metrics of the executor, and the input and output tensor names of the
// encoder.
constexpr absl::string_view kVisionNumImagesMetric = "Vision num images";
constexpr absl::string_view kVisionNumPatchesMetric = "Vision num patches";
constexpr absl::string_view kVisionEncoderInferenceLatency =
    "Vision encoder inference";
constexpr absl::string_view kImages = "images";
constexpr absl::string_view kFeatures = "features";

using ImageInputs = absl::flat_hash_map<std::string, TensorBuffer>;
constexpr absl::string_view kPatchAttentionMask = "patch_attention_mask";
constexpr absl::string_view kValidGrid = "valid_grid";
constexpr absl::string_view kTokenLayout = "token_layout";

// The signature output index for a given output tensor name. This is
// CompiledModel::FindOutputIndex, which is protected and names the stock
// executor as its friend, on the public accessor that it reads.
Expected<size_t> FindOutputIndex(const CompiledModel& compiled,
                                 size_t signature_index,
                                 absl::string_view output_name) {
  LITERT_ASSIGN_OR_RETURN(const auto output_names,
                          compiled.GetSignatureOutputNames(signature_index));
  for (size_t i = 0; i < output_names.size(); ++i) {
    if (output_names[i] == output_name) {
      return i;
    }
  }
  return Unexpected(Status::kErrorNotFound,
                    "Failed to find output: " + std::string(output_name));
}

// Pixel buckets have no naming convention. Match the spatial dimensions of
// input 0 and use the same selection constraint as model compilation.
absl::StatusOr<int> FindPixelBucket(const Model& model,
                                    const std::vector<std::string>& selected,
                                    int height, int width) {
  std::vector<std::string> available;
  for (int i = 0; i < model.GetNumSignatures(); ++i) {
    LITERT_ASSIGN_OR_RETURN(auto sig, model.GetSignature(i));
    if ((!selected.empty() && !absl::c_linear_search(selected, sig.Key())) ||
        sig.InputNames().empty()) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto type, sig.InputTensorType(0));
    const auto dims = type.Layout().Dimensions();
    if (dims.size() != 4 || dims[0] != 1 || dims[3] != 3 ||
        type.ElementType() != ElementType::Float32) {
      continue;
    }
    if (dims[1] == height && dims[2] == width) return i;
    available.push_back(absl::StrCat(dims[1], "x", dims[2]));
  }
  return absl::InvalidArgumentError(
      absl::StrCat("No vision bucket for ", height, "x", width,
                   "; available buckets: ", absl::StrJoin(available, ", ")));
}

// The projected features are flattened in row-major order. A padded image
// occupies a rectangle in this grid, not a contiguous prefix of its rows.
struct FeatureGrid {
  int rows;
  int cols;
  int stride;
};

absl::StatusOr<FeatureGrid> GetFeatureGrid(const ImageInputs& inputs,
                                           int height, int width, int tokens) {
  auto it = inputs.find(kValidGrid);
  if (it == inputs.end()) return FeatureGrid{1, tokens, tokens};
  LITERT_ASSIGN_OR_RETURN(auto type, it->second.TensorType());
  auto dims = type.Layout().Dimensions();
  if (type.ElementType() != ElementType::Int32 || dims.size() != 1 ||
      dims[0] != 2) {
    return absl::InvalidArgumentError("Expected int32 valid_grid[2]");
  }
  LITERT_ASSIGN_OR_RETURN(auto grid,
                          ReferTensorBufferAsSpan<int32_t>(it->second));
  // Square merged patches: (H / edge) * (W / edge) = T.
  const int64_t area = static_cast<int64_t>(height) * width;
  const int edge = static_cast<int>(std::sqrt(area / tokens));
  if (edge <= 0 || height % edge != 0 || width % edge != 0 ||
      (height / edge) * static_cast<int64_t>(width / edge) != tokens ||
      grid[0] <= 0 || grid[0] > height / edge || grid[1] <= 0 ||
      grid[1] > width / edge) {
    return absl::InvalidArgumentError("Invalid valid_grid for vision bucket");
  }
  return FeatureGrid{grid[0], grid[1], width / edge};
}

absl::Status SetPatchMask(const ImageInputs& inputs, bool padded,
                          const SimpleSignature& signature,
                          std::vector<TensorBuffer>& buffers) {
  const auto mask = inputs.find(kPatchAttentionMask);
  if (buffers.size() == 1) {
    if (padded && mask != inputs.end()) {
      return absl::InvalidArgumentError(
          "Padded image requires a patch_attention_mask encoder input");
    }
    return absl::OkStatus();
  }
  if (buffers.size() != 2 || signature.InputNames()[1] != kPatchAttentionMask) {
    return absl::InvalidArgumentError("Unexpected pixel encoder inputs");
  }
  LITERT_ASSIGN_OR_RETURN(auto type, buffers[1].TensorType());
  if (type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError("Expected float patch_attention_mask");
  }
  if (mask == inputs.end()) {
    if (padded) {
      return absl::InvalidArgumentError("Missing patch_attention_mask");
    }
    // A previous image in this bucket may have been padded.
    LITERT_RETURN_IF_ERROR(buffers[1].Clear());
  } else {
    LITERT_ASSIGN_OR_RETURN(auto data,
                            ReferTensorBufferAsSpan<float>(mask->second));
    LITERT_ASSIGN_OR_RETURN(auto count, type.Layout().NumElements());
    if (data.size() != count) {
      return absl::InvalidArgumentError("Incorrect patch_attention_mask size");
    }
    LITERT_RETURN_IF_ERROR(buffers[1].Write<float>(data));
  }
  return absl::OkStatus();
}

absl::StatusOr<absl::Span<const int32_t>> ReadTokenLayout(
    const ImageInputs& inputs, int num_features) {
  auto it = inputs.find(kTokenLayout);
  if (it == inputs.end()) return absl::Span<const int32_t>();
  LITERT_ASSIGN_OR_RETURN(auto type, it->second.TensorType());
  if (type.ElementType() != ElementType::Int32 || type.Layout().Rank() != 1) {
    return absl::InvalidArgumentError("Expected int32 token_layout vector");
  }
  LITERT_ASSIGN_OR_RETURN(auto ids,
                          ReferTensorBufferAsSpan<int32_t>(it->second));
  if (absl::c_count(ids, -1) != num_features ||
      absl::c_any_of(ids, [](int id) { return id < -1; })) {
    return absl::InvalidArgumentError(
        "Invalid token_layout for vision features");
  }
  return absl::Span<const int32_t>(ids);
}

// The directory `env` takes its dispatch library from, or nullopt if it names
// none.
std::optional<std::string> DispatchLibraryDir(const Environment& env) {
  auto options = env.GetOptions();
  if (!options.HasValue()) {
    return std::nullopt;
  }
  auto directory =
      options->GetOption(EnvironmentOptions::Tag::kDispatchLibraryDir);
  if (!directory.HasValue()) {
    return std::nullopt;
  }
  const auto* directory_string = std::get_if<const char*>(&directory.Value());
  if (directory_string == nullptr || *directory_string == nullptr) {
    return std::nullopt;
  }
  return std::string(*directory_string);
}

// Whether an executor with an encoder on `encoder_backend` in `env` prewarms.
bool PrewarmsOnCreate(Backend encoder_backend, const Environment& env) {
  const std::optional<std::string> value =
      GetNvidiaEnvValue(kNvidiaVisionPrewarmEnvVar);
  if (value == "1") {
    return true;
  }
  if (value == "0") {
    return false;
  }
  const std::optional<std::string> dispatch_lib_dir = DispatchLibraryDir(env);
  return dispatch_lib_dir.has_value() &&
         ShouldPrewarmNvidiaVision(encoder_backend, HasNvidiaLlmModel(),
                                   *dispatch_lib_dir);
}

}  // namespace

bool ShouldPrewarmNvidiaVision(Backend encoder_backend, bool nvidia_llm,
                               absl::string_view dispatch_lib_dir) {
  return encoder_backend == Backend::NPU && nvidia_llm &&
         !dispatch_lib_dir.empty() &&
         HasNvidiaDispatchLibrary(dispatch_lib_dir);
}

absl::Status NvidiaVisionExecutorSupport::Initialize(
    VisionLiteRtCompiledModelExecutor& executor, ModelResources& resources) {
  executor.nvidia_support_.resources = &resources;
  if (PrewarmsOnCreate(executor.vision_executor_settings_.GetEncoderBackend(),
                       executor.env_)) {
    ABSL_RETURN_IF_ERROR(PrewarmEncoder(executor));
  }
  return absl::OkStatus();
}

absl::Span<const std::string> NvidiaVisionExecutorSupport::PrewarmedSignatures(
    const VisionLiteRtCompiledModelExecutor& executor) {
  return executor.nvidia_support_.prewarmed_signatures;
}

absl::Status NvidiaVisionExecutorSupport::PrewarmEncoder(
    VisionLiteRtCompiledModelExecutor& executor) {
  const Model& model = executor.vision_encoder_->GetModel();
  const auto& selected =
      executor.vision_executor_settings_.GetEncoderSelectedSignatures();
  struct Run {
    int index;
    size_t elements;
  };
  std::vector<Run> runs;
  for (int i = 0; i < model.GetNumSignatures(); ++i) {
    LITERT_ASSIGN_OR_RETURN(auto sig, model.GetSignature(i));
    if (!selected.empty() && !absl::c_linear_search(selected, sig.Key())) {
      continue;
    }
    auto image_type = sig.InputTensorType(kImages);
    if (!image_type.HasValue()) image_type = sig.InputTensorType(0);
    if (!image_type.HasValue()) {
      return absl::InvalidArgumentError(
          absl::StrCat("No input for vision prewarm signature ", sig.Key()));
    }
    LITERT_ASSIGN_OR_RETURN(size_t elements,
                            image_type->Layout().NumElements());
    runs.push_back({i, elements});
  }
  if (runs.empty()) {
    return absl::InvalidArgumentError(
        "No selected vision signatures to prewarm");
  }
  absl::c_stable_sort(
      runs, [](const Run& a, const Run& b) { return a.elements > b.elements; });
  for (const auto& run : runs) {
    // First access to each signature creates and zeroes all its input buffers.
    LITERT_ASSIGN_OR_RETURN(
        auto& inputs,
        executor.vision_encoder_->GetOrCreateInputBuffers(run.index));
    LITERT_ASSIGN_OR_RETURN(
        auto& outputs,
        executor.vision_encoder_->GetOrCreateOutputBuffers(run.index));
    ABSL_RETURN_IF_ERROR(executor.RunCompiledModel(
        executor.vision_encoder_->GetCompiledModel(), run.index, inputs,
        outputs, kVisionEncoderInferenceLatency, /*latch=*/nullptr));
    LITERT_ASSIGN_OR_RETURN(auto sig, model.GetSignature(run.index));
    executor.nvidia_support_.prewarmed_signatures.emplace_back(sig.Key());
  }
  return absl::OkStatus();
}

absl::Status NvidiaVisionExecutorSupport::PrepareTokenLayout(
    VisionLiteRtCompiledModelExecutor& executor,
    absl::Span<const int32_t> layout, int dim, float* output,
    std::vector<int>& feature_rows) {
  State& state = executor.nvidia_support_;
  std::vector<float> embedding;
  for (int i = 0; i < layout.size(); ++i) {
    if (layout[i] == -1) {
      feature_rows.push_back(i);
      continue;
    }
    if (!state.text_embedder) {
      constexpr auto kEmbedder = proto::LlmMetadata::TF_LITE_EMBEDDER;
      auto model = state.resources->GetTFLiteModel(kEmbedder);
      if (absl::IsNotFound(model.status()) || (model.ok() && !*model)) {
        return absl::FailedPreconditionError(
            "Text ids in token_layout require a text embedder");
      }
      ABSL_RETURN_IF_ERROR(model.status());
      ABSL_ASSIGN_OR_RETURN(auto weights, GetExternalWeightResources(
                                              *state.resources, kEmbedder));
      ABSL_ASSIGN_OR_RETURN(
          state.text_embedder,
          EmbeddingLookupManager::Create(
              executor.env_, *model, /*fully_supports_multi_modal=*/false,
              /*signature_key=*/std::nullopt, std::move(weights.scoped_file),
              std::move(weights.sections),
              state.resources->GetWeightInMemoryMap(kEmbedder)));
    }
    ABSL_RETURN_IF_ERROR(
        state.text_embedder->LookupPrefill(layout[i], embedding));
    if (embedding.size() != dim) {
      return absl::FailedPreconditionError(
          "Incompatible vision and text embedding widths");
    }
    absl::c_copy(embedding, output + i * dim);
  }
  return absl::OkStatus();
}

absl::StatusOr<ExecutorVisionData>
NvidiaVisionExecutorSupport::EncodePixelImages(
    VisionLiteRtCompiledModelExecutor& executor, const ImageInputs& inputs,
    const RankedTensorType& image_type, CancellationLatch* latch) {
  const auto dims = image_type.Layout().Dimensions();
  const int tiles = dims[0], height = dims[1], width = dims[2];
  if (tiles <= 0 || height <= 0 || width <= 0 || dims[3] != 3 ||
      image_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError("Expected float images [N,H,W,3]");
  }
  if (executor.vision_adapter_ != nullptr) {
    return absl::FailedPreconditionError(
        "Pixel buckets require the projector fused into the vision encoder");
  }
  const Model& model = executor.vision_encoder_->GetModel();
  ABSL_ASSIGN_OR_RETURN(
      int index,
      FindPixelBucket(
          model,
          executor.vision_executor_settings_.GetEncoderSelectedSignatures(),
          height, width));
  LITERT_ASSIGN_OR_RETURN(auto signature, model.GetSignature(index));
  LITERT_ASSIGN_OR_RETURN(
      auto& initial_in,
      executor.vision_encoder_->GetOrCreateInputBuffers(index));
  LITERT_ASSIGN_OR_RETURN(
      auto& initial_out,
      executor.vision_encoder_->GetOrCreateOutputBuffers(index));
  std::vector<TensorBuffer>* in = &initial_in;
  std::vector<TensorBuffer>* out = &initial_out;
  const auto& compiled = executor.vision_encoder_->GetCompiledModel();
  LITERT_ASSIGN_OR_RETURN(auto feature_index,
                          FindOutputIndex(compiled, index, kFeatures));
  TensorBuffer* features = &(*out)[feature_index];
  LITERT_ASSIGN_OR_RETURN(auto type, features->TensorType());
  const auto shape = type.Layout().Dimensions();
  if (type.ElementType() != ElementType::Float32 || shape.size() != 3 ||
      shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
    return absl::InvalidArgumentError("Expected float features [1,T,D]");
  }
  const int tokens = shape[1], dim = shape[2];
  ABSL_ASSIGN_OR_RETURN(auto grid,
                        GetFeatureGrid(inputs, height, width, tokens));
  const int valid = grid.rows * grid.cols;
  ABSL_RETURN_IF_ERROR(SetPatchMask(inputs, valid < tokens, signature, *in));
  constexpr int kMaxFloats = std::numeric_limits<int>::max() / sizeof(float);
  if (tiles > kMaxFloats / valid || tokens > kMaxFloats / dim ||
      static_cast<int64_t>(height) * width > kMaxFloats / 3 / tiles) {
    return absl::InvalidArgumentError("Oversized vision input or features");
  }
  ABSL_ASSIGN_OR_RETURN(auto layout, ReadTokenLayout(inputs, tiles * valid));
  const size_t rows = layout.empty() ? tiles * valid : layout.size();
  if (rows > kMaxFloats / dim) {
    return absl::InvalidArgumentError("Oversized vision output");
  }
  LITERT_ASSIGN_OR_RETURN(
      auto output,
      CreateTensorBuffer<float>({1, static_cast<int>(rows), dim},
                                TensorBufferType::kHostMemory, executor.env_));
  LITERT_ASSIGN_OR_RETURN(auto pixels,
                          ReferTensorBufferAsSpan<float>(inputs.at(kImages)));
  const int tile_size = height * width * 3;
  {
    LITERT_ASSIGN_OR_RETURN(auto dst,
                            TensorBufferScopedLock::Create<float>(
                                output, TensorBuffer::LockMode::kWrite));
    // Fill text rows first. Copy projected features straight into the remaining
    // rows to avoid a second full-sized tensor for concatenation or cropping.
    std::vector<int> feature_rows;
    ABSL_RETURN_IF_ERROR(
        PrepareTokenLayout(executor, layout, dim, dst.second, feature_rows));
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile > 0) {
        // Re-acquire through the buffer cache so non-reusable WebGPU/Metal
        // buffers are replaced between tile runs (b/457483190).
        LITERT_ASSIGN_OR_RETURN(
            auto& tile_in,
            executor.vision_encoder_->GetOrCreateInputBuffers(index));
        LITERT_ASSIGN_OR_RETURN(
            auto& tile_out,
            executor.vision_encoder_->GetOrCreateOutputBuffers(index));
        in = &tile_in;
        out = &tile_out;
        features = &(*out)[feature_index];
        ABSL_RETURN_IF_ERROR(
            SetPatchMask(inputs, valid < tokens, signature, *in));
      }
      LITERT_RETURN_IF_ERROR(
          (*in)[0].Write<float>(pixels.subspan(tile * tile_size, tile_size)));
      ABSL_RETURN_IF_ERROR(executor.RunCompiledModel(
          compiled, index, *in, *out, kVisionEncoderInferenceLatency, latch));
      if (layout.empty() && valid == tokens) {
        LITERT_RETURN_IF_ERROR(features->Read<float>(
            absl::MakeSpan(dst.second + tile * valid * dim, valid * dim)));
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(auto src,
                              TensorBufferScopedLock::Create<float>(
                                  *features, TensorBuffer::LockMode::kRead));
      for (int i = 0; i < valid; ++i) {
        const int from = (i / grid.cols) * grid.stride + i % grid.cols;
        const int feature = tile * valid + i;
        const int to = layout.empty() ? feature : feature_rows[feature];
        std::copy_n(src.second + from * dim, dim, dst.second + to * dim);
      }
    }
  }
  AccumulateStat(executor.latency_stats_, kVisionNumImagesMetric, int64_t{1});
  AccumulateStat(executor.latency_stats_, kVisionNumPatchesMetric,
                 static_cast<int64_t>(tiles * valid));
  return ExecutorVisionData(std::move(output),
                            /*per_layer_embeddings=*/std::nullopt);
}

}  // namespace litert::lm
