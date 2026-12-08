// Copyright 2025 The ODML Authors.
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

#include "runtime/executor/audio_litert_compiled_model_executor.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "runtime/components/lora_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/audio/audio_executor_utils.h"
#include "runtime/executor/common_utils.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/run_options.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"  // IWYU pragma: keep
#include "runtime/util/lora_util.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep
#include "tflite/types/half.h"  // from @litert

#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif  // !defined(LITERT_DISABLE_NPU)

namespace litert::lm {
namespace {

constexpr absl::string_view kAudioModuleName = "Audio";
constexpr absl::string_view kAudioNumClipsMetric = "Audio num clips";
constexpr absl::string_view kAudioNumTokensMetric = "Audio num tokens";
constexpr absl::string_view kAudioEncoderInferenceLatency =
    "Audio encoder inference";
constexpr absl::string_view kAudioAdapterInferenceLatency =
    "Audio adapter inference";
constexpr absl::string_view kAudioEncoderMetricsPrefix = "Audio encoder ";
constexpr absl::string_view kAudioAdapterMetricsPrefix = "Audio adapter ";

// Sets the default GPU options for the audio encoder model.
absl::Status SetEncoderGpuOptions(
    const AudioExecutorSettings& executor_settings,
    litert::GpuOptions& gpu_options) {
  ABSL_RETURN_IF_ERROR(SetCommonGpuOptions(executor_settings, gpu_options));
  gpu_options.SetHintFullyDelegatedToSingleDelegate(true);
  gpu_options.EnableInfiniteFloatCapping(true);
  // Do not prepare command buffers ahead of time. The lookahead cache is only
  // valid while the same inference context dispatches back to back, but the
  // audio encoder and the audio adapter alternate on every chunk (and the LLM
  // prefill/decode run in between), so the cache was invalidated on every
  // Dispatch(). Each dispatch then encoded the command buffers synchronously
  // AND spawned a background thread that re-encoded them only to be discarded,
  // doubling the CPU encoding work and contending on the GPU device mutex with
  // the submitting thread.
  gpu_options.SetNumStepsOfCommandBufferPreparations(0);
  gpu_options.EnableExternalTensorsMode(false);
  gpu_options.AddExternalTensorPattern("w_prime");
  gpu_options.AddBufferStorageTensorPattern("w_prime");
  gpu_options.AddExternalTensorPattern("lora_");
  gpu_options.AddBufferStorageTensorPattern("lora_");
  gpu_options.SetNumThreadsToUpload(2);
  gpu_options.SetNumThreadsToCompile(1);
  gpu_options.EnableAllowSrcQuantizedFcConvOps(false);
  return absl::OkStatus();
}

// Sets the default GPU options for the audio adapter model.
void SetAdapterGpuOptions(const AudioExecutorSettings& executor_settings,
                          litert::GpuOptions& gpu_options) {
  gpu_options.EnableConstantTensorSharing(true);
  gpu_options.SetPrecision(GpuOptions::Precision::kFp32);
  gpu_options.SetPreferTextureWeights(true);
  // "default" (unset) currently resolves to disabled.
  LrtSetGpuOptionsUseIrModel(gpu_options.Get(),
                             executor_settings.UseIrModel().value_or(false));
#if defined(LITERT_USE_WEBGPU_ACCELERATOR)
  gpu_options.SetBackend(GpuOptions::Backend::kWebGpu);
#endif  // defined(LITERT_USE_WEBGPU_ACCELERATOR)
}

constexpr std::array<absl::string_view, 3> kAudioInputNames = {
    "audio", "src_inputs", "segment_values"};
constexpr absl::string_view kFeaturesName = "features";
constexpr absl::string_view kMaskName = "mask";
constexpr absl::string_view kMaskOutName = "mask_out";
constexpr absl::string_view kSegmentMaskName = "segment_mask";
constexpr absl::string_view kPrevMaskName = "prev_mask";

// Holds a read lock on a `TensorBuffer` alongside a typed view of its elements.
// `span` views memory that is unlocked when `lock` is destroyed, so the
// underlying `TensorBuffer` must outlive `LockedConstSpan`.
template <typename T>
struct LockedConstSpan {
  TensorBufferScopedLock lock;
  absl::Span<const T> span;
};

// Returns true if the elements of a tensor of `element_type` can be viewed as
// `T`. Masks are viewed as `uint8_t` and may be stored as bool or 8-bit
// integers.
template <typename T>
constexpr bool CanViewElementsAs(litert::ElementType element_type) {
  if constexpr (std::is_same_v<T, uint8_t>) {
    return element_type == litert::ElementType::Bool ||
           element_type == litert::ElementType::UInt8 ||
           element_type == litert::ElementType::Int8;
  } else {
    return element_type == GetElementType<T>();
  }
}

template <typename T>
absl::StatusOr<LockedConstSpan<T>> LockTensorBufferAsSpan(
    const TensorBuffer& tensor_buffer) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, tensor_buffer.TensorType());
  if (!CanViewElementsAs<T>(tensor_type.ElementType())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected tensor element type: ",
                     static_cast<int>(tensor_type.ElementType())));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, tensor_buffer.PackedSize());
  RET_CHECK_LE(num_elements, packed_size / sizeof(T));
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_addr,
      TensorBufferScopedLock::Create<const T>(tensor_buffer,
                                              TensorBuffer::LockMode::kRead));
  return LockedConstSpan<T>{
      std::move(lock_and_addr.first),
      absl::MakeConstSpan(lock_and_addr.second, num_elements)};
}

// Returns the first valid token count from the mask span.
int GetValidCount(absl::Span<const uint8_t> mask) {
  for (int i = mask.size() - 1; i >= 0; --i) {
    if (mask[i] != 0) {
      return i + 1;
    }
  }
  return 0;
}

absl::Status ClearBuffers(absl::Span<TensorBuffer> buffers) {
  for (TensorBuffer& buffer : buffers) {
    LITERT_RETURN_IF_ERROR(buffer.Clear());
  }
  return absl::OkStatus();
}

// Writes `num_ones` 1-bytes into `buffer` and zero-fills any trailing bytes
// under a single write lock.
absl::Status FillOnesWithZeroPadding(TensorBuffer& buffer, size_t num_ones) {
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, buffer.PackedSize());
  RET_CHECK_LE(num_ones, packed_size);
  LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                          TensorBufferScopedLock::Create<uint8_t>(
                              buffer, TensorBuffer::LockMode::kWrite));
  if (num_ones > 0) {
    std::memset(lock_and_addr.second, 1, num_ones);
  }
  if (num_ones < packed_size) {
    std::memset(lock_and_addr.second + num_ones, 0, packed_size - num_ones);
  }
  return absl::OkStatus();
}

// Initializes `prev_mask` to 1 across all logical elements and 0 across any
// trailing packed padding bytes under a single write lock.
absl::Status FillPrevMaskWithOnes(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(auto mask_type, buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          mask_type.Layout().NumElements());
  return FillOnesWithZeroPadding(buffer, num_elements);
}

// Returns true if `name` is an internal streaming-encoder state buffer
// (excluding per-chunk audio/mask inputs and shared LoRA weight buffers).
bool IsStreamingStateBufferName(absl::string_view name) {
  return name != kSegmentMaskName &&
         absl::c_find(kAudioInputNames, name) == kAudioInputNames.end() &&
         !IsLoRABufferInputName(name);
}

absl::StatusOr<TensorBuffer> ShrinkAudioTensor(Environment& env,
                                               const TensorBuffer& src_tensor,
                                               int buffer_tokens,
                                               int embedding_dim) {
  RankedTensorType tensor_type(
      GetElementType<float>(),
      Layout(Dimensions({1, buffer_tokens, embedding_dim})));
  LITERT_ASSIGN_OR_RETURN(auto shrunked_tensor,
                          TensorBuffer::CreateManaged(
                              env, TensorBufferType::kHostMemory, tensor_type,
                              buffer_tokens * embedding_dim * sizeof(float)));
  {
    LITERT_ASSIGN_OR_RETURN(auto src_lock_and_addr,
                            TensorBufferScopedLock::Create<float>(
                                src_tensor, TensorBuffer::LockMode::kRead));
    LITERT_RETURN_IF_ERROR(shrunked_tensor.Write<float>(absl::MakeConstSpan(
        src_lock_and_addr.second, buffer_tokens * embedding_dim)));
  }
  return shrunked_tensor;
}

// Writes `src` into `buffer` as `DstT` elements under a single write lock and
// zero-fills the remaining bytes of the buffer.
template <typename DstT, typename SrcT>
absl::Status WriteWithZeroPadding(TensorBuffer& buffer,
                                  absl::Span<const SrcT> src) {
  LITERT_ASSIGN_OR_RETURN(auto packed_size, buffer.PackedSize());
  const size_t written_bytes = src.size() * sizeof(DstT);
  RET_CHECK_LE(written_bytes, packed_size);
  LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                          TensorBufferScopedLock::Create<DstT>(
                              buffer, TensorBuffer::LockMode::kWrite));
  DstT* dst = lock_and_addr.second;
  if constexpr (std::is_same_v<DstT, SrcT>) {
    if (written_bytes > 0) {
      std::memcpy(dst, src.data(), written_bytes);
    }
  } else {
    for (size_t i = 0; i < src.size(); ++i) {
      dst[i] = static_cast<DstT>(src[i]);
    }
  }
  if (written_bytes < packed_size) {
    std::memset(reinterpret_cast<char*>(dst) + written_bytes, 0,
                packed_size - written_bytes);
  }
  return absl::OkStatus();
}

// Fills the encoder spectrogram input buffer (converted to fp16 if the model
// expects it) and the optional mask input buffer, zero-padding the unused
// trailing bytes. Each buffer is locked only once. When `mask` is nullopt,
// `num_frames` 1-bytes are written directly without allocating a mask vector.
absl::Status FillEncoderInputBuffers(
    TensorBuffer& spectrogram_buffer, TensorBuffer* mask_buffer,
    absl::Span<const float> spectrogram,
    std::optional<absl::Span<const uint8_t>> mask, size_t num_frames) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, spectrogram_buffer.TensorType());
  if (tensor_type.ElementType() == litert::ElementType::Float16) {
    ABSL_RETURN_IF_ERROR(
        WriteWithZeroPadding<tflite::half>(spectrogram_buffer, spectrogram));
  } else {
    ABSL_RETURN_IF_ERROR(
        WriteWithZeroPadding<float>(spectrogram_buffer, spectrogram));
  }
  if (mask_buffer != nullptr) {
    if (mask.has_value()) {
      ABSL_RETURN_IF_ERROR(WriteWithZeroPadding<uint8_t>(*mask_buffer, *mask));
    } else {
      ABSL_RETURN_IF_ERROR(FillOnesWithZeroPadding(*mask_buffer, num_frames));
    }
  }
  return absl::OkStatus();
}

inline int CeilIntDiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

absl::StatusOr<CompiledModel>
AudioLiteRtCompiledModelExecutor::CompileAudioSubmodel(
    AudioSubmodelKind kind, const AudioExecutorSettings& executor_settings,
    Environment& env, const Model& model, ModelResources& resources) {
  // The adapter is not necessarily on the encoder's backend. Bundles that pin
  // `AUDIO_ADAPTER` to CPU while leaving `AUDIO_ENCODER_HW` free rely on this.
  Backend backend = executor_settings.GetBackend();
  absl::string_view cache_model_name =
      AudioExecutorSettings::kStaticEncoderName;
  absl::string_view cpu_logging_prefix = AudioExecutorSettings::kEncoderName;
  proto::LlmMetadata::TfLiteModelType model_type =
      proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW;
  absl::string_view submodel_label = "Audio Static Encoder";
  switch (kind) {
    case AudioSubmodelKind::kStaticEncoder:
      break;
    case AudioSubmodelKind::kStreamingEncoder:
      cache_model_name = AudioExecutorSettings::kStreamingEncoderName;
      submodel_label = "Audio Streaming Encoder";
      break;
    case AudioSubmodelKind::kAdapter:
      backend = executor_settings.GetAdapterBackend();
      cache_model_name = AudioExecutorSettings::kAdapterName;
      cpu_logging_prefix = AudioExecutorSettings::kAdapterName;
      model_type = proto::LlmMetadata::TF_LITE_AUDIO_ADAPTER;
      submodel_label = "Audio Adapter";
      break;
  }

  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  if (backend == Backend::GPU) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_options,
                            options.GetOptions<::litert::GpuOptions>());
    ABSL_ASSIGN_OR_RETURN(
        const auto cache_files,
        GetGpuModelCacheData(executor_settings, cache_model_name));
    if (kind == AudioSubmodelKind::kAdapter) {
      SetAdapterGpuOptions(executor_settings, gpu_options);
    } else {
      ABSL_RETURN_IF_ERROR(
          SetEncoderGpuOptions(executor_settings, gpu_options));
    }
    ABSL_RETURN_IF_ERROR(SetGpuCacheOptions(
        cache_files.weight_cache_file, cache_files.program_cache_file,
        cache_files.cache_key, /*logging_prefix=*/cache_model_name,
        /*cache_compiled_shaders_only=*/false, gpu_options));
    options.SetHardwareAccelerators(litert::HwAccelerators::kGpu);
  } else if (backend == Backend::CPU) {
    auto weight_cache_file = executor_settings.GetWeightCacheFile(
        absl::StrCat(cache_model_name,
                     ExecutorSettingsBase::kXnnpackCacheSuffix),
        /*check_and_clean=*/true);
    LITERT_ASSIGN_OR_RETURN(auto& cpu_options,
                            options.GetOptions<::litert::CpuOptions>());
    ABSL_RETURN_IF_ERROR(
        SetCpuOptions(cpu_options, executor_settings.GetNumThreads()));
    ABSL_RETURN_IF_ERROR(
        SetCpuCacheOptions(weight_cache_file, cpu_logging_prefix, cpu_options));
    options.SetHardwareAccelerators(litert::HwAccelerators::kCpu);
#if !defined(LITERT_DISABLE_NPU)
  } else if (backend == Backend::NPU) {
    LITERT_ASSIGN_OR_RETURN(auto& qualcomm_options,
                            options.GetOptions<qualcomm::QualcommOptions>());
    qualcomm_options.SetLogLevel(qualcomm::QualcommOptions::LogLevel::kOff);
    qualcomm_options.SetHtpPerformanceMode(
        qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
    LITERT_ASSIGN_OR_RETURN(
        auto& google_tensor_options,
        options.GetOptions<google_tensor::GoogleTensorOptions>());
    google_tensor_options.SetPerformanceMode(
        google_tensor::GoogleTensorOptions::PerformanceMode::kBurst);
    ABSL_RETURN_IF_ERROR(SetAppleCoreAiOptions(executor_settings, options));
    options.SetHardwareAccelerators(litert::HwAccelerators::kNpu |
                                    litert::HwAccelerators::kCpu);
#endif  // !defined(LITERT_DISABLE_NPU)
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unsupported backend for ", submodel_label, ": ", backend));
  }
  ABSL_RETURN_IF_ERROR(
      SetExternalWeightOptions(resources, model_type, options));

  LITERT_ASSIGN_OR_RETURN(auto compiled_model,
                          CompiledModel::Create(env, model.Get(), options));
  LITERT_ASSIGN_OR_RETURN(auto signatures, model.GetSignatures());
  if (signatures.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The ", submodel_label,
        " model must have exactly one signature but got ", signatures.size()));
  }
  return compiled_model;
}

bool AudioLiteRtCompiledModelExecutor::ShouldShareProducerBuffer(
    TensorBufferType producer_type, size_t producer_packed_size,
    TensorBufferType consumer_type, size_t consumer_packed_size) {
  if (consumer_type != TensorBufferType::kHostMemory ||
      producer_type == TensorBufferType::kHostMemory) {
    return true;
  }
  return producer_packed_size != consumer_packed_size;
}

absl::StatusOr<bool>
AudioLiteRtCompiledModelExecutor::ShouldShareProducerBuffer(
    const TensorBuffer& producer, const TensorBuffer& consumer) {
  LITERT_ASSIGN_OR_RETURN(auto producer_type, producer.BufferType());
  LITERT_ASSIGN_OR_RETURN(auto consumer_type, consumer.BufferType());
  LITERT_ASSIGN_OR_RETURN(auto producer_size, producer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto consumer_size, consumer.PackedSize());
  return ShouldShareProducerBuffer(producer_type, producer_size, consumer_type,
                                   consumer_size);
}

absl::Status AudioLiteRtCompiledModelExecutor::AudioEncoder::LoadLoRA(
    uint32_t lora_id, const ModelAssets& model_assets) {
  if (lora_manager_ == nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        lora_manager_,
        LoraManager::Create(compiled_model_,
                            /*signature_name=*/"serving_default"));
  }
  return lora_manager_->LoadLoRA(lora_id, model_assets);
}

absl::Status AudioLiteRtCompiledModelExecutor::AudioEncoder::UseLoRA(
    std::optional<uint32_t> lora_id) {
  if (lora_id.has_value()) {
    if (lora_manager_ == nullptr) {
      return absl::FailedPreconditionError(
          "LoRA manager is not initialized. Please load LoRA first.");
    }
    return lora_manager_->UseLoRA(lora_id.value());
  }

  if (lora_manager_ == nullptr ||
      !lora_manager_->GetCurrentLoRAId().has_value()) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(lora_manager_->UseLoRA(std::nullopt));
  LITERT_ASSIGN_OR_RETURN(auto signature, compiled_model_.GetSignature(0));
  for (auto& [input_name, input_buffer] : input_buffers_map_) {
    if (IsLoRABufferInputName(input_name)) {
      LITERT_ASSIGN_OR_RETURN(
          auto zero_buffer,
          compiled_model_.CreateInputBuffer(signature.Key(), input_name));
      LITERT_RETURN_IF_ERROR(zero_buffer.Clear());
      input_buffer = std::move(zero_buffer);
    }
  }
  return InitLoRAParamTensorIfPresent(compiled_model_, signature.Key(),
                                      input_buffers_map_);
}

absl::StatusOr<std::unique_ptr<AudioContext>> AudioStreamingContext::Clone()
    const {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      new_state_buffers;
  for (auto& [name, buffer] : state_buffers_) {
    LITERT_ASSIGN_OR_RETURN(auto new_buffer, buffer.Duplicate());
    new_state_buffers.insert_or_assign(name, std::move(new_buffer));
  }
  auto context =
      std::make_unique<AudioStreamingContext>(std::move(new_state_buffers));
  context->buffered_spectrogram() = buffered_spectrogram_;
  context->SetIsFirstChunk(is_first_chunk_);
  return context;
}

bool AudioStreamingContext::IsFirstChunk() const { return is_first_chunk_; }

void AudioStreamingContext::SetIsFirstChunk(bool is_first_chunk) {
  is_first_chunk_ = is_first_chunk;
}

bool AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::IsFirstChunk()
    const {
  return is_first_chunk_;
}

void AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::SetIsFirstChunk(
    bool is_first_chunk) {
  is_first_chunk_ = is_first_chunk;
}

absl::Status AudioLiteRtCompiledModelExecutor::AudioEncoder::InitializeBuffers(
    const Model& model, CompiledModel compiled_model) {
  compiled_model_ = std::move(compiled_model);
  LITERT_ASSIGN_OR_RETURN(auto signature, model.GetSignature(0));

  // Initialize the input buffers.
  LITERT_ASSIGN_OR_RETURN(
      auto input_buffers,
      compiled_model_.CreateInputBuffers(/*signature_index=*/0));
  ABSL_RETURN_IF_ERROR(ClearBuffers(absl::MakeSpan(input_buffers)));
  input_names_.reserve(signature.InputNames().size());
  for (size_t i = 0; i < signature.InputNames().size(); ++i) {
    input_names_.emplace_back(signature.InputNames()[i]);
    input_buffers_map_.insert_or_assign(input_names_[i],
                                        std::move(input_buffers[i]));
  }
  ABSL_RETURN_IF_ERROR(InitLoRAParamTensorIfPresent(
      compiled_model_, signature.Key(), input_buffers_map_));

  // Bind pointers to specific buffers only after the map is fully populated so
  // `flat_hash_map` rehashing cannot invalidate them.
  absl::string_view src_inputs_name;
  for (absl::string_view input_name : kAudioInputNames) {
    if (input_buffers_map_.contains(input_name)) {
      src_inputs_name = input_name;
      break;
    }
  }
  if (src_inputs_name.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("The Audio Encoder model must have an audio input buffer "
                     "with name in ",
                     absl::StrJoin(kAudioInputNames, ", ")));
  }
  spectrogram_buffer_ = &input_buffers_map_[src_inputs_name];

  // Initialize the output buffers.
  LITERT_ASSIGN_OR_RETURN(
      auto output_buffers,
      compiled_model_.CreateOutputBuffers(/*signature_index=*/0));
  ABSL_RETURN_IF_ERROR(ClearBuffers(absl::MakeSpan(output_buffers)));
  output_names_.reserve(signature.OutputNames().size());
  for (size_t i = 0; i < signature.OutputNames().size(); ++i) {
    output_names_.emplace_back(signature.OutputNames()[i]);
    output_buffers_map_.insert_or_assign(output_names_[i],
                                         std::move(output_buffers[i]));
  }

  // Bind pointers to specific buffers only after the map is fully populated.
  if (!output_buffers_map_.contains(kFeaturesName)) {
    return absl::InvalidArgumentError(
        "The Audio Encoder model must have a features output buffer.");
  }
  output_features_buffer_ = &output_buffers_map_[kFeaturesName];
  return absl::OkStatus();
}

absl::Status
AudioLiteRtCompiledModelExecutor::AudioEncoder::ClearNonLoraInputBuffers(
    absl::string_view skip_input_name) {
  for (auto& [input_name, input_buffer] : input_buffers_map_) {
    // The LoRA buffers in the map share memory with the buffers owned by the
    // LoRA; clearing them would erase the LoRA weights for later runs.
    if (IsLoRABufferInputName(input_name) ||
        (!skip_input_name.empty() && input_name == skip_input_name)) {
      continue;
    }
    LITERT_RETURN_IF_ERROR(input_buffer.Clear());
  }
  return absl::OkStatus();
}

absl::StatusOr<
    std::unique_ptr<AudioLiteRtCompiledModelExecutor::AudioStaticEncoder>>
AudioLiteRtCompiledModelExecutor::AudioStaticEncoder::Create(
    const AudioExecutorSettings& executor_settings, Environment& env,
    const Model* absl_nonnull model, ModelResources& resources) {
  RET_CHECK_NE(model, nullptr);
  ABSL_ASSIGN_OR_RETURN(
      CompiledModel compiled_model,
      CompileAudioSubmodel(AudioSubmodelKind::kStaticEncoder, executor_settings,
                           env, *model, resources));
  auto handler = absl::WrapUnique(new AudioStaticEncoder());
  ABSL_RETURN_IF_ERROR(
      handler->InitializeBuffers(*model, std::move(compiled_model)));
  if (auto it = handler->input_buffers_map_.find(kMaskName);
      it != handler->input_buffers_map_.end()) {
    handler->input_mask_buffer_ = &it->second;
  }
  if (auto it = handler->output_buffers_map_.find(kMaskName);
      it != handler->output_buffers_map_.end()) {
    handler->output_mask_buffer_ = &it->second;
  } else if (auto out_it = handler->output_buffers_map_.find(kMaskOutName);
             out_it != handler->output_buffers_map_.end()) {
    handler->output_mask_buffer_ = &out_it->second;
  }
  return handler;
}

absl::StatusOr<
    std::unique_ptr<AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder>>
AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::Create(
    const AudioExecutorSettings& executor_settings, Environment& env,
    const Model* absl_nonnull model, ModelResources& resources) {
  RET_CHECK_NE(model, nullptr);
  ABSL_ASSIGN_OR_RETURN(
      CompiledModel compiled_model,
      CompileAudioSubmodel(AudioSubmodelKind::kStreamingEncoder,
                           executor_settings, env, *model, resources));
  auto handler = absl::WrapUnique(new AudioStreamingEncoder(
      env, executor_settings.GetAudioBufferingEnabled()));
  ABSL_RETURN_IF_ERROR(
      handler->InitializeBuffers(*model, std::move(compiled_model)));
  if (auto it = handler->input_buffers_map_.find(kSegmentMaskName);
      it != handler->input_buffers_map_.end()) {
    handler->input_mask_buffer_ = &it->second;
  }
  if (auto it = handler->output_buffers_map_.find(kMaskName);
      it != handler->output_buffers_map_.end()) {
    handler->output_mask_buffer_ = &it->second;
  }
  // Initialize the previous mask buffer to all ones.
  if (auto it = handler->input_buffers_map_.find(kPrevMaskName);
      it != handler->input_buffers_map_.end()) {
    ABSL_RETURN_IF_ERROR(FillPrevMaskWithOnes(it->second));
  }
  return handler;
}

absl::Status AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::
    SwapInternalStateBuffers() {
  for (const std::string& input_name : input_names_) {
    if (auto out_it = output_buffers_map_.find(input_name);
        out_it != output_buffers_map_.end()) {
      std::swap(input_buffers_map_[input_name], out_it->second);
    }
  }
  return absl::OkStatus();
}

absl::Status AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::Reset() {
  ABSL_RETURN_IF_ERROR(
      ClearNonLoraInputBuffers(/*skip_input_name=*/kPrevMaskName));
  if (auto it = input_buffers_map_.find(kPrevMaskName);
      it != input_buffers_map_.end()) {
    ABSL_RETURN_IF_ERROR(FillPrevMaskWithOnes(it->second));
  }
  buffered_spectrogram_.clear();
  is_first_chunk_ = true;
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor::AudioAdapter>>
AudioLiteRtCompiledModelExecutor::AudioAdapter::Create(
    const AudioExecutorSettings& executor_settings, Environment& env,
    const Model* absl_nonnull model, ModelResources& resources) {
  RET_CHECK_NE(model, nullptr);
  ABSL_ASSIGN_OR_RETURN(
      CompiledModel compiled_model,
      CompileAudioSubmodel(AudioSubmodelKind::kAdapter, executor_settings, env,
                           *model, resources));
  auto handler = absl::WrapUnique(new AudioAdapter(std::move(compiled_model)));
  LITERT_ASSIGN_OR_RETURN(
      handler->input_buffers_,
      handler->compiled_model_.CreateInputBuffers(/*signature_index=*/0));
  if (handler->input_buffers_.size() != 1 &&
      handler->input_buffers_.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The Audio Adapter model must have 1 or 2 input buffers but got ",
        handler->input_buffers_.size()));
  }
  LITERT_ASSIGN_OR_RETURN(
      handler->output_buffers_,
      handler->compiled_model_.CreateOutputBuffers(/*signature_index=*/0));
  ABSL_RETURN_IF_ERROR(ClearBuffers(absl::MakeSpan(handler->input_buffers_)));
  ABSL_RETURN_IF_ERROR(ClearBuffers(absl::MakeSpan(handler->output_buffers_)));
  if (handler->output_buffers_.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("The Audio Adapter model must have exactly one output "
                     "buffer but got ",
                     handler->output_buffers_.size()));
  }

  LITERT_ASSIGN_OR_RETURN(auto signature, model->GetSignature(0));
  for (size_t i = 0; i < signature.InputNames().size(); ++i) {
    if (absl::StrContains(signature.InputNames()[i], kFeaturesName)) {
      handler->features_buffer_ = &handler->input_buffers_[i];
    } else if (absl::StrContains(signature.InputNames()[i], kMaskName)) {
      handler->mask_buffer_ = &handler->input_buffers_[i];
    }
  }
  if (handler->features_buffer_ == nullptr) {
    return absl::InvalidArgumentError(
        "The Audio Adapter model must have a features input buffer.");
  }
  return handler;
}

absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
AudioLiteRtCompiledModelExecutor::Create(
    AudioExecutorSettings executor_settings, Environment& env) {
  LITERT_ASSIGN_OR_RETURN(
      auto resources,
      BuildLiteRtCompiledModelResources(executor_settings.GetModelAssets()));
  return Create(std::move(executor_settings), env, std::move(resources));
}

absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
AudioLiteRtCompiledModelExecutor::Create(
    AudioExecutorSettings executor_settings, Environment& env,
    std::shared_ptr<ModelResources> resources) {
  if (resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources cannot be null.");
  }
  ABSL_ASSIGN_OR_RETURN(auto executor,
                        Create(std::move(executor_settings), env, *resources));
  executor->resources_ = std::move(resources);
  return executor;
}

absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
AudioLiteRtCompiledModelExecutor::Create(
    AudioExecutorSettings executor_settings, Environment& env,
    ModelResources& resources) {
  if (executor_settings.GetMaxSequenceLength() > 0) {
    ABSL_VLOG(1) << "Max sequence length is not used for "
                    "AudioLiteRtCompiledModelExecutor, "
                    "which can handle variable length input.";
  }
  ABSL_ASSIGN_OR_RETURN(
      auto audio_encoder_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW));
  auto audio_adapter_model_or =
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_AUDIO_ADAPTER);
  std::unique_ptr<AudioEncoder> audio_encoder;
  LITERT_ASSIGN_OR_RETURN(
      auto executor_properties,
      GetAudioExecutorPropertiesFromModelResources(resources));
  if (executor_properties.is_streaming_model) {
    ABSL_ASSIGN_OR_RETURN(audio_encoder, AudioStreamingEncoder::Create(
                                             executor_settings, env,
                                             audio_encoder_model, resources));
  } else {
    ABSL_ASSIGN_OR_RETURN(audio_encoder, AudioStaticEncoder::Create(
                                             executor_settings, env,
                                             audio_encoder_model, resources));
  }
  std::unique_ptr<AudioAdapter> audio_adapter;
  if (audio_adapter_model_or.ok() && *audio_adapter_model_or != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        audio_adapter,
        AudioAdapter::Create(executor_settings, env, *audio_adapter_model_or,
                             resources));
  } else {
    ABSL_VLOG(1) << "Audio adapter model is not found. Audio encoder output "
                    "will be used directly.";
  }
  int sequence_length = 0;
  if (audio_encoder->GetInputMaskBuffer() != nullptr) {
    LITERT_ASSIGN_OR_RETURN(auto mask_tensor_type,
                            audio_encoder->GetInputMaskBuffer()->TensorType());
    LITERT_ASSIGN_OR_RETURN(sequence_length,
                            mask_tensor_type.Layout().NumElements());
  } else {
    LITERT_ASSIGN_OR_RETURN(
        auto spectrogram_tensor_type,
        audio_encoder->GetInputSpectrogramBuffer().TensorType());
    const auto& dims = spectrogram_tensor_type.Layout().Dimensions();
    if (dims.size() < 2) {
      return absl::InvalidArgumentError(
          "Spectrogram tensor must have at least 2 dimensions");
    }
    sequence_length = dims[dims.size() - 2];
  }
  LITERT_ASSIGN_OR_RETURN(
      auto spectrogram_tensor_type,
      audio_encoder->GetInputSpectrogramBuffer().TensorType());
  const int spectrogram_feature_dimensions =
      spectrogram_tensor_type.Layout().Dimensions().back();

  LITERT_ASSIGN_OR_RETURN(
      auto encoder_output_tensor_type,
      audio_encoder->GetOutputFeaturesBuffer().TensorType());
  const auto encoder_dims = encoder_output_tensor_type.Layout().Dimensions();
  RET_CHECK_GE(encoder_dims.size(), 2);
  int output_sequence_length = encoder_dims[encoder_dims.size() - 2];
  const int audio_embedding_dimensions = encoder_dims.back();

  int projected_audio_embedding_dimensions = audio_embedding_dimensions;
  if (audio_adapter != nullptr) {
    LITERT_ASSIGN_OR_RETURN(auto adapter_output_tensor_type,
                            audio_adapter->GetOutputBuffers()[0].TensorType());
    const auto adapter_dims = adapter_output_tensor_type.Layout().Dimensions();
    RET_CHECK_GE(adapter_dims.size(), 2);
    output_sequence_length = adapter_dims[adapter_dims.size() - 2];
    projected_audio_embedding_dimensions = adapter_dims.back();
  }
  RET_CHECK_GT(output_sequence_length, 0);
  const int encoder_shrinking_factor = executor_properties.audio_shrink_factor;
  if (!executor_properties.is_streaming_model) {
    if (audio_adapter != nullptr) {
      if (audio_encoder->GetOutputBuffersMap().size() !=
          audio_adapter->GetInputBuffers().size()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "The number of output buffers of the audio encoder must be equal "
            "to the number of input buffers of the audio adapter, but got ",
            audio_encoder->GetOutputBuffersMap().size(), " and ",
            audio_adapter->GetInputBuffers().size()));
      }
    }
  }

  if (audio_adapter != nullptr) {
    // Make the audio adapter take the audio encoder's mask (if available) and
    // features as input.
    if (audio_adapter->GetMaskBuffer() != nullptr) {
      if (audio_encoder->GetOutputMaskBuffer() == nullptr) {
        return absl::InvalidArgumentError(
            "Audio adapter expects a mask input, but audio encoder does not "
            "provide a mask output.");
      }
      // A host-memory adapter mask input behind a device encoder keeps its own
      // buffer; EncodeInternal() fills it from the single readback it already
      // does on the encoder's output mask.
      ABSL_ASSIGN_OR_RETURN(
          const bool share_mask_buffer,
          ShouldShareProducerBuffer(*audio_encoder->GetOutputMaskBuffer(),
                                    *audio_adapter->GetMaskBuffer()));
      if (share_mask_buffer) {
        LITERT_ASSIGN_OR_RETURN(
            auto encoder_mask_tensor,
            audio_encoder->GetOutputMaskBuffer()->Duplicate());
        *audio_adapter->GetMutableMaskBuffer() = std::move(encoder_mask_tensor);
      }
    }

    LITERT_ASSIGN_OR_RETURN(
        auto encoder_features_type,
        audio_encoder->GetOutputFeaturesBuffer().TensorType());

    LITERT_ASSIGN_OR_RETURN(auto adapter_features_type,
                            audio_adapter->GetFeaturesBuffer().TensorType());

    if (encoder_features_type.ElementType() == litert::ElementType::Float16 &&
        adapter_features_type.ElementType() == litert::ElementType::Float32) {
      // Handled in EncodeInternal by conversion.
    } else if (encoder_features_type.ElementType() ==
               adapter_features_type.ElementType()) {
      ABSL_ASSIGN_OR_RETURN(
          const bool share_features_buffer,
          ShouldShareProducerBuffer(audio_encoder->GetOutputFeaturesBuffer(),
                                    audio_adapter->GetFeaturesBuffer()));
      if (share_features_buffer) {
        LITERT_ASSIGN_OR_RETURN(
            auto encoder_features_tensor,
            audio_encoder->GetMutableOutputFeaturesBuffer().Duplicate());
        audio_adapter->GetMutableFeaturesBuffer() =
            std::move(encoder_features_tensor);
      }
    } else {
      ABSL_LOG(ERROR) << "Unsupported type mismatch between audio encoder ("
                      << static_cast<int>(encoder_features_type.ElementType())
                      << ") and audio adapter ("
                      << static_cast<int>(adapter_features_type.ElementType())
                      << ")";
      return absl::InvalidArgumentError(
          "Unsupported type mismatch between audio encoder and adapter");
    }
  }
  ABSL_VLOG(1) << "AudioLiteRtCompiledModelExecutor created with "
                  "encoder_shrinking_factor: "
               << encoder_shrinking_factor;
  return absl::WrapUnique(new AudioLiteRtCompiledModelExecutor(
      std::move(executor_settings), std::move(executor_properties), env,
      /*resources=*/nullptr, std::move(audio_encoder), std::move(audio_adapter),
      sequence_length, output_sequence_length, spectrogram_feature_dimensions,
      projected_audio_embedding_dimensions, audio_embedding_dimensions,
      encoder_shrinking_factor));
}

absl::StatusOr<int> AudioLiteRtCompiledModelExecutor::EncodeInternal(
    absl::Span<const float> spectrogram_tensor,
    std::optional<absl::Span<const uint8_t>> spectrogram_mask,
    absl::Span<float> projected_audio_embeddings,
    absl::Span<float> audio_embeddings) {
  const size_t num_frames =
      spectrogram_tensor.size() / spectrogram_feature_dimensions_;
  ABSL_RETURN_IF_ERROR(FillEncoderInputBuffers(
      audio_encoder_->GetMutableInputSpectrogramBuffer(),
      audio_encoder_->GetMutableInputMaskBuffer(), spectrogram_tensor,
      spectrogram_mask, num_frames));

  auto& input_buffers_map = audio_encoder_->GetMutableInputBuffersMap();
  if (audio_encoder_->GetMutableLoraManager() != nullptr) {
    auto current_lora_id =
        audio_encoder_->GetMutableLoraManager()->GetCurrentLoRAId();
    if (current_lora_id.has_value()) {
      ABSL_ASSIGN_OR_RETURN(
          auto lora_buffers,
          audio_encoder_->GetMutableLoraManager()->GetLoRABuffers());
      for (auto& [name, buffer] : lora_buffers) {
        input_buffers_map.insert_or_assign(name, std::move(buffer));
      }
    }
  }

  {
    ABSL_ASSIGN_OR_RETURN(std::optional<litert::Options> run_options,
                          CreateRunOptions(run_options_factory_));
    ScopedLatency scoped(latency_stats_, kAudioEncoderInferenceLatency);
    LITERT_RETURN_IF_ERROR(audio_encoder_->GetMutableCompiledModel().Run(
        input_buffers_map, audio_encoder_->GetMutableOutputBuffersMap(),
        GetRunOptionsPtr(run_options)));
  }

  int chunk_valid_tokens = 0;
  if (audio_encoder_->GetOutputMaskBuffer() != nullptr) {
    // Lock and scan the encoder's output mask in place once. It gives the valid
    // token count and, when the adapter's mask input does not share the
    // encoder's buffer (host-memory adapter behind a device encoder), it is
    // copied directly into the adapter's mask input.
    auto& encoder_output_mask = *audio_encoder_->GetMutableOutputMaskBuffer();
    ABSL_ASSIGN_OR_RETURN(auto locked_encoder_mask,
                          LockTensorBufferAsSpan<uint8_t>(encoder_output_mask));
    chunk_valid_tokens = GetValidCount(locked_encoder_mask.span);
    if (audio_adapter_ != nullptr &&
        audio_adapter_->GetMaskBuffer() != nullptr &&
        audio_adapter_->GetMaskBuffer()->Get() != encoder_output_mask.Get()) {
      LITERT_RETURN_IF_ERROR(
          audio_adapter_->GetMutableMaskBuffer()->Write<uint8_t>(
              locked_encoder_mask.span));
    }
  } else {
    const int input_valid_tokens = spectrogram_mask.has_value()
                                       ? GetValidCount(*spectrogram_mask)
                                       : static_cast<int>(num_frames);
    chunk_valid_tokens =
        std::min(output_sequence_length_,
                 CeilIntDiv(input_valid_tokens, encoder_shrinking_factor_));
  }
  RET_CHECK_GE(chunk_valid_tokens, 0);
  RET_CHECK_LE(chunk_valid_tokens, output_sequence_length_);
  const size_t required_projected_elements =
      static_cast<size_t>(chunk_valid_tokens) *
      projected_audio_embedding_dimensions_;
  RET_CHECK_LE(required_projected_elements, projected_audio_embeddings.size())
      << "Projected audio embeddings slice too small for " << chunk_valid_tokens
      << " valid tokens.";
  if (!audio_embeddings.empty()) {
    const size_t required_audio_elements =
        static_cast<size_t>(chunk_valid_tokens) * audio_embedding_dimensions_;
    RET_CHECK_LE(required_audio_elements, audio_embeddings.size())
        << "Audio embeddings slice too small for " << chunk_valid_tokens
        << " valid tokens.";
  }
  auto& encoder_output = audio_encoder_->GetMutableOutputFeaturesBuffer();

  if (audio_adapter_ != nullptr) {
    auto& adapter_input = audio_adapter_->GetMutableFeaturesBuffer();

    LITERT_ASSIGN_OR_RETURN(auto encoder_type, encoder_output.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto adapter_type, adapter_input.TensorType());

    if (encoder_type.ElementType() == litert::ElementType::Float16 &&
        adapter_type.ElementType() == litert::ElementType::Float32) {
      LITERT_ASSIGN_OR_RETURN(
          auto encoder_lock_and_addr,
          TensorBufferScopedLock::Create<const tflite::half>(
              encoder_output, TensorBuffer::LockMode::kRead));
      const tflite::half* encoder_data = encoder_lock_and_addr.second;

      LITERT_ASSIGN_OR_RETURN(
          auto adapter_lock_and_addr,
          TensorBufferScopedLock::Create<float>(
              adapter_input, TensorBuffer::LockMode::kWrite));
      float* adapter_data = adapter_lock_and_addr.second;

      LITERT_ASSIGN_OR_RETURN(auto elements,
                              encoder_type.Layout().NumElements());

      for (size_t i = 0; i < elements; ++i) {
        adapter_data[i] = static_cast<float>(encoder_data[i]);
      }
    } else if (adapter_input.Get() != encoder_output.Get()) {
      LITERT_ASSIGN_OR_RETURN(
          auto encoder_lock_and_addr,
          TensorBufferScopedLock::Create<const uint8_t>(
              encoder_output, TensorBuffer::LockMode::kRead));
      LITERT_ASSIGN_OR_RETURN(
          auto adapter_lock_and_addr,
          TensorBufferScopedLock::Create<uint8_t>(
              adapter_input, TensorBuffer::LockMode::kWrite));
      LITERT_ASSIGN_OR_RETURN(auto packed_size, adapter_input.PackedSize());
      std::memcpy(adapter_lock_and_addr.second, encoder_lock_and_addr.second,
                  packed_size);
    }

    if (!audio_embeddings.empty()) {
      LITERT_RETURN_IF_ERROR(adapter_input.Read<float>(audio_embeddings.subspan(
          0, chunk_valid_tokens * audio_embedding_dimensions_)));
    }

    {
      ABSL_ASSIGN_OR_RETURN(std::optional<litert::Options> run_options,
                            CreateRunOptions(run_options_factory_));
      ScopedLatency scoped(latency_stats_, kAudioAdapterInferenceLatency);
      LITERT_RETURN_IF_ERROR(audio_adapter_->GetMutableCompiledModel().Run(
          audio_adapter_->GetMutableInputBuffers(),
          audio_adapter_->GetMutableOutputBuffers(),
          GetRunOptionsPtr(run_options)));
    }

    LITERT_RETURN_IF_ERROR(
        audio_adapter_->GetMutableOutputBuffers()[0].Read<float>(
            projected_audio_embeddings.subspan(
                0,
                chunk_valid_tokens * projected_audio_embedding_dimensions_)));
  } else {
    LITERT_ASSIGN_OR_RETURN(auto encoder_type, encoder_output.TensorType());
    if (encoder_type.ElementType() == litert::ElementType::Float16) {
      LITERT_ASSIGN_OR_RETURN(
          auto encoder_lock_and_addr,
          TensorBufferScopedLock::Create<const tflite::half>(
              encoder_output, TensorBuffer::LockMode::kRead));
      const tflite::half* encoder_data = encoder_lock_and_addr.second;
      const size_t total_elements =
          chunk_valid_tokens * projected_audio_embedding_dimensions_;
      for (size_t i = 0; i < total_elements; ++i) {
        projected_audio_embeddings[i] = static_cast<float>(encoder_data[i]);
      }
    } else {
      LITERT_RETURN_IF_ERROR(
          encoder_output.Read<float>(projected_audio_embeddings.subspan(
              0, chunk_valid_tokens * projected_audio_embedding_dimensions_)));
    }
  }

  if (audio_encoder_->IsStreaming()) {
    ABSL_RETURN_IF_ERROR(
        reinterpret_cast<AudioStreamingEncoder*>(audio_encoder_.get())
            ->SwapInternalStateBuffers());
  }
  return chunk_valid_tokens;
}

absl::StatusOr<ExecutorAudioData> AudioLiteRtCompiledModelExecutor::Encode(
    const TensorBuffer& spectrogram_tensor,
    const TensorBuffer& spectrogram_mask) {
  LITERT_ASSIGN_OR_RETURN(auto spectrogram_tensor_type,
                          spectrogram_tensor.TensorType());
  LITERT_ASSIGN_OR_RETURN(auto mask_tensor_type, spectrogram_mask.TensorType());

  const auto& spec_dims = spectrogram_tensor_type.Layout().Dimensions();
  const auto& mask_dims = mask_tensor_type.Layout().Dimensions();

  if (spec_dims.size() < 2) {
    return absl::InvalidArgumentError(
        "Spectrogram tensor must have at least 2 dimensions");
  }
  if (mask_dims.empty()) {
    return absl::InvalidArgumentError(
        "Mask tensor must have at least 1 dimension");
  }

  int spec_seq_len = spec_dims[spec_dims.size() - 2];
  int spec_feature_dim = spec_dims.back();
  int mask_seq_len = mask_dims[mask_dims.size() - 1];

  if (spec_seq_len != mask_seq_len) {
    return absl::InvalidArgumentError(
        absl::StrCat("Spectrogram sequence length (", spec_seq_len,
                     ") must match mask sequence length (", mask_seq_len, ")"));
  }

  if (spec_feature_dim != spectrogram_feature_dimensions_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Spectrogram feature dimension (", spec_feature_dim,
                     ") must match model expectation (",
                     spectrogram_feature_dimensions_, ")"));
  }

  ABSL_ASSIGN_OR_RETURN(auto locked_spectrogram,
                        LockTensorBufferAsSpan<float>(spectrogram_tensor));
  ABSL_ASSIGN_OR_RETURN(auto locked_mask,
                        LockTensorBufferAsSpan<uint8_t>(spectrogram_mask));
  // Only a single sequence is supported: the leading dimensions must have a
  // product of 1, so that the frame count matches the locked data.
  if (locked_spectrogram.span.size() !=
          static_cast<size_t>(spec_seq_len) * spectrogram_feature_dimensions_ ||
      locked_mask.span.size() != static_cast<size_t>(mask_seq_len)) {
    return absl::InvalidArgumentError(
        "Spectrogram and mask tensors must hold exactly one sequence.");
  }
  const int input_sequence_length = GetValidCount(locked_mask.span);
  return EncodeSpectrogramData(locked_spectrogram.span, locked_mask.span,
                               input_sequence_length);
}

absl::StatusOr<ExecutorAudioData> AudioLiteRtCompiledModelExecutor::Encode(
    const TensorBuffer& spectrogram_tensor) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, spectrogram_tensor.TensorType());
  const auto& dimensions = tensor_type.Layout().Dimensions();
  if (dimensions.size() < 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Spectrogram tensor must have at least 2 dimensions, but got ",
        dimensions.size()));
  }
  const int spec_seq_len = dimensions[dimensions.size() - 2];
  const int spec_feature_dim = dimensions.back();
  if (spec_feature_dim != spectrogram_feature_dimensions_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Spectrogram feature dimension (", spec_feature_dim,
                     ") must match model expectation (",
                     spectrogram_feature_dimensions_, ")"));
  }
  ABSL_ASSIGN_OR_RETURN(auto locked_spectrogram,
                        LockTensorBufferAsSpan<float>(spectrogram_tensor));
  // Only a single sequence is supported: the leading dimensions must have a
  // product of 1, so that the frame count matches the locked data.
  if (locked_spectrogram.span.size() !=
      static_cast<size_t>(spec_seq_len) * spectrogram_feature_dimensions_) {
    return absl::InvalidArgumentError(
        "Spectrogram tensor must hold exactly one sequence.");
  }
  return EncodeSpectrogramData(locked_spectrogram.span,
                               /*spectrogram_mask_span=*/std::nullopt,
                               spec_seq_len);
}

absl::StatusOr<ExecutorAudioData>
AudioLiteRtCompiledModelExecutor::EncodeSpectrogramData(
    absl::Span<const float> spectrogram_span,
    std::optional<absl::Span<const uint8_t>> spectrogram_mask_span,
    int input_sequence_length) {
  // If there are buffered spectrogram frames from the previous inference,
  // prepend them to the new frames.
  std::vector<float> combined_spectrogram;
  std::vector<uint8_t> combined_mask;
  if (!audio_encoder_->GetBufferedSpectrogram().empty() &&
      executor_settings_.GetAudioBufferingEnabled()) {
    auto& buffered_spectrogram =
        audio_encoder_->GetMutableBufferedSpectrogram();
    const int buffer_length =
        buffered_spectrogram.size() / spectrogram_feature_dimensions_;
    combined_spectrogram.reserve(buffered_spectrogram.size() +
                                 spectrogram_span.size());
    combined_spectrogram.assign(buffered_spectrogram.begin(),
                                buffered_spectrogram.end());
    combined_spectrogram.insert(combined_spectrogram.end(),
                                spectrogram_span.begin(),
                                spectrogram_span.end());
    spectrogram_span = combined_spectrogram;
    if (spectrogram_mask_span.has_value()) {
      combined_mask.reserve(buffer_length + spectrogram_mask_span->size());
      combined_mask.assign(buffer_length, 1);
      combined_mask.insert(combined_mask.end(), spectrogram_mask_span->begin(),
                           spectrogram_mask_span->end());
      spectrogram_mask_span = combined_mask;
    }
    input_sequence_length += buffer_length;
    buffered_spectrogram.clear();
  }

  // If buffering is enabled, we don't flush the spectrogram frames in the
  // Encode function.
  return EncodeSpecsAndMasks(
      spectrogram_span, spectrogram_mask_span, input_sequence_length,
      /*is_flush=*/!executor_settings_.GetAudioBufferingEnabled());
}

absl::StatusOr<ExecutorAudioData> AudioLiteRtCompiledModelExecutor::Flush() {
  // If no buffered spectrogram frames, return empty.
  if (audio_encoder_->GetBufferedSpectrogram().empty() ||
      !executor_settings_.GetAudioBufferingEnabled() ||
      !audio_encoder_->IsStreaming()) {
    ExecutorAudioData audio_data;
    audio_data.SetValidTokens(0);
    return audio_data;
  }

  // Process the remaining buffered spectrogram frames.
  auto& buffered_spectrogram = audio_encoder_->GetMutableBufferedSpectrogram();
  const int feature_dim = spectrogram_feature_dimensions_;
  const int total_frames = buffered_spectrogram.size() / feature_dim;

  return EncodeSpecsAndMasks(buffered_spectrogram,
                             /*spectrogram_mask_host_buffer=*/std::nullopt,
                             total_frames,
                             /*is_flush=*/true);
}

absl::StatusOr<ExecutorAudioData>
AudioLiteRtCompiledModelExecutor::EncodeSpecsAndMasks(
    absl::Span<const float> spectrogram_host_buffer,
    std::optional<absl::Span<const uint8_t>> spectrogram_mask_host_buffer,
    int total_frames, bool is_flush) {
  ScopedLatency scoped_total_latency(latency_stats_);
  const int feature_dim = spectrogram_feature_dimensions_;

  // Determine window parameters (same as Encode).
  int window_size = sequence_length_;
  int overlap_size = 0;
  int stride = window_size;
  if (audio_encoder_->IsStreaming()) {
    window_size = executor_properties_.streaming_chunk_size;
    overlap_size = executor_properties_.streaming_chunk_overlap_size;
    stride = window_size - overlap_size;
  }

  if (stride <= 0) {
    return absl::InternalError(
        "Invalid stride size (window_size <= overlap_size).");
  }

  // In streaming mode, buffer frames until we have at least one full window.
  // This prevents processing zero-padded partial windows which produce
  // different embeddings depending on chunk size. The remaining buffered
  // frames will be flushed via Flush() when InputAudioEnd is encountered.
  if (!is_flush && audio_encoder_->IsStreaming() &&
      total_frames < window_size &&
      executor_settings_.GetAudioBufferingEnabled()) {
    auto& buffered_spectrogram =
        audio_encoder_->GetMutableBufferedSpectrogram();
    buffered_spectrogram.insert(buffered_spectrogram.end(),
                                spectrogram_host_buffer.begin(),
                                spectrogram_host_buffer.end());
    // Return empty embeddings with 0 valid tokens.
    ExecutorAudioData audio_data;
    audio_data.SetValidTokens(0);
    return audio_data;
  }

  // The first chunk of a stream has no previous frames to use as the left
  // context of the subsampling convolution. Prepend `overlap_size` masked-out
  // zero frames, as the streaming encoder is exported and verified against
  // the non-streaming encoder. Without this padding, every chunk is shifted
  // by `overlap_size` frames relative to the non-streaming encoder.
  std::vector<float> padded_spectrogram;
  std::vector<uint8_t> padded_mask;
  absl::Span<const float> spectrogram = spectrogram_host_buffer;
  std::optional<absl::Span<const uint8_t>> spectrogram_mask =
      spectrogram_mask_host_buffer;
  if (audio_encoder_->IsStreaming() && overlap_size > 0 && total_frames > 0) {
    auto* streaming_encoder =
        static_cast<AudioStreamingEncoder*>(audio_encoder_.get());
    if (streaming_encoder->IsFirstChunk()) {
      padded_spectrogram.reserve(spectrogram_host_buffer.size() +
                                 overlap_size * feature_dim);
      padded_spectrogram.assign(overlap_size * feature_dim, 0.0f);
      padded_spectrogram.insert(padded_spectrogram.end(),
                                spectrogram_host_buffer.begin(),
                                spectrogram_host_buffer.end());
      if (spectrogram_mask_host_buffer.has_value()) {
        padded_mask.reserve(spectrogram_mask_host_buffer->size() +
                            overlap_size);
        padded_mask.assign(overlap_size, 0);
        padded_mask.insert(padded_mask.end(),
                           spectrogram_mask_host_buffer->begin(),
                           spectrogram_mask_host_buffer->end());
      } else {
        padded_mask.reserve(total_frames + overlap_size);
        padded_mask.assign(overlap_size, 0);
        padded_mask.insert(padded_mask.end(), total_frames, 1);
      }
      spectrogram = padded_spectrogram;
      spectrogram_mask = padded_mask;
      total_frames += overlap_size;
      streaming_encoder->SetIsFirstChunk(false);
    }
  }

  // Calculate N chunks.
  int N = 1;
  if (total_frames > window_size) {
    N = CeilIntDiv(total_frames - overlap_size, stride);
  }
  const int chunk_max_tokens = output_sequence_length_;
  const int max_tokens = N * chunk_max_tokens;

  // Create the final audio embeddings tensor upfront.
  LITERT_ASSIGN_OR_RETURN(
      auto projected_audio_embeddings_locked,
      CreateAndLockAudioTensor(max_tokens,
                               projected_audio_embedding_dimensions_));

  // If an adapter is present, the audio embeddings (conformer output)
  // are different from the final projected embeddings. We allocate a separate
  // buffer upfront to capture them.
  // If no adapter is present, they are identical, so we don't allocate now
  // and will just duplicate the final projected buffer at the end.
  std::optional<LockedTensor> audio_embeddings_locked;
  if (audio_adapter_ != nullptr) {
    LITERT_ASSIGN_OR_RETURN(
        auto locked,
        CreateAndLockAudioTensor(max_tokens, audio_embedding_dimensions_));
    audio_embeddings_locked = std::move(locked);
  }

  int total_valid_tokens = 0;
  int pos = 0;
  // If flush is enabled, process all the frames, and prevent the last chunk
  // containing only the overlapped information. If not flush, make sure each
  // chunk has a full window size.
  while (pos + window_size <= total_frames ||
         (is_flush && pos + overlap_size < total_frames)) {
    int chunk_len = std::min(window_size, total_frames - pos);
    auto spectrogram_slice =
        spectrogram.subspan(pos * feature_dim, chunk_len * feature_dim);
    std::optional<absl::Span<const uint8_t>> spectrogram_mask_slice;
    if (spectrogram_mask.has_value()) {
      spectrogram_mask_slice = spectrogram_mask->subspan(pos, chunk_len);
    }

    // Size each chunk's destination slice to the model's per-chunk output
    // capacity (capped to the remaining buffer) rather than estimating from
    // `(chunk_len - overlap_size) / encoder_shrinking_factor_`. For partial
    // flush windows whose overlap frames contribute to subsampling, the
    // encoder's output mask can emit one more valid token than that heuristic
    // predicts; undersizing the span caused `absl::Span::subspan` in
    // `EncodeInternal` to silently truncate the trailing token while still
    // advancing `total_valid_tokens`.
    const int current_chunk_capacity =
        std::min(chunk_max_tokens, max_tokens - total_valid_tokens);
    auto projected_audio_embeddings_slice = absl::MakeSpan(
        projected_audio_embeddings_locked.ptr +
            total_valid_tokens * projected_audio_embedding_dimensions_,
        static_cast<size_t>(current_chunk_capacity) *
            projected_audio_embedding_dimensions_);

    // Only construct the slice if audio_embeddings_locked is present.
    absl::Span<float> audio_embeddings_slice;
    if (audio_embeddings_locked.has_value()) {
      audio_embeddings_slice =
          absl::MakeSpan(audio_embeddings_locked->ptr +
                             total_valid_tokens * audio_embedding_dimensions_,
                         static_cast<size_t>(current_chunk_capacity) *
                             audio_embedding_dimensions_);
    }

    ABSL_ASSIGN_OR_RETURN(
        int chunk_valid_tokens,
        EncodeInternal(spectrogram_slice, spectrogram_mask_slice,
                       projected_audio_embeddings_slice,
                       audio_embeddings_slice));
    total_valid_tokens += chunk_valid_tokens;
    pos += stride;
  }

  // If there are remaining frames, buffer them for the next inference.
  if (!is_flush && pos < total_frames && audio_encoder_->IsStreaming() &&
      executor_settings_.GetAudioBufferingEnabled()) {
    auto& buffered_spectrogram =
        audio_encoder_->GetMutableBufferedSpectrogram();
    buffered_spectrogram.insert(buffered_spectrogram.end(),
                                spectrogram.begin() + pos * feature_dim,
                                spectrogram.end());
  } else {
    audio_encoder_->GetMutableBufferedSpectrogram().clear();
  }

  // Extract tensor buffers and unlock
  auto projected_audio_embeddings_tensor =
      std::move(projected_audio_embeddings_locked.tensor);
  std::optional<TensorBuffer> audio_embeddings_tensor;
  if (audio_embeddings_locked.has_value()) {
    audio_embeddings_tensor = std::move(audio_embeddings_locked->tensor);
  }

  projected_audio_embeddings_locked.lock.reset();
  if (audio_embeddings_locked.has_value()) {
    audio_embeddings_locked->lock.reset();
  }

  int buffer_tokens = std::max(1, total_valid_tokens);
  if (buffer_tokens != max_tokens) {
    LITERT_ASSIGN_OR_RETURN(
        projected_audio_embeddings_tensor,
        ShrinkAudioTensor(env_, projected_audio_embeddings_tensor,
                          buffer_tokens,
                          projected_audio_embedding_dimensions_));
  }

  // Shrink audio_embeddings_tensor if present. This is necessary because
  // when an adapter is present, the audio embeddings (conformer output)
  // are written to a separate buffer, which must similarly be shrunk to
  // buffer_tokens to match the final projected_audio_embeddings sequence
  // length.
  if (audio_embeddings_tensor.has_value()) {
    if (buffer_tokens != max_tokens) {
      LITERT_ASSIGN_OR_RETURN(
          *audio_embeddings_tensor,
          ShrinkAudioTensor(env_, *audio_embeddings_tensor, buffer_tokens,
                            audio_embedding_dimensions_));
    }
  } else {
    // If no adapter is present, the audio embeddings and projected embeddings
    // are identical, so we simply duplicate the shrunk projected buffer.
    LITERT_ASSIGN_OR_RETURN(audio_embeddings_tensor,
                            projected_audio_embeddings_tensor.Duplicate());
  }

  ExecutorAudioData audio_data;
  audio_data.SetProjectedAudioEmbeddings(
      std::move(projected_audio_embeddings_tensor));
  audio_data.SetAudioEmbeddings(std::move(*audio_embeddings_tensor));
  audio_data.SetValidTokens(total_valid_tokens);

  AccumulateStat(latency_stats_, kAudioNumClipsMetric, int64_t{1});
  AccumulateStat(latency_stats_, kAudioNumTokensMetric,
                 static_cast<int64_t>(total_valid_tokens));

  return audio_data;
}

absl::StatusOr<absl::flat_hash_map<absl::string_view, TensorBuffer>>
AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::BuildStateBuffersMap(
    StateBufferInitMode mode) const {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> state_buffers;
  for (const auto& [name, buffer] : input_buffers_map_) {
    if (!IsStreamingStateBufferName(name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto tensor_type, buffer.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto size, buffer.PackedSize());
    LITERT_ASSIGN_OR_RETURN(
        auto new_buffer,
        TensorBuffer::CreateManaged(env_, TensorBufferType::kHostMemory,
                                    tensor_type, size));
    if (mode == StateBufferInitMode::kCopyCurrent) {
      ABSL_RETURN_IF_ERROR(CopyBuffer(buffer, new_buffer));
    } else if (name == kPrevMaskName) {
      ABSL_RETURN_IF_ERROR(FillPrevMaskWithOnes(new_buffer));
    } else {
      LITERT_RETURN_IF_ERROR(new_buffer.Clear());
    }
    state_buffers.insert_or_assign(name, std::move(new_buffer));
  }
  return state_buffers;
}

absl::StatusOr<std::unique_ptr<AudioStreamingContext>>
AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::CreateNewContext() {
  ABSL_ASSIGN_OR_RETURN(
      auto state_buffers,
      BuildStateBuffersMap(StateBufferInitMode::kZeroAndOnesPrevMask));
  return std::make_unique<AudioStreamingContext>(std::move(state_buffers));
}

absl::StatusOr<std::unique_ptr<AudioStreamingContext>>
AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::CloneContext() {
  ABSL_ASSIGN_OR_RETURN(
      auto state_buffers,
      BuildStateBuffersMap(StateBufferInitMode::kCopyCurrent));
  auto audio_streaming_context =
      std::make_unique<AudioStreamingContext>(std::move(state_buffers));
  if (audio_buffering_enabled_) {
    audio_streaming_context->buffered_spectrogram() = buffered_spectrogram_;
  }
  audio_streaming_context->SetIsFirstChunk(is_first_chunk_);
  return audio_streaming_context;
}

absl::Status
AudioLiteRtCompiledModelExecutor::AudioStreamingEncoder::RestoreContext(
    std::unique_ptr<AudioStreamingContext> audio_streaming_context) {
  for (auto& [name, buffer] : audio_streaming_context->state_buffers()) {
    const auto it = input_buffers_map_.find(name);
    if (it == input_buffers_map_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("The Audio Streaming Encoder model must have a ", name,
                       " input buffer."));
    }
    if (!IsStreamingStateBufferName(name)) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(CopyBuffer(buffer, it->second));
  }
  if (audio_buffering_enabled_) {
    buffered_spectrogram_ = audio_streaming_context->buffered_spectrogram();
  }
  is_first_chunk_ = audio_streaming_context->IsFirstChunk();
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<AudioContext>>
AudioLiteRtCompiledModelExecutor::CreateNewContext() {
  if (!audio_encoder_->IsStreaming()) {
    return absl::UnimplementedError(
        "CreateNewContext is only supported for streaming models.");
  }
  return reinterpret_cast<AudioStreamingEncoder*>(audio_encoder_.get())
      ->CreateNewContext();
}

absl::StatusOr<std::unique_ptr<AudioContext>>
AudioLiteRtCompiledModelExecutor::CloneContext() {
  if (!audio_encoder_->IsStreaming()) {
    return absl::UnimplementedError(
        "CloneContext is only supported for streaming models.");
  }
  ABSL_ASSIGN_OR_RETURN(
      auto audio_encoder_context,
      reinterpret_cast<AudioStreamingEncoder*>(audio_encoder_.get())
          ->CloneContext());
  return std::move(audio_encoder_context);
}

absl::StatusOr<std::unique_ptr<AudioContext>>
AudioLiteRtCompiledModelExecutor::CloneContext(
    const AudioContext& audio_context) {
  if (!audio_encoder_->IsStreaming()) {
    return absl::UnimplementedError(
        "CloneContext is only supported for streaming models.");
  }
  const AudioStreamingContext& audio_streaming_context =
      static_cast<const AudioStreamingContext&>(audio_context);
  return audio_streaming_context.Clone();
}

absl::Status AudioLiteRtCompiledModelExecutor::RestoreContext(
    std::unique_ptr<AudioContext> audio_context) {
  if (!audio_encoder_->IsStreaming()) {
    return absl::UnimplementedError(
        "RestoreContext is only supported for streaming models.");
  }
  return reinterpret_cast<AudioStreamingEncoder*>(audio_encoder_.get())
      ->RestoreContext(std::unique_ptr<AudioStreamingContext>(
          static_cast<AudioStreamingContext*>(audio_context.release())));
}

absl::StatusOr<AudioLiteRtCompiledModelExecutor::LockedTensor>
AudioLiteRtCompiledModelExecutor::CreateAndLockAudioTensor(int num_tokens,
                                                           int dimensions) {
  RankedTensorType tensor_type(GetElementType<float>(),
                               Layout(Dimensions({1, num_tokens, dimensions})));
  LITERT_ASSIGN_OR_RETURN(auto tensor,
                          TensorBuffer::CreateManaged(
                              env_, TensorBufferType::kHostMemory, tensor_type,
                              num_tokens * dimensions * sizeof(float)));
  LITERT_RETURN_IF_ERROR(tensor.Clear());
  LITERT_ASSIGN_OR_RETURN(auto lock_and_ptr,
                          TensorBufferScopedLock::Create<float>(
                              tensor, TensorBuffer::LockMode::kWrite));
  return LockedTensor(std::move(tensor), std::move(lock_and_ptr.first),
                      lock_and_ptr.second);
}

absl::Status AudioLiteRtCompiledModelExecutor::StartProfiling() {
  latency_stats_ = ExecutorStats();
  if (audio_encoder_ != nullptr) {
    StartCompiledModelMetricsCollection(audio_encoder_->GetCompiledModel());
  }
  if (audio_adapter_ != nullptr) {
    StartCompiledModelMetricsCollection(audio_adapter_->GetCompiledModel());
  }
  return absl::OkStatus();
}

absl::StatusOr<ExecutorStats>
AudioLiteRtCompiledModelExecutor::StopProfiling() {
  if (!latency_stats_.has_value()) {
    return absl::FailedPreconditionError("Profiling has not been started.");
  }
  ExecutorStats stats = *std::move(latency_stats_);
  stats.module_name = kAudioModuleName;
  latency_stats_ = std::nullopt;
  if (audio_encoder_ != nullptr) {
    CollectCompiledModelMetrics(audio_encoder_->GetCompiledModel(), stats,
                                kAudioEncoderMetricsPrefix);
  }
  if (audio_adapter_ != nullptr) {
    CollectCompiledModelMetrics(audio_adapter_->GetCompiledModel(), stats,
                                kAudioAdapterMetricsPrefix);
  }
  return stats;
}

}  // namespace litert::lm
