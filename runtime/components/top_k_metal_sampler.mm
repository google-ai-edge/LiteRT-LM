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

#include "runtime/components/top_k_metal_sampler.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/metal/common.h"  // from @ml_drift
#include "ml_drift/metal/compute_task.h"  // from @ml_drift
#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "litert/cc/internal/litert_handle.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_event.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "ml_drift_delegate/delegate/custom_event_metal.h"  // from @litert
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/top_k_gpu_sampler.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

#define SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(expr, error_msg) \
  do {                                                          \
    auto status = (expr);                                       \
    if (!status.ok()) {                                         \
      if (error_msg) {                                          \
        *error_msg = strdup(status.ToString().c_str());         \
      }                                                         \
      return static_cast<int>(status.code());                   \
    }                                                           \
  } while (0)

namespace litert::lm {
namespace {

using ::litert::lm::proto::SamplerParameters;
using ::ml_drift::BHWC;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GPUOperation;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TensorToGrid;
using ::ml_drift::metal::ComputeTask;
using MetalEnv = ::ml_drift::metal::Environment;
using ::ml_drift::metal::CreateTensor;
using ::ml_drift::metal::GetFastestStorageType;
using ::ml_drift::metal::InferenceContext;
using ::ml_drift::metal::MetalSpatialTensor;

absl::Status InitComputeTask(MetalEnv* env, std::unique_ptr<GPUOperation>&& gpu_op,
                             ComputeTask* task) {
  ABSL_RETURN_IF_ERROR(gpu_op->AssembleCode(env->GetInfo()));
  task->Init(std::move(gpu_op), /*use_argument_buffer=*/false);
  return task->Compile(env);
}

absl::Status InitComputeTask(MetalEnv* env, GPUOperation&& operation, ComputeTask* task) {
  return InitComputeTask(env, std::make_unique<GPUOperation>(std::move(operation)), task);
}

GPUOperation CreateWriteParamsOp(const TensorDescriptor& dst, int params_count) {
  GPUOperation op;
  op.AddDstTensor("dst", dst);
  for (int i = 0; i < params_count; ++i) {
    const std::string param_name = absl::StrCat("param", i);
    if (dst.GetDataType() == DataType::kFloat32) {
      op.args_.AddFloat(param_name, 0);
    } else if (dst.GetDataType() == DataType::kInt32) {
      op.args_.AddInt(param_name, 0);
    }
  }
  if (dst.GetDataType() == DataType::kFloat32) {
    op.args_.AddFloat("zero_value", 0);
  } else if (dst.GetDataType() == DataType::kInt32) {
    op.args_.AddInt("zero_value", 0);
  }
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op.code_info_.uses_global_id = true;

  std::string c;
  c += R"(
MAIN_FUNCTION($0) {
int X = ucl::GetGlobalId<0>();
int Y = ucl::GetGlobalId<1>();
int S = ucl::GetGlobalId<2>();
if (X != 0 || Y != 0 || S != 0) return;
args.dst::type result;
)";
  std::string postfixes[4] = {".x", ".y", ".z", ".w"};
  for (int s = 0; s < ::ml_drift::DivideRoundUp(params_count, 4); ++s) {
    for (int ch = 0; ch < 4; ++ch) {
      std::string param_name = absl::StrCat("args.param", s * 4 + ch);
      if (s * 4 + ch >= params_count) {
        param_name = "args.zero_value";
      }
      c += "  result" + postfixes[ch] + " = " + param_name + ";\n";
    }
    c += "  args.dst.Write(result, 0, 0, " + std::to_string(s) + ", 0);\n";
  }
  c += "}\n";
  op.code_ = std::move(c);
  return op;
}

absl::StatusOr<std::unique_ptr<MetalEnv>> CreateMetalEnvFromLiteRtEnv(const Environment& env) {
  LITERT_ASSIGN_OR_RETURN(auto env_options, env.GetOptions());

  id<MTLDevice> device = nullptr;
  auto device_option = env_options.GetOption(litert::EnvironmentOptions::Tag::kMetalDevice);
  if (device_option.HasValue()) {
    if (std::holds_alternative<void*>(*device_option)) {
      device = (__bridge id<MTLDevice>)(std::get<void*>(*device_option));
    }
  }

  if (!device) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
      return absl::UnavailableError("Failed to create Metal device.");
    }
  }

  return std::make_unique<MetalEnv>(device);
}

bool IsMetalBuffer(litert::TensorBufferType buffer_type) {
  return buffer_type == litert::TensorBufferType::kMetalBuffer ||
         buffer_type == litert::TensorBufferType::kMetalBufferFp16;
}

bool IsMetalTexture(litert::TensorBufferType buffer_type) {
  return buffer_type == litert::TensorBufferType::kMetalTexture ||
         buffer_type == litert::TensorBufferType::kMetalTextureFp16;
}

bool IsMetalFp16(litert::TensorBufferType buffer_type) {
  return buffer_type == litert::TensorBufferType::kMetalBufferFp16 ||
         buffer_type == litert::TensorBufferType::kMetalTextureFp16;
}

// Builds an ML Drift TensorDescriptor from a Metal TensorBuffer's type, buffer
// kind, and shape. Rejects non-Metal buffer types (and kMetalBufferPacked unless
// `allow_packed_buffer` is true and B == H == W == 1, where flat BHWC matches
// DSHWBC4), unsupported element types, ranks > 4, and non-positive dimensions.
absl::StatusOr<TensorDescriptor> GetTensorDescriptor(const TensorBuffer& tensor_buffer,
                                                     bool allow_packed_buffer = false) {
  LITERT_ASSIGN_OR_RETURN(const auto tensor_type, tensor_buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(const auto buffer_type, tensor_buffer.BufferType());

  TensorStorageType storage_type;
  if (IsMetalTexture(buffer_type)) {
    storage_type = TensorStorageType::kTexture2D;
  } else if (IsMetalBuffer(buffer_type) ||
             (allow_packed_buffer &&
              buffer_type == litert::TensorBufferType::kMetalBufferPacked)) {
    storage_type = TensorStorageType::kBuffer;
  } else {
    return absl::InvalidArgumentError(absl::StrCat("Unsupported Metal buffer type: ",
                                                   litert::BufferTypeToStringCC(buffer_type)));
  }

  DataType data_type;
  switch (tensor_type.ElementType()) {
    case litert::ElementType::Float32:
      data_type = IsMetalFp16(buffer_type) ? DataType::kFloat16 : DataType::kFloat32;
      break;
    case litert::ElementType::Float16:
      data_type = DataType::kFloat16;
      break;
    case litert::ElementType::Int32:
      data_type = DataType::kInt32;
      break;
    case litert::ElementType::Bool:
      data_type = DataType::kBool;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported tensor element type: ", static_cast<int>(tensor_type.ElementType())));
  }

  const auto dims = tensor_type.Layout().Dimensions();
  if (dims.size() > 4) {
    return absl::InvalidArgumentError(absl::StrCat("Unsupported tensor rank: ", dims.size()));
  }
  for (const int32_t dim : dims) {
    if (dim <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Tensor dimensions must be positive, got ", dim));
    }
  }
  // Match LiteRT's ML Drift delegate shape mapping (buffer_handler_utils.cc).
  BHWC shape;
  switch (dims.size()) {
    case 0:
      shape = BHWC(1, 1, 1, 1);
      break;
    case 1:
      shape = BHWC(dims[0], 1, 1, 1);
      break;
    case 2:
      shape = BHWC(dims[0], 1, 1, dims[1]);
      break;
    case 3:
      shape = BHWC(dims[0], 1, dims[1], dims[2]);
      break;
    case 4:
      shape = BHWC(dims[0], dims[1], dims[2], dims[3]);
      break;
  }
  if (buffer_type == litert::TensorBufferType::kMetalBufferPacked &&
      (shape.b != 1 || shape.h != 1 || shape.w != 1)) {
    return absl::InvalidArgumentError(
        absl::StrCat("kMetalBufferPacked is only supported when B == H == W == 1, got BHWC(",
                     shape.b, ", ", shape.h, ", ", shape.w, ", ", shape.c, ")."));
  }
  const uint64_t slices = static_cast<uint64_t>(::ml_drift::DivideRoundUp(shape.c, 4));
  const uint64_t pixel_bytes = 4 * static_cast<uint64_t>(::ml_drift::SizeOf(data_type));
  uint64_t total_bytes = pixel_bytes;
  for (const uint64_t factor : {static_cast<uint64_t>(shape.b), static_cast<uint64_t>(shape.h),
                                static_cast<uint64_t>(shape.w), slices}) {
    if (factor > std::numeric_limits<uint64_t>::max() / total_bytes) {
      return absl::InvalidArgumentError("Tensor storage size overflows uint64_t.");
    }
    total_bytes *= factor;
  }
  TensorDescriptor td(data_type, storage_type,
                      shape.b == 1 ? ::ml_drift::Layout::kHWC : ::ml_drift::Layout::kBHWC);
  td.SetBHWCShape(shape);
  return td;
}

// Validates `tensor_buffer`'s underlying Metal resource against `expected_desc`
// and `required_texture_usage`, and wraps it in `shared_tensor` without copying.
absl::Status CreateSharedMetalTensor(const TensorBuffer& tensor_buffer,
                                     const TensorDescriptor& expected_desc,
                                     MetalSpatialTensor* shared_tensor,
                                     MTLTextureUsage required_texture_usage,
                                     bool allow_packed_buffer = false) {
  LITERT_ASSIGN_OR_RETURN(const auto buffer_type, tensor_buffer.BufferType());
  const TensorStorageType storage = expected_desc.GetStorageType();
  const bool is_texture = storage == TensorStorageType::kTexture2D && IsMetalTexture(buffer_type);
  const bool is_allowed_buffer =
      storage == TensorStorageType::kBuffer &&
      (IsMetalBuffer(buffer_type) ||
       (allow_packed_buffer && buffer_type == litert::TensorBufferType::kMetalBufferPacked));
  if (!is_texture && !is_allowed_buffer) {
    return absl::InvalidArgumentError(absl::StrCat("Incompatible Metal buffer type ",
                                                   litert::BufferTypeToStringCC(buffer_type),
                                                   " for expected storage type."));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t offset, tensor_buffer.Offset());
  if (offset != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Non-zero Metal tensor buffer offset is not supported: ", offset));
  }
  LITERT_ASSIGN_OR_RETURN(void* metal_handle, tensor_buffer.GetMetalBuffer());
  if (metal_handle == nullptr) {
    return absl::InvalidArgumentError("Metal tensor buffer returned null handle.");
  }

  if (is_texture) {
    id<MTLTexture> texture = (__bridge id<MTLTexture>)metal_handle;
    const std::vector<uint64_t> storage_dims = expected_desc.GetStorageDims();
    const MTLPixelFormat expected_format = ::ml_drift::metal::DataTypeToPixelFormat(
        expected_desc.GetDataType(), /*channels_count=*/4, /*normalized=*/false);
    if (storage_dims.size() < 2 || expected_format == MTLPixelFormatInvalid ||
        texture.textureType != MTLTextureType2D || texture.width != storage_dims[0] ||
        texture.height != storage_dims[1] || texture.pixelFormat != expected_format ||
        (texture.usage & required_texture_usage) != required_texture_usage) {
      return absl::InvalidArgumentError(
          "Metal texture dimensions, type, pixel format, or usage do not match tensor descriptor.");
    }
    return ::ml_drift::metal::CreateTensorSharedTexture(texture, expected_desc, shared_tensor);
  }

  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)metal_handle;
  if (buffer.length < expected_desc.GetMemorySizeInBytes()) {
    return absl::InvalidArgumentError(absl::StrCat("Metal buffer is too small: ", buffer.length,
                                                   " < ", expected_desc.GetMemorySizeInBytes()));
  }
  return ::ml_drift::metal::CreateTensorSharedBuffer(buffer, expected_desc, shared_tensor);
}

// Attempts to bind `logits_tensor`'s underlying Metal buffer or texture directly
// to `shared_logits_tensor` when its buffer type, data type, shape, and Metal
// resource size/format match `logits_tensor_desc`. Returns `true` on zero-copy
// binding, `false` when the caller should fall back to CPU upload, or an error
// if the Metal resource itself is invalid for `logits_tensor_desc`.
absl::StatusOr<bool> TryBindZeroCopyLogits(const TensorBuffer& logits_tensor,
                                           const TensorDescriptor& logits_tensor_desc,
                                           MetalSpatialTensor* shared_logits_tensor) {
  auto actual_desc = GetTensorDescriptor(logits_tensor);
  if (!actual_desc.ok()) {
    return false;
  }
  const DataType expected_logits_data_type = logits_tensor_desc.GetDataType();
  if (actual_desc->GetStorageType() != logits_tensor_desc.GetStorageType() ||
      actual_desc->GetDataType() != expected_logits_data_type ||
      actual_desc->GetBHWCShape() != logits_tensor_desc.GetBHWCShape()) {
    return false;
  }
  ABSL_RETURN_IF_ERROR(CreateSharedMetalTensor(
      logits_tensor, logits_tensor_desc, shared_logits_tensor, MTLTextureUsageShaderRead));
  return true;
}

// Validates `tensor_buffer` against `expected_desc` and wraps its underlying
// Metal resource into `shared_tensor` without copying.
absl::Status PrepareSharedMetalTensor(const TensorBuffer& tensor_buffer,
                                      const TensorDescriptor& expected_desc,
                                      MetalSpatialTensor* shared_tensor,
                                      MTLTextureUsage required_texture_usage) {
  // LiteRT Metal delegate allocates non-external model inputs (e.g. tokens,
  // input_pos) as kMetalBufferPacked backed by PHWC4-sized MTLBuffers;
  // GetTensorDescriptor restricts packed buffers to B == H == W == 1 (where flat
  // BHWC matches DSHWBC4), and CreateSharedMetalTensor verifies buffer length.
  ABSL_ASSIGN_OR_RETURN(const TensorDescriptor actual_desc,
                        GetTensorDescriptor(tensor_buffer, /*allow_packed_buffer=*/true));
  if (actual_desc.GetStorageType() != expected_desc.GetStorageType() ||
      actual_desc.GetDataType() != expected_desc.GetDataType() ||
      actual_desc.GetBHWCShape() != expected_desc.GetBHWCShape()) {
    return absl::InvalidArgumentError(
        "Input handling tensor descriptor does not match compiled input handling graph.");
  }
  return CreateSharedMetalTensor(tensor_buffer, expected_desc, shared_tensor,
                                 required_texture_usage, /*allow_packed_buffer=*/true);
}

// Waits for a command buffer to complete without putting the waiting thread to sleep on arm64.
//
// Unless TopKMetalSampler handles the input of the next decode step, nothing is queued behind the
// sampling, so the thread waiting for the sampled IDs also waits for the decode step that produced
// the logits, i.e. for most of every token. Any kernel-blocking wait (-[MTLCommandBuffer
// waitUntilCompleted], a mutex/condition variable, or std::atomic::wait) sleeps for that whole
// window, and iOS then moves the decode thread to the efficiency cores, where the CPU work between
// two decode steps, for which the GPU idles, takes several times longer: decode was 15-25% slower
// on iPhone 15 Pro. Spinning (e.g. on std::atomic::load) keeps the thread on its core but runs the
// core hot, so the device throttles sooner.
//
// On arm64, the thread therefore waits in WFE: the core idles in a low-power state until the
// completion handler wakes it up, and the thread stays runnable meanwhile. Wait() uses
// __builtin_arm_ldaex (LDAXR) rather than std::atomic::load (LDAR) so the load arms the core's
// exclusive monitor on `completed_` (which requires a raw integer pointer, hence __atomic_store_n).
// Other architectures keep calling -[MTLCommandBuffer waitUntilCompleted].
class CompletionWaiter {
 public:
#if defined(__aarch64__)
  // Must be created before `command_buffer` is committed.
  explicit CompletionWaiter(id<MTLCommandBuffer> command_buffer)
      : completed_(std::make_shared<uint32_t>(0)) {
    std::shared_ptr<uint32_t> completed = completed_;
    [command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
      __atomic_store_n(completed.get(), 1, __ATOMIC_RELEASE);
      __builtin_arm_sev();
    }];
  }

  // Returns once the command buffer has completed (no timeout: a committed command buffer cannot be
  // cancelled, so returning early would let callers reuse buffers the GPU is still writing).
  void Wait() const {
    // LDAXR arms the exclusive monitor for `completed_`. The store of the completion handler clears
    // it, which wakes up WFE, as does the SEV after the store.
    while (__builtin_arm_ldaex(completed_.get()) == 0) {
      __builtin_arm_wfe();
    }
    __builtin_arm_clrex();
  }

 private:
  // Set to 1 by the completion handler, which shares it.
  std::shared_ptr<uint32_t> completed_;
#else
  explicit CompletionWaiter(id<MTLCommandBuffer> command_buffer)
      : command_buffer_(command_buffer) {}

  void Wait() const { [command_buffer_ waitUntilCompleted]; }

 private:
  id<MTLCommandBuffer> command_buffer_;
#endif
};

}  // namespace

// static
absl::StatusOr<std::unique_ptr<TopKMetalSampler>> TopKMetalSampler::Create(
    Environment& env, int batch_size, int sequence_size, int vocab_size,
    std::optional<ActivationDataType> activation_data_type, SamplerParameters sampler_params) {
  RET_CHECK_GT(batch_size, 0) << "Batch size must be positive.";
  RET_CHECK_GT(vocab_size, 0) << "Vocabulary size must be positive.";
  sampler_params = NormalizeSamplerParams(std::move(sampler_params));

  ABSL_ASSIGN_OR_RETURN(auto metal_env, CreateMetalEnvFromLiteRtEnv(env));
  auto gpu_info = metal_env->GetInfo();

  ActivationDataType activation_data_type_copy;
  if (activation_data_type.has_value()) {
    activation_data_type_copy = *activation_data_type;
  } else {
    activation_data_type_copy =
        gpu_info.SupportsFP16() ? ActivationDataType::FLOAT16 : ActivationDataType::FLOAT32;
  }

  CreateGpuModelInfo create_info;
  if (activation_data_type_copy == ActivationDataType::FLOAT16) {
    create_info.precision = ::ml_drift::CalculationsPrecision::kF16;
  } else {
    create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
  }
  create_info.hints.Add(::ml_drift::ModelHints::kFastTuning);
  create_info.hints.Add(::ml_drift::ModelHints::kPreferTextureWeights);
  create_info.hints.Add(::ml_drift::ModelHints::kAllowSpecialKernels);
  create_info.storage_type = GetFastestStorageType(gpu_info);

  ::ml_drift::DataType logits_data_type = (activation_data_type_copy == ActivationDataType::FLOAT16)
                                              ? ::ml_drift::DataType::kFloat16
                                              : ::ml_drift::DataType::kFloat32;

  id<MTLCommandQueue> command_queue = nil;
  LITERT_ASSIGN_OR_RETURN(auto env_options, env.GetOptions());
  auto queue_option = env_options.GetOption(litert::EnvironmentOptions::Tag::kMetalCommandQueue);
  if (queue_option.HasValue()) {
    if (std::holds_alternative<void*>(*queue_option)) {
      command_queue = (__bridge id<MTLCommandQueue>)(std::get<void*>(*queue_option));
    }
  }

  TransformerConfig config = {
      .batch_size = batch_size,
      .sequence_size = sequence_size,
      .vocab_size = vocab_size,
      .max_top_k = sampler_params.k(),
  };

  // Don't take ownership of the caller's environment.
  auto [runtime_c_api, env_handle] = env.GetHolderForCApi();
  auto litert_env =
      litert::Environment::WrapCObject(runtime_c_api, env_handle, litert::OwnHandle::kNo);
  auto handler = absl::WrapUnique(new TopKMetalSampler(
      std::move(litert_env), std::move(metal_env), std::move(gpu_info), std::move(create_info),
      sampler_params, config, logits_data_type, command_queue));
  ABSL_RETURN_IF_ERROR(handler->Initialize());
  return handler;
}

absl::Status TopKMetalSampler::InitSampling() {
  GpuModelBuilder::TensorHandle src_logits;
  GpuModelBuilder::TensorHandle constraint_mask_handle;
  GpuModelBuilder::TensorHandle tokens_ids_handle;
  GpuModelBuilder::TensorHandle params_i32_handle;
  GpuModelBuilder::TensorHandle params_f32_handle;
  ABSL_ASSIGN_OR_RETURN(auto gpu_model, CreateSamplingModel(&src_logits, &constraint_mask_handle,
                                                            &params_i32_handle, &params_f32_handle,
                                                            &tokens_ids_handle, logits_data_type_));
  auto create_info_copy = create_info_;

  logits_id_ = src_logits.id;
  logits_tensor_desc_ = src_logits.tensor_desc;

  logits_metal_tensor_ = std::make_unique<MetalSpatialTensor>();
  ABSL_RETURN_IF_ERROR(
      CreateTensor(metal_env_->device(), logits_tensor_desc_, logits_metal_tensor_.get()));
  create_info_copy.external_mutable_tensors[logits_id_] = logits_tensor_desc_;

  constraint_mask_ = std::make_unique<MetalSpatialTensor>();
  ABSL_RETURN_IF_ERROR(CreateTensor(metal_env_->device(), constraint_mask_handle.tensor_desc,
                                    constraint_mask_.get()));
  std::vector<uint8_t> mask_data(constraint_mask_->GetMemorySizeInBytes(), 0);
  ABSL_RETURN_IF_ERROR(constraint_mask_->WriteData(
      command_queue_, mask_data.data(), /*wait_for_completion=*/true));
  create_info_copy.external_immutable_tensors[constraint_mask_handle.id] = constraint_mask_.get();

  tokens_ids_ = std::make_unique<MetalSpatialTensor>();
  ABSL_RETURN_IF_ERROR(
      CreateTensor(metal_env_->device(), GetTokensTensorDescriptor(), tokens_ids_.get()));

  staging_ids_buffer_ =
      [metal_env_->device() newBufferWithLength:tokens_ids_->GetMemorySizeInBytes()
                                        options:MTLResourceStorageModeShared];

  text_params_.params_i32 = std::make_unique<MetalSpatialTensor>();
  ABSL_RETURN_IF_ERROR(CreateTensor(metal_env_->device(), GetParamsTensorDescriptor(),
                                    text_params_.params_i32.get()));
  params_f32_ = std::make_unique<MetalSpatialTensor>();
  ABSL_RETURN_IF_ERROR(
      CreateTensor(metal_env_->device(), params_f32_handle.tensor_desc, params_f32_.get()));

  create_info_copy.external_immutable_tensors[params_i32_handle.id] = text_params_.params_i32.get();
  create_info_copy.external_immutable_tensors[params_f32_handle.id] = params_f32_.get();
  create_info_copy.external_immutable_tensors[tokens_ids_handle.id] = tokens_ids_.get();

  sampling_ = std::make_unique<InferenceContext>(InferenceContext());
  ABSL_RETURN_IF_ERROR(sampling_->InitFromGpuModel(create_info_copy, &gpu_model, metal_env_.get()));

  return InitHelperOps(metal_env_.get());
}

absl::Status TopKMetalSampler::InitHelperOps(MetalEnv* env) {
  if (text_params_.params_i32) {
    text_params_.write_i32_params = std::make_unique<ComputeTask>();
    ABSL_RETURN_IF_ERROR(
        InitComputeTask(env,
                        CreateWriteParamsOp(text_params_.params_i32->GetDescriptor(),
                                            text_params_.params_i32->Channels()),
                        text_params_.write_i32_params.get()));
  }
  if (params_f32_) {
    write_f32_params_ = std::make_unique<ComputeTask>();
    ABSL_RETURN_IF_ERROR(InitComputeTask(
        env, CreateWriteParamsOp(params_f32_->GetDescriptor(), params_f32_->Channels()),
        write_f32_params_.get()));
  }
  return absl::OkStatus();
}

absl::Status TopKMetalSampler::ExecuteUpdateIntParams(id<MTLCommandBuffer> command_buffer,
                                                      TransformerParams& params,
                                                      const LlmRuntimeParams& param_vals) {
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  ABSL_RETURN_IF_ERROR(params.write_i32_params->SetDstTensor(params.params_i32.get(), 0));
  ABSL_RETURN_IF_ERROR(params.write_i32_params->SetInt(
      absl::StrCat("param", LlmRuntimeParams::kTopKIndex), param_vals.topk));
  ABSL_RETURN_IF_ERROR(params.write_i32_params->UpdateParams());

  params.write_i32_params->Encode(encoder);
  [encoder endEncoding];
  return absl::OkStatus();
}

absl::Status TopKMetalSampler::ExecuteUpdateParams(id<MTLCommandBuffer> command_buffer,
                                                   MetalSpatialTensor* tensor,
                                                   const std::vector<float>& params) {
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  ABSL_RETURN_IF_ERROR(write_f32_params_->SetDstTensor(tensor, 0));
  for (int i = 0; i < params.size(); ++i) {
    const std::string param_name = absl::StrCat("param", i);
    ABSL_RETURN_IF_ERROR(write_f32_params_->SetFloat(param_name, params[i]));
  }
  ABSL_RETURN_IF_ERROR(write_f32_params_->UpdateParams());
  write_f32_params_->Encode(encoder);
  [encoder endEncoding];
  return absl::OkStatus();
}

absl::Status TopKMetalSampler::SampleToIdAndScoreBuffer(const TensorBuffer& logits_tensor,
                                                        TensorBuffer& ids_tensor,
                                                        TensorBuffer* scores_tensor,
                                                        absl::Span<const float> uniforms) {
  RET_CHECK_EQ(scores_tensor, nullptr) << "This backend does not support scoring for now.";
  // Check the uniforms before any GPU work, so that invalid ones fail the call without side
  // effects.
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> float_params,
                        CreateFloatParams(sampler_params_, uniforms, params_f32_->Channels()));

  @autoreleasepool {
    // Try direct Metal memory access (buffer or texture) to avoid CPU roundtrip.
    MetalSpatialTensor shared_logits_tensor;
    ABSL_ASSIGN_OR_RETURN(
        const bool use_zero_copy,
        TryBindZeroCopyLogits(logits_tensor, logits_tensor_desc_, &shared_logits_tensor));
    if (use_zero_copy) {
      ABSL_RETURN_IF_ERROR(sampling_->SetTensor(logits_id_, &shared_logits_tensor));
    }

    // Fallback to CPU repack + upload if zero-copy is not possible:
    // 1) TensorBufferScopedLock(kRead) waits on any event attached to `logits_tensor`.
    // 2) WriteData() synchronously copies `upload_desc` into a Metal staging buffer and
    //    commits its blit on `command_queue_` before `command_buffer` is created below,
    //    so Metal's FIFO queue ordering guarantees the upload completes before sampling.
    if (!use_zero_copy) {
      LITERT_ASSIGN_OR_RETURN(auto tensor_type, logits_tensor.TensorType());
      TensorDescriptor upload_desc = logits_tensor_desc_;
      const DataType upload_data_type = upload_desc.GetDataType();
      // TensorDescriptor::UploadData(const float*) converts Float32 to either kFloat32 or
      // kFloat16, whereas UploadData(const ml_drift::half*) only supports kFloat16 (it does
      // not widen half to kFloat32).
      const bool is_f32 =
          tensor_type.ElementType() == litert::ElementType::Float32 &&
          (upload_data_type == DataType::kFloat32 || upload_data_type == DataType::kFloat16);
      const bool is_f16 = tensor_type.ElementType() == litert::ElementType::Float16 &&
                          upload_data_type == DataType::kFloat16;
      if (!is_f32 && !is_f16) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported logits element type: ", static_cast<int>(tensor_type.ElementType())));
      }
      const int64_t expected_elements = upload_desc.GetBHWDCShape().DimensionsProduct();
      LITERT_ASSIGN_OR_RETURN(const size_t actual_elements, tensor_type.Layout().NumElements());
      LITERT_ASSIGN_OR_RETURN(const size_t packed_size, logits_tensor.PackedSize());
      const size_t element_size = is_f32 ? sizeof(float) : sizeof(::ml_drift::half);
      if (expected_elements <= 0 ||
          actual_elements != static_cast<size_t>(expected_elements) ||
          packed_size / element_size < static_cast<size_t>(expected_elements)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Logits tensor size mismatch: expected ", expected_elements, " elements (",
            static_cast<size_t>(expected_elements) * element_size, " bytes), got ", actual_elements,
            " elements (", packed_size, " packed bytes)."));
      }
      LITERT_ASSIGN_OR_RETURN(
          auto lock_and_addr,
          TensorBufferScopedLock::Create(logits_tensor, TensorBuffer::LockMode::kRead));
      if (lock_and_addr.second == nullptr) {
        return absl::InvalidArgumentError("Locked logits tensor buffer returned null address.");
      }
      if (is_f32) {
        upload_desc.UploadData(static_cast<const float*>(lock_and_addr.second));
      } else {
        upload_desc.UploadData(static_cast<const ::ml_drift::half*>(lock_and_addr.second));
      }
      ABSL_RETURN_IF_ERROR(logits_metal_tensor_->WriteData(
          command_queue_, upload_desc.GetData().data(), /*wait_for_completion=*/false));
      ABSL_RETURN_IF_ERROR(sampling_->SetTensor(logits_id_, logits_metal_tensor_.get()));
    }

    // Use persistent command queue
    id<MTLCommandBuffer> command_buffer = [command_queue_ commandBuffer];

    if (use_zero_copy && logits_tensor.IsMetalMemory() && logits_tensor.HasEvent()) {
      LITERT_ASSIGN_OR_RETURN(auto event, logits_tensor.GetEvent());
      LITERT_ASSIGN_OR_RETURN(void* native_event, event.GetCustomNativeEvent());
      static_cast<litert::ml_drift::CustomEventMetal*>(native_event)->EncodeWait(command_buffer);
    }

    // Update params
    ABSL_RETURN_IF_ERROR(ExecuteUpdateIntParams(command_buffer, text_params_,
                                                CreateLlmRuntimeParams(sampler_params_)));
    ABSL_RETURN_IF_ERROR(ExecuteUpdateParams(command_buffer, params_f32_.get(), float_params));

    // Execute sampling
    sampling_->EncodeWithCommandBuffer(command_buffer);

    // Copy results to staging buffer
    id<MTLBlitCommandEncoder> blit_encoder = [command_buffer blitCommandEncoder];
    [blit_encoder copyFromBuffer:tokens_ids_->GetBufferHandle()
                    sourceOffset:0
                        toBuffer:staging_ids_buffer_
               destinationOffset:0
                            size:tokens_ids_->GetMemorySizeInBytes()];
    [blit_encoder endEncoding];

    // Encode next input handling if available.
    const bool handles_input = HandlesInput();
    litert::ml_drift::CustomEventMetal* sampling_done_event = nullptr;
    if (handles_input) {
      sampling_done_event = new litert::ml_drift::CustomEventMetal(metal_env_->device());
      sampling_done_event->EncodeSignal(command_buffer);

      input_handling_->EncodeWithCommandBuffer(command_buffer);
      // Associate input_handling_done_event to next_ids_tensor, i.e. to signal the event to the
      // beginning of next decode step when next_ids_tensor_ is ready to read.
      auto* input_handling_done_event =
          new litert::ml_drift::CustomEventMetal(metal_env_->device());
      input_handling_done_event->EncodeSignal(command_buffer);
      LITERT_ASSIGN_OR_RETURN(auto litert_event, litert::Event::CreateManaged(
                                                     litert_env_, litert::Event::Type::kCustom));
      // Pass the ownership of input_handling_done_event to litert_event.
      litert_event.SetCustomEvent(input_handling_done_event);
      input_handling_done_event->Release(input_handling_done_event);  // Decrement the refcount.
      LITERT_RETURN_IF_ERROR(next_ids_tensor_.has_value());
      next_ids_tensor_->SetEvent(std::move(litert_event));
    }

    // Without input handling, this thread waits for the decode step that produced the logits too.
    std::optional<CompletionWaiter> completion_waiter;
    if (!handles_input) {
      completion_waiter.emplace(command_buffer);
    }
    [command_buffer commit];

    if (handles_input) {
      int ret = run_inference_func_(run_inference_arg_);
      if (ret != 0) {
        sampling_done_event->Release(sampling_done_event);
        return absl::Status(static_cast<absl::StatusCode>(ret), "Failed to run inference.");
      }
      // Wait for sampling complete before reading back results
      sampling_done_event->Wait(sampling_done_event, /*timeout_in_ms=*/-1);
      sampling_done_event->Release(sampling_done_event);  // Decrement the refcount.
    } else {
      // Wait for all GPU work to complete before reading back results.
      completion_waiter->Wait();
    }
  }

  // Download results
  LITERT_ASSIGN_OR_RETURN(auto lock_and_addr, TensorBufferScopedLock::Create(
                                                  ids_tensor, TensorBuffer::LockMode::kWrite));
  auto* ids_data = lock_and_addr.second;
  ABSL_RETURN_IF_ERROR(DownloadSampledIds(ids_data));

  return absl::OkStatus();
}

absl::Status TopKMetalSampler::DownloadSampledIds(void* dst) {
  if (!tokens_ids_) {
    return absl::InternalError("tokens_ids_ tensor is not initialized.");
  }
  if (!staging_ids_buffer_) {
    return absl::InternalError("staging_ids_buffer_ is not initialized.");
  }
  memcpy(dst, [staging_ids_buffer_ contents], tokens_ids_->GetMemorySizeInBytes());
  return absl::OkStatus();
}

bool TopKMetalSampler::CanHandleInput() const { return true; }

bool TopKMetalSampler::HandlesInput() const {
  return input_handling_ != nullptr && run_inference_func_ != nullptr;
}

absl::Status TopKMetalSampler::SetInferenceFuncAndInputTensors(
    int (*run_inference_func)(void* arg), void* arg, const TensorBuffer* ids_tensor,
    const TensorBuffer* prev_input_positions_tensor, const TensorBuffer* input_positions_tensor,
    const TensorBuffer* prev_mask_tensor, const TensorBuffer* mask_tensor,
    const TensorBuffer* prev_param_tensor, const TensorBuffer* param_tensor) {
  if (run_inference_func == nullptr) {
    run_inference_func_ = nullptr;
    run_inference_arg_ = nullptr;
    next_ids_tensor_.reset();
    return absl::OkStatus();
  }

  LITERT_RETURN_IF_ERROR(ids_tensor != nullptr);
  LITERT_RETURN_IF_ERROR(prev_input_positions_tensor != nullptr);
  LITERT_RETURN_IF_ERROR(input_positions_tensor != nullptr);
  if (mask_tensor == nullptr) {
    LITERT_RETURN_IF_ERROR(prev_mask_tensor == nullptr);
  } else {
    LITERT_RETURN_IF_ERROR(prev_mask_tensor != nullptr);
  }
  if (param_tensor == nullptr) {
    LITERT_RETURN_IF_ERROR(prev_param_tensor == nullptr);
  } else {
    LITERT_RETURN_IF_ERROR(prev_param_tensor != nullptr);
  }

  const bool has_mask = mask_tensor != nullptr;
  const bool has_param = param_tensor != nullptr;

  std::unique_ptr<::ml_drift::metal::InferenceContext> new_input_handling;
  std::vector<::ml_drift::ValueId> new_input_handling_ids;
  std::vector<TensorDescriptor> new_input_handling_descs;
  if (input_handling_ == nullptr) {
    ABSL_ASSIGN_OR_RETURN(const TensorDescriptor ids_desc,
                          GetTensorDescriptor(*ids_tensor, /*allow_packed_buffer=*/true));
    ABSL_ASSIGN_OR_RETURN(
        const TensorDescriptor input_pos_desc,
        GetTensorDescriptor(*input_positions_tensor, /*allow_packed_buffer=*/true));
    TensorDescriptor mask_desc;
    if (has_mask) {
      ABSL_ASSIGN_OR_RETURN(mask_desc,
                            GetTensorDescriptor(*mask_tensor, /*allow_packed_buffer=*/true));
    }
    TensorDescriptor param_desc;
    if (has_param) {
      ABSL_ASSIGN_OR_RETURN(param_desc,
                            GetTensorDescriptor(*param_tensor, /*allow_packed_buffer=*/true));
    }

    ::ml_drift::GpuModelBuilder::TensorHandle last_output_token_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle input_token_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle prev_input_position_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle input_position_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle prev_mask_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle mask_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle prev_param_handle;
    ::ml_drift::GpuModelBuilder::TensorHandle param_handle;
    ABSL_ASSIGN_OR_RETURN(
        auto input_handling_model,
        CreateInputHandlingModel(
            tokens_ids_->GetDescriptor(), ids_desc, input_pos_desc, mask_desc, param_desc,
            &last_output_token_handle, &input_token_handle, &prev_input_position_handle,
            &input_position_handle, has_mask ? &prev_mask_handle : nullptr,
            has_mask ? &mask_handle : nullptr, has_param ? &prev_param_handle : nullptr,
            has_param ? &param_handle : nullptr));

    ::ml_drift::CreateGpuModelInfo input_handling_create_info = create_info_;
    input_handling_create_info.external_immutable_tensors.clear();
    input_handling_create_info.external_mutable_tensors.clear();
    input_handling_create_info.external_mutable_tensors[last_output_token_handle.id] =
        last_output_token_handle.tensor_desc;
    input_handling_create_info.external_mutable_tensors[input_token_handle.id] =
        input_token_handle.tensor_desc;
    input_handling_create_info.external_mutable_tensors[prev_input_position_handle.id] =
        prev_input_position_handle.tensor_desc;
    input_handling_create_info.external_mutable_tensors[input_position_handle.id] =
        input_position_handle.tensor_desc;
    if (has_mask) {
      input_handling_create_info.external_mutable_tensors[prev_mask_handle.id] =
          prev_mask_handle.tensor_desc;
      input_handling_create_info.external_mutable_tensors[mask_handle.id] = mask_handle.tensor_desc;
    }
    if (has_param) {
      input_handling_create_info.external_mutable_tensors[prev_param_handle.id] =
          prev_param_handle.tensor_desc;
      input_handling_create_info.external_mutable_tensors[param_handle.id] =
          param_handle.tensor_desc;
    }

    new_input_handling = std::make_unique<::ml_drift::metal::InferenceContext>();
    ABSL_RETURN_IF_ERROR(new_input_handling->InitFromGpuModel(
        input_handling_create_info, &input_handling_model, metal_env_.get()));
    new_input_handling_ids = {last_output_token_handle.id, input_token_handle.id,
                              prev_input_position_handle.id, input_position_handle.id};
    new_input_handling_descs = {ids_desc, input_pos_desc, input_pos_desc};
    if (has_mask) {
      new_input_handling_ids.push_back(prev_mask_handle.id);
      new_input_handling_ids.push_back(mask_handle.id);
      new_input_handling_descs.push_back(mask_desc);
      new_input_handling_descs.push_back(mask_desc);
    }
    if (has_param) {
      new_input_handling_ids.push_back(prev_param_handle.id);
      new_input_handling_ids.push_back(param_handle.id);
      new_input_handling_descs.push_back(param_desc);
      new_input_handling_descs.push_back(param_desc);
    }
  } else if (has_mask != input_handling_has_mask_ || has_param != input_handling_has_param_) {
    return absl::InvalidArgumentError(
        "Optional input handling tensors (mask/param) cannot change after initialization.");
  }

  ::ml_drift::metal::InferenceContext& target_input_handling =
      new_input_handling ? *new_input_handling : *input_handling_;
  const std::vector<::ml_drift::ValueId>& target_ids =
      new_input_handling ? new_input_handling_ids : input_handling_ids_;
  const std::vector<TensorDescriptor>& target_descs =
      new_input_handling ? new_input_handling_descs : input_handling_descs_;

  struct InputTensorBinding {
    const TensorBuffer* buffer;
    MTLTextureUsage required_texture_usage;
  };
  std::vector<InputTensorBinding> input_bindings = {
      {ids_tensor, MTLTextureUsageShaderWrite},
      {prev_input_positions_tensor, MTLTextureUsageShaderRead},
      {input_positions_tensor, MTLTextureUsageShaderWrite},
  };
  if (has_mask) {
    input_bindings.push_back({prev_mask_tensor, MTLTextureUsageShaderRead});
    input_bindings.push_back({mask_tensor, MTLTextureUsageShaderWrite});
  }
  if (has_param) {
    input_bindings.push_back({prev_param_tensor, MTLTextureUsageShaderRead});
    input_bindings.push_back({param_tensor, MTLTextureUsageShaderWrite});
  }

  // Validate and wrap all Metal tensors before mutating `target_input_handling` so an early
  // error cannot leave dangling tensor pointers in an existing `input_handling_` context.
  std::vector<::ml_drift::metal::MetalSpatialTensor> new_shared_tensors(input_bindings.size());
  for (size_t i = 0; i < input_bindings.size(); ++i) {
    ABSL_RETURN_IF_ERROR(PrepareSharedMetalTensor(*input_bindings[i].buffer, target_descs[i],
                                                  &new_shared_tensors[i],
                                                  input_bindings[i].required_texture_usage));
  }

  // Disable input handling on any partial SetTensor failure when re-binding an existing
  // `input_handling_` context so stale pointers to destroyed `new_shared_tensors` are never used.
  auto disable_input_handling_on_error = [&]() {
    if (!new_input_handling) {
      run_inference_func_ = nullptr;
      run_inference_arg_ = nullptr;
      next_ids_tensor_.reset();
    }
  };
  if (absl::Status status = target_input_handling.SetTensor(target_ids[0], tokens_ids_.get());
      !status.ok()) {
    disable_input_handling_on_error();
    return status;
  }
  for (size_t i = 0; i < new_shared_tensors.size(); ++i) {
    if (absl::Status status =
            target_input_handling.SetTensor(target_ids[i + 1], &new_shared_tensors[i]);
        !status.ok()) {
      disable_input_handling_on_error();
      return status;
    }
  }
  if (new_input_handling) {
    input_handling_ = std::move(new_input_handling);
    input_handling_ids_ = std::move(new_input_handling_ids);
    input_handling_descs_ = std::move(new_input_handling_descs);
    input_handling_has_mask_ = has_mask;
    input_handling_has_param_ = has_param;
  }
  shared_tensors_ = std::move(new_shared_tensors);
  next_ids_tensor_ = TensorBuffer::WrapCObject(
      litert_env_.GetHolder(), ids_tensor->Get(), litert::OwnHandle::kNo);
  run_inference_func_ = run_inference_func;
  run_inference_arg_ = arg;

  return absl::OkStatus();
}

}  // namespace litert::lm

// C API implementations for TopKMetalSampler.

namespace {

using SamplerHandle = litert::lm::TopKGpuSamplerCApiHandle<litert::lm::TopKMetalSampler>;

SamplerHandle* AsHandle(LiteRtTopKMetalSampler_Sampler* sampler) {
  return reinterpret_cast<SamplerHandle*>(sampler);
}

}  // namespace

int LiteRtTopKMetalSampler_Create(
    const struct LiteRtRuntimeCApiStruct* runtime_c_api, LiteRtEnvironment env, int batch_size,
    int sequence_size, int vocab_size,
    const LiteRtTopKMetalSampler_ActivationDataType* activation_data_type,
    const LiteRtTopKMetalSampler_SamplerParameters* sampler_params,
    LiteRtTopKMetalSampler_Sampler** sampler_out, char** error_msg) {
  if (!runtime_c_api) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Input LiteRT C API not provided."), error_msg);
  }
  if (!env) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Input LiteRT Environment not provided."), error_msg);
  }
  if (!sampler_out) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Output sampler pointer not provided."), error_msg);
  }
  auto cpp_env = litert::Environment::WrapCObject(runtime_c_api, env, litert::OwnHandle::kNo);
  litert::lm::proto::SamplerParameters cpp_sampler_params;
  if (sampler_params) {
    cpp_sampler_params =
        *reinterpret_cast<const litert::lm::proto::SamplerParameters*>(sampler_params);
  }
  std::optional<litert::lm::ActivationDataType> cpp_activation_data_type =
      activation_data_type
          ? std::make_optional(
                *reinterpret_cast<const litert::lm::ActivationDataType*>(activation_data_type))
          : std::nullopt;

  const int seed = cpp_sampler_params.seed();
  auto sampler = litert::lm::TopKMetalSampler::Create(
      cpp_env, batch_size, sequence_size, vocab_size, std::move(cpp_activation_data_type),
      std::move(cpp_sampler_params));
  SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(sampler.status(), error_msg);
  *sampler_out = reinterpret_cast<LiteRtTopKMetalSampler_Sampler*>(
      new SamplerHandle{.sampler = *std::move(sampler),
                        .legacy_rand_gen = std::make_shared<std::default_random_engine>(seed)});
  return 0;
}

void LiteRtTopKMetalSampler_Destroy(LiteRtTopKMetalSampler_Sampler* sampler) {
  delete AsHandle(sampler);
}

namespace {

// Implements `LiteRtTopKMetalSampler_SampleToIdAndScoreBuffer()`, which draws the uniforms
// from the handle's legacy generator, and, if `uniforms` is set,
// `LiteRtTopKMetalSampler_SampleToIdAndScoreBufferWithUniforms()`.
// `std::nullopt` makes it draw from that generator. A span, even an empty one, is
// passed on as the caller's uniforms.
int SampleToIdAndScoreBufferImpl(LiteRtTopKMetalSampler_Sampler* sampler,
                                 LiteRtTensorBuffer logits_tensor, LiteRtTensorBuffer ids_tensor,
                                 const LiteRtTensorBuffer* scores_tensor,
                                 std::optional<absl::Span<const float>> uniforms,
                                 char** error_msg) {
  if (!sampler) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(absl::InvalidArgumentError("Sampler not provided."),
                                           error_msg);
  }
  auto* cpp_sampler = AsHandle(sampler)->sampler.get();
  if (!logits_tensor) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Input logits tensor not provided."), error_msg);
  }
  if (!ids_tensor) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Input ids tensor not provided."), error_msg);
  }
  auto env_holder = cpp_sampler->GetEnvironment().GetHolder();
  auto cpp_logits_tensor =
      litert::TensorBuffer::WrapCObject(env_holder, logits_tensor, litert::OwnHandle::kNo);
  auto cpp_ids_tensor =
      litert::TensorBuffer::WrapCObject(env_holder, ids_tensor, litert::OwnHandle::kNo);
  std::optional<litert::TensorBuffer> cpp_scores_tensor;
  if (scores_tensor) {
    cpp_scores_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, *scores_tensor, litert::OwnHandle::kNo);
  }
  litert::TensorBuffer* cpp_scores = cpp_scores_tensor ? &*cpp_scores_tensor : nullptr;
  std::vector<float> legacy_uniforms;
  if (!uniforms.has_value()) {
    legacy_uniforms = cpp_sampler->DrawLegacyUniforms(*AsHandle(sampler)->legacy_rand_gen);
    uniforms = legacy_uniforms;
  }
  SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
      cpp_sampler->SampleToIdAndScoreBuffer(cpp_logits_tensor, cpp_ids_tensor, cpp_scores,
                                            *uniforms),
      error_msg);
  return 0;
}

}  // namespace

int LiteRtTopKMetalSampler_SampleToIdAndScoreBuffer(LiteRtTopKMetalSampler_Sampler* sampler,
                                                    LiteRtTensorBuffer logits_tensor,
                                                    LiteRtTensorBuffer ids_tensor,
                                                    const LiteRtTensorBuffer* scores_tensor,
                                                    char** error_msg) {
  return SampleToIdAndScoreBufferImpl(sampler, logits_tensor, ids_tensor, scores_tensor,
                                      /*uniforms=*/std::nullopt, error_msg);
}

int LiteRtTopKMetalSampler_SampleToIdAndScoreBufferWithUniforms(
    LiteRtTopKMetalSampler_Sampler* sampler, LiteRtTensorBuffer logits_tensor,
    LiteRtTensorBuffer ids_tensor, const LiteRtTensorBuffer* scores_tensor, const float* uniforms,
    int num_uniforms, char** error_msg) {
  if (num_uniforms < 0) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError(
            absl::StrCat("num_uniforms must not be negative, but got ", num_uniforms, ".")),
        error_msg);
  }
  if (uniforms == nullptr && num_uniforms > 0) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError(
            absl::StrCat("uniforms is null, but num_uniforms is ", num_uniforms, ".")),
        error_msg);
  }
  return SampleToIdAndScoreBufferImpl(sampler, logits_tensor, ids_tensor, scores_tensor,
                                      absl::Span<const float>(uniforms, num_uniforms), error_msg);
}

int LiteRtTopKMetalSampler_UpdateConfig(
    LiteRtTopKMetalSampler_Sampler* sampler,
    const LiteRtTopKMetalSampler_SamplerParameters* sampler_params, int batch_size,
    void* rand_gen_shared_ptr, char** error_msg) {
  if (!sampler) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(absl::InvalidArgumentError("Sampler not provided."),
                                           error_msg);
  }
  auto* cpp_sampler = AsHandle(sampler)->sampler.get();
  if (!sampler_params) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
        absl::InvalidArgumentError("Sampler params not provided."), error_msg);
  }
  auto cpp_sampler_params =
      *reinterpret_cast<const litert::lm::proto::SamplerParameters*>(sampler_params);
  SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(cpp_sampler->UpdateConfig(cpp_sampler_params, batch_size),
                                         error_msg);
  // Only the C API entry point without uniforms uses the generator. Older runtimes pass a pointer
  // to a null `std::shared_ptr` when they have no generator; keep the current one then.
  if (rand_gen_shared_ptr != nullptr) {
    const auto& rand_gen =
        *static_cast<const std::shared_ptr<std::default_random_engine>*>(rand_gen_shared_ptr);
    if (rand_gen != nullptr) {
      AsHandle(sampler)->legacy_rand_gen = rand_gen;
    }
  }
  return 0;
}

int LiteRtTopKMetalSampler_CanHandleInput(LiteRtTopKMetalSampler_Sampler* sampler) {
  if (!sampler) {
    return false;
  }
  auto* cpp_sampler = AsHandle(sampler)->sampler.get();
  return cpp_sampler->CanHandleInput();
}

int LiteRtTopKMetalSampler_HandlesInput(LiteRtTopKMetalSampler_Sampler* sampler) {
  if (!sampler) {
    return false;
  }
  auto* cpp_sampler = AsHandle(sampler)->sampler.get();
  return cpp_sampler->HandlesInput();
}

int LiteRtTopKMetalSampler_SetInferenceFuncAndInputTensors(
    LiteRtTopKMetalSampler_Sampler* sampler, int (*run_inference_func)(void* arg), void* arg,
    LiteRtTensorBuffer ids_tensor, LiteRtTensorBuffer prev_input_positions_tensor,
    LiteRtTensorBuffer input_positions_tensor, LiteRtTensorBuffer prev_mask_tensor,
    LiteRtTensorBuffer mask_tensor, LiteRtTensorBuffer prev_param_tensor,
    LiteRtTensorBuffer param_tensor, char** error_msg) {
  if (!sampler) {
    SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(absl::InvalidArgumentError("Sampler not provided."),
                                           error_msg);
  }
  auto* cpp_sampler = AsHandle(sampler)->sampler.get();
  auto env_holder = cpp_sampler->GetEnvironment().GetHolder();
  std::optional<litert::TensorBuffer> cpp_ids_tensor;
  if (ids_tensor) {
    cpp_ids_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, ids_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_prev_input_positions_tensor;
  if (prev_input_positions_tensor) {
    cpp_prev_input_positions_tensor = litert::TensorBuffer::WrapCObject(
        env_holder, prev_input_positions_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_input_positions_tensor;
  if (input_positions_tensor) {
    cpp_input_positions_tensor = litert::TensorBuffer::WrapCObject(
        env_holder, input_positions_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_prev_mask_tensor;
  if (prev_mask_tensor) {
    cpp_prev_mask_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, prev_mask_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_mask_tensor;
  if (mask_tensor) {
    cpp_mask_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, mask_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_prev_param_tensor;
  if (prev_param_tensor) {
    cpp_prev_param_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, prev_param_tensor, litert::OwnHandle::kNo);
  }
  std::optional<litert::TensorBuffer> cpp_param_tensor;
  if (param_tensor) {
    cpp_param_tensor =
        litert::TensorBuffer::WrapCObject(env_holder, param_tensor, litert::OwnHandle::kNo);
  }
  SAMPLER_RETURN_AND_SET_ERROR_IF_NOT_OK(
      cpp_sampler->SetInferenceFuncAndInputTensors(
          run_inference_func, arg, cpp_ids_tensor ? &*cpp_ids_tensor : nullptr,
          cpp_prev_input_positions_tensor ? &*cpp_prev_input_positions_tensor : nullptr,
          cpp_input_positions_tensor ? &*cpp_input_positions_tensor : nullptr,
          cpp_prev_mask_tensor ? &*cpp_prev_mask_tensor : nullptr,
          cpp_mask_tensor ? &*cpp_mask_tensor : nullptr,
          cpp_prev_param_tensor ? &*cpp_prev_param_tensor : nullptr,
          cpp_param_tensor ? &*cpp_param_tensor : nullptr),
      error_msg);
  return 0;
}

#if defined(LITERT_LM_USE_STATIC_LINKED_GPU_SAMPLER)
// Function pointers defined in sampler_factory.cc.
extern "C" int (*LiteRtTopKMetalSampler_Create_Static)(
    const struct LiteRtRuntimeCApiStruct* runtime_c_api, LiteRtEnvironment env, int batch_size,
    int sequence_size, int vocab_size,
    const LiteRtTopKMetalSampler_ActivationDataType* activation_data_type,
    const LiteRtTopKMetalSampler_SamplerParameters* sampler_params,
    LiteRtTopKMetalSampler_Sampler** sampler_out, char** error_msg);

extern "C" void (*LiteRtTopKMetalSampler_Destroy_Static)(LiteRtTopKMetalSampler_Sampler* sampler);

extern "C" int (*LiteRtTopKMetalSampler_SampleToIdAndScoreBuffer_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler, LiteRtTensorBuffer logits_tensor,
    LiteRtTensorBuffer ids_tensor, const LiteRtTensorBuffer* scores_tensor, char** error_msg);

extern "C" int (*LiteRtTopKMetalSampler_SampleToIdAndScoreBufferWithUniforms_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler, LiteRtTensorBuffer logits_tensor,
    LiteRtTensorBuffer ids_tensor, const LiteRtTensorBuffer* scores_tensor, const float* uniforms,
    int num_uniforms, char** error_msg);

extern "C" int (*LiteRtTopKMetalSampler_UpdateConfig_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler,
    const LiteRtTopKMetalSampler_SamplerParameters* sampler_params, int batch_size,
    void* rand_gen_shared_ptr, char** error_msg);

extern "C" int (*LiteRtTopKMetalSampler_CanHandleInput_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler);

extern "C" int (*LiteRtTopKMetalSampler_HandlesInput_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler);

extern "C" int (*LiteRtTopKMetalSampler_SetInferenceFuncAndInputTensors_Static)(
    LiteRtTopKMetalSampler_Sampler* sampler, int (*run_inference_func)(void* arg), void* arg,
    LiteRtTensorBuffer ids_tensor, LiteRtTensorBuffer prev_input_positions_tensor,
    LiteRtTensorBuffer input_positions_tensor, LiteRtTensorBuffer prev_mask_tensor,
    LiteRtTensorBuffer mask_tensor, LiteRtTensorBuffer prev_param_tensor,
    LiteRtTensorBuffer param_tensor, char** error_msg);

namespace {

// Used for C API static linking.
// If defined, will statically link the C API functions at initialization.
class StaticMetalSamplerInitializer {
 public:
  StaticMetalSamplerInitializer() {
    LiteRtTopKMetalSampler_Create_Static = &LiteRtTopKMetalSampler_Create;
    LiteRtTopKMetalSampler_Destroy_Static = &LiteRtTopKMetalSampler_Destroy;
    LiteRtTopKMetalSampler_SampleToIdAndScoreBuffer_Static =
        &LiteRtTopKMetalSampler_SampleToIdAndScoreBuffer;
    LiteRtTopKMetalSampler_SampleToIdAndScoreBufferWithUniforms_Static =
        &LiteRtTopKMetalSampler_SampleToIdAndScoreBufferWithUniforms;
    LiteRtTopKMetalSampler_UpdateConfig_Static = &LiteRtTopKMetalSampler_UpdateConfig;
    LiteRtTopKMetalSampler_CanHandleInput_Static = &LiteRtTopKMetalSampler_CanHandleInput;
    LiteRtTopKMetalSampler_HandlesInput_Static = &LiteRtTopKMetalSampler_HandlesInput;
    LiteRtTopKMetalSampler_SetInferenceFuncAndInputTensors_Static =
        &LiteRtTopKMetalSampler_SetInferenceFuncAndInputTensors;
  }
};

static StaticMetalSamplerInitializer static_metal_sampler_initializer;

}  // namespace
#endif  // LITERT_LM_USE_STATIC_LINKED_GPU_SAMPLER
