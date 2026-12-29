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

#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_drafter.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_requirements.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/executor/nvidia/parallel_mtp/top_k_candidates.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

// The signatures and tensors that the drafter knows by name.
constexpr absl::string_view kDrafterSignature = "mtp_drafter";
constexpr absl::string_view kHeadSignature = "markov_ar_head";
constexpr absl::string_view kVerifySignature = "verify";
constexpr absl::string_view kDecodeSignature = "decode";
constexpr absl::string_view kPrefillPrefix = "prefill";

constexpr absl::string_view kEmbeddings = "embeddings";
constexpr absl::string_view kActivations = "activations";
constexpr absl::string_view kInputPos = "input_pos";
constexpr absl::string_view kMask = "mask";
constexpr absl::string_view kLocalMask = "local_mask";
constexpr absl::string_view kLogits = "logits";
constexpr absl::string_view kBaseLogits = "base_logits";
constexpr absl::string_view kPrevToken = "prev_token";
constexpr absl::string_view kTopKIndices = "topk_indices";
constexpr absl::string_view kRefinedLogits = "refined_logits";
constexpr absl::string_view kKvCachePrefix = "kv_cache_";
constexpr absl::string_view kKeyCachePrefix = "kv_cache_k_";
constexpr absl::string_view kValueCachePrefix = "kv_cache_v_";
// What marks a value cache among the KV caches.
constexpr absl::string_view kValueCacheInfix = "_v_";

// What only the drafters of the other kinds have.
constexpr absl::string_view kSequentialOutput = "projected_activations";
constexpr absl::string_view kStatefulHiddenInput = "hidden";
constexpr absl::string_view kStatefulSlotInput = "cache_slot";
constexpr absl::string_view kStatefulCachePrefix = "mtp_kv";

constexpr char kEnvDraftSteps[] = "LITERT_NVIDIA_PARALLEL_MTP_STEPS";
constexpr char kEnvDeviceTopK[] = "LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK";
constexpr char kEnvRingGuard[] = "LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD";
constexpr char kEnvMaskConvention[] =
    "LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION";

// The number of rounds whose accepted draft tokens the statistics list.
constexpr size_t kMaxListedRounds = 64;

bool Contains(const std::vector<absl::string_view>& names,
              absl::string_view name) {
  return absl::c_linear_search(names, name);
}

bool ContainsPrefix(const std::vector<absl::string_view>& names,
                    absl::string_view prefix) {
  return absl::c_any_of(names, [prefix](absl::string_view name) {
    return absl::StartsWith(name, prefix);
  });
}

std::vector<int> Dims(const RankedTensorType& type) {
  const auto dimensions = type.Layout().Dimensions();
  return std::vector<int>(dimensions.begin(), dimensions.end());
}

absl::string_view Name(ElementType element_type) {
  switch (element_type) {
    case ElementType::Float32:
      return "float32";
    case ElementType::Int32:
      return "int32";
    case ElementType::Bool:
      return "bool";
    default:
      return "another type";
  }
}

std::string Describe(const RankedTensorType& type) {
  return absl::StrCat(Name(type.ElementType()), " [",
                      absl::StrJoin(Dims(type), ", "), "]");
}

// The error of a tensor that is not what the drafter needs.
absl::Status WrongTensor(absl::string_view signature, absl::string_view tensor,
                         absl::string_view expected,
                         const RankedTensorType& actual) {
  return absl::FailedPreconditionError(absl::StrCat(
      "Parallel MTP drafter: `", tensor, "` of signature ", signature,
      " must be ", expected, ", got ", Describe(actual), "."));
}

bool IsShape(const RankedTensorType& type, ElementType element_type,
             const std::vector<int>& dims) {
  return type.ElementType() == element_type && Dims(type) == dims;
}

// Whether `type` is a float32 [1, rows, *] tensor with at least one value per
// row.
bool IsFloatRows(const RankedTensorType& type, int rows) {
  const std::vector<int> dims = Dims(type);
  return type.ElementType() == ElementType::Float32 && dims.size() == 3 &&
         dims[0] == 1 && dims[1] == rows && dims[2] >= 1;
}

// The index of the first largest finite value of `values`, or -1 without one.
int FirstFiniteMaximum(absl::Span<const float> values) {
  int best = -1;
  for (int i = 0; i < static_cast<int>(values.size()); ++i) {
    if (std::isfinite(values[i]) && (best < 0 || values[i] > values[best])) {
      best = i;
    }
  }
  return best;
}

const char* absl_nullable ProcessEnv(const char* name) {
  return std::getenv(name);
}

// The value of an environment variable that is "0" or "1"; nullopt if unset.
absl::StatusOr<std::optional<bool>> EnvSwitch(
    absl::FunctionRef<const char* absl_nullable(const char*)> get_env,
    const char* name) {
  const char* value = get_env(name);
  if (value == nullptr || value[0] == '\0') {
    return std::nullopt;
  }
  if (absl::string_view(value) == "1") {
    return true;
  }
  if (absl::string_view(value) == "0") {
    return false;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Environment variable ", name, " must be 0 or 1, got '", value, "'."));
}

// Whether the drafter model refines its base logits with a head. An error
// for a model with base logits and no head that takes them.
absl::StatusOr<bool> HasMarkovHead(const Model& drafter_model) {
  LITERT_ASSIGN_OR_RETURN(SimpleSignature drafter,
                          drafter_model.FindSignature(kDrafterSignature));
  const bool has_base_logits = Contains(drafter.OutputNames(), kBaseLogits);
  auto head = drafter_model.FindSignature(kHeadSignature);
  if (!has_base_logits) {
    if (head.HasValue()) {
      ABSL_LOG(INFO) << "Parallel MTP drafter: the model has a refinement "
                        "head but no base logits for it; the head is not run.";
    }
    return false;
  }
  if (!head.HasValue() || !Contains(head->InputNames(), kLogits) ||
      !Contains(head->InputNames(), kPrevToken) ||
      !Contains(head->InputNames(), kTopKIndices) ||
      !Contains(head->OutputNames(), kRefinedLogits)) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Parallel MTP drafter: the model returns `", kBaseLogits,
        "`, which need the signature ", kHeadSignature, " with the inputs `",
        kLogits, "`, `", kPrevToken, "`, `", kTopKIndices, "` and the output `",
        kRefinedLogits, "` to refine them."));
  }
  return true;
}

// The buffer types that `model` takes for the input `name` of `signature`;
// empty if it has no such input.
std::vector<TensorBufferType> InputBufferTypes(const CompiledModel& model,
                                               absl::string_view signature,
                                               absl::string_view name) {
  auto requirements = model.GetInputBufferRequirements(signature, name);
  if (!requirements.HasValue()) {
    return {};
  }
  auto types = requirements->SupportedTypes();
  return types.HasValue() ? std::move(*types) : std::vector<TensorBufferType>();
}

std::vector<TensorBufferType> OutputBufferTypes(const CompiledModel& model,
                                                absl::string_view signature,
                                                absl::string_view name) {
  auto requirements = model.GetOutputBufferRequirements(signature, name);
  if (!requirements.HasValue()) {
    return {};
  }
  auto types = requirements->SupportedTypes();
  return types.HasValue() ? std::move(*types) : std::vector<TensorBufferType>();
}

// The buffer types of the base model's signatures that allocate the state
// `name`: `decode`, then the prefill signatures that are compiled.
absl::StatusOr<std::vector<std::vector<TensorBufferType>>> ReferenceBufferTypes(
    const SpeculativeDrafterHost& host, absl::string_view name) {
  const std::vector<std::string>& selected =
      host.executor_settings.GetSelectedSignatures();
  const auto is_compiled = [&selected](absl::string_view key) {
    return selected.empty() || absl::c_linear_search(selected, key);
  };
  LITERT_ASSIGN_OR_RETURN(std::vector<absl::string_view> keys,
                          host.base_model.GetSignatureKeys());
  std::vector<std::vector<TensorBufferType>> reference_types;
  if (Contains(keys, kDecodeSignature) && is_compiled(kDecodeSignature)) {
    reference_types.push_back(
        InputBufferTypes(host.base_model, kDecodeSignature, name));
  }
  for (absl::string_view key : keys) {
    if (absl::StartsWith(key, kPrefillPrefix) && is_compiled(key)) {
      reference_types.push_back(InputBufferTypes(host.base_model, key, name));
    }
  }
  return reference_types;
}

// Checks that the drafter and the verify signature can share the device
// buffers of the base model's states.
absl::Status CheckSharedDeviceBuffers(const SpeculativeDrafterHost& host,
                                      const CompiledModel& drafter_model,
                                      absl::Span<const std::string> kv_names) {
  std::vector<SharedStateBufferTypes> drafter_states;
  for (const std::string& name : kv_names) {
    SharedStateBufferTypes& state = drafter_states.emplace_back();
    state.tensor_name = name;
    ABSL_ASSIGN_OR_RETURN(state.reference_supported_types,
                          ReferenceBufferTypes(host, name));
    // The drafter only reads the caches.
    state.input_supported_types =
        InputBufferTypes(drafter_model, kDrafterSignature, name);
    state.output_supported_types = state.input_supported_types;
  }
  ABSL_RETURN_IF_ERROR(
      CheckSharedStateBufferTypes(kDrafterSignature, drafter_states));

  LITERT_ASSIGN_OR_RETURN(SimpleSignature verify,
                          host.base_model.FindSignature(kVerifySignature));
  const std::vector<absl::string_view> verify_outputs = verify.OutputNames();
  std::vector<SharedStateBufferTypes> verify_states;
  for (absl::string_view name : verify.InputNames()) {
    const bool is_state = host.state != nullptr
                              ? host.state->Contains(name)
                              : absl::StartsWith(name, kKvCachePrefix);
    if (!is_state || !Contains(verify_outputs, name)) {
      continue;
    }
    SharedStateBufferTypes& state = verify_states.emplace_back();
    state.tensor_name = std::string(name);
    ABSL_ASSIGN_OR_RETURN(state.reference_supported_types,
                          ReferenceBufferTypes(host, name));
    state.input_supported_types =
        InputBufferTypes(host.base_model, kVerifySignature, name);
    state.output_supported_types =
        OutputBufferTypes(host.base_model, kVerifySignature, name);
  }
  return CheckSharedStateBufferTypes(kVerifySignature, verify_states);
}

// Compiles the `mtp_drafter` signature of the drafter model, for the backend
// of the base model.
absl::StatusOr<CompiledModel> CompileDrafter(const SpeculativeDrafterHost& host,
                                             const Model& drafter_source,
                                             absl::string_view model_buffer) {
  const ActivationDataType activation_data_type =
      host.executor_settings.GetActivationDataType().value_or(
          ActivationDataType::FLOAT16);
  const std::string cache_suffix(ExecutorSettingsBase::GetCacheModelName(
      ExecutorSettingsBase::CacheModel::kMtpDrafter));
  // The selected signatures of the base settings name signatures of the base
  // model. Of the drafter model, this compiles the drafter: its head runs on
  // the CPU.
  LlmExecutorSettings drafter_settings = host.executor_settings;
  drafter_settings.SetSelectedSignatures({std::string(kDrafterSignature)});
  ABSL_ASSIGN_OR_RETURN(
      Options compilation_options,
      CreateCompilationOptions(drafter_settings, activation_data_type,
                               /*signatures=*/std::nullopt, cache_suffix,
                               &host.resources));
  ABSL_RETURN_IF_ERROR(
      UpdateCompilationOptions(host.executor_settings, compilation_options));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      host.resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER,
      compilation_options));
  ABSL_RETURN_IF_ERROR(AddParallelMtpSharedCacheOptions(
      host.executor_settings.GetBackend(), drafter_source, host.base_model,
      compilation_options));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel drafter_model,
      CompiledModel::Create(host.env,
                            BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(
                                                   model_buffer.data()),
                                               model_buffer.size()),
                            compilation_options));
  return drafter_model;
}

// Compiles the `markov_ar_head` signature of the drafter model for the CPU:
// a small graph that runs once per draft token, on host buffers.
absl::StatusOr<CompiledModel> CompileHead(const SpeculativeDrafterHost& host,
                                          absl::string_view model_buffer) {
  LITERT_ASSIGN_OR_RETURN(Options compilation_options, Options::Create());
  LITERT_RETURN_IF_ERROR(
      compilation_options.SetHardwareAccelerators(HwAccelerators::kCpu));
  LITERT_ASSIGN_OR_RETURN(auto& cpu_options,
                          compilation_options.GetCpuOptions());
  LITERT_RETURN_IF_ERROR(cpu_options.SetNumThreads(1));
  LITERT_ASSIGN_OR_RETURN(auto& runtime_options,
                          compilation_options.GetRuntimeOptions());
  const std::vector<absl::string_view> selected_signatures = {kHeadSignature};
  LITERT_RETURN_IF_ERROR(
      runtime_options.SetSelectedSignatures(selected_signatures));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      host.resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER,
      compilation_options));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel head_model,
      CompiledModel::Create(host.env,
                            BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(
                                                   model_buffer.data()),
                                               model_buffer.size()),
                            compilation_options));
  return head_model;
}

// The state buffer of the executor metadata that the base model's decode
// signature takes as `name`, or null.
const proto::StateBuffer* absl_nullable FindStateBuffer(
    const proto::ExecutorMetadata* absl_nullable metadata,
    absl::string_view name) {
  if (metadata == nullptr || !metadata->has_llm_executor_metadata()) {
    return nullptr;
  }
  for (const proto::StateBuffer& state_buffer :
       metadata->llm_executor_metadata().state_buffers()) {
    if (state_buffer.decode_input_name() == name) {
      return &state_buffer;
    }
  }
  return nullptr;
}

// Adds a duplicate of `buffer`, which refers to the same memory, to the
// buffers of a run.
absl::Status AddDuplicate(
    absl::string_view name, const TensorBuffer& buffer,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
  LITERT_ASSIGN_OR_RETURN(TensorBuffer duplicate, buffer.Duplicate());
  buffers.insert_or_assign(name, std::move(duplicate));
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<ParallelMtpDrafterOptions> ParallelMtpDrafterOptionsFromEnv() {
  return ParallelMtpDrafterOptionsFromEnv(ProcessEnv);
}

absl::StatusOr<ParallelMtpDrafterOptions> ParallelMtpDrafterOptionsFromEnv(
    absl::FunctionRef<const char* absl_nullable(const char*)> get_env) {
  ParallelMtpDrafterOptions options;
  if (const char* steps = get_env(kEnvDraftSteps);
      steps != nullptr && steps[0] != '\0') {
    int draft_steps = 0;
    if (!absl::SimpleAtoi(steps, &draft_steps) || draft_steps < 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Environment variable ", kEnvDraftSteps,
          " must be an integer of at least 1, got '", steps, "'."));
    }
    options.requested_draft_steps = draft_steps;
  }
  ABSL_ASSIGN_OR_RETURN(const std::optional<bool> device_top_k,
                        EnvSwitch(get_env, kEnvDeviceTopK));
  options.device_top_k = device_top_k.value_or(options.device_top_k);
  ABSL_ASSIGN_OR_RETURN(const std::optional<bool> ring_wrap_guard,
                        EnvSwitch(get_env, kEnvRingGuard));
  options.ring_wrap_guard = ring_wrap_guard.value_or(options.ring_wrap_guard);
  if (const char* convention = get_env(kEnvMaskConvention);
      convention != nullptr && convention[0] != '\0') {
    absl::StatusOr<ParallelMtpMaskConvention> parsed =
        ParseParallelMtpMaskConvention(convention);
    if (!parsed.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Environment variable ", kEnvMaskConvention, ": ",
                       parsed.status().message()));
    }
    options.mask_convention = *parsed;
  }
  return options;
}

bool IsParallelMtpDrafterModel(const Model& drafter_model) {
  auto signature = drafter_model.FindSignature(kDrafterSignature);
  if (!signature.HasValue()) {
    return false;
  }
  const std::vector<absl::string_view> inputs = signature->InputNames();
  const std::vector<absl::string_view> outputs = signature->OutputNames();
  if (!Contains(inputs, kEmbeddings) || !Contains(inputs, kActivations) ||
      !Contains(inputs, kInputPos) || !Contains(inputs, kMask) ||
      !Contains(outputs, kLogits) || !ContainsPrefix(inputs, kKeyCachePrefix) ||
      !ContainsPrefix(inputs, kValueCachePrefix)) {
    return false;
  }
  // Not a drafter of another kind under this signature key.
  if (Contains(outputs, kSequentialOutput) ||
      Contains(inputs, kStatefulHiddenInput) ||
      Contains(inputs, kStatefulSlotInput) ||
      ContainsPrefix(inputs, kStatefulCachePrefix)) {
    return false;
  }

  // One position per slot, of several.
  auto input_pos = signature->InputTensorType(kInputPos);
  if (!input_pos.HasValue() || input_pos->ElementType() != ElementType::Int32) {
    return false;
  }
  const std::vector<int> input_pos_dims = Dims(*input_pos);
  if (input_pos_dims.size() != 1 || input_pos_dims[0] < 2) {
    return false;
  }
  // The embedding and the activations of one token, apart.
  for (absl::string_view name : {kEmbeddings, kActivations}) {
    auto type = signature->InputTensorType(name);
    if (!type.HasValue() || type->ElementType() != ElementType::Float32) {
      return false;
    }
    const std::vector<int> dims = Dims(*type);
    if (dims.size() != 3 || dims[0] != 1 || dims[1] != 1) {
      return false;
    }
  }
  // Boolean masks over [context | slots].
  for (absl::string_view name : {kMask, kLocalMask}) {
    if (!Contains(inputs, name)) {
      continue;
    }
    auto type = signature->InputTensorType(name);
    if (!type.HasValue() || type->ElementType() != ElementType::Bool ||
        Dims(*type).size() != 4) {
      return false;
    }
  }
  return true;
}

absl::Status PrepareParallelMtpBaseSettings(
    ModelResources& resources, LlmExecutorSettings& base_settings) {
  const std::vector<std::string>& selected =
      base_settings.GetSelectedSignatures();
  if (selected.empty()) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(
      const Model* base_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  if (base_model == nullptr ||
      !base_model->FindSignature(kVerifySignature).HasValue()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Parallel MTP drafter: the base model has no ",
                     kVerifySignature, " signature to verify drafts with."));
  }
  std::vector<std::string> kept;
  kept.reserve(selected.size() + 1);
  for (const std::string& key : selected) {
    if (!absl::StartsWith(key, kVerifySignature) || key == kVerifySignature) {
      kept.push_back(key);
    }
  }
  if (!absl::c_linear_search(kept, kVerifySignature)) {
    kept.emplace_back(kVerifySignature);
  }
  base_settings.SetSelectedSignatures(std::move(kept));
  return absl::OkStatus();
}

SpeculativeDrafterKind ParallelMtpDrafterKind() {
  return SpeculativeDrafterKind{
      .name = "parallel_mtp",
      .matches = [](ModelResources& resources) -> bool {
        if (!resources.HasTFLiteModel(
                proto::LlmMetadata::TF_LITE_MTP_DRAFTER)) {
          return false;
        }
        const absl::StatusOr<const Model*> drafter_model =
            resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER);
        return drafter_model.ok() && *drafter_model != nullptr &&
               IsParallelMtpDrafterModel(**drafter_model);
      },
      .prepare_base_settings = PrepareParallelMtpBaseSettings,
      .create = [](const SpeculativeDrafterHost& host)
          -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
        ABSL_ASSIGN_OR_RETURN(const ParallelMtpDrafterOptions options,
                              ParallelMtpDrafterOptionsFromEnv());
        return ParallelMtpDrafter::Create(host, options);
      },
  };
}

absl::StatusOr<std::vector<ParallelMtpCacheInput>> ParallelMtpCacheInputs(
    const Model& drafter_model) {
  auto signature = drafter_model.FindSignature(kDrafterSignature);
  if (!signature.HasValue()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Parallel MTP drafter: the drafter model has no ",
                     kDrafterSignature, " signature."));
  }
  std::vector<ParallelMtpCacheInput> cache_inputs;
  for (absl::string_view name : signature->InputNames()) {
    if (!absl::StartsWith(name, kKvCachePrefix)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto tensor, signature->InputTensor(name));
    cache_inputs.push_back(ParallelMtpCacheInput{
        .name = std::string(name), .tensor_name = std::string(tensor.Name())});
  }
  absl::c_sort(cache_inputs,
               [](const ParallelMtpCacheInput& a,
                  const ParallelMtpCacheInput& b) { return a.name < b.name; });
  return cache_inputs;
}

absl::Status AddParallelMtpSharedCacheOptions(Backend backend,
                                              const Model& drafter_model,
                                              CompiledModel& base_model,
                                              Options& compilation_options) {
  if (backend != Backend::NPU) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(const std::vector<ParallelMtpCacheInput> cache_inputs,
                        ParallelMtpCacheInputs(drafter_model));
  // NVIDIA's compiler knows the inputs by the names of their tensors.
  std::vector<std::string> shared_inputs;
  std::vector<std::string> transposed_inputs;
  for (const ParallelMtpCacheInput& input : cache_inputs) {
    shared_inputs.push_back(input.tensor_name);
    // What the base model's compiled decode signature produces: the drafter's
    // source may still hold placeholders for the context length.
    LITERT_ASSIGN_OR_RETURN(
        TensorBufferRequirements requirements,
        base_model.GetOutputBufferRequirements(kDecodeSignature, input.name));
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType producer_type,
        base_model.GetOutputTensorType(kDecodeSignature, input.name));
    ABSL_ASSIGN_OR_RETURN(
        const bool transposed,
        UsesNvidiaTransposedValueCache(producer_type.Layout(), requirements));
    if (!transposed) {
      continue;
    }
    if (!absl::StrContains(input.name, kValueCacheInfix)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "NVIDIA transposed layout requires a value cache: ", input.name));
    }
    transposed_inputs.push_back(input.tensor_name);
  }
  if (!shared_inputs.empty()) {
    LITERT_ASSIGN_OR_RETURN(auto shared_options, CreateNvidiaSharedCacheInputs(
                                                     std::move(shared_inputs)));
    LITERT_RETURN_IF_ERROR(
        compilation_options.AddOpaqueOptions(std::move(shared_options)));
  }
  if (!transposed_inputs.empty()) {
    LITERT_ASSIGN_OR_RETURN(
        auto read_only_options,
        CreateNvidiaReadOnlyValueCacheOptions(std::move(transposed_inputs)));
    LITERT_RETURN_IF_ERROR(
        compilation_options.AddOpaqueOptions(std::move(read_only_options)));
  }
  return absl::OkStatus();
}

absl::Status CheckSharedStateBufferTypes(
    absl::string_view signature_key,
    absl::Span<const SharedStateBufferTypes> states) {
  std::vector<StateBufferCompatibilityCheck> checks;
  checks.reserve(states.size());
  for (const SharedStateBufferTypes& state : states) {
    std::vector<absl::Span<const TensorBufferType>> reference_types(
        state.reference_supported_types.begin(),
        state.reference_supported_types.end());
    checks.push_back(StateBufferCompatibilityCheck{
        .tensor_name = state.tensor_name,
        .state_type = ResolvePreferredStateBufferType(reference_types),
        .input_supported_types = state.input_supported_types,
        .output_supported_types = state.output_supported_types,
    });
  }
  return CheckStateBufferCompatibility(signature_key, checks);
}

// What `Create()` builds for the constructor.
struct ParallelMtpDrafter::Parts {
  CompiledModel& base_model;
  EmbeddingLookupManager& embedding_lookup;
  TensorBufferCopier& copier;
  std::unique_ptr<LlmLiteRtVerifier> verifier;
  CompiledModel drafter_model;
  std::optional<CompiledModel> head_model;
  ParallelMtpGeometry geometry;
  ParallelMtpMaskConvention convention;
  int base_local_ring = 0;
  bool ring_wrap_guard = false;
  int num_draft_steps = 0;
  int vocab_size = 0;
  size_t activation_bytes = 0;
  TensorBuffer embeddings;
  TensorBuffer activations;
  TensorBuffer input_pos;
  TensorBuffer mask;
  std::optional<TensorBuffer> local_mask;
  TensorBuffer logits;
  std::optional<TensorBuffer> base_logits;
  std::vector<std::string> kv_names;
  std::list<std::string> other_output_names;
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_outputs;
  std::unique_ptr<Sampler> sampler;
  TensorBuffer sampled_ids_tensor;
  int sampled_rows = 0;
  std::unique_ptr<TopKCandidateSelector> top_k;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_outputs;
};

ParallelMtpDrafter::ParallelMtpDrafter(Parts parts)
    : base_model_(parts.base_model),
      embedding_lookup_(parts.embedding_lookup),
      copier_(parts.copier),
      verifier_(std::move(parts.verifier)),
      drafter_model_(std::move(parts.drafter_model)),
      head_model_(std::move(parts.head_model)),
      geometry_(parts.geometry),
      convention_(parts.convention),
      base_local_ring_(parts.base_local_ring),
      ring_wrap_guard_(parts.ring_wrap_guard),
      num_draft_steps_(parts.num_draft_steps),
      vocab_size_(parts.vocab_size),
      activation_bytes_(parts.activation_bytes),
      embeddings_(std::move(parts.embeddings)),
      activations_(std::move(parts.activations)),
      input_pos_(std::move(parts.input_pos)),
      mask_(std::move(parts.mask)),
      local_mask_(std::move(parts.local_mask)),
      logits_(std::move(parts.logits)),
      base_logits_(std::move(parts.base_logits)),
      kv_names_(std::move(parts.kv_names)),
      other_output_names_(std::move(parts.other_output_names)),
      active_inputs_(std::move(parts.active_inputs)),
      active_outputs_(std::move(parts.active_outputs)),
      sampler_(std::move(parts.sampler)),
      sampled_ids_tensor_(std::move(parts.sampled_ids_tensor)),
      sampled_ids_(parts.sampled_rows, -1),
      sampler_uniforms_(parts.sampled_rows, 0.0f),
      top_k_(std::move(parts.top_k)),
      head_inputs_(std::move(parts.head_inputs)),
      head_outputs_(std::move(parts.head_outputs)),
      refined_logits_(top_k_ != nullptr ? top_k_->k() : 0, 0.0f) {
  drafts_.reserve(geometry_.slot_size);
  stats_.accepted_by_position.assign(num_draft_steps_, 0);
  stats_.drafted_by_position.assign(num_draft_steps_, 0);
  stats_.accepted_per_round.reserve(kMaxListedRounds);
}

absl::StatusOr<std::unique_ptr<ParallelMtpDrafter>> ParallelMtpDrafter::Create(
    const SpeculativeDrafterHost& host,
    const ParallelMtpDrafterOptions& options) {
  if (host.copier == nullptr) {
    return absl::InvalidArgumentError(
        "Parallel MTP drafter: a tensor buffer copier is required.");
  }
  if (host.embedding_lookup == nullptr) {
    return absl::FailedPreconditionError(
        "Parallel MTP drafter: the base model has no embedding lookup, which "
        "the drafter embeds the pending token with.");
  }
  const Backend backend = host.executor_settings.GetBackend();

  // The drafter model, as the model file has it.
  ABSL_ASSIGN_OR_RETURN(
      const Model* drafter_source,
      host.resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  if (drafter_source == nullptr ||
      !IsParallelMtpDrafterModel(*drafter_source)) {
    return absl::FailedPreconditionError(
        "Parallel MTP drafter: the model has no parallel MTP drafter.");
  }
  ABSL_ASSIGN_OR_RETURN(const bool has_head, HasMarkovHead(*drafter_source));
  ABSL_ASSIGN_OR_RETURN(absl::string_view model_buffer,
                        host.resources.GetTFLiteModelBuffer(
                            proto::LlmMetadata::TF_LITE_MTP_DRAFTER));

  // The base model's signatures that the drafter works with.
  auto decode = host.base_model.FindSignature(kDecodeSignature);
  auto verify = host.base_model.FindSignature(kVerifySignature);
  if (!decode.HasValue() || !verify.HasValue()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Parallel MTP drafter: the base model needs the "
                     "signatures ",
                     kDecodeSignature, " and ", kVerifySignature, "."));
  }
  ABSL_ASSIGN_OR_RETURN(
      const ModelSignatures decode_names,
      GetModelSignaturesFromInputOutputNames(
          decode->InputNames(), decode->OutputNames(), /*strict=*/false));
  ABSL_ASSIGN_OR_RETURN(
      const ModelSignatures verify_names,
      GetModelSignaturesFromInputOutputNames(
          verify->InputNames(), verify->OutputNames(), /*strict=*/false));
  // A verify pass looks up the per-layer embeddings of its tokens without the
  // tokens before them.
  if (verify_names.input_per_layer_embeddings.has_value() &&
      host.per_layer_embedding_lookup != nullptr &&
      host.per_layer_embedding_lookup->GetTextEmbeddingLookup() != nullptr &&
      host.per_layer_embedding_lookup->GetTextEmbeddingLookup()
              ->GetTokenWindowSize() > 1) {
    return absl::UnimplementedError(
        "Parallel MTP drafter: per-layer embeddings that take a window of "
        "tokens are not supported.");
  }

  // The verifier, as the stock drafter has it.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      LlmLiteRtVerifier::Create(host.env, host.base_model, kVerifySignature,
                                host.executor_settings, host.embedding_lookup,
                                host.per_layer_embedding_lookup,
                                host.executor_metadata,
                                host.make_verify_pass_runner != nullptr
                                    ? host.make_verify_pass_runner()
                                    : nullptr));
  const int verify_width = verifier->width();
  if (verify_width < 2) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Parallel MTP drafter: the ", kVerifySignature,
        " signature must take the pending token and at least one draft token, "
        "but takes ",
        verify_width, " token(s)."));
  }

  // The compiled models.
  ABSL_ASSIGN_OR_RETURN(CompiledModel drafter_model,
                        CompileDrafter(host, *drafter_source, model_buffer));
  std::optional<CompiledModel> head_model;
  if (has_head) {
    ABSL_ASSIGN_OR_RETURN(head_model, CompileHead(host, model_buffer));
  }

  // What follows reads every dimension from the compiled models: the model
  // file may hold placeholders for those that depend on the context length.
  const auto drafter_input = [&drafter_model](absl::string_view name) {
    return drafter_model.GetInputTensorType(kDrafterSignature, name);
  };
  const auto drafter_output = [&drafter_model](absl::string_view name) {
    return drafter_model.GetOutputTensorType(kDrafterSignature, name);
  };
  LITERT_ASSIGN_OR_RETURN(SimpleSignature drafter,
                          drafter_model.FindSignature(kDrafterSignature));
  const std::vector<absl::string_view> drafter_inputs = drafter.InputNames();
  const std::vector<absl::string_view> drafter_outputs = drafter.OutputNames();

  // The slots.
  LITERT_ASSIGN_OR_RETURN(RankedTensorType input_pos_type,
                          drafter_input(kInputPos));
  const std::vector<int> input_pos_dims = Dims(input_pos_type);
  if (input_pos_type.ElementType() != ElementType::Int32 ||
      input_pos_dims.size() != 1 || input_pos_dims[0] < 2) {
    return WrongTensor(kDrafterSignature, kInputPos,
                       "int32 [slots] with at least 2 slots", input_pos_type);
  }
  const int num_slots = input_pos_dims[0];

  // The global mask, over the base model's linear cache and the slots.
  LITERT_ASSIGN_OR_RETURN(RankedTensorType mask_type, drafter_input(kMask));
  const std::vector<int> mask_dims = Dims(mask_type);
  if (mask_type.ElementType() != ElementType::Bool || mask_dims.size() != 4 ||
      mask_dims[0] != 1 || mask_dims[1] != 1 || mask_dims[2] != num_slots ||
      mask_dims[3] <= num_slots) {
    return WrongTensor(
        kDrafterSignature, kMask,
        absl::StrCat("bool [1, 1, ", num_slots, ", context + ", num_slots, "]"),
        mask_type);
  }
  const int global_context = mask_dims[3] - num_slots;
  if (!decode_names.input_attn_mask.has_value()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Parallel MTP drafter: the ", kDecodeSignature,
                     " signature of the base model takes no attention mask."));
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType decode_mask_type,
                          host.base_model.GetInputTensorType(
                              kDecodeSignature, *decode_names.input_attn_mask));
  const std::vector<int> decode_mask_dims = Dims(decode_mask_type);
  if (decode_mask_dims.size() != 4 || decode_mask_dims[3] != global_context) {
    return WrongTensor(
        kDecodeSignature, *decode_names.input_attn_mask,
        absl::StrCat("a mask over the ", global_context,
                     " context columns of the drafter's `", kMask, "`"),
        decode_mask_type);
  }

  // The base model's local cache ring, and the drafter's mask over it.
  int base_local_ring = 0;
  int sliding_window = 0;
  if (decode_names.input_attn_mask_local.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType decode_local_type,
        host.base_model.GetInputTensorType(
            kDecodeSignature, *decode_names.input_attn_mask_local));
    const std::vector<int> decode_local_dims = Dims(decode_local_type);
    if (decode_local_dims.size() != 4 || decode_local_dims[3] < 1) {
      return WrongTensor(kDecodeSignature, *decode_names.input_attn_mask_local,
                         "a rank 4 mask over the local cache ring",
                         decode_local_type);
    }
    base_local_ring = decode_local_dims[3];
    const std::optional<int> metadata_window =
        GetAttentionMaskParams(host.executor_metadata).sliding_window_size;
    if (!metadata_window.has_value()) {
      return absl::FailedPreconditionError(
          "Parallel MTP drafter: the base model has a local attention mask, "
          "but the executor metadata of the model gives no sliding window "
          "size for it.");
    }
    sliding_window = *metadata_window;
    if (sliding_window < 1 || sliding_window > base_local_ring) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Parallel MTP drafter: the sliding window size ", sliding_window,
          " of the executor metadata must be in [1, ", base_local_ring,
          "], the size of the base model's local KV cache ring."));
    }
    // A verify pass writes all its rows. The rows of rejected draft tokens
    // overwrite the ring slots of positions that are a ring size back, which
    // must be outside the window of every later position: then nothing has to
    // be restored after a rejection.
    if (base_local_ring < sliding_window + verify_width - 1) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Parallel MTP drafter: the local KV ring has too little slack for "
          "zero-copy rollback: ",
          base_local_ring, " slots for a sliding window of ", sliding_window,
          " and verify passes of ", verify_width, " tokens need at least ",
          sliding_window + verify_width - 1, "."));
    }
  }
  const bool has_local_mask = Contains(drafter_inputs, kLocalMask);
  if (has_local_mask) {
    if (base_local_ring == 0) {
      return absl::FailedPreconditionError(
          absl::StrCat("Parallel MTP drafter: the drafter takes `", kLocalMask,
                       "`, but the base model has no local attention mask."));
    }
    LITERT_ASSIGN_OR_RETURN(RankedTensorType local_type,
                            drafter_input(kLocalMask));
    if (!IsShape(local_type, ElementType::Bool,
                 {1, 1, num_slots, base_local_ring + num_slots})) {
      return WrongTensor(kDrafterSignature, kLocalMask,
                         absl::StrCat("bool [1, 1, ", num_slots, ", ",
                                      base_local_ring, " + ", num_slots, "]"),
                         local_type);
    }
  }
  const ParallelMtpGeometry geometry = {
      .slot_size = num_slots,
      .global_context = global_context,
      .local_ring = has_local_mask ? base_local_ring : 0,
      .sliding_window = has_local_mask ? sliding_window : 0,
  };

  // The embedding of the pending token and the activations before it.
  LITERT_ASSIGN_OR_RETURN(RankedTensorType embeddings_type,
                          drafter_input(kEmbeddings));
  if (!IsFloatRows(embeddings_type, /*rows=*/1)) {
    return WrongTensor(kDrafterSignature, kEmbeddings, "float32 [1, 1, D]",
                       embeddings_type);
  }
  if (decode_names.input_embeddings.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType decode_embeddings_type,
        host.base_model.GetInputTensorType(kDecodeSignature,
                                           *decode_names.input_embeddings));
    if (Dims(decode_embeddings_type) != Dims(embeddings_type) ||
        decode_embeddings_type.ElementType() != ElementType::Float32) {
      return WrongTensor(kDrafterSignature, kEmbeddings,
                         absl::StrCat("the base model's embeddings, ",
                                      Describe(decode_embeddings_type)),
                         embeddings_type);
    }
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType activations_type,
                          drafter_input(kActivations));
  if (!IsFloatRows(activations_type, /*rows=*/1)) {
    return WrongTensor(kDrafterSignature, kActivations, "float32 [1, 1, D]",
                       activations_type);
  }
  const int activation_dim = Dims(activations_type)[2];
  auto decode_activations_type =
      host.base_model.GetOutputTensorType(kDecodeSignature, kActivations);
  if (!decode_activations_type.HasValue()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Parallel MTP drafter: the ", kDecodeSignature,
        " signature of the base model returns no `", kActivations, "`."));
  }
  if (!IsShape(*decode_activations_type, ElementType::Float32,
               {1, 1, activation_dim})) {
    return WrongTensor(
        kDecodeSignature, kActivations,
        absl::StrCat("the drafter's activations, ", Describe(activations_type)),
        *decode_activations_type);
  }
  absl::StatusOr<TensorBuffer*> verify_activations =
      verifier->GetOutputBuffer(kActivations);
  if (!verify_activations.ok()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Parallel MTP drafter: the ", kVerifySignature,
        " signature of the base model returns no `", kActivations, "`."));
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType verify_activations_type,
                          (*verify_activations)->TensorType());
  if (!IsShape(verify_activations_type, ElementType::Float32,
               {1, verify_width, activation_dim})) {
    return WrongTensor(
        kVerifySignature, kActivations,
        absl::StrCat("float32 [1, ", verify_width, ", ", activation_dim, "]"),
        verify_activations_type);
  }

  // The logits of the drafted tokens.
  const int vocab_size = verifier->vocab_size();
  const int logits_rows = has_head ? 1 : num_slots;
  LITERT_ASSIGN_OR_RETURN(RankedTensorType logits_type,
                          drafter_output(kLogits));
  if (!IsShape(logits_type, ElementType::Float32,
               {1, logits_rows, vocab_size})) {
    return WrongTensor(
        kDrafterSignature, kLogits,
        absl::StrCat("float32 [1, ", logits_rows, ", ", vocab_size,
                     "]: one row ",
                     has_head ? "for the first slot" : "per slot",
                     ", over the base model's vocabulary"),
        logits_type);
  }
  int num_candidates = 0;
  if (has_head) {
    LITERT_ASSIGN_OR_RETURN(RankedTensorType base_logits_type,
                            drafter_output(kBaseLogits));
    if (!IsShape(base_logits_type, ElementType::Float32,
                 {1, num_slots - 1, vocab_size})) {
      return WrongTensor(
          kDrafterSignature, kBaseLogits,
          absl::StrCat("float32 [1, ", num_slots - 1, ", ", vocab_size,
                       "]: one row per slot after the first"),
          base_logits_type);
    }
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType candidates_type,
        head_model->GetInputTensorType(kHeadSignature, kLogits));
    const std::vector<int> candidates_dims = Dims(candidates_type);
    if (candidates_type.ElementType() != ElementType::Float32 ||
        candidates_dims.size() != 2 || candidates_dims[0] != 1 ||
        candidates_dims[1] < 1 || candidates_dims[1] > vocab_size) {
      return WrongTensor(
          kHeadSignature, kLogits,
          absl::StrCat("float32 [1, K] with K in [1, ", vocab_size, "]"),
          candidates_type);
    }
    num_candidates = candidates_dims[1];
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType indices_type,
        head_model->GetInputTensorType(kHeadSignature, kTopKIndices));
    if (!IsShape(indices_type, ElementType::Int32, {1, num_candidates})) {
      return WrongTensor(kHeadSignature, kTopKIndices,
                         absl::StrCat("int32 [1, ", num_candidates, "]"),
                         indices_type);
    }
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType prev_token_type,
        head_model->GetInputTensorType(kHeadSignature, kPrevToken));
    if (!IsShape(prev_token_type, ElementType::Int32, {1})) {
      return WrongTensor(kHeadSignature, kPrevToken, "int32 [1]",
                         prev_token_type);
    }
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType refined_type,
        head_model->GetOutputTensorType(kHeadSignature, kRefinedLogits));
    if (!IsShape(refined_type, ElementType::Float32, {1, num_candidates})) {
      return WrongTensor(kHeadSignature, kRefinedLogits,
                         absl::StrCat("float32 [1, ", num_candidates, "]"),
                         refined_type);
    }
  }

  // The inputs: the ones above, and the base model's KV caches.
  std::vector<std::string> kv_names;
  for (absl::string_view name : drafter_inputs) {
    if (!absl::StartsWith(name, kKvCachePrefix)) {
      if (name != kEmbeddings && name != kActivations && name != kInputPos &&
          name != kMask && name != kLocalMask) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Parallel MTP drafter: the signature ", kDrafterSignature,
            " takes the input `", name, "`, which the drafter does not know."));
      }
      continue;
    }
    if (host.state != nullptr && !host.state->Contains(name)) {
      return absl::FailedPreconditionError(
          absl::StrCat("Parallel MTP drafter: the signature ",
                       kDrafterSignature, " takes the KV cache `", name,
                       "`, which the base model does not have."));
    }
    LITERT_ASSIGN_OR_RETURN(RankedTensorType cache_type, drafter_input(name));
    auto base_cache_type =
        host.base_model.GetInputTensorType(kDecodeSignature, name);
    if (!base_cache_type.HasValue() ||
        base_cache_type->ElementType() != cache_type.ElementType() ||
        Dims(*base_cache_type) != Dims(cache_type)) {
      return WrongTensor(
          kDrafterSignature, name,
          base_cache_type.HasValue()
              ? absl::StrCat("the base model's cache, ",
                             Describe(*base_cache_type))
              : "a KV cache of the base model's decode signature",
          cache_type);
    }
    // The cache has the length that the masks take it to have.
    const proto::StateBuffer* state_buffer =
        FindStateBuffer(host.executor_metadata, name);
    if (state_buffer != nullptr && state_buffer->has_sequence_axis()) {
      const bool is_global =
          state_buffer->type() == proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE ||
          state_buffer->type() == proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE;
      const bool is_local =
          state_buffer->type() == proto::StateBuffer::TYPE_LOCAL_KEY_CACHE ||
          state_buffer->type() == proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE;
      const std::vector<int> cache_dims = Dims(cache_type);
      const int axis = state_buffer->sequence_axis();
      const int expected_length = is_global  ? global_context
                                  : is_local ? base_local_ring
                                             : -1;
      if (expected_length >= 0 &&
          (axis < 0 || axis >= static_cast<int>(cache_dims.size()) ||
           cache_dims[axis] != expected_length)) {
        return WrongTensor(
            kDrafterSignature, name,
            absl::StrCat("a ", is_global ? "global" : "local", " cache of ",
                         expected_length, " entries along axis ", axis),
            cache_type);
      }
    }
    kv_names.emplace_back(name);
  }
  absl::c_sort(kv_names);

  ABSL_ASSIGN_OR_RETURN(const int num_draft_steps,
                        ResolveDraftSteps(options.requested_draft_steps,
                                          verify_width, num_slots));

  ABSL_RETURN_IF_ERROR(CheckSharedDeviceBuffers(host, drafter_model, kv_names));

  // The buffers.
  const auto create_input =
      [&drafter_model](absl::string_view name) -> Expected<TensorBuffer> {
    return drafter_model.CreateInputBuffer(kDrafterSignature, name);
  };
  const auto create_output =
      [&drafter_model](absl::string_view name) -> Expected<TensorBuffer> {
    return drafter_model.CreateOutputBuffer(kDrafterSignature, name);
  };
  LITERT_ASSIGN_OR_RETURN(TensorBuffer embeddings, create_input(kEmbeddings));
  LITERT_ASSIGN_OR_RETURN(TensorBuffer activations, create_input(kActivations));
  LITERT_ASSIGN_OR_RETURN(TensorBuffer input_pos, create_input(kInputPos));
  LITERT_ASSIGN_OR_RETURN(TensorBuffer mask, create_input(kMask));
  std::optional<TensorBuffer> local_mask;
  if (has_local_mask) {
    LITERT_ASSIGN_OR_RETURN(local_mask, create_input(kLocalMask));
  }
  LITERT_RETURN_IF_ERROR(embeddings.Clear());
  LITERT_RETURN_IF_ERROR(activations.Clear());
  LITERT_ASSIGN_OR_RETURN(TensorBuffer logits, create_output(kLogits));
  // The buffers of a run: duplicates of these, and the KV caches of the
  // round. The keys are constants, or names that the drafter owns.
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_outputs;
  ABSL_RETURN_IF_ERROR(AddDuplicate(kEmbeddings, embeddings, active_inputs));
  ABSL_RETURN_IF_ERROR(AddDuplicate(kActivations, activations, active_inputs));
  ABSL_RETURN_IF_ERROR(AddDuplicate(kInputPos, input_pos, active_inputs));
  ABSL_RETURN_IF_ERROR(AddDuplicate(kMask, mask, active_inputs));
  if (local_mask.has_value()) {
    ABSL_RETURN_IF_ERROR(AddDuplicate(kLocalMask, *local_mask, active_inputs));
  }
  ABSL_RETURN_IF_ERROR(AddDuplicate(kLogits, logits, active_outputs));
  std::optional<TensorBuffer> base_logits;
  std::list<std::string> other_output_names;
  for (absl::string_view name : drafter_outputs) {
    if (name == kLogits) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buffer, create_output(name));
    if (has_head && name == kBaseLogits) {
      ABSL_RETURN_IF_ERROR(AddDuplicate(kBaseLogits, buffer, active_outputs));
      base_logits = std::move(buffer);
    } else {
      // An output that the drafter does not read still needs a buffer.
      other_output_names.emplace_back(name);
      active_outputs.insert_or_assign(other_output_names.back(),
                                      std::move(buffer));
    }
  }

  // The token with the largest logit of every row of `logits`: on NVIDIA's
  // backend the device finds it, next to the logits.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Sampler> sampler,
      CreateMtpGreedySampler(backend, /*batch_size=*/1, GreedySamplerParams(),
                             std::cref(host.env), logits_rows, vocab_size,
                             ActivationDataType::FLOAT32));
  LITERT_ASSIGN_OR_RETURN(TensorBuffer sampled_ids_tensor,
                          CreateTensorBuffer<int32_t>({1, logits_rows}));

  // The refinement head.
  std::unique_ptr<TopKCandidateSelector> top_k;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_outputs;
  if (has_head) {
    std::unique_ptr<NvidiaTopKCandidates> device;
    if (backend == Backend::NPU && options.device_top_k) {
      ABSL_ASSIGN_OR_RETURN(
          device, NvidiaTopKCandidates::CreateFromLoadedLibrary(host.env));
    }
    top_k = std::make_unique<TopKCandidateSelector>(
        std::move(device), num_slots - 1, vocab_size, num_candidates);
    for (absl::string_view name : {kLogits, kPrevToken, kTopKIndices}) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer buffer,
          head_model->CreateInputBuffer(kHeadSignature, name));
      head_inputs.insert_or_assign(name, std::move(buffer));
    }
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer refined_logits,
        head_model->CreateOutputBuffer(kHeadSignature, kRefinedLogits));
    head_outputs.insert_or_assign(kRefinedLogits, std::move(refined_logits));
  }

  const ParallelMtpMaskConvention convention =
      options.mask_convention.value_or(ParallelMtpMaskConvention());
  ABSL_LOG(INFO) << "ParallelMtpDrafter: drafts=" << num_draft_steps
                 << " verify=" << verifier->signature_key()
                 << " width=" << verify_width
                 << " head=" << (has_head ? "markov_ar_head on cpu" : "none")
                 << " topk="
                 << (top_k == nullptr       ? "none"
                     : top_k->uses_device() ? "device"
                                            : "host")
                 << " ring_guard=" << (options.ring_wrap_guard ? 1 : 0);
  if (options.mask_convention.has_value()) {
    ABSL_LOG(WARNING) << "ParallelMtpDrafter: the mask convention is "
                         "overridden, which is for bringing up a model: "
                      << FormatParallelMtpMaskConvention(convention);
  }

  return absl::WrapUnique(new ParallelMtpDrafter(Parts{
      .base_model = host.base_model,
      .embedding_lookup = *host.embedding_lookup,
      .copier = *host.copier,
      .verifier = std::move(verifier),
      .drafter_model = std::move(drafter_model),
      .head_model = std::move(head_model),
      .geometry = geometry,
      .convention = convention,
      .base_local_ring = base_local_ring,
      .ring_wrap_guard = options.ring_wrap_guard,
      .num_draft_steps = num_draft_steps,
      .vocab_size = vocab_size,
      .activation_bytes = static_cast<size_t>(activation_dim) * sizeof(float),
      .embeddings = std::move(embeddings),
      .activations = std::move(activations),
      .input_pos = std::move(input_pos),
      .mask = std::move(mask),
      .local_mask = std::move(local_mask),
      .logits = std::move(logits),
      .base_logits = std::move(base_logits),
      .kv_names = std::move(kv_names),
      .other_output_names = std::move(other_output_names),
      .active_inputs = std::move(active_inputs),
      .active_outputs = std::move(active_outputs),
      .sampler = std::move(sampler),
      .sampled_ids_tensor = std::move(sampled_ids_tensor),
      .sampled_rows = logits_rows,
      .top_k = std::move(top_k),
      .head_inputs = std::move(head_inputs),
      .head_outputs = std::move(head_outputs),
  }));
}

ParallelMtpDrafter::~ParallelMtpDrafter() {
  std::vector<std::string> accepted_by_position;
  accepted_by_position.reserve(stats_.accepted_by_position.size());
  for (size_t k = 0; k < stats_.accepted_by_position.size(); ++k) {
    accepted_by_position.push_back(absl::StrCat(
        stats_.accepted_by_position[k], "/", stats_.drafted_by_position[k]));
  }
  ABSL_LOG(INFO)
      << "ParallelMtpDrafter: rounds=" << stats_.rounds
      << " drafted=" << stats_.drafted_tokens
      << " accepted=" << stats_.accepted_tokens
      << " emitted=" << stats_.emitted_tokens << " accepted_by_position=["
      << absl::StrJoin(accepted_by_position, ", ") << "] accepted_per_round=["
      << absl::StrJoin(stats_.accepted_per_round, ",")
      << "] drafter_runs=" << stats_.drafter_runs
      << " head_runs=" << stats_.head_runs
      << " device_topk_rounds=" << stats_.device_topk_rounds
      << " host_topk_rounds=" << stats_.host_topk_rounds
      << " constrained_rounds=" << stats_.constrained_rounds
      << " truncated_rounds=" << stats_.truncated_rounds
      << " primes=" << stats_.primes
      << " host_fill_ms=" << absl::ToDoubleMilliseconds(stats_.host_fill_time)
      << " activation_copy_ms="
      << absl::ToDoubleMilliseconds(stats_.activation_copy_time)
      << " drafter_ms=" << absl::ToDoubleMilliseconds(stats_.drafter_time)
      << " topk_ms=" << absl::ToDoubleMilliseconds(stats_.topk_time)
      << " head_ms=" << absl::ToDoubleMilliseconds(stats_.head_time)
      << " verify_ms=" << absl::ToDoubleMilliseconds(stats_.verify_time);
}

LitertState::StateBuffers ParallelMtpDrafter::OwnStateBufferKeys(
    LitertState::StateBuffers raw) {
  const auto own = [this](absl::string_view name) -> absl::string_view {
    auto it = state_names_.find(name);
    if (it == state_names_.end()) {
      it = state_names_.emplace(name).first;
    }
    return *it;
  };
  LitertState::StateBuffers owned;
  owned.input_buffers.reserve(raw.input_buffers.size());
  for (auto& [name, buffer] : raw.input_buffers) {
    owned.input_buffers.emplace(own(name), std::move(buffer));
  }
  owned.output_buffers.reserve(raw.output_buffers.size());
  for (auto& [name, buffer] : raw.output_buffers) {
    owned.output_buffers.emplace(own(name), std::move(buffer));
  }
  return owned;
}

absl::Status ParallelMtpDrafter::UpdateVerifierSamplerConfig(
    const proto::SamplerParameters& sampler_params) {
  return verifier_->UpdateSamplerConfig(sampler_params);
}

absl::Status ParallelMtpDrafter::SetLenience(float lenience) {
  if (std::isnan(lenience) || lenience < 0.0f || lenience > 1.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lenience must be in [0, 1], got ", lenience, "."));
  }
  lenience_ = lenience;
  return absl::OkStatus();
}

int ParallelMtpDrafter::MaxDraftTokensAt(int position) const {
  return MaxParallelMtpDraftsAt(position, num_draft_steps_, verifier_->width(),
                                base_local_ring_, ring_wrap_guard_);
}

absl::Status ParallelMtpDrafter::Prime(
    int position, int /*token_id*/,
    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
        decode_output_buffers) {
  if (position < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Prime position must be >= 1, got ", position, "."));
  }
  const auto activations = decode_output_buffers.find(kActivations);
  if (activations == decode_output_buffers.end()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "The outputs of the decode step have no `", kActivations, "`."));
  }
  // Until the copy has succeeded, the activations are those of no position.
  primed_position_ = -1;
  LITERT_ASSIGN_OR_RETURN(TensorBuffer decode_activations,
                          activations->second.Duplicate());
  const absl::Time start = absl::Now();
  const TensorBufferRegionCopy copy = {.src = &decode_activations,
                                       .src_offset = 0,
                                       .dst = &activations_,
                                       .dst_offset = 0,
                                       .size = activation_bytes_};
  ABSL_RETURN_IF_ERROR(copier_.Copy(absl::MakeConstSpan(&copy, 1)));
  stats_.activation_copy_time += absl::Now() - start;
  ++stats_.primes;
  primed_position_ = position;
  return absl::OkStatus();
}

absl::Status ParallelMtpDrafter::FillInputs(int position, int token_id) {
  const size_t num_slots = geometry_.slot_size;
  LITERT_ASSIGN_OR_RETURN(auto input_pos,
                          TensorBufferScopedLock::Create<int32_t>(
                              input_pos_, TensorBuffer::LockMode::kWrite));
  LITERT_ASSIGN_OR_RETURN(auto mask,
                          TensorBufferScopedLock::Create<bool>(
                              mask_, TensorBuffer::LockMode::kWrite));
  const auto fill = [&](absl::Span<bool> local_mask) {
    return FillParallelMtpInputs(
        geometry_, convention_, position, num_draft_steps_,
        absl::MakeSpan(input_pos.second, num_slots),
        absl::MakeSpan(mask.second,
                       num_slots * (geometry_.global_context + num_slots)),
        local_mask);
  };
  if (local_mask_.has_value()) {
    LITERT_ASSIGN_OR_RETURN(auto local_mask,
                            TensorBufferScopedLock::Create<bool>(
                                *local_mask_, TensorBuffer::LockMode::kWrite));
    ABSL_RETURN_IF_ERROR(fill(absl::MakeSpan(
        local_mask.second, num_slots * (geometry_.local_ring + num_slots))));
  } else {
    ABSL_RETURN_IF_ERROR(fill({}));
  }
  return embedding_lookup_.LookupPrefill(absl::MakeConstSpan(&token_id, 1),
                                         &embeddings_, /*token_offset=*/0);
}

absl::Status ParallelMtpDrafter::RunDrafter(
    const LitertState::StateBuffers& state_buffers) {
  // The drafter reads the caches that the verify pass of the round reads.
  for (const std::string& name : kv_names_) {
    const auto cache = state_buffers.input_buffers.find(name);
    if (cache == state_buffers.input_buffers.end()) {
      return absl::FailedPreconditionError(absl::StrCat(
          "The state of the base model has no KV cache `", name, "`."));
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer duplicate, cache->second.Duplicate());
    active_inputs_.insert_or_assign(name, std::move(duplicate));
  }
  for (auto& [name, buffer] : active_outputs_) {
    LITERT_RETURN_IF_ERROR(buffer.ClearEvent());
  }
  bool async = true;
  std::optional<Options> run_options;
  if (run_options_factory_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(run_options, CreateRunOptions(*run_options_factory_));
  }
  LITERT_RETURN_IF_ERROR(drafter_model_.RunAsync(
      kDrafterSignature, active_inputs_, active_outputs_, async,
      GetRunOptionsPtr(run_options)));
  ++stats_.drafter_runs;
  return absl::OkStatus();
}

absl::StatusOr<int> ParallelMtpDrafter::RunHead(absl::Span<const int32_t> ids,
                                                absl::Span<const float> values,
                                                int prev_token) {
  const absl::Time start = absl::Now();
  const int32_t prev_token_id = prev_token;
  LITERT_RETURN_IF_ERROR(head_inputs_.at(kLogits).Write<float>(values));
  LITERT_RETURN_IF_ERROR(head_inputs_.at(kTopKIndices).Write<int32_t>(ids));
  LITERT_RETURN_IF_ERROR(
      head_inputs_.at(kPrevToken)
          .Write<int32_t>(absl::MakeConstSpan(&prev_token_id, 1)));
  LITERT_RETURN_IF_ERROR(
      head_model_->Run(kHeadSignature, head_inputs_, head_outputs_));
  LITERT_RETURN_IF_ERROR(head_outputs_.at(kRefinedLogits)
                             .Read<float>(absl::MakeSpan(refined_logits_)));
  ++stats_.head_runs;
  stats_.head_time += absl::Now() - start;
  const int best = FirstFiniteMaximum(refined_logits_);
  return best < 0 ? -1 : ids[best];
}

absl::Status ParallelMtpDrafter::DraftTokens(
    DraftConstraintStates* absl_nullable constraints) {
  drafts_.clear();
  ABSL_RETURN_IF_ERROR(constraints != nullptr ? DraftConstrained(*constraints)
                                              : DraftUnconstrained());
  if (static_cast<int>(drafts_.size()) < num_draft_steps_) {
    ++stats_.truncated_rounds;
  }
  return absl::OkStatus();
}

absl::Status ParallelMtpDrafter::DraftUnconstrained() {
  // The largest logit of every row of `logits`. Greedy: the uniforms are not
  // read.
  const absl::Time start = absl::Now();
  ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
      logits_, sampled_ids_tensor_, /*scores_tensor=*/nullptr,
      sampler_uniforms_));
  LITERT_RETURN_IF_ERROR(
      sampled_ids_tensor_.Read<int32_t>(absl::MakeSpan(sampled_ids_)));
  // The first lock of the outputs waits for the drafter's run.
  stats_.drafter_time += absl::Now() - start;

  if (!has_markov_head()) {
    for (int step = 0; step < num_draft_steps_; ++step) {
      if (!IsToken(sampled_ids_[step])) {
        break;
      }
      drafts_.push_back(sampled_ids_[step]);
    }
    return absl::OkStatus();
  }

  if (!IsToken(sampled_ids_[0])) {
    return absl::OkStatus();
  }
  drafts_.push_back(sampled_ids_[0]);
  if (num_draft_steps_ == 1) {
    return absl::OkStatus();
  }
  // The candidates of all the further steps at once, then the head once per
  // step: it needs the token of the step before.
  const absl::Time topk_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(const TopKCandidateSelector::Path path,
                        top_k_->Select(*base_logits_, num_draft_steps_ - 1));
  stats_.topk_time += absl::Now() - topk_start;
  if (path == TopKCandidateSelector::Path::kDevice) {
    ++stats_.device_topk_rounds;
  } else {
    ++stats_.host_topk_rounds;
  }
  for (int step = 1; step < num_draft_steps_; ++step) {
    const absl::Span<int32_t> ids = top_k_->ids(step - 1);
    const absl::Span<float> values = top_k_->values(step - 1);
    if (KeepFiniteCandidates(ids, values) == 0) {
      break;
    }
    ABSL_ASSIGN_OR_RETURN(const int token,
                          RunHead(ids, values, drafts_.back()));
    if (!IsToken(token)) {
      break;
    }
    drafts_.push_back(token);
  }
  return absl::OkStatus();
}

absl::Status ParallelMtpDrafter::DraftConstrained(
    DraftConstraintStates& constraints) {
  ++stats_.constrained_rounds;
  // The logits of every step come to the host, where the constraint's masks
  // apply to them before a token or the candidates of the head are picked.
  const size_t vocab_size = vocab_size_;
  const size_t logits_rows = sampled_ids_.size();
  const size_t base_rows = has_markov_head() ? geometry_.slot_size - 1 : 0;
  host_logits_.resize((logits_rows + base_rows) * vocab_size);
  const absl::Span<float> logits =
      absl::MakeSpan(host_logits_).first(logits_rows * vocab_size);
  const absl::Span<float> base_logits =
      absl::MakeSpan(host_logits_).subspan(logits_rows * vocab_size);
  const absl::Time start = absl::Now();
  LITERT_RETURN_IF_ERROR(logits_.Read<float>(logits));
  if (has_markov_head()) {
    LITERT_RETURN_IF_ERROR(base_logits_->Read<float>(base_logits));
  }
  stats_.drafter_time += absl::Now() - start;

  for (int step = 0; step < num_draft_steps_; ++step) {
    const bool refined = has_markov_head() && step > 0;
    const absl::Span<float> row =
        refined ? base_logits.subspan((step - 1) * vocab_size, vocab_size)
                : logits.subspan(step * vocab_size, vocab_size);
    ABSL_ASSIGN_OR_RETURN(const LogitMask* mask, constraints.NextMask());
    if (mask != nullptr) {
      ABSL_RETURN_IF_ERROR(mask->Apply(row));
    }
    int token = -1;
    if (!refined) {
      token = FirstFiniteMaximum(row);
    } else {
      const absl::Span<int32_t> ids = top_k_->ids(step - 1);
      const absl::Span<float> values = top_k_->values(step - 1);
      const absl::Time topk_start = absl::Now();
      HostTopK(row, top_k_->k(), ids, values);
      stats_.topk_time += absl::Now() - topk_start;
      if (KeepFiniteCandidates(ids, values) > 0) {
        ABSL_ASSIGN_OR_RETURN(token, RunHead(ids, values, drafts_.back()));
      }
    }
    // A token that cannot be drafted, or that the constraint does not take,
    // ends the draft before it.
    if (!IsToken(token) || !constraints.Append(token).ok()) {
      break;
    }
    drafts_.push_back(token);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> ParallelMtpDrafter::Draft(
    int position, int token_id, StateInterface& state,
    RandomState* absl_nullable random_state,
    ConstrainedDecoder* absl_nullable constrained_decoder,
    absl::Span<const int> /*preceding_tokens*/) {
  // What fails before anything changes.
  if (lenience_ > 0.0f && random_state == nullptr) {
    return absl::FailedPreconditionError(
        "Lenient parallel MTP rounds require the session's random state.");
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Non-greedy parallel MTP rounds require the session's random state.");
  }
  if (primed_position_ != position) {
    return absl::FailedPreconditionError(
        primed_position_ < 0
            ? std::string("ParallelMtpDrafter must be primed before Draft().")
            : absl::StrCat("ParallelMtpDrafter is primed for position ",
                           primed_position_, ", got position ", position, "."));
  }
  auto* litert_state = dynamic_cast<LitertState*>(&state);
  if (litert_state == nullptr) {
    return absl::InvalidArgumentError(
        "ParallelMtpDrafter needs the state of a compiled model executor.");
  }

  // From here on, a failure leaves the drafter unprimed.
  primed_position_ = -1;
  ABSL_ASSIGN_OR_RETURN(
      LitertState::StateBuffers raw_state_buffers,
      litert_state->GetStateBuffers(base_model_, verifier_->signature_key()));
  const LitertState::StateBuffers state_buffers =
      OwnStateBufferKeys(std::move(raw_state_buffers));

  // As a decode step, the round starts by feeding the pending token to the
  // decoder's state.
  std::optional<DraftConstraintStates> constraints;
  if (constrained_decoder != nullptr) {
    const Constraint& constraint = *constrained_decoder->GetConstraint();
    ABSL_ASSIGN_OR_RETURN(const Constraint::State* decoder_state,
                          constrained_decoder->GetState(0));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Constraint::State> start,
        AdvanceConstraintState(constraint, *decoder_state, token_id));
    constraints.emplace(constraint, std::move(start));
  }
  DraftConstraintStates* constraints_ptr =
      constraints.has_value() ? &*constraints : nullptr;

  const absl::Time drafting_start = absl::Now();
  ABSL_RETURN_IF_ERROR(FillInputs(position, token_id));
  const absl::Time run_start = absl::Now();
  stats_.host_fill_time += run_start - drafting_start;
  ABSL_RETURN_IF_ERROR(RunDrafter(state_buffers));
  stats_.drafter_time += absl::Now() - run_start;
  ABSL_RETURN_IF_ERROR(DraftTokens(constraints_ptr));
  absl::Duration drafting_time = absl::Now() - drafting_start;

  const absl::Time verify_start = absl::Now();
  std::optional<LlmLiteRtVerifier::Lenience> lenience;
  if (lenience_ > 0.0f && random_state != nullptr) {
    lenience.emplace(
        LlmLiteRtVerifier::Lenience{lenience_, random_state->drafter_lenience});
  }
  ABSL_ASSIGN_OR_RETURN(
      VerifyPassResult pass,
      verifier_->Verify(
          position, token_id, drafts_, state_buffers, constraints_ptr,
          random_state != nullptr ? &random_state->sampling : nullptr,
          lenience));
  // The pass takes all the draft tokens, so it always decodes a token after
  // the accepted ones.
  RET_CHECK(pass.outcome.next_token.has_value());
  const absl::Duration verify_time = absl::Now() - verify_start;
  if (constrained_decoder != nullptr) {
    ABSL_RETURN_IF_ERROR(
        constrained_decoder->SetState(0, std::move(pass.constraint_state)));
  }

  // The activations of the last accepted token are those before the new
  // pending token: the input of the next round.
  const int num_accepted = pass.outcome.num_accepted;
  const absl::Time copy_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * verify_activations,
                        verifier_->GetOutputBuffer(kActivations));
  const TensorBufferRegionCopy copy = {
      .src = verify_activations,
      .src_offset = static_cast<size_t>(num_accepted) * activation_bytes_,
      .dst = &activations_,
      .dst_offset = 0,
      .size = activation_bytes_};
  ABSL_RETURN_IF_ERROR(copier_.Copy(absl::MakeConstSpan(&copy, 1)));
  const absl::Duration copy_time = absl::Now() - copy_start;
  stats_.activation_copy_time += copy_time;
  drafting_time += copy_time;
  primed_position_ = position + num_accepted + 1;

  const int num_drafted = static_cast<int>(drafts_.size());
  last_round_stats_ = SpeculativeRoundStats{
      .drafted_tokens = num_drafted,
      .accepted_tokens = num_accepted,
      .emitted_tokens = num_accepted + 1,
      .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
      .drafting_time = drafting_time,
      .verify_time = verify_time,
  };
  ++stats_.rounds;
  stats_.drafted_tokens += num_drafted;
  stats_.accepted_tokens += num_accepted;
  stats_.emitted_tokens += num_accepted + 1;
  stats_.verify_time += verify_time;
  for (int k = 0; k < num_drafted; ++k) {
    ++stats_.drafted_by_position[k];
    if (k < num_accepted) {
      ++stats_.accepted_by_position[k];
    }
  }
  if (stats_.accepted_per_round.size() < kMaxListedRounds) {
    stats_.accepted_per_round.push_back(num_accepted);
  }

  std::vector<int> tokens(drafts_.begin(), drafts_.begin() + num_accepted);
  tokens.push_back(*pass.outcome.next_token);
  return std::vector<std::vector<int>>{std::move(tokens)};
}

}  // namespace litert::lm::nvidia
