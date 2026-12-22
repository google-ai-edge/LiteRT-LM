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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_UTILS_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/litert_lm_engine_runner.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/model_resources.h"
#include "omni/omni_engine.h"
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni {

// Creates ExecutorInputs from a text token IDs TensorBuffer.
//
// args
// - buffer: TensorBuffer containing token IDs.
//
// returns
// - Populated ExecutorInputs with ExecutorTextData on success, or error status.
absl::StatusOr<lm::ExecutorInputs> CreateExecutorInputsWithText(
    const TensorBuffer& buffer);

// Creates ExecutorInputs from an audio embeddings TensorBuffer.
//
// args
// - buffer: TensorBuffer containing audio embeddings.
//
// returns
// - Populated ExecutorInputs with ExecutorAudioData on success, or error
// status.
absl::StatusOr<lm::ExecutorInputs> CreateExecutorInputsWithAudio(
    const TensorBuffer& buffer);

// Creates ExecutorInputs from a vision embeddings TensorBuffer.
//
// args
// - buffer: TensorBuffer containing vision embeddings.
//
// returns
// - Populated ExecutorInputs with ExecutorVisionData on success, or error
// status.
absl::StatusOr<lm::ExecutorInputs> CreateExecutorInputsWithVision(
    const TensorBuffer& buffer);

// Options for loading and compiling LiteRT models across Omni pipelines.
struct ModelOptions {
  // Directory containing model files on the filesystem.
  std::string model_dir;
  // Directory for storing backend cache (e.g., XNNPACK or GPU cache).
  std::string cache_dir;
  // Directory containing LiteRT NPU dispatch / compiler plugin libraries.
  std::string litert_dispatch_lib_dir;
  // When true on NVIDIA NPU, disables CPU fallback and rejects partial
  // compilation so the graph must be fully accelerated.
  bool npu_require_full_acceleration = false;
  // Execution backend (e.g., CPU, GPU, NPU).
  lm::Backend backend = lm::Backend::CPU;
  // Number of threads for CPU execution.
  int num_threads = 4;
  // Deprecated: prefer `gpu_precision`.
  // If true, forces FP32 precision on GPU instead of FP16.
  bool force_fp32_on_gpu = false;
  // Optional explicit GPU precision override. When set, takes precedence over
  // `force_fp32_on_gpu`.
  std::optional<GpuOptions::Precision> gpu_precision;
  // Patterns for tensor names to be declared as external tensors for GPU
  // (ml_drift).
  std::vector<std::string> external_tensor_patterns;
};

// Parses a backend name ("cpu", "gpu", "npu", case-insensitive) into
// `OmniEngine::Settings::Backend`.
//
// args
// - backend_str: Backend string identifier.
//
// returns
// - Corresponding `OmniEngine::Settings::Backend` on success, or
//   `InvalidArgumentError` if unsupported.
absl::StatusOr<OmniEngine::Settings::Backend> ParseOmniBackend(
    absl::string_view backend_str);

// Converts `OmniEngine::Settings::Backend` to `lm::Backend`.
//
// args
// - backend: `OmniEngine::Settings::Backend` enum value.
//
// returns
// - Corresponding `lm::Backend` enum value.
lm::Backend ToLmBackend(OmniEngine::Settings::Backend backend);

// Parses an optional GPU precision string ("", "fp16", "fp16_32", "fp32",
// case-insensitive; leading/trailing ASCII whitespace is ignored). Empty string
// returns `std::nullopt`.
absl::StatusOr<std::optional<GpuOptions::Precision>> ParseGpuPrecision(
    absl::string_view precision_str);

// Returns the effective explicit GPU precision override for `settings`:
// `settings.gpu_precision` if set (and not `kDefault`), otherwise
// `GpuOptions::Precision::kFp32` when the deprecated
// `settings.force_fp32_on_gpu` is true, or `std::nullopt` when no override is
// configured.
std::optional<GpuOptions::Precision> EffectiveGpuPrecision(
    const OmniEngine::Settings& settings);

// Resolves the effective GPU precision for a subgraph with precedence:
// `subgraph_override` > `default_override` > `force_fp32_on_gpu` (`kFp32`) >
// `default_precision`.
GpuOptions::Precision ResolveGpuPrecision(
    std::optional<GpuOptions::Precision> subgraph_override,
    std::optional<GpuOptions::Precision> default_override,
    bool force_fp32_on_gpu, GpuOptions::Precision default_precision);

// Resolves the effective GPU precision for `options`, giving explicit
// `options.gpu_precision` precedence over `options.force_fp32_on_gpu`.
GpuOptions::Precision ResolveGpuPrecision(const ModelOptions& options);

// Resolves the LLM executor GPU activation data type for `options`
// (`kFp32` -> `FLOAT32`, `kFp16` / `kFp16WithFp32Accum` -> `FLOAT16`).
lm::ActivationDataType ResolveGpuActivationDataType(
    const ModelOptions& options);

// Converts `OmniEngine::Settings` to `ModelOptions` for LM runners.
//
// args
// - settings: `OmniEngine::Settings` containing model_path, cache_dir, backend,
//   and num_threads.
//
// returns
// - Populated `ModelOptions` instance.
ModelOptions ToLmModelOptions(const OmniEngine::Settings& settings);

// Creates a tokenizer from `lm_resources` if non-null, or from
// `tokenizer_path` otherwise.
//
// args
// - lm_resources: Optional opened `lm::ModelResources` container.
// - tokenizer_path: Fallback filesystem path to a tokenizer file.
//
// returns
// - Unique pointer to `Tokenizer` on success, or error status on failure.
absl::StatusOr<std::unique_ptr<::litert::support::Tokenizer>> CreateTokenizer(
    lm::ModelResources* absl_nullable lm_resources,
    absl::string_view tokenizer_path);

// Checks if a file exists and is readable at the specified path.
//
// args
// - path: Absolute or relative file path to check.
//
// returns
// - absl::OkStatus() if file is readable, or absl::NotFoundError otherwise.
absl::Status CheckFileReadable(absl::string_view path);

// Reads content of a file from the filesystem.
//
// args
// - path: Absolute or relative file path to read.
//
// returns
// - String containing file binary data on success, or error status.
absl::StatusOr<std::string> LoadFile(absl::string_view path);

// Reads content of a file from directory and filename.
//
// args
// - model_dir: Directory containing the file.
// - filename: Relative filename to load.
//
// returns
// - String containing file binary data on success, or error status.
absl::StatusOr<std::string> LoadFile(absl::string_view model_dir,
                                     absl::string_view filename);

// Downloads a file from `url` to `target_path` using curl.
//
// args
// - url: Remote URL to download from.
// - target_path: Destination filesystem path.
//
// returns
// - absl::OkStatus() on success, or error status on failure.
absl::Status DownloadFileWithCurl(absl::string_view url,
                                  absl::string_view target_path);

// Resolves a `.litertlm` container file path from `model_folder`. If
// `model_folder` is a `.litertlm` regular file, returns it directly; if it is a
// directory, returns the first `.litertlm` regular file inside it; otherwise
// returns an empty string.
//
// args
// - model_folder: Path to a `.litertlm` file or directory.
//
// returns
// - Resolved `.litertlm` file path, or empty string if none is found.
std::string ResolveLitertLmPath(absl::string_view model_folder);

// Resolves the directory passed as `kDispatchLibraryDir` and
// `kCompilerPluginLibraryDir` for NPU execution:
//   1. `explicit_dir`, if non-empty.
//   2. On Android, the directory containing the loaded `.so` library (e.g. an
//      APK's extracted `nativeLibraryDir` with
//      `android:extractNativeLibs="true"`) when it contains a regular
//      `libLiteRtDispatch_*.so` file.
//   3. The parent directory of `model_path`.
std::string ResolveNpuDispatchLibraryDir(absl::string_view explicit_dir,
                                         absl::string_view model_path);

// Creates a shared lm::ModelResources from a .litertlm container file path.
//
// args
// - model_path: Path to the `.litertlm` container file.
//
// returns
// - Shared pointer to `lm::ModelResources` on success, or error status on
//   failure.
absl::StatusOr<std::shared_ptr<lm::ModelResources>> CreateLmModelResources(
    absl::string_view model_path);

// Creates LiteRT compilation options from `options`.
//
// `model_path` is the file the model weights are read from; it only feeds the
// on-disk cache key so caches are invalidated when that file changes.
//
// args
// - options: ModelOptions containing cache_dir, backend, num_threads, etc.
// - model_name: Logical model name used for cache naming.
// - model_path: Filesystem path to the model weights file for cache key
//   invalidation.
//
// returns
// - Configured `Options` instance on success, or error status on failure.
absl::StatusOr<Options> CreateCompilationOptions(const ModelOptions& options,
                                                 absl::string_view model_name,
                                                 absl::string_view model_path);

// Creates and compiles a LiteRT model from filesystem path.
//
// args
// - env: LiteRT environment instance.
// - options: ModelOptions containing model directory, cache_dir, backend, etc.
// - model_filename: Model file name to load.
//
// returns
// - CompiledModel instance on success, or error status on failure.
absl::StatusOr<CompiledModel> CreateCompiledModel(
    Environment& env, const ModelOptions& options,
    absl::string_view model_filename);

// Compiles a `CompiledModel` for `model_type` from `lm_resources` if non-null,
// or from `settings.model_path` otherwise.
//
// args
// - settings: `OmniEngine::Settings` containing model_path and cache_dir.
// - env: LiteRT environment instance.
// - options: Pre-configured LiteRT compilation options.
// - lm_resources: Optional opened `lm::ModelResources` container.
// - model_type: Wire-string or enum model type identifier within the
//   `.litertlm` container.
//
// returns
// - Unique pointer to `CompiledModel` on success, or error status on failure.
absl::StatusOr<std::unique_ptr<CompiledModel>> CreateCompiledModel(
    const OmniEngine::Settings& settings, Environment& env, Options& options,
    lm::ModelResources* absl_nullable lm_resources,
    absl::string_view model_type);

template <typename ModelTypeT,
          typename = std::enable_if_t<std::is_enum_v<ModelTypeT>>>
absl::StatusOr<std::unique_ptr<CompiledModel>> CreateCompiledModel(
    const OmniEngine::Settings& settings, Environment& env, Options& options,
    lm::ModelResources* absl_nullable lm_resources, ModelTypeT model_type) {
  return CreateCompiledModel(settings, env, options, lm_resources,
                             lm::TfLiteModelTypeToWireString(model_type));
}

// Creates and compiles a LiteRT model from an in-memory buffer.
//
// args
// - env: LiteRT environment instance.
// - options: ModelOptions containing cache_dir, backend, etc.
// - model_buffer: In-memory TFLite flatbuffer bytes.
// - model_name: Logical model name used for cache naming / logging.
//
// returns
// - CompiledModel instance on success, or error status on failure.
absl::StatusOr<CompiledModel> CreateCompiledModelFromBuffer(
    Environment& env, const ModelOptions& options,
    absl::string_view model_buffer, absl::string_view model_name);

// Creates and compiles a LiteRT model for use with StatefulLiteRtRunner,
// automatically declaring the recurrent state tensors as external tensors for
// GPU (ml_drift).
//
// args
// - env: LiteRT environment instance.
// - options: ModelOptions containing model directory, cache_dir, backend, etc.
// - model_filename: Model file name to load.
// - signature_name: Name of the stateful signature (or empty for default).
// - num_non_state_inputs: Number of leading non-state inputs in the signature.
// - num_non_state_outputs: Number of leading non-state outputs in the
//   signature.
//
// returns
// - CompiledModel instance on success, or error status on failure.
absl::StatusOr<CompiledModel> CreateCompiledModelForStatefulRunner(
    Environment& env, const ModelOptions& options,
    absl::string_view model_filename, absl::string_view signature_name,
    size_t num_non_state_inputs, size_t num_non_state_outputs);

// Creates a LiteRtLmRunner from model directory and filename.
//
// `LiteRtLmRunner` exposes `DecodeLogits()` for CPU-side decoding (e.g., via
// `LmDecoder`), so `sampler_backend` is always configured to `lm::Backend::CPU`
// to preserve the model's FP32 output logits buffer even when `options.backend`
// is `lm::Backend::GPU` (which runs inference in FP16 precision by default).
//
// args
// - env: LiteRT environment instance.
// - options: ModelOptions containing model directory, cache_dir, backend, etc.
// - model_filename: Model file name to load.
//
// returns
// - Unique pointer to LiteRtLmRunner on success, or error status on failure.
absl::StatusOr<std::unique_ptr<LiteRtLmRunner>> CreateLmRunner(
    Environment& env, const ModelOptions& options,
    absl::string_view model_filename);

// Creates a LiteRtLmEngineRunner backed by litert::lm::Engine from pre-built
// `lm::EngineSettings`.
//
// args
// - engine_settings: Configured `lm::EngineSettings` (its main executor
//   `ModelAssets` must carry a readable file path or `ScopedFile`).
//
// returns
// - Unique pointer to LiteRtLmEngineRunner on success, or error status.
absl::StatusOr<std::unique_ptr<LiteRtLmEngineRunner>> CreateLmEngineRunner(
    lm::EngineSettings engine_settings);

// Creates a LiteRtLmEngineRunner backed by litert::lm::Engine.
//
// args
// - env: LiteRT environment instance.
// - options: ModelOptions containing model directory, cache_dir, backend, etc.
// - model_filename: Model file name to load.
//
// returns
// - Unique pointer to LiteRtLmEngineRunner on success, or error status.
absl::StatusOr<std::unique_ptr<LiteRtLmEngineRunner>> CreateLmEngineRunner(
    Environment& env, const ModelOptions& options,
    absl::string_view model_filename);

// Resolves the input tensor index corresponding to a signature tensor name.
//
// args
// - model: CompiledModel instance.
// - tensor_name: Name of the input tensor.
//
// returns
// - Resolved tensor index, or NotFoundError if not present.
absl::StatusOr<size_t> ResolveInputIndex(const CompiledModel& model,
                                         absl::string_view tensor_name);

// Resolves the output tensor index corresponding to a signature tensor name.
//
// args
// - model: CompiledModel instance.
// - tensor_name: Name of the output tensor.
//
// returns
// - Resolved tensor index, or NotFoundError if not present.
absl::StatusOr<size_t> ResolveOutputIndex(const CompiledModel& model,
                                          absl::string_view tensor_name);

// Declarative binding used by `ResolveSignatureTensorIndices` to map candidate
// tensor names in a signature to caller-owned index slots.
struct SignatureTensorBinding {
  absl::string_view label;
  std::vector<absl::string_view> candidate_names;
  size_t* absl_nullable index_out = nullptr;
  bool required = true;
  bool* absl_nullable found_out = nullptr;
};

// Returns true if `model` exposes `signature_key`.
bool HasSignature(const CompiledModel& model, absl::string_view signature_key);

// Returns the ordered input or output tensor names for `signature_key` (or the
// default signature when empty).
absl::StatusOr<std::vector<std::string>> GetSignatureTensorNames(
    const CompiledModel& model, absl::string_view signature_key, bool is_input);

// Resolves the first matching name from `candidate_names` inside `names`, or
// returns InvalidArgumentError mentioning `label` and available names.
absl::StatusOr<size_t> ResolveTensorIndex(
    absl::Span<const std::string> names,
    absl::Span<const absl::string_view> candidate_names,
    absl::string_view label);

// Resolves batches of signature input and output tensor indices from
// candidate name lists.
absl::Status ResolveSignatureTensorIndices(
    const CompiledModel& model, absl::string_view signature_key,
    absl::Span<const SignatureTensorBinding> input_bindings,
    absl::Span<const SignatureTensorBinding> output_bindings = {});

// Resolves signature input index for positional `args_<arg_index>` style names,
// with `fallback_name` and positional fallback if `arg_index < num_inputs`.
// Returns `InvalidArgumentError` if a non-empty `signature_key` is not present.
absl::StatusOr<size_t> ResolveSignatureArgInputIndex(
    const CompiledModel& model, size_t arg_index,
    absl::string_view fallback_name = "", absl::string_view signature_key = "");

// Constructs a `ModelOptions` struct with common runner defaults.
ModelOptions MakeModelOptions(
    absl::string_view model_dir, absl::string_view cache_dir,
    lm::Backend backend, int num_threads, bool force_fp32_on_gpu = false,
    std::optional<GpuOptions::Precision> gpu_precision = std::nullopt,
    absl::string_view litert_dispatch_lib_dir = "");

// Returns `existing_resources` if non-null, otherwise locates `.litertlm` in
// `model_path` and opens shared `lm::ModelResources`.
absl::StatusOr<std::shared_ptr<lm::ModelResources>> ResolveOrOpenLmResources(
    absl::string_view model_path,
    std::shared_ptr<lm::ModelResources> absl_nullable existing_resources,
    absl::string_view model_label = "LiteRT");

// Compiles a `TFLiteModel` section identified by wire string or capability
// enum and registers it in `resources` under `resource_name`. Attaches
// `lm_resources` to `resources` if not already set so `resources` keeps the
// backing FlatBuffer slices alive; returns `InvalidArgumentError` if
// `lm_resources` is null or conflicts with a different `lm::ModelResources`
// already attached to `resources`.
absl::Status CompileAndRegisterTfLiteSection(
    Environment& env, const std::shared_ptr<lm::ModelResources>& lm_resources,
    const ModelOptions& options, absl::string_view model_type_wire_string,
    absl::string_view resource_name, ModelResources& resources);

template <typename ModelTypeT,
          typename = std::enable_if_t<std::is_enum_v<ModelTypeT>>>
absl::Status CompileAndRegisterTfLiteSection(
    Environment& env, const std::shared_ptr<lm::ModelResources>& lm_resources,
    const ModelOptions& options, ModelTypeT model_type,
    absl::string_view resource_name, ModelResources& resources) {
  return CompileAndRegisterTfLiteSection(
      env, lm_resources, options, lm::TfLiteModelTypeToWireString(model_type),
      resource_name, resources);
}

// Compiles a `GenericBinaryData` TFLite section named `section_name` and
// registers it in `resources` under `resource_name`. Attaches `lm_resources`
// to `resources` if not already set so `resources` keeps the backing
// FlatBuffer slices alive; returns `InvalidArgumentError` if `lm_resources` is
// null or conflicts with a different `lm::ModelResources` already attached to
// `resources`.
absl::Status CompileAndRegisterGenericBinarySection(
    Environment& env, const std::shared_ptr<lm::ModelResources>& lm_resources,
    const ModelOptions& options, absl::string_view section_name,
    absl::string_view resource_name, ModelResources& resources);

// Compiles a contiguous sequence of `TFLiteModel` shard sections and registers
// them under `<resource_prefix><start_index + i>`. Attaches `lm_resources` to
// `resources` if not already set so `resources` keeps the backing FlatBuffer
// slices alive; returns `InvalidArgumentError` if `lm_resources` is null or
// conflicts with a different `lm::ModelResources` already attached to
// `resources`.
absl::Status CompileIndexedTfLiteSections(
    Environment& env, const std::shared_ptr<lm::ModelResources>& lm_resources,
    const ModelOptions& options,
    absl::Span<const absl::string_view> model_type_wire_strings,
    absl::string_view resource_prefix, ModelResources& resources,
    size_t start_index = 0);

template <typename ModelTypeT,
          typename = std::enable_if_t<std::is_enum_v<ModelTypeT>>>
absl::Status CompileIndexedTfLiteSections(
    Environment& env, const std::shared_ptr<lm::ModelResources>& lm_resources,
    const ModelOptions& options, absl::Span<const ModelTypeT> model_types,
    absl::string_view resource_prefix, ModelResources& resources,
    size_t start_index = 0) {
  std::vector<std::string> wire_strings;
  wire_strings.reserve(model_types.size());
  for (ModelTypeT model_type : model_types) {
    wire_strings.push_back(lm::TfLiteModelTypeToWireString(model_type));
  }
  std::vector<absl::string_view> wire_views;
  wire_views.reserve(wire_strings.size());
  for (const std::string& wire_string : wire_strings) {
    wire_views.push_back(wire_string);
  }
  return CompileIndexedTfLiteSections(env, lm_resources, options, wire_views,
                                      resource_prefix, resources, start_index);
}

// Configures `RuntimeOptions::SetSelectedSignatures` on `options`.
absl::Status SetSelectedSignatures(
    Options& options, absl::Span<const absl::string_view> signature_keys);

namespace internal {

// Builds the CPU `Options` used by `CreateCpuSubmodelCompiledModel`.
absl::StatusOr<Options> CreateCpuSubmodelOptions(
    absl::string_view cache_submodel_name, const OmniEngine::Settings& settings,
    bool has_lm_resources,
    absl::Span<const absl::string_view> selected_signatures = {},
    bool enable_dynamic_xnnpack = true);

// Testable overload of `ResolveNpuDispatchLibraryDir` taking `shared_lib_dir`
// explicitly instead of probing via `dladdr`.
std::string ResolveNpuDispatchLibraryDir(absl::string_view explicit_dir,
                                         absl::string_view model_path,
                                         absl::string_view shared_lib_dir);

}  // namespace internal

// Compiles a CPU `CompiledModel` submodel (with optional cache, XNNPACK dynamic
// FC/latest-op flags, and selected signatures) — useful for autoregressive
// decoders even when outer components execute on GPU.
absl::StatusOr<std::unique_ptr<CompiledModel>> CreateCpuSubmodelCompiledModel(
    absl::string_view cache_submodel_name, const OmniEngine::Settings& settings,
    Environment& env, lm::ModelResources* absl_nullable lm_resources,
    absl::string_view model_type_wire_string,
    absl::Span<const absl::string_view> selected_signatures = {},
    bool enable_dynamic_xnnpack = true);

template <typename ModelTypeT,
          typename = std::enable_if_t<std::is_enum_v<ModelTypeT>>>
absl::StatusOr<std::unique_ptr<CompiledModel>> CreateCpuSubmodelCompiledModel(
    absl::string_view cache_submodel_name, const OmniEngine::Settings& settings,
    Environment& env, lm::ModelResources* absl_nullable lm_resources,
    ModelTypeT model_type,
    absl::Span<const absl::string_view> selected_signatures = {},
    bool enable_dynamic_xnnpack = true) {
  return CreateCpuSubmodelCompiledModel(
      cache_submodel_name, settings, env, lm_resources,
      lm::TfLiteModelTypeToWireString(model_type), selected_signatures,
      enable_dynamic_xnnpack);
}

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_UTILS_H_
