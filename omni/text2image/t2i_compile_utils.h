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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_T2I_COMPILE_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_T2I_COMPILE_UTILS_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"

namespace litert::omni::text2image {

// Hook used by tests to observe `ModelOptions`, environment variables, and
// acceleration checks for every graph compiled by a Text-to-Image factory.
// Returns whether the compiled graph is fully accelerated on non-CPU hardware.
using T2iGraphCompilerFn = absl::AnyInvocable<absl::StatusOr<bool>(
    ::litert::Environment& env, const ModelOptions& options,
    absl::string_view model_buffer, absl::string_view resource_name,
    ModelResources& resources)>;

// Resolves signature input buffer index for positional `args_<arg_index>`
// (falling back to `fallback_name` and then `arg_index` when in range).
absl::StatusOr<size_t> ResolveSignatureArgInputIndex(
    const CompiledModel& model, size_t arg_index,
    absl::string_view fallback_name = "");

// Returns the signature output tensor names of `model` (empty on failure).
std::vector<std::string> GetSignatureOutputNameList(const CompiledModel& model);

// Validates that any non-zero `width`/`height` requested in `session_config`
// (`litert.lm.proto.Text2ImageSessionConfig`) is square and matches the
// bundle's static `bundle_img_size`.
absl::Status ValidateSquareSessionImageSize(
    int bundle_img_size, absl::string_view model_display_name,
    const MessageLite* absl_nullable session_config);

// Rejects empty/`:nocache` cache directories for NVIDIA NPU Text-to-Image
// pipelines so TensorRT-RTX engines are persisted on disk.
absl::Status ValidateNvidiaNpuT2iCacheDir(absl::string_view cache_namespace,
                                          absl::string_view model_display_name,
                                          absl::string_view model_folder,
                                          absl::string_view cache_dir);

// Loads a TFLite shard buffer from `lm_resources`, trying `TFLiteModel`
// sections (`GetTFLiteModelBuffer(section_key)`) first and falling back to
// `GenericBinaryData` sections (`GetGenericBinaryDataBuffer(section_key)`).
absl::StatusOr<absl::string_view> LoadT2iShardBuffer(
    lm::ModelResources& lm_resources, absl::string_view section_key);

// Compiles `buffer` and registers it into `resources` under `resource_name`.
// When NVIDIA NPU is active, scopes `LITERT_NVIDIA_TENSORRT_PARTITION_POLICY`
// to `diffusion` plus any matching stage entries from
// `LITERT_NVIDIA_OMNI_STAGE_ENV`, logs `OMNI_NPU_GRAPH`, and enforces
// `options.npu_require_full_acceleration`.
absl::Status CompileAndRegisterT2iGraph(
    ::litert::Environment& env, const ModelOptions& options,
    absl::string_view buffer, absl::string_view resource_name,
    ModelResources& resources,
    T2iGraphCompilerFn* absl_nullable graph_compiler = nullptr);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_T2I_COMPILE_UTILS_H_
