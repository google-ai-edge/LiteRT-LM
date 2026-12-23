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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_FLUX2_FACTORY_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_FLUX2_FACTORY_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/text2image_session.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2image_metadata.pb.h"

namespace litert::omni::text2image {

// Effective per-subgraph GPU precisions for FLUX.2. By default `text_encoder`
// and `vae` run in pure FP16 while `dit` uses FP32.
struct Flux2ResolvedGpuPrecisions {
  GpuOptions::Precision textenc = GpuOptions::Precision::kFp16;
  GpuOptions::Precision dit = GpuOptions::Precision::kFp32;
  GpuOptions::Precision vae = GpuOptions::Precision::kFp16;
};

// Resolves effective per-subgraph GPU precisions for FLUX.2 from `config` and
// optional embedded `.litertlm` `embedded_metadata` (used as stage defaults
// when non-null).
absl::StatusOr<Flux2ResolvedGpuPrecisions> ResolveFlux2GpuPrecisionsForTesting(
    const Flux2ModelConfig& config,
    const lm::proto::Text2ImageMetadata* absl_nullable embedded_metadata =
        nullptr);

// Validates that any non-zero `width`/`height` requested in `session_config`
// (`litert.lm.proto.Text2ImageSessionConfig`) matches the bundle's static
// `config.img_size`. Returns `InvalidArgument` naming both sizes on mismatch.
absl::Status ValidateFlux2SessionImageSize(
    const Flux2ModelConfig& config,
    const MessageLite* absl_nullable session_config);

// Compiles and populates all FLUX.2 LiteRT models (`textenc`, `dit`, `vae_dec`)
// into shared `ModelResources`. When `use_embedded_precision_defaults` is true
// (default for direct callers), raw embedded container precision metadata
// supplies per-stage defaults; session factories backed by OmniRegistry's
// merged metadata pass false so cleared or overridden embedded precision fields
// are neither resurrected nor re-parsed.
absl::Status InitFlux2Resources(
    Flux2ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    bool use_embedded_precision_defaults = true,
    absl::string_view litert_dispatch_lib_dir = "",
    bool npu_allow_cpu_fallback = false,
    const MessageLite* absl_nullable session_config = nullptr);

// Hook used by tests to observe `ModelOptions`, environment variables, and
// acceleration checks for every graph registered by `InitFlux2Resources`.
// Returns whether the compiled graph is fully accelerated on non-CPU hardware.
using Flux2GraphCompilerFn = absl::AnyInvocable<absl::StatusOr<bool>(
    ::litert::Environment& env, const ModelOptions& options,
    absl::string_view model_buffer, absl::string_view resource_name,
    ModelResources& resources)>;

absl::Status InitFlux2ResourcesForTesting(
    Flux2ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    bool use_embedded_precision_defaults,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    Flux2GraphCompilerFn graph_compiler,
    const MessageLite* absl_nullable session_config = nullptr);

// Instantiates all stage components for a FLUX.2 image generation inference
// session.
// The first stage (`stages[0]`) is `prompt_source`, and `*output_stage` is set
// to the final `Flux2VaeDecoderStage`.
absl::Status CreateFlux2Components(
    const Flux2ModelConfig& config, absl::string_view model_folder,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage);

// Returns a `LeasedText2ImageSessionFactory::ComponentBuilder` that merges
// per-session overrides (`width`/`height`, requiring square dimensions when
// set, `num_inference_steps`, and explicit `seed`) onto `base_config` and
// constructs FLUX.2 pipeline stages via `CreateFlux2Components`.
LeasedText2ImageSessionFactory::ComponentBuilder MakeFlux2ComponentBuilder(
    Flux2ModelConfig base_config, std::string model_folder);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_FLUX2_FACTORY_H_
