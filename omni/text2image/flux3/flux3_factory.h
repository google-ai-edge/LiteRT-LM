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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_FACTORY_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_FACTORY_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/text2image/flux3/flux3_model_config.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/t2i_compile_utils.h"
#include "omni/text2image/text2image_session.h"
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::text2image {

// Compiles and registers all FLUX.3-klein LiteRT subgraphs (text encoder
// shards, DiT initial/txt_mode/img_mode/single_block/final shards, and VAE
// decoder) declared by bundle metadata into `resources`.
absl::Status InitFlux3Resources(
    Flux3ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    absl::string_view litert_dispatch_lib_dir = "",
    bool npu_allow_cpu_fallback = false,
    const MessageLite* absl_nullable session_config = nullptr,
    bool use_embedded_metadata = true);

// Test hook accepting a custom `graph_compiler` to observe compilation options,
// partition policy scoping, and acceleration checks for every graph.
absl::Status InitFlux3ResourcesForTesting(
    Flux3ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    T2iGraphCompilerFn graph_compiler,
    const MessageLite* absl_nullable session_config = nullptr,
    bool use_embedded_metadata = true);

// Instantiates all FLUX.3-klein pipeline stages (`PromptSource`,
// `Flux3TextEncoderStage`, `Flux3DenoiserStage`, `VaeDecoderStage`).
absl::Status CreateFlux3Components(
    const Flux3ModelConfig& config,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage);

// Returns a `LeasedText2ImageSessionFactory::ComponentBuilder` that applies
// session overrides (`width`/`height`, `num_inference_steps`, `seed`) onto
// `base_config` and builds the FLUX.3 pipeline stages.
LeasedText2ImageSessionFactory::ComponentBuilder MakeFlux3ComponentBuilder(
    Flux3ModelConfig base_config);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_FACTORY_H_
