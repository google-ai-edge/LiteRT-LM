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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_EXECUTOR_SUPPORT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_EXECUTOR_SUPPORT_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/cancellation_latch.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"

// What VisionLiteRtCompiledModelExecutor needs for the vision front ends whose
// encoders take pixels instead of patches (nvidia_pixtral_image_preprocess.h,
// nvidia_radio_image_preprocess.h), and for an encoder on NVIDIA's backend. The
// executor only calls Initialize() when it is created and EncodePixelImages()
// for an input map with rank-4 images.
//
// On NVIDIA's backend the first invocation of the LLM budgets the device
// memory that is left for its cache. A vision encoder that runs first has its
// activations allocated by then, so Initialize() prewarms it: it runs the
// selected encoder signatures once, with zero inputs.
//
// The pixel-map path is backend-neutral. It sits in a file that the owner of
// NVIDIA's backend maintains because the bundles that carry these front ends
// run on NVIDIA's backend today.
namespace litert::lm {

// The environment variable that switches the prewarm of the vision encoder.
// "1": every vision executor prewarms. "0": none does. Unset, or any other
// value: the rule of ShouldPrewarmNvidiaVision.
inline constexpr char kNvidiaVisionPrewarmEnvVar[] =
    "LITERT_LM_NVIDIA_VISION_PREWARM";

// The rule: the encoder runs on NPU, this process compiles an LLM for NVIDIA's
// backend (`nvidia_llm`, HasNvidiaLlmModel() of
// nvidia_vision_init_order_latch.h), and `dispatch_lib_dir` holds NVIDIA's
// dispatch library.
bool ShouldPrewarmNvidiaVision(Backend encoder_backend, bool nvidia_llm,
                               absl::string_view dispatch_lib_dir);

// Defined in vision_litert_compiled_model_executor.h, which includes this
// header: do not include it here.
class VisionLiteRtCompiledModelExecutor;

// A friend of VisionLiteRtCompiledModelExecutor: its functions work on the
// members of the executor that they are given.
class NvidiaVisionExecutorSupport {
 public:
  // What the executor keeps for this class. It is the last member of the
  // executor, so that it is destroyed before the model resources.
  struct State {
    // The resources that the executor was created with. Set by Initialize().
    ModelResources* resources = nullptr;
    // Loaded by the first token layout that holds text ids.
    std::unique_ptr<EmbeddingLookupManager> text_embedder;
    // The signatures that the prewarm ran, in invocation order.
    std::vector<std::string> prewarmed_signatures;
  };

  // Called once, when `executor` is created with `resources`. `resources` must
  // outlive the executor. Prewarms the encoder when the switch
  // kNvidiaVisionPrewarmEnvVar or the rule of ShouldPrewarmNvidiaVision says
  // so; the rule takes the dispatch library directory from the options of the
  // executor's environment, and an environment without one does not prewarm.
  static absl::Status Initialize(VisionLiteRtCompiledModelExecutor& executor,
                                 ModelResources& resources);

  // Successful initialization runs, in invocation order. Empty when prewarm
  // was disabled. These runs precede profiling of normal Encode calls.
  static absl::Span<const std::string> PrewarmedSignatures(
      const VisionLiteRtCompiledModelExecutor& executor);

  // In addition to patchified inputs, the executor accepts pixel maps with
  // float images [N,H,W,3]. Each tile runs the matching [1,H,W,3] fused
  // encoder. Optional valid_grid crops the post-merge grid,
  // patch_attention_mask masks padded input patches, and token_layout
  // interleaves projected features (-1) and text embeddings (nonnegative ids).
  // A layout with text lazily loads the embedder from ModelResources; do not
  // access those resources concurrently. CountTokens dry runs still use the
  // fixed per-image token count.
  static absl::StatusOr<ExecutorVisionData> EncodePixelImages(
      VisionLiteRtCompiledModelExecutor& executor,
      const absl::flat_hash_map<std::string, TensorBuffer>& inputs,
      const RankedTensorType& image_type, CancellationLatch* latch);

 private:
  // Allocates encoder activations before the first LLM run budgets its cache.
  static absl::Status PrewarmEncoder(
      VisionLiteRtCompiledModelExecutor& executor);

  // Fills the text rows of output and records the destination of each feature.
  static absl::Status PrepareTokenLayout(
      VisionLiteRtCompiledModelExecutor& executor,
      absl::Span<const int32_t> layout, int dim, float* output,
      std::vector<int>& feature_rows);
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_EXECUTOR_SUPPORT_H_
