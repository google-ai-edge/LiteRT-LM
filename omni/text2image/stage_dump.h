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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_STAGE_DUMP_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_STAGE_DUMP_H_

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::omni::text2image {

// Replaces every character outside `[A-Za-z0-9_.-]` with `'_'`.
std::string SanitizeStageDumpOutputName(absl::string_view name);

// Per-image stage dump writer for `--stage_dump_dir`. Writes every graph's
// output tensors as NPY v1.0 `'<f4'` C-order files under `<dir>/img<iii>/`:
//   - `<dir>/img<iii>/init_latent.npy`
//   - `<dir>/img<iii>/<nnn>_<resource>__<output_name>.npy`
// where `<nnn>` starts at `000` and increments once per graph invocation.
class StageDumpContext {
 public:
  StageDumpContext(absl::string_view root_dir, int image_index);

  // Writes the packed initial latents handed to step 0 as NPY v1.0 `'<f4'`
  // C-order with shape `(1, tokens, packed_ch)`.
  absl::Status DumpInitLatent(absl::Span<const float> packed_latents,
                              int tokens, int packed_ch);

  // Reads every output tensor buffer of a graph invocation and writes it as
  // NPY v1.0 `'<f4'` C-order with its own `RankedTensorType` shape.
  absl::Status DumpGraphOutputs(absl::string_view resource_name,
                                absl::Span<const std::string> output_names,
                                absl::Span<TensorBuffer> output_buffers);

  const std::string& image_dir() const { return image_dir_; }

 private:
  absl::Status EnsureImageDirCreated();

  std::string image_dir_;
  bool dir_created_ = false;
  int next_invocation_ = 0;
};

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_STAGE_DUMP_H_
