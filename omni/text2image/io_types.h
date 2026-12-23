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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_IO_TYPES_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_IO_TYPES_H_

#include <memory>
#include <optional>
#include <vector>

#include "omni/base/io_types.h"
#include "omni/text2image/stage_dump.h"

namespace litert::omni::text2image {

// Output produced by diffusion denoiser stages: packed denoised latents along
// with the generation request metadata.
struct DenoisedLatents {
  ImageGenInputMetadata metadata;
  std::vector<float> packed_latents;
  std::optional<ImageGenTiming> timing;
  std::shared_ptr<StageDumpContext> stage_dump;
};

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_IO_TYPES_H_
