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

// Verifies that the umbrella LiteRT-Omni C API header (`api.h`) and all
// standalone group headers compile cleanly as strict C99
// (`-std=c99 -pedantic-errors -Wstrict-prototypes -Werror`) and link against
// the C API library.
#ifdef __cplusplus
#error "This file must be compiled as C, not C++."
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "omni/c/api.h"

extern int litert_omni_c99_check_api_export(void);
extern int litert_omni_c99_check_error_reporter(void);
extern int litert_omni_c99_check_common(void);
extern int litert_omni_c99_check_registry(void);
extern int litert_omni_c99_check_output(void);
extern int litert_omni_c99_check_input_source(void);
extern int litert_omni_c99_check_session(void);
extern int litert_omni_c99_check_engine(void);
extern int litert_omni_c99_check_api(void);

int main(void) {
  if (litert_omni_c99_check_api_export() != 0 ||
      litert_omni_c99_check_error_reporter() != 0 ||
      litert_omni_c99_check_common() != 0 ||
      litert_omni_c99_check_registry() != 0 ||
      litert_omni_c99_check_output() != 0 ||
      litert_omni_c99_check_input_source() != 0 ||
      litert_omni_c99_check_session() != 0 ||
      litert_omni_c99_check_engine() != 0 || litert_omni_c99_check_api() != 0) {
    return 1;
  }

  int major = -1;
  int minor = -1;
  int patch = -1;
  LiteRtOmniStatusCode status =
      litert_omni_get_api_version(&major, &minor, &patch);
  if (status != kLiteRtOmniStatusOk ||
      major != LITERT_OMNI_C_API_VERSION_MAJOR ||
      minor != LITERT_OMNI_C_API_VERSION_MINOR ||
      patch != LITERT_OMNI_C_API_VERSION_PATCH) {
    return 2;
  }

  litert_omni_clear_last_error();
  if (litert_omni_get_last_error_message() != NULL) {
    return 3;
  }

  LiteRtOmniInputSource* source = NULL;
  if (litert_omni_input_source_create(&source) != kLiteRtOmniStatusOk) {
    return 4;
  }
  const uint8_t png_stub[4] = {0x89, 0x50, 0x4E, 0x47};
  if (litert_omni_input_source_push_audio_metadata(source, NULL, 0) !=
          kLiteRtOmniStatusOk ||
      litert_omni_input_source_push_image(source, png_stub, 4, NULL, 0) !=
          kLiteRtOmniStatusOk ||
      litert_omni_input_source_push_image_gen_metadata(source, NULL, 0) !=
          kLiteRtOmniStatusOk) {
    litert_omni_input_source_delete(source);
    return 5;
  }
  litert_omni_input_source_delete(source);

  LiteRtOmniEngine* engine = NULL;
  if (litert_omni_engine_create(NULL, NULL, 0, NULL, 0, NULL, 0, &engine) !=
          kLiteRtOmniStatusInvalidArgument ||
      engine != NULL) {
    return 6;
  }

  const char* confirmed = NULL;
  const char* unconfirmed = NULL;
  const float* audio = NULL;
  size_t num_samples = 0;
  const uint8_t* image = NULL;
  size_t num_bytes = 0;
  const uint8_t* meta = NULL;
  size_t meta_size = 0;
  if (litert_omni_output_get_text(NULL, &confirmed, &unconfirmed) !=
          kLiteRtOmniStatusInvalidArgument ||
      litert_omni_output_get_audio(NULL, &audio, &num_samples, &meta,
                                   &meta_size) !=
          kLiteRtOmniStatusInvalidArgument ||
      litert_omni_output_get_image(NULL, &image, &num_bytes, &meta,
                                   &meta_size) !=
          kLiteRtOmniStatusInvalidArgument) {
    return 7;
  }

  return 0;
}
