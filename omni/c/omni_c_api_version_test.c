/*
 * Copyright 2026 The ODML Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* Loads the shared library surface without a model: the version string must
 * answer, freeing NULL must not crash, and a NULL config must be refused with
 * a set error message. The full pipeline is exercised by the consumer smoke
 * against a real model file. */

#include <stdio.h>
#include <string.h>

#include "omni/c/omni_c_api.h"

int main(void) {
  if (litert_omni_version_string()[0] == '\0') {
    fprintf(stderr, "version string is empty\n");
    return 1;
  }
  printf("litert-omni version: %s\n", litert_omni_version_string());

  litert_omni_free(NULL);

  char* transcript = NULL;
  const int32_t status = litert_omni_asr_run(
      /*config=*/NULL, /*pcm_samples=*/NULL,
      /*num_pcm_samples=*/0, /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*progress=*/NULL, /*user_data=*/NULL, &transcript);
  if (status != kLiteRtOmniStatusInvalidArgument || transcript != NULL ||
      litert_omni_last_error()[0] == '\0') {
    fprintf(stderr,
            "NULL config should fail with an argument error and a message "
            "(status=%d, transcript=%p, error='%s')\n",
            status, (void*)transcript, litert_omni_last_error());
    return 1;
  }
  printf("null-config refusal: '%s'\n", litert_omni_last_error());
  return 0;
}
