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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_API_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_API_H_

#include <stddef.h>
#include <stdint.h>

/* Marks a declaration as part of the public litert-omni C API: exported from
 * the shared library even though the build compiles with -fvisibility=hidden.
 * The same brace-and-belt scheme //c:litert-lm uses (api_export.h there, the
 * -Wl,-exported_symbol allowlist in c/BUILD here): WITHOUT the attribute the
 * hidden copt wins and the dylib exports nothing — the failure mode
 * omni-spike run 7 caught (dlopen fine, dlsym empty). */
#if defined(_WIN32)
#define LITERT_OMNI_API __declspec(dllexport)
#else
#define LITERT_OMNI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Status codes returned by the Omni C API. `litert_omni_last_error()` holds a
// human-readable description of the most recent failure on the calling
// thread.
typedef enum {
  kLiteRtOmniStatusOk = 0,
  kLiteRtOmniStatusInvalidArgument = 1,
  kLiteRtOmniStatusNotFound = 2,
  kLiteRtOmniStatusInternal = 3,
  kLiteRtOmniStatusUnavailable = 4,
  kLiteRtOmniStatusCancelled = 5,
} LiteRtOmniStatus;

// Strategy that joins the transcript of consecutive sliding windows.
typedef enum {
  kLiteRtOmniTextMergerTimestamp = 0,
  kLiteRtOmniTextMergerLevenshtein = 1,
} LiteRtOmniTextMergerType;

typedef enum {
  kLiteRtOmniBackendCpu = 0,
  kLiteRtOmniBackendGpu = 1,
} LiteRtOmniBackend;

// Configuration for one whole-clip ASR run. Every string is borrowed for the
// duration of the call and may be NULL where noted.
typedef struct LiteRtOmniAsrConfig {
  // Path to the model bundle (e.g. qwen3_asr_0.6b_5s_i8.litertlm). Required.
  const char* model_path;
  // Registered model name (e.g. "qwen3-asr-0.6b"). NULL or empty: inferred
  // from `model_path` through the registry, falling back to the file stem.
  const char* model_name;
  // Directory for compiled-model caches. NULL or empty: caches live next to
  // the model file (skipped when that directory is not writable).
  const char* cache_dir;
  // BCP-47 language hint (e.g. "id"). NULL or empty: the model's default.
  const char* language;
  // Worker threads for the engine. <= 0: the engine default (4).
  int32_t num_threads;
  // Sliding-window overlap as a fraction of the window (0.0 .. 1.0). <= 0:
  // the engine default (0.4).
  float overlap_ratio;
  // LiteRtOmniTextMergerType; unknown values fall back to timestamp.
  int32_t text_merger_type;
  // LiteRtOmniBackend. Unknown values fall back to CPU.
  int32_t backend;
} LiteRtOmniAsrConfig;

// Progress callback, invoked after each confirmed window with the transcript
// confirmed so far and the unstable tail of the current window. Return 0 to
// continue; non-zero cancels the run, which then returns
// kLiteRtOmniStatusCancelled (partial text has already been delivered here).
typedef int32_t (*LiteRtOmniAsrProgressFn)(const char* confirmed_text,
                                           const char* unconfirmed_text,
                                           void* user_data);

// Transcribes one whole clip of PCM audio with a registered Omni ASR model.
//
// `pcm_samples` must be mono float32 at `sample_rate_hz` (only 16000 Hz is
// accepted: it is the models' input rate — resample on the caller side).
// `num_channels` must be 1. The call blocks until the transcript is complete,
// the progress callback cancels, or an error occurs. On success stores a
// NUL-terminated UTF-8 transcript in `*out_transcript` (malloc'ed; free with
// `litert_omni_free`). On failure `*out_transcript` is set to NULL.
LITERT_OMNI_API int32_t litert_omni_asr_run(const LiteRtOmniAsrConfig* config,
                            const float* pcm_samples, int64_t num_pcm_samples,
                            int32_t sample_rate_hz, int32_t num_channels,
                            LiteRtOmniAsrProgressFn progress, void* user_data,
                            char** out_transcript);

// Frees a pointer handed out by this API (e.g. `*out_transcript`). NULL is a
// no-op.
LITERT_OMNI_API void litert_omni_free(void* ptr);

// Human-readable message for the most recent failure on the calling thread.
// The buffer is thread-local and owned by the library; never free it. Returns
// "" when no error has occurred on this thread yet.
LITERT_OMNI_API const char* litert_omni_last_error(void);

// Library version string (semver of the vendored LiteRT-LM workspace).
LITERT_OMNI_API const char* litert_omni_version_string(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_API_H_
