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

// Loads the shared library of the C API by its path, as an application or
// Python's ctypes does, creates an engine through the C API alone, generates
// greedily after a prompt and prints the text on stdout. The library logs to
// stderr. Nothing of LiteRT-LM is linked into this program: what runs is what
// the shared library holds, and what it does when it is loaded.
//
// Usage: litert_lm_shared_library_probe <library> <model> <backend>
//
// Exits with 0 if it printed a text, 2 if it was not called as above, 3 if
// the library does not load or lacks a function, 4 if the engine cannot be
// created, and 5 if a later call of the C API fails.

#include <cstddef>
#include <cstdio>
#include <cstring>

// Only the declarations are used here, for the types of the functions.
#define LITERT_LM_C_API_EXPORT
#include "c/engine.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif  // defined(_WIN32)

namespace {

constexpr char kPrompt[] = "Hello world!";

// Loads the library at `path` with symbols of its own, or returns null.
void* LoadSharedLibrary(const char* path) {
#if defined(_WIN32)
  return LoadLibraryA(path);
#else
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif  // defined(_WIN32)
}

void* FindSymbol(void* library, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(
      GetProcAddress(static_cast<HMODULE>(library), name));
#else
  return dlsym(library, name);
#endif  // defined(_WIN32)
}

// The function `name` of the C API in `library`, or null with a message.
template <typename Function>
Function* Find(void* library, const char* name) {
  void* symbol = FindSymbol(library, name);
  if (symbol == nullptr) {
    std::fprintf(stderr, "probe: the library has no function %s\n", name);
  }
  return reinterpret_cast<Function*>(symbol);
}

// Declares `name` as the function of that name in `library`, and leaves
// main() if the library lacks it.
#define PROBE_FIND(name)                                                 \
  decltype(::name)* const name = Find<decltype(::name)>(library, #name); \
  if (name == nullptr) return 3

// Leaves main() with `exit_code` unless `call` is OK.
#define PROBE_CHECK(call, exit_code)                                           \
  if (const LiteRtLmStatusCode status = (call); status != kLiteRtLmStatusOk) { \
    std::fprintf(stderr, "probe: %s failed with status %d\n", #call,           \
                 static_cast<int>(status));                                    \
    return exit_code;                                                          \
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "Usage: %s <library> <model> <backend>\n", argv[0]);
    return 2;
  }
  void* library = LoadSharedLibrary(argv[1]);
  if (library == nullptr) {
    std::fprintf(stderr, "probe: cannot load %s\n", argv[1]);
    return 3;
  }
  PROBE_FIND(litert_lm_set_min_log_level);
  PROBE_FIND(litert_lm_engine_settings_create);
  PROBE_FIND(litert_lm_engine_settings_set_max_num_tokens);
  PROBE_FIND(litert_lm_engine_settings_set_cache_dir);
  PROBE_FIND(litert_lm_engine_settings_delete);
  PROBE_FIND(litert_lm_engine_create);
  PROBE_FIND(litert_lm_engine_delete);
  PROBE_FIND(litert_lm_sampler_params_create);
  PROBE_FIND(litert_lm_sampler_params_delete);
  PROBE_FIND(litert_lm_session_config_create);
  PROBE_FIND(litert_lm_session_config_set_sampler_params);
  PROBE_FIND(litert_lm_session_config_delete);
  PROBE_FIND(litert_lm_engine_create_session);
  PROBE_FIND(litert_lm_session_delete);
  PROBE_FIND(litert_lm_input_data_create);
  PROBE_FIND(litert_lm_input_data_delete);
  PROBE_FIND(litert_lm_session_generate_content);
  PROBE_FIND(litert_lm_responses_get_num_candidates);
  PROBE_FIND(litert_lm_responses_get_response_text_at);
  PROBE_FIND(litert_lm_responses_delete);

  PROBE_CHECK(litert_lm_set_min_log_level(kLiteRtLmLogSeverityInfo), 5);

  LiteRtLmEngineSettings* settings = nullptr;
  PROBE_CHECK(litert_lm_engine_settings_create(
                  argv[2], argv[3], /*vision_backend_str=*/nullptr,
                  /*audio_backend_str=*/nullptr, &settings),
              5);
  PROBE_CHECK(litert_lm_engine_settings_set_max_num_tokens(settings, 32), 5);
  PROBE_CHECK(litert_lm_engine_settings_set_cache_dir(settings, ":nocache"), 5);
  LiteRtLmEngine* engine = nullptr;
  PROBE_CHECK(litert_lm_engine_create(settings, &engine), 4);
  litert_lm_engine_settings_delete(settings);

  LiteRtLmSamplerParams* sampler_params = nullptr;
  PROBE_CHECK(litert_lm_sampler_params_create(kLiteRtLmSamplerTypeGreedy,
                                              &sampler_params),
              5);
  LiteRtLmSessionConfig* session_config = nullptr;
  PROBE_CHECK(litert_lm_session_config_create(&session_config), 5);
  PROBE_CHECK(litert_lm_session_config_set_sampler_params(session_config,
                                                          sampler_params),
              5);
  LiteRtLmSession* session = nullptr;
  PROBE_CHECK(litert_lm_engine_create_session(engine, session_config, &session),
              5);
  litert_lm_session_config_delete(session_config);
  litert_lm_sampler_params_delete(sampler_params);

  LiteRtLmInputData* input = nullptr;
  PROBE_CHECK(litert_lm_input_data_create(kLiteRtLmInputDataTypeText, kPrompt,
                                          std::strlen(kPrompt), &input),
              5);
  const LiteRtLmInputData* inputs[] = {input};
  LiteRtLmResponses* responses = nullptr;
  PROBE_CHECK(
      litert_lm_session_generate_content(session, inputs, 1, &responses), 5);
  size_t num_candidates = 0;
  PROBE_CHECK(
      litert_lm_responses_get_num_candidates(responses, &num_candidates), 5);
  if (num_candidates != 1) {
    std::fprintf(stderr, "probe: expected one text, got %zu\n", num_candidates);
    return 5;
  }
  const char* text = nullptr;
  PROBE_CHECK(litert_lm_responses_get_response_text_at(responses, 0, &text), 5);
  std::fputs(text, stdout);
  std::fputs("\n", stdout);
  std::fflush(stdout);

  litert_lm_responses_delete(responses);
  litert_lm_input_data_delete(input);
  litert_lm_session_delete(session);
  litert_lm_engine_delete(engine);
  return 0;
}
