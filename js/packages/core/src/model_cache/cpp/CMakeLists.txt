# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==============================================================================
# Model Cache Wasm
# ==============================================================================
add_litertlm_library(js_core_model_cache_wasm STATIC
  model_cache_wasm.cc
)
add_library(LiteRTLM::JS::Core::ModelCacheWasm ALIAS js_core_model_cache_wasm)

target_include_directories(js_core_model_cache_wasm
  PRIVATE
    "${LITERTLM_INCLUDE_PATHS}"
)

target_link_libraries(js_core_model_cache_wasm
  PUBLIC
    LITERTLM_DEPS
    LiteRTLM::Schema::Core::Header
    LiteRTLM::Schema::Core::SectionInfo
    LiteRTLM::Sync::Sha256
)
