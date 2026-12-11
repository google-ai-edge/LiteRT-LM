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

add_subdirectory("packages/core/src/cpp")
add_subdirectory("packages/core/src/model_cache/cpp")

# ==============================================================================
# Folder Facade
# ==============================================================================
add_library(js_libs INTERFACE)
add_library(LiteRTLM::JS ALIAS js_libs)

target_link_libraries(js_libs INTERFACE
  LiteRTLM::JS::Core
  LiteRTLM::JS::Core::ModelCacheWasm
)