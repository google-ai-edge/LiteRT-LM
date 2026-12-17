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
# Checkpoint File
# ==============================================================================
add_litertlm_library(runtime_components_checkpoint_checkpoint_file STATIC
  checkpoint_file.cc
)
add_library(LiteRTLM::Runtime::Components::Checkpoint::CheckpointFile
  ALIAS runtime_components_checkpoint_checkpoint_file)

target_include_directories(runtime_components_checkpoint_checkpoint_file
  PUBLIC
    ${LITERTLM_INCLUDE_PATHS}
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}
)

target_link_libraries(runtime_components_checkpoint_checkpoint_file
  PUBLIC
    LiteRTLM::Runtime::Executor::StateRecord
    LiteRTLM::Runtime::Util::ScopedFile
    LiteRTLM::Schema::Core::Header
    LiteRTLM::Schema::Core::HeaderSchema
    LiteRTLM::Schema::Core::Read
    LiteRTLM::Schema::Core::Writer
    LiteRTLM::Support::Util::MemoryMappedFile
    LITERTLM_DEPS
)

# ==============================================================================
# Model Identity
# ==============================================================================
add_litertlm_library(runtime_components_checkpoint_model_identity STATIC
  model_identity.cc
)
add_library(LiteRTLM::Runtime::Components::Checkpoint::ModelIdentity
  ALIAS runtime_components_checkpoint_model_identity)

target_include_directories(runtime_components_checkpoint_model_identity
  PUBLIC
    ${LITERTLM_INCLUDE_PATHS}
    ${LITERTLM_GENERATED_SRC_DIR}
    ${CMAKE_BINARY_DIR}
)

target_link_libraries(runtime_components_checkpoint_model_identity
  PUBLIC
    LiteRTLM::Runtime::Util::ScopedFile
    LiteRTLM::Support::Util::MemoryMappedFile
    LITERTLM_DEPS
)

# ==============================================================================
# Folder Facade
# ==============================================================================
add_library(runtime_components_checkpoint_libs INTERFACE)
add_library(LiteRTLM::Runtime::Components::Checkpoint
  ALIAS runtime_components_checkpoint_libs)

target_link_libraries(runtime_components_checkpoint_libs INTERFACE
  LiteRTLM::Runtime::Components::Checkpoint::CheckpointFile
  LiteRTLM::Runtime::Components::Checkpoint::ModelIdentity
)
