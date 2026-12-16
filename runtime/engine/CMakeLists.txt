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
# Engine Interface
# ==============================================================================
add_litertlm_library(runtime_engine_engine_interface INTERFACE)
add_library(LiteRTLM::Runtime::Engine::Interface ALIAS runtime_engine_engine_interface)

target_include_directories(runtime_engine_engine_interface
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_engine_interface
  INTERFACE
    LiteRTLM::Runtime::Engine::Settings
    LiteRTLM::Runtime::Engine::IoTypes
    LiteRTLM::Runtime::Components::TokenizerInterface
    LITERTLM_DEPS
)

# ==============================================================================
# CPU Affinity Utils
# ==============================================================================
add_litertlm_library(runtime_engine_cpu_affinity_utils STATIC
  cpu_affinity_utils.cc
)
add_library(LiteRTLM::Runtime::Engine::CpuAffinityUtils ALIAS runtime_engine_cpu_affinity_utils)

target_include_directories(runtime_engine_cpu_affinity_utils
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_cpu_affinity_utils
  PUBLIC
    LITERTLM_DEPS
)

# ==============================================================================
# Engine Defaults
# ==============================================================================
add_litertlm_library(runtime_engine_engine_defaults INTERFACE)
add_library(LiteRTLM::Runtime::Engine::Defaults ALIAS runtime_engine_engine_defaults)

target_include_directories(runtime_engine_engine_defaults
  INTERFACE
    ${LITERTLM_INCLUDE_PATHS}
)

# ==============================================================================
# Engine Settings
# ==============================================================================
add_litertlm_library(runtime_engine_engine_settings STATIC
  engine_settings.cc
)
add_library(LiteRTLM::Runtime::Engine::Settings ALIAS runtime_engine_engine_settings)

target_include_directories(runtime_engine_engine_settings
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_engine_settings
  PUBLIC
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Engine::Defaults
    LiteRTLM::Runtime::Executor
    LiteRTLM::Runtime::Util
    LiteRTLM::Schema::Core
    LITERTLM_DEPS
)

# ==============================================================================
# Engine Settings
# ==============================================================================
add_litertlm_library(runtime_engine_embedding_engine_settings STATIC
  embedding_engine_settings.cc
)
add_library(LiteRTLM::Runtime::Engine::EmbeddingEngineSettings ALIAS runtime_engine_embedding_engine_settings)

target_include_directories(runtime_engine_embedding_engine_settings
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_embedding_engine_settings
  PUBLIC
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Executor
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# IO Types
# ==============================================================================
add_litertlm_library(runtime_engine_io_types STATIC
  io_types.cc
)
add_library(LiteRTLM::Runtime::Engine::IoTypes ALIAS runtime_engine_io_types)

target_include_directories(runtime_engine_io_types
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_io_types
  PUBLIC
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Util

    LITERTLM_DEPS
)

# ==============================================================================
# Memory Usage Formatter
# ==============================================================================
add_litertlm_library(runtime_engine_memory_usage_formatter STATIC
  memory_usage_formatter.cc
)
add_library(LiteRTLM::Runtime::Engine::MemoryUsageFormatter ALIAS runtime_engine_memory_usage_formatter)

target_include_directories(runtime_engine_memory_usage_formatter
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_memory_usage_formatter
  PUBLIC
    LITERTLM_DEPS
)

# The memory monitor and formatting helpers come from LiteRT
# (litert/core/util/memory_profiling, litert_memory_profiling), linked through
# the LiteRT aggregate in LITERTLM_DEPS. The aggregate links LiteRT's archives
# by path, which drops the system libraries that library needs, so they are
# repeated here (and inherited PUBLIC by runtime_engine_litert_lm_lib). Keep in
# sync with litert/core/util/memory_profiling/CMakeLists.txt in LiteRT.
if(WIN32)
  # dxgi: IDXGIAdapter3::QueryVideoMemoryInfo; gdi32: D3DKMTQueryStatistics.
  target_link_libraries(runtime_engine_memory_usage_formatter PUBLIC dxgi gdi32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # dlopen() of libnvidia-ml.so at run time.
  target_link_libraries(runtime_engine_memory_usage_formatter PUBLIC ${CMAKE_DL_LIBS})
elseif(APPLE)
  # Metal: MTLDevice.currentAllocatedSize. Foundation: NSArray / NSString.
  target_link_libraries(runtime_engine_memory_usage_formatter
    PUBLIC "-framework Metal" "-framework Foundation")
endif()

# ==============================================================================
# Engine Lib
# ==============================================================================
add_litertlm_library(runtime_engine_litert_lm_lib STATIC
  litert_lm_lib.cc
)
add_library(LiteRTLM::Runtime::Engine::Lib ALIAS runtime_engine_litert_lm_lib)

target_include_directories(runtime_engine_litert_lm_lib
  PUBLIC
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_litert_lm_lib
  PUBLIC
    LiteRTLM::Runtime::Engine::Interface
    LiteRTLM::Runtime::Engine::Settings
    LiteRTLM::Runtime::Engine::IoTypes
    LiteRTLM::Runtime::Engine::MemoryUsageFormatter
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Conversation
    LiteRTLM::Runtime::Core
    LiteRTLM::Runtime::Executor
    LiteRTLM::Runtime::Framework
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# Shared Flags
# ==============================================================================
add_litertlm_library(runtime_engine_shared_flags STATIC
  shared_flags.cc
)
add_library(LiteRTLM::Runtime::Engine::SharedFlags ALIAS runtime_engine_shared_flags)

target_include_directories(runtime_engine_shared_flags
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_shared_flags
  PUBLIC
    LiteRTLM::Runtime::Executor::MtpGatingPolicy
    LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
    LiteRTLM::Runtime::Executor::YnnpackMode
    LITERTLM_DEPS
)

# ==============================================================================
# Embedding Engine Interface
# ==============================================================================
add_litertlm_library(runtime_engine_embedding_engine_interface INTERFACE)
add_library(LiteRTLM::Runtime::Engine::EmbeddingEngineInterface ALIAS runtime_engine_embedding_engine_interface)

target_include_directories(runtime_engine_embedding_engine_interface
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_embedding_engine_interface
  INTERFACE
    LiteRTLM::Runtime::Engine::EmbeddingEngineSettings
    LiteRTLM::Runtime::Engine::IoTypes
    LiteRTLM::Runtime::Components::TokenizerInterface
    LiteRTLM::Runtime::Executor::ModelSignatureUtils
    LITERTLM_DEPS
)

# ==============================================================================
# Decision Engine
# ==============================================================================
add_litertlm_library(runtime_engine_decision_engine INTERFACE)
add_library(LiteRTLM::Runtime::Engine::DecisionEngine ALIAS runtime_engine_decision_engine)

target_include_directories(runtime_engine_decision_engine
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_decision_engine
  INTERFACE
    LiteRTLM::Runtime::Engine::IoTypes
    LITERTLM_DEPS
)

# ==============================================================================
# LiteRT-LM Main Flags
# ==============================================================================
add_litertlm_library(runtime_engine_litert_lm_main_flags STATIC
  litert_lm_main_flags.cc
)
add_library(LiteRTLM::Runtime::Engine::LitertLmMainFlags ALIAS runtime_engine_litert_lm_main_flags)

target_include_directories(runtime_engine_litert_lm_main_flags
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_engine_litert_lm_main_flags
  PUBLIC
    LiteRTLM::Runtime::Engine::Settings
    LiteRTLM::Runtime::Engine::SharedFlags
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::MtpGatingPolicy
    LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
    LITERTLM_DEPS
)

# ==============================================================================
# Folder Facade
# ==============================================================================
add_library(runtime_engine_libs INTERFACE)
add_library(LiteRTLM::Runtime::Engine ALIAS runtime_engine_libs)

target_link_libraries(runtime_engine_libs INTERFACE
  LiteRTLM::Runtime::Engine::Interface
  LiteRTLM::Runtime::Engine::EmbeddingEngineInterface
  LiteRTLM::Runtime::Engine::DecisionEngine
  LiteRTLM::Runtime::Engine::CpuAffinityUtils
  LiteRTLM::Runtime::Engine::Defaults
  LiteRTLM::Runtime::Engine::Settings
  LiteRTLM::Runtime::Engine::EmbeddingEngineSettings
  LiteRTLM::Runtime::Engine::IoTypes
  LiteRTLM::Runtime::Engine::Lib
  LiteRTLM::Runtime::Engine::LitertLmMainFlags
  LiteRTLM::Runtime::Engine::MemoryUsageFormatter
  LiteRTLM::Runtime::Engine::SharedFlags
)