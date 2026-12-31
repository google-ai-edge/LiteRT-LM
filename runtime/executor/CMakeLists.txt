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

add_subdirectory(litert)
add_subdirectory(npu)
add_subdirectory(audio)
add_subdirectory(vision)
add_subdirectory(embedding)


# ==============================================================================
# Default Static GPU Accelerator
# ==============================================================================
add_litertlm_library(runtime_executor_default_static_gpu_accelerator INTERFACE)
add_library(LiteRTLM::Runtime::Executor::DefaultStaticGpuAcceleratorInterface
  ALIAS runtime_executor_default_static_gpu_accelerator)

# ==============================================================================
# LLM Processed Context Interface
# ==============================================================================
add_litertlm_library(runtime_executor_llm_processed_context INTERFACE)
add_library(LiteRTLM::Runtime::Executor::LlmProcessedContextInterface 
  ALIAS runtime_executor_llm_processed_context)

target_include_directories(runtime_executor_llm_processed_context 
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)


# ==============================================================================
# Audio LiteRT Compiled Model Executor
# ==============================================================================
add_litertlm_library(runtime_executor_audio_litert_compiled_model_executor STATIC
  audio_litert_compiled_model_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::AudioLitertCompiledModelExecutor
  ALIAS runtime_executor_audio_litert_compiled_model_executor)

target_include_directories(runtime_executor_audio_litert_compiled_model_executor
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_audio_litert_compiled_model_executor
  PUBLIC
    LiteRTLM::Runtime::Executor::AudioExecutorInterface
    LiteRTLM::Runtime::Executor::AudioExecutorSettings
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Util::LoraUtil
    runtime_util_litert_status_util
    LiteRTLM::Runtime::Executor::CommonUtils

    LITERTLM_DEPS
)

# ==============================================================================
# Executor Settings Base
# ==============================================================================
add_litertlm_library(runtime_executor_executor_settings_base STATIC
  executor_settings_base.cc
)
add_library(LiteRTLM::Runtime::Executor::ExecutorSettingsBase
ALIAS runtime_executor_executor_settings_base)

target_include_directories(runtime_executor_executor_settings_base
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_executor_settings_base
  PUBLIC
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# Executor Backend Registry
# ==============================================================================
add_litertlm_library(runtime_executor_executor_backend_registry STATIC
  executor_backend_registry.cc
)
add_library(LiteRTLM::Runtime::Executor::ExecutorBackendRegistry
ALIAS runtime_executor_executor_backend_registry)

target_include_directories(runtime_executor_executor_backend_registry
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_executor_backend_registry
  PUBLIC
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorInterface
    LiteRTLM::Support::Tokenizer
    LITERTLM_DEPS
)

# ==============================================================================
# Executor Stats
# ==============================================================================
add_litertlm_library(runtime_executor_executor_stats STATIC
  executor_stats.cc
)
add_library(LiteRTLM::Runtime::Executor::ExecutorStats
ALIAS runtime_executor_executor_stats)

target_include_directories(runtime_executor_executor_stats
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_executor_stats
  PUBLIC
    LiteRTLM::Runtime::Util
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LITERTLM_DEPS
)

# ==============================================================================
# Fake LLM Executor
# ==============================================================================
add_litertlm_library(runtime_executor_fake_llm_executor STATIC
  fake_llm_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::FakeLlmExecutor ALIAS runtime_executor_fake_llm_executor)

target_include_directories(runtime_executor_fake_llm_executor
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_fake_llm_executor
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorInterface
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Util::ConvertTensorBuffer

    LITERTLM_DEPS
)

# ==============================================================================
# LiteRT Compiled Model Executor Utils
# ==============================================================================
add_litertlm_library(runtime_executor_litert_compiled_model_executor_utils STATIC
  litert_compiled_model_executor_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils ALIAS runtime_executor_litert_compiled_model_executor_utils)

target_include_directories(runtime_executor_litert_compiled_model_executor_utils
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_litert_compiled_model_executor_utils
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Components::ModelResourcesLitertLm
    LiteRTLM::Runtime::Components::ModelResourcesTask
    LiteRTLM::Runtime::Components::ConstrainedDecoding::Decoder
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Components::EmbeddingLookup::Text
    LiteRTLM::Generated::Protobuf
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Runtime::Util::FileFormatUtil
    LiteRTLM::Runtime::Util::LitertLmLoader
    LiteRTLM::Runtime::Util::ModelAssetBundleResources
    LiteRTLM::Runtime::Util::ScopedFile
    LiteRTLM::Runtime::Util::TensorBufferUtil
    LITERTLM_DEPS
)

# ==============================================================================
# LLM Executor Interface
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor INTERFACE)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorInterface
  ALIAS runtime_executor_llm_executor)

target_include_directories(runtime_executor_llm_executor
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_executor
  INTERFACE
    LiteRTLM::Runtime::Executor::LlmExecutorBaseInterface
    LiteRTLM::Runtime::Util::LoggingTensorBuffer
)

# ==============================================================================
# LLM Executor Base Interface
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor_base INTERFACE)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorBaseInterface
  ALIAS runtime_executor_llm_executor_base)

target_include_directories(runtime_executor_llm_executor_base
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_executor_base
  INTERFACE
    LiteRTLM::Runtime::Executor::ExecutorStats
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Support::Util::IoTypes
    LITERTLM_DEPS
)

# ==============================================================================
# LLM Executor IO Types
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor_io_types STATIC
  llm_executor_io_types.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
  ALIAS runtime_executor_llm_executor_io_types)

target_include_directories(runtime_executor_llm_executor_io_types
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_executor_io_types
  PUBLIC
    LiteRTLM::Runtime::Components::ConstrainedDecoding::Decoder
    LiteRTLM::Runtime::Components::RandomState
    LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
    LiteRTLM::Runtime::Util::LoggingTensorBuffer
    LITERTLM_DEPS
)

# ==============================================================================
# LLM Executor Processed Tokens
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor_processed_tokens STATIC
  llm_executor_processed_tokens.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorProcessedTokens
  ALIAS runtime_executor_llm_executor_processed_tokens)

target_include_directories(runtime_executor_llm_executor_processed_tokens
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_executor_processed_tokens
  PUBLIC
    LITERTLM_DEPS
)

# ==============================================================================
# LLM Executor Settings
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor_settings STATIC
  llm_executor_settings.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorSettings
  ALIAS runtime_executor_llm_executor_settings)

target_include_directories(runtime_executor_llm_executor_settings
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_executor_settings
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::MtpGatingPolicy
    LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
    LiteRTLM::Runtime::Executor::YnnpackMode
    LiteRTLM::Runtime::Util::Logging
    LITERTLM_DEPS
)
# ==============================================================================
# LLM Executor Settings Utils
# ==============================================================================
add_litertlm_library(runtime_executor_llm_executor_settings_utils STATIC
  llm_executor_settings_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmExecutorSettingsUtils
  ALIAS runtime_executor_llm_executor_settings_utils)

target_include_directories(runtime_executor_llm_executor_settings_utils
  PUBLIC
    "${LITERTLM_GENERATED_SRC_DIR}"
    "${LITERT_INCLUDE_DIR}"
    "${LITERTLM_INCLUDE_PATHS}"
    "${LITERTLM_LITERT_SRC_DIR}/experimental/custom_ops/gated_delta_net"
)

target_link_libraries(runtime_executor_llm_executor_settings_utils
  PUBLIC
    LiteRTLM::Runtime::Executor
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)
# ==============================================================================
# Common Utils
# ==============================================================================
add_litertlm_library(runtime_executor_common_utils STATIC
  common_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::CommonUtils
  ALIAS runtime_executor_common_utils)

target_include_directories(runtime_executor_common_utils
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_common_utils
  PUBLIC
    LITERTLM_DEPS
)



# ==============================================================================
# LLM LiteRT Compiled Model Cache Utils
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_compiled_model_cache_utils STATIC
  llm_litert_compiled_model_cache_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmLitertCompiledModelCacheUtils ALIAS runtime_executor_llm_litert_compiled_model_cache_utils)

target_include_directories(runtime_executor_llm_litert_compiled_model_cache_utils
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_compiled_model_cache_utils
  PUBLIC
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LITERTLM_DEPS
)

# ==============================================================================
# LLM LiteRT Compiled Model Executor Factory
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_compiled_model_executor_factory STATIC
  llm_litert_compiled_model_executor_factory.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmLitertCompiledModelExecutorFactory 
ALIAS runtime_executor_llm_litert_compiled_model_executor_factory)

target_include_directories(runtime_executor_llm_litert_compiled_model_executor_factory
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_compiled_model_executor_factory
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LlmLitertCompiledModelExecutor
    LiteRTLM::Runtime::Executor::LlmNpuCompiledModel
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorInterface
    LiteRTLM::Runtime::Executor::LlmExecutorProcessedTokens
    LiteRTLM::Runtime::Executor::LlmLitertCompiledModelCacheUtils
    LiteRTLM::Runtime::Executor::MagicNumberConfigsHelper
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Components::ModelResourcesLitertLm
    LiteRTLM::Runtime::Components::ModelResourcesTask
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerFactory
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Runtime::Util::FileUtil
    LiteRTLM::Runtime::Util::LoraUtil
    LiteRTLM::Runtime::Util::ScopedFile
    LITERTLM_DEPS
)

# ==============================================================================
# LLM LiteRT Compiled Model Executor
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_compiled_model_executor STATIC
  llm_litert_compiled_model_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmLitertCompiledModelExecutor
  ALIAS runtime_executor_llm_litert_compiled_model_executor)

target_include_directories(runtime_executor_llm_litert_compiled_model_executor
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_compiled_model_executor
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::ExecutorStats
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LlmExecutorSettingsUtils
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorInterface
    LiteRTLM::Runtime::Executor::LlmExecutorProcessedTokens
    LiteRTLM::Runtime::Executor::LlmLitertCompiledModelCacheUtils
    LiteRTLM::Runtime::Executor::LlmLitertMtpDrafter
    LiteRTLM::Runtime::Executor::LlmLitertVerifier
    LiteRTLM::Runtime::Executor::MtpGatingPolicy
    LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
    LiteRTLM::Runtime::Executor::NvidiaTokenTableSupport
    LiteRTLM::Runtime::Executor::NvidiaVisionInitOrderLatch
    LiteRTLM::Runtime::Executor::NvidiaWeightStreamingSupport
    LiteRTLM::Runtime::Executor::SpeculativeDecodingController
    LiteRTLM::Runtime::Executor::MagicNumberConfigsHelper
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Components::ModelResourcesLitertLm
    LiteRTLM::Runtime::Components::ModelResourcesTask
    LiteRTLM::Runtime::Components::RandomState
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LiteRTLM::Runtime::Components::SamplingUniforms
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Runtime::Util::FileUtil
    LiteRTLM::Runtime::Util::LoraUtil
    LiteRTLM::Runtime::Util::ScopedFile
    LITERTLM_DEPS
)

# ==============================================================================
# LLM LiteRT NPU Compiled Model Executor
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_npu_compiled_model_executor STATIC
  llm_litert_npu_compiled_model_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmNpuCompiledModel ALIAS runtime_executor_llm_litert_npu_compiled_model_executor)

target_include_directories(runtime_executor_llm_litert_npu_compiled_model_executor
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_npu_compiled_model_executor
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::Npu::CompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::Npu::Embedder
    LiteRTLM::Runtime::Executor::Npu::KVCache
    LiteRTLM::Runtime::Executor::Npu::Mask
    LiteRTLM::Runtime::Executor::Npu::RingBufferState
    LiteRTLM::Runtime::Executor::Npu::Rope
    LiteRTLM::Runtime::Executor::LlmExecutorInterface
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Components::ModelResourcesTask
    LiteRTLM::Runtime::Components::RandomState
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerFactory
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LiteRTLM::Runtime::Components::SamplingUniforms
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Executor::LlmExecutorProcessedTokens
    runtime_util_convert_tensor_buffer
    runtime_util_litert_status_util

    LITERTLM_DEPS
)

# ==============================================================================
# Magic Number Configs Helper
# ==============================================================================
add_litertlm_library(runtime_executor_magic_number_configs_helper STATIC
  magic_number_configs_helper.cc
)
add_library(LiteRTLM::Runtime::Executor::MagicNumberConfigsHelper ALIAS runtime_executor_magic_number_configs_helper)

target_include_directories(runtime_executor_magic_number_configs_helper
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_magic_number_configs_helper
  PUBLIC
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    runtime_util_litert_status_util

    LITERTLM_DEPS
)


# ==============================================================================
# State Record
# ==============================================================================
add_litertlm_library(runtime_executor_state_record STATIC
  state_record.cc
)
add_library(LiteRTLM::Runtime::Executor::StateRecord
  ALIAS runtime_executor_state_record)

target_include_directories(runtime_executor_state_record
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_state_record
  PUBLIC
    LITERTLM_DEPS
)

# ==============================================================================
# Cancellation Latch
# ==============================================================================
add_litertlm_library(runtime_executor_cancellation_latch STATIC
  cancellation_latch.cc
)
add_library(LiteRTLM::Runtime::Executor::CancellationLatch
  ALIAS runtime_executor_cancellation_latch)

target_include_directories(runtime_executor_cancellation_latch
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_cancellation_latch
  PUBLIC
    LITERTLM_DEPS
)

# ==============================================================================
# Vision LiteRT Compiled Model Executor
# ==============================================================================
add_litertlm_library(runtime_executor_vision_litert_compiled_model_executor STATIC
  nvidia_vision_executor_support.cc
  vision_litert_compiled_model_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::VisionLitertCompiledModelExecutor
ALIAS runtime_executor_vision_litert_compiled_model_executor)

target_include_directories(runtime_executor_vision_litert_compiled_model_executor
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_vision_litert_compiled_model_executor
  PUBLIC
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Executor::NvidiaVisionInitOrderLatch
    LiteRTLM::Runtime::Executor::VisionExecutorUtils
    LiteRTLM::Runtime::Executor::CancellationLatch
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
    LiteRTLM::Runtime::Executor::VisionExecutorSettings
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Executor::VisionExecutorInterface
    LiteRTLM::Runtime::Util::FileUtil
    LiteRTLM::Runtime::Util::NvidiaCacheEnv
    LITERTLM_DEPS
)



# ==============================================================================
# Speculative Decoding Mode
# ==============================================================================
add_litertlm_library(runtime_executor_speculative_decoding_mode INTERFACE)
add_library(LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
  ALIAS runtime_executor_speculative_decoding_mode)

target_include_directories(runtime_executor_speculative_decoding_mode
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_speculative_decoding_mode
  INTERFACE
    LITERTLM_DEPS
)

# ==============================================================================
# YNNPACK Mode
# ==============================================================================
add_litertlm_library(runtime_executor_ynnpack_mode INTERFACE)
add_library(LiteRTLM::Runtime::Executor::YnnpackMode
  ALIAS runtime_executor_ynnpack_mode)

target_include_directories(runtime_executor_ynnpack_mode
  INTERFACE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_ynnpack_mode
  INTERFACE
    LITERTLM_DEPS
)

# ==============================================================================
# MTP Gating Policy
# ==============================================================================
add_litertlm_library(runtime_executor_mtp_gating_policy STATIC
  mtp_gating_policy.cc
)
add_library(LiteRTLM::Runtime::Executor::MtpGatingPolicy
  ALIAS runtime_executor_mtp_gating_policy)

target_include_directories(runtime_executor_mtp_gating_policy
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_mtp_gating_policy
  PUBLIC
    LITERTLM_DEPS
)

# ==============================================================================
# Speculative Decoding Controller
# ==============================================================================
add_litertlm_library(runtime_executor_speculative_decoding_controller STATIC
  speculative_decoding_controller.cc
)
add_library(LiteRTLM::Runtime::Executor::SpeculativeDecodingController
  ALIAS runtime_executor_speculative_decoding_controller)

target_include_directories(runtime_executor_speculative_decoding_controller
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_speculative_decoding_controller
  PUBLIC
    LiteRTLM::Runtime::Executor::MtpGatingPolicy
    LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LITERTLM_DEPS
)

# ==============================================================================
# NVIDIA MTP Drafter Support
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_mtp_drafter_support STATIC
  nvidia_mtp_drafter_support.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
  ALIAS runtime_executor_nvidia_mtp_drafter_support)

target_include_directories(runtime_executor_nvidia_mtp_drafter_support
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_mtp_drafter_support
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::NvidiaVisionInitOrderLatch
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerFactory
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LiteRTLM::Runtime::Components::SamplingCpuUtil
    LiteRTLM::Runtime::Components::SamplingUniforms
    LiteRTLM::Runtime::Util::FileUtil
    LiteRTLM::Runtime::Util::NvidiaCacheEnv
    LiteRTLM::Generated::Protobuf
    LITERTLM_DEPS
)

# ==============================================================================
# NVIDIA Token Table Support
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_token_table_support STATIC
  nvidia_token_table_support.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaTokenTableSupport
  ALIAS runtime_executor_nvidia_token_table_support)

target_include_directories(runtime_executor_nvidia_token_table_support
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_token_table_support
  PUBLIC
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Generated::Protobuf
    LITERTLM_DEPS
)

# ==============================================================================
# NVIDIA Weight Streaming Support
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_weight_streaming_support STATIC
  nvidia_weight_streaming_support.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaWeightStreamingSupport
  ALIAS runtime_executor_nvidia_weight_streaming_support)

target_include_directories(runtime_executor_nvidia_weight_streaming_support
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_weight_streaming_support
  PUBLIC
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Util::Logging
    LiteRTLM::Generated::Protobuf
    LITERTLM_DEPS
)

# ==============================================================================
# Pixtral Image Preprocess
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_pixtral_image_preprocess STATIC
  nvidia_pixtral_image_preprocess.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaPixtralImagePreprocess
  ALIAS runtime_executor_nvidia_pixtral_image_preprocess)

target_include_directories(runtime_executor_nvidia_pixtral_image_preprocess
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_pixtral_image_preprocess
  PUBLIC
    LiteRTLM::Runtime::Components::Preprocessor::PilResize
    LiteRTLM::Runtime::Components::Preprocessor::ImageInterface
    LITERTLM_DEPS
)

# ==============================================================================
# RADIO Image Preprocess
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_radio_image_preprocess STATIC
  nvidia_radio_image_preprocess.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaRadioImagePreprocess
  ALIAS runtime_executor_nvidia_radio_image_preprocess)

target_include_directories(runtime_executor_nvidia_radio_image_preprocess
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_radio_image_preprocess
  PUBLIC
    LiteRTLM::Runtime::Components::Preprocessor::PilResize
    LiteRTLM::Runtime::Components::Preprocessor::ImageInterface
    LITERTLM_DEPS
)

# ==============================================================================
# Vision Frontend Image Preprocessor
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_vision_frontend_image_preprocessor STATIC
  nvidia_vision_frontend_image_preprocessor.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaVisionFrontendImagePreprocessor
  ALIAS runtime_executor_nvidia_vision_frontend_image_preprocessor)

target_include_directories(runtime_executor_nvidia_vision_frontend_image_preprocessor
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_vision_frontend_image_preprocessor
  PUBLIC
    LiteRTLM::Runtime::Components::Preprocessor::ImageInterface
    LiteRTLM::Runtime::Executor::NvidiaPixtralImagePreprocess
    LiteRTLM::Runtime::Executor::NvidiaRadioImagePreprocess
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Support::Util::IoTypes
    LITERTLM_DEPS
)

# ==============================================================================
# Vision Frontend Metadata
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_vision_frontend_metadata STATIC
  nvidia_vision_frontend_metadata.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaVisionFrontendMetadata
  ALIAS runtime_executor_nvidia_vision_frontend_metadata)

target_include_directories(runtime_executor_nvidia_vision_frontend_metadata
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_vision_frontend_metadata
  PUBLIC
    LiteRTLM::Runtime::Components::Preprocessor::ImageInterface
    LiteRTLM::Runtime::Executor::NvidiaPixtralImagePreprocess
    LiteRTLM::Runtime::Executor::NvidiaRadioImagePreprocess
    LiteRTLM::Runtime::Executor::NvidiaVisionFrontendImagePreprocessor
    LiteRTLM::Generated::Protobuf
    LITERTLM_DEPS
)

# ==============================================================================
# NVIDIA Vision Init Order Latch
# ==============================================================================
add_litertlm_library(runtime_executor_nvidia_vision_init_order_latch STATIC
  nvidia_vision_init_order_latch.cc
)
add_library(LiteRTLM::Runtime::Executor::NvidiaVisionInitOrderLatch
  ALIAS runtime_executor_nvidia_vision_init_order_latch)

target_include_directories(runtime_executor_nvidia_vision_init_order_latch
  PUBLIC
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_nvidia_vision_init_order_latch
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Util::NvidiaCacheEnv
    LITERTLM_DEPS
)

# ==============================================================================
# LLM LiteRT Verifier
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_verifier STATIC
  llm_litert_verifier.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmLitertVerifier ALIAS runtime_executor_llm_litert_verifier)

target_include_directories(runtime_executor_llm_litert_verifier
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_verifier
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LlmExecutorSettingsUtils
    LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
    LiteRTLM::Runtime::Components::RandomState
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LiteRTLM::Runtime::Components::SamplingUniforms
    LiteRTLM::Runtime::Components::ConstrainedDecoding::ConstraintInterface
    LiteRTLM::Runtime::Components::ConstrainedDecoding::Decoder
    LiteRTLM::Runtime::Components::ConstrainedDecoding::LiteRtLogitMaskRunner
    LiteRTLM::Runtime::Components::ConstrainedDecoding::LogitMask
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Executor::Litert::State
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LiteRTLM::Runtime::Util::LoraUtil
    LITERTLM_DEPS
)

# ==============================================================================
# MTP Drafter Signature Runner
# ==============================================================================
add_litertlm_library(runtime_executor_mtp_drafter_signature_runner STATIC
  mtp_drafter_signature_runner.cc
)
add_library(LiteRTLM::Runtime::Executor::MtpDrafterSignatureRunner
  ALIAS runtime_executor_mtp_drafter_signature_runner)

target_include_directories(runtime_executor_mtp_drafter_signature_runner
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_mtp_drafter_signature_runner
  PUBLIC
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::Litert::State
    LITERTLM_DEPS
)

# ==============================================================================
# Sequential MTP Draft Proposer
# ==============================================================================
add_litertlm_library(runtime_executor_sequential_mtp_draft_proposer STATIC
  sequential_mtp_draft_proposer.cc
)
add_library(LiteRTLM::Runtime::Executor::SequentialMtpDraftProposer
  ALIAS runtime_executor_sequential_mtp_draft_proposer)

target_include_directories(runtime_executor_sequential_mtp_draft_proposer
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_sequential_mtp_draft_proposer
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LlmExecutorSettingsUtils
    LiteRTLM::Runtime::Executor::LlmLitertVerifier
    LiteRTLM::Runtime::Executor::MtpDrafterSignatureRunner
    LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
    LiteRTLM::Runtime::Executor::Litert::State
    LiteRTLM::Runtime::Components::SamplerInterface
    LiteRTLM::Runtime::Components::SamplerParamsUtil
    LiteRTLM::Runtime::Components::ConstrainedDecoding::LiteRtLogitMaskRunner
    LiteRTLM::Runtime::Components::ConstrainedDecoding::LogitMask
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LiteRTLM::Runtime::Util::ConvertTensorBuffer
    LITERTLM_DEPS
)

# ==============================================================================
# LLM LiteRT MTP Drafter
# ==============================================================================
add_litertlm_library(runtime_executor_llm_litert_mtp_drafter STATIC
  llm_litert_mtp_drafter.cc
)
add_library(LiteRTLM::Runtime::Executor::LlmLitertMtpDrafter ALIAS runtime_executor_llm_litert_mtp_drafter)

target_include_directories(runtime_executor_llm_litert_mtp_drafter
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_llm_litert_mtp_drafter
  PUBLIC
    LiteRTLM::Runtime::Executor::ExecutorSettingsBase
    LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor::LlmExecutorSettings
    LiteRTLM::Runtime::Executor::LlmLitertVerifier
    LiteRTLM::Runtime::Executor::NvidiaMtpDrafterSupport
    LiteRTLM::Runtime::Executor::SequentialMtpDraftProposer
    LiteRTLM::Runtime::Components::ModelResourcesInterface
    LiteRTLM::Runtime::Components::RandomState
    LiteRTLM::Runtime::Components::SamplingUniforms
    LiteRTLM::Runtime::Components::ConstrainedDecoding::ConstraintInterface
    LiteRTLM::Runtime::Components::ConstrainedDecoding::Decoder
    LiteRTLM::Runtime::Components::EmbeddingLookup::Manager
    LITERTLM_DEPS
)

# ==============================================================================
# Embedding LiteRT Compiled Model Executor Utils
# ==============================================================================
add_litertlm_library(runtime_executor_embedding_litert_compiled_model_executor_utils STATIC
  embedding_litert_compiled_model_executor_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::EmbeddingLitertCompiledModelExecutorUtils ALIAS
  runtime_executor_embedding_litert_compiled_model_executor_utils)

target_include_directories(runtime_executor_embedding_litert_compiled_model_executor_utils
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_embedding_litert_compiled_model_executor_utils
  PUBLIC
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# Embedding LiteRT Compiled Model Executor
# ==============================================================================
add_litertlm_library(runtime_executor_embedding_litert_compiled_model_executor STATIC
  embedding_litert_compiled_model_executor.cc
)
add_library(LiteRTLM::Runtime::Executor::EmbeddingLitertCompiledModelExecutor ALIAS
  runtime_executor_embedding_litert_compiled_model_executor)

target_include_directories(runtime_executor_embedding_litert_compiled_model_executor
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_embedding_litert_compiled_model_executor
  PUBLIC
    LiteRTLM::Runtime::Executor::CancellationLatch
    LiteRTLM::Runtime::Executor::EmbeddingLitertCompiledModelExecutorUtils
    LiteRTLM::Runtime::Executor
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# Model Signature Utils
# ==============================================================================
add_litertlm_library(runtime_executor_model_signature_utils STATIC
  model_signature_utils.cc
)
add_library(LiteRTLM::Runtime::Executor::ModelSignatureUtils ALIAS
  runtime_executor_model_signature_utils)

target_include_directories(runtime_executor_model_signature_utils
  PRIVATE
    ${LITERTLM_GENERATED_SRC_DIR}
    ${LITERT_INCLUDE_DIR}
    ${LITERTLM_INCLUDE_PATHS}
)

target_link_libraries(runtime_executor_model_signature_utils
  PUBLIC
    LiteRTLM::Runtime::Components
    LiteRTLM::Runtime::Util
    LITERTLM_DEPS
)

# ==============================================================================
# Folder Facade
# ==============================================================================
add_library(runtime_executor_libs INTERFACE)
add_library(LiteRTLM::Runtime::Executor ALIAS runtime_executor_libs)

target_link_libraries(runtime_executor_libs INTERFACE
  LiteRTLM::Runtime::Executor::Audio
  LiteRTLM::Runtime::Executor::Vision
  LiteRTLM::Runtime::Executor::LlmExecutorInterface
  LiteRTLM::Runtime::Executor::AudioLitertCompiledModelExecutor
  LiteRTLM::Runtime::Executor::CommonUtils
  LiteRTLM::Runtime::Executor::ExecutorBackendRegistry
  LiteRTLM::Runtime::Executor::ExecutorSettingsBase
  LiteRTLM::Runtime::Executor::ExecutorStats
  LiteRTLM::Runtime::Executor::FakeLlmExecutor
  LiteRTLM::Runtime::Executor::LitertCompiledModelExecutorUtils
  LiteRTLM::Runtime::Executor::LlmExecutorIoTypes
  LiteRTLM::Runtime::Executor::LlmExecutorProcessedTokens
  LiteRTLM::Runtime::Executor::LlmExecutorSettings
  LiteRTLM::Runtime::Executor::LlmExecutorSettingsUtils
  LiteRTLM::Runtime::Executor::LlmLitertCompiledModelExecutorFactory
  LiteRTLM::Runtime::Executor::LlmLitertCompiledModelCacheUtils
  LiteRTLM::Runtime::Executor::LlmLitertCompiledModelExecutor
  LiteRTLM::Runtime::Executor::LlmLitertMtpDrafter
  LiteRTLM::Runtime::Executor::LlmLitertVerifier
  LiteRTLM::Runtime::Executor::MtpDrafterSignatureRunner
  LiteRTLM::Runtime::Executor::MtpGatingPolicy
  LiteRTLM::Runtime::Executor::SequentialMtpDraftProposer
  LiteRTLM::Runtime::Executor::SpeculativeDecodingController
  LiteRTLM::Runtime::Executor::SpeculativeDecodingMode
  LiteRTLM::Runtime::Executor::YnnpackMode
  LiteRTLM::Runtime::Executor::StateRecord
  LiteRTLM::Runtime::Executor::Npu
  LiteRTLM::Runtime::Executor::LlmNpuCompiledModel
  LiteRTLM::Runtime::Executor::LlmProcessedContextInterface
  LiteRTLM::Runtime::Executor::MagicNumberConfigsHelper
  LiteRTLM::Runtime::Executor::VisionLitertCompiledModelExecutor
  LiteRTLM::Runtime::Executor::DefaultStaticGpuAcceleratorInterface
  LiteRTLM::Runtime::Executor::Litert
  LiteRTLM::Runtime::Executor::Embedding
  LiteRTLM::Runtime::Executor::EmbeddingLitertCompiledModelExecutor
  LiteRTLM::Runtime::Executor::EmbeddingLitertCompiledModelExecutorUtils
  LiteRTLM::Runtime::Executor::ModelSignatureUtils
)