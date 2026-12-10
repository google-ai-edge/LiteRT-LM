// Copyright 2025 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VISION_EXECUTOR_SETTINGS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VISION_EXECUTOR_SETTINGS_H_

#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/scoped_file.h"

namespace litert::lm {

// The VisionExecutorSettings class is used to configure the VisionExecutor.
// It is used to configure the vision encoder and vision adapter models.
// Args:
//   - model_assets: The model assets to use for the vision encoder and vision
//   adapter models.
//   - encoder_backend: The backend to use for the vision encoder model.
//   - adapter_backend: The backend to use for the vision adapter model.
class VisionExecutorSettings : public ExecutorSettingsBase {
 public:
  static absl::StatusOr<VisionExecutorSettings> CreateDefault(
      const ModelAssets& model_assets, Backend encoder_backend,
      Backend adapter_backend);

  static constexpr absl::string_view kEncoderName =
      GetCacheModelName(CacheModel::kVisionEncoder);
  static constexpr absl::string_view kAdapterName =
      GetCacheModelName(CacheModel::kVisionAdapter);

  // Getter for encoder_backend.
  Backend GetEncoderBackend() const;
  // Setter for encoder_backend.
  absl::Status SetEncoderBackend(Backend backend);

  // Getter for scoped_encoder_cache_file.
  std::shared_ptr<litert::lm::ScopedFile> GetScopedEncoderCacheFile() const {
    return GetScopedCacheFile(CacheModel::kVisionEncoder,
                              CacheFileKind::kWeight);
  }

  // Setter for scoped_encoder_cache_file.
  void SetScopedEncoderCacheFile(
      std::shared_ptr<litert::lm::ScopedFile> cache_file) {
    SetScopedCacheFile(CacheModel::kVisionEncoder, CacheFileKind::kWeight,
                       std::move(cache_file));
  }

  // Getter for adapter_backend.
  Backend GetAdapterBackend() const;
  // Setter for adapter_backend.
  absl::Status SetAdapterBackend(Backend backend);

  // Getter for warmup_on_create.
  bool GetWarmupOnCreate() const { return warmup_on_create_; }
  // Setter for warmup_on_create. Runs a dummy inference at executor creation
  // so the first real image does not pay the NPU import and first-inference
  // cost.
  void SetWarmupOnCreate(bool v) { warmup_on_create_ = v; }

  // Getters for the NPU options used when compiling the vision encoder and
  // vision adapter models for the NPU backend.
  const NpuOptions& GetNpuOptions() const { return npu_options_; }
  NpuOptions& GetMutableNpuOptions() { return npu_options_; }
  // Setter for the NPU options used when compiling the vision encoder and
  // vision adapter models for the NPU backend. Ignored by non-NPU backends.
  void SetNpuOptions(NpuOptions npu_options) {
    npu_options_ = std::move(npu_options);
  }

  // Getter for scoped_adapter_cache_file.
  std::shared_ptr<litert::lm::ScopedFile> GetScopedAdapterCacheFile() const {
    return GetScopedCacheFile(CacheModel::kVisionAdapter,
                              CacheFileKind::kWeight);
  }

  // Setter for scoped_adapter_cache_file.
  void SetScopedAdapterCacheFile(
      std::shared_ptr<litert::lm::ScopedFile> cache_file) {
    SetScopedCacheFile(CacheModel::kVisionAdapter, CacheFileKind::kWeight,
                       std::move(cache_file));
  }

  // Getter for scoped_encoder_program_cache_file.
  std::shared_ptr<litert::lm::ScopedFile> GetScopedEncoderProgramCacheFile()
      const {
    return GetScopedCacheFile(CacheModel::kVisionEncoder,
                              CacheFileKind::kProgram);
  }

  // Setter for scoped_encoder_program_cache_file.
  void SetScopedEncoderProgramCacheFile(
      std::shared_ptr<litert::lm::ScopedFile> cache_file) {
    SetScopedCacheFile(CacheModel::kVisionEncoder, CacheFileKind::kProgram,
                       std::move(cache_file));
  }

  // Getter for scoped_adapter_program_cache_file.
  std::shared_ptr<litert::lm::ScopedFile> GetScopedAdapterProgramCacheFile()
      const {
    return GetScopedCacheFile(CacheModel::kVisionAdapter,
                              CacheFileKind::kProgram);
  }

  // Setter for scoped_adapter_program_cache_file.
  void SetScopedAdapterProgramCacheFile(
      std::shared_ptr<litert::lm::ScopedFile> cache_file) {
    SetScopedCacheFile(CacheModel::kVisionAdapter, CacheFileKind::kProgram,
                       std::move(cache_file));
  }

  // Getter for encoder_selected_signatures.
  const std::vector<std::string>& GetEncoderSelectedSignatures() const {
    return encoder_selected_signatures_;
  }

  // Setter for encoder_selected_signatures.
  void SetEncoderSelectedSignatures(
      std::vector<std::string> encoder_selected_signatures) {
    encoder_selected_signatures_ = std::move(encoder_selected_signatures);
  }

  // Getter for adapter_selected_signatures.
  const std::vector<std::string>& GetAdapterSelectedSignatures() const {
    return adapter_selected_signatures_;
  }

  // Setter for adapter_selected_signatures.
  void SetAdapterSelectedSignatures(
      std::vector<std::string> adapter_selected_signatures) {
    adapter_selected_signatures_ = std::move(adapter_selected_signatures);
  }

 private:
  explicit VisionExecutorSettings(const ModelAssets& model_assets)
      : ExecutorSettingsBase(model_assets) {}

  // The backend to use for the vision encoder model.
  Backend encoder_backend_;

  // The backend to use for the vision adapter model.
  Backend adapter_backend_;

  // Whether to run a dummy inference at executor creation.
  bool warmup_on_create_ = false;

  // The NPU options for both the vision encoder and vision adapter models.
  NpuOptions npu_options_;

  std::vector<std::string> encoder_selected_signatures_;
  std::vector<std::string> adapter_selected_signatures_;
};

std::ostream& operator<<(std::ostream& os,
                         const VisionExecutorSettings& settings);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VISION_EXECUTOR_SETTINGS_H_
