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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_RESOURCES_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_RESOURCES_H_

#include <memory>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_lm_runner.h"
#include "runtime/components/model_resources.h"

namespace litert::omni {

// Generic key-value container for shared heavy resources (such as LiteRT
// CompiledModel, LiteRtLmRunner instances, Environment, and .litertlm
// lm::ModelResources) used across Omni pipeline sessions.
class ModelResources {
 public:
  ModelResources() = default;
  explicit ModelResources(std::shared_ptr<Environment> absl_nullable env);

  ModelResources(const ModelResources&) = delete;
  ModelResources& operator=(const ModelResources&) = delete;
  ModelResources(ModelResources&&) noexcept = default;
  ModelResources& operator=(ModelResources&& other) noexcept;

  ~ModelResources() = default;

  // Registers a CompiledModel instance under a string key.
  absl::Status AddCompiledModel(absl::string_view key,
                                std::shared_ptr<CompiledModel> model);

  // Retrieves a CompiledModel instance by string key.
  absl::StatusOr<std::shared_ptr<CompiledModel>> GetCompiledModel(
      absl::string_view key) const;

  // Checks if a CompiledModel exists under the given string key.
  bool HasCompiledModel(absl::string_view key) const;

  // Registers a LiteRtLmRunner instance under a string key.
  absl::Status AddLmRunner(absl::string_view key,
                           std::shared_ptr<LiteRtLmRunner> runner);

  // Retrieves a LiteRtLmRunner instance by string key.
  absl::StatusOr<std::shared_ptr<LiteRtLmRunner>> GetLmRunner(
      absl::string_view key) const;

  // Checks if a LiteRtLmRunner exists under the given string key.
  bool HasLmRunner(absl::string_view key) const;

  // Sets the shared LiteRT-LM container ModelResources (when loaded from a
  // single .litertlm file).
  void SetLmModelResources(
      std::shared_ptr<lm::ModelResources> absl_nullable lm_resources);

  // Returns the shared LiteRT-LM container ModelResources, or nullptr if unset.
  std::shared_ptr<lm::ModelResources> GetLmModelResources() const;

  // Returns true if a LiteRT-LM container ModelResources is attached.
  bool HasLmModelResources() const;

  // Sets the shared LiteRT Environment.
  void SetEnvironment(std::shared_ptr<Environment> absl_nullable env);

  // Returns the shared LiteRT Environment.
  std::shared_ptr<Environment> environment() const;

  // Stores a shared TensorBuffer under `key` whose lifetime is bound to this
  // `ModelResources` (destroyed AFTER all `models_` and `lm_runners_`, and
  // BEFORE `env_`). Useful for keeping backing allocations alive as long as
  // long-lived `CompiledModel`s may retain non-owning offset views into them.
  absl::Status SetSharedBuffer(absl::string_view key, TensorBuffer buffer);

  // Returns a duplicated handle to the shared TensorBuffer registered under
  // `key`, or `NotFoundError` if unset.
  absl::StatusOr<TensorBuffer> GetSharedBuffer(absl::string_view key) const;

  // Checks if a shared TensorBuffer exists under `key`.
  bool HasSharedBuffer(absl::string_view key) const;

 private:
  // Declared first so `env_`, `lm_resources_`, and `shared_buffers_` outlive
  // `models_` and `lm_runners_` during destruction (`shared_buffers_` is
  // destroyed after `models_` and `lm_runners_`, and before `env_`).
  std::shared_ptr<Environment> absl_nullable env_;
  std::shared_ptr<lm::ModelResources> absl_nullable lm_resources_;
  absl::flat_hash_map<std::string, TensorBuffer> shared_buffers_;
  absl::flat_hash_map<std::string, std::shared_ptr<CompiledModel>> models_;
  absl::flat_hash_map<std::string, std::shared_ptr<LiteRtLmRunner>> lm_runners_;
};

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_MODEL_RESOURCES_H_
