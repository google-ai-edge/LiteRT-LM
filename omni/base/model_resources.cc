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

#include "omni/base/model_resources.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_lm_runner.h"
#include "runtime/components/model_resources.h"

namespace litert::omni {

ModelResources::ModelResources(std::shared_ptr<Environment> absl_nullable env)
    : env_(std::move(env)) {}

ModelResources& ModelResources::operator=(ModelResources&& other) noexcept {
  if (this != &other) {
    // Destroy dependent runners and models before releasing shared buffers,
    // container resources, and Environment.
    lm_runners_ = std::move(other.lm_runners_);
    models_ = std::move(other.models_);
    shared_buffers_ = std::move(other.shared_buffers_);
    lm_resources_ = std::move(other.lm_resources_);
    env_ = std::move(other.env_);
  }
  return *this;
}

absl::Status ModelResources::AddCompiledModel(
    absl::string_view key, std::shared_ptr<CompiledModel> model) {
  if (model == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cannot add null CompiledModel for key: ", key));
  }
  models_.insert_or_assign(std::string(key), std::move(model));
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<CompiledModel>> ModelResources::GetCompiledModel(
    absl::string_view key) const {
  auto it = models_.find(key);
  if (it == models_.end()) {
    return absl::NotFoundError(
        absl::StrCat("CompiledModel not found for key: ", key));
  }
  return it->second;
}

bool ModelResources::HasCompiledModel(absl::string_view key) const {
  return models_.contains(key);
}

absl::Status ModelResources::AddLmRunner(
    absl::string_view key, std::shared_ptr<LiteRtLmRunner> runner) {
  if (runner == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cannot add null LiteRtLmRunner for key: ", key));
  }
  lm_runners_.insert_or_assign(std::string(key), std::move(runner));
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<LiteRtLmRunner>> ModelResources::GetLmRunner(
    absl::string_view key) const {
  auto it = lm_runners_.find(key);
  if (it == lm_runners_.end()) {
    return absl::NotFoundError(
        absl::StrCat("LiteRtLmRunner not found for key: ", key));
  }
  return it->second;
}

bool ModelResources::HasLmRunner(absl::string_view key) const {
  return lm_runners_.contains(key);
}

void ModelResources::SetLmModelResources(
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  lm_resources_ = std::move(lm_resources);
}

std::shared_ptr<lm::ModelResources> ModelResources::GetLmModelResources()
    const {
  return lm_resources_;
}

bool ModelResources::HasLmModelResources() const {
  return lm_resources_ != nullptr;
}

void ModelResources::SetEnvironment(
    std::shared_ptr<Environment> absl_nullable env) {
  env_ = std::move(env);
}

std::shared_ptr<Environment> ModelResources::environment() const {
  return env_;
}

absl::Status ModelResources::SetSharedBuffer(absl::string_view key,
                                             TensorBuffer buffer) {
  if (key.empty()) {
    return absl::InvalidArgumentError(
        "Shared TensorBuffer key must not be empty.");
  }
  shared_buffers_.insert_or_assign(std::string(key), std::move(buffer));
  return absl::OkStatus();
}

absl::StatusOr<TensorBuffer> ModelResources::GetSharedBuffer(
    absl::string_view key) const {
  auto it = shared_buffers_.find(key);
  if (it == shared_buffers_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Shared TensorBuffer not found for key: ", key));
  }
  LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, it->second.Duplicate());
  return std::move(dup);
}

bool ModelResources::HasSharedBuffer(absl::string_view key) const {
  return shared_buffers_.contains(key);
}

}  // namespace litert::omni
