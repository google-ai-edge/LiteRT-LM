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

#include "omni/leased_session.h"

#include <atomic>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_session.h"
#include "runtime/framework/threadpool.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni {
namespace internal {

SessionLeaseGuard::SessionLeaseGuard(
    std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
    std::shared_ptr<ModelResources> absl_nullable model_resources,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
    std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool)
    : active_session_(std::move(active_session)),
      model_resources_(std::move(model_resources)),
      tokenizer_(std::move(tokenizer)),
      thread_pool_(std::move(thread_pool)) {}

SessionLeaseGuard::~SessionLeaseGuard() {
  // Release shared runtime owners strictly in dependency order after
  // `~MultiStagedSession()` has destroyed scheduler + stages, then clear the
  // lease flag so the next session cannot start before cleanup completes.
  tokenizer_.reset();
  model_resources_.reset();
  thread_pool_.reset();
  if (active_session_ != nullptr) {
    active_session_->store(false, std::memory_order_release);
  }
}

}  // namespace internal

LeasedMultiStagedSession::LeasedMultiStagedSession(
    PassKey, std::vector<std::unique_ptr<internal::StageBase>> stages,
    Stage<Output>* absl_nonnull output_stage,
    std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
    std::shared_ptr<ModelResources> absl_nullable model_resources,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
    std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool)
    : internal::SessionLeaseGuard(std::move(active_session),
                                  std::move(model_resources),
                                  std::move(tokenizer), thread_pool),
      MultiStagedSession(std::move(stages), output_stage, thread_pool.get()) {}

LeasedMultiStagedSession::~LeasedMultiStagedSession() { Reset(); }

absl::StatusOr<std::unique_ptr<MultiStagedSession>>
CreateLeasedMultiStagedSession(
    std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
    absl::string_view model_display_name,
    std::shared_ptr<ModelResources> absl_nullable model_resources,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
    std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool,
    absl::FunctionRef<absl::StatusOr<Stage<Output>* absl_nullable>(
        std::vector<std::unique_ptr<internal::StageBase>>&)>
        build_stages) {
  if (active_session == nullptr) {
    return absl::InvalidArgumentError("active_session must not be null.");
  }
  std::atomic<bool>* absl_nonnull const lease_flag = active_session.get();
  bool expected = false;
  if (!lease_flag->compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel,
                                           std::memory_order_relaxed)) {
    const absl::string_view display_name = model_display_name.empty()
                                               ? absl::string_view("Omni")
                                               : model_display_name;
    return absl::FailedPreconditionError(
        absl::StrCat("Another ", display_name,
                     " session is already active on this engine."));
  }
  bool lease_transferred = false;
  absl::Cleanup release_lease = [lease_flag, &lease_transferred] {
    if (!lease_transferred) {
      lease_flag->store(false, std::memory_order_release);
    }
  };

  std::vector<std::unique_ptr<internal::StageBase>> stages;
  ABSL_ASSIGN_OR_RETURN(Stage<Output> * output_stage, build_stages(stages));
  if (output_stage == nullptr) {
    return absl::InternalError("Output stage must not be null.");
  }
  if (stages.empty() || stages.back().get() != output_stage) {
    return absl::InternalError(
        "Stage builder must append output stage as the final stage.");
  }
  for (const std::unique_ptr<internal::StageBase>& stage : stages) {
    if (stage == nullptr) {
      return absl::InternalError("Pipeline stages must not contain null.");
    }
  }

  auto session = std::make_unique<LeasedMultiStagedSession>(
      LeasedMultiStagedSession::PassKey{}, std::move(stages), output_stage,
      std::move(active_session), std::move(model_resources),
      std::move(tokenizer), std::move(thread_pool));
  lease_transferred = true;
  return session;
}

LeasedOmniSessionFactory::LeasedOmniSessionFactory(
    std::shared_ptr<ModelResources> absl_nullable model_resources,
    int num_threads, absl::string_view model_display_name,
    StageGraphBuilder stage_builder,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
    absl::string_view thread_pool_name)
    : model_resources_(std::move(model_resources)),
      tokenizer_(std::move(tokenizer)),
      thread_pool_(std::make_shared<lm::ThreadPool>(
          thread_pool_name.empty() ? "omni_engine_pool"
                                   : std::string(thread_pool_name),
          num_threads > 0 ? num_threads : 4)),
      model_display_name_(model_display_name),
      stage_builder_(std::move(stage_builder)),
      active_session_(std::make_shared<std::atomic<bool>>(false)) {}

absl::StatusOr<std::unique_ptr<OmniSession>> LeasedOmniSessionFactory::Create(
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source) {
  if (model_resources_ == nullptr) {
    return absl::FailedPreconditionError("ModelResources must not be null.");
  }
  if (!stage_builder_) {
    return absl::FailedPreconditionError("StageGraphBuilder must not be null.");
  }
  if (input_source == nullptr) {
    return absl::InvalidArgumentError("input_source must not be null.");
  }
  return CreateLeasedMultiStagedSession(
      active_session_, model_display_name_, model_resources_, tokenizer_,
      thread_pool_,
      [&](std::vector<std::unique_ptr<internal::StageBase>>& stages) {
        return stage_builder_(std::move(input_source), model_resources_,
                              stages);
      });
}

}  // namespace litert::omni
