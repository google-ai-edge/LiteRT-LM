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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_LEASED_SESSION_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_LEASED_SESSION_H_

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_session.h"
#include "runtime/framework/threadpool.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni {

class LeasedMultiStagedSession;

namespace internal {

// RAII guard holding shared ownership of engine-level resources
// (`ModelResources`, `Tokenizer`, `ThreadPool`) and releasing an exclusive
// `active_session` lease on destruction. Intended exclusively as the first base
// class of `LeasedMultiStagedSession` so all stages and scheduler state are
// destroyed before shared resources and the lease flag are released.
class SessionLeaseGuard {
 public:
  SessionLeaseGuard(const SessionLeaseGuard&) = delete;
  SessionLeaseGuard& operator=(const SessionLeaseGuard&) = delete;
  SessionLeaseGuard(SessionLeaseGuard&&) = delete;
  SessionLeaseGuard& operator=(SessionLeaseGuard&&) = delete;

 private:
  friend class ::litert::omni::LeasedMultiStagedSession;

  explicit SessionLeaseGuard(
      std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
      std::shared_ptr<ModelResources> absl_nullable model_resources = nullptr,
      std::shared_ptr<support::Tokenizer> absl_nullable tokenizer = nullptr,
      std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool = nullptr);

  ~SessionLeaseGuard();

  std::shared_ptr<std::atomic<bool>> active_session_;
  std::shared_ptr<ModelResources> model_resources_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<lm::ThreadPool> thread_pool_;
};

}  // namespace internal

// `MultiStagedSession` subclass that tears down `AsyncStageScheduler` and all
// pipeline `stages_` in `~LeasedMultiStagedSession()`/`~MultiStagedSession()`
// strictly before `~SessionLeaseGuard()` drops shared ownership of
// `ModelResources`/`Tokenizer`/`ThreadPool` and releases `active_session`.
//
// Construct exclusively via `CreateLeasedMultiStagedSession()` so atomic lease
// acquisition and pipeline stage validation cannot be bypassed.
class LeasedMultiStagedSession final : private internal::SessionLeaseGuard,
                                       public MultiStagedSession {
 private:
  struct PassKey {
    explicit PassKey() = default;
  };

 public:
  LeasedMultiStagedSession(
      PassKey, std::vector<std::unique_ptr<internal::StageBase>> stages,
      Stage<Output>* absl_nonnull output_stage,
      std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
      std::shared_ptr<ModelResources> absl_nullable model_resources = nullptr,
      std::shared_ptr<support::Tokenizer> absl_nullable tokenizer = nullptr,
      std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool = nullptr);

  ~LeasedMultiStagedSession() override;

 private:
  friend absl::StatusOr<std::unique_ptr<MultiStagedSession>>
  CreateLeasedMultiStagedSession(
      std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
      absl::string_view model_display_name,
      std::shared_ptr<ModelResources> absl_nullable model_resources,
      std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
      std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool,
      absl::FunctionRef<absl::StatusOr<Stage<Output>* absl_nullable>(
          std::vector<std::unique_ptr<internal::StageBase>>&)>
          build_stages);
};

// Atomically acquires `active_session`, runs `build_stages(stages)`, validates
// that `stages` is non-empty, ends with `output_stage`, and contains no nulls,
// and returns a `LeasedMultiStagedSession`. Automatically releases
// `active_session` if stage construction or validation fails.
absl::StatusOr<std::unique_ptr<MultiStagedSession>>
CreateLeasedMultiStagedSession(
    std::shared_ptr<std::atomic<bool>> absl_nullable active_session,
    absl::string_view model_display_name,
    std::shared_ptr<ModelResources> absl_nullable model_resources,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer,
    std::shared_ptr<lm::ThreadPool> absl_nullable thread_pool,
    absl::FunctionRef<absl::StatusOr<Stage<Output>* absl_nullable>(
        std::vector<std::unique_ptr<internal::StageBase>>&)>
        build_stages);

// Generic `OmniSessionFactory` enforcing single active session lease
// semantics while keeping shared `ModelResources`, optional `Tokenizer`, and
// `ThreadPool` alive across session lifetime.
class LeasedOmniSessionFactory : public OmniSessionFactory {
 public:
  using StageGraphBuilder =
      absl::AnyInvocable<absl::StatusOr<Stage<Output>* absl_nonnull>(
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages) const>;

  LeasedOmniSessionFactory(
      std::shared_ptr<ModelResources> absl_nullable model_resources,
      int num_threads, absl::string_view model_display_name,
      StageGraphBuilder stage_builder,
      std::shared_ptr<support::Tokenizer> absl_nullable tokenizer = nullptr,
      absl::string_view thread_pool_name = "omni_engine_pool");

  ~LeasedOmniSessionFactory() override = default;

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override;

 private:
  std::shared_ptr<ModelResources> absl_nullable model_resources_;
  std::shared_ptr<support::Tokenizer> absl_nullable tokenizer_;
  std::shared_ptr<lm::ThreadPool> absl_nonnull thread_pool_;
  std::string model_display_name_;
  StageGraphBuilder stage_builder_;
  std::shared_ptr<std::atomic<bool>> active_session_;
};

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_LEASED_SESSION_H_
