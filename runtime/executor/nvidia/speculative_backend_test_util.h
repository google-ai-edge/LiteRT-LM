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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TEST_UTIL_H_

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"

// For the tests of the registration and of the creator of
// speculative_backend.h: what is logged, resources that count the looks at
// them, and the settings of a default engine as text.
namespace litert::lm::nvidia {

// The lines at INFO or above that start with `prefix` and are logged during
// its lifetime, from any thread.
class LinesOfAllThreads : public absl::LogSink {
 public:
  explicit LinesOfAllThreads(absl::string_view prefix) : prefix_(prefix) {
    absl::AddLogSink(this);
  }
  ~LinesOfAllThreads() override { absl::RemoveLogSink(this); }

  void Send(const absl::LogEntry& entry) override {
    if (entry.log_severity() >= absl::LogSeverity::kInfo &&
        absl::StartsWith(entry.text_message(), prefix_)) {
      absl::MutexLock lock(&mutex_);
      lines_.emplace_back(entry.text_message());
    }
  }

  std::vector<std::string> lines() const {
    absl::MutexLock lock(&mutex_);
    return lines_;
  }

  // How many of the lines are `line`.
  int Count(absl::string_view line) const {
    absl::MutexLock lock(&mutex_);
    int count = 0;
    for (const std::string& logged : lines_) {
      count += logged == line ? 1 : 0;
    }
    return count;
  }

 private:
  const std::string prefix_;
  mutable absl::Mutex mutex_;
  std::vector<std::string> lines_ ABSL_GUARDED_BY(mutex_);
};

// Resources of no model, which say whether they have a drafter model and
// count the calls that look at them.
class CountingModelResources : public ModelResources {
 public:
  explicit CountingModelResources(bool has_drafter)
      : has_drafter_(has_drafter) {}

  int calls() const { return calls_; }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    ++calls_;
    return model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
           has_drafter_;
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    ++calls_;
    return absl::NotFoundError("The resources have no model.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    ++calls_;
    return absl::UnimplementedError("The resources have no tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    ++calls_;
    return absl::UnimplementedError("The resources have no LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    ++calls_;
    return absl::UnimplementedError("The resources have no metadata.");
  }

 private:
  const bool has_drafter_;
  int calls_ = 0;
};

// A drafter kind that matches every model, or none, counts how often it is
// asked, and creates no drafter.
inline SpeculativeDrafterKind CountingKindThatMatches(bool matches,
                                                      int* asked = nullptr) {
  return SpeculativeDrafterKind{
      .name = "test",
      .matches = [matches, asked](ModelResources&) {
        if (asked != nullptr) {
          ++*asked;
        }
        return matches;
      },
      .prepare_base_settings = nullptr,
      .create = nullptr,
  };
}

class MockTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int> token_ids, bool skip_special_tokens),
              (override));
  MOCK_METHOD(absl::StatusOr<std::vector<int>>, TextToTokenIds,
              (absl::string_view text), (const, override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view token),
              (override));
  MOCK_METHOD(support::TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

// The engine settings and the session configuration of a default engine on
// `backend`, as text.
inline std::string DefaultEngineAndSessionSettings(Backend backend) {
  auto model_assets = ModelAssets::Create("model_path");
  ABSL_CHECK_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(*model_assets, backend);
  ABSL_CHECK_OK(engine_settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText)
      .WillRepeatedly(::testing::Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(::testing::Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(::testing::Return(std::vector<int>{1}));
  // Metadata with what a session needs and without sampler parameters, so
  // that the engine picks the defaults of the backend.
  proto::LlmMetadata metadata;
  metadata.mutable_start_token()->mutable_token_ids()->add_ids(2);
  metadata.mutable_stop_tokens()->Add()->set_token_str("<eos>");
  EXPECT_OK(engine_settings->MaybeUpdateAndValidate(&tokenizer, &metadata));
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*engine_settings));
  std::ostringstream text;
  text << *engine_settings << "\n--- session ---\n"
       << session_config << "\nsampler backend: "
       << static_cast<int>(session_config.GetSamplerBackend())
       << "\nexternal sampler: " << session_config.UseExternalSampler();
  return text.str();
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TEST_UTIL_H_
