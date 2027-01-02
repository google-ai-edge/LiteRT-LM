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

// Rollbacks of the rolling state verifier over states of many shapes and
// kinds, on models that are built in the process (`synthetic_state_model.h`).
// What a model has to give is computed here, by `Simulator`, never read from
// the model under test.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "third_party/gloop/util/gtl/c_memcmp.h"
#include "third_party/gloop/util/gtl/c_memcpy.h"
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/synthetic_state_model.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::FieldsAre;
using ::testing::HasSubstr;

using Policy = LitertState::AllocationPolicy;
using RollbackMode = RollingStateVerifier::RollbackMode;

// The states of a synthetic model after the tokens that it was fed, and the
// token that it predicts next: the rules of `synthetic_state_model.h`, applied
// to plain integers.
class Simulator {
 public:
  explicit Simulator(const SyntheticStateModel& model) : model_(model) {
    for (const SyntheticState& state : model_.states) {
      values_.emplace_back(SyntheticNumElements(state.shape), 0);
      coefficients_.push_back(SyntheticCoefficientsOf(state));
    }
  }

  // The number of tokens fed so far: the position of the next one.
  int position() const { return position_; }

  // Feeds `token` at `position()`, and returns the token that follows it.
  int Feed(int token) {
    const int position = position_++;
    int sum = 0;
    for (size_t s = 0; s < model_.states.size(); ++s) {
      const SyntheticState& state = model_.states[s];
      const SyntheticCoefficients& coefficients = coefficients_[s];
      std::vector<int32_t>& values = values_[s];
      const Layout layout(state);
      switch (state.kind) {
        case SyntheticStateKind::kRecurrent:
          for (size_t i = 0; i < values.size(); ++i) {
            values[i] = (3 * values[i] + coefficients.scale[i] * (token + 1) +
                         coefficients.offset[i]) %
                        kSyntheticModulus;
          }
          break;
        case SyntheticStateKind::kShiftRegister:
          for (int outer = 0; outer < layout.outer; ++outer) {
            for (int inner = 0; inner < layout.inner; ++inner) {
              for (int k = 0; k + 1 < layout.size; ++k) {
                values[layout.At(outer, k, inner)] =
                    values[layout.At(outer, k + 1, inner)];
              }
              const size_t i =
                  static_cast<size_t>(outer * layout.inner + inner);
              values[layout.At(outer, layout.size - 1, inner)] =
                  (coefficients.scale[i] * (token + 2) +
                   coefficients.offset[i]) %
                  kSyntheticModulus;
            }
          }
          break;
        case SyntheticStateKind::kPositionIndexed:
        case SyntheticStateKind::kPositionRing: {
          const int k = state.kind == SyntheticStateKind::kPositionRing
                            ? position % layout.size
                            : position;
          for (int outer = 0; outer < layout.outer; ++outer) {
            for (int inner = 0; inner < layout.inner; ++inner) {
              const size_t i = layout.At(outer, k, inner);
              values[i] = (coefficients.scale[i] * (token + 3) +
                           coefficients.offset[i] + position) %
                          kSyntheticModulus;
            }
          }
          break;
        }
      }
      // A cache that is indexed by position counts up to its last entry.
      const int counted = state.kind == SyntheticStateKind::kPositionIndexed
                              ? position + 1
                              : layout.size;
      for (int outer = 0; outer < layout.outer; ++outer) {
        for (int k = 0; k < counted; ++k) {
          for (int inner = 0; inner < layout.inner; ++inner) {
            const size_t i = layout.At(outer, k, inner);
            sum += coefficients.weight[i] * values[i];
          }
        }
      }
    }
    next_ = sum % kSyntheticVocabSize;
    return next_;
  }

  // The logits of the last token fed.
  std::vector<float> Logits() const {
    std::vector<float> logits;
    for (int v = 0; v < kSyntheticVocabSize; ++v) {
      logits.push_back(-static_cast<float>(v > next_ ? v - next_ : next_ - v));
    }
    return logits;
  }

  // The bytes of the state `index` of the model.
  std::vector<uint8_t> Bytes(size_t index) const {
    const std::vector<int32_t>& values = values_[index];
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
    if (model_.states[index].is_int32) {
      gtl::c_memcpy(bytes, values, bytes.size());
    } else {
      const std::vector<float> floats(values.begin(), values.end());
      gtl::c_memcpy(bytes, floats, bytes.size());
    }
    return bytes;
  }

 private:
  // A state as `outer` blocks of `size` slices of `inner` elements each, the
  // slices being those along its axis. A recurrent state is one slice.
  struct Layout {
    explicit Layout(const SyntheticState& state) {
      if (state.kind == SyntheticStateKind::kRecurrent) {
        inner = static_cast<int>(SyntheticNumElements(state.shape));
        return;
      }
      size = state.shape[static_cast<size_t>(state.axis)];
      for (size_t d = 0; d < state.shape.size(); ++d) {
        if (static_cast<int>(d) < state.axis) {
          outer *= state.shape[d];
        } else if (static_cast<int>(d) > state.axis) {
          inner *= state.shape[d];
        }
      }
    }

    size_t At(int o, int k, int i) const {
      return static_cast<size_t>((o * size + k) * inner + i);
    }

    int outer = 1;
    int size = 1;
    int inner = 1;
  };

  SyntheticStateModel model_;
  std::vector<std::vector<int32_t>> values_;
  std::vector<SyntheticCoefficients> coefficients_;
  int position_ = 0;
  int next_ = 0;
};

// Whether `actual` and `expected`, the bytes of `state`, are equal: all of
// them, or for a cache that is indexed by position its first `num_entries`
// entries, which are all that was written so far.
bool SameStateBytes(const SyntheticState& state,
                    const std::vector<uint8_t>& actual,
                    const std::vector<uint8_t>& expected, int num_entries) {
  if (actual.size() != expected.size()) {
    return false;
  }
  if (state.kind != SyntheticStateKind::kPositionIndexed) {
    return gtl::c_memcmp(actual, expected, actual.size()) == 0;
  }
  size_t outer = 1;
  size_t inner = sizeof(int32_t);
  for (size_t d = 0; d < state.shape.size(); ++d) {
    if (static_cast<int>(d) < state.axis) {
      outer *= static_cast<size_t>(state.shape[d]);
    } else if (static_cast<int>(d) > state.axis) {
      inner *= static_cast<size_t>(state.shape[d]);
    }
  }
  const size_t block =
      static_cast<size_t>(state.shape[static_cast<size_t>(state.axis)]) * inner;
  for (size_t o = 0; o < outer; ++o) {
    if (gtl::c_memcmp(absl::MakeConstSpan(actual).subspan(o * block),
                      absl::MakeConstSpan(expected).subspan(o * block),
                      static_cast<size_t>(num_entries) * inner) != 0) {
      return false;
    }
  }
  return true;
}

class CountingCopier : public TensorBufferCopier {
 public:
  CountingCopier() : inner_(CreateHostTensorBufferCopier()) {}

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    ++copy_calls_;
    return inner_->Copy(copies);
  }
  bool stays_on_device() const override { return inner_->stays_on_device(); }
  int copy_calls() const { return copy_calls_; }

 private:
  std::unique_ptr<TensorBufferCopier> inner_;
  int copy_calls_ = 0;
};

// The resources of a model file that has nothing but the base model, which
// the verifier does not ask the resources for.
class NoModelResources : public ModelResources {
 public:
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("No tokenizer.");
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("No LLM metadata.");
  }
};

int Argmax(const std::vector<float>& logits) {
  return static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                          logits.begin());
}

struct HarnessOptions {
  SyntheticStateModel model;
  Policy policy = Policy::kInplace;
  // Whether the state is created from the executor metadata of the model, and
  // whether the verifier gets that metadata. A state that is created without
  // it holds the states that it knows by their names.
  bool state_metadata = true;
  bool verifier_metadata = true;
  std::vector<std::string> selected_signatures;
};

// A synthetic model on the CPU, with its state.
struct Harness {
  std::vector<uint8_t> model_bytes;
  SyntheticStateModel model;
  std::optional<Environment> env;
  NoModelResources resources;
  std::optional<LlmExecutorSettings> settings;
  std::optional<CompiledModel> compiled_model;
  proto::ExecutorMetadata metadata;
  bool verifier_metadata = true;
  std::unique_ptr<LitertState> state;
  CountingCopier copier;

  SpeculativeDrafterHost MakeHost() {
    return SpeculativeDrafterHost{
        .env = *env,
        .resources = resources,
        .executor_settings = *settings,
        .base_model = *compiled_model,
        .executor_metadata = verifier_metadata ? &metadata : nullptr,
        .state = state.get(),
        .make_verify_pass_runner = {},
        .copier = &copier,
    };
  }

  // A plain decode step: feeds `token` at `position`, commits the run, and
  // returns the logits.
  absl::StatusOr<std::vector<float>> Decode(int position, int token) {
    auto buffers = state->GetStateBuffers(*compiled_model, "decode");
    if (!buffers.ok()) return buffers.status();
    absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
    absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
    for (auto& [name, buffer] : buffers->input_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto duplicate, buffer.Duplicate());
      inputs.insert_or_assign(name, std::move(duplicate));
    }
    for (auto& [name, buffer] : buffers->output_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto duplicate, buffer.Duplicate());
      outputs.insert_or_assign(name, std::move(duplicate));
    }
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer tokens,
        compiled_model->CreateInputBuffer("decode", "tokens"));
    const int32_t token_id = token;
    LITERT_RETURN_IF_ERROR(
        tokens.Write<int32_t>(absl::MakeConstSpan(&token_id, 1)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer positions,
        compiled_model->CreateInputBuffer("decode", "input_pos"));
    const int32_t position_id = position;
    LITERT_RETURN_IF_ERROR(
        positions.Write<int32_t>(absl::MakeConstSpan(&position_id, 1)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer logits,
        compiled_model->CreateOutputBuffer("decode", "logits"));
    inputs.emplace("tokens", std::move(tokens));
    inputs.emplace("input_pos", std::move(positions));
    outputs.emplace("logits", std::move(logits));
    LITERT_RETURN_IF_ERROR(compiled_model->Run("decode", inputs, outputs));
    state->CommitRun();
    LITERT_ASSIGN_OR_RETURN(std::vector<float> values,
                            CopyFromTensorBuffer<float>(outputs.at("logits")));
    return values;
  }

  // The bytes that the state holds for the tensor `name`.
  absl::StatusOr<std::vector<uint8_t>> StateBytes(absl::string_view name) {
    auto buffer = state->GetCurrentBuffer(name);
    if (!buffer.ok()) return buffer.status();
    LITERT_ASSIGN_OR_RETURN(const size_t size, buffer->PackedSize());
    LITERT_ASSIGN_OR_RETURN(
        auto lock_and_address,
        TensorBufferScopedLock::Create(*buffer, TensorBuffer::LockMode::kRead));
    std::vector<uint8_t> bytes(size);
    std::memcpy(bytes.data(), lock_and_address.second, size);
    return bytes;
  }
};

absl::StatusOr<std::unique_ptr<Harness>> CreateHarness(
    const HarnessOptions& options) {
  auto h = std::make_unique<Harness>();
  h->model = options.model;
  h->model_bytes = BuildSyntheticStateModel(options.model);
  LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
  h->env.emplace(std::move(env));
  // The path only names the model: nothing reads it.
  auto assets = ModelAssets::Create("synthetic_state_model.tflite");
  if (!assets.ok()) return assets.status();
  auto settings = LlmExecutorSettings::CreateDefault(*assets, Backend::CPU);
  if (!settings.ok()) return settings.status();
  settings->SetSelectedSignatures(options.selected_signatures);
  h->settings.emplace(*std::move(settings));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel compiled_model,
      CompiledModel::Create(
          *h->env,
          BufferRef<uint8_t>(h->model_bytes.data(), h->model_bytes.size()),
          HwAccelerators::kCpu));
  h->compiled_model.emplace(std::move(compiled_model));
  h->metadata = SyntheticStateModelMetadata(options.model);
  h->verifier_metadata = options.verifier_metadata;
  auto state = LitertState::Create(
      *h->env, *h->compiled_model, "decode",
      options.state_metadata ? &h->metadata : nullptr, options.policy,
      /*batch_size=*/1);
  if (!state.ok()) return state.status();
  h->state = *std::move(state);
  return h;
}

// One verify pass to check, after the tokens `prompt` and the token that the
// model predicts after them: `width - 1` drafts, of which exactly the first
// `accepted` are the model's own.
struct Round {
  HarnessOptions harness;
  int width = 2;
  int accepted = 0;
  std::vector<int> prompt = {3, 11, 7, 0, 16};
};

// What a round left to check beyond the tokens and the states.
struct RoundOutcome {
  RollingStateVerifier::StatePlanSummary summary;
  RollbackMode mode = RollbackMode::kRows;
  int checkpoint_states = 0;
  int64_t rollbacks = 0;
  int64_t replay_rows = 0;
  int copy_calls = 0;
};

// Runs `round`, and checks that the pass accepts `accepted` drafts and gives
// the model's token after them, that it leaves every state with the bytes of
// a model that was fed the kept tokens and nothing else, and that six decode
// steps from there give the model's tokens, with the logits of a second model
// that got to the same position by decode steps alone.
void RunRound(const Round& round, RoundOutcome* outcome) {
  const SyntheticStateModel& model = round.harness.model;
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(round.harness));
  ASSERT_OK_AND_ASSIGN(auto twin, CreateHarness(round.harness));
  Simulator simulator(model);

  int pending = -1;
  for (const int token : round.prompt) {
    const int position = simulator.position();
    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                         h->Decode(position, token));
    ASSERT_OK(twin->Decode(position, token));
    pending = simulator.Feed(token);
    ASSERT_EQ(Argmax(logits), pending) << "prompt position " << position;
  }
  const int position = simulator.position();

  // The drafts: the model's own tokens, then one that is not, then whatever.
  std::vector<int> drafts;
  {
    Simulator ahead = simulator;
    int token = pending;
    for (int i = 0; i < round.width - 1; ++i) {
      const int own = ahead.Feed(token);
      token = i < round.accepted
                  ? own
                  : (own + 1 + 4 * (i - round.accepted)) % kSyntheticVocabSize;
      drafts.push_back(token);
    }
  }

  ASSERT_OK_AND_ASSIGN(
      auto verifier,
      RollingStateVerifier::Create(
          h->MakeHost(), RollingStateVerifier::Options{.requested_draft_tokens =
                                                           round.width - 1}));
  ASSERT_EQ(verifier->width(), round.width);
  ASSERT_OK_AND_ASSIGN(
      const RollingStateVerifier::Result result,
      verifier->Verify(position, pending, drafts, *h->state,
                       /*constraint_states=*/nullptr, /*random_state=*/nullptr,
                       /*lenience=*/0.0f, /*preceding_tokens=*/{}));

  // 1. The accepted drafts and the token after them.
  int next = simulator.Feed(pending);
  ASSERT_OK(twin->Decode(position, pending));
  for (int i = 0; i < round.accepted; ++i) {
    ASSERT_OK(twin->Decode(simulator.position(), drafts[i]));
    next = simulator.Feed(drafts[i]);
  }
  EXPECT_EQ(result.num_accepted, round.accepted);
  EXPECT_EQ(result.next_token, next);

  // 2. and 3. Every byte of the states that are not indexed by position, and
  // the entries of the others that were written.
  ASSERT_EQ(simulator.position(), position + 1 + round.accepted);
  for (size_t i = 0; i < model.states.size(); ++i) {
    const SyntheticState& state = model.states[i];
    ASSERT_OK_AND_ASSIGN(const std::vector<uint8_t> bytes,
                         h->StateBytes(state.name));
    EXPECT_TRUE(
        SameStateBytes(state, bytes, simulator.Bytes(i), simulator.position()))
        << state.name;
  }

  // 4. Six decode steps from there.
  for (int step = 0; step < 6; ++step) {
    const int at = simulator.position();
    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits, h->Decode(at, next));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> twin_logits,
                         twin->Decode(at, next));
    next = simulator.Feed(next);
    ASSERT_EQ(logits.size(), twin_logits.size());
    EXPECT_EQ(gtl::c_memcmp(logits, twin_logits, logits.size() * sizeof(float)),
              0)
        << "decode step " << step;
    EXPECT_EQ(logits, simulator.Logits()) << "decode step " << step;
    EXPECT_EQ(Argmax(logits), next) << "decode step " << step;
  }

  outcome->summary = verifier->state_plan_summary();
  outcome->mode = verifier->rollback_mode();
  outcome->checkpoint_states = verifier->checkpoint_states();
  outcome->rollbacks = verifier->rollbacks();
  outcome->replay_rows = verifier->replay_rows();
  outcome->copy_calls = h->copier.copy_calls();
}

enum class Family { kGdp3Shaped, kMamba2Shaped };

// The model of `family`, and how its tests create the state: the first family
// from the executor metadata, which its indexer cache needs, the second from
// the names of its states alone.
HarnessOptions FamilyHarness(Family family, bool taps, Policy policy) {
  if (family == Family::kGdp3Shaped) {
    return HarnessOptions{.model = Gdp3ShapedModel(taps), .policy = policy};
  }
  return HarnessOptions{.model = Mamba2ShapedModel(taps),
                        .policy = policy,
                        .state_metadata = false,
                        .verifier_metadata = false};
}

class RollbackTest
    : public testing::TestWithParam<std::tuple<Family, bool, Policy, int>> {};

TEST_P(RollbackTest, LeavesTheStatesOfTheKeptRowsBitForBit) {
  const auto [family, taps, policy, width] = GetParam();
  for (int accepted = 0; accepted < width; ++accepted) {
    SCOPED_TRACE(absl::StrCat("accepted ", accepted, " of ", width - 1));
    const bool full = accepted == width - 1;
    RoundOutcome outcome;
    ASSERT_NO_FATAL_FAILURE(
        RunRound(Round{.harness = FamilyHarness(family, taps, policy),
                       .width = width,
                       .accepted = accepted},
                 &outcome));
    const int position_indexed = family == Family::kGdp3Shaped ? 3 : 2;
    EXPECT_EQ(outcome.rollbacks, full ? 0 : 1);
    if (taps) {
      // Rollback by rows: one batched copy, if any, and no replay.
      EXPECT_THAT(outcome.summary, FieldsAre(2, 0, position_indexed));
      EXPECT_EQ(outcome.mode, RollbackMode::kRows);
      EXPECT_EQ(outcome.checkpoint_states, 0);
      EXPECT_EQ(outcome.copy_calls, full ? 0 : 1);
      EXPECT_EQ(outcome.replay_rows, 0);
    } else {
      // Checkpoint and replay: the checkpoint, then the restore and one
      // decode pass for each kept row, if any.
      EXPECT_THAT(outcome.summary, FieldsAre(0, 0, position_indexed));
      EXPECT_EQ(outcome.mode, RollbackMode::kReplay);
      EXPECT_EQ(outcome.checkpoint_states, 2);
      EXPECT_EQ(outcome.copy_calls, full ? 1 : 2);
      EXPECT_EQ(outcome.replay_rows, full ? 0 : 1 + accepted);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, RollbackTest,
    testing::Combine(testing::Values(Family::kGdp3Shaped,
                                     Family::kMamba2Shaped),
                     testing::Bool(),
                     testing::Values(Policy::kInplace, Policy::kPingPong),
                     testing::Values(2, 3, 4)),
    [](const testing::TestParamInfo<RollbackTest::ParamType>& info) {
      return absl::StrCat(
          std::get<0>(info.param) == Family::kGdp3Shaped ? "Gdp3Shaped"
                                                         : "Mamba2Shaped",
          std::get<1>(info.param) ? "Taps" : "NoTaps",
          std::get<2>(info.param) == Policy::kInplace ? "Inplace" : "PingPong",
          "Width", std::get<3>(info.param));
    });

// Rounds one after the other on one state, with every number of accepted
// drafts: what one round leaves is what the next one starts from.
TEST(RollingStateVerifierShapesTest, ConsecutiveRoundsStayExact) {
  for (const Family family : {Family::kGdp3Shaped, Family::kMamba2Shaped}) {
    for (const bool taps : {true, false}) {
      for (const Policy policy : {Policy::kInplace, Policy::kPingPong}) {
        SCOPED_TRACE(absl::StrCat(
            family == Family::kGdp3Shaped ? "GDP3-shaped" : "Mamba-2-shaped",
            taps ? ", taps" : ", no taps",
            policy == Policy::kInplace ? ", in place" : ", ping-pong"));
        const HarnessOptions options = FamilyHarness(family, taps, policy);
        ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(options));
        Simulator simulator(options.model);
        ASSERT_OK(h->Decode(0, 5));
        int pending = simulator.Feed(5);
        ASSERT_OK_AND_ASSIGN(
            auto verifier,
            RollingStateVerifier::Create(
                h->MakeHost(),
                RollingStateVerifier::Options{.requested_draft_tokens = 3}));
        int64_t replay_rows = 0;
        for (const int accepted : {1, 3, 0, 2, 0}) {
          SCOPED_TRACE(absl::StrCat("position ", simulator.position(),
                                    ", accepted ", accepted));
          std::vector<int> drafts;
          Simulator ahead = simulator;
          int token = pending;
          for (int i = 0; i < 3; ++i) {
            const int own = ahead.Feed(token);
            token = i < accepted ? own : (own + 2) % kSyntheticVocabSize;
            drafts.push_back(token);
          }
          ASSERT_OK_AND_ASSIGN(
              const RollingStateVerifier::Result result,
              verifier->Verify(simulator.position(), pending, drafts, *h->state,
                               /*constraint_states=*/nullptr,
                               /*random_state=*/nullptr, /*lenience=*/0.0f,
                               /*preceding_tokens=*/{}));
          int next = simulator.Feed(pending);
          for (int i = 0; i < accepted; ++i) {
            next = simulator.Feed(drafts[i]);
          }
          ASSERT_EQ(result.num_accepted, accepted);
          ASSERT_EQ(result.next_token, next);
          for (size_t i = 0; i < options.model.states.size(); ++i) {
            const SyntheticState& state = options.model.states[i];
            ASSERT_OK_AND_ASSIGN(const std::vector<uint8_t> bytes,
                                 h->StateBytes(state.name));
            EXPECT_TRUE(SameStateBytes(state, bytes, simulator.Bytes(i),
                                       simulator.position()))
                << state.name;
          }
          pending = next;
          if (!taps && accepted < 3) {
            replay_rows += 1 + accepted;
          }
        }
        EXPECT_EQ(verifier->rollbacks(), 4);
        EXPECT_EQ(verifier->replay_rows(), replay_rows);
      }
    }
  }
}

// A state without per-row outputs that nothing says is indexed by position
// makes the verifier fail, by name, where checkpoint and replay is off.
TEST(RollingStateVerifierShapesTest, FailsClosedWithoutCheckpointReplay) {
  for (const Family family : {Family::kGdp3Shaped, Family::kMamba2Shaped}) {
    ASSERT_OK_AND_ASSIGN(
        auto h,
        CreateHarness(FamilyHarness(family, /*taps=*/false, Policy::kInplace)));
    EXPECT_THAT(
        RollingStateVerifier::Create(
            h->MakeHost(),
            RollingStateVerifier::Options{.allow_checkpoint_replay = false}),
        StatusIs(
            absl::StatusCode::kFailedPrecondition,
            AllOf(HasSubstr("kv_cache_c_0"), HasSubstr("kv_cache_vstep<t>_c_0"),
                  HasSubstr("--speculative_decoding=off"))));
    // With per-row outputs there is nothing to fail for.
    ASSERT_OK_AND_ASSIGN(
        auto with_taps,
        CreateHarness(FamilyHarness(family, /*taps=*/true, Policy::kInplace)));
    EXPECT_OK(RollingStateVerifier::Create(
        with_taps->MakeHost(),
        RollingStateVerifier::Options{.allow_checkpoint_replay = false}));
  }
}

// Per-row outputs of some rows only are an error, with or without checkpoint
// and replay: the model was exported wrongly.
TEST(RollingStateVerifierShapesTest, IncompletePerRowOutputsStillFail) {
  HarnessOptions options =
      FamilyHarness(Family::kMamba2Shaped, /*taps=*/true, Policy::kInplace);
  options.model.states[0].missing_tap = 0;
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(options));
  for (const bool allow : {true, false}) {
    EXPECT_THAT(
        RollingStateVerifier::Create(
            h->MakeHost(),
            RollingStateVerifier::Options{.requested_draft_tokens = 2,
                                          .allow_checkpoint_replay = allow}),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 AllOf(HasSubstr("Incomplete"), HasSubstr("kv_cache_r_0"))));
  }
}

// A rank-3 [1, 3, C] convolution state with per-row outputs is a rolling
// state whatever its name says: it is never a position ring, and nothing
// limits the drafts of a round.
TEST(RollingStateVerifierShapesTest, RankThreeStateWithPerRowOutputsIsRolling) {
  HarnessOptions options =
      FamilyHarness(Family::kGdp3Shaped, /*taps=*/true, Policy::kInplace);
  ASSERT_EQ(options.model.states[1].shape, (std::vector<int32_t>{1, 3, 5}));
  options.model.states[1].name = "kv_cache_c_ring_0";
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(options));
  ASSERT_OK_AND_ASSIGN(auto verifier,
                       RollingStateVerifier::Create(
                           h->MakeHost(), RollingStateVerifier::Options{
                                              .requested_draft_tokens = 3}));
  EXPECT_THAT(verifier->state_plan_summary(), FieldsAre(2, 0, 3));
  EXPECT_EQ(verifier->rollback_mode(), RollbackMode::kRows);
  for (int position = 0; position < 8; ++position) {
    EXPECT_EQ(verifier->max_draft_tokens(position), 3) << position;
  }

  RoundOutcome outcome;
  ASSERT_NO_FATAL_FAILURE(
      RunRound(Round{.harness = options, .width = 4, .accepted = 1}, &outcome));
  EXPECT_THAT(outcome.summary, FieldsAre(2, 0, 3));
  EXPECT_EQ(outcome.replay_rows, 0);
}

// A state of a name that says nothing, without executor metadata: it is
// saved and replayed, next to a rolling state, and the rollback is exact.
TEST(RollingStateVerifierShapesTest, UnknownStateIsCheckpointed) {
  for (const Policy policy : {Policy::kInplace, Policy::kPingPong}) {
    for (int accepted = 0; accepted < 4; ++accepted) {
      SCOPED_TRACE(
          absl::StrCat(policy == Policy::kInplace ? "in place" : "ping-pong",
                       ", accepted ", accepted));
      HarnessOptions options =
          FamilyHarness(Family::kMamba2Shaped, /*taps=*/true, policy);
      // The recurrent state under a name that no rule knows, without per-row
      // outputs. Only the state itself is created from the metadata, which is
      // what tells it that the tensor is a state at all.
      options.model.states[0].name = "kv_cache_x_0";
      options.model.states[0].taps = false;
      options.state_metadata = true;
      options.verifier_metadata = false;
      RoundOutcome outcome;
      ASSERT_NO_FATAL_FAILURE(
          RunRound(Round{.harness = options, .width = 4, .accepted = accepted},
                   &outcome));
      EXPECT_THAT(outcome.summary, FieldsAre(1, 0, 2));
      EXPECT_EQ(outcome.mode, RollbackMode::kReplay);
      EXPECT_EQ(outcome.checkpoint_states, 1);
      EXPECT_EQ(outcome.replay_rows, accepted < 3 ? 1 + accepted : 0);
    }
  }
}

// The executor metadata alone makes a cache of an unknown name one that is
// indexed by position: nothing is saved for it.
TEST(RollingStateVerifierShapesTest, MetadataDeclaresPositionIndexedCaches) {
  HarnessOptions options =
      FamilyHarness(Family::kGdp3Shaped, /*taps=*/true, Policy::kInplace);
  ASSERT_EQ(options.model.states[2].kind, SyntheticStateKind::kPositionIndexed);
  options.model.states[2].name = "kv_cache_sparse_0";
  {
    RoundOutcome outcome;
    ASSERT_NO_FATAL_FAILURE(RunRound(
        Round{.harness = options, .width = 3, .accepted = 1}, &outcome));
    EXPECT_THAT(outcome.summary, FieldsAre(2, 0, 3));
    EXPECT_EQ(outcome.mode, RollbackMode::kRows);
  }
  // Without the metadata the verifier cannot know, and saves it.
  options.verifier_metadata = false;
  RoundOutcome outcome;
  ASSERT_NO_FATAL_FAILURE(
      RunRound(Round{.harness = options, .width = 3, .accepted = 1}, &outcome));
  EXPECT_THAT(outcome.summary, FieldsAre(2, 0, 2));
  EXPECT_EQ(outcome.mode, RollbackMode::kReplay);
  EXPECT_EQ(outcome.checkpoint_states, 1);
}

// Checkpoint and replay restores and replays a position ring like any other
// state, so the rounds are not cut short at the end of a micro-block, and a
// round that crosses one is exact.
TEST(RollingStateVerifierShapesTest, ReplayNeedsNoMicroBlockGuard) {
  HarnessOptions options =
      FamilyHarness(Family::kMamba2Shaped, /*taps=*/false, Policy::kInplace);
  options.model.states.push_back(
      SyntheticState{.name = "kv_cache_idx_ring_k_1",
                     .kind = SyntheticStateKind::kPositionRing,
                     .shape = {1, 4, 2},
                     .axis = 1,
                     .salt = 10});
  options.state_metadata = true;
  options.verifier_metadata = true;
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(options));
    ASSERT_OK_AND_ASSIGN(auto verifier,
                         RollingStateVerifier::Create(
                             h->MakeHost(), RollingStateVerifier::Options{
                                                .requested_draft_tokens = 3}));
    EXPECT_THAT(verifier->state_plan_summary(), FieldsAre(0, 1, 2));
    EXPECT_EQ(verifier->rollback_mode(), RollbackMode::kReplay);
    EXPECT_EQ(verifier->checkpoint_states(), 2);
    for (int position = 0; position < 8; ++position) {
      EXPECT_EQ(verifier->max_draft_tokens(position), 3) << position;
    }
    EXPECT_FALSE(verifier->CanPrepare());
  }
  for (const Policy policy : {Policy::kInplace, Policy::kPingPong}) {
    options.policy = policy;
    for (int accepted = 0; accepted < 4; ++accepted) {
      SCOPED_TRACE(
          absl::StrCat(policy == Policy::kInplace ? "in place" : "ping-pong",
                       ", accepted ", accepted));
      // Six prompt tokens: the pass starts at position 6 and its second row
      // completes the micro-block of the positions 4 to 7.
      RoundOutcome outcome;
      ASSERT_NO_FATAL_FAILURE(RunRound(Round{.harness = options,
                                             .width = 4,
                                             .accepted = accepted,
                                             .prompt = {3, 11, 7, 0, 16, 2}},
                                       &outcome));
      EXPECT_EQ(outcome.replay_rows, accepted < 3 ? 1 + accepted : 0);
    }
  }
}

// The replay runs on the `decode` signature, which has to be selected.
TEST(RollingStateVerifierShapesTest, ReplayNeedsTheDecodeSignature) {
  HarnessOptions options =
      FamilyHarness(Family::kMamba2Shaped, /*taps=*/false, Policy::kInplace);
  options.selected_signatures = {"verify_2"};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(options));
  EXPECT_THAT(RollingStateVerifier::Create(h->MakeHost(),
                                           RollingStateVerifier::Options{}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("kv_cache_c_0"), HasSubstr("decode"))));

  // Per-row outputs need no replay, and so no `decode`.
  options.model = Mamba2ShapedModel(/*taps=*/true);
  ASSERT_OK_AND_ASSIGN(auto with_taps, CreateHarness(options));
  EXPECT_OK(RollingStateVerifier::Create(with_taps->MakeHost(),
                                         RollingStateVerifier::Options{}));
}

}  // namespace
}  // namespace litert::lm::nvidia
