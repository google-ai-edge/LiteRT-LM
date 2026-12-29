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

// Tests the parallel MTP drafter on the fake models of parallel_mtp/testdata,
// whose base models compute a checksum of their context and whose drafters
// draft the base model's tokens exactly if, and only if, every input of a
// round is right: whatever the drafter drafts, a run of rounds must emit the
// tokens of plain decoding.

#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_drafter.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <set>
#include <string>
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
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

constexpr char kMarkovDrafter[] = "fake_parallel_drafter_markov.tflite";
constexpr char kPartialDrafter[] =
    "fake_parallel_drafter_markov_partial.tflite";
constexpr char kPlainDrafter[] = "fake_parallel_drafter_plain.tflite";
constexpr char kHeadlessDrafter[] = "fake_parallel_drafter_headless.tflite";
constexpr char kSequentialNamedDrafter[] =
    "fake_sequential_named_mtp_drafter.tflite";

const FakeParallelFamily& kFamilyL = kFakeParallelFamilyL;
const FakeParallelFamily& kFamilyG = kFakeParallelFamilyG;

// A host copier that counts its calls.
class RecordingCopier : public TensorBufferCopier {
 public:
  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    ++num_calls_;
    num_entries_ += static_cast<int>(copies.size());
    return inner_->Copy(copies);
  }
  bool stays_on_device() const override { return inner_->stays_on_device(); }

  int num_calls() const { return num_calls_; }
  int num_entries() const { return num_entries_; }

 private:
  std::unique_ptr<TensorBufferCopier> inner_ = CreateHostTensorBufferCopier();
  int num_calls_ = 0;
  int num_entries_ = 0;
};

int Size(const std::vector<int>& tokens) {
  return static_cast<int>(tokens.size());
}

// The outputs of a plain decode step of the base model.
struct DecodeStep {
  // The token with the largest logit.
  int next_token = -1;
  // The outputs other than the state, as a drafter gets them.
  std::list<std::string> names;
  absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
};

// What a model file looks like to the drafter: the models of a bundle, the
// compiled base model, its state and its embedding lookup.
struct Harness {
  struct Config {
    FakeParallelFamily family = kFakeParallelFamilyL;
    std::string drafter_file = kMarkovDrafter;
    // Empty for the base model and the executor metadata of the family.
    std::string base_file;
    std::optional<proto::ExecutorMetadata> metadata;
  };

  static absl::StatusOr<std::unique_ptr<Harness>> Create(const Config& config) {
    auto harness = std::make_unique<Harness>();
    harness->family = config.family;
    LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
    harness->env.emplace(std::move(env));
    FakeParallelModelBundle bundle =
        FakeParallelModelBundleForFamily(config.family, config.drafter_file);
    if (!config.base_file.empty()) {
      bundle.base_model_file = config.base_file;
    }
    harness->metadata =
        config.metadata.value_or(FakeParallelExecutorMetadata(config.family));
    bundle.executor_metadata = harness->metadata;
    ABSL_ASSIGN_OR_RETURN(harness->resources,
                          FakeParallelModelResources::Create(bundle));
    const std::string base_path =
        bundle.base_model_file[0] == '/'
            ? bundle.base_model_file
            : FakeParallelModelPath(bundle.base_model_file);
    ABSL_ASSIGN_OR_RETURN(ModelAssets assets, ModelAssets::Create(base_path));
    ABSL_ASSIGN_OR_RETURN(
        LlmExecutorSettings settings,
        LlmExecutorSettings::CreateDefault(assets, Backend::CPU));
    // The test's files are read-only: no weight cache next to them.
    settings.SetCacheDir(":nocache");
    harness->settings.emplace(std::move(settings));
    LITERT_ASSIGN_OR_RETURN(
        CompiledModel base_model,
        CompiledModel::Create(*harness->env, base_path, HwAccelerators::kCpu));
    harness->base_model.emplace(std::move(base_model));
    ABSL_ASSIGN_OR_RETURN(const Model* embedder_model,
                          harness->resources->GetTFLiteModel(
                              proto::LlmMetadata::TF_LITE_EMBEDDER));
    ABSL_ASSIGN_OR_RETURN(
        harness->embedder,
        EmbeddingLookupManager::Create(*harness->env, embedder_model,
                                       /*fully_supports_multi_modal=*/false));
    ABSL_ASSIGN_OR_RETURN(
        harness->state,
        LitertState::Create(
            *harness->env, *harness->base_model,
            absl::StrCat("prefill_", config.family.prefill_length),
            &harness->metadata, LitertState::AllocationPolicy::kInplace,
            /*batch_size=*/1));
    return harness;
  }

  SpeculativeDrafterHost MakeHost() {
    return SpeculativeDrafterHost{
        .env = *env,
        .resources = *resources,
        .executor_settings = *settings,
        .base_model = *base_model,
        .embedding_lookup = embedder.get(),
        .per_layer_embedding_lookup = nullptr,
        .executor_metadata = &metadata,
        .state = state.get(),
        .make_verify_pass_runner = {},
        .copier = &copier,
    };
  }

  absl::StatusOr<std::unique_ptr<ParallelMtpDrafter>> MakeDrafter(
      const ParallelMtpDrafterOptions& options = {}) {
    return ParallelMtpDrafter::Create(MakeHost(), options);
  }

  // Runs the decode signature for `token` at `position`, with the masks of
  // the stock executor.
  absl::StatusOr<DecodeStep> Decode(int position, int token) {
    constexpr absl::string_view kDecode = "decode";
    LITERT_ASSIGN_OR_RETURN(SimpleSignature signature,
                            base_model->FindSignature(kDecode));
    ABSL_ASSIGN_OR_RETURN(LitertState::StateBuffers state_buffers,
                          state->GetStateBuffers(*base_model, kDecode));
    absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
    absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
    for (auto& [name, buffer] : state_buffers.input_buffers) {
      LITERT_ASSIGN_OR_RETURN(TensorBuffer duplicate, buffer.Duplicate());
      inputs.insert_or_assign(name, std::move(duplicate));
    }
    for (auto& [name, buffer] : state_buffers.output_buffers) {
      LITERT_ASSIGN_OR_RETURN(TensorBuffer duplicate, buffer.Duplicate());
      outputs.insert_or_assign(name, std::move(duplicate));
    }
    for (absl::string_view name : signature.InputNames()) {
      if (inputs.contains(name)) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buffer,
                              base_model->CreateInputBuffer(kDecode, name));
      if (name == "embeddings") {
        ABSL_RETURN_IF_ERROR(embedder->LookupPrefill(
            absl::MakeConstSpan(&token, 1), &buffer, /*token_offset=*/0));
      } else if (name == "input_pos") {
        const int32_t input_pos = position;
        LITERT_RETURN_IF_ERROR(
            buffer.Write<int32_t>(absl::MakeConstSpan(&input_pos, 1)));
      } else if (name == "mask") {
        ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
            buffer, /*is_f16=*/false, position, /*steps=*/1,
            proto::ATTENTION_MASK_TYPE_CAUSAL));
      } else if (name == "local_mask") {
        ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
            buffer, /*is_f16=*/false, position, /*steps=*/1,
            proto::ATTENTION_MASK_TYPE_CAUSAL, /*token_ids=*/std::nullopt,
            family.sliding_window, RingBufferAttentionMaskMode::kDecode));
      } else {
        return absl::InternalError(absl::StrCat("Unknown decode input ", name));
      }
      inputs.insert_or_assign(name, std::move(buffer));
    }
    DecodeStep step;
    for (absl::string_view name : signature.OutputNames()) {
      if (outputs.contains(name)) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buffer,
                              base_model->CreateOutputBuffer(kDecode, name));
      LITERT_ASSIGN_OR_RETURN(TensorBuffer duplicate, buffer.Duplicate());
      outputs.insert_or_assign(name, std::move(buffer));
      step.names.emplace_back(name);
      step.outputs.insert_or_assign(step.names.back(), std::move(duplicate));
    }
    LITERT_RETURN_IF_ERROR(base_model->Run(kDecode, inputs, outputs));
    LITERT_ASSIGN_OR_RETURN(
        std::vector<float> logits,
        CopyFromTensorBuffer<float>(step.outputs.at("logits")));
    step.next_token = 0;
    for (int token_id = 1; token_id < family.vocab_size; ++token_id) {
      if (logits[token_id] > logits[step.next_token]) {
        step.next_token = token_id;
      }
    }
    return step;
  }

  FakeParallelFamily family;
  std::optional<Environment> env;
  std::unique_ptr<FakeParallelModelResources> resources;
  std::optional<LlmExecutorSettings> settings;
  std::optional<CompiledModel> base_model;
  std::unique_ptr<EmbeddingLookupManager> embedder;
  proto::ExecutorMetadata metadata;
  std::unique_ptr<LitertState> state;
  RecordingCopier copier;
};

// The steps of an executor with a drafter: plain decode steps, which prime
// the drafter, and rounds.
class Session {
 public:
  Session(Harness& harness, ParallelMtpDrafter& drafter)
      : harness_(harness), drafter_(drafter) {}

  // Decodes `prompt` token by token and primes the drafter for the token
  // after it.
  absl::Status Start(const std::vector<int>& prompt) {
    context_ = prompt;
    DecodeStep step;
    for (int position = 0; position < Size(prompt); ++position) {
      ABSL_ASSIGN_OR_RETURN(step, harness_.Decode(position, prompt[position]));
    }
    context_.push_back(step.next_token);
    return drafter_.Prime(position(), context_.back(), step.outputs);
  }

  // Decodes the pending token and primes the drafter for the next one.
  absl::Status PlainStep() {
    ABSL_ASSIGN_OR_RETURN(DecodeStep step,
                          harness_.Decode(position(), context_.back()));
    context_.push_back(step.next_token);
    return drafter_.Prime(position(), context_.back(), step.outputs);
  }

  // Runs a round at the pending token. Returns its tokens.
  absl::StatusOr<std::vector<int>> Round(
      RandomState* random_state = nullptr,
      ConstrainedDecoder* constrained_decoder = nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::vector<int>> tokens,
        drafter_.Draft(position(), context_.back(), *harness_.state,
                       random_state, constrained_decoder,
                       /*preceding_tokens=*/{}));
    if (tokens.size() != 1) {
      return absl::InternalError("A round returns the tokens of one sequence.");
    }
    context_.insert(context_.end(), tokens[0].begin(), tokens[0].end());
    return tokens[0];
  }

  // Whether a round at the pending token fits into the context.
  bool HasRoomForRound() const {
    return position() + harness_.family.verify_width <=
           harness_.family.global_context;
  }

  // The position of the pending token.
  int position() const { return Size(context_) - 1; }

  // The tokens so far. The last one is pending.
  const std::vector<int>& context() const { return context_; }

 private:
  Harness& harness_;
  ParallelMtpDrafter& drafter_;
  std::vector<int> context_;
};

// The tokens of plain greedy decoding after `prompt`, as many as `context`
// has.
std::vector<int> PlainDecoding(const FakeParallelFamily& family,
                               const std::vector<int>& prompt,
                               const std::vector<int>& context) {
  return FakeParallelContinuation(family, prompt, Size(context) - Size(prompt));
}

// The number of draft tokens of the partial drafter that are right in a round
// at `position`: the drafter misses the token of every slot whose position is
// 3 modulo 5.
int PartialDrafterAccepted(int position, int num_drafts) {
  for (int i = 0; i < num_drafts; ++i) {
    if ((position + i) % 5 == 3) {
      return i;
    }
  }
  return num_drafts;
}

proto::SamplerParameters TopPSamplerParams(int vocab_size, float p) {
  proto::SamplerParameters params;
  params.set_type(proto::SamplerParameters::TOP_P);
  params.set_k(vocab_size);
  params.set_p(p);
  params.set_temperature(1.0f);
  return params;
}

// Detection.

TEST(ParallelMtpDrafterKindTest, MatchesTheParallelDraftersOnly) {
  struct Case {
    std::string path;
    bool is_parallel;
    bool is_stateful;
  };
  const std::vector<Case> cases = {
      {FakeParallelModelPath(kMarkovDrafter), true, false},
      {FakeParallelModelPath(kPartialDrafter), true, false},
      {FakeParallelModelPath(kPlainDrafter), true, false},
      // Matches, so that its creation fails instead of the stock executor's.
      {FakeParallelModelPath(kHeadlessDrafter), true, false},
      {FakeParallelModelPath(kSequentialNamedDrafter), false, false},
      {FakeParallelModelPath("fake_parallel_base.tflite"), false, false},
      {FakeParallelModelPath("fake_parallel_base_global.tflite"), false, false},
      {FakeParallelModelPath("fake_parallel_embedder.tflite"), false, false},
      {FakeModelPath("fake_drafter_exact.tflite"), false, true},
      {FakeModelPath("fake_drafter_partial.tflite"), false, true},
      {FakeModelPath("fake_drafter_no_prime.tflite"), false, true},
      {FakeModelPath("fake_drafter_sequential_stub.tflite"), false, false},
  };
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.path);
    LITERT_ASSERT_OK_AND_ASSIGN(Model model,
                                Model::CreateFromFile(env, test_case.path));
    EXPECT_EQ(IsParallelMtpDrafterModel(model), test_case.is_parallel);
    EXPECT_EQ(IsStatefulMtpDrafterModel(model), test_case.is_stateful);
  }
}

TEST(ParallelMtpDrafterKindTest, TheKindLooksAtTheDrafterOfTheModelFile) {
  const SpeculativeDrafterKind kind = ParallelMtpDrafterKind();
  const SpeculativeDrafterKind stateful_kind = StatefulMtpDrafterKind();
  EXPECT_EQ(kind.name, "parallel_mtp");

  struct Case {
    FakeParallelFamily family;
    std::optional<std::string> drafter_file;
    bool matches;
  };
  const std::vector<Case> cases = {
      {kFamilyL, kMarkovDrafter, true},
      {kFamilyL, kPartialDrafter, true},
      {kFamilyG, kPlainDrafter, true},
      {kFamilyL, kHeadlessDrafter, true},
      {kFamilyL, kSequentialNamedDrafter, false},
      {kFamilyL, FakeModelPath("fake_drafter_exact.tflite"), false},
      {kFamilyL, FakeModelPath("fake_drafter_sequential_stub.tflite"), false},
      {kFamilyL, std::nullopt, false},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.drafter_file.value_or("no drafter"));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FakeParallelModelResources> resources,
        FakeParallelModelResources::Create(FakeParallelModelBundleForFamily(
            test_case.family, test_case.drafter_file)));
    EXPECT_EQ(kind.matches(*resources), test_case.matches);
    // No model is a drafter of both kinds.
    EXPECT_FALSE(kind.matches(*resources) && stateful_kind.matches(*resources));
  }
}

TEST(ParallelMtpDrafterKindTest, TheBaseSettingsKeepTheVerifySignature) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  struct Case {
    std::vector<std::string> selected;
    std::vector<std::string> expected;
  };
  const std::vector<Case> cases = {
      // No selection compiles every signature.
      {{}, {}},
      {{"prefill_8", "decode", "verify"}, {"prefill_8", "decode", "verify"}},
      {{"prefill_8", "decode"}, {"prefill_8", "decode", "verify"}},
      {{"decode", "verify_2", "verify", "verify_3"}, {"decode", "verify"}},
      {{"verify_2", "decode"}, {"decode", "verify"}},
  };
  for (const Case& test_case : cases) {
    LlmExecutorSettings settings = *harness->settings;
    settings.SetSelectedSignatures(test_case.selected);

    ASSERT_THAT(PrepareParallelMtpBaseSettings(*harness->resources, settings),
                IsOk());

    EXPECT_EQ(settings.GetSelectedSignatures(), test_case.expected);
  }
  // The kind does the same.
  LlmExecutorSettings settings = *harness->settings;
  settings.SetSelectedSignatures({"decode"});
  ASSERT_THAT(ParallelMtpDrafterKind().prepare_base_settings(
                  *harness->resources, settings),
              IsOk());
  EXPECT_THAT(settings.GetSelectedSignatures(),
              ElementsAre("decode", "verify"));
}

TEST(ParallelMtpDrafterKindTest, ABaseModelWithoutVerifyCannotBePrepared) {
  // The embedder stands in for a base model without a verify signature.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FakeParallelModelResources> resources,
      FakeParallelModelResources::Create(FakeParallelModelBundle{
          .base_model_file = "fake_parallel_embedder.tflite",
          .drafter_file = kMarkovDrafter}));
  ASSERT_OK_AND_ASSIGN(
      ModelAssets assets,
      ModelAssets::Create(FakeParallelModelPath("fake_parallel_base.tflite")));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       LlmExecutorSettings::CreateDefault(assets));
  settings.SetSelectedSignatures({"decode"});

  EXPECT_THAT(PrepareParallelMtpBaseSettings(*resources, settings),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Without a selection there is nothing to prepare.
  settings.SetSelectedSignatures({});
  EXPECT_THAT(PrepareParallelMtpBaseSettings(*resources, settings), IsOk());
}

// The options of the environment.

TEST(ParallelMtpDrafterOptionsTest, ReadsTheEnvironment) {
  using Env = absl::flat_hash_map<std::string, std::string>;
  const auto options_of = [](const Env& env) {
    return ParallelMtpDrafterOptionsFromEnv(
        [&env](const char* name) -> const char* {
          const auto it = env.find(name);
          return it == env.end() ? nullptr : it->second.c_str();
        });
  };

  ASSERT_OK_AND_ASSIGN(const ParallelMtpDrafterOptions defaults,
                       options_of({}));
  EXPECT_FALSE(defaults.requested_draft_steps.has_value());
  EXPECT_TRUE(defaults.device_top_k);
  EXPECT_FALSE(defaults.ring_wrap_guard);
  EXPECT_FALSE(defaults.mask_convention.has_value());

  // An empty variable is an unset one.
  ASSERT_OK_AND_ASSIGN(
      const ParallelMtpDrafterOptions empty,
      options_of({{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", ""},
                  {"LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK", ""},
                  {"LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD", ""},
                  {"LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION", ""}}));
  EXPECT_FALSE(empty.requested_draft_steps.has_value());
  EXPECT_TRUE(empty.device_top_k);
  EXPECT_FALSE(empty.ring_wrap_guard);
  EXPECT_FALSE(empty.mask_convention.has_value());

  ASSERT_OK_AND_ASSIGN(
      const ParallelMtpDrafterOptions set,
      options_of({{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", "6"},
                  {"LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK", "0"},
                  {"LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD", "1"},
                  {"LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION",
                   "window=query,pos=-1"}}));
  EXPECT_EQ(set.requested_draft_steps, 6);
  EXPECT_FALSE(set.device_top_k);
  EXPECT_TRUE(set.ring_wrap_guard);
  ASSERT_TRUE(set.mask_convention.has_value());
  EXPECT_EQ(*set.mask_convention,
            (ParallelMtpMaskConvention{
                .local_window =
                    ParallelMtpMaskConvention::LocalWindow::kQueryRelative,
                .position_offset = -1}));

  for (const Env& invalid : std::vector<Env>{
           {{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", "0"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", "-1"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", "x"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_STEPS", "2.5"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK", "2"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK", "on"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD", "true"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD", "-1"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION", "draft=maybe"}},
           {{"LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION", "anchor"}}}) {
    EXPECT_THAT(options_of(invalid),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(invalid.begin()->first)))
        << invalid.begin()->first << "=" << invalid.begin()->second;
  }
}

// Sharing the base model's KV caches.

TEST(ParallelMtpSharedCacheTest, CollectsTheCachesOfTheDrafterSignatureByKey) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      Model model,
      Model::CreateFromFile(env, FakeParallelModelPath(kMarkovDrafter)));
  // The model's first signature is the head, which takes no cache.
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature first, model.GetSignature(0));
  ASSERT_EQ(first.Key(), "markov_ar_head");
  ASSERT_THAT(first.InputNames(), Not(testing::Contains(HasSubstr("kv_"))));

  ASSERT_OK_AND_ASSIGN(const std::vector<ParallelMtpCacheInput> cache_inputs,
                       ParallelMtpCacheInputs(model));

  std::vector<std::string> names;
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature drafter,
                              model.FindSignature("mtp_drafter"));
  for (const ParallelMtpCacheInput& input : cache_inputs) {
    names.push_back(input.name);
    // The name that the compiler knows the input by is its tensor's.
    LITERT_ASSERT_OK_AND_ASSIGN(auto tensor, drafter.InputTensor(input.name));
    EXPECT_EQ(input.tensor_name, tensor.Name());
    EXPECT_THAT(input.tensor_name, Not(IsEmpty()));
  }
  EXPECT_THAT(names, ElementsAre("kv_cache_k_0", "kv_cache_k_1", "kv_cache_v_0",
                                 "kv_cache_v_1"));
}

TEST(ParallelMtpSharedCacheTest, AModelWithoutTheDrafterSignatureHasNoCaches) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      Model model,
      Model::CreateFromFile(
          env, FakeParallelModelPath("fake_parallel_embedder.tflite")));

  EXPECT_THAT(ParallelMtpCacheInputs(model),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(ParallelMtpSharedCacheTest, AddsNoCompilerOptionsOffTheNpuRoute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(const Model* drafter_model,
                       harness->resources->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());

  EXPECT_THAT(AddParallelMtpSharedCacheOptions(Backend::CPU, *drafter_model,
                                               *harness->base_model, options),
              IsOk());
}

TEST(ParallelMtpSharedCacheTest, ChecksThatASignatureTakesTheStatesDeviceType) {
  constexpr TensorBufferType kHost = TensorBufferType::kHostMemory;
  constexpr TensorBufferType kDevice = TensorBufferType::kOpenClBuffer;
  constexpr TensorBufferType kOther = TensorBufferType::kAhwb;
  // The state is a device buffer: the first type of decode that is not host
  // memory.
  const SharedStateBufferTypes shared = {
      .tensor_name = "kv_cache_k_0",
      .reference_supported_types = {{kDevice, kHost}, {kOther}},
      .input_supported_types = {kHost, kDevice},
      .output_supported_types = {kDevice}};
  SharedStateBufferTypes host_input = shared;
  host_input.tensor_name = "kv_cache_v_3";
  host_input.input_supported_types = {kHost};
  SharedStateBufferTypes other_output = shared;
  other_output.tensor_name = "kv_cache_v_7";
  other_output.output_supported_types = {kOther, kHost};
  SharedStateBufferTypes host_state = host_input;
  host_state.reference_supported_types = {{kHost}, {}};

  EXPECT_THAT(CheckSharedStateBufferTypes("mtp_drafter", {}), IsOk());
  EXPECT_THAT(CheckSharedStateBufferTypes("mtp_drafter", {shared}), IsOk());
  // A state in host memory is shared by every signature.
  EXPECT_THAT(CheckSharedStateBufferTypes("mtp_drafter", {shared, host_state}),
              IsOk());
  // The message of the stateful kind, for the same condition.
  EXPECT_THAT(
      CheckSharedStateBufferTypes("mtp_drafter",
                                  {shared, host_input, other_output}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("Signature mtp_drafter has 2 incompatible "
                               "state tensor(s) (first: kv_cache_v_3)"),
                     HasSubstr("cannot share the model's device state "
                               "buffers"))));
  EXPECT_THAT(CheckSharedStateBufferTypes("verify", {other_output}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("Signature verify has 1 incompatible")));
}

// Creation.

TEST(ParallelMtpDrafterCreateTest, DiscoversTheDimensionsOfBothFamilies) {
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                         harness->MakeDrafter());

    EXPECT_EQ(drafter->geometry().slot_size, kFamilyL.slot_size);
    EXPECT_EQ(drafter->geometry().global_context, kFamilyL.global_context);
    EXPECT_EQ(drafter->geometry().local_ring, kFamilyL.local_ring);
    EXPECT_EQ(drafter->geometry().sliding_window, kFamilyL.sliding_window);
    EXPECT_EQ(drafter->base_local_ring(), kFamilyL.local_ring);
    EXPECT_EQ(drafter->verify_width(), kFamilyL.verify_width);
    EXPECT_EQ(drafter->max_round_tokens(), kFamilyL.verify_width);
    // Fewer than the drafter has slots: what a verify pass verifies.
    EXPECT_EQ(drafter->num_draft_steps(), kFamilyL.verify_width - 1);
    EXPECT_TRUE(drafter->has_markov_head());
    EXPECT_EQ(drafter->num_candidates(), kFamilyL.markov_top_k);
    EXPECT_FALSE(drafter->selects_candidates_on_device());
    EXPECT_FALSE(drafter->ring_wrap_guard());
    EXPECT_EQ(drafter->mask_convention(), ParallelMtpMaskConvention());
    EXPECT_EQ(drafter->primed_position(), -1);
    EXPECT_EQ(drafter->lenience(), 0.0f);
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Harness> harness,
        Harness::Create({.family = kFamilyG, .drafter_file = kPlainDrafter}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                         harness->MakeDrafter());

    EXPECT_EQ(drafter->geometry().slot_size, kFamilyG.slot_size);
    EXPECT_EQ(drafter->geometry().global_context, kFamilyG.global_context);
    EXPECT_EQ(drafter->geometry().local_ring, 0);
    EXPECT_EQ(drafter->base_local_ring(), 0);
    EXPECT_EQ(drafter->verify_width(), kFamilyG.verify_width);
    // As many as the drafter has slots: fewer than a verify pass verifies.
    EXPECT_EQ(drafter->num_draft_steps(), kFamilyG.slot_size);
    EXPECT_FALSE(drafter->has_markov_head());
    EXPECT_EQ(drafter->num_candidates(), 0);
  }
}

TEST(ParallelMtpDrafterCreateTest, TakesTheOptions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  const ParallelMtpMaskConvention convention = {.position_offset = -1};

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter({.requested_draft_steps = 2,
                                             .device_top_k = false,
                                             .ring_wrap_guard = true,
                                             .mask_convention = convention}));

  EXPECT_EQ(drafter->num_draft_steps(), 2);
  EXPECT_TRUE(drafter->ring_wrap_guard());
  EXPECT_EQ(drafter->mask_convention(), convention);
}

TEST(ParallelMtpDrafterCreateTest, DraftsAsManyTokensAsRequestedIfItCan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  const int max_steps = kFamilyL.verify_width - 1;

  for (const int steps : {1, max_steps}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ParallelMtpDrafter> drafter,
        harness->MakeDrafter({.requested_draft_steps = steps}));
    EXPECT_EQ(drafter->num_draft_steps(), steps);
  }
  // More than a verify pass verifies: refused, with the most it does.
  EXPECT_THAT(harness->MakeDrafter({.requested_draft_steps = max_steps + 1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr(absl::StrCat("at most ", max_steps))));
  // As many as the drafter has slots is more, too.
  EXPECT_THAT(
      harness->MakeDrafter({.requested_draft_steps = kFamilyL.slot_size}),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(harness->MakeDrafter({.requested_draft_steps = 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(harness->MakeDrafter({.requested_draft_steps = -2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ParallelMtpDrafterCreateTest, NeedsACopierAndAnEmbeddingLookup) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));

  SpeculativeDrafterHost without_copier = harness->MakeHost();
  without_copier.copier = nullptr;
  EXPECT_THAT(ParallelMtpDrafter::Create(without_copier),
              StatusIs(absl::StatusCode::kInvalidArgument));

  SpeculativeDrafterHost without_lookup = harness->MakeHost();
  without_lookup.embedding_lookup = nullptr;
  EXPECT_THAT(ParallelMtpDrafter::Create(without_lookup),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(ParallelMtpDrafterCreateTest, PerLayerEmbeddingsOfTokenWindowsAreNotRun) {
  // A base model whose verify signature takes per-layer embeddings, which
  // its lookup computes from a window of tokens.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Harness> harness,
      Harness::Create({.base_file = FakeModelPath("fake_base.tflite"),
                       .metadata = FakeBaseExecutorMetadata()}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      Model per_layer_model,
      Model::CreateFromFile(*harness->env,
                            FakeModelPath("fake_ple_embedder.tflite")));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<EmbeddingLookupManager> per_layer_lookup,
      EmbeddingLookupManager::Create(*harness->env, &per_layer_model,
                                     /*fully_supports_multi_modal=*/false));
  SpeculativeDrafterHost host = harness->MakeHost();
  host.per_layer_embedding_lookup = per_layer_lookup.get();

  EXPECT_THAT(ParallelMtpDrafter::Create(host),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("per-layer embeddings")));
}

TEST(ParallelMtpDrafterCreateTest, WorksWithoutTheStateAtCreation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  SpeculativeDrafterHost host = harness->MakeHost();
  host.state = nullptr;

  EXPECT_THAT(ParallelMtpDrafter::Create(host), IsOk());
}

TEST(ParallelMtpDrafterCreateTest, FailsForADrafterItCannotRun) {
  struct Case {
    std::string name;
    Harness::Config config;
    std::string message;
  };
  const std::vector<Case> cases = {
      {.name = "base logits without the head that refines them",
       .config = {.drafter_file = kHeadlessDrafter},
       .message = "markov_ar_head"},
      {.name = "a sequential drafter under the drafter's signature key",
       .config = {.drafter_file = kSequentialNamedDrafter},
       .message = "no parallel MTP drafter"},
      {.name = "a stateful drafter",
       .config = {.drafter_file = FakeModelPath("fake_drafter_exact.tflite")},
       .message = "no parallel MTP drafter"},
      {.name = "a drafter of another context length",
       .config = {.family = kFamilyL, .drafter_file = kPlainDrafter},
       .message = "`mask` of signature decode"},
      {.name = "a drafter of a longer context, with a local mask",
       .config = {.family = kFamilyG, .drafter_file = kMarkovDrafter},
       .message = "`mask` of signature decode"},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                         Harness::Create(test_case.config));

    EXPECT_THAT(harness->MakeDrafter(),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr(test_case.message)));
  }
}

TEST(ParallelMtpDrafterCreateTest, FailsForMetadataThatDoesNotFitTheModel) {
  using Metadata = proto::ExecutorMetadata;
  struct Case {
    std::string name;
    std::function<void(Metadata&)> change;
    std::string message;
  };
  const auto mask_settings = [](Metadata& metadata) {
    return metadata.mutable_llm_executor_metadata()
        ->mutable_attention_mask_settings();
  };
  const int ring = kFamilyL.local_ring;
  const int width = kFamilyL.verify_width;
  const std::vector<Case> cases = {
      {.name = "no sliding window for the local mask",
       .change = [&](Metadata& metadata) {
         mask_settings(metadata)->clear_sliding_window_size();
       },
       .message = "sliding window"},
      {.name = "a sliding window of no position",
       .change = [&](Metadata& metadata) {
         mask_settings(metadata)->set_sliding_window_size(0);
       },
       .message = "sliding window size 0"},
      {.name = "a sliding window larger than the ring",
       .change = [&](Metadata& metadata) {
         mask_settings(metadata)->set_sliding_window_size(ring + 1);
       },
       .message = "sliding window size"},
      {.name = "a ring without the slack of a verify pass",
       .change = [&](Metadata& metadata) {
         mask_settings(metadata)->set_sliding_window_size(ring - width + 2);
       },
       .message = "too little slack for zero-copy rollback"},
      {.name = "a cache whose sequence axis is another one",
       .change = [](Metadata& metadata) {
         metadata.mutable_llm_executor_metadata()
             ->mutable_state_buffers(0)
             ->set_sequence_axis(1);
       },
       .message = "kv_cache_k_0"},
      {.name = "a cache without that axis",
       .change = [](Metadata& metadata) {
         metadata.mutable_llm_executor_metadata()
             ->mutable_state_buffers(0)
             ->set_sequence_axis(9);
       },
       .message = "kv_cache_k_0"},
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    Metadata metadata = FakeParallelExecutorMetadata(kFamilyL);
    test_case.change(metadata);
    SpeculativeDrafterHost host = harness->MakeHost();
    host.executor_metadata = &metadata;

    EXPECT_THAT(ParallelMtpDrafter::Create(host),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr(test_case.message)));
  }
}

TEST(ParallelMtpDrafterCreateTest, TakesARingWithExactlyTheSlackOfAVerifyPass) {
  proto::ExecutorMetadata metadata = FakeParallelExecutorMetadata(kFamilyL);
  metadata.mutable_llm_executor_metadata()
      ->mutable_attention_mask_settings()
      ->set_sliding_window_size(kFamilyL.local_ring - kFamilyL.verify_width +
                                1);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  SpeculativeDrafterHost host = harness->MakeHost();
  host.executor_metadata = &metadata;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       ParallelMtpDrafter::Create(host));

  EXPECT_EQ(drafter->geometry().sliding_window,
            kFamilyL.local_ring - kFamilyL.verify_width + 1);
}

TEST(ParallelMtpDrafterCreateTest, RingWrapGuardLeavesWrappingRoundsToDecode) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> unguarded,
                       harness->MakeDrafter());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> guarded,
                       harness->MakeDrafter({.ring_wrap_guard = true}));
  const int ring = kFamilyL.local_ring;
  const int steps = unguarded->num_draft_steps();

  for (int position = 1; position < 3 * ring; ++position) {
    const bool wraps = position % ring + kFamilyL.verify_width > ring;
    EXPECT_EQ(unguarded->MaxDraftTokensAt(position), steps) << position;
    EXPECT_EQ(guarded->MaxDraftTokensAt(position), wraps ? 0 : steps)
        << position;
  }
}

TEST(ParallelMtpDrafterCreateTest, RingWrapGuardHasNothingToGuardWithoutRing) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Harness> harness,
      Harness::Create({.family = kFamilyG, .drafter_file = kPlainDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> guarded,
                       harness->MakeDrafter({.ring_wrap_guard = true}));

  for (int position = 1; position < kFamilyG.global_context; ++position) {
    EXPECT_EQ(guarded->MaxDraftTokensAt(position), guarded->num_draft_steps());
  }
}

// Rounds.

TEST(ParallelMtpDrafterTest, ExactDrafterWithHeadIsAcceptedAcrossRingTurns) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {3, 7};
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start(prompt), IsOk());
  // The drafter copies the activations of the priming step, and nothing else.
  EXPECT_EQ(harness->copier.num_calls(), 1);
  EXPECT_EQ(harness->copier.num_entries(), 1);
  const int steps = drafter->num_draft_steps();

  int num_rounds = 0;
  while (session.HasRoomForRound()) {
    const int position = session.position();
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, session.Round());
    ++num_rounds;

    EXPECT_EQ(Size(tokens), steps + 1) << "at position " << position;
    EXPECT_EQ(drafter->last_round_stats().drafted_tokens, steps);
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, steps);
    EXPECT_EQ(drafter->last_round_stats().emitted_tokens, steps + 1);
    EXPECT_EQ(drafter->primed_position(), session.position());
    // One copy per round: the activations of the last accepted token.
    EXPECT_EQ(harness->copier.num_calls(), 1 + num_rounds);
    EXPECT_EQ(harness->copier.num_entries(), 1 + num_rounds);
  }

  // The rounds went around the local ring several times.
  EXPECT_GE(session.position(), 3 * kFamilyL.local_ring);
  EXPECT_EQ(session.context(),
            PlainDecoding(kFamilyL, prompt, session.context()));
}

TEST(ParallelMtpDrafterTest, ExactDrafterWithoutHeadIsAcceptedInPaddedPasses) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Harness> harness,
      Harness::Create({.family = kFamilyG, .drafter_file = kPlainDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {5};
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start(prompt), IsOk());
  // The verify pass has a row more than the round has tokens: a padding row,
  // which writes the cache entry of a position after the accepted ones.
  const int steps = drafter->num_draft_steps();
  ASSERT_LT(steps + 1, kFamilyG.verify_width);

  int num_rounds = 0;
  while (session.HasRoomForRound()) {
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, session.Round());
    ++num_rounds;
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, steps)
        << "in round " << num_rounds;
  }

  EXPECT_GE(num_rounds, 10);
  EXPECT_EQ(harness->copier.num_entries(), 1 + num_rounds);
  EXPECT_EQ(session.context(),
            PlainDecoding(kFamilyG, prompt, session.context()));
}

TEST(ParallelMtpDrafterTest, RejectedDraftsAreReplacedByTheBaseModelsTokens) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                       Harness::Create({.drafter_file = kPartialDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {11, 2, 9};
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start(prompt), IsOk());
  const int steps = drafter->num_draft_steps();

  std::set<int> accepted_counts;
  for (int num_rounds = 1; session.HasRoomForRound(); ++num_rounds) {
    const int position = session.position();
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, session.Round());

    // Right drafts are accepted up to the first wrong one, which shows that
    // every input of the round was right, the activations among them.
    const int accepted = PartialDrafterAccepted(position, steps);
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, accepted)
        << "at position " << position;
    EXPECT_EQ(drafter->last_round_stats().drafted_tokens, steps);
    EXPECT_EQ(Size(tokens), accepted + 1);
    accepted_counts.insert(accepted);
    // Plain steps between rounds move the positions that the drafter misses
    // to other slots.
    for (int step = 0; step < num_rounds % 5 && session.HasRoomForRound();
         ++step) {
      ASSERT_THAT(session.PlainStep(), IsOk());
    }
  }

  // Rounds accepted every number of drafts, none and all among them.
  EXPECT_THAT(accepted_counts, ElementsAre(0, 1, 2, 3, 4));
  EXPECT_GE(session.position(), 3 * kFamilyL.local_ring);
  EXPECT_EQ(session.context(),
            PlainDecoding(kFamilyL, prompt, session.context()));
}

TEST(ParallelMtpDrafterTest, TheNextRoundTakesTheActivationsOfTheLastAccepted) {
  const int steps = kFamilyL.verify_width - 1;
  // A round that accepts `accepted` drafts is followed by one whose drafts
  // are all right: its activations were those of the last accepted token.
  for (int accepted = 0; accepted <= steps; ++accepted) {
    SCOPED_TRACE(absl::StrCat("accepted ", accepted));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                         Harness::Create({.drafter_file = kPartialDrafter}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                         harness->MakeDrafter());
    // The first round starts at a position whose slot `accepted` is missed.
    int first_position = 5;
    while (PartialDrafterAccepted(first_position, steps) != accepted) {
      ++first_position;
    }
    const std::vector<int> prompt(first_position, 1);
    Session session(*harness, *drafter);
    ASSERT_THAT(session.Start(prompt), IsOk());
    ASSERT_EQ(session.position(), first_position);

    ASSERT_THAT(session.Round(), IsOk());
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, accepted);
    const int second_position = session.position();
    ASSERT_EQ(PartialDrafterAccepted(second_position, steps), steps);
    ASSERT_THAT(session.Round(), IsOk());

    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, steps);
    EXPECT_EQ(session.context(),
              PlainDecoding(kFamilyL, prompt, session.context()));
  }
}

TEST(ParallelMtpDrafterTest, DraftsFewerTokensWhenAskedTo) {
  for (const int steps : {1, 2, 3}) {
    SCOPED_TRACE(absl::StrCat(steps, " steps"));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ParallelMtpDrafter> drafter,
        harness->MakeDrafter({.requested_draft_steps = steps}));
    const std::vector<int> prompt = {4, 4};
    Session session(*harness, *drafter);
    ASSERT_THAT(session.Start(prompt), IsOk());

    for (int round = 0; round < 6; ++round) {
      ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, session.Round());
      // The unused slots are masked: the drafts of the others stay right.
      EXPECT_EQ(Size(tokens), steps + 1);
      EXPECT_EQ(drafter->last_round_stats().accepted_tokens, steps);
    }

    EXPECT_EQ(session.context(),
              PlainDecoding(kFamilyL, prompt, session.context()));
    EXPECT_EQ(drafter->timing_stats().head_runs, 6 * (steps - 1));
  }
}

TEST(ParallelMtpDrafterTest, AnotherMaskConventionLosesDraftsButNoToken) {
  using DraftVisibility = ParallelMtpMaskConvention::DraftVisibility;
  using LocalWindow = ParallelMtpMaskConvention::LocalWindow;
  // The fake drafter is exact for the default convention only.
  for (const ParallelMtpMaskConvention& convention :
       std::vector<ParallelMtpMaskConvention>{
           // A prefill pass of the base model over the slots.
           {.draft_visibility = DraftVisibility::kCausal,
            .local_window = LocalWindow::kQueryRelative},
           {.draft_visibility = DraftVisibility::kCausal},
           {.draft_visibility = DraftVisibility::kSelfOnly},
           {.local_window = LocalWindow::kQueryRelative},
           {.position_offset = 1},
           {.position_offset = -1},
       }) {
    SCOPED_TRACE(FormatParallelMtpMaskConvention(convention));
    ASSERT_NE(convention, ParallelMtpMaskConvention());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                         harness->MakeDrafter({.mask_convention = convention}));
    const std::vector<int> prompt = {3, 7};
    Session session(*harness, *drafter);
    ASSERT_THAT(session.Start(prompt), IsOk());

    int num_accepted = 0;
    for (int round = 0; round < 8; ++round) {
      ASSERT_THAT(session.Round(), IsOk());
      num_accepted += drafter->last_round_stats().accepted_tokens;
    }

    EXPECT_LT(num_accepted, 8 * drafter->num_draft_steps());
    EXPECT_EQ(session.context(),
              PlainDecoding(kFamilyL, prompt, session.context()));
  }
}

// The state of the drafter.

TEST(ParallelMtpDrafterTest, ARoundNeedsTheDrafterPrimedForItsPosition) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {3, 7};
  ASSERT_OK_AND_ASSIGN(DecodeStep first, harness->Decode(0, prompt[0]));
  ASSERT_OK_AND_ASSIGN(DecodeStep second, harness->Decode(1, prompt[1]));
  const int pending = second.next_token;
  const auto draft = [&](int position) {
    return drafter->Draft(position, pending, *harness->state,
                          /*random_state=*/nullptr,
                          /*constrained_decoder=*/nullptr, {});
  };

  // Not primed.
  EXPECT_THAT(draft(2), StatusIs(absl::StatusCode::kFailedPrecondition,
                                 HasSubstr("must be primed")));

  ASSERT_THAT(drafter->Prime(2, pending, second.outputs), IsOk());
  EXPECT_EQ(drafter->primed_position(), 2);
  // Primed for another position: refused, and still primed.
  EXPECT_THAT(draft(3), StatusIs(absl::StatusCode::kFailedPrecondition,
                                 HasSubstr("primed for position 2")));
  EXPECT_THAT(draft(1), StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(drafter->primed_position(), 2);

  // A reset forgets the priming.
  drafter->Reset();
  EXPECT_EQ(drafter->primed_position(), -1);
  EXPECT_THAT(draft(2), StatusIs(absl::StatusCode::kFailedPrecondition));

  // Priming again, twice, primes for the round.
  ASSERT_THAT(drafter->Prime(2, pending, second.outputs), IsOk());
  ASSERT_THAT(drafter->Prime(2, pending, second.outputs), IsOk());
  ASSERT_OK_AND_ASSIGN(const auto tokens, draft(2));
  ASSERT_EQ(tokens.size(), 1);
  std::vector<int> context = prompt;
  context.push_back(pending);
  context.insert(context.end(), tokens[0].begin(), tokens[0].end());
  EXPECT_EQ(context, PlainDecoding(kFamilyL, prompt, context));
  EXPECT_EQ(drafter->primed_position(), Size(context) - 1);
  EXPECT_EQ(drafter->timing_stats().primes, 3);
}

TEST(ParallelMtpDrafterTest, PrimingNeedsTheActivationsOfADecodeStep) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  ASSERT_OK_AND_ASSIGN(DecodeStep step, harness->Decode(0, 3));

  EXPECT_THAT(drafter->Prime(0, step.next_token, step.outputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(drafter->Prime(-1, step.next_token, step.outputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
  step.outputs.erase("activations");
  EXPECT_THAT(drafter->Prime(1, step.next_token, step.outputs),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("activations")));
  EXPECT_EQ(drafter->primed_position(), -1);
  EXPECT_EQ(harness->copier.num_calls(), 0);
}

TEST(ParallelMtpDrafterTest, PlainStepsBetweenRoundsPrimeTheNextRound) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {8};
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start(prompt), IsOk());

  for (int round = 0; round < 6; ++round) {
    ASSERT_THAT(session.Round(), IsOk());
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens,
              drafter->num_draft_steps());
    for (int step = 0; step < round % 3; ++step) {
      ASSERT_THAT(session.PlainStep(), IsOk());
    }
  }

  EXPECT_EQ(session.context(),
            PlainDecoding(kFamilyL, prompt, session.context()));
}

// A state that is not the compiled model executor's.
class OtherState : public StateInterface {
 public:
  int GetNumEntries() const override { return 0; }
  int GetBatchSize() const override { return 1; }
  absl::StatusOr<std::string> Serialize() const override { return ""; }
  absl::Status Load(absl::string_view) override { return absl::OkStatus(); }
  absl::Status SelectAndCopyFrom(StateInterface&, int) override {
    return absl::OkStatus();
  }
  absl::Status BroadcastAndCopyFrom(StateInterface&) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::unique_ptr<StateInterface>> DeepCopy() const override {
    return std::make_unique<OtherState>();
  }
  bool IsRewindable() const override { return true; }
  bool Contains(absl::string_view) const override { return true; }
  absl::Status Clear() override { return absl::OkStatus(); }
};

TEST(ParallelMtpDrafterTest, ARoundNeedsTheStateOfTheCompiledModelExecutor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({3, 7}), IsOk());
  OtherState other_state;

  EXPECT_THAT(drafter->Draft(session.position(), session.context().back(),
                             other_state, nullptr, nullptr, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Nothing changed: the round runs with the right state.
  EXPECT_EQ(drafter->primed_position(), session.position());
  EXPECT_THAT(session.Round(), IsOk());
}

// Sampling and lenience, which are the verifier's.

TEST(ParallelMtpDrafterTest, ASamplingVerifierNeedsTheSessionsRandomState) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({3, 7}), IsOk());
  const int position = session.position();
  ASSERT_THAT(drafter->UpdateVerifierSamplerConfig(
                  TopPSamplerParams(kFamilyL.vocab_size, /*p=*/1.0f)),
              IsOk());

  EXPECT_THAT(session.Round(/*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("random state")));

  // Refused before anything changed.
  EXPECT_EQ(drafter->primed_position(), position);
  EXPECT_EQ(drafter->timing_stats().drafter_runs, 0);
  RandomState random_state = RandomState::FromSeed(7);
  EXPECT_THAT(session.Round(&random_state), IsOk());
}

TEST(ParallelMtpDrafterTest, ASamplingVerifierEmitsItsOwnSamples) {
  // Two runs with one seed emit the same tokens; and each emits, after the
  // accepted drafts, what the base model samples.
  std::vector<std::vector<int>> contexts;
  for (int run = 0; run < 2; ++run) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                         harness->MakeDrafter());
    Session session(*harness, *drafter);
    ASSERT_THAT(session.Start({3, 7}), IsOk());
    ASSERT_THAT(drafter->UpdateVerifierSamplerConfig(
                    TopPSamplerParams(kFamilyL.vocab_size, /*p=*/1.0f)),
                IsOk());
    RandomState random_state = RandomState::FromSeed(1234);

    int num_drafted = 0;
    int num_accepted = 0;
    for (int round = 0; round < 10 && session.HasRoomForRound(); ++round) {
      ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                           session.Round(&random_state));
      num_drafted += drafter->last_round_stats().drafted_tokens;
      num_accepted += drafter->last_round_stats().accepted_tokens;
      EXPECT_EQ(Size(tokens), drafter->last_round_stats().accepted_tokens + 1);
    }
    // The base model's samples are not always its most likely tokens, which
    // are what the drafter drafts.
    EXPECT_GT(num_accepted, 0);
    EXPECT_LT(num_accepted, num_drafted);
    contexts.push_back(session.context());
  }
  EXPECT_EQ(contexts[0], contexts[1]);
  EXPECT_NE(contexts[0], PlainDecoding(kFamilyL, {3, 7}, contexts[0]));
}

TEST(ParallelMtpDrafterTest, AOneTokenNucleusEmitsTheTokensOfGreedyDecoding) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  const std::vector<int> prompt = {3, 7};
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start(prompt), IsOk());
  ASSERT_THAT(drafter->UpdateVerifierSamplerConfig(
                  TopPSamplerParams(kFamilyL.vocab_size, /*p=*/0.01f)),
              IsOk());
  RandomState random_state = RandomState::FromSeed(99);

  while (session.HasRoomForRound()) {
    ASSERT_THAT(session.Round(&random_state), IsOk());
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens,
              drafter->num_draft_steps());
  }

  EXPECT_EQ(session.context(),
            PlainDecoding(kFamilyL, prompt, session.context()));
}

TEST(ParallelMtpDrafterTest, LenienceIsAFractionAndNeedsTheRandomState) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness, Harness::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({3, 7}), IsOk());

  for (const float invalid :
       {-0.1f, 1.5f, std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity()}) {
    EXPECT_THAT(drafter->SetLenience(invalid),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  EXPECT_EQ(drafter->lenience(), 0.0f);
  ASSERT_THAT(drafter->SetLenience(0.5f), IsOk());
  EXPECT_EQ(drafter->lenience(), 0.5f);

  const int position = session.position();
  EXPECT_THAT(session.Round(/*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("random state")));
  EXPECT_EQ(drafter->primed_position(), position);
  EXPECT_EQ(drafter->timing_stats().drafter_runs, 0);
}

TEST(ParallelMtpDrafterTest, FullLenienceAcceptsEveryDraft) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                       Harness::Create({.drafter_file = kPartialDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({11, 2, 9}), IsOk());
  ASSERT_THAT(drafter->SetLenience(1.0f), IsOk());
  RandomState random_state = RandomState::FromSeed(5);
  const int steps = drafter->num_draft_steps();

  int num_lenient = 0;
  for (int round = 0; round < 8; ++round) {
    const int position = session.position();
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         session.Round(&random_state));

    // The wrong draft is accepted. The drafts after it follow it, as the base
    // model does, and so does the token after the drafts.
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, steps);
    const bool has_wrong_draft =
        PartialDrafterAccepted(position, steps) < steps;
    EXPECT_EQ(drafter->last_round_stats().lenient_accepted_tokens,
              has_wrong_draft ? 1 : 0);
    num_lenient += drafter->last_round_stats().lenient_accepted_tokens;
    const std::vector<int> before_last(session.context().begin(),
                                       session.context().end() - 1);
    EXPECT_EQ(tokens.back(), FakeParallelNextToken(kFamilyL, before_last));
  }
  EXPECT_GT(num_lenient, 0);
}

// Constraints.

// A constraint whose state is the number of tokens that it has taken. A test
// gives the mask of every state (null to allow every token), and the tokens
// that a state does not take.
class CountingConstraint : public Constraint {
 public:
  class CountState : public State {
   public:
    explicit CountState(int count) : count_(count) {}
    int count() const { return count_; }

   private:
    const int count_;
  };

  using Masks = std::function<std::unique_ptr<LogitMask>(int count)>;
  using Takes = std::function<bool(int count, int token)>;

  CountingConstraint(int vocab_size, Masks masks, Takes takes = nullptr)
      : vocab_size_(vocab_size),
        masks_(std::move(masks)),
        takes_(std::move(takes)) {}

  static int Count(const State& state) {
    return static_cast<const CountState&>(state).count();
  }

  std::unique_ptr<State> Start() const override {
    return std::make_unique<CountState>(0);
  }
  bool IsEnded(const State& state) const override { return false; }
  int GetVocabularySize() const override { return vocab_size_; }
  absl::StatusOr<std::unique_ptr<State>> ComputeNext(const State& state,
                                                     int token) const override {
    if (takes_ != nullptr && !takes_(Count(state), token)) {
      return absl::InvalidArgumentError("The constraint rejects the token.");
    }
    return std::make_unique<CountState>(Count(state) + 1);
  }
  absl::StatusOr<std::unique_ptr<LogitMask>> ComputeMask(
      const State& state) const override {
    std::unique_ptr<LogitMask> mask =
        masks_ != nullptr ? masks_(Count(state)) : nullptr;
    if (mask == nullptr) {
      return BitmapLogitMask::CreateAllAllowed(vocab_size_);
    }
    return mask;
  }

 private:
  const int vocab_size_;
  const Masks masks_;
  const Takes takes_;
};

// The logits of the fake base model for the token after `context`, under
// `mask`, and the token with the largest of them.
int MaskedBaseToken(const FakeParallelFamily& family,
                    const std::vector<int>& context, const LogitMask* mask) {
  const int vocab_size = family.vocab_size;
  const int next = FakeParallelNextToken(family, context);
  std::vector<float> logits(vocab_size, 0.0f);
  logits[next % vocab_size] = 4.0f;
  logits[(next + 1) % vocab_size] = 3.0f;
  logits[(next + 2) % vocab_size] = 2.0f;
  if (mask != nullptr) {
    EXPECT_THAT(mask->Apply(absl::MakeSpan(logits)), IsOk());
  }
  int best = 0;
  for (int token = 1; token < vocab_size; ++token) {
    if (logits[token] > logits[best]) {
      best = token;
    }
  }
  return best;
}

// A round under a constraint, right after the prompt: the state of the
// decoder is the constraint's start, the pending token takes it to state 1,
// and the mask of state 1 + s constrains draft token s.
class ConstrainedRoundTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Also called by tests that run several rounds, each after the prompt.
    session_.reset();
    drafter_.reset();
    harness_.reset();
    ASSERT_OK_AND_ASSIGN(harness_, Harness::Create({}));
    ASSERT_OK_AND_ASSIGN(drafter_, harness_->MakeDrafter());
    session_.emplace(*harness_, *drafter_);
    ASSERT_THAT(session_->Start(prompt_), IsOk());
    start_ = session_->context();
    // What plain decoding emits after the pending token.
    plain_ = FakeParallelContinuation(kFamilyL, start_, kFamilyL.verify_width);
  }

  // The unconstrained token of draft step `step`.
  int PlainToken(int step) const { return plain_[Size(start_) + step]; }

  // Runs the round with `constraint`. Returns its tokens.
  std::vector<int> Round(CountingConstraint& constraint) {
    auto decoder = ConstrainedDecoder::CreateForHost(&constraint);
    EXPECT_THAT(decoder, IsOk());
    if (!decoder.ok()) {
      return {};
    }
    auto tokens = session_->Round(/*random_state=*/nullptr, decoder->get());
    EXPECT_THAT(tokens, IsOk());
    auto state = (*decoder)->GetState(0);
    EXPECT_THAT(state, IsOk());
    decoder_count_ = state.ok() ? CountingConstraint::Count(**state) : -1;
    return tokens.ok() ? *tokens : std::vector<int>();
  }

  // The tokens of constrained plain decoding after the pending token: every
  // token is the base model's most likely one under the mask of its state.
  std::vector<int> ConstrainedDecoding(const CountingConstraint& constraint,
                                       int num_tokens) const {
    std::vector<int> context = start_;
    std::vector<int> tokens;
    for (int step = 0; step < num_tokens; ++step) {
      auto mask =
          constraint.ComputeMask(CountingConstraint::CountState(1 + step));
      EXPECT_THAT(mask, IsOk());
      tokens.push_back(MaskedBaseToken(kFamilyL, context,
                                       mask.ok() ? mask->get() : nullptr));
      context.push_back(tokens.back());
    }
    return tokens;
  }

  const SpeculativeRoundStats& stats() const {
    return drafter_->last_round_stats();
  }

  const std::vector<int> prompt_ = {3, 7};
  std::unique_ptr<Harness> harness_;
  std::unique_ptr<ParallelMtpDrafter> drafter_;
  std::optional<Session> session_;
  std::vector<int> start_;
  std::vector<int> plain_;
  // The state of the decoder after the round.
  int decoder_count_ = -1;
};

TEST_F(ConstrainedRoundTest, AConstraintThatAllowsEverythingChangesNothing) {
  CountingConstraint constraint(kFamilyL.vocab_size, /*masks=*/nullptr);
  const int steps = drafter_->num_draft_steps();

  const std::vector<int> tokens = Round(constraint);

  EXPECT_EQ(stats().drafted_tokens, steps);
  EXPECT_EQ(stats().accepted_tokens, steps);
  EXPECT_EQ(session_->context(), plain_);
  // The decoder follows the pending token and the accepted drafts; the token
  // after them is pending.
  EXPECT_EQ(decoder_count_, 1 + steps);
  EXPECT_EQ(drafter_->timing_stats().constrained_rounds, 1);
  EXPECT_EQ(drafter_->timing_stats().truncated_rounds, 0);
  EXPECT_EQ(drafter_->timing_stats().head_runs, steps - 1);
}

TEST_F(ConstrainedRoundTest, AForbiddenBestTokenIsNotDrafted) {
  // At the first step, whose token comes from the drafter's own logits, and
  // at a later one, whose token the head picks.
  for (const int step : {0, 2}) {
    SCOPED_TRACE(absl::StrCat("step ", step));
    if (step > 0) {
      SetUp();
    }
    const int forbidden = PlainToken(step);
    CountingConstraint constraint(
        kFamilyL.vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
          if (count != 1 + step) {
            return nullptr;
          }
          return BitmapLogitMask::CreateFromDisallowedTokens(
              kFamilyL.vocab_size, {forbidden});
        });

    const std::vector<int> tokens = Round(constraint);

    // The drafts before the step are those of plain decoding, and accepted.
    ASSERT_GT(Size(tokens), step);
    EXPECT_GE(stats().accepted_tokens, step);
    EXPECT_NE(tokens[step], forbidden);
    EXPECT_EQ(tokens, ConstrainedDecoding(constraint, Size(tokens)));
    EXPECT_EQ(decoder_count_, 1 + stats().accepted_tokens);
  }
}

TEST_F(ConstrainedRoundTest, AnAllowedTokenOutsideTheBestCandidatesIsDrafted) {
  // A step of the head. Its candidates without the constraint are the tokens
  // with the largest base logits, none of which is the only allowed token:
  // the mask has to apply before the candidates are selected.
  constexpr int kStep = 1;
  const int only_allowed = (PlainToken(kStep) + 13) % kFamilyL.vocab_size;
  CountingConstraint constraint(
      kFamilyL.vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
        if (count != 1 + kStep) {
          return nullptr;
        }
        return BitmapLogitMask::CreateSingleAllowedToken(kFamilyL.vocab_size,
                                                         only_allowed);
      });

  const std::vector<int> tokens = Round(constraint);

  ASSERT_GT(Size(tokens), kStep + 1);
  EXPECT_EQ(tokens[kStep], only_allowed);
  // Drafted, not corrected by the verify pass: the draft was accepted.
  EXPECT_GT(stats().accepted_tokens, kStep);
  EXPECT_EQ(tokens, ConstrainedDecoding(constraint, Size(tokens)));
}

TEST_F(ConstrainedRoundTest, ForbiddenBestCandidatesGiveWayToOthers) {
  // Every token that has a base logit at a step of the head is forbidden.
  constexpr int kStep = 1;
  const int vocab_size = kFamilyL.vocab_size;
  const int truth = PlainToken(kStep);
  const int decoy = (PlainToken(kStep - 1) + 7) % vocab_size;
  const std::vector<int> forbidden = {truth, (truth + 2) % vocab_size, decoy};
  CountingConstraint constraint(
      vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
        if (count != 1 + kStep) {
          return nullptr;
        }
        return BitmapLogitMask::CreateFromDisallowedTokens(vocab_size,
                                                           forbidden);
      });

  const std::vector<int> tokens = Round(constraint);

  // A token was drafted for every step, with other candidates at this one.
  EXPECT_EQ(stats().drafted_tokens, drafter_->num_draft_steps());
  EXPECT_EQ(drafter_->timing_stats().truncated_rounds, 0);
  ASSERT_GT(Size(tokens), kStep);
  EXPECT_THAT(forbidden, Not(testing::Contains(tokens[kStep])));
  EXPECT_EQ(tokens, ConstrainedDecoding(constraint, Size(tokens)));
}

TEST_F(ConstrainedRoundTest, AStepWithoutAnAllowedTokenEndsTheDraft) {
  constexpr int kStep = 2;
  CountingConstraint constraint(
      kFamilyL.vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
        if (count != 1 + kStep) {
          return nullptr;
        }
        return BitmapLogitMask::CreateAllDisallowed(kFamilyL.vocab_size);
      });

  const std::vector<int> tokens = Round(constraint);

  // The drafts before the step are verified; none is drafted from it on.
  EXPECT_EQ(stats().drafted_tokens, kStep);
  EXPECT_EQ(stats().accepted_tokens, kStep);
  EXPECT_EQ(drafter_->timing_stats().truncated_rounds, 1);
  ASSERT_EQ(Size(tokens), kStep + 1);
  EXPECT_EQ(tokens[0], PlainToken(0));
  EXPECT_EQ(tokens[1], PlainToken(1));
  EXPECT_EQ(decoder_count_, 1 + kStep);
}

TEST_F(ConstrainedRoundTest, ATokenThatTheConstraintDoesNotTakeEndsTheDraft) {
  constexpr int kStep = 2;
  // The masks allow every token, but the state of the step takes none.
  CountingConstraint constraint(
      kFamilyL.vocab_size, /*masks=*/nullptr,
      [&](int count, int token) { return count != 1 + kStep; });

  const std::vector<int> tokens = Round(constraint);

  EXPECT_EQ(stats().drafted_tokens, kStep);
  EXPECT_EQ(stats().accepted_tokens, kStep);
  EXPECT_EQ(drafter_->timing_stats().truncated_rounds, 1);
  // The token after the drafts is the base model's, as in every round.
  EXPECT_THAT(tokens, ElementsAre(PlainToken(0), PlainToken(1), PlainToken(2)));
  EXPECT_EQ(decoder_count_, 1 + kStep);
}

TEST_F(ConstrainedRoundTest, ABiasingMaskChangesTheDraftedToken) {
  for (const int step : {0, 2}) {
    SCOPED_TRACE(absl::StrCat("step ", step));
    if (step > 0) {
      SetUp();
    }
    const int favoured = (PlainToken(step) + 13) % kFamilyL.vocab_size;
    CountingConstraint constraint(
        kFamilyL.vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
          if (count != 1 + step) {
            return nullptr;
          }
          const std::vector<std::pair<int, float>> biases = {{favoured, 10.0f}};
          return SparseLogitMask::CreateBiases(biases);
        });

    const std::vector<int> tokens = Round(constraint);

    ASSERT_GT(Size(tokens), step + 1);
    EXPECT_EQ(tokens[step], favoured);
    EXPECT_GT(stats().accepted_tokens, step);
    EXPECT_EQ(tokens, ConstrainedDecoding(constraint, Size(tokens)));
  }
}

TEST_F(ConstrainedRoundTest, AConstrainedRoundWithoutHeadDraftsUnderTheMasks) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Harness> harness,
      Harness::Create({.family = kFamilyG, .drafter_file = kPlainDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({5}), IsOk());
  const std::vector<int> start = session.context();
  const std::vector<int> plain =
      FakeParallelContinuation(kFamilyG, start, kFamilyG.verify_width);
  // The second draft token of plain decoding is forbidden.
  const int forbidden = plain[Size(start) + 1];
  CountingConstraint constraint(
      kFamilyG.vocab_size, [&](int count) -> std::unique_ptr<LogitMask> {
        if (count != 2) {
          return nullptr;
        }
        return BitmapLogitMask::CreateFromDisallowedTokens(kFamilyG.vocab_size,
                                                           {forbidden});
      });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstrainedDecoder> decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));

  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                       session.Round(/*random_state=*/nullptr, decoder.get()));

  // The token of the second slot is the best allowed one, which the verify
  // pass samples under the same mask.
  ASSERT_GE(Size(tokens), 3);
  EXPECT_EQ(tokens[0], plain[Size(start)]);
  EXPECT_EQ(tokens[1], (forbidden + 1) % kFamilyG.vocab_size);
  EXPECT_GE(drafter->last_round_stats().accepted_tokens, 2);
  EXPECT_EQ(drafter->timing_stats().constrained_rounds, 1);
}

// Statistics.

TEST(ParallelMtpDrafterTest, CountsWhatItsRoundsDid) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                       Harness::Create({.drafter_file = kPartialDrafter}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                       harness->MakeDrafter());
  Session session(*harness, *drafter);
  ASSERT_THAT(session.Start({11, 2, 9}), IsOk());
  const int steps = drafter->num_draft_steps();

  constexpr int kRounds = 5;
  std::vector<int> accepted_per_round;
  std::vector<int64_t> accepted_by_position(steps, 0);
  int num_accepted = 0;
  for (int round = 0; round < kRounds; ++round) {
    const int accepted = PartialDrafterAccepted(session.position(), steps);
    ASSERT_THAT(session.Round(), IsOk());
    accepted_per_round.push_back(accepted);
    num_accepted += accepted;
    for (int k = 0; k < accepted; ++k) {
      ++accepted_by_position[k];
    }
    ASSERT_THAT(session.PlainStep(), IsOk());
  }

  const ParallelMtpDrafter::TimingStats& stats = drafter->timing_stats();
  EXPECT_EQ(stats.rounds, kRounds);
  EXPECT_EQ(stats.drafted_tokens, kRounds * steps);
  EXPECT_EQ(stats.accepted_tokens, num_accepted);
  EXPECT_EQ(stats.emitted_tokens, num_accepted + kRounds);
  EXPECT_EQ(stats.accepted_per_round, accepted_per_round);
  EXPECT_EQ(stats.accepted_by_position, accepted_by_position);
  EXPECT_THAT(stats.drafted_by_position, Each(kRounds));
  EXPECT_EQ(stats.drafter_runs, kRounds);
  // The head runs once per draft token after the first.
  EXPECT_EQ(stats.head_runs, kRounds * (steps - 1));
  // Off the device, the host selects the head's candidates.
  EXPECT_EQ(stats.host_topk_rounds, kRounds);
  EXPECT_EQ(stats.device_topk_rounds, 0);
  EXPECT_EQ(stats.constrained_rounds, 0);
  EXPECT_EQ(stats.truncated_rounds, 0);
  // The start and the plain step after every round.
  EXPECT_EQ(stats.primes, 1 + kRounds);
  EXPECT_THAT(stats.verify_time, Gt(absl::ZeroDuration()));
  EXPECT_THAT(stats.drafter_time, Gt(absl::ZeroDuration()));
  EXPECT_THAT(drafter->last_round_stats().drafting_time,
              Gt(absl::ZeroDuration()));
  EXPECT_THAT(drafter->last_round_stats().verify_time,
              Gt(absl::ZeroDuration()));
}

// The bytes of the model `model_buffer` with external buffer groups of the
// names `groups`: a model that says that weights of it are in sections of the
// model file.
std::string WithExternalBufferGroups(absl::string_view model_buffer,
                                     const std::vector<std::string>& groups) {
  const std::unique_ptr<tflite::ModelT> model =
      tflite::UnPackModel(model_buffer.data());
  for (const std::string& group : groups) {
    auto external_group = std::make_unique<tflite::ExternalBufferGroupT>();
    external_group->name = group;
    model->external_buffer_groups.push_back(std::move(external_group));
  }
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// The resources of a model file whose drafter model is `drafter_bytes` and
// which is the file of `inner` otherwise, without weight sections. Records the
// model types whose weights are asked for, in the order of the calls.
class WeightRecordingResources : public ModelResources {
 public:
  WeightRecordingResources(ModelResources& inner, std::string drafter_bytes)
      : inner_(inner), drafter_bytes_(std::move(drafter_bytes)) {}

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return inner_.HasTFLiteModel(model_type);
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return inner_.GetTFLiteModel(model_type);
  }

  using ModelResources::GetTFLiteModelBuffer;
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) {
      return absl::string_view(drafter_bytes_);
    }
    return inner_.GetTFLiteModelBuffer(model_type);
  }

  using ModelResources::GetWeightsSectionOffset;
  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      absl::string_view model_type_str) override {
    section_queries_.emplace_back(model_type_str);
    return absl::NotFoundError("The model file has no weight sections.");
  }

  using ModelResources::GetWeightInMemoryMap;
  const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
  GetWeightInMemoryMap(absl::string_view model_type_str) const override {
    in_memory_queries_.emplace_back(model_type_str);
    return nullptr;
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return inner_.GetTokenizer();
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return inner_.GetLlmMetadata();
  }
  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return inner_.GetExecutorMetadata();
  }

  // The model types whose weight sections were asked for.
  const std::vector<std::string>& section_queries() const {
    return section_queries_;
  }
  // The model types whose in-memory weights were asked for.
  const std::vector<std::string>& in_memory_queries() const {
    return in_memory_queries_;
  }

 private:
  ModelResources& inner_;
  const std::string drafter_bytes_;
  std::vector<std::string> section_queries_;
  mutable std::vector<std::string> in_memory_queries_;
};

// `host` with `resources` in place of its own.
SpeculativeDrafterHost HostWithResources(const SpeculativeDrafterHost& host,
                                         ModelResources& resources) {
  return SpeculativeDrafterHost{
      .env = host.env,
      .resources = resources,
      .executor_settings = host.executor_settings,
      .base_model = host.base_model,
      .embedding_lookup = host.embedding_lookup,
      .per_layer_embedding_lookup = host.per_layer_embedding_lookup,
      .executor_metadata = host.executor_metadata,
      .state = host.state,
      .make_verify_pass_runner = host.make_verify_pass_runner,
      .copier = host.copier,
  };
}

// The drafter gets its weights the way every model of the file does: each of
// the models that it compiles from the drafter model asks the resources for
// the weights of the drafter's model type, once for each external buffer
// group that the model names, and for no other model's. So a drafter whose
// weights are kept outside of its model, in a section of the model file, needs
// nothing more to find them.
TEST(ParallelMtpDrafterCreateTest, AsksForTheWeightsOfTheDrafterModelOnly) {
  struct Case {
    Harness::Config config;
    // The models that the drafter compiles: the drafter, and its head if it
    // has one.
    int compiled_models = 0;
  };
  const std::vector<Case> cases = {
      {.config = {}, .compiled_models = 2},
      {.config = {.family = kFamilyG, .drafter_file = kPlainDrafter},
       .compiled_models = 1},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.config.drafter_file);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Harness> harness,
                         Harness::Create(test_case.config));
    ASSERT_OK_AND_ASSIGN(const absl::string_view drafter_bytes,
                         harness->resources->GetTFLiteModelBuffer(
                             proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
    const std::vector<std::string> queries(
        static_cast<size_t>(test_case.compiled_models), "tf_lite_mtp_drafter");
    {
      WeightRecordingResources resources(
          *harness->resources,
          WithExternalBufferGroups(drafter_bytes,
                                   {std::string(kModelWeightGroupName)}));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<ParallelMtpDrafter> drafter,
                           ParallelMtpDrafter::Create(HostWithResources(
                               harness->MakeHost(), resources)));
      EXPECT_EQ(drafter->has_markov_head(), test_case.compiled_models == 2);
      EXPECT_EQ(resources.section_queries(), queries);
      EXPECT_EQ(resources.in_memory_queries(), queries);
    }
    {
      // A model that keeps its weights names no group and asks for no section.
      WeightRecordingResources resources(
          *harness->resources, WithExternalBufferGroups(drafter_bytes, {}));
      ASSERT_OK(ParallelMtpDrafter::Create(
          HostWithResources(harness->MakeHost(), resources)));
      EXPECT_THAT(resources.section_queries(), IsEmpty());
      EXPECT_EQ(resources.in_memory_queries(), queries);
    }
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
