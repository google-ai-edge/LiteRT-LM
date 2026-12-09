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

// Parity tests verifying that standalone Gemma 4 GGUF SentencePiece synthesis
// and caching produce identical token IDs, decoded text, and token lookups to
// the reference Hugging Face JSON tokenizer.
//
// Pass `--real_gguf_path=/path/to/gemma-4.gguf` locally to run exhaustive
// 262k-vocab single-token + multilingual/code/emoji/whitespace parity and
// standalone load-time measurements against a real Gemma 4 GGUF checkpoint.

#include <cstddef>
#include <filesystem>  // NOLINT: Required to verify cache file creation.
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "tensor/models/common/gguf_metadata.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/tensor_api/tensor_api_model_resources.h"
#include "runtime/executor/tensor_api/test_util.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

ABSL_FLAG(std::string, real_gguf_path, "",
          "Optional local Gemma 4 .gguf path for exhaustive 262k parity and "
          "standalone load timing verification.");

namespace litert::lm {
namespace {

namespace tensor_api = ::litert::tensor::models::common;
using ::litert::lm::tensor_api_testing::MakeSyntheticGemma4BpeGguf;
using ::litert::lm::tensor_api_testing::MakeTempDir;
using ::litert::lm::tensor_api_testing::WriteFile;
using ::testing::status::StatusIs;

std::vector<std::string> BuildParityCorpus() {
  std::vector<std::string> corpus = {
      "",
      " ",
      "  ",
      "   ",
      "Hello, world!",
      "What is the capital of France?",
      "The capital of France is **Paris**.",
      "It's a test \xe2\x80\x94 don't stop; wait... really?! (100% @#$%^&*)",
      "   hello   world   ",
      "\n\n\n\t\t\t\r\n  x\r\ny",
      " \n \t \r \n\t \t\n  ",
      "<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n",
      "<|turn>system\n<|think|>\nBe brief.<turn|>\n"
      "<|turn>model\n<|channel>thought\nThinking...<channel|>Paris."
      "<turn|><eos>",
      "<pad><bos><eos><unk><mask><|tool><tool|><|tool_call><tool_call|>"
      "<|tool_response><tool_response|><|\"|><|image><|audio><|image|>"
      "<|audio|><image|><audio|><|video|>",
      "prefix<|turn>middle<turn|>suffix",
      "<|turn><|turn><turn|><turn|><|think|><|think|>",
      "a<|image>b<image|>c<|image|>d<|audio>e<audio|>f<|audio|>g",
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>",
      "<|tool_response>response:get_weather{temp:20}<tool_response|>",
      // Multilingual scripts: Japanese, Chinese, Korean, Russian, Arabic,
      // Hebrew, Hindi, Thai, Greek, Vietnamese, European accents, Georgian.
      "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xae\xe3\x83\x86\xe3\x82\xb9"
      "\xe3\x83\x88\xe3\x80\x82\xe6\xbc\xa2\xe5\xad\x97\xe3\x81\xa8\xe3\x81\xb2"
      "\xe3\x82\x89\xe3\x81\x8c\xe3\x81\xaa\xe3\x81\xa8\xe3\x82\xab\xe3\x82\xbf"
      "\xe3\x82\xab\xe3\x83\x8a\xe3\x80\x82",
      "\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95\xef\xbc\x9a\xe4\xbd\xa0"
      "\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81",
      "\xed\x95\x9c\xea\xb5\xad\xec\x96\xb4 \xed\x85\x8c\xec\x8a\xa4"
      "\xed\x8a\xb8\xec\x9e\x85\xeb\x8b\x88\xeb\x8b\xa4.",
      "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82, \xd0\xbc\xd0\xb8\xd1"
      "\x80! \xd0\x9f\xd1\x80\xd0\xbe\xd0\xb2\xd0\xb5\xd1\x80\xd0\xba\xd0\xb0.",
      "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 \xd8\xa8\xd8\xa7\xd9\x84\xd8"
      "\xb9\xd8\xa7\xd9\x84\xd9\x85!",
      "\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d \xd7\xa2\xd7\x95\xd7\x9c\xd7\x9d!",
      "\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87"
      " \xe0\xa4\xa6\xe0\xa5\x81\xe0\xa4\xa8\xe0\xa4\xbf\xe0\xa4\xaf\xe0\xa4"
      "\xbe!",
      "\xe0\xb8\xaa\xe0\xb8\xa7\xe0\xb8\xb1\xe0\xb8\xaa\xe0\xb8\x94\xe0\xb8\xb5"
      "\xe0\xb8\x8a\xe0\xb8\xb2\xe0\xb8\xa7\xe0\xb9\x82\xe0\xb8\xa5\xe0\xb8"
      "\x81",
      "\xce\x95\xce\xbb\xce\xbb\xce\xb7\xce\xbd\xce\xb9\xce\xba\xce\xac, "
      "Ti\xe1\xba\xbfng Vi\xe1\xbb\x87t, caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 "
      "na\xc3\xafve \xc3\xbc"
      "ber Stra\xc3\x9f"
      "e",
      "\xe1\x83\x92\xe1\x83\x90\xe1\x83\x9b\xe1\x83\x90\xe1\x83\xa0\xe1\x83\xaf"
      "\xe1\x83\x9d\xe1\x83\x91\xe1\x83\x90",
      // Code, markup, JSON, SQL, regex, URLs.
      "def fib(n: int) -> int:\n"
      "    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
      "template <typename T>\n"
      "absl::StatusOr<std::vector<T>> Foo(const T& x) { return {{x}}; }\n",
      "{\"key\": [1, 2.5, -3e-4, true, false, null, \"a\\nb\\tc\"]}",
      "SELECT a.id, COUNT(*) FROM tbl AS a WHERE a.x >= 10 GROUP BY 1;",
      "<table><tr><td>hello</td><th>world</th></tr></table>",
      "https://example.com/a/b?c=1&d=2#frag /usr/local/bin/foo_bar-baz.cc",
      "```python\nprint('hello\\nworld')\n```\n",
      // Literal special-looking normal tokens & byte/space markers.
      "literal <0x00> <0x41> <0xFF> <unused0> <unused6226> [multimodal] <u0>",
      "literal \xe2\x96\x81 space marker and \xe2\x96\x81\xe2\x96\x81 double",
      // Emoji, ZWJ family, flags, skin tone, math, astral planes.
      "Hello \xf0\x9f\x8c\x8d\xf0\x9f\x9a\x80\xf0\x9f\x94\xa5"
      "\xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d"
      "\xf0\x9f\x91\xa7\xe2\x80\x8d\xf0\x9f\x91\xa6\xf0\x9f\x87\xba"
      "\xf0\x9f\x87\xb8\xf0\x9f\x91\x8b\xf0\x9f\x8f\xbd!",
      "Math: \xe2\x88\x80x\xe2\x88\x88\xe2\x84\x9d, x\xc2\xb2 \xe2\x89\xa5 0; "
      "\xf0\x90\x8c\x80\xf0\x90\x8c\x81\xf0\x90\x8c\x82 \xf0\x9d\x84\x9e "
      "\xf0\xa0\x80\x80",
      // Control characters and Unicode spaces / zero-width chars.
      "\x01\x02\x03\x07\x08\x0b\x0c\x0e\x1b\x1f\x7f",
      "a\xc2\xa0"
      "b\xe2\x80\x8b"
      "c\xe2\x80\x8d"
      "d\xe3\x80\x80"
      "e",
  };
  // Homogeneous repeat boundary lengths across space, newline, and tab runs
  // (including lengths around Gemma 4's max repeat run of 31 and beyond).
  for (const int len : {1, 2, 3, 4, 5, 7, 8, 15, 16, 30, 31, 32, 33, 48, 64}) {
    corpus.push_back(std::string(len, ' '));
    corpus.push_back(std::string(len, ' ') + "the");
    corpus.push_back("a" + std::string(len, ' ') + "t");
    corpus.push_back(std::string(len, '\n'));
    corpus.push_back(std::string(len, '\t'));
  }
  return corpus;
}

void ExpectFullParity(Tokenizer& spm, Tokenizer& hf,
                      const std::vector<std::string>& corpus,
                      bool check_all_single_tokens) {
  ASSERT_EQ(spm.GetVocabSize(), hf.GetVocabSize());
  for (size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(const std::vector<int> spm_ids,
                         spm.TextToTokenIds(corpus[i]));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> hf_ids,
                         hf.TextToTokenIds(corpus[i]));
    EXPECT_EQ(spm_ids, hf_ids) << "Encode mismatch on corpus[" << i << "]";
    ASSERT_OK_AND_ASSIGN(const std::string spm_dec,
                         spm.TokenIdsToText(spm_ids));
    std::string hf_dec;
    if (!hf_ids.empty()) {
      ASSERT_OK_AND_ASSIGN(hf_dec, hf.TokenIdsToText(hf_ids));
    }
    EXPECT_EQ(spm_dec, hf_dec) << "Decode mismatch on corpus[" << i << "]";
  }

  if (check_all_single_tokens) {
    const int vocab_size = hf.GetVocabSize();
    const std::vector<std::string> hf_tokens = hf.GetTokens();
    const std::vector<std::string> spm_tokens = spm.GetTokens();
    ASSERT_EQ(static_cast<int>(hf_tokens.size()), vocab_size);
    ASSERT_EQ(static_cast<int>(spm_tokens.size()), vocab_size);
    for (int id = 0; id < vocab_size; ++id) {
      EXPECT_EQ(spm_tokens[id], hf_tokens[id]) << "Piece mismatch at id " << id;
      const int one_id[1] = {id};
      ASSERT_OK_AND_ASSIGN(const std::string spm_dec,
                           spm.TokenIdsToText(one_id));
      ASSERT_OK_AND_ASSIGN(const std::string hf_dec, hf.TokenIdsToText(one_id));
      ASSERT_EQ(spm_dec, hf_dec) << "Single-token decode mismatch at id " << id;
      // SentencePieceTokenizer::TokenToId returns NotFoundError for `<unk>`
      // (matching `.litertlm` behavior); every other token matches HF exact ID.
      if (hf_tokens[id] == "<unk>") {
        EXPECT_THAT(spm.TokenToId(hf_tokens[id]),
                    StatusIs(absl::StatusCode::kNotFound));
      } else {
        ASSERT_OK_AND_ASSIGN(const int spm_id, spm.TokenToId(hf_tokens[id]));
        ASSERT_OK_AND_ASSIGN(const int hf_id, hf.TokenToId(hf_tokens[id]));
        ASSERT_EQ(spm_id, hf_id) << "TokenToId mismatch at id " << id;
      }
    }
  }
}

TEST(Gemma4TokenizerParityTest,
     SyntheticGemma4FullByteFallbackAndRepeatParity) {
  const std::string dir = MakeTempDir("gemma4_synth_parity");
  WriteFile(dir, "gemma4.gguf", MakeSyntheticGemma4BpeGguf());
  const std::string gguf_path = absl::StrCat(dir, "/gemma4.gguf");
  const std::string cache_path = absl::StrCat(dir, "/gemma4.spm.cache");

  ASSERT_OK_AND_ASSIGN(
      const std::string hf_json,
      tensor_api::SynthesizeHfTokenizerJsonFromGguf(gguf_path));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> hf_tok,
      litert::support::HuggingFaceTokenizer::CreateFromJson(hf_json));

  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> cold_res,
                       TensorApiModelResources::Create(assets));
  cold_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> cold_spm,
                       cold_res->GetTokenizer());
  EXPECT_EQ(cold_spm->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);

  const std::vector<std::string> corpus = BuildParityCorpus();
  ASSERT_NO_FATAL_FAILURE(ExpectFullParity(*cold_spm, *hf_tok, corpus,
                                           /*check_all_single_tokens=*/true));

  // Warm load from `.spm.cache` must match identically.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> warm_res,
                       TensorApiModelResources::Create(assets));
  warm_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> warm_spm,
                       warm_res->GetTokenizer());
  EXPECT_EQ(warm_spm->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  ASSERT_NO_FATAL_FAILURE(ExpectFullParity(*warm_spm, *hf_tok, corpus,
                                           /*check_all_single_tokens=*/true));

  // Pointing the cache path at a directory must not fail or abort with an
  // unbounded allocation; it ignores the invalid cache path and still returns a
  // working SentencePiece tokenizer.
  const std::string bad_cache_dir = MakeTempDir("gemma4_cache_is_dir");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> dir_cache_res,
                       TensorApiModelResources::Create(assets));
  dir_cache_res->SetTokenizerCachePath(bad_cache_dir);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> dir_cache_tok,
                       dir_cache_res->GetTokenizer());
  ASSERT_NO_FATAL_FAILURE(ExpectFullParity(*dir_cache_tok, *hf_tok, corpus,
                                           /*check_all_single_tokens=*/false));
}

TEST(Gemma4TokenizerParityTest,
     EnginePopulatesSidecarTokenizerCacheNextToGguf) {
  const std::string dir = MakeTempDir("gemma4_engine_sidecar_cache");
  constexpr absl::string_view kTinyGemma4Config = R"({
    "model_type": "gemma4", "vocab_size": 335, "hidden_size": 32,
    "intermediate_size": 64, "num_hidden_layers": 4,
    "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 16, "global_head_dim": 32, "sliding_window": 16,
    "num_kv_shared_layers": 2, "vocab_size_per_layer_input": 335,
    "hidden_size_per_layer_input": 16, "use_double_wide_mlp": true,
    "layer_types": ["sliding_attention", "full_attention",
                    "sliding_attention", "full_attention"]
  })";
  WriteFile(dir, "gemma4_tiny.gguf",
            MakeSyntheticGemma4BpeGguf(kTinyGemma4Config));
  const std::string gguf_path = absl::StrCat(dir, "/gemma4_tiny.gguf");

  auto make_engine = [&]() -> absl::StatusOr<std::unique_ptr<Engine>> {
    ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                          ModelAssets::Create(gguf_path));
    model_assets.SetFakeWeightsMode(
        FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
    ABSL_ASSIGN_OR_RETURN(const Backend backend,
                          GetBackendFromString("tensor_api_cpu"));
    ABSL_ASSIGN_OR_RETURN(
        EngineSettings engine_settings,
        EngineSettings::CreateDefault(std::move(model_assets), backend));
    LlmExecutorSettings& exec =
        engine_settings.GetMutableMainExecutorSettings();
    exec.SetMaxNumTokens(64);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    exec.SetBackendConfig(cpu_config);
    return EngineFactory::CreateDefault(std::move(engine_settings));
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> cold_engine, make_engine());
  EXPECT_NE(cold_engine, nullptr);

  // Verify `TensorApiModelResources` wrote `<gguf_path>.spm.cache` next to the
  // GGUF file without requiring core `EngineAdvancedImpl` wiring.
  const std::string expected_spm_cache = absl::StrCat(gguf_path, ".spm.cache");
  ASSERT_TRUE(std::filesystem::exists(expected_spm_cache));
  EXPECT_GT(std::filesystem::file_size(expected_spm_cache), 40u);

  // Warm creation reuses the cached SentencePiece tokenizer.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> warm_engine, make_engine());
  EXPECT_NE(warm_engine, nullptr);
}

TEST(Gemma4TokenizerParityTest, OptionalRealGgufExhaustiveParity) {
  const std::string gguf_path = absl::GetFlag(FLAGS_real_gguf_path);
  if (gguf_path.empty()) {
    GTEST_SKIP() << "Pass --real_gguf_path=<path> to run exhaustive 262k "
                    "parity verification.";
  }

  const absl::Time t0 = absl::Now();
  ASSERT_OK_AND_ASSIGN(
      const std::string spm_proto,
      tensor_api::SynthesizeSentencePieceModelFromGguf(gguf_path));
  const absl::Time t1 = absl::Now();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> spm_tok,
      litert::support::SentencePieceTokenizer::CreateFromBuffer(spm_proto));
  const absl::Time t2 = absl::Now();
  ASSERT_OK_AND_ASSIGN(
      const std::string hf_json,
      tensor_api::SynthesizeHfTokenizerJsonFromGguf(gguf_path));
  const absl::Time t3 = absl::Now();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> hf_tok,
      litert::support::HuggingFaceTokenizer::CreateFromJson(hf_json));
  const absl::Time t4 = absl::Now();

  ABSL_LOG(INFO) << "Real GGUF standalone tokenizer timings (" << gguf_path
                 << "): spm_synth=" << absl::ToDoubleMilliseconds(t1 - t0)
                 << " ms, spm_load=" << absl::ToDoubleMilliseconds(t2 - t1)
                 << " ms, spm_proto_bytes=" << spm_proto.size()
                 << ", hf_synth=" << absl::ToDoubleMilliseconds(t3 - t2)
                 << " ms, hf_load=" << absl::ToDoubleMilliseconds(t4 - t3)
                 << " ms, vocab_size=" << hf_tok->GetVocabSize();

  const std::vector<std::string> corpus = BuildParityCorpus();
  ASSERT_NO_FATAL_FAILURE(ExpectFullParity(*spm_tok, *hf_tok, corpus,
                                           /*check_all_single_tokens=*/true));

  // Also test multi-token byte-fallback decode sequences (valid UTF-8 split
  // across byte tokens, lone invalid bytes, and special + normal mixes).
  ASSERT_OK_AND_ASSIGN(const int b_f0, hf_tok->TokenToId("<0xF0>"));
  ASSERT_OK_AND_ASSIGN(const int b_9f, hf_tok->TokenToId("<0x9F>"));
  ASSERT_OK_AND_ASSIGN(const int b_9a, hf_tok->TokenToId("<0x9A>"));
  ASSERT_OK_AND_ASSIGN(const int b_80, hf_tok->TokenToId("<0x80>"));
  ASSERT_OK_AND_ASSIGN(const int bos, hf_tok->TokenToId("<bos>"));
  ASSERT_OK_AND_ASSIGN(const int eos, hf_tok->TokenToId("<eos>"));
  ASSERT_OK_AND_ASSIGN(const int unk, hf_tok->TokenToId("<unk>"));
  const std::vector<std::vector<int>> decode_seqs = {
      {b_f0, b_9f, b_9a, b_80},  // Rocket emoji via 4 byte tokens
      {bos, b_f0, b_9f, b_9a, b_80, eos},
      {b_80},              // Lone continuation byte -> U+FFFD
      {b_f0, b_80, b_80},  // Invalid UTF-8 bytes
      {bos, unk, eos},     // `<unk>` surface parity
  };
  for (const std::vector<int>& seq : decode_seqs) {
    ASSERT_OK_AND_ASSIGN(const std::string spm_dec,
                         spm_tok->TokenIdsToText(seq));
    ASSERT_OK_AND_ASSIGN(const std::string hf_dec, hf_tok->TokenIdsToText(seq));
    EXPECT_EQ(spm_dec, hf_dec);
  }

  // Exhaustive encode parity across every single vocab piece's decoded text
  // (262k strings, including every demoted UNUSED piece and partial parent),
  // plus adversarial combinations of unmergeable tokens and whitespace.
  const std::vector<std::string> all_pieces = hf_tok->GetTokens();
  int mismatches = 0;
  for (size_t id = 0; id < all_pieces.size(); ++id) {
    if (all_pieces[id] == "<unk>") continue;
    const int one_id[1] = {static_cast<int>(id)};
    ASSERT_OK_AND_ASSIGN(const std::string text,
                         hf_tok->TokenIdsToText(one_id));
    if (text.empty()) continue;
    ASSERT_OK_AND_ASSIGN(const std::vector<int> spm_ids,
                         spm_tok->TextToTokenIds(text));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> hf_ids,
                         hf_tok->TextToTokenIds(text));
    if (spm_ids != hf_ids) {
      ++mismatches;
      if (mismatches <= 10) {
        ADD_FAILURE() << "Vocab encode mismatch at id=" << id
                      << " piece=" << all_pieces[id]
                      << " spm_len=" << spm_ids.size()
                      << " hf_len=" << hf_ids.size();
      }
    }
  }
  EXPECT_EQ(mismatches, 0);

  const std::vector<std::string> adversarial = {
      "AWSJavaScript",
      " AWSJavaScript",
      "AWSJavaScriptSDK",
      " AWSJavaScriptSDK",
      "PQAry",
      " PQAry",
      "  PQAry",
      "PQAry PQAry",
      "angoloRad",
      " angoloRad",
      "  angoloRad",
      "rightsquig",
      "rightsquigarrow",
      " StarSXmlClass",
      "MDEwOlJlcG",
      "arantadhatu arantadhatu",
  };
  ExpectFullParity(*spm_tok, *hf_tok, adversarial,
                   /*check_all_single_tokens=*/false);
}

}  // namespace
}  // namespace litert::lm
