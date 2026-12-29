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

#include "runtime/executor/tensor_api/tensor_api_model_resources.h"

#include <filesystem>  // NOLINT: Required for cache file assertions.
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/gguf_metadata.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/tensor_api/test_util.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using ::litert::lm::tensor_api_testing::MakeMinimalGgufHeader;
using ::litert::lm::tensor_api_testing::MakeMinimalGgufHeaderWithArrays;
using ::litert::lm::tensor_api_testing::MakeSyntheticGemma4BpeGguf;
using ::litert::lm::tensor_api_testing::MakeTempDir;
using ::litert::lm::tensor_api_testing::WordLevelTokenizerJson;
using ::litert::lm::tensor_api_testing::WriteFile;
using ::testing::ElementsAre;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

absl::StatusOr<std::unique_ptr<TensorApiModelResources>> CreateResources(
    absl::string_view path) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets assets, ModelAssets::Create(path));
  return TensorApiModelResources::Create(assets);
}

TEST(TensorApiModelResourcesTest, RegistersGgufByExtensionAndMagicBytesOnly) {
  const ModelResourcesRegistry& registry = ModelResourcesRegistry::Instance();
  EXPECT_TRUE(registry.IsRegistered(".gguf"));
  EXPECT_FALSE(registry.IsRegistered("tensor_api"));

  const std::string dir = MakeTempDir("registry_match");
  ASSERT_OK_AND_ASSIGN(const ModelAssets dir_assets, ModelAssets::Create(dir));
  EXPECT_FALSE(registry.CanLoad(dir_assets));

  WriteFile(dir, "notes.txt", "not a gguf");
  ASSERT_OK_AND_ASSIGN(const ModelAssets non_gguf_assets,
                       ModelAssets::Create(absl::StrCat(dir, "/notes.txt")));
  EXPECT_FALSE(registry.CanLoad(non_gguf_assets));

  ASSERT_OK_AND_ASSIGN(const ModelAssets gguf_ext_assets,
                       ModelAssets::Create(absl::StrCat(dir, "/MODEL.GGUF")));
  EXPECT_TRUE(registry.CanLoad(gguf_ext_assets));

  const std::string gguf_bytes = MakeMinimalGgufHeader(
      {{"general.architecture", "qwen35"}}, {{"qwen35.context_length", 256}});
  WriteFile(dir, "magic_only.bin", gguf_bytes);
  const std::string magic_path = absl::StrCat(dir, "/magic_only.bin");
  ASSERT_OK_AND_ASSIGN(ScopedFile scoped_file, ScopedFile::Open(magic_path));
  auto shared_scoped = std::make_shared<ScopedFile>(std::move(scoped_file));
  ASSERT_OK_AND_ASSIGN(const ModelAssets scoped_assets,
                       ModelAssets::Create(shared_scoped));
  EXPECT_TRUE(registry.CanLoad(scoped_assets));

  ASSERT_OK_AND_ASSIGN(const ModelAssets magic_file_and_path_assets,
                       ModelAssets::Create(shared_scoped, magic_path));
  EXPECT_TRUE(registry.CanLoad(magic_file_and_path_assets));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> created,
                       registry.Create(magic_file_and_path_assets));
  auto* gguf_resources = dynamic_cast<TensorApiModelResources*>(created.get());
  ASSERT_NE(gguf_resources, nullptr);
  EXPECT_EQ(gguf_resources->gguf_path(), magic_path);
  EXPECT_EQ(gguf_resources->model_type(), "qwen3_5");
}

TEST(TensorApiModelResourcesTest, LoadsStandaloneGgufMetadataAndTokenizer) {
  const std::string dir = MakeTempDir("standalone_gguf");
  const std::string gguf_bytes = MakeMinimalGgufHeader(
      {{"general.architecture", "qwen35"},
       {"tokenizer.huggingface.json", WordLevelTokenizerJson(16)},
       {"tokenizer.chat_template", "{{ messages }}"}},
      {{"qwen35.context_length", 8192},
       {"tokenizer.ggml.bos_token_id", 1},
       {"tokenizer.ggml.eos_token_id", 2}});
  WriteFile(dir, "model.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/model.gguf");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> resources,
                       CreateResources(gguf_path));
  EXPECT_EQ(resources->gguf_path(), gguf_path);
  EXPECT_EQ(resources->model_type(), "qwen3_5");

  ASSERT_OK_AND_ASSIGN(const proto::LlmMetadata* metadata,
                       resources->GetLlmMetadata());
  EXPECT_EQ(metadata->max_num_tokens(), 4096);
  EXPECT_EQ(metadata->jinja_prompt_template(), "{{ messages }}");
  EXPECT_THAT(metadata->start_token().token_ids().ids(), ElementsAre(1));
  ASSERT_GE(metadata->stop_tokens_size(), 1);
  EXPECT_THAT(metadata->stop_tokens(0).token_ids().ids(), ElementsAre(2));
  EXPECT_TRUE(metadata->llm_model_type().has_generic_model());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> tokenizer,
                       resources->GetTokenizer());
  EXPECT_THAT(tokenizer->TextToTokenIds("t3 t4"),
              IsOkAndHolds(ElementsAre(3, 4)));
}

TEST(TensorApiModelResourcesTest,
     AllowsUnregisteredModelTypeForExecutorLevelValidation) {
  const std::string dir = MakeTempDir("unregistered_arch");
  const std::string gguf_bytes =
      MakeMinimalGgufHeader({{"general.architecture", "no_such_model"}},
                            {{"no_such_model.context_length", 512}});
  WriteFile(dir, "unsupported.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/unsupported.gguf");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> resources,
                       CreateResources(gguf_path));
  EXPECT_EQ(resources->model_type(), "no_such_model");
  ASSERT_OK_AND_ASSIGN(const proto::LlmMetadata* metadata,
                       resources->GetLlmMetadata());
  EXPECT_EQ(metadata->max_num_tokens(), 512);
}

TEST(TensorApiModelResourcesTest, RejectsMissingDirectoryAndInvalidInputs) {
  const std::string dir = MakeTempDir("invalid_inputs");
  EXPECT_THAT(CreateResources(absl::StrCat(dir, "/missing.gguf")),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(CreateResources(dir),
              StatusIs(absl::StatusCode::kInvalidArgument));

  WriteFile(dir, "corrupt.gguf", "not a valid gguf header");
  EXPECT_THAT(CreateResources(absl::StrCat(dir, "/corrupt.gguf")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  WriteFile(dir, "no_arch.gguf", MakeMinimalGgufHeader({}, {}));
  EXPECT_THAT(CreateResources(absl::StrCat(dir, "/no_arch.gguf")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(ScopedFile scoped_file,
                       ScopedFile::Open(absl::StrCat(dir, "/no_arch.gguf")));
  auto fd_only_scoped = std::make_shared<ScopedFile>(std::move(scoped_file));
  ASSERT_OK_AND_ASSIGN(const ModelAssets fd_only_assets,
                       ModelAssets::Create(std::move(fd_only_scoped)));
  EXPECT_THAT(TensorApiModelResources::Create(fd_only_assets),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
std::string ReadBinaryFile(absl::string_view path) {
  std::ifstream in(std::string(path), std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

TEST(TensorApiModelResourcesTest,
     Gemma4GgufUsesSentencePieceTokenizerAndCachesSerializedProto) {
  const std::string dir = MakeTempDir("gemma4_spm_cache");
  const std::string gguf_bytes = MakeSyntheticGemma4BpeGguf();
  WriteFile(dir, "gemma4.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/gemma4.gguf");
  // Place cache in a not-yet-created subdirectory to verify parent creation.
  const std::string cache_path =
      absl::StrCat(dir, "/nested_cache/gemma4.spm.cache");

  // Reference Hugging Face JSON tokenizer.
  ASSERT_OK_AND_ASSIGN(
      const std::string hf_json,
      litert::tensor::models::common::SynthesizeHfTokenizerJsonFromGguf(
          gguf_path));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> hf_tok,
      litert::support::HuggingFaceTokenizer::CreateFromJson(hf_json));

  // Cold run synthesizes SentencePiece, verifies parity, and writes cache.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> cold_res,
                       CreateResources(gguf_path));
  cold_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> cold_tok,
                       cold_res->GetTokenizer());
  EXPECT_EQ(cold_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  ASSERT_TRUE(std::filesystem::exists(cache_path));
  const std::string cached_bytes = ReadBinaryFile(cache_path);
  EXPECT_TRUE(absl::StartsWith(cached_bytes, "LRT_SPM1"));

  const std::string sample =
      "<bos><|turn>     the Paris a\xc3\xa9 \xf0\x9f\x9a\x80<turn|>\n\n\n<eos>";
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected_ids,
                       hf_tok->TextToTokenIds(sample));
  ASSERT_OK_AND_ASSIGN(const std::string expected_dec,
                       hf_tok->TokenIdsToText(expected_ids));
  EXPECT_THAT(cold_tok->TextToTokenIds(sample), IsOkAndHolds(expected_ids));
  EXPECT_THAT(cold_tok->TokenIdsToText(expected_ids),
              IsOkAndHolds(expected_dec));

  // Warm run loads directly from `.spm.cache`.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> warm_res,
                       CreateResources(gguf_path));
  warm_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> warm_tok,
                       warm_res->GetTokenizer());
  EXPECT_EQ(warm_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  EXPECT_THAT(warm_tok->TextToTokenIds(sample), IsOkAndHolds(expected_ids));
  EXPECT_THAT(warm_tok->TokenIdsToText(expected_ids),
              IsOkAndHolds(expected_dec));

  // Corrupt cache payload (checksum mismatch) is ignored and rebuilt cleanly.
  std::string corrupted = cached_bytes;
  ASSERT_GT(corrupted.size(), 48u);
  corrupted[44] ^= 0xFF;
  WriteFile(absl::StrCat(dir, "/nested_cache"), "gemma4.spm.cache", corrupted);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> recover_res,
                       CreateResources(gguf_path));
  recover_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> recovered_tok,
                       recover_res->GetTokenizer());
  EXPECT_EQ(recovered_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  EXPECT_THAT(recovered_tok->TextToTokenIds(sample),
              IsOkAndHolds(expected_ids));
  EXPECT_EQ(ReadBinaryFile(cache_path), cached_bytes);

  // World-writable cache file is rejected and atomically replaced with 0600.
  std::filesystem::permissions(cache_path,
                               std::filesystem::perms::owner_read |
                                   std::filesystem::perms::owner_write |
                                   std::filesystem::perms::others_read |
                                   std::filesystem::perms::others_write,
                               std::filesystem::perm_options::replace);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> ww_res,
                       CreateResources(gguf_path));
  ww_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> ww_tok,
                       ww_res->GetTokenizer());
  EXPECT_EQ(ww_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  EXPECT_EQ(std::filesystem::status(cache_path).permissions() &
                std::filesystem::perms::others_write,
            std::filesystem::perms::none);

  // Group-writable cache file is also rejected and replaced with 0600.
  std::filesystem::permissions(cache_path,
                               std::filesystem::perms::owner_read |
                                   std::filesystem::perms::owner_write |
                                   std::filesystem::perms::group_read |
                                   std::filesystem::perms::group_write,
                               std::filesystem::perm_options::replace);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> gw_res,
                       CreateResources(gguf_path));
  gw_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> gw_tok,
                       gw_res->GetTokenizer());
  EXPECT_EQ(gw_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  EXPECT_EQ(std::filesystem::status(cache_path).permissions() &
                (std::filesystem::perms::group_write |
                 std::filesystem::perms::others_write),
            std::filesystem::perms::none);

  // Stale cache (source GGUF size changed) is invalidated and rebuilt.
  std::string grown_gguf = gguf_bytes;
  grown_gguf.append(16, '\0');
  WriteFile(dir, "gemma4.gguf", grown_gguf);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> stale_res,
                       CreateResources(gguf_path));
  stale_res->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> rebuilt_tok,
                       stale_res->GetTokenizer());
  EXPECT_EQ(rebuilt_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  EXPECT_THAT(rebuilt_tok->TextToTokenIds(sample), IsOkAndHolds(expected_ids));
  // Header records the updated source file size so header bytes differ.
  EXPECT_NE(ReadBinaryFile(cache_path).substr(0, 40),
            cached_bytes.substr(0, 40));
}

TEST(TensorApiModelResourcesTest,
     RejectsSymlinkCacheAndHandlesReadOnlyCacheDirectory) {
  const std::string dir = MakeTempDir("spm_cache_security");
  const std::string gguf_bytes = MakeSyntheticGemma4BpeGguf();
  WriteFile(dir, "gemma4.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/gemma4.gguf");

  // Populate a valid `.spm.cache` in a writable directory first.
  const std::string ro_dir = absl::StrCat(dir, "/ro_cache");
  std::filesystem::create_directories(ro_dir);
  const std::string valid_cache = absl::StrCat(ro_dir, "/gemma4.spm.cache");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> seed_res,
                       CreateResources(gguf_path));
  seed_res->SetTokenizerCachePath(valid_cache);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> seed_tok,
                       seed_res->GetTokenizer());
  ASSERT_EQ(seed_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);
  ASSERT_TRUE(std::filesystem::exists(valid_cache));

  // Make `ro_dir` read-only with a symlink pointing to the valid cache file.
  const std::string symlink_cache = absl::StrCat(ro_dir, "/link.spm.cache");
  std::filesystem::create_symlink(valid_cache, symlink_cache);
  std::filesystem::permissions(
      ro_dir,
      std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
      std::filesystem::perm_options::replace);
  struct RestorePerms {
    std::string path;
    ~RestorePerms() {
      std::error_code ec;
      std::filesystem::permissions(path, std::filesystem::perms::owner_all,
                                   std::filesystem::perm_options::replace, ec);
    }
  } restore{ro_dir};

  // Warm read of the pre-populated regular cache file succeeds even in a
  // read-only directory.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> warm_res,
                       CreateResources(gguf_path));
  warm_res->SetTokenizerCachePath(valid_cache);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> warm_tok,
                       warm_res->GetTokenizer());
  EXPECT_EQ(warm_tok->GetTokenizerType(),
            litert::support::TokenizerType::kSentencePiece);

  if (!IsDirectoryWritable(ro_dir)) {
    // Symlink cache is rejected by O_NOFOLLOW; cold synthesis still succeeds
    // without touching the read-only directory.
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> sym_res,
                         CreateResources(gguf_path));
    sym_res->SetTokenizerCachePath(symlink_cache);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> sym_tok,
                         sym_res->GetTokenizer());
    EXPECT_EQ(sym_tok->GetTokenizerType(),
              litert::support::TokenizerType::kSentencePiece);
    EXPECT_TRUE(std::filesystem::is_symlink(symlink_cache));

    // Cold cache miss in a read-only directory synthesizes SentencePiece
    // directly without attempting to write a cache file.
    const std::string missing_cache =
        absl::StrCat(ro_dir, "/missing.spm.cache");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> miss_res,
                         CreateResources(gguf_path));
    miss_res->SetTokenizerCachePath(missing_cache);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> miss_tok,
                         miss_res->GetTokenizer());
    EXPECT_EQ(miss_tok->GetTokenizerType(),
              litert::support::TokenizerType::kSentencePiece);
    EXPECT_FALSE(std::filesystem::exists(missing_cache));
  }
}
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

TEST(TensorApiModelResourcesTest,
     NonExactOrNonGemma4GgufFallsBackToHuggingFaceTokenizer) {
  const std::string dir = MakeTempDir("hf_fallback");
  // Gemma 4 GGUF without 256 byte-fallback tokens cannot use SentencePiece
  // synthesis and must cleanly fall back to Hugging Face JSON without writing a
  // `.spm.cache` file.
  const std::string gguf_bytes = MakeMinimalGgufHeaderWithArrays(
      {{"general.architecture", "gemma4"}, {"tokenizer.ggml.model", "gemma4"}},
      {{"gemma4.context_length", 1024}}, {},
      {{"tokenizer.ggml.tokens", {"<pad>", "<unk>", "h", "i", "hi"}},
       {"tokenizer.ggml.merges", {"h i"}}},
      {{"tokenizer.ggml.token_type", {3, 2, 1, 1, 1}}});
  WriteFile(dir, "no_bytes.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/no_bytes.gguf");
  const std::string cache_path = absl::StrCat(dir, "/no_bytes.spm.cache");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> resources,
                       CreateResources(gguf_path));
  resources->SetTokenizerCachePath(cache_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> tokenizer,
                       resources->GetTokenizer());
  EXPECT_EQ(tokenizer->GetTokenizerType(),
            litert::support::TokenizerType::kHuggingFace);
  EXPECT_THAT(tokenizer->TextToTokenIds("hi"), IsOkAndHolds(ElementsAre(4)));
  EXPECT_FALSE(std::filesystem::exists(cache_path));
}

TEST(TensorApiModelResourcesTest, PopulatesQwen4MetadataForQwen4Gguf) {
  const std::string dir = MakeTempDir("qwen4_gguf");
  const std::string gguf_bytes =
      MakeMinimalGgufHeader({{"general.architecture", "qwen4_moe"},
                             {"tokenizer.chat_template", "{{ messages }}"}},
                            {{"qwen4_moe.context_length", 8192}});
  WriteFile(dir, "qwen4.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/qwen4.gguf");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> resources,
                       CreateResources(gguf_path));
  EXPECT_EQ(resources->model_type(), "qwen4_moe");
  ASSERT_OK_AND_ASSIGN(const proto::LlmMetadata* metadata,
                       resources->GetLlmMetadata());
  EXPECT_TRUE(metadata->llm_model_type().has_qwen4());
  EXPECT_TRUE(metadata->supports_thinking());
  EXPECT_TRUE(metadata->supports_function_calling());
  ASSERT_EQ(metadata->channels_size(), 1);
  EXPECT_EQ(metadata->channels(0).channel_name(), "thought");
  EXPECT_EQ(metadata->tool_call_config().fence_start(), "<tool_call>");
  EXPECT_EQ(metadata->tool_call_config().fence_end(), "</tool_call>");
}

}  // namespace
}  // namespace litert::lm
