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

#include "runtime/components/model_resources_litert_lm.h"

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/internal/litert_logging.h"  // from @litert
#include "litert/cc/internal/litert_logging.h"  // from @litert
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm {
namespace {

using ::litert::lm::proto::LlmMetadata;
using ::testing::HasSubstr;
using ::testing::Not;

constexpr char kTestLmPath[] =
    "litert_lm/runtime/testdata/test_lm.litertlm";

// Loading models must not create LiteRT's default Environment, which registers
// every accelerator (logging NPU registration failures and loading the GPU
// accelerator on NPU-only runs). The default Environment is a process-wide
// static that logs its creation once, so no test in this binary may create it.
TEST(ModelResourcesLitertLmTest, GetTFLiteModelDoesNotCreateEnvironment) {
  for (bool file_backed : {true, false}) {
    const auto model_path =
        std::filesystem::path(::testing::SrcDir()) / kTestLmPath;
    ASSERT_OK_AND_ASSIGN(auto model_file,
                         ScopedFile::Open(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));
    ASSERT_OK_AND_ASSIGN(
        auto model_resources,
        ModelResourcesLitertLm::Create(std::move(loader), file_backed));

    ::litert::InterceptLogs intercepted_logs;
    LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(),
                               kLiteRtLogSeverityInfo);
    ASSERT_OK_AND_ASSIGN(
        const auto* tflite_model,
        model_resources->GetTFLiteModel(LlmMetadata::TF_LITE_PREFILL_DECODE));
    EXPECT_GT(tflite_model->GetNumSignatures(), 0);

    std::ostringstream logs;
    logs << intercepted_logs;
    EXPECT_THAT(logs.str(),
                Not(HasSubstr("Creating LiteRT environment with options")))
        << "file_backed=" << file_backed;
  }
}

// Loads a TFLite model from a .litertlm file with file-backed loading enabled.
// With the dynamically linked LiteRT runtime on Windows this used to pass a C
// runtime file descriptor into libLiteRt.dll and crash with 0xC0000409
// (https://github.com/google-ai-edge/LiteRT-LM/issues/4023); it must load the
// model (falling back to buffer-backed loading where needed) on every platform
// and link mode.
TEST(ModelResourcesLitertLmTest, GetTFLiteModelWithFileBackedLoading) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestLmPath;
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));
  ASSERT_GT(loader->GetTFLiteModel(LlmMetadata::TF_LITE_PREFILL_DECODE).Size(),
            0);

  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      ModelResourcesLitertLm::Create(
          std::move(loader), /*enable_file_backed_model_loading=*/true));
  ASSERT_OK_AND_ASSIGN(
      const auto* tflite_model,
      model_resources->GetTFLiteModel(LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_GT(tflite_model->GetNumSignatures(), 0);
}

#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
TEST(ModelResourcesLitertLmTest, GetTokenizerRepeatAndConcurrentLoads) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestLmPath;
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       ModelResourcesLitertLm::Create(std::move(loader)));

  // Verify metadata parsing via ParseFromArray still succeeds.
  ASSERT_OK_AND_ASSIGN(const auto* metadata, model_resources->GetLlmMetadata());
  EXPECT_NE(metadata, nullptr);

  // Repeat sequential loads (remapping the SentencePiece section each time).
  ASSERT_OK_AND_ASSIGN(auto first_tok, model_resources->GetTokenizer());
  ASSERT_OK_AND_ASSIGN(auto first_ids, first_tok->TextToTokenIds("Hello world"));
  ASSERT_FALSE(first_ids.empty());

  ASSERT_OK_AND_ASSIGN(auto second_tok, model_resources->GetTokenizer());
  ASSERT_OK_AND_ASSIGN(auto second_ids,
                       second_tok->TextToTokenIds("Hello world"));
  EXPECT_EQ(second_ids, first_ids);

  // Concurrent multi-threaded GetTokenizer() calls must not race on unmapping.
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 10;
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < kIterations; ++i) {
        ASSERT_OK_AND_ASSIGN(auto tok, model_resources->GetTokenizer());
        ASSERT_OK_AND_ASSIGN(auto ids, tok->TextToTokenIds("Hello world"));
        EXPECT_EQ(ids, first_ids);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

TEST(ModelResourcesLitertLmTest,
     LoaderTransientTokenizerMappingsUnmapAndAreThreadSafe) {
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 25;

  // SentencePiece section: scoped loads own a transient mmap, never retain a
  // mapping on the loader, preserve cached GetSectionBuffer() entries, and are
  // safe under concurrent multi-threaded loads.
  {
    const auto model_path =
        std::filesystem::path(::testing::SrcDir()) / kTestLmPath;
    ASSERT_OK_AND_ASSIGN(auto model_file,
                         ScopedFile::Open(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));

    const BufferKey bare_key(schema::AnySectionDataType_SP_Tokenizer);
    const BufferKey prefill_key(schema::AnySectionDataType_SP_Tokenizer,
                                "tf_lite_prefill_decode");

    std::string expected;
    {
      auto first = loader->GetScopedSentencePieceTokenizer();
      ASSERT_TRUE(first.has_value());
      EXPECT_TRUE(first->OwnsMapping());
      ASSERT_GT(first->Buffer().Size(), 0);
      expected.assign(first->Buffer().StrView());
      EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
      EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
    }
    EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));

    // Repeat load after destruction remaps cleanly.
    {
      auto second = loader->GetScopedSentencePieceTokenizer();
      ASSERT_TRUE(second.has_value());
      EXPECT_TRUE(second->OwnsMapping());
      EXPECT_EQ(second->Buffer().StrView(), expected);
      EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
      EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
    }

    // Concurrent scoped + cached loads must never race or invalidate each other.
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back([&, t]() {
        for (int i = 0; i < kIterations; ++i) {
          if (t == 0 && (i % 5 == 0)) {
            auto cached = loader->GetSentencePieceTokenizer();
            ASSERT_TRUE(cached.has_value());
            EXPECT_EQ(cached->StrView(), expected);
          } else {
            auto scoped = loader->GetScopedSentencePieceTokenizer();
            ASSERT_TRUE(scoped.has_value());
            EXPECT_EQ(scoped->Buffer().StrView(), expected);
          }
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    EXPECT_TRUE(loader->IsSectionMappedForTesting(bare_key) ||
                loader->IsSectionMappedForTesting(prefill_key));
  }

  // MemoryMappedFile-backed loader: scoped handle views the shared mapping.
  {
    const auto model_path =
        std::filesystem::path(::testing::SrcDir()) / kTestLmPath;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                         MemoryMappedFile::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(mapped_file)));
    auto scoped = loader->GetScopedSentencePieceTokenizer();
    ASSERT_TRUE(scoped.has_value());
    EXPECT_FALSE(scoped->OwnsMapping());
    EXPECT_GT(scoped->Buffer().Size(), 0);
  }

  // HuggingFace section: compressed mmap is never retained on the loader and
  // concurrent decompression + repeat loads are safe.
  {
    const auto model_path =
        std::filesystem::path(::testing::SrcDir()) /
        "litert_lm/runtime/testdata/test_hf_tokenizer.litertlm";
    ASSERT_OK_AND_ASSIGN(auto model_file,
                         ScopedFile::Open(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));

    const BufferKey bare_key(schema::AnySectionDataType_HF_Tokenizer_Zlib);
    const BufferKey prefill_key(schema::AnySectionDataType_HF_Tokenizer_Zlib,
                                "tf_lite_prefill_decode");

    auto first = loader->GetHuggingFaceTokenizer();
    ASSERT_TRUE(first.has_value());
    ASSERT_GT(first->Size(), 0);
    EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));

    const std::string expected(first->StrView());
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back([&]() {
        for (int i = 0; i < kIterations; ++i) {
          auto tok = loader->GetHuggingFaceTokenizer();
          ASSERT_TRUE(tok.has_value());
          EXPECT_EQ(tok->StrView(), expected);
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
  }
}

}  // namespace
}  // namespace litert::lm
