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

#include "runtime/executor/tensor_api/test_util.h"

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <ios>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm::tensor_api_testing {
namespace {

template <typename T>
void AppendPod(std::string* out, T value) {
  out->append(reinterpret_cast<const char*>(&value), sizeof(T));
}

void AppendGgufString(std::string* out, absl::string_view s) {
  AppendPod<uint64_t>(out, static_cast<uint64_t>(s.size()));
  out->append(s.data(), s.size());
}

}  // namespace

std::string MakeTempDir(absl::string_view name) {
  const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(dir.c_str(), 0755);
  return dir;
}

void WriteFile(absl::string_view dir, absl::string_view name,
               absl::string_view contents) {
  std::ofstream file(absl::StrCat(dir, "/", name),
                     std::ios::binary | std::ios::trunc);
  ABSL_CHECK(file.is_open()) << "Cannot write " << dir << "/" << name;
  file << contents;
}

std::string WordLevelTokenizerJson(int vocab_size) {
  constexpr absl::string_view kSpecialTokens[] = {"<unk>", "<|im_start|>",
                                                  "<|im_end|>"};
  std::string added_tokens;
  std::string vocab;
  for (int id = 0; id < 3; ++id) {
    absl::StrAppend(
        &added_tokens, id == 0 ? "" : ",", R"({"id": )", id,
        R"(, "content": ")", kSpecialTokens[id],
        R"(", "single_word": false, "lstrip": false, )",
        R"("rstrip": false, "normalized": false, "special": true})");
    absl::StrAppend(&vocab, id == 0 ? "" : ",", "\"", kSpecialTokens[id],
                    "\": ", id);
  }
  for (int id = 3; id < vocab_size; ++id) {
    absl::StrAppend(&vocab, ",\"t", id, "\": ", id);
  }
  return absl::StrCat(
      R"({"version": "1.0", "truncation": null, "padding": null, )",
      R"("added_tokens": [)", added_tokens, R"(], "normalizer": null, )",
      R"("pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, )",
      R"("decoder": null, "model": {"type": "WordLevel", "vocab": {)", vocab,
      R"(}, "unk_token": "<unk>"}})");
}

std::string MakeMinimalGgufHeader(
    const std::vector<std::pair<std::string, std::string>>& string_kvs,
    const std::vector<std::pair<std::string, uint32_t>>& u32_kvs) {
  return MakeMinimalGgufHeaderWithArrays(string_kvs, u32_kvs, {}, {}, {});
}

std::string MakeMinimalGgufHeaderWithArrays(
    const std::vector<std::pair<std::string, std::string>>& string_kvs,
    const std::vector<std::pair<std::string, uint32_t>>& u32_kvs,
    const std::vector<std::pair<std::string, bool>>& bool_kvs,
    const std::vector<std::pair<std::string, std::vector<std::string>>>&
        str_array_kvs,
    const std::vector<std::pair<std::string, std::vector<int32_t>>>&
        i32_array_kvs) {
  constexpr uint32_t kGgufTypeUint32 = 4;
  constexpr uint32_t kGgufTypeInt32 = 5;
  constexpr uint32_t kGgufTypeBool = 7;
  constexpr uint32_t kGgufTypeString = 8;
  constexpr uint32_t kGgufTypeArray = 9;
  const uint64_t total_kvs = static_cast<uint64_t>(
      string_kvs.size() + u32_kvs.size() + bool_kvs.size() +
      str_array_kvs.size() + i32_array_kvs.size());
  std::string out;
  out.append("GGUF", 4);
  AppendPod<uint32_t>(&out, 3);  // version 3
  AppendPod<uint64_t>(&out, 0);  // n_tensors = 0
  AppendPod<uint64_t>(&out, total_kvs);
  for (const auto& [k, v] : string_kvs) {
    AppendGgufString(&out, k);
    AppendPod<uint32_t>(&out, kGgufTypeString);
    AppendGgufString(&out, v);
  }
  for (const auto& [k, v] : u32_kvs) {
    AppendGgufString(&out, k);
    AppendPod<uint32_t>(&out, kGgufTypeUint32);
    AppendPod<uint32_t>(&out, v);
  }
  for (const auto& [k, v] : bool_kvs) {
    AppendGgufString(&out, k);
    AppendPod<uint32_t>(&out, kGgufTypeBool);
    AppendPod<int8_t>(&out, v ? 1 : 0);
  }
  for (const auto& [k, arr] : str_array_kvs) {
    AppendGgufString(&out, k);
    AppendPod<uint32_t>(&out, kGgufTypeArray);
    AppendPod<uint32_t>(&out, kGgufTypeString);
    AppendPod<uint64_t>(&out, static_cast<uint64_t>(arr.size()));
    for (const std::string& elem : arr) {
      AppendGgufString(&out, elem);
    }
  }
  for (const auto& [k, arr] : i32_array_kvs) {
    AppendGgufString(&out, k);
    AppendPod<uint32_t>(&out, kGgufTypeArray);
    AppendPod<uint32_t>(&out, kGgufTypeInt32);
    AppendPod<uint64_t>(&out, static_cast<uint64_t>(arr.size()));
    for (const int32_t elem : arr) {
      AppendPod<int32_t>(&out, elem);
    }
  }
  return out;
}

std::string MakeSyntheticGemma4BpeGguf(absl::string_view extra_config_json) {
  std::vector<std::string> tokens;
  std::vector<int32_t> types;
  auto add = [&](std::string tok, int32_t ttype) {
    tokens.push_back(std::move(tok));
    types.push_back(ttype);
  };

  // All 24 real Gemma 4 added/special tokens (types 2/3/4).
  add("<pad>", 3);
  add("<eos>", 3);
  add("<bos>", 3);
  add("<unk>", 2);
  add("<mask>", 3);
  add("<|turn>", 3);
  add("<turn|>", 3);
  add("<|think|>", 4);
  add("<|channel>", 3);
  add("<channel|>", 3);
  add("<|tool>", 3);
  add("<tool|>", 3);
  add("<|tool_call>", 3);
  add("<tool_call|>", 3);
  add("<|tool_response>", 3);
  add("<tool_response|>", 3);
  add("<|\"|>", 4);
  add("<|image>", 3);
  add("<|audio>", 3);
  add("<|image|>", 3);
  add("<|audio|>", 3);
  add("<image|>", 3);
  add("<audio|>", 3);
  add("<|video|>", 3);

  // Full 256 byte-fallback tokens `<0x00>`..`<0xFF>` (type 6).
  for (int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    add(buf, 6);
  }

  // Single-character normal pieces.
  const std::string sp = "\xe2\x96\x81";
  for (const char* ch : {"\xe2\x96\x81",
                         "\n",
                         "\t",
                         "h",
                         "i",
                         "t",
                         "e",
                         "o",
                         "r",
                         "l",
                         "d",
                         "w",
                         "P",
                         "a",
                         "s",
                         "?",
                         ".",
                         "!",
                         ",",
                         "<",
                         ">",
                         "[",
                         "]",
                         "u",
                         "0",
                         "\xc3\xa9",
                         "\xe6\x97\xa5"}) {
    add(ch, 1);
  }

  // Interleaved homogeneous whitespace repeats (`sp^2..5`, `\n^2..4`,
  // `\t^2..3`).
  for (int k = 2; k <= 5; ++k) {
    std::string run;
    for (int j = 0; j < k; ++j) run += sp;
    add(std::move(run), 1);
  }
  for (int k = 2; k <= 4; ++k) add(std::string(k, '\n'), 1);
  for (int k = 2; k <= 3; ++k) add(std::string(k, '\t'), 1);

  // Multi-character merged normal pieces.
  add("hi", 1);
  add(sp + "hi", 1);
  add("th", 1);
  add("he", 1);
  add("the", 1);
  add(sp + "t", 1);
  add(sp + "th", 1);
  add(sp + "the", 1);
  add("Pa", 1);
  add("ri", 1);
  add("Par", 1);
  add("ari", 1);
  add("ris", 1);
  add("Pari", 1);
  add("aris", 1);
  add("Paris", 1);
  add("a\xc3\xa9", 1);
  // Unmergeable multi-char normal pieces with zero valid 2-piece splits.
  add("<u0>", 1);
  add("[u0]", 1);

  std::vector<std::string> merges;
  auto push_repeat = [&](const std::string& unit, int k) {
    for (int left = 1; left < k; ++left) {
      std::string a;
      std::string b;
      for (int i = 0; i < left; ++i) a += unit;
      for (int i = 0; i < k - left; ++i) b += unit;
      merges.push_back(a + " " + b);
    }
  };
  // Interleave `sp^5`, `sp^4`, `sp^3` first occurrences to match Gemma 4's
  // non-contiguous homogeneous repeat layout.
  merges.push_back(sp + sp + " " + sp + sp + sp);  // sp^5 (first)
  merges.push_back(sp + sp + " " + sp + sp);       // sp^4 (first)
  merges.push_back(sp + " " + sp + sp + sp + sp);  // sp^5
  merges.push_back(sp + sp + sp + " " + sp + sp);  // sp^5
  merges.push_back(sp + " " + sp + sp + sp);       // sp^4
  merges.push_back(sp + sp + sp + sp + " " + sp);  // sp^5 (last)
  merges.push_back(sp + sp + " " + sp);            // sp^3 (first)
  merges.push_back(sp + sp + sp + " " + sp);       // sp^4 (last)
  merges.push_back(sp + " " + sp + sp);            // sp^3 (last)
  merges.push_back(sp + " " + sp);                 // sp^2
  for (int k = 4; k >= 2; --k) push_repeat("\n", k);
  for (int k = 3; k >= 2; --k) push_repeat("\t", k);

  // Regular contiguous merges covering every valid `(NORMAL, NORMAL)` split.
  merges.push_back("h i");
  merges.push_back(sp + " hi");
  merges.push_back("t h");
  merges.push_back("h e");
  merges.push_back("th e");
  merges.push_back("t he");
  merges.push_back(sp + " t");
  merges.push_back(sp + " th");
  merges.push_back(sp + "t h");
  merges.push_back(sp + " the");
  merges.push_back(sp + "th e");
  merges.push_back(sp + "t he");
  merges.push_back("P a");
  merges.push_back("r i");
  merges.push_back("Pa r");
  merges.push_back("a ri");
  merges.push_back("ri s");
  merges.push_back("Par i");
  merges.push_back("Pa ri");
  merges.push_back("P ari");
  merges.push_back("ari s");
  merges.push_back("a ris");
  merges.push_back("Pari s");
  merges.push_back("Pa ris");
  merges.push_back("P aris");
  merges.push_back("a \xc3\xa9");

  std::vector<std::pair<std::string, std::string>> string_kvs = {
      {"general.architecture", "gemma4"},
      {"tokenizer.ggml.model", "gemma4"},
  };
  if (!extra_config_json.empty()) {
    string_kvs.emplace_back("general.config_json",
                            std::string(extra_config_json));
  }
  return MakeMinimalGgufHeaderWithArrays(
      string_kvs,
      {{"gemma4.context_length", 2048},
       {"tokenizer.ggml.bos_token_id", 2},
       {"tokenizer.ggml.eos_token_id", 1},
       {"tokenizer.ggml.padding_token_id", 0},
       {"tokenizer.ggml.unknown_token_id", 3}},
      {{"tokenizer.ggml.add_bos_token", true},
       {"tokenizer.ggml.add_space_prefix", false}},
      {{"tokenizer.ggml.tokens", tokens}, {"tokenizer.ggml.merges", merges}},
      {{"tokenizer.ggml.token_type", types}});
}

}  // namespace litert::lm::tensor_api_testing
