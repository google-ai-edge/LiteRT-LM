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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TEST_UTIL_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm::tensor_api_testing {

// Creates the directory `name` in the test's temporary directory and returns
// its path.
std::string MakeTempDir(absl::string_view name);

// Writes `contents` to the file `name` of `dir`.
void WriteFile(absl::string_view dir, absl::string_view name,
               absl::string_view contents);

// The `tokenizer.json` of a word-level tokenizer over `vocab_size` tokens:
// the special tokens "<unk>" (0), "<|im_start|>" (1) and "<|im_end|>" (2),
// then the words "t3", "t4", ... "t<vocab_size - 1>". Every token decodes to
// valid text, and "t3 t4" encodes to {3, 4}.
std::string WordLevelTokenizerJson(int vocab_size);

// Builds a minimal GGUF v3 header containing the given string and uint32
// metadata key-value pairs and no tensor payloads.
std::string MakeMinimalGgufHeader(
    const std::vector<std::pair<std::string, std::string>>& string_kvs,
    const std::vector<std::pair<std::string, uint32_t>>& u32_kvs);

// Builds a minimal GGUF v3 header with string, uint32, bool, string-array, and
// int32-array metadata key-value pairs and no tensor payloads.
std::string MakeMinimalGgufHeaderWithArrays(
    const std::vector<std::pair<std::string, std::string>>& string_kvs,
    const std::vector<std::pair<std::string, uint32_t>>& u32_kvs,
    const std::vector<std::pair<std::string, bool>>& bool_kvs,
    const std::vector<std::pair<std::string, std::vector<std::string>>>&
        str_array_kvs,
    const std::vector<std::pair<std::string, std::vector<int32_t>>>&
        i32_array_kvs);

// Builds a synthetic Gemma 4 GGUF v3 header containing a full 256-byte-fallback
// SentencePiece-equivalent BPE vocabulary (all 24 Gemma 4 special/chat tokens,
// 256 `<0x00>`..`<0xFF>` byte tokens, interleaved homogeneous whitespace repeat
// runs, and multi-split BPE merges). Optional `extra_config_json` is embedded
// as `general.config_json` when non-empty.
std::string MakeSyntheticGemma4BpeGguf(
    absl::string_view extra_config_json = "");

}  // namespace litert::lm::tensor_api_testing

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TEST_UTIL_H_
