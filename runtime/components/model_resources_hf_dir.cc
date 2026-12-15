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

#include "runtime/components/model_resources_hf_dir.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for bounded file size inspection.
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for non-throwing filesystem calls.
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/file_util.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
#include "support/tokenizer/sentencepiece_tokenizer.h"
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

namespace litert::lm {
namespace {

using ::nlohmann::json;

// Upper bound of the default context length (`LlmMetadata::max_num_tokens`):
// checkpoints advertise up to 262,144 positions, and executors may allocate
// decoder state (KV caches) for the configured context up front.
constexpr int kDefaultMaxNumTokens = 4096;

// Maximum size for text metadata files (`config.json`, `tokenizer_config.json`,
// `generation_config.json`, `chat_template.jinja`) read into memory.
constexpr uint64_t kMaxMetadataFileBytes = 16ULL * 1024 * 1024;

// Subdirectory where some Hugging Face checkpoints (e.g. Qwen4) place
// compatibility tokenizer and chat-template files.
constexpr absl::string_view kTokenizerCompatDir = "tokenizer-compat";

bool IsQwen4ModelType(absl::string_view model_type) {
  return model_type == "qwen4" || model_type == "qwen4_text" ||
         model_type == "qwen4_moe" || model_type == "qwen4_moe_text" ||
         model_type == "qwen4moe" || model_type == "qwen4_exp" ||
         model_type == "qwen4_exp_text" || model_type == "qwen4exp";
}

absl::StatusOr<std::string> ReadFile(absl::string_view path) {
  if (!FileExists(path)) {
    return absl::NotFoundError(absl::StrCat("Cannot open ", path));
  }
  const std::string path_str(path);
  std::error_code ec;
  const uint64_t size =
      std::filesystem::file_size(std::filesystem::path(path_str), ec);
  if (ec) {
    return absl::InternalError(
        absl::StrCat("Cannot stat ", path, ": ", ec.message()));
  }
  if (size > kMaxMetadataFileBytes) {
    return absl::ResourceExhaustedError(
        absl::StrCat(path, " exceeds maximum metadata file size (", size, " > ",
                     kMaxMetadataFileBytes, " bytes)"));
  }
  std::ifstream file(path_str, std::ios::binary);
  if (!file.is_open()) {
    const int err = errno;
    if (err == EACCES || err == EPERM) {
      return absl::PermissionDeniedError(absl::StrCat("Cannot open ", path));
    }
    return absl::InternalError(absl::StrCat("Cannot open ", path));
  }
  std::string contents(static_cast<size_t>(size), '\0');
  if (size > 0) {
    file.read(contents.data(), static_cast<std::streamsize>(size));
    if (file.bad() || static_cast<uint64_t>(file.gcount()) != size) {
      return absl::InternalError(absl::StrCat("Failed reading ", path));
    }
  }
  return contents;
}

absl::StatusOr<json> ParseJsonObject(absl::string_view path,
                                     const std::string& contents) {
  json parsed =
      json::parse(contents, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (!parsed.is_object()) {
    return absl::InvalidArgumentError(
        absl::StrCat(path, " does not hold a JSON object"));
  }
  return parsed;
}

absl::StatusOr<json> ReadRequiredJsonObject(absl::string_view model_dir,
                                            absl::string_view name) {
  ABSL_ASSIGN_OR_RETURN(const std::string path, JoinPath(model_dir, name));
  ABSL_ASSIGN_OR_RETURN(const std::string contents, ReadFile(path));
  return ParseJsonObject(path, contents);
}

// Reads `model_dir/name`, optionally falling back to
// `model_dir/tokenizer-compat/name` when the root file does not exist.
// Non-NotFound errors propagate immediately. Returns `{resolved_path,
// contents}` or `std::nullopt` if absent.
absl::StatusOr<std::optional<std::pair<std::string, std::string>>>
ReadOptionalFile(absl::string_view model_dir, absl::string_view name,
                 bool check_tokenizer_compat) {
  ABSL_ASSIGN_OR_RETURN(std::string root_path, JoinPath(model_dir, name));
  absl::StatusOr<std::string> contents = ReadFile(root_path);
  if (contents.ok()) {
    return std::make_pair(std::move(root_path), *std::move(contents));
  }
  if (!absl::IsNotFound(contents.status())) {
    return contents.status();
  }
  if (!check_tokenizer_compat) {
    return std::nullopt;
  }
  ABSL_ASSIGN_OR_RETURN(const std::string compat_dir,
                        JoinPath(model_dir, kTokenizerCompatDir));
  ABSL_ASSIGN_OR_RETURN(std::string compat_path, JoinPath(compat_dir, name));
  contents = ReadFile(compat_path);
  if (contents.ok()) {
    return std::make_pair(std::move(compat_path), *std::move(contents));
  }
  if (absl::IsNotFound(contents.status())) {
    return std::nullopt;
  }
  return contents.status();
}

absl::StatusOr<json> ReadOptionalJsonObject(
    absl::string_view model_dir, absl::string_view name,
    bool check_tokenizer_compat = false) {
  ABSL_ASSIGN_OR_RETURN(
      const auto file,
      ReadOptionalFile(model_dir, name, check_tokenizer_compat));
  if (!file.has_value()) {
    return json::object();
  }
  return ParseJsonObject(file->first, file->second);
}

absl::StatusOr<std::string> OptionalStringField(const json& obj,
                                                const std::string& key,
                                                absl::string_view source) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->is_null()) {
    return "";
  }
  if (!it->is_string()) {
    return absl::InvalidArgumentError(
        absl::StrCat(source, " field '", key, "' must be a string"));
  }
  return it->get<std::string>();
}

// A token of `tokenizer_config.json`: a string, or an object with the string
// in `content`.
std::optional<std::string> TokenString(const json& config,
                                       const std::string& key) {
  const auto it = config.find(key);
  if (it == config.end()) {
    return std::nullopt;
  }
  const json* value = &*it;
  if (value->is_object()) {
    const auto content = value->find("content");
    if (content == value->end()) {
      return std::nullopt;
    }
    value = &*content;
  }
  if (!value->is_string() || value->get_ref<const std::string&>().empty()) {
    return std::nullopt;
  }
  return value->get<std::string>();
}

// Appends the end-of-sequence token ids of a Hugging Face config to `ids`:
// its `eos_token_id` holds one token id or a list of them.
void AppendEosTokenIds(const json& config, std::vector<int>& ids) {
  const auto it = config.find("eos_token_id");
  if (it == config.end()) {
    return;
  }
  const auto append = [&ids](const json& id) {
    if (!id.is_number_integer()) {
      return;
    }
    const int64_t value = id.get<int64_t>();
    if (value >= 0 && value <= std::numeric_limits<int>::max()) {
      ids.push_back(static_cast<int>(value));
    }
  };
  if (it->is_array()) {
    for (const json& id : *it) {
      append(id);
    }
  } else {
    append(*it);
  }
}

std::optional<int> NonNegativeInt(const json& config, const std::string& key) {
  const auto it = config.find(key);
  if (it == config.end() || !it->is_number_integer()) {
    return std::nullopt;
  }
  const int64_t value = it->get<int64_t>();
  if (value < 0 || value > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return static_cast<int>(value);
}

int PositiveInt(const json& config, const std::string& key) {
  const std::optional<int> value = NonNegativeInt(config, key);
  return value.has_value() && *value > 0 ? *value : 0;
}

std::optional<std::string> ExtractChatTemplate(const json& tokenizer_config) {
  const auto it = tokenizer_config.find("chat_template");
  if (it == tokenizer_config.end()) {
    return std::nullopt;
  }
  if (it->is_string()) {
    return it->get<std::string>();
  }
  if (it->is_array()) {
    for (const json& entry : *it) {
      if (!entry.is_object()) {
        continue;
      }
      const auto name = entry.find("name");
      const auto chat_template = entry.find("template");
      if (name != entry.end() && *name == "default" &&
          chat_template != entry.end() && chat_template->is_string()) {
        return chat_template->get<std::string>();
      }
    }
  }
  return std::nullopt;
}

// Extracts the raw Jinja chat template string, preferring the checkpoint root
// (`chat_template.jinja`, then `tokenizer_config.json`) before falling back to
// `tokenizer-compat/` (`chat_template.jinja`, then `tokenizer_config.json`).
// Stored into `LlmMetadata::jinja_prompt_template`, where LiteRT-LM's
// `PromptTemplate` compiles and renders it.
absl::StatusOr<std::optional<std::string>> ChatTemplate(
    absl::string_view model_dir, const json& root_tokenizer_config,
    const std::optional<json>& cached_compat_tokenizer_config) {
  ABSL_ASSIGN_OR_RETURN(auto root_jinja,
                        ReadOptionalFile(model_dir, "chat_template.jinja",
                                         /*check_tokenizer_compat=*/false));
  if (root_jinja.has_value()) {
    return std::move(root_jinja->second);
  }
  if (std::optional<std::string> root_tmpl =
          ExtractChatTemplate(root_tokenizer_config);
      root_tmpl.has_value()) {
    return root_tmpl;
  }
  ABSL_ASSIGN_OR_RETURN(const std::string compat_dir,
                        JoinPath(model_dir, kTokenizerCompatDir));
  ABSL_ASSIGN_OR_RETURN(auto compat_jinja,
                        ReadOptionalFile(compat_dir, "chat_template.jinja",
                                         /*check_tokenizer_compat=*/false));
  if (compat_jinja.has_value()) {
    return std::move(compat_jinja->second);
  }
  if (cached_compat_tokenizer_config.has_value()) {
    return ExtractChatTemplate(*cached_compat_tokenizer_config);
  }
  ABSL_ASSIGN_OR_RETURN(
      const json compat_tokenizer_config,
      ReadOptionalJsonObject(compat_dir, "tokenizer_config.json",
                             /*check_tokenizer_compat=*/false));
  return ExtractChatTemplate(compat_tokenizer_config);
}

}  // namespace

bool ModelResourcesHfDir::CanLoad(const ModelAssets& model_assets) {
  if (!model_assets.IsDirectory()) {
    return false;
  }
  absl::StatusOr<absl::string_view> raw_path = model_assets.GetPath();
  if (!raw_path.ok() || raw_path->empty()) {
    return false;
  }
  const absl::string_view clean_path = StripTrailingPathSeparators(*raw_path);
  absl::StatusOr<std::string> config_path = JoinPath(clean_path, "config.json");
  return config_path.ok() && FileExists(*config_path);
}

absl::StatusOr<std::unique_ptr<ModelResourcesHfDir>>
ModelResourcesHfDir::Create(const ModelAssets& model_assets) {
  ABSL_ASSIGN_OR_RETURN(const absl::string_view raw_path,
                        model_assets.GetPath());
  const absl::string_view path = StripTrailingPathSeparators(raw_path);
  if (path.empty()) {
    return absl::InvalidArgumentError(
        "ModelResourcesHfDir requires a non-empty model directory path.");
  }
  if (!model_assets.IsDirectory()) {
    return absl::InvalidArgumentError(
        absl::StrCat("ModelResourcesHfDir requires a directory path: ", path));
  }

  ABSL_ASSIGN_OR_RETURN(const json config,
                        ReadRequiredJsonObject(path, "config.json"));
  ABSL_ASSIGN_OR_RETURN(
      const auto root_tokenizer_config_file,
      ReadOptionalFile(path, "tokenizer_config.json",
                       /*check_tokenizer_compat=*/false));
  json root_tokenizer_config = json::object();
  std::optional<json> compat_tokenizer_config;
  if (root_tokenizer_config_file.has_value()) {
    ABSL_ASSIGN_OR_RETURN(root_tokenizer_config,
                          ParseJsonObject(root_tokenizer_config_file->first,
                                          root_tokenizer_config_file->second));
  } else {
    ABSL_ASSIGN_OR_RETURN(const std::string compat_dir,
                          JoinPath(path, kTokenizerCompatDir));
    ABSL_ASSIGN_OR_RETURN(
        compat_tokenizer_config,
        ReadOptionalJsonObject(compat_dir, "tokenizer_config.json",
                               /*check_tokenizer_compat=*/false));
  }
  const json& tokenizer_config = root_tokenizer_config_file.has_value()
                                     ? root_tokenizer_config
                                     : *compat_tokenizer_config;
  ABSL_ASSIGN_OR_RETURN(const json generation_config,
                        ReadOptionalJsonObject(path, "generation_config.json"));

  // Multimodal checkpoints keep the text decoder's settings in `text_config`.
  json text_config = json::object();
  if (const auto it = config.find("text_config");
      it != config.end() && it->is_object()) {
    text_config = *it;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::string model_type,
      OptionalStringField(config, "model_type", "config.json"));
  if (model_type.empty()) {
    ABSL_ASSIGN_OR_RETURN(model_type,
                          OptionalStringField(text_config, "model_type",
                                              "config.json.text_config"));
  }

  proto::LlmMetadata metadata;
  const auto add_bos_it = tokenizer_config.find("add_bos_token");
  const bool add_bos_token = add_bos_it == tokenizer_config.end() ||
                             !add_bos_it->is_boolean() ||
                             add_bos_it->get<bool>();
  if (add_bos_token) {
    if (std::optional<std::string> bos =
            TokenString(tokenizer_config, "bos_token")) {
      metadata.mutable_start_token()->set_token_str(*std::move(bos));
    } else if (tokenizer_config.find("bos_token") == tokenizer_config.end()) {
      // Fall back to numeric `bos_token_id` only when `tokenizer_config.json`
      // omits `bos_token` (rather than explicitly setting `"bos_token": null`).
      std::optional<int> bos_id =
          NonNegativeInt(generation_config, "bos_token_id");
      if (!bos_id.has_value()) {
        bos_id = NonNegativeInt(config, "bos_token_id");
      }
      if (!bos_id.has_value()) {
        bos_id = NonNegativeInt(text_config, "bos_token_id");
      }
      if (bos_id.has_value()) {
        metadata.mutable_start_token()->mutable_token_ids()->add_ids(*bos_id);
      }
    }
  }

  std::vector<int> eos_ids;
  AppendEosTokenIds(generation_config, eos_ids);
  AppendEosTokenIds(config, eos_ids);
  AppendEosTokenIds(text_config, eos_ids);
  absl::flat_hash_set<int> seen_eos_ids;
  for (const int id : eos_ids) {
    if (seen_eos_ids.insert(id).second) {
      metadata.add_stop_tokens()->mutable_token_ids()->add_ids(id);
    }
  }
  if (std::optional<std::string> eos =
          TokenString(tokenizer_config, "eos_token")) {
    metadata.add_stop_tokens()->set_token_str(*std::move(eos));
  }

  const int max_positions =
      std::max(PositiveInt(config, "max_position_embeddings"),
               PositiveInt(text_config, "max_position_embeddings"));
  const int max_num_tokens = max_positions > 0
                                 ? std::min(max_positions, kDefaultMaxNumTokens)
                                 : kDefaultMaxNumTokens;
  metadata.set_max_num_tokens(max_num_tokens);

  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::string> chat_template,
      ChatTemplate(path, root_tokenizer_config, compat_tokenizer_config));
  if (chat_template.has_value()) {
    metadata.set_jinja_prompt_template(*std::move(chat_template));
  }
  PopulateLlmMetadataForModelType(model_type, metadata);

  return absl::WrapUnique(new ModelResourcesHfDir(
      std::string(path), std::move(model_type), std::move(metadata)));
}

void PopulateLlmMetadataForModelType(absl::string_view model_type,
                                     proto::LlmMetadata& metadata) {
  if (IsQwen4ModelType(model_type)) {
    metadata.mutable_llm_model_type()->mutable_qwen4();
    metadata.set_supports_thinking(true);
    auto* thought = metadata.add_channels();
    thought->set_channel_name("thought");
    thought->set_start("<think>");
    thought->set_end("</think>");
    thought->set_is_reasoning_channel(true);
    metadata.set_supports_function_calling(true);
    auto* tool_call = metadata.mutable_tool_call_config();
    tool_call->set_fence_start("<tool_call>");
    tool_call->set_fence_end("</tool_call>");
    auto* regex_syntax = tool_call->mutable_regex_syntax();
    regex_syntax->set_tool_call_regex(
        "(?s)<function=([^>\\n]+)>(.*?)</function>");
    regex_syntax->set_argument_regex(
        "(?s)<parameter=([^>\\n]+)>\\n?(.*?)\\n?</parameter>");
    return;
  }
  metadata.mutable_llm_model_type()->mutable_generic_model();
}

ModelResourcesHfDir::ModelResourcesHfDir(std::string model_dir,
                                         std::string model_type,
                                         proto::LlmMetadata llm_metadata)
    : model_dir_(std::move(model_dir)),
      model_type_(std::move(model_type)),
      llm_metadata_(std::move(llm_metadata)) {}

absl::StatusOr<std::unique_ptr<Tokenizer>> ModelResourcesHfDir::GetTokenizer() {
  ABSL_ASSIGN_OR_RETURN(const std::string compat_dir,
                        JoinPath(model_dir_, kTokenizerCompatDir));
  ABSL_ASSIGN_OR_RETURN(const std::string hf_tok_path,
                        JoinPath(model_dir_, "tokenizer.json"));
  ABSL_ASSIGN_OR_RETURN(const std::string compat_hf_tok_path,
                        JoinPath(compat_dir, "tokenizer.json"));
  absl::Status hf_unimplemented_status;
  for (const std::string& candidate : {hf_tok_path, compat_hf_tok_path}) {
    if (!FileExists(candidate)) {
      continue;
    }
    absl::StatusOr<std::unique_ptr<Tokenizer>> tokenizer =
        litert::support::HuggingFaceTokenizer::CreateFromFile(candidate);
    if (tokenizer.ok()) {
      return std::move(*tokenizer);
    }
    if (!absl::IsUnimplemented(tokenizer.status())) {
      return tokenizer.status();
    }
    hf_unimplemented_status = tokenizer.status();
    break;
  }

  ABSL_ASSIGN_OR_RETURN(const std::string spm_tok_path,
                        JoinPath(model_dir_, "tokenizer.model"));
  ABSL_ASSIGN_OR_RETURN(const std::string compat_spm_tok_path,
                        JoinPath(compat_dir, "tokenizer.model"));
  for (const std::string& candidate : {spm_tok_path, compat_spm_tok_path}) {
    if (!FileExists(candidate)) {
      continue;
    }
#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Tokenizer> tokenizer,
        litert::support::SentencePieceTokenizer::CreateFromFile(candidate));
    return tokenizer;
#else
    return absl::UnimplementedError(
        "SentencePieceTokenizer is disabled via "
        "--define=DISABLE_SENTENCEPIECE_TOKENIZER=1.");
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER
  }

  if (!hf_unimplemented_status.ok()) {
    return hf_unimplemented_status;
  }
  return absl::NotFoundError(absl::StrCat(
      "Neither tokenizer.json nor tokenizer.model found in ", model_dir_));
}

LITERT_LM_REGISTER_MODEL_RESOURCES(
    ModelResourcesHfDir::kFormatName, &ModelResourcesHfDir::CanLoad,
    [](const ModelAssets& model_assets)
        -> absl::StatusOr<std::unique_ptr<ModelResources>> {
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ModelResourcesHfDir> resources,
                            ModelResourcesHfDir::Create(model_assets));
      return std::unique_ptr<ModelResources>(std::move(resources));
    });

}  // namespace litert::lm
