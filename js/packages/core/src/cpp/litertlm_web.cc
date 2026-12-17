/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Without this ifdef, presubmits will fail when compiling this for non-web
// platforms.

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/bind.h>
#include <webgpu/webgpu.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "research/drishti/app/pursuit/wasm/wasm_logging.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "js/packages/core/src/cpp/readable_stream_data_stream.h"
#include "js/packages/core/src/cpp/status_to_val.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/core/embedding_engine_impl.h"
#include "runtime/engine/embedding_engine.h"
#include "runtime/engine/embedding_engine_settings.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/embedding/embedding_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/data_stream.h"

using emscripten::optional_override;
using emscripten::val;

namespace litertlm_web {

namespace {

EM_JS_DEPS(take_preinitialized_webgpu_device_id_deps, "$WebGPU");

EM_JS(std::uintptr_t, TakePreinitializedWebGpuDeviceId, (), {
  if (typeof WebGPU === 'undefined') {
    return 0;
  }
  const device_id = WebGPU.preinitializedDeviceId;
  WebGPU.preinitializedDeviceId = undefined;
  return device_id || 0;
});

}  // namespace

void SetupLogging() { drishti::wasm::InitializeLog(); }

// Clears emdawnwebgpu's cached preinitialized device handle and releases the
// two internal references held by emscripten_webgpu_get_device() (one from
// WebGPU.importJsDevice() and one extra AddRef). Any live C++ consumers retain
// their own wgpu::Device references until destroyed, after which the old
// wrapper and its JS object table entries are freed.
void ResetPreinitializedWebGpuDevice() {
  std::uintptr_t device_id = TakePreinitializedWebGpuDeviceId();
  if (device_id != 0) {
    WGPUDevice device = reinterpret_cast<WGPUDevice>(device_id);
    // TODO: b/590036395 - Replace this manual double release with an official
    // emdawnwebgpu reset/release helper if one is added.
    // emscripten_webgpu_get_device() acquires two cached references on first
    // call (one from WebGPU.importJsDevice() and one extra AddRef), so both
    // must be released here to avoid leaking the old wrapper after clearing
    // WebGPU.preinitializedDeviceId.
    wgpuDeviceRelease(device);  // Balances WebGPU.importJsDevice().
    wgpuDeviceRelease(device);  // Balances emscripten_webgpu_get_device AddRef.
  }
}

/**
 * Fill the prefill_batch_sizes field in AdvancedSettings from the given JS
 * array.
 */
void setPrefills(litert::lm::AdvancedSettings& advanced_settings,
                 val prefill_batch_sizes) {
  // embind does not have a builtin binding for std::set, so we use a manual
  // conversion to JS array and back to std::set.
  val js_array = val::global("Array").call<val>("from", prefill_batch_sizes);
  std::vector<int> prefill_batch_sizes_vec =
      emscripten::vecFromJSArray<int>(js_array);
  advanced_settings.prefill_batch_sizes.clear();
  for (int size : prefill_batch_sizes_vec) {
    advanced_settings.prefill_batch_sizes.insert(size);
  }
}

/**
 * Get the prefill_batch_sizes field in AdvancedSettings as a JS array.
 */
val getPrefills(const litert::lm::AdvancedSettings& advanced_settings) {
  val jsArray = val::global("Array").new_();
  for (int prefill_batch_size : advanced_settings.prefill_batch_sizes) {
    jsArray.call<void>("push", prefill_batch_size);
  }
  return jsArray;
}

struct JsBenchmarkInfo {
  double initTimeInSecond = 0.0;
  double lastPrefillTokensPerSecond = 0.0;
  int lastPrefillTokenCount = 0;
  double lastDecodeTokensPerSecond = 0.0;
  int lastDecodeTokenCount = 0;
  double timeToFirstTokenInSecond = 0.0;
  double initToFirstTokenTimeInSecond = 0.0;
  int maxNumTokens = 0;
  // Speculative decoding (MTP) stats, accumulated over all decode turns since
  // the first decode turn. All zero if speculative decoding was not used.
  int mtpRounds = 0;
  int mtpDraftedTokens = 0;
  int mtpAcceptedTokens = 0;
  int mtpEmittedTokens = 0;
  // Number of plain (non-speculative) decode steps, including the steps that
  // re-prime the MTP drafter.
  int plainDecodeSteps = 0;
};

// Parses an InputOverflowStrategy from a JS value. Accepts an embind enum
// element (`{value: n}`) or a plain number.
static absl::StatusOr<litert::lm::InputOverflowStrategy>
ParseInputOverflowStrategy(emscripten::val overflow_val) {
  emscripten::val num_val = overflow_val.hasOwnProperty("value")
                                ? overflow_val["value"]
                                : overflow_val;
  if (!num_val.isNumber()) {
    return absl::InvalidArgumentError(
        "inputOverflowStrategy must be a valid InputOverflowStrategy.");
  }
  double val_double = num_val.as<double>();
  for (litert::lm::InputOverflowStrategy strategy : {
           litert::lm::InputOverflowStrategy::kChunkAndAverage,
           litert::lm::InputOverflowStrategy::kTruncate,
           litert::lm::InputOverflowStrategy::kError,
       }) {
    if (static_cast<double>(strategy) == val_double) {
      return strategy;
    }
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown InputOverflowStrategy: ", val_double));
}

static absl::StatusOr<litert::lm::EmbeddingOptions> ParseEmbeddingOptions(
    emscripten::val options_val) {
  litert::lm::EmbeddingOptions options;
  if (!options_val.isUndefined() && !options_val.isNull()) {
    auto normalize_val = options_val["normalize"];
    if (!normalize_val.isUndefined() && !normalize_val.isNull()) {
      options.normalize = normalize_val.as<bool>();
    }
    auto insert_special_tokens_val = options_val["insertSpecialTokens"];
    if (!insert_special_tokens_val.isUndefined() &&
        !insert_special_tokens_val.isNull()) {
      options.insert_special_tokens = insert_special_tokens_val.as<bool>();
    }
    auto overflow_val = options_val["inputOverflowStrategy"];
    if (!overflow_val.isUndefined() && !overflow_val.isNull()) {
      ABSL_ASSIGN_OR_RETURN(options.input_overflow_strategy,
                            ParseInputOverflowStrategy(overflow_val));
    }
    auto vision_tokens_val = options_val["visionTokensPerImage"];
    if (!vision_tokens_val.isUndefined() && !vision_tokens_val.isNull()) {
      options.vision_tokens_per_image = vision_tokens_val.as<int>();
    }
    auto output_size_val = options_val["outputSize"];
    if (!output_size_val.isUndefined() && !output_size_val.isNull()) {
      options.output_size = output_size_val.as<int>();
    }
  }
  return options;
}

// Parses an optional Backend from a JS value. Accepts undefined/null (returns
// std::nullopt), an embind enum element (`{value: n}`), or a plain number.
static std::optional<litert::lm::Backend> OptionalBackendFromVal(
    emscripten::val backend_val) {
  if (backend_val.isUndefined() || backend_val.isNull()) {
    return std::nullopt;
  }
  int val_int = 0;
  if (backend_val.hasOwnProperty("value")) {
    val_int = backend_val["value"].as<int>();
  } else {
    val_int = backend_val.as<int>();
  }
  return static_cast<litert::lm::Backend>(val_int);
}

// Parses an optional ThinkingConfig from a JS value. Accepts undefined/null
// (returns std::nullopt) or an object with optional `enableThinking` (defaults
// to true) and `thinkingTokenBudget` (defaults to -1, must be a 32-bit integer
// >= -1).
static absl::StatusOr<std::optional<litert::lm::ThinkingConfig>>
ParseOptionalThinkingConfig(emscripten::val thinking_config_val) {
  if (thinking_config_val.isUndefined() || thinking_config_val.isNull()) {
    return std::nullopt;
  }
  if (thinking_config_val.typeOf().as<std::string>() != "object" ||
      thinking_config_val.isArray()) {
    return absl::InvalidArgumentError("thinkingConfig must be an object.");
  }
  bool enable_thinking = true;
  emscripten::val enable_val = thinking_config_val["enableThinking"];
  if (!enable_val.isUndefined() && !enable_val.isNull()) {
    if (enable_val.typeOf().as<std::string>() != "boolean") {
      return absl::InvalidArgumentError(
          "thinkingConfig.enableThinking must be a boolean.");
    }
    enable_thinking = enable_val.as<bool>();
  }
  int thinking_token_budget = -1;
  emscripten::val budget_val = thinking_config_val["thinkingTokenBudget"];
  if (!budget_val.isUndefined() && !budget_val.isNull()) {
    if (!budget_val.isNumber()) {
      return absl::InvalidArgumentError(
          "thinkingConfig.thinkingTokenBudget must be a 32-bit integer >= -1.");
    }
    double budget_double = budget_val.as<double>();
    if (!std::isfinite(budget_double) ||
        std::trunc(budget_double) != budget_double || budget_double < -1 ||
        budget_double > static_cast<double>(std::numeric_limits<int>::max())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "thinkingConfig.thinkingTokenBudget must be a 32-bit integer >= -1 "
          "(-1 for unlimited, 0 for disabled, or > 0 for max thinking "
          "tokens), but got ",
          budget_double, "."));
    }
    thinking_token_budget = static_cast<int>(budget_double);
  }
  return litert::lm::ThinkingConfig(enable_thinking, thinking_token_budget);
}

// Builds the optional args for a SendMessage call. `visual_token_budget` <= 0
// means no budget. The budget caps the number of patches produced by the image
// preprocessor so the image fits in the selected vision encoder signatures.
static absl::StatusOr<litert::lm::OptionalArgs> MakeOptionalArgs(
    const litert::lm::Conversation& conversation, int visual_token_budget,
    emscripten::val thinking_config_val) {
  litert::lm::OptionalArgs optional_args;
  if (visual_token_budget > 0 && conversation.GetConfig()
                                     .GetSessionConfig()
                                     .GetLlmModelType()
                                     .has_gemma4()) {
    optional_args.args = litert::lm::Gemma4DataProcessorArguments{
        .visual_token_budget = visual_token_budget};
  }
  ABSL_ASSIGN_OR_RETURN(optional_args.thinking_config,
                        ParseOptionalThinkingConfig(thinking_config_val));
  return optional_args;
}

static absl::StatusOr<std::string> ReadBytesFromVal(emscripten::val data_val) {
  if (data_val.isUndefined() || data_val.isNull()) {
    return "";
  }
  if (data_val.instanceof(emscripten::val::global("Uint8Array"))) {
    size_t length = data_val["length"].as<size_t>();
    std::string result(length, '\0');
    emscripten::val memory_view = emscripten::val(emscripten::typed_memory_view(
        length, reinterpret_cast<uint8_t*>(result.data())));
    memory_view.call<void>("set", data_val);
    return result;
  }
  if (data_val.instanceof(emscripten::val::global("ArrayBuffer"))) {
    emscripten::val uint8_array =
        emscripten::val::global("Uint8Array").new_(data_val);
    size_t length = uint8_array["length"].as<size_t>();
    std::string result(length, '\0');
    emscripten::val memory_view = emscripten::val(emscripten::typed_memory_view(
        length, reinterpret_cast<uint8_t*>(result.data())));
    memory_view.call<void>("set", uint8_array);
    return result;
  }
  if (data_val.isString()) {
    return data_val.as<std::string>();
  }
  // Don't call `as<std::string>()` on other types: embind would throw a JS
  // exception from C++.
  return absl::InvalidArgumentError(
      "Data must be a string, Uint8Array, or ArrayBuffer.");
}

static std::vector<uint8_t> ReadByteVectorFromVal(emscripten::val data_val) {
  if (data_val.isUndefined() || data_val.isNull()) {
    return {};
  }
  emscripten::val uint8_array = data_val;
  if (data_val.instanceof(emscripten::val::global("ArrayBuffer"))) {
    uint8_array = emscripten::val::global("Uint8Array").new_(data_val);
  }
  size_t length = uint8_array["length"].as<size_t>();
  std::vector<uint8_t> result(length);
  if (length > 0) {
    emscripten::val memory_view =
        emscripten::val(emscripten::typed_memory_view(length, result.data()));
    memory_view.call<void>("set", uint8_array);
  }
  return result;
}

// Replaces each `blob_index` content part field in `message` with a `blob`
// field holding the bytes of `blobs_val[blob_index]`.
static absl::Status AttachBlobsToSingleMessage(nlohmann::ordered_json& message,
                                               emscripten::val blobs_val) {
  if (!message.is_object() || !message.contains("content") ||
      !message["content"].is_array()) {
    return absl::OkStatus();
  }
  const size_t num_blobs = blobs_val["length"].as<size_t>();
  for (auto& part : message["content"]) {
    if (!part.is_object() || !part.contains("blob_index")) {
      continue;
    }
    if (!part["blob_index"].is_number_unsigned()) {
      return absl::InvalidArgumentError(
          absl::StrCat("blob_index must be a non-negative integer, got: ",
                       part["blob_index"].dump()));
    }
    const size_t index = part["blob_index"].get<size_t>();
    if (index >= num_blobs) {
      return absl::InvalidArgumentError(absl::StrCat(
          "blob_index ", index, " is out of range for ", num_blobs, " blobs."));
    }
    part.erase("blob_index");
    part["blob"] =
        nlohmann::ordered_json::binary(ReadByteVectorFromVal(blobs_val[index]));
  }
  return absl::OkStatus();
}

// Parses `json` without aborting on invalid input. This build has no C++
// exception support, so nlohmann::json's throwing parse would abort.
static absl::StatusOr<nlohmann::ordered_json> ParseJson(
    absl::string_view json, absl::string_view description) {
  auto parsed = nlohmann::ordered_json::parse(json, /*cb=*/nullptr,
                                              /*allow_exceptions=*/false);
  if (parsed.is_discarded()) {
    return absl::InvalidArgumentError(
        absl::StrCat(description, " is not valid JSON."));
  }
  return parsed;
}

static absl::StatusOr<nlohmann::ordered_json> ParseMessageJsonWithBlobs(
    const std::string& message_json, emscripten::val blobs_val) {
  ABSL_ASSIGN_OR_RETURN(auto message, ParseJson(message_json, "Message"));
  if (blobs_val.isUndefined() || blobs_val.isNull()) {
    return message;
  }
  ABSL_RETURN_IF_ERROR(AttachBlobsToSingleMessage(message, blobs_val));
  return message;
}

static absl::StatusOr<litert::lm::OptionalArgs> ParseExtraContextOptionalArgs(
    absl::string_view extra_context_json) {
  litert::lm::OptionalArgs optional_args;
  if (extra_context_json.empty()) {
    return optional_args;
  }
  ABSL_ASSIGN_OR_RETURN(nlohmann::ordered_json extra_context,
                        ParseJson(extra_context_json, "Extra context"));
  if (!extra_context.is_object()) {
    return absl::InvalidArgumentError("Extra context must be a JSON object.");
  }
  optional_args.extra_context = std::move(extra_context);
  return optional_args;
}

static absl::StatusOr<std::vector<litert::lm::InputData>> ParseInputData(
    emscripten::val input_val) {
  std::vector<litert::lm::InputData> contents;
  if (input_val.isUndefined() || input_val.isNull()) {
    return contents;
  }

  auto parse_single_item = [&](emscripten::val item) -> absl::Status {
    if (item.isString()) {
      contents.push_back(litert::lm::InputText(item.as<std::string>()));
      return absl::OkStatus();
    }
    if (item.typeOf().as<std::string>() == "object") {
      std::string type = "text";
      if (item.hasOwnProperty("type") && item["type"].isString()) {
        type = item["type"].as<std::string>();
      }
      if (type == "text") {
        std::string text = "";
        if (item.hasOwnProperty("text") && item["text"].isString()) {
          text = item["text"].as<std::string>();
        }
        contents.push_back(litert::lm::InputText(std::move(text)));
      } else if (type == "image" || type == "audio") {
        if (!item.hasOwnProperty("data") || item["data"].isNull() ||
            item["data"].isUndefined()) {
          return absl::InvalidArgumentError(
              absl::StrCat(type, " content part must have data."));
        }
        std::string bytes;
        emscripten::val data = item["data"];
        if (data.isString()) {
          if (!absl::Base64Unescape(data.as<std::string>(), &bytes)) {
            return absl::InvalidArgumentError(
                absl::StrCat("Failed to decode base64 data for ", type, "."));
          }
        } else {
          ABSL_ASSIGN_OR_RETURN(bytes, ReadBytesFromVal(data));
        }
        if (type == "image") {
          contents.push_back(litert::lm::InputImage(std::move(bytes)));
        } else {
          contents.push_back(litert::lm::InputAudio(std::move(bytes)));
        }
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported content type: ", type));
      }
      return absl::OkStatus();
    }
    return absl::InvalidArgumentError("Input item must be string or object.");
  };

  if (input_val.isArray()) {
    size_t length = input_val["length"].as<size_t>();
    for (size_t i = 0; i < length; ++i) {
      ABSL_RETURN_IF_ERROR(parse_single_item(input_val[i]));
    }
  } else {
    ABSL_RETURN_IF_ERROR(parse_single_item(input_val));
  }
  return contents;
}

#ifdef LITERTLM_WASM_JSPI
#define LITERTLM_EM_ASYNC , emscripten::async()
#else
#define LITERTLM_EM_ASYNC
#endif

// Bindings that can fail return an `emscripten::val` holding either the result
// or a JS Error (see status_to_val.h). They must never throw from C++.
EMSCRIPTEN_BINDINGS(litertlm_web) {
  emscripten::function("setupLogging", &SetupLogging);
  emscripten::function("resetPreinitializedWebGpuDevice",
                       &ResetPreinitializedWebGpuDevice);

  emscripten::enum_<litert::lm::Backend>("Backend")
      .value("UNSPECIFIED", litert::lm::Backend::UNSPECIFIED)
      .value("GPU_ARTISAN", litert::lm::Backend::GPU_ARTISAN)
      .value("CPU", litert::lm::Backend::CPU)
      .value("GPU", litert::lm::Backend::GPU)
      .value("GOOGLE_TENSOR_ARTISAN",
             litert::lm::Backend::GOOGLE_TENSOR_ARTISAN)
      .value("NPU", litert::lm::Backend::NPU);

  emscripten::enum_<litert::lm::ActivationDataType>("ActivationDataType")
      .value("FLOAT32", litert::lm::ActivationDataType::FLOAT32)
      .value("FLOAT16", litert::lm::ActivationDataType::FLOAT16)
      .value("INT16", litert::lm::ActivationDataType::INT16)
      .value("INT8", litert::lm::ActivationDataType::INT8);
  emscripten::register_optional<litert::lm::ActivationDataType>();

  emscripten::enum_<litert::lm::KvCacheType>("KvCacheType")
      .value("DEFAULT", litert::lm::KvCacheType::DEFAULT)
      .value("INT8", litert::lm::KvCacheType::INT8);

  emscripten::class_<litert::lm::ModelAssets>("ModelAssets")
      .class_function(
          "createStreaming",
          optional_override(
              [](std::shared_ptr<litert::lm::ReadableStreamDataStream>
                     data_stream) {
                return StatusOrToVal(
                    litert::lm::ModelAssets::Create(data_stream));
              }));

  emscripten::enum_<litert::lm::SpeculativeDecodingMode>(
      "SpeculativeDecodingMode")
      .value("OFF", litert::lm::SpeculativeDecodingMode::kOff)
      .value("ON", litert::lm::SpeculativeDecodingMode::kOn)
      .value("ADAPTIVE", litert::lm::SpeculativeDecodingMode::kAdaptive);
  emscripten::register_optional<litert::lm::SpeculativeDecodingMode>();
  emscripten::register_optional<float>();
  // Unset fields are undefined in JS. Both fields must be present (possibly
  // undefined) when passing this object to C++.
  emscripten::value_object<litert::lm::SpeculativeDecodingConfig>(
      "SpeculativeDecodingConfig")
      .field("mode", &litert::lm::SpeculativeDecodingConfig::mode)
      .field("lenience", &litert::lm::SpeculativeDecodingConfig::lenience);

  emscripten::class_<litert::lm::EngineSettings>("EngineSettings")
      .class_function(
          "createDefault",
          optional_override([](litert::lm::ModelAssets model_assets,
                               litert::lm::Backend backend) {
            return StatusOrToVal(litert::lm::EngineSettings::CreateDefault(
                std::move(model_assets), backend));
          }) LITERTLM_EM_ASYNC)
      .class_function(
          "createDefaultMultimodal",
          optional_override([](litert::lm::ModelAssets model_assets,
                               litert::lm::Backend backend,
                               emscripten::val vision_backend_val,
                               emscripten::val audio_backend_val) {
            return StatusOrToVal(
                [&]() -> absl::StatusOr<litert::lm::EngineSettings> {
                  ABSL_ASSIGN_OR_RETURN(
                      auto settings,
                      litert::lm::EngineSettings::CreateDefault(
                          std::move(model_assets), backend,
                          OptionalBackendFromVal(vision_backend_val),
                          OptionalBackendFromVal(audio_backend_val)));
                  // Caching is not supported in JS.
                  if (settings.GetVisionExecutorSettings().has_value()) {
                    settings.GetMutableVisionExecutorSettings()->SetCacheDir(
                        ":nocache");
                  }
                  if (settings.GetAudioExecutorSettings().has_value()) {
                    settings.GetMutableAudioExecutorSettings()->SetCacheDir(
                        ":nocache");
                  }
                  return settings;
                }());
          }) LITERTLM_EM_ASYNC)
      .function("getVisionBackend",
                optional_override([](const litert::lm::EngineSettings& settings)
                                      -> emscripten::val {
                  const auto& vision_settings =
                      settings.GetVisionExecutorSettings();
                  if (!vision_settings.has_value()) {
                    return emscripten::val::undefined();
                  }
                  return emscripten::val(vision_settings->GetBackend());
                }))
      .function(
          "getMutableVisionExecutorSettings",
          optional_override([](litert::lm::EngineSettings& settings)
                                -> litert::lm::ExecutorSettingsBase* {
            auto& vision_settings = settings.GetMutableVisionExecutorSettings();
            return vision_settings.has_value() ? &*vision_settings : nullptr;
          }),
          emscripten::allow_raw_pointers(),
          emscripten::return_value_policy::reference())
      .function("getAudioBackend",
                optional_override([](const litert::lm::EngineSettings& settings)
                                      -> emscripten::val {
                  const auto& audio_settings =
                      settings.GetAudioExecutorSettings();
                  if (!audio_settings.has_value()) {
                    return emscripten::val::undefined();
                  }
                  return emscripten::val(audio_settings->GetBackend());
                }))
      .function(
          "getMutableAudioExecutorSettings",
          optional_override([](litert::lm::EngineSettings& settings)
                                -> litert::lm::ExecutorSettingsBase* {
            auto& audio_settings = settings.GetMutableAudioExecutorSettings();
            return audio_settings.has_value() ? &*audio_settings : nullptr;
          }),
          emscripten::allow_raw_pointers(),
          emscripten::return_value_policy::reference())
      .function("getMaxVisionTokensPerImage",
                &litert::lm::EngineSettings::GetMaxVisionTokensPerImage)
      .function("setMaxVisionTokensPerImage",
                &litert::lm::EngineSettings::SetMaxVisionTokensPerImage)
      .function("getMinVisionTokensPerImage",
                &litert::lm::EngineSettings::GetMinVisionTokensPerImage)
      .function("setMinVisionTokensPerImage",
                &litert::lm::EngineSettings::SetMinVisionTokensPerImage)
      .function("getParallelFileSectionLoading",
                &litert::lm::EngineSettings::GetParallelFileSectionLoading)
      .function("setParallelFileSectionLoading",
                &litert::lm::EngineSettings::SetParallelFileSectionLoading)
      .function("getSingleThreadedExecution",
                &litert::lm::EngineSettings::GetSingleThreadedExecution)
      .function("setSingleThreadedExecution",
                &litert::lm::EngineSettings::SetSingleThreadedExecution)
      .function("isBenchmarkEnabled",
                &litert::lm::EngineSettings::IsBenchmarkEnabled)
      .function("enableBenchmark",
                optional_override([](litert::lm::EngineSettings& settings) {
                  settings.GetMutableBenchmarkParams();
                }))
      .function(
          "getSpeculativeDecodingConfig",
          optional_override([](const litert::lm::EngineSettings& settings) {
            return settings.GetSpeculativeDecodingConfig();
          }))
      .function("setSpeculativeDecodingConfig",
                &litert::lm::EngineSettings::SetSpeculativeDecodingConfig)
      .function("getMutableMainExecutorSettings",
                &litert::lm::EngineSettings::GetMutableMainExecutorSettings,
                emscripten::return_value_policy::reference());

  emscripten::value_object<litert::lm::CpuConfig>("CpuConfig")
      .field("kv_increment_size", &litert::lm::CpuConfig::kv_increment_size)
      .field("prefill_chunk_size", &litert::lm::CpuConfig::prefill_chunk_size)
      .field("number_of_threads", &litert::lm::CpuConfig::number_of_threads);
  emscripten::value_object<litert::lm::GpuConfig>("GpuConfig")
      .field("max_top_k", &litert::lm::GpuConfig::max_top_k)
      .field("external_tensor_mode",
             &litert::lm::GpuConfig::external_tensor_mode);

  emscripten::register_vector<uint32_t>("VectorUint32");
  emscripten::value_object<litert::lm::GpuArtisanConfig>("GpuArtisanConfig")
      .field("num_output_candidates",
             &litert::lm::GpuArtisanConfig::num_output_candidates)
      .field("wait_for_weight_uploads",
             &litert::lm::GpuArtisanConfig::wait_for_weight_uploads)
      .field("num_decode_steps_per_sync",
             &litert::lm::GpuArtisanConfig::num_decode_steps_per_sync)
      .field("sequence_batch_size",
             &litert::lm::GpuArtisanConfig::sequence_batch_size)
      .field("supported_lora_ranks",
             &litert::lm::GpuArtisanConfig::supported_lora_ranks)
      .field("max_top_k", &litert::lm::GpuArtisanConfig::max_top_k)
      .field("enable_decode_logits",
             &litert::lm::GpuArtisanConfig::enable_decode_logits)
      .field("enable_external_embeddings",
             &litert::lm::GpuArtisanConfig::enable_external_embeddings)
      .field("use_submodel", &litert::lm::GpuArtisanConfig::use_submodel)
      .field("use_autosized_ringbuffers",
             &litert::lm::GpuArtisanConfig::use_autosized_ringbuffers)
      .field("head_chunked_attention_mib",
             &litert::lm::GpuArtisanConfig::head_chunked_attention_mib)
      .field("kv_cache_type", &litert::lm::GpuArtisanConfig::kv_cache_type)
      .field("num_draft_tokens",
             &litert::lm::GpuArtisanConfig::num_draft_tokens);

  emscripten::value_object<litert::lm::AdvancedSettings>("AdvancedSettings")
      .field("prefill_batch_sizes", &getPrefills, &setPrefills)
      .field("num_output_candidates",
             &litert::lm::AdvancedSettings::num_output_candidates)
      .field("configure_magic_numbers",
             &litert::lm::AdvancedSettings::configure_magic_numbers)
      .field("verify_magic_numbers",
             &litert::lm::AdvancedSettings::verify_magic_numbers)
      .field("clear_kv_cache_before_prefill",
             &litert::lm::AdvancedSettings::clear_kv_cache_before_prefill)
      .field("num_logits_to_print_after_decode",
             &litert::lm::AdvancedSettings::num_logits_to_print_after_decode)
      .field("gpu_madvise_original_shared_tensors",
             &litert::lm::AdvancedSettings::gpu_madvise_original_shared_tensors)
      .field("is_benchmark", &litert::lm::AdvancedSettings::is_benchmark)
      .field("preferred_device_substr",
             &litert::lm::AdvancedSettings::preferred_device_substr)
      .field("num_threads_to_upload",
             &litert::lm::AdvancedSettings::num_threads_to_upload)
      .field("num_threads_to_compile",
             &litert::lm::AdvancedSettings::num_threads_to_compile)
      .field("convert_weights_on_gpu",
             &litert::lm::AdvancedSettings::convert_weights_on_gpu)
      .field("optimize_shader_compilation",
             &litert::lm::AdvancedSettings::optimize_shader_compilation)
      .field("share_constant_tensors",
             &litert::lm::AdvancedSettings::share_constant_tensors);

  emscripten::register_optional<litert::lm::AdvancedSettings>();
  emscripten::function("createDefaultAdvancedSettings", optional_override([]() {
                         return litert::lm::AdvancedSettings();
                       }));

  emscripten::class_<litert::lm::ExecutorSettingsBase>("ExecutorSettingsBase")
      .function("getCacheDir", &litert::lm::ExecutorSettingsBase::GetCacheDir)
      .function("setCacheDir", &litert::lm::ExecutorSettingsBase::SetCacheDir)
      .function("getBackend", &litert::lm::ExecutorSettingsBase::GetBackend)
      .function("getActivationDataType",
                optional_override(
                    [](const litert::lm::ExecutorSettingsBase& settings) {
                      return settings.GetActivationDataType();
                    }))
      .function("setActivationDataType",
                &litert::lm::ExecutorSettingsBase::SetActivationDataType);

  emscripten::class_<litert::lm::LlmExecutorSettings,
                     emscripten::base<litert::lm::ExecutorSettingsBase>>(
      "LlmExecutorSettings")
      .function("getMaxNumTokens",
                &litert::lm::LlmExecutorSettings::GetMaxNumTokens)
      .function("setMaxNumTokens",
                &litert::lm::LlmExecutorSettings::SetMaxNumTokens)
      .function("getMaxNumImages",
                &litert::lm::LlmExecutorSettings::GetMaxNumImages)
      .function("setMaxNumImages",
                &litert::lm::LlmExecutorSettings::SetMaxNumImages)
      .function("getBackendConfigCpu",
                optional_override(
                    [](litert::lm::LlmExecutorSettings& executor_settings) {
                      return StatusOrToVal(
                          executor_settings
                              .GetBackendConfig<litert::lm::CpuConfig>());
                    }))
      .function("setBackendConfigCpu",
                optional_override(
                    [](litert::lm::LlmExecutorSettings& executor_settings,
                       litert::lm::CpuConfig cpu_config) {
                      executor_settings.SetBackendConfig(std::move(cpu_config));
                    }))
      .function("getBackendConfigGpu",
                optional_override(
                    [](litert::lm::LlmExecutorSettings& executor_settings) {
                      return StatusOrToVal(
                          executor_settings
                              .GetBackendConfig<litert::lm::GpuConfig>());
                    }))
      .function("setBackendConfigGpu",
                optional_override(
                    [](litert::lm::LlmExecutorSettings& executor_settings,
                       litert::lm::GpuConfig gpu_config) {
                      executor_settings.SetBackendConfig(std::move(gpu_config));
                    }))
      .function(
          "getBackendConfigGpuArtisan",
          optional_override(
              [](litert::lm::LlmExecutorSettings& executor_settings) {
                return StatusOrToVal(
                    executor_settings
                        .GetBackendConfig<litert::lm::GpuArtisanConfig>());
              }))
      .function("setBackendConfigGpuArtisan",
                optional_override(
                    [](litert::lm::LlmExecutorSettings& executor_settings,
                       litert::lm::GpuArtisanConfig gpu_artisan_config) {
                      executor_settings.SetBackendConfig(
                          std::move(gpu_artisan_config));
                    }))
      .function("setSamplerBackend",
                &litert::lm::LlmExecutorSettings::SetSamplerBackend)
      .function("getSamplerBackend",
                &litert::lm::LlmExecutorSettings::GetSamplerBackend)
      .function("setAdvancedSettings",
                &litert::lm::LlmExecutorSettings::SetAdvancedSettings)
      .function("getAdvancedSettings",
                &litert::lm::LlmExecutorSettings::GetAdvancedSettings);

  emscripten::class_<litert::lm::Engine>("Engine")
      .class_function(
          "createEngine",
          optional_override([](litert::lm::EngineSettings& engine_settings,
                               std::string input_prompt_as_hint = "") {
            return StatusOrToVal(litert::lm::EngineFactory::Create(
                litert::lm::EngineFactory::EngineType::
                    kAdvancedLiteRTCompiledModel,
                engine_settings, input_prompt_as_hint));
          }) LITERTLM_EM_ASYNC)
      .class_function(
          "createLegacyEngine",
          optional_override([](litert::lm::EngineSettings& engine_settings,
                               std::string input_prompt_as_hint = "") {
            return StatusOrToVal(litert::lm::EngineFactory::Create(
                litert::lm::EngineFactory::EngineType::kAdvancedLegacyTfLite,
                engine_settings, input_prompt_as_hint));
          }) LITERTLM_EM_ASYNC)
      // We intentionally copy this value since embind does not handle const
      // references well.
      .function("getEngineSettings", &litert::lm::Engine::GetEngineSettings)
      .function(
          "waitUntilDone", optional_override([](litert::lm::Engine& engine) {
            return StatusToVal(
                engine.WaitUntilDone(litert::lm::Engine::kDefaultTimeout));
          }) LITERTLM_EM_ASYNC)
      .function(
          "createSession",
          optional_override([](litert::lm::Engine& engine,
                               litert::lm::SessionConfig& session_config) {
            return StatusOrToVal(engine.CreateSession(session_config));
          }));

  emscripten::enum_<litert::lm::proto::SamplerParameters::Type>("SamplerType")
      .value("TYPE_UNSPECIFIED",
             litert::lm::proto::SamplerParameters::TYPE_UNSPECIFIED)
      .value("TOP_K", litert::lm::proto::SamplerParameters::TOP_K)
      .value("TOP_P", litert::lm::proto::SamplerParameters::TOP_P)
      .value("GREEDY", litert::lm::proto::SamplerParameters::GREEDY);

  emscripten::class_<litert::lm::proto::SamplerParameters>("SamplerParameters")
      .function("type", &litert::lm::proto::SamplerParameters::type)
      .function("setType", &litert::lm::proto::SamplerParameters::set_type)
      .function("k", &litert::lm::proto::SamplerParameters::k)
      .function("setK", &litert::lm::proto::SamplerParameters::set_k)
      .function("p", &litert::lm::proto::SamplerParameters::p)
      .function("setP", &litert::lm::proto::SamplerParameters::set_p)
      .function("temperature",
                &litert::lm::proto::SamplerParameters::temperature)
      .function("setTemperature",
                &litert::lm::proto::SamplerParameters::set_temperature)
      .function("seed", &litert::lm::proto::SamplerParameters::seed)
      .function("setSeed", &litert::lm::proto::SamplerParameters::set_seed);

  emscripten::register_vector<int>("VectorInt");
  emscripten::register_vector<std::vector<int>>("VectorVectorInt");
  emscripten::class_<litert::lm::SessionConfig>("SessionConfig")
      .class_function("createDefault",
                      &litert::lm::SessionConfig::CreateDefault,
                      emscripten::return_value_policy::take_ownership())
      .function("getAudioModalityEnabled",
                &litert::lm::SessionConfig::AudioModalityEnabled)
      .function("setAudioModalityEnabled",
                &litert::lm::SessionConfig::SetAudioModalityEnabled)
      .function("getVisionModalityEnabled",
                &litert::lm::SessionConfig::VisionModalityEnabled)
      .function("setVisionModalityEnabled",
                &litert::lm::SessionConfig::SetVisionModalityEnabled)
      .function("getMutableSamplerParams",
                &litert::lm::SessionConfig::GetMutableSamplerParams,
                emscripten::return_value_policy::reference())
      .function("getStopTokenIds", &litert::lm::SessionConfig::GetStopTokenIds)
      // Skipping getMutableStopTokenIds for now.
      .function("getStartTokenId", &litert::lm::SessionConfig::GetStartTokenId)
      .function("setStartTokenId", &litert::lm::SessionConfig::SetStartTokenId)
      .function("getNumOutputCandidates",
                &litert::lm::SessionConfig::GetNumOutputCandidates)
      .function("setNumOutputCandidates",
                &litert::lm::SessionConfig::SetNumOutputCandidates)
      .function("getSamplerBackend",
                &litert::lm::SessionConfig::GetSamplerBackend)
      .function("setSamplerBackend",
                &litert::lm::SessionConfig::SetSamplerBackend)
      // Skipping PromptTemplates for now.
      // Skipping LlmModelType for now.
      .function("getApplyPromptTemplateInSession",
                &litert::lm::SessionConfig::GetApplyPromptTemplateInSession)
      .function("setApplyPromptTemplateInSession",
                &litert::lm::SessionConfig::SetApplyPromptTemplateInSession)
      .function("getUseExternalSampler",
                &litert::lm::SessionConfig::UseExternalSampler)
      .function("setUseExternalSampler",
                &litert::lm::SessionConfig::SetUseExternalSampler)
      // Skipping ScopedLoraFile for now.
      .function("getMaxOutputTokens",
                &litert::lm::SessionConfig::GetMaxOutputTokens)
      .function("setMaxOutputTokens",
                &litert::lm::SessionConfig::SetMaxOutputTokens)
      .function("getSpeculativeDecodingConfig",
                optional_override([](const litert::lm::SessionConfig& config) {
                  return config.GetSpeculativeDecodingConfig();
                }))
      .function("setSpeculativeDecodingConfig",
                &litert::lm::SessionConfig::SetSpeculativeDecodingConfig);

  emscripten::class_<litert::lm::Engine::Session>("Session")
      // We intentionally copy this value since embind does not handle const
      // references well.
      .function("getSessionConfig",
                &litert::lm::Engine::Session::GetSessionConfig)
      .function(
          "runPrefill",
          optional_override([](litert::lm::Engine::Session& session,
                               val inputs_array) {
            // Embind does not support std::variant, so we use a JS array
            // instead of a std::vector<std::variant<...>> and parse the
            // inputs manually.
            if (!val::global("Array").call<bool>("isArray", inputs_array)) {
              return StatusToJsError(
                  absl::InvalidArgumentError("inputs_array must be an Array"));
            }
            int size = inputs_array["length"].as<int>();
            std::vector<litert::lm::InputData> inputs;
            inputs.reserve(size);
            for (int i = 0; i < size; ++i) {
              if (!inputs_array[i].isString()) {
                return StatusToJsError(absl::InvalidArgumentError(
                    absl::StrFormat("inputs_array[%d] must be a string", i)));
              }
              std::string input = inputs_array[i].as<std::string>();
              auto input_text = litert::lm::InputText(std::move(input));
              inputs.push_back(std::move(input_text));
            }
            return StatusToVal(session.RunPrefill(inputs));
          }) LITERTLM_EM_ASYNC)
      .function("runDecode",
                optional_override([](litert::lm::Engine::Session& session) {
                  return StatusOrToVal(session.RunDecode());
                }) LITERTLM_EM_ASYNC)
      .function("cancelProcess", &litert::lm::Engine::Session::CancelProcess)
      .function("clone",
                optional_override([](litert::lm::Engine::Session& session) {
                  return StatusOrToVal(session.Clone());
                }));

  emscripten::register_vector<std::string>("VectorString");

  emscripten::class_<litert::lm::Responses>("Responses")
      .function("getTexts", &litert::lm::Responses::GetTexts);

  emscripten::value_object<JsBenchmarkInfo>("BenchmarkInfo")
      .field("initTimeInSecond", &JsBenchmarkInfo::initTimeInSecond)
      .field("lastPrefillTokensPerSecond",
             &JsBenchmarkInfo::lastPrefillTokensPerSecond)
      .field("lastPrefillTokenCount", &JsBenchmarkInfo::lastPrefillTokenCount)
      .field("lastDecodeTokensPerSecond",
             &JsBenchmarkInfo::lastDecodeTokensPerSecond)
      .field("lastDecodeTokenCount", &JsBenchmarkInfo::lastDecodeTokenCount)
      .field("timeToFirstTokenInSecond",
             &JsBenchmarkInfo::timeToFirstTokenInSecond)
      .field("initToFirstTokenTimeInSecond",
             &JsBenchmarkInfo::initToFirstTokenTimeInSecond)
      .field("maxNumTokens", &JsBenchmarkInfo::maxNumTokens)
      .field("mtpRounds", &JsBenchmarkInfo::mtpRounds)
      .field("mtpDraftedTokens", &JsBenchmarkInfo::mtpDraftedTokens)
      .field("mtpAcceptedTokens", &JsBenchmarkInfo::mtpAcceptedTokens)
      .field("mtpEmittedTokens", &JsBenchmarkInfo::mtpEmittedTokens)
      .field("plainDecodeSteps", &JsBenchmarkInfo::plainDecodeSteps);

  emscripten::register_optional<bool>();

  emscripten::class_<litert::lm::ConversationConfig>("ConversationConfig")
      .class_function(
          "createDefault",
          optional_override([](const litert::lm::Engine& engine) {
            return StatusOrToVal(
                litert::lm::ConversationConfig::CreateDefault(engine));
          }))
      .class_function(
          "createCustom",
          optional_override(
              [](const litert::lm::Engine& engine,
                 const litert::lm::SessionConfig& session_config,
                 std::optional<bool> enable_constrained_decoding,
                 std::optional<bool> prefill_preface_on_init,
                 std::optional<bool> filter_channel_content_from_kv_cache,
                 std::string preface_json,
                 emscripten::val thinking_config_val) {
                return StatusOrToVal(
                    [&]() -> absl::StatusOr<litert::lm::ConversationConfig> {
                      litert::lm::ConversationConfig::Builder builder;
                      builder.SetSessionConfig(session_config);
                      if (enable_constrained_decoding.has_value()) {
                        builder.SetEnableConstrainedDecoding(
                            *enable_constrained_decoding);
                      }
                      if (prefill_preface_on_init.has_value()) {
                        builder.SetPrefillPrefaceOnInit(
                            *prefill_preface_on_init);
                      }
                      if (filter_channel_content_from_kv_cache.has_value()) {
                        builder.SetFilterChannelContentFromKvCache(
                            *filter_channel_content_from_kv_cache);
                      }

                      if (!preface_json.empty()) {
                        ABSL_ASSIGN_OR_RETURN(
                            auto json, ParseJson(preface_json, "Preface"));
                        litert::lm::JsonPreface json_preface;
                        if (json.contains("messages")) {
                          json_preface.messages = json["messages"];
                        }
                        if (json.contains("tools")) {
                          json_preface.tools = json["tools"];
                        }
                        if (json.contains("extra_context")) {
                          json_preface.extra_context = json["extra_context"];
                        }
                        builder.SetPreface(litert::lm::Preface(json_preface));
                      }
                      ABSL_ASSIGN_OR_RETURN(
                          std::optional<litert::lm::ThinkingConfig>
                              thinking_config,
                          ParseOptionalThinkingConfig(thinking_config_val));
                      if (thinking_config.has_value()) {
                        builder.SetThinkingConfig(*thinking_config);
                      }
                      return builder.Build(engine);
                    }());
              }))
      .function("constrainedDecodingEnabled",
                &litert::lm::ConversationConfig::constrained_decoding_enabled)
      .function("prefillPrefaceOnInit",
                &litert::lm::ConversationConfig::prefill_preface_on_init)
      .function(
          "filterChannelContentFromKvCache",
          &litert::lm::ConversationConfig::filter_channel_content_from_kv_cache)
      .function("enableRewinding",
                &litert::lm::ConversationConfig::enable_rewinding)
      .function("thinkingConfig",
                optional_override([](const litert::lm::ConversationConfig&
                                         config) -> emscripten::val {
                  const std::optional<litert::lm::ThinkingConfig> tc =
                      config.thinking_config();
                  if (!tc.has_value()) {
                    return emscripten::val::undefined();
                  }
                  emscripten::val obj = emscripten::val::object();
                  obj.set("enableThinking", tc->enable_thinking());
                  obj.set("thinkingTokenBudget", tc->thinking_token_budget());
                  return obj;
                }));

  emscripten::class_<litert::lm::Conversation>("Conversation")
      .class_function(
          "create",
          optional_override([](litert::lm::Engine& engine,
                               const litert::lm::ConversationConfig& config) {
            return StatusOrToVal(
                litert::lm::Conversation::Create(engine, config));
          }) LITERTLM_EM_ASYNC)
      .function("sendMessage",
                optional_override([](litert::lm::Conversation& conversation,
                                     std::string message_json,
                                     emscripten::val blobs_val,
                                     int visual_token_budget,
                                     emscripten::val thinking_config_val) {
                  return StatusOrToVal([&]() -> absl::StatusOr<std::string> {
                    ABSL_ASSIGN_OR_RETURN(
                        auto message,
                        ParseMessageJsonWithBlobs(message_json, blobs_val));
                    ABSL_ASSIGN_OR_RETURN(
                        auto optional_args,
                        MakeOptionalArgs(conversation, visual_token_budget,
                                         thinking_config_val));
                    ABSL_ASSIGN_OR_RETURN(
                        auto result, conversation.SendMessage(
                                         message, std::move(optional_args)));
                    return result.dump();
                  }());
                }) LITERTLM_EM_ASYNC)
      .function(
          "sendMessageAsync",
          optional_override([](litert::lm::Conversation& conversation,
                               std::string message_json,
                               emscripten::val blobs_val,
                               emscripten::val callback,
                               int visual_token_budget,
                               emscripten::val thinking_config_val) {
            auto message = ParseMessageJsonWithBlobs(message_json, blobs_val);
            if (!message.ok()) {
              return StatusToJsError(message.status());
            }
            auto optional_args = MakeOptionalArgs(
                conversation, visual_token_budget, thinking_config_val);
            if (!optional_args.ok()) {
              return StatusToJsError(optional_args.status());
            }
            // `callback` must not throw. A JS exception thrown from it would
            // unwind through C++ frames without running their destructors.
            auto status = conversation.SendMessageAsync(
                *message,
                // Note: This capture is not thread-safe, but we're only using
                // a single thread for now.
                [callback](absl::StatusOr<litert::lm::Message> result) mutable {
                  if (!result.ok()) {
                    callback(emscripten::val::null(), true,
                             StatusToJsError(result.status()));
                    return;
                  }
                  if (litert::lm::IsEndOfTurnMessage(*result)) {
                    // The final chunk is the end-of-turn message, with
                    // `finish_reason` and `executor_stats` (or null for the
                    // legacy null marker).
                    callback(result->is_object()
                                 ? emscripten::val(result->dump())
                                 : emscripten::val::null(),
                             true, emscripten::val::null());
                  } else {
                    callback(result->dump(), false, emscripten::val::null());
                  }
                },
                std::move(*optional_args));
            return StatusToVal(status);
          }) LITERTLM_EM_ASYNC)
      .function(
          "getHistory",
          optional_override([](const litert::lm::Conversation& conversation) {
            nlohmann::ordered_json json_history =
                nlohmann::ordered_json::array();
            conversation.AccessHistory([&json_history](const auto& history) {
              for (const auto& msg : history) {
                json_history.push_back(msg);
              }
            });
            return json_history.dump();
          }))
      .function(
          "getTokenCount",
          optional_override([](const litert::lm::Conversation& conversation) {
            return StatusOrToVal(conversation.GetTokenCount());
          }))
      .function(
          "renderMessageIntoString",
          optional_override([](litert::lm::Conversation& conversation,
                               std::string message_json,
                               emscripten::val blobs_val,
                               std::string extra_context_json) {
            return StatusOrToVal([&]() -> absl::StatusOr<std::string> {
              ABSL_ASSIGN_OR_RETURN(
                  nlohmann::ordered_json message,
                  ParseMessageJsonWithBlobs(message_json, blobs_val));
              ABSL_ASSIGN_OR_RETURN(
                  litert::lm::OptionalArgs optional_args,
                  ParseExtraContextOptionalArgs(extra_context_json));
              return conversation.RenderMessageIntoString(
                  message, std::move(optional_args));
            }());
          }))
      .function(
          "renderPrefaceIntoString",
          optional_override([](litert::lm::Conversation& conversation,
                               std::string extra_context_json) {
            return StatusOrToVal([&]() -> absl::StatusOr<std::string> {
              ABSL_ASSIGN_OR_RETURN(
                  litert::lm::OptionalArgs optional_args,
                  ParseExtraContextOptionalArgs(extra_context_json));
              return conversation.RenderPrefaceIntoString(
                  std::move(optional_args));
            }());
          }))
      .function(
          "getBenchmarkInfo",
          optional_override([](litert::lm::Conversation& conversation) {
            return StatusOrToVal([&]() -> absl::StatusOr<JsBenchmarkInfo> {
              ABSL_ASSIGN_OR_RETURN(auto info, conversation.GetBenchmarkInfo());
              JsBenchmarkInfo js_info;
              int totalPrefillTurns = info.GetTotalPrefillTurns();
              if (totalPrefillTurns > 0) {
                js_info.lastPrefillTokensPerSecond =
                    info.GetPrefillTokensPerSec(totalPrefillTurns - 1);
                auto prefill_turn =
                    info.GetPrefillTurn(totalPrefillTurns - 1);
                if (prefill_turn.ok())
                  js_info.lastPrefillTokenCount = prefill_turn->num_tokens;
              }
              int totalDecodeTurns = info.GetTotalDecodeTurns();
              if (totalDecodeTurns > 0) {
                js_info.lastDecodeTokensPerSecond =
                    info.GetDecodeTokensPerSec(totalDecodeTurns - 1);
                auto decode_turn = info.GetDecodeTurn(totalDecodeTurns - 1);
                if (decode_turn.ok())
                  js_info.lastDecodeTokenCount = decode_turn->num_tokens;
              }
              js_info.initTimeInSecond =
                  absl::ToDoubleSeconds(info.GetTotalInitTime());
              js_info.timeToFirstTokenInSecond = info.GetTimeToFirstToken();
              js_info.initToFirstTokenTimeInSecond =
                  absl::ToDoubleSeconds(info.GetInitToFirstTokenTime());
              js_info.maxNumTokens = info.GetMaxNumTokens();
              if (info.GetExecutorStats().has_value()) {
                const auto& stats = *info.GetExecutorStats();
                js_info.mtpRounds = static_cast<int>(stats.mtp_rounds());
                js_info.mtpDraftedTokens =
                    static_cast<int>(stats.mtp_num_draft_tokens());
                js_info.mtpAcceptedTokens =
                    static_cast<int>(stats.mtp_num_accepted_tokens());
                js_info.mtpEmittedTokens =
                    static_cast<int>(stats.mtp_emitted_tokens());
                js_info.plainDecodeSteps =
                    static_cast<int>(stats.plain_steps());
              }
              return js_info;
            }());
          }))
      .function("cancelProcess", &litert::lm::Conversation::CancelProcess)
      .function("clone",
                optional_override([](litert::lm::Conversation& conversation) {
                  return StatusOrToVal(conversation.Clone());
                }));

  emscripten::class_<litert::lm::DataStream>("DataStream");
  emscripten::class_<litert::lm::ReadableStreamDataStream,
                     emscripten::base<litert::lm::DataStream>>(
      "ReadableStreamDataStream")
      .smart_ptr<std::shared_ptr<litert::lm::ReadableStreamDataStream>>(
          "shared_ptr<ReadableStreamDataStream>")
      .class_function("create", &litert::lm::ReadableStreamDataStream::Create);

  emscripten::enum_<litert::lm::InputOverflowStrategy>("InputOverflowStrategy")
      .value("ERROR", litert::lm::InputOverflowStrategy::kError)
      .value("TRUNCATE", litert::lm::InputOverflowStrategy::kTruncate)
      .value("CHUNK_AND_AVERAGE",
             litert::lm::InputOverflowStrategy::kChunkAndAverage);

  emscripten::register_optional<int>();
  emscripten::register_vector<float>("VectorFloat");

  emscripten::value_object<litert::lm::EmbeddingResponse>("EmbeddingResponse")
      .field("embedding", &litert::lm::EmbeddingResponse::embedding)
      .field("inputLength", &litert::lm::EmbeddingResponse::input_length)
      .field("truncatedLength",
             &litert::lm::EmbeddingResponse::truncated_length)
      .field("numChunks", &litert::lm::EmbeddingResponse::num_chunks);

  emscripten::register_vector<litert::lm::EmbeddingResponse>(
      "VectorEmbeddingResponse");

  emscripten::class_<litert::lm::EmbeddingExecutorSettings,
                     emscripten::base<litert::lm::ExecutorSettingsBase>>(
      "EmbeddingExecutorSettings")
      .function("getNumThreads",
                &litert::lm::EmbeddingExecutorSettings::GetNumThreads)
      .function("setNumThreads",
                &litert::lm::EmbeddingExecutorSettings::SetNumThreads);

  emscripten::class_<litert::lm::EmbeddingEngineSettings>(
      "EmbeddingEngineSettings")
      .class_function(
          "createDefault",
          optional_override([](litert::lm::ModelAssets model_assets,
                               litert::lm::Backend backend) {
            return StatusOrToVal(
                [&]() -> absl::StatusOr<litert::lm::EmbeddingEngineSettings> {
                  ABSL_ASSIGN_OR_RETURN(
                      auto settings,
                      litert::lm::EmbeddingEngineSettings::CreateDefault(
                          std::move(model_assets), backend));
                  settings.GetMutableMainExecutorSettings().SetCacheDir(
                      ":nocache");
                  return settings;
                }());
          }))
      .class_function(
          "createDefaultMultimodal",
          optional_override([](litert::lm::ModelAssets model_assets,
                               litert::lm::Backend backend,
                               emscripten::val vision_backend_val,
                               emscripten::val audio_backend_val) {
            return StatusOrToVal(
                [&]() -> absl::StatusOr<litert::lm::EmbeddingEngineSettings> {
                  ABSL_ASSIGN_OR_RETURN(
                      auto settings,
                      litert::lm::EmbeddingEngineSettings::CreateDefault(
                          std::move(model_assets), backend,
                          OptionalBackendFromVal(vision_backend_val),
                          OptionalBackendFromVal(audio_backend_val)));
                  settings.GetMutableMainExecutorSettings().SetCacheDir(
                      ":nocache");
                  if (settings.GetVisionExecutorSettings().has_value()) {
                    settings.GetMutableVisionExecutorSettings()->SetCacheDir(
                        ":nocache");
                  }
                  if (settings.GetAudioExecutorSettings().has_value()) {
                    settings.GetMutableAudioExecutorSettings()->SetCacheDir(
                        ":nocache");
                  }
                  return settings;
                }());
          }))
      .function("getMaxInputLength",
                &litert::lm::EmbeddingEngineSettings::GetMaxInputLength)
      .function("setMaxInputLength",
                &litert::lm::EmbeddingEngineSettings::SetMaxInputLength)
      .function("getMinInputLength",
                &litert::lm::EmbeddingEngineSettings::GetMinInputLength)
      .function("setMinInputLength",
                &litert::lm::EmbeddingEngineSettings::SetMinInputLength)
      .function("getVisionTokensPerImage",
                &litert::lm::EmbeddingEngineSettings::GetVisionTokensPerImage)
      .function("setVisionTokensPerImage",
                &litert::lm::EmbeddingEngineSettings::SetVisionTokensPerImage)
      .function(
          "getMinVisionTokensPerImage",
          &litert::lm::EmbeddingEngineSettings::GetMinVisionTokensPerImage)
      .function(
          "setMinVisionTokensPerImage",
          &litert::lm::EmbeddingEngineSettings::SetMinVisionTokensPerImage)
      .function(
          "getMutableMainExecutorSettings",
          &litert::lm::EmbeddingEngineSettings::GetMutableMainExecutorSettings,
          emscripten::return_value_policy::reference());

  emscripten::class_<litert::lm::EmbeddingEngine>("EmbeddingEngine")
      .class_function(
          "createEngine",
          optional_override([](litert::lm::EmbeddingEngineSettings& settings) {
            return StatusOrToVal(
                litert::lm::EmbeddingEngineImpl::Create(std::move(settings)));
          }) LITERTLM_EM_ASYNC)
      .function("computeEmbedding",
                optional_override([](litert::lm::EmbeddingEngine& engine,
                                     emscripten::val input_val,
                                     emscripten::val options_val) {
                  return StatusOrToVal(
                      [&]() -> absl::StatusOr<litert::lm::EmbeddingResponse> {
                        ABSL_ASSIGN_OR_RETURN(
                            auto options, ParseEmbeddingOptions(options_val));
                        ABSL_ASSIGN_OR_RETURN(auto contents,
                                              ParseInputData(input_val));
                        return engine.ComputeEmbedding(contents, options);
                      }());
                }) LITERTLM_EM_ASYNC)
      .function(
          "computeEmbeddingBatch",
          optional_override([](litert::lm::EmbeddingEngine& engine,
                               emscripten::val batch_val,
                               emscripten::val options_val) {
            return StatusOrToVal([&]() -> absl::StatusOr<std::vector<
                                           litert::lm::EmbeddingResponse>> {
              ABSL_ASSIGN_OR_RETURN(auto options,
                                    ParseEmbeddingOptions(options_val));
              std::vector<std::vector<litert::lm::InputData>> batch_contents;
              if (!batch_val.isArray()) {
                ABSL_ASSIGN_OR_RETURN(auto contents, ParseInputData(batch_val));
                batch_contents.push_back(std::move(contents));
              } else {
                size_t length = batch_val["length"].as<size_t>();
                batch_contents.reserve(length);
                for (size_t i = 0; i < length; ++i) {
                  ABSL_ASSIGN_OR_RETURN(auto contents,
                                        ParseInputData(batch_val[i]));
                  batch_contents.push_back(std::move(contents));
                }
              }
              return engine.ComputeEmbeddingBatch(batch_contents, options);
            }());
          }) LITERTLM_EM_ASYNC);
}
}  // namespace litertlm_web
#endif  // __EMSCRIPTEN__
