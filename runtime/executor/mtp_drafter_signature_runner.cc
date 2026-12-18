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

#include "runtime/executor/mtp_drafter_signature_runner.h"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/run_options.h"

namespace litert::lm {
namespace {

constexpr absl::string_view kKvCachePrefix = "kv_cache_";

absl::StatusOr<TensorBuffer*> FindBuffer(
    absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers,
    absl::string_view kind, absl::string_view signature_key,
    absl::string_view name) {
  auto it = buffers.find(name);
  if (it == buffers.end()) {
    return absl::NotFoundError(absl::StrCat("The MTP drafter signature \"",
                                            signature_key, "\" has no ", kind,
                                            " \"", name, "\"."));
  }
  return &it->second;
}

}  // namespace

absl::StatusOr<MtpDrafterSignatureRunner> MtpDrafterSignatureRunner::Create(
    Environment& env, CompiledModel& drafter_model, size_t signature_index,
    bool fp16_logits) {
  LITERT_ASSIGN_OR_RETURN(SimpleSignature signature,
                          drafter_model.GetSignature(signature_index));

  std::vector<absl::string_view> kv_cache_input_names;
  absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers;
  for (absl::string_view input_name : signature.InputNames()) {
    if (absl::StartsWith(input_name, kKvCachePrefix)) {
      kv_cache_input_names.push_back(input_name);
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        auto input_buffer,
        drafter_model.CreateInputBuffer(signature.Key(), input_name));
    input_buffers.insert_or_assign(input_name, std::move(input_buffer));
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers;
  const std::vector<absl::string_view> output_names = signature.OutputNames();
  for (size_t i = 0; i < output_names.size(); ++i) {
    absl::string_view output_name = output_names[i];
    if (output_name == "logits" && fp16_logits) {
      ABSL_ASSIGN_OR_RETURN(
          auto output_buffer,
          CreateFP16OutputBuffer(env, drafter_model, signature_index,
                                 output_name, i));
      output_buffers.insert_or_assign(output_name, std::move(output_buffer));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          auto output_buffer,
          drafter_model.CreateOutputBuffer(signature.Key(), output_name));
      output_buffers.insert_or_assign(output_name, std::move(output_buffer));
    }
  }

  return MtpDrafterSignatureRunner(
      drafter_model, std::move(signature), std::move(kv_cache_input_names),
      std::move(input_buffers), std::move(output_buffers));
}

absl::StatusOr<TensorBuffer*> MtpDrafterSignatureRunner::GetInputBuffer(
    absl::string_view name) {
  return FindBuffer(input_buffers_, "input", signature_.Key(), name);
}

absl::StatusOr<TensorBuffer*> MtpDrafterSignatureRunner::GetOutputBuffer(
    absl::string_view name) {
  return FindBuffer(output_buffers_, "output", signature_.Key(), name);
}

absl::Status MtpDrafterSignatureRunner::BindKvCache(const LitertState& state) {
  for (absl::string_view name : kv_cache_input_names_) {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer buffer, state.GetCurrentBuffer(name));
    input_buffers_.insert_or_assign(name, std::move(buffer));
  }
  return absl::OkStatus();
}

absl::Status MtpDrafterSignatureRunner::Run(
    const RunOptionsFactory* absl_nullable run_options_factory) {
  for (auto& [name, buffer] : output_buffers_) {
    LITERT_RETURN_IF_ERROR(buffer.ClearEvent());
  }
  std::optional<::litert::Options> run_options;
  if (run_options_factory != nullptr) {
    ABSL_ASSIGN_OR_RETURN(run_options, CreateRunOptions(*run_options_factory));
  }
  bool async = true;
  LITERT_RETURN_IF_ERROR(drafter_model_->RunAsync(
      signature_.Key(), input_buffers_, output_buffers_, async,
      GetRunOptionsPtr(run_options)));
  return absl::OkStatus();
}

}  // namespace litert::lm
