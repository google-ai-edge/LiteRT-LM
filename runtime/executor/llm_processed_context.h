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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_PROCESSED_CONTEXT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_PROCESSED_CONTEXT_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/state_interface.h"

namespace litert::lm {

// Stores data for a processed context in `LlmLiteRtCompiledModelExecutor`.
// This includes data that is directly relevant to a processed context,
// including the processed token IDs and the LoRA ID.
class LlmProcessedContext : public ProcessedContext {
 public:
  explicit LlmProcessedContext(
      std::optional<uint32_t> lora_id, std::unique_ptr<StateInterface> state,
      ::litert::lm::ProcessedTokens processed_tokens = {},
      bool ran_decode = false, int mrope_position_delta = 0,
      std::vector<int> mrope_delta_after_step = {},
      std::vector<MropePosition> mrope_pos_history = {},
      std::optional<MropePosition> pending_mrope_pos = std::nullopt)
      : lora_id_(lora_id),
        processed_tokens_(std::move(processed_tokens)),
        state_(std::move(state)),
        ran_decode_(ran_decode),
        mrope_position_delta_(mrope_position_delta),
        mrope_delta_after_step_(std::move(mrope_delta_after_step)),
        mrope_pos_history_(std::move(mrope_pos_history)),
        pending_mrope_pos_(pending_mrope_pos) {};

  std::optional<uint32_t> lora_id() const override { return lora_id_; }
  void set_lora_id(std::optional<uint32_t> lora_id) override {
    lora_id_ = lora_id;
  }
  ProcessedTokens& processed_tokens() override { return processed_tokens_; }

  std::unique_ptr<StateInterface>& state() { return state_; }
  bool ran_decode() const { return ran_decode_; }
  int mrope_position_delta() const { return mrope_position_delta_; }
  const std::vector<int>& mrope_delta_after_step() const {
    return mrope_delta_after_step_;
  }
  const std::vector<MropePosition>& mrope_pos_history() const {
    return mrope_pos_history_;
  }
  std::optional<MropePosition> pending_mrope_pos() const {
    return pending_mrope_pos_;
  }

 private:
  std::optional<uint32_t> lora_id_;
  ProcessedTokens processed_tokens_;
  std::unique_ptr<StateInterface> state_;
  bool ran_decode_ = false;
  int mrope_position_delta_ = 0;
  std::vector<int> mrope_delta_after_step_;
  std::vector<MropePosition> mrope_pos_history_;
  std::optional<MropePosition> pending_mrope_pos_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_PROCESSED_CONTEXT_H_
