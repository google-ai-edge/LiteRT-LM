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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_POSITIONAL_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_POSITIONAL_DRAFTER_H_

namespace litert::lm::nvidia {

// Optional capability for a `SpeculativeDrafter` whose rounds may verify fewer
// drafts at some positions.
//
// Discovered once with `dynamic_cast` by the executor. Where
// `MaxDraftTokensAt(position) == 0`, the executor can take a plain decode step
// instead of a zero-draft verify round and pass its decode outputs to `Prime()`
// so the drafter can keep its state across the step.
class PositionalDrafter {
 public:
  virtual ~PositionalDrafter() = default;

  // Drafts that a round starting at `position` would verify:
  // `0..num_draft_steps()`.
  virtual int MaxDraftTokensAt(int position) const = 0;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_POSITIONAL_DRAFTER_H_
