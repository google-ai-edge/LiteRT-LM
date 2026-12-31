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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_H_

#include <cstdint>
#include <optional>

#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"

namespace litert::lm::nvidia {

// Which embedders of an executor are computed by an `EmbedderProgram`.
struct FastEmbeddings {
  bool text = false;
  bool per_layer = false;
};

// Makes the embedding lookups of `executor` compute the embeddings of the
// embedders of `resources` with an `EmbedderProgram` (embedder_program.h), in
// place of the embedders' graphs in the interpreter.
//
// The stock executor looks the tokens up through a stock `EmbeddingLookupText`,
// with one run of the interpreter for each token. The lookup that takes its
// place is a stock lookup too, over another model: one of the embedder's
// signature with a single custom operator, whose kernel is the program. The
// padding of a window, the checks and the other kinds of tokens are the stock
// lookup's as before. A prefill call does not run that model for each token:
// the program computes the tokens of the call together, on several threads
// when the call is long, and the stock lookup gets the last token alone, with
// which it checks the call and pads the output as before. A lookup of one
// embedding, which a decode step makes, does not run the model either: the
// program computes its window directly.
//
// An embedder is left as it is, with one single-line WARNING that says why
// (and what its probe did),
//   - if it is not of the structure that the program computes,
//   - if its table has blocks that split a byte and the bytes of its model
//     do not say that it is in the newer notation of blocks (see
//     embedder_program.h),
//   - if the model with the operator cannot be compiled, or
//   - if a probe finds a difference. Before the new lookup is used, the
//     embeddings of some hundreds of windows from both lookups are compared
//     bit for bit: those of a sequence of the first token ids, of the ids at
//     and next to the constants of the embedder's integer operators (where
//     what they give is most likely to change), and of ids over the rows of
//     the table, each through the model of the operator and without it. A
//     prefill call of that sequence is compared in the same way. The new
//     lookup must also fail a run when its kernel says so.
// When an embedder uses the program, one INFO line says so and what its probe
// compared.
// Where the program does not compute a window (a row id outside of the table,
// a division by zero), the kernel asks the embedder's own graph, so that such
// a window gives what it gave before, an error included.
//
// To be called right after the creation of `executor`, before anything else
// keeps a pointer to its lookups. `resources` must outlive `executor`.
FastEmbeddings ApplyFastEmbeddings(LlmLiteRtCompiledModelExecutorBase& executor,
                                   ModelResources& resources);

// For tests: makes the kernels that are created from now on change one bit
// of the embedding of every window that ends in `last_token`, which a probe
// with such a window must find; none again without a token.
void SetFastEmbeddingsFaultForTesting(std::optional<int32_t> last_token);

// For tests: how many windows the kernels have left to the embedders' own
// graphs since the process started.
int FastEmbeddingsStockWindowsForTesting();

// For tests: how many times the models of the custom operator have run since
// the process started.
int FastEmbeddingsModelRunsForTesting();

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_H_
