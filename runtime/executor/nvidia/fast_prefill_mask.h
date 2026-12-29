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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_PREFILL_MASK_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_PREFILL_MASK_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/proto/executor_metadata.pb.h"

// The attention mask of the prefill signatures, filled with what changed
// since the last call instead of as a whole.
//
// For every prefill call the stock executor clears its mask, rows x context
// bytes, and writes every row from its first column to its position. Between
// two calls of a turn a row grows by as many columns as a call has rows: the
// rest of what the stock executor writes is what the mask holds already.
namespace litert::lm::nvidia {

// What one causal BOOL attention mask of the shape [1, 1, rows, columns]
// holds, kept from call to call so that a call writes only what changes.
class CausalMaskFill {
 public:
  // OK if `Fill()` fills a mask input of `type`, or else why it does not, as
  // the end of a sentence about the input ("is FLOAT32, not BOOL").
  static absl::Status Supports(const RankedTensorType& type);

  // Makes `mask` what the stock fill makes it
  // (`InitializeAndFillAttentionMask()` for a causal mask) for a prefill call
  // whose rows are at the steps `start`, `start + 1`, and so on for
  // `num_rows` rows: row r of those is `start + r + 1` ones and then zeros,
  // and the rows after them are zeros.
  //
  // If the mask holds what the last call left in it, only the difference is
  // written: ones where a row grows, zeros where it shrinks. Whether it does
  // is checked by the address of its memory and, for every row, by the two
  // bytes where its ones end. Otherwise, as in the first call, the stock fill
  // writes the whole mask.
  //
  // Fails, and writes nothing, for a call that the mask has no room for.
  absl::Status Fill(TensorBuffer& mask, int start, int num_rows);

  // Forgets what the mask holds: the next call writes the whole mask.
  void Forget() { address_ = nullptr; }

  // How many calls wrote the whole mask.
  int num_whole_fills() const { return num_whole_fills_; }

 private:
  // Whether the `rows` x `columns` bytes at `bytes` are what the last call
  // left there, as far as the address and the ends of the ones tell.
  bool Holds(const uint8_t* bytes, int rows, int columns) const;

  // Where the mask was at the last call, or null if what it holds is not
  // known.
  const void* address_ = nullptr;
  int columns_ = 0;
  // How many ones each row starts with.
  std::vector<int32_t> ones_;
  int num_whole_fills_ = 0;
};

// Fills the masks of the prefill signatures of a stock executor in its place.
//
// The stock executor fills a mask if the prefill signatures have the mask
// role (`ModelSignatures::input_attn_mask`), and it makes the buffers of a
// prefill signature, the mask among them, when the signature first runs. So
// this class leaves the role to the stock executor until every prefill
// signature that it may run has run once, and takes the role away after that:
// from then on the stock executor passes its mask buffers on as they are, and
// `OnPrefillRun()`, called from its pre-run callback, fills them. The buffers
// stay the stock executor's, so that a call of it that brings its own masks
// (`RunWithStockMasks()`) finds everything as without this class. The
// destructor gives the role back: the stock executor, which must still be
// there, fills its masks itself again.
class FastPrefillMask {
 public:
  using BufferMap = absl::flat_hash_map<absl::string_view, TensorBuffer>;

  // What this class needs of a stock executor.
  struct Config {
    // The mask role of its prefill signatures, which has a value. It must
    // outlive the object, and no buffer of a prefill signature may exist yet.
    std::optional<std::string>* role = nullptr;
    // The prefill signatures that it may run.
    std::vector<std::string> signatures;
    // The input of the positions of the prefill signatures.
    std::string positions_name;
    // The local mask of the prefill signatures, if they have one, and how the
    // stock executor fills it.
    std::optional<std::string> local_name;
    proto::AttentionMaskType local_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
    std::optional<int> sliding_window_size;
    bool use_fp16_precision = false;
  };

  // For `executor`, right after its creation: before its first prefill. Logs
  // one INFO line that names the mask input and says who fills it. Returns
  // null, after a WARNING that says why, if the stock executor keeps filling
  // its masks: without a static causal BOOL mask [1, 1, rows, columns] in
  // every prefill signature that it may run, or with a local mask that
  // depends on the tokens. `executor` must outlive the object, whose
  // destructor gives it the role back.
  static std::unique_ptr<FastPrefillMask> Create(
      LlmLiteRtCompiledModelExecutorBase& executor);

  // Null if this standard library does not keep the characters of a string
  // in place when the string moves (see `role_`).
  static std::unique_ptr<FastPrefillMask> Create(Config config);

  ~FastPrefillMask();

  FastPrefillMask(const FastPrefillMask&) = delete;
  FastPrefillMask& operator=(const FastPrefillMask&) = delete;

  // Whether the stock executor has made the buffers of all its prefill
  // signatures, and this object fills their masks.
  bool active() const { return !role_->has_value(); }

  // To be called before every run of a prefill signature of the stock
  // executor, with the inputs of the run. Once `active()`, fills the masks
  // among them for the positions among them.
  absl::Status OnPrefillRun(absl::string_view signature,
                            BufferMap& input_buffers);

  // Runs `call`, a call of the stock executor that fills the masks of its
  // prefill signatures itself, with the role in its place and without
  // `OnPrefillRun()` touching a mask.
  absl::Status RunWithStockMasks(absl::FunctionRef<absl::Status()> call);

  // How many runs it wrote a whole mask for.
  int num_whole_fills() const;

 private:
  FastPrefillMask(Config config, const char* characters);

  // Takes the role away from the stock executor, or gives it back.
  void TakeRole();
  void GiveRoleBack();

  // Takes the role if every prefill signature has run.
  void TakeRoleIfAllSignaturesRan();

  // The role in the stock executor. The stock executor names the inputs in
  // its maps of buffers by views of this string, which therefore must not
  // lose its characters while the role is away. `Create()` gives the string
  // room on the heap, where a move leaves the characters, and checks that
  // it does: `characters_` is where they are, in the stock executor's string
  // or in `taken_role_`. The destructor gives the role back, so that those
  // views never outlive the characters.
  std::optional<std::string>* const role_;
  const char* const characters_;
  std::optional<std::string> taken_role_;
  const std::string mask_name_;

  const Config config_;
  // The prefill signatures that have run.
  absl::flat_hash_set<std::string> signatures_that_ran_;
  // Whether `RunWithStockMasks()` is running its call.
  bool stock_masks_ = false;
  // What the mask of each prefill signature holds.
  absl::flat_hash_map<std::string, CausalMaskFill> fills_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_PREFILL_MASK_H_
