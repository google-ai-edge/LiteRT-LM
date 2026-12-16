# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Generates exact, weightless fake models for stateful MTP drafter tests.

The base model (`fake_base.tflite`) computes a deterministic checksum of the
processed token history across all state kinds:
  - position-indexed attention KV caches (`kv_cache_k_0`, `kv_cache_v_0`),
  - rolling recurrent / convolution states (`kv_cache_r_0`, `kv_cache_c_0`,
    and two-index `kv_cache_ple_c_0_0`) with per-row `kv_cache_vstep<t>_*`
    outputs on `verify_2`, `verify_3`, and `verify`,
  - a rank-3 micro-block position ring (`kv_cache_idx_ring_k_1`, `[1, 4, 2]`)
    and position-indexed block pool (`kv_cache_idx_block_k_1`, `[1, 16, 2]`)
    following the two-branch indexer rule:
      * one-row (`decode`): updates `pos % 4` in place; pools on `(pos+1)%4==0`.
      * multi-row (`prefill_8`, `verify*`): rebuilds the block grid from
        incoming ring slots `< pos0 % 4` plus valid rows (mask diagonal),
        writes completed blocks to the pool, and sets the output ring to ONLY
        the trailing incomplete block (zeros elsewhere).
    All completed blocks feed into later logits with no top-k escape.
  - windowed 3-gram per-layer embeddings (`per_layer_embeddings`), and
  - per-row `mtp_hidden` outputs on `prefill_8`, `decode`, and `verify*`.

The stateful drafter models (`fake_drafter_*.tflite`) maintain a 6-slot KV ring
(`mtp_kv_k`, `mtp_kv_v`) across `mtp_step` (1 row) and optional `mtp_prime`
(4 rows), verify ring slot (`pos % 6`) and causal mask bookkeeping, and
`fake_drafter_partial` adds a miss rule (`input_pos % 3 == 1`).
`fake_drafter_sequential_stub.tflite` exposes a `logits` +
`projected_activations` signature (no `mtp_step`) for negative kind detection.

Usage:
  python3 generate_fake_models.py --output_dir=/path/to/testdata
"""

from collections.abc import Mapping, Sequence
import os
import tempfile
from typing import Any

from absl import app
from absl import flags
import numpy as np
import tensorflow as tf

_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", None, "Directory for generated .tflite files.", required=True
)

VOCAB_SIZE = 32
CONTEXT_SIZE = 64
PREFILL_LENGTH = 8
EMBED_DIM = 4
HIDDEN_DIM = 7
PLE_LAYERS = 2
PLE_DIM = 2
PLE_WINDOW = 3
RECURRENT_SIZE = 2
CONV_SIZE = 3
PLE_CONV_SIZE = 2
BLOCK_RING_SIZE = 4
NUM_BLOCKS = CONTEXT_SIZE // BLOCK_RING_SIZE
DRAFTER_RING_SIZE = 6
DRAFTER_PRIME_ROWS = 4
MASKED_VALUE = -45824.0


def _base_state_specs() -> list[tf.TensorSpec]:
  return [
      tf.TensorSpec([1, 1, CONTEXT_SIZE, 1], tf.float32, name="kv_cache_k_0"),
      tf.TensorSpec([1, 1, CONTEXT_SIZE, 1], tf.float32, name="kv_cache_v_0"),
      tf.TensorSpec([1, 1, 1, RECURRENT_SIZE], tf.float32, name="kv_cache_r_0"),
      tf.TensorSpec([1, 1, CONV_SIZE, 1], tf.float32, name="kv_cache_c_0"),
      tf.TensorSpec(
          [1, 1, PLE_CONV_SIZE, 1], tf.float32, name="kv_cache_ple_c_0_0"
      ),
      tf.TensorSpec(
          [1, BLOCK_RING_SIZE, 2], tf.float32, name="kv_cache_idx_ring_k_1"
      ),
      tf.TensorSpec(
          [1, NUM_BLOCKS, 2], tf.float32, name="kv_cache_idx_block_k_1"
      ),
  ]


def _base_signature(
    num_tokens: int,
    with_logits: bool,
    with_mtp_hidden: bool = True,
    emit_vstep: bool = False,
    emit_ring_vstep: bool = False,
    drop_r_vstep_index: int | None = None,
) -> Any:
  """Returns a base model signature for `num_tokens` rows."""
  in_specs = [
      tf.TensorSpec([1, num_tokens, EMBED_DIM], tf.float32, name="embeddings"),
      tf.TensorSpec(
          [1, num_tokens, PLE_LAYERS, PLE_DIM],
          tf.float32,
          name="per_layer_embeddings",
      ),
      tf.TensorSpec([num_tokens], tf.int32, name="input_pos"),
      tf.TensorSpec([1, 1, num_tokens, CONTEXT_SIZE], tf.bool, name="mask"),
  ] + _base_state_specs()

  @tf.function(input_signature=in_specs)
  def signature(
      embeddings,
      per_layer_embeddings,
      input_pos,
      mask,
      kv_cache_k_0,
      kv_cache_v_0,
      kv_cache_r_0,
      kv_cache_c_0,
      kv_cache_ple_c_0_0,
      kv_cache_idx_ring_k_1,
      kv_cache_idx_block_k_1,
  ):
    tok = tf.reshape(embeddings[:, :, 0], [num_tokens])
    ple = tf.reshape(per_layer_embeddings[:, :, 0, 0], [num_tokens])
    pos0 = tf.maximum(input_pos[0], 0)
    mask_2d = tf.reshape(mask, [num_tokens, CONTEXT_SIZE])
    all_kv = tf.range(CONTEXT_SIZE, dtype=tf.int32)
    step_range = tf.range(num_tokens, dtype=tf.int32)
    b_range = tf.range(NUM_BLOCKS, dtype=tf.int32)
    r_range = tf.range(BLOCK_RING_SIZE, dtype=tf.int32)

    # Row validity comes from the causal diagonal of `mask` so right-padded
    # rows take no part in KV, rolling, or micro-block ring updates.
    diag = tf.equal(all_kv[None, :] - pos0, step_range[:, None])
    tok_valid = tf.reduce_any(tf.logical_and(mask_2d, diag), axis=1)
    is_token = tf.cast(tok_valid, tf.float32)

    # Position-indexed global KV cache.
    writes = tf.one_hot(tf.maximum(input_pos, 0), CONTEXT_SIZE) * tf.reshape(
        is_token, [num_tokens, 1]
    )
    keeps = tf.reshape(
        1.0 - tf.reduce_sum(writes, axis=0), [1, 1, CONTEXT_SIZE, 1]
    )
    upd = tf.reshape(
        tf.matmul(writes, tf.reshape(tok, [num_tokens, 1]), transpose_a=True),
        [1, 1, CONTEXT_SIZE, 1],
    )
    new_k = kv_cache_k_0 * keeps + upd
    new_v = kv_cache_v_0 * keeps + upd
    kv_sums = tf.reshape(
        tf.matmul(tf.cast(mask, tf.float32), (new_k + new_v) * 0.5),
        [num_tokens],
    )

    k_entries = tf.stack([tok, tf.cast(pos0 + step_range + 1, tf.float32)], 1)
    ring_vstep_outs: list[tf.Tensor] = []
    block_sums: list[tf.Tensor] = []
    pending_sums: list[tf.Tensor] = []

    if num_tokens == 1:
      # One-row decode path: update `pos0 % R` in place; pool on block end.
      slot = tf.math.floormod(pos0, BLOCK_RING_SIZE)
      smask = (
          tf.reshape(tf.one_hot(slot, BLOCK_RING_SIZE), [1, BLOCK_RING_SIZE, 1])
          * is_token[0]
      )
      new_ring = (
          kv_cache_idx_ring_k_1 * (1.0 - smask)
          + tf.reshape(k_entries[0], [1, 1, 2]) * smask
      )
      pooled = tf.reduce_sum(new_ring, axis=1, keepdims=True)
      is_end = (
          tf.cast(
              tf.equal(tf.math.floormod(pos0 + 1, BLOCK_RING_SIZE), 0),
              tf.float32,
          )
          * is_token[0]
      )
      bmask = (
          tf.reshape(
              tf.one_hot(tf.math.floordiv(pos0, BLOCK_RING_SIZE), NUM_BLOCKS),
              [1, NUM_BLOCKS, 1],
          )
          * is_end
      )
      new_pool = kv_cache_idx_block_k_1 * (1.0 - bmask) + pooled * bmask

      comp = tf.reshape(
          tf.cast(
              tf.less(b_range, tf.math.floordiv(pos0 + 1, BLOCK_RING_SIZE)),
              tf.float32,
          ),
          [1, NUM_BLOCKS, 1],
      )
      bw = new_pool[:, :, 0:1] * 5.0 + new_pool[:, :, 1:2] * 7.0
      block_sums.append(tf.reduce_sum(bw * comp))
      rpref = tf.reshape(
          tf.cast(tf.less_equal(r_range, slot), tf.float32),
          [1, BLOCK_RING_SIZE, 1],
      )
      rw = new_ring[:, :, 0:1] * 5.0 + new_ring[:, :, 1:2] * 7.0
      pending_sums.append(tf.reduce_sum(rw * rpref) * (1.0 - is_end))
    else:
      # Multi-row path (prefill, verify): rebuild block grid from incoming ring
      # slots `< pos0 % R` plus valid rows, write completed blocks to pool, and
      # output ONLY the tail block's partial slots in `new_ring` (zeros else).
      valid_len = tf.reduce_max(
          tf.range(1, num_tokens + 1, dtype=tf.int32)
          * tf.cast(tok_valid, tf.int32)
      )
      match = tf.logical_and(
          tf.equal(all_kv[:, None] - pos0, step_range[None, :]),
          tok_valid[None, :],
      )
      scattered = tf.reshape(
          tf.matmul(tf.cast(match, tf.float32), k_entries),
          [1, NUM_BLOCKS, BLOCK_RING_SIZE, 2],
      )
      has_new = tf.reshape(
          tf.cast(tf.reduce_any(match, axis=1), tf.float32),
          [1, NUM_BLOCKS, BLOCK_RING_SIZE, 1],
      )
      start_b = tf.math.floordiv(pos0, BLOCK_RING_SIZE)
      start_s = tf.math.floormod(pos0, BLOCK_RING_SIZE)
      ring_grid = tf.reshape(
          tf.cast(
              tf.logical_and(
                  tf.equal(b_range[:, None], start_b),
                  tf.less(r_range[None, :], start_s),
              ),
              tf.float32,
          ),
          [1, NUM_BLOCKS, BLOCK_RING_SIZE, 1],
      )
      ring_b = tf.reshape(kv_cache_idx_ring_k_1, [1, 1, BLOCK_RING_SIZE, 2])
      combined = scattered * has_new + ring_b * (ring_grid * (1.0 - has_new))

      end_pos = pos0 + valid_len
      completed = tf.reshape(
          tf.cast(
              tf.logical_and(
                  tf.greater_equal(b_range, start_b),
                  tf.less(b_range, tf.math.floordiv(end_pos, BLOCK_RING_SIZE)),
              ),
              tf.float32,
          ),
          [1, NUM_BLOCKS, 1],
      )
      new_pool = (
          kv_cache_idx_block_k_1 * (1.0 - completed)
          + tf.reduce_sum(combined, axis=2) * completed
      )
      tb = tf.math.floordiv(end_pos, BLOCK_RING_SIZE)
      ts = tf.math.floormod(end_pos, BLOCK_RING_SIZE)
      tsel = tf.reshape(tf.one_hot(tb, NUM_BLOCKS), [1, NUM_BLOCKS, 1, 1])
      tmask = tf.reshape(
          tf.cast(tf.less(r_range, ts), tf.float32), [1, 1, BLOCK_RING_SIZE, 1]
      )
      new_ring = tf.reduce_sum(combined * tsel * tmask, axis=1)

      bw = new_pool[:, :, 0:1] * 5.0 + new_pool[:, :, 1:2] * 7.0
      cw = combined[:, :, :, 0:1] * 5.0 + combined[:, :, :, 1:2] * 7.0
      for t in range(num_tokens):
        end_t = pos0 + t + 1
        tb_t = tf.math.floordiv(end_t, BLOCK_RING_SIZE)
        ts_t = tf.math.floormod(end_t, BLOCK_RING_SIZE)
        cmask = tf.reshape(
            tf.cast(tf.less(b_range, tb_t), tf.float32), [1, NUM_BLOCKS, 1]
        )
        block_sums.append(tf.reduce_sum(bw * cmask))
        sel_t = tf.reshape(tf.one_hot(tb_t, NUM_BLOCKS), [1, NUM_BLOCKS, 1, 1])
        rmask_t = tf.reshape(
            tf.cast(tf.less(r_range, ts_t), tf.float32),
            [1, 1, BLOCK_RING_SIZE, 1],
        )
        pending_sums.append(tf.reduce_sum(cw * sel_t * rmask_t))
        if emit_vstep and emit_ring_vstep and t < num_tokens - 1:
          ring_vstep_outs.append(
              tf.reduce_sum(combined * sel_t * rmask_t, axis=1)
          )

    cur_r, cur_c, cur_ple = kv_cache_r_0, kv_cache_c_0, kv_cache_ple_c_0_0
    outputs: dict[str, tf.Tensor] = {}
    hidden_rows: list[tf.Tensor] = []
    next_tokens_list: list[tf.Tensor] = []

    for t in range(num_tokens):
      act, tok_t, ple_t = is_token[t], tok[t], ple[t]
      r_inc = tf.reshape(
          tf.stack([tok_t * act, (tok_t + 1.0) * act]),
          [1, 1, 1, RECURRENT_SIZE],
      )
      cur_r = cur_r + r_inc
      r_sum = cur_r[0, 0, 0, 0] + cur_r[0, 0, 0, 1]

      c_flat = tf.reshape(cur_c, [CONV_SIZE])
      c_new = (
          c_flat * (1.0 - act) + tf.stack([c_flat[1], c_flat[2], tok_t]) * act
      )
      cur_c = tf.reshape(c_new, [1, 1, CONV_SIZE, 1])
      c_sum = c_new[0] + 2.0 * c_new[1] + 3.0 * c_new[2]

      p_flat = tf.reshape(cur_ple, [PLE_CONV_SIZE])
      p_new = p_flat * (1.0 - act) + tf.stack([p_flat[1], ple_t]) * act
      cur_ple = tf.reshape(p_new, [1, 1, PLE_CONV_SIZE, 1])
      ple_sum = p_new[0] + 2.0 * p_new[1]

      if emit_vstep and t < num_tokens - 1:
        if drop_r_vstep_index != t:
          outputs[f"kv_cache_vstep{t}_r_0"] = cur_r
        outputs[f"kv_cache_vstep{t}_c_0"] = cur_c
        outputs[f"kv_cache_vstep{t}_ple_c_0_0"] = cur_ple
        if emit_ring_vstep:
          outputs[f"kv_cache_vstep{t}_idx_ring_k_1"] = ring_vstep_outs[t]

      hidden_rows.append(
          tf.stack([
              kv_sums[t], r_sum, c_new[1], c_new[2], ple_t,
              block_sums[t], pending_sums[t],
          ])
      )
      if with_logits:
        chk = (
            tf.cast(
                tf.math.round(
                    kv_sums[t] + r_sum + c_sum + ple_sum + block_sums[t]
                ),
                tf.int32,
            )
            + pos0
            + t
        )
        next_tokens_list.append(tf.math.floormod(chk, VOCAB_SIZE))

    outputs.update({
        "kv_cache_k_0": new_k,
        "kv_cache_v_0": new_v,
        "kv_cache_r_0": cur_r,
        "kv_cache_c_0": cur_c,
        "kv_cache_ple_c_0_0": cur_ple,
        "kv_cache_idx_ring_k_1": new_ring,
        "kv_cache_idx_block_k_1": new_pool,
    })
    if with_mtp_hidden:
      outputs["mtp_hidden"] = tf.reshape(
          tf.stack(hidden_rows, axis=0), [1, num_tokens, HIDDEN_DIM]
      )
    if with_logits:
      nt = tf.stack(next_tokens_list, axis=0)
      logits = (
          4.0 * tf.one_hot(nt, VOCAB_SIZE)
          + 3.0 * tf.one_hot(tf.math.floormod(nt + 1, VOCAB_SIZE), VOCAB_SIZE)
          + 2.0 * tf.one_hot(tf.math.floormod(nt + 2, VOCAB_SIZE), VOCAB_SIZE)
      )
      outputs["logits"] = tf.reshape(logits, [1, num_tokens, VOCAB_SIZE])
    return outputs

  return signature


def _drafter_signature(num_rows: int, with_partial_miss: bool) -> Any:
  """Returns an `mtp_step` or `mtp_prime` signature for `num_rows` rows."""
  in_specs = [
      tf.TensorSpec([1, num_rows, EMBED_DIM], tf.float32, name="embeddings"),
      tf.TensorSpec([1, num_rows, HIDDEN_DIM], tf.float32, name="hidden"),
      tf.TensorSpec([num_rows], tf.int32, name="input_pos"),
      tf.TensorSpec([num_rows], tf.int32, name="cache_slot"),
      tf.TensorSpec(
          [1, 1, num_rows, DRAFTER_RING_SIZE], tf.float32, name="mask"
      ),
      tf.TensorSpec([1, 1, DRAFTER_RING_SIZE, 1], tf.float32, name="mtp_kv_k"),
      tf.TensorSpec([1, 1, DRAFTER_RING_SIZE, 1], tf.float32, name="mtp_kv_v"),
  ]

  @tf.function(input_signature=in_specs)
  def signature(
      embeddings, hidden, input_pos, cache_slot, mask, mtp_kv_k, mtp_kv_v
  ):
    valid_row = tf.cast(cache_slot >= 0, tf.float32)
    writes = tf.one_hot(
        tf.maximum(cache_slot, 0), DRAFTER_RING_SIZE
    ) * tf.reshape(valid_row, [num_rows, 1])
    keeps = tf.reshape(
        1.0 - tf.reduce_sum(writes, axis=0), [1, 1, DRAFTER_RING_SIZE, 1]
    )
    pos_vals = tf.cast(input_pos + 1, tf.float32) * valid_row
    new_kv_k = mtp_kv_k * keeps + tf.reshape(
        tf.matmul(
            writes, tf.reshape(pos_vals, [num_rows, 1]), transpose_a=True
        ),
        [1, 1, DRAFTER_RING_SIZE, 1],
    )
    new_kv_v = mtp_kv_v * keeps + tf.reshape(
        tf.matmul(
            writes, tf.reshape(valid_row, [num_rows, 1]), transpose_a=True
        ),
        [1, 1, DRAFTER_RING_SIZE, 1],
    )

    stored_pos = (
        tf.cast(
            tf.math.round(tf.reshape(new_kv_k, [DRAFTER_RING_SIZE])), tf.int32
        )
        - 1
    )
    stored_present = tf.reshape(new_kv_v, [DRAFTER_RING_SIZE]) > 0.5
    attended = tf.reshape(mask, [num_rows, DRAFTER_RING_SIZE]) > -1.0
    pad_penalty = tf.cast(
        tf.reduce_any(
            tf.logical_and(
                cache_slot < 0, tf.logical_not(tf.reduce_any(attended, axis=1))
            )
        ),
        tf.int32,
    )

    projected_rows: list[tf.Tensor] = []
    draft_id_list: list[tf.Tensor] = []
    for r in range(num_rows):
      h, x, p = hidden[0, r, :], embeddings[0, r, 0], input_pos[r]
      next_p = p + 1
      is_valid = cache_slot[r] >= 0
      slot_in_win = tf.logical_and(
          stored_present,
          tf.logical_and(
              stored_pos >= 0,
              tf.logical_and(
                  stored_pos <= p, stored_pos > p - DRAFTER_RING_SIZE
              ),
          ),
      )
      bad_att = tf.reduce_any(
          tf.logical_and(attended[r], tf.logical_not(slot_in_win))
      )
      self_att = tf.reduce_any(
          tf.logical_and(
              attended[r],
              tf.logical_and(stored_present, tf.equal(stored_pos, p)),
          )
      )
      bad_slot = tf.not_equal(
          cache_slot[r], tf.math.floormod(tf.maximum(p, 0), DRAFTER_RING_SIZE)
      )
      ring_pen = tf.cast(
          tf.logical_and(
              is_valid,
              tf.logical_or(
                  tf.logical_or(bad_att, tf.logical_not(self_att)), bad_slot
              ),
          ),
          tf.int32,
      )

      kv_next = h[0] + x
      r_next = h[1] + 2.0 * x + 1.0
      ple_next = h[2] + 2.0 * h[3] + 3.0 * x
      ple_c_next = h[4] + 2.0 * ple_next
      raw_pend = h[6] + 5.0 * x + 7.0 * tf.cast(next_p + 1, tf.float32)
      comp_blk = tf.cast(
          tf.equal(tf.math.floormod(next_p + 1, BLOCK_RING_SIZE), 0), tf.float32
      )
      blk_next = h[5] + raw_pend * comp_blk
      pend_next = raw_pend * (1.0 - comp_blk)

      projected_rows.append(
          tf.stack([kv_next, r_next, h[3], x, ple_next, blk_next, pend_next])
      )
      chk = (
          tf.cast(
              tf.math.round(
                  kv_next + r_next + ple_next + ple_c_next + blk_next
              ),
              tf.int32,
          )
          + next_p
      )
      miss = (
          tf.cast(tf.equal(tf.math.floormod(p, 3), 1), tf.int32)
          if with_partial_miss
          else tf.constant(0, dtype=tf.int32)
      )
      draft_id_list.append(
          tf.math.floormod(chk + ring_pen + pad_penalty + miss, VOCAB_SIZE)
      )

    return {
        "draft_ids": tf.reshape(tf.stack(draft_id_list, axis=0), [1, num_rows]),
        "projected": tf.reshape(
            tf.stack(projected_rows, axis=0), [1, num_rows, HIDDEN_DIM]
        ),
        "mtp_kv_k": new_kv_k,
        "mtp_kv_v": new_kv_v,
    }

  return signature


@tf.function(
    input_signature=[tf.TensorSpec([1, 1], tf.int32, name="token_ids")]
)
def _embedder_signature(token_ids):
  val = tf.cast(tf.reshape(token_ids, [1, 1, 1]), tf.float32)
  c1 = tf.math.floormod(val * 3.0 + 1.0, float(VOCAB_SIZE))
  c2 = tf.math.floormod(val * 5.0 + 2.0, float(VOCAB_SIZE))
  return {
      "embeddings": tf.concat([val, c1, c2, tf.ones([1, 1, 1], tf.float32)], -1)
  }


@tf.function(
    input_signature=[tf.TensorSpec([1, PLE_WINDOW], tf.int32, name="token_ids")]
)
def _ple_embedder_signature(token_ids):
  c = tf.cast(tf.maximum(tf.reshape(token_ids, [PLE_WINDOW]), 0), tf.float32)
  vals = tf.stack([c[0] + 2.0 * c[1] + 3.0 * c[2], c[2], c[1], c[0]])
  return {"embeddings": tf.reshape(vals, [1, 1, PLE_LAYERS, PLE_DIM])}


@tf.function(
    input_signature=[
        tf.TensorSpec([1, 1, EMBED_DIM], tf.float32, name="activations"),
        tf.TensorSpec([1], tf.int32, name="input_pos"),
        tf.TensorSpec([1, 1, 1, CONTEXT_SIZE], tf.bool, name="mask"),
        tf.TensorSpec([1, 1, CONTEXT_SIZE, 1], tf.float32, name="kv_cache_k_0"),
        tf.TensorSpec([1, 1, CONTEXT_SIZE, 1], tf.float32, name="kv_cache_v_0"),
    ]
)
def _sequential_drafter_stub_signature(
    activations, input_pos, mask, kv_cache_k_0, kv_cache_v_0
):
  """Returns a signature-only sequential drafter stub."""
  zero = (
      tf.reduce_sum(activations) * 0.0
      + tf.cast(tf.reduce_sum(input_pos), tf.float32) * 0.0
      + tf.reduce_sum(tf.cast(mask, tf.float32)) * 0.0
      + tf.reduce_sum(kv_cache_k_0) * 0.0
      + tf.reduce_sum(kv_cache_v_0) * 0.0
  )
  return {
      "logits": tf.zeros([1, 1, VOCAB_SIZE], dtype=tf.float32) + zero,
      "projected_activations": activations + zero,
  }


def _convert(signatures: Mapping[str, Any]) -> bytes:
  concrete = {k: fn.get_concrete_function() for k, fn in signatures.items()}
  with tempfile.TemporaryDirectory() as d:
    tf.saved_model.save(tf.Module(), d, signatures=concrete)
    conv = tf.lite.TFLiteConverter.from_saved_model(
        d, signature_keys=list(concrete)
    )
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    return conv.convert()


def _reference_next_token(context: Sequence[int]) -> int:
  n = len(context)
  pos = n - 1
  kv_sum = sum(context)
  r_sum = 2 * kv_sum + n
  at = lambda i: context[i] if i >= 0 else 0
  ple = lambda i: 0 if i < 0 else at(i - 2) + 2 * at(i - 1) + 3 * at(i)
  c_sum = ple(pos)
  ple_c_sum = ple(pos - 1) + 2 * ple(pos)
  comp_toks = ((pos + 1) // BLOCK_RING_SIZE) * BLOCK_RING_SIZE
  blk_sum = sum(5 * context[i] + 7 * (i + 1) for i in range(comp_toks))
  return (kv_sum + pos + r_sum + c_sum + ple_c_sum + blk_sum) % VOCAB_SIZE


def _causal_mask(positions: Sequence[int], width: int) -> np.ndarray:
  mask = np.zeros([1, 1, width, CONTEXT_SIZE], dtype=bool)
  for row, pos in enumerate(positions):
    mask[0, 0, row, : pos + 1] = True
  return mask


def _embed_tokens(tokens: Sequence[int], width: int) -> np.ndarray:
  out = np.zeros([1, width, EMBED_DIM], dtype=np.float32)
  for i, tok in enumerate(tokens):
    out[0, i] = [
        float(tok),
        float((tok * 3 + 1) % VOCAB_SIZE),
        float((tok * 5 + 2) % VOCAB_SIZE),
        1.0,
    ]
  return out


def _ple_tokens(
    tokens: Sequence[int], preceding: Sequence[int], width: int
) -> np.ndarray:
  """Encodes windowed 3-gram per-layer embeddings for `tokens`."""
  out = np.zeros([1, width, PLE_LAYERS, PLE_DIM], dtype=np.float32)
  hist = list(preceding) + list(tokens)
  off = len(preceding)
  for i in range(len(tokens)):
    idx = off + i
    a = hist[idx - 2] if idx >= 2 else 0
    b = hist[idx - 1] if idx >= 1 else 0
    c = hist[idx]
    out[0, i, 0] = [float(a + 2 * b + 3 * c), float(c)]
    out[0, i, 1] = [float(b), float(a)]
  return out


def _empty_base_state() -> dict[str, np.ndarray]:
  return {
      "kv_cache_k_0": np.zeros([1, 1, CONTEXT_SIZE, 1], np.float32),
      "kv_cache_v_0": np.zeros([1, 1, CONTEXT_SIZE, 1], np.float32),
      "kv_cache_r_0": np.zeros([1, 1, 1, RECURRENT_SIZE], np.float32),
      "kv_cache_c_0": np.zeros([1, 1, CONV_SIZE, 1], np.float32),
      "kv_cache_ple_c_0_0": np.zeros([1, 1, PLE_CONV_SIZE, 1], np.float32),
      "kv_cache_idx_ring_k_1": np.zeros([1, BLOCK_RING_SIZE, 2], np.float32),
      "kv_cache_idx_block_k_1": np.zeros([1, NUM_BLOCKS, 2], np.float32),
  }


def _check_models(
    base_bytes: bytes,
    base_ring_vstep_bytes: bytes,
    base_incomplete_bytes: bytes,
    exact_drafter_bytes: bytes,
    partial_drafter_bytes: bytes,
) -> None:
  """Self-verifies every generated fixture, micro-block bite, and padding."""
  base = tf.lite.Interpreter(model_content=base_bytes)
  base_rv = tf.lite.Interpreter(model_content=base_ring_vstep_bytes)
  base_inc = tf.lite.Interpreter(model_content=base_incomplete_bytes)
  state_names = tuple(_empty_base_state().keys())

  # Verify incomplete-vstep fixture drops expected outputs.
  inc_sigs = base_inc.get_signature_list()
  assert "mtp_hidden" not in inc_sigs["verify_2"]["outputs"]
  assert "kv_cache_vstep0_r_0" in inc_sigs["verify"]["outputs"]
  assert "kv_cache_vstep1_r_0" not in inc_sigs["verify"]["outputs"]
  assert "kv_cache_vstep2_r_0" in inc_sigs["verify"]["outputs"]

  def run_model(interp, sig, width, tokens, start, preceding, state):
    pos = list(range(start, start + len(tokens))) + [0] * (width - len(tokens))
    out = interp.get_signature_runner(sig)(
        embeddings=_embed_tokens(tokens, width),
        per_layer_embeddings=_ple_tokens(tokens, preceding, width),
        input_pos=np.array(pos, np.int32),
        mask=_causal_mask(range(start, start + len(tokens)), width),
        **state,
    )
    for name in state_names:
      state[name] = out[name]
    return out

  seq = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]

  # 1. Sequential decode matches reference across 3 micro-blocks.
  state = _empty_base_state()
  decode_hiddens: list[np.ndarray] = []
  for p, tok in enumerate(seq):
    out = run_model(base, "decode", 1, [tok], p, seq[:p], state)
    assert int(np.argmax(out["logits"][0, 0])) == _reference_next_token(
        seq[: p + 1]
    )
    decode_hiddens.append(out["mtp_hidden"][0, 0].copy())

  # 2. Prefill + verify_2 / verify_3 / verify agree with sequential decode.
  state = _empty_base_state()
  pre_out = run_model(base, "prefill_8", PREFILL_LENGTH, seq[:5], 0, [], state)
  for p in range(5):
    np.testing.assert_allclose(pre_out["mtp_hidden"][0, p], decode_hiddens[p])
  for sig, width, start in [
      ("verify_2", 2, 5),
      ("verify_3", 3, 7),
      ("verify", 4, 10),
  ]:
    out = run_model(
        base, sig, width, seq[start : start + width], start, seq[:start], state
    )
    for i in range(width):
      assert int(np.argmax(out["logits"][0, i])) == _reference_next_token(
          seq[: start + i + 1]
      )
      np.testing.assert_allclose(
          out["mtp_hidden"][0, i], decode_hiddens[start + i]
      )

  # 3. Unguarded rejected draft at s == R - 2 (pos 2), W = 2 wipes ring and
  # corrupts pos 3; guarded 1-row pass and ring-vstep rollback both stay exact.
  expected_pos3 = _reference_next_token(seq[:4])
  for interp, toks, roll_ring, expect_match, expect_zero_ring in [
      (base, [seq[2], 15], False, False, True),
      (base, [seq[2]], False, True, False),
      (base_rv, [seq[2], 15], True, True, True),
  ]:
    st = _empty_base_state()
    run_model(interp, "prefill_8", PREFILL_LENGTH, seq[:2], 0, [], st)
    out = run_model(interp, "verify_2", 2, toks, 2, seq[:2], st)
    if expect_zero_ring:
      assert np.all(st["kv_cache_idx_ring_k_1"] == 0.0)
    suffixes = ("r_0", "c_0", "ple_c_0_0") + (
        ("idx_ring_k_1",) if roll_ring else ()
    )
    for sfx in suffixes:
      st[f"kv_cache_{sfx}"] = out[f"kv_cache_vstep0_{sfx}"]
    dec = run_model(interp, "decode", 1, [seq[3]], 3, seq[:3], st)
    pred = int(np.argmax(dec["logits"][0, 0]))
    assert (pred == expected_pos3) == expect_match

  # 4. Exact and partial drafters across mtp_step ring wrap + padded mtp_prime.
  for drafter_bytes, is_partial in [
      (exact_drafter_bytes, False),
      (partial_drafter_bytes, True),
  ]:
    drafter = tf.lite.Interpreter(model_content=drafter_bytes)
    kv_k = np.zeros([1, 1, DRAFTER_RING_SIZE, 1], np.float32)
    kv_v = np.zeros([1, 1, DRAFTER_RING_SIZE, 1], np.float32)
    slot_pos = [-1] * DRAFTER_RING_SIZE
    for p in range(len(seq) - 2):
      slot = p % DRAFTER_RING_SIZE
      slot_pos[slot] = p
      mask = np.full([1, 1, 1, DRAFTER_RING_SIZE], MASKED_VALUE, np.float32)
      for s in range(DRAFTER_RING_SIZE):
        if 0 <= slot_pos[s] <= p and slot_pos[s] > p - DRAFTER_RING_SIZE:
          mask[0, 0, 0, s] = 0.0
      out = drafter.get_signature_runner("mtp_step")(
          embeddings=_embed_tokens([seq[p + 1]], 1),
          hidden=decode_hiddens[p].reshape([1, 1, HIDDEN_DIM]),
          input_pos=np.array([p], np.int32),
          cache_slot=np.array([slot], np.int32),
          mask=mask,
          mtp_kv_k=kv_k,
          mtp_kv_v=kv_v,
      )
      kv_k, kv_v = out["mtp_kv_k"], out["mtp_kv_v"]
      np.testing.assert_allclose(out["projected"][0, 0], decode_hiddens[p + 1])
      exp = _reference_next_token(seq[: p + 2])
      if is_partial and (p % 3 == 1):
        exp = (exp + 1) % VOCAB_SIZE
      assert int(out["draft_ids"][0, 0]) == exp

    # Padded 2-row mtp_prime (rows 2..3 padded with cache_slot=-1) + penalty.
    kv_k = np.zeros([1, 1, DRAFTER_RING_SIZE, 1], np.float32)
    kv_v = np.zeros([1, 1, DRAFTER_RING_SIZE, 1], np.float32)
    hid = np.zeros([1, DRAFTER_PRIME_ROWS, HIDDEN_DIM], np.float32)
    hid[0, 0], hid[0, 1] = decode_hiddens[0], decode_hiddens[1]
    pmask = np.full(
        [1, 1, DRAFTER_PRIME_ROWS, DRAFTER_RING_SIZE], MASKED_VALUE, np.float32
    )
    pmask[0, 0, 0, 0] = 0.0
    pmask[0, 0, 1, 0:2] = 0.0
    pmask[0, 0, 2:, 0] = 0.0  # fallback slot for padded rows
    pout = drafter.get_signature_runner("mtp_prime")(
        embeddings=_embed_tokens([seq[1], seq[2]], DRAFTER_PRIME_ROWS),
        hidden=hid,
        input_pos=np.array([0, 1, 1, 1], np.int32),
        cache_slot=np.array([0, 1, -1, -1], np.int32),
        mask=pmask,
        mtp_kv_k=kv_k,
        mtp_kv_v=kv_v,
    )
    exp1 = _reference_next_token(seq[:3])
    if is_partial:
      exp1 = (exp1 + 1) % VOCAB_SIZE  # p = 1 triggers partial miss
    assert int(pout["draft_ids"][0, 1]) == exp1
    bad_mask = pmask.copy()
    bad_mask[0, 0, 2, :] = MASKED_VALUE  # padded row attends nothing -> penalty
    bad_out = drafter.get_signature_runner("mtp_prime")(
        embeddings=_embed_tokens([seq[1], seq[2]], DRAFTER_PRIME_ROWS),
        hidden=hid,
        input_pos=np.array([0, 1, 1, 1], np.int32),
        cache_slot=np.array([0, 1, -1, -1], np.int32),
        mask=bad_mask,
        mtp_kv_k=kv_k,
        mtp_kv_v=kv_v,
    )
    assert int(bad_out["draft_ids"][0, 1]) != exp1


def _write(output_dir: str, filename: str, data: bytes) -> None:
  path = os.path.join(output_dir, filename)
  with open(path, "wb") as f:
    f.write(data)
  print(f"Wrote {path} ({len(data)} bytes)")


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  output_dir = _OUTPUT_DIR.value
  os.makedirs(output_dir, exist_ok=True)

  embedder_bytes = _convert({"embedder": _embedder_signature})
  ple_embedder_bytes = _convert({"per_layer_embedder": _ple_embedder_signature})
  base_bytes = _convert({
      "prefill_8": _base_signature(PREFILL_LENGTH, with_logits=False),
      "decode": _base_signature(1, with_logits=True),
      "verify_2": _base_signature(2, with_logits=True, emit_vstep=True),
      "verify_3": _base_signature(3, with_logits=True, emit_vstep=True),
      "verify": _base_signature(4, with_logits=True, emit_vstep=True),
  })
  base_ring_vstep_bytes = _convert({
      "prefill_8": _base_signature(PREFILL_LENGTH, with_logits=False),
      "decode": _base_signature(1, with_logits=True),
      "verify_2": _base_signature(
          2, with_logits=True, emit_vstep=True, emit_ring_vstep=True
      ),
      "verify": _base_signature(
          4, with_logits=True, emit_vstep=True, emit_ring_vstep=True
      ),
  })
  base_incomplete_bytes = _convert({
      "prefill_8": _base_signature(PREFILL_LENGTH, with_logits=False),
      "decode": _base_signature(1, with_logits=True),
      "verify_2": _base_signature(
          2, with_logits=True, with_mtp_hidden=False, emit_vstep=True
      ),
      "verify": _base_signature(
          4, with_logits=True, emit_vstep=True, drop_r_vstep_index=1
      ),
  })
  drafter_exact_bytes = _convert({
      "mtp_step": _drafter_signature(1, with_partial_miss=False),
      "mtp_prime": _drafter_signature(
          DRAFTER_PRIME_ROWS, with_partial_miss=False
      ),
  })
  drafter_partial_bytes = _convert({
      "mtp_step": _drafter_signature(1, with_partial_miss=True),
      "mtp_prime": _drafter_signature(
          DRAFTER_PRIME_ROWS, with_partial_miss=True
      ),
  })
  drafter_no_prime_bytes = _convert({
      "mtp_step": _drafter_signature(1, with_partial_miss=False),
  })
  drafter_sequential_stub_bytes = _convert({
      "mtp": _sequential_drafter_stub_signature,
  })

  _check_models(
      base_bytes,
      base_ring_vstep_bytes,
      base_incomplete_bytes,
      drafter_exact_bytes,
      drafter_partial_bytes,
  )

  for name, blob in [
      ("fake_embedder.tflite", embedder_bytes),
      ("fake_ple_embedder.tflite", ple_embedder_bytes),
      ("fake_base.tflite", base_bytes),
      ("fake_base_ring_vstep.tflite", base_ring_vstep_bytes),
      ("fake_base_incomplete_vstep.tflite", base_incomplete_bytes),
      ("fake_drafter_exact.tflite", drafter_exact_bytes),
      ("fake_drafter_partial.tflite", drafter_partial_bytes),
      ("fake_drafter_no_prime.tflite", drafter_no_prime_bytes),
      ("fake_drafter_sequential_stub.tflite", drafter_sequential_stub_bytes),
  ]:
    _write(output_dir, name, blob)


if __name__ == "__main__":
  app.run(main)
