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

"""Generates exact, weightless fake models for parallel MTP drafter tests.

Produces two synthetic model families (TFLite builtins only) and negative
detection fixtures:
  - Family L (local ring + global KV, Markov AR head):
      V=32, S=64, S_l=16, W=6, prefill=8, L_v=5, n=6, D=4, K=4.
  - Family G (global KV only, no head):
      V=24, S=48, prefill=8, L_v=5, n=3, D=4.

Every generated model is self-checked with an independent NumPy reference
implementation before writing to disk.

Usage:
  python3 generate_fake_models.py --output_dir=/path/to/testdata
"""

from collections.abc import Mapping, Sequence
import dataclasses
import os
import tempfile
from typing import Any

from absl import app
from absl import flags
import numpy as np
import tensorflow as tf

_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    default=None,
    help="Directory for generated .tflite files.",
    required=True,
)


@dataclasses.dataclass(frozen=True)
class _FamilySpec:
  """Synthetic dimensions for one parallel MTP test fixture family.

  Attributes:
    vocab_size: Vocabulary size (V).
    global_context: Global KV cache length (S).
    local_ring: Local ring KV cache length (S_l), or 0 when global-only.
    sliding_window: Sliding window width (W), or 0 when global-only.
    prefill_length: Row count of the `prefill_8` signature.
    verify_width: Row count of the `verify` signature (L_v).
    slot_size: Slot count of `mtp_drafter` (n).
    embed_dim: Embedding and activation vector width (D).
    markov_top_k: Candidate width of `markov_ar_head` (K), or 0 without a head.
  """

  vocab_size: int
  global_context: int
  local_ring: int
  sliding_window: int
  prefill_length: int
  verify_width: int
  slot_size: int
  embed_dim: int
  markov_top_k: int


FAMILY_L = _FamilySpec(
    vocab_size=32,
    global_context=64,
    local_ring=16,
    sliding_window=6,
    prefill_length=8,
    verify_width=5,
    slot_size=6,
    embed_dim=4,
    markov_top_k=4,
)

FAMILY_G = _FamilySpec(
    vocab_size=24,
    global_context=48,
    local_ring=0,
    sliding_window=0,
    prefill_length=8,
    verify_width=5,
    slot_size=3,
    embed_dim=4,
    markov_top_k=0,
)

_EMBED_DIM = 4


def _scores(tok: tf.Tensor, vocab_size: int) -> tf.Tensor:
  """Builds peaked logits `4*1[x] + 3*1[x+1] + 2*1[x+2]` modulo `vocab_size`."""
  return (
      4.0 * tf.one_hot(tf.math.floormod(tok, vocab_size), vocab_size)
      + 3.0 * tf.one_hot(tf.math.floormod(tok + 1, vocab_size), vocab_size)
      + 2.0 * tf.one_hot(tf.math.floormod(tok + 2, vocab_size), vocab_size)
  )


@tf.function(
    input_signature=[tf.TensorSpec([1, 1], tf.int32, name="token_ids")]
)
def _embedder_signature(token_ids: tf.Tensor) -> dict[str, tf.Tensor]:
  """Maps `[1, 1]` token IDs to `[1, 1, 4]` embeddings with channel 0 = id."""
  val = tf.cast(tf.reshape(token_ids, [1, 1, 1]), tf.float32)
  c1 = tf.math.floormod(val * 3.0 + 1.0, 32.0)
  c2 = tf.math.floormod(val * 5.0 + 2.0, 32.0)
  return {
      "embeddings": tf.concat(
          [val, c1, c2, tf.ones([1, 1, 1], tf.float32)], axis=-1
      )
  }


def _compute_base_outputs(
    family: _FamilySpec,
    num_tokens: int,
    is_prefill: bool,
    clamped_ring: bool,
    embeddings: tf.Tensor,
    input_pos: tf.Tensor,
    mask: tf.Tensor,
    local_mask: tf.Tensor | None,
    kv_cache_k_0: tf.Tensor,
    kv_cache_v_0: tf.Tensor,
    kv_cache_k_1: tf.Tensor | None,
    kv_cache_v_1: tf.Tensor | None,
) -> dict[str, tf.Tensor]:
  """Shared graph body for base `prefill_8`, `decode`, and `verify`."""
  global_ctx = family.global_context
  local_ring = family.local_ring
  vocab_size = family.vocab_size
  embed_dim = family.embed_dim

  tok = tf.reshape(embeddings[:, :, 0], [num_tokens])
  pos0 = tf.maximum(input_pos[0], 0)
  step_range = tf.range(num_tokens, dtype=tf.int32)
  pos = pos0 + step_range

  mask_2d = tf.reshape(mask, [num_tokens, global_ctx])
  all_kv = tf.range(global_ctx, dtype=tf.int32)
  diag = tf.equal(all_kv[None, :] - pos0, step_range[:, None])
  valid = tf.reduce_any(tf.logical_and(mask_2d, diag), axis=1)
  is_valid = tf.cast(valid, tf.float32)

  if is_prefill:
    write_vals = tok
    writes_0 = tf.one_hot(pos, global_ctx) * tf.reshape(
        is_valid, [num_tokens, 1]
    )
  else:
    garbage = 1000.0 + tf.cast(step_range, tf.float32)
    write_vals = is_valid * tok + (1.0 - is_valid) * garbage
    writes_0 = tf.one_hot(pos, global_ctx)

  keeps_0 = tf.reshape(
      1.0 - tf.reduce_sum(writes_0, axis=0), [1, 1, global_ctx, 1]
  )
  upd_0 = tf.reshape(
      tf.matmul(
          writes_0, tf.reshape(write_vals, [num_tokens, 1]), transpose_a=True
      ),
      [1, 1, global_ctx, 1],
  )
  new_k0 = kv_cache_k_0 * keeps_0 + upd_0
  new_v0 = kv_cache_v_0 * keeps_0 + upd_0

  outputs: dict[str, tf.Tensor] = {
      "kv_cache_k_0": new_k0,
      "kv_cache_v_0": new_v0,
  }

  new_k1: tf.Tensor | None = None
  new_v1: tf.Tensor | None = None
  if local_ring > 0:
    assert local_mask is not None
    assert kv_cache_k_1 is not None
    assert kv_cache_v_1 is not None
    if is_prefill:
      slots = tf.math.floormod(pos, local_ring)
      writes_1 = tf.one_hot(slots, local_ring) * tf.reshape(
          is_valid, [num_tokens, 1]
      )
    else:
      if clamped_ring:
        base_slot = tf.minimum(
            tf.math.floormod(pos0, local_ring), local_ring - num_tokens
        )
        slots = base_slot + step_range
      else:
        slots = tf.math.floormod(pos, local_ring)
      writes_1 = tf.one_hot(slots, local_ring)

    keeps_1 = tf.reshape(
        1.0 - tf.reduce_sum(writes_1, axis=0), [1, 1, local_ring, 1]
    )
    upd_1 = tf.reshape(
        tf.matmul(
            writes_1, tf.reshape(write_vals, [num_tokens, 1]), transpose_a=True
        ),
        [1, 1, local_ring, 1],
    )
    k1_next = kv_cache_k_1 * keeps_1 + upd_1
    v1_next = kv_cache_v_1 * keeps_1 + upd_1
    if is_prefill:
      lm_zero = tf.reduce_sum(tf.cast(local_mask, tf.float32)) * 0.0
      k1_next = k1_next + lm_zero
      v1_next = v1_next + lm_zero
    outputs["kv_cache_k_1"] = k1_next
    outputs["kv_cache_v_1"] = v1_next
    new_k1 = k1_next
    new_v1 = v1_next

  if is_prefill:
    return outputs

  k0_eff = (new_k0 + new_v0) * 0.5
  g_vals = tf.reshape(
      tf.matmul(tf.cast(mask, tf.float32), k0_eff), [num_tokens]
  )
  if local_ring > 0:
    assert local_mask is not None
    assert new_k1 is not None
    assert new_v1 is not None
    k1_eff = (new_k1 + new_v1) * 0.5
    lw_vals = tf.reshape(
        tf.matmul(tf.cast(local_mask, tf.float32), k1_eff), [num_tokens]
    )
  else:
    lw_vals = tf.zeros([num_tokens], dtype=tf.float32)

  chk = tf.cast(tf.math.round(g_vals + 3.0 * lw_vals), tf.int32) + pos
  next_tok = tf.math.floormod(chk, vocab_size)
  outputs["logits"] = tf.reshape(
      _scores(next_tok, vocab_size), [1, num_tokens, vocab_size]
  )
  outputs["activations"] = tf.reshape(
      tf.stack(
          [
              g_vals,
              lw_vals,
              tf.cast(pos, tf.float32),
              tf.ones([num_tokens], tf.float32),
          ],
          axis=-1,
      ),
      [1, num_tokens, embed_dim],
  )
  return outputs


def _base_signature(
    family: _FamilySpec,
    num_tokens: int,
    is_prefill: bool,
    clamped_ring: bool = False,
) -> Any:
  """Returns a TF signature function for one base model signature."""
  global_ctx = family.global_context
  local_ring = family.local_ring
  embed_dim = family.embed_dim

  if local_ring > 0:
    local_cols = local_ring + num_tokens if is_prefill else local_ring
    in_specs = [
        tf.TensorSpec(
            [1, num_tokens, embed_dim], tf.float32, name="embeddings"
        ),
        tf.TensorSpec([num_tokens], tf.int32, name="input_pos"),
        tf.TensorSpec([1, 1, num_tokens, global_ctx], tf.bool, name="mask"),
        tf.TensorSpec(
            [1, 1, num_tokens, local_cols], tf.bool, name="local_mask"
        ),
        tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_k_0"),
        tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_v_0"),
        tf.TensorSpec([1, 1, local_ring, 1], tf.float32, name="kv_cache_k_1"),
        tf.TensorSpec([1, 1, local_ring, 1], tf.float32, name="kv_cache_v_1"),
    ]

    @tf.function(input_signature=in_specs)
    def local_signature(
        embeddings: tf.Tensor,
        input_pos: tf.Tensor,
        mask: tf.Tensor,
        local_mask: tf.Tensor,
        kv_cache_k_0: tf.Tensor,
        kv_cache_v_0: tf.Tensor,
        kv_cache_k_1: tf.Tensor,
        kv_cache_v_1: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
      return _compute_base_outputs(
          family=family,
          num_tokens=num_tokens,
          is_prefill=is_prefill,
          clamped_ring=clamped_ring,
          embeddings=embeddings,
          input_pos=input_pos,
          mask=mask,
          local_mask=local_mask,
          kv_cache_k_0=kv_cache_k_0,
          kv_cache_v_0=kv_cache_v_0,
          kv_cache_k_1=kv_cache_k_1,
          kv_cache_v_1=kv_cache_v_1,
      )

    return local_signature

  in_specs = [
      tf.TensorSpec([1, num_tokens, embed_dim], tf.float32, name="embeddings"),
      tf.TensorSpec([num_tokens], tf.int32, name="input_pos"),
      tf.TensorSpec([1, 1, num_tokens, global_ctx], tf.bool, name="mask"),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_k_0"),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_v_0"),
  ]

  @tf.function(input_signature=in_specs)
  def global_signature(
      embeddings: tf.Tensor,
      input_pos: tf.Tensor,
      mask: tf.Tensor,
      kv_cache_k_0: tf.Tensor,
      kv_cache_v_0: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    return _compute_base_outputs(
        family=family,
        num_tokens=num_tokens,
        is_prefill=is_prefill,
        clamped_ring=False,
        embeddings=embeddings,
        input_pos=input_pos,
        mask=mask,
        local_mask=None,
        kv_cache_k_0=kv_cache_k_0,
        kv_cache_v_0=kv_cache_v_0,
        kv_cache_k_1=None,
        kv_cache_v_1=None,
    )

  return global_signature


def _compute_drafter_outputs(
    family: _FamilySpec,
    with_head: bool,
    with_partial_miss: bool,
    activations: tf.Tensor,
    embeddings: tf.Tensor,
    input_pos: tf.Tensor,
    mask: tf.Tensor,
    local_mask: tf.Tensor | None,
    kv_cache_k_0: tf.Tensor,
    kv_cache_v_0: tf.Tensor,
    kv_cache_k_1: tf.Tensor | None,
    kv_cache_v_1: tf.Tensor | None,
) -> dict[str, tf.Tensor]:
  """Shared unrolled graph body for `mtp_drafter` (bidirectional + anchor)."""
  global_ctx = family.global_context
  local_ring = family.local_ring
  sliding_window = family.sliding_window
  vocab_size = family.vocab_size
  slot_size = family.slot_size

  k0 = tf.reshape((kv_cache_k_0 + kv_cache_v_0) * 0.5, [global_ctx])
  mask_f = tf.cast(
      tf.reshape(mask, [slot_size, global_ctx + slot_size]), tf.float32
  )
  if local_ring > 0:
    assert local_mask is not None
    assert kv_cache_k_1 is not None
    assert kv_cache_v_1 is not None
    k1 = tf.reshape((kv_cache_k_1 + kv_cache_v_1) * 0.5, [local_ring])
    local_f = tf.cast(
        tf.reshape(local_mask, [slot_size, local_ring + slot_size]), tf.float32
    )
  else:
    k1 = None
    local_f = None

  h_g = activations[0, 0, 0]
  h_pos = activations[0, 0, 2]
  p_expected = tf.cast(tf.math.round(h_pos), tf.int32) + 1

  # Active slots are identified by the diagonal of `mask`'s draft block.
  active = tf.stack(
      [mask_f[j, global_ctx + j] for j in range(slot_size)], axis=0
  )
  all_global = tf.range(global_ctx, dtype=tf.int32)
  expected_global_ctx = tf.cast(all_global < p_expected, tf.float32)

  if local_ring > 0:
    last_pos = p_expected - 1
    ring_cols = tf.range(local_ring, dtype=tf.int32)
    slot_y = last_pos - tf.math.floormod(last_pos - ring_cols, local_ring)
    expected_local_ctx = tf.cast(
        tf.logical_and(slot_y >= 0, slot_y >= p_expected - sliding_window + 1),
        tf.float32,
    )
  else:
    expected_local_ctx = None

  xs: list[tf.Tensor] = [embeddings[0, 0, 0]]
  drafts: list[tf.Tensor] = []

  for i in range(slot_size):
    g_c = tf.reduce_sum(mask_f[i, :global_ctx] * k0)
    g_d = tf.add_n([mask_f[i, global_ctx + j] * xs[j] for j in range(i + 1)])
    g_c_clean = tf.reduce_sum(expected_global_ctx * k0)
    g_d_clean = tf.add_n(xs[: i + 1])

    bad_g_ctx = tf.reduce_sum(
        tf.abs(mask_f[i, :global_ctx] - expected_global_ctx)
    )
    bad_g_draft = tf.reduce_sum(tf.abs(mask_f[i, global_ctx:] - active))

    if local_ring > 0:
      assert k1 is not None
      assert local_f is not None
      assert expected_local_ctx is not None
      # Exclude context positions older than row i's true sliding window
      # [p + i - W + 1, p + i] from the anchor-relative local mask.
      keep_ctx_i = tf.ones([local_ring], dtype=tf.float32)
      for m in range(min(i, sliding_window - 1)):
        pos_drop = p_expected - sliding_window + 1 + m
        is_valid_drop = tf.cast(pos_drop >= 0, tf.float32)
        slot_drop = tf.math.floormod(tf.maximum(pos_drop, 0), local_ring)
        keep_ctx_i = keep_ctx_i * (
            1.0 - tf.one_hot(slot_drop, local_ring) * is_valid_drop
        )
      l_c = tf.reduce_sum(local_f[i, :local_ring] * keep_ctx_i * k1)
      l_c_clean = tf.reduce_sum(expected_local_ctx * keep_ctx_i * k1)

      draft_start = max(0, i - sliding_window + 1)
      l_d = tf.add_n([
          local_f[i, local_ring + j] * xs[j] for j in range(draft_start, i + 1)
      ])
      l_d_clean = tf.add_n(xs[draft_start : i + 1])

      bad_l_ctx = tf.reduce_sum(
          tf.abs(local_f[i, :local_ring] - expected_local_ctx)
      )
      bad_l_draft = tf.reduce_sum(tf.abs(local_f[i, local_ring:] - active))
    else:
      l_c = tf.constant(0.0, dtype=tf.float32)
      l_d = tf.constant(0.0, dtype=tf.float32)
      l_c_clean = tf.constant(0.0, dtype=tf.float32)
      l_d_clean = tf.constant(0.0, dtype=tf.float32)
      bad_l_ctx = tf.constant(0.0, dtype=tf.float32)
      bad_l_draft = tf.constant(0.0, dtype=tf.float32)

    expected_pos_f = h_pos + float(1 + i)
    pos_i = input_pos[i]
    bad_pos = tf.abs(tf.cast(pos_i, tf.float32) - expected_pos_f) > 0.25
    delta_pos = pos_i - (p_expected + i)
    # Non-cancelling penalty (5 or 7) so any position shift changes output.
    pen_pos = tf.where(
        bad_pos,
        tf.where(
            tf.equal(tf.math.floormod(delta_pos + 5, vocab_size), 0),
            tf.constant(7, dtype=tf.int32),
            tf.constant(5, dtype=tf.int32),
        ),
        tf.constant(0, dtype=tf.int32),
    )
    bad_hg = (
        tf.abs(g_c - h_g) > 0.25
        if i == 0
        else tf.constant(False, dtype=tf.bool)
    )
    bad_self_0 = (
        mask_f[0, global_ctx] < 0.5
        if i == 0
        else tf.constant(False, dtype=tf.bool)
    )
    bad_mask_or_hg = tf.logical_or(
        tf.logical_or(bad_hg, bad_self_0),
        (bad_g_ctx + bad_g_draft + bad_l_ctx + bad_l_draft) > 0.5,
    )

    miss = (
        tf.cast(tf.equal(tf.math.floormod(pos_i, 5), 3), tf.int32)
        if with_partial_miss
        else tf.constant(0, dtype=tf.int32)
    )
    total_from_masks = (
        tf.cast(tf.math.round(g_c + g_d + 3.0 * (l_c + l_d)), tf.int32) + pos_i
    )
    clean_total = (
        tf.cast(
            tf.math.round(
                g_c_clean + g_d_clean + 3.0 * (l_c_clean + l_d_clean)
            ),
            tf.int32,
        )
        + p_expected
        + i
    )
    base_d = tf.math.floormod(total_from_masks + pen_pos + miss, vocab_size)
    clean_d = tf.math.floormod(clean_total + miss, vocab_size)
    # When positions match (p_expected == p) but a mask bit or hG deviates,
    # ensure modular arithmetic never accidentally matches clean_d.
    force_shift = tf.logical_and(
        tf.logical_not(bad_pos),
        tf.logical_and(bad_mask_or_hg, tf.equal(base_d, clean_d)),
    )
    d_next = tf.where(
        force_shift,
        tf.math.floormod(base_d + 1, vocab_size),
        base_d,
    )
    drafts.append(d_next)
    xs.append(tf.cast(d_next, tf.float32))

  if with_head:
    logits = tf.reshape(_scores(drafts[0], vocab_size), [1, 1, vocab_size])
    base_rows: list[tf.Tensor] = []
    for r in range(slot_size - 1):
      truth = drafts[r + 1]
      decoy = tf.math.floormod(drafts[r] + 7, vocab_size)
      decoy_diff = tf.cast(tf.not_equal(decoy, truth), tf.float32)
      third = tf.math.floormod(truth + 2, vocab_size)
      row = (
          4.0 * tf.one_hot(truth, vocab_size)
          + 5.0 * decoy_diff * tf.one_hot(decoy, vocab_size)
          + 0.5 * tf.one_hot(third, vocab_size)
      )
      base_rows.append(row)
    base_logits = tf.reshape(
        tf.stack(base_rows, axis=0), [1, slot_size - 1, vocab_size]
    )
    return {"logits": logits, "base_logits": base_logits}

  logits = tf.reshape(
      tf.stack([_scores(d, vocab_size) for d in drafts], axis=0),
      [1, slot_size, vocab_size],
  )
  return {"logits": logits}


def _mtp_drafter_signature(
    family: _FamilySpec,
    with_head: bool,
    with_partial_miss: bool = False,
) -> Any:
  """Returns a TF signature function for `mtp_drafter`."""
  global_ctx = family.global_context
  local_ring = family.local_ring
  slot_size = family.slot_size
  embed_dim = family.embed_dim

  if local_ring > 0:
    in_specs = [
        tf.TensorSpec([1, 1, embed_dim], tf.float32, name="activations"),
        tf.TensorSpec([1, 1, embed_dim], tf.float32, name="embeddings"),
        tf.TensorSpec([slot_size], tf.int32, name="input_pos"),
        tf.TensorSpec(
            [1, 1, slot_size, global_ctx + slot_size], tf.bool, name="mask"
        ),
        tf.TensorSpec(
            [1, 1, slot_size, local_ring + slot_size],
            tf.bool,
            name="local_mask",
        ),
        tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_k_0"),
        tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_v_0"),
        tf.TensorSpec([1, 1, local_ring, 1], tf.float32, name="kv_cache_k_1"),
        tf.TensorSpec([1, 1, local_ring, 1], tf.float32, name="kv_cache_v_1"),
    ]

    @tf.function(input_signature=in_specs)
    def local_drafter(
        activations: tf.Tensor,
        embeddings: tf.Tensor,
        input_pos: tf.Tensor,
        mask: tf.Tensor,
        local_mask: tf.Tensor,
        kv_cache_k_0: tf.Tensor,
        kv_cache_v_0: tf.Tensor,
        kv_cache_k_1: tf.Tensor,
        kv_cache_v_1: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
      return _compute_drafter_outputs(
          family=family,
          with_head=with_head,
          with_partial_miss=with_partial_miss,
          activations=activations,
          embeddings=embeddings,
          input_pos=input_pos,
          mask=mask,
          local_mask=local_mask,
          kv_cache_k_0=kv_cache_k_0,
          kv_cache_v_0=kv_cache_v_0,
          kv_cache_k_1=kv_cache_k_1,
          kv_cache_v_1=kv_cache_v_1,
      )

    return local_drafter

  in_specs = [
      tf.TensorSpec([1, 1, embed_dim], tf.float32, name="activations"),
      tf.TensorSpec([1, 1, embed_dim], tf.float32, name="embeddings"),
      tf.TensorSpec([slot_size], tf.int32, name="input_pos"),
      tf.TensorSpec(
          [1, 1, slot_size, global_ctx + slot_size], tf.bool, name="mask"
      ),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_k_0"),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_v_0"),
  ]

  @tf.function(input_signature=in_specs)
  def global_drafter(
      activations: tf.Tensor,
      embeddings: tf.Tensor,
      input_pos: tf.Tensor,
      mask: tf.Tensor,
      kv_cache_k_0: tf.Tensor,
      kv_cache_v_0: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    return _compute_drafter_outputs(
        family=family,
        with_head=with_head,
        with_partial_miss=with_partial_miss,
        activations=activations,
        embeddings=embeddings,
        input_pos=input_pos,
        mask=mask,
        local_mask=None,
        kv_cache_k_0=kv_cache_k_0,
        kv_cache_v_0=kv_cache_v_0,
        kv_cache_k_1=None,
        kv_cache_v_1=None,
    )

  return global_drafter


def _markov_ar_head_signature(family: _FamilySpec) -> Any:
  """Returns a TF signature function for `markov_ar_head`."""
  vocab_size = family.vocab_size
  top_k = family.markov_top_k
  in_specs = [
      tf.TensorSpec([1, top_k], tf.float32, name="logits"),
      tf.TensorSpec([1], tf.int32, name="prev_token"),
      tf.TensorSpec([1, top_k], tf.int32, name="topk_indices"),
  ]

  @tf.function(input_signature=in_specs)
  def signature(
      logits: tf.Tensor,
      prev_token: tf.Tensor,
      topk_indices: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    decoy = tf.math.floormod(prev_token[0] + 7, vocab_size)
    is_decoy = tf.cast(tf.equal(topk_indices, decoy), tf.float32)
    refined = 30.0 * tf.math.tanh((logits - 3.0 * is_decoy) / 30.0)
    return {"refined_logits": tf.reshape(refined, [1, top_k])}

  return signature


def _sequential_named_mtp_drafter_signature(family: _FamilySpec) -> Any:
  """Returns a sequential-shaped signature keyed `mtp_drafter`."""
  global_ctx = family.global_context
  vocab_size = family.vocab_size
  embed_dim = family.embed_dim
  in_specs = [
      tf.TensorSpec([1, 1, embed_dim], tf.float32, name="activations"),
      tf.TensorSpec([1], tf.int32, name="input_pos"),
      tf.TensorSpec([1, 1, 1, global_ctx], tf.bool, name="mask"),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_k_0"),
      tf.TensorSpec([1, 1, global_ctx, 1], tf.float32, name="kv_cache_v_0"),
  ]

  @tf.function(input_signature=in_specs)
  def signature(
      activations: tf.Tensor,
      input_pos: tf.Tensor,
      mask: tf.Tensor,
      kv_cache_k_0: tf.Tensor,
      kv_cache_v_0: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    zero = (
        tf.reduce_sum(activations) * 0.0
        + tf.cast(tf.reduce_sum(input_pos), tf.float32) * 0.0
        + tf.reduce_sum(tf.cast(mask, tf.float32)) * 0.0
        + tf.reduce_sum(kv_cache_k_0) * 0.0
        + tf.reduce_sum(kv_cache_v_0) * 0.0
    )
    return {
        "logits": tf.zeros([1, 1, vocab_size], dtype=tf.float32) + zero,
        "projected_activations": activations + zero,
    }

  return signature


def _convert(signatures: Mapping[str, Any]) -> bytes:
  """Converts `signatures` to a TFLite flatbuffer using builtins only."""
  concrete = {k: fn.get_concrete_function() for k, fn in signatures.items()}
  with tempfile.TemporaryDirectory() as tmp_dir:
    tf.saved_model.save(tf.Module(), tmp_dir, signatures=concrete)
    converter = tf.lite.TFLiteConverter.from_saved_model(
        tmp_dir, signature_keys=list(concrete)
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    return converter.convert()


# Independent NumPy reference implementations for self-verification.


def _reference_next_token(family: _FamilySpec, context: Sequence[int]) -> int:
  """Returns the exact next token predicted by `family` after `context`."""
  ctx_len = len(context)
  query_pos = ctx_len - 1
  global_sum = sum(context)
  if family.local_ring > 0:
    win = min(family.sliding_window, ctx_len)
    local_sum = sum(context[-win:])
  else:
    local_sum = 0
  return (global_sum + 3 * local_sum + query_pos) % family.vocab_size


def _reference_continuation(
    family: _FamilySpec, prompt: Sequence[int], num_tokens: int
) -> list[int]:
  """Appends `num_tokens` greedy reference predictions to `prompt`."""
  seq = list(prompt)
  for _ in range(num_tokens):
    seq.append(_reference_next_token(family, seq))
  return seq


def _embed_tokens(tokens: Sequence[int], width: int) -> np.ndarray:
  """Builds `[1, width, 4]` synthetic embeddings matching the embedder."""
  out = np.zeros([1, width, _EMBED_DIM], dtype=np.float32)
  for i, tok in enumerate(tokens):
    out[0, i] = [
        float(tok),
        float((tok * 3 + 1) % 32),
        float((tok * 5 + 2) % 32),
        1.0,
    ]
  return out


def _numpy_parallel_mtp_inputs(
    global_context: int,
    local_ring: int,
    sliding_window: int,
    slot_size: int,
    position: int,
    num_drafts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Independent NumPy default inputs (bidirectional + anchor + masked)."""
  input_pos = np.zeros([slot_size], dtype=np.int32)
  mask = np.zeros([1, 1, slot_size, global_context + slot_size], dtype=bool)
  local_mask = (
      np.zeros([1, 1, slot_size, local_ring + slot_size], dtype=bool)
      if local_ring > 0
      else None
  )

  for i in range(num_drafts):
    input_pos[i] = position + i
    for c in range(global_context):
      mask[0, 0, i, c] = c < position
    for j in range(slot_size):
      mask[0, 0, i, global_context + j] = j < num_drafts
    if local_mask is not None:
      last = position - 1
      for c in range(local_ring):
        y_c = last - ((last - c) % local_ring)
        local_mask[0, 0, i, c] = (y_c >= 0) and (
            y_c >= position - sliding_window + 1
        )
      for j in range(slot_size):
        local_mask[0, 0, i, local_ring + j] = j < num_drafts

  return input_pos, mask, local_mask


def _numpy_base_masks(
    family: _FamilySpec,
    width: int,
    start_pos: int,
    num_tokens: int,
    is_prefill: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
  """Builds stock global and optional ring local masks for base runs."""
  global_ctx = family.global_context
  local_ring = family.local_ring
  window = family.sliding_window
  mask = np.zeros([1, 1, width, global_ctx], dtype=bool)
  for t in range(num_tokens):
    q = start_pos + t
    mask[0, 0, t, : q + 1] = True

  if local_ring == 0:
    return mask, None

  if is_prefill:
    local_mask = np.zeros([1, 1, width, local_ring + width], dtype=bool)
    for t in range(num_tokens):
      q = start_pos + t
      if start_pos > 0:
        last = start_pos - 1
        for c in range(local_ring):
          y_c = last - ((last - c) % local_ring)
          if 0 <= y_c < start_pos and y_c >= q - window + 1:
            local_mask[0, 0, t, c] = True
      for j in range(num_tokens):
        if j <= t and t - j <= window - 1:
          local_mask[0, 0, t, local_ring + j] = True
    return mask, local_mask

  local_mask = np.zeros([1, 1, width, local_ring], dtype=bool)
  for t in range(num_tokens):
    q = start_pos + t
    for c in range(local_ring):
      dist = (q - c) % local_ring
      if dist <= window - 1 and dist <= q and dist <= local_ring - num_tokens:
        local_mask[0, 0, t, c] = True
  return mask, local_mask


def _empty_base_state(family: _FamilySpec) -> dict[str, np.ndarray]:
  """Returns zero-initialized KV state buffers for `family`."""
  state = {
      "kv_cache_k_0": np.zeros([1, 1, family.global_context, 1], np.float32),
      "kv_cache_v_0": np.zeros([1, 1, family.global_context, 1], np.float32),
  }
  if family.local_ring > 0:
    state["kv_cache_k_1"] = np.zeros([1, 1, family.local_ring, 1], np.float32)
    state["kv_cache_v_1"] = np.zeros([1, 1, family.local_ring, 1], np.float32)
  return state


def _run_base(
    interp: tf.lite.Interpreter,
    family: _FamilySpec,
    sig: str,
    width: int,
    tokens: Sequence[int],
    start_pos: int,
    state: dict[str, np.ndarray],
) -> Mapping[str, np.ndarray]:
  """Runs one base signature and updates `state` in place."""
  is_prefill = sig.startswith("prefill")
  pos = list(range(start_pos, start_pos + len(tokens))) + [0] * (
      width - len(tokens)
  )
  mask, local_mask = _numpy_base_masks(
      family, width, start_pos, len(tokens), is_prefill=is_prefill
  )
  kwargs: dict[str, np.ndarray] = {
      "embeddings": _embed_tokens(tokens, width),
      "input_pos": np.array(pos, dtype=np.int32),
      "mask": mask,
      **state,
  }
  if local_mask is not None:
    kwargs["local_mask"] = local_mask
  out = interp.get_signature_runner(sig)(**kwargs)
  for name in state:
    state[name] = out[name]
  return out


def _top_k_row(row: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
  """Selects top-K indices and values sorted value-desc, index-asc."""
  indices = np.arange(len(row), dtype=np.int32)
  order = sorted(indices.tolist(), key=lambda idx: (-float(row[idx]), idx))
  top_ids = np.array(order[:top_k], dtype=np.int32)
  top_vals = np.array([row[idx] for idx in top_ids], dtype=np.float32)
  return top_ids, top_vals


def _check_golden_masks() -> None:
  """Verifies `_numpy_parallel_mtp_inputs` against default golden vectors."""
  pos, mask, local_mask = _numpy_parallel_mtp_inputs(
      global_context=12,
      local_ring=8,
      sliding_window=3,
      slot_size=4,
      position=10,
      num_drafts=3,
  )
  assert local_mask is not None
  np.testing.assert_array_equal(pos, np.array([10, 11, 12, 0], dtype=np.int32))
  expected_mask = np.array(
      [
          [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
          [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
          [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
          [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      ],
      dtype=bool,
  )
  expected_local = np.array(
      [
          [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
          [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
          [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
          [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      ],
      dtype=bool,
  )
  np.testing.assert_array_equal(mask[0, 0], expected_mask)
  np.testing.assert_array_equal(local_mask[0, 0], expected_local)

  # Garbage-slot isolation check: S_l=8, W=3, p=7 -> row 0 sees slots 5, 6.
  _, _, local_g = _numpy_parallel_mtp_inputs(
      global_context=12,
      local_ring=8,
      sliding_window=3,
      slot_size=4,
      position=7,
      num_drafts=1,
  )
  assert local_g is not None
  np.testing.assert_array_equal(
      local_g[0, 0, 0, :8], np.array([0, 0, 0, 0, 0, 1, 1, 0], dtype=bool)
  )


def _check_embedder(embedder_bytes: bytes) -> None:
  """Verifies the embedder maps token IDs into channel 0."""
  interp = tf.lite.Interpreter(model_content=embedder_bytes)
  keys = list(interp.get_signature_list().keys())
  assert keys == ["embedder"], f"Unexpected embedder signatures: {keys}"
  runner = interp.get_signature_runner("embedder")
  for tok in (0, 5, 19, 31):
    out = runner(token_ids=np.array([[tok]], dtype=np.int32))
    emb = out["embeddings"]
    assert emb.shape == (1, 1, _EMBED_DIM)
    assert float(emb[0, 0, 0]) == float(tok)


def _check_family_l(
    base_bytes: bytes,
    clamped_bytes: bytes,
    drafter_bytes: bytes,
    partial_bytes: bytes,
    headless_bytes: bytes,
    seq_named_bytes: bytes,
) -> None:
  """Self-verifies all Family L fixtures and negative stubs."""
  base = tf.lite.Interpreter(model_content=base_bytes)
  clamped = tf.lite.Interpreter(model_content=clamped_bytes)
  drafter = tf.lite.Interpreter(model_content=drafter_bytes)
  partial = tf.lite.Interpreter(model_content=partial_bytes)
  headless = tf.lite.Interpreter(model_content=headless_bytes)
  seq_named = tf.lite.Interpreter(model_content=seq_named_bytes)

  # Signature order contract: index 0 MUST be markov_ar_head, index 1 drafter.
  for label, interp in (("exact", drafter), ("partial", partial)):
    keys = list(interp.get_signature_list().keys())
    assert keys == [
        "markov_ar_head",
        "mtp_drafter",
    ], f"{label} signature order mismatch: {keys}"

  hl_sigs = headless.get_signature_list()
  assert list(hl_sigs.keys()) == ["mtp_drafter"]
  assert "base_logits" in hl_sigs["mtp_drafter"]["outputs"]

  seq_sigs = seq_named.get_signature_list()
  assert list(seq_sigs.keys()) == ["mtp_drafter"]
  assert "projected_activations" in seq_sigs["mtp_drafter"]["outputs"]
  assert "embeddings" not in seq_sigs["mtp_drafter"]["inputs"]

  prompt = [3, 1, 4, 1, 5]
  seq = _reference_continuation(FAMILY_L, prompt, 34)

  # 1. Decode across >2 ring revolutions matches reference.
  decode_state = _empty_base_state(FAMILY_L)
  decode_acts: list[np.ndarray] = []
  for pos in range(len(seq) - 1):
    out = _run_base(base, FAMILY_L, "decode", 1, [seq[pos]], pos, decode_state)
    expected = _reference_next_token(FAMILY_L, seq[: pos + 1])
    assert int(np.argmax(out["logits"][0, 0])) == expected
    if pos >= len(prompt) - 1:
      assert expected == seq[pos + 1]
    decode_acts.append(out["activations"][0, 0].copy())

  # 2. Prefill + padded/full verify across ring ends match decode.
  spec_state = _empty_base_state(FAMILY_L)
  _run_base(base, FAMILY_L, "prefill_8", 8, seq[:5], 0, spec_state)
  out = _run_base(base, FAMILY_L, "verify", 5, seq[5:8], 5, spec_state)
  for t in range(3):
    assert int(np.argmax(out["logits"][0, t])) == seq[5 + t + 1]
    np.testing.assert_allclose(out["activations"][0, t], decode_acts[5 + t])
  # Verify across ring wrap (start=14, len=5 writes slots 14,15,0,1,2).
  _run_base(base, FAMILY_L, "prefill_8", 8, seq[8:14], 8, spec_state)
  wrap_out = _run_base(base, FAMILY_L, "verify", 5, seq[14:19], 14, spec_state)
  for t in range(5):
    assert int(np.argmax(wrap_out["logits"][0, t])) == seq[14 + t + 1]
    np.testing.assert_allclose(
        wrap_out["activations"][0, t], decode_acts[14 + t]
    )

  # 3. Clamped ring diverges when verify straddles ring end (pos=14).
  clamped_state = _empty_base_state(FAMILY_L)
  _run_base(clamped, FAMILY_L, "prefill_8", 8, seq[:8], 0, clamped_state)
  _run_base(clamped, FAMILY_L, "prefill_8", 8, seq[8:14], 8, clamped_state)
  clamped_out = _run_base(
      clamped, FAMILY_L, "verify", 5, seq[14:19], 14, clamped_state
  )
  clamped_preds = [
      int(np.argmax(clamped_out["logits"][0, t])) for t in range(5)
  ]
  assert clamped_preds != seq[15:20], "Clamped ring verify must diverge"

  # 4. Exact drafter + Markov head reproduces continuation across p < W and
  # post-wrap positions; deviations break exactness.
  short_seq = _reference_continuation(FAMILY_L, [3], 10)
  short_state = _empty_base_state(FAMILY_L)
  for p in range(1, 5):
    dec = _run_base(
        base, FAMILY_L, "decode", 1, [short_seq[p - 1]], p - 1, short_state
    )
    in_pos, mask, local_mask = _numpy_parallel_mtp_inputs(
        FAMILY_L.global_context,
        FAMILY_L.local_ring,
        FAMILY_L.sliding_window,
        FAMILY_L.slot_size,
        p,
        num_drafts=4,
    )
    assert local_mask is not None
    d_out = drafter.get_signature_runner("mtp_drafter")(
        activations=dec["activations"],
        embeddings=_embed_tokens([short_seq[p]], 1),
        input_pos=in_pos,
        mask=mask,
        local_mask=local_mask,
        **short_state,
    )
    prev = int(np.argmax(d_out["logits"][0, 0]))
    assert prev == short_seq[p + 1]
    for s in range(1, 4):
      top_ids, top_vals = _top_k_row(
          d_out["base_logits"][0, s - 1], FAMILY_L.markov_top_k
      )
      h_out = drafter.get_signature_runner("markov_ar_head")(
          logits=top_vals.reshape([1, FAMILY_L.markov_top_k]),
          prev_token=np.array([prev], dtype=np.int32),
          topk_indices=top_ids.reshape([1, FAMILY_L.markov_top_k]),
      )
      prev = int(top_ids[int(np.argmax(h_out["refined_logits"][0]))])
      assert prev == short_seq[p + s + 1]

  state = _empty_base_state(FAMILY_L)
  for pre_pos in range(len(prompt) - 1):
    _run_base(base, FAMILY_L, "decode", 1, [seq[pre_pos]], pre_pos, state)

  raw_mismatch_seen = False
  for p in range(len(prompt), 26):
    dec = _run_base(base, FAMILY_L, "decode", 1, [seq[p - 1]], p - 1, state)
    gamma = 4
    in_pos, mask, local_mask = _numpy_parallel_mtp_inputs(
        FAMILY_L.global_context,
        FAMILY_L.local_ring,
        FAMILY_L.sliding_window,
        FAMILY_L.slot_size,
        p,
        gamma,
    )
    assert local_mask is not None
    d_out = drafter.get_signature_runner("mtp_drafter")(
        activations=dec["activations"],
        embeddings=_embed_tokens([seq[p]], 1),
        input_pos=in_pos,
        mask=mask,
        local_mask=local_mask,
        **state,
    )
    d0 = int(np.argmax(d_out["logits"][0, 0]))
    assert d0 == seq[p + 1]

    # Without head, raw argmax on base_logits hits decoy when decoy != truth.
    prev = d0
    for s in range(1, gamma):
      row = d_out["base_logits"][0, s - 1]
      if int(np.argmax(row)) != seq[p + s + 1]:
        raw_mismatch_seen = True
      top_ids, top_vals = _top_k_row(row, FAMILY_L.markov_top_k)
      h_out = drafter.get_signature_runner("markov_ar_head")(
          logits=top_vals.reshape([1, FAMILY_L.markov_top_k]),
          prev_token=np.array([prev], dtype=np.int32),
          topk_indices=top_ids.reshape([1, FAMILY_L.markov_top_k]),
      )
      pred = int(top_ids[int(np.argmax(h_out["refined_logits"][0]))])
      assert pred == seq[p + s + 1]
      prev = pred

    # Partial drafter misses specifically where input_pos % 5 == 3.
    p_out = partial.get_signature_runner("mtp_drafter")(
        activations=dec["activations"],
        embeddings=_embed_tokens([seq[p]], 1),
        input_pos=in_pos,
        mask=mask,
        local_mask=local_mask,
        **state,
    )
    p0 = int(np.argmax(p_out["logits"][0, 0]))
    exp_p0 = (seq[p + 1] + (1 if p % 5 == 3 else 0)) % FAMILY_L.vocab_size
    assert p0 == exp_p0

    if p == 18:
      # Single deviation checks at p=18 (post-wrap): pos-1, causal mask,
      # query-relative local mask.
      bad_pos = in_pos.copy()
      bad_pos[0] -= 1
      bad_pos_out = drafter.get_signature_runner("mtp_drafter")(
          activations=dec["activations"],
          embeddings=_embed_tokens([seq[p]], 1),
          input_pos=bad_pos,
          mask=mask,
          local_mask=local_mask,
          **state,
      )
      assert int(np.argmax(bad_pos_out["logits"][0, 0])) != seq[p + 1]

      causal_mask = mask.copy()
      causal_mask[0, 0, 0, FAMILY_L.global_context + 1] = False
      causal_out = drafter.get_signature_runner("mtp_drafter")(
          activations=dec["activations"],
          embeddings=_embed_tokens([seq[p]], 1),
          input_pos=in_pos,
          mask=causal_mask,
          local_mask=local_mask,
          **state,
      )
      assert int(np.argmax(causal_out["logits"][0, 0])) != seq[p + 1]

      query_local = local_mask.copy()
      oldest_slot = (p - FAMILY_L.sliding_window + 1) % FAMILY_L.local_ring
      query_local[0, 0, 1, oldest_slot] = False
      query_out = drafter.get_signature_runner("mtp_drafter")(
          activations=dec["activations"],
          embeddings=_embed_tokens([seq[p]], 1),
          input_pos=in_pos,
          mask=mask,
          local_mask=query_local,
          **state,
      )
      q_row = query_out["base_logits"][0, 0]
      q_ids, q_vals = _top_k_row(q_row, FAMILY_L.markov_top_k)
      q_prev = np.array([int(np.argmax(query_out["logits"][0, 0]))], np.int32)
      q_head = drafter.get_signature_runner("markov_ar_head")(
          logits=q_vals.reshape([1, FAMILY_L.markov_top_k]),
          prev_token=q_prev,
          topk_indices=q_ids.reshape([1, FAMILY_L.markov_top_k]),
      )
      assert (
          int(q_ids[int(np.argmax(q_head["refined_logits"][0]))]) != seq[p + 2]
      )
  assert raw_mismatch_seen


def _check_family_g(base_bytes: bytes, drafter_bytes: bytes) -> None:
  """Self-verifies Family G (global-only, no head) fixtures."""
  base = tf.lite.Interpreter(model_content=base_bytes)
  drafter = tf.lite.Interpreter(model_content=drafter_bytes)

  d_sigs = drafter.get_signature_list()
  assert list(d_sigs.keys()) == ["mtp_drafter"]
  assert "local_mask" not in d_sigs["mtp_drafter"]["inputs"]
  assert "base_logits" not in d_sigs["mtp_drafter"]["outputs"]

  seq = _reference_continuation(FAMILY_G, [2, 5, 1, 7, 3], 18)
  dec_state = _empty_base_state(FAMILY_G)
  for p in range(10):
    dec_out = _run_base(base, FAMILY_G, "decode", 1, [seq[p]], p, dec_state)
    assert int(np.argmax(dec_out["logits"][0, 0])) == _reference_next_token(
        FAMILY_G, seq[: p + 1]
    )

  state = _empty_base_state(FAMILY_G)
  _run_base(base, FAMILY_G, "prefill_8", 8, seq[:5], 0, state)
  # Padded verify (4 valid rows out of 5) writes garbage on row 4.
  v_out = _run_base(base, FAMILY_G, "verify", 5, seq[5:9], 5, state)
  for t in range(4):
    assert int(np.argmax(v_out["logits"][0, t])) == seq[5 + t + 1]

  # Drafter at p=9 ignores row-4 garbage in slot 9 and predicts 3 exact tokens.
  in_pos, mask, local_mask = _numpy_parallel_mtp_inputs(
      FAMILY_G.global_context,
      FAMILY_G.local_ring,
      FAMILY_G.sliding_window,
      FAMILY_G.slot_size,
      position=9,
      num_drafts=3,
  )
  assert local_mask is None
  d_out = drafter.get_signature_runner("mtp_drafter")(
      activations=v_out["activations"][:, 3:4, :],
      embeddings=_embed_tokens([seq[9]], 1),
      input_pos=in_pos,
      mask=mask,
      **state,
  )
  assert d_out["logits"].shape == (1, 3, FAMILY_G.vocab_size)
  for s in range(3):
    assert int(np.argmax(d_out["logits"][0, s])) == seq[9 + s + 1]

  # Deviations (pos=-1, causal mask) must break Family G plain drafter too.
  bad_pos = in_pos - 1
  bad_pos_out = drafter.get_signature_runner("mtp_drafter")(
      activations=v_out["activations"][:, 3:4, :],
      embeddings=_embed_tokens([seq[9]], 1),
      input_pos=bad_pos,
      mask=mask,
      **state,
  )
  assert int(np.argmax(bad_pos_out["logits"][0, 0])) != seq[10]

  causal_mask = mask.copy()
  causal_mask[0, 0, 0, FAMILY_G.global_context + 1] = False
  causal_out = drafter.get_signature_runner("mtp_drafter")(
      activations=v_out["activations"][:, 3:4, :],
      embeddings=_embed_tokens([seq[9]], 1),
      input_pos=in_pos,
      mask=causal_mask,
      **state,
  )
  assert int(np.argmax(causal_out["logits"][0, 0])) != seq[10]


def _write(output_dir: str, filename: str, payload: bytes) -> None:
  """Writes serialized model bytes to `output_dir/filename`."""
  path = os.path.join(output_dir, filename)
  with open(path, "wb") as f:
    f.write(payload)
  print(f"Wrote {path} ({len(payload)} bytes)")


def generate_all(output_dir: str) -> None:
  """Builds, self-verifies, and writes all nine parallel MTP fake models."""
  os.makedirs(output_dir, exist_ok=True)
  _check_golden_masks()

  embedder_bytes = _convert({"embedder": _embedder_signature})
  base_l_bytes = _convert({
      "prefill_8": _base_signature(
          FAMILY_L, FAMILY_L.prefill_length, is_prefill=True
      ),
      "decode": _base_signature(FAMILY_L, 1, is_prefill=False),
      "verify": _base_signature(
          FAMILY_L, FAMILY_L.verify_width, is_prefill=False
      ),
  })
  base_clamped_bytes = _convert({
      "prefill_8": _base_signature(
          FAMILY_L, FAMILY_L.prefill_length, is_prefill=True
      ),
      "decode": _base_signature(FAMILY_L, 1, is_prefill=False),
      "verify": _base_signature(
          FAMILY_L, FAMILY_L.verify_width, is_prefill=False, clamped_ring=True
      ),
  })
  base_g_bytes = _convert({
      "prefill_8": _base_signature(
          FAMILY_G, FAMILY_G.prefill_length, is_prefill=True
      ),
      "decode": _base_signature(FAMILY_G, 1, is_prefill=False),
      "verify": _base_signature(
          FAMILY_G, FAMILY_G.verify_width, is_prefill=False
      ),
  })
  drafter_markov_bytes = _convert({
      "markov_ar_head": _markov_ar_head_signature(FAMILY_L),
      "mtp_drafter": _mtp_drafter_signature(
          FAMILY_L, with_head=True, with_partial_miss=False
      ),
  })
  drafter_partial_bytes = _convert({
      "markov_ar_head": _markov_ar_head_signature(FAMILY_L),
      "mtp_drafter": _mtp_drafter_signature(
          FAMILY_L, with_head=True, with_partial_miss=True
      ),
  })
  drafter_plain_bytes = _convert({
      "mtp_drafter": _mtp_drafter_signature(
          FAMILY_G, with_head=False, with_partial_miss=False
      ),
  })
  drafter_headless_bytes = _convert({
      "mtp_drafter": _mtp_drafter_signature(
          FAMILY_L, with_head=True, with_partial_miss=False
      ),
  })
  seq_named_bytes = _convert({
      "mtp_drafter": _sequential_named_mtp_drafter_signature(FAMILY_L),
  })

  _check_embedder(embedder_bytes)
  _check_family_l(
      base_l_bytes,
      base_clamped_bytes,
      drafter_markov_bytes,
      drafter_partial_bytes,
      drafter_headless_bytes,
      seq_named_bytes,
  )
  _check_family_g(base_g_bytes, drafter_plain_bytes)

  for filename, payload in (
      ("fake_parallel_embedder.tflite", embedder_bytes),
      ("fake_parallel_base.tflite", base_l_bytes),
      ("fake_parallel_base_clamped_ring.tflite", base_clamped_bytes),
      ("fake_parallel_base_global.tflite", base_g_bytes),
      ("fake_parallel_drafter_markov.tflite", drafter_markov_bytes),
      ("fake_parallel_drafter_markov_partial.tflite", drafter_partial_bytes),
      ("fake_parallel_drafter_plain.tflite", drafter_plain_bytes),
      ("fake_parallel_drafter_headless.tflite", drafter_headless_bytes),
      ("fake_sequential_named_mtp_drafter.tflite", seq_named_bytes),
  ):
    _write(output_dir, filename, payload)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  generate_all(_OUTPUT_DIR.value)


if __name__ == "__main__":
  app.run(main)
