# Copyright 2026 Google LLC.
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

import pathlib
from unittest import mock

from absl.testing import absltest
import flatbuffers
import numpy as np

from litert_lm_builder import externalize_tflite_flatbuffer
from litert_lm_builder import tflite_schema_py_generated as schema


def _make_float32_tensor(shape: list[int], buffer_index: int) -> schema.TensorT:
  """Returns a FLOAT32 tensor with `shape` backed by `buffer_index`."""
  tensor = schema.TensorT()
  tensor.shape = shape
  tensor.type = externalize_tflite_flatbuffer._enum_value(
      schema.TensorType, "FLOAT32"
  )
  tensor.buffer = buffer_index
  return tensor


class ExternalizeTfliteFlatbufferTest(absltest.TestCase):

  def test_depthwise_weights_require_unit_depth_multiplier(self):
    weight_data = b"\x00\x00\x80\x3f" * (3 * 3 * 128)
    bias_data = b"\x00" * (128 * 4)

    def make_tensor(shape, buffer_index):
      tensor = schema.TensorT()
      tensor.shape = shape
      tensor.type = schema.TensorType.FLOAT32
      tensor.buffer = buffer_index
      return tensor

    for multipliers in ((1,), (2,), (128,), (1, 128), (128, 1)):
      with self.subTest(multipliers=multipliers):
        root = pathlib.Path(self.create_tempdir().full_path)
        model = schema.ModelT()
        model.version = 3
        code = schema.OperatorCodeT()
        code.builtinCode = schema.BuiltinOperator.DEPTHWISE_CONV_2D
        code.deprecatedBuiltinCode = code.builtinCode
        model.operatorCodes = [code]
        model.buffers = [schema.BufferT() for _ in range(3)]
        model.buffers[1].data = weight_data
        model.buffers[2].data = bias_data

        subgraph = schema.SubGraphT()
        subgraph.tensors = [
            make_tensor([1, 3, 3, 128], 1),
            make_tensor([128], 2),
        ]
        subgraph.inputs = []
        subgraph.outputs = []
        subgraph.operators = []
        for multiplier in multipliers:
          input_index = len(subgraph.tensors)
          subgraph.tensors.extend([
              make_tensor([1, 3, 3, 128 // multiplier], 0),
              make_tensor([1, 1, 1, 128], 0),
          ])
          subgraph.inputs.append(input_index)
          subgraph.outputs.append(input_index + 1)
          op = schema.OperatorT()
          op.opcodeIndex = 0
          op.inputs = [input_index, 0, 1]
          op.outputs = [input_index + 1]
          op.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
          options = schema.DepthwiseConv2DOptionsT()
          options.depthMultiplier = multiplier
          options.padding = schema.Padding.VALID
          options.strideH = options.strideW = 1
          options.dilationHFactor = options.dilationWFactor = 1
          op.builtinOptions = options
          subgraph.operators.append(op)
        model.subgraphs = [subgraph]
        builder = flatbuffers.Builder(1024)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        input_model = root / "input.tflite"
        input_model.write_bytes(bytes(builder.Output()))

        output_dir = root / "output"
        externalize_tflite_flatbuffer.externalize(
            input_model=input_model,
            output_dir=output_dir,
            group_name="tflite_weights",
            num_elements_threshold=256,
        )
        processed = schema.ModelT.InitFromPackedBuf(
            (output_dir / "model.tflite").read_bytes(), 0
        )
        weight = processed.subgraphs[0].tensors[0]
        if all(multiplier == 1 for multiplier in multipliers):
          self.assertNotEqual(weight.externalBuffer, 0)
          self.assertEqual(weight.buffer, 0)
          self.assertEqual(
              (output_dir / "tflite_weights").read_bytes(), weight_data
          )
        else:
          self.assertEqual(weight.externalBuffer, 0)
          self.assertEqual(
              bytes(processed.buffers[weight.buffer].data), weight_data
          )
          self.assertFalse(processed.externalBuffers)
          self.assertEqual((output_dir / "tflite_weights").read_bytes(), b"")
        self.assertEqual(bytes(processed.buffers[2].data), bias_data)

  def test_preserves_existing_weight_blob(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model = root / "input.tflite"
    existing_weights = root / "existing_weights"
    existing_weights.write_bytes(b"existing external weights")

    model = schema.ModelT()
    model.version = 3
    model.operatorCodes = []
    model.subgraphs = []
    model.buffers = []
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    input_model.write_bytes(bytes(builder.Output()))

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=256,
        existing_weights=existing_weights,
    )

    self.assertEqual(
        (output_dir / "model.tflite").read_bytes(), input_model.read_bytes()
    )
    self.assertEqual(
        (output_dir / "tflite_weights").read_bytes(),
        existing_weights.read_bytes(),
    )

  def _write_appended_buffer_model(
      self, root: pathlib.Path, empty_buffer: bool = False
  ) -> tuple[pathlib.Path, bytes, bytes]:
    """Writes a FullyConnected model whose buffers use appended data.

    Args:
      root: Directory to write `input.tflite` into.
      empty_buffer: If true, also adds a constant tensor whose buffer is a
        zero-length appended payload (`offset > 1`, `size == 0`).

    Returns:
      The model path, the weight bytes, and the bias bytes.
    """
    input_model = root / "input.tflite"
    weight_data = bytes(range(64))
    bias_data = b"bias data bytes!"

    def make_tensor(shape, buffer_index):
      tensor = schema.TensorT()
      tensor.shape = shape
      tensor.type = externalize_tflite_flatbuffer._enum_value(
          schema.TensorType, "FLOAT32"
      )
      tensor.buffer = buffer_index
      return tensor

    model = schema.ModelT()
    model.version = 3
    operator_code = schema.OperatorCodeT()
    operator_code.builtinCode = externalize_tflite_flatbuffer._enum_value(
        schema.BuiltinOperator, "FULLY_CONNECTED"
    )
    operator_code.deprecatedBuiltinCode = operator_code.builtinCode
    model.operatorCodes = [operator_code]

    operator = schema.OperatorT()
    operator.opcodeIndex = 0
    operator.inputs = [0, 1, 2]
    operator.outputs = [3]
    subgraph = schema.SubGraphT()
    subgraph.tensors = [
        make_tensor([1, 4], 0),
        make_tensor([4, 4], 1),
        make_tensor([4], 2),
        make_tensor([1, 4], 0),
    ]
    subgraph.inputs = [0]
    subgraph.outputs = [3]
    subgraph.operators = [operator]
    model.subgraphs = [subgraph]
    model.buffers = [schema.BufferT(), schema.BufferT(), schema.BufferT()]
    model.buffers[1].offset = 1
    model.buffers[1].size = len(weight_data)
    model.buffers[2].offset = 1
    model.buffers[2].size = len(bias_data)
    if empty_buffer:
      subgraph.tensors.append(make_tensor([0], 3))
      model.buffers.append(schema.BufferT())
      model.buffers[3].offset = 1
      model.buffers[3].size = 0

    def pack_model():
      builder = flatbuffers.Builder(1024)
      builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
      return bytes(builder.Output())

    placeholder = pack_model()
    weight_offset = (len(placeholder) + 15) // 16 * 16
    bias_offset = (weight_offset + len(weight_data) + 15) // 16 * 16
    model.buffers[1].offset = weight_offset
    model.buffers[2].offset = bias_offset
    if empty_buffer:
      model.buffers[3].offset = bias_offset + len(bias_data)
    packed_model = pack_model()
    self.assertEqual(len(packed_model), len(placeholder))
    input_bytes = bytearray(packed_model)
    input_bytes.extend(b"\0" * (weight_offset - len(input_bytes)))
    input_bytes.extend(weight_data)
    input_bytes.extend(b"\0" * (bias_offset - len(input_bytes)))
    input_bytes.extend(bias_data)
    input_model.write_bytes(input_bytes)
    return input_model, weight_data, bias_data

  def test_externalizes_appended_tflite_buffers_without_losing_bias(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model, weight_data, bias_data = self._write_appended_buffer_model(
        root
    )

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=4,
    )

    self.assertEqual((output_dir / "tflite_weights").read_bytes(), weight_data)
    processed_model = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    weight_tensor = processed_model.subgraphs[0].tensors[1]
    self.assertNotEqual(weight_tensor.externalBuffer, 0)
    self.assertEqual(weight_tensor.buffer, 0)
    processed_bias = processed_model.buffers[2]
    self.assertEqual(bytes(processed_bias.data), bias_data)
    self.assertEqual(processed_bias.offset, 0)
    self.assertEqual(processed_bias.size, 0)

  def test_reappends_large_unexternalized_buffers_when_exceeding_inline_limit(
      self,
  ):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model = root / "input.tflite"
    fc_weight_data = bytes(range(64))
    unexternalized_data = b"moe_expert_weights!" * 8

    model = schema.ModelT()
    model.version = 3
    fc_code = schema.OperatorCodeT()
    fc_code.builtinCode = externalize_tflite_flatbuffer._enum_value(
        schema.BuiltinOperator, "FULLY_CONNECTED"
    )
    fc_code.deprecatedBuiltinCode = fc_code.builtinCode
    custom_code = schema.OperatorCodeT()
    custom_code.builtinCode = externalize_tflite_flatbuffer._enum_value(
        schema.BuiltinOperator, "CUSTOM"
    )
    custom_code.deprecatedBuiltinCode = custom_code.builtinCode
    custom_code.customCode = "custom:moe"
    model.operatorCodes = [fc_code, custom_code]

    fc_op = schema.OperatorT()
    fc_op.opcodeIndex = 0
    fc_op.inputs = [0, 1]
    fc_op.outputs = [3]
    custom_op = schema.OperatorT()
    custom_op.opcodeIndex = 1
    custom_op.inputs = [3, 2]
    custom_op.outputs = [4]

    subgraph = schema.SubGraphT()
    subgraph.tensors = [
        _make_float32_tensor([1, 4], 0),
        _make_float32_tensor([4, 4], 1),
        _make_float32_tensor([4, 4], 2),
        _make_float32_tensor([1, 4], 0),
        _make_float32_tensor([1, 4], 0),
    ]
    subgraph.inputs = [0]
    subgraph.outputs = [4]
    subgraph.operators = [fc_op, custom_op]
    model.subgraphs = [subgraph]
    model.buffers = [schema.BufferT(), schema.BufferT(), schema.BufferT()]
    model.buffers[1].offset = 1
    model.buffers[1].size = len(fc_weight_data)
    model.buffers[2].offset = 1
    model.buffers[2].size = len(unexternalized_data)

    def pack_model():
      builder = flatbuffers.Builder(1024)
      builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
      return bytes(builder.Output())

    placeholder = pack_model()
    fc_offset = (len(placeholder) + 15) // 16 * 16
    moe_offset = (fc_offset + len(fc_weight_data) + 15) // 16 * 16
    model.buffers[1].offset = fc_offset
    model.buffers[2].offset = moe_offset
    packed_model = pack_model()
    input_bytes = bytearray(packed_model)
    input_bytes.extend(b"\0" * (fc_offset - len(input_bytes)))
    input_bytes.extend(fc_weight_data)
    input_bytes.extend(b"\0" * (moe_offset - len(input_bytes)))
    input_bytes.extend(unexternalized_data)
    input_model.write_bytes(input_bytes)

    output_dir = root / "output"
    with mock.patch.object(
        externalize_tflite_flatbuffer, "_MAX_INLINE_BUFFER_BYTES", 32
    ):
      externalize_tflite_flatbuffer.externalize(
          input_model=input_model,
          output_dir=output_dir,
          group_name="tflite_weights",
          num_elements_threshold=4,
      )

    self.assertEqual(
        (output_dir / "tflite_weights").read_bytes(), fc_weight_data
    )
    output_bytes = (output_dir / "model.tflite").read_bytes()
    processed_model = schema.ModelT.InitFromPackedBuf(output_bytes, 0)
    moe_buf = processed_model.buffers[2]
    self.assertIsNone(moe_buf.data)
    self.assertGreater(moe_buf.offset, 0)
    self.assertLen(unexternalized_data, moe_buf.size)
    self.assertEqual(moe_buf.offset % 16, 0)
    self.assertEqual(
        output_bytes[moe_buf.offset : moe_buf.offset + moe_buf.size],
        unexternalized_data,
    )

  def test_accepts_zero_length_appended_buffer(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model, weight_data, bias_data = self._write_appended_buffer_model(
        root, empty_buffer=True
    )

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=4,
    )

    self.assertEqual((output_dir / "tflite_weights").read_bytes(), weight_data)
    processed_model = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    self.assertEqual(bytes(processed_model.buffers[2].data), bias_data)
    self.assertEqual(processed_model.subgraphs[0].tensors[4].buffer, 3)
    empty = processed_model.buffers[3]
    # Still a present-but-empty vector, like TFLite's view of the input.
    self.assertIsNotNone(empty.data)
    self.assertEmpty(empty.data)
    self.assertEqual(empty.offset, 0)
    self.assertEqual(empty.size, 0)

  def test_rejects_sentinel_offset_with_appended_size(self):
    for offset in (0, 1):
      with self.subTest(offset=offset):
        model = schema.ModelT()
        model.buffers = [schema.BufferT(), schema.BufferT()]
        model.buffers[1].offset = offset
        model.buffers[1].size = 4
        with self.assertRaisesRegex(ValueError, "invalid external range"):
          externalize_tflite_flatbuffer._materialize_appended_buffer_data(
              model, bytes(16)
          )

  def test_copies_model_unchanged_when_nothing_is_externalized(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model, _, _ = self._write_appended_buffer_model(root)

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=1024,
    )

    self.assertEqual(
        (output_dir / "model.tflite").read_bytes(), input_model.read_bytes()
    )
    self.assertEqual((output_dir / "tflite_weights").read_bytes(), b"")

  def test_materialized_buffers_pack_like_generated_code(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model, weight_data, bias_data = self._write_appended_buffer_model(
        root
    )
    input_bytes = input_model.read_bytes()
    model = schema.ModelT.InitFromPackedBuf(input_bytes, 0)

    externalize_tflite_flatbuffer._materialize_appended_buffer_data(
        model, input_bytes
    )

    for buffer, expected in (
        (model.buffers[1], weight_data),
        (model.buffers[2], bias_data),
    ):
      # BufferT.Pack only takes its vectorized path for exact ndarrays.
      self.assertIs(type(buffer.data), np.ndarray)
      self.assertEqual(buffer.data.dtype, np.uint8)
      self.assertEqual(buffer.data.tobytes(), expected)
      self.assertEqual(buffer.offset, 0)
      self.assertEqual(buffer.size, 0)

    def pack(model_t):
      builder = flatbuffers.Builder(1024)
      builder.Finish(model_t.Pack(builder), file_identifier=b"TFL3")
      return bytes(builder.Output())

    fast_bytes = pack(model)
    # The generated BufferT.Pack serializes `bytes` data one byte at a time;
    # the numpy fast path must produce the same output.
    reference = schema.ModelT.InitFromPackedBuf(input_bytes, 0)
    for index, data in ((1, weight_data), (2, bias_data)):
      reference.buffers[index].data = data
      reference.buffers[index].offset = 0
      reference.buffers[index].size = 0
    self.assertEqual(fast_bytes, pack(reference))

  def test_materializes_appended_buffers_without_numpy(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model, weight_data, bias_data = self._write_appended_buffer_model(
        root, empty_buffer=True
    )

    output_dir = root / "output"
    with mock.patch.object(externalize_tflite_flatbuffer, "np", None):
      externalize_tflite_flatbuffer.externalize(
          input_model=input_model,
          output_dir=output_dir,
          group_name="tflite_weights",
          num_elements_threshold=4,
      )

    self.assertEqual((output_dir / "tflite_weights").read_bytes(), weight_data)
    processed_model = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    self.assertEqual(bytes(processed_model.buffers[2].data), bias_data)
    self.assertEmpty(processed_model.buffers[3].data)

  def _write_fc_model(self, path: pathlib.Path, weights: tuple[bytes, ...]):
    """Writes a FLOAT32 model chaining one FullyConnected op per [4,4] weight."""
    model = schema.ModelT()
    model.version = 3
    code = schema.OperatorCodeT()
    code.builtinCode = externalize_tflite_flatbuffer._enum_value(
        schema.BuiltinOperator, "FULLY_CONNECTED"
    )
    code.deprecatedBuiltinCode = code.builtinCode
    model.operatorCodes = [code]
    model.buffers = [schema.BufferT()]
    subgraph = schema.SubGraphT()
    subgraph.tensors = [_make_float32_tensor([1, 4], 0)]
    subgraph.inputs = [0]
    subgraph.operators = []
    activation = 0
    for weight in weights:
      buffer = schema.BufferT()
      buffer.data = weight
      model.buffers.append(buffer)
      subgraph.tensors.append(
          _make_float32_tensor([4, 4], len(model.buffers) - 1)
      )
      subgraph.tensors.append(_make_float32_tensor([1, 4], 0))
      op = schema.OperatorT()
      op.opcodeIndex = 0
      op.inputs = [activation, len(subgraph.tensors) - 2]
      op.outputs = [len(subgraph.tensors) - 1]
      subgraph.operators.append(op)
      activation = len(subgraph.tensors) - 1
    subgraph.outputs = [activation]
    model.subgraphs = [subgraph]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    path.write_bytes(bytes(builder.Output()))

  def _externalize(self, root: pathlib.Path, name: str, weights):
    source = root / f"{name}.tflite"
    self._write_fc_model(source, weights)
    output_dir = root / name
    externalize_tflite_flatbuffer.externalize(
        input_model=source,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=4,
    )
    return output_dir / "model.tflite", output_dir / "tflite_weights"

  def test_collect_external_weight_digests(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    first, second = bytes(range(64)), b"B" * 64
    model, weights = self._externalize(root, "m", (first, second, first))

    placements = externalize_tflite_flatbuffer.collect_external_weight_digests(
        model, weights, "tflite_weights"
    )

    digest = externalize_tflite_flatbuffer._weight_digest
    self.assertEqual(
        placements, {digest(first): (0, 64), digest(second): (64, 64)}
    )
    self.assertEmpty(
        externalize_tflite_flatbuffer.collect_external_weight_digests(
            model, weights, "other_group"
        )
    )

  def test_redirect_points_shared_payload_at_other_group_and_compacts(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    table, own = bytes(range(64)), b"E" * 64
    model, weights = self._externalize(root, "embedder", (table, own))
    owner_offset = 128  # Where the owner model stores the same payload.

    result = externalize_tflite_flatbuffer.redirect_external_weights(
        input_model=model,
        input_weights=weights,
        output_dir=root / "redirected",
        group_name="tflite_weights",
        redirects={
            externalize_tflite_flatbuffer._weight_digest(table): (
                "tflite_weights:tf_lite_prefill_decode",
                owner_offset,
                len(table),
            )
        },
    )

    self.assertEqual(result.redirected_buffers, 1)
    self.assertEqual(result.removed_bytes, 64)
    # Only the unshared payload stays in the model's own blob, at offset 0.
    self.assertEqual((root / "redirected" / "tflite_weights").read_bytes(), own)
    processed = schema.ModelT.InitFromPackedBuf(
        (root / "redirected" / "model.tflite").read_bytes(), 0
    )
    groups = [
        g.name.decode() if isinstance(g.name, bytes) else g.name
        for g in processed.externalBufferGroups
    ]
    by_id = {b.id: b for b in processed.externalBuffers}
    table_ref = by_id[processed.subgraphs[0].tensors[1].externalBuffer]
    own_ref = by_id[processed.subgraphs[0].tensors[3].externalBuffer]
    self.assertEqual(
        groups[table_ref.group], "tflite_weights:tf_lite_prefill_decode"
    )
    self.assertEqual((table_ref.offset, table_ref.length), (owner_offset, 64))
    self.assertEqual(groups[own_ref.group], "tflite_weights")
    self.assertEqual((own_ref.offset, own_ref.length), (0, 64))

  def test_redirect_without_match_copies_inputs(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    model, weights = self._externalize(root, "m", (b"A" * 64,))

    result = externalize_tflite_flatbuffer.redirect_external_weights(
        input_model=model,
        input_weights=weights,
        output_dir=root / "out",
        group_name="tflite_weights",
        redirects={
            externalize_tflite_flatbuffer._weight_digest(b"Z" * 64): (
                "tflite_weights:x",
                0,
                64,
            )
        },
    )

    self.assertEqual(result.redirected_buffers, 0)
    self.assertEqual(
        (root / "out" / "model.tflite").read_bytes(), model.read_bytes()
    )
    self.assertEqual(
        (root / "out" / "tflite_weights").read_bytes(), weights.read_bytes()
    )

  def test_redirect_rejects_own_group_target(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    payload = b"A" * 64
    model, weights = self._externalize(root, "m", (payload,))
    with self.assertRaisesRegex(ValueError, "must differ"):
      externalize_tflite_flatbuffer.redirect_external_weights(
          input_model=model,
          input_weights=weights,
          output_dir=root / "out",
          group_name="tflite_weights",
          redirects={
              externalize_tflite_flatbuffer._weight_digest(payload): (
                  "tflite_weights",
                  0,
                  64,
              )
          },
      )

  def _write_appended_custom_options_model(
      self, root: pathlib.Path, custom_options: bytes
  ) -> pathlib.Path:
    input_model, _, _ = self._write_appended_buffer_model(root)
    raw = input_model.read_bytes()
    model = schema.ModelT.InitFromPackedBuf(raw, 0)
    externalize_tflite_flatbuffer._materialize_appended_buffer_data(model, raw)

    custom_opcode = schema.OperatorCodeT()
    custom_opcode.builtinCode = externalize_tflite_flatbuffer._enum_value(
        schema.BuiltinOperator, "CUSTOM"
    )
    custom_opcode.deprecatedBuiltinCode = custom_opcode.builtinCode
    custom_opcode.customCode = b"moe"
    model.operatorCodes.append(custom_opcode)

    custom_op = schema.OperatorT()
    custom_op.opcodeIndex = 1
    custom_op.inputs = [3]
    custom_op.outputs = [3]
    custom_op.largeCustomOptionsOffset = 1
    custom_op.largeCustomOptionsSize = len(custom_options)
    model.subgraphs[0].operators.append(custom_op)

    def pack():
      builder = flatbuffers.Builder(1024)
      builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
      return bytes(builder.Output())

    packed = pack()
    offset = (len(packed) + 15) // 16 * 16
    custom_op.largeCustomOptionsOffset = offset
    packed = pack()
    out_path = root / "input_custom_opts.tflite"
    out_path.write_bytes(
        packed + b"\0" * (offset - len(packed)) + custom_options
    )
    return out_path

  def test_externalizes_model_preserving_appended_custom_options_inline(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    custom_payload = b"flexbuffer_moe_silu_opts"
    input_model = self._write_appended_custom_options_model(
        root, custom_payload
    )

    output_dir = root / "out"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=4,
    )

    out_bytes = (output_dir / "model.tflite").read_bytes()
    out_model = schema.ModelT.InitFromPackedBuf(out_bytes, 0)
    custom_op = out_model.subgraphs[0].operators[1]
    self.assertEqual(bytes(custom_op.customOptions), custom_payload)
    self.assertEqual(custom_op.largeCustomOptionsOffset, 0)
    self.assertEqual(custom_op.largeCustomOptionsSize, 0)

  def test_reappends_custom_options_when_inline_limit_exceeded(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    custom_payload = b"large_custom_option_payload_bytes"
    input_model = self._write_appended_custom_options_model(
        root, custom_payload
    )

    output_dir = root / "out"
    with mock.patch.object(
        externalize_tflite_flatbuffer, "_MAX_INLINE_BUFFER_BYTES", 1
    ):
      externalize_tflite_flatbuffer.externalize(
          input_model=input_model,
          output_dir=output_dir,
          group_name="tflite_weights",
          num_elements_threshold=4,
      )

    out_bytes = (output_dir / "model.tflite").read_bytes()
    out_model = schema.ModelT.InitFromPackedBuf(out_bytes, 0)
    custom_op = out_model.subgraphs[0].operators[1]
    self.assertIsNone(custom_op.customOptions)
    self.assertGreater(custom_op.largeCustomOptionsOffset, 1)
    expected_size = len(custom_payload)
    self.assertEqual(custom_op.largeCustomOptionsSize, expected_size)
    start = custom_op.largeCustomOptionsOffset
    end = start + custom_op.largeCustomOptionsSize
    self.assertEqual(out_bytes[start:end], custom_payload)

  def test_rejects_out_of_bounds_appended_custom_options(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    input_model = self._write_appended_custom_options_model(root, b"abcd")
    raw = input_model.read_bytes()
    model = schema.ModelT.InitFromPackedBuf(raw, 0)
    model.subgraphs[0].operators[1].largeCustomOptionsOffset = len(raw) + 64
    with self.assertRaisesRegex(ValueError, "custom options range exceeds"):
      externalize_tflite_flatbuffer._materialize_appended_custom_options(
          model, raw
      )

  def _externalize_moe_model(
      self,
      num_inputs: int,
      add_fully_connected: bool = False,
      externalize_moe_weights: bool = True,
  ) -> list[schema.TensorT]:
    """Externalizes a model with one CUSTOM "moe" op of `num_inputs` inputs.

    Every moe input, including the activations at inputs 0..2, is a constant
    with 16 elements (above the threshold of 8), so only the op-specific rules
    decide which tensors are externalized. Tensor `i` is moe input `i`.

    Args:
      num_inputs: The number of moe op inputs.
      add_fully_connected: Whether a FULLY_CONNECTED op also consumes every moe
        constant input as its weights.
      externalize_moe_weights: Passed to `externalize`.

    Returns:
      The tensors of the processed subgraph.
    """
    root = pathlib.Path(self.create_tempdir().full_path)
    model = schema.ModelT()
    model.version = 3
    moe_code = schema.OperatorCodeT()
    moe_code.builtinCode = schema.BuiltinOperator.CUSTOM
    moe_code.deprecatedBuiltinCode = moe_code.builtinCode
    moe_code.customCode = b"moe"
    fc_code = schema.OperatorCodeT()
    fc_code.builtinCode = schema.BuiltinOperator.FULLY_CONNECTED
    fc_code.deprecatedBuiltinCode = fc_code.builtinCode
    model.operatorCodes = [moe_code, fc_code]

    model.buffers = [schema.BufferT()]
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    for idx in range(num_inputs):
      buffer = schema.BufferT()
      buffer.data = bytes([idx]) * (16 * 4)
      model.buffers.append(buffer)
      subgraph.tensors.append(
          _make_float32_tensor([16], len(model.buffers) - 1)
      )
    output_idx = len(subgraph.tensors)
    subgraph.tensors.append(_make_float32_tensor([1, 4], 0))
    subgraph.inputs = []
    subgraph.outputs = [output_idx]

    moe_op = schema.OperatorT()
    moe_op.opcodeIndex = 0
    moe_op.inputs = list(range(num_inputs))
    moe_op.outputs = [output_idx]
    subgraph.operators = [moe_op]
    if add_fully_connected:
      for weight_idx in range(3, num_inputs):
        fc_op = schema.OperatorT()
        fc_op.opcodeIndex = 1
        fc_op.inputs = [output_idx, weight_idx, -1]
        fc_op.outputs = [output_idx]
        subgraph.operators.append(fc_op)
    model.subgraphs = [subgraph]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    input_model = root / "moe.tflite"
    input_model.write_bytes(bytes(builder.Output()))

    output_dir = root / "out"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=8,
        externalize_moe_weights=externalize_moe_weights,
    )
    processed = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    return processed.subgraphs[0].tensors

  def _assert_inline(self, tensors: list[schema.TensorT], idx: int):
    self.assertEqual(tensors[idx].externalBuffer, 0, f"tensor {idx}")
    self.assertNotEqual(tensors[idx].buffer, 0, f"tensor {idx}")

  def _assert_externalized(self, tensors: list[schema.TensorT], idx: int):
    self.assertNotEqual(tensors[idx].externalBuffer, 0, f"tensor {idx}")
    self.assertEqual(tensors[idx].buffer, 0, f"tensor {idx}")

  def test_keeps_moe_inputs_inline_by_default(self):
    for num_inputs in (7, 10):
      with self.subTest(num_inputs=num_inputs):
        tensors = self._externalize_moe_model(
            num_inputs=num_inputs, externalize_moe_weights=False
        )

        for idx in range(num_inputs):
          self._assert_inline(tensors, idx)

  def test_externalizes_quantized_moe_weights_and_block_scales(self):
    tensors = self._externalize_moe_model(num_inputs=10)

    # Activations (src, top_weights, top_indices).
    for idx in range(3):
      self._assert_inline(tensors, idx)
    # Expert weights and block scales.
    for idx in range(3, 9):
      self._assert_externalized(tensors, idx)
    # per_expert_scale, which the GPU parser copies on the CPU.
    self._assert_inline(tensors, 9)

  def test_keeps_fp32_moe_weights_and_scales_inline(self):
    tensors = self._externalize_moe_model(num_inputs=7)

    for idx in range(7):
      self._assert_inline(tensors, idx)

  def test_keeps_moe_inputs_copied_on_cpu_inline_when_shared(self):
    for num_inputs, externalized in ((7, ()), (10, range(3, 9))):
      with self.subTest(num_inputs=num_inputs):
        tensors = self._externalize_moe_model(
            num_inputs=num_inputs, add_fully_connected=True
        )

        for idx in range(3, num_inputs):
          if idx in externalized:
            self._assert_externalized(tensors, idx)
          else:
            self._assert_inline(tensors, idx)

  def test_ignores_moe_with_unsupported_input_count(self):
    tensors = self._externalize_moe_model(num_inputs=8)

    for idx in range(8):
      self._assert_inline(tensors, idx)

  def test_externalizes_rotated_moe_weights_keeps_rotations_inline(self):
    tensors = self._externalize_moe_model(num_inputs=12)

    for idx in range(3):
      self._assert_inline(tensors, idx)
    for idx in range(3, 9):
      self._assert_externalized(tensors, idx)
    for idx in range(9, 12):
      self._assert_inline(tensors, idx)

  def test_rotated_linear_composite_externalizes_weight_only(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    weight_data = b"\x01" * (16 * 16)
    bias_data = b"\x00\x00\x80\x3f" * 16
    rot_d_data = b"\x02" * (8 * 8)
    rot_m_data = b"\x03" * (2 * 2)

    model = schema.ModelT()
    model.version = 3
    code = schema.OperatorCodeT()
    code.builtinCode = schema.BuiltinOperator.STABLEHLO_COMPOSITE
    code.deprecatedBuiltinCode = (
        schema.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    )
    model.operatorCodes = [code]
    model.buffers = [schema.BufferT() for _ in range(5)]
    model.buffers[1].data = weight_data
    model.buffers[2].data = bias_data
    model.buffers[3].data = rot_d_data
    model.buffers[4].data = rot_m_data

    subgraph = schema.SubGraphT()
    subgraph.tensors = [
        _make_float32_tensor([1, 16], 0),  # x
        _make_float32_tensor([16, 16], 1),  # weight
        _make_float32_tensor([16], 2),  # bias
        _make_float32_tensor([8, 8], 3),  # rot_d
        _make_float32_tensor([2, 2], 4),  # rot_m
        _make_float32_tensor([1, 16], 0),  # out
    ]
    subgraph.inputs = [0]
    subgraph.outputs = [5]
    op = schema.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1, 2, 3, 4]
    op.outputs = [5]
    op.builtinOptions2Type = schema.BuiltinOptions2.StableHLOCompositeOptions
    options = schema.StableHLOCompositeOptionsT()
    options.name = "odml.rotated_linear"
    options.decompositionSubgraphIndex = 1
    op.builtinOptions2 = options
    subgraph.operators = [op]

    decomp = schema.SubGraphT()
    decomp.tensors = [
        _make_float32_tensor([1, 16], 0),
        _make_float32_tensor([16, 16], 0),
        _make_float32_tensor([16], 0),
        _make_float32_tensor([8, 8], 0),
        _make_float32_tensor([2, 2], 0),
    ]
    decomp.inputs = [0, 1, 2, 3, 4]
    decomp.outputs = [0]
    decomp.operators = []
    model.subgraphs = [subgraph, decomp]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    input_model = root / "input.tflite"
    input_model.write_bytes(bytes(builder.Output()))

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=1,
    )
    processed = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    tensors = processed.subgraphs[0].tensors
    self._assert_externalized(tensors, 1)
    for idx in (2, 3, 4):
      self._assert_inline(tensors, idx)
    self.assertEqual((output_dir / "tflite_weights").read_bytes(), weight_data)

  def test_per_channel_int8_and_uint8_conv_weights_stay_inline(self):
    weight_data = bytes([i % 251 for i in range(64)])
    bias_data = b"\x00" * 16
    per_channel = [0.1, 0.2, 0.3, 0.4]
    cases = (
        ("conv2d_int8_per_channel", "CONV_2D", "INT8", per_channel, False),
        ("conv2d_uint8_per_channel", "CONV_2D", "UINT8", per_channel, False),
        (
            "depthwise_int8_per_channel",
            "DEPTHWISE_CONV_2D",
            "INT8",
            per_channel,
            False,
        ),
        ("conv2d_int8_per_tensor", "CONV_2D", "INT8", [0.1], True),
    )
    for name, op_name, dtype_name, scales, expect_externalized in cases:
      with self.subTest(case=name):
        root = pathlib.Path(self.create_tempdir().full_path)
        model = schema.ModelT()
        model.version = 3
        code = schema.OperatorCodeT()
        builtin = externalize_tflite_flatbuffer._enum_value(
            schema.BuiltinOperator, op_name
        )
        code.deprecatedBuiltinCode = builtin
        code.builtinCode = builtin
        model.operatorCodes = [code]
        model.buffers = [schema.BufferT(), schema.BufferT(), schema.BufferT()]
        model.buffers[1].data = weight_data
        model.buffers[2].data = bias_data

        w_tensor = schema.TensorT()
        if op_name == "DEPTHWISE_CONV_2D":
          w_tensor.shape = [1, 4, 4, 4]
        else:
          w_tensor.shape = [4, 2, 2, 4]
        w_tensor.type = externalize_tflite_flatbuffer._enum_value(
            schema.TensorType, dtype_name
        )
        w_tensor.buffer = 1
        w_tensor.name = b"conv_w"
        q = schema.QuantizationParametersT()
        q.scale = scales
        q.zeroPoint = [0] * len(scales)
        q.quantizedDimension = 3 if op_name == "DEPTHWISE_CONV_2D" else 0
        w_tensor.quantization = q

        subgraph = schema.SubGraphT()
        subgraph.tensors = [
            _make_float32_tensor([1, 4, 4, 4], 0),  # input
            w_tensor,
            _make_float32_tensor([4], 2),  # bias
            _make_float32_tensor([1, 2, 2, 4], 0),  # output
        ]
        subgraph.inputs = [0]
        subgraph.outputs = [3]
        op = schema.OperatorT()
        op.opcodeIndex = 0
        op.inputs = [0, 1, 2]
        op.outputs = [3]
        if op_name == "DEPTHWISE_CONV_2D":
          op.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
          options = schema.DepthwiseConv2DOptionsT()
          options.depthMultiplier = 1
          options.padding = schema.Padding.VALID
          options.strideH = options.strideW = 1
          options.dilationHFactor = options.dilationWFactor = 1
          op.builtinOptions = options
        subgraph.operators = [op]
        model.subgraphs = [subgraph]

        builder = flatbuffers.Builder(1024)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        input_model = root / "input.tflite"
        input_model.write_bytes(bytes(builder.Output()))

        output_dir = root / "output"
        externalize_tflite_flatbuffer.externalize(
            input_model=input_model,
            output_dir=output_dir,
            group_name="tflite_weights",
            num_elements_threshold=1,
        )
        processed = schema.ModelT.InitFromPackedBuf(
            (output_dir / "model.tflite").read_bytes(), 0
        )
        if expect_externalized:
          self._assert_externalized(processed.subgraphs[0].tensors, 1)
          self.assertEqual(
              (output_dir / "tflite_weights").read_bytes(), weight_data
          )
        else:
          self._assert_inline(processed.subgraphs[0].tensors, 1)
          self.assertEqual(
              bytes(
                  processed.buffers[processed.subgraphs[0].tensors[1].buffer]
                  .data
              ),
              weight_data,
          )
          self.assertEqual((output_dir / "tflite_weights").read_bytes(), b"")

  def test_does_not_deduplicate_identical_bytes_with_different_scales(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    weight_data = bytes([i % 127 for i in range(64)])

    def make_quant_fc_weight(buffer_index: int, scales: list[float]):
      tensor = schema.TensorT()
      tensor.shape = [4, 16]
      tensor.type = externalize_tflite_flatbuffer._enum_value(
          schema.TensorType, "INT8"
      )
      tensor.buffer = buffer_index
      quant = schema.QuantizationParametersT()
      quant.scale = scales
      quant.zeroPoint = [0, 0, 0, 0]
      quant.quantizedDimension = 0
      tensor.quantization = quant
      return tensor

    model = schema.ModelT()
    model.version = 3
    code = schema.OperatorCodeT()
    code.deprecatedBuiltinCode = schema.BuiltinOperator.FULLY_CONNECTED
    code.builtinCode = schema.BuiltinOperator.FULLY_CONNECTED
    model.operatorCodes = [code]
    model.buffers = [schema.BufferT() for _ in range(4)]
    model.buffers[1].data = weight_data
    model.buffers[2].data = weight_data
    model.buffers[3].data = weight_data

    scales_a = [0.1, 0.2, 0.3, 0.4]
    scales_b = [0.24, 0.48, 0.72, 0.96]
    subgraph = schema.SubGraphT()
    subgraph.tensors = [
        _make_float32_tensor([1, 16], 0),  # 0: input
        make_quant_fc_weight(1, scales_a),  # 1: weight A
        make_quant_fc_weight(2, scales_b),  # 2: same bytes, different scales
        make_quant_fc_weight(3, scales_a),  # 3: same bytes, same scales as A
        _make_float32_tensor([1, 4], 0),  # 4: out A
        _make_float32_tensor([1, 4], 0),  # 5: out B
        _make_float32_tensor([1, 4], 0),  # 6: out A2
    ]
    subgraph.inputs = [0]
    subgraph.outputs = [4, 5, 6]
    subgraph.operators = []
    for weight_idx, out_idx in ((1, 4), (2, 5), (3, 6)):
      op = schema.OperatorT()
      op.opcodeIndex = 0
      op.inputs = [0, weight_idx]
      op.outputs = [out_idx]
      subgraph.operators.append(op)
    model.subgraphs = [subgraph]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    input_model = root / "input.tflite"
    input_model.write_bytes(bytes(builder.Output()))

    for use_numpy in (True, False):
      with self.subTest(use_numpy=use_numpy):
        output_dir = root / f"output_np_{use_numpy}"
        if use_numpy:
          externalize_tflite_flatbuffer.externalize(
              input_model=input_model,
              output_dir=output_dir,
              group_name="tflite_weights",
              num_elements_threshold=1,
          )
        else:
          with mock.patch.object(externalize_tflite_flatbuffer, "np", None):
            externalize_tflite_flatbuffer.externalize(
                input_model=input_model,
                output_dir=output_dir,
                group_name="tflite_weights",
                num_elements_threshold=1,
            )
        processed = schema.ModelT.InitFromPackedBuf(
            (output_dir / "model.tflite").read_bytes(), 0
        )
        by_id = {b.id: b for b in processed.externalBuffers}
        tensors = processed.subgraphs[0].tensors
        ref_a = by_id[tensors[1].externalBuffer]
        ref_b = by_id[tensors[2].externalBuffer]
        ref_a2 = by_id[tensors[3].externalBuffer]
        # Identical bytes + identical scales share a slice; different scales do
        # not.
        self.assertEqual(ref_a.offset, ref_a2.offset)
        self.assertNotEqual(ref_a.offset, ref_b.offset)

    # Redirecting to another group must also preserve distinctness between
    # `ref_a` and `ref_b` rather than collapsing both onto one target slice.
    output_dir = root / "output_np_True"
    redirects = {
        externalize_tflite_flatbuffer._weight_digest(weight_data): (
            "tflite_weights:other",
            256,
            len(weight_data),
        )
    }
    redirected_dir = root / "redirected"
    result = externalize_tflite_flatbuffer.redirect_external_weights(
        input_model=output_dir / "model.tflite",
        input_weights=output_dir / "tflite_weights",
        output_dir=redirected_dir,
        group_name="tflite_weights",
        redirects=redirects,
    )
    self.assertEqual(result.redirected_buffers, 2)
    redirected = schema.ModelT.InitFromPackedBuf(
        (redirected_dir / "model.tflite").read_bytes(), 0
    )
    r_by_id = {b.id: b for b in redirected.externalBuffers}
    r_tensors = redirected.subgraphs[0].tensors
    r_a = r_by_id[r_tensors[1].externalBuffer]
    r_b = r_by_id[r_tensors[2].externalBuffer]
    r_a2 = r_by_id[r_tensors[3].externalBuffer]
    self.assertEqual((r_a.group, r_a.offset), (r_a2.group, r_a2.offset))
    self.assertNotEqual((r_a.group, r_a.offset), (r_b.group, r_b.offset))

    # A second redirect pass must keep `r_b` separate rather than collapsing it
    # onto the target slice already claimed by `r_a` / `r_a2`.
    redirected_again_dir = root / "redirected_again"
    result_again = externalize_tflite_flatbuffer.redirect_external_weights(
        input_model=redirected_dir / "model.tflite",
        input_weights=redirected_dir / "tflite_weights",
        output_dir=redirected_again_dir,
        group_name="tflite_weights",
        redirects=redirects,
    )
    self.assertEqual(result_again.redirected_buffers, 0)
    redirected_again = schema.ModelT.InitFromPackedBuf(
        (redirected_again_dir / "model.tflite").read_bytes(), 0
    )
    ra_by_id = {b.id: b for b in redirected_again.externalBuffers}
    ra_tensors = redirected_again.subgraphs[0].tensors
    ra_a = ra_by_id[ra_tensors[1].externalBuffer]
    ra_b = ra_by_id[ra_tensors[2].externalBuffer]
    self.assertNotEqual((ra_a.group, ra_a.offset), (ra_b.group, ra_b.offset))

  def test_redirect_rejects_out_of_bounds_external_buffer(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    payload = b"A" * 64
    model, _ = self._externalize(root, "m", (payload,))
    truncated_weights = root / "truncated_weights"
    truncated_weights.write_bytes(payload[:16])
    with self.assertRaisesRegex(ValueError, "exceeds weight file"):
      externalize_tflite_flatbuffer.redirect_external_weights(
          input_model=model,
          input_weights=truncated_weights,
          output_dir=root / "out",
          group_name="tflite_weights",
          redirects={
              externalize_tflite_flatbuffer._weight_digest(payload): (
                  "tflite_weights:other",
                  0,
                  64,
              )
          },
      )

  def _externalize_quant_fc_weights(
      self,
      weights: list[tuple[bytes, schema.QuantizationParametersT]],
      extra_tensors: list[schema.TensorT] | None = None,
      extra_buffers: list[schema.BufferT] | None = None,
  ) -> list[tuple[int, int]]:
    """Externalizes INT8 FC weights and returns each weight's `(offset, len)`."""
    root = pathlib.Path(self.create_tempdir().full_path)
    model = schema.ModelT()
    model.version = 3
    code = schema.OperatorCodeT()
    code.deprecatedBuiltinCode = schema.BuiltinOperator.FULLY_CONNECTED
    code.builtinCode = schema.BuiltinOperator.FULLY_CONNECTED
    model.operatorCodes = [code]
    model.buffers = [schema.BufferT()]
    if extra_buffers:
      model.buffers.extend(extra_buffers)

    subgraph = schema.SubGraphT()
    subgraph.tensors = [_make_float32_tensor([1, 16], 0)]
    if extra_tensors:
      subgraph.tensors.extend(extra_tensors)
    subgraph.inputs = [0]
    subgraph.outputs = []
    subgraph.operators = []
    weight_indices: list[int] = []
    for data, quant in weights:
      buf = schema.BufferT()
      buf.data = data
      model.buffers.append(buf)
      w_tensor = schema.TensorT()
      w_tensor.shape = [4, 16]
      w_tensor.type = externalize_tflite_flatbuffer._enum_value(
          schema.TensorType, "INT8"
      )
      w_tensor.buffer = len(model.buffers) - 1
      w_tensor.quantization = quant
      w_idx = len(subgraph.tensors)
      subgraph.tensors.append(w_tensor)
      out_idx = len(subgraph.tensors)
      subgraph.tensors.append(_make_float32_tensor([1, 4], 0))
      subgraph.outputs.append(out_idx)
      op = schema.OperatorT()
      op.opcodeIndex = 0
      op.inputs = [0, w_idx]
      op.outputs = [out_idx]
      subgraph.operators.append(op)
      weight_indices.append(w_idx)
    model.subgraphs = [subgraph]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    input_model = root / "input.tflite"
    input_model.write_bytes(bytes(builder.Output()))

    output_dir = root / "output"
    externalize_tflite_flatbuffer.externalize(
        input_model=input_model,
        output_dir=output_dir,
        group_name="tflite_weights",
        num_elements_threshold=1,
    )
    processed = schema.ModelT.InitFromPackedBuf(
        (output_dir / "model.tflite").read_bytes(), 0
    )
    by_id = {b.id: b for b in processed.externalBuffers}
    tensors = processed.subgraphs[0].tensors
    return [
        (by_id[tensors[idx].externalBuffer].offset,
         by_id[tensors[idx].externalBuffer].length)
        for idx in weight_indices
    ]

  def test_dedup_keys_blockwise_multi_axis_custom_and_unknown_quantization(
      self,
  ):
    weight_data = bytes([i % 127 for i in range(64)])
    scales_a_bytes = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32).tobytes()
    scales_b_bytes = np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32).tobytes()

    # Extra buffers: 1 = scales_a, 2 = scales_b, 3 = empty buffer.
    buf_a = schema.BufferT()
    buf_a.data = scales_a_bytes
    buf_b = schema.BufferT()
    buf_b.data = scales_b_bytes
    buf_empty = schema.BufferT()

    # Extra tensors (indices 1..6 in subgraph):
    # 1: const scales_a, 2: const scales_b, 3: unbacked (buf=0),
    # 4: variable tensor with buf_a, 5: const scales_a duplicate,
    # 6: tensor backed by empty buffer (buf=3).
    t_scale_a = _make_float32_tensor([4], 1)
    t_scale_b = _make_float32_tensor([4], 2)
    t_unbacked = _make_float32_tensor([4], 0)
    t_variable = _make_float32_tensor([4], 1)
    t_variable.isVariable = True
    t_scale_a2 = _make_float32_tensor([4], 1)
    t_empty_buf = _make_float32_tensor([4], 3)
    extra_buffers = [buf_a, buf_b, buf_empty]
    extra_tensors = [
        t_scale_a,
        t_scale_b,
        t_unbacked,
        t_variable,
        t_scale_a2,
        t_empty_buf,
    ]

    # 1. BlockwiseQuantization: matching scales dedup; differing/unbacked/
    #    variable/empty-buffer helper tensors stay distinct.
    def make_blockwise(scale_idx: int, zp_idx: int = -1, block_shape=None):
      q = schema.QuantizationParametersT()
      q.detailsType = schema.QuantizationDetails.BlockwiseQuantization
      d = schema.BlockwiseQuantizationT()
      d.scales = scale_idx
      d.zeroPoints = zp_idx
      d.blockSize = 16
      d.blockShape = block_shape
      q.details = d
      return q

    bw_slices = self._externalize_quant_fc_weights(
        weights=[
            (weight_data, make_blockwise(1, -1, None)),
            (weight_data, make_blockwise(5, -1, None)),
            (weight_data, make_blockwise(2, -1, None)),
            (weight_data, make_blockwise(3, -1, [1, 16])),
            (weight_data, make_blockwise(3, -1, [1, 16])),
            (weight_data, make_blockwise(4, -1, [1, 16])),
            (weight_data, make_blockwise(4, -1, [1, 16])),
            (weight_data, make_blockwise(6, -1, [1, 16])),
            (weight_data, make_blockwise(6, -1, [1, 16])),
        ],
        extra_tensors=extra_tensors,
        extra_buffers=extra_buffers,
    )
    self.assertEqual(bw_slices[0], bw_slices[1])
    self.assertNotEqual(bw_slices[0], bw_slices[2])
    self.assertNotEqual(bw_slices[3], bw_slices[4])
    self.assertNotEqual(bw_slices[5], bw_slices[6])
    self.assertNotEqual(bw_slices[7], bw_slices[8])

    # 2. MultiAxisQuantization: matching dedup; differing scales or dimensions
    #    stay distinct.
    def make_multi_axis(scale_idx: int, dims: list[int]):
      q = schema.QuantizationParametersT()
      q.detailsType = schema.QuantizationDetails.MultiAxisQuantization
      d = schema.MultiAxisQuantizationT()
      d.scales = scale_idx
      d.zeroPoints = 999  # Out-of-range optional tensor index.
      d.blockSize = 16
      d.quantizedDimensions = dims
      q.details = d
      return q

    ma_slices = self._externalize_quant_fc_weights(
        weights=[
            (weight_data, make_multi_axis(1, [0, 1])),
            (weight_data, make_multi_axis(5, [0, 1])),
            (weight_data, make_multi_axis(2, [0, 1])),
            (weight_data, make_multi_axis(1, [1, 0])),
        ],
        extra_tensors=extra_tensors,
        extra_buffers=extra_buffers,
    )
    self.assertEqual(ma_slices[0], ma_slices[1])
    self.assertNotEqual(ma_slices[0], ma_slices[2])
    self.assertNotEqual(ma_slices[0], ma_slices[3])

    # 3. CustomQuantization: matching custom bytes dedup; differing do not.
    def make_custom(payload: bytes | None):
      q = schema.QuantizationParametersT()
      q.detailsType = schema.QuantizationDetails.CustomQuantization
      d = schema.CustomQuantizationT()
      d.custom = payload
      q.details = d
      return q

    custom_slices = self._externalize_quant_fc_weights(
        weights=[
            (weight_data, make_custom(b"abc")),
            (weight_data, make_custom(b"abc")),
            (weight_data, make_custom(b"xyz")),
        ],
    )
    self.assertEqual(custom_slices[0], custom_slices[1])
    self.assertNotEqual(custom_slices[0], custom_slices[2])

    # 4. Unknown or malformed QuantizationDetails (non-zero detailsType with
    #    details=None, as unpacked by FlatBuffers for unrecognized union tags)
    #    must fail closed and never deduplicate.
    model = schema.ModelT()
    model.buffers = [schema.BufferT()]
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    t_unknown_a = _make_float32_tensor([4, 16], 0)
    t_unknown_a.quantization = schema.QuantizationParametersT()
    t_unknown_a.quantization.detailsType = 99
    t_unknown_a.quantization.details = None
    t_unknown_b = _make_float32_tensor([4, 16], 0)
    t_unknown_b.quantization = schema.QuantizationParametersT()
    t_unknown_b.quantization.detailsType = 99
    t_unknown_b.quantization.details = None
    key_a = externalize_tflite_flatbuffer._quantization_key(
        model, subgraph, t_unknown_a, (0, 1)
    )
    key_b = externalize_tflite_flatbuffer._quantization_key(
        model, subgraph, t_unknown_b, (0, 2)
    )
    self.assertNotEqual(key_a, key_b)
    self.assertEqual(key_a[4], ("unknown", 99, (0, 1)))
    self.assertEqual(key_b[4], ("unknown", 99, (0, 2)))


if __name__ == "__main__":
  absltest.main()
