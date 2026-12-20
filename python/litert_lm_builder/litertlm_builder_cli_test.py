# Copyright 2025 The ODML Authors.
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

import io
import os
import pathlib
import subprocess

from absl.testing import absltest

from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_peek
from runtime.proto import executor_metadata_pb2
from runtime.proto import llm_metadata_pb2

from python import runfiles

_TOML_TEMPLATE = """
# A template for testing the TOML parser.

[system_metadata]
entries = [
  { key = "author", value_type = "String", value = "The ODML Authors" }
]

[[section]]
# Section 0: LlmMetadataProto
section_type = "LlmMetadata"
data_path = "{LLM_METADATA_PATH}"

[[section]]
# Section 1: HF_Tokenizer
section_type = "HF_Tokenizer"
data_path = "{HF_TOKENIZER_PATH}"

[[section]]
# Section 2: TFLiteModel (Embedder)
section_type = "TFLiteModel"
model_type = "EMBEDDER"
data_path = "{EMBEDDER_PATH}"

[[section]]
# Section 3: TFLiteModel (Prefill/Decode)
section_type = "TFLiteModel"
model_type = "PREFILL_DECODE"
backend_constraint = "GPU"
data_path = "{PREFILL_DECODE_PATH}"
additional_metadata = [
  { key = "License", value_type = "String", value = "Example" }
]
"""


class LiteRTLMBuilderCLITest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path

  def _create_placeholder_file(self, filename: str, content: bytes) -> str:
    filepath = os.path.join(self.temp_dir, filename)
    with litertlm_core.open_file(filepath, "wb") as f:
      f.write(content)
    return filepath

  def _get_command_path(self) -> str:
    """Returns the path to the command binary."""
    r = runfiles.Create()
    return r.Rlocation(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "litertlm_builder_cli"
        )
    )

  def _run_command(self, *args) -> str:
    """Runs the command with the given arguments.

    Weights are kept in the model graph because most tests use placeholder
    TFLite files that cannot be parsed for weight externalization.

    Args:
      *args: The arguments that precede the `output` subcommand.

    Returns:
      The path to the output LiteRT-LM file.
    """
    output_path = os.path.join(self.temp_dir, "litertlm.litertlm")
    command = [
        self._get_command_path(),
        *args,
        "output",
        "--path",
        output_path,
        "--weights-in-model-graph",
    ]
    try:
      subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
      print("command stdout:\n", e.stdout.decode("utf-8"))
      print("command stderr:\n", e.stderr.decode("utf-8"))
      raise e
    return output_path

  def _peek_litertlm_file(self, path: str) -> str:
    """Peeks the litertlm file and returns the string representation."""
    stream = io.StringIO()
    litertlm_peek.peek_litertlm_file(path, self.temp_dir, stream)
    return stream.getvalue()

  def test_system_metadata(self):
    """Tests that system metadata can be added correctly."""
    args = ["system_metadata", "--str", "key1", "value1"]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Key: key1, Value (String): value1", ss)
    self.assertIn("Sections (0)", ss)

  def test_llm_metadata(self):
    """Tests that LLM metadata can be added from a binary proto file."""
    llm_metadata = llm_metadata_pb2.LlmMetadata(max_num_tokens=123)
    bin_proto = llm_metadata.SerializeToString()
    metadata_path = self._create_placeholder_file("llm.pb", bin_proto)
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "llm_metadata",
        "--path",
        metadata_path,
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("max_num_tokens: 123", ss)
    self.assertIn("Sections (1)", ss)

  def test_executor_metadata(self):
    """Tests that executor metadata can be added via the CLI."""
    executor_metadata = executor_metadata_pb2.ExecutorMetadata(
        llm_executor_metadata=executor_metadata_pb2.LlmExecutorMetadata(
            max_history_size=5
        )
    )
    bin_proto = executor_metadata.SerializeToString()
    metadata_path = self._create_placeholder_file("executor.pb", bin_proto)
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "executor_metadata",
        "--path",
        metadata_path,
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("max_history_size: 5", ss)
    self.assertIn("Sections (1)", ss)

  def test_tflite_model(self):
    """Tests that a TFLite model can be added correctly."""
    tflite_path = self._create_placeholder_file(
        "model.tflite", b"dummy tflite content"
    )
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "--str_metadata",
        "model_version",
        "1.0.1",
        "--backend_constraint",
        "CPU",
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (1)", ss)
    self.assertIn("Data Type:    TFLiteModel", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_prefill_decode", ss)
    self.assertIn("Key: model_version, Value (String): 1.0.1", ss)
    self.assertIn("Key: backend_constraint, Value (String): cpu", ss)

  def test_tflite_weights(self):
    """Tests that TFLite weights can be added correctly via CLI."""
    tflite_path = self._create_placeholder_file(
        "model.weights", b"dummy tflite weights content"
    )
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "tflite_weights",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "--str_metadata",
        "weights_version",
        "1.0.1",
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (1)", ss)
    self.assertIn("Data Type:    TFLiteWeights", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_prefill_decode", ss)
    self.assertIn("Key: weights_version, Value (String): 1.0.1", ss)

  def test_sp_tokenizer(self):
    """Tests that a SentencePiece tokenizer can be added correctly."""
    sp_path = self._create_placeholder_file("sp.model", b"dummy sp content")
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "sp_tokenizer",
        "--path",
        sp_path,
        "--str_metadata",
        "tokenizer_version",
        "1.0.1",
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (1)", ss)
    self.assertIn("Data Type:    SP_Tokenizer", ss)
    self.assertIn("Key: tokenizer_version, Value (String): 1.0.1", ss)

  def test_hf_tokenizer(self):
    """Tests that a HuggingFace tokenizer can be added correctly."""
    hf_path = self._create_placeholder_file(
        "tokenizer.json", b'{"version": "1.0"}'
    )
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "hf_tokenizer",
        "--path",
        hf_path,
        "--str_metadata",
        "tokenizer_version",
        "1.0.1",
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (1)", ss)
    self.assertIn("Data Type:    HF_Tokenizer_Zlib", ss)
    self.assertIn("Key: tokenizer_version, Value (String): 1.0.1", ss)

  def test_end_to_end(self):
    """Tests a more complex end-to-end scenario with multiple sections."""
    sp_path = self._create_placeholder_file("sp.model", b"dummy sp content")
    tflite_path = self._create_placeholder_file(
        "model.tflite", b"dummy tflite content"
    )
    llm_metadata = llm_metadata_pb2.LlmMetadata(max_num_tokens=123)
    bin_proto = llm_metadata.SerializeToString()
    metadata_path = self._create_placeholder_file("llm.pb", bin_proto)

    args = [
        "system_metadata",
        "--str",
        "Authors",
        "ODML team",
        "sp_tokenizer",
        "--path",
        sp_path,
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "embedder",
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "--backend_constraint",
        "GPU",
        "llm_metadata",
        "--path",
        metadata_path,
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (4)", ss)
    self.assertIn("Data Type:    SP_Tokenizer", ss)
    self.assertIn("Data Type:    TFLiteModel", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_embedder", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_prefill_decode", ss)
    self.assertIn("Key: backend_constraint, Value (String): gpu", ss)
    self.assertIn("Data Type:    LlmMetadataProto", ss)
    self.assertIn("max_num_tokens: 123", ss)

  def test_toml_file(self):
    """Tests that a TOML file can be added correctly."""
    hf_path = pathlib.Path(
        self._create_placeholder_file("tokenizer.json", b'{"version": "1.0"}')
    ).as_posix()
    tflite_path = pathlib.Path(
        self._create_placeholder_file("model.tflite", b"dummy tflite content")
    ).as_posix()
    llm_metadata = llm_metadata_pb2.LlmMetadata(max_num_tokens=123)
    bin_proto = llm_metadata.SerializeToString()
    metadata_path = pathlib.Path(
        self._create_placeholder_file("llm.pb", bin_proto)
    ).as_posix()
    toml_path = self._create_placeholder_file(
        "test.toml",
        _TOML_TEMPLATE.replace("{LLM_METADATA_PATH}", metadata_path)
        .replace("{HF_TOKENIZER_PATH}", hf_path)
        .replace("{EMBEDDER_PATH}", tflite_path)
        .replace("{PREFILL_DECODE_PATH}", tflite_path)
        .encode("utf-8"),
    )
    args = [
        "toml",
        "--path",
        toml_path,
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (4)", ss)
    self.assertIn("Data Type:    HF_Tokenizer_Zlib", ss)
    self.assertIn("Data Type:    TFLiteModel", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_embedder", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_prefill_decode", ss)
    self.assertIn("Key: backend_constraint, Value (String): gpu", ss)
    self.assertIn("Data Type:    LlmMetadataProto", ss)
    self.assertIn("max_num_tokens: 123", ss)

  def test_toml_cannot_be_used_with_other_args(self):
    """Tests that a TOML file cannot be used with other args."""
    tflite_path = self._create_placeholder_file(
        "model.tflite", b"dummy tflite content"
    )
    toml_path = self._create_placeholder_file(
        "test.toml",
        _TOML_TEMPLATE.replace("{PREFILL_DECODE_PATH}", tflite_path).encode(
            "utf-8"
        ),
    )
    args = [
        "toml",
        "--path",
        toml_path,
        "system_metadata",
        "--str",
        "key1",
        "value1",
    ]
    with self.assertRaises(subprocess.CalledProcessError):
      self._run_command(*args)

  def test_help_root(self):
    """Tests that the help command prints the correct output."""
    command = [self._get_command_path(), "--help"]
    output = subprocess.run(command, check=True, capture_output=True)
    self.assertEqual(output.returncode, 0)
    stdout = output.stdout.decode("utf-8")
    self.assertIn(
        "Build a LiteRT-LM file from input files and metadata", stdout
    )

  def test_help_subcommand(self):
    """Tests that the help command prints the correct output for subcommand."""
    command = [self._get_command_path(), "system_metadata", "--help"]
    output = subprocess.run(command, check=True, capture_output=True)
    self.assertEqual(output.returncode, 0)
    stdout = output.stdout.decode("utf-8")
    self.assertIn(
        "Add one or more system metadata key-value pairs to the LiteRT-LM"
        " file.",
        stdout,
    )

  def test_output_help_includes_weight_placement_flags(self):
    command = [self._get_command_path(), "output", "--help"]

    output = subprocess.run(command, check=True, capture_output=True)

    self.assertEqual(output.returncode, 0)
    stdout = output.stdout.decode("utf-8")
    self.assertIn("--weights-in-model-graph", stdout)
    self.assertIn("--dedupe-shared-weights", stdout)
    self.assertIn("--moe-weights-in-model-graph", stdout)

  def _unpack_test_model(self) -> str:
    """Unpacks a checked-in LiteRT-LM model and returns its TOML path."""
    input_litertlm = os.path.join(
        os.environ.get("TEST_SRCDIR", ""),
        "litert_lm/runtime/testdata/test_lm.litertlm",
    )
    unpack_dir = os.path.join(self.temp_dir, "unpacked_test_lm")
    subprocess.run(
        [
            self._get_command_path(),
            "unpack",
            "--input",
            input_litertlm,
            "--output",
            unpack_dir,
        ],
        check=True,
        capture_output=True,
    )
    return os.path.join(unpack_dir, "model.toml")

  def _pack_toml(self, toml_path: str, *output_args: str) -> str:
    """Packs `toml_path` with the given `output` arguments."""
    output_path = os.path.join(self.temp_dir, "repacked.litertlm")
    subprocess.run(
        [
            self._get_command_path(),
            "toml",
            "--path",
            toml_path,
            "output",
            "--path",
            output_path,
            *output_args,
        ],
        check=True,
        capture_output=True,
    )
    return output_path

  def test_no_weights_in_model_graph_appends_weight_sections(self):
    toml_path = self._unpack_test_model()

    output_path = self._pack_toml(toml_path, "--weights-in-model-graph=false")

    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Data Type:    TFLiteModel", ss)
    self.assertIn("Data Type:    TFLiteWeights", ss)

  def test_weights_in_model_graph_has_no_weight_sections(self):
    toml_path = self._unpack_test_model()

    output_path = self._pack_toml(toml_path, "--weights-in-model-graph")

    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Data Type:    TFLiteModel", ss)
    self.assertNotIn("Data Type:    TFLiteWeights", ss)

  def test_dedupe_shared_weights_requires_weights_outside_model_graph(self):
    toml_path = self._unpack_test_model()

    with self.assertRaises(subprocess.CalledProcessError) as e:
      self._pack_toml(
          toml_path, "--weights-in-model-graph", "--dedupe-shared-weights"
      )
    self.assertIn(b"--weights-in-model-graph=false", e.exception.stderr)

  def test_unpack_command(self):
    """Tests that a LiteRT-LM file can be unpacked via CLI."""
    args = ["system_metadata", "--str", "author", "ODML Team"]
    litertlm_path = self._run_command(*args)
    self.assertTrue(os.path.exists(litertlm_path))

    unpack_dir = os.path.join(self.temp_dir, "unpacked_cli")
    command = [
        self._get_command_path(),
        "unpack",
        "--input",
        litertlm_path,
        "--output",
        unpack_dir,
    ]
    subprocess.run(command, check=True, capture_output=True)
    toml_path = os.path.join(unpack_dir, "model.toml")
    self.assertTrue(os.path.exists(toml_path))

  def test_cns_output_paths_rejected(self):
    """Tests that outputting or unpacking directly to /cns/ is rejected."""

  def test_sp_tokenizer_with_model_type(self):
    """Tests that a SentencePiece tokenizer with model_type can be added."""
    sp_path = self._create_placeholder_file("sp.model", b"dummy sp content")
    args = [
        "system_metadata",
        "--int",
        "my_key",
        "23",
        "sp_tokenizer",
        "--path",
        sp_path,
        "--model_type",
        "prefill_decode",
    ]
    output_path = self._run_command(*args)
    self.assertTrue(os.path.exists(output_path))
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("Sections (1)", ss)
    self.assertIn("Data Type:    SP_Tokenizer", ss)
    self.assertIn("Key: model_type, Value (String): tf_lite_prefill_decode", ss)

  def test_validate_metadata_cli(self):
    """Tests that --validate-metadata fails for invalid metadata and succeeds for valid."""
    # Invalid: LLM model missing supports_thinking / supports_function_calling
    tflite_path = self._create_placeholder_file(
        "model.tflite", b"dummy tflite content"
    )
    llm_metadata = llm_metadata_pb2.LlmMetadata(max_num_tokens=123)
    metadata_path = self._create_placeholder_file(
        "llm.pb", llm_metadata.SerializeToString()
    )
    output_path = os.path.join(self.temp_dir, "invalid.litertlm")
    invalid_command = [
        self._get_command_path(),
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "llm_metadata",
        "--path",
        metadata_path,
        "output",
        "--path",
        output_path,
        "--validate-metadata",
    ]
    result = subprocess.run(invalid_command, check=False, capture_output=True)
    self.assertNotEqual(result.returncode, 0)
    self.assertIn(b"supports_thinking", result.stderr)

    # Valid: LLM metadata with thinking and function calling
    valid_llm_metadata = llm_metadata_pb2.LlmMetadata(
        max_num_tokens=123,
        supports_thinking=True,
        supports_function_calling=True,
    )
    valid_meta_path = self._create_placeholder_file(
        "valid_llm.pb", valid_llm_metadata.SerializeToString()
    )
    valid_output_path = os.path.join(self.temp_dir, "valid.litertlm")
    valid_command = [
        self._get_command_path(),
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "llm_metadata",
        "--path",
        valid_meta_path,
        "output",
        "--path",
        valid_output_path,
        "--validate-metadata",
        "--weights-in-model-graph",
    ]
    subprocess.run(valid_command, check=True, capture_output=True)
    self.assertTrue(os.path.exists(valid_output_path))

  def test_validate_metadata_cli_gemma3n_vision(self):
    """Tests that --validate-metadata succeeds for Gemma3N vision model."""
    tflite_path = self._create_placeholder_file(
        "model.tflite", b"dummy tflite content"
    )
    vision_adapter_path = self._create_placeholder_file(
        "vision_adapter.tflite", b"dummy vision adapter"
    )
    gemma3n_metadata = llm_metadata_pb2.LlmMetadata(
        max_num_tokens=1024,
        supports_thinking=True,
        supports_function_calling=False,
    )
    gemma3n_metadata.llm_model_type.gemma3n.image_tensor_height = 768
    gemma3n_metadata.llm_model_type.gemma3n.image_tensor_width = 768
    metadata_path = self._create_placeholder_file(
        "gemma3n_llm.pb", gemma3n_metadata.SerializeToString()
    )
    output_path = os.path.join(self.temp_dir, "gemma3n.litertlm")
    command = [
        self._get_command_path(),
        "tflite_model",
        "--path",
        tflite_path,
        "--model_type",
        "prefill_decode",
        "tflite_model",
        "--path",
        vision_adapter_path,
        "--model_type",
        "vision_adapter",
        "llm_metadata",
        "--path",
        metadata_path,
        "output",
        "--path",
        output_path,
        "--validate-metadata",
        "--weights-in-model-graph",
    ]
    subprocess.run(command, check=True, capture_output=True)
    self.assertTrue(os.path.exists(output_path))

  def test_llm_metadata_jinja_prompt_template_path(self):
    """Tests overriding jinja_prompt_template via llm_metadata CLI flag."""
    llm_metadata = llm_metadata_pb2.LlmMetadata(
        max_num_tokens=123, jinja_prompt_template="old_template"
    )
    metadata_path = self._create_placeholder_file(
        "llm.pb", llm_metadata.SerializeToString()
    )
    jinja_path = self._create_placeholder_file(
        "template.jinja", b"{{ messages[0].content }}"
    )
    output_path = self._run_command(
        "llm_metadata",
        "--path",
        metadata_path,
        "--jinja_prompt_template_path",
        jinja_path,
    )
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("{{ messages[0].content }}", ss)
    self.assertNotIn("old_template", ss)

  def test_toml_jinja_prompt_template_path(self):
    """Tests injecting jinja_prompt_template via toml CLI flag."""
    hf_path = pathlib.Path(
        self._create_placeholder_file("tokenizer.json", b'{"version": "1.0"}')
    ).as_posix()
    tflite_path = pathlib.Path(
        self._create_placeholder_file("model.tflite", b"dummy tflite content")
    ).as_posix()
    llm_metadata = llm_metadata_pb2.LlmMetadata(max_num_tokens=123)
    metadata_path = pathlib.Path(
        self._create_placeholder_file(
            "llm.pb", llm_metadata.SerializeToString()
        )
    ).as_posix()
    toml_path = self._create_placeholder_file(
        "test_jinja.toml",
        _TOML_TEMPLATE.replace("{LLM_METADATA_PATH}", metadata_path)
        .replace("{HF_TOKENIZER_PATH}", hf_path)
        .replace("{EMBEDDER_PATH}", tflite_path)
        .replace("{PREFILL_DECODE_PATH}", tflite_path)
        .encode("utf-8"),
    )
    jinja_path = self._create_placeholder_file(
        "toml_template.jinja", b"{{ bos_token }}toml_injected"
    )
    output_path = self._run_command(
        "toml",
        "--path",
        toml_path,
        "--jinja_prompt_template_path",
        jinja_path,
    )
    ss = self._peek_litertlm_file(output_path)
    self.assertIn("toml_injected", ss)


if __name__ == "__main__":
  absltest.main()
