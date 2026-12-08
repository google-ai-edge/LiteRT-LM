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

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

import litert_lm
from litert_lm_cli import config
from litert_lm_cli import model
from runtime.proto import llm_metadata_pb2


class ModelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Ensure local config doesn't interfere with standard tests
    patcher_model = mock.patch.object(
        config, "get_model_config", return_value=config.ModelConfig()
    )
    patcher_model.start()
    self.addCleanup(patcher_model.stop)

  @parameterized.named_parameters(
      ("default_backend", None, None, "cpu", None),
      ("cpu_backend", "cpu", None, "cpu", None),
      ("gpu_backend", "gpu", None, "gpu", None),
      ("npu_backend", "npu", None, "npu", None),
      ("cpu_with_threads", "cpu", 4, "cpu", 4),
      ("default_with_threads", None, 4, "cpu", 4),
  )
  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend(
      self,
      backend,
      cpu_thread_count,
      expected_type_str,
      expected_thread_count,
      mock_default_backend,
  ):
    mock_default_backend.return_value = "cpu"
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    # Mock NPU to avoid RuntimeError on Linux
    with mock.patch.object(
        litert_lm.Backend, "NPU", autospec=True
    ) as mock_npu_class:
      result = model.parse_backend(
          backend=backend,
          model_obj=mock_model,
          cpu_thread_count=cpu_thread_count,
      )

      if expected_type_str == "cpu":
        self.assertIsInstance(result, litert_lm.Backend.CPU)
        self.assertEqual(result.thread_count, expected_thread_count)
      elif expected_type_str == "gpu":
        self.assertIsInstance(result, litert_lm.Backend.GPU)
      elif expected_type_str == "npu":
        mock_npu_class.assert_called_once()
        self.assertEqual(result, mock_npu_class.return_value)

  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend_gpu_constraint_explicit_cpu(
      self, mock_default_backend
  ):
    mock_default_backend.return_value = "gpu"
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    # Explicit 'cpu' should be used, even if model defaults to 'gpu'
    result = model.parse_backend(backend="cpu", model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.CPU)

  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend_gpu_constraint_default(self, mock_default_backend):
    mock_default_backend.return_value = "gpu"
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    # Default (None) should use model default backend (gpu)
    result = model.parse_backend(backend=None, model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.GPU)

  @parameterized.named_parameters(
      (
          "artisan_always_gpu",
          "tf_lite_artisan_text_decoder",
          None,
          "gpu",
          None,
      ),
      (
          "artisan_always_gpu_uppercase",
          "TF_LITE_ARTISAN_TEXT_DECODER",
          None,
          "gpu",
          None,
      ),
      (
          "prefill_decode_gpu",
          "tf_lite_prefill_decode",
          "gpu",
          "gpu",
          None,
      ),
      (
          "prefill_decode_gpu_uppercase",
          "TF_LITE_PREFILL_DECODE",
          "gpu",
          "gpu",
          None,
      ),
      (
          "prefill_decode_cpu",
          "tf_lite_prefill_decode",
          "cpu",
          "cpu",
          None,
      ),
      (
          "prefill_decode_none",
          "tf_lite_prefill_decode",
          None,
          "cpu",
          None,
      ),
      ("other_model_gpu_ignored", "other_model", "gpu", "cpu", None),
      (
          "prefill_decode_multi",
          "tf_lite_prefill_decode",
          "gpu,npu",
          "gpu",
          None,
      ),
      (
          "audio_encoder_hw_cpu",
          "tf_lite_audio_encoder_hw",
          "cpu",
          "cpu",
          {llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW},
      ),
      (
          "audio_encoder_hw_gpu",
          "tf_lite_audio_encoder_hw",
          "gpu",
          "gpu",
          {llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW},
      ),
      (
          "vision_encoder_cpu",
          "tf_lite_vision_encoder",
          "cpu",
          "cpu",
          {llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER},
      ),
      (
          "vision_encoder_gpu",
          "tf_lite_vision_encoder",
          "gpu",
          "gpu",
          {llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER},
      ),
      (
          "audio_encoder_hw_ignored_for_main",
          "tf_lite_audio_encoder_hw",
          "gpu",
          "cpu",
          None,
      ),
  )
  @mock.patch.object(model, "litertlm_peek")
  def test_model_default_backend(
      self,
      model_type,
      backend_constraint,
      expected_backend,
      target_model_types,
      mock_peek,
  ):
    mock_metadata = mock.Mock()
    mock_peek.read_litertlm_header.return_value = mock_metadata

    mock_section_metadata = mock.Mock()
    mock_metadata.SectionMetadata.return_value = mock_section_metadata

    mock_section = mock.Mock()
    mock_section_metadata.ObjectsLength.return_value = 1
    mock_section_metadata.Objects.return_value = mock_section

    mock_peek.get_model_type.return_value = model_type

    if backend_constraint is not None:
      mock_item = mock.Mock()
      mock_section.ItemsLength.return_value = 1
      mock_section.Items.return_value = mock_item
      mock_peek.kvp_to_dict.return_value = {
          "key": "backend_constraint",
          "value": backend_constraint,
          "value_type": "String",
      }
    else:
      mock_section.ItemsLength.return_value = 0

    if target_model_types is None:
      result = model.model_default_backend("dummy_path")
    else:
      result = model.model_default_backend(
          "dummy_path", target_model_types=target_model_types
      )
    self.assertEqual(result, expected_backend)

  @parameterized.named_parameters(
      (
          "artisan_gpu_artisan",
          "tf_lite_artisan_text_decoder",
          "GPU_ARTISAN",
          True,
      ),
      ("artisan_no_constraint", "tf_lite_artisan_text_decoder", None, True),
      (
          "artisan_uppercase_type",
          "TF_LITE_ARTISAN_TEXT_DECODER",
          "gpu_artisan",
          True,
      ),
      (
          "artisan_google_tensor",
          "tf_lite_artisan_text_decoder",
          "google_tensor_artisan",
          False,
      ),
      ("prefill_decode_gpu", "tf_lite_prefill_decode", "gpu", False),
  )
  @mock.patch.object(model, "litertlm_peek")
  def test_is_gpu_artisan_model(
      self, model_type, backend_constraint, expected, mock_peek
  ):
    mock_metadata = mock.Mock()
    mock_peek.read_litertlm_header.return_value = mock_metadata
    mock_section_metadata = mock.Mock()
    mock_metadata.SectionMetadata.return_value = mock_section_metadata
    mock_section = mock.Mock()
    mock_section_metadata.ObjectsLength.return_value = 1
    mock_section_metadata.Objects.return_value = mock_section
    mock_peek.get_model_type.return_value = model_type
    if backend_constraint is not None:
      mock_section.ItemsLength.return_value = 1
      mock_section.Items.return_value = mock.Mock()
      mock_peek.kvp_to_dict.return_value = {
          "key": "backend_constraint",
          "value": backend_constraint,
          "value_type": "String",
      }
    else:
      mock_section.ItemsLength.return_value = 0

    self.assertEqual(model.is_gpu_artisan_model("dummy_path"), expected)

  @mock.patch.object(model, "litertlm_peek")
  def test_is_gpu_artisan_model_unreadable_header(self, mock_peek):
    mock_peek.read_litertlm_header.side_effect = OSError("unreadable")

    self.assertFalse(model.is_gpu_artisan_model("dummy_path"))

  @parameterized.named_parameters(
      ("explicit_true_non_artisan", True, False, True),
      ("explicit_false_artisan", False, True, False),
      ("unset_artisan", None, True, True),
      ("unset_non_artisan", None, False, None),
  )
  @mock.patch.object(model, "is_gpu_artisan_model")
  def test_resolve_ringbuffers_local_attention(
      self, value, is_artisan, expected, mock_is_gpu_artisan_model
  ):
    mock_is_gpu_artisan_model.return_value = is_artisan
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"

    self.assertEqual(
        model.resolve_ringbuffers_local_attention(value, mock_model), expected
    )

  @parameterized.named_parameters(
      (
          "unset_artisan_gpu",
          None,
          True,
          litert_lm.Backend.GPU(),
          False,
          None,
          False,
      ),
      (
          "int8_artisan_gpu",
          "INT8",
          True,
          litert_lm.Backend.GPU(),
          False,
          litert_lm.KvCacheType.INT8,
          False,
      ),
      (
          "default_artisan_gpu",
          "DEFAULT",
          True,
          litert_lm.Backend.GPU(),
          False,
          litert_lm.KvCacheType.DEFAULT,
          False,
      ),
      (
          "int8_non_artisan_gpu_warns",
          "INT8",
          False,
          litert_lm.Backend.GPU(),
          False,
          litert_lm.KvCacheType.DEFAULT,
          True,
      ),
      (
          "int8_cpu_warns",
          "int8",
          True,
          litert_lm.Backend.CPU(),
          False,
          litert_lm.KvCacheType.DEFAULT,
          True,
      ),
      (
          "int8_android_warns",
          "INT8",
          True,
          litert_lm.Backend.GPU(),
          True,
          litert_lm.KvCacheType.DEFAULT,
          True,
      ),
      (
          "default_non_artisan_no_warning",
          "DEFAULT",
          False,
          litert_lm.Backend.CPU(),
          False,
          litert_lm.KvCacheType.DEFAULT,
          False,
      ),
  )
  @mock.patch.object(model.click, "echo")
  @mock.patch.object(model, "is_gpu_artisan_model")
  def test_resolve_kv_cache_type(
      self,
      value,
      is_artisan,
      backend_val,
      is_android,
      expected,
      expect_warning,
      mock_is_gpu_artisan_model,
      mock_echo,
  ):
    mock_is_gpu_artisan_model.return_value = is_artisan
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_id = "dummy_model_id"
    mock_model.model_path = "dummy_path"

    result = model.resolve_kv_cache_type(
        value, mock_model, backend_val, is_android=is_android
    )
    self.assertEqual(result, expected)
    if expect_warning:
      mock_echo.assert_called_once()
      self.assertIn(
          "INT8 KV cache is not supported for this model",
          mock_echo.call_args.args[0],
      )
      self.assertTrue(mock_echo.call_args.kwargs.get("err"))
    else:
      mock_echo.assert_not_called()

  @parameterized.parameters(True, False)
  def test_gpu_enable_metal_residency_set_override_sets_and_restores(
      self, value
  ):
    flags = litert_lm.ExperimentalFlags
    self.assertIsNone(flags.gpu_enable_metal_residency_set)
    with model.gpu_enable_metal_residency_set_override(value):
      self.assertIs(flags.gpu_enable_metal_residency_set, value)
    self.assertIsNone(flags.gpu_enable_metal_residency_set)

  def test_gpu_enable_metal_residency_set_override_none_keeps_value(self):
    flags = litert_lm.ExperimentalFlags
    with mock.patch.object(flags, "gpu_enable_metal_residency_set", True):
      with model.gpu_enable_metal_residency_set_override(None):
        self.assertIs(flags.gpu_enable_metal_residency_set, True)
        # Exiting a no-op override must not clobber changes made inside.
        flags.gpu_enable_metal_residency_set = False
      self.assertIs(flags.gpu_enable_metal_residency_set, False)

  def test_gpu_enable_metal_residency_set_override_restores_on_error(self):
    flags = litert_lm.ExperimentalFlags
    with self.assertRaises(ValueError):
      with model.gpu_enable_metal_residency_set_override(True):
        raise ValueError("engine creation failed")
    self.assertIsNone(flags.gpu_enable_metal_residency_set)


class ParseBackendWithConfigTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    config._clear_cache()

  @mock.patch.object(config, "get_model_config")
  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend_with_config(
      self, mock_model_default, mock_get_model_config
  ):
    mock_model_default.return_value = "cpu"
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    # Default mocks
    mock_get_model_config.return_value = config.ModelConfig()

    # 1. Should use backend from get_model_config
    mock_get_model_config.return_value = config.ModelConfig(backend="gpu")
    result = model.parse_backend(backend=None, model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.GPU)
    mock_get_model_config.assert_called_once_with("dummy_model_id")

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 2. Explicit backend overrides config
    mock_get_model_config.return_value = config.ModelConfig(backend="cpu")
    result = model.parse_backend(backend="gpu", model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.GPU)

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 3. Config-defined threads should be used if CLI threads is None
    mock_get_model_config.return_value = config.ModelConfig(
        backend="cpu", cpu_thread_count=4
    )
    result = model.parse_backend(backend=None, model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.CPU)
    self.assertEqual(result.thread_count, 4)

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 4. Explicit CLI threads overrides config threads
    mock_get_model_config.return_value = config.ModelConfig(
        backend="cpu", cpu_thread_count=4
    )
    result = model.parse_backend(
        backend=None, cpu_thread_count=8, model_obj=mock_model
    )
    self.assertIsInstance(result, litert_lm.Backend.CPU)
    self.assertEqual(result.thread_count, 8)

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 5. Config-defined gpu_decode_steps_per_sync should be used if CLI is None
    mock_get_model_config.return_value = config.ModelConfig(
        backend="gpu", gpu_decode_steps_per_sync=4
    )
    result = model.parse_backend(backend=None, model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.GPU)
    self.assertEqual(result.gpu_decode_steps_per_sync, 4)

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 6. Explicit CLI gpu_decode_steps_per_sync overrides config
    mock_get_model_config.return_value = config.ModelConfig(
        backend="gpu", gpu_decode_steps_per_sync=4
    )
    result = model.parse_backend(
        backend=None, gpu_decode_steps_per_sync=8, model_obj=mock_model
    )
    self.assertIsInstance(result, litert_lm.Backend.GPU)
    self.assertEqual(result.gpu_decode_steps_per_sync, 8)

    # Reset mocks
    mock_get_model_config.reset_mock()

    # 5. Config threads should be used with default backend
    mock_model_default.return_value = "cpu"
    mock_get_model_config.return_value = config.ModelConfig(cpu_thread_count=4)
    result = model.parse_backend(backend=None, model_obj=mock_model)
    self.assertIsInstance(result, litert_lm.Backend.CPU)
    self.assertEqual(result.thread_count, 4)

  @mock.patch.object(config, "get_model_config")
  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend_auxiliary_ignores_config(
      self, mock_model_default, mock_get_model_config
  ):
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    # Config has backend="gpu" and cpu_thread_count=4
    mock_get_model_config.return_value = config.ModelConfig(
        backend="gpu", cpu_thread_count=4
    )

    # When resolving vision backend (auxiliary):
    # It should IGNORE the config backend ("gpu") and threads (4),
    # and fall back to the model's default backend (which we mock as "cpu").
    mock_model_default.return_value = "cpu"
    result = model.parse_backend(
        backend=None,
        model_obj=mock_model,
        target_model_types={
            llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER
        },  # Auxiliary type
        label="vision",
    )
    self.assertIsInstance(result, litert_lm.Backend.CPU)
    # Thread count should be None (default), NOT 4 from config!
    self.assertIsNone(result.thread_count)

    # When resolving audio backend (auxiliary):
    # It should also IGNORE the config.
    mock_model_default.return_value = "cpu"
    result = model.parse_backend(
        backend=None,
        model_obj=mock_model,
        target_model_types={
            llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW
        },  # Auxiliary type
        label="audio",
    )
    self.assertIsInstance(result, litert_lm.Backend.CPU)
    self.assertIsNone(result.thread_count)

  @mock.patch.object(config, "get_model_config")
  @mock.patch.object(model, "model_default_backend")
  def test_parse_backend_auxiliary_uses_specific_config(
      self, mock_model_default, mock_get_model_config
  ):
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_path = "dummy_path"
    mock_model.model_id = "dummy_model_id"

    mock_get_model_config.return_value = config.ModelConfig(
        vision_backend="gpu", audio_backend="cpu"
    )

    mock_model_default.return_value = "cpu"
    vision_result = model.parse_backend(
        backend=None,
        model_obj=mock_model,
        target_model_types={
            llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER
        },
        label="vision",
    )
    self.assertIsInstance(vision_result, litert_lm.Backend.GPU)

    audio_result = model.parse_backend(
        backend=None,
        model_obj=mock_model,
        target_model_types={
            llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW
        },
        label="audio",
    )
    self.assertIsInstance(audio_result, litert_lm.Backend.CPU)

  def test_from_model_path(self):
    path = "/home/user/.litert-lm/models/gemma4--2b/model.litertlm"
    m1 = model.Model.from_model_path(path)
    self.assertEqual(m1.model_id, "gemma4/2b")
    self.assertEqual(m1.model_path, path)

  @parameterized.named_parameters(
      ("on", "on", litert_lm.SpeculativeDecodingMode.ON),
      ("off", "off", litert_lm.SpeculativeDecodingMode.OFF),
      ("adaptive", "adaptive", litert_lm.SpeculativeDecodingMode.ADAPTIVE),
  )
  def test_speculative_decoding_config_from_mode(self, mode, expected):
    self.assertEqual(
        model.speculative_decoding_config_from_mode(mode),
        litert_lm.SpeculativeDecodingConfig(mode=expected),
    )

  def test_speculative_decoding_config_from_mode_none(self):
    self.assertIsNone(model.speculative_decoding_config_from_mode(None))

  @mock.patch.object(config, "get_model_config")
  def test_resolve_config_option(self, mock_get_model_config):
    mock_model = mock.Mock(spec=model.Model)
    mock_model.model_id = "dummy_model_id"

    mock_get_model_config.return_value = config.ModelConfig(
        cache="memory",
        max_num_tokens=1024,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        seed=42,
        gpu_decode_steps_per_sync=4,
        speculative_decoding=True,
        thinking=True,
        thinking_budget=50,
    )

    # Explicit value provided by user
    self.assertEqual(
        model.resolve_config_option("disk", mock_model, "cache"), "disk"
    )

    # Fallback to config
    self.assertEqual(
        model.resolve_config_option(None, mock_model, "cache"), "memory"
    )
    self.assertEqual(
        model.resolve_config_option(None, mock_model, "max_num_tokens"), 1024
    )
    self.assertEqual(
        model.resolve_config_option(None, mock_model, "temperature"), 0.7
    )
    self.assertEqual(
        model.resolve_config_option(None, mock_model, "top_p"), 0.9
    )
    self.assertEqual(model.resolve_config_option(None, mock_model, "top_k"), 40)
    self.assertEqual(model.resolve_config_option(None, mock_model, "seed"), 42)
    self.assertEqual(
        model.resolve_config_option(
            None, mock_model, "gpu_decode_steps_per_sync"
        ),
        4,
    )
    self.assertTrue(
        model.resolve_config_option(None, mock_model, "speculative_decoding")
    )
    self.assertTrue(model.resolve_config_option(None, mock_model, "thinking"))
    self.assertEqual(
        model.resolve_config_option(None, mock_model, "thinking_budget"), 50
    )

    # Unset field returns None
    mock_get_model_config.return_value = config.ModelConfig()
    self.assertIsNone(model.resolve_config_option(None, mock_model, "cache"))

    path3 = "/home/user/.litert-lm/models/google--gemma3-1b-it/model.litertlm"
    m3 = model.Model.from_model_path(path3)
    self.assertEqual(m3.model_id, "google/gemma3-1b-it")
    self.assertEqual(m3.model_path, path3)

    m2 = model.Model.from_model_path("/custom/path/custom_model.litertlm")
    self.assertEqual(m2.model_id, "custom_model.litertlm")
    self.assertEqual(m2.model_path, "/custom/path/custom_model.litertlm")

  def test_from_model_reference_prefers_imported_model_over_local_directory(
      self,
  ):
    # Setup a mock imported model directory:
    # ~/.litert-lm/models/gemma4-26b/model.litertlm
    temp_dir = self.create_tempdir()
    mock_base = temp_dir.mkdir("models")
    model_dir = mock_base.mkdir("gemma4-26b")
    model_file = model_dir.create_file("model.litertlm")

    # Also create a directory named 'gemma4-26b' in current working directory
    temp_dir.mkdir("gemma4-26b")

    orig_cwd = os.getcwd()
    os.chdir(temp_dir.full_path)
    self.addCleanup(os.chdir, orig_cwd)

    with mock.patch.object(
        model,
        "get_converted_models_base_dir",
        return_value=mock_base.full_path,
    ):
      # Even if a local directory exists, from_model_reference should resolve
      # to the imported model.
      m = model.Model.from_model_reference("gemma4-26b")
      self.assertEqual(m.model_id, "gemma4-26b")
      self.assertEqual(m.model_path, model_file.full_path)
      self.assertTrue(m.exists())

  def test_from_model_reference_local_file(self):
    temp_dir = self.create_tempdir()
    file_path = temp_dir.create_file("my_model.litertlm")

    m = model.Model.from_model_reference(file_path.full_path)
    self.assertEqual(m.model_id, "my_model.litertlm")
    self.assertEqual(m.model_path, file_path.full_path)
    self.assertTrue(m.exists())

  def test_from_model_reference_directory_with_model(self):
    temp_dir = self.create_tempdir()
    dir_path = temp_dir.mkdir("exported_model")
    model_file = dir_path.create_file("model.litertlm")

    m = model.Model.from_model_reference(dir_path.full_path)
    self.assertEqual(m.model_id, "exported_model")
    self.assertEqual(m.model_path, model_file.full_path)
    self.assertTrue(m.exists())

  def test_from_model_reference_directory_without_model_falls_through(self):

    temp_dir = self.create_tempdir()
    mock_base = temp_dir.mkdir("models")
    # Directory in CWD without any .litertlm file
    temp_dir.mkdir("unimported_model")

    orig_cwd = os.getcwd()
    os.chdir(temp_dir.full_path)
    self.addCleanup(os.chdir, orig_cwd)

    with mock.patch.object(
        model,
        "get_converted_models_base_dir",
        return_value=mock_base.full_path,
    ):
      m = model.Model.from_model_reference("unimported_model")
      # Should fall through to Step 4 (imported_model) and point to standard
      # imported path, not the empty directory path.
      self.assertEqual(m.model_id, "unimported_model")
      expected_path = os.path.join(
          mock_base.full_path, "unimported_model", "model.litertlm"
      )
      self.assertEqual(m.model_path, expected_path)
      self.assertFalse(m.exists())


if __name__ == "__main__":
  absltest.main()
