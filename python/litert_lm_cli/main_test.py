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

"""Unit tests for the main litert-lm CLI."""

import contextlib
import os
import unittest.mock

from absl.testing import absltest
from click import testing
from prompt_toolkit import key_binding

import litert_lm
from litert_lm_cli import common
from litert_lm_cli import main
from litert_lm_cli.commands import benchmark as benchmark_cmd
from litert_lm_cli.commands import run as run_cmd

# The weight placement arguments `litert-lm pack` passes to the builder by
# default; the builder then applies its own defaults.
_DEFAULT_PACK_WEIGHT_KWARGS = {
    "weights_in_model_graph": None,
    "dedupe_shared_weights": None,
}


class MainTest(absltest.TestCase):

  def test_help_shorthand(self):
    runner = testing.CliRunner()
    result_help = runner.invoke(main.cli, ["--help"])
    result_h = runner.invoke(main.cli, ["-h"])
    self.assertEqual(result_help.exit_code, 0)
    self.assertEqual(result_h.exit_code, 0)
    self.assertEqual(result_help.output, result_h.output)

  def test_cache_dir_value_from_cache_mode(self):
    self.assertEqual(common.cache_dir_value_from_cache_mode("no"), ":nocache")
    self.assertEqual(
        common.cache_dir_value_from_cache_mode("memory"), ":memory"
    )
    self.assertEqual(common.cache_dir_value_from_cache_mode("disk"), "")
    with self.assertRaises(ValueError):
      common.cache_dir_value_from_cache_mode("invalid")

  def test_subcommand_help_shorthand(self):
    runner = testing.CliRunner()
    result_help = runner.invoke(main.cli, ["list", "--help"])
    result_h = runner.invoke(main.cli, ["list", "-h"])
    self.assertEqual(result_help.exit_code, 0)
    self.assertEqual(result_h.exit_code, 0)
    self.assertEqual(result_help.output, result_h.output)

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_piped_input(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    # Mocking stdin by providing input to the runner
    result = runner.invoke(
        main.cli, ["run", "my-model"], input="Hello from pipe\n"
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertEqual(kwargs["prompt"], "Hello from pipe")

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_prompt_and_piped_input(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    # Mocking stdin by providing input to the runner
    result = runner.invoke(
        main.cli,
        ["run", "my-model", "--prompt", "Prompt arg"],
        input="Hello from pipe\n",
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertEqual(kwargs["prompt"], "Prompt arg\n\nHello from pipe")

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_non_tty_no_input(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    # No input provided, isatty will be False in testing.CliRunner
    result = runner.invoke(main.cli, ["run", "my-model"])

    self.assertEqual(result.exit_code, 0)
    # Should return early and not start the interactive session
    mock_run_interactive.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_run_model_not_found(self, mock_from_model_ref):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = False
    mock_model.to_str.return_value = "some-org/some-model"
    mock_model.model_path = "/path/to/some-org--some-model/model.litertlm"

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli, ["run", "some-org/some-model", "--prompt", "hi"]
    )

    self.assertEqual(result.exit_code, 0)
    self.assertIn(
        "Could not find some-org/some-model locally in"
        " /path/to/some-org--some-model/model.litertlm.",
        result.output,
    )

  def test_create_keybindings(self):
    kb = run_cmd._create_keybindings()
    self.assertIsInstance(kb, key_binding.KeyBindings)
    # Check if expected keys are added.
    keys = [str(b.keys) for b in kb.bindings]
    # Check if enter (ControlM), c-j (ControlJ), esc+enter, c-c (ControlC).
    self.assertTrue(any("ControlM" in k and "Escape" not in k for k in keys))
    self.assertTrue(any("ControlJ" in k for k in keys))
    self.assertTrue(any("Escape" in k and "ControlM" in k for k in keys))
    self.assertTrue(any("ControlC" in k for k in keys))

  def test_run_sampling_flags(self):
    with unittest.mock.patch(
        "litert_lm_cli.model.Model.from_model_reference",
        autospec=True,
    ) as mock_from_model_ref, unittest.mock.patch(
        "litert_lm_cli.commands.run.run_interactive",
        autospec=True,
    ) as mock_run_interactive:
      mock_model = unittest.mock.MagicMock()
      mock_from_model_ref.return_value = mock_model
      mock_model.exists.return_value = True

      runner = testing.CliRunner()
      result = runner.invoke(
          main.cli,
          [
              "run",
              "my-model",
              "--prompt",
              "hi",
              "--top-k",
              "10",
              "--top-p",
              "0.9",
              "--temperature",
              "0.8",
              "--seed",
              "42",
          ],
      )

      self.assertEqual(result.exit_code, 0)
      mock_run_interactive.assert_called_once()
      kwargs = mock_run_interactive.call_args.kwargs
      self.assertEqual(kwargs["top_k"], 10)
      self.assertEqual(kwargs["top_p"], 0.9)
      self.assertEqual(kwargs["temperature"], 0.8)
      self.assertEqual(kwargs["seed"], 42)

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_activation_data_type_flag(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    for choice in ["fp32", "fp16", "int16", "int8"]:
      mock_run_interactive.reset_mock()
      runner = testing.CliRunner()
      result = runner.invoke(
          main.cli,
          [
              "run",
              "my-model",
              "--prompt",
              "hi",
              f"--activation-data-type={choice}",
          ],
      )

      self.assertEqual(result.exit_code, 0)
      mock_run_interactive.assert_called_once()
      kwargs = mock_run_interactive.call_args.kwargs
      self.assertEqual(
          kwargs["activation_data_type"],
          litert_lm.ActivationDataType.from_str(choice),
      )

  def test_run_activation_data_type_flag_invalid(self):
    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--prompt",
            "hi",
            "--activation-data-type=invalid",
        ],
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Invalid value for '--activation-data-type'", result.output)

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.benchmark.run_benchmark"
  )
  def test_benchmark_activation_data_type_flag(
      self, mock_run_benchmark, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    for choice in ["fp32", "fp16", "int16", "int8"]:
      mock_run_benchmark.reset_mock()
      runner = testing.CliRunner()
      result = runner.invoke(
          main.cli,
          [
              "benchmark",
              "my-model",
              f"--activation-data-type={choice}",
          ],
      )

      self.assertEqual(result.exit_code, 0)
      mock_run_benchmark.assert_called_once()
      kwargs = mock_run_benchmark.call_args.kwargs
      self.assertEqual(
          kwargs["activation_data_type"],
          litert_lm.ActivationDataType.from_str(choice),
      )

  def test_benchmark_activation_data_type_flag_invalid(self):
    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "benchmark",
            "my-model",
            "--activation-data-type=invalid",
        ],
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Invalid value for '--activation-data-type'", result.output)

  def _setup_mock_model(
      self,
      *,
      is_gpu_artisan: bool = True,
      model_path: str = "/path/to/my-model/model.litertlm",
  ) -> None:
    mock_from_model_ref = self.enter_context(
        unittest.mock.patch.object(
            run_cmd.model.Model, "from_model_reference", autospec=True
        )
    )
    mock_model = unittest.mock.create_autospec(
        run_cmd.model.Model,
        instance=True,
        model_id="my-model",
        model_path=model_path,
    )
    mock_model.exists.return_value = True
    mock_from_model_ref.return_value = mock_model
    self.enter_context(
        unittest.mock.patch.object(
            run_cmd.model,
            "is_gpu_artisan_model",
            autospec=True,
            return_value=is_gpu_artisan,
        )
    )
    self.addCleanup(common.config._clear_cache)  # pylint: disable=protected-access

  def test_run_gpu_artisan_flags_and_config_forwarding(self):
    self._setup_mock_model(is_gpu_artisan=True)
    mock_engine_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Engine", autospec=True)
    )
    mock_engine = mock_engine_cls.return_value
    mock_engine.__enter__.return_value = mock_engine
    residency_at_creation = []
    mock_engine_cls.side_effect = lambda *args, **kwargs: (
        residency_at_creation.append(
            litert_lm.ExperimentalFlags.gpu_enable_metal_residency_set
        ),
        unittest.mock.DEFAULT,
    )[1]

    cfg_json = (
        '{"models": {"my-model": {"head_chunked_attention_mib": 512,'
        ' "kv_cache_type": "INT8", "gpu_enable_metal_residency_set": true}}}'
    )
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("cfg.json", "w", encoding="utf-8") as f:
        f.write(cfg_json)

      for (
          extra_flags,
          expected_mib,
          expected_kv_cache_type,
          expected_residency_set,
      ) in (
          ([], 512, litert_lm.KvCacheType.INT8, True),
          (
              [
                  "--head-chunked-attention-mib=0",
                  "--kv-cache-type=DEFAULT",
                  "--gpu-enable-metal-residency-set=false",
              ],
              0,
              litert_lm.KvCacheType.DEFAULT,
              False,
          ),
      ):
        with self.subTest(extra_flags=extra_flags):
          mock_engine_cls.reset_mock()
          residency_at_creation.clear()
          common.config._clear_cache()  # pylint: disable=protected-access
          args = [
              "run",
              "my-model",
              "--config=cfg.json",
              "--backend=gpu",
              "--prompt=hi",
              *extra_flags,
          ]
          result = runner.invoke(main.cli, args)
          self.assertEqual(result.exit_code, 0, result.output)
          self.assertNotIn(
              "INT8 KV cache is not supported for this model", result.output
          )
          mock_engine_cls.assert_called_once()
          engine_kwargs = mock_engine_cls.call_args.kwargs
          self.assertEqual(
              engine_kwargs["head_chunked_attention_mib"], expected_mib
          )
          self.assertEqual(
              engine_kwargs["kv_cache_type"], expected_kv_cache_type
          )
          # The flag is set only while the Engine is created.
          self.assertEqual(residency_at_creation, [expected_residency_set])
          self.assertIsNone(
              litert_lm.ExperimentalFlags.gpu_enable_metal_residency_set
          )

  def test_run_and_benchmark_cache_dir(self):
    model_path = self.create_tempfile("model.litertlm", content="m").full_path
    model_dir = os.path.dirname(model_path)
    self._setup_mock_model(model_path=model_path)
    mock_engine_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Engine", autospec=True)
    )
    mock_engine = mock_engine_cls.return_value
    mock_engine.__enter__.return_value = mock_engine
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    mock_benchmark = mock_benchmark_cls.return_value
    mock_benchmark.__enter__.return_value = mock_benchmark
    mock_benchmark.run.return_value = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.1,
        time_to_first_token_in_second=0.05,
        last_prefill_token_count=10,
        last_prefill_tokens_per_second=100.0,
        last_decode_token_count=10,
        last_decode_tokens_per_second=50.0,
    )

    runner = testing.CliRunner()
    for cache_flags, expected_cache_dir in (
        ([], model_dir),
        (["--cache=disk"], model_dir),
        (["--cache=no"], ":nocache"),
    ):
      with self.subTest(cache_flags=cache_flags):
        mock_engine_cls.reset_mock()
        result = runner.invoke(
            main.cli, ["run", "my-model", "--prompt=hi", *cache_flags]
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_engine_cls.call_args.kwargs["cache_dir"], expected_cache_dir
        )

        mock_benchmark_cls.reset_mock()
        result = runner.invoke(
            main.cli, ["benchmark", "my-model", "--skip-warmup", *cache_flags]
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_benchmark_cls.call_args.kwargs["cache_dir"],
            expected_cache_dir,
        )

  def test_android_cache_dir_is_not_a_host_path(self):
    self._setup_mock_model(
        model_path=self.create_tempfile("model.litertlm", content="m").full_path
    )
    model_obj = run_cmd.model.Model.from_model_reference("my-model")
    for cmd, module_name, class_name, run_on_android in (
        (
            run_cmd,
            "adb_engine",
            "AdbEngine",
            lambda: run_cmd.run_interactive(
                model_obj, is_android=True, prompt="hi"
            ),
        ),
        (
            benchmark_cmd,
            "adb_benchmark",
            "AdbBenchmark",
            lambda: benchmark_cmd.run_benchmark(model_obj, is_android=True),
        ),
    ):
      with self.subTest(class_name=class_name):
        self.enter_context(unittest.mock.patch.object(cmd, "_HAS_ADB", True))
        mock_module = self.enter_context(
            unittest.mock.patch.object(cmd, module_name, create=True)
        )
        adb_class = getattr(mock_module, class_name)
        # Only the constructor arguments matter here, so stop right after it.
        adb_class.side_effect = RuntimeError("stop")
        with contextlib.suppress(RuntimeError):
          run_on_android()
        adb_class.assert_called_once()
        self.assertEqual(adb_class.call_args.kwargs["cache_dir"], "")

  def test_benchmark_gpu_artisan_flags_and_config_forwarding(self):
    self._setup_mock_model(is_gpu_artisan=True)
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    mock_benchmark = mock_benchmark_cls.return_value
    mock_benchmark.__enter__.return_value = mock_benchmark
    mock_benchmark.run.return_value = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.1,
        time_to_first_token_in_second=0.05,
        last_prefill_token_count=10,
        last_prefill_tokens_per_second=100.0,
        last_decode_token_count=10,
        last_decode_tokens_per_second=50.0,
    )
    residency_at_creation = []
    mock_benchmark_cls.side_effect = lambda *args, **kwargs: (
        residency_at_creation.append(
            litert_lm.ExperimentalFlags.gpu_enable_metal_residency_set
        ),
        unittest.mock.DEFAULT,
    )[1]

    cfg_json = (
        '{"models": {"my-model": {"head_chunked_attention_mib": 256,'
        ' "kv_cache_type": "INT8", "gpu_enable_metal_residency_set": true}}}'
    )
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("cfg.json", "w", encoding="utf-8") as f:
        f.write(cfg_json)

      for (
          extra_flags,
          expected_mib,
          expected_kv_cache_type,
          expected_residency_set,
      ) in (
          ([], 256, litert_lm.KvCacheType.INT8, True),
          (
              [
                  "--head-chunked-attention-mib=-1",
                  "--kv-cache-type=default",
                  "--gpu-enable-metal-residency-set=false",
              ],
              -1,
              litert_lm.KvCacheType.DEFAULT,
              False,
          ),
      ):
        with self.subTest(extra_flags=extra_flags):
          mock_benchmark_cls.reset_mock()
          residency_at_creation.clear()
          common.config._clear_cache()  # pylint: disable=protected-access
          args = [
              "benchmark",
              "my-model",
              "--config=cfg.json",
              "--backend=gpu",
              "--skip-warmup",
              *extra_flags,
          ]
          result = runner.invoke(main.cli, args)
          self.assertEqual(result.exit_code, 0, result.output)
          self.assertNotIn(
              "INT8 KV cache is not supported for this model", result.output
          )
          mock_benchmark_cls.assert_called_once()
          benchmark_kwargs = mock_benchmark_cls.call_args.kwargs
          self.assertEqual(
              benchmark_kwargs["head_chunked_attention_mib"], expected_mib
          )
          self.assertEqual(
              benchmark_kwargs["kv_cache_type"], expected_kv_cache_type
          )
          # The flag is set only while the Benchmark is created.
          self.assertEqual(residency_at_creation, [expected_residency_set])
          self.assertIsNone(
              litert_lm.ExperimentalFlags.gpu_enable_metal_residency_set
          )

  def test_kv_cache_type_int8_warns_and_continues_on_non_artisan_model(self):
    self._setup_mock_model(is_gpu_artisan=False)
    mock_engine_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Engine", autospec=True)
    )
    mock_engine = mock_engine_cls.return_value
    mock_engine.__enter__.return_value = mock_engine

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--backend=gpu",
            "--kv-cache-type=INT8",
            "--prompt=hi",
        ],
    )
    self.assertEqual(result.exit_code, 0, result.output)
    self.assertIn(
        "Warning: INT8 KV cache is not supported for this model; continuing"
        " with default KV cache.",
        result.output,
    )
    mock_engine_cls.assert_called_once()
    self.assertEqual(
        mock_engine_cls.call_args.kwargs["kv_cache_type"],
        litert_lm.KvCacheType.DEFAULT,
    )

  def test_gpu_artisan_flags_invalid_values(self):
    runner = testing.CliRunner()
    for subcmd in ("run", "benchmark"):
      result_mib = runner.invoke(
          main.cli,
          [subcmd, "my-model", "--head-chunked-attention-mib", "not_an_int"],
      )
      self.assertNotEqual(result_mib.exit_code, 0)
      self.assertIn(
          "Invalid value for '--head-chunked-attention-mib'", result_mib.output
      )

      result_kv = runner.invoke(
          main.cli,
          [subcmd, "my-model", "--kv-cache-type=maybe"],
      )
      self.assertNotEqual(result_kv.exit_code, 0)
      self.assertIn("Invalid value for '--kv-cache-type'", result_kv.output)

  def test_run_thinking_budget_flag(self):
    with unittest.mock.patch(
        "litert_lm_cli.model.Model.from_model_reference",
        autospec=True,
    ) as mock_from_model_ref, unittest.mock.patch(
        "litert_lm_cli.commands.run.run_interactive",
        autospec=True,
    ) as mock_run_interactive:
      mock_model = unittest.mock.MagicMock()
      mock_from_model_ref.return_value = mock_model
      mock_model.exists.return_value = True

      runner = testing.CliRunner()
      result = runner.invoke(
          main.cli,
          [
              "run",
              "my-model",
              "--prompt",
              "hi",
              "--thinking-budget",
              "10",
          ],
      )

      self.assertEqual(result.exit_code, 0)
      mock_run_interactive.assert_called_once()
      kwargs = mock_run_interactive.call_args.kwargs
      self.assertEqual(kwargs["thinking_budget"], 10)

  def test_run_no_template_flag(self):
    runner = testing.CliRunner()
    # Test that --no-template is a valid option for the run command.
    # We use --help to avoid actually running the model.
    result = runner.invoke(main.cli, ["run", "--help"])
    self.assertEqual(result.exit_code, 0)
    self.assertIn("--no-template", result.output)

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_vision_and_audio_backends(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--vision-backend",
            "gpu",
            "--audio-backend",
            "cpu",
            "--prompt",
            "Hi",
        ],
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertEqual(kwargs["vision_backend"], "gpu")
    self.assertEqual(kwargs["audio_backend"], "cpu")

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_default_backends(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--prompt",
            "Hi",
        ],
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertIsNone(kwargs["vision_backend"])
    self.assertIsNone(kwargs["audio_backend"])

  @unittest.mock.patch("os.path.expanduser")
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_attachments(
      self, mock_run_interactive, mock_from_model_ref, mock_expanduser
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    # Mock expanduser to return the path as is, or a fake expanded path
    mock_expanduser.side_effect = lambda x: x.replace("~", "/home/user")

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      # We need to make sure the "expanded" path exists for the check in main.py
      # Since we are in an isolated filesystem, we'll just use simple names
      with open("image.jpg", "w") as f:
        f.write("image content")

      # For tilde expansion test, we mock os.path.exists as well if needed,
      # or just use paths that will exist.
      with unittest.mock.patch("os.path.exists", return_value=True):
        result = runner.invoke(
            main.cli,
            [
                "run",
                "my-model",
                "--vision-backend",
                "gpu",
                "--audio-backend",
                "cpu",
                "--attachment",
                "~/audio.wav",
                "--attachment",
                "image.jpg",
                "--prompt",
                "Hi",
            ],
        )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertEqual(kwargs["vision_backend"], "gpu")
    self.assertEqual(kwargs["audio_backend"], "cpu")
    self.assertEqual(
        kwargs["attachments"], ("/home/user/audio.wav", "image.jpg")
    )

  @unittest.mock.patch("os.path.exists", return_value=True)
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_audio_attachment_default_backend(
      self, mock_run_interactive, mock_from_model_ref, mock_exists
  ):
    del mock_exists  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--attachment",
            "audio.wav",
            "--prompt",
            "Hi",
        ],
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertIsNone(kwargs["audio_backend"])
    self.assertIsNone(kwargs["vision_backend"])

  @unittest.mock.patch("os.path.exists", return_value=True)
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_image_attachment_default_backend(
      self, mock_run_interactive, mock_from_model_ref, mock_exists
  ):
    del mock_exists  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--attachment",
            "image.jpg",
            "--prompt",
            "Hi",
        ],
    )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertIsNone(kwargs["audio_backend"])
    self.assertIsNone(kwargs["vision_backend"])

  @unittest.mock.patch("os.path.exists", return_value=True)
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_unsupported_attachment_type(
      self, mock_run_interactive, mock_from_model_ref, mock_exists
  ):
    del mock_exists  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--attachment",
            "test.txt",
            "--prompt",
            "Hi",
        ],
    )

    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Unsupported attachment type", result.output)
    mock_run_interactive.assert_not_called()

  @unittest.mock.patch("os.path.exists", return_value=False)
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_non_existent_attachment(
      self, mock_run_interactive, mock_from_model_ref, mock_exists
  ):
    del mock_exists  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--attachment",
            "ghost.jpg",
            "--prompt",
            "Hi",
        ],
    )

    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("File 'ghost.jpg' does not exist.", result.output)
    mock_run_interactive.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_attachments_and_no_template(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "run",
            "my-model",
            "--attachment",
            "image.jpg",
            "--no-template",
            "--prompt",
            "Hi",
        ],
    )

    self.assertEqual(result.exit_code, 0)
    self.assertIn(
        "Error: Attachments are not supported with --no-template.",
        result.output,
    )
    mock_run_interactive.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_chat_template_and_no_template_conflict(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("tmpl.jinja", "w") as f:
        f.write("custom tmpl")
      result = runner.invoke(
          main.cli,
          [
              "run",
              "my-model",
              "--chat-template",
              "tmpl.jinja",
              "--no-template",
              "--prompt",
              "Hi",
          ],
      )

    self.assertEqual(result.exit_code, 0)
    self.assertIn(
        "Error: --chat-template is not supported with --no-template.",
        result.output,
    )
    mock_run_interactive.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  @unittest.mock.patch(
      "litert_lm_cli.commands.run.run_interactive"
  )
  def test_run_with_chat_template_file(
      self, mock_run_interactive, mock_from_model_ref
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("tmpl.jinja", "w") as f:
        f.write("my jinja template")
      result = runner.invoke(
          main.cli,
          [
              "run",
              "my-model",
              "--chat-template",
              "tmpl.jinja",
              "--prompt",
              "Hi",
          ],
      )

    self.assertEqual(result.exit_code, 0)
    mock_run_interactive.assert_called_once()
    kwargs = mock_run_interactive.call_args.kwargs
    self.assertEqual(kwargs["chat_template"], "my jinja template")

  @unittest.mock.patch(
      "litert_lm_cli.commands.list.os.stat"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.get_all_models"
  )
  def test_list_models(self, mock_get_all_models, mock_stat):
    mock_model1 = unittest.mock.MagicMock()
    mock_model1.model_id = "gemma3-1b"
    mock_model1.model_path = "/path/to/gemma3-1b/model.litertlm"

    mock_model2 = unittest.mock.MagicMock()
    mock_model2.model_id = "custom-model"
    mock_model2.model_path = "/path/to/custom-model/model.litertlm"

    mock_get_all_models.return_value = [mock_model1, mock_model2]

    mock_stat_result = unittest.mock.MagicMock()
    mock_stat_result.st_size = 1024 * 1024 * 500  # 500 MB
    mock_stat_result.st_mtime = 1741212053  # 2026-03-05 17:00:53
    mock_stat.return_value = mock_stat_result

    runner = testing.CliRunner()
    result = runner.invoke(main.cli, ["list"])

    self.assertEqual(result.exit_code, 0)
    self.assertIn("gemma3-1b", result.output)
    self.assertIn("500.0 MB", result.output)
    self.assertIn("custom-model", result.output)
    self.assertNotIn("Unknown", result.output)

  def test_run_invalid_cpu_thread_count(self):
    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        ["run", "my-model", "--cpu-thread-count", "0"],
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn(
        "Invalid value for '--cpu-thread-count': 0 is not in the range x>=1.",
        result.output,
    )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_with_output_dir(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"
    mock_builder_unpack.return_value = "/path/to/unpacked/model.toml"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(
          main.cli, ["unpack", "my-model", "--output-dir", "unpacked"]
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once_with(
          "/path/to/my-model/model.litertlm", "unpacked"
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_with_chat_template(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"
    mock_builder_unpack.return_value = "/path/to/unpacked/model.toml"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(
          main.cli,
          [
              "unpack",
              "my-model",
              "--output-dir",
              "unpacked",
              "--chat-template",
              "out.jinja",
          ],
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once_with(
          "/path/to/my-model/model.litertlm",
          "unpacked",
          jinja_prompt_template_path="out.jinja",
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_with_file_output_dir_fails(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("existing_file", "w") as f:
        f.write("dummy")
      result = runner.invoke(
          main.cli, ["unpack", "my-model", "--output-dir", "existing_file"]
      )
      self.assertEqual(result.exit_code, 2)
      self.assertIn(
          "Directory 'existing_file' is a file.",
          result.output,
      )
      mock_builder_unpack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_default_dir(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"
    mock_builder_unpack.return_value = "my-model.litertlm.unpacked/model.toml"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      # Create a dummy source file to simulate unpacking a local .litertlm file
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      result = runner.invoke(main.cli, ["unpack", "my-model.litertlm"])
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once_with(
          "/path/to/my-model/model.litertlm", "./my-model"
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_default_dir_conflict_fails(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("my-model", "w") as f:
        f.write("existing file")
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      result = runner.invoke(main.cli, ["unpack", "my-model.litertlm"])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(
          "Error: Cannot unpack into './my-model' because it conflicts with an"
          " existing file",
          result.output,
      )
      mock_builder_unpack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_default_dir_in_subfolder(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      os.makedirs("sub/dir", exist_ok=True)
      with open("sub/dir/model.litertlm", "w") as f:
        f.write("dummy")
      result = runner.invoke(main.cli, ["unpack", "sub/dir/model.litertlm"])
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once_with(
          "/path/to/my-model/model.litertlm", "sub/dir/model"
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_model_id_requires_output_dir(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(main.cli, ["unpack", "my-model"])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(
          "Error: --output-dir is required when unpacking a model ID.",
          result.output,
      )
      mock_builder_unpack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_command_expands_user(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"
    mock_builder_unpack.return_value = "/path/to/unpacked/model.toml"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(
          main.cli, ["unpack", "my-model", "--output-dir", "~/unpacked"]
      )
      self.assertEqual(result.exit_code, 0)
      expected_dir = os.path.expanduser("~/unpacked")
      mock_builder_unpack.assert_called_once_with(
          "/path/to/my-model/model.litertlm", expected_dir
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      result = runner.invoke(
          main.cli,
          ["pack", ".", "--output", "out.litertlm"],
      )
      self.assertEqual(result.exit_code, 0)
      expected_config = os.path.join(".", "model.toml")
      expected_out = os.path.abspath("out.litertlm")
      mock_builder_pack.assert_called_once_with(
          expected_config,
          expected_out,
          jinja_prompt_template_path=None,
          **_DEFAULT_PACK_WEIGHT_KWARGS,
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_chat_template(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      with open("template.jinja", "w") as f:
        f.write("custom jinja")
      result = runner.invoke(
          main.cli,
          [
              "pack",
              ".",
              "--output",
              "out.litertlm",
              "--chat-template",
              "template.jinja",
          ],
      )
      self.assertEqual(result.exit_code, 0)
      expected_config = os.path.join(".", "model.toml")
      expected_out = os.path.abspath("out.litertlm")
      expected_jinja = "template.jinja"
      mock_builder_pack.assert_called_once_with(
          expected_config,
          expected_out,
          jinja_prompt_template_path=expected_jinja,
          **_DEFAULT_PACK_WEIGHT_KWARGS,
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_default_output(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      result = runner.invoke(main.cli, ["pack"])
      self.assertEqual(result.exit_code, 0)
      expected_config = "model.toml"
      expected_out = os.path.abspath("output.litertlm")
      mock_builder_pack.assert_called_once_with(
          expected_config,
          expected_out,
          jinja_prompt_template_path=None,
          **_DEFAULT_PACK_WEIGHT_KWARGS,
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_directory_fails(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      os.makedirs("my_dir", exist_ok=True)
      result = runner.invoke(main.cli, ["pack", "my_dir"])
      self.assertEqual(result.exit_code, 0)
      self.assertIn("Error: TOML configuration file not found", result.output)
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_default_config_not_found(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(main.cli, ["pack"])
      self.assertEqual(result.exit_code, 2)
      self.assertIn(
          "Path 'model.toml' does not exist.",
          result.output,
      )
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_directory(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      os.makedirs("my-model", exist_ok=True)
      with open("my-model/model.toml", "w") as f:
        f.write("dummy")
      result = runner.invoke(main.cli, ["pack", "my-model"])
      self.assertEqual(result.exit_code, 0)
      expected_config = os.path.join("my-model", "model.toml")
      expected_out = os.path.abspath("my-model.litertlm")
      mock_builder_pack.assert_called_once_with(
          expected_config,
          expected_out,
          jinja_prompt_template_path=None,
          **_DEFAULT_PACK_WEIGHT_KWARGS,
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_current_directory(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      os.makedirs("my-model", exist_ok=True)
      with open("my-model/model.toml", "w") as f:
        f.write("dummy")
      # Change working directory to inside my-model
      original_cwd = os.getcwd()
      try:
        os.chdir("my-model")
        result = runner.invoke(main.cli, ["pack", "."])
        self.assertEqual(result.exit_code, 0)
        expected_config = os.path.join(".", "model.toml")
        expected_out = os.path.abspath(os.path.join("..", "my-model.litertlm"))
        mock_builder_pack.assert_called_once_with(
            expected_config,
            expected_out,
            jinja_prompt_template_path=None,
            **_DEFAULT_PACK_WEIGHT_KWARGS,
        )
      finally:
        os.chdir(original_cwd)

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_config_file_succeeds(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("test-model.toml", "w") as f:
        f.write("dummy")
      result = runner.invoke(main.cli, ["pack", "test-model.toml"])
      self.assertEqual(result.exit_code, 0)
      expected_out = os.path.abspath("output.litertlm")
      mock_builder_pack.assert_called_once_with(
          "test-model.toml",
          expected_out,
          jinja_prompt_template_path=None,
          **_DEFAULT_PACK_WEIGHT_KWARGS,
      )

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_non_existent_path_fails(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      result = runner.invoke(main.cli, ["pack", "invalid_path"])
      self.assertEqual(result.exit_code, 2)
      self.assertIn("Path 'invalid_path' does not exist.", result.output)
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_with_directory_output_fails(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      os.makedirs("output_dir", exist_ok=True)
      result = runner.invoke(main.cli, ["pack", "--output", "output_dir"])
      self.assertEqual(result.exit_code, 2)
      self.assertIn(
          "File 'output_dir' is a directory.",
          result.output,
      )
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_default_output_conflict_with_directory_fails(
      self, mock_builder_pack
  ):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      os.makedirs("output.litertlm", exist_ok=True)
      result = runner.invoke(main.cli, ["pack"])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(
          "is a directory. The output path must be a file.",
          result.output,
      )
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_existing_output_non_interactive_fails(self, mock_builder_pack):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      with open("out.litertlm", "w") as f:
        f.write("existing")
      result = runner.invoke(
          main.cli, ["pack", ".", "--output", "out.litertlm"]
      )
      self.assertEqual(result.exit_code, 0)
      self.assertIn(
          "already exists. Please use a different --output", result.output
      )
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_existing_output_with_allow_overwrite_succeeds(
      self, mock_builder_pack
  ):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      with open("out.litertlm", "w") as f:
        f.write("existing")
      result = runner.invoke(
          main.cli,
          ["pack", ".", "--output", "out.litertlm", "--allow-overwrite"],
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_pack.assert_called_once()

  @unittest.mock.patch(
      "litert_lm_cli.commands.pack._is_interactive",
      return_value=True,
  )
  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_existing_output_interactive_confirm(
      self, mock_builder_pack, mock_is_interactive
  ):
    del mock_is_interactive  # unused
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      with open("out.litertlm", "w") as f:
        f.write("existing")
      result = runner.invoke(
          main.cli,
          ["pack", ".", "--output", "out.litertlm"],
          input="y\n",
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_pack.assert_called_once()

  @unittest.mock.patch(
      "litert_lm_cli.commands.pack._is_interactive",
      return_value=True,
  )
  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_existing_output_interactive_abort(
      self, mock_builder_pack, mock_is_interactive
  ):
    del mock_is_interactive  # unused
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write('[[section]]\nsection_type = "TFLiteModel"')
      with open("out.litertlm", "w") as f:
        f.write("existing")
      result = runner.invoke(
          main.cli,
          ["pack", ".", "--output", "out.litertlm"],
          input="n\n",
      )
      self.assertEqual(result.exit_code, 0)
      self.assertIn("Aborted.", result.output)
      mock_builder_pack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_existing_output_dir_non_interactive_fails(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      os.makedirs("my-model", exist_ok=True)
      result = runner.invoke(main.cli, ["unpack", "my-model.litertlm"])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(
          "already exists. Please use a different --output-dir", result.output
      )
      mock_builder_unpack.assert_not_called()

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_existing_output_dir_with_allow_overwrite_succeeds(
      self, mock_from_model_ref, mock_builder_unpack
  ):
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      os.makedirs("my-model", exist_ok=True)
      result = runner.invoke(
          main.cli, ["unpack", "my-model.litertlm", "--allow-overwrite"]
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once()

  @unittest.mock.patch(
      "litert_lm_cli.commands.unpack._is_interactive",
      return_value=True,
  )
  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_existing_output_dir_interactive_confirm(
      self, mock_from_model_ref, mock_builder_unpack, mock_is_interactive
  ):
    del mock_is_interactive  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      os.makedirs("my-model", exist_ok=True)
      result = runner.invoke(
          main.cli, ["unpack", "my-model.litertlm"], input="y\n"
      )
      self.assertEqual(result.exit_code, 0)
      mock_builder_unpack.assert_called_once()

  @unittest.mock.patch(
      "litert_lm_cli.commands.unpack._is_interactive",
      return_value=True,
  )
  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.unpack"
  )
  @unittest.mock.patch(
      "litert_lm_cli.model.Model.from_model_reference"
  )
  def test_unpack_existing_output_dir_interactive_abort(
      self, mock_from_model_ref, mock_builder_unpack, mock_is_interactive
  ):
    del mock_is_interactive  # unused
    mock_model = unittest.mock.MagicMock()
    mock_from_model_ref.return_value = mock_model
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/my-model/model.litertlm"

    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("my-model.litertlm", "w") as f:
        f.write("dummy")
      os.makedirs("my-model", exist_ok=True)
      result = runner.invoke(
          main.cli, ["unpack", "my-model.litertlm"], input="n\n"
      )
      self.assertEqual(result.exit_code, 0)
      self.assertIn("Aborted.", result.output)
      mock_builder_unpack.assert_not_called()

  def test_registered_commands(self):
    expected_commands = {
        "serve",
        "convert",
        "list",
        "import",
        "describe",
        "delete",
        "rename",
        "benchmark",
        "run",
        "pack",
        "unpack",
    }
    self.assertContainsSubset(expected_commands, set(main.cli.commands.keys()))

  def _invoke_pack(self, *flags):
    """Runs `litert-lm pack` on a placeholder TOML file and returns the result."""
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write("")
      result = runner.invoke(
          main.cli, ["pack", "model.toml", "--output", "out.litertlm", *flags]
      )
      self.assertEqual(result.exit_code, 0, result.output)
      return result

  @unittest.mock.patch(
      "litert_lm_builder.litertlm_builder.pack"
  )
  def test_pack_command_default_weight_placement(self, mock_builder_pack):
    self._invoke_pack()

    mock_builder_pack.assert_called_once_with(
        "model.toml",
        unittest.mock.ANY,
        jinja_prompt_template_path=None,
        **_DEFAULT_PACK_WEIGHT_KWARGS,
    )

  def test_pack_command_forwards_weight_placement(self):
    for flags, expected in [
        (("--weights-in-model-graph=false",), (False, None)),
        (("--weights-in-model-graph",), (True, None)),
        (
            ("--weights-in-model-graph=false", "--dedupe-shared-weights=false"),
            (False, False),
        ),
        (("--dedupe-shared-weights",), (None, True)),
    ]:
      with self.subTest(flags=flags), unittest.mock.patch(
          "litert_lm_builder.litertlm_builder.pack"
      ) as mock_builder_pack:
        self._invoke_pack(*flags)

        _, kwargs = mock_builder_pack.call_args
        self.assertEqual(
            (kwargs["weights_in_model_graph"], kwargs["dedupe_shared_weights"]),
            expected,
        )

  def test_pack_command_dedupe_requires_weights_outside_model_graph(self):
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("model.toml", "w") as f:
        f.write("")
      result = runner.invoke(
          main.cli,
          [
              "pack",
              "model.toml",
              "--output",
              "out.litertlm",
              "--weights-in-model-graph",
              "--dedupe-shared-weights",
          ],
      )

    self.assertIn("weights_in_model_graph=False", result.output)

  def test_benchmark_rejects_speculative_decoding_with_fixed_tokens(self):
    self._setup_mock_model()
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    runner = testing.CliRunner()
    for extra_args in (
        ["--speculative-decoding", "on"],
        ["--speculative-decoding", "adaptive"],
        ["--speculative-decoding", "on", "-p", "16", "-d", "0"],
        ["--speculative-decoding", "on", "-p", "0", "-d", "128"],
        ["--speculative-decoding", "true", "-p", "16", "-d", "128"],
    ):
      with self.subTest(extra_args=extra_args):
        result = runner.invoke(main.cli, ["benchmark", "my-model", *extra_args])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("-p 0 -d 0 --prompt", result.output)
        mock_benchmark_cls.assert_not_called()

  def test_benchmark_rejects_config_speculative_decoding_with_fixed_tokens(
      self,
  ):
    self._setup_mock_model()
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    runner = testing.CliRunner()
    with runner.isolated_filesystem():
      with open("cfg.json", "w", encoding="utf-8") as f:
        f.write('{"models": {"my-model": {"speculative_decoding": "on"}}}')
      common.config._clear_cache()  # pylint: disable=protected-access
      result = runner.invoke(
          main.cli, ["benchmark", "my-model", "--config=cfg.json"]
      )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("-p 0 -d 0 --prompt", result.output)
    mock_benchmark_cls.assert_not_called()

  def test_benchmark_allows_speculative_decoding_with_real_prompt(self):
    self._setup_mock_model()
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    mock_benchmark = mock_benchmark_cls.return_value
    mock_benchmark.__enter__.return_value = mock_benchmark
    mock_benchmark.run.return_value = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.1,
        time_to_first_token_in_second=0.05,
        last_prefill_token_count=10,
        last_prefill_tokens_per_second=100.0,
        last_decode_token_count=20,
        last_decode_tokens_per_second=50.0,
    )

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "benchmark",
            "my-model",
            "--speculative-decoding",
            "on",
            "-p",
            "0",
            "-d",
            "0",
            "--prompt",
            "Write merge sort in Python",
            "--skip-warmup",
        ],
    )
    self.assertEqual(result.exit_code, 0, result.output)
    mock_benchmark_cls.assert_called_once()
    kwargs = mock_benchmark_cls.call_args.kwargs
    self.assertEqual(kwargs["prefill_tokens"], 0)
    self.assertEqual(kwargs["decode_tokens"], 0)
    self.assertEqual(kwargs["prompt"], "Write merge sort in Python")
    self.assertEqual(
        kwargs["speculative_decoding_config"],
        litert_lm.SpeculativeDecodingConfig(
            mode=litert_lm.SpeculativeDecodingMode.ON
        ),
    )

  def test_benchmark_allows_speculative_decoding_off_with_fixed_tokens(self):
    self._setup_mock_model()
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    mock_benchmark = mock_benchmark_cls.return_value
    mock_benchmark.__enter__.return_value = mock_benchmark
    mock_benchmark.run.return_value = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.1,
        time_to_first_token_in_second=0.05,
        last_prefill_token_count=16,
        last_prefill_tokens_per_second=100.0,
        last_decode_token_count=128,
        last_decode_tokens_per_second=50.0,
    )

    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        [
            "benchmark",
            "my-model",
            "--speculative-decoding",
            "off",
            "-p",
            "16",
            "-d",
            "128",
            "--skip-warmup",
        ],
    )
    self.assertEqual(result.exit_code, 0, result.output)
    mock_benchmark_cls.assert_called_once()

  def test_benchmark_rejects_prompt_with_android(self):
    runner = testing.CliRunner()
    result = runner.invoke(
        main.cli,
        ["benchmark", "my-model", "--android", "--prompt", "hello"],
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("--prompt is not supported with --android", result.output)

  def test_benchmark_reports_init_to_first_token_with_and_without_warmup(self):
    self._setup_mock_model()
    mock_benchmark_cls = self.enter_context(
        unittest.mock.patch.object(litert_lm, "Benchmark", autospec=True)
    )
    mock_benchmark = mock_benchmark_cls.return_value
    mock_benchmark.__enter__.return_value = mock_benchmark

    warmup_info = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.25,
        time_to_first_token_in_second=0.1,
        last_prefill_token_count=16,
        last_prefill_tokens_per_second=100.0,
        last_decode_token_count=16,
        last_decode_tokens_per_second=50.0,
        init_to_first_token_time_in_second=0.4321,
    )
    steady_info = litert_lm.interfaces.BenchmarkInfo(
        init_time_in_second=0.25,
        time_to_first_token_in_second=0.05,
        last_prefill_token_count=16,
        last_prefill_tokens_per_second=200.0,
        last_decode_token_count=16,
        last_decode_tokens_per_second=60.0,
        init_to_first_token_time_in_second=0.0,
    )

    runner = testing.CliRunner()

    # With warmup enabled (default), Init to first token comes from warmup_info.
    mock_benchmark.run.side_effect = [warmup_info, steady_info]
    result = runner.invoke(main.cli, ["benchmark", "my-model"])
    self.assertEqual(result.exit_code, 0, result.output)
    self.assertIn("Init to first token:  0.4321 s", result.output)

    # With --skip-warmup, Init to first token comes from the first measured run.
    mock_benchmark.run.side_effect = [warmup_info]
    result = runner.invoke(
        main.cli, ["benchmark", "my-model", "--skip-warmup"]
    )
    self.assertEqual(result.exit_code, 0, result.output)
    self.assertIn("Init to first token:  0.4321 s", result.output)


if __name__ == "__main__":
  absltest.main()
