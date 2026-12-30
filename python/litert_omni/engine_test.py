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

"""End-to-end hermetic tests for the LiteRT-Omni Python API."""

import array
import ctypes
import os
import pathlib
import struct
import sys
import types
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from google.protobuf import any_pb2
import litert_omni
from litert_omni import _ffi
from runtime.proto import any2any_metadata_pb2
from runtime.proto import any2any_model_type_pb2
from runtime.proto import any2any_session_config_pb2
from runtime.proto import image_gen_model_type_pb2
from runtime.proto import speech2text_metadata_pb2
from runtime.proto import speech2text_model_type_pb2
from runtime.proto import speech2text_session_config_pb2
from runtime.proto import text2image_metadata_pb2
from runtime.proto import text2image_session_config_pb2
from runtime.proto import text2speech_metadata_pb2
from runtime.proto import text2speech_model_type_pb2
from runtime.proto import text2speech_session_config_pb2


def _find_test_so_path() -> pathlib.Path:
  base = pathlib.Path(_ffi.__file__).parent / "../../omni/c/tests"
  for name in (
      "liblitert-omni-test.so",
      "liblitert-omni-test.dylib",
      "litert-omni-test.dll",
  ):
    candidate = (base / name).resolve()
    if candidate.exists():
      return candidate
  raise FileNotFoundError(f"Could not locate litert-omni-test under {base}")


def setUpModule() -> None:
  litert_omni.load_library(_find_test_so_path())


class RegistryAndCommonTest(absltest.TestCase):

  def test_experimental_notice_and_exports(self):
    self.assertIn("EXPERIMENTAL", litert_omni.__doc__ or "")
    for name in litert_omni.__all__:
      self.assertTrue(hasattr(litert_omni, name), f"Missing export: {name}")

  def test_runtime_get_type_hints_succeeds_across_public_api(self):
    for target in (
        litert_omni.AudioOutput,
        litert_omni.ImageOutput,
        litert_omni.TextOutput,
        litert_omni.Backend.CPU,
        litert_omni.Backend.GPU,
        litert_omni.Backend.NPU,
        litert_omni.Engine.__init__,
        litert_omni.Engine.create_session,
        litert_omni.InputSource.push_audio,
        litert_omni.InputSource.push_image,
        litert_omni.InputSource.push_text,
        litert_omni.AbstractInputSource.push_audio,
        litert_omni.AbstractInputSource.push_image,
        litert_omni.Session.process_next,
        litert_omni.Session.process_async,
        litert_omni.Session.flush,
    ):
      hints = typing.get_type_hints(target)
      self.assertIsInstance(hints, dict)

  def test_get_api_version(self):
    self.assertEqual(litert_omni.get_api_version(), (0, 1, 0))

  def test_set_min_log_severity_all_levels(self):
    try:
      for level in litert_omni.LogSeverity:
        litert_omni.set_min_log_severity(level)
    finally:
      litert_omni.set_min_log_severity(litert_omni.LogSeverity.WARNING)

  def test_registry_introspection(self):
    models = litert_omni.list_registered_models()
    self.assertEqual(models, sorted(models))
    for expected in (
        "fake-any2any",
        "fake-asr",
        "fake-error",
        "fake-omni",
        "fake-speech2text",
        "fake-t2i",
        "fake-text2image",
        "fake-text2speech",
        "fake-tts",
    ):
      self.assertIn(expected, models)
      self.assertTrue(litert_omni.is_model_registered(expected))
    self.assertFalse(litert_omni.is_model_registered("nonexistent-model"))


class LibraryLoadingTest(absltest.TestCase):

  def test_load_library_explicit_path_idempotency_and_errors(self):
    so_path = _find_test_so_path()
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    other_file = temp_dir / "other.so"
    other_file.write_bytes(b"")
    orig_lib = _ffi._LIB
    orig_realpath = _ffi._LIB_REALPATH
    try:
      # Missing path and directory path both raise FileNotFoundError and leave
      # the loaded library intact.
      with self.assertRaises(FileNotFoundError):
        litert_omni.load_library("/nonexistent/path/liblitert-omni.so")
      with self.assertRaises(FileNotFoundError):
        litert_omni.load_library(temp_dir)
      self.assertIs(_ffi._LIB, orig_lib)
      self.assertEqual(_ffi._LIB_REALPATH, orig_realpath)

      # Reloading the same resolved path (including via symlink) is an
      # idempotent no-op.
      symlink_path = temp_dir / "alias_omni.so"
      symlink_path.symlink_to(so_path)
      with mock.patch.object(_ffi, "_load_cdll_from_path") as mock_load:
        litert_omni.load_library(so_path)
        litert_omni.load_library(symlink_path)
        mock_load.assert_not_called()

      # Loading a different library once one is loaded raises
      # FAILED_PRECONDITION.
      with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
        litert_omni.load_library(other_file)
      self.assertEqual(
          cm.exception.status_code, litert_omni.StatusCode.FAILED_PRECONDITION
      )
      self.assertIs(_ffi._LIB, orig_lib)

      # Relative filename resolves via abspath when loading fresh.
      _ffi._LIB = None
      _ffi._LIB_REALPATH = None
      fake_cdll = mock.MagicMock()
      rel_file = temp_dir / "rel_omni.so"
      rel_file.write_bytes(b"")
      orig_cwd = os.getcwd()
      try:
        os.chdir(temp_dir)
        with mock.patch.object(
            _ffi, "_load_cdll_from_path", return_value=fake_cdll
        ) as mock_load:
          litert_omni.load_library("rel_omni.so")
      finally:
        os.chdir(orig_cwd)
      mock_load.assert_called_once_with(str(rel_file))
      self.assertIs(_ffi._LIB, fake_cdll)
      self.assertEqual(_ffi._LIB_REALPATH, os.path.realpath(str(rel_file)))
    finally:
      _ffi._LIB = orig_lib
      _ffi._LIB_REALPATH = orig_realpath

  def test_get_lib_env_var_override_and_ignore_environment(self):
    so_path = _find_test_so_path()
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    orig_lib = _ffi._LIB
    orig_realpath = _ffi._LIB_REALPATH
    try:
      _ffi._LIB = None
      _ffi._LIB_REALPATH = None
      with mock.patch.dict(
          os.environ, {"LITERT_OMNI_LIB_PATH": str(so_path)}
      ):
        lib = _ffi._get_lib()
        self.assertIsNotNone(lib)
        self.assertEqual(_ffi._LIB_REALPATH, os.path.realpath(str(so_path)))
      self.assertEqual(litert_omni.get_api_version(), (0, 1, 0))

      # Non-existent file and directory are both rejected.
      for bad_path in ("/nonexistent/omni.so", str(temp_dir)):
        _ffi._LIB = None
        _ffi._LIB_REALPATH = None
        with mock.patch.dict(os.environ, {"LITERT_OMNI_LIB_PATH": bad_path}):
          with self.assertRaises(FileNotFoundError):
            _ffi._get_lib()

      # Under python -I/-E (`sys.flags.ignore_environment`), env var is ignored.
      _ffi._LIB = None
      _ffi._LIB_REALPATH = None
      with (
          mock.patch.object(
              sys, "flags", types.SimpleNamespace(ignore_environment=1)
          ),
          mock.patch.dict(
              os.environ, {"LITERT_OMNI_LIB_PATH": "/nonexistent/omni.so"}
          ),
          mock.patch(
              "importlib.resources.files", side_effect=FileNotFoundError
          ),
          mock.patch("os.path.isfile", return_value=False),
      ):
        with self.assertRaisesRegex(RuntimeError, "Could not find"):
          _ffi._get_lib()
    finally:
      _ffi._LIB = orig_lib
      _ffi._LIB_REALPATH = orig_realpath

  def test_get_lib_resources_windows_and_missing(self):
    fake_dir = pathlib.Path(self.create_tempdir().full_path)
    fake_dll = fake_dir / "litert-omni.dll"
    fake_dll.write_bytes(b"")
    fake_cdll = mock.MagicMock()

    with (
        mock.patch.object(_ffi, "_LIB", None),
        mock.patch.object(_ffi, "_LIB_REALPATH", None),
        mock.patch("sys.platform", "win32"),
        mock.patch("importlib.resources.files", return_value=fake_dir),
        mock.patch.object(
            _ffi, "_register_windows_dll_dir", return_value=(None, _ffi._UNSET)
        ),
        mock.patch.object(_ffi, "_setup_lib_signatures"),
        mock.patch("ctypes.CDLL", return_value=fake_cdll) as mock_cdll,
    ):
      lib = _ffi._get_lib()
    self.assertIs(lib, fake_cdll)
    mock_cdll.assert_called_once_with(os.path.abspath(str(fake_dll)))

    with (
        mock.patch.object(_ffi, "_LIB", None),
        mock.patch.object(_ffi, "_LIB_REALPATH", None),
        mock.patch("sys.platform", "linux"),
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch("importlib.resources.files", side_effect=FileNotFoundError),
        mock.patch("os.path.isfile", return_value=True),
        mock.patch.object(_ffi, "_load_cdll_from_path", return_value=fake_cdll)
        as mock_load,
    ):
      os.environ.pop("LITERT_OMNI_LIB_PATH", None)
      lib = _ffi._get_lib()
    self.assertIs(lib, fake_cdll)
    mock_load.assert_called_once()
    self.assertIn("omni/c/liblitert-omni.so", mock_load.call_args[0][0])

    with (
        mock.patch.object(_ffi, "_LIB", None),
        mock.patch.object(_ffi, "_LIB_REALPATH", None),
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch("importlib.resources.files", side_effect=FileNotFoundError),
        mock.patch("os.path.isfile", return_value=False),
    ):
      os.environ.pop("LITERT_OMNI_LIB_PATH", None)
      with self.assertRaisesRegex(RuntimeError, "Could not find"):
        _ffi._get_lib()

  def test_register_windows_dll_dir_posix_nt_and_load_rollback(self):
    with (
        mock.patch.object(os, "name", "posix"),
        mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True),
        mock.patch.object(_ffi, "_DLL_DIRS", []),
    ):
      self.assertEqual(
          _ffi._register_windows_dll_dir("/path/to/liblitert-omni.so"),
          (None, _ffi._UNSET),
      )
      self.assertEqual(os.environ["PATH"], "/usr/bin")
      self.assertEmpty(_ffi._DLL_DIRS)

    fake_handle = mock.Mock()
    mock_add_dll_dir = mock.Mock(return_value=fake_handle)
    test_lib_path = r"C:\fake\dir\litert-omni.dll"
    expected_dir = os.path.dirname(os.path.abspath(test_lib_path))
    fake_cdll = mock.MagicMock()

    # Successful Windows load commits handle to _DLL_DIRS and prepends PATH.
    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.object(
            os, "add_dll_directory", mock_add_dll_dir, create=True
        ),
        mock.patch.dict(
            os.environ, {"PATH": r"C:\Windows\system32"}, clear=True
        ),
        mock.patch.object(_ffi, "_DLL_DIRS", []),
        mock.patch("ctypes.CDLL", return_value=fake_cdll),
        mock.patch.object(_ffi, "_setup_lib_signatures"),
    ):
      lib = _ffi._load_cdll_from_path(test_lib_path)
      self.assertIs(lib, fake_cdll)
      mock_add_dll_dir.assert_called_once_with(expected_dir)
      self.assertEqual(_ffi._DLL_DIRS, [fake_handle])
      self.assertEqual(
          os.environ["PATH"],
          f"{expected_dir}{os.pathsep}C:\\Windows\\system32",
      )
      # Calling again with the same directory does not duplicate it in PATH.
      _, prev_path = _ffi._register_windows_dll_dir(test_lib_path)
      self.assertIs(prev_path, _ffi._UNSET)
      self.assertEqual(
          os.environ["PATH"],
          f"{expected_dir}{os.pathsep}C:\\Windows\\system32",
      )

    # Failed CDLL rolls back both handle.close() and previous PATH value.
    fail_handle = mock.Mock()
    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.object(
            os,
            "add_dll_directory",
            mock.Mock(return_value=fail_handle),
            create=True,
        ),
        mock.patch.dict(
            os.environ, {"PATH": r"C:\Windows\system32"}, clear=True
        ),
        mock.patch.object(_ffi, "_DLL_DIRS", []),
        mock.patch("ctypes.CDLL", side_effect=OSError("bad dll")),
    ):
      with self.assertRaisesRegex(OSError, "bad dll"):
        _ffi._load_cdll_from_path(test_lib_path)
      fail_handle.close.assert_called_once()
      self.assertEqual(os.environ["PATH"], r"C:\Windows\system32")
      self.assertEmpty(_ffi._DLL_DIRS)

    # Failed _setup_lib_signatures when PATH was unset pops PATH cleanly.
    sig_fail_handle = mock.Mock()
    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.object(
            os,
            "add_dll_directory",
            mock.Mock(return_value=sig_fail_handle),
            create=True,
        ),
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(_ffi, "_DLL_DIRS", []),
        mock.patch("ctypes.CDLL", return_value=fake_cdll),
        mock.patch.object(
            _ffi,
            "_setup_lib_signatures",
            side_effect=AttributeError("missing symbol"),
        ),
    ):
      with self.assertRaisesRegex(AttributeError, "missing symbol"):
        _ffi._load_cdll_from_path(test_lib_path)
      sig_fail_handle.close.assert_called_once()
      self.assertNotIn("PATH", os.environ)
      self.assertEmpty(_ffi._DLL_DIRS)

    # Failed load when directory was already in PATH leaves PATH untouched.
    dup_fail_handle = mock.Mock()
    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.object(
            os,
            "add_dll_directory",
            mock.Mock(return_value=dup_fail_handle),
            create=True,
        ),
        mock.patch.dict(os.environ, {"PATH": expected_dir}, clear=True),
        mock.patch.object(_ffi, "_DLL_DIRS", []),
        mock.patch("ctypes.CDLL", side_effect=OSError("bad dll")),
    ):
      with self.assertRaises(OSError):
        _ffi._load_cdll_from_path(test_lib_path)
      dup_fail_handle.close.assert_called_once()
      self.assertEqual(os.environ["PATH"], expected_dir)
      self.assertEmpty(_ffi._DLL_DIRS)


class EngineSettingsAndBackendsTest(parameterized.TestCase):

  def test_backend_names_and_equality(self):
    self.assertEqual(litert_omni.Backend.CPU().get_name(), "cpu")
    self.assertEqual(litert_omni.Backend.GPU().get_name(), "gpu")
    self.assertEqual(litert_omni.Backend.NPU().get_name(), "npu")
    self.assertEqual(
        litert_omni.Backend.CPU(thread_count=4),
        litert_omni.Backend.CPU(thread_count=4),
    )
    self.assertNotEqual(
        litert_omni.Backend.CPU(thread_count=4),
        litert_omni.Backend.CPU(thread_count=2),
    )
    self.assertNotEqual(
        litert_omni.Backend.CPU(),
        litert_omni.Backend.GPU(),
    )

  def test_model_name_inferred_from_model_path(self):
    with litert_omni.Engine(
        model_path="/models/fake-asr/model.litertlm"
    ) as engine:
      self.assertEqual(engine.model_name, "fake-asr")

  @parameterized.named_parameters(
      dict(
          testcase_name="default_backend",
          backend=None,
          expected_substrings=("backend=0|", "gpu_prec=-1|"),
      ),
      dict(
          testcase_name="cpu_threads",
          backend=litert_omni.Backend.CPU(thread_count=6),
          expected_substrings=("backend=0|", "threads=6|"),
      ),
      dict(
          testcase_name="gpu_fp16",
          backend=litert_omni.Backend.GPU(
              precision=litert_omni.GpuPrecision.FP16
          ),
          expected_substrings=("backend=1|", "gpu_prec=1|"),
      ),
      dict(
          testcase_name="gpu_fp32",
          backend=litert_omni.Backend.GPU(
              precision=litert_omni.GpuPrecision.FP32
          ),
          expected_substrings=("backend=1|", "gpu_prec=2|"),
      ),
      dict(
          testcase_name="gpu_fp16_fp32_accum",
          backend=litert_omni.Backend.GPU(
              precision=litert_omni.GpuPrecision.FP16_WITH_FP32_ACCUM
          ),
          expected_substrings=("backend=1|", "gpu_prec=3|"),
      ),
      dict(
          testcase_name="gpu_unspecified_precision",
          backend=litert_omni.Backend.GPU(
              precision=litert_omni.GpuPrecision.UNSPECIFIED
          ),
          expected_substrings=("backend=1|", "gpu_prec=-1|"),
      ),
      dict(
          testcase_name="npu_all_options",
          backend=litert_omni.Backend.NPU(
              litert_dispatch_lib_dir="/opt/npu_dispatch",
              allow_cpu_fallback=True,
          ),
          expected_substrings=(
              "backend=2|",
              "dispatch=/opt/npu_dispatch|",
              "npu_fallback=1",
          ),
      ),
  )
  def test_engine_settings_round_trip(self, backend, expected_substrings):
    with (
        litert_omni.Engine(
            "fake-tts",
            model_path="/tmp/fake_model.litertlm",
            backend=backend,
            cache_dir=":nocache",
            model_remote_url="https://example.invalid/model",
            npu_model_remote_url_pattern="https://example.invalid/npu/{id}",
            tokenizer_path="/tmp/tokenizer.model",
            tokenizer_remote_url="https://example.invalid/tok",
        ) as engine,
        engine.create_session() as session,
    ):
      self.assertEqual(engine.model_name, "fake-tts")
      session.input_source.push_text("__settings__")
      session.input_source.push_end_of_input()
      output = session.process_next()
      self.assertIsInstance(output, litert_omni.TextOutput)
      for expected in (
          *expected_substrings,
          "cache=:nocache|",
          "path=/tmp/fake_model.litertlm|",
          "url=https://example.invalid/model|",
          "npu_url=https://example.invalid/npu/{id}|",
          "tok=/tmp/tokenizer.model|",
          "tok_url=https://example.invalid/tok|",
      ):
        self.assertIn(expected, output.confirmed_text)


class FakeModelsEndToEndTest(absltest.TestCase):

  def test_fake_asr_sync_and_async_audio_variants(self):
    config = speech2text_session_config_pb2.Speech2TextSessionConfig(
        language="en-US",
        overlap_ratio=0.25,
        text_merger_type=(
            speech2text_session_config_pb2.Speech2TextSessionConfig.TEXT_MERGER_TYPE_LEVENSHTEIN
        ),
    )
    custom = any_pb2.Any(type_url="type.example/custom_asr", value=b"v1")
    metadata = speech2text_metadata_pb2.Speech2TextMetadata(
        sample_rate_hz=16000,
        input_milliseconds=5000,
        vocab_size=51865,
        asr_model_type=speech2text_model_type_pb2.Speech2TextModelType(
            custom_model=custom
        ),
    )

    with (
        litert_omni.Engine(
            "fake-asr",
            session_config=config,
            metadata=metadata,
        ) as engine,
        engine.create_session() as session,
    ):
      # Waiting for input returns None (NOT_FOUND).
      self.assertIsNone(session.process_next())

      # Metadata echo.
      session.input_source.push_text("__meta__")
      meta_out = session.process_next()
      self.assertIsInstance(meta_out, litert_omni.TextOutput)
      self.assertIn(
          "sr=16000|ms=5000|vocab=51865|custom=type.example/custom_asr:v1",
          meta_out.confirmed_text,
      )

      # Audio metadata + all supported float32 audio buffer types.
      session.input_source.push_audio_metadata(
          sample_rate_hz=48000, num_channels=2
      )
      session.input_source.push_audio(array.array("f", [0.1, -0.1, 0.2, -0.2]))
      session.input_source.push_audio([0.5, -0.5])
      session.input_source.push_audio(())
      session.input_source.push_audio(array.array("f"))
      # Readonly float32 memoryview.
      readonly_mv = memoryview(struct.pack("3f", 0.1, 0.2, 0.3)).cast("f")
      session.input_source.push_audio(readonly_mv)
      readonly_mv.release()
      # Readonly 2D C-contiguous float32 memoryview.
      readonly_2d_mv = memoryview(
          struct.pack("4f", 0.1, 0.2, 0.3, 0.4)
      ).cast("f", shape=(2, 2))
      session.input_source.push_audio(readonly_2d_mv)
      readonly_2d_mv.release()
      # Misaligned writable float32 memoryview slice.
      unaligned_raw = bytearray(b"\x00" + struct.pack("3f", 0.1, 0.2, 0.3))
      unaligned_mv = memoryview(unaligned_raw)[1:].cast("f")
      session.input_source.push_audio(unaligned_mv)
      unaligned_mv.release()
      # Non-contiguous strided float32 memoryview.
      strided_arr = array.array("f", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
      strided_mv = memoryview(strided_arr)[::2]
      session.input_source.push_audio(strided_mv)
      strided_mv.release()
      session.input_source.push_end_of_input()

      outputs = []
      while True:
        out = session.process_next()
        if out is None or isinstance(out, litert_omni.EndOfOutput):
          break
        outputs.append(out)

      self.assertEqual(
          outputs,
          [
              litert_omni.TextOutput(
                  confirmed_text="asr:4@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:2@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:0@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:0@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:3@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:4@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:3@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
              litert_omni.TextOutput(
                  confirmed_text="asr:3@48000Hz/2ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              ),
          ],
      )
      self.assertEqual(session.flush(), litert_omni.EndOfOutput())

      # Async mode after reset().
      session.reset()
      session.input_source.push_audio_metadata()  # Uses runtime defaults.
      session.input_source.push_audio(array.array("f", [0.25, -0.25]))
      session.input_source.push_end_of_input()
      self.assertEqual(
          list(session.process_async()),
          [
              litert_omni.TextOutput(
                  confirmed_text="asr:2@16000Hz/1ch",
                  unconfirmed_text="lang=en-US|overlap=0.25|merger=1",
              )
          ],
      )

  def test_push_audio_alignment_and_zero_copy(self):
    float_align = ctypes.alignment(ctypes.c_float)
    recorded: list[tuple[int, int, bytes]] = []

    def capture_buffer(buf, num_samples):
      addr = ctypes.addressof(buf)
      recorded.append((addr, num_samples, bytes(buf)))

    with litert_omni.InputSource() as source:
      with mock.patch.object(
          source, "_push_audio_buffer", side_effect=capture_buffer
      ):
        # Aligned writable array('f') is forwarded zero-copy.
        aligned_arr = array.array("f", [0.25, -0.5, 0.75])
        expected_addr, _ = aligned_arr.buffer_info()
        source.push_audio(aligned_arr)
        self.assertEqual(recorded[-1][0], expected_addr)
        self.assertEqual(recorded[-1][0] % float_align, 0)
        self.assertEqual(recorded[-1][1], 3)

        # Misaligned writable float32 slice is copied to an aligned buffer.
        raw = bytearray(float_align + 12)
        raw_base = ctypes.addressof((ctypes.c_char * len(raw)).from_buffer(raw))
        offset = 1 if (raw_base + 1) % float_align != 0 else 2
        raw[offset : offset + 12] = struct.pack("3f", 0.25, -0.5, 0.75)
        raw_view = memoryview(raw)[offset : offset + 12].cast("f")
        try:
          source.push_audio(raw_view)
        finally:
          raw_view.release()
        self.assertNotEqual(recorded[-1][0], raw_base + offset)
        self.assertEqual(recorded[-1][0] % float_align, 0)
        self.assertEqual(recorded[-1][1], 3)
        self.assertEqual(recorded[-1][2], struct.pack("3f", 0.25, -0.5, 0.75))

        # Readonly 2D C-contiguous and strided views are copied aligned.
        readonly_2d = memoryview(
            struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
        ).cast("f", shape=(2, 2))
        try:
          source.push_audio(readonly_2d)
        finally:
          readonly_2d.release()
        self.assertEqual(recorded[-1][0] % float_align, 0)
        self.assertEqual(recorded[-1][1], 4)
        self.assertEqual(
            recorded[-1][2], struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
        )

        strided_arr = array.array("f", [1.0, 9.0, 2.0, 9.0, 3.0, 9.0])
        strided_mv = memoryview(strided_arr)[::2]
        try:
          source.push_audio(strided_mv)
        finally:
          strided_mv.release()
        self.assertEqual(recorded[-1][0] % float_align, 0)
        self.assertEqual(recorded[-1][1], 3)
        self.assertEqual(recorded[-1][2], struct.pack("3f", 1.0, 2.0, 3.0))

  def test_fake_tts_with_prepacked_any_proto(self):
    config = text2speech_session_config_pb2.Text2SpeechSessionConfig(
        language="en-US",
        voice="af_heart",
        text_chunk_config=(
            text2speech_session_config_pb2.Text2SpeechTextChunkConfig(
                delimiters=[".", "!"],
                include_delimiter=True,
                max_buffer_size=128,
            )
        ),
    )
    config_any = any_pb2.Any()
    config_any.Pack(config)

    metadata = text2speech_metadata_pb2.Text2SpeechMetadata(
        output_sample_rate=24000,
        supported_languages=["en-US", "fr-FR"],
        tts_model_type=text2speech_model_type_pb2.Text2SpeechModelType(
            custom_model=any_pb2.Any(type_url="type.example/tts", value=b"t1")
        ),
    )
    meta_any = any_pb2.Any()
    meta_any.Pack(metadata)

    with (
        litert_omni.Engine(
            "fake-tts", session_config=config_any, metadata=meta_any
        ) as engine,
        engine.create_session() as session,
    ):
      session.input_source.push_text("__config__")
      session.input_source.push_text("hello")
      session.input_source.push_end_of_input()

      outputs = list(session.process_async())
      self.assertLen(outputs, 2)
      self.assertIsInstance(outputs[0], litert_omni.TextOutput)
      self.assertEqual(
          outputs[0].confirmed_text,
          "lang=en-US|voice=af_heart|delims=.,!|inc=1|maxbuf=128",
      )
      self.assertEqual(
          outputs[0].unconfirmed_text,
          "out_sr=24000|langs=en-US,fr-FR|custom=type.example/tts:t1",
      )
      self.assertIsInstance(outputs[1], litert_omni.AudioOutput)
      self.assertEqual(outputs[1].sample_rate_hz, 24000)
      self.assertIsInstance(outputs[1].pcm_samples, array.array)
      self.assertEqual(outputs[1].pcm_samples.typecode, "f")
      self.assertLen(outputs[1].pcm_samples, 5)
      for index, sample in enumerate(outputs[1].pcm_samples):
        self.assertAlmostEqual(sample, (index + 1) * 0.1, places=5)

  def test_fake_t2i_with_raw_any_bytes_and_image_gen_metadata(self):
    config_any = any_pb2.Any()
    config_any.Pack(
        text2image_session_config_pb2.Text2ImageSessionConfig(
            width=4, height=3, num_inference_steps=6, seed=77
        )
    )
    meta_any = any_pb2.Any()
    meta_any.Pack(
        text2image_metadata_pb2.Text2ImageMetadata(
            image_gen_model_type=image_gen_model_type_pb2.ImageGenModelType(
                custom_model=any_pb2.Any(
                    type_url="type.example/t2i", value=b"img"
                )
            )
        )
    )

    with (
        litert_omni.Engine(
            "fake-t2i",
            session_config=config_any.SerializeToString(),
            metadata=meta_any.SerializeToString(),
        ) as engine,
        engine.create_session() as session,
    ):
      session.input_source.push_text("__meta__")
      meta_out = session.process_next()
      self.assertIsInstance(meta_out, litert_omni.TextOutput)
      self.assertIn("custom=type.example/t2i:img", meta_out.confirmed_text)

      # Override dimensions, steps, and seed via push_image_gen_metadata.
      session.input_source.push_image_gen_metadata(
          width=5, height=4, num_inference_steps=7, seed=0x0302
      )
      session.input_source.push_text("a cat")
      session.input_source.push_end_of_input()

      img_out = session.process_next()
      self.assertIsInstance(img_out, litert_omni.ImageOutput)
      self.assertEqual(img_out.width, 5)
      self.assertEqual(img_out.height, 4)
      self.assertEqual(img_out.channels, 3)
      self.assertLen(img_out.rgb_data, 5 * 4 * 3)
      self.assertEqual(img_out.rgb_data[0], 7)
      self.assertEqual(img_out.rgb_data[1], 0x02)
      self.assertEqual(img_out.rgb_data[2], 0x03)

      # Reset restores session_config defaults (4x3, steps=6, seed=77).
      session.reset()
      session.input_source.push_text("another cat")
      session.input_source.push_end_of_input()
      async_outputs = list(session.process_async())
      self.assertLen(async_outputs, 1)
      self.assertIsInstance(async_outputs[0], litert_omni.ImageOutput)
      self.assertEqual(async_outputs[0].width, 4)
      self.assertEqual(async_outputs[0].height, 3)
      self.assertEqual(async_outputs[0].rgb_data[0], 6)
      self.assertEqual(async_outputs[0].rgb_data[1], 77)

  def test_fake_any2any_all_inputs_all_outputs_and_source_reset(self):
    config = any2any_session_config_pb2.Any2AnySessionConfig(
        generate_audio=True,
        generate_image=True,
        system_prompt="sys_prompt",
        seed=99,
    )
    metadata = any2any_metadata_pb2.Any2AnyMetadata(
        input_sample_rate_hz=16000,
        output_sample_rate_hz=24000,
        system_prompt="meta_sys",
        any2any_model_type=any2any_model_type_pb2.Any2AnyModelType(
            custom_model=any_pb2.Any(type_url="type.example/a2a", value=b"ok")
        ),
    )

    with (
        litert_omni.Engine(
            "fake-any2any", session_config=config, metadata=metadata
        ) as engine,
        litert_omni.InputSource() as source,
        engine.create_session(source) as session,
    ):
      # InputSource.reset() clears queued inputs before processing.
      source.push_text("discard_me")
      source.reset()
      self.assertIsNone(session.process_next())

      # Push all 7 input types including encoded + raw bytearray + memoryview.
      source.push_text("__config__")
      source.push_audio_metadata(sample_rate_hz=22050, num_channels=1)
      source.push_audio([0.1, 0.2, 0.3])
      source.push_image(b"\x89PNG\r\n\x1a\n")  # Encoded image bytes.
      source.push_image(bytearray(2 * 3 * 3), width=2, height=3)
      raw_mv = memoryview(bytes(range(12)))
      source.push_image(raw_mv, width=2, height=2, channels=3)
      raw_mv.release()
      source.push_image_gen_metadata()  # All defaults.
      source.push_text("hello")
      source.push_end_of_input_turn()
      source.push_text("")  # Empty text payload.
      source.push_end_of_input()

      outputs = list(session.process_async())
      self.assertIsInstance(outputs[0], litert_omni.TextOutput)
      self.assertIn("gen_audio=1|", outputs[0].confirmed_text)
      self.assertIn("gen_img=1|", outputs[0].confirmed_text)
      self.assertIn("sys=sys_prompt|", outputs[0].confirmed_text)
      self.assertIn(
          "in_sr=16000|out_sr=24000|sys=meta_sys", outputs[0].unconfirmed_text
      )
      self.assertEqual(
          outputs[1],
          litert_omni.TextOutput(confirmed_text="audio:3@22050Hz/1ch"),
      )
      self.assertEqual(
          outputs[2], litert_omni.TextOutput(confirmed_text="image:0x0x3:8")
      )
      self.assertEqual(
          outputs[3], litert_omni.TextOutput(confirmed_text="image:2x3x3:18")
      )
      self.assertEqual(
          outputs[4], litert_omni.TextOutput(confirmed_text="image:2x2x3:12")
      )
      self.assertEqual(
          outputs[5],
          litert_omni.TextOutput(confirmed_text="imggen:512x512:4:42:0"),
      )
      self.assertEqual(
          outputs[6],
          litert_omni.TextOutput(
              confirmed_text="echo:hello", unconfirmed_text="sys_prompt"
          ),
      )
      self.assertEqual(
          outputs[7],
          litert_omni.AudioOutput(
              pcm_samples=array.array("f", [0.25, 0.5, 0.75]),
              sample_rate_hz=24000,
          ),
      )
      self.assertEqual(
          outputs[8],
          litert_omni.ImageOutput(
              rgb_data=bytes(range(1, 13)), width=2, height=2, channels=3
          ),
      )
      self.assertEqual(outputs[9], litert_omni.EndOfOutputTurn())
      self.assertEqual(
          outputs[10],
          litert_omni.TextOutput(
              confirmed_text="echo:", unconfirmed_text="sys_prompt"
          ),
      )

  def test_empty_audio_empty_image_and_explicit_end_of_output(self):
    with (
        litert_omni.Engine("fake-error") as engine,
        engine.create_session() as session,
    ):
      session.input_source.push_text("empty_audio")
      session.input_source.push_text("empty_image")
      session.input_source.push_text("end_of_output")
      session.input_source.push_end_of_input()

      outputs = list(session.process_async())
      self.assertEqual(
          outputs,
          [
              litert_omni.AudioOutput(
                  pcm_samples=array.array("f"), sample_rate_hz=16000
              ),
              litert_omni.ImageOutput(
                  rgb_data=b"", width=0, height=0, channels=3
              ),
              litert_omni.EndOfOutput(),
          ],
      )


if __name__ == "__main__":
  absltest.main()
