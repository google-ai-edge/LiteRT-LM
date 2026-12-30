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

"""Tests for status codes, Python validation, and native error propagation."""

import array
import ctypes
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from google.protobuf import any_pb2
import litert_omni
from litert_omni import _ffi

_StatusCode = litert_omni.StatusCode


def setUpModule() -> None:
  base = pathlib.Path(_ffi.__file__).parent / "../../omni/c/tests"
  for name in (
      "liblitert-omni-test.so",
      "liblitert-omni-test.dylib",
      "litert-omni-test.dll",
  ):
    candidate = (base / name).resolve()
    if candidate.exists():
      litert_omni.load_library(candidate)
      return
  raise FileNotFoundError(f"Could not locate litert-omni-test under {base}")


class StatusCodeAndErrorHelpersTest(parameterized.TestCase):

  def test_values_match_c_api_and_absl(self):
    self.assertEqual(
        {code.name: code.value for code in _StatusCode},
        {
            "OK": 0,
            "CANCELLED": 1,
            "UNKNOWN": 2,
            "INVALID_ARGUMENT": 3,
            "DEADLINE_EXCEEDED": 4,
            "NOT_FOUND": 5,
            "ALREADY_EXISTS": 6,
            "PERMISSION_DENIED": 7,
            "RESOURCE_EXHAUSTED": 8,
            "FAILED_PRECONDITION": 9,
            "ABORTED": 10,
            "OUT_OF_RANGE": 11,
            "UNIMPLEMENTED": 12,
            "INTERNAL": 13,
            "UNAVAILABLE": 14,
            "DATA_LOSS": 15,
            "UNAUTHENTICATED": 16,
        },
    )

  def test_error_is_runtime_error_with_status_code(self):
    err = litert_omni.LiteRtOmniError("boom", status_code=_StatusCode.ABORTED)
    self.assertIsInstance(err, RuntimeError)
    self.assertEqual(err.status_code, _StatusCode.ABORTED)
    self.assertEqual(str(err), "boom")

  def test_status_code_from_int(self):
    self.assertEqual(_ffi.status_code_from_int(0), _StatusCode.OK)
    self.assertEqual(_ffi.status_code_from_int(16), _StatusCode.UNAUTHENTICATED)
    self.assertIsNone(_ffi.status_code_from_int(-1))
    self.assertIsNone(_ffi.status_code_from_int(999))

  def test_check_status_ok_and_unknown_code(self):
    fake_lib = mock.MagicMock()
    fake_lib.litert_omni_get_last_error_message.return_value = None

    _ffi.check_status(fake_lib, "some_fn", int(_StatusCode.OK))

    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError,
        r"some_fn failed with status UNKNOWN_STATUS_CODE \(1234\): no error"
        r" message",
    ) as cm:
      _ffi.check_status(fake_lib, "some_fn", 1234)
    self.assertIsNone(cm.exception.status_code)

  def test_create_checked_null_handle_is_internal(self):
    fake_lib = mock.MagicMock()
    fake_lib.litert_omni_engine_create.return_value = int(_StatusCode.OK)

    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError,
        "litert_omni_engine_create returned a null handle",
    ) as cm:
      _ffi.create_checked(fake_lib, "litert_omni_engine_create")
    self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

  def test_clear_last_error_and_posix_semantics(self):
    _ffi.clear_last_error()
    self.assertIsNone(_ffi.get_last_error_message())

    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      litert_omni.Engine("definitely-not-a-registered-model")
    self.assertEqual(cm.exception.status_code, _StatusCode.NOT_FOUND)
    last_error = _ffi.get_last_error_message()
    self.assertIsNotNone(last_error)

    # A succeeding call does NOT clear the existing thread-local error.
    self.assertTrue(litert_omni.is_model_registered("fake-asr"))
    self.assertEqual(_ffi.get_last_error_message(), last_error)

    _ffi.clear_last_error()
    self.assertIsNone(_ffi.get_last_error_message())

  @parameterized.named_parameters(
      dict(
          testcase_name="clean_chunk",
          error_bytes=None,
          raw_code=int(_StatusCode.OK),
          expected_code=None,
          expected_substring=None,
      ),
      dict(
          testcase_name="message_and_code",
          error_bytes=b"DATA_LOSS: broken",
          raw_code=int(_StatusCode.DATA_LOSS),
          expected_code=_StatusCode.DATA_LOSS,
          expected_substring="DATA_LOSS: broken",
      ),
      dict(
          testcase_name="code_without_message",
          error_bytes=None,
          raw_code=int(_StatusCode.UNAVAILABLE),
          expected_code=_StatusCode.UNAVAILABLE,
          expected_substring="UNAVAILABLE (14)",
      ),
      dict(
          testcase_name="unknown_code_without_message",
          error_bytes=None,
          raw_code=999,
          expected_code=None,
          expected_substring="UNKNOWN_STATUS_CODE (999)",
      ),
  )
  def test_read_stream_chunk_error(
      self, error_bytes, raw_code, expected_code, expected_substring
  ):
    def fake_get(lib, name, out_type, chunk_ptr):
      del lib, out_type, chunk_ptr
      if name == "litert_omni_stream_chunk_get_error":
        return error_bytes
      if name == "litert_omni_stream_chunk_get_status_code":
        return raw_code
      raise AssertionError(f"Unexpected call {name}")

    result = _ffi.read_stream_chunk_error(None, 1, get_fn=fake_get)  # pyrefly: ignore[bad-argument-type]
    if expected_substring is None:
      self.assertIsNone(result)
    else:
      self.assertIsInstance(result, litert_omni.LiteRtOmniError)
      self.assertEqual(result.status_code, expected_code)
      self.assertIn(expected_substring, str(result))

  def test_read_output_unknown_type_raises_internal(self):
    fake_lib = mock.MagicMock()

    def get_type(output_ptr, out_type_ptr):
      del output_ptr
      ctypes.cast(out_type_ptr, ctypes.POINTER(ctypes.c_int))[0] = 99
      return int(_StatusCode.OK)

    fake_lib.litert_omni_output_get_type.side_effect = get_type
    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "Unknown LiteRtOmniOutputType: 99"
    ) as cm:
      _ffi.read_output(fake_lib, 1)
    self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)


class PythonValidationErrorsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("cpu_positional", lambda: litert_omni.Backend.CPU(4)),  # pyrefly: ignore[bad-argument-count]
      (
          "gpu_positional",
          lambda: litert_omni.Backend.GPU(litert_omni.GpuPrecision.FP16),  # pyrefly: ignore[bad-argument-count]
      ),
      ("npu_positional", lambda: litert_omni.Backend.NPU("/dir")),  # pyrefly: ignore[bad-argument-count]
      ("cpu_bool_threads", lambda: litert_omni.Backend.CPU(thread_count=True)),
      ("cpu_str_threads", lambda: litert_omni.Backend.CPU(thread_count="4")),  # pyrefly: ignore[bad-argument-type]
      ("gpu_str_precision", lambda: litert_omni.Backend.GPU(precision="fp16")),  # pyrefly: ignore[bad-argument-type]
      (
          "npu_int_dispatch_dir",
          lambda: litert_omni.Backend.NPU(litert_dispatch_lib_dir=123),  # pyrefly: ignore[bad-argument-type]
      ),
      (
          "npu_int_fallback",
          lambda: litert_omni.Backend.NPU(allow_cpu_fallback=1),  # pyrefly: ignore[bad-argument-type]
      ),
      ("log_severity_str", lambda: litert_omni.set_min_log_severity("INFO")),  # pyrefly: ignore[bad-argument-type]
      ("log_severity_bool", lambda: litert_omni.set_min_log_severity(True)),  # pyrefly: ignore[bad-argument-type]
      ("is_registered_int", lambda: litert_omni.is_model_registered(123)),  # pyrefly: ignore[bad-argument-type]
      ("engine_model_name_int", lambda: litert_omni.Engine(123)),  # pyrefly: ignore[bad-argument-type]
      (
          "engine_model_path_int",
          lambda: litert_omni.Engine("fake-asr", model_path=123),  # pyrefly: ignore[bad-argument-type]
      ),
      (
          "engine_backend_str",
          lambda: litert_omni.Engine("fake-asr", backend="cpu"),  # pyrefly: ignore[bad-argument-type]
      ),
      (
          "engine_backend_class",
          lambda: litert_omni.Engine("fake-asr", backend=litert_omni.Backend.CPU),  # pyrefly: ignore[bad-argument-type]
      ),
      (
          "engine_session_config_dict",
          lambda: litert_omni.Engine("fake-asr", session_config={"a": 1}),  # pyrefly: ignore[bad-argument-type]
      ),
      (
          "engine_metadata_str",
          lambda: litert_omni.Engine("fake-asr", metadata="bad"),  # pyrefly: ignore[bad-argument-type]
      ),
  )
  def test_invalid_python_types_raise_type_error(self, call):
    with self.assertRaises(TypeError):
      call()

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -2),
  )
  def test_cpu_non_positive_thread_count_raises_value_error(self, count):
    with self.assertRaisesRegex(ValueError, "thread_count must be > 0"):
      litert_omni.Backend.CPU(thread_count=count)

  def test_set_min_log_severity_unrecognized_enum_raises_invalid_argument(self):
    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "Unknown LiteRtOmniLogSeverity"
    ) as cm:
      litert_omni.set_min_log_severity(6)  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(cm.exception.status_code, _StatusCode.INVALID_ARGUMENT)

  @parameterized.named_parameters(
      ("above_int32_max", 1000 + (1 << 32)),
      ("below_int32_min", -(1 << 31) - 1),
  )
  def test_set_min_log_severity_out_of_c_int_range_raises_value_error(
      self, severity
  ):
    with self.assertRaisesRegex(ValueError, "32-bit signed int range"):
      litert_omni.set_min_log_severity(severity)  # pyrefly: ignore[bad-argument-type]

  def test_c_string_p_rejects_embedded_nul_bytes(self):
    with self.assertRaisesRegex(ValueError, "embedded NUL"):
      litert_omni.is_model_registered("fake-asr\x00extra")
    with self.assertRaisesRegex(ValueError, "embedded NUL"):
      _ffi.c_string_p.from_param("a\x00b")
    with self.assertRaisesRegex(ValueError, "embedded NUL"):
      _ffi.c_string_p.from_param(b"a\x00b")
    self.assertEqual(_ffi.c_string_p.from_param(b"ok"), b"ok")
    self.assertIsNone(_ffi.c_string_p.from_param(None))

  def test_engine_create_invalid_args(self):
    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      litert_omni.Engine()
    self.assertEqual(cm.exception.status_code, _StatusCode.INVALID_ARGUMENT)

    with self.assertRaisesRegex(ValueError, "empty type_url"):
      litert_omni.Engine("fake-asr", session_config=any_pb2.Any())
    with self.assertRaisesRegex(ValueError, "empty type_url"):
      litert_omni.Engine("fake-asr", metadata=any_pb2.Any())

    # Empty raw bytes remain a valid "no override" sentinel.
    with litert_omni.Engine("fake-asr", session_config=b"", metadata=b""):
      pass

    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      litert_omni.Engine("fake-asr", session_config=b"\xff\xff\xff")
    self.assertEqual(cm.exception.status_code, _StatusCode.INVALID_ARGUMENT)

    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      litert_omni.Engine("fake-asr", metadata=b"\xff\xff\xff")
    self.assertEqual(cm.exception.status_code, _StatusCode.INVALID_ARGUMENT)

    with litert_omni.Engine("fake-asr") as engine:
      with self.assertRaisesRegex(TypeError, "input_source must be"):
        engine.create_session("not-an-input-source")  # pyrefly: ignore[bad-argument-type]

  @parameterized.named_parameters(
      ("push_text_bytes", lambda s: s.push_text(b"hello")),
      ("push_audio_str", lambda s: s.push_audio("0.1,0.2")),
      ("push_audio_bytes", lambda s: s.push_audio(b"\x00\x00\x80\x3f")),
      ("push_audio_bytearray", lambda s: s.push_audio(bytearray(8))),
      (
          "push_audio_byte_memoryview",
          lambda s: s.push_audio(memoryview(b"\x00\x01\x02\x03")),
      ),
      (
          "push_audio_int16_array",
          lambda s: s.push_audio(array.array("h", [100, -100])),
      ),
      (
          "push_audio_float64_array",
          lambda s: s.push_audio(array.array("d", [0.1, 0.2])),
      ),
      ("push_audio_int", lambda s: s.push_audio(42)),
      ("push_audio_generator", lambda s: s.push_audio(x for x in [0.1, 0.2])),
      (
          "push_audio_metadata_bool_sr",
          lambda s: s.push_audio_metadata(sample_rate_hz=True),
      ),
      (
          "push_audio_metadata_str_ch",
          lambda s: s.push_audio_metadata(num_channels="1"),
      ),
      ("push_image_str", lambda s: s.push_image("not-bytes")),
      ("push_image_int", lambda s: s.push_image(123)),
      (
          "push_image_float32_array",
          lambda s: s.push_image(array.array("f", [0.1, 0.2, 0.3])),
      ),
      (
          "push_image_int32_array",
          lambda s: s.push_image(array.array("i", [1, 2, 3])),
      ),
      (
          "push_image_signed_byte_array",
          lambda s: s.push_image(array.array("b", [1, 2, 3])),
      ),
      (
          "push_image_bool_memoryview",
          lambda s: s.push_image(memoryview(b"\x01\x00").cast("?")),
      ),
      ("push_image_bool_width", lambda s: s.push_image(b"\x01", width=True)),
      (
          "push_image_gen_bool_seed",
          lambda s: s.push_image_gen_metadata(seed=False),
      ),
      (
          "push_image_gen_float_steps",
          lambda s: s.push_image_gen_metadata(num_inference_steps=1.5),
      ),
  )
  def test_input_source_invalid_types_raise_type_error(self, call):
    with litert_omni.InputSource() as source:
      with self.assertRaises(TypeError):
        call(source)

  @parameterized.named_parameters(
      (
          "audio_meta_zero_sr",
          lambda s: s.push_audio_metadata(sample_rate_hz=0),
      ),
      (
          "audio_meta_neg_ch",
          lambda s: s.push_audio_metadata(num_channels=-1),
      ),
      ("image_empty", lambda s: s.push_image(b"")),
      ("image_neg_width", lambda s: s.push_image(b"\x01\x02\x03", width=-1)),
      (
          "image_width_only",
          lambda s: s.push_image(b"\x01\x02\x03", width=1, height=0),
      ),
      ("image_zero_channels", lambda s: s.push_image(b"\x01", channels=0)),
      (
          "image_size_mismatch",
          lambda s: s.push_image(b"\x01\x02", width=2, height=2, channels=3),
      ),
      ("image_gen_zero_width", lambda s: s.push_image_gen_metadata(width=0)),
      ("image_gen_zero_height", lambda s: s.push_image_gen_metadata(height=0)),
      (
          "image_gen_zero_steps",
          lambda s: s.push_image_gen_metadata(num_inference_steps=0),
      ),
      ("image_gen_neg_seed", lambda s: s.push_image_gen_metadata(seed=-1)),
  )
  def test_input_source_invalid_values_raise_invalid_argument(self, call):
    with litert_omni.InputSource() as source:
      with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
        call(source)
      self.assertEqual(cm.exception.status_code, _StatusCode.INVALID_ARGUMENT)


class ClosedHandleErrorsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("model_name", lambda e: e.model_name),
      ("create_session", lambda e: e.create_session()),
  )
  def test_closed_engine_raises_failed_precondition(self, use):
    engine = litert_omni.Engine("fake-asr")
    engine.close()

    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "^Engine is closed.$"
    ) as cm:
      use(engine)
    self.assertEqual(cm.exception.status_code, _StatusCode.FAILED_PRECONDITION)

  @parameterized.named_parameters(
      ("push_text", lambda s: s.push_text("hi")),
      ("push_audio_metadata", lambda s: s.push_audio_metadata()),
      ("push_audio", lambda s: s.push_audio([0.1, 0.2])),
      ("push_image", lambda s: s.push_image(b"\x01\x02\x03")),
      ("push_image_gen_metadata", lambda s: s.push_image_gen_metadata()),
      ("push_end_of_input_turn", lambda s: s.push_end_of_input_turn()),
      ("push_end_of_input", lambda s: s.push_end_of_input()),
      ("reset", lambda s: s.reset()),
  )
  def test_closed_input_source_raises_failed_precondition(self, use):
    source = litert_omni.InputSource()
    source.close()

    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "^InputSource is closed.$"
    ) as cm:
      use(source)
    self.assertEqual(cm.exception.status_code, _StatusCode.FAILED_PRECONDITION)

  def test_create_session_with_closed_input_source_raises(self):
    source = litert_omni.InputSource()
    source.close()

    with litert_omni.Engine("fake-asr") as engine:
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "^InputSource is closed.$"
      ) as cm:
        engine.create_session(source)
      self.assertEqual(
          cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
      )

  @parameterized.named_parameters(
      ("process_next", lambda s: s.process_next()),
      ("process_async", lambda s: list(s.process_async())),
      ("flush", lambda s: s.flush()),
      ("reset", lambda s: s.reset()),
  )
  def test_closed_session_raises_failed_precondition(self, use):
    with litert_omni.Engine("fake-asr") as engine:
      session = engine.create_session()
      session.close()

      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "^Session is closed.$"
      ) as cm:
        use(session)
      self.assertEqual(
          cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
      )


class FakeErrorModelTest(absltest.TestCase):

  def test_fail_engine_create_propagates_permission_denied(self):
    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "Injected engine create failure"
    ) as cm:
      litert_omni.Engine("fake-error", model_path="fail_engine_create")
    self.assertEqual(cm.exception.status_code, _StatusCode.PERMISSION_DENIED)

  def test_fail_session_create_propagates_resource_exhausted(self):
    with litert_omni.Engine(
        "fake-error", model_path="fail_session_create"
    ) as engine:
      # Implicit input_source creation cleans up without leaking.
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected session create failure"
      ) as cm:
        engine.create_session()
      self.assertEqual(cm.exception.status_code, _StatusCode.RESOURCE_EXHAUSTED)

      # Explicit input_source is consumed by C on failed create_session.
      with litert_omni.InputSource() as source:
        with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
          engine.create_session(source)
        self.assertEqual(
            cm.exception.status_code, _StatusCode.RESOURCE_EXHAUSTED
        )
        with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
          source.push_text("after_failed_bind")
        self.assertEqual(
            cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
        )

  def test_null_thread_pool_async_raises_failed_precondition(self):
    with (
        litert_omni.Engine(
            "fake-error", model_path="null_thread_pool"
        ) as engine,
        engine.create_session() as session,
    ):
      session.input_source.push_text("hello")
      session.input_source.push_end_of_input()
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "ThreadPool is null"
      ) as cm:
        list(session.process_async())
      self.assertEqual(
          cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
      )
      # Sync processing still works after failed async start.
      self.assertEqual(
          session.process_next(), litert_omni.TextOutput(confirmed_text="hello")
      )

  def test_sync_and_async_runtime_errors(self):
    with (
        litert_omni.Engine("fake-error") as engine,
        engine.create_session() as session,
    ):
      # Sync INTERNAL
      session.input_source.push_text("fail_internal")
      session.input_source.push_end_of_input()
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected runtime failure"
      ) as cm:
        session.process_next()
      self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

      # Async UNAVAILABLE
      session.reset()
      session.input_source.push_text("fail_unavailable")
      session.input_source.push_end_of_input()
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected unavailable failure"
      ) as cm:
        list(session.process_async())
      self.assertEqual(cm.exception.status_code, _StatusCode.UNAVAILABLE)

      # Flush error
      session.reset()
      session.input_source.push_text("fail_on_flush")
      session.input_source.push_end_of_input()
      self.assertEqual(session.process_next(), litert_omni.EndOfOutput())
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected flush failure"
      ) as cm:
        session.flush()
      self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

  def test_emit_then_fail_sync_and_async(self):
    with (
        litert_omni.Engine("fake-error") as engine,
        engine.create_session() as session,
    ):
      # Sync: first item succeeds, next raises DATA_LOSS.
      session.input_source.push_text("emit_then_fail")
      session.input_source.push_end_of_input()
      self.assertEqual(
          session.process_next(),
          litert_omni.TextOutput(confirmed_text="before_error"),
      )
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected mid-stream failure"
      ) as cm:
        session.process_next()
      self.assertEqual(cm.exception.status_code, _StatusCode.DATA_LOSS)

      # Async: yields "before_error", then raises DATA_LOSS.
      session.reset()
      session.input_source.push_text("emit_then_fail")
      session.input_source.push_end_of_input()
      stream = session.process_async()
      self.assertEqual(
          next(stream), litert_omni.TextOutput(confirmed_text="before_error")
      )
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "Injected mid-stream failure"
      ) as cm:
        next(stream)
      self.assertEqual(cm.exception.status_code, _StatusCode.DATA_LOSS)

  def test_null_output_handle_raises_internal(self):
    fake_lib = mock.MagicMock()
    fake_lib.litert_omni_session_process_next.return_value = int(_StatusCode.OK)
    fake_lib.litert_omni_session_flush.return_value = int(_StatusCode.OK)
    fake_lib.litert_omni_input_source_create.side_effect = (
        lambda out_ptr: (
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p)).__setitem__(
                0, 1
            ),
            int(_StatusCode.OK),
        )[1]
    )
    with mock.patch.object(
        litert_omni.input_source, "_get_lib", return_value=fake_lib
    ):
      source = litert_omni.InputSource()
    session = litert_omni.Session(
        fake_lib, 10, engine=None, input_source=source, owns_input_source=True
    )
    try:
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "returned a null handle"
      ) as cm:
        session.process_next()
      self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "returned a null handle"
      ) as cm:
        session.flush()
      self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)
    finally:
      session.close()


if __name__ == "__main__":
  absltest.main()
