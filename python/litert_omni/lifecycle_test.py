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

"""Tests for Engine, Session, InputSource, and async stream lifecycles."""

import ctypes
import gc
import itertools
import pathlib
import threading
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized

import litert_omni
from litert_omni import _ffi
from litert_omni import _lifecycle
from litert_omni import input_source as input_source_lib
from litert_omni import session as session_lib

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


class _FakeOmniLib:
  """Fake C library keeping only weak references to stream callbacks."""

  def __init__(self) -> None:
    self.callbacks: list[weakref.WeakMethod[Any]] = []
    self.reset_calls: list[int] = []
    self.reset_threads: list[str] = []
    self.reset_event = threading.Event()
    self.deleted_sessions: list[int] = []
    self.deleted_sources: list[int] = []
    self.deleted_engines: list[int] = []
    self.delete_threads: list[str] = []
    self.delete_event = threading.Event()
    self.next_start_status = int(_StatusCode.OK)
    self.reset_status = int(_StatusCode.OK)
    self.first_chunks: list[dict[str, Any]] = []
    self.on_chunk_read = None
    self._chunks: dict[int, dict[str, Any]] = {}
    self._next_handle = 100

  def litert_omni_get_last_error_message(self) -> bytes:
    return b"fake error"

  def litert_omni_input_source_create(self, out_ptr) -> int:
    self._next_handle += 1
    ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = self._next_handle
    return int(_StatusCode.OK)

  def litert_omni_input_source_delete(self, ptr: int) -> None:
    self.deleted_sources.append(ptr)
    self.delete_threads.append(threading.current_thread().name)
    self.delete_event.set()

  def litert_omni_engine_delete(self, ptr: int) -> None:
    self.deleted_engines.append(ptr)
    self.delete_threads.append(threading.current_thread().name)
    self.delete_event.set()

  def litert_omni_session_process_async(
      self, ptr: int, callback: Any, unused_data: Any
  ) -> int:
    del ptr, unused_data
    status = self.next_start_status
    self.next_start_status = int(_StatusCode.OK)
    if status != int(_StatusCode.OK):
      return status
    self.callbacks.append(weakref.WeakMethod(callback))
    chunks, self.first_chunks = self.first_chunks, []
    for chunk in chunks:
      self.send_chunk(chunk)
    return int(_StatusCode.OK)

  def litert_omni_session_process_next(self, ptr: int, out_ptr: Any) -> int:
    del ptr, out_ptr
    return int(_StatusCode.NOT_FOUND)

  def litert_omni_session_flush(self, ptr: int, out_ptr: Any) -> int:
    del ptr
    ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 999
    return int(_StatusCode.OK)

  def litert_omni_output_delete(self, ptr: int) -> None:
    del ptr

  def litert_omni_session_reset(self, ptr: int) -> int:
    self.reset_calls.append(ptr)
    self.reset_threads.append(threading.current_thread().name)
    self.reset_event.set()
    return self.reset_status

  def litert_omni_session_delete(self, ptr: int) -> None:
    self.deleted_sessions.append(ptr)
    self.delete_threads.append(threading.current_thread().name)
    self.delete_event.set()

  def send_chunk(self, chunk: dict[str, Any], stream_index: int = -1) -> None:
    callback = self.callbacks[stream_index]()
    assert callback is not None, "The stream callback was freed prematurely."
    chunk_ptr = len(self._chunks) + 1
    self._chunks[chunk_ptr] = chunk
    callback(None, chunk_ptr)

  def get_checked(
      self, lib: Any, name: str, out_type: Any, chunk_ptr: int
  ) -> Any:
    del lib, out_type
    chunk = self._chunks[chunk_ptr]
    if name == "litert_omni_stream_chunk_is_final":
      if self.on_chunk_read is not None:
        hook, self.on_chunk_read = self.on_chunk_read, None
        hook()
      return chunk.get("is_final", False)
    if name == "litert_omni_stream_chunk_get_error":
      err = chunk.get("error")
      if isinstance(err, str):
        return err.encode("utf-8")
      return err
    if name == "litert_omni_stream_chunk_get_status_code":
      return chunk.get("status_code", int(_StatusCode.OK))
    if name == "litert_omni_stream_chunk_get_output":
      return chunk_ptr if "output" in chunk else None
    raise AssertionError(f"Unexpected get_checked call: {name}")

  def read_output(self, lib: Any, output_ptr: int) -> litert_omni.Output:
    del lib
    if output_ptr == 999:
      return litert_omni.EndOfOutput()
    val = self._chunks[output_ptr]["output"]
    if isinstance(val, bytes):
      return litert_omni.TextOutput(confirmed_text=val.decode("utf-8"))
    return val


class FakeLibLifecycleTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.lib = _FakeOmniLib()
    self.enter_context(
        mock.patch.object(
            input_source_lib, "_get_lib", return_value=self.lib
        )
    )
    self.enter_context(
        mock.patch.object(
            session_lib, "get_checked", side_effect=self.lib.get_checked
        )
    )
    self.enter_context(
        mock.patch.object(
            session_lib, "read_output", side_effect=self.lib.read_output
        )
    )
    self.enter_context(
        mock.patch.object(
            session_lib, "STREAM_CALLBACK_TYPE", lambda cb: cb
        )
    )
    self.source = litert_omni.InputSource()
    self.session = litert_omni.Session(
        self.lib,
        session_ptr=1,
        engine=None,
        input_source=self.source,
        owns_input_source=True,
    )

  def tearDown(self):
    self.session.close()
    super().tearDown()

  @parameterized.named_parameters(
      ("reset", lambda s: s.reset()),
      ("process_next", lambda s: s.process_next()),
      ("flush", lambda s: s.flush()),
      ("close", lambda s: s.close()),
  )
  def test_callback_stays_pinned_after_final_error_until_stopping_call(
      self, stop_fn
  ):
    # Omni allows a trailing non-final chunk to race after a final error chunk.
    self.lib.first_chunks = [
        {
            "is_final": True,
            "error": "INTERNAL: worker error",
            "status_code": int(_StatusCode.INTERNAL),
        }
    ]
    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      list(self.session.process_async())
    self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

    # Callback must STILL be alive after the final chunk!
    gc.collect()
    self.assertIsNotNone(self.lib.callbacks[0]())

    # Trailing non-final chunk delivered after the final error must not UAF.
    self.lib.send_chunk(
        {"output": litert_omni.TextOutput(confirmed_text="late")},
        stream_index=0,
    )

    # Only after a native stopping call returns is the callback released.
    stop_fn(self.session)
    gc.collect()
    self.assertIsNone(self.lib.callbacks[0]())

  def test_subsequent_process_async_releases_prior_completed_callback(self):
    self.lib.first_chunks = [{"is_final": True}]
    self.assertEqual(list(self.session.process_async()), [])
    gc.collect()
    self.assertIsNotNone(self.lib.callbacks[0]())

    # Starting a new stream drains the old scheduler and releases callback 0.
    self.lib.first_chunks = [{"is_final": True}]
    self.assertEqual(list(self.session.process_async()), [])
    gc.collect()
    self.assertIsNone(self.lib.callbacks[0]())
    self.assertIsNotNone(self.lib.callbacks[1]())

  def test_failed_process_async_start_preserves_existing_pinned_stream(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="c0")}
    ]
    stream = self.session.process_async()
    self.assertEqual(next(stream), litert_omni.TextOutput(confirmed_text="c0"))

    # Second concurrent process_async fails with ALREADY_EXISTS.
    self.lib.next_start_status = int(_StatusCode.ALREADY_EXISTS)
    with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
      next(self.session.process_async())
    self.assertEqual(cm.exception.status_code, _StatusCode.ALREADY_EXISTS)

    # Original stream callback is STILL pinned and delivers the rest cleanly.
    gc.collect()
    self.assertIsNotNone(self.lib.callbacks[0]())
    self.lib.send_chunk(
        {"output": litert_omni.TextOutput(confirmed_text="c1")}, stream_index=0
    )
    self.lib.send_chunk({"is_final": True}, stream_index=0)
    self.assertEqual(
        list(stream), [litert_omni.TextOutput(confirmed_text="c1")]
    )

  def test_keyboard_interrupt_during_process_async_start_pins_and_resets(self):
    callback_alive_during_reset = []
    orig_reset = self.lib.litert_omni_session_reset

    def reset_checking_pin(ptr: int) -> int:
      gc.collect()
      callback_alive_during_reset.append(self.lib.callbacks[0]() is not None)
      return orig_reset(ptr)

    def interrupt_after_register(
        ptr: int, callback: Any, unused_data: Any
    ) -> int:
      del ptr, unused_data
      self.lib.callbacks.append(weakref.WeakMethod(callback))
      raise KeyboardInterrupt("simulated Ctrl-C")

    with (
        mock.patch.object(
            self.lib,
            "litert_omni_session_process_async",
            side_effect=interrupt_after_register,
        ),
        mock.patch.object(
            self.lib,
            "litert_omni_session_reset",
            side_effect=reset_checking_pin,
        ),
    ):
      with self.assertRaises(KeyboardInterrupt):
        next(self.session.process_async())

    self.assertEqual(callback_alive_during_reset, [True])
    self.assertEqual(self.lib.reset_calls, [1])
    gc.collect()
    self.assertIsNone(self.lib.callbacks[0]())

    # Session is cleanly reusable after the interrupted start.
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="recovered")},
        {"is_final": True},
    ]
    self.assertEqual(
        list(self.session.process_async()),
        [litert_omni.TextOutput(confirmed_text="recovered")],
    )

  def test_python_exception_during_process_async_start_unpins_without_reset(
      self,
  ):
    def raise_os_error(ptr: int, callback: Any, unused_data: Any) -> int:
      del ptr, unused_data
      self.lib.callbacks.append(weakref.WeakMethod(callback))
      raise OSError("ctypes failure")

    with mock.patch.object(
        self.lib,
        "litert_omni_session_process_async",
        side_effect=raise_os_error,
    ):
      with self.assertRaisesRegex(OSError, "ctypes failure"):
        next(self.session.process_async())

    self.assertEmpty(self.lib.reset_calls)
    gc.collect()
    self.assertIsNone(self.lib.callbacks[0]())

  def test_breaking_out_of_stream_resets_silently(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="first")}
    ]
    collected = []
    for item in self.session.process_async():
      collected.append(item)
      break

    self.assertEqual(
        collected, [litert_omni.TextOutput(confirmed_text="first")]
    )
    self.assertEqual(self.lib.reset_calls, [1])
    gc.collect()
    self.assertIsNone(self.lib.callbacks[0]())

  @parameterized.named_parameters(
      ("reset", lambda s: s.reset()),
      ("process_next", lambda s: s.process_next()),
      ("flush", lambda s: s.flush()),
      ("close", lambda s: s.close()),
  )
  def test_external_stop_during_stream_raises_cancelled(self, stop_fn):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="partial")}
    ]
    stream = self.session.process_async()
    self.assertEqual(
        next(stream), litert_omni.TextOutput(confirmed_text="partial")
    )

    stop_fn(self.session)
    with self.assertRaisesRegex(
        litert_omni.LiteRtOmniError, "interrupted before completion"
    ) as cm:
      list(stream)
    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)

  def test_completed_stream_does_not_reset_on_close(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="only")},
        {"is_final": True},
    ]
    stream = self.session.process_async()
    self.assertEqual(
        list(stream), [litert_omni.TextOutput(confirmed_text="only")]
    )
    stream.close()
    self.assertEmpty(self.lib.reset_calls)

  def test_abandoned_old_stream_close_does_not_reset_newer_stream(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="old")}
    ]
    old_stream = self.session.process_async()
    self.assertEqual(
        next(old_stream), litert_omni.TextOutput(confirmed_text="old")
    )

    self.session.reset()
    self.assertEqual(self.lib.reset_calls, [1])

    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="new")}
    ]
    new_stream = self.session.process_async()
    self.assertEqual(
        next(new_stream), litert_omni.TextOutput(confirmed_text="new")
    )

    # Closing the abandoned old_stream must NOT reset new_stream.
    old_stream.close()
    self.assertEqual(self.lib.reset_calls, [1])

    self.lib.send_chunk({"is_final": True}, stream_index=1)
    self.assertEqual(list(new_stream), [])

  def test_final_chunk_decode_error_propagates(self):
    self.lib.first_chunks = [{"output": b"\xff\xfe", "is_final": True}]
    stream = self.session.process_async()
    with self.assertRaises(UnicodeDecodeError):
      next(stream)
    self.assertEmpty(self.lib.reset_calls)

  def test_read_chunk_exception_propagates_via_queue(self):
    stream = _lifecycle.OmniStream(
        read_chunk=lambda _: (_ for _ in ()).throw(ValueError("bad chunk"))
    )
    stream.callback(None, 1)
    item, is_final = stream.queue.get()
    self.assertIsInstance(item, ValueError)
    self.assertTrue(is_final)

  def test_stop_stream_early_inside_callback_runs_off_callback_thread(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="a")}
    ]
    stream1 = self.session.process_async()
    next(stream1)

    other_source = litert_omni.InputSource()
    other_session = litert_omni.Session(
        self.lib,
        session_ptr=2,
        engine=None,
        input_source=other_source,
        owns_input_source=True,
    )
    try:
      self.lib.first_chunks = [
          {"output": litert_omni.TextOutput(confirmed_text="b")}
      ]
      other_stream = other_session.process_async()
      next(other_stream)

      self.lib.reset_event.clear()
      self.lib.on_chunk_read = other_stream.close
      self.lib.send_chunk(
          {"output": litert_omni.TextOutput(confirmed_text="trigger")},
          stream_index=0,
      )

      self.assertTrue(self.lib.reset_event.wait(timeout=10))
      self.assertEqual(self.lib.reset_calls, [2])
      self.assertNotEqual(
          self.lib.reset_threads, [threading.current_thread().name]
      )
    finally:
      other_session.close()
      stream1.close()

  def test_close_inside_callback_deletes_off_callback_thread(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="a")}
    ]
    stream1 = self.session.process_async()
    next(stream1)

    other_source = litert_omni.InputSource()
    other_session = litert_omni.Session(
        self.lib,
        session_ptr=2,
        engine=None,
        input_source=other_source,
        owns_input_source=True,
    )

    self.lib.delete_event.clear()
    self.lib.on_chunk_read = other_session.close
    self.lib.send_chunk(
        {"output": litert_omni.TextOutput(confirmed_text="trigger")},
        stream_index=0,
    )

    self.assertTrue(self.lib.delete_event.wait(timeout=10))
    self.assertIn(2, self.lib.deleted_sessions)
    self.assertNotEqual(
        self.lib.delete_threads[0], threading.current_thread().name
    )
    stream1.close()

  def test_reset_error_during_early_stop_logs_instead_of_raising(self):
    self.lib.first_chunks = [
        {"output": litert_omni.TextOutput(confirmed_text="a")}
    ]
    self.lib.reset_status = int(_StatusCode.INTERNAL)
    stream = self.session.process_async()
    next(stream)

    with self.assertLogs(level="ERROR") as logs:
      stream.close()
    self.assertIn("Failed to reset Session", "\n".join(logs.output))

  def test_failed_constructor_close_skips_native_delete(self):
    self.lib.delete_event.clear()
    with mock.patch.object(
        self.lib,
        "litert_omni_input_source_create",
        return_value=int(_StatusCode.INTERNAL),
    ):
      with self.assertRaises(litert_omni.LiteRtOmniError):
        litert_omni.InputSource()
    gc.collect()
    self.assertEmpty(self.lib.deleted_sources)

  @parameterized.parameters(
      litert_omni.Engine,
      litert_omni.Session,
      litert_omni.InputSource,
  )
  def test_close_is_safe_on_partially_initialized_objects(self, cls: type[Any]):
    # Simulates __del__ running after __init__ failed before _state_lock.
    uninit = object.__new__(cls)
    uninit.close()
    uninit.__del__()


class RealLifecycleTest(parameterized.TestCase):

  def test_early_break_and_close_on_slow_stream_keeps_session_reusable(self):
    with (
        litert_omni.Engine("fake-error") as engine,
        engine.create_session() as session,
    ):
      session.input_source.push_text("slow_stream")
      session.input_source.push_end_of_input()

      first_items = []
      for item in session.process_async():
        first_items.append(item)
        break
      self.assertEqual(
          first_items, [litert_omni.TextOutput(confirmed_text="chunk_0")]
      )

      # Session was reset on early break and is immediately reusable.
      session.input_source.push_text("after_break")
      session.input_source.push_end_of_input()
      self.assertEqual(
          list(session.process_async()),
          [litert_omni.TextOutput(confirmed_text="after_break")],
      )

      # Also test explicit generator .close().
      session.reset()
      session.input_source.push_text("slow_stream")
      session.input_source.push_end_of_input()
      stream = session.process_async()
      self.assertEqual(
          next(stream), litert_omni.TextOutput(confirmed_text="chunk_0")
      )
      stream.close()

      session.input_source.push_text("after_close")
      session.input_source.push_end_of_input()
      self.assertEqual(
          session.process_next(),
          litert_omni.TextOutput(confirmed_text="after_close"),
      )

  def _assert_completed_or_cancelled(self, stream) -> None:
    # A fast worker may have delivered all 20 chunks + EOS before stop ran;
    # otherwise the interrupted iterator MUST raise CANCELLED (never silently
    # truncate).
    caught: litert_omni.LiteRtOmniError | None = None
    remaining = None
    try:
      remaining = list(stream)
    except litert_omni.LiteRtOmniError as err:
      caught = err
    if caught is not None:
      self.assertEqual(caught.status_code, _StatusCode.CANCELLED)
    else:
      self.assertIsNotNone(remaining)
      self.assertLen(remaining, 19)

  def test_session_close_and_reset_during_slow_stream_wake_consumer(self):
    with litert_omni.Engine("fake-error") as engine:
      # Case 1: session.reset() while consumer reads slow_stream.
      with engine.create_session() as session:
        session.input_source.push_text("slow_stream")
        session.input_source.push_end_of_input()
        stream = session.process_async()
        self.assertEqual(
            next(stream), litert_omni.TextOutput(confirmed_text="chunk_0")
        )
        session.reset()
        self._assert_completed_or_cancelled(stream)

        session.input_source.push_text("reused")
        session.input_source.push_end_of_input()
        self.assertEqual(
            session.process_next(),
            litert_omni.TextOutput(confirmed_text="reused"),
        )

      # Case 2: session.close() while consumer reads slow_stream.
      session = engine.create_session()
      session.input_source.push_text("slow_stream")
      session.input_source.push_end_of_input()
      stream = session.process_async()
      self.assertEqual(
          next(stream), litert_omni.TextOutput(confirmed_text="chunk_0")
      )
      session.close()
      self._assert_completed_or_cancelled(stream)

      # Case 3: process_next() and flush() stop an active stream cleanly.
      with engine.create_session() as session2:
        session2.input_source.push_text("slow_stream")
        session2.input_source.push_end_of_input()
        stream2 = session2.process_async()
        self.assertEqual(
            next(stream2), litert_omni.TextOutput(confirmed_text="chunk_0")
        )
        _ = session2.process_next()
        self._assert_completed_or_cancelled(stream2)

        session2.reset()
        session2.input_source.push_text("slow_stream")
        session2.input_source.push_end_of_input()
        stream3 = session2.process_async()
        self.assertEqual(
            next(stream3), litert_omni.TextOutput(confirmed_text="chunk_0")
        )
        self.assertIsInstance(session2.flush(), litert_omni.Output)
        self._assert_completed_or_cancelled(stream3)

  @parameterized.parameters(
      *itertools.permutations(("engine", "session", "source"))
  )
  def test_arbitrary_close_order(self, first: str, second: str, third: str):
    engine = litert_omni.Engine("fake-any2any")
    source = litert_omni.InputSource()
    session = engine.create_session(source)

    handles = {"engine": engine, "session": session, "source": source}
    closed: set[str] = set()

    for name in (first, second, third):
      handles[name].close()
      # Idempotent second close.
      handles[name].close()
      closed.add(name)

      # Closing Engine first must leave an open Session functional.
      if (
          "engine" in closed
          and "session" not in closed
          and "source" not in closed
      ):
        source.push_text("alive")
        source.push_end_of_input()
        self.assertEqual(
            session.process_next(),
            litert_omni.TextOutput(confirmed_text="echo:alive"),
        )

      # Closing Session before explicit InputSource must make subsequent
      # InputSource operations fail safely with FAILED_PRECONDITION.
      if "session" in closed and "source" not in closed:
        with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
          source.push_text("after_session_close")
        self.assertEqual(
            cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
        )
        with self.assertRaises(litert_omni.LiteRtOmniError) as cm:
          source.reset()
        self.assertEqual(
            cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
        )

  def test_implicit_input_source_is_closed_with_session(self):
    with litert_omni.Engine("fake-any2any") as engine:
      session = engine.create_session()
      source = session.input_source
      session.close()

      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "^InputSource is closed.$"
      ) as cm:
        source.push_text("after_close")
      self.assertEqual(
          cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
      )

  def test_explicit_input_source_rejects_double_bind(self):
    with (
        litert_omni.Engine("fake-any2any") as engine,
        litert_omni.InputSource() as source,
        engine.create_session(source) as session,
    ):
      self.assertIs(session.input_source, source)
      with self.assertRaisesRegex(
          litert_omni.LiteRtOmniError, "already bound"
      ) as cm:
        engine.create_session(source)
      self.assertEqual(
          cm.exception.status_code, _StatusCode.FAILED_PRECONDITION
      )

  def test_cyclic_gc_cleans_up_native_handles(self):
    lib = _ffi._get_lib()
    deleted_sessions: list[int] = []
    deleted_engines: list[int] = []
    real_session_del = lib.litert_omni_session_delete
    real_engine_del = lib.litert_omni_engine_delete

    def wrap_session_del(ptr):
      deleted_sessions.append(ptr)
      return real_session_del(ptr)

    def wrap_engine_del(ptr):
      deleted_engines.append(ptr)
      return real_engine_del(ptr)

    class _CycleHolder:

      def __init__(self, eng, sess):
        self.engine = eng
        self.session = sess
        self.self_ref = self

    engine = litert_omni.Engine("fake-any2any")
    session = engine.create_session()
    target_engine_ptr = engine._ptr
    target_session_ptr = session._ptr
    holder = _CycleHolder(engine, session)

    with (
        mock.patch.object(lib, "litert_omni_session_delete", wrap_session_del),
        mock.patch.object(lib, "litert_omni_engine_delete", wrap_engine_del),
    ):
      del holder, session, engine
      gc.collect()

    self.assertIn(target_session_ptr, deleted_sessions)
    self.assertIn(target_engine_ptr, deleted_engines)

  def test_concurrent_reset_and_close_is_safe(self):
    with litert_omni.Engine("fake-error") as engine:
      for _ in range(10):
        session = engine.create_session()
        session.input_source.push_text("slow_stream")
        session.input_source.push_end_of_input()
        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def _run(fn, b, errs):
          try:
            b.wait(timeout=5)
            fn()
          except litert_omni.LiteRtOmniError as err:
            if err.status_code != _StatusCode.FAILED_PRECONDITION:
              errs.append(err)
          except BaseException as exc:  # pylint: disable=broad-exception-caught
            errs.append(exc)

        t_reset = threading.Thread(
            target=_run, args=(session.reset, barrier, errors)
        )
        t_close = threading.Thread(
            target=_run, args=(session.close, barrier, errors)
        )
        t_reset.start()
        t_close.start()
        t_reset.join(timeout=10)
        t_close.join(timeout=10)

        self.assertFalse(t_reset.is_alive())
        self.assertFalse(t_close.is_alive())
        self.assertEmpty(errors)


if __name__ == "__main__":
  absltest.main()
