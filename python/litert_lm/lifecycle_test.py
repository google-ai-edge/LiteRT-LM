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

"""Tests for the lifecycle of conversations, sessions and their streams."""

import gc
import json
import pathlib
import threading
from typing import Any
from unittest import mock
import weakref

from absl import flags
from absl.testing import absltest

import litert_lm

FLAGS = flags.FLAGS

_ANSWER = {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
_TEXT_CHUNK = {"text": json.dumps(_ANSWER)}
_FINAL_CHUNK = {"is_final": True, "finish_reason": "stop"}
_CANCELLED_CHUNK = {
    "error": "CANCELLED.",
    "status_code": int(litert_lm.StatusCode.CANCELLED),
}


class _FakeLib:
  """A fake C library whose streams are driven by the test.

  Like the native library, it doesn't keep the stream callbacks alive: it only
  keeps weak references to them.
  """

  def __init__(self):
    self.callbacks: list[weakref.WeakMethod[Any]] = []
    self.cancelled: list[int] = []
    self.cancelled_event = threading.Event()
    self.cancel_threads: list[str] = []
    self.deleted: list[int] = []
    self.deleted_event = threading.Event()
    self.delete_threads: list[str] = []
    self.on_start = None
    self.on_cancel = None
    self.on_chunk_read = None
    # The chunks sent when the next stream starts.
    self.first_chunks: list[dict[str, Any]] = []
    self._chunks: dict[int, dict[str, Any]] = {}

  def _start_stream(self, callback) -> int:
    if self.on_start is not None:
      self.on_start()
    self.callbacks.append(weakref.WeakMethod(callback))
    first_chunks, self.first_chunks = self.first_chunks, []
    for chunk in first_chunks:
      self.send_chunk(chunk)
    return 0

  def litert_lm_conversation_send_message_stream(
      self, ptr, msg, ctx, args, callback, data
  ):
    del ptr, msg, ctx, args, data  # Unused.
    return self._start_stream(callback)

  def litert_lm_session_run_decode_async(self, ptr, callback, data):
    del ptr, data  # Unused.
    return self._start_stream(callback)

  def _cancel(self, ptr):
    if self.on_cancel is not None:
      self.on_cancel()
    self.cancelled.append(ptr)
    self.cancel_threads.append(threading.current_thread().name)
    self.cancelled_event.set()
    return 0

  litert_lm_conversation_cancel_process = _cancel
  litert_lm_session_cancel_process = _cancel

  def _delete(self, ptr):
    self.deleted.append(ptr)
    self.delete_threads.append(threading.current_thread().name)
    self.deleted_event.set()

  litert_lm_conversation_delete = _delete
  litert_lm_session_delete = _delete

  def send_chunk(self, chunk: dict[str, Any], stream_index: int = -1) -> None:
    """Calls the callback of a stream with `chunk`, like the native library."""
    callback = self.callbacks[stream_index]()
    assert callback is not None, "The stream callback was freed."
    chunk_ptr = len(self._chunks) + 1
    self._chunks[chunk_ptr] = chunk
    callback(None, chunk_ptr)

  def get_checked(self, lib, name, restype, chunk_ptr):
    del lib, restype  # Unused.
    chunk = self._chunks[chunk_ptr]

    def encode(value):
      if isinstance(value, bytes):
        return value
      return value.encode() if value is not None else None

    match name:
      case "litert_lm_stream_chunk_get_error":
        return encode(chunk.get("error"))
      case "litert_lm_stream_chunk_get_status_code":
        return chunk.get("status_code", int(litert_lm.StatusCode.OK))
      case "litert_lm_stream_chunk_get_text":
        return encode(chunk.get("text"))
      case "litert_lm_stream_chunk_is_final":
        if self.on_chunk_read is not None:
          hook, self.on_chunk_read = self.on_chunk_read, None
          hook()
        return chunk.get("is_final", False)
      case "litert_lm_stream_chunk_get_finish_reason":
        return encode(chunk.get("finish_reason"))
      case "litert_lm_stream_chunk_get_executor_stats_json":
        return None
      case _:
        raise ValueError(f"Unexpected call to {name}")


class _FakeLibTestBase(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.lib = _FakeLib()
    for module in (litert_lm.conversation, litert_lm.session):
      self.enter_context(
          mock.patch.object(module, "get_checked", self.lib.get_checked)
      )
      # Calls the callbacks directly instead of through ctypes. Not a mock,
      # which would keep the callbacks alive in its call history.
      self.enter_context(
          mock.patch.object(module, "STREAM_CALLBACK_TYPE", lambda cb: cb)
      )

  def _assert_failed_precondition(self, fn, *args):
    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "was cancelled"
    ) as cm:
      fn(*args)
    self.assertEqual(
        cm.exception.status_code, litert_lm.StatusCode.FAILED_PRECONDITION
    )


class ConversationLifecycleTest(_FakeLibTestBase):

  def setUp(self):
    super().setUp()
    self.conv = litert_lm.Conversation(self.lib, conv_ptr=1)
    self.enter_context(
        mock.patch.object(self.conv, "_create_optional_args", return_value=None)
    )

  def test_closing_stream_early_cancels_it_silently(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream = self.conv.send_message_stream("Hi")

    first = next(stream)
    stream.close()

    self.assertEqual(first.to_json(), _ANSWER)
    self.assertEqual(self.lib.cancelled, [1])

  def test_breaking_out_of_stream_cancels_it(self):
    self.lib.first_chunks = [_TEXT_CHUNK]

    for _ in self.conv.send_message_stream("Hi"):
      break

    self.assertEqual(self.lib.cancelled, [1])

  def test_completed_stream_is_not_cancelled(self):
    self.lib.first_chunks = [_TEXT_CHUNK, _FINAL_CHUNK]
    stream = self.conv.send_message_stream("Hi")

    messages = list(stream)

    self.assertLen(messages, 2)
    self.assertEqual(messages[-1].finish_reason, "stop")
    self.assertEmpty(self.lib.cancelled)

  def test_stream_after_final_chunk_is_not_cancelled_when_closed(self):
    self.lib.first_chunks = [_TEXT_CHUNK, _FINAL_CHUNK]
    stream = self.conv.send_message_stream("Hi")

    next(stream)
    # The native stream ended, although the caller didn't read its end.
    next(stream)
    stream.close()

    self.assertEmpty(self.lib.cancelled)

  def test_abandoned_stream_keeps_its_callback_until_final_chunk(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream = self.conv.send_message_stream("Hi")
    next(stream)
    del stream
    gc.collect()

    # The native library can still call the callback after the stream is gone.
    self.lib.send_chunk(_CANCELLED_CHUNK, stream_index=0)
    # Starting another stream releases the callbacks of the streams that ended.
    other_conv = litert_lm.Conversation(self.lib, conv_ptr=2)
    self.enter_context(
        mock.patch.object(
            other_conv, "_create_optional_args", return_value=None
        )
    )
    self.lib.first_chunks = [_FINAL_CHUNK]
    list(other_conv.send_message_stream("Hi"))

    self.assertIsNone(self.lib.callbacks[0]())

  def test_cancel_process_during_stream_raises_cancelled(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream = self.conv.send_message_stream("Hi")
    next(stream)

    self.conv.cancel_process()
    self.lib.send_chunk(_CANCELLED_CHUNK)

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      list(stream)
    self.assertEqual(cm.exception.status_code, litert_lm.StatusCode.CANCELLED)
    self.assertEqual(self.lib.cancelled, [1])

  def test_cancel_process_after_close_has_no_effect(self):
    self.conv.close()

    self.conv.cancel_process()

    self.assertEmpty(self.lib.cancelled)

  def test_final_chunk_decode_error_still_finishes_stream(self):
    # Return invalid UTF-8 on a final chunk so _read_stream_chunk raises
    # UnicodeDecodeError after reading is_final=True.
    self.lib.first_chunks = [{"text": b"\xff\xfe", "is_final": True}]
    stream = self.conv.send_message_stream("Hi")
    with self.assertRaises(UnicodeDecodeError):
      next(stream)
    self.conv.close()
    # Stream finished cleanly despite the decode error, so native delete ran.
    self.assertEqual(self.lib.deleted, [1])

  def test_close_is_idempotent(self):
    self.conv.close()
    self.conv.close()

    self.assertEqual(self.lib.deleted, [1])
    with self.assertRaisesRegex(RuntimeError, "Conversation is closed."):
      self.conv.send_message("Hi")

  def test_close_after_cancel_deletes(self):
    self.conv.cancel_process()

    self.conv.close()

    self.assertEqual(self.lib.deleted, [1])

  def test_close_during_stream_cancels_and_deletes_after_final_chunk(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream = self.conv.send_message_stream("Hi")
    next(stream)

    self.conv.close()

    self.assertEqual(self.lib.cancelled, [1])
    self.assertEmpty(self.lib.deleted)
    self.lib.send_chunk(_CANCELLED_CHUNK)
    self.assertTrue(self.lib.deleted_event.wait(timeout=10))
    self.assertEqual(self.lib.deleted, [1])
    # Not on the thread of the stream callback.
    self.assertNotEqual(
        self.lib.delete_threads, [threading.current_thread().name]
    )
    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      list(stream)
    self.assertEqual(cm.exception.status_code, litert_lm.StatusCode.CANCELLED)

  def test_del_during_stream_doesnt_raise(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream = self.conv.send_message_stream("Hi")
    next(stream)

    self.conv.__del__()
    self.conv.__del__()

    self.assertEqual(self.lib.cancelled, [1])
    stream.close()

  def test_start_stream_serialized_with_cancel_process(self):
    # Case 1: start enters native_lock first; cancel waits until start finishes.
    call_order: list[str] = []
    in_start = threading.Event()
    release_start = threading.Event()

    def _on_start():
      call_order.append("start")
      in_start.set()
      self.assertTrue(release_start.wait(timeout=10))

    def _on_cancel():
      call_order.append("cancel")

    self.lib.on_start = _on_start
    self.lib.on_cancel = _on_cancel
    self.lib.first_chunks = [_TEXT_CHUNK]

    held_streams = []

    def _start_and_hold():
      stream = self.conv.send_message_stream("Hi")
      held_streams.append(stream)
      next(stream)

    t_start = threading.Thread(target=_start_and_hold)
    t_start.start()
    self.assertTrue(in_start.wait(timeout=10))

    t_cancel = threading.Thread(target=self.conv.cancel_process)
    t_cancel.start()
    # Release start; cancel must run strictly after start.
    release_start.set()
    t_start.join(timeout=10)
    t_cancel.join(timeout=10)
    self.assertFalse(t_start.is_alive())
    self.assertFalse(t_cancel.is_alive())
    self.assertEqual(call_order, ["start", "cancel"])
    self.assertLen(held_streams, 1)

    # Case 2: close() holds native_lock first; start must fail and never invoke
    # the native streaming function.
    other_conv = litert_lm.Conversation(self.lib, conv_ptr=2)
    self.enter_context(
        mock.patch.object(
            other_conv, "_create_optional_args", return_value=None
        )
    )
    in_delete = threading.Event()
    release_delete = threading.Event()
    start_called = False
    start_errors: list[BaseException] = []
    real_delete = self.lib._delete

    def _on_delete(ptr):
      if ptr == 2:
        in_delete.set()
        self.assertTrue(release_delete.wait(timeout=10))
      return real_delete(ptr)

    def _on_start_2():
      nonlocal start_called
      start_called = True

    self.lib.litert_lm_conversation_delete = _on_delete
    self.lib.on_cancel = None
    self.lib.on_start = _on_start_2

    t_close = threading.Thread(target=other_conv.close)
    t_close.start()
    self.assertTrue(in_delete.wait(timeout=10))

    def _try_start():
      try:
        next(other_conv.send_message_stream("Hi"))
      except BaseException as e:  # pylint: disable=broad-exception-caught
        start_errors.append(e)

    t_start_2 = threading.Thread(target=_try_start)
    t_start_2.start()
    release_delete.set()
    t_close.join(timeout=10)
    t_start_2.join(timeout=10)
    self.assertFalse(t_close.is_alive())
    self.assertFalse(t_start_2.is_alive())
    self.assertFalse(start_called)
    self.assertLen(start_errors, 1)
    self.assertIsInstance(start_errors[0], litert_lm.LiteRtLmError)
    self.assertEqual(
        start_errors[0].status_code, litert_lm.StatusCode.FAILED_PRECONDITION
    )

  def test_close_inside_stream_callback_cancels_off_callback_thread(self):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream1 = self.conv.send_message_stream("Hi")
    next(stream1)

    other_conv = litert_lm.Conversation(self.lib, conv_ptr=2)
    self.enter_context(
        mock.patch.object(
            other_conv, "_create_optional_args", return_value=None
        )
    )
    self.lib.first_chunks = [_TEXT_CHUNK]
    other_stream = other_conv.send_message_stream("Hi")
    next(other_stream)

    self.lib.on_chunk_read = other_conv.close
    self.lib.send_chunk(_TEXT_CHUNK, stream_index=0)

    self.assertTrue(self.lib.cancelled_event.wait(timeout=10))
    self.assertEqual(self.lib.cancelled, [2])
    self.assertNotEqual(
        self.lib.cancel_threads, [threading.current_thread().name]
    )
    self.assertIsNotNone(stream1)
    self.assertIsNotNone(other_stream)

  def test_stop_stream_early_inside_stream_callback_cancels_off_callback_thread(
      self,
  ):
    self.lib.first_chunks = [_TEXT_CHUNK]
    stream1 = self.conv.send_message_stream("Hi")
    next(stream1)

    other_conv = litert_lm.Conversation(self.lib, conv_ptr=2)
    self.enter_context(
        mock.patch.object(
            other_conv, "_create_optional_args", return_value=None
        )
    )
    self.lib.first_chunks = [_TEXT_CHUNK]
    other_stream = other_conv.send_message_stream("Hi")
    next(other_stream)

    self.lib.on_chunk_read = other_stream.close
    self.lib.send_chunk(_TEXT_CHUNK, stream_index=0)

    self.assertTrue(self.lib.cancelled_event.wait(timeout=10))
    self.assertEqual(self.lib.cancelled, [2])
    self.assertNotEqual(
        self.lib.cancel_threads, [threading.current_thread().name]
    )
    self.assertIsNotNone(stream1)


class SessionLifecycleTest(_FakeLibTestBase):

  def setUp(self):
    super().setUp()
    self.session = litert_lm.Session(self.lib, session_ptr=1)

  def test_closing_stream_early_cancels_it(self):
    self.lib.first_chunks = [{"text": "Hi"}]
    stream = self.session.run_decode_stream()

    first = next(stream)
    stream.close()

    self.assertEqual(first.texts, ["Hi"])
    self.assertEqual(self.lib.cancelled, [1])

  def test_completed_stream_is_not_cancelled(self):
    self.lib.first_chunks = [{"text": "Hi"}, {"is_final": True}]
    stream = self.session.run_decode_stream()

    responses = list(stream)

    self.assertEqual([r.texts for r in responses], [["Hi"]])
    self.assertEmpty(self.lib.cancelled)

  def test_close_is_idempotent(self):
    self.session.close()
    self.session.close()

    self.assertEqual(self.lib.deleted, [1])

  def test_close_during_stream_cancels_and_deletes_after_final_chunk(self):
    self.lib.first_chunks = [{"text": "Hi"}]
    stream = self.session.run_decode_stream()
    next(stream)

    self.session.close()

    self.assertEqual(self.lib.cancelled, [1])
    self.assertEmpty(self.lib.deleted)
    self.lib.send_chunk(_CANCELLED_CHUNK)
    self.assertTrue(self.lib.deleted_event.wait(timeout=10))
    self.assertEqual(self.lib.deleted, [1])


class EngineLifecycleTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.engine = litert_lm.Engine(
        str(
            pathlib.Path(FLAGS.test_srcdir)
            / "litert_lm/runtime/testdata/test_lm.litertlm"
        ),
        litert_lm.Backend.CPU(),
        max_num_tokens=10,
        cache_dir=":nocache",
    )

  def _assert_close_fails(self):
    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, r"1 open conversation\(s\) or session\(s\)"
    ) as cm:
      self.engine.close()
    self.assertEqual(
        cm.exception.status_code, litert_lm.StatusCode.FAILED_PRECONDITION
    )

  def test_close_with_open_conversation_raises(self):
    conversation = self.engine.create_conversation()

    self._assert_close_fails()

    conversation.close()
    self.engine.close()
    self.assertIsNone(self.engine._engine_ptr)

  def test_close_with_open_session_raises(self):
    session = self.engine.create_session()

    self._assert_close_fails()

    session.close()
    self.engine.close()

  def test_close_with_open_clone_raises(self):
    with self.engine.create_session() as session:
      clone = session.clone()

    self._assert_close_fails()

    clone.close()
    self.engine.close()

  def test_close_after_children_are_garbage_collected(self):
    self.engine.create_conversation()
    self.engine.create_session()
    gc.collect()

    self.engine.close()

  def test_close_is_idempotent(self):
    self.engine.close()
    self.engine.close()

  def test_del_with_open_conversation_doesnt_raise(self):
    conversation = self.engine.create_conversation()

    self.engine.__del__()

    # The engine wasn't deleted under its conversation.
    self.assertIsNotNone(conversation.send_message("Hello world!"))
    conversation.close()
    # Deferred deletion completes once the last child is closed.
    self.assertIsNone(self.engine._engine_ptr)
    self.engine.close()

  def test_cyclic_gc_deletes_child_before_engine(self):
    model_path = str(
        pathlib.Path(FLAGS.test_srcdir)
        / "litert_lm/runtime/testdata/test_lm.litertlm"
    )
    engine = litert_lm.Engine(
        model_path,
        litert_lm.Backend.CPU(),
        max_num_tokens=10,
        cache_dir=":nocache",
    )

    class _Holder:

      def __init__(self, eng):
        self.engine = eng
        self.conv = eng.create_conversation(tools=[self.my_tool])

      def my_tool(self) -> str:
        """Returns ok."""
        return "ok"

    holder = _Holder(engine)
    target_engine_ptr = engine._engine_ptr
    target_conv_ptr = holder.conv._native_ptr
    delete_order: list[str] = []

    real_conv_delete = engine._lib.litert_lm_conversation_delete
    real_engine_delete = engine._lib.litert_lm_engine_delete

    def _wrapped_conv_delete(ptr):
      if ptr == target_conv_ptr:
        delete_order.append("conversation")
      return real_conv_delete(ptr)

    def _wrapped_engine_delete(ptr):
      if ptr == target_engine_ptr:
        delete_order.append("engine")
      return real_engine_delete(ptr)

    with (
        mock.patch.object(
            engine._lib, "litert_lm_conversation_delete", _wrapped_conv_delete
        ),
        mock.patch.object(
            engine._lib, "litert_lm_engine_delete", _wrapped_engine_delete
        ),
    ):
      del holder
      del engine
      gc.collect()

    self.assertEqual(delete_order, ["conversation", "engine"])
    self.engine.close()

  def test_close_waits_for_conversation_closed_during_stream(self):
    conversation = self.engine.create_conversation()
    stream = conversation.send_message_stream("Hello world!")
    next(stream)

    conversation.close()
    self.engine.close()

    self.assertTrue(conversation._native_deleted.is_set())
    # Reading the rest of the stream raises CANCELLED if interrupted, or
    # finishes normally if the short decode completed before close().
    try:
      list(stream)
    except litert_lm.LiteRtLmError as e:
      self.assertEqual(e.status_code, litert_lm.StatusCode.CANCELLED)

  def test_close_inside_stream_callback_defers_deletion(self):
    fake_lib = _FakeLib()
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "get_checked", fake_lib.get_checked
        )
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "STREAM_CALLBACK_TYPE", lambda cb: cb
        )
    )
    conversation = litert_lm.Conversation(
        fake_lib, conv_ptr=1, engine=self.engine
    )
    self.enter_context(
        mock.patch.object(
            conversation, "_create_optional_args", return_value=None
        )
    )
    fake_lib.first_chunks = [_TEXT_CHUNK]
    stream = conversation.send_message_stream("Hi")
    next(stream)

    target_engine_ptr = self.engine._engine_ptr
    engine_deleted = threading.Event()
    real_engine_delete = self.engine._lib.litert_lm_engine_delete

    def _wrapped_engine_delete(ptr):
      try:
        return real_engine_delete(ptr)
      finally:
        if ptr == target_engine_ptr:
          engine_deleted.set()

    with mock.patch.object(
        self.engine._lib, "litert_lm_engine_delete", _wrapped_engine_delete
    ):
      conversation.close()
      with mock.patch.object(
          litert_lm._lifecycle, "in_stream_callback", return_value=True
      ):
        self.engine.close()

      self.assertTrue(self.engine._close_pending)
      self.assertIsNotNone(self.engine._engine_ptr)
      self.assertFalse(engine_deleted.is_set())
      with self.assertRaisesRegex(
          litert_lm.LiteRtLmError, "Engine is closed."
      ) as cm:
        self.engine.create_conversation()
      self.assertEqual(
          cm.exception.status_code, litert_lm.StatusCode.FAILED_PRECONDITION
      )

      # Completing the draining stream triggers deferred engine deletion.
      fake_lib.send_chunk(_CANCELLED_CHUNK)
      self.assertTrue(conversation._native_deleted.wait(timeout=10))
      self.assertTrue(engine_deleted.wait(timeout=10))
      self.assertIsNone(self.engine._engine_ptr)
    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      list(stream)
    self.assertEqual(cm.exception.status_code, litert_lm.StatusCode.CANCELLED)

  def test_concurrent_cancel_and_close_is_safe(self):
    for _ in range(10):
      conversation = self.engine.create_conversation()
      barrier = threading.Barrier(2)
      errors: list[BaseException] = []

      def _run(fn, b=barrier, errs=errors):
        try:
          b.wait(timeout=5)
          fn()
        except BaseException as e:  # pylint: disable=broad-exception-caught
          errs.append(e)

      t_cancel = threading.Thread(
          target=_run, args=(conversation.cancel_process,)
      )
      t_close = threading.Thread(target=_run, args=(conversation.close,))
      t_cancel.start()
      t_close.start()
      t_cancel.join(timeout=10)
      t_close.join(timeout=10)

      self.assertFalse(t_cancel.is_alive())
      self.assertFalse(t_close.is_alive())
      self.assertEmpty(errors)
      self.assertTrue(conversation._native_deleted.is_set())
    self.engine.close()


if __name__ == "__main__":
  absltest.main()
