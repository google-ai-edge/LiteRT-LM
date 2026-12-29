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
"""Lifecycle of the native conversations, sessions and their streams."""

from __future__ import annotations

import collections.abc
import logging
import queue
import threading
from typing import Any

from ._ffi import check_status
from ._ffi import LiteRtLmError
from ._ffi import StatusCode

# Whether the current thread runs a native stream callback.
_callback_thread = threading.local()


def in_stream_callback() -> bool:
  """Returns whether the current thread runs a native stream callback."""
  return getattr(_callback_thread, "active", False)


def run_outside_stream_callback(fn: collections.abc.Callable[[], None]) -> None:
  """Runs `fn` now, or on a new thread when called from a stream callback.

  Native conversations, sessions and engines wait for their tasks when they are
  deleted, and the C API forbids calling cancel/delete from a stream callback
  thread. That can happen when the garbage collector runs a `__del__` or closes
  an abandoned generator there.

  Args:
    fn: The function to run.
  """
  if in_stream_callback():
    threading.Thread(target=fn, name="LiteRtLmCleanup", daemon=True).start()
  else:
    fn()


class NativeStream:
  """The Python side of one native stream (a `LiteRtLmStreamCallback`).

  The native library calls the stream callback on its own threads until the
  final chunk, which every stream gets (errors and cancellations included),
  even after the Python side stopped reading it. So the ctypes callback is kept
  alive by a registry of the module until then, rather than by the object that
  started the stream, which may be gone by then.

  Attributes:
    queue: The chunks, as `(item, is_final)` pairs, where `item` is the value
      returned by `read_chunk`, or the exception it raised.
  """

  _registry_lock = threading.Lock()
  # Streams whose ctypes callbacks are kept alive.
  _registry: set[NativeStream] = set()

  def __init__(
      self,
      read_chunk: collections.abc.Callable[[Any], tuple[Any, bool]],
      on_final: collections.abc.Callable[[NativeStream], None],
  ):
    """Initializes the instance.

    Args:
      read_chunk: Called on the native thread with each chunk pointer. Returns
        the item to queue, which must not refer to the chunk (only valid
        during the callback), and whether the chunk is the final one.
      on_final: Called on the native thread before the final chunk is queued.
    """
    self.queue: queue.Queue[tuple[Any, bool]] = queue.Queue()
    self._read_chunk = read_chunk
    self._on_final: collections.abc.Callable[[NativeStream], None] | None = (
        on_final
    )
    self._c_callback = None
    # Set after the callback handled the final chunk.
    self._done = False

  def callback(self, unused_data: Any, chunk_ptr: Any) -> None:
    """The stream callback. Wrap it in `STREAM_CALLBACK_TYPE`."""
    was_active = in_stream_callback()
    _callback_thread.active = True
    is_final = False
    try:
      try:
        item, is_final = self._read_chunk(chunk_ptr)
      except Exception as e:  # pylint: disable=broad-exception-caught
        # Runs on a native thread: report the failure through the queue.
        item = e
      if is_final:
        on_final, self._on_final = self._on_final, None
        try:
          if on_final is not None:
            on_final(self)
        except Exception:  # pylint: disable=broad-exception-caught
          logging.exception("Failed to handle the end of a stream.")
        # Drops the owner of the stream while this thread is still marked as a
        # callback thread, in case that runs its `__del__`.
        del on_final
      self.queue.put((item, is_final))
    finally:
      _callback_thread.active = was_active
      if is_final:
        # Last, so that the callback is only released (see `keep_alive`) after
        # it ran: the native thread keeps the GIL until the call returns.
        self._done = True

  def keep_alive(self, c_callback: Any) -> None:
    """Keeps `c_callback`, which wraps `callback`, alive until the final chunk.

    Also releases the callbacks of the streams that ended.

    Args:
      c_callback: The ctypes callback passed to the native library.
    """
    with NativeStream._registry_lock:
      for stream in [s for s in NativeStream._registry if s._done]:  # pylint: disable=protected-access
        stream.release_locked()
      self._c_callback = c_callback
      NativeStream._registry.add(self)

  def release(self) -> None:
    """Releases the callback of a stream that didn't start."""
    with NativeStream._registry_lock:
      self.release_locked()

  def release_locked(self) -> None:
    """Releases the callback. The caller holds `_registry_lock`."""
    NativeStream._registry.discard(self)
    # Breaks the reference cycle through the bound method `callback`.
    self._c_callback = None


class NativeObject:
  """The lifecycle shared by `Conversation` and `Session`.

  -   `_close()` is idempotent. If streams are running, it cancels them and the
      native object is deleted on another thread after their final chunks.
  -   Stopping a stream iterator early cancels the native work silently; the
      native runtime rejects subsequent calls after an interrupted operation.
  -   The engine tracks the objects whose native objects aren't deleted yet.

  Subclasses set the class attributes and call `_init_native_object` in their
  `__init__`.
  """

  # The name of the object in error messages, e.g. "Conversation".
  _kind: str
  # The names of the C API functions that cancel and delete the native object.
  _cancel_fn_name: str
  _delete_fn_name: str

  def _init_native_object(self, lib: Any, ptr: Any, engine: Any) -> None:
    """Takes ownership of the native object `ptr` created by `engine`.

    Args:
      lib: The loaded C library.
      ptr: The native object.
      engine: The engine that created it, which tracks it, or None.
    """
    self._lib = lib
    # The native object, or None once closed.
    self._ptr = ptr
    # The native object, or None once deleted.
    self._native_ptr = ptr
    self._engine = engine  # Keeps the engine alive.
    # Guards _ptr, _deleting and _running_streams.
    self._state_lock = threading.Lock()
    # Serializes starting streams, cancellation, and deletion of the native
    # object. Reentrant so a synchronous callback during stream start can
    # safely cancel without self-deadlocking.
    self._native_lock = threading.RLock()
    self._deleting = False
    self._running_streams: set[NativeStream] = set()
    self._native_deleted = threading.Event()
    if engine is not None:
      engine._register_child(self)  # pylint: disable=protected-access

  def _close(self) -> None:
    """Closes the object and deletes its native object.

    Calling it again has no effect. If a stream is running, it cancels it, and
    the native object is deleted when the stream ends.
    """
    if getattr(self, "_state_lock", None) is None:
      return  # __init__ failed before taking ownership.
    with self._state_lock:
      if self._ptr is None:
        return
      self._ptr = None
      cancel = False
      delete_now = False
      if self._running_streams:
        # The end of the last stream deletes it; see _stream_finished.
        cancel = True
      elif not self._deleting:
        self._deleting = True
        delete_now = True
    if cancel:
      run_outside_stream_callback(
          lambda: self._cancel_native(raise_errors=False)
      )
    if delete_now:
      run_outside_stream_callback(self._delete_native)

  def __del__(self):
    try:
      self._close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _cancel_process(self) -> None:
    """Cancels the running operation, if any."""
    with self._state_lock:
      if self._ptr is None:
        return
    self._cancel_native(raise_errors=True)

  def _is_closed(self) -> bool:
    return self._ptr is None

  def _start_stream(
      self,
      read_chunk: collections.abc.Callable[[Any], tuple[Any, bool]],
      callback_type: Any,
      start: collections.abc.Callable[[Any, Any], None],
  ) -> NativeStream:
    """Starts a native stream and tracks it until its final chunk.

    Args:
      read_chunk: See `NativeStream`.
      callback_type: The ctypes type of the stream callback.
      start: Calls the native streaming function with the ctypes callback, and
        raises if it fails.

    Returns:
      The started stream.
    """
    stream = NativeStream(read_chunk, on_final=self._stream_finished)
    c_callback = callback_type(stream.callback)
    stream.keep_alive(c_callback)
    added = False
    try:
      with self._native_lock:
        with self._state_lock:
          if self._ptr is None:
            raise LiteRtLmError(
                f"{self._kind} is closed.",
                status_code=StatusCode.FAILED_PRECONDITION,
            )
          ptr = self._native_ptr
          if ptr is None:
            raise LiteRtLmError(
                f"{self._kind} is closed.",
                status_code=StatusCode.FAILED_PRECONDITION,
            )
          self._running_streams.add(stream)
          added = True
        start(ptr, c_callback)
    except Exception:
      # The stream didn't start, so its callback won't be called.
      stream.release()
      if added:
        self._stream_finished(stream)
      raise
    except BaseException:
      # E.g. KeyboardInterrupt arriving right after the C call started a native
      # worker thread: keep the callback pinned and cancel instead of freeing.
      if added:
        self._stop_stream_early(stream)
      else:
        stream.release()
      raise
    return stream

  def _stop_stream_early(self, stream: NativeStream) -> None:
    """Cancels `stream`, whose iteration stopped before its final chunk."""
    del stream  # The native object cancels all of its work.
    with self._state_lock:
      # A closed object cancelled its running streams.
      if self._ptr is None:
        return
    run_outside_stream_callback(lambda: self._cancel_native(raise_errors=False))

  def _stream_finished(self, stream: NativeStream) -> None:
    """Untracks `stream`, and deletes the native object if it was closed."""
    with self._state_lock:
      self._running_streams.discard(stream)
      delete = (
          self._ptr is None
          and not self._running_streams
          and not self._deleting
      )
      if delete:
        self._deleting = True
    if delete:
      # This may run on the thread of the stream callback.
      threading.Thread(
          target=self._delete_native,
          name=f"LiteRtLm{self._kind}Delete",
          daemon=True,
      ).start()

  def _cancel_native(self, raise_errors: bool) -> None:
    """Cancels the native object's work, unless it is deleted."""
    with self._native_lock:
      if self._native_ptr is None:
        return
      try:
        status = getattr(self._lib, self._cancel_fn_name)(self._native_ptr)
        check_status(self._lib, self._cancel_fn_name, status)
      except Exception:  # pylint: disable=broad-exception-caught
        if raise_errors:
          raise
        logging.exception("Failed to cancel the %s.", self._kind)

  def _delete_native(self) -> None:
    """Deletes the native object and untracks it from the engine."""
    try:
      with self._native_lock:
        ptr, self._native_ptr = self._native_ptr, None
        if ptr and self._lib:
          getattr(self._lib, self._delete_fn_name)(ptr)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    finally:
      # Untracks it before signaling, so that Engine.close() doesn't see it
      # after waiting for it.
      if self._engine is not None:
        self._engine._unregister_child(self)  # pylint: disable=protected-access
      self._native_deleted.set()
