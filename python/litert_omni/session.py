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

"""Inference session wrapper for LiteRT-Omni."""

from __future__ import annotations

import collections.abc
import ctypes
import functools
import logging
import threading
from typing import Any

from . import _lifecycle
from . import input_source as input_source_lib
from . import interfaces
from ._ffi import check_status
from ._ffi import get_checked
from ._ffi import LiteRtOmniError
from ._ffi import read_output
from ._ffi import read_stream_chunk_error
from ._ffi import StatusCode
from ._ffi import STREAM_CALLBACK_TYPE


def _read_stream_chunk(
    lib: Any, chunk_ptr: Any
) -> tuple[interfaces.Output | Exception | None, bool]:
  """Copies data out of a borrowed `LiteRtOmniStreamChunk*` during callback.

  Args:
    lib: The loaded C library instance.
    chunk_ptr: Borrowed `LiteRtOmniStreamChunk*`, valid only during the
      callback invocation.

  Returns:
    A `(item, is_final)` tuple where `item` is an immutable `Output`, an
    `Exception` (for error chunks or read failures), or `None` (clean terminal
    EOS chunk without payload).
  """
  is_final = False
  try:
    is_final = bool(
        get_checked(
            lib, "litert_omni_stream_chunk_is_final", ctypes.c_bool, chunk_ptr
        )
    )
    error = read_stream_chunk_error(lib, chunk_ptr, get_fn=get_checked)
    if error is not None:
      return error, True
    output_ptr = get_checked(
        lib, "litert_omni_stream_chunk_get_output", ctypes.c_void_p, chunk_ptr
    )
    if not output_ptr:
      return None, is_final
    return read_output(lib, output_ptr), is_final
  except Exception as e:  # pylint: disable=broad-exception-caught
    return e, is_final


class Session(interfaces.AbstractSession):
  """Synchronous and asynchronous inference session for LiteRT-Omni.

  `Session` shares its synchronization lock with its bound `InputSource`. When
  created via `Engine.create_session()` without an explicit `input_source`,
  `Session` owns the implicitly created `InputSource` and closes it on
  `Session.close()`. When an explicit `InputSource` is passed, the caller keeps
  ownership of closing it, and `Engine`, `Session`, and `InputSource` may be
  closed in any order.
  """

  def __init__(
      self,
      lib: Any,
      session_ptr: int,
      *,
      engine: Any,
      input_source: input_source_lib.InputSource,
      owns_input_source: bool = False,
  ) -> None:
    """Initializes the session wrapper owning `session_ptr`.

    Args:
      lib: Loaded LiteRT-Omni C shared library.
      session_ptr: Native `LiteRtOmniSession*` handle owned by this instance.
      engine: Parent `Engine` retained strongly while this session is open.
      input_source: Bound `InputSource` sharing the synchronization domain.
      owns_input_source: Whether `Session.close()` should also close
        `input_source`.
    """
    self._lib = lib
    self._ptr: int | None = session_ptr
    self._engine = engine
    self._input_source = input_source
    self._owned_input_source: input_source_lib.InputSource | None = (
        input_source if owns_input_source else None
    )
    # Guards `_closed` and `_owned_input_source` without ever being held across
    # native C calls (so callback-thread GC cannot deadlock against stop calls).
    self._state_lock = threading.Lock()
    # Shared synchronization lock with `input_source` (matching the C API's
    # single synchronization domain). Released while awaiting async chunks so
    # `reset()` / `close()` can stop an active stream.
    self._native_lock = input_source._native_lock  # pylint: disable=protected-access
    self._closed = False
    # Pinned streams keep their ctypes callbacks alive until a subsequent
    # native stopping call (`process_next`, `flush`, `reset`, `delete`, or a
    # new `process_async`) has returned and joined all worker callbacks.
    self._active_stream: _lifecycle.OmniStream | None = None
    self._pinned_streams: list[_lifecycle.OmniStream] = []

  def __enter__(self) -> Session:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the session when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  @property
  def input_source(self) -> input_source_lib.InputSource:
    """The `InputSource` bound to this session."""
    return self._input_source

  def close(self) -> None:
    """Deletes the native session. Calling it again has no effect.

    If an async stream is running, stopping the underlying native scheduler
    blocks up to its bounded 3-second stop timeout for in-flight stages and
    callbacks to finish (aborting the process on timeout, matching
    `omni/c/session.h`) before destroying the session and waking any blocked
    `process_async()` consumer.
    """
    if getattr(self, "_state_lock", None) is None:
      return
    with self._state_lock:
      if self._closed:
        return
      self._closed = True
      owned_input_source = self._owned_input_source
      self._owned_input_source = None
    _lifecycle.run_outside_stream_callback(
        lambda: self._delete_native(owned_input_source)
    )

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _delete_native(
      self, owned_input_source: input_source_lib.InputSource | None
  ) -> None:
    """Deletes the native session under `_native_lock`, then cleans up refs."""
    engine = None
    try:
      with self._native_lock:
        ptr, self._ptr = self._ptr, None
        if ptr and self._lib:
          self._lib.litert_omni_session_delete(ptr)
          self._release_pinned_streams()
        engine, self._engine = self._engine, None
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    finally:
      # Drop parent engine reference outside `_native_lock` so an indirect
      # `Engine.__del__` never contends with `_native_lock`.
      del engine
      if owned_input_source is not None:
        owned_input_source.close()

  def _require_open(self) -> int:
    """Returns the native session pointer or raises `FAILED_PRECONDITION`."""
    if self._closed or self._ptr is None:
      raise LiteRtOmniError(
          "Session is closed.",
          status_code=StatusCode.FAILED_PRECONDITION,
      )
    return self._ptr

  def _release_pinned_streams(self) -> None:
    """Wakes and releases all pinned streams after a native stop returns."""
    pinned, self._pinned_streams = self._pinned_streams, []
    self._active_stream = None
    for stream in pinned:
      stream.mark_stopped()

  def process_next(self) -> interfaces.Output | None:
    """Synchronously advances the session pipeline and returns one output.

    If an async stream is active, this call stops the native scheduler (waiting
    up to its bounded 3-second stop timeout) before running synchronously.

    Returns:
      The next `Output` item, `EndOfOutput()` when the session reaches
      end-of-stream (`StatusCode.OUT_OF_RANGE`), or `None` when more input is
      needed (`StatusCode.NOT_FOUND`).

    Raises:
      LiteRtOmniError: If the session is closed (`FAILED_PRECONDITION`) or
        execution fails with a runtime error.
    """
    with self._native_lock:
      ptr = self._require_open()
      out = ctypes.c_void_p()
      status = self._lib.litert_omni_session_process_next(
          ptr, ctypes.byref(out)
      )
      self._release_pinned_streams()

      if status == StatusCode.NOT_FOUND:
        return None
      if status == StatusCode.OUT_OF_RANGE:
        return interfaces.EndOfOutput()
      check_status(self._lib, "litert_omni_session_process_next", status)
      if out.value is None:
        raise LiteRtOmniError(
            "litert_omni_session_process_next returned a null handle",
            status_code=StatusCode.INTERNAL,
        )
      try:
        return read_output(self._lib, out.value)
      finally:
        self._lib.litert_omni_output_delete(out.value)

  def _start_stream(self) -> _lifecycle.OmniStream:
    """Starts `litert_omni_session_process_async` and pins its callback."""
    stream = _lifecycle.OmniStream(
        functools.partial(_read_stream_chunk, self._lib)
    )
    c_callback = STREAM_CALLBACK_TYPE(stream.callback)

    pinned = False
    prev_active_stream: _lifecycle.OmniStream | None = None
    try:
      with self._native_lock:
        ptr = self._require_open()
        stream.pin(c_callback)
        prev_active_stream = self._active_stream
        self._pinned_streams.append(stream)
        self._active_stream = stream
        pinned = True
        status = self._lib.litert_omni_session_process_async(
            ptr, c_callback, None
        )
        if status != StatusCode.OK:
          self._pinned_streams.remove(stream)
          self._active_stream = prev_active_stream
          pinned = False
          stream.release()
          check_status(self._lib, "litert_omni_session_process_async", status)

        # Native `ProcessAsync` succeeded, so any previously completed
        # scheduler was stopped before the new one started; release old pinned
        # streams now.
        old_streams = [s for s in self._pinned_streams if s is not stream]
        self._pinned_streams = [stream]
        for old_stream in old_streams:
          old_stream.mark_stopped()
    except Exception:
      if pinned:
        with self._native_lock:
          if stream in self._pinned_streams:
            self._pinned_streams.remove(stream)
          if self._active_stream is stream:
            self._active_stream = prev_active_stream
        stream.release()
      raise
    except BaseException:
      # E.g. KeyboardInterrupt arriving right as the C call started a native
      # worker thread: keep the callback pinned and stop via reset outside
      # `_native_lock`. Note that reset can wait up to the 3-second native
      # stop bound if a worker thread already started.
      if pinned:
        self._stop_stream_early(stream)
      raise

    return stream

  def _stop_stream_early(self, stream: _lifecycle.OmniStream) -> None:
    """Resets the session silently when `process_async()` stops early."""
    with self._state_lock:
      if self._closed:
        return
    _lifecycle.run_outside_stream_callback(
        lambda: self._reset_stream_native(stream)
    )

  def _reset_stream_native(self, stream: _lifecycle.OmniStream) -> None:
    """Calls `litert_omni_session_reset` if `stream` is still active."""
    with self._native_lock:
      if self._ptr is None or self._active_stream is not stream:
        return
      try:
        status = self._lib.litert_omni_session_reset(self._ptr)
        self._release_pinned_streams()
        check_status(self._lib, "litert_omni_session_reset", status)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Failed to reset Session after early stream exit.")

  def process_async(
      self,
  ) -> collections.abc.Generator[interfaces.Output, None, None]:
    """Asynchronously streams outputs until completion or error.

    Push all inputs and call `input_source.push_end_of_input()` before
    iterating this generator.

    Breaking out of the loop early or calling `.close()` on the generator
    before the final chunk arrives invokes `litert_omni_session_reset()`
    silently (outside any callback thread) to halt native worker threads and
    leave the session reusable. Note that `litert_omni_session_reset()` waits
    up to the native scheduler's bounded 3-second stop timeout for in-flight
    stages to finish and aborts the process on timeout (see `omni/c/session.h`);
    for real models with long per-step latency, drain the iterator to
    completion rather than breaking early.

    Yields:
      Immutable `Output` objects produced by the session.

    Raises:
      LiteRtOmniError: If the session is closed (`FAILED_PRECONDITION`), async
        processing is already active (`ALREADY_EXISTS`), another call
        (`reset()`, `close()`, `process_next()`, or `flush()`) interrupts the
        stream before completion (`CANCELLED`), or a runtime error occurs on
        startup or during streaming.
    """
    stream = self._start_stream()
    got_final_chunk = False
    try:
      while True:
        item, got_final_chunk = stream.queue.get()
        if item is _lifecycle.STREAM_STOPPED:
          raise LiteRtOmniError(
              "Stream was interrupted before completion.",
              status_code=StatusCode.CANCELLED,
          )
        if isinstance(item, Exception):
          raise item
        if item is not None:
          yield item
        if got_final_chunk:
          break
    finally:
      if not got_final_chunk:
        self._stop_stream_early(stream)

  def flush(self) -> interfaces.Output:
    """Flushes remaining buffered output without resetting session state.

    If an async stream is active, this call stops the native scheduler (waiting
    up to its bounded 3-second stop timeout) before flushing.

    Returns:
      The flushed `Output` (or `EndOfOutput()` if nothing remained buffered).

    Raises:
      LiteRtOmniError: If the session is closed (`FAILED_PRECONDITION`) or
        flushing fails.
    """
    with self._native_lock:
      ptr = self._require_open()
      out = ctypes.c_void_p()
      status = self._lib.litert_omni_session_flush(ptr, ctypes.byref(out))
      self._release_pinned_streams()

      check_status(self._lib, "litert_omni_session_flush", status)
      if out.value is None:
        raise LiteRtOmniError(
            "litert_omni_session_flush returned a null handle",
            status_code=StatusCode.INTERNAL,
        )
      try:
        return read_output(self._lib, out.value)
      finally:
        self._lib.litert_omni_output_delete(out.value)

  def reset(self) -> None:
    """Stops active async processing and resets session and input source state.

    If an async stream is active, this call waits up to the native scheduler's
    bounded 3-second stop timeout for in-flight stages and callbacks to finish
    (aborting the process on timeout) before resetting and waking any blocked
    `process_async()` consumer.

    Raises:
      LiteRtOmniError: If the session is closed (`FAILED_PRECONDITION`) or
        reset fails.
    """
    with self._native_lock:
      ptr = self._require_open()
      status = self._lib.litert_omni_session_reset(ptr)
      self._release_pinned_streams()
      check_status(self._lib, "litert_omni_session_reset", status)
