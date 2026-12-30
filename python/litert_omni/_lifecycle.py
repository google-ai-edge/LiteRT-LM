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

"""Stream callback thread guard and async stream queue for LiteRT-Omni."""

from __future__ import annotations

import collections.abc
import queue
import threading
from typing import Any

# Whether the current thread is currently executing a native stream callback.
_callback_thread = threading.local()

# Sentinel pushed into `OmniStream.queue` when the owning session stops the
# native async scheduler (via `reset`, `process_next`, `flush`, `close`, or a
# subsequent `process_async`).
STREAM_STOPPED = object()


def in_stream_callback() -> bool:
  """Returns whether the current thread runs a native stream callback."""
  return bool(getattr(_callback_thread, "active", False))


def run_outside_stream_callback(fn: collections.abc.Callable[[], None]) -> None:
  """Runs `fn` immediately, or on a daemon thread if inside a stream callback.

  The LiteRT-Omni C API forbids calling session, engine, or input source
  functions (including `reset` and `delete`) from inside
  `LiteRtOmniStreamCallback` because stopping the native scheduler waits for
  all active callbacks to return (and aborts after 3 seconds on deadlock).
  Garbage collection (`__del__` or abandoned generator cleanup) can run on the
  callback thread, so native cleanup must hop off that thread when
  `in_stream_callback()` is `True`.

  Args:
    fn: Zero-argument cleanup callable to execute.
  """
  if in_stream_callback():
    threading.Thread(
        target=fn, name="LiteRtOmniCleanup", daemon=True
    ).start()
  else:
    fn()


class OmniStream:
  """Python-side state for one `litert_omni_session_process_async` stream.

  Unlike `litert_lm`, LiteRT-Omni does not serialize stream callbacks across
  worker threads (a trailing non-final chunk can race with or follow a final
  error chunk) and stopping a stream via `process_next`/`flush`/`reset`/`delete`
  does not emit a synthetic final chunk. Consequently, `OmniStream` NEVER
  releases its pinned ctypes callback on `is_final`; the owning `Session` keeps
  it pinned until a native stopping call has returned and guaranteed that zero
  further callbacks can run, then calls `mark_stopped()`.

  Attributes:
    queue: Unbounded queue of `(item, is_final)` tuples where `item` is a
      decoded `Output`, an `Exception`, `None` (clean terminal EOS chunk), or
      `STREAM_STOPPED`.
  """

  def __init__(
      self,
      read_chunk: collections.abc.Callable[[Any], tuple[Any, bool]],
  ) -> None:
    """Initializes the stream state.

    Args:
      read_chunk: Non-blocking function run on the native callback thread to
        copy chunk data out of a borrowed `LiteRtOmniStreamChunk*`. Returns
        `(item, is_final)`.
    """
    self.queue: queue.Queue[tuple[Any, bool]] = queue.Queue()
    self._read_chunk = read_chunk
    self._c_callback: Any = None

  def pin(self, c_callback: Any) -> None:
    """Retains `c_callback` (wrapping `callback`) until released."""
    self._c_callback = c_callback

  def callback(self, unused_data: Any, chunk_ptr: Any) -> None:
    """Stream callback invoked by C++ worker threads. Never blocks."""
    del unused_data
    was_active = in_stream_callback()
    _callback_thread.active = True
    try:
      try:
        item, is_final = self._read_chunk(chunk_ptr)
      except Exception as e:  # pylint: disable=broad-exception-caught
        # Runs on a native thread: propagate unexpected errors via the queue.
        item, is_final = e, True
      self.queue.put((item, is_final))
    finally:
      _callback_thread.active = was_active

  def release(self) -> None:
    """Releases the pinned ctypes callback (breaking the bound-method cycle).

    Call only when the stream failed to start or after the native scheduler has
    fully stopped and joined all worker callbacks.
    """
    self._c_callback = None

  def mark_stopped(self) -> None:
    """Wakes any blocked consumer and releases the pinned ctypes callback.

    Call only after a native stopping operation (`process_next`, `flush`,
    `reset`, `delete`, or a subsequent `process_async` start) has returned.
    """
    self.release()
    self.queue.put((STREAM_STOPPED, True))
