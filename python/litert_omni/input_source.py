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

"""Push-based multimodal input source wrapper for LiteRT-Omni."""

from __future__ import annotations

import array
import collections.abc
import ctypes
import sys
import threading
from typing import Any

from runtime.proto import omni_io_pb2

from . import _lifecycle
from . import interfaces
from ._ffi import _get_lib
from ._ffi import call_checked
from ._ffi import create_checked
from ._ffi import LiteRtOmniError
from ._ffi import StatusCode

_NATIVE_FLOAT32_FORMATS = frozenset({
    "f",
    "@f",
    "=f",
    "<f" if sys.byteorder == "little" else ">f",
})

_BYTE_BUFFER_FORMATS = frozenset({"B", "c"})


def _validate_optional_int(value: Any, name: str) -> None:
  """Raises `TypeError` if `value` is neither `None` nor a non-bool `int`."""
  if value is None:
    return
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(
        f"{name} must be an int or None, got {type(value).__name__}."
    )


class InputSource(interfaces.AbstractInputSource):
  """Push-based multimodal input source for a LiteRT-Omni session.

  Each `InputSource` can be bound to at most one `Session` via
  `Engine.create_session(input_source)`. The `InputSource` and its bound
  `Session` share a single synchronization lock matching the C API's
  single-synchronization-domain requirement, and may be closed in any order.
  """

  def __init__(self) -> None:
    """Initializes a new native `LiteRtOmniInputSource`."""
    self._lib: Any = _get_lib()
    self._state_lock = threading.Lock()
    # Shared directly with the `Session` when bound in `Engine.create_session`.
    self._native_lock = threading.RLock()
    self._closed = False
    self._ptr: int | None = None
    self._ptr = create_checked(self._lib, "litert_omni_input_source_create")

  def __enter__(self) -> InputSource:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the input source when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  def close(self) -> None:
    """Deletes the native input source. Calling it again has no effect.

    Safe to call before or after closing the bound `Session`.
    """
    if getattr(self, "_state_lock", None) is None:
      return
    with self._state_lock:
      if self._closed:
        return
      self._closed = True
      if self._ptr is None:
        return
    _lifecycle.run_outside_stream_callback(self._delete_native)

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _delete_native(self) -> None:
    """Deletes the native input source under `_native_lock`."""
    try:
      with self._native_lock:
        ptr, self._ptr = self._ptr, None
        if ptr and self._lib:
          self._lib.litert_omni_input_source_delete(ptr)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _require_open(self) -> int:
    """Returns the native pointer or raises `FAILED_PRECONDITION` if closed."""
    if self._closed or self._ptr is None:
      raise LiteRtOmniError(
          "InputSource is closed.",
          status_code=StatusCode.FAILED_PRECONDITION,
      )
    return self._ptr

  def push_text(self, text: str) -> None:
    """Pushes a UTF-8 text payload into this input source.

    Args:
      text: UTF-8 text string to enqueue.

    Raises:
      TypeError: If `text` is not a `str`.
      LiteRtOmniError: If this input source is closed, its bound session was
        closed (`FAILED_PRECONDITION`), or the C API rejects the call.
    """
    if not isinstance(text, str):
      raise TypeError(f"text must be a str, got {type(text).__name__}.")
    encoded = text.encode("utf-8")
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib,
          "litert_omni_input_source_push_text",
          ptr,
          encoded if encoded else None,
          len(encoded),
      )

  def push_audio_metadata(
      self,
      *,
      sample_rate_hz: int | None = None,
      num_channels: int | None = None,
  ) -> None:
    """Pushes audio stream metadata applied to subsequent audio chunks.

    Arguments left as `None` retain the C++ runtime defaults
    (`sample_rate_hz=16000`, `num_channels=1`).

    Args:
      sample_rate_hz: Positive audio sample rate in Hz, or `None` for default.
      num_channels: Positive channel count, or `None` for default.

    Raises:
      TypeError: If a non-`None` argument is not an `int` (or is a `bool`).
      ValueError: If an integer exceeds protobuf `int32` range.
      LiteRtOmniError: If closed, unbound after session close, or rejected by
        the C API (e.g., `<= 0` yields `INVALID_ARGUMENT`).
    """
    _validate_optional_int(sample_rate_hz, "sample_rate_hz")
    _validate_optional_int(num_channels, "num_channels")
    meta = omni_io_pb2.OmniAudioInputMetadata()
    if sample_rate_hz is not None:
      meta.sample_rate_hz = sample_rate_hz
    if num_channels is not None:
      meta.num_channels = num_channels
    serialized = meta.SerializeToString()
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib,
          "litert_omni_input_source_push_audio_metadata",
          ptr,
          serialized if serialized else None,
          len(serialized),
      )

  def push_audio(
      self,
      pcm_samples: (
          array.array | memoryview | collections.abc.Sequence[float]  # pylint: disable=g-bare-generic
      ),
  ) -> None:
    """Pushes float32 PCM audio samples into this input source.

    Samples are expected to be normalized float32 PCM in `[-1.0, 1.0]`,
    interleaved by frame when `num_channels > 1`. Writable, float-aligned,
    C-contiguous float32 buffers (such as `array.array('f')` or aligned
    writable float32 `memoryview` / NumPy arrays) are forwarded without
    copying; unaligned, read-only, or non-contiguous views are copied into an
    aligned float32 buffer.

    Args:
      pcm_samples: Float32 PCM samples as a float32 buffer-protocol object
        (`array.array('f')`, float32 `memoryview`, NumPy `float32` array) or a
        `Sequence[float]` (such as `list[float]` or `tuple[float, ...]`).

    Raises:
      TypeError: If `pcm_samples` is `str`, `bytes`, `bytearray`, a non-float32
        buffer-protocol object, or not a `Sequence[float]`.
      LiteRtOmniError: If closed, unbound after session close, or rejected by
        the C API.
    """
    if isinstance(pcm_samples, (str, bytes, bytearray)):
      raise TypeError(
          "pcm_samples must be float32 PCM samples (e.g. array('f'), float32"
          " memoryview, or Sequence[float]), not"
          f" {type(pcm_samples).__name__}."
      )

    view: memoryview | None = None  # pylint: disable=g-bare-generic
    try:
      view = memoryview(pcm_samples)  # pyrefly: ignore[bad-argument-type]
    except TypeError:
      view = None

    if view is not None:
      with view:
        if view.format not in _NATIVE_FLOAT32_FORMATS:
          raise TypeError(
              "Buffer-protocol pcm_samples must have native float32 format"
              f" ('f'), got {view.format!r}."
          )
        float_size = ctypes.sizeof(ctypes.c_float)
        num_samples = view.nbytes // float_size
        if num_samples == 0:
          self._push_audio_buffer(None, 0)
        elif view.c_contiguous and not view.readonly:
          with view.cast("B") as byte_view:
            c_buf = (ctypes.c_char * view.nbytes).from_buffer(byte_view)
            if ctypes.addressof(c_buf) % ctypes.alignment(ctypes.c_float) == 0:
              self._push_audio_buffer(c_buf, num_samples)
            else:
              aligned_buf = (ctypes.c_float * num_samples).from_buffer_copy(
                  byte_view
              )
              self._push_audio_buffer(aligned_buf, num_samples)
        else:
          aligned_buf = (ctypes.c_float * num_samples).from_buffer_copy(
              view if view.c_contiguous else view.tobytes()
          )
          self._push_audio_buffer(aligned_buf, num_samples)
      return

    if not isinstance(pcm_samples, collections.abc.Sequence):
      raise TypeError(
          "pcm_samples must be a float32 buffer or Sequence[float], got"
          f" {type(pcm_samples).__name__}."
      )
    buf = array.array("f", pcm_samples)
    num_samples = len(buf)
    if num_samples == 0:
      self._push_audio_buffer(None, 0)
      return
    c_buf = (ctypes.c_char * (num_samples * buf.itemsize)).from_buffer(buf)
    self._push_audio_buffer(c_buf, num_samples)

  def _push_audio_buffer(self, buf: Any, num_samples: int) -> None:
    """Forwards a prepared float32 PCM buffer to C under `_native_lock`."""
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib,
          "litert_omni_input_source_push_audio",
          ptr,
          buf,
          num_samples,
      )

  def push_image(
      self,
      image_bytes: bytes | bytearray | memoryview,  # pylint: disable=g-bare-generic
      *,
      width: int | None = None,
      height: int | None = None,
      channels: int | None = None,
  ) -> None:
    """Pushes an encoded image (PNG/JPEG) or raw interleaved pixel buffer.

    Leave `width` and `height` as `None` (or `0`) for encoded image bytes. Pass
    positive `width` and `height` (and optional `channels`, defaulting to 3 in
    C++) for row-major interleaved raw pixels (`height * width * channels`).

    Args:
      image_bytes: Non-empty image payload bytes.
      width: Raw pixel width (`> 0`), `0` or `None` for encoded bytes.
      height: Raw pixel height (`> 0`), `0` or `None` for encoded bytes.
      channels: Positive channel count, or `None` to keep the runtime default
        (3 for RGB888).

    Raises:
      TypeError: If `image_bytes` is `str` or not bytes-like, or if any
        non-`None` dimension/channel argument is not an `int` (or is a `bool`).
      ValueError: If an integer exceeds protobuf `int32` range.
      LiteRtOmniError: If closed, `image_bytes` is empty, dimensions/size are
        invalid (`INVALID_ARGUMENT`), or the C API rejects the call.
    """
    if isinstance(image_bytes, str):
      raise TypeError("image_bytes must be a bytes-like object, not str.")
    _validate_optional_int(width, "width")
    _validate_optional_int(height, "height")
    _validate_optional_int(channels, "channels")

    meta_bytes = b""
    if width is not None or height is not None or channels is not None:
      meta = omni_io_pb2.OmniImageInputMetadata()
      if width is not None:
        meta.width = width
      if height is not None:
        meta.height = height
      if channels is not None:
        meta.channels = channels
      meta_bytes = meta.SerializeToString()

    try:
      view = memoryview(image_bytes)
    except TypeError as exc:
      raise TypeError(
          "image_bytes must be bytes, bytearray, or memoryview, got"
          f" {type(image_bytes).__name__}."
      ) from exc

    with view:
      if view.format not in _BYTE_BUFFER_FORMATS:
        raise TypeError(
            "Buffer-protocol image_bytes must have byte format ('B' or 'c'),"
            f" got {view.format!r}."
        )
      num_bytes = view.nbytes
      if num_bytes == 0:
        self._push_image_buffer(b"", 0, meta_bytes)
      elif isinstance(image_bytes, bytes):
        self._push_image_buffer(image_bytes, num_bytes, meta_bytes)
      elif view.c_contiguous and not view.readonly:
        with view.cast("B") as byte_view:
          c_buf = (ctypes.c_char * num_bytes).from_buffer(byte_view)
          self._push_image_buffer(c_buf, num_bytes, meta_bytes)
      else:
        raw_bytes = view.tobytes()
        self._push_image_buffer(raw_bytes, num_bytes, meta_bytes)

  def _push_image_buffer(
      self, image_buf: Any, num_bytes: int, meta_bytes: bytes
  ) -> None:
    """Forwards a prepared image buffer and metadata under `_native_lock`."""
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib,
          "litert_omni_input_source_push_image",
          ptr,
          image_buf,
          num_bytes,
          meta_bytes if meta_bytes else None,
          len(meta_bytes),
      )

  def push_image_gen_metadata(
      self,
      *,
      width: int | None = None,
      height: int | None = None,
      num_inference_steps: int | None = None,
      seed: int | None = None,
  ) -> None:
    """Pushes image generation metadata applied to subsequent text prompts.

    Arguments left as `None` keep the C++ runtime defaults (`width=512`,
    `height=512`, `num_inference_steps=4`, `seed=42`).

    Args:
      width: Positive target image width in pixels, or `None` for default.
      height: Positive target image height in pixels, or `None` for default.
      num_inference_steps: Positive denoising step count, or `None` for default.
      seed: Non-negative random seed, or `None` for default.

    Raises:
      TypeError: If a non-`None` argument is not an `int` (or is a `bool`).
      ValueError: If an integer exceeds protobuf integer range.
      LiteRtOmniError: If closed, unbound after session close, or rejected by
        the C API.
    """
    _validate_optional_int(width, "width")
    _validate_optional_int(height, "height")
    _validate_optional_int(num_inference_steps, "num_inference_steps")
    _validate_optional_int(seed, "seed")

    meta = omni_io_pb2.OmniImageGenInputMetadata()
    if width is not None:
      meta.width = width
    if height is not None:
      meta.height = height
    if num_inference_steps is not None:
      meta.num_inference_steps = num_inference_steps
    if seed is not None:
      meta.seed = seed
    serialized = meta.SerializeToString()
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib,
          "litert_omni_input_source_push_image_gen_metadata",
          ptr,
          serialized if serialized else None,
          len(serialized),
      )

  def push_end_of_input_turn(self) -> None:
    """Pushes an end-of-turn sentinel for multi-turn sessions."""
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib, "litert_omni_input_source_push_end_of_input_turn", ptr
      )

  def push_end_of_input(self) -> None:
    """Signals end of input (`PushInputSource::Finish()`) for this stream."""
    with self._native_lock:
      ptr = self._require_open()
      call_checked(
          self._lib, "litert_omni_input_source_push_end_of_input", ptr
      )

  def reset(self) -> None:
    """Clears queued inputs on this source only (`PushInputSource::Reset`).

    Does not reset pipeline or model state on the bound session; call
    `Session.reset()` to reset the full session for a fresh stream.
    """
    with self._native_lock:
      ptr = self._require_open()
      call_checked(self._lib, "litert_omni_input_source_reset", ptr)
