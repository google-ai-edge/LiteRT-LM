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

"""Engine wrapper for LiteRT-Omni."""

from __future__ import annotations

import ctypes
import threading
import types
from typing import Any

from google.protobuf import message

from google.protobuf import any_pb2
from runtime.proto import omni_engine_settings_pb2

from . import _lifecycle
from . import input_source as input_source_lib
from . import interfaces
from . import session as session_lib
from ._ffi import _get_lib
from ._ffi import create_checked
from ._ffi import get_checked
from ._ffi import LiteRtOmniError
from ._ffi import StatusCode


_GPU_PRECISION_TO_PROTO = types.MappingProxyType({
    interfaces.GpuPrecision.UNSPECIFIED: (
        omni_engine_settings_pb2.OmniEngineSettings.GPU_PRECISION_UNSPECIFIED
    ),
    interfaces.GpuPrecision.FP16: (
        omni_engine_settings_pb2.OmniEngineSettings.GPU_PRECISION_FP16
    ),
    interfaces.GpuPrecision.FP16_WITH_FP32_ACCUM: (
        omni_engine_settings_pb2.OmniEngineSettings.GPU_PRECISION_FP16_WITH_FP32_ACCUM
    ),
    interfaces.GpuPrecision.FP32: (
        omni_engine_settings_pb2.OmniEngineSettings.GPU_PRECISION_FP32
    ),
})


def _validate_optional_str(value: Any, name: str) -> None:
  """Raises `TypeError` if `value` is neither `None` nor `str`."""
  if value is not None and not isinstance(value, str):
    raise TypeError(
        f"{name} must be a str or None, got {type(value).__name__}."
    )


def _serialize_any_proto(
    value: message.Message | bytes | None, name: str
) -> bytes:
  """Serializes an optional protobuf `Message` or raw `Any` bytes.

  Args:
    value: `google.protobuf.any_pb2.Any` (serialized directly; must have a
      non-empty `type_url`), any other protobuf `message.Message` (auto-packed
      into `Any` and serialized), raw pre-serialized `Any` `bytes`, or `None`
      (no override).
    name: Parameter name used in error messages.

  Returns:
    Serialized `google.protobuf.Any` bytes, or `b""` when `value` is `None`.

  Raises:
    TypeError: If `value` is not a protobuf `Message`, `bytes`, or `None`.
    ValueError: If `value` is a `google.protobuf.Any` with an empty `type_url`.
  """
  if value is None:
    return b""
  if isinstance(value, bytes):
    return value
  if isinstance(value, message.Message):
    descriptor = getattr(value, "DESCRIPTOR", None)
    if getattr(descriptor, "full_name", None) == "google.protobuf.Any":
      if not getattr(value, "type_url", ""):
        raise ValueError(
            f"{name} is an unpacked google.protobuf.Any with an empty type_url."
        )
      return value.SerializeToString()
    packed = any_pb2.Any()
    packed.Pack(value)
    return packed.SerializeToString()
  raise TypeError(
      f"{name} must be a protobuf Message, bytes, or None, got"
      f" {type(value).__name__}."
  )


class Engine(interfaces.AbstractEngine):
  """LiteRT-Omni engine managing loaded model resources and session creation.

  `Engine`, `Session`, and `InputSource` may be closed in any order: open
  sessions retain an internal reference to the underlying C++ engine until they
  are closed.
  """

  def __init__(
      self,
      model_name: str | None = None,
      *,
      model_path: str | None = None,
      backend: interfaces.Backend | None = None,
      cache_dir: str | None = None,
      model_remote_url: str | None = None,
      npu_model_remote_url_pattern: str | None = None,
      tokenizer_path: str | None = None,
      tokenizer_remote_url: str | None = None,
      session_config: message.Message | bytes | None = None,
      metadata: message.Message | bytes | None = None,
  ) -> None:
    """Initializes a LiteRT-Omni engine.

    Only arguments explicitly set to non-`None` values are written to
    `OmniEngineSettings`, leaving unset fields to use C++ runtime defaults.
    When both `model_path` and `cache_dir` are omitted, the C++ runtime
    defaults model downloads and caches to `/tmp/omni_models`; callers on
    multi-user systems should pass an explicit `model_path` or a private
    `cache_dir`.

    Args:
      model_name: Registered Omni model name or alias, or `None` to infer the
        model name from `model_path` via `OmniRegistry::FindModelNameForPath`.
      model_path: Local file or directory path to the model assets, or `None`.
      backend: Execution backend (`Backend.CPU(...)`, `Backend.GPU(...)`, or
        `Backend.NPU(...)`), or `None` to keep the C++ runtime default.
      cache_dir: Directory for model caches (or `":nocache"`), or `None`.
      model_remote_url: Optional remote download URL for model assets, or
        `None`.
      npu_model_remote_url_pattern: Optional remote URL pattern for NPU model
        assets, or `None`.
      tokenizer_path: Optional explicit local path to tokenizer assets, or
        `None`.
      tokenizer_remote_url: Optional remote download URL for tokenizer assets,
        or `None`.
      session_config: Optional task session config protobuf (`message.Message`,
        auto-packed into `google.protobuf.Any`), pre-packed `any_pb2.Any`, raw
        serialized `Any` `bytes`, or `None` for no override.
      metadata: Optional task metadata protobuf (`message.Message`, auto-packed
        into `google.protobuf.Any`), pre-packed `any_pb2.Any`, raw serialized
        `Any` `bytes`, or `None` for no override.

    Raises:
      TypeError: If an argument has an invalid Python type.
      ValueError: If `session_config` or `metadata` is an unpacked
        `google.protobuf.Any` with an empty `type_url`.
      LiteRtOmniError: If model lookup, proto parsing, or native engine
        creation fails.
    """
    _validate_optional_str(model_name, "model_name")
    _validate_optional_str(model_path, "model_path")
    _validate_optional_str(cache_dir, "cache_dir")
    _validate_optional_str(model_remote_url, "model_remote_url")
    _validate_optional_str(
        npu_model_remote_url_pattern, "npu_model_remote_url_pattern"
    )
    _validate_optional_str(tokenizer_path, "tokenizer_path")
    _validate_optional_str(tokenizer_remote_url, "tokenizer_remote_url")

    settings = omni_engine_settings_pb2.OmniEngineSettings()
    if backend is not None:
      if isinstance(backend, interfaces.CPU):
        settings.backend = (
            omni_engine_settings_pb2.OmniEngineSettings.BACKEND_CPU
        )
        if backend.thread_count is not None:
          settings.num_threads = backend.thread_count
      elif isinstance(backend, interfaces.GPU):
        settings.backend = (
            omni_engine_settings_pb2.OmniEngineSettings.BACKEND_GPU
        )
        if backend.precision is not None:
          settings.gpu_precision = _GPU_PRECISION_TO_PROTO[backend.precision]
      elif isinstance(backend, interfaces.NPU):
        settings.backend = (
            omni_engine_settings_pb2.OmniEngineSettings.BACKEND_NPU
        )
        if backend.litert_dispatch_lib_dir is not None:
          settings.litert_dispatch_lib_dir = backend.litert_dispatch_lib_dir
        if backend.allow_cpu_fallback is not None:
          settings.npu_allow_cpu_fallback = backend.allow_cpu_fallback
      else:
        raise TypeError(
            "backend must be a Backend instance or None, got"
            f" {type(backend).__name__}."
        )

    if cache_dir is not None:
      settings.cache_dir = cache_dir
    if model_path is not None:
      settings.model_path = model_path
    if model_remote_url is not None:
      settings.model_remote_url = model_remote_url
    if npu_model_remote_url_pattern is not None:
      settings.npu_model_remote_url_pattern = npu_model_remote_url_pattern
    if tokenizer_path is not None:
      settings.tokenizer_path = tokenizer_path
    if tokenizer_remote_url is not None:
      settings.tokenizer_remote_url = tokenizer_remote_url

    settings_bytes = settings.SerializeToString()
    session_config_bytes = _serialize_any_proto(
        session_config, "session_config"
    )
    metadata_bytes = _serialize_any_proto(metadata, "metadata")

    self._lib: Any = _get_lib()
    self._state_lock = threading.Lock()
    self._lock = threading.Lock()
    self._closed = False
    self._ptr: int | None = None
    self._ptr = create_checked(
        self._lib,
        "litert_omni_engine_create",
        model_name,
        settings_bytes if settings_bytes else None,
        len(settings_bytes),
        session_config_bytes if session_config_bytes else None,
        len(session_config_bytes),
        metadata_bytes if metadata_bytes else None,
        len(metadata_bytes),
    )

  def __enter__(self) -> Engine:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the engine when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  def close(self) -> None:
    """Deletes the native engine handle. Calling it again has no effect.

    Safe to call while sessions created from this engine are still open: open
    sessions retain an internal reference to the underlying C++ engine until
    they are closed.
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
    """Deletes the native engine handle under `_lock`."""
    try:
      with self._lock:
        ptr, self._ptr = self._ptr, None
        if ptr and self._lib:
          self._lib.litert_omni_engine_delete(ptr)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _require_open(self) -> int:
    """Returns the native engine pointer or raises `FAILED_PRECONDITION`."""
    if self._closed or self._ptr is None:
      raise LiteRtOmniError(
          "Engine is closed.",
          status_code=StatusCode.FAILED_PRECONDITION,
      )
    return self._ptr

  @property
  def model_name(self) -> str:
    """The resolved model name for this engine."""
    with self._lock:
      ptr = self._require_open()
      raw = get_checked(
          self._lib, "litert_omni_engine_get_model_name", ctypes.c_char_p, ptr
      )
      return raw.decode("utf-8") if raw else ""

  def create_session(
      self, input_source: interfaces.AbstractInputSource | None = None
  ) -> session_lib.Session:
    """Creates a new `Session` bound to `input_source` (or a new `InputSource`).

    Args:
      input_source: An unbound `InputSource` to bind to the new session, or
        `None` to create one implicitly (owned and closed by the returned
        `Session`). Each `InputSource` may be passed to `create_session()` at
        most once.

    Returns:
      A new `Session` instance.

    Raises:
      TypeError: If `input_source` is neither an `InputSource` nor `None`.
      LiteRtOmniError: If the engine or `input_source` is closed, `input_source`
        was already bound (`FAILED_PRECONDITION`), or native session creation
        fails.
    """
    if input_source is not None and not isinstance(
        input_source, input_source_lib.InputSource
    ):
      raise TypeError(
          "input_source must be an InputSource or None, got"
          f" {type(input_source).__name__}."
      )

    owns_input_source = input_source is None
    bound_source = (
        input_source_lib.InputSource()
        if input_source is None
        else input_source
    )

    try:
      with self._lock:
        engine_ptr = self._require_open()
        with bound_source._native_lock:  # pylint: disable=protected-access
          source_ptr = bound_source._require_open()  # pylint: disable=protected-access
          session_ptr = create_checked(
              self._lib,
              "litert_omni_engine_create_session",
              engine_ptr,
              source_ptr,
          )
    except BaseException:
      if owns_input_source:
        bound_source.close()
      raise

    return session_lib.Session(
        self._lib,
        session_ptr,
        engine=self,
        input_source=bound_source,
        owns_input_source=owns_input_source,
    )
