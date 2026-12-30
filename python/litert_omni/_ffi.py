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

"""Low-level LiteRT-Omni C shared library loading and FFI helpers."""

from __future__ import annotations

import array
from collections.abc import Callable
import ctypes
import enum
from importlib import resources
import os
import sys
import threading
from typing import Any

from runtime.proto import omni_io_pb2

from . import interfaces


class c_string_p(ctypes.c_char_p):  # pylint: disable=invalid-name
  """Custom ctypes type that automatically encodes Python `str` to UTF-8."""

  @classmethod
  def from_param(cls, obj: Any) -> Any:
    if obj is None:
      return None
    if isinstance(obj, str):
      if "\x00" in obj:
        raise ValueError("String argument must not contain embedded NUL bytes.")
      return obj.encode("utf-8")
    if isinstance(obj, bytes) and b"\x00" in obj:
      raise ValueError(
          "Byte string argument must not contain embedded NUL bytes."
      )
    return obj


# C-compatible callback type matching `LiteRtOmniStreamCallback` in
# `omni/c/session.h`.
STREAM_CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


class LogSeverity(enum.IntEnum):
  """Minimum log severity for `set_min_log_severity`.

  Mirrors `LiteRtOmniLogSeverity` in `omni/c/common.h`. `SILENT` disables all
  logs.
  """

  VERBOSE = 0
  DEBUG = 1
  INFO = 2
  WARNING = 3
  ERROR = 4
  FATAL = 5
  SILENT = 1000


class OutputType(enum.IntEnum):
  """Variant tag mirroring `LiteRtOmniOutputType` in `omni/c/output.h`."""

  END_OF_OUTPUT = 0
  END_OF_OUTPUT_TURN = 1
  TEXT = 2
  AUDIO = 3
  IMAGE = 4


class StatusCode(enum.IntEnum):
  """Status code of a `LiteRtOmniError`.

  Mirrors `LiteRtOmniStatusCode` in `omni/c/error_reporter.h`, which matches
  `absl::StatusCode` 1:1.
  """

  OK = 0
  CANCELLED = 1
  UNKNOWN = 2
  INVALID_ARGUMENT = 3
  DEADLINE_EXCEEDED = 4
  NOT_FOUND = 5
  ALREADY_EXISTS = 6
  PERMISSION_DENIED = 7
  RESOURCE_EXHAUSTED = 8
  FAILED_PRECONDITION = 9
  ABORTED = 10
  OUT_OF_RANGE = 11
  UNIMPLEMENTED = 12
  INTERNAL = 13
  UNAVAILABLE = 14
  DATA_LOSS = 15
  UNAUTHENTICATED = 16


class LiteRtOmniError(RuntimeError):
  """Failure reported by a LiteRT-Omni C API call or async stream.

  Inherits from `RuntimeError` so callers catching `RuntimeError` continue to
  handle runtime failures while callers needing structured dispatch can inspect
  `status_code`.

  Attributes:
    status_code: The parsed `StatusCode` of the failure, or `None` if the native
      library reported a status code unknown to this version of the binding.
  """

  def __init__(
      self,
      message: str,
      *,
      status_code: StatusCode | None = None,
  ) -> None:
    """Initializes the error with a message and optional status code."""
    super().__init__(message)
    self.status_code = status_code


def status_code_from_int(status: int) -> StatusCode | None:
  """Converts a raw C `LiteRtOmniStatusCode` integer to `StatusCode` or `None`.

  Args:
    status: Integer status code returned by the C library.

  Returns:
    The corresponding `StatusCode`, or `None` if `status` is unrecognized.
  """
  try:
    return StatusCode(status)
  except ValueError:
    return None


_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_LIB_REALPATH: str | None = None
_DLL_DIRS: list[Any] = []
_UNSET = object()


def _register_windows_dll_dir(lib_path: str) -> tuple[Any, Any]:
  """Registers the shared library's directory for Windows DLL resolution.

  Args:
    lib_path: Path to the shared library being loaded.

  Returns:
    A `(dll_handle, prev_path)` pair for committing or rolling back the
    registration if loading fails. `prev_path` is `_UNSET` when `PATH` was not
    modified, `None` when `PATH` was newly created, or the previous `PATH`
    string when `PATH` was updated.
  """
  if os.name != "nt":
    return (None, _UNSET)
  dll_dir = os.path.dirname(os.path.abspath(lib_path))
  dll_handle = os.add_dll_directory(dll_dir)  # pyrefly: ignore[missing-attribute]
  prev_path: Any = _UNSET
  path_env = os.environ.get("PATH")
  path_parts = path_env.split(os.pathsep) if path_env else []
  if dll_dir.lower() not in {p.lower() for p in path_parts}:
    prev_path = path_env
    os.environ["PATH"] = os.pathsep.join([dll_dir] + path_parts)
  return (dll_handle, prev_path)


def _rollback_windows_dll_dir(dll_handle: Any, prev_path: Any) -> None:
  """Rolls back a Windows DLL directory registration after a load failure."""
  if dll_handle is not None:
    dll_handle.close()
  if prev_path is _UNSET:
    return
  if prev_path is None:
    os.environ.pop("PATH", None)
  else:
    os.environ["PATH"] = prev_path


def _resolve_lib_path(path: str | os.PathLike[str], *, source: str) -> str:
  """Resolves `path` to an absolute file path, rejecting missing/dir targets."""
  resolved = os.path.abspath(os.fspath(path))
  if not os.path.isfile(resolved):
    raise FileNotFoundError(
        f"{source} does not point to an existing file: {resolved!r}"
    )
  return resolved


def _candidate_lib_names() -> tuple[str, ...]:
  """Returns candidate production shared library filenames for this platform."""
  if sys.platform == "win32":
    return ("litert-omni.dll",)
  if sys.platform == "darwin":
    return ("liblitert-omni.dylib", "liblitert-omni.so")
  return ("liblitert-omni.so",)


def _load_cdll_from_path(lib_path: str) -> ctypes.CDLL:
  """Loads a LiteRT-Omni shared library from `lib_path` and configures FFI."""
  dll_handle, prev_path = _register_windows_dll_dir(lib_path)
  try:
    lib = ctypes.CDLL(lib_path)
    _setup_lib_signatures(lib)
  except BaseException:
    _rollback_windows_dll_dir(dll_handle, prev_path)
    raise
  if dll_handle is not None:
    _DLL_DIRS.append(dll_handle)
  return lib


def load_library(path: str | os.PathLike[str]) -> None:
  """Loads the LiteRT-Omni C shared library from an explicit path.

  Call this before creating an `Engine` or `InputSource` to point the binding
  at a custom or test shared library (for example, a library linked with a
  custom model set).

  The native library can only be loaded once per process. Calling
  `load_library()` again with a path resolving to the already-loaded library is
  an idempotent no-op; calling it with a different library raises
  `LiteRtOmniError` with `StatusCode.FAILED_PRECONDITION`.

  Args:
    path: Filesystem path to the LiteRT-Omni shared library file.

  Raises:
    FileNotFoundError: If `path` does not point to an existing file.
    LiteRtOmniError: With `StatusCode.FAILED_PRECONDITION` if a different
      shared library is already loaded in this process.
    OSError: If loading the shared library fails.
  """
  global _LIB, _LIB_REALPATH
  resolved = _resolve_lib_path(path, source="LiteRT-Omni shared library")
  realpath = os.path.realpath(resolved)
  with _LIB_LOCK:
    if _LIB is not None:
      if realpath == _LIB_REALPATH:
        return
      raise LiteRtOmniError(
          "A different LiteRT-Omni shared library is already loaded"
          f" ({_LIB_REALPATH!r}); cannot load {realpath!r}.",
          status_code=StatusCode.FAILED_PRECONDITION,
      )
    _LIB = _load_cdll_from_path(resolved)
    _LIB_REALPATH = realpath


def _get_lib() -> ctypes.CDLL:
  """Loads (if needed) and returns the LiteRT-Omni C shared library."""
  global _LIB, _LIB_REALPATH
  if _LIB is not None:
    return _LIB

  with _LIB_LOCK:
    if _LIB is not None:
      return _LIB

    # 1. Explicit environment variable override (skipped under python -I/-E).
    env_path = (
        None
        if sys.flags.ignore_environment
        else os.environ.get("LITERT_OMNI_LIB_PATH")
    )
    if env_path:
      resolved = _resolve_lib_path(env_path, source="LITERT_OMNI_LIB_PATH")
      _LIB = _load_cdll_from_path(resolved)
      _LIB_REALPATH = os.path.realpath(resolved)
      return _LIB

    lib_names = _candidate_lib_names()

    # 2. Packaged library via importlib.resources (handles wheels and .par).
    for name in lib_names:
      try:
        ref = resources.files(__package__) / name
        with resources.as_file(ref) as path:
          if path.is_file():
            resolved = os.path.abspath(str(path))
            _LIB = _load_cdll_from_path(resolved)
            _LIB_REALPATH = os.path.realpath(resolved)
            return _LIB
      except (ImportError, FileNotFoundError, TypeError):
        pass

    # 3. Direct runfiles path for the production shared library.
    base_dir = os.path.dirname(__file__)
    for name in lib_names:
      path = os.path.abspath(os.path.join(base_dir, "../../omni/c", name))
      if os.path.isfile(path):
        _LIB = _load_cdll_from_path(path)
        _LIB_REALPATH = os.path.realpath(path)
        return _LIB

    raise RuntimeError(
        f"Could not find {lib_names[0]}. Ensure it is built and included in"
        " the package or runfiles, or specify it via load_library() /"
        " LITERT_OMNI_LIB_PATH."
    )


get_lib = _get_lib


def _setup_lib_signatures(lib: Any) -> None:
  """Configures ctypes `argtypes` and `restype` for all 37 C API symbols."""
  # Error reporting (2 symbols).
  lib.litert_omni_get_last_error_message.restype = ctypes.c_char_p
  lib.litert_omni_get_last_error_message.argtypes = []

  lib.litert_omni_clear_last_error.restype = None
  lib.litert_omni_clear_last_error.argtypes = []

  # Common: version and logging (2 symbols).
  lib.litert_omni_get_api_version.restype = ctypes.c_int
  lib.litert_omni_get_api_version.argtypes = [
      ctypes.POINTER(ctypes.c_int),
      ctypes.POINTER(ctypes.c_int),
      ctypes.POINTER(ctypes.c_int),
  ]

  lib.litert_omni_set_min_log_level.restype = ctypes.c_int
  lib.litert_omni_set_min_log_level.argtypes = [ctypes.c_int]

  # Registry introspection (5 symbols).
  lib.litert_omni_is_model_registered.restype = ctypes.c_int
  lib.litert_omni_is_model_registered.argtypes = [
      c_string_p,
      ctypes.POINTER(ctypes.c_bool),
  ]

  lib.litert_omni_list_registered_models.restype = ctypes.c_int
  lib.litert_omni_list_registered_models.argtypes = [
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_string_list_get_count.restype = ctypes.c_int
  lib.litert_omni_string_list_get_count.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_size_t),
  ]

  lib.litert_omni_string_list_get_at.restype = ctypes.c_int
  lib.litert_omni_string_list_get_at.argtypes = [
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.POINTER(ctypes.c_char_p),
  ]

  lib.litert_omni_string_list_delete.restype = None
  lib.litert_omni_string_list_delete.argtypes = [ctypes.c_void_p]

  # Engine (4 symbols).
  lib.litert_omni_engine_create.restype = ctypes.c_int
  lib.litert_omni_engine_create.argtypes = [
      c_string_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_engine_get_model_name.restype = ctypes.c_int
  lib.litert_omni_engine_get_model_name.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_char_p),
  ]

  lib.litert_omni_engine_create_session.restype = ctypes.c_int
  lib.litert_omni_engine_create_session.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_engine_delete.restype = None
  lib.litert_omni_engine_delete.argtypes = [ctypes.c_void_p]

  # InputSource (10 symbols).
  lib.litert_omni_input_source_create.restype = ctypes.c_int
  lib.litert_omni_input_source_create.argtypes = [
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_input_source_push_text.restype = ctypes.c_int
  lib.litert_omni_input_source_push_text.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
  ]

  lib.litert_omni_input_source_push_audio_metadata.restype = ctypes.c_int
  lib.litert_omni_input_source_push_audio_metadata.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
  ]

  lib.litert_omni_input_source_push_audio.restype = ctypes.c_int
  lib.litert_omni_input_source_push_audio.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
  ]

  lib.litert_omni_input_source_push_image.restype = ctypes.c_int
  lib.litert_omni_input_source_push_image.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.c_void_p,
      ctypes.c_size_t,
  ]

  lib.litert_omni_input_source_push_image_gen_metadata.restype = ctypes.c_int
  lib.litert_omni_input_source_push_image_gen_metadata.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
  ]

  lib.litert_omni_input_source_push_end_of_input_turn.restype = ctypes.c_int
  lib.litert_omni_input_source_push_end_of_input_turn.argtypes = [
      ctypes.c_void_p,
  ]

  lib.litert_omni_input_source_push_end_of_input.restype = ctypes.c_int
  lib.litert_omni_input_source_push_end_of_input.argtypes = [ctypes.c_void_p]

  lib.litert_omni_input_source_reset.restype = ctypes.c_int
  lib.litert_omni_input_source_reset.argtypes = [ctypes.c_void_p]

  lib.litert_omni_input_source_delete.restype = None
  lib.litert_omni_input_source_delete.argtypes = [ctypes.c_void_p]

  # Output (5 symbols).
  lib.litert_omni_output_get_type.restype = ctypes.c_int
  lib.litert_omni_output_get_type.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_int),
  ]

  lib.litert_omni_output_get_text.restype = ctypes.c_int
  lib.litert_omni_output_get_text.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_char_p),
      ctypes.POINTER(ctypes.c_char_p),
  ]

  lib.litert_omni_output_get_audio.restype = ctypes.c_int
  lib.litert_omni_output_get_audio.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_size_t),
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_size_t),
  ]

  lib.litert_omni_output_get_image.restype = ctypes.c_int
  lib.litert_omni_output_get_image.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_size_t),
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_size_t),
  ]

  lib.litert_omni_output_delete.restype = None
  lib.litert_omni_output_delete.argtypes = [ctypes.c_void_p]

  # StreamChunk (4 symbols).
  lib.litert_omni_stream_chunk_get_output.restype = ctypes.c_int
  lib.litert_omni_stream_chunk_get_output.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_stream_chunk_is_final.restype = ctypes.c_int
  lib.litert_omni_stream_chunk_is_final.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_bool),
  ]

  lib.litert_omni_stream_chunk_get_error.restype = ctypes.c_int
  lib.litert_omni_stream_chunk_get_error.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_char_p),
  ]

  lib.litert_omni_stream_chunk_get_status_code.restype = ctypes.c_int
  lib.litert_omni_stream_chunk_get_status_code.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_int),
  ]

  # Session (5 symbols).
  lib.litert_omni_session_process_next.restype = ctypes.c_int
  lib.litert_omni_session_process_next.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_session_process_async.restype = ctypes.c_int
  lib.litert_omni_session_process_async.argtypes = [
      ctypes.c_void_p,
      STREAM_CALLBACK_TYPE,
      ctypes.c_void_p,
  ]

  lib.litert_omni_session_flush.restype = ctypes.c_int
  lib.litert_omni_session_flush.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
  ]

  lib.litert_omni_session_reset.restype = ctypes.c_int
  lib.litert_omni_session_reset.argtypes = [ctypes.c_void_p]

  lib.litert_omni_session_delete.restype = None
  lib.litert_omni_session_delete.argtypes = [ctypes.c_void_p]


def check_status(lib: Any, func_name: str, status: int) -> None:
  """Raises `LiteRtOmniError` if `status` is not `StatusCode.OK`.

  Must be invoked on the same thread immediately after the C call so the
  thread-local last error message corresponds to `status`.

  Args:
    lib: The loaded C library instance.
    func_name: Name of the C API function that returned `status`.
    status: Raw `LiteRtOmniStatusCode` returned by `func_name`.

  Raises:
    LiteRtOmniError: If `status != StatusCode.OK`.
  """
  if status == StatusCode.OK:
    return
  parsed_code = status_code_from_int(status)
  code_name = (
      parsed_code.name if parsed_code is not None else "UNKNOWN_STATUS_CODE"
  )
  raw_message = lib.litert_omni_get_last_error_message()
  message = (
      raw_message.decode("utf-8", errors="replace")
      if raw_message
      else "no error message"
  )
  raise LiteRtOmniError(
      f"{func_name} failed with status {code_name} ({status}): {message}",
      status_code=parsed_code,
  )


def call_checked(lib: Any, func_name: str, *args: Any) -> None:
  """Calls a status-returning C API function and checks its status."""
  check_status(lib, func_name, getattr(lib, func_name)(*args))


def create_checked(lib: Any, func_name: str, *args: Any) -> int:
  """Calls a C API constructor returning an opaque handle via out-parameter.

  Args:
    lib: The loaded C library instance.
    func_name: Name of the C API constructor taking a trailing `void**`.
    *args: Arguments forwarded before the out-parameter.

  Returns:
    Non-null native handle integer owned by the caller.

  Raises:
    LiteRtOmniError: On C error or if the call succeeded with a NULL handle
      (`StatusCode.INTERNAL`).
  """
  out = ctypes.c_void_p()
  call_checked(lib, func_name, *args, ctypes.byref(out))
  if out.value is None:
    raise LiteRtOmniError(
        f"{func_name} returned a null handle",
        status_code=StatusCode.INTERNAL,
    )
  return out.value


def get_checked(
    lib: Any, func_name: str, out_type: type[Any], *args: Any
) -> Any:
  """Calls a C API getter returning its value via a trailing out-parameter."""
  out = out_type()
  call_checked(lib, func_name, *args, ctypes.byref(out))
  return getattr(out, "value", out)


def read_stream_chunk_error(
    lib: Any,
    chunk_ptr: Any,
    *,
    get_fn: Callable[..., Any] | None = None,
) -> LiteRtOmniError | None:
  """Returns `LiteRtOmniError` if `chunk_ptr` carries an error, else `None`."""
  getter = get_checked if get_fn is None else get_fn
  error_msg = getter(
      lib,
      "litert_omni_stream_chunk_get_error",
      ctypes.c_char_p,
      chunk_ptr,
  )
  raw_code = getter(
      lib,
      "litert_omni_stream_chunk_get_status_code",
      ctypes.c_int,
      chunk_ptr,
  )
  if not error_msg and raw_code == StatusCode.OK:
    return None
  parsed_code = status_code_from_int(raw_code)
  if error_msg:
    message = error_msg.decode("utf-8", errors="replace")
  else:
    code_name = (
        parsed_code.name if parsed_code is not None else "UNKNOWN_STATUS_CODE"
    )
    message = f"Stream failed with status {code_name} ({raw_code})"
  return LiteRtOmniError(message, status_code=parsed_code)


def read_output(lib: Any, output_ptr: Any) -> interfaces.Output:
  """Copies a `LiteRtOmniOutput*` into an immutable Python `Output` object.

  Does not delete `output_ptr`; callers owning the handle (from `process_next`
  or `flush`) must call `litert_omni_output_delete`, whereas borrowed handles
  from `litert_omni_stream_chunk_get_output` must never be deleted.

  Args:
    lib: The loaded C library instance.
    output_ptr: Non-null `LiteRtOmniOutput*` handle.

  Returns:
    The decoded immutable `Output` variant.

  Raises:
    LiteRtOmniError: On C API error or unrecognized output variant type.
  """
  raw_type = get_checked(
      lib, "litert_omni_output_get_type", ctypes.c_int, output_ptr
  )
  if raw_type == OutputType.END_OF_OUTPUT:
    return interfaces.EndOfOutput()
  if raw_type == OutputType.END_OF_OUTPUT_TURN:
    return interfaces.EndOfOutputTurn()
  if raw_type == OutputType.TEXT:
    confirmed = ctypes.c_char_p()
    unconfirmed = ctypes.c_char_p()
    call_checked(
        lib,
        "litert_omni_output_get_text",
        output_ptr,
        ctypes.byref(confirmed),
        ctypes.byref(unconfirmed),
    )
    return interfaces.TextOutput(
        confirmed_text=confirmed.value.decode("utf-8")
        if confirmed.value
        else "",
        unconfirmed_text=unconfirmed.value.decode("utf-8")
        if unconfirmed.value
        else "",
    )
  if raw_type == OutputType.AUDIO:
    samples_ptr = ctypes.c_void_p()
    num_samples = ctypes.c_size_t()
    meta_ptr = ctypes.c_void_p()
    meta_size = ctypes.c_size_t()
    call_checked(
        lib,
        "litert_omni_output_get_audio",
        output_ptr,
        ctypes.byref(samples_ptr),
        ctypes.byref(num_samples),
        ctypes.byref(meta_ptr),
        ctypes.byref(meta_size),
    )
    meta = omni_io_pb2.OmniAudioOutputMetadata()
    if meta_ptr.value and meta_size.value > 0:
      meta.ParseFromString(ctypes.string_at(meta_ptr.value, meta_size.value))
    pcm_samples = array.array("f")
    if samples_ptr.value and num_samples.value > 0:
      pcm_samples.frombytes(
          ctypes.string_at(
              samples_ptr.value,
              num_samples.value * ctypes.sizeof(ctypes.c_float),
          )
      )
    return interfaces.AudioOutput(
        pcm_samples=pcm_samples,
        sample_rate_hz=meta.sample_rate_hz,
    )
  if raw_type == OutputType.IMAGE:
    data_ptr = ctypes.c_void_p()
    num_bytes = ctypes.c_size_t()
    meta_ptr = ctypes.c_void_p()
    meta_size = ctypes.c_size_t()
    call_checked(
        lib,
        "litert_omni_output_get_image",
        output_ptr,
        ctypes.byref(data_ptr),
        ctypes.byref(num_bytes),
        ctypes.byref(meta_ptr),
        ctypes.byref(meta_size),
    )
    meta = omni_io_pb2.OmniImageOutputMetadata()
    if meta_ptr.value and meta_size.value > 0:
      meta.ParseFromString(ctypes.string_at(meta_ptr.value, meta_size.value))
    rgb_data = (
        ctypes.string_at(data_ptr.value, num_bytes.value)
        if data_ptr.value and num_bytes.value > 0
        else b""
    )
    return interfaces.ImageOutput(
        rgb_data=rgb_data,
        width=meta.width,
        height=meta.height,
        channels=meta.channels if meta.HasField("channels") else 3,
    )
  raise LiteRtOmniError(
      f"Unknown LiteRtOmniOutputType: {raw_type}",
      status_code=StatusCode.INTERNAL,
  )


def clear_last_error() -> None:
  """Clears the calling thread's native last error message."""
  _get_lib().litert_omni_clear_last_error()


def get_last_error_message() -> str | None:
  """Returns the calling thread's native last error message, or `None`."""
  raw = _get_lib().litert_omni_get_last_error_message()
  return raw.decode("utf-8", errors="replace") if raw else None


def get_api_version() -> tuple[int, int, int]:
  """Returns the `(major, minor, patch)` version of the loaded C library."""
  lib = _get_lib()
  major = ctypes.c_int()
  minor = ctypes.c_int()
  patch = ctypes.c_int()
  call_checked(
      lib,
      "litert_omni_get_api_version",
      ctypes.byref(major),
      ctypes.byref(minor),
      ctypes.byref(patch),
  )
  return (major.value, minor.value, patch.value)


def set_min_log_severity(severity: LogSeverity) -> None:
  """Sets the minimum log severity for LiteRT-Omni and underlying LiteRT logs.

  Args:
    severity: Minimum log severity level.

  Raises:
    TypeError: If `severity` is not an `int` / `LogSeverity` (or is a `bool`).
    ValueError: If `severity` is outside the 32-bit signed `int` range.
    LiteRtOmniError: If `severity` is not a recognized C log severity level.
  """
  if isinstance(severity, bool) or not isinstance(severity, int):
    raise TypeError(
        f"severity must be a LogSeverity, got {type(severity).__name__}."
    )
  if ctypes.c_int(severity).value != severity:
    raise ValueError(
        f"severity is out of 32-bit signed int range: {severity}."
    )
  lib = _get_lib()
  call_checked(lib, "litert_omni_set_min_log_level", int(severity))


def is_model_registered(model_name: str) -> bool:
  """Returns whether `model_name` (or alias) is registered in OmniRegistry.

  Args:
    model_name: Model name or alias to query.

  Raises:
    TypeError: If `model_name` is not a `str`.
    ValueError: If `model_name` contains embedded NUL bytes.
  """
  if not isinstance(model_name, str):
    raise TypeError(
        f"model_name must be a str, got {type(model_name).__name__}."
    )
  if "\x00" in model_name:
    raise ValueError("model_name must not contain embedded NUL bytes.")
  lib = _get_lib()
  return bool(
      get_checked(
          lib, "litert_omni_is_model_registered", ctypes.c_bool, model_name
      )
  )


def list_registered_models() -> list[str]:
  """Returns all registered model names and aliases, sorted."""
  lib = _get_lib()
  list_ptr = create_checked(lib, "litert_omni_list_registered_models")
  try:
    count = get_checked(
        lib, "litert_omni_string_list_get_count", ctypes.c_size_t, list_ptr
    )
    models: list[str] = []
    for index in range(count):
      raw = get_checked(
          lib,
          "litert_omni_string_list_get_at",
          ctypes.c_char_p,
          list_ptr,
          index,
      )
      models.append(raw.decode("utf-8") if raw else "")
    return models
  finally:
    lib.litert_omni_string_list_delete(list_ptr)
