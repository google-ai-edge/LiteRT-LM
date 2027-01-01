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

"""Shared options and helper functions for LiteRT-LM CLI."""

import collections.abc
import http.client
import os
import pathlib
import shutil
import tempfile
import textwrap
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import click

from litert_lm_cli import config


def parse_config_opt(unused_ctx, unused_param, value):
  """Click callback for --config option to set the custom config path."""
  if value is not None:
    config.set_config_path(value)
  return value


def config_option(f):
  """Decorator for the --config option."""
  f = click.option(
      "--config",
      type=click.Path(exists=True, dir_okay=False, path_type=str),
      default=None,
      callback=parse_config_opt,
      is_eager=True,
      expose_value=False,
      help=(
          "Path to a custom config.json file to use instead of the default"
          " ~/.litert-lm/config.json."
      ),
  )(f)
  return f


def parse_bool_opt(unused_ctx, unused_param, value):
  """Click callback to parse boolean option strings into bool | None.

  Args:
    unused_ctx: The click context.
    unused_param: The click parameter.
    value: The value to parse ("true" or "false").

  Returns:
    True for "true", False for "false", and None if not set.
  """
  if value is None:
    return None
  if isinstance(value, bool):
    return value
  value_lower = str(value).lower()
  if value_lower == "true":
    return True
  elif value_lower == "false":
    return False
  return value


SPECULATIVE_DECODING_MODES = ("on", "off", "adaptive")


def normalize_speculative_decoding(value) -> str | None:
  """Returns the speculative decoding mode of an option or config value.

  Args:
    value: "on", "off" or "adaptive" (case-insensitive), or, deprecated, a
      boolean or "true"/"false" (True is "on" and False is "off").

  Returns:
    "on", "off" or "adaptive", or None if `value` is None.

  Raises:
    ValueError: If `value` is not a valid speculative decoding mode.
  """
  if value is None:
    return None
  if isinstance(value, bool):
    return "on" if value else "off"
  value_lower = str(value).lower()
  if value_lower == "true":
    return "on"
  if value_lower == "false":
    return "off"
  if value_lower in SPECULATIVE_DECODING_MODES:
    return value_lower
  raise ValueError(
      f"Invalid speculative decoding mode: {value!r}. Expected one of"
      f" {', '.join(SPECULATIVE_DECODING_MODES)}."
  )


def parse_speculative_decoding(ctx, unused_param, value):
  """Click callback for the --speculative-decoding option.

  Args:
    ctx: The click context.
    unused_param: The click parameter.
    value: "on", "off" or "adaptive", or the deprecated "true"/"false".

  Returns:
    "on", "off" or "adaptive", or None if not set.
  """
  if (
      value is not None
      and str(value).lower() in ("true", "false")
      and (ctx is None or not ctx.resilient_parsing)
  ):
    click.echo(
        click.style(
            "Warning: '--speculative-decoding true/false' is deprecated and"
            " will be removed in the future. Please use"
            " '--speculative-decoding on/off' instead.",
            fg="yellow",
        ),
        err=True,
    )
  return normalize_speculative_decoding(value)


def _has_room_for_copy(directory: str, path: str) -> bool:
  """Returns whether `directory` has free space for a copy of file `path`."""
  try:
    return shutil.disk_usage(directory).free >= os.path.getsize(path)
  except OSError:
    return False


def cache_dir_value_from_cache_mode(
    cache: str | None, model_path: str | None = None
) -> str:
  """Returns the cache directory value for the given cache mode.

  Args:
    cache: The cache mode. Valid values are "disk", "memory", "no", or None.
    model_path: The path of a model that runs on this machine. With "disk" or
      None, its directory is returned if it is writable. Leave it unset for a
      model that runs on another device.

  Returns:
    The cache directory value as a string.

  Raises:
    ValueError: If the cache mode is invalid.
  """
  if cache is None or cache == "disk":
    # An empty value also caches next to the model, except on the Apple
    # CoreAI backend, which keeps its compiled model only when given an
    # explicit directory. It also keeps a copy of the model's CoreAI bundle
    # there and fails to load if that copy does not fit, so the directory
    # must have room for the model file.
    if model_path:
      model_dir = os.path.dirname(os.path.abspath(model_path))
      if os.access(model_dir, os.W_OK) and _has_room_for_copy(
          model_dir, model_path
      ):
        return model_dir
    return ""
  elif cache == "memory":
    return ":memory"
  elif cache == "no":
    return ":nocache"
  else:
    raise ValueError(f"Invalid cache mode: {cache}")


def huggingface_options(f):
  """Decorator for HuggingFace-related options."""
  f = click.option(
      "--huggingface-token",
      default=None,
      envvar="HF_TOKEN",
      help=(
          "The HuggingFace API token to use when downloading from an"
          " access-gated HuggingFace repository. This can also be set via the"
          " HF_TOKEN environment variable."
      ),
  )(f)
  f = click.option(
      "--from-huggingface-repo",
      default=None,
      help="The HuggingFace repository ID to download the model from, if set.",
  )(f)
  return f


def common_inference_options(f):
  """Decorator for common options shared across commands."""
  f = config_option(f)
  f = huggingface_options(f)
  f = click.option(
      "--verbose",
      is_flag=True,
      default=False,
      help="Whether to enable verbose logging.",
  )(f)
  f = click.option(
      "--cache",
      type=click.Choice(["disk", "memory", "no"]),
      default=None,
      help=textwrap.dedent("""\
          \b
          Caching mode for compiled model artifacts to speed up startup. If not
          set, use the model's configured value.
            - disk: Persists compiled artifacts to a file next to the model.
            - memory: Caches compiled artifacts in RAM (CPU backend only, not available on Windows).
            - no: Disables caching (recompiles on every run).
          """),
  )(f)
  f = click.option(
      "--speculative-decoding",
      is_flag=False,
      flag_value="on",
      type=click.Choice(
          [*SPECULATIVE_DECODING_MODES, "true", "false"], case_sensitive=False
      ),
      default=None,
      callback=parse_speculative_decoding,
      help=textwrap.dedent("""\
          \b
          Speculative decoding mode ("on", "off", "adaptive"). If not set, use the model's configured value (off by default).
            - on: Speculate on every decode step. It will throw an error if the model does not support it.
            - off: Never speculate.
            - adaptive: Speculate only while it is measured to be faster than plain decoding.
          "true" and "false" are deprecated aliases of "on" and "off".
          """),
  )(f)

  f = click.option(
      "--backend",
      type=click.Choice(["cpu", "gpu", "npu"], case_sensitive=False),
      default=None,
      help="The backend to use. If not set, use the model's configured value.",
  )(f)
  f = click.option(
      "--cpu-thread-count",
      type=click.IntRange(min=1),
      default=None,
      help=(
          "The number of threads to use for the CPU backend. Only takes effect"
          " when the main 'backend' is 'cpu'."
      ),
  )(f)
  f = click.option(
      "--gpu-decode-steps-per-sync",
      type=click.IntRange(min=1),
      default=None,
      help=(
          "The number of decode steps per sync for GPU backend. Only applied"
          " to supported GPU models. Otherwise, ignored."
      ),
  )(f)
  f = click.option(
      "--activation-data-type",
      type=click.Choice(
          ["fp32", "fp16", "int16", "int8"], case_sensitive=False
      ),
      default=None,
      hidden=True,
      help=(
          "The activation data type to use for inference. If not set, use the"
          " default from the engine. Note: This option is experimental and may"
          " not always work.  Currently, it can be used to force FP32 mode when"
          " using a GPU backend."
      ),
  )(f)
  f = click.option(
      "--ringbuffers-local-attention",
      is_flag=False,
      flag_value="true",
      type=click.Choice(["true", "false"], case_sensitive=False),
      default=None,
      callback=parse_bool_opt,
      help=(
          "Whether to use ringbuffers for local attention KV cache to minimize"
          " memory usage on supported models. When disabled, memory is"
          " allocated for the full context length, enabling instant rewinding"
          " at higher memory cost."
      ),
  )(f)
  f = click.option(
      "--head-chunked-attention-mib",
      type=int,
      default=None,
      hidden=True,
      help=(
          "Target size in MiB for splitting prefill attention scores across"
          " query-head chunks on supported GPU models. Negative values disable"
          " chunking, 0 (default) autosizes up to 768 MiB based on available"
          " GPU memory (using 768 MiB when unknown), and positive values set"
          " the target size in MiB. Note: This option is experimental and may"
          " change or be removed."
      ),
  )(f)
  f = click.option(
      "--kv-cache-type",
      type=click.Choice(["DEFAULT", "INT8"], case_sensitive=False),
      default=None,
      hidden=True,
      help=(
          "KV cache quantization type ('DEFAULT' or 'INT8'). 'INT8' enables"
          " dynamic int8 KV cache quantization on global attention layers for"
          " supported Artisan GPU models when static range quantization is not"
          " used. Note: This option is experimental and may change or be"
          " removed."
      ),
  )(f)
  f = click.option(
      "--enable-ynnpack",
      is_flag=False,
      flag_value="true",
      type=click.Choice(["true", "false"], case_sensitive=False),
      default=None,
      callback=parse_bool_opt,
      hidden=True,
      help="Delegate supported CPU operations to YNNPACK before XNNPACK.",
  )(f)
  f = click.option(
      "--gpu-enable-metal-residency-set",
      is_flag=False,
      flag_value="true",
      type=click.Choice(["true", "false"], case_sensitive=False),
      default=None,
      callback=parse_bool_opt,
      hidden=True,
      help=(
          "Whether to use a Metal residency set for the GPU backend on macOS,"
          " keeping model weights and the KV cache resident in GPU memory. Can"
          " speed up GPU inference but increases memory pressure on other"
          " apps. Ignored on other platforms and backends. Note: This option"
          " is experimental and may change or be removed."
      ),
  )(f)
  return f


_DOWNLOAD_CHUNK_SIZE = 1024 * 64


def _size_string_from_bytes(size_in_bytes: int) -> str:
  """Formats bytes to a human-readable string (e.g., 18.2GiB)."""
  size = float(size_in_bytes)
  for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
    if size < 1024.0:
      if unit == "B":
        return f"{int(size)}{unit}"
      return f"{size:.1f}{unit}"
    size /= 1024.0
  return f"{size:.1f}PiB"


def stream_download(
    response: http.client.HTTPResponse,
    *,
    download_dir: pathlib.Path,
    length: int | None,
    format_progress: collections.abc.Callable[[int], str],
) -> pathlib.Path:
  """Streams the download response body to a temporary file.

  If any exception occurs during the download or file writing, the temporary
  file is guaranteed to be cleaned up.

  Args:
    response: The HTTPResponse object to read the body from.
    download_dir: The directory where the temporary file should be created.
    length: The expected length of the download in bytes, if known.
    format_progress: A callable returning the formatted progress string.

  Returns:
    The path to the temporary file where the response body was written.

  Raises:
    urllib.error.URLError: If `length` is known and the response body ends
      before `length` bytes.
  """
  download_dir.mkdir(parents=True, exist_ok=True)
  tmp_file = tempfile.NamedTemporaryFile(dir=download_dir, delete=False)
  tmp_file_path = pathlib.Path(tmp_file.name)
  try:
    with tmp_file:
      # click needs an iterable when the length is unknown. Typed as Any so
      # that the bar's items, the progress strings, are not checked as bytes.
      chunks: collections.abc.Iterator[Any] = iter(
          lambda: response.read(_DOWNLOAD_CHUNK_SIZE), b""
      )
      with click.progressbar(
          chunks,
          length=length,
          show_pos=False,
          show_percent=False,
          show_eta=False,
          item_show_func=lambda item: item,
          bar_template="[%(bar)s]  %(info)s",
          width=20,
      ) as bar:
        current_pos = 0
        for chunk in chunks:
          tmp_file.write(chunk)
          current_pos += len(chunk)
          bar.update(len(chunk), current_item=format_progress(current_pos))
    # http.client's read(amt) returns b"" instead of raising IncompleteRead
    # when the connection closes before the whole body has arrived.
    if length is not None and current_pos < length:
      raise urllib.error.URLError(
          f"retrieval incomplete: got only {current_pos} out of {length} bytes"
      )
  except Exception:
    try:
      tmp_file_path.unlink(missing_ok=True)
    except OSError:
      pass
    raise
  else:
    return tmp_file_path


def parse_total_size(content_length: str | None) -> int | None:
  """Parses the Content-Length header value into an integer."""
  if content_length is None:
    return None
  try:
    return int(content_length)
  except ValueError:
    return None


def download_size_suffix(total_size: int | None) -> str:
  """Generates a formatted size suffix string for download logs."""
  return (
      f" ({_size_string_from_bytes(total_size)})"
      if total_size is not None
      else ""
  )


def format_download_progress(
    current_pos_bytes: int, total_size: int | None
) -> str:
  """Formats the download progress into a human-readable string."""
  if total_size is not None and total_size > 0:
    pct = int((current_pos_bytes / total_size) * 100)
    return f"{pct}%"
  if current_pos_bytes > 1_048_576:
    return f"{current_pos_bytes / 1_048_576:.1f} MiB"
  return f"{current_pos_bytes / 1024:.1f} KiB"


_DEFAULT_PORTS = {"http": 80, "https": 443}
_CREDENTIAL_HEADERS = frozenset({
    "authorization",
    "cookie",
    "proxy-authorization",
})


def _origin(url: str) -> tuple[str, str | None, int | None]:
  """Returns the scheme, host and port that a request to `url` goes to."""
  parts = urllib.parse.urlsplit(url)
  scheme = parts.scheme.lower()
  port = _DEFAULT_PORTS.get(scheme) if parts.port is None else parts.port
  return scheme, parts.hostname, port


class _RedirectHandler(urllib.request.HTTPRedirectHandler):
  """Follows HTTP(S) redirects, but sends credentials to one server only."""

  def redirect_request(
      self,
      req: urllib.request.Request,
      fp: Any,
      code: int,
      msg: str,
      headers: Any,
      newurl: str,
  ) -> urllib.request.Request | None:
    try:
      target_origin = _origin(newurl)
    except ValueError:
      target_origin = None
    if target_origin is None or target_origin[0] not in _DEFAULT_PORTS:
      raise urllib.error.HTTPError(
          newurl,
          code,
          f"{msg} - Redirection to url {newurl!r} is not allowed",
          headers,
          fp,
      )
    new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
    if new_req is not None and target_origin != _origin(req.full_url):
      for name, _ in new_req.header_items():
        if name.lower() in _CREDENTIAL_HEADERS:
          new_req.remove_header(name)
    return new_req


def open_url(req: urllib.request.Request) -> http.client.HTTPResponse:
  """Opens `req` like `urllib.request.urlopen`, keeping tokens on one server."""
  return urllib.request.build_opener(_RedirectHandler).open(req)
