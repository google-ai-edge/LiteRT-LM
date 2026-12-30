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

"""Interfaces, backends, and typed output models for LiteRT-Omni."""

from __future__ import annotations

import abc
import array
import collections.abc
import dataclasses
import enum
from typing import TypeAlias


class GpuPrecision(enum.IntEnum):
  """Explicit GPU calculation precision override for a LiteRT-Omni engine.

  Integer values match `litert.lm.proto.OmniEngineSettings.GpuPrecision`.
  """

  UNSPECIFIED = 0
  FP16 = 1
  FP16_WITH_FP32_ACCUM = 2
  FP32 = 3


class Backend(abc.ABC):
  """Hardware backends for LiteRT-Omni.

  Use the concrete subclasses (`Backend.CPU`, `Backend.GPU`, `Backend.NPU`) to
  select an execution backend and optional backend-specific overrides. Fields
  left as `None` keep the C++ runtime defaults.
  """

  # pylint: disable=invalid-name
  CPU: type[CPU]
  GPU: type[GPU]
  NPU: type[NPU]
  # pylint: enable=invalid-name

  def get_name(self) -> str:
    """Returns the lowercase backend identifier ('cpu', 'gpu', or 'npu')."""
    return type(self).__name__.lower()


@dataclasses.dataclass(frozen=True, kw_only=True)
class CPU(Backend):
  """CPU execution backend for LiteRT-Omni.

  Attributes:
    thread_count: Positive number of CPU execution threads, or `None` to keep
      the C++ runtime default.
  """

  thread_count: int | None = None

  def __post_init__(self) -> None:
    if self.thread_count is not None:
      if isinstance(self.thread_count, bool) or not isinstance(
          self.thread_count, int
      ):
        raise TypeError(
            "thread_count must be an int or None, got"
            f" {type(self.thread_count).__name__}."
        )
      if self.thread_count <= 0:
        raise ValueError(
            f"thread_count must be > 0, got {self.thread_count}."
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class GPU(Backend):
  """GPU execution backend for LiteRT-Omni.

  Attributes:
    precision: Explicit GPU calculation precision override, or `None` to keep
      the model's runtime default.
  """

  precision: GpuPrecision | None = None

  def __post_init__(self) -> None:
    if self.precision is not None and not isinstance(
        self.precision, GpuPrecision
    ):
      raise TypeError(
          "precision must be a GpuPrecision or None, got"
          f" {type(self.precision).__name__}."
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class NPU(Backend):
  """NPU execution backend for LiteRT-Omni.

  Attributes:
    litert_dispatch_lib_dir: Directory containing LiteRT NPU dispatch and
      compiler plugin libraries, or `None` to keep the C++ runtime default.
    allow_cpu_fallback: Whether CPU fallback is permitted for unsupported
      subgraphs on NPU, or `None` to keep the C++ runtime default.
  """

  litert_dispatch_lib_dir: str | None = None
  allow_cpu_fallback: bool | None = None

  def __post_init__(self) -> None:
    if self.litert_dispatch_lib_dir is not None and not isinstance(
        self.litert_dispatch_lib_dir, str
    ):
      raise TypeError(
          "litert_dispatch_lib_dir must be a str or None, got"
          f" {type(self.litert_dispatch_lib_dir).__name__}."
      )
    if self.allow_cpu_fallback is not None and not isinstance(
        self.allow_cpu_fallback, bool
    ):
      raise TypeError(
          "allow_cpu_fallback must be a bool or None, got"
          f" {type(self.allow_cpu_fallback).__name__}."
      )


Backend.CPU = CPU
Backend.GPU = GPU
Backend.NPU = NPU


@dataclasses.dataclass(frozen=True)
class TextOutput:
  """Confirmed and unconfirmed UTF-8 text emitted by an Omni session.

  Attributes:
    confirmed_text: Finalized UTF-8 text segment.
    unconfirmed_text: Optional tentative hypothesis UTF-8 text segment.
  """

  confirmed_text: str
  unconfirmed_text: str = ""


@dataclasses.dataclass(frozen=True)
class AudioOutput:
  """Mono float32 PCM audio emitted by an Omni session.

  Attributes:
    pcm_samples: Mono float32 PCM samples (`array.array('f')`) copied out of
      the native buffer.
    sample_rate_hz: Audio sample rate in Hz (for example, 24000).
  """

  # Bare `array.array` keeps `typing.get_type_hints()` working on Python 3.11+.
  pcm_samples: array.array  # pylint: disable=g-bare-generic
  sample_rate_hz: int


@dataclasses.dataclass(frozen=True)
class ImageOutput:
  """Row-major interleaved RGB image emitted by an Omni session.

  Attributes:
    rgb_data: Raw pixel bytes (`height * width * channels`) copied out of the
      native buffer.
    width: Image width in pixels.
    height: Image height in pixels.
    channels: Number of channels per pixel (typically 3 for RGB888).
  """

  rgb_data: bytes
  width: int
  height: int
  channels: int = 3


@dataclasses.dataclass(frozen=True)
class EndOfOutputTurn:
  """Sentinel marking the end of one conversational output turn."""


@dataclasses.dataclass(frozen=True)
class EndOfOutput:
  """Sentinel marking the end of a session's output stream."""


Output: TypeAlias = (
    TextOutput | AudioOutput | ImageOutput | EndOfOutputTurn | EndOfOutput
)


class AbstractInputSource(abc.ABC):
  """Abstract base class for push-based LiteRT-Omni input sources."""

  def __enter__(self) -> AbstractInputSource:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the input source when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  @abc.abstractmethod
  def push_text(self, text: str) -> None:
    """Pushes a UTF-8 text payload into the input source."""

  @abc.abstractmethod
  def push_audio_metadata(
      self,
      *,
      sample_rate_hz: int | None = None,
      num_channels: int | None = None,
  ) -> None:
    """Pushes audio metadata applied to subsequent audio chunks."""

  # Bare `array.array` / `memoryview` keep `typing.get_type_hints()` working at
  # runtime on Python 3.11-3.13+.
  @abc.abstractmethod
  def push_audio(
      self,
      pcm_samples: (
          array.array | memoryview | collections.abc.Sequence[float]  # pylint: disable=g-bare-generic
      ),
  ) -> None:
    """Pushes float32 PCM audio samples into the input source."""

  @abc.abstractmethod
  def push_image(
      self,
      image_bytes: bytes | bytearray | memoryview,  # pylint: disable=g-bare-generic
      *,
      width: int | None = None,
      height: int | None = None,
      channels: int | None = None,
  ) -> None:
    """Pushes encoded image bytes or raw interleaved pixel bytes."""

  @abc.abstractmethod
  def push_image_gen_metadata(
      self,
      *,
      width: int | None = None,
      height: int | None = None,
      num_inference_steps: int | None = None,
      seed: int | None = None,
  ) -> None:
    """Pushes image generation metadata applied to subsequent text prompts."""

  @abc.abstractmethod
  def push_end_of_input_turn(self) -> None:
    """Pushes an end-of-turn sentinel for multi-turn sessions."""

  @abc.abstractmethod
  def push_end_of_input(self) -> None:
    """Signals end of input for the current stream."""

  @abc.abstractmethod
  def reset(self) -> None:
    """Clears queued inputs on this input source."""

  @abc.abstractmethod
  def close(self) -> None:
    """Releases the native input source handle. Safe to call multiple times."""


class AbstractSession(abc.ABC):
  """Abstract base class for LiteRT-Omni inference sessions."""

  def __enter__(self) -> AbstractSession:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the session when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  @property
  @abc.abstractmethod
  def input_source(self) -> AbstractInputSource:
    """The input source bound to this session."""

  @abc.abstractmethod
  def process_next(self) -> Output | None:
    """Synchronously advances the pipeline and returns one output or `None`."""

  @abc.abstractmethod
  def process_async(self) -> collections.abc.Generator[Output, None, None]:
    """Asynchronously streams outputs until completion or error."""

  @abc.abstractmethod
  def flush(self) -> Output:
    """Flushes remaining buffered output without resetting session state."""

  @abc.abstractmethod
  def reset(self) -> None:
    """Stops active async processing and resets session and input state."""

  @abc.abstractmethod
  def close(self) -> None:
    """Releases the native session handle. Safe to call multiple times."""


class AbstractEngine(abc.ABC):
  """Abstract base class for LiteRT-Omni engines."""

  def __enter__(self) -> AbstractEngine:
    """Enters the context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the engine when leaving the context manager."""
    del exc_type, exc_val, exc_tb
    self.close()

  @property
  @abc.abstractmethod
  def model_name(self) -> str:
    """The resolved model name for this engine."""

  @abc.abstractmethod
  def create_session(
      self, input_source: AbstractInputSource | None = None
  ) -> AbstractSession:
    """Creates a new session bound to `input_source` (or a new source)."""

  @abc.abstractmethod
  def close(self) -> None:
    """Releases the native engine handle. Safe to call multiple times."""
