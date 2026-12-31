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

"""Interfaces for LiteRT LM engines and conversations."""

from __future__ import annotations

import abc
import collections.abc
import ctypes
import dataclasses
import json
import logging
import pathlib
from typing import Any
import warnings

from . import _npu
from ._ffi import ActivationDataType
from ._ffi import create_optional_checked
from ._ffi import get_checked
from ._ffi import KvCacheType
from ._ffi import LiteRtLmConstraintProviderType
from ._ffi import SpeculativeDecodingMode
from ._messages import Contents
from ._messages import Message


class Backend(abc.ABC):
  """Hardware backends for LiteRT-LM.

  This is the abstract base class for all hardware backends used by LiteRT-LM.
  Use the subclasses (CPU, GPU, NPU) to specify the backend and its options.
  """

  # pylint: disable=invalid-name
  # These sub-classes are added here to improve the type checking (pyrefly).
  # The names are chosen before adding the attributes and also consistent with
  # other langugage bindings.
  CPU: type[CPU]
  GPU: type[GPU]
  NPU: type[NPU]
  CUSTOM: type[Custom]
  # pylint: enable=invalid-name

  def get_name(self) -> str:
    """Returns the string representation of the backend (e.g., 'cpu', 'gpu', 'npu')."""
    return type(self).__name__.lower()

  def __eq__(self, other: Any) -> bool:
    if type(self) is not type(other):
      return NotImplemented
    return True


@dataclasses.dataclass(frozen=True, kw_only=True)
class CPU(Backend):
  """CPU hardware backend for LiteRT-LM.

  Attributes:
    thread_count: The number of threads to use for CPU backend.
  """

  thread_count: int | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class GPU(Backend):
  """GPU hardware backend for LiteRT-LM.

  Attributes:
    gpu_decode_steps_per_sync: The number of decode steps per sync for GPU
      backend.
  """

  gpu_decode_steps_per_sync: int | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class NPU(Backend):
  """NPU hardware backend for LiteRT-LM.

  The model runs through a LiteRT dispatch library. When
  `litert_dispatch_lib_dir` is None, the library is Apple CoreAI's on macOS
  (from the ai-edge-litert-sdk-apple-coreai package or Bazel runfiles),
  NVIDIA TensorRT-RTX's if the ai-edge-litert-sdk-nvidia package is installed
  and the NVIDIA driver is present, and otherwise the dispatch library bundled
  in the Windows wheels (Intel OpenVINO on x64 or Qualcomm on ARM64).

  NVIDIA's library needs the CUDA runtime and TensorRT-RTX. They are loaded from
  NVIDIA's PyPI packages (nvidia-cuda-runtime-cu12 and tensorrt-rtx-cu12-libs,
  or their CUDA 13 counterparts) when those are installed.

  Attributes:
    litert_dispatch_lib_dir: The directory containing LiteRT dispatch libs. If
      None, Apple CoreAI is used on macOS. Elsewhere NVIDIA TensorRT-RTX is
      tried first, followed by the dispatch library bundled in the Windows
      wheels: Intel OpenVINO on x64 (requires the 'openvino' package) and
      Qualcomm on ARM64 (requires the Qualcomm AI Runtime libraries, e.g. from
      the 'ai-edge-litert-sdk-qualcomm' package).
  """

  litert_dispatch_lib_dir: str | None = None

  def __post_init__(self):
    """Initializes the NPU backend.

    Raises:
      RuntimeError: If no dispatch library can be used: NVIDIA's dispatch
        library or driver is not found and the platform is not Windows, the
        'openvino' package fails to import or detects no NPU device (Windows
        x64), or the Qualcomm dispatch or QNN runtime libraries are not found
        (Windows ARM64).
    """
    if self.litert_dispatch_lib_dir == "":  # pylint: disable=g-explicit-bool-comparison
      logging.warning(
          "NPU backend is initialized with an empty litert_dispatch_lib_dir."
          " This means the model will be simulated on the CPU, where the model"
          " is expected to NOT be AOT compiled."
      )
      object.__setattr__(self, "litert_dispatch_lib_dir", "")
      return
    elif self.litert_dispatch_lib_dir is None:
      object.__setattr__(
          self, "litert_dispatch_lib_dir", _npu.resolve_dispatch_lib_dir()
      )
      return
    elif _npu.has_nvidia_dispatch_lib(self.litert_dispatch_lib_dir):
      _npu.load_nvidia_runtime_libs()

    if not self.litert_dispatch_lib_dir:
      raise RuntimeError(
          "NPU backend could not be initialized because an invalid or"
          f" empty litert_dispatch_lib_dir ({self.litert_dispatch_lib_dir!r})"
          " was provided."
      )

  def __eq__(self, other: Any) -> bool:
    if type(self) is not type(other):
      return NotImplemented
    return self.litert_dispatch_lib_dir == other.litert_dispatch_lib_dir


@dataclasses.dataclass(frozen=True)
class Custom(Backend):
  """Dynamically registered custom backend looked up by name in the registry.

  Attributes:
    name: Registered backend name (case-insensitive, e.g., 'tensor_api_cpu').
  """

  name: str

  def __post_init__(self):
    normalized = self.name.strip().lower()
    if not normalized:
      raise ValueError("Custom backend name must be non-empty.")
    object.__setattr__(self, "name", normalized)

  def get_name(self) -> str:
    return self.name


Backend.CPU = CPU
Backend.GPU = GPU
Backend.NPU = NPU
Backend.CUSTOM = Custom


class ToolEventHandler(abc.ABC):
  """Handler for tool call and tool response events."""

  @abc.abstractmethod
  def approve_tool_call(self, tool_call: dict[str, Any]) -> bool:
    """Handles a tool call.

    Args:
        tool_call: The tool call JSON, including the tool name and args.

    Returns:
        True to allow the tool call, False to disallow.
    """

  @abc.abstractmethod
  def process_tool_response(
      self, tool_response: dict[str, Any]
  ) -> dict[str, Any]:
    """Handles a tool response.

    This allows the user to clean up or modify the response before it is sent
    to the model (e.g., stripping away sensitive content).

    Args:
        tool_response: The tool response.

    Returns:
        The tool response that will be sent to the model.
    """


class Tool(abc.ABC):
  """A tool that can be executed.

  Note:
      Experimental: All tool-calling APIs in LiteRT-LM (including `Tool`,
      `ToolEventHandler`, `ToolCall`, `tool_from_function`, and the `tools` /
      `automatic_tool_calling` arguments to `Engine.create_conversation`) are
      experimental and provided for convenience. They may change in the future.
      Advanced users may disable this feature (for example, by setting
      `automatic_tool_calling=False`, omitting `tools`, or using `Session`
      directly) and handle tool calling in application code.
  """

  @abc.abstractmethod
  def get_tool_description(self) -> dict[str, Any]:
    """Returns a JSON representing the tool in OpenAPI schema."""

  @abc.abstractmethod
  def execute(self, param: collections.abc.Mapping[str, Any]) -> Any:
    """Executes the underlying function and returns the result.

    Args:
        param: A dictionary containing the parameters for the tool.

    Returns:
        The result of the tool execution.
    """


@dataclasses.dataclass
class ThinkingConfig:
  """Configuration for thinking/reasoning generation.

  Attributes:
      enable_thinking: Whether thinking is enabled.
      thinking_token_budget: Budget for token-by-token reasoning generation.
        Defaults to -1 (infinite budget).
  """

  enable_thinking: bool = True
  thinking_token_budget: int = -1


@dataclasses.dataclass
class SamplerConfig:
  """Configuration for the sampling process.

  Each field left as None keeps the model's default sampler value (from the
  model metadata); each field that is set overrides only that value. For
  example, `SamplerConfig(temperature=0.8)` samples like the model's default
  sampler with temperature 0.8, and `SamplerConfig()` keeps the model's default
  sampler.

  Attributes:
      top_k: The number of top logits used during sampling, or None for the
        model's default.
      top_p: The cumulative probability threshold for nucleus sampling, or None
        for the model's default.
      temperature: The temperature to use for sampling, or None for the model's
        default.
      seed: The seed to use for randomization, or None for the model's default.
  """

  top_k: int | None = None
  top_p: float | None = None
  temperature: float | None = None
  seed: int | None = None

  def __post_init__(self):
    if self.top_k is not None and self.top_k <= 0:
      raise ValueError(f"top_k should be positive, but got {self.top_k}.")
    if self.top_p is not None and not (0 <= self.top_p <= 1):
      raise ValueError(
          f"top_p should between 0 and 1 inclusively, but got {self.top_p}."
      )
    if self.temperature is not None and self.temperature < 0:
      raise ValueError(
          f"temperature should be non-negative, but got {self.temperature}."
      )


@dataclasses.dataclass
class RepetitionPenaltyConfig:
  """Configuration for penalizing repetitive tokens during generation.

  Attributes:
      repetition_penalty: A multiplicative penalty for any token already
        generated (e.g., 1.0 = no penalty, 1.2 = moderate penalty). Positive
        logits are divided by this penalty, and negative logits are multiplied.
      presence_penalty: A scalar subtracted from a logit if a token has appeared
        at least once.
      frequency_penalty: A scalar subtracted from a logit, scaled linearly by
        the number of times that token has previously appeared.
      window_size: The maximum number of recent tokens to consider. A value of 0
        means track all infinite history.
  """

  repetition_penalty: float | None = None
  presence_penalty: float | None = None
  frequency_penalty: float | None = None
  window_size: int | None = None

  def __post_init__(self):
    if self.repetition_penalty is not None and self.repetition_penalty < 1.0:
      raise ValueError(
          "repetition_penalty should be >= 1.0, but got"
          f" {self.repetition_penalty}."
      )
    if self.window_size is not None and self.window_size < 0:
      raise ValueError(
          f"window_size should be >= 0, but got {self.window_size}."
      )


@dataclasses.dataclass
class NoRepeatNgramConfig:
  """Configuration for banning repetitive ngrams during generation.

  Attributes:
      no_repeat_ngram_size: The size of ngrams to ban. If set to an integer
        greater than 0, all ngrams of that size can only occur once.
      window_size: The maximum number of recent tokens to consider for banning.
        A value of 0 means track all infinite history.
  """

  no_repeat_ngram_size: int | None = None
  window_size: int | None = None

  def __post_init__(self):
    if self.no_repeat_ngram_size is not None and self.no_repeat_ngram_size < 0:
      raise ValueError(
          "no_repeat_ngram_size should be >= 0, but got"
          f" {self.no_repeat_ngram_size}."
      )
    if self.window_size is not None and self.window_size < 0:
      raise ValueError(
          f"window_size should be >= 0, but got {self.window_size}."
      )


@dataclasses.dataclass
class SuppressTokensConfig:
  """Configuration for suppressing specific tokens during generation.

  Attributes:
      suppress_tokens: A collection of token IDs to suppress during generation.
  """

  suppress_tokens: collections.abc.Collection[int] | None = None

  def __post_init__(self):
    if self.suppress_tokens is not None:
      for token_id in self.suppress_tokens:
        if token_id < 0:
          raise ValueError(
              f"Token ID in suppress_tokens should be >= 0, but got {token_id}."
          )


@dataclasses.dataclass
class LoraRankConfig:
  """Configuration for LoRA ranks.

  Attributes:
      lora_rank: The rank of the text LoRA weights. If 0 or None, LoRA is
        disabled.
      audio_lora_rank: The rank of the audio LoRA weights. If 0 or None, audio
        LoRA is disabled.
  """

  lora_rank: int | None = None
  audio_lora_rank: int | None = None


@dataclasses.dataclass
class LoraConfig:
  """Configuration for LoRA weights.

  Attributes:
      lora_path: Path to the text LoRA weights file.
      audio_lora_path: Path to the audio LoRA weights file.
  """

  lora_path: str | None = None
  audio_lora_path: str | None = None


@dataclasses.dataclass
class ConstrainedDecodingConfig:
  """Configuration for constrained decoding.

  Attributes:
      enable: Whether constraint decoding is enabled.
      provider: The constraint provider type.
  """

  enable: bool = True
  provider: LiteRtLmConstraintProviderType | None = None


@dataclasses.dataclass(frozen=True)
class SpeculativeDecodingConfig:
  """Speculative decoding (e.g. MTP) configuration.

  Set on the engine (`speculative_decoding_config`) as the default of its
  conversations and sessions, and on `create_conversation` / `create_session`
  as an override. Fields left None inherit the engine's values (on the engine:
  the runtime defaults).

  Attributes:
      mode: How speculative decoding is used. The runtime default is
        `SpeculativeDecodingMode.OFF`.
      lenience: The lenience factor c in [0, 1] of the speculative decoding
        acceptance test. WARNING: any c > 0 gives up the quality guarantee of
        speculative decoding. With c = 0 (the runtime default), speculative
        decoding is lossless: emitted tokens follow the sampling distribution p,
        the same as without speculative decoding. With c > 0, a drafted token
        that differs from the verifier's sample is still accepted with
        probability c, so emitted tokens follow (1 - c) * p + c * delta(draft)
        and can differ from what the model itself would produce. Only set c > 0
        if lower output quality is an acceptable price for speed; c = 1 accepts
        every drafted token. The NPU backend does not support lenience and stays
        exact.
  """

  mode: SpeculativeDecodingMode | None = None
  lenience: float | None = None

  def __post_init__(self):
    if self.mode is not None and not isinstance(
        self.mode, SpeculativeDecodingMode
    ):
      raise ValueError(
          f"mode must be a SpeculativeDecodingMode or None, got {self.mode!r}"
      )
    if self.lenience is not None and not 0.0 <= self.lenience <= 1.0:
      raise ValueError(
          f"lenience must be in [0, 1] or None, got {self.lenience!r}"
      )


@dataclasses.dataclass(kw_only=True)
class AbstractEngine(abc.ABC):
  """Abstract base class for LiteRT-LM engines.

  Attributes:
      model_path: Path to the model file.
      backend: The hardware backend used for inference. If None (the default),
        the engine chooses: CPU on desktop. See
        `ModelInfo.supported_backends_for_modality` for the backends a model
        supports.
      max_num_tokens: Maximum number of tokens for the KV cache. If None, use
        the engine/model's default.
      max_num_images: Maximum number of images that can be processed in a single
        inference call.
      cache_dir: Directory for caching compiled model artifacts. If None, use
        the engine's default.
      vision_backend: The hardware backend used for vision encoding.
      audio_backend: The hardware backend used for audio encoding.
      enable_speculative_decoding: Deprecated; use `speculative_decoding_config`
        instead. Passing a value other than None emits a `DeprecationWarning`.
        Read only when `speculative_decoding_config` sets no mode: True is mode
        `SpeculativeDecodingMode.ON` and False is `SpeculativeDecodingMode.OFF`.
      speculative_decoding_config: The default speculative decoding
        configuration of the engine's conversations and sessions; each of them
        can override any field. Fields left None use the runtime defaults (mode
        `SpeculativeDecodingMode.OFF`). Modes ON and ADAPTIVE load the drafter
        when the engine is created.
      lora_rank_config: Configuration for LoRA ranks.
      bos_token_id: The BOS token id for the model if one is configured.
      eos_token_ids: Stop token sequences configured for the model.
      activation_data_type: The activation data type used for model execution.
      use_ringbuffers_local_attention: Whether to use ringbuffers for local
        attention KV cache on supported models to minimize memory usage. When
        disabled, memory is allocated for the full context length, enabling
        instant rewinding at higher memory cost.
      head_chunked_attention_mib: Experimental. Target size in MiB for splitting
        multi-token GQA prefill attention scores across query-head chunks on
        supported GPU models. Negative values disable chunking, 0 (default)
        autosizes up to 768 MiB based on available GPU memory (using 768 MiB
        when GPU memory is unknown), and positive values set the target size in
        MiB. If None, use the native engine's default.
      kv_cache_type: Experimental. KV cache quantization type
        (`KvCacheType.DEFAULT` or `KvCacheType.INT8`) on global attention layers
        for supported Artisan GPU models when static range quantization is not
        used. If `KvCacheType.INT8` is chosen for a non-Artisan-GPU model, a
        warning is logged and execution continues with the default KV cache. If
        None, use the native engine's default.
      enable_ynnpack: Whether YNNPACK should delegate supported operations
        before XNNPACK. If None, use the native engine's default.
      max_vision_tokens_per_image: Maximum number of vision tokens per image.
        When set, the engine only loads the vision encoder/adapter signatures
        that fit this limit. This does not downscale input images: pass a
        `visual_token_budget` no larger than this limit to
        `create_conversation`, otherwise images are processed with the model's
        default token limit, which may require a signature that was not loaded.
        Image downscaling is currently only supported by Gemma4 models, whose
        budget options are 70, 140, 280, 560, or 1120. If None, use the model's
        default.
      selected_signatures: Model signatures the main executor compiles and runs,
        for example ["prefill_1024", "decode"]. To run complete token
        generation, keep at least one prefill signature and "decode". When MTP
        is enabled, make sure "verify" is also included. If None, every
        signature of the model is used, except that NVIDIA's TensorRT-RTX
        backend leaves out every prefill signature but the largest. To use a
        smaller one there, select it.
  """

  model_path: str
  backend: Backend | None = None
  max_num_tokens: int | None = None
  max_num_images: int | None = None
  cache_dir: str | None = None
  vision_backend: Backend | None = None
  audio_backend: Backend | None = None
  enable_speculative_decoding: bool | None = None
  speculative_decoding_config: SpeculativeDecodingConfig | None = None
  lora_rank_config: LoraRankConfig | None = None
  activation_data_type: ActivationDataType | None = None
  use_ringbuffers_local_attention: bool | None = None
  head_chunked_attention_mib: int | None = None
  kv_cache_type: KvCacheType | None = None
  enable_ynnpack: bool | None = None
  max_vision_tokens_per_image: int | None = None
  selected_signatures: collections.abc.Sequence[str] | None = None
  _enable_debugger: bool | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )
  _gpu_enable_metal_residency_set: bool | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )

  def __enter__(self) -> AbstractEngine:
    """Initializes the engine resources."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Releases the engine resources."""
    del exc_type, exc_val, exc_tb

  @abc.abstractmethod
  def create_conversation(
      self,
      *,
      messages: (
          collections.abc.Sequence[collections.abc.Mapping[str, Any] | Message]
          | None
      ) = None,
      tools: (
          collections.abc.Sequence[collections.abc.Callable[..., Any] | Tool]
          | None
      ) = None,
      tool_event_handler: ToolEventHandler | None = None,
      automatic_tool_calling: bool = True,
      extra_context: collections.abc.Mapping[str, Any] | None = None,
      filter_channel_content_from_kv_cache: bool | None = None,
      thinking_config: ThinkingConfig | None = None,
      sampler_config: SamplerConfig | None = None,
      constrained_decoding_config: ConstrainedDecodingConfig | None = None,
      lora_config: LoraConfig | None = None,
      max_output_tokens: int | None = None,
      chat_template: str | None = None,
      enable_speculative_decoding: bool | None = None,
      speculative_decoding_config: SpeculativeDecodingConfig | None = None,
      allow_file_paths: bool | None = None,
  ) -> AbstractConversation:
    """Creates a new conversation for this engine.

    Args:
        messages: A sequence of messages for the conversation preface. Each
          message is a mapping that should contain 'role' and 'content' keys.
        tools: A list of Python functions or Tool instances to be used as tools.
        tool_event_handler: A handler for tool call and tool response events.
        automatic_tool_calling: Whether to automatically call tools. If False,
          tool calls will be returned to the user to execute.
        extra_context: Extra context for the conversation.
        filter_channel_content_from_kv_cache: Whether to filter channel content
          from the KV cache. This is useful when the model responds with
          "channel" content, e.g. thinking/reasoning tokens, that should not be
          persisted in the KV cache.
        thinking_config: Configuration for thinking/reasoning generation.
        sampler_config: Configuration for the sampling process. If None, then
          uses the engine's default values.
        constrained_decoding_config: Configuration for constrained decoding.
        lora_config: Configuration for LoRA adapters.
        max_output_tokens: The maximum number of tokens to generate per
          response. For thinking models, both thinking (reasoning) tokens and
          the final response tokens count towards this limit.
        chat_template: The Jinja chat template content to use for formatting. If
          not set, use the default provided by the model or the engine.
        enable_speculative_decoding: Deprecated; use
          `speculative_decoding_config` instead (True is mode
          `SpeculativeDecodingMode.ON`; False is `SpeculativeDecodingMode.OFF`).
          Passing a value other than None emits a `DeprecationWarning`. Ignored
          if `speculative_decoding_config` sets a mode.
        speculative_decoding_config: The speculative decoding configuration for
          this conversation, which overrides the engine's. Fields left None (or
          a None config, the default) inherit the engine's configuration.
        allow_file_paths: Whether loading media from filesystem paths ("path")
          in messages is allowed. If None, uses the underlying C++ conversation
          default (True). Set to False when processing untrusted messages.
    """

  @abc.abstractmethod
  def create_session(
      self,
      *,
      apply_prompt_template: bool = True,
      sampler_config: SamplerConfig | None = None,
      lora_config: LoraConfig | None = None,
      enable_speculative_decoding: bool | None = None,
      speculative_decoding_config: SpeculativeDecodingConfig | None = None,
  ) -> AbstractSession:
    """Creates a new session for this engine.

    Args:
        apply_prompt_template: Whether to apply the basic prompt templates in
          the session.
        sampler_config: Configuration for the sampling process. If None, then
          uses the engine's default values.
        lora_config: Configuration for LoRA adapters.
        enable_speculative_decoding: Deprecated; use
          `speculative_decoding_config` instead (True is mode
          `SpeculativeDecodingMode.ON`; False is `SpeculativeDecodingMode.OFF`).
          Passing a value other than None emits a `DeprecationWarning`. Ignored
          if `speculative_decoding_config` sets a mode.
        speculative_decoding_config: The speculative decoding configuration for
          this session, which overrides the engine's. Fields left None (or a
          None config, the default) inherit the engine's configuration.

    Returns:
        A new session instance for low-level interaction with the model.
    """

  @property
  @abc.abstractmethod
  def bos_token_id(self) -> int | None:
    """Returns the configured BOS token id for the model, if any."""

  @property
  @abc.abstractmethod
  def eos_token_ids(self) -> list[list[int]]:
    """Returns the configured EOS/stop token sequences for the model."""

  @abc.abstractmethod
  def tokenize(self, text: str) -> list[int]:
    """Tokenizes text using the engine's tokenizer."""

  @abc.abstractmethod
  def detokenize(self, token_ids: list[int]) -> str:
    """Decodes token ids using the engine's tokenizer."""


@dataclasses.dataclass
class ResponseFormat:
  """Response format for constrained decoding.

  Currently supports JSON Schema and Regex. Create one with `json()` or
  `regex()`.

  Attributes:
    type: The kind of constraint, a `ResponseFormat.Type` value.
    schema_or_pattern: The JSON schema string if `type` is
      `ResponseFormat.Type.JSON_SCHEMA`, or the regex pattern if `type` is
      `ResponseFormat.Type.REGEX`.
  """

  class Type:
    """The kinds of response format constraints.

    `JSON_OBJECT` is a deprecated alias of `JSON_SCHEMA`, with the same value.
    """

    NONE = 0
    REGEX = 1
    JSON_SCHEMA = 2
    # Deprecated: use JSON_SCHEMA.
    JSON_OBJECT = JSON_SCHEMA

  type: int
  schema_or_pattern: str

  @classmethod
  def json(cls, schema: dict[str, Any] | str) -> ResponseFormat:
    """Creates a JSON Schema response format.

    Args:
      schema: The JSON schema as a dictionary or a JSON string.
    """
    if isinstance(schema, dict):
      schema = json.dumps(schema)
    elif isinstance(schema, str):
      try:
        json.loads(schema)
      except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON schema string: {e}") from e
    return cls(type=cls.Type.JSON_SCHEMA, schema_or_pattern=schema)

  @classmethod
  def regex(cls, pattern: str) -> ResponseFormat:
    """Creates a Regex response format.

    Args:
      pattern: The regex pattern string.
    """
    return cls(type=cls.Type.REGEX, schema_or_pattern=pattern)


class AbstractConversation(abc.ABC):
  """Abstract base class for managing LiteRT-LM conversations.

  Attributes:
      messages: A sequence of messages for the conversation preface.
      tools: A list of Python functions or Tool instances to be used as tools.
      tool_event_handler: A handler for tool call and tool response events.
      automatic_tool_calling: Whether to automatically call tools.
      extra_context: Extra context for the chat template.
      thinking_config: Configuration for thinking/reasoning generation.
      sampler_config: Configuration for the sampling process.
      lora_config: Configuration for LoRA adapters.
      max_output_tokens: The maximum number of tokens to generate per response.
        For thinking models, both thinking (reasoning) tokens and the final
        response tokens count towards this limit.
      chat_template: The Jinja chat template content to use for formatting. If
        not set, use the default provided by the model or the engine.
  """

  def __init__(
      self,
      *,
      messages: (
          collections.abc.Sequence[collections.abc.Mapping[str, Any] | Message]
          | None
      ) = None,
      tools: (
          collections.abc.Sequence[collections.abc.Callable[..., Any] | Tool]
          | None
      ) = None,
      tool_event_handler: ToolEventHandler | None = None,
      automatic_tool_calling: bool = True,
      extra_context: collections.abc.Mapping[str, Any] | None = None,
      thinking_config: ThinkingConfig | None = None,
      sampler_config: SamplerConfig | None = None,
      lora_config: LoraConfig | None = None,
      max_output_tokens: int | None = None,
      chat_template: str | None = None,
  ):
    """Initializes the instance.

    Args:
        messages: A sequence of messages for the conversation preface. Each
          message is a mapping that should contain 'role' and 'content' keys.
        tools: A list of Python functions or Tool instances to be used as tools.
        tool_event_handler: A handler for tool call and tool response events.
        automatic_tool_calling: Whether to automatically call tools. If False,
          tool calls will be returned to the user to execute.
        extra_context: Extra context for the chat template.
        thinking_config: Configuration for thinking/reasoning generation.
        sampler_config: Configuration for the sampling process. If None, then
          uses the engine's default values.
        lora_config: Configuration for LoRA adapters.
        max_output_tokens: The maximum number of tokens to generate per
          response. For thinking models, both thinking (reasoning) tokens and
          the final response tokens count towards this limit.
        chat_template: The Jinja chat template content to use for formatting. If
          not set, use the default provided by the model or the engine.
    """
    self.messages = messages or []
    self.tools = tools or []
    self.tool_event_handler = tool_event_handler
    self.automatic_tool_calling = automatic_tool_calling
    self.extra_context = extra_context or {}
    self.thinking_config = thinking_config
    self.sampler_config = sampler_config
    self.chat_template = chat_template
    self.lora_config = lora_config
    self.max_output_tokens = max_output_tokens

  def __enter__(self) -> AbstractConversation:
    """Initializes the conversation."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Releases the conversation."""
    del exc_type, exc_val, exc_tb

  @abc.abstractmethod
  def send_message(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
      *,
      repetition_penalty_config: RepetitionPenaltyConfig | None = None,
      no_repeat_ngram_config: NoRepeatNgramConfig | None = None,
      suppress_tokens_config: SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: ThinkingConfig | None = None,
      response_format: ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> Message:
    """Sends a message and returns the response.

    Args:
        message: The input message to send. Supported types are: `str` (for most
          simple text input, automatically wrapped as a user message),
          `Contents` (for multi-modality interleaving, automatically wrapped as
          a user message), `Message` (full message object, useful when automatic
          tool calling is disabled and a tool response is required), or
          `collections.abc.Mapping` (super flexible raw dictionary format).
        repetition_penalty_config: Configuration for penalizing repetitive
          tokens.
        no_repeat_ngram_config: Configuration for banning repetitive ngrams.
        suppress_tokens_config: Configuration for suppressing specific tokens.
        max_output_tokens: The maximum number of tokens to generate per
          response. For thinking models, both thinking (reasoning) tokens and
          the final response tokens count towards this limit.
        thinking_config: Configuration for thinking/reasoning generation.
        response_format: The expected format of the response. If provided, the
          response will be constrained to this format.
        tool_choice: Controls which (if any) tool the model calls for this
          message. One of "auto", "none", "required", a forced function like
          {"type": "function", "function": {"name": ...}}, or allowed tools like
          {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools":
          [...]}}. Only used when constrained decoding is enabled and the
          conversation has tools. With automatic tool calling, it doesn't apply
          to the tool responses sent back to the model.

    Returns:
        A Message containing the model's response. Its `finish_reason` and
        `executor_stats` tell how the turn ended; with automatic tool calling,
        they are those of the last tool-call round.
    """

  @abc.abstractmethod
  def send_message_stream(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
      *,
      repetition_penalty_config: RepetitionPenaltyConfig | None = None,
      no_repeat_ngram_config: NoRepeatNgramConfig | None = None,
      suppress_tokens_config: SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: ThinkingConfig | None = None,
      response_format: ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> collections.abc.Iterator[Message]:
    """Sends a message and streams the response.

    Args:
        message: The input message to send. Supported types are: `str` (for most
          simple text input, automatically wrapped as a user message),
          `Contents` (for multi-modality interleaving, automatically wrapped as
          a user message), `Message` (full message object, useful when automatic
          tool calling is disabled and a tool response is required), or
          `collections.abc.Mapping` (super flexible raw dictionary format).
        repetition_penalty_config: Configuration for penalizing repetitive
          tokens.
        no_repeat_ngram_config: Configuration for banning repetitive ngrams.
        suppress_tokens_config: Configuration for suppressing specific tokens.
        max_output_tokens: The maximum number of tokens to generate per
          response. For thinking models, both thinking (reasoning) tokens and
          the final response tokens count towards this limit.
        thinking_config: Configuration for thinking/reasoning generation.
        response_format: The expected format of the response. If provided, the
          response will be constrained to this format.
        tool_choice: Controls which (if any) tool the model calls for this
          message. One of "auto", "none", "required", a forced function like
          {"type": "function", "function": {"name": ...}}, or allowed tools like
          {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools":
          [...]}}. Only used when constrained decoding is enabled and the
          conversation has tools. With automatic tool calling, it doesn't apply
          to the tool responses sent back to the model.

    Returns:
        An iterator yielding Message chunks of the model's response. When the
        turn ends, the last element is a Message without content whose
        `finish_reason` (and `executor_stats`) tell how it ended; with
        automatic tool calling, only the last tool-call round yields one. A
        cancelled or failed turn has no such element. Conversations that can't
        tell how a turn ended (e.g. ADB conversations) don't yield it either.
        Closing the iterator before its end (e.g. with `close()`, or when it is
        garbage collected after a `break`) cancels the turn like
        `cancel_process`, silently, so the conversation can't be used anymore.

    Raises:
        LiteRtLmError: While iterating, if the turn fails, with its status code:
          `CANCELLED` if `cancel_process()` interrupts it. A turn that fills the
          context window ends without an error. Stopping the iteration early
          (e.g. `break`) doesn't raise.
    """

  def send_message_async(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
      *,
      repetition_penalty_config: RepetitionPenaltyConfig | None = None,
      no_repeat_ngram_config: NoRepeatNgramConfig | None = None,
      suppress_tokens_config: SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: ThinkingConfig | None = None,
      response_format: ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> collections.abc.Iterator[Message]:
    """Deprecated: use `send_message_stream` instead.

    It has the same arguments and behavior as `send_message_stream`, and will be
    removed in a later release.

    Args:
        message: See `send_message_stream`.
        repetition_penalty_config: See `send_message_stream`.
        no_repeat_ngram_config: See `send_message_stream`.
        suppress_tokens_config: See `send_message_stream`.
        max_output_tokens: See `send_message_stream`.
        thinking_config: See `send_message_stream`.
        response_format: See `send_message_stream`.
        tool_choice: See `send_message_stream`.

    Returns:
        The iterator returned by `send_message_stream`.
    """
    warnings.warn(
        "send_message_async is deprecated, use send_message_stream instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return self.send_message_stream(
        message,
        repetition_penalty_config=repetition_penalty_config,
        no_repeat_ngram_config=no_repeat_ngram_config,
        suppress_tokens_config=suppress_tokens_config,
        max_output_tokens=max_output_tokens,
        thinking_config=thinking_config,
        response_format=response_format,
        tool_choice=tool_choice,
    )

  @abc.abstractmethod
  def render_message_to_string(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
  ) -> str:
    """Renders a message into a string according to the template.

    Args:
        message: The input message to render. Supported types are: `str` (for
          most simple text input, automatically wrapped as a user message),
          `Contents` (for multi-modality interleaving, automatically wrapped as
          a user message), `Message` (full message object, useful when automatic
          tool calling is disabled and a tool response is required), or
          `collections.abc.Mapping` (super flexible raw dictionary format).

    Returns:
        The rendered string.

    Raises:
        LiteRtLmError: If the conversation is closed (`FAILED_PRECONDITION`)
          or rendering fails.
    """

  @property
  @abc.abstractmethod
  def token_count(self) -> int:
    """The number of tokens in the KV Cache (prefill + decode)."""

  @abc.abstractmethod
  def clone(self) -> AbstractConversation:
    """Clones the conversation, copying its state for independent use.

    Returns:
        A new conversation instance with the same message history, KV cache
        state, and configuration.
    """

  @abc.abstractmethod
  def get_benchmark_info(self) -> BenchmarkInfo:
    """Returns the benchmark info of the conversation."""

  def cancel(self) -> None:
    """Cancels the current inference process.

    It can be called from another thread while `send_message` runs, or while
    iterating `send_message_stream`. The interrupted call or stream raises a
    `LiteRtLmError` with `CANCELLED`, and later mutating calls on this
    conversation raise one with `FAILED_PRECONDITION`; read-only getters and
    `close()` still work. Clone the conversation before a call you may cancel
    to keep its state. A cancel while nothing runs, or on a closed
    conversation, does nothing.

    With automatic tool calling, a cancel while the tools run (between native
    rounds) also makes the turn raise `CANCELLED`, leaving the conversation
    usable since nothing native was interrupted.
    """
    if type(self).cancel_process is not AbstractConversation.cancel_process:
      self.cancel_process()

  def cancel_process(self) -> None:
    """Deprecated: use `cancel()`, which has the same behavior."""
    if type(self).cancel is not AbstractConversation.cancel:
      self.cancel()

  def get_debug_artifacts(self) -> DebugArtifacts | None:
    """Retrieves intermediate tensor dumps and execution trace logs.

    Returns:
      DebugArtifacts instance containing sorted Safetensors paths and the trace
      log path, or None if the debugger is disabled or uninitialized.
    """
    return None


@dataclasses.dataclass
class BenchmarkInfo:
  """Results from a benchmark run.

  Attributes:
      init_time_in_second: The time in seconds to create the engine. Session
        and conversation creation are not included. 0 if the engine didn't
        report it.
      time_to_first_token_in_second: The time in seconds to the first token.
      last_prefill_token_count: The number of tokens in the last prefill.
      last_prefill_tokens_per_second: The number of tokens processed per second
        in the last prefill.
      last_decode_token_count: The number of tokens in the last decode.
      last_decode_tokens_per_second: The number of tokens processed per second
        in the last decode.
      init_to_first_token_time_in_second: The elapsed time in seconds from
        engine initialization start to completion of the first decode step. Only
        meaningful for back-to-back cold-start runs on a freshly created engine.
        0 if not recorded.
  """

  init_time_in_second: float
  time_to_first_token_in_second: float
  last_prefill_token_count: int
  last_prefill_tokens_per_second: float
  last_decode_token_count: int
  last_decode_tokens_per_second: float
  init_to_first_token_time_in_second: float = 0.0


def create_benchmark_info(lib: Any, info_ptr: Any) -> BenchmarkInfo:
  """Creates a BenchmarkInfo object from a C API pointer."""
  num_prefill_turns = get_checked(
      lib,
      "litert_lm_benchmark_info_get_num_prefill_turns",
      ctypes.c_size_t,
      info_ptr,
  )
  if num_prefill_turns > 0:
    last_prefill_count = get_checked(
        lib,
        "litert_lm_benchmark_info_get_prefill_token_count_at",
        ctypes.c_size_t,
        info_ptr,
        num_prefill_turns - 1,
    )
    last_prefill_tps = get_checked(
        lib,
        "litert_lm_benchmark_info_get_prefill_tokens_per_sec_at",
        ctypes.c_double,
        info_ptr,
        num_prefill_turns - 1,
    )
  else:
    last_prefill_count = 0
    last_prefill_tps = 0.0

  num_decode_turns = get_checked(
      lib,
      "litert_lm_benchmark_info_get_num_decode_turns",
      ctypes.c_size_t,
      info_ptr,
  )
  if num_decode_turns > 0:
    last_decode_count = get_checked(
        lib,
        "litert_lm_benchmark_info_get_decode_token_count_at",
        ctypes.c_size_t,
        info_ptr,
        num_decode_turns - 1,
    )
    last_decode_tps = get_checked(
        lib,
        "litert_lm_benchmark_info_get_decode_tokens_per_sec_at",
        ctypes.c_double,
        info_ptr,
        num_decode_turns - 1,
    )
  else:
    last_decode_count = 0
    last_decode_tps = 0.0

  return BenchmarkInfo(
      init_time_in_second=get_checked(
          lib,
          "litert_lm_benchmark_info_get_total_init_time_in_second",
          ctypes.c_double,
          info_ptr,
      ),
      time_to_first_token_in_second=get_checked(
          lib,
          "litert_lm_benchmark_info_get_time_to_first_token",
          ctypes.c_double,
          info_ptr,
      ),
      last_prefill_token_count=last_prefill_count,
      last_prefill_tokens_per_second=last_prefill_tps,
      last_decode_token_count=last_decode_count,
      last_decode_tokens_per_second=last_decode_tps,
      init_to_first_token_time_in_second=get_checked(
          lib,
          "litert_lm_benchmark_info_get_init_to_first_token_time_in_second",
          ctypes.c_double,
          info_ptr,
      ),
  )


@dataclasses.dataclass
class AbstractBenchmark(abc.ABC):
  """Abstract base class for LiteRT-LM benchmarks.

  Attributes:
      model_path: Path to the model file.
      backend: The hardware backend used for inference.
      prefill_tokens: Number of tokens for the prefill phase.
      decode_tokens: Number of tokens for the decode phase.
      max_num_tokens: Maximum number of tokens for the KV cache. If None, use
        the engine/model's default.
      cache_dir: Directory for caching compiled model artifacts.
      enable_speculative_decoding: Deprecated; use `speculative_decoding_config`
        instead. Passing a value other than None to `Benchmark` emits a
        `DeprecationWarning`. Read only when `speculative_decoding_config` sets
        no mode: True is mode `SpeculativeDecodingMode.ON` and False is
        `SpeculativeDecodingMode.OFF`.
      speculative_decoding_config: The speculative decoding configuration of the
        benchmarked engine. Fields left None use the runtime defaults (mode
        `SpeculativeDecodingMode.OFF`). Modes `ON` and `ADAPTIVE` require
        `prefill_tokens=0` and `decode_tokens=0`.
      bos_token_id: The BOS token id for the model if one is configured.
      eos_token_ids: Stop token sequences configured for the model.
      prompt: The custom prompt string to tokenize and run. If the tokenized
        prompt is shorter than `prefill_tokens`, the remaining tokens are padded
        with zero. If it is longer, the prompt is truncated to `prefill_tokens`.
      activation_data_type: The activation data type used for model execution.
      use_ringbuffers_local_attention: Whether to use ringbuffers for local
        attention KV cache on supported models to minimize memory usage. When
        disabled, memory is allocated for the full context length, enabling
        instant rewinding at higher memory cost.
      head_chunked_attention_mib: Experimental. Target size in MiB for splitting
        multi-token GQA prefill attention scores across query-head chunks on
        supported GPU models. Negative values disable chunking, 0 (default)
        autosizes up to 768 MiB based on available GPU memory (using 768 MiB
        when GPU memory is unknown), and positive values set the target size in
        MiB. If None, use the native engine's default.
      kv_cache_type: Experimental. KV cache quantization type
        (`KvCacheType.DEFAULT` or `KvCacheType.INT8`) on global attention layers
        for supported Artisan GPU models when static range quantization is not
        used. If `KvCacheType.INT8` is chosen for a non-Artisan-GPU model, a
        warning is logged and execution continues with the default KV cache. If
        None, use the native engine's default.
      enable_ynnpack: Whether YNNPACK should delegate supported operations
        before XNNPACK. If None, use the native engine's default.
  """

  model_path: str
  backend: Backend
  prefill_tokens: int = 256
  decode_tokens: int = 256
  max_num_tokens: int | None = None
  cache_dir: str | None = None
  enable_speculative_decoding: bool | None = None
  speculative_decoding_config: SpeculativeDecodingConfig | None = None
  prompt: str = "How are you"
  activation_data_type: ActivationDataType | None = None
  use_ringbuffers_local_attention: bool | None = None
  head_chunked_attention_mib: int | None = None
  kv_cache_type: KvCacheType | None = None
  enable_ynnpack: bool | None = None
  _gpu_enable_metal_residency_set: bool | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )

  def __enter__(self) -> AbstractBenchmark:
    """Initializes the benchmark resources."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Releases the benchmark resources."""
    del exc_type, exc_val, exc_tb
    self.close()

  def close(self) -> None:
    """Releases any underlying benchmark resources."""

  @abc.abstractmethod
  def run(self) -> BenchmarkInfo:
    """Runs the benchmark and returns the result."""


@dataclasses.dataclass
class Responses:
  """A container to host the model responses.

  This class is only used in the Session API. "Batch size" is the number of
  parallel response processed in decode. Most models have batch size equals 1.

  Attributes:
      texts: The generated text(s) from the model in "run_decode", or the target
        text(s) in "run_text_scoring". The list length is equal to the batch
        size in "run_decode" or the length of "target_text" in
        "run_text_scoring".
      scores: The scores associated with the generated text(s). The list length
        is equal to length of the "target_text" in "run_text_scoring" or the
        batch size in "run_decode".
      token_lengths: The number of tokens in each generated text. The list
        length is equal to length of the "target_text" in "run_text_scoring".
        This field is only used in `run_text_scoring` when `store_token_lengths`
        is True.
      token_scores: The log likelihood scores of the target text given the
        existing session state. The list length is equal to length of the
        "target_text" in "run_text_scoring". The inner list contains the log
        likelihood score for each token in the corresponding "target_text"
        element. This field is only used in `run_text_scoring`.
  """

  texts: list[str] = dataclasses.field(default_factory=list)
  scores: list[float] = dataclasses.field(default_factory=list)
  token_lengths: list[int] = dataclasses.field(default_factory=list)
  token_scores: list[list[float]] = dataclasses.field(default_factory=list)


class AbstractSession(abc.ABC):
  """Abstract base class for managing LiteRT-LM sessions."""

  def __init__(self):
    """Initializes the instance."""

  def __enter__(self) -> AbstractSession:
    """Initializes the session."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Releases the session."""
    del exc_type, exc_val, exc_tb

  @abc.abstractmethod
  def clone(self) -> AbstractSession:
    """Clones the session, copying its state for independent use.

    Returns:
        A new session instance with the same KV cache state and configuration.
    """

  @abc.abstractmethod
  def run_prefill(self, contents: list[str]) -> None:
    """Runs the prefill stage of the session.

    TODO(b/482060476): Support multi-modality in contents.

    Args:
        contents: A list of input strings to prefill the model with. Note that
          the user can break down their prompt/query into multiple chunks and
          call this function multiple times.
    """

  @abc.abstractmethod
  def run_decode(self) -> Responses:
    """Runs the decode stage of the session.

    Returns:
        The generated response from the model based on the input prompt/query
        added after using run_prefill.
    """

  @abc.abstractmethod
  def run_decode_stream(self) -> collections.abc.Iterator[Responses]:
    """Runs the decode stage of the session and streams the response.

    Returns:
        An iterator yielding chunks of the generated response (Responses).
        Closing the iterator before its end (e.g. with `close()`, or when it is
        garbage collected after a `break`) cancels the decoding like
        `cancel_process`, silently, so the session can't be used anymore.

    Raises:
        LiteRtLmError: While iterating, if decoding fails, with its status code:
          `CANCELLED` if `cancel_process()` interrupts it. Decoding that fills
          the context window ends without an error. Stopping the iteration
          early (e.g. `break`) doesn't raise.
    """

  def run_decode_async(self) -> collections.abc.Iterator[Responses]:
    """Deprecated: use `run_decode_stream` instead.

    It has the same behavior as `run_decode_stream`, and will be removed in a
    later release.

    Returns:
        The iterator returned by `run_decode_stream`.
    """
    warnings.warn(
        "run_decode_async is deprecated, use run_decode_stream instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return self.run_decode_stream()

  @abc.abstractmethod
  def run_text_scoring(
      self, target_text: list[str], store_token_lengths: bool = False
  ) -> Responses:
    """Runs the scoring stage of the session.

    Args:
        target_text: A list of target strings to score.
        store_token_lengths: Whether to store the token lengths of the target
          texts in the result. If True, the token lengths will be included in
          the return value: `Responses`. Otherwise, it will be None.

    Returns:
        Responses: The log likelihood scores of the target text given the
        existing session state.
    """

  @abc.abstractmethod
  def get_benchmark_info(self) -> BenchmarkInfo:
    """Returns the benchmark info of the session."""

  def cancel(self) -> None:
    """Cancels the ongoing inference process.

    It can be called from another thread while a blocking call runs, or while
    iterating `run_decode_stream`. The interrupted call or stream raises a
    `LiteRtLmError` with `CANCELLED`, and later mutating calls on this session
    raise one with `FAILED_PRECONDITION`; read-only getters and `close()` still
    work. Clone the session before a call you may cancel to keep its state. A
    cancel while nothing runs, or on a closed session, does nothing.
    """
    if type(self).cancel_process is not AbstractSession.cancel_process:
      self.cancel_process()
      return
    raise NotImplementedError("Subclasses must implement cancel().")

  def cancel_process(self) -> None:
    """Deprecated: use `cancel()`, which has the same behavior."""
    if type(self).cancel is not AbstractSession.cancel:
      self.cancel()
      return
    if type(self).cancel_process is AbstractSession.cancel_process:
      raise NotImplementedError("Subclasses must implement cancel().")

  def get_debug_artifacts(self) -> DebugArtifacts | None:
    """Retrieves intermediate tensor dumps and execution trace logs.

    Returns:
        DebugArtifacts instance containing sorted Safetensors paths and the
        trace log path, or None if the debugger is disabled or uninitialized.
    """
    return None


@dataclasses.dataclass
class DebugArtifacts:
  """Debug artifacts generated by LiteRT-LM Debugger.

  Attributes:
      tensor_paths: A list of file paths to HuggingFace Safetensors dumps.
      trace_log_path: File path to the token generation trace log (JSONL), or
        None if no trace log was produced.
  """

  tensor_paths: list[pathlib.Path]
  trace_log_path: pathlib.Path | None = None


def get_debug_artifacts(
    lib: Any,
    ptr: Any,
    engine: AbstractEngine | None,
    get_debug_info_fn: str,
) -> DebugArtifacts | None:
  """Retrieves debug artifacts for a C session or conversation handle."""
  if not engine:
    return None

  if not engine._enable_debugger:  # pylint: disable=protected-access
    warnings.warn(
        "LiteRT-LM Debugger is disabled for this engine. To capture debug "
        "artifacts, set ExperimentalFlags.enable_debugger = True before "
        "creating the Engine.",
        RuntimeWarning,
        stacklevel=3,
    )
    return None

  if not ptr or not engine.cache_dir:
    return None

  debug_info_ptr = create_optional_checked(lib, get_debug_info_fn, ptr)
  if not debug_info_ptr:
    return None

  try:
    capture_dir_bytes = get_checked(
        lib,
        "litert_lm_experimental_session_debug_info_get_capture_dir",
        ctypes.c_char_p,
        debug_info_ptr,
    )
    if not capture_dir_bytes:
      return None
    capture_dir_str = capture_dir_bytes.decode("utf-8")
  finally:
    lib.litert_lm_experimental_session_debug_info_delete(debug_info_ptr)

  if not capture_dir_str:
    return None

  session_dir = pathlib.Path(engine.cache_dir) / capture_dir_str
  if not session_dir.exists() or not session_dir.is_dir():
    return None

  tensor_paths = sorted(session_dir.glob("*.safetensors"))
  trace_log = session_dir / "generated_tokens.jsonl"
  trace_log_path = trace_log if trace_log.exists() else None

  return DebugArtifacts(
      tensor_paths=tensor_paths,
      trace_log_path=trace_log_path,
  )
