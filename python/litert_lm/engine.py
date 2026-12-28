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
"""Engine wrapper for LiteRT-LM."""

from __future__ import annotations

import collections.abc
import ctypes
import json
import threading
from typing import Any
import warnings
import weakref

from . import _lifecycle
from . import interfaces
from . import tools as litert_tools
from ._experimental_flags import ExperimentalFlags
from ._ffi import _get_lib
from ._ffi import ActivationDataType
from ._ffi import call_checked
from ._ffi import create_checked
from ._ffi import create_optional_checked
from ._ffi import get_checked
from ._ffi import KvCacheType
from ._ffi import LiteRtLmError
from ._ffi import StatusCode
from ._messages import Message
from ._messages import Role
from .conversation import Conversation
from .session import Session
from .utils import _parse_token_union
from .utils import _sampler_config_to_params
from .utils import create_c_speculative_decoding_config
from .utils import merge_speculative_decoding_config
from .utils import thinking_config_to_params
from .utils import warn_enable_speculative_decoding_deprecated


def _normalize_backend(backend: Any) -> Any:
  # TODO: b/482060476 - Drop support for passing Backend class in 0.13.0.
  if isinstance(backend, type) and issubclass(backend, interfaces.Backend):
    warnings.warn(
        f"Passing Backend class {backend.__name__} is deprecated. "
        f"Please use an instance instead: {backend.__name__}()",
        category=DeprecationWarning,
        stacklevel=3,
    )
    return backend()
  return backend


class Engine(interfaces.AbstractEngine):
  """Engine wrapper for the LiteRT-LM C API."""

  def __init__(
      self,
      model_path: str,
      backend: interfaces.Backend | type[interfaces.Backend] | None = None,
      max_num_tokens: int | None = None,
      max_num_images: int | None = None,
      cache_dir: str | None = None,
      vision_backend: (
          interfaces.Backend | type[interfaces.Backend] | None
      ) = None,
      audio_backend: (
          interfaces.Backend | type[interfaces.Backend] | None
      ) = None,
      lora_rank_config: interfaces.LoraRankConfig | None = None,
      activation_data_type: ActivationDataType | None = None,
      enable_benchmark: bool = False,
      use_ringbuffers_local_attention: bool | None = None,
      # TODO(whhone): Add an `ExperimentalFlags` API (similar to Kotlin's
      # `ExperimentalFlags`) and migrate experimental engine options such as
      # `head_chunked_attention_mib` and `kv_cache_type` to it instead of
      # exposing unstable flags directly on `Engine.__init__`.
      head_chunked_attention_mib: int | None = None,
      kv_cache_type: KvCacheType | None = None,
      enable_ynnpack: bool | None = None,
      max_vision_tokens_per_image: int | None = None,
      selected_signatures: collections.abc.Sequence[str] | None = None,
      **kwargs,
  ):
    if isinstance(selected_signatures, str):
      raise TypeError(
          "selected_signatures must be a sequence of signature names, not a"
          " str."
      )
    warn_enable_speculative_decoding_deprecated(
        kwargs.get("enable_speculative_decoding")
    )
    backend = _normalize_backend(backend)
    vision_backend = _normalize_backend(vision_backend)
    audio_backend = _normalize_backend(audio_backend)

    super().__init__(
        model_path=model_path,
        backend=backend,  # pyrefly: ignore[bad-argument-type]
        max_num_tokens=max_num_tokens,
        max_num_images=max_num_images,
        cache_dir=cache_dir,
        vision_backend=vision_backend,  # pyrefly: ignore[bad-argument-type]
        audio_backend=audio_backend,  # pyrefly: ignore[bad-argument-type]
        lora_rank_config=lora_rank_config,
        activation_data_type=activation_data_type,
        use_ringbuffers_local_attention=use_ringbuffers_local_attention,
        head_chunked_attention_mib=head_chunked_attention_mib,
        kv_cache_type=kv_cache_type,
        enable_ynnpack=enable_ynnpack,
        max_vision_tokens_per_image=max_vision_tokens_per_image,
        selected_signatures=selected_signatures,
        **kwargs,
    )

    self._enable_debugger = ExperimentalFlags.enable_debugger
    self._gpu_enable_metal_residency_set = (
        ExperimentalFlags.gpu_enable_metal_residency_set
    )
    self._lib = _get_lib()
    self._engine_ptr = None
    # The conversations and sessions (including clones) whose native objects
    # aren't deleted yet.
    self._children_lock = threading.Lock()
    self._children: weakref.WeakSet[Any] = weakref.WeakSet()
    # Non-cyclic map of `id(child)` -> `child._native_deleted` for every child
    # whose native handle is still alive. Unlike `_children`, cyclic GC cannot
    # clear entries before the child's `__del__` runs.
    self._native_children: dict[int, threading.Event] = {}
    # Set when `__del__` defers engine deletion until the last child finishes.
    self._close_pending = False

    settings = create_checked(
        self._lib,
        "litert_lm_engine_settings_create",
        self.model_path,
        # None lets the engine choose its default backend.
        (self.backend.get_name() if self.backend is not None else None),
        (self.vision_backend.get_name() if self.vision_backend else None),
        (self.audio_backend.get_name() if self.audio_backend else None),
    )

    try:
      self._configure_engine_settings(settings, enable_benchmark)
      self._engine_ptr = create_checked(
          self._lib, "litert_lm_engine_create", settings
      )
    finally:
      self._lib.litert_lm_engine_settings_delete(settings)

  def _configure_engine_settings(
      self, settings: int, enable_benchmark: bool
  ) -> None:
    """Applies the engine options to `settings`, raising on any failure."""
    lib = self._lib

    if enable_benchmark:
      call_checked(lib, "litert_lm_engine_settings_enable_benchmark", settings)

    # The engine creates one LiteRT environment for the main, vision and audio
    # executors. If any of them uses the NPU, the environment loads the
    # dispatch library from the main executor settings' directory (see
    # `PopulateNpuOptions` in runtime/util/litert_util.cc). So forward the
    # directory of the NPU backend(s), e.g. for `--backend=gpu
    # --vision-backend=npu`, and reject different directories, which one
    # engine cannot load.
    npu_dispatch_lib_dirs = {
        b.litert_dispatch_lib_dir
        for b in (self.backend, self.vision_backend, self.audio_backend)
        if isinstance(b, interfaces.Backend.NPU) and b.litert_dispatch_lib_dir
    }
    if len(npu_dispatch_lib_dirs) > 1:
      raise ValueError(
          "The NPU backends of an engine must use the same"
          " litert_dispatch_lib_dir, got"
          f" {sorted(npu_dispatch_lib_dirs)}."
      )
    if npu_dispatch_lib_dirs:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_litert_dispatch_lib_dir",
          settings,
          npu_dispatch_lib_dirs.pop(),
      )

    if self.selected_signatures is not None:
      signatures = (ctypes.c_char_p * len(self.selected_signatures))(
          *(s.encode("utf-8") for s in self.selected_signatures)
      )
      call_checked(
          lib,
          "litert_lm_engine_settings_set_selected_signatures",
          settings,
          signatures,
          len(self.selected_signatures),
      )

    if (
        isinstance(self.backend, interfaces.CPU)
        and self.backend.thread_count is not None
    ):
      call_checked(
          lib,
          "litert_lm_engine_settings_set_num_threads",
          settings,
          self.backend.thread_count,
      )

    if (
        isinstance(self.audio_backend, interfaces.CPU)
        and self.audio_backend.thread_count is not None
    ):
      call_checked(
          lib,
          "litert_lm_engine_settings_set_audio_num_threads",
          settings,
          self.audio_backend.thread_count,
      )

    if self.use_ringbuffers_local_attention is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_use_ringbuffers_local_attention",
          settings,
          self.use_ringbuffers_local_attention,
      )

    if self.head_chunked_attention_mib is not None:
      call_checked(
          lib,
          "litert_lm_experimental_engine_settings_set_head_chunked_attention_mib",
          settings,
          self.head_chunked_attention_mib,
      )

    if self.kv_cache_type is not None:
      call_checked(
          lib,
          "litert_lm_experimental_engine_settings_set_kv_cache_type",
          settings,
          self.kv_cache_type.value,
      )

    if self.max_num_tokens is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_max_num_tokens",
          settings,
          self.max_num_tokens,
      )
    if self.max_num_images is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_max_num_images",
          settings,
          self.max_num_images,
      )
    if self.max_vision_tokens_per_image is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_max_vision_tokens_per_image",
          settings,
          self.max_vision_tokens_per_image,
      )
    if self.cache_dir is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_cache_dir",
          settings,
          self.cache_dir,
      )
    speculative_decoding_config = merge_speculative_decoding_config(
        self.enable_speculative_decoding, self.speculative_decoding_config
    )
    if speculative_decoding_config is not None:
      c_config = create_c_speculative_decoding_config(
          lib, speculative_decoding_config
      )
      try:
        call_checked(
            lib,
            "litert_lm_engine_settings_set_speculative_decoding_config",
            settings,
            c_config,
        )
      finally:
        lib.litert_lm_speculative_decoding_config_delete(c_config)
    if self.activation_data_type is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_activation_data_type",
          settings,
          self.activation_data_type.value,
      )
    if self.enable_ynnpack is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_enable_ynnpack",
          settings,
          self.enable_ynnpack,
      )
    if self._gpu_enable_metal_residency_set is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_gpu_enable_metal_residency_set",
          settings,
          self._gpu_enable_metal_residency_set,
      )
    if self._enable_debugger is not None:
      call_checked(
          lib,
          "litert_lm_experimental_engine_settings_set_enable_debugger",
          settings,
          self._enable_debugger,
      )

    lora_rank = (
        self.lora_rank_config.lora_rank if self.lora_rank_config else None
    )
    audio_lora_rank = (
        self.lora_rank_config.audio_lora_rank
        if self.lora_rank_config
        else None
    )

    if lora_rank is not None:
      call_checked(
          lib, "litert_lm_engine_settings_set_lora_rank", settings, lora_rank
      )
      if lora_rank > 0:
        c_ranks = (ctypes.c_int * 1)(lora_rank)
        call_checked(
            lib,
            "litert_lm_engine_settings_set_supported_lora_ranks",
            settings,
            c_ranks,
            1,
        )

    if audio_lora_rank is not None:
      call_checked(
          lib,
          "litert_lm_engine_settings_set_audio_lora_rank",
          settings,
          audio_lora_rank,
      )
      if audio_lora_rank > 0:
        c_ranks = (ctypes.c_int * 1)(audio_lora_rank)
        call_checked(
            lib,
            "litert_lm_engine_settings_set_supported_audio_lora_ranks",
            settings,
            c_ranks,
            1,
        )

  def close(self):
    """Deletes the native engine. Calling it again has no effect.

    Close the engine's conversations and sessions (including clones) first. It
    waits for the ones closed during a stream, whose native objects are deleted
    when the stream ends.

    Raises:
      LiteRtLmError: With status code `FAILED_PRECONDITION`, if a conversation
        or session of the engine is still open. The engine stays open.
    """
    self._close(raise_if_children_open=True)

  def __del__(self):
    try:
      self._close(raise_if_children_open=False)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def _close(self, raise_if_children_open: bool) -> None:
    """Deletes the native engine unless its children are still open.

    Args:
      raise_if_children_open: Whether to raise if a conversation or session of
        the engine is still open. If False, the engine is left open instead,
        rather than deleted under them.

    Raises:
      LiteRtLmError: If `raise_if_children_open` and a conversation or session
        of the engine is still open.
    """
    if getattr(self, "_children_lock", None) is None:
      return
    while True:
      with self._children_lock:
        if not getattr(self, "_engine_ptr", None) or not self._lib:
          return
        num_open = sum(1 for c in self._children if not c._is_closed())  # pylint: disable=protected-access
        if num_open:
          if raise_if_children_open:
            raise LiteRtLmError(
                f"The engine has {num_open} open conversation(s) or session(s)."
                " Close them before closing the engine.",
                status_code=StatusCode.FAILED_PRECONDITION,
            )
          self._close_pending = True
          return
        pending_events = list(self._native_children.values())
        if not pending_events:
          engine_ptr, self._engine_ptr = self._engine_ptr, None
          lib = self._lib
          break
        if not raise_if_children_open or _lifecycle.in_stream_callback():
          # Defer deletion to `_unregister_child` so cyclic GC won't deadlock
          # waiting on a child whose `__del__` runs on this thread next, and a
          # stream callback thread won't block waiting for the stream that
          # deletes the child.
          self._close_pending = True
          return
      for event in pending_events:
        # Closed during a stream (or awaiting GC finalization): wait until
        # native deletion completes.
        event.wait()

    self._delete_native_engine(lib, engine_ptr)

  @staticmethod
  def _delete_native_engine(lib: Any, engine_ptr: Any) -> None:
    def delete():
      try:
        lib.litert_lm_engine_delete(engine_ptr)
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    _lifecycle.run_outside_stream_callback(delete)

  def _register_child(self, child: Any) -> None:
    """Tracks a conversation or session created from this engine."""
    with self._children_lock:
      self._children.add(child)
      self._native_children[id(child)] = child._native_deleted  # pylint: disable=protected-access

  def _unregister_child(self, child: Any) -> None:
    """Untracks a conversation or session whose native object is deleted."""
    engine_ptr = None
    lib = None
    with self._children_lock:
      self._children.discard(child)
      self._native_children.pop(id(child), None)
      if (
          self._close_pending
          and not self._native_children
          and self._engine_ptr
          and self._lib
      ):
        engine_ptr, self._engine_ptr = self._engine_ptr, None
        lib = self._lib
    if engine_ptr is not None and lib is not None:
      self._delete_native_engine(lib, engine_ptr)

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()

  def _check_open(self) -> None:
    if not self._engine_ptr or self._close_pending:
      raise LiteRtLmError(
          "Engine is closed.", status_code=StatusCode.FAILED_PRECONDITION
      )

  def create_conversation(
      self,
      *,
      messages: (
          collections.abc.Sequence[collections.abc.Mapping[str, Any] | Message]
          | None
      ) = None,
      tools: (
          collections.abc.Sequence[
              collections.abc.Callable[..., Any] | interfaces.Tool
          ]
          | None
      ) = None,
      tool_event_handler: interfaces.ToolEventHandler | None = None,
      automatic_tool_calling: bool = True,
      extra_context: collections.abc.Mapping[str, Any] | None = None,
      filter_channel_content_from_kv_cache: bool | None = None,
      thinking_config: interfaces.ThinkingConfig | None = None,
      sampler_config: interfaces.SamplerConfig | None = None,
      system_message: str | Message | None = None,
      constrained_decoding_config: (
          interfaces.ConstrainedDecodingConfig | None
      ) = None,
      lora_config: interfaces.LoraConfig | None = None,
      max_output_tokens: int | None = None,
      chat_template: str | None = None,
      enable_speculative_decoding: bool | None = None,
      visual_token_budget: int | None = None,
      speculative_decoding_config: (
          interfaces.SpeculativeDecodingConfig | None
      ) = None,
      allow_file_paths: bool | None = None,
  ) -> Conversation:
    warn_enable_speculative_decoding_deprecated(enable_speculative_decoding)
    self._check_open()
    session_config = self._create_session_config(
        sampler_config=sampler_config,
        max_output_tokens=max_output_tokens,
        lora_config=lora_config,
        speculative_decoding_config=merge_speculative_decoding_config(
            enable_speculative_decoding, speculative_decoding_config
        ),
    )

    try:
      conv_config = create_checked(
          self._lib, "litert_lm_conversation_config_create"
      )
    except BaseException:
      self._lib.litert_lm_session_config_delete(session_config)
      raise

    try:
      try:
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_session_config",
            conv_config,
            session_config,
        )
      finally:
        self._lib.litert_lm_session_config_delete(session_config)

      if system_message is not None:
        if isinstance(system_message, Message):
          if system_message.role != Role.SYSTEM:
            raise ValueError(
                "system_message must have Role.SYSTEM, got"
                f" {system_message.role!r}."
            )
          content = system_message.to_json().get("content")
          has_content = bool(content) and not (
              isinstance(content, list)
              and all(
                  isinstance(c, dict)
                  and c.get("type") == "text"
                  and not c.get("text")
                  for c in content
              )
          )
          if has_content:
            call_checked(
                self._lib,
                "litert_lm_conversation_config_set_system_message",
                conv_config,
                # The C API takes the content of the system message.
                json.dumps(content),
            )
        elif isinstance(system_message, str):
          if system_message:
            call_checked(
                self._lib,
                "litert_lm_conversation_config_set_system_message",
                conv_config,
                json.dumps(system_message),
            )
        else:
          raise TypeError(
              "system_message must be a str or Message, got"
              f" {type(system_message).__name__}."
          )

      if messages:
        serialized_messages = [
            m.to_json() if hasattr(m, "to_json") else m for m in messages
        ]
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_messages",
            conv_config,
            json.dumps(serialized_messages),
        )

      if extra_context:
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_extra_context",
            conv_config,
            json.dumps(extra_context),
        )

      if chat_template:
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_prompt_template",
            conv_config,
            chat_template.encode("utf-8"),
        )

      tools_map = {}
      if tools:
        wrapped_tools = []
        for t in tools:
          if not isinstance(t, interfaces.Tool):
            t = litert_tools.tool_from_function(t)
          wrapped_tools.append(t)
          desc = t.get_tool_description()
          if "function" not in desc or "name" not in desc["function"]:
            raise ValueError(
                "interfaces.Tool description must contain ['function']['name']"
            )
          name = desc["function"]["name"]
          tools_map[name] = t

        tools_json = json.dumps(
            [t.get_tool_description() for t in wrapped_tools]
        )
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_tools",
            conv_config,
            tools_json,
        )

      if constrained_decoding_config is not None:
        if constrained_decoding_config.enable:
          call_checked(
              self._lib,
              "litert_lm_conversation_config_set_enable_constrained_decoding",
              conv_config,
              True,
          )
        if constrained_decoding_config.provider is not None:
          call_checked(
              self._lib,
              "litert_lm_conversation_config_set_constraint_provider",
              conv_config,
              constrained_decoding_config.provider.value,
          )

      if filter_channel_content_from_kv_cache is not None:
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_filter_channel_content_from_kv_cache",
            conv_config,
            filter_channel_content_from_kv_cache,
        )

      if allow_file_paths is not None:
        call_checked(
            self._lib,
            "litert_lm_conversation_config_set_allow_file_paths",
            conv_config,
            allow_file_paths,
        )

      if thinking_config is not None:
        tc_ptr = thinking_config_to_params(self._lib, thinking_config)
        try:
          call_checked(
              self._lib,
              "litert_lm_conversation_config_set_thinking_config",
              conv_config,
              tc_ptr,
          )
        finally:
          if tc_ptr:
            self._lib.litert_lm_thinking_config_delete(tc_ptr)

      conv_ptr = create_checked(
          self._lib,
          "litert_lm_conversation_create",
          self._engine_ptr,
          conv_config,
      )
    finally:
      self._lib.litert_lm_conversation_config_delete(conv_config)

    return Conversation(
        self._lib,
        conv_ptr,
        engine=self,
        messages=messages or [],
        tools=tools or [],
        tools_map=tools_map,
        tool_event_handler=tool_event_handler,
        automatic_tool_calling=automatic_tool_calling,
        extra_context=extra_context or {},
        thinking_config=thinking_config,
        sampler_config=sampler_config,
        lora_config=lora_config,
        max_output_tokens=max_output_tokens,
        chat_template=chat_template,
        constrained_decoding_config=constrained_decoding_config,
        visual_token_budget=visual_token_budget,
    )

  def create_session(
      self,
      *,
      apply_prompt_template: bool = True,
      sampler_config: interfaces.SamplerConfig | None = None,
      max_output_tokens: int | None = None,
      lora_config: interfaces.LoraConfig | None = None,
      enable_speculative_decoding: bool | None = None,
      speculative_decoding_config: (
          interfaces.SpeculativeDecodingConfig | None
      ) = None,
  ) -> Session:
    warn_enable_speculative_decoding_deprecated(enable_speculative_decoding)
    self._check_open()
    session_config = self._create_session_config(
        apply_prompt_template=apply_prompt_template,
        sampler_config=sampler_config,
        max_output_tokens=max_output_tokens,
        lora_config=lora_config,
        speculative_decoding_config=merge_speculative_decoding_config(
            enable_speculative_decoding, speculative_decoding_config
        ),
    )

    try:
      sess_ptr = create_checked(
          self._lib,
          "litert_lm_engine_create_session",
          self._engine_ptr,
          session_config,
      )
    finally:
      self._lib.litert_lm_session_config_delete(session_config)

    return Session(self._lib, sess_ptr, engine=self)

  def _create_session_config(
      self,
      *,
      apply_prompt_template: bool | None = None,
      sampler_config: interfaces.SamplerConfig | None = None,
      max_output_tokens: int | None = None,
      lora_config: interfaces.LoraConfig | None = None,
      speculative_decoding_config: (
          interfaces.SpeculativeDecodingConfig | None
      ) = None,
  ) -> int:
    """Creates a configured LiteRtLmSessionConfig owned by the caller.

    Args:
      apply_prompt_template: Whether to apply the prompt template, or None to
        keep the runtime default.
      sampler_config: Sampler configuration, or None for the runtime default.
      max_output_tokens: Maximum number of output tokens, or None.
      lora_config: LoRA configuration, or None.
      speculative_decoding_config: The speculative decoding config, or None to
        inherit the engine's.

    Returns:
      A session config pointer; the caller must delete it with
      `litert_lm_session_config_delete`.

    Raises:
      RuntimeError: If the config cannot be created or any option fails to
        apply. The partially configured config is freed in that case.
    """
    lib = self._lib
    session_config = create_checked(lib, "litert_lm_session_config_create")

    try:
      if speculative_decoding_config is not None:
        c_config = create_c_speculative_decoding_config(
            lib, speculative_decoding_config
        )
        try:
          call_checked(
              lib,
              "litert_lm_session_config_set_speculative_decoding_config",
              session_config,
              c_config,
          )
        finally:
          lib.litert_lm_speculative_decoding_config_delete(c_config)

      if apply_prompt_template is not None:
        call_checked(
            lib,
            "litert_lm_session_config_set_apply_prompt_template",
            session_config,
            apply_prompt_template,
        )

      if sampler_config:
        params = _sampler_config_to_params(lib, sampler_config)
        try:
          call_checked(
              lib,
              "litert_lm_session_config_set_sampler_params",
              session_config,
              params,
          )
        finally:
          lib.litert_lm_sampler_params_delete(params)

      if max_output_tokens is not None:
        call_checked(
            lib,
            "litert_lm_session_config_set_max_output_tokens",
            session_config,
            int(max_output_tokens),
        )

      lora_path = lora_config.lora_path if lora_config else None
      audio_lora_path = lora_config.audio_lora_path if lora_config else None

      if lora_path:
        call_checked(
            lib,
            "litert_lm_session_config_set_lora_path",
            session_config,
            lora_path,
        )

      if audio_lora_path:
        call_checked(
            lib,
            "litert_lm_session_config_set_audio_lora_path",
            session_config,
            audio_lora_path,
        )
    except BaseException:
      lib.litert_lm_session_config_delete(session_config)
      raise

    return session_config

  @property
  def bos_token_id(self) -> int | None:
    self._check_open()
    u_ptr = create_optional_checked(
        self._lib, "litert_lm_engine_get_start_token", self._engine_ptr
    )
    if not u_ptr:
      return None
    try:
      val = _parse_token_union(self._lib, u_ptr)
    finally:
      self._lib.litert_lm_token_union_delete(u_ptr)
    if isinstance(val, int):
      return val
    if isinstance(val, list) and val:
      return val[0]
    return None

  @property
  def eos_token_ids(self) -> list[list[int]]:
    self._check_open()
    unions_ptr = create_optional_checked(
        self._lib, "litert_lm_engine_get_stop_tokens", self._engine_ptr
    )
    if not unions_ptr:
      return []
    try:
      num = get_checked(
          self._lib,
          "litert_lm_token_unions_get_num_tokens",
          ctypes.c_size_t,
          unions_ptr,
      )
      all_ids = []
      for i in range(num):
        # Borrowed from `unions_ptr`, which is deleted below.
        u_ptr = get_checked(
            self._lib,
            "litert_lm_token_unions_get_token_at",
            ctypes.c_void_p,
            unions_ptr,
            i,
        )
        val = _parse_token_union(self._lib, u_ptr)
        if isinstance(val, int):
          all_ids.append([val])
        elif isinstance(val, list):
          all_ids.append(val)
      return all_ids
    finally:
      self._lib.litert_lm_token_unions_delete(unions_ptr)

  def tokenize(self, text: str) -> list[int]:
    self._check_open()
    res_ptr = create_checked(
        self._lib, "litert_lm_engine_tokenize", self._engine_ptr, text
    )
    try:
      num = get_checked(
          self._lib,
          "litert_lm_tokenize_result_get_num_tokens",
          ctypes.c_size_t,
          res_ptr,
      )
      tokens = get_checked(
          self._lib,
          "litert_lm_tokenize_result_get_tokens",
          ctypes.POINTER(ctypes.c_int),
          res_ptr,
      )
      return [tokens[i] for i in range(num)]
    finally:
      self._lib.litert_lm_tokenize_result_delete(res_ptr)

  def detokenize(self, token_ids: list[int]) -> str:
    self._check_open()
    num_tokens = len(token_ids)
    c_ids = (ctypes.c_int * num_tokens)(*token_ids)

    res_ptr = create_checked(
        self._lib,
        "litert_lm_engine_detokenize",
        self._engine_ptr,
        c_ids,
        num_tokens,
    )

    try:
      resp_str = get_checked(
          self._lib,
          "litert_lm_detokenize_result_get_string",
          ctypes.c_char_p,
          res_ptr,
      )
      return resp_str.decode("utf-8") if resp_str else ""
    finally:
      self._lib.litert_lm_detokenize_result_delete(res_ptr)
