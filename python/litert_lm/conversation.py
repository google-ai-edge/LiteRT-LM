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
"""Conversation wrapper for LiteRT-LM."""

from __future__ import annotations

import collections.abc
import ctypes
import json
import logging
import queue
from typing import Any

from . import interfaces
from ._ffi import call_checked
from ._ffi import check_status
from ._ffi import create_checked
from ._ffi import get_checked
from ._ffi import is_context_limit_error
from ._ffi import LiteRtLmConstraintProviderType
from ._ffi import LiteRtLmConstraintType
from ._ffi import LiteRtLmError
from ._ffi import read_stream_chunk_error
from ._ffi import StatusCode
from ._ffi import STREAM_CALLBACK_TYPE
from ._messages import Contents
from ._messages import Message
from ._messages import normalize_message
from .utils import thinking_config_to_params

# The maximum number of tool-call rounds in one call to send_message or
# send_message_stream, as in the Kotlin, Swift and JS bindings.
_RECURRING_TOOL_CALL_LIMIT = 25


def _end_of_turn_message(
    finish_reason: str, executor_stats_json: str | None
) -> Message:
  """Builds the content-less message that ends a `send_message_stream` stream.

  Args:
    finish_reason: Why the turn ended (e.g. "stop" or "max_tokens").
    executor_stats_json: Optional JSON string of executor stats; if None, empty,
      or invalid JSON, `executor_stats` on the returned message is None.

  Returns:
    The message that ends the turn, without content.
  """
  executor_stats = None
  if executor_stats_json:
    try:
      executor_stats = json.loads(executor_stats_json)
    except json.JSONDecodeError:
      logging.warning("Invalid executor stats: %s", executor_stats_json)
  return Message.from_json({
      "role": "assistant",
      "finish_reason": finish_reason,
      "executor_stats": executor_stats,
  })


def _closed_error() -> LiteRtLmError:
  return LiteRtLmError(
      "Conversation is closed.", status_code=StatusCode.FAILED_PRECONDITION
  )


class Conversation(interfaces.AbstractConversation):
  """Conversation wrapper for the LiteRT-LM C API."""

  def __init__(
      self,
      lib,
      conv_ptr,
      engine=None,
      messages=None,
      tools=None,
      tools_map=None,
      tool_event_handler=None,
      automatic_tool_calling=True,
      extra_context=None,
      thinking_config=None,
      sampler_config=None,
      lora_config=None,
      max_output_tokens=None,
      chat_template=None,
      constrained_decoding_config=None,
      visual_token_budget=None,
  ):
    super().__init__(
        messages=messages,
        tools=tools,
        tool_event_handler=tool_event_handler,
        automatic_tool_calling=automatic_tool_calling,
        extra_context=extra_context,
        thinking_config=thinking_config,
        sampler_config=sampler_config,
        lora_config=lora_config,
        max_output_tokens=max_output_tokens,
        chat_template=chat_template,
    )
    self._lib = lib
    self._ptr = conv_ptr
    self._engine = engine  # Keep engine alive
    self._tools_map = tools_map or {}
    self.constrained_decoding_config = constrained_decoding_config
    # Per-image visual token budget applied to every message so images are
    # downscaled to fit the vision encoder signatures loaded by the engine. The
    # runtime rejects budgets above the engine's max_vision_tokens_per_image.
    self._visual_token_budget = visual_token_budget
    # Keep the active ctypes callback alive to prevent SIGSEGV if the C++ thread
    # calls it after the local variable is garbage collected during
    # cancellation.
    self._current_callback = None
    # Set by cancel_process() and cleared when a turn starts. Automatic tool
    # calling runs in Python between native rounds, when the native
    # conversation is idle and ignores a cancel, so the turn checks this
    # between rounds.
    self._cancel_requested = False

  def close(self):
    """Deletes the native conversation. Calling it again has no effect."""
    if hasattr(self, "_ptr") and self._ptr and self._lib:
      try:
        self._lib.litert_lm_conversation_delete(self._ptr)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      self._ptr = None

  def __del__(self):
    self.close()

  def __enter__(self) -> Conversation:
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()

  def clone(self) -> Conversation:
    """Clones the conversation, copying its state for independent use.

    Returns:
        A new Conversation instance with the same message history, KV cache
        state, and configuration.

    Raises:
        LiteRtLmError: If the conversation is closed (`FAILED_PRECONDITION`)
          or cloning fails.
    """
    if not self._ptr:
      raise _closed_error()
    cloned_ptr = create_checked(
        self._lib, "litert_lm_conversation_clone", self._ptr
    )
    return Conversation(
        self._lib,
        cloned_ptr,
        engine=self._engine,
        messages=list(self.messages),
        tools=list(self.tools),
        tools_map=dict(self._tools_map),
        tool_event_handler=self.tool_event_handler,
        automatic_tool_calling=self.automatic_tool_calling,
        extra_context=dict(self.extra_context),
        thinking_config=self.thinking_config,
        sampler_config=self.sampler_config,
        lora_config=self.lora_config,
        max_output_tokens=self.max_output_tokens,
        chat_template=self.chat_template,
        constrained_decoding_config=self.constrained_decoding_config,
        visual_token_budget=self._visual_token_budget,
    )

  def _check_cancel_requested(self) -> None:
    """Raises `CANCELLED` if cancel_process() was called during this turn.

    Checked only in rounds that return tool calls, before and after each tool:
    a cancel that arrives while the tools, `tool_event_handler` or other Python
    code run between rounds has no native call to interrupt, so the native
    conversation ignores it and stays usable. A round without tool calls
    reports exactly what the native call reported.
    """
    if self._cancel_requested:
      raise LiteRtLmError(
          "The turn was cancelled by cancel_process().",
          status_code=StatusCode.CANCELLED,
      )

  def _check_tool_call_rounds(self, tool_call_rounds: int) -> None:
    """Raises if the model asks for more tool-call rounds than allowed.

    Args:
      tool_call_rounds: The number of tool-call rounds already handled in the
        current call to send_message or send_message_stream.

    Raises:
      LiteRtLmError: If `tool_call_rounds` has reached the limit, with
        `RESOURCE_EXHAUSTED`.
    """
    if tool_call_rounds >= _RECURRING_TOOL_CALL_LIMIT:
      raise LiteRtLmError(
          f"Exceeded recurring tool call limit of {_RECURRING_TOOL_CALL_LIMIT}",
          status_code=StatusCode.RESOURCE_EXHAUSTED,
      )

  def _handle_tool_calls(
      self, response_dict: collections.abc.Mapping[str, Any]
  ) -> collections.abc.Mapping[str, Any] | None:
    if "tool_calls" not in response_dict:
      return None

    tool_content = []
    for tool_call in response_dict.get("tool_calls"):  # pyrefly: ignore[not-iterable]
      # A cancel from an earlier tool or `approve_tool_call` skips the rest.
      self._check_cancel_requested()
      if "function" not in tool_call:
        raise ValueError("Missing 'function' in tool_call")
      function = tool_call.get("function")
      name = function.get("name", "")
      args = function.get("arguments", {})

      if self.tool_event_handler:
        if not self.tool_event_handler.approve_tool_call(tool_call):
          continue
        self._check_cancel_requested()

      tool = self._tools_map.get(name)
      if not tool:
        result = f"Error: interfaces.Tool {name} not found"
      else:
        try:
          result = tool.execute(args)
        except Exception as e:  # pylint: disable=broad-exception-caught
          logging.exception("interfaces.Tool execution failed: %s", name)
          result = f"Error: {str(e)}"
        self._check_cancel_requested()

      if self.tool_event_handler:
        result = self.tool_event_handler.process_tool_response(result)  # pyrefly: ignore[bad-argument-type]

      tool_content.append({
          "type": "tool_response",
          "name": name,
          "response": result,
      })

    if not tool_content:
      return None

    return {
        "role": "tool",
        "content": tool_content,
    }

  def _resolve_response_format(
      self,
      current_message: Any,
      response_format: interfaces.ResponseFormat | None,
  ) -> interfaces.ResponseFormat | None:
    is_tool_response = (
        isinstance(current_message, collections.abc.Mapping)
        and current_message.get("role") == "tool"
    )
    if self.automatic_tool_calling and self._tools_map and not is_tool_response:
      return None
    return response_format

  def _create_optional_args(
      self,
      repetition_penalty_config: (
          interfaces.RepetitionPenaltyConfig | None
      ) = None,
      no_repeat_ngram_config: interfaces.NoRepeatNgramConfig | None = None,
      suppress_tokens_config: interfaces.SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: interfaces.ThinkingConfig | None = None,
      current_message: collections.abc.Mapping[str, Any] | None = None,
      response_format: interfaces.ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> int | None:
    """Creates a C pointer for ConversationOptionalArgs if needed."""
    if (
        repetition_penalty_config is None
        and no_repeat_ngram_config is None
        and suppress_tokens_config is None
        and max_output_tokens is None
        and thinking_config is None
        and not response_format
        and tool_choice is None
        and self._visual_token_budget is None
    ):
      return None
    optional_args_ptr = create_checked(
        self._lib, "litert_lm_conversation_optional_args_create"
    )

    try:
      if repetition_penalty_config is not None:
        rpp_ptr = create_checked(
            self._lib, "litert_lm_repetition_penalty_config_create"
        )
        try:
          if repetition_penalty_config.repetition_penalty is not None:
            call_checked(
                self._lib,
                "litert_lm_repetition_penalty_config_set_repetition_penalty",
                rpp_ptr,
                repetition_penalty_config.repetition_penalty,
            )
          if repetition_penalty_config.presence_penalty is not None:
            call_checked(
                self._lib,
                "litert_lm_repetition_penalty_config_set_presence_penalty",
                rpp_ptr,
                repetition_penalty_config.presence_penalty,
            )
          if repetition_penalty_config.frequency_penalty is not None:
            call_checked(
                self._lib,
                "litert_lm_repetition_penalty_config_set_frequency_penalty",
                rpp_ptr,
                repetition_penalty_config.frequency_penalty,
            )
          if repetition_penalty_config.window_size is not None:
            call_checked(
                self._lib,
                "litert_lm_repetition_penalty_config_set_window_size",
                rpp_ptr,
                repetition_penalty_config.window_size,
            )
          call_checked(
              self._lib,
              "litert_lm_conversation_optional_args_set_repetition_penalty_config",
              optional_args_ptr,
              rpp_ptr,
          )
        finally:
          if rpp_ptr:
            self._lib.litert_lm_repetition_penalty_config_delete(rpp_ptr)
      if no_repeat_ngram_config is not None:
        nrn_ptr = create_checked(
            self._lib, "litert_lm_no_repeat_ngram_config_create"
        )
        try:
          if no_repeat_ngram_config.no_repeat_ngram_size is not None:
            call_checked(
                self._lib,
                "litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size",
                nrn_ptr,
                no_repeat_ngram_config.no_repeat_ngram_size,
            )
          if no_repeat_ngram_config.window_size is not None:
            call_checked(
                self._lib,
                "litert_lm_no_repeat_ngram_config_set_window_size",
                nrn_ptr,
                no_repeat_ngram_config.window_size,
            )
          call_checked(
              self._lib,
              "litert_lm_conversation_optional_args_set_no_repeat_ngram_config",
              optional_args_ptr,
              nrn_ptr,
          )
        finally:
          if nrn_ptr:
            self._lib.litert_lm_no_repeat_ngram_config_delete(nrn_ptr)
      if suppress_tokens_config is not None:
        st_ptr = create_checked(
            self._lib, "litert_lm_suppress_tokens_config_create"
        )
        try:
          if suppress_tokens_config.suppress_tokens is not None:
            tokens_list = list(suppress_tokens_config.suppress_tokens)
            tokens_array = (ctypes.c_int * len(tokens_list))(*tokens_list)
            call_checked(
                self._lib,
                "litert_lm_suppress_tokens_config_set_suppress_tokens",
                st_ptr,
                tokens_array,
                len(tokens_list),
            )
          call_checked(
              self._lib,
              "litert_lm_conversation_optional_args_set_suppress_tokens_config",
              optional_args_ptr,
              st_ptr,
          )
        finally:
          if st_ptr:
            self._lib.litert_lm_suppress_tokens_config_delete(st_ptr)
      if self._visual_token_budget is not None:
        call_checked(
            self._lib,
            "litert_lm_conversation_optional_args_set_visual_token_budget",
            optional_args_ptr,
            self._visual_token_budget,
        )
      if max_output_tokens is not None:
        call_checked(
            self._lib,
            "litert_lm_conversation_optional_args_set_max_output_tokens",
            optional_args_ptr,
            max_output_tokens,
        )
      if thinking_config is not None:
        tc_ptr = thinking_config_to_params(self._lib, thinking_config)
        try:
          call_checked(
              self._lib,
              "litert_lm_conversation_optional_args_set_thinking_config",
              optional_args_ptr,
              tc_ptr,
          )
        finally:
          if tc_ptr:
            self._lib.litert_lm_thinking_config_delete(tc_ptr)
      if response_format:
        c_type = LiteRtLmConstraintType.NONE
        if response_format.type == interfaces.ResponseFormat.Type.REGEX:
          c_type = LiteRtLmConstraintType.REGEX
        elif response_format.type == interfaces.ResponseFormat.Type.JSON_OBJECT:
          c_type = LiteRtLmConstraintType.JSON_SCHEMA
        call_checked(
            self._lib,
            "litert_lm_conversation_optional_args_set_constraint",
            optional_args_ptr,
            c_type,
            response_format.schema_or_pattern,
        )
      if tool_choice is not None:
        if isinstance(tool_choice, str):
          tool_choice_json = json.dumps(tool_choice)
        elif isinstance(tool_choice, collections.abc.Mapping):
          tool_choice_json = json.dumps(dict(tool_choice))
        else:
          raise ValueError(
              f"tool_choice must be a str or Mapping, got {type(tool_choice)}"
          )
        call_checked(
            self._lib,
            "litert_lm_conversation_optional_args_set_tool_choice",
            optional_args_ptr,
            tool_choice_json,
        )
      return optional_args_ptr
    except Exception:
      self._lib.litert_lm_conversation_optional_args_delete(optional_args_ptr)
      raise

  def _delete_optional_args(self, ptr: int | None) -> None:
    """Deletes the ConversationOptionalArgs C pointer."""
    if ptr:
      self._lib.litert_lm_conversation_optional_args_delete(ptr)

  def send_message(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
      *,
      repetition_penalty_config: (
          interfaces.RepetitionPenaltyConfig | None
      ) = None,
      no_repeat_ngram_config: interfaces.NoRepeatNgramConfig | None = None,
      suppress_tokens_config: interfaces.SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: interfaces.ThinkingConfig | None = None,
      response_format: interfaces.ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> Message:
    """See base class."""
    if response_format:
      if (
          not self.constrained_decoding_config
          or not self.constrained_decoding_config.enable
          or self.constrained_decoding_config.provider
          != LiteRtLmConstraintProviderType.LL_GUIDANCE
      ):
        raise ValueError(
            "response_format cannot be used unless constrained_decoding_config"
            " with LL_GUIDANCE provider is set in create_conversation."
        )
    if not self._ptr:
      raise _closed_error()
    self._cancel_requested = False
    current_message = normalize_message(message)
    tool_call_rounds = 0

    while True:
      msg_json = json.dumps(current_message)
      ctx_json = json.dumps(getattr(self, "extra_context", {}))

      active_response_format = self._resolve_response_format(
          current_message, response_format
      )

      optional_args_ptr = self._create_optional_args(
          repetition_penalty_config=repetition_penalty_config,
          no_repeat_ngram_config=no_repeat_ngram_config,
          suppress_tokens_config=suppress_tokens_config,
          max_output_tokens=max_output_tokens,
          thinking_config=thinking_config,
          current_message=current_message,
          response_format=active_response_format,
          tool_choice=tool_choice,
      )
      try:
        resp_ptr = create_checked(
            self._lib,
            "litert_lm_conversation_send_message",
            self._ptr,
            msg_json,
            ctx_json,
            optional_args_ptr,
        )

        try:
          resp_str = get_checked(
              self._lib,
              "litert_lm_json_response_get_string",
              ctypes.c_char_p,
              resp_ptr,
          )
          response_dict = (
              json.loads(resp_str.decode("utf-8")) if resp_str else {}
          )
        finally:
          self._lib.litert_lm_json_response_delete(resp_ptr)
      finally:
        self._delete_optional_args(optional_args_ptr)

      tool_responses = None
      if self.automatic_tool_calling and "tool_calls" in response_dict:
        self._check_cancel_requested()
        self._check_tool_call_rounds(tool_call_rounds)
        tool_responses = self._handle_tool_calls(response_dict)
        # E.g. `approve_tool_call` cancelled and rejected the last tool.
        self._check_cancel_requested()
      if not tool_responses:
        # The response of the last round also tells how the turn ended.
        return Message.from_json(response_dict)

      tool_call_rounds += 1
      current_message = tool_responses
      # The tool choice only applies to the caller's message, not to the tool
      # responses sent back automatically.
      tool_choice = None

  def send_message_stream(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
      *,
      repetition_penalty_config: (
          interfaces.RepetitionPenaltyConfig | None
      ) = None,
      no_repeat_ngram_config: interfaces.NoRepeatNgramConfig | None = None,
      suppress_tokens_config: interfaces.SuppressTokensConfig | None = None,
      max_output_tokens: int | None = None,
      thinking_config: interfaces.ThinkingConfig | None = None,
      response_format: interfaces.ResponseFormat | None = None,
      tool_choice: str | collections.abc.Mapping[str, Any] | None = None,
  ) -> collections.abc.Iterator[Message]:
    """See base class."""
    if response_format:
      if (
          not self.constrained_decoding_config
          or not self.constrained_decoding_config.enable
          or self.constrained_decoding_config.provider
          != LiteRtLmConstraintProviderType.LL_GUIDANCE
      ):
        raise ValueError(
            "response_format cannot be used unless constrained_decoding_config"
            " with LL_GUIDANCE provider is set in create_conversation."
        )
    if not self._ptr:
      raise _closed_error()
    self._cancel_requested = False
    current_message = normalize_message(message)
    tool_call_rounds = 0

    while True:
      msg_json = json.dumps(current_message)
      ctx_json = json.dumps(getattr(self, "extra_context", {}))

      # A queue per round, so that the callback of an abandoned stream can't
      # leak chunks into a newer turn.
      q = queue.Queue()

      def callback(unused_data, chunk_ptr):
        # Runs on a C++ thread: report failures through the queue instead of
        # raising.
        try:
          error = read_stream_chunk_error(
              self._lib, chunk_ptr, get_fn=get_checked
          )
          if error is not None:
            q.put(error)
          else:
            chunk = get_checked(
                self._lib,
                "litert_lm_stream_chunk_get_text",
                ctypes.c_char_p,
                chunk_ptr,
            )
            is_final = get_checked(
                self._lib,
                "litert_lm_stream_chunk_is_final",
                ctypes.c_bool,
                chunk_ptr,
            )
            # Only the final chunk tells how the turn ended. Copy it now: the
            # chunk is only valid during the callback.
            finish_reason = None
            executor_stats_json = None
            if is_final:
              finish_reason = get_checked(
                  self._lib,
                  "litert_lm_stream_chunk_get_finish_reason",
                  ctypes.c_char_p,
                  chunk_ptr,
              )
              executor_stats_json = get_checked(
                  self._lib,
                  "litert_lm_stream_chunk_get_executor_stats_json",
                  ctypes.c_char_p,
                  chunk_ptr,
              )
            q.put((
                chunk.decode("utf-8") if chunk else "",
                is_final,
                finish_reason.decode("utf-8") if finish_reason else None,
                executor_stats_json.decode("utf-8")
                if executor_stats_json
                else None,
            ))
        except Exception as e:  # pylint: disable=broad-exception-caught
          q.put(e)

      c_callback = STREAM_CALLBACK_TYPE(callback)
      self._current_callback = c_callback

      active_response_format = self._resolve_response_format(
          current_message, response_format
      )

      optional_args_ptr = self._create_optional_args(
          repetition_penalty_config=repetition_penalty_config,
          no_repeat_ngram_config=no_repeat_ngram_config,
          suppress_tokens_config=suppress_tokens_config,
          max_output_tokens=max_output_tokens,
          thinking_config=thinking_config,
          current_message=current_message,
          response_format=active_response_format,
          tool_choice=tool_choice,
      )
      try:
        res = self._lib.litert_lm_conversation_send_message_stream(
            self._ptr,
            msg_json,
            ctx_json,
            optional_args_ptr,
            c_callback,
            None,
        )
        check_status(
            self._lib, "litert_lm_conversation_send_message_stream", res
        )
      finally:
        self._delete_optional_args(optional_args_ptr)

      full_response_for_tools = None
      end_of_turn = None
      has_received_chunk = False
      while True:
        item = q.get()
        if isinstance(item, Exception):
          # A full context window after some output ends the stream like its
          # end. Other errors, including CANCELLED after `cancel_process()`,
          # are raised.
          if is_context_limit_error(item):
            if not has_received_chunk:
              raise item
            break
          raise item
        chunk_str, is_final, finish_reason, executor_stats_json = item
        if chunk_str:
          has_received_chunk = True
          try:
            msg_dict = json.loads(chunk_str)
            if self.automatic_tool_calling:
              # If it's a tool call, we don't yield it yet.
              is_tool_call = "tool_calls" in msg_dict
              if not is_tool_call:
                contents = msg_dict.get("content", [])
                if not isinstance(contents, list):
                  contents = [contents]
                is_tool_call = any(
                    isinstance(c, dict) and c.get("type") == "tool_call"
                    for c in contents
                )

              if is_tool_call:
                if full_response_for_tools is None:
                  full_response_for_tools = dict(msg_dict)
                  if isinstance(
                      full_response_for_tools.get("tool_calls"), list
                  ):
                    full_response_for_tools["tool_calls"] = list(
                        full_response_for_tools["tool_calls"]
                    )
                elif isinstance(msg_dict.get("tool_calls"), list):
                  full_response_for_tools.setdefault("tool_calls", []).extend(
                      msg_dict["tool_calls"]
                  )
              else:
                yield Message.from_json(msg_dict)
            else:
              yield Message.from_json(msg_dict)
          except json.JSONDecodeError:
            yield Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": chunk_str}],
            })
        if is_final:
          if finish_reason:
            end_of_turn = _end_of_turn_message(
                finish_reason, executor_stats_json
            )
          break

      tool_responses = None
      if full_response_for_tools and "tool_calls" in full_response_for_tools:
        self._check_cancel_requested()
        self._check_tool_call_rounds(tool_call_rounds)
        tool_responses = self._handle_tool_calls(full_response_for_tools)
        # E.g. `approve_tool_call` cancelled and rejected the last tool.
        self._check_cancel_requested()
      if not tool_responses:
        # Only the last round ends the turn; the others' ends are swallowed.
        if end_of_turn is not None:
          yield end_of_turn
        break
      tool_call_rounds += 1
      current_message = tool_responses
      # The tool choice only applies to the caller's message, not to the tool
      # responses sent back automatically.
      tool_choice = None

  def render_message_to_string(
      self,
      message: str | Contents | Message | collections.abc.Mapping[str, Any],
  ) -> str:
    if not self._ptr:
      raise _closed_error()
    msg_json = normalize_message(message)
    res_str = get_checked(
        self._lib,
        "litert_lm_conversation_render_message_to_string",
        ctypes.c_char_p,
        self._ptr,
        json.dumps(msg_json),
    )
    return res_str.decode("utf-8") if res_str else ""

  def get_benchmark_info(self) -> interfaces.BenchmarkInfo:
    """See base class."""
    if not self._ptr:
      raise _closed_error()
    info_ptr = create_checked(
        self._lib, "litert_lm_conversation_get_benchmark_info", self._ptr
    )
    try:
      return interfaces.create_benchmark_info(self._lib, info_ptr)
    finally:
      self._lib.litert_lm_benchmark_info_delete(info_ptr)

  def cancel_process(self) -> None:
    self._cancel_requested = True
    if self._ptr:
      call_checked(
          self._lib, "litert_lm_conversation_cancel_process", self._ptr
      )

  @property
  def token_count(self) -> int:
    """See base class."""
    if not self._ptr:
      raise _closed_error()
    return get_checked(
        self._lib,
        "litert_lm_conversation_get_token_count",
        ctypes.c_size_t,
        self._ptr,
    )

  def get_debug_artifacts(self) -> interfaces.DebugArtifacts | None:
    """See base class."""
    return interfaces.get_debug_artifacts(
        self._lib,
        self._ptr,
        self._engine,
        "litert_lm_experimental_conversation_get_session_debug_info",
    )
