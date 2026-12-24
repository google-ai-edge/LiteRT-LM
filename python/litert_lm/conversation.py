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
import functools
import json
import logging
from typing import Any

from . import _lifecycle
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


def _read_stream_chunk(
    lib: Any, chunk_ptr: Any
) -> tuple[Exception | tuple[str, str | None, str | None], bool]:
  """Reads a chunk of `litert_lm_conversation_send_message_stream`.

  Args:
    lib: The loaded C library.
    chunk_ptr: The chunk, only valid during the stream callback.

  Returns:
    The error of the chunk, or its text, finish reason and executor stats JSON;
    and whether it is the final chunk. Errors are always final.
  """
  is_final = False
  try:
    error = read_stream_chunk_error(lib, chunk_ptr, get_fn=get_checked)
    if error is not None:
      return error, True
    is_final = bool(
        get_checked(
            lib, "litert_lm_stream_chunk_is_final", ctypes.c_bool, chunk_ptr
        )
    )
    chunk = get_checked(
        lib, "litert_lm_stream_chunk_get_text", ctypes.c_char_p, chunk_ptr
    )
    # Only the final chunk tells how the turn ended.
    finish_reason = None
    executor_stats_json = None
    if is_final:
      finish_reason = get_checked(
          lib,
          "litert_lm_stream_chunk_get_finish_reason",
          ctypes.c_char_p,
          chunk_ptr,
      )
      executor_stats_json = get_checked(
          lib,
          "litert_lm_stream_chunk_get_executor_stats_json",
          ctypes.c_char_p,
          chunk_ptr,
      )
    return (
        chunk.decode("utf-8") if chunk else "",
        finish_reason.decode("utf-8") if finish_reason else None,
        executor_stats_json.decode("utf-8") if executor_stats_json else None,
    ), is_final
  except Exception as e:  # pylint: disable=broad-exception-caught
    return e, is_final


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


class Conversation(interfaces.AbstractConversation, _lifecycle.NativeObject):
  """Conversation wrapper for the LiteRT-LM C API."""

  _kind = "Conversation"
  _cancel_fn_name = "litert_lm_conversation_cancel_process"
  _delete_fn_name = "litert_lm_conversation_delete"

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
    self._init_native_object(lib, conv_ptr, engine)
    self._tools_map = tools_map or {}
    self.constrained_decoding_config = constrained_decoding_config
    # Per-image visual token budget applied to every message so images are
    # downscaled to fit the vision encoder signatures loaded by the engine. The
    # runtime rejects budgets above the engine's max_vision_tokens_per_image.
    self._visual_token_budget = visual_token_budget
    # Set by cancel_process() and cleared when a turn starts. Automatic tool
    # calling runs in Python between native rounds, when the native
    # conversation is idle and ignores a cancel, so the turn checks this
    # between rounds.
    self._cancel_requested = False

  def close(self):
    """Deletes the native conversation. Calling it again has no effect.

    If a `send_message_stream` stream is running, it cancels it, and the native
    conversation is deleted when the stream ends.
    """
    self._close()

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
        elif response_format.type == interfaces.ResponseFormat.Type.JSON_SCHEMA:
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
      # Checked every round: the conversation can be closed or cancelled from
      # another thread or by a tool.
      if not self._ptr:
        raise _closed_error()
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
  ) -> collections.abc.Generator[Message, None, None]:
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
      # Checked every round: the conversation can be closed or cancelled from
      # another thread or by a tool.
      if not self._ptr:
        raise _closed_error()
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
        # A stream per round, so that the chunks of an abandoned stream can't
        # leak into a newer turn.
        stream = self._start_stream(
            functools.partial(_read_stream_chunk, self._lib),
            STREAM_CALLBACK_TYPE,
            functools.partial(
                self._start_native_stream, msg_json, ctx_json, optional_args_ptr
            ),
        )
      finally:
        self._delete_optional_args(optional_args_ptr)

      full_response_for_tools = None
      end_of_turn = None
      got_final_chunk = False
      has_received_chunk = False
      try:
        while True:
          item, got_final_chunk = stream.queue.get()
          if isinstance(item, Exception):
            # A full context window after some output ends the stream like its
            # end. Other errors, including CANCELLED after `cancel_process()`,
            # are raised.
            if is_context_limit_error(item):
              if not has_received_chunk:
                raise item
              break
            raise item
          chunk_str, finish_reason, executor_stats_json = item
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
                    full_response_for_tools.setdefault(
                        "tool_calls", []
                    ).extend(msg_dict["tool_calls"])
                else:
                  yield Message.from_json(msg_dict)
              else:
                yield Message.from_json(msg_dict)
            except json.JSONDecodeError:
              yield Message.from_json({
                  "role": "assistant",
                  "content": [{"type": "text", "text": chunk_str}],
              })
          if got_final_chunk:
            if finish_reason:
              end_of_turn = _end_of_turn_message(
                  finish_reason, executor_stats_json
              )
            break
      finally:
        if not got_final_chunk:
          # The iteration stopped early (e.g. the caller closed the iterator) or
          # failed: stop the native work, silently.
          self._stop_stream_early(stream)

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

  def _start_native_stream(
      self,
      msg_json: str,
      ctx_json: str,
      optional_args_ptr: int | None,
      ptr: Any,
      c_callback: Any,
  ) -> None:
    """Starts the native stream of one round of `send_message_stream`."""
    res = self._lib.litert_lm_conversation_send_message_stream(
        ptr,
        msg_json,
        ctx_json,
        optional_args_ptr,
        c_callback,
        None,
    )
    check_status(self._lib, "litert_lm_conversation_send_message_stream", res)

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

  def cancel(self) -> None:
    self._cancel_requested = True
    self._cancel_process()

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
