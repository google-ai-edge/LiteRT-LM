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

"""OpenAI API compatible HTTP request handler for LiteRT-LM.

References:
* Responses API:
https://developers.openai.com/api/reference/resources/responses/methods/create
* Chat Completions API:
https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
"""

from __future__ import annotations

import http.server
import json
import traceback
from typing import Any

import click

import litert_lm
from litert_lm_cli.commands.serve import openai_chat_completions
from litert_lm_cli.commands.serve import openai_common
from litert_lm_cli.commands.serve import openai_embeddings
from litert_lm_cli.commands.serve import openai_models
from litert_lm_cli.commands.serve import openai_responses
from litert_lm_cli.commands.serve import util

# Re-export common helper functions for backwards compatibility with callers and
# tests.
_build_name_by_tool_call_id_map = openai_common.build_name_by_tool_call_id_map
_compute_token_usage = openai_common.compute_token_usage
_embedding_to_base64 = openai_embeddings.embedding_to_base64
_l2_normalize = openai_embeddings.l2_normalize
_normalize_embedding_input = openai_embeddings.normalize_embedding_input
_parse_model_parameter = openai_common.parse_model_parameter
_parse_response_format = openai_common.parse_response_format
_parse_sampler_config = openai_chat_completions.parse_sampler_config
_parse_thinking_config = openai_common.parse_thinking_config
_translate_openai_message = openai_common.translate_openai_message


class OpenAIHandler(util.CORSRequestHandler):
  """Handler for OpenAI API requests.

  Responses API:
  https://developers.openai.com/api/reference/resources/responses/methods/create

  Chat Completions API:
  https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create

  Attributes:
    _headers_sent: Boolean flag tracking if HTTP response status headers have
      already been transmitted.
  """

  def __init__(
      self,
      request: Any,
      client_address: Any,
      server: http.server.HTTPServer,
  ):
    """Pre-assigns internal routing state flags before standard lifecycle execution."""
    self._headers_sent = False
    super().__init__(request, client_address, server)

  @property
  def headers_sent(self) -> bool:
    """Returns whether HTTP response headers have already been sent."""
    return self._headers_sent

  @headers_sent.setter
  def headers_sent(self, value: bool) -> None:
    """Sets whether HTTP response headers have already been sent."""
    self._headers_sent = value

  def send_error(
      self,
      code: int,
      message: str | None = None,
      explain: str | None = None,
      *,
      error_type: str | None = None,
      param: str | None = None,
      error_code: str | None = None,
  ) -> None:
    """Sends an OpenAI API compatible JSON error response.

    The body is `{"error": {"message", "type", "param", "code"}}`, which OpenAI
    client libraries parse, instead of the default HTML error page.

    Args:
      code: The HTTP status code.
      message: Optional short error message. If None, the standard HTTP reason
        phrase for `code` is used.
      explain: Optional detailed error message for the JSON body. If None,
        defaults to `message`.
      error_type: Optional OpenAI error type. If None, it is derived from `code`
        (e.g. "invalid_request_error" for 4xx, "server_error" for 5xx).
      param: Optional name of the request parameter that caused the error.
      error_code: Optional machine-readable error code.
    """
    short_message, _ = self.responses.get(code, ("Error", ""))
    if message is None:
      message = short_message
    if explain is None:
      explain = message
    reason = util.sanitize_reason_phrase(message)
    if error_type is None:
      if code in (401, 403):
        error_type = "authentication_error"
      elif code == 404:
        error_type = "not_found_error"
      elif code >= 500:
        error_type = "server_error"
      else:
        error_type = "invalid_request_error"

    self.log_error("code %d, message %s", code, reason)
    self.send_response(code, reason)
    self.send_header("Connection", "close")
    body = b""
    if code >= 200 and code not in (204, 205, 304):
      body = (
          openai_common.dump_json({
              "error": {
                  "message": explain.strip(),
                  "type": error_type,
                  "param": param,
                  "code": error_code,
              }
          })
          + "\n"
      ).encode("utf-8")
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self._headers_sent = True
    if self.command != "HEAD" and body:
      self.wfile.write(body)

  def _stream_response(
      self,
      conv: litert_lm.Conversation,
      prompt: str | dict[str, Any],
      formatter: openai_common.OpenAIStreamFormatter,
      *,
      max_completion_tokens: int | None = None,
      include_usage: bool = False,
      response_format: litert_lm.ResponseFormat | None = None,
      tool_choice: str | dict[str, Any] | None = None,
      repetition_penalty_config: (
          litert_lm.RepetitionPenaltyConfig | None
      ) = None,
  ) -> dict[str, Any] | None:
    """Streams server-sent events using the provided formatter.

    Args:
      conv: The active LiteRT-LM conversation session.
      prompt: The input prompt payload (string or dictionary).
      formatter: The protocol-specific stream formatter.
      max_completion_tokens: The maximum number of tokens to generate.
      include_usage: Whether to emit a token usage chunk right before [DONE].
      response_format: Optional response format for constrained decoding.
      tool_choice: Optional OpenAI `tool_choice` for this request.
      repetition_penalty_config: Optional repetition penalty configuration.

    Returns:
      The accumulated LiteRT-LM assistant message dictionary on success, or None
      if an error occurred during streaming.
    """
    def _ensure_stream_started() -> None:
      if not self._headers_sent:
        self._headers_sent = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(formatter.format_initial())
        self.wfile.flush()

    try:
      text_parts: list[str] = []
      all_tool_calls: list[dict[str, Any]] = []
      has_tool_calls = False
      reasoning_tokens = 0
      litert_finish_reason = None
      for chunk in conv.send_message_stream(
          prompt,
          repetition_penalty_config=repetition_penalty_config,
          max_output_tokens=max_completion_tokens,
          response_format=response_format,
          tool_choice=tool_choice,
      ):
        _ensure_stream_started()
        if chunk.finish_reason is not None:
          # The content-less message that ends the turn.
          litert_finish_reason = chunk.finish_reason
          continue
        if chunk.channels:
          reasoning_tokens += 1
        text_output = "".join(
            content.text
            for content in chunk.contents
            if isinstance(content, litert_lm.Content.Text)
        )
        if text_output:
          text_parts.append(text_output)
          self.wfile.write(formatter.format_delta(text_output))
          self.wfile.flush()

        if chunk.tool_calls:
          has_tool_calls = True
          all_tool_calls.extend(tc.to_json() for tc in chunk.tool_calls)
          if hasattr(formatter, "format_tool_call_delta"):
            self.wfile.write(
                formatter.format_tool_call_delta(
                    [tc.to_json() for tc in chunk.tool_calls]
                )
            )
            self.wfile.flush()

      _ensure_stream_started()
      usage_dict = None
      if include_usage or max_completion_tokens is not None:
        usage_dict = openai_common.compute_token_usage(
            conv, reasoning_tokens=reasoning_tokens
        )
      finish_reason = openai_common.openai_finish_reason(
          has_tool_calls=has_tool_calls,
          litert_finish_reason=litert_finish_reason,
          completion_tokens=(
              usage_dict.get("completion_tokens")
              if usage_dict is not None
              else None
          ),
          max_output_tokens=max_completion_tokens,
      )
      self.wfile.write(formatter.format_complete(finish_reason=finish_reason))
      self.wfile.flush()
      if (
          include_usage
          and usage_dict is not None
          and hasattr(formatter, "format_usage")
      ):
        self.wfile.write(formatter.format_usage(usage_dict))
        self.wfile.flush()
      self.wfile.write(formatter.format_final())
      self.wfile.flush()

      full_text_output = "".join(text_parts)
      if all_tool_calls:
        return {
            "role": "assistant",
            "tool_calls": all_tool_calls,
            **({"content": full_text_output} if full_text_output else {}),
        }
      return {"role": "assistant", "content": full_text_output or None}
    except ConnectionError:
      click.echo(
          click.style(
              "Client disconnected during streaming; cancelling generation.",
              fg="yellow",
          )
      )
      conv.cancel_process()
      return None
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not self._headers_sent:
        conv.cancel_process()
        raise
      click.echo(
          click.style(
              f"Error during streaming with prompt {prompt!r}: {e!r}\n"
              f"{traceback.format_exc()}",
              fg="red",
          )
      )
      conv.cancel_process()
      try:
        self.wfile.write(formatter.format_error(e))
        self.wfile.flush()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      return None

  def stream_response(
      self,
      conv: litert_lm.Conversation,
      prompt: str | dict[str, Any],
      formatter: openai_common.OpenAIStreamFormatter,
      *,
      max_completion_tokens: int | None = None,
      include_usage: bool = False,
      response_format: litert_lm.ResponseFormat | None = None,
      tool_choice: str | dict[str, Any] | None = None,
      repetition_penalty_config: (
          litert_lm.RepetitionPenaltyConfig | None
      ) = None,
  ) -> dict[str, Any] | None:
    """Streams server-sent events using the provided formatter."""
    return self._stream_response(
        conv,
        prompt,
        formatter,
        max_completion_tokens=max_completion_tokens,
        include_usage=include_usage,
        response_format=response_format,
        tool_choice=tool_choice,
        repetition_penalty_config=repetition_penalty_config,
    )

  def do_GET(self) -> None:  # pylint: disable=invalid-name
    """Handles GET requests for OpenAI API compatible endpoints."""
    path_without_query, *_ = self.path.split("?", 1)
    if path_without_query == "/v1/models":
      openai_models.handle_get_models(self)
    else:
      self.send_error(404, "Not Found")

  def _get_post_data(self) -> dict[str, Any] | None:
    """Extracts and parses the JSON payload safely."""
    try:
      content_length = int(self.headers.get("Content-Length", 0))
      raw_data = self.rfile.read(content_length)
      return json.loads(raw_data.decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
      return None

  def _parse_request_body(self) -> dict[str, Any] | None:
    """Parses the request body as JSON, sending a 400 error if invalid."""
    body = self._get_post_data()
    if body is None:
      self.send_error(400, "Invalid JSON")
      return None
    return body

  def parse_request_body(self) -> dict[str, Any] | None:
    """Parses the request body as JSON, sending a 400 error if invalid."""
    return self._parse_request_body()

  def _get_engine(
      self,
      model_id: str,
      translated_messages: list[dict[str, Any]] | None = None,
      prompt: Any = None,
      backend: str | None = None,
      max_num_tokens: int | None = None,
  ) -> litert_lm.Engine | None:
    """Retrieves or initializes the engine for the given model ID.

    Args:
      model_id: The model identifier string.
      translated_messages: Optional list of already translated messages.
      prompt: Optional prompt payload.
      backend: Optional requested backend override.
      max_num_tokens: Optional requested max_num_tokens override.

    Returns:
      The LiteRT-LM Engine instance, or None if initialization failed.
    """
    del translated_messages, prompt
    try:
      assert isinstance(self.server, util.LiteRTLMServer)
      return util.get_or_initialize_server_engine(
          self.server,
          model_id=model_id,
          backend=backend,
          max_num_tokens=max_num_tokens,
      )
    except FileNotFoundError as e:
      self.send_error(404, "".join(traceback.format_exception_only(e)))
      return None
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.send_error(500, f"Failed to load engine: {e!r}")
      return None

  def get_engine(
      self,
      model_id: str,
      translated_messages: list[dict[str, Any]] | None = None,
      prompt: Any = None,
      backend: str | None = None,
      max_num_tokens: int | None = None,
  ) -> litert_lm.Engine | None:
    """Retrieves or initializes the engine for the given model ID."""
    return self._get_engine(
        model_id,
        translated_messages=translated_messages,
        prompt=prompt,
        backend=backend,
        max_num_tokens=max_num_tokens,
    )

  def _get_embedding_engine(
      self,
      model_id: str,
      backend: str | None = None,
      max_num_tokens: int | None = None,
  ) -> litert_lm.EmbeddingEngine | None:
    """Retrieves or initializes the embedding engine for the given model ID.

    Args:
      model_id: The model identifier string.
      backend: Optional requested backend override.
      max_num_tokens: Optional requested max_num_tokens override.

    Returns:
      The LiteRT-LM EmbeddingEngine instance, or None if initialization failed.
    """
    try:
      assert isinstance(self.server, util.LiteRTLMServer)
      return util.get_or_initialize_server_embedding_engine(
          self.server,
          model_id=model_id,
          backend=backend,
          max_num_tokens=max_num_tokens,
      )
    except FileNotFoundError as e:
      self.send_error(404, "".join(traceback.format_exception_only(e)))
      return None
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.send_error(500, f"Failed to load embedding engine: {e!r}")
      return None

  def get_embedding_engine(
      self,
      model_id: str,
      backend: str | None = None,
      max_num_tokens: int | None = None,
  ) -> litert_lm.EmbeddingEngine | None:
    """Retrieves or initializes the embedding engine for the given model ID.

    Args:
      model_id: The model identifier string.
      backend: Optional requested backend override.
      max_num_tokens: Optional requested max_num_tokens override.

    Returns:
      The LiteRT-LM EmbeddingEngine instance, or None if initialization failed.
    """
    return self._get_embedding_engine(
        model_id, backend=backend, max_num_tokens=max_num_tokens
    )

  def _handle_inference_error(
      self, e: Exception, model_id: str, prompt: Any
  ) -> None:
    """Handles inference errors by logging and sending an HTTP error.

    Args:
      e: The caught exception.
      model_id: The model identifier.
      prompt: The prompt payload.
    """
    click.echo(
        click.style(
            f"Error during inference for model {model_id!r} with prompt "
            f"{prompt!r}: {e!r}\n{traceback.format_exc()}",
            fg="red",
        )
    )
    if not self.wfile.closed and not self._headers_sent:
      # Map runtime INVALID_ARGUMENT and RESOURCE_EXHAUSTED errors to HTTP 400,
      # since they are mostly caused by the request (e.g. a prompt exceeding
      # the context window) and the OpenAI SDK treats HTTP 500 as a transient
      # server failure and retries it. This is a heuristic: the runtime also
      # reports some internal precondition or memory failures with these codes,
      # so the full traceback is logged above.
      is_client_error = isinstance(
          e, litert_lm.LiteRtLmError
      ) and e.status_code in (
          litert_lm.StatusCode.INVALID_ARGUMENT,
          litert_lm.StatusCode.RESOURCE_EXHAUSTED,
      )
      is_context_overflow = openai_common.is_context_length_exceeded_error(e)
      code = 400 if (is_client_error or is_context_overflow) else 500
      error_code = "context_length_exceeded" if is_context_overflow else None
      try:
        self.send_error(
            code,
            "".join(traceback.format_exception_only(e)),
            error_code=error_code,
        )
      except BrokenPipeError:
        pass

  def handle_inference_error(
      self, e: Exception, model_id: str, prompt: Any
  ) -> None:
    """Handles inference errors by logging and sending an HTTP error."""
    self._handle_inference_error(e, model_id, prompt)

  def do_POST(self) -> None:  # pylint: disable=invalid-name
    """Handles POST requests for OpenAI API compatible endpoints."""
    path_without_query, *_ = self.path.split("?", 1)

    router = {
        "/v1/chat/completions": (
            lambda: openai_chat_completions.handle_post_chat_completions(self)
        ),
        "/v1/responses": lambda: openai_responses.handle_post_responses(self),
        "/v1/embeddings": lambda: openai_embeddings.handle_post_embeddings(
            self
        ),
    }

    if path_without_query in router:
      router[path_without_query]()
    else:
      self.send_error(404, "Not Found")
