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

"""Tests for the status codes of the errors raised by the Python binding."""

import collections.abc
import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

import litert_lm

_StatusCode = litert_lm.StatusCode
_ffi = litert_lm._ffi  # pylint: disable=protected-access

_ANSWER = {
    "role": "assistant",
    "content": [{"type": "text", "text": "It is sunny."}],
}
_TOOL_CALL = {
    "role": "assistant",
    "tool_calls": [{"function": {"name": "my_tool", "arguments": {}}}],
}
# The error chunk that the C API sends when the context window is full.
_CONTEXT_LIMIT_CHUNK = {
    "is_final": True,
    "error": (
        "RESOURCE_EXHAUSTED: Max number of tokens reached, context window out"
        " of bounds"
    ),
    "status_code": int(_StatusCode.RESOURCE_EXHAUSTED),
}
_CANCELLED_CHUNK = {
    "is_final": True,
    "error": "CANCELLED.",
    "status_code": int(_StatusCode.CANCELLED),
}


class _FakeStreamChunks:
  """Serves the `litert_lm_stream_chunk_*` getters from dicts.

  A chunk is a dict with optional keys "text" (str or message dict), "error"
  (str), "status_code" (int) and "is_final" (bool).
  """

  def __init__(self):
    self.chunks: dict[int, collections.abc.Mapping[str, Any]] = {}

  def emit(
      self,
      chunks: collections.abc.Sequence[collections.abc.Mapping[str, Any]],
      callback,
      data,
  ) -> None:
    self.chunks.clear()
    for chunk_ptr, chunk in enumerate(chunks, start=1):
      self.chunks[chunk_ptr] = chunk
      callback(data, chunk_ptr)

  def get_checked(self, lib, name, restype, chunk_ptr):
    del lib, restype  # Unused.
    chunk = self.chunks[chunk_ptr]

    def encode(value):
      if value is None:
        return None
      return (value if isinstance(value, str) else json.dumps(value)).encode()

    match name:
      case "litert_lm_stream_chunk_get_error":
        return encode(chunk.get("error"))
      case "litert_lm_stream_chunk_get_status_code":
        return chunk.get("status_code", int(_StatusCode.OK))
      case "litert_lm_stream_chunk_get_text":
        return encode(chunk.get("text"))
      case "litert_lm_stream_chunk_is_final":
        return chunk.get("is_final", False)
      case (
          "litert_lm_stream_chunk_get_finish_reason"
          | "litert_lm_stream_chunk_get_executor_stats_json"
      ):
        return None
      case _:
        raise ValueError(f"Unexpected call to {name}")


class StatusCodeTest(absltest.TestCase):

  def test_values_match_the_c_api_and_absl(self):
    self.assertEqual(
        {code.name: code.value for code in _StatusCode},
        {
            "OK": 0,
            "CANCELLED": 1,
            "UNKNOWN": 2,
            "INVALID_ARGUMENT": 3,
            "DEADLINE_EXCEEDED": 4,
            "NOT_FOUND": 5,
            "ALREADY_EXISTS": 6,
            "PERMISSION_DENIED": 7,
            "RESOURCE_EXHAUSTED": 8,
            "FAILED_PRECONDITION": 9,
            "ABORTED": 10,
            "OUT_OF_RANGE": 11,
            "UNIMPLEMENTED": 12,
            "INTERNAL": 13,
            "UNAVAILABLE": 14,
            "DATA_LOSS": 15,
            "UNAUTHENTICATED": 16,
        },
    )

  def test_error_is_a_runtime_error_with_a_status_code(self):
    error = litert_lm.LiteRtLmError("boom", status_code=_StatusCode.ABORTED)

    self.assertIsInstance(error, RuntimeError)
    self.assertEqual(error.status_code, _StatusCode.ABORTED)
    self.assertEqual(str(error), "boom")

  def test_create_checked_null_handle_is_internal(self):
    lib = mock.MagicMock()
    lib.litert_lm_engine_create.return_value = int(_StatusCode.OK)

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError,
        "litert_lm_engine_create returned a null handle",
    ) as cm:
      _ffi.create_checked(lib, "litert_lm_engine_create")

    self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

  def test_is_context_limit_error(self):
    is_context_limit_error = _ffi.is_context_limit_error
    self.assertTrue(
        is_context_limit_error(
            litert_lm.LiteRtLmError(
                "Max number of tokens reached.",
                status_code=_StatusCode.RESOURCE_EXHAUSTED,
            )
        )
    )
    # Other RESOURCE_EXHAUSTED errors, e.g. out of memory.
    self.assertFalse(
        is_context_limit_error(
            litert_lm.LiteRtLmError(
                "Out of memory.", status_code=_StatusCode.RESOURCE_EXHAUSTED
            )
        )
    )
    # The code decides, not only the message.
    self.assertFalse(
        is_context_limit_error(
            litert_lm.LiteRtLmError(
                "Max number of tokens reached.",
                status_code=_StatusCode.INTERNAL,
            )
        )
    )
    self.assertFalse(
        is_context_limit_error(RuntimeError("Max number of tokens reached."))
    )


class ConversationErrorsTest(parameterized.TestCase):
  """Checks the errors of a conversation against a fake C API."""

  def setUp(self):
    super().setUp()
    self.mock_tool = mock.create_autospec(litert_lm.Tool, instance=True)
    self.mock_tool.execute.return_value = "sunny"
    self.conv = litert_lm.conversation.Conversation(
        lib=mock.MagicMock(),
        conv_ptr=1,
        tools_map={"my_tool": self.mock_tool},
    )
    self.conv._lib.litert_lm_conversation_cancel_process.return_value = int(
        _StatusCode.OK
    )
    self.enter_context(
        mock.patch.object(self.conv, "_create_optional_args", return_value=None)
    )

  def _fake_send_message(
      self,
      responses: collections.abc.Sequence[collections.abc.Mapping[str, Any]],
  ) -> mock.MagicMock:
    """Makes each round of `send_message` return the next response.

    Args:
      responses: The responses of the rounds, in order.

    Returns:
      The mock of `create_checked`, which is called once per round.
    """
    remaining_responses = iter(responses)
    next_response = {}

    def create_checked(lib, name, *args):
      del lib, args  # Unused.
      self.assertEqual(name, "litert_lm_conversation_send_message")
      next_response["json"] = json.dumps(next(remaining_responses)).encode()
      return 1

    self.enter_context(
        mock.patch.object(
            litert_lm.conversation,
            "get_checked",
            side_effect=lambda *_: next_response["json"],
        )
    )
    return self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "create_checked", side_effect=create_checked
        )
    )

  def _cancel_during_the_tools(self) -> None:
    def execute(args):
      del args  # Unused.
      self.conv.cancel_process()
      return "sunny"

    self.mock_tool.execute.side_effect = execute

  def _fake_send_message_stream(
      self,
      turns: collections.abc.Sequence[
          collections.abc.Sequence[collections.abc.Mapping[str, Any]]
      ],
  ) -> None:
    """Makes each round of `send_message_stream` stream the next turn."""
    remaining_turns = iter(turns)
    fake_chunks = _FakeStreamChunks()

    def send_message_stream(conv_ptr, message, context, args, callback, data):
      del conv_ptr, message, context, args  # Unused.
      fake_chunks.emit(next(remaining_turns), callback, data)
      return int(_StatusCode.OK)

    self.conv._lib.litert_lm_conversation_send_message_stream.side_effect = (
        send_message_stream
    )
    for module in (litert_lm.conversation, _ffi):
      self.enter_context(
          mock.patch.object(
              module, "get_checked", side_effect=fake_chunks.get_checked
          )
      )
    # Calls the callback directly instead of through ctypes.
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation,
            "STREAM_CALLBACK_TYPE",
            side_effect=lambda callback: callback,
        )
    )

  @parameterized.named_parameters(
      ("send_message", lambda conv: conv.send_message("Hi")),
      (
          "send_message_stream",
          lambda conv: next(conv.send_message_stream("Hi")),
      ),
      ("clone", lambda conv: conv.clone()),
      ("get_benchmark_info", lambda conv: conv.get_benchmark_info()),
      ("token_count", lambda conv: conv.token_count),
      (
          "render_message_to_string",
          lambda conv: conv.render_message_to_string("Hi"),
      ),
  )
  def test_closed_is_failed_precondition(self, use):
    self.conv.close()

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "^Conversation is closed.$"
    ) as cm:
      use(self.conv)

    self.assertEqual(cm.exception.status_code, _StatusCode.FAILED_PRECONDITION)

  def test_stream_error_chunk_keeps_the_native_code(self):
    self._fake_send_message_stream([[
        {"text": _ANSWER},
        {
            "is_final": True,
            "error": "RESOURCE_EXHAUSTED: Out of memory.",
            "status_code": int(_StatusCode.RESOURCE_EXHAUSTED),
        },
    ]])
    stream = self.conv.send_message_stream("Hi")

    self.assertEqual(next(stream).to_json(), _ANSWER)
    with self.assertRaisesRegex(litert_lm.LiteRtLmError, "Out of memory") as cm:
      next(stream)
    self.assertEqual(cm.exception.status_code, _StatusCode.RESOURCE_EXHAUSTED)

  def test_stream_error_is_found_by_code_not_by_text(self):
    # An error whose message mentions CANCELLED isn't a cancellation.
    self._fake_send_message_stream([[{
        "is_final": True,
        "error": "INTERNAL: dependent task CANCELLED",
        "status_code": int(_StatusCode.INTERNAL),
    }]])

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      list(self.conv.send_message_stream("Hi"))

    self.assertEqual(cm.exception.status_code, _StatusCode.INTERNAL)

  def test_stream_ends_without_error_when_context_window_is_full(self):
    self._fake_send_message_stream([[{"text": _ANSWER}, _CONTEXT_LIMIT_CHUNK]])

    responses = list(self.conv.send_message_stream("Hi"))

    self.assertEqual([r.to_json() for r in responses], [_ANSWER])

  def test_stream_cancel_is_cancelled_error(self):
    self._fake_send_message_stream([[{"text": _ANSWER}, _CANCELLED_CHUNK]])
    stream = self.conv.send_message_stream("Hi")

    self.assertEqual(next(stream).to_json(), _ANSWER)
    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      next(stream)
    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)

  def test_stream_stopped_by_the_caller_ends_without_error(self):
    self._fake_send_message_stream([[{"text": _ANSWER}, _CANCELLED_CHUNK]])
    responses = []

    for response in self.conv.send_message_stream("Hi"):
      responses.append(response)
      break

    self.assertEqual([r.to_json() for r in responses], [_ANSWER])

  def test_cancel_as_a_turn_without_tool_calls_ends_keeps_its_result(self):
    # The native call completed before the cancel reached it, so the native
    # conversation ignored the cancel.
    create_checked = self._fake_send_message([_ANSWER, _ANSWER])
    original = create_checked.side_effect

    def send_then_cancel(*args):
      result = original(*args)
      if create_checked.call_count == 1:
        self.conv.cancel_process()
      return result

    create_checked.side_effect = send_then_cancel

    self.assertEqual(self.conv.send_message("Hi").to_json(), _ANSWER)
    self.assertEqual(self.conv.send_message("Again").to_json(), _ANSWER)

  def test_stream_cancel_as_a_turn_without_tool_calls_ends_keeps_its_result(
      self,
  ):
    self._fake_send_message_stream([
        [{"text": _ANSWER}, {"is_final": True}],
        [{"text": _ANSWER}, {"is_final": True}],
    ])
    lib = self.conv._lib
    send_message_stream = lib.litert_lm_conversation_send_message_stream
    original = send_message_stream.side_effect

    def send_then_cancel(*args):
      result = original(*args)
      if send_message_stream.call_count == 1:
        self.conv.cancel_process()
      return result

    send_message_stream.side_effect = send_then_cancel

    responses = list(self.conv.send_message_stream("Hi"))

    self.assertEqual([r.to_json() for r in responses], [_ANSWER])
    responses = list(self.conv.send_message_stream("Again"))
    self.assertEqual([r.to_json() for r in responses], [_ANSWER])

  def test_send_message_cancelled_between_tool_call_rounds(self):
    create_checked = self._fake_send_message([_TOOL_CALL, _ANSWER, _ANSWER])
    self._cancel_during_the_tools()

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "cancelled by cancel_process"
    ) as cm:
      self.conv.send_message("What's the weather?")

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    # The tool responses aren't sent back.
    self.assertEqual(create_checked.call_count, 1)
    # Nothing native was interrupted, so the next turn runs.
    self.assertEqual(self.conv.send_message("Hi").to_json(), _ANSWER)

  def test_stream_cancelled_between_tool_call_rounds(self):
    self._fake_send_message_stream([
        [{"text": _TOOL_CALL}, {"is_final": True}],
        [{"text": _ANSWER}, {"is_final": True}],
    ])
    self._cancel_during_the_tools()

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      list(self.conv.send_message_stream("What's the weather?"))

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    lib = self.conv._lib
    lib.litert_lm_conversation_send_message_stream.assert_called_once()

  def test_cancel_while_tools_are_rejected_is_cancelled(self):
    handler = mock.create_autospec(litert_lm.ToolEventHandler, instance=True)

    def approve_tool_call(tool_call):
      del tool_call  # Unused.
      self.conv.cancel_process()
      return False

    handler.approve_tool_call.side_effect = approve_tool_call
    self.conv.tool_event_handler = handler
    self._fake_send_message([_TOOL_CALL])

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      self.conv.send_message("What's the weather?")

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    self.mock_tool.execute.assert_not_called()

  def test_cancel_from_a_tool_skips_the_rest_of_the_batch(self):
    other_tool = mock.create_autospec(litert_lm.Tool, instance=True)
    self.conv._tools_map["other_tool"] = other_tool
    self._fake_send_message([{
        "role": "assistant",
        "tool_calls": [
            {"function": {"name": "my_tool", "arguments": {}}},
            {"function": {"name": "other_tool", "arguments": {}}},
        ],
    }])
    self._cancel_during_the_tools()

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      self.conv.send_message("What's the weather?")

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    self.mock_tool.execute.assert_called_once()
    other_tool.execute.assert_not_called()

  def test_cancel_during_tool_execution_skips_process_tool_response(self):
    handler = mock.create_autospec(litert_lm.ToolEventHandler, instance=True)
    handler.approve_tool_call.return_value = True
    self.conv.tool_event_handler = handler
    self._fake_send_message([_TOOL_CALL])
    self._cancel_during_the_tools()

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      self.conv.send_message("What's the weather?")

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    handler.process_tool_response.assert_not_called()

  def test_cancel_in_the_last_tool_call_round_is_cancelled_not_the_limit(self):
    create_checked = self._fake_send_message([_TOOL_CALL] * 26)
    original = create_checked.side_effect

    def cancel_in_round_26(*args):
      result = original(*args)
      if create_checked.call_count == 26:
        self.conv.cancel_process()
      return result

    create_checked.side_effect = cancel_in_round_26

    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      self.conv.send_message("What's the weather?")

    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)
    self.assertEqual(self.mock_tool.execute.call_count, 25)

  def test_stream_tool_call_round_limit_is_resource_exhausted(self):
    self._fake_send_message_stream(
        [[{"text": _TOOL_CALL}, {"is_final": True}]] * 26
    )

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "^Exceeded recurring tool call limit of 25$"
    ) as cm:
      list(self.conv.send_message_stream("What's the weather?"))

    self.assertEqual(cm.exception.status_code, _StatusCode.RESOURCE_EXHAUSTED)


class SessionErrorsTest(parameterized.TestCase):
  """Checks the errors of a session against a fake C API."""

  def setUp(self):
    super().setUp()
    self.session = litert_lm.Session(mock.MagicMock(), session_ptr=1)

  def _fake_run_decode_stream(
      self, chunks: collections.abc.Sequence[collections.abc.Mapping[str, Any]]
  ) -> None:
    fake_chunks = _FakeStreamChunks()

    def run_decode_async(session_ptr, callback, data):
      del session_ptr  # Unused.
      fake_chunks.emit(chunks, callback, data)
      return int(_StatusCode.OK)

    self.session._lib.litert_lm_session_run_decode_async.side_effect = (
        run_decode_async
    )
    for module in (litert_lm.session, _ffi):
      self.enter_context(
          mock.patch.object(
              module, "get_checked", side_effect=fake_chunks.get_checked
          )
      )
    self.enter_context(
        mock.patch.object(
            litert_lm.session,
            "STREAM_CALLBACK_TYPE",
            side_effect=lambda callback: callback,
        )
    )

  @parameterized.named_parameters(
      ("run_prefill", lambda session: session.run_prefill(["Hi"])),
      ("run_decode", lambda session: session.run_decode()),
      ("run_decode_stream", lambda session: list(session.run_decode_stream())),
      ("run_text_scoring", lambda session: session.run_text_scoring(["Hi"])),
      ("clone", lambda session: session.clone()),
      ("get_benchmark_info", lambda session: session.get_benchmark_info()),
  )
  def test_closed_is_failed_precondition(self, use):
    self.session.close()

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "^Session is closed.$"
    ) as cm:
      use(self.session)

    self.assertEqual(cm.exception.status_code, _StatusCode.FAILED_PRECONDITION)
    self.session._lib.litert_lm_session_run_prefill.assert_not_called()

  def test_stream_error_chunk_keeps_the_native_code(self):
    self._fake_run_decode_stream([
        {"text": "Hello"},
        {
            "is_final": True,
            "error": "DATA_LOSS: corrupted",
            "status_code": int(_StatusCode.DATA_LOSS),
        },
    ])
    stream = self.session.run_decode_stream()

    self.assertEqual(next(stream).texts, ["Hello"])
    with self.assertRaisesRegex(litert_lm.LiteRtLmError, "corrupted") as cm:
      next(stream)
    self.assertEqual(cm.exception.status_code, _StatusCode.DATA_LOSS)

  def test_stream_ends_without_error_when_context_window_is_full(self):
    self._fake_run_decode_stream([
        {"text": "Hello"},
        {
            "is_final": True,
            "error": "Max number of tokens reached.",
            "status_code": int(_StatusCode.RESOURCE_EXHAUSTED),
        },
    ])

    responses = list(self.session.run_decode_stream())

    self.assertEqual([r.texts for r in responses], [["Hello"]])

  def test_stream_cancel_is_cancelled_error(self):
    self._fake_run_decode_stream([{"text": "Hello"}, _CANCELLED_CHUNK])
    stream = self.session.run_decode_stream()

    self.assertEqual(next(stream).texts, ["Hello"])
    with self.assertRaises(litert_lm.LiteRtLmError) as cm:
      next(stream)
    self.assertEqual(cm.exception.status_code, _StatusCode.CANCELLED)

  def test_stream_stopped_by_the_caller_ends_without_error(self):
    self._fake_run_decode_stream([{"text": "Hello"}, _CANCELLED_CHUNK])
    responses = []

    for response in self.session.run_decode_stream():
      responses.append(response)
      break

    self.assertEqual([r.texts for r in responses], [["Hello"]])


if __name__ == "__main__":
  absltest.main()
