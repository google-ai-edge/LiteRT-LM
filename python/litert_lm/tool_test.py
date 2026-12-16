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

from collections.abc import Sequence
import json
import os
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

import litert_lm


# Helper functions for parameterized tests
def multiply(a: int, b: int) -> int:
  """Multiplies two integers.

  Args:
      a: The first integer.
      b: The second integer.

  Returns:
      The product of a and b.
  """
  return a * b


def greet(name: str, greeting: str = "Hello") -> str:
  """Greets a person."""
  return f"{greeting}, {name}!"


def get_weather(location: str):
  """Gets weather for a location.

  Args:
      location (str): The name of the city.

  Returns:
      A string describing the weather.
  """
  return f"Weather in {location} is sunny."


class ToolTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="basic_function",
          func=multiply,
          expected_desc={
              "type": "function",
              "function": {
                  "name": "multiply",
                  "description": "Multiplies two integers.",
                  "parameters": {
                      "type": "object",
                      "properties": {
                          "a": {
                              "type": "integer",
                              "description": "The first integer.",
                          },
                          "b": {
                              "type": "integer",
                              "description": "The second integer.",
                          },
                      },
                      "required": ["a", "b"],
                  },
              },
          },
          execute_cases=[({"a": 2, "b": 3}, 6)],
      ),
      dict(
          testcase_name="function_with_defaults",
          func=greet,
          expected_name="greet",
          expected_required=["name"],
          execute_cases=[
              ({"name": "Alice"}, "Hello, Alice!"),
              ({"name": "Bob", "greeting": "Hi"}, "Hi, Bob!"),
          ],
      ),
      dict(
          testcase_name="type_hints_in_docstring",
          func=get_weather,
          expected_properties={
              "location": {
                  "type": "string",
                  "description": "The name of the city.",
              }
          },
          execute_cases=[
              ({"location": "London"}, "Weather in London is sunny.")
          ],
      ),
  )
  def test_tool_from_function_cases(
      self,
      func,
      execute_cases,
      expected_desc=None,
      expected_name=None,
      expected_required=None,
      expected_properties=None,
  ):
    tool = litert_lm.tool_from_function(func)
    self.assertIsInstance(tool, litert_lm.Tool)
    desc = tool.get_tool_description()

    if expected_desc is not None:
      self.assertEqual(desc, expected_desc)
    if expected_name is not None:
      self.assertEqual(desc["function"]["name"], expected_name)
    if expected_required is not None:
      self.assertEqual(
          desc["function"]["parameters"]["required"], expected_required
      )
    if expected_properties is not None:
      self.assertEqual(
          desc["function"]["parameters"]["properties"], expected_properties
      )

    for args, expected_result in execute_cases:
      result = tool.execute(args)
      self.assertEqual(result, expected_result)

  @parameterized.named_parameters(
      ("list", list),
      ("sequence", Sequence),
  )
  def test_tool_from_function_array(self, type_hint):

    def product(numbers: type_hint[float]) -> float:
      """Calculates the product of a list of numbers.

      Args:
          numbers: List of numbers to multiply.

      Returns:
          The product of the numbers.
      """
      res = 1.0
      for n in numbers:
        res *= n
      return res

    tool = litert_lm.tool_from_function(product)
    desc = tool.get_tool_description()

    self.assertEqual(desc["function"]["name"], "product")
    expected_properties = {
        "numbers": {
            "type": "array",
            "items": {"type": "number"},
            "description": "List of numbers to multiply.",
        }
    }
    self.assertEqual(
        desc["function"]["parameters"]["properties"], expected_properties
    )
    self.assertEqual(tool.execute({"numbers": [2.0, 3.5]}), 7.0)

  def test_create_conversation_with_open_api_tools(self):
    test_srcdir = os.environ.get("TEST_SRCDIR", "")
    model_path = str(
        pathlib.Path(test_srcdir)
        / "litert_lm/runtime/testdata/test_lm.litertlm"
    )

    class TestTool(litert_lm.Tool):

      def __init__(self, definition):
        self._definition = definition

      def get_tool_description(self):
        return self._definition

      def execute(self, param):
        return "sunny"

    engine = litert_lm.Engine(model_path)
    open_api_tools = [
        TestTool({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        })
    ]
    with engine.create_conversation(
        tools=open_api_tools, automatic_tool_calling=False
    ) as conv:
      self.assertLen(conv.tools, 1)
      self.assertEqual(conv.tools[0], open_api_tools[0])
      self.assertFalse(conv.automatic_tool_calling)

  def test_tool_execution_exception(self):
    def fail(a: int):
      """This tool always fails."""
      raise ValueError("Planned failure")

    tool = litert_lm.tool_from_function(fail)
    # The C++ layer catches exceptions and returns them as strings.
    # We can't easily test the C++ try-catch here without a full engine run,
    # but we can verify the tool itself behaves as expected.
    with self.assertRaises(ValueError):
      tool.execute({"a": 1})

  def test_tool_execution_non_json_serializable(self):
    class Unserializable:
      pass

    def get_complex():
      """Returns an unserializable object."""
      return Unserializable()

    tool = litert_lm.tool_from_function(get_complex)
    # Again, the C++ nb::cast<nlohmann::json> would fail and be caught,
    # but we can verify the Python part returns the object.
    self.assertIsInstance(tool.execute({}), Unserializable)

  def test_create_conversation_with_mixed_tools(self):
    test_srcdir = os.environ.get("TEST_SRCDIR", "")
    model_path = str(
        pathlib.Path(test_srcdir)
        / "litert_lm/runtime/testdata/test_lm.litertlm"
    )

    class TestTool(litert_lm.Tool):

      def __init__(self, definition):
        self._definition = definition

      def get_tool_description(self):
        return self._definition

      def execute(self, param):
        return "result"

    def my_func(x: int) -> int:
      """A function tool."""
      return x

    engine = litert_lm.Engine(model_path)
    tools = [
        my_func,
        TestTool({
            "type": "function",
            "function": {
                "name": "custom_tool",
                "description": "desc",
            },
        }),
    ]
    with engine.create_conversation(tools=tools) as conv:
      self.assertLen(conv.tools, 2)
      self.assertEqual(conv.tools[0], my_func)

  def test_tool_with_no_arguments(self):
    def get_time() -> str:
      """Returns the current time."""
      return "2026-04-14 20:00:00"

    tool = litert_lm.tool_from_function(get_time)
    desc = tool.get_tool_description()
    self.assertEqual(desc["function"]["name"], "get_time")
    self.assertEmpty(desc["function"]["parameters"]["properties"])
    # Verify it can be executed with empty args
    self.assertEqual(tool.execute({}), "2026-04-14 20:00:00")

  def test_create_conversation_with_malformed_tool_description(self):
    test_srcdir = os.environ.get("TEST_SRCDIR", "")
    model_path = str(
        pathlib.Path(test_srcdir)
        / "litert_lm/runtime/testdata/test_lm.litertlm"
    )

    class MalformedTool(litert_lm.Tool):

      def get_tool_description(self):
        return {"missing": "function_key"}

      def execute(self, param):
        return None

    engine = litert_lm.Engine(model_path)
    with self.assertRaisesRegex(
        ValueError, "Tool description must contain \\['function'\\]\\['name'\\]"
    ):
      engine.create_conversation(tools=[MalformedTool()])


# The model calls `my_tool`, then answers after the tool response.
_TOOL_CALL_RESPONSE = {
    "role": "assistant",
    "tool_calls": [{"function": {"name": "my_tool", "arguments": {}}}],
}
_ANSWER_RESPONSE = {
    "role": "assistant",
    "content": [{"type": "text", "text": "It is sunny."}],
}


class ConversationToolHandlingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Instantiate Conversation with None for lib and ptr since we are only
    # testing _handle_tool_calls which doesn't use them.
    self.conv = litert_lm.conversation.Conversation(lib=None, conv_ptr=None)

    # Setup a mock tool
    self.mock_tool = mock.MagicMock()
    self.mock_tool.execute.return_value = "mock_result"
    self.conv._tools_map = {"my_tool": self.mock_tool}

  def test_handle_tool_calls_valid(self):
    response = {
        "tool_calls": [
            {"function": {"name": "my_tool", "arguments": {"arg1": "value1"}}}
        ]
    }

    tool_responses = self.conv._handle_tool_calls(response)

    # Verify tool execution
    self.mock_tool.execute.assert_called_once_with({"arg1": "value1"})

    # Verify output format
    self.assertEqual(
        tool_responses,
        {
            "role": "tool",
            "content": [{
                "type": "tool_response",
                "name": "my_tool",
                "response": "mock_result",
            }],
        },
    )

  def test_handle_tool_calls_multiple_parallel(self):
    mock_tool2 = mock.MagicMock()
    mock_tool2.execute.return_value = "mock_result_2"
    self.conv._tools_map["my_tool2"] = mock_tool2

    response = {
        "tool_calls": [
            {"function": {"name": "my_tool", "arguments": {"arg1": "value1"}}},
            {
                "function": {
                    "name": "my_tool2",
                    "arguments": {"arg2": "value2"},
                }
            },
        ]
    }

    tool_responses = self.conv._handle_tool_calls(response)

    self.mock_tool.execute.assert_called_once_with({"arg1": "value1"})
    mock_tool2.execute.assert_called_once_with({"arg2": "value2"})

    self.assertEqual(
        tool_responses,
        {
            "role": "tool",
            "content": [
                {
                    "type": "tool_response",
                    "name": "my_tool",
                    "response": "mock_result",
                },
                {
                    "type": "tool_response",
                    "name": "my_tool2",
                    "response": "mock_result_2",
                },
            ],
        },
    )

  def test_handle_tool_calls_missing_function_key(self):
    response = {
        "tool_calls": [{"not_function": {"name": "my_tool", "arguments": {}}}]
    }

    with self.assertRaisesRegex(ValueError, "Missing 'function' in tool_call"):
      self.conv._handle_tool_calls(response)

    self.mock_tool.execute.assert_not_called()

  def test_handle_tool_calls_old_format_ignored(self):
    # Test that the old OpenAI-like format without "function" wrapper is ignored
    response = {
        "tool_calls": [{
            "type": "function",
            "name": "my_tool",
            "arguments": {"arg1": "value1"},
        }]
    }

    with self.assertRaisesRegex(ValueError, "Missing 'function' in tool_call"):
      self.conv._handle_tool_calls(response)

    self.mock_tool.execute.assert_not_called()

  def test_handle_tool_calls_multimodal_format_ignored(self):
    # Test that the old multimodal format is ignored
    response = {
        "content": [{
            "type": "tool_call",
            "tool_call": {"name": "my_tool", "arguments": {}},
        }]
    }

    tool_responses = self.conv._handle_tool_calls(response)

    self.mock_tool.execute.assert_not_called()
    self.assertIsNone(tool_responses)

  def _create_conversation_with_lib(self):
    return litert_lm.conversation.Conversation(
        lib=mock.MagicMock(),
        conv_ptr=1,
        tools_map={"my_tool": self.mock_tool},
    )

  def test_send_message_applies_tool_choice_only_to_first_turn(self):
    conv = self._create_conversation_with_lib()
    create_optional_args = self.enter_context(
        mock.patch.object(conv, "_create_optional_args", return_value=None)
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "create_checked", return_value=1
        )
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation,
            "get_checked",
            side_effect=[
                json.dumps(_TOOL_CALL_RESPONSE).encode(),
                json.dumps(_ANSWER_RESPONSE).encode(),
            ],
        )
    )

    conv.send_message("What's the weather?", tool_choice="required")

    # The tool response is sent without the tool choice, so the model can
    # answer instead of having to call a tool again.
    self.mock_tool.execute.assert_called_once_with({})
    self.assertEqual(
        [c.kwargs["tool_choice"] for c in create_optional_args.call_args_list],
        ["required", None],
    )

  def test_send_message_stream_applies_tool_choice_only_to_first_turn(self):
    conv = self._create_conversation_with_lib()
    chunks = iter([
        json.dumps(_TOOL_CALL_RESPONSE).encode(),
        json.dumps(_ANSWER_RESPONSE).encode(),
    ])

    def send_message_stream(conv_ptr, message, context, args, callback, data):
      del conv_ptr, message, context, args  # Unused.
      callback(data, 1)  # Each turn has one final chunk.
      return 0

    def get_checked(lib, name, restype, chunk_ptr):
      del lib, restype, chunk_ptr  # Unused.
      if name == "litert_lm_stream_chunk_get_text":
        return next(chunks)
      if name == "litert_lm_stream_chunk_is_final":
        return True
      if name == "litert_lm_stream_chunk_get_finish_reason":
        return b"stop"
      return None  # No error or executor stats.

    conv._lib.litert_lm_conversation_send_message_stream.side_effect = (
        send_message_stream
    )
    create_optional_args = self.enter_context(
        mock.patch.object(conv, "_create_optional_args", return_value=None)
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "get_checked", side_effect=get_checked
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

    list(
        conv.send_message_stream("What's the weather?", tool_choice="required")
    )

    self.mock_tool.execute.assert_called_once_with({})
    self.assertEqual(
        [c.kwargs["tool_choice"] for c in create_optional_args.call_args_list],
        ["required", None],
    )

  def test_send_message_stream_accumulates_streamed_parallel_tool_calls(self):
    mock_tool2 = mock.create_autospec(
        litert_lm.Tool, instance=True, spec_set=True
    )
    mock_tool2.execute.return_value = "mock_result_2"
    conv = self._create_conversation_with_lib()
    conv._tools_map["my_tool2"] = mock_tool2

    turn_streams = iter([
        [
            (
                json.dumps({
                    "role": "assistant",
                    "tool_calls": [{
                        "function": {
                            "name": "my_tool",
                            "arguments": {"arg1": "value1"},
                        }
                    }],
                }).encode(),
                False,
            ),
            (
                json.dumps({
                    "role": "assistant",
                    "tool_calls": [{
                        "function": {
                            "name": "my_tool2",
                            "arguments": {"arg2": "value2"},
                        }
                    }],
                }).encode(),
                False,
            ),
            (b"", True),
        ],
        [(json.dumps(_ANSWER_RESPONSE).encode(), True)],
    ])
    sent_messages = []
    current_chunk = [b"", False]

    def send_message_stream(conv_ptr, message, context, args, callback, data):
      del conv_ptr, context, args  # Unused.
      sent_messages.append(json.loads(message))
      for text_bytes, is_final in next(turn_streams):
        current_chunk[0] = text_bytes
        current_chunk[1] = is_final
        callback(data, 1)
      return 0

    def get_checked(lib, name, restype, chunk_ptr):
      del lib, restype, chunk_ptr  # Unused.
      if name == "litert_lm_stream_chunk_get_text":
        return current_chunk[0]
      if name == "litert_lm_stream_chunk_is_final":
        return current_chunk[1]
      return None

    conv._lib.litert_lm_conversation_send_message_stream.side_effect = (
        send_message_stream
    )
    self.enter_context(
        mock.patch.object(conv, "_create_optional_args", return_value=None)
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "get_checked", side_effect=get_checked
        )
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation,
            "STREAM_CALLBACK_TYPE",
            side_effect=lambda callback: callback,
        )
    )

    responses = list(conv.send_message_stream("Run both tools"))

    self.mock_tool.execute.assert_called_once_with({"arg1": "value1"})
    mock_tool2.execute.assert_called_once_with({"arg2": "value2"})
    self.assertEqual([r.to_json() for r in responses], [_ANSWER_RESPONSE])
    self.assertLen(sent_messages, 2)
    self.assertEqual(
        sent_messages[1],
        {
            "role": "tool",
            "content": [
                {
                    "type": "tool_response",
                    "name": "my_tool",
                    "response": "mock_result",
                },
                {
                    "type": "tool_response",
                    "name": "my_tool2",
                    "response": "mock_result_2",
                },
            ],
        },
    )


class ConversationToolCallLimitTest(absltest.TestCase):
  """Checks that the automatic tool-calling loop stops after 25 rounds."""

  def setUp(self):
    super().setUp()
    self.mock_tool = mock.MagicMock()
    self.mock_tool.execute.return_value = "mock_result"
    self.conv = litert_lm.conversation.Conversation(
        lib=mock.MagicMock(),
        conv_ptr=1,
        tools_map={"my_tool": self.mock_tool},
    )
    self.create_optional_args = self.enter_context(
        mock.patch.object(self.conv, "_create_optional_args", return_value=None)
    )

  def _fake_send_message(self, responses):
    """Makes the model return `responses` in order to `send_message`."""
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "create_checked", return_value=1
        )
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation,
            "get_checked",
            side_effect=[json.dumps(r).encode() for r in responses],
        )
    )

  def _fake_send_message_stream(self, responses):
    """Makes the model stream `responses` in order, one final chunk a turn."""
    chunks = iter([json.dumps(r).encode() for r in responses])

    def send_message_stream(conv_ptr, message, context, args, callback, data):
      del conv_ptr, message, context, args  # Unused.
      callback(data, 1)
      return 0

    def get_checked(lib, name, restype, chunk_ptr):
      del lib, restype, chunk_ptr  # Unused.
      if name == "litert_lm_stream_chunk_get_text":
        return next(chunks)
      if name == "litert_lm_stream_chunk_is_final":
        return True
      if name == "litert_lm_stream_chunk_get_finish_reason":
        return b"stop"
      return None  # No error or executor stats.

    self.conv._lib.litert_lm_conversation_send_message_stream.side_effect = (
        send_message_stream
    )
    self.enter_context(
        mock.patch.object(
            litert_lm.conversation, "get_checked", side_effect=get_checked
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

  def _sent_tool_choices(self):
    return [
        c.kwargs["tool_choice"]
        for c in self.create_optional_args.call_args_list
    ]

  def test_send_message_answers_after_25_tool_call_rounds(self):
    self._fake_send_message([_TOOL_CALL_RESPONSE] * 25 + [_ANSWER_RESPONSE])

    response = self.conv.send_message("What's the weather?")

    self.assertEqual(response.to_json(), _ANSWER_RESPONSE)
    self.assertEqual(self.mock_tool.execute.call_count, 25)

  def test_send_message_raises_on_26th_tool_call_round(self):
    self._fake_send_message([_TOOL_CALL_RESPONSE] * 26)

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "^Exceeded recurring tool call limit of 25$"
    ) as cm:
      self.conv.send_message("What's the weather?", tool_choice="required")

    self.assertEqual(
        cm.exception.status_code, litert_lm.StatusCode.RESOURCE_EXHAUSTED
    )

    # The tools of the 26th round don't run, and only the caller's message is
    # sent with the tool choice.
    self.assertEqual(self.mock_tool.execute.call_count, 25)
    self.assertEqual(self._sent_tool_choices(), ["required"] + [None] * 25)

  def test_send_message_stream_answers_after_25_tool_call_rounds(self):
    self._fake_send_message_stream(
        [_TOOL_CALL_RESPONSE] * 25 + [_ANSWER_RESPONSE]
    )

    *responses, end_of_turn = self.conv.send_message_stream(
        "What's the weather?"
    )

    self.assertEqual([r.to_json() for r in responses], [_ANSWER_RESPONSE])
    self.assertEqual(end_of_turn.finish_reason, "stop")
    self.assertEqual(self.mock_tool.execute.call_count, 25)

  def test_send_message_stream_raises_on_26th_tool_call_round(self):
    self._fake_send_message_stream([_TOOL_CALL_RESPONSE] * 26)

    with self.assertRaisesRegex(
        litert_lm.LiteRtLmError, "^Exceeded recurring tool call limit of 25$"
    ) as cm:
      list(
          self.conv.send_message_stream(
              "What's the weather?", tool_choice="required"
          )
      )

    self.assertEqual(
        cm.exception.status_code, litert_lm.StatusCode.RESOURCE_EXHAUSTED
    )

    self.assertEqual(self.mock_tool.execute.call_count, 25)
    self.assertEqual(self._sent_tool_choices(), ["required"] + [None] * 25)

  def test_send_message_counts_rounds_per_call(self):
    self._fake_send_message(
        ([_TOOL_CALL_RESPONSE] * 25 + [_ANSWER_RESPONSE]) * 2
    )

    self.conv.send_message("What's the weather?")
    response = self.conv.send_message("And tomorrow?")

    self.assertEqual(response.to_json(), _ANSWER_RESPONSE)
    self.assertEqual(self.mock_tool.execute.call_count, 50)

  def test_send_message_returns_tool_calls_rejected_by_handler(self):
    # Rejected tool calls don't run, so they end the loop instead of counting
    # as a round.
    handler = mock.create_autospec(
        litert_lm.ToolEventHandler, instance=True, spec_set=True
    )
    handler.approve_tool_call.return_value = False
    self.conv.tool_event_handler = handler
    self._fake_send_message([_TOOL_CALL_RESPONSE])

    response = self.conv.send_message("What's the weather?")

    self.assertEqual([tc.name for tc in response.tool_calls], ["my_tool"])
    self.mock_tool.execute.assert_not_called()
    handler.approve_tool_call.assert_called_once()


if __name__ == "__main__":
  absltest.main()
