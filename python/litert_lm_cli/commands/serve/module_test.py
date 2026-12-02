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

"""Unit tests for the LiteRT-LM serve command."""

import http.server
import json
import socket
import sys
import threading
import time
from typing import Any
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from click import testing as click_testing

# 1. Mock the C++ extension specifically to prevent loading it.
# This MUST happen before importing anything from litert_lm.
mock_ffi = mock.MagicMock()
mock_ffi.LogSeverity = type("LogSeverity", (), {})
mock_ffi.set_min_log_severity = mock.Mock()

mock_benchmark = mock.MagicMock()
mock_benchmark.Benchmark = type("Benchmark", (), {})

mock_conversation = mock.MagicMock()
mock_conversation.Conversation = type("Conversation", (), {})

mock_engine = mock.MagicMock()
mock_engine.Engine = mock.Mock()

mock_session = mock.MagicMock()
mock_session.Session = type("Session", (), {})

sys.modules["litert_lm._ffi"] = (
    mock_ffi
)
sys.modules["litert_lm.benchmark"] = (
    mock_benchmark
)
sys.modules[
    "litert_lm.conversation"
] = mock_conversation
sys.modules["litert_lm.engine"] = (
    mock_engine
)
sys.modules["litert_lm.session"] = (
    mock_session
)

# 2. Now we can import the real litert_lm safely. It will use our mocked
# extension.
# pylint: disable=g-import-not-at-top
import litert_lm as mock_litert_lm
from litert_lm import interfaces

# 3. Explicitly override Engine and other classes with Mocks to ensure they
# don't point to the mocked extension's classes which might not behave like
# standard mocks.
mock_litert_lm.Engine = mock_engine.Engine
mock_litert_lm.set_min_log_severity = mock_ffi.set_min_log_severity

mock_model_mod = mock.Mock(
    spec_set=[
        "Model",
        "parse_backend",
        "resolve_config_option",
        "resolve_kv_cache_type",
        "speculative_decoding_config_from_mode",
    ]
)
mock_model_mod.Model = mock.Mock(
    spec_set=[
        "from_model_id",
        "from_model_path",
        "from_model_reference",
        "get_all_models",
    ]
)


def _from_model_reference(ref: Any) -> Any:
  return mock_model_mod.Model.from_model_id(ref)


mock_model_mod.Model.from_model_id = mock.Mock()
mock_model_mod.Model.from_model_path = mock.Mock()
mock_model_mod.Model.from_model_reference = mock.Mock(
    side_effect=_from_model_reference
)
mock_model_mod.Model.get_all_models = mock.Mock()
mock_model_mod.parse_backend = mock.Mock()
mock_model_mod.resolve_config_option = mock.Mock(
    side_effect=lambda value, model_obj, config_key, label=None: value
)
mock_model_mod.resolve_kv_cache_type = mock.Mock(return_value=None)
mock_model_mod.speculative_decoding_config_from_mode = mock.Mock(
    return_value=None
)
sys.modules["litert_lm_cli.model"] = (
    mock_model_mod
)
if "litert_lm_cli" in sys.modules:
  sys.modules[  # pyrefly: ignore[missing-attribute]
      "litert_lm_cli"
  ].model = mock_model_mod

from litert_lm_cli.commands.serve import gemini_handler
from litert_lm_cli.commands.serve import module as serve_module
from litert_lm_cli.commands.serve import openai_chat_completions
from litert_lm_cli.commands.serve import openai_common
from litert_lm_cli.commands.serve import openai_embeddings
from litert_lm_cli.commands.serve import openai_handler
from litert_lm_cli.commands.serve import openai_models
from litert_lm_cli.commands.serve import openai_responses
from litert_lm_cli.commands.serve import util

# pylint: enable=g-import-not-at-top


class ServeTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Reset mocks.
    mock_litert_lm.set_min_log_severity.reset_mock()  # pyrefly: ignore[missing-attribute]
    mock_litert_lm.Engine.reset_mock()  # pyrefly: ignore[missing-attribute]
    mock_litert_lm.Engine.side_effect = None  # pyrefly: ignore[missing-attribute]
    mock_model_mod.Model.from_model_id.reset_mock()
    mock_model_mod.Model.from_model_id.side_effect = None
    mock_model_mod.Model.from_model_reference.reset_mock()
    mock_model_mod.Model.from_model_reference.side_effect = (
        _from_model_reference
    )
    mock_model_mod.Model.get_all_models.reset_mock()
    mock_model_mod.Model.get_all_models.side_effect = None
    mock_model_mod.parse_backend.reset_mock()
    mock_model_mod.parse_backend.return_value = interfaces.Backend.CPU()
    mock_model_mod.resolve_config_option.reset_mock()
    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: value
    )
    mock_model_mod.resolve_kv_cache_type.reset_mock()
    mock_model_mod.resolve_kv_cache_type.return_value = None
    mock_model_mod.resolve_kv_cache_type.side_effect = None

  @parameterized.named_parameters(
      dict(
          testcase_name="user_text",
          gemini_content={"role": "user", "parts": [{"text": "Hello"}]},
          expected={
              "role": "user",
              "content": [{"type": "text", "text": "Hello"}],
          },
      ),
      dict(
          testcase_name="model_text",
          gemini_content={"role": "model", "parts": [{"text": "Hi"}]},
          expected={
              "role": "assistant",
              "content": [{"type": "text", "text": "Hi"}],
          },
      ),
      dict(
          testcase_name="default_role",
          gemini_content={"parts": [{"text": "No role"}]},
          expected={
              "role": "user",
              "content": [{"type": "text", "text": "No role"}],
          },
      ),
      dict(
          testcase_name="tool_call",
          gemini_content={
              "role": "model",
              "parts": [{
                  "functionCall": {
                      "name": "get_weather",
                      "args": {"location": "London"},
                  }
              }],
          },
          expected={
              "role": "assistant",
              "tool_calls": [{
                  "function": {
                      "name": "get_weather",
                      "arguments": {"location": "London"},
                  }
              }],
          },
      ),
      dict(
          testcase_name="tool_response",
          gemini_content={
              "role": "tool",
              "parts": [{
                  "functionResponse": {
                      "name": "get_weather",
                      "response": {"weather": "sunny"},
                  }
              }],
          },
          expected={
              "role": "tool",
              "content": [{
                  "type": "tool_response",
                  "name": "get_weather",
                  "response": {"weather": "sunny"},
              }],
          },
      ),
  )
  def test_litertlm_message_from_gemini(self, gemini_content, expected):
    self.assertEqual(
        gemini_handler.litertlm_message_from_gemini(gemini_content), expected
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="assistant_text",
          litertlm_response=mock_litert_lm.Message.model(
              mock_litert_lm.Contents.of("Response text")
          ),
          finish_reason="STOP",
          expected={
              "candidates": [{
                  "content": {
                      "role": "model",
                      "parts": [{"text": "Response text"}],
                  },
                  "finishReason": "STOP",
                  "index": 0,
              }]
          },
      ),
      dict(
          testcase_name="tool_calls",
          litertlm_response=mock_litert_lm.Message.model(
              tool_calls=[
                  mock_litert_lm.ToolCall(
                      name="get_weather",
                      arguments={"location": "London"},
                  )
              ]
          ),
          finish_reason="STOP",
          expected={
              "candidates": [{
                  "content": {
                      "role": "model",
                      "parts": [{
                          "functionCall": {
                              "name": "get_weather",
                              "args": {"location": "London"},
                          }
                      }],
                  },
                  "finishReason": "STOP",
                  "index": 0,
              }]
          },
      ),
      dict(
          testcase_name="streaming",
          litertlm_response=mock_litert_lm.Message.model(
              mock_litert_lm.Contents.of("Chunk")
          ),
          finish_reason="",
          expected={
              "candidates": [{
                  "content": {
                      "role": "model",
                      "parts": [{"text": "Chunk"}],
                  },
                  "index": 0,
              }]
          },
      ),
      dict(
          testcase_name="custom_finish_reason",
          litertlm_response=mock_litert_lm.Message.model(
              mock_litert_lm.Contents.of("Text")
          ),
          finish_reason="MAX_TOKENS",
          expected={
              "candidates": [{
                  "content": {
                      "role": "model",
                      "parts": [{"text": "Text"}],
                  },
                  "finishReason": "MAX_TOKENS",
                  "index": 0,
              }]
          },
      ),
  )
  def test_gemini_response_from_litertlm(
      self, litertlm_response, finish_reason, expected
  ):
    self.assertEqual(
        gemini_handler.gemini_response_from_litertlm(
            litertlm_response, finish_reason
        ),
        expected,
    )

  @parameterized.named_parameters(
      ("tool_calls", True, "max_tokens", "tool_calls"),
      ("context_window_full", False, "max_tokens", "length"),
      ("stop", False, "stop", "stop"),
      ("unknown", False, "something_new", "stop"),
      ("no_end_of_turn", False, None, "stop"),
  )
  def test_openai_finish_reason(
      self, has_tool_calls, litert_finish_reason, expected
  ):
    self.assertEqual(
        openai_common.openai_finish_reason(
            has_tool_calls=has_tool_calls,
            litert_finish_reason=litert_finish_reason,
        ),
        expected,
    )

  def test_gemini_handlers_report_full_context_window_as_max_tokens(self):
    answer = {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
    end_of_turn = {
        "role": "assistant",
        "finish_reason": "max_tokens",
        "executor_stats": None,
    }
    mock_conv = mock.create_autospec(
        interfaces.AbstractConversation, instance=True
    )
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message.return_value = mock_litert_lm.Message.from_json(
        answer | end_of_turn
    )
    mock_conv.send_message_async.return_value = [
        mock_litert_lm.Message.from_json(answer),
        mock_litert_lm.Message.from_json(end_of_turn),
    ]
    mock_engine_instance = mock.create_autospec(
        interfaces.AbstractEngine, instance=True
    )
    mock_engine_instance.create_conversation.return_value = mock_conv
    self.enter_context(
        mock.patch.object(
            gemini_handler.GeminiHandler,
            "_get_engine",
            autospec=True,
            return_value=mock_engine_instance,
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), gemini_handler.GeminiHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(method: str) -> str:
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1beta/models/gemma3:{method}",
          data=json.dumps(
              {"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}
          ).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        return resp.read().decode("utf-8")

    try:
      body = json.loads(post("generateContent"))
      self.assertEqual(body["candidates"][0]["finishReason"], "MAX_TOKENS")

      events = [
          json.loads(line.removeprefix("data: "))
          for line in post("streamGenerateContent").splitlines()
          if line.startswith("data: ")
      ]
      # The end-of-turn message isn't streamed as a chunk of its own; the final
      # chunk reports it.
      self.assertLen(events, 2)
      self.assertEqual(
          events[0]["candidates"][0]["content"]["parts"], [{"text": "Hi"}]
      )
      self.assertNotIn("finishReason", events[0]["candidates"][0])
      self.assertEqual(events[1]["candidates"][0]["finishReason"], "MAX_TOKENS")
    finally:
      server.shutdown()
      thread.join()

  def test_get_engine_caching(self):
    mock_model = mock.Mock(spec_set=["exists", "model_path"])
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/model"
    mock_model_mod.Model.from_model_id.return_value = mock_model

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_engine_instance.__exit__.return_value = False
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.engine_cache_key = None

    mock_model_mod.parse_backend.reset_mock()
    mock_model_mod.resolve_config_option.reset_mock()

    # First call creates the engine.
    engine1 = util.get_or_initialize_server_engine(
        server, model_id="test-model"
    )
    self.assertEqual(engine1, mock_engine_instance)
    mock_litert_lm.Engine.assert_called_once()  # pyrefly: ignore[missing-attribute]
    self.assertEqual(server.litert_lm_engine, mock_engine_instance)
    self.assertEqual(server.model_id, "test-model")
    self.assertEqual(server.engine_cache_key, ("test-model", None, None))
    parse_backend_calls = mock_model_mod.parse_backend.call_count
    resolve_config_calls = mock_model_mod.resolve_config_option.call_count
    self.assertGreater(parse_backend_calls, 0)
    self.assertGreater(resolve_config_calls, 0)

    # Second call with same ID - returns cached engine without repeating backend
    # parsing or config resolution.
    engine2 = util.get_or_initialize_server_engine(
        server, model_id="test-model"
    )
    self.assertEqual(engine2, mock_engine_instance)
    self.assertEqual(mock_litert_lm.Engine.call_count, 1)  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        mock_model_mod.parse_backend.call_count, parse_backend_calls
    )
    self.assertEqual(
        mock_model_mod.resolve_config_option.call_count, resolve_config_calls
    )

  def test_get_engine_secondary_cache_matching_resolved_options(self):
    mock_model = mock.Mock(spec_set=["exists", "model_path"])
    mock_model.exists.return_value = True
    mock_model.model_path = "/path/to/model"
    mock_model_mod.Model.from_model_id.return_value = mock_model

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_litert_lm.Engine.return_value = mock_engine_instance

    mock_backend_cpu = mock.Mock()

    def mock_parse_backend(
        backend, model_obj=None, target_model_types=None, label=None
    ):
      del backend, model_obj, target_model_types
      if label in ("vision", "audio"):
        return None
      return mock_backend_cpu

    mock_model_mod.parse_backend.side_effect = mock_parse_backend

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.engine_cache_key = None

    # First call: backend=None
    engine1 = util.get_or_initialize_server_engine(
        server, model_id="test-model", backend=None
    )
    self.assertEqual(engine1, mock_engine_instance)
    self.assertEqual(server.engine_cache_key, ("test-model", None, None))
    self.assertEqual(mock_litert_lm.Engine.call_count, 1)  # pyrefly: ignore[missing-attribute]

    mock_model_mod.parse_backend.reset_mock()
    mock_model_mod.resolve_config_option.reset_mock()

    # Second call: explicit backend="cpu" which resolves to mock_backend_cpu.
    # Fast path misses because ("test-model", "cpu", None) !=
    # ("test-model", None, None).
    # Secondary cache check matches server.backend == resolved_backend.
    # It updates server.engine_cache_key and returns existing engine without
    # resolving auxiliary backends (vision/audio) or re-initializing Engine.
    engine2 = util.get_or_initialize_server_engine(
        server, model_id="test-model", backend="cpu"
    )
    self.assertEqual(engine2, mock_engine_instance)
    self.assertEqual(mock_litert_lm.Engine.call_count, 1)  # pyrefly: ignore[missing-attribute]
    self.assertEqual(server.engine_cache_key, ("test-model", "cpu", None))
    # Primary backend was parsed once, but vision/audio were not parsed.
    self.assertEqual(mock_model_mod.parse_backend.call_count, 1)

    # Third call with backend="cpu" hits fast path (0 parse_backend calls).
    mock_model_mod.parse_backend.reset_mock()
    engine3 = util.get_or_initialize_server_engine(
        server, model_id="test-model", backend="cpu"
    )
    self.assertEqual(engine3, mock_engine_instance)
    mock_model_mod.parse_backend.assert_not_called()

  def test_get_engine_switching_reinitializes(self):
    mock_model_a = mock.Mock(spec_set=["exists", "model_path"])
    mock_model_a.exists.return_value = True
    mock_model_a.model_path = "/path/to/model_a"

    mock_model_b = mock.Mock(spec_set=["exists", "model_path"])
    mock_model_b.exists.return_value = True
    mock_model_b.model_path = "/path/to/model_b"

    def from_model_id_side_effect(model_id):
      if model_id == "A":
        return mock_model_a
      if model_id == "B":
        return mock_model_b
      m = mock.Mock(spec_set=["exists"])
      m.exists.return_value = False
      return m

    mock_model_mod.Model.from_model_id.side_effect = from_model_id_side_effect

    mock_engine_a = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_a.__enter__.return_value = mock_engine_a

    mock_engine_b = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_b.__enter__.return_value = mock_engine_b

    def engine_side_effect(model_path, **unused_kwargs):
      if "model_a" in model_path:
        return mock_engine_a
      if "model_b" in model_path:
        return mock_engine_b
      return None

    mock_litert_lm.Engine.side_effect = engine_side_effect

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.backend = None
    server.max_num_tokens = None
    server.activation_data_type = None
    server.engine_cache_key = None

    # Initialize with model A.
    engine1 = util.get_or_initialize_server_engine(server, model_id="A")
    self.assertEqual(engine1, mock_engine_a)
    self.assertEqual(server.model_id, "A")
    mock_engine_a.__exit__.assert_not_called()

    # Switching to model B re-initializes (closes A, opens B).
    engine2 = util.get_or_initialize_server_engine(server, model_id="B")
    self.assertEqual(engine2, mock_engine_b)
    self.assertEqual(server.model_id, "B")
    mock_engine_a.__exit__.assert_called_once_with(None, None, None)

  @parameterized.named_parameters(
      dict(
          testcase_name="gen_content_standard",
          regex_type="gen",
          path="/v1beta/models/gemma-2b:generateContent",
          expected=True,
      ),
      dict(
          testcase_name="gen_content_with_params",
          regex_type="gen",
          path="/v1beta/models/gemma-2b,cpu,1024:generateContent",
          expected=True,
      ),
      dict(
          testcase_name="stream_gen_content",
          regex_type="stream",
          path="/v1beta/models/gemma-2b:streamGenerateContent",
          expected=True,
      ),
      dict(
          testcase_name="invalid_version",
          regex_type="gen",
          path="/v1/models/gemma-2b:generateContent",
          expected=False,
      ),
  )
  def test_model_id_regex_parsing(self, regex_type, path, expected):
    regex = (
        gemini_handler.GEN_CONTENT_RE
        if regex_type == "gen"
        else gemini_handler.STREAM_GEN_CONTENT_RE
    )
    match = regex.fullmatch(path)
    if expected:
      self.assertIsNotNone(match)
    else:
      self.assertIsNone(match)

  @mock.patch.object(http.server.HTTPServer, "__init__", autospec=True)
  def test_litert_lm_server_ipv6(self, mock_super_init):
    util.LiteRTLMServer(("::1", 8000), mock.MagicMock())
    mock_super_init.assert_called_once()
    args, _ = mock_super_init.call_args
    self_arg, _, _ = args
    self.assertEqual(self_arg.address_family, socket.AF_INET6)

  @mock.patch.object(http.server.HTTPServer, "__init__", autospec=True)
  def test_litert_lm_server_ipv4(self, mock_super_init):
    util.LiteRTLMServer(("127.0.0.1", 8000), mock.MagicMock())
    mock_super_init.assert_called_once()
    args, _ = mock_super_init.call_args
    self_arg, _, _ = args
    self.assertEqual(
        getattr(self_arg, "address_family", socket.AF_INET), socket.AF_INET
    )

  def test_build_name_by_tool_call_id_map(self):
    messages = [
        {"role": "user", "content": "What is the weather in London?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "London"}',
                },
            }],
        },
    ]

    # Build mapping.
    name_by_tool_call_id = openai_handler._build_name_by_tool_call_id_map(
        messages
    )
    self.assertEqual(name_by_tool_call_id, {"call_123": "get_weather"})

  def test_translate_openai_message_tool_resolution(self):
    message = {
        "role": "tool",
        "tool_call_id": "call_123",
        "content": "Weather in London is sunny.",
    }
    name_by_tool_call_id = {"call_123": "get_weather"}

    # Translate the tool message.
    translated = openai_handler._translate_openai_message(
        message, name_by_tool_call_id
    )

    expected = {
        "role": "tool",
        "content": [{
            "type": "tool_response",
            "name": "get_weather",
            "response": "Weather in London is sunny.",
        }],
    }
    self.assertEqual(translated, expected)

  def test_translate_openai_message_tool_resolution_unknown_name(self):
    message = {
        "role": "tool",
        "tool_call_id": "call_123",
        "content": "Weather in London is sunny.",
    }
    # Empty mapping to trigger failure.
    name_by_tool_call_id = {}

    # Translate the tool message should raise ValueError.
    with self.assertRaisesRegex(
        ValueError, "No matching tool call found for tool_call_id"
    ):
      openai_handler._translate_openai_message(message, name_by_tool_call_id)

  def test_translate_openai_message_tool_resolution_missing_tool_call_id(self):
    message = {
        "role": "tool",
        "content": "Weather in London is sunny.",
    }
    name_by_tool_call_id = {"call_123": "get_weather"}

    with self.assertRaisesRegex(
        ValueError, "Tool message must have a tool_call_id"
    ):
      openai_handler._translate_openai_message(message, name_by_tool_call_id)

  def _parallel_tool_messages(self, result_ids):
    messages = [
        {"role": "user", "content": "Weather in London and Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_london",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "London"}',
                    },
                },
                {
                    "id": "call_paris",
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "arguments": '{"city": "Paris"}',
                    },
                },
            ],
        },
    ]
    for call_id in result_ids:
      messages.append(
          {"role": "tool", "tool_call_id": call_id, "content": call_id}
      )
    return messages

  def test_translate_openai_messages_sorts_tool_results_into_call_order(self):
    messages = self._parallel_tool_messages(["call_paris", "call_london"])
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertLen(translated, 3)
    self.assertEqual(translated[-1]["role"], "tool")
    self.assertEqual(
        translated[-1]["content"],
        [
            {
                "type": "tool_response",
                "name": "get_weather",
                "response": "call_london",
            },
            {
                "type": "tool_response",
                "name": "get_time",
                "response": "call_paris",
            },
        ],
    )

  def test_translate_openai_messages_multi_turn_after_tool_run(self):
    messages = self._parallel_tool_messages(["call_paris", "call_london"])
    messages.extend([
        {"role": "assistant", "content": "London is sunny; Paris is noon."},
        {"role": "user", "content": "Thanks!"},
    ])
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertLen(translated, 5)
    self.assertEqual(
        [msg["role"] for msg in translated],
        ["user", "assistant", "tool", "assistant", "user"],
    )
    self.assertEqual(
        [part["response"] for part in translated[2]["content"]],
        ["call_london", "call_paris"],
    )
    self.assertEqual(
        translated[3]["content"], "London is sunny; Paris is noon."
    )
    self.assertEqual(translated[4]["content"], "Thanks!")

  def test_translate_openai_messages_keeps_order_of_unmatched_tool_run(self):
    messages = self._parallel_tool_messages(["call_paris", "call_london"])
    # A result for a call of an earlier assistant turn: keep the input order.
    messages.insert(
        0,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_old",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }],
        },
    )
    messages.append({"role": "tool", "tool_call_id": "call_old", "content": ""})
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertEqual(
        [part["name"] for part in translated[-1]["content"]],
        ["get_time", "get_weather", "ping"],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="plain_assistant",
          intervening_message={
              "role": "assistant",
              "content": "Let me check.",
          },
      ),
      dict(
          testcase_name="user_message",
          intervening_message={
              "role": "user",
              "content": "Actually wait.",
          },
      ),
  )
  def test_translate_openai_messages_resets_order_after_intervening_message(
      self, intervening_message: dict[str, Any]
  ):
    messages = self._parallel_tool_messages([])
    messages.append(intervening_message)
    messages.append(
        {"role": "tool", "tool_call_id": "call_paris", "content": "p"}
    )
    messages.append(
        {"role": "tool", "tool_call_id": "call_london", "content": "l"}
    )
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertEqual(
        [part["response"] for part in translated[-1]["content"]], ["p", "l"]
    )

  def test_translate_openai_messages_ignores_unhashable_tool_call_id(self):
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": ["bad"], "type": "function", "function": {}},
                {
                    "id": "call_ok",
                    "type": "function",
                    "function": {"name": "ping", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_ok", "content": "pong"},
    ]
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertEqual(translated[-1]["content"][0]["response"], "pong")

  def test_translate_openai_messages_duplicate_call_ids_use_first_position(
      self,
  ):
    messages = self._parallel_tool_messages(["call_paris", "call_london"])
    messages[1]["tool_calls"].append({
        "id": "call_london",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
    })
    translated = openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages)
    )

    self.assertEqual(
        [part["response"] for part in translated[-1]["content"]],
        ["call_london", "call_paris"],
    )

  def test_translate_openai_message_tool_resolution_none_mapping(self):
    message = {
        "role": "tool",
        "tool_call_id": "call_123",
        "content": "Weather in London is sunny.",
    }

    with self.assertRaisesRegex(
        ValueError, "No matching tool call found for tool_call_id"
    ):
      openai_handler._translate_openai_message(message, None)

  @parameterized.named_parameters(
      dict(
          testcase_name="json_string",
          arguments='{"path": "."}',
          expected={"path": "."},
      ),
      dict(
          testcase_name="dict_object",
          arguments={"path": "."},
          expected={"path": "."},
      ),
  )
  def test_translate_openai_message_assistant_tool_call_arguments(
      self, arguments: Any, expected: dict[str, Any]
  ):
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "list_files",
                "arguments": arguments,
            },
        }],
    }

    translated = openai_common.translate_openai_message(message)

    self.assertEqual(
        translated,
        {
            "role": "assistant",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "list_files",
                    "arguments": expected,
                },
            }],
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_json",
          arguments="{invalid",
          expected_error="Invalid JSON in tool call arguments",
      ),
      dict(
          testcase_name="none_value",
          arguments=None,
          expected_error="got NoneType",
      ),
      dict(
          testcase_name="unsupported_type",
          arguments=123,
          expected_error="got int",
      ),
      dict(
          testcase_name="non_object_json",
          arguments="[1, 2]",
          expected_error="got list",
      ),
  )
  def test_translate_openai_message_assistant_tool_call_arguments_invalid(
      self, arguments: Any, expected_error: str
  ):
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "list_files",
                "arguments": arguments,
            },
        }],
    }

    with self.assertRaisesRegex(ValueError, expected_error):
      openai_common.translate_openai_message(message)

  def test_cors_headers_disabled_by_default(self):
    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # Test OPTIONS
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          method="OPTIONS",
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))
        self.assertIsNone(resp.headers.get("Access-Control-Allow-Methods"))

      # Test GET
      mock_model_mod.Model.get_all_models.return_value = []
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/models", method="GET"
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))

    finally:
      server.shutdown()
      thread.join()

  def test_cors_headers_wildcard(self):
    server = util.LiteRTLMServer(
        ("127.0.0.1", 0), openai_handler.OpenAIHandler, allowed_origins=("*",)
    )
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # Test OPTIONS
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          method="OPTIONS",
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Methods"),
            "GET, POST, OPTIONS",
        )

      # Test GET
      mock_model_mod.Model.get_all_models.return_value = []
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/models", method="GET"
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")

    finally:
      server.shutdown()
      thread.join()

  def test_cors_headers_restricted(self):
    allowed = ("http://localhost:3000", "http://example.com")
    server = util.LiteRTLMServer(
        ("127.0.0.1", 0), openai_handler.OpenAIHandler, allowed_origins=allowed
    )
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # Test matched origin
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/models",
          method="GET",
          headers={"Origin": "http://localhost:3000"},
      )
      mock_model_mod.Model.get_all_models.return_value = []
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:3000",
        )
        self.assertEqual(resp.headers.get("Vary"), "Origin")
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Methods"),
            "GET, POST, OPTIONS",
        )
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Headers"),
            "Content-Type, Authorization, X-Requested-With",
        )

      # Test unmatched origin
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/models",
          method="GET",
          headers={"Origin": "http://evil.com"},
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))

    finally:
      server.shutdown()
      thread.join()

  def test_parse_response_format_valid(self):
    self.assertIsNone(openai_handler._parse_response_format({}))
    self.assertIsNone(
        openai_handler._parse_response_format({"response_format": None})
    )
    self.assertIsNone(
        openai_handler._parse_response_format(
            {"response_format": {"type": "text"}}
        )
    )

    rf_json = openai_handler._parse_response_format(
        {"response_format": {"type": "json_object"}}
    )
    self.assertIsNotNone(rf_json)
    self.assertEqual(rf_json.type, interfaces.ResponseFormat.Type.JSON_OBJECT)
    self.assertEqual(rf_json.schema_or_pattern, "{}")

    schema_dict = {"type": "object", "properties": {"a": {"type": "string"}}}
    rf_json_schema = openai_handler._parse_response_format({
        "response_format": {
            "type": "json_schema",
            "json_schema": {"schema": schema_dict},
        }
    })
    self.assertIsNotNone(rf_json_schema)
    self.assertEqual(
        rf_json_schema.type, interfaces.ResponseFormat.Type.JSON_OBJECT
    )

    rf_regex = openai_handler._parse_response_format(
        {"response_format": {"type": "regex", "pattern": "[0-9]{3}"}}
    )
    self.assertIsNotNone(rf_regex)
    self.assertEqual(rf_regex.type, interfaces.ResponseFormat.Type.REGEX)
    self.assertEqual(rf_regex.schema_or_pattern, "[0-9]{3}")

  @parameterized.named_parameters(
      dict(
          testcase_name="not_a_dict",
          body={"response_format": "invalid"},
          err_msg="response_format must be a dict",
      ),
      dict(
          testcase_name="unsupported_type",
          body={"response_format": {"type": "unsupported"}},
          err_msg="Unsupported response_format type",
      ),
      dict(
          testcase_name="missing_json_schema",
          body={"response_format": {"type": "json_schema"}},
          err_msg="json_schema response_format requires a dict or str schema",
      ),
      dict(
          testcase_name="missing_regex_pattern",
          body={"response_format": {"type": "regex"}},
          err_msg="regex response_format requires a string pattern/regex",
      ),
  )
  def test_parse_response_format_invalid(self, body, err_msg):
    with self.assertRaisesRegex(ValueError, err_msg):
      openai_handler._parse_response_format(body)

  @parameterized.named_parameters(
      dict(
          testcase_name="model_only",
          input_str="gemma3-1b",
          expected=("gemma3-1b", None, None),
      ),
      dict(
          testcase_name="model_and_backend",
          input_str="gemma3-1b,gpu",
          expected=("gemma3-1b", "gpu", None),
      ),
      dict(
          testcase_name="model_backend_and_tokens",
          input_str="gemma3-1b,gpu,32768",
          expected=("gemma3-1b", "gpu", 32768),
      ),
      dict(
          testcase_name="model_and_tokens_default_backend",
          input_str="gemma3-1b,,32768",
          expected=("gemma3-1b", None, 32768),
      ),
      dict(
          testcase_name="trailing_comma",
          input_str="gemma3-1b,gpu,",
          expected=("gemma3-1b", "gpu", None),
      ),
      dict(
          testcase_name="whitespace_stripping",
          input_str="gemma-2-2b-it, CPU , 2048 ",
          expected=("gemma-2-2b-it", "CPU", 2048),
      ),
  )
  def test_parse_model_parameter_valid(self, input_str, expected):
    self.assertEqual(openai_handler._parse_model_parameter(input_str), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_model_id",
          input_str="",
          err_msg="model_id cannot be empty",
      ),
      dict(
          testcase_name="not_a_string",
          input_str=123,
          err_msg="model parameter must be a string",
      ),
      dict(
          testcase_name="invalid_max_tokens",
          input_str="gemma3-1b,gpu,notanint",
          err_msg="Invalid max_num_tokens",
      ),
      dict(
          testcase_name="non_positive_max_tokens",
          input_str="gemma3-1b,gpu,0",
          err_msg="max_num_tokens must be a positive integer",
      ),
      dict(
          testcase_name="negative_max_tokens",
          input_str="gemma3-1b,gpu,-100",
          err_msg="max_num_tokens must be a positive integer",
      ),
      dict(
          testcase_name="too_many_parts",
          input_str="gemma3-1b,gpu,32768,extra",
          err_msg="Too many comma-separated components",
      ),
  )
  def test_parse_model_parameter_invalid(self, input_str, err_msg):
    with self.assertRaisesRegex(ValueError, err_msg):
      openai_handler._parse_model_parameter(input_str)

  def test_get_engine_backend_and_max_tokens_override(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma3-1b"
    mock_m.model_id = "gemma3-1b"

    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.backend = None
    server.max_num_tokens = None
    server.vision_backend = None
    server.audio_backend = None
    server.activation_data_type = None

    engine = util.get_or_initialize_server_engine(
        server, model_id="gemma3-1b", backend="gpu", max_num_tokens=32768
    )
    self.assertEqual(engine, mock_engine_instance)
    mock_litert_lm.Engine.assert_called_once()  # pyrefly: ignore[missing-attribute]
    _, kwargs = mock_litert_lm.Engine.call_args  # pyrefly: ignore[missing-attribute]
    self.assertEqual(kwargs.get("max_num_tokens"), 32768)
    self.assertTrue(kwargs.get("use_ringbuffers_local_attention"))
    self.assertEqual(server.max_num_tokens, 32768)

  def test_get_engine_activation_data_type_from_config(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma3-1b"
    mock_m.model_id = "gemma3-1b"

    mock_model_mod.Model.from_model_id.return_value = mock_m
    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: (
            "fp16" if config_key == "activation_data_type" else value
        )
    )
    mock_litert_lm.ActivationDataType.from_str.side_effect = (  # pyrefly: ignore[missing-attribute]
        lambda s: mock_litert_lm.ActivationDataType.FLOAT16
        if s == "fp16"
        else None
    )

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.backend = None
    server.max_num_tokens = None
    server.vision_backend = None
    server.audio_backend = None
    server.activation_data_type = None

    engine = util.get_or_initialize_server_engine(server, model_id="gemma3-1b")
    self.assertEqual(engine, mock_engine_instance)
    mock_litert_lm.Engine.assert_called_once()  # pyrefly: ignore[missing-attribute]
    _, kwargs = mock_litert_lm.Engine.call_args  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        kwargs.get("activation_data_type"),
        mock_litert_lm.ActivationDataType.FLOAT16,
    )

  def test_get_engine_head_chunked_attention_mib_from_config(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma3-1b"
    mock_m.model_id = "gemma3-1b"

    mock_model_mod.Model.from_model_id.return_value = mock_m
    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: (
            512 if config_key == "head_chunked_attention_mib" else value
        )
    )

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.backend = None
    server.max_num_tokens = None
    server.vision_backend = None
    server.audio_backend = None
    server.activation_data_type = None

    engine = util.get_or_initialize_server_engine(server, model_id="gemma3-1b")
    self.assertEqual(engine, mock_engine_instance)
    mock_litert_lm.Engine.assert_called_once()  # pyrefly: ignore[missing-attribute]
    _, kwargs = mock_litert_lm.Engine.call_args  # pyrefly: ignore[missing-attribute]
    self.assertEqual(kwargs.get("head_chunked_attention_mib"), 512)

  def test_get_engine_kv_cache_type_from_config(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma4-e2b"
    mock_m.model_id = "gemma4-e2b"

    mock_model_mod.Model.from_model_id.return_value = mock_m
    mock_model_mod.parse_backend.return_value = interfaces.Backend.GPU()
    mock_model_mod.resolve_kv_cache_type.return_value = (
        mock_litert_lm.KvCacheType.INT8
    )

    mock_engine_instance = mock.MagicMock(spec=interfaces.AbstractEngine)
    mock_engine_instance.__enter__.return_value = mock_engine_instance
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = mock.MagicMock(spec=util.LiteRTLMServer)
    server.litert_lm_engine = None
    server.model_id = None
    server.backend = None
    server.max_num_tokens = None
    server.vision_backend = None
    server.audio_backend = None
    server.activation_data_type = None

    engine = util.get_or_initialize_server_engine(server, model_id="gemma4-e2b")
    self.assertEqual(engine, mock_engine_instance)
    mock_model_mod.resolve_kv_cache_type.assert_called_once_with(
        None, mock_m, interfaces.Backend.GPU()
    )
    mock_litert_lm.Engine.assert_called_once()  # pyrefly: ignore[missing-attribute]
    _, kwargs = mock_litert_lm.Engine.call_args  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        kwargs.get("kv_cache_type"), mock_litert_lm.KvCacheType.INT8
    )

  def test_normalize_embedding_input(self):
    self.assertEqual(
        openai_handler._normalize_embedding_input("hello"), ["hello"]
    )
    self.assertEqual(
        openai_handler._normalize_embedding_input(["hello", "world"]),
        ["hello", "world"],
    )
    self.assertEqual(
        openai_handler._normalize_embedding_input([101, 2045]),
        [["101", "2045"]],
    )
    self.assertEqual(
        openai_handler._normalize_embedding_input(
            {"type": "text", "text": "hello"}
        ),
        ["hello"],
    )
    self.assertEqual(
        openai_handler._normalize_embedding_input(
            [{"type": "text", "text": "hello"}]
        ),
        [["hello"]],
    )

    with self.assertRaisesRegex(ValueError, "input cannot be empty"):
      openai_handler._normalize_embedding_input("")

    with self.assertRaisesRegex(ValueError, "input cannot be empty"):
      openai_handler._normalize_embedding_input([])

  def test_embedding_base64_and_l2_normalize(self):
    vec = [3.0, 4.0]
    normalized = openai_handler._l2_normalize(vec)
    self.assertAlmostEqual(normalized[0], 0.6)
    self.assertAlmostEqual(normalized[1], 0.8)

    b64_str = openai_handler._embedding_to_base64([1.0, 2.0])
    self.assertIsInstance(b64_str, str)
    self.assertNotEmpty(b64_str)

  def test_openai_embeddings_success(self):
    endpoint = "/v1/embeddings"
    mock_emb_engine = mock.MagicMock()
    mock_emb_engine.compute_embedding_batch.return_value = [
        mock.MagicMock(embedding=[0.1, 0.2, 0.3]),
        mock.MagicMock(embedding=[0.4, 0.5, 0.6]),
    ]
    mock_get_engine = self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler, "_get_embedding_engine", autospec=True
        )
    )
    mock_get_engine.return_value = mock_emb_engine

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps({
          "model": "embedding-gemma",
          "input": ["hello", "world"],
      }).encode("utf-8")

      req = urllib.request.Request(
          f"http://127.0.0.1:{port}{endpoint}",
          data=data,
          headers={"Content-Type": "application/json"},
      )

      with urllib.request.urlopen(req) as response:
        self.assertEqual(response.getcode(), 200)
        res_body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(res_body["object"], "list")
        self.assertEqual(res_body["model"], "embedding-gemma")
        self.assertLen(res_body["data"], 2)
        self.assertEqual(res_body["data"][0]["object"], "embedding")
        self.assertEqual(res_body["data"][0]["index"], 0)
        self.assertEqual(res_body["data"][0]["embedding"], [0.1, 0.2, 0.3])
        self.assertEqual(res_body["data"][1]["index"], 1)
        self.assertEqual(res_body["data"][1]["embedding"], [0.4, 0.5, 0.6])
        self.assertIn("usage", res_body)
    finally:
      server.shutdown()
      thread.join()

  def test_openai_embeddings_base64_and_dimensions(self):
    mock_emb_engine = mock.MagicMock()
    mock_emb_engine.compute_embedding_batch.return_value = [
        mock.MagicMock(embedding=[3.0, 4.0, 0.0]),
    ]
    mock_get_engine = self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler, "_get_embedding_engine", autospec=True
        )
    )
    mock_get_engine.return_value = mock_emb_engine

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps({
          "model": "embedding-gemma",
          "input": "hello",
          "encoding_format": "base64",
          "dimensions": 2,
      }).encode("utf-8")

      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=data,
          headers={"Content-Type": "application/json"},
      )

      with urllib.request.urlopen(req) as response:
        self.assertEqual(response.getcode(), 200)
        res_body = json.loads(response.read().decode("utf-8"))
        emb = res_body["data"][0]["embedding"]
        self.assertIsInstance(emb, str)
        # Expected vector after slicing to 2 and L2-normalizing [3.0, 4.0] is
        # [0.6, 0.8].
        expected_b64 = openai_handler._embedding_to_base64([0.6, 0.8])
        self.assertEqual(emb, expected_b64)
    finally:
      server.shutdown()
      thread.join()

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_model",
          body={"input": "hello"},
          err_code=400,
      ),
      dict(
          testcase_name="missing_input",
          body={"model": "gemma"},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_encoding_format",
          body={"model": "gemma", "input": "hello", "encoding_format": "xml"},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_dimensions",
          body={"model": "gemma", "input": "hello", "dimensions": -5},
          err_code=400,
      ),
      dict(
          testcase_name="non_int_dimensions",
          body={"model": "gemma", "input": "hello", "dimensions": "invalid"},
          err_code=400,
      ),
      dict(
          testcase_name="bool_dimensions",
          body={"model": "gemma", "input": "hello", "dimensions": True},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_model_parameter",
          body={"model": "gemma,gpu,-1", "input": "hello"},
          err_code=400,
      ),
  )
  def test_openai_embeddings_errors(self, body, err_code):
    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps(body).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=data,
          headers={"Content-Type": "application/json"},
      )

      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req)
      self.assertEqual(cm.exception.code, err_code)
    finally:
      server.shutdown()
      thread.join()

  def test_openai_embeddings_dimensions_exceed_vector_and_inference_error(self):
    mock_emb_engine = mock.MagicMock()
    mock_emb_engine.compute_embedding_batch.return_value = [
        mock.MagicMock(embedding=[0.1, 0.2, 0.3]),
    ]
    mock_get_engine = self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler, "_get_embedding_engine", autospec=True
        )
    )
    mock_get_engine.return_value = mock_emb_engine

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps({
          "model": "embedding-gemma",
          "input": "hello",
          "dimensions": 10,
      }).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=data,
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req)
      self.assertEqual(cm.exception.code, 400)

      mock_emb_engine.compute_embedding_batch.side_effect = RuntimeError(
          "ERROR:\n\u2514 Input sequence length (403) exceeds maximum (128)."
      )
      data_ok = json.dumps({
          "model": "embedding-gemma",
          "input": "hello",
      }).encode("utf-8")
      req_err = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=data_ok,
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm_err:
        urllib.request.urlopen(req_err)
      self.assertEqual(cm_err.exception.code, 500)
    finally:
      server.shutdown()
      thread.join()

  def test_handle_responses_non_streaming_headers_and_body(self):
    handler = mock.MagicMock()
    handler.headers_sent = False
    conv = mock.MagicMock()
    conv.send_message.return_value = mock_litert_lm.Message.from_json(
        {"content": [{"type": "text", "text": "Hello from responses"}]}
    )

    openai_responses._handle_responses(
        handler,
        conv,
        "Say hello",
        False,
        now_str="20260918",
        created_ts=1234567890,
        model_id="gemma3",
    )

    self.assertTrue(handler.headers_sent)
    handler.send_response.assert_called_once_with(200)
    handler.send_header.assert_called_once_with(
        "Content-Type", "application/json"
    )
    handler.end_headers.assert_called_once_with()
    written_bytes = handler.wfile.write.call_args[0][0]
    parsed = json.loads(written_bytes.decode("utf-8"))
    self.assertEqual(parsed["id"], "resp_20260918")
    self.assertEqual(
        parsed["output"][0]["content"][0]["text"], "Hello from responses"
    )

  def test_openai_responses_non_streaming_and_streaming(self):
    mock_conv = mock.MagicMock()
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message.return_value = mock_litert_lm.Message.from_json(
        {"content": [{"type": "text", "text": "Non-streaming answer"}]}
    )
    mock_conv.send_message_async.return_value = [
        mock_litert_lm.Message.from_json(
            {"content": [{"type": "text", "text": "Streamed "}]}
        ),
        mock_litert_lm.Message.from_json(
            {"content": [{"type": "text", "text": "answer"}]}
        ),
    ]
    mock_engine_instance = mock.MagicMock()
    mock_engine_instance.create_conversation.return_value = mock_conv
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # 1. Non-streaming with dict input
      data = json.dumps({
          "model": "gemma3",
          "input": {"role": "user", "content": "Hello"},
          "stream": False,
      }).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=data,
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "application/json")
        body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(
            body["output"][0]["content"][0]["text"], "Non-streaming answer"
        )

      # 2. Streaming
      data_stream = json.dumps({
          "model": "gemma3",
          "input": "Hello",
          "stream": True,
      }).encode("utf-8")
      req_stream = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=data_stream,
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req_stream) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        raw = resp.read().decode("utf-8")
        self.assertIn("event: response.created", raw)
        self.assertIn("event: response.output_text.delta", raw)
        self.assertIn("event: response.completed", raw)
        self.assertIn("data: [DONE]", raw)
    finally:
      server.shutdown()
      thread.join()

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_model",
          body={"input": "hello"},
          err_code=400,
      ),
      dict(
          testcase_name="missing_input",
          body={"model": "gemma3"},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_model_parameter",
          body={"model": "gemma3,gpu,-1", "input": "hello"},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_dict_input",
          body={
              "model": "gemma3",
              "input": {"role": "tool", "tool_call_id": "missing"},
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_thinking_config",
          body={
              "model": "gemma3",
              "input": "hello",
              "reasoning_effort": "bogus",
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_response_format",
          body={
              "model": "gemma3",
              "input": "hello",
              "response_format": "bogus",
          },
          err_code=400,
      ),
  )
  def test_openai_responses_errors(self, body, err_code):
    mock_engine_instance = mock.MagicMock()
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )
    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps(body).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=data,
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req)
      self.assertEqual(cm.exception.code, err_code)
    finally:
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_formatter_and_proxy_tool(self):
    formatter = openai_chat_completions._OpenAIChatCompletionsFormatter(
        now_str="20260918",
        created_ts=1234567890,
        model_id="gemma3",
        include_usage=True,
    )
    tool_delta_bytes = formatter.format_tool_call_delta([{
        "function": {
            "name": "get_weather",
            "arguments": {"location": "NYC"},
        }
    }])
    tool_delta_str = tool_delta_bytes.decode("utf-8")
    self.assertIn("data: ", tool_delta_str)
    payload = json.loads(tool_delta_str[len("data: ") :])
    self.assertEqual(
        payload["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "get_weather",
    )

    usage_bytes = formatter.format_usage(
        {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    )
    self.assertIn('"total_tokens": 8', usage_bytes.decode("utf-8"))

    tool_def = {"type": "function", "function": {"name": "fn"}}
    proxy_tool = openai_chat_completions._ProxyTool(tool_def)
    self.assertEqual(proxy_tool.get_tool_description(), tool_def)
    with self.assertRaises(NotImplementedError):
      proxy_tool.execute({})

  def test_openai_chat_completions_non_streaming_and_streaming(self):
    mock_conv = mock.MagicMock()
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.get_benchmark_info.return_value = mock.MagicMock(
        last_prefill_token_count=10, last_decode_token_count=5
    )
    mock_conv.send_message_async.return_value = [
        mock_litert_lm.Message.from_json(
            {"channels": {"thought": "thinking..."}}
        ),
        mock_litert_lm.Message.from_json(
            {"content": [{"type": "text", "text": "Hello world"}]}
        ),
        mock_litert_lm.Message.from_json({
            "tool_calls": [{
                "function": {
                    "name": "get_weather",
                    "arguments": {"location": "NYC"},
                }
            }]
        }),
    ]
    mock_engine_instance = mock.MagicMock()
    mock_engine_instance.create_conversation.return_value = mock_conv
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # 1. Non-streaming with tools and input fallback (no messages array)
      data = json.dumps({
          "model": "gemma3",
          "input": {"role": "user", "content": "Weather in NYC?"},
          "tools": [{"type": "function", "function": {"name": "get_weather"}}],
          "stream": False,
      }).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=data,
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather",
        )
      self.assertIsNone(
          mock_conv.send_message_async.call_args.kwargs["tool_choice"]
      )

      # 1b. Non-streaming with tool_choice, which is passed with the message.
      data_tool_choice = json.dumps({
          "model": "gemma3",
          "input": {"role": "user", "content": "Weather in NYC?"},
          "tools": [{"type": "function", "function": {"name": "get_weather"}}],
          "tool_choice": "required",
          "stream": False,
      }).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=data_tool_choice,
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
      self.assertEqual(
          mock_conv.send_message_async.call_args.kwargs["tool_choice"],
          "required",
      )

      # 2. Streaming with messages array, include_usage and tool_choice
      data_stream = json.dumps({
          "model": "gemma3",
          "messages": [{"role": "user", "content": "Hi"}],
          "tool_choice": "none",
          "stream": True,
          "stream_options": {"include_usage": True},
      }).encode("utf-8")
      req_stream = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=data_stream,
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req_stream) as resp:
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        raw = resp.read().decode("utf-8")
        self.assertIn("Hello world", raw)
        self.assertIn("get_weather", raw)
        self.assertIn("data: [DONE]", raw)
      self.assertEqual(
          mock_conv.send_message_async.call_args.kwargs["tool_choice"], "none"
      )
    finally:
      server.shutdown()
      thread.join()

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_model",
          body={"messages": [{"role": "user", "content": "hi"}]},
          err_code=400,
      ),
      dict(
          testcase_name="invalid_model_parameter",
          body={
              "model": "gemma3,gpu,-1",
              "messages": [{"role": "user", "content": "hi"}],
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_messages",
          body={
              "model": "gemma3",
              "messages": [{"role": "tool", "tool_call_id": "missing"}],
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_input_dict",
          body={
              "model": "gemma3",
              "input": {"role": "tool", "tool_call_id": "missing"},
          },
          err_code=400,
      ),
      dict(
          testcase_name="missing_messages_and_input",
          body={"model": "gemma3"},
          err_code=400,
      ),
      dict(
          testcase_name="bool_max_completion_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_completion_tokens": True,
          },
          err_code=400,
      ),
      dict(
          testcase_name="non_positive_max_completion_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_completion_tokens": 0,
          },
          err_code=400,
      ),
      dict(
          testcase_name="bool_max_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_tokens": True,
          },
          err_code=400,
      ),
      dict(
          testcase_name="non_positive_max_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_tokens": -5,
          },
          err_code=400,
      ),
      dict(
          testcase_name="string_max_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_tokens": "64",
          },
          err_code=400,
      ),
      dict(
          testcase_name="overflow_max_tokens",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "max_tokens": 2**31,
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_sampler_config",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "temperature": -1.0,
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_thinking_config",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "reasoning_effort": "bogus",
          },
          err_code=400,
      ),
      dict(
          testcase_name="invalid_response_format",
          body={
              "model": "gemma3",
              "messages": [{"role": "user", "content": "hi"}],
              "response_format": "bogus",
          },
          err_code=400,
      ),
  )
  def test_openai_chat_completions_errors(self, body, err_code):
    mock_engine_instance = mock.MagicMock()
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )
    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      data = json.dumps(body).encode("utf-8")
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=data,
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req)
      self.assertEqual(cm.exception.code, err_code)
    finally:
      server.shutdown()
      thread.join()

  def test_openai_handler_headers_sent_and_inference_error(self):
    handler = object.__new__(openai_handler.OpenAIHandler)
    handler._headers_sent = False
    handler.wfile = mock.MagicMock()
    handler.wfile.closed = False
    handler.send_error = mock.MagicMock()

    self.assertFalse(handler.headers_sent)
    handler.headers_sent = True
    self.assertTrue(handler.headers_sent)

    # When headers_sent is False, handle_inference_error sends 500
    handler.headers_sent = False
    handler.handle_inference_error(RuntimeError("failure"), "gemma3", "hi")
    handler.send_error.assert_called_once()
    self.assertEqual(handler.send_error.call_args[0][0], 500)

    # When headers_sent is True, handle_inference_error does not call send_error
    handler.send_error.reset_mock()
    handler.headers_sent = True
    handler.handle_inference_error(RuntimeError("failure"), "gemma3", "hi")
    handler.send_error.assert_not_called()

  def test_cors_request_handler_send_error_sanitizes_reason_phrase(self):
    handler = object.__new__(util.CORSRequestHandler)
    with mock.patch.object(
        http.server.BaseHTTPRequestHandler, "send_error"
    ) as mock_super_send_error:
      handler.send_error(500)
      mock_super_send_error.assert_called_once_with(500, None, None)

      mock_super_send_error.reset_mock()
      raw_msg = "ERROR:\n\u2514 Input sequence length exceeds max."
      handler.send_error(500, raw_msg)
      mock_super_send_error.assert_called_once_with(
          500, "ERROR: ? Input sequence length exceeds max.", raw_msg
      )

      mock_super_send_error.reset_mock()
      handler.send_error(400, "Bad\nLine", "Detailed explain")
      mock_super_send_error.assert_called_once_with(
          400, "Bad Line", "Detailed explain"
      )

  def test_get_or_initialize_server_embedding_engine(self):
    mock_m1 = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m1.exists.return_value = True
    mock_m1.model_path = "/path/to/embedding-model"
    mock_m1.model_id = "embedding-model"

    mock_m2 = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m2.exists.return_value = True
    mock_m2.model_path = "/path/to/embedding-model-2"
    mock_m2.model_id = "embedding-model-2"

    def from_model_id_side_effect(model_id):
      if model_id == "embedding-model":
        return mock_m1
      if model_id == "embedding-model-2":
        return mock_m2
      m = mock.Mock(spec_set=["exists"])
      m.exists.return_value = False
      return m

    mock_model_mod.Model.from_model_id.side_effect = from_model_id_side_effect

    mock_backend = mock.Mock()

    def mock_parse_backend(
        backend, model_obj=None, target_model_types=None, label=None
    ):
      del backend, model_obj, target_model_types
      if label in ("vision", "audio"):
        return None
      return mock_backend

    mock_model_mod.parse_backend.side_effect = mock_parse_backend

    mock_emb_engine_1 = mock.MagicMock()
    mock_emb_engine_2 = mock.MagicMock()

    def emb_engine_side_effect(model_path, **unused_kwargs):
      if "embedding-model-2" in model_path:
        return mock_emb_engine_2
      return mock_emb_engine_1

    with mock.patch.object(
        mock_litert_lm, "EmbeddingEngine", side_effect=emb_engine_side_effect
    ) as mock_emb_engine_cls:
      server = mock.MagicMock(spec=util.LiteRTLMServer)
      server.litert_lm_embedding_engine = None
      server.embedding_model_id = None
      server.embedding_backend = None
      server.embedding_max_num_tokens = None
      server.embedding_vision_backend = None
      server.embedding_audio_backend = None
      server.embedding_engine_cache_key = None

      mock_model_mod.resolve_config_option.reset_mock()

      # 1. First call initializes engine
      engine1 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model"
      )
      self.assertEqual(engine1, mock_emb_engine_1)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model", None, None)
      )
      parse_backend_calls = mock_model_mod.parse_backend.call_count
      resolve_config_calls = mock_model_mod.resolve_config_option.call_count
      self.assertGreater(parse_backend_calls, 0)
      self.assertGreater(resolve_config_calls, 0)

      # 2. Second call returns cached engine via fast path
      mock_model_mod.parse_backend.reset_mock()
      mock_model_mod.resolve_config_option.reset_mock()
      engine2 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model"
      )
      self.assertEqual(engine2, mock_emb_engine_1)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      mock_model_mod.parse_backend.assert_not_called()
      mock_model_mod.resolve_config_option.assert_not_called()

      # 3. Third call: explicit backend="cpu" matches resolved backend.
      # Covers secondary cache hit and updates embedding_engine_cache_key.
      engine3 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model", backend="cpu"
      )
      self.assertEqual(engine3, mock_emb_engine_1)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model", "cpu", None)
      )
      # Primary backend was resolved once, vision/audio were not resolved
      self.assertEqual(mock_model_mod.parse_backend.call_count, 1)

      # 4. Fourth call: switching to "embedding-model-2" re-initializes.
      # Covers server.litert_lm_embedding_engine.close() and
      # embedding_engine_cache_key = None.
      engine4 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model-2"
      )
      self.assertEqual(engine4, mock_emb_engine_2)
      self.assertEqual(mock_emb_engine_cls.call_count, 2)
      mock_emb_engine_1.close.assert_called_once()
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model-2", None, None)
      )
      self.assertEqual(server.embedding_model_id, "embedding-model-2")

  def test_get_or_initialize_server_embedding_engine_max_num_tokens(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/embedding-model"
    mock_m.model_id = "embedding-model"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: (
            8192 if value is None and config_key == "max_num_tokens" else value
        )
    )

    mock_emb_engine_1 = mock.MagicMock()
    mock_emb_engine_2 = mock.MagicMock()

    with mock.patch.object(
        mock_litert_lm,
        "EmbeddingEngine",
        side_effect=[mock_emb_engine_1, mock_emb_engine_2],
    ) as mock_emb_engine_cls:
      server = mock.MagicMock(spec=util.LiteRTLMServer)
      server.litert_lm_embedding_engine = None
      server.embedding_model_id = None
      server.embedding_backend = None
      server.embedding_max_num_tokens = None
      server.embedding_vision_backend = None
      server.embedding_audio_backend = None
      server.embedding_engine_cache_key = None

      # 1. Config-resolved max_num_tokens (8192) propagates to max_input_length.
      engine1 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model"
      )
      self.assertEqual(engine1, mock_emb_engine_1)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      _, kwargs1 = mock_emb_engine_cls.call_args
      self.assertEqual(kwargs1.get("max_input_length"), 8192)
      self.assertEqual(server.embedding_max_num_tokens, 8192)
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model", None, None)
      )

      # 2. Explicit max_num_tokens=8192 matches resolved config value (secondary
      # cache hit without re-initializing).
      engine2 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model", max_num_tokens=8192
      )
      self.assertEqual(engine2, mock_emb_engine_1)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model", None, 8192)
      )

      # 3. Changing max_num_tokens to 2048 closes old engine and re-initializes.
      engine3 = util.get_or_initialize_server_embedding_engine(
          server, model_id="embedding-model", max_num_tokens=2048
      )
      self.assertEqual(engine3, mock_emb_engine_2)
      self.assertEqual(mock_emb_engine_cls.call_count, 2)
      mock_emb_engine_1.close.assert_called_once()
      _, kwargs3 = mock_emb_engine_cls.call_args
      self.assertEqual(kwargs3.get("max_input_length"), 2048)
      self.assertEqual(server.embedding_max_num_tokens, 2048)
      self.assertEqual(
          server.embedding_engine_cache_key, ("embedding-model", None, 2048)
      )

  def test_openai_embeddings_propagates_max_num_tokens(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/embedding-gemma"
    mock_m.model_id = "embedding-gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: (
            4096 if value is None and config_key == "max_num_tokens" else value
        )
    )

    mock_emb_engine_1 = mock.MagicMock()
    mock_emb_engine_1.compute_embedding_batch.return_value = [
        mock.MagicMock(embedding=[0.1, 0.2]),
    ]
    mock_emb_engine_2 = mock.MagicMock()
    mock_emb_engine_2.compute_embedding_batch.return_value = [
        mock.MagicMock(embedding=[0.3, 0.4]),
    ]
    mock_emb_engine_cls = self.enter_context(
        mock.patch.object(
            mock_litert_lm,
            "EmbeddingEngine",
            side_effect=[mock_emb_engine_1, mock_emb_engine_2],
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # 1. Request without inline token override uses config max_num_tokens.
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=json.dumps({
              "model": "embedding-gemma",
              "input": "hello",
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as resp1:
        self.assertEqual(resp1.getcode(), 200)
      self.assertEqual(mock_emb_engine_cls.call_count, 1)
      self.assertEqual(
          mock_emb_engine_cls.call_args.kwargs.get("max_input_length"), 4096
      )

      # 2. Request with inline model parameter "embedding-gemma,gpu,8192"
      # overrides config and re-initializes EmbeddingEngine.
      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/embeddings",
          data=json.dumps({
              "model": "embedding-gemma,gpu,8192",
              "input": "hello",
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as resp2:
        self.assertEqual(resp2.getcode(), 200)
      self.assertEqual(mock_emb_engine_cls.call_count, 2)
      mock_emb_engine_1.close.assert_called_once()
      self.assertEqual(
          mock_emb_engine_cls.call_args.kwargs.get("max_input_length"), 8192
      )
    finally:
      if server.litert_lm_embedding_engine is not None:
        server.litert_lm_embedding_engine.close()
      server.shutdown()
      thread.join()

  def test_openai_models_listing_and_errors(self):
    m1 = mock.Mock(spec_set=["model_id", "model_path"])
    m1.model_id = "m1"
    m1.model_path = "/path/to/m1"
    m2 = mock.Mock(spec_set=["model_id", "model_path"])
    m2.model_id = "m2"
    m2.model_path = "/path/to/m2"
    mock_model_mod.Model.get_all_models.return_value = [m1, m2]

    def _getmtime_side_effect(p):
      if p == "/path/to/m1":
        return 1000
      raise OSError("missing")

    self.enter_context(
        mock.patch.object(
            openai_models.os.path, "getmtime", side_effect=_getmtime_side_effect
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
      with urllib.request.urlopen(req) as resp:
        self.assertEqual(resp.status, 200)
        body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(body["data"][0]["created"], 1000)
        self.assertEqual(body["data"][1]["created"], 0)

      # GET 404
      with self.assertRaises(urllib.error.HTTPError) as cm_get:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/unknown")
      self.assertEqual(cm_get.exception.code, 404)

      # POST 404
      req_post_404 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/unknown", data=b"{}"
      )
      with self.assertRaises(urllib.error.HTTPError) as cm_post:
        urllib.request.urlopen(req_post_404)
      self.assertEqual(cm_post.exception.code, 404)

      # POST invalid JSON -> 400
      req_bad_json = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=b"not-json",
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm_json:
        urllib.request.urlopen(req_bad_json)
      self.assertEqual(cm_json.exception.code, 400)

      # GET /v1/models exception -> 500
      mock_model_mod.Model.get_all_models.side_effect = RuntimeError("fail")
      with self.assertRaises(urllib.error.HTTPError) as cm_500:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models")
      self.assertEqual(cm_500.exception.code, 500)
    finally:
      mock_model_mod.Model.get_all_models.side_effect = None
      server.shutdown()
      server.server_close()
      thread.join()

  def test_openai_embeddings_multimodal_content_parts(self):
    self.assertEqual(openai_embeddings.l2_normalize([0.0, 0.0]), [0.0, 0.0])
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aGVsbG8="},
        })
    )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "image_url", "image_url": {"url": "file:///tmp/test.png"}}
        )
    )
    with self.assertRaises(ValueError):
      openai_embeddings._parse_embedding_content_part(
          {"type": "image_url", "image_url": {"url": "data:image/png,raw"}}
      )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "input_audio", "input_audio": {"data": "aGVsbG8="}}
        )
    )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "image", "blob": "aGVsbG8="}
        )
    )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "image", "path": "/tmp/a.png"}
        )
    )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "audio", "blob": "aGVsbG8="}
        )
    )
    self.assertIsNotNone(
        openai_embeddings._parse_embedding_content_part(
            {"type": "audio", "path": "/tmp/a.wav"}
        )
    )
    with self.assertRaises(ValueError):
      openai_embeddings._parse_embedding_content_part({"type": "unknown"})
    with self.assertRaises(ValueError):
      openai_embeddings._parse_embedding_content_part(12.34)
    self.assertEqual(
        openai_embeddings.normalize_embedding_input([[1, 2], [3, 4]]),
        [["1", "2"], ["3", "4"]],
    )
    with self.assertRaises(ValueError):
      openai_embeddings.normalize_embedding_input(12345)

  def test_openai_common_multimodal_and_thinking(self):
    self.assertIsNotNone(
        openai_common.parse_thinking_config({"reasoning_effort": "none"})
    )
    for effort in ("minimal", "low", "medium", "high", "xhigh"):
      self.assertIsNotNone(
          openai_common.parse_thinking_config({"reasoning_effort": effort})
      )
    with self.assertRaises(ValueError):
      openai_common.parse_thinking_config({"reasoning_effort": 123})

    assistant_msg = {
        "role": "assistant",
        "content": "thinking",
        "tool_calls": [{
            "id": "call_1",
            "function": {"name": "search", "arguments": '{"q": "test"}'},
        }],
    }
    translated_assistant = openai_common.translate_openai_message(assistant_msg)
    self.assertEqual(
        translated_assistant["tool_calls"][0]["function"]["arguments"],
        {"q": "test"},
    )

    multimodal_msg = {
        "role": "user",
        "content": [
            "raw_string_part",
            {"type": "text", "text": "Look at this"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,aGVsbG8="},
            },
            {
                "type": "image_url",
                "image_url": {"url": "file:///tmp/test.png"},
            },
            {
                "type": "input_audio",
                "input_audio": {"data": "aGVsbG8="},
            },
            {"type": "custom", "value": 42},
        ],
    }
    translated_user = openai_common.translate_openai_message(multimodal_msg)
    self.assertLen(translated_user["content"], 6)
    self.assertEqual(
        translated_user["content"][2], {"type": "image", "blob": "aGVsbG8="}
    )
    self.assertEqual(
        translated_user["content"][3],
        {"type": "image", "path": "/tmp/test.png"},
    )
    self.assertEqual(
        translated_user["content"][4], {"type": "audio", "blob": "aGVsbG8="}
    )

    with self.assertRaises(ValueError):
      openai_common.translate_openai_message({
          "role": "user",
          "content": [{
              "type": "image_url",
              "image_url": {"url": "data:image/png,notbase64"},
          }],
      })

  def test_openai_chat_completions_conversation_cache_hit_non_streaming(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    type(mock_conv).token_count = mock.PropertyMock(side_effect=[15, 30])
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.side_effect = [
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Hi there!"}],
            })
        ]),
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "I am doing great!"}],
            })
        ]),
    ]
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # Turn 1: initial message
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [{"role": "user", "content": "Hello"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        self.assertEqual(response.getcode(), 200)
        res1 = json.loads(response.read().decode("utf-8"))
        self.assertEqual(res1["choices"][0]["message"]["content"], "Hi there!")
        self.assertEqual(res1["usage"]["prompt_tokens"], 10)
        self.assertEqual(
            res1["usage"]["prompt_tokens_details"], {"cached_tokens": 0}
        )

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertIs(server.litert_lm_conversation, mock_conv)
      mock_conv.__exit__.assert_not_called()

      # Turn 2: continuing the same conversation
      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [
                  {"role": "user", "content": "Hello"},
                  {"role": "assistant", "content": "Hi there!"},
                  {"role": "user", "content": "How are you?"},
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        self.assertEqual(response.getcode(), 200)
        res2 = json.loads(response.read().decode("utf-8"))
        self.assertEqual(
            res2["choices"][0]["message"]["content"], "I am doing great!"
        )
        self.assertEqual(res2["usage"]["prompt_tokens"], 25)
        self.assertEqual(
            res2["usage"]["prompt_tokens_details"], {"cached_tokens": 15}
        )

      # Reused cached conversation without creating a second one.
      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertEqual(mock_conv.send_message_async.call_count, 2)
      self.assertEqual(
          mock_conv.send_message_async.call_args_list[1].args[0],
          {"role": "user", "content": "How are you?"},
      )
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_conversation_cache_hit_streaming(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.side_effect = [
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Streamed "}],
            }),
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "reply"}],
            }),
        ]),
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Second streamed reply"}],
            })
        ]),
    ]
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "stream": True,
              "messages": [{"role": "user", "content": "Hi"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        self.assertEqual(response.getcode(), 200)
        _ = response.read().decode("utf-8")

      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "stream": True,
              "messages": [
                  {"role": "user", "content": "Hi"},
                  {"role": "assistant", "content": "Streamed reply"},
                  {"role": "user", "content": "Follow up"},
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        self.assertEqual(response.getcode(), 200)
        _ = response.read().decode("utf-8")

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertEqual(mock_conv.send_message_async.call_count, 2)
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_conversation_cache_hit_tool_calling(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.side_effect = [
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "tool_calls": [{
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Taipei"},
                    }
                }],
            })
        ]),
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "It is sunny in Taipei."}],
            })
        ]),
    ]
    mock_litert_lm.Engine.return_value = mock_engine_instance

    tools_spec = [{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {}},
    }]

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "tools": tools_spec,
              "messages": [{"role": "user", "content": "Weather in Taipei?"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        res1 = json.loads(response.read().decode("utf-8"))
        assistant_msg = res1["choices"][0]["message"]
        tc_id = assistant_msg["tool_calls"][0]["id"]

      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "tools": tools_spec,
              "messages": [
                  {"role": "user", "content": "Weather in Taipei?"},
                  assistant_msg,
                  {
                      "role": "tool",
                      "tool_call_id": tc_id,
                      "content": "Sunny, 28C",
                  },
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        res2 = json.loads(response.read().decode("utf-8"))
        self.assertEqual(
            res2["choices"][0]["message"]["content"], "It is sunny in Taipei."
        )

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertEqual(mock_conv.send_message_async.call_count, 2)
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_conversation_cache_miss_closes_old(self):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv1 = mock.MagicMock()
    mock_conv1.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv1.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_conv2 = mock.MagicMock()
    mock_conv2.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv2.get_benchmark_info.return_value.last_decode_token_count = 5
    cm1 = mock.MagicMock()
    cm1.__enter__.return_value = mock_conv1
    cm2 = mock.MagicMock()
    cm2.__enter__.return_value = mock_conv2
    mock_engine_instance.create_conversation.side_effect = [cm1, cm2]

    mock_conv1.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "First"}],
        })
    ])
    mock_conv2.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "Second"}],
        })
    ])
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [{"role": "user", "content": "Topic A"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        self.assertEqual(response.getcode(), 200)

      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [{"role": "user", "content": "Unrelated Topic B"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        self.assertEqual(response.getcode(), 200)

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 2)
      mock_conv1.__exit__.assert_called_once_with(None, None, None)
      self.assertIs(server.litert_lm_conversation, mock_conv2)
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_conversation_cache_hit_multiple_tool_calls(
      self,
  ):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.side_effect = [
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Taipei"},
                        }
                    },
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Tokyo"},
                        }
                    },
                ],
            })
        ]),
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Sunny in Taipei, rainy in Tokyo."}
                ],
            })
        ]),
    ]
    mock_litert_lm.Engine.return_value = mock_engine_instance

    tools_spec = [{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {}},
    }]

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "tools": tools_spec,
              "messages": [
                  {"role": "user", "content": "Weather in Taipei and Tokyo?"}
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        res1 = json.loads(response.read().decode("utf-8"))
        assistant_msg = res1["choices"][0]["message"]
        tc_id_1 = assistant_msg["tool_calls"][0]["id"]
        tc_id_2 = assistant_msg["tool_calls"][1]["id"]

      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "tools": tools_spec,
              "messages": [
                  {"role": "user", "content": "Weather in Taipei and Tokyo?"},
                  assistant_msg,
                  {
                      "role": "tool",
                      "tool_call_id": tc_id_1,
                      "content": "Sunny, 28C",
                  },
                  {
                      "role": "tool",
                      "tool_call_id": tc_id_2,
                      "content": "Rainy, 18C",
                  },
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        res2 = json.loads(response.read().decode("utf-8"))
        self.assertEqual(
            res2["choices"][0]["message"]["content"],
            "Sunny in Taipei, rainy in Tokyo.",
        )

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertEqual(mock_conv.send_message_async.call_count, 2)
      self.assertEqual(
          mock_conv.send_message_async.call_args_list[1].args[0],
          {
              "role": "tool",
              "content": [
                  {
                      "type": "tool_response",
                      "name": "get_weather",
                      "response": "Sunny, 28C",
                  },
                  {
                      "type": "tool_response",
                      "name": "get_weather",
                      "response": "Rainy, 18C",
                  },
              ],
          },
      )
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_chat_completions_conversation_cache_hit_extra_assistant_fields(
      self,
  ):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.side_effect = [
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello!"}],
            })
        ]),
        iter([
            mock_litert_lm.Message.from_json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Follow-up reply"}],
            })
        ]),
    ]
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req1 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [{"role": "user", "content": "Hi"}],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req1) as response:
        self.assertEqual(response.getcode(), 200)

      req2 = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps({
              "model": "gemma",
              "messages": [
                  {"role": "user", "content": "Hi"},
                  {
                      "role": "assistant",
                      "content": "Hello!",
                      "refusal": None,
                      "tool_calls": None,
                      "reasoning_content": "Some thoughts",
                  },
                  {"role": "user", "content": "Next turn"},
              ],
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req2) as response:
        self.assertEqual(response.getcode(), 200)

      self.assertEqual(mock_engine_instance.create_conversation.call_count, 1)
      self.assertEqual(mock_conv.send_message_async.call_count, 2)
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  def test_openai_stream_client_disconnect_cancels_process(self):
    handler = object.__new__(openai_handler.OpenAIHandler)
    handler._headers_sent = False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.wfile = mock.Mock()
    handler.wfile.write.side_effect = [None, BrokenPipeError("Broken pipe")]

    mock_conv = mock.create_autospec(
        interfaces.AbstractConversation, instance=True
    )
    mock_conv.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "chunk1"}],
        }),
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "chunk2"}],
        }),
    ])
    mock_formatter = mock.create_autospec(
        openai_common.OpenAIStreamFormatter, instance=True
    )
    mock_formatter.format_initial.return_value = b"data: init\n\n"
    mock_formatter.format_delta.return_value = b"data: chunk1\n\n"

    result = handler.stream_response(mock_conv, "hello", mock_formatter)

    self.assertIsNone(result)
    mock_conv.cancel_process.assert_called_once_with()
    mock_formatter.format_error.assert_not_called()

  def test_gemini_stream_client_disconnect_cancels_process(self):
    handler = object.__new__(gemini_handler.GeminiHandler)
    handler._headers_sent = False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.wfile = mock.Mock()
    handler.wfile.write.side_effect = BrokenPipeError("Broken pipe")
    handler._parse_request_body = mock.Mock(
        return_value={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}
    )

    mock_conv = mock.create_autospec(
        interfaces.AbstractConversation, instance=True
    )
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "chunk1"}],
        })
    ])
    mock_engine_instance = mock.create_autospec(
        interfaces.AbstractEngine, instance=True
    )
    mock_engine_instance.create_conversation.return_value = mock_conv
    handler._get_engine = mock.Mock(return_value=mock_engine_instance)

    match = gemini_handler.STREAM_GEN_CONTENT_RE.fullmatch(
        "/v1beta/models/gemma:streamGenerateContent"
    )
    self.assertIsNotNone(match)
    handler._handle_stream_generate_content(match)

    mock_conv.cancel_process.assert_called_once_with()

  def test_gemini_stream_unexpected_error_cancels_process(self):
    handler = object.__new__(gemini_handler.GeminiHandler)
    handler._headers_sent = False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.wfile = mock.Mock()
    handler._parse_request_body = mock.Mock(
        return_value={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}
    )
    handler._handle_inference_error = mock.Mock()

    def _failing_stream():
      yield mock_litert_lm.Message.from_json({
          "role": "assistant",
          "content": [{"type": "text", "text": "chunk1"}],
      })
      raise RuntimeError("inference boom")

    mock_conv = mock.create_autospec(
        interfaces.AbstractConversation, instance=True
    )
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message_async.return_value = _failing_stream()
    mock_engine_instance = mock.create_autospec(
        interfaces.AbstractEngine, instance=True
    )
    mock_engine_instance.create_conversation.return_value = mock_conv
    handler._get_engine = mock.Mock(return_value=mock_engine_instance)

    match = gemini_handler.STREAM_GEN_CONTENT_RE.fullmatch(
        "/v1beta/models/gemma:streamGenerateContent"
    )
    self.assertIsNotNone(match)
    handler._handle_stream_generate_content(match)

    mock_conv.cancel_process.assert_called_once_with()
    handler._handle_inference_error.assert_called_once()
    self.assertIsInstance(
        handler._handle_inference_error.call_args.args[0], RuntimeError
    )

  def test_gemini_stream_normal_completion(self):
    handler = object.__new__(gemini_handler.GeminiHandler)
    handler._headers_sent = False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.wfile = mock.Mock()
    handler._parse_request_body = mock.Mock(
        return_value={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}
    )

    mock_conv = mock.create_autospec(
        interfaces.AbstractConversation, instance=True
    )
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello"}],
        }),
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "finish_reason": "stop",
            "executor_stats": None,
        }),
    ])
    mock_engine_instance = mock.create_autospec(
        interfaces.AbstractEngine, instance=True
    )
    mock_engine_instance.create_conversation.return_value = mock_conv
    handler._get_engine = mock.Mock(return_value=mock_engine_instance)

    match = gemini_handler.STREAM_GEN_CONTENT_RE.fullmatch(
        "/v1beta/models/gemma:streamGenerateContent"
    )
    self.assertIsNotNone(match)
    handler._handle_stream_generate_content(match)

    mock_conv.cancel_process.assert_not_called()
    self.assertEqual(handler.wfile.write.call_count, 2)
    self.assertIn(
        b'"text": "Hello"', handler.wfile.write.call_args_list[0].args[0]
    )
    self.assertIn(
        b'"finishReason": "STOP"',
        handler.wfile.write.call_args_list[1].args[0],
    )

  @parameterized.named_parameters(
      dict(testcase_name="absent", body={}, expected=None),
      dict(testcase_name="none", body={"max_tokens": None}, expected=None),
      dict(testcase_name="positive", body={"max_tokens": 64}, expected=64),
      dict(
          testcase_name="max_int32",
          body={"max_tokens": 2**31 - 1},
          expected=2**31 - 1,
      ),
  )
  def test_parse_positive_int_param_valid(self, body, expected):
    self.assertEqual(
        openai_common.parse_positive_int_param(body, "max_tokens"), expected
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="bool_true",
          value=True,
          err_msg="max_tokens must be an integer",
      ),
      dict(
          testcase_name="bool_false",
          value=False,
          err_msg="max_tokens must be an integer",
      ),
      dict(
          testcase_name="string",
          value="64",
          err_msg="max_tokens must be an integer",
      ),
      dict(
          testcase_name="float",
          value=12.5,
          err_msg="max_tokens must be an integer",
      ),
      dict(
          testcase_name="zero",
          value=0,
          err_msg="max_tokens must be a positive 32-bit integer",
      ),
      dict(
          testcase_name="negative",
          value=-10,
          err_msg="max_tokens must be a positive 32-bit integer",
      ),
      dict(
          testcase_name="int32_overflow",
          value=2**31,
          err_msg="max_tokens must be a positive 32-bit integer",
      ),
  )
  def test_parse_positive_int_param_invalid(self, value, err_msg):
    with self.assertRaisesRegex(ValueError, err_msg):
      openai_common.parse_positive_int_param(
          {"max_tokens": value}, "max_tokens"
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="max_tokens_non_stream",
          extra_body={"max_tokens": 64},
          stream=False,
          expected_max_output_tokens=64,
      ),
      dict(
          testcase_name="max_tokens_stream",
          extra_body={"max_tokens": 64},
          stream=True,
          expected_max_output_tokens=64,
      ),
      dict(
          testcase_name="max_completion_tokens_only",
          extra_body={"max_completion_tokens": 32},
          stream=False,
          expected_max_output_tokens=32,
      ),
      dict(
          testcase_name="max_completion_tokens_overrides_max_tokens",
          extra_body={"max_completion_tokens": 32, "max_tokens": 64},
          stream=False,
          expected_max_output_tokens=32,
      ),
  )
  def test_openai_chat_completions_max_tokens_forwarding(
      self, extra_body, stream, expected_max_output_tokens
  ):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_conv.get_benchmark_info.return_value.last_prefill_token_count = 10
    mock_conv.get_benchmark_info.return_value.last_decode_token_count = 5
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    mock_conv.send_message_async.return_value = iter([
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
        })
    ])
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      payload = {
          "model": "gemma",
          "messages": [{"role": "user", "content": "Hi"}],
          "stream": stream,
          **extra_body,
      }
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/chat/completions",
          data=json.dumps(payload).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as response:
        self.assertEqual(response.getcode(), 200)
        response.read()

      self.assertEqual(
          mock_conv.send_message_async.call_args.kwargs["max_output_tokens"],
          expected_max_output_tokens,
      )
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()

  @parameterized.named_parameters(
      dict(testcase_name="non_stream", stream=False),
      dict(testcase_name="stream", stream=True),
  )
  def test_openai_responses_max_output_tokens_forwarding(self, stream):
    mock_m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    mock_m.exists.return_value = True
    mock_m.model_path = "/path/to/gemma"
    mock_m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = mock_m

    mock_engine_instance = mock.MagicMock()
    mock_conv = mock.MagicMock()
    mock_engine_instance.create_conversation.return_value.__enter__.return_value = (
        mock_conv
    )
    msg = mock_litert_lm.Message.from_json({
        "role": "assistant",
        "content": [{"type": "text", "text": "Hi"}],
    })
    mock_conv.send_message.return_value = msg
    mock_conv.send_message_async.return_value = iter([msg])
    mock_litert_lm.Engine.return_value = mock_engine_instance

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=json.dumps({
              "model": "gemma",
              "input": "Hello",
              "stream": stream,
              "max_output_tokens": 48,
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req) as response:
        self.assertEqual(response.getcode(), 200)
        response.read()

      if stream:
        self.assertEqual(
            mock_conv.send_message_async.call_args.kwargs["max_output_tokens"],
            48,
        )
      else:
        self.assertEqual(
            mock_conv.send_message.call_args.kwargs["max_output_tokens"], 48
        )
    finally:
      server.shutdown()
      thread.join()

  def test_openai_responses_invalid_max_output_tokens(self):
    mock_engine_instance = mock.MagicMock()
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )
    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=json.dumps({
              "model": "gemma",
              "input": "Hello",
              "max_output_tokens": 0,
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req)
      self.assertEqual(cm.exception.code, 400)
    finally:
      server.shutdown()
      thread.join()

  def test_openai_responses_incomplete_on_max_tokens(self):
    mock_conv = mock.MagicMock()
    mock_conv.__enter__.return_value = mock_conv
    mock_conv.__exit__.return_value = False
    mock_conv.send_message.return_value = mock_litert_lm.Message.from_json({
        "role": "assistant",
        "content": [{"type": "text", "text": "Partial"}],
        "finish_reason": "max_tokens",
    })
    mock_conv.send_message_async.return_value = [
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "content": [{"type": "text", "text": "Partial"}],
        }),
        mock_litert_lm.Message.from_json({
            "role": "assistant",
            "finish_reason": "max_tokens",
        }),
    ]
    mock_engine_instance = mock.MagicMock()
    mock_engine_instance.create_conversation.return_value = mock_conv
    self.enter_context(
        mock.patch.object(
            openai_handler.OpenAIHandler,
            "_get_engine",
            return_value=mock_engine_instance,
        )
    )

    server = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
      # Non-streaming /v1/responses
      req_sync = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=json.dumps({
              "model": "gemma3-1b,gpu",
              "input": "Hello",
              "stream": False,
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req_sync) as resp:
        self.assertEqual(resp.status, 200)
        body = json.loads(resp.read().decode("utf-8"))
      self.assertEqual(body["status"], "incomplete")
      self.assertEqual(
          body["incomplete_details"], {"reason": "max_output_tokens"}
      )
      self.assertEqual(body["output"][0]["status"], "incomplete")
      self.assertEqual(body["output"][0]["content"][0]["text"], "Partial")

      # Streaming /v1/responses
      req_stream = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/responses",
          data=json.dumps({
              "model": "gemma3-1b,gpu",
              "input": "Hello",
              "stream": True,
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req_stream) as resp:
        self.assertEqual(resp.status, 200)
        raw = resp.read().decode("utf-8")
      self.assertIn("event: response.incomplete", raw)
      self.assertIn('"status": "incomplete"', raw)
      self.assertIn('"reason": "max_output_tokens"', raw)
    finally:
      server.close_conversation()
      server.shutdown()
      thread.join()


def _wait_until(predicate: Any, timeout: float = 5.0) -> bool:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if predicate():
      return True
    time.sleep(0.01)
  return predicate()


class WorkerPoolTest(parameterized.TestCase):
  """Tests for the threaded server, --workers, --idle-unload and health."""

  def setUp(self):
    super().setUp()
    mock_litert_lm.Engine.reset_mock()  # pyrefly: ignore[missing-attribute]
    mock_model_mod.Model.from_model_id.reset_mock()
    mock_model_mod.Model.from_model_id.side_effect = None
    mock_model_mod.Model.from_model_reference.reset_mock()
    mock_model_mod.Model.from_model_reference.side_effect = (
        _from_model_reference
    )
    mock_model_mod.Model.get_all_models.reset_mock()
    mock_model_mod.Model.get_all_models.side_effect = None
    mock_model_mod.Model.get_all_models.return_value = []
    mock_model_mod.parse_backend.reset_mock()
    mock_model_mod.parse_backend.return_value = interfaces.Backend.CPU()
    mock_model_mod.resolve_config_option.reset_mock()
    mock_model_mod.resolve_config_option.side_effect = (
        lambda value, model_obj, config_key, label=None: value
    )
    mock_model_mod.resolve_kv_cache_type.return_value = None
    mock_model_mod.resolve_kv_cache_type.side_effect = None
    m = mock.Mock(spec_set=["exists", "model_path", "model_id"])
    m.exists.return_value = True
    m.model_path = "/path/to/gemma"
    m.model_id = "gemma"
    mock_model_mod.Model.from_model_id.return_value = m

    # Every Engine() call builds a new fake engine. Generation blocks until
    # `self.release` is set and records when it started.
    self.release = threading.Event()
    self.started: list[float] = []
    self.engines: list[Any] = []

    def make_engine(*args: Any, **kwargs: Any) -> Any:
      del args, kwargs
      engine = mock.MagicMock()
      engine.__enter__.return_value = engine

      def create_conversation(**kwargs: Any) -> Any:
        del kwargs
        conv = mock.MagicMock()
        info = conv.get_benchmark_info.return_value
        info.last_prefill_token_count = 3
        info.last_decode_token_count = 2
        type(conv).token_count = mock.PropertyMock(return_value=5)

        def send(*args: Any, **kwargs: Any) -> Any:
          del args, kwargs
          self.started.append(time.monotonic())
          self.release.wait(10)
          return iter([
              mock_litert_lm.Message.from_json({
                  "role": "assistant",
                  "content": [{"type": "text", "text": "ok"}],
              })
          ])

        conv.send_message_async.side_effect = send
        ctx = mock.MagicMock()
        ctx.__enter__.return_value = conv
        return ctx

      engine.create_conversation.side_effect = create_conversation
      self.engines.append(engine)
      return engine

    mock_litert_lm.Engine.side_effect = make_engine  # pyrefly: ignore[missing-attribute]
    self.addCleanup(setattr, mock_litert_lm.Engine, "side_effect", None)

  def _start(self, **kwargs: Any) -> util.LiteRTLMServer:
    server = util.LiteRTLMServer(
        ("127.0.0.1", 0), openai_handler.OpenAIHandler, **kwargs
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
      self.release.set()
      server.shutdown()
      thread.join()
      server.close_all_engines()
      server.server_close()

    self.addCleanup(stop)
    return server

  def _chat(
      self, server: util.LiteRTLMServer, messages: list[dict[str, Any]]
  ) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
        data=json.dumps({"model": "gemma", "messages": messages}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
      return json.loads(resp.read().decode("utf-8"))

  def _chat_in_thread(
      self, server: util.LiteRTLMServer, text: str
  ) -> tuple[threading.Thread, list[Any]]:
    out: list[Any] = []
    thread = threading.Thread(
        target=lambda: out.append(
            self._chat(server, [{"role": "user", "content": text}])
        ),
        daemon=True,
    )
    thread.start()
    return thread, out

  def _get(self, server: util.LiteRTLMServer, path: str) -> Any:
    url = f"http://127.0.0.1:{server.server_port}{path}"
    with urllib.request.urlopen(url, timeout=2) as resp:
      self.assertEqual(resp.status, 200)
      return json.loads(resp.read().decode("utf-8"))

  def test_health_answers_while_a_generation_runs(self):
    server = self._start()
    thread, out = self._chat_in_thread(server, "Hello")
    self.assertTrue(_wait_until(lambda: len(self.started) == 1))

    health = self._get(server, "/health")
    self.assertEqual(health["busy"], 1)
    self.assertLen(health["workers"], 1)
    self.assertEqual(health["workers"][0]["model"], "gemma")
    self.assertEqual(self._get(server, "/v1/models")["data"], [])

    self.release.set()
    thread.join(10)
    self.assertEqual(out[0]["choices"][0]["message"]["content"], "ok")
    self.assertEqual(server.status()["busy"], 0)

  def test_one_worker_queues_requests(self):
    server = self._start()
    first, _ = self._chat_in_thread(server, "one")
    self.assertTrue(_wait_until(lambda: len(self.started) == 1))
    second, _ = self._chat_in_thread(server, "two")
    self.assertTrue(_wait_until(lambda: server.status()["waiting"] == 1))
    self.assertLen(self.started, 1)

    self.release.set()
    first.join(10)
    second.join(10)
    self.assertLen(self.started, 2)
    self.assertLen(self.engines, 1)

  def test_two_workers_generate_in_parallel(self):
    server = self._start(workers=2)
    first, out1 = self._chat_in_thread(server, "one")
    second, out2 = self._chat_in_thread(server, "two")
    # Both generations are running before either is allowed to finish.
    self.assertTrue(_wait_until(lambda: len(self.started) == 2))
    self.assertEqual(server.status()["busy"], 2)

    self.release.set()
    first.join(10)
    second.join(10)
    self.assertLen(out1, 1)
    self.assertLen(out2, 1)
    self.assertLen(self.engines, 2)
    self.assertIsNotNone(server.slots[0].litert_lm_engine)
    self.assertIsNotNone(server.slots[1].litert_lm_engine)

  def test_each_worker_keeps_its_own_conversation(self):
    self.release.set()
    server = self._start(workers=2)
    server.preload("gemma")
    self.assertLen(self.engines, 2)

    self._chat(server, [{"role": "user", "content": "Hello"}])
    self._chat(server, [{"role": "user", "content": "Something else"}])
    self._chat(
        server,
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "And then?"},
        ],
    )
    # The third request continued the first conversation on its worker
    # instead of prefilling it again.
    created = sorted(e.create_conversation.call_count for e in self.engines)
    self.assertEqual(created, [1, 1])

  def test_idle_unload_frees_the_engine_and_the_next_request_reloads(self):
    self.release.set()
    server = self._start(idle_unload_seconds=1800)
    self._chat(server, [{"role": "user", "content": "Hello"}])
    engine = server.litert_lm_engine
    self.assertIsNotNone(engine)

    self.assertEqual(server.unload_idle_engines(time.monotonic() + 60), 0)
    self.assertEqual(server.unload_idle_engines(time.monotonic() + 1801), 1)
    engine.__exit__.assert_called_once()
    self.assertIsNone(server.litert_lm_engine)
    self.assertIsNone(server.litert_lm_conversation)
    self.assertIsNone(self._get(server, "/health")["workers"][0]["model"])

    self._chat(server, [{"role": "user", "content": "Hello again"}])
    self.assertLen(self.engines, 2)
    self.assertIsNotNone(server.litert_lm_engine)

  def test_idle_unload_skips_a_busy_worker_and_is_off_by_default(self):
    server = self._start(idle_unload_seconds=60)
    thread, _ = self._chat_in_thread(server, "Hello")
    self.assertTrue(_wait_until(lambda: len(self.started) == 1))
    self.assertEqual(server.unload_idle_engines(time.monotonic() + 3600), 0)
    self.release.set()
    thread.join(10)

    off = util.LiteRTLMServer(("127.0.0.1", 0), openai_handler.OpenAIHandler)
    self.addCleanup(off.server_close)
    off.litert_lm_engine = mock.MagicMock()
    self.assertEqual(off.unload_idle_engines(time.monotonic() + 10**6), 0)

  def test_models_reply_to_a_closed_socket_is_not_an_error(self):
    handler = mock.MagicMock()
    handler.wfile.write.side_effect = BrokenPipeError()
    with mock.patch.object(openai_models.click, "echo") as echo:
      openai_models.handle_get_models(handler)
    handler.send_error.assert_not_called()
    echo.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="quiet", verbose=False, logged=False),
      dict(testcase_name="verbose", verbose=True, logged=True),
  )
  def test_health_checks_in_the_access_log(self, verbose, logged):
    server = self._start(verbose=verbose)
    with mock.patch.object(
        http.server.BaseHTTPRequestHandler, "log_message"
    ) as log:
      self._get(server, "/v1/models")
      self._get(server, "/health")
      with self.assertRaises(urllib.error.HTTPError):
        urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_port}/missing", timeout=2
        )
    lines = " ".join(str(c.args) for c in log.call_args_list)
    self.assertEqual("/v1/models" in lines, logged)
    self.assertEqual("/health" in lines, logged)
    self.assertIn("/missing", lines)

  def test_serve_passes_the_new_options(self):
    with mock.patch.object(serve_module, "run_server") as run:
      result = click_testing.CliRunner().invoke(
          serve_module.serve,
          [
              "--workers",
              "3",
              "--idle-unload",
              "1800",
              "--preload",
              "gemma,cpu,4096",
          ],
      )
    self.assertEqual(result.exit_code, 0, result.output)
    kwargs = run.call_args.kwargs
    self.assertEqual(kwargs["workers"], 3)
    self.assertEqual(kwargs["idle_unload"], 1800)
    self.assertEqual(kwargs["preload"], ("gemma", "cpu", 4096))


if __name__ == "__main__":
  absltest.main()
