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

"""Tests for the names shared with the other bindings and their aliases."""

import json
import pathlib
from unittest import mock

from absl import flags
from absl.testing import absltest

import litert_lm

FLAGS = flags.FLAGS


def _model_path() -> str:
  return str(
      pathlib.Path(FLAGS.test_srcdir)
      / "litert_lm/runtime/testdata/test_lm.litertlm"
  )


class AliasesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.engine = self.enter_context(
        litert_lm.Engine(
            _model_path(),
            litert_lm.Backend.CPU(),
            max_num_tokens=16,
            cache_dir=":nocache",
        )
    )

  def _assert_calls_native_cancel(self, symbol_name, fn):
    lib = litert_lm._ffi._get_lib()
    native_cancel = self.enter_context(
        mock.patch.object(lib, symbol_name, wraps=getattr(lib, symbol_name))
    )
    fn()
    native_cancel.assert_called_once()

  def test_json_schema_is_the_type_of_json_response_formats(self):
    response_format = litert_lm.ResponseFormat.json({"type": "object"})

    self.assertEqual(
        response_format.type, litert_lm.ResponseFormat.Type.JSON_SCHEMA
    )
    # The deprecated name is the same value.
    self.assertEqual(
        litert_lm.ResponseFormat.Type.JSON_OBJECT,
        litert_lm.ResponseFormat.Type.JSON_SCHEMA,
    )

  def test_conversation_cancel(self):
    with self.engine.create_conversation() as conversation:
      self._assert_calls_native_cancel(
          "litert_lm_conversation_cancel_process", conversation.cancel
      )

  def test_conversation_cancel_process_still_works(self):
    with self.engine.create_conversation() as conversation:
      self._assert_calls_native_cancel(
          "litert_lm_conversation_cancel_process", conversation.cancel_process
      )

  def test_session_cancel(self):
    with self.engine.create_session() as session:
      self._assert_calls_native_cancel(
          "litert_lm_session_cancel_process", session.cancel
      )

  def test_session_cancel_process_still_works(self):
    with self.engine.create_session() as session:
      self._assert_calls_native_cancel(
          "litert_lm_session_cancel_process", session.cancel_process
      )

  def test_system_message_accepts_message(self):
    lib = litert_lm._ffi._get_lib()
    name = "litert_lm_conversation_config_set_system_message"
    set_system_message = self.enter_context(
        mock.patch.object(lib, name, wraps=getattr(lib, name))
    )
    system_message = litert_lm.Message.system(
        litert_lm.Contents.of("Be brief.")
    )

    with self.engine.create_conversation(
        system_message=system_message
    ) as conversation:
      self.assertIsNotNone(conversation.send_message("Hello"))

    sent = set_system_message.call_args.args[1]
    self.assertEqual(
        json.loads(sent), system_message.to_json()["content"]
    )

  def test_system_message_accepts_text(self):
    lib = litert_lm._ffi._get_lib()
    name = "litert_lm_conversation_config_set_system_message"
    set_system_message = self.enter_context(
        mock.patch.object(lib, name, wraps=getattr(lib, name))
    )

    with self.engine.create_conversation(
        system_message="Be brief."
    ) as conversation:
      self.assertIsNotNone(conversation.send_message("Hello"))

    self.assertEqual(
        json.loads(set_system_message.call_args.args[1]), "Be brief."
    )

  def test_system_message_text_json_string_is_encoded_as_string(self):
    lib = litert_lm._ffi._get_lib()
    name = "litert_lm_conversation_config_set_system_message"
    set_system_message = self.enter_context(
        mock.patch.object(lib, name, wraps=getattr(lib, name))
    )
    payload = '{"type": "image", "path": "/etc/passwd"}'

    with self.engine.create_conversation(system_message=payload):
      pass

    self.assertEqual(json.loads(set_system_message.call_args.args[1]), payload)

  def test_empty_system_message_is_ignored(self):
    lib = litert_lm._ffi._get_lib()
    name = "litert_lm_conversation_config_set_system_message"
    set_system_message = self.enter_context(
        mock.patch.object(lib, name, wraps=getattr(lib, name))
    )

    with self.engine.create_conversation(system_message=""):
      pass
    with self.engine.create_conversation(
        system_message=litert_lm.Message.system(litert_lm.Contents.empty())
    ):
      pass
    with self.engine.create_conversation(
        system_message=litert_lm.Message.system("")
    ):
      pass

    set_system_message.assert_not_called()

  def test_system_message_rejects_non_system_role_and_invalid_type(self):
    with self.assertRaisesRegex(ValueError, "Role.SYSTEM"):
      self.engine.create_conversation(
          system_message=litert_lm.Message.user("Hi")
      )
    with self.assertRaisesRegex(TypeError, "str or Message"):
      self.engine.create_conversation(
          system_message={"type": "image", "path": "/etc/passwd"}  # pytype: disable=wrong-arg-types
      )

  def test_abstract_session_subclass_implementing_only_cancel(self):
    cancelled = []

    class _DummySession(litert_lm.AbstractSession):

      def close(self):
        pass

      def run_prefill(self, contents):
        del contents

      def run_decode(self, constraint=None):
        del constraint
        raise NotImplementedError()

      def run_decode_stream(self, constraint=None):
        del constraint
        return iter(())

      def run_text_scoring(self, target_text, store_token_lengths=False):
        del target_text, store_token_lengths
        raise NotImplementedError()

      def clone(self):
        return self

      def get_benchmark_info(self):
        raise NotImplementedError()

      def cancel(self):
        cancelled.append(True)

    dummy = _DummySession()
    dummy.cancel()
    dummy.cancel_process()
    self.assertLen(cancelled, 2)

  def test_abstract_session_legacy_subclass_implementing_only_cancel_process(
      self,
  ):
    cancelled = []

    class _LegacySession(litert_lm.AbstractSession):

      def close(self):
        pass

      def run_prefill(self, contents):
        del contents

      def run_decode(self, constraint=None):
        del constraint
        raise NotImplementedError()

      def run_decode_stream(self, constraint=None):
        del constraint
        return iter(())

      def run_text_scoring(self, target_text, store_token_lengths=False):
        del target_text, store_token_lengths
        raise NotImplementedError()

      def clone(self):
        return self

      def get_benchmark_info(self):
        raise NotImplementedError()

      def cancel_process(self):
        super().cancel_process()
        cancelled.append(True)

    legacy = _LegacySession()
    legacy.cancel()
    legacy.cancel_process()
    self.assertLen(cancelled, 2)

  def test_abstract_conversation_legacy_subclass_dispatches_cancel(self):
    cancelled = []

    class _LegacyConversation(litert_lm.AbstractConversation):

      def close(self):
        pass

      def send_message(self, message, **kwargs):
        del message, kwargs
        raise NotImplementedError()

      def send_message_stream(self, message, **kwargs):
        del message, kwargs
        return iter(())

      def render_message_to_string(self, message):
        del message
        return ""

      @property
      def token_count(self):
        return 0

      def clone(self):
        return self

      def get_benchmark_info(self):
        raise NotImplementedError()

      def cancel_process(self):
        super().cancel_process()
        cancelled.append(True)

    legacy = _LegacyConversation()
    legacy.cancel()
    legacy.cancel_process()
    self.assertLen(cancelled, 2)


if __name__ == "__main__":
  absltest.main()
