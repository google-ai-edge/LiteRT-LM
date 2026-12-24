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
"""Unit tests for the LiteRT-LM run command."""

import collections.abc
from unittest import mock

from absl.testing import absltest

import litert_lm
import litert_lm_cli.commands.run as run_cmd

_execute_prompt = run_cmd._execute_prompt  # pylint: disable=protected-access


def _chunk(text: str) -> litert_lm.Message:
  return litert_lm.Message.model(litert_lm.Contents.of(text))


def _interrupted_stream(
    chunks: collections.abc.Sequence[litert_lm.Message] = (),
) -> collections.abc.Iterator[litert_lm.Message]:
  """A stream that Ctrl-C interrupts while it waits for the next chunk.

  Like `Conversation.send_message_stream`, it's a generator: the
  KeyboardInterrupt raised inside it closes it, and it can't be resumed.

  Args:
    chunks: The chunks yielded before the interruption.

  Yields:
    `chunks`.

  Raises:
    KeyboardInterrupt: After `chunks`.
  """
  yield from chunks
  raise KeyboardInterrupt()


class ExecutePromptTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.conversation = mock.create_autospec(
        litert_lm.AbstractConversation, instance=True
    )
    self.echo = self.enter_context(mock.patch.object(run_cmd.click, "echo"))

  def _printed(self) -> str:
    return "".join(str(c.args[0]) for c in self.echo.call_args_list if c.args)

  def test_ctrl_c_cancels_without_reading_the_closed_stream(self):
    stream = _interrupted_stream([_chunk("Hel")])
    self.conversation.send_message_stream.return_value = stream

    next_conversation = _execute_prompt(
        run_cmd.SessionState(), self.conversation, "Hi"
    )

    self.assertIs(next_conversation, self.conversation)
    self.conversation.cancel_process.assert_called_once_with()
    self.assertIn("[Generation cancelled]", self._printed())
    self.assertEmpty(list(stream))  # Closed by the KeyboardInterrupt.
    # Without a next prompt, the conversation isn't cloned or replaced; the
    # caller closes it.
    self.conversation.clone.assert_not_called()
    self.conversation.__exit__.assert_not_called()

  def test_ctrl_c_while_printing_cancels(self):
    # Ctrl-C lands in the CLI's code, not in the stream's generator.
    self.conversation.send_message_stream.return_value = iter(
        [_chunk("Hel"), _chunk("lo")]
    )
    self.echo.side_effect = [None, KeyboardInterrupt()] + [None] * 10

    _execute_prompt(run_cmd.SessionState(), self.conversation, "Hi")

    self.conversation.cancel_process.assert_called_once_with()


class ExecutePromptRecoveryTest(absltest.TestCase):
  """Checks the conversation used after Ctrl-C cancels a turn."""

  def setUp(self):
    super().setUp()
    self.conversation = self._new_conversation()
    self.clone = self._new_conversation()
    self.conversation.clone.return_value = self.clone
    self.new_conversation = self._new_conversation()
    self.create_conversation = mock.Mock(return_value=self.new_conversation)
    self.echo = self.enter_context(mock.patch.object(run_cmd.click, "echo"))

  def _new_conversation(self):
    return mock.create_autospec(litert_lm.AbstractConversation, instance=True)

  def _cancelled_stream(self) -> collections.abc.Iterator[litert_lm.Message]:
    return _interrupted_stream()

  def _execute_prompt(self):
    return _execute_prompt(
        run_cmd.SessionState(),
        self.conversation,
        "Hi",
        create_conversation=self.create_conversation,
    )

  def _printed(self) -> str:
    return "".join(str(c.args[0]) for c in self.echo.call_args_list if c.args)

  def test_completed_turn_keeps_the_conversation(self):
    self.conversation.send_message_stream.return_value = iter([])

    next_conversation = self._execute_prompt()

    self.assertIs(next_conversation, self.conversation)
    self.conversation.__exit__.assert_not_called()
    # The clone made before the turn isn't needed.
    self.clone.__exit__.assert_called_once()
    self.create_conversation.assert_not_called()

  def test_ctrl_c_continues_with_the_clone(self):
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    next_conversation = self._execute_prompt()

    # The clone has the history before the cancelled turn.
    self.assertIs(next_conversation, self.clone)
    self.conversation.cancel_process.assert_called_once_with()
    self.conversation.__exit__.assert_called_once()
    self.clone.__exit__.assert_not_called()
    self.create_conversation.assert_not_called()

  def test_ctrl_c_creates_a_new_conversation_if_it_cant_be_cloned(self):
    self.conversation.clone.side_effect = NotImplementedError()
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    next_conversation = self._execute_prompt()

    self.assertIs(next_conversation, self.new_conversation)
    self.conversation.__exit__.assert_called_once()
    self.create_conversation.assert_called_once_with()
    self.assertIn("[Conversation history was reset]", self._printed())

  def test_clone_failure_creates_a_new_conversation_after_ctrl_c(self):
    self.conversation.clone.side_effect = litert_lm.LiteRtLmError(
        "UNIMPLEMENTED", status_code=litert_lm.StatusCode.UNIMPLEMENTED
    )
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    self.assertIs(self._execute_prompt(), self.new_conversation)

  def test_ctrl_c_while_closing_the_cancelled_conversation(self):
    self.conversation.__exit__.side_effect = KeyboardInterrupt()
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    self.assertIs(self._execute_prompt(), self.clone)
    self.clone.__exit__.assert_not_called()

  def test_error_while_cleaning_up_after_ctrl_c(self):
    def echo(text="", **kwargs):
      del kwargs  # Unused.
      if "[Generation cancelled]" in str(text):
        raise OSError("broken pipe")

    self.echo.side_effect = echo
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    self.assertIs(self._execute_prompt(), self.clone)
    self.conversation.__exit__.assert_called_once()

  def test_ctrl_c_while_printing_the_history_reset_notice(self):
    self.conversation.clone.side_effect = NotImplementedError()

    def echo(text="", **kwargs):
      del kwargs  # Unused.
      if "[Conversation history was reset]" in str(text):
        raise KeyboardInterrupt()

    self.echo.side_effect = echo
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    self.assertIs(self._execute_prompt(), self.new_conversation)
    self.new_conversation.__exit__.assert_not_called()

  def test_failed_replacement_raises_conversation_lost(self):
    self.conversation.clone.side_effect = NotImplementedError()
    self.create_conversation.side_effect = RuntimeError("out of memory")
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    with self.assertRaisesRegex(
        run_cmd.ConversationLostError, "out of memory"
    ):
      self._execute_prompt()

    # The cancelled conversation is closed anyway.
    self.conversation.__exit__.assert_called_once()

  def test_ctrl_c_during_replacement_raises_conversation_lost(self):
    self.conversation.clone.side_effect = NotImplementedError()
    self.create_conversation.side_effect = KeyboardInterrupt()
    self.conversation.send_message_stream.return_value = (
        self._cancelled_stream()
    )

    with self.assertRaisesRegex(run_cmd.ConversationLostError, "Interrupted"):
      self._execute_prompt()

    self.conversation.__exit__.assert_called_once()


class ChatLoopTest(absltest.TestCase):
  """Checks that the chat never goes on with a cancelled conversation."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.object(run_cmd.click, "echo"))
    self.prompt_session = mock.Mock()

  def _new_conversation(self):
    return mock.create_autospec(litert_lm.AbstractConversation, instance=True)

  def test_next_prompt_uses_the_clone_after_ctrl_c(self):
    conversation = self._new_conversation()
    clone = self._new_conversation()
    conversation.clone.return_value = clone
    clone.clone.return_value = self._new_conversation()
    conversation.send_message_stream.return_value = _interrupted_stream()
    clone.send_message_stream.return_value = iter([])
    self.prompt_session.prompt.side_effect = ["Hi", "Again", EOFError()]

    run_cmd._chat_loop(  # pylint: disable=protected-access
        run_cmd.SessionState(),
        conversation,
        self.prompt_session,
        create_conversation=mock.Mock(),
    )

    conversation.send_message_stream.assert_called_once_with("Hi")
    clone.send_message_stream.assert_called_once_with("Again")
    conversation.__exit__.assert_called_once()
    # The replacement is closed when the chat ends.
    clone.__exit__.assert_called_once()

  def test_exits_when_the_conversation_cant_be_replaced(self):
    conversation = self._new_conversation()
    conversation.clone.side_effect = NotImplementedError()
    conversation.send_message_stream.return_value = _interrupted_stream()
    self.prompt_session.prompt.side_effect = ["Hi", "Again", EOFError()]

    run_cmd._chat_loop(  # pylint: disable=protected-access
        run_cmd.SessionState(),
        conversation,
        self.prompt_session,
        create_conversation=mock.Mock(side_effect=RuntimeError("no memory")),
    )

    # The chat stops instead of sending "Again" to the dead conversation.
    self.prompt_session.prompt.assert_called_once()
    conversation.send_message_stream.assert_called_once_with("Hi")

  def test_raw_session_ctrl_c_cancels_and_uses_clone(self):
    session = mock.create_autospec(litert_lm.AbstractSession, instance=True)
    clone = mock.create_autospec(litert_lm.AbstractSession, instance=True)
    session.clone.return_value = clone
    clone.clone.return_value = mock.create_autospec(
        litert_lm.AbstractSession, instance=True
    )
    session.run_decode_stream.return_value = _interrupted_stream()
    clone.run_decode_stream.return_value = iter([])
    self.prompt_session.prompt.side_effect = ["Hi", "Again", EOFError()]

    run_cmd._chat_loop(  # pylint: disable=protected-access
        run_cmd.SessionState(),
        session,
        self.prompt_session,
        create_session=mock.Mock(),
    )

    session.cancel_process.assert_called_once_with()
    session.__exit__.assert_called_once()
    clone.run_prefill.assert_called_once_with(["Again"])
    clone.__exit__.assert_called_once()

  def test_raw_session_ctrl_c_creates_new_session_if_clone_fails(self):
    session = mock.create_autospec(litert_lm.AbstractSession, instance=True)
    new_session = mock.create_autospec(litert_lm.AbstractSession, instance=True)
    session.clone.side_effect = NotImplementedError()
    session.run_decode_stream.return_value = _interrupted_stream()
    create_session = mock.Mock(return_value=new_session)

    next_session = run_cmd._execute_raw_prompt(  # pylint: disable=protected-access
        session, "Hi", create_session=create_session
    )

    self.assertIs(next_session, new_session)
    session.cancel_process.assert_called_once_with()
    session.__exit__.assert_called_once()
    create_session.assert_called_once_with()


if __name__ == "__main__":
  absltest.main()
