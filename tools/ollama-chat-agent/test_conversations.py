import tempfile
import unittest
from pathlib import Path

from conversations import Conversation, ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def test_project_can_persist_multiple_conversations(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ConversationStore(Path(temp))
            first = store.create("First")
            second = store.create("Second")
            store.save(Conversation(first.id, first.title, first.updated_at, [{"role": "user", "content": "one"}]))
            self.assertEqual({item.title for item in store.list()}, {"First", "Second"})
            self.assertEqual(store.load(first.id).messages[0]["content"], "one")

    def test_sensitive_tool_arguments_are_redacted_on_disk(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ConversationStore(Path(temp))
            conversation = store.create("Secret")
            messages = [{
                "role": "assistant",
                "tool_calls": [{"function": {"name": "chrome_type_text", "arguments": {"text": "password"}}}],
            }]
            store.save(Conversation(conversation.id, conversation.title, conversation.updated_at, messages))
            self.assertNotIn("password", store.load(conversation.id).messages[0]["tool_calls"][0]["function"]["arguments"].values())


if __name__ == "__main__":
    unittest.main()
