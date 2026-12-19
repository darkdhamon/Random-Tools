import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import OllamaAgent, ToolRegistry, _calculate


class ToolTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(_calculate("(12 + 3) * 4"), "60")

    def test_calculator_rejects_code(self):
        with self.assertRaises(ValueError):
            _calculate("__import__('os').getcwd()")

    def test_file_tools_stay_in_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            tools = ToolRegistry(root)
            self.assertEqual(tools.call("read_text_file", {"path": "hello.txt"}), "hello")
            with self.assertRaises(ValueError):
                tools.call("read_text_file", {"path": "../outside.txt"})


class AgentLoopTests(unittest.TestCase):
    def test_executes_tool_and_returns_final_message(self):
        agent = OllamaAgent("test-model", "http://localhost:11434", Path.cwd())
        replies = iter(
            [
                {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculate", "arguments": {"expression": "6 * 7"}}}]}},
                {"message": {"role": "assistant", "content": "The answer is 42."}},
            ]
        )
        with patch.object(agent, "_chat", side_effect=lambda: next(replies)):
            self.assertEqual(agent.ask("What is 6 * 7?"), "The answer is 42.")
        tool_message = next(message for message in agent.messages if message["role"] == "tool")
        self.assertEqual(tool_message["content"], "42")


if __name__ == "__main__":
    unittest.main()
