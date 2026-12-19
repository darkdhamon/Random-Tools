import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import MANDATORY_RUNTIME_RULES, OllamaAgent, ToolRegistry, _calculate
from projects import ProjectStore
from runtime_policy import DEFAULT_RULES_MARKDOWN
from settings import SettingsStore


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

    def test_writes_only_inside_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            root.mkdir()
            outside = Path(temp) / "outside.txt"
            tools = ToolRegistry(root)
            tools.call(
                "write_text_file",
                {"path": "notes/result.txt", "content": "local only"},
            )
            self.assertEqual((root / "notes" / "result.txt").read_text(), "local only")
            for path in ("../outside.txt", str(outside.resolve())):
                with self.assertRaises(ValueError):
                    tools.call("write_text_file", {"path": path, "content": "escape"})
            self.assertFalse(outside.exists())

    def test_agent_cannot_edit_its_configuration_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rules = root / ".ollama-agent" / "rules.md"
            rules.parent.mkdir()
            rules.write_text(DEFAULT_RULES_MARKDOWN, encoding="utf-8")
            tools = ToolRegistry(root)
            for path in (".ollama-agent/rules.md", ".ollama-agent/settings.json"):
                with self.assertRaises(ValueError):
                    tools.call("write_text_file", {"path": path, "content": "replaced"})

    def test_json_permission_change_is_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = SettingsStore.for_project(root)
            store.save({})
            tools = ToolRegistry(root)
            self.assertEqual(tools.call("calculate", {"expression": "2 + 2"}), "4")
            values = store.load()
            values["permission.calculate"] = False
            store.save(values)
            with self.assertRaises(PermissionError):
                tools.call("calculate", {"expression": "2 + 2"})

    def test_rejects_symlink_or_junction_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            outside = Path(temp) / "outside"
            root.mkdir()
            outside.mkdir()
            link = root / "linked"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"This Windows account cannot create test symlinks: {exc}")
            tools = ToolRegistry(root)
            with self.assertRaises(ValueError):
                tools.call(
                    "write_text_file",
                    {"path": "linked/escape.txt", "content": "escape"},
                )
            self.assertFalse((outside / "escape.txt").exists())


class ProjectStoreTests(unittest.TestCase):
    def test_persists_named_project(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = ProjectStore(root / "settings" / "projects.json")
            project = store.add("Demo", root)
            self.assertEqual(store.load(), [project])
            store.remove("Demo")
            self.assertEqual(store.load(), [])


class AgentLoopTests(unittest.TestCase):
    def test_user_can_interrupt_tool_loop(self):
        agent = OllamaAgent("test-model", "http://localhost:11434", Path.cwd())
        agent.cancel_event.set()
        with patch.object(agent.cancel_event, "clear"):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                agent.ask("keep working")

    def test_project_rules_extend_but_do_not_replace_mandatory_rules(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rules = root / ".ollama-agent" / "rules.md"
            rules.parent.mkdir()
            rules.write_text(
                DEFAULT_RULES_MARKDOWN.replace(
                    "Describe project-specific browser habits, sign-in handling, repeatable tasks, and other human workflow preferences here.",
                    "Ask me when a sign-in needs manual help.",
                ),
                encoding="utf-8",
            )
            agent = OllamaAgent("test-model", "http://localhost:11434", root)
            system_message = agent.messages[0]["content"]
            self.assertIn(MANDATORY_RUNTIME_RULES, system_message)
            self.assertIn("sign-in needs manual help", system_message)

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
