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
    def test_streams_and_accumulates_thinking_separately(self):
        class Response(list):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        agent = OllamaAgent("test-model", "http://localhost:11434", Path.cwd())
        response = Response([
            b'{"message":{"role":"assistant","thinking":"Check "},"done":false}\n',
            b'{"message":{"role":"assistant","thinking":"facts."},"done":false}\n',
            b'{"message":{"role":"assistant","content":"Answer."},"done":true}\n',
        ])
        deltas = []
        with patch("agent.request.urlopen", return_value=response):
            result = agent._request_chat(
                [{"role": "user", "content": "Question"}],
                include_tools=False,
                on_thinking=deltas.append,
            )
        self.assertEqual("".join(deltas), "Check facts.")
        self.assertEqual(result["message"]["thinking"], "Check facts.")
        self.assertEqual(result["message"]["content"], "Answer.")

    def test_reports_when_model_emits_no_thinking(self):
        agent = OllamaAgent("test-model", "http://localhost:11434", Path.cwd())
        statuses = []
        with patch.object(
            agent,
            "_chat",
            return_value={"message": {"role": "assistant", "content": "Answer."}},
        ):
            self.assertEqual(
                agent.ask("Question", on_thinking_status=statuses.append),
                "Answer.",
            )
        self.assertEqual(statuses, ["The model emitted no thinking content for this response."])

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
        with patch.object(agent, "_chat", side_effect=lambda **_kwargs: next(replies)):
            self.assertEqual(agent.ask("What is 6 * 7?"), "The answer is 42.")
        tool_message = next(message for message in agent.messages if message["role"] == "tool")
        self.assertEqual(tool_message["content"], "42")

    def test_blocks_identical_failed_tool_retry_in_unchanged_state(self):
        agent = OllamaAgent("test-model", "http://localhost:11434", Path.cwd())
        failed_call = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "chrome_type_text",
                        "arguments": {"css_selector": "#missing", "text": "value"},
                    }
                }],
            }
        }
        replies = iter([failed_call, failed_call, {"message": {"role": "assistant", "content": "Diagnosed."}}])
        with patch.object(agent, "_chat", side_effect=lambda **_kwargs: next(replies)):
            with patch.object(agent.tools, "call", side_effect=ValueError("missing element")) as tool_call:
                self.assertEqual(agent.ask("Try the field"), "Diagnosed.")

        tool_call.assert_called_once()
        tool_messages = [message["content"] for message in agent.messages if message["role"] == "tool"]
        self.assertIn("Tool error (ValueError): missing element", tool_messages[0])
        self.assertIn("exact action already failed", tool_messages[1])


if __name__ == "__main__":
    unittest.main()
