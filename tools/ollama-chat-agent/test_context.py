import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import OllamaAgent
from project_context import ProjectContext


class ProjectContextTests(unittest.TestCase):
    def test_pins_agents_and_relevant_workflow(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "AGENTS.md").write_text("Always follow project rules.", encoding="utf-8")
            workflows = root / "Workflow"
            workflows.mkdir()
            (workflows / "Robert Half Job Board Workflow.md").write_text(
                "Use the verified portal sequence.", encoding="utf-8"
            )
            context = ProjectContext(root)
            context.refresh_for_prompt("Log into the Robert Half portal")
            rendered = context.render()
            self.assertIn("Always follow project rules", rendered)
            self.assertIn("verified portal sequence", rendered)

    def test_compacts_old_context_and_keeps_recent_messages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            agent = OllamaAgent("test", "http://localhost:11434", root)
            agent.messages.extend(
                {"role": "user" if index % 2 == 0 else "assistant", "content": "x" * 5000}
                for index in range(8)
            )
            with patch.object(
                agent.tools.settings,
                "get",
                side_effect=lambda key: 20_000 if key == "context.max_chars" else 4,
            ), patch.object(
                agent,
                "_request_chat",
                return_value={"message": {"content": "Durable summary"}},
            ):
                agent._compact_if_needed()
            self.assertIn("Durable summary", agent.messages[1]["content"])
            self.assertLess(len(agent.messages), 9)


if __name__ == "__main__":
    unittest.main()
