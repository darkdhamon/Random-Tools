import json
import tempfile
import unittest
from pathlib import Path

from config_proposal import ConfigurationProposal
from runtime_policy import DEFAULT_RULES_MARKDOWN
from settings import SETTINGS_SCHEMA, SettingsStore


class SettingsTests(unittest.TestCase):
    def test_schema_contains_switches_and_sliders(self):
        kinds = {definition.kind for definition in SETTINGS_SCHEMA}
        self.assertEqual(kinds, {"boolean", "integer"})

    def test_numeric_setting_persists(self):
        with tempfile.TemporaryDirectory() as temp:
            store = SettingsStore.for_project(Path(temp))
            values = store.defaults()
            values["agent.max_tool_rounds"] = 12
            store.save(values)
            self.assertEqual(SettingsStore(store.path).get("agent.max_tool_rounds"), 12)

    def test_thinking_and_persistent_defaults(self):
        defaults = SettingsStore.defaults()
        self.assertTrue(defaults["ollama.thinking_enabled"])
        self.assertEqual(defaults["agent.max_tool_rounds"], 50)


class ConfigurationProposalTests(unittest.TestCase):
    def test_proposal_does_not_write_until_approved(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            store = SettingsStore.for_project(project)
            store.save({})
            rules = project / ".ollama-agent" / "rules.md"
            rules.write_text(DEFAULT_RULES_MARKDOWN, encoding="utf-8")
            before_settings = store.path.read_bytes()
            before_rules = rules.read_bytes()
            proposal = ConfigurationProposal.create(
                project,
                {"permission.chrome_click": False, "agent.max_tool_rounds": 12},
                "# Workflow\n\nPause when sign-in needs help.\n",
            )
            self.assertEqual(store.path.read_bytes(), before_settings)
            self.assertEqual(rules.read_bytes(), before_rules)
            self.assertIn("permission.chrome_click", proposal.diff)
            proposal.apply()
            self.assertFalse(store.get("permission.chrome_click"))
            self.assertEqual(store.get("agent.max_tool_rounds"), 12)
            self.assertIn("sign-in needs help", rules.read_text(encoding="utf-8"))

    def test_stale_proposal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            store = SettingsStore.for_project(project)
            store.save({})
            proposal = ConfigurationProposal.create(
                project,
                {"permission.calculate": False},
                None,
            )
            document = json.loads(store.path.read_text(encoding="utf-8"))
            document["values"]["agent.max_tool_rounds"] = 9
            store.path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                proposal.apply()
            self.assertTrue(store.get("permission.calculate"))


if __name__ == "__main__":
    unittest.main()
