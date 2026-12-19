"""Reviewable, stale-safe proposals for project settings and guidance."""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runtime_policy import DEFAULT_RULES_MARKDOWN
from settings import SettingsStore


def _fingerprint(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class ConfigurationProposal:
    settings_store: SettingsStore
    rules_path: Path
    settings_values: dict[str, bool | int]
    guidance_markdown: str
    settings_fingerprint: str
    rules_fingerprint: str
    diff: str
    apply_settings: bool
    apply_guidance: bool

    @classmethod
    def create(
        cls,
        project: Path,
        settings_changes: dict[str, Any] | None,
        guidance_markdown: str | None,
    ) -> "ConfigurationProposal":
        store = SettingsStore.for_project(project)
        current_values = store.load()
        requested_settings = bool(settings_changes)
        proposed_values = store.validate_values({**current_values, **(settings_changes or {})})
        rules_path = project.resolve() / ".ollama-agent" / "rules.md"
        current_guidance = (
            rules_path.read_text(encoding="utf-8") if rules_path.exists() else DEFAULT_RULES_MARKDOWN
        )
        requested_guidance = guidance_markdown is not None
        proposed_guidance = current_guidance if guidance_markdown is None else guidance_markdown
        if len(proposed_guidance.encode("utf-8")) > 100_000:
            raise ValueError("Proposed Markdown guidance exceeds 100 KB")
        old_settings = store.render(current_values).splitlines(keepends=True)
        new_settings = store.render(proposed_values).splitlines(keepends=True)
        old_rules = current_guidance.splitlines(keepends=True)
        new_rules = proposed_guidance.splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(old_settings, new_settings, "settings.json (current)", "settings.json (proposed)")
        )
        diff += "".join(
            difflib.unified_diff(old_rules, new_rules, "rules.md (current)", "rules.md (proposed)")
        )
        if not diff:
            raise ValueError("The proposed configuration does not change anything")
        return cls(
            store,
            rules_path,
            proposed_values,
            proposed_guidance,
            _fingerprint(store.path),
            _fingerprint(rules_path),
            diff,
            requested_settings,
            requested_guidance,
        )

    def apply(self) -> None:
        if self.apply_settings and _fingerprint(self.settings_store.path) != self.settings_fingerprint:
            raise RuntimeError("settings.json changed after preview; create and review a new proposal")
        if self.apply_guidance and _fingerprint(self.rules_path) != self.rules_fingerprint:
            raise RuntimeError("rules.md changed after preview; create and review a new proposal")
        if self.apply_settings:
            self.settings_store.save(self.settings_values)
        if self.apply_guidance:
            self.rules_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.rules_path.with_suffix(".tmp")
            temporary.write_text(self.guidance_markdown, encoding="utf-8")
            temporary.replace(self.rules_path)
