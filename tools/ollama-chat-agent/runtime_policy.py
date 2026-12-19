"""Human workflow guidance loaded from project Markdown."""

from __future__ import annotations

from pathlib import Path


DEFAULT_RULES_MARKDOWN = """# Local Ollama Agent Workflow Guidance

Describe project-specific browser habits, sign-in handling, repeatable tasks, and other human workflow preferences here.

Enforceable tool permissions and numeric settings are stored in `settings.json` and edited on the desktop Settings page.
"""

def load_guidance(rules_path: Path) -> str:
    if not rules_path.exists():
        return ""
    if rules_path.stat().st_size > 100_000:
        raise ValueError("Project rules file exceeds the 100 KB limit")
    return rules_path.read_text(encoding="utf-8").strip()
