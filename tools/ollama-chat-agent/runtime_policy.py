"""Validated Markdown policy for project-specific tool authorization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


TOOL_NAMES = {
    "get_local_time",
    "calculate",
    "list_files",
    "read_text_file",
    "write_text_file",
    "chrome_open_url",
    "chrome_page_info",
    "chrome_click",
    "chrome_type_text",
}

DEFAULT_RULES_MARKDOWN = """# Local Ollama Agent Rules

## Tool permissions

- `get_local_time`: allow
- `calculate`: allow
- `list_files`: allow
- `read_text_file`: allow
- `write_text_file`: allow
- `chrome_open_url`: allow
- `chrome_page_info`: allow
- `chrome_click`: allow
- `chrome_type_text`: allow

## Workflow guidance

Add project-specific instructions here. Permission values above are enforced by code and must be `allow` or `deny`.
"""

_PERMISSION = re.compile(r"^-\s+`?([a-z][a-z0-9_]*)`?\s*:\s*(allow|deny)\s*$", re.I)


@dataclass(frozen=True)
class RuntimePolicy:
    permissions: dict[str, bool]
    guidance: str = ""

    def allows(self, tool_name: str) -> bool:
        return self.permissions.get(tool_name, True)


def parse_rules_markdown(text: str) -> RuntimePolicy:
    section = ""
    permissions: dict[str, bool] = {}
    guidance: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if stripped.startswith("## "):
            section = stripped[3:].strip().casefold()
            continue
        if section == "tool permissions":
            if not stripped:
                continue
            match = _PERMISSION.fullmatch(stripped)
            if not match:
                raise ValueError(f"Invalid tool permission on rules.md line {line_number}")
            name, decision = match.groups()
            name = name.casefold()
            if name not in TOOL_NAMES:
                raise ValueError(f"Unknown tool {name!r} on rules.md line {line_number}")
            if name in permissions:
                raise ValueError(f"Duplicate tool {name!r} on rules.md line {line_number}")
            permissions[name] = decision.casefold() == "allow"
        elif section == "workflow guidance":
            guidance.append(raw_line)
    return RuntimePolicy(permissions, "\n".join(guidance).strip())


def load_policy(rules_path: Path) -> RuntimePolicy:
    if not rules_path.exists():
        return RuntimePolicy({})
    if rules_path.stat().st_size > 100_000:
        raise ValueError("Project rules file exceeds the 100 KB limit")
    return parse_rules_markdown(rules_path.read_text(encoding="utf-8"))
