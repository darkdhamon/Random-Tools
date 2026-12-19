"""Schema-driven, validated project settings stored in JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


TOOL_NAMES = (
    "get_local_time", "calculate", "list_files", "read_text_file", "write_text_file",
    "chrome_open_url", "chrome_page_info", "chrome_click", "chrome_type_text",
    "chrome_interactive_elements",
    "propose_configuration",
    "chrome_fill_portable_credential",
)


@dataclass(frozen=True)
class SettingDefinition:
    key: str
    label: str
    section: str
    kind: Literal["boolean", "integer"]
    default: bool | int
    description: str
    minimum: int | None = None
    maximum: int | None = None
    step: int = 1


PERMISSION_SETTINGS = tuple(
    SettingDefinition(
        f"permission.{name}", name.replace("_", " ").title(), "Tool permissions",
        "boolean", True, f"Allow the model to call {name}.",
    )
    for name in TOOL_NAMES
)

SETTINGS_SCHEMA = PERMISSION_SETTINGS + (
    SettingDefinition("agent.max_tool_rounds", "Maximum tool rounds", "Agent", "integer", 50,
                      "Emergency ceiling for model/tool exchanges for one prompt.", 1, 200),
    SettingDefinition("ollama.thinking_enabled", "Enable model thinking", "Agent", "boolean", True,
                      "Let the local model reason before responding or choosing tools."),
    SettingDefinition("ollama.request_timeout_seconds", "Ollama request timeout", "Agent", "integer", 300,
                      "Seconds to wait for one local model response.", 30, 900, 30),
    SettingDefinition("ollama.context_window", "Ollama context window", "Agent", "integer", 32_768,
                      "Tokens reserved for instructions, conversation, tools, and output.",
                      4_096, 65_536, 4_096),
    SettingDefinition("files.max_bytes", "Maximum text file size", "Files", "integer", 1_000_000,
                      "Largest file the agent may read or write, in bytes.", 1_000, 5_000_000, 1_000),
    SettingDefinition("browser.max_page_text_chars", "Maximum page text", "Browser", "integer", 20_000,
                      "Maximum visible page characters returned to the model.", 1_000, 100_000, 1_000),
    SettingDefinition("browser.visual_actions", "Show browser actions", "Browser", "boolean", True,
                      "Animate a visible cursor and highlight browser targets."),
    SettingDefinition("browser.action_delay_ms", "Mouse action duration", "Browser", "integer", 600,
                      "Milliseconds used for visible cursor movement.", 0, 2000, 100),
    SettingDefinition("browser.typing_delay_ms", "Typing delay", "Browser", "integer", 45,
                      "Milliseconds between visible typed characters.", 0, 250, 5),
    SettingDefinition("context.max_chars", "Context compaction threshold", "Context", "integer", 120_000,
                      "Compact conversation history after this many approximate characters.",
                      20_000, 500_000, 10_000),
    SettingDefinition("context.keep_recent_messages", "Recent messages to keep", "Context", "integer", 16,
                      "Messages preserved verbatim when older context is compacted.", 4, 50),
)

SETTINGS_BY_KEY = {definition.key: definition for definition in SETTINGS_SCHEMA}


class SettingsStore:
    def __init__(self, path: Path):
        self.path = path

    @classmethod
    def for_project(cls, project: Path) -> "SettingsStore":
        return cls(project.resolve() / ".ollama-agent" / "settings.json")

    @staticmethod
    def defaults() -> dict[str, bool | int]:
        return {definition.key: definition.default for definition in SETTINGS_SCHEMA}

    def load(self) -> dict[str, bool | int]:
        values = self.defaults()
        if not self.path.exists():
            return values
        document = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError("settings.json must be an object with schema_version 1")
        persisted = document.get("values")
        if not isinstance(persisted, dict):
            raise ValueError("settings.json values must be an object")
        unknown = set(persisted) - set(SETTINGS_BY_KEY)
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        for key, value in persisted.items():
            self._validate(SETTINGS_BY_KEY[key], value)
            values[key] = value
        return values

    def save(self, values: dict[str, Any]) -> None:
        complete = self.validate_values(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(self.render(complete), encoding="utf-8")
        temporary.replace(self.path)

    def validate_values(self, values: dict[str, Any]) -> dict[str, bool | int]:
        unknown = set(values) - set(SETTINGS_BY_KEY)
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        complete = self.defaults()
        complete.update(values)
        for key, definition in SETTINGS_BY_KEY.items():
            self._validate(definition, complete[key])
        return complete

    @staticmethod
    def render(values: dict[str, bool | int]) -> str:
        return json.dumps({"schema_version": 1, "values": values}, indent=2) + "\n"

    def ensure_exists(self) -> None:
        if not self.path.exists():
            self.save({})

    def get(self, key: str) -> bool | int:
        if key not in SETTINGS_BY_KEY:
            raise KeyError(key)
        return self.load()[key]

    @staticmethod
    def _validate(definition: SettingDefinition, value: Any) -> None:
        if definition.kind == "boolean":
            if type(value) is not bool:
                raise ValueError(f"{definition.key} must be true or false")
            return
        if type(value) is not int:
            raise ValueError(f"{definition.key} must be an integer")
        if definition.minimum is not None and value < definition.minimum:
            raise ValueError(f"{definition.key} must be at least {definition.minimum}")
        if definition.maximum is not None and value > definition.maximum:
            raise ValueError(f"{definition.key} must be at most {definition.maximum}")
        if definition.minimum is not None and (value - definition.minimum) % definition.step:
            raise ValueError(f"{definition.key} must use increments of {definition.step}")
