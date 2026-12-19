"""Persistent, separate conversation histories for each project."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    updated_at: str
    messages: list[dict[str, Any]]


class ConversationStore:
    def __init__(self, project: Path):
        self.directory = project.resolve() / ".ollama-agent" / "conversations"

    def create(self, title: str = "New conversation") -> Conversation:
        now = datetime.now(timezone.utc).isoformat()
        conversation = Conversation(uuid.uuid4().hex, title, now, [])
        self.save(conversation)
        return conversation

    def list(self) -> list[Conversation]:
        if not self.directory.exists():
            return []
        conversations = []
        for path in self.directory.glob("*.json"):
            try:
                conversations.append(self._read(path))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
                continue
        return sorted(conversations, key=lambda item: item.updated_at, reverse=True)

    def load(self, conversation_id: str) -> Conversation:
        return self._read(self._path(conversation_id))

    def save(self, conversation: Conversation) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        updated = datetime.now(timezone.utc).isoformat()
        document = {
            "schema_version": 1,
            "id": conversation.id,
            "title": conversation.title,
            "updated_at": updated,
            "messages": self._sanitize(conversation.messages),
        }
        path = self._path(conversation.id)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _path(self, conversation_id: str) -> Path:
        if not conversation_id or any(character not in "0123456789abcdef" for character in conversation_id):
            raise ValueError("Invalid conversation id")
        return self.directory / f"{conversation_id}.json"

    @staticmethod
    def title_from_prompt(prompt: str) -> str:
        clean = " ".join(prompt.split())
        return (clean[:57] + "…") if len(clean) > 60 else (clean or "New conversation")

    @classmethod
    def _sanitize(cls, value: Any, tool_name: str = "") -> Any:
        if isinstance(value, list):
            return [cls._sanitize(item, tool_name) for item in value]
        if isinstance(value, dict):
            current_tool = tool_name
            function = value.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                current_tool = function["name"]
            result = {}
            for key, item in value.items():
                lowered = str(key).casefold()
                if any(part in lowered for part in ("password", "passphrase", "secret", "token")):
                    result[key] = "[REDACTED]"
                elif current_tool == "chrome_type_text" and lowered == "text":
                    result[key] = "[REDACTED]"
                else:
                    result[key] = cls._sanitize(item, current_tool)
            return result
        return value

    @staticmethod
    def _read(path: Path) -> Conversation:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("schema_version") != 1 or not isinstance(document.get("messages"), list):
            raise ValueError("Invalid conversation file")
        return Conversation(
            str(document["id"]),
            str(document["title"]),
            str(document["updated_at"]),
            document["messages"],
        )
