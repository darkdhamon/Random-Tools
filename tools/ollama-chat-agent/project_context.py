"""Pinned repository instructions and task-relevant workflow context."""

from __future__ import annotations

import re
from pathlib import Path


_WORDS = re.compile(r"[a-z0-9]{3,}")
_IGNORED = {"the", "and", "for", "with", "this", "that", "can", "you", "into", "from"}


class ProjectContext:
    def __init__(self, workspace: Path, max_document_chars: int = 50_000):
        self.workspace = workspace.resolve()
        self.max_document_chars = max_document_chars
        self.documents: dict[str, str] = {}
        self.workflow_paths = self._discover_workflows()
        root_agents = self.workspace / "AGENTS.md"
        if root_agents.is_file():
            self.remember_file(root_agents)

    def _discover_workflows(self) -> list[Path]:
        paths: list[Path] = []
        for path in self.workspace.rglob("*.md"):
            relative = path.relative_to(self.workspace)
            if any(part.casefold() in {".git", ".ollama-agent"} for part in relative.parts):
                continue
            if any(part.casefold() == "workflow" for part in relative.parts[:-1]):
                paths.append(path)
        return paths

    def _usable(self, path: Path) -> bool:
        try:
            relative = path.resolve().relative_to(self.workspace)
        except ValueError:
            return False
        return not any(part.casefold() in {".git", ".ollama-agent"} for part in relative.parts)

    def remember_file(self, path: Path, content: str | None = None) -> None:
        if not self._usable(path):
            return
        relative = str(path.resolve().relative_to(self.workspace))
        if content is None:
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                return
        self.documents[relative] = content[: self.max_document_chars]

    def refresh_for_prompt(self, prompt: str, limit: int = 3) -> None:
        terms = {word for word in _WORDS.findall(prompt.casefold()) if word not in _IGNORED}
        scored: list[tuple[int, Path]] = []
        for path in self.workflow_paths:
            relative_terms = set(_WORDS.findall(str(path.relative_to(self.workspace)).casefold()))
            score = len(terms & relative_terms)
            if score:
                scored.append((score, path))
        for _score, path in sorted(scored, key=lambda item: (-item[0], str(item[1])))[:limit]:
            self.remember_file(path)

    def render(self) -> str:
        if not self.documents:
            return ""
        sections = [
            "Pinned project instructions and task workflows follow. Apply them throughout the task "
            "and preserve their requirements when conversation context is compacted."
        ]
        for relative, content in self.documents.items():
            sections.append(f"\n--- {relative} ---\n{content}")
        return "\n".join(sections)
