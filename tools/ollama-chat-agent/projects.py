"""Persistent project definitions for the desktop agent."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from runtime_policy import DEFAULT_RULES_MARKDOWN
from settings import SettingsStore


def app_data_dir() -> Path:
    base = Path(os.getenv("LOCALAPPDATA", Path.home() / ".local" / "share"))
    return base / "OllamaChatAgent"


@dataclass(frozen=True)
class Project:
    name: str
    path: str

    @property
    def folder(self) -> Path:
        return Path(self.path).expanduser().resolve()


class ProjectStore:
    def __init__(self, path: Path | None = None):
        self.path = path or app_data_dir() / "projects.json"

    def load(self) -> list[Project]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [Project(str(item["name"]), str(item["path"])) for item in data]

    def save(self, projects: list[Project]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps([asdict(project) for project in projects], indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def add(self, name: str, folder: Path) -> Project:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name is required")
        resolved = folder.expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError("Project folder must already exist")
        projects = self.load()
        if any(project.name.casefold() == clean_name.casefold() for project in projects):
            raise ValueError("A project with that name already exists")
        project = Project(clean_name, str(resolved))
        rules_path = resolved / ".ollama-agent" / "rules.md"
        if not rules_path.exists():
            rules_path.parent.mkdir(parents=True, exist_ok=True)
            rules_path.write_text(DEFAULT_RULES_MARKDOWN, encoding="utf-8")
        SettingsStore.for_project(resolved).ensure_exists()
        self.ensure_git_exclude(resolved)
        projects.append(project)
        self.save(projects)
        return project

    @staticmethod
    def ensure_git_exclude(project: Path) -> None:
        dot_git = project / ".git"
        if dot_git.is_dir():
            git_directory = dot_git
        elif dot_git.is_file():
            marker = dot_git.read_text(encoding="utf-8").strip()
            if not marker.casefold().startswith("gitdir:"):
                return
            git_directory = (project / marker.split(":", 1)[1].strip()).resolve()
        else:
            return
        exclude = git_directory / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        if ".ollama-agent/" not in existing.splitlines():
            separator = "" if not existing or existing.endswith("\n") else "\n"
            exclude.write_text(existing + separator + ".ollama-agent/\n", encoding="utf-8")

    def remove(self, name: str) -> None:
        projects = [project for project in self.load() if project.name != name]
        self.save(projects)
