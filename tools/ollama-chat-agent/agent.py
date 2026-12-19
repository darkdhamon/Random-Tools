"""A small local Ollama chat agent with an explicit tool-calling loop."""

from __future__ import annotations

import argparse
import ast
import json
import operator
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib import error, request


DEFAULT_MODEL = "dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b"
DEFAULT_HOST = "http://127.0.0.1:11434"


def _calculate(expression: str) -> str:
    """Evaluate arithmetic without exposing Python's eval or builtins."""
    binary: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            return unary[type(node.op)](visit(node.operand))
        raise ValueError("Only numeric arithmetic is supported")

    if len(expression) > 200:
        raise ValueError("Expression is too long")
    return str(visit(ast.parse(expression, mode="eval")))


def _resolve_path(workspace: Path, supplied_path: str) -> Path:
    target = (workspace / supplied_path).resolve()
    try:
        target.relative_to(workspace)
    except ValueError as exc:
        raise ValueError("Path must remain inside the configured workspace") from exc
    return target


class ToolRegistry:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_local_time",
                    "description": "Get the current local date and time from this computer.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Calculate a numeric arithmetic expression.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string", "description": "Arithmetic expression"}
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and folders in a directory inside the configured workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Workspace-relative directory; use . for root"}
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_text_file",
                    "description": "Read a UTF-8 text file inside the configured workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Workspace-relative file path"}
                        },
                        "required": ["path"],
                    },
                },
            },
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "get_local_time":
            return datetime.now().astimezone().isoformat(timespec="seconds")
        if name == "calculate":
            return _calculate(str(arguments["expression"]))
        if name == "list_files":
            directory = _resolve_path(self.workspace, str(arguments["path"]))
            if not directory.is_dir():
                raise ValueError("Path is not a directory")
            entries = sorted(directory.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
            return "\n".join(f"{'file' if item.is_file() else 'dir '}  {item.name}" for item in entries)
        if name == "read_text_file":
            file_path = _resolve_path(self.workspace, str(arguments["path"]))
            if not file_path.is_file():
                raise ValueError("Path is not a file")
            if file_path.stat().st_size > 1_000_000:
                raise ValueError("File exceeds the 1 MB reading limit")
            return file_path.read_text(encoding="utf-8")
        raise ValueError(f"Unknown tool: {name}")


class OllamaAgent:
    def __init__(self, model: str, host: str, workspace: Path, max_tool_rounds: int = 8):
        self.model = model
        self.host = host.rstrip("/")
        self.tools = ToolRegistry(workspace)
        self.max_tool_rounds = max_tool_rounds
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a private local assistant. Use tools when they provide facts you do not "
                    "already know. Never claim a tool succeeded unless its result is present. The file "
                    "tools are read-only and limited to the configured workspace."
                ),
            }
        ]

    def _chat(self) -> dict[str, Any]:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": self.messages,
                "tools": self.tools.definitions,
                "stream": False,
                "think": False,
            }
        ).encode("utf-8")
        api_request = request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(api_request, timeout=300) as response:
                return json.load(response)
        except error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.host}: {exc.reason}") from exc

    def ask(self, prompt: str, on_tool: Callable[[str, dict[str, Any]], None] | None = None) -> str:
        self.messages.append({"role": "user", "content": prompt})
        for _ in range(self.max_tool_rounds + 1):
            response = self._chat()
            message = response.get("message", {})
            self.messages.append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return str(message.get("content", ""))
            for tool_call in tool_calls:
                function = tool_call.get("function", {})
                name = str(function.get("name", ""))
                arguments = function.get("arguments") or {}
                if on_tool:
                    on_tool(name, arguments)
                try:
                    result = self.tools.call(name, arguments)
                except (KeyError, OSError, UnicodeError, ValueError, SyntaxError) as exc:
                    result = f"Tool error: {exc}"
                self.messages.append({"role": "tool", "tool_name": name, "content": result})
        raise RuntimeError("Maximum tool-call rounds exceeded")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat locally with an Ollama tool-calling agent.")
    parser.add_argument("--model", default=os.getenv("OLLAMA_AGENT_MODEL", DEFAULT_MODEL))
    parser.add_argument("--host", default=os.getenv("OLLAMA_HOST", DEFAULT_HOST))
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--prompt", help="Run one prompt and exit instead of opening interactive chat")
    args = parser.parse_args()
    agent = OllamaAgent(args.model, args.host, args.workspace)

    def show_tool(name: str, arguments: dict[str, Any]) -> None:
        print(f"[tool] {name} {json.dumps(arguments, ensure_ascii=False)}")

    if args.prompt:
        print(agent.ask(args.prompt, show_tool))
        return 0

    print(f"Local Ollama agent ({args.model}). Type /exit to quit.")
    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if prompt.lower() in {"/exit", "/quit"}:
            return 0
        if not prompt:
            continue
        try:
            print(f"agent> {agent.ask(prompt, show_tool)}")
        except RuntimeError as exc:
            print(f"error> {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
