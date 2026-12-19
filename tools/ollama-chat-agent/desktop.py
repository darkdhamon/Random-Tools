"""Tkinter desktop interface for project-scoped local Ollama chat."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from agent import DEFAULT_HOST, DEFAULT_MODEL, OllamaAgent
from projects import Project, ProjectStore


class DesktopApp:
    def __init__(self, root: tk.Tk, store: ProjectStore | None = None):
        self.root = root
        self.store = store or ProjectStore()
        self.projects: list[Project] = []
        self.agent: OllamaAgent | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()

        root.title("Local Ollama Agent")
        root.geometry("1050x700")
        root.minsize(760, 500)

        outer = ttk.Panedwindow(root, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True)
        sidebar = ttk.Frame(outer, padding=8)
        chat = ttk.Frame(outer, padding=8)
        outer.add(sidebar, weight=1)
        outer.add(chat, weight=4)

        ttk.Label(sidebar, text="Projects", font=("Segoe UI", 12, "bold")).pack(anchor=tk.W)
        self.project_list = tk.Listbox(sidebar, exportselection=False)
        self.project_list.pack(fill=tk.BOTH, expand=True, pady=8)
        self.project_list.bind("<<ListboxSelect>>", self._select_project)
        buttons = ttk.Frame(sidebar)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Add", command=self._add_project).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(buttons, text="Remove", command=self._remove_project).pack(side=tk.LEFT, expand=True, fill=tk.X)

        self.project_label = ttk.Label(chat, text="Select or add a project", font=("Segoe UI", 12, "bold"))
        self.project_label.pack(anchor=tk.W)
        self.transcript = tk.Text(chat, state=tk.DISABLED, wrap=tk.WORD, font=("Segoe UI", 10))
        self.transcript.pack(fill=tk.BOTH, expand=True, pady=8)
        compose = ttk.Frame(chat)
        compose.pack(fill=tk.X)
        self.prompt = ttk.Entry(compose)
        self.prompt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.prompt.bind("<Return>", lambda _event: self._send())
        self.send_button = ttk.Button(compose, text="Send", command=self._send, state=tk.DISABLED)
        self.send_button.pack(side=tk.LEFT, padx=(8, 0))
        self.status = ttk.Label(chat, text=f"Model: {DEFAULT_MODEL}")
        self.status.pack(anchor=tk.W, pady=(6, 0))

        self._reload_projects()
        self.root.after(100, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _reload_projects(self) -> None:
        self.projects = self.store.load()
        self.project_list.delete(0, tk.END)
        for project in self.projects:
            self.project_list.insert(tk.END, project.name)

    def _add_project(self) -> None:
        folder = filedialog.askdirectory(title="Choose the project folder")
        if not folder:
            return
        default_name = Path(folder).name
        name = simpledialog.askstring("Project name", "Name this project:", initialvalue=default_name)
        if not name:
            return
        try:
            project = self.store.add(name, Path(folder))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not add project", str(exc))
            return
        self._reload_projects()
        index = self.projects.index(project)
        self.project_list.selection_set(index)
        self.project_list.event_generate("<<ListboxSelect>>")

    def _remove_project(self) -> None:
        selection = self.project_list.curselection()
        if not selection:
            return
        project = self.projects[selection[0]]
        if not messagebox.askyesno("Remove project", f"Remove {project.name}? Files will not be deleted."):
            return
        self.store.remove(project.name)
        if self.agent is not None:
            self.agent.close()
        self.agent = None
        self._reload_projects()
        self.project_label.config(text="Select or add a project")
        self.send_button.config(state=tk.DISABLED)

    def _select_project(self, _event=None) -> None:
        selection = self.project_list.curselection()
        if not selection:
            return
        project = self.projects[selection[0]]
        if self.agent is not None:
            self.agent.close()
        self.agent = OllamaAgent(DEFAULT_MODEL, DEFAULT_HOST, project.folder)
        self.project_label.config(text=f"{project.name} — {project.folder}")
        self.send_button.config(state=tk.NORMAL)
        self._append("system", f"Project selected: {project.folder}")
        self.prompt.focus_set()

    def _append(self, role: str, text: str) -> None:
        self.transcript.config(state=tk.NORMAL)
        self.transcript.insert(tk.END, f"{role}> {text}\n\n")
        self.transcript.see(tk.END)
        self.transcript.config(state=tk.DISABLED)

    def _send(self) -> None:
        text = self.prompt.get().strip()
        if not text or self.agent is None:
            return
        self.prompt.delete(0, tk.END)
        self._append("you", text)
        self.send_button.config(state=tk.DISABLED)
        self.status.config(text="Working locally…")
        agent = self.agent

        def run() -> None:
            try:
                reply = agent.ask(text, lambda name, args: self.events.put(("tool", f"{name} {args}")))
                self.events.put(("reply", reply))
            except Exception as exc:  # Surface model, browser, and file errors in the UI.
                self.events.put(("error", str(exc)))

        threading.Thread(target=run, daemon=True).start()

    def _poll_events(self) -> None:
        try:
            while True:
                kind, text = self.events.get_nowait()
                if kind == "tool":
                    self._append("tool", text)
                else:
                    self._append("agent" if kind == "reply" else "error", text)
                    self.send_button.config(state=tk.NORMAL if self.agent else tk.DISABLED)
                    self.status.config(text=f"Model: {DEFAULT_MODEL}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _close(self) -> None:
        if self.agent is not None:
            self.agent.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
