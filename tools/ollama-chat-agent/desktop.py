"""Tkinter desktop interface for project-scoped local Ollama chat."""

from __future__ import annotations

import queue
import hashlib
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from agent import DEFAULT_HOST, DEFAULT_MODEL, OllamaAgent
from config_proposal import ConfigurationProposal
from credentials import redact_tool_arguments
from projects import Project, ProjectStore
from settings import SETTINGS_SCHEMA, SettingsStore
from windows_hello import verify_identity


class SettingsEditor(ttk.Frame):
    """Generate project setting controls entirely from SETTINGS_SCHEMA."""

    def __init__(self, parent):
        super().__init__(parent, padding=10)
        self.project: Project | None = None
        self.variables: dict[str, tk.Variable] = {}
        self.settings_fingerprint = ""
        self._show_empty()

    def _show_empty(self) -> None:
        for child in self.winfo_children():
            child.destroy()
        ttk.Label(self, text="Select a project to edit its settings.").pack(anchor=tk.W)

    def load_project(self, project: Project) -> None:
        self.project = project
        for child in self.winfo_children():
            child.destroy()
        self.variables = {}
        store = SettingsStore.for_project(project.folder)
        store.ensure_exists()
        values = store.load()
        self.settings_fingerprint = hashlib.sha256(store.path.read_bytes()).hexdigest()
        ttk.Label(self, text=f"Settings — {project.name}", font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 8)
        )
        row = 1
        section = None
        for definition in SETTINGS_SCHEMA:
            if definition.section != section:
                section = definition.section
                ttk.Label(self, text=section, font=("Segoe UI", 11, "bold")).grid(
                    row=row, column=0, columnspan=3, sticky=tk.W, pady=(8, 2)
                )
                row += 1
            ttk.Label(self, text=definition.label).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
            if definition.kind == "boolean":
                variable = tk.BooleanVar(value=bool(values[definition.key]))
                control = ttk.Checkbutton(self, variable=variable, text="Allowed")
            else:
                variable = tk.IntVar(value=int(values[definition.key]))
                control = tk.Scale(
                    self,
                    variable=variable,
                    from_=definition.minimum,
                    to=definition.maximum,
                    resolution=definition.step,
                    orient=tk.HORIZONTAL,
                    length=260,
                )
            self.variables[definition.key] = variable
            control.grid(row=row, column=1, sticky=tk.W)
            ttk.Label(self, text=definition.description, foreground="#555555").grid(
                row=row, column=2, sticky=tk.W, padx=(10, 0)
            )
            row += 1
        ttk.Button(self, text="Save settings", command=self._save).grid(row=row, column=0, sticky=tk.W, pady=(12, 0))
        ttk.Button(self, text="Reload from JSON", command=lambda: self.load_project(project)).grid(
            row=row, column=1, sticky=tk.W, pady=(12, 0)
        )
        self.columnconfigure(2, weight=1)

    def _save(self) -> None:
        if self.project is None:
            return
        values = {key: variable.get() for key, variable in self.variables.items()}
        store = SettingsStore.for_project(self.project.folder)
        try:
            current_fingerprint = hashlib.sha256(store.path.read_bytes()).hexdigest()
            if current_fingerprint != self.settings_fingerprint:
                raise ValueError("settings.json changed since this page loaded; reload before saving")
            store.save(values)
            self.settings_fingerprint = hashlib.sha256(store.path.read_bytes()).hexdigest()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save settings", str(exc))
            return
        messagebox.showinfo("Settings saved", "The new settings apply to the next tool call.")


class DesktopApp:
    def __init__(self, root: tk.Tk, store: ProjectStore | None = None):
        self.root = root
        self.store = store or ProjectStore()
        self.projects: list[Project] = []
        self.agent: OllamaAgent | None = None
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.transcript_entries: list[tuple[str, str, str | None]] = []
        self.sensitive_visible = False

        root.title("Local Ollama Agent")
        root.geometry("1050x700")
        root.minsize(760, 500)

        outer = ttk.Panedwindow(root, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True)
        sidebar = ttk.Frame(outer, padding=8)
        right = ttk.Frame(outer)
        outer.add(sidebar, weight=1)
        outer.add(right, weight=4)

        ttk.Label(sidebar, text="Projects", font=("Segoe UI", 12, "bold")).pack(anchor=tk.W)
        self.project_list = tk.Listbox(sidebar, exportselection=False)
        self.project_list.pack(fill=tk.BOTH, expand=True, pady=8)
        self.project_list.bind("<<ListboxSelect>>", self._select_project)
        buttons = ttk.Frame(sidebar)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Add", command=self._add_project).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(buttons, text="Remove", command=self._remove_project).pack(side=tk.LEFT, expand=True, fill=tk.X)

        notebook = ttk.Notebook(right)
        notebook.pack(fill=tk.BOTH, expand=True)
        chat = ttk.Frame(notebook, padding=8)
        self.settings_editor = SettingsEditor(notebook)
        notebook.add(chat, text="Chat")
        notebook.add(self.settings_editor, text="Settings")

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
        self.stop_button = ttk.Button(compose, text="Stop", command=self._stop, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))
        self.sensitive_button = ttk.Button(
            compose,
            text="Show sensitive details",
            command=self._toggle_sensitive_details,
        )
        self.sensitive_button.pack(side=tk.LEFT, padx=(8, 0))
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
        self.settings_editor._show_empty()
        self.send_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)

    def _select_project(self, _event=None) -> None:
        selection = self.project_list.curselection()
        if not selection:
            return
        project = self.projects[selection[0]]
        self._hide_sensitive_details()
        if self.agent is not None:
            self.agent.close()
        self.agent = OllamaAgent(
            DEFAULT_MODEL,
            DEFAULT_HOST,
            project.folder,
            passphrase_prompt=self._request_passphrase,
        )
        self.settings_editor.load_project(project)
        self.project_label.config(text=f"{project.name} — {project.folder}")
        self.send_button.config(state=tk.NORMAL)
        self._append("system", f"Project selected: {project.folder}")
        self.prompt.focus_set()

    def _append(self, role: str, text: str, sensitive_text: str | None = None) -> None:
        self.transcript_entries.append((role, text, sensitive_text))
        self._render_transcript()

    def _render_transcript(self) -> None:
        self.transcript.config(state=tk.NORMAL)
        self.transcript.delete("1.0", tk.END)
        for role, redacted, sensitive in self.transcript_entries:
            text = sensitive if self.sensitive_visible and sensitive is not None else redacted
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
                reply = agent.ask(
                    text,
                    lambda name, args: self.events.put((
                        "tool",
                        (
                            f"{name} {redact_tool_arguments(name, args)}",
                            f"{name} {args}",
                        ),
                    )),
                )
                self.events.put(("reply", reply))
                if agent.tools.pending_proposal is not None:
                    self.events.put(("proposal", agent.tools.pending_proposal))
                    agent.tools.pending_proposal = None
            except Exception as exc:  # Surface model, browser, and file errors in the UI.
                self.events.put(("error", str(exc)))

        threading.Thread(target=run, daemon=True).start()

    def _poll_events(self) -> None:
        try:
            while True:
                kind, text = self.events.get_nowait()
                if kind == "tool":
                    redacted, sensitive = text
                    self._append("tool", str(redacted), str(sensitive))
                elif kind == "secret_request":
                    prompt, response = text
                    secret = simpledialog.askstring(
                        "Credential passphrase",
                        str(prompt),
                        show="*",
                        parent=self.root,
                    )
                    response.put(secret)
                elif kind == "hello_result":
                    verified, message = text
                    self.sensitive_button.config(state=tk.NORMAL)
                    if verified:
                        self.sensitive_visible = True
                        self.sensitive_button.config(text="Hide sensitive details")
                        self._render_transcript()
                        self.root.after(60_000, self._hide_sensitive_details)
                    else:
                        messagebox.showerror("Sensitive details remain hidden", str(message))
                elif kind == "proposal":
                    self._show_proposal(text)
                else:
                    self._append("agent" if kind == "reply" else "error", str(text))
                    self.send_button.config(state=tk.NORMAL if self.agent else tk.DISABLED)
                    self.stop_button.config(state=tk.DISABLED)
                    self.status.config(text=f"Model: {DEFAULT_MODEL}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _show_proposal(self, proposal: object) -> None:
        if not isinstance(proposal, ConfigurationProposal):
            return
        window = tk.Toplevel(self.root)
        window.title("Review configuration proposal")
        window.geometry("900x650")
        window.transient(self.root)
        window.grab_set()
        ttk.Label(
            window,
            text="Review the exact diff. Nothing changes until you click Approve.",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor=tk.W, padx=10, pady=10)
        diff_view = tk.Text(window, wrap=tk.NONE, font=("Consolas", 10))
        diff_view.pack(fill=tk.BOTH, expand=True, padx=10)
        diff_view.tag_configure("added", background="#d9f7d9")
        diff_view.tag_configure("removed", background="#ffdede")
        diff_view.tag_configure("header", foreground="#5555aa")
        for line in proposal.diff.splitlines(keepends=True):
            tag = None
            if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
                tag = "header"
            elif line.startswith("+"):
                tag = "added"
            elif line.startswith("-"):
                tag = "removed"
            diff_view.insert(tk.END, line, tag)
        diff_view.config(state=tk.DISABLED)
        buttons = ttk.Frame(window, padding=10)
        buttons.pack(fill=tk.X)

        def approve() -> None:
            try:
                proposal.apply()
            except (OSError, RuntimeError, ValueError) as exc:
                messagebox.showerror("Proposal could not be applied", str(exc), parent=window)
                return
            current = self._selected_project()
            if current is not None:
                self.settings_editor.load_project(current)
                if self.agent is not None:
                    self.agent.close()
                self.agent = OllamaAgent(
                    DEFAULT_MODEL,
                    DEFAULT_HOST,
                    current.folder,
                    passphrase_prompt=self._request_passphrase,
                )
            window.destroy()
            self._append("system", "Approved configuration applied exactly as reviewed.")

        ttk.Button(buttons, text="Approve", command=approve).pack(side=tk.RIGHT)
        ttk.Button(buttons, text="Reject", command=window.destroy).pack(side=tk.RIGHT, padx=(0, 8))

    def _selected_project(self) -> Project | None:
        selection = self.project_list.curselection()
        if not selection:
            return None
        return self.projects[selection[0]]

    def _request_passphrase(self, prompt: str) -> str | None:
        response: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self.events.put(("secret_request", (prompt, response)))
        return response.get()

    def _stop(self) -> None:
        if self.agent is not None:
            self.agent.cancel()
            self.status.config(text="Stopping after the current local operation…")

    def _toggle_sensitive_details(self) -> None:
        if self.sensitive_visible:
            self._hide_sensitive_details()
            return
        self.sensitive_button.config(state=tk.DISABLED)

        def verify() -> None:
            self.events.put((
                "hello_result",
                verify_identity("Confirm your identity to reveal sensitive chat details."),
            ))

        threading.Thread(target=verify, daemon=True).start()

    def _hide_sensitive_details(self) -> None:
        if not self.sensitive_visible:
            return
        self.sensitive_visible = False
        self.sensitive_button.config(text="Show sensitive details", state=tk.NORMAL)
        self._render_transcript()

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
