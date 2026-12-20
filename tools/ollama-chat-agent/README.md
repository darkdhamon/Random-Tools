# Ollama Chat Agent

A private, locally running chat agent for Ollama with a native desktop window and a real multi-step tool-calling loop. It keeps a persistent list of named projects, limits file tools to the selected project folder, and can control a dedicated Chrome window for ordinary web workflows.

## Model choice

The default is `dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b`, an installed 4.5B Qwen 3.5 derivative with reduced refusals. Ollama reports native `tools`, `thinking`, and `vision` capabilities for this exact model. It is a practical first choice for this PC (Ryzen 9 7950X, 63 GB RAM, Radeon RX 6650 XT) because its 3.4 GB Q4 model is responsive enough for interactive use while retaining structured tool calling.

Community uncensored weights deserve extra caution: they may be less reliable, less thoroughly evaluated, and more willing to follow malicious instructions. Tool permissions—not model refusals—are therefore the security boundary. File paths are validated in code, symlinks and junctions are rejected, and reads and writes cannot escape the selected project folder. Chrome keeps its profile, driver cache, crash data, and downloads under `.ollama-agent` or `downloads` inside that project. Navigation accepts only `http` and `https` URLs.

## Requirements

- Python 3.10 or newer (including Tkinter)
- Ollama 0.40 or newer
- The default model installed locally
- Google Chrome

Start Ollama and install the model if needed:

```powershell
ollama serve
ollama pull dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b
```

Install the Chrome automation dependency:

```powershell
python -m pip install -r requirements.txt
```

## Desktop app

```powershell
python desktop.py
```

Use **Add** to choose a folder and assign a project name. Projects persist between launches in `%LOCALAPPDATA%\OllamaChatAgent\projects.json`. Selecting a project restores its most recent conversation or creates the first one; all file operations are rooted in that folder. The model can list, read, create, and replace text files there, and can open, inspect, click, or type in the controlled Chrome window.

Browser inspection assigns short `@e` references to visible controls and follows same-origin frames and nested Shadow DOM. Click, typing, and credential tools accept those references, which lets the agent operate modern component-based sites without inventing brittle CSS selectors. Refresh the interactive-element list after navigation or a major page update because references are intentionally page-local and temporary.

The browser layer stabilizes navigation, refreshes stale component references by semantic identity, and sends native keyboard actions to focused Shadow DOM fields. Text entry rejects buttons, radios, and checkboxes. Within a task, identical failed tool calls are blocked until navigation, a page-changing click, or successful element rediscovery changes browser state; the model is instructed to diagnose the failure and choose a different route. A one-time-code page that no configured tool can read is preserved as a user-action handoff instead of retried or guessed.

Each project can contain multiple persistent conversations. Use **New conversation** in the sidebar to start another thread, and select any earlier thread to restore its compacted/recent context. Conversation files live under the protected `.ollama-agent/conversations` directory with sensitive tool arguments redacted. The app adds `.ollama-agent/` to the repository's local Git exclude file when possible so runtime state does not appear as source changes.

Model thinking is enabled by default. When Ollama emits a `message.thinking` stream, the desktop shows it live in a visually separate panel above the transcript; it reports clearly when the selected model emits no thinking instead of fabricating an explanation. The agent is instructed to continue pursuing the requested outcome until it completes, encounters a genuine user-only blocker, or you click **Stop**. The maximum-tool-round setting is an adjustable emergency ceiling rather than a normal stopping target.

The project root `AGENTS.md` is pinned into every conversation. Workflow Markdown whose filename matches the active request is loaded automatically, and any AGENTS/workflow file read during work is pinned for the remainder of the conversation. Older messages are compacted into a durable task summary at the configurable context threshold while the pinned instructions and recent messages remain verbatim.

The **Ollama context window** setting defaults to 32,768 tokens and is sent as `num_ctx` on every request, leaving practical room for pinned instructions, conversation history, tool definitions, and model output. Workflow auto-discovery is limited to Markdown inside an actual `Workflow` directory so unrelated files that merely mention the word are not pinned.

The **Settings** page is generated from the definitions in `settings.py`. Boolean permissions appear as on/off controls and numeric settings appear as sliders. Adding a new definition to that schema automatically adds its validated control. Saving updates the active project's `.ollama-agent/settings.json`; **Reload from JSON** imports manual file edits. A stale Settings page refuses to overwrite a JSON file that changed after the page loaded.

Webpages are untrusted input. Review requests that would upload files, disclose private data, send messages, submit forms, purchase anything, or delete data before allowing the agent to perform them.

### Standalone runtime boundaries

This application is independent of Codex and does not use or require Codex Computer Use. Its browser support is implemented directly with Selenium and its own local runtime rules. The exposed browser tools can navigate HTTP(S), read page text, click CSS-selected elements, and type text. There is no shell execution, arbitrary JavaScript, file-upload, browser-profile escape, or unrestricted filesystem tool. These code-level limits remain in force even when the model is instructed otherwise.

Browser actions are visible by default: the controlled page scrolls targets into view, animates an on-page cursor, highlights the target, and types character-by-character. Delays are adjustable on the Settings page. The agent can inspect visible interactive elements and their generated selectors before acting. Dead or disconnected WebDriver sessions are recreated once automatically; normal website/DNS errors remain ordinary tool errors rather than being mislabeled as browser crashes.

Non-sensitive rotating diagnostics are written to `.ollama-agent/logs/app.log`, with three backups, alongside Selenium's `.ollama-agent/chromedriver.log`. Application logs record model/task lifecycle, tool names and success/failure types, compaction, navigation hostnames, and browser recovery. They intentionally omit prompts, tool arguments, page contents, URLs beyond hostname, credentials, and other sensitive values.

The authoritative enforceable configuration is `.ollama-agent/settings.json`. It contains validated tool permissions and numeric runtime settings. Values are reread at execution time, so saving a UI or manual JSON change immediately affects the next tool call. Unknown keys, incorrect types, and out-of-range values fail closed. Future repeatable-task capabilities—Git, for example—can add their own tool and permission definition to the same schema; this version does not expose Git or shell execution.

Plain human-readable project and workflow instructions live separately in `.ollama-agent/rules.md`. Use it for preferences such as how to handle sign-in friction, which sites to use, or repeatable workflow guidance. Markdown is included in the local model's system context but does not grant tool access.

You can also discuss configuration changes in chat. The model may call the proposal tool to draft JSON settings and/or complete Markdown guidance. The desktop shows a color-highlighted file diff, writes nothing before review, and applies the exact proposal only when you click **Approve**. Approval is rejected if either reviewed file changed after the preview. The model cannot click Approve or modify `.ollama-agent` through ordinary file tools.

### Credentials and sensitive transcript details

The `chrome_fill_portable_credential` tool supports the repository's `*Credential.portable.json` format. It asks for the portable passphrase in a masked local desktop prompt, decrypts in process, and fills the selected Chrome username and password fields directly. Neither value is returned to the model or normal transcript. It does not execute a project PowerShell script.

Ordinary Chrome typing is redacted in the visible transcript, as are tool fields named password, passphrase, secret, token, or credential. The unredacted tool call is retained only in application memory. **Show sensitive details** invokes Windows Hello before displaying those retained values and automatically hides them again after 60 seconds. Passwords used by the portable-credential tool are never added to that revealable log.

Neither JSON permissions nor Markdown guidance can disable the assigned-project-folder boundary or create a capability that the application does not expose.

## Terminal app

From this directory:

```powershell
python agent.py --workspace "C:\path\the-agent-may-read"
```

Use `/exit` to quit. For a single prompt:

```powershell
python agent.py --workspace . --prompt "What time is it? Use the appropriate tool."
```

Override the model with `--model` or `OLLAMA_AGENT_MODEL`, and the server with `--host` or `OLLAMA_HOST`.

## Test

```powershell
python -m unittest -v
```

The automated tests do not require a running model or browser. A live model verification requires Ollama to be running and should show a `[tool] ...` line before the final answer. Selenium Manager obtains a matching Chrome driver automatically on first browser use and stores it inside the active project.
