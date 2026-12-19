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

Use **Add** to choose a folder and assign a project name. Projects persist between launches in `%LOCALAPPDATA%\OllamaChatAgent\projects.json`. Selecting a project starts a fresh conversation whose file operations are rooted in that folder. The model can list, read, create, and replace text files there, and can open, inspect, click, or type in the controlled Chrome window.

Webpages are untrusted input. Review requests that would upload files, disclose private data, send messages, submit forms, purchase anything, or delete data before allowing the agent to perform them.

### Standalone runtime boundaries

This application is independent of Codex and does not use or require Codex Computer Use. Its browser support is implemented directly with Selenium and its own local runtime rules. The exposed browser tools can navigate HTTP(S), read page text, click CSS-selected elements, and type text. There is no shell execution, arbitrary JavaScript, file-upload, browser-profile escape, or unrestricted filesystem tool. These code-level limits remain in force even when the model is instructed otherwise.

Workflow guidance and tool authorization are configurable per project in `.ollama-agent/rules.md`. The desktop app creates a documented starter file when a project is added. Under `## Tool permissions`, set each known tool to `allow` or `deny`; the file is reparsed and validated before every tool call, so saving a change immediately changes runtime authorization. Put human instructions—such as how to pause for sign-in help, which sites to use, or preferred browser habits—under `## Workflow guidance`.

The model's file tools cannot read or alter `.ollama-agent`, so it cannot grant itself permissions or inspect its Chrome profile. Edit `rules.md` yourself in the project folder. Markdown permissions cannot override the mandatory assigned-folder boundary or create capabilities the application does not expose. An invalid, duplicate, or unknown permission entry fails closed by stopping tool execution with a visible error.

Example:

```markdown
## Tool permissions

- `read_text_file`: allow
- `write_text_file`: deny
- `chrome_open_url`: allow
- `chrome_click`: deny

## Workflow guidance

If a sign-in challenge appears, tell me what is needed and wait for help.
```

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
