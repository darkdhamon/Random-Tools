# Ollama Chat Agent

A private, locally running chat agent for Ollama with a real multi-step tool-calling loop. It can get the local time, perform safe arithmetic, and list or read files inside a configured workspace. File tools are read-only and reject paths outside that workspace.

## Model choice

The default is `dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b`, an installed 4.5B Qwen 3.5 derivative with reduced refusals. Ollama reports native `tools`, `thinking`, and `vision` capabilities for this exact model. It is a practical first choice for this PC (Ryzen 9 7950X, 63 GB RAM, Radeon RX 6650 XT) because its 3.4 GB Q4 model is responsive enough for interactive use while retaining structured tool calling.

Community uncensored weights deserve extra caution: they may be less reliable, less thoroughly evaluated, and more willing to follow malicious instructions. Tool permissions—not model refusals—are therefore the security boundary. This initial agent exposes only bounded, read-only file tools and safe arithmetic. Do not add browser, email, shell, or write tools without confirmation and least-privilege controls.

## Requirements

- Python 3.10 or newer
- Ollama 0.40 or newer
- The default model installed locally

Start Ollama and install the model if needed:

```powershell
ollama serve
ollama pull dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b
```

## Run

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

The automated tests do not require a running model. A live verification requires Ollama to be running and should show a `[tool] ...` line before the final answer.
