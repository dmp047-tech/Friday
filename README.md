# FRIDAY

[![tests](https://github.com/dmp047-tech/Friday/actions/workflows/tests.yml/badge.svg)](https://github.com/dmp047-tech/Friday/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen)](pyproject.toml)

**One AI assistant, every brain.** FRIDAY talks to **Claude**, **ChatGPT**, **Gemini**, **Groq** and **local LLMs** (Ollama, LM Studio, llama.cpp) through one chat, and picks the best one for each question.

- 🧠 **Smart routing.** Coding goes to Claude, research to Gemini, quick questions to your local model, and everything else to the strongest model you have set up.
- 🏛️ **Council mode.** Every available model answers at once, then the best one merges them into a single, checked answer.
- 🔒 **Private mode.** Nothing leaves your computer: only local models are used.
- 🔁 **Automatic fallback.** If a model is down, rate-limited or out of credit, FRIDAY quietly tries the next one.
- 💬 **Terminal chat and a web UI**, both remembering the conversation.
- 📦 **Zero dependencies.** Pure Python standard library. Python 3.9+.

## Quick start

```bash
git clone https://github.com/dmp047-tech/Friday.git
cd Friday
pip install -e .
cp .env.example .env      # then add the keys you have
friday                    # start chatting
```

You only need **one** of these:

| Brain | How to enable |
|---|---|
| Claude | `ANTHROPIC_API_KEY` from [console.anthropic.com](https://console.anthropic.com) |
| ChatGPT | `OPENAI_API_KEY` from [platform.openai.com](https://platform.openai.com/api-keys) |
| Gemini | `GEMINI_API_KEY` from [aistudio.google.com](https://aistudio.google.com/apikey) |
| Groq | `GROQ_API_KEY` from [console.groq.com/keys](https://console.groq.com/keys) |
| Local (Ollama) | Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b` |
| Local (LM Studio, llama.cpp, vLLM) | Set `FRIDAY_LOCAL_OPENAI_URL`, e.g. `http://127.0.0.1:1234/v1` |

Check what's ready with `friday status`.

## Usage

```bash
friday                              # interactive chat
friday ask "Explain recursion"      # one question
friday --mode council ask "..."     # all models, one merged answer
friday --mode private               # local models only
friday serve                        # web UI at http://127.0.0.1:8765
```

Inside the chat:

```
/use auto | council | private | claude | openai | gemini | groq | local | local-server
/status   /clear   /help   /exit
```

## How routing works

| Question looks like | Tried in this order |
|---|---|
| Code, bugs, errors | Claude → ChatGPT → Groq → Gemini → local |
| Research, compare, explain | Gemini → Claude → ChatGPT → Groq → local |
| Writing, emails, stories | Claude → ChatGPT → Gemini → Groq → local |
| Short and quick | Local → Groq → Gemini → ChatGPT → Claude |
| Anything else | Claude → ChatGPT → Gemini → Groq → local |

Models you haven't set up are skipped. Edit `ROUTES` in `friday/router.py` to change it.

## Use it from Python

```python
from friday import create_friday

friday = create_friday()
friday.set_mode("council")
reply = friday.ask("What are three good ways to learn Rust?")
print(reply.provider, reply.text)
```

## Configuration

All settings are environment variables, read from your environment, `./.env` or `~/.friday/.env`. See [`.env.example`](.env.example) for model names, the Ollama host, timeouts and the system prompt.

## Privacy and security

- Your keys stay in your `.env` file, which is git-ignored.
- In `private` mode no request leaves your machine.
- The web UI listens on `127.0.0.1` only and rejects requests from other hosts and websites.

## Project layout

```
friday/
  config.py     settings and .env loading
  providers.py  Claude, ChatGPT, Gemini, Groq, Ollama, OpenAI-compatible local servers
  router.py     routing, fallback, council and private modes, memory
  cli.py        terminal chat and commands
  web.py        local web UI
tests/          unit tests (python -m unittest discover -s tests -t .)
```

## Roadmap

- Voice input and spoken replies
- Streaming replies
- Tools: web search, files, calendar
- Long-term memory

## Contributing

Ideas and pull requests are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md), and please report security problems privately as described in [SECURITY.md](SECURITY.md).

## License

MIT
