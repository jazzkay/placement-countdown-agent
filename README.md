# Placement Countdown Agent

An AI agent that answers plain-English questions about placement drive dates.

**Live demo:** https://huggingface.co/spaces/jazzkayyy/placement-countdown-agent

> **You:** How long until my drive on 5 February 2027?
> **Agent:** 52 days remaining until the drive. *(asked on 15 December 2026)*

## How it works

1. **Think:** the model reads the question and picks the `days_until` tool.
2. **Act:** it converts the date to `YYYY-MM-DD` and writes Python code that calls the tool.
3. **Observe:** it reads the tool's result and gives the final answer.

An LLM doesn't know today's date and can slip on arithmetic, so the tool does the calculation. It uses the current date in India (`Asia/Kolkata`) and handles past, same-day and invalid dates.

## Built with

- [smolagents](https://github.com/huggingface/smolagents): runs the agent loop (up to 6 steps)
- [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct): the open-source LLM
- Gradio on Hugging Face Spaces (ZeroGPU): the chat interface and hosting

## Main files

| File | Purpose |
|---|---|
| `app.py` | The `days_until` tool, the model wrapper and the agent |
| `Gradio_UI.py` | Chat interface |
| `prompts.yaml` | The agent's prompts |

## Limitations

- It is built only for questions about drive dates, and may guess on anything else.
- Each question starts fresh, so it can't answer follow-ups.
- It handles one date at a time.

## Credits

- `days_until` tool: written by Jaspreet Kaur
- Model wrapper and Space setup: written with AI assistance (Claude)
- Starter template, chat interface and prompts: [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
