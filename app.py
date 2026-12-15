import spaces  # must be imported before torch on ZeroGPU
import torch
import yaml
from datetime import date, datetime
from zoneinfo import ZoneInfo

from smolagents import CodeAgent, tool
from smolagents.models import ChatMessage, Model
from transformers import AutoModelForCausalLM, AutoTokenizer

from Gradio_UI import GradioUI
from tools.final_answer import FinalAnswerTool


# ---------- Tool (written by Jazz) ----------
@tool
def days_until(drive_date: str) -> str:
    """Calculate the number of days until a placement drive.

    Args:
        drive_date: The drive date in YYYY-MM-DD format.
    """
    try:
        target = date.fromisoformat(drive_date)
        today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        days = (target - today).days

        if days > 0:
            unit = "day" if days == 1 else "days"
            return f"{days} {unit} remaining until the drive."
        elif days == 0:
            return "The placement drive is today."
        else:
            days = abs(days)
            unit = "day" if days == 1 else "days"
            return f"The drive was {days} {unit} ago."

    except ValueError:
        return "Invalid date. Use YYYY-MM-DD format."


# ---------- The LLM: runs on the Space's own GPU, so no token is needed ----------
MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
llm = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")


@spaces.GPU(duration=60)
def generate(messages, stop_sequences):
    """Turn a chat into tokens, generate a reply, return (text, tokens in, tokens out)."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    extra = {"stop_strings": stop_sequences, "tokenizer": tokenizer} if stop_sequences else {}
    output = llm.generate(**inputs, max_new_tokens=600, do_sample=False, **extra)
    n_in = inputs["input_ids"].shape[1]
    new_tokens = output[0][n_in:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True), n_in, len(new_tokens)


def to_plain_chat(messages):
    """Convert smolagents messages to system/user/assistant text, merging repeated roles."""
    roles = {"tool-call": "assistant", "tool-response": "user"}
    chat = []
    for message in messages:
        role = str(getattr(message["role"], "value", message["role"]))
        role = roles.get(role, role)
        content = message["content"]
        if not isinstance(content, str):
            content = "\n".join(part["text"] for part in content if part["type"] == "text")
        if chat and chat[-1]["role"] == role:
            chat[-1]["content"] += "\n" + content
        else:
            chat.append({"role": role, "content": content})
    return chat


class LocalModel(Model):
    """Lets the agent use the model above."""

    def __init__(self):
        super().__init__()
        self.last_input_token_count = 0
        self.last_output_token_count = 0

    def __call__(self, messages, stop_sequences=None, **kwargs):
        text, n_in, n_out = generate(to_plain_chat(messages), stop_sequences or [])
        self.last_input_token_count = n_in
        self.last_output_token_count = n_out
        for stop in stop_sequences or []:
            text = text.split(stop)[0]
        return ChatMessage(role="assistant", content=text)


# ---------- The agent ----------
with open("prompts.yaml", "r") as stream:
    prompt_templates = yaml.safe_load(stream)

agent = CodeAgent(
    model=LocalModel(),
    tools=[FinalAnswerTool(), days_until],  # final_answer must stay
    max_steps=6,
    verbosity_level=1,
    prompt_templates=prompt_templates,
)

if __name__ == "__main__":
    GradioUI(agent).launch()
