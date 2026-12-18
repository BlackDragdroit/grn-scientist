"""Check that Anthropic credentials work and do one tool-call round trip.

Usage: uv run python scripts/smoke_claude.py [model]
Model defaults to $AGENT_MODEL, then claude-sonnet-5-5.
"""

import json
import os
import sys

import anthropic
from dotenv import load_dotenv

load_dotenv()

model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("AGENT_MODEL", "claude-sonnet-5-5")
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

try:
    available = [m.id for m in client.models.list()]
except anthropic.AuthenticationError:
    sys.exit("Authentication failed. Set ANTHROPIC_API_KEY in .env (copy .env.example).")

print("Models available:", ", ".join(available))
if model not in available:
    sys.exit(f"\n{model} is not available to this key.")

TOOLS = [
    {
        "name": "ping",
        "description": "Returns 'pong' plus whatever message you send.",
        "input_schema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    }
]

messages = [
    {"role": "user", "content": "Call the ping tool with message 'hello', then tell me what it returned."}
]
resp = client.messages.create(model=model, max_tokens=1024, tools=TOOLS, messages=messages)
if resp.stop_reason == "refusal":
    sys.exit(f"Refused: {resp.stop_details}")

calls = [b for b in resp.content if b.type == "tool_use"]
if not calls:
    text = "".join(b.text for b in resp.content if b.type == "text")
    sys.exit(f"\n{model} did not call the tool. Reply was: {text!r}")

call = calls[0]
print(f"\nTool call: {call.name}({json.dumps(call.input)})")

messages.append({"role": "assistant", "content": resp.content})
messages.append(
    {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": f"pong: {call.input.get('message')}"}
        ],
    }
)
final = client.messages.create(model=model, max_tokens=1024, tools=TOOLS, messages=messages)
print("Final answer:", "".join(b.text for b in final.content if b.type == "text"))
print(f"\nOK: tool calling works end to end on {model}.")
