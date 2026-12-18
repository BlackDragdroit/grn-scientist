"""Check that the xAI key works, list available models, and do one tool-call round trip.

Usage: uv run python scripts/smoke_grok.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

key = os.getenv("XAI_API_KEY")
if not key:
    sys.exit("XAI_API_KEY is not set. Copy .env.example to .env and fill it in.")

client = OpenAI(api_key=key, base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"))

print("Models available to this key:")
for m in client.models.list():
    print("  ", m.id)

model = os.getenv("GROK_MODEL")
if not model:
    sys.exit("\nGROK_MODEL is not set. Pick one from the list above and put it in .env.")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Returns 'pong' plus whatever message you send.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    }
]

messages = [{"role": "user", "content": "Call the ping tool with message 'hello', then tell me what it returned."}]
reply = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
msg = reply.choices[0].message

if not msg.tool_calls:
    sys.exit(f"\nModel {model} did not call the tool. Reply was: {msg.content!r}")

call = msg.tool_calls[0]
args = json.loads(call.function.arguments)
print(f"\nTool call: {call.function.name}({args})")

messages.append(msg)
messages.append({"role": "tool", "tool_call_id": call.id, "content": f"pong: {args.get('message')}"})
final = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
print("Final answer:", final.choices[0].message.content)
print("\nOK: tool calling works end to end.")
