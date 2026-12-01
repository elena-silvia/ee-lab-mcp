"""my_host.py: my own MCP host.

It does what Claude Desktop does, in ~100 lines:
  1. start my MCP server (server.py) and ask for its tools
  2. send my question + the tool list to Claude (the model, via the API)
  3. when Claude asks for a tool, call it on the server and send the result back
  4. repeat until Claude gives a final answer

Run:   python my_host.py "Simulate an RC low-pass with R=1k and C=100n"
Needs: pip install anthropic   and the ANTHROPIC_API_KEY environment variable.
"""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import anthropic
from mcp import Client, StdioServerParameters

MODEL = "claude-sonnet-5-5"   # which Claude model to use
MAX_TURNS = 10                # safety limit: stop if Claude keeps calling tools forever
HERE = Path(__file__).parent  # the folder this file is in
PLOTS = HERE / "host_output"  # where we save the plots Claude receives

# How to start the server: the same information as in claude_desktop_config.json.
SERVER = StdioServerParameters(
    command=sys.executable,                                   # the Python running this script
    args=[str(HERE / "server.py"), "--transport", "stdio"],
    env=dict(os.environ),  # pass ALL my env vars (e.g. NGSPICE_PATH); by default only a few are passed
)


# ---------------------------------------------------------------------------
# Translators: MCP and the Claude API describe the same things in slightly
# different shapes, so the host converts between them.
# ---------------------------------------------------------------------------
def tools_for_claude(mcp_tools):
    """MCP tool list -> the format the Claude API expects."""
    return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in mcp_tools]


def result_for_claude(mcp_result, tool_name):
    """MCP tool result (text + images) -> content blocks for the Claude API."""
    blocks = []
    for item in mcp_result.content:
        if item.type == "text":
            blocks.append({"type": "text", "text": item.text})
        elif item.type == "image":
            blocks.append({"type": "image",
                           "source": {"type": "base64", "media_type": item.mime_type, "data": item.data}})
            PLOTS.mkdir(exist_ok=True)                        # also save it so I can look at it
            path = PLOTS / f"{tool_name}_{len(list(PLOTS.iterdir())) + 1}.png"
            path.write_bytes(base64.b64decode(item.data))
            print(f"   (plot saved: {path.name})")
    return blocks


# ---------------------------------------------------------------------------
# The agent loop: this is the heart of every AI host.
# ---------------------------------------------------------------------------
async def run(question, claude):
    async with Client(SERVER) as server:                      # start server.py + MCP handshake
        tools = tools_for_claude((await server.list_tools()).tools)
        print(f"Connected. The server offers {len(tools)} tools: {[t['name'] for t in tools]}\n")

        messages = [{"role": "user", "content": question}]    # the conversation so far

        for turn in range(1, MAX_TURNS + 1):
            # 1) Ask Claude. It sees: server instructions, tool menu, conversation.
            response = await claude.messages.create(
                model=MODEL, max_tokens=4096,
                system=server.instructions or "",
                tools=tools, messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            for block in response.content:                    # show Claude's text
                if block.type == "text" and block.text.strip():
                    print(f"CLAUDE: {block.text}\n")

            # 2) No tool requested? Then this is the final answer.
            if response.stop_reason != "tool_use":
                return

            # 3) Run every tool Claude asked for, on MY server, and collect the results.
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"-> turn {turn}: Claude calls {block.name}({json.dumps(block.input)[:150]})")
                    mcp_result = await server.call_tool(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": result_for_claude(mcp_result, block.name),
                                    "is_error": bool(mcp_result.is_error)})

            # 4) Send the results back as the next "user" message, then loop.
            messages.append({"role": "user", "content": results})

        print(f"Stopped after {MAX_TURNS} turns (safety limit).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python my_host.py "your question"')
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set the ANTHROPIC_API_KEY environment variable first (see console.anthropic.com).")
    asyncio.run(run(sys.argv[1], anthropic.AsyncAnthropic()))
