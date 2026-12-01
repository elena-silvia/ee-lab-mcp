"""Call the server over HTTP with a real MCP client, the same protocol Claude uses.

Usage:  python tests/client_demo.py http://localhost:8000/mcp [API_KEY]
"""
import asyncio
import base64
import json
import sys
from pathlib import Path

from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/mcp"
KEY = sys.argv[2] if len(sys.argv) > 2 else None
OUT = Path(__file__).parent / "demo_output"


async def call(client, name, args):
    res = await client.call_tool(name, args)
    texts = [c.text for c in res.content if c.type == "text"]
    for i, c in enumerate(c for c in res.content if c.type == "image"):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}_{i}.png").write_bytes(base64.b64decode(c.data))
    return json.loads(texts[0]), sum(c.type == "image" for c in res.content)


async def main():
    headers = {"Authorization": f"Bearer {KEY}"} if KEY else {}
    transport = streamable_http_client(URL, http_client=create_mcp_http_client(headers=headers))
    async with Client(transport) as client:
        tools = await client.list_tools()
        print("Tools:", [t.name for t in tools.tools])

        rc = "V1 in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n"
        r, n = await call(client, "simulate_circuit", {"netlist": rc, "analysis": "ac", "probes": ["out"]})
        print("RC low-pass f_3dB:", r["metrics"]["out"]["f_3db_high"], f"(theory 1.5915k), {n} plot")

        amp = """VCC vcc 0 12
VEE vee 0 -12
Vin in 0 SIN(0 1 1k) AC 1
R1 in inv 10k
R2 inv out 100k
X1 0 inv out vcc vee OPAMP_RAIL"""
        r, n = await call(client, "simulate_circuit", {"netlist": amp, "analysis": "tran", "probes": ["out"],
                                                       "tran_step": "2u", "tran_stop": "12m", "tran_start": "2m",
                                                       "analyze_spectrum": True})
        s = r["spectrum_analysis_of_out"]
        print(f"Inverting amp x10, 1 V in: Vpp={r['metrics']['out']['peak_to_peak']}, THD={s['THD_pct']}%, "
              f"warnings={s['warnings']}  ({n} plots)")

        r, n = await call(client, "sweep_component", {"netlist": amp.replace("SIN(0 1 1k)", "SIN(0 0.5 1k)"),
                                                      "component": "R2", "values": ["47k", "100k", "150k", "220k"],
                                                      "analysis": "tran", "probe": "out", "metric": "THD_pct",
                                                      "tran_step": "2u", "tran_stop": "12m", "tran_start": "2m"})
        print("THD vs R2 (gain):", [(x["R2"], x.get("THD_pct")) for x in r["results"]])

        csv = "Time,CH1\n" + "\n".join(f"{i/48000},{__import__('math').sin(2*3.14159265*1000*i/48000)+0.01*__import__('math').sin(2*3.14159265*3000*i/48000)}" for i in range(4800))
        r, n = await call(client, "analyze_signal", {"csv_text": csv})
        print("Signal: f0 =", r["fundamental"]["freq"], "THD% =", r["THD_pct"], "(theory 1.0)")

        res = await client.call_tool("standard_value", {"values": ["15.9k", "4.32n"], "series": "E12"})
        print("E12:", [(x["requested"], x["nearest"]) for x in json.loads(res.content[0].text)])

        r, _ = await call(client, "simulate_circuit", {"netlist": "V1 a 0 1\n.control\nshell id\n.endc", "analysis": "op"})
        print("Security check (.control blocked):", r)


asyncio.run(main())
