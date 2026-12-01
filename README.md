# EE Lab MCP server

Gives Claude a real circuit simulator (ngspice) and a signal analyzer, so it can **simulate your
circuits, analyze measured signals, and improve designs with verified numbers** instead of
guessing at the math.

| Tool | What it does |
|---|---|
| `simulate_circuit` | Runs a SPICE netlist: `op` (bias point), `ac` (Bode plot), `tran` (waveforms), `dc` (sweep). Returns metrics (f₃dB, gain, bandwidth, phase margin, rise time, overshoot, settling, RMS…) plus a plot. With `analyze_spectrum` it also gives the THD/SNR of the output. |
| `sweep_component` | Re-simulates with several values of one part (R2 = 1k, 2.2k, 4.7k…) and tracks a metric. This is how Claude *verifies* an improvement. |
| `analyze_signal` | FFT of samples or a pasted oscilloscope CSV: fundamental, harmonics, THD, SNR, SINAD, ENOB, SFDR, spurs (hum, switching noise), clipping detection. |
| `standard_value` | Snaps calculated values to E6…E96 parts you can buy. |
| `list_models` | Built-in models: 1N4148, 1N4007, 1N4733 zener, 2N3904/3906, 2N2222, BC547B, simple MOSFETs, op-amp macros (`OPAMP`, `OPAMP_RAIL`). |

It also has an `improve_circuit` prompt, plus server instructions that tell Claude the workflow:
measure → explain → propose → verify by simulation → snap to standard values.

## 1. Run it locally

```bash
# ngspice:  Ubuntu: sudo apt install ngspice   macOS: brew install ngspice
#           Windows: download from ngspice.sourceforge.io, add its bin folder to PATH
#                    (the server uses ngspice_con.exe; or set NGSPICE_PATH)
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                     # 15 tests, all checked against theory
python server.py                                        # http://127.0.0.1:8000/mcp
python tests/client_demo.py http://127.0.0.1:8000/mcp   # calls every tool like Claude would
```

## 2. Connect it to Claude

**Claude Code** (runs on your machine, simplest):
```bash
claude mcp add ee-lab -- python /full/path/to/server.py --transport stdio
```

**Claude Desktop** (local): add this to `claude_desktop_config.json`:
```json
{ "mcpServers": { "ee-lab": { "command": "python",
    "args": ["C:\\path\\to\\ee-lab-mcp\\server.py", "--transport", "stdio"] } } }
```

**claude.ai / mobile / Cowork (custom connector):** Claude connects from Anthropic's cloud, so the
server needs a **public HTTPS URL on the standard port 443**.

1. Pick a secret: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Deploy one of these ways:
   - **Quick test:** `EE_LAB_API_KEY=<secret> python server.py`, then
     `cloudflared tunnel --url http://localhost:8000` (or `ngrok http 8000`). You get an https URL.
   - **Permanent:** deploy the `Dockerfile` to Render, Railway, Fly.io or a VPS, with the env var
     `EE_LAB_API_KEY=<secret>`. Free tiers that sleep make the first call slow.
3. In Claude: **Customize → Connectors → Add custom connector**, URL `https://<your-host>/mcp`.
   Under request headers add `Authorization: Bearer <secret>`.

## 3. Try it

- *"Simulate a 2nd-order Sallen-Key low-pass at 1 kHz with the OPAMP model and show me the Bode plot."*
- *"Here's my common-emitter amplifier [netlist]. Why is the gain lower than I calculated? Improve it to get 20 dB gain with a 20 kHz bandwidth."*
- *"Here's the CSV from my scope [paste]. What's the THD, and is there 50 Hz hum?"*
- *"Sweep R2 from 1k to 100k and find where the output starts clipping."*

Netlist cheat-sheet: node `0` is ground · `R1 a b 1k` · `C1 a b 100n` · `L1 a b 10u` ·
`V1 in 0 DC 0 AC 1` (needed for AC analysis) · `SIN(0 1 1k)` · `PULSE(0 5 0 1n 1n 0.5m 1m)` ·
`Q1 c b e 2N3904` · `X1 in+ in- out OPAMP` · `X1 in+ in- out vcc vee OPAMP_RAIL`.

## 4. How it works (the AI-engineering part)

```
Claude ──(MCP: JSON-RPC over HTTP or stdio)──> server.py ──> ee_lab/spice.py ──> ngspice
                                                         └─> ee_lab/signal_analysis.py (numpy FFT)
        <── JSON metrics + PNG plot ───────────────────────┘
```

- **Tool design matters more than code.** Claude only sees each tool's name, docstring and
  parameter descriptions (`Field(description=...)`). Those *are* the prompt, so tune them when Claude
  misuses a tool. The server `INSTRUCTIONS` teach the workflow.
- **Return what a model can use.** Raw ngspice output is thousands of rows. The tools return a
  handful of engineering metrics, a 30–40 row table, and a plot image.
- **Errors are for the model.** Messages say what to fix (*"AC analysis needs an AC source"*), so
  Claude can correct itself and retry. ngspice silently *ignores* malformed lines; the server turns
  that into an error so Claude never analyzes a different circuit than yours.
- **Tools are an attack surface.** SPICE `.control` blocks can run shell commands and XSPICE models
  can read files. The server blocks those, runs ngspice in a temp dir with CPU/memory/time limits,
  requires an API key on the public endpoint, and the Docker image runs as a non-root user.
- **Verify against theory.** `tests/test_ee_lab.py` checks the RC cutoff (1/2πRC), RLC overshoot
  (e^(−πζ/√(1−ζ²))), op-amp GBW, BJT bias, THD/SNR of known signals, and ideal 12-bit ADC ENOB ≈ 12.

## Ideas to extend it (good next projects)

- `noise` analysis (input-referred noise of an amplifier), `.tf` small-signal gain/impedances
- Monte-Carlo tolerance analysis (run 100× with ±5% parts and report the spread)
- Telecom tools: link budget, BER vs Eb/N0 for BPSK/QPSK/QAM, eye diagrams
- A local version that reads a real scope/ESP32 ADC over USB (stdio transport, runs on your PC)

Built on the MCP Python SDK v2 (`MCPServer`). Older tutorials use `FastMCP` from SDK v1.
