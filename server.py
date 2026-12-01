"""EE Lab MCP server: circuit simulation (ngspice), signal analysis and design helpers for Claude.

Run locally (for Claude Code / Claude Desktop):   python server.py --transport stdio
Run as a web server (for claude.ai connectors):  python server.py --transport http --port 8000
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
from typing import Annotated, Literal

import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.types import TextContent, ToolAnnotations
from pydantic import Field

from ee_lab import plots
from ee_lab.signal_analysis import analyze, parse_csv
from ee_lab.spice import (BUILTIN_MODELS, SpiceError, ac_metrics, downsample_table, set_component_value,
                          simulate, tran_metrics)
from ee_lab.units import nearest_standard, parse_value

INSTRUCTIONS = """\
EE Lab: tools for electronics & telecom work. Use them instead of doing circuit math in your head.

Netlists are standard SPICE (ngspice). Rules:
- Node 0 is ground. One element per line: R1 in out 1k / C1 out 0 100n / L1 a b 10u
- AC analysis needs an AC source: V1 in 0 DC 0 AC 1   (then gain in dB = 20log|Vout/Vin|)
- Transient sources: SIN(offset ampl freq), PULSE(v1 v2 delay rise fall width period)
- Built-in models (just use the name): see list_models. Op-amp: X1 in+ in- out OPAMP
- Other parts: paste the vendor's .model/.subckt text into the netlist (no .lib/.include).
- Don't write .tran/.ac/.op/.control lines; choose the analysis with the tool parameters.
- Currents: i(V1) for sources, i(R1) etc. for other two-terminal parts.

When asked to IMPROVE a circuit:
1. Simulate it as-is and state the measured problem with numbers (gain, f_3dB, overshoot, THD...).
2. Explain the cause with the governing equation.
3. Propose a change, then verify it with simulate_circuit or sweep_component; don't just assert it.
4. Snap final values to purchasable parts with standard_value and re-simulate with those.
5. Mention practical limits the ideal model ignores (tolerances, op-amp rails/slew, parasitics, power).
"""

mcp = MCPServer("ee-lab", instructions=INSTRUCTIONS, version="1.0.0")
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _text(obj) -> TextContent:
    return TextContent(type="text", text=json.dumps(obj, indent=1, default=str))


def _err(e: Exception) -> list[TextContent]:
    return [_text({"error": str(e)})]


# ---------------------------------------------------------------------------
# Tool 1: simulate a circuit
# ---------------------------------------------------------------------------
@mcp.tool(annotations=READ_ONLY)
def simulate_circuit(
    netlist: Annotated[str, Field(description="SPICE netlist (components and sources, one per line). No .control/.include.")],
    analysis: Annotated[Literal["op", "ac", "tran", "dc"], Field(
        description="op = DC operating point (bias), ac = frequency response, tran = time domain, dc = sweep a source")],
    probes: Annotated[list[str], Field(description="What to measure: node names ('out'), v(out), v(a,b), i(V1), i(R1). "
                                                   "For op, empty = report every node.")] = [],
    ac_start: Annotated[str, Field(description="AC start frequency, e.g. '10'")] = "1",
    ac_stop: Annotated[str, Field(description="AC stop frequency, e.g. '10meg'")] = "10meg",
    ac_points_per_decade: int = 50,
    tran_step: Annotated[str, Field(description="Transient output step, e.g. '1u'. ~1/50 of the fastest period.")] = "1u",
    tran_stop: Annotated[str, Field(description="Transient stop time, e.g. '5m'")] = "1m",
    tran_start: Annotated[str, Field(description="Discard data before this time (skip start-up transients)")] = "0",
    use_initial_conditions: Annotated[bool, Field(description="Start tran from IC= values instead of the DC solution")] = False,
    dc_source: Annotated[str, Field(description="For analysis='dc': name of the source to sweep, e.g. 'V1'")] = "",
    dc_start: str = "0",
    dc_stop: str = "5",
    dc_step: str = "0.1",
    analyze_spectrum: Annotated[bool, Field(
        description="tran only: run FFT/THD/SNR analysis on the first probe. Set tran_start after start-up and "
                    "capture an integer number of periods (10+ periods) for best accuracy.")] = False,
    include_plot: bool = True,
) -> list[TextContent | Image]:
    """Simulate an analog circuit with ngspice and return key measurements plus a plot.

    Returns engineering metrics (f_3dB, gain, bandwidth, phase margin, rise time, overshoot,
    settling, RMS...) and a downsampled data table, so you can reason about the circuit with
    real numbers instead of estimates."""
    try:
        r = simulate(netlist, analysis, probes, ac_start=ac_start, ac_stop=ac_stop,
                     ac_points_per_decade=ac_points_per_decade, tran_step=tran_step, tran_stop=tran_stop,
                     tran_start=tran_start, use_initial_conditions=use_initial_conditions,
                     dc_source=dc_source, dc_start=dc_start, dc_stop=dc_stop, dc_step=dc_step)
    except (SpiceError, ValueError) as e:
        return _err(e)

    out: dict = {"analysis": analysis}
    content: list[TextContent | Image] = []
    if analysis == "op":
        vals = {k: v for k, v in r.op_values.items() if not k.startswith("@")}
        out["node_voltages_V"] = {k: float(f"{v:.6g}") for k, v in vals.items() if "#branch" not in k and k not in probes}
        out["source_currents_A"] = {k.replace("#branch", ""): float(f"{v:.6g}") for k, v in vals.items() if "#branch" in k}
        if probes:
            out["probes"] = {p: float(f"{r.op_values[p]:.6g}") for p in probes if p in r.op_values}
        out["note"] = "Source current sign: positive = current flowing INTO the + terminal (i.e. the source is absorbing power)."
    elif analysis == "ac":
        out["metrics"] = {}
        mags, phs, f3 = {}, {}, []
        for p in probes:
            db, ph = r.vectors[f"{p} [dB]"], r.vectors[f"{p} [deg]"]
            m = ac_metrics(r.scale, db, ph)
            out["metrics"][p] = m
            mags[p], phs[p] = db, ph
            f3 += [parse_value(m[k]) for k in ("f_3db_low", "f_3db_high") if k in m]
        out["data_table (x = Hz)"] = downsample_table(r.scale, r.vectors, 30, log_scale=True)
        if include_plot:
            content.append(Image(data=plots.bode(r.scale, mags, phs, f3), format="png"))
    else:
        out["metrics"] = {p: tran_metrics(r.scale, r.vectors[p]) for p in probes} if analysis == "tran" else {
            p: {"min": float(f"{r.vectors[p].min():.6g}"), "max": float(f"{r.vectors[p].max():.6g}")} for p in probes}
        out[f"data_table (x = {'s' if analysis == 'tran' else dc_source + ' value'})"] = downsample_table(r.scale, r.vectors, 40)
        if include_plot:
            content.append(Image(data=plots.waveforms(
                r.scale, r.vectors, "Time [s]" if analysis == "tran" else f"{dc_source} [V or A]",
                "Transient analysis" if analysis == "tran" else f"DC sweep of {dc_source}"), format="png"))
        if analysis == "tran" and analyze_spectrum:
            dt = parse_value(tran_step)
            t_uniform = np.arange(r.scale[0], r.scale[-1], dt)
            y = np.interp(t_uniform, r.scale, r.vectors[probes[0]])
            try:
                a = analyze(y, 1 / dt)
                plot_data = a.pop("_plot")
                out["spectrum_analysis_of_" + probes[0]] = a
                if include_plot:
                    content.append(Image(data=plots.spectrum(y, 1 / dt, plot_data), format="png"))
            except ValueError as e:
                out["spectrum_analysis_error"] = str(e)
    if r.notes:
        out["notes"] = r.notes
    if r.warnings:
        out["simulator_warnings"] = r.warnings
    return [_text(out), *content]


# ---------------------------------------------------------------------------
# Tool 2: sweep one component to find a better value
# ---------------------------------------------------------------------------
METRICS_HELP = ("AC: max_gain_db, gain_at_start_db, f_3db_low, f_3db_high, bandwidth_3db, unity_gain_freq, "
                "phase_margin_deg_if_loop_gain, freq_at_max_gain, min_gain_db.  "
                "TRAN: max, min, peak_to_peak, mean, rms, final_avg_last_5pct, rise_time_10_90, overshoot_pct, "
                "settling_time_2pct, frequency_estimate, THD_pct, SNR_dB, SINAD_dB.  "
                "OP: the probe's value.")


@mcp.tool(annotations=READ_ONLY)
def sweep_component(
    netlist: Annotated[str, Field(description="SPICE netlist, same rules as simulate_circuit")],
    component: Annotated[str, Field(description="Component to vary (R2, C1, L1, V1's DC value) or a .param name")],
    values: Annotated[list[str], Field(description="Values to try, e.g. ['1k','2.2k','4.7k','10k'] (max 25)")],
    analysis: Literal["op", "ac", "tran"],
    probe: Annotated[str, Field(description="The node/current to measure, e.g. 'out'")],
    metric: Annotated[str, Field(description="Which number to track. " + METRICS_HELP)],
    ac_start: str = "1", ac_stop: str = "10meg", ac_points_per_decade: int = 50,
    tran_step: str = "1u", tran_stop: str = "1m", tran_start: str = "0",
) -> list[TextContent | Image]:
    """Re-simulate the circuit for several values of one component and report how a metric changes.

    Use this to choose component values, check sensitivity/tolerance (e.g. +/-10%), or verify that a
    proposed improvement actually works."""
    if not 1 <= len(values) <= 25:
        return _err(ValueError("Give between 1 and 25 values."))
    rows, xs, ys = [], [], []
    for v in values:
        try:
            nl = set_component_value(netlist, component, v)
            r = simulate(nl, analysis, [probe], ac_start=ac_start, ac_stop=ac_stop,
                         ac_points_per_decade=ac_points_per_decade, tran_step=tran_step,
                         tran_stop=tran_stop, tran_start=tran_start)
            if analysis == "op":
                m = {"value": r.op_values.get(probe)}
                key = "value"
            elif analysis == "ac":
                m, key = ac_metrics(r.scale, r.vectors[f"{probe} [dB]"], r.vectors[f"{probe} [deg]"]), metric
            else:
                m, key = tran_metrics(r.scale, r.vectors[probe]), metric
                if metric in ("THD_pct", "SNR_dB", "SINAD_dB"):
                    dt = parse_value(tran_step)
                    tu = np.arange(r.scale[0], r.scale[-1], dt)
                    m.update({k: a for k, a in analyze(np.interp(tu, r.scale, r.vectors[probe]), 1 / dt).items()
                              if k in ("THD_pct", "SNR_dB", "SINAD_dB")})
            val = m.get(key)
            num = parse_value(val) if isinstance(val, str) else val
            rows.append({component: v, metric: val})
            xs.append(parse_value(v))
            ys.append(num)
        except (SpiceError, ValueError) as e:
            rows.append({component: v, "error": str(e)[:300]})
    if all(y is None for y in ys) and ys:
        rows.append({"hint": f"Metric '{metric}' wasn't produced. Valid metrics: {METRICS_HELP}"})
    content: list[TextContent | Image] = [_text({"component": component, "metric": metric, "probe": probe,
                                                 "results": rows})]
    if any(y is not None for y in ys):
        content.append(Image(data=plots.sweep(xs, ys, component, metric), format="png"))
    return content


# ---------------------------------------------------------------------------
# Tool 3: analyze a measured or generated signal
# ---------------------------------------------------------------------------
@mcp.tool(annotations=READ_ONLY)
def analyze_signal(
    samples: Annotated[list[float] | None, Field(description="Signal samples (use with sample_rate)")] = None,
    sample_rate: Annotated[float | None, Field(description="Samples per second. Not needed if the CSV has a time column.")] = None,
    csv_text: Annotated[str | None, Field(description="Pasted CSV (e.g. oscilloscope export). Header lines are skipped. "
                                                       "Either one value column, or time + value columns.")] = None,
    value_column: Annotated[int, Field(description="CSV column holding the signal (0 = time). -1 = last column.")] = -1,
    fundamental_hz: Annotated[float | None, Field(description="Force the fundamental frequency (otherwise the strongest tone)")] = None,
    n_harmonics: Annotated[int, Field(description="How many harmonics to include in THD")] = 9,
    include_plot: bool = True,
) -> list[TextContent | Image]:
    """Analyze a sampled signal: DC/RMS/peak-to-peak, fundamental frequency and amplitude,
    harmonics, THD, SNR, SINAD, ENOB, SFDR, spurs (mains hum, switching noise) and clipping."""
    try:
        if csv_text:
            t, x = parse_csv(csv_text, value_column)
            if t is not None:
                dts = np.diff(t)
                fs = 1 / float(np.median(dts))
                if np.std(dts) > 1e-3 * np.mean(dts):  # non-uniform: resample
                    tu = np.arange(t[0], t[-1], 1 / fs)
                    x = np.interp(tu, t, x)
                if sample_rate:
                    fs = sample_rate
            elif sample_rate:
                fs = sample_rate
            else:
                raise ValueError("CSV has no time column: give sample_rate.")
        elif samples:
            if not sample_rate:
                raise ValueError("Give sample_rate with samples.")
            x, fs = np.asarray(samples, dtype=float), sample_rate
        else:
            raise ValueError("Give samples + sample_rate, or csv_text.")
        if len(x) > 2_000_000:
            raise ValueError("Too many samples (max 2,000,000).")
        a = analyze(x, fs, fundamental_hz, n_harmonics)
    except ValueError as e:
        return _err(e)
    plot_data = a.pop("_plot")
    content: list[TextContent | Image] = [_text(a)]
    if include_plot:
        content.append(Image(data=plots.spectrum(np.asarray(x), fs, plot_data), format="png"))
    return content


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
@mcp.tool(annotations=READ_ONLY)
def standard_value(
    values: Annotated[list[str], Field(description="Calculated values, e.g. ['4.32k', '15.9n']")],
    series: Annotated[Literal["E6", "E12", "E24", "E48", "E96"], Field(
        description="E12/E24 = common 5-10% parts, E96 = 1% resistors")] = "E24",
) -> str:
    """Snap calculated resistor/capacitor/inductor values to the nearest standard (purchasable) values."""
    try:
        return json.dumps([nearest_standard(parse_value(v), series) for v in values], indent=1)
    except ValueError as e:
        return json.dumps({"error": str(e)})


@mcp.tool(annotations=READ_ONLY)
def list_models() -> str:
    """List the device models built into the simulator (diodes, BJTs, MOSFETs, op-amps) and how to use them.

    Parts not in this list (e.g. LM358, TL072, BC337) can still be simulated: paste the vendor's
    SPICE model (.model line or .subckt ... .ends block) directly into the netlist."""
    return json.dumps({
        "built_in_models": {name: desc for name, (desc, _) in BUILTIN_MODELS.items()},
        "other_parts": "Not listed? Paste the vendor's SPICE model text (.model line or .subckt ... .ends block) "
                       "into the netlist and use it by name. .lib/.include files are blocked, but pasted text works. "
                       "Models written for PSpice may use syntax ngspice rejects; the error will name the line.",
    }, indent=1)


@mcp.prompt()
def improve_circuit(netlist: str, goal: str) -> str:
    """Review a circuit and improve it toward a goal, verifying every change by simulation."""
    return (f"Here is my circuit:\n```\n{netlist}\n```\nGoal: {goal}\n\n"
            "Simulate it first and tell me what it does now, with numbers. Then find what limits it, "
            "propose changes, verify them with simulations/sweeps, and give me final standard part values.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
class ApiKeyMiddleware:
    """Require `Authorization: Bearer <key>` or `X-API-Key: <key>` when EE_LAB_API_KEY is set."""

    def __init__(self, app, key: str):
        self.app, self.key = app, key.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path") != "/health":
            headers = dict(scope.get("headers") or [])
            auth = headers.get(b"authorization", b"")
            given = auth[7:] if auth.lower().startswith(b"bearer ") else headers.get(b"x-api-key", b"")
            if not hmac.compare_digest(given, self.key):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{"error":"unauthorized"}'})
                return
        await self.app(scope, receive, send)


@mcp.custom_route("/health", methods=["GET"])
async def health(_request):
    from starlette.responses import JSONResponse
    return JSONResponse({"status": "ok"})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transport", choices=["stdio", "http"], default="http")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = ap.parse_args()
    if args.transport == "stdio":
        mcp.run("stdio")
        return
    import uvicorn
    app = mcp.streamable_http_app(host=args.host, stateless_http=True, json_response=True)
    key = os.environ.get("EE_LAB_API_KEY")
    if key:
        app = ApiKeyMiddleware(app, key)
    elif args.host not in ("127.0.0.1", "localhost"):
        print("WARNING: no EE_LAB_API_KEY set; anyone who finds this URL can use your server.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
