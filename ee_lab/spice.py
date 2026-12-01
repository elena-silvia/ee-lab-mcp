"""Run ngspice safely and turn its raw output into numbers Claude can reason about.

Flow:  user netlist -> sanitize -> add built-in models -> add our own .control
block (analysis + wrdata) -> run `ngspice -b` in a temp dir with limits ->
parse the data file -> compute engineering metrics.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .units import format_value, parse_value

try:
    import resource  # Unix only
except ImportError:  # Windows
    resource = None

# On Windows the console build is `ngspice_con.exe`. Override with the NGSPICE_PATH env var.
NGSPICE = (os.environ.get("NGSPICE_PATH") or shutil.which("ngspice_con") or shutil.which("ngspice") or "ngspice")
TIMEOUT_S = 30
MAX_NETLIST_CHARS = 50_000

# ---------------------------------------------------------------------------
# Built-in device models, added automatically when the netlist uses them.
# ---------------------------------------------------------------------------
BUILTIN_MODELS: dict[str, tuple[str, str]] = {
    # name: (description, model text)
    "1N4148": ("Small-signal fast switching diode",
               ".model 1N4148 D(IS=2.52n RS=0.568 N=1.752 CJO=4p M=0.4 TT=20n BV=100 IBV=100u)"),
    "1N4007": ("1 A / 1000 V rectifier diode",
               ".model 1N4007 D(IS=7.02767n RS=0.0341512 N=1.80803 EG=1.05743 XTI=5 BV=1000 "
               "IBV=5e-08 CJO=1e-11 VJ=0.7 M=0.5 FC=0.5 TT=1e-07)"),
    "1N4733": ("5.1 V Zener diode",
               ".model 1N4733 D(IS=1.2e-11 RS=1.5 N=1.1 CJO=1.7e-10 BV=5.1 IBV=49m)"),
    "2N3904": ("General-purpose NPN BJT",
               ".model 2N3904 NPN(IS=6.734f XTI=3 EG=1.11 VAF=74.03 BF=416.4 NE=1.259 ISE=6.734f "
               "IKF=66.78m XTB=1.5 BR=.7371 NC=2 ISC=0 IKR=0 RC=1 CJC=3.638p MJC=.3085 VJC=.75 "
               "FC=.5 CJE=4.493p MJE=.2593 VJE=.75 TR=239.5n TF=301.2p ITF=.4 VTF=4 XTF=2 RB=10)"),
    "2N3906": ("General-purpose PNP BJT",
               ".model 2N3906 PNP(IS=1.41f XTI=3 EG=1.11 VAF=18.7 BF=180.7 NE=1.5 ISE=0 IKF=80m "
               "XTB=1.5 BR=4.977 NC=2 ISC=0 IKR=0 RC=2.5 CJC=9.728p MJC=.5776 VJC=.75 FC=.5 "
               "CJE=8.063p MJE=.3677 VJE=.75 TR=33.42n TF=179.3p ITF=.4 VTF=4 XTF=6 RB=10)"),
    "2N2222": ("Medium-power NPN BJT",
               ".model 2N2222 NPN(IS=14.34f XTI=3 EG=1.11 VAF=74.03 BF=255.9 NE=1.307 ISE=14.34f "
               "IKF=.2847 XTB=1.5 BR=6.092 NC=2 ISC=0 IKR=0 RC=1 CJC=7.306p MJC=.3416 VJC=.75 "
               "FC=.5 CJE=22.01p MJE=.377 VJE=.75 TR=46.91n TF=411.1p ITF=.6 VTF=1.7 XTF=3 RB=10)"),
    "BC547B": ("European small-signal NPN BJT",
               ".model BC547B NPN(IS=2.39E-14 NF=1.008 ISE=3.545E-15 NE=1.541 BF=294.3 IKF=0.1357 "
               "VAF=63.2 NR=1.004 ISC=6.272E-14 NC=1.243 BR=7.946 IKR=0.1144 VAR=25.9 RB=1 "
               "IRB=1.00E-06 RBM=1 RE=0.4683 RC=0.85 XTB=0 EG=1.11 XTI=3 CJE=1.358E-11 VJE=0.65 "
               "MJE=0.3279 TF=4.391E-10 XTF=120 VTF=2.643 ITF=0.7495 PTF=0 CJC=3.728E-12 "
               "VJC=0.3997 MJC=0.2955 XCJC=0.6193 TR=1.00E-32 CJS=0 VJS=0.75 MJS=0.333 FC=0.9579)"),
    "NMOS_SIMPLE": ("Generic level-1 N-channel MOSFET (Vth=1 V)",
                    ".model NMOS_SIMPLE NMOS(LEVEL=1 VTO=1 KP=50u LAMBDA=0.02)"),
    "PMOS_SIMPLE": ("Generic level-1 P-channel MOSFET (Vth=-1 V)",
                    ".model PMOS_SIMPLE PMOS(LEVEL=1 VTO=-1 KP=25u LAMBDA=0.02)"),
    "OPAMP": ("Op-amp macro: pins (in+ in- out), gain 100 dB, GBW 1 MHz, Rin 10 MEG, Rout 75 ohm, "
              "no supply rails. Use as: X1 inp inn out OPAMP",
              ".subckt OPAMP inp inn out\n"
              "Rin inp inn 10meg\n"
              "E1 n1 0 inp inn 100k\n"
              "R1 n1 n2 1k\n"
              "C1 n2 0 15.915u\n"
              "E2 n3 0 n2 0 1\n"
              "Rout n3 out 75\n"
              ".ends OPAMP"),
    "OPAMP_RAIL": ("Op-amp macro with output clipping: pins (in+ in- out vcc vee), gain 100 dB, "
                   "GBW 1 MHz, output swings to within 1.5 V of the rails. "
                   "Use as: X1 inp inn out vcc vee OPAMP_RAIL",
                   ".subckt OPAMP_RAIL inp inn out vcc vee\n"
                   "Rin inp inn 10meg\n"
                   "E1 n1 0 inp inn 100k\n"
                   "R1 n1 n2 1k\n"
                   "C1 n2 0 15.915u\n"
                   "B1 n3 0 V = min(max(v(n2), v(vee)+1.5), v(vcc)-1.5)\n"
                   "Rout n3 out 75\n"
                   ".ends OPAMP_RAIL"),
}

# Dot-commands we drop (we write the analysis ourselves) vs. ones we refuse.
_STRIPPED_DOTS = (".op", ".ac", ".tran", ".dc", ".noise", ".tf", ".print", ".plot",
                  ".probe", ".save", ".meas", ".measure", ".four", ".end", ".backanno")
_FORBIDDEN_DOTS = (".control", ".endc", ".include", ".inc", ".lib", ".endl", ".exec", ".options filetype")
# Anything that could read/write files or run commands on the server.
# (Control commands are only dangerous inside .control, which is blocked above; these catch
# XSPICE models that read files, e.g. `filesource`, and anything shell-like.)
_FORBIDDEN_WORDS = re.compile(r"(shell|file|wrdata|exec|codemodel)", re.I)
_PROBE_RE = re.compile(r"^[A-Za-z0-9_()#.,+\-*/ :\[\]@]+$")


class SpiceError(ValueError):
    """Raised for bad netlists or failed simulations. The message goes straight to Claude."""


@dataclass
class SimResult:
    analysis: str
    scale_name: str = ""
    scale: np.ndarray | None = None
    vectors: dict[str, np.ndarray] = field(default_factory=dict)  # real-valued
    op_values: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Netlist handling
# ---------------------------------------------------------------------------
def sanitize_netlist(netlist: str) -> tuple[list[str], list[str]]:
    """Return (clean lines, notes). Raises SpiceError on anything unsafe."""
    if len(netlist) > MAX_NETLIST_CHARS:
        raise SpiceError(f"Netlist too long ({len(netlist)} chars, max {MAX_NETLIST_CHARS}).")
    lines, notes = [], []
    for raw in netlist.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        code = line.split(";", 1)[0].strip()  # drop inline comments
        if not code:
            continue
        low = code.lower()
        if low.startswith(_FORBIDDEN_DOTS):
            raise SpiceError(f"'{code.split()[0]}' is not allowed (control blocks and file includes "
                             "are disabled for security). Paste model text directly or use a built-in model.")
        if _FORBIDDEN_WORDS.search(code):
            raise SpiceError(f"Line not allowed for security reasons: {code!r}")
        # Compare the whole first word: a prefix test would also drop .ends (closes a .subckt)
        # and .options (matches .op).
        if low.split()[0] in _STRIPPED_DOTS:
            if low.split()[0] != ".end":
                notes.append(f"Ignored '{code}': choose the analysis with the tool's parameters instead.")
            continue
        lines.append(code)
    if not lines:
        raise SpiceError("Netlist is empty.")
    return lines, notes


def _add_builtin_models(lines: list[str]) -> tuple[list[str], list[str]]:
    text = "\n".join(lines).upper()
    defined = {m.group(1).upper() for m in re.finditer(r"^\.(?:model|subckt)\s+(\S+)", text, re.M)}
    added = []
    for name, (_desc, model) in BUILTIN_MODELS.items():
        if name not in defined and re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", text):
            lines = lines + model.split("\n")
            added.append(name)
    return lines, added


def _normalize_probe(p: str) -> tuple[str, str | None]:
    """'out' -> 'v(out)'.  i(R1) -> '@r1[i]' (needs a save).  Returns (expr, save_or_None)."""
    p = p.strip()
    if not p or not _PROBE_RE.match(p) or _FORBIDDEN_WORDS.search(p):
        raise SpiceError(f"Invalid probe {p!r}. Use node names like 'out', or v(out), v(a,b), i(V1), i(R1).")
    m = re.fullmatch(r"[iI]\(\s*([A-Za-z]\w*)\s*\)", p)
    if m and m.group(1)[0].lower() not in "vehfb":  # sources have branch currents; others need @dev[i]
        dev = m.group(1).lower()
        return f"@{dev}[i]", f"@{dev}[i]"
    if "(" not in p:
        return f"v({p})", None
    return p, None


def _run(deck: str, out_files: list[str]) -> tuple[dict[str, str], str]:
    def limits():  # cap CPU time, memory and output size of the simulator process
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (200 << 20, 200 << 20))

    with tempfile.TemporaryDirectory(prefix="eelab_") as tmp:
        deck_path = Path(tmp) / "deck.cir"
        deck_path.write_text(deck)
        try:
            proc = subprocess.run([NGSPICE, "-b", "-n", str(deck_path)], cwd=tmp, capture_output=True,
                                  text=True, timeout=TIMEOUT_S + 5,
                                  preexec_fn=limits if resource else None)
        except FileNotFoundError as e:
            raise SpiceError("ngspice is not installed or not on PATH (set NGSPICE_PATH).") from e
        except subprocess.TimeoutExpired as e:
            raise SpiceError(f"Simulation took longer than {TIMEOUT_S}s. Use fewer points or a shorter time.") from e
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        outputs = {}
        for name in out_files:
            f = Path(tmp) / name
            if f.exists():
                outputs[name] = f.read_text()
        return outputs, log


def _log_messages(log: str) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    for line in log.splitlines():
        s = line.strip()
        low = s.lower()
        if not s or "note:" in low or "no compatibility mode" in low:
            continue
        if "error" in low or "fatal" in low or "singular matrix" in low or "timestep too small" in low:
            errors.append(s)
        elif "warning" in low:
            warnings.append(s)
    return errors[:15], warnings[:10]


def _read_wrdata(text: str) -> tuple[list[str], np.ndarray]:
    rows = text.strip().splitlines()
    header = rows[0].split()
    data = np.array([[float(x) for x in r.split()] for r in rows[1:] if r.strip()], dtype=float)
    return header, data


def simulate(netlist: str, analysis: str, probes: list[str] | None = None, *,
             ac_start: str = "1", ac_stop: str = "10meg", ac_points_per_decade: int = 50,
             tran_step: str = "1u", tran_stop: str = "1m", tran_start: str = "0", tran_max_step: str | None = None,
             use_initial_conditions: bool = False,
             dc_source: str = "", dc_start: str = "0", dc_stop: str = "5", dc_step: str = "0.1") -> SimResult:
    analysis = analysis.lower().strip()
    if analysis not in ("op", "ac", "tran", "dc"):
        raise SpiceError("analysis must be one of: op, ac, tran, dc.")
    lines, notes = sanitize_netlist(netlist)
    lines, added = _add_builtin_models(lines)
    if added:
        notes.append(f"Added built-in models: {', '.join(added)}.")

    probes = probes or []
    exprs, saves = [], []
    for p in probes:
        e, s = _normalize_probe(p)
        exprs.append(e)
        if s:
            saves.append(s)
    if analysis != "op" and not exprs:
        raise SpiceError("Give at least one probe, e.g. ['out'] or ['v(out)', 'i(V1)'].")

    ctl = ["set noaskquit", "set wr_singlescale", "set wr_vecnames", "option numdgt=8"]
    if saves:
        ctl.append("save all " + " ".join(saves))

    if analysis == "op":
        ctl += ["op", "print all > op.txt"]
        if exprs:
            ctl += [f"let p{i} = {e}" for i, e in enumerate(exprs)]
            ctl.append("print " + " ".join(f"p{i}" for i in range(len(exprs))) + " > probes.txt")
    elif analysis == "ac":
        f1, f2 = parse_value(ac_start), parse_value(ac_stop)
        n = int(ac_points_per_decade)
        if not (0 < f1 < f2) or not (1 <= n <= 1000):
            raise SpiceError("Need 0 < ac_start < ac_stop and 1..1000 points per decade.")
        if n * math.log10(f2 / f1) > 50_000:
            raise SpiceError("Too many AC points; reduce points per decade or the frequency range.")
        ctl.append(f"ac dec {n} {f1:g} {f2:g}")
        names = []
        for i, e in enumerate(exprs):
            ctl += [f"let p{i}_db = db({e})",
                    f"let p{i}_ph = 180/pi*cph({e})"]
            names += [f"p{i}_db", f"p{i}_ph"]
        ctl.append("wrdata data.txt " + " ".join(names))
    elif analysis == "tran":
        st, sp, t0 = parse_value(tran_step), parse_value(tran_stop), parse_value(tran_start)
        if not (0 < st < sp) or t0 < 0 or t0 >= sp:
            raise SpiceError("Need 0 < tran_step < tran_stop and 0 <= tran_start < tran_stop.")
        if (sp - t0) / st > 1_000_000:
            raise SpiceError("Too many time points (stop/step > 1e6). Increase tran_step.")
        tmax = parse_value(tran_max_step) if tran_max_step else st
        ctl.append(f"tran {st:g} {sp:g} {t0:g} {tmax:g}" + (" uic" if use_initial_conditions else ""))
        ctl += [f"let p{i} = {e}" for i, e in enumerate(exprs)]
        ctl.append("wrdata data.txt " + " ".join(f"p{i}" for i in range(len(exprs))))
    else:  # dc sweep
        if not re.fullmatch(r"[A-Za-z]\w*", dc_source or ""):
            raise SpiceError("For a DC sweep give dc_source, the name of a V or I source, e.g. 'V1'.")
        a, b, s = parse_value(dc_start), parse_value(dc_stop), parse_value(dc_step)
        if s == 0 or abs((b - a) / s) > 100_000:
            raise SpiceError("Bad DC sweep step.")
        ctl.append(f"dc {dc_source} {a:g} {b:g} {s:g}")
        ctl += [f"let p{i} = {e}" for i, e in enumerate(exprs)]
        ctl.append("wrdata data.txt " + " ".join(f"p{i}" for i in range(len(exprs))))
    ctl.append("quit")

    deck = "* ee-lab simulation\n" + "\n".join(lines) + "\n.control\n" + "\n".join(ctl) + "\n.endc\n.end\n"
    outputs, log = _run(deck, ["data.txt", "op.txt", "probes.txt"])
    errors, warnings = _log_messages(log)
    # ngspice skips malformed lines with only a warning and simulates the rest, which would
    # silently give results for a different circuit. Treat that as a hard error.
    dropped = [w for w in warnings if "ignored" in w.lower() or "not a valid" in w.lower()]
    if dropped:
        raise SpiceError("Netlist has invalid lines (ngspice would ignore them):\n" + "\n".join(dropped))

    res = SimResult(analysis=analysis, notes=notes, warnings=warnings)
    if analysis == "op":
        if "op.txt" not in outputs:
            raise SpiceError("Simulation failed.\n" + "\n".join(errors or log.strip().splitlines()[-15:]))
        for text in (outputs.get("op.txt", ""), outputs.get("probes.txt", "")):
            for line in text.splitlines():
                m = re.match(r"\s*(\S+)\s*=\s*([-+0-9.eE]+)", line)
                if m:
                    res.op_values[m.group(1)] = float(m.group(2))
        for i, p in enumerate(probes):
            if f"p{i}" in res.op_values:
                res.op_values[p] = res.op_values.pop(f"p{i}")
        return res

    if "data.txt" not in outputs:
        raise SpiceError("Simulation failed.\n" + "\n".join(errors or log.strip().splitlines()[-15:]))
    header, data = _read_wrdata(outputs["data.txt"])
    if data.size == 0:
        raise SpiceError("Simulation produced no data.\n" + "\n".join(errors))
    data = np.atleast_2d(data)
    col = {name: data[:, j] for j, name in enumerate(header)}
    res.scale_name = header[0]
    res.scale = data[:, 0]
    for i, p in enumerate(probes):
        if analysis == "ac":
            res.vectors[f"{p} [dB]"] = col[f"p{i}_db"]
            res.vectors[f"{p} [deg]"] = col[f"p{i}_ph"]
        else:
            res.vectors[p] = col[f"p{i}"]
    return res


# ---------------------------------------------------------------------------
# Metrics: the numbers an engineer reads off a plot
# ---------------------------------------------------------------------------
def _log_interp_cross(f: np.ndarray, y: np.ndarray, level: float, i: int) -> float:
    """Frequency where y crosses `level` between samples i and i+1 (log-f interpolation)."""
    y0, y1 = y[i], y[i + 1]
    t = 0.0 if y1 == y0 else (level - y0) / (y1 - y0)
    return float(10 ** (math.log10(f[i]) + t * (math.log10(f[i + 1]) - math.log10(f[i]))))


def ac_metrics(f: np.ndarray, db: np.ndarray, ph: np.ndarray) -> dict:
    k = int(np.argmax(db))
    peak = float(db[k])
    lvl = peak - 10 * math.log10(2)  # the "-3 dB" point is really -3.0103 dB (half power)
    f_low = f_high = None
    for i in range(k - 1, -1, -1):
        if db[i] <= lvl < db[i + 1] or db[i] < lvl <= db[i + 1]:
            f_low = _log_interp_cross(f, db, lvl, i)
            break
    for i in range(k, len(f) - 1):
        if db[i] >= lvl > db[i + 1]:
            f_high = _log_interp_cross(f, db, lvl, i)
            break
    f_unity = ph_unity = None
    for i in range(len(f) - 1):
        if db[i] >= 0 > db[i + 1]:
            f_unity = _log_interp_cross(f, db, 0.0, i)
            ph_unity = float(np.interp(math.log10(f_unity), np.log10(f[i:i + 2]), ph[i:i + 2]))
    # roll-off over the last decade of the sweep
    mask = f >= f[-1] / 10
    rolloff = None
    if mask.sum() > 2 and f[-1] / f[0] >= 10:
        rolloff = float(np.polyfit(np.log10(f[mask]), db[mask], 1)[0])
    shape = "flat"
    if f_low and f_high:
        shape = "band-pass"
    elif f_high:
        shape = "low-pass"
    elif f_low:
        shape = "high-pass"
    elif db.min() < peak - 3 and k not in (0, len(db) - 1):
        shape = "peaked"
    elif db.min() < peak - 3:
        notch = int(np.argmin(db))
        if 0 < notch < len(db) - 1:
            shape = "band-stop (notch)"
    out = {
        "response_shape": shape,
        "gain_at_start_db": round(float(db[0]), 3),
        "gain_at_stop_db": round(float(db[-1]), 3),
        "max_gain_db": round(peak, 3),
        "freq_at_max_gain": format_value(float(f[k])),
        "f_3db_low": format_value(f_low) if f_low else None,
        "f_3db_high": format_value(f_high) if f_high else None,
        "bandwidth_3db": format_value((f_high or f[-1]) - (f_low or 0)) if (f_low or f_high) else None,
        "unity_gain_freq": format_value(f_unity) if f_unity else None,
        "phase_at_unity_gain_deg": round(ph_unity, 2) if ph_unity is not None else None,
        "phase_margin_deg_if_loop_gain": round(180 + ph_unity, 2) if ph_unity is not None else None,
        "rolloff_db_per_decade_last_decade": round(rolloff, 2) if rolloff is not None else None,
        "min_gain_db": round(float(db.min()), 3),
        "freq_at_min_gain": format_value(float(f[int(np.argmin(db))])),
    }
    return {k2: v for k2, v in out.items() if v is not None}


def tran_metrics(t: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    tail = y[int(n * 0.95):] if n > 20 else y
    y0, yf = float(y[0]), float(np.mean(tail))
    out = {
        "min": float(y.min()), "max": float(y.max()), "peak_to_peak": float(y.max() - y.min()),
        "mean": float(np.trapezoid(y, t) / (t[-1] - t[0])) if t[-1] > t[0] else float(y.mean()),
        "rms": float(math.sqrt(np.trapezoid(y * y, t) / (t[-1] - t[0]))) if t[-1] > t[0] else float(np.sqrt((y * y).mean())),
        "initial": y0, "final_avg_last_5pct": yf,
    }
    step = yf - y0
    tail_ripple = float(tail.max() - tail.min())
    # Step-response metrics only make sense if the signal settles to a new level.
    if abs(step) > 1e-12 and tail_ripple < 0.1 * abs(step):
        s = (y - y0) / step
        def first_cross(level):
            idx = np.nonzero(s >= level)[0]
            if not len(idx):
                return None
            i = idx[0]
            if i == 0:
                return float(t[0])
            return float(np.interp(level, [s[i - 1], s[i]], [t[i - 1], t[i]]))
        t10, t90 = first_cross(0.1), first_cross(0.9)
        if t10 is not None and t90 is not None:
            out["rise_time_10_90"] = t90 - t10
        out["overshoot_pct"] = max(0.0, float((s.max() - 1) * 100))
        outside = np.nonzero(np.abs(s - 1) > 0.02)[0]
        if len(outside) and outside[-1] < n - 1:
            out["settling_time_2pct"] = float(t[outside[-1] + 1] - t[0])
    else:
        # Periodic? estimate frequency from mean crossings.
        z = y - out["mean"]
        rising = np.nonzero((z[:-1] < 0) & (z[1:] >= 0))[0]
        if len(rising) >= 3:
            tc = [t[i] - z[i] * (t[i + 1] - t[i]) / (z[i + 1] - z[i]) for i in rising]
            out["frequency_estimate"] = float(1 / np.mean(np.diff(tc)))
    return {k: (format_value(v, 5) if isinstance(v, float) and k.startswith(("rise", "settling", "frequency"))
                else (round(v, 4) if k == "overshoot_pct" else float(f"{v:.6g}")))
            for k, v in out.items()}


def downsample_table(scale: np.ndarray, vectors: dict[str, np.ndarray], max_rows: int = 40,
                     log_scale: bool = False) -> list[dict]:
    n = len(scale)
    if n <= max_rows:
        idx = np.arange(n)
    elif log_scale:
        idx = np.unique(np.round(np.geomspace(1, n, max_rows) - 1).astype(int))
    else:
        idx = np.unique(np.linspace(0, n - 1, max_rows).round().astype(int))
    return [{"x": float(f"{scale[i]:.6g}"), **{k: float(f"{v[i]:.6g}") for k, v in vectors.items()}} for i in idx]


def set_component_value(netlist: str, name: str, value: str) -> str:
    """Change a component (R2, C1, L3, V1 DC value) or a .param in the netlist text."""
    if not re.fullmatch(r"[A-Za-z]\w*", name):
        raise SpiceError(f"Bad component name {name!r}.")
    if not re.fullmatch(r"[0-9.eE+\-]+(meg|[tgkmunpf])?", str(value), re.I):
        raise SpiceError(f"Bad value {value!r}.")
    lines = netlist.replace("\r", "").split("\n")
    # .param NAME=...
    pat = re.compile(rf"^(\s*\.param\b.*?\b{re.escape(name)}\s*=\s*)([^\s,]+)", re.I)
    for i, line in enumerate(lines):
        if pat.match(line):
            lines[i] = pat.sub(lambda m: m.group(1) + str(value), line, count=1)
            return "\n".join(lines)
    for i, line in enumerate(lines):
        tok = line.split()
        if tok and tok[0].lower() == name.lower():
            kind = name[0].lower()
            if kind in "rcl" and len(tok) >= 4:
                tok[3] = str(value)
            elif kind in "vi" and len(tok) >= 4:
                # V1 n+ n- [DC] value ...
                j = 4 if tok[3].lower() == "dc" else 3
                if j < len(tok) and re.fullmatch(r"[0-9.eE+\-]+\w*", tok[j]):
                    tok[j] = str(value)
                else:
                    raise SpiceError(f"Can't find a DC value on {name}; use a .param instead.")
            else:
                raise SpiceError(f"Sweeping {name} isn't supported directly; write its value as "
                                 f"{{X}} and add '.param X=...', then sweep X.")
            lines[i] = " ".join(tok)
            return "\n".join(lines)
    raise SpiceError(f"Component or .param {name!r} not found in the netlist.")
