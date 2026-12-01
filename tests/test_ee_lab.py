"""Every tool checked against textbook theory.  Run:  python -m pytest -q"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ee_lab.signal_analysis import analyze, parse_csv  # noqa: E402
from ee_lab.spice import SpiceError, ac_metrics, simulate, tran_metrics, set_component_value  # noqa: E402
from ee_lab.units import nearest_standard, parse_value  # noqa: E402
import server  # noqa: E402


def close(a, b, rel=0.01):
    return abs(a - b) <= rel * abs(b)


# ---------------- circuit simulation ----------------
def test_rc_lowpass_cutoff():
    r = simulate("V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 100n", "ac", ["out"], ac_start="10", ac_stop="1meg")
    m = ac_metrics(r.scale, r.vectors["out [dB]"], r.vectors["out [deg]"])
    assert m["response_shape"] == "low-pass"
    assert close(parse_value(m["f_3db_high"]), 1 / (2 * math.pi * 1e3 * 100e-9), 0.005)
    assert close(m["rolloff_db_per_decade_last_decade"], -20, 0.02)


def test_rc_highpass():
    r = simulate("V1 in 0 AC 1\nC1 in out 100n\nR1 out 0 1k", "ac", ["out"], ac_start="10", ac_stop="1meg")
    m = ac_metrics(r.scale, r.vectors["out [dB]"], r.vectors["out [deg]"])
    assert m["response_shape"] == "high-pass"
    assert close(parse_value(m["f_3db_low"]), 1591.5, 0.005)


def test_divider_operating_point_and_currents():
    r = simulate("V1 in 0 10\nR1 in out 1k\nR2 out 0 3k", "op", ["out", "i(R1)"])
    assert close(r.op_values["out"], 7.5, 1e-6)
    assert close(r.op_values["i(R1)"], 2.5e-3, 1e-6)


def test_rlc_step_overshoot_matches_theory():
    R, L, C = 10, 1e-3, 1e-6
    zeta = R / 2 * math.sqrt(C / L)
    expected = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2))
    nl = f"V1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in a {R}\nL1 a out {L}\nC1 out 0 {C}"
    r = simulate(nl, "tran", ["out"], tran_step="0.5u", tran_stop="10m")
    m = tran_metrics(r.scale, r.vectors["out"])
    assert abs(m["overshoot_pct"] - expected) < 1.0


def test_builtin_bjt_and_opamp_models():
    nl = "VCC vcc 0 12\nR1 vcc b 100k\nR2 b 0 22k\nRC vcc c 4.7k\nRE e 0 1k\nQ1 c b e 2N3904"
    r = simulate(nl, "op", ["c", "e"])
    assert 0.9 < r.op_values["e"] < 1.6          # ~ VB - 0.65 V
    assert 4 < r.op_values["c"] < 8               # biased in the active region
    amp = "V1 in 0 AC 1\nR1 in inv 1k\nR2 inv out 10k\nX1 0 inv out OPAMP"
    r = simulate(amp, "ac", ["out"], ac_start="10", ac_stop="10meg")
    m = ac_metrics(r.scale, r.vectors["out [dB]"], r.vectors["out [deg]"])
    assert close(m["gain_at_start_db"], 20.0, 0.01)                 # |gain| = 10
    assert close(parse_value(m["f_3db_high"]), 1e6 / 11, 0.05)      # GBW / noise gain


@pytest.mark.parametrize("bad", [
    "V1 a 0 1\n.control\nshell rm -rf /\n.endc",
    "V1 a 0 1\n.include /etc/passwd",
    "a1 %v([out]) src\n.model src filesource (file=\"/etc/passwd\")",
])
def test_unsafe_netlists_are_rejected(bad):
    with pytest.raises(SpiceError):
        simulate(bad, "op")


def test_bad_netlist_gives_readable_error():
    with pytest.raises(SpiceError, match="(?i)invalid|error|fail"):
        simulate("V1 a 0 1\nR1 a b", "op")


def test_set_component_value_and_param():
    nl = "V1 in 0 DC 5\nR1 in out 1k\nR2 out 0 {RL}\n.param RL=1k"
    assert "R1 in out 2k" in set_component_value(nl, "R1", "2k")
    assert ".param RL=4.7k" in set_component_value(nl, "RL", "4.7k")
    assert "V1 in 0 DC 9" in set_component_value(nl, "V1", "9")


# ---------------- signal analysis ----------------
def test_thd_snr_against_known_signal():
    fs, N = 100e3, 8192
    t = np.arange(N) / fs
    rng = np.random.default_rng(1)
    x = np.sin(2 * np.pi * 1000.3 * t) + 0.01 * np.sin(2 * np.pi * 2000.6 * t) + rng.normal(0, 1e-3, N)
    a = analyze(x, fs)
    assert close(a["THD_pct"], 1.0, 0.02)
    assert abs(a["SNR_dB"] - 10 * math.log10(0.5 / 1e-6)) < 0.5
    assert a["harmonics"][0]["order"] == 2


def test_ideal_adc_enob():
    fs, N = 1e6, 16384
    t = np.arange(N) / fs
    q = np.round(np.sin(2 * np.pi * 12345.67 * t) * 0.999 * 2047) / 2047   # 12-bit
    assert abs(analyze(q, fs)["ENOB_bits"] - 12) < 0.25


def test_clipping_warning_and_csv():
    csv = "Time,CH1\n" + "\n".join(f"{i / 1e4},{max(-1, min(1, 1.5 * math.sin(2 * math.pi * 100 * i / 1e4)))}"
                                   for i in range(2000))
    t, x = parse_csv(csv)
    a = analyze(x, 1e4)
    assert any("clipping" in w for w in a["warnings"])
    assert a["THD_pct"] > 5


# ---------------- helpers & tool layer ----------------
def test_e_series():
    assert nearest_standard(4.32e3, "E12")["nearest"] == "4.7k"
    assert nearest_standard(4.32e3, "E96")["nearest"] == "4.32k"
    assert nearest_standard(15.9e-9, "E24")["nearest"] == "16n"


def test_tools_return_text_and_images():
    res = server.simulate_circuit("V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 100n", "ac", ["out"])
    assert json.loads(res[0].text)["metrics"]["out"]["response_shape"] == "low-pass"
    assert res[1].data[:4] == b"\x89PNG"
    res = server.sweep_component("V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 100n", "R1", ["1k", "2k"], "ac", "out",
                                 "f_3db_high")
    rows = json.loads(res[0].text)["results"]
    assert close(parse_value(rows[0]["f_3db_high"]), 2 * parse_value(rows[1]["f_3db_high"]), 0.01)


def test_pasted_vendor_models_and_options_are_kept():
    """Regression: .ends and .options used to be dropped by a prefix match on .end / .op."""
    amp = ("V1 in 0 AC 1\nR1 in inv 1k\nR2 inv out 10k\nX1 0 inv out MYOP\n"
           ".subckt MYOP inp inn out\nE1 n1 0 inp inn 200k\nR1 n1 n2 1k\nC1 n2 0 159u\nE2 out 0 n2 0 1\n.ends MYOP\n"
           ".options reltol=1e-4")
    r = simulate(amp, "ac", ["out"], ac_start="10", ac_stop="10meg")
    m = ac_metrics(r.scale, r.vectors["out [dB]"], r.vectors["out [deg]"])
    assert close(m["gain_at_start_db"], 20.0, 0.01)
    assert not r.notes  # nothing was silently ignored
