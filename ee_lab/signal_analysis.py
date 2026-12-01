"""Spectral analysis of a sampled signal: the numbers you'd read off a spectrum analyzer.

Method (standard for ADC/amplifier testing, e.g. IEEE 1241):
  1. Window with a 4-term Blackman-Harris window (sidelobes < -92 dB) to stop leakage.
  2. One-sided power spectrum, scaled so summing a tone's main lobe gives its power (A^2/2).
  3. Fundamental = strongest tone; harmonics searched at h*f0 (folded if above Nyquist).
  4. Noise = everything that is not DC, fundamental or harmonics.
"""

from __future__ import annotations

import io
import math
import re

import numpy as np
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris

from .units import format_value

LOBE = 6  # half-width (bins) of a tone's main lobe for the Blackman-Harris window, with margin


def parse_csv(csv_text: str, value_column: int = -1) -> tuple[np.ndarray | None, np.ndarray]:
    """Parse oscilloscope/logger CSV. Returns (time or None, values). Skips header lines."""
    rows = []
    for line in io.StringIO(csv_text):
        parts = [p for p in re.split(r"[,;\t ]+", line.strip()) if p]
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue  # header / metadata line
    if not rows:
        raise ValueError("No numeric rows found in the CSV text.")
    width = min(len(r) for r in rows)
    data = np.array([r[:width] for r in rows])
    if width == 1:
        return None, data[:, 0]
    col = value_column if value_column != -1 else width - 1
    if col == 0 or col >= width:
        raise ValueError(f"value_column must be between 1 and {width - 1} (column 0 is time).")
    return data[:, 0], data[:, col]


def _lobe_power(P: np.ndarray, k: int) -> float:
    return float(P[max(k - LOBE, 0): k + LOBE + 1].sum())


def analyze(x: np.ndarray, fs: float, fundamental_hz: float | None = None, n_harmonics: int = 9) -> dict:
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 64:
        raise ValueError("Need at least 64 samples (ideally 1024+) for a meaningful spectrum.")
    if fs <= 0:
        raise ValueError("sample_rate must be positive.")
    warnings: list[str] = []

    # ---- time-domain stats
    mean = float(x.mean())
    rms = float(np.sqrt(np.mean(x ** 2)))
    ac_rms = float(np.sqrt(max(rms ** 2 - mean ** 2, 0)))
    vmax, vmin = float(x.max()), float(x.min())
    span = vmax - vmin
    if span > 0:
        near_top = np.mean(x >= vmax - 0.002 * span)
        near_bot = np.mean(x <= vmin + 0.002 * span)
        if near_top > 0.03 or near_bot > 0.03:
            warnings.append("Flat tops/bottoms detected: the signal may be clipping (check supply rails / ADC range).")

    # ---- spectrum
    w = blackmanharris(N)
    X = np.fft.rfft(x * w)
    P = (np.abs(X) ** 2) * 2 / (N * np.sum(w ** 2))
    P[0] /= 2
    if N % 2 == 0:
        P[-1] /= 2
    freqs = np.fft.rfftfreq(N, 1 / fs)
    df = fs / N

    used = np.zeros_like(P, dtype=bool)
    used[: LOBE + 1] = True  # DC

    if fundamental_hz:
        k0 = int(round(fundamental_hz / df))
        lo, hi = max(k0 - LOBE, LOBE + 1), min(k0 + LOBE + 1, len(P))
        k0 = lo + int(np.argmax(P[lo:hi]))
    else:
        search = P.copy()
        search[: LOBE + 1] = 0
        k0 = int(np.argmax(search))
    if k0 <= LOBE:
        raise ValueError("No AC component found (signal is DC only?).")
    sl = slice(max(k0 - LOBE, 0), k0 + LOBE + 1)
    p_fund = float(P[sl].sum())
    f0 = float(np.sum(freqs[sl] * P[sl]) / P[sl].sum())  # sub-bin frequency estimate
    used[sl] = True

    harmonics = []
    p_harm = 0.0
    nyq = fs / 2
    for h in range(2, n_harmonics + 2):
        fh = (h * f0) % fs
        if fh > nyq:
            fh = fs - fh  # aliased back into the first Nyquist zone
        kh = int(round(fh / df))
        lo, hi = max(kh - 2, 0), min(kh + 3, len(P))
        if hi <= lo:
            continue
        kh = lo + int(np.argmax(P[lo:hi]))
        hs = slice(max(kh - LOBE, 0), kh + LOBE + 1)
        if used[hs].any():  # overlaps DC, fundamental or an earlier harmonic
            continue
        ph = float(P[hs].sum())
        used[hs] = True
        p_harm += ph
        harmonics.append({"order": h, "freq": format_value(float(freqs[kh])), "_p": ph, "_hz": float(freqs[kh]),
                          "dBc": round(10 * math.log10(ph / p_fund + 1e-300), 2),
                          **({"aliased": True} if h * f0 > nyq else {})})

    rest = ~used
    n_nondc = len(P) - (LOBE + 1)
    p_noise = float(P[rest].sum()) * (n_nondc / max(rest.sum(), 1))
    p_noise = max(p_noise, 1e-300)

    # biggest spur that is not the fundamental (harmonic or other)
    spur = max([10 ** (h["dBc"] / 10) * p_fund for h in harmonics] + [0.0])
    if rest.any():
        kr = int(np.flatnonzero(rest)[np.argmax(P[rest])])
        spur = max(spur, _lobe_power(P, kr))
    spur = max(spur, 1e-300)

    sinad = 10 * math.log10(p_fund / (p_noise + p_harm))
    # Noise power that lands in one tone-sized lobe: anything below ~4x this is indistinguishable
    # from noise. Those harmonics still count in THD (standard), but we don't list them.
    lobe_noise = p_noise / n_nondc * (2 * LOBE + 1)
    visible = [h for h in harmonics if h["_p"] > 4 * lobe_noise]
    hidden = len(harmonics) - len(visible)
    harm_hz = [h["_hz"] for h in visible]
    for h in harmonics:
        h.pop("_p"), h.pop("_hz")
    harmonics = visible
    # Other significant peaks (helps spot mains hum, switching noise, intermodulation).
    PdB = 10 * np.log10(P + 1e-300)
    pk, _ = find_peaks(PdB, prominence=20, distance=LOBE)
    pk = [k for k in pk if not used[k] and _lobe_power(P, k) > 10 * lobe_noise]
    pk = sorted(pk, key=lambda k: -P[k])[:8]
    other_peaks = [{"freq": format_value(float(freqs[k])),
                    "dBc": round(10 * math.log10(_lobe_power(P, k) / p_fund), 2)} for k in pk]

    if N * 1.0 / (fs / f0) < 5:
        warnings.append("Fewer than 5 periods of the fundamental captured: capture longer for accurate THD/SNR.")
    if 10 * math.log10(p_fund / p_noise) > 140:
        warnings.append("SNR is extremely high: this looks like an ideal/simulated signal.")

    return {
        "samples": N,
        "sample_rate": format_value(fs),
        "duration_s": format_value(N / fs),
        "frequency_resolution": format_value(df),
        "time_domain": {
            "mean_dc": float(f"{mean:.6g}"), "rms_total": float(f"{rms:.6g}"), "rms_ac": float(f"{ac_rms:.6g}"),
            "min": float(f"{vmin:.6g}"), "max": float(f"{vmax:.6g}"), "peak_to_peak": float(f"{span:.6g}"),
            "crest_factor": round(max(abs(vmax - mean), abs(vmin - mean)) / ac_rms, 4) if ac_rms > 0 else None,
        },
        "fundamental": {"freq": format_value(f0, 6), "amplitude_peak": float(f"{math.sqrt(2 * p_fund):.6g}"),
                        "amplitude_rms": float(f"{math.sqrt(p_fund):.6g}")},
        "THD_pct": round(100 * math.sqrt(p_harm / p_fund), 5),
        "THD_dB": round(10 * math.log10(p_harm / p_fund + 1e-300), 2),
        "SNR_dB": round(10 * math.log10(p_fund / p_noise), 2),
        "SINAD_dB": round(sinad, 2),
        "ENOB_bits": round((sinad - 1.76) / 6.02, 2),
        "SFDR_dBc": round(10 * math.log10(p_fund / spur), 2),
        "harmonics": harmonics,
        "harmonics_below_noise_floor": hidden,
        "noise_floor_dBc_per_bin": round(10 * math.log10(p_noise / n_nondc / p_fund), 2),
        "other_peaks": other_peaks,
        "warnings": warnings,
        "_plot": {"freqs": freqs, "PdB": PdB - 10 * math.log10(p_fund), "f0": f0, "harm_hz": harm_hz},
    }
