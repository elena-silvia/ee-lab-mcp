"""PNG plots returned to Claude as images, so it can 'see' the waveform like you would on a scope."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import EngFormatter  # noqa: E402
import numpy as np  # noqa: E402


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def bode(f, mags: dict, phases: dict, f3db: list[float] | None = None) -> bytes:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name, db in mags.items():
        a1.semilogx(f, db, label=name)
    for name, ph in phases.items():
        a2.semilogx(f, ph, label=name)
    for x in f3db or []:
        a1.axvline(x, ls="--", lw=0.8, color="gray")
    a1.set_ylabel("Magnitude [dB]")
    a2.set_ylabel("Phase [deg]")
    a2.set_xlabel("Frequency [Hz]")
    a2.xaxis.set_major_formatter(EngFormatter())
    for a in (a1, a2):
        a.grid(True, which="both", alpha=0.3)
    a1.legend()
    a1.set_title("AC analysis (Bode plot)")
    return _png(fig)


def waveforms(x, vectors: dict, xlabel: str, title: str) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, y in vectors.items():
        ax.plot(x, y, label=name)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(EngFormatter(unit="s" if xlabel.startswith("Time") else ""))
    ax.yaxis.set_major_formatter(EngFormatter())
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(title)
    return _png(fig)


def spectrum(x, fs: float, plot: dict) -> bytes:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5))
    n_show = min(len(x), int(5 * fs / plot["f0"]) + 1) if plot["f0"] > 0 else len(x)
    t = np.arange(n_show) / fs
    a1.plot(t, x[:n_show])
    a1.set_title("Time domain (first ~5 periods)")
    a1.xaxis.set_major_formatter(EngFormatter(unit="s"))
    a1.grid(True, alpha=0.3)
    f, p = plot["freqs"], plot["PdB"]
    a2.plot(f[1:], p[1:], lw=0.8)
    a2.set_xscale("log")
    a2.set_ylim(max(p[1:].min(), -160), 10)
    a2.axvline(plot["f0"], color="g", ls="--", lw=0.8, label="fundamental")
    for i, h in enumerate(plot["harm_hz"]):
        a2.axvline(h, color="r", ls=":", lw=0.8, label="harmonics" if i == 0 else None)
    a2.set_xlabel("Frequency [Hz]")
    a2.set_ylabel("Power [dBc]")
    a2.xaxis.set_major_formatter(EngFormatter())
    a2.grid(True, which="both", alpha=0.3)
    a2.legend(loc="upper right")
    a2.set_title("Spectrum (Blackman-Harris window), relative to fundamental")
    return _png(fig)


def sweep(values, metric_values, component: str, metric: str) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ok = [(v, m) for v, m in zip(values, metric_values) if m is not None]
    if ok:
        xs, ys = zip(*ok)
        ax.plot(xs, ys, "o-")
        if max(xs) / max(min(xs), 1e-300) > 20:
            ax.set_xscale("log")
    ax.set_xlabel(component)
    ax.set_ylabel(metric)
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(f"{metric} vs {component}")
    return _png(fig)
