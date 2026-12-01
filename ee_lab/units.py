"""Engineering-notation helpers and standard (E-series) component values.

SPICE writes values like 4.7k, 100n, 2meg. These helpers convert between
that notation and plain floats, and snap calculated values to parts you can
actually buy.
"""

from __future__ import annotations

import math
import re

# SPICE suffixes. Note: in SPICE "m" means milli and "meg" means mega.
_SUFFIXES = {
    "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
    "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
}

_NUM_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(meg|[tgkmuµnpf])?([a-zA-Zω]*)\s*$",
    re.IGNORECASE,
)


def parse_value(text: str | float | int) -> float:
    """Parse '4.7k', '100n', '2.2meg', '1e-6', '10kOhm' -> float."""
    if isinstance(text, (int, float)):
        return float(text)
    m = _NUM_RE.match(str(text))
    if not m:
        raise ValueError(f"Can't parse value {text!r}. Use e.g. 4.7k, 100n, 2.2meg or 1e-6.")
    number, suffix, _unit = m.groups()
    return float(number) * (_SUFFIXES[suffix.lower()] if suffix else 1.0)


def format_value(x: float, digits: int = 4) -> str:
    """Format a float in SPICE engineering notation: 4700 -> '4.7k'."""
    if x == 0 or not math.isfinite(x):
        return str(x)
    for suffix, mult in (("T", 1e12), ("G", 1e9), ("meg", 1e6), ("k", 1e3), ("", 1.0),
                         ("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12), ("f", 1e-15)):
        if abs(x) >= mult * 0.9999999:
            return f"{x / mult:.{digits}g}{suffix}"
    return f"{x:.{digits}g}"


# IEC 60063 preferred numbers.
E_SERIES = {
    "E6": [1.0, 1.5, 2.2, 3.3, 4.7, 6.8],
    "E12": [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2],
    "E24": [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
            3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1],
    "E48": [1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69,
            1.78, 1.87, 1.96, 2.05, 2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01,
            3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42, 4.64, 4.87, 5.11, 5.36,
            5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53],
    "E96": [1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30,
            1.33, 1.37, 1.40, 1.43, 1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
            1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21, 2.26, 2.32,
            2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
            3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12,
            4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
            5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32,
            7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76],
}


def nearest_standard(value: float, series: str = "E24") -> dict:
    """Closest standard values below and above `value` in an E-series."""
    series = series.upper()
    if series not in E_SERIES:
        raise ValueError(f"Unknown series {series}. Use one of {list(E_SERIES)}.")
    if value <= 0:
        raise ValueError("Value must be positive.")
    decade = 10 ** math.floor(math.log10(value))
    candidates = [m * decade * k for k in (0.1, 1, 10) for m in E_SERIES[series]]
    below = max(c for c in candidates if c <= value * (1 + 1e-9))
    above = min(c for c in candidates if c >= value * (1 - 1e-9))
    nearest = min((below, above), key=lambda c: abs(math.log(c / value)))
    return {
        "requested": format_value(value),
        "series": series,
        "nearest": format_value(nearest),
        "nearest_error_pct": round((nearest - value) / value * 100, 3),
        "below": format_value(below),
        "above": format_value(above),
    }
