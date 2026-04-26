"""Frequency / sample-rate formatting helpers."""

from __future__ import annotations

import re

NICE_RATES = [
    8_000, 12_500, 16_000, 25_000, 48_000, 96_000,
    100_000, 192_000, 200_000, 250_000, 500_000,
    1_000_000, 2_000_000, 2_400_000, 4_000_000,
    5_000_000, 8_000_000, 10_000_000, 16_000_000, 20_000_000,
]


def format_hz(hz: float, decimals: int = 3) -> str:
    """Format a frequency in Hz with an SI suffix."""
    a = abs(hz)
    if a >= 1e9:
        return f"{hz / 1e9:.{decimals}f} GHz"
    if a >= 1e6:
        return f"{hz / 1e6:.{decimals}f} MHz"
    if a >= 1e3:
        return f"{hz / 1e3:.{decimals}f} kHz"
    return f"{hz:.0f} Hz"


def format_duration(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    if seconds < 60:
        return f"{seconds:.2f} s"
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m}m {s:.1f}s"


def format_size(bytes_: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if bytes_ < 1024:
            return f"{bytes_:.1f} {unit}"
        bytes_ /= 1024
    return f"{bytes_:.1f} PiB"


def nice_rate(min_rate: float) -> int:
    """Return the smallest "nice" sample rate >= min_rate."""
    for r in NICE_RATES:
        if r >= min_rate:
            return r
    # fall back to the next power of 2 in MHz
    mhz = 1
    while mhz * 1_000_000 < min_rate:
        mhz *= 2
    return mhz * 1_000_000


_RATE_RE = re.compile(
    r"(?P<num>\d+(?:[._]\d+)?)\s*(?P<unit>[kKmMgG])?(?:sps|hz|Hz|HZ)?",
)


def guess_sample_rate(filename: str) -> int | None:
    """Guess sample rate from filename strings like '2M4', '8000000', '2_400_000'.

    Returns Hz, or None if no plausible value found.
    """
    name = filename.replace(",", "_")

    # special "2M4" / "1M024" style: digit + M/k + digit(s)
    m = re.search(r"(\d+)([MmKkGg])(\d+)", name)
    if m:
        whole, unit, frac = m.group(1), m.group(2).lower(), m.group(3)
        try:
            value = float(f"{whole}.{frac}")
            mult = {"k": 1e3, "m": 1e6, "g": 1e9}[unit]
            return int(value * mult)
        except ValueError:
            pass

    candidates: list[int] = []
    for m in re.finditer(
        r"(?<![\d.])(\d+(?:[._]\d+)?)\s*([kKmMgG])?(?:sps|SPS|Hz|HZ|hz)?(?![\d.])",
        name,
    ):
        num_s, unit = m.group(1), m.group(2)
        try:
            value = float(num_s.replace("_", "").replace(".", "."))
        except ValueError:
            continue
        mult = 1.0
        if unit:
            mult = {"k": 1e3, "m": 1e6, "g": 1e9}[unit.lower()]
        hz = value * mult
        if 1_000 <= hz <= 200_000_000:
            candidates.append(int(hz))

    if not candidates:
        return None
    # prefer values that are "nice" sample rates first
    for c in candidates:
        if c in NICE_RATES:
            return c
    return candidates[0]


def guess_center_freq(filename: str) -> int | None:
    """Guess center frequency from filename. Looks for explicit MHz/kHz markers."""
    # Require a non-digit boundary before the number so '2M4_100MHz'
    # matches '100MHz' (not '4_100MHz' with '_' read as a decimal).
    m = re.search(r"(?:^|[^\d.])(\d+(?:\.\d+)?)\s*([MmKkGg])Hz", filename)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    mult = {"k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]
    return int(v * mult)
