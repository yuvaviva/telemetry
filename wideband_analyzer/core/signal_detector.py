"""Wideband narrowband-signal auto-detector.

Operates on a fully-computed :class:`Waterfall` (see ``fft_engine``) and
reports candidate signals with center frequency, occupied bandwidth (-6 / -20
dBc), peak power, and duty cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class DetectedSignal:
    index: int
    center_freq: float          # Hz, absolute
    bw_6db: float               # Hz
    bw_20db: float              # Hz
    peak_dbfs: float
    duty_cycle: float           # fraction in [0, 1]
    bin_lo: int                 # waterfall column index, low edge
    bin_hi: int                 # waterfall column index, high edge (inclusive)
    suggested_fs_out: int

    @property
    def occupied_bw(self) -> float:
        return self.bw_6db


def _running_median_floor(psd: np.ndarray, win: int) -> np.ndarray:
    """Estimate noise floor as the running median of the lower 20th
    percentile, smoothed over ``win`` bins."""
    win = max(15, win | 1)  # odd
    n = len(psd)
    pad = win // 2
    padded = np.concatenate([psd[:pad][::-1], psd, psd[-pad:][::-1]])
    # for each window, take the 20th percentile (robust to in-window peaks)
    out = np.empty(n, dtype=np.float32)
    # simple moving percentile (vectorized via stride tricks)
    sw = np.lib.stride_tricks.sliding_window_view(padded, win)
    out[:] = np.percentile(sw, 20.0, axis=1).astype(np.float32)
    # mild smoothing
    k = max(3, win // 5) | 1
    kernel = np.ones(k, dtype=np.float32) / k
    out = np.convolve(out, kernel, mode="same")
    return out


def _bw_at_drop(
    psd: np.ndarray, peak_bin: int, drop_db: float, fs_per_bin: float,
) -> tuple[float, int, int]:
    """Walk left/right of ``peak_bin`` until psd drops by ``drop_db``."""
    peak = psd[peak_bin]
    target = peak - drop_db
    lo = peak_bin
    hi = peak_bin
    while lo > 0 and psd[lo - 1] >= target:
        lo -= 1
    while hi < len(psd) - 1 and psd[hi + 1] >= target:
        hi += 1
    return (hi - lo + 1) * fs_per_bin, lo, hi


def detect_signals(
    waterfall,
    threshold_db: float = 10.0,
    min_bw_hz: float = 1_000.0,
    min_duration_ms: float = 0.0,
) -> List[DetectedSignal]:
    """Find narrowband signals.

    Parameters
    ----------
    waterfall : :class:`Waterfall`
    threshold_db : float
        Minimum SNR (dB above estimated noise floor) for a region to count.
    min_bw_hz : float
        Reject regions narrower than this.
    min_duration_ms : float
        Reject regions whose duty-cycle * total_duration is below this.
    """
    from .fft_engine import Waterfall  # noqa: F401  (typing only)

    if waterfall.n_rows == 0:
        return []

    psd = waterfall.average_psd()  # median PSD across time
    fs = waterfall.sample_rate
    n_bins = waterfall.n_bins
    fs_per_bin = fs / n_bins

    floor = _running_median_floor(psd, max(31, n_bins // 64))
    above = psd > (floor + threshold_db)

    # Cluster contiguous above-threshold bins into regions
    regions: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for i, a in enumerate(above):
        if a and not in_run:
            start = i
            in_run = True
        elif not a and in_run:
            regions.append((start, i - 1))
            in_run = False
    if in_run:
        regions.append((start, len(above) - 1))

    # Merge regions separated by tiny gaps (< 3 bins) to handle scallops.
    merged: list[tuple[int, int]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] <= 3:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)

    out: List[DetectedSignal] = []
    duration = waterfall.duration_s if waterfall.duration_s > 0 else 1.0
    for idx, (lo, hi) in enumerate(merged):
        peak_bin = lo + int(np.argmax(psd[lo:hi + 1]))
        peak_db = float(psd[peak_bin])

        bw_6, lo6, hi6 = _bw_at_drop(psd, peak_bin, 6.0, fs_per_bin)
        bw_20, _, _ = _bw_at_drop(psd, peak_bin, 20.0, fs_per_bin)
        if bw_6 < min_bw_hz:
            continue

        # Duty cycle: fraction of rows where any bin in [lo6, hi6] crosses
        # threshold above the floor.
        col_floor = floor[lo6:hi6 + 1]
        rows_above = (
            waterfall.data[:, lo6:hi6 + 1].max(axis=1) > (col_floor.max() + threshold_db)
        )
        duty = float(rows_above.mean())

        if duty * duration * 1000.0 < min_duration_ms:
            continue

        center_bin = peak_bin
        center_freq = waterfall.center_freq + (
            center_bin - n_bins // 2
        ) * fs_per_bin

        # Suggested fs_out: nice rate >= 2 * occupied BW.
        from ..utils.freq_utils import nice_rate
        suggested = nice_rate(2.0 * bw_6)

        out.append(
            DetectedSignal(
                index=idx,
                center_freq=float(center_freq),
                bw_6db=float(bw_6),
                bw_20db=float(bw_20),
                peak_dbfs=peak_db,
                duty_cycle=duty,
                bin_lo=lo,
                bin_hi=hi,
                suggested_fs_out=int(suggested),
            )
        )

    # Re-index in order of center frequency
    out.sort(key=lambda s: s.center_freq)
    for i, s in enumerate(out):
        s.index = i
    return out
