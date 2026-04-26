"""Block FFT engine + LRU tile cache.

Computes the full waterfall image as a power-in-dBFS NumPy array, optionally
backed by HDF5 for very large recordings, and exposes a tiled API for
zoom/pan access.
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import signal as scisig

try:  # optional fast FFT
    import pyfftw  # type: ignore
    _HAVE_PYFFTW = True
except Exception:  # pragma: no cover
    _HAVE_PYFFTW = False

try:
    import h5py
    _HAVE_H5PY = True
except Exception:  # pragma: no cover
    _HAVE_H5PY = False


WINDOWS = {
    "hann": np.hanning,
    "blackmanharris": scisig.windows.blackmanharris,
    "hamming": np.hamming,
    "kaiser": lambda n: scisig.windows.kaiser(n, beta=8.6),
    "rectangular": lambda n: np.ones(n, dtype=np.float32),
}


@dataclass
class WaterfallParams:
    fft_size: int = 4096
    overlap: float = 0.5
    window: str = "hann"
    use_pyfftw: bool = True
    cache_size_mb: int = 512


# ---------------------------------------------------------------------------
# FFT primitives
# ---------------------------------------------------------------------------

def _make_fft(n: int, use_pyfftw: bool):
    """Return a callable that computes a centered complex FFT of length ``n``."""
    if use_pyfftw and _HAVE_PYFFTW:
        a = pyfftw.empty_aligned(n, dtype="complex64")
        plan = pyfftw.builders.fft(a, n=n, threads=max(1, os.cpu_count() or 1))

        def _go(x: np.ndarray) -> np.ndarray:
            a[:] = x
            return np.fft.fftshift(plan())
        return _go

    def _go(x: np.ndarray) -> np.ndarray:
        return np.fft.fftshift(np.fft.fft(x, n=n))
    return _go


def _make_window(name: str, n: int) -> np.ndarray:
    fn = WINDOWS.get(name, np.hanning)
    w = fn(n).astype(np.float32)
    # normalize so window doesn't change overall power scale
    w *= np.sqrt(n / (np.sum(w * w) + 1e-30))
    return w


# ---------------------------------------------------------------------------
# Waterfall computation
# ---------------------------------------------------------------------------

@dataclass
class Waterfall:
    """Fully-computed waterfall.

    ``data`` is ``(n_rows, n_bins)`` float32 dBFS, ordered with frequency
    increasing along axis 1 (centered, so column 0 = center_freq - fs/2).
    Rows go forward in time (row 0 = oldest).
    """

    data: np.ndarray  # (n_rows, fft_size)
    fft_size: int
    sample_rate: float
    center_freq: float
    hop: int  # samples between FFTs
    duration_s: float
    storage_path: Path | None = None  # if HDF5-backed

    @property
    def n_rows(self) -> int:
        return self.data.shape[0]

    @property
    def n_bins(self) -> int:
        return self.data.shape[1]

    @property
    def freq_axis(self) -> np.ndarray:
        return self.center_freq + (
            np.arange(self.n_bins) - self.n_bins // 2
        ) * self.sample_rate / self.fft_size

    @property
    def time_axis(self) -> np.ndarray:
        if self.sample_rate <= 0:
            return np.zeros(self.n_rows)
        return np.arange(self.n_rows) * self.hop / self.sample_rate

    def average_psd(self) -> np.ndarray:
        """Median PSD across rows (robust noise floor estimate)."""
        if self.n_rows == 0:
            return np.zeros(self.n_bins, dtype=np.float32)
        return np.median(self.data, axis=0).astype(np.float32)


def compute_waterfall(
    recording,
    params: WaterfallParams,
    progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_rows: int | None = None,
    hdf5_threshold_bytes: int = 1_000_000_000,
) -> Waterfall:
    """Compute the entire waterfall for ``recording``.

    For files smaller than ``hdf5_threshold_bytes`` the result is held in RAM.
    Above that, an HDF5 temp file is used so only the visible window is
    decoded into memory at a time.
    """
    fs = recording.meta.sample_rate or 1.0
    fc = recording.meta.center_freq or 0.0
    n = params.fft_size
    overlap = float(params.overlap)
    hop = max(1, int(n * (1.0 - overlap)))

    total_samples = recording.total_samples
    if total_samples < n:
        return Waterfall(
            data=np.zeros((0, n), dtype=np.float32),
            fft_size=n,
            sample_rate=fs,
            center_freq=fc,
            hop=hop,
            duration_s=0.0,
        )

    n_rows_full = max(1, (total_samples - n) // hop + 1)
    if max_rows is not None and n_rows_full > max_rows:
        # Decimate by adjusting the effective hop so we still cover the full
        # recording, but with fewer rows. Useful for the low-resolution
        # preview pass.
        hop = max(hop, (total_samples - n) // max_rows + 1)
        n_rows = max(1, (total_samples - n) // hop + 1)
    else:
        n_rows = n_rows_full

    storage_path: Path | None = None
    if (
        _HAVE_H5PY
        and recording.total_bytes >= hdf5_threshold_bytes
        and max_rows is None
    ):
        tmp = tempfile.NamedTemporaryFile(
            prefix="wbiq_wf_", suffix=".h5", delete=False
        )
        tmp.close()
        storage_path = Path(tmp.name)
        h5 = h5py.File(storage_path, "w")
        data = h5.create_dataset(
            "wf", shape=(n_rows, n), dtype="float32",
            chunks=(min(n_rows, 256), n),
        )
    else:
        data = np.zeros((n_rows, n), dtype=np.float32)

    fft_fn = _make_fft(n, params.use_pyfftw)
    window = _make_window(params.window, n)

    # Read the IQ stream in coarse blocks and process FFTs locally for cache
    # efficiency.
    block_in = max(n, 1 << 20)  # 1M samples per disk read minimum
    block_in = block_in - ((block_in - n) % hop)  # align to hop grid

    row = 0
    pos = 0
    while pos + n <= total_samples and row < n_rows:
        if cancel_event is not None and cancel_event.is_set():
            break
        rd = recording.read(pos, min(block_in, total_samples - pos))
        if len(rd) < n:
            break
        # number of FFT frames in this read
        n_frames = (len(rd) - n) // hop + 1
        n_frames = min(n_frames, n_rows - row)
        # build sliding view
        try:
            view = np.lib.stride_tricks.sliding_window_view(rd, n)[::hop][:n_frames]
        except ValueError:
            break
        for i in range(n_frames):
            x = view[i] * window
            spec = fft_fn(x)
            mag2 = (spec.real * spec.real + spec.imag * spec.imag) + 1e-20
            db = 10.0 * np.log10(mag2 / (n * n))
            data[row + i, :] = db.astype(np.float32)
        row += n_frames
        pos += n_frames * hop
        if progress is not None:
            progress(row / max(n_rows, 1))

    if progress is not None:
        progress(1.0)

    if storage_path is not None:
        # leave the dataset open via memmap-style read in place — for
        # simplicity we materialize into a numpy array slice as needed
        # downstream. Close handle here; reader reopens in read-only mode.
        h5.close()
        with h5py.File(storage_path, "r") as h5r:
            arr = np.array(h5r["wf"][:row])
    else:
        arr = data[:row]

    return Waterfall(
        data=arr,
        fft_size=n,
        sample_rate=fs,
        center_freq=fc,
        hop=hop,
        duration_s=row * hop / fs if fs else 0.0,
        storage_path=storage_path,
    )


# ---------------------------------------------------------------------------
# Tile cache (LRU)
# ---------------------------------------------------------------------------

@dataclass
class TileKey:
    """A request for a rendered RGBA tile of a region of the waterfall."""

    x0: int
    x1: int
    y0: int
    y1: int
    width: int
    height: int
    cmap: str
    db_min: float
    db_max: float

    def __hash__(self) -> int:
        return hash(
            (self.x0, self.x1, self.y0, self.y1, self.width, self.height,
             self.cmap, round(self.db_min, 2), round(self.db_max, 2))
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TileKey) and self.__hash__() == other.__hash__()


class TileCache:
    """LRU cache of rendered RGBA waterfall tiles, capped by total bytes."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024):
        self.max_bytes = int(max_bytes)
        self._items: OrderedDict[TileKey, np.ndarray] = OrderedDict()
        self._used = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: TileKey) -> np.ndarray | None:
        with self._lock:
            v = self._items.get(key)
            if v is not None:
                self._items.move_to_end(key)
            return v

    def put(self, key: TileKey, value: np.ndarray) -> None:
        with self._lock:
            if key in self._items:
                self._used -= self._items[key].nbytes
                self._items.move_to_end(key)
            self._items[key] = value
            self._used += value.nbytes
            while self._used > self.max_bytes and self._items:
                _, oldv = self._items.popitem(last=False)
                self._used -= oldv.nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._used = 0
