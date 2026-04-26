"""Unified IQ file loader.

Handles RTL-SDR (uint8), HackRF (int8), SDRplay (int16), GNU-Radio cf32/cf64,
SDR# WAV captures, SigMF, and split / multi-part recordings.

Files are exposed via :class:`IQRecording`, which provides lazy block reads
through ``numpy.memmap`` so 50+ GB recordings do not need to fit in RAM.
"""

from __future__ import annotations

import os
import re
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..utils import sigmf_io
from ..utils.freq_utils import guess_center_freq, guess_sample_rate


# ---------------------------------------------------------------------------
# Format descriptors
# ---------------------------------------------------------------------------

#: dtype, bytes-per-sample (one I+Q pair), is-complex-float
DTYPE_INFO: dict[str, tuple[str, int, bool]] = {
    "uint8":   ("uint8",   2, False),  # RTL-SDR
    "int8":    ("int8",    2, False),  # HackRF
    "int16":   ("int16",   4, False),  # SDRplay, cs16
    "float32": ("float32", 8, True),   # cf32, GNU Radio
    "float64": ("float64", 16, True),  # cf64
}


EXT_HINT = {
    ".cf32": "float32",
    ".fc32": "float32",
    ".cf64": "float64",
    ".cs16": "int16",
    ".cs8":  "int8",
    ".cu8":  "uint8",
}


@dataclass
class IQMetadata:
    """All known parameters for a recording."""

    sample_rate: float = 0.0
    center_freq: float = 0.0
    dtype: str = "uint8"
    hw: str = ""
    description: str = ""
    source_label: str = ""

    @property
    def bytes_per_sample(self) -> int:
        return DTYPE_INFO[self.dtype][1]

    @property
    def is_complex_native(self) -> bool:
        return DTYPE_INFO[self.dtype][2]


# ---------------------------------------------------------------------------
# Split-file detection
# ---------------------------------------------------------------------------

_SPLIT_PATTERNS = [
    re.compile(r"^(?P<base>.+?)[._-]?part[_-]?(?P<idx>\d+)(?P<ext>\.[A-Za-z0-9]+)$", re.I),
    re.compile(r"^(?P<base>.+?)[._-](?P<idx>\d{2,})(?P<ext>\.[A-Za-z0-9]+)$"),
    re.compile(r"^(?P<base>.+?)[._-](?P<idx>\d+)of\d+(?P<ext>\.[A-Za-z0-9]+)$", re.I),
]


def split_group(path: Path) -> tuple[str, int] | None:
    """If ``path`` looks like a split-file part, return (base, index)."""
    name = path.name
    for pat in _SPLIT_PATTERNS:
        m = pat.match(name)
        if m:
            try:
                idx = int(m.group("idx"))
            except ValueError:
                continue
            base = m.group("base") + m.group("ext")
            return base, idx
    return None


def group_split_files(files: Iterable[Path]) -> dict[str, list[Path]]:
    """Group files by detected split-file base name. Files without a split
    pattern are returned as singletons."""
    groups: dict[str, list[Path]] = {}
    for f in files:
        info = split_group(f)
        key = info[0] if info else f.name
        groups.setdefault(str(f.parent / key), []).append(f)
    # sort each group by index/name
    for key, lst in groups.items():
        def _sort_key(p: Path):
            info = split_group(p)
            return (info[1], p.name) if info else (0, p.name)
        lst.sort(key=_sort_key)
    return groups


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

def _read_wav_header(path: Path) -> tuple[int, int, int] | None:
    """Return (sample_rate, channels, bits_per_sample) or None."""
    try:
        with wave.open(str(path), "rb") as w:
            return w.getframerate(), w.getnchannels(), w.getsampwidth() * 8
    except Exception:
        return None


def detect_format(path: Path) -> IQMetadata:
    """Best-effort format / dtype detection.

    Order of precedence:

    1. SigMF companion file (authoritative).
    2. WAV header (SDR# / SDRplay style).
    3. File extension hints.
    4. Filename heuristics + magic-byte sniff.
    """
    meta = IQMetadata(source_label=path.name)

    # 1) SigMF
    if path.suffix == ".sigmf-data":
        sm_path = sigmf_io.find_meta(path)
        if sm_path is not None:
            sm = sigmf_io.read_sigmf(sm_path)
            if sm.datatype and sm.datatype in sigmf_io.SIGMF_DTYPES:
                np_dtype, _ = sigmf_io.SIGMF_DTYPES[sm.datatype]
                meta.dtype = np_dtype
            if sm.sample_rate:
                meta.sample_rate = float(sm.sample_rate)
            if sm.center_freq:
                meta.center_freq = float(sm.center_freq)
            meta.hw = sm.hw or ""
            meta.description = sm.description or ""
            return meta

    # 2) WAV
    if path.suffix.lower() == ".wav":
        hdr = _read_wav_header(path)
        if hdr is not None:
            sr, ch, bits = hdr
            if ch == 2 and bits in (16, 8):
                meta.sample_rate = float(sr)
                meta.dtype = "int16" if bits == 16 else "int8"
                meta.hw = "WAV stereo IQ"
                return meta

    # 3) Extension hints
    ext = path.suffix.lower()
    if ext in EXT_HINT:
        meta.dtype = EXT_HINT[ext]
    elif ext in (".bin", ".raw", ".iq", ".dat"):
        # Magic-byte sniff: GNU Radio cf32 has no magic, but RTL-SDR raw
        # captures are heavy-uint8 distributed and tend to have plenty of
        # 0xFF / 0x00 bytes. We use a conservative heuristic:
        try:
            size = path.stat().st_size
            with open(path, "rb") as f:
                sample = f.read(min(4096, size))
            if sample:
                arr = np.frombuffer(sample, dtype=np.uint8)
                # If almost all bytes lie in [10..245], likely uint8 RTL-SDR.
                hi = (arr > 245).sum() + (arr < 10).sum()
                if hi / max(len(arr), 1) < 0.05:
                    meta.dtype = "uint8"
                else:
                    meta.dtype = "int8"
        except OSError:
            meta.dtype = "uint8"

    # 4) Filename heuristics for sample rate / center freq
    sr_guess = guess_sample_rate(path.name)
    if sr_guess:
        meta.sample_rate = float(sr_guess)
    cf_guess = guess_center_freq(path.name)
    if cf_guess:
        meta.center_freq = float(cf_guess)

    return meta


# ---------------------------------------------------------------------------
# Companion sidecar parsing (.nfo, _info.txt)
# ---------------------------------------------------------------------------

_KEY_RE = re.compile(r"(?P<k>[A-Za-z _-]+)[:=]\s*(?P<v>[^\n\r;]+)")


def parse_sidecar(path: Path) -> dict[str, str]:
    """Parse simple key:value sidecar files (.nfo, _info.txt)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    try:
        text = path.read_text(errors="ignore")
    except OSError:
        return out
    for m in _KEY_RE.finditer(text):
        out[m.group("k").strip().lower()] = m.group("v").strip()
    return out


def merge_sidecar(meta: IQMetadata, data_path: Path) -> IQMetadata:
    candidates = [
        data_path.with_suffix(".nfo"),
        data_path.with_name(data_path.stem + "_info.txt"),
        data_path.with_name(data_path.stem + ".txt"),
    ]
    for c in candidates:
        kv = parse_sidecar(c)
        if not kv:
            continue
        for key, val in kv.items():
            if "sample" in key and "rate" in key and not meta.sample_rate:
                try:
                    meta.sample_rate = float(re.sub(r"[^0-9.]", "", val))
                except ValueError:
                    pass
            elif "center" in key or "frequency" in key:
                try:
                    cf = float(re.sub(r"[^0-9.]", "", val))
                    if cf and not meta.center_freq:
                        meta.center_freq = cf
                except ValueError:
                    pass
            elif "hardware" in key or "device" in key:
                if not meta.hw:
                    meta.hw = val
    return meta


# ---------------------------------------------------------------------------
# IQRecording — virtualized concatenated file
# ---------------------------------------------------------------------------

@dataclass
class IQRecording:
    """One logical recording, possibly assembled from multiple split files.

    Sample indexing is in *complex-IQ samples* (i.e. one I/Q pair = 1 sample).
    """

    files: list[Path]
    meta: IQMetadata
    sizes: list[int] = field(default_factory=list)  # bytes per file
    cum_samples: list[int] = field(default_factory=list)  # exclusive prefix sum

    def __post_init__(self) -> None:
        bps = self.meta.bytes_per_sample
        self.sizes = [f.stat().st_size for f in self.files]
        cum = 0
        cum_samples: list[int] = [0]
        for sz in self.sizes:
            cum += sz // bps
            cum_samples.append(cum)
        self.cum_samples = cum_samples

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    @property
    def total_samples(self) -> int:
        return self.cum_samples[-1]

    @property
    def total_bytes(self) -> int:
        return sum(self.sizes)

    @property
    def duration_s(self) -> float:
        if not self.meta.sample_rate:
            return 0.0
        return self.total_samples / self.meta.sample_rate

    @property
    def label(self) -> str:
        if len(self.files) == 1:
            return self.files[0].name
        return f"{self.files[0].name} (+{len(self.files) - 1} parts)"

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples starting at sample index ``start``.

        Reads transparently across split-file boundaries.
        """
        if count <= 0:
            return np.empty(0, dtype=np.complex64)
        end = min(start + count, self.total_samples)
        out = np.empty(end - start, dtype=np.complex64)
        written = 0
        for i, fpath in enumerate(self.files):
            f_start = self.cum_samples[i]
            f_end = self.cum_samples[i + 1]
            if f_end <= start:
                continue
            if f_start >= end:
                break
            local_start = max(0, start - f_start)
            local_end = min(f_end - f_start, end - f_start)
            chunk = self._read_file(fpath, local_start, local_end - local_start)
            out[written:written + len(chunk)] = chunk
            written += len(chunk)
        return out[:written]

    def iter_blocks(
        self, block_size: int, start: int = 0, end: int | None = None,
        step: int | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(start_index, block)`` over [start, end)."""
        if end is None:
            end = self.total_samples
        if step is None:
            step = block_size
        pos = start
        while pos < end:
            n = min(block_size, end - pos)
            yield pos, self.read(pos, n)
            pos += step

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _read_file(self, path: Path, sample_start: int, sample_count: int) -> np.ndarray:
        dtype = self.meta.dtype
        bps = self.meta.bytes_per_sample
        np_dtype = np.dtype(dtype)
        if dtype == "float32":
            mm = np.memmap(path, dtype=np.complex64, mode="r")
            return np.array(mm[sample_start:sample_start + sample_count], copy=True)
        if dtype == "float64":
            mm = np.memmap(path, dtype=np.complex128, mode="r")
            return np.array(mm[sample_start:sample_start + sample_count],
                            dtype=np.complex64)
        # integer interleaved
        mm = np.memmap(path, dtype=np_dtype, mode="r")
        flat = mm[2 * sample_start:2 * (sample_start + sample_count)]
        if len(flat) % 2:
            flat = flat[:-1]
        if dtype == "uint8":
            iq = (flat.astype(np.float32) - 127.5) / 127.5
        elif dtype == "int8":
            iq = flat.astype(np.float32) / 128.0
        elif dtype == "int16":
            iq = flat.astype(np.float32) / 32768.0
        else:  # pragma: no cover
            iq = flat.astype(np.float32)
        out = np.empty(len(iq) // 2, dtype=np.complex64)
        out.real = iq[0::2]
        out.imag = iq[1::2]
        return out


# ---------------------------------------------------------------------------
# High-level loaders
# ---------------------------------------------------------------------------

KNOWN_EXTS = {
    ".bin", ".raw", ".iq", ".dat", ".cf32", ".fc32", ".cf64",
    ".cs16", ".cs8", ".cu8", ".wav", ".sigmf-data",
}


def load_file(path: Path, meta_override: IQMetadata | None = None) -> IQRecording:
    """Load a single file as an :class:`IQRecording`."""
    path = Path(path)
    meta = meta_override or detect_format(path)
    meta = merge_sidecar(meta, path)
    return IQRecording(files=[path], meta=meta)


def load_split(files: list[Path], meta_override: IQMetadata | None = None) -> IQRecording:
    files = [Path(f) for f in files]
    meta = meta_override or detect_format(files[0])
    meta = merge_sidecar(meta, files[0])
    return IQRecording(files=files, meta=meta)


def discover_folder(folder: Path) -> list[IQRecording]:
    """Walk ``folder`` recursively, group split files, and return one
    :class:`IQRecording` per logical session."""
    folder = Path(folder)
    candidates: list[Path] = []
    for root, _, fnames in os.walk(folder):
        for fn in fnames:
            p = Path(root) / fn
            if p.suffix.lower() in KNOWN_EXTS or any(
                str(p).endswith(s) for s in (".sigmf-data",)
            ):
                candidates.append(p)
    grouped = group_split_files(candidates)
    sessions: list[IQRecording] = []
    for _, group_files in sorted(grouped.items()):
        try:
            sessions.append(load_split(group_files))
        except (OSError, ValueError):
            continue
    return sessions
