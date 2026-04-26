"""Narrowband signal extraction: frequency shift, lowpass, decimate.

Stream-friendly: never materializes the entire IQ recording in RAM.
"""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from scipy import signal as scisig

from ..utils import sigmf_io


FilterType = Literal["butter", "cheby1", "rrc", "fir"]
OutputFormat = Literal["cf32", "cs16", "wav"]


@dataclass
class ExtractionRequest:
    recording_meta: object  # IQMetadata-ish (sample_rate, center_freq)
    center_freq: float
    fs_out: int
    filter_type: FilterType = "fir"
    transition_bw: float = 0.2  # fraction of fs_out
    output_format: OutputFormat = "cf32"
    output_path: Path = Path()
    write_sigmf: bool = True
    label: str = ""

    @property
    def fs_in(self) -> float:
        return float(self.recording_meta.sample_rate)

    @property
    def fc_in(self) -> float:
        return float(self.recording_meta.center_freq)


def _design_lowpass(fs_in: float, fs_out: float, ftype: FilterType,
                    transition_bw: float) -> np.ndarray | tuple:
    cutoff = fs_out / 2.0
    if ftype == "butter":
        sos = scisig.butter(8, cutoff / (fs_in / 2.0), output="sos")
        return ("sos", sos)
    if ftype == "cheby1":
        sos = scisig.cheby1(8, 0.5, cutoff / (fs_in / 2.0), output="sos")
        return ("sos", sos)
    if ftype == "rrc":
        # Root-Raised-Cosine: simple closed-form taps; beta=0.35
        n_taps = max(65, int(8 * fs_in / fs_out) | 1)
        beta = 0.35
        Ts = fs_in / fs_out
        t = (np.arange(n_taps) - (n_taps - 1) / 2)
        h = np.zeros(n_taps, dtype=np.float64)
        for i, tn in enumerate(t):
            x = tn / Ts
            if abs(x) < 1e-9:
                h[i] = 1 - beta + 4 * beta / np.pi
            elif abs(abs(4 * beta * x) - 1.0) < 1e-9:
                h[i] = (beta / np.sqrt(2)) * (
                    (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                    + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
                )
            else:
                num = (np.sin(np.pi * x * (1 - beta))
                       + 4 * beta * x * np.cos(np.pi * x * (1 + beta)))
                den = np.pi * x * (1 - (4 * beta * x) ** 2)
                h[i] = num / den
        h /= np.sum(h * h) ** 0.5
        return ("fir", h.astype(np.float32))
    # default: Kaiser FIR
    n_taps = max(65, int(8 * fs_in / max(fs_out, 1)) | 1)
    width = transition_bw * fs_out
    taps = scisig.firwin(
        n_taps, cutoff, fs=fs_in, window=("kaiser", 8.0),
        width=width if width > 0 else None,
    ).astype(np.float32)
    return ("fir", taps)


def _format_filename(req: ExtractionRequest, base: str) -> Path:
    cf_mhz = req.center_freq / 1e6
    fs_out = req.fs_out
    ext = {"cf32": ".cf32", "cs16": ".cs16", "wav": ".wav"}[req.output_format]
    name = f"{base}_{cf_mhz:.4f}MHz_{fs_out}sps{ext}"
    return req.output_path / name


def extract(
    recording,
    req: ExtractionRequest,
    progress: Callable[[float], None] | None = None,
    cancel_event=None,
    block_in: int = 1 << 18,
) -> Path:
    """Run the extraction. Returns the path to the produced file."""
    fs_in = req.fs_in
    fc_in = req.fc_in
    fs_out = float(req.fs_out)
    if fs_out <= 0 or fs_in <= 0:
        raise ValueError("Sample rates must be positive.")

    decim = max(1, int(round(fs_in / fs_out)))
    eff_fs_out = fs_in / decim

    # Build filter at input rate.
    ftype, taps_or_sos = _design_lowpass(fs_in, eff_fs_out, req.filter_type,
                                          req.transition_bw)

    # Frequency shift: multiply by exp(-j 2 pi delta_f / fs_in n).
    delta_f = req.center_freq - fc_in

    # Output path & file handle.
    out_path = _format_filename(req, recording.files[0].stem)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if req.output_format == "wav":
        wav_fp = wave.open(str(out_path), "wb")
        wav_fp.setnchannels(2)
        wav_fp.setsampwidth(2)
        wav_fp.setframerate(int(round(eff_fs_out)))
    else:
        wav_fp = None
        bin_fp = open(out_path, "wb")

    total = recording.total_samples
    n_done = 0
    phase = 0.0
    omega = -2.0 * math.pi * delta_f / fs_in

    # Filter state for FIR overlap, or zi for sosfilt.
    if ftype == "fir":
        taps = taps_or_sos.astype(np.complex64)
        zi = np.zeros(len(taps) - 1, dtype=np.complex64)
    else:
        sos = taps_or_sos
        zi_state = np.zeros((sos.shape[0], 2), dtype=np.complex64)

    samples_written = 0
    leftover_idx = 0  # tracks decimation phase across blocks

    try:
        for pos, block in recording.iter_blocks(block_in):
            if cancel_event is not None and cancel_event.is_set():
                break
            n_in = len(block)
            if n_in == 0:
                break
            # Mixer
            phases = phase + omega * np.arange(n_in)
            mixer = np.exp(1j * phases).astype(np.complex64)
            phase = (phase + omega * n_in) % (2.0 * math.pi)
            shifted = block * mixer

            # Filter
            if ftype == "fir":
                filtered, zi = scisig.lfilter(taps, [1.0], shifted, zi=zi)
            else:
                filtered, zi_state = scisig.sosfilt(sos, shifted, zi=zi_state)

            # Decimate (with phase tracking across blocks)
            start = (-leftover_idx) % decim
            decimated = filtered[start::decim]
            leftover_idx = (leftover_idx + n_in) % decim

            # Write
            _write_block(decimated, req.output_format, wav_fp, locals().get("bin_fp"))
            samples_written += len(decimated)

            n_done += n_in
            if progress is not None and total > 0:
                progress(min(1.0, n_done / total))
    finally:
        if wav_fp is not None:
            wav_fp.close()
        else:
            bin_fp.close()

    if req.write_sigmf and req.output_format != "wav":
        sigmf_io.write_sigmf_meta(
            out_path.with_suffix(out_path.suffix + ".sigmf-meta"),
            sample_rate=eff_fs_out,
            center_freq=req.center_freq,
            datatype="cf32_le" if req.output_format == "cf32" else "ci16_le",
            description=f"Extracted from {recording.files[0].name}; label='{req.label}'",
            num_samples=samples_written,
        )

    return out_path


def _write_block(samples: np.ndarray, fmt: OutputFormat, wav_fp, bin_fp) -> None:
    if fmt == "cf32":
        out = np.empty(len(samples) * 2, dtype=np.float32)
        out[0::2] = samples.real.astype(np.float32)
        out[1::2] = samples.imag.astype(np.float32)
        bin_fp.write(out.tobytes())
    elif fmt == "cs16":
        scale = 32767.0
        m = max(1.0, float(np.max(np.abs(samples))) if len(samples) else 1.0)
        # Hard-clip rather than rescale per block so bit-depth is consistent.
        i = np.clip(samples.real * scale, -32768, 32767).astype(np.int16)
        q = np.clip(samples.imag * scale, -32768, 32767).astype(np.int16)
        inter = np.empty(len(samples) * 2, dtype=np.int16)
        inter[0::2] = i
        inter[1::2] = q
        bin_fp.write(inter.tobytes())
    else:  # wav stereo PCM 16-bit
        i = np.clip(samples.real * 32767, -32768, 32767).astype(np.int16)
        q = np.clip(samples.imag * 32767, -32768, 32767).astype(np.int16)
        inter = np.empty(len(samples) * 2, dtype=np.int16)
        inter[0::2] = i
        inter[1::2] = q
        wav_fp.writeframes(inter.tobytes())


# ---------------------------------------------------------------------------
# Post-extraction analysis helpers
# ---------------------------------------------------------------------------

@dataclass
class ChannelStats:
    snr_db: float
    bw_hz: float
    peak_offset_hz: float
    modulation_guess: str


def analyze_channel(samples: np.ndarray, fs: float) -> ChannelStats:
    """Quick measurements on an extracted narrowband channel."""
    if len(samples) < 256:
        return ChannelStats(0.0, 0.0, 0.0, "unknown")

    # Power spectrum
    N = min(len(samples), 8192)
    win = np.hanning(N).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft(samples[:N] * win, n=N))
    psd = 20.0 * np.log10(np.abs(spec) + 1e-12)
    bins = np.arange(N) - N // 2

    peak_bin = int(np.argmax(psd))
    peak_db = float(psd[peak_bin])
    noise_db = float(np.percentile(psd, 20.0))
    snr = peak_db - noise_db

    fs_per_bin = fs / N
    target = peak_db - 6.0
    lo = peak_bin
    hi = peak_bin
    while lo > 0 and psd[lo - 1] >= target:
        lo -= 1
    while hi < N - 1 and psd[hi + 1] >= target:
        hi += 1
    bw = (hi - lo + 1) * fs_per_bin
    offset = (peak_bin - N // 2) * fs_per_bin

    # Modulation guess heuristics
    env = np.abs(samples)
    env_var = np.std(env) / (np.mean(env) + 1e-9)
    inst_phase = np.unwrap(np.angle(samples))
    inst_freq = np.diff(inst_phase) * fs / (2 * np.pi)
    freq_var = np.std(inst_freq) / (fs + 1e-9)

    # Histogram-based bimodality test for FSK
    hist, _ = np.histogram(inst_freq, bins=64)
    hist = hist / max(hist.max(), 1)
    peaks = (hist[1:-1] > 0.5) & (hist[1:-1] >= hist[:-2]) & (hist[1:-1] >= hist[2:])
    n_peaks = int(peaks.sum())

    if env_var > 0.5 and freq_var < 0.005:
        guess = "AM"
    elif env_var < 0.2 and n_peaks >= 2:
        guess = "FSK"
    elif env_var < 0.2 and freq_var > 0.01:
        guess = "FM"
    elif env_var < 0.2:
        guess = "PSK/PM"
    else:
        guess = "unknown"

    return ChannelStats(snr_db=snr, bw_hz=bw, peak_offset_hz=offset,
                        modulation_guess=guess)
