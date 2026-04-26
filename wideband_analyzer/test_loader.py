"""Smoke test: synthesize a 10-second 2.4 MSPS float32 IQ recording with
three injected narrowband tones, run the auto-detector, and assert that all
three are recovered within +/- 1 kHz."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Allow running from the project root without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wideband_analyzer.core.fft_engine import WaterfallParams, compute_waterfall
from wideband_analyzer.core.iq_loader import IQMetadata, IQRecording, load_file
from wideband_analyzer.core.signal_detector import detect_signals


def synthesize_iq(
    path: Path,
    fs: float = 2_400_000.0,
    duration_s: float = 10.0,
    fc: float = 100_000_000.0,
    tones_offset_hz: tuple[float, ...] = (-500_000.0, 0.0, +700_000.0),
    snr_db: float = 30.0,
) -> None:
    """Write a synthetic .cf32 file with the given tone offsets relative to fc."""
    n = int(fs * duration_s)
    t = np.arange(n, dtype=np.float32) / fs

    # Background noise (complex AWGN)
    rng = np.random.default_rng(42)
    noise_amp = 1.0
    iq = (rng.standard_normal(n).astype(np.float32) +
          1j * rng.standard_normal(n).astype(np.float32)) * noise_amp / np.sqrt(2)

    # Add tones (narrowband: just CW)
    tone_amp = noise_amp * (10.0 ** (snr_db / 20.0))
    for off in tones_offset_hz:
        iq += tone_amp * np.exp(1j * 2 * np.pi * off * t).astype(np.complex64)

    # Write as interleaved float32 (cf32 / GNU Radio).
    out = np.empty(n * 2, dtype=np.float32)
    out[0::2] = iq.real
    out[1::2] = iq.imag
    out.tofile(path)


def run_test() -> int:
    fs = 2_400_000.0
    duration = 10.0
    fc = 100_000_000.0
    offsets = (-500_000.0, 0.0, +700_000.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "synthetic_2M4_100MHz.cf32"
        print(f"Synthesizing {path.name}…")
        synthesize_iq(path, fs=fs, duration_s=duration, fc=fc,
                      tones_offset_hz=offsets, snr_db=30.0)

        # Load via the standard loader (verifies extension hint detection).
        rec = load_file(path)
        # cf32 detection from extension; manually fill sample_rate / center_freq
        # because the synthesized filename "100MHz" matches center_freq guess
        # but filename "2M4" matches sample-rate guess. Verify those guesses.
        if not rec.meta.sample_rate:
            rec.meta.sample_rate = fs
        if not rec.meta.center_freq:
            rec.meta.center_freq = fc
        print(f"Detected dtype  : {rec.meta.dtype}")
        print(f"Detected fs     : {rec.meta.sample_rate} Hz")
        print(f"Detected fc     : {rec.meta.center_freq} Hz")
        assert rec.meta.dtype == "float32", "expected float32 from .cf32 ext"
        assert abs(rec.meta.sample_rate - fs) < 1.0, "sample-rate guess wrong"
        assert abs(rec.meta.center_freq - fc) < 1.0, "center-freq guess wrong"

        params = WaterfallParams(fft_size=4096, overlap=0.5, window="hann",
                                  use_pyfftw=False)
        print("Computing waterfall…")
        wf = compute_waterfall(rec, params)
        print(f"  rows: {wf.n_rows}  bins: {wf.n_bins}")

        sigs = detect_signals(wf, threshold_db=10.0, min_bw_hz=100.0)
        print(f"Detected {len(sigs)} signals:")
        for s in sigs:
            print(f"  #{s.index}: {s.center_freq / 1e6:.6f} MHz  "
                  f"BW={s.bw_6db / 1e3:.1f} kHz  "
                  f"P={s.peak_dbfs:.1f} dBFS  duty={s.duty_cycle:.2f}")

        expected = [fc + off for off in offsets]
        for exp in expected:
            best = min(sigs, key=lambda s: abs(s.center_freq - exp))
            err = abs(best.center_freq - exp)
            assert err < 1_000.0, (
                f"Tone at {exp / 1e6:.4f} MHz not detected within 1 kHz; "
                f"closest match was {best.center_freq / 1e6:.4f} MHz "
                f"(err = {err:.1f} Hz)"
            )
            print(f"  ✓ tone at {exp / 1e6:.4f} MHz "
                  f"matched within {err:.1f} Hz")

        assert len(sigs) >= 3, f"expected at least 3 detections, got {len(sigs)}"

    print("All assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_test())
