"""Post-extraction sub-window: narrowband waterfall + AM/FM demod preview
+ measurements (SNR, BW, modulation guess)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from ..core.extractor import analyze_channel
from ..core.fft_engine import WaterfallParams, compute_waterfall
from ..core.iq_loader import IQRecording, load_file
from ..utils import sigmf_io
from ..utils.freq_utils import format_hz

try:
    import sounddevice as _sd  # type: ignore
    _HAVE_SD = True
except Exception:  # pragma: no cover
    _HAVE_SD = False


class AnalyzerWindow(QtWidgets.QMainWindow):
    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Analyze — {path.name}")
        self.resize(1000, 720)
        self.path = path
        self.recording = self._load(path)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        info = QtWidgets.QLabel(
            f"<b>{path.name}</b>  "
            f"fs={format_hz(self.recording.meta.sample_rate)}  "
            f"fc={format_hz(self.recording.meta.center_freq)}  "
            f"dur={self.recording.duration_s:.2f}s"
        )
        layout.addWidget(info)

        self.wf_plot = pg.PlotWidget()
        self.wf_plot.setBackground("#101010")
        self.wf_plot.setLabel("bottom", "Frequency", units="Hz")
        self.wf_plot.setLabel("left", "Time", units="s")
        layout.addWidget(self.wf_plot, 2)
        self._wf_image = pg.ImageItem(axisOrder="row-major")
        self.wf_plot.addItem(self._wf_image)

        self.measurement_box = QtWidgets.QPlainTextEdit()
        self.measurement_box.setReadOnly(True)
        self.measurement_box.setMaximumHeight(160)
        layout.addWidget(self.measurement_box, 1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_am = QtWidgets.QPushButton("Play AM")
        btn_am.clicked.connect(lambda: self._play_demod("AM"))
        btn_row.addWidget(btn_am)
        btn_fm = QtWidgets.QPushButton("Play FM")
        btn_fm.clicked.connect(lambda: self._play_demod("FM"))
        btn_row.addWidget(btn_fm)
        btn_export_csv = QtWidgets.QPushButton("Export CSV")
        btn_export_csv.clicked.connect(lambda: self._export("csv"))
        btn_row.addWidget(btn_export_csv)
        btn_export_json = QtWidgets.QPushButton("Export JSON")
        btn_export_json.clicked.connect(lambda: self._export("json"))
        btn_row.addWidget(btn_export_json)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self._render()

    # ------------------------------------------------------------------

    def _load(self, path: Path) -> IQRecording:
        rec = load_file(path)
        # If there's a sigmf-meta sidecar, use its sample_rate/center_freq.
        meta_path = path.with_suffix(path.suffix + ".sigmf-meta")
        if meta_path.exists():
            try:
                sm = sigmf_io.read_sigmf(meta_path)
                if sm.sample_rate:
                    rec.meta.sample_rate = float(sm.sample_rate)
                if sm.center_freq:
                    rec.meta.center_freq = float(sm.center_freq)
            except Exception:
                pass
        return rec

    def _render(self) -> None:
        params = WaterfallParams(fft_size=1024, overlap=0.5, window="hann")
        wf = compute_waterfall(self.recording, params, max_rows=400)
        self._wf_image.setImage(wf.data, autoLevels=True)
        f0 = wf.center_freq - wf.sample_rate / 2.0
        self._wf_image.setRect(
            QtCore.QRectF(f0, 0, wf.sample_rate, max(wf.duration_s, 1e-3))
        )
        self._stats = self._measure()
        self.measurement_box.setPlainText(self._stats_text(self._stats))

    def _measure(self) -> dict:
        # take up to 1M samples for analysis
        n = min(self.recording.total_samples, 1_000_000)
        samples = self.recording.read(0, n)
        s = analyze_channel(samples, self.recording.meta.sample_rate)
        return {
            "snr_db": s.snr_db,
            "bw_hz": s.bw_hz,
            "peak_offset_hz": s.peak_offset_hz,
            "modulation_guess": s.modulation_guess,
            "samples_analyzed": int(n),
            "sample_rate": float(self.recording.meta.sample_rate),
            "center_freq": float(self.recording.meta.center_freq),
        }

    def _stats_text(self, s: dict) -> str:
        return (
            f"SNR             : {s['snr_db']:.1f} dB\n"
            f"Occupied BW     : {format_hz(s['bw_hz'])}\n"
            f"Peak freq offset: {format_hz(s['peak_offset_hz'])}\n"
            f"Modulation guess: {s['modulation_guess']}\n"
            f"Samples analyzed: {s['samples_analyzed']}\n"
        )

    def _play_demod(self, mode: str) -> None:
        if not _HAVE_SD:
            QtWidgets.QMessageBox.information(
                self, "Audio not available",
                "Install 'sounddevice' to enable audio playback.")
            return
        n = min(self.recording.total_samples, 5 * int(self.recording.meta.sample_rate))
        x = self.recording.read(0, n)
        if mode == "AM":
            audio = np.abs(x).astype(np.float32)
        else:
            ph = np.unwrap(np.angle(x))
            audio = np.diff(ph).astype(np.float32)
        # Decimate to ~48k for playback
        target = 48_000
        decim = max(1, int(self.recording.meta.sample_rate // target))
        audio = audio[::decim]
        audio /= max(1e-9, float(np.max(np.abs(audio))))
        try:
            _sd.play(audio, samplerate=int(self.recording.meta.sample_rate / decim))
        except Exception as exc:  # pragma: no cover
            QtWidgets.QMessageBox.warning(self, "Playback failed", str(exc))

    def _export(self, kind: str) -> None:
        ext = "csv" if kind == "csv" else "json"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {kind.upper()}",
            str(self.path.with_suffix(f".{ext}")),
            f"{kind.upper()} (*.{ext})",
        )
        if not path:
            return
        if kind == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self._stats, f, indent=2)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write("metric,value\n")
                for k, v in self._stats.items():
                    f.write(f"{k},{v}\n")
