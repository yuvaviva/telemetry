"""Tabbed settings dialog backed by config.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from PyQt6 import QtCore, QtWidgets


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


@dataclass
class DisplaySettings:
    colormap: str = "viridis"
    db_min: float = -120.0
    db_max: float = 0.0
    theme: str = "dark"
    font_size: int = 10


@dataclass
class FFTSettings:
    fft_size: int = 4096
    window: str = "hann"
    overlap: float = 0.5
    cache_size_mb: int = 512


@dataclass
class DetectionSettings:
    auto_detect: bool = True
    threshold_db: float = 10.0
    min_duration_ms: float = 0.0
    min_bw_hz: float = 1_000.0


@dataclass
class ExtractionSettings:
    output_format: str = "cf32"
    output_dir: str = ""
    write_sigmf: bool = True
    overwrite: str = "Ask"  # Ask / Always / Never


@dataclass
class PerfSettings:
    fft_threads: int = 0
    use_pyfftw: bool = True
    use_cupy: bool = False


@dataclass
class AppSettings:
    display: DisplaySettings = field(default_factory=DisplaySettings)
    fft: FFTSettings = field(default_factory=FFTSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    extraction: ExtractionSettings = field(default_factory=ExtractionSettings)
    perf: PerfSettings = field(default_factory=PerfSettings)

    def to_dict(self) -> dict:
        return {k: asdict(v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "AppSettings":
        s = cls()
        for k, v in d.items():
            sub = getattr(s, k, None)
            if sub is None or not isinstance(v, dict):
                continue
            for kk, vv in v.items():
                if hasattr(sub, kk):
                    setattr(sub, kk, vv)
        return s

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppSettings":
        if not path.exists():
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        except Exception:
            return cls()

    def save(self, path: Path = CONFIG_PATH) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WidebandIQ Analyzer — Settings")
        self.settings = settings
        self.resize(520, 480)

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)

        self._build_display_tab()
        self._build_fft_tab()
        self._build_detection_tab()
        self._build_extraction_tab()
        self._build_perf_tab()

        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        layout.addWidget(bb)

    # ------------------------------------------------------------------

    def _form_tab(self) -> tuple[QtWidgets.QWidget, QtWidgets.QFormLayout]:
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.tabs.addTab(w, "")
        return w, f

    def _build_display_tab(self) -> None:
        w, f = self._form_tab()
        self.tabs.setTabText(self.tabs.indexOf(w), "Display")
        s = self.settings.display

        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(["viridis", "plasma", "inferno", "hot",
                                   "rainbow", "grayscale"])
        self.cmap_combo.setCurrentText(s.colormap)
        f.addRow("Colormap:", self.cmap_combo)

        self.db_min_spin = QtWidgets.QDoubleSpinBox()
        self.db_min_spin.setRange(-200.0, 0.0)
        self.db_min_spin.setValue(s.db_min)
        f.addRow("dB min:", self.db_min_spin)

        self.db_max_spin = QtWidgets.QDoubleSpinBox()
        self.db_max_spin.setRange(-200.0, 50.0)
        self.db_max_spin.setValue(s.db_max)
        f.addRow("dB max:", self.db_max_spin)

        self.theme_combo = QtWidgets.QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        self.theme_combo.setCurrentText(s.theme)
        f.addRow("Theme:", self.theme_combo)

        self.font_spin = QtWidgets.QSpinBox()
        self.font_spin.setRange(6, 24)
        self.font_spin.setValue(s.font_size)
        f.addRow("Font size:", self.font_spin)

    def _build_fft_tab(self) -> None:
        w, f = self._form_tab()
        self.tabs.setTabText(self.tabs.indexOf(w), "FFT")
        s = self.settings.fft

        self.fft_size_combo = QtWidgets.QComboBox()
        for n in (512, 1024, 2048, 4096, 8192, 16384):
            self.fft_size_combo.addItem(str(n), n)
        self.fft_size_combo.setCurrentText(str(s.fft_size))
        f.addRow("FFT size:", self.fft_size_combo)

        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.addItems(["hann", "blackmanharris", "hamming",
                                    "kaiser", "rectangular"])
        self.window_combo.setCurrentText(s.window)
        f.addRow("Window:", self.window_combo)

        self.overlap_combo = QtWidgets.QComboBox()
        for ov in (0.0, 0.25, 0.5, 0.75):
            self.overlap_combo.addItem(f"{int(ov * 100)}%", ov)
        for i in range(self.overlap_combo.count()):
            if abs(self.overlap_combo.itemData(i) - s.overlap) < 1e-3:
                self.overlap_combo.setCurrentIndex(i)
                break
        f.addRow("Overlap:", self.overlap_combo)

        self.cache_spin = QtWidgets.QSpinBox()
        self.cache_spin.setRange(64, 8192)
        self.cache_spin.setValue(s.cache_size_mb)
        f.addRow("Tile cache (MB):", self.cache_spin)

    def _build_detection_tab(self) -> None:
        w, f = self._form_tab()
        self.tabs.setTabText(self.tabs.indexOf(w), "Detection")
        s = self.settings.detection

        self.auto_chk = QtWidgets.QCheckBox("Auto-detect signals on load")
        self.auto_chk.setChecked(s.auto_detect)
        f.addRow(self.auto_chk)

        self.thr_spin = QtWidgets.QDoubleSpinBox()
        self.thr_spin.setRange(1.0, 60.0)
        self.thr_spin.setValue(s.threshold_db)
        f.addRow("Threshold (dB above floor):", self.thr_spin)

        self.min_dur_spin = QtWidgets.QDoubleSpinBox()
        self.min_dur_spin.setRange(0.0, 1e6)
        self.min_dur_spin.setValue(s.min_duration_ms)
        f.addRow("Min duration (ms):", self.min_dur_spin)

        self.min_bw_spin = QtWidgets.QDoubleSpinBox()
        self.min_bw_spin.setRange(1.0, 50_000_000.0)
        self.min_bw_spin.setValue(s.min_bw_hz)
        f.addRow("Min BW (Hz):", self.min_bw_spin)

    def _build_extraction_tab(self) -> None:
        w, f = self._form_tab()
        self.tabs.setTabText(self.tabs.indexOf(w), "Extraction")
        s = self.settings.extraction

        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItems(["cf32", "cs16", "wav"])
        self.fmt_combo.setCurrentText(s.output_format)
        f.addRow("Output format:", self.fmt_combo)

        self.outdir_edit = QtWidgets.QLineEdit(s.output_dir)
        outdir_btn = QtWidgets.QPushButton("…")
        outdir_btn.clicked.connect(self._pick_outdir)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.outdir_edit, 1)
        row.addWidget(outdir_btn)
        wrapper = QtWidgets.QWidget()
        wrapper.setLayout(row)
        f.addRow("Output dir:", wrapper)

        self.sigmf_chk = QtWidgets.QCheckBox("Write SigMF metadata sidecar")
        self.sigmf_chk.setChecked(s.write_sigmf)
        f.addRow(self.sigmf_chk)

        self.overwrite_combo = QtWidgets.QComboBox()
        self.overwrite_combo.addItems(["Ask", "Always", "Never"])
        self.overwrite_combo.setCurrentText(s.overwrite)
        f.addRow("Overwrite existing:", self.overwrite_combo)

    def _build_perf_tab(self) -> None:
        w, f = self._form_tab()
        self.tabs.setTabText(self.tabs.indexOf(w), "Performance")
        s = self.settings.perf

        self.threads_spin = QtWidgets.QSpinBox()
        self.threads_spin.setRange(0, 64)
        self.threads_spin.setValue(s.fft_threads)
        f.addRow("FFT background threads (0=auto):", self.threads_spin)

        self.pyfftw_chk = QtWidgets.QCheckBox("Use pyFFTW if available")
        self.pyfftw_chk.setChecked(s.use_pyfftw)
        f.addRow(self.pyfftw_chk)

        self.cupy_chk = QtWidgets.QCheckBox("GPU acceleration via CuPy if available")
        self.cupy_chk.setChecked(s.use_cupy)
        f.addRow(self.cupy_chk)

    def _pick_outdir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Output directory", self.outdir_edit.text() or str(Path.cwd()))
        if d:
            self.outdir_edit.setText(d)

    # ------------------------------------------------------------------

    def accept(self) -> None:
        s = self.settings
        s.display.colormap = self.cmap_combo.currentText()
        s.display.db_min = self.db_min_spin.value()
        s.display.db_max = self.db_max_spin.value()
        s.display.theme = self.theme_combo.currentText()
        s.display.font_size = self.font_spin.value()

        s.fft.fft_size = int(self.fft_size_combo.currentData())
        s.fft.window = self.window_combo.currentText()
        s.fft.overlap = float(self.overlap_combo.currentData())
        s.fft.cache_size_mb = self.cache_spin.value()

        s.detection.auto_detect = self.auto_chk.isChecked()
        s.detection.threshold_db = self.thr_spin.value()
        s.detection.min_duration_ms = self.min_dur_spin.value()
        s.detection.min_bw_hz = self.min_bw_spin.value()

        s.extraction.output_format = self.fmt_combo.currentText()
        s.extraction.output_dir = self.outdir_edit.text()
        s.extraction.write_sigmf = self.sigmf_chk.isChecked()
        s.extraction.overwrite = self.overwrite_combo.currentText()

        s.perf.fft_threads = self.threads_spin.value()
        s.perf.use_pyfftw = self.pyfftw_chk.isChecked()
        s.perf.use_cupy = self.cupy_chk.isChecked()

        s.save()
        super().accept()
