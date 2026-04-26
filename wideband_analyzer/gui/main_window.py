"""Main window: brings the waterfall, PSD, extraction panel, and folder
session tree together with toolbar/menu/status bar."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from ..core.fft_engine import WaterfallParams, compute_waterfall
from ..core.iq_loader import IQRecording, detect_format, load_file, load_split
from ..core.signal_detector import detect_signals
from ..utils.freq_utils import format_duration, format_hz, format_size

from .extraction_panel import ExtractionPanel
from .file_tree import FolderSessionTreeView
from .psd_widget import PSDWidget
from .settings_dialog import AppSettings, SettingsDialog
from .waterfall_widget import COLORMAPS, WaterfallWidget


class WaterfallWorker(QtCore.QObject):
    sigPreview = QtCore.pyqtSignal(object)   # Waterfall (low-res preview)
    sigDone = QtCore.pyqtSignal(object)       # Waterfall (full)
    sigProgress = QtCore.pyqtSignal(float)
    sigError = QtCore.pyqtSignal(str)

    def __init__(self, recording: IQRecording, params: WaterfallParams):
        super().__init__()
        self.recording = recording
        self.params = params
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            preview = compute_waterfall(
                self.recording, self.params,
                progress=None, cancel_event=self._cancel,
                max_rows=400,
            )
            self.sigPreview.emit(preview)

            full = compute_waterfall(
                self.recording, self.params,
                progress=lambda f: self.sigProgress.emit(f),
                cancel_event=self._cancel,
            )
            self.sigDone.emit(full)
        except Exception as exc:
            self.sigError.emit(str(exc))


class MetadataDialog(QtWidgets.QDialog):
    """Asks the user to confirm dtype + sample rate + center freq when they
    cannot be inferred."""

    def __init__(self, meta, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Confirm IQ parameters")
        self.meta = meta
        layout = QtWidgets.QFormLayout(self)

        self.dtype_combo = QtWidgets.QComboBox()
        self.dtype_combo.addItems(["uint8", "int8", "int16", "float32", "float64"])
        self.dtype_combo.setCurrentText(meta.dtype)
        layout.addRow("Data type:", self.dtype_combo)

        self.sr_spin = QtWidgets.QDoubleSpinBox()
        self.sr_spin.setDecimals(0)
        self.sr_spin.setRange(1.0, 500e6)
        self.sr_spin.setSingleStep(1000.0)
        self.sr_spin.setValue(max(1.0, meta.sample_rate or 2_400_000.0))
        layout.addRow("Sample rate (Hz):", self.sr_spin)

        self.cf_spin = QtWidgets.QDoubleSpinBox()
        self.cf_spin.setDecimals(0)
        self.cf_spin.setRange(0.0, 30e9)
        self.cf_spin.setSingleStep(1000.0)
        self.cf_spin.setValue(meta.center_freq or 0.0)
        layout.addRow("Center freq (Hz):", self.cf_spin)

        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        layout.addRow(bb)

    def apply(self) -> None:
        self.meta.dtype = self.dtype_combo.currentText()
        self.meta.sample_rate = float(self.sr_spin.value())
        self.meta.center_freq = float(self.cf_spin.value())


# ---------------------------------------------------------------------------

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: AppSettings):
        super().__init__()
        self.settings = settings
        self.recording: Optional[IQRecording] = None
        self.waterfall = None
        self._wf_thread: Optional[QtCore.QThread] = None
        self._wf_worker: Optional[WaterfallWorker] = None

        self.setWindowTitle("WidebandIQ Analyzer")
        self.resize(1400, 900)
        self.setAcceptDrops(True)

        self._build_menus()
        self._build_toolbar()
        self._build_central()
        self._build_status_bar()

        self.apply_theme(self.settings.display.theme)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------

    def _build_menus(self) -> None:
        m_file = self.menuBar().addMenu("&File")
        m_file.addAction("Open File…", self.action_open_file)
        m_file.addAction("Open Folder…", self.action_open_folder)
        m_file.addSeparator()
        m_file.addAction("Settings…", self.action_settings)
        m_file.addSeparator()
        m_file.addAction("Exit", self.close)

        m_view = self.menuBar().addMenu("&View")
        m_view.addAction("Auto-scale dB range", self.action_autoscale)
        m_view.addAction("Zoom in", lambda: self.waterfall_widget.zoom_factor(1.5))
        m_view.addAction("Zoom out", lambda: self.waterfall_widget.zoom_factor(1 / 1.5))

        m_signals = self.menuBar().addMenu("&Signals")
        m_signals.addAction("Re-run detection", self.action_run_detection)
        m_signals.addAction("Extract all selected", self.extraction_panel_extract)

        m_help = self.menuBar().addMenu("&Help")
        m_help.addAction("Keyboard shortcuts", self.show_shortcuts)
        m_help.addAction("About", self.show_about)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Main")
        tb.setIconSize(QtCore.QSize(20, 20))

        a_open = tb.addAction("Open File")
        a_open.triggered.connect(self.action_open_file)
        a_folder = tb.addAction("Open Folder")
        a_folder.triggered.connect(self.action_open_folder)
        tb.addSeparator()

        a_settings = tb.addAction("Settings")
        a_settings.triggered.connect(self.action_settings)
        a_export = tb.addAction("Export")
        a_export.triggered.connect(self.action_export_image)
        tb.addSeparator()

        tb.addAction("Zoom In ▲", lambda: self.waterfall_widget.zoom_factor(1.5))
        tb.addAction("Zoom Out ▼", lambda: self.waterfall_widget.zoom_factor(1 / 1.5))

        tb.addWidget(QtWidgets.QLabel(" Zoom: "))
        self.zoom_combo = QtWidgets.QComboBox()
        for z in (1, 2, 4, 8, 16, 32):
            self.zoom_combo.addItem(f"{z}x", z)
        self.zoom_combo.currentIndexChanged.connect(self._on_zoom_combo)
        tb.addWidget(self.zoom_combo)

        tb.addWidget(QtWidgets.QLabel(" FFT: "))
        self.fft_combo = QtWidgets.QComboBox()
        for n in (512, 1024, 2048, 4096, 8192, 16384):
            self.fft_combo.addItem(str(n), n)
        self.fft_combo.setCurrentText(str(self.settings.fft.fft_size))
        self.fft_combo.currentIndexChanged.connect(self._on_fft_changed)
        tb.addWidget(self.fft_combo)

        tb.addWidget(QtWidgets.QLabel(" Colormap: "))
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(COLORMAPS)
        self.cmap_combo.setCurrentText(self.settings.display.colormap)
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        tb.addWidget(self.cmap_combo)

    def _build_central(self) -> None:
        # Two-column splitter: [folder tree] | [waterfall + side panels]
        outer = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.setCentralWidget(outer)

        self.folder_tree = FolderSessionTreeView()
        self.folder_tree.sigOpenRecording.connect(self.open_recording)
        outer.addWidget(self.folder_tree)

        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        outer.addWidget(right)

        self.waterfall_widget = WaterfallWidget()
        self.waterfall_widget.sigHover.connect(self._on_hover)
        self.waterfall_widget.sigSelectRow.connect(self._on_select_row)
        self.waterfall_widget.sigContextMenu.connect(self._on_context_menu)
        right.addWidget(self.waterfall_widget)

        bottom = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        right.addWidget(bottom)

        self.psd_widget = PSDWidget()
        bottom.addWidget(self.psd_widget)

        self.extraction_panel = ExtractionPanel()
        self.extraction_panel.sigSignalClicked.connect(self._zoom_to_signal)
        self.extraction_panel.sigAnalyzeFile.connect(self._open_analyzer)
        bottom.addWidget(self.extraction_panel)

        outer.setStretchFactor(0, 0)
        outer.setStretchFactor(1, 1)
        outer.setSizes([260, 1100])
        right.setSizes([600, 250])
        bottom.setSizes([550, 550])

    def _build_status_bar(self) -> None:
        self.status = self.statusBar()
        self.lbl_file = QtWidgets.QLabel("(no file)")
        self.lbl_meta = QtWidgets.QLabel("")
        self.lbl_pos = QtWidgets.QLabel("")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.status.addWidget(self.lbl_file, 2)
        self.status.addWidget(self.lbl_meta, 2)
        self.status.addPermanentWidget(self.lbl_pos)
        self.status.addPermanentWidget(self.progress)

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------

    def action_open_file(self) -> None:
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open IQ file", "",
            "IQ files (*.bin *.raw *.iq *.dat *.cf32 *.fc32 *.cf64 *.cs16 "
            "*.cs8 *.cu8 *.wav *.sigmf-data);;All files (*)",
        )
        if not f:
            return
        self.open_path(Path(f))

    def action_open_folder(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open folder")
        if not d:
            return
        n = self.folder_tree.load_folder(Path(d))
        self.lbl_file.setText(f"Folder: {d}  ({n} sessions)")

    def action_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            self.apply_theme(self.settings.display.theme)
            self.waterfall_widget.set_colormap(self.settings.display.colormap)
            self.waterfall_widget.set_db_range(
                self.settings.display.db_min, self.settings.display.db_max)
            self.fft_combo.setCurrentText(str(self.settings.fft.fft_size))
            self.cmap_combo.setCurrentText(self.settings.display.colormap)

    def action_autoscale(self) -> None:
        lo, hi = self.waterfall_widget.autoscale_db()
        self.settings.display.db_min = lo
        self.settings.display.db_max = hi
        self.status.showMessage(f"Auto-scaled dB range: [{lo:.1f}, {hi:.1f}]", 4000)

    def action_run_detection(self) -> None:
        if self.waterfall is None:
            return
        sigs = detect_signals(
            self.waterfall,
            threshold_db=self.settings.detection.threshold_db,
            min_bw_hz=self.settings.detection.min_bw_hz,
            min_duration_ms=self.settings.detection.min_duration_ms,
        )
        self.extraction_panel.set_signals(sigs)
        overlays = []
        palette = ["#ff5050", "#50c0ff", "#80ff80", "#ffaa00", "#cc88ff"]
        for i, s in enumerate(sigs):
            f_lo = self.waterfall.center_freq + (
                s.bin_lo - self.waterfall.n_bins // 2
            ) * self.waterfall.sample_rate / self.waterfall.n_bins
            f_hi = self.waterfall.center_freq + (
                s.bin_hi - self.waterfall.n_bins // 2
            ) * self.waterfall.sample_rate / self.waterfall.n_bins
            overlays.append((f_lo, f_hi, palette[i % len(palette)]))
        self.waterfall_widget.set_detection_overlays(overlays)
        self.status.showMessage(f"Detected {len(sigs)} signals", 4000)

    def extraction_panel_extract(self) -> None:
        self.extraction_panel.extract_selected()

    def action_export_image(self) -> None:
        if self.waterfall is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export waterfall image", "waterfall.png",
            "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        pix = self.waterfall_widget.plot.grab()
        pix.save(path)

    def show_shortcuts(self) -> None:
        QtWidgets.QMessageBox.information(
            self, "Keyboard shortcuts",
            "Open file:        Ctrl+O\n"
            "Open folder:      Ctrl+Shift+O\n"
            "Settings:         Ctrl+,\n"
            "Zoom in / out:    + / -\n"
            "Auto-scale dB:    Ctrl+A\n"
            "Re-run detection: Ctrl+D\n"
            "Extract selected: Ctrl+E\n"
            "Pan:              middle-click drag\n"
            "Rubber-band zoom: Ctrl + drag\n"
            "Marker:           double-click\n"
            "Multi-row PSD:    Shift + click\n"
        )

    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self, "About WidebandIQ Analyzer",
            "WidebandIQ Analyzer v1.0\n"
            "A wideband IQ recording analysis platform\n"
            "(Python + PyQt6 + PyQtGraph + SciPy)",
        )

    # ------------------------------------------------------------------
    # drag-and-drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, ev: QtGui.QDragEnterEvent) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev: QtGui.QDropEvent) -> None:
        urls = ev.mimeData().urls()
        if not urls:
            return
        paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        if not paths:
            return
        if len(paths) == 1 and paths[0].is_dir():
            n = self.folder_tree.load_folder(paths[0])
            self.lbl_file.setText(f"Folder: {paths[0]}  ({n} sessions)")
        elif len(paths) == 1:
            self.open_path(paths[0])
        else:
            # multi-file -> treat as split group
            self.open_recording(load_split(paths))

    # ------------------------------------------------------------------
    # file open
    # ------------------------------------------------------------------

    def open_path(self, path: Path) -> None:
        if path.is_dir():
            self.folder_tree.load_folder(path)
            return
        rec = load_file(path)
        if not rec.meta.sample_rate or not rec.meta.center_freq:
            dlg = MetadataDialog(rec.meta, self)
            if not dlg.exec():
                return
            dlg.apply()
            rec = load_file(path, meta_override=rec.meta)
        self.open_recording(rec)

    def open_recording(self, rec: IQRecording) -> None:
        self.recording = rec
        self.extraction_panel.set_recording(rec)
        self.lbl_file.setText(rec.label)
        self.lbl_meta.setText(
            f"fs={format_hz(rec.meta.sample_rate)}  "
            f"fc={format_hz(rec.meta.center_freq)}  "
            f"dur={format_duration(rec.duration_s)}  "
            f"size={format_size(rec.total_bytes)}"
        )
        self._start_waterfall_compute()

    # ------------------------------------------------------------------
    # waterfall computation
    # ------------------------------------------------------------------

    def _start_waterfall_compute(self) -> None:
        if self.recording is None:
            return
        if self._wf_thread is not None and self._wf_thread.isRunning():
            if self._wf_worker is not None:
                self._wf_worker.cancel()
            self._wf_thread.quit()
            self._wf_thread.wait(500)

        params = WaterfallParams(
            fft_size=self.settings.fft.fft_size,
            overlap=self.settings.fft.overlap,
            window=self.settings.fft.window,
            use_pyfftw=self.settings.perf.use_pyfftw,
            cache_size_mb=self.settings.fft.cache_size_mb,
        )
        self.progress.setVisible(True)
        self.progress.setValue(0)

        self._wf_worker = WaterfallWorker(self.recording, params)
        self._wf_thread = QtCore.QThread(self)
        self._wf_worker.moveToThread(self._wf_thread)
        self._wf_thread.started.connect(self._wf_worker.run)

        self._wf_worker.sigPreview.connect(self._on_preview)
        self._wf_worker.sigDone.connect(self._on_waterfall_done)
        self._wf_worker.sigProgress.connect(
            lambda f: self.progress.setValue(int(f * 100)))
        self._wf_worker.sigError.connect(self._on_waterfall_error)
        self._wf_worker.sigDone.connect(lambda *_: self._wf_thread.quit())
        self._wf_worker.sigError.connect(lambda *_: self._wf_thread.quit())

        self._wf_thread.start()

    def _on_preview(self, wf) -> None:
        self.waterfall = wf
        self.waterfall_widget.set_waterfall(wf)
        self.psd_widget.set_waterfall(wf)
        self.waterfall_widget.set_colormap(self.settings.display.colormap)
        self.waterfall_widget.autoscale_db()

    def _on_waterfall_done(self, wf) -> None:
        self.progress.setVisible(False)
        self.waterfall = wf
        self.waterfall_widget.set_waterfall(wf)
        self.psd_widget.set_waterfall(wf)
        self.waterfall_widget.set_colormap(self.settings.display.colormap)
        self.waterfall_widget.autoscale_db()
        if self.settings.detection.auto_detect:
            self.action_run_detection()

    def _on_waterfall_error(self, msg: str) -> None:
        self.progress.setVisible(False)
        QtWidgets.QMessageBox.critical(self, "Waterfall computation failed", msg)

    # ------------------------------------------------------------------
    # interactions
    # ------------------------------------------------------------------

    def _on_hover(self, freq_hz: float, time_s: float, dbfs: float) -> None:
        self.lbl_pos.setText(
            f"f={format_hz(freq_hz)}  t={time_s:.3f} s  P={dbfs:.1f} dBFS"
        )

    def _on_select_row(self, row: int) -> None:
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        multi = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
        self.psd_widget.show_row(row, multi=multi)

    def _on_context_menu(self, freq_hz: float, time_s: float) -> None:
        menu = QtWidgets.QMenu(self)
        menu.addAction("Zoom to selection",
                       lambda: self.waterfall_widget.zoom_factor(2.0))
        menu.addAction("Extract signal here",
                       lambda: self._extract_at(freq_hz))
        menu.addAction(f"Copy {format_hz(freq_hz)} to clipboard",
                       lambda: QtWidgets.QApplication.clipboard().setText(f"{freq_hz:.0f}"))
        menu.exec(QtGui.QCursor.pos())

    def _extract_at(self, freq_hz: float) -> None:
        if self.recording is None:
            return
        from ..core.signal_detector import DetectedSignal
        from ..utils.freq_utils import nice_rate
        sig = DetectedSignal(
            index=len(self.extraction_panel.signals_),
            center_freq=freq_hz, bw_6db=10_000.0, bw_20db=30_000.0,
            peak_dbfs=0.0, duty_cycle=1.0,
            bin_lo=0, bin_hi=0, suggested_fs_out=nice_rate(50_000.0),
        )
        self.extraction_panel.set_signals(self.extraction_panel.signals_ + [sig])

    def _zoom_to_signal(self, sig) -> None:
        if self.waterfall is None:
            return
        bw = max(sig.bw_6db * 4, 5_000)
        f_lo = sig.center_freq - bw / 2
        f_hi = sig.center_freq + bw / 2
        self.waterfall_widget.zoom_to(f_lo, f_hi, 0, self.waterfall.duration_s)

    def _open_analyzer(self, path: str) -> None:
        from .analyzer_window import AnalyzerWindow
        win = AnalyzerWindow(Path(path), parent=self)
        win.show()

    def _on_zoom_combo(self) -> None:
        if self.waterfall is None:
            return
        z = self.zoom_combo.currentData()
        wf = self.waterfall
        bw = wf.sample_rate / z
        dur = wf.duration_s / z
        f_lo = wf.center_freq - bw / 2
        f_hi = wf.center_freq + bw / 2
        self.waterfall_widget.zoom_to(f_lo, f_hi, 0, dur)

    def _on_fft_changed(self) -> None:
        self.settings.fft.fft_size = int(self.fft_combo.currentData())
        if self.recording is not None:
            self._start_waterfall_compute()

    def _on_cmap_changed(self, name: str) -> None:
        self.settings.display.colormap = name
        self.waterfall_widget.set_colormap(name)

    # ------------------------------------------------------------------
    # theme
    # ------------------------------------------------------------------

    def apply_theme(self, theme: str) -> None:
        if theme == "dark":
            self.setStyleSheet(
                "QMainWindow, QWidget { background-color: #1e1e1e; color: #ddd; }"
                "QToolBar { background: #2a2a2a; border: 0; }"
                "QStatusBar { background: #181818; }"
                "QHeaderView::section { background: #2a2a2a; color: #ccc; }"
                "QTableWidget { background: #181818; gridline-color: #333; }"
                "QTreeWidget { background: #181818; }"
                "QPushButton { background: #2e2e2e; padding: 4px 10px; }"
                "QPushButton:hover { background: #3a3a3a; }"
            )
        else:
            self.setStyleSheet("")
