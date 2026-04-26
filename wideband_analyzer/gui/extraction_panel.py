"""Narrowband signal extraction panel."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from ..core.extractor import ExtractionRequest, extract
from ..core.signal_detector import DetectedSignal
from ..utils.freq_utils import format_hz, nice_rate


class ExtractionWorker(QtCore.QObject):
    """Runs an extraction in a worker thread, emitting progress."""
    sigProgress = QtCore.pyqtSignal(int, float)   # row index, fraction
    sigDone = QtCore.pyqtSignal(int, str)          # row, output path
    sigError = QtCore.pyqtSignal(int, str)

    def __init__(self, recording, requests: list[tuple[int, ExtractionRequest]]):
        super().__init__()
        self.recording = recording
        self.requests = requests
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @QtCore.pyqtSlot()
    def run(self) -> None:
        for row, req in self.requests:
            if self._cancel.is_set():
                break
            try:
                out = extract(
                    self.recording, req,
                    progress=lambda f, r=row: self.sigProgress.emit(r, f),
                    cancel_event=self._cancel,
                )
                self.sigDone.emit(row, str(out))
            except Exception as exc:  # pragma: no cover (ui side-effect)
                self.sigError.emit(row, str(exc))


class ExtractionPanel(QtWidgets.QWidget):
    sigSignalClicked = QtCore.pyqtSignal(object)   # DetectedSignal
    sigAnalyzeFile = QtCore.pyqtSignal(str)        # output path

    COLS = ("✓", "#", "Center (MHz)", "BW (kHz)", "Power (dBFS)",
            "Duty", "fs out", "Format", "Progress", "Status")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.recording = None
        self.signals_: list[DetectedSignal] = []
        self._workers: list[QtCore.QThread] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Header
        hdr = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("Detected signals")
        self.title.setStyleSheet("font-weight: bold;")
        hdr.addWidget(self.title)
        hdr.addStretch(1)
        self.format_box = QtWidgets.QComboBox()
        self.format_box.addItems(["cf32", "cs16", "wav"])
        hdr.addWidget(QtWidgets.QLabel("Format:"))
        hdr.addWidget(self.format_box)

        self.outdir_btn = QtWidgets.QPushButton("Output dir…")
        self.outdir_btn.clicked.connect(self._pick_outdir)
        hdr.addWidget(self.outdir_btn)
        layout.addLayout(hdr)

        # Table
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table, 1)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self.extract_btn = QtWidgets.QPushButton("Extract All Selected")
        self.extract_btn.clicked.connect(self.extract_selected)
        btn_row.addWidget(self.extract_btn)

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel_all)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.output_dir: Path = Path.cwd()

    # ------------------------------------------------------------------

    def set_recording(self, recording) -> None:
        self.recording = recording
        if recording is not None and recording.files:
            self.output_dir = recording.files[0].parent

    def set_signals(self, signals: List[DetectedSignal]) -> None:
        self.signals_ = signals
        self.table.setRowCount(len(signals))
        for i, s in enumerate(signals):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(chk.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            chk.setCheckState(QtCore.Qt.CheckState.Checked)
            self.table.setItem(i, 0, chk)
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(str(s.index)))
            cf_item = QtWidgets.QTableWidgetItem(f"{s.center_freq / 1e6:.4f}")
            cf_item.setFlags(cf_item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 2, cf_item)
            self.table.setItem(i, 3, QtWidgets.QTableWidgetItem(f"{s.bw_6db / 1e3:.2f}"))
            self.table.setItem(i, 4, QtWidgets.QTableWidgetItem(f"{s.peak_dbfs:.1f}"))
            self.table.setItem(i, 5, QtWidgets.QTableWidgetItem(f"{s.duty_cycle:.2f}"))
            fs_item = QtWidgets.QTableWidgetItem(str(s.suggested_fs_out))
            fs_item.setFlags(fs_item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 6, fs_item)

            fmt = QtWidgets.QComboBox()
            fmt.addItems(["cf32", "cs16", "wav"])
            self.table.setCellWidget(i, 7, fmt)

            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            self.table.setCellWidget(i, 8, bar)

            self.table.setItem(i, 9, QtWidgets.QTableWidgetItem(""))
        self.table.resizeColumnsToContents()

    # ------------------------------------------------------------------

    def _pick_outdir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Output directory", str(self.output_dir))
        if d:
            self.output_dir = Path(d)
            self.outdir_btn.setText(f"Output: {self.output_dir.name}")

    def _on_selection_changed(self) -> None:
        rows = {i.row() for i in self.table.selectedItems()}
        if not rows:
            return
        row = next(iter(rows))
        if 0 <= row < len(self.signals_):
            self.sigSignalClicked.emit(self.signals_[row])

    def _cancel_all(self) -> None:
        for thr in self._workers:
            wk = thr.findChild(ExtractionWorker)
            if wk is not None:
                wk.cancel()

    # ------------------------------------------------------------------

    def extract_selected(self) -> None:
        if self.recording is None:
            return
        requests: list[tuple[int, ExtractionRequest]] = []
        for row, sig in enumerate(self.signals_):
            chk = self.table.item(row, 0)
            if chk.checkState() != QtCore.Qt.CheckState.Checked:
                continue
            try:
                cf_mhz = float(self.table.item(row, 2).text())
                fs_out = int(float(self.table.item(row, 6).text()))
            except ValueError:
                continue
            fmt_widget = self.table.cellWidget(row, 7)
            fmt = fmt_widget.currentText() if fmt_widget else "cf32"
            req = ExtractionRequest(
                recording_meta=self.recording.meta,
                center_freq=cf_mhz * 1e6,
                fs_out=fs_out,
                output_format=fmt,
                output_path=self.output_dir,
                label=f"signal_{sig.index}",
            )
            requests.append((row, req))
        if not requests:
            return

        worker = ExtractionWorker(self.recording, requests)
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        worker.sigProgress.connect(self._on_progress)
        worker.sigDone.connect(self._on_done)
        worker.sigError.connect(self._on_error)

        worker.sigDone.connect(lambda *_: self._maybe_quit_thread(thread))
        worker.sigError.connect(lambda *_: self._maybe_quit_thread(thread))

        # keep refs
        self._workers.append(thread)
        worker.setObjectName("worker")
        worker.setParent(thread)
        thread.start()

    def _maybe_quit_thread(self, thread: QtCore.QThread) -> None:
        QtCore.QTimer.singleShot(50, thread.quit)

    def _on_progress(self, row: int, frac: float) -> None:
        bar = self.table.cellWidget(row, 8)
        if isinstance(bar, QtWidgets.QProgressBar):
            bar.setValue(int(frac * 100))

    def _on_done(self, row: int, path: str) -> None:
        item = QtWidgets.QTableWidgetItem("done")
        self.table.setItem(row, 9, item)
        bar = self.table.cellWidget(row, 8)
        if isinstance(bar, QtWidgets.QProgressBar):
            bar.setValue(100)
        # Replace status with [Analyze ▶] button
        btn = QtWidgets.QPushButton("Analyze ▶")
        btn.clicked.connect(lambda _, p=path: self.sigAnalyzeFile.emit(p))
        self.table.setCellWidget(row, 9, btn)

    def _on_error(self, row: int, msg: str) -> None:
        self.table.setItem(row, 9, QtWidgets.QTableWidgetItem(f"error: {msg}"))
