"""Folder-mode session tree: lists IQ recordings discovered in a folder."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PyQt6 import QtCore, QtGui, QtWidgets

from ..core.iq_loader import IQRecording, discover_folder
from ..utils.freq_utils import format_duration, format_hz, format_size


class FolderSessionTreeView(QtWidgets.QTreeWidget):
    sigOpenRecording = QtCore.pyqtSignal(object)  # IQRecording

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(
            ["Session", "Files", "Center", "Sample rate", "Duration", "Size"]
        )
        self.setRootIsDecorated(False)
        self.setAlternatingRowColors(True)
        self.itemDoubleClicked.connect(self._on_double_clicked)
        self._sessions: List[IQRecording] = []

    def load_folder(self, folder: Path) -> int:
        self.clear()
        self._sessions = discover_folder(folder)
        for r in self._sessions:
            item = QtWidgets.QTreeWidgetItem([
                r.label,
                str(len(r.files)),
                format_hz(r.meta.center_freq) if r.meta.center_freq else "?",
                format_hz(r.meta.sample_rate) if r.meta.sample_rate else "?",
                format_duration(r.duration_s) if r.duration_s else "?",
                format_size(r.total_bytes),
            ])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, r)
            self.addTopLevelItem(item)
        for col in range(self.columnCount()):
            self.resizeColumnToContents(col)
        return len(self._sessions)

    def _on_double_clicked(self, item: QtWidgets.QTreeWidgetItem, _col: int) -> None:
        rec = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if rec is not None:
            self.sigOpenRecording.emit(rec)
