"""PSD slice display: shows the FFT spectrum for one or more selected
waterfall rows, with auto peak labels."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets
from scipy import signal as scisig

from ..core.fft_engine import Waterfall


class PSDWidget(QtWidgets.QWidget):
    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.waterfall: Waterfall | None = None
        self._rows: list[int] = []
        self._curves: list[pg.PlotDataItem] = []
        self._labels: list[pg.TextItem] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#101010")
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "Power", units="dBFS")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.plot, 1)

    def set_waterfall(self, wf: Waterfall) -> None:
        self.waterfall = wf
        self._rows.clear()
        self._clear_curves()

    def show_row(self, row: int, *, multi: bool = False) -> None:
        if self.waterfall is None or self.waterfall.n_rows == 0:
            return
        if not multi:
            self._rows.clear()
            self._clear_curves()
        if 0 <= row < self.waterfall.n_rows and row not in self._rows:
            self._rows.append(row)
        self._redraw()

    # ------------------------------------------------------------------

    def _clear_curves(self) -> None:
        for c in self._curves:
            self.plot.removeItem(c)
        for l in self._labels:
            self.plot.removeItem(l)
        self._curves.clear()
        self._labels.clear()

    def _redraw(self) -> None:
        wf = self.waterfall
        if wf is None:
            return
        self._clear_curves()
        f = wf.freq_axis
        for i, row in enumerate(self._rows):
            psd = wf.data[row]
            color = pg.intColor(i, hues=8)
            curve = self.plot.plot(f, psd, pen=pg.mkPen(color, width=1))
            self._curves.append(curve)

            if i == len(self._rows) - 1:
                self._annotate_peaks(f, psd)

    def _annotate_peaks(self, f: np.ndarray, psd: np.ndarray) -> None:
        if len(psd) < 32:
            return
        height = float(np.percentile(psd, 60.0)) + 6.0
        peaks, _ = scisig.find_peaks(psd, height=height, distance=max(1, len(psd) // 64))
        # show top-8 peaks
        peaks = peaks[np.argsort(-psd[peaks])][:8]
        for p in peaks:
            label = pg.TextItem(
                text=f"{f[p] / 1e6:.4f} MHz\n{psd[p]:.1f} dBFS",
                color="#ffffff", anchor=(0.5, 1.0),
            )
            label.setPos(float(f[p]), float(psd[p]))
            self.plot.addItem(label)
            self._labels.append(label)
