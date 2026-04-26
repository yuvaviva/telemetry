"""High-performance waterfall display widget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from ..core.fft_engine import TileCache, TileKey, Waterfall
from ..utils.freq_utils import format_hz


COLORMAPS = ["viridis", "plasma", "inferno", "hot", "rainbow", "grayscale"]


def _matplotlib_lut(name: str, n: int = 256) -> np.ndarray:
    """Return a uint8 (n, 4) lookup table for a Matplotlib-style colormap.

    We avoid a hard matplotlib dependency at runtime by hand-rolling a few
    common ones; if matplotlib is installed, we use it for the rest.
    """
    if name == "grayscale":
        g = np.linspace(0, 255, n, dtype=np.uint8)
        return np.stack([g, g, g, np.full_like(g, 255)], axis=1)
    if name == "rainbow":
        # HSV ramp from blue->red
        h = np.linspace(2 / 3, 0, n)
        rgb = np.array([_hsv_to_rgb(hi, 1.0, 1.0) for hi in h])
        a = np.full((n, 1), 1.0)
        return (np.concatenate([rgb, a], axis=1) * 255).astype(np.uint8)
    try:
        import matplotlib.cm as cm  # type: ignore
        cmap = cm.get_cmap(name, n)
        rgba = (cmap(np.linspace(0, 1, n)) * 255).astype(np.uint8)
        return rgba
    except Exception:
        return _matplotlib_lut("grayscale", n)


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    return [
        (v, t, p), (q, v, p), (p, v, t),
        (p, q, v), (t, p, v), (v, p, q),
    ][i]


def render_tile(
    waterfall: Waterfall,
    x0: int, x1: int, y0: int, y1: int,
    width: int, height: int,
    cmap_lut: np.ndarray,
    db_min: float, db_max: float,
) -> np.ndarray:
    """Render a tile of the waterfall to RGBA.

    Returns ``(height, width, 4)`` uint8.
    """
    x0 = max(0, x0); x1 = min(waterfall.n_bins, x1)
    y0 = max(0, y0); y1 = min(waterfall.n_rows, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((height, width, 4), dtype=np.uint8)

    src = waterfall.data[y0:y1, x0:x1]

    # Scale dB to [0, 255] index
    span = max(1e-3, db_max - db_min)
    norm = np.clip((src - db_min) / span, 0.0, 1.0)
    idx = (norm * (cmap_lut.shape[0] - 1)).astype(np.uint16)
    rgba_full = cmap_lut[idx]  # (h_src, w_src, 4)

    # Bilinear-ish resample using PIL-free numpy nearest then linear blend.
    # For speed we use simple nearest-neighbor unless the tile is small.
    h_src, w_src = rgba_full.shape[:2]
    if w_src == 0 or h_src == 0:
        return np.zeros((height, width, 4), dtype=np.uint8)

    if width == w_src and height == h_src:
        return rgba_full

    # Build an integer index map (nearest interpolation; cheap & GPU-like).
    xs = (np.linspace(0, w_src - 1, width)).astype(np.int32)
    ys = (np.linspace(0, h_src - 1, height)).astype(np.int32)
    return rgba_full[np.ix_(ys, xs)]


# ---------------------------------------------------------------------------
# Marker model
# ---------------------------------------------------------------------------

@dataclass
class FreqMarker:
    freq_hz: float
    label: str = ""
    color: str = "#ffaa00"


# ---------------------------------------------------------------------------
# WaterfallWidget
# ---------------------------------------------------------------------------

class WaterfallWidget(QtWidgets.QWidget):
    """Pannable, multi-zoom waterfall on top of a PyQtGraph ImageItem."""

    sigHover = QtCore.pyqtSignal(float, float, float)  # freq_hz, time_s, dbfs
    sigSelectRow = QtCore.pyqtSignal(int)              # row index for PSD slice
    sigContextMenu = QtCore.pyqtSignal(float, float)   # freq_hz, time_s

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.waterfall: Waterfall | None = None
        self._tile_cache = TileCache(512 * 1024 * 1024)
        self._cmap_name = "viridis"
        self._cmap_lut = _matplotlib_lut("viridis")
        self._db_min = -120.0
        self._db_max = 0.0
        self._markers: list[FreqMarker] = []
        self._detection_overlays: list[tuple[float, float, str]] = []  # (f_lo, f_hi, color)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#101010")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "Time", units="s")
        self.plot.invertY(False)
        layout.addWidget(self.plot, 1)

        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)

        self._crosshair_v = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffffff77"))
        self._crosshair_h = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ffffff77"))
        self.plot.addItem(self._crosshair_v, ignoreBounds=True)
        self.plot.addItem(self._crosshair_h, ignoreBounds=True)

        self.plot.scene().sigMouseMoved.connect(self._on_mouse_move)
        self.plot.getViewBox().setMouseMode(pg.ViewBox.RectMode)
        self.plot.scene().sigMouseClicked.connect(self._on_mouse_click)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def set_waterfall(self, wf: Waterfall) -> None:
        self.waterfall = wf
        self._tile_cache.clear()
        if wf.n_rows == 0:
            self.image.clear()
            return
        f0 = wf.center_freq - wf.sample_rate / 2.0
        f1 = wf.center_freq + wf.sample_rate / 2.0
        self.image.setRect(QtCore.QRectF(f0, 0.0, f1 - f0, wf.duration_s))
        self._refresh()

    def set_colormap(self, name: str) -> None:
        if name == self._cmap_name:
            return
        self._cmap_name = name
        self._cmap_lut = _matplotlib_lut(name)
        self._tile_cache.clear()
        self._refresh()

    def set_db_range(self, db_min: float, db_max: float) -> None:
        self._db_min = db_min
        self._db_max = db_max
        self._tile_cache.clear()
        self._refresh()

    def autoscale_db(self) -> tuple[float, float]:
        if self.waterfall is None or self.waterfall.n_rows == 0:
            return self._db_min, self._db_max
        flat = self.waterfall.data.flatten()
        lo = float(np.percentile(flat, 5.0))
        hi = float(np.percentile(flat, 99.0))
        self.set_db_range(lo, hi)
        return lo, hi

    def add_marker(self, m: FreqMarker) -> None:
        self._markers.append(m)
        line = pg.InfiniteLine(
            pos=m.freq_hz, angle=90,
            pen=pg.mkPen(m.color, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
            label=m.label, labelOpts={"color": m.color, "position": 0.95},
        )
        self.plot.addItem(line, ignoreBounds=True)

    def set_detection_overlays(self, regions: list[tuple[float, float, str]]) -> None:
        # Store and re-render. (Drawing the boxes is done by adding LinearRegionItems.)
        # Clear previous overlays
        for item in list(self.plot.items()):
            if isinstance(item, pg.LinearRegionItem):
                self.plot.removeItem(item)
        self._detection_overlays = regions
        for f_lo, f_hi, color in regions:
            lr = pg.LinearRegionItem(
                values=(f_lo, f_hi), orientation="vertical",
                brush=pg.mkBrush(QtGui.QColor(color).lighter(120).name() + "30"),
                pen=pg.mkPen(color, width=1),
                movable=False,
            )
            lr.setZValue(-10)
            self.plot.addItem(lr)

    def zoom_to(self, f_lo: float, f_hi: float, t_lo: float, t_hi: float) -> None:
        vb = self.plot.getViewBox()
        vb.setRange(xRange=(f_lo, f_hi), yRange=(t_lo, t_hi), padding=0)

    def zoom_factor(self, factor: float) -> None:
        vb = self.plot.getViewBox()
        vb.scaleBy((1.0 / factor, 1.0 / factor))

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        if self.waterfall is None:
            return
        # Set the image data; pyqtgraph manages downsampling for view.
        self.image.setImage(
            self.waterfall.data,
            autoLevels=False,
            levels=(self._db_min, self._db_max),
            lut=self._cmap_lut[:, :3],
        )

    def _xy_to_index(self, x: float, y: float) -> tuple[int, int]:
        wf = self.waterfall
        if wf is None or wf.n_rows == 0:
            return -1, -1
        f0 = wf.center_freq - wf.sample_rate / 2.0
        bin_idx = int((x - f0) / wf.sample_rate * wf.n_bins)
        row_idx = int(y / max(wf.duration_s, 1e-9) * wf.n_rows)
        bin_idx = max(0, min(wf.n_bins - 1, bin_idx))
        row_idx = max(0, min(wf.n_rows - 1, row_idx))
        return row_idx, bin_idx

    def _on_mouse_move(self, scene_pos):
        wf = self.waterfall
        if wf is None:
            return
        vb = self.plot.getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        mp = vb.mapSceneToView(scene_pos)
        x, y = mp.x(), mp.y()
        self._crosshair_v.setPos(x)
        self._crosshair_h.setPos(y)
        row, col = self._xy_to_index(x, y)
        if row >= 0:
            db = float(wf.data[row, col])
            self.sigHover.emit(x, y, db)

    def _on_mouse_click(self, ev) -> None:
        wf = self.waterfall
        if wf is None:
            return
        vb = self.plot.getViewBox()
        scene_pos = ev.scenePos()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        mp = vb.mapSceneToView(scene_pos)
        x, y = mp.x(), mp.y()
        row, _ = self._xy_to_index(x, y)
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                self.sigSelectRow.emit(row)  # multi-select
            else:
                self.sigSelectRow.emit(row)
        elif ev.button() == QtCore.Qt.MouseButton.RightButton:
            self.sigContextMenu.emit(x, y)
        elif ev.double():
            label, ok = QtWidgets.QInputDialog.getText(
                self, "Marker label", f"Label for marker at {format_hz(x)}:")
            if ok:
                self.add_marker(FreqMarker(freq_hz=x, label=label or format_hz(x)))
