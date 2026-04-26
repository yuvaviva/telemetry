# WidebandIQ Analyzer

A wideband IQ recording analysis platform built with Python + PyQt6 +
PyQtGraph + SciPy. Designed for off-line analysis of multi-megahertz
SDR captures (RTL-SDR, HackRF, SDRplay, GNU Radio, SDR#, SDRplay,
SigMF, …) up to 50+ GB.

The application provides:

- a unified IQ file loader (auto-detected dtype + metadata),
- a high-performance pannable, multi-zoom waterfall display,
- automatic narrowband-signal detection,
- streaming frequency-shift / lowpass / decimate extraction
  to per-signal narrowband files,
- post-extraction analysis with AM / FM playback and modulation
  guessing.

## Supported file formats

| Device     | Format(s)                | dtype    | Notes |
|------------|--------------------------|----------|-------|
| RTL-SDR    | `.bin`, `.raw`, `.cu8`   | uint8    | values 0–255, DC-removed by `(x-127.5)/127.5` |
| HackRF     | `.bin`, `.cs8`           | int8     | signed −128..+127 |
| SDRplay    | `.wav` (stereo PCM)      | int16    | L=I, R=Q |
| SDRplay    | `.bin`                   | int16 LE | RSP native |
| GNU Radio / SDR# | `.cf32`, `.fc32`   | float32  | interleaved complex |
|            | `.cf64`                  | float64  | |
|            | `.cs16`                  | int16    | |
| SigMF      | `.sigmf-data` + `.sigmf-meta` | various | parses `core:sample_rate`, `core:frequency`, `core:hw`, etc. |
| Split files| `name_part1.bin`, `…_002.bin`, … | any | auto-grouped, lazy-concatenated via `numpy.memmap` |

Auto-detection rules:

1. File extension + magic-byte sniff to infer dtype.
2. Companion metadata (`.sigmf-meta` JSON, `.nfo`, `_info.txt`,
   embedded WAV header).
3. If still ambiguous, a confirm-parameters dialog pops up with smart
   guesses parsed from the filename (e.g. `2M4` → 2 400 000,
   `100MHz` → 100 000 000).

## Installation

WidebandIQ Analyzer runs on Windows 10/11 (no admin needed),
macOS, and Linux.

```bash
pip install -r requirements.txt
python -m wideband_analyzer.main
```

Required: `PyQt6`, `pyqtgraph`, `numpy`, `scipy`, `matplotlib`, `h5py`.

Optional: `pyfftw` (faster FFTs), `sounddevice` (audio playback).

## Quick-start

```
┌─────────────────────────────────────────────────────────────┐
│  [Open File] [Open Folder] [Settings] [Export]              │
│  [ZoomIn▲] [ZoomOut▼] [Zoom: 1x▼] [FFT: 4096▼] [Cmap: viridis▼]
├──────────────┬──────────────────────────────────────────────┤
│  Folder tree │   Frequency axis (MHz) ─────────────────→    │
│  - capture1  │ ┌────────────────────────────────────────┐   │
│  - capture2  │ │       WATERFALL (color = dBFS)         │   │
│  - capture3  │ │                                        │   │
│              │ └────────────────────────────────────────┘   │
│              │   Time axis ↑                                │
│              ├──────────────────────┬───────────────────────┤
│              │  PSD slice           │  Detected signals     │
│              │  (FFT of selected    │  [✓] # MHz BW  P dBFS │
│              │   row)               │  [Extract All Sel.]   │
└──────────────┴──────────────────────┴───────────────────────┘
  status bar: filename | center_freq | fs | duration | cursor
```

1. **Open a file or folder** with the toolbar buttons, or
   drag-and-drop onto the window.
2. The waterfall computes in the background; a low-resolution
   preview is shown immediately while the full FFT pass runs.
3. Hover the waterfall to see frequency / time / power.
   Left-click a row to view its FFT slice in the PSD panel
   (Shift-click to overlay multiple rows).
4. The auto-detector populates the **Detected signals** table.
   Tick / un-tick rows, edit center frequency or output sample
   rate, then click **Extract All Selected**.
5. Each extracted file gets an **Analyze ▶** button that opens a
   sub-window with a narrowband waterfall, AM/FM demod playback,
   and measurements (SNR, BW, modulation guess).

## Keyboard shortcuts

| Action               | Shortcut          |
|----------------------|-------------------|
| Open file            | Ctrl+O            |
| Open folder          | Ctrl+Shift+O      |
| Settings             | Ctrl+,            |
| Zoom in / out        | + / −             |
| Auto-scale dB range  | Ctrl+A            |
| Re-run detection     | Ctrl+D            |
| Extract selected     | Ctrl+E            |
| Pan                  | middle-click drag |
| Rubber-band zoom     | Ctrl + drag       |
| Place marker         | double-click      |
| Multi-row PSD        | Shift + click     |

## Project layout

```
wideband_analyzer/
├── main.py                   # entry point (QApplication)
├── config.json               # auto-created on first save
├── requirements.txt
├── core/
│   ├── iq_loader.py          # dtype detection, split-file assembly, memmap
│   ├── fft_engine.py         # block FFT, windowing, tile cache, HDF5 backing
│   ├── signal_detector.py    # auto-detection algorithm
│   └── extractor.py          # frequency shift, lowpass, decimate
├── gui/
│   ├── main_window.py
│   ├── waterfall_widget.py   # pyqtgraph-backed waterfall
│   ├── psd_widget.py
│   ├── extraction_panel.py
│   ├── settings_dialog.py
│   ├── file_tree.py
│   └── analyzer_window.py    # post-extraction sub-window
└── utils/
    ├── sigmf_io.py           # SigMF .sigmf-meta read/write
    └── freq_utils.py         # nice_rate(), format_hz(), filename guessers
```

## Tests

```bash
python -m wideband_analyzer.test_loader
```

This synthesizes a 10-second 2.4 MSPS float32 file with three
injected tones at -500 kHz, 0, and +700 kHz, runs the
auto-detector, and asserts each tone is recovered within ±1 kHz.

## Performance notes

- IQ data is read lazily through `numpy.memmap`; multi-part
  recordings are presented as one virtual stream.
- For files larger than ~1 GB the waterfall is materialized into
  a temporary HDF5 file to avoid swapping.
- The FFT engine optionally uses `pyfftw` (multi-threaded), and
  the rendered waterfall tiles live in an LRU cache (default
  512 MB) so panning is instant.
- All heavy work runs in `QThread` workers so the GUI never
  blocks.
