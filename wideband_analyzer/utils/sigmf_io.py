"""Minimal SigMF metadata reader/writer.

We do not depend on the official sigmf package so the app stays lightweight
and works in offline / portable environments.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path


# Mapping from SigMF datatype string -> (numpy dtype, complex flag)
SIGMF_DTYPES = {
    "cf32_le": ("float32", True),
    "cf64_le": ("float64", True),
    "ci16_le": ("int16", True),
    "ci8":     ("int8", True),
    "cu8":     ("uint8", True),
    "rf32_le": ("float32", False),
    "ri16_le": ("int16", False),
}


@dataclass
class SigMFInfo:
    sample_rate: float | None
    center_freq: float | None
    datatype: str | None
    hw: str | None
    description: str | None
    num_samples: int | None


def find_meta(data_path: Path) -> Path | None:
    """Return the SigMF .sigmf-meta companion for a .sigmf-data file."""
    cand = data_path.with_suffix(".sigmf-meta")
    if cand.exists():
        return cand
    cand2 = Path(str(data_path).replace(".sigmf-data", ".sigmf-meta"))
    if cand2.exists():
        return cand2
    return None


def read_sigmf(meta_path: Path) -> SigMFInfo:
    """Parse a .sigmf-meta file."""
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    g = meta.get("global", {})
    captures = meta.get("captures", [{}])
    cap0 = captures[0] if captures else {}
    return SigMFInfo(
        sample_rate=g.get("core:sample_rate"),
        center_freq=cap0.get("core:frequency"),
        datatype=g.get("core:datatype"),
        hw=g.get("core:hw"),
        description=g.get("core:description"),
        num_samples=g.get("core:num_samples"),
    )


def write_sigmf_meta(
    meta_path: Path,
    sample_rate: float,
    center_freq: float,
    datatype: str = "cf32_le",
    description: str = "",
    hw: str = "WidebandIQ Analyzer extraction",
    num_samples: int | None = None,
) -> None:
    meta = {
        "global": {
            "core:datatype": datatype,
            "core:sample_rate": float(sample_rate),
            "core:hw": hw,
            "core:description": description,
            "core:author": "WidebandIQ Analyzer",
            "core:version": "1.0.0",
            "core:recorder": "wideband_analyzer",
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": float(center_freq),
                "core:datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        ],
        "annotations": [],
    }
    if num_samples is not None:
        meta["global"]["core:num_samples"] = int(num_samples)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
