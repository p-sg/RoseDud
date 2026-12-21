"""Writes one snapshot: the rendered view, the raw data behind it, and a JSON sidecar."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np


def _write_image(path: str, image: np.ndarray) -> None:
    # cv2.imwrite only returns False on errors and cannot open non-ASCII paths on Windows.
    ok, data = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise OSError(f"cannot encode {path}")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def _free_stamp(folder: str, when: float) -> str:
    """Timestamp for the file names; numbered when that second already has a snapshot."""
    base = stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(when))
    n = 2
    while any(os.path.exists(os.path.join(folder, name)) for name in
              (f"snapshot_{stamp}.json", f"view_{stamp}.png", f"thermal_{stamp}.csv")):
        stamp = f"{base}_{n}"
        n += 1
    return stamp


def save_snapshot(
    folder: str,
    view: np.ndarray,
    temperatures: np.ndarray,
    raw_counts: np.ndarray,
    visual: Optional[np.ndarray],
    info: Dict[str, Any],
    when: Optional[float] = None,
    write_radiometric: Optional[Callable[[str], bool]] = None,
) -> Dict[str, str]:
    """
    Save the files of one snapshot and return their names by kind. All images are portrait:
    ``temperatures`` in the unit named by ``info``, ``raw_counts`` as uint16, ``visual`` as
    the camera sent it (no alignment) or None. ``info`` goes into the sidecar, which is
    written last, so a sidecar means the snapshot is complete. ``write_radiometric`` writes
    the optional radiometric JPEG to the path it is given and returns True on success.
    """
    os.makedirs(folder, exist_ok=True)
    when = time.time() if when is None else when
    stamp = _free_stamp(folder, when)
    files = {
        "view": f"view_{stamp}.png",
        "temperatures": f"thermal_{stamp}.csv",
        "raw_counts": f"raw_{stamp}.png",
    }
    _write_image(os.path.join(folder, files["view"]), view)
    np.savetxt(os.path.join(folder, files["temperatures"]), temperatures, delimiter=",", fmt="%.2f")
    _write_image(os.path.join(folder, files["raw_counts"]), raw_counts.astype(np.uint16))
    if visual is not None:
        files["visual"] = f"visual_{stamp}.jpg"
        _write_image(os.path.join(folder, files["visual"]), visual)

    if write_radiometric is not None:
        name = f"radiometric_{stamp}.jpg"
        if write_radiometric(os.path.join(folder, name)):
            files["radiometric"] = name

    sidecar = {
        "software": "RoseDud",
        "time": datetime.fromtimestamp(when).astimezone().isoformat(timespec="milliseconds"),
        "files": dict(files),
        **info,
    }
    files["sidecar"] = f"snapshot_{stamp}.json"
    with open(os.path.join(folder, files["sidecar"]), "w", encoding="utf-8", newline="\n") as f:
        json.dump(sidecar, f, indent=2)
        f.write("\n")
    return files
