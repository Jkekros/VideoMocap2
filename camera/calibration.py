"""
camera.calibration
==================
Load and manage multi-camera intrinsic / extrinsic calibration data.

Supports:
* OpenCV YAML (``cv2.FileStorage``)
* EasyMocap JSON calibration format
* NumPy ``.npz`` bundles
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CameraCalibration:
    """Intrinsic + extrinsic parameters for a single camera."""

    cam_id: int
    # Intrinsics
    K: np.ndarray              # 3×3 camera matrix
    dist: np.ndarray           # distortion coefficients (5,) or (8,)
    # Extrinsics
    R: np.ndarray = field(default_factory=lambda: np.eye(3))   # 3×3 rotation
    T: np.ndarray = field(default_factory=lambda: np.zeros(3)) # 3   translation

    @property
    def projection_matrix(self) -> np.ndarray:
        """Return 3×4 projection matrix  P = K @ [R | t]."""
        Rt = np.hstack([self.R, self.T.reshape(3, 1)])
        return self.K @ Rt


@dataclass
class CalibrationData:
    """Container for the full multi-camera calibration set."""

    cameras: Dict[int, CameraCalibration] = field(default_factory=dict)

    def add(self, calib: CameraCalibration) -> None:
        self.cameras[calib.cam_id] = calib

    def get(self, cam_id: int) -> Optional[CameraCalibration]:
        return self.cameras.get(cam_id)

    @property
    def num_cameras(self) -> int:
        return len(self.cameras)

    def projection_matrices(self) -> Dict[int, np.ndarray]:
        return {cid: c.projection_matrix for cid, c in self.cameras.items()}


# ---------------------------------------------------------------------------
#  Loaders
# ---------------------------------------------------------------------------

def _load_opencv_yaml(path: Path) -> CalibrationData:
    """Load intrinsics / extrinsics from OpenCV YAML FileStorage."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    data = CalibrationData()

    idx = 0
    while True:
        K_node = fs.getNode(f"K_{idx}")
        if K_node.empty():
            break
        K = K_node.mat()
        dist = fs.getNode(f"dist_{idx}").mat()

        R_node = fs.getNode(f"R_{idx}")
        R = R_node.mat() if not R_node.empty() else np.eye(3)
        T_node = fs.getNode(f"T_{idx}")
        T = T_node.mat().flatten() if not T_node.empty() else np.zeros(3)

        data.add(CameraCalibration(cam_id=idx, K=K, dist=dist, R=R, T=T))
        idx += 1

    fs.release()
    logger.info("Loaded %d cameras from OpenCV YAML: %s", data.num_cameras, path)
    return data


def _load_easymocap_json(intri_path: Path, extri_path: Path) -> CalibrationData:
    """Load EasyMocap-style JSON calibration (intri.json + extri.json)."""
    with open(intri_path, "r", encoding="utf-8") as f:
        intri = json.load(f)
    with open(extri_path, "r", encoding="utf-8") as f:
        extri = json.load(f)

    data = CalibrationData()
    for idx, cam_name in enumerate(intri.keys()):
        K = np.array(intri[cam_name]["K"], dtype=np.float64)
        dist = np.array(intri[cam_name]["dist"], dtype=np.float64)
        R = np.array(extri.get(cam_name, {}).get("R", np.eye(3).tolist()), dtype=np.float64)
        T = np.array(extri.get(cam_name, {}).get("T", [0, 0, 0]), dtype=np.float64).flatten()
        data.add(CameraCalibration(cam_id=idx, K=K, dist=dist, R=R, T=T))

    logger.info("Loaded %d cameras from EasyMocap JSON: %s", data.num_cameras, intri_path)
    return data


def _load_npz(path: Path) -> CalibrationData:
    """Load calibration from a NumPy .npz file."""
    bundle = np.load(str(path))
    data = CalibrationData()
    idx = 0
    while f"K_{idx}" in bundle:
        K = bundle[f"K_{idx}"]
        dist = bundle[f"dist_{idx}"]
        R = bundle.get(f"R_{idx}", np.eye(3))
        T = bundle.get(f"T_{idx}", np.zeros(3))
        data.add(CameraCalibration(cam_id=idx, K=K, dist=dist, R=R, T=T))
        idx += 1
    logger.info("Loaded %d cameras from NPZ: %s", data.num_cameras, path)
    return data


# ---------------------------------------------------------------------------
def load_calibration(path: str) -> CalibrationData:
    """
    Auto-detect format and return ``CalibrationData``.

    Accepts:
    * ``"path/to/intri.yml"``  → OpenCV YAML
    * ``"path/to/intri.json"`` → EasyMocap JSON  (expects ``extri.json`` alongside)
    * ``"path/to/calib.npz"``  → NumPy bundle
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration file not found: {p}")

    suffix = p.suffix.lower()

    if suffix in (".yml", ".yaml"):
        return _load_opencv_yaml(p)
    elif suffix == ".json":
        extri_path = p.parent / p.name.replace("intri", "extri")
        return _load_easymocap_json(p, extri_path)
    elif suffix == ".npz":
        return _load_npz(p)
    else:
        raise ValueError(f"Unsupported calibration format: {suffix}")
