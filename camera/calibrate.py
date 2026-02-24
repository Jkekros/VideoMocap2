"""
camera.calibrate
================
Multi-camera calibration using a **checkerboard** pattern.

Protocol
--------
1. **Intrinsic pass** – 15-25 checkerboard images per camera to compute
   each camera's intrinsic matrix (*K*) and distortion coefficients.
2. **Extrinsic pass** – simultaneous checkerboard views across all cameras
   to compute relative rotations and translations (stereo calibration).
3. Output is saved as ``calibration.npz`` and also returned as a
   :class:`CalibrationData` object that the pipeline can use immediately.

The caller supplies a *frame-grabber* callback so this module stays
independent of any particular capture backend.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import CalibrationData, CameraCalibration

logger = logging.getLogger(__name__)

# ---- defaults -----------------------------------------------------------
DEFAULT_BOARD_SIZE = (9, 6)    # inner corners (cols, rows)
DEFAULT_SQUARE_SIZE = 0.025    # metres (25 mm)
MIN_INTRINSIC_FRAMES = 10
DESIRED_INTRINSIC_FRAMES = 20
MIN_EXTRINSIC_FRAMES = 5
DESIRED_EXTRINSIC_FRAMES = 15

# Termination criteria for corner sub-pixel refinement
_TERM_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


# =========================================================================
#  Helper: detect checkerboard in a single image
# =========================================================================

def find_checkerboard(
    image: np.ndarray,
    board_size: Tuple[int, int] = DEFAULT_BOARD_SIZE,
) -> Optional[np.ndarray]:
    """
    Detect checkerboard corners in *image*.

    Returns ``(N, 1, 2)`` array of sub-pixel corner locations, or ``None``
    if the board is not found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not found or corners is None:
        return None
    # Sub-pixel refinement
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _TERM_CRIT)
    return corners


def draw_checkerboard(
    image: np.ndarray,
    corners: np.ndarray,
    board_size: Tuple[int, int] = DEFAULT_BOARD_SIZE,
    found: bool = True,
) -> np.ndarray:
    """Draw detected corners on a copy of *image* and return it."""
    vis = image.copy()
    cv2.drawChessboardCorners(vis, board_size, corners, found)
    return vis


# =========================================================================
#  Object-point grid
# =========================================================================

def _make_obj_points(
    board_size: Tuple[int, int],
    square_size: float,
) -> np.ndarray:
    """Return (N, 3) object-space checkerboard coordinates."""
    cols, rows = board_size
    pts = np.zeros((rows * cols, 3), dtype=np.float32)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    pts *= square_size
    return pts


# =========================================================================
#  Per-camera intrinsic calibration
# =========================================================================

@dataclass
class IntrinsicResult:
    """Result of a single camera's intrinsic calibration."""
    cam_id: int
    K: np.ndarray         # 3×3
    dist: np.ndarray      # (5,)
    rms: float
    num_frames: int
    image_size: Tuple[int, int]  # (w, h)


def calibrate_intrinsics(
    cam_id: int,
    images: List[np.ndarray],
    board_size: Tuple[int, int] = DEFAULT_BOARD_SIZE,
    square_size: float = DEFAULT_SQUARE_SIZE,
) -> Optional[IntrinsicResult]:
    """
    Compute intrinsic matrix for one camera from checkerboard images.

    Parameters
    ----------
    cam_id : int
        Camera identifier.
    images : list[np.ndarray]
        Captured BGR images containing the checkerboard.
    board_size : (cols, rows)
        Number of inner corners.
    square_size : float
        Physical size of one square in metres.

    Returns ``None`` if too few valid images.
    """
    obj_pts_template = _make_obj_points(board_size, square_size)
    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []

    for img in images:
        corners = find_checkerboard(img, board_size)
        if corners is not None:
            obj_points.append(obj_pts_template)
            img_points.append(corners)

    if len(obj_points) < MIN_INTRINSIC_FRAMES:
        logger.warning(
            "Camera %d: only %d valid frames (need %d) — skipping intrinsic calibration",
            cam_id, len(obj_points), MIN_INTRINSIC_FRAMES,
        )
        return None

    h, w = images[0].shape[:2]
    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None,
    )
    logger.info(
        "Camera %d intrinsic calibration: RMS=%.4f, %d frames",
        cam_id, rms, len(obj_points),
    )
    return IntrinsicResult(
        cam_id=cam_id, K=K, dist=dist.flatten(),
        rms=rms, num_frames=len(obj_points), image_size=(w, h),
    )


# =========================================================================
#  Stereo / multi-camera extrinsic calibration
# =========================================================================

@dataclass
class ExtrinsicResult:
    """Extrinsic calibration for all cameras relative to camera 0."""
    cameras: Dict[int, CameraCalibration] = field(default_factory=dict)
    rms_per_pair: Dict[Tuple[int, int], float] = field(default_factory=dict)


def calibrate_extrinsics(
    intrinsics: Dict[int, IntrinsicResult],
    sync_frames: List[Dict[int, np.ndarray]],
    board_size: Tuple[int, int] = DEFAULT_BOARD_SIZE,
    square_size: float = DEFAULT_SQUARE_SIZE,
) -> Optional[ExtrinsicResult]:
    """
    Compute extrinsic poses for all cameras using synchronised
    checkerboard images.

    Camera 0 (the first in *intrinsics*) is taken as the world origin.

    Parameters
    ----------
    intrinsics : {cam_id: IntrinsicResult}
        Per-camera intrinsics (must exist for every camera).
    sync_frames : list of {cam_id: image}
        Each element is a dict of synchronised frames from all cameras.
    board_size, square_size
        Checkerboard specification.

    Returns ``None`` on failure.
    """
    cam_ids = sorted(intrinsics.keys())
    if len(cam_ids) < 2:
        logger.error("Need at least 2 cameras for extrinsic calibration")
        return None

    ref_id = cam_ids[0]
    obj_pts_template = _make_obj_points(board_size, square_size)

    result = ExtrinsicResult()

    # Reference camera is at origin
    ref_intr = intrinsics[ref_id]
    result.cameras[ref_id] = CameraCalibration(
        cam_id=ref_id, K=ref_intr.K, dist=ref_intr.dist,
        R=np.eye(3), T=np.zeros(3),
    )

    for cid in cam_ids:
        if cid == ref_id:
            continue

        # Collect matching frames where both cameras see the board
        obj_list: List[np.ndarray] = []
        pts_ref: List[np.ndarray] = []
        pts_cid: List[np.ndarray] = []

        for sync_set in sync_frames:
            if ref_id not in sync_set or cid not in sync_set:
                continue
            c_ref = find_checkerboard(sync_set[ref_id], board_size)
            c_cid = find_checkerboard(sync_set[cid], board_size)
            if c_ref is not None and c_cid is not None:
                obj_list.append(obj_pts_template)
                pts_ref.append(c_ref)
                pts_cid.append(c_cid)

        if len(obj_list) < MIN_EXTRINSIC_FRAMES:
            logger.warning(
                "Cameras %d-%d: only %d common views (need %d)",
                ref_id, cid, len(obj_list), MIN_EXTRINSIC_FRAMES,
            )
            return None

        intr_ref = intrinsics[ref_id]
        intr_cid = intrinsics[cid]
        img_size = intr_ref.image_size

        rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
            obj_list, pts_ref, pts_cid,
            intr_ref.K, intr_ref.dist,
            intr_cid.K, intr_cid.dist,
            img_size,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )

        result.cameras[cid] = CameraCalibration(
            cam_id=cid, K=intr_cid.K, dist=intr_cid.dist,
            R=R, T=T.flatten(),
        )
        result.rms_per_pair[(ref_id, cid)] = rms
        logger.info(
            "Stereo pair %d-%d: RMS=%.4f (%d frames)",
            ref_id, cid, rms, len(obj_list),
        )

    return result


# =========================================================================
#  Full calibration pipeline: convenience wrapper
# =========================================================================

def run_full_calibration(
    intrinsic_images: Dict[int, List[np.ndarray]],
    sync_frames: List[Dict[int, np.ndarray]],
    board_size: Tuple[int, int] = DEFAULT_BOARD_SIZE,
    square_size: float = DEFAULT_SQUARE_SIZE,
    save_path: Optional[str] = None,
) -> Optional[CalibrationData]:
    """
    Run complete intrinsic + extrinsic calibration.

    Parameters
    ----------
    intrinsic_images : {cam_id: [images]}
        Per-camera checkerboard frames for intrinsic calibration.
    sync_frames : [{cam_id: image}]
        Synchronised multi-camera frames for extrinsic calibration.
    board_size, square_size
        Checkerboard specification.
    save_path : str or None
        If given, saves the result to an ``.npz`` file.

    Returns ``CalibrationData`` or ``None`` on failure.
    """
    # ---- Step 1: intrinsics per camera ----
    intrinsics: Dict[int, IntrinsicResult] = {}
    for cid, imgs in sorted(intrinsic_images.items()):
        res = calibrate_intrinsics(cid, imgs, board_size, square_size)
        if res is None:
            logger.error("Intrinsic calibration failed for camera %d", cid)
            return None
        intrinsics[cid] = res

    # ---- Step 2: extrinsics across cameras ----
    ext = calibrate_extrinsics(intrinsics, sync_frames, board_size, square_size)
    if ext is None:
        logger.error("Extrinsic calibration failed")
        return None

    # ---- Step 3: build CalibrationData ----
    calib = CalibrationData()
    for cid, cc in ext.cameras.items():
        calib.add(cc)

    # ---- Step 4: optional save ----
    if save_path:
        save_calibration(calib, save_path)

    return calib


def save_calibration(calib: CalibrationData, path: str) -> None:
    """Save calibration to ``.npz`` file."""
    arrays: Dict[str, np.ndarray] = {}
    for cid, cc in sorted(calib.cameras.items()):
        arrays[f"K_{cid}"] = cc.K
        arrays[f"dist_{cid}"] = cc.dist
        arrays[f"R_{cid}"] = cc.R
        arrays[f"T_{cid}"] = cc.T
    np.savez(path, **arrays)
    logger.info("Calibration saved to %s (%d cameras)", path, calib.num_cameras)
