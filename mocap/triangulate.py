"""
mocap.triangulate
=================
Multi-view triangulation of 2-D keypoints into 3-D joint positions.

When calibration data is available and ≥ 2 cameras see the same joint,
we use Direct Linear Transform (DLT) to reconstruct 3-D coordinates.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def triangulate_point(
    projections: List[np.ndarray],
    points_2d: List[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """
    Triangulate a single 3-D point from ≥ 2 views using DLT.

    Parameters
    ----------
    projections : list of (3, 4) arrays
        Projection matrices for each view.
    points_2d : list of (2,) arrays
        2-D observations (x, y) in each view.

    Returns
    -------
    point_3d : (3,) ndarray
    reproj_error : float   (mean reprojection error in pixels)
    """
    assert len(projections) >= 2 and len(projections) == len(points_2d)

    # Build the system  A @ X = 0
    A = []
    for P, uv in zip(projections, points_2d):
        x, y = uv[0], uv[1]
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    A = np.array(A)

    # SVD solution — last row of V^T
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    X = X[:3] / X[3]  # dehomogenise

    # Reprojection error
    errors = []
    for P, uv in zip(projections, points_2d):
        proj = P @ np.append(X, 1.0)
        proj = proj[:2] / proj[2]
        errors.append(np.linalg.norm(proj - uv))
    reproj_error = float(np.mean(errors))

    return X, reproj_error


def triangulate_points(
    projections: Dict[int, np.ndarray],
    keypoints_2d: Dict[int, np.ndarray],
    confidences: Dict[int, np.ndarray],
    min_cameras: int = 2,
    reproj_threshold: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Triangulate all joints across multiple camera views.

    Parameters
    ----------
    projections : {cam_id: (3,4)}
        Projection matrices.
    keypoints_2d : {cam_id: (J, 2)}
        2-D keypoints per camera.
    confidences : {cam_id: (J,)}
        Per-joint confidence in each view.
    min_cameras : int
        Minimum views required for triangulation.
    reproj_threshold : float
        Discard joints with reprojection error above this.

    Returns
    -------
    points_3d : (J, 3)
    joint_conf : (J,)
    """
    cam_ids = sorted(keypoints_2d.keys())
    num_joints = next(iter(keypoints_2d.values())).shape[0]

    points_3d = np.zeros((num_joints, 3), dtype=np.float64)
    joint_conf = np.zeros(num_joints, dtype=np.float64)

    for j in range(num_joints):
        valid_P = []
        valid_uv = []
        for cid in cam_ids:
            if confidences[cid][j] > 0.3:   # confidence threshold
                valid_P.append(projections[cid])
                valid_uv.append(keypoints_2d[cid][j])

        if len(valid_P) < min_cameras:
            continue

        pt, err = triangulate_point(valid_P, valid_uv)
        if err < reproj_threshold:
            points_3d[j] = pt
            joint_conf[j] = 1.0 - min(err / reproj_threshold, 1.0)

    return points_3d, joint_conf
