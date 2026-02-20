"""
unreal.coordinate_utils
=======================
Coordinate-system conversion helpers.

EasyMocap / OpenCV convention:
    Right-handed, Y-down, Z-forward  (or Y-up depending on config)

Unreal Engine convention:
    Left-handed, Z-up, X-forward

We provide conversion routines for both positions and rotations.
"""

from __future__ import annotations

import numpy as np


# Swap matrix: EasyMocap (X right, Y down, Z forward) → UE (X forward, Y right, Z up)
# UE_x =  Z_mocap   (forward)
# UE_y =  X_mocap   (right)
# UE_z = -Y_mocap   (up, since Y is down in OpenCV)
_SWAP = np.array([
    [0, 0, 1],
    [1, 0, 0],
    [0, -1, 0],
], dtype=np.float64)

# Scale: EasyMocap works in metres; UE works in centimetres by default.
_SCALE = 100.0


def convert_to_unreal(
    positions: np.ndarray,
    scale: float = _SCALE,
) -> np.ndarray:
    """
    Convert an (N, 3) array of positions from mocap space to Unreal space.

    Parameters
    ----------
    positions : (N, 3) ndarray
    scale : float
        Metres → cm conversion factor (default 100).

    Returns
    -------
    (N, 3) ndarray in Unreal coordinate space.
    """
    return (positions @ _SWAP.T) * scale


def convert_rotation_to_unreal(quat_wxyz: np.ndarray) -> np.ndarray:
    """
    Convert a quaternion (w, x, y, z) from mocap space to UE space.

    Unreal uses (X, Y, Z, W) order internally, but LiveLink expects (w, x, y, z).
    We apply the coordinate swap as a rotation conjugation.

    Parameters
    ----------
    quat_wxyz : (4,) or (N, 4) array  — quaternion in (w, x, y, z)

    Returns
    -------
    (4,) or (N, 4) array in Unreal convention (w, x, y, z).
    """
    single = quat_wxyz.ndim == 1
    if single:
        quat_wxyz = quat_wxyz[np.newaxis, :]

    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]

    # Apply the same axis swap: UE_x = Z, UE_y = X, UE_z = -Y
    out = np.stack([w, z, x, -y], axis=-1)

    return out[0] if single else out
