"""
mocap.skeleton
==============
Lightweight skeleton data structures shared across the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------------------
#  Standard SMPL 24-joint names (order matches EasyMocap output)
# ---------------------------------------------------------------------------
JOINT_NAMES_SMPL: List[str] = [
    "pelvis",            # 0
    "left_hip",          # 1
    "right_hip",         # 2
    "spine1",            # 3
    "left_knee",         # 4
    "right_knee",        # 5
    "spine2",            # 6
    "left_ankle",        # 7
    "right_ankle",       # 8
    "spine3",            # 9
    "left_foot",         # 10
    "right_foot",        # 11
    "neck",              # 12
    "left_collar",       # 13
    "right_collar",      # 14
    "head",              # 15
    "left_shoulder",     # 16
    "right_shoulder",    # 17
    "left_elbow",        # 18
    "right_elbow",       # 19
    "left_wrist",        # 20
    "right_wrist",       # 21
    "left_hand",         # 22
    "right_hand",        # 23
    "chest",             # 24
]

# Bone connections for drawing (parent, child) index pairs
SMPL_BONES: List[tuple[int, int]] = [
    (0, 1), (0, 2), (0, 3),
    (1, 4), (2, 5), (3, 6),
    (4, 7), (5, 8), (6, 24),    # spine2 → chest
    (24, 9),                     # chest → spine3
    (7, 10), (8, 11), (9, 12),
    (12, 13), (12, 14), (12, 15),
    (13, 16), (14, 17),
    (16, 18), (17, 19),
    (18, 20), (19, 21),
    (20, 22), (21, 23),
]


@dataclass
class Joint:
    """A single joint with 3-D position and optional confidence."""
    name: str
    index: int
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    confidence: float = 1.0
    # Optional: local rotation (quaternion wxyz)
    rotation: Optional[np.ndarray] = None


@dataclass
class Skeleton:
    """
    Full body skeleton — a thin wrapper around an ordered list of joints.

    Attributes
    ----------
    joints : list[Joint]
        Joints in SMPL order.
    person_id : int
        Track ID (for multi-person scenes).
    timestamp : float
        Capture time (``time.time()``).
    """
    joints: List[Joint] = field(default_factory=list)
    person_id: int = 0
    timestamp: float = 0.0

    # Cached arrays (built lazily, invalidated if joints change)
    _cached_positions: Optional[np.ndarray] = field(default=None, repr=False)
    _cached_confidences: Optional[np.ndarray] = field(default=None, repr=False)

    def _invalidate_cache(self) -> None:
        object.__setattr__(self, '_cached_positions', None)
        object.__setattr__(self, '_cached_confidences', None)

    # convenience -------------------------------------------------------
    @property
    def positions(self) -> np.ndarray:
        """(N, 3) array of joint positions."""
        if self._cached_positions is None:
            arr = np.array([j.position for j in self.joints])
            object.__setattr__(self, '_cached_positions', arr)
        return self._cached_positions  # type: ignore[return-value]

    @property
    def confidences(self) -> np.ndarray:
        """(N,) array of joint confidences."""
        if self._cached_confidences is None:
            arr = np.array([j.confidence for j in self.joints])
            object.__setattr__(self, '_cached_confidences', arr)
        return self._cached_confidences  # type: ignore[return-value]

    @property
    def rotations(self) -> Optional[np.ndarray]:
        """(N, 4) quaternion array or None if rotations are not available."""
        rots = [j.rotation for j in self.joints]
        if any(r is None for r in rots):
            return None
        return np.array(rots)

    @classmethod
    def from_positions(
        cls,
        positions: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        joint_names: Optional[List[str]] = None,
        person_id: int = 0,
        timestamp: float = 0.0,
    ) -> "Skeleton":
        """Build a Skeleton from an (N, 3) position array."""
        names = joint_names or JOINT_NAMES_SMPL
        confs = confidences if confidences is not None else np.ones(len(positions))
        joints = [
            Joint(name=names[i], index=i, position=positions[i], confidence=confs[i])
            for i in range(len(positions))
        ]
        return cls(joints=joints, person_id=person_id, timestamp=timestamp)

    def joint_by_name(self, name: str) -> Optional[Joint]:
        for j in self.joints:
            if j.name == name:
                return j
        return None
