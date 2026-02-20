"""
gloves.finger_joints
====================
Finger joint names and bone connections used by mocap gloves.

Each hand has 20 joints (4 per finger × 5 fingers).
The naming convention matches common glove SDKs and UE's
standard hand skeleton.
"""

from __future__ import annotations

from typing import List

# ---- Per-finger joint suffixes (proximal → tip) --------------------------
_SEGMENTS = ["metacarpal", "proximal", "intermediate", "distal", "tip"]

_FINGERS = ["thumb", "index", "middle", "ring", "pinky"]

# ---------------------------------------------------------------------------
#  Full joint name lists  — left and right
# ---------------------------------------------------------------------------
def _make_finger_names(side: str) -> List[str]:
    """Generate ordered finger joint names for one hand."""
    names: List[str] = []
    for finger in _FINGERS:
        for seg in _SEGMENTS:
            names.append(f"{side}_{finger}_{seg}")
    return names


LEFT_FINGER_JOINTS: List[str] = _make_finger_names("left")
RIGHT_FINGER_JOINTS: List[str] = _make_finger_names("right")

# Combined (left then right) — 50 joints total
FINGER_JOINT_NAMES: List[str] = LEFT_FINGER_JOINTS + RIGHT_FINGER_JOINTS

# How many joints per hand
JOINTS_PER_HAND: int = len(LEFT_FINGER_JOINTS)  # 25

# ---------------------------------------------------------------------------
#  Bone connections within each hand (index pairs relative to hand start)
# ---------------------------------------------------------------------------
def _make_finger_bones() -> List[tuple[int, int]]:
    """Chain of bones within one hand (25 joints, 5 fingers × 5 segments)."""
    bones: List[tuple[int, int]] = []
    for finger_idx in range(5):
        base = finger_idx * 5
        for seg in range(4):
            bones.append((base + seg, base + seg + 1))
    return bones


# Relative (within one hand)
_HAND_BONES: List[tuple[int, int]] = _make_finger_bones()

# Absolute indices in FINGER_JOINT_NAMES  (left = 0..24, right = 25..49)
FINGER_BONES: List[tuple[int, int]] = (
    _HAND_BONES
    + [(a + JOINTS_PER_HAND, b + JOINTS_PER_HAND) for a, b in _HAND_BONES]
)
