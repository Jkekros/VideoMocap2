"""
gloves package — Mocap glove integration (e.g. Manus / StretchSense / Magnus).

Receives finger joint data over UDP and merges it with the body skeleton.
"""

from .receiver import GloveReceiver, GloveData
from .finger_joints import FINGER_JOINT_NAMES, FINGER_BONES

__all__ = [
    "GloveReceiver",
    "GloveData",
    "FINGER_JOINT_NAMES",
    "FINGER_BONES",
]
