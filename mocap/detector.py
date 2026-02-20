"""
mocap.detector
==============
2D keypoint detection backends.

Provides a uniform interface regardless of the detection engine
(MediaPipe, YOLOv5 + HRNet, OpenPose, etc.).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection2D:
    """Result of 2-D keypoint detection for one person in one frame."""
    keypoints: np.ndarray    # (J, 2)
    confidences: np.ndarray  # (J,)
    bbox: Optional[np.ndarray] = None  # (4,) x1 y1 x2 y2
    person_id: int = 0


class BaseDetector(ABC):
    """Abstract base class for 2-D keypoint detectors."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Detection2D]:
        """Return detections for every person visible in *image*."""
        raise NotImplementedError


# -----------------------------------------------------------------------
#  MediaPipe Pose — lightweight, runs on CPU
# -----------------------------------------------------------------------
class MediaPipeDetector(BaseDetector):
    """Uses ``mediapipe.solutions.pose`` for single-person 2-D pose."""

    # MediaPipe → SMPL-24 index mapping (approximate)
    _MP_TO_SMPL = {
        0: 15,   # nose → head
        11: 16,  # left shoulder
        12: 17,  # right shoulder
        13: 18,  # left elbow
        14: 19,  # right elbow
        15: 20,  # left wrist
        16: 21,  # right wrist
        23: 1,   # left hip
        24: 2,   # right hip
        25: 4,   # left knee
        26: 5,   # right knee
        27: 7,   # left ankle
        28: 8,   # right ankle
        31: 10,  # left foot index
        32: 11,  # right foot index
    }

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for MediaPipeDetector.  "
                "Install it with:  pip install mediapipe"
            ) from exc
        self._mp_pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, image: np.ndarray) -> List[Detection2D]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self._mp_pose.process(rgb)
        if result.pose_landmarks is None:
            return []

        h, w = image.shape[:2]
        kpts = np.zeros((24, 2), dtype=np.float32)
        confs = np.zeros(24, dtype=np.float32)

        for mp_idx, smpl_idx in self._MP_TO_SMPL.items():
            lm = result.pose_landmarks.landmark[mp_idx]
            kpts[smpl_idx] = [lm.x * w, lm.y * h]
            confs[smpl_idx] = lm.visibility

        # Approximate pelvis as midpoint of hips
        if confs[1] > 0 and confs[2] > 0:
            kpts[0] = (kpts[1] + kpts[2]) / 2
            confs[0] = min(confs[1], confs[2])

        return [Detection2D(keypoints=kpts, confidences=confs)]


# -----------------------------------------------------------------------
#  Stub for OpenPose / HRNet (requires separate install)
# -----------------------------------------------------------------------
class OpenPoseDetector(BaseDetector):
    """Placeholder for OpenPose-based detection (requires openpose install)."""

    def __init__(self, openpose_root: str = "") -> None:
        logger.warning("OpenPoseDetector is a stub — implement or install OpenPose.")
        self._root = openpose_root

    def detect(self, image: np.ndarray) -> List[Detection2D]:
        raise NotImplementedError("OpenPose integration not yet implemented.")


# -----------------------------------------------------------------------
#  Factory
# -----------------------------------------------------------------------
def create_detector(engine: str = "mediapipe", **kwargs) -> BaseDetector:
    """Create a 2-D keypoint detector by name."""
    engines = {
        "mediapipe": MediaPipeDetector,
        "openpose": OpenPoseDetector,
    }
    cls = engines.get(engine.lower())
    if cls is None:
        raise ValueError(f"Unknown detection engine: {engine!r}.  Choose from {list(engines)}")
    return cls(**kwargs)
