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
#  MediaPipe Pose — new Tasks API (0.10.x+)
# -----------------------------------------------------------------------
import pathlib as _pathlib

_MODEL_PATH = str(
    _pathlib.Path(__file__).with_name("pose_landmarker_lite.task")
)


class MediaPipeDetector(BaseDetector):
    """Uses ``mediapipe.tasks.vision.PoseLandmarker`` for 2-D pose."""

    # MediaPipe landmark index → SMPL-24 index mapping (approximate)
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

        if not _pathlib.Path(_MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Pose landmarker model not found at {_MODEL_PATH}. "
                "Download it from https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker"
            )

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._mp = mp
        self._frame_ts_ms = 0  # monotonic timestamp for VIDEO mode

    def detect(self, image: np.ndarray) -> List[Detection2D]:
        mp = self._mp
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts_ms += 33  # ~30 fps step
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        if not result.pose_landmarks:
            return []

        h, w = image.shape[:2]
        detections: List[Detection2D] = []

        for person_id, landmarks in enumerate(result.pose_landmarks):
            kpts = np.zeros((25, 2), dtype=np.float32)
            confs = np.zeros(25, dtype=np.float32)

            for mp_idx, smpl_idx in self._MP_TO_SMPL.items():
                if mp_idx < len(landmarks):
                    lm = landmarks[mp_idx]
                    kpts[smpl_idx] = [lm.x * w, lm.y * h]
                    confs[smpl_idx] = lm.visibility if lm.visibility else lm.presence

            # Approximate pelvis as midpoint of hips
            if confs[1] > 0 and confs[2] > 0:
                kpts[0] = (kpts[1] + kpts[2]) / 2
                confs[0] = min(confs[1], confs[2])

            # Synthesize missing spine / torso joints from detected landmarks
            if confs[16] > 0 and confs[17] > 0:  # both shoulders detected
                shoulder_mid = (kpts[16] + kpts[17]) / 2
                if confs[0] > 0:  # pelvis available
                    # spine1 (3) ≈ 20% from pelvis toward shoulder mid
                    kpts[3] = kpts[0] + 0.2 * (shoulder_mid - kpts[0])
                    confs[3] = min(confs[16], confs[17], confs[0]) * 0.8

                    # spine2 (6) ≈ 40% from pelvis toward shoulder mid
                    kpts[6] = kpts[0] + 0.4 * (shoulder_mid - kpts[0])
                    confs[6] = min(confs[16], confs[17], confs[0]) * 0.8

                    # chest (24) ≈ 55% from pelvis toward shoulder mid
                    kpts[24] = kpts[0] + 0.55 * (shoulder_mid - kpts[0])
                    confs[24] = min(confs[16], confs[17], confs[0]) * 0.8

                    # spine3 (9) ≈ 70% from pelvis toward shoulder mid
                    kpts[9] = kpts[0] + 0.7 * (shoulder_mid - kpts[0])
                    confs[9] = min(confs[16], confs[17], confs[0]) * 0.8

                    # neck (12) ≈ 85% from pelvis toward shoulder mid
                    kpts[12] = kpts[0] + 0.85 * (shoulder_mid - kpts[0])
                    confs[12] = min(confs[16], confs[17], confs[0]) * 0.7

                # left_collar (13) = midpoint of neck and left_shoulder
                if confs[12] > 0 and confs[16] > 0:
                    kpts[13] = (kpts[12] + kpts[16]) / 2
                    confs[13] = min(confs[12], confs[16]) * 0.8

                # right_collar (14) = midpoint of neck and right_shoulder
                if confs[12] > 0 and confs[17] > 0:
                    kpts[14] = (kpts[12] + kpts[17]) / 2
                    confs[14] = min(confs[12], confs[17]) * 0.8

            # left_hand (22) ≈ slight extension past left_wrist from elbow
            if confs[18] > 0 and confs[20] > 0:
                kpts[22] = kpts[20] + 0.15 * (kpts[20] - kpts[18])
                confs[22] = min(confs[18], confs[20]) * 0.7

            # right_hand (23) ≈ slight extension past right_wrist from elbow
            if confs[19] > 0 and confs[21] > 0:
                kpts[23] = kpts[21] + 0.15 * (kpts[21] - kpts[19])
                confs[23] = min(confs[19], confs[21]) * 0.7

            detections.append(Detection2D(
                keypoints=kpts, confidences=confs, person_id=person_id,
            ))

        return detections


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
