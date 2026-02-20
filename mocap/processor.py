"""
mocap.processor
===============
Central processing pipeline that ties together:

1. 2-D keypoint detection  (per camera)
2. Multi-view triangulation (if calibration is available)
3. Skeleton output

The ``MocapProcessor`` consumes synchronised frames and emits
``Skeleton`` objects ready for the Unreal LiveLink sender.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from camera.calibration import CalibrationData
from .detector import Detection2D, create_detector
from .skeleton import Skeleton, Joint
from .triangulate import triangulate_points

logger = logging.getLogger(__name__)


class MocapProcessor:
    """
    Parameters
    ----------
    calibration : CalibrationData or None
        Multi-camera calibration.  ``None`` → single-camera mode
        (2-D keypoints only, no triangulation).
    detector_engine : str
        Name of the 2-D keypoint detector backend.
    triangulation_cfg : dict
        Settings for multi-view triangulation.
    glove_receiver : GloveReceiver or None
        Optional glove input — finger joints are merged into the skeleton.
    on_skeleton : callable or None
        Callback fired on every new skeleton:
        ``on_skeleton(skeleton: Skeleton) -> None``
    """

    def __init__(
        self,
        calibration: Optional[CalibrationData] = None,
        detector_engine: str = "mediapipe",
        triangulation_cfg: Optional[Dict[str, Any]] = None,
        glove_receiver=None,
        on_skeleton: Optional[Callable[[Skeleton], None]] = None,
    ) -> None:
        self.calibration = calibration
        self.tri_cfg = triangulation_cfg or {}
        self.glove_receiver = glove_receiver
        self.on_skeleton = on_skeleton

        # Create per-camera detectors lazily (one per camera id)
        self._detector_engine = detector_engine
        self._detectors: Dict[int, Any] = {}

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------
    def _get_detector(self, cam_id: int):
        if cam_id not in self._detectors:
            self._detectors[cam_id] = create_detector(self._detector_engine)
        return self._detectors[cam_id]

    # ------------------------------------------------------------------
    #  Main entry — call once per synchronised frame set
    # ------------------------------------------------------------------
    def process_frames(
        self,
        frames: Dict[int, np.ndarray],
    ) -> List[Skeleton]:
        """
        Process a synchronised set of camera frames.

        Parameters
        ----------
        frames : {cam_id: np.ndarray (H, W, 3)}

        Returns
        -------
        list[Skeleton]   (one per detected person)
        """
        timestamp = time.time()

        # ---- Step 1: 2-D detection per camera ----
        detections: Dict[int, List[Detection2D]] = {}
        for cam_id, frame in frames.items():
            detector = self._get_detector(cam_id)
            dets = detector.detect(frame)
            detections[cam_id] = dets

        # ---- Step 2: triangulation or single-camera path ----
        skeletons: List[Skeleton] = []

        if self.calibration is not None and self.calibration.num_cameras >= 2:
            skeletons = self._multi_camera_path(detections, timestamp)
        else:
            skeletons = self._single_camera_path(detections, timestamp)

        # ---- Step 3: merge glove data (optional) ----
        if self.glove_receiver is not None:
            skeletons = [self._merge_gloves(s) for s in skeletons]

        # ---- Step 4: publish ----
        for skel in skeletons:
            if self.on_skeleton:
                self.on_skeleton(skel)

        return skeletons

    # ------------------------------------------------------------------
    def _single_camera_path(
        self,
        detections: Dict[int, List[Detection2D]],
        timestamp: float,
    ) -> List[Skeleton]:
        """Use the first camera's 2-D detections and lift to pseudo-3D."""
        cam_id = next(iter(detections))
        skels = []
        for det in detections[cam_id]:
            # Pseudo-3-D: set z = 0
            pos = np.hstack([det.keypoints, np.zeros((len(det.keypoints), 1))])
            skel = Skeleton.from_positions(
                positions=pos,
                confidences=det.confidences,
                person_id=det.person_id,
                timestamp=timestamp,
            )
            skels.append(skel)
        return skels

    # ------------------------------------------------------------------
    def _multi_camera_path(
        self,
        detections: Dict[int, List[Detection2D]],
        timestamp: float,
    ) -> List[Skeleton]:
        """Triangulate 2-D detections across cameras."""
        proj = self.calibration.projection_matrices()  # type: ignore[union-attr]

        # For simplicity we handle the *first person* per camera.
        # A more advanced implementation would do cross-view matching.
        kpts_2d: Dict[int, np.ndarray] = {}
        confs: Dict[int, np.ndarray] = {}
        valid_cams: Dict[int, np.ndarray] = {}

        for cam_id, dets in detections.items():
            if cam_id not in proj:
                continue
            if len(dets) == 0:
                continue
            det = dets[0]
            kpts_2d[cam_id] = det.keypoints
            confs[cam_id] = det.confidences
            valid_cams[cam_id] = proj[cam_id]

        if len(valid_cams) < self.tri_cfg.get("min_cameras", 2):
            return self._single_camera_path(detections, timestamp)

        points_3d, joint_conf = triangulate_points(
            projections=valid_cams,
            keypoints_2d=kpts_2d,
            confidences=confs,
            min_cameras=self.tri_cfg.get("min_cameras", 2),
            reproj_threshold=self.tri_cfg.get("reproj_threshold", 10.0),
        )

        skel = Skeleton.from_positions(
            positions=points_3d,
            confidences=joint_conf,
            timestamp=timestamp,
        )
        return [skel]

    # ------------------------------------------------------------------
    def _merge_gloves(self, skeleton: Skeleton) -> Skeleton:
        """Append finger joint data from gloves into the skeleton."""
        glove_data = self.glove_receiver.get_both()

        for hand_key in ("left", "right"):
            gd = glove_data.get(hand_key)
            if gd is None:
                continue

            # Find the wrist joint to use as anchor
            wrist_name = f"{hand_key}_wrist"
            wrist_joint = skeleton.joint_by_name(wrist_name)
            wrist_pos = wrist_joint.position if wrist_joint else np.zeros(3)

            base_idx = len(skeleton.joints)
            for i, fj in enumerate(gd.joints):
                pos = fj.position if fj.position is not None else wrist_pos
                skeleton.joints.append(Joint(
                    name=fj.name,
                    index=base_idx + i,
                    position=pos,
                    confidence=1.0,
                    rotation=fj.rotation,
                ))

        return skeleton
