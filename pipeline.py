"""
pipeline
========
Orchestrates the full VideoMocap pipeline:

    Cameras → Mocap Processor → LiveLink Sender
                              → UI

Runs the capture + processing loop in a background thread while the
Qt event loop (if UI is enabled) runs on the main thread.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import yaml
import numpy as np

from camera import CameraManager
from camera.calibration import CalibrationData, load_calibration
from mocap import MocapProcessor
from mocap.skeleton import Skeleton
from unreal import LiveLinkSender
from gloves.receiver import GloveReceiver

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Full application pipeline.

    Parameters
    ----------
    config : dict
        Parsed ``config.yaml``.
    ui_window : MainWindow or None
        Optional Qt window for live preview.
    """

    def __init__(self, config: Dict[str, Any], ui_window=None) -> None:
        self.config = config
        self.ui = ui_window
        self._running = False

        # ---- Camera manager ----
        cam_cfg = config.get("cameras", {})
        self.camera_mgr = CameraManager(
            sources=cam_cfg.get("sources", [0]),
            width=cam_cfg.get("width", 1280),
            height=cam_cfg.get("height", 720),
            fps=cam_cfg.get("fps", 30),
        )

        # ---- Calibration (optional) ----
        self.calibration: Optional[CalibrationData] = None
        calib_file = cam_cfg.get("calibration_file")
        if calib_file:
            try:
                self.calibration = load_calibration(calib_file)
            except Exception as exc:
                logger.warning("Could not load calibration: %s", exc)

        # ---- Glove receiver (optional) ----
        glove_cfg = config.get("gloves", {})
        self.glove_receiver: Optional[GloveReceiver] = None
        if glove_cfg.get("enabled", False):
            self.glove_receiver = GloveReceiver(
                host=glove_cfg.get("host", "0.0.0.0"),
                port=glove_cfg.get("port", 7777),
                protocol=glove_cfg.get("protocol", "json"),
            )

        # ---- Mocap processor ----
        mocap_cfg = config.get("mocap", {})
        tri_cfg = mocap_cfg.get("triangulation", {})
        self.processor = MocapProcessor(
            calibration=self.calibration,
            detector_engine=mocap_cfg.get("keypoint_engine", "mediapipe"),
            triangulation_cfg=tri_cfg,
            glove_receiver=self.glove_receiver,
            on_skeleton=self._on_skeleton,
        )

        # ---- LiveLink sender ----
        ue_cfg = config.get("unreal", {})
        self.livelink: Optional[LiveLinkSender] = None
        if ue_cfg.get("enabled", True):
            self.livelink = LiveLinkSender(
                host=ue_cfg.get("host", "127.0.0.1"),
                port=ue_cfg.get("port", 11111),
                subject_name=ue_cfg.get("subject_name", "VideoMocapSubject"),
                convert_coordinates=ue_cfg.get("convert_coordinates", True),
                protocol=ue_cfg.get("protocol", "livelink_udp"),
                max_send_rate=ue_cfg.get("max_send_rate", 0),
            )

        # Performance tracking
        self._frame_count = 0
        self._fps_timer = time.time()
        self._current_fps = 0.0

    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start capturing and processing in a background thread."""
        self._running = True
        self.camera_mgr.start_all()
        if self.glove_receiver:
            self.glove_receiver.start()
        if self.livelink:
            self.livelink.open()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Pipeline started.")

    def stop(self) -> None:
        """Stop the pipeline gracefully."""
        self._running = False
        if hasattr(self, "_thread"):
            self._thread.join(timeout=5.0)
        self.camera_mgr.stop_all()
        if self.glove_receiver:
            self.glove_receiver.stop()
        if self.livelink:
            self.livelink.close()
        logger.info("Pipeline stopped.")

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        """Main capture → process → send loop (runs in worker thread)."""
        _empty_count = 0
        while self._running:
            try:
                frames = self.camera_mgr.grab_sync()
                if not frames:
                    _empty_count += 1
                    if _empty_count == 60:  # ~0.3 s worth of empty grabs
                        logger.warning(
                            "Pipeline: no frames from any camera after %d grabs. "
                            "Check that cameras are connected.",
                            _empty_count,
                        )
                    time.sleep(0.005)
                    continue
                _empty_count = 0

                # Push raw frames to UI
                if self.ui:
                    for cam_id, frame in frames.items():
                        self.ui.push_frame(cam_id, frame)

                    # Push per-camera stats to UI
                    try:
                        stats = self.camera_mgr.get_stats()
                        self.ui.push_stats(stats)
                    except Exception:
                        pass

                # Mocap processing
                try:
                    self.processor.process_frames(frames)
                except Exception as proc_err:
                    logger.error("Pipeline: processing error: %s", proc_err, exc_info=True)

                # The on_skeleton callback handles LiveLink + UI updates.

                # FPS calculation
                self._frame_count += 1
                elapsed = time.time() - self._fps_timer
                if elapsed >= 1.0:
                    self._current_fps = self._frame_count / elapsed
                    self._frame_count = 0
                    self._fps_timer = time.time()
                    if self.ui:
                        self.ui.set_fps(self._current_fps)
            except Exception as loop_err:
                logger.error("Pipeline loop error: %s", loop_err, exc_info=True)
                time.sleep(0.01)

    # ------------------------------------------------------------------
    def _on_skeleton(self, skeleton: Skeleton) -> None:
        """Called by MocapProcessor for each detected skeleton."""
        # Send to Unreal
        if self.livelink:
            self.livelink.send(skeleton)
        # Update UI
        if self.ui:
            self.ui.push_skeleton(skeleton)
