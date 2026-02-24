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
from camera.recorder import VideoRecorder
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

        # Frame cap (0 = unlimited)
        self._max_fps: float = float(cam_cfg.get("max_fps", 0))
        self._min_frame_interval: float = (
            1.0 / self._max_fps if self._max_fps > 0 else 0.0
        )

        # ---- Video recorder ----
        rec_cfg = config.get("recording", {})
        self.recorder = VideoRecorder(
            output_dir=rec_cfg.get("output_dir", "recordings"),
            fps=cam_cfg.get("fps", 30),
            fourcc=rec_cfg.get("fourcc", "mp4v"),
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
        if self.recorder.is_recording:
            self.recorder.stop()
        self.camera_mgr.stop_all()
        if self.glove_receiver:
            self.glove_receiver.stop()
        if self.livelink:
            self.livelink.close()
        logger.info("Pipeline stopped.")

    # ------------------------------------------------------------------
    def set_max_fps(self, max_fps: float) -> None:
        """Change the frame cap at runtime (0 = unlimited)."""
        self._max_fps = float(max_fps)
        self._min_frame_interval = 1.0 / self._max_fps if self._max_fps > 0 else 0.0
        logger.info("Frame cap set to %s FPS", self._max_fps if self._max_fps > 0 else "unlimited")

    # ------------------------------------------------------------------
    #  Calibration
    # ------------------------------------------------------------------
    def reload_calibration(self, calib_path: str) -> None:
        """Load (or reload) calibration data and push it to the processor."""
        try:
            self.calibration = load_calibration(calib_path)
            self.processor.calibration = self.calibration
            logger.info(
                "Calibration loaded: %d cameras from %s",
                self.calibration.num_cameras, calib_path,
            )
        except Exception as exc:
            logger.error("Failed to reload calibration: %s", exc)

    # ------------------------------------------------------------------
    #  Recording controls
    # ------------------------------------------------------------------
    def start_recording(self) -> None:
        cam_ids = list(self.camera_mgr.streams.keys())
        self.recorder.start(camera_ids=cam_ids)
        logger.info("Recording started for cameras: %s", cam_ids)

    def stop_recording(self) -> dict:
        paths = self.recorder.stop()
        logger.info("Recording stopped. Files: %s", paths)
        return paths

    # ------------------------------------------------------------------
    #  Video player controls (delegated to CameraManager)
    # ------------------------------------------------------------------
    @property
    def has_video_files(self) -> bool:
        return self.camera_mgr.has_video_files

    def video_play_pause(self) -> None:
        self.camera_mgr.video_toggle_pause()

    def video_seek(self, ratio: float) -> None:
        self.camera_mgr.video_seek(ratio)

    def video_set_speed(self, speed: float) -> None:
        self.camera_mgr.video_set_speed(speed)

    def video_set_loop(self, loop: bool) -> None:
        self.camera_mgr.video_set_loop(loop)

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        """Main capture → process → send loop (runs in worker thread)."""
        _empty_count = 0
        _last_frame_time = 0.0
        while self._running:
            try:
                # Frame-cap throttle
                if self._min_frame_interval > 0:
                    now = time.time()
                    wait = self._min_frame_interval - (now - _last_frame_time)
                    if wait > 0:
                        time.sleep(wait)
                    _last_frame_time = time.time()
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

                # Write frames to recorder (if recording)
                if self.recorder.is_recording:
                    try:
                        self.recorder.write_frames(frames)
                        if self.ui:
                            self.ui.set_rec_elapsed(self.recorder.elapsed_sec)
                    except Exception as rec_err:
                        logger.error("Pipeline: recording error: %s", rec_err, exc_info=True)

                # Update video player state in UI
                if self.ui and self.camera_mgr.has_video_files:
                    try:
                        pos, dur, ratio = self.camera_mgr.video_position()
                        paused = self.camera_mgr.video_is_paused()
                        self.ui.update_player_state(pos, dur, ratio, paused)
                    except Exception:
                        pass

                # Mocap processing
                try:
                    self.processor.process_frames(frames)
                    # Push per-camera 2D detections to UI for skeleton overlay
                    if self.ui and self.processor.last_detections_2d:
                        self.ui.push_detections_2d(self.processor.last_detections_2d)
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
