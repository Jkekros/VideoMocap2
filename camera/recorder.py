"""
camera.recorder
===============
Multi-camera video recorder.

Records frames from all active cameras to individual video files.
Output files are named ``<output_dir>/<timestamp>_cam<id>.mp4``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default codec / container
_DEFAULT_FOURCC = "mp4v"
_DEFAULT_EXT = ".mp4"


class VideoRecorder:
    """
    Records frames from multiple cameras simultaneously.

    Usage::

        rec = VideoRecorder(output_dir="recordings", fps=30)
        rec.start(camera_ids=[0, 1, 2])
        # in the pipeline loop:
        rec.write_frames(frames)   # {cam_id: np.ndarray}
        # when done:
        rec.stop()
    """

    def __init__(
        self,
        output_dir: str = "recordings",
        fps: float = 30.0,
        fourcc: str = _DEFAULT_FOURCC,
    ) -> None:
        self.output_dir = output_dir
        self.fps = fps
        self.fourcc = fourcc

        self._writers: Dict[int, cv2.VideoWriter] = {}
        self._file_paths: Dict[int, str] = {}
        self._frame_counts: Dict[int, int] = {}
        self._lock = threading.Lock()
        self._recording = False
        self._start_time: float = 0.0

    # ------------------------------------------------------------------
    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def elapsed_sec(self) -> float:
        if not self._recording:
            return 0.0
        return time.time() - self._start_time

    @property
    def file_paths(self) -> Dict[int, str]:
        """Return ``{cam_id: output_path}`` for the current recording session."""
        return dict(self._file_paths)

    @property
    def frame_counts(self) -> Dict[int, int]:
        return dict(self._frame_counts)

    # ------------------------------------------------------------------
    def start(self, camera_ids: list[int], resolutions: Optional[Dict[int, tuple]] = None) -> None:
        """
        Begin recording for the given camera IDs.

        Parameters
        ----------
        camera_ids : list[int]
            IDs of cameras to record.
        resolutions : dict, optional
            ``{cam_id: (width, height)}``.  If not supplied, auto-detected
            on first frame for each camera.
        """
        if self._recording:
            logger.warning("VideoRecorder: already recording — stop first.")
            return

        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._writers.clear()
        self._file_paths.clear()
        self._frame_counts.clear()
        self._pending_ids = set(camera_ids)  # writers created lazily on first frame
        self._resolutions = resolutions or {}
        self._timestamp_prefix = timestamp
        self._recording = True
        self._start_time = time.time()

        logger.info(
            "VideoRecorder: started — %d cameras, output=%s",
            len(camera_ids), self.output_dir,
        )

    def stop(self) -> Dict[int, str]:
        """
        Stop recording and close all video writers.

        Returns
        -------
        dict
            ``{cam_id: output_file_path}`` for the files just written.
        """
        if not self._recording:
            return {}

        self._recording = False
        with self._lock:
            for cam_id, writer in self._writers.items():
                writer.release()
                fc = self._frame_counts.get(cam_id, 0)
                logger.info(
                    "VideoRecorder: cam %d → %s  (%d frames)",
                    cam_id, self._file_paths.get(cam_id, "?"), fc,
                )
            paths = dict(self._file_paths)
            self._writers.clear()
        return paths

    # ------------------------------------------------------------------
    def write_frames(self, frames: Dict[int, np.ndarray]) -> None:
        """
        Write one set of frames (one per camera) to the corresponding
        video files.  Call this every pipeline iteration while recording.
        """
        if not self._recording:
            return
        with self._lock:
            for cam_id, frame in frames.items():
                # Lazily create the writer on first frame
                if cam_id not in self._writers and cam_id in self._pending_ids:
                    h, w = frame.shape[:2]
                    self._create_writer(cam_id, w, h)
                    self._pending_ids.discard(cam_id)

                writer = self._writers.get(cam_id)
                if writer is not None:
                    writer.write(frame)
                    self._frame_counts[cam_id] = self._frame_counts.get(cam_id, 0) + 1

    # ------------------------------------------------------------------
    def _create_writer(self, cam_id: int, width: int, height: int) -> None:
        filename = f"{self._timestamp_prefix}_cam{cam_id}{_DEFAULT_EXT}"
        filepath = os.path.join(self.output_dir, filename)
        fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
        writer = cv2.VideoWriter(filepath, fourcc, self.fps, (width, height))
        if not writer.isOpened():
            logger.error("VideoRecorder: failed to create writer for cam %d: %s", cam_id, filepath)
            return
        self._writers[cam_id] = writer
        self._file_paths[cam_id] = filepath
        self._frame_counts[cam_id] = 0
        logger.info("VideoRecorder: cam %d → %s  (%dx%d @ %.1f fps)", cam_id, filepath, width, height, self.fps)
