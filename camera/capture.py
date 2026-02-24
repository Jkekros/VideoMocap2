"""
camera.capture
==============
Multi-camera video capture with synchronised frame retrieval.

Each camera runs in its own thread so that slow USB / network cameras
do not block the pipeline.  ``CameraManager`` orchestrates all cameras
and returns a dict of *{camera_id: frame}* each tick.
"""

from __future__ import annotations

import logging
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from .ndi_capture import NDIStream
from .video_file import VideoFileStream, is_video_file

logger = logging.getLogger(__name__)

_IS_WINDOWS = platform.system() == "Windows"


# ---------------------------------------------------------------------------
#  Single camera stream (threaded)
# ---------------------------------------------------------------------------
@dataclass
class CameraStream:
    """Threaded wrapper around ``cv2.VideoCapture``."""

    source: Union[int, str]
    cam_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30

    # ---- internal state (set after start) ----
    _cap: Optional[cv2.VideoCapture] = field(default=None, repr=False)
    _frame: Optional[np.ndarray] = field(default=None, repr=False)
    _timestamp: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _running: bool = field(default=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)

    # ---- monitoring stats ----
    _stats_fps: float = field(default=0.0, repr=False)
    _stats_latency_ms: float = field(default=0.0, repr=False)
    _stats_frame_count: int = field(default=0, repr=False)
    _stats_timer: float = field(default=0.0, repr=False)
    _stats_status: str = field(default="offline", repr=False)

    # ------------------------------------------------------------------
    def open(self, retries: int = 3, retry_delay: float = 0.5) -> bool:
        """
        Open the video source and apply resolution / fps settings.

        On Windows, uses DirectShow (CAP_DSHOW) for integer sources
        (USB webcams) — the default MSMF backend is unreliable.
        Retries a few times if the camera is temporarily busy
        (e.g. just released by another capture).
        """
        for attempt in range(1, retries + 1):
            if isinstance(self.source, int) and _IS_WINDOWS:
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            else:
                self._cap = cv2.VideoCapture(self.source)

            if self._cap.isOpened():
                break

            logger.warning(
                "Camera %s: open attempt %d/%d failed for source %s",
                self.cam_id, attempt, retries, self.source,
            )
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            if attempt < retries:
                time.sleep(retry_delay)

        if self._cap is None or not self._cap.isOpened():
            logger.error(
                "Camera %s: could not open source %s after %d attempts",
                self.cam_id, self.source, retries,
            )
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Camera %s opened: source=%s  resolution=%dx%d",
            self.cam_id, self.source, actual_w, actual_h,
        )
        return True

    # ------------------------------------------------------------------
    def start(self) -> None:
        """Begin background capture thread."""
        if self._cap is None or not self._cap.isOpened():
            if not self.open():
                logger.error("Camera %s: cannot start — open failed.", self.cam_id)
                return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("Camera %s: capture thread started.", self.cam_id)

    def stop(self) -> None:
        """Stop capture thread and release resources."""
        self._running = False
        self._stats_status = "offline"
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._cap is not None:
            self._cap.release()
        logger.info("Camera %s: stopped.", self.cam_id)

    # ------------------------------------------------------------------
    def _capture_loop(self) -> None:
        self._stats_timer = time.time()
        self._stats_frame_count = 0
        self._stats_status = "connecting"
        while self._running:
            if self._cap is None:
                break
            ret, frame = self._cap.read()
            if not ret:
                self._stats_status = "no signal"
                logger.warning("Camera %s: failed to read frame.", self.cam_id)
                time.sleep(0.01)
                continue
            now = time.time()
            with self._lock:
                self._frame = frame
                self._timestamp = now

            # Update FPS / latency stats
            self._stats_frame_count += 1
            elapsed = now - self._stats_timer
            if elapsed >= 1.0:
                self._stats_fps = self._stats_frame_count / elapsed
                self._stats_frame_count = 0
                self._stats_timer = now
            self._stats_latency_ms = 0.0  # local USB has negligible capture latency
            self._stats_status = "live"

    # ------------------------------------------------------------------
    def read(self) -> tuple[Optional[np.ndarray], float]:
        """Return the latest frame and its timestamp (thread-safe)."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._timestamp

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def stats(self) -> Dict[str, Any]:
        """Return current monitoring stats for this stream."""
        kind = "NDI" if isinstance(self.source, str) and str(self.source).startswith("ndi://") else (
            "RTSP" if isinstance(self.source, str) and str(self.source).startswith("rtsp") else "USB"
        )
        return {
            "fps": round(self._stats_fps, 1),
            "latency_ms": round(self._stats_latency_ms, 1),
            "status": self._stats_status if self._running else "offline",
            "resolution": f"{self.width}x{self.height}",
            "source": str(self.source),
            "kind": kind,
        }


# ---------------------------------------------------------------------------
#  Camera manager — orchestrates multiple streams
# ---------------------------------------------------------------------------
class CameraManager:
    """
    High-level manager that owns *N* ``CameraStream`` instances and
    provides a single ``grab_sync()`` call that returns frames from
    every active camera.
    """

    def __init__(
        self,
        sources: List[Union[int, str]],
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.streams: Dict[int, Any] = {}  # CameraStream, NDIStream, or VideoFileStream
        self._has_video_files = False
        for idx, src in enumerate(sources):
            if isinstance(src, str) and src.lower().startswith("ndi://"):
                # NDI source — format: "ndi://SourceName" or "ndi://" for auto
                ndi_name = src[6:]  # strip "ndi://"
                self.streams[idx] = NDIStream(
                    source_name=ndi_name, cam_id=idx,
                    width=width, height=height,
                )
            elif isinstance(src, str) and is_video_file(src):
                # Video file source
                self.streams[idx] = VideoFileStream(
                    source=src, cam_id=idx,
                    width=width, height=height,
                )
                self._has_video_files = True
            else:
                self.streams[idx] = CameraStream(
                    source=src, cam_id=idx,
                    width=width, height=height, fps=fps,
                )

    # ------------------------------------------------------------------
    def start_all(self) -> None:
        """Open and start every camera stream."""
        for stream in self.streams.values():
            stream.start()

    def stop_all(self) -> None:
        """Stop and release every camera stream."""
        for stream in self.streams.values():
            stream.stop()

    # ------------------------------------------------------------------
    def grab_sync(self) -> Dict[int, np.ndarray]:
        """
        Grab the latest frame from each camera.

        Returns
        -------
        dict
            ``{cam_id: np.ndarray}`` — only cameras that returned a
            valid frame are included.
        """
        frames: Dict[int, np.ndarray] = {}
        for cam_id, stream in self.streams.items():
            frame, _ts = stream.read()
            if frame is not None:
                frames[cam_id] = frame
        return frames

    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[int, Dict[str, Any]]:
        """Return monitoring stats for all streams: ``{cam_id: stats_dict}``."""
        return {cam_id: stream.stats for cam_id, stream in self.streams.items()}

    @property
    def has_video_files(self) -> bool:
        """True if at least one source is a video file."""
        return self._has_video_files

    def get_video_streams(self) -> Dict[int, "VideoFileStream"]:
        """Return only the video-file streams."""
        return {
            cid: s for cid, s in self.streams.items()
            if isinstance(s, VideoFileStream)
        }

    # ------------------------------------------------------------------
    #  Video player bulk controls (affect all video-file streams)
    # ------------------------------------------------------------------
    def video_set_paused(self, paused: bool) -> None:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                s.set_paused(paused)

    def video_toggle_pause(self) -> None:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                s.toggle_pause()

    def video_seek(self, ratio: float) -> None:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                s.seek(ratio)

    def video_set_speed(self, speed: float) -> None:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                s.set_speed(speed)

    def video_set_loop(self, loop: bool) -> None:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                s.set_loop(loop)

    def video_position(self) -> tuple:
        """Return (position_sec, duration_sec, ratio) from the first video stream."""
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                return s.position_sec, s.duration_sec, s.position_ratio
        return 0.0, 0.0, 0.0

    def video_is_paused(self) -> bool:
        for s in self.streams.values():
            if isinstance(s, VideoFileStream):
                return s.paused
        return False

    # ------------------------------------------------------------------
    @property
    def num_cameras(self) -> int:
        return len(self.streams)

    def __enter__(self):
        self.start_all()
        return self

    def __exit__(self, *_: Any):
        self.stop_all()
