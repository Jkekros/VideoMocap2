"""
camera.video_file
=================
Video-file playback stream with player controls (play/pause/seek/speed).

Used as a drop-in replacement for CameraStream when the source is a
video file on disk.  The playback thread respects the file's native
FPS (adjusted by the *speed* multiplier) so that motion looks correct.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Video file extensions we recognise
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".3gp",
}


def is_video_file(source: str) -> bool:
    """Return *True* if *source* looks like a path to a video file."""
    if not isinstance(source, str):
        return False
    # Strip file:// prefix if present
    path = source
    if path.lower().startswith("file://"):
        path = path[7:]
    _, ext = os.path.splitext(path)
    return ext.lower() in VIDEO_EXTENSIONS


def resolve_video_path(source: str) -> str:
    """Strip ``file://`` prefix if present and return a plain path."""
    if source.lower().startswith("file://"):
        return source[7:]
    return source


@dataclass
class VideoFileStream:
    """
    Threaded video-file reader with playback controls.

    The stream exposes the same ``start() / stop() / read() / stats``
    interface as :class:`CameraStream` so it can be managed by
    :class:`CameraManager` transparently.
    """

    source: str          # file path (may begin with file://)
    cam_id: int = 0
    width: int = 1280
    height: int = 720

    # ---- playback state ----
    _cap: Optional[cv2.VideoCapture] = field(default=None, repr=False)
    _frame: Optional[np.ndarray] = field(default=None, repr=False)
    _timestamp: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _running: bool = field(default=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)

    # ---- player controls ----
    _paused: bool = field(default=False, repr=False)
    _speed: float = field(default=1.0, repr=False)
    _seek_target: Optional[float] = field(default=None, repr=False)  # 0..1 ratio
    _loop: bool = field(default=True, repr=False)

    # ---- file metadata (set after open) ----
    _file_fps: float = field(default=30.0, repr=False)
    _total_frames: int = field(default=0, repr=False)
    _current_frame_idx: int = field(default=0, repr=False)
    _duration_sec: float = field(default=0.0, repr=False)

    # ---- monitoring stats ----
    _stats_fps: float = field(default=0.0, repr=False)
    _stats_latency_ms: float = field(default=0.0, repr=False)
    _stats_frame_count: int = field(default=0, repr=False)
    _stats_timer: float = field(default=0.0, repr=False)
    _stats_status: str = field(default="offline", repr=False)

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------
    def open(self) -> bool:
        path = resolve_video_path(self.source)
        if not os.path.isfile(path):
            logger.error("VideoFileStream %s: file not found: %s", self.cam_id, path)
            return False
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            logger.error("VideoFileStream %s: cannot open %s", self.cam_id, path)
            return False

        self._file_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._duration_sec = self._total_frames / self._file_fps if self._file_fps > 0 else 0.0
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = actual_w
        self.height = actual_h
        logger.info(
            "VideoFileStream %s: opened %s  %dx%d  %.1f fps  %d frames (%.1fs)",
            self.cam_id, path, actual_w, actual_h,
            self._file_fps, self._total_frames, self._duration_sec,
        )
        return True

    def start(self) -> None:
        if self._cap is None or not self._cap.isOpened():
            if not self.open():
                logger.error("VideoFileStream %s: cannot start — open failed.", self.cam_id)
                return
        self._running = True
        self._paused = False
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()
        logger.info("VideoFileStream %s: playback started.", self.cam_id)

    def stop(self) -> None:
        self._running = False
        self._stats_status = "offline"
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("VideoFileStream %s: stopped.", self.cam_id)

    # ------------------------------------------------------------------
    #  Player controls
    # ------------------------------------------------------------------
    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self._stats_status = "paused" if paused else "playing"

    def toggle_pause(self) -> None:
        self.set_paused(not self._paused)

    def seek(self, ratio: float) -> None:
        """Seek to a position given as a 0…1 ratio of total duration."""
        self._seek_target = max(0.0, min(1.0, ratio))

    def seek_seconds(self, seconds: float) -> None:
        """Seek to an absolute time in seconds."""
        if self._duration_sec > 0:
            self.seek(seconds / self._duration_sec)

    def set_speed(self, speed: float) -> None:
        """Set playback speed multiplier (e.g. 0.5 = half speed, 2.0 = double)."""
        self._speed = max(0.1, min(8.0, speed))

    def set_loop(self, loop: bool) -> None:
        self._loop = loop

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def looping(self) -> bool:
        return self._loop

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    @property
    def position_sec(self) -> float:
        if self._file_fps > 0:
            return self._current_frame_idx / self._file_fps
        return 0.0

    @property
    def position_ratio(self) -> float:
        if self._total_frames > 0:
            return self._current_frame_idx / self._total_frames
        return 0.0

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def current_frame_idx(self) -> int:
        return self._current_frame_idx

    # ------------------------------------------------------------------
    #  Playback thread
    # ------------------------------------------------------------------
    def _playback_loop(self) -> None:
        self._stats_timer = time.time()
        self._stats_frame_count = 0
        self._stats_status = "playing"
        frame_interval = 1.0 / self._file_fps if self._file_fps > 0 else 1.0 / 30.0

        while self._running:
            # Handle seek
            if self._seek_target is not None:
                target_frame = int(self._seek_target * self._total_frames)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                self._current_frame_idx = target_frame
                self._seek_target = None

            # Paused — hold last frame
            if self._paused:
                time.sleep(0.03)
                continue

            # Read next frame
            ret, frame = self._cap.read()
            if not ret:
                if self._loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._current_frame_idx = 0
                    continue
                else:
                    self._stats_status = "ended"
                    # Hold at last frame
                    while self._running and not self._paused and self._seek_target is None:
                        time.sleep(0.05)
                    continue

            now = time.time()
            self._current_frame_idx = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

            with self._lock:
                self._frame = frame
                self._timestamp = now

            # Stats
            self._stats_frame_count += 1
            elapsed = now - self._stats_timer
            if elapsed >= 1.0:
                self._stats_fps = self._stats_frame_count / elapsed
                self._stats_frame_count = 0
                self._stats_timer = now
            self._stats_status = "playing"

            # Pace playback at native FPS adjusted by speed
            sleep_time = frame_interval / self._speed
            if sleep_time > 0.001:
                time.sleep(sleep_time)

    # ------------------------------------------------------------------
    #  Read interface (same as CameraStream)
    # ------------------------------------------------------------------
    def read(self) -> tuple:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._timestamp

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def stats(self) -> Dict[str, Any]:
        pos_str = ""
        if self._duration_sec > 0:
            pos_m, pos_s = divmod(int(self.position_sec), 60)
            dur_m, dur_s = divmod(int(self._duration_sec), 60)
            pos_str = f"{pos_m}:{pos_s:02d}/{dur_m}:{dur_s:02d}"
        return {
            "fps": round(self._stats_fps, 1),
            "latency_ms": 0.0,
            "status": self._stats_status if self._running else "offline",
            "resolution": f"{self.width}x{self.height}",
            "source": os.path.basename(resolve_video_path(self.source)),
            "kind": "File",
            "position": pos_str,
            "speed": self._speed,
        }
