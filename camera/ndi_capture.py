"""
camera.ndi_capture
==================
NDI (Network Device Interface) video source support.

Uses the pure-ctypes wrapper in :mod:`camera.ndi_runtime` to talk
directly to the NDI runtime DLL shipped with **NDI Tools**.

No C++ compiler or ``ndi-python`` build is required — just install
NDI Tools from https://ndi.video/tools/

Each ``NDIStream`` behaves like a ``CameraStream`` — threaded,
with the same ``.read()`` interface.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import ndi_runtime

logger = logging.getLogger(__name__)


@dataclass
class NDIStream:
    """Threaded receiver for a single NDI source."""

    source_name: str = ""      # NDI source name (empty = first found)
    cam_id: int = 0
    width: int = 1280
    height: int = 720
    extra_ips: str = ""        # comma-separated IPs for targeted discovery

    # internal state
    _frame: Optional[np.ndarray] = field(default=None, repr=False)
    _timestamp: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _running: bool = field(default=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _recv: Optional[ndi_runtime.NDIReceiver] = field(default=None, repr=False)

    # monitoring stats
    _stats_fps: float = field(default=0.0, repr=False)
    _stats_latency_ms: float = field(default=0.0, repr=False)
    _stats_frame_count: int = field(default=0, repr=False)
    _stats_timer: float = field(default=0.0, repr=False)
    _stats_status: str = field(default="offline", repr=False)

    def start(self) -> None:
        """Find the NDI source and start receiving frames."""
        if not ndi_runtime.is_available():
            logger.error(
                "NDI runtime not found. Install NDI Tools from https://ndi.video/tools/"
            )
            return

        if not ndi_runtime.initialize():
            logger.error("NDI: failed to initialise runtime.")
            return

        # Find sources
        logger.info("NDI: searching for sources (extra_ips=%s)...", self.extra_ips or None)
        sources = ndi_runtime.find_sources(
            timeout_ms=5000,
            extra_ips=self.extra_ips or None,
        )

        if not sources:
            logger.warning("NDI: no sources found on the network.")
            return

        # Select source by name match (or first)
        selected = sources[0]
        if self.source_name:
            for src in sources:
                name = src.p_ndi_name.decode("utf-8", errors="replace") if src.p_ndi_name else ""
                if self.source_name.lower() in name.lower():
                    selected = src
                    break

        sel_name = selected.p_ndi_name.decode("utf-8", errors="replace") if selected.p_ndi_name else "?"
        logger.info("NDI cam %s: connecting to %s", self.cam_id, sel_name)

        self._recv = ndi_runtime.NDIReceiver()
        if not self._recv.connect(selected):
            logger.error("NDI cam %s: failed to create receiver.", self.cam_id)
            self._recv = None
            return

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("NDI cam %s: capture thread started.", self.cam_id)

    def stop(self) -> None:
        self._running = False
        self._stats_status = "offline"
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._recv is not None:
            self._recv.close()
            self._recv = None
        ndi_runtime.destroy()
        logger.info("NDI cam %s: stopped.", self.cam_id)

    def _capture_loop(self) -> None:
        assert self._recv is not None
        self._stats_timer = time.time()
        self._stats_frame_count = 0
        self._stats_status = "connecting"

        while self._running:
            vf = self._recv.capture_video(timeout_ms=100)
            if vf is None:
                time.sleep(0.001)
                continue

            try:
                h, w = vf.yres, vf.xres
                stride = vf.line_stride_in_bytes

                # Determine channel count from FourCC
                fourcc = vf.FourCC
                if fourcc in (
                    ndi_runtime.FOURCC_TYPE_BGRA,
                    ndi_runtime.FOURCC_TYPE_BGRX,
                    ndi_runtime.FOURCC_TYPE_RGBA,
                    ndi_runtime.FOURCC_TYPE_RGBX,
                ):
                    channels = 4
                else:
                    # UYVY or unknown — treat as 4-byte for safety
                    channels = 4

                # Copy pixel data from the native pointer
                expected = stride * h
                buf = (ctypes.c_uint8 * expected).from_address(
                    ctypes.addressof(vf.p_data.contents)
                )
                arr = np.ctypeslib.as_array(buf).reshape((h, stride))

                # Trim stride padding to actual pixel width
                pixel_bytes = w * channels
                arr = arr[:, :pixel_bytes].reshape((h, w, channels))

                # Convert to BGR
                if fourcc in (ndi_runtime.FOURCC_TYPE_BGRA, ndi_runtime.FOURCC_TYPE_BGRX):
                    frame = arr[:, :, :3].copy()
                elif fourcc in (ndi_runtime.FOURCC_TYPE_RGBA, ndi_runtime.FOURCC_TYPE_RGBX):
                    frame = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                else:
                    # UYVY → BGR
                    uyvy = arr[:, :w * 2].reshape((h, w, 2))
                    frame = cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)

                # Resize if needed
                if w != self.width or h != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))

                with self._lock:
                    self._frame = frame
                    self._timestamp = time.time()

                # Update stats
                now = time.time()
                self._stats_frame_count += 1
                elapsed = now - self._stats_timer
                if elapsed >= 1.0:
                    self._stats_fps = self._stats_frame_count / elapsed
                    self._stats_frame_count = 0
                    self._stats_timer = now
                self._stats_latency_ms = (now - self._timestamp) * 1000.0
                self._stats_status = "live"

            except Exception as exc:
                logger.warning("NDI cam %s: frame decode error: %s", self.cam_id, exc)
            finally:
                self._recv.free_video(vf)

    def read(self) -> tuple[Optional[np.ndarray], float]:
        """Return the latest frame and its timestamp (thread-safe)."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._timestamp

    @property
    def is_open(self) -> bool:
        return self._running and self._recv is not None and self._recv.is_connected

    @property
    def stats(self) -> dict:
        """Return current monitoring stats for this stream."""
        return {
            "fps": round(self._stats_fps, 1),
            "latency_ms": round(self._stats_latency_ms, 1),
            "status": self._stats_status if self._running else "offline",
            "resolution": f"{self.width}x{self.height}",
            "source": self.source_name or "NDI",
            "kind": "NDI",
        }
