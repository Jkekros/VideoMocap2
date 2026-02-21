"""
camera.discovery
================
Detect available cameras on the local machine and network.

Scans for:
* USB / DirectShow webcams (OpenCV index probing)
* NDI sources (via NDI Tools runtime DLL)
* RTSP streams (user-supplied, with connectivity check)
"""

from __future__ import annotations

import logging
import socket
import threading
from dataclasses import dataclass
from typing import List, Optional

import cv2

logger = logging.getLogger(__name__)


@dataclass
class CameraInfo:
    """Describes a discovered camera source."""
    source: str          # e.g. "0", "1", "ndi://CamA", "rtsp://..."
    name: str            # human-readable label
    kind: str            # "usb" | "ndi" | "rtsp"
    resolution: str = "" # e.g. "1280x720"
    status: str = "ok"   # "ok" | "unreachable"

    @property
    def source_for_config(self) -> object:
        """Return the value to put in config.yaml sources list."""
        if self.kind == "usb":
            return int(self.source)
        return self.source


# ---------------------------------------------------------------------------
#  USB webcam detection
# ---------------------------------------------------------------------------
def detect_usb_cameras(max_index: int = 8) -> List[CameraInfo]:
    """Probe OpenCV indices 0..max_index-1 for working webcams."""
    found: List[CameraInfo] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            found.append(CameraInfo(
                source=str(idx),
                name=f"USB Camera {idx}",
                kind="usb",
                resolution=f"{w}x{h}",
            ))
        else:
            if cap is not None:
                cap.release()
    logger.info("USB scan: found %d camera(s)", len(found))
    return found


# ---------------------------------------------------------------------------
#  NDI source detection
# ---------------------------------------------------------------------------
def detect_ndi_sources(
    timeout_ms: int = 5000,
    extra_ips: Optional[str] = None,
) -> List[CameraInfo]:
    """
    Scan the local network for NDI sources.

    Parameters
    ----------
    timeout_ms : int
        Scan duration in milliseconds.
    extra_ips : str or None
        Comma-separated IP addresses to probe in addition to
        mDNS auto-discovery (e.g. ``"192.168.1.50,10.0.0.22"``).
    """
    from . import ndi_runtime

    found: List[CameraInfo] = []

    if not ndi_runtime.is_available():
        logger.debug("NDI scan skipped — NDI runtime not found.")
        return found

    if not ndi_runtime.initialize():
        logger.warning("NDI: runtime init failed.")
        return found

    sources = ndi_runtime.find_sources(
        timeout_ms=timeout_ms, extra_ips=extra_ips
    )

    for src in sources:
        name = src.p_ndi_name.decode("utf-8", errors="replace") if src.p_ndi_name else "unknown"
        url = src.p_url_address.decode("utf-8", errors="replace") if src.p_url_address else ""
        found.append(CameraInfo(
            source=f"ndi://{name}",
            name=name,
            kind="ndi",
            resolution=url,
        ))

    ndi_runtime.destroy()
    logger.info("NDI scan: found %d source(s) (extra_ips=%s)", len(found), extra_ips)
    return found


# ---------------------------------------------------------------------------
#  RTSP reachability check
# ---------------------------------------------------------------------------
def check_rtsp_source(url: str, timeout: float = 3.0) -> CameraInfo:
    """Try to open an RTSP URL and report whether it's reachable."""
    info = CameraInfo(source=url, name=url, kind="rtsp")
    cap = cv2.VideoCapture(url)
    if cap is not None and cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        info.resolution = f"{w}x{h}"
        info.status = "ok"
        cap.release()
    else:
        info.status = "unreachable"
        if cap is not None:
            cap.release()
    return info


# ---------------------------------------------------------------------------
#  Full scan (all types)
# ---------------------------------------------------------------------------
def discover_all(
    max_usb: int = 8,
    ndi_timeout_ms: int = 5000,
    ndi_extra_ips: Optional[str] = None,
    rtsp_urls: Optional[List[str]] = None,
) -> List[CameraInfo]:
    """
    Run all discovery methods and return a combined list.

    Parameters
    ----------
    max_usb : int
        Maximum USB index to probe.
    ndi_timeout_ms : int
        How long to wait for NDI sources.
    rtsp_urls : list[str] or None
        Pre-known RTSP URLs to check reachability for.
    """
    results: List[CameraInfo] = []

    # USB + NDI in parallel
    usb_result: List[CameraInfo] = []
    ndi_result: List[CameraInfo] = []

    def _scan_usb():
        nonlocal usb_result
        usb_result = detect_usb_cameras(max_usb)

    def _scan_ndi():
        nonlocal ndi_result
        ndi_result = detect_ndi_sources(ndi_timeout_ms, extra_ips=ndi_extra_ips)

    t_usb = threading.Thread(target=_scan_usb)
    t_ndi = threading.Thread(target=_scan_ndi)
    t_usb.start()
    t_ndi.start()
    t_usb.join()
    t_ndi.join()

    results.extend(usb_result)
    results.extend(ndi_result)

    # RTSP (sequential, each has its own timeout via OpenCV)
    for url in (rtsp_urls or []):
        results.append(check_rtsp_source(url))

    return results
