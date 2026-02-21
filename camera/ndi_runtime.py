"""
camera.ndi_runtime
==================
Pure-ctypes wrapper for the NDI® runtime DLL.

Only requires **NDI Tools** (or the NDI SDK) to be installed — the
``Processing.NDI.Lib.x64.dll`` that ships with the runtime is loaded
directly via :mod:`ctypes`.  No C++ compiler or ``ndi-python`` needed.

Download NDI Tools free from https://ndi.video/tools/
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import platform
from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_float,
    c_int32,
    c_int64,
    c_uint8,
    c_uint32,
    c_void_p,
)
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── NDI constants ─────────────────────────────────────────────────────────

# Frame types returned by recv_capture_v2
FRAME_TYPE_NONE: int = 0
FRAME_TYPE_VIDEO: int = 1
FRAME_TYPE_AUDIO: int = 2
FRAME_TYPE_METADATA: int = 3
FRAME_TYPE_ERROR: int = 4
FRAME_TYPE_STATUS_CHANGE: int = 100

# Colour formats for recv_create_v3
RECV_COLOR_FORMAT_BGRX_BGRA: int = 0
RECV_COLOR_FORMAT_UYVY_BGRA: int = 1
RECV_COLOR_FORMAT_RGBX_RGBA: int = 2
RECV_COLOR_FORMAT_UYVY_RGBA: int = 3
RECV_COLOR_FORMAT_FASTEST: int = 100
RECV_COLOR_FORMAT_BEST: int = 101

# Bandwidth
RECV_BANDWIDTH_METADATA_ONLY: int = -10
RECV_BANDWIDTH_AUDIO_ONLY: int = 10
RECV_BANDWIDTH_LOWEST: int = 0
RECV_BANDWIDTH_HIGHEST: int = 100

# FourCC video types (the ones we care about)
FOURCC_TYPE_UYVY: int = 0x59565955  # 'UYVY'
FOURCC_TYPE_BGRA: int = 0x41524742  # 'BGRA'
FOURCC_TYPE_BGRX: int = 0x58524742  # 'BGRX'
FOURCC_TYPE_RGBA: int = 0x41424752  # 'RGBA'
FOURCC_TYPE_RGBX: int = 0x58424752  # 'RGBX'

# ── NDI C structures ─────────────────────────────────────────────────────

class NDIlib_source_t(Structure):
    """Maps to ``NDIlib_source_t``."""
    _fields_ = [
        ("p_ndi_name", c_char_p),
        ("p_url_address", c_char_p),
    ]


class NDIlib_find_create_t(Structure):
    """Maps to ``NDIlib_find_create_t``."""
    _fields_ = [
        ("show_local_sources", c_bool),
        ("p_groups", c_char_p),
        ("p_extra_ips", c_char_p),
    ]


class NDIlib_recv_create_v3_t(Structure):
    """Maps to ``NDIlib_recv_create_v3_t``."""
    _fields_ = [
        ("source_to_connect_to", NDIlib_source_t),
        ("color_format", c_int32),
        ("bandwidth", c_int32),
        ("allow_video_fields", c_bool),
        ("p_ndi_recv_name", c_char_p),
    ]


class NDIlib_video_frame_v2_t(Structure):
    """Maps to ``NDIlib_video_frame_v2_t``."""
    _fields_ = [
        ("xres", c_int32),
        ("yres", c_int32),
        ("FourCC", c_int32),
        ("frame_rate_N", c_int32),
        ("frame_rate_D", c_int32),
        ("picture_aspect_ratio", c_float),
        ("frame_format_type", c_int32),
        ("timecode", c_int64),
        ("p_data", POINTER(c_uint8)),
        ("line_stride_in_bytes", c_int32),
        ("p_metadata", c_char_p),
        ("timestamp", c_int64),
    ]


# ── DLL loading ───────────────────────────────────────────────────────────

_ndi_dll: Optional[ctypes.CDLL] = None
_NDI_AVAILABLE: bool = False


def _find_ndi_dll_path() -> Optional[str]:
    """Locate the NDI runtime library on the current system."""
    system = platform.system()

    if system == "Windows":
        # Try environment variables set by NDI installer
        for env_var in (
            "NDI_RUNTIME_DIR_V6",
            "NDI_RUNTIME_DIR_V5",
            "NDI_RUNTIME_DIR_V4",
        ):
            runtime_dir = os.environ.get(env_var)
            if runtime_dir:
                dll_path = os.path.join(runtime_dir, "Processing.NDI.Lib.x64.dll")
                if os.path.isfile(dll_path):
                    return dll_path

        # Common fallback paths
        for prog_dir in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ):
            for sub in (
                r"NDI\NDI 6 Tools\Runtime",
                r"NDI\NDI 6 Runtime\v6",
                r"NDI\NDI 5 Tools\Runtime",
                r"NDI\NDI 5 Tools\Runtime\v5",
                r"NDI\NDI 5 Runtime\v5",
                r"NDI\NDI Runtime\v5",
            ):
                dll_path = os.path.join(prog_dir, sub, "Processing.NDI.Lib.x64.dll")
                if os.path.isfile(dll_path):
                    return dll_path

    elif system == "Linux":
        lib = ctypes.util.find_library("ndi")
        if lib:
            return lib
        for path in (
            "/usr/lib/libndi.so",
            "/usr/lib/x86_64-linux-gnu/libndi.so",
            "/usr/local/lib/libndi.so",
        ):
            if os.path.isfile(path):
                return path

    elif system == "Darwin":
        lib = ctypes.util.find_library("ndi")
        if lib:
            return lib
        mac_path = "/usr/local/lib/libndi.dylib"
        if os.path.isfile(mac_path):
            return mac_path

    return None


def _load_dll() -> Optional[ctypes.CDLL]:
    """Load the NDI runtime DLL and bind function signatures."""
    global _ndi_dll, _NDI_AVAILABLE

    if _ndi_dll is not None:
        return _ndi_dll

    dll_path = _find_ndi_dll_path()
    if dll_path is None:
        logger.info(
            "NDI runtime not found. Install NDI Tools from https://ndi.video/tools/"
        )
        return None

    try:
        dll = ctypes.CDLL(dll_path)
    except OSError as exc:
        logger.warning("Failed to load NDI DLL at %s: %s", dll_path, exc)
        return None

    logger.info("Loaded NDI runtime from %s", dll_path)

    # ── Bind function signatures ──────────────────────────────────────
    # NDIlib_initialize
    dll.NDIlib_initialize.restype = c_bool
    dll.NDIlib_initialize.argtypes = []

    # NDIlib_destroy
    dll.NDIlib_destroy.restype = None
    dll.NDIlib_destroy.argtypes = []

    # NDIlib_find_create_v2
    dll.NDIlib_find_create_v2.restype = c_void_p
    dll.NDIlib_find_create_v2.argtypes = [POINTER(NDIlib_find_create_t)]

    # NDIlib_find_destroy
    dll.NDIlib_find_destroy.restype = None
    dll.NDIlib_find_destroy.argtypes = [c_void_p]

    # NDIlib_find_wait_for_sources
    dll.NDIlib_find_wait_for_sources.restype = c_bool
    dll.NDIlib_find_wait_for_sources.argtypes = [c_void_p, c_uint32]

    # NDIlib_find_get_current_sources
    dll.NDIlib_find_get_current_sources.restype = POINTER(NDIlib_source_t)
    dll.NDIlib_find_get_current_sources.argtypes = [
        c_void_p,
        POINTER(c_uint32),
    ]

    # NDIlib_recv_create_v3
    dll.NDIlib_recv_create_v3.restype = c_void_p
    dll.NDIlib_recv_create_v3.argtypes = [POINTER(NDIlib_recv_create_v3_t)]

    # NDIlib_recv_destroy
    dll.NDIlib_recv_destroy.restype = None
    dll.NDIlib_recv_destroy.argtypes = [c_void_p]

    # NDIlib_recv_connect
    dll.NDIlib_recv_connect.restype = None
    dll.NDIlib_recv_connect.argtypes = [c_void_p, POINTER(NDIlib_source_t)]

    # NDIlib_recv_capture_v2
    dll.NDIlib_recv_capture_v2.restype = c_int32
    dll.NDIlib_recv_capture_v2.argtypes = [
        c_void_p,                              # recv instance
        POINTER(NDIlib_video_frame_v2_t),      # video (or NULL)
        c_void_p,                              # audio (NULL — unused)
        c_void_p,                              # metadata (NULL — unused)
        c_uint32,                              # timeout_in_ms
    ]

    # NDIlib_recv_free_video_v2
    dll.NDIlib_recv_free_video_v2.restype = None
    dll.NDIlib_recv_free_video_v2.argtypes = [
        c_void_p,
        POINTER(NDIlib_video_frame_v2_t),
    ]

    _ndi_dll = dll
    _NDI_AVAILABLE = True
    return dll


# ── Public helpers ────────────────────────────────────────────────────────

def is_available() -> bool:
    """Return *True* if the NDI runtime DLL can be loaded."""
    if _ndi_dll is not None:
        return True
    return _load_dll() is not None


def initialize() -> bool:
    """Call ``NDIlib_initialize``.  Returns *False* on failure."""
    dll = _load_dll()
    if dll is None:
        return False
    return bool(dll.NDIlib_initialize())


def destroy() -> None:
    """Call ``NDIlib_destroy``."""
    if _ndi_dll is not None:
        _ndi_dll.NDIlib_destroy()


# ── Finder ────────────────────────────────────────────────────────────────

def find_sources(
    timeout_ms: int = 5000,
    extra_ips: Optional[str] = None,
) -> List[NDIlib_source_t]:
    """
    Discover NDI sources on the network.

    Polls repeatedly for *timeout_ms* milliseconds so that late-
    announcing sources are not missed.  Returns a **list of copied**
    ``NDIlib_source_t`` so the caller does not need to worry about
    the finder lifetime.

    Parameters
    ----------
    timeout_ms : int
        Total time budget for discovery (default 5 000 ms).
    extra_ips : str or None
        Comma-separated list of additional IP addresses to query
        (e.g. ``"192.168.1.50,10.0.0.100"``).
    """
    import time as _time

    dll = _load_dll()
    if dll is None:
        return []

    create_desc = NDIlib_find_create_t(
        show_local_sources=True,
        p_groups=None,
        p_extra_ips=extra_ips.encode("utf-8") if extra_ips else None,
    )
    finder = dll.NDIlib_find_create_v2(ctypes.byref(create_desc))
    if not finder:
        return []

    # NDI source discovery is asynchronous — poll repeatedly until the
    # timeout expires so that sources that advertise slowly are caught.
    deadline = _time.monotonic() + timeout_ms / 1000.0
    seen_names: set[bytes] = set()
    result: List[NDIlib_source_t] = []

    while _time.monotonic() < deadline:
        remaining = max(1, int((deadline - _time.monotonic()) * 1000))
        poll_ms = min(remaining, 1500)  # poll in <= 1.5 s chunks
        dll.NDIlib_find_wait_for_sources(finder, c_uint32(poll_ms))

        num_sources = c_uint32(0)
        sources_ptr = dll.NDIlib_find_get_current_sources(
            finder, ctypes.byref(num_sources)
        )

        for i in range(num_sources.value):
            src = sources_ptr[i]
            name = src.p_ndi_name
            if name and name not in seen_names:
                seen_names.add(name)
                result.append(NDIlib_source_t(
                    p_ndi_name=name,
                    p_url_address=src.p_url_address,
                ))

    dll.NDIlib_find_destroy(finder)
    logger.info("NDI find_sources: discovered %d source(s)", len(result))
    return result


# ── Receiver ──────────────────────────────────────────────────────────────

class NDIReceiver:
    """
    High-level wrapper around a single NDI receiver instance.

    Usage::

        recv = NDIReceiver()
        if recv.connect(source):
            while running:
                frame = recv.capture_video(timeout_ms=100)
                if frame is not None:
                    # frame is NDIlib_video_frame_v2_t with valid p_data
                    ...
                    recv.free_video(frame)
            recv.close()
    """

    def __init__(self) -> None:
        self._dll = _load_dll()
        self._handle: Optional[int] = None

    # ------------------------------------------------------------------ #
    def connect(self, source: NDIlib_source_t) -> bool:
        """Create a receiver and connect to *source*.  Return *True* on success."""
        if self._dll is None:
            return False

        settings = NDIlib_recv_create_v3_t()
        settings.source_to_connect_to = source
        settings.color_format = RECV_COLOR_FORMAT_BGRX_BGRA
        settings.bandwidth = RECV_BANDWIDTH_HIGHEST
        settings.allow_video_fields = True
        settings.p_ndi_recv_name = b"VideoMocap"

        self._handle = self._dll.NDIlib_recv_create_v3(ctypes.byref(settings))
        if not self._handle:
            logger.error("NDI: failed to create receiver.")
            return False

        self._dll.NDIlib_recv_connect(self._handle, ctypes.byref(source))
        return True

    # ------------------------------------------------------------------ #
    def connect_by_url(self, ip: str, name: str = "") -> bool:
        """
        Connect to an NDI source by its IP address (and optional port).

        This constructs an ``NDIlib_source_t`` with *p_url_address* set
        to the given IP so that the receiver connects directly without
        relying on mDNS discovery.

        Parameters
        ----------
        ip : str
            IP address (or ``ip:port``) of the NDI sender.
        name : str
            Display name for the source. If empty, uses the IP.
        """
        if self._dll is None:
            return False

        ndi_name = (name or ip).encode("utf-8")
        # NDI URL format: "<ip>:<port>" — default NDI port is 5960
        url = ip.encode("utf-8")

        source = NDIlib_source_t(
            p_ndi_name=ndi_name,
            p_url_address=url,
        )
        return self.connect(source)

    # ------------------------------------------------------------------ #
    def capture_video(
        self, timeout_ms: int = 100
    ) -> Optional[NDIlib_video_frame_v2_t]:
        """
        Wait up to *timeout_ms* for a video frame.

        Returns a ``NDIlib_video_frame_v2_t`` whose ``p_data`` is valid,
        or *None* if no video arrived.  **Caller must call**
        :meth:`free_video` when done with the frame.
        """
        if self._dll is None or self._handle is None:
            return None

        vf = NDIlib_video_frame_v2_t()
        frame_type = self._dll.NDIlib_recv_capture_v2(
            self._handle,
            ctypes.byref(vf),
            None,   # audio
            None,   # metadata
            c_uint32(timeout_ms),
        )
        if frame_type == FRAME_TYPE_VIDEO:
            return vf
        return None

    # ------------------------------------------------------------------ #
    def free_video(self, frame: NDIlib_video_frame_v2_t) -> None:
        """Release a video frame returned by :meth:`capture_video`."""
        if self._dll is not None and self._handle is not None:
            self._dll.NDIlib_recv_free_video_v2(
                self._handle, ctypes.byref(frame)
            )

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Destroy the receiver."""
        if self._dll is not None and self._handle is not None:
            self._dll.NDIlib_recv_destroy(self._handle)
            self._handle = None

    # ------------------------------------------------------------------ #
    @property
    def is_connected(self) -> bool:
        return self._handle is not None
