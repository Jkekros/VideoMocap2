"""
gloves.receiver
===============
UDP receiver for mocap glove data (Manus, StretchSense, etc.).

Listens on a configurable UDP port for finger joint data.
The expected wire format is JSON:

    {
        "hand": "left" | "right",
        "joints": [
            {"name": "left_thumb_metacarpal", "rotation": [w, x, y, z]},
            ...
        ]
    }

or the compact binary Manus SDK format (auto-detected by magic header).

The receiver runs in a background thread and caches the latest
``GloveData`` for each hand.  The mocap processor merges this into
the body skeleton every frame.
"""

from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .finger_joints import FINGER_JOINT_NAMES, JOINTS_PER_HAND

logger = logging.getLogger(__name__)

# Magic header for compact binary protocol
_MAGIC = b"MANU"


@dataclass
class FingerJoint:
    """Single finger joint with rotation (quaternion w,x,y,z) and optional position."""
    name: str
    rotation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    position: Optional[np.ndarray] = None


@dataclass
class GloveData:
    """Snapshot of one hand's finger data."""
    hand: str  # "left" or "right"
    joints: List[FingerJoint] = field(default_factory=list)
    timestamp: float = 0.0

    @property
    def rotations(self) -> np.ndarray:
        """(N, 4) quaternion array for all finger joints."""
        return np.array([j.rotation for j in self.joints])

    @property
    def positions(self) -> Optional[np.ndarray]:
        """(N, 3) position array or None if positions not provided."""
        if any(j.position is None for j in self.joints):
            return None
        return np.array([j.position for j in self.joints])


class GloveReceiver:
    """
    Background UDP listener for mocap glove data.

    Parameters
    ----------
    host : str
        Bind address (``"0.0.0.0"`` to listen on all interfaces).
    port : int
        UDP port to listen on.
    protocol : str
        ``"json"`` or ``"manus_binary"`` — selects the expected wire format.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 7777,
        protocol: str = "json",
    ) -> None:
        self.host = host
        self.port = port
        self.protocol = protocol

        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Latest data per hand
        self._left: Optional[GloveData] = None
        self._right: Optional[GloveData] = None

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Begin listening in a background thread."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(1.0)
        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        logger.info("GloveReceiver started on %s:%s  protocol=%s", self.host, self.port, self.protocol)

    def stop(self) -> None:
        """Stop the listener."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._sock:
            self._sock.close()
            self._sock = None
        logger.info("GloveReceiver stopped.")

    # ------------------------------------------------------------------
    #  Data access (thread-safe)
    # ------------------------------------------------------------------
    def get_left(self) -> Optional[GloveData]:
        with self._lock:
            return self._left

    def get_right(self) -> Optional[GloveData]:
        with self._lock:
            return self._right

    def get_both(self) -> Dict[str, Optional[GloveData]]:
        with self._lock:
            return {"left": self._left, "right": self._right}

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------
    def _listen_loop(self) -> None:
        while self._running:
            try:
                data, _addr = self._sock.recvfrom(65535)  # type: ignore[union-attr]
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                # Auto-detect binary vs JSON
                if data[:4] == _MAGIC:
                    glove = self._decode_binary(data)
                else:
                    glove = self._decode_json(data)

                if glove is None:
                    continue

                with self._lock:
                    if glove.hand == "left":
                        self._left = glove
                    else:
                        self._right = glove

            except Exception as exc:
                logger.warning("GloveReceiver parse error: %s", exc)

    # ------------------------------------------------------------------
    def _decode_json(self, data: bytes) -> Optional[GloveData]:
        payload = json.loads(data.decode("utf-8"))
        hand = payload.get("hand", "left")
        joints_data = payload.get("joints", [])

        joints: List[FingerJoint] = []
        for jd in joints_data:
            name = jd.get("name", "")
            rot = np.array(jd.get("rotation", [1, 0, 0, 0]), dtype=np.float64)
            pos = None
            if "position" in jd:
                pos = np.array(jd["position"], dtype=np.float64)
            joints.append(FingerJoint(name=name, rotation=rot, position=pos))

        return GloveData(hand=hand, joints=joints, timestamp=time.time())

    # ------------------------------------------------------------------
    def _decode_binary(self, data: bytes) -> Optional[GloveData]:
        """
        Compact binary format:
            [MAGIC 4B] [hand 1B: 0=left 1=right] [num_joints uint8]
            Per joint:  [qw qx qy qz  float32 × 4]
        """
        offset = 4
        hand_byte = data[offset]
        hand = "left" if hand_byte == 0 else "right"
        offset += 1

        num_joints = data[offset]
        offset += 1

        # Select the right name list
        if hand == "left":
            from .finger_joints import LEFT_FINGER_JOINTS as names
        else:
            from .finger_joints import RIGHT_FINGER_JOINTS as names

        joints: List[FingerJoint] = []
        for i in range(min(num_joints, len(names))):
            qw, qx, qy, qz = struct.unpack_from("<4f", data, offset)
            offset += 16
            joints.append(FingerJoint(
                name=names[i],
                rotation=np.array([qw, qx, qy, qz]),
            ))

        return GloveData(hand=hand, joints=joints, timestamp=time.time())
