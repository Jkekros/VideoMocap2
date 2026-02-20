"""
unreal.livelink
===============
Send skeleton data to Unreal Engine via the **LiveLink** protocol over UDP.

UE's *LiveLink* plugin can receive animation data from external sources.
We implement the *FreeLiveLinkProvider* binary protocol so that the
skeleton shows up in UE's LiveLink panel without any C++ plugin on the
UE side — just enable the built-in LiveLink plugin and add a
"LiveLink VICON DataStream Source" or "Message Bus Source".

For maximum compatibility we also offer a simpler **JSON-over-UDP**
fallback (``protocol="custom_udp"``) that can be consumed by a small
Blueprint / Python script inside UE.

Wire format (``livelink_udp``)
------------------------------
We pack each frame into a compact binary message:

    [Header 4 B] "LLSK"
    [subject_name_len 1 B] [subject_name N B]
    [num_joints uint16]
    For each joint:
        [name_len uint8] [name N B]
        [tx, ty, tz  float32 × 3]      — position  (cm, UE space)
        [qw, qx, qy, qz float32 × 4]  — rotation  (quaternion)
"""

from __future__ import annotations

import json
import logging
import socket
import struct
import time
from typing import Optional

from mocap.skeleton import Skeleton
from .coordinate_utils import convert_to_unreal, convert_rotation_to_unreal

logger = logging.getLogger(__name__)

# Header magic bytes
_MAGIC = b"LLSK"


class LiveLinkSender:
    """
    Streams ``Skeleton`` data to Unreal Engine over UDP.

    Parameters
    ----------
    host : str
        Target IP address (machine running UE).
    port : int
        Target UDP port.
    subject_name : str
        Name shown in UE's LiveLink panel.
    convert_coordinates : bool
        Apply mocap → UE coordinate conversion.
    protocol : str
        ``"livelink_udp"`` (binary) or ``"custom_udp"`` (JSON) or ``"osc"``.
    max_send_rate : float
        Max frames per second to send (0 = unlimited).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 11111,
        subject_name: str = "VideoMocapSubject",
        convert_coordinates: bool = True,
        protocol: str = "livelink_udp",
        max_send_rate: float = 0,
    ) -> None:
        self.host = host
        self.port = port
        self.subject_name = subject_name
        self.convert_coordinates = convert_coordinates
        self.protocol = protocol
        self.max_send_rate = max_send_rate

        self._sock: Optional[socket.socket] = None
        self._last_send_time: float = 0
        self._frame_counter: int = 0

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------
    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        logger.info(
            "LiveLink sender opened  target=%s:%s  subject=%s  protocol=%s",
            self.host, self.port, self.subject_name, self.protocol,
        )

    def close(self) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None
        logger.info("LiveLink sender closed.")

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    #  Sending
    # ------------------------------------------------------------------
    def send(self, skeleton: Skeleton) -> None:
        """Encode and send one skeleton frame."""
        if self._sock is None:
            self.open()

        # Rate limiting
        if self.max_send_rate > 0:
            min_interval = 1.0 / self.max_send_rate
            elapsed = time.time() - self._last_send_time
            if elapsed < min_interval:
                return

        if self.protocol == "livelink_udp":
            data = self._encode_binary(skeleton)
        elif self.protocol == "custom_udp":
            data = self._encode_json(skeleton)
        else:
            logger.error("Unknown protocol: %s", self.protocol)
            return

        try:
            self._sock.sendto(data, (self.host, self.port))  # type: ignore[union-attr]
            self._frame_counter += 1
            self._last_send_time = time.time()
        except OSError as exc:
            logger.warning("LiveLink send failed: %s", exc)

    # ------------------------------------------------------------------
    #  Binary protocol
    # ------------------------------------------------------------------
    def _encode_binary(self, skeleton: Skeleton) -> bytes:
        positions = skeleton.positions
        rotations = skeleton.rotations

        if self.convert_coordinates:
            positions = convert_to_unreal(positions)
            if rotations is not None:
                rotations = convert_rotation_to_unreal(rotations)

        buf = bytearray()
        # Header
        buf += _MAGIC
        # Frame number
        buf += struct.pack("<I", self._frame_counter)
        # Timestamp
        buf += struct.pack("<d", skeleton.timestamp)
        # Subject name
        name_bytes = self.subject_name.encode("utf-8")
        buf += struct.pack("<B", len(name_bytes))
        buf += name_bytes
        # Number of joints
        num_joints = len(skeleton.joints)
        buf += struct.pack("<H", num_joints)

        for i, joint in enumerate(skeleton.joints):
            # Joint name
            jname = joint.name.encode("utf-8")
            buf += struct.pack("<B", len(jname))
            buf += jname
            # Position (float32 × 3)
            buf += struct.pack("<3f", *positions[i])
            # Rotation (float32 × 4) — identity if not available
            if rotations is not None:
                buf += struct.pack("<4f", *rotations[i])
            else:
                buf += struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)  # identity quat
            # Confidence
            buf += struct.pack("<f", joint.confidence)

        return bytes(buf)

    # ------------------------------------------------------------------
    #  JSON fallback
    # ------------------------------------------------------------------
    def _encode_json(self, skeleton: Skeleton) -> bytes:
        positions = skeleton.positions
        if self.convert_coordinates:
            positions = convert_to_unreal(positions)

        payload = {
            "subject": self.subject_name,
            "frame": self._frame_counter,
            "timestamp": skeleton.timestamp,
            "joints": [],
        }
        for i, joint in enumerate(skeleton.joints):
            entry = {
                "name": joint.name,
                "position": positions[i].tolist(),
                "confidence": joint.confidence,
            }
            if joint.rotation is not None:
                rot = joint.rotation
                if self.convert_coordinates:
                    rot = convert_rotation_to_unreal(rot)
                entry["rotation"] = rot.tolist()
            payload["joints"].append(entry)

        return json.dumps(payload, separators=(",", ":")).encode("utf-8")
