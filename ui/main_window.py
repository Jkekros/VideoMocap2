"""
ui.main_window
==============
PyQt5 main window for VideoMocap.

Layout
------
+-----------------------+----------------+
|  Camera feeds (grid)  | 3-D skeleton   |
|  with skeleton overlay| viewport       |
+-----------------------+----------------+
|  Status bar / controls                 |
+----------------------------------------+
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

from mocap.skeleton import Skeleton, SMPL_BONES
from .camera_dialog import CameraManagerDialog
from .calibration_dialog import CalibrationWizard
from .settings_dialog import SettingsDialog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Custom dock title bar — enables double-click re-dock & context menu
# ---------------------------------------------------------------------------
class _DockTitleBar(QtWidgets.QWidget):
    """Minimal custom title bar for camera dock widgets."""

    def __init__(self, dock: QtWidgets.QDockWidget, parent=None):
        super().__init__(parent)
        self._dock = dock
        self.setFixedHeight(24)
        self.setStyleSheet(
            "background: #1a1a2e; border: 1px solid #333; border-radius: 2px;"
        )
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 4, 0)
        layout.setSpacing(4)

        self._label = QtWidgets.QLabel(dock.windowTitle())
        self._label.setStyleSheet("color: #ccc; font-weight: bold; font-size: 11px; border: none;")
        layout.addWidget(self._label, stretch=1)

        btn_float = QtWidgets.QToolButton()
        btn_float.setText("\u2197")  # ↗
        btn_float.setToolTip("Float / Dock")
        btn_float.setFixedSize(18, 18)
        btn_float.setStyleSheet(
            "QToolButton { background: #2a2a2a; color: #aaa; border: 1px solid #444; border-radius: 2px; font-size: 10px; }"
            "QToolButton:hover { background: #444; }"
        )
        btn_float.clicked.connect(self._toggle_float)
        layout.addWidget(btn_float)

        btn_close = QtWidgets.QToolButton()
        btn_close.setText("\u2715")  # ✕
        btn_close.setToolTip("Close")
        btn_close.setFixedSize(18, 18)
        btn_close.setStyleSheet(
            "QToolButton { background: #2a2a2a; color: #aaa; border: 1px solid #444; border-radius: 2px; font-size: 10px; }"
            "QToolButton:hover { background: #a33; color: #fff; }"
        )
        btn_close.clicked.connect(self._dock.close)
        layout.addWidget(btn_close)

    def _toggle_float(self) -> None:
        self._dock.setFloating(not self._dock.isFloating())

    def mouseDoubleClickEvent(self, event) -> None:
        """Double-click title bar to toggle float/dock."""
        self._toggle_float()

    def contextMenuEvent(self, event) -> None:
        menu = QtWidgets.QMenu(self)
        if self._dock.isFloating():
            menu.addAction("Dock", lambda: self._dock.setFloating(False))
        else:
            menu.addAction("Float", lambda: self._dock.setFloating(True))
        menu.addAction("Close", self._dock.close)

        # Re-dock all (find parent MainWindow)
        main_win = self._dock.parent()
        if isinstance(main_win, MainWindow):
            menu.addSeparator()
            menu.addAction("Dock All Cameras", main_win._dock_all_cameras)

        menu.exec_(event.globalPos())


class CameraWidget(QtWidgets.QLabel):
    """Displays a single camera feed with optional skeleton overlay and monitoring HUD."""

    def __init__(self, cam_id: int, parent=None):
        super().__init__(parent)
        self.cam_id = cam_id
        self.setMinimumSize(320, 240)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background-color: #1e1e1e; color: #555; font-size: 14px;")
        self.setText(f"Camera {cam_id} — waiting for frames...")
        self._skeleton: Optional[Skeleton] = None
        self._has_frame = False
        self._stats: Optional[dict] = None

    def update_stats(self, stats: dict) -> None:
        """Update the monitoring stats for this camera widget."""
        self._stats = stats

    def update_frame(self, frame: np.ndarray, skeleton: Optional[Skeleton] = None) -> None:
        if not self._has_frame:
            self._has_frame = True
            self.setStyleSheet("background-color: #1e1e1e;")
        self._skeleton = skeleton

        # Draw overlays directly on the frame (avoid extra copy when possible)
        if skeleton is not None or self._stats is not None:
            display = frame.copy()
            if skeleton is not None:
                self._draw_skeleton(display, skeleton)
            self._draw_monitoring_hud(display)
        else:
            display = frame

        # Convert BGR → RGB → QImage
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        # Scale to widget size using fast transform for better perf
        pixmap = QtGui.QPixmap.fromImage(qimg)
        self.setPixmap(pixmap.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def _draw_monitoring_hud(self, image: np.ndarray) -> None:
        """Draw a semi-transparent monitoring overlay on the frame."""
        h, w = image.shape[:2]
        stats = self._stats

        # Determine status and colour
        if stats:
            status = stats.get("status", "offline")
            fps = stats.get("fps", 0.0)
            latency = stats.get("latency_ms", 0.0)
            resolution = stats.get("resolution", "")
            kind = stats.get("kind", "")
        else:
            status = "starting"
            fps = 0.0
            latency = 0.0
            resolution = ""
            kind = ""

        # Status colour: green=live, yellow=connecting, red=offline/no signal
        if status == "live":
            status_color = (0, 200, 0)       # green
            dot_color = (0, 255, 0)
        elif status in ("connecting", "starting"):
            status_color = (0, 200, 200)     # yellow
            dot_color = (0, 255, 255)
        else:
            status_color = (0, 0, 200)       # red
            dot_color = (0, 0, 255)

        # Background bar (semi-transparent)
        bar_h = 58
        overlay = image[:bar_h, :].copy()
        cv2.rectangle(image, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, image[:bar_h, :], 0.7, 0, image[:bar_h, :])

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        thickness = 1

        # Status dot
        cv2.circle(image, (14, 16), 6, dot_color, -1)

        # Status text
        status_text = status.upper()
        cv2.putText(image, status_text, (26, 20), font, font_scale, status_color, thickness, cv2.LINE_AA)

        # Camera label (top-right)
        cam_label = f"CAM {self.cam_id}"
        if kind:
            cam_label += f" [{kind}]"
        label_size = cv2.getTextSize(cam_label, font, font_scale, thickness)[0]
        cv2.putText(image, cam_label, (w - label_size[0] - 10, 20), font, font_scale, (200, 200, 200), thickness, cv2.LINE_AA)

        # Second line: FPS | Latency | Resolution
        line2_y = 44
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(image, fps_text, (10, line2_y), font, font_scale, (220, 220, 220), thickness, cv2.LINE_AA)

        lat_text = f"Lat: {latency:.0f}ms"
        cv2.putText(image, lat_text, (130, line2_y), font, font_scale, (220, 220, 220), thickness, cv2.LINE_AA)

        if resolution:
            cv2.putText(image, resolution, (260, line2_y), font, font_scale, (180, 180, 180), thickness, cv2.LINE_AA)

        # Bottom-left thin separator line
        cv2.line(image, (0, bar_h - 1), (w, bar_h - 1), status_color, 1)

    def _draw_skeleton(self, image: np.ndarray, skeleton: Skeleton) -> None:
        """Draw 2-D projected skeleton on the camera frame."""
        pts = skeleton.positions[:, :2].astype(int)  # use x,y (ignore z)
        confs = skeleton.confidences

        # Draw bones
        for (a, b) in SMPL_BONES:
            if confs[a] > 0.3 and confs[b] > 0.3:
                cv2.line(image, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)

        # Draw joints
        for i, (pt, c) in enumerate(zip(pts, confs)):
            if c > 0.3:
                color = (0, 255, 0) if c > 0.6 else (0, 200, 200)
                cv2.circle(image, tuple(pt), 4, color, -1)


# ---------------------------------------------------------------------------
#  Skeleton-drawing helper (works on raw keypoints + confidences arrays)
# ---------------------------------------------------------------------------
def _draw_skeleton_2d(image: np.ndarray, keypoints: np.ndarray, confidences: np.ndarray) -> None:
    """Draw 2D skeleton from raw detector keypoints (J,2) and confidences (J,)."""
    pts = keypoints.astype(int)
    for a, b in SMPL_BONES:
        if a < len(confidences) and b < len(confidences):
            if confidences[a] > 0.3 and confidences[b] > 0.3:
                cv2.line(image, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    for i in range(len(pts)):
        if i < len(confidences) and confidences[i] > 0.3:
            color = (0, 255, 0) if confidences[i] > 0.6 else (0, 200, 200)
            cv2.circle(image, tuple(pts[i]), 4, color, -1)


# ---------------------------------------------------------------------------
#  Camera Matrix Widget — NxM grid of all camera feeds
# ---------------------------------------------------------------------------
class CameraMatrixWidget(QtWidgets.QWidget):
    """
    Displays all camera feeds in an auto-arranging NxM grid.

    Each cell shows the camera frame with its monitoring HUD.
    The grid automatically calculates the best row/col layout
    for the current number of cameras and widget size.
    """

    def __init__(self, num_cameras: int = 1, draw_skeletons: bool = False, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self._num_cameras = num_cameras
        self._draw_skeletons = draw_skeletons
        self._frames: Dict[int, np.ndarray] = {}
        self._stats: Dict[int, dict] = {}
        self._detections: Dict[int, list] = {}  # per-cam Detection2D lists
        self._pixmap_cache: Optional[QtGui.QPixmap] = None

    def set_num_cameras(self, n: int) -> None:
        self._num_cameras = n
        self._frames.clear()
        self._stats.clear()
        self._detections.clear()
        self.update()

    def update_frame(self, cam_id: int, frame: np.ndarray) -> None:
        self._frames[cam_id] = frame

    def update_stats(self, all_stats: dict) -> None:
        self._stats = all_stats

    def update_detections(self, detections: dict) -> None:
        self._detections = detections

    def refresh(self) -> None:
        """Compose the matrix image and repaint."""
        self._compose()
        self.update()

    def _grid_layout(self) -> tuple:
        """Return (rows, cols) for the best grid given camera count."""
        n = max(1, self._num_cameras)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        return rows, cols

    def _compose(self) -> None:
        """Build a single composited pixmap of all cameras in a grid."""
        if self._num_cameras == 0:
            self._pixmap_cache = None
            return

        rows, cols = self._grid_layout()
        w = self.width()
        h = self.height()
        if w < 10 or h < 10:
            return

        cell_w = w // cols
        cell_h = h // rows

        # Create blank canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)  # dark grey background

        for idx in range(self._num_cameras):
            row = idx // cols
            col = idx % cols
            x0 = col * cell_w
            y0 = row * cell_h

            frame = self._frames.get(idx)
            if frame is not None:
                display = frame.copy()

                # Draw 2D skeleton if enabled and detections available
                if self._draw_skeletons and idx in self._detections:
                    dets = self._detections[idx]
                    for det in dets:
                        _draw_skeleton_2d(display, det.keypoints, det.confidences)

                # Draw monitoring HUD
                self._draw_cell_hud(display, idx)

                # Resize to cell
                resized = cv2.resize(display, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
                canvas[y0:y0 + cell_h, x0:x0 + cell_w] = resized
            else:
                # Empty cell — draw label
                cv2.putText(
                    canvas, f"CAM {idx}",
                    (x0 + cell_w // 2 - 30, y0 + cell_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1, cv2.LINE_AA,
                )

            # Grid lines
            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (60, 60, 60), 1)

        # Convert to QPixmap
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        self._pixmap_cache = QtGui.QPixmap.fromImage(qimg)

    def _draw_cell_hud(self, image: np.ndarray, cam_id: int) -> None:
        """Draw a small status HUD on a single cell frame."""
        h_img, w_img = image.shape[:2]
        stats = self._stats.get(cam_id, {})
        status = stats.get("status", "starting")
        fps = stats.get("fps", 0.0)
        kind = stats.get("kind", "")

        # Status dot colour
        if status == "live" or status == "playing":
            dot_color = (0, 255, 0)
        elif status in ("connecting", "starting"):
            dot_color = (0, 255, 255)
        else:
            dot_color = (0, 0, 255)

        # Top bar
        bar_h = min(36, h_img // 6)
        overlay = image[:bar_h, :].copy()
        cv2.rectangle(image, (0, 0), (w_img, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, image[:bar_h, :], 0.7, 0, image[:bar_h, :])

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.40
        t = 1

        cv2.circle(image, (10, bar_h // 2), 4, dot_color, -1)
        label = f"CAM {cam_id}"
        if kind:
            label += f" [{kind}]"
        cv2.putText(image, label, (20, bar_h // 2 + 4), font, fs, (200, 200, 200), t, cv2.LINE_AA)
        fps_text = f"{fps:.0f}fps"
        sz = cv2.getTextSize(fps_text, font, fs, t)[0]
        cv2.putText(image, fps_text, (w_img - sz[0] - 6, bar_h // 2 + 4), font, fs, (200, 200, 200), t, cv2.LINE_AA)

    def paintEvent(self, event) -> None:
        if self._pixmap_cache is not None:
            painter = QtGui.QPainter(self)
            painter.drawPixmap(0, 0, self._pixmap_cache)
            painter.end()
        else:
            super().paintEvent(event)


class Skeleton3DWidget(QtWidgets.QOpenGLWidget):
    """
    Full 3-D skeleton viewer using OpenGL.

    Controls
    --------
    - **Left-drag** : orbit (rotate camera around target)
    - **Right-drag** : pan
    - **Scroll wheel** : zoom in / out
    - **Middle-click** : reset view
    """

    # T-pose template (SMPL 24 joints, pelvis-centred, normalised ~1 m height)
    _TPOSE: np.ndarray = np.array([
        [ 0.00,  0.00,  0.00],  # 0  pelvis
        [-0.10, -0.05,  0.00],  # 1  left_hip
        [ 0.10, -0.05,  0.00],  # 2  right_hip
        [ 0.00,  0.15,  0.00],  # 3  spine1
        [-0.10, -0.45,  0.00],  # 4  left_knee
        [ 0.10, -0.45,  0.00],  # 5  right_knee
        [ 0.00,  0.30,  0.00],  # 6  spine2
        [-0.10, -0.82,  0.00],  # 7  left_ankle
        [ 0.10, -0.82,  0.00],  # 8  right_ankle
        [ 0.00,  0.45,  0.00],  # 9  spine3
        [-0.10, -0.88,  0.00],  # 10 left_foot
        [ 0.10, -0.88,  0.00],  # 11 right_foot
        [ 0.00,  0.55,  0.00],  # 12 neck
        [-0.08,  0.50,  0.00],  # 13 left_collar
        [ 0.08,  0.50,  0.00],  # 14 right_collar
        [ 0.00,  0.65,  0.00],  # 15 head
        [-0.20,  0.50,  0.00],  # 16 left_shoulder
        [ 0.20,  0.50,  0.00],  # 17 right_shoulder
        [-0.45,  0.50,  0.00],  # 18 left_elbow
        [ 0.45,  0.50,  0.00],  # 19 right_elbow
        [-0.65,  0.50,  0.00],  # 20 left_wrist
        [ 0.65,  0.50,  0.00],  # 21 right_wrist
        [-0.75,  0.50,  0.00],  # 22 left_hand
        [ 0.75,  0.50,  0.00],  # 23 right_hand
        [ 0.00,  0.375, 0.00],  # 24 chest (midpoint of spine2 & spine3)
    ], dtype=np.float64)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 600)
        self._skeleton: Optional[Skeleton] = None

        # First-frame calibration state
        self._calibrated: bool = False
        self._ground_y_offset: float = 0.0   # frozen foot offset from frame 1
        self._first_scale: float = 1.0       # frozen scale from frame 1

        # Skeleton tracking — camera follows skeleton through the world
        self._skel_center: np.ndarray = np.zeros(3)  # updated each frame

        # Camera orbit parameters — default view faces XY plane (front view)
        self._orbit_yaw: float = 0.0      # degrees around Y (0 = looking along +Z)
        self._orbit_pitch: float = 5.0    # slight upward tilt
        self._zoom: float = 3.0           # distance from target
        self._pan: np.ndarray = np.array([0.0, 0.0, 0.0])  # target offset

        # Mouse interaction state
        self._last_mouse_pos: Optional[QtCore.QPoint] = None
        self._mouse_button: int = 0

        # Display options
        self._grid_size: float = 3.0
        self._grid_divisions: int = 12
        self._joint_size: float = 0.025
        self._bone_width: float = 2.5
        self._bg_color = (0.102, 0.102, 0.18, 1.0)  # #1a1a2e

    def update_skeleton(self, skeleton: Skeleton) -> None:
        self._skeleton = skeleton
        self.update()

    # ------------------------------------------------------------------
    #  OpenGL setup
    # ------------------------------------------------------------------
    def initializeGL(self) -> None:
        from OpenGL import GL
        GL.glClearColor(*self._bg_color)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_POINT_SMOOTH)

    def resizeGL(self, w: int, h: int) -> None:
        from OpenGL import GL, GLU
        GL.glViewport(0, 0, w, h)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        aspect = w / max(h, 1)
        GLU.gluPerspective(45.0, aspect, 0.05, 100.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)

    def paintGL(self) -> None:
        from OpenGL import GL, GLU
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glLoadIdentity()

        # Camera: orbit around target
        cam_x = self._zoom * np.cos(np.radians(self._orbit_pitch)) * np.sin(np.radians(self._orbit_yaw))
        cam_y = self._zoom * np.sin(np.radians(self._orbit_pitch))
        cam_z = self._zoom * np.cos(np.radians(self._orbit_pitch)) * np.cos(np.radians(self._orbit_yaw))

        # Camera target: follow skeleton centre + user pan offset
        target = self._skel_center + self._pan
        GLU.gluLookAt(
            target[0] + cam_x, target[1] + cam_y, target[2] + cam_z,
            target[0], target[1], target[2],
            0, 1, 0,
        )

        # Draw world-space helpers at skeleton's ground position
        self._draw_grid()
        self._draw_axes()
        self._draw_skeleton_gl()

    # ------------------------------------------------------------------
    #  Drawing helpers
    # ------------------------------------------------------------------
    def _draw_grid(self) -> None:
        from OpenGL import GL
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        half = self._grid_size / 2.0
        step = self._grid_size / self._grid_divisions
        for i in range(self._grid_divisions + 1):
            t = -half + i * step
            # Lines along Z
            if abs(t) < 0.001:
                GL.glColor4f(0.35, 0.35, 0.4, 0.6)
            else:
                GL.glColor4f(0.2, 0.2, 0.25, 0.4)
            GL.glVertex3f(t, 0, -half)
            GL.glVertex3f(t, 0, half)
            # Lines along X
            GL.glVertex3f(-half, 0, t)
            GL.glVertex3f(half, 0, t)
        GL.glEnd()

    def _draw_axes(self) -> None:
        from OpenGL import GL
        length = 0.5
        GL.glLineWidth(2.5)
        GL.glBegin(GL.GL_LINES)
        # X = red
        GL.glColor4f(0.9, 0.2, 0.2, 0.9)
        GL.glVertex3f(0, 0, 0)
        GL.glVertex3f(length, 0, 0)
        # Y = green
        GL.glColor4f(0.2, 0.9, 0.2, 0.9)
        GL.glVertex3f(0, 0, 0)
        GL.glVertex3f(0, length, 0)
        # Z = blue
        GL.glColor4f(0.2, 0.2, 0.9, 0.9)
        GL.glVertex3f(0, 0, 0)
        GL.glVertex3f(0, 0, length)
        GL.glEnd()

    def _draw_skeleton_gl(self) -> None:
        from OpenGL import GL
        skel = self._skeleton
        if skel is None:
            return

        positions = skel.positions
        confs = skel.confidences

        if positions.shape[0] == 0:
            return

        # Keep world position — centre on pelvis for scaling, then
        # restore world offset so the skeleton moves through 3-D space.
        if confs[0] > 0:
            origin = positions[0].copy()
        else:
            mask = confs > 0
            origin = np.mean(positions[mask], axis=0) if np.any(mask) else np.zeros(3)

        pts = positions - origin  # centre for clean scaling

        # Scale: MediaPipe gives pixel coords in single-cam mode,
        # Triangulated data is in meters.  Auto-detect and normalise.
        extent = np.max(np.abs(pts[confs > 0.3])) if np.any(confs > 0.3) else 1.0
        if extent > 10:
            scale = 1.0 / max(extent, 1.0)
        else:
            scale = 1.0
        pts = pts * scale

        # Restore world offset (also scaled) so skeleton can move in space
        world_offset = origin * scale
        # Map image X/Y to OpenGL coordinates:
        #   image X → GL X (horizontal)
        #   image Y → GL -Y (flip for Y-up; image Y goes downward)
        #   depth Z → GL Z
        pts_gl = np.zeros_like(pts)
        pts_gl[:, 0] = pts[:, 0]          # image X  → GL X
        pts_gl[:, 1] = -pts[:, 1]         # image Y  → GL Y (inverted)
        pts_gl[:, 2] = pts[:, 2]          # depth    → GL Z
        # Re-add scaled world offset so skeleton position is preserved
        pts_gl[:, 0] += world_offset[0]
        pts_gl[:, 1] -= world_offset[1]   # also inverted
        pts_gl[:, 2] += world_offset[2]
        pts = pts_gl

        # --- First-frame calibration ---
        # On the very first frame: freeze the foot ground offset & scale,
        # then show a T-pose so subsequent frames never clip under Y=0.
        foot_indices = [10, 11, 7, 8]
        if not self._calibrated:
            foot_ys = [pts[i][1] for i in foot_indices
                       if i < len(confs) and confs[i] > 0.3]
            self._ground_y_offset = min(foot_ys) if foot_ys else 0.0
            self._first_scale = scale
            self._calibrated = True

            # Show T-pose on calibration frame (feet at Y=0)
            tpose = self._TPOSE.copy()
            tpose[:, 1] -= tpose[foot_indices, 1].min()  # plant feet at 0
            pts = tpose
            confs = np.ones(25, dtype=np.float32)  # all joints visible
        else:
            # Apply the frozen ground offset from frame 1
            pts[:, 1] -= self._ground_y_offset

        # Update camera tracking target (pelvis XZ, keep Y at mid-height)
        if confs[0] > 0.3:
            self._skel_center = np.array([pts[0][0], pts[0][1] * 0.5, pts[0][2]])
        elif np.any(confs > 0.3):
            visible = pts[confs > 0.3]
            c = visible.mean(axis=0)
            self._skel_center = np.array([c[0], c[1] * 0.5, c[2]])

        # Draw bones (cylinders approximated by thick lines)
        GL.glLineWidth(self._bone_width)
        GL.glBegin(GL.GL_LINES)
        for a, b in SMPL_BONES:
            if a < len(confs) and b < len(confs) and confs[a] > 0.3 and confs[b] > 0.3:
                # Colour by depth (Z) for depth cue
                za = pts[a][2]
                zb = pts[b][2]
                self._bone_color(za, confs[a])
                GL.glVertex3f(pts[a][0], pts[a][1], pts[a][2])
                self._bone_color(zb, confs[b])
                GL.glVertex3f(pts[b][0], pts[b][1], pts[b][2])
        GL.glEnd()

        # Draw joints as points
        GL.glPointSize(8.0)
        GL.glBegin(GL.GL_POINTS)
        for i in range(len(pts)):
            if i < len(confs) and confs[i] > 0.3:
                self._joint_color(confs[i])
                GL.glVertex3f(pts[i][0], pts[i][1], pts[i][2])
        GL.glEnd()

        # Draw joint labels for key joints
        self._draw_joint_labels(pts, confs)

    def _bone_color(self, z: float, conf: float) -> None:
        from OpenGL import GL
        # Green tones, brighter when closer, dimmer when farther
        brightness = 0.6 + 0.4 * min(max(conf, 0), 1)
        depth_fade = max(0.4, min(1.0, 0.7 + z * 0.3))
        GL.glColor4f(0.0, brightness * depth_fade, brightness * 0.5 * depth_fade, 0.95)

    def _joint_color(self, conf: float) -> None:
        from OpenGL import GL
        if conf > 0.6:
            GL.glColor4f(0.0, 1.0, 0.53, 1.0)  # bright green
        else:
            GL.glColor4f(0.8, 0.8, 0.0, 0.9)    # yellow

    def _draw_joint_labels(self, pts: np.ndarray, confs: np.ndarray) -> None:
        """Pre-compute 2D screen positions for joint labels while GL matrices are still valid."""
        # Key joints to label
        key_joints = {0: "Pelvis", 12: "Neck", 15: "Head",
                      20: "L.Wrist", 21: "R.Wrist",
                      7: "L.Ankle", 8: "R.Ankle",
                      24: "Chest"}

        # Project now (inside paintGL) while modelview/projection are correct
        self._label_screen_positions = []
        for idx, name in key_joints.items():
            if idx >= len(confs) or confs[idx] < 0.3:
                continue
            sx, sy = self._project_to_screen(pts[idx])
            if sx is not None:
                self._label_screen_positions.append((sx, sy, name))

    def paintEvent(self, event) -> None:
        # Let QOpenGLWidget do its GL painting first (this calls paintGL)
        super().paintEvent(event)

        # Overlay joint name labels using pre-computed screen positions
        if self._skeleton is None:
            return
        if not hasattr(self, '_label_screen_positions') or not self._label_screen_positions:
            return

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(180, 180, 180, 180))

        for sx, sy, name in self._label_screen_positions:
            painter.drawText(int(sx) + 6, int(sy) - 4, name)

        painter.end()

    def _project_to_screen(self, point3d: np.ndarray):
        """Project a 3D point to 2D screen coordinates using current GL matrices.

        Returns logical (widget) coordinates suitable for QPainter, accounting
        for HiDPI device-pixel-ratio scaling.
        """
        from OpenGL import GL, GLU
        try:
            modelview = GL.glGetDoublev(GL.GL_MODELVIEW_MATRIX)
            projection = GL.glGetDoublev(GL.GL_PROJECTION_MATRIX)
            viewport = GL.glGetIntegerv(GL.GL_VIEWPORT)
            sx, sy, sz = GLU.gluProject(
                float(point3d[0]), float(point3d[1]), float(point3d[2]),
                modelview, projection, viewport,
            )
            # gluProject returns device-pixel coords; convert to logical
            # widget coords so QPainter draws in the right place.
            dpr = self.devicePixelRatioF()
            sx /= dpr
            sy /= dpr
            # Flip Y: viewport height is in device pixels, widget height in logical
            return sx, self.height() - sy
        except Exception:
            return None, None

    # ------------------------------------------------------------------
    #  Mouse interaction
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        self._last_mouse_pos = event.pos()
        self._mouse_button = event.button()

    def mouseReleaseEvent(self, event) -> None:
        self._last_mouse_pos = None

    def mouseMoveEvent(self, event) -> None:
        if self._last_mouse_pos is None:
            return
        dx = event.x() - self._last_mouse_pos.x()
        dy = event.y() - self._last_mouse_pos.y()
        self._last_mouse_pos = event.pos()

        if self._mouse_button == QtCore.Qt.LeftButton:
            # Orbit
            self._orbit_yaw += dx * 0.4
            self._orbit_pitch += dy * 0.4
            self._orbit_pitch = max(-89, min(89, self._orbit_pitch))
        elif self._mouse_button == QtCore.Qt.RightButton:
            # Pan
            pan_speed = self._zoom * 0.002
            self._pan[0] -= dx * pan_speed
            self._pan[1] += dy * pan_speed

        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 0.9 if delta > 0 else 1.1
        self._zoom = max(0.3, min(30.0, self._zoom * factor))
        self.update()

    def reset_calibration(self) -> None:
        """Reset first-frame ground calibration so next skeleton re-calibrates."""
        self._calibrated = False
        self._ground_y_offset = 0.0
        self._first_scale = 1.0

    def mouseDoubleClickEvent(self, event) -> None:
        """Double-click to reset view **and** recalibrate ground reference."""
        if event.button() == QtCore.Qt.MiddleButton or event.button() == QtCore.Qt.LeftButton:
            self._orbit_yaw = 0.0
            self._orbit_pitch = 5.0
            self._zoom = 3.0
            self._pan = np.array([0.0, 0.0, 0.0])
            self.reset_calibration()
            self.update()


class MainWindow(QtWidgets.QMainWindow):
    """Top-level window for the VideoMocap application."""

    # Signals for thread-safe GUI updates
    _sig_frame = QtCore.pyqtSignal(int, np.ndarray)
    _sig_skeleton = QtCore.pyqtSignal(object)
    _sig_stats = QtCore.pyqtSignal(dict)  # {cam_id: stats_dict}
    _sig_detections_2d = QtCore.pyqtSignal(dict)  # {cam_id: [Detection2D, ...]}
    cameras_changed = QtCore.pyqtSignal(list)  # emitted when user changes camera sources
    settings_changed = QtCore.pyqtSignal(dict)  # emitted when user edits settings

    # Recording signals
    record_start = QtCore.pyqtSignal()         # user pressed record
    record_stop = QtCore.pyqtSignal()           # user pressed stop record

    # Video player signals
    player_play_pause = QtCore.pyqtSignal()     # toggle play/pause
    player_seek = QtCore.pyqtSignal(float)      # seek to ratio 0..1
    player_speed = QtCore.pyqtSignal(float)     # speed multiplier
    player_loop = QtCore.pyqtSignal(bool)       # loop toggle
    player_add_videos = QtCore.pyqtSignal(list) # user added video file sources

    # Calibration signal
    calibration_done = QtCore.pyqtSignal(str)       # emitted with path to .npz calibration file

    def __init__(self, num_cameras: int = 1, active_sources=None, config=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VideoMocap \u2014 Live Motion Capture")
        self.resize(1920, 1080)
        self.setMinimumSize(1280, 720)
        self._active_sources = active_sources or list(range(num_cameras))
        self._config = config or {}
        self._has_video_sources = False
        self._is_recording = False
        self._grab_frames_fn = None

        self._build_menu()
        self._build_ui(num_cameras)
        self._build_player_bar()
        self._connect_signals()
        self._player_timer = QtCore.QTimer(self)
        self._player_timer.setInterval(250)  # update position 4x/sec
        self._player_timer.timeout.connect(self._update_player_position)

    # ------------------------------------------------------------------
    def _build_menu(self) -> None:
        menu = self.menuBar()
        cam_menu = menu.addMenu("Cameras")
        self.act_manage_cams = cam_menu.addAction("\U0001F4F7  Manage Cameras...")
        self.act_manage_cams.triggered.connect(self._open_camera_dialog)
        self.act_calibrate = cam_menu.addAction("\U0001F4D0  Calibrate Cameras...")
        self.act_calibrate.triggered.connect(self._open_calibration_wizard)

        self._view_menu = menu.addMenu("View")
        self._act_dock_all = self._view_menu.addAction("Dock All Cameras")
        self._act_dock_all.triggered.connect(self._dock_all_cameras)
        self._view_menu.addSeparator()

        settings_menu = menu.addMenu("Settings")
        self.act_settings = settings_menu.addAction("\u2699\uFE0F  Preferences...")
        self.act_settings.triggered.connect(self._open_settings_dialog)

    def _open_camera_dialog(self) -> None:
        dlg = CameraManagerDialog(active_sources=self._active_sources, parent=self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            new_sources = dlg.get_active_sources()
            if new_sources != self._active_sources:
                self._active_sources = new_sources
                self._rebuild_camera_widgets(len(new_sources))
                self.cameras_changed.emit(new_sources)
                logger.info("Camera sources updated: %s", new_sources)

    def _refresh_cameras(self) -> None:
        """Re-emit the current camera sources to force a pipeline rebuild."""
        self.cameras_changed.emit(list(self._active_sources))
        self.set_status("Refreshing cameras...")
        logger.info("Camera inputs refreshed: %s", self._active_sources)

    def _open_calibration_wizard(self) -> None:
        """Open the multi-camera calibration wizard."""
        if not hasattr(self, '_grab_frames_fn') or self._grab_frames_fn is None:
            QtWidgets.QMessageBox.warning(
                self, "No cameras",
                "Start capture first so cameras are available for calibration.",
            )
            return
        num = len(self._active_sources)
        if num < 2:
            QtWidgets.QMessageBox.warning(
                self, "Not enough cameras",
                "At least 2 cameras are needed for stereo calibration.",
            )
            return
        wizard = CalibrationWizard(
            grab_frames=self._grab_frames_fn,
            num_cameras=num,
            parent=self,
        )
        wizard.calibration_complete.connect(self._on_calibration_complete)
        wizard.exec_()

    def _on_calibration_complete(self, _calib, path: str) -> None:
        """Handle completed calibration."""
        self.calibration_done.emit(path)
        self.set_status(f"Calibration saved: {path}")
        logger.info("Calibration complete: %s", path)

    def set_grab_frames(self, fn) -> None:
        """Set the frame-grabber callable used by the calibration wizard."""
        self._grab_frames_fn = fn

    def _open_settings_dialog(self) -> None:
        dlg = SettingsDialog(config=self._config, parent=self)
        dlg.settings_applied.connect(self._on_settings_applied)
        dlg.exec_()

    def _on_settings_applied(self, new_config: dict) -> None:
        self._config = new_config
        self.settings_changed.emit(new_config)
        logger.info("Settings updated from dialog.")

    def _rebuild_camera_widgets(self, num_cameras: int) -> None:
        """Recreate camera views after source list changes."""
        # Remove old individual docks (if any from legacy)
        for dock in self._camera_docks.values():
            self.removeDockWidget(dock)
            dock.deleteLater()
        self._camera_docks.clear()
        self.camera_widgets.clear()

        # Update matrix widgets
        self._camera_matrix.set_num_cameras(num_cameras)
        self._skeleton_matrix.set_num_cameras(num_cameras)

    def _on_dock_float_changed(self, dock: QtWidgets.QDockWidget, floating: bool) -> None:
        """When a dock is floated, ensure it has a reasonable size."""
        if floating:
            dock.resize(640, 480)

    def _dock_all_cameras(self) -> None:
        """Re-dock the camera matrix back to the left dock area."""
        if hasattr(self, '_matrix_dock'):
            self._matrix_dock.setVisible(True)
            self._matrix_dock.setFloating(False)
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self._matrix_dock)

    # ------------------------------------------------------------------
    def _build_ui(self, num_cameras: int) -> None:
        # ---- Central widget: Tabbed view (Skeleton 3D + All Cams Skeleton) + Controls ----
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        right = QtWidgets.QVBoxLayout(central)

        # Tab widget for the central area
        self._central_tabs = QtWidgets.QTabWidget()
        self._central_tabs.setStyleSheet(
            "QTabWidget::pane { border: 1px solid #333; background: #1a1a2e; }"
        )

        # --- Tab 1: 3D Skeleton ---
        skel_page = QtWidgets.QWidget()
        skel_layout = QtWidgets.QVBoxLayout(skel_page)
        skel_layout.setContentsMargins(0, 0, 0, 0)
        self.skeleton_widget = Skeleton3DWidget()
        skel_layout.addWidget(self.skeleton_widget)
        self._central_tabs.addTab(skel_page, "3D Skeleton")

        # --- Tab 2: All Cameras + 2D Skeleton matrix ---
        skel_matrix_page = QtWidgets.QWidget()
        skel_matrix_layout = QtWidgets.QVBoxLayout(skel_matrix_page)
        skel_matrix_layout.setContentsMargins(0, 0, 0, 0)
        self._skeleton_matrix = CameraMatrixWidget(
            num_cameras=num_cameras, draw_skeletons=True,
        )
        skel_matrix_layout.addWidget(self._skeleton_matrix)
        self._central_tabs.addTab(skel_matrix_page, "All Cams + Skeleton")

        right.addWidget(self._central_tabs, stretch=3)

        # Controls
        ctrl_group = QtWidgets.QGroupBox("Controls")
        ctrl_layout = QtWidgets.QFormLayout(ctrl_group)

        # ---- Camera matrix dock (replaces individual docks) ----
        self.camera_widgets: Dict[int, CameraWidget] = {}  # kept for HUD stats compat
        self._camera_docks: Dict[int, QtWidgets.QDockWidget] = {}
        self._camera_matrix = CameraMatrixWidget(
            num_cameras=num_cameras, draw_skeletons=False,
        )
        self._matrix_dock = QtWidgets.QDockWidget("Cameras", self)
        self._matrix_dock.setObjectName("camera_matrix_dock")
        self._matrix_dock.setWidget(self._camera_matrix)
        self._matrix_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )
        self._matrix_dock.setAllowedAreas(
            QtCore.Qt.LeftDockWidgetArea
            | QtCore.Qt.RightDockWidgetArea
            | QtCore.Qt.TopDockWidgetArea
            | QtCore.Qt.BottomDockWidgetArea
        )
        title_bar = _DockTitleBar(self._matrix_dock)
        self._matrix_dock.setTitleBarWidget(title_bar)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self._matrix_dock)

        # View menu entry for matrix dock
        if hasattr(self, '_view_menu'):
            self._view_menu.addAction(self._matrix_dock.toggleViewAction())

        self.btn_start = QtWidgets.QPushButton("Start Capture")
        self.btn_stop = QtWidgets.QPushButton("Stop Capture")
        self.btn_stop.setEnabled(False)

        # Recording
        self.btn_record = QtWidgets.QPushButton("\u23FA  Record All Cameras")
        self.btn_record.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; border: 1px solid #444; "
            "padding: 6px 16px; border-radius: 3px; color: #ddd; }"
            "QPushButton:hover { background-color: #444; }"
            "QPushButton:checked { background-color: #8b0000; color: #fff; border: 1px solid #f33; }"
        )
        self.btn_record.setCheckable(True)
        self.btn_record.toggled.connect(self._on_record_toggled)
        self.lbl_rec_time = QtWidgets.QLabel("")
        self.lbl_rec_time.setStyleSheet("color: #f44; font-weight: bold;")
        self.lbl_rec_time.setVisible(False)
        self._rec_timer = QtCore.QTimer(self)
        self._rec_timer.setInterval(500)
        self._rec_timer.timeout.connect(self._update_rec_time)

        # Add video files button
        self.btn_add_videos = QtWidgets.QPushButton("\U0001F4C1  Open Video Files...")
        self.btn_add_videos.clicked.connect(self._open_video_files)

        # Refresh cameras button
        self.btn_refresh_cams = QtWidgets.QPushButton("\U0001F504  Refresh Camera Inputs")
        self.btn_refresh_cams.clicked.connect(self._refresh_cameras)

        self.chk_livelink = QtWidgets.QCheckBox("Send to UE LiveLink")
        self.chk_livelink.setChecked(True)
        self.lbl_fps = QtWidgets.QLabel("FPS: --")
        self.lbl_status = QtWidgets.QLabel("Status: Idle")

        ctrl_layout.addRow(self.btn_start)
        ctrl_layout.addRow(self.btn_stop)
        ctrl_layout.addRow(self.btn_record)
        ctrl_layout.addRow(self.lbl_rec_time)
        ctrl_layout.addRow(self.btn_add_videos)
        ctrl_layout.addRow(self.btn_refresh_cams)
        ctrl_layout.addRow(self.chk_livelink)
        ctrl_layout.addRow(self.lbl_fps)
        ctrl_layout.addRow(self.lbl_status)

        right.addWidget(ctrl_group, stretch=1)

        # Status bar
        self.statusBar().showMessage("Ready")

        # Dark theme
        self._apply_dark_theme()

    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        self._sig_frame.connect(self._on_frame)
        self._sig_skeleton.connect(self._on_skeleton)
        self._sig_stats.connect(self._on_stats)
        self._sig_detections_2d.connect(self._on_detections_2d)

        # Refresh timer for matrix widgets (fires ~30 fps)
        self._matrix_timer = QtCore.QTimer(self)
        self._matrix_timer.setInterval(33)
        self._matrix_timer.timeout.connect(self._refresh_matrices)
        self._matrix_timer.start()

    def _on_frame(self, cam_id: int, frame: np.ndarray) -> None:
        # Feed both matrix widgets
        self._camera_matrix.update_frame(cam_id, frame)
        self._skeleton_matrix.update_frame(cam_id, frame)
        # Legacy per-widget update (for individual CameraWidget if any)
        if cam_id in self.camera_widgets:
            self.camera_widgets[cam_id].update_frame(frame)

    def _on_skeleton(self, skeleton: Skeleton) -> None:
        self.skeleton_widget.update_skeleton(skeleton)

    def _on_stats(self, all_stats: dict) -> None:
        """Update per-camera monitoring stats on both matrix views."""
        self._camera_matrix.update_stats(all_stats)
        self._skeleton_matrix.update_stats(all_stats)
        for cam_id, stats in all_stats.items():
            if cam_id in self.camera_widgets:
                self.camera_widgets[cam_id].update_stats(stats)

    def _on_detections_2d(self, detections: dict) -> None:
        """Receive per-camera 2D detections for skeleton overlay."""
        self._skeleton_matrix.update_detections(detections)

    def _refresh_matrices(self) -> None:
        """Periodic repaint of both matrix widgets."""
        self._camera_matrix.refresh()
        # Only refresh skeleton matrix when its tab is visible
        if self._central_tabs.currentIndex() == 1:
            self._skeleton_matrix.refresh()

    # ------------------------------------------------------------------
    #  Public API (called from the pipeline thread)
    # ------------------------------------------------------------------
    def push_frame(self, cam_id: int, frame: np.ndarray) -> None:
        """Thread-safe: emit signal to update camera widget."""
        self._sig_frame.emit(cam_id, frame)

    def push_skeleton(self, skeleton: Skeleton) -> None:
        """Thread-safe: emit signal to update skeleton view."""
        self._sig_skeleton.emit(skeleton)

    def push_stats(self, stats: dict) -> None:
        """Thread-safe: emit signal to update per-camera monitoring stats."""
        self._sig_stats.emit(stats)

    def push_detections_2d(self, detections: dict) -> None:
        """Thread-safe: push per-camera 2D detections for skeleton overlay."""
        self._sig_detections_2d.emit(detections)

    def set_fps(self, fps: float) -> None:
        self.lbl_fps.setText(f"FPS: {fps:.1f}")

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(f"Status: {text}")
        self.statusBar().showMessage(text)

    # ------------------------------------------------------------------
    #  Recording
    # ------------------------------------------------------------------
    def _on_record_toggled(self, checked: bool) -> None:
        if checked:
            self.btn_record.setText("\u23F9  Stop Recording")
            self.lbl_rec_time.setVisible(True)
            self.lbl_rec_time.setText("\u23FA REC  00:00")
            self._rec_timer.start()
            self._is_recording = True
            self.record_start.emit()
        else:
            self.btn_record.setText("\u23FA  Record All Cameras")
            self._rec_timer.stop()
            self.lbl_rec_time.setVisible(False)
            self._is_recording = False
            self.record_stop.emit()

    def _update_rec_time(self) -> None:
        """Called by timer — the actual elapsed is pushed via set_rec_elapsed."""
        pass

    def set_rec_elapsed(self, seconds: float) -> None:
        """Update recording time display."""
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        if h:
            self.lbl_rec_time.setText(f"\u23FA REC  {h}:{m:02d}:{s:02d}")
        else:
            self.lbl_rec_time.setText(f"\u23FA REC  {m:02d}:{s:02d}")

    # ------------------------------------------------------------------
    #  Video file sources
    # ------------------------------------------------------------------
    def _open_video_files(self) -> None:
        """Open a file dialog to select video files as camera inputs."""
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open Video Files", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm *.m4v *.mpg *.mpeg *.ts);;All Files (*)",
        )
        if files:
            self.player_add_videos.emit(files)

    # ------------------------------------------------------------------
    #  Video player bar
    # ------------------------------------------------------------------
    def _build_player_bar(self) -> None:
        """Build the video player transport bar (initially hidden)."""
        self._player_bar = QtWidgets.QWidget(self)
        self._player_bar.setFixedHeight(48)
        self._player_bar.setStyleSheet(
            "background: #1a1a2e; border-top: 1px solid #333;"
        )
        layout = QtWidgets.QHBoxLayout(self._player_bar)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(8)

        # Play / Pause
        self._btn_play = QtWidgets.QPushButton("\u25B6")
        self._btn_play.setFixedSize(36, 36)
        self._btn_play.setToolTip("Play / Pause")
        self._btn_play.setStyleSheet(
            "QPushButton { background: #2a2a3e; color: #0f0; border: 1px solid #444; "
            "border-radius: 18px; font-size: 16px; }"
            "QPushButton:hover { background: #444; }"
        )
        self._btn_play.clicked.connect(self._on_player_play_pause)
        layout.addWidget(self._btn_play)

        # Current time
        self._lbl_time = QtWidgets.QLabel("0:00")
        self._lbl_time.setFixedWidth(55)
        self._lbl_time.setStyleSheet("color: #ccc; font-size: 12px; font-family: monospace;")
        layout.addWidget(self._lbl_time)

        # Seek slider
        self._slider_seek = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._slider_seek.setRange(0, 10000)
        self._slider_seek.setStyleSheet(
            "QSlider::groove:horizontal { "
            "  background: #333; height: 6px; border-radius: 3px; }"
            "QSlider::handle:horizontal { "
            "  background: #0a84ff; width: 14px; margin: -4px 0; border-radius: 7px; }"
            "QSlider::sub-page:horizontal { background: #0a84ff; border-radius: 3px; }"
        )
        self._slider_seek.sliderPressed.connect(self._on_seek_pressed)
        self._slider_seek.sliderReleased.connect(self._on_seek_released)
        self._slider_seeking = False
        layout.addWidget(self._slider_seek, stretch=1)

        # Duration
        self._lbl_duration = QtWidgets.QLabel("0:00")
        self._lbl_duration.setFixedWidth(55)
        self._lbl_duration.setStyleSheet("color: #888; font-size: 12px; font-family: monospace;")
        layout.addWidget(self._lbl_duration)

        # Speed
        self._cmb_speed = QtWidgets.QComboBox()
        self._cmb_speed.addItems(["0.25x", "0.5x", "1x", "1.5x", "2x", "4x"])
        self._cmb_speed.setCurrentIndex(2)  # 1x
        self._cmb_speed.setFixedWidth(65)
        self._cmb_speed.setStyleSheet(
            "QComboBox { background: #2a2a2a; color: #ccc; border: 1px solid #444; "
            "border-radius: 3px; padding: 2px 6px; }"
            "QComboBox::drop-down { border: none; }"
            "QComboBox QAbstractItemView { background: #2a2a2a; color: #ccc; "
            "selection-background-color: #444; }"
        )
        self._cmb_speed.currentTextChanged.connect(self._on_speed_changed)
        layout.addWidget(self._cmb_speed)

        # Loop toggle
        self._chk_loop = QtWidgets.QCheckBox("Loop")
        self._chk_loop.setChecked(True)
        self._chk_loop.setStyleSheet("color: #aaa; font-size: 11px;")
        self._chk_loop.toggled.connect(lambda v: self.player_loop.emit(v))
        layout.addWidget(self._chk_loop)

        # Place as a non-movable dock at bottom
        self._player_dock = QtWidgets.QDockWidget("Player", self)
        self._player_dock.setObjectName("player_bar_dock")
        self._player_dock.setWidget(self._player_bar)
        self._player_dock.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        self._player_dock.setTitleBarWidget(QtWidgets.QWidget())  # hide title
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self._player_dock)
        self._player_dock.setVisible(False)  # hidden until video files loaded

    def show_player_bar(self, visible: bool = True) -> None:
        """Show or hide the video player transport bar."""
        self._player_dock.setVisible(visible)
        self._has_video_sources = visible
        if visible:
            self._player_timer.start()
        else:
            self._player_timer.stop()

    def set_player_duration(self, seconds: float) -> None:
        m, s = divmod(int(seconds), 60)
        self._lbl_duration.setText(f"{m}:{s:02d}")

    def _on_player_play_pause(self) -> None:
        self.player_play_pause.emit()

    def _on_seek_pressed(self) -> None:
        self._slider_seeking = True

    def _on_seek_released(self) -> None:
        ratio = self._slider_seek.value() / 10000.0
        self.player_seek.emit(ratio)
        self._slider_seeking = False

    def _on_speed_changed(self, text: str) -> None:
        try:
            speed = float(text.replace("x", ""))
            self.player_speed.emit(speed)
        except ValueError:
            pass

    def _update_player_position(self) -> None:
        """Periodic timer — actual data pushed via update_player_state."""
        pass

    def update_player_state(
        self, position_sec: float, duration_sec: float, ratio: float, paused: bool
    ) -> None:
        """Called from the pipeline to update the player bar."""
        if not self._slider_seeking:
            self._slider_seek.setValue(int(ratio * 10000))
        m, s = divmod(int(position_sec), 60)
        self._lbl_time.setText(f"{m}:{s:02d}")
        self._btn_play.setText("\u25B6" if paused else "\u23F8")

    # ------------------------------------------------------------------
    def _apply_dark_theme(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #121212; color: #e0e0e0; }
            QGroupBox { border: 1px solid #333; border-radius: 4px;
                        margin-top: 8px; padding-top: 14px;
                        font-weight: bold; color: #aaa; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QPushButton { background-color: #2a2a2a; border: 1px solid #444;
                          padding: 6px 16px; border-radius: 3px; color: #ddd; }
            QPushButton:hover { background-color: #444; }
            QPushButton:disabled { color: #666; }
            QCheckBox { spacing: 6px; }
            QLabel { color: #bbb; }
            QStatusBar { background-color: #1a1a1a; color: #888; }
            QDockWidget { color: #ccc; font-weight: bold; }
            QDockWidget::title {
                background: #1a1a2e; padding: 6px; text-align: left;
                border: 1px solid #333;
            }
            QDockWidget::close-button, QDockWidget::float-button {
                background: #2a2a2a; border: 1px solid #444;
                padding: 2px;
            }
            QDockWidget::close-button:hover, QDockWidget::float-button:hover {
                background: #444;
            }
            QTabBar::tab {
                background: #1e1e1e; color: #aaa; padding: 6px 14px;
                border: 1px solid #333; border-bottom: none;
                margin-right: 2px;
            }
            QTabBar::tab:selected { background: #2a2a3e; color: #fff; }
            QTabBar::tab:hover { background: #333; }
        """)
