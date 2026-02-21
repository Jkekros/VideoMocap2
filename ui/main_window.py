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
from typing import Dict, List, Optional

import cv2
import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

from mocap.skeleton import Skeleton, SMPL_BONES
from .camera_dialog import CameraManagerDialog

logger = logging.getLogger(__name__)


class CameraWidget(QtWidgets.QLabel):
    """Displays a single camera feed with optional skeleton overlay and monitoring HUD."""

    def __init__(self, cam_id: int, parent=None):
        super().__init__(parent)
        self.cam_id = cam_id
        self.setMinimumSize(640, 480)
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
        display = frame.copy()

        if skeleton is not None:
            self._draw_skeleton(display, skeleton)

        # Draw monitoring HUD overlay
        self._draw_monitoring_hud(display)

        # Convert BGR → RGB → QImage
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qimg)
        self.setPixmap(pixmap.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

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


class Skeleton3DWidget(QtWidgets.QWidget):
    """Minimal 3-D skeleton view — orthographic projection of the 3-D points."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 600)
        self._skeleton: Optional[Skeleton] = None
        self._rotation_y: float = 0.0  # viewer rotation around Y

    def update_skeleton(self, skeleton: Skeleton) -> None:
        self._skeleton = skeleton
        self.update()

    def paintEvent(self, event):
        if self._skeleton is None:
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor("#1a1a2e"))

        positions = self._skeleton.positions
        confs = self._skeleton.confidences

        if positions.shape[0] == 0:
            painter.end()
            return

        # Simple Y-axis rotation for viewing
        angle = np.radians(self._rotation_y)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
        pts = positions @ rot.T

        # Orthographic projection → screen
        cx, cy = self.width() / 2, self.height() / 2
        scale = min(self.width(), self.height()) * 0.3

        # Centre on pelvis
        if confs[0] > 0:
            origin = pts[0].copy()
        else:
            origin = np.mean(pts[confs > 0], axis=0) if np.any(confs > 0) else np.zeros(3)

        screen = np.zeros((len(pts), 2))
        for i in range(len(pts)):
            p = pts[i] - origin
            screen[i] = [cx + p[0] * scale, cy - p[1] * scale]

        # Draw bones
        pen = QtGui.QPen(QtGui.QColor("#00ff88"), 2)
        painter.setPen(pen)
        for a, b in SMPL_BONES:
            if confs[a] > 0.3 and confs[b] > 0.3:
                painter.drawLine(
                    QtCore.QPointF(*screen[a]),
                    QtCore.QPointF(*screen[b]),
                )

        # Draw joints
        for i in range(len(pts)):
            if confs[i] > 0.3:
                color = QtGui.QColor("#00ff88") if confs[i] > 0.6 else QtGui.QColor("#cccc00")
                painter.setBrush(color)
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawEllipse(QtCore.QPointF(*screen[i]), 4, 4)

        painter.end()

    # Allow rotation with mouse drag
    def mousePressEvent(self, event):
        self._drag_start = event.x()

    def mouseMoveEvent(self, event):
        if hasattr(self, "_drag_start"):
            delta = event.x() - self._drag_start
            self._rotation_y += delta * 0.5
            self._drag_start = event.x()
            self.update()


class MainWindow(QtWidgets.QMainWindow):
    """Top-level window for the VideoMocap application."""

    # Signals for thread-safe GUI updates
    _sig_frame = QtCore.pyqtSignal(int, np.ndarray)
    _sig_skeleton = QtCore.pyqtSignal(object)
    _sig_stats = QtCore.pyqtSignal(dict)  # {cam_id: stats_dict}
    cameras_changed = QtCore.pyqtSignal(list)  # emitted when user changes camera sources

    def __init__(self, num_cameras: int = 1, active_sources=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VideoMocap \u2014 Live Motion Capture")
        self.resize(1920, 1080)
        self.setMinimumSize(1280, 720)
        self._active_sources = active_sources or list(range(num_cameras))

        self._build_menu()
        self._build_ui(num_cameras)
        self._connect_signals()

    # ------------------------------------------------------------------
    def _build_menu(self) -> None:
        menu = self.menuBar()
        cam_menu = menu.addMenu("Cameras")

        self.act_manage_cams = cam_menu.addAction("\U0001F4F7  Manage Cameras...")
        self.act_manage_cams.triggered.connect(self._open_camera_dialog)

    def _open_camera_dialog(self) -> None:
        dlg = CameraManagerDialog(active_sources=self._active_sources, parent=self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            new_sources = dlg.get_active_sources()
            if new_sources != self._active_sources:
                self._active_sources = new_sources
                self._rebuild_camera_widgets(len(new_sources))
                self.cameras_changed.emit(new_sources)
                logger.info("Camera sources updated: %s", new_sources)

    def _rebuild_camera_widgets(self, num_cameras: int) -> None:
        """Recreate camera feed widgets after source list changes."""
        # Remove old widgets from layout
        cam_group = self.findChild(QtWidgets.QGroupBox, "cam_group")
        if cam_group is None:
            return
        layout = cam_group.layout()
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.camera_widgets.clear()
        cols = 2 if num_cameras > 1 else 1
        for idx in range(num_cameras):
            cw = CameraWidget(cam_id=idx)
            r, c = divmod(idx, cols)
            layout.addWidget(cw, r, c)
            self.camera_widgets[idx] = cw

    # ------------------------------------------------------------------
    def _build_ui(self, num_cameras: int) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        main_layout = QtWidgets.QHBoxLayout(central)

        # Left: camera feeds (grid)
        cam_group = QtWidgets.QGroupBox("Camera Feeds")
        cam_group.setObjectName("cam_group")
        cam_layout = QtWidgets.QGridLayout(cam_group)
        self.camera_widgets: Dict[int, CameraWidget] = {}
        cols = 2 if num_cameras > 1 else 1
        for idx in range(num_cameras):
            cw = CameraWidget(cam_id=idx)
            r, c = divmod(idx, cols)
            cam_layout.addWidget(cw, r, c)
            self.camera_widgets[idx] = cw
        main_layout.addWidget(cam_group, stretch=3)

        # Right: 3-D view
        right = QtWidgets.QVBoxLayout()
        skel_group = QtWidgets.QGroupBox("3D Skeleton")
        skel_layout = QtWidgets.QVBoxLayout(skel_group)
        self.skeleton_widget = Skeleton3DWidget()
        skel_layout.addWidget(self.skeleton_widget)
        right.addWidget(skel_group, stretch=3)

        # Controls
        ctrl_group = QtWidgets.QGroupBox("Controls")
        ctrl_layout = QtWidgets.QFormLayout(ctrl_group)

        self.btn_start = QtWidgets.QPushButton("Start Capture")
        self.btn_stop = QtWidgets.QPushButton("Stop Capture")
        self.btn_stop.setEnabled(False)
        self.chk_livelink = QtWidgets.QCheckBox("Send to UE LiveLink")
        self.chk_livelink.setChecked(True)
        self.lbl_fps = QtWidgets.QLabel("FPS: --")
        self.lbl_status = QtWidgets.QLabel("Status: Idle")

        ctrl_layout.addRow(self.btn_start)
        ctrl_layout.addRow(self.btn_stop)
        ctrl_layout.addRow(self.chk_livelink)
        ctrl_layout.addRow(self.lbl_fps)
        ctrl_layout.addRow(self.lbl_status)

        right.addWidget(ctrl_group, stretch=1)
        main_layout.addLayout(right, stretch=2)

        # Status bar
        self.statusBar().showMessage("Ready")

        # Dark theme
        self._apply_dark_theme()

    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        self._sig_frame.connect(self._on_frame)
        self._sig_skeleton.connect(self._on_skeleton)
        self._sig_stats.connect(self._on_stats)

    def _on_frame(self, cam_id: int, frame: np.ndarray) -> None:
        if cam_id in self.camera_widgets:
            self.camera_widgets[cam_id].update_frame(frame)

    def _on_skeleton(self, skeleton: Skeleton) -> None:
        self.skeleton_widget.update_skeleton(skeleton)
        # Also overlay on all camera widgets
        for cw in self.camera_widgets.values():
            if cw.pixmap():
                # Re-render needs the frame — handled by pipeline
                pass

    def _on_stats(self, all_stats: dict) -> None:
        """Update per-camera monitoring stats."""
        for cam_id, stats in all_stats.items():
            if cam_id in self.camera_widgets:
                self.camera_widgets[cam_id].update_stats(stats)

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

    def set_fps(self, fps: float) -> None:
        self.lbl_fps.setText(f"FPS: {fps:.1f}")

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(f"Status: {text}")
        self.statusBar().showMessage(text)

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
        """)
