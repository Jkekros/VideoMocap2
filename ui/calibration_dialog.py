"""
ui.calibration_dialog
=====================
Guided calibration wizard for multi-camera setups using an ArUco cube.

Three steps:
1. **Configure** — set cube edge length
2. **Intrinsic capture** — capture cube images per camera from many angles
3. **Extrinsic capture** — capture synchronised frames across all cameras
4. **Compute & Save**
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from camera.calibrate import (
    DEFAULT_CUBE_SIZE,
    DESIRED_EXTRINSIC_FRAMES,
    DESIRED_INTRINSIC_FRAMES,
    MIN_EXTRINSIC_FRAMES,
    MIN_INTRINSIC_FRAMES,
    detect_cube_markers,
    detect_cube_markers_debug,
    diagnose_dictionary,
    draw_cube_markers,
    generate_cube_net_image,
    run_full_calibration,
    save_calibration,
)
from camera.calibration import CalibrationData

logger = logging.getLogger(__name__)


class CalibrationWizard(QtWidgets.QDialog):
    """
    Multi-step calibration wizard.

    Parameters
    ----------
    grab_frames : callable
        ``grab_frames() -> Dict[int, np.ndarray]``
        Returns a synchronised snapshot from all active cameras.
        Keys are camera IDs, values are BGR images.
    num_cameras : int
        Number of cameras expected.
    parent : QWidget or None
    """

    # Emitted with the resulting CalibrationData and .npz save path
    calibration_complete = QtCore.pyqtSignal(object, str)

    def __init__(
        self,
        grab_frames,
        num_cameras: int = 1,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Camera Calibration Wizard — CalibFX Cube")
        self.setMinimumSize(900, 640)
        self.setModal(True)

        self._grab_frames = grab_frames
        self._num_cameras = num_cameras

        # Calibration parameters
        self._cube_size = DEFAULT_CUBE_SIZE

        # Captured data
        self._intrinsic_images: Dict[int, List[np.ndarray]] = {}
        self._sync_frames: List[Dict[int, np.ndarray]] = []

        # Auto-capture timer
        self._auto_timer = QtCore.QTimer(self)
        self._auto_timer.setInterval(1500)  # 1.5s between auto-captures
        self._auto_timer.timeout.connect(self._auto_capture_tick)
        self._auto_mode = False

        # Preview refresh timer
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setInterval(100)  # ~10 fps preview
        self._preview_timer.timeout.connect(self._refresh_preview)

        # Debug window (lazy-created)
        self._debug_window: Optional[_DebugWindow] = None
        self._debug_enabled = False

        self._build_ui()
        self._set_step(0)

    # ------------------------------------------------------------------
    #  UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)

        # --- Header ---
        self._header = QtWidgets.QLabel()
        self._header.setStyleSheet("font-size: 16px; font-weight: bold; padding: 6px;")
        root.addWidget(self._header)

        # --- Stacked pages ---
        self._stack = QtWidgets.QStackedWidget()
        root.addWidget(self._stack, stretch=1)

        self._stack.addWidget(self._build_config_page())    # 0
        self._stack.addWidget(self._build_intrinsic_page()) # 1
        self._stack.addWidget(self._build_extrinsic_page()) # 2
        self._stack.addWidget(self._build_compute_page())   # 3

        # --- Navigation ---
        nav = QtWidgets.QHBoxLayout()
        self._btn_back = QtWidgets.QPushButton("Back")
        self._btn_back.clicked.connect(self._go_back)
        self._btn_next = QtWidgets.QPushButton("Next")
        self._btn_next.clicked.connect(self._go_next)
        self._btn_cancel = QtWidgets.QPushButton("Cancel")
        self._btn_cancel.clicked.connect(self.reject)
        nav.addWidget(self._btn_back)
        nav.addStretch()
        nav.addWidget(self._btn_cancel)
        nav.addWidget(self._btn_next)
        root.addLayout(nav)

    # ---- Page 0: Configuration ------------------------------------------
    def _build_config_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        form.setContentsMargins(20, 20, 20, 20)

        info = QtWidgets.QLabel(
            "Configure your CalibFX ArUco calibration cube.\n\n"
            "Layout: Front & Back 3×3 (IDs 615-623 / 602-610),\n"
            "Left & Right 2×2 (IDs 624-627 / 611-614), Top 1 (ID 628).\n"
            "Dictionary: DICT_6X6_1000   |   Default edge: 440 mm."
        )
        info.setWordWrap(True)
        form.addRow(info)

        self._spin_cube_size = QtWidgets.QDoubleSpinBox()
        self._spin_cube_size.setRange(0.01, 2.0)
        self._spin_cube_size.setDecimals(3)
        self._spin_cube_size.setSingleStep(0.01)
        self._spin_cube_size.setSuffix(" m")
        self._spin_cube_size.setValue(self._cube_size)
        form.addRow("Cube edge length:", self._spin_cube_size)

        self._lbl_cameras = QtWidgets.QLabel(f"Cameras detected: {self._num_cameras}")
        form.addRow(self._lbl_cameras)

        # Debug toggle
        self._chk_debug = QtWidgets.QCheckBox("Show Detection Debug Window")
        self._chk_debug.setToolTip(
            "Opens a window showing Raw / CLAHE / Bilateral+CLAHE\n"
            "preprocessing with detected and rejected markers."
        )
        self._chk_debug.toggled.connect(self._toggle_debug)
        form.addRow(self._chk_debug)

        # Diagnose dictionary button
        btn_diagnose = QtWidgets.QPushButton("Diagnose ArUco Dictionary (grab frame & test all)")
        btn_diagnose.setToolTip(
            "Captures a frame and tests every ArUco/AprilTag dictionary\n"
            "to find which one decodes the markers on your cube."
        )
        btn_diagnose.clicked.connect(self._run_dictionary_diagnosis)
        form.addRow(btn_diagnose)

        # Diagnosis result text
        self._diag_result = QtWidgets.QTextEdit()
        self._diag_result.setReadOnly(True)
        self._diag_result.setMaximumHeight(200)
        self._diag_result.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self._diag_result.setVisible(False)
        form.addRow(self._diag_result)

        # Print cube net button
        btn_print = QtWidgets.QPushButton("Save Printable Cube Net (PNG)...")
        btn_print.clicked.connect(self._save_cube_net)
        form.addRow(btn_print)

        # Preview of cube net
        self._cube_net_preview = QtWidgets.QLabel()
        self._cube_net_preview.setAlignment(QtCore.Qt.AlignCenter)
        self._cube_net_preview.setMinimumHeight(200)
        self._cube_net_preview.setStyleSheet("background: #fff; border: 1px solid #888;")
        form.addRow(self._cube_net_preview)

        # Show initial preview
        self._update_cube_net_preview()

        return page

    def _update_cube_net_preview(self) -> None:
        """Render a small preview of the cube net."""
        try:
            net = generate_cube_net_image(
                cube_size_mm=self._spin_cube_size.value() * 1000,
                dpi=72,
            )
            rgb = cv2.cvtColor(net, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, w * ch, QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg)
            scaled = pix.scaled(
                self._cube_net_preview.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self._cube_net_preview.setPixmap(scaled)
        except Exception:
            pass

    def _save_cube_net(self) -> None:
        """Export a high-DPI printable cube net PNG."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Cube Net", "aruco_cube_net.png", "PNG Images (*.png)"
        )
        if not path:
            return
        generate_cube_net_image(
            cube_size_mm=self._spin_cube_size.value() * 1000,
            dpi=300,
            output_path=path,
        )
        QtWidgets.QMessageBox.information(
            self, "Saved", f"Cube net saved to:\n{path}\n\nPrint at 100% scale (no fit-to-page)."
        )

    # ---- Debug window management ----------------------------------------
    def _toggle_debug(self, enabled: bool) -> None:
        self._debug_enabled = enabled
        if enabled:
            if self._debug_window is None:
                self._debug_window = _DebugWindow(parent=None)
            self._debug_window.show()
            self._debug_window.raise_()
        else:
            if self._debug_window is not None:
                self._debug_window.hide()

    def _update_debug_window(self, debug_image: np.ndarray) -> None:
        """Push a new debug composite image to the debug window."""
        if self._debug_window is not None and self._debug_window.isVisible():
            self._debug_window.update_image(debug_image)

    def _run_dictionary_diagnosis(self) -> None:
        """Grab one frame and test all ArUco/AprilTag dictionaries."""
        try:
            frames = self._grab_frames()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Error", f"Cannot grab frames:\n{exc}")
            return

        if not frames:
            QtWidgets.QMessageBox.warning(self, "No frames", "No camera frames available.")
            return

        # Use the first available camera
        cid = sorted(frames.keys())[0]
        img = frames[cid]

        self._diag_result.setVisible(True)
        self._diag_result.setText(f"Running diagnosis on camera {cid}...\nPlease wait...")
        QtWidgets.QApplication.processEvents()

        report, debug_img = diagnose_dictionary(img)

        self._diag_result.setText(report)

        # Show result in the debug window too
        if self._debug_window is None:
            self._debug_window = _DebugWindow(parent=None)
        self._debug_window.setWindowTitle("Dictionary Diagnosis Result")
        self._debug_window.update_image(debug_img)
        self._debug_window.show()
        self._debug_window.raise_()

    def closeEvent(self, event) -> None:
        """Clean up the debug window when the wizard closes."""
        if self._debug_window is not None:
            self._debug_window.close()
            self._debug_window = None
        super().closeEvent(event)

    # ---- Page 1: Intrinsic capture --------------------------------------
    def _build_intrinsic_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        info = QtWidgets.QLabel(
            "Show the calibration cube to each camera from different angles.\n"
            "At least one face (with its markers) must be visible per frame.\n"
            "Press 'Capture' or enable 'Auto Capture' to collect frames.\n"
            "Each camera needs at least 10 good frames (20 recommended)."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Camera selector
        cam_row = QtWidgets.QHBoxLayout()
        cam_row.addWidget(QtWidgets.QLabel("Camera:"))
        self._combo_cam = QtWidgets.QComboBox()
        cam_row.addWidget(self._combo_cam)
        self._lbl_intr_count = QtWidgets.QLabel("0 / 20 frames")
        cam_row.addWidget(self._lbl_intr_count)
        cam_row.addStretch()
        layout.addLayout(cam_row)

        # Preview
        self._intr_preview = QtWidgets.QLabel()
        self._intr_preview.setAlignment(QtCore.Qt.AlignCenter)
        self._intr_preview.setMinimumSize(640, 400)
        self._intr_preview.setStyleSheet("background: #1a1a2e; border: 1px solid #333;")
        layout.addWidget(self._intr_preview, stretch=1)

        # Status
        self._intr_status = QtWidgets.QLabel("Waiting for cube markers...")
        self._intr_status.setStyleSheet("padding: 4px;")
        layout.addWidget(self._intr_status)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self._btn_capture_intr = QtWidgets.QPushButton("Capture Frame")
        self._btn_capture_intr.clicked.connect(self._capture_intrinsic)
        btn_row.addWidget(self._btn_capture_intr)

        self._chk_auto_intr = QtWidgets.QCheckBox("Auto Capture")
        self._chk_auto_intr.toggled.connect(self._toggle_auto_intrinsic)
        btn_row.addWidget(self._chk_auto_intr)

        self._btn_clear_intr = QtWidgets.QPushButton("Clear Camera Frames")
        self._btn_clear_intr.clicked.connect(self._clear_intrinsic_cam)
        btn_row.addWidget(self._btn_clear_intr)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Progress per camera
        self._intr_progress = QtWidgets.QProgressBar()
        self._intr_progress.setRange(0, DESIRED_INTRINSIC_FRAMES)
        layout.addWidget(self._intr_progress)

        return page

    # ---- Page 2: Extrinsic capture --------------------------------------
    def _build_extrinsic_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        info = QtWidgets.QLabel(
            "Place the calibration cube so ALL cameras can see markers.\n"
            "Rotate and move it between captures for coverage.\n"
            "Need at least 5 synchronised captures (15 recommended)."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Multi-camera preview (simple grid)
        self._extr_preview = QtWidgets.QLabel()
        self._extr_preview.setAlignment(QtCore.Qt.AlignCenter)
        self._extr_preview.setMinimumSize(640, 400)
        self._extr_preview.setStyleSheet("background: #1a1a2e; border: 1px solid #333;")
        layout.addWidget(self._extr_preview, stretch=1)

        # Status
        self._extr_status = QtWidgets.QLabel("Waiting for cube markers in all cameras...")
        self._extr_status.setStyleSheet("padding: 4px;")
        layout.addWidget(self._extr_status)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self._btn_capture_extr = QtWidgets.QPushButton("Capture Sync Frame")
        self._btn_capture_extr.clicked.connect(self._capture_extrinsic)
        btn_row.addWidget(self._btn_capture_extr)

        self._chk_auto_extr = QtWidgets.QCheckBox("Auto Capture")
        self._chk_auto_extr.toggled.connect(self._toggle_auto_extrinsic)
        btn_row.addWidget(self._chk_auto_extr)

        self._btn_clear_extr = QtWidgets.QPushButton("Clear All")
        self._btn_clear_extr.clicked.connect(self._clear_extrinsic)
        btn_row.addWidget(self._btn_clear_extr)
        btn_row.addStretch()

        self._lbl_extr_count = QtWidgets.QLabel("0 / 15 frames")
        btn_row.addWidget(self._lbl_extr_count)
        layout.addLayout(btn_row)

        # Progress
        self._extr_progress = QtWidgets.QProgressBar()
        self._extr_progress.setRange(0, DESIRED_EXTRINSIC_FRAMES)
        layout.addWidget(self._extr_progress)

        return page

    # ---- Page 3: Compute & Save -----------------------------------------
    def _build_compute_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        self._compute_log = QtWidgets.QTextEdit()
        self._compute_log.setReadOnly(True)
        self._compute_log.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        layout.addWidget(self._compute_log, stretch=1)

        self._compute_progress = QtWidgets.QProgressBar()
        self._compute_progress.setRange(0, 0)  # indeterminate
        layout.addWidget(self._compute_progress)

        return page

    # ------------------------------------------------------------------
    #  Step navigation
    # ------------------------------------------------------------------
    _STEP_TITLES = [
        "Step 1 / 4 — Calibration Cube Configuration",
        "Step 2 / 4 — Intrinsic Calibration (per camera)",
        "Step 3 / 4 — Extrinsic Calibration (all cameras)",
        "Step 4 / 4 — Computing Calibration...",
    ]

    def _set_step(self, step: int) -> None:
        self._step = step
        self._stack.setCurrentIndex(step)
        self._header.setText(self._STEP_TITLES[step])
        self._btn_back.setEnabled(step > 0 and step < 3)
        self._btn_next.setEnabled(step < 3)
        self._btn_next.setText("Compute" if step == 2 else "Next")

        if step == 1:
            self._populate_cam_combo()
            self._preview_timer.start()
        elif step == 2:
            self._preview_timer.start()
        else:
            self._preview_timer.stop()
            self._auto_timer.stop()

        if step == 3:
            self._run_calibration()

    def _go_next(self) -> None:
        if self._step == 0:
            self._apply_config()
            if self._num_cameras < 2:
                QtWidgets.QMessageBox.warning(
                    self, "Not enough cameras",
                    "At least 2 cameras are required for stereo calibration.\n"
                    "Please add more cameras first.",
                )
                return
            self._set_step(1)

        elif self._step == 1:
            # Validate intrinsic data
            for cid in range(self._num_cameras):
                count = len(self._intrinsic_images.get(cid, []))
                if count < MIN_INTRINSIC_FRAMES:
                    QtWidgets.QMessageBox.warning(
                        self, "Not enough frames",
                        f"Camera {cid} has only {count} frames "
                        f"(need at least {MIN_INTRINSIC_FRAMES}).\n"
                        "Please capture more cube images.",
                    )
                    return
            self._set_step(2)

        elif self._step == 2:
            if len(self._sync_frames) < MIN_EXTRINSIC_FRAMES:
                QtWidgets.QMessageBox.warning(
                    self, "Not enough sync frames",
                    f"Only {len(self._sync_frames)} synchronised captures "
                    f"(need at least {MIN_EXTRINSIC_FRAMES}).\n"
                    "Please capture more frames with the board visible in ALL cameras.",
                )
                return
            self._set_step(3)

    def _go_back(self) -> None:
        if self._step > 0:
            self._set_step(self._step - 1)

    def _apply_config(self) -> None:
        self._cube_size = self._spin_cube_size.value()

    # ------------------------------------------------------------------
    #  Intrinsic capture
    # ------------------------------------------------------------------
    def _populate_cam_combo(self) -> None:
        self._combo_cam.clear()
        for i in range(self._num_cameras):
            count = len(self._intrinsic_images.get(i, []))
            self._combo_cam.addItem(f"Camera {i}  ({count} frames)")
        self._combo_cam.currentIndexChanged.connect(self._update_intrinsic_ui)

    def _current_cam(self) -> int:
        return self._combo_cam.currentIndex()

    def _update_intrinsic_ui(self) -> None:
        cid = self._current_cam()
        count = len(self._intrinsic_images.get(cid, []))
        self._lbl_intr_count.setText(f"{count} / {DESIRED_INTRINSIC_FRAMES} frames")
        self._intr_progress.setValue(min(count, DESIRED_INTRINSIC_FRAMES))

    def _capture_intrinsic(self) -> None:
        """Capture a single intrinsic frame for the selected camera."""
        frames = self._grab_frames()
        cid = self._current_cam()
        if cid not in frames:
            self._intr_status.setText(f"Camera {cid} not available!")
            return

        img = frames[cid]
        detections = detect_cube_markers(img)
        if detections is None:
            self._intr_status.setText("No cube markers detected — show a face to the camera")
            return

        if cid not in self._intrinsic_images:
            self._intrinsic_images[cid] = []
        self._intrinsic_images[cid].append(img.copy())
        count = len(self._intrinsic_images[cid])
        n_markers = len(detections)

        self._intr_status.setText(f"Captured frame {count} for camera {cid} ({n_markers} markers)")
        self._update_intrinsic_ui()
        self._combo_cam.setItemText(cid, f"Camera {cid}  ({count} frames)")

    def _clear_intrinsic_cam(self) -> None:
        cid = self._current_cam()
        self._intrinsic_images[cid] = []
        self._update_intrinsic_ui()
        self._combo_cam.setItemText(cid, f"Camera {cid}  (0 frames)")
        self._intr_status.setText(f"Cleared frames for camera {cid}")

    def _toggle_auto_intrinsic(self, enabled: bool) -> None:
        self._auto_mode = enabled
        self._auto_step = "intrinsic"
        if enabled:
            self._auto_timer.start()
        else:
            self._auto_timer.stop()

    # ------------------------------------------------------------------
    #  Extrinsic capture
    # ------------------------------------------------------------------
    def _capture_extrinsic(self) -> None:
        """Capture a synchronised frame from all cameras."""
        frames = self._grab_frames()
        if len(frames) < self._num_cameras:
            self._extr_status.setText(
                f"Only {len(frames)}/{self._num_cameras} cameras returned frames"
            )
            return

        # Check all cameras see at least one cube face
        all_found = True
        for cid, img in frames.items():
            det = detect_cube_markers(img)
            if det is None:
                all_found = False
                self._extr_status.setText(
                    f"No cube markers in camera {cid} — adjust placement"
                )
                break

        if not all_found:
            return

        # Save copies
        self._sync_frames.append({cid: img.copy() for cid, img in frames.items()})
        count = len(self._sync_frames)
        self._lbl_extr_count.setText(f"{count} / {DESIRED_EXTRINSIC_FRAMES} frames")
        self._extr_progress.setValue(min(count, DESIRED_EXTRINSIC_FRAMES))
        self._extr_status.setText(f"Captured sync frame {count}")

    def _clear_extrinsic(self) -> None:
        self._sync_frames.clear()
        self._lbl_extr_count.setText("0 / 15 frames")
        self._extr_progress.setValue(0)
        self._extr_status.setText("Cleared all sync frames")

    def _toggle_auto_extrinsic(self, enabled: bool) -> None:
        self._auto_mode = enabled
        self._auto_step = "extrinsic"
        if enabled:
            self._auto_timer.start()
        else:
            self._auto_timer.stop()

    # ------------------------------------------------------------------
    #  Auto-capture timer tick
    # ------------------------------------------------------------------
    def _auto_capture_tick(self) -> None:
        if not self._auto_mode:
            self._auto_timer.stop()
            return
        if hasattr(self, '_auto_step') and self._auto_step == "extrinsic":
            self._capture_extrinsic()
        else:
            self._capture_intrinsic()

    # ------------------------------------------------------------------
    #  Live preview
    # ------------------------------------------------------------------
    def _refresh_preview(self) -> None:
        """Grab frames and show live preview with ArUco marker overlay."""
        try:
            frames = self._grab_frames()
        except Exception:
            return

        if self._step == 1:
            self._show_intrinsic_preview(frames)
        elif self._step == 2:
            self._show_extrinsic_preview(frames)

    def _show_intrinsic_preview(self, frames: Dict[int, np.ndarray]) -> None:
        cid = self._current_cam()
        if cid not in frames:
            return
        img = frames[cid].copy()

        if self._debug_enabled:
            # Use debug variant that returns all preprocessing panels
            detections, debug_img = detect_cube_markers_debug(img)
            self._update_debug_window(debug_img)
        else:
            detections = detect_cube_markers(img)

        if detections is not None:
            img = draw_cube_markers(img, detections)
            n = len(detections)
            self._intr_status.setText(f"{n} marker(s) detected — press Capture")
            self._intr_status.setStyleSheet("padding: 4px; color: #00ff88;")
        else:
            self._intr_status.setText("No cube markers detected")
            self._intr_status.setStyleSheet("padding: 4px; color: #ff8800;")

        self._set_preview_pixmap(self._intr_preview, img)

    def _show_extrinsic_preview(self, frames: Dict[int, np.ndarray]) -> None:
        """Show a grid of all cameras with ArUco marker overlay."""
        cam_ids = sorted(frames.keys())
        n = len(cam_ids)
        if n == 0:
            return

        # Calculate grid layout
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))

        # Target cell size
        cell_w, cell_h = 320, 240

        canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        all_found = True

        for idx, cid in enumerate(cam_ids):
            img = frames[cid].copy()

            # Use debug detection for the first camera if debug is on
            if self._debug_enabled and idx == 0:
                detections, debug_img = detect_cube_markers_debug(img)
                self._update_debug_window(debug_img)
            else:
                detections = detect_cube_markers(img)

            if detections is not None:
                img = draw_cube_markers(img, detections)
            else:
                all_found = False
                # Red border for missing markers
                cv2.rectangle(img, (0, 0), (img.shape[1]-1, img.shape[0]-1),
                              (0, 0, 255), 4)

            # Resize to cell
            cell = cv2.resize(img, (cell_w, cell_h))
            # Camera label
            n_markers = len(detections) if detections else 0
            cv2.putText(cell, f"Cam {cid} ({n_markers}m)", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            r, c = divmod(idx, cols)
            canvas[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = cell

        if all_found:
            self._extr_status.setText("All cameras see the cube — press Capture")
            self._extr_status.setStyleSheet("padding: 4px; color: #00ff88;")
        else:
            self._extr_status.setText("Cube not visible in all cameras")
            self._extr_status.setStyleSheet("padding: 4px; color: #ff8800;")

        self._set_preview_pixmap(self._extr_preview, canvas)

    def _set_preview_pixmap(self, label: QtWidgets.QLabel, image: np.ndarray) -> None:
        """Convert BGR image to QPixmap and set on label, scaled to fit."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, w * ch, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        scaled = pix.scaled(
            label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        label.setPixmap(scaled)

    # ------------------------------------------------------------------
    #  Compute calibration
    # ------------------------------------------------------------------
    def _run_calibration(self) -> None:
        """Run the full calibration in a worker thread."""
        self._compute_log.clear()
        self._log("Starting calibration...")
        self._log(f"Cube: {self._cube_size*1000:.1f} mm edge")
        self._log(f"Cameras: {self._num_cameras}")
        for cid in sorted(self._intrinsic_images.keys()):
            self._log(f"  Camera {cid}: {len(self._intrinsic_images[cid])} intrinsic frames")
        self._log(f"  Sync frames: {len(self._sync_frames)}")
        self._log("")

        # Run in a QThread to avoid freezing the UI
        self._worker = _CalibWorker(
            self._intrinsic_images,
            self._sync_frames,
            self._cube_size,
        )
        self._worker.log_message.connect(self._log)
        self._worker.finished_ok.connect(self._on_calib_done)
        self._worker.finished_error.connect(self._on_calib_error)
        self._worker.start()

    def _log(self, msg: str) -> None:
        self._compute_log.append(msg)
        QtWidgets.QApplication.processEvents()

    def _on_calib_done(self, calib: CalibrationData) -> None:
        self._compute_progress.setRange(0, 1)
        self._compute_progress.setValue(1)

        # Save to project folder
        save_path = str(Path.cwd() / "calibration.npz")
        save_calibration(calib, save_path)
        self._log(f"\nCalibration saved to: {save_path}")
        self._log(f"Total cameras calibrated: {calib.num_cameras}")
        self._log("\nDone! You can close this dialog.")

        self._btn_next.setText("Done")
        self._btn_next.setEnabled(True)
        self._btn_next.clicked.disconnect()
        self._btn_next.clicked.connect(lambda: self._finish(calib, save_path))

    def _on_calib_error(self, msg: str) -> None:
        self._compute_progress.setRange(0, 1)
        self._compute_progress.setValue(0)
        self._log(f"\nERROR: {msg}")
        self._log("Please go back and capture more frames.")
        self._btn_back.setEnabled(True)

    def _finish(self, calib: CalibrationData, path: str) -> None:
        self.calibration_complete.emit(calib, path)
        self.accept()


# -----------------------------------------------------------------------
#  Debug / diagnostic window
# -----------------------------------------------------------------------
class _DebugWindow(QtWidgets.QWidget):
    """Floating window showing ArUco detection preprocessing variants.

    Displays Raw | CLAHE | Bilateral+CLAHE side-by-side with detected
    markers (green), rejected candidates (red), and a merged summary.
    """

    def __init__(self, parent=None):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle("ArUco Detection — Debug View")
        self.setMinimumSize(960, 360)
        self.resize(1280, 480)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Image label (scrollable would be overkill — just scale to fit)
        self._label = QtWidgets.QLabel()
        self._label.setAlignment(QtCore.Qt.AlignCenter)
        self._label.setStyleSheet("background: #111; border: 1px solid #333;")
        self._label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        layout.addWidget(self._label)

        # Legend bar
        legend = QtWidgets.QLabel(
            "<span style='color:#00ff64'>■</span> Cube marker&nbsp;&nbsp;"
            "<span style='color:#00b4ff'>■</span> Other marker&nbsp;&nbsp;"
            "<span style='color:#c80000'>■</span> Rejected candidate"
        )
        legend.setStyleSheet("font-size: 11px; padding: 2px 4px;")
        layout.addWidget(legend)

        self._last_image: Optional[np.ndarray] = None

    def update_image(self, bgr: np.ndarray) -> None:
        """Display a new debug composite image."""
        self._last_image = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = w * ch
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        scaled = pix.scaled(
            self._label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self._label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        """Re-scale the image when the window is resized."""
        super().resizeEvent(event)
        if self._last_image is not None:
            self.update_image(self._last_image)


# -----------------------------------------------------------------------
#  Worker thread for calibration computation
# -----------------------------------------------------------------------
class _CalibWorker(QtCore.QThread):
    log_message = QtCore.pyqtSignal(str)
    finished_ok = QtCore.pyqtSignal(object)   # CalibrationData
    finished_error = QtCore.pyqtSignal(str)

    def __init__(
        self,
        intrinsic_images: Dict[int, List[np.ndarray]],
        sync_frames: List[Dict[int, np.ndarray]],
        cube_size: float,
    ):
        super().__init__()
        self._intrinsic_images = intrinsic_images
        self._sync_frames = sync_frames
        self._cube_size = cube_size

    def run(self) -> None:
        try:
            # Redirect logging to our signal
            handler = _SignalLogHandler(self.log_message)
            cal_logger = logging.getLogger("camera.calibrate")
            cal_logger.addHandler(handler)

            calib = run_full_calibration(
                intrinsic_images=self._intrinsic_images,
                sync_frames=self._sync_frames,
                cube_size=self._cube_size,
            )

            cal_logger.removeHandler(handler)

            if calib is None:
                self.finished_error.emit("Calibration computation failed — see log above.")
            else:
                self.finished_ok.emit(calib)
        except Exception as exc:
            self.finished_error.emit(str(exc))


class _SignalLogHandler(logging.Handler):
    """Routes log records to a Qt signal."""
    def __init__(self, signal):
        super().__init__()
        self._signal = signal

    def emit(self, record):
        self._signal.emit(self.format(record))
