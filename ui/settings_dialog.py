"""
ui.settings_dialog
==================
Modal dialog for editing VideoMocap application settings.

Settings are grouped into tabs matching the ``config.yaml`` sections:
  - Camera (resolution, fps, frame cap)
  - Mocap  (keypoint engine, triangulation)
  - Unreal Engine (LiveLink host/port, protocol, subject)
  - Gloves (enable, host, port, protocol)
  - UI     (overlay, 3-D viewport, dark mode)
  - Logging
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from PyQt5 import QtCore, QtGui, QtWidgets

logger = logging.getLogger(__name__)


class SettingsDialog(QtWidgets.QDialog):
    """Settings editor backed by a ``config`` dict (mirrors config.yaml)."""

    # Emitted with the full updated config dict when user clicks OK
    settings_applied = QtCore.pyqtSignal(dict)

    def __init__(self, config: Dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumSize(560, 520)
        self.resize(620, 580)
        self._config = config

        self._build_ui()
        self._load_from_config()

    # ------------------------------------------------------------------
    #  Build UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        self._tabs = QtWidgets.QTabWidget()
        layout.addWidget(self._tabs, stretch=1)

        # --- Camera tab ---
        cam_page = QtWidgets.QWidget()
        cam_form = QtWidgets.QFormLayout(cam_page)
        self._cam_width = QtWidgets.QSpinBox()
        self._cam_width.setRange(160, 7680)
        self._cam_width.setSingleStep(160)
        self._cam_height = QtWidgets.QSpinBox()
        self._cam_height.setRange(120, 4320)
        self._cam_height.setSingleStep(120)
        self._cam_fps = QtWidgets.QSpinBox()
        self._cam_fps.setRange(1, 240)
        self._cam_max_fps = QtWidgets.QSpinBox()
        self._cam_max_fps.setRange(0, 240)
        self._cam_max_fps.setSpecialValueText("Unlimited")
        cam_form.addRow("Width:", self._cam_width)
        cam_form.addRow("Height:", self._cam_height)
        cam_form.addRow("Camera FPS:", self._cam_fps)
        cam_form.addRow("Max FPS (frame cap):", self._cam_max_fps)
        self._tabs.addTab(cam_page, "Camera")

        # --- Mocap tab ---
        mocap_page = QtWidgets.QWidget()
        mocap_form = QtWidgets.QFormLayout(mocap_page)
        self._mocap_engine = QtWidgets.QComboBox()
        self._mocap_engine.addItems(["mediapipe", "openpose"])
        self._tri_min_cams = QtWidgets.QSpinBox()
        self._tri_min_cams.setRange(2, 16)
        self._tri_reproj = QtWidgets.QDoubleSpinBox()
        self._tri_reproj.setRange(0.1, 100.0)
        self._tri_reproj.setSingleStep(0.5)
        mocap_form.addRow("Keypoint Engine:", self._mocap_engine)
        mocap_form.addRow("Min cameras (triangulation):", self._tri_min_cams)
        mocap_form.addRow("Reprojection threshold:", self._tri_reproj)
        self._tabs.addTab(mocap_page, "Mocap")

        # --- Unreal tab ---
        ue_page = QtWidgets.QWidget()
        ue_form = QtWidgets.QFormLayout(ue_page)
        self._ue_enabled = QtWidgets.QCheckBox("Enable LiveLink")
        self._ue_host = QtWidgets.QLineEdit()
        self._ue_host.setPlaceholderText("127.0.0.1")
        self._ue_port = QtWidgets.QSpinBox()
        self._ue_port.setRange(1, 65535)
        self._ue_subject = QtWidgets.QLineEdit()
        self._ue_subject.setPlaceholderText("VideoMocapSubject")
        self._ue_protocol = QtWidgets.QComboBox()
        self._ue_protocol.addItems(["livelink_udp", "json_udp"])
        self._ue_convert = QtWidgets.QCheckBox("Convert coordinates (UE axis)")
        self._ue_max_rate = QtWidgets.QSpinBox()
        self._ue_max_rate.setRange(0, 240)
        self._ue_max_rate.setSpecialValueText("Unlimited")
        ue_form.addRow(self._ue_enabled)
        ue_form.addRow("Host:", self._ue_host)
        ue_form.addRow("Port:", self._ue_port)
        ue_form.addRow("Subject Name:", self._ue_subject)
        ue_form.addRow("Protocol:", self._ue_protocol)
        ue_form.addRow(self._ue_convert)
        ue_form.addRow("Max send rate:", self._ue_max_rate)
        self._tabs.addTab(ue_page, "Unreal Engine")

        # --- Gloves tab ---
        glove_page = QtWidgets.QWidget()
        glove_form = QtWidgets.QFormLayout(glove_page)
        self._glove_enabled = QtWidgets.QCheckBox("Enable Manus Gloves")
        self._glove_host = QtWidgets.QLineEdit()
        self._glove_host.setPlaceholderText("0.0.0.0")
        self._glove_port = QtWidgets.QSpinBox()
        self._glove_port.setRange(1, 65535)
        self._glove_protocol = QtWidgets.QComboBox()
        self._glove_protocol.addItems(["json", "binary"])
        glove_form.addRow(self._glove_enabled)
        glove_form.addRow("Host:", self._glove_host)
        glove_form.addRow("Port:", self._glove_port)
        glove_form.addRow("Protocol:", self._glove_protocol)
        self._tabs.addTab(glove_page, "Gloves")

        # --- UI tab ---
        ui_page = QtWidgets.QWidget()
        ui_form = QtWidgets.QFormLayout(ui_page)
        self._ui_skeleton_overlay = QtWidgets.QCheckBox("Show skeleton overlay")
        self._ui_3d_viewport = QtWidgets.QCheckBox("Show 3D viewport")
        self._ui_dark_mode = QtWidgets.QCheckBox("Dark mode")
        ui_form.addRow(self._ui_skeleton_overlay)
        ui_form.addRow(self._ui_3d_viewport)
        ui_form.addRow(self._ui_dark_mode)
        self._tabs.addTab(ui_page, "UI")

        # --- Logging tab ---
        log_page = QtWidgets.QWidget()
        log_form = QtWidgets.QFormLayout(log_page)
        self._log_level = QtWidgets.QComboBox()
        self._log_level.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self._log_file = QtWidgets.QLineEdit()
        self._log_file.setPlaceholderText("videomocap.log")
        log_form.addRow("Log level:", self._log_level)
        log_form.addRow("Log file:", self._log_file)
        self._tabs.addTab(log_page, "Logging")

        # --- Buttons ---
        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel
            | QtWidgets.QDialogButtonBox.Apply
        )
        btn_box.accepted.connect(self._on_ok)
        btn_box.rejected.connect(self.reject)
        apply_btn = btn_box.button(QtWidgets.QDialogButtonBox.Apply)
        if apply_btn:
            apply_btn.clicked.connect(self._on_apply)
        layout.addWidget(btn_box)

    # ------------------------------------------------------------------
    #  Load / Save
    # ------------------------------------------------------------------
    def _load_from_config(self) -> None:
        """Populate widgets from config dict."""
        cam = self._config.get("cameras", {})
        self._cam_width.setValue(cam.get("width", 1280))
        self._cam_height.setValue(cam.get("height", 720))
        self._cam_fps.setValue(cam.get("fps", 30))
        self._cam_max_fps.setValue(cam.get("max_fps", 0))

        mocap = self._config.get("mocap", {})
        engine = mocap.get("keypoint_engine", "mediapipe")
        idx = self._mocap_engine.findText(engine, QtCore.Qt.MatchFixedString)
        if idx >= 0:
            self._mocap_engine.setCurrentIndex(idx)
        tri = mocap.get("triangulation", {})
        self._tri_min_cams.setValue(tri.get("min_cameras", 2))
        self._tri_reproj.setValue(tri.get("reproj_threshold", 10.0))

        ue = self._config.get("unreal", {})
        self._ue_enabled.setChecked(ue.get("enabled", True))
        self._ue_host.setText(ue.get("host", "127.0.0.1"))
        self._ue_port.setValue(ue.get("port", 11111))
        self._ue_subject.setText(ue.get("subject_name", "VideoMocapSubject"))
        proto = ue.get("protocol", "livelink_udp")
        idx = self._ue_protocol.findText(proto, QtCore.Qt.MatchFixedString)
        if idx >= 0:
            self._ue_protocol.setCurrentIndex(idx)
        self._ue_convert.setChecked(ue.get("convert_coordinates", True))
        self._ue_max_rate.setValue(ue.get("max_send_rate", 0))

        glove = self._config.get("gloves", {})
        self._glove_enabled.setChecked(glove.get("enabled", False))
        self._glove_host.setText(glove.get("host", "0.0.0.0"))
        self._glove_port.setValue(glove.get("port", 7777))
        gproto = glove.get("protocol", "json")
        idx = self._glove_protocol.findText(gproto, QtCore.Qt.MatchFixedString)
        if idx >= 0:
            self._glove_protocol.setCurrentIndex(idx)

        ui = self._config.get("ui", {})
        self._ui_skeleton_overlay.setChecked(ui.get("show_skeleton_overlay", True))
        self._ui_3d_viewport.setChecked(ui.get("show_3d_viewport", True))
        self._ui_dark_mode.setChecked(ui.get("dark_mode", True))

        log = self._config.get("logging", {})
        level = log.get("level", "INFO").upper()
        idx = self._log_level.findText(level, QtCore.Qt.MatchFixedString)
        if idx >= 0:
            self._log_level.setCurrentIndex(idx)
        self._log_file.setText(log.get("file", "videomocap.log") or "")

    def _write_to_config(self) -> Dict[str, Any]:
        """Read widget values back into a config dict and return it."""
        cfg = self._config

        # Camera
        cam = cfg.setdefault("cameras", {})
        cam["width"] = self._cam_width.value()
        cam["height"] = self._cam_height.value()
        cam["fps"] = self._cam_fps.value()
        cam["max_fps"] = self._cam_max_fps.value()

        # Mocap
        mocap = cfg.setdefault("mocap", {})
        mocap["keypoint_engine"] = self._mocap_engine.currentText()
        tri = mocap.setdefault("triangulation", {})
        tri["min_cameras"] = self._tri_min_cams.value()
        tri["reproj_threshold"] = self._tri_reproj.value()

        # Unreal
        ue = cfg.setdefault("unreal", {})
        ue["enabled"] = self._ue_enabled.isChecked()
        ue["host"] = self._ue_host.text().strip() or "127.0.0.1"
        ue["port"] = self._ue_port.value()
        ue["subject_name"] = self._ue_subject.text().strip() or "VideoMocapSubject"
        ue["protocol"] = self._ue_protocol.currentText()
        ue["convert_coordinates"] = self._ue_convert.isChecked()
        ue["max_send_rate"] = self._ue_max_rate.value()

        # Gloves
        glove = cfg.setdefault("gloves", {})
        glove["enabled"] = self._glove_enabled.isChecked()
        glove["host"] = self._glove_host.text().strip() or "0.0.0.0"
        glove["port"] = self._glove_port.value()
        glove["protocol"] = self._glove_protocol.currentText()

        # UI
        ui = cfg.setdefault("ui", {})
        ui["show_skeleton_overlay"] = self._ui_skeleton_overlay.isChecked()
        ui["show_3d_viewport"] = self._ui_3d_viewport.isChecked()
        ui["dark_mode"] = self._ui_dark_mode.isChecked()

        # Logging
        log = cfg.setdefault("logging", {})
        log["level"] = self._log_level.currentText()
        log["file"] = self._log_file.text().strip() or None

        return cfg

    # ------------------------------------------------------------------
    def _on_apply(self) -> None:
        cfg = self._write_to_config()
        self.settings_applied.emit(cfg)
        logger.info("Settings applied.")

    def _on_ok(self) -> None:
        self._on_apply()
        self.accept()

    def get_config(self) -> Dict[str, Any]:
        """Return the current config dict (after writing widget values)."""
        return self._write_to_config()
