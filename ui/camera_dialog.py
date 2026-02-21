"""
ui.camera_dialog
================
Camera management dialog — detect, add, remove, and configure camera sources.

+---------------------------------------------------------+
| Camera Manager                                    [X]   |
|---------------------------------------------------------|
| [Scan Network]  [Add RTSP]                              |
|                                                         |
|  Available cameras          Active cameras              |
| +-------------------+     +-------------------+         |
| | > USB Camera 0    |     | > USB Camera 0    |         |
| |   1280x720  [usb] | >>> |   1280x720        |         |
| | > NDI - Studio A  |     |                   |         |
| |   [ndi]           | <<< |                   |         |
| | > rtsp://10.0...  |     |                   |         |
| |   unreachable     |     |                   |         |
| +-------------------+     +-------------------+         |
|                                                         |
|                         [Apply]  [Cancel]               |
+---------------------------------------------------------+
"""

from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from camera.discovery import CameraInfo, discover_all, check_rtsp_source, detect_ndi_sources
from camera import ndi_runtime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Camera list item
# ---------------------------------------------------------------------------
class _CameraItem(QtWidgets.QListWidgetItem):
    """List item wrapping a ``CameraInfo``."""

    def __init__(self, info: CameraInfo):
        label = f"{info.name}"
        if info.resolution:
            label += f"  ({info.resolution})"
        label += f"  [{info.kind}]"
        if info.status != "ok":
            label += f"  ⚠ {info.status}"
        super().__init__(label)
        self.info = info

        # Colour hint
        if info.status != "ok":
            self.setForeground(QtGui.QColor("#ff6666"))
        elif info.kind == "ndi":
            self.setForeground(QtGui.QColor("#66ccff"))
        elif info.kind == "rtsp":
            self.setForeground(QtGui.QColor("#ffcc66"))
        else:
            self.setForeground(QtGui.QColor("#88ff88"))


# ---------------------------------------------------------------------------
#  Main dialog
# ---------------------------------------------------------------------------
class CameraManagerDialog(QtWidgets.QDialog):
    """
    Modal dialog for discovering and selecting cameras.

    Parameters
    ----------
    active_sources : list
        Currently active source values (ints or strings from config).
    parent : QWidget or None
    """

    def __init__(self, active_sources: Optional[List] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Camera Manager")
        self.setMinimumSize(900, 640)
        self.resize(1000, 720)

        self._initial_active = list(active_sources or [])
        self._discovered: List[CameraInfo] = []
        self._preview_thread: Optional[_PreviewThread] = None
        self._ndi_extra_ips: List[str] = []  # extra IPs for NDI discovery

        self._build_ui()
        self._apply_theme()

        # Populate the active list from config
        for src in self._initial_active:
            kind = "usb"
            name = str(src)
            if isinstance(src, str):
                if src.lower().startswith("ndi://"):
                    kind = "ndi"
                    name = src[6:] or "NDI (auto)"
                elif src.lower().startswith("rtsp://"):
                    kind = "rtsp"
                    name = src
            else:
                name = f"USB Camera {src}"
            info = CameraInfo(source=str(src), name=name, kind=kind)
            self._active_list.addItem(_CameraItem(info))

    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)

        # Top button row
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_scan = QtWidgets.QPushButton("Scan All")
        self.btn_scan.setMinimumHeight(34)
        self.btn_scan_ndi = QtWidgets.QPushButton("Scan NDI")
        self.btn_scan_ndi.setMinimumHeight(34)
        self.btn_add_ndi_ip = QtWidgets.QPushButton("Add NDI IP")
        self.btn_add_ndi_ip.setMinimumHeight(34)
        self.btn_add_ndi_ip.setToolTip(
            "Add an IP address to scan for NDI sources\n"
            "(for devices on different subnets or when mDNS is blocked)"
        )
        self.btn_add_rtsp = QtWidgets.QPushButton("Add RTSP URL")
        self.btn_add_rtsp.setMinimumHeight(34)
        self.lbl_scan_status = QtWidgets.QLabel("")
        btn_row.addWidget(self.btn_scan)
        btn_row.addWidget(self.btn_scan_ndi)
        btn_row.addWidget(self.btn_add_ndi_ip)
        btn_row.addWidget(self.btn_add_rtsp)
        btn_row.addWidget(self.lbl_scan_status, stretch=1)
        root.addLayout(btn_row)

        # NDI status banner
        self._ndi_status = QtWidgets.QLabel()
        self._ndi_status.setWordWrap(True)
        if ndi_runtime.is_available():
            self._ndi_status.setText("NDI runtime loaded")
            self._ndi_status.setStyleSheet(
                "color: #66ff88; font-size: 11px; padding: 2px 4px;"
            )
        else:
            self._ndi_status.setText(
                "NDI runtime not found — install NDI Tools from ndi.video/tools"
            )
            self._ndi_status.setStyleSheet(
                "color: #ff6666; font-size: 11px; padding: 2px 4px;"
            )
            self.btn_scan_ndi.setEnabled(False)
        root.addWidget(self._ndi_status)

        # Two-list area
        lists = QtWidgets.QHBoxLayout()

        # LEFT — discovered
        left_box = QtWidgets.QVBoxLayout()
        left_box.addWidget(QtWidgets.QLabel("Detected Sources"))
        self._detected_list = QtWidgets.QListWidget()
        self._detected_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        left_box.addWidget(self._detected_list)
        lists.addLayout(left_box)

        # CENTRE — arrow buttons
        arrows = QtWidgets.QVBoxLayout()
        arrows.addStretch()
        self.btn_add = QtWidgets.QPushButton("▶▶")
        self.btn_add.setFixedWidth(50)
        self.btn_add.setToolTip("Add selected to active list")
        self.btn_remove = QtWidgets.QPushButton("◀◀")
        self.btn_remove.setFixedWidth(50)
        self.btn_remove.setToolTip("Remove selected from active list")
        self.btn_move_up = QtWidgets.QPushButton("▲")
        self.btn_move_up.setFixedWidth(50)
        self.btn_move_up.setToolTip("Move up (camera order)")
        self.btn_move_down = QtWidgets.QPushButton("▼")
        self.btn_move_down.setFixedWidth(50)
        self.btn_move_down.setToolTip("Move down (camera order)")
        arrows.addWidget(self.btn_add)
        arrows.addWidget(self.btn_remove)
        arrows.addSpacing(20)
        arrows.addWidget(self.btn_move_up)
        arrows.addWidget(self.btn_move_down)
        arrows.addStretch()
        lists.addLayout(arrows)

        # RIGHT — active
        right_box = QtWidgets.QVBoxLayout()
        right_box.addWidget(QtWidgets.QLabel("Active Cameras (ordered)"))
        self._active_list = QtWidgets.QListWidget()
        self._active_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._active_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        right_box.addWidget(self._active_list)
        lists.addLayout(right_box)

        root.addLayout(lists)

        # ----- Preview area -----
        preview_group = QtWidgets.QGroupBox("Source Preview")
        preview_group.setObjectName("previewGroup")
        preview_layout = QtWidgets.QVBoxLayout(preview_group)

        self._preview_label = QtWidgets.QLabel("Select a source and click Preview")
        self._preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self._preview_label.setMinimumHeight(200)
        self._preview_label.setStyleSheet(
            "background-color: #111; border: 1px solid #333; color: #666;"
        )
        preview_layout.addWidget(self._preview_label)

        preview_btns = QtWidgets.QHBoxLayout()
        self.btn_preview = QtWidgets.QPushButton("Preview")
        self.btn_preview.setMinimumHeight(30)
        self.btn_preview.setToolTip("Open a live preview of the selected source")
        self.btn_stop_preview = QtWidgets.QPushButton("Stop")
        self.btn_stop_preview.setMinimumHeight(30)
        self.btn_stop_preview.setEnabled(False)
        self._preview_source_label = QtWidgets.QLabel("")
        self._preview_source_label.setStyleSheet("color: #888; font-size: 11px;")
        preview_btns.addWidget(self.btn_preview)
        preview_btns.addWidget(self.btn_stop_preview)
        preview_btns.addWidget(self._preview_source_label, stretch=1)
        preview_layout.addLayout(preview_btns)

        root.addWidget(preview_group)

        # Bottom buttons
        bottom = QtWidgets.QHBoxLayout()
        bottom.addStretch()
        self.btn_apply = QtWidgets.QPushButton("Apply")
        self.btn_apply.setMinimumWidth(100)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.setMinimumWidth(100)
        bottom.addWidget(self.btn_apply)
        bottom.addWidget(self.btn_cancel)
        root.addLayout(bottom)

        # Connections
        self.btn_scan.clicked.connect(self._on_scan)
        self.btn_scan_ndi.clicked.connect(self._on_scan_ndi)
        self.btn_add_ndi_ip.clicked.connect(self._on_add_ndi_ip)
        self.btn_add_rtsp.clicked.connect(self._on_add_rtsp)
        self.btn_add.clicked.connect(self._on_add_to_active)
        self.btn_remove.clicked.connect(self._on_remove_from_active)
        self.btn_move_up.clicked.connect(self._on_move_up)
        self.btn_move_down.clicked.connect(self._on_move_down)
        self.btn_apply.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_preview.clicked.connect(self._on_preview)
        self.btn_stop_preview.clicked.connect(self._stop_preview)

        # Double-click on either list also starts preview
        self._detected_list.itemDoubleClicked.connect(
            lambda item: self._start_preview_for(item.info)
        )
        self._active_list.itemDoubleClicked.connect(
            lambda item: self._start_preview_for(item.info)
        )

    # ------------------------------------------------------------------
    #  Actions
    # ------------------------------------------------------------------
    def _on_scan(self) -> None:
        """Run network scan in a worker thread to keep the dialog responsive."""
        self.btn_scan.setEnabled(False)
        self.btn_scan_ndi.setEnabled(False)
        self.lbl_scan_status.setText("Scanning...")
        self._detected_list.clear()

        extra = ",".join(self._ndi_extra_ips) if self._ndi_extra_ips else None
        self._scan_thread = _ScanThread(ndi_extra_ips=extra)
        self._scan_thread.finished_signal.connect(self._on_scan_done)
        self._scan_thread.start()

    def _on_scan_done(self, results: list) -> None:
        self._discovered = results
        for info in results:
            self._detected_list.addItem(_CameraItem(info))
        n_ndi = sum(1 for r in results if r.kind == "ndi")
        n_usb = sum(1 for r in results if r.kind == "usb")
        self.lbl_scan_status.setText(
            f"Found {len(results)} source(s)  ({n_usb} USB, {n_ndi} NDI)"
        )
        self.btn_scan.setEnabled(True)
        self.btn_scan_ndi.setEnabled(ndi_runtime.is_available())

    def _on_scan_ndi(self) -> None:
        """Run NDI-only scan with a longer timeout for thorough discovery."""
        self.btn_scan_ndi.setEnabled(False)
        self.btn_scan.setEnabled(False)
        extra = ",".join(self._ndi_extra_ips) if self._ndi_extra_ips else None
        ip_hint = f" (+ IPs: {extra})" if extra else ""
        self.lbl_scan_status.setText(f"Scanning NDI sources{ip_hint}...")

        self._ndi_scan_thread = _NDIScanThread(extra_ips=extra)
        self._ndi_scan_thread.finished_signal.connect(self._on_ndi_scan_done)
        self._ndi_scan_thread.start()

    def _on_ndi_scan_done(self, results: list) -> None:
        # Remove old NDI entries from detected list, keep USB/RTSP
        for i in range(self._detected_list.count() - 1, -1, -1):
            item = self._detected_list.item(i)
            if hasattr(item, "info") and item.info.kind == "ndi":
                self._detected_list.takeItem(i)
        # Remove old NDI from cached list
        self._discovered = [d for d in self._discovered if d.kind != "ndi"]
        # Add fresh NDI results
        for info in results:
            self._detected_list.addItem(_CameraItem(info))
            self._discovered.append(info)
        self.lbl_scan_status.setText(f"NDI scan: found {len(results)} source(s)")
        if results:
            self._ndi_status.setText(
                f"NDI runtime loaded — {len(results)} source(s) on network"
            )
            self._ndi_status.setStyleSheet(
                "color: #66ff88; font-size: 11px; padding: 2px 4px;"
            )
        else:
            self._ndi_status.setText(
                "NDI runtime loaded — no sources found (ensure NDI sender is running)"
            )
            self._ndi_status.setStyleSheet(
                "color: #ffcc66; font-size: 11px; padding: 2px 4px;"
            )
        self.btn_scan.setEnabled(True)
        self.btn_scan_ndi.setEnabled(True)

    def _on_add_ndi_ip(self) -> None:
        """Prompt for an IP address and scan it for NDI sources."""
        ip, ok = QtWidgets.QInputDialog.getText(
            self, "Add NDI Source by IP",
            "Enter the IP address (or IP:port) of the NDI sender:\n"
            "(e.g. 192.168.1.50 or 10.0.0.22:5961)",
        )
        if not ok or not ip.strip():
            return
        ip = ip.strip()

        # Save to the extra-IPs list for subsequent scans
        base_ip = ip.split(":")[0]
        if base_ip not in self._ndi_extra_ips:
            self._ndi_extra_ips.append(base_ip)

        # Run a targeted NDI scan with this IP
        self.btn_scan_ndi.setEnabled(False)
        self.btn_scan.setEnabled(False)
        self.lbl_scan_status.setText(f"Scanning NDI at {ip}...")

        self._ndi_scan_thread = _NDIScanThread(extra_ips=ip)
        self._ndi_scan_thread.finished_signal.connect(self._on_ndi_ip_scan_done)
        self._ndi_scan_thread.start()

    def _on_ndi_ip_scan_done(self, results: list) -> None:
        """Handle results from an IP-targeted NDI scan."""
        # Append new results (don't clear existing detections)
        for info in results:
            # Skip if already in detected list
            existing = set()
            for i in range(self._detected_list.count()):
                item = self._detected_list.item(i)
                if hasattr(item, "info"):
                    existing.add(item.info.source)
            if info.source not in existing:
                self._detected_list.addItem(_CameraItem(info))
                self._discovered.append(info)

        if results:
            self.lbl_scan_status.setText(
                f"Found {len(results)} NDI source(s) at specified IP"
            )
        else:
            self.lbl_scan_status.setText(
                "No NDI sources found at that IP (check sender is running)"
            )
        self.btn_scan.setEnabled(True)
        self.btn_scan_ndi.setEnabled(ndi_runtime.is_available())

    def _on_add_rtsp(self) -> None:
        url, ok = QtWidgets.QInputDialog.getText(
            self, "Add RTSP Source",
            "Enter RTSP URL (e.g. rtsp://192.168.1.100:554/stream):",
        )
        if ok and url.strip():
            url = url.strip()
            if not url.lower().startswith("rtsp://"):
                url = "rtsp://" + url
            info = check_rtsp_source(url)
            self._detected_list.addItem(_CameraItem(info))

    def _on_add_to_active(self) -> None:
        for item in self._detected_list.selectedItems():
            info: CameraInfo = item.info  # type: ignore[attr-defined]
            # Avoid duplicates
            existing = {self._active_list.item(i).info.source  # type: ignore[attr-defined]
                        for i in range(self._active_list.count())}
            if info.source not in existing:
                self._active_list.addItem(_CameraItem(info))

    def _on_remove_from_active(self) -> None:
        for item in self._active_list.selectedItems():
            row = self._active_list.row(item)
            self._active_list.takeItem(row)

    def _on_move_up(self) -> None:
        row = self._active_list.currentRow()
        if row > 0:
            item = self._active_list.takeItem(row)
            self._active_list.insertItem(row - 1, item)
            self._active_list.setCurrentRow(row - 1)

    def _on_move_down(self) -> None:
        row = self._active_list.currentRow()
        if row < self._active_list.count() - 1:
            item = self._active_list.takeItem(row)
            self._active_list.insertItem(row + 1, item)
            self._active_list.setCurrentRow(row + 1)

    # ------------------------------------------------------------------
    #  Preview
    # ------------------------------------------------------------------
    def _on_preview(self) -> None:
        """Start preview from whichever list has a selection."""
        # Try detected list first, then active list
        items = self._detected_list.selectedItems()
        if not items:
            items = self._active_list.selectedItems()
        if not items:
            self._preview_label.setText("Select a source first")
            return
        info: CameraInfo = items[0].info  # type: ignore[attr-defined]
        self._start_preview_for(info)

    def _start_preview_for(self, info: CameraInfo) -> None:
        """Open a live preview for the given camera source."""
        self._stop_preview()

        self._preview_source_label.setText(f"Previewing: {info.name}  [{info.kind}]")
        self._preview_label.setText("Connecting...")

        extra = ",".join(self._ndi_extra_ips) if self._ndi_extra_ips else None
        self._preview_thread = _PreviewThread(info, ndi_extra_ips=extra)
        self._preview_thread.frame_ready.connect(self._on_preview_frame)
        self._preview_thread.error_signal.connect(self._on_preview_error)
        self._preview_thread.start()

        self.btn_preview.setEnabled(False)
        self.btn_stop_preview.setEnabled(True)

    def _stop_preview(self) -> None:
        """Stop the running preview thread."""
        if self._preview_thread is not None:
            self._preview_thread.stop()
            self._preview_thread.wait(3000)
            self._preview_thread = None

        self.btn_preview.setEnabled(True)
        self.btn_stop_preview.setEnabled(False)
        self._preview_source_label.setText("")

    def _on_preview_frame(self, qimage: QtGui.QImage) -> None:
        """Display a frame in the preview label."""
        pixmap = QtGui.QPixmap.fromImage(qimage)
        # Scale to fit the label while keeping aspect ratio
        scaled = pixmap.scaled(
            self._preview_label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self._preview_label.setPixmap(scaled)

    def _on_preview_error(self, msg: str) -> None:
        """Handle preview connection failure."""
        self._preview_label.setText(msg)
        self.btn_preview.setEnabled(True)
        self.btn_stop_preview.setEnabled(False)
        self._preview_source_label.setText("")

    def closeEvent(self, event) -> None:
        """Ensure preview thread is stopped when the dialog closes."""
        self._stop_preview()
        super().closeEvent(event)

    def reject(self) -> None:
        self._stop_preview()
        super().reject()

    def accept(self) -> None:
        self._stop_preview()
        super().accept()

    # ------------------------------------------------------------------
    #  Result
    # ------------------------------------------------------------------
    def get_active_sources(self) -> List:
        """Return ordered list of source values ready for config.yaml."""
        sources = []
        for i in range(self._active_list.count()):
            info: CameraInfo = self._active_list.item(i).info  # type: ignore[attr-defined]
            sources.append(info.source_for_config)
        return sources

    # ------------------------------------------------------------------
    def _apply_theme(self) -> None:
        self.setStyleSheet("""
            QDialog { background-color: #181818; color: #e0e0e0; }
            QLabel { color: #bbb; font-weight: bold; }
            QListWidget { background-color: #1e1e1e; border: 1px solid #333;
                          color: #ddd; font-size: 13px; }
            QListWidget::item { padding: 5px; }
            QListWidget::item:selected { background-color: #2d5a88; }
            QPushButton { background-color: #2a2a2a; border: 1px solid #444;
                          padding: 6px 14px; border-radius: 3px; color: #ddd; }
            QPushButton:hover { background-color: #444; }
            QPushButton:disabled { color: #555; }
        """)


# ---------------------------------------------------------------------------
#  Background scan threads
# ---------------------------------------------------------------------------
class _ScanThread(QtCore.QThread):
    finished_signal = QtCore.pyqtSignal(list)

    def __init__(self, ndi_extra_ips: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._ndi_extra_ips = ndi_extra_ips

    def run(self) -> None:
        results = discover_all(
            max_usb=8, ndi_timeout_ms=6000,
            ndi_extra_ips=self._ndi_extra_ips,
        )
        self.finished_signal.emit(results)


class _NDIScanThread(QtCore.QThread):
    """NDI-only scan with a longer timeout for thorough network discovery."""
    finished_signal = QtCore.pyqtSignal(list)

    def __init__(self, extra_ips: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._extra_ips = extra_ips

    def run(self) -> None:
        results = detect_ndi_sources(timeout_ms=8000, extra_ips=self._extra_ips)
        self.finished_signal.emit(results)


# ---------------------------------------------------------------------------
#  Preview capture thread
# ---------------------------------------------------------------------------
class _PreviewThread(QtCore.QThread):
    """
    Captures frames from a single camera source in the background and
    emits them as ``QImage`` for display in the preview panel.

    Supports USB (int index), RTSP (string URL), and NDI sources.
    """

    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    error_signal = QtCore.pyqtSignal(str)

    def __init__(self, info: CameraInfo, ndi_extra_ips: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._info = info
        self._ndi_extra_ips = ndi_extra_ips
        self._running = False

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        kind = self._info.kind

        if kind == "ndi":
            self._run_ndi()
        else:
            self._run_opencv()

    # ---- OpenCV (USB / RTSP) -----------------------------------------
    def _run_opencv(self) -> None:
        source = self._info.source
        # Convert USB index string to int
        try:
            source = int(source)
        except (ValueError, TypeError):
            pass

        cap = cv2.VideoCapture(source)
        if cap is None or not cap.isOpened():
            self.error_signal.emit(f"Cannot open {self._info.name}")
            return

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                self._emit_frame(frame)
                # ~20 fps preview to keep the UI responsive
                time.sleep(0.05)
        finally:
            cap.release()

    # ---- NDI ---------------------------------------------------------
    def _run_ndi(self) -> None:
        if not ndi_runtime.is_available():
            self.error_signal.emit("NDI runtime not available")
            return

        if not ndi_runtime.initialize():
            self.error_signal.emit("NDI initialization failed")
            return

        # Extract source name from "ndi://NAME"
        ndi_name = self._info.source
        if ndi_name.lower().startswith("ndi://"):
            ndi_name = ndi_name[6:]

        # Use URL/IP stored in resolution field if available, or extra_ips
        extra = self._ndi_extra_ips
        sources = ndi_runtime.find_sources(
            timeout_ms=4000, extra_ips=extra
        )
        selected = None
        for src in sources:
            name = src.p_ndi_name.decode("utf-8", errors="replace") if src.p_ndi_name else ""
            if ndi_name.lower() in name.lower():
                selected = src
                break

        if selected is None and sources:
            selected = sources[0]
        if selected is None:
            self.error_signal.emit(f"NDI source '{ndi_name}' not found")
            ndi_runtime.destroy()
            return

        recv = ndi_runtime.NDIReceiver()
        if not recv.connect(selected):
            self.error_signal.emit("Failed to connect to NDI source")
            ndi_runtime.destroy()
            return

        import ctypes as _ctypes

        try:
            while self._running:
                vf = recv.capture_video(timeout_ms=200)
                if vf is None:
                    continue
                try:
                    h, w = vf.yres, vf.xres
                    stride = vf.line_stride_in_bytes
                    channels = 4  # BGRX/BGRA

                    expected = stride * h
                    buf = (_ctypes.c_uint8 * expected).from_address(
                        _ctypes.addressof(vf.p_data.contents)
                    )
                    arr = np.ctypeslib.as_array(buf).reshape((h, stride))
                    pixel_bytes = w * channels
                    arr = arr[:, :pixel_bytes].reshape((h, w, channels))
                    frame = arr[:, :, :3].copy()  # drop alpha → BGR

                    self._emit_frame(frame)
                except Exception as exc:
                    logger.debug("Preview NDI frame error: %s", exc)
                finally:
                    recv.free_video(vf)

                time.sleep(0.05)
        finally:
            recv.close()
            ndi_runtime.destroy()

    # ---- Convert BGR numpy frame → QImage and emit -------------------
    def _emit_frame(self, frame: np.ndarray) -> None:
        """Convert an OpenCV BGR frame to QImage and emit ``frame_ready``."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(
            rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888
        ).copy()  # .copy() so the data outlives the numpy buffer
        self.frame_ready.emit(qimg)
