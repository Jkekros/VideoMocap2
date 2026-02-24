#!/usr/bin/env python3
"""
main.py
=======
Entry point for VideoMocap.

Usage
-----
    python main.py                     # default config.yaml, with UI
    python main.py --config my.yaml    # custom config
    python main.py --no-ui             # headless (LiveLink only)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml


def setup_logging(cfg: dict) -> None:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout)]
    log_file = log_cfg.get("file")
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VideoMocap — Live motion capture from video")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument("--no-ui", action="store_true", help="Run headless (no GUI)")
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    setup_logging(config)
    logger = logging.getLogger("videomocap")
    logger.info("VideoMocap starting  config=%s", config_path)

    ui_window = None
    app = None

    # ---- UI mode ----
    ui_enabled = config.get("ui", {}).get("enabled", True) and not args.no_ui
    if ui_enabled:
        import os
        os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"

        from PyQt5 import QtCore, QtWidgets
        from ui import MainWindow

        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)

        app = QtWidgets.QApplication(sys.argv)
        app.setStyle("Fusion")  # consistent cross-platform look
        cam_sources = config.get("cameras", {}).get("sources", [0])
        num_cams = len(cam_sources)
        ui_window = MainWindow(num_cameras=num_cams, active_sources=cam_sources, config=config)
        ui_window.show()

    # ---- Pipeline ----
    from pipeline import Pipeline

    pipeline = Pipeline(config=config, ui_window=ui_window)

    if ui_window:
        # Give the calibration wizard access to the pipeline camera manager
        ui_window.set_grab_frames(lambda: pipeline.camera_mgr.grab_sync())

        # Wire up buttons
        ui_window.btn_start.clicked.connect(lambda: _start(pipeline, ui_window))
        ui_window.btn_stop.clicked.connect(lambda: _stop(pipeline, ui_window))

        # Recording controls
        ui_window.record_start.connect(lambda: pipeline.start_recording())
        ui_window.record_stop.connect(lambda: pipeline.stop_recording())

        # Video player controls
        ui_window.player_play_pause.connect(lambda: pipeline.video_play_pause())
        ui_window.player_seek.connect(lambda r: pipeline.video_seek(r))
        ui_window.player_speed.connect(lambda s: pipeline.video_set_speed(s))
        ui_window.player_loop.connect(lambda v: pipeline.video_set_loop(v))

        # Show player bar if video file sources are present
        if pipeline.has_video_files:
            ui_window.show_player_bar(True)
            pos, dur, _ = pipeline.camera_mgr.video_position()
            ui_window.set_player_duration(dur)

        # Open video files → rebuild pipeline with new sources
        def _on_add_videos(file_paths):
            nonlocal pipeline
            was_running = pipeline._running
            if was_running:
                _stop(pipeline, ui_window)

            import time as _time
            _time.sleep(0.3)

            # Replace sources with the selected video files
            config["cameras"]["sources"] = file_paths
            ui_window._active_sources = file_paths
            ui_window._rebuild_camera_widgets(len(file_paths))

            pipeline = Pipeline(config=config, ui_window=ui_window)
            # Re-wire all signals to new pipeline
            _rewire_signals(pipeline, ui_window, config, config_path, _on_cameras_changed, _on_settings_changed, _on_add_videos)

            if pipeline.has_video_files:
                ui_window.show_player_bar(True)
                pos, dur, _ = pipeline.camera_mgr.video_position()
                ui_window.set_player_duration(dur)
            else:
                ui_window.show_player_bar(False)

            _start(pipeline, ui_window)
            _save_config(config, config_path)

        ui_window.player_add_videos.connect(_on_add_videos)

        # Camera source changes → rebuild pipeline
        def _on_cameras_changed(new_sources):
            nonlocal pipeline
            import time as _time
            was_running = pipeline._running
            if was_running:
                _stop(pipeline, ui_window)
            # Brief pause to let cameras fully release (Windows DirectShow)
            _time.sleep(0.3)
            config["cameras"]["sources"] = new_sources
            pipeline = Pipeline(config=config, ui_window=ui_window)
            # Re-wire all signals to new pipeline
            _rewire_signals(pipeline, ui_window, config, config_path, _on_cameras_changed, _on_settings_changed, _on_add_videos)

            if pipeline.has_video_files:
                ui_window.show_player_bar(True)
                pos, dur, _ = pipeline.camera_mgr.video_position()
                ui_window.set_player_duration(dur)
            else:
                ui_window.show_player_bar(False)

            if was_running:
                _start(pipeline, ui_window)
            # Save updated sources back to config file
            _save_config(config, config_path)

        ui_window.cameras_changed.connect(_on_cameras_changed)

        # Settings changes → save config and live-update pipeline
        def _on_settings_changed(new_config):
            nonlocal pipeline, config
            config = new_config
            # Apply frame cap immediately (no restart needed)
            max_fps = config.get("cameras", {}).get("max_fps", 0)
            pipeline.set_max_fps(max_fps)
            # Persist to disk
            _save_config(config, config_path)
            logger.info("Settings saved and applied.")

        ui_window.settings_changed.connect(_on_settings_changed)

        # Calibration complete → reload calibration into pipeline
        def _on_calibration_done(calib_path: str):
            nonlocal config
            config["cameras"]["calibration_file"] = calib_path
            pipeline.reload_calibration(calib_path)
            _save_config(config, config_path)
            logger.info("Calibration applied from %s", calib_path)

        ui_window.calibration_done.connect(_on_calibration_done)

        # Auto-start
        _start(pipeline, ui_window)
        sys.exit(app.exec_())  # type: ignore[union-attr]
    else:
        # Headless mode
        pipeline.start()
        logger.info("Running headless. Press Ctrl+C to stop.")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            pipeline.stop()


def _start(pipeline, ui_window) -> None:
    pipeline.start()
    ui_window.btn_start.setEnabled(False)
    ui_window.btn_stop.setEnabled(True)
    ui_window.set_status("Capturing")


def _stop(pipeline, ui_window) -> None:
    pipeline.stop()
    ui_window.btn_start.setEnabled(True)
    ui_window.btn_stop.setEnabled(False)
    ui_window.set_status("Stopped")


def _rewire_signals(pipeline, ui_window, config, config_path,
                    on_cameras_changed, on_settings_changed, on_add_videos) -> None:
    """Disconnect and re-connect all UI signals to a new pipeline instance."""
    # Disconnect old
    try:
        ui_window.btn_start.clicked.disconnect()
    except TypeError:
        pass
    try:
        ui_window.btn_stop.clicked.disconnect()
    except TypeError:
        pass
    try:
        ui_window.record_start.disconnect()
    except TypeError:
        pass
    try:
        ui_window.record_stop.disconnect()
    except TypeError:
        pass
    try:
        ui_window.player_play_pause.disconnect()
    except TypeError:
        pass
    try:
        ui_window.player_seek.disconnect()
    except TypeError:
        pass
    try:
        ui_window.player_speed.disconnect()
    except TypeError:
        pass
    try:
        ui_window.player_loop.disconnect()
    except TypeError:
        pass
    try:
        ui_window.player_add_videos.disconnect()
    except TypeError:
        pass
    try:
        ui_window.cameras_changed.disconnect()
    except TypeError:
        pass
    try:
        ui_window.settings_changed.disconnect()
    except TypeError:
        pass
    try:
        ui_window.calibration_done.disconnect()
    except TypeError:
        pass

    # Update grab_frames for new pipeline
    ui_window.set_grab_frames(lambda: pipeline.camera_mgr.grab_sync())

    # Reconnect
    ui_window.btn_start.clicked.connect(lambda: _start(pipeline, ui_window))
    ui_window.btn_stop.clicked.connect(lambda: _stop(pipeline, ui_window))
    ui_window.record_start.connect(lambda: pipeline.start_recording())
    ui_window.record_stop.connect(lambda: pipeline.stop_recording())
    ui_window.player_play_pause.connect(lambda: pipeline.video_play_pause())
    ui_window.player_seek.connect(lambda r: pipeline.video_seek(r))
    ui_window.player_speed.connect(lambda s: pipeline.video_set_speed(s))
    ui_window.player_loop.connect(lambda v: pipeline.video_set_loop(v))
    ui_window.player_add_videos.connect(on_add_videos)
    ui_window.cameras_changed.connect(on_cameras_changed)
    ui_window.settings_changed.connect(on_settings_changed)

    # Calibration complete → reload calibration into pipeline
    def _on_calibration_done(calib_path: str):
        config["cameras"]["calibration_file"] = calib_path
        pipeline.reload_calibration(calib_path)
        _save_config(config, config_path)

    ui_window.calibration_done.connect(_on_calibration_done)


def _save_config(config: dict, config_path) -> None:
    """Persist the current config back to disk."""
    try:
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        logging.getLogger("videomocap").info("Config saved to %s", config_path)
    except Exception as exc:
        logging.getLogger("videomocap").warning("Could not save config: %s", exc)

if __name__ == "__main__":
    main()
