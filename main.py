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
        ui_window = MainWindow(num_cameras=num_cams, active_sources=cam_sources)
        ui_window.show()

    # ---- Pipeline ----
    from pipeline import Pipeline

    pipeline = Pipeline(config=config, ui_window=ui_window)

    if ui_window:
        # Wire up buttons
        ui_window.btn_start.clicked.connect(lambda: _start(pipeline, ui_window))
        ui_window.btn_stop.clicked.connect(lambda: _stop(pipeline, ui_window))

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
            # Re-wire buttons to new pipeline
            ui_window.btn_start.clicked.disconnect()
            ui_window.btn_stop.clicked.disconnect()
            ui_window.btn_start.clicked.connect(lambda: _start(pipeline, ui_window))
            ui_window.btn_stop.clicked.connect(lambda: _stop(pipeline, ui_window))
            ui_window.cameras_changed.disconnect()
            ui_window.cameras_changed.connect(_on_cameras_changed)
            if was_running:
                _start(pipeline, ui_window)
            # Save updated sources back to config file
            _save_config(config, config_path)

        ui_window.cameras_changed.connect(_on_cameras_changed)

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
