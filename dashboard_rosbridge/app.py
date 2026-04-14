#!/usr/bin/env python3
"""
Serve a roslibjs dashboard: browser connects to rosbridge WebSocket.
No ROS required on this machine; only Flask and network access to rosbridge from the client.
"""
import os
from pathlib import Path

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else default


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            default_ws=_env("ROSBRIDGE_WS", "ws://100.71.75.107:9090"),
            default_cam=_env("DASHBOARD_CAM_TOPIC", "/camera/rgb/image_raw/compressed"),
            default_vis=_env("DASHBOARD_VIS_TOPIC", "/perception/detections_vis/compressed"),
            default_yolo=_env("DASHBOARD_YOLO_TOPIC", "/experiment/yolo_metrics"),
            default_link=_env("DASHBOARD_LINK_TOPIC", "/experiment/link_telemetry"),
            default_rtt=_env("DASHBOARD_RTT_TOPIC", "/experiment/rtt_ms"),
            default_boards=_env(
                "DASHBOARD_BOARD_TOPICS",
                "/experiment/board_telemetry/orin,/experiment/board_telemetry/robot",
            ),
            ws=request.args.get("ws", None),
            cam=request.args.get("cam", None),
            vis=request.args.get("vis", None),
            yolo=request.args.get("yolo", None),
            link=request.args.get("link", None),
            rtt=request.args.get("rtt", None),
            boards=request.args.get("boards", None),
        )

    return app


app = create_app()

if __name__ == "__main__":
    host = _env("FLASK_HOST", "0.0.0.0")
    # 5000 is often blocked on Windows (AirPlay / excluded port ranges); use 5050 by default.
    port = int(_env("FLASK_PORT", "5050"))
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    app.run(host=host, port=port, debug=debug, threaded=True)
