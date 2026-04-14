#!/usr/bin/env python3
"""
Start the Flask rosbridge dashboard from ../dashboard_rosbridge.

No ROS required on this machine. Install: pip install -r dashboard_rosbridge/requirements.txt

Examples:
  rosrun yolo_test rosbridge_dashboard_server.py
  rosrun yolo_test rosbridge_dashboard_server.py --port 8765
  ROSBRIDGE_WS=ws://192.168.1.50:9090 ./rosbridge_dashboard_server.py

Default listen port is 5050 (avoid 5000 on Windows — often reserved).
"""
import argparse
import os
import sys
from pathlib import Path


def _dashboard_dir() -> Path:
    # yolo_test/scripts/this.py -> yolo_test -> orin -> dashboard_rosbridge
    here = Path(__file__).resolve().parent
    orin = here.parent.parent
    return orin / "dashboard_rosbridge"


def main():
    dash = _dashboard_dir()
    if not (dash / "app.py").is_file():
        print("dashboard_rosbridge not found at:", dash, file=sys.stderr)
        sys.exit(1)

    p = argparse.ArgumentParser(description="Flask UI for rosbridge (YOLO + board topics).")
    p.add_argument("--host", default=os.environ.get("FLASK_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("FLASK_PORT", "5050")))
    p.add_argument("--debug", action="store_true", help="Flask debug mode")
    args = p.parse_args()

    sys.path.insert(0, str(dash))
    os.chdir(dash)

    os.environ.setdefault("FLASK_HOST", args.host)
    os.environ.setdefault("FLASK_PORT", str(args.port))
    if args.debug:
        os.environ["FLASK_DEBUG"] = "1"

    from app import app

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
