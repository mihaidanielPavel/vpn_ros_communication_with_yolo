#!/usr/bin/env python3
"""
Subscribe to experiment topics and append one JSON object per line (JSONL) for offline analysis.

Each node start writes to a new file: stem_1.ext, stem_2.ext, ... (from output_path stem+ext).
Set param reuse_output_path:=true to append to the exact output_path instead.

Subscribe to multiple Jetsons: set ~robot_board_topic in addition to ~board_topic, or pass
~board_topics as a YAML list / comma-separated string. If only ~board_topic is set, one subscriber.
"""
import json
import os
import threading

import rospy
from std_msgs.msg import Float64

from yolo_test.msg import BoardTelemetry, LinkTelemetry, YoloExperimentMetrics


def _next_available_output_path(base_path):
    """Pick base_1.ext, base_2.ext, ... (first free), so each run gets its own file."""
    root, ext = os.path.splitext(base_path)
    n = 1
    while True:
        candidate = f"{root}_{n}{ext}"
        if not os.path.exists(candidate):
            return candidate
        n += 1


def main():
    rospy.init_node("experiment_metrics_logger")
    requested = rospy.get_param("~output_path", os.path.expanduser("~/experiment_metrics.jsonl"))
    reuse_path = rospy.get_param("~reuse_output_path", False)
    out_path = requested if reuse_path else _next_available_output_path(requested)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    lock = threading.Lock()

    def write_row(kind, payload):
        row = {"kind": kind, "t_ros": rospy.Time.now().to_sec()}
        row.update(payload)
        line = json.dumps(row, separators=(",", ":"))
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def cb_yolo(m: YoloExperimentMetrics):
        write_row(
            "yolo",
            {
                "model_path": m.model_path,
                "imgsz": m.imgsz,
                "conf_threshold": m.conf_threshold,
                "decode_ms": m.decode_ms,
                "yolo_preprocess_ms": m.yolo_preprocess_ms,
                "yolo_inference_ms": m.yolo_inference_ms,
                "yolo_postprocess_ms": m.yolo_postprocess_ms,
                "total_node_ms": m.total_node_ms,
                "input_width": m.input_width,
                "input_height": m.input_height,
                "num_detections": m.num_detections,
                "mean_detection_score": m.mean_detection_score,
                "max_detection_score": m.max_detection_score,
                "e2e_latency_ms": m.e2e_latency_ms,
            },
        )

    def cb_board(m: BoardTelemetry):
        bid = (m.board_id or "").strip()
        write_row(
            "board",
            {
                "board_id": bid,
                "cpu_percent": m.cpu_percent,
                "ram_used_mb": m.ram_used_mb,
                "ram_total_mb": m.ram_total_mb,
                "gpu_percent": m.gpu_percent,
                "power_w": m.power_w,
                "temp_c": list(m.temp_c),
                "temp_names": list(m.temp_names),
            },
        )

    def cb_link(m: LinkTelemetry):
        write_row(
            "link",
            {
                "interface": m.interface,
                "signal_dbm": m.signal_dbm,
                "signal_percent": m.signal_percent,
                "ssid": m.ssid,
            },
        )

    def cb_rtt(x: Float64):
        write_row("rtt", {"rtt_ms": float(x.data)})

    rospy.Subscriber(rospy.get_param("~yolo_topic", "/experiment/yolo_metrics"), YoloExperimentMetrics, cb_yolo, queue_size=50)
    board_topics = rospy.get_param("~board_topics", None)
    if board_topics is not None:
        if isinstance(board_topics, str):
            board_topics = [x.strip() for x in board_topics.split(",") if x.strip()]
    else:
        primary = rospy.get_param("~board_topic", "/experiment/board_telemetry")
        robot_t = rospy.get_param("~robot_board_topic", "")
        robot_t = robot_t.strip() if isinstance(robot_t, str) else ""
        board_topics = [primary, robot_t] if robot_t else [primary]
    if not board_topics:
        board_topics = ["/experiment/board_telemetry"]
    for t in board_topics:
        rospy.Subscriber(t, BoardTelemetry, cb_board, queue_size=10)
        rospy.loginfo("Subscribing to board telemetry: %s", t)
    rospy.Subscriber(rospy.get_param("~link_topic", "/experiment/link_telemetry"), LinkTelemetry, cb_link, queue_size=10)
    rospy.Subscriber(rospy.get_param("~rtt_topic", "/experiment/rtt_ms"), Float64, cb_rtt, queue_size=50)

    rospy.loginfo("Logging experiment metrics to %s", out_path)
    rospy.spin()


if __name__ == "__main__":
    main()
