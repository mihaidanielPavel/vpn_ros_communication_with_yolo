#!/usr/bin/env python3
import time

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesisWithPose
from ultralytics import YOLO

from yolo_test.msg import YoloExperimentMetrics


class OrinYoloInferenceNode:
    def __init__(self):
        self.input_topic = rospy.get_param("~input_topic", "/camera/rgb/image_raw/compressed")
        self.output_topic = rospy.get_param("~output_topic", "/perception/detections")
        self.vis_output_topic = rospy.get_param("~vis_output_topic", "/perception/detections_vis/compressed")
        self.model_path = rospy.get_param("~model_path", "/data/ros_ws/yolo26n.engine")
        self.imgsz = int(rospy.get_param("~imgsz", 640))
        self.conf = float(rospy.get_param("~conf", 0.25))
        self.device = str(rospy.get_param("~device", "0"))
        self.max_inference_fps = float(rospy.get_param("~max_inference_fps", 12.0))
        self.track_iou_threshold = float(rospy.get_param("~track_iou_threshold", 0.35))
        self.track_max_age_sec = float(rospy.get_param("~track_max_age_sec", 0.45))
        self.track_smoothing_alpha = float(rospy.get_param("~track_smoothing_alpha", 0.65))
        self.track_min_hits = int(rospy.get_param("~track_min_hits", 2))

        rospy.loginfo("Loading YOLO model from: %s", self.model_path)
        self.model = YOLO(self.model_path)
        self.metrics_topic = rospy.get_param("~metrics_topic", "/experiment/yolo_metrics")
        self.pub = rospy.Publisher(self.output_topic, Detection2DArray, queue_size=3)
        self.vis_pub = rospy.Publisher(self.vis_output_topic, CompressedImage, queue_size=3)
        self.metrics_pub = rospy.Publisher(self.metrics_topic, YoloExperimentMetrics, queue_size=10)
        self.sub = rospy.Subscriber(self.input_topic, CompressedImage, self.image_cb, queue_size=1, buff_size=2**24)

        self.last_log = 0.0
        self.frame_count = 0
        self.last_infer_t = 0.0
        self.next_track_id = 1
        self.tracks = {}

        rospy.loginfo(
            "Subscribed to %s, publishing %s, %s, metrics %s (max_fps=%.1f, track_iou=%.2f, max_age=%.2fs)",
            self.input_topic,
            self.output_topic,
            self.vis_output_topic,
            self.metrics_topic,
            self.max_inference_fps,
            self.track_iou_threshold,
            self.track_max_age_sec,
        )

    @staticmethod
    def _box_iou_xyxy(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter_area
        if union <= 1e-6:
            return 0.0
        return inter_area / union

    def _update_tracks(self, raw_dets, now_sec):
        # Keep recent tracks alive for a short time to reduce blinking.
        alive_track_ids = [
            tid for tid, tr in self.tracks.items() if (now_sec - tr["last_seen"]) <= self.track_max_age_sec
        ]

        det_used = set()
        updated_ids = set()
        track_candidates = []
        for tid in alive_track_ids:
            tr = self.tracks[tid]
            for det_idx, det in enumerate(raw_dets):
                if det_idx in det_used:
                    continue
                if det["cls_idx"] != tr["cls_idx"]:
                    continue
                iou = self._box_iou_xyxy(tr["box"], det["box"])
                if iou >= self.track_iou_threshold:
                    track_candidates.append((iou, tid, det_idx))

        for _, tid, det_idx in sorted(track_candidates, key=lambda x: x[0], reverse=True):
            if det_idx in det_used or tid in updated_ids:
                continue
            det = raw_dets[det_idx]
            tr = self.tracks[tid]
            alpha = float(np.clip(self.track_smoothing_alpha, 0.0, 1.0))
            tr["box"] = alpha * tr["box"] + (1.0 - alpha) * det["box"]
            tr["score"] = max(0.0, 0.7 * tr["score"] + 0.3 * det["score"])
            tr["last_seen"] = now_sec
            tr["hits"] += 1
            tr["class_name"] = det["class_name"]
            det_used.add(det_idx)
            updated_ids.add(tid)

        for det_idx, det in enumerate(raw_dets):
            if det_idx in det_used:
                continue
            tid = self.next_track_id
            self.next_track_id += 1
            self.tracks[tid] = {
                "id": tid,
                "cls_idx": det["cls_idx"],
                "class_name": det["class_name"],
                "box": det["box"].copy(),
                "score": det["score"],
                "last_seen": now_sec,
                "hits": 1,
            }

        # Remove stale tracks.
        stale_ids = [tid for tid, tr in self.tracks.items() if (now_sec - tr["last_seen"]) > self.track_max_age_sec]
        for tid in stale_ids:
            del self.tracks[tid]

        stable = []
        for tr in self.tracks.values():
            if tr["hits"] >= self.track_min_hits:
                stable.append(tr)
        return stable

    def image_cb(self, msg: CompressedImage):
        start_t = time.time()
        if self.max_inference_fps > 0.0:
            min_dt = 1.0 / self.max_inference_fps
            if (start_t - self.last_infer_t) < min_dt:
                return
            self.last_infer_t = start_t

        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            rospy.logwarn_throttle(5.0, "Failed to decode compressed image frame")
            return
        decode_ms = (time.time() - start_t) * 1000.0

        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )

        out = Detection2DArray()
        out.header = msg.header
        out.header.stamp = rospy.Time.now()

        raw_dets = []
        if results:
            result = results[0]
            names = result.names if result.names is not None else {}
            if result.boxes is not None:
                boxes_xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for xyxy, score, cls_idx in zip(boxes_xyxy, confs, classes):
                    class_name = names.get(int(cls_idx), str(int(cls_idx)))
                    raw_dets.append(
                        {
                            "box": np.array(xyxy.tolist(), dtype=np.float32),
                            "score": float(score),
                            "cls_idx": int(cls_idx),
                            "class_name": class_name,
                        }
                    )

        stable_tracks = self._update_tracks(raw_dets, time.time())
        for tr in stable_tracks:
            x1, y1, x2, y2 = tr["box"].tolist()
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"{tr['class_name']} #{tr['id']}: {tr['score']:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            det = Detection2D()
            det.header = out.header
            det.bbox = BoundingBox2D()
            det.bbox.center.x = float((x1 + x2) * 0.5)
            det.bbox.center.y = float((y1 + y2) * 0.5)
            det.bbox.size_x = float(max(0.0, x2 - x1))
            det.bbox.size_y = float(max(0.0, y2 - y1))

            hyp = ObjectHypothesisWithPose()
            hyp.id = int(tr["cls_idx"])
            hyp.score = float(tr["score"])
            det.results.append(hyp)

            # Expose class and stable track id for debugging/consumers.
            det.source_img.header.frame_id = f"{msg.header.frame_id}|{tr['class_name']}|tid:{tr['id']}"
            out.detections.append(det)

        # Publish annotated image as compressed ROS message
        try:
            ret, jpeg_data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                compressed_msg = CompressedImage()
                compressed_msg.header = out.header
                compressed_msg.format = "jpeg"
                compressed_msg.data = np.array(jpeg_data).tobytes()
                self.vis_pub.publish(compressed_msg)
        except Exception as e:
            rospy.logwarn_throttle(5.0, "Failed to publish visualization image: %s", str(e))

        self.pub.publish(out)

        total_ms = (time.time() - start_t) * 1000.0
        pre_ms = inf_ms = post_ms = 0.0
        if results:
            spd = getattr(results[0], "speed", None) or {}
            pre_ms = float(spd.get("preprocess", 0.0) or 0.0)
            inf_ms = float(spd.get("inference", 0.0) or 0.0)
            post_ms = float(spd.get("postprocess", 0.0) or 0.0)

        scores = []
        if out.detections:
            for d in out.detections:
                for h in d.results:
                    scores.append(float(h.score))
        mean_score = float(sum(scores) / len(scores)) if scores else 0.0
        max_score = float(max(scores)) if scores else 0.0

        e2e_ms = 0.0
        if msg.header.stamp.to_sec() > 0.0:
            e2e_ms = (rospy.Time.now() - msg.header.stamp).to_sec() * 1000.0

        m = YoloExperimentMetrics()
        m.header.stamp = rospy.Time.now()
        m.header.frame_id = "yolo_experiment"
        m.model_path = self.model_path
        m.imgsz = self.imgsz
        m.conf_threshold = self.conf
        m.device = self.device
        m.decode_ms = decode_ms
        m.yolo_preprocess_ms = pre_ms
        m.yolo_inference_ms = inf_ms
        m.yolo_postprocess_ms = post_ms
        m.total_node_ms = total_ms
        m.input_width = int(frame.shape[1])
        m.input_height = int(frame.shape[0])
        m.num_detections = len(out.detections)
        m.mean_detection_score = mean_score
        m.max_detection_score = max_score
        m.e2e_latency_ms = float(e2e_ms)
        self.metrics_pub.publish(m)

        self.frame_count += 1
        now = time.time()
        if now - self.last_log > 2.0:
            rospy.loginfo(
                "frames=%d detections=%d total_ms=%.1f yolo_inf_ms=%.1f e2e_ms=%.1f",
                self.frame_count,
                len(out.detections),
                total_ms,
                inf_ms,
                e2e_ms,
            )
            self.last_log = now


def main():
    rospy.init_node("orin_yolo_inference")
    _node = OrinYoloInferenceNode()
    rospy.spin()


if __name__ == "__main__":
    main()
