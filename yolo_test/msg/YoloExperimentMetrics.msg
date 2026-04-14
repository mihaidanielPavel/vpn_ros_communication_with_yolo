# Per-frame perception metrics (published on Orin after inference)
std_msgs/Header header
# Experiment configuration (for offline grouping)
string model_path
uint32 imgsz
float32 conf_threshold
string device
# Timing (milliseconds)
float32 decode_ms
float32 yolo_preprocess_ms
float32 yolo_inference_ms
float32 yolo_postprocess_ms
float32 total_node_ms
# Input image size after decode
uint32 input_width
uint32 input_height
# Detection statistics
uint32 num_detections
float32 mean_detection_score
float32 max_detection_score
# End-to-end estimate: time from original image capture to publish (requires synced clocks)
float32 e2e_latency_ms
