# Orin / Jetson board snapshot (from jetson-stats jtop API when available)
# board_id: e.g. orin, robot — set per machine so logs can separate streams.
std_msgs/Header header
string board_id
float32 cpu_percent
float32 ram_used_mb
float32 ram_total_mb
float32 gpu_percent
float32 power_w
float32[] temp_c
string[] temp_names
