#!/usr/bin/env python3
"""
Publish WiFi RSSI from Linux (iwconfig / iw / nmcli). Run on the robot.
"""
import re
import subprocess
import rospy
from std_msgs.msg import Header

from yolo_test.msg import LinkTelemetry


def _run(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=2.0)
        return out.decode("utf-8", errors="replace")
    except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
        return ""


def parse_iw_link(text):
    dbm = None
    m = re.search(r"signal: ([-0-9]+) dBm", text)
    if m:
        dbm = float(m.group(1))
    ssid = None
    m = re.search(r"SSID: (.+)", text)
    if m:
        ssid = m.group(1).strip()
    return dbm, ssid


def parse_proc_wireless(iface, text):
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and iface in parts[0]:
            try:
                # level is often dBm or relative; third column after iface name
                level = int(parts[2])
                return float(level)
            except (ValueError, IndexError):
                continue
    return None


def main():
    rospy.init_node("wifi_signal")
    iface = rospy.get_param("~interface", "wlan0")
    topic = rospy.get_param("~topic", "/experiment/link_telemetry")
    rate_hz = float(rospy.get_param("~rate_hz", 1.0))
    pub = rospy.Publisher(topic, LinkTelemetry, queue_size=2)
    r = rospy.Rate(rate_hz)

    while not rospy.is_shutdown():
        msg = LinkTelemetry()
        msg.header = Header(stamp=rospy.Time.now(), frame_id="wifi")
        msg.interface = iface
        msg.signal_dbm = 0.0
        msg.signal_percent = -1
        msg.ssid = ""

        txt = _run(["iw", "dev", iface, "link"])
        dbm, ssid = parse_iw_link(txt)
        if dbm is not None:
            msg.signal_dbm = dbm
            if ssid:
                msg.ssid = ssid
        else:
            try:
                with open("/proc/net/wireless", "r") as f:
                    alt = parse_proc_wireless(iface, f.read())
                if alt is not None:
                    msg.signal_dbm = alt
            except OSError:
                pass

        pub.publish(msg)
        r.sleep()


if __name__ == "__main__":
    main()
