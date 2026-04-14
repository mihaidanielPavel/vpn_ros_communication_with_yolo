#!/usr/bin/env python3
"""
Publish Jetson / Orin board stats using the jetson-stats jtop API (same data as jtop).
Install on the board: pip install jetson-stats

Use ~board_id (e.g. orin, robot) and ~topic (e.g. /experiment/board_telemetry/orin) so each
machine has a distinct stream; the metrics logger can subscribe to all topics at once.
"""
import socket

import rospy
from std_msgs.msg import Header

from yolo_test.msg import BoardTelemetry

try:
    from jtop import jtop
except ImportError:
    jtop = None


def _ram_mb_from_jetson(jetson):
    """jetson-stats: memory['RAM'] matches /proc/meminfo (kB). Legacy ram{} used bytes."""
    mem = getattr(jetson, "memory", None)
    if mem is not None:
        try:
            ram = mem["RAM"]
            used_kb = float(ram.get("used", 0))
            tot_kb = float(ram.get("tot", 0))
            if tot_kb > 0:
                return used_kb / 1024.0, tot_kb / 1024.0
        except (TypeError, KeyError, ValueError):
            pass
    ram = getattr(jetson, "ram", None)
    if isinstance(ram, dict):
        use_b = float(ram.get("used", ram.get("use", 0)))
        tot_b = float(ram.get("tot", 0))
        if tot_b > 0:
            return use_b / (1024.0 * 1024.0), tot_b / (1024.0 * 1024.0)
    return 0.0, 0.0


def _gpu_load_percent(jetson):
    """jetson-stats: each gpu[name]['status']['load'] (0–100). Legacy: flat val/GPU keys."""
    g = jetson.gpu
    if g is None:
        return 0.0
    try:
        for entry in g.values():
            if not isinstance(entry, dict):
                continue
            st = entry.get("status")
            if isinstance(st, dict) and "load" in st:
                return float(st["load"])
    except (TypeError, AttributeError, ValueError):
        pass
    if isinstance(g, dict):
        if "val" in g:
            return float(g["val"] or 0)
        if "GPU" in g:
            return float(g["GPU"] or 0)
    if isinstance(g, (int, float)):
        return float(g)
    return 0.0


def _power_w_from_jetson(jetson):
    """Try to extract board power (W) from jtop structures."""
    p = getattr(jetson, "power", None)
    if p is None:
        return 0.0

    # Common jtop layout: {"rail": {"VDD_IN": {"power": <mW>|<W>, ...}, ...}}
    try:
        rails = p.get("rail", {})
        if isinstance(rails, dict):
            if "VDD_IN" in rails and isinstance(rails["VDD_IN"], dict):
                vdd = rails["VDD_IN"]
                for key in ("power", "avg", "instant"):
                    if key in vdd:
                        val = float(vdd[key])
                        return val / 1000.0 if val > 500.0 else val
            total_w = 0.0
            found = False
            for block in rails.values():
                if not isinstance(block, dict):
                    continue
                val = None
                for key in ("power", "avg", "instant"):
                    if key in block:
                        val = float(block[key])
                        break
                if val is None:
                    continue
                found = True
                total_w += (val / 1000.0) if val > 500.0 else val
            if found:
                return total_w
    except (TypeError, ValueError, AttributeError):
        pass

    # Fallbacks for flatter layouts.
    if isinstance(p, dict):
        for key in ("power", "tot", "total", "POM_5V_IN"):
            if key in p:
                try:
                    val = float(p[key])
                    return val / 1000.0 if val > 500.0 else val
                except (TypeError, ValueError):
                    continue
    return 0.0


def main():
    rospy.init_node("board_telemetry")
    rate_hz = float(rospy.get_param("~rate_hz", 2.0))
    topic = rospy.get_param("~topic", "/experiment/board_telemetry")
    board_id = rospy.get_param("~board_id", "").strip()
    if not board_id:
        board_id = socket.gethostname().split(".")[0]

    pub = rospy.Publisher(topic, BoardTelemetry, queue_size=2)
    rospy.loginfo("board_telemetry board_id=%r publishing to %s", board_id, topic)

    if jtop is None:
        rospy.logwarn(
            "jetson-stats not installed; install with: sudo pip3 install jetson-stats. "
            "Publishing zeros at %.1f Hz.", rate_hz
        )
        r = rospy.Rate(rate_hz)
        while not rospy.is_shutdown():
            msg = BoardTelemetry()
            msg.board_id = board_id
            msg.header = Header(stamp=rospy.Time.now(), frame_id=board_id)
            pub.publish(msg)
            r.sleep()
        return

    with jtop() as jetson:
        r = rospy.Rate(rate_hz)
        while not rospy.is_shutdown():
            msg = BoardTelemetry()
            msg.board_id = board_id
            msg.header = Header(stamp=rospy.Time.now(), frame_id=board_id)
            if jetson.ok():
                try:
                    tot = jetson.cpu.get("total", {})
                    msg.cpu_percent = float(tot.get("user", 0) + tot.get("system", 0) + tot.get("nvidia", 0))
                except (TypeError, AttributeError, ValueError):
                    pass
                try:
                    msg.ram_used_mb, msg.ram_total_mb = _ram_mb_from_jetson(jetson)
                except (TypeError, ValueError):
                    pass
                try:
                    msg.gpu_percent = _gpu_load_percent(jetson)
                except (TypeError, ValueError):
                    pass
                try:
                    msg.power_w = _power_w_from_jetson(jetson)
                except (TypeError, ValueError):
                    pass
                try:
                    temps = jetson.temperature
                    if isinstance(temps, dict):
                        for name, block in sorted(temps.items()):
                            if isinstance(block, dict) and "temp" in block:
                                msg.temp_names.append(str(name))
                                msg.temp_c.append(float(block["temp"]))
                except (TypeError, ValueError):
                    pass
            pub.publish(msg)
            r.sleep()


if __name__ == "__main__":
    main()
