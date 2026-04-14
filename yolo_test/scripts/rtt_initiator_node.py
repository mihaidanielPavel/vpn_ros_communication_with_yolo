#!/usr/bin/env python3
"""
Run on the robot (or the side that should measure RTT): publish Header pings, read pongs, publish RTT in ms.
Uses only the initiator clock: RTT = (now - header.stamp) when pong is received.
"""
import rospy
from std_msgs.msg import Header, Float64


def main():
    rospy.init_node("rtt_initiator")
    ping_topic = rospy.get_param("~ping_topic", "/experiment/rtt_ping")
    pong_topic = rospy.get_param("~pong_topic", "/experiment/rtt_pong")
    rtt_topic = rospy.get_param("~rtt_topic", "/experiment/rtt_ms")
    rate_hz = float(rospy.get_param("~rate_hz", 1.0))
    seq_state = {"n": 0}

    pub_ping = rospy.Publisher(ping_topic, Header, queue_size=10)
    pub_rtt = rospy.Publisher(rtt_topic, Float64, queue_size=20)

    def on_pong(h: Header):
        if h.seq != seq_state["n"]:
            return
        now = rospy.Time.now()
        dt = (now - h.stamp).to_sec() * 1000.0
        if dt >= 0.0:
            pub_rtt.publish(Float64(dt))

    rospy.Subscriber(pong_topic, Header, on_pong, queue_size=20)

    r = rospy.Rate(rate_hz)
    rospy.loginfo("RTT initiator: ping %s pong %s -> %s @ %.2f Hz", ping_topic, pong_topic, rtt_topic, rate_hz)
    while not rospy.is_shutdown():
        seq_state["n"] += 1
        h = Header()
        h.stamp = rospy.Time.now()
        h.seq = seq_state["n"]
        h.frame_id = "rtt_ping"
        pub_ping.publish(h)
        r.sleep()


if __name__ == "__main__":
    main()
