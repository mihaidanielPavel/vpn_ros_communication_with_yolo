#!/usr/bin/env python3
"""
Run on Orin (or any fast hop): subscribe to ping, immediately republish as pong with same header.
RTT is measured on the initiator using a single clock.
"""
import rospy
from std_msgs.msg import Header


def main():
    rospy.init_node("rtt_reflector")
    ping_topic = rospy.get_param("~ping_topic", "/experiment/rtt_ping")
    pong_topic = rospy.get_param("~pong_topic", "/experiment/rtt_pong")

    pub = rospy.Publisher(pong_topic, Header, queue_size=10)

    def on_ping(h: Header):
        pub.publish(h)

    rospy.Subscriber(ping_topic, Header, on_ping, queue_size=20)
    rospy.loginfo("RTT reflector: %s -> %s", ping_topic, pong_topic)
    rospy.spin()


if __name__ == "__main__":
    main()
