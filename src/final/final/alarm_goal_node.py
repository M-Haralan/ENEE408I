"""ROS 2 node: when std_msgs/Bool True arrives on `alarm_heard`, publish a
geometry_msgs/PoseStamped goal (frame `map`) on `/goal_pose` for dstar_navigation.

Parameters
    goal_x, goal_y   (float, 0.0)  goal position in the map frame, meters
    goal_yaw         (float, 0.0)  goal heading, radians (dstar_navigation ignores it)
    frame_id         (str, 'map')  must be 'map' or dstar_navigation rejects the goal
    goal_topic       (str, '/goal_pose')
    alarm_topic      (str, 'alarm_heard')
    cooldown_s       (float, 10.0) ignore further alarms for this long after sending a goal
    once             (bool, false) send the goal only for the first alarm

Example:
    ros2 run final alarm_goal --ros-args -p goal_x:=1.5 -p goal_y:=-0.4
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool


class AlarmGoal(Node):
    def __init__(self):
        super().__init__('alarm_goal')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.goal_x = float(p('goal_x', 0.0))
        self.goal_y = float(p('goal_y', 0.0))
        self.goal_yaw = float(p('goal_yaw', 0.0))
        self.frame_id = p('frame_id', 'map')
        self.cooldown_s = float(p('cooldown_s', 10.0))
        self.once = bool(p('once', False))
        goal_topic = p('goal_topic', '/goal_pose')
        alarm_topic = p('alarm_topic', 'alarm_heard')

        # Reliable + volatile matches alarm_node whether or not it latches, and
        # avoids re-triggering on a stale latched True when this node restarts.
        self.goal_pub = self.create_publisher(PoseStamped, goal_topic, 10)
        self.create_subscription(Bool, alarm_topic, self.alarm_callback, 10)

        self.last_sent = None
        self.sent_count = 0
        self.get_logger().info(
            'Waiting for True on %s; will send goal (%.2f, %.2f) in %s on %s'
            % (alarm_topic, self.goal_x, self.goal_y, self.frame_id, goal_topic))

    def alarm_callback(self, msg):
        if not msg.data:
            return
        # alarm_node publishes once per detection; the cooldown stops repeated
        # detections of the same alarm from resetting the navigator's goal.
        now = self.get_clock().now()
        if self.once and self.sent_count:
            return
        if self.last_sent is not None and (now - self.last_sent).nanoseconds * 1e-9 < self.cooldown_s:
            return
        self.send_goal(now)

    def send_goal(self, now):
        goal = PoseStamped()
        goal.header.frame_id = self.frame_id
        goal.header.stamp = now.to_msg()
        goal.pose.position.x = self.goal_x
        goal.pose.position.y = self.goal_y
        goal.pose.orientation.z = math.sin(self.goal_yaw / 2.0)
        goal.pose.orientation.w = math.cos(self.goal_yaw / 2.0)
        self.goal_pub.publish(goal)
        self.last_sent = now
        self.sent_count += 1
        self.get_logger().info('Alarm heard -> goal sent: (%.2f, %.2f)' % (self.goal_x, self.goal_y))


def main():
    rclpy.init()
    node = AlarmGoal()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
