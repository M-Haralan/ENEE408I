#!/usr/bin/env python3
"""Mission coordinator: decides which controller owns /cmd_vel and feeds dstar_nav goals.

Sequence (mode published on /mission/mode, std_msgs/String, transient-local):

  IDLE      nobody drives; the start pose (map frame) is recorded from TF.
            Waits for True on `alarm_heard`.
  NAVIGATE  takes the oldest pending fire report and sends it to dstar_nav on /goal_pose
            (waits here, stopped, until a report exists). dstar_nav drives.
            True on /dstar/goal_reached -> SEEK. If the fire is not reached within
            `navigate_timeout_s`, it is given up and treated like a finished seek.
  SEEK      fire_seek drives (spin, centre, approach, /water, back up).
            True on /fire_seek/done -> NAVIGATE for the next fire, or RETURN after
            `fires_to_visit` (default 2) fires.
  RETURN    sends the recorded start pose to dstar_nav; dstar_nav drives.
            True on /dstar/goal_reached -> DONE.
  DONE      nobody drives.

Fire reports: geometry_msgs/PoseStamped (frame `map`) on `report_topic` (default
/fire_reports). Only this node listens there, so a report never redirects the robot
in the middle of a seek; it is queued and used the next time a goal is needed. Reports
within `dedupe_radius` of a fire already visited or already queued are ignored, so a
watchtower may keep re-publishing the same fire. Until the watchtowers exist:
  ros2 topic pub --once /fire_reports geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: map}, pose: {position: {x: 1.5, y: -0.4}}}"

Manual override / testing (any mode, any time):
  ros2 topic pub --once /mission/set_mode std_msgs/msg/String "{data: SEEK}"

Parameters
  fires_to_visit  (int, 2)
  navigate_timeout_s (float, 180.0)  give up on reaching a fire after this long (0 = never)
  report_topic    (str, '/fire_reports')
  dedupe_radius   (float, 0.5)  m
  return_home     (bool, true)  RETURN after the last fire (false: straight to DONE)
  home_x, home_y  (float, nan)  start pose override; default = robot pose from TF at startup
  map_frame, base_frame ('map', 'base_link')
"""
import math

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener

from final.mission_gate import DONE, IDLE, MODE_QOS, MODE_TOPIC, MODES, NAVIGATE, RETURN, SEEK


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.fires_to_visit = int(p('fires_to_visit', 2))
        self.navigate_timeout_s = float(p('navigate_timeout_s', 180.0))
        report_topic = p('report_topic', '/fire_reports')
        self.dedupe_radius = float(p('dedupe_radius', 0.5))
        self.return_home = bool(p('return_home', True))
        hx, hy = float(p('home_x', math.nan)), float(p('home_y', math.nan))
        self.map_frame = p('map_frame', 'map')
        self.base_frame = p('base_frame', 'base_link')

        self.mode_pub = self.create_publisher(String, MODE_TOPIC, MODE_QOS)
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.cancel_pub = self.create_publisher(Bool, '/dstar/cancel', 10)
        self.create_subscription(Bool, 'alarm_heard', self.alarm_callback, 10)
        self.create_subscription(PoseStamped, report_topic, self.report_callback, 10)
        self.create_subscription(Bool, '/dstar/goal_reached', self.reached_callback, 10)
        self.create_subscription(Bool, '/fire_seek/done', self.done_callback, 10)
        self.create_subscription(String, '/mission/set_mode', self.set_mode_callback, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.home = None if math.isnan(hx) or math.isnan(hy) else (hx, hy)
        self.pending = []        # queued fire reports, (x, y), oldest first
        self.visited = []        # fires already sent as goals
        self.visits_done = 0
        self.goal = None         # goal currently sent to dstar_nav, or None
        self.goal_sent_at = None
        self.hold_goals_until = None  # after a cancel, so the cancel can't overtake the next goal
        self.mode = None
        self.create_timer(0.5, self.tick)
        self.get_logger().info('Fire reports on %s; %d fire(s) per mission%s'
                               % (report_topic, self.fires_to_visit,
                                  ', then return home' if self.return_home else ''))
        self.set_mode(IDLE, 'start')

    # ---------------------------------------------------------------- helpers
    def set_mode(self, mode, reason, force=False):
        if mode == self.mode and not force:
            return
        self.get_logger().info('MODE %s -> %s (%s)' % (self.mode, mode, reason))
        self.mode = mode
        self.goal = None  # each NAVIGATE / RETURN sends a fresh goal from tick()
        self.mode_pub.publish(String(data=mode))
        self.tick()

    def robot_xy(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        return (tf.transform.translation.x, tf.transform.translation.y)

    def near(self, xy, points):
        return any(math.dist(xy, q) < self.dedupe_radius for q in points)

    def send_goal(self, xy, what):
        # /goal_pose is not latched: wait until dstar_nav (on the laptop) is actually
        # subscribed, otherwise the single goal message would be lost.
        if self.count_subscribers('/goal_pose') == 0:
            self.get_logger().warn('Waiting for dstar_nav to subscribe to /goal_pose ...',
                                   throttle_duration_sec=5.0)
            return False
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = float(xy[0]), float(xy[1])
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)
        self.goal = xy
        self.goal_sent_at = self.get_clock().now()
        self.get_logger().info('Goal sent to dstar_nav (%s): (%.2f, %.2f)' % (what, xy[0], xy[1]))
        return True

    # ---------------------------------------------------------------- events
    def alarm_callback(self, msg):
        if not msg.data:
            return
        if self.mode == IDLE:
            self.set_mode(NAVIGATE, 'alarm heard')
        else:
            self.get_logger().info('Alarm heard in %s; ignored' % self.mode, throttle_duration_sec=5.0)

    def report_callback(self, msg):
        frame = msg.header.frame_id.lstrip('/')
        if frame != self.map_frame:
            self.get_logger().warn('Fire report in frame %r ignored; must be %r' % (frame, self.map_frame))
            return
        xy = (msg.pose.position.x, msg.pose.position.y)
        if not all(math.isfinite(v) for v in xy):
            return
        if self.near(xy, self.visited) or self.near(xy, self.pending):
            return  # same fire reported again
        self.pending.append(xy)
        self.get_logger().info('Fire report queued: (%.2f, %.2f); %d pending'
                               % (xy[0], xy[1], len(self.pending)))
        self.tick()

    def reached_callback(self, msg):
        if not msg.data or self.goal is None:
            return  # e.g. an RViz goal finishing while no mission goal is active
        if self.mode == NAVIGATE:
            self.set_mode(SEEK, 'reached fire %d/%d' % (self.visits_done + 1, self.fires_to_visit))
        elif self.mode == RETURN:
            self.set_mode(DONE, 'back at the start')

    def done_callback(self, msg):
        if msg.data and self.mode == SEEK:
            self.finish_fire('done')

    def finish_fire(self, how):
        """Current fire is over (seek finished or gave up): next fire, or go home."""
        self.visits_done += 1
        if self.visits_done < self.fires_to_visit:
            # force: NAVIGATE -> NAVIGATE after a timeout must still drop the old goal
            self.set_mode(NAVIGATE, 'fire %d/%d %s, next fire' % (self.visits_done, self.fires_to_visit, how),
                          force=True)
        elif self.return_home:
            self.set_mode(RETURN, 'fire %d/%d %s, returning to start' % (self.visits_done, self.fires_to_visit, how))
        else:
            self.set_mode(DONE, 'fire %d/%d %s' % (self.visits_done, self.fires_to_visit, how))

    def set_mode_callback(self, msg):
        mode = msg.data.strip().upper()
        if mode not in MODES:
            self.get_logger().warn('Unknown mode %r; use one of %s' % (msg.data, ', '.join(MODES)))
            return
        if mode == IDLE:  # full reset
            self.visits_done = 0
            self.visited.clear()
        self.set_mode(mode, 'manual /mission/set_mode')

    # ---------------------------------------------------------------- periodic
    def tick(self):
        if self.mode is None:
            return
        # Re-publishing the mode is cheap and covers DDS discovery hiccups over Wi-Fi.
        self.mode_pub.publish(String(data=self.mode))

        if self.home is None and self.mode == IDLE:
            xy = self.robot_xy()
            if xy is not None:
                self.home = xy
                self.get_logger().info('Start pose recorded: (%.2f, %.2f) in %s'
                                       % (xy[0], xy[1], self.map_frame))
            else:
                self.get_logger().info('Waiting for %s -> %s TF to record the start pose ...'
                                       % (self.map_frame, self.base_frame), throttle_duration_sec=10.0)

        if self.goal is not None:
            if (self.mode == NAVIGATE and self.navigate_timeout_s > 0
                    and (self.get_clock().now() - self.goal_sent_at).nanoseconds * 1e-9
                    > self.navigate_timeout_s):
                self.get_logger().warn('dstar_nav did not reach fire (%.2f, %.2f) within %.0f s; giving up on it'
                                       % (self.goal[0], self.goal[1], self.navigate_timeout_s))
                self.cancel_pub.publish(Bool(data=True))  # stop dstar_nav chasing it
                self.hold_goals_until = self.get_clock().now() + Duration(seconds=1.0)
                self.finish_fire('not reached (timeout)')
            return
        if self.hold_goals_until is not None:
            if self.get_clock().now() < self.hold_goals_until:
                return
            self.hold_goals_until = None
        if self.mode == NAVIGATE:
            if not self.pending:
                self.get_logger().info('NAVIGATE: waiting for a fire report ...', throttle_duration_sec=10.0)
                return
            if self.send_goal(self.pending[0], 'fire %d/%d' % (self.visits_done + 1, self.fires_to_visit)):
                self.visited.append(self.pending.pop(0))
        elif self.mode == RETURN:
            if self.home is None:
                self.home = (0.0, 0.0)  # Cartographer's map origin is where SLAM started
                self.get_logger().warn('Start pose never recorded (no TF); returning to map origin')
            self.send_goal(self.home, 'return to start')


def main():
    rclpy.init()
    node = MissionManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
