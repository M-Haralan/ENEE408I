#!/usr/bin/env python3
"""Fire-seeking behaviour for the TurtleBot3 (runs in the ROS container).

Receives per-frame YOLO detections over HTTP from scripts/fire_detector.py (running
on the Jetson host) and drives the robot:

  SEARCH   spin in place until a "fire" box (conf >= min_conf) is seen. After
           `search_timeout_s` (default 60 s, ~4 turns) without one: give up -> DONE
  APPROACH steer to centre the highest-confidence fire box, driving forward while
           it is visible. A frame without a fire box stops forward motion (no
           steering either); only `lost_frames_done` consecutive frames without one
           (default 30) count as "close enough". Seeing fire again resets the count.
  SPRAY    publish True on /water, then wait `spray_wait_s` for the pump to run
  BACKUP   reverse `backup_m` (default 0.10 m), measured on /odom
  -> back to SEARCH; after `max_fires` (default 2) completed cycles: DONE, stopped.

Mission gating: with mission_gated:=true (set by jetson.launch.py) the node only drives
while mission_manager is in SEEK mode, restarts from SEARCH (fire count 0) each time it
gains control, and publishes True on /fire_seek/done when it reaches DONE.

Safety: if no detection message arrives for `stale_s` seconds (detector down or
link lost), the robot stops and the frame counters are not advanced.

HTTP input (POST http://<listen_host>:<listen_port>/detections, JSON), as sent by
fire_detector.py:
  {"stamp": ..., "frame": n, "width": W, "height": H,
   "detections": [{"class_id": 0, "label": "fire", "conf": 0.9, "box": [x1, y1, x2, y2]}]}

Run:
  ros2 run final fire_seek
  ros2 run final fire_seek --ros-args -p forward_speed:=0.05 -p search_direction:=-1.0
"""
import http.server
import json
import math
import queue
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool

from final.mission_gate import SEEK, MissionGate


class DetectionServer:
    """Tiny HTTP server: each POSTed frame goes into a queue for the ROS thread."""

    def __init__(self, host, port, frames, logger):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                    payload = json.loads(body)
                    if not isinstance(payload.get('detections'), list):
                        raise ValueError('no detections list')
                except Exception as e:  # malformed input must not kill the server
                    self.send_response(400)
                    self.end_headers()
                    logger.warn('Bad detection message: %s' % e, throttle_duration_sec=5.0)
                    return
                payload['_received'] = time.monotonic()
                try:
                    frames.put_nowait(payload)
                except queue.Full:  # ROS side is behind; drop the oldest frame
                    try:
                        frames.get_nowait()
                    except queue.Empty:
                        pass
                    frames.put_nowait(payload)
                self.send_response(204)
                self.end_headers()

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.httpd = Server((host, port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FireSeek(Node):
    SEARCH, APPROACH, SPRAY, BACKUP, DONE = 'SEARCH', 'APPROACH', 'SPRAY', 'BACKUP', 'DONE'

    def __init__(self):
        super().__init__('fire_seek')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.target_label = p('target_label', 'fire')
        self.min_conf = float(p('min_conf', 0.75))
        self.lost_frames_done = int(p('lost_frames_done', 30))
        self.max_fires = int(p('max_fires', 2))
        self.search_speed = float(p('search_speed', 0.4))          # rad/s
        self.search_direction = float(p('search_direction', 1.0))  # +1 CCW, -1 CW
        self.forward_speed = float(p('forward_speed', 0.06))       # m/s, while fire visible
        self.max_angular = float(p('max_angular', 0.6))            # rad/s
        self.kp_angular = float(p('kp_angular', 1.2))              # rad/s per unit of error
        self.slow_error = float(p('slow_error', 0.5))  # |error| at which forward speed hits 0
        self.backup_m = float(p('backup_m', 0.10))
        self.backup_speed = float(p('backup_speed', 0.05))
        self.spray_wait_s = float(p('spray_wait_s', 3.0))
        self.stale_s = float(p('stale_s', 1.0))
        self.search_timeout_s = float(p('search_timeout_s', 60.0))  # 0 = search forever
        host = p('listen_host', '127.0.0.1')
        port = int(p('listen_port', 8000))

        gated = bool(p('mission_gated', False))
        self.gate = MissionGate(self, [SEEK], enabled=gated, on_change=self.on_mode_change)
        self.cmd_pub = self.gate.publisher(Twist, '/cmd_vel', 10)
        self.done_pub = self.create_publisher(Bool, '/fire_seek/done', 10)
        self.water_pub = self.create_publisher(Bool, '/water', 10)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.frames = queue.Queue(maxsize=60)
        self.server = DetectionServer(host, port, self.frames, self.get_logger())

        self.state = self.SEARCH
        self.state_since = time.monotonic()
        self.search_elapsed = 0.0
        self.fires_done = 0
        self.lost_count = 0
        self.last_frame_at = None
        self.error = None          # normalised horizontal error of the tracked box, -1..1
        self.target_visible = False
        self.odom_xy = None
        self.odom_at = 0.0
        self.backup_start_xy = None
        self.cmd = Twist()
        self.create_timer(0.05, self.step)  # 20 Hz control loop
        self.get_logger().info(
            'Listening for detections on http://%s:%d/detections. Fire %d/%d. State: SEARCH'
            % (host, port, self.fires_done, self.max_fires))

    # ------------------------------------------------------------------ inputs
    def odom_callback(self, msg):
        self.odom_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self.odom_at = time.monotonic()

    def best_fire(self, payload):
        boxes = [d for d in payload['detections']
                 if d.get('label') == self.target_label and float(d.get('conf', 0)) >= self.min_conf]
        return max(boxes, key=lambda d: float(d['conf'])) if boxes else None

    def handle_frame(self, payload):
        """Advance the state machine by one camera frame."""
        self.last_frame_at = payload['_received']
        fire = self.best_fire(payload)
        if fire is not None:
            x1, _, x2, _ = fire['box']
            half_w = float(payload.get('width', 640)) / 2.0
            # +1 = box at the right image edge, -1 = left edge
            self.error = ((x1 + x2) / 2.0 - half_w) / half_w
        self.target_visible = fire is not None

        if self.state == self.SEARCH and fire is not None:
            self.set_state(self.APPROACH, 'fire seen (conf %.2f)' % float(fire['conf']))
            self.lost_count = 0
        elif self.state == self.APPROACH:
            if fire is not None:
                if self.lost_count:
                    self.get_logger().info('Fire re-acquired after %d lost frames' % self.lost_count)
                self.lost_count = 0
            else:
                self.lost_count += 1
                if self.lost_count >= self.lost_frames_done:
                    self.set_state(self.SPRAY, 'no fire for %d frames: close enough' % self.lost_count)

    # ------------------------------------------------------------------ state machine
    def set_state(self, state, reason=''):
        self.state = state
        self.state_since = time.monotonic()
        if state == self.SEARCH:
            self.search_elapsed = 0.0  # seconds actually spent spinning in this search
        self.get_logger().info('-> %s%s' % (state, (' (%s)' % reason) if reason else ''))
        if state == self.SPRAY:
            self.stop()
            self.water_pub.publish(Bool(data=True))
            self.get_logger().info('Published True on /water')
        elif state == self.BACKUP:
            self.backup_start_xy = self.odom_xy if self.odom_fresh() else None
            if self.backup_start_xy is None:
                self.get_logger().warn('No fresh /odom; backing up by time instead of distance')

    def reset_mission(self):
        self.fires_done = 0
        self.lost_count = 0
        self.error, self.target_visible = None, False
        self.set_state(self.SEARCH, 'gained control of /cmd_vel; fire 0/%d' % self.max_fires)

    def on_mode_change(self, old_mode, new_mode, was_active, is_active):
        if is_active and not was_active:
            self.reset_mission()

    def odom_fresh(self):
        return self.odom_xy is not None and time.monotonic() - self.odom_at < 0.5

    def step(self):
        active = self.gate.active
        while True:
            try:
                payload = self.frames.get_nowait()
            except queue.Empty:
                break
            if not active:
                self.last_frame_at = payload['_received']  # keep link status, ignore content
            elif self.state in (self.SEARCH, self.APPROACH):
                self.handle_frame(payload)
            else:
                self.last_frame_at = payload['_received']

        if not active:
            return  # dstar_nav (or nobody) owns /cmd_vel right now
        now = time.monotonic()
        cmd = Twist()
        detector_ok = self.last_frame_at is not None and now - self.last_frame_at < self.stale_s

        if (self.state == self.SEARCH and self.search_timeout_s > 0
                and self.search_elapsed > self.search_timeout_s):
            # Never found a fire: count this one as handled so the mission moves on.
            self.get_logger().warn('No fire found within %.0f s of searching; giving up' % self.search_timeout_s)
            self.fires_done += 1
            if self.fires_done >= self.max_fires:
                self.set_state(self.DONE, 'search timed out, %d fires handled' % self.fires_done)
                self.done_pub.publish(Bool(data=True))
            else:
                self.set_state(self.SEARCH, 'search timed out; fire %d/%d' % (self.fires_done, self.max_fires))
        elif self.state == self.SEARCH:
            if detector_ok:
                self.search_elapsed += 0.05  # control period; paused while the detector is down
                cmd.angular.z = self.search_direction * self.search_speed
            else:
                self.waiting_notice()

        elif self.state == self.APPROACH:
            if not detector_ok:
                self.waiting_notice()
            elif self.target_visible and self.error is not None:
                turn = -self.kp_angular * self.error  # box on the right -> turn right (negative z)
                cmd.angular.z = max(-self.max_angular, min(self.max_angular, turn))
                # Drive forward only while the fire is in view; slow down when off-centre.
                cmd.linear.x = self.forward_speed * max(0.0, 1.0 - abs(self.error) / self.slow_error)
            # else: fire missing this frame -> stand still and wait for it to reappear

        elif self.state == self.SPRAY:
            if now - self.state_since >= self.spray_wait_s:
                self.set_state(self.BACKUP, 'backing up %.2f m' % self.backup_m)

        elif self.state == self.BACKUP:
            if self.backup_start_xy is not None and self.odom_fresh():
                done = math.dist(self.odom_xy, self.backup_start_xy) >= self.backup_m
            else:
                done = now - self.state_since >= self.backup_m / self.backup_speed
            if now - self.state_since > 3.0 * self.backup_m / self.backup_speed + 2.0:
                self.get_logger().warn('Backup timed out (robot blocked or odom frozen?)')
                done = True
            if done:
                self.fires_done += 1
                if self.fires_done >= self.max_fires:
                    self.set_state(self.DONE, '%d fires handled' % self.fires_done)
                    self.done_pub.publish(Bool(data=True))
                else:
                    self.error, self.target_visible, self.lost_count = None, False, 0
                    self.set_state(self.SEARCH, 'fire %d/%d done' % (self.fires_done, self.max_fires))
            else:
                cmd.linear.x = -self.backup_speed

        self.cmd_pub.publish(cmd)  # DONE / SPRAY publish zero velocity

    def waiting_notice(self):
        if self.last_frame_at is None:
            self.get_logger().info('Waiting for detections from fire_detector.py ...',
                                   throttle_duration_sec=5.0)
        else:
            self.get_logger().warn('Detections stale (> %.1fs); robot stopped' % self.stale_s,
                                   throttle_duration_sec=2.0)

    def stop(self):
        if rclpy.ok():
            self.cmd_pub.publish(Twist())


def main():
    rclpy.init()
    node = FireSeek()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.server.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
