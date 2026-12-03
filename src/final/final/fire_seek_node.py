#!/usr/bin/env python3
"""Fire-seeking behaviour for the TurtleBot3 (runs in the ROS container).

Receives per-frame YOLO detections over HTTP from scripts/fire_detector.py (running
on the Jetson host) and drives the robot:

  SEARCH   spin in place (never pausing) until a "fire" box with conf >= lock_conf
           (0.60) is seen in `lock_frames` (3) consecutive frames, then lock onto the
           highest-confidence one; one-frame false positives are ignored. After
           `search_timeout_s` (60 s) of searching: give up -> DONE.
  APPROACH steer to centre the locked box and drive forward while it is visible. Once
           locked, boxes down to track_conf keep the lock (the one nearest the last
           tracked box wins). A frame without a box stops all motion.
           Close enough (-> SPRAY) only when the box is >= close_width_frac (30%) of the
           image width for `close_frames` (3) frames in a row, or if the fire is lost
           for `lost_frames` (60) frames after having been that wide. Lost for 60
           frames without ever being close -> back to SEARCH, spinning toward the side
           where the fire was last seen. Water is never sprayed without being close.
  SPRAY    publish True on /water, then wait `spray_wait_s` for the pump to run
  BACKUP   reverse `backup_m` (default 0.10 m), measured on /odom
  VERIFY   hold still for `verify_frames` (30). If a fire box (>= lock_conf) shows up in
           `verify_hits` (5) of them, the fire is still burning: it is NOT counted, and
           the robot locks on and approaches again. After `max_sprays` (3) sprays on the
           same fire it is counted anyway, so a fire that won't go out can't loop forever.
  -> back to SEARCH; after `max_fires` (default 2) counted fires: DONE, stopped.

Mission gating: with mission_gated:=true (set by jetson.launch.py) the node only drives
while mission_manager is in SEEK mode, restarts from SEARCH (fire count 0) each time it
gains control, and publishes True on /fire_seek/done when it reaches DONE.

While another node drives (mission mode is not SEEK), frames are still watched: True is
published on /fire_seek/fire_in_view (std_msgs/Bool, every frame) once a fire box with
conf >= lock_conf and width >= in_view_width_frac has been seen in `lock_frames`
consecutive frames, else False. mission_manager uses it to end NAVIGATE early.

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
    SEARCH, APPROACH, SPRAY, BACKUP, VERIFY, DONE = (
        'SEARCH', 'APPROACH', 'SPRAY', 'BACKUP', 'VERIFY', 'DONE')

    def __init__(self):
        super().__init__('fire_seek')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.target_label = p('target_label', 'fire')
        self.lock_conf = float(p('lock_conf', 0.60))      # needed to lock onto a fire
        self.track_conf = float(p('track_conf', 0.25))    # enough to keep a lock once locked
        self.lock_frames = int(p('lock_frames', 3))       # consecutive strong frames to lock
        self.lost_frames = int(p('lost_frames', 60))
        self.close_width_frac = float(p('close_width_frac', 0.30))
        self.close_frames = int(p('close_frames', 3))
        self.in_view_width_frac = float(p('in_view_width_frac', 0.10))  # /fire_seek/fire_in_view
        self.verify_frames = int(p('verify_frames', 30))
        self.verify_hits = int(p('verify_hits', 5))
        self.max_sprays = int(p('max_sprays', 3))         # per fire, before counting it anyway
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
        self.in_view_pub = self.create_publisher(Bool, '/fire_seek/fire_in_view', 10)
        self.in_view_count = 0  # consecutive watched frames with a strong, wide-enough fire
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.frames = queue.Queue(maxsize=60)
        self.server = DetectionServer(host, port, self.frames, self.get_logger())

        self.state = self.SEARCH
        self.state_since = time.monotonic()
        self.search_elapsed = 0.0
        self.spin_sign = self.search_direction
        self.fires_done = 0
        self.sprays = 0              # sprays on the current fire
        self.lost_count = 0
        self.last_frame_at = None
        self.error = None          # normalised horizontal error of the tracked box, -1..1
        self.target_visible = False
        self.reset_tracking()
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

    def reset_tracking(self):
        self.lost_count = 0
        self.close_count = 0         # consecutive frames with the box >= close_width_frac
        self.was_close = False       # box has been >= close_width_frac during this approach
        self.peak_width = 0.0
        self.last_box = None         # (cx, width) of the tracked box, as image fractions
        self.lock_count = 0          # SEARCH: consecutive frames with a strong fire box
        self.verify_seen = 0         # VERIFY: frames watched
        self.verify_hit = 0          # VERIFY: frames that still showed fire

    def fires(self, payload, min_conf):
        return [d for d in payload['detections']
                if d.get('label') == self.target_label and float(d.get('conf', 0)) >= min_conf]

    def select_fire(self, payload, width):
        """Box to steer to this frame, or None."""
        if self.state != self.APPROACH:  # not locked yet: only confident boxes count
            strong = self.fires(payload, self.lock_conf)
            return max(strong, key=lambda d: float(d['conf'])) if strong else None
        # Locked: anything >= track_conf keeps the lock; prefer continuity with the last box.
        boxes = self.fires(payload, self.track_conf)
        if not boxes:
            return None
        if self.last_box is None:
            return max(boxes, key=lambda d: float(d['conf']))
        last_cx = self.last_box[0]
        return min(boxes, key=lambda d: abs((d['box'][0] + d['box'][2]) / 2.0 / width - last_cx))

    def handle_frame(self, payload):
        """Advance the state machine by one camera frame."""
        self.last_frame_at = payload['_received']
        width = float(payload.get('width', 640)) or 640.0
        fire = self.select_fire(payload, width)
        self.target_visible = fire is not None
        if fire is not None:
            x1, _, x2, _ = fire['box']
            # +1 = box at the right image edge, -1 = left edge
            self.error = ((x1 + x2) / 2.0 - width / 2.0) / (width / 2.0)
            self.last_box = ((x1 + x2) / 2.0 / width, (x2 - x1) / width)

        if self.state == self.SEARCH:
            self.lock_count = self.lock_count + 1 if fire is not None else 0
            if self.lock_count >= self.lock_frames:
                self.set_state(self.APPROACH, 'locked onto fire (conf %.2f, %d frames)'
                               % (float(fire['conf']), self.lock_count))
            return

        if self.state == self.VERIFY:
            self.verify_seen += 1
            self.verify_hit += fire is not None
            if self.verify_hit >= self.verify_hits:
                if self.sprays >= self.max_sprays:
                    self.count_fire('still burning after %d sprays; counting it anyway' % self.sprays)
                else:
                    self.set_state(self.APPROACH, 'fire still burning (seen in %d/%d frames); spraying again'
                                   % (self.verify_hit, self.verify_seen))
            elif self.verify_seen >= self.verify_frames:
                self.count_fire('extinguished (seen in %d/%d frames)' % (self.verify_hit, self.verify_seen))
            return

        if self.state != self.APPROACH:
            return
        if fire is not None:
            if self.lost_count:
                self.get_logger().info('Fire re-acquired after %d lost frames' % self.lost_count)
            self.lost_count = 0
            box_w = self.last_box[1]
            self.peak_width = max(self.peak_width, box_w)
            if box_w >= self.close_width_frac:
                self.close_count += 1
                self.was_close = True
                if self.close_count >= self.close_frames:
                    self.set_state(self.SPRAY, 'fire box %.0f%% of image width: close enough' % (100 * box_w))
            else:
                self.close_count = 0
            return

        self.close_count = 0
        self.lost_count += 1
        if self.lost_count < self.lost_frames:
            return
        if self.was_close:
            self.set_state(self.SPRAY, 'lost fire for %d frames after being close' % self.lost_count)
        else:
            self.set_state(self.SEARCH, 'lost fire for %d frames before getting close (peak width %.0f%%)'
                           % (self.lost_count, 100 * self.peak_width))

    def watch_frame(self, payload):
        """While not driving: report on /fire_seek/fire_in_view whether a fire is in view."""
        width = float(payload.get('width', 640)) or 640.0
        seen = any((d['box'][2] - d['box'][0]) / width >= self.in_view_width_frac
                   for d in self.fires(payload, self.lock_conf))
        self.in_view_count = self.in_view_count + 1 if seen else 0
        self.in_view_pub.publish(Bool(data=self.in_view_count >= self.lock_frames))

    # ------------------------------------------------------------------ state machine
    def set_state(self, state, reason=''):
        self.state = state
        self.state_since = time.monotonic()
        if state == self.SEARCH:
            self.search_elapsed = 0.0  # seconds spent searching (detector up)
            # Spin toward where the fire was last seen, if we just lost it.
            self.spin_sign = (-1.0 if self.error > 0 else 1.0) if self.error else self.search_direction
            self.reset_tracking()
            self.target_visible = False
        elif state == self.APPROACH:
            self.reset_tracking()
        self.get_logger().info('-> %s%s' % (state, (' (%s)' % reason) if reason else ''))
        if state == self.SPRAY:
            self.sprays += 1
            self.stop()
            self.water_pub.publish(Bool(data=True))
            self.get_logger().info('Published True on /water')
        elif state == self.BACKUP:
            self.backup_start_xy = self.odom_xy if self.odom_fresh() else None
            if self.backup_start_xy is None:
                self.get_logger().warn('No fresh /odom; backing up by time instead of distance')

    def count_fire(self, reason):
        """The current fire is handled: next fire, or DONE."""
        self.fires_done += 1
        self.sprays = 0
        self.error, self.target_visible = None, False
        if self.fires_done >= self.max_fires:
            self.set_state(self.DONE, '%s; %d fire(s) handled' % (reason, self.fires_done))
            self.done_pub.publish(Bool(data=True))
        else:
            self.set_state(self.SEARCH, '%s; fire %d/%d done' % (reason, self.fires_done, self.max_fires))

    def reset_mission(self):
        self.fires_done = 0
        self.sprays = 0
        self.error, self.target_visible = None, False
        self.set_state(self.SEARCH, 'gained control of /cmd_vel; fire 0/%d' % self.max_fires)

    def on_mode_change(self, old_mode, new_mode, was_active, is_active):
        self.in_view_count = 0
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
                self.last_frame_at = payload['_received']  # keep link status
                self.watch_frame(payload)
            elif self.state in (self.SEARCH, self.APPROACH, self.VERIFY):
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
            self.count_fire('search timed out')
        elif self.state == self.SEARCH:
            if detector_ok:
                self.search_elapsed += 0.05  # control period; paused while the detector is down
                cmd.angular.z = self.spin_sign * self.search_speed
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

        elif self.state == self.VERIFY:
            if not detector_ok:
                self.waiting_notice()  # frames aren't counted while the detector is down
            # stand still and watch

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
                self.set_state(self.VERIFY, 'checking whether the fire is out')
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
