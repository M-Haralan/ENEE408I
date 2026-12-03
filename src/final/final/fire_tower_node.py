#!/usr/bin/env python3
"""Watchtower: find lit candles with YOLO + Depth Anything 3 and report their MAP positions.

Runs natively (Ubuntu 22.04 / ROS 2 Humble) on a tower laptop with a webcam and,
ideally, an NVIDIA GPU. Started by scripts/start_tower.sh, which uses the Python
environment made by scripts/setup_tower.sh (torch, ultralytics, Depth Anything 3).

Per camera frame:
  1. YOLO (fire.onnx, classes lit_candle / unlit_candle) finds candles, conf >= `confidence`.
  2. Only if a lit candle is in view: Depth Anything 3 (DA3METRIC-LARGE) gives metric depth;
     each candle's distance is the median depth of the middle of its box.
  3. Box centre + distance -> 3D point in the camera frame -> map frame, using this tower's
     pose (tower_x/y/z, tower_yaw_deg, tower_pitch_deg, tower_roll_deg).
  4. Points are tracked per candle. A candle is CONFIRMED once seen in `min_hits` frames
     (positions within `assoc_m` of each other); its median position is then published.

Published:
  /<tower_id>/fire_reports  geometry_msgs/PoseStamped, frame `map`, every `report_period_s`: the
                         centre (mean) of all confirmed lit candles (mission_manager keeps the latest)
  /<tower_id>/candles    geometry_msgs/PoseArray (map) of all confirmed lit candles, for RViz
  TF map -> <tower_id>_camera (static), so RViz shows where the tower thinks its camera is

Tower pose (map frame = where the robot was when Cartographer started, x forward, y left):
  tower_x, tower_y   camera position (m)
  tower_z            camera height above the floor (m)
  tower_yaw_deg      direction the camera looks, counter-clockwise from map +x (deg)
  tower_pitch_deg    downward tilt of the camera (deg, positive = looking down)
  tower_roll_deg     usually 0
Check it: put a lit candle at a measured map position and compare with the published one.

Other parameters: camera (/dev/video0), width/height (640x480), hfov_deg (webcam horizontal
field of view, default 65 - distances scale with it), model, confidence (0.75), device
(auto/cpu/0), depth_resolution (392), min_hits (10), assoc_m (0.4), track_timeout_s (5),
report_period_s (1.0), min_z / max_z (sanity limits on candle height, m), show (window).
"""
import collections
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster

DEPTH_MODEL = 'depth-anything/DA3METRIC-LARGE'
DEPTH_MODEL_FOCAL = 300.0   # DA3 metric depth assumes this focal length (pixels at its resolution)
LIT = 'lit_candle'


# ----------------------------------------------------------------------------- geometry
def rotation(yaw, pitch, roll):
    """Camera body (x forward, y left, z up) -> map. pitch > 0 tilts the camera down."""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), \
        math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])   # +pitch about y: nose down
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def optical_to_body(p):
    """Camera optical frame (x right, y down, z out of the lens) -> body (x fwd, y left, z up)."""
    x, y, z = p
    return np.array([z, -x, -y])


def quaternion(r):
    """Rotation matrix -> (x, y, z, w)."""
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2.0, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2.0, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2.0, r[1, 0] - r[0, 1])
    return x, y, z, w


class TowerGeometry:
    def __init__(self, x, y, z, yaw_deg, pitch_deg, roll_deg, hfov_deg):
        self.t = np.array([x, y, z], float)
        self.r = rotation(math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg))
        self.focal_per_width = 0.5 / math.tan(math.radians(hfov_deg) / 2.0)

    def camera_point(self, center, distance, width, height):
        """Pixel centre + distance along the optical axis (depth) -> optical-frame point."""
        f = self.focal_per_width * width
        u, v = center
        return np.array([(u - width / 2.0) * distance / f, (v - height / 2.0) * distance / f, distance])

    def to_map(self, optical_point):
        return self.r @ optical_to_body(optical_point) + self.t


# ----------------------------------------------------------------------------- tracking
class Track:
    def __init__(self, xyz, now, keep):
        self.points = collections.deque([xyz], maxlen=keep)
        self.hits, self.last_seen, self.first_seen = 1, now, now

    @property
    def position(self):
        return np.median(np.array(self.points), axis=0)


class CandleTracker:
    """Associates per-frame map points with candles; a candle is confirmed after min_hits."""

    def __init__(self, assoc_m=0.4, min_hits=10, timeout_s=5.0, keep=30):
        self.assoc_m, self.min_hits, self.timeout_s, self.keep = assoc_m, min_hits, timeout_s, keep
        self.tracks = []

    def update(self, points, now):
        free = list(range(len(self.tracks)))
        for p in points:
            best = min(free, key=lambda i: np.linalg.norm(self.tracks[i].position[:2] - p[:2]), default=None)
            if best is not None and np.linalg.norm(self.tracks[best].position[:2] - p[:2]) <= self.assoc_m:
                t = self.tracks[best]
                t.points.append(p)
                t.hits += 1
                t.last_seen = now
                free.remove(best)  # one observation per candle per frame
            else:
                self.tracks.append(Track(p, now, self.keep))
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.timeout_s]

    def confirmed(self):
        return [t for t in self.tracks if t.hits >= self.min_hits]


# ----------------------------------------------------------------------------- models
class Detector:
    def __init__(self, model_path, conf, device):
        import torch
        from ultralytics import YOLO
        if model_path.endswith('.onnx'):
            import onnxruntime
            getattr(onnxruntime, 'preload_dlls', lambda: None)()
        self.device = (0 if torch.cuda.is_available() else 'cpu') if device == 'auto' else \
            (int(device) if str(device).isdigit() else device)
        self.model = YOLO(model_path, task='detect')
        self.conf = conf
        self.detect(np.zeros((480, 640, 3), np.uint8))  # warm-up (and load the session)

    def detect(self, image):
        """-> list of (class name, confidence, (x1, y1, x2, y2))."""
        r = self.model.predict(image, imgsz=640, conf=self.conf, device=self.device, verbose=False)[0]
        return [(r.names[int(c)], float(p), tuple(b))
                for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]


class DepthModel:
    def __init__(self, resolution):
        os.environ.setdefault('DA3_LOG_LEVEL', 'WARN')
        import torch
        from depth_anything_3.api import DepthAnything3
        gpu = torch.cuda.is_available()
        self.model = DepthAnything3.from_pretrained(DEPTH_MODEL).to('cuda' if gpu else 'cpu')
        if gpu:
            self.model.model.backbone.to(torch.bfloat16)
        self.gpu, self.resolution = gpu, resolution

    def meters(self, image, focal_per_width):
        import cv2
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        depth = self.model.inference([rgb], process_res=self.resolution).depth[0]
        depth = depth * focal_per_width * depth.shape[1] / DEPTH_MODEL_FOCAL   # DA3 metric scaling
        return cv2.resize(depth, (image.shape[1], image.shape[0]))


def box_depth(box, depth):
    """Median depth over the middle half of the box (ignores the background at the edges)."""
    x1, y1, x2, y2 = box
    qw, qh = (x2 - x1) / 4.0, (y2 - y1) / 4.0
    mid = depth[max(0, int(y1 + qh)):max(0, int(y2 - qh) + 1), max(0, int(x1 + qw)):max(0, int(x2 - qw) + 1)]
    mid = mid[np.isfinite(mid) & (mid > 0)]
    return float(np.median(mid)) if mid.size else math.nan


# ----------------------------------------------------------------------------- node
class FireTower(Node):
    def __init__(self, detector=None, depth_model=None):
        super().__init__('fire_tower')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.tower_id = p('tower_id', 'tower1')
        self.map_frame = p('map_frame', 'map')
        self.geom = TowerGeometry(p('tower_x', 0.0), p('tower_y', 0.0), p('tower_z', 1.0),
                                  p('tower_yaw_deg', 0.0), p('tower_pitch_deg', 0.0),
                                  p('tower_roll_deg', 0.0), p('hfov_deg', 65.0))
        self.camera = str(p('camera', '/dev/video0'))
        self.width, self.height = int(p('width', 640)), int(p('height', 480))
        default_model = os.path.expanduser('~/turtlebot3_ws/FirePutterOuter/FireDepth/fire.onnx')
        self.model_path = os.path.expanduser(p('model', default_model))
        self.confidence = float(p('confidence', 0.75))
        self.device = str(p('device', 'auto'))
        self.depth_resolution = int(p('depth_resolution', 392))
        self.min_z, self.max_z = float(p('min_z', -0.3)), float(p('max_z', 2.0))
        self.report_period_s = float(p('report_period_s', 1.0))
        self.show = bool(p('show', bool(os.environ.get('DISPLAY'))))
        self.tracker = CandleTracker(float(p('assoc_m', 0.4)), int(p('min_hits', 10)),
                                     float(p('track_timeout_s', 5.0)))

        self.report_pub = self.create_publisher(PoseStamped, '/%s/fire_reports' % self.tower_id, 10)
        self.candles_pub = self.create_publisher(PoseArray, '/%s/candles' % self.tower_id, 10)
        self.tf_static = StaticTransformBroadcaster(self)
        self.publish_camera_tf()

        self.get_logger().info('Loading YOLO (%s) ...' % self.model_path)
        self.detector = detector or Detector(self.model_path, self.confidence, self.device)
        self.get_logger().info('Loading Depth Anything 3 (first run downloads ~1.3 GB) ...')
        self.depth = depth_model or DepthModel(self.depth_resolution)
        self.get_logger().info('Models ready (depth on %s)' % ('GPU' if getattr(self.depth, 'gpu', False) else 'CPU'))
        self.last_report = 0.0
        self.reported = set()
        self.last_center_count = 0

    def publish_camera_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.map_frame
        t.child_frame_id = '%s_camera' % self.tower_id
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, self.geom.t)
        q = quaternion(self.geom.r)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        self.tf_static.sendTransform(t)

    def process(self, image, now):
        """One frame -> (detections, depth map or None, per-detection map points or None)."""
        dets = self.detector.detect(image)
        h, w = image.shape[:2]
        points = [None] * len(dets)
        depth = None
        if any(cls == LIT for cls, _, _ in dets):
            try:
                depth = self.depth.meters(image, self.geom.focal_per_width)
            except Exception as e:  # keep running on a bad frame
                self.get_logger().warn('Depth failed: %r' % e, throttle_duration_sec=5.0)
        if depth is not None:
            for i, (cls, _, box) in enumerate(dets):
                d = box_depth(box, depth)
                if not math.isfinite(d):
                    continue
                center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                xyz = self.geom.to_map(self.geom.camera_point(center, d, w, h))
                if self.min_z <= xyz[2] <= self.max_z:
                    points[i] = xyz
        lit_points = [pt for (cls, _, _), pt in zip(dets, points) if cls == LIT and pt is not None]
        self.tracker.update(lit_points, now)
        self.maybe_report(now)
        return dets, depth, points

    def maybe_report(self, now):
        confirmed = self.tracker.confirmed()
        if not confirmed or now - self.last_report < self.report_period_s:
            return
        self.last_report = now
        stamp = self.get_clock().now().to_msg()
        array = PoseArray()
        array.header.frame_id, array.header.stamp = self.map_frame, stamp
        for t in confirmed:
            x, y, z = (float(v) for v in t.position)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation.w = 1.0
            array.poses.append(pose)
            if id(t) not in self.reported:
                self.reported.add(id(t))
                self.get_logger().info('Lit candle confirmed at map (%.2f, %.2f), height %.2f m (%d frames)'
                                       % (x, y, z, t.hits))
        # One report: the centre of all confirmed lit candles.
        cx, cy, cz = (float(v) for v in np.mean([t.position for t in confirmed], axis=0))
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = self.map_frame, stamp
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = cx, cy, cz
        msg.pose.orientation.w = 1.0
        self.report_pub.publish(msg)
        if len(confirmed) != self.last_center_count:
            self.last_center_count = len(confirmed)
            self.get_logger().info('Reporting centre of %d lit candle(s) at map (%.2f, %.2f)'
                                   % (len(confirmed), cx, cy))
        self.candles_pub.publish(array)


def open_camera(device, width, height):
    import cv2
    src = int(device) if device.isdigit() else device
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw(image, dets, depth, points, max_m=4.0):
    import cv2
    colors = {LIT: (0, 0, 255), 'unlit_candle': (255, 200, 0)}
    if depth is None:
        view = np.zeros_like(image)
    else:
        near = 1.0 - np.clip(np.nan_to_num(depth, nan=max_m) / max_m, 0.0, 1.0)
        view = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    for (cls, conf, box), pt in zip(dets, points):
        x1, y1, x2, y2 = (int(v) for v in box)
        label = '%s %.2f' % (cls, conf) + ('' if pt is None else ' map(%.2f,%.2f)' % (pt[0], pt[1]))
        for img in (image, view):
            cv2.rectangle(img, (x1, y1), (x2, y2), colors.get(cls, (0, 255, 0)), 2)
            cv2.putText(img, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        colors.get(cls, (0, 255, 0)), 1)
    return np.hstack([image, view])


def main():
    import cv2
    rclpy.init()
    node = FireTower()
    cap = open_camera(node.camera, node.width, node.height)
    if not cap.isOpened():
        node.get_logger().error('Cannot open camera %s (ls /dev/video*)' % node.camera)
        return
    node.get_logger().info('%s running: camera %s, publishing /%s/fire_reports' % (node.tower_id, node.camera, node.tower_id))
    bad = 0
    try:
        while rclpy.ok():
            ok, image = cap.read()
            if not ok:
                bad += 1
                if bad > 30:
                    node.get_logger().error('Camera stopped sending frames')
                    break
                continue
            bad = 0
            dets, depth, points = node.process(image, time.monotonic())
            rclpy.spin_once(node, timeout_sec=0.0)
            if node.show:
                cv2.imshow('fire tower %s' % node.tower_id, draw(image, dets, depth, points))
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        cap.release()
        if node.show:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
