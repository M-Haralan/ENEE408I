#!/usr/bin/env python3
"""YOLO fire detector for the Jetson host OS.

Runs fire.onnx on the webcam, optionally shows the annotated video, and POSTs every
frame's detections as JSON to an HTTP endpoint (the ROS container, over localhost).

Inference backend:
  * TensorRT (GPU) if fire.engine exists next to the model. Build it once with
        /usr/src/tensorrt/bin/trtexec --onnx=fire.onnx --saveEngine=fire.engine --fp16
  * otherwise OpenCV DNN on the CPU (slow, but needs nothing extra).

Display:
  --show          OpenCV window (needs an OpenCV build with GUI support, and DISPLAY set)
  --stream PORT   MJPEG stream in a browser at http://<jetson-ip>:PORT/ (works headless,
                  and from your laptop)

HTTP payload (POST <url>, Content-Type: application/json), sent once per frame, even
when nothing is detected so the receiver can tell "no fire" apart from "detector down":
  {
    "stamp": 1764280000.123,          # time.time() when the frame was captured
    "frame": 42,                      # frame counter since start
    "width": 640, "height": 480,      # image size the box coordinates refer to
    "detections": [
      {"class_id": 0, "label": "fire", "conf": 0.87,
       "box": [x1, y1, x2, y2]}       # pixels, top-left / bottom-right
    ]
  }
Sending never blocks the camera loop. If the receiver is not up, frames are dropped
and the connection is retried every --retry seconds.

Example:
  ~/yolo-env/bin/python fire_detector.py --show
  ~/yolo-env/bin/python fire_detector.py --stream 8081 --url http://127.0.0.1:8000/detections
"""
import argparse
import http.server
import json
import os
import socketserver
import sys
import threading
import time

import cv2
import numpy as np


# ----------------------------------------------------------------------------- inference
class TrtModel:
    """TensorRT engine; torch CUDA tensors hold the GPU buffers (no pycuda needed)."""

    def __init__(self, path):
        import tensorrt as trt
        import torch
        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, 'rb') as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError('could not load TensorRT engine %s' % path)
        self.context = self.engine.create_execution_context()
        self.buffers, self.ptrs = {}, []
        self.input_name = self.output_name = None
        for i in range(self.engine.num_io_tensors):  # same order as execute_v2 bindings
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = torch.float16 if self.engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            t = torch.empty(shape, dtype=dtype, device='cuda')
            self.buffers[name] = t
            self.ptrs.append(t.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name, self.input_shape = name, shape
            else:
                self.output_name = name
        self.size = (self.input_shape[3], self.input_shape[2])  # (w, h)

    def __call__(self, blob):
        inp = self.buffers[self.input_name]
        inp.copy_(self.torch.from_numpy(blob).to(inp.dtype))
        self.context.execute_v2(self.ptrs)
        return self.buffers[self.output_name].float().cpu().numpy()


class CvDnnModel:
    def __init__(self, path, size):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.size = (size, size)

    def __call__(self, blob):
        self.net.setInput(blob)
        return self.net.forward()


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to size (w, h). Returns image, scale, pad."""
    h, w = img.shape[:2]
    r = min(size[0] / w, size[1] / h)
    nw, nh = round(w * r), round(h * r)
    px, py = (size[0] - nw) // 2, (size[1] - nh) // 2
    out = np.full((size[1], size[0], 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, px, py


def detect(model, frame, conf_thr, iou_thr, names):
    img, r, px, py = letterbox(frame, model.size)
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # (1, 3, H, W) float32 RGB
    out = model(blob)[0]            # (4 + num_classes, N), YOLOv8/11 layout
    out = out.T                     # (N, 4 + num_classes)
    scores = out[:, 4:]
    class_ids = scores.argmax(1)
    confs = scores[np.arange(len(scores)), class_ids]
    keep = confs >= conf_thr
    if not keep.any():
        return []
    xywh, confs, class_ids = out[keep, :4], confs[keep], class_ids[keep]
    # cx,cy,w,h in letterboxed pixels -> x1,y1,x2,y2 in original pixels
    x1 = (xywh[:, 0] - xywh[:, 2] / 2 - px) / r
    y1 = (xywh[:, 1] - xywh[:, 3] / 2 - py) / r
    x2 = (xywh[:, 0] + xywh[:, 2] / 2 - px) / r
    y2 = (xywh[:, 1] + xywh[:, 3] / 2 - py) / r
    h, w = frame.shape[:2]
    x1, x2 = x1.clip(0, w), x2.clip(0, w)
    y1, y2 = y1.clip(0, h), y2.clip(0, h)
    rects = np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist()
    idx = cv2.dnn.NMSBoxesBatched(rects, confs.tolist(), class_ids.tolist(), conf_thr, iou_thr)
    dets = []
    for i in np.array(idx).flatten():
        c = int(class_ids[i])
        dets.append({
            'class_id': c,
            'label': names[c] if c < len(names) else str(c),
            'conf': round(float(confs[i]), 4),
            'box': [round(float(v), 1) for v in (x1[i], y1[i], x2[i], y2[i])],
        })
    return dets


# ----------------------------------------------------------------------------- drawing
COLORS = [(0, 80, 255), (160, 160, 160), (0, 200, 255), (255, 120, 0)]  # BGR


def draw(frame, dets, fps, link_up):
    for d in dets:
        x1, y1, x2, y2 = map(int, d['box'])
        color = COLORS[d['class_id'] % len(COLORS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = '%s %.2f' % (d['label'], d['conf'])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(frame, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    status = '%.1f FPS | HTTP %s' % (fps, 'connected' if link_up else 'not connected')
    cv2.putText(frame, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return frame


# ----------------------------------------------------------------------------- HTTP out
class DetectionSender(threading.Thread):
    """Posts the newest payload in the background; older unsent frames are dropped."""

    def __init__(self, url, timeout, retry):
        super().__init__(daemon=True)
        import requests
        self.requests = requests
        self.session = requests.Session()
        self.url, self.timeout, self.retry = url, timeout, retry
        self.cond = threading.Condition()
        self.pending = None
        self.connected = False
        self.retry_at = 0.0
        self.sent = 0

    def submit(self, payload):
        if not self.connected and time.monotonic() < self.retry_at:
            return  # receiver down; don't even queue until the next retry slot
        with self.cond:
            self.pending = payload
            self.cond.notify()

    def run(self):
        while True:
            with self.cond:
                while self.pending is None:
                    self.cond.wait()
                payload, self.pending = self.pending, None
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout)
                if not self.connected:
                    print('[http] connected to %s (status %d)' % (self.url, r.status_code), flush=True)
                self.connected = True
                self.sent += 1
            except self.requests.RequestException as e:
                if self.connected:
                    print('[http] lost connection: %s' % e.__class__.__name__, flush=True)
                self.connected = False
                self.retry_at = time.monotonic() + self.retry


# ----------------------------------------------------------------------------- MJPEG view
class MjpegServer:
    def __init__(self, port):
        self.lock = threading.Lock()
        self.jpeg = None
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path not in ('/', '/stream'):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                last = None
                try:
                    while True:
                        with server.lock:
                            jpeg = server.jpeg
                        if jpeg is None or jpeg is last:
                            time.sleep(0.01)
                            continue
                        last = jpeg
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n'
                                         % len(jpeg) + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.httpd = Server(('0.0.0.0', port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def update(self, frame):
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()


# ----------------------------------------------------------------------------- main
def open_camera(source, width, height):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
    if not cap.isOpened():
        sys.exit('Could not open camera %r' % source)
    return cap


def load_model(args):
    engine = args.engine or os.path.splitext(args.model)[0] + '.engine'
    if args.backend in ('auto', 'trt') and os.path.exists(engine):
        try:
            m = TrtModel(engine)
            print('Backend: TensorRT (%s), input %dx%d' % (engine, *m.size), flush=True)
            return m
        except Exception as e:
            if args.backend == 'trt':
                raise
            print('TensorRT unavailable (%s); falling back to OpenCV DNN' % e, flush=True)
    elif args.backend == 'trt':
        sys.exit('Engine %s not found. Build it with trtexec (see --help).' % engine)
    print('Backend: OpenCV DNN on CPU (%s), input %d. Build fire.engine for GPU speed.'
          % (args.model, args.imgsz), flush=True)
    return CvDnnModel(args.model, args.imgsz)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=os.path.join(here, 'fire.onnx'))
    ap.add_argument('--engine', default='', help='TensorRT engine (default: <model>.engine)')
    ap.add_argument('--backend', choices=('auto', 'trt', 'cv'), default='auto')
    ap.add_argument('--imgsz', type=int, default=640, help='model input size (OpenCV backend)')
    ap.add_argument('--names', default='fire,smoke', help='comma-separated class names, in class-id order')
    ap.add_argument('--source', default='0', help='camera index or video file/URL')
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--conf', type=float, default=0.40)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--show', action='store_true', help='display annotated video in a window')
    ap.add_argument('--stream', type=int, default=0, metavar='PORT', help='serve annotated MJPEG on this port')
    ap.add_argument('--url', default='http://127.0.0.1:8000/detections', help='where to POST detections')
    ap.add_argument('--no-http', action='store_true', help='do not send detections')
    ap.add_argument('--http-timeout', type=float, default=0.2)
    ap.add_argument('--retry', type=float, default=1.0, help='seconds between reconnect attempts')
    ap.add_argument('--print', action='store_true', help='print detections to the terminal')
    args = ap.parse_args()

    names = [n.strip() for n in args.names.split(',') if n.strip()]
    model = load_model(args)
    cap = open_camera(args.source, args.width, args.height)
    sender = None if args.no_http else DetectionSender(args.url, args.http_timeout, args.retry)
    if sender:
        sender.start()
        print('Sending detections to %s (when it is reachable)' % args.url, flush=True)
    mjpeg = MjpegServer(args.stream) if args.stream else None
    if mjpeg:
        print('Viewer: http://<jetson-ip>:%d/' % args.stream, flush=True)
    show = args.show
    if show and not os.environ.get('DISPLAY'):
        print('--show: DISPLAY is not set; try DISPLAY=:0 or use --stream instead', flush=True)

    frame_no, fps, t_last = 0, 0.0, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            stamp = time.time()
            if not ok:
                print('Camera read failed; stopping.', flush=True)
                break
            dets = detect(model, frame, args.conf, args.iou, names)
            frame_no += 1
            if sender:
                sender.submit({'stamp': stamp, 'frame': frame_no, 'width': frame.shape[1],
                               'height': frame.shape[0], 'detections': dets})
            if args.print and dets:
                print(frame_no, json.dumps(dets), flush=True)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if fps else 1.0 / max(now - t_last, 1e-6)
            t_last = now
            if show or mjpeg:
                draw(frame, dets, fps, bool(sender and sender.connected))
            if mjpeg:
                mjpeg.update(frame)
            if show:
                try:
                    cv2.imshow('fire detector', frame)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
                except cv2.error as e:
                    print('--show failed (OpenCV built without GUI?): %s\nUse --stream PORT instead.'
                          % str(e).strip().splitlines()[-1], flush=True)
                    show = False
                    if not mjpeg:
                        break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cap.release()
            if show:
                cv2.destroyAllWindows()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
