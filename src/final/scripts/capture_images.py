#!/usr/bin/env python3
"""Take training pictures with the robot's webcam (run on the Jetson host).

Stop fire_detector.py first: only one program can use the camera.

    python3 capture_images.py                    # Enter = take a picture
    python3 capture_images.py --every 1.0        # also take one automatically every 1 s
    python3 capture_images.py --stream 8082      # live view at http://<jetson-ip>:8082/

Keys (type, then Enter):
    <Enter>   take a picture
    a         toggle automatic pictures (every --every seconds, default 1 s)
    b         burst: 5 pictures, 0.3 s apart
    q         quit

Pictures are 640x480 JPEGs, the same size and camera settings fire_detector.py
uses, saved as <out>/img_<date>_<time>_<n>.jpg (default ~/yolo/candle_images).

Tips for a better candle model: vary distance (from ~3 m down to ~20 cm, the
range where the robot drives in), angle, lighting (room lights on/off, daylight),
background, and number of candles. Also take pictures with NO flame (unlit candles,
lamps, bright reflections, phone flashlights): these "negatives" are what stop the
model from firing on random objects. Label them with no boxes.
"""
import argparse
import http.server
import os
import queue
import socketserver
import sys
import threading
import time

import cv2


def open_camera(source, width, height):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit('Could not open camera %r (is fire_detector.py still running?)' % source)
    return cap


class Camera(threading.Thread):
    """Reads frames continuously so a picture is always the latest frame."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap, self.lock, self.frame, self.ok = cap, threading.Lock(), None, True

    def run(self):
        while self.ok:
            ok, frame = self.cap.read()
            if not ok:
                self.ok = False
                break
            with self.lock:
                self.frame = frame

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


def start_stream(cam, port, count):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    frame = cam.latest()
                    if frame is not None:
                        cv2.putText(frame, '%d saved' % count[0], (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 0), 2, cv2.LINE_AA)
                        jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n'
                                         % len(jpg) + jpg + b'\r\n')
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = Server(('0.0.0.0', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print('Live view: http://<jetson-ip>:%d/' % port)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.expanduser('~/yolo/candle_images'))
    ap.add_argument('--source', default='0', help='camera index (default 0)')
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--every', type=float, default=1.0, help='seconds between automatic pictures')
    ap.add_argument('--auto', action='store_true', help='start with automatic pictures on')
    ap.add_argument('--stream', type=int, default=0, metavar='PORT', help='live view in a browser')
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cam = Camera(open_camera(a.source, a.width, a.height))
    cam.start()
    while cam.ok and cam.latest() is None:
        time.sleep(0.05)
    if not cam.ok:
        sys.exit('Camera opened but returned no frames')
    frame = cam.latest()
    print('Camera: %dx%d. Saving to %s' % (frame.shape[1], frame.shape[0], a.out))

    count = [len([f for f in os.listdir(a.out) if f.endswith('.jpg')])]
    if count[0]:
        print('(%d pictures already in that folder)' % count[0])
    if a.stream:
        start_stream(cam, a.stream, count)

    def snap():
        frame = cam.latest()
        if frame is None:
            return
        count[0] += 1
        path = os.path.join(a.out, 'img_%s_%04d.jpg' % (time.strftime('%Y%m%d_%H%M%S'), count[0]))
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        print('  saved %s  (%d total)' % (os.path.basename(path), count[0]), flush=True)

    keys = queue.Queue()
    threading.Thread(target=lambda: [keys.put(line.strip().lower()) for line in sys.stdin], daemon=True).start()
    auto, next_auto = a.auto, time.monotonic()
    print('Enter = picture, a = auto on/off (every %.1f s), b = burst of 5, q = quit' % a.every)
    try:
        while cam.ok:
            try:
                key = keys.get(timeout=0.05)
            except queue.Empty:
                key = None
            if key == 'q':
                break
            if key == '':
                snap()
            elif key == 'a':
                auto = not auto
                next_auto = time.monotonic()
                print('Auto pictures %s' % ('ON' if auto else 'OFF'), flush=True)
            elif key == 'b':
                for _ in range(5):
                    snap()
                    time.sleep(0.3)
            if auto and time.monotonic() >= next_auto:
                snap()
                next_auto = time.monotonic() + a.every
    except KeyboardInterrupt:
        pass
    finally:
        cam.ok = False
        cam.cap.release()
    print('%d pictures in %s' % (count[0], a.out))


if __name__ == '__main__':
    main()
