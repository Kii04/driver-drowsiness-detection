"""STEP 14: share the laptop camera with the Raspberry Pi over Wi-Fi (until the Pi has its own webcam).

Run on the LAPTOP:
    python 14_laptop_camera_stream.py
Then on the PI:
    python 09_edge_runtime.py --driver PI01 --stream http://LAPTOP-IP:8080/video --url http://LAPTOP-IP:5000/api/records

The Pi still does all the detection and drives the buzzer, LED and motor; only the camera is the laptop's.
Open http://127.0.0.1:8080 on the laptop to show the audience what the camera sees.
Stop with Ctrl+C. Windows may ask to allow Python through the firewall: allow it on private networks.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

latest = {"jpg": None}
lock = threading.Lock()


def capture_loop(camera, fps):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("Cannot open the laptop camera. Close other apps using it (Zoom, Teams, Camera).")
    gap = 1.0 / fps
    while True:
        started = time.perf_counter()
        ok, frame = cap.read()
        if ok:
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with lock:
                    latest["jpg"] = jpg.tobytes()
        time.sleep(max(0.0, gap - (time.perf_counter() - started)))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = b'<html><body style="margin:0;background:#111"><img src="/video" style="width:100%"></body></html>'
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/video":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while True:
                with lock:
                    jpg = latest["jpg"]
                if jpg is None or jpg is last:
                    time.sleep(0.01)
                    continue
                last = jpg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=float, default=15)
    args = ap.parse_args()
    threading.Thread(target=capture_loop, args=(args.camera, args.fps), daemon=True).start()
    print(f"Laptop camera shared at http://0.0.0.0:{args.port}/video  (view it at http://127.0.0.1:{args.port})")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
