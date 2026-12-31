"""STEP 9: the real-time system on the Raspberry Pi.

RASPBERRY PI: this script is designed to run on the Pi in the car. Until the Pi is ready it runs
unchanged on the laptop: the webcam replaces the Pi camera and alerts print instead of using GPIO.

  python 09_edge_runtime.py --driver P01                  USB camera 0
  python 09_edge_runtime.py --driver P01 --video demo.mp4  recorded video, same code path
  python 09_edge_runtime.py --driver P01 --preview         laptop demo: camera window with alert popup
  python 09_edge_runtime.py --driver P01 --stream http://LAPTOP-IP:8080/video
                                       Pi uses the laptop's camera over Wi-Fi (14_laptop_camera_stream.py)

On a laptop, alerts also beep through the speakers. Add --no-sound to turn that off.
On the Pi, until the buzzer and LED are wired: --board-led flashes the board's green LED and
--jack-beep beeps through the 3.5 mm audio jack (plug in a speaker or earphones).

Sit alert and look ahead during the first 30 seconds: that sets your personal baseline.
"""
import argparse
import json
import os
import time
import uuid

import cv2
import joblib

import config as C
from drowsy.ear import ear_from_landmarks
from drowsy.edge import AlertOutputs, DrowsinessMonitor, LatencyLog, RecordBuilder, Uploader
from drowsy.eye_state import EyeStateScorer
from drowsy.landmarks import get_detector
from drowsy.preprocess import prepare

WINDOW = "Driver Drowsiness Monitor (press Q to stop)"
SVM_SOUND_S = 3.0  # an SVM alert sounds for this long; the eye-closure rule sounds until the eyes open


def draw_preview(raw, t, ear, state, monitor, urgent):
    """Laptop demo view: the camera image with status, EAR and a red alert banner.
    RASPBERRY PI: not used in the car (no screen); start without --preview there."""
    img = cv2.flip(raw, 1)  # mirror, so it moves like a mirror for the person in front of it
    h, w = img.shape[:2]
    green, red, white, amber = (60, 200, 60), (40, 40, 230), (255, 255, 255), (0, 190, 255)

    def text(s, y, color=white, scale=0.7, thick=2):
        cv2.putText(img, s, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, s, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    if not monitor.calibrated:
        left = max(0, C.CALIBRATION_SECONDS - (t - (monitor.start_t or t)))
        text(f"CALIBRATING {left:4.0f} s  - look ahead, blink normally", 32, amber)
        if ear is not None:
            text(f"EAR {ear:.3f}", 64)
        return img
    if state["status"] == "no_face":
        text("NO FACE DETECTED", 32, amber)
    else:
        text(f"EAR {ear:.3f}   your threshold {monitor.threshold:.3f}   baseline {monitor.baseline:.3f}", 32)
        if monitor.closed_since is not None:
            text(f"eyes closed {t - monitor.closed_since:3.1f} s (alert at {C.RULE_CLOSURE_S:.0f} s)", 64, amber)
        else:
            text("eyes open", 64, green)
    if state["alert"] and urgent:
        if int(t * 4) % 2 == 0:  # flash the border
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), red, 18)
        cv2.rectangle(img, (0, h // 2 - 55), (w, h // 2 + 55), red, -1)
        size = cv2.getTextSize("DROWSINESS ALERT", cv2.FONT_HERSHEY_DUPLEX, 1.6, 3)[0]
        cv2.putText(img, "DROWSINESS ALERT", ((w - size[0]) // 2, h // 2 + 5),
                    cv2.FONT_HERSHEY_DUPLEX, 1.6, white, 3, cv2.LINE_AA)
        size = cv2.getTextSize("WAKE UP - TAKE A BREAK", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(img, "WAKE UP - TAKE A BREAK", ((w - size[0]) // 2, h // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2, cv2.LINE_AA)
    elif state["alert"]:
        # SVM warning after its sound: drowsy pattern still inside the last 60 s
        cv2.rectangle(img, (0, h - 70), (w, h), amber, -1)
        cv2.putText(img, "DROWSY PATTERN IN LAST 60 s - CONSIDER A BREAK", (14, h - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        text("STATUS: AWAKE", h - 20, green, 0.8)
    return img


def load_models():
    window = C.MODEL_DIR / f"window_svm_{C.EDGE_VARIANT}.joblib"
    eye = C.MODEL_DIR / "eye_state_svm.joblib"
    if not window.exists():
        print(f"WARNING: no Stage 2 model found ({window.name}). Only the rule-based layer will run.")
        return None, EyeStateScorer(None)
    model = joblib.load(window)
    # Stage 1 only runs when the chosen model uses it, which saves time on every frame.
    uses_eye = "eye_prob" in model["features"]
    print(f"Stage 2 model: {C.EDGE_VARIANT}" + (", with Stage 1" if uses_eye else ", without Stage 1"))
    return model, EyeStateScorer(joblib.load(eye) if uses_eye and eye.exists() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a recorded video instead of the camera")
    ap.add_argument("--stream", help="live camera stream URL, e.g. http://LAPTOP-IP:8080/video")
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--url", default=os.environ.get("DROWSY_CLOUD_URL"), help="https://your-server/api/records")
    ap.add_argument("--preview", action="store_true", help="laptop demo: show the camera window and alert popup")
    ap.add_argument("--no-sound", action="store_true", help="no beep on a laptop without a buzzer")
    ap.add_argument("--board-led", action="store_true", help="Pi: use the board's green ACT LED as the alert light")
    ap.add_argument("--jack-beep", action="store_true", help="Pi: beep through the 3.5 mm audio jack")
    ap.add_argument("--audio-device", help="ALSA device for --jack-beep (default: the headphone jack)")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(exist_ok=True)
    window_model, scorer = load_models()
    monitor = DrowsinessMonitor(window_model)
    outputs = AlertOutputs(sound=not args.no_sound, board_led=args.board_led,
                           jack_beep=args.jack_beep, audio_device=args.audio_device)  # RASPBERRY PI: buzzer, LED and motor; beeps on a laptop
    latency = LatencyLog()
    session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    builder = RecordBuilder(args.driver, session)
    uploader = Uploader(str(C.OUT_DIR / "edge_outbox.db"), args.url, os.environ.get("DROWSY_API_KEY", ""))
    detector = get_detector(video=True)

    # RASPBERRY PI: camera 0 is the USB camera on the Pi. On the laptop it is the built-in webcam.
    # A --stream is a live camera on another computer: it is timed like the USB camera, not like a file.
    cap = cv2.VideoCapture(args.video or args.stream or args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera or video.")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not args.video and not args.stream:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_SIZE[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always analyse the newest frame
    if args.preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 720)

    print(f"Session {session}. Calibrating for {C.CALIBRATION_SECONDS} s, please stay alert.")
    start, index, next_frame_t, was_calibrated = time.perf_counter(), 0, 0.0, False
    alert_started = None
    try:
        while True:
            ok, raw = cap.read()
            captured = time.perf_counter()
            if not ok:
                break
            t = index / video_fps if args.video else captured - start
            index += 1
            if t < next_frame_t:
                continue  # hold to TARGET_FPS, the rate the model was trained on
            next_frame_t += 1.0 / C.TARGET_FPS
            if args.max_seconds and t > args.max_seconds:
                break

            frame = prepare(raw)
            lm = detector(frame, int(t * 1000))
            ear = prob = None
            if lm is not None:
                ear = ear_from_landmarks(lm)[2]
                prob = scorer.score(frame, lm)
            state = monitor.update(t, ear, prob if prob is not None else float("nan"))
            new_alert = state["alert"] and not outputs.active
            if new_alert:
                alert_started = t
            # Sound (buzzer, motor) while the eyes are closed, or for SVM_SOUND_S after an SVM alert
            # starts. The LED, the record and the screen warning follow the whole alert.
            urgent = state["reason"] == "rule" or (
                state["alert"] and alert_started is not None and t - alert_started < SVM_SOUND_S)
            outputs.set(state["alert"], urgent)
            latency.add(captured, new_alert)
            if new_alert:
                print(f"t={t:.1f}s drowsiness alert, source: {state['reason']}")

            if args.preview:
                cv2.imshow(WINDOW, draw_preview(raw, t, ear, state, monitor, urgent))
                if new_alert:
                    try:  # bring the window to the front like a popup
                        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
                    except cv2.error:
                        pass
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break

            if monitor.calibrated and not was_calibrated:
                was_calibrated = True
                print(f"Baseline EAR {monitor.baseline:.3f}, adaptive threshold {monitor.threshold:.3f}")
            if monitor.calibrated:
                builder.add(t, ear, state)
                if builder.ready(t):
                    uploader.save(builder.build(monitor, time.time()))
    except KeyboardInterrupt:
        pass
    finally:
        outputs.close()
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()
        detector.close()
        if monitor.calibrated and builder.drowsy:
            uploader.save(builder.build(monitor, time.time()))
        uploader.close()
        summary = latency.summary()
        (C.OUT_DIR / f"latency_{session}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
