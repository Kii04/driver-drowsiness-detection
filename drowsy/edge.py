"""Edge logic on the Raspberry Pi: calibration, rule layer, SVM layer, alerts, offline-safe upload."""
import collections
import json
import sqlite3
import threading
import time

import numpy as np
import pandas as pd

import config as C
from drowsy.ear import adaptive_threshold, baseline_from_alert
from drowsy.features import closure_runs, window_features


class DrowsinessMonitor:
    """Feed one frame at a time. Figure 3.3's two layers run side by side:
    the rule layer catches a long eye closure at once, the SVM catches behaviour over time."""

    def __init__(self, model=None):
        self.model = model
        self.history = collections.deque()
        self.calibration = []
        self.start_t = None
        self.baseline = self.threshold = None
        self.closed_since = self.last_seen = None
        self.next_window_t = None
        self.svm_hits = 0
        self.svm_result = 0
        self.features = {}

    @property
    def calibrated(self):
        return self.baseline is not None

    def update(self, t, ear, eye_prob=float("nan")):
        """ear is None or NaN when no face was found. Returns a state dict for this frame."""
        if self.start_t is None:
            self.start_t = t
        face = ear is not None and np.isfinite(ear)
        if not self.calibrated:
            if face:
                self.calibration.append(ear)
                self.history.append((t, ear, eye_prob))
            if t - self.start_t >= C.CALIBRATION_SECONDS:
                self._finish_calibration(t)
            return {"status": "calibrating", "alert": False, "reason": None}
        if not face:
            if self.last_seen is not None and t - self.last_seen > 0.5:
                self.closed_since = None  # same rule as closure_runs: a gap ends a closure
            return {"status": "no_face", "alert": False, "reason": None}

        self.history.append((t, ear, eye_prob))
        while self.history[0][0] < t - C.LONG_WINDOW_S:
            self.history.popleft()
        if self.last_seen is not None and t - self.last_seen > 0.5:
            self.closed_since = None
        self.last_seen = t

        closed = ear < self.threshold
        if closed and self.closed_since is None:
            self.closed_since = t
        elif not closed:
            self.closed_since = None
        rule = self.closed_since is not None and t - self.closed_since >= C.RULE_CLOSURE_S

        if self.model is not None and t >= self.next_window_t:
            self._run_svm(t)
        svm = self.svm_hits >= C.SVM_CONSECUTIVE
        alert = rule or svm
        return {"status": "drowsy" if alert else "alert", "alert": alert,
                "reason": "rule" if rule else ("svm" if svm else None)}

    def _finish_calibration(self, t):
        try:
            self.baseline = baseline_from_alert(self.calibration)
        except ValueError:      # face not seen enough: extend calibration by restarting it
            self.start_t, self.calibration = t, []
            self.history.clear()
            return
        self.threshold = adaptive_threshold(self.baseline)
        self.next_window_t = t

    def _run_svm(self, t):
        self.next_window_t = t + C.WINDOW_STEP_S
        expected = C.SHORT_WINDOW_S * C.TARGET_FPS
        data = np.array(self.history, dtype=float)
        recent = (data[:, 0] >= t - C.SHORT_WINDOW_S).sum()
        if recent < expected * (1 - C.MAX_MISSING_FRACTION) * 0.5:
            return  # the Pi is running slowly or the face is mostly lost; skip this window
        self.features = window_features(data[:, 0], data[:, 1], data[:, 2], self.baseline)
        row = pd.DataFrame([self.features])[self.model["features"]]
        score = float(self.model["pipeline"].decision_function(row)[0])
        self.svm_result = int(score >= self.model["threshold"])
        self.svm_hits = self.svm_hits + 1 if self.svm_result else 0


class LaptopBeeper:
    """Repeating beep while an alert is on, for testing without a buzzer. Runs in its own thread so
    detection never waits for the sound. play is a function that makes one short beep."""

    def __init__(self, play=None):
        self.on = threading.Event()
        self._stop = threading.Event()
        self._play = play
        threading.Thread(target=self._loop, daemon=True).start()

    def _default_play(self):
        try:
            import winsound  # Windows laptop
            return lambda: winsound.Beep(1800, 350)
        except ImportError:
            def bell():
                print("\a", end="", flush=True)
                time.sleep(0.35)
            return bell

    def _loop(self):
        beep = self._play or self._default_play()
        while not self._stop.is_set():
            if self.on.wait(0.1):
                beep()
                time.sleep(0.15)

    def close(self):
        self.on.clear()
        self._stop.set()


def jack_beep_player(device=None):
    """RASPBERRY PI: one beep through the 3.5 mm audio jack (speaker or earphones), using aplay.
    Temporary stand-in for the buzzer module."""
    import subprocess
    import tempfile
    import wave

    rate = 22050
    t = np.arange(int(rate * 0.35)) / rate
    tone = (0.6 * np.sin(2 * np.pi * 1800 * t) * 32767).astype(np.int16)
    path = tempfile.gettempdir() + "/drowsy_beep.wav"
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(tone.tobytes())
    devices = [device] if device else ["plughw:CARD=Headphones,DEV=0", "default"]

    def play():
        for dev in devices:
            try:
                if subprocess.run(["aplay", "-q", "-D", dev, path], stderr=subprocess.DEVNULL).returncode == 0:
                    return
            except FileNotFoundError:  # aplay missing: sudo apt install alsa-utils
                break
        time.sleep(0.35)

    return play


class BoardLed:
    """RASPBERRY PI: the board's own green ACT LED as a temporary alert light. It needs write access to
    /sys/class/leds/ACT (README: sudo chmod, or the udev rule). Restores normal SD-card blinking on close."""

    def __init__(self):
        from pathlib import Path
        self.dir = next((d for d in (Path("/sys/class/leds/ACT"), Path("/sys/class/leds/led0")) if d.exists()), None)
        self.ok = False
        if self.dir is None:
            print("Board LED not found; skipping it.")
            return
        try:
            (self.dir / "trigger").write_text("none")
            (self.dir / "brightness").write_text("0")
            self.ok = True
        except PermissionError:
            print("No permission for the board LED. Run once: "
                  f"sudo chmod a+w {self.dir}/trigger {self.dir}/brightness")

    def set(self, on):
        if self.ok:
            (self.dir / "brightness").write_text("1" if on else "0")

    def close(self):
        if self.ok:
            (self.dir / "brightness").write_text("0")
            (self.dir / "trigger").write_text("mmc0")


class AlertOutputs:
    """Buzzer GPIO17, LED GPIO27, vibration motor GPIO22 (Figure 3.4). Without GPIO hardware, for example
    on a laptop, it prints and beeps instead so the rest of the system can still be tested.
    board_led and jack_beep are temporary stand-ins on the Pi until the buzzer and LED are wired."""

    def __init__(self, sound=True, board_led=False, jack_beep=False, audio_device=None):
        # RASPBERRY PI: gpiozero drives the buzzer, LED and motor only on the Pi. On a laptop the
        # import or pin setup fails, and alerts are printed and beeped instead (below).
        try:
            from gpiozero import OutputDevice
            self.devices = [OutputDevice(p) for p in (C.BUZZER_PIN, C.LED_PIN, C.MOTOR_PIN)]
        except Exception as err:  # gpiozero raises several types when no hardware is present
            print(f"GPIO not available ({type(err).__name__}), alerts will print and beep on this computer.")
            self.devices = []
        if jack_beep:
            self.beeper = LaptopBeeper(jack_beep_player(audio_device))
        else:
            self.beeper = LaptopBeeper() if sound and not self.devices else None
        self.board_led = BoardLed() if board_led else None
        self.active = False

    def set(self, on, urgent=None):
        """on: an alert is active (LED). urgent: the driver must act now (buzzer, motor, beep).
        Without urgent, both follow on, as before."""
        urgent = on if urgent is None else (on and urgent)
        if self.devices:
            buzzer, led, motor = self.devices
            led.on() if on else led.off()
            for device in (buzzer, motor):
                device.on() if urgent else device.off()
        if self.board_led:
            self.board_led.set(on)
        if self.beeper:
            self.beeper.on.set() if urgent else self.beeper.on.clear()
        if on != self.active and (not self.devices or self.board_led or self.beeper):
            print("ALERT ON" if on else "alert off")
        self.active = on

    def close(self):
        self.set(False)
        if self.beeper:
            self.beeper.close()
        if self.board_led:
            self.board_led.close()


class RecordBuilder:
    """Summarises frames into one behaviour record per UPLOAD_INTERVAL_S (proposal 3.7.3)."""

    def __init__(self, driver, session):
        self.driver, self.session = driver, session
        self._reset()

    def _reset(self):
        self.ear, self.drowsy = [], []
        self.alerts = 0
        self.was_alert = False
        self.started = None

    def add(self, t, ear, state):
        if self.started is None:
            self.started = t
        if ear is not None and np.isfinite(ear):
            self.ear.append(ear)
        self.drowsy.append(state["alert"])
        if state["alert"] and not self.was_alert:
            self.alerts += 1
        self.was_alert = state["alert"]

    def ready(self, t):
        return self.started is not None and t - self.started >= C.UPLOAD_INTERVAL_S

    def build(self, monitor, wall_time):
        mean_ear = float(np.mean(self.ear)) if self.ear else None
        f = monitor.features
        record = {"ts": wall_time, "driver": self.driver, "session": self.session, "ear": mean_ear,
                  "ear_ratio": mean_ear / monitor.baseline if mean_ear else None,
                  "baseline": monitor.baseline, "threshold": monitor.threshold,
                  "perclos": f.get("a_perclos", 0.0), "blink_rate": f.get("a_blink_rate", 0.0),
                  "blink_dur": f.get("a_blink_dur", 0.0), "longest_closure": f.get("a_longest_closure", 0.0),
                  "drowsy_frac": float(np.mean(self.drowsy)) if self.drowsy else 0.0,
                  "svm_result": monitor.svm_result, "alerts": self.alerts}
        self._reset()
        return record


class Uploader:
    # RASPBERRY PI: on the Pi this sends records over the car's mobile connection. On a laptop it
    # works the same way, sending to a local server such as http://127.0.0.1:5000/api/records.
    """Saves records in local SQLite first, then uploads in the background. Detection and
    alerts never wait for the network, and nothing is lost when the connection drops."""

    def __init__(self, db_path, url=None, api_key=None, interval=5.0):
        self.db_path, self.url, self.api_key, self.interval = db_path, url, api_key, interval
        with sqlite3.connect(db_path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        self._stop = threading.Event()
        self._thread = None
        if url:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def save(self, record):
        with sqlite3.connect(self.db_path) as db:
            db.execute("INSERT INTO outbox (body) VALUES (?)", (json.dumps(record),))

    def flush_once(self):
        """Send up to 100 saved records. Returns how many were accepted by the server."""
        import requests
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute("SELECT id, body FROM outbox ORDER BY id LIMIT 100").fetchall()
        if not rows:
            return 0
        reply = requests.post(self.url, json=[json.loads(r[1]) for r in rows],
                              headers={"X-API-Key": self.api_key}, timeout=10)
        reply.raise_for_status()
        with sqlite3.connect(self.db_path) as db:
            db.executemany("DELETE FROM outbox WHERE id = ?", [(r[0],) for r in rows])
        return len(rows)

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.flush_once()
            except Exception as err:  # offline is normal in a car; records wait for the next try
                print(f"Upload postponed: {type(err).__name__}")

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self.url:
            try:
                self.flush_once()
            except Exception:
                pass


class LatencyLog:
    """Times frame capture to alert decision (proposal 3.8.2)."""

    def __init__(self):
        self.frame_ms, self.alert_ms = [], []

    def add(self, started, new_alert):
        ms = (time.perf_counter() - started) * 1000
        self.frame_ms.append(ms)
        if new_alert:
            self.alert_ms.append(ms)

    def summary(self):
        if not self.frame_ms:
            return {}
        data = np.array(self.frame_ms)
        result = {"frames": len(data), "mean_ms": float(data.mean()), "p95_ms": float(np.percentile(data, 95)),
                  "max_ms": float(data.max()), "alerts_measured": len(self.alert_ms),
                  "target_ms": C.TARGETS["latency_ms"]}
        if self.alert_ms:
            result["alert_mean_ms"] = float(np.mean(self.alert_ms))
            result["alert_max_ms"] = float(np.max(self.alert_ms))
        return result
