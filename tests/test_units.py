"""Unit tests. Run with: python -m pytest tests -q"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from drowsy.cloud_app import add_user, count_admins, create_app
from drowsy.ear import LEFT_EYE, RIGHT_EYE, adaptive_threshold, baseline_from_alert, ear_from_landmarks, eye_aspect_ratio
from drowsy.edge import DrowsinessMonitor, RecordBuilder, Uploader
from drowsy.features import closure_runs, window_features
from drowsy.forecast import Scaler, advice, make_sequences
from drowsy.labels import infer_label, infer_subject, label_from_text
from drowsy.preprocess import letterbox
from drowsy.splits import group_split


def test_ear_known_value():
    pts = np.array([(0, 0), (2, -1), (4, -1), (6, 0), (4, 1), (2, 1)], float)
    assert eye_aspect_ratio(pts) == pytest.approx((2 + 2) / (2 * 6))


def test_ear_is_not_changed_by_uniform_scale():
    pts = np.array([(0, 0), (2, -1), (4, -1), (6, 0), (4, 1), (2, 1)], float)
    assert eye_aspect_ratio(pts * 3.7) == pytest.approx(eye_aspect_ratio(pts))


def test_landmark_indices_are_the_six_eye_points():
    lm = np.zeros((478, 2))
    lm[RIGHT_EYE] = [(0, 0), (2, -1), (4, -1), (6, 0), (4, 1), (2, 1)]
    lm[LEFT_EYE] = [(0, 0), (2, -2), (4, -2), (6, 0), (4, 2), (2, 2)]
    right, left, mean = ear_from_landmarks(lm)
    assert right == pytest.approx(1 / 3) and left == pytest.approx(2 / 3) and mean == pytest.approx(0.5)


def test_baseline_ignores_blinks():
    values = [0.30] * 90 + [0.08] * 10
    assert baseline_from_alert(values) == pytest.approx(0.30)
    assert adaptive_threshold(0.30) == pytest.approx(0.225)


@pytest.mark.parametrize("text,expected", [
    ("Drowsy", "drowsy"), ("NotDrowsy", "alert"), ("Non Drowsy", "alert"), ("non_drowsy", "alert"),
    ("sleepy", "drowsy"), ("awake", "alert"), ("Closed_Eyes", "drowsy"), ("Open_Eyes", "alert"),
    ("nonsleepyCombination", "alert"), ("sleepyCombination", "drowsy"), ("low_vigilant", "low_vigilant"),
    ("glasses", None)])
def test_labels(text, expected):
    assert label_from_text(text) == expected


def test_uta_names_and_subject(tmp_path):
    root = tmp_path
    assert infer_label(root / "Fold1" / "07" / "10.mov", root) == "drowsy"
    assert infer_label(root / "Fold1" / "07" / "0.mp4", root) == "alert"
    assert infer_subject(root / "Fold1" / "07" / "10.mov", root) == "07"
    assert infer_subject(root / "001" / "glasses" / "001_glasses_mix.avi", root) == "s001"
    assert infer_subject(root / "Drowsy" / "A0123.png", root) == "a"


def test_split_never_shares_a_subject():
    groups = np.repeat([f"s{i}" for i in range(20)], 50)
    labels = np.tile([0] * 25 + [1] * 25, 20)
    split = group_split(groups, labels)
    table = pd.DataFrame({"g": groups, "s": split})
    assert table.groupby("g").s.nunique().max() == 1
    assert {"train", "val", "test"} == set(split)
    assert (split == "train").mean() == pytest.approx(0.7, abs=0.05)


def test_letterbox_keeps_shape_of_eye():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[500:580, 900:1020] = 255     # 120 x 80
    out = letterbox(frame)
    ys, xs = np.where(out[..., 0] > 127)
    assert out.shape[:2] == (480, 640)
    assert (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1) == pytest.approx(1.5, abs=0.08)


def test_closure_runs_and_gap():
    t = np.arange(0, 3, 0.1)
    closed = (t >= 1.0) & (t < 1.3)
    assert closure_runs(t, closed) == pytest.approx([0.3], abs=1e-6)
    t2 = np.array([0, .1, .2, 2.0, 2.1])       # face lost between .2 and 2.0
    assert len(closure_runs(t2, np.ones(5, bool))) == 2


def test_adaptive_differs_from_fixed_for_narrow_eyes():
    t = np.arange(0, 40, 1 / 15)
    ear = np.full(t.shape, 0.22)     # narrow eyes, fully alert
    f = window_features(t, ear, np.zeros(t.shape), baseline=0.22)
    assert f["a_perclos"] == 0.0     # adaptive threshold 0.165: open
    assert f["f_perclos"] == 1.0     # fixed 0.25: wrongly closed. This is the proposal's argument.


def feed(mon, seconds, ear, start=0.0):
    state = None
    for i in range(int(seconds * 15)):
        state = mon.update(start + i / 15, ear)
    return state


def test_monitor_calibrates_then_rule_alert_after_two_seconds():
    mon = DrowsinessMonitor()
    assert feed(mon, C.CALIBRATION_SECONDS, 0.30)["status"] == "calibrating"
    state = mon.update(C.CALIBRATION_SECONDS + 0.01, 0.30)
    assert mon.calibrated and mon.baseline == pytest.approx(0.30)
    start = C.CALIBRATION_SECONDS + 1
    assert not feed(mon, 1.0, 0.10, start)["alert"]
    state = feed(mon, 1.5, 0.10, start + 1.0)
    assert state["alert"] and state["reason"] == "rule"
    assert not mon.update(start + 2.6, 0.30)["alert"]


def test_monitor_ignores_a_normal_blink():
    mon = DrowsinessMonitor()
    feed(mon, C.CALIBRATION_SECONDS + 1, 0.30)
    assert not feed(mon, 0.3, 0.10, C.CALIBRATION_SECONDS + 2)["alert"]


def test_monitor_reports_no_face():
    mon = DrowsinessMonitor()
    feed(mon, C.CALIBRATION_SECONDS + 1, 0.30)
    assert mon.update(C.CALIBRATION_SECONDS + 2, None)["status"] == "no_face"


def records(n, drowsy_from):
    return pd.DataFrame({"ear_ratio": np.ones(n), "perclos": np.zeros(n), "blink_rate": np.zeros(n),
                         "blink_dur": np.zeros(n),
                         "drowsy_frac": (np.arange(n) >= drowsy_from).astype(float)})


def test_sequences_look_ahead_only():
    X, y = make_sequences(records(100, drowsy_from=70), seq_len=30, horizon=30)
    assert X.shape == (41, 30, 5)
    # first sequence ends at record 30 and sees 30..59, none drowsy
    assert y[0] == 0
    # sequence ending at 40 sees 40..69, still none; ending at 41 sees record 70
    assert y[10] == 0 and y[11] == 1


def test_scaler_uses_training_range():
    scaler = Scaler.fit(np.array([[[0.0, 10.0]], [[1.0, 20.0]]]))
    assert scaler.transform(np.array([[[2.0, 15.0]]])).tolist() == [[[1.0, 0.5]]]


def test_advice_levels():
    assert "High" in advice(0.9) and "Moderate" in advice(0.5) and "Low" in advice(0.1)


def make_record(ts, session="s1", alerts=0, driver="P01", source=None):
    r = {"ts": ts, "driver": driver, "session": session, "ear": 0.28, "ear_ratio": 0.95, "baseline": 0.3,
         "threshold": 0.225, "perclos": 0.1, "blink_rate": 15, "blink_dur": 0.2, "longest_closure": 0.3,
         "drowsy_frac": 0.0, "svm_result": 0, "alerts": alerts}
    if source:
        r["source"] = source
    return r


KEY = {"X-API-Key": "secret"}


@pytest.fixture
def app_db(tmp_path):
    db = str(tmp_path / "c.db")
    add_user(db, "boss", "password1", "admin")
    add_user(db, "ali", "password2", "driver", "P01")
    app = create_app(db, "secret", predictor=lambda seq: 0.8, secret_key="test")
    return app, db


def login(client, name, password):
    client.get("/login")
    with client.session_transaction() as s:
        token = s["csrf"]
    return client.post("/login", data={"csrf": token, "username": name, "password": password})


def csrf(client):
    with client.session_transaction() as s:
        return s["csrf"]


def test_account_rules(tmp_path):
    db = str(tmp_path / "a.db")
    for args in [("ab", "password1", "admin"), ("good", "short", "admin"), ("good", "password1", "boss"),
                 ("good", "password1", "driver", "")]:
        with pytest.raises(ValueError):
            add_user(db, *args)
    add_user(db, "good", "password1", "admin")
    with pytest.raises(ValueError):
        add_user(db, "good", "password1", "admin")
    assert count_admins(db) == 1


def test_device_upload_needs_key_and_valid_records(app_db):
    client = app_db[0].test_client()
    assert client.post("/api/records", json=[make_record(1)]).status_code == 401
    assert client.post("/api/records", json={"a": 1}, headers=KEY).status_code == 400
    assert client.post("/api/records", json=["x"], headers=KEY).status_code == 400
    assert client.post("/api/records", json=[{"ts": 1}], headers=KEY).status_code == 400
    assert client.post("/api/records", json=[make_record(1, source="hack")], headers=KEY).status_code == 400
    assert client.get("/health").status_code == 200


def test_pages_need_login(app_db):
    client = app_db[0].test_client()
    assert client.get("/").status_code == 302
    assert client.get("/admin").status_code == 302
    assert client.get("/api/fleet").status_code == 401
    assert client.get("/api/summary?driver=P01").status_code == 401


def test_login_rejects_wrong_password_and_missing_csrf(app_db):
    client = app_db[0].test_client()
    assert b"Wrong username or password" in login(client, "boss", "nope").data
    assert client.post("/login", data={"username": "boss", "password": "password1"}).status_code == 400


def test_driver_sees_only_own_data(app_db):
    client = app_db[0].test_client()
    client.post("/api/records", json=[make_record(1000 + i * 10) for i in range(5)], headers=KEY)
    client.post("/api/records", json=[make_record(1000, driver="P02", alerts=1)], headers=KEY)
    assert login(client, "ali", "password2").headers["Location"].endswith("/")
    assert client.get("/").headers["Location"].endswith("/driver")
    assert client.get("/driver").status_code == 200
    assert client.get("/api/summary").get_json()["driver"] == "P01"
    assert client.get("/api/summary?driver=P02").status_code == 403
    assert client.get("/api/fleet").status_code == 403
    assert client.get("/admin").status_code == 403


def test_admin_fleet_driver_views_and_forecast(app_db):
    client = app_db[0].test_client()
    client.post("/api/records", json=[make_record(1000 + i * 10) for i in range(29)], headers=KEY)
    login(client, "boss", "password1")
    assert client.get("/api/forecast?driver=P01").get_json()["risk"] is None
    client.post("/api/records", json=[make_record(5000, alerts=2)], headers=KEY)
    client.post("/api/records", json=[make_record(5000, alerts=2)], headers=KEY)  # retry must not duplicate
    client.post("/api/records", json=[make_record(9000, session="s2", driver="P02", source="replay")], headers=KEY)
    fleet = client.get("/api/fleet").get_json()
    assert fleet["totals"] == {"drivers": 2, "sessions": 2, "hours": 0.1, "alerts": 2}
    assert fleet["drivers"][0]["driver"] == "P01" and fleet["drivers"][0]["level"] == "high"
    assert fleet["sources"] == {"device": 30, "replay": 1}
    summary = client.get("/api/summary?driver=P01").get_json()
    assert summary["total_alerts"] == 2 and summary["sessions"] == 1 and len(summary["events"]) == 1
    assert len(summary["trend"]["t"]) == 30
    assert client.get("/api/sessions?driver=P01").get_json()[0]["alerts"] == 2
    forecast = client.get("/api/forecast?driver=P01").get_json()
    assert forecast["risk"] == 0.8 and "High" in forecast["advice"]
    for url in ("/admin", "/admin/drivers/P01"):
        page = client.get(url)
        assert page.status_code == 200 and b"Driver Fatigue Monitor" in page.data


def test_admin_manages_accounts_and_replay_data(app_db):
    app, db = app_db
    client = app.test_client()
    client.post("/api/records", json=[make_record(1, source="replay"), make_record(2)], headers=KEY)
    login(client, "boss", "password1")
    client.get("/admin")  # rendering a page issues the form token, as in a browser
    client.post("/admin/users", data={"csrf": csrf(client), "username": "siti", "password": "password3",
                                      "role": "driver", "driver": "P02"})
    client.post("/admin/users", data={"csrf": csrf(client), "username": "x", "password": "password3", "role": "driver"})
    names = [r[0] for r in sqlite3.connect(db).execute("SELECT username FROM users")]
    assert "siti" in names and "x" not in names
    client.post("/admin/users/boss/delete", data={"csrf": csrf(client)})
    client.post("/admin/users/siti/delete", data={"csrf": csrf(client)})
    names = [r[0] for r in sqlite3.connect(db).execute("SELECT username FROM users")]
    assert "boss" in names and "siti" not in names
    assert client.post("/admin/replay/delete", data={}).status_code == 400
    client.post("/admin/replay/delete", data={"csrf": csrf(client)})
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1


def test_old_database_gets_source_column(tmp_path):
    db = str(tmp_path / "old.db")
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, ts REAL NOT NULL, driver TEXT NOT NULL, "
                     "session TEXT NOT NULL, ear REAL, ear_ratio REAL, baseline REAL, threshold REAL, perclos REAL, "
                     "blink_rate REAL, blink_dur REAL, longest_closure REAL, drowsy_frac REAL, svm_result INTEGER, "
                     "alerts INTEGER, UNIQUE (driver, session, ts))")
        conn.execute("INSERT INTO records (ts, driver, session) VALUES (1, 'P01', 's')")
    create_app(db, "secret")
    assert sqlite3.connect(db).execute("SELECT source FROM records").fetchone()[0] == "device"


def test_uploader_keeps_records_until_accepted(tmp_path):
    path = str(tmp_path / "out.db")
    up = Uploader(path, url=None)
    up.save(make_record(1))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 1
    up.url = "http://127.0.0.1:9/none"    # nothing is listening
    with pytest.raises(Exception):
        up.flush_once()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 1


def test_alerts_count_once_per_episode():
    builder = RecordBuilder("P01", "s")
    on, off = {"alert": True}, {"alert": False}
    for s in (off, on, on, on, off, on):
        builder.add(0.0, 0.3, s)
    assert builder.alerts == 2


def test_role_portals_accept_only_their_role(app_db):
    client = app_db[0].test_client()
    assert b"Who is signing in?" in client.get("/login").data
    for url, name, pw, ok in [("/login/driver", "boss", "password1", False), ("/login/admin", "ali", "password2", False),
                              ("/login/admin", "boss", "password1", True), ("/login/driver", "ali", "password2", True)]:
        client = app_db[0].test_client()
        client.get(url)
        reply = client.post(url, data={"csrf": csrf(client), "username": name, "password": pw})
        assert (reply.status_code == 302) == ok
        if not ok:
            assert b"portal" in reply.data or b"Fleet Control" in reply.data


def test_forecast_reports_history_needed(app_db):
    client = app_db[0].test_client()
    client.post("/api/records", json=[make_record(1000 + i * 10) for i in range(12)], headers=KEY)
    login(client, "boss", "password1")
    f = client.get("/api/forecast?driver=P01").get_json()
    assert f["risk"] is None and f["history"] == 12 and "2.0 min recorded" in f["advice"]
