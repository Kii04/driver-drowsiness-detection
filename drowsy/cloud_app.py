"""Cloud analytics layer: receives behaviour records, stores them, and serves two dashboards.

Two kinds of client:
  devices  POST /api/records with the X-API-Key header. In the final system this is the Raspberry Pi;
           for now it is the laptop runtime (09) or the benchmark replay (10).
  people   log in with a username and password. Admins see every driver and manage accounts;
           drivers see only their own data.
"""
import hmac
import re
import secrets
import sqlite3
import time
from functools import wraps

import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import config as C
from drowsy.forecast import Scaler, advice

COLUMNS = ["ts", "driver", "session", "ear", "ear_ratio", "baseline", "threshold", "perclos",
           "blink_rate", "blink_dur", "longest_closure", "drowsy_frac", "svm_result", "alerts", "source"]
SOURCES = ("device", "replay")  # replay = benchmark data standing in for the Raspberry Pi
ROLES = ("admin", "driver")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

SCHEMA = """CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, driver TEXT NOT NULL, session TEXT NOT NULL,
    ear REAL, ear_ratio REAL, baseline REAL, threshold REAL, perclos REAL, blink_rate REAL,
    blink_dur REAL, longest_closure REAL, drowsy_frac REAL, svm_result INTEGER, alerts INTEGER,
    source TEXT NOT NULL DEFAULT 'device',
    UNIQUE (driver, session, ts));
CREATE INDEX IF NOT EXISTS idx_driver_ts ON records (driver, ts);
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'driver')), driver TEXT, created REAL NOT NULL);"""


def init_db(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(records)")]
        if "source" not in cols:  # databases made before the dashboards were added
            conn.execute("ALTER TABLE records ADD COLUMN source TEXT NOT NULL DEFAULT 'device'")


def add_user(db_path, username, password, role, driver=None):
    """Create an account. Raises ValueError with a readable message if anything is wrong."""
    username, driver = (username or "").strip(), (driver or "").strip() or None
    if not NAME_RE.match(username):
        raise ValueError("Username must be 3 to 32 letters, digits, dots, dashes or underscores.")
    if role not in ROLES:
        raise ValueError("Role must be admin or driver.")
    if role == "driver" and not driver:
        raise ValueError("A driver account needs the driver ID its data is recorded under.")
    if len(password or "") < 8:
        raise ValueError("Password must be at least 8 characters.")
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        try:
            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                         (username, generate_password_hash(password), role,
                          driver if role == "driver" else None, time.time()))
        except sqlite3.IntegrityError:
            raise ValueError(f"The username {username} already exists.") from None


def count_admins(db_path):
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]


def load_lstm_predictor():
    """Returns predict(sequence) -> probability, or None when no forecasting model exists.

    1. models/lstm.keras: trained by Step 7 on sessions logged by the devices (the final model).
    2. models/lstm_benchmark.keras: trained by Step 11 on UTA-RLDD. Used until Step 7 has real
       sessions; the dashboard labels its forecasts as indicative (test AUC in lstm_benchmark.json).
    The predictor carries .source ("logged" or "benchmark") and .note for the dashboard.
    """
    import json
    logged = (C.MODEL_DIR / "lstm.keras", C.MODEL_DIR / "lstm_scaler.json")
    bench = (C.MODEL_DIR / "lstm_benchmark.keras", C.MODEL_DIR / "lstm_benchmark_scaler.json")
    if all(f.exists() for f in logged):
        model_file, scaler_file, source = *logged, "logged"
    elif all(f.exists() for f in bench):
        model_file, scaler_file, source = *bench, "benchmark"
    else:
        if bench[0].exists():
            print("Found lstm_benchmark.keras but not its scaler. Run: python 13_export_lstm_scaler.py")
        return None
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow is not installed, so the dashboard runs without forecasts.")
        return None
    model = tf.keras.models.load_model(model_file)
    scaling = json.loads(scaler_file.read_text())
    if "mean" in scaling:  # Step 11 standardises with the training mean and standard deviation
        mean, std = np.asarray(scaling["mean"], np.float32), np.asarray(scaling["std"], np.float32)
        transform = lambda seq: ((seq - mean) / std).astype(np.float32)
    else:
        transform = Scaler(scaling["low"], scaling["high"]).transform

    def predict(seq):
        return float(model(transform(seq[np.newaxis]), training=False).numpy()[0, 0])

    predict.source = source
    note = "Forecast model trained on driving sessions logged by the devices."
    if source == "benchmark":
        note = "Forecast model trained on the UTA-RLDD benchmark, not yet on real drives: indicative only."
        result = C.OUT_DIR / "lstm_benchmark.json"
        if result.exists():
            auc = json.loads(result.read_text()).get("test", {}).get("lstm_auc")
            if auc is not None:
                note = (f"Forecast model trained on the UTA-RLDD benchmark (test AUC {auc:.2f}), "
                        "not yet on real drives: indicative only.")
    predict.note = note
    print(f"Forecast model loaded: {model_file.name}")
    return predict


def local_hours(ts):
    return pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(C.TIMEZONE).dt.hour


def risk_level(risk):
    if risk is None:
        return "unknown"
    return "high" if risk >= C.RISK_HIGH else "medium" if risk >= C.RISK_MEDIUM else "low"


def create_app(db_path, api_key, predictor=None, secret_key=None):
    app = Flask(__name__, template_folder=str(C.ROOT / "deploy" / "templates"),
                static_folder=str(C.ROOT / "deploy" / "static"))
    app.secret_key = secret_key or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    init_db(db_path)

    # ---------- helpers ----------
    def db():
        if "db" not in g:
            g.db = sqlite3.connect(db_path)
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(_):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    def current_user():
        name = session.get("user")
        if not name:
            return None
        row = db().execute("SELECT username, role, driver FROM users WHERE username = ?", (name,)).fetchone()
        return dict(row) if row else None

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(24)
        return session["csrf"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    def check_csrf():
        sent = request.form.get("csrf", "")
        if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
            abort(400, "Form expired, please reload the page and try again.")

    def login_required(role=None, api=False):
        def wrap(view):
            @wraps(view)
            def inner(*args, **kwargs):
                user = current_user()
                if user is None:
                    return (jsonify(error="login required"), 401) if api else redirect(url_for("login"))
                if role and user["role"] != role:
                    return (jsonify(error="forbidden"), 403) if api else abort(403)
                g.user = user
                return view(*args, **kwargs)
            return inner
        return wrap

    def allowed_driver():
        """The driver an API call may read. Drivers are always limited to their own ID."""
        driver = request.args.get("driver", "")
        if g.user["role"] == "driver":
            if driver and driver != g.user["driver"]:
                abort(403)
            return g.user["driver"]
        return driver

    def driver_records(driver):
        return pd.read_sql_query("SELECT * FROM records WHERE driver = ? ORDER BY ts", db(), params=(driver,))

    forecast_cache = {}  # driver -> (newest record time, result): the model runs only on new data
    model_note = getattr(predictor, "note", None)

    def forecast_for(driver):
        rows = db().execute(
            f"SELECT ts, {','.join(C.LSTM_FEATURES)} FROM records WHERE driver = ? ORDER BY ts DESC LIMIT ?",
            (driver, C.LSTM_SEQ_LEN)).fetchall()
        base = {"risk": None, "level": "unknown", "history": len(rows), "needed": C.LSTM_SEQ_LEN,
                "model_note": model_note}
        if predictor is None:
            return dict(base, advice="No forecasting model is loaded yet. Train one with Step 11 "
                                     "(benchmark) or Step 7 (logged drives), then restart the server.")
        if len(rows) < C.LSTM_SEQ_LEN:
            have = len(rows) * C.UPLOAD_INTERVAL_S / 60
            need = C.LSTM_SEQ_LEN * C.UPLOAD_INTERVAL_S / 60
            return dict(base, advice=f"{advice(None)} The forecast needs {need:.0f} minutes of driving "
                                     f"({have:.1f} min recorded so far).")
        newest = rows[0][0]
        cached = forecast_cache.get(driver)
        if cached and cached[0] == newest:
            return cached[1]
        seq = np.nan_to_num(np.array([tuple(r)[1:] for r in rows[::-1]], dtype=np.float32))
        risk = round(predictor(seq), 3)
        result = dict(base, risk=risk, level=risk_level(risk), advice=advice(risk))
        forecast_cache[driver] = (newest, result)
        return result

    # ---------- device upload ----------
    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/records")
    def add_records():
        # RASPBERRY PI: the Pi's Uploader (drowsy/edge.py) posts here. Until the Pi is ready, the same
        # format comes from 09_edge_runtime.py on the laptop or from 10_replay_benchmark.py.
        sent = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(sent.encode(), api_key.encode()):
            return {"error": "invalid device key"}, 401
        body = request.get_json(silent=True)
        if not isinstance(body, list) or not body:
            return {"error": "send a non-empty JSON list of records"}, 400
        rows = []
        for item in body:
            if not isinstance(item, dict) or item.get("ts") is None or not item.get("driver") or not item.get("session"):
                return {"error": "every record needs ts, driver and session"}, 400
            item = dict(item, source=item.get("source") or "device")
            if item["source"] not in SOURCES:
                return {"error": f"source must be one of {', '.join(SOURCES)}"}, 400
            rows.append([item.get(c) for c in COLUMNS])
        marks = ",".join("?" * len(COLUMNS))
        # INSERT OR IGNORE makes retries safe when the car's connection drops mid-upload.
        db().executemany(f"INSERT OR IGNORE INTO records ({','.join(COLUMNS)}) VALUES ({marks})", rows)
        db().commit()
        return {"received": len(rows)}, 201

    # ---------- login ----------
    def sign_in(portal):
        """portal: "driver", "admin", or None for the shared /login form. Each portal accepts only
        its own role, so a driver cannot sign in through the admin page and the other way round."""
        error = None
        if request.method == "POST":
            check_csrf()
            row = db().execute("SELECT username, password_hash, role FROM users WHERE username = ?",
                               (request.form.get("username", "").strip(),)).fetchone()
            if row and check_password_hash(row["password_hash"], request.form.get("password", "")):
                if portal and row["role"] != portal:
                    error = ("This is the driver portal. Admin accounts sign in at Fleet Control."
                             if portal == "driver" else
                             "Fleet Control is for administrators. Drivers sign in at the driver portal.")
                else:
                    session.clear()
                    session["user"] = row["username"]
                    return redirect(url_for("home"))
            else:
                error = "Wrong username or password."
        template = {"driver": "login_driver.html", "admin": "login_admin.html"}.get(portal, "login_driver.html")
        if portal is None and request.method == "GET":
            template = "login.html"
        return render_template(template, error=error, no_admin=count_admins(db_path) == 0)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        return sign_in(None)

    @app.route("/login/driver", methods=["GET", "POST"])
    def login_driver():
        return sign_in("driver")

    @app.route("/login/admin", methods=["GET", "POST"])
    def login_admin():
        return sign_in("admin")

    @app.post("/logout")
    @login_required()
    def logout():
        check_csrf()
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    @login_required()
    def home():
        return redirect(url_for("admin_page" if g.user["role"] == "admin" else "driver_page"))

    # ---------- pages ----------
    @app.get("/admin")
    @login_required(role="admin")
    def admin_page():
        users = db().execute("SELECT username, role, driver, created FROM users ORDER BY role, username").fetchall()
        return render_template("admin.html", user=g.user, users=users)

    @app.get("/admin/drivers/<driver>")
    @login_required(role="admin")
    def admin_driver_page(driver):
        return render_template("driver.html", user=g.user, driver=driver, admin_view=True)

    @app.get("/driver")
    @login_required(role="driver")
    def driver_page():
        return render_template("driver.html", user=g.user, driver=g.user["driver"], admin_view=False)

    @app.post("/admin/users")
    @login_required(role="admin")
    def create_user():
        check_csrf()
        try:
            add_user(db_path, request.form.get("username"), request.form.get("password"),
                     request.form.get("role"), request.form.get("driver"))
            flash(f"Account {request.form.get('username').strip()} created.", "ok")
        except ValueError as err:
            flash(str(err), "error")
        return redirect(url_for("admin_page") + "#accounts")

    @app.post("/admin/users/<username>/delete")
    @login_required(role="admin")
    def delete_user(username):
        check_csrf()
        if username == g.user["username"]:
            flash("You cannot delete the account you are logged in with.", "error")
        else:
            db().execute("DELETE FROM users WHERE username = ?", (username,))
            db().commit()
            flash(f"Account {username} deleted.", "ok")
        return redirect(url_for("admin_page") + "#accounts")

    @app.post("/admin/replay/delete")
    @login_required(role="admin")
    def delete_replay():
        check_csrf()
        removed = db().execute("DELETE FROM records WHERE source = 'replay'").rowcount
        db().commit()
        flash(f"Removed {removed} replayed benchmark records.", "ok")
        return redirect(url_for("admin_page"))

    # ---------- data API ----------
    @app.get("/api/fleet")
    @login_required(role="admin", api=True)
    def fleet():
        df = pd.read_sql_query("SELECT * FROM records ORDER BY ts", db())
        if df.empty:
            return jsonify(drivers=[], totals={"drivers": 0, "sessions": 0, "hours": 0, "alerts": 0},
                           alerts_by_hour={str(h): 0 for h in range(24)}, events=[], sources={})
        drivers = []
        for name, part in df.groupby("driver"):
            hours = len(part) * C.UPLOAD_INTERVAL_S / 3600
            recent = part.tail(30)
            drivers.append({
                "driver": name, "sessions": int(part.session.nunique()), "hours": round(hours, 2),
                "alerts": int(part.alerts.sum()),
                "alerts_per_hour": round(part.alerts.sum() / hours, 1) if hours else 0.0,
                "recent_perclos": round(float(recent.perclos.mean()), 3),
                "last_seen": float(part.ts.max()),
                "replay": bool((part.source == "replay").any()),
                **{k: v for k, v in forecast_for(name).items() if k in ("risk", "level")},
            })
        by_hour = df.groupby(local_hours(df.ts)).alerts.sum()
        events = df[df.alerts > 0].tail(50)
        return jsonify(
            drivers=sorted(drivers, key=lambda d: -d["alerts_per_hour"]),
            totals={"drivers": len(drivers), "sessions": int(df.groupby("driver").session.nunique().sum()),
                    "hours": round(len(df) * C.UPLOAD_INTERVAL_S / 3600, 1), "alerts": int(df.alerts.sum())},
            alerts_by_hour={str(h): int(by_hour.get(h, 0)) for h in range(24)},
            events=events[["ts", "driver", "session", "perclos", "longest_closure", "alerts"]].round(3).to_dict("records"),
            sources=df.source.value_counts().to_dict(), model_note=model_note)

    def nulls(series):
        return [None if pd.isna(v) else float(v) for v in series.round(4)]

    @app.get("/api/summary")
    @login_required(api=True)
    def summary():
        driver = allowed_driver()
        df = driver_records(driver)
        if df.empty:
            return {"error": "no records for this driver yet"}, 404
        chosen = request.args.get("session") or df.session.iloc[-1]
        trend = df[df.session == chosen]
        by_hour = df.groupby(local_hours(df.ts)).alerts.sum()
        hours = len(df) * C.UPLOAD_INTERVAL_S / 3600
        return jsonify({
            "driver": driver, "session": chosen,
            "sessions": int(df.session.nunique()),
            "driving_minutes": round(hours * 60, 1),
            "total_alerts": int(df.alerts.sum()),
            "alerts_per_hour": round(df.alerts.sum() / hours, 1) if hours else 0.0,
            "replay": bool((df.source == "replay").any()),
            # A record with no face visible has an empty EAR. It is sent as null, because NaN is not
            # valid JSON and would stop the browser from drawing the whole page.
            "trend": {"t": trend.ts.tolist(), "ear": nulls(trend.ear), "threshold": nulls(trend.threshold),
                      "perclos": nulls(trend.perclos), "alerts": trend.alerts.fillna(0).astype(int).tolist()},
            "alerts_by_hour": {str(h): int(by_hour.get(h, 0)) for h in range(24)},
            "events": df[df.alerts > 0].tail(50)[["ts", "session", "perclos", "longest_closure", "alerts"]]
            .round(3).to_dict("records"),
        })

    @app.get("/api/sessions")
    @login_required(api=True)
    def sessions():
        df = driver_records(allowed_driver())
        out = []
        for name, part in df.groupby("session", sort=False):
            out.append({"session": name, "start": float(part.ts.min()),
                        "minutes": round(len(part) * C.UPLOAD_INTERVAL_S / 60, 1),
                        "alerts": int(part.alerts.sum()), "perclos": round(float(part.perclos.mean()), 3),
                        "longest_closure": round(float(part.longest_closure.max()), 2),
                        "source": part.source.iloc[0]})
        return jsonify(sorted(out, key=lambda s: -s["start"]))

    @app.get("/api/forecast")
    @login_required(api=True)
    def forecast():
        return jsonify(forecast_for(allowed_driver()))

    @app.get("/api/drivers")
    @login_required(role="admin", api=True)
    def drivers():
        return jsonify([r[0] for r in db().execute("SELECT DISTINCT driver FROM records ORDER BY driver")])

    return app
