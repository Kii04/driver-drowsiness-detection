"""Runs Steps 1 to 6 and 9 as real commands on synthetic images and video, using the stand-in
for MediaPipe. Proves the steps connect. Accuracy here says nothing about real performance."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.make_synthetic import build


def run(*cmd):
    env = dict(os.environ, DROWSY_TEST_BACKEND="tests.fake_backend", PYTHONPATH=str(ROOT))
    result = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-3000:]
    return result.stdout


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    for folder in ("outputs", "models"):
        assert not (ROOT / folder).exists(), f"Move {folder}/ away before running this test"
    build(data)
    logs = {"manifest": run("01_build_manifest.py", "--root", data)}
    logs["eye"] = run("02_train_eye_state.py")
    logs["video"] = run("03_extract_video_features.py")
    logs["video2"] = run("03_extract_video_features.py")
    logs["windows"] = run("04_build_windows.py")
    logs["svm"] = run("05_train_window_svm.py", "--quick")
    logs["eval"] = run("06_evaluate.py")
    logs["replay"] = run("10_replay_benchmark.py", "--out", data / "replay.json")
    logs["replay_file"] = data / "replay.json"
    video = next((data / "UTA-RLDD" / "01").glob("10.avi"))
    logs["edge"] = run("09_edge_runtime.py", "--driver", "T1", "--video", video)
    yield logs
    for folder in ("outputs", "models"):
        shutil.rmtree(ROOT / folder, ignore_errors=True)


def test_manifest_finds_all_inputs(pipeline):
    df = pd.read_csv(ROOT / "outputs/manifest.csv", keep_default_na=False)
    assert set(df.media) == {"image", "video"}
    modes = df[df.media == "image"].groupby("dataset").image_mode.first().to_dict()
    assert modes == {"EyeImages": "eye", "FaceImages": "face"} or modes["FaceImages"] == "face"
    assert not df[df.path.str.contains("NotDrowsy")].label_name.eq("drowsy").any()
    assert df[df.path.str.contains("glasses_mix")].label_name.eq("annotated").all()


def test_images_reach_stage_one(pipeline):
    metrics = json.loads((ROOT / "outputs/eye_state_metrics.json").read_text())
    assert metrics["test"]["samples"] > 0


def test_extraction_resumes(pipeline):
    assert "done already" in pipeline["video2"]


def test_image_model_feeds_video_windows(pipeline):
    windows = pd.read_csv(ROOT / "outputs/windows_split.csv", keep_default_na=False)
    assert windows.eye_prob.nunique() > 1
    assert windows[windows.dataset == "NTHU-DDD"].label_name.nunique() == 2


def test_no_subject_in_two_splits(pipeline):
    windows = pd.read_csv(ROOT / "outputs/windows_split.csv", keep_default_na=False)
    assert windows.groupby("subject").split.nunique().max() == 1
    assert {"train", "val", "test"} <= set(windows.split)


def test_low_vigilant_kept_out_of_training(pipeline):
    windows = pd.read_csv(ROOT / "outputs/windows_split.csv", keep_default_na=False)
    assert windows[windows.label_name == "low_vigilant"].y.isna().all() or \
           windows[windows.label_name == "low_vigilant"].y.astype(str).eq("").all()


def test_evaluation_written(pipeline):
    results = json.loads((ROOT / "outputs/evaluation.json").read_text())
    assert set(results["variants"]) == {"adaptive_plus_eye", "adaptive", "fixed"}
    assert (ROOT / "outputs/confusion_matrix.png").stat().st_size > 1000


def test_edge_detects_and_logs(pipeline):
    assert "Baseline EAR" in pipeline["edge"]
    assert "drowsiness alert" in pipeline["edge"]
    assert list((ROOT / "outputs").glob("latency_*.json"))


def test_replay_feeds_the_dashboards(pipeline, tmp_path):
    from drowsy.cloud_app import add_user, create_app
    records = json.loads(pipeline["replay_file"].read_text())
    assert records and {r["source"] for r in records} == {"replay"}
    assert all(r["ts"] and r["driver"] and r["session"] for r in records)
    db = str(tmp_path / "c.db")
    add_user(db, "boss", "password1", "admin")
    client = create_app(db, "k", secret_key="t").test_client()
    assert client.post("/api/records", json=records, headers={"X-API-Key": "k"}).status_code == 201
    client.get("/login")
    with client.session_transaction() as s:
        token = s["csrf"]
    client.post("/login", data={"csrf": token, "username": "boss", "password": "password1"})
    fleet = client.get("/api/fleet").get_json()
    assert fleet["totals"]["drivers"] == len({r["driver"] for r in records})
    assert fleet["totals"]["alerts"] == sum(r["alerts"] for r in records) > 0
