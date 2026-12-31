# Driver Drowsiness Detection: code, step by step

Implements Chapter 3 of the proposal, with the image and video pipeline from the Chapter 3 amendment.

```
IMAGES -> Stage 1: eye-state SVM --------+
                                         v
VIDEO  -> EAR + eye crops -> windows -> Stage 2: drowsiness SVM -> buzzer, LED, motor
                                                  |
                               behaviour records  v
                                       Flask cloud + LSTM forecast + dashboard
```

| Step | Run on | File | Thesis section | Result |
| --- | --- | --- | --- | --- |
| 0 | Laptop | Setup below | 3.13 | Environment ready |
| 1 | Laptop | `01_build_manifest.py` | 3.4 | `outputs/manifest.csv` |
| 2 | Laptop | `02_train_eye_state.py` | 3.7.2 | Stage 1 model |
| 3 | Laptop | `03_extract_video_features.py` | 3.5.1 to 3.5.3 | Per-frame EAR tables |
| 4 | Laptop | `04_build_windows.py` | 3.5.3, 3.5.4 | `outputs/windows.csv` |
| 5 | Laptop | `05_train_window_svm.py` | 3.5.5, 3.7.2 | Stage 2 models |
| 6 | Laptop | `06_evaluate.py` | 3.8.1, 3.8.4 | Chapter 4 tables, confusion matrix |
| 7 | Laptop or cloud, **after Step 9** | `07_train_lstm.py` | 3.7.4, 3.8.3 | Fatigue forecast |
| 8 | Cloud | `08_cloud_server.py` | 3.7.3, 3.9.3 | Admin and driver dashboards, API |
| 10 | Laptop | `10_replay_benchmark.py` | Stand-in for the Pi | Benchmark data on the dashboards |
| 9 | Raspberry Pi | `09_edge_runtime.py` | 3.7.5, 3.8.2, 3.10 | Live detection, latency |

Work in the order 0 to 6, then 8, 9 and finally 7, because the LSTM learns from the records the Pi uploads.

## Step 0: setup

Use Python 3.10 or 3.11.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-laptop.txt
python -m pytest tests/test_units.py -q
```

Check which MediaPipe interface you received:

```bash
python -c "import mediapipe as mp; print(mp.__version__, hasattr(mp, 'solutions'))"
```

If it prints `False`, download Google's model into `models/` (no action is needed if it prints `True`):

```bash
mkdir -p models
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### Put your data here

Each folder directly under `data/` is treated as one dataset:

```
data/
  UTA-RLDD/Fold1_part1/01/0.mov        0 = alert, 5 = low vigilant, 10 = drowsy
  NTHU-DDD/001/glasses/001_glasses_mix.avi
  NTHU-DDD/001/glasses/001_glasses_mix_drowsiness.txt
  MyImages/awake/A0001.png             folder name gives the label
  MyImages/sleepy/A0002.png
  Live/P01/alert/clip1.mp4             your own recordings
  Live/P01/drowsy/clip1.mp4
```

Recognised folder words include `alert, awake, open, notdrowsy` and `drowsy, sleepy, closed`.
Add others in `config.py`.

## Step 1: list the data

```bash
python 01_build_manifest.py
```

Read the printed summary carefully:

- **Does it find video?** Stage 2 needs video. If you only have images, get the original dataset videos or record your own.
- **Does each image dataset say `face` or `eye`?** `face` means Face Mesh found faces. `eye` means crops only.
- **Do the counts match the dataset?** Open `outputs/manifest.csv` and correct wrong labels or subjects by hand.

## Step 2: train Stage 1 from images

```bash
python 02_train_eye_state.py
```

Skip this if you have no images. Later steps still run, and `adaptive_plus_eye` then equals `adaptive`.

## Step 3: extract features from video

Try a short run first, then delete `outputs/frames/` and run the full version:

```bash
python 03_extract_video_features.py --max-seconds 60
python 03_extract_video_features.py
```

UTA-RLDD is about 30 hours of video, so a full run can take many hours. You can stop and rerun: finished videos are skipped.

If you retrain Stage 1 afterwards, delete `outputs/frames/` and repeat this step.

## Step 4: build windows

```bash
python 04_build_windows.py
```

## Step 5: train Stage 2

```bash
python 05_train_window_svm.py --quick    # trial run
python 05_train_window_svm.py            # full grid search for the thesis
```

Tune `ADAPTIVE_K` in `config.py` using validation results only. Changing it requires rerunning Steps 4 and 5.

## Step 6: evaluate once

```bash
python 06_evaluate.py
```

Use `outputs/evaluation.md`, `evaluation.json` and `confusion_matrix.png` in Chapter 4. Do this after tuning is finished. If you tune again because of test results, the test is no longer unseen data.

## Step 8: run the cloud server and dashboards

```powershell
python 08_cloud_server.py add-user --username admin --role admin    # first time only
$env:DROWSY_API_KEY="choose-a-long-device-key"
python 08_cloud_server.py
```

Open http://127.0.0.1:5000 and log in.

- **Admin dashboard:** every driver, alert rates, alerts by hour, recent incidents, and account management.
- **Driver dashboard:** a driver's own sessions, EAR against their personal threshold, incidents and advice.
  Create driver accounts from the admin dashboard, using the driver ID their data is recorded under.

Data reaches the server in one of three ways, all through the same `/api/records` upload:

| Source | Command | Status |
| --- | --- | --- |
| Raspberry Pi in the car | `09_edge_runtime.py` on the Pi | Final system (see Step 9) |
| Laptop webcam | `09_edge_runtime.py --driver P01` with `DROWSY_CLOUD_URL` set | Works now |
| Benchmark replay | `python 10_replay_benchmark.py` | Works now; times of day are simulated |

Search the code for `RASPBERRY PI:` to see where the Pi is needed.

## Step 9: run on the Raspberry Pi

### Wiring (Figure 3.4)

| Part | GPIO (BCM) | Note |
| --- | --- | --- |
| Active buzzer module | 17 | Use a module or transistor if it draws more than the pin can supply |
| LED | 27 | Add a series resistor, such as 330 ohm |
| Vibration motor module | 22 | Never connect a bare motor directly to a GPIO pin. Use a driver module or transistor |

GPIO pins are 3.3 V. Check that each module accepts a 3.3 V control signal.

### Install

Use 64-bit Raspberry Pi OS. MediaPipe has no 32-bit build.

```bash
sudo apt install -y python3-venv libgl1
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-pi.txt
```

Copy `config.py`, `drowsy/`, `09_edge_runtime.py`, `deploy/` and `models/` to the Pi. Install the same scikit-learn version as the laptop, because saved models can break between versions.

### Run

```bash
export DROWSY_API_KEY="the-same-key"
export DROWSY_CLOUD_URL="https://your-server/api/records"
python 09_edge_runtime.py --driver P01
```

Sit alert and look ahead for the first 30 seconds. Latency is saved to `outputs/latency_<session>.json` when you stop with Ctrl+C. To start automatically at boot, follow the notes in `deploy/drowsy-edge.service`.

If a real test cannot be done safely in a car, use a simulated driving setup, as 3.11 states. Never ask a participant to drive while actually drowsy.

## Step 7: train the LSTM (last)

Run this after you have logged driving sessions. Each session needs at least 10 minutes of records, and you need at least 3 drivers:

```bash
pip install tensorflow
python 07_train_lstm.py --source logged
```

Restart the server afterwards to load the model.

To check that the code works before you have logs:

```bash
python 07_train_lstm.py --source benchmark
```

That run saves files named `*_benchmark_only`, which the dashboard does not load. Do not report its AUC, because the joins between videos are artificial.

## Tests

```bash
python -m pytest tests -q
```

The end-to-end test uses synthetic data and a stand-in for MediaPipe. It proves the steps connect correctly, but its accuracy means nothing. Move any `outputs/` and `models/` folders elsewhere before running it, because it stops rather than overwrite them.

## Common problems

| Problem | Fix |
| --- | --- |
| `module 'mediapipe' has no attribute 'solutions'` | Normal on newer versions. Download the model in Step 0 |
| Face found in very few frames | Check camera angle and lighting. Infrared NTHU-DDD night videos may detect less well |
| All images marked `eye` when they show faces | Faces may be too small or cropped. Set `image_mode` to `face` in the manifest |
| `Need at least 3 subjects to split` | Subject ids were not recognised. Fill the `subject` column in the manifest |
| Step 5 is very slow | Lower `MAX_TRAIN_WINDOWS` in `config.py` |
| `InconsistentVersionWarning` on the Pi | Match the scikit-learn version to the laptop |
