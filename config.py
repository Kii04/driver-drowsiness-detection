"""Central settings. Every value traces to the proposal or is marked as a design choice."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

# --- Video pre-processing (proposal 3.5.1) ---
TARGET_FPS = 15
FRAME_SIZE = (640, 480)          # width, height. Letterboxed so eye shape is not distorted.
DARK_FRAME_LUMA = 60             # mean grey level below this triggers CLAHE ("when required")

# --- Adaptive EAR (proposal 3.5.3). The proposal gives no numbers, so these are design choices. ---
CALIBRATION_SECONDS = 30         # alert period used to measure each driver's baseline
ADAPTIVE_K = 0.75                # threshold = ADAPTIVE_K * baseline. Tune on validation data.
FIXED_EAR_THRESHOLD = 0.25       # comparison baseline, middle of the 0.20-0.30 range in 2.4.2

# --- Windows (Figure 3.3: "2 s sliding vector"; rule layer "2-3 s") ---
SHORT_WINDOW_S = 2.0
LONG_WINDOW_S = 60.0             # blink rate and PERCLOS are meaningless over 2 s
WINDOW_STEP_S = 1.0
MIN_CONTEXT_S = 30.0             # no window before this much history exists
MAX_MISSING_FRACTION = 0.5       # skip a window if the face was lost for over half of it
BLINK_MAX_S = 0.5                # a closure longer than this is a long closure, not a blink
RULE_CLOSURE_S = 2.0             # rule-based layer in Figure 3.3
SVM_CONSECUTIVE = 2              # SVM must agree twice in a row before alerting

# --- Stage 1 eye-state SVM ---
EYE_CROP_SIZE = (48, 32)         # width, height
FACE_MODE_MIN_RATE = 0.5         # dataset counts as full-face if over half of sampled images have a face

# --- Splitting (proposal 3.5.5) ---
SPLIT = (0.70, 0.15, 0.15)
SEED = 42

# --- Stage 2 training ---
MAX_TRAIN_WINDOWS = 40000        # kernel SVM training time grows quickly with sample count
SVM_GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.1, 1, 10]},
    {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.1, 1]},
]

# --- Labels. Negative words are checked first so "notdrowsy" is never read as "drowsy". ---
ALERT_WORDS = ("non_drowsy", "non-drowsy", "nondrowsy", "non drowsy", "notdrowsy", "not_drowsy",
               "not drowsy", "not-drowsy", "nonsleepy", "non_sleepy", "notsleepy", "not_sleepy",
               "alert", "awake", "open", "active", "normal")
DROWSY_WORDS = ("drowsy", "sleepy", "closed", "close", "fatigue", "microsleep")
LOW_VIGILANT_WORDS = ("low_vigilant", "low-vigilant", "low vigilant", "lowvigilant", "low_vigilance", "vigilan")
UTA_STEM_LABELS = {"0": "alert", "5": "low_vigilant", "10": "drowsy"}  # UTA-RLDD file names
LABEL_VALUES = {"alert": 0, "drowsy": 1}  # low_vigilant is kept out of training, tested separately

# --- Model used by the live system ---
# "adaptive" = adaptive EAR without Stage 1, selected in Chapter 4 because DDD and UTA-RLDD share
# participants (pending supervisor agreement). Set to "adaptive_plus_eye" for the original plan.
EDGE_VARIANT = "adaptive"

# --- Dashboards ---
TIMEZONE = "Asia/Kuala_Lumpur"   # times of day on the dashboards

# --- Edge hardware (Figure 3.4) ---
BUZZER_PIN = 17
LED_PIN = 27
MOTOR_PIN = 22

# --- Cloud and LSTM (proposal 3.7.3, 3.7.4, Figure 3.3) ---
UPLOAD_INTERVAL_S = 10           # one behaviour record every 10 s
LSTM_SEQ_LEN = 30                # 30 records = 5 minutes of history
LSTM_HORIZON = 30                # predict drowsiness in the next 5 minutes
LSTM_FEATURES = ["ear_ratio", "perclos", "blink_rate", "blink_dur", "drowsy_frac"]
RISK_HIGH = 0.7
RISK_MEDIUM = 0.4

# --- Targets from Table 3.2 ---
TARGETS = {"accuracy": 0.90, "precision": 0.85, "recall": 0.90, "f1": 0.87,
           "latency_ms": 500, "auc": 0.85}
