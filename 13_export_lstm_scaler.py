"""STEP 13: let the dashboard use the benchmark LSTM from Step 11.

Step 11 scaled each feature with the mean and standard deviation of the TRAINING sequences, but the
first version did not save them. This rebuilds the same training sequences (same data, same split,
same stride) and saves the scaling to models/lstm_benchmark_scaler.json. Nothing is retrained, so
the results reported from Step 11 stay valid.

  python 13_export_lstm_scaler.py
Then restart the cloud server (08). Takes about a minute.
"""
import importlib.util
import json

import config as C

spec = importlib.util.spec_from_file_location("bench", C.ROOT / "11_lstm_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def main():
    pieces, split = bench.load_records()
    data = bench.build(pieces, split, stride=3)  # 3 is Step 11's default
    X = data["train"]["X"].reshape(-1, len(bench.FEATURES))
    mean, std = X.mean(0), X.std(0) + 1e-6  # exactly as in Step 11
    out = C.MODEL_DIR / "lstm_benchmark_scaler.json"
    out.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(), "features": bench.FEATURES}))
    print(f"Training sequences: {len(data['train']['y'])}. Saved {out}")
    for name, m, s in zip(bench.FEATURES, mean, std):
        print(f"  {name:12s} mean {m:8.4f}  std {s:8.4f}")


if __name__ == "__main__":
    main()
