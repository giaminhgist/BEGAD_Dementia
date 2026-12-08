"""Apply one fitted baseline bundle to a feature CSV.

``python -m baseline.predict --artifact PATH --input CSV [--output PATH] [--variant V]``

Feature columns are selected by the names stored in the bundle; ``session_id`` and
``subject_id`` are copied when present. ``y_pred = prob >= threshold``.
"""
from __future__ import annotations

import argparse
import sys

import joblib
import pandas as pd


def predict_frame(bundle: dict, frame: pd.DataFrame, variant: str | None = None,
                  threshold: float | None = None) -> pd.DataFrame:
    label = variant or bundle["primary_variant"]
    if threshold is None:
        threshold = bundle["thresholds"][label]
    else:
        label = "custom"
    prob = bundle["pipeline"].predict_proba(
        frame[bundle["feature_names"]].to_numpy(dtype=float))[:, 1]
    out = frame[[c for c in ("session_id", "subject_id") if c in frame.columns]].copy()
    out["prob"], out["threshold"], out["threshold_variant"] = prob, threshold, label
    out["y_pred"] = (prob >= threshold).astype(int)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict P(case) with a fitted bundle.")
    parser.add_argument("--artifact", required=True, help="joblib bundle (trusted source)")
    parser.add_argument("--input", required=True, help="participant feature CSV")
    parser.add_argument("--output", default="-", help="output CSV, or '-' for stdout")
    parser.add_argument("--variant", choices=("constrained", "youden"))
    parser.add_argument("--threshold", type=float, help="explicit threshold ('custom')")
    args = parser.parse_args(argv)
    out = predict_frame(joblib.load(args.artifact), pd.read_csv(args.input),
                        args.variant, args.threshold)
    out.to_csv(sys.stdout if args.output == "-" else args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
