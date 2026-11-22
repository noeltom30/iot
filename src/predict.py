"""Inference from coordinate CSVs with the exact training preprocessing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import extract_features
from src.load_data import read_coordinates
from src.preprocess import prepare_arm
from src.confidence import tracking_confidence


def predict_frame(frame: pd.DataFrame, artifact: dict) -> list[dict]:
    output = []
    if artifact.get("schema_version") != 1:
        raise ValueError("Unsupported model bundle schema")
    for side in ("left", "right"):
        arm = prepare_arm(frame, side, artifact["config"])
        features = extract_features(arm)
        result = {"arm_side": side, **arm.quality, "predicted_score": None}
        if arm.quality["eligible"] and np.isfinite(features.get("angle_median", np.nan)):
            X = pd.DataFrame([features]).reindex(columns=artifact["feature_names"])
            result["predicted_score"] = float(np.clip(artifact["pipeline"].predict(X)[0], 0, 1))
        elif arm.quality["eligible"]:
            result.update(eligible=False, quality_reason="degenerate arm geometry")
        result.update(tracking_confidence(result))
        output.append(result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/final_model.joblib"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Load only locally generated, trusted joblib files; uploads are coordinate CSVs only.
    artifact = joblib.load(args.model)
    predictions = predict_frame(read_coordinates(args.csv), artifact)
    for row in predictions:
        if not np.isfinite(row["scale_pixels"]):
            row["scale_pixels"] = None
    result = {"model_purpose": artifact["purpose"], "target": artifact["target"],
              "predictions": predictions}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
