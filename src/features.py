"""Calculate interpretable movement features from existing coordinates."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import load_config, project_path, fingerprint
from src.load_data import build_manifest, read_coordinates
from src.preprocess import ArmData, prepare_arm

POSTURE_FEATURES = ["angle_median", "angle_std", "angle_iqr", "angle_range",
                    "wrist_x_std", "wrist_y_std", "wrist_radius_median", "wrist_radius_p90"]
MOVEMENT_FEATURES = ["speed_median", "speed_p90", "speed_std", "path_per_valid_second"]
FEATURE_NAMES = POSTURE_FEATURES + MOVEMENT_FEATURES


def elbow_angles(points: np.ndarray) -> np.ndarray:
    first = points[:, 0] - points[:, 1]
    second = points[:, 2] - points[:, 1]
    norm = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    cosine = np.divide((first * second).sum(axis=1), norm,
                       out=np.full(len(points), np.nan), where=norm > 1e-10)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def wrist_speed(arm: ArmData) -> np.ndarray:
    speed = np.linalg.norm(np.diff(arm.relative[:, 2, :], axis=0), axis=1) * arm.fps
    speed[~(arm.valid[:-1] & arm.valid[1:])] = np.nan
    return np.r_[np.nan, speed]


def extract_features(arm: ArmData) -> dict:
    if not arm.quality["eligible"]:
        return {name: float("nan") for name in FEATURE_NAMES}
    angle = elbow_angles(arm.points)
    angle[~arm.valid] = np.nan
    finite_angle = angle[np.isfinite(angle)]
    wrist = arm.relative[arm.valid, 2, :]
    radius = np.linalg.norm(wrist - np.median(wrist, axis=0), axis=1)
    speed = wrist_speed(arm)
    speed = speed[np.isfinite(speed)]
    return {
        "angle_median": float(np.median(finite_angle)) if len(finite_angle) else np.nan,
        "angle_std": float(np.std(finite_angle)) if len(finite_angle) else np.nan,
        "angle_iqr": float(np.percentile(finite_angle, 75) - np.percentile(finite_angle, 25)) if len(finite_angle) else np.nan,
        "angle_range": float(np.ptp(finite_angle)) if len(finite_angle) else np.nan,
        "wrist_x_std": float(wrist[:, 0].std()), "wrist_y_std": float(wrist[:, 1].std()),
        "wrist_radius_median": float(np.median(radius)), "wrist_radius_p90": float(np.percentile(radius, 90)),
        "speed_median": float(np.median(speed)), "speed_p90": float(np.percentile(speed, 90)),
        "speed_std": float(np.std(speed)), "path_per_valid_second": float(np.mean(speed)),
    }


def timeseries(arm: ArmData) -> pd.DataFrame:
    angle = elbow_angles(arm.points)
    angle[~arm.valid] = np.nan
    return pd.DataFrame({"seconds": np.arange(len(arm.points)) / arm.fps,
                         "elbow_angle_degrees": angle, "wrist_x": arm.relative[:, 2, 0],
                         "wrist_y": arm.relative[:, 2, 1], "wrist_speed": wrist_speed(arm),
                         "original_valid": arm.original_valid.astype(int)})


def build_features(config: dict, *, save: bool = True) -> tuple[pd.DataFrame, dict]:
    manifest, audit = build_manifest(config, save=save)
    rows, cache = [], {}
    for row in manifest.to_dict("records"):
        if row["match_status"] != "matched":
            rows.append({**row, "eligible": False, "quality_reason": row["match_status"]})
            continue
        path = project_path(config["data"]["coordinates"]) / row["coordinate_path"]
        if path not in cache:
            cache[path] = read_coordinates(path)
        arm = prepare_arm(cache[path], row["arm_side"], config)
        features = extract_features(arm)
        # Entirely degenerate geometry should never become an imputed 'normal' arm.
        if not np.isfinite(features.get("angle_median", np.nan)) and arm.quality["eligible"]:
            arm.quality.update(eligible=False, quality_reason="degenerate arm geometry")
        rows.append({**row, **arm.quality, **features})
    result = pd.DataFrame(rows)
    audit.update({
        "eligible_arm_samples": int(result.eligible.sum()),
        "eligible_recordings": int(result.loc[result.eligible, "video_id"].nunique()),
        "eligible_participants": int(result.loc[result.eligible, "participant_id"].nunique()),
        "quality_exclusions": result.loc[~result.eligible, "quality_reason"].value_counts().to_dict(),
        "feature_columns": FEATURE_NAMES, "config_sha256": fingerprint(config),
    })
    if save:
        out = project_path(config["data"]["processed"])
        result.to_csv(out / "features.csv", index=False)
        (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (out / "feature_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return result, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    _, audit = build_features(load_config(parser.parse_args().config))
    print(json.dumps(audit, indent=2))
