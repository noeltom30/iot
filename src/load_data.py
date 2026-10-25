"""Strict DLC CSV loading and verified clinical-label matching."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.config import load_config, project_path

TARGETS = {"right": "D_RAP_R_tA", "left": "D_LAP_R_tA"}


def read_coordinates(source) -> pd.DataFrame:
    """Read published three-row-header DeepLabCut CSV, preserving missing frames."""
    frame = pd.read_csv(source, header=[0, 1, 2], index_col=0)
    if len(frame) < 2:
        raise ValueError("Coordinate file must contain at least two frames.")
    frame.columns = pd.MultiIndex.from_tuples(
        [(str(c[1]).strip(), str(c[2]).strip()) for c in frame.columns],
        names=["bodypart", "coordinate"],
    )
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate landmark columns or multiple scorers are unsupported.")
    required = [(f"{joint}{side}", axis) for side in (1, 2)
                for joint in ("shoulder", "elbow", "wrist") for axis in ("x", "y", "likelihood")]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Not a supported MODYS/DLC CSV. Missing columns: {missing}")
    indices = pd.to_numeric(frame.index, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all():
        raise ValueError("Frame indices must be finite integers.")
    if indices[0] < 0 or (np.diff(indices) <= 0).any():
        raise ValueError("Frame indices must be nonnegative and strictly increasing.")
    if indices[-1] - indices[0] > 100_000:
        raise ValueError("Recording exceeds the supported frame span.")
    frame.index = indices.astype(int)
    frame = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return frame.reindex(range(int(indices[0]), int(indices[-1]) + 1))


def normalized_score(row: pd.Series, base: str) -> float:
    raw = pd.to_numeric(row.get(base), errors="coerce")
    maximum = pd.to_numeric(row.get(base + "_max"), errors="coerce")
    if pd.isna(raw) or raw == 999:
        return float("nan")
    if maximum != 4 or raw not in (0, 1, 2, 3, 4):
        raise ValueError(f"Invalid clinical score {base}={raw}, maximum={maximum}")
    target = float(raw / maximum)
    supplied = pd.to_numeric(row.get(base + "_pscore"), errors="coerce")
    if pd.notna(supplied) and not np.isclose(supplied, target):
        raise ValueError(f"Normalized score disagrees with raw score: {base}")
    return target


def build_manifest(config: dict, *, save: bool = True) -> tuple[pd.DataFrame, dict]:
    scores_path = project_path(config["data"]["scores"])
    coordinates = project_path(config["data"]["coordinates"])
    if not scores_path.exists() or not coordinates.exists():
        raise FileNotFoundError("Dataset missing. Run: python scripts/download_data.py")
    scores = pd.read_excel(scores_path, engine="openpyxl").dropna(how="all")
    required = {"ID", "video", "time", "scorer"} | {
        base + suffix for base in TARGETS.values() for suffix in ("", "_max", "_pscore")}
    if not required.issubset(scores.columns):
        raise ValueError(f"Clinical workbook missing columns: {sorted(required - set(scores.columns))}")
    for column in ("ID", "video", "scorer"):
        numeric = pd.to_numeric(scores[column], errors="raise")
        if numeric.isna().any() or (numeric % 1 != 0).any():
            raise ValueError(f"Invalid {column} identifiers in clinical workbook")
        scores[column] = numeric.astype(int)
    # Cross-rater metadata must agree before selecting one rater.
    if (scores.groupby("video")[["ID", "time"]].nunique(dropna=False) > 1).any().any():
        raise ValueError("A video number maps to conflicting participants or timepoints.")
    if scores.duplicated(["video", "scorer"]).any():
        raise ValueError("Duplicate video/rater clinical rows; refusing an ambiguous join.")
    files = {}
    for path in sorted(coordinates.rglob("*.csv")):
        match = re.match(r"^(\d{3})_", path.name)
        if not match:
            raise ValueError(f"Unrecognized coordinate filename: {path.name}")
        video_id = int(match.group(1))
        if video_id in files:
            raise ValueError(f"Multiple sitting coordinate files for video {video_id}")
        files[video_id] = path
    if not files:
        raise ValueError("No coordinate CSVs found in the configured sitting directory.")
    selected = scores.loc[scores.scorer == config["data"]["rater"]]
    if selected.empty:
        raise ValueError("Configured rater has no clinical rows.")
    rows = []
    for _, row in selected.iterrows():
        for side, base in TARGETS.items():
            target = normalized_score(row, base)
            path = files.get(int(row.video))
            status = "matched" if path is not None and np.isfinite(target) else (
                "missing_coordinates" if path is None else "missing_label")
            rows.append({
                "sample_id": f"{int(row.video):03d}_{side}",
                "participant_id": int(row.ID), "video_id": int(row.video),
                "timepoint": row.time, "posture": "sitting", "arm_side": side,
                "rater_id": int(row.scorer), "target_score": target,
                "coordinate_path": str(path.relative_to(coordinates)) if path else "",
                "match_status": status,
            })
    manifest = pd.DataFrame(rows).sort_values(["video_id", "arm_side"]).reset_index(drop=True)
    audit = {
        "rater": int(config["data"]["rater"]), "target": "proximal arm dystonia amplitude at rest / 4",
        "coordinate_files": len(files), "selected_clinical_recordings": len(selected),
        "participants_selected": int(selected.ID.nunique()),
        "arm_rows_by_match_status": manifest.match_status.value_counts().to_dict(),
        "coordinate_videos_without_selected_rater": sorted(set(files) - set(selected.video)),
        "all_rater_recording_counts": {str(k): int(v) for k, v in scores.groupby("scorer").size().items()},
        "side_mapping": config["data"]["side_suffix"],
    }
    if save:
        out = project_path(config["data"]["processed"])
        out.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out / "manifest.csv", index=False)
        (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return manifest, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    _, audit = build_manifest(load_config(parser.parse_args().config))
    print(json.dumps(audit, indent=2))
