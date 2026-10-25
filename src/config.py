from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    p = config["preprocessing"]
    if not 0 <= p["confidence_threshold"] <= 1 or not 0 <= p["min_original_coverage"] <= 1:
        raise ValueError("Confidence and coverage must be between zero and one.")
    if p["fps"] <= 0 or p["max_gap_frames"] < 0 or p["min_valid_seconds"] <= 0:
        raise ValueError("FPS/valid duration must be positive and gap length nonnegative.")
    if p["smoothing_window"] < 1 or p["smoothing_window"] % 2 != 1:
        raise ValueError("Smoothing window must be a positive odd number.")
    if not 0 <= p["smoothing_polyorder"] < p["smoothing_window"]:
        raise ValueError("Smoothing polynomial order must be below the window length.")
    if config["data"]["side_suffix"] != {"right": "1", "left": "2"}:
        raise ValueError("Published MODYS mapping is right=1 and left=2.")
    if config["training"]["outer_folds"] < 2 or config["training"]["inner_folds"] < 2:
        raise ValueError("At least two folds required.")
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def variant_config(config: dict, **updates) -> dict:
    result = deepcopy(config)
    result["preprocessing"].update(updates)
    return result
