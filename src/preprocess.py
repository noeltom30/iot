"""Confidence masking, bounded interpolation, and segment-wise smoothing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def runs(mask: np.ndarray):
    padded = np.r_[False, np.asarray(mask, dtype=bool), False].astype(int)
    return zip(np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1))


def fill_short_gaps(points: np.ndarray, max_gap: int) -> np.ndarray:
    result = np.array(points, dtype=float, copy=True)
    valid = np.isfinite(result).all(axis=1)
    for start, stop in runs(~valid):
        if start > 0 and stop < len(result) and stop - start <= max_gap:
            weight = np.arange(1, stop - start + 1)[:, None] / (stop - start + 1)
            result[start:stop] = result[start - 1] + weight * (result[stop] - result[start - 1])
    return result


def smooth_segments(points: np.ndarray, window: int, order: int) -> np.ndarray:
    result = points.copy()
    for start, stop in runs(np.isfinite(points).all(axis=1)):
        length = min(window, stop - start)
        length -= 1 - length % 2
        if length > order and length >= 3:
            result[start:stop] = savgol_filter(points[start:stop], length, order, axis=0)
    return result


@dataclass
class ArmData:
    side: str
    points: np.ndarray  # [frame, shoulder/elbow/wrist, x/y], image pixels
    relative: np.ndarray  # shoulder-relative, optionally normalized
    valid: np.ndarray
    original_valid: np.ndarray
    fps: float
    scale: float
    quality: dict


def confident_points(frame: pd.DataFrame, landmark: str, threshold: float) -> np.ndarray:
    points = frame.loc[:, [(landmark, "x"), (landmark, "y")]].to_numpy(dtype=float).copy()
    likelihood = frame[(landmark, "likelihood")].to_numpy(dtype=float)
    good = np.isfinite(points).all(axis=1) & np.isfinite(likelihood) & (likelihood > threshold) & (likelihood <= 1)
    points[~good] = np.nan
    return points


def prepare_arm(frame: pd.DataFrame, side: str, config: dict) -> ArmData:
    p = config["preprocessing"]
    suffix = config["data"]["side_suffix"][side]
    threshold = p["confidence_threshold"]
    original = [confident_points(frame, joint + suffix, threshold)
                for joint in ("shoulder", "elbow", "wrist")]
    original_valid = np.isfinite(np.stack(original, axis=1)).all(axis=(1, 2))
    points = np.stack([smooth_segments(fill_short_gaps(x, p["max_gap_frames"]),
                      p["smoothing_window"], p["smoothing_polyorder"]) for x in original], axis=1)
    valid = np.isfinite(points).all(axis=(1, 2))
    shoulders = [confident_points(frame, "shoulder" + config["data"]["side_suffix"][s], threshold)
                 for s in ("right", "left")]
    widths = np.linalg.norm(shoulders[0] - shoulders[1], axis=1)
    good_widths = widths[np.isfinite(widths) & (widths >= p["min_scale_pixels"])]
    scale = float(np.median(good_widths)) if len(good_widths) else float("nan")
    relative = points - points[:, :1, :]
    reasons = []
    if p["normalize"]:
        if not np.isfinite(scale):
            reasons.append("no reliable bilateral shoulder width")
            relative[:] = np.nan
        else:
            relative /= scale
    duration = (len(frame) - 1) / p["fps"]
    coverage = float(original_valid.mean())
    pairs = valid[:-1] & valid[1:]
    if coverage < p["min_original_coverage"]:
        reasons.append("insufficient original landmark coverage")
    if valid.sum() / p["fps"] < p["min_valid_seconds"]:
        reasons.append("insufficient valid duration")
    if pairs.sum() < p["min_valid_speed_pairs"]:
        reasons.append("insufficient adjacent valid frames")
    # All features use the same set of valid arm frames.
    relative[~valid] = np.nan
    quality = {
        "n_frames": len(frame), "duration_seconds": duration,
        "original_coverage": coverage, "processed_coverage": float(valid.mean()),
        "valid_speed_pairs": int(pairs.sum()), "scale_pixels": scale,
        "eligible": not reasons, "quality_reason": "; ".join(reasons),
    }
    return ArmData(side, points, relative, valid, original_valid, p["fps"], scale, quality)
