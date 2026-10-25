import numpy as np
import pytest

from src.features import elbow_angles, extract_features, wrist_speed
from src.preprocess import fill_short_gaps, prepare_arm, smooth_segments


def test_known_elbow_geometry():
    points = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [2, 0]],
                       [[1, 0], [1, 0], [2, 0]]], dtype=float)
    angle = elbow_angles(points)
    np.testing.assert_allclose(angle[:2], [90, 180])
    assert np.isnan(angle[2])


def test_bounded_gap_interpolation():
    points = np.column_stack([np.arange(12, dtype=float)] * 2)
    points[[0, 3, 4, 7, 8, 9, 11]] = np.nan
    result = fill_short_gaps(points, max_gap=2)
    np.testing.assert_allclose(result[3:5, 0], [3, 4])
    assert np.isnan(result[[0, 7, 8, 9, 11]]).all()


def test_smoothing_does_not_bridge_long_gaps():
    points = np.vstack([np.zeros((10, 2)), np.full((10, 2), np.nan), np.full((10, 2), 100.)])
    result = smooth_segments(points, 7, 2)
    np.testing.assert_allclose(result[:10], 0, atol=1e-10)
    np.testing.assert_allclose(result[-10:], 100, atol=1e-10)
    assert np.isnan(result[10:20]).all()


def test_constant_velocity_and_correct_side_mapping(coordinate_frame, config):
    config["preprocessing"].update(smoothing_window=1, smoothing_polyorder=0)
    right = prepare_arm(coordinate_frame, "right", config)
    left = prepare_arm(coordinate_frame, "left", config)
    assert right.quality["eligible"]
    np.testing.assert_allclose(wrist_speed(right)[1:], 0.1, atol=1e-10)
    np.testing.assert_allclose(wrist_speed(left)[1:], 0, atol=1e-10)
    assert extract_features(right)["path_per_valid_second"] == pytest.approx(.1)


def test_translation_and_scale_invariance(coordinate_frame, config):
    original = extract_features(prepare_arm(coordinate_frame, "right", config))
    changed = coordinate_frame.copy()
    for joint, axis in changed.columns:
        if axis in ("x", "y"):
            changed[(joint, axis)] = changed[(joint, axis)] * 3 + 100
    normalized = extract_features(prepare_arm(changed, "right", config))
    np.testing.assert_allclose(list(original.values()), list(normalized.values()), atol=1e-9)


def test_long_gap_not_used_for_speed(coordinate_frame, config):
    config["preprocessing"].update(smoothing_window=1, smoothing_polyorder=0)
    coordinate_frame.loc[40:59, ("wrist1", "likelihood")] = 0
    arm = prepare_arm(coordinate_frame, "right", config)
    assert arm.quality["eligible"]
    assert np.isnan(wrist_speed(arm)[40:61]).all()
    assert arm.quality["valid_speed_pairs"] == 78
    assert extract_features(arm)["speed_median"] == pytest.approx(.1)


def test_missing_pose_rejected(coordinate_frame, config):
    coordinate_frame.loc[:, ("wrist1", "likelihood")] = 0
    arm = prepare_arm(coordinate_frame, "right", config)
    assert not arm.quality["eligible"]
    assert all(np.isnan(value) for value in extract_features(arm).values())


def test_confidence_threshold_is_strict(coordinate_frame, config):
    coordinate_frame.loc[:, ("wrist1", "likelihood")] = .8
    assert not prepare_arm(coordinate_frame, "right", config).quality["eligible"]


def test_no_normalization_scale_rejected(coordinate_frame, config):
    coordinate_frame.loc[:, ("shoulder2", "likelihood")] = 0
    arm = prepare_arm(coordinate_frame, "right", config)
    assert not arm.quality["eligible"]
    assert "shoulder width" in arm.quality["quality_reason"]
