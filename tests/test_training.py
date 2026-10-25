import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.features import FEATURE_NAMES
from src.predict import predict_frame
from src.train import evaluate_models, grouped_splits, bundle


def test_grouping_keeps_arms_and_timepoints_together():
    frame = pd.DataFrame({"participant_id": np.repeat(np.arange(10), 6)})
    tested = []
    for train, test in grouped_splits(frame, 5):
        assert not set(frame.iloc[train].participant_id) & set(frame.iloc[test].participant_id)
        tested.extend(test)
    assert sorted(tested) == list(range(len(frame)))


def test_too_few_groups_fails():
    with pytest.raises(ValueError, match="at least 5"):
        grouped_splits(pd.DataFrame({"participant_id": [1, 1, 2]}), 5)


def test_nested_training_bundles_exclude_held_out_participants(tmp_path, config):
    rng = np.random.default_rng(42)
    count = 24
    frame = pd.DataFrame(rng.normal(size=(count, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    frame["sample_id"] = [f"sample_{i}" for i in range(count)]
    frame["participant_id"] = np.repeat(np.arange(6), 4)
    frame["video_id"] = np.repeat(np.arange(12), 2)
    frame["timepoint"] = "T0"
    frame["arm_side"] = ["left", "right"] * 12
    frame["rater_id"] = 1
    frame["target_score"] = np.tile([0, .25, .5, 1], 6)
    frame["eligible"] = True
    frame["coordinate_path"] = "test.csv"
    # Sentinel paths used only for provenance hashing in this synthetic test.
    (tmp_path / "test.csv").write_text("test", encoding="utf-8")
    (tmp_path / "scores.xlsx").write_text("test", encoding="utf-8")
    config["data"].update(coordinates=str(tmp_path), scores=str(tmp_path / "scores.xlsx"))
    config["training"].update(outer_folds=3, inner_folds=2)
    results, models = tmp_path / "results", tmp_path / "models"
    summary = evaluate_models(frame, config, results, models, names=["dummy", "ridge"], fit_final=False, explain=False)
    assert set(summary.model) == {"dummy", "ridge"}
    oof = pd.read_csv(results / "oof_predictions.csv")
    assert len(oof) == count * 2
    assert oof.groupby(["sample_id", "model"]).size().eq(1).all()
    for assignment in json.loads((results / "fold_assignments.json").read_text()):
        fold = assignment["fold"]
        artifact = joblib.load(models / f"ridge_fold_{fold}.joblib")
        assert not set(artifact["training_participants"]) & set(artifact["held_out_participants"])
        training = frame.loc[frame.participant_id.isin(artifact["training_participants"])]
        expected = training.target_score.mean()
        np.testing.assert_allclose(oof.loc[(oof.model == "dummy") & (oof.fold == fold), "predicted_score"], expected)


def test_prediction_refuses_bad_tracking(coordinate_frame, config):
    estimator = DummyRegressor(strategy="constant", constant=.5)
    estimator.fit(pd.DataFrame(np.zeros((2, len(FEATURE_NAMES))), columns=FEATURE_NAMES), [.5, .5])
    metadata = pd.DataFrame({"participant_id": [1], "video_id": [1], "sample_id": ["1_left"]})
    artifact = bundle(estimator, FEATURE_NAMES, config, metadata, purpose="test")
    assert all(row["predicted_score"] == .5 for row in predict_frame(coordinate_frame, artifact))
    coordinate_frame.loc[:, ("wrist1", "likelihood")] = 0
    results = {row["arm_side"]: row for row in predict_frame(coordinate_frame, artifact)}
    assert results["right"]["predicted_score"] is None
    assert results["left"]["predicted_score"] == .5
