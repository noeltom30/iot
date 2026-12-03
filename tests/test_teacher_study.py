"""Study safeguards: repeated participants, training-only preprocessing and explanations."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.features import FEATURE_NAMES
from src.study_models import study_models
from src.teacher_study import (
    METHODS, check_separation, error_metrics, holdout_splits,
    run_study, validate_cohort, validation_splits,
)


@pytest.fixture
def cohort():
    rng = np.random.default_rng(17)
    # Two arms at two visits for each of twelve participants.
    frame = pd.DataFrame(rng.normal(size=(48, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    frame["sample_id"] = [f"s{i}" for i in range(48)]
    frame["participant_id"] = np.repeat(np.arange(12), 4)
    frame["video_id"] = np.repeat(np.arange(24), 2)
    frame["coordinate_path"] = [f"{v}.csv" for v in frame.video_id]
    frame["arm_side"] = ["left", "right"] * 24
    frame["timepoint"] = np.tile(["T0", "T0", "T1", "T1"], 12)
    frame["rater_id"] = 1
    frame["target_score"] = np.tile([0, .25, .5, 1], 12)
    frame["eligible"] = True
    return frame


def test_all_three_holdouts_and_both_validations_keep_participants_together(cohort):
    eligible = validate_cohort(cohort)
    assignments = list(holdout_splits(eligible, 42))
    assert [name for name, _, _ in assignments] == ["60_40", "70_30", "80_20"]
    assert [test.participant_id.nunique() for _, _, test in assignments] == [5, 4, 3]
    for (_, train, test), (_, again_train, again_test) in zip(assignments, holdout_splits(eligible, 42)):
        assert train.sample_id.tolist() == again_train.sample_id.tolist()
        assert test.sample_id.tolist() == again_test.sample_id.tolist()
        assert len(train) + len(test) == len(eligible)
        assert not set(train.participant_id) & set(test.participant_id)
        for method in METHODS:
            folds = validation_splits(train, method)
            tested = []
            for fit, val in folds:
                check_separation(train.iloc[fit], train.iloc[val])
                assert not set(train.iloc[fit].participant_id) & set(test.participant_id)
                tested.extend(val)
            assert sorted(tested) == list(range(len(train)))
            if method == "leave_one_participant_out":
                assert len(folds) == train.participant_id.nunique()


def test_rejects_duplicate_labels_and_cross_participant_recordings(cohort):
    bad = cohort.copy()
    bad.loc[1, "sample_id"] = bad.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_cohort(bad)
    bad = cohort.copy()
    bad.loc[1, "participant_id"] = 99
    with pytest.raises(ValueError, match="recording belongs"):
        validate_cohort(bad)
    bad = cohort.copy()
    bad.loc[0, "target_score"] = 999
    with pytest.raises(ValueError, match="Clinical targets"):
        validate_cohort(bad)
    with pytest.raises(ValueError, match="participant_id"):
        check_separation(cohort.iloc[:4], cohort.iloc[2:6])


def test_eight_distinct_regressors_and_training_only_imputation(cohort):
    registry = study_models(trees=5)
    names = [name for name in registry if not name.endswith("baseline")]
    assert len(names) == 8
    assert len({type(registry[name][0].named_steps["model"]) for name in names}) == 8
    train, test = cohort.iloc[:32].copy(), cohort.iloc[32:].copy()
    train.loc[0, FEATURE_NAMES[0]] = np.nan
    test.loc[:, FEATURE_NAMES[0]] = 1e9
    for name in names:
        pipeline = clone(registry[name][0]).fit(train[FEATURE_NAMES], train.target_score)
        np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_,
                                   np.nanmedian(train[FEATURE_NAMES], axis=0))
        assert np.isfinite(pipeline.predict(test[FEATURE_NAMES])).all()
        if name in ("ridge", "elastic_net", "svr", "knn"):
            imputed = pipeline.named_steps["imputer"].transform(train[FEATURE_NAMES])
            np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, imputed.mean(axis=0))


def test_metrics_do_not_invent_r2_for_constant_labels():
    result = error_metrics([.5, .5, .5], [.3, .7, .5], [1, 1, 2])
    assert result["r2"] is None
    assert result["participant_balanced_mae"] == pytest.approx(.1)


def test_failure_status_and_refusal_to_mix_old_outputs(tmp_path, config, monkeypatch):
    def missing(_):
        raise FileNotFoundError("Dataset missing")
    monkeypatch.setattr("src.teacher_study.build_features", missing)
    output = tmp_path / "study"
    with pytest.raises(FileNotFoundError, match="Dataset missing"):
        run_study(config, output, explain=False)
    state = json.loads((output / "run_status.json").read_text())
    assert state["status"] == "failed"
    assert "FileNotFoundError" in state["error"]
    with pytest.raises(ValueError, match="not empty"):
        run_study(config, output, explain=False)


def test_metrics_only_study_exports_all_sixty_comparisons(tmp_path, config, cohort, monkeypatch):
    # Test fixtures are simulated measurements, never reported as research results.
    audit = {"eligible_arm_samples": len(cohort), "eligible_participants": 12}
    monkeypatch.setattr("src.teacher_study.build_features", lambda _: (cohort.copy(), audit))
    monkeypatch.setattr("src.teacher_study.source_provenance", lambda *args: None)

    def small_registry(seed, trees):
        return {name: (model, {}) for name, (model, _) in study_models(seed, trees=3).items()}

    monkeypatch.setattr("src.teacher_study.study_models", small_registry)
    output = tmp_path / "completed_study"
    run_study(config, output, explain=False)
    state = json.loads((output / "run_status.json").read_text())
    assert state["status"] == "complete"
    assert state["result_count"] == 60
    results = pd.read_csv(output / "comparison.csv")
    assert len(results) == 60
    assert len(pd.read_csv(output / "selected_models.csv")) == 6
    for (ratio, method), rows in results.groupby(["split", "validation"]):
        directory = output / ratio / method
        chosen = json.loads((directory / "selection_before_test.json").read_text())
        candidates = rows.loc[~rows.model.str.endswith("baseline")]
        expected = candidates.sort_values(["cv_mae", "model"]).iloc[0].model
        assert chosen["model"] == expected
        artifact = joblib.load(directory / f"{expected}.joblib")
        assert not set(artifact["training_participants"]) & set(artifact["held_out_participants"])
        assert "EXPLORATORY" in (directory / "highest_test_performance_analysis.txt").read_text()
    assert "NOT RUN" in (output / "study_report.txt").read_text()


def test_shap_reconstructs_clipped_predictions_with_training_background(tmp_path, cohort):
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    from src.study_explain import explain_model

    train, test = cohort.iloc[:32].copy(), cohort.iloc[32:].copy()
    train.loc[0, FEATURE_NAMES[0]] = np.nan
    model = study_models()["ridge"][0].fit(train[FEATURE_NAMES], train.target_score)
    metadata = explain_model(model, train, test, tmp_path, background_size=5,
                             max_samples=2, shap_samples=64, lime_samples=200)
    assert set(metadata["background_sample_ids"]) <= set(train.sample_id)
    assert not set(metadata["background_sample_ids"]) & set(test.sample_id)
    assert metadata["max_shap_additivity_error"] < 1e-5
    assert not metadata["all_test_samples_explained"]
    local = pd.read_csv(tmp_path / "shap_local.csv")
    for _, rows in local.groupby("sample_id"):
        assert rows.base_value.iloc[0] + rows.shap_value.sum() == pytest.approx(rows.prediction.iloc[0], abs=1e-5)
    assert len(pd.read_csv(tmp_path / "lime_fidelity.csv")) == 2
