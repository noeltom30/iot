"""Train and evaluate with nested participant-grouped cross-validation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config, project_path, fingerprint, variant_config
from src.evaluate import save_evaluation
from src.features import build_features, FEATURE_NAMES, POSTURE_FEATURES


def make_models(config: dict) -> dict:
    seed = config["training"]["seed"]
    def pipeline(model, scale=False):
        return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scale", StandardScaler() if scale else "passthrough"), ("model", model)])
    return {
        "dummy": (pipeline(DummyRegressor(strategy="mean")), {}),
        "ridge": (pipeline(Ridge(), True), {"model__alpha": [1., 10., 100.]}),
        "random_forest": (pipeline(RandomForestRegressor(
            n_estimators=config["training"]["forest_trees"], random_state=seed, n_jobs=1,
            min_samples_leaf=2)), {"model__max_depth": [3, None], "model__min_samples_leaf": [2, 5]}),
    }


def grouped_splits(frame: pd.DataFrame, count: int):
    if frame.participant_id.nunique() < count:
        raise ValueError(f"Need at least {count} eligible participants; found {frame.participant_id.nunique()}.")
    splits = list(GroupKFold(n_splits=count).split(frame, groups=frame.participant_id))
    for train, test in splits:
        if set(frame.iloc[train].participant_id) & set(frame.iloc[test].participant_id):
            raise AssertionError("Participant leakage detected")
    return splits


def fit_model(model, grid: dict, X, y, groups, config: dict):
    if config["training"]["tune"] and grid:
        count = min(config["training"]["inner_folds"], groups.nunique())
        if count < 2:
            raise ValueError("Too few inner-training participants for grouped tuning.")
        search = GridSearchCV(model, grid, cv=GroupKFold(n_splits=count),
                              scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise")
        search.fit(X, y, groups=groups)
        return search.best_estimator_, search.best_params_
    model.fit(X, y)
    return model, {}


def bundle(model, columns: list[str], config: dict, frame: pd.DataFrame, **extra) -> dict:
    return {
        "schema_version": 1, "pipeline": model, "feature_names": columns,
        "config": config, "config_sha256": fingerprint(config),
        "target": "proximal arm dystonia amplitude at rest, scorer " + str(config["data"]["rater"]),
        "training_participants": sorted(frame.participant_id.unique().tolist()),
        "training_video_ids": sorted(frame.video_id.unique().tolist()),
        "training_sample_ids": frame.sample_id.tolist(),
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")},
        **extra,
    }


def evaluate_models(frame: pd.DataFrame, config: dict, output: Path, model_dir: Path,
                    columns=None, names=None, *, fit_final=True, explain=True) -> pd.DataFrame:
    columns = FEATURE_NAMES if columns is None else columns
    eligible = frame.loc[frame.eligible].sort_values("sample_id").reset_index(drop=True)
    if eligible.sample_id.duplicated().any():
        raise ValueError("Duplicate samples in training table")
    if not np.isfinite(eligible.target_score).all() or not eligible.target_score.between(0, 1).all():
        raise ValueError("Training targets must be finite values between zero and one")
    splits = grouped_splits(eligible, config["training"]["outer_folds"])
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    names = list(make_models(config)) if names is None else names
    all_predictions, tuning, importances, assignments = [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(splits):
        train, test = eligible.iloc[train_idx], eligible.iloc[test_idx]
        assignments.append({"fold": fold, "train_participants": sorted(train.participant_id.unique().tolist()),
                            "test_participants": sorted(test.participant_id.unique().tolist())})
        print(f"Fold {fold + 1}/{len(splits)}: {train.participant_id.nunique()} training, {test.participant_id.nunique()} held-out participants", flush=True)
        for name in names:
            model, grid = make_models(config)[name]
            fitted, params = fit_model(model, grid, train[columns], train.target_score,
                                       train.participant_id, config)
            prediction = np.clip(fitted.predict(test[columns]), 0, 1)
            rows = test[["sample_id", "participant_id", "video_id", "timepoint", "arm_side", "rater_id"]].copy()
            rows["fold"], rows["model"] = fold, name
            rows["actual_score"] = test.target_score.to_numpy()
            rows["predicted_score"] = prediction
            rows["absolute_error"] = np.abs(prediction - test.target_score.to_numpy())
            all_predictions.append(rows)
            tuning.append({"fold": fold, "model": name, "parameters": params})
            joblib.dump(bundle(fitted, columns, config, train, purpose="held_out", fold=fold,
                               held_out_participants=assignments[-1]["test_participants"], parameters=params),
                        model_dir / f"{name}_fold_{fold}.joblib")
            if name == "random_forest" and explain:
                importance = permutation_importance(fitted, test[columns], test.target_score,
                    scoring="neg_mean_absolute_error", n_repeats=config["training"]["permutation_repeats"],
                    random_state=config["training"]["seed"] + fold, n_jobs=1)
                for feature, mean, std in zip(columns, importance.importances_mean, importance.importances_std):
                    importances.append({"fold": fold, "feature": feature, "mae_increase": float(mean), "repeat_std": float(std)})
    predictions = pd.concat(all_predictions, ignore_index=True)
    summary = save_evaluation(predictions, output)
    (output / "fold_assignments.json").write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    (output / "tuning.json").write_text(json.dumps(tuning, indent=2), encoding="utf-8")
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    eligible.to_csv(output / "evaluation_cohort.csv", index=False)
    if importances:
        pd.DataFrame(importances).to_csv(output / "permutation_importance_by_fold.csv", index=False)
        pd.DataFrame(importances).groupby("feature").mae_increase.agg(["mean", "std"]).sort_values(
            "mean", ascending=False).to_csv(output / "permutation_importance.csv")
    if fit_final:
        name = config["training"]["final_model"]
        model, grid = make_models(config)[name]
        fitted, params = fit_model(model, grid, eligible[columns], eligible.target_score,
                                   eligible.participant_id, config)
        joblib.dump(bundle(fitted, columns, config, eligible, purpose="all_data_inference", model_name=name, parameters=params),
                    model_dir / "final_model.joblib")
    metadata = {
        "config_sha256": fingerprint(config), "feature_names": columns,
        "cohort_sha256": hashlib.sha256(eligible.to_csv(index=False).encode()).hexdigest(),
        "coordinate_sha256": {p: hashlib.sha256((project_path(config["data"]["coordinates"]) / p).read_bytes()).hexdigest()
                              for p in sorted(eligible.coordinate_path.unique())},
        "clinical_sha256": hashlib.sha256(project_path(config["data"]["scores"]).read_bytes()).hexdigest(),
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")},
    }
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def run_experiments(config: dict, main_features: pd.DataFrame):
    """Predefined sensitivity analyses; no model selection from their outer scores."""
    configs = {
        "posture_only": config,
        "with_speed": config,
        "pixel_units": variant_config(config, normalize=False),
        "confidence_070": variant_config(config, confidence_threshold=0.7),
    }
    frames = {name: main_features if name in ("posture_only", "with_speed") else build_features(c, save=False)[0]
              for name, c in configs.items()}
    common = set.intersection(*(set(f.loc[f.eligible, "sample_id"]) for f in frames.values()))
    results = []
    for name, c in configs.items():
        print(f"Experiment: {name} ({len(common)} common samples)", flush=True)
        subset = frames[name].loc[frames[name].sample_id.isin(common)].copy()
        columns = POSTURE_FEATURES if name == "posture_only" else FEATURE_NAMES
        summary = evaluate_models(subset, c, project_path(c["output"]["results"]) / "experiments" / name,
                                  project_path(c["output"]["models"]) / "experiments" / name,
                                  columns, ["dummy", "random_forest"], fit_final=False, explain=False)
        for row in summary.to_dict("records"):
            results.append({"experiment": name, "common_samples": len(common), **row})
    out = project_path(config["output"]["results"])
    pd.DataFrame(results).to_csv(out / "experiments.csv", index=False)
    (out / "experiments_note.txt").write_text(
        "Predefined exploratory comparisons on the intersection of quality-eligible arm samples. "
        "Identical participant folds within this cohort; nested tuning for each model. "
        "Do not select a winner and claim its outer-fold score is independent confirmation. "
        "The final inference model remains the model family specified before these analyses.\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    features, audit = build_features(config)
    print(json.dumps(audit, indent=2), flush=True)
    summary = evaluate_models(features, config, project_path(config["output"]["results"]),
                              project_path(config["output"]["models"]))
    print(summary.to_string(index=False), flush=True)
    if args.experiments:
        run_experiments(config, features)
