"""Reproducible upper-limb study: three holdouts, eight regressors, two validations.

Run from the repository: python -m src.teacher_study --output results/teacher_study
The legacy app's models/results are deliberately kept separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, LeaveOneGroupOut

from src.config import fingerprint, load_config, project_path
from src.features import FEATURE_NAMES, build_features
from src.study_models import study_models
from src.train import bundle

RATIOS = {"60_40": .4, "70_30": .3, "80_20": .2}
METHODS = ("group_kfold", "leave_one_participant_out")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def clipped_mae(actual, prediction):
    return mean_absolute_error(actual, np.clip(prediction, 0, 1))


def validate_cohort(frame):
    required = set(FEATURE_NAMES) | {"sample_id", "participant_id", "video_id", "target_score", "eligible"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Feature table missing columns: {sorted(missing)}")
    if frame.eligible.isna().any() or not frame.eligible.isin([True, False]).all():
        raise ValueError("Eligibility must be explicitly boolean")
    cohort = frame.loc[frame.eligible].sort_values("sample_id").reset_index(drop=True)
    if cohort.empty or cohort.sample_id.isna().any() or cohort.sample_id.duplicated().any():
        raise ValueError("No eligible samples or duplicate/missing sample IDs")
    if cohort.participant_id.isna().any() or cohort.video_id.isna().any():
        raise ValueError("Missing participant/recording identity")
    if not np.isfinite(cohort.target_score).all() or not cohort.target_score.between(0, 1).all():
        raise ValueError("Clinical targets must be finite and in [0, 1]")
    if np.isinf(cohort[FEATURE_NAMES].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values are unsupported")
    if cohort.groupby("video_id").participant_id.nunique().gt(1).any():
        raise ValueError("A recording belongs to multiple participants")
    if "coordinate_path" in cohort and cohort.groupby("coordinate_path").participant_id.nunique().gt(1).any():
        raise ValueError("A coordinate file belongs to multiple participants")
    if "arm_side" in cohort and not cohort.arm_side.isin(["left", "right"]).all():
        raise ValueError("Only left/right upper-limb samples are supported")
    if cohort.participant_id.nunique() < 6:
        raise ValueError("At least six participants are needed for the planned holdouts and validation")
    return cohort


def check_separation(train, test):
    for column in ("participant_id", "video_id", "sample_id", "coordinate_path"):
        if column in train and set(train[column]) & set(test[column]):
            raise ValueError(f"Leakage detected: overlapping {column}")


def holdout_splits(cohort, seed):
    for name, fraction in RATIOS.items():
        train_idx, test_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=fraction, random_state=seed
        ).split(cohort, groups=cohort.participant_id))
        train, test = cohort.iloc[train_idx].copy(), cohort.iloc[test_idx].copy()
        check_separation(train, test)
        yield name, train, test


def validation_splits(train, method, folds=5):
    if method not in METHODS:
        raise ValueError(f"Unknown validation method: {method}")
    splitter = (GroupKFold(n_splits=min(folds, train.participant_id.nunique()))
                if method == "group_kfold" else LeaveOneGroupOut())
    splits = list(splitter.split(train, groups=train.participant_id))
    for fit_idx, val_idx in splits:
        check_separation(train.iloc[fit_idx], train.iloc[val_idx])
    return splits


def error_metrics(actual, prediction, participants):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    errors = pd.Series(np.abs(actual - prediction))
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(root_mean_squared_error(actual, prediction)),
        "r2": float(r2_score(actual, prediction)) if len(actual) > 1 and np.var(actual) > 0 else None,
        "participant_balanced_mae": float(errors.groupby(np.asarray(participants)).mean().mean()),
        "samples": len(actual), "participants": len(set(participants)),
    }


def source_provenance(config, cohort, output):
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((project_path("src")).glob("*.py"))}
    coordinates = project_path(config["data"]["coordinates"])
    hashes, owners = {}, {}
    for name, part in cohort.groupby("coordinate_path"):
        digest = hashlib.sha256((coordinates / name).read_bytes()).hexdigest()
        owner = set(part.participant_id)
        if digest in owners and owner != owners[digest]:
            raise ValueError("Identical coordinate contents assigned to different participants")
        hashes[name], owners[digest] = digest, owner
    write_json(output / "provenance.json", {
        "config_sha256": fingerprint(config),
        "feature_table": str(project_path(config["data"]["processed"]) / "features.csv"),
        "feature_table_sha256": hashlib.sha256((project_path(config["data"]["processed"]) / "features.csv").read_bytes()).hexdigest(),
        "coordinate_sha256": hashes,
        "clinical_sha256": hashlib.sha256(project_path(config["data"]["scores"]).read_bytes()).hexdigest(),
        "source_sha256": sources, "python": sys.version,
        "versions": {p: importlib.metadata.version(p) for p in
                     ("numpy", "pandas", "scipy", "scikit-learn", "joblib")},
    })


def write_report(output, summary, selections, audit, explain):
    lines = [
        "UPPER-LIMB ML STUDY — GENERATED RESULTS", "",
        "Scope: sitting-at-rest shoulder/elbow/wrist features; rater 1 by default.",
        "Target: proximal arm dystonia amplitude / 4 (0–1); not total DIS, hand function, or MVC.",
        "Input file and hashes: provenance.json. Eligible rows: evaluation_cohort.csv.",
        f"Eligible samples: {audit['eligible_arm_samples']}; participants: {audit['eligible_participants']}.",
        "",
        "PREPROCESSING",
        "Dataset authors already extracted 2D pose coordinates from video using DeepLabCut.",
        "Local processing uses the recorded thresholds in run_config.json: likelihood masking,",
        "bounded internal interpolation, segment smoothing, shoulder-relative coordinates and",
        "bilateral shoulder-width normalization. It extracts 12 elbow/wrist summary features.",
        "Missing/999 targets and arms failing quality/geometry gates are excluded.",
        "Participant IDs, recording IDs, clinical labels and tracking fields are excluded from X.",
        "Per-recording geometry/cleaning is deterministic and uses no other participants.",
        "Median feature imputation and scaling are fitted inside each training fold's pipeline.",
        "",
        "EXPERIMENT DESIGN",
        "60:40, 70:30, 80:20 are requested participant fractions; actual row ratios are recorded.",
        "Both arms and every visit of each participant stay together. Exact/duplicate recording",
        "identities are checked. Upstream pose-model training may still include study videos.",
        "Within EACH outer training partition: grouped K-fold AND leave-one-participant-out",
        "validation tune each model and select its best settings using mean fold MAE.",
        "Hyperparameter/model selection never uses that partition's test labels.",
        "Each method selects a predictive model before the outer test is evaluated.",
        "Eight predictive algorithms plus mean/median baselines are compared on common splits.",
        "All predictions are clipped to 0–1, including during tuning and explanations.",
        "CV selection scores are reused for tuning/model selection and are optimistic; use",
        "the outer held-out results to assess each preselected model's performance.",
        "The three ratio experiments reuse participants and are not independent replications.",
        "Do not choose a ratio or model using its test score and call it independently confirmed.",
        "",
        "RESULTS (MAE/RMSE: lower is better; R2 can be negative; no classification accuracy)",
        "split | validation | model | inner CV MAE | test MAE | test RMSE | test R2",
    ]
    for row in summary:
        r2 = "undefined" if row["r2"] is None else f"{row['r2']:.4f}"
        lines.append(f"{row['split']} | {row['validation']} | {row['model']} | "
                     f"{row['cv_mae']:.4f} | {row['mae']:.4f} | {row['rmse']:.4f} | {r2}")
    lines += ["", "PRESELECTED MODELS (lowest inner CV MAE among the eight regressors)"]
    for row in selections:
        lines.append(f"{row['split']} / {row['validation']}: {row['model']} "
                     f"(CV MAE {row['cv_mae']:.4f}, held-out MAE {row['mae']:.4f}).")
    lines += ["", "EXPLAINABILITY",
              ("Per-model SHAP and LIME analyses are in each split/validation/explanations folder."
               if explain else "NOT RUN: explanations were explicitly disabled with --skip-explanations."),
              "Each model has separate SHAP contributions, global mean absolute SHAP, LIME",
              "local coefficients, aggregate weights, local surrogate fidelity, plots and metadata.",
              "Selected-model details are in best_model_analysis.txt for each split/method.",
              "highest_test_performance_analysis.txt separately describes the observed test",
              "leader within each split/method. This is exploratory, not independent confirmation.",
              "Explanations describe model associations, not clinical causes. They are post hoc",
              "analyses of held-out predictions and must not drive retuning against those tests.",
              "", "MVC AND SYNTHETIC DATA",
              "MVC feasibility and source references: reports/teacher_requirements_report.txt.",
              "No MVC or synthetic observations were invented. Optional synthetic augmentation",
              "is deferred; any future generator must be fit within training folds only.",
              "", "LIMITATIONS",
              "Small single-source cohort; no external validation or clinical validation.",
              "No finger-level coordinates or hand-specific clinical target in this selected task.",
              "Model ranking may be unstable; no statistically established universal winner."]
    (output / "study_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_study(config, output, *, explain=True, explain_max_samples=0,
              shap_samples=256, lime_samples=2000):
    # Refuse a mixed old/new directory instead of allowing stale figures to look current.
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    state = {"status": "running", "explanations_requested": explain,
             "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "run_status.json", state)
    try:
        if explain:
            import shap
            import lime.lime_tabular
            state["explanation_versions"] = {p: importlib.metadata.version(p) for p in ("shap", "lime")}
        frame, audit = build_features(config)
        cohort = validate_cohort(frame)
        cohort.to_csv(output / "evaluation_cohort.csv", index=False)
        write_json(output / "run_config.json", config)
        write_json(output / "preprocessing_audit.json", audit)
        source_provenance(config, cohort, output)
        models = study_models(config["training"]["seed"], config["training"]["forest_trees"])
        write_json(output / "study_plan.json", {
            "models": list(models), "ratios": RATIOS, "validation_methods": METHODS,
            "primary_validation": "group_kfold", "primary_ratio": "80_20",
            "selection": "minimum training-only mean CV fold MAE; ties resolved by model name",
            "test_results_use": "final assessment, not model/ratio selection",
            "explain_max_samples": explain_max_samples, "shap_nsamples": shap_samples,
            "lime_samples": lime_samples, "synthetic_data": "deferred (optional)",
        })
        summary, selections = [], []
        for ratio, train, test in holdout_splits(cohort, config["training"]["seed"]):
            ratio_dir = output / ratio
            ratio_dir.mkdir()
            train.to_csv(ratio_dir / "train.csv", index=False)
            test.to_csv(ratio_dir / "test.csv", index=False)
            write_json(ratio_dir / "split_audit.json", {
                "requested_test_participant_fraction": RATIOS[ratio],
                "actual_test_participant_fraction": test.participant_id.nunique() / cohort.participant_id.nunique(),
                "actual_test_row_fraction": len(test) / len(cohort),
                "train_participants": sorted(train.participant_id.unique().tolist()),
                "test_participants": sorted(test.participant_id.unique().tolist()),
                "train_rows": len(train), "test_rows": len(test),
                "overlap_checks": "passed: participants, samples, recordings, coordinate paths",
            })
            for method in METHODS:
                dest = ratio_dir / method
                dest.mkdir()
                splits = validation_splits(train, method, config["training"]["outer_folds"])
                write_json(dest / "inner_folds.json", [{
                    "fold": i,
                    "training_participants": sorted(train.iloc[fit].participant_id.unique().tolist()),
                    "validation_participants": sorted(train.iloc[val].participant_id.unique().tolist()),
                } for i, (fit, val) in enumerate(splits)])
                searches = {}
                # Finish all training-only selection BEFORE evaluating this test partition.
                for name, (estimator, grid) in study_models(
                        config["training"]["seed"], config["training"]["forest_trees"]).items():
                    print(f"{ratio} / {method} / {name}: tuning on {len(train)} training arms", flush=True)
                    if "model__n_neighbors" in grid:
                        smallest_fit = min(len(fit) for fit, _ in splits)
                        grid = {**grid, "model__n_neighbors": [
                            k for k in grid["model__n_neighbors"] if k <= smallest_fit]}
                    search = GridSearchCV(estimator, grid or [{}], cv=splits,
                                          scoring=make_scorer(clipped_mae, greater_is_better=False),
                                          n_jobs=1, error_score="raise", return_train_score=False)
                    search.fit(train[FEATURE_NAMES], train.target_score)
                    pd.DataFrame(search.cv_results_).to_csv(dest / f"{name}_cv.csv", index=False)
                    searches[name] = search
                winner = min((name for name in searches if not name.endswith("baseline")),
                             key=lambda name: (-searches[name].best_score_, name))
                write_json(dest / "selection_before_test.json", {
                    "model": winner, "cv_mae": -searches[winner].best_score_,
                    "selection_data": "outer training participants only",
                    "parameters": searches[winner].best_params_,
                })
                for name, search in searches.items():
                    model = search.best_estimator_
                    prediction = np.clip(model.predict(test[FEATURE_NAMES]), 0, 1)
                    row = {"split": ratio, "validation": method, "model": name,
                           "cv_mae": float(-search.best_score_), "selected_by_cv": name == winner,
                           **error_metrics(test.target_score, prediction, test.participant_id)}
                    summary.append(row)
                    predicted = test[["sample_id", "participant_id", "video_id", "arm_side", "target_score"]].copy()
                    predicted["predicted_score"] = prediction
                    predicted["absolute_error"] = np.abs(test.target_score.to_numpy() - prediction)
                    predicted.to_csv(dest / f"{name}_test_predictions.csv", index=False)
                    by_side = []
                    for side in sorted(test.arm_side.unique()):
                        mask = test.arm_side.eq(side).to_numpy()
                        by_side.append({"arm_side": side, **error_metrics(
                            test.target_score.to_numpy()[mask], prediction[mask], test.participant_id.to_numpy()[mask])})
                    pd.DataFrame(by_side).to_csv(dest / f"{name}_side_metrics.csv", index=False)
                    artifact = bundle(model, FEATURE_NAMES, config, train,
                                      purpose="teacher_study_held_out", model_name=name,
                                      held_out_participants=sorted(test.participant_id.unique().tolist()),
                                      parameters=search.best_params_, validation_method=method, split=ratio)
                    joblib.dump(artifact, dest / f"{name}.joblib")
                    explanation = None
                    if explain:
                        from src.study_explain import explain_model
                        print(f"{ratio} / {method} / {name}: separate SHAP and LIME analyses", flush=True)
                        explanation = explain_model(
                            model, train, test, dest / "explanations" / name,
                            seed=config["training"]["seed"], max_samples=explain_max_samples,
                            shap_samples=shap_samples, lime_samples=lime_samples)
                    if name == winner:
                        selections.append(row)
                        detail = [f"Selected predictive model: {winner}",
                                  "Selected using training-only CV MAE, before test evaluation.",
                                  f"Parameters: {search.best_params_}", f"Metrics: {json.dumps(row)}",
                                  "Largest held-out errors:",
                                  predicted.nlargest(5, "absolute_error").to_string(index=False)]
                        if explanation:
                            detail += [f"SHAP top features: {explanation['shap_top_features']}",
                                       f"LIME top features: {explanation['lime_top_features']}",
                                       f"LIME mean local R2: {explanation['mean_lime_local_r2']}",
                                       f"Full separate analyses: explanations/{name}/"]
                        else:
                            detail.append("SHAP and LIME explicitly skipped for this run.")
                        (dest / "best_model_analysis.txt").write_text("\n".join(detail) + "\n", encoding="utf-8")
                    # Checkpoint completed work, so interrupted runs remain inspectable.
                    pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)
                    state.update(last_completed=f"{ratio}/{method}/{name}", completed_evaluations=len(summary))
                    write_json(output / "run_status.json", state)
                comparison = [r for r in summary if r["split"] == ratio and r["validation"] == method
                              and not r["model"].endswith("baseline")]
                test_leader = min(comparison, key=lambda r: (r["mae"], r["model"]))
                leader_name = test_leader["model"]
                leader_predictions = pd.read_csv(dest / f"{leader_name}_test_predictions.csv")
                leader_lines = [
                    f"Highest observed test performance: {leader_name}",
                    "EXPLORATORY: chosen after viewing test errors. Its error is subject to selection bias.",
                    f"Training-only CV selected {winner}. That selection remains unchanged.",
                    f"Metrics: {json.dumps(test_leader)}",
                    "Largest held-out errors:",
                    leader_predictions.nlargest(5, "absolute_error").to_string(index=False),
                ]
                if explain:
                    leader_lines.append((dest / "explanations" / leader_name / "analysis.txt").read_text(encoding="utf-8"))
                    leader_lines.append(f"Separate SHAP and LIME outputs: explanations/{leader_name}/")
                else:
                    leader_lines.append("SHAP and LIME explicitly skipped for this run.")
                (dest / "highest_test_performance_analysis.txt").write_text(
                    "\n".join(leader_lines) + "\n", encoding="utf-8")
        pd.DataFrame(selections).to_csv(output / "selected_models.csv", index=False)
        write_report(output, summary, selections, audit, explain)
        state.update(status="complete", result_count=len(summary),
                     completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(output / "run_status.json", state)
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "run_status.json", state)
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", type=Path, default=Path("results/teacher_study"))
    parser.add_argument("--skip-explanations", action="store_true")
    parser.add_argument("--explain-max-samples", type=int, default=0, help="0 explains every held-out arm")
    parser.add_argument("--shap-samples", type=int, default=256)
    parser.add_argument("--lime-samples", type=int, default=2000)
    args = parser.parse_args()
    if args.explain_max_samples < 0 or args.shap_samples < 32 or args.lime_samples < 100:
        parser.error("Explanation limit must be nonnegative; SHAP >=32 and LIME >=100 samples")
    run_study(load_config(args.config), args.output, explain=not args.skip_explanations,
              explain_max_samples=args.explain_max_samples, shap_samples=args.shap_samples,
              lime_samples=args.lime_samples)


if __name__ == "__main__":
    main()
