"""Independently check completed experiment artifacts and export a shareable report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES
from src.study_models import study_models
from src.teacher_study import METHODS, RATIOS, check_separation, error_metrics


def audit(study, destination):
    study, destination = Path(study), Path(destination)
    state = json.loads((study / "run_status.json").read_text())
    assert state["status"] == "complete", "Study has not completed"
    assert state["explanations_requested"], "Full explanation run required"
    table = pd.read_csv(study / "comparison.csv")
    assert len(table) == 60 and not table.duplicated(["split", "validation", "model"]).any()
    expected_models = set(study_models())
    findings, importance_rows, split_rows, selections = [], [], [], []
    max_additivity, checked_predictions = 0., 0
    for ratio in RATIOS:
        train, test = (pd.read_csv(study / ratio / f"{part}.csv") for part in ("train", "test"))
        check_separation(train, test)
        split_rows.append({"split": ratio, "train_participants": train.participant_id.nunique(),
                           "test_participants": test.participant_id.nunique(),
                           "train_arms": len(train), "test_arms": len(test)})
        for method in METHODS:
            folder = study / ratio / method
            rows = table.loc[(table.split == ratio) & (table.validation == method)]
            assert set(rows.model) == expected_models
            folds = json.loads((folder / "inner_folds.json").read_text())
            held_out = set(test.participant_id)
            validation_ids = []
            for fold in folds:
                fit_ids, val_ids = set(fold["training_participants"]), set(fold["validation_participants"])
                assert not fit_ids & val_ids and not (fit_ids | val_ids) & held_out
                assert fit_ids | val_ids == set(train.participant_id)
                validation_ids.extend(val_ids)
            assert sorted(validation_ids) == sorted(train.participant_id.unique())
            selected = json.loads((folder / "selection_before_test.json").read_text())
            candidates = rows.loc[~rows.model.str.endswith("baseline")]
            assert candidates.sort_values(["cv_mae", "model"]).iloc[0].model == selected["model"]
            for row in rows.itertuples():
                prediction = pd.read_csv(folder / f"{row.model}_test_predictions.csv")
                assert set(prediction.sample_id) == set(test.sample_id) and len(prediction) == len(test)
                assert prediction.predicted_score.between(0, 1).all()
                expected = error_metrics(prediction.target_score, prediction.predicted_score, prediction.participant_id)
                for metric in ("mae", "rmse", "participant_balanced_mae"):
                    assert np.isclose(expected[metric], getattr(row, metric), atol=1e-10)
                artifact = joblib.load(folder / f"{row.model}.joblib")
                assert set(artifact["training_participants"]) == set(train.participant_id)
                assert set(artifact["held_out_participants"]) == held_out
                np.testing.assert_allclose(artifact["pipeline"].predict(test[FEATURE_NAMES]).clip(0, 1),
                                           prediction.predicted_score, atol=1e-10)
                wanted_medians = np.nanmedian(train[FEATURE_NAMES], axis=0)
                wanted_medians = np.nan_to_num(wanted_medians, nan=0.)
                np.testing.assert_allclose(artifact["pipeline"].named_steps["imputer"].statistics_, wanted_medians)
                explanation = folder / "explanations" / row.model
                metadata = json.loads((explanation / "metadata.json").read_text())
                assert metadata["all_test_samples_explained"]
                assert set(metadata["training_sample_ids"]) == set(train.sample_id)
                assert set(metadata["background_sample_ids"]) <= set(train.sample_id)
                assert set(metadata["explained_sample_ids"]) == set(test.sample_id)
                shap = pd.read_csv(explanation / "shap_local.csv")
                lime = pd.read_csv(explanation / "lime_local.csv")
                fidelity = pd.read_csv(explanation / "lime_fidelity.csv")
                for local in (shap, lime):
                    assert len(local) == len(test) * len(FEATURE_NAMES)
                    assert set(local.sample_id) == set(test.sample_id)
                    assert not local.duplicated(["sample_id", "feature"]).any()
                    assert set(local.feature) == set(FEATURE_NAMES)
                assert len(fidelity) == len(test)
                reconstructed = shap.groupby("sample_id").shap_value.sum() + shap.groupby("sample_id").base_value.first()
                actual = prediction.set_index("sample_id").predicted_score
                residual = float((reconstructed - actual).abs().max())
                assert residual < 1e-5
                max_additivity = max(max_additivity, residual)
                checked_predictions += len(test)
                top = {}
                for file, metric, label in [("shap_global.csv", "mean_absolute_shap", "SHAP"),
                                            ("lime_aggregate.csv", "mean_absolute_local_weight", "LIME")]:
                    global_table = pd.read_csv(explanation / file)
                    top[label] = global_table.loc[global_table[metric] > 1e-10].head(3).feature.tolist()
                    for feature in global_table.itertuples(index=False):
                        importance_rows.append({"split": ratio, "validation": method, "model": row.model,
                                                "method": label, "feature": feature.feature,
                                                "importance": float(getattr(feature, metric))})
                model_finding = {"split": ratio, "validation": method, "model": row.model,
                                 "test_mae": row.mae, "selected_by_cv": row.model == selected["model"],
                                 "shap_top3": top["SHAP"], "lime_top3": top["LIME"],
                                 "lime_mean_local_r2": float(fidelity.local_surrogate_r2.mean()),
                                 "lime_fraction_local_r2_below_05": float((fidelity.local_surrogate_r2 < .5).mean())}
                findings.append(model_finding)
                if model_finding["selected_by_cv"]:
                    selections.append(model_finding)
    provenance = json.loads((study / "provenance.json").read_text())
    for name, digest in provenance["source_sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, f"Source changed: {name}"
    destination.mkdir(parents=True, exist_ok=True)
    report = {"status": "passed", "study": str(study.resolve()),
              "verified_utc": datetime.now(timezone.utc).isoformat(),
              "comparisons": len(table), "held_out_predictions_checked": checked_predictions,
              "max_shap_additivity_error": max_additivity,
              "checks": ["participant/recording/sample separation", "training-only inner validation",
                         "training-only model selection", "saved model reproduces predictions",
                         "training-only imputer statistics", "training-only explanation background",
                         "full held-out explanation coverage", "SHAP additivity", "metric recomputation",
                         "source hashes match executed provenance"],
              "splits": split_rows, "selected_models": selections}
    (destination / "teacher_study_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    table.to_csv(destination / "teacher_study_comparison.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(destination / "teacher_study_feature_importance.csv", index=False)
    pd.DataFrame(findings).to_csv(destination / "teacher_study_explanation_summary.csv", index=False)
    lines = ["TEACHER STUDY — VERIFIED REAL-DATA RESULTS", "",
             f"Run: {study.resolve()}", "60 comparisons completed: 8 regressors + 2 baselines, 3 ratios, 2 validations.",
             f"Independently checked {checked_predictions} held-out predictions and both explanations for each.",
             "Counts repeat the same arms across models and experiments; they are not independent participants.",
             f"Maximum SHAP additivity error: {max_additivity:.3g}.", "",
             "ACTUAL PARTICIPANT/ARM SPLITS", pd.DataFrame(split_rows).to_string(index=False), "",
             "PRIMARY EXPERIMENT: 80:20 + GROUPED K-FOLD TUNING"]
    primary = table.loc[(table.split == "80_20") & (table.validation == "group_kfold")]
    lines += [primary[["model", "cv_mae", "selected_by_cv", "mae", "rmse", "r2"]].to_string(index=False), "",
              "MODELS SELECTED USING TRAINING-ONLY VALIDATION"]
    for row in selections:
        lines += [f"{row['split']} / {row['validation']}: {row['model']}; test MAE {row['test_mae']:.4f}.",
                  f"  SHAP: {', '.join(row['shap_top3']) or 'no nonzero effects'}.",
                  f"  LIME: {', '.join(row['lime_top3']) or 'no nonzero effects'}.",
                  f"  LIME local mean R2 {row['lime_mean_local_r2']:.3f}; "
                  f"{row['lime_fraction_local_r2_below_05']:.1%} of explanations below R2=0.5."]
    lines += ["", "SEPARATE FINDINGS FOR EVERY MODEL (top three nonzero features)"]
    for row in findings:
        lines.append(f"{row['split']} / {row['validation']} / {row['model']}: "
                     f"SHAP {row['shap_top3']}; LIME {row['lime_top3']}; "
                     f"LIME local mean R2 {row['lime_mean_local_r2']:.3f}.")
    lines += ["", "INTERPRETATION LIMITS",
              "Baseline models are constant: zero effects mean no input feature contributes; arbitrary",
              "ordering of zero SHAP weights is not a feature ranking. R2 for a constant local",
              "response can be unstable numerically and is not meaningful baseline fidelity.",
              "Some LIME local fits are weak: consult the fidelity CSV, not just the feature order.",
              "SHAP additivity verifies numerical reconstruction, not attribution stability or causality.",
              "Test leaders identified after viewing errors are exploratory and subject to selection bias.",
              "Repeated ratios/methods share participants. No external or clinical validation was done.",
              "Raw per-arm predictions, per-model analyses and exploratory test-leader reports are",
              "in the run directory. Full executed-study details follow.", "",
              (study / "study_report.txt").read_text()]
    (destination / "teacher_study_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(3, 2, figsize=(15, 16), sharex=True)
    for i, ratio in enumerate(RATIOS):
        for j, method in enumerate(METHODS):
            data = table.loc[(table.split == ratio) & (table.validation == method)].sort_values("mae", ascending=False)
            colors = ["#15946b" if selected else "#9ca3af" if name.endswith("baseline") else "#3976bb"
                      for selected, name in zip(data.selected_by_cv, data.model)]
            axes[i, j].barh(data.model, data.mae, color=colors)
            axes[i, j].set_title(f"{ratio.replace('_', ':')} / {method}")
            axes[i, j].set_xlabel("Held-out MAE (lower is better)")
    fig.suptitle("Participant-held-out upper-limb regression\nGreen: model selected using training-only CV", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(destination / "teacher_study_comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ("status", "comparisons", "held_out_predictions_checked", "max_shap_additivity_error")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--destination", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    audit(args.study, args.destination)
