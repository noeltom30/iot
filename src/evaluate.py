"""Metrics and plots for predictions made on held-out participants."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def metrics(frame: pd.DataFrame) -> dict:
    errors = (frame.actual_score - frame.predicted_score).abs()
    return {
        "mae": float(mean_absolute_error(frame.actual_score, frame.predicted_score)),
        "rmse": float(root_mean_squared_error(frame.actual_score, frame.predicted_score)),
        "participant_balanced_mae": float(errors.groupby(frame.participant_id).mean().mean()),
        "samples": int(len(frame)), "participants": int(frame.participant_id.nunique()),
    }


def save_evaluation(predictions: pd.DataFrame, output: Path) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    overall, folds, sides = [], [], []
    for model, rows in predictions.groupby("model"):
        overall.append({"model": model, **metrics(rows)})
        for fold, part in rows.groupby("fold"):
            folds.append({"model": model, "fold": fold, **metrics(part)})
        for side, part in rows.groupby("arm_side"):
            sides.append({"model": model, "arm_side": side, **metrics(part)})
    summary = pd.DataFrame(overall)
    fold_table = pd.DataFrame(folds)
    spreads = fold_table.groupby("model").mae.agg(["mean", "std"]).rename(
        columns={"mean": "fold_mae_mean", "std": "fold_mae_std"})
    summary = summary.join(spreads, on="model")
    summary.to_csv(output / "metrics.csv", index=False)
    fold_table.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(sides).to_csv(output / "side_metrics.csv", index=False)
    models = list(predictions.model.unique())
    fig, axes = plt.subplots(2, len(models), figsize=(5 * len(models), 8), squeeze=False)
    for i, model in enumerate(models):
        rows = predictions.loc[predictions.model == model]
        axes[0, i].scatter(rows.actual_score, rows.predicted_score, alpha=.55, s=24)
        axes[0, i].plot([0, 1], [0, 1], "k--", linewidth=1)
        axes[0, i].set(xlabel="Clinician score", ylabel="Held-out prediction", title=model,
                       xlim=(-.04, 1.04), ylim=(-.04, 1.04))
        axes[1, i].scatter(rows.predicted_score, rows.predicted_score - rows.actual_score, alpha=.55, s=24)
        axes[1, i].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1, i].set(xlabel="Held-out prediction", ylabel="Prediction minus clinician score")
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=160)
    plt.close(fig)
    baseline = summary.loc[summary.model == "dummy", "mae"].iloc[0]
    lines = ["# Participant-grouped evaluation", "",
             "Scores estimate one rater's proximal-arm dystonia amplitude at rest on a 0–1 scale.", "",
             "| Model | MAE | RMSE | Participant-balanced MAE | Fold MAE SD |",
             "|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.model} | {row.mae:.4f} | {row.rmse:.4f} | {row.participant_balanced_mae:.4f} | {row.fold_mae_std:.4f} |")
    lines += ["", f"Mean-score baseline MAE: {baseline:.4f}. Lower error is better.", "",
              "These are out-of-fold predictions: neither arm nor any timepoint of the evaluated participant was in that fold's training data.",
              "Hyperparameters are selected using inner grouped folds. Final all-data models are separate inference artifacts, not evaluation results.",
              "", "This is an exploratory research result on a small, single dataset. It does not establish diagnostic or clinical validity.",
              "Tracking was originally generated and refined by the dataset authors; this evaluates score estimation from those coordinates, not generalization of video pose extraction.",
              "Feature importance describes model associations and is not causal evidence."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
