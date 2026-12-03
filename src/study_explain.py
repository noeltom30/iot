"""Separate Kernel SHAP and LIME analyses of held-out arm predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES


def explain_model(model, train, test, output: Path, *, seed=42,
                  background_size=20, max_samples=0, shap_samples=256, lime_samples=2000):
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    output.mkdir(parents=True, exist_ok=True)
    # Both explainers operate in original feature units, with training-only imputation.
    imputer = model.named_steps["imputer"]
    training = imputer.transform(train[FEATURE_NAMES])
    selected = test.sort_values("sample_id")
    if max_samples and len(selected) > max_samples:
        selected = selected.sample(max_samples, random_state=seed).sort_values("sample_id")
    values = imputer.transform(selected[FEATURE_NAMES])
    rng = np.random.default_rng(seed)
    background_indices = rng.choice(len(training), min(background_size, len(training)), replace=False)
    background = training[background_indices]

    def predict(matrix):
        return np.clip(model.predict(pd.DataFrame(matrix, columns=FEATURE_NAMES)), 0, 1)

    # Kernel SHAP explains the same clipped pipeline output as the evaluation.
    previous_state = np.random.get_state()
    try:
        np.random.seed(seed)
        explainer = shap.KernelExplainer(predict, background, feature_names=FEATURE_NAMES)
        contributions = np.asarray(explainer.shap_values(
            values, nsamples=shap_samples, l1_reg=0.0, silent=True))
    finally:
        np.random.set_state(previous_state)
    contributions = contributions.reshape(len(values), len(FEATURE_NAMES))
    predicted = predict(values)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    residual = predicted - (expected + contributions.sum(axis=1))
    if not np.allclose(residual, 0, atol=1e-5):
        raise ValueError("SHAP contributions do not reconstruct pipeline predictions")
    shap_rows = []
    for i, row in enumerate(selected.itertuples()):
        for j, feature in enumerate(FEATURE_NAMES):
            shap_rows.append({"sample_id": row.sample_id, "participant_id": row.participant_id,
                              "feature": feature, "value": float(values[i, j]),
                              "shap_value": float(contributions[i, j]), "base_value": expected,
                              "prediction": float(predicted[i]), "actual_score": row.target_score,
                              "additivity_residual": float(residual[i])})
    pd.DataFrame(shap_rows).to_csv(output / "shap_local.csv", index=False)
    shap_global = pd.DataFrame({"feature": FEATURE_NAMES,
                               "mean_absolute_shap": np.abs(contributions).mean(axis=0)})
    shap_global = shap_global.sort_values("mean_absolute_shap", ascending=False)
    shap_global.to_csv(output / "shap_global.csv", index=False)

    lime = LimeTabularExplainer(training, feature_names=FEATURE_NAMES, mode="regression",
                               discretize_continuous=False, random_state=seed)
    lime_rows, fidelity = [], []
    for i, row in enumerate(selected.itertuples()):
        explanation = lime.explain_instance(values[i], predict,
                                           num_features=len(FEATURE_NAMES), num_samples=lime_samples)
        # LIME regression label 1 describes the positive predicted response.
        for index, weight in explanation.as_map()[1]:
            lime_rows.append({"sample_id": row.sample_id, "participant_id": row.participant_id,
                              "feature": FEATURE_NAMES[index], "weight": float(weight)})
        fidelity.append({"sample_id": row.sample_id, "local_surrogate_r2": float(explanation.score),
                         "surrogate_prediction": float(np.ravel(explanation.local_pred)[0]),
                         "prediction": float(predicted[i]), "actual_score": row.target_score})
        if i < 3:
            explanation.save_to_file(str(output / f"lime_example_{i + 1}.html"))
    local = pd.DataFrame(lime_rows)
    local.to_csv(output / "lime_local.csv", index=False)
    pd.DataFrame(fidelity).to_csv(output / "lime_fidelity.csv", index=False)
    lime_global = (local.assign(absolute_weight=local.weight.abs()).groupby("feature")
                   .absolute_weight.mean().sort_values(ascending=False)
                   .rename("mean_absolute_local_weight").reset_index())
    lime_global.to_csv(output / "lime_aggregate.csv", index=False)
    for table, column, filename, title in [
        (shap_global, "mean_absolute_shap", "shap_importance.png", "SHAP: mean absolute contribution"),
        (lime_global, "mean_absolute_local_weight", "lime_importance.png", "LIME: aggregate local weights"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        ordered = table.iloc[::-1]
        ax.barh(ordered.feature, ordered[column])
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)
    metadata = {
        "seed": seed, "explained_sample_ids": selected.sample_id.tolist(),
        "explained_participants": sorted(selected.participant_id.unique().tolist()),
        "training_sample_ids": train.sample_id.tolist(),
        "background_sample_ids": train.iloc[background_indices].sample_id.tolist(),
        "background_size": len(background), "shap_nsamples": shap_samples,
        "lime_num_samples": lime_samples, "shap_expected_value": expected,
        "max_shap_additivity_error": float(np.abs(residual).max()),
        "all_test_samples_explained": len(selected) == len(test),
        "shap_top_features": shap_global.head(5).feature.tolist(),
        "lime_top_features": lime_global.head(5).feature.tolist(),
        "mean_lime_local_r2": float(np.mean([r["local_surrogate_r2"] for r in fidelity])),
        "interpretation": "Associations, not causal or clinical importance. Correlated features can share credit. "
                          "LIME weights use training-standardized features; SHAP values use score units. "
                          "LIME aggregate summarizes these local explanations only. Perturbations may be implausible.",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "analysis.txt").write_text(
        f"Explained {len(selected)} of {len(test)} held-out arm samples.\n"
        f"SHAP highest mean absolute contributions: {', '.join(metadata['shap_top_features'])}.\n"
        f"LIME highest aggregate absolute weights: {', '.join(metadata['lime_top_features'])}.\n"
        f"LIME mean local surrogate R2: {metadata['mean_lime_local_r2']:.4f}. "
        "Inspect lime_fidelity.csv: poor local fits weaken interpretation.\n"
        + metadata["interpretation"] + "\n", encoding="utf-8")
    return metadata
