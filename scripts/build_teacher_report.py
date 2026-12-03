"""Build the teacher-facing Markdown report from the completed study artifacts."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "mean_baseline": "Mean baseline", "median_baseline": "Median baseline",
    "ridge": "Ridge regression", "elastic_net": "Elastic Net regression",
    "svr": "Support Vector Regression (RBF)", "knn": "K-nearest-neighbor regression",
    "decision_tree": "Decision Tree regression", "random_forest": "Random Forest regression",
    "extra_trees": "Extra Trees regression", "gradient_boosting": "Gradient Boosting regression",
}
METHODS = {"group_kfold": "Grouped 5-fold CV", "leave_one_participant_out": "Leave-one-participant-out CV"}


def read_json(path):
    return json.loads(Path(path).read_text())


def md_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join([
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ])


def build(study, output):
    study, output = Path(study), Path(output)
    status = read_json(study / "run_status.json")
    assert status["status"] == "complete" and status["explanations_requested"]
    plan, config = read_json(study / "study_plan.json"), read_json(study / "run_config.json")
    audit, provenance = read_json(study / "preprocessing_audit.json"), read_json(study / "provenance.json")
    verification = read_json(ROOT / "reports/teacher_study_verification.json")
    assert Path(verification["study"]).resolve() == study.resolve() and verification["status"] == "passed"
    comparison = pd.read_csv(study / "comparison.csv")
    selections = pd.read_csv(study / "selected_models.csv")
    cohort = pd.read_csv(study / "evaluation_cohort.csv")
    link = lambda path: f"[{path.name}]({Path(os.path.relpath(path, output.parent)).as_posix()})"
    lines = [
        "# Upper-limb dystonia assessment: model training, validation and explainability report",
        "", "**Completed:** 3 December 2026  ",
        "**Study:** `results/teacher_study_run1`  ",
        "**Status:** Training, evaluation, SHAP, LIME and artifact verification completed.",
        "", "## 1. What was completed against the teacher’s requirements", "",
        md_table(["Requirement", "Work completed", "Status"], [
            ["60:40, 70:30 and 80:20 splits", "Three participant-separated train/test experiments; exact tables and actual ratios saved", "Complete"],
            ["At least eight suitable ML models", "Eight regression algorithms and two additional baselines", "Complete"],
            ["Two validation methods", "Grouped 5-fold CV and leave-one-participant-out CV inside each training partition", "Complete"],
            ["Prevent leakage", "Participant grouping, overlap checks, training-only fitting/tuning, training-only explanation backgrounds", "Implemented and audited"],
            ["Upper-limb data only", "Shoulder, elbow and wrist features; lower-limb and head landmarks excluded from model inputs", "Complete for proximal-arm task"],
            ["Explain preprocessing and identify split input", "Upstream processing, local cleaning, feature table and exact split files documented below", "Complete"],
            ["LIME and SHAP separately for all models", "Both methods applied to every held-out arm for all 60 saved fitted models", "Complete"],
            ["Separate highest-performance model analysis", "Training-CV-selected model and exploratory observed test leader analyzed separately", "Complete"],
            ["Check MVC percentage", "Workbook/landmarks inspected; matching EMG/force and MVC reference are unavailable", "Checked; cannot calculate measured %MVC from these inputs"],
            ["Synthetic data (optional)", "No synthetic clinical observations generated", "Deferred"],
            ["Prepare an understandable report", "This Markdown report, plain-text reports, CSV comparisons, figures and audit records", "Complete"],
        ]),
        "", "There are **10 model families × 3 splits × 2 validation methods = 60 saved fitted evaluation models**. "
        "The eight learned regressors exclude the two baselines. Hyperparameter search fitted additional temporary CV estimators; "
        "60 is the count of saved refitted study models, not every intermediate fit. These models are separate from the website’s legacy model setup.",
        "", "## 2. Research question, dataset and upper-limb scope", "",
        "The task is to estimate one clinician’s **proximal-arm dystonia amplitude at rest**, using 2D movement coordinates from sitting recordings. "
        "This is score regression within a dyskinetic cerebral palsy cohort. The selected target is one Dyskinesia Impairment Scale (DIS) item; it is not a diagnosis, a healthy-versus-CP classifier, total DIS, or a direct measurement of muscle activation.",
        "", "The source is the [MODYS-video release](https://zenodo.org/records/5638470). "
        "The supplied assignment explicitly permits shoulder → elbow → wrist analysis. Both arms are retained as separate samples, while participant membership controls every split.",
        "", md_table(["Side", "Coordinates used", "Clinical target", "Target conversion"], [
            ["Right", "`shoulder1`, `elbow1`, `wrist1`: x, y, likelihood", "`D_RAP_R_tA`", "Raw 0–4 rating / 4"],
            ["Left", "`shoulder2`, `elbow2`, `wrist2`: x, y, likelihood", "`D_LAP_R_tA`", "Raw 0–4 rating / 4"],
        ]),
        "", "Rater **1** is used throughout this run. Labels are 0, 0.25, 0.50, 0.75 and 1.00; predictions are continuous and clipped to [0, 1]. "
        "A prediction of 0.75 is a normalized amplitude estimate, not a 75% probability of disease.",
        "", "**Hand-specific limitation:** wrists are tracked, but there are no finger landmarks or a hand-function target in this selected task. "
        "The report therefore describes upper-limb/proximal-arm assessment. Finger-specific or distal-hand assessment requires suitable measurements and labels.",
        "", "### 2.1 Actual cohort and exclusions", "",
        md_table(["Stage", "Count"], [
            ["Sitting coordinate CSVs available", audit["coordinate_files"]],
            ["Recordings with selected rater’s clinical row", audit["selected_clinical_recordings"]],
            ["Possible arm samples: 66 recordings × 2 arms", 132],
            ["Missing/not-scored arm label", 1],
            ["Additional labeled arms excluded by tracking-quality rules", 11],
            ["Final eligible arms", audit["eligible_arm_samples"]],
            ["Eligible recordings", audit["eligible_recordings"]],
            ["Eligible participants", audit["eligible_participants"]],
            ["Left / right eligible arms", "59 / 61"],
        ]),
        "", md_table(["Normalized label", "Eligible arm samples"],
                     [(f"{score:.2f}", count) for score, count in cohort.target_score.value_counts().sort_index().items()]),
        "", "The labels are imbalanced, particularly at 0.25. Overall error alone does not establish reliable performance at every severity level.",
        "", "## 3. Which files entered training and testing?", "",
        md_table(["File/path", "Role"], [
            ["`data/raw/data_stickfigure_coordinates_sitting.zip`", "Published sitting coordinates; checksum verified"],
            ["`data/raw/data_stickfigure_coordinates_sitting/*.csv`", "94 extracted coordinate recordings"],
            ["`data/raw/data_clinical_scoring.xlsx`", "Recording, participant, timepoint, rater and clinical labels"],
            ["`data/raw/README_data_clinical_scoring.xlsx`", "Clinical variable definitions"],
            ["`data/processed/manifest.csv`", "Matched recording/participant/arm/label identities"],
            ["`data/processed/features.csv`", "Generated feature table before eligibility filtering"],
            ["`results/teacher_study_run1/evaluation_cohort.csv`", "Exact 120 eligible rows used by this study"],
            ["`results/teacher_study_run1/<split>/train.csv`", "Exact training rows for that ratio"],
            ["`results/teacher_study_run1/<split>/test.csv`", "Exact held-out test rows for that ratio"],
        ]),
        "", "**Direct answer:** training calls `build_features()` to rebuild the table and saves `data/processed/features.csv`. "
        "It filters eligible rows from that same in-memory table, then splits them by `participant_id`. "
        "It does not randomly split raw frames or blindly reuse an arbitrary preprocessed CSV. "
        "Only the 12 named features below enter X; `target_score` supplies y. IDs and metadata control matching/grouping and are excluded from X.",
        "", "## 4. Preprocessing: what was already done and what we added", "",
        "### 4.1 Processing already present in the supplied files", "",
        "The researchers already acquired the videos and extracted 2D pose coordinates using DeepLabCut. "
        "All 94 restored coordinate filenames end in `filtered.csv`. These are supplied pose-estimation outputs, not untouched video or raw muscle signals. "
        "The supplied README/workbook does not establish the exact upstream filter parameters. Our subsequent cleaning is an additional processing stage. "
        "We did not retrain DeepLabCut, process new videos, or claim that these coordinates came from a pose model independent of the study videos.",
        "", "### 4.2 Local processing applied for this run", "",
        md_table(["Step", "Actual rule / setting"], [
            ["Parse coordinate CSV", "Three-row DeepLabCut header; ordered integer frame indices; absent frame rows retained as missing"],
            ["Match labels", "Use recording ID, participant, timepoint, rater 1 and arm side; reject ambiguous joins"],
            ["Validate target", "Require raw rating 0–4 and maximum 4; verify supplied normalized score; missing/999 excluded"],
            ["Select upper-limb landmarks", "Shoulder, elbow and wrist for the arm; both shoulders used only for scale normalization"],
            ["Tracking mask", "Finite coordinates and likelihood strictly >0.8 and ≤1"],
            ["Interpolation", "Linear interpolation of internal gaps up to five frames; no endpoint filling or long-gap bridging"],
            ["Smoothing", "Segment-wise Savitzky–Golay filter, nominal window 7 frames and polynomial order 2; short segments use an admissible shorter odd window or remain unsmoothed"],
            ["Coordinate reference", "Subtract the arm’s shoulder position"],
            ["Scale normalization", "Divide relative distances by median confident bilateral shoulder width; usable widths ≥5 pixels"],
            ["Original tracking coverage", "At least 60% of frames with all three arm landmarks originally valid"],
            ["Valid observations", "At least two seconds’ worth of valid frames at 25 Hz; not necessarily one continuous two-second interval"],
            ["Speed quality", "At least 20 valid adjacent frame pairs; derivatives do not bridge missing segments"],
            ["Geometry check", "Reject arms with entirely degenerate elbow geometry or missing required normalization scale"],
            ["Feature missingness", "Median imputation learned inside each CV training pipeline; empty training features retained with the imputer’s zero fallback"],
            ["Feature scaling", "StandardScaler inside the pipeline for Ridge, Elastic Net, SVR and KNN; no scaling for trees/baselines"],
        ]),
        "", "Deterministic coordinate processing uses only the individual recording. Learned imputation and scaling are fitted separately within every inner training fold, "
        "then refitted on the outer training partition. No test-set statistics fit these steps. Thresholds are engineering settings, not validated clinical cutoffs.",
        "", "### 4.3 The 12 model features", "",
        md_table(["Feature", "Meaning / units"], [
            ["`angle_median`", "Median projected shoulder–elbow–wrist angle, degrees"],
            ["`angle_std`", "Standard deviation of projected elbow angle, degrees"],
            ["`angle_iqr`", "75th minus 25th percentile of projected elbow angle, degrees"],
            ["`angle_range`", "Maximum minus minimum projected elbow angle, degrees"],
            ["`wrist_x_std`", "Horizontal variability of shoulder-relative wrist position, shoulder-width units"],
            ["`wrist_y_std`", "Vertical variability of shoulder-relative wrist position, shoulder-width units"],
            ["`wrist_radius_median`", "Median wrist distance from its coordinate-wise median relative position, shoulder-width units"],
            ["`wrist_radius_p90`", "90th percentile of the same wrist displacement radius"],
            ["`speed_median`", "Median valid adjacent-frame wrist speed, shoulder widths/second"],
            ["`speed_p90`", "90th percentile of wrist speed"],
            ["`speed_std`", "Standard deviation of wrist speed"],
            ["`path_per_valid_second`", "Mean valid adjacent-frame wrist speed; path rate over valid intervals"],
        ]),
        "", "Angles and positions are camera-projected 2D measurements. Camera viewpoint can affect their values.",
        "", "## 5. Train/test splits and leakage prevention", "",
    ]
    split_rows = []
    for ratio in plan["ratios"]:
        d = read_json(study / ratio / "split_audit.json")
        split_rows.append([ratio.replace("_", ":"), len(d["train_participants"]), len(d["test_participants"]),
                           d["train_rows"], d["test_rows"], f"{100*d['actual_test_participant_fraction']:.2f}%",
                           f"{100*d['actual_test_row_fraction']:.2f}%"])
    lines += [md_table(["Requested train:test", "Train participants", "Test participants", "Train arms", "Test arms", "Actual test participants", "Actual test rows"], split_rows),
              "", "Seed = **42**. GroupShuffleSplit operates on participants. Small-cohort rounding and unequal participant recording counts explain deviations "
              "from exact row percentages. All models and both validation methods share the same held-out participants within each ratio. "
              "The ratios reuse participants, so their test results are not independent replications.",
              "", "The implemented and checked safeguards are:", "",
              "1. Keep both arms and every visit of a participant in the same partition.",
              "2. Reject overlapping participants, video IDs, sample IDs or coordinate paths between training and test.",
              "3. Reject duplicate sample IDs, conflicting recording ownership and identical coordinate contents assigned to different participants.",
              "4. Supply only the explicit 12-feature whitelist to estimators; exclude IDs, labels, rater and tracking metadata.",
              "5. Fit imputation/scaling within each inner training fold and refit only on outer training rows.",
              "6. Tune parameters and select the preferred model using training-only CV scores before evaluating the test partition.",
              "7. Use training rows exclusively for the SHAP background and LIME feature distribution.",
              "8. Save participant assignments, source/data hashes, parameters, predictions and model bundles for inspection.",
              "", "**Remaining scope of leakage control:** these checks protect the score-regression experiment. "
              "The original researchers refined pose tracking with study videos, so this does not independently validate pose extraction on unseen people/cameras. "
              "Exact-content checks also do not detect every possible near-duplicate recording.",
              "", "## 6. Models trained and parameter search", "",
              md_table(["Model", "Why included", "Scaled?", "Search / fixed settings"], [
                  ["Ridge regression", "Regularized linear relationship; useful with correlated features", "Yes", "alpha = 1, 10, 100"],
                  ["Elastic Net regression", "Linear model combining L1 and L2 regularization", "Yes", "alpha = 0.01, 0.1; l1_ratio = 0.2, 0.8; max_iter = 20,000"],
                  ["SVR, RBF kernel", "Nonlinear score regression with regularization", "Yes", "C = 0.1, 1; epsilon = 0.05, 0.1; kernel = rbf"],
                  ["KNN regression", "Local similarity-based comparison", "Yes", "neighbors = 1, 3; weights = uniform, distance"],
                  ["Decision Tree regression", "Simple nonlinear split-based model", "No", "max_depth = 2, 4; min_samples_leaf = 2, 5"],
                  ["Random Forest regression", "Averaged randomized trees", "No", "200 trees; max_depth = 3, unrestricted; min_samples_leaf = 2, 5"],
                  ["Extra Trees regression", "Ensemble with additional split randomization", "No", "200 trees; max_depth = 3, unrestricted; min_samples_leaf = 2, 5"],
                  ["Gradient Boosting regression", "Sequential trees correcting preceding residuals", "No", "n_estimators = 50, 100; max_depth = 1, 2"],
                  ["Mean baseline", "Training-label mean comparison", "No", "No tuned parameters"],
                  ["Median baseline", "Training-label median comparison aligned with MAE", "No", "No tuned parameters"],
              ]),
              "", "Unless listed, library defaults apply to the recorded scikit-learn version. Randomized estimators use seed 42. "
              "The search uses one worker and fails on fitting errors. All score predictions are clipped to [0, 1] during tuning, testing and explanations.",
              "", "## 7. Two validation methods and model-selection procedure", "",
              "### 7.1 Participant-grouped 5-fold CV", "",
              "Within each outer training partition, GroupKFold forms five folds of participants. "
              "Each candidate setting is trained on four groups and evaluated on the remaining group, cycling through all five. "
              "The lowest mean validation-fold MAE determines each model’s settings.",
              "", "### 7.2 Leave-one-participant-out CV", "",
              "Within the same outer training partition, one participant is left out at a time. "
              "This gives 20, 23 or 27 validation folds for the 60:40, 70:30 and 80:20 splits respectively. "
              "Parameter selection again uses mean fold MAE. Because each fold contains one participant, this averages participant-wise validation errors equally.",
              "", "For each method, all eight regressors are compared using their training-only CV scores. "
              "The winning regressor is selected before test evaluation; baselines remain additional comparisons. "
              "Each tuned model is refitted on all outer training rows, then evaluated once on that ratio’s test participants. "
              "The CV score is reused for tuning/model selection and may be optimistic; the outer test assesses that selection procedure.",
              "", "The prespecified primary setting is **80:20 with grouped 5-fold tuning**. "
              "The configuration also contains legacy `inner_folds=3` and `final_model=random_forest` fields; "
              "the new teacher study does not use those to choose its folds or final winner. "
              "Its actual methods and primary setting are recorded in `study_plan.json`.",
              "", "## 8. Evaluation metrics", "",
              md_table(["Metric", "Interpretation"], [
                  ["CV MAE", "Mean of inner validation-fold MAEs, used for parameter/model selection"],
                  ["Test MAE", "Mean absolute error across held-out arm samples; lower is better"],
                  ["Test RMSE", "Root mean squared held-out error; penalizes larger deviations"],
                  ["Test R²", "Variation explained relative to the held-out label mean; may be negative"],
                  ["Participant-balanced MAE", "Compute each test participant’s mean arm error, then average participants equally"],
                  ["Left/right MAE", "Error within each arm side, exported separately"],
              ]),
              "", "MAE 0.14 means an average error of 0.14 on the normalized 0–1 target, or approximately 0.56 units on the original 0–4 item. "
              "These are regression errors, not classification-accuracy percentages.",
              "", "## 9. Results for all models, splits and validations", "",
              "**Selected** denotes the model chosen by training-only CV, not the model with the lowest observed test error. "
              "Full precision and additional columns are available in [the comparison CSV](teacher_study_comparison.csv).", "",
              "![All model comparisons; green denotes training-CV selection](teacher_study_comparison.png)", ""]
    for ratio in plan["ratios"]:
        for method, label in METHODS.items():
            rows = comparison.loc[(comparison.split == ratio) & (comparison.validation == method)]
            lines += [f"### {ratio.replace('_', ':')} — {label}", "",
                      md_table(["Model", "CV MAE", "Test MAE", "Test RMSE", "Test R²", "Participant-balanced MAE", "Selected"],
                               [[NAMES[r.model], f"{r.cv_mae:.4f}", f"{r.mae:.4f}", f"{r.rmse:.4f}", f"{r.r2:.4f}",
                                 f"{r.participant_balanced_mae:.4f}", "Yes" if r.selected_by_cv else ""] for r in rows.itertuples()]), ""]
    lines += ["## 10. Training-selected models versus observed test leaders", "",
              "These are two different comparisons. A test leader is reported to address the request for the highest observed performance; "
              "choosing it after inspecting the test labels introduces selection bias and requires new confirmation data.", ""]
    leaders = []
    for r in selections.itertuples():
        candidates = comparison.loc[(comparison.split == r.split) & (comparison.validation == r.validation)
                                    & ~comparison.model.str.endswith("baseline")]
        leader = candidates.sort_values(["mae", "model"]).iloc[0]
        leaders.append([r.split.replace("_", ":"), METHODS[r.validation], NAMES[r.model], f"{r.mae:.4f}", NAMES[leader.model], f"{leader.mae:.4f}"])
    lines += [md_table(["Split", "Validation", "Selected by training CV", "Its test MAE", "Observed test leader (exploratory)", "Leader test MAE"], leaders), "",
              "### 10.1 Primary selected model: Ridge regression", ""]
    primary_folder = study / "80_20/group_kfold"
    ridge = comparison.loc[(comparison.split == "80_20") & (comparison.validation == "group_kfold") & (comparison.model == "ridge")].iloc[0]
    lines += [f"Training CV selected **Ridge, alpha=10**: CV MAE **{ridge.cv_mae:.4f}**, held-out MAE **{ridge.mae:.4f}**, "
              f"RMSE **{ridge.rmse:.4f}**, R² **{ridge.r2:.4f}**. It trained on 97 arms from 27 participants and was tested on 23 arms from 7 disjoint participants.", "",
              "### 10.2 Primary observed test leader: Extra Trees", ""]
    et = comparison.loc[(comparison.split == "80_20") & (comparison.validation == "group_kfold") & (comparison.model == "extra_trees")].iloc[0]
    lines += [f"Extra Trees produced the lowest observed MAE in the primary test comparison: **{et.mae:.4f}**, "
              f"RMSE **{et.rmse:.4f}**, R² **{et.r2:.4f}**. It was not selected by the primary training CV. "
              "This is an exploratory observed result, not proof of a universally superior model.", "",
              "### 10.3 Separate SHAP and LIME analysis of both primary models", ""]
    for model in ("ridge", "extra_trees"):
        folder = primary_folder / "explanations" / model
        shap = pd.read_csv(folder / "shap_global.csv")
        lime = pd.read_csv(folder / "lime_aggregate.csv")
        fidelity = pd.read_csv(folder / "lime_fidelity.csv")
        lines += [f"#### {NAMES[model]} — SHAP", "",
                  md_table(["Rank", "Feature", "Mean absolute SHAP (score units)"],
                           [[i, f"`{r.feature}`", f"{r.mean_absolute_shap:.6f}"] for i, r in enumerate(shap.itertuples(), 1)]), "",
                  f"#### {NAMES[model]} — LIME", "",
                  md_table(["Rank", "Feature", "Mean absolute local weight"],
                           [[i, f"`{r.feature}`", f"{r.mean_absolute_local_weight:.6f}"] for i, r in enumerate(lime.itertuples(), 1)]), "",
                  f"Mean local surrogate R²: **{fidelity.local_surrogate_r2.mean():.3f}**; "
                  f"**{(fidelity.local_surrogate_r2 < .5).mean():.1%}** of explained samples have local R² below 0.5. "
                  "LIME R² measures its surrogate fit, not the original model’s clinical predictive performance.", "",
                  f"#### {NAMES[model]} — largest held-out errors", ""]
        prediction = pd.read_csv(primary_folder / f"{model}_test_predictions.csv")
        lines += [md_table(["Arm sample", "Participant", "Clinical score", "Prediction", "Absolute error"],
                           [[r.sample_id, r.participant_id, f"{r.target_score:.2f}", f"{r.predicted_score:.4f}", f"{r.absolute_error:.4f}"]
                            for r in prediction.nlargest(5, "absolute_error").itertuples()]), ""]
        sides = pd.read_csv(primary_folder / f"{model}_side_metrics.csv")
        lines += [md_table(["Side", "Test arms", "MAE", "RMSE"],
                           [[r.arm_side, r.samples, f"{r.mae:.4f}", f"{r.rmse:.4f}"] for r in sides.itertuples()]), ""]
        example = prediction.nlargest(1, "absolute_error").iloc[0]
        shap_local = pd.read_csv(folder / "shap_local.csv")
        lime_local = pd.read_csv(folder / "lime_local.csv")
        sh = shap_local.loc[shap_local.sample_id == example.sample_id].copy()
        li = lime_local.loc[lime_local.sample_id == example.sample_id].copy()
        sh = sh.loc[sh.shap_value.abs().sort_values(ascending=False).index].head(3)
        li = li.loc[li.weight.abs().sort_values(ascending=False).index].head(3)
        lines += [f"#### {NAMES[model]} — one local explanation example", "",
                  f"Largest-error arm `{example.sample_id}`: clinical score **{example.target_score:.2f}**, "
                  f"prediction **{example.predicted_score:.4f}**. The SHAP base value is **{sh.base_value.iloc[0]:.4f}**. "
                  "The three largest-magnitude signed effects below illustrate this one prediction; all 12 contributions, rather than just these three, are needed for reconstruction.", "",
                  md_table(["SHAP feature", "Signed contribution to score"],
                           [[f"`{r.feature}`", f"{r.shap_value:+.6f}"] for r in sh.itertuples()]), "",
                  md_table(["LIME feature", "Signed local coefficient"],
                           [[f"`{r.feature}`", f"{r.weight:+.6f}"] for r in li.itertuples()]), "",
                  "A positive SHAP contribution moves this prediction above its reference expectation; a negative contribution moves it below. "
                  "A LIME coefficient describes the fitted local surrogate response to a standardized feature change; it is not a SHAP contribution.", ""]
    lines += ["Median projected elbow angle (`angle_median`) is the strongest feature in both explainers for these primary models. "
              "Other contributors differ between models and explanation methods. "
              "Global importance measures magnitude, not whether a feature consistently increases or decreases severity. "
              "Signed effects are exported per arm in `shap_local.csv` and `lime_local.csv`.", "",
              "## 11. SHAP and LIME separately for every model", "",
              "### 11.1 Explanation procedure", "",
              "**SHAP:** model-agnostic Kernel SHAP explains the complete clipped prediction pipeline. "
              "Each fitted model uses 20 training rows as its reference background, seed 42 and 256 coalition samples per explained arm (`l1_reg=0`). "
              "This is a sampling approximation, not an exact enumeration of every feature coalition. "
              "Local contributions and base values reconstruct predictions; global rankings average absolute local contributions.", "",
              "**LIME:** tabular regression explanations use training-only imputed feature statistics, no continuous-feature discretization, "
              "all 12 features and 2,000 perturbations per arm. "
              "The exported coefficients describe the positive predicted response in training-standardized feature coordinates. "
              "Absolute weights are aggregated across the held-out arms; local surrogate R² is recorded for every explanation. "
              "The first three examples per model also have HTML exports.", "",
              "Every held-out arm was explained for every model: **2,120 prediction instances × two explanation methods**. "
              "This count repeats the same participants/arms across algorithms and experiments; it does not increase cohort size.", "",
              "**Interpretation rules:** SHAP values use prediction-score units; LIME weights use standardized perturbation coordinates, "
              "so their magnitudes are not directly interchangeable. Correlated features can share attribution; perturbations can describe implausible "
              "motion combinations. A weak LIME surrogate should not support a strong feature conclusion. "
              "Constant baselines have no nonzero feature contributions; arbitrary ordering of zero weights is not an importance ranking. "
              "The R² of a constant-response surrogate can be numerically unstable and is not meaningful baseline fidelity.", "",
              "### 11.2 Per-model SHAP results", ""]
    for ratio in plan["ratios"]:
        for method, label in METHODS.items():
            records = []
            for name in plan["models"]:
                folder = study / ratio / method / "explanations" / name
                values = pd.read_csv(folder / "shap_global.csv")
                top = values.loc[values.mean_absolute_shap > 1e-10].head(3)
                records.append([NAMES[name], "; ".join(f"`{r.feature}` ({r.mean_absolute_shap:.4f})" for r in top.itertuples()) or "No nonzero feature effects"])
            lines += [f"#### {ratio.replace('_', ':')} — {label}", "", md_table(["Model", "Top three SHAP features (mean absolute contribution)"], records), ""]
    lines += ["### 11.3 Per-model LIME results", ""]
    for ratio in plan["ratios"]:
        for method, label in METHODS.items():
            records = []
            for name in plan["models"]:
                folder = study / ratio / method / "explanations" / name
                values = pd.read_csv(folder / "lime_aggregate.csv")
                fidelity = pd.read_csv(folder / "lime_fidelity.csv")
                top = values.loc[values.mean_absolute_local_weight > 1e-10].head(3)
                records.append([NAMES[name], "; ".join(f"`{r.feature}` ({r.mean_absolute_local_weight:.4f})" for r in top.itertuples()) or "No nonzero feature effects",
                                "Not meaningful for constant baseline" if name.endswith("baseline") else f"{fidelity.local_surrogate_r2.mean():.3f}",
                                "—" if name.endswith("baseline") else f"{(fidelity.local_surrogate_r2 < .5).mean():.1%}"])
            lines += [f"#### {ratio.replace('_', ':')} — {label}", "",
                      md_table(["Model", "Top three LIME features (mean absolute local weight)", "Mean local R²", "Local R² <0.5"], records), ""]
    lines += ["### 11.4 Where the full separate analyses are saved", "",
              "For each ratio, validation method and model:", "",
              "```text", "results/teacher_study_run1/<split>/<validation>/explanations/<model>/",
              "  shap_local.csv          # per-arm signed SHAP contributions, base and prediction",
              "  shap_global.csv         # all 12 global SHAP importances",
              "  shap_importance.png", "  lime_local.csv          # per-arm signed local coefficients",
              "  lime_aggregate.csv      # all 12 aggregated absolute local weights",
              "  lime_fidelity.csv       # surrogate R², surrogate and pipeline predictions",
              "  lime_importance.png", "  lime_example_1.html     # also examples 2 and 3",
              "  metadata.json           # training/background/explained IDs and settings",
              "  analysis.txt", "```", "",
              "Each split/method also contains `best_model_analysis.txt` and `highest_test_performance_analysis.txt`. "
              "The latter explicitly labels test-based selection as exploratory.", "",
              "## 12. Can MVC percentage be calculated?", "",
              "**Assumption:** MVC means maximal voluntary contraction. **Conclusion:** a measured %MVC cannot be calculated from the available coordinates and DIS scores alone.", "",
              "The restored clinical workbook has 64 columns and no EMG, MVC, force, torque or grip fields. "
              "The release supplies pose coordinates and clinical ratings, without matching maximal-contraction reference recordings. "
              "This inspection is recorded in [the scope evidence](teacher_study_scope_evidence.json).", "",
              "For an EMG-based task, the conceptual calculation would be:", "",
              "```text", "%MVC = 100 × processed task EMG amplitude / matching MVC-reference EMG amplitude", "```", "",
              "The numerator and denominator require a compatible muscle, processing method and reference protocol. "
              "A force-based analysis instead requires compatible task force and force-MVC reference measurements. "
              "EMG and force measurements are not interchangeable. Multiplying DIS, tracking coverage or a regression prediction by 100 does not produce MVC. "
              "See the [CEDE normalization guidance](https://cede.isek.org/method/1/4/) and "
              "[CEDE amplitude-normalization paper](https://doi.org/10.1016/j.jelekin.2020.102438). "
              "If MVC meant another quantity, its definition and data requirements must be clarified.", "",
              "## 13. Optional synthetic data", "",
              "**Not generated.** This was optional in the teacher’s request. The reported comparisons contain real eligible arm samples only. "
              "Any future augmentation experiment must fit its generator inside training folds, preserve real held-out participants, label synthetic rows "
              "and compare with/without augmentation. Synthetic rows do not create additional independent participants.", "",
              "## 14. Verification, reproducibility and saved artifacts", "",
              "Tests: **31 passed, 3 skipped**. The skipped tests require the separate legacy dashboard model artifacts. "
              "New study checks cover grouping across all ratios/methods, eight distinct regressors, training-only imputation/scaling, invalid identities, "
              "a 60-comparison simulated-fixture integration run, failure reporting and SHAP reconstruction. Simulated test fixtures are not research observations.", "",
              f"The independent real-artifact audit passed for **{verification['comparisons']} comparisons** and "
              f"**{verification['held_out_predictions_checked']:,} repeated held-out predictions**. "
              f"Maximum SHAP additivity error was **{verification['max_shap_additivity_error']:.3g}**. "
              "It recomputed metrics, reproduced predictions from saved bundles, checked training-only imputer statistics, participant assignments, "
              "background membership, explanation coverage and executed-source hashes. "
              "Numerical additivity confirms reconstruction, not attribution stability, causality or clinical validity.", "",
              md_table(["Component", "Recorded version"], [["Python", provenance["python"].split()[0]],
                       *list(provenance["versions"].items()), *list(status["explanation_versions"].items())]), "",
              "The original downloaded files have verified published MD5 checksums. SHA-256 hashes for the feature table, clinical workbook, coordinate "
              "files and source files are recorded in the run’s `provenance.json`. "
              "`run_config.json`, `study_plan.json`, `inner_folds.json`, split audits, tuning CSVs and `uv.lock` document the run.", "",
              "Reproduce from the inner repository folder:", "",
              "```bash", "uv sync", "uv run scripts/download_data.py", "uv run scripts/study_preflight.py --save",
              "uv run -m pytest -q", "uv run -m src.teacher_study --output results/teacher_study_run2",
              "uv run scripts/audit_teacher_study.py results/teacher_study_run2", "```", "",
              "Use a fresh output directory; the runner refuses to mix old and new outputs. "
              "`run_status.json` must show `complete` before treating an experiment as finished. "
              "The study saves evaluation bundles trained only on their outer training participants; it does not install a new all-data model into the website.", "",
              "### 14.1 Selected hyperparameters for every fitted study model", "",
              "The settings below are taken from the best-ranked candidate in each saved CV search. "
              "Each model is subsequently refitted on that split’s outer training data. `None` means unrestricted tree depth.", ""]
    for ratio in plan["ratios"]:
        for method, label in METHODS.items():
            records = []
            for name in plan["models"]:
                cv = pd.read_csv(study / ratio / method / f"{name}_cv.csv")
                best = cv.sort_values("rank_test_score", kind="stable").iloc[0]
                params = ast.literal_eval(best.params)
                text = "; ".join(f"{k.removeprefix('model__')}={v}" for k, v in params.items()) or "No tuned parameters"
                records.append([NAMES[name], text])
            lines += [f"#### {ratio.replace('_', ':')} — {label}", "", md_table(["Model", "Selected parameters"], records), ""]
    lines += ["## 15. Limitations and remaining work", "",
              "- The sample contains 34 participants, with imbalanced ratings and only 7 test participants in the primary split.",
              "- This is a single-source, rater-specific proximal-arm task. No independent external cohort or clinical validation was completed.",
              "- A lower test MAE in one ratio/method is not proof of a universal winner; comparisons reuse participants and no statistical superiority test or uncertainty interval is claimed.",
              "- Coordinate-quality exclusions may remove difficult cases. Performance on excluded arms is not established.",
              "- Viewpoint-dependent 2D features and upstream tracking refinement limit conclusions about deployment on unseen videos/cameras.",
              "- SHAP and LIME describe model associations. Some local LIME fits, particularly KNN/tree cases, are weak; attribution stability across seeds/backgrounds was not studied.",
              "- The study does not provide finger-specific hand-function scores, measured %MVC, synthetic augmentation, or a newly connected website model.",
              "", "The mandatory model/split/validation/explanation/reporting work for the available upper-limb scope is complete. "
              "Teacher clarification is still needed if the intended deliverable specifically requires fingers/distal-hand labels or measured MVC.", "",
              "## 16. Evidence and source references", "",
              "- [MODYS-video dataset and publication files](https://zenodo.org/records/5638470).",
              "- [Haberfehlner et al. (2023), reference study](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1108114/full). Our feature definitions and validation differ; this report does not claim to outperform that paper.",
              "- [Kernel SHAP documentation](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html).",
              "- [LIME documentation](https://lime-ml.readthedocs.io/en/latest/lime.html).",
              "- [CEDE amplitude-normalization guidance](https://cede.isek.org/method/1/4/).",
              "- [Actual comparison CSV](teacher_study_comparison.csv).",
              "- [All feature-importance values](teacher_study_feature_importance.csv).",
              "- [Explanation/fidelity summary](teacher_study_explanation_summary.csv).",
              "- [Artifact-verification record](teacher_study_verification.json).",
              "- [Inspected landmark and workbook evidence](teacher_study_scope_evidence.json).",
              f"- Full run: {link(study / 'study_report.txt')}.",
              f"- Exact eligible cohort: {link(study / 'evaluation_cohort.csv')}.",
              f"- Source/data hashes and software versions: {link(study / 'provenance.json')}.", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Created {output}: {len(lines)} content blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/teacher_study_run1")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/TEACHER_STUDY_REPORT.md")
    args = parser.parse_args()
    build(args.study, args.output)
