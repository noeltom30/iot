# Upper-limb dystonia assessment: model training, validation and explainability report

**Completed:** 3 December 2026  
**Study:** `results/teacher_study_run1`  
**Status:** Training, evaluation, SHAP, LIME and artifact verification completed.

## 1. What was completed against the teacher’s requirements

| Requirement | Work completed | Status |
| --- | --- | --- |
| 60:40, 70:30 and 80:20 splits | Three participant-separated train/test experiments; exact tables and actual ratios saved | Complete |
| At least eight suitable ML models | Eight regression algorithms and two additional baselines | Complete |
| Two validation methods | Grouped 5-fold CV and leave-one-participant-out CV inside each training partition | Complete |
| Prevent leakage | Participant grouping, overlap checks, training-only fitting/tuning, training-only explanation backgrounds | Implemented and audited |
| Upper-limb data only | Shoulder, elbow and wrist features; lower-limb and head landmarks excluded from model inputs | Complete for proximal-arm task |
| Explain preprocessing and identify split input | Upstream processing, local cleaning, feature table and exact split files documented below | Complete |
| LIME and SHAP separately for all models | Both methods applied to every held-out arm for all 60 saved fitted models | Complete |
| Separate highest-performance model analysis | Training-CV-selected model and exploratory observed test leader analyzed separately | Complete |
| Check MVC percentage | Workbook/landmarks inspected; matching EMG/force and MVC reference are unavailable | Checked; cannot calculate measured %MVC from these inputs |
| Synthetic data (optional) | No synthetic clinical observations generated | Deferred |
| Prepare an understandable report | This Markdown report, plain-text reports, CSV comparisons, figures and audit records | Complete |

There are **10 model families × 3 splits × 2 validation methods = 60 saved fitted evaluation models**. The eight learned regressors exclude the two baselines. Hyperparameter search fitted additional temporary CV estimators; 60 is the count of saved refitted study models, not every intermediate fit. These models are separate from the website’s legacy model setup.

## 2. Research question, dataset and upper-limb scope

The task is to estimate one clinician’s **proximal-arm dystonia amplitude at rest**, using 2D movement coordinates from sitting recordings. This is score regression within a dyskinetic cerebral palsy cohort. The selected target is one Dyskinesia Impairment Scale (DIS) item; it is not a diagnosis, a healthy-versus-CP classifier, total DIS, or a direct measurement of muscle activation.

The source is the [MODYS-video release](https://zenodo.org/records/5638470). The supplied assignment explicitly permits shoulder → elbow → wrist analysis. Both arms are retained as separate samples, while participant membership controls every split.

| Side | Coordinates used | Clinical target | Target conversion |
| --- | --- | --- | --- |
| Right | `shoulder1`, `elbow1`, `wrist1`: x, y, likelihood | `D_RAP_R_tA` | Raw 0–4 rating / 4 |
| Left | `shoulder2`, `elbow2`, `wrist2`: x, y, likelihood | `D_LAP_R_tA` | Raw 0–4 rating / 4 |

Rater **1** is used throughout this run. Labels are 0, 0.25, 0.50, 0.75 and 1.00; predictions are continuous and clipped to [0, 1]. A prediction of 0.75 is a normalized amplitude estimate, not a 75% probability of disease.

**Hand-specific limitation:** wrists are tracked, but there are no finger landmarks or a hand-function target in this selected task. The report therefore describes upper-limb/proximal-arm assessment. Finger-specific or distal-hand assessment requires suitable measurements and labels.

### 2.1 Actual cohort and exclusions

| Stage | Count |
| --- | --- |
| Sitting coordinate CSVs available | 94 |
| Recordings with selected rater’s clinical row | 66 |
| Possible arm samples: 66 recordings × 2 arms | 132 |
| Missing/not-scored arm label | 1 |
| Additional labeled arms excluded by tracking-quality rules | 11 |
| Final eligible arms | 120 |
| Eligible recordings | 65 |
| Eligible participants | 34 |
| Left / right eligible arms | 59 / 61 |

| Normalized label | Eligible arm samples |
| --- | --- |
| 0.00 | 13 |
| 0.25 | 5 |
| 0.50 | 51 |
| 0.75 | 29 |
| 1.00 | 22 |

The labels are imbalanced, particularly at 0.25. Overall error alone does not establish reliable performance at every severity level.

## 3. Which files entered training and testing?

| File/path | Role |
| --- | --- |
| `data/raw/data_stickfigure_coordinates_sitting.zip` | Published sitting coordinates; checksum verified |
| `data/raw/data_stickfigure_coordinates_sitting/*.csv` | 94 extracted coordinate recordings |
| `data/raw/data_clinical_scoring.xlsx` | Recording, participant, timepoint, rater and clinical labels |
| `data/raw/README_data_clinical_scoring.xlsx` | Clinical variable definitions |
| `data/processed/manifest.csv` | Matched recording/participant/arm/label identities |
| `data/processed/features.csv` | Generated feature table before eligibility filtering |
| `results/teacher_study_run1/evaluation_cohort.csv` | Exact 120 eligible rows used by this study |
| `results/teacher_study_run1/<split>/train.csv` | Exact training rows for that ratio |
| `results/teacher_study_run1/<split>/test.csv` | Exact held-out test rows for that ratio |

**Direct answer:** training calls `build_features()` to rebuild the table and saves `data/processed/features.csv`. It filters eligible rows from that same in-memory table, then splits them by `participant_id`. It does not randomly split raw frames or blindly reuse an arbitrary preprocessed CSV. Only the 12 named features below enter X; `target_score` supplies y. IDs and metadata control matching/grouping and are excluded from X.

## 4. Preprocessing: what was already done and what we added

### 4.1 Processing already present in the supplied files

The researchers already acquired the videos and extracted 2D pose coordinates using DeepLabCut. All 94 restored coordinate filenames end in `filtered.csv`. These are supplied pose-estimation outputs, not untouched video or raw muscle signals. The supplied README/workbook does not establish the exact upstream filter parameters. Our subsequent cleaning is an additional processing stage. We did not retrain DeepLabCut, process new videos, or claim that these coordinates came from a pose model independent of the study videos.

### 4.2 Local processing applied for this run

| Step | Actual rule / setting |
| --- | --- |
| Parse coordinate CSV | Three-row DeepLabCut header; ordered integer frame indices; absent frame rows retained as missing |
| Match labels | Use recording ID, participant, timepoint, rater 1 and arm side; reject ambiguous joins |
| Validate target | Require raw rating 0–4 and maximum 4; verify supplied normalized score; missing/999 excluded |
| Select upper-limb landmarks | Shoulder, elbow and wrist for the arm; both shoulders used only for scale normalization |
| Tracking mask | Finite coordinates and likelihood strictly >0.8 and ≤1 |
| Interpolation | Linear interpolation of internal gaps up to five frames; no endpoint filling or long-gap bridging |
| Smoothing | Segment-wise Savitzky–Golay filter, nominal window 7 frames and polynomial order 2; short segments use an admissible shorter odd window or remain unsmoothed |
| Coordinate reference | Subtract the arm’s shoulder position |
| Scale normalization | Divide relative distances by median confident bilateral shoulder width; usable widths ≥5 pixels |
| Original tracking coverage | At least 60% of frames with all three arm landmarks originally valid |
| Valid observations | At least two seconds’ worth of valid frames at 25 Hz; not necessarily one continuous two-second interval |
| Speed quality | At least 20 valid adjacent frame pairs; derivatives do not bridge missing segments |
| Geometry check | Reject arms with entirely degenerate elbow geometry or missing required normalization scale |
| Feature missingness | Median imputation learned inside each CV training pipeline; empty training features retained with the imputer’s zero fallback |
| Feature scaling | StandardScaler inside the pipeline for Ridge, Elastic Net, SVR and KNN; no scaling for trees/baselines |

Deterministic coordinate processing uses only the individual recording. Learned imputation and scaling are fitted separately within every inner training fold, then refitted on the outer training partition. No test-set statistics fit these steps. Thresholds are engineering settings, not validated clinical cutoffs.

### 4.3 The 12 model features

| Feature | Meaning / units |
| --- | --- |
| `angle_median` | Median projected shoulder–elbow–wrist angle, degrees |
| `angle_std` | Standard deviation of projected elbow angle, degrees |
| `angle_iqr` | 75th minus 25th percentile of projected elbow angle, degrees |
| `angle_range` | Maximum minus minimum projected elbow angle, degrees |
| `wrist_x_std` | Horizontal variability of shoulder-relative wrist position, shoulder-width units |
| `wrist_y_std` | Vertical variability of shoulder-relative wrist position, shoulder-width units |
| `wrist_radius_median` | Median wrist distance from its coordinate-wise median relative position, shoulder-width units |
| `wrist_radius_p90` | 90th percentile of the same wrist displacement radius |
| `speed_median` | Median valid adjacent-frame wrist speed, shoulder widths/second |
| `speed_p90` | 90th percentile of wrist speed |
| `speed_std` | Standard deviation of wrist speed |
| `path_per_valid_second` | Mean valid adjacent-frame wrist speed; path rate over valid intervals |

Angles and positions are camera-projected 2D measurements. Camera viewpoint can affect their values.

## 5. Train/test splits and leakage prevention

| Requested train:test | Train participants | Test participants | Train arms | Test arms | Actual test participants | Actual test rows |
| --- | --- | --- | --- | --- | --- | --- |
| 60:40 | 20 | 14 | 74 | 46 | 41.18% | 38.33% |
| 70:30 | 23 | 11 | 83 | 37 | 32.35% | 30.83% |
| 80:20 | 27 | 7 | 97 | 23 | 20.59% | 19.17% |

Seed = **42**. GroupShuffleSplit operates on participants. Small-cohort rounding and unequal participant recording counts explain deviations from exact row percentages. All models and both validation methods share the same held-out participants within each ratio. The ratios reuse participants, so their test results are not independent replications.

The implemented and checked safeguards are:

1. Keep both arms and every visit of a participant in the same partition.
2. Reject overlapping participants, video IDs, sample IDs or coordinate paths between training and test.
3. Reject duplicate sample IDs, conflicting recording ownership and identical coordinate contents assigned to different participants.
4. Supply only the explicit 12-feature whitelist to estimators; exclude IDs, labels, rater and tracking metadata.
5. Fit imputation/scaling within each inner training fold and refit only on outer training rows.
6. Tune parameters and select the preferred model using training-only CV scores before evaluating the test partition.
7. Use training rows exclusively for the SHAP background and LIME feature distribution.
8. Save participant assignments, source/data hashes, parameters, predictions and model bundles for inspection.

**Remaining scope of leakage control:** these checks protect the score-regression experiment. The original researchers refined pose tracking with study videos, so this does not independently validate pose extraction on unseen people/cameras. Exact-content checks also do not detect every possible near-duplicate recording.

## 6. Models trained and parameter search

| Model | Why included | Scaled? | Search / fixed settings |
| --- | --- | --- | --- |
| Ridge regression | Regularized linear relationship; useful with correlated features | Yes | alpha = 1, 10, 100 |
| Elastic Net regression | Linear model combining L1 and L2 regularization | Yes | alpha = 0.01, 0.1; l1_ratio = 0.2, 0.8; max_iter = 20,000 |
| SVR, RBF kernel | Nonlinear score regression with regularization | Yes | C = 0.1, 1; epsilon = 0.05, 0.1; kernel = rbf |
| KNN regression | Local similarity-based comparison | Yes | neighbors = 1, 3; weights = uniform, distance |
| Decision Tree regression | Simple nonlinear split-based model | No | max_depth = 2, 4; min_samples_leaf = 2, 5 |
| Random Forest regression | Averaged randomized trees | No | 200 trees; max_depth = 3, unrestricted; min_samples_leaf = 2, 5 |
| Extra Trees regression | Ensemble with additional split randomization | No | 200 trees; max_depth = 3, unrestricted; min_samples_leaf = 2, 5 |
| Gradient Boosting regression | Sequential trees correcting preceding residuals | No | n_estimators = 50, 100; max_depth = 1, 2 |
| Mean baseline | Training-label mean comparison | No | No tuned parameters |
| Median baseline | Training-label median comparison aligned with MAE | No | No tuned parameters |

Unless listed, library defaults apply to the recorded scikit-learn version. Randomized estimators use seed 42. The search uses one worker and fails on fitting errors. All score predictions are clipped to [0, 1] during tuning, testing and explanations.

## 7. Two validation methods and model-selection procedure

### 7.1 Participant-grouped 5-fold CV

Within each outer training partition, GroupKFold forms five folds of participants. Each candidate setting is trained on four groups and evaluated on the remaining group, cycling through all five. The lowest mean validation-fold MAE determines each model’s settings.

### 7.2 Leave-one-participant-out CV

Within the same outer training partition, one participant is left out at a time. This gives 20, 23 or 27 validation folds for the 60:40, 70:30 and 80:20 splits respectively. Parameter selection again uses mean fold MAE. Because each fold contains one participant, this averages participant-wise validation errors equally.

For each method, all eight regressors are compared using their training-only CV scores. The winning regressor is selected before test evaluation; baselines remain additional comparisons. Each tuned model is refitted on all outer training rows, then evaluated once on that ratio’s test participants. The CV score is reused for tuning/model selection and may be optimistic; the outer test assesses that selection procedure.

The prespecified primary setting is **80:20 with grouped 5-fold tuning**. The configuration also contains legacy `inner_folds=3` and `final_model=random_forest` fields; the new teacher study does not use those to choose its folds or final winner. Its actual methods and primary setting are recorded in `study_plan.json`.

## 8. Evaluation metrics

| Metric | Interpretation |
| --- | --- |
| CV MAE | Mean of inner validation-fold MAEs, used for parameter/model selection |
| Test MAE | Mean absolute error across held-out arm samples; lower is better |
| Test RMSE | Root mean squared held-out error; penalizes larger deviations |
| Test R² | Variation explained relative to the held-out label mean; may be negative |
| Participant-balanced MAE | Compute each test participant’s mean arm error, then average participants equally |
| Left/right MAE | Error within each arm side, exported separately |

MAE 0.14 means an average error of 0.14 on the normalized 0–1 target, or approximately 0.56 units on the original 0–4 item. These are regression errors, not classification-accuracy percentages.

## 9. Results for all models, splits and validations

**Selected** denotes the model chosen by training-only CV, not the model with the lowest observed test error. Full precision and additional columns are available in [the comparison CSV](teacher_study_comparison.csv).

![All model comparisons; green denotes training-CV selection](teacher_study_comparison.png)

### 60:40 — Grouped 5-fold CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2157 | 0.2450 | 0.3072 | -0.0295 | 0.2341 |  |
| Median baseline | 0.2031 | 0.2391 | 0.3255 | -0.1559 | 0.2277 |  |
| Ridge regression | 0.1650 | 0.2011 | 0.2519 | 0.3080 | 0.1947 |  |
| Elastic Net regression | 0.1633 | 0.1923 | 0.2409 | 0.3668 | 0.1825 |  |
| Support Vector Regression (RBF) | 0.1498 | 0.1953 | 0.2451 | 0.3446 | 0.1853 |  |
| K-nearest-neighbor regression | 0.1697 | 0.1902 | 0.2398 | 0.3726 | 0.1860 |  |
| Decision Tree regression | 0.1808 | 0.2018 | 0.2423 | 0.3595 | 0.1955 |  |
| Random Forest regression | 0.1564 | 0.1752 | 0.2209 | 0.4675 | 0.1685 |  |
| Extra Trees regression | 0.1471 | 0.1814 | 0.2231 | 0.4571 | 0.1745 | Yes |
| Gradient Boosting regression | 0.1684 | 0.1755 | 0.2311 | 0.4176 | 0.1668 |  |

### 60:40 — Leave-one-participant-out CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2248 | 0.2450 | 0.3072 | -0.0295 | 0.2341 |  |
| Median baseline | 0.2104 | 0.2391 | 0.3255 | -0.1559 | 0.2277 |  |
| Ridge regression | 0.1604 | 0.2011 | 0.2519 | 0.3080 | 0.1947 |  |
| Elastic Net regression | 0.1613 | 0.1923 | 0.2409 | 0.3668 | 0.1825 |  |
| Support Vector Regression (RBF) | 0.1477 | 0.1953 | 0.2451 | 0.3446 | 0.1853 |  |
| K-nearest-neighbor regression | 0.1792 | 0.1902 | 0.2398 | 0.3726 | 0.1860 |  |
| Decision Tree regression | 0.1596 | 0.2018 | 0.2423 | 0.3595 | 0.1955 |  |
| Random Forest regression | 0.1563 | 0.1725 | 0.2125 | 0.5076 | 0.1669 |  |
| Extra Trees regression | 0.1465 | 0.1814 | 0.2231 | 0.4571 | 0.1745 | Yes |
| Gradient Boosting regression | 0.1752 | 0.2196 | 0.2762 | 0.1679 | 0.2150 |  |

### 70:30 — Grouped 5-fold CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2216 | 0.2592 | 0.3204 | -0.0010 | 0.2533 |  |
| Median baseline | 0.2049 | 0.2432 | 0.3339 | -0.0873 | 0.2405 |  |
| Ridge regression | 0.1613 | 0.1588 | 0.2164 | 0.5432 | 0.1506 |  |
| Elastic Net regression | 0.1674 | 0.1593 | 0.2160 | 0.5450 | 0.1493 |  |
| Support Vector Regression (RBF) | 0.1599 | 0.1763 | 0.2355 | 0.4593 | 0.1688 |  |
| K-nearest-neighbor regression | 0.1900 | 0.1779 | 0.2329 | 0.4710 | 0.1768 |  |
| Decision Tree regression | 0.1887 | 0.1456 | 0.2116 | 0.5635 | 0.1394 |  |
| Random Forest regression | 0.1647 | 0.1631 | 0.2163 | 0.5436 | 0.1576 |  |
| Extra Trees regression | 0.1564 | 0.1603 | 0.2163 | 0.5437 | 0.1533 | Yes |
| Gradient Boosting regression | 0.1835 | 0.1491 | 0.2132 | 0.5569 | 0.1423 |  |

### 70:30 — Leave-one-participant-out CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2201 | 0.2592 | 0.3204 | -0.0010 | 0.2533 |  |
| Median baseline | 0.2065 | 0.2432 | 0.3339 | -0.0873 | 0.2405 |  |
| Ridge regression | 0.1626 | 0.1588 | 0.2164 | 0.5432 | 0.1506 |  |
| Elastic Net regression | 0.1624 | 0.1626 | 0.2209 | 0.5241 | 0.1523 |  |
| Support Vector Regression (RBF) | 0.1494 | 0.1763 | 0.2355 | 0.4593 | 0.1688 |  |
| K-nearest-neighbor regression | 0.1727 | 0.1779 | 0.2329 | 0.4710 | 0.1768 |  |
| Decision Tree regression | 0.1759 | 0.1456 | 0.2116 | 0.5635 | 0.1394 |  |
| Random Forest regression | 0.1557 | 0.1631 | 0.2163 | 0.5436 | 0.1576 |  |
| Extra Trees regression | 0.1462 | 0.1603 | 0.2163 | 0.5437 | 0.1533 | Yes |
| Gradient Boosting regression | 0.1807 | 0.1491 | 0.2132 | 0.5569 | 0.1423 |  |

### 80:20 — Grouped 5-fold CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2314 | 0.2342 | 0.2984 | -0.0327 | 0.2331 |  |
| Median baseline | 0.2168 | 0.2174 | 0.3213 | -0.1973 | 0.2202 |  |
| Ridge regression | 0.1655 | 0.1417 | 0.1917 | 0.5739 | 0.1320 | Yes |
| Elastic Net regression | 0.1699 | 0.1434 | 0.1920 | 0.5728 | 0.1340 |  |
| Support Vector Regression (RBF) | 0.1740 | 0.1384 | 0.1795 | 0.6265 | 0.1356 |  |
| K-nearest-neighbor regression | 0.1953 | 0.1775 | 0.2232 | 0.4224 | 0.1815 |  |
| Decision Tree regression | 0.2003 | 0.1422 | 0.2067 | 0.5044 | 0.1371 |  |
| Random Forest regression | 0.1747 | 0.1418 | 0.1666 | 0.6781 | 0.1373 |  |
| Extra Trees regression | 0.1671 | 0.1345 | 0.1737 | 0.6501 | 0.1300 |  |
| Gradient Boosting regression | 0.1827 | 0.1385 | 0.1827 | 0.6131 | 0.1308 |  |

### 80:20 — Leave-one-participant-out CV

| Model | CV MAE | Test MAE | Test RMSE | Test R² | Participant-balanced MAE | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Mean baseline | 0.2296 | 0.2342 | 0.2984 | -0.0327 | 0.2331 |  |
| Median baseline | 0.2168 | 0.2174 | 0.3213 | -0.1973 | 0.2202 |  |
| Ridge regression | 0.1618 | 0.1417 | 0.1917 | 0.5739 | 0.1320 |  |
| Elastic Net regression | 0.1654 | 0.1434 | 0.1920 | 0.5728 | 0.1340 |  |
| Support Vector Regression (RBF) | 0.1643 | 0.1384 | 0.1795 | 0.6265 | 0.1356 |  |
| K-nearest-neighbor regression | 0.1947 | 0.1775 | 0.2232 | 0.4224 | 0.1815 |  |
| Decision Tree regression | 0.1899 | 0.1598 | 0.1964 | 0.5528 | 0.1570 |  |
| Random Forest regression | 0.1646 | 0.1425 | 0.1799 | 0.6248 | 0.1345 |  |
| Extra Trees regression | 0.1557 | 0.1353 | 0.1760 | 0.6410 | 0.1306 | Yes |
| Gradient Boosting regression | 0.1705 | 0.1385 | 0.1827 | 0.6131 | 0.1308 |  |

## 10. Training-selected models versus observed test leaders

These are two different comparisons. A test leader is reported to address the request for the highest observed performance; choosing it after inspecting the test labels introduces selection bias and requires new confirmation data.

| Split | Validation | Selected by training CV | Its test MAE | Observed test leader (exploratory) | Leader test MAE |
| --- | --- | --- | --- | --- | --- |
| 60:40 | Grouped 5-fold CV | Extra Trees regression | 0.1814 | Random Forest regression | 0.1752 |
| 60:40 | Leave-one-participant-out CV | Extra Trees regression | 0.1814 | Random Forest regression | 0.1725 |
| 70:30 | Grouped 5-fold CV | Extra Trees regression | 0.1603 | Decision Tree regression | 0.1456 |
| 70:30 | Leave-one-participant-out CV | Extra Trees regression | 0.1603 | Decision Tree regression | 0.1456 |
| 80:20 | Grouped 5-fold CV | Ridge regression | 0.1417 | Extra Trees regression | 0.1345 |
| 80:20 | Leave-one-participant-out CV | Extra Trees regression | 0.1353 | Extra Trees regression | 0.1353 |

### 10.1 Primary selected model: Ridge regression

Training CV selected **Ridge, alpha=10**: CV MAE **0.1655**, held-out MAE **0.1417**, RMSE **0.1917**, R² **0.5739**. It trained on 97 arms from 27 participants and was tested on 23 arms from 7 disjoint participants.

### 10.2 Primary observed test leader: Extra Trees

Extra Trees produced the lowest observed MAE in the primary test comparison: **0.1345**, RMSE **0.1737**, R² **0.6501**. It was not selected by the primary training CV. This is an exploratory observed result, not proof of a universally superior model.

### 10.3 Separate SHAP and LIME analysis of both primary models

#### Ridge regression — SHAP

| Rank | Feature | Mean absolute SHAP (score units) |
| --- | --- | --- |
| 1 | `angle_median` | 0.087325 |
| 2 | `speed_std` | 0.051523 |
| 3 | `angle_iqr` | 0.042251 |
| 4 | `wrist_y_std` | 0.036886 |
| 5 | `path_per_valid_second` | 0.026051 |
| 6 | `speed_median` | 0.020772 |
| 7 | `speed_p90` | 0.012574 |
| 8 | `angle_std` | 0.009674 |
| 9 | `wrist_radius_median` | 0.008123 |
| 10 | `angle_range` | 0.007173 |
| 11 | `wrist_x_std` | 0.003458 |
| 12 | `wrist_radius_p90` | 0.002971 |

#### Ridge regression — LIME

| Rank | Feature | Mean absolute local weight |
| --- | --- | --- |
| 1 | `angle_median` | 0.124065 |
| 2 | `speed_std` | 0.054666 |
| 3 | `wrist_y_std` | 0.027832 |
| 4 | `angle_iqr` | 0.027606 |
| 5 | `path_per_valid_second` | 0.023527 |
| 6 | `speed_median` | 0.016893 |
| 7 | `speed_p90` | 0.012997 |
| 8 | `wrist_radius_median` | 0.011580 |
| 9 | `angle_std` | 0.008311 |
| 10 | `angle_range` | 0.007050 |
| 11 | `wrist_x_std` | 0.005897 |
| 12 | `wrist_radius_p90` | 0.003477 |

Mean local surrogate R²: **0.953**; **4.3%** of explained samples have local R² below 0.5. LIME R² measures its surrogate fit, not the original model’s clinical predictive performance.

#### Ridge regression — largest held-out errors

| Arm sample | Participant | Clinical score | Prediction | Absolute error |
| --- | --- | --- | --- | --- |
| 010_right | 25 | 0.00 | 0.4263 | 0.4263 |
| 097_right | 25 | 0.00 | 0.4103 | 0.4103 |
| 008_right | 22 | 1.00 | 0.6695 | 0.3305 |
| 039_right | 20 | 1.00 | 0.6916 | 0.3084 |
| 091_left | 22 | 1.00 | 0.7346 | 0.2654 |

| Side | Test arms | MAE | RMSE |
| --- | --- | --- | --- |
| left | 11 | 0.0864 | 0.1238 |
| right | 12 | 0.1924 | 0.2374 |

#### Ridge regression — one local explanation example

Largest-error arm `010_right`: clinical score **0.00**, prediction **0.4263**. The SHAP base value is **0.5661**. The three largest-magnitude signed effects below illustrate this one prediction; all 12 contributions, rather than just these three, are needed for reconstruction.

| SHAP feature | Signed contribution to score |
| --- | --- |
| `angle_median` | -0.044152 |
| `speed_std` | -0.035634 |
| `wrist_y_std` | -0.023273 |

| LIME feature | Signed local coefficient |
| --- | --- |
| `angle_median` | -0.141415 |
| `speed_std` | +0.061947 |
| `wrist_y_std` | +0.031020 |

A positive SHAP contribution moves this prediction above its reference expectation; a negative contribution moves it below. A LIME coefficient describes the fitted local surrogate response to a standardized feature change; it is not a SHAP contribution.

#### Extra Trees regression — SHAP

| Rank | Feature | Mean absolute SHAP (score units) |
| --- | --- | --- |
| 1 | `angle_median` | 0.077589 |
| 2 | `path_per_valid_second` | 0.025460 |
| 3 | `speed_std` | 0.022023 |
| 4 | `speed_p90` | 0.021960 |
| 5 | `speed_median` | 0.010563 |
| 6 | `wrist_radius_median` | 0.010194 |
| 7 | `angle_range` | 0.009097 |
| 8 | `wrist_y_std` | 0.007370 |
| 9 | `wrist_radius_p90` | 0.003883 |
| 10 | `wrist_x_std` | 0.003335 |
| 11 | `angle_std` | 0.003155 |
| 12 | `angle_iqr` | 0.001071 |

#### Extra Trees regression — LIME

| Rank | Feature | Mean absolute local weight |
| --- | --- | --- |
| 1 | `angle_median` | 0.065891 |
| 2 | `path_per_valid_second` | 0.020780 |
| 3 | `speed_p90` | 0.018421 |
| 4 | `speed_std` | 0.017934 |
| 5 | `wrist_radius_median` | 0.009099 |
| 6 | `speed_median` | 0.008058 |
| 7 | `angle_range` | 0.007885 |
| 8 | `wrist_y_std` | 0.006122 |
| 9 | `wrist_radius_p90` | 0.004663 |
| 10 | `angle_std` | 0.003631 |
| 11 | `wrist_x_std` | 0.003272 |
| 12 | `angle_iqr` | 0.002203 |

Mean local surrogate R²: **0.724**; **0.0%** of explained samples have local R² below 0.5. LIME R² measures its surrogate fit, not the original model’s clinical predictive performance.

#### Extra Trees regression — largest held-out errors

| Arm sample | Participant | Clinical score | Prediction | Absolute error |
| --- | --- | --- | --- | --- |
| 097_right | 25 | 0.00 | 0.3540 | 0.3540 |
| 010_right | 25 | 0.00 | 0.3472 | 0.3472 |
| 039_right | 20 | 1.00 | 0.6808 | 0.3192 |
| 098_right | 20 | 0.75 | 0.4930 | 0.2570 |
| 008_left | 22 | 1.00 | 0.7475 | 0.2525 |

| Side | Test arms | MAE | RMSE |
| --- | --- | --- | --- |
| left | 11 | 0.1056 | 0.1341 |
| right | 12 | 0.1610 | 0.2034 |

#### Extra Trees regression — one local explanation example

Largest-error arm `097_right`: clinical score **0.00**, prediction **0.3540**. The SHAP base value is **0.5883**. The three largest-magnitude signed effects below illustrate this one prediction; all 12 contributions, rather than just these three, are needed for reconstruction.

| SHAP feature | Signed contribution to score |
| --- | --- |
| `angle_median` | -0.105596 |
| `path_per_valid_second` | -0.026140 |
| `speed_std` | -0.026086 |

| LIME feature | Signed local coefficient |
| --- | --- |
| `angle_median` | -0.076841 |
| `path_per_valid_second` | +0.024099 |
| `speed_p90` | +0.019384 |

A positive SHAP contribution moves this prediction above its reference expectation; a negative contribution moves it below. A LIME coefficient describes the fitted local surrogate response to a standardized feature change; it is not a SHAP contribution.

Median projected elbow angle (`angle_median`) is the strongest feature in both explainers for these primary models. Other contributors differ between models and explanation methods. Global importance measures magnitude, not whether a feature consistently increases or decreases severity. Signed effects are exported per arm in `shap_local.csv` and `lime_local.csv`.

## 11. SHAP and LIME separately for every model

### 11.1 Explanation procedure

**SHAP:** model-agnostic Kernel SHAP explains the complete clipped prediction pipeline. Each fitted model uses 20 training rows as its reference background, seed 42 and 256 coalition samples per explained arm (`l1_reg=0`). This is a sampling approximation, not an exact enumeration of every feature coalition. Local contributions and base values reconstruct predictions; global rankings average absolute local contributions.

**LIME:** tabular regression explanations use training-only imputed feature statistics, no continuous-feature discretization, all 12 features and 2,000 perturbations per arm. The exported coefficients describe the positive predicted response in training-standardized feature coordinates. Absolute weights are aggregated across the held-out arms; local surrogate R² is recorded for every explanation. The first three examples per model also have HTML exports.

Every held-out arm was explained for every model: **2,120 prediction instances × two explanation methods**. This count repeats the same participants/arms across algorithms and experiments; it does not increase cohort size.

**Interpretation rules:** SHAP values use prediction-score units; LIME weights use standardized perturbation coordinates, so their magnitudes are not directly interchangeable. Correlated features can share attribution; perturbations can describe implausible motion combinations. A weak LIME surrogate should not support a strong feature conclusion. Constant baselines have no nonzero feature contributions; arbitrary ordering of zero weights is not an importance ranking. The R² of a constant-response surrogate can be numerically unstable and is not meaningful baseline fidelity.

### 11.2 Per-model SHAP results

#### 60:40 — Grouped 5-fold CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.1479); `angle_iqr` (0.0498); `wrist_y_std` (0.0348) |
| Elastic Net regression | `angle_median` (0.1338); `speed_std` (0.0445); `speed_p90` (0.0280) |
| Support Vector Regression (RBF) | `angle_median` (0.0880); `speed_median` (0.0159); `path_per_valid_second` (0.0077) |
| K-nearest-neighbor regression | `angle_median` (0.1401); `angle_iqr` (0.0259); `speed_median` (0.0185) |
| Decision Tree regression | `angle_median` (0.1531); `speed_std` (0.0775); `wrist_y_std` (0.0005) |
| Random Forest regression | `angle_median` (0.1424); `speed_std` (0.0230); `wrist_radius_p90` (0.0145) |
| Extra Trees regression | `angle_median` (0.1274); `speed_std` (0.0158); `path_per_valid_second` (0.0157) |
| Gradient Boosting regression | `angle_median` (0.1232); `speed_median` (0.0269); `wrist_radius_p90` (0.0253) |

#### 60:40 — Leave-one-participant-out CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.1479); `angle_iqr` (0.0498); `wrist_y_std` (0.0348) |
| Elastic Net regression | `angle_median` (0.1338); `speed_std` (0.0445); `speed_p90` (0.0280) |
| Support Vector Regression (RBF) | `angle_median` (0.0880); `speed_median` (0.0159); `path_per_valid_second` (0.0077) |
| K-nearest-neighbor regression | `angle_median` (0.1401); `angle_iqr` (0.0259); `speed_median` (0.0185) |
| Decision Tree regression | `angle_median` (0.1531); `speed_std` (0.0775); `wrist_y_std` (0.0005) |
| Random Forest regression | `angle_median` (0.1402); `speed_std` (0.0218); `angle_range` (0.0116) |
| Extra Trees regression | `angle_median` (0.1274); `speed_std` (0.0158); `path_per_valid_second` (0.0157) |
| Gradient Boosting regression | `angle_median` (0.1345); `angle_iqr` (0.0367); `wrist_radius_median` (0.0337) |

#### 70:30 — Grouped 5-fold CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.1068); `speed_std` (0.0396); `angle_iqr` (0.0362) |
| Elastic Net regression | `angle_median` (0.1140); `speed_std` (0.0658); `speed_p90` (0.0253) |
| Support Vector Regression (RBF) | `angle_median` (0.0684); `speed_median` (0.0151); `path_per_valid_second` (0.0095) |
| K-nearest-neighbor regression | `angle_median` (0.1040); `angle_iqr` (0.0224); `speed_median` (0.0203) |
| Decision Tree regression | `angle_median` (0.0942); `speed_std` (0.0926); `angle_range` (0.0333) |
| Random Forest regression | `angle_median` (0.0963); `speed_std` (0.0267); `speed_median` (0.0176) |
| Extra Trees regression | `angle_median` (0.0942); `speed_std` (0.0180); `path_per_valid_second` (0.0142) |
| Gradient Boosting regression | `angle_median` (0.0912); `speed_std` (0.0408); `speed_median` (0.0258) |

#### 70:30 — Leave-one-participant-out CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.1068); `speed_std` (0.0396); `angle_iqr` (0.0362) |
| Elastic Net regression | `angle_median` (0.0938); `speed_std` (0.0437); `path_per_valid_second` (0.0246) |
| Support Vector Regression (RBF) | `angle_median` (0.0684); `speed_median` (0.0151); `path_per_valid_second` (0.0095) |
| K-nearest-neighbor regression | `angle_median` (0.1040); `angle_iqr` (0.0224); `speed_median` (0.0203) |
| Decision Tree regression | `angle_median` (0.0942); `speed_std` (0.0926); `angle_range` (0.0333) |
| Random Forest regression | `angle_median` (0.0963); `speed_std` (0.0267); `speed_median` (0.0176) |
| Extra Trees regression | `angle_median` (0.0942); `speed_std` (0.0180); `path_per_valid_second` (0.0142) |
| Gradient Boosting regression | `angle_median` (0.0912); `speed_std` (0.0408); `speed_median` (0.0258) |

#### 80:20 — Grouped 5-fold CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.0873); `speed_std` (0.0515); `angle_iqr` (0.0423) |
| Elastic Net regression | `angle_median` (0.0941); `speed_std` (0.0835); `angle_iqr` (0.0426) |
| Support Vector Regression (RBF) | `angle_median` (0.0569); `speed_median` (0.0204); `path_per_valid_second` (0.0166) |
| K-nearest-neighbor regression | `angle_median` (0.0882); `angle_iqr` (0.0244); `speed_median` (0.0227) |
| Decision Tree regression | `angle_median` (0.1118); `path_per_valid_second` (0.0638); `angle_iqr` (0.0452) |
| Random Forest regression | `angle_median` (0.0934); `speed_std` (0.0390); `speed_median` (0.0187) |
| Extra Trees regression | `angle_median` (0.0776); `path_per_valid_second` (0.0255); `speed_std` (0.0220) |
| Gradient Boosting regression | `angle_median` (0.0944); `speed_std` (0.0772); `speed_p90` (0.0194) |

#### 80:20 — Leave-one-participant-out CV

| Model | Top three SHAP features (mean absolute contribution) |
| --- | --- |
| Mean baseline | No nonzero feature effects |
| Median baseline | No nonzero feature effects |
| Ridge regression | `angle_median` (0.0873); `speed_std` (0.0515); `angle_iqr` (0.0423) |
| Elastic Net regression | `angle_median` (0.0941); `speed_std` (0.0835); `angle_iqr` (0.0426) |
| Support Vector Regression (RBF) | `angle_median` (0.0569); `speed_median` (0.0204); `path_per_valid_second` (0.0166) |
| K-nearest-neighbor regression | `angle_median` (0.0882); `angle_iqr` (0.0244); `speed_median` (0.0227) |
| Decision Tree regression | `angle_median` (0.1027); `path_per_valid_second` (0.1027); `wrist_radius_median` (0.0007) |
| Random Forest regression | `angle_median` (0.0994); `speed_std` (0.0459); `angle_range` (0.0197) |
| Extra Trees regression | `angle_median` (0.0792); `path_per_valid_second` (0.0260); `speed_std` (0.0228) |
| Gradient Boosting regression | `angle_median` (0.0944); `speed_std` (0.0772); `speed_p90` (0.0194) |

### 11.3 Per-model LIME results

#### 60:40 — Grouped 5-fold CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1470); `speed_std` (0.0399); `angle_iqr` (0.0388) | 0.952 | 6.5% |
| Elastic Net regression | `angle_median` (0.1323); `speed_std` (0.0528); `speed_p90` (0.0318) | 0.966 | 4.3% |
| Support Vector Regression (RBF) | `angle_median` (0.0445); `speed_median` (0.0116); `path_per_valid_second` (0.0057) | 0.667 | 0.0% |
| K-nearest-neighbor regression | `angle_median` (0.0808); `wrist_y_std` (0.0136); `wrist_radius_p90` (0.0086) | 0.398 | 93.5% |
| Decision Tree regression | `angle_median` (0.0910); `speed_std` (0.0687); `angle_std` (0.0036) | 0.422 | 91.3% |
| Random Forest regression | `angle_median` (0.1040); `speed_std` (0.0317); `speed_p90` (0.0116) | 0.677 | 0.0% |
| Extra Trees regression | `angle_median` (0.0903); `speed_std` (0.0156); `path_per_valid_second` (0.0143) | 0.770 | 0.0% |
| Gradient Boosting regression | `angle_median` (0.0969); `speed_std` (0.0455); `speed_median` (0.0250) | 0.694 | 2.2% |

#### 60:40 — Leave-one-participant-out CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1470); `speed_std` (0.0399); `angle_iqr` (0.0388) | 0.952 | 6.5% |
| Elastic Net regression | `angle_median` (0.1323); `speed_std` (0.0528); `speed_p90` (0.0318) | 0.966 | 4.3% |
| Support Vector Regression (RBF) | `angle_median` (0.0445); `speed_median` (0.0116); `path_per_valid_second` (0.0057) | 0.667 | 0.0% |
| K-nearest-neighbor regression | `angle_median` (0.0808); `wrist_y_std` (0.0136); `wrist_radius_p90` (0.0086) | 0.398 | 93.5% |
| Decision Tree regression | `angle_median` (0.0910); `speed_std` (0.0687); `angle_std` (0.0036) | 0.422 | 91.3% |
| Random Forest regression | `angle_median` (0.0984); `speed_std` (0.0350); `angle_range` (0.0120) | 0.699 | 0.0% |
| Extra Trees regression | `angle_median` (0.0903); `speed_std` (0.0156); `path_per_valid_second` (0.0143) | 0.770 | 0.0% |
| Gradient Boosting regression | `angle_median` (0.0923); `speed_std` (0.0472); `wrist_radius_p90` (0.0190) | 0.582 | 4.3% |

#### 70:30 — Grouped 5-fold CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1231); `speed_std` (0.0516); `angle_iqr` (0.0293) | 0.966 | 2.7% |
| Elastic Net regression | `angle_median` (0.1311); `speed_std` (0.0851); `speed_p90` (0.0321) | 0.970 | 2.7% |
| Support Vector Regression (RBF) | `angle_median` (0.0362); `speed_median` (0.0094); `path_per_valid_second` (0.0066) | 0.513 | 64.9% |
| K-nearest-neighbor regression | `angle_median` (0.0528); `speed_std` (0.0149); `angle_std` (0.0116) | 0.258 | 94.6% |
| Decision Tree regression | `speed_std` (0.1533); `angle_median` (0.0789); `wrist_x_std` (0.0343) | 0.508 | 48.6% |
| Random Forest regression | `angle_median` (0.0673); `speed_std` (0.0424); `angle_range` (0.0193) | 0.537 | 37.8% |
| Extra Trees regression | `angle_median` (0.0681); `speed_std` (0.0183); `path_per_valid_second` (0.0151) | 0.718 | 0.0% |
| Gradient Boosting regression | `speed_std` (0.0757); `angle_median` (0.0725); `speed_median` (0.0251) | 0.723 | 0.0% |

#### 70:30 — Leave-one-participant-out CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1231); `speed_std` (0.0516); `angle_iqr` (0.0293) | 0.966 | 2.7% |
| Elastic Net regression | `angle_median` (0.1075); `speed_std` (0.0563); `path_per_valid_second` (0.0275) | 0.979 | 0.0% |
| Support Vector Regression (RBF) | `angle_median` (0.0362); `speed_median` (0.0094); `path_per_valid_second` (0.0066) | 0.513 | 64.9% |
| K-nearest-neighbor regression | `angle_median` (0.0528); `speed_std` (0.0149); `angle_std` (0.0116) | 0.258 | 94.6% |
| Decision Tree regression | `speed_std` (0.1533); `angle_median` (0.0789); `wrist_x_std` (0.0343) | 0.508 | 48.6% |
| Random Forest regression | `angle_median` (0.0673); `speed_std` (0.0424); `angle_range` (0.0193) | 0.537 | 37.8% |
| Extra Trees regression | `angle_median` (0.0681); `speed_std` (0.0183); `path_per_valid_second` (0.0151) | 0.718 | 0.0% |
| Gradient Boosting regression | `speed_std` (0.0757); `angle_median` (0.0725); `speed_median` (0.0251) | 0.723 | 0.0% |

#### 80:20 — Grouped 5-fold CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1241); `speed_std` (0.0547); `wrist_y_std` (0.0278) | 0.953 | 4.3% |
| Elastic Net regression | `angle_median` (0.1337); `speed_std` (0.0887); `wrist_y_std` (0.0280) | 0.947 | 4.3% |
| Support Vector Regression (RBF) | `angle_median` (0.0432); `speed_median` (0.0111); `speed_p90` (0.0108) | 0.650 | 0.0% |
| K-nearest-neighbor regression | `angle_median` (0.0642); `speed_std` (0.0199); `angle_range` (0.0161) | 0.366 | 91.3% |
| Decision Tree regression | `angle_median` (0.0794); `path_per_valid_second` (0.0790); `angle_iqr` (0.0410) | 0.380 | 91.3% |
| Random Forest regression | `angle_median` (0.0703); `speed_std` (0.0353); `angle_range` (0.0187) | 0.607 | 0.0% |
| Extra Trees regression | `angle_median` (0.0659); `path_per_valid_second` (0.0208); `speed_p90` (0.0184) | 0.724 | 0.0% |
| Gradient Boosting regression | `speed_std` (0.0780); `angle_median` (0.0692); `speed_p90` (0.0168) | 0.654 | 0.0% |

#### 80:20 — Leave-one-participant-out CV

| Model | Top three LIME features (mean absolute local weight) | Mean local R² | Local R² <0.5 |
| --- | --- | --- | --- |
| Mean baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Median baseline | No nonzero feature effects | Not meaningful for constant baseline | — |
| Ridge regression | `angle_median` (0.1241); `speed_std` (0.0547); `wrist_y_std` (0.0278) | 0.953 | 4.3% |
| Elastic Net regression | `angle_median` (0.1337); `speed_std` (0.0887); `wrist_y_std` (0.0280) | 0.947 | 4.3% |
| Support Vector Regression (RBF) | `angle_median` (0.0432); `speed_median` (0.0111); `speed_p90` (0.0108) | 0.650 | 0.0% |
| K-nearest-neighbor regression | `angle_median` (0.0642); `speed_std` (0.0199); `angle_range` (0.0161) | 0.366 | 91.3% |
| Decision Tree regression | `path_per_valid_second` (0.0969); `angle_median` (0.0691); `wrist_radius_median` (0.0035) | 0.497 | 69.6% |
| Random Forest regression | `angle_median` (0.0693); `speed_std` (0.0391); `angle_range` (0.0230) | 0.563 | 26.1% |
| Extra Trees regression | `angle_median` (0.0678); `path_per_valid_second` (0.0214); `speed_p90` (0.0173) | 0.715 | 0.0% |
| Gradient Boosting regression | `speed_std` (0.0780); `angle_median` (0.0692); `speed_p90` (0.0168) | 0.654 | 0.0% |

### 11.4 Where the full separate analyses are saved

For each ratio, validation method and model:

```text
results/teacher_study_run1/<split>/<validation>/explanations/<model>/
  shap_local.csv          # per-arm signed SHAP contributions, base and prediction
  shap_global.csv         # all 12 global SHAP importances
  shap_importance.png
  lime_local.csv          # per-arm signed local coefficients
  lime_aggregate.csv      # all 12 aggregated absolute local weights
  lime_fidelity.csv       # surrogate R², surrogate and pipeline predictions
  lime_importance.png
  lime_example_1.html     # also examples 2 and 3
  metadata.json           # training/background/explained IDs and settings
  analysis.txt
```

Each split/method also contains `best_model_analysis.txt` and `highest_test_performance_analysis.txt`. The latter explicitly labels test-based selection as exploratory.

## 12. Can MVC percentage be calculated?

**Assumption:** MVC means maximal voluntary contraction. **Conclusion:** a measured %MVC cannot be calculated from the available coordinates and DIS scores alone.

The restored clinical workbook has 64 columns and no EMG, MVC, force, torque or grip fields. The release supplies pose coordinates and clinical ratings, without matching maximal-contraction reference recordings. This inspection is recorded in [the scope evidence](teacher_study_scope_evidence.json).

For an EMG-based task, the conceptual calculation would be:

```text
%MVC = 100 × processed task EMG amplitude / matching MVC-reference EMG amplitude
```

The numerator and denominator require a compatible muscle, processing method and reference protocol. A force-based analysis instead requires compatible task force and force-MVC reference measurements. EMG and force measurements are not interchangeable. Multiplying DIS, tracking coverage or a regression prediction by 100 does not produce MVC. See the [CEDE normalization guidance](https://cede.isek.org/method/1/4/) and [CEDE amplitude-normalization paper](https://doi.org/10.1016/j.jelekin.2020.102438). If MVC meant another quantity, its definition and data requirements must be clarified.

## 13. Optional synthetic data

**Not generated.** This was optional in the teacher’s request. The reported comparisons contain real eligible arm samples only. Any future augmentation experiment must fit its generator inside training folds, preserve real held-out participants, label synthetic rows and compare with/without augmentation. Synthetic rows do not create additional independent participants.

## 14. Verification, reproducibility and saved artifacts

Tests: **31 passed, 3 skipped**. The skipped tests require the separate legacy dashboard model artifacts. New study checks cover grouping across all ratios/methods, eight distinct regressors, training-only imputation/scaling, invalid identities, a 60-comparison simulated-fixture integration run, failure reporting and SHAP reconstruction. Simulated test fixtures are not research observations.

The independent real-artifact audit passed for **60 comparisons** and **2,120 repeated held-out predictions**. Maximum SHAP additivity error was **1.61e-15**. It recomputed metrics, reproduced predictions from saved bundles, checked training-only imputer statistics, participant assignments, background membership, explanation coverage and executed-source hashes. Numerical additivity confirms reconstruction, not attribution stability, causality or clinical validity.

| Component | Recorded version |
| --- | --- |
| Python | 3.14.4 |
| numpy | 2.5.5 |
| pandas | 2.3.3 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| shap | 0.54.1 |
| lime | 0.2.0.1 |

The original downloaded files have verified published MD5 checksums. SHA-256 hashes for the feature table, clinical workbook, coordinate files and source files are recorded in the run’s `provenance.json`. `run_config.json`, `study_plan.json`, `inner_folds.json`, split audits, tuning CSVs and `uv.lock` document the run.

Reproduce from the inner repository folder:

```bash
uv sync
uv run scripts/download_data.py
uv run scripts/study_preflight.py --save
uv run -m pytest -q
uv run -m src.teacher_study --output results/teacher_study_run2
uv run scripts/audit_teacher_study.py results/teacher_study_run2
```

Use a fresh output directory; the runner refuses to mix old and new outputs. `run_status.json` must show `complete` before treating an experiment as finished. The study saves evaluation bundles trained only on their outer training participants; it does not install a new all-data model into the website.

### 14.1 Selected hyperparameters for every fitted study model

The settings below are taken from the best-ranked candidate in each saved CV search. Each model is subsequently refitted on that split’s outer training data. `None` means unrestricted tree depth.

#### 60:40 — Grouped 5-fold CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.1; l1_ratio=0.2 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.05 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=2; min_samples_leaf=2 |
| Random Forest regression | max_depth=None; min_samples_leaf=2 |
| Extra Trees regression | max_depth=3; min_samples_leaf=5 |
| Gradient Boosting regression | max_depth=1; n_estimators=50 |

#### 60:40 — Leave-one-participant-out CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.1; l1_ratio=0.2 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.05 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=2; min_samples_leaf=5 |
| Random Forest regression | max_depth=3; min_samples_leaf=2 |
| Extra Trees regression | max_depth=3; min_samples_leaf=5 |
| Gradient Boosting regression | max_depth=2; n_estimators=100 |

#### 70:30 — Grouped 5-fold CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.01; l1_ratio=0.8 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.05 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=4; min_samples_leaf=2 |
| Random Forest regression | max_depth=None; min_samples_leaf=2 |
| Extra Trees regression | max_depth=3; min_samples_leaf=2 |
| Gradient Boosting regression | max_depth=1; n_estimators=50 |

#### 70:30 — Leave-one-participant-out CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.1; l1_ratio=0.2 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.05 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=4; min_samples_leaf=2 |
| Random Forest regression | max_depth=None; min_samples_leaf=2 |
| Extra Trees regression | max_depth=3; min_samples_leaf=2 |
| Gradient Boosting regression | max_depth=1; n_estimators=50 |

#### 80:20 — Grouped 5-fold CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.01; l1_ratio=0.2 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.1 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=4; min_samples_leaf=5 |
| Random Forest regression | max_depth=None; min_samples_leaf=5 |
| Extra Trees regression | max_depth=3; min_samples_leaf=5 |
| Gradient Boosting regression | max_depth=1; n_estimators=50 |

#### 80:20 — Leave-one-participant-out CV

| Model | Selected parameters |
| --- | --- |
| Mean baseline | No tuned parameters |
| Median baseline | No tuned parameters |
| Ridge regression | alpha=10.0 |
| Elastic Net regression | alpha=0.01; l1_ratio=0.2 |
| Support Vector Regression (RBF) | C=0.1; epsilon=0.1 |
| K-nearest-neighbor regression | n_neighbors=3; weights=uniform |
| Decision Tree regression | max_depth=2; min_samples_leaf=5 |
| Random Forest regression | max_depth=None; min_samples_leaf=2 |
| Extra Trees regression | max_depth=3; min_samples_leaf=2 |
| Gradient Boosting regression | max_depth=1; n_estimators=50 |

## 15. Limitations and remaining work

- The sample contains 34 participants, with imbalanced ratings and only 7 test participants in the primary split.
- This is a single-source, rater-specific proximal-arm task. No independent external cohort or clinical validation was completed.
- A lower test MAE in one ratio/method is not proof of a universal winner; comparisons reuse participants and no statistical superiority test or uncertainty interval is claimed.
- Coordinate-quality exclusions may remove difficult cases. Performance on excluded arms is not established.
- Viewpoint-dependent 2D features and upstream tracking refinement limit conclusions about deployment on unseen videos/cameras.
- SHAP and LIME describe model associations. Some local LIME fits, particularly KNN/tree cases, are weak; attribution stability across seeds/backgrounds was not studied.
- The study does not provide finger-specific hand-function scores, measured %MVC, synthetic augmentation, or a newly connected website model.

The mandatory model/split/validation/explanation/reporting work for the available upper-limb scope is complete. Teacher clarification is still needed if the intended deliverable specifically requires fingers/distal-hand labels or measured MVC.

## 16. Evidence and source references

- [MODYS-video dataset and publication files](https://zenodo.org/records/5638470).
- [Haberfehlner et al. (2023), reference study](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1108114/full). Our feature definitions and validation differ; this report does not claim to outperform that paper.
- [Kernel SHAP documentation](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html).
- [LIME documentation](https://lime-ml.readthedocs.io/en/latest/lime.html).
- [CEDE amplitude-normalization guidance](https://cede.isek.org/method/1/4/).
- [Actual comparison CSV](teacher_study_comparison.csv).
- [All feature-importance values](teacher_study_feature_importance.csv).
- [Explanation/fidelity summary](teacher_study_explanation_summary.csv).
- [Artifact-verification record](teacher_study_verification.json).
- [Inspected landmark and workbook evidence](teacher_study_scope_evidence.json).
- Full run: [study_report.txt](../results/teacher_study_run1/study_report.txt).
- Exact eligible cohort: [evaluation_cohort.csv](../results/teacher_study_run1/evaluation_cohort.csv).
- Source/data hashes and software versions: [provenance.json](../results/teacher_study_run1/provenance.json).
