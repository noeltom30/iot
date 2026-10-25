# Arm dystonia assessment from existing movement coordinates

Implementation and evaluation report · 23 October 2026

## Executive overview

This project implements a local research application that estimates a clinician's arm dystonia amplitude rating from an existing sequence of shoulder, elbow, and wrist coordinates. It uses publicly released MODYS-video data. The researchers have already converted their recordings into body-point coordinates, so this implementation does not process videos, train a pose estimator, or require a camera.

The completed system downloads and validates the data, joins each recording to its clinical labels, rejects unreliable tracking, calculates 12 movement and posture measurements, evaluates three prediction approaches, saves trained models, and provides an interactive demonstration. Its primary evaluation includes 120 eligible arm samples from 65 sitting recordings and 34 participants. Each participant is kept entirely outside the training data when their recordings are evaluated.

Ridge regression achieved a mean absolute error of **0.1626** on the normalized 0–1 rating scale, compared with **0.1764** for Random Forest and **0.2315** for a mean-score baseline. These correspond to approximately 29.8% and 23.8% lower MAE than the baseline. They are reductions in prediction error, not classification accuracies. The final application currently uses the Random Forest family specified before reviewing these comparisons.

The results support further investigation of coordinate-based rating estimation, but they do not establish clinical validity. The models make substantial errors on some low-scoring recordings, and the evaluation covers only a small cohort with one rater's labels. No time-series model has been implemented yet. Temporal models, external validation, and better characterization of errors are extensions discussed later in this report.

## 1 Understanding the problem

### Clinical context and the prediction target

Dystonia involves involuntary muscle contractions associated with abnormal postures or movements. The reference study investigates estimating dystonia ratings in people with dyskinetic cerebral palsy from movement coordinates. Its clinical ratings use the Dyskinesia Impairment Scale, abbreviated DIS. This project addresses one narrow item: **proximal-arm dystonia amplitude during sitting at rest**. “Proximal arm” refers to the upper-arm region; “amplitude” concerns the extent of the observed dystonic posture or movement. [Reference study](https://doi.org/10.3389/frobt.2023.1108114)

The target is a clinician's ordinal score from 0 to 4, divided by its maximum score of 4. The observed normalized labels are therefore 0, 0.25, 0.50, 0.75, and 1.00. The model returns a continuous estimate between 0 and 1. For example, a prediction of 0.62 is an estimate on this rating scale. It is not a 62% probability of disease or a percentage of total disability. Because the underlying rating is ordinal, treating its steps as equally spaced numerical differences is a modeling approximation.

### What the input looks like

A coordinate CSV is a spreadsheet-like text file. Each row describes one video frame, and columns give the horizontal position, vertical position, and tracking likelihood for each body point. A likelihood is the pose estimator's confidence-like output for a landmark; it is not clinical certainty. The data were sampled at 25 frames per second, giving a time step of 0.04 seconds. [Dataset description](https://zenodo.org/records/5638470)

One example for a single frame might be shoulder position (200, 140), elbow position (210, 200), and wrist position (250, 220), measured in image pixels. Repeating those observations over many frames creates a movement trajectory. The project uses both arms, but produces a separate prediction for each arm.

### Scope of the completed work

The implemented task is numerical score estimation, also called regression. It does not distinguish healthy people from people with CP, because this experiment does not contain the required healthy-control comparison. It does not predict dystonia duration, choreoathetosis, leg scores, treatment response, future disease progression, or frame-by-frame abnormal-movement events. It also does not evaluate how accurately a pose estimator would track an unfamiliar person in a new video.

## 2 Dataset selection and construction of the cohort

### Existing data and provenance

The public release lists 188 sequences across sitting and lying recordings. This implementation downloads the sitting coordinate ZIP, clinical scoring workbook, workbook documentation, and README from Zenodo. Only sitting coordinates are used for the arm experiment. Original videos and stick-figure movie archives are unnecessary inputs. The downloader checks published MD5 checksums and rejects ZIP paths that would escape the intended extraction directory. [Published release](https://zenodo.org/records/5638470)

The downloaded sitting archive contains 94 coordinate CSVs. A file's first three digits identify the recording. The clinical workbook supplies the corresponding recording number, participant ID, timepoint, rater, and scores. Timepoints are retained as metadata, including baseline and follow-up recordings. Files are selected by their archive's posture, rather than inferring posture from the filename suffix.

The reference article reports 187 analyzed video sequences, while the release lists 188. This report uses the actual local file inventory and audit for its sample counts; it does not treat those two published totals as interchangeable. The present experiment's usable cohort is smaller than either total.

### Label matching rules

For the right arm, the target is `D_RAP_R_tA / D_RAP_R_tA_max`; for the left, it is `D_LAP_R_tA / D_LAP_R_tA_max`. The loader confirms a maximum score of 4 and verifies agreement with the workbook's supplied normalized score. Blank labels and the raw sentinel value `999`, meaning “not scored,” remain missing and are excluded from supervised learning.

The coordinate labels use suffix `1` for the right side and `2` for the left. This convention was checked against the researchers' `src/features.py` at commit `fb745edb360e9ab120280923bd2be58fd8c91fd9`. Swapping these sides would pair movements with the wrong clinical label. Duplicate recording/rater rows and conflicting participant or timepoint mappings raise errors instead of being silently merged. [Researchers' code](https://github.com/RehabAUmc/modys-video)

Rater 1 is used throughout the primary experiment. Using one rater avoids silently combining different rating styles and gives a consistent target definition. The cost is reduced data availability and dependence on that rater's judgments. Training separate rater-specific models or constructing a documented consensus target are alternatives; neither was implemented here.

### Audited sample counts

| Stage | Count | Meaning |
|---|---:|---|
| Sitting coordinate files | 94 | Available recordings before selecting a rater |
| Rater 1 clinical recordings | 66 | Recordings with a clinical row from the selected rater |
| Candidate arm rows | 132 | Two arm rows for each selected recording |
| Missing arm labels | 1 | Excluded before feature-based learning |
| Labeled arm rows | 131 | Coordinate-to-label matches with a valid target |
| Tracking quality exclusions | 11 | Labeled arms failing the quality rules |
| Eligible arm samples | 120 | 59 left arms and 61 right arms |
| Eligible recordings | 65 | At least one eligible arm |
| Eligible participants | 34 | The independent grouping unit for evaluation |

Source: `data/processed/audit.json`, `manifest.csv`, and `features.csv`. The 28 coordinate recordings without a selected-rater row are outside this experiment, rather than being tracking exclusions.

The 120 arm samples are not 120 independent people. A participant can contribute both arms and several recordings. The eligible coordinate arrays contain 500–501 frame rows, corresponding to approximately 20 seconds at the configured frame rate. That describes the supplied arrays, not an independently verified duration of each original video.

| Normalized clinical score | Arm samples |
|---|---:|
| 0.00 | 13 |
| 0.25 | 5 |
| 0.50 | 51 |
| 0.75 | 29 |
| 1.00 | 22 |

This distribution is uneven. In particular, a model has very little evidence for the 0.25 category, and aggregate performance is strongly influenced by the 51 samples at 0.50. No artificial resampling or target balancing was applied in the completed experiments.

## 3 System architecture

![Architecture of the implemented coordinate analysis system](assets/architecture.svg)

*Figure 1. Offline training and prediction share the same coordinate preprocessing and feature functions. The application reconstructs its skeleton display from coordinates.*

### A modular local pipeline

The architecture separates data acquisition, data matching, signal processing, feature calculation, model training, evaluation, and presentation. These stages are ordinary Python modules rather than a single large notebook. Intermediate CSV and JSON files make it possible to inspect what happened at each stage. Model training runs offline; the application loads saved models to make predictions without retraining on each interaction.

The primary modules are `load_data.py`, `preprocess.py`, `features.py`, `train.py`, `evaluate.py`, and `predict.py`. The interface is implemented in `app.py`, and the skeleton renderer is in `visualize.py`. A central `config.yaml` records thresholds, paths, tuning settings, and the configured final model family.

This design was chosen because the dataset is small enough for a local workflow and because transparent intermediate outputs are valuable when labels and movement data must be checked carefully. A database, hosted API, distributed training service, or GPU would add operational overhead without being necessary for this experiment. The tradeoff is that the project is a single-machine research prototype rather than a deployed clinical service with accounts, access controls, monitoring, and a formal model registry.

### Technology choices and alternatives

| Choice used | Main benefit | Cost or alternative |
|---|---|---|
| Existing coordinate CSVs | Avoids pose-training work and makes the experiment reproducible | Depends on the original tracking; new-video robustness remains unknown |
| Python scientific stack | Shared ecosystem for tables, signals, models, and plots | Requires a compatible Python environment |
| pandas and openpyxl | Explicit joining and inspection of CSV and Excel inputs | Schema rules are specific to this release |
| NumPy and SciPy | Direct geometric calculations and segment-wise smoothing | Processing choices can alter movement signals |
| scikit-learn pipelines | Keeps fitted preprocessing inside training folds | Feature-based models lose detailed sequence structure |
| CSV JSON and joblib outputs | Easy inspection and repeatable local inference | Less deployment governance than a model registry; joblib files must be trusted |
| Streamlit | Rapid local demonstration with upload and chart controls | Less control and operational isolation than a custom frontend and backend |

The project uses a local virtual environment and a dependency lock file. It does not install DeepLabCut as part of its runtime. The reference repository is consulted for data conventions; the delivered pipeline is a separate implementation and is not an exact reproduction of the article's full feature pipeline.

## 4 Coordinate preprocessing and quality control

### Input validation and time handling

The loader expects DeepLabCut's three-row CSV header and requires shoulder, elbow, and wrist `x`, `y`, and `likelihood` columns on both sides. It rejects duplicate landmark columns, multiple scorer columns, invalid frame indices, and unsupported input layouts. Nonfinite numerical coordinates become missing values. Missing frame indices are inserted as missing rows so a gap is not mistaken for a normal 0.04-second transition.

### Confidence filtering and interpolation

A landmark is accepted when its likelihood is strictly greater than 0.8 and no greater than 1, and both coordinates are finite. Low-likelihood points are masked. Only internal gaps of at most five frames are linearly interpolated. Missing endpoints and longer gaps stay missing. At 25 Hz, five missing frame positions represent 0.20 seconds of missing observations; the two observed endpoints are separated by 0.24 seconds.

Interpolation makes short tracking failures less disruptive, but it estimates a straight path that may omit real movement. Filling every gap would retain more rows at the cost of inventing longer trajectories. Dropping an entire recording whenever a single point is missing would be simpler but discard substantial usable data. The implemented rule is a conservative compromise whose threshold should be revisited with visual review and further validation.

### Smoothing and coordinate normalization

A seven-frame Savitzky–Golay filter with a degree-two polynomial smooths each continuous valid segment independently. It reduces tracking jitter while preserving local trends more flexibly than a plain moving average. It can still alter short movements, and it is an offline operation that uses neighboring observations on both sides of a frame. The implementation does not claim real-time causal processing.

Wrist positions are expressed relative to the shoulder. This removes image translation shared by the arm and shoulder, including some whole-body or camera motion. Distances are divided by the recording's median reliable distance between the two shoulders. Widths below five pixels or nonfinite widths are excluded from the scale estimate. This seeks to reduce image-scale differences, but shoulder width itself is affected by camera angle, posture, and tracking error. The pixel-unit alternative is evaluated later.

### When an arm is accepted

An arm needs at least 60% original coverage of all three required landmarks, at least two seconds' worth of valid frame observations after preprocessing, and at least 20 valid adjacent frame pairs. The two-second criterion is cumulative valid observation count, not a guarantee of one uninterrupted two-second segment. Normalized processing also requires a usable shoulder-width scale. Degenerate arm geometry, where the elbow angle cannot be meaningfully calculated, prevents prediction.

Original coverage is checked before interpolation so filling gaps cannot turn a mostly unreliable recording into an apparently well-tracked example. Quality is assessed per arm: one side may remain usable when the other is rejected. These rules excluded 11 labeled arm samples. Rejecting poor tracking improves input reliability, but can also select easier-to-track movements and bias the assessed cohort. Retaining all 34 participants does not eliminate that possibility.

## 5 Feature representation

A feature is a numerical description that makes movement manageable for a conventional prediction model. Each accepted recording and arm becomes a row of 12 values. The elbow angle comes from the angle between the shoulder-to-elbow and wrist-to-elbow vectors. Wrist speed is the distance between consecutive valid shoulder-relative wrist positions multiplied by 25. Derivatives are never calculated across an unfilled gap.

| Feature | Meaning |
|---|---|
| `angle_median` | Typical projected elbow angle |
| `angle_std` | Overall variation in projected elbow angle |
| `angle_iqr` | Spread of the middle half of elbow angles |
| `angle_range` | Maximum minus minimum elbow angle |
| `wrist_x_std` | Horizontal variation of shoulder-relative wrist position |
| `wrist_y_std` | Vertical variation of shoulder-relative wrist position |
| `wrist_radius_median` | Typical distance from the wrist's median relative position |
| `wrist_radius_p90` | Upper-range wrist displacement from that median position |
| `speed_median` | Typical wrist speed |
| `speed_p90` | Upper-range wrist speed |
| `speed_std` | Variation in wrist speed |
| `path_per_valid_second` | Path length divided by valid adjacent-pair duration; equivalent to mean valid-pair speed |

Angles are in degrees. Normalized distances use shoulder-width units, and speeds use shoulder widths per second. The pixel-unit experiment retains shoulder-relative movement but removes division by shoulder width. The features are 2D image measurements; none is a validated 3D anatomical measurement or a direct measurement of muscle activity.

This compact representation is interpretable, inexpensive, and compatible with a small dataset. Its limitations are information loss and sensitivity to chosen summaries. Median and percentile statistics describe distributions, but do not preserve when an event occurs or how long particular postures persist. The current set also omits shoulder motion relative to the torso, which could matter for a proximal-arm rating. Some features are correlated, and range can be sensitive to an extreme tracking point. There is no learned feature selection in the present pipeline.

Participant IDs, recording IDs, timepoints, rater IDs, tracking coverage, and clinical labels are excluded from model inputs. Tracking-quality fields control eligibility and are reported for inspection, rather than being used as shortcuts for severity prediction.

## 6 Prediction models and architecture choices

### Mean-score baseline

The baseline ignores the movement features and predicts the mean clinical score in the current training fold. Its role is to establish whether a model improves on a simple guess based on the training distribution. It cannot distinguish recordings, but can perform reasonably near a common score. Beating it supports an association between the chosen input representation and the labels; it does not by itself establish clinical usefulness.

A median-score constant predictor would align more directly with an absolute-error objective, whereas the mean is optimal for a squared-error objective on its training values. The implemented comparisons include the mean baseline only. Adding a median baseline would make the MAE benchmark more demanding and is an appropriate next check; the reported relative improvements refer specifically to the implemented mean baseline.

### Ridge regression

Ridge is a linear model with a penalty that discourages very large coefficients. The pipeline first offers median imputation for missing feature values, then standardizes features, then fits Ridge. Standardization gives degree-based and distance-based measurements comparable scales for the penalty. The imputer is a safeguard; all 120 eligible rows in the primary feature table have complete feature values.

The penalty strength, alpha, is selected from 1, 10, and 100 using inner participant-grouped validation. Alpha 10 was selected in two outer training folds and alpha 100 in three. Ridge is simple and constrained, which is attractive when independent participants are scarce. Its weakness is a linear assumption that can miss nonlinear movement-score relationships. [Ridge documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

### Random Forest regression

Random Forest averages predictions from many decision trees, allowing nonlinear relationships and interactions. The implementation uses 200 trees, random seed 42, and a small grid combining maximum depth 3 or unrestricted depth with minimum leaf sizes of 2 or 5. Each outer training set selects its own configuration. Standardization is unnecessary for the tree splits, although the common pipeline includes training-fitted imputation.

The advantages are flexible relationships and modest input preparation. Disadvantages include greater variance on small cohorts, unstable feature importance when predictors overlap, and no guarantee that added features improve performance. The final all-data Random Forest selected depth 3 and minimum leaf size 2 using grouped tuning. [Random Forest documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)

### Other model families

Gradient boosting and support-vector regression would be reasonable additional tabular comparisons, but were not trained. Ordinal regression could explicitly model the ordered rating levels instead of approximating them as continuous values. A multivariate time-series regressor could preserve movement structure that the summary features discard. A large recurrent network or transformer would add capacity, but the 34-participant cohort gives limited evidence for estimating many parameters. These are tradeoffs to test, not established rankings for this dataset.

One shared model is trained across left and right arm samples rather than separate side-specific models. This uses the small cohort more efficiently and applies the same feature definitions to each side. It assumes the feature-to-score relationship can be pooled across sides; no side indicator or left–right asymmetry feature is provided to the model. Separate models would allow different relationships but have fewer examples available to each.

## 7 Evaluation design

### Why the participant is the split unit

A random split of arm rows could put a person's left arm in training and right arm in testing, or place one visit in each set. A model could then benefit from that person's recurring posture or recording characteristics. The intended question is performance on an unseen participant, so every arm and timepoint from a participant stays together.

Five outer GroupKFold partitions are used. One fold holds out six participants and the remaining four hold out seven each. Their test sets contain 23, 25, 24, 24, and 24 arm samples. Every eligible sample receives one outer held-out prediction per model. All three models use the same partitions. Split assignments are saved and checked for participant overlap.

### Nested tuning and preprocessing boundaries

Inside each outer training set, up to three inner participant-grouped folds choose model settings. The fitted imputer and Ridge scaler are refitted within each inner training partition. No held-out participant supplies a training mean, imputation value, scaling statistic, or tuning label. Recording-specific masking, smoothing, and body-scale calculation use that recording's coordinates and fixed rules, rather than pooled outcome labels.

The inner selection objective is sample-level MAE. The implementation's inner Ridge objective uses its raw predictions; outer evaluation and inference clip predictions to 0–1. That small objective mismatch is an implementation detail worth aligning in a future revision. No feature selection is performed, and no untouched external dataset is available. Nested parameter tuning reduces one source of optimism, but choosing a new model family or preprocessing configuration after reviewing all outer results would still require fresh confirmation.

### Metrics in plain language

Mean absolute error, or MAE, is the average distance between prediction and clinician score. If the score is 0.75 and the prediction is 0.60, the absolute error is 0.15. Root mean squared error, or RMSE, gives larger mistakes more influence. Participant-balanced MAE first averages errors within each participant and then averages participants equally, reducing the influence of people with more recordings.

The reported fold standard deviation describes how much fold MAE varies. It is not a confidence interval and does not establish that a difference between models is statistically significant. The reported overall MAE pools all held-out arm predictions; the mean of five fold MAEs differs slightly because fold sizes differ.

## 8 Primary results and their interpretation

| Model | MAE | RMSE | Participant balanced MAE | Fold MAE standard deviation |
|---|---:|---:|---:|---:|
| Mean-score baseline | 0.2315 | 0.2910 | 0.2293 | 0.0398 |
| Random Forest | 0.1764 | 0.2221 | 0.1722 | 0.0354 |
| Ridge regression | 0.1626 | 0.2188 | 0.1612 | 0.0366 |

Source: `results/metrics.csv`. All rows use the same 120 arm samples and 34 participants.

![Prediction errors for the primary models](assets/model_comparison.svg)

*Figure 2. Lower values indicate smaller errors on the normalized rating scale. These are descriptive comparisons from one grouped evaluation, with no confidence intervals attached.*

### What improved and what did not follow from it

Random Forest lowered MAE by 0.0551 relative to the baseline, approximately 23.8%. Ridge lowered it by 0.0689, approximately 29.8%. Multiplying normalized MAE by four gives average error in original 0–4 rating units: approximately 0.93 for the baseline, 0.71 for Random Forest, and 0.65 for Ridge. This conversion gives scale context, not a clinically acceptable-error threshold.

Ridge outperformed Random Forest on all three aggregate metrics. A plausible explanation is that a constrained linear model generalizes well with this feature set and small cohort, but the experiment does not isolate that explanation. It does not demonstrate that linear models are universally better or that the relationship is inherently linear. Ridge had lower MAE in four of five outer folds, while Random Forest was slightly lower in the remaining fold.

The final application remains configured to use Random Forest. Keeping the prespecified family distinguishes the deployed demonstration from a model chosen after inspecting outer-fold comparisons. Ridge remains a strong candidate for a separately planned next version. Calling whichever model looks best on this evaluation a conclusively validated winner would overstate the evidence.

### Differences between sides

| Model | Left arm MAE with 59 samples | Right arm MAE with 61 samples |
|---|---:|---:|
| Mean-score baseline | 0.2200 | 0.2426 |
| Random Forest | 0.1683 | 0.1842 |
| Ridge regression | 0.1497 | 0.1751 |

Source: `results/side_metrics.csv`. Right-arm error is higher for both learned models in this run. Different label distributions, tracking conditions, or sampling variation could contribute. The analysis does not establish a biological explanation or a reliable population-level side difference.

### Where aggregate MAE hides a weakness

The models compress predictions toward the middle of the scale. For the 13 samples with a clinician score of zero, Random Forest predicts an average of 0.4288 and Ridge an average of 0.4459. For the 22 samples scored 1.00, their average predictions are 0.8179 and 0.7818. Thus both models overestimate low ratings and underestimate high ratings on average.

| Clinician score | Samples | Random Forest mean prediction | Ridge mean prediction |
|---|---:|---:|---:|
| 0.00 | 13 | 0.4288 | 0.4459 |
| 0.25 | 5 | 0.4829 | 0.4703 |
| 0.50 | 51 | 0.4513 | 0.5027 |
| 0.75 | 29 | 0.6938 | 0.6452 |
| 1.00 | 22 | 0.8179 | 0.7818 |

Source: grouped calculation from `results/oof_predictions.csv`. Samples within a participant are related, and these subgroup counts are small.

![Mean prediction at each clinician score](assets/score_bias.svg)

*Figure 3. The dashed line represents perfect average agreement. Predictions for low clinician scores are substantially above that line. Group means do not show the full spread of individual errors.*

This behavior is a material limitation: a favorable overall average does not mean the model reliably recognizes recordings with little or no rated arm dystonia amplitude. Sparse low-score examples may contribute, but imbalance is not proven to be the sole cause. The common 0.50 group also illustrates why results depend on the metric: Random Forest's MAE there is 0.1073, slightly worse than the baseline's 0.0886, even though its overall MAE improves. Ridge's MAE in that group is 0.0636.

The score-zero subgroup describes zero on this particular arm-amplitude item, not absence of CP or of all dystonia elsewhere. There is no implemented decision threshold or validated detection sensitivity for “normal versus abnormal.”

## 9 Sensitivity experiments

Four predefined Random Forest configurations were compared on the intersection of eligible samples. All four happened to retain the same 120-sample cohort and used matching participant folds, with separate nested tuning for each configuration. The two comparisons that change input processing rebuild features rather than changing settings only at prediction time.

| Experiment | Features and processing | MAE | RMSE |
|---|---|---:|---:|
| Posture only | Eight posture and position features with normalization | 0.1662 | 0.2158 |
| With speed | All 12 features with normalization | 0.1764 | 0.2221 |
| Pixel units | All 12 features without shoulder-width division | 0.1518 | 0.1985 |
| Confidence 0.70 | All 12 features with likelihood threshold reduced to 0.7 | 0.1744 | 0.2191 |

Source: `results/experiments.csv`. These are exploratory sensitivity results; they did not change the final configured model.

Adding speed features increased MAE relative to posture-only features by approximately 0.0102. This suggests that the added summaries did not help this particular Random Forest configuration. Derivative noise, feature redundancy, the amplitude target, and sampling variability are possible explanations. It does not show that temporal information is useless: summary speeds and a model of the full sequence are different representations.

Pixel-unit features produced the lowest Random Forest error among these configurations, about 0.0246 below the normalized version. One interpretation is that shoulder-width normalization introduced noise. Another is that pixel scale preserves recording characteristics that happen to correlate with labels in this dataset. The comparison cannot distinguish those explanations. A new camera setup could reverse the advantage, so this result is insufficient grounds to discard normalization universally.

Reducing the likelihood threshold gave a small MAE change of approximately 0.0020. That is too small to call a confirmed improvement from this single evaluation, and it accepts points with lower tracking likelihood. Further threshold exploration should consider tracking quality and input coverage alongside score error. The current experiments do not examine every interpolation rule, smoothing window, quality threshold, rater, or model family.

## 10 Explaining model behavior

The implementation uses held-out permutation importance for Random Forest, with ten shuffles per feature in each outer fold. A feature is shuffled across held-out arm samples while other values are kept in place, and the change in MAE is measured. This is an implemented explanation method; SHAP was discussed as an alternative but is not installed or implemented in the pipeline. [Permutation importance documentation](https://scikit-learn.org/stable/modules/permutation_importance.html)

Median projected elbow angle has the largest mean MAE increase when shuffled, approximately 0.0567, compared with about 0.0022 for elbow-angle range. Several other features have mean importances near zero or slightly negative. This indicates that the model relies strongly on typical elbow posture within this evaluation. It does not establish that elbow angle causes dystonia or uniquely measures it.

Features can overlap in information, so shuffling one may underestimate its contribution when another provides a substitute. Negative values can arise through sampling variation, noisy inputs, or unhelpful fitted relationships. With correlated arms and repeated recordings, the shuffles and their spread are descriptive rather than a formal participant-level significance test. Importance was not used to select features or retune models using held-out labels.

## 11 Application behavior and delivered artifacts

The Streamlit interface supports study-example selection and coordinate CSV upload. It displays left and right predicted scores, original tracking coverage, available clinician scores, reconstructed skeleton animation, projected elbow-angle curves, and shoulder-relative wrist-speed curves. The evaluation view includes overall model errors, plots, permutation importance, and sensitivity comparisons. Users can download a prediction summary.

Study examples load a saved outer-fold model whose training participants exclude the displayed person. This prevents a visually impressive demonstration from quietly using an in-sample prediction. Exact uploads matching the hashed eligible study files are routed to their held-out models too. An unfamiliar upload uses the final model fitted on all eligible study participants. An edited file or an unrecognized recording from a previously seen participant cannot be reliably identified from file equality alone, so an unfamiliar upload must not be treated as an independent performance test.

Both command-line and application inference call the same preprocessing and feature functions used for training. Model bundles store the feature order, preprocessing configuration, training membership, selected parameters, schema version, and key library versions. Separate provenance files record data hashes and configuration fingerprints. The current code does not automatically verify a source-code hash or enforce exact package-version compatibility when loading a model; retraining is required after feature or preprocessing changes. Only trusted joblib files should be loaded.

The application is local to the machine and is not a public deployment. It has no implemented patient account system, longitudinal clinical database, clinical integration, calibrated prediction intervals, drift monitor, or prospective safety evaluation. Its animation is a coordinate reconstruction and should not be mistaken for the original recording.

## 12 Verification and reproducibility

The implementation session passed **22 automated tests**. They cover known elbow geometry, constant-velocity calculations, invariance to image translation and uniform scaling, bounded gap interpolation, smoothing across separate segments, valid-pair speed handling, confidence rejection, missing labels, side matching, ambiguous joins, participant grouping, nested training outputs, and refusal to predict on inadequate tracking. App integration checks cover loading, changing the selected recording, changing arms, and the empty-upload state.

The generated animation JavaScript also passed a syntax check, and command-line inference succeeded on an actual coordinate CSV. A live browser visual review was unavailable because no browser session was exposed through the computer-use connector. Automated app checks are useful evidence of execution, but do not replace full interaction, accessibility, upload-path, cross-browser, or visual testing. The optional notebook was generated; it was not reported as an executed notebook test.

For this report, the saved outputs were independently checked to contain 360 unique model/sample prediction rows, meaning 120 for each of three models. Saved outer-fold participant lists were checked for zero train/test overlap and complete coverage of the 34 participants. Counts and numerical summaries in this report are calculated from the saved evidence, without retraining or changing the models.

Reproduction from this project folder uses the provided lock file and downloader:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe -m src.train --experiments
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The existing workspace already contains the environment, data, and trained outputs. The optional notebook walkthrough has its own additional dependency file. The source scripts and outputs are versioned by files and hashes, but this workspace was not initialized as a Git repository during implementation; a committed code revision remains an additional reproducibility improvement.

## 13 Limitations and implications

**Small and dependent sample.** Thirty-four participants limit estimates of generalization. Both arms and repeated timepoints are related observations. Grouping prevents person-level leakage, but does not create more independent people. No confidence intervals, formal model-difference tests, repeated outer-split analysis, or external validation were implemented.

**Target uncertainty and ordinal structure.** A single rater's scores are the reference, not an error-free physical measurement. Another rater or a consensus panel could yield different results. The continuous regression objective approximates an ordinal scale and does not implement the full DIS. No clinical acceptability threshold for an error of 0.16–0.18 has been established here.

**Limited low-score performance.** The low-score groups are small, and both models substantially overestimate the score-zero group. Reporting aggregate error alone would obscure this. More representative low-score examples and participant-aware uncertainty analysis are priorities before any stronger claim.

**Tracking and projection effects.** The model starts from researcher-provided coordinates and inherits any tracking or preprocessing artifacts. Filtering and normalization cannot remove camera viewpoint, occlusion, or the loss of depth. Pose generalization to new recordings has not been evaluated. The likelihood threshold is a practical quality rule rather than a calibrated clinical threshold.

**Information removed by the representation.** The 12 summaries discard much of the movement sequence and omit some potentially relevant torso and shoulder behavior. The system does not identify the duration of abnormal events or localize which frames drive a rating. Its quality acceptance rules may also remove difficult cases.

**Selection and transfer risks.** Several models and processing configurations have now been inspected on the same cohort. Their most favorable result is exploratory, especially if selected after those comparisons. A separate confirmation set is needed for an independently assessed winner. Better error in pixels on this dataset does not establish resilience to a new camera or institution.

**Prototype readiness.** Passing software tests supports implementation correctness for the tested cases; it does not validate the medical construct, production reliability, or clinical decision-making. The delivered model produces a point estimate with no calibrated uncertainty. The appropriate current use is research exploration and demonstration.

## 14 Prioritized extensions

First, characterize errors and uncertainty more thoroughly. Use participant-level resampling or a planned repeated grouped evaluation, examine score distributions and tracking exclusions, and assess agreement with more than one rater. These analyses should keep all observations from each participant together and avoid presenting exploratory subgroup patterns as established findings.

Second, test temporal representations while retaining the existing CSV inputs. A conservative extension would summarize consecutive time windows and fit Ridge. A multivariate MiniRocket transform with a Ridge regressor is another candidate; temporal convolutional networks or a small GRU/LSTM can follow if simpler temporal methods justify the added complexity. These models have **not** been implemented or evaluated in the present project. MiniRocket-based regression is supported in the sktime ecosystem, but model-specific preprocessing and tuning would still need participant-grouped control. [Time-series regression documentation](https://www.sktime.net/docs/api-reference/sktimeregressionkernel-basedrocketregressor/)

Such an experiment would input a sequence of elbow angles, relative wrist positions, and speeds, then predict one arm score for the recording. A recording-level label must not be treated as a validated label for every frame. If training on windows, windows are related instances and their predictions need an explicitly defined recording-level aggregation or learning objective. Missing segments and any sequence-length changes must preserve meaningful timing. No new video extraction is required for this extension.

Third, consider target-aware alternatives such as ordinal regression and separate, documented rater models, followed by new participants or an external site for confirmation. A model intended for a different pose-estimation system would need a new assessment of coordinate compatibility and tracking quality. Clinical deployment would require a substantially broader validation and operational program than the current prototype.

## 15 Overall assessment

The implemented project establishes a complete, inspectable path from existing movement coordinates to arm-amplitude score estimates. Its strongest engineering choices are explicit label matching, per-arm quality rejection, shared training and inference functions, participant-grouped nested evaluation, and a demonstration that uses held-out study models. Its strongest empirical result is that both learned models improve aggregate MAE over the mean-score baseline, with Ridge performing best in the primary feature configuration.

The main scientific reservation is that overall improvement coexists with substantial low-score errors, limited independent participants, and no external confirmation. The sensitivity experiments show that representation choices matter; they do not identify a universally optimal design. The project is a useful foundation for a careful comparison of summary features and temporal representations, with claims limited to the measured rating-estimation task.

## Appendix A Evidence and implementation map

| Evidence or component | Project location |
|---|---|
| Matching rules and CSV validation | `src/load_data.py` |
| Quality rules and signal processing | `src/preprocess.py` |
| Feature definitions | `src/features.py` |
| Models and grouped nested evaluation | `src/train.py` |
| Metric definitions and plots | `src/evaluate.py` |
| Prediction behavior | `src/predict.py` |
| Application and animation | `app.py`, `src/visualize.py` |
| Fixed settings | `config.yaml` |
| Cohort inventory and exclusions | `data/processed/audit.json`, `manifest.csv`, `features.csv` |
| Primary aggregate and subgroup results | `results/metrics.csv`, `side_metrics.csv`, `fold_metrics.csv` |
| Individual held-out predictions | `results/oof_predictions.csv` |
| Split membership and selected parameters | `results/fold_assignments.json`, `tuning.json` |
| Sensitivity results | `results/experiments.csv` |
| Feature importance | `results/permutation_importance.csv`, `permutation_importance_by_fold.csv` |
| Data and environment provenance | `results/provenance.json`, `requirements.lock.txt` |
| Prediction bundles | `models/*_fold_*.joblib`, `models/final_model.joblib` |
| Tests | `tests/` |
| Optional walkthrough | `notebooks/01_explore.ipynb` |

## Appendix B Glossary

| Term | Meaning in this report |
|---|---|
| Landmark | A tracked body point, such as the wrist |
| Markerless tracking | Estimating body points from images without attached physical markers |
| Coordinate | A point's horizontal or vertical image position |
| Feature | A numerical summary used as model input |
| Regression | Predicting a numerical value |
| Ordinal score | An ordered rating whose steps need not represent equal physical differences |
| Hyperparameter | A model setting selected before fitting the final coefficients or trees |
| Regularization | A constraint that discourages overly complex fitted relationships |
| Fold | One partition in cross-validation |
| Held-out prediction | A prediction for data excluded from the model's training |
| Leakage | Information crossing the intended training/evaluation boundary |
| MAE | Average absolute prediction error |
| RMSE | Error measure that gives large mistakes greater influence |
| Normalization | Rescaling a measurement to reduce differences such as image scale |
| Permutation importance | Change in prediction error when a feature's values are shuffled |

## References

1. Haberfehlner and colleagues. MODYS-video coordinate data and clinical scores, Zenodo record 5638470. https://zenodo.org/records/5638470
2. Haberfehlner and colleagues. Towards automated video-based assessment of dystonia in dyskinetic cerebral palsy. Frontiers in Robotics and AI, 2023. https://doi.org/10.3389/frobt.2023.1108114
3. RehabAUmc. MODYS-video reference repository; data conventions checked at commit `fb745edb360e9ab120280923bd2be58fd8c91fd9`. https://github.com/RehabAUmc/modys-video
4. scikit-learn. Ridge regression documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
5. scikit-learn. RandomForestRegressor documentation. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
6. scikit-learn. Permutation feature importance documentation. https://scikit-learn.org/stable/modules/permutation_importance.html
7. sktime. RocketRegressor documentation; cited for the proposed temporal extension. https://www.sktime.net/docs/api-reference/sktimeregressionkernel-basedrocketregressor/
