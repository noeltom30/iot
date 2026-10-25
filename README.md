# Arm dystonia assessment from existing movement coordinates

This project estimates a clinician's left and right proximal-arm dystonia amplitude scores during sitting at rest. It starts with the published MODYS-video coordinate CSVs. **No original video, camera, DeepLabCut installation, or pose extraction is required.**

The working pipeline is:

```text
Published coordinate CSVs + clinical workbook
  → verified recording/participant/arm matching
  → confidence filtering and short-gap interpolation
  → posture and movement features
  → nested participant-grouped model evaluation
  → saved prediction models and a local Streamlit demonstration
```

## Run the application

From PowerShell in this folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://127.0.0.1:8501 when the server is ready. You can also run `./run_app.ps1`.

Choose a study recording to see its coordinate-based skeleton animation, movement plots, clinician scores, and held-out predictions. Study examples use a fold model that excluded **all recordings of that participant**. Exact study-file uploads are recognized by SHA-256 and routed to the held-out model when available. Other uploads use the final all-data inference model and are not presented as evaluation results. A modified study file cannot be identified reliably from its coordinates alone.

The interface accepts the published three-row-header DeepLabCut CSV format, including `x`, `y`, and `likelihood` for shoulders, elbows, and wrists on both sides. It rejects inadequate tracking instead of returning a fabricated score. A score is a normalized amplitude rating, not a probability of having CP.

## Reproduce the pipeline

The local `.venv`, downloaded data, processed tables, trained models, and evaluation outputs have already been created in this workspace. To set up a fresh copy, use Python 3.11 or later (the verified environment uses Python 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe -m src.train --experiments
.\.venv\Scripts\python.exe -m pytest -q
```

The lock file records the environment used for the delivered run. `requirements.txt` contains compatible dependency ranges for other supported environments. The downloader fetches only sitting coordinates, the scoring workbook, and documentation from Zenodo, verifies published MD5 checksums, checks ZIP paths, and extracts into `data/raw/data_stickfigure_coordinates_sitting/`.

Individual commands:

```powershell
# Match recordings to clinical labels and write the audit.
.\.venv\Scripts\python.exe -m src.load_data

# Rebuild the manifest and features, without training.
.\.venv\Scripts\python.exe -m src.features

# Evaluate all three models and fit the configured final model.
.\.venv\Scripts\python.exe -m src.train

# Add predefined feature and confidence sensitivity experiments.
.\.venv\Scripts\python.exe -m src.train --experiments

# Predict from one existing CSV using the final inference model.
.\.venv\Scripts\python.exe -m src.predict "data/raw/data_stickfigure_coordinates_sitting/001_02DLC_resnet101_02Apr28shuffle1_200000filtered.csv" --output results/example_prediction.json
```

Running inference on a study CSV using `final_model.joblib` is an illustration of inference only, because the final model was fitted on eligible study participants. Use the application's study-example mode or `oof_predictions.csv` for held-out results.

For the optional notebook walkthrough, install its additional dependencies and launch JupyterLab from the same environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyterlab notebooks/01_explore.ipynb
```

## Data and target mapping

The default experiment uses **rater 1 only**. Do not pool different raters' labels without a separate, documented analysis.

| Meaning | Source column or rule |
|---|---|
| Participant | `ID` in the clinical workbook |
| Recording | `video`; matched to the first three filename digits |
| Timepoint | `time`: T0, T3, T12 |
| Rater | `scorer` |
| Right-arm amplitude | `D_RAP_R_tA / D_RAP_R_tA_max` |
| Left-arm amplitude | `D_LAP_R_tA / D_LAP_R_tA_max` |
| Missing score | Blank or raw value `999`; never converted to zero |
| Right-arm coordinates | `shoulder1`, `elbow1`, `wrist1` |
| Left-arm coordinates | `shoulder2`, `elbow2`, `wrist2` |

The arm-side mapping was verified against `src/features.py` in the researchers' public repository at commit `fb745edb360e9ab120280923bd2be58fd8c91fd9`. The implementation validates raw 0–4 scores, maximum scores of 4, and agreement with the workbook's normalized score. Ambiguous recording joins, duplicate rater rows, and inconsistent participant metadata raise errors.

Posture is determined by selecting the **sitting archive**, not inferred from filenames. The archive contains flat CSVs; its filenames do not consistently follow the README's illustrative suffix example.

The delivered audit found:

- 94 sitting coordinate files.
- 66 recordings with rater-1 clinical rows, from 34 participants.
- 131 labeled arm samples, with one additional arm label missing.
- 120 eligible arm samples across 65 recordings and all 34 participants after quality checks.
- 11 labeled arm samples excluded by the default tracking-quality rules.

## Preprocessing and features

Settings are recorded in `config.yaml` and embedded in every model bundle:

- Frame rate: 25 Hz. Frame indices must increase; missing frames are retained as missing rows.
- A landmark is accepted only when its likelihood is greater than 0.8 and at most 1.
- Only internal gaps of at most five frames are interpolated; endpoints and longer gaps remain missing.
- A seven-frame, degree-two Savitzky–Golay filter is applied independently to valid segments.
- An eligible arm needs at least 60% original three-landmark coverage, two seconds of valid frame observations, and 20 valid adjacent frame pairs.
- Wrist movement is measured relative to the shoulder, with distances normalized by the recording's median reliable bilateral shoulder width. A reliable width must be at least five pixels.
- Invalid geometry or a missing normalization scale prevents prediction.

The 12 model features summarize elbow angle, wrist position variability, wrist displacement from its median position, and wrist speed. Path length per valid second uses only valid adjacent pairs, without connecting across long gaps. No participant identifiers, clinical outcomes, rater IDs, tracking-quality fields, or recording durations are model inputs. Angles are 2D image projections rather than anatomical 3D measurements.

## Evaluation and delivered findings

Five outer `GroupKFold` folds hold out participants. Both arms and every timepoint stay in the same fold. Ridge and Random Forest parameters are selected using up to three inner participant-grouped folds. Imputation and scaling are fitted inside each training fold. Model predictions are bounded to the normalized 0–1 target range.

The primary run uses all 120 eligible samples:

| Model | MAE | RMSE | Participant-balanced MAE |
|---|---:|---:|---:|
| Mean-score baseline | 0.2315 | 0.2910 | 0.2293 |
| Random Forest | 0.1764 | 0.2221 | 0.1722 |
| Ridge regression | 0.1626 | 0.2188 | 0.1612 |

MAE is an absolute error on the normalized score scale. These values are not classification accuracies. Participant-balanced MAE first averages errors within each participant, then averages participants equally. Fold standard deviations describe variation across folds; they are not confidence intervals.

Ridge had lower MAE than the configured Random Forest in this run. The final inference artifact remains the **preconfigured Random Forest**, rather than switching model families after examining outer-fold scores. Treat any subsequent model selection as exploratory unless it is evaluated with an additional independent selection procedure or new participants.

Predefined sensitivity analyses, on the same 120-sample common cohort, yielded Random Forest MAEs of 0.1662 with posture features only, 0.1764 with speed features added, 0.1518 with pixel distances instead of shoulder-width normalization, and 0.1744 with a 0.7 confidence threshold. These results do not establish that pixel units will generalize better to new camera setups. They are exploratory comparisons, not independent confirmation of a winning configuration.

The held-out permutation analysis ranked median projected elbow angle highest in this run. Negative importance values can occur with noisy or correlated features; they are not evidence of clinical protection or causation. The implemented baseline is inspired by the study, not an exact reproduction of its feature definition or reported score.

## Outputs and code map

| Location | Contents |
|---|---|
| `data/processed/manifest.csv` | Labels, participant IDs, recording paths, matching status |
| `data/processed/features.csv` | Features, tracking quality, exclusions, and metadata |
| `data/processed/audit.json` | Cohort counts, missing labels, exclusion reasons |
| `results/report.md` | Primary evaluation summary |
| `results/metrics.csv` | Overall model errors |
| `results/fold_metrics.csv`, `side_metrics.csv` | Fold and left/right breakdowns |
| `results/oof_predictions.csv` | One held-out prediction per eligible arm and model |
| `results/fold_assignments.json` | Training and held-out participant IDs |
| `results/tuning.json` | Parameters selected within each training fold |
| `results/permutation_importance.csv` | Held-out feature-importance summary |
| `results/experiments.csv` | Predefined sensitivity comparisons |
| `results/provenance.json` | Data hashes, feature schema, and dependency versions |
| `models/*_fold_*.joblib` | Models for held-out study examples |
| `models/final_model.joblib` | Final Random Forest, feature order, preprocessing config, training membership |
| `notebooks/01_explore.ipynb` | Optional data and movement walkthrough |

`src/load_data.py`, `preprocess.py`, `features.py`, `train.py`, `evaluate.py`, and `predict.py` implement the corresponding stages. Retrain after changing preprocessing or feature code; do not reuse a model with a different preprocessing procedure. Load only trusted, locally generated joblib files.

The test suite covers known elbow geometry, constant velocity, normalization invariance, bounded interpolation, long-gap derivatives, confidence rejection, missing-label handling, side matching, duplicate/conflicting joins, participant separation, nested evaluation, and prediction rejection on inadequate data. The app has a separate integration smoke test when trained artifacts are present.

The delivered run passed 22 tests, including app loading, recording switching, arm selection, and the empty-upload state. The generated animation JavaScript passed a syntax check. A live browser visual check could not be completed because no browser session was available through the computer-use connector.

## Scope and limitations

This is a research demonstration estimating one rater's arm amplitude score. It does not diagnose CP, classify healthy controls, estimate 3D anatomy, or establish clinical validity. The cohort is small, measurements are projections, and clinician disagreement and tracking errors affect targets and features. Confidence filtering can change which participants and arms are represented; review the audit when changing settings.

The score model is evaluated on pre-extracted coordinates refined by the original researchers. These results do not measure the ability to extract poses from new videos. Generalization to new cameras, positions, populations, or newly generated coordinates needs additional validation. The final model does not provide a calibrated uncertainty estimate.

## Sources

- Dataset and documentation: https://zenodo.org/records/5638470
- Haberfehlner et al. (2023), *Towards automated video-based assessment of dystonia in dyskinetic cerebral palsy*: https://doi.org/10.3389/frobt.2023.1108114
- Researchers' reference code: https://github.com/RehabAUmc/modys-video

Dataset files remain under their original terms. This project does not relicense them or the reference repository; cite the dataset and paper when presenting results.
