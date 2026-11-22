# Repository review and React migration

Reviewed and reproduced on 14 November 2026.

Website expansion, 15 November 2026: a project landing page and enhanced workspace now complement the Classic demo. Added time-window inspection, playback controls/trails, recording comparison, extracted feature readouts, study links and HTML report export. See [the website implementation update](project_website_upgrade.md). The latest checks passed 27 Python tests and 10 Bun tests; the model families and reported training metrics are unchanged.

Update, 15 November 2026: the default React interface now restores the original Streamlit dark layout, recording sidebar and Movement/Evaluation/About tabs. Missing position/coverage charts, CSV export, original evaluation image and complete importance/experiment displays have been restored. See [the full parity checklist](react_demo_parity.md). The verification counts below describe the initial migration; the parity pass retains 27 passing Python tests and expands the Bun suite to six passing tests. Visual browser QA remains unavailable.

## Outcome

The repository implements a coherent **coordinate-to-arm-score regression pipeline** for sitting at rest. Three model families are implemented. Their primary results were reproduced from the public dataset, rather than copied from the earlier report. A React dashboard now runs through Bun and calls the same Python preprocessing and inference code. Streamlit remains available as legacy code but is not required by the new website runtime.

The delivered app includes tracking confidence, study examples, coordinate uploads, left/right scores, skeleton playback and scrubbing, elbow-angle and wrist-speed plots, JSON analysis export, model comparisons, side-specific error, feature importance, sensitivity analyses and provenance. No external website deployment was performed.

## Assignment and paper alignment

The proposed sensing chain is camera/video → DeepLabCut → 2D coordinates → movement features → clinical score regression. The repository implements the part **after the original researchers generated the coordinates**. New video capture, DeepLabCut training/inference, and direct video uploads are absent. A CSV skeleton animation is a reconstruction of coordinates, not a new pose-estimation result.

The [Zenodo release](https://zenodo.org/records/5638470) provides sitting and lying coordinate archives, clinical scores, documentation and stick-figure movies. The [reference article](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1108114/full) describes 2D pose extraction and Random Forest score regression. This repository focuses on rater 1, proximal upper-arm amplitude during sitting at rest. It does not assess the full DIS, train a healthy-versus-CP classifier, or cover all raters and postures.

The paper includes children and young adults aged 8–23. Avoid describing the actual study population as exclusively children. The current feature definitions and validation protocol differ from the paper; the local MAEs are not evidence of outperforming the published method. The authors refined tracking using manually labeled frames from the study videos. Holding participants out of the score regressor does not measure pose extraction on unseen participants or cameras.

## What is in the code

| File or directory | Responsibility and review result |
|---|---|
| `scripts/download_data.py` | Downloads only sitting coordinates, scoring workbook and documentation. Published MD5 checksums are checked. ZIP paths are validated before extraction. Successfully rerun. |
| `src/load_data.py` | Parses three-row DLC headers, validates required arm landmarks and ordered integer frames, preserves absent frames, checks score range/maxima and normalized-score agreement. Duplicate/conflicting joins fail explicitly. Missing/999 labels are not converted to zero. |
| `src/preprocess.py` | Likelihood masking, bounded internal interpolation, segment-wise smoothing, shoulder-relative normalization, valid-frame and adjacent-pair gates. Right side uses suffix 1 and left side suffix 2. |
| `src/features.py` | Eight posture/position features and four speed/path features. Derivatives do not connect across invalid adjacent frames. Degenerate elbow geometry is rejected before scoring. |
| `src/train.py` | Mean baseline, Ridge and Random Forest; nested participant-grouped evaluation; train-only imputation/scaling; separately saved fold and final models; sensitivity runs and provenance. |
| `src/evaluate.py` | Overall, fold, side and participant-balanced errors; saved out-of-fold predictions and diagnostic figures. |
| `src/predict.py` | Reuses artifact configuration and feature order; checks eligibility; bounds scores to 0–1. Now includes explicitly defined tracking confidence. |
| `src/confidence.py` | New observable input-coverage indicator. Prediction-confidence percentage remains null. |
| `src/api.py` | New local JSON API with strict JSON null handling, limited raw CSV upload, study SHA-256 matching and participant-held-out routing. Loads only trusted local model bundles. |
| `scripts/web.ts` | Bun supervisor for the Python API plus Vite in development, or Bun static serving and API proxy in production. Checks occupied API port and stops child processes on exit. |
| `web/` | New React/TypeScript responsive dashboard, movement visualization, controls, model comparison and methods/provenance pages. |
| `app.py`, `src/visualize.py` | Earlier Streamlit app and HTML skeleton visualization, retained for compatibility. New React interface does not render arbitrary uploaded HTML or use this iframe. |
| `tests/` | Original preprocessing, coordinate, label, training and Streamlit coverage, plus new API/confidence and Bun integration checks. |
| `notebooks/`, `scripts/create_notebook.py` | Optional walkthrough/notebook generation; not required to run the website. |
| `reports/`, `scripts/build_report.py` | Earlier report artifacts and generators. Existing PDF/HTML are historical and were not regenerated by this migration. This review documents the current work. |
| `config.yaml` | Explicit preprocessing, grouping, tuning, seed, output paths and preconfigured final Random Forest family. |
| `requirements-web.lock.txt`, `bun.lock` | Dependency snapshots for this reproduced Python environment and React frontend. Original Python lock retained separately. |

## How many models?

**Three algorithm families:**

1. `dummy`: training-set mean via `DummyRegressor`.
2. `ridge`: Ridge regression, with feature scaling and inner tuning of alpha.
3. `random_forest`: 200-tree Random Forest, with inner tuning of depth and minimum leaf size.

DeepLabCut/ResNet is the upstream pose estimator used by the dataset authors; it is not a fourth trained score model in this repository. Left and right arms are samples for the same model family, rather than separate model families.

Before restoration, this checkout contained **no model artifacts, raw data or results directory**, despite the earlier README describing them as present. After `src.train --experiments`, there are **56 saved joblib bundles**:

- 15 primary outer-fold models: three families × five folds.
- One final all-data Random Forest inference model.
- 40 sensitivity models: four experiments × two families (baseline/forest) × five folds.

These are fitted instances/configurations, not 56 different algorithms. The website reports the 16 primary artifacts separately from sensitivity artifacts.

## Reproduced cohort and model performance

94 sitting coordinate files → 66 selected-rater recordings → 132 candidate arm rows → 131 labeled rows → **120 eligible arms, 65 recordings, 34 participants**. There are 59 eligible left arms and 61 right arms. Eleven labeled arms fail tracking quality; one additional arm is missing its label. Twenty-eight coordinate recordings have no selected-rater row and are outside the experiment.

Five outer folds keep each participant’s arms and timepoints together. Up to three inner participant folds tune the model inside each outer training set. All-data final inference is distinct from held-out evaluation.

| Model | MAE ↓ | RMSE ↓ | Participant-balanced MAE ↓ | Fold MAE SD | MAE reduction vs baseline |
|---|---:|---:|---:|---:|---:|
| Ridge | **0.162617** | **0.218842** | **0.161238** | 0.036596 | 29.8% |
| Random Forest | 0.176424 | 0.222068 | 0.172246 | 0.035352 | 23.8% |
| Mean baseline | 0.231499 | 0.290980 | 0.229335 | 0.039797 | — |

| Model | Left MAE | Right MAE |
|---|---:|---:|
| Ridge | 0.149690 | 0.175121 |
| Random Forest | 0.168341 | 0.184242 |
| Mean baseline | 0.219990 | 0.242630 |

MAE is error on the normalized 0–1 amplitude scale. It is not classification accuracy. Multiplying an error reduction or `1 − MAE` by 100 does not produce diagnostic accuracy. Fold SD is not a confidence interval.

Ridge has the lowest observed primary error. There is no independent significance test or external validation showing it is reliably better. Random Forest remains the preconfigured final model; switching families based on these outer results would make the selection exploratory.

Sensitivity experiments, each on 120 common samples, reproduce the earlier report:

| Random Forest experiment | MAE |
|---|---:|
| Posture only | 0.166233 |
| Posture + speed | 0.176424 |
| Pixel distances | 0.151842 |
| Likelihood cutoff 0.7 | 0.174396 |

These are exploratory configurations. Lower pixel-unit error in this dataset does not establish generalization across cameras or image scales. Full current evidence is in `results/metrics.csv`, `side_metrics.csv`, `fold_metrics.csv`, `oof_predictions.csv`, `experiments.csv`, and `provenance.json`.

## Confidence on the website

Implemented per arm:

`tracking confidence (%) = 100 × original accepted arm frames / all frame rows`

An accepted original arm frame has finite shoulder, elbow and wrist coordinates, with all three DLC likelihoods strictly above 0.8 and at most 1. Interpolated frames do not increase confidence. Missing frame rows reduce it. This is an interpretable tracking coverage percentage; it is not the mean likelihood or a probability of a correct clinical score.

The app also shows processed coverage, duration, valid adjacent pairs and normalization scale, and blocks scores when existing eligibility/geometry checks fail. High coverage alone cannot guarantee correct tracking or sufficient geometry. A score of 0.75 remains a normalized amplitude estimate, not a 75% disease probability. `prediction_confidence_percent` is deliberately null.

For calibrated prediction uncertainty, a defensible next experiment is participant-level split-conformal regression: reserve entire participants for calibration, train/tune on disjoint participants, calibrate residuals with a clearly specified arm-versus-participant coverage target, and test interval coverage/width on additional untouched participants. Reserving groups will reduce this already small training cohort. Reusing all outer residuals with the final all-data model and calling the resulting band “validated 95% confidence” would not provide that guarantee. Random Forest tree dispersion also does not automatically provide a calibrated clinical interval. No such calibration claim was added.

## Findings addressed and remaining limitations

| Finding | Treatment |
|---|---|
| Missing data/models despite README claims | Public files restored, checksums verified, all primary and sensitivity models retrained. |
| Streamlit-only frontend | React/TypeScript frontend, Bun launch/build/production commands, same Python inference pipeline. |
| No website model comparison or confidence | Added measured comparison, provenance and tracking confidence with definitions. |
| Legacy exact-upload routing could index a nonexistent eligible fold for a known excluded recording | New API resolves the participant’s fold using their other eligible recordings and refuses inference when no held-out model exists. |
| Study/all-data distinction | Preserved and tested. Exact study uploads use held-out models; other uploads use final inference. Modified study files cannot reliably be identified. |
| Uncalibrated score uncertainty | Clearly disclosed beside tracking percentages and in methods; no invented confidence probability. |
| No camera/video/DLC stage | Explicitly documented. Requires separate implementation and new-video validation if required by the assignment. |
| Small single-source cohort and rater-specific targets | Remain scientific limitations. More independent participants, camera validation and rater analysis are needed. |
| Ordinal clinical labels modeled continuously | Remains a modeling assumption; scores are bounded to 0–1. |
| Reproducibility environment differences | Reproduced errors match prior values; recorded native Python 3.12 environment and fresh locks. Original reports/lock retained as historical artifacts. |
| Visual browser access unavailable | Browser inventory returned no available sessions. Build, API and HTTP integration checks passed; interactive rendering, layout and responsive browser QA remain unverified. |

## Validation and startup

- Dataset downloader: all four published checksums verified.
- Full primary training and four sensitivity runs completed; errors match earlier reported values.
- Python suite: **27 passed**, including original Streamlit integration and five new API/confidence tests.
- React TypeScript check and Vite production build: passed.
- Built Bun server: **3 HTTP integration tests passed**, checking HTML, real metrics, inference proxy, malformed CSV rejection and missing routes.
- Bun/Vite development launch verified separately, including the served React module and proxied overview endpoint. This managed environment required execution outside the sandbox for Vite dependency resolution/build; ordinary local startup does not require that tool-specific approval workflow.
- Study and exact-upload predictions agree with saved held-out OOF values in API tests. Novel uploads use final inference; bad tracking produces null scores.
- Visual/browser QA was not possible with the available connector.

From the repository directory, `bun run dev` starts the development UI at `http://127.0.0.1:5173`. For production, `bun run build` followed by `bun run start` serves `http://127.0.0.1:3000`. Python runs locally on port 8000; Bun starts it automatically. `.venv-win` is selected on this Windows checkout. `README.md` provides environment setup and test commands.
