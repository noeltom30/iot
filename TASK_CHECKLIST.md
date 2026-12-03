# Repository review and React migration

## Teacher-requested study expansion — 3 December 2026

- [x] Inspect the assignment, code and published release for upper-limb scope.
- [x] Implement 60:40, 70:30 and 80:20 participant holdouts with exact split exports.
- [x] Implement eight score regressors plus mean/median baselines.
- [x] Implement grouped K-fold and leave-one-participant-out training-only tuning.
- [x] Add participant/recording/sample overlap checks and train-only preprocessing.
- [x] Add separate SHAP/LIME analysis code for every model and selected-model reports.
- [x] Document MVC feasibility, existing preprocessing, exact input files and limitations.
- [x] Add a plain-text progress report and prerequisite inventory.
- [x] Add numerical safeguard tests; check Python syntax and whitespace.
- [x] Restore/checksum-verify dataset (94 sitting coordinate CSVs).
- [x] Install dependencies and run numerical tests: 31 passed, 3 legacy-artifact skips.
- [x] Execute all 60 model/split/validation comparisons and full held-out SHAP/LIME analyses.
- [x] Review generated findings, audit 2,120 repeated held-out predictions, and finalize reports.
- [ ] Optional: evaluate training-only synthetic augmentation after real-data experiments.

Code, numerical tests, real-data execution and artifact verification are complete.
Results: reports/teacher_study_results.txt. Scope/methods: reports/teacher_requirements_report.txt.
The checklist below records historical work, not verification of this expansion.

## Historical repository review and migration

- [x] Inspect preprocessing, label matching, feature extraction, training, inference, evaluation, tests and reports.
- [x] Check the assignment against the Zenodo dataset and reference paper.
- [x] Identify three model families and distinguish saved report claims from reproduced results.
- [x] Restore public data and reproduce evaluation (primary run and four sensitivity analyses).
- [x] Implement a transparent tracking confidence percentage without claiming calibrated prediction certainty.
- [x] Build React interface served with Bun, backed by the existing Python inference pipeline.
- [x] Preserve participant-held-out study predictions, CSV upload, skeleton playback, arm plots and exports.
- [x] Show real model metrics and evaluation provenance on the website.
- [x] Run automated checks and production build: 27 Python tests and 3 Bun HTTP integration tests passed. Both production and development servers verified over HTTP.
- [x] Deliver detailed findings and startup instructions in README.md and reports/repository_review.md.
- [x] Restore the original Streamlit layout and content in React: dark sidebar, three tabs, wrist-position and tracking plots, CSV summary, evaluation image, all feature importances and the complete experiment table. See reports/react_demo_parity.md.

Verification limit: the browser connector exposed no browsers or tabs, so interactive visual and responsive browser QA could not be performed. Skeleton playback and UI controls are implemented and typechecked but have not been exercised in a live browser.

## Project website expansion — 15 November 2026

- [x] Create a project landing page with original vector artwork, pipeline explorer, live study results, scope and FAQs.
- [x] Add navigation for overview, analysis workspace, research/evidence and the preserved Classic demo.
- [x] Add recording search, timepoint filtering and copied study links.
- [x] Add playback speed, wrist trails and reset controls.
- [x] Add descriptive time-window inspection without changing whole-recording predictions.
- [x] Add side-by-side reference-recording comparison with a same-participant filter.
- [x] Expose all 12 extracted model features using the existing Python feature functions.
- [x] Add in-memory observation notes and safe standalone HTML report download with browser printing.
- [x] Retain all prior charts, evaluation tables, confidence information and CSV/JSON exports.
- [x] Verify the production build, 27 Python tests and 10 Bun tests, including offline landing rendering, window statistics, report escaping and original-demo parity.
- [x] Document routes, reporting, local-link behavior and the browser verification limit in reports/project_website_upgrade.md.
- [x] Refresh Classic demo to a light slate-and-blue theme and replace small page/section navigation with large responsive tiles.
