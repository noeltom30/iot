# Repository review and React migration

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
