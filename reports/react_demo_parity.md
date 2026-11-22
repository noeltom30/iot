# React demo parity with the original Streamlit application

Theme/accessibility update: Classic demo now uses a light slate-and-blue theme with larger controls. Page navigation and analysis sections are selectable tile grids. The earlier dark styling described below is historical; the original workflow, charts, data and downloads remain preserved.

Subsequent website upgrade: this view is now retained under **Classic demo** (`#/classic`). The default route is a project landing page, and the enhanced workspace is available at `#/workspace`. The original information and exports listed below remain accessible. See [the project website upgrade](project_website_upgrade.md).

Updated 15 November 2026. The reference for this pass is the existing `app.py`, including its dark CSS and `src/visualize.py` skeleton view. The default React page now follows that application’s arrangement rather than the previous light dashboard redesign. React and Bun remain the frontend/runtime; the Python model pipeline is unchanged.

## Component and information checklist

| Original Streamlit demo | React implementation |
|---|---|
| Dark navy page, dark recording sidebar and teal accent | Restored in `web/legacy.css` using the original background, sidebar, score-card and accent colors. |
| Arm Motion Lab title, coordinate-analysis eyebrow and introduction | Original wording restored. |
| Sidebar source radio: Study example / Upload coordinates | Restored with the original labels. |
| Sitting recording dropdown | Same eligible study recordings, formatted as Recording 001, etc. |
| DeepLabCut CSV uploader and empty-upload guidance | Restored with CSV selection, file clearing, size limit and parser/quality errors. |
| Sidebar shoulder/elbow/wrist and research scope captions | Restored. |
| Selected recording, timepoint, posture and held-out context | Shown above predictions; exact study uploads retain held-out routing. |
| Two arm score cards, clinician ratings, original tracking coverage and rejection reasons | Present, with the new tracking-confidence percentage retained beside coverage. |
| Movement / Evaluation / About the project tabs | Restored; tabs support keyboard arrow navigation. |
| Animated shoulder/elbow/wrist skeleton | Both arm colors restored to blue/teal with Play/Pause, timeline scrubber and elapsed time. |
| Inspect arm selector | Restored. |
| Projected elbow angle chart | Full-resolution series, degrees and original blue color. |
| Shoulder-relative wrist speed chart | Full-resolution series, shoulder-widths per second and original teal color. |
| Position and tracking coverage expander | Restored with wrist_x/wrist_y series and original_valid frame indicator. |
| Download prediction summary as arm_predictions.csv | Restored. All prediction/quality fields retained; clinician and confidence fields are additional columns. Missing values export as empty cells and comma/quote/newline-containing fields are quoted. |
| Model/MAE/RMSE/participant-balanced MAE/fold SD table | All original columns restored in a sortable table. |
| Original evaluation.png scatter and residual figure | Served directly from the configured results directory through `/api/evaluation.png`, rather than approximated with a new figure. |
| Feature-importance bar chart and interpretation | All features shown, including negative importances. The earlier eight-feature truncation is removed. Full numeric values remain available in additional details. |
| Exploratory feature and confidence comparisons expander | Complete saved experiment table, all models and columns, with the original exploratory-results caveat. |
| About text on scope, normalized ratings and research limitations | Original paragraphs restored. |
| Dataset, paper and researchers’ repository links | All three restored. |
| New React additions | JSON export, explicit confidence explanation, quality details, fold/side metrics and run provenance retained in expandable sections. |

The implementation matches the original application’s content, controls, layout arrangement and dark palette. It is a React rendering, so native widgets and chart details can differ from Streamlit’s built-in components. A pixel-for-pixel visual match has not been verified because the browser connector exposes no browser sessions.

## Files and behavior

- `web/main.tsx`: loads overview/setup state and opens the restored demo.
- `web/legacy.tsx`: sidebar, source selection, scores, tabs, tables, importance chart and downloads.
- `web/charts.tsx`: skeleton playback and time-series charts, including negative wrist positions and gaps in observations.
- `web/export.ts`: CSV escaping, empty missing-value cells and browser download helper.
- `src/api.py`: serves the original PNG and returns all time-series frames. Skeleton payload remains sampled for long recordings; model inference uses all frames.
- `scripts/web.ts`, `vite.config.ts`: support selecting a separate `API_PORT` so verification does not interrupt an already running application.

## Validation

- Python suite: 27 tests passed, including legacy Streamlit integration and API parity checks for wrist fields/full frame counts.
- TypeScript and Vite production build passed.
- Six Bun tests passed: CSV quoting/nulls; actual HTML/metrics; held-out inference and malformed uploads; missing routes; PNG signature/content type; and server-rendered React sections against real overview/analysis data.
- Parity checks verify original control labels, position and coverage charts, CSV download control, every importance feature, every experiment configuration/model/column, and the researchers’ source link.
- Browser inventory returned no available browsers. Interactive playback, file-picker behavior and responsive visual layout have not been browser-tested. Server-rendered markup and HTTP tests do not substitute for those checks.

Restart an existing running demo after updating to load the changed Python API: Ctrl+C, then `bun run dev`, and open http://127.0.0.1:5173.
