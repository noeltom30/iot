# Project website implementation update

15 November 2026

## Theme and navigation update

Current appearance: the page is now named **Demo**, uses `#/demo`, and has a dark navy theme with periwinkle and teal accents. The previous white/light appearance has been replaced. Large navigation tiles and readable controls are retained. Existing `#/classic` links remain supported. The light-theme description below records the earlier iteration.

Classic demo now uses a light slate-and-blue theme, white score cards, darker text, and larger recording/playback/download controls. The shared page header is an always-visible navigation tile grid: four columns on wide screens and two on smaller screens, with 16–18 px labels, descriptions, icons, active-page indicators and full-card click targets. Analysis sections also use large grid tiles, retaining their tab semantics and keyboard controls. Responsive styles stack section tiles where space is limited.

This update passed the production build and all 10 existing Bun checks (138 assertions). Browser inventory was available during this pass, but creating the Chrome preview failed with `Cannot read properties of undefined (reading 'timeoutMs')`; visual/browser verification of the new theme remains incomplete. No backend or model changes were made.

## What changed

The local React/Bun application now has a project landing page, an enhanced analysis workspace, a research/evidence page and the preserved Classic demo. Python still performs preprocessing, feature extraction and model inference. No models were retrained or scientifically revalidated by this UI expansion, and no external website deployment was performed.

The visual direction uses a dark forest palette, mint accents, large editorial typography and an original SVG upper-limb illustration. The illustration and decorative traces are explicitly labeled illustrative; they are not synthetic patient results. Actual study counts and MAEs are read from the API. If it is unavailable, the landing page stays readable while numeric results remain unavailable; workspace setup guidance explains the missing service/artifacts.

## Pages and routes

| Route | Purpose |
|---|---|
| `#/` | Project introduction, illustrated movement concept, actual cohort counts, interactive four-stage method, measured model errors, project context, FAQs and links. |
| `#/workspace` | Enhanced recording/CSV analysis with the additions below. |
| `#/workspace?recording=1` | Opens a valid study recording directly. Copied study URLs use the current website origin. |
| `#/evidence` | Original metrics, full evaluation PNG, all feature importance and experiments, side/fold metrics, provenance, sources and limitations. |
| `#/classic` | Previous React recreation of the Streamlit sidebar, score cards and Movement/Evaluation/About tabs. |

Hash routes work with both Vite and the Bun production server without server-side path rewrites. Navigation supports a compact mobile menu. Main-content skip navigation, keyboard-controlled tabs, labeled controls and reduced-motion styling are included.

## New analysis features

**Recording discovery.** The workspace accepts recording-ID or pseudonymous-participant search and a timepoint filter. The current recording stays loaded if the filter excludes it and is labeled as the current selection. Study links select a recording when the recipient has access to the same running application and dataset; a localhost URL does not make it available on someone else’s machine.

**Playback tools.** In addition to Play/Pause and frame scrubbing, the enhanced workspace supports 0.25×, 0.5×, 1× and 2× playback, a recent wrist-position trail, and reset. Original blue/teal arm colors are retained.

**Window inspection.** Two time controls select a descriptive interval from the full-resolution series. The panel shows selected frame count, original tracking coverage, median projected elbow angle, mean valid wrist speed and a selected-measurement chart. Missing observations stay missing. These summaries do not rerun the model and do not change the whole-recording amplitude estimate.

**Recording comparison.** A reference study recording can be selected and optionally limited to the same participant. Current/reference scores, clinician labels where available, tracking coverage, coordinate playback and angle traces appear side by side. The score difference is explicitly current minus reference. Same-participant identity is based on the dataset’s pseudonymous ID; different or unknown identities are labeled accordingly. No treatment-response or clinical-improvement claim is made.

**Features.** The API returns all 12 posture/movement measurements by calling the same `extract_features` and `prepare_arm` functions used by the model. The report view displays values and units, keeping missing values unavailable. Features and scores describe the full recording.

**Reports and notes.** Users can write observation notes and download a self-contained HTML report with scores, clinician labels when available, tracking quality, feature values, source context, research limitations and citations. The report includes a Print / Save as PDF button using the browser’s print function; a PDF is not generated by the server. Notes clear on recording changes and are not saved to a database or local storage. User/source text is HTML-escaped. CSV and JSON exports remain available.

## Implementation map

| File | Responsibility |
|---|---|
| `web/project.tsx` | Landing, hero SVG, method explorer, navigation, routes, evidence page and graceful service states. |
| `web/project.css` | Responsive landing/workspace design and mobile navigation; Classic styling remains separate. |
| `web/main.tsx` | React application entry and style imports. |
| `web/legacy.tsx` | Shared original demo with optional enhanced controls, filtering and additional analysis tabs. |
| `web/charts.tsx` | Full-resolution line charts, selected-window time axes, coordinate skeleton and enhanced playback tools. |
| `web/tools.tsx` | Time-window inspector, comparison, feature/report tab, notes and study-link copying. |
| `web/insights.ts` | Missing-aware window calculations and escaped standalone HTML report generation. |
| `src/api.py` | Adds participant/timepoint comparison metadata and per-arm extracted feature values to existing responses. |
| `public/favicon.svg` | Local project icon. No externally hosted fonts or image resources are required by the new pages. |

The pose-estimation stage remains outside this repository: the project accepts published or uploaded coordinate CSVs. Tracking confidence still describes original landmark coverage, and the model still has no calibrated prediction-confidence percentage or interval. Holding participants out of score-model training does not test DeepLabCut on new videos/cameras.

## Verification

- TypeScript check and Vite production build passed.
- Full Python suite: **27 passed**, including agreement of exposed features with the existing feature-extraction pipeline and continued participant-held-out prediction checks.
- Bun suite: **10 passed**, with **138 assertions**. Checks include safe CSV output, missing-aware window summaries, route validation, offline landing rendering, actual HTTP metrics/inference/image responses, preserved demo controls/tables, enhanced controls, real feature metadata and HTML report escaping.
- Verification ran on a separate local API/web port pair, preserving the user’s running instance.
- Browser inventory returned no browsers. Opening the in-app browser also returned “Browser is not available: iab.” Visual appearance, responsive browser behavior, clipboard access, file-picker interactions and live animation have not been verified interactively. Server-rendered component tests do not replace browser QA.

## Running it

Restart the existing application to load the added Python API fields:

```powershell
cd C:\Users\shrav\Desktop\iot\iot
bun run dev
```

Open http://127.0.0.1:5173 for the landing page. Use Open workspace for the enhanced demo, or Classic demo for the previous interface. Production remains `bun run build` followed by `bun run start` at http://127.0.0.1:3000.
