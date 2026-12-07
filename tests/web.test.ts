import { describe, expect, test } from 'bun:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { About, Demo, Evaluation, Movement } from '../web/legacy';
import { predictionsCsv } from '../web/export';
import { analysisReport, escapeHtml, summarizeWindow } from '../web/insights';
import { Landing, ProjectHeader, parseRoute } from '../web/project';
import { FeaturesAndReport } from '../web/tools';
import { type Analysis, type Overview, type Sample, request } from '../web/types';

// Integration checks exercise the built app and its Python proxy, rather than
// a second implementation of frontend behavior. Run while bun start is active.
const base = process.env.LIVE_WEB_URL;
test('local request failures explain localhost, preserve API errors, and keep cancellation silent', async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = Object.assign(async () => { throw new TypeError('NetworkError when attempting to fetch resource.'); }, { preconnect: original.preconnect });
    await expect(request('/api/analyze?video_id=2')).rejects.toThrow('local analysis service on this computer');
    const controller = new AbortController();
    controller.abort();
    globalThis.fetch = Object.assign(async () => { throw new DOMException('Canceled', 'AbortError'); }, { preconnect: original.preconnect });
    await expect(request('/api/overview', { signal: controller.signal })).rejects.toHaveProperty('name', 'AbortError');
    globalThis.fetch = Object.assign(async () => Response.json({ error: 'Saved Demo model is missing' }, { status: 503 }), { preconnect: original.preconnect });
    await expect(request('/api/analyze?video_id=2')).rejects.toThrow('Saved Demo model is missing');
    globalThis.fetch = Object.assign(async () => new Response('Proxy unavailable', { status: 502 }), { preconnect: original.preconnect });
    await expect(request('/api/overview')).rejects.toThrow('unreadable response (HTTP 502)');
  } finally {
    globalThis.fetch = original;
  }
});
test('window summaries use selected original frames and retain missing observations', () => {
  const samples: Sample[] = [
    { seconds: 0, elbow_angle_degrees: 20, wrist_speed: null, original_valid: 1, wrist_x: 0, wrist_y: 0 },
    { seconds: .04, elbow_angle_degrees: 40, wrist_speed: 2, original_valid: 0, wrist_x: 1, wrist_y: 1 },
    { seconds: .08, elbow_angle_degrees: null, wrist_speed: null, original_valid: 0, wrist_x: null, wrist_y: null },
    { seconds: .12, elbow_angle_degrees: 80, wrist_speed: 6, original_valid: 1, wrist_x: 2, wrist_y: 2 },
  ];
  const summary = summarizeWindow(samples, .04, .12);
  expect(summary.frames).toBe(3);
  expect(summary.originalCoverage).toBeCloseTo(1 / 3);
  expect(summary.medianAngle).toBe(60);
  expect(summary.meanSpeed).toBe(4);
  expect(summary.samples[1].elbow_angle_degrees).toBeNull();
  expect(summarizeWindow(samples, 1, 2).medianAngle).toBeNull();
  expect(samples).toHaveLength(4);
});
test('routing restores one Demo page with recording and upload links', () => {
  expect(parseRoute('#/demo?recording=12')).toMatchObject({ page: 'demo', recording: 12, source: 'study' });
  expect(parseRoute('#/demo?source=upload').source).toBe('upload');
  for (const value of ['0', '-1', '1.5', 'abc', '']) expect(parseRoute(`#/demo?recording=${value}`).recording).toBeUndefined();
  expect(parseRoute('#/evidence').page).toBe('evidence');
  expect(parseRoute('#/evidence?recording=12').page).toBe('evidence');
  for (const hash of ['', '#/', '#/workspace', '#/workspace?recording=12', '#/classic']) {
    expect(parseRoute(hash).page).toBe('home');
  }
  const header = renderToStaticMarkup(createElement(ProjectHeader, { page: 'home' }));
  expect(header).toContain('Project overview');
  expect(header).toContain('href="#/demo"');
  expect(header).toContain('Arm playback &amp; test a record');
  expect(header).toContain('Research &amp; evidence');
  for (const href of ['#/workspace', '#/classic']) expect(header).not.toContain(href);
});
test('landing page works without study artifacts and explains the actual project scope', () => {
  const page = renderToStaticMarkup(createElement(Landing, { overview: null }));
  for (const text of ['Making', 'measurable.', 'Explore the research', 'Can I test my own record?', 'Illustrative pose', 'Saved model metrics will appear here']) expect(page).toContain(text);
  for (const href of ['#/workspace', '#/demo', '#/classic']) expect(page).not.toContain(href);
  expect(page).not.toContain('undefined');
  expect(page).not.toContain('NaN');
  expect(escapeHtml('<script>"unsafe" & test</script>')).toBe('&lt;script&gt;&quot;unsafe&quot; &amp; test&lt;/script&gt;');
});
test('CSV summary preserves missing values and quotes multiline quality reasons', () => {
  const csv = predictionsCsv([{ arm_side: 'left', predicted_score: null, quality_reason: 'missing, "wrist"\nframe' }, { arm_side: 'right', predicted_score: .5, quality_reason: '' }]);
  expect(csv).toBe('arm_side,predicted_score,quality_reason\r\nleft,,"missing, ""wrist""\nframe"\r\nright,0.5,\r\n');
});
test('completed study views show held-out comparisons and SHAP/LIME without legacy inference claims', () => {
  const metric = { model: 'ridge', mae: .1417, rmse: .1917, r2: .5739, cv_mae: .1655, participant_balanced_mae: .132, samples: 23, participants: 7, selected_by_cv: true };
  const comparison = { ...metric, split: '80_20', validation: 'group_kfold' };
  const overview: Overview = {
    metrics: [metric], fold_metrics: [], side_metrics: [], importance: [], experiments: [], recordings: [],
    audit: { eligible_arm_samples: 120, eligible_recordings: 65, eligible_participants: 34, coordinate_files: 94, quality_exclusions: {} },
    final_model: 'ridge', artifact_count: 60, outer_folds: 5, inner_folds: 5,
    versions: {}, config_sha256: 'fixture', features: ['angle_median'], evaluation_available: true,
    study: {
      name: 'fixture', primary_split: '80_20', primary_validation: 'group_kfold', selected_model: 'ridge',
      selected_parameters: { model__alpha: 10 }, comparison: [comparison], selected_models: [comparison],
      splits: [{ split: '80_20', train_participants: 27, test_participants: 7, train_arms: 97, test_arms: 23 }],
      explanations: [{ split: '80_20', validation: 'group_kfold', model: 'ridge', shap_top_features: 'angle_median', lime_top_features: 'angle_median', lime_mean_local_r2: .953, explained_samples: 23, all_test_samples_explained: true }],
      shap_importance: [{ feature: 'angle_median', mean_absolute_shap: .12 }],
      lime_importance: [{ feature: 'angle_median', mean_absolute_local_weight: .11 }],
      reports: { 'teacher-study.pdf': '/api/reports/teacher-study.pdf' },
    },
  };
  const evidence = renderToStaticMarkup(createElement(Evaluation, { overview }));
  for (const text of ['0.141700', 'Primary experiment', 'SHAP', 'LIME', '0.120000', '0.110000', '/api/reports/teacher-study.pdf']) expect(evidence).toContain(text);
  for (const text of ['five participant-grouped outer folds', 'Increase in MAE after shuffling', 'Final inference model:', 'Run training to generate']) expect(evidence).not.toContain(text);
  const landing = renderToStaticMarkup(createElement(Landing, { overview }));
  expect(landing).toContain('Ridge regression');
  expect(landing).toContain('Selected using training-only CV');
  expect(landing).not.toContain('Preconfigured inference model');
  expect(landing).not.toContain('Random Forest remains the inference model');
  expect(landing).not.toContain('undefined');
  const heldOut = { video_id: 2, participant_id: 2, timepoint: 'T0' };
  const demoOverview: Overview = { ...overview,
    recordings: [{ video_id: 1, participant_id: 1, timepoint: 'T0' }, heldOut],
    demo: { available: true, model: 'ridge', recordings: [heldOut] },
  };
  const studyDemo = renderToStaticMarkup(createElement(Demo, { overview: demoOverview, enhanced: true }));
  expect(studyDemo).toContain('Recording 002');
  expect(studyDemo).not.toContain('Recording 001');
  const upload = renderToStaticMarkup(createElement(Demo, { overview: demoOverview, enhanced: true, initialSource: 'upload' }));
  for (const text of ['type="file"', 'Test record', 'Known study participant ID', '/api/demo/sample.csv', 'not added to training']) expect(upload).toContain(text);
  const analysis: Analysis = {
    source: 'Test record', held_out: false, evaluation_status: 'known_training_participant',
    prediction_notice: 'Scores withheld: <script>unsafe</script>',
    video_id: 1, model: 'ridge', confidence_cutoff: .8, participant_id: 1, timepoint: 'T0',
    features: { left: { angle_median: 90 }, right: { angle_median: 90 } },
    predictions: [], fps: 25,
    skeleton: { left: [[[0,0],[1,1],[2,0]]], right: [[[3,0],[4,1],[5,0]]] },
    series: { left: [{ seconds: 0, elbow_angle_degrees: 90, wrist_speed: null, wrist_x: 0, wrist_y: 0, original_valid: 1 }], right: [] },
  };
  const movement = renderToStaticMarkup(createElement(Movement, { data: analysis, side: 'left', setSide() {}, enhanced: true }));
  for (const text of ['Animated shoulder, elbow, and wrist coordinates', 'Play', 'Playback speed', 'Show wrist trails', 'Reset playback', 'Movement frame']) expect(movement).toContain(text);
  const report = analysisReport(analysis, '');
  expect(report).toContain('Scores withheld: &lt;script&gt;unsafe&lt;/script&gt;');
  expect(report).not.toContain('<script>unsafe</script>');
});
describe.skipIf(!base)('Bun production server', () => {
  test('serves the React entry and real evaluation metrics', async () => {
    const page = await fetch(base!);
    expect(page.status).toBe(200);
    expect(await page.text()).toContain('Arm Motion Lab');
    const response = await fetch(`${base}/api/overview`);
    expect(response.status).toBe(200);
    const data = await response.json();
    expect(data.metrics).toHaveLength(data.study ? 10 : 3);
    expect(data.audit.eligible_participants).toBe(34);
    expect(data.artifact_count).toBe(data.study ? 60 : 16);
  });
  test('serves completed study evidence or legacy inference as available', async () => {
    const overview = await (await fetch(`${base}/api/overview`)).json();
    if (overview.study) {
      const status = await (await fetch(`${base}/api/status`)).json();
      expect(status.ready).toBe(true);
      expect(overview.study.comparison).toHaveLength(60);
      expect(overview.study.explanations).toHaveLength(60);
      expect(overview.study.shap_importance).toHaveLength(12);
      expect(overview.study.lime_importance).toHaveLength(12);
      const pdf = await fetch(`${base}${overview.study.reports['teacher-study.pdf']}`);
      expect(pdf.status).toBe(200);
      expect(pdf.headers.get('Content-Type')).toBe('application/pdf');
      expect(new TextDecoder().decode((await pdf.arrayBuffer()).slice(0, 4))).toBe('%PDF');
      expect((await fetch(`${base}/api/reports/unknown`)).status).toBe(404);
      return;
    }
    const response = await fetch(`${base}/api/analyze?video_id=${overview.recordings[0].video_id}`);
    expect(response.status).toBe(200);
    const analysis = await response.json();
    expect(analysis.held_out).toBe(true);
    expect(analysis.predictions).toHaveLength(2);
    expect(analysis.predictions[0].tracking_confidence_percent).toBeGreaterThanOrEqual(0);
    const invalid = await fetch(`${base}/api/analyze`, { method: 'POST', body: 'invalid,csv' });
    expect(invalid.status).toBe(400);
    expect((await invalid.json()).error).toBeTruthy();
  });
  test('returns 404 for unknown routes', async () => {
    expect((await fetch(`${base}/missing.js`)).status).toBe(404);
    expect((await fetch(`${base}/api/missing`)).status).toBe(404);
  });
  test('serves the available evaluation image through Bun with PNG bytes', async () => {
    const response = await fetch(`${base}/api/evaluation.png`);
    expect(response.status).toBe(200);
    expect(response.headers.get('Content-Type')).toBe('image/png');
    expect([...new Uint8Array(await response.arrayBuffer()).slice(0, 8)]).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
  });
  test('restored React sections contain the legacy controls, complete results and downloads', async () => {
    const overview = await (await fetch(`${base}/api/overview`)).json();
    if (overview.study) {
      const evaluation = renderToStaticMarkup(createElement(Evaluation, { overview }));
      for (const text of ['All 60 comparisons', 'Primary experiment', 'SHAP', 'LIME', 'Download PDF report']) expect(evaluation).toContain(text);
      expect(evaluation).not.toContain('five participant-grouped outer folds');
      for (const row of overview.study.comparison) expect(evaluation).toContain(row.model);
      expect(renderToStaticMarkup(createElement(About))).toContain('https://github.com/RehabAUmc/modys-video');
      return;
    }
    const analysis = await (await fetch(`${base}/api/analyze?video_id=${overview.recordings[0].video_id}`)).json();
    const demo = renderToStaticMarkup(createElement(Demo, { overview }));
    for (const label of ['Recording', 'Study example', 'Upload individual record', 'Sitting recording', 'Movement', 'Evaluation', 'About the project']) expect(demo).toContain(label);
    const movement = renderToStaticMarkup(createElement(Movement, { data: analysis, side: 'left', setSide() {} }));
    for (const label of ['Position and tracking coverage', 'wrist_x', 'wrist_y', 'original_valid', 'Download prediction summary', 'Projected elbow angle', 'Inspect arm', 'Play']) expect(movement).toContain(label);
    const evaluation = renderToStaticMarkup(createElement(Evaluation, { overview }));
    expect(evaluation).toContain('/api/evaluation.png');
    // No eight-feature truncation, no baseline filtering or experiment-column omissions.
    for (const row of overview.importance) expect(evaluation).toContain(row.feature);
    for (const row of overview.experiments) {
      expect(evaluation).toContain(row.experiment);
      expect(evaluation).toContain(row.model);
    }
    for (const key of Object.keys(overview.experiments[0])) expect(evaluation).toContain(key);
    expect(renderToStaticMarkup(createElement(About))).toContain('https://github.com/RehabAUmc/modys-video');
    expect(analysis.series.left).toHaveLength(analysis.predictions[0].n_frames);
    expect(analysis.series.left[0]).toHaveProperty('wrist_x');
    expect(analysis.series.left[0]).toHaveProperty('wrist_y');
  });
  test('project pages and tools use real features, grouped metadata and safe report content', async () => {
    const overview = await (await fetch(`${base}/api/overview`)).json();
    if (overview.study) {
      const landing = renderToStaticMarkup(createElement(Landing, { overview }));
      for (const row of overview.metrics) expect(landing).toContain(row.mae.toFixed(4));
      expect(landing).toContain('Selected using training-only CV');
      expect(landing).not.toContain('Preconfigured inference model');
      expect(landing).not.toContain('Random Forest remains the inference model');
      expect(landing).not.toContain('undefined');
      return;
    }
    const recording = overview.recordings[0];
    expect(recording.participant_id).toBeNumber();
    const analysis = await (await fetch(`${base}/api/analyze?video_id=${recording.video_id}`)).json();
    expect(analysis.participant_id).toBe(recording.participant_id);
    expect(Object.keys(analysis.features.left)).toHaveLength(12);
    const enhanced = renderToStaticMarkup(createElement(Demo, { overview, enhanced: true, initialVideo: recording.video_id }));
    for (const text of ['Find a recording', 'Timepoint', 'Compare recordings', 'Features &amp; report', 'Copy study link']) expect(enhanced).toContain(text);
    const movement = renderToStaticMarkup(createElement(Movement, { data: analysis, side: 'left', setSide() {}, enhanced: true }));
    for (const text of ['Playback speed', 'Show wrist trails', 'Window start time', 'Inspect a time window']) expect(movement).toContain(text);
    const features = renderToStaticMarkup(createElement(FeaturesAndReport, { data: analysis }));
    for (const text of ['Download analysis report', 'Observation notes', 'angle median', 'speed median']) expect(features).toContain(text);
    const landing = renderToStaticMarkup(createElement(Landing, { overview }));
    for (const row of overview.metrics) expect(landing).toContain(row.mae.toFixed(4));
    const report = analysisReport({ ...analysis, source: '<img src=x onerror=alert(1)>' }, '<script>alert(1)</script>');
    expect(report).not.toContain('<script>alert(1)</script>');
    expect(report).not.toContain('<img src=x');
    expect(report).toContain('&lt;script&gt;alert(1)&lt;/script&gt;');
    expect(report).toContain('Print / Save as PDF');
    for (const feature of overview.features) expect(report).toContain(feature);
  });
});
