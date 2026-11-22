import { describe, expect, test } from 'bun:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { About, Demo, Evaluation, Movement } from '../web/legacy';
import { predictionsCsv } from '../web/export';
import { analysisReport, escapeHtml, summarizeWindow } from '../web/insights';
import { Landing, parseRoute } from '../web/project';
import { FeaturesAndReport } from '../web/tools';
import { type Sample } from '../web/types';

// Integration checks exercise the built app and its Python proxy, rather than
// a second implementation of frontend behavior. Run while bun start is active.
const base = process.env.LIVE_WEB_URL;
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
test('study-link routing validates recording identifiers', () => {
  expect(parseRoute('#/workspace?recording=12')).toEqual({ page: 'workspace', recording: 12 });
  for (const value of ['0', '-1', '1.5', 'abc', 'Infinity', '']) expect(parseRoute(`#/workspace?recording=${value}`).recording).toBeUndefined();
  expect(parseRoute('#/classic').page).toBe('classic');
  expect(parseRoute('#/evidence').page).toBe('evidence');
  expect(parseRoute('').page).toBe('home');
});
test('landing page works without study artifacts and explains the actual project scope', () => {
  const page = renderToStaticMarkup(createElement(Landing, { overview: null }));
  for (const text of ['Making', 'measurable.', 'Explore the workspace', 'Can I upload a video?', 'Demo', 'Illustrative pose', 'Saved model metrics will appear here']) expect(page).toContain(text);
  expect(page).not.toContain('undefined');
  expect(page).not.toContain('NaN');
  expect(escapeHtml('<script>"unsafe" & test</script>')).toBe('&lt;script&gt;&quot;unsafe&quot; &amp; test&lt;/script&gt;');
});
test('CSV summary preserves missing values and quotes multiline quality reasons', () => {
  const csv = predictionsCsv([{ arm_side: 'left', predicted_score: null, quality_reason: 'missing, "wrist"\nframe' }, { arm_side: 'right', predicted_score: .5, quality_reason: '' }]);
  expect(csv).toBe('arm_side,predicted_score,quality_reason\r\nleft,,"missing, ""wrist""\nframe"\r\nright,0.5,\r\n');
});
describe.skipIf(!base)('Bun production server', () => {
  test('serves the React entry and real evaluation metrics', async () => {
    const page = await fetch(base!);
    expect(page.status).toBe(200);
    expect(await page.text()).toContain('Arm Motion Lab');
    const response = await fetch(`${base}/api/overview`);
    expect(response.status).toBe(200);
    const data = await response.json();
    expect(data.metrics).toHaveLength(3);
    expect(data.audit.eligible_participants).toBe(34);
    expect(data.artifact_count).toBe(16);
  });
  test('proxies study inference and rejects malformed uploads', async () => {
    const overview = await (await fetch(`${base}/api/overview`)).json();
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
  test('serves the original evaluation image through Bun with PNG bytes', async () => {
    const response = await fetch(`${base}/api/evaluation.png`);
    expect(response.status).toBe(200);
    expect(response.headers.get('Content-Type')).toBe('image/png');
    expect([...new Uint8Array(await response.arrayBuffer()).slice(0, 8)]).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
  });
  test('restored React sections contain the legacy controls, complete results and downloads', async () => {
    const overview = await (await fetch(`${base}/api/overview`)).json();
    const analysis = await (await fetch(`${base}/api/analyze?video_id=${overview.recordings[0].video_id}`)).json();
    const demo = renderToStaticMarkup(createElement(Demo, { overview }));
    for (const label of ['Recording', 'Study example', 'Upload coordinates', 'Sitting recording', 'Movement', 'Evaluation', 'About the project']) expect(demo).toContain(label);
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
