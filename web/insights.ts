import { type Analysis, type Sample } from './types';

export function summarizeWindow(samples: Sample[], start: number, end: number) {
  const selected = samples.filter(row => row.seconds >= start && row.seconds <= end);
  const angles = selected.map(row => row.elbow_angle_degrees).filter((n): n is number => n != null && Number.isFinite(n)).sort((a, b) => a - b);
  const speeds = selected.map(row => row.wrist_speed).filter((n): n is number => n != null && Number.isFinite(n));
  const middle = Math.floor(angles.length / 2);
  return {
    frames: selected.length,
    originalCoverage: selected.length ? selected.reduce((n, row) => n + row.original_valid, 0) / selected.length : null,
    medianAngle: angles.length ? angles.length % 2 ? angles[middle] : (angles[middle - 1] + angles[middle]) / 2 : null,
    meanSpeed: speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : null,
    samples: selected,
  };
}

export const escapeHtml = (value: unknown) => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));

export function analysisReport(data: Analysis, notes: string) {
  const score = (n: number | null) => n == null ? 'Unavailable' : n.toFixed(3);
  const rows = data.predictions.map(p => `<tr><td>${escapeHtml(p.arm_side)}</td><td>${score(p.predicted_score)}</td><td>${score(p.clinician_score)}</td><td>${p.tracking_confidence_percent.toFixed(1)}%</td><td>${p.eligible ? 'Eligible' : escapeHtml(p.quality_reason)}</td></tr>`).join('');
  const features = Object.entries(data.features || {}).map(([side, values]) => `<h3>${escapeHtml(side)} arm</h3><table><thead><tr><th>Measurement</th><th>Value</th></tr></thead><tbody>${Object.entries(values).map(([key, value]) => `<tr><td>${escapeHtml(key)}</td><td>${score(value)}</td></tr>`).join('')}</tbody></table>`).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Arm Motion Lab — Analysis report</title><style>body{font:15px/1.7 system-ui;color:#163b38;max-width:960px;margin:50px auto;padding:25px}h1{font-size:38px;line-height:1.2}h2{margin-top:35px}small{color:#5c7370}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border-bottom:1px solid #d7e4df;text-align:left;padding:12px}th{background:#eaf5ef}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6f4;padding:20px}button{padding:10px 18px;background:#163b38;color:white;border:0;border-radius:5px}@media print{button{display:none}body{margin:0;padding:0}tr{break-inside:avoid}}</style></head><body><small>ARM MOTION LAB / PROJECT ANALYSIS REPORT</small><h1>Upper-limb movement analysis</h1><p>${escapeHtml(data.source)}</p><p>${escapeHtml(data.prediction_notice || (data.held_out ? 'Participant held out from training.' : 'Exploratory inference; participant separation is unverified.'))}</p><small>Model: ${escapeHtml(data.model)} · Generated ${escapeHtml(new Date().toISOString())}</small><h2>Recording summary</h2><table><thead><tr><th>Arm</th><th>Estimated amplitude / 1</th><th>Clinician / 1</th><th>Tracking confidence</th><th>Quality</th></tr></thead><tbody>${rows}</tbody></table><p>Scores describe the full recording. Tracking confidence measures original accepted landmark coverage; it is not prediction certainty. The model has no calibrated confidence interval.</p><h2>Extracted features</h2>${features}<h2>Project notes</h2><pre>${escapeHtml(notes || 'No notes added.')}</pre><h2>Interpretation and sources</h2><p>This research prototype estimates one rater’s proximal-arm dystonia amplitude from published or uploaded 2D coordinates during sitting at rest. It does not diagnose cerebral palsy and is not validated for clinical decisions. Recognized held-out records, known training participants and unverified uploads have different meanings; the source and prediction notice above identify the mode used.</p><p>Dataset: <a href="https://zenodo.org/records/5638470">MODYS-video</a> · Reference: <a href="https://doi.org/10.3389/frobt.2023.1108114">Haberfehlner et al. (2023)</a></p><button onclick="window.print()">Print / Save as PDF</button></body></html>`;
}
