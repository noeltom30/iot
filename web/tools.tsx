import { useEffect, useMemo, useState } from 'react';
import { ArrowDownToLine, Copy, FileText, GitCompareArrows, ScanLine } from 'lucide-react';
import { LineChart, Skeleton } from './charts';
import { downloadFile } from './export';
import { analysisReport, summarizeWindow } from './insights';
import { type Analysis, type Overview, type Side, formatScore, request } from './types';

export function WindowInspector({ data, side }: { data: Analysis; side: Side }) {
  const samples = data.series[side];
  const duration = samples.at(-1)?.seconds || 0;
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(duration);
  const [metric, setMetric] = useState<'elbow_angle_degrees' | 'wrist_speed'>('elbow_angle_degrees');
  useEffect(() => { setStart(0); setEnd(duration); }, [data, side, duration]);
  const summary = useMemo(() => summarizeWindow(samples, start, end), [samples, start, end]);
  return <section className="tool-panel window-inspector"><div className="tool-title"><ScanLine size={19}/><div><span className="overline">LOOK CLOSER</span><h3>Inspect a time window</h3></div><button className="quiet" onClick={() => { setStart(0); setEnd(duration); }}>Reset window</button></div>
    <p className="caption">Explore a selected portion of the {side} arm recording. These are descriptive measurements; the predicted score above still uses the entire recording.</p>
    <div className="window-controls"><label>Start <b>{start.toFixed(2)} s</b><input aria-label="Window start time" type="range" min="0" max={duration} step="0.04" value={start} onChange={e => setStart(Math.min(Number(e.target.value), end))}/></label><label>End <b>{end.toFixed(2)} s</b><input aria-label="Window end time" type="range" min="0" max={duration} step="0.04" value={end} onChange={e => setEnd(Math.max(Number(e.target.value), start))}/></label></div>
    <div className="window-stats"><div><b>{summary.frames}</b><span>selected frames</span></div><div><b>{summary.originalCoverage == null ? '—' : `${(summary.originalCoverage * 100).toFixed(1)}%`}</b><span>original coverage</span></div><div><b>{summary.medianAngle == null ? 'Unavailable' : `${summary.medianAngle.toFixed(1)}°`}</b><span>median elbow angle</span></div><div><b>{formatScore(summary.meanSpeed, 3)}</b><span>mean wrist speed · widths/s</span></div></div>
    <label className="field">Window measurement<select value={metric} onChange={e => setMetric(e.target.value as typeof metric)}><option value="elbow_angle_degrees">Projected elbow angle · degrees</option><option value="wrist_speed">Shoulder-relative wrist speed · widths/s</option></select></label>
    <LineChart samples={summary.samples} fields={[{ key: metric, name: metric.replaceAll('_', ' '), color: '#71ead0' }]} label="Selected time-window movement trace"/>
  </section>;
}

export function ShareStudyLink({ video }: { video: number | null }) {
  const [message, setMessage] = useState('');
  const [link, setLink] = useState('');
  useEffect(() => { setMessage(''); setLink(''); }, [video]);
  if (video == null) return null;
  async function copy() {
    const url = `${window.location.origin}${window.location.pathname}#/workspace?recording=${video}`;
    try { await navigator.clipboard.writeText(url); setMessage('Study link copied'); setLink(''); }
    catch { setLink(url); setMessage('Copy the study link below'); }
  }
  return <div className="study-share"><button onClick={() => { void copy(); }}><Copy size={14}/>Copy study link</button>{message && <span role="status">{message}</span>}{link && <input aria-label="Study link" value={link} readOnly onFocus={e => e.target.select()}/>}<small>The recipient needs access to the same running website and dataset.</small></div>;
}

export function FeaturesAndReport({ data }: { data: Analysis | null }) {
  const [notes, setNotes] = useState('');
  const [side, setSide] = useState<Side>('left');
  useEffect(() => setNotes(''), [data]);
  if (!data) return <p className="notice">Select a study recording or upload coordinates to inspect features and create a report.</p>;
  const features = data.features?.[side];
  return <div className="report-grid"><section className="tool-panel"><div className="tool-title"><ScanLine size={20}/><div><span className="overline">MODEL INPUTS</span><h3>Inside the movement signature</h3></div></div><p className="caption">These are the 12 posture and movement features extracted for the full recording. Missing measurements remain unavailable.</p><label className="field">Feature arm<select value={side} onChange={e => setSide(e.target.value as Side)}><option value="left">Left arm</option><option value="right">Right arm</option></select></label>{features ? <dl className="feature-list">{Object.entries(features).map(([name, value]) => <div key={name}><dt>{name.replaceAll('_', ' ')}</dt><dd>{formatScore(value, 4)}<span>{name.startsWith('angle') ? 'degrees' : name.startsWith('speed') || name === 'path_per_valid_second' ? 'widths/s' : 'shoulder widths'}</span></dd></div>)}</dl> : <p className="notice">Feature details are unavailable. Restart the local server to load the updated API.</p>}</section>
    <section className="tool-panel report-panel"><div className="tool-title"><FileText size={20}/><div><span className="overline">TAKE IT WITH YOU</span><h3>A report for your project</h3></div></div><p>Download a standalone HTML report with both arm scores, clinician ratings when available, quality measurements, extracted features, source context, and your notes.</p><label className="field">Observation notes<textarea rows={8} maxLength={4000} placeholder="Add observations for your presentation or project discussion…" value={notes} onChange={e => setNotes(e.target.value)}/></label><p className="caption">Notes stay in this page’s memory and are included only in your downloaded report. Changing the recording clears them.</p><button className="primary-action" onClick={() => downloadFile(analysisReport(data, notes), `arm-motion-report-${data.video_id == null ? 'upload' : String(data.video_id).padStart(3, '0')}.html`, 'text/html;charset=utf-8')}><ArrowDownToLine size={17}/>Download analysis report</button><p className="caption">Open the downloaded HTML file in a browser. Use its Print / Save as PDF button for a printable copy.</p><div className="scope-note">Research demonstration. Tracking confidence describes input quality, not certainty of a correct clinical score.</div><ShareStudyLink video={data.video_id}/></section>
  </div>;
}

export function CompareRecordings({ data, overview }: { data: Analysis | null; overview: Overview }) {
  const [referenceId, setReferenceId] = useState(0);
  const [reference, setReference] = useState<Analysis | null>(null);
  const [side, setSide] = useState<Side>('left');
  const [sameOnly, setSameOnly] = useState(false);
  const [error, setError] = useState('');
  const options = useMemo(() => overview.recordings.filter(row => row.video_id !== data?.video_id && (!sameOnly || row.participant_id === data?.participant_id)), [overview, data, sameOnly]);
  useEffect(() => {
    if (!options.some(row => row.video_id === referenceId)) {
      const same = options.find(row => row.participant_id === data?.participant_id);
      setReferenceId((same || options[0])?.video_id || 0);
    }
  }, [options, referenceId, data?.participant_id]);
  useEffect(() => {
    const controller = new AbortController();
    setReference(null); setError('');
    if (!referenceId || !data) return;
    request<Analysis>(`/api/analyze?video_id=${referenceId}`, { signal: controller.signal }).then(value => {
      if (!controller.signal.aborted) setReference(value);
    }).catch(exc => { if (!controller.signal.aborted) setError(exc.message); });
    return () => controller.abort();
  }, [referenceId, data]);
  if (!data) return <p className="notice">Choose the current recording first, then compare it with another study recording.</p>;
  const current = data.predictions.find(row => row.arm_side === side);
  const other = reference?.predictions.find(row => row.arm_side === side);
  const delta = current?.predicted_score != null && other?.predicted_score != null ? current.predicted_score - other.predicted_score : null;
  return <div className="compare-panel"><div className="section-topline"><div><span className="overline">TWO RECORDINGS, ONE VIEW</span><h2>Compare movement</h2></div><GitCompareArrows size={26}/></div><p className="caption">Explore score differences and movement patterns. A difference between recordings is descriptive and does not establish treatment response or clinical change.</p><div className="comparison-controls"><label className="field">Reference recording<select aria-label="Reference recording" value={referenceId} onChange={e => setReferenceId(Number(e.target.value))}>{!options.length && <option value="0">No matching recordings</option>}{options.map(row => <option key={row.video_id} value={row.video_id}>Recording {String(row.video_id).padStart(3, '0')} · {row.timepoint} · P{row.participant_id}</option>)}</select></label><label className="field">Comparison arm<select value={side} onChange={e => setSide(e.target.value as Side)}><option value="left">Left arm</option><option value="right">Right arm</option></select></label>{data.participant_id != null && <label className="check-label"><input type="checkbox" checked={sameOnly} onChange={e => setSameOnly(e.target.checked)}/>Same participant only</label>}</div>
    {error && <p className="error" role="alert">{error}</p>}{!options.length ? <p className="notice">No other eligible study recording matches this filter.</p> : !reference ? <p className="notice" role="status">Loading reference recording…</p> : <>
    <div className="comparison-context"><span>{data.participant_id != null && data.participant_id === reference.participant_id ? `Same participant · P${data.participant_id}` : 'Different participants or unknown participant identity'}</span><b>Current − reference: {delta == null ? 'Unavailable' : `${delta >= 0 ? '+' : ''}${delta.toFixed(3)}`}</b></div>
    <div className="recording-comparison">{[{ value: data, prediction: current, title: 'Current recording' }, { value: reference, prediction: other, title: 'Reference recording' }].map(({ value, prediction, title }) => <section className="tool-panel" key={title}><span className="overline">{title}</span><h3>{value.video_id == null ? 'Uploaded coordinates' : `Recording ${String(value.video_id).padStart(3, '0')} · ${value.timepoint}`}</h3><div className="compare-score"><b>{formatScore(prediction?.predicted_score)}</b><span>estimated {side} arm amplitude / 1</span></div><p className="caption">Clinician: {formatScore(prediction?.clinician_score)} · Tracking: {prediction?.tracking_confidence_percent.toFixed(1)}%</p><Skeleton data={value}/><h3>Elbow angle · degrees</h3><LineChart samples={value.series[side]} fields={[{ key: 'elbow_angle_degrees', name: 'elbow angle', color: title === 'Current recording' ? '#71ead0' : '#a5bcff' }]} label={`${title} elbow angle`}/><p className="caption">{value.source}</p></section>)}</div></>}
  </div>;
}
