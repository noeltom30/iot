import { useEffect, useMemo, useState } from 'react';
import { type Analysis, type Point, type Sample, type Side } from './types';

type Field = Exclude<keyof Sample, 'seconds'>;
export function LineChart({ samples, fields, label, binary = false }: {
  samples: Sample[]; fields: { key: Field; name: string; color: string }[]; label: string; binary?: boolean;
}) {
  const values = samples.flatMap(row => fields.map(field => row[field.key])).filter((v): v is number => v != null && Number.isFinite(v));
  if (!values.length) return <p className="notice">No valid observations for this measurement.</p>;
  let low = binary ? 0 : values.reduce((a, b) => Math.min(a, b), 0);
  let high = binary ? 1 : values.reduce((a, b) => Math.max(a, b), -Infinity);
  if (low === high) { low -= .5; high += .5; }
  else if (!binary) { const pad = (high - low) * .06; low -= pad; high += pad; }
  const first = samples[0]?.seconds || 0;
  const last = samples.at(-1)?.seconds ?? 1;
  const span = Math.max(last - first, .04);
  const y = (v: number) => 215 - (v - low) / (high - low) * 190;
  const pathFor = (key: Field) => {
    let path = '', gap = true;
    samples.forEach(row => {
      const v = row[key];
      if (v == null || !Number.isFinite(v)) { gap = true; return; }
      path += `${gap ? 'M' : 'L'}${(62 + (row.seconds - first) / span * 810).toFixed(2)},${y(v).toFixed(2)} `;
      gap = false;
    });
    return path;
  };
  return <div className="chart"><svg viewBox="0 0 900 255" role="img" aria-label={label}>
    {[0, .25, .5, .75, 1].map(t => <g key={t}><line x1="62" x2="872" y1={215 - t * 190} y2={215 - t * 190} className="grid-line"/><text x="52" y={219 - t * 190} textAnchor="end">{(low + t * (high - low)).toFixed(binary ? 2 : 1)}</text></g>)}
    {fields.map(field => <path key={field.key} d={pathFor(field.key)} stroke={field.color} strokeWidth="1.7" fill="none"/>)}
    {[0, .25, .5, .75, 1].map(t => <text key={t} x={62 + t * 810} y="239" textAnchor="middle">{(first + (last - first) * t).toFixed(1)}</text>)}
    <text x="467" y="253" textAnchor="middle">seconds</text>
  </svg><div className="chart-legend">{fields.map(field => <span key={field.key}><i style={{ background: field.color }}/>{field.name}</span>)}</div></div>;
}

export function Skeleton({ data, advanced = false }: { data: Analysis; advanced?: boolean }) {
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [trails, setTrails] = useState(false);
  const count = data.skeleton.left.length;
  useEffect(() => { setFrame(0); setPlaying(false); }, [data]);
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => setFrame(f => (f + 1) % count), 1000 / (data.fps * rate));
    return () => clearInterval(timer);
  }, [playing, count, data.fps, rate]);
  const bounds = useMemo(() => {
    const points = [...data.skeleton.left.flat(), ...data.skeleton.right.flat()].filter(p => p[0] != null && p[1] != null) as [number, number][];
    if (!points.length) return null;
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const lowX = Math.min(...xs), highX = Math.max(...xs), lowY = Math.min(...ys), highY = Math.max(...ys);
    return { x: (lowX + highX) / 2, y: (lowY + highY) / 2, scale: Math.min(780 / Math.max(1, highX - lowX), 290 / Math.max(1, highY - lowY)) };
  }, [data]);
  const valid = (p: Point | undefined): p is [number, number] => !!p && p[0] != null && p[1] != null;
  const xy = (p: [number, number]) => [450 + (p[0] - bounds!.x) * bounds!.scale, 195 + (p[1] - bounds!.y) * bounds!.scale];
  return <div className="skeleton"><svg viewBox="0 0 900 390" role="img" aria-label="Animated shoulder, elbow, and wrist coordinates">
    {bounds ? (['left', 'right'] as Side[]).map(side => {
      const points = data.skeleton[side][Math.min(frame, count - 1)];
      const color = side === 'left' ? '#8db8ff' : '#50dbc1';
      return <g key={side} stroke={color} fill={color}><text x={side === 'left' ? 22 : 140} y="30" stroke="none">{side === 'left' ? 'Left arm' : 'Right arm'}</text>{advanced && trails && data.skeleton[side].slice(Math.max(0, frame - 35), frame + 1).map((past, i) => valid(past[2]) ? <circle key={`trail-${i}`} cx={xy(past[2])[0]} cy={xy(past[2])[1]} r="3" opacity={(i + 1) / 80} stroke="none"/> : null)}{[0, 1].map(j => valid(points[j]) && valid(points[j + 1]) ? <line key={j} x1={xy(points[j] as [number, number])[0]} y1={xy(points[j] as [number, number])[1]} x2={xy(points[j + 1] as [number, number])[0]} y2={xy(points[j + 1] as [number, number])[1]} strokeWidth="5"/> : null)}{points.map((p, j) => valid(p) ? <circle key={j} cx={xy(p)[0]} cy={xy(p)[1]} r="7" stroke="none"/> : null)}</g>;
    }) : <text x="450" y="195" textAnchor="middle">No reliable landmarks to display.</text>}
  </svg><div className="playbar"><button onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button><input aria-label="Movement frame" type="range" min="0" max={count - 1} value={Math.min(frame, count - 1)} onChange={e => setFrame(Number(e.target.value))}/><span>{(frame / data.fps).toFixed(1)} s</span></div>{advanced && <div className="playback-options"><label>Playback speed<select aria-label="Playback speed" value={rate} onChange={e => setRate(Number(e.target.value))}><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select></label><label><input type="checkbox" checked={trails} onChange={e => setTrails(e.target.checked)}/>Show wrist trails</label><button onClick={() => { setFrame(0); setPlaying(false); }}>Reset playback</button></div>}</div>;
}
