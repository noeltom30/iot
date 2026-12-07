import { useEffect, useState } from 'react';
import { Activity, ArrowDown, ArrowRight, ArrowUpRight, AudioLines, Check, ChevronRight, FlaskConical, Layers3, ScanLine, ShieldCheck } from 'lucide-react';
import { About, Demo, Evaluation } from './legacy';
import { type Overview, modelNames, request } from './types';

export function parseRoute(hash: string) {
  const [path, query] = hash.replace(/^#/, '').split('?');
  const params = new URLSearchParams(query);
  const value = Number(params.get('recording'));
  return {
    page: path === '/demo' ? 'demo' : path === '/evidence' ? 'evidence' : 'home',
    recording: Number.isInteger(value) && value > 0 ? value : undefined,
    source: params.get('source') === 'upload' ? 'upload' as const : 'study' as const,
  };
}

export function PoseIllustration() {
  return <div className="pose-illustration"><div className="instrument-top"><span><i/>MOTION / COORDINATE STUDY</span><ScanLine size={16}/></div>
    <svg className="hero-pose" viewBox="0 0 580 460" role="img" aria-label="Illustrative shoulder, elbow and wrist landmarks with movement trajectories">
      <defs><pattern id="pose-grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#29423c" strokeWidth=".6"/></pattern><filter id="pose-glow"><feGaussianBlur stdDeviation="5"/></filter></defs><rect width="580" height="460" fill="url(#pose-grid)"/>
      <ellipse cx="292" cy="423" rx="151" ry="14" fill="#142d27"/>
      <path d="M234 155Q291 132 348 155L370 328Q292 361 213 328Z" fill="#18352e" stroke="#31554a" strokeWidth="1.5"/>
      <path d="M249 331L227 418M330 333L354 418" stroke="#31554a" strokeWidth="16" strokeLinecap="round"/>
      <path d="M235 160L193 255L151 299M349 160L390 257L443 205" fill="none" stroke="#38604f" strokeWidth="31" strokeLinecap="round" strokeLinejoin="round"/>
      <ellipse cx="291" cy="92" rx="44" ry="52" fill="#1b3b32" stroke="#3b6251" strokeWidth="1.5"/><path d="M275 141V151M308 141V151" stroke="#3b6251" strokeWidth="2"/>
      <path d="M418 174Q488 206 461 269M407 158Q512 205 472 288M402 144Q532 202 482 306" fill="none" stroke="#a7c9ff" opacity=".27" strokeWidth="1.5" strokeDasharray="3 7"/>
      <path d="M112 280Q140 350 199 324M102 271Q129 366 211 335" fill="none" stroke="#74efc2" opacity=".2" strokeWidth="1.5" strokeDasharray="3 7"/>
      <path className="pose-path" d="M235 160L193 255L151 299M349 160L390 257L443 205" fill="none" stroke="#74efc2" strokeWidth="3" strokeLinecap="round"/>
      <path d="M235 160H349" stroke="#a7c9ff" strokeWidth="2" strokeDasharray="5 5"/>
      {[[235,160],[193,255],[151,299],[349,160],[390,257],[443,205]].map(([x,y],i) => <g key={i}><circle cx={x} cy={y} r="14" fill="#74efc2" opacity=".1"/><circle cx={x} cy={y} r="6" fill="#0e2520" stroke={i < 3 ? '#74efc2' : '#a7c9ff'} strokeWidth="2.5"/></g>)}
      <path d="M349 160L427 120H510M390 257L457 303H528M151 299L91 340H35" fill="none" stroke="#527062" strokeWidth="1"/>
      <text x="438" y="111">SHOULDER</text><text x="462" y="294">ELBOW</text><text x="36" y="332">WRIST</text>
      <g transform="translate(35 386)"><path d="M0 24V0M0 24H25" stroke="#587c68"/><text x="-3" y="-8">y</text><text x="31" y="29">x</text></g>
      <text x="36" y="34" className="figure-micro">2D UPPER-LIMB LANDMARKS</text><text x="390" y="424" className="figure-micro">SHOULDER → WRIST</text>
    </svg><div className="instrument-bottom"><span><i className="mint"/>Left arm</span><span><i className="blue"/>Right arm</span><small>Illustrative pose · not a patient recording</small></div><div className="feature-float"><AudioLines size={21}/><div><b>Movement, made visible.</b><span>Position · angle · speed</span></div></div>
  </div>;
}

const stages = [
  { title: 'Start with landmarks', icon: ScanLine, tag: '01 / INPUT', text: 'The researchers used DeepLabCut to extract 2D joint coordinates from ordinary video. Our project starts with those published CSVs.', detail: 'Input: x, y and likelihood for both shoulders, elbows and wrists.', local: 'Pose extraction was performed in the original study.' },
  { title: 'Check the signal', icon: ShieldCheck, tag: '02 / QUALITY', text: 'Low-likelihood observations are masked, short internal gaps are interpolated, and insufficient tracking is rejected before scoring.', detail: 'Default gates: likelihood > 0.8 and at least 60% original arm coverage.', local: 'Tracking confidence measures usable original frames.' },
  { title: 'Measure movement', icon: AudioLines, tag: '03 / FEATURES', text: 'Twelve interpretable features summarize projected elbow angle, shoulder-relative wrist variation, displacement and speed.', detail: 'Distances are normalized by reliable bilateral shoulder width.', local: 'Posture and movement measurements are kept separate from clinical labels.' },
  { title: 'Estimate & evaluate', icon: FlaskConical, tag: '04 / REGRESSION', text: 'Regression models estimate a normalized arm-amplitude rating. Evaluation holds out entire participants, including their arms and timepoints.', detail: 'Three model families, five outer folds, separate inner tuning.', local: 'The final inference model is the preconfigured Random Forest.' },
];

export function Landing({ overview }: { overview: Overview | null }) {
  const [stage, setStage] = useState(0);
  const selected = stage === 3 && overview?.study ? {
    ...stages[stage], detail: 'Eight regressors plus two baselines, three participant splits, two validation methods.',
    local: 'Model selection uses training-only CV; separate participants are held out for testing.',
  } : stages[stage];
  const StageIcon = selected.icon;
  const metrics = overview ? [...overview.metrics].sort((a,b) => a.mae - b.mae) : [];
  const baseline = metrics.find(row => row.model === 'dummy' || row.model === 'mean_baseline')?.mae || 1;
  return <div className="landing">
    <section className="hero section-wrap"><div className="hero-copy"><div className="project-pill"><span/>A STUDENT RESEARCH PROJECT</div><h1>Making<br/>movement<br/><em>measurable.</em></h1><p>A closer look at upper-limb movement in dyskinetic cerebral palsy. From markerless coordinates to interpretable features and transparent score estimates.</p><div className="hero-actions"><a className="primary-action" href="#/evidence">Explore the research <ArrowUpRight size={19}/></a><button className="text-action" onClick={() => document.getElementById('method')?.scrollIntoView({ behavior: 'smooth' })}>See how it works <ArrowDown size={16}/></button></div><div className="hero-footnote"><ShieldCheck size={14}/><span>Research demonstration · 2D coordinates · Sitting at rest</span></div></div><div className="hero-visual"><div className="figure-corner">FIG. 01 / THE MOVEMENT SIGNAL</div><PoseIllustration/></div></section>
    <div className="research-strip"><div className="section-wrap"><span>BUILT ON OPEN RESEARCH</span><a href="https://zenodo.org/records/5638470" target="_blank" rel="noreferrer">MODYS-video dataset <ArrowUpRight size={13}/></a><span>DeepLabCut coordinates</span><a href="https://doi.org/10.3389/frobt.2023.1108114" target="_blank" rel="noreferrer">Haberfehlner et al. (2023) <ArrowUpRight size={13}/></a></div></div>
    <section className="study-intro section-wrap"><div><div className="overline">THE QUESTION BEHIND THE PROJECT</div><h2>What can a movement<br/>tell us?</h2></div><div><p>Clinical movement ratings take time and depend on the rater. Our project explores whether features from 2D upper-limb coordinates can estimate one clinician’s dystonia amplitude rating.</p><p className="subtle">The goal is a transparent research workflow: inspect the movement, understand input quality, and evaluate the estimate against held-out data.</p></div></section>
    <div className="study-numbers section-wrap">{[
      [overview?.audit.eligible_participants, 'participants', 'Independent participant groups'],
      [overview?.audit.eligible_recordings, 'eligible recordings', 'Sitting at rest'],
      [overview?.audit.eligible_arm_samples, 'arm samples', 'Left and right arms'],
      [overview?.features.length, 'movement features', 'Posture, position and speed'],
    ].map(([n, label, caption]) => <div key={String(label)}><b>{n ?? '—'}<span> / </span></b><strong>{label}</strong><small>{caption}</small></div>)}<p>Counts are read from this installation’s evaluation artifacts.{!overview && ' Connect the analysis service to load the study counts.'}</p></div>
    <section id="method" className="method-section section-wrap"><div className="section-topline"><div><div className="overline">FROM COORDINATES TO CONTEXT</div><h2>A pipeline you can follow.</h2></div><span className="section-number">01 — 04</span></div><div className="method-layout"><div className="stage-list" role="tablist" aria-label="Processing pipeline">{stages.map((item, i) => <button key={item.title} role="tab" aria-selected={stage === i} aria-controls="pipeline-detail" id={`pipeline-${i}`} tabIndex={stage === i ? 0 : -1} onKeyDown={event => { const next = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? (i + 1) % stages.length : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? (i + stages.length - 1) % stages.length : event.key === 'Home' ? 0 : event.key === 'End' ? stages.length - 1 : -1; if (next >= 0) { event.preventDefault(); setStage(next); document.getElementById(`pipeline-${next}`)?.focus(); } }} onClick={() => setStage(i)}><span>0{i + 1}</span><b>{item.title}</b><ChevronRight size={18}/></button>)}</div><div className="stage-detail" id="pipeline-detail" role="tabpanel" aria-labelledby={`pipeline-${stage}`}><div className="stage-symbol"><StageIcon size={44}/><span>0{stage + 1}</span></div><div><span className="overline">{selected.tag}</span><h3>{selected.title}</h3><p>{selected.text}</p><div className="detail-line"><Check size={16}/>{selected.detail}</div><small>{selected.local}</small></div></div></div></section>
    <section className="results-section section-wrap"><div className="section-topline"><div><div className="overline">MEASURED, NOT ASSUMED</div><h2>The models. The errors.<br/>The context.</h2></div><p>Participant-grouped evaluation on the local study cohort. Lower MAE is better; these are regression errors, not diagnostic accuracy.</p></div>{metrics.length ? <div className="landing-results"><div className="results-table">{metrics.map((row, i) => <div key={row.model}><span className="rank">{String(i + 1).padStart(2, '0')}</span><div><b>{modelNames[row.model] || row.model}</b><small>{overview?.study ? row.selected_by_cv ? 'Selected using training-only CV' : row.model.endsWith('baseline') ? 'Training-only comparator' : i === 0 ? 'Lowest observed test MAE · exploratory' : 'Held-out participant evaluation' : row.model === overview?.final_model ? 'Preconfigured inference model' : row.model === 'dummy' ? 'Training-mean comparator' : 'Held-out participant evaluation'}</small></div><div className="metric-bar"><span style={{ width: `${Math.min(100, row.mae / baseline * 100)}%` }}/></div><strong>{row.mae.toFixed(4)}<small>MAE / 0–1 scale</small></strong></div>)}</div><aside><ShieldCheck size={28}/><h3>Participants stay<br/>out of their test fold.</h3><p>Both arms and every timepoint of a participant remain together. Hyperparameter tuning uses separate inner groups.</p><a href="#/evidence">Read the full evaluation <ArrowUpRight size={15}/></a></aside></div> : <div className="empty-study">Saved model metrics will appear here when the local analysis service is ready. <a href="#/evidence">Open setup guidance</a></div>}<p className="result-caveat">{overview?.study ? `Primary experiment: ${overview.study.primary_split.replace('_', ':')} participant split with grouped five-fold tuning. ${modelNames[overview.study.selected_model] || overview.study.selected_model} was selected using training-only validation. Test-based rankings are exploratory.` : 'Results come from participant-grouped evaluation of the available local artifacts.'} This small, single-source study does not establish clinical validity.</p></section>
    <section className="project-context section-wrap"><div><span className="overline">THE PROJECT</span><h2>AI-Based Markerless<br/>Upper-Limb Movement Analysis</h2><p>For automated dystonia assessment in children with dyskinetic cerebral palsy.</p><p className="subtle">Based on a published dataset that includes children and young adults. This implementation estimates one rater’s proximal-arm amplitude during sitting at rest.</p><div className="context-tags"><span>React + TypeScript</span><span>Bun</span><span>Python + scikit-learn</span></div></div><div className="faq"><h3>A few useful distinctions.</h3>{[
      ['Can I test my own record?', 'Open Demo, choose Upload individual record, select a DeepLabCut coordinate CSV and press Test record. The page reconstructs arm motion and shows predictions and tracking quality. Video uploads require a separate pose-extraction step.'],
      ['What does tracking confidence mean?', 'It is the percentage of original frames with accepted shoulder, elbow and wrist coordinates. Interpolated frames do not increase it. It is not the probability that a predicted score is correct.'],
      ['Can it diagnose cerebral palsy?', 'No. The model estimates a normalized amplitude rating from coordinates. It has no healthy-control classification task and is not validated for clinical decisions.'],
    ].map(([question, answer]) => <details key={question}><summary>{question}</summary><p>{answer}</p></details>)}</div></section>
    <section className="landing-cta section-wrap"><div><div className="overline">YOUR NEXT STEP</div><h2>Give the movement<br/>a closer look.</h2><p>Review the methods, compare model errors, and understand the limits of the estimates.</p></div><a href="#/evidence" className="primary-action">Read the research <ArrowUpRight size={20}/></a><span className="cta-cross" aria-hidden="true">+</span></section>
  </div>;
}

export function ProjectHeader({ page }: { page: string }) {
  const pages = [
    { key: 'home', href: '#/', title: 'Project overview', description: 'The project, pipeline & results', icon: Layers3 },
    { key: 'demo', href: '#/demo', title: 'Demo', description: 'Arm playback & test a record', icon: Activity },
    { key: 'evidence', href: '#/evidence', title: 'Research & evidence', description: 'Model performance & methods', icon: FlaskConical },
  ];
  return <header className="project-header"><div className="header-identity"><a className="project-brand" href="#/"><span><Activity size={24}/></span><b>arm motion<span>LAB / MOVEMENT RESEARCH</span></b></a><span className="navigation-hint">Choose a page to explore <ArrowDown size={16} aria-hidden="true"/></span></div><nav className="page-grid" aria-label="Main navigation">{pages.map(({ key, href, title, description, icon: Icon }) => <a key={key} href={href} className={`page-tile${page === key ? ' active' : ''}`} aria-current={page === key ? 'page' : undefined}><span className="page-tile-icon"><Icon size={23} aria-hidden="true"/></span><span className="page-tile-copy"><strong>{title}</strong><span>{description}</span></span>{page === key ? <Check className="page-tile-indicator" size={18} aria-hidden="true"/> : <ArrowUpRight className="page-tile-indicator" size={18} aria-hidden="true"/>}</a>)}</nav></header>;
}

export function ProjectApp() {
  const [route, setRoute] = useState(() => parseRoute(typeof window === 'undefined' ? '' : window.location.hash));
  const [overview, setOverview] = useState<Overview | null>(null);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const change = () => { setRoute(parseRoute(window.location.hash)); window.scrollTo({ top: 0, behavior: 'instant' }); };
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    request<Overview>('/api/overview', { signal: controller.signal }).then(value => { if (!controller.signal.aborted) setOverview(value); }).catch(exc => { if (!controller.signal.aborted) setError(exc.message); });
    return () => controller.abort();
  }, [retry]);
  useEffect(() => { document.title = `${route.page === 'home' ? 'Markerless Movement Research' : route.page === 'demo' ? 'Arm Demo' : 'Research & Evidence'} · Arm Motion Lab`; }, [route.page]);
  return <div className={`project-app page-${route.page}`}><a href="#page-content" className="skip-link" onClick={e => { e.preventDefault(); document.getElementById('page-content')?.focus(); }}>Skip to content</a><ProjectHeader page={route.page}/><main id="page-content" tabIndex={-1}>
    {route.page === 'home' ? <Landing overview={overview}/> : !overview ? <div className="section-wrap service-state"><FlaskConical size={32}/><h1>{error ? 'Let’s connect the analysis service.' : 'Loading the local study…'}</h1>{error ? <><p className="error" role="alert">{error}</p><p>The saved research results could not be loaded. Check that the completed study output folder is available to this installation, then retry. Restart the application after backend changes.</p><button className="primary-action" onClick={() => setRetry(n => n + 1)}>Retry connection <ArrowRight size={16}/></button></> : <p role="status">Preparing recordings, model metrics and study provenance.</p>}<a href="#/">Return to project overview</a></div> : route.page === 'demo' ? <div className="enhanced-workspace"><div className="workspace-ribbon"><span>ARM MOVEMENT DEMO</span><span>Play a study recording or test an individual CSV</span></div><Demo overview={overview} enhanced initialVideo={route.recording} initialSource={route.source}/></div> : <div className="evidence-page section-wrap"><div className="overline">THE FULL PICTURE</div><h1>Research & evidence.</h1><p className="page-lead">Measured performance, study context and the limits of what the estimates can tell us.</p><div className="evidence-intro"><ShieldCheck size={22}/><span>{overview.audit.eligible_participants} participants · {overview.audit.eligible_arm_samples} eligible arms · {overview.study ? '3 participant splits · 2 validation methods' : `${overview.outer_folds} participant-grouped outer folds`}</span></div><Evaluation overview={overview}/><section className="about-section"><div className="overline">SCOPE & INTERPRETATION</div><h2>Read the result in context.</h2><About/></section></div>}
  </main><footer className="project-footer"><div className="section-wrap"><a className="footer-brand" href="#/"><Activity size={20}/> arm motion lab</a><span>Research demonstration. Not validated for clinical decisions.</span><div><a href="https://zenodo.org/records/5638470" target="_blank" rel="noreferrer">Dataset <ArrowUpRight size={12}/></a><a href="https://doi.org/10.3389/frobt.2023.1108114" target="_blank" rel="noreferrer">Reference paper <ArrowUpRight size={12}/></a></div></div></footer></div>;
}

