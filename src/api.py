"""Local JSON API for the React client. No Streamlit runtime is involved."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

from src.config import ROOT, load_config, project_path
from src.features import timeseries, extract_features
from src.load_data import read_coordinates
from src.predict import predict_frame
from src.preprocess import prepare_arm

MAX_UPLOAD = 20 * 1024 * 1024
STUDY_RESULTS = ROOT / 'results/teacher_study_run1'
STUDY_REPORTS = ROOT / 'reports'
REPORT_FILES = {
    'teacher-study.pdf': ('TEACHER_STUDY_REPORT.pdf', 'application/pdf'),
    'teacher-study.md': ('TEACHER_STUDY_REPORT.md', 'text/markdown; charset=utf-8'),
    'comparison.csv': ('teacher_study_comparison.csv', 'text/csv; charset=utf-8'),
}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@lru_cache(maxsize=20)
def _bundle(path: str, modified: int):
    return joblib.load(path)


def artifact(path: Path):
    return _bundle(str(path), path.stat().st_mtime_ns)


def context():
    path = ROOT / 'models/final_model.joblib'
    if not path.exists():
        raise FileNotFoundError('Models are missing. Run python scripts/download_data.py, then python -m src.train.')
    final = artifact(path)
    config = final['config']
    results = project_path(config['output']['results'])
    manifest = pd.read_csv(project_path(config['data']['processed']) / 'manifest.csv')
    oof = pd.read_csv(results / 'oof_predictions.csv')
    return final, config, results, manifest, oof


def completed_study():
    status = STUDY_RESULTS / 'run_status.json'
    if status.is_file() and json.loads(status.read_text())['status'] == 'complete':
        return STUDY_RESULTS
    return None


def study_selection(results):
    plan = json.loads((results / 'study_plan.json').read_text())
    directory = results / plan['primary_ratio'] / plan['primary_validation']
    selection = json.loads((directory / 'selection_before_test.json').read_text())
    # Selection must name an artifact within this trusted local directory.
    if not re.fullmatch(r'[a-z][a-z0-9_]*', selection['model']):
        raise ValueError('Invalid saved model selection')
    return directory / f"{selection['model']}.joblib", selection['model']


def study_overview(results):
    """Read completed evaluation outputs without requiring legacy inference bundles."""
    def document(name):
        return json.loads((results / name).read_text())

    plan, status = document('study_plan.json'), document('run_status.json')
    audit, provenance = document('preprocessing_audit.json'), document('provenance.json')
    config = document('run_config.json')
    cohort = pd.read_csv(results / 'evaluation_cohort.csv')
    comparisons = pd.read_csv(results / 'comparison.csv')
    split, method = plan['primary_ratio'], plan['primary_validation']
    primary = results / split / method
    selection = json.loads((primary / 'selection_before_test.json').read_text())
    metrics = comparisons.loc[(comparisons.split == split) & (comparisons.validation == method)]
    sides, explanations = [], []
    for row in comparisons.itertuples():
        directory = results / row.split / row.validation
        if row.split == split and row.validation == method:
            side = pd.read_csv(directory / f'{row.model}_side_metrics.csv')
            side['model'] = row.model
            sides.extend(side.to_dict('records'))
        folder = directory / 'explanations' / row.model
        if not (folder / 'metadata.json').is_file():
            continue
        metadata = json.loads((folder / 'metadata.json').read_text())
        tops = {}
        for name, filename, column in (
            ('shap', 'shap_global.csv', 'mean_absolute_shap'),
            ('lime', 'lime_aggregate.csv', 'mean_absolute_local_weight'),
        ):
            values = pd.read_csv(folder / filename)
            tops[name] = ', '.join(values.loc[values[column] > 1e-10].head(3).feature) or 'No nonzero effects'
        explanations.append({
            'split': row.split, 'validation': row.validation, 'model': row.model,
            'shap_top_features': tops['shap'], 'lime_top_features': tops['lime'],
            'lime_mean_local_r2': None if row.model.endswith('baseline') else metadata['mean_lime_local_r2'],
            'explained_samples': len(metadata['explained_sample_ids']),
            'all_test_samples_explained': metadata['all_test_samples_explained'],
        })
    importance_folder = primary / 'explanations' / selection['model']
    def importance(name):
        path = importance_folder / name
        return pd.read_csv(path).to_dict('records') if path.is_file() else []
    splits = []
    for ratio in plan['ratios']:
        assignment = json.loads((results / ratio / 'split_audit.json').read_text())
        splits.append({
            'split': ratio, 'train_participants': len(assignment['train_participants']),
            'test_participants': len(assignment['test_participants']),
            'train_arms': assignment['train_rows'], 'test_arms': assignment['test_rows'],
        })
    primary_split = json.loads((results / split / 'split_audit.json').read_text())
    demo_records = cohort.loc[cohort.participant_id.isin(primary_split['test_participants'])]
    model_path, _ = study_selection(results)
    return clean({
        'metrics': metrics.to_dict('records'), 'fold_metrics': [], 'side_metrics': sides,
        'experiments': [], 'importance': [], 'audit': audit,
        'evaluation_available': (STUDY_REPORTS / 'teacher_study_comparison.png').is_file(),
        'recordings': cohort[['video_id', 'participant_id', 'timepoint']].drop_duplicates('video_id').sort_values('video_id').to_dict('records'),
        'final_model': selection['model'], 'features': audit['feature_columns'],
        'versions': {**provenance['versions'], **status.get('explanation_versions', {})},
        'config_sha256': provenance['config_sha256'],
        'artifact_count': len(list(results.glob('*/*/*.joblib'))),
        'outer_folds': config['training']['outer_folds'], 'inner_folds': config['training']['outer_folds'],
        'demo': {
            'available': model_path.is_file(), 'model': selection['model'],
            'recordings': demo_records[['video_id', 'participant_id', 'timepoint']].drop_duplicates('video_id').sort_values('video_id').to_dict('records'),
        },
        'study': {
            'name': results.name, 'primary_split': split, 'primary_validation': method,
            'selected_model': selection['model'], 'selected_parameters': selection['parameters'],
            'comparison': comparisons.to_dict('records'),
            'selected_models': pd.read_csv(results / 'selected_models.csv').to_dict('records'),
            'splits': splits, 'explanations': explanations,
            'shap_importance': importance('shap_global.csv'),
            'lime_importance': importance('lime_aggregate.csv'),
            'reports': {name: f'/api/reports/{name}' for name, (filename, _) in REPORT_FILES.items()
                        if (STUDY_REPORTS / filename).is_file()},
        },
    })


def overview():
    if results := completed_study():
        return study_overview(results)
    return legacy_overview()


def legacy_overview():
    final, config, results, manifest, oof = context()
    audit = json.loads((project_path(config['data']['processed']) / 'audit.json').read_text())
    provenance = json.loads((results / 'provenance.json').read_text())
    def table(name):
        path = results / name
        return pd.read_csv(path).to_dict('records') if path.exists() else []
    videos = set(oof.video_id)
    recordings = manifest.loc[manifest.video_id.isin(videos)].drop_duplicates('video_id')
    return clean({
        'metrics': table('metrics.csv'), 'fold_metrics': table('fold_metrics.csv'),
        'side_metrics': table('side_metrics.csv'), 'experiments': table('experiments.csv'),
        'importance': table('permutation_importance.csv'), 'audit': audit,
        'evaluation_available': (results / 'evaluation.png').is_file(),
        'recordings': recordings[['video_id', 'participant_id', 'timepoint']].sort_values('video_id').to_dict('records'),
        'final_model': final['model_name'], 'versions': provenance['versions'],
        'config_sha256': provenance['config_sha256'], 'features': final['feature_names'],
        'artifact_count': len(list(project_path(config['output']['models']).glob('*.joblib'))),
        'outer_folds': config['training']['outer_folds'], 'inner_folds': config['training']['inner_folds'],
    })


def held_out(selected, oof, config):
    participant = int(selected.iloc[0].participant_id)
    # A known recording may have no eligible arm; use another recording of the
    # same participant to find their fold. Never silently use a trained-on model.
    rows = oof.loc[(oof.participant_id == participant) & (oof.model == 'random_forest')]
    if rows.empty:
        raise ValueError('Recognized study participant has no held-out model. Prediction is unavailable.')
    fold = int(rows.iloc[0]['fold'])
    model = artifact(project_path(config['output']['models']) / f'random_forest_fold_{fold}.joblib')
    if participant in model['training_participants']:
        raise ValueError('Participant separation check failed.')
    return model


def study_records(config, results):
    manifest_path = project_path(config['data']['processed']) / 'manifest.csv'
    manifest = pd.read_csv(manifest_path if manifest_path.is_file() else results / 'evaluation_cohort.csv')
    # Include unrated visits in exact-upload recognition too. The selected rater
    # does not score every video, but those visits can still belong to training IDs.
    scores_path = project_path(config['data']['scores'])
    if scores_path.is_file():
        scores = pd.read_excel(scores_path)[['video', 'ID', 'time']].dropna(subset=['video', 'ID'])
        if (scores.groupby('video')[['ID', 'time']].nunique(dropna=False) > 1).any().any():
            raise ValueError('Conflicting recording identity in clinical workbook')
        identities = scores.drop_duplicates('video').set_index('video')
        existing = set(manifest.video_id)
        root = project_path(config['data']['coordinates'])
        extra = []
        for path in sorted(root.rglob('*.csv')):
            match = re.match(r'^(\d{3})_', path.name)
            if not match:
                continue
            video = int(match.group(1))
            if video in existing or video not in identities.index:
                continue
            identity = identities.loc[video]
            for side in ('left', 'right'):
                extra.append({'video_id': video, 'participant_id': int(identity.ID),
                              'timepoint': identity.time, 'arm_side': side, 'target_score': np.nan,
                              'coordinate_path': str(path.relative_to(root))})
        if extra:
            manifest = pd.concat([manifest, pd.DataFrame(extra)], ignore_index=True)
    return manifest


def coordinate_path(config, selected):
    root = project_path(config['data']['coordinates']).resolve()
    path = (root / selected.iloc[0].coordinate_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Recording path is outside the dataset')
    return path


def study_analyze(results, raw=None, video_id=None, participant_id=None):
    path, name = study_selection(results)
    if not path.is_file():
        raise FileNotFoundError('The saved Demo model is missing from the completed study folder.')
    model = artifact(path)
    config = model['config']
    manifest = study_records(config, results)
    selected = None
    if participant_id is not None and (not isinstance(participant_id, int) or isinstance(participant_id, bool) or participant_id < 1):
        raise ValueError('Study participant ID must be a positive integer')
    if video_id is not None:
        selected = manifest.loc[manifest.video_id == video_id]
        if selected.empty:
            raise ValueError('Unknown study recording')
        frame = read_coordinates(coordinate_path(config, selected))
    else:
        if not raw:
            raise ValueError('Choose a nonempty DeepLabCut CSV')
        if len(raw) > MAX_UPLOAD:
            raise ValueError('CSV must be smaller than 20 MB')
        frame = read_coordinates(io.BytesIO(raw))
        digest = hashlib.sha256(raw).hexdigest()
        for _, recording in manifest.dropna(subset=['coordinate_path']).drop_duplicates('coordinate_path').iterrows():
            rows = manifest.loc[manifest.coordinate_path == recording.coordinate_path]
            original = coordinate_path(config, rows)
            if original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == digest:
                selected = rows
                break
    if selected is not None:
        matched_participant = int(selected.iloc[0].participant_id)
        if participant_id is not None and participant_id != matched_participant:
            raise ValueError('Entered participant ID disagrees with the recognized recording')
        participant_id = matched_participant
        video_id = int(selected.iloc[0].video_id)
    trained = participant_id is not None and participant_id in model['training_participants']
    held_out_ids = model.get('held_out_participants', [])
    verified = selected is not None and participant_id in held_out_ids and not trained
    if trained:
        status = 'known_training_participant'
        notice = 'This participant was used to train the Demo model. Test scores are withheld; you can still inspect arm motion and tracking quality.'
    elif verified:
        status = 'held_out_participant'
        notice = 'This participant was excluded from training the Demo model. Recognized study records can be compared with their clinical labels.'
    else:
        status = 'unverified_upload'
        notice = 'The participant identity of this upload is unverified. Predictions are exploratory, not an independent test result. Enter the study participant ID if this is an existing participant.'
    source = f'Recording {video_id:03d}' if selected is not None else 'Uploaded individual record'
    payload = analysis_payload(frame, model, selected, video_id, source, verified, withhold=trained)
    payload.update(model=name, participant_id=participant_id, evaluation_status=status, prediction_notice=notice)
    return clean(payload)


def analyze(raw: bytes | None = None, video_id: int | None = None, participant_id: int | None = None):
    if results := completed_study():
        return study_analyze(results, raw=raw, video_id=video_id, participant_id=participant_id)
    return legacy_analyze(raw=raw, video_id=video_id)


def legacy_analyze(raw: bytes | None = None, video_id: int | None = None):
    final, config, results, manifest, oof = context()
    selected = None
    model = final
    source = 'New upload · final model fitted on study data · not a held-out evaluation'
    if video_id is not None:
        selected = manifest.loc[manifest.video_id == video_id]
        if selected.empty:
            raise ValueError('Unknown study recording.')
        coordinate_root = project_path(config['data']['coordinates']).resolve()
        path = (coordinate_root / selected.iloc[0].coordinate_path).resolve()
        if not path.is_relative_to(coordinate_root):
            raise ValueError('Recording path is outside the dataset.')
        frame = read_coordinates(path)
    else:
        if not raw:
            raise ValueError('Choose a nonempty DeepLabCut CSV.')
        if len(raw) > MAX_UPLOAD:
            raise ValueError('CSV must be smaller than 20 MB.')
        frame = read_coordinates(io.BytesIO(raw))
        hashes = json.loads((results / 'provenance.json').read_text())['coordinate_sha256']
        digest = hashlib.sha256(raw).hexdigest()
        known = next((p for p, sha in hashes.items() if sha == digest), None)
        # Also recognize excluded study recordings absent from eligible provenance.
        if known is None:
            root = project_path(config['data']['coordinates'])
            for p in manifest.coordinate_path.dropna().unique():
                path = root / p
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                    known = p
                    break
        if known is not None:
            selected = manifest.loc[manifest.coordinate_path == known]
    if selected is not None:
        model = held_out(selected, oof, config)
        video_id = int(selected.iloc[0].video_id)
        source = f'Recording {video_id:03d} · {selected.iloc[0].timepoint} · participant held out from training'
    return analysis_payload(frame, model, selected, video_id, source, selected is not None)


def analysis_payload(frame, model, selected, video_id, source, is_held_out, *, withhold=False):
    predictions = predict_frame(frame, model)
    labels = selected.set_index('arm_side').target_score.to_dict() if selected is not None else {}
    for row in predictions:
        row['clinician_score'] = labels.get(row['arm_side'])
        if withhold:
            row['predicted_score'] = None
            row['prediction_unavailable_reason'] = 'Participant included in model training; held-out test score unavailable.'
    # Keep chart samples aligned to skeleton frames; prediction uses every frame.
    stride = max(1, math.ceil(len(frame) / 1200))
    arms = {side: prepare_arm(frame, side, model['config']) for side in ('left', 'right')}
    payload = {
        'source': source, 'video_id': video_id, 'held_out': is_held_out,
        'predictions': predictions, 'fps': model['config']['preprocessing']['fps'] / stride,
        'skeleton': {side: arm.points[::stride] for side, arm in arms.items()},
        'series': {side: timeseries(arm).to_dict('records') for side, arm in arms.items()},
        'model': model.get('model_name', 'random_forest'),
        'confidence_cutoff': model['config']['preprocessing']['confidence_threshold'],
        'participant_id': int(selected.iloc[0].participant_id) if selected is not None else None,
        'timepoint': str(selected.iloc[0].timepoint) if selected is not None else None,
        'features': {side: extract_features(arm) for side, arm in arms.items()},
    }
    return clean(payload)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        encoded = json.dumps(clean(value), allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(encoded)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(encoded)

    def dispatch(self):
        parsed = urlparse(self.path)
        if self.command == 'GET' and parsed.path == '/api/status':
            inference_ready = (ROOT / 'models/final_model.joblib').exists()
            if results := completed_study():
                inference_ready = study_selection(results)[0].is_file()
            return {'ready': completed_study() is not None or inference_ready, 'inference_ready': inference_ready}
        if self.command == 'GET' and parsed.path == '/api/overview':
            return overview()
        if parsed.path == '/api/analyze':
            if self.command == 'GET':
                value = parse_qs(parsed.query).get('video_id', [''])[0]
                return analyze(video_id=int(value))
            if self.command == 'POST':
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_UPLOAD:
                    raise ValueError('Upload a nonempty CSV smaller than 20 MB.')
                participant = parse_qs(parsed.query).get('participant_id', [None])[0]
                return analyze(raw=self.rfile.read(size), participant_id=int(participant) if participant is not None else None)
        return None

    def do_GET(self):
        try:
            path_name = urlparse(self.path).path
            if self.command == 'GET' and path_name == '/api/demo/sample.csv':
                results = completed_study()
                if results is None:
                    raise FileNotFoundError('Completed study is unavailable')
                model = artifact(study_selection(results)[0])
                cohort = pd.read_csv(results / 'evaluation_cohort.csv')
                records = cohort.loc[cohort.participant_id.isin(model.get('held_out_participants', []))]
                if records.empty:
                    raise FileNotFoundError('No held-out recording is available')
                self.send_file(coordinate_path(model['config'], records.iloc[:1]), 'text/csv; charset=utf-8')
                return
            if self.command == 'GET' and path_name.startswith('/api/reports/'):
                entry = REPORT_FILES.get(path_name.removeprefix('/api/reports/'))
                if entry is None or not (STUDY_REPORTS / entry[0]).is_file():
                    self.send_json(404, {'error': 'Report not found'})
                    return
                self.send_file(STUDY_REPORTS / entry[0], entry[1])
                return
            if self.command == 'GET' and urlparse(self.path).path == '/api/evaluation.png':
                if completed_study():
                    path = STUDY_REPORTS / 'teacher_study_comparison.png'
                else:
                    _, _, results, _, _ = context()
                    path = results / 'evaluation.png'
                if not path.is_file():
                    self.send_json(404, {'error': 'Evaluation figure is unavailable. Run training to generate it.'})
                    return
                self.send_file(path, 'image/png')
                return
            result = self.dispatch()
            self.send_json(404 if result is None else 200, result or {'error': 'Not found'})
        except FileNotFoundError as exc:
            self.send_json(503, {'error': str(exc)})
        except (ValueError, KeyError, pd.errors.ParserError, UnicodeError) as exc:
            self.send_json(400, {'error': str(exc)})
        except Exception:
            logging.exception('Analysis failed')
            self.send_json(500, {'error': 'Analysis failed. See the local Python server log.'})

    do_POST = do_GET

    def send_file(self, path, content_type):
        encoded = path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(encoded)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(encoded)


if __name__ == '__main__':
    port = int(os.environ.get('API_PORT', '8000'))
    server = HTTPServer(('127.0.0.1', port), Handler)
    server.timeout = 60
    print(f'Python analysis API: http://127.0.0.1:{port}', flush=True)
    server.serve_forever()
