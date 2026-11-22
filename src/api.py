"""Local JSON API for the React client. No Streamlit runtime is involved."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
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


def overview():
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


def analyze(raw: bytes | None = None, video_id: int | None = None):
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
    predictions = predict_frame(frame, model)
    labels = selected.set_index('arm_side').target_score.to_dict() if selected is not None else {}
    for row in predictions:
        row['clinician_score'] = labels.get(row['arm_side'])
    # Keep chart samples aligned to skeleton frames; prediction uses every frame.
    stride = max(1, math.ceil(len(frame) / 1200))
    arms = {side: prepare_arm(frame, side, model['config']) for side in ('left', 'right')}
    payload = {
        'source': source, 'video_id': video_id, 'held_out': selected is not None,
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
            return {'ready': (ROOT / 'models/final_model.joblib').exists()}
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
                return analyze(raw=self.rfile.read(size))
        return None

    def do_GET(self):
        try:
            if self.command == 'GET' and urlparse(self.path).path == '/api/evaluation.png':
                _, _, results, _, _ = context()
                path = results / 'evaluation.png'
                if not path.is_file():
                    self.send_json(404, {'error': 'Evaluation figure is unavailable. Run training to generate it.'})
                    return
                encoded = path.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', str(len(encoded)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(encoded)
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


if __name__ == '__main__':
    port = int(os.environ.get('API_PORT', '8000'))
    server = HTTPServer(('127.0.0.1', port), Handler)
    server.timeout = 60
    print(f'Python analysis API: http://127.0.0.1:{port}', flush=True)
    server.serve_forever()
