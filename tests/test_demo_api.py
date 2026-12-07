"""Demo playback/upload inference uses saved study models with honest test status."""
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import api
from src.features import FEATURE_NAMES
from src.train import bundle
from tests.conftest import write_dlc


@pytest.fixture
def demo_study(tmp_path, config, coordinate_frame, monkeypatch):
    root = tmp_path / 'study'
    coordinates, processed = tmp_path / 'coordinates', tmp_path / 'processed'
    model_dir = root / '80_20/group_kfold'
    for directory in (model_dir, coordinates, processed):
        directory.mkdir(parents=True)
    config['data'].update(coordinates=str(coordinates), processed=str(processed), scores=str(tmp_path / 'scores.xlsx'))
    monkeypatch.setattr(api, 'STUDY_RESULTS', root)
    (root / 'run_status.json').write_text(json.dumps({'status': 'complete'}))
    (root / 'study_plan.json').write_text(json.dumps({'primary_ratio': '80_20', 'primary_validation': 'group_kfold'}))
    (model_dir / 'selection_before_test.json').write_text(json.dumps({'model': 'ridge'}))
    frame_train, frame_test = coordinate_frame.copy(), coordinate_frame.copy()
    frame_test.loc[:, ('wrist1', 'y')] += 2
    write_dlc(frame_train, coordinates / '001_example.csv')
    write_dlc(frame_test, coordinates / '002_example.csv')
    rows = []
    for video in (1, 2):
        for side in ('left', 'right'):
            rows.append({'sample_id': f'{video:03d}_{side}', 'participant_id': video, 'video_id': video,
                         'arm_side': side, 'target_score': .25 if side == 'left' else .75,
                         'timepoint': 'T0', 'coordinate_path': f'{video:03d}_example.csv'})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(processed / 'manifest.csv', index=False)
    manifest.to_csv(root / 'evaluation_cohort.csv', index=False)
    estimator = DummyRegressor(strategy='constant', constant=.5)
    estimator.fit(pd.DataFrame(np.zeros((2, len(FEATURE_NAMES))), columns=FEATURE_NAMES), [.5, .5])
    artifact = bundle(estimator, FEATURE_NAMES, config, manifest.loc[manifest.participant_id == 1],
                      purpose='teacher_study_held_out', model_name='ridge', held_out_participants=[2])
    joblib.dump(artifact, model_dir / 'ridge.joblib')
    return root, coordinates, coordinate_frame


def test_held_out_record_and_exact_upload_match_with_animation(demo_study, monkeypatch):
    _, coordinates, _ = demo_study
    monkeypatch.setattr(api, 'context', lambda: pytest.fail('Legacy artifacts must not be used'))
    expected = api.analyze(video_id=2)
    uploaded = api.analyze(raw=(coordinates / '002_example.csv').read_bytes())
    assert uploaded['predictions'] == expected['predictions']
    assert uploaded['held_out'] and uploaded['evaluation_status'] == 'held_out_participant'
    assert uploaded['model'] == 'ridge' and uploaded['participant_id'] == 2
    assert uploaded['predictions'][0]['clinician_score'] == .25
    assert all(p['predicted_score'] == .5 for p in uploaded['predictions'])
    assert len(uploaded['skeleton']['left']) == 100
    assert len(uploaded['series']['left']) == 100
    json.dumps(uploaded, allow_nan=False)


def test_training_record_animates_but_does_not_receive_a_test_score(demo_study):
    _, coordinates, _ = demo_study
    for result in (api.analyze(video_id=1), api.analyze(raw=(coordinates / '001_example.csv').read_bytes())):
        assert not result['held_out'] and result['evaluation_status'] == 'known_training_participant'
        assert all(p['predicted_score'] is None for p in result['predictions'])
        assert all(p['eligible'] for p in result['predictions'])
        assert len(result['skeleton']['right']) == 100
        assert 'withheld' in result['prediction_notice']


def test_novel_upload_and_declared_identity_do_not_claim_verified_holdout(demo_study, tmp_path):
    _, _, frame = demo_study
    frame.loc[:, ('wrist1', 'x')] += .5
    path = tmp_path / 'novel.csv'
    write_dlc(frame, path)
    raw = path.read_bytes()
    result = api.analyze(raw=raw)
    assert result['evaluation_status'] == 'unverified_upload'
    assert not result['held_out'] and result['participant_id'] is None
    assert all(p['predicted_score'] == .5 and p['clinician_score'] is None for p in result['predictions'])
    declared_test = api.analyze(raw=raw, participant_id=2)
    assert declared_test['evaluation_status'] == 'unverified_upload' and not declared_test['held_out']
    declared_train = api.analyze(raw=raw, participant_id=1)
    assert declared_train['evaluation_status'] == 'known_training_participant'
    assert all(p['predicted_score'] is None for p in declared_train['predictions'])


def test_upload_identity_conflicts_and_invalid_inputs_are_rejected(demo_study):
    _, coordinates, _ = demo_study
    raw = (coordinates / '001_example.csv').read_bytes()
    with pytest.raises(ValueError, match='disagrees'):
        api.analyze(raw=raw, participant_id=2)
    with pytest.raises(ValueError, match='positive integer'):
        api.analyze(raw=raw, participant_id=-1)
    with pytest.raises(ValueError, match='nonempty'):
        api.analyze(raw=b'')
    with pytest.raises(ValueError, match='smaller'):
        api.analyze(raw=b'x' * (api.MAX_UPLOAD + 1))
    with pytest.raises(ValueError, match='Unknown study'):
        api.analyze(video_id=999)


def test_unrated_visit_is_recognized_as_a_training_participant(demo_study, tmp_path):
    root, coordinates, frame = demo_study
    frame.loc[:, ('wrist1', 'x')] += 2
    path = coordinates / '003_new_visit.csv'
    write_dlc(frame, path)
    pd.DataFrame({'video': [1, 2, 3], 'ID': [1, 2, 1], 'time': ['T0', 'T0', 'T3']}).to_excel(tmp_path / 'scores.xlsx', index=False)
    result = api.analyze(raw=path.read_bytes())
    assert result['participant_id'] == 1 and result['video_id'] == 3
    assert all(p['predicted_score'] is None for p in result['predictions'])
    assert result['evaluation_status'] == 'known_training_participant'


def test_sample_download_and_post_dispatch_use_the_same_demo_pipeline(demo_study):
    _, coordinates, _ = demo_study
    raw = (coordinates / '002_example.csv').read_bytes()
    handler = api.Handler.__new__(api.Handler)
    handler.command, handler.path = 'POST', '/api/analyze?participant_id=2'
    handler.headers = {'Content-Length': str(len(raw))}
    handler.rfile = io.BytesIO(raw)
    assert handler.dispatch()['held_out']
    handler.command, handler.path, handler.wfile = 'GET', '/api/demo/sample.csv', io.BytesIO()
    status = []
    handler.send_response = status.append
    handler.send_header = lambda *args: None
    handler.end_headers = lambda: None
    handler.do_GET()
    assert status == [200]
    assert hashlib.sha256(handler.wfile.getvalue()).digest() == hashlib.sha256(raw).digest()
