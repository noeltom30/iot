"""API and confidence tests cover leakage boundaries and rejected inputs."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.api import legacy_analyze as analyze, clean, held_out, legacy_overview
from src.config import ROOT
from src.features import FEATURE_NAMES
from src.features import extract_features
from src.preprocess import prepare_arm
from src.load_data import read_coordinates
from src.predict import predict_frame
from src.train import bundle


def test_tracking_confidence_does_not_count_interpolation(coordinate_frame, config):
    estimator = DummyRegressor(strategy='constant', constant=.5)
    estimator.fit(pd.DataFrame(np.zeros((2, len(FEATURE_NAMES))), columns=FEATURE_NAMES), [.5, .5])
    metadata = pd.DataFrame({'participant_id': [1], 'video_id': [1], 'sample_id': ['1_left']})
    model = bundle(estimator, FEATURE_NAMES, config, metadata, purpose='test')
    coordinate_frame.loc[40:44, ('wrist1', 'likelihood')] = 0
    right = next(p for p in predict_frame(coordinate_frame, model) if p['arm_side'] == 'right')
    assert right['tracking_confidence_percent'] == 95
    assert right['processed_coverage'] == 1
    assert right['prediction_confidence_percent'] is None
    coordinate_frame.loc[:, ('wrist1', 'likelihood')] = 0
    right = next(p for p in predict_frame(coordinate_frame, model) if p['arm_side'] == 'right')
    assert right['predicted_score'] is None
    assert right['tracking_confidence_percent'] == 0


def test_json_preserves_rejected_observations_as_null():
    value = clean({'points': np.array([[np.nan, 1], [np.inf, 2]]), 'eligible': np.bool_(False)})
    assert json.loads(json.dumps(value, allow_nan=False)) == {'points': [[None, 1.0], [None, 2.0]], 'eligible': False}


def test_known_participant_without_fold_is_not_sent_to_final(config):
    selected = pd.DataFrame({'participant_id': [999]})
    oof = pd.DataFrame({'participant_id': [1], 'model': ['random_forest']})
    with pytest.raises(ValueError, match='no held-out model'):
        held_out(selected, oof, config)


@pytest.mark.skipif(not (ROOT / 'models/final_model.joblib').exists(), reason='Train models first')
def test_study_and_exact_upload_match_oof_and_each_other():
    data = legacy_overview()
    assert {m['model'] for m in data['metrics']} == {'dummy', 'ridge', 'random_forest'}
    assert data['artifact_count'] == 16
    video = data['recordings'][0]['video_id']
    example = analyze(video_id=video)
    assert data['evaluation_available']
    assert all({'wrist_x', 'wrist_y', 'original_valid'} <= set(sample) for samples in example['series'].values() for sample in samples)
    assert len(example['series']['left']) == example['predictions'][0]['n_frames']
    config = joblib.load(ROOT / 'models/final_model.joblib')['config']
    manifest = pd.read_csv(ROOT / config['data']['processed'] / 'manifest.csv')
    filename = manifest.loc[manifest.video_id == video].iloc[0].coordinate_path
    frame = read_coordinates(ROOT / config['data']['coordinates'] / filename)
    assert example['participant_id'] == data['recordings'][0]['participant_id']
    for side in ('left', 'right'):
        assert set(example['features'][side]) == set(FEATURE_NAMES)
        expected_features = clean(extract_features(prepare_arm(frame, side, config)))
        assert example['features'][side] == expected_features
    uploaded = analyze(raw=(ROOT / config['data']['coordinates'] / filename).read_bytes())
    assert uploaded['held_out'] and uploaded['predictions'] == example['predictions']
    oof = pd.read_csv(ROOT / 'results/oof_predictions.csv')
    for row in example['predictions']:
        expected = oof.loc[(oof.video_id == video) & (oof.model == 'random_forest') & (oof.arm_side == row['arm_side'])]
        if not expected.empty:
            assert row['predicted_score'] == pytest.approx(expected.iloc[0].predicted_score)
    with pytest.raises(ValueError, match='Unknown study'):
        analyze(video_id=999999)
    with pytest.raises(ValueError, match='nonempty'):
        analyze(raw=b'')
    json.dumps(example, allow_nan=False)


@pytest.mark.skipif(not (ROOT / 'models/final_model.joblib').exists(), reason='Train models first')
def test_novel_upload_uses_final_model(coordinate_frame, tmp_path):
    from tests.conftest import write_dlc
    path = tmp_path / 'novel.csv'
    write_dlc(coordinate_frame, path)
    result = analyze(raw=path.read_bytes())
    assert not result['held_out']
    assert result['video_id'] is None
    assert all(row['clinician_score'] is None for row in result['predictions'])
    assert all(row['predicted_score'] is not None for row in result['predictions'])
