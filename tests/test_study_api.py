"""Completed research results must not depend on legacy inference artifacts."""
import io
import json

import pandas as pd
import pytest

from src import api


@pytest.fixture
def saved_study(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    reports = tmp_path / 'reports'
    results.mkdir()
    reports.mkdir()
    monkeypatch.setattr(api, 'STUDY_RESULTS', results)
    monkeypatch.setattr(api, 'STUDY_REPORTS', reports)
    def document(name, content):
        (results / name).write_text(json.dumps(content))
    document('run_status.json', {'status': 'complete', 'explanation_versions': {'shap': 'test'}})
    document('study_plan.json', {'primary_ratio': '80_20', 'primary_validation': 'group_kfold', 'ratios': {'80_20': .2}})
    document('run_config.json', {'training': {'outer_folds': 5}})
    document('preprocessing_audit.json', {'feature_columns': ['angle_median'], 'eligible_participants': 2, 'eligible_arm_samples': 2})
    document('provenance.json', {'versions': {'scikit-learn': 'test'}, 'config_sha256': 'test-hash'})
    pd.DataFrame({'video_id': [1, 2], 'participant_id': [1, 2], 'timepoint': ['T0', 'T0']}).to_csv(results / 'evaluation_cohort.csv', index=False)
    comparison = pd.DataFrame([
        {'split': '80_20', 'validation': 'group_kfold', 'model': name, 'mae': mae,
         'rmse': mae, 'participant_balanced_mae': mae, 'samples': 1, 'participants': 1,
         'cv_mae': mae, 'selected_by_cv': name == 'ridge', 'r2': None}
        for name, mae in [('ridge', .1), ('mean_baseline', .2)]
    ])
    comparison.to_csv(results / 'comparison.csv', index=False)
    comparison.iloc[:1].to_csv(results / 'selected_models.csv', index=False)
    ratio = results / '80_20'
    folder = ratio / 'group_kfold'
    folder.mkdir(parents=True)
    (ratio / 'split_audit.json').write_text(json.dumps({'train_participants': [1], 'test_participants': [2], 'train_rows': 1, 'test_rows': 1}))
    (folder / 'selection_before_test.json').write_text(json.dumps({'model': 'ridge', 'parameters': {'model__alpha': 10}}))
    for name in comparison.model:
        pd.DataFrame([{'arm_side': 'left', 'mae': .1}]).to_csv(folder / f'{name}_side_metrics.csv', index=False)
        explanation = folder / 'explanations' / name
        explanation.mkdir(parents=True)
        (explanation / 'metadata.json').write_text(json.dumps({'mean_lime_local_r2': .9, 'explained_sample_ids': ['test'], 'all_test_samples_explained': True}))
        effect = .1 if name == 'ridge' else 0
        pd.DataFrame([{'feature': 'angle_median', 'mean_absolute_shap': effect}]).to_csv(explanation / 'shap_global.csv', index=False)
        pd.DataFrame([{'feature': 'angle_median', 'mean_absolute_local_weight': effect}]).to_csv(explanation / 'lime_aggregate.csv', index=False)
    return results, reports


def test_completed_study_loads_without_legacy_models_or_raw_data(saved_study, monkeypatch):
    monkeypatch.setattr(api, 'context', lambda: pytest.fail('Legacy inference must not be loaded'))
    result = api.overview()
    assert result['study']['selected_model'] == 'ridge'
    assert len(result['metrics']) == 2
    assert result['artifact_count'] == 0  # Reading metrics does not require model pickles.
    assert result['study']['shap_importance'][0]['mean_absolute_shap'] == .1
    assert result['study']['explanations'][1]['shap_top_features'] == 'No nonzero effects'
    assert result['study']['explanations'][1]['lime_mean_local_r2'] is None
    assert result['metrics'][0]['r2'] is None
    assert result['study']['reports'] == {}
    json.dumps(result, allow_nan=False)
    handler = api.Handler.__new__(api.Handler)
    handler.command, handler.path = 'GET', '/api/status'
    assert handler.dispatch()['ready']


def test_incomplete_study_falls_back_without_publishing_partial_results(saved_study, monkeypatch):
    results, _ = saved_study
    (results / 'run_status.json').write_text(json.dumps({'status': 'failed'}))
    monkeypatch.setattr(api, 'legacy_overview', lambda: {'source': 'legacy'})
    assert api.completed_study() is None
    assert api.overview() == {'source': 'legacy'}


def test_reports_and_study_chart_use_fixed_paths_without_legacy_context(saved_study, monkeypatch):
    _, reports = saved_study
    (reports / 'TEACHER_STUDY_REPORT.pdf').write_bytes(b'%PDF-test')
    (reports / 'teacher_study_comparison.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    monkeypatch.setattr(api, 'context', lambda: pytest.fail('Legacy context must not be used'))
    def get(path):
        handler = api.Handler.__new__(api.Handler)
        handler.command, handler.path, handler.wfile = 'GET', path, io.BytesIO()
        status, headers = [], {}
        handler.send_response = status.append
        handler.send_header = lambda key, value: headers.update({key: value})
        handler.end_headers = lambda: None
        handler.do_GET()
        return status[0], headers, handler.wfile.getvalue()
    status, headers, body = get('/api/reports/teacher-study.pdf')
    assert status == 200 and headers['Content-Type'] == 'application/pdf' and body == b'%PDF-test'
    assert get('/api/reports/../../config.yaml')[0] == 404
    assert get('/api/reports/teacher-study.md')[0] == 404
    assert get('/api/evaluation.png')[0] == 200
    assert 'teacher-study.pdf' in api.overview()['study']['reports']
