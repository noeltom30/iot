"""Integration check, enabled when trained project artifacts are present."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "models/final_model.joblib").exists(), reason="Train models to enable app integration test")
def test_app_recording_arm_and_upload_modes():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) == 2
    recording = next(x for x in app.selectbox if x.label == "Sitting recording")
    assert recording.options
    # Select another real record through the widget, then inspect the other arm.
    import pandas as pd
    oof = pd.read_csv(ROOT / "results/oof_predictions.csv")
    recording.set_value(int(sorted(oof.video_id.unique())[1])).run()
    assert not app.exception
    next(x for x in app.selectbox if x.label == "Inspect arm").set_value("right").run()
    assert not app.exception
    app.radio[0].set_value("Upload coordinates").run()
    assert not app.exception
    assert any("Upload a coordinate CSV" in item.value for item in app.info)
