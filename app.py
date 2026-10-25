"""Run with: python -m streamlit run app.py"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.config import ROOT, project_path
from src.features import timeseries
from src.load_data import read_coordinates
from src.predict import predict_frame
from src.preprocess import prepare_arm
from src.visualize import skeleton_html

st.set_page_config(page_title="Arm Motion Lab", page_icon="◌", layout="wide")
st.markdown("""<style>
.stApp{background:#0b121b;color:#e6edf3}
[data-testid="stSidebar"]{background:#101c29}
[data-testid="stMetric"]{background:#132232;border:1px solid #263b50;border-radius:12px;padding:18px}
h1{letter-spacing:-1.3px} .eyebrow{color:#50dbc1;font-size:12px;letter-spacing:3px;font-weight:700}
.intro{max-width:760px;color:#aebed0;line-height:1.65;font-size:17px}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="eyebrow">COORDINATE-BASED MOVEMENT ANALYSIS</div>', unsafe_allow_html=True)
st.title("Arm Motion Lab")
st.markdown('<p class="intro">Explore arm movement and estimate dystonia amplitude from existing joint coordinates. Select a study example or upload a coordinate CSV.</p>', unsafe_allow_html=True)


@st.cache_resource
def load_bundle(path: str, modified: int):
    return joblib.load(path)


def artifact_at(path: Path):
    return load_bundle(str(path), path.stat().st_mtime_ns)


@st.cache_data
def read_table(path: str, modified: int):
    return pd.read_csv(path)


def table_at(path: Path):
    return read_table(str(path), path.stat().st_mtime_ns)


final_path = ROOT / "models" / "final_model.joblib"
if not final_path.exists():
    st.info("Train the project first: .\\.venv\\Scripts\\python.exe -m src.train")
    st.stop()
final = artifact_at(final_path)
config = final["config"]
result_dir = project_path(config["output"]["results"])
model_dir = project_path(config["output"]["models"])
manifest = table_at(project_path(config["data"]["processed"]) / "manifest.csv")
oof = table_at(result_dir / "oof_predictions.csv")
forest_oof = oof.loc[oof.model == "random_forest"]
metrics = table_at(result_dir / "metrics.csv")

with st.sidebar:
    st.markdown("### Recording")
    mode = st.radio("Source", ["Study example", "Upload coordinates"])
    uploaded = None
    if mode == "Study example":
        videos = sorted(forest_oof.video_id.unique().tolist())
        video_id = st.selectbox("Sitting recording", videos, format_func=lambda x: f"Recording {int(x):03d}")
    else:
        uploaded = st.file_uploader("DeepLabCut coordinate CSV", type=["csv"])
    st.divider()
    st.caption("Shoulder → elbow → wrist")
    st.caption("Research prototype · 2D movement · sitting at rest")

labels = None
try:
    if mode == "Study example":
        selected = manifest.loc[manifest.video_id == video_id]
        participant = int(selected.iloc[0].participant_id)
        fold = int(forest_oof.loc[forest_oof.video_id == video_id, "fold"].iloc[0])
        artifact = artifact_at(model_dir / f"random_forest_fold_{fold}.joblib")
        if participant in artifact["training_participants"]:
            raise ValueError("Example participant was present in this model's training data.")
        path = project_path(config["data"]["coordinates"]) / selected.iloc[0].coordinate_path
        frame = read_coordinates(path)
        labels = selected.set_index("arm_side").target_score.to_dict()
        st.caption(f"Recording {int(video_id):03d} · {selected.iloc[0].timepoint} · sitting · evaluated with a model that excluded this participant")
    elif uploaded is not None:
        raw = uploaded.getvalue()
        if len(raw) > 20 * 1024 * 1024:
            raise ValueError("Please upload a coordinate CSV smaller than 20 MB.")
        frame = read_coordinates(io.BytesIO(raw))
        artifact = final
        # Exact study-file uploads use held-out models too, when available.
        provenance = json.loads((result_dir / "provenance.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(raw).hexdigest()
        known = [p for p, sha in provenance["coordinate_sha256"].items() if sha == digest]
        if known:
            selected = manifest.loc[manifest.coordinate_path == known[0]]
            video_id = int(selected.iloc[0].video_id)
            fold = int(forest_oof.loc[forest_oof.video_id == video_id, "fold"].iloc[0])
            artifact = artifact_at(model_dir / f"random_forest_fold_{fold}.joblib")
            if int(selected.iloc[0].participant_id) in artifact["training_participants"]:
                raise ValueError("Study upload participant was present in this model's training data.")
            labels = selected.set_index("arm_side").target_score.to_dict()
            st.caption("Recognized study recording · using a model that excluded this participant")
        else:
            st.caption("Uploaded recording · using the final model fitted on eligible study data. This prediction is not a held-out evaluation result.")
    else:
        st.info("Upload a coordinate CSV with the published DeepLabCut three-row header to explore its movement.")
        frame = None

    if frame is not None:
        predictions = predict_frame(frame, artifact)
        for column, result in zip(st.columns(2), predictions):
            with column:
                value = result["predicted_score"]
                st.metric(f"{result['arm_side'].capitalize()} arm · estimated score", "Unavailable" if value is None else f"{value:.2f} / 1")
                if labels is not None and pd.notna(labels.get(result["arm_side"])):
                    st.caption(f"Clinician score: {labels[result['arm_side']]:.2f} / 1")
                st.caption(f"Original tracking coverage: {result['original_coverage']:.0%}")
                if not result["eligible"]:
                    st.warning("Insufficient valid data: " + result["quality_reason"])

    movement, evaluation, about = st.tabs(["Movement", "Evaluation", "About the project"])
    with movement:
        if frame is not None:
            st.iframe(skeleton_html(frame, artifact["config"]), height=390, alt="Animated shoulder, elbow, and wrist coordinates")
            st.caption("Skeleton reconstructed from coordinates. Missing landmarks remain blank; short gaps may be interpolated.")
            side = st.selectbox("Inspect arm", ["left", "right"])
            arm = prepare_arm(frame, side, artifact["config"])
            series = timeseries(arm).set_index("seconds")
            st.markdown("**Projected elbow angle · degrees**")
            st.line_chart(series[["elbow_angle_degrees"]], color=["#8db8ff"])
            st.markdown("**Shoulder-relative wrist speed · shoulder widths per second**")
            st.line_chart(series[["wrist_speed"]], color=["#50dbc1"])
            with st.expander("Position and tracking coverage"):
                st.line_chart(series[["wrist_x", "wrist_y"]])
                st.line_chart(series[["original_valid"]])
            export = pd.DataFrame(predictions)
            st.download_button("Download prediction summary", export.to_csv(index=False), "arm_predictions.csv", "text/csv")
        else:
            st.write("Choose a recording to see its movement.")
    with evaluation:
        st.write("Errors below come from five participant-grouped outer folds. Model tuning uses separate inner participant groups.")
        st.dataframe(metrics[["model", "mae", "rmse", "participant_balanced_mae", "fold_mae_std"]], hide_index=True)
        st.caption("Lower errors are better. MAE is a difference on the 0–1 score scale, not classification accuracy.")
        st.image(str(result_dir / "evaluation.png"))
        importance_path = result_dir / "permutation_importance.csv"
        if importance_path.exists():
            st.markdown("**Which measurements influenced held-out predictions?**")
            importance = pd.read_csv(importance_path).set_index("feature")
            st.bar_chart(importance[["mean"]])
            st.caption("Increase in MAE after shuffling a feature. Correlated features can share importance; these are associations, not causes.")
        experiment_path = result_dir / "experiments.csv"
        if experiment_path.exists():
            with st.expander("Exploratory feature and confidence comparisons"):
                st.dataframe(pd.read_csv(experiment_path), hide_index=True)
                st.caption("Comparisons use a common eligible cohort. They do not independently confirm a winning configuration.")
    with about:
        st.write("This project estimates one clinician's proximal-arm dystonia amplitude scores during sitting at rest. It starts from the researchers' existing coordinate CSVs; no video extraction is performed.")
        st.write("Scores are normalized clinical ratings. A value of 0.75 does not mean a 75% probability of disease. The small dataset, rater disagreement, camera projection, and tracking errors limit interpretation.")
        st.write("Predictions are for research demonstrations and have not been validated for clinical decisions.")
        st.markdown("[Dataset](https://zenodo.org/records/5638470) · [Paper](https://doi.org/10.3389/frobt.2023.1108114) · [Researchers' code](https://github.com/RehabAUmc/modys-video)")
except (ValueError, KeyError, OSError, pd.errors.ParserError) as exc:
    st.error(f"Could not analyze this recording: {exc}")
