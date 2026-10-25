"""Create an optional, self-contained notebook walkthrough without requiring Jupyter."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    result = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


cells = [
    cell("markdown", "# Explore existing arm movement coordinates\n\nThis walkthrough uses the published CSVs directly. No video processing is performed. Run the training pipeline before opening this notebook."),
    cell("code", "from pathlib import Path\nimport sys\n\nroot = Path.cwd()\nif root.name == 'notebooks':\n    root = root.parent\nsys.path.insert(0, str(root))\n\nimport json\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import HTML, display\nfrom src.config import load_config, project_path\nfrom src.load_data import read_coordinates\nfrom src.preprocess import prepare_arm\nfrom src.features import timeseries\nfrom src.visualize import skeleton_html\n\nconfig = load_config(root / 'config.yaml')\nprocessed = project_path(config['data']['processed'])\nmanifest = pd.read_csv(processed / 'manifest.csv')\nfeatures = pd.read_csv(processed / 'features.csv')\njson.loads((processed / 'audit.json').read_text())"),
    cell("markdown", "## Inspect labels and exclusions\n\nParticipant IDs and clinical labels are metadata. They must not become model input features."),
    cell("code", "display(manifest.head())\ndisplay(features.groupby(['arm_side', 'eligible']).size().rename('arm_samples'))\ndisplay(features.loc[~features.eligible, ['video_id', 'arm_side', 'quality_reason']])"),
    cell("markdown", "## Reconstruct one recording\n\nChoose a recording number present in the manifest. The animation is reconstructed from coordinates."),
    cell("code", "video_id = 1\nselected = manifest.loc[manifest.video_id == video_id]\npath = project_path(config['data']['coordinates']) / selected.iloc[0].coordinate_path\nframe = read_coordinates(path)\ndisplay(selected[['participant_id', 'video_id', 'arm_side', 'target_score']])\ndisplay(HTML(skeleton_html(frame, config)))"),
    cell("code", "fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)\nfor side in ('left', 'right'):\n    arm = prepare_arm(frame, side, config)\n    signal = timeseries(arm)\n    axes[0].plot(signal.seconds, signal.elbow_angle_degrees, label=side)\n    axes[1].plot(signal.seconds, signal.wrist_speed, label=side)\naxes[0].set_ylabel('Projected elbow angle (degrees)')\naxes[1].set_ylabel('Wrist speed (shoulder widths / second)')\naxes[1].set_xlabel('Time (seconds)')\naxes[0].legend()\nfig.tight_layout()\nplt.show()"),
    cell("markdown", "## Review participant-held-out evaluation\n\nThese predictions come from models that excluded the evaluated participant. Final all-data model predictions should not be used to calculate evaluation performance."),
    cell("code", "results = project_path(config['output']['results'])\ndisplay(pd.read_csv(results / 'metrics.csv'))\noof = pd.read_csv(results / 'oof_predictions.csv')\ndisplay(oof.loc[oof.video_id == video_id])\ndisplay(pd.read_csv(results / 'permutation_importance.csv'))"),
]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
# Stable cell IDs satisfy the v4.5 notebook schema.
for index, item in enumerate(cells):
    item["id"] = f"walkthrough-{index:02d}"
directory = ROOT / "notebooks"
directory.mkdir(exist_ok=True)
(directory / "01_explore.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
