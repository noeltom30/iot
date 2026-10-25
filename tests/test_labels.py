import pandas as pd
import pytest

from src.load_data import build_manifest, normalized_score


def clinical_row():
    return {"ID": 7, "video": 1, "time": "T0", "scorer": 1,
            "D_RAP_R_tA": 4, "D_RAP_R_tA_max": 4, "D_RAP_R_tA_pscore": 1,
            "D_LAP_R_tA": 2, "D_LAP_R_tA_max": 4, "D_LAP_R_tA_pscore": .5}


def test_missing_sentinel_does_not_become_zero():
    row = pd.Series({"x": 999, "x_max": 4, "x_pscore": 249.75})
    assert pd.isna(normalized_score(row, "x"))
    row["x"], row["x_pscore"] = 0, 0
    assert normalized_score(row, "x") == 0


def test_disagreeing_normalized_label_rejected():
    with pytest.raises(ValueError, match="disagrees"):
        normalized_score(pd.Series({"x": 2, "x_max": 4, "x_pscore": 1}), "x")


def setup_files(tmp_path, config, rows):
    directory = tmp_path / "coords"
    directory.mkdir()
    (directory / "001_test.csv").write_text("test", encoding="utf-8")
    workbook = tmp_path / "scores.xlsx"
    pd.DataFrame(rows).to_excel(workbook, index=False)
    config["data"].update(scores=str(workbook), coordinates=str(directory))
    return config


def test_side_label_join(tmp_path, config):
    manifest, _ = build_manifest(setup_files(tmp_path, config, [clinical_row()]), save=False)
    assert manifest.set_index("arm_side").target_score.to_dict() == {"left": .5, "right": 1.}
    assert manifest.participant_id.eq(7).all()


def test_duplicate_clinical_join_rejected(tmp_path, config):
    with pytest.raises(ValueError, match="Duplicate"):
        build_manifest(setup_files(tmp_path, config, [clinical_row(), clinical_row()]), save=False)


def test_participant_conflict_across_raters_rejected(tmp_path, config):
    second = {**clinical_row(), "scorer": 2, "ID": 9}
    with pytest.raises(ValueError, match="conflicting participants"):
        build_manifest(setup_files(tmp_path, config, [clinical_row(), second]), save=False)
