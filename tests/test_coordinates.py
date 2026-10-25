import numpy as np
import pytest

from src.load_data import read_coordinates
from tests.conftest import write_dlc


def test_dlc_roundtrip_and_missing_frame(coordinate_frame, tmp_path):
    path = tmp_path / "recording.csv"
    write_dlc(coordinate_frame.drop(index=30), path)
    loaded = read_coordinates(path)
    assert len(loaded) == 100
    assert loaded.loc[30].isna().all()
    np.testing.assert_allclose(loaded.loc[29], coordinate_frame.loc[29])


def test_rejects_duplicate_frames(coordinate_frame, tmp_path):
    coordinate_frame.index = [0, 0] + list(range(2, 100))
    path = tmp_path / "duplicate.csv"
    write_dlc(coordinate_frame, path)
    with pytest.raises(ValueError, match="strictly increasing"):
        read_coordinates(path)


def test_rejects_missing_likelihood(coordinate_frame, tmp_path):
    path = tmp_path / "missing.csv"
    write_dlc(coordinate_frame.drop(columns=[("wrist1", "likelihood")]), path)
    with pytest.raises(ValueError, match="Missing columns"):
        read_coordinates(path)
