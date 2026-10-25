from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture
def config():
    return deepcopy(load_config())


@pytest.fixture
def coordinate_frame():
    n = 100
    points = {
        "shoulder1": (np.zeros(n), np.zeros(n)),
        "elbow1": (np.full(n, -5.), np.full(n, 5.)),
        "wrist1": (np.arange(n) / 25 - 10, np.full(n, 10.)),
        "shoulder2": (np.full(n, 10.), np.zeros(n)),
        "elbow2": (np.full(n, 15.), np.full(n, 5.)),
        "wrist2": (np.full(n, 20.), np.full(n, 10.)),
    }
    columns = {}
    for landmark, (x, y) in points.items():
        columns[(landmark, "x")] = x
        columns[(landmark, "y")] = y
        columns[(landmark, "likelihood")] = np.ones(n)
    frame = pd.DataFrame(columns)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def write_dlc(frame, path):
    output = frame.copy()
    output.columns = pd.MultiIndex.from_tuples([("DLC_test", joint, axis) for joint, axis in frame.columns])
    output.to_csv(path)
