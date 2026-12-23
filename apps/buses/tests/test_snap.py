import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import OPERATOR_FAMILIES, OTHER_OPERATOR_COLOR  # noqa: E402
from gtfs_feed import StreetShapes  # noqa: E402


def _route():
    # Line 7 runs due east along latitude 31.0 from lon 34.00 to 34.02.
    return StreetShapes(
        route_ids=np.array([7]),
        route_shape=np.array([0]),
        offsets=np.array([0, 3]),
        coords=np.array([[34.0, 31.0], [34.01, 31.0], [34.02, 31.0]]),
        dist=np.array([0.0, 954.0, 1908.0]),
        version="test",
    )


def test_snap_moves_a_nearby_point_onto_its_line():
    lat, lon, moved = _route().snap([7], [31.0001], [34.005])  # about 11 m north of the line
    assert moved.tolist() == [True]
    assert abs(lat[0] - 31.0) < 1e-7
    assert abs(lon[0] - 34.005) < 1e-7


def test_snap_leaves_far_points_unknown_lines_and_missing_refs_alone():
    lat, lon, moved = _route().snap(
        [7, 99, 7, pd.NA],
        [31.01, 31.0001, 31.0001, 31.0001],  # first is 1.1 km off the line
        [34.005, 34.005, 34.0, 34.005],  # third sits at the start of the line
    )
    assert moved.tolist() == [False, False, True, False]
    assert lat[0] == 31.01 and lon[0] == 34.005  # far point kept
    assert lat[1] == 31.0001 and lon[1] == 34.005  # unknown line kept
    assert abs(lat[2] - 31.0) < 1e-7 and abs(lon[2] - 34.0) < 1e-7
    assert lat[3] == 31.0001 and lon[3] == 34.005  # missing ref kept


def test_company_colours_are_distinct_and_other_is_not_one_of_them():
    colors = [color for _, _, color in OPERATOR_FAMILIES]
    assert len(colors) == len(set(colors)) == 8
    assert OTHER_OPERATOR_COLOR not in colors
