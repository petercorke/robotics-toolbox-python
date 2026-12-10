"""Dubins distances and sample spacing use the workspace's length units."""

import numpy as np
import pytest
from spatialmath import SE2

from roboticstoolbox import DubinsPlanner
from roboticstoolbox.mobile.DubinsPlanner import path_planning


@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("start", [(0.0, 0.0, 0.0), (3.0, -4.0, 0.7)])
def test_straight_path_length(curvature: float, start: tuple[float, ...]) -> None:
    goal = (SE2(start) * SE2(10, 0, 0)).xyt()
    _, status = DubinsPlanner(curvature).query(start, goal)
    assert status.length == pytest.approx(10)
    assert sum(status.seglengths) == pytest.approx(10)


@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
def test_straight_and_turn_lengths(curvature: float) -> None:
    radius = 1 / curvature
    goal = (3 * radius, radius, np.pi / 2)
    _, length, mode, lengths = path_planning((0, 0, 0), goal, curvature)
    assert mode == ["L", "S", "L"]
    np.testing.assert_allclose(lengths, [0, 2 * radius, np.pi * radius / 2])
    assert length == pytest.approx((2 + np.pi / 2) * radius)
    _, status = DubinsPlanner(curvature).query((0, 0, 0), goal)
    assert status.length == pytest.approx(length)
    np.testing.assert_allclose(status.seglengths, lengths)


@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
def test_straight_sample_spacing(curvature: float) -> None:
    step = 0.125
    path, _ = DubinsPlanner(curvature, stepsize=step).query((0, 0, 0), (10, 0, 0))
    distances = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    assert np.max(distances) == pytest.approx(step)


@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
def test_curved_sample_spacing(curvature: float) -> None:
    step = 0.125
    radius = 1 / curvature
    path, _ = DubinsPlanner(curvature, stepsize=step).query(
        (0, 0, 0), (3 * radius, radius, np.pi / 2)
    )
    angles = np.diff(path[:, 2])
    turn_steps = np.abs(angles[angles != 0]) / curvature
    assert np.max(turn_steps) == pytest.approx(step)
