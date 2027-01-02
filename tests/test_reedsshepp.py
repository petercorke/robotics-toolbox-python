"""Reeds-Shepp paths are the shortest ones, and the points returned lie on them"""

from math import cos, pi, sin

import numpy as np
import pytest
from spatialmath.base import wrap_mpi_pi

from roboticstoolbox import ReedsSheppPlanner

# goal, and the length of the shortest path to it from (0, 0, 0) with unit curvature,
# computed with ompl.base.ReedsSheppStateSpace from OMPL. There is one goal for each
# combination of family and directions of travel that can be the shortest.
SHORTEST = [
    ((2.8, 1.5, 1.2), 3.257411),  # L+ S+ L+
    ((2.8, 1.1, 0.1), 3.022859),  # L+ S+ R+
    ((0.0, 0.9, 2.9), 2.900000),  # R+ L- R+
    ((-0.6, 0.3, 1.0), 1.521378),  # L- R- L+
    ((0.2, -1.0, -1.2), 1.773823),  # L+ R- L-
    ((-0.6, 0.8, 1.2), 2.182484),  # L- R- L+ R+
    ((-0.4, -0.7, 0.0), 1.987707),  # L- R+ L+ R-
    ((-3.4, -3.9, -2.0), 6.232666),  # L+ R- S- L-
    ((-1.9, -1.6, -2.8), 3.582696),  # L+ R- S- R-
    ((2.5, 1.2, 2.5), 3.756197),  # L+ S+ L+ R-
    ((-3.8, 2.1, 1.4), 5.279633),  # L- S- R- L+
    ((-0.9, 2.9, 0.3), 4.364677),  # R- L+ S+ R+ L-
]


def drive(pose, segments, lengths, curvature):
    """Final pose of a car that follows the segments, from the arc equations"""
    x, y, theta = pose
    for segment, length in zip(segments, lengths):
        if segment == "S":
            x += length * cos(theta)
            y += length * sin(theta)
        else:
            k = curvature if segment == "L" else -curvature
            x += (sin(theta + k * length) - sin(theta)) / k
            y += (cos(theta) - cos(theta + k * length)) / k
            theta += k * length
    return x, y, theta


def assert_pose(actual, expected, atol=1e-8):
    np.testing.assert_allclose(actual[:2], expected[:2], atol=atol)
    np.testing.assert_allclose(wrap_mpi_pi(actual[2] - expected[2]), 0, atol=atol)


@pytest.mark.parametrize("curvature", [1.0, 0.4])
@pytest.mark.parametrize("goal, length", SHORTEST)
def test_path_is_shortest(goal, length, curvature):
    # a smaller curvature only scales the plane
    goal = (goal[0] / curvature, goal[1] / curvature, goal[2])
    _, status = ReedsSheppPlanner(curvature=curvature).query((0, 0, 0), goal)

    np.testing.assert_allclose(status.length, length / curvature, atol=1e-5)
    np.testing.assert_allclose(status.length, np.abs(status.seglengths).sum())
    assert_pose(drive((0, 0, 0), status.segments, status.seglengths, curvature), goal)


def test_small_move_is_not_a_full_turn():
    _, status = ReedsSheppPlanner().query((0, 0, 0), (0.66, -0.14, 0.02))
    np.testing.assert_array_less(status.length, 1)


@pytest.mark.parametrize("pose", [(0, 0, 0), (3, -4, 0.7)])
def test_start_is_goal(pose):
    path, status = ReedsSheppPlanner().query(pose, pose)
    np.testing.assert_allclose(status.length, 0, atol=1e-12)
    np.testing.assert_equal(len(path), len(status.direction))
    for point in path:
        assert_pose(point, pose)


@pytest.mark.parametrize("goal, length", SHORTEST)
def test_points_lie_on_path(goal, length):
    step = 0.1
    path, status = ReedsSheppPlanner(stepsize=step).query((0, 0, 0), goal)

    assert_pose(path[0], (0, 0, 0))
    assert_pose(path[-1], goal)
    np.testing.assert_equal(len(path), len(status.direction))

    # cusps are on the path and not overshot, so that the distance along the points
    # is that of the path, apart from chords being shorter than arcs
    spacing = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    np.testing.assert_array_less(spacing, step + 1e-9)
    np.testing.assert_allclose(spacing.sum(), status.length, rtol=2e-3)


def test_turn_on_the_spot():
    # three arcs of pi/3 with two cusps, all of which end up on the path
    path, status = ReedsSheppPlanner().query((0, 0, 0), (0, 0, pi))
    np.testing.assert_allclose(status.length, pi)
    for i in (1, 2):
        cusp = drive((0, 0, 0), status.segments[:i], status.seglengths[:i], 1.0)
        np.testing.assert_allclose(
            np.linalg.norm(path - np.array(cusp), axis=1).min(), 0, atol=1e-9
        )
