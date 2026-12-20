"""
Pose graph optimization on a graph small enough to know the answer: that the
optimizer recovers the true poses, that it does not increase the cost, and that
the Jacobians of an edge agree with finite differences.
"""

import tempfile
from pathlib import Path

import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE2

from roboticstoolbox import PoseGraph
from roboticstoolbox.mobile.PoseGraph import PGEdge, PGVertex

# the poses of a vehicle that drives around a square, with a loop closure at the end
TRUE = [
    SE2(0, 0, 0),
    SE2(4, 0, np.pi / 2),
    SE2(4, 4, np.pi),
    SE2(0, 4, -np.pi / 2),
]


def g2o(initial, edges, info=(1, 0, 0, 1, 0, 1)):
    """Text of a g2o file with the given initial poses and (i, j, measurement) edges"""
    lines = [f"VERTEX_SE2 {k} {x} {y} {t}" for k, (x, y, t) in enumerate(initial)]
    for i, j, (x, y, t) in edges:
        lines.append(f"EDGE_SE2 {i} {j} {x} {y} {t} " + " ".join(map(str, info)))
    return "\n".join(lines) + "\n"


def square(drift):
    """A graph of the square with exact measurements and perturbed initial poses"""
    edges = [
        (i, j, (TRUE[i].inv() * TRUE[j]).xyt())
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]
    ]
    initial = [TRUE[0].xyt()] + [
        p.xyt() + drift * (k + 1) for k, p in enumerate(TRUE[1:])
    ]
    path = Path(tempfile.mkdtemp()) / "square.g2o"
    path.write_text(g2o(initial, edges))
    return PoseGraph(str(path))


def poses(pg):
    return np.array([pg.pose(i) for i in range(pg.graph.n)])


def test_the_optimizer_recovers_the_true_poses():
    pg = square(np.array([0.3, -0.2, 0.1]))
    truth = np.array([p.xyt() for p in TRUE])
    assert np.abs(poses(pg) - truth).max() > 0.5  # it starts well away from them

    pg.optimize(iterations=20)

    nt.assert_allclose(poses(pg), truth, atol=1e-6)


def test_the_first_pose_is_not_moved():
    pg = square(np.array([0.3, -0.2, 0.1]))

    pg.optimize(iterations=20)

    nt.assert_allclose(pg.pose(0), TRUE[0].xyt(), atol=1e-12)


def test_the_cost_does_not_increase_and_ends_at_zero():
    pg = square(np.array([0.3, -0.2, 0.1]))

    costs = [pg.linearize_and_solve() for _ in range(10)]

    assert all(b <= a + 1e-12 for a, b in zip(costs, costs[1:]))
    assert costs[0] > 1
    assert costs[-1] == pytest.approx(0, abs=1e-12)


def test_angles_are_kept_in_range():
    pg = square(np.array([0.3, -0.2, 0.1]))

    pg.optimize(iterations=20)

    assert np.all(np.abs(poses(pg)[:, 2]) <= np.pi)


def test_optimize_with_the_graph_already_optimal_changes_nothing():
    pg = square(np.zeros(3))
    before = poses(pg)

    pg.optimize(iterations=3)

    nt.assert_allclose(poses(pg), before, atol=1e-12)


def test_the_jacobians_of_an_edge_agree_with_finite_differences():
    pg = square(np.array([0.3, -0.2, 0.1]))
    edge = next(e for e in pg.graph.edges() if isinstance(e, PGEdge))
    vi, vj = edge.endpoints
    assert isinstance(vi, PGVertex) and isinstance(vj, PGVertex)

    e0, A, B = edge.linear_factors()

    h = 1e-6
    for vertex, J in ((vi, A), (vj, B)):
        for k in range(3):
            vertex.coord[k] += h
            e_plus = edge.linear_factors()[0]
            vertex.coord[k] -= 2 * h
            e_minus = edge.linear_factors()[0]
            vertex.coord[k] += h
            nt.assert_allclose((e_plus - e_minus) / (2 * h), J[:, k], atol=1e-5)
    nt.assert_allclose(edge.linear_factors()[0], e0)
