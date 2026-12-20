"""A one-joint robot through every rigid-body dynamics entry point.

The three inverse dynamics implementations (the compiled ``DHRobot.rne``, the
Python ``DHRobot.rne_python`` and the ET-based ``Robot.rne``) are checked
against the closed form for a pendulum: a rod swinging in a vertical plane,
gravity along -y, centre of mass ``lc`` from the joint.
"""

import numpy as np
import numpy.testing as npt
import pytest

import roboticstoolbox as rtb
from roboticstoolbox import ET, ERobot, Link

G = 9.81
M, LC, IZZ = 1.3, 0.5, 0.2
Q, QD, QDD, TAU = 0.3, -0.8, 0.7, 1.0

INERTIA = M * LC**2 + IZZ
GRAVLOAD = M * G * LC * np.cos(Q)


def _dh() -> rtb.DHRobot:
    link = rtb.RevoluteDH(a=1, m=M, r=[LC - 1, 0, 0], I=np.diag([0, 0, IZZ]))
    return rtb.DHRobot([link], gravity=[0, -G, 0])


def _ets() -> ERobot:
    link = Link(ET.Rz(), m=M, r=[LC, 0, 0], I=np.diag([0, 0, IZZ]))
    return ERobot([link], gravity=[0, -G, 0])


@pytest.fixture(params=["DHRobot.rne", "DHRobot.rne_python", "Robot.rne"])
def rne(request):
    """The three RNE implementations, as functions of (q, qd, qdd)."""
    if request.param == "DHRobot.rne":
        return _dh().rne
    if request.param == "DHRobot.rne_python":
        return _dh().rne_python
    return _ets().rne


@pytest.fixture(params=["DHRobot", "ERobot"])
def robot(request):
    return _dh() if request.param == "DHRobot" else _ets()


def test_rne(rne) -> None:
    tau = rne([Q], [QD], [QDD])
    assert tau.shape == (1,)
    npt.assert_allclose(tau, [INERTIA * QDD + GRAVLOAD], atol=1e-12)


def test_rne_trajectory(rne) -> None:
    q = np.array([[0.3], [0.4], [0.5]])
    tau = rne(q, np.full((3, 1), QD), np.full((3, 1), QDD))
    assert tau.shape == (3, 1)
    npt.assert_allclose(
        tau[:, 0], INERTIA * QDD + M * G * LC * np.cos(q[:, 0]), atol=1e-12
    )


def test_gravload(robot) -> None:
    npt.assert_allclose(robot.gravload([Q]), [GRAVLOAD], atol=1e-12)


def test_inertia(robot) -> None:
    M_ = robot.inertia([Q])
    assert M_.shape == (1, 1)
    npt.assert_allclose(M_, [[INERTIA]], atol=1e-12)


def test_coriolis(robot) -> None:
    C = robot.coriolis([Q], [QD])
    assert C.shape == (1, 1)
    npt.assert_allclose(C, [[0]], atol=1e-12)


def test_itorque(robot) -> None:
    npt.assert_allclose(robot.itorque([Q], [QDD]), [INERTIA * QDD], atol=1e-12)


def test_accel(robot) -> None:
    qdd = robot.accel([Q], [0.0], [TAU])
    npt.assert_allclose(qdd, [(TAU - GRAVLOAD) / INERTIA], atol=1e-12)


def test_accel_trajectory(robot) -> None:
    qdd = robot.accel(np.full((2, 1), Q), np.zeros((2, 1)), np.full((2, 1), TAU))
    assert qdd.shape == (2, 1)
    npt.assert_allclose(qdd[:, 0], (TAU - GRAVLOAD) / INERTIA, atol=1e-12)
