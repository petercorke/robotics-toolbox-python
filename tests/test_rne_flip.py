"""Inverse dynamics must honour a joint's flip (#1011).

A flipped joint moves in the negative direction of its axis, as ``fkine`` and
the Jacobians already assume.  The generalised force for its joint coordinate
therefore changes sign.  Motor inertia and friction stay in joint coordinates,
so Coulomb friction uses ``Tc[0]`` whenever the joint velocity is positive.
"""

import io

import numpy as np
import numpy.testing as npt
import pytest
from spatialmath import SE3

import roboticstoolbox as rtb
from roboticstoolbox import ET, ERobot, Link
from roboticstoolbox.models.URDF.URDFRobot import URDF_file
from roboticstoolbox.robot.frne import _C_AVAILABLE

G = 9.81


def _rne(robot, method, *args, **kwargs):
    return getattr(robot, method)(*args, **kwargs)


# --------------------------------------------------------------------------- #
# Closed-form pendulum and slider


@pytest.mark.parametrize("method", ["rne", "rne_python"])
@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_dh_pendulum(method: str, mdh: bool, flip: bool) -> None:
    # A rod in the xy-plane, centre of mass 0.5 from the joint, gravity along
    # -y.  The link angle is -q for a flipped joint, so the centre of mass is
    # at height 0.5 sin(+-q), and gravload = dU/dq = +-m g 0.5 cos(q).
    m, lc, Izz = 1.3, 0.5, 0.2
    I = np.diag([0, 0, Izz])
    if mdh:
        link = rtb.RevoluteMDH(flip=flip, m=m, r=[lc, 0, 0], I=I)
    else:
        link = rtb.RevoluteDH(a=1, flip=flip, m=m, r=[lc - 1, 0, 0], I=I)
    robot = rtb.DHRobot([link], gravity=[0, -G, 0])
    sign = -1 if flip else 1
    q, qd, qdd = 0.3, -0.8, 0.7

    tau = _rne(robot, method, [q], [qd], [qdd])

    expected = (m * lc**2 + Izz) * qdd + sign * m * G * lc * np.cos(q)
    npt.assert_allclose(tau, [expected], atol=1e-12)
    npt.assert_allclose(
        robot.gravload([q]), [sign * m * G * lc * np.cos(q)], atol=1e-12
    )


@pytest.mark.parametrize("method", ["rne", "rne_python"])
@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_dh_vertical_slider(method: str, mdh: bool, flip: bool) -> None:
    # A point mass on a vertical prismatic joint, gravity along -z.  Its
    # height is +-q2, so the joint force is m qdd2 +- m g.  The massless first
    # joint turns about the same vertical axis and carries no torque.  It is
    # there because the compiled path mishandles a prismatic first joint,
    # flipped or not, which is a separate problem.
    m = 2.0
    if mdh:
        links = [rtb.RevoluteMDH(), rtb.PrismaticMDH(flip=flip, m=m, qlim=[-1, 1])]
    else:
        links = [rtb.RevoluteDH(), rtb.PrismaticDH(flip=flip, m=m, qlim=[-1, 1])]
    robot = rtb.DHRobot(links, gravity=[0, 0, -G])
    sign = -1 if flip else 1

    tau = _rne(robot, method, [0.5, 0.3], [-0.6, 0.4], [0.2, 0.7])

    npt.assert_allclose(tau, [0, m * 0.7 + sign * m * G], atol=1e-12)


@pytest.mark.parametrize("flip", [False, True])
def test_ets_pendulum(flip: bool) -> None:
    m, lc, Izz = 1.3, 0.5, 0.2
    link = Link(ET.Rz(flip=flip), m=m, r=[lc, 0, 0], I=np.diag([0, 0, Izz]))
    robot = ERobot([link], gravity=[0, -G, 0])
    sign = -1 if flip else 1
    q, qd, qdd = 0.3, -0.8, 0.7

    expected = (m * lc**2 + Izz) * qdd + sign * m * G * lc * np.cos(q)
    npt.assert_allclose(robot.rne([q], [qd], [qdd]), [expected], atol=1e-12)


URDF = """<?xml version="1.0"?>
<robot name="one_joint">
  <link name="base"/>
  <link name="arm">
    <inertial>
      <origin xyz="{com}"/>
      <mass value="1.3"/>
      <inertia ixx="0" iyy="0" izz="0.2" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="j1" type="{kind}">
    <parent link="base"/>
    <child link="arm"/>
    <axis xyz="{axis}"/>
    <limit lower="-3" upper="3" effort="10" velocity="1"/>
  </joint>
</robot>
"""


def _urdf_robot(kind: str, axis: str, com: str) -> rtb.Robot:
    links, _, _ = URDF_file(io.StringIO(URDF.format(kind=kind, axis=axis, com=com)))
    return rtb.Robot(links, gravity=[0, -G, 0])


@pytest.mark.parametrize("axis, sign", [("0 0 1", 1), ("0 0 -1", -1)])
def test_urdf_pendulum(axis: str, sign: int) -> None:
    robot = _urdf_robot("revolute", axis, "0.5 0 0")
    assert robot.links[1].isflip == (sign < 0)
    q, qd, qdd = 0.3, -0.8, 0.7

    expected = (1.3 * 0.5**2 + 0.2) * qdd + sign * 1.3 * G * 0.5 * np.cos(q)
    npt.assert_allclose(robot.rne([q], [qd], [qdd]), [expected], atol=1e-12)


@pytest.mark.parametrize("axis, sign", [("0 1 0", 1), ("0 -1 0", -1)])
def test_urdf_vertical_slider(axis: str, sign: int) -> None:
    robot = _urdf_robot("prismatic", axis, "0 0 0")

    tau = robot.rne([0.3], [0.4], [0.7])

    npt.assert_allclose(tau, [1.3 * 0.7 + sign * 1.3 * G], atol=1e-12)


# --------------------------------------------------------------------------- #
# Random robots: a flipped robot at q is its unflipped twin at S q, with
# S = diag(+-1), so its joint forces are S tau(S q, S qd, S qdd) and its
# inertia matrix is S M(S q) S.


def _dh_params(rng: np.random.Generator, n: int) -> list[dict]:
    # The first joint is revolute: the compiled path disagrees with
    # rne_python when the first joint is prismatic, flipped or not, which is
    # a separate problem.
    params = []
    for j in range(n):
        prismatic = j > 0 and rng.random() < 0.4
        A = rng.normal(size=(3, 3))
        p = {
            "prismatic": prismatic,
            "alpha": rng.uniform(-np.pi, np.pi),
            "a": rng.uniform(-1, 1),
            "offset": rng.uniform(-1, 1),
            "m": rng.uniform(0.5, 2),
            "r": rng.uniform(-0.5, 0.5, 3),
            "I": A @ A.T / 10,
            "Jm": rng.uniform(0, 0.2),
            "G": rng.choice([-1, 1]) * rng.uniform(1, 3),
            "B": rng.uniform(0, 0.5),
        }
        if prismatic:
            p["theta"] = rng.uniform(-np.pi, np.pi)
        else:
            p["d"] = rng.uniform(-1, 1)
        params.append(p)
    return params


def _dh_robot(params: list[dict], flips, mdh: bool, **kwargs) -> rtb.DHRobot:
    links = []
    for p, flip in zip(params, flips):
        p = dict(p)
        if p.pop("prismatic"):
            cls = rtb.PrismaticMDH if mdh else rtb.PrismaticDH
            p["qlim"] = [-1, 1]
        else:
            cls = rtb.RevoluteMDH if mdh else rtb.RevoluteDH
        links.append(cls(flip=bool(flip), **p, **kwargs))
    return rtb.DHRobot(links, gravity=[0.4, -1.1, -G])


def _flips(rng: np.random.Generator, n: int) -> np.ndarray:
    flips = rng.random(n) < 0.5
    flips[rng.integers(n)] = True
    return flips


SEEDS = range(6)


@pytest.mark.parametrize("method", ["rne", "rne_python"])
@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_dh_flipped_twin(method: str, mdh: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    params = _dh_params(rng, n)
    flips = _flips(rng, n)
    robot = _dh_robot(params, flips, mdh)
    twin = _dh_robot(params, [False] * n, mdh)
    S = np.where(flips, -1.0, 1.0)
    q, qd, qdd = (rng.uniform(-1, 1, (3, n)) for _ in range(3))

    npt.assert_allclose(
        _rne(robot, method, q, qd, qdd),
        S * _rne(twin, method, S * q, S * qd, S * qdd),
        atol=1e-10,
    )


@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_dh_flipped_twin_dynamics(mdh: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    params = _dh_params(rng, n)
    flips = _flips(rng, n)
    robot = _dh_robot(params, flips, mdh)
    twin = _dh_robot(params, [False] * n, mdh)
    S = np.where(flips, -1.0, 1.0)
    q, qd, qdd, tau = (rng.uniform(-1, 1, n) for _ in range(4))

    npt.assert_allclose(robot.gravload(q), S * twin.gravload(S * q), atol=1e-10)
    npt.assert_allclose(
        robot.inertia(q), np.diag(S) @ twin.inertia(S * q) @ np.diag(S), atol=1e-10
    )
    npt.assert_allclose(
        robot.coriolis(q, qd),
        np.diag(S) @ twin.coriolis(S * q, S * qd) @ np.diag(S),
        atol=1e-10,
    )
    npt.assert_allclose(
        robot.itorque(q, qdd), S * twin.itorque(S * q, S * qdd), atol=1e-10
    )
    npt.assert_allclose(
        robot.accel(q, qd, tau), S * twin.accel(S * q, S * qd, S * tau), atol=1e-10
    )


def _ets_robot(rng: np.random.Generator, n: int, flips) -> ERobot:
    axes = [ET.Rx, ET.Ry, ET.Rz, ET.tx, ET.ty, ET.tz]
    links = []
    for flip in flips:
        joint = axes[rng.integers(len(axes))]
        A = rng.normal(size=(3, 3))
        ets = (
            ET.tx(rng.uniform(-1, 1))
            * ET.ty(rng.uniform(-1, 1))
            * ET.Rx(rng.uniform(-np.pi, np.pi))
            * ET.Ry(rng.uniform(-np.pi, np.pi))
            * joint(flip=bool(flip))
        )
        links.append(
            Link(ets, m=rng.uniform(0.5, 2), r=rng.uniform(-0.5, 0.5, 3), I=A @ A.T)
        )
    for link in links:
        link.Jm = rng.uniform(0, 0.2)
        link.G = rng.choice([-1, 1]) * rng.uniform(1, 3)
        link.B = rng.uniform(0, 0.5)
    return ERobot(links, gravity=[0.4, -1.1, -G])


@pytest.mark.parametrize("seed", SEEDS)
def test_ets_flipped_twin(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    flips = _flips(rng, n)
    robot = _ets_robot(np.random.default_rng(seed + 100), n, flips)
    twin = _ets_robot(np.random.default_rng(seed + 100), n, [False] * n)
    S = np.where(flips, -1.0, 1.0)
    q, qd, qdd = (rng.uniform(-1, 1, (3, n)) for _ in range(3))

    npt.assert_allclose(
        robot.rne(q, qd, qdd), S * twin.rne(S * q, S * qd, S * qdd), atol=1e-10
    )
    npt.assert_allclose(
        robot.inertia(q[0]),
        np.diag(S) @ twin.inertia(S * q[0]) @ np.diag(S),
        atol=1e-10,
    )


# --------------------------------------------------------------------------- #
# Independent check: gravload is the gradient of the potential energy, which
# is computed from fkine and so already honours flip.


def _potential(robot, q: np.ndarray) -> float:
    g = np.asarray(robot.gravity)
    if isinstance(robot, rtb.DHRobot):
        frames = robot.fkine_all(q)[1:]  # the first frame is the base
    else:
        frames = [robot.fkine(q, end=link) for link in robot.links]
    return -sum(
        link.m * g @ np.ravel(T * link.r) for link, T in zip(robot.links, frames)
    )


def _check_gravload_is_gradient(robot, q: np.ndarray) -> None:
    h = 1e-6
    dU = [
        (_potential(robot, q + h * e) - _potential(robot, q - h * e)) / (2 * h)
        for e in np.eye(robot.n)
    ]
    npt.assert_allclose(robot.gravload(q), dU, atol=1e-6)


@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_dh_gravload_is_potential_gradient(mdh: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    robot = _dh_robot(_dh_params(rng, n), _flips(rng, n), mdh)
    _check_gravload_is_gradient(robot, rng.uniform(-1, 1, n))


@pytest.mark.parametrize("seed", SEEDS)
def test_ets_gravload_is_potential_gradient(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    robot = _ets_robot(rng, n, _flips(rng, n))
    _check_gravload_is_gradient(robot, rng.uniform(-1, 1, n))


# --------------------------------------------------------------------------- #
# Friction and the compiled path


@pytest.mark.parametrize("method", ["rne", "rne_python"])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("qd", [0.5, -0.5])
def test_friction_is_in_joint_coordinates(method: str, flip: bool, qd: float) -> None:
    # Puma560 joint 1 values.  The friction torque depends on the sign of the
    # joint velocity, not on the direction of the axis.
    link = rtb.RevoluteDH(
        a=1, flip=flip, m=1, r=[-0.5, 0, 0], B=1.48e-3, Tc=[0.395, -0.435], G=-62.6
    )
    robot = rtb.DHRobot([link], gravity=[0, 0, 0])

    friction = _rne(robot, method, [0.3], [qd], [0]) - _rne(
        robot.nofriction(True, True), method, [0.3], [qd], [0]
    )

    npt.assert_allclose(friction, -robot.friction([qd]), rtol=1e-12)
    Tc = 0.395 if qd > 0 else -0.435
    npt.assert_allclose(friction, [62.6**2 * 1.48e-3 * qd + 62.6 * Tc], rtol=1e-12)


@pytest.mark.skipif(not _C_AVAILABLE, reason="compiled _frne_c extension not built")
@pytest.mark.parametrize("mdh", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_compiled_matches_python_with_flip(
    mdh: bool, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    robot = _dh_robot(_dh_params(rng, n), _flips(rng, n), mdh, Tc=[0.4, -0.1])
    robot.base = SE3.Rx(0.3) * SE3.Ry(-0.2) * SE3.Trans(0.1, 0.2, 0.3)
    q, qd, qdd = (rng.uniform(-1, 1, (4, n)) for _ in range(3))
    fext = rng.uniform(-1, 1, 6)

    python = robot.rne_python(q, qd, qdd, fext=fext, base_wrench=True)

    def no_fallback(*args, **kwargs):
        raise AssertionError("rne() fell back to rne_python()")

    monkeypatch.setattr(robot, "rne_python", no_fallback)
    compiled = robot.rne(q, qd, qdd, fext=fext, base_wrench=True)

    for actual, expected in zip(compiled, python):
        npt.assert_allclose(actual, expected, atol=1e-10)
