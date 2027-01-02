"""The MuJoCo backend: it draws each link where the robot's own kinematics has it."""

import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE3

import roboticstoolbox as rtb
from roboticstoolbox.backends import load_backend

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("trimesh")
pytest.importorskip("collada")


@pytest.fixture
def scene():
    backend = load_backend("mujoco")
    backend.launch(headless=True)
    yield backend
    backend.close()


def _pose(scene, body):
    data = scene.data.body(body)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = data.xmat.reshape(3, 3), data.xpos
    return T


def _headless(monkeypatch):
    from roboticstoolbox.backends.mujoco import MuJoCo

    launch = MuJoCo.launch
    monkeypatch.setattr(
        MuJoCo, "launch", lambda self, **kw: launch(self, headless=True, **kw)
    )


def test_links_are_where_fkine_has_them(scene):
    panda = rtb.models.Panda()
    panda.base = SE3(0.3, -0.2, 0.1) * SE3.Rz(0.5)
    q = panda.qr + 0.1
    scene.add(panda, q=q)
    scene.step()

    for link in ("panda_link1", "panda_link4", "panda_link7", "panda_hand"):
        nt.assert_allclose(
            _pose(scene, f"robot0/{link}"), panda.fkine(q, end=link).A, atol=1e-9
        )


def test_fingers_follow_the_gripper(scene):
    panda = rtb.models.Panda()
    scene.add(panda, q=panda.qr)
    scene.step()
    before = _pose(scene, "robot0/panda_leftfinger")

    panda.grippers[0].q = [0.03, 0.03]
    scene.step()

    moved = _pose(scene, "robot0/panda_leftfinger")[:3, 3] - before[:3, 3]
    nt.assert_allclose(np.linalg.norm(moved), 0.03, atol=1e-9)


@pytest.mark.parametrize("model", [rtb.models.DH.Puma560, rtb.models.ETS.Panda])
def test_robot_without_shapes_is_sticks_between_its_frames(scene, model):
    robot = model()
    drawing = scene.add(robot, q=robot.qr)
    scene.step()

    origins = robot.fkine_all(robot.qr).t
    assert drawing._sticks
    for name, i, j in drawing._sticks:
        T = _pose(scene, name)
        half = scene.model.body(name).geomadr[0]
        length = scene.model.geom_size[half][1]
        nt.assert_allclose(T[:3, 3] - length * T[:3, 2], origins[i], atol=1e-9)
        nt.assert_allclose(T[:3, 3] + length * T[:3, 2], origins[j], atol=1e-9)


def test_one_robot_in_two_configurations(scene):
    panda = rtb.models.Panda()
    first, second = scene.add(panda, q=panda.qr), scene.add(panda, q=panda.qz)
    second.q = panda.qr + 0.2
    scene.step()

    nt.assert_allclose(first.q, panda.qr)
    for i, q in enumerate((panda.qr, panda.qr + 0.2)):
        nt.assert_allclose(
            _pose(scene, f"robot{i}/panda_link7"),
            panda.fkine(q, end="panda_link7").A,
            atol=1e-9,
        )


def test_without_q_the_drawing_follows_the_robot(scene):
    panda = rtb.models.Panda()
    scene.add(panda)
    panda.q = panda.qr
    scene.step()

    expected = panda.fkine(panda.qr, end="panda_link7").A
    nt.assert_allclose(_pose(scene, "robot0/panda_link7"), expected, atol=1e-9)


def test_remove_and_reset(scene):
    puma = rtb.models.DH.Puma560()
    first = scene.add(puma, q=puma.qr)
    second = scene.add(puma, q=puma.qz)
    scene.remove(first)
    assert scene.robots == [second]
    scene.reset()
    assert scene.robots == [] and scene.model.nmocap == 0


def test_planar_robot_is_refused(scene):
    with pytest.raises(TypeError, match="cannot draw"):
        scene.add(rtb.models.ETS.Planar2())


@pytest.mark.parametrize("steps", [1, 5])
def test_plot(monkeypatch, steps):
    _headless(monkeypatch)
    panda = rtb.models.Panda()
    q = rtb.jtraj(panda.qz, panda.qr, steps).q if steps > 1 else panda.qr
    env = panda.plot(q, backend="mujoco")

    nt.assert_allclose(env.robots[0].q, panda.qr)


def test_getframe_shows_the_robot(scene):
    try:
        empty = scene.getframe(160, 120)
    except (RuntimeError, ImportError, AttributeError, mujoco.FatalError) as err:
        pytest.skip(f"no OpenGL here: {err}")
    panda = rtb.models.Panda()
    scene.add(panda, q=panda.qr)
    frame = scene.getframe(160, 120)

    assert frame.size == (160, 120)
    assert frame != empty


def test_plot_saves_a_movie(monkeypatch, tmp_path):
    from PIL import Image

    from roboticstoolbox.backends.mujoco import MuJoCo

    _headless(monkeypatch)
    colors = iter(("red", "green", "blue"))
    monkeypatch.setattr(
        MuJoCo, "getframe", lambda self: Image.new("RGB", (8, 8), next(colors))
    )
    puma = rtb.models.DH.Puma560()
    movie = tmp_path / "puma.gif"
    puma.plot(rtb.jtraj(puma.qz, puma.qr, 3).q, backend="mujoco", movie=str(movie))

    assert Image.open(movie).n_frames == 3
