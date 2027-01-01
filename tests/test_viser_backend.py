"""The Viser backend: it draws each link where the robot's own kinematics has it."""

import threading
import time

import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE3, UnitQuaternion

import roboticstoolbox as rtb
from roboticstoolbox.backends import load_backend

viser = pytest.importorskip("viser")
pytest.importorskip("collada")


@pytest.fixture
def scene():
    backend = load_backend("viser")
    backend.launch(headless=True)
    yield backend
    backend.close()


@pytest.fixture
def headless(monkeypatch):
    """``plot`` launches the scene without a browser tab."""
    from roboticstoolbox.backends.Viser import Viser

    launch = Viser.launch
    monkeypatch.setattr(
        Viser, "launch", lambda self, **kw: launch(self, headless=True, **kw)
    )


def _pose(node):
    """The pose of a scene node, as a 4x4 array."""
    T = np.eye(4)
    T[:3, :3] = UnitQuaternion(node.wxyz).R
    T[:3, 3] = node.position
    return T


def _node(scene, drawing, name):
    return scene.server.scene.get_handle_by_name(f"{drawing.root.name}/{name}")


def test_links_are_where_fkine_has_them(scene):
    panda = rtb.models.Panda()
    panda.base = SE3(0.3, -0.2, 0.1) * SE3.Rz(0.5)
    q = panda.qr + 0.1
    drawing = scene.add(panda, q=q)
    scene.step()

    for link in ("panda_link1", "panda_link4", "panda_link7", "panda_hand"):
        nt.assert_allclose(
            _pose(_node(scene, drawing, link)),
            panda.fkine(q, end=link).A,
            atol=1e-9,
        )


def test_every_link_with_a_shape_is_drawn(scene):
    panda = rtb.models.Panda()
    drawing = scene.add(panda, q=panda.qr)
    scene.step()

    T = panda.fkine_all(panda.qr)
    links = [*panda.links, *panda.grippers[0].links]
    drawn = [link for link in links if link.geometry]
    assert len(drawing._links) == len(drawn) == 11
    for link in drawn:
        node = _node(scene, drawing, link.name)
        nt.assert_allclose(_pose(node), T[link.number].A, atol=1e-9)
        assert _node(scene, drawing, f"{link.name}/shape0") is not None


def test_fingers_follow_the_gripper(scene):
    panda = rtb.models.Panda()
    drawing = scene.add(panda, q=panda.qr)
    scene.step()
    before = _pose(_node(scene, drawing, "panda_leftfinger"))

    panda.grippers[0].q = [0.03, 0.03]
    scene.step()

    moved = _pose(_node(scene, drawing, "panda_leftfinger"))[:3, 3] - before[:3, 3]
    nt.assert_allclose(np.linalg.norm(moved), 0.03, atol=1e-9)


@pytest.mark.parametrize("model", [rtb.models.DH.Puma560, rtb.models.ETS.Panda])
def test_robot_without_shapes_is_frames_and_sticks(scene, model):
    robot = model()
    robot.base = SE3(0.1, 0.2, 0.3)
    drawing = scene.add(robot, q=robot.qr)
    scene.step()

    T = robot.fkine_all(robot.qr)
    assert len(drawing._frames) == len(T) == robot.nlinks + 1
    for i, frame in enumerate(drawing._frames):
        nt.assert_allclose(_pose(frame), T[i].A, atol=1e-9)

    # both are serial chains: stick k joins the origins of frames k and k+1
    sticks = drawing._lines.points
    assert sticks.shape == (len(T) - 1, 2, 3)
    for k, stick in enumerate(sticks):
        nt.assert_allclose(stick, [T[k].t, T[k + 1].t], atol=1e-6)


def test_the_gripper_of_a_robot_without_shapes_has_sticks(scene):
    panda = rtb.models.Panda()
    for link in [*panda.links, *panda.grippers[0].links]:
        link.geometry = []
    drawing = scene.add(panda, q=panda.qr)
    scene.step()

    # the hand is joined to the flange (frame 9), each finger to the hand (10)
    T = panda.fkine_all(panda.qr)
    sticks = drawing._lines.points
    assert sticks.shape == (len(T) - 1, 2, 3)
    for stick, (i, j) in zip(sticks[-3:], [(9, 10), (10, 11), (10, 12)]):
        nt.assert_allclose(stick, [T[i].t, T[j].t], atol=1e-6)


def test_shapes_are_where_they_are_in_their_link(scene):
    import spatialgeometry as sg

    robot = rtb.models.DH.Puma560()
    offset = SE3(0.1, -0.05, 0.2) * SE3.Rx(0.4) * SE3.Rz(-0.3)
    robot.links[2].geometry = [
        sg.Cuboid([0.1, 0.2, 0.3], pose=offset, color=(0.2, 0.4, 0.6, 1.0)),
        sg.Cylinder(0.05, 0.4, pose=offset, color=(0.6, 0.4, 0.2, 0.5)),
        sg.Sphere(0.1, pose=offset, color=(0.5, 0.5, 0.5, 1.0)),
    ]
    q = robot.qr + 0.2
    drawing = scene.add(robot, q=q)
    scene.step()

    link = _pose(_node(scene, drawing, robot.links[2].name))
    nt.assert_allclose(link, robot.fkine_all(q)[robot.links[2].number].A, atol=1e-9)
    box, cylinder, sphere = (
        _node(scene, drawing, f"{robot.links[2].name}/shape{k}") for k in range(3)
    )
    for shape in (box, cylinder, sphere):
        nt.assert_allclose(_pose(shape), offset.A, atol=1e-9)
    nt.assert_allclose(box.dimensions, [0.1, 0.2, 0.3])
    assert box.color == (51, 102, 153)
    assert cylinder.radius == 0.05 and cylinder.height == 0.4
    assert cylinder.opacity == 0.5
    assert sphere.radius == 0.1


def test_a_mesh_is_where_it_is_in_its_link(scene, tmp_path):
    import spatialgeometry as sg
    import trimesh

    path = tmp_path / "box.stl"
    trimesh.creation.box().export(path)
    robot = rtb.models.DH.Puma560()
    offset = SE3(0.1, -0.05, 0.2) * SE3.Ry(0.7)
    robot.links[3].geometry = [sg.Mesh(str(path), pose=offset, scale=[1, 2, 3])]
    drawing = scene.add(robot, q=robot.qr)
    scene.step()

    mesh = _node(scene, drawing, f"{robot.links[3].name}/shape0")
    nt.assert_allclose(_pose(mesh), offset.A, atol=1e-9)
    nt.assert_allclose(mesh.scale, [1, 2, 3])


def test_a_mesh_without_colors_has_the_color_of_its_shape(tmp_path):
    import trimesh

    from roboticstoolbox.backends.Viser import Viser

    path = tmp_path / "box.stl"
    trimesh.creation.box().export(path)
    glb = Viser()._mesh(str(path), (0.3, 0.6, 0.9, 1.0))

    (part,) = trimesh.load(
        trimesh.util.wrap_as_stream(glb), file_type="glb", force="scene"
    ).geometry.values()
    nt.assert_allclose(part.visual.main_color[:3], [76, 153, 230], atol=1)


def test_the_camera_sees_a_robot_on_a_mobile_base(scene):
    # its reach is a million metres, since its base joints have no limit
    robot = rtb.models.URDF.Frankie()
    scene.add(robot, q=robot.qr)
    camera = scene.server.initial_camera
    distance = np.linalg.norm(np.subtract(camera.position, camera.look_at))
    assert 1 < distance < 10


def test_a_robot_that_cannot_be_drawn_leaves_nothing(scene):
    import spatialgeometry as sg

    robot = rtb.models.DH.Puma560()
    robot.links[1].geometry = [sg.Cuboid([0.1, 0.1, 0.1]), sg.Axes(0.1)]
    with pytest.raises(TypeError, match="cannot draw a Axes"):
        scene.add(robot)
    assert scene.robots == []
    assert scene.server.scene.get_handle_by_name("/robot0") is None


def test_one_robot_in_two_configurations(scene):
    panda = rtb.models.Panda()
    first, second = scene.add(panda, q=panda.qr), scene.add(panda, q=panda.qz)
    second.q = panda.qr + 0.2
    scene.step()

    nt.assert_allclose(first.q, panda.qr)
    for drawing, q in ((first, panda.qr), (second, panda.qr + 0.2)):
        nt.assert_allclose(
            _pose(_node(scene, drawing, "panda_link7")),
            panda.fkine(q, end="panda_link7").A,
            atol=1e-9,
        )


def test_without_q_the_drawing_follows_the_robot(scene):
    robot = rtb.models.DH.Puma560()
    drawing = scene.add(robot)
    robot.q = robot.qr
    scene.step()

    nt.assert_allclose(_pose(drawing._frames[-1]), robot.fkine_all(robot.qr)[-1].A)


def test_remove_and_reset(scene):
    robot = rtb.models.DH.Puma560()
    first, second = scene.add(robot), scene.add(robot)
    scene.remove(first)
    assert scene.robots == [second]
    assert scene.server.scene.get_handle_by_name(first.root.name) is None

    scene.reset()
    assert scene.robots == []
    assert scene.server.scene.get_handle_by_name(second.root.name) is None
    scene.step()


def test_only_a_robot_in_three_dimensions_can_be_drawn(scene):
    with pytest.raises(TypeError, match="cannot draw a Planar2"):
        scene.add(rtb.models.ETS.Planar2())
    with pytest.raises(TypeError, match="cannot draw a str"):
        scene.add("robot")


def test_step_is_paced_in_real_time(scene):
    scene.add(rtb.models.DH.Puma560())
    start = time.perf_counter()
    for _ in range(5):
        scene.step(0.1)
    # each step after the first is drawn 0.1 s after the one before
    assert time.perf_counter() - start >= 0.4


def test_the_first_step_waits_for_a_browser_tab(monkeypatch):
    import msgspec
    import websockets.sync.client
    from viser._messages import ViewerCameraMessage

    from roboticstoolbox.backends import Viser as module

    opened = []
    monkeypatch.setattr(module.webbrowser, "open", opened.append)
    monkeypatch.setattr(module, "_LOAD_TIME", 0)
    scene = load_backend("viser")
    scene.launch()
    try:
        scene.add(rtb.models.DH.Puma560())
        # the tab is opened by the first step, once there is a robot to show
        assert opened == []
        stepped = threading.Event()
        thread = threading.Thread(
            target=lambda: (scene.step(), stepped.set()), daemon=True
        )
        thread.start()
        assert not stepped.wait(0.5)
        assert opened == [f"http://127.0.0.1:{scene.server.get_port()}"]

        # be a browser tab: connect, and say where the camera is, which a tab
        # does once it shows the scene.  This is Viser's own protocol, and may
        # need to change with a new release of Viser.
        with websockets.sync.client.connect(
            f"ws://127.0.0.1:{scene.server.get_port()}",
            subprotocols=[f"viser-v{viser.__version__}"],
        ) as tab:
            assert not stepped.wait(0.5)
            camera = ViewerCameraMessage(
                wxyz=(1, 0, 0, 0),
                position=(2, 2, 1),
                fov=1.0,
                near=0.01,
                far=100,
                image_height=480,
                image_width=640,
                look_at=(0, 0, 0),
                up_direction=(0, 0, 1),
            )
            tab.send(msgspec.msgpack.encode(camera.as_serializable_dict()))
            assert stepped.wait(10)
        thread.join()
    finally:
        scene.close()


def test_plot_a_pose(headless):
    panda = rtb.models.Panda()
    scene = panda.plot(panda.qr, backend="viser")
    try:
        (drawing,) = scene.robots
        nt.assert_allclose(drawing.q, panda.qr)
        nt.assert_allclose(
            _pose(_node(scene, drawing, "panda_link7")),
            panda.fkine(panda.qr, end="panda_link7").A,
            atol=1e-9,
        )
    finally:
        scene.close()


@pytest.mark.parametrize(
    "model", [rtb.models.Panda, rtb.models.DH.Puma560, rtb.models.ETS.Panda]
)
def test_plot_a_trajectory(headless, model):
    robot = model()
    qt = rtb.jtraj(robot.qz, robot.qr, 5)
    start = time.perf_counter()
    scene = robot.plot(qt.q, backend="viser", dt=0.05)
    try:
        # the steps after the first are paced in real time
        assert time.perf_counter() - start >= 4 * 0.05
        (drawing,) = scene.robots
        nt.assert_allclose(drawing.q, robot.qr)
        T = robot.fkine_all(robot.qr)
        if drawing._frames:
            nt.assert_allclose(_pose(drawing._frames[-1]), T[-1].A, atol=1e-9)
        else:
            node, i = drawing._links[-1]
            nt.assert_allclose(_pose(node), T[i].A, atol=1e-9)
    finally:
        scene.close()


def test_plot_adds_to_a_scene(headless):
    # as in the plot docstring: a color, and an option for PyPlot, which is ignored
    puma = rtb.models.DH.Puma560()
    scene = puma.plot(puma.qr, backend="viser", color="gray")
    try:
        puma.plot(puma.qz, env=scene, color="red", name=False)
        first, second = scene.robots
        nt.assert_allclose(first.q, puma.qr)
        nt.assert_allclose(second.q, puma.qz)
        nt.assert_array_equal(np.reshape(second._lines.colors, (-1, 3))[0], [255, 0, 0])
    finally:
        scene.close()


def test_hold_keeps_the_server_up_until_ctrl_c(scene):
    import _thread

    up = []

    def ctrl_c():
        up.append(scene.server is not None)
        _thread.interrupt_main()

    threading.Timer(0.5, ctrl_c).start()
    scene.hold()
    assert up == [True]
    assert scene.server is None


def test_restart_starts_an_empty_scene(scene):
    scene.add(rtb.models.DH.Puma560())
    before = scene.server
    scene.restart()
    assert scene.server is not before
    assert scene.robots == []
    assert scene.server.scene.get_handle_by_name("/robot0") is None
    assert scene.headless
