"""
Draw robots with `MuJoCo <https://mujoco.org>`_.

MuJoCo is only the display here: the Toolbox works out where each link is, and
MuJoCo's own simulation is not run.  That is why any robot can be drawn, without a
model of it in MuJoCo's format.
"""

from __future__ import annotations

import atexit
import threading
import time
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from roboticstoolbox.backends.Connector import Connector
from roboticstoolbox.tools.types import ArrayLike, NDArray

_STICK_RADIUS = 0.02
_STICK_COLOR = (0.9, 0.4, 0.1, 1.0)


class RobotDrawing:
    """
    One drawing of a robot in the scene, which :meth:`MuJoCo.add` returns

    :param robot: the robot to draw, which is not changed
    :param q: joint configuration to draw it in, or None to follow ``robot.q``
    """

    def __init__(self, robot: Any, q: ArrayLike | None = None) -> None:
        self.robot = robot
        self._q = None if q is None else np.array(q, dtype=float)
        # what moves: the name of a body, and the number of the link frame it is at
        self._links: list[tuple[str, int]] = []
        # for a robot without shapes: a body, and the two frames that it joins
        self._sticks: list[tuple[str, int, int]] = []

    @property
    def q(self) -> NDArray:
        """The joint configuration that is drawn.  Setting it moves only this drawing."""
        return self.robot.q if self._q is None else self._q

    @q.setter
    def q(self, q: ArrayLike) -> None:
        self._q = np.array(q, dtype=float)

    def _frames(self) -> NDArray:
        return np.array([T.A for T in self.robot.fkine_all(self.q)])


class MuJoCo(Connector):
    """
    MuJoCo as a graphical backend

    ``robot.plot(q, backend="mujoco")`` shows the robot in MuJoCo's viewer.  A robot
    with shapes, such as one from a URDF file, is drawn with them, and any other as
    sticks that join its link frames.

    .. rubric:: Notes

    - The window opens at the first :meth:`step`.
    - :meth:`getframe` needs OpenGL.  On a Linux machine without a display, set the
      environment variable ``MUJOCO_GL`` to ``egl`` or ``osmesa`` first.
    - On macOS the viewer needs the script to be run by ``mjpython``, which comes with
      MuJoCo.

    .. versionadded:: 1.7.0
    """

    supports_teach = False
    supports_movie = True

    def __init__(self) -> None:
        self.robots: list[RobotDrawing] = []
        self.name = ""
        self.headless = False
        self._viewer: Any = None
        self._viewer_threads: set[threading.Thread] = set()
        self._meshes: dict[tuple[str, bytes], list[tuple[NDArray, NDArray, Any]]] = {}

    def launch(
        self,
        name: str = "Robotics Toolbox",
        limits: ArrayLike | None = None,
        fig: str | None = None,
        headless: bool = False,
    ) -> None:
        """
        Start with an empty scene

        :param name: name of the scene
        :param limits: not used, for compatibility with other backends
        :param fig: not used, for compatibility with other backends
        :param headless: do not open a window, for use with :meth:`getframe`
        """
        self.name = name
        self.headless = headless
        self.reset()

    def add(
        self, ob: Any, readonly: bool = False, q: ArrayLike | None = None
    ) -> RobotDrawing:
        """
        Add a robot to the scene

        :param ob: the robot
        :param readonly: not used, the robot is never changed
        :param q: joint configuration to draw the robot in.  By default the drawing
            follows ``ob.q``
        :raises TypeError: ``ob`` is not a robot that moves in three dimensions
        :returns: the drawing, whose ``q`` can be set to move it
        """
        if not hasattr(ob, "fkine_all") or ob.fkine_all(ob.q).A[0].shape != (4, 4):
            raise TypeError(f"the MuJoCo backend cannot draw a {type(ob).__name__}")
        drawing = RobotDrawing(ob, q)
        self.robots.append(drawing)
        self._build()
        return drawing

    def remove(self, drawing: RobotDrawing) -> None:
        """
        Remove a robot from the scene

        :param drawing: what :meth:`add` returned
        """
        self.robots.remove(drawing)
        self._build()

    def step(self, dt: float = 0.05) -> None:
        """
        Draw each robot in its current configuration

        :param dt: time to wait afterwards, if there is a window
        """
        if self.headless:
            self._pose()
            return
        if self._viewer is None:
            self._open()
        if self._viewer.is_running():
            with self._viewer.lock():
                self._pose()
            self._viewer.sync()
            time.sleep(dt)

    def getframe(self, width: int = 640, height: int = 480) -> Image.Image:
        """
        A picture of the scene, which does not need a window

        :param width: width of the picture in pixels
        :param height: height of the picture in pixels
        :returns: the picture
        """
        self._pose()
        camera = mujoco.MjvCamera()
        self._look(camera)
        with mujoco.Renderer(self.model, height, width) as renderer:
            renderer.update_scene(self.data, camera)
            return Image.fromarray(renderer.render())

    def reset(self) -> None:
        """Remove every robot from the scene."""
        self.robots = []
        self._build()

    def restart(self) -> None:
        """Close the window, and start with an empty scene."""
        self.launch(self.name, headless=self.headless)

    def close(self) -> None:
        """Close the window."""
        if self._viewer is not None:
            atexit.unregister(self.close)
            self._viewer.close()
            self._viewer = None
            for thread in self._viewer_threads:
                thread.join(timeout=5)

    def hold(self) -> None:
        """Wait until the window is closed."""
        while self._viewer is not None and self._viewer.is_running():
            time.sleep(0.05)

    def _open(self) -> None:
        from mujoco import viewer

        self._pose()
        before = set(threading.enumerate())
        self._viewer = viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False
        )
        self._look(self._viewer.cam)
        # MuJoCo does not wait for the threads of its viewer, and Python can crash or
        # hang if it exits while they are drawing
        self._viewer_threads = set(threading.enumerate()) - before
        atexit.register(self.close)

    # A compiled MuJoCo model has a fixed set of bodies, so the scene is made again when
    # a robot is added or removed.  Each body is a "mocap" body, one that stays where it
    # is put.

    def _build(self) -> None:
        self.close()
        spec = mujoco.MjSpec()
        spec.modelname = self.name
        # room for pictures of up to 4K
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 3840, 2160
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2, 2, 0.05],
            rgba=[0.8, 0.85, 0.9, 1],
        )
        for i, drawing in enumerate(self.robots):
            self._add_robot(spec, f"robot{i}", drawing)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._pose()

    def _add_robot(self, spec: Any, name: str, drawing: RobotDrawing) -> None:
        drawing._links, drawing._sticks = [], []
        robot = drawing.robot
        links = [*robot.links, *(k for g in robot.grippers for k in g.links)]
        for link in links:
            if getattr(link, "geometry", None):
                body = spec.worldbody.add_body(name=f"{name}/{link.name}", mocap=True)
                for shape in link.geometry:
                    self._add_shape(spec, body, shape)
                drawing._links.append((body.name, link.number))
        if drawing._links:
            return

        origins = drawing._frames()[:, :3, 3]
        for i, length in enumerate(np.linalg.norm(np.diff(origins, axis=0), axis=1)):
            if length > 1e-6:
                body = spec.worldbody.add_body(name=f"{name}/stick{i}", mocap=True)
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=[_STICK_RADIUS, length / 2, 0],
                    rgba=_STICK_COLOR,
                )
                drawing._sticks.append((body.name, i, i + 1))

    def _add_shape(self, spec: Any, body: Any, shape: Any) -> None:
        T = np.array(shape.T, dtype=float)
        options: dict[str, Any] = {
            "pos": T[:3, 3],
            "quat": _quaternion(T),
            "rgba": shape.color,
        }
        geom = mujoco.mjtGeom
        kind = type(shape).__name__
        if kind == "Mesh":
            for vertices, faces, color in self._load_mesh(shape):
                mesh = spec.add_mesh(
                    name=f"mesh{len(spec.meshes)}",
                    uservert=vertices.flatten(),
                    userface=faces.flatten(),
                    # a mesh for display need not be closed
                    inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                )
                if color is not None:
                    options["rgba"] = color
                body.add_geom(type=geom.mjGEOM_MESH, meshname=mesh.name, **options)
        elif kind == "Cuboid":
            options["size"] = np.asarray(shape.scale) / 2
            body.add_geom(type=geom.mjGEOM_BOX, **options)
        elif kind == "Sphere":
            options["size"] = [shape.radius, 0, 0]
            body.add_geom(type=geom.mjGEOM_SPHERE, **options)
        elif kind == "Cylinder":
            options["size"] = [shape.radius, shape.length / 2, 0]
            body.add_geom(type=geom.mjGEOM_CYLINDER, **options)
        else:
            raise TypeError(f"the MuJoCo backend cannot draw a {kind}")

    def _load_mesh(self, shape: Any) -> list[tuple[NDArray, NDArray, Any]]:
        """The parts of a mesh file: vertices, faces, and color if the file has one."""
        import trimesh

        scale = np.broadcast_to(np.asarray(shape.scale, dtype=float), 3)
        key = (str(shape.filename), scale.tobytes())
        if key not in self._meshes:
            parts = []
            part: Any
            for part in trimesh.load_scene(shape.filename).dump():
                material = getattr(part.visual, "material", None)
                color = None if material is None else material.main_color / 255
                parts.append((part.vertices * scale, part.faces, color))
            self._meshes[key] = parts
        return self._meshes[key]

    def _pose(self) -> None:
        """Put each body where its robot has it."""
        for drawing in self.robots:
            T = drawing._frames()
            for name, i in drawing._links:
                self._move(name, T[i][:3, 3], _quaternion(T[i]))
            for name, i, j in drawing._sticks:
                start, end = T[i][:3, 3], T[j][:3, 3]
                quat = np.zeros(4)
                mujoco.mju_quatZ2Vec(quat, end - start)
                self._move(name, (start + end) / 2, quat)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def _move(self, body: str, pos: NDArray, quat: NDArray) -> None:
        i = self.model.body(body).mocapid[0]
        self.data.mocap_pos[i] = pos
        self.data.mocap_quat[i] = quat

    def _look(self, camera: Any) -> None:
        """Point a camera at the robots, from far enough to see their whole reach."""
        size = max((d.robot.reach for d in self.robots), default=1.0)
        bases = [d._frames()[0][:3, 3] for d in self.robots]
        camera.lookat[:] = np.mean(bases, axis=0) if bases else 0
        camera.lookat[2] += size / 3
        camera.distance = 2.5 * size
        camera.azimuth, camera.elevation = 135, -20


def _quaternion(T: NDArray) -> NDArray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, T[:3, :3].flatten())
    return quat
