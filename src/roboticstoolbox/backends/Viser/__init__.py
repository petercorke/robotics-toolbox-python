"""
Draw robots with `Viser <https://github.com/viser-project/viser>`_, in a browser tab.

Viser is only the display here: the Toolbox works out where each link is, with
``fkine_all``, and Viser draws it.  The scene is served by this Python process and
is seen in a browser tab.
"""

from __future__ import annotations

import threading
import time
import webbrowser
from typing import Any

import numpy as np
import spatialgeometry as sg
import trimesh
import viser
from matplotlib.colors import to_rgb
from spatialmath.base import getvector, r2q

import roboticstoolbox as rtb
from roboticstoolbox.backends.Connector import Connector
from roboticstoolbox.tools.types import ArrayLike, NDArray

#: the color of the sticks that join the link frames of a robot without shapes
STICK_COLOR = (0.2, 0.4, 0.8)
#: the thickness of the sticks, in metres
STICK_THICKNESS = 0.01
#: the length of the axes of a link frame, in metres
FRAME_LENGTH = 0.08

# Time for a browser tab that has just connected to load the scene, meshes
# included, before an animation starts.
# A fixed wait: if it is too short, wait for the tab to say that it has drawn.
_LOAD_TIME = 1.0


class RobotDrawing:
    """
    One drawing of a robot in the scene, which :meth:`Viser.add` returns

    :param robot: the robot to draw, which is not changed
    :param root: the scene node that holds the drawing
    :param q: joint configuration to draw it in, or None to follow ``robot.q``
    """

    def __init__(self, robot: Any, root: Any, q: ArrayLike | None = None) -> None:
        self.robot = robot
        self.root = root
        self._q = None if q is None else np.array(getvector(q, robot.n))
        # for a robot with shapes: a scene node, and the number of its link frame
        self._links: list[tuple[Any, int]] = []
        # for a robot without shapes: a node for each link frame, and the sticks
        # between a link frame and its parent's, by frame number
        self._frames: list[Any] = []
        self._sticks: list[tuple[int, int]] = []
        self._lines: Any = None

    @property
    def q(self) -> NDArray:
        """The joint configuration that is drawn.  Setting it moves only this drawing, at the next step."""
        return self.robot.q if self._q is None else self._q

    @q.setter
    def q(self, q: ArrayLike) -> None:
        self._q = np.array(getvector(q, self.robot.n))

    def _draw(self) -> None:
        """Move each part of the drawing to where the robot's kinematics has it."""
        T = self.robot.fkine_all(self.q).A
        for node, i in self._links:
            node.position, node.wxyz = T[i][:3, 3], r2q(T[i][:3, :3])
        for i, node in enumerate(self._frames):
            node.position, node.wxyz = T[i][:3, 3], r2q(T[i][:3, :3])
        if self._lines is not None:
            self._lines.points = np.array(
                [[T[i][:3, 3], T[j][:3, 3]] for i, j in self._sticks]
            )


class Viser(Connector):
    """
    Viser as a graphical backend

    ``robot.plot(q, backend="viser")`` shows the robot in a browser tab.  A robot
    with shapes, such as one from a URDF file, is drawn with them, and any other,
    such as a DH or an ETS robot, as its link frames joined by sticks.

    .. rubric:: Examples

    .. code-block:: python

        import roboticstoolbox as rtb

        panda = rtb.models.Panda()
        panda.plot(panda.qr, backend="viser", block=True)

    .. rubric:: Notes

    - The scene is a web page served by this process, at ``http://127.0.0.1:8080``
      or the next free port.  Other tabs can open the same address.
    - The first :meth:`step` opens the scene in a tab of the system's browser, and
      waits until the tab has connected, so that an animation is not over before
      it can be seen.
    - :meth:`step` is paced in real time, one step each ``dt`` seconds.
    - The scene lasts as long as this process: :meth:`hold` keeps it running.

    .. seealso:: :meth:`~roboticstoolbox.robot.BaseRobot.BaseRobot.plot`

    .. versionadded:: 1.7.0
    """

    supports_teach = False
    supports_ellipse = False

    def __init__(self) -> None:
        self.server: viser.ViserServer | None = None
        self.robots: list[RobotDrawing] = []
        self.name = ""
        self.headless = False
        # set when the first browser tab connects, at time _connected_at
        self._connected = threading.Event()
        self._connected_at = 0.0
        # the tab has had time to load the scene
        self._ready = False
        self._last_step: float | None = None
        self._added = 0
        # the glTF of each mesh file, for each color it is drawn in
        self._meshes: dict[tuple[str, tuple[float, ...]], bytes] = {}

    def launch(
        self,
        name: str = "Robotics Toolbox",
        limits: ArrayLike | None = None,
        fig: str | None = None,
        headless: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Start the server with an empty scene

        :param name: name of the scene, shown at the top of the panel in the page
        :param limits: not used, for compatibility with other backends
        :param fig: not used, for compatibility with other backends
        :param headless: do not open a browser tab at the first :meth:`step`, and
            do not wait for one to connect, as for a test
        :param kwargs: other options of
            :meth:`~roboticstoolbox.robot.BaseRobot.BaseRobot.plot`, such as
            ``realtime``, which are for other backends and are ignored
        """
        self.close()
        self.name = name
        self.headless = headless
        self.robots = []
        self._added = 0
        self._last_step = None
        self._connected.clear()
        self._ready = False

        # only this machine can see the scene.  Viser prints its address.
        self.server = viser.ViserServer(host="127.0.0.1", label=name, verbose=False)
        self.server.on_client_connect(self._on_connect)
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid("/grid", width=4.0, height=4.0, cell_size=0.1)

    def add(
        self,
        ob: Any,
        readonly: bool = True,
        q: ArrayLike | None = None,
        color: Any = None,
        **kwargs: Any,
    ) -> RobotDrawing:
        """
        Add a robot to the scene

        :param ob: the robot
        :param readonly: not used, the robot is never changed
        :param q: joint configuration to draw the robot in.  By default the drawing
            follows ``ob.q``
        :param color: color of the sticks of a robot without shapes, any Matplotlib
            color.  A robot with shapes is drawn in the colors of its shapes
        :param kwargs: other options of
            :meth:`~roboticstoolbox.robot.BaseRobot.BaseRobot.plot`, such as
            ``name``, which are for the PyPlot backend and are ignored
        :raises TypeError: ``ob`` is not a robot that moves in three dimensions, or
            it has a shape that cannot be drawn
        :returns: the drawing, whose ``q`` can be set to move it

        The same robot can be added more than once, each drawing with its own
        ``q``, to show it in several configurations.
        """
        server = self._server()
        if not isinstance(ob, rtb.Robot):
            raise TypeError(f"the Viser backend cannot draw a {type(ob).__name__}")

        root = server.scene.add_frame(f"/robot{self._added}", show_axes=False)
        self._added += 1
        drawing = RobotDrawing(ob, root, q)

        links = [*ob.links, *(link for g in ob.grippers for link in g.links)]
        try:
            for link in links:
                if link.geometry:
                    node = server.scene.add_frame(
                        f"{root.name}/{link.name}", show_axes=False
                    )
                    for k, shape in enumerate(link.geometry):
                        self._add_shape(f"{node.name}/shape{k}", shape)
                    drawing._links.append((node, link.number))
        except Exception:
            # leave nothing of a robot that cannot be drawn in the scene
            root.remove()
            raise

        if not drawing._links:
            # no shapes: the link frames, and sticks that join each to its parent's
            for i in range(ob.nlinks + 1):
                drawing._frames.append(
                    server.scene.add_frame(
                        f"{root.name}/frame{i}",
                        axes_length=FRAME_LENGTH,
                        axes_radius=FRAME_LENGTH / 20,
                        origin_radius=FRAME_LENGTH / 10,
                    )
                )
            drawing._sticks = [
                (0 if link.parent is None else link.parent.number, link.number)
                for link in links
            ]
            drawing._lines = server.scene.add_line_segments(
                f"{root.name}/sticks",
                np.zeros((len(drawing._sticks), 2, 3)),
                STICK_COLOR if color is None else to_rgb(color),
                thickness=STICK_THICKNESS,
            )

        if not self.robots:
            self._look_at(drawing)
        self.robots.append(drawing)
        drawing._draw()
        return drawing

    def remove(self, drawing: RobotDrawing) -> None:
        """
        Remove a robot from the scene

        :param drawing: what :meth:`add` returned
        """
        self.robots.remove(drawing)
        drawing.root.remove()

    def step(self, dt: float = 0.05) -> None:
        """
        Draw each robot in its current configuration

        :param dt: the time, in seconds, since the previous step.  The step waits
            until that much time has passed, so that an animation plays in real
            time

        The first step waits until a browser tab has connected, unless the scene is
        headless.
        """
        server = self._server()
        self._wait_for_browser()

        if self._last_step is not None:
            delay = dt - (time.perf_counter() - self._last_step)
            if delay > 0:
                time.sleep(delay)
        self._last_step = time.perf_counter()

        # the tab draws the new poses together, not some before the others
        with server.atomic():
            for drawing in self.robots:
                drawing._draw()

    def reset(self) -> None:
        """Remove every robot from the scene."""
        for drawing in list(self.robots):
            self.remove(drawing)

    def restart(self) -> None:
        """Stop the server, and start it again with an empty scene."""
        self.launch(self.name, headless=self.headless)

    def close(self) -> None:
        """Stop the server.  A browser tab that shows the scene stops updating."""
        if self.server is not None:
            self.server.stop()
            self.server = None

    def hold(self) -> None:
        """
        Keep the server running until the program is interrupted

        The scene stays in the browser tab, where it can be turned and zoomed, until
        Ctrl-C, which stops the server.
        """
        print("Press Ctrl-C to stop the server")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.close()

    def _server(self) -> viser.ViserServer:
        if self.server is None:
            raise RuntimeError("the Viser backend has not been launched")
        return self.server

    def _on_connect(self, client: Any) -> None:
        if not self._connected.is_set():
            self._connected_at = time.perf_counter()
            self._connected.set()

    def _port(self) -> int:
        return self._server().get_port()

    def _wait_for_browser(self) -> None:
        if self.headless or self._ready:
            return
        if not self._connected.is_set():
            # open the tab now, not at launch, so that it shows the robots, and the
            # camera is pointed at them
            url = f"http://127.0.0.1:{self._port()}"
            webbrowser.open(url)
            print(f"Waiting for a browser tab to show {url}, Ctrl-C to stop")
            # wait in short steps, so that Ctrl-C can stop it on any platform
            while not self._connected.wait(0.1):
                pass
        delay = self._connected_at + _LOAD_TIME - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._ready = True

    def _add_shape(self, name: str, shape: Any) -> None:
        """Add a shape of a link, where it is in the frame of the link."""
        scene = self._server().scene
        T = np.asarray(shape.T, dtype=float)
        pose = {"position": T[:3, 3], "wxyz": r2q(T[:3, :3])}
        color = tuple(float(c) for c in shape.color)
        looks: dict[str, Any] = {
            "color": color[:3],
            "opacity": color[3] if len(color) > 3 and color[3] < 1 else None,
        }

        if isinstance(shape, sg.Mesh):
            scale = np.broadcast_to(np.asarray(shape.scale, dtype=float), 3)
            glb = self._mesh(str(shape.filename), color)
            scene.add_glb(name, glb, scale=tuple(scale), **pose)
        elif isinstance(shape, sg.Cuboid):
            scene.add_box(name, dimensions=tuple(shape.scale), **looks, **pose)
        elif isinstance(shape, sg.Cylinder):
            scene.add_cylinder(
                name, radius=shape.radius, height=shape.length, **looks, **pose
            )
        elif isinstance(shape, sg.Sphere):
            scene.add_icosphere(name, radius=shape.radius, **looks, **pose)
        else:
            raise TypeError(f"the Viser backend cannot draw a {type(shape).__name__}")

    def _mesh(self, filename: str, color: tuple[float, ...]) -> bytes:
        """
        A mesh file as glTF, in metres, which Viser draws.  The parts of the mesh
        that have no color of their own are given ``color``.
        """
        key = (filename, color)
        if key not in self._meshes:
            scene = trimesh.load_scene(filename)
            # a Collada file can be in other units, such as inches
            if scene.units not in (None, "meters"):
                scene = scene.convert_units("meters")
            for part in scene.geometry.values():
                if part.visual.kind is None:
                    part.visual.face_colors = np.round(np.array(color) * 255).astype(
                        np.uint8
                    )
            self._meshes[key] = scene.export(file_type="glb")
        return self._meshes[key]

    def _look_at(self, drawing: RobotDrawing) -> None:
        """Point the camera at a drawing, from far enough to see all of it."""
        camera = self._server().initial_camera
        # the size of the robot as drawn, not its reach, which is huge for a robot
        # on a mobile base with a prismatic joint of unlimited travel
        origins = drawing.robot.fkine_all(drawing.q).t
        base = origins[0]
        size = max(0.5, float(np.linalg.norm(origins - base, axis=1).max()))
        target = base + [0, 0, size / 3]
        camera.look_at = tuple(target)
        camera.position = tuple(target + size * np.array([1.5, 1.5, 0.75]))


__all__ = ["RobotDrawing", "Viser"]
