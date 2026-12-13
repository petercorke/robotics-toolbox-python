from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

import numpy as np

from roboticstoolbox.backends.Connector import Connector
from roboticstoolbox.tools.types import ArrayLike, NDArray


@dataclass
class IsaacSimRobotHandle:
    """Handle for one independently configured robot instance in Isaac Sim."""

    robot: Any
    articulation: Any
    prim_path: str
    joint_names: tuple[str, ...]
    joint_indices: NDArray
    q: NDArray
    initial_q: NDArray
    urdf_path: Path
    usd_path: Path
    readonly: bool


class IsaacSim(Connector):
    """Isaac Sim 6.2 desktop backend for URDF-backed RTB robots."""

    class RobotImporter:
        """Import URDF robots into a writable temporary directory."""

        def __init__(self, output_directory: Path) -> None:
            self.output_directory = output_directory
            self.import_config: Any = None
            self.importer: Any = None
            self.imported_paths: list[Path] = []

        def create_robot(self, cached_robot: dict[str, Any]) -> IsaacSimRobotHandle:
            """Import a cached URDF robot and return its Isaac Sim handle."""

            from isaacsim.asset.importer.urdf import (
                URDFImporter,
                URDFImporterConfig,
            )

            robot = cached_robot["robot"]
            resolved_urdf_path = Path(cached_robot["urdf_path"]).resolve()
            robot_output_directory = self.output_directory / (
                f"{resolved_urdf_path.stem}-{len(self.imported_paths)}"
            )
            robot_output_directory.mkdir(parents=True, exist_ok=True)
            self.import_config = URDFImporterConfig(
                urdf_path=os.fspath(resolved_urdf_path),
                usd_path=os.fspath(robot_output_directory),
                collision_from_visuals=False,
                merge_mesh=False,
            )
            self.importer = URDFImporter(self.import_config)
            output_path = Path(self.importer.import_urdf())
            self.imported_paths.append(resolved_urdf_path)

            configured_q = cached_robot["q"]
            if configured_q is None:
                configured_q = getattr(robot, "q", [])
            q = np.asarray(configured_q, dtype=float).copy()

            return IsaacSimRobotHandle(
                robot=robot,
                articulation=None,
                prim_path="",
                joint_names=(),
                joint_indices=np.array([], dtype=int),
                q=q.copy(),
                initial_q=q.copy(),
                urdf_path=resolved_urdf_path,
                usd_path=output_path,
                readonly=cached_robot["readonly"],
            )

    _isaacsim_default_config: ClassVar[dict[str, Any]] = {
        "width": 1280,
        "height": 720,
        "headless": False,
        "fast_shutdown": False,
    }

    supports_teach: bool = False
    supports_ellipse: bool = False

    def __init__(self, app_config: dict[str, Any] | None = None) -> None:
        """Create an unlaunched Isaac Sim backend.

        :param app_config: configuration passed to ``SimulationApp`` by
            :meth:`launch`
        """

        config = {**self._isaacsim_default_config, **(app_config or {})}
        self.cached: dict[str, Any] = {
            "app_config": deepcopy(config),
            "launch": None,
            "robots": [],
            "handles": [],
        }
        self._simulation_app: Any = None
        self._world: Any = None
        self._cache_directory: TemporaryDirectory[str] | None = None
        self.robot_importer: IsaacSim.RobotImporter | None = None
        self._step_remainder = 0.0

    @property
    def robot_handles(self) -> list[IsaacSimRobotHandle]:
        """Robot handles currently active in the Isaac Sim scene."""

        return self.cached["handles"]

    def launch(
        self,
        name: str | None = None,
        limits: ArrayLike | None = None,
        fig: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Launch Isaac Sim and create an empty scene.

        :param name: application name retained for restart metadata
        :param limits: unused RTB plotting limits
        :param fig: unused RTB plotting figure name
        :param kwargs: additional launch metadata
        :raises RuntimeError: if this backend is already running
        """

        if self._simulation_app is not None:
            raise RuntimeError("Isaac Sim is already running")

        self.cached["launch"] = {
            "name": name,
            "limits": deepcopy(limits),
            "fig": fig,
            "kwargs": deepcopy(kwargs),
        }
        self._cache_directory = TemporaryDirectory(prefix="rtb-isaacsim-")
        self.robot_importer = self.RobotImporter(Path(self._cache_directory.name))
        self._simulation_app = self._create_simulation_app(
            deepcopy(self.cached["app_config"])
        )
        self._create_scene()

    def add(
        self,
        robot: Any,
        readonly: bool = False,
        q: ArrayLike | None = None,
        **kwargs: Any,
    ) -> IsaacSimRobotHandle:
        """Add a URDF-backed RTB robot to the active scene.

        :param robot: RTB robot with a URDF source path
        :param readonly: do not copy simulated joint positions back to ``robot``
        :param q: initial joint coordinates, defaulting to ``robot.q``
        :param kwargs: ``urdf_path``, ``name`` and ``prim_path`` overrides
        :return: handle for the Isaac Sim articulation
        """

        self._require_launched()
        urdf_path = kwargs.pop("urdf_path", None)
        if urdf_path is None:
            urdf_path = self._urdf_path(robot)

        robot_index = len(self.cached["robots"])
        cached_robot = {
            "robot": robot,
            "urdf_path": Path(urdf_path),
            "readonly": readonly,
            "q": deepcopy(q),
            "name": kwargs.pop("name", f"robot_{robot_index}"),
            "prim_path": kwargs.pop("prim_path", f"/World/Robot_{robot_index}"),
            "kwargs": deepcopy(kwargs),
        }
        handle = self._create_robot_from_config(cached_robot)
        self.cached["robots"].append(cached_robot)
        self.cached["handles"].append(handle)
        return handle

    def remove(self, handle: IsaacSimRobotHandle) -> None:
        """Remove a robot from the active scene.

        :param handle: handle returned by :meth:`add`
        :raises ValueError: if the handle does not belong to this backend
        """

        self._require_launched()
        try:
            index = self.cached["handles"].index(handle)
        except ValueError:
            raise ValueError("robot handle does not belong to this backend") from None

        from isaacsim.core.utils.prims import delete_prim

        if handle.articulation is not None:
            self._world.scene.remove_object(handle.articulation.name)
        delete_prim(handle.prim_path)
        self.cached["handles"].pop(index)
        self.cached["robots"].pop(index)

    def step(self, dt: float = 0.05) -> None:
        """Advance Isaac Sim by ``dt`` seconds of simulated time.

        :param dt: requested simulated time in seconds
        :raises ValueError: if ``dt`` is negative
        """

        if dt < 0:
            raise ValueError("dt must be non-negative")
        self._require_launched()

        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager

        for handle in self.robot_handles:
            if handle.joint_indices.size:
                q = np.asarray(handle.robot.q, dtype=float)
                handle.articulation.set_joint_positions(
                    q, joint_indices=handle.joint_indices
                )

        physics_dt = SimulationManager.get_physics_dt()
        if physics_dt <= 0:
            raise RuntimeError("Isaac Sim physics dt must be positive")

        self._step_remainder += dt
        step_count = int((self._step_remainder + 1e-12) / physics_dt)
        if step_count == 0:
            return

        self._step_remainder -= step_count * physics_dt
        SimulationManager.step(steps=step_count)

        for handle in self.robot_handles:
            if handle.readonly or not handle.joint_indices.size:
                continue
            q = np.asarray(
                handle.articulation.get_joint_positions(
                    joint_indices=handle.joint_indices
                ),
                dtype=float,
            )
            handle.q = q.copy()
            handle.robot.q = q

        if not self.cached["app_config"].get("headless", False):
            RenderingManager.render()

    def reset(self) -> None:
        """Reset the active world and restore each robot's initial joints."""

        self._require_launched()
        self._world.reset()
        self._step_remainder = 0.0
        for handle in self.robot_handles:
            if handle.joint_indices.size:
                handle.articulation.set_joint_positions(
                    handle.initial_q, joint_indices=handle.joint_indices
                )
                handle.q = handle.initial_q.copy()
                if not handle.readonly:
                    handle.robot.q = handle.initial_q.copy()

    def restart(self) -> None:
        """Reject an unsafe in-process restart of ``SimulationApp``.

        Isaac Sim does not support reliably constructing a second
        ``SimulationApp`` in the same Python process. Create a new backend after
        calling :meth:`close` instead.

        :raises RuntimeError: always
        """

        raise RuntimeError(
            "Isaac Sim cannot be restarted safely in-process; call close() and "
            "create a new IsaacSim backend"
        )

    def close(self) -> None:
        """Close Isaac Sim and release temporary imported assets."""

        if self._simulation_app is not None:
            if not self._simulation_app.is_exiting():
                self._simulation_app.close()
            self._simulation_app = None
        self._world = None
        self.cached["handles"] = []
        self.robot_importer = None
        if self._cache_directory is not None:
            self._cache_directory.cleanup()
            self._cache_directory = None

    def hold(self) -> None:  # pragma: no cover
        """Keep the Isaac Sim application responsive until it closes."""

        self._require_launched()
        while self._simulation_app.is_running():
            self._simulation_app.update()

    def _create_simulation_app(self, app_config: dict[str, Any]) -> Any:
        from isaacsim import SimulationApp

        return SimulationApp(app_config)

    def _create_scene(self) -> None:
        self._require_application()

        from isaacsim.core.api import World
        from isaacsim.core.api.objects.ground_plane import GroundPlane
        from pxr import UsdLux

        self._world = World()
        self._world.scene.add(
            GroundPlane(
                prim_path="/World/groundPlane",
                name="ground_plane",
                size=10,
                color=np.array([0.5, 0.5, 0.5]),
            )
        )
        light = UsdLux.DistantLight.Define(self._world.stage, "/World/defaultLight")
        light.CreateIntensityAttr(1000.0)

    def _create_robot_from_config(
        self, cached_robot: dict[str, Any]
    ) -> IsaacSimRobotHandle:
        self._require_launched()
        if self.robot_importer is None:
            raise RuntimeError("Isaac Sim robot importer is not initialized")

        import omni.usd
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.utils.stage import add_reference_to_stage

        if omni.usd.get_context().get_stage() is None:
            raise RuntimeError("Isaac Sim has no active USD stage")

        handle = self.robot_importer.create_robot(cached_robot)
        add_reference_to_stage(
            usd_path=os.fspath(handle.usd_path),
            prim_path=cached_robot["prim_path"],
        )
        handle.articulation = self._world.scene.add(
            Robot(
                prim_path=cached_robot["prim_path"],
                name=cached_robot["name"],
                position=np.array([0.0, 0.0, 0.0]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
            )
        )
        handle.prim_path = cached_robot["prim_path"]
        self._world.reset()
        handle.joint_names, handle.joint_indices = self._create_joint_mapping(
            handle.robot, handle.articulation
        )
        if handle.joint_indices.size:
            handle.articulation.set_joint_positions(
                handle.q, joint_indices=handle.joint_indices
            )
        return handle

    def _create_joint_mapping(
        self, robot: Any, articulation: Any
    ) -> tuple[tuple[str, ...], NDArray]:
        joint_links = sorted(
            (link for link in robot.links if link.jindex is not None),
            key=lambda link: link.jindex,
        )
        joint_names = tuple(
            getattr(link, "_joint_name", None) or link.name for link in joint_links
        )
        articulation_names = tuple(articulation.dof_names)
        missing = [name for name in joint_names if name not in articulation_names]
        if missing:
            raise ValueError(
                "Isaac Sim articulation is missing RTB joints: " + ", ".join(missing)
            )
        indices = np.asarray(
            [articulation_names.index(name) for name in joint_names], dtype=int
        )
        return joint_names, indices

    def _urdf_path(self, robot: Any) -> Path:
        urdf_filepath = getattr(robot, "urdf_filepath", "")
        if not urdf_filepath:
            raise ValueError("Isaac Sim requires a URDF-backed robot")

        urdf_path = Path(urdf_filepath).expanduser().resolve()
        if not urdf_path.is_file():
            raise FileNotFoundError(f"robot URDF does not exist: {urdf_path}")
        if urdf_path.suffix.lower() != ".urdf":
            raise ValueError(
                "Isaac Sim requires an expanded .urdf file; "
                f"received {urdf_path.name!r}"
            )
        return urdf_path

    def _require_application(self) -> None:
        if self._simulation_app is None or not self._simulation_app.is_running():
            raise RuntimeError("Isaac Sim is not running")

    def _require_launched(self) -> None:
        self._require_application()
        if self._world is None:
            raise RuntimeError("launch() must be called before using the backend")
