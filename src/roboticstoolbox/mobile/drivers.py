"""
Driving agents (drivers) for mobile robot vehicles

@Author: Peter Corke, original MATLAB code and Python version
@Author: Kristian Gibson, initial MATLAB port
"""

from __future__ import annotations

import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from math import atan2, hypot, pi
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from spatialmath import SE2, base
from spatialmath.base.types import R2, ArrayLike2, Points2

import roboticstoolbox as rtb
from roboticstoolbox.mobile.workspace import WorkspaceLike, resolve_workspace
from roboticstoolbox.tools.plot import _merge_style
from roboticstoolbox.tools.types import ArrayLike, NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from roboticstoolbox.mobile.Vehicle import Trailer, VehicleBase

#: a function ``f(vehicle, t, x, goal)`` that returns the ``(speed, steering)``
#: demand to drive towards ``goal``, see :class:`VehicleDriverBase`
ControllerLike = Callable[..., ArrayLike]

# default Matplotlib styles, a user supplied dict is merged over these
GOAL_STYLE: dict[str, Any] = {
    "marker": "D",
    "markersize": 6,
    "color": "r",
    "linestyle": "None",
}
PATH_STYLE: dict[str, Any] = {"color": "r", "linewidth": 3, "alpha": 0.7, "zorder": 0}


def goal_error(
    pose: ArrayLike | SE2, point: ArrayLike2, reverse: bool = False
) -> tuple[float, float]:
    r"""
    Distance and heading error from a pose to a point

    :param pose: pose :math:`(x, y, \theta)`, as a 3-element sequence or an
        :class:`~spatialmath.pose2d.SE2`
    :param point: point :math:`(x, y)`
    :param reverse: measure the error of the rear of the vehicle, for driving
        backwards, defaults to False
    :return: distance to the point and the heading error
    :raises ValueError: ``pose`` is not an SE2 or a 3-element sequence

    The heading error is the direction to the point minus the heading of the pose,
    wrapped to :math:`[-\pi, \pi)`.  It is positive when the point is to the left, and
    is the angle that the vehicle has to turn through to head directly towards it.
    For ``reverse=True`` the heading is that of the rear of the vehicle,
    :math:`\theta + \pi`.

    For a vehicle with trailers, pass the pose of the one that is being steered
    towards the point, from
    :meth:`~roboticstoolbox.mobile.Vehicle.VehicleTrailer.poses`.

    .. versionadded:: 1.6.0
    """
    if isinstance(pose, SE2):
        x, y, theta = pose.xyt()
    else:
        x, y, theta = base.getvector(pose, 3)
    dx = point[0] - x
    dy = point[1] - y
    heading = theta + pi if reverse else theta
    return hypot(dx, dy), float(base.angdiff(atan2(dy, dx), heading))


def _warn_deprecated(message: str) -> None:
    """A ``DeprecationWarning`` that is attributed to the code that called the driver"""
    frame = sys._getframe(0)
    level = 1
    while frame is not None and frame.f_code.co_filename == __file__:
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    warnings.warn(message, DeprecationWarning, stacklevel=level)


class VehicleDriverBase(ABC):
    """
    Abstract vehicle driver class

    Abstract class for an agent that can drive a mobile robot.

    .. seealso:: :class:`RandomPath` :class:`PurePursuit`
    """

    def __init__(
        self,
        workspace: WorkspaceLike | None = None,
        speed: float = 1,
        heading_gain: float = 0.3,
        goal_style: dict[str, Any] | str | None = None,
        controller: ControllerLike | None = None,
        verbose: bool = False,
        headinggain: float | None = None,
        goalmarkerstyle: dict[str, Any] | None = None,
    ) -> None:
        r"""
        Abstract vehicle driver

        :param workspace: dimension of workspace, see
            :func:`spatialmath.base.graphics.expand_dims`, defaults to None
        :type workspace: scalar, array_like(2), array_like(4)
        :param speed: forward speed of the default controller, defaults to 1
        :param heading_gain: gain of the default controller, a proportional controller
            that steers the vehicle towards the current goal, defaults to 0.3
        :param goal_style: Matplotlib line style, or a format string such as
            ``"bs"``, of the marker used to display the current goal, merged
            over the default :data:`GOAL_STYLE` (a red diamond)
        :param controller: function that replaces the default controller, called as
            ``controller(vehicle, t, x, goal)`` and returning ``(speed, steering)``,
            defaults to None
        :param verbose: display debug information, defaults to False
        :param headinggain: deprecated, use ``heading_gain``
        :param goalmarkerstyle: deprecated, use ``goal_style``

        The driver chooses a goal point, and the controller turns that into the
        speed and steering demand for the vehicle.  The default controller drives at
        the constant ``speed`` and steers by ``heading_gain`` times the heading error
        to the goal.  A ``controller`` replaces it, and is called as
        ``controller(vehicle, t, x, goal)`` where ``vehicle`` is the object that is
        being driven, ``t`` is the time, ``x`` is its state and ``goal`` is the point
        :math:`(x, y)`.  This is a vehicle control function, ``f(vehicle, t, x)``, with
        the goal added.  For a vehicle with trailers ``vehicle`` is the
        :class:`~roboticstoolbox.mobile.Vehicle.VehicleTrailer`, and ``x`` has an
        element for each trailer.  :func:`goal_error` finds the distance and heading
        error to the goal.  For example, to steer more gently as the vehicle
        gets close to the goal::

            def controller(vehicle, t, x, goal):
                distance, error = goal_error(x[:3], goal)
                return min(2, distance), 0.3 * error

            driver = RandomPath(workspace=10, controller=controller)

        ``speed`` and ``heading_gain`` are only used by the default controller.  A
        controller that needs parameters can take them from a closure or from
        :func:`functools.partial`.

        The workspace of the robot is a rectangular region defined by ``workspace``
        that is specified by (see :func:`~spatialmath.base.graphics.plotvol2`):

        ==============  =======  =======
        ``workspace``   x-range  y-range
        ==============  =======  =======
        A (scalar)      -A:A     -A:A
        [A, B]           A:B      A:B
        [A, B, C, D]     A:B      C:D
        ==============  =======  =======

        .. deprecated:: 1.5.0
            ``goalmarkerstyle`` is deprecated, use ``goal_style`` instead.

        .. deprecated:: 1.6.0
            ``headinggain`` is deprecated, use ``heading_gain`` instead.

        .. versionchanged:: 1.6.0
            ``goal_style`` accepts a MATLAB-style format string, such as ``"go"``.
            ``controller`` is new.
        """
        # a scalar, 2-vector, 4-vector or an object with a workspace attribute
        self._workspace: NDArray | None = resolve_workspace(workspace)

        # the vehicle under control, set by the vehicle's control setter
        self._veh: VehicleBase | None = None

        # Matplotlib Line2D showing the current goal, once displayed
        self._goal_marker: Any = None

        if headinggain is not None:
            _warn_deprecated("headinggain is deprecated, use heading_gain instead")
            heading_gain = headinggain

        self._speed = speed
        self._heading_gain = heading_gain
        self._verbose = verbose
        self._controller: ControllerLike = (
            controller if controller is not None else self._proportional
        )

        if goalmarkerstyle is not None:
            _warn_deprecated("goalmarkerstyle is deprecated, use goal_style instead")
            if goal_style is None:
                goal_style = goalmarkerstyle

        self._goal_style: dict[str, Any] = _merge_style(GOAL_STYLE, goal_style, Line2D)

    @abstractmethod
    def demand(self) -> R2:
        """
        Compute speed and steering angle

        :return: speed and steering angle demand for ``VehicleBase``

        When an instance of a :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase` class is attached as
        the control for an instance of a ``VehicleBase`` class, this method
        is called at each time step to provide the control input.

        Has access to the vehicle and its state through the :meth:`vehicle`
        property.
        """

    @abstractmethod
    def init(self, ax: Axes | None = None) -> None:
        """
        Initialize driving agent

        :param ax: axes in which to draw markers, defaults to None

        Called at the start of a simulation run.  Used to initialize state
        including random number generator state.
        """

    @property
    def vehicle(self) -> VehicleBase | None:
        """
        Set/get the vehicle under control

        :getter: return the ``VehicleBase`` instance, or None
        :setter: set the ``VehicleBase`` instance

        .. note:: The setter is invoked by ``vehicle.control = driver``
        """
        return self._veh

    @vehicle.setter
    def vehicle(self, v: VehicleBase) -> None:
        self._veh = v

    def __call__(self, vehicle: VehicleBase, t: float, x: ArrayLike) -> R2:
        """
        Speed and steering demand, as a vehicle control function

        :param vehicle: the vehicle or vehicle with trailers that is being driven
        :param t: time
        :param x: state of ``vehicle``
        :return: speed and steering angle demand

        A driver can be used wherever a control function ``f(vehicle, t, x)`` can.
        It is the same as :meth:`demand` for the ``vehicle``, so a driver can be given
        to :meth:`~roboticstoolbox.mobile.Vehicle.VehicleBase.run` without being
        attached to the vehicle first.

        .. versionadded:: 1.6.0
        """
        self._veh = vehicle
        return self.demand()

    def _init_goal_marker(self, ax: Axes | None, label: str = "goal") -> None:
        """
        Create the goal marker, to be moved by :meth:`driveto`

        :param ax: axes in which to draw the goal, None for no graphics
        :param label: legend label for the marker
        """
        self._goal_marker = None
        if ax is not None:
            self._goal_marker = ax.plot(
                np.nan, np.nan, **self._goal_style, label=label
            )[0]

    def _attached_vehicle(self) -> VehicleBase:
        """The vehicle under control, which must have been attached"""
        if self._veh is None:
            raise RuntimeError("driver is not attached to a vehicle")
        return self._veh

    def __repr__(self) -> str:
        """
        Convert to string, same as :meth:`__str__`

        :return: driver parameters and state in a compact human readable format
        """
        return str(self)

    @property
    def workspace(self) -> NDArray | None:
        """
        Size of robot driving workspace

        :return: workspace bounds [xmin, xmax, ymin, ymax], or None
        :rtype: ndarray(4) or None

        Returns the bounds of the workspace as specified by constructor
        option ``workspace`` or, if that was not given, the workspace of the
        vehicle that the driver is attached to.  None if neither has one.
        """
        if self._workspace is not None:
            return self._workspace
        if self._veh is not None:
            # the vehicle's own attribute, its property falls back to this driver
            return self._veh._workspace
        return None

    def goal_error(
        self,
        point: ArrayLike2,
        pose: ArrayLike | SE2 | None = None,
        reverse: bool = False,
    ) -> tuple[float, float]:
        """
        Distance and heading error from the vehicle to a point

        :param point: point :math:`(x, y)`
        :param pose: pose :math:`(x, y, \\theta)` as a 3-element sequence or an SE2,
            defaults to the pose of the vehicle under control
        :param reverse: measure the error of the rear of the vehicle, defaults to False
        :return: distance to the point and the heading error

        See :func:`goal_error`, which does the work.

        .. versionadded:: 1.6.0
        """
        if pose is None:
            pose = self._attached_vehicle()._x[:3]
        return goal_error(pose, point, reverse)

    def _proportional(
        self, veh: VehicleBase, t: float, x: ArrayLike, goal: ArrayLike2
    ) -> R2:
        """The default controller: a constant speed and a steering angle that is
        proportional to the heading error"""
        distance, delta_heading = goal_error(x[:3], goal)
        if veh.verbose or self._verbose:
            print(
                f"t={t:.1f}, pos=({x[0]:.1f}, {x[1]:.1f}), ",
                f"distance={distance:.1f}, delta_heading={delta_heading * 180 / pi:.1f}",
            )
        return np.r_[self._speed, self._heading_gain * delta_heading]

    def driveto(self, goal: ArrayLike2) -> R2:
        """
        Speed and steering demand to drive towards a goal point

        :param goal: goal point (x, y)
        :return: speed and steering angle demand
        :raises ValueError: the ``controller`` does not return two values

        The demand comes from the ``controller``, or if there is none from the default
        controller: the constant ``speed`` and a steering angle that is the heading
        error to the goal, :math:`\\Delta\\theta`, scaled by ``heading_gain``.

        If the goal marker is displayed, it is moved to the goal.
        """
        veh = self._attached_vehicle()
        if self._goal_marker is not None:
            self._goal_marker.set_data([goal[0]], [goal[1]])
        u = np.asarray(self._controller(veh, veh._t, veh._x, goal), dtype=float)
        if u.shape != (2,):
            raise ValueError("a controller must return (speed, steering)")
        return u


# ========================================================================= #


class RandomPath(VehicleDriverBase):
    """
    Driving agent for a random path
    """

    def __init__(
        self,
        arrive_tol: float = 0.05,
        seed: int | None = 0,
        *,
        workspace: WorkspaceLike | None = None,
        speed: float = 1,
        heading_gain: float = 0.3,
        goal_style: dict[str, Any] | str | None = None,
        controller: ControllerLike | None = None,
        verbose: bool = False,
        dthresh: float | None = None,
        headinggain: float | None = None,
        goalmarkerstyle: dict[str, Any] | None = None,
    ) -> None:
        """
        Driving agent for random path

        :param arrive_tol: the vehicle has arrived at a waypoint when it is this close,
            as a fraction of the larger workspace dimension, defaults to 0.05
        :param seed: random number seed, defaults to 0, None for a random seed
        :param workspace: dimension of workspace, needed here or by the vehicle
        :param speed: see :class:`VehicleDriverBase`
        :param heading_gain: see :class:`VehicleDriverBase`
        :param goal_style: see :class:`VehicleDriverBase`
        :param controller: see :class:`VehicleDriverBase`
        :param verbose: see :class:`VehicleDriverBase`
        :param dthresh: deprecated, use ``arrive_tol``
        :param headinggain: deprecated, use ``heading_gain``
        :param goalmarkerstyle: deprecated, use ``goal_style``
        :raises ValueError: no workspace specified

        Returns a *driver* object that drives the attached vehicle to a
        sequence of random waypoints.

        The driver is connected to the vehicle by::

            veh = Bicycle(control=driver)

        or::

            veh = Bicycle()
            veh.control = driver

        The waypoints are positioned inside a rectangular region defined by
        the ``workspace``, which must be given::

            driver = RandomPath(workspace=10)

        .. note::
            - It is possible in some cases for the vehicle to move outside the desired
              region, for instance if moving to a waypoint near the edge, the limited
              turning circle may cause the vehicle to temporarily move outside.
            - The vehicle chooses a new waypoint when it is closer than ``arrive_tol``
              times the larger workspace dimension to the current waypoint, or when it
              is making no progress towards it, which is when its distance changes by
              less than 1% of the distance it moves in a time step at ``speed``.
            - Uses its own random number generator so as to not influence the performance
              of other randomized algorithms such as path planning. Set
              ``seed=None`` to have it randomly initialized from the operating
              system.

        .. deprecated:: 1.6.0
            ``dthresh`` is deprecated, use ``arrive_tol``.  It is not a distance but a
            fraction of the workspace, which the new name says.

        .. versionchanged:: 1.6.0
            The options of :class:`VehicleDriverBase` are listed.  The test for no
            progress depends on the time step and the speed.  It used a fixed
            distance, so the vehicle was always thought to have stopped at a small
            time step.

        .. seealso:: ``Bicycle`` ``Unicycle`` :func:`~spatialmath.base.graphics.plotvol2`
        """

        # TODO options to specify region, maybe accept a Map object?
        super().__init__(
            workspace=workspace,
            speed=speed,
            heading_gain=heading_gain,
            goal_style=goal_style,
            controller=controller,
            verbose=verbose,
            headinggain=headinggain,
            goalmarkerstyle=goalmarkerstyle,
        )
        if dthresh is not None:
            _warn_deprecated("dthresh is deprecated, use arrive_tol instead")
            arrive_tol = dthresh

        self._d_prev = np.inf
        self._random = np.random.default_rng(seed)
        self._seed = seed
        self._goal: NDArray | None = None

        # the workspace is the driver's own or, once attached, the vehicle's
        self._arrive_tol = arrive_tol
        self._dthresh = 0.0  # the distance, in the units of the workspace
        if self.workspace is not None:
            self._set_threshold()

    def _set_threshold(self) -> NDArray:
        """
        Compute the waypoint distance threshold from the workspace

        :raises ValueError: neither the driver nor its vehicle has a workspace
        :return: workspace bounds
        """
        workspace = self.workspace
        if workspace is None:
            raise ValueError(
                "RandomPath requires a workspace, given to the driver or its vehicle"
            )
        self._dthresh = self._arrive_tol * max(
            workspace[1] - workspace[0], workspace[3] - workspace[2]
        )
        return workspace

    def __str__(self) -> str:
        """
        Convert to string

        :return: driver parameters and state in a compact human readable format
        """

        s = "RandomPath driver object\n"
        ws = self.workspace
        if ws is not None:
            s += (
                f"  X {ws[0]} : {ws[1]}; Y {ws[2]} : {ws[3]}, dthresh={self._dthresh}\n"
            )
        s += f"  current goal={self._goal}"
        return s

    def init(self, ax: Axes | None = None) -> None:
        """
        Initialize random path driving agent

        :param ax: axes in which to draw the current goal, defaults to None

        Called at the start of a simulation run.  Ensures that the
        random number generator is reseeded so that the sequence of random
        waypoints is repeatable.
        """

        # the workspace may have come from the vehicle, which is now attached
        self._set_threshold()

        if self._seed is not None:
            self._random = np.random.default_rng(self._seed)

        self._goal = None
        self._d_prev = np.inf
        self._init_goal_marker(ax, label="random waypoint")

    def demand(self) -> R2:
        """
        Compute speed and steering angle for the current random waypoint

        :return: speed and steering angle demand for ``VehicleBase``

        This is the speed and steering angle that drives the vehicle toward the
        current waypoint.  When the vehicle is within ``dthresh`` times the
        larger workspace dimension of the waypoint, or is making no progress towards
        it, a new random waypoint is chosen.

        .. seealso:: ``VehicleBase``
        """

        if self._goal is None:
            self._new_goal()

        # if nearly at goal point, choose the next one
        assert self._goal is not None  # nosec B101: set by _new_goal
        veh = self._attached_vehicle()
        d = np.linalg.norm(veh._x[0:2] - self._goal)
        # no progress: less than 1% of a step at the demanded speed
        stalled = abs(d - self._d_prev) < 0.01 * self._speed * veh.dt
        if d < self._dthresh or stalled:
            self._new_goal()
        # elif d > 2 * self._d_prev:
        #     self.choose_goal()
        self._d_prev = d

        return self.driveto(self._goal)

    def _new_goal(self) -> None:
        """Choose a new random goal, invoked from :meth:`demand`"""

        workspace = self._set_threshold()
        veh = self._attached_vehicle()

        # choose a uniform random goal within inner 80% of driving area
        while True:
            r = self._random.uniform(0.1, 0.9)
            gx = workspace[0:2] @ np.r_[r, 1 - r]

            r = self._random.uniform(0.1, 0.9)
            gy = workspace[2:4] @ np.r_[r, 1 - r]

            self._goal = np.r_[gx, gy]

            # check not too close to last goal
            if np.linalg.norm(self._goal - veh._x[0:2]) > 2 * self._dthresh:
                break

        if veh.verbose or self._verbose:
            print(f"set goal: {self._goal}")


# ========================================================================= #


class PurePursuit(VehicleDriverBase):
    """
    Driving agent for pure pursuit
    """

    def __init__(
        self,
        path: Points2,
        lookahead: float = 1,
        path_style: dict[str, Any] | str | None = None,
        track: str | VehicleBase | Trailer = "vehicle",
        *,
        workspace: WorkspaceLike | None = None,
        speed: float = 1,
        heading_gain: float = 0.3,
        goal_style: dict[str, Any] | str | None = None,
        controller: ControllerLike | None = None,
        verbose: bool = False,
        headinggain: float | None = None,
        goalmarkerstyle: dict[str, Any] | None = None,
    ) -> None:
        """
        Driving agent for pure pursuit

        :param path: path as a set of waypoints, one column per point
        :type path: ndarray(2,n)
        :param lookahead: lookahead distance, defaults to 1
        :param path_style: Matplotlib line style, or a format string such as
            ``"b--"``, used to display the path, merged over the default
            :data:`PATH_STYLE` (a wide, translucent red line)
        :param track: the part of the vehicle that follows the path, ``"vehicle"``,
            or a trailer or vehicle that is part of the thing being driven, defaults
            to ``"vehicle"``
        :param workspace: see :class:`VehicleDriverBase`
        :param speed: see :class:`VehicleDriverBase`
        :param heading_gain: see :class:`VehicleDriverBase`
        :param goal_style: see :class:`VehicleDriverBase`
        :param controller: see :class:`VehicleDriverBase`
        :param verbose: see :class:`VehicleDriverBase`
        :param headinggain: deprecated, use ``heading_gain``
        :param goalmarkerstyle: deprecated, use ``goal_style``
        :raises ValueError: ``path`` is not a 2xN array, or ``track`` is a string other
            than ``"vehicle"``

        Returns a *driver* object that drives the attached vehicle along the
        path using the pure pursuit algorithm: the vehicle steers toward the
        first point on the path that is at least ``lookahead`` away from the
        vehicle, beyond the closest point.

        The driver is connected to the vehicle by::

            veh = Bicycle(control=driver)

        or::

            veh = Bicycle()
            veh.control = driver

        If the simulation is animated, the path is plotted using ``path_style``
        and the current goal point, which changes at every time step, is shown
        using ``goal_style``.

        The closest point on the path, the lookahead distance and the goal are all
        found from the position of the part of the vehicle given by ``track``.  By
        default that is the vehicle, and for a
        :class:`~roboticstoolbox.mobile.Vehicle.VehicleTrailer` the lead vehicle.
        ``track`` can be one of its trailers, or its lead vehicle, which has to be
        part of the vehicle being driven, or the driver raises a ``ValueError`` when
        the run is started.  The ``controller`` is what turns the goal into a demand
        for the vehicle, so for reversing a trailer along a path the ``controller``
        steers the vehicle to move the trailer towards the goal.

        .. versionchanged:: 1.6.0
            ``path_style`` accepts a MATLAB-style format string, such as ``"b--"``.
            ``track`` and ``controller`` are new.

        .. seealso:: :class:`RandomPath` ``VehicleBase`` :func:`goal_error`
        """
        super().__init__(
            workspace=workspace,
            speed=speed,
            heading_gain=heading_gain,
            goal_style=goal_style,
            controller=controller,
            verbose=verbose,
            headinggain=headinggain,
            goalmarkerstyle=goalmarkerstyle,
        )
        if isinstance(track, str) and track != "vehicle":
            raise ValueError('track must be "vehicle", or a vehicle or trailer')
        self._track = track

        # this should be a capability of spatialmath.base.getmatrix(), see
        # https://github.com/rai-opensource/spatialmath-python/issues/255
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[0] != 2:
            raise ValueError("path must be a 2xN array, one column per point")

        self._path = path
        self._lookahead = lookahead
        self._progress = 0  # index of the closest point so far, only ever increases

        self._path_style: dict[str, Any] = _merge_style(PATH_STYLE, path_style, Line2D)

    def __str__(self) -> str:
        """
        Convert to string

        :return: driver parameters and state in a compact human readable format
        """

        s = "PurePursuit driver object\n"
        ws = self.workspace
        if ws is None:
            return s + f"  lookahead={self._lookahead}\n"
        s += (
            f"  X {ws[0]} : {ws[1]}; "
            f"Y {ws[2]} : {ws[3]}, "
            f"lookahead={self._lookahead}\n"
        )
        return s

    def _resolve_track(self) -> int | None:
        """
        Find the part of the vehicle that follows the path

        :raises ValueError: ``track`` is not part of the vehicle that is being driven
        :return: None for the lead vehicle, or the index of a trailer
        """
        # not at the top, Vehicle imports this module
        from roboticstoolbox.mobile.Vehicle import VehicleTrailer

        veh = self._attached_vehicle()
        track = self._track
        if isinstance(track, str) or track is veh:
            return None
        if isinstance(veh, VehicleTrailer):
            if track is veh.vehicle:
                return None
            for k, trailer in enumerate(veh.trailers):
                if track is trailer:
                    return k
        raise ValueError("track is not part of the vehicle that is being driven")

    def _tracked_pose(self) -> NDArray:
        """Pose :math:`(x, y, \\theta)` of the part of the vehicle that follows the path"""
        veh = self._attached_vehicle()
        k = self._resolve_track()
        if k is None:
            return np.asarray(veh._x[:3])
        poses, _ = veh.poses(veh._x)  # type: ignore[attr-defined]
        return poses[k + 1]

    def init(self, ax: Axes | None = None) -> None:
        """
        Initialize pure pursuit driving agent

        :param ax: axes in which to draw the path and waypoints, defaults to None

        Called at the start of a simulation run.  If ``ax`` is given, plot the
        path and create the goal marker.

        :raises ValueError: ``track`` is not part of the vehicle being driven
        """
        self._resolve_track()
        self._progress = 0
        if ax is not None:
            ax.plot(self._path[0, :], self._path[1, :], **self._path_style, label="path")
        self._init_goal_marker(ax, label="pursuit goal")

    def demand(self) -> R2:
        """
        Compute speed and steering angle to follow the path

        :return: speed and steering angle demand for ``VehicleBase``

        The goal is the first point on the path, beyond the point closest to the
        vehicle, that is at least ``lookahead`` away from the vehicle.  If there
        is no such point the goal is the end of the path.

        The closest point is found by searching forward along the path from the
        closest point of the last time step, for as long as the points get closer.
        So the progress along the path never goes backwards, and where the path
        crosses itself the vehicle stays on the part of the path that it is on.  It
        starts at the first point of the path.

        .. versionchanged:: 1.6.0
            The closest point is searched for forward from the last one.  It was the
            closest of all the points, which could jump to another part of a path that
            crosses itself or that returns close to the vehicle.
        """

        cp = self._tracked_pose()[0:2]  # current point

        # find the closest point on the path to the current point, searching on from
        # the point that has been reached so that a path that crosses itself, or comes
        # back past the vehicle, does not send it back to an earlier part of the path
        d = np.linalg.norm(self._path.T - cp, axis=1)  # rely on implicit expansion
        i = self._progress
        while i + 1 < len(d) and d[i + 1] <= d[i]:
            i += 1
        self._progress = i

        # find all points on the path at least lookahead distance away
        (k,) = np.where(d[i + 1 :] >= self._lookahead)  # find all points beyond horizon
        if len(k) == 0:
            # no such points, we must be near the end, goal is the end
            goal = self._path[:, -1]
        else:
            # many such points, take the first one beyond look ahead distance
            goal = self._path[:, i + 1 + k[0]]

        return self.driveto(goal)


# ========================================================================= #

if __name__ == "__main__":
    # import unittest

    import roboticstoolbox as rtb

    # veh = rtb.Bicycle(control=rtb.RandomPath(workspace=10), animation="car")
    # print(veh.control)
    # veh.run(20, animate=True)

    # create the path
    path = np.array([[10.0, 10], [10, 60], [80, 80], [50, 10]]).T
    veh = rtb.Bicycle(
        control=rtb.PurePursuit(path, speed=4, lookahead=5, workspace=[0, 100]),
        animation="car",
    )
    print(veh)
    print(veh.control)
    veh.run(60, animate=True)
