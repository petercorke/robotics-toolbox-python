"""
Python Vehicle
@Author: Peter Corke, original MATLAB code and Python version
@Author: Kristian Gibson, initial MATLAB port
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from math import cos, pi, sin, tan
from typing import Any, Callable, Iterator, TypeAlias

import matplotlib.pyplot as plt
from roboticstoolbox.tools.plot import (
    _check_animation_output,
    _render_animation,
    apply_block,
)
import numpy as np
from matplotlib import animation
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from scipy import interpolate

# from matplotlib import patches
# import matplotlib.transforms as mtransforms
from spatialmath import SE2, Polygon2, base

from roboticstoolbox.mobile.Animations import VehicleAnimationBase, VehiclePolygon
from roboticstoolbox.mobile.drivers import VehicleDriverBase
from roboticstoolbox.mobile.workspace import WorkspaceLike, resolve_workspace
from spatialmath.base import environment, isnotebook as _isnotebook
from spatialmath.base import set_window_title
from roboticstoolbox.tools.types import ArrayLike, NDArray

# what can be given as the control for a vehicle, see VehicleBase.control
ControlLike: TypeAlias = (
    ArrayLike | Callable[..., ArrayLike] | interpolate.interp1d | VehicleDriverBase
)


@contextmanager
def _run_settings(
    vehicle: VehicleBase,
    dt: float | None,
    workspace: WorkspaceLike | None,
    grid: bool = True,
    follow: bool = False,
) -> Iterator[None]:
    """
    Use a time step, workspace and view for one run, then put the vehicle's own back

    :param dt: time step, None to use the vehicle's
    :param workspace: workspace of the plot, None to use the vehicle's
    :param grid: show a grid on the plot
    :param follow: the plot follows the vehicle, see :meth:`VehicleBase.run`
    :raises ValueError: if ``dt`` is not positive
    """
    if dt is not None and not dt > 0:
        raise ValueError("dt must be greater than zero")
    saved = vehicle._dt, vehicle._workspace, vehicle._grid, vehicle._follow
    try:
        if dt is not None:
            vehicle._dt = dt
        if workspace is not None:
            vehicle._workspace = resolve_workspace(workspace)
        vehicle._grid = grid
        vehicle._follow = follow
        yield
    finally:
        vehicle._dt, vehicle._workspace, vehicle._grid, vehicle._follow = saved


def _centre_view(ax: Axes, xy: ArrayLike, workspace: NDArray) -> None:
    """
    Centre the view of a plot on ``xy``, the view being the size of ``workspace``

    The grid and the tick labels belong to the axes, so they move with the view.
    """
    hx = (workspace[1] - workspace[0]) / 2
    hy = (workspace[3] - workspace[2]) / 2
    ax.set_xlim(xy[0] - hx, xy[0] + hx)
    ax.set_ylim(xy[1] - hy, xy[1] + hy)


def _shows_figures_inline() -> bool:
    """
    Does the notebook show a figure as an image in the cell output?

    This is the case for the inline backend and for JupyterLite.  The figure cannot
    be updated in place there, so each animation frame is displayed again.
    """
    if not _isnotebook():
        return False
    backend = plt.get_backend().lower()
    return (
        "inline" in backend
        or "matplotlib_inline" in backend
        or environment() == "jupyterlite"
    )


def _refresh_animation_frame(
    fig: Figure | SubFigure | None, dt: float, pause: bool
) -> None:
    """
    Refresh animation for desktop and notebook backends.

    Notebook inline backends do not always animate with ``plt.pause`` alone,
    so we explicitly draw and re-display the figure there.
    """
    if fig is None:
        return

    if not pause:
        try:
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
        except Exception:
            pass
        return

    if _isnotebook():
        try:
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
        except Exception:
            pass

        if _shows_figures_inline():
            try:
                import importlib

                ipdisplay = importlib.import_module("IPython.display")
                ipdisplay.clear_output(wait=True)
                ipdisplay.display(fig)
                return
            except Exception:
                pass

    if dt <= 0:
        raise ValueError("animation pause duration must be greater than zero")
    plt.pause(dt)


class Trailer:
    def __init__(
        self,
        L1: float = 1.0,
        L2: float = 1.0,
        animation: VehicleAnimationBase | str | None = None,
        polygon: Polygon2 | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Create a trailer for a vehicle.

        :param L1: distance of hitch behind the rear axle of preceding vehicle, defaults
            to 1
        :type L1: float, optional
        :param L2: distance of hitch in front of the rear axle of this vehicle, defaults
            to 1
        :type L2: float, optional
        :param animation: Graphical animation of vehicle, defaults to None
        :type animation: :class:`VehicleAnimationBase` subclass, optional
        :param polygon: bounding polygon of vehicle
        :type polygon: :class:`~spatialmath.geom2d.Polygon2`

        The trailer is attached to a vehicle at the hitch point, which is located at a
        distance ``L1`` behind the centre of the rear axle of the preceding vehicle.  The trailer has
        its own rear axle located at a distance ``L2`` behind the hitch point.
        Trailers are modelled as bicycles and may be chained to form multi-trailer systems.  
        """
        self._L1 = L1
        self._L2 = L2

        self._polygon = polygon
        self._animation: VehicleAnimationBase | None = None
        if animation is not None:
            if isinstance(animation, str):
                animation = VehiclePolygon(animation)
            self._animation = animation
        elif polygon is not None:
            self._animation = VehiclePolygon(polygon)

        self._kwargs = kwargs


class VehicleBase(ABC):
    """
    Superclass for vehicle kinematic models
    """

    def __init__(
        self,
        covar: NDArray | None = None,
        speed_max: float = np.inf,
        accel_max: float = np.inf,
        x0: ArrayLike | None = [0, 0, 0],
        dt: float = 0.1,
        control: ControlLike | None = None,
        seed: int | None = 0,
        animation: VehicleAnimationBase | str | None = None,
        verbose: bool = False,
        workspace: WorkspaceLike | None = None,
        polygon: Polygon2 | None = None,
    ) -> None:
        r"""
        Superclass for vehicle kinematic models

        :param covar: odometry covariance, defaults to zero
        :type covar: ndarray(2,2), optional
        :param speed_max: maximum speed, defaults to :math:`\infty`
        :type speed_max: float, optional
        :param accel_max: maximum acceleration, defaults to :math:`\infty`
        :type accel_max: float, optional
        :param x0: Initial state, defaults to (0,0,0)
        :type x0: array_like(3), optional
        :param dt: sample update interval, defaults to 0.1
        :type dt: float, optional
        :param control: vehicle control inputs, defaults to None
        :type control: array_like(2), interp1d, VehicleDriverBase
        :param animation: Graphical animation of vehicle, defaults to None
        :type animation: :class:`VehicleAnimationBase` subclass, optional
        :param verbose: print lots of info, defaults to False
        :type verbose: bool, optional
        :param workspace: dimensions of 2D plot area, defaults to (-10:10) x (-10:10),
            see :func:`~spatialmath.base.graphics.plotvol2`
        :type workspace: float, array_like(2), array_like(4)
        :param polygon: bounding polygon of vehicle
        :type polygon: :class:`~spatialmath.geom2d.Polygon2`

        This is an abstract superclass that simulates the motion of a mobile
        robot under the action of a controller.  The controller provides
        control inputs to the vehicle, and the output odometry is returned.
        The true state, effectively unknowable in practice, is computed
        and accessible.

        The workspace can be specified in several ways:

        ==============  =======  =======
        ``workspace``   x-range  y-range
        ==============  =======  =======
        A (scalar)      -A:A     -A:A
        [A, B]           A:B      A:B
        [A, B, C, D]     A:B      C:D
        ==============  =======  =======

        .. note:: Set ``seed=None`` to have it randomly initialized from the
            operating system.

        .. seealso:: :class:`Bicycle` :class:`Unicycle` :class:`VehicleAnimationBase`
        """

        self._V = covar
        self._dt = dt
        x0v: NDArray
        if x0 is None:
            x0v = np.zeros((3,), dtype=float)
        else:
            x0v = base.getvector(x0)
            if len(x0v) not in (2, 3):
                raise ValueError("x0 must be length 2 or 3")
        self._x0 = x0v
        self._x = x0v.copy()

        self._random = np.random.default_rng(seed)
        self._seed = seed
        self._speed_max = speed_max
        self._accel_max = accel_max
        self._v_prev: list[float] = [0]
        self._steer_prev: list[float] = [0]  # steering angle applied, Bicycle

        self._polygon = polygon
        if isinstance(animation, str):
            animation = VehiclePolygon(animation)
        self._animation = animation
        self._ax: Axes | None = None
        self._timer: Any = None  # Matplotlib Text, when animated

        self._t: float = 0
        self._stopsim = False

        self._verbose = verbose

        # the setter connects a driver agent to this vehicle
        self._control: ControlLike | None = None
        self.control = control
        self._x_hist: list[tuple[float, ...]] = []

        self._workspace: NDArray | None = resolve_workspace(workspace)
        self._grid = True  # grid on the plot, set for a run by _run_settings
        self._follow = False  # the plot follows the vehicle, ditto

    def __str__(self) -> str:
        """
        String representation of vehicle (superclass)

        :return: String representation of vehicle object
        :rtype: str
        """
        s = f"{self.__class__.__name__}: "
        s += f"x = {base.array2str(self._x)}"
        return s

    def __repr__(self) -> str:
        """
        Convert to string, same as :meth:`__str__`

        :return: String representation of vehicle object
        """
        return str(self)

    def f(self, x: ArrayLike, odo: ArrayLike, v: ArrayLike | None = None) -> NDArray:
        r"""
        State transition function

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3), ndarray(n,3)
        :param odo: vehicle odometry :math:`(\delta_d, \delta_\theta)`
        :type odo: array_like(2)
        :param v: additive odometry noise, defaults to (0,0)
        :type v: array_like(2), optional
        :return: predicted vehicle state
        :rtype: ndarray(3)

        Predict the next state based on current state and odometry
        value.  ``v`` is a random variable that represents additive
        odometry noise for simulation purposes.

        .. math::

            f: \vec{x}_k, \delta_d, \delta_\theta \mapsto \vec{x}_{k+1}

        For particle filters it is useful to apply the odometry to the
        states of all particles and this can be achieved if ``x`` is a 2D
        array with one state per row.  ``v`` is ignored in this case.

        .. note:: This is the state update equation used for EKF localization.

        .. seealso:: :meth:`deriv` :meth:`Fx` :meth:`Fv`
        """
        odo = base.getvector(odo, 2)

        if isinstance(x, np.ndarray) and x.ndim == 2:
            # x is Nx3 set of vehicle states, do vectorized form
            # used by particle filter
            dd, dth = odo
            thetas = x[:, 2]
            return (
                np.array(x)
                + np.c_[
                    dd * np.cos(thetas),
                    dd * np.sin(thetas),
                    np.full(thetas.shape, dth),
                ]
            )
        else:
            # x is a vector
            x = base.getvector(x, 3)
            dd, dth = odo
            theta = x[2]

            if v is not None:
                v = base.getvector(v, 2)
                dd += v[0]
                dth += v[1]

            return x + np.r_[dd * np.cos(theta), dd * np.sin(theta), dth]

    def Fx(self, x: ArrayLike, odo: ArrayLike) -> NDArray:
        r"""
        Jacobian of state transition function df/dx

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :param odo: vehicle odometry :math:`(\delta_d, \delta_\theta)`
        :type odo: array_like(2)
        :return: Jacobian matrix
        :rtype: ndarray(3,3)

        Returns the Jacobian matrix :math:`\frac{\partial \vec{f}}{\partial \vec{x}}` for
        the given state and odometry.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fv`
        """
        dd, dth = odo
        theta = x[2]

        # fmt: off
        J = np.array([
                [1,   0,  -dd * sin(theta)],
                [0,   1,   dd * cos(theta)],
                [0,   0,   1],
            ])
        # fmt: on
        return J

    def Fv(self, x: ArrayLike, odo: ArrayLike) -> NDArray:
        r"""
        Jacobian of state transition function df/dv

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :param odo: vehicle odometry :math:`(\delta_d, \delta_\theta)`
        :type odo: array_like(2)
        :return: Jacobian matrix
        :rtype: ndarray(3,2)

        Returns the Jacobian matrix :math:`\frac{\partial \vec{f}}{\partial \vec{v}}` for
        the given state and odometry.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx`
        """
        dd, dth = odo
        theta = x[2]

        # fmt: off
        J = np.array([
                [cos(theta),    0],
                [sin(theta),    0],
                [0,           1],
            ])
        # fmt: on
        return J

    @property
    def control(self) -> ControlLike | None:
        """
        Get/set vehicle control (superclass)

        :getter: Returns vehicle's control
        :setter: Sets the vehicle's control
        :type: 2-tuple, callable, interp1d or VehicleDriver

        This is the input to the vehicle during a simulation performed
        by :meth:`run`.  The control input can be:

            * a constant tuple as the control inputs to the vehicle
            * a function called as ``f(vehicle, t, x)`` that returns a tuple
            * an interpolator called as ``f(t)`` that returns a tuple
            * a driver agent, subclass of :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase`

        Example:

        .. runblock:: pycon

            >>> from roboticstoolbox import Bicycle, RandomPath
            >>> bike = Bicycle()
            >>> bike.control = RandomPath(workspace=10)
            >>> print(bike)

        .. seealso:: :meth:`run` :meth:`eval_control` :obj:`scipy.interpolate.interp1d` :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase`
        """
        return self._control

    @control.setter
    def control(self, control: ControlLike | None) -> None:
        self._control = control
        if isinstance(control, VehicleDriverBase):
            # if this is a driver agent, connect it to the vehicle
            control.vehicle = self

    def eval_control(self, control: ControlLike | None, x: ArrayLike) -> NDArray:
        """
        Evaluate vehicle control input (superclass method)

        :param control: vehicle control
        :type control: array_like(2), callable, interp1d, VehicleDriverBase
        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :raises ValueError: bad control
        :return: vehicle control inputs
        :rtype: ndarray(2)

        Evaluates the control for this time step and state. Control is set
        by the :meth:`control` property to:

            * a constant tuple as the control inputs to the vehicle
            * a function called as ``f(vehicle, t, x)`` that returns a tuple
            * an interpolator called as f(t) that returns a tuple
            * a driver agent, subclass of :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase`

        Vehicle steering, speed and acceleration limits are applied to the
        result before being input to the vehicle model.

        .. seealso:: :meth:`run` :meth:`control` :func:`scipy.interpolate.interp1d`
        """
        u: ArrayLike
        if base.isvector(control, 2):
            # control is a constant
            u = base.getvector(control, 2)

        elif isinstance(control, VehicleDriverBase):
            # vehicle has a driver object
            u = control.demand()

        elif isinstance(control, interpolate.interp1d):
            # control is an interp1d object
            u = control(self._t)

        elif callable(control):
            # control is a user function of time and state
            u = control(self, self._t, x)

        else:
            raise ValueError("bad control specified")

        # apply limits
        ulim = self.u_limited(u)
        return ulim

    @staticmethod
    def _rate_limited(x: float, x_prev: float, rate_max: float, dt: float) -> float:
        """Limit the change of ``x`` from ``x_prev`` in one time step to ``rate_max``"""
        change = rate_max * dt
        return float(np.clip(x, x_prev - change, x_prev + change))

    def limits_va(self, v: float, v_prev: list[float], update: bool = True) -> float:
        """
        Apply velocity and acceleration limits (superclass)

        :param v: desired velocity
        :type v: float
        :param v_prev: previous velocity, reference to list
        :type v_prev: list with single element
        :param update: store the allowed velocity in ``v_prev``, defaults to True
        :type update: bool, optional
        :return: allowed velocity
        :rtype: float

        Determine allowable velocity given desired velocity, speed and
        acceleration limits.

        .. note:: This function requires previous velocity, ``v_prev`` to enable
            acceleration limiting.  This is passed as a reference to a mutable value,
            a single-element list. This is reset to zero at the start of each simulation.

        .. versionchanged:: 1.6.0
            ``update`` is new.  ``deriv`` used to change ``v_prev`` by applying the
            limits, so evaluating it changed the acceleration limit of later steps.
        """
        # acceleration limit, relative to the velocity actually applied last time
        vp = v_prev[0]
        if self._accel_max is not None:
            v = self._rate_limited(v, vp, self._accel_max, self._dt)
        # speed limit
        if self._speed_max is not None:
            v = np.clip(v, -self._speed_max, self._speed_max)

        # The next acceleration limit starts from the velocity actually applied.
        if update:
            v_prev[0] = v
        return v

    def polygon(self, q: ArrayLike) -> Polygon2:
        """
        Bounding polygon at vehicle configuration

        :param q: vehicle configuration :math:`(x, y, \theta)`
        :type q: array_like(3)
        :return: bounding polygon of vehicle at configuration ``q``
        :rtype: :class:`~spatialmath.geom2d.Polygon2`
        :raises ValueError: the vehicle has no bounding polygon

        The bounding polygon of the vehicle is returned for the configuration
        ``q``.  Can be used for collision checking using the :meth:`~spatialmath.geom2d.Polygon2.intersects`
        method.

        .. seealso:: :class:`~spatialmath.geom2d.Polygon2`
        """
        if self._polygon is None:
            raise ValueError("vehicle has no bounding polygon")
        return self._polygon.transformed(SE2(q))

    # This function is overridden by the child class
    @abstractmethod
    def deriv(self, x: ArrayLike, u: ArrayLike, limits: bool = True) -> NDArray:
        pass

    def u_limited(self, u: ArrayLike, update: bool = True) -> NDArray:
        """
        Apply vehicle velocity, acceleration and steering limits (superclass)

        This function is overridden by the child class.
        """
        raise NotImplementedError("u_limited must be provided by the subclass")

    def add_driver(self, driver: VehicleDriverBase) -> None:
        """
        Add a driver agent (superclass)

        :param driver: a driver agent object
        :type driver: VehicleDriverBase subclass

        .. warning:: Deprecated.  Use ``vehicle.control = driver`` instead.

        .. seealso:: :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase` :meth:`control`
        """

        warnings.warn("add_driver is deprecated, use veh.control=driver instead")
        self._control = driver
        driver._veh = self

    def run(
        self,
        T: float = 10,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
        dt: float | None = None,
        workspace: WorkspaceLike | None = None,
        grid: bool = True,
        follow: bool = False,
    ) -> NDArray:
        r"""
        Simulate motion of vehicle (superclass)

        :param T: Simulation time in seconds, defaults to 10
        :type T: float, optional
        :param x0: Initial state, defaults to value given to Vehicle constructor
        :type x0: array_like(3), or array_like(3+m) for a vehicle with ``m`` trailers
        :param control: vehicle control inputs for this run, defaults to the ``control`` of the vehicle
        :type control: array_like(2), callable, driving agent
        :param animate: Enable graphical animation of vehicle, defaults to True
        :type animate: bool, optional
        :param dt: time step for this run, defaults to the ``dt`` of the vehicle
        :type dt: float, optional
        :param workspace: workspace of the animation for this run, defaults to the
            ``workspace`` of the vehicle
        :type workspace: float, array_like(2) or array_like(4), optional
        :param grid: show a grid on the plot, defaults to True
        :type grid: bool, optional
        :param follow: the plot follows the vehicle, defaults to False
        :type follow: bool, optional
        :return: State trajectory, each row is :math:`(x,y,\theta)`, followed by the
            trailer angles :math:`\delta_i` for a vehicle with trailers.
        :rtype: ndarray(n,3+m)

        Runs the vehicle simulation for ``T`` seconds and optionally plots
        an animation.  The method :meth:`step` performs each time step.

        The control inputs are provided by ``control`` which can be:

            * a constant tuple as the control inputs to the vehicle
            * a function called as ``f(vehicle, t, x)`` that returns a tuple
            * an interpolator called as ``f(t)`` that returns a tuple, see
              SciPy interp1d
            * a driver agent, subclass of :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase`

        This is evaluated by :meth:`eval_control` which applies velocity,
        acceleration and steering limits.

        The simulation can be stopped prematurely by the control function
        calling :meth:`stopsim`.

        .. note::
            * the simulation is fixed-time step with the step given by ``dt``, or
              by the ``dt`` attribute set by the constructor if it is not given.
              ``dt`` also sets the acceleration limit.
            * integration uses rectangular integration.

        If ``follow`` is True the vehicle stays in the middle of the plot, and the
        grid, tick labels and anything else on the plot move past it.  This is for a
        run that covers a long distance, which in a fixed plot makes the vehicle
        tiny.  The size of the view is the size of ``workspace``, and it is centred
        on the vehicle, or on the leading vehicle if there are trailers.

        A ``control`` given here is used for this run only, and the ``control`` of the
        vehicle, from the constructor or :meth:`control`, is put back afterwards.

        .. versionchanged:: 1.6.0
            ``dt``, ``workspace``, ``grid`` and ``follow`` are new.  A ``control`` given
            here is for that run only.  It used to replace the ``control`` of the
            vehicle for good.

        .. seealso:: :meth:`init` :meth:`step` :meth:`control` :meth:`run_animation`
        """

        lead = self._lead_vehicle()  # the vehicle that owns the plot, or self
        own_control = self._control  # for after a run with its own control
        try:
            with _run_settings(lead, dt, workspace, grid, follow):
                self.init(control=control, animate=animate, x0=x0)

                for i in range(round(T / self.dt)):
                    self.step(animate=animate)

                    # check for user requested stop
                    if lead._stopsim:
                        print("USER REEQUESTED STOP AT time", self._t)
                        break

                if animate and lead._animation is not None and lead._ax is not None:
                    # The last frame has been shown.  Close the figure, or the notebook
                    # shows the open figure again when the cell finishes.
                    if _shows_figures_inline() and isinstance(lead._ax.figure, Figure):
                        plt.close(lead._ax.figure)
        finally:
            if control is not None:
                self.control = own_control  # the setter connects a driver agent
        return self.x_hist

    def run_animation(
        self,
        T: float = 10,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        format: str | None = None,
        file: str | None = None,
        dt: float | None = None,
        workspace: WorkspaceLike | None = None,
        grid: bool = True,
        follow: bool = False,
    ) -> animation.FuncAnimation | str | None:
        r"""
        Simulate motion of vehicle and animate it (superclass)

        :param T: Simulation time in seconds, defaults to 10
        :type T: float, optional
        :param x0: Initial state, defaults to value given to Vehicle constructor
        :type x0: array_like(3) or array_like(2)
        :param control: vehicle control inputs, defaults to None
        :type control: array_like(2), callable, driving agent
        :param format: Output format, see :meth:`animate`
        :type format: str, optional
        :param file: File name
        :type file: str, optional
        :param dt: time step for this run, defaults to the ``dt`` of the vehicle
        :type dt: float, optional
        :param workspace: workspace of the animation for this run, defaults to the
            ``workspace`` of the vehicle
        :type workspace: float, array_like(2) or array_like(4), optional
        :param grid: show a grid on the plot, defaults to True
        :type grid: bool, optional
        :param follow: the plot follows the vehicle, with a view the size of
            ``workspace``, see :meth:`run`, defaults to False
        :type follow: bool, optional
        :raises ValueError: ``file`` is None for ``format`` ``"gif"`` or ``"mp4"``,
            or ``format`` is not recognised
        :return: Matplotlib animation object, or the video as a string
        :rtype: :class:`matplotlib.animation.FuncAnimation` or str or None

        This is :meth:`run` without a live display, followed by :meth:`animate` of
        the path it returns::

            path = veh.run(T, x0=x0, control=control, animate=False, dt=dt)
            veh.animate(path, format=format, file=file, dt=dt, workspace=workspace)

        For example, for an HTML video in a Jupyter notebook::

            html = veh.run_animation(T=20, format="html")
            HTML(html)

        The control inputs are provided by ``control`` which can be:

            * a constant tuple as the control inputs to the vehicle
            * a function called as ``f(vehicle, t, x)`` that returns a tuple
            * an interpolator called as ``f(t)`` that returns a tuple, see
              SciPy interp1d
            * a driver agent, subclass of :class:`~roboticstoolbox.mobile.drivers.VehicleDriverBase`

        .. versionchanged:: 1.6.0
            ``control`` and ``x0`` are used, they were ignored before.  ``dt`` and
            ``workspace``, ``grid`` and ``follow`` are new.

        .. seealso:: :meth:`run` :meth:`animate`
        """
        path = self.run(T, x0=x0, control=control, animate=False, dt=dt)
        return self.animate(
            path,
            format=format,
            file=file,
            dt=dt,
            workspace=workspace,
            grid=grid,
            follow=follow,
        )

    def animate(
        self,
        path: ArrayLike,
        format: str | None = None,
        file: str | None = None,
        dt: float | None = None,
        workspace: WorkspaceLike | None = None,
        grid: bool = True,
        follow: bool = False,
    ) -> animation.FuncAnimation | str | None:
        r"""
        Animate a path (superclass)

        :param path: state trajectory, as returned by :meth:`run`, one row per time
            step
        :type path: ndarray(n,3)
        :param format: Output format
        :type format: str, optional
        :param file: File name
        :type file: str, optional
        :param dt: time between frames, defaults to the ``dt`` of the run that made
            the last history, else the ``dt`` of the vehicle
        :type dt: float, optional
        :param workspace: workspace of the animation, defaults to the ``workspace``
            of the vehicle
        :type workspace: float, array_like(2) or array_like(4), optional
        :param grid: show a grid on the plot, defaults to True
        :type grid: bool, optional
        :param follow: the plot follows the vehicle, with a view the size of
            ``workspace``, see :meth:`run`, defaults to False
        :type follow: bool, optional
        :raises ValueError: ``file`` is None for ``format`` ``"gif"`` or ``"mp4"``,
            or ``format`` is not recognised
        :return: Matplotlib animation object, or the video as a string
        :rtype: :class:`matplotlib.animation.FuncAnimation` or str or None

        Replays ``path`` as an animation, in various formats::

            ``format``    ``file``   description
            ============  =========  ============================
            ``"html"``    str, None  return HTML5 video
            ``"jshtml"``  str, None  return JS+HTML video
            ``"gif"``     str        return animated GIF
            ``"mp4"``     str        return MP4/H264 video
            ``None``                 return a ``FuncAnimation`` object

        The allowables types for ``file`` are given in the second column.  A str
        value is the file name.  If ``None`` is an option then return the video as a string.

        Nothing is simulated: each frame draws one row of ``path``, so it can be
        replayed, at another ``dt`` or in a different format, and the vehicle state
        is not used.  The ``HTML5`` format needs ``ffmpeg``.

        For the last case, a reference to the animation object must be held if used for
        animation in a Jupyter cell::

            path = veh.run(20, animate=False)
            anim = veh.animate(path)

        For a vehicle with trailers the path has a row :math:`(x, y, \theta,
        \delta_i, \cdots)` per time step.

        .. versionadded:: 1.6.0

        .. seealso:: :meth:`run` :meth:`run_animation` :meth:`plot_xy`
        """
        path = np.asarray(path, dtype=float)
        if dt is None:
            dt = getattr(self, "_hist_dt", self.dt)
        veh = self._lead_vehicle()
        if veh._animation is None:
            raise ValueError("the vehicle has no animation to show")
        _check_animation_output(format, file)

        # The settings are put back when this returns, but the frames of the animation
        # are drawn later, so the view for ``follow`` goes with the frame function.
        with _run_settings(veh, dt, workspace, grid):
            self._init_graphics()
            assert veh._ax is not None  # nosec B101: narrows the type for mypy
            ax = veh._ax
            view = veh.workspace
            if follow and view is None:
                raise ValueError("follow needs a workspace, the size of the view")

            def frame(k: int) -> None:
                self.plot(path[k])
                if follow and view is not None:
                    _centre_view(ax, path[k][:2], view)

            fig = ax.figure
            anim = animation.FuncAnimation(
                fig=fig,  # type: ignore[arg-type]
                func=frame,
                frames=len(path),
                interval=dt * 1000,
                blit=False,
                repeat=False,
            )
            return _render_animation(anim, fig, format, file, dt)

    def init(
        self,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
    ) -> None:
        """
        Initialize for simulation (superclass)

        :param x0: Initial state, defaults to value given to Vehicle constructor
        :type x0: array_like(3) or array_like(2)


        Performs the following initializations:

            #. Clears the state history
            #. Set the private random number generator to initial value
            #. Sets state :math:`x = x_0`
            #. Sets previous velocity to zero
            #. If a driver is attached, initialize it
            #. If animation is enabled, initialize that

        If animation is enabled by constructor and no animation object is given,
        use a default ``VehiclePolygon("car")``

        .. seealso:: :class:`VehicleAnimationBase` :meth:`run`
        """
        if x0 is not None:
            self._x = base.getvector(x0, 3)
        else:
            self._x = self._x0.copy()

        self._x_hist = []
        self._hist_dt = self._dt  # time step of the history

        if self._seed is not None:
            self._random = np.random.default_rng(self._seed)

        if control is not None:
            # override control, the setter connects a driver agent
            self.control = control

        self._t = 0
        self._v_prev = [0]
        self._steer_prev = [0]

        # initialize the graphics
        if animate and self._animation is not None:
            self._init_graphics()

        # initialize the driver, which draws in the axes if there are any.  A driver
        # that is attached to something else, a VehicleTrailer, is initialized by that.
        if isinstance(self._control, VehicleDriverBase) and self._control.vehicle is self:
            self._control.init(
                ax=self._ax if animate and self._animation is not None else None
            )

    def _lead_vehicle(self) -> VehicleBase:
        """The vehicle that owns the plot and the time step, itself or the lead one"""
        return self

    def _init_graphics(self) -> None:
        """Make the plot and add the vehicle animation to it"""
        assert self._animation is not None  # nosec B101: narrows the type for mypy
        self._ax = base.plotvol2(self.workspace)

        self._ax.set_xlabel("x")
        self._ax.set_ylabel("y")
        self._ax.set_aspect("equal")
        self._ax.grid(self._grid)  # explicit, as Matplotlib's default may be on
        if self._follow and self.workspace is None:
            raise ValueError("follow needs a workspace, which is the size of the view")
        set_window_title(
            self._ax.figure,
            f"Robotics Toolbox for Python (Figure {self._ax.figure.number})",  # type: ignore[union-attr]
        )

        self._animation.add(ax=self._ax)  # add vehicle animation to axis
        self._timer = plt.figtext(0.85, 0.95, "")  # display time counter

    def _follow_view(self, xy: ArrayLike) -> None:
        """Centre the view of the plot on ``xy``, if the plot follows the vehicle"""
        workspace = self.workspace
        if self._follow and self._ax is not None and workspace is not None:
            _centre_view(self._ax, xy, workspace)

    def plot(self, x: ArrayLike) -> None:
        if self._animation is not None:
            self._animation.update(x)
            self._follow_view(x)

    def step(
        self,
        u: ControlLike | None = None,
        animate: bool = True,
        pause: bool = True,
    ) -> NDArray:
        r"""
        Step simulator by one time step (superclass)

        :return: odometry :math:`(\delta_d, \delta_\theta)`
        :rtype: ndarray(2)

        #. Obtain the vehicle control inputs
        #. Integrate the vehicle state forward one timestep
        #. Updates the stored state and state history
        #. Update animation if enabled.
        #. Returns the odometry

        - ``veh.step((vel, steer))`` for a Bicycle vehicle model
        - ``veh.step((vel, turn_rate))`` for a Unicycle vehicle model
        - ``veh.step()`` as above but control is taken from the ``control``
          attribute which might be a function or driver agent.


        Example:

        .. runblock:: pycon

            >>> from roboticstoolbox import Bicycle
            >>> bike = Bicycle()  # default bicycle model
            >>> bike.step((1, 0.2))  # one step: v=1, γ=0.2
            >>> bike.x
            >>> bike.step((1, 0.2))  # another step: v=1, γ=0.2
            >>> bike.x

        .. note:: Vehicle control input limits are applied.

        The distance component of the odometry is signed: reverse motion gives
        a negative distance.

        .. seealso:: :func:`control`, ``update``, :func:`run`
        """
        # determine vehicle control
        if u is not None:
            u = self.eval_control(u, self._x)
        else:
            u = self.eval_control(self._control, self._x)

        # update state
        xd = self._dt * self.deriv(self._x, u)  # delta state
        theta = self._x[2]
        distance = xd[0] * cos(theta) + xd[1] * sin(theta)

        # update state vector
        self._x += xd
        self._x_hist.append(tuple(self._x))

        # print('VEH', u, self.x)

        # odometry comes from change in state vector
        odo = np.r_[distance, xd[2]]

        if self._V is not None:
            odo += self.random.multivariate_normal((0, 0), self._V)

        # do the graphics
        if animate and self._animation:
            self.plot(self._x)
            # if self._timer is not None:
            #     self._timer.set_text(f"t = {self._t:.2f}")
            _refresh_animation_frame(
                self._ax.figure if self._ax else None, self._dt, pause
            )
            # plt.show(block=False)
            # pass

        self._t += self._dt

        # be verbose
        if self._verbose:
            print(
                f"{self._t:8.2f}: u=({u[0]:8.2f}, {u[1]:8.2f}), x=({self._x[0]:8.2f},"
                f" {self._x[1]:8.2f}, {self._x[2]:8.2f})"
            )

        return odo

    @property
    def workspace(self) -> NDArray | None:
        """
        Size of robot workspace (superclass)

        :return: workspace bounds [xmin, xmax, ymin, ymax]
        :rtype: ndarray(4)

        Returns the bounds of the workspace as specified by constructor
        option ``workspace``
        """

        # get workspace specified for Vehicle or from its driver
        if self._workspace is not None:
            return self._workspace
        if self._control is not None and hasattr(self._control, "_workspace"):
            return getattr(self._control, "_workspace")
        return None

    @workspace.setter
    def workspace(self, workspace: WorkspaceLike | None) -> None:
        self._workspace = resolve_workspace(workspace)

    @property
    def x(self) -> NDArray:
        r"""
        Get vehicle state/configuration (superclass)

        :return: Vehicle state :math:`(x, y, \theta)`
        :rtype: ndarray(3)

        .. seealso:: :meth:`q`
        """
        return self._x

    @property
    def q(self) -> NDArray:
        r"""
        Get vehicle state/configuration (superclass)

        :return: Vehicle state :math:`(x, y, \theta)`
        :rtype: ndarray(3)

        .. seealso:: :meth:`x`
        """
        return self._x

    @property
    def x0(self) -> NDArray:
        r"""
        Get vehicle initial state/configuration (superclass)

        :return: Vehicle state :math:`(x, y, \theta)`
        :rtype: ndarray(3)

        Set by :class:`VehicleBase` subclass constructor.  The state is set to this value
        at the beginning of each simulation run.

        .. seealso:: :meth:`run`
        """
        return self._x0

    @x0.setter
    def x0(self, x0: ArrayLike) -> None:
        r"""
        Set vehicle initial state/configuration (superclass)

        :param x0: Vehicle state :math:`(x, y, \theta)`
        :type x0: array_like(3)

        The state is set to this value at the beginning of each simulation
        run.  Overrides the value set by :class:`VehicleBase` subclass constructor.

        .. seealso:: :func:`run`
        """
        self._x0 = base.getvector(x0, 3)

    @property
    def random(self) -> np.random.Generator:
        """
        Get private random number generator

        :return: NumPy random number generator
        :rtype: :class:`numpy.random.Generator`

        Has methods including:

            - :meth:`integers(low, high, size, endpoint) <numpy.random.Generator.integers>`
            - :meth:`random(size) <numpy.random.Generator.random>`
            - :meth:`uniform(low, high, size) <numpy.random.Generator.uniform>`
            - :meth:`normal(mean, std, size) <numpy.random.Generator.normal>`
            - :meth:`multivariate_normal(mean, covar, size) <numpy.random.Generator.multivariate_normal>`

        The generator is initialized with the seed provided at constructor
        time every time :meth:`init` is called.

        .. seealso:: :meth:`init` :func:`numpy.random.default_rng`
        """
        return self._random

    @property
    def x_hist(self) -> NDArray:
        """
        Get vehicle state/configuration history (superclass)

        :return: Vehicle state history
        :rtype: ndarray(n,3)

        The state :math:`(x, y, \theta)` at each time step resulting from a
        simulation run, one row per timestep.

        .. seealso:: :meth:`run`
        """
        return np.array(self._x_hist)

    @property
    def speed_max(self) -> float:
        """
        Get maximum speed of vehicle (superclass)

        :return: maximum speed
        :rtype: float

        Set by :meth:`VehicleBase` subclass constructor.

        .. seealso:: :meth:`accel_max` ``steer_max`` :meth:`u_limited`
        """
        return self._speed_max

    @property
    def accel_max(self) -> float:
        """
        Get maximum acceleration of vehicle (superclass)

        :return: maximum acceleration
        :rtype: float

        Set by :meth:`VehicleBase` subclass constructor.

        .. seealso:: :meth:`speed_max` ``steer_max`` :meth:`u_limited`
        """
        return self._accel_max

    @property
    def dt(self) -> float:
        """
        Get sample time (superclass)

        :return: discrete time step for simulation
        :rtype: float

        Set by :meth:`VehicleBase` subclass constructor.  Used by
        :meth:`step` to update state.

        .. seealso:: :meth:`run`
        """
        return self._dt

    @property
    def verbose(self) -> bool:
        """
        Get verbosity (superclass)

        :return: verbosity level
        :rtype: bool

        Set by :class:`VehicleBase` subclass constructor.
        """
        return self._verbose

    @verbose.setter
    def verbose(self, verbose: bool) -> None:
        """
        Set verbosity (superclass)

        :return: verbosity level
        :rtype: bool

        Set by :class:`VehicleBase` subclass constructor.
        """
        self._verbose = verbose

    def stopsim(self) -> None:
        """
        Stop the simulation (superclass)

        A control function can stop the simulation initiated by the ``run``
        method.

        .. seealso:: :meth:`run`
        """
        self._stopsim = True

    def plot_xy(self, *args: Any, block: bool | None = None, **kwargs: Any) -> None:
        """
        Plot xy-path from history

        :param block: ``None`` leaves showing the figure to the environment (no
            ``plt.show`` call), ``False`` shows it and returns at once, ``True`` shows
            it and waits until it is closed; ignored by notebook backends,
            defaults to None
        :param args: positional arguments passed to :meth:`~matplotlib.axes.Axes.plot`
        :param kwargs: keyword arguments passed to :meth:`~matplotlib.axes.Axes.plot`

        The :math:`(x,y)` trajectory from the simulation history is plotted as
        :math:`x` vs :math:`y`.

        .. seealso:: :meth:`run` :meth:`plot_xyt`
        """
        xyt = self.x_hist
        plt.plot(xyt[:, 0], xyt[:, 1], *args, **kwargs)
        apply_block(block)

    def plot_xyt(self, block: bool | None = None, **kwargs: Any) -> None:
        """
        Plot configuration vs time from history

        :param block: ``None`` leaves showing the figure to the environment (no
            ``plt.show`` call), ``False`` shows it and returns at once, ``True`` shows
            it and waits until it is closed; ignored by notebook backends,
            defaults to None
        :param kwargs: keyword arguments passed to :meth:`~matplotlib.axes.Axes.plot`

        The :math:`(x,y, \theta)` trajectory from the simulation history is plotted
        against time.

        .. seealso:: :meth:`run` :meth:`plot_xy`
        """
        xyt = self.x_hist
        t = np.arange(xyt.shape[0]) * self._hist_dt
        plt.plot(t, xyt, **kwargs)
        plt.xlabel("time (s)")
        plt.legend(["x", "y", "$\\theta$"])
        apply_block(block)


# ========================================================================= #


class Bicycle(VehicleBase):
    """
    Bicycle kinematic model
    """

    def __init__(
        self,
        L: float = 1,
        steer_max: float = 0.45 * pi,
        steer_rate_max: float = np.inf,
        **kwargs: Any,
    ) -> None:
        r"""
        Create bicycle kinematic model

        :param L: wheel base, defaults to 1
        :type L: float, optional
        :param steer_max: maximum steering angle, defaults to :math:`0.45\pi`
        :type steer_max: float, optional
        :param steer_rate_max: maximum rate of change of the steering angle in
            rad/s, defaults to :math:`\infty`
        :type steer_rate_max: float, optional
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        Model the motion of a bicycle model with equations of motion given by:

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \frac{v}{L} \tan \gamma

        where :math:`v` is the velocity in body frame x-direction, and 
        :math:`\gamma` is the angle of the steered wheel.

        The speed, acceleration, steering angle and steering rate limits are applied
        to the demand, in that order for each, by :meth:`u_limited`.  The steering
        rate limit is relative to the steering angle applied at the previous time
        step, as the acceleration limit is to the previous speed.  The vehicle starts
        a run at rest with the wheel straight, :math:`\gamma = 0`.

        .. versionchanged:: 1.6.0
            ``steer_rate_max`` is new.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx` meth:`Fv` :class:`VehicleBase`
        """
        super().__init__(**kwargs)

        self._l = L
        self._steer_max = steer_max
        self._steer_rate_max = steer_rate_max

    def __str__(self) -> str:

        s = super().__str__()
        s += (
            f"\n  L={self._l}, steer_max={self._steer_max:g},"
            f" speed_max={self._speed_max:g}, accel_max={self._accel_max:g}"
        )
        if np.isfinite(self._steer_rate_max):
            s += f", steer_rate_max={self._steer_rate_max:g}"
        return s

    @property
    def l(self) -> float:
        """
        Vehicle wheelbase

        :return: vehicle wheelbase
        :rtype: float
        """
        return self._l

    @property
    def radius_min(self) -> float:
        r"""
        Vehicle turning radius

        :return: radius of minimum possible turning circle
        :rtype: float

        Minimum turning radius based on maximum steered wheel angle and wheelbase.

        .. math::
            \frac{l}{\tan \gamma_{max}}

        .. seealso:: :meth:`curvature_max`
        """
        return self.l / np.tan(self.steer_max)

    @property
    def curvature_max(self) -> float:
        r"""
        Vehicle maximum path curvature

        :return: maximum curvature
        :rtype: float

        Maximum path curvature based on maximum steered wheel angle and wheelbase.

        .. math::
            \frac{\tan \gamma_{max}}{l}

        .. seealso:: :meth:`radius_min`
        """
        return 1.0 / self.radius_min

    @property
    def steer_max(self) -> float:
        """
        Vehicle maximum steered wheel angle

        :return: maximum angle
        :rtype: float
        """
        return self._steer_max

    @property
    def steer_rate_max(self) -> float:
        """
        Vehicle maximum rate of change of the steered wheel angle

        :return: maximum rate in rad/s
        :rtype: float

        .. versionadded:: 1.6.0
        """
        return self._steer_rate_max

    def deriv(self, x: ArrayLike, u: ArrayLike, limits: bool = True) -> NDArray:
        r"""
        Time derivative of state

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :param u: control input :math:`(v, \gamma)`
        :type u: array_like(2)
        :param limits: limits are applied to input, default True
        :type limits: bool
        :return: state derivative :math:`(\dot{x}, \dot{y}, \dot{\theta})`
        :rtype: ndarray(3)

        Returns the time derivative of state (3x1) at the state ``x`` with velocity :math:`v`
        and steered wheel angle :math:`\gamma`

        .. math::
                    \dot{x} &= v \cos \theta \\
                    \dot{y} &= v \sin \theta \\
                    \dot{\theta} &= \frac{v}{L} \tan \gamma

        If ``limits`` is True then speed, acceleration and steer-angle limits are
        applied to ``u``.

        .. seealso:: :meth:`f`
        """

        # unpack some variables
        theta = x[2]

        if limits:
            u = self.u_limited(u, update=False)
        v = u[0]
        gamma = u[1]

        return v * np.r_[cos(theta), sin(theta), tan(gamma) / self.l]

    def u_limited(self, u: ArrayLike, update: bool = True) -> NDArray:
        r"""
        Apply vehicle velocity, acceleration and steering limits

        :param u: Desired vehicle inputs :math:`(v, \gamma)`
        :type u: array_like(2)
        :param update: remember the speed (and steering angle) that is applied, which
            is what the acceleration limit is relative to, defaults to True.  Only
            :meth:`step` should do this, and :meth:`deriv` does not.
        :type update: bool, optional
        :return: Allowable vehicle inputs :math:`(v, \gamma)`
        :rtype: ndarray(2)

        Velocity and acceleration limits are applied to :math:`v` and
        steered wheel angle limits are applied to :math:`\gamma`.
        """
        # limit speed and acceleration, then the steer angle and its rate of change
        ulim = np.array(u, dtype=float)
        ulim[0] = self.limits_va(u[0], self._v_prev, update)
        gamma = self._rate_limited(
            u[1], self._steer_prev[0], self._steer_rate_max, self._dt
        )
        ulim[1] = np.clip(gamma, -self._steer_max, self._steer_max)
        if update:
            self._steer_prev[0] = ulim[1]

        return ulim


# ========================================================================= #


class Unicycle(VehicleBase):
    """
    Unicycle kinematic model
    """

    def __init__(self, W: float = 1, steer_max: float = np.inf, **kwargs: Any) -> None:
        r"""
        Create unicycle kinematic model

        :param W: vehicle width, defaults to 1
        :type W: float, optional
        :param steer_max: maximum turn rate
        :type steer_max: float
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        Model the motion of a unicycle model with equations of motion given by:

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \omega

        where :math:`v` is the velocity in body frame x-direction, and 
        :math:`\omega` is the turn rate.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx` meth:`Fv` :class:`Vehicle`
        """
        super().__init__(**kwargs)
        self._W = W
        self._steer_max = steer_max

    def __str__(self) -> str:

        s = super().__str__()
        s += (
            f"\n  W={self._W}, steer_max={self._steer_max:g},"
            f" vel_max={self._speed_max}, accel_max={self._accel_max}"
        )
        return s

    def deriv(
        self,
        x: ArrayLike,
        u: ArrayLike,
        limits: bool = True,
    ) -> NDArray:
        r"""
        Time derivative of state

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :param u: control input :math:`(v, \omega)`
        :type u: array_like(2)
        :param limits: limits are applied to input, default True
        :type limits: bool
        :return: state derivative :math:`(\dot{x}, \dot{y}, \dot{\theta})`
        :rtype: ndarray(3)

        Returns the time derivative of state (3x1) at the state ``x`` with velocity :math:`v`
        and turn rate :math:`\omega`

        .. math::
                    \dot{x} &= v \cos \theta \\
                    \dot{y} &= v \sin \theta \\
                    \dot{\theta} &= \omega

        The turn rate is an angular velocity in radians per second, independent
        of the vehicle width ``W``. If ``limits`` is True then speed, acceleration
        and turn-rate limits are applied to ``u``.

        .. seealso:: :meth:`f`
        """
        if limits:
            u = self.u_limited(u, update=False)
        # unpack some variables
        theta = x[2]
        v = u[0]
        omega = u[1]

        return np.r_[v * cos(theta), v * sin(theta), omega]

    def u_limited(self, u: ArrayLike, update: bool = True) -> NDArray:
        r"""
        Apply vehicle velocity, acceleration and steering limits

        :param u: Desired vehicle inputs :math:`(v, \omega)`
        :type u: array_like(2)
        :param update: remember the speed (and steering angle) that is applied, which
            is what the acceleration limit is relative to, defaults to True.  Only
            :meth:`step` should do this, and :meth:`deriv` does not.
        :type update: bool, optional
        :return: Allowable vehicle inputs :math:`(v, \omega)`
        :rtype: ndarray(2)

        Velocity and acceleration limits are applied to :math:`v` and
        turn rate limits are applied to :math:`\omega`.
        """

        # limit speed and steer angle
        ulim = np.array(u, dtype=float)
        ulim[0] = self.limits_va(u[0], self._v_prev, update)
        ulim[1] = np.maximum(-self._steer_max, np.minimum(self._steer_max, u[1]))

        return ulim


# ========================================================================= #


class DiffSteer(Unicycle):
    """
    Differential steering kinematic model
    """

    def __init__(self, W: float = 1, **kwargs: Any) -> None:
        r"""
        Create differential steering kinematic model

        :param W: vehicle width, defaults to 1
        :type W: float, optional
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        Model the motion of a unicycle model with equations of motion given by:

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \omega

        where :math:`v = (v_R + v_L)/2` is the velocity in body frame x-direction, and 
        :math:`\omega = (v_R - v_L)/W` is the turn rate.

        .. warning:: The speed and acceleration limits apply to each wheel on its own,
            not to the vehicle.  If one wheel is limited and the other is not, the
            ratio of the wheel speeds changes, so the vehicle follows a different path
            from the one demanded.  For example, with ``speed_max=1`` a demand of
            :math:`(v_L, v_R) = (1, 2)` becomes :math:`(1, 1)` and the vehicle drives
            straight instead of turning.  The same happens when only one wheel is
            limited by ``accel_max``.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx` meth:`Fv` :class:`Vehicle`
        """
        super().__init__(**kwargs)
        self._W = W
        self._v_prev_L: list[float] = [0]
        self._v_prev_R: list[float] = [0]

    def __str__(self) -> str:

        s = super().__str__()
        return s

    def init(
        self,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
    ) -> None:
        super().init(x0=x0, control=control, animate=animate)
        self._v_prev_L = [0]
        self._v_prev_R = [0]

    def u_limited(self, u: ArrayLike, update: bool = True) -> NDArray:
        r"""
        Apply vehicle velocity and acceleration limits

        :param u: Desired vehicle inputs :math:`(v_L, v_R)`
        :type u: array_like(2)
        :param update: remember the speed (and steering angle) that is applied, which
            is what the acceleration limit is relative to, defaults to True.  Only
            :meth:`step` should do this, and :meth:`deriv` does not.
        :type update: bool, optional
        :return: Allowable vehicle inputs :math:`(v_L, v_R)`
        :rtype: ndarray(2)

        Velocity and acceleration limits are applied to each wheel on its own, so a
        limited wheel changes the turn, see the warning for :class:`DiffSteer`.
        """

        # limit speed and acceleration of each wheel/track
        ulim = np.array(u, dtype=float)
        ulim[0] = self.limits_va(u[0], self._v_prev_L, update)
        ulim[1] = self.limits_va(u[1], self._v_prev_R, update)

        return ulim

    def deriv(self, x: ArrayLike, u: ArrayLike, limits: bool = True) -> NDArray:
        r"""
        Time derivative of state

        :param x: vehicle state :math:`(x, y, \theta)`
        :type x: array_like(3)
        :param u: Desired vehicle inputs :math:`(v_L, v_R)`
        :type u: array_like(2)
        :param limits: limits are applied to input, default True
        :type limits: bool
        :return: state derivative :math:`(\dot{x}, \dot{y}, \dot{\theta})`
        :rtype: ndarray(3)

        Returns the time derivative of state (3x1) at the state ``x`` with left and
        right wheel speeds ``u``.

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \omega

        where :math:`v = (v_R + v_L)/2` is the velocity in body frame x-direction, and 
        :math:`\omega = (v_R - v_L)/W` is the turn rate.

        If ``limits`` is True then speed and acceleration limits are applied to the
        wheel speeds ``u``.

        .. seealso:: :meth:`f`
        """
        if limits:
            u = self.u_limited(u, update=False)
        # unpack some variables
        theta = x[2]
        vleft = u[0]
        vright = u[1]

        # convert wheel speeds to forward and differential velocity
        v = (vright + vleft) / 2.0
        vdiff = vright - vleft

        return np.r_[v * cos(theta), v * sin(theta), vdiff / self._W]


# ========================================================================= #


class DiffSteerTrailer(Unicycle):
    def __init__(
        self,
        W: float = 1,
        L1: float = 1,
        L2: float = 1,
        x0: ArrayLike = [0.0, 0, 0, 0],
        trailer: VehicleAnimationBase | None = None,
        **kwargs: Any,
    ) -> None:
        r"""
        Create differential steering kinematic model with trailer

        :param W: vehicle width, defaults to 1
        :type W: float, optional
        :param L1: distance from rear axle to trailer hitch, defaults to 1
        :type L1: float, optional
        :param L2: distance from trailer hitch to trailer axle, defaults to 1
        :type L2: float, optional
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        Model the motion of a unicycle model with equations of motion given by:

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \omega \\
            \dot{\delta} &= \frac{v}{L_1} \sin(\theta - \delta)

        where :math:`v = (v_R + v_L)/2` is the velocity in body frame x-direction, 
        :math:`\omega = (v_R - v_L)/W` is the turn rate, and :math:`\delta` is the
        hitch angle.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx` meth:`Fv` :class:`Vehicle`
        """
        super().__init__(**kwargs)
        self._x0 = np.r_[x0]
        self._x = x0.copy()  # type: ignore[union-attr]  # a list in practice
        self._W = W
        self._L1 = L1
        self._L2 = L2
        self._animation_trailer = trailer
        self._v_prev_L = [0]
        self._v_prev_R = [0]

    def __str__(self) -> str:

        s = super().__str__()
        return s

    def init(
        self,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
    ) -> None:
        super().init(x0=x0, control=control, animate=animate)
        if self._animation_trailer is not None:
            # add trailer animation to axis
            self._animation_trailer.add(ax=self._ax)

    def plot(self, x: ArrayLike) -> None:
        assert self._animation is not None  # nosec B101: narrows the type for mypy
        assert self._animation_trailer is not None  # nosec B101: narrows the type for mypy
        self._animation.update(x[:3])  # show robot
        self._follow_view(x)

        theta = x[2]
        eta = theta + x[3]
        Q = (
            x[:2]
            - self._L1 * np.r_[cos(theta), sin(theta)]
            - self._L2 * np.r_[cos(eta), sin(eta)]
        )
        self._animation_trailer.update(np.concatenate((Q, [eta])))  # show trailer

    def deriv(self, x: ArrayLike, u: ArrayLike, limits: bool = True) -> NDArray:
        r"""
        Time derivative of state

        :param x: vehicle state :math:`(x, y, \theta, \delta)`
        :type x: array_like(3)
        :param u: Desired vehicle inputs :math:`(v_L, v_R)`
        :type u: array_like(2)
        :param limits: limits are applied to input, default True
        :type limits: bool
        :return: state derivative :math:`(\dot{x}, \dot{y}, \dot{\theta})`
        :rtype: ndarray(3)

        Returns the time derivative of state (4x1) at the state ``x`` with left and
        right wheel speeds ``u``.

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \omega \\
            \dot{\delta} &= \frac{v}{L_1} \sin(\theta - \delta)

        where :math:`v = (v_R + v_L)/2` is the velocity in body frame x-direction, and 
        :math:`\omega = (v_R - v_L)/W` is the turn rate.

        If ``limits`` is True then speed and acceleration limits are applied to the
        wheel speeds ``u``.

        .. seealso:: :meth:`f`
        """
        if limits:
            u = self.u_limited(u, update=False)
        # unpack some variables
        theta = x[2]
        delta = x[3]
        vleft = u[0]
        vright = u[1]

        # convert wheel speeds to forward and differential velocity
        v = (vright + vleft) / 2.0
        vdiff = vright - vleft

        # xd yd thetad
        X = np.r_[v * cos(theta), v * sin(theta), vdiff / self._W, 0]

        hx = X[0] + self._L1 * X[2] * sin(theta)
        hy = X[1] - self._L1 * X[2] * cos(theta)

        # trailer kino-dynamics
        if X[2] > 0.01:
            pass
        eta = theta + delta
        etad = (hy * cos(eta) - hx * sin(eta)) / self._L2
        X[3] = etad - X[2]  # deltad = etad - thetad
        print(X[2], eta, etad)

        return X


# composite of vehicle + trailers
class VehicleTrailer(VehicleBase):
    def __init__(
        self,
        vehicle: VehicleBase,
        trailers: Trailer | list[Trailer],
        x0: ArrayLike | None = None,
        verbose: bool = False,
    ) -> None:
        r"""
        Create a kinematic system with a vehicle with one or more trailers

        :param vehicle: vehicle model
        :type vehicle: :class:`VehicleBase` such as `Bicycle`, `Unicycle` or `DiffSteer`
        :param trailers: trailer model or list of trailer models
        :type trailers: :class:`Trailer` or list of :class:`Trailer`
        :param x0: initial state, defaults to [0, 0, 0, 0, ...]
        :type x0: array_like(3+m) where `m` is the number of trailers
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        The vehicle motion model is defined by `vehicle`.  The trailers have car-like
        kinematics with a lateral non-sliding constraint.  Each trailer is connected to
        the preceding one (vehicle or trailer) by a hitch defined by two lengths `L1` and `L2`.

        The state of the system is :math:`(x, y, \theta, \delta_i, \cdots)` where
        :math:`(x,y)` is the position of the centre of vehicle, :math:`\theta` is the
        heading angle, and :math:`\delta_i` is the hitch angle for the `i`-th trailer,
        which is :math:`\delta_0 = \phi_0 - \theta` and :math:`\delta_i = \phi_i -
        \phi_{i-1}` for `i=1..m-1` where :math:`\phi_i` is the heading of the `i`-th
        trailer, and there are :math:`m` trailers.  Each trailer is turned by its hitch
        angle from the heading of the vehicle or trailer before it, so
        :math:`\phi_i = \theta + \delta_0 + \cdots + \delta_i`.

        .. versionchanged:: 1.6.0
            The hitch angle is documented with the sign that the model uses,
            :math:`\delta_0 = \phi_0 - \theta`, and the motion of the second and later
            trailers is corrected, see :meth:`deriv`.


        .. seealso:: :class:`VehicleBase` :class:`Trailer`
        """
        self.vehicle = vehicle
        self.trailers: list[Trailer]
        if isinstance(trailers, Trailer):
            self.trailers = [trailers]
        else:
            self.trailers = trailers

        # the vehicle gives its own initial state, the trailer angles start at zero
        if x0 is None:
            x0 = np.r_[vehicle.x0, np.zeros(len(self.trailers))]
        self._x0 = base.getvector(x0, 3 + len(self.trailers))
        self._verbose = verbose

        # The control belongs to the whole rig, so that a driver or a control function
        # is given the VehicleTrailer, with the hitch angles and the trailers, and not
        # the lead vehicle.  A control given to the vehicle is taken over.
        self._control: ControlLike | None = None
        self.control = vehicle._control

    @property
    def _workspace(self) -> NDArray | None:
        """The workspace of the lead vehicle, which a driver asks the rig for"""
        return self.vehicle._workspace

    @_workspace.setter
    def _workspace(self, workspace: NDArray | None) -> None:
        self.vehicle._workspace = workspace

    def stopsim(self) -> None:
        """Stop the simulation at the end of this time step, see :meth:`VehicleBase.stopsim`"""
        self.vehicle.stopsim()

    def u_limited(self, u: ArrayLike, update: bool = True) -> NDArray:
        """Apply the speed, acceleration and steering limits of the lead vehicle"""
        return self.vehicle.u_limited(u, update)

    @property
    def x0(self) -> NDArray:
        r"""
        Get initial state of the vehicle and trailers

        :return: state :math:`(x, y, \theta, \delta_i, \cdots)`
        :rtype: ndarray(3+m) where `m` is the number of trailers

        The state is set to this value at the beginning of each simulation run.

        .. versionchanged:: 1.6.0
            A run does not change it, each run starts from it.  It used to be the
            state array itself, so a run started from the final state of the last.
        """
        return self._x0

    @x0.setter
    def x0(self, x0: ArrayLike) -> None:
        self._x0 = base.getvector(x0, 3 + len(self.trailers))

    def __str__(self) -> str:
        """
        Pretty print the vehicle and trailers
        """

        s = str(self.vehicle)
        for k, trailer in enumerate(self.trailers):
            s += f"\n  + trailer {k}: L1={trailer._L1}, L2={trailer._L2}"
        return s

    def poses(self, q: ArrayLike) -> tuple[list[NDArray], list[NDArray]]:
        r"""
        Configuration of the vehicle and trailers, and the hitch points

        :param q: vehicle configuration :math:`(x, y, \theta, \delta_i, \cdots)`
        :type q: array_like(3+m) where `m` is the number of trailers
        :return: configurations :math:`(x, y, \theta)` of the vehicle and each trailer,
            and the position of the hitch of each trailer
        :rtype: list of ndarray(3), list of ndarray(2)

        The vehicle is first, and the trailers follow in order, so there are
        :math:`m+1` configurations and :math:`m` hitch points.  The hitch of a
        trailer is a distance ``L1`` behind the origin of the preceding vehicle, and
        the origin of the trailer is a distance ``L2`` behind the hitch, along the
        heading of the trailer, which is that of the preceding vehicle plus the
        hitch angle :math:`\delta_i`.

        .. runblock:: pycon

            >>> from roboticstoolbox import Bicycle
            >>> from roboticstoolbox.mobile.Vehicle import VehicleTrailer, Trailer
            >>> vt = VehicleTrailer(Bicycle(), Trailer(L1=1, L2=2))
            >>> poses, hitches = vt.poses([0, 0, 0, 0.5])
            >>> poses
            >>> hitches

        .. versionadded:: 1.6.0
        """
        q = np.asarray(q, dtype=float)
        poses = [q[:3].copy()]
        hitches = []
        for trailer, delta in zip(self.trailers, q[3:]):
            x = poses[-1]
            h = x[:2] - trailer._L1 * np.r_[cos(x[2]), sin(x[2])]
            phi = x[2] + delta
            hitches.append(h)
            poses.append(np.r_[h - trailer._L2 * np.r_[cos(phi), sin(phi)], phi])
        return poses, hitches

    def polygon(self, q: ArrayLike) -> list[Polygon2]:
        r"""
        Bounding polygons at vehicle configuration

        :param q: vehicle configuration :math:`(x, y, \theta, \delta_i, \cdots)`
        :type q: array_like(3+m) where `m` is the number of trailers
        :return: list of bounding polygons of vehicle at configuration ``q``
        :rtype: :class:`~spatialmath.geom2d.Polygon2`

        The bounding polygon of the vehicle is returned for the configuration
        ``q``.  Can be used for collision checking using the :meth:`~spatialmath.geom2d.Polygon2.intersects`
        method.

        .. seealso:: :class:`~spatialmath.geom2d.Polygon2`
        """
        assert self.vehicle._polygon is not None  # nosec B101: narrows the type for mypy
        polygons = [self.vehicle._polygon.transformed(SE2(q))]

        for trailer, delta in zip(self.trailers, q[3:]):
            assert trailer._polygon is not None  # nosec B101: narrows the type for mypy
            polygons.append(trailer._polygon.transformed(SE2(delta)))

        return polygons

    def init(
        self,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
    ) -> None:
        if x0 is not None:
            x = base.getvector(x0, 3 + len(self.trailers))
        else:
            x = self._x0.copy()  # a copy, step() changes the state in place
        if control is not None:
            self.control = control  # the setter connects a driver agent to the rig
        self.vehicle.init(x0=x[:3], animate=animate)
        self._x = x
        self._t = 0
        self._x_hist = []
        self._hist_dt = self.dt  # time step of the history

        if animate and self.vehicle._animation is not None:
            self._add_trailer_animations()

        # initialize the driver, which draws in the axes of the vehicle if there are any
        if isinstance(self._control, VehicleDriverBase) and self._control.vehicle is self:
            plotted = animate and self.vehicle._animation is not None
            self._control.init(ax=self.vehicle._ax if plotted else None)

    def _add_trailer_animations(self) -> None:
        """Add the animation of each trailer to the plot of the vehicle"""
        for trailer in self.trailers:
            if trailer._animation is not None:
                trailer._animation.add(
                    ax=self.vehicle._ax
                )  # add trailer animation to axis

    def _lead_vehicle(self) -> VehicleBase:
        return self.vehicle

    def _init_graphics(self) -> None:
        self.vehicle._init_graphics()
        self._add_trailer_animations()

    @property
    def dt(self) -> float:
        return self.vehicle.dt

    def step(  # type: ignore[override]
        self,
        u: ControlLike | None = None,
        animate: bool = True,
        pause: bool = True,
    ) -> None:
        r"""
        Step simulator by one time step

        #. Obtain the vehicle control inputs
        #. Integrate the vehicle state forward one timestep
        #. Updates the stored state and state history
        #. Update animation if enabled.

        Example:

        .. runblock:: pycon

            >>> from roboticstoolbox import Bicycle
            >>> vt = VehicleTrailer(Bicycle(), Trailer())  # default bicycle model
            >>> vt.step((1, 0.2))  # one step: v=1, γ=0.2
            >>> vt.x
            >>> vt.run(5)  # run simulation for 5 seconds

        .. note:: Vehicle control input limits are applied.

        .. seealso:: :func:`control`, ``update``, :func:`run`
        """
        # determine vehicle control
        if u is not None:
            u = self.eval_control(u, self._x)
        else:
            u = self.eval_control(self._control, self._x)

        # update state (used to be function control() in MATLAB version)
        xd = self.dt * self.deriv(self._x, u)  # delta state

        # update state vector
        self._x += xd
        self.vehicle._x = self._x[:3]
        self._x_hist.append(tuple(self._x))

        # print('VEH', u, self.x)

        # do the graphics
        if animate and self.vehicle._animation:
            self.plot(self._x)
            # if self._timer is not None:
            #     self._timer.set_text(f"t = {self._t:.2f}")
            _refresh_animation_frame(
                self.vehicle._ax.figure if self.vehicle._ax else None, self.dt, pause
            )
            # plt.show(block=False)
            # pass

        self._t += self.dt
        self.vehicle._t = self._t

        # be verbose
        if self._verbose:
            print(
                f"{self._t:8.2f}: u=({u[0]:8.2f}, {u[1]:8.2f}), x=({self._x[0]:8.2f},"
                f" {self._x[1]:8.2f}, {self._x[2]:8.2f})"
            )

    def plot(self, x: ArrayLike) -> None:
        """
        Show the vehicle and trailers, and their hitches, at a state

        :param x: vehicle and trailer state :math:`(x, y, \\theta, \\delta_i, \\cdots)`
        :type x: array_like(3+m) where `m` is the number of trailers

        The animation of the vehicle and of each trailer is updated.  The plot has to
        have been made already, by :meth:`init` or :meth:`animate`.

        .. seealso:: :meth:`poses`
        """
        poses, hitches = self.poses(x)
        if self.vehicle._animation is not None:
            self.vehicle._animation.update(poses[0])  # show robot
            self.vehicle._follow_view(poses[0])

        for k, trailer in enumerate(self.trailers):
            if isinstance(trailer._animation, VehiclePolygon):
                # show trailer, and the hitch to the vehicle before it
                trailer._animation.update(poses[k + 1], lead=poses[k], hitch=hitches[k])
            elif trailer._animation is not None:
                trailer._animation.update(poses[k + 1])

    def deriv(self, x: ArrayLike, u: ArrayLike, limits: bool = True) -> NDArray:
        r"""
        Time derivative of state

        :param x: vehicle + trailer state :math:`(x, y, \theta, \delta_i, \cdots)`
        :type x: array_like(3+m) where `m` is the number of trailers
        :param u: Desired vehicle inputs, meaning depends on vehicle type
        :type u: array_like()
        :param limits: limits are applied to input, default True
        :type limits: bool
        :return: state derivative :math:`(\dot{x}, \dot{y}, \dot{\theta}, \dot{\delta}_i, \cdots)`
        :rtype: ndarray(3)

        Returns the time derivative of state (3+m) at the state ``x`` with left and
        right wheel speeds ``u``.

        If the velocity of the lead vehicle (subscript :math:`l`) is :math:`(\dot{x}_l, \dot{y}_l, \dot{\theta}_l)`
        then the velocity of the hitch point is:

        .. math::

            \dot{x}_h &= \dot{x}_l + \ell_1 \dot{\theta}_l \sin \theta_l \\
            \dot{y}_h &= \dot{y}_l - \ell_1 \dot{\theta}_l \cos \theta_l \\

        then the angular velocity of the follower (subscript :math:`f`) is:

        .. math::

            \dot{\theta}_f = \frac{\dot{y}_h \cos(\theta_f - \delta_f) - \dot{x}_h \sin(\theta_f - \delta_f)}{\ell_2}

        and the change of the hitch angle is

        .. math::

            \dot{\delta} = \dot{\theta}_f - \dot{\theta}_l

        If ``limits`` is True then speed and acceleration limits are applied to the
        wheel speeds ``u``.

        .. versionchanged:: 1.6.0
            With two or more trailers, the second and later trailers used the heading
            of the vehicle, not that of the trailer before them, so their axles slid
            sideways.  The first trailer was not affected.

        .. seealso:: :meth:`VehicleBas.f`
        """
        dx = self.vehicle.deriv(x[:3], u, limits)

        # velocity and orientation of vehicle/trailer before
        xd = dx[0] # initial position of the lead vehicle/trailer in x-direction
        yd = dx[1] # initial position of the lead vehicle/trailer in y-direction
        theta = x[2] # initial orientation of the lead vehicle/trailer
        thetad = dx[2] # initial yaw rate of the lead vehicle/trailer

        for trailer, delta in zip(self.trailers, x[3:]):
            # hitch point velocity is compute from lead vehicle and hitch angle delta
            hx = xd + trailer._L1 * thetad * sin(theta)
            hy = yd - trailer._L1 * thetad * cos(theta)

            phi = theta + delta # orientation of the follower
            phid = (hy * cos(phi) - hx * sin(phi)) / trailer._L2 # yaw rate of the follower
            deltad = phid - thetad  # hitch angle velocity: follower yaw rate minus lead yaw rate

            # print(X[2], eta, etad)
            dx = np.concatenate((dx, [deltad]))  # append to derivative vector

            # compute velocity of trailer's rear axle midpoint
            xd = hx + phid * trailer._L2 * sin(phi)
            yd = hy - phid * trailer._L2 * cos(phi)
            thetad = phid
            theta = phi  # the next trailer follows this one

        return dx


if __name__ == "__main__":
    import roboticstoolbox as rtb

    def steering(v: VehicleBase, t: float, x: ArrayLike) -> tuple[float, float]:
        speed = (0.5, 0.5)
        if 3 <= t < 5:
            speed = (0.4, 0.6)
        elif 5 <= t < 7:
            speed = (0.6, 0.4)

        return speed

    a = rtb.VehiclePolygon(shape="car", color="blue")
    t = rtb.VehiclePolygon(shape="box", color="red")
    veh = DiffSteer(animation=a, control=steering, workspace=10)
    vt = VehicleTrailer(veh, Trailer(L1=1, L2=2, animation=t))
    print(vt)
    print(vt.deriv([0, 0, 0, 0], [1, 1]))
    vt.run(10)
    print(veh.x_hist)

    # a = rtb.VehiclePolygon(shape="car", color="blue")
    # t = rtb.VehiclePolygon(shape="car", color="red")
    # veh = DiffSteerTrailer(animation=a, trailer=t, workspace=10)
    # veh.control = control
    # time.sleep(5)
    # veh.run(10)
    # print(veh.x_hist)

    # a = rtb.VehicleMarker(marker="s", markerfacecolor="b")
    # veh = rtb.Bicycle(animation=a, workspace=10)
    # veh.control = (4, 0.5)
    # veh.run(20)

    # V = np.eye(2) * 0.001
    # robot = Bicycle(covar=V, animation="car")
    # odo = robot.step((1, 0.3), animate=False)

    # robot.control = RandomPath(workspace=10)

    # # robot.run(T=10, animate=True)
    # # plt.show(block=True)

    # anim = robot.run_animation(T=10, format="html", file="veh.html")

    # anim.save("veh.mp4", writer=animation.FFMpegWriter(fps=1/robot.dt))  # convert to mp4/H264
    # with open("veh.html", "w") as f:
    #     f.write(anim.to_html5_video())

    # from math import pi

    # V = np.diag(np.r_[0.02, 0.5 * pi / 180] ** 2)

    # v = VehiclePolygon()
    # # v = VehicleIcon('greycar2', scale=2, rotation=90)

    # veh = Bicycle(covar=V, animation=v, control=RandomPath(10), verbose=False)
    # print(veh)

    # odo = veh.step(1, 0.3)
    # print(odo)

    # print(veh.x)

    # print(veh.f([0, 0, 0], odo))

    # def control(v, t, x):
    #     goal = (6,6)
    #     goal_heading = atan2(goal[1]-x[1], goal[0]-x[0])
    #     d_heading = base.angdiff(goal_heading, x[2])
    #     v.stopif(base.norm(x[0:2] - goal) < 0.1)

    #     return (1, d_heading)

    # veh.control=RandomPath(10)
    # p = veh.run(1000, plot=True)
    # # plt.show()
    # print(p)

    # veh.plot_xyt_t()
    # veh.plot(p)

    # t, x = veh.path(5, u=control)
    # print(t)

    # fig, ax = plt.subplots()

    # ax.set_xlim(-5, 5)
    # ax.set_ylim(-5, 5)

    # v = VehicleAnimation.Polygon(shape='triangle', maxdim=0.1, color='r')
    # v = VehicleAnimation.Icon('car3.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.Icon('/Users/corkep/Dropbox/code/robotics-toolbox-python/roboticstoolbox/data/car1.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.icon('car3.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.marker()
    # v.start()
    # plt.grid(True)
    # # plt.axis('equal')

    # for theta in np.linspace(0, 2 * np.pi, 100):
    #     v.update([0, 0, theta])
    #     plt.pause(0.1)
