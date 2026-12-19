"""
Python Vehicle
@Author: Peter Corke, original MATLAB code and Python version
@Author: Kristian Gibson, initial MATLAB port
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from math import cos, pi, sin, tan
from typing import Any, Callable, TypeAlias

import matplotlib.pyplot as plt
from roboticstoolbox.tools.plot import apply_block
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

        backend = plt.get_backend().lower()
        if (
            "inline" in backend
            or "matplotlib_inline" in backend
            or environment() == "jupyterlite"
        ):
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
        L1: float = 1,
        L2: float = 1,
        animation: VehicleAnimationBase | str | None = None,
        polygon: Polygon2 | None = None,
        **kwargs: Any,
    ) -> None:
        """
        _summary_

        :param L1: _description_, defaults to 1
        :type L1: int, optional
        :param L2: _description_, defaults to 1
        :type L2: int, optional
        :param animation: _description_, defaults to None
        :type animation: _type_, optional
        :param polygon: bounding polygon of vehicle
        :type polygon: :class:`~spatialmath.geom2d.Polygon2`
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

        elif isinstance(control, interpolate.interpolate.interp1d):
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
    ) -> NDArray:
        r"""
        Simulate motion of vehicle (superclass)

        :param T: Simulation time in seconds, defaults to 10
        :type T: float, optional
        :param x0: Initial state, defaults to value given to Vehicle constructor
        :type x0: array_like(3) or array_like(2)
        :param control: vehicle control inputs, defaults to None
        :type control: array_like(2), callable, driving agent
        :param animate: Enable graphical animation of vehicle, defaults to True
        :type animate: bool, optional
        :return: State trajectory, each row is :math:`(x,y,\theta)`.
        :rtype: ndarray(n,3)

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
            * the simulation is fixed-time step with the step given by the ``dt``
              attribute set by the constructor.
            * integration uses rectangular integration.

        .. seealso:: :meth:`init` :meth:`step` :meth:`control` :meth:`run_animation`
        """

        self.init(control=control, animate=animate, x0=x0)

        for i in range(round(T / self.dt)):
            self.step(animate=animate)

            # check for user requested stop
            if self._stopsim:
                print("USER REEQUESTED STOP AT time", self._t)
                break

        return self.x_hist

    def run_animation(
        self,
        T: float = 10,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        format: str | None = None,
        file: str | None = None,
    ) -> animation.FuncAnimation | str | None:
        r"""
        Animate motion of vehicle (superclass)

        :param T: Simulation time in seconds, defaults to 10
        :type T: float, optional
        :param x0: Initial state, defaults to value given to Vehicle constructor
        :type x0: array_like(3) or array_like(2)
        :param control: vehicle control inputs, defaults to None
        :type control: array_like(2), callable, driving agent
        :param format: Output format
        :type format: str, optional
        :param file: File name
        :type file: str, optional
        :raises ValueError: ``file`` is None for ``format`` ``"gif"`` or ``"mp4"``,
            or ``format`` is not recognised
        :return: Matplotlib animation object
        :rtype: :meth:`matplotlib.animation.FuncAnimation`

        Runs the vehicle simulation for ``T`` seconds and returns an animation
        in various formats::

            ``format``    ``file``   description
            ============  =========  ============================
            ``"html"``    str, None  return HTML5 video
            ``"jshtml"``  str, None  return JS+HTML video
            ``"gif"``     str        return animated GIF
            ``"mp4"``     str        return MP4/H264 video
            ``None``                 return a ``FuncAnimation`` object

        The allowables types for ``file`` are given in the second column.  A str
        value is the file name.  If ``None`` is an option then return the video as a string.

        For the last case, a reference to the animation object must be held if used for
        animation in a Jupyter cell::

            anim = robot.run_animation(T=20)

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
            * the simulation is fixed-time step with the step given by the ``dt``
              attribute set by the constructor.
            * integration uses rectangular integration.

        .. seealso:: :meth:`init` :meth:`step` :meth:`control` :meth:`run`
        """

        fig, ax = plt.subplots()

        nframes = round(T / self.dt)
        anim = animation.FuncAnimation(
            fig=fig,
            func=lambda i: self.step(animate=True, pause=False),
            init_func=lambda: self.init(animate=True),
            frames=nframes,
            interval=self.dt * 1000,
            blit=False,
            repeat=False,
        )
        # anim._interval = self.dt*1000/2
        # anim._repeat = True
        ret = None
        if format == "html":
            ret = anim.to_html5_video()  # convert to embeddable HTML5 animation
        elif format == "jshtml":
            ret = anim.to_jshtml()  # convert to embeddable Javascript/HTML animation
        elif format == "gif":
            if file is None:
                raise ValueError("file is required for gif format")
            anim.save(
                file,
                writer=animation.PillowWriter(fps=1 / self.dt),  # type: ignore[arg-type]
            )  # convert to GIF
            ret = None
        elif format == "mp4":
            if file is None:
                raise ValueError("file is required for mp4 format")
            anim.save(
                file,
                writer=animation.FFMpegWriter(fps=1 / self.dt),  # type: ignore[arg-type]
            )  # convert to mp4/H264
            ret = None
        elif format == None:
            # return the anim object
            return anim
        else:
            raise ValueError("unknown format")

        if ret is not None and file is not None:
            with open(file, "w") as f:
                f.write(ret)
            ret = None
        plt.close(fig)
        return ret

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

        if self._seed is not None:
            self._random = np.random.default_rng(self._seed)

        if control is not None:
            # override control, the setter connects a driver agent
            self.control = control

        if isinstance(self._control, VehicleDriverBase):
            self._control.init()

        self._t = 0
        self._v_prev = [0]

        # initialize the graphics
        if animate and self._animation is not None:
            # setup the plot
            self._ax = base.plotvol2(self.workspace)

            self._ax.set_xlabel("x")
            self._ax.set_ylabel("y")
            self._ax.set_aspect("equal")
            set_window_title(
                self._ax.figure,
                f"Robotics Toolbox for Python (Figure {self._ax.figure.number})",  # type: ignore[union-attr]
            )

            self._animation.add(ax=self._ax)  # add vehicle animation to axis
            self._timer = plt.figtext(0.85, 0.95, "")  # display time counter

        # initialize the driver
        if isinstance(self._control, VehicleDriverBase):
            self._control.init(ax=self._ax)

    def plot(self, x: ArrayLike) -> None:
        if self._animation is not None:
            self._animation.update(x)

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
        t = np.arange(xyt.shape[0]) * self._dt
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
        self, L: float = 1, steer_max: float = 0.45 * pi, **kwargs: Any
    ) -> None:
        r"""
        Create bicycle kinematic model

        :param L: wheel base, defaults to 1
        :type L: float, optional
        :param steer_max: maximum steering angle, defaults to :math:`0.45\pi`
        :type steer_max: float, optional
        :param kwargs: additional arguments passed to :class:`VehicleBase`
            constructor

        Model the motion of a bicycle model with equations of motion given by:

        .. math::

            \dot{x} &= v \cos \theta \\
            \dot{y} &= v \sin \theta \\
            \dot{\theta} &= \frac{v}{L} \tan \gamma

        where :math:`v` is the velocity in body frame x-direction, and 
        :math:`\gamma` is the angle of the steered wheel.

        .. seealso:: :meth:`f` :meth:`deriv` :meth:`Fx` meth:`Fv` :class:`VehicleBase`
        """
        super().__init__(**kwargs)

        self._l = L
        self._steer_max = steer_max

    def __str__(self) -> str:

        s = super().__str__()
        s += (
            f"\n  L={self._l}, steer_max={self._steer_max:g},"
            f" speed_max={self._speed_max:g}, accel_max={self._accel_max:g}"
        )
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
        :param update: remember the speed that is applied, which is what the
            acceleration limit is relative to, defaults to True.  Only :meth:`step`
            should do this, and :meth:`deriv` does not.
        :type update: bool, optional
        :return: Allowable vehicle inputs :math:`(v, \gamma)`
        :rtype: ndarray(2)

        Velocity and acceleration limits are applied to :math:`v` and
        steered wheel angle limits are applied to :math:`\gamma`.
        """
        # limit speed and acceleration, and steer angle
        ulim = np.array(u, dtype=float)
        ulim[0] = self.limits_va(u[0], self._v_prev, update)
        ulim[1] = np.clip(u[1], -self._steer_max, self._steer_max)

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
        :param update: remember the speed that is applied, which is what the
            acceleration limit is relative to, defaults to True.  Only :meth:`step`
            should do this, and :meth:`deriv` does not.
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
        :param update: remember the speed that is applied, which is what the
            acceleration limit is relative to, defaults to True.  Only :meth:`step`
            should do this, and :meth:`deriv` does not.
        :type update: bool, optional
        :return: Allowable vehicle inputs :math:`(v_L, v_R)`
        :rtype: ndarray(2)

        Velocity and acceleration limits are applied to :math:`v` and
        turn rate limits are applied to :math:`\omega`.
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
        self.vehicle.init(x0=x[:3], control=control, animate=animate)
        self._x = x
        self._t = 0
        self._x_hist = []

        for trailer in self.trailers:
            if trailer._animation is not None:
                trailer._animation.add(
                    ax=self.vehicle._ax
                )  # add trailer animation to axis

    @property
    def dt(self) -> float:
        return self.vehicle.dt

    def run(
        self,
        T: float = 10,
        x0: ArrayLike | None = None,
        control: ControlLike | None = None,
        animate: bool = True,
    ) -> NDArray:
        r"""
        Simulate motion of vehicle and m trailers

        :param T: Simulation time in seconds, defaults to 10
        :type T: float, optional
        :param x0: Initial state, defaults to value given to :class:`VehicleTrailer` constructor
        :type x0: array_like(3+m) where `m` is the number of trailers, optional
        :param control: vehicle control inputs, defaults to None
        :type control: array_like(2), callable, driving agent
        :param animate: Enable graphical animation of vehicle, defaults to True
        :type animate: bool, optional
        :return: State trajectory, each row is :math:`(x,y,\theta, \delta_i, \cdots)`.
        :rtype: ndarray(n,3)

        Runs the vehicle and trailer simulation for ``T`` seconds and optionally plots
        an animation.  The method :meth:`step` performs each time step.

        The control inputs to the vehicle are provided by ``control`` which can be:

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
            * the simulation is fixed-time step with the step given by the ``dt``
              attribute set by the constructor.
            * integration uses rectangular integration.

        .. seealso:: :meth:`init` :meth:`step` :meth:`control` :meth:`run_animation`
        """

        self.init(control=control, animate=animate, x0=x0)

        for i in range(round(T / self.dt)):
            self.step(animate=animate)

            # check for user requested stop
            if self.vehicle._stopsim:
                print("USER REEQUESTED STOP AT time", self._t)
                break

        return self.x_hist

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
            u = self.vehicle.eval_control(self.vehicle._control, self._x)

        # update state (used to be function control() in MATLAB version)
        xd = self.dt * self.deriv(self._x, u)  # delta state

        # update state vector
        self._x += xd
        self.vehicle._x = self._x[:3]
        self._x_hist.append(tuple(self._x))

        # print('VEH', u, self.x)

        # do the graphics
        if animate and self.vehicle._animation:
            x = self._x[:3].copy()
            self.vehicle._animation.update(x)  # show robot

            for trailer, delta in zip(self.trailers, self._x[3:]):
                x[:2] -= (
                    trailer._L1 * np.r_[cos(x[2]), sin(x[2])]
                    + trailer._L2 * np.r_[cos(x[2] + delta), sin(x[2] + delta)]
                )
                x[2] += delta
                if trailer._animation is not None:
                    trailer._animation.update(x)  # show trailer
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
        # a copy of DiffSteerTrailer.plot, uses attributes that do not exist
        # here, see findings
        self._animation.update(x[:3])  # type: ignore[union-attr]  # show robot

        theta = x[2]
        eta = theta + x[3]
        Q = (
            x[:2]
            - self._L1 * (cos(theta), sin(theta))  # type: ignore[attr-defined]
            - self._L2 * (cos(eta), sin(eta))  # type: ignore[attr-defined]
        )
        self._animation_trailer.update(  # type: ignore[attr-defined]
            np.concatenate((Q, [eta]))
        )  # show trailer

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
