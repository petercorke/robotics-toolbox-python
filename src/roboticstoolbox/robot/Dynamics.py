"""
Rigid-body dynamics functionality of the Toolbox.

``DynamicsMixin`` holds *derived* dynamics quantities -- ``accel``,
``gravload``, ``coriolis``, ``inertia``, ``itorque``, ``payload_capacity``, etc. --
implemented generically, in terms of a small set of primitives (``rne``,
``jacob0``, ...) declared abstractly by ``RobotProto``. This mixin never
touches representation-specific internals (DH parameters, ETS chains, the
compiled extension) directly.

``rne()`` itself is deliberately *not* defined here -- it's a primitive,
implemented differently per concrete class: ``Robot``'s generic Featherstone
spatial-vector recursion (ETS-based, used by ``ERobot``/URDF robots, which
have no DH/MDH concept at all) vs. ``DHRobot``'s two DH-specific
implementations (``rne_python()``, hand-derived; ``rne()``, the compiled
``ne.c`` extension). Keeping those out of this file preserves the
representation-agnostic boundary above.

``Robot.rne()`` cannot represent ETS chains with joint-first-in-segment
structure (which any standard-DH derived chain has) -- ``ne.c``/``rne_python()``
don't share this limitation (``ne.c`` handles both DH conventions;
``rne_python()`` is explicitly documented as standard-DH-only). Rather than
silently miscomputing this case, ``Robot.rne()`` now guards and rejects it
(see rne.md for the full investigation). This matters more than a typical
"one convention only" limitation because ``Robot.rne()`` is the *only* dynamics
implementation available to ``ERobot``/URDF/general robots -- there's no
alternative to fall back on the way ``DHRobot`` has two.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple
from typing import Literal as L

import numpy as np
from ansitable import ANSITable, Column
from scipy import integrate, interpolate
from spatialmath.base import getmatrix, getvector, isscalar

import roboticstoolbox as rtb
from roboticstoolbox.robot.RobotProto import RobotProto
from roboticstoolbox.tools.params import rtb_get_param
from roboticstoolbox.tools.types import ArrayLike, NDArray


class fdyn(NamedTuple):
    """Result of :meth:`DynamicsMixin.fdyn`: time, joint angles and velocities"""

    t: NDArray
    q: NDArray
    qd: NDArray


class DynamicsMixin:
    # --------------------------------------------------------------------- #
    def _require_dynamics(self: RobotProto) -> None:
        # ``hasdynamics`` is a cached flag, so this costs nothing
        if not self.hasdynamics:
            raise ValueError(
                f"model '{self.name}' has no dynamic parameters (all link masses, "
                "inertias and motor inertias are zero); use a model that defines "
                "them, for "
                "example rtb.models.DH.Panda(), or set m, r and I on its links"
            )

    # --------------------------------------------------------------------- #
    def dynamics(self: RobotProto) -> None:
        """
        Pretty print the dynamic parameters

        The dynamic parameters (inertial and friction) are printed in a table,
        with one row per link.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.dynamics()

        """
        unicode = rtb_get_param("unicode")
        table = ANSITable(
            Column("j", colalign=">", headalign="^"),
            Column("m", colalign="<", headalign="^"),
            Column("r", colalign="<", headalign="^"),
            Column("I", colalign="<", headalign="^"),
            Column("Jm", colalign="<", headalign="^"),
            Column("B", colalign="<", headalign="^"),
            Column("Tc", colalign="<", headalign="^"),
            Column("G", colalign="<", headalign="^"),
            border="thin" if unicode else "ascii",
        )

        for j, link in enumerate(self.links):
            table.row(link.name, *link._dyn2list())
        table.print()

    def dynamics_list(self: RobotProto) -> None:
        """
        Print dynamic parameters

        Display the kinematic and dynamic parameters to the console in
        reable format

        """
        for j, link in enumerate(self.links):
            print(f"\nLink {j:d}::", link)
            print(link.dyn(indent=2))

    # --------------------------------------------------------------------- #

    def friction(self: RobotProto, qd: NDArray) -> NDArray:
        r"""
        Manipulator joint friction

        :param qd: The joint velocities of the robot
        :type qd: ndarray(n,)
        :returns: The joint friction forces/torques for the robot
        :rtype: ndarray(n,)

        ``robot.friction(qd)`` is a vector of joint friction
        forces/torques for the robot moving with joint velocities ``qd``.

        The friction model includes:

        - Viscous friction which is a linear function of velocity.
        - Coulomb friction which is proportional to sign(qd).

        .. math::

            \tau_j = G^2 B \dot{q}_j + |G_j| \left\{ \begin{array}{ll}
                \tau_{C,j}^+ & \mbox{if $\dot{q}_j > 0$} \\
                \tau_{C,j}^- & \mbox{if $\dot{q}_j < 0$} \end{array} \right.

        .. rubric:: Notes

        - The friction value should be added to the motor output torque to
            determine the nett torque. It has a negative value when qd > 0.
        - The returned friction value is referred to the output of the
            gearbox.
        - The friction parameters in the Link object are referred to the
            motor.
        - Motor viscous friction is scaled up by :math:`G^2`.
        - Motor Coulomb friction is scaled up by :math:`G`.
        - The appropriate Coulomb friction value to use in the
            non-symmetric case depends on the sign of the joint velocity,
            not the motor velocity.
        - Coulomb friction is zero for zero joint velocity, stiction is
            not modeled.
        - The absolute value of the gear ratio is used.  Negative gear
            ratios are tricky: the Puma560 robot has negative gear ratio for
            joints 1 and 3.

        .. seealso:: :meth:`~roboticstoolbox.robot.Robot.Robot.nofriction` :meth:`~roboticstoolbox.robot.Link.Link.friction`

        """

        qd = np.array(getvector(qd, self.n))
        tau = np.zeros(self.n)

        # One entry per joint, in joint order. Static links, such as the
        # fixed links of a URDF model, have no joint friction and are skipped.
        joints = [link for link in self.links if link.isjoint]
        for i, link in enumerate(joints):
            tau[i] = link.friction(qd[i])

        return tau

    # --------------------------------------------------------------------- #

    def nofriction(self: RobotProto, coulomb: bool = True, viscous: bool = False) -> Any:
        """
        Remove manipulator joint friction

        :param coulomb: set the Coulomb friction to 0
        :param viscous: set the viscous friction to 0
        :returns: A copy of the robot with dynamic parameters perturbed

        ``nofriction()`` copies the robot and returns
        a robot with the same link parameters except the Coulomb and/or viscous
        friction parameter are set to zero.

        .. seealso:: :meth:`~roboticstoolbox.robot.Robot.Robot.friction` :meth:`~roboticstoolbox.robot.Link.Link.nofriction`

        """

        # shallow copy the robot object
        if isinstance(self, rtb.DHRobot):
            self.delete_rne()  # remove the inherited C pointers

        nf = self.copy()
        nf.name = "NF/" + self.name

        # Modify the copied links without replacing them or breaking topology.
        for link in nf.links:
            link.nofriction(coulomb, viscous, inplace=True)

        return nf

    def fdyn(
        self: RobotProto,
        T: float,
        q0: ArrayLike,
        Q: Callable[[Any, float, NDArray, NDArray], NDArray] | None = None,
        Q_args: dict | None = None,
        qd0: ArrayLike | None = None,
        solver: str = "RK45",
        solver_args: dict | None = None,
        dt: float | None = None,
        progress: bool = False,
    ) -> Any:
        """
        Integrate forward dynamics

        :param T: integration time
        :param q0: initial joint coordinates
        :type q0: ndarray(n,)
        :param Q: a function that computes generalized joint force as a function of
            time and/or state
        :param Q_args: positional arguments passed to ``torque``
        :param qd0: initial joint velocities, assumed zero if not given
        :type qd0: ndarray(n,)
        :param solver: name of SciPy integrator to use, default ``'RK45'``
        :param solver_args: optional arguments passed to the SciPy integrator
        :param dt: if given, interpolate the results to this timestep
        :param progress: show progress bar, default False
        :returns: robot trajectory
        :rtype: namedtuple with fields ``t``, ``q``, ``qd``

        ``tg = R.fdyn(T, q)`` integrates the dynamics of the robot with zero
        input torques over the time  interval 0 to ``T`` and returns the
        trajectory as a namedtuple with elements:

        - ``t`` the time vector (M,)
        - ``q`` the joint coordinates (M,n)
        - ``qd`` the joint velocities (M,n)

        ``tg = R.fdyn(T, q, torqfun)`` as above but the torque applied to the
        joints is given by the provided function::

                tau = function(robot, t, q, qd, **args)

        where the inputs are:

            - the robot object
            - current time
            - current joint coordinates (n,)
            - current joint velocity (n,)
            - args, optional keyword arguments can be specified, these are
              passed in from the ``targs`` keyword argument.

        The function must return a Numpy array (n,) of joint forces/torques.

        .. rubric:: Examples

        To apply zero joint torque to the robot without Coulomb
        friction:

        >>> def myfunc(robot, t, q, qd):
        >>>     return np.zeros((robot.n,))

        >>> tg = robot.nofriction().fdyn(5, q0, myfunc)

        >>> plt.figure()
        >>> plt.plot(tg.t, tg.q)
        >>> plt.show()

        We could also use a lambda function::

        >>> tg = robot.nofriction().fdyn(
        >>>     5, q0, lambda r, t, q, qd: np.zeros((r.n,)))

        The robot is controlled by a PD controller. We first define a
        function to compute the control which has additional parameters for
        the setpoint and control gains (qstar, P, D)::

        >>> def myfunc(robot, t, q, qd, qstar, P, D):
        >>>     return (qstar - q) * P + qd * D  # P, D are (6,)

        >>> tg = robot.fdyn(10, q0, myfunc, torque_args=(qstar, P, D))

        Many integrators have variable step length which is problematic if we
        want to animate the result.  If ``dt`` is specified then the solver
        results are interpolated in time steps of ``dt``.

        .. rubric:: Notes

        - This function performs poorly with non-linear joint friction,
            such as Coulomb friction.  The R.nofriction() method can be used
            to set this friction to zero.
        - If the function is not specified then zero force/torque is
            applied to the manipulator joints.
        - Interpolation is performed using
          `SciPy integrate.ode <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.ode.html>`_
        - The SciPy RK45 integrator is used by default
        - Interpolation is performed using
          `SciPy interp1d <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html>`_

        .. seealso:: :meth:`~roboticstoolbox.robot.DHRobot.DHRobot.accel` :meth:`~roboticstoolbox.robot.DHRobot.DHRobot.nofriction`, :meth:`~roboticstoolbox.robot.DHRobot.DHRobot.rne`.

        """
        self._require_dynamics()

        n = self.n

        if not isscalar(T):
            raise ValueError("T must be a scalar")
        q0 = getvector(q0, n)
        if qd0 is None:
            qd0 = np.zeros((n,))
        else:
            qd0 = getvector(qd0, n)
        if Q is not None and not callable(Q):
            raise ValueError("generalized joint torque function must be callable")
        # not a default argument, which would be one dict shared by every call
        Q_args = {} if Q_args is None else Q_args
        solver_args = {} if solver_args is None else solver_args

        # concatenate q and qd into the initial state vector
        x0 = np.r_[q0, qd0]

        # get user specified integrator
        scipy_integrator = integrate.__dict__[solver]

        integrator = scipy_integrator(
            lambda t, y: self._fdyn(t, y, Q, Q_args),
            t0=0.0,
            y0=x0,
            t_bound=T,
            **solver_args,
        )

        # initialize list of time and states
        tlist = [0]
        xlist = [np.r_[q0, qd0]]

        if progress:
            _printProgressBar(0, prefix="Progress:", suffix="complete", length=60)

        while integrator.status == "running":
            # step the integrator, calls _fdyn multiple times
            integrator.step()

            if integrator.status == "failed":
                raise RuntimeError("integration completed with failed status ")

            # stash the results
            tlist.append(integrator.t)
            xlist.append(integrator.y)

            # update the progress bar
            if progress:
                _printProgressBar(
                    integrator.t / T, prefix="Progress:", suffix="complete", length=60
                )

        # cleanup the progress bar
        if progress:
            print("\r" + " " * 90 + "\r")

        tarray = np.array(tlist)
        xarray = np.array(xlist)

        if dt is not None:
            # interpolate data to equal time steps of dt
            interp = interpolate.interp1d(tarray, xarray, axis=0)

            tnew = np.arange(0, T, dt)
            xnew = interp(tnew)
            return fdyn(tnew, xnew[:, :n], xnew[:, n:])
        else:
            return fdyn(tarray, xarray[:, :n], xarray[:, n:])

    def _fdyn(
        self: RobotProto,
        t: float,
        x: NDArray,
        Qfunc: Callable[[Any, float, NDArray, NDArray], NDArray] | None,
        Qargs: dict,
    ) -> NDArray:
        """
        Private function called by fdyn

        Called by ``fdyn`` to evaluate the robot velocity and acceleration for
        forward dynamics.

        :param t: current time
        :param x: current state [q, qd]
        :type x: ndarray(2n,)
        :param Qfunc: a function that computes torque as a function of time
            and/or state
        :param Qargs: arguments passed to ``Qfunc``
        :type Qargs: dict
        :returns: derivative of current state [qd, qdd]
        :rtype: ndarray(2n,)

        """
        n = self.n

        q = x[0:n]
        qd = x[n:]

        # evaluate the torque function if one is given
        if Qfunc is None:
            tau = np.zeros((n,))
        else:
            tau = Qfunc(self, t, q, qd, **Qargs)
            if len(tau) != n or not all(np.isreal(tau)):
                raise RuntimeError(
                    "torque function must return vector with N real elements"
                )

        qdd = self.accel(q, qd, tau)

        return np.r_[qd, qdd]

    def accel(self: RobotProto, q: Any, qd: Any, torque: Any, gravity: Any = None) -> Any:
        r"""
        Compute acceleration due to applied torque

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param qd: Joint velocity
        :type qd: ndarray(n,) or ndarray(m,n)
        :param torque: Joint torques of the robot
        :type torque: ndarray(n,) or ndarray(m,n)
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); if not supplied, uses the
            ``gravity`` attribute of self
        :returns: Joint accelerations
        :rtype: ndarray(n,)

        ``qdd = accel(q, qd, torque)`` calculates a vector (n) of joint
        accelerations that result from applying the actuator force/torque (n)
        to the manipulator in state `q` (n) and `qd` (n), and ``n`` is
        the number of robot joints.

        .. math::

            \ddot{q} = \mathbf{M}^{-1} \left(\tau - \mathbf{C}(q)\dot{q} - \mathbf{g}(q)\right)

        **Trajectory operation**

        If `q`, `qd`, torque are matrices (m,n) then ``qdd`` is a matrix (m,n)
        where each row is the acceleration corresponding to the equivalent rows
        of q, qd, torque.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.accel(puma.qz, 0.5 * np.ones(6), np.zeros(6))

        .. rubric:: Notes

        - Useful for simulation of manipulator dynamics, in
            conjunction with a numerical integration function.
        - Uses the method 1 of Walker and Orin to compute the forward
            dynamics.
        - Featherstone's method is more efficient for robots with large
            numbers of joints.
        - Joint friction is considered.

        .. rubric:: References

        - Efficient dynamic computer simulation of robotic mechanisms,
            M. W. Walker and D. E. Orin,
            ASME Journal of Dynamic Systems, Measurement and Control, vol.
            104, no. 3, pp. 205-211, 1982.

        """
        self._require_dynamics()

        q = getmatrix(q, (None, self.n))
        qd = getmatrix(qd, (None, self.n))
        torque = getmatrix(torque, (None, self.n))

        qdd = np.zeros((q.shape[0], self.n))

        for k, (qk, qdk, tauk) in enumerate(zip(q, qd, torque)):
            # Compute current manipulator inertia torques resulting from unit
            # acceleration of each joint with no gravity.
            qI = (np.c_[qk] @ np.ones((1, self.n))).T
            qdI = np.zeros((self.n, self.n))
            qddI = np.eye(self.n)

            # rne() squeezes a single row, so reshape for a one-joint robot
            M = self.rne(qI, qdI, qddI, gravity=[0, 0, 0]).reshape(self.n, self.n)

            # Compute gravity and coriolis torque torques resulting from zero
            # acceleration at given velocity & with gravity acting.
            tau = self.rne(qk, qdk, np.zeros((1, self.n)), gravity=gravity)

            # solve is faster than inv() which is faster than pinv()
            qdd[k, :] = np.linalg.solve(M, tauk - tau)

        if q.shape[0] == 1:
            return qdd[0, :]
        else:
            return qdd

    def payload_capacity(
        self: RobotProto,
        q: ArrayLike,
        tau_m: ArrayLike,
        w: ArrayLike,
        frame: L["base", "ee"] = "base",
    ) -> NDArray:
        """
        Compute the payload capacity of the manipulator

        :param q: Joint coordinates for trajectory
        :type q: ndarray(m,n) where `m` is the number of trajectory points and `n` is
            the number of robot joints
        :param tau_m: actuator torque limits
        :type tau_m: ndarray(n,), ndarray(1,n), ndarray(2,n) where `n` is the number of
            robot joints
        :param w: External wrench applied to the end-effector
        :type w: ArrayLike(6)
        :param frame: the frame in which ``w`` is expressed, ``"base"`` for the base
            frame (default) and ``"ee"`` for the end-effector frame, which includes
            the tool transform
        :returns: Payload capacity of the manipulator
        :rtype: ndarray(m,n)

        For each configuration, row of ``q``, compute the multiple of the applied external
        wrench ``w`` that can be applied to the end-effector without exceeding the
        actuator torque limits ``tau_m``.  If ``w`` is the weight of a 1 kg mass then
        the multiple is the capacity in kg.  A load such as a weight is fixed in the
        world, so ``w`` is in the base frame by default; use ``frame="ee"`` for a wrench
        that is fixed to the end-effector, such as a force along the tool axis.  This
        multiple is computed for each joint and can be
        
        * a positive real number
        * ``inf`` the joint has no role in determining the payload capacity
        * ``nan`` the gravity load already exceeds the joint torque limit

        The joint with the lowest payload capacity is the one that determines the
        overall payload capacity for that configuration.  
        
        The result is a matrix of payload capacities for each joint and configuration.

        The joint force/torque limits ``tau_m`` are given as an array of shape (n,) or
        (1,n) of maximum values, in which case the minimum is the negative of the
        maximum, or (2,n), in which case the first row is the minimum and the second
        row is the maximum.
        
        .. rubric:: Examples

        In this example we compute the payload capacity of the Puma560 robot along a
        straight line trajectory in the x-direction, moving from tightly folded to
        almost straight.  The end-effector is oriented with the tool frame pointing in
        the x-direction, and a tool offset is added so that the load causes a moment on
        the wrist.  The external wrench is a downward force of 9.81 N, which is
        equivalent to a 1 kg mass.  The torque limits are the motor fuse limits from
        Table 2.17 of "Visual Control of Robots", Corke (1996).  The payload capacity,
        as well as the limiting joint, is plotted as a function of the x-position of the
        end-effector.  The minimum payload capacity is also plotted, along with the
        index of the joint that determines the payload capacity.

        .. code::

            >>> from roboticstoolbox import models
            >>> import matplotlib.pyplot as plt
            >>> import numpy as np
            >>> from spatialmath import SE3
            >>> puma = models.DH.Puma560()
            >>> puma.tool = SE3.Tz(0.05)
            >>> T = SE3.Tx(np.arange(0.35, 0.85, 0.01)) * SE3.Tz(puma.links[0].d) * SE3.Ry(90, "deg")
            >>> sol = puma.ikine_a(T)
            >>> w = [0,0,-9.81,0,0,0]
            >>> cap = puma.payload_capacity(sol.q, [56, 97, 52,10,10,10], w)
            >>> plt.plot(T.x, [np.min(c) for c in cap])
            >>> plt.plot(T.x, [np.argmin(c) for c in cap])

        .. plot::

            from roboticstoolbox import models
            import matplotlib.pyplot as plt
            import numpy as np
            from spatialmath import SE3
            puma = models.DH.Puma560()
            puma.tool = SE3.Tz(0.05)
            T = SE3.Tx(np.arange(0.35, 0.85, 0.01)) * SE3.Tz(puma.links[0].d) * SE3.Ry(90, "deg") 
            sol = puma.ikine_a(T) 
            w = [0,0,-9.81,0,0,0] 
            cap = puma.payload_capacity(sol.q, [56, 97, 52,10,10,10], w)
            fig, (ax1, ax2) = plt.subplots(2, 1)
            ax1.plot(T.x, [np.min(c) for c in cap])
            ax1.set_ylabel("payload capacity (kg)")
            ax1.grid(True)
            ax2.plot(T.x, [np.argmin(c) for c in cap])
            ax2.set_xlabel("x-position of end-effector (m)")
            ax2.set_ylabel("index of limiting joint")
            ax2.grid(True)

        Derived from the MATLAB functions ``pay`` and ``paycap`` originally contributed
        to the MATLAB Robotics Toolbox by Bryan Moutrie (@au-phiware). Ported to Python
        and adapted for ``robotics-toolbox-python`` with permission from the original
        author.

        .. versionadded:: 1.5.0

        :seealso: :meth:`gravload` :meth:`payload`
        """
        # each of τ_min, τ_max are (n,) arrays of joint torque limits
        tau_m = np.asarray(getmatrix(tau_m, (None, self.n)))
        if tau_m.shape[0] == 1:
            τ_max = tau_m.squeeze()
            τ_min = -τ_max
        else:
            τ_min = tau_m[0].squeeze()
            τ_max = tau_m[1].squeeze()

        w = np.asarray(getvector(w, 6))
        q = np.asarray(getmatrix(q, (None, self.n)))

        # the Jacobian that is in the frame of the wrench
        if frame == "base":
            jacobian = self.jacob0
        elif frame == "ee":
            jacobian = self.jacobe
        else:
            raise ValueError(f"frame is {frame!r}, choose from: 'base', 'ee'")

        # The motor torque that holds the robot and a payload s * w is
        #   τ = τ_g + s τ_p
        # where τ_g is the gravity load, and τ_p is the torque due to w, which is
        # -Jᵀw since w is the wrench that the payload applies to the robot.
        limits = []
        for _q in q:
            τ_g = self.gravload(_q)
            τ_p = -jacobian(_q).T @ w

            # Pick the appropriate bound based on sign of τ_p
            bound = np.where(τ_p > 0, τ_max, τ_min)

            with np.errstate(divide='ignore', invalid='ignore'):
                s = np.where(abs(τ_p) > 1e-10, (bound - τ_g) / τ_p, np.inf)
            # Overwrite out-of-bounds positions with NaN
            s[(τ_g > τ_max) | (τ_g < τ_min)] = np.nan
            limits.append(s)

        return np.array(limits)

    def payload(self: RobotProto, m: float, p: ArrayLike | None = None) -> None:
        """
        Add a payload to the end-effector

        :param m: mass (kg)
        :param p: position in end-effector frame
        :type p: ndarray(3,)

        payload(m, p) adds a payload with point mass m at position p in the
        end-effector coordinate frame.

        payload(m) adds a payload with point mass m at the origin of the
        end-effector coordinate frame.

        payload(0) removes added payload.

        The point mass is combined with the mass, centre of mass and inertia
        of the end-effector link, and ``p`` is expressed in that link's frame.
        The link's own parameters are kept, so each call replaces the payload
        added by the previous one, and a payload of zero mass leaves the
        dynamics unchanged.

        .. note:: The end-effector link is ``ee_links[0]`` when the robot has
            a single end-effector.  A robot with several end-effectors has no
            single end-effector link, and the payload is added to
            ``links[n - 1]`` as in earlier releases.

        """

        if len(self.ee_links) == 1:
            link = self.ee_links[0]
        else:
            link = self.links[self.n - 1]

        # the link's own mass, centre of mass and inertia, saved by the first
        # call so that a later payload replaces this one rather than adding to it
        own = getattr(link, "_payload_own", None)
        if own is None:
            own = (link.m, np.array(link.r), np.array(link.I))
            link._payload_own = own
        m0, r0, I0 = own

        if m == 0:
            link.m = m0
            link.r = r0.copy()
            link.I = I0.copy()
            return

        p = np.zeros(3) if p is None else getvector(p, 3)
        mc = m0 + m
        rc = (m0 * r0 + m * p) / mc

        # inertia about the combined centre of mass, by the parallel axis
        # theorem, the point mass having no inertia about its own centre
        d0 = r0 - rc
        dp = p - rc
        E = np.eye(3)
        link.m = mc
        link.r = rc
        link.I = (
            I0
            + m0 * (np.dot(d0, d0) * E - np.outer(d0, d0))
            + m * (np.dot(dp, dp) * E - np.outer(dp, dp))
        )

    def jointdynamics(self: RobotProto, q: Any, qd: Any = None) -> Any:
        r"""
        Transfer function of joint actuator

        :param q: Joint coordinates
        :type q: ndarray(n,)
        :param qd: Joint velocity
        :type qd: ndarray(n,)
        :returns: transfer function denominators
        :rtype: list of 2-tuples

        ``tf = jointdynamics(q)`` calculates a vector of n
        continuous-time transfer functions that represent the transfer
        function 1/(Js+B) for each joint **motor** based on the dynamic
        parameters of the robot and the configuration q (n). n is the number of
        robot joints.  The result is a list of tuples (J, B) for each joint,
        referred to the motor side of the gearbox.

        ``tf = jointdynamics(q, qd)`` as above but include the linearized
        effects of Coulomb friction when operating at joint velocity QD
        (1xN).  The Coulomb friction acts against the motor velocity,
        :math:`|G| \dot{q}`, so it adds :math:`T_c / (|G| \dot{q})` to B.

        .. versionchanged:: 1.6.0
            The linearized Coulomb friction is divided by the gear ratio
            :math:`|G|` as well as by the joint velocity, since ``Tc`` is a
            motor friction.  It was too large by a factor of :math:`|G|`, which
            is 53 to 108 for the Puma560.  Nothing changes for :math:`G=1`.

        """

        # One entry per joint, in joint order. Static links, such as the
        # fixed links of a URDF model, have no actuator and are skipped.
        joints = [link for link in self.links if link.isjoint]

        tf = []
        for j, link in enumerate(joints):
            # compute inertia for this joint
            zero = np.zeros(self.n)
            qdd = np.zeros(self.n)
            qdd[j] = 1
            M = self.rne(q, zero, qdd, gravity=[0, 0, 0])
            J = link.Jm + M[j] / abs(link.G) ** 2

            # compute friction
            B = link.B
            if qd is not None:
                # add linearized Coulomb friction at the operating point,
                # using this joint's own velocity
                # Tc is a motor friction, which acts against the motor velocity
                # abs(G) * qd[j].  The sign of G is irrelevant, as in Link.friction
                if qd[j] > 0:
                    B += link.Tc[0] / (abs(link.G) * qd[j])
                elif qd[j] < 0:
                    B += link.Tc[1] / (abs(link.G) * qd[j])
            tf.append(((1,), (J, B)))

        return tf

    def cinertia(self: RobotProto, q: Any) -> None:
        """
        Deprecated, use ``inertia_x``

        """
        warnings.warn("cinertia is deprecated, use inertia_x", DeprecationWarning)

    def inertia(self: RobotProto, q: NDArray) -> NDArray:
        """
        Manipulator inertia matrix

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :returns: The inertia matrix
        :rtype: ndarray(n,n)

        ``inertia(q)`` is the symmetric joint inertia matrix (n,n) which
        relates joint torque to joint acceleration for the robot at joint
        configuration q.

        **Trajectory operation**

        If ``q`` is a matrix (m,n), each row is interpreted as a joint state
        vector, and the result is a 3d-matrix (nxnxk) where each plane
        corresponds to the inertia for the corresponding row of q.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.inertia(puma.qz)

        .. rubric:: Notes

        - The diagonal elements ``M[j,j]`` are the inertia seen by joint
            actuator ``j``.
        - The off-diagonal elements ``M[j,k]`` are coupling inertias that
            relate acceleration on joint ``j`` to force/torque on
            joint ``k``.
        - The diagonal terms include the motor inertia reflected through
            the gear ratio.

        .. seealso:: :func:`cinertia`

        """
        self._require_dynamics()
        q = getmatrix(q, (None, self.n))

        In = np.zeros((q.shape[0], self.n, self.n))

        # indices of the elements below the diagonal
        lower = np.tril_indices(self.n, -1)

        for k, qk in enumerate(q):
            M = In[k, :, :]
            M[:, :] = self.rne(
                (np.c_[qk] @ np.ones((1, self.n))).T,
                np.zeros((self.n, self.n)),
                np.eye(self.n),
                gravity=[0, 0, 0],
            )

            # RNE computes every element independently, so M is symmetric only
            # up to rounding error. Copy the upper triangle to the lower one to
            # make M exactly symmetric.
            M[lower] = M.T[lower]

        if q.shape[0] == 1:
            return In[0, :, :]
        else:
            return In

    def coriolis(self: RobotProto, q: Any, qd: Any) -> Any:
        r"""
        Coriolis and centripetal term

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param qd: Joint velocity
        :type qd: ndarray(n,) or ndarray(m,n)
        :returns: Coriolis/centripetal velocity matrix
        :rtype: ndarray(n,n)

        ``coriolis(q, qd)`` calculates the Coriolis/centripetal matrix (n,n)
        for the robot in configuration ``q`` and velocity ``qd``, where ``n``
        is the number of joints.

        The product :math:`\mathbf{C} \dot{q}` is the vector of joint
        force/torque due to velocity coupling. The diagonal elements are due to
        centripetal effects and the off-diagonal elements are due to Coriolis
        effects. This matrix is also known as the velocity coupling matrix,
        since it describes the disturbance forces on any joint due to
        velocity of all other joints.

        **Trajectory operation**

        If ``q`` and `qd` are matrices (m,n), each row is interpreted as a
        joint configuration, and the result (n,n,m) is a 3d-matrix where
        each plane corresponds to a row of ``q`` and ``qd``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.coriolis(puma.qz, 0.5 * np.ones((6,)))

        .. rubric:: Notes

        - Joint viscous friction is also a joint force proportional to
            velocity but it is eliminated in the computation of this value.
        - Computationally slow, involves :math:`n^2/2` invocations of RNE.

        """
        self._require_dynamics()

        q = getmatrix(q, (None, self.n))
        qd = getmatrix(qd, (None, self.n))
        if q.shape[0] != qd.shape[0]:
            raise ValueError("q and qd must have the same number of rows")

        # ensure that friction doesn't enter the mix, it's also a velocity
        # dependent force/torque
        r1 = self.nofriction(True, True)

        C = np.zeros((q.shape[0], self.n, self.n))
        Csq = np.zeros((q.shape[0], self.n, self.n))

        # Find the torques that depend on a single finite joint speed,
        # these are due to the squared (centripetal) terms
        # set QD = [1 0 0 ...] then resulting torque is due to qd_1^2
        for k, qk in enumerate(q):
            for i in range(self.n):
                QD = np.zeros(self.n)
                QD[i] = 1
                tau = r1.rne(qk, QD, np.zeros(self.n), gravity=[0, 0, 0])
                Csq[k, :, i] = Csq[k, :, i] + tau

        # Find the torques that depend on a pair of finite joint speeds,
        # these are due to the product (Coriolis) terms
        # set QD = [1 1 0 ...] then resulting torque is due to
        # qd_1 qd_2 + qd_1^2 + qd_2^2
        for k, (qk, qdk) in enumerate(zip(q, qd)):
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    # Find a product term  qd_i * qd_j
                    QD = np.zeros(self.n)
                    QD[i] = 1
                    QD[j] = 1
                    tau = r1.rne(qk, QD, np.zeros(self.n), gravity=[0, 0, 0])

                    C[k, :, j] = (
                        C[k, :, j] + (tau - Csq[k, :, j] - Csq[k, :, i]) * qdk[i] / 2
                    )

                    C[k, :, i] = (
                        C[k, :, i] + (tau - Csq[k, :, j] - Csq[k, :, i]) * qdk[j] / 2
                    )

            C[k, :, :] = C[k, :, :] + Csq[k, :, :] @ np.diag(qdk)

        if q.shape[0] == 1:
            return C[0, :, :]
        else:
            return C

    def gravload(
        self: RobotProto, q: ArrayLike | None = None, gravity: ArrayLike | None = None
    ) -> Any:
        """
        Compute gravity load

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); if not supplied, uses the
            stored gravity values
        :type gravity: ndarray(3,)
        :returns: The generalised joint force/torques due to gravity
        :rtype: ndarray(n,)

        ``robot.gravload(q)`` calculates the joint gravity loading (n) for
        the robot in the joint configuration ``q`` and using the default
        gravitational acceleration specified in the DHRobot object.

        ``robot.gravload(q, gravity=g)`` as above except the gravitational
        acceleration is explicitly specified as ``g``.

        The return value is referenced to the load, not the motor, the gear ratio is not taken into account.

        **Trajectory operation**

        If q is a matrix (nxm) each column is interpreted as a joint
        configuration vector, and the result is a matrix (nxm) each column
        being the corresponding joint torques.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.gravload(puma.qz)

        """
        self._require_dynamics()

        q = np.asarray(getmatrix(q, (None, self.n)))

        if gravity is None:
            gravity = self.gravity
        else:
            gravity = getvector(gravity, 3)

        taug = np.zeros((q.shape[0], self.n))
        z = np.zeros(self.n)

        for k, qk in enumerate(q):
            taug[k, :] = self.rne(qk, z, z, gravity=gravity)

        if q.shape[0] == 1:
            return taug[0, :]
        else:
            return taug

    def inertia_x(
        self: RobotProto,
        q: Any = None,
        pinv: bool = False,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] = "rpy/xyz",
        Ji: Any = None,
    ) -> Any:
        r"""
        Operational space inertia matrix

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param pinv: use pseudo inverse rather than inverse (Default value = False)
        :param representation: the type of analytical Jacobian to use, default is
            ``'rpy/xyz'``
        :param Ji: The inverse analytical Jacobian (base-frame)
        :type Ji: ndarray(6,n)
        :returns: The operational space inertia matrix
        :rtype: ndarray(6,6)

        ``robot.inertia_x(q)`` is the operational space (Cartesian) inertia
        matrix which relates Cartesian force/torque to Cartesian
        acceleration at the joint configuration q.

        .. math::

            \mathbf{M}_x = \mathbf{J}(q)^{-T} \mathbf{M}(q) \mathbf{J}(q)^{-1}

        The transformation to operational space requires an analytical, rather
        than geometric, Jacobian. ``analytical`` can be one of:

            =============  ========================================
            Value          Rotational representation
            =============  ========================================
            ``'rpy/xyz'``  RPY angular rates in XYZ order (default)
            ``'rpy/zyx'``  RPY angular rates in XYZ order
            ``'eul'``      Euler angular rates in ZYZ order
            ``'exp'``      exponential coordinate rates
            =============  ========================================

        **Trajectory operation**

        If ``q`` is a matrix (m,n), each row is interpreted as a joint state
        vector, and the result is a 3d-matrix (m,n,n) where each plane
        corresponds to the Cartesian inertia for the corresponding
        row of ``q``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.inertia_x(puma.qn)

        .. rubric:: Notes

        - If the robot is not 6 DOF the ``pinv`` option is set True.
        - ``pinv()`` is around 5x slower than ``inv()``

        .. warning:: Assumes that the operational space has 6 DOF.

        .. seealso:: :func:`inertia`

        """

        q = getmatrix(q, (None, self.n))
        if q.shape[1] != 6:
            pinv = True

        if q.shape[0] == 1:
            # single q case
            if Ji is None:
                Ja = self.jacob0_analytical(q[0, :], representation)
                if pinv:
                    Ji = np.linalg.pinv(Ja)
                else:
                    Ji = np.linalg.inv(Ja)
            M = self.inertia(q[0, :])
            return Ji.T @ M @ Ji

        else:
            # trajectory case
            Mt = np.zeros((q.shape[0], 6, 6))

            for k, qk in enumerate(q):
                Ja = self.jacob0_analytical(qk, representation)
                if pinv:
                    Ji = np.linalg.pinv(Ja)
                else:
                    Ji = np.linalg.inv(Ja)
                M = self.inertia(qk)
                Mt[k, :, :] = Ji.T @ M @ Ji

            return Mt

    def coriolis_x(
        self: RobotProto,
        q: Any,
        qd: Any,
        pinv: bool = False,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] = "rpy/xyz",
        J: Any = None,
        Ji: Any = None,
        Jd: Any = None,
        C: Any = None,
        Mx: Any = None,
    ) -> Any:
        r"""
        Operational space Coriolis and centripetal term

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param qd: Joint velocity
        :type qd: ndarray(n,) or ndarray(m,n)
        :param pinv: use pseudo inverse rather than inverse (Default value = False)
        :param representation: the type of analytical Jacobian to use, default is
            ``'rpy/xyz'``
        :param J: pre-computed analytical Jacobian (optional)
        :type J: ndarray(6,n)
        :param Ji: pre-computed inverse analytical Jacobian (optional)
        :type Ji: ndarray(n,6)
        :param Jd: pre-computed time-derivative of analytical Jacobian (optional)
        :type Jd: ndarray(6,n)
        :param C: pre-computed joint-space Coriolis matrix (optional)
        :type C: ndarray(n,n)
        :param Mx: pre-computed operational-space inertia matrix (optional)
        :type Mx: ndarray(6,6)
        :returns: Operational space velocity matrix
        :rtype: ndarray(6,6)

        ``coriolis_x(q, qd)`` is the Coriolis/centripetal matrix (m,m)
        in operational space for the robot in configuration ``q`` and velocity
        ``qd``, where ``n`` is the number of joints.

        .. math::

            \mathbf{C}_x = \mathbf{J}(q)^{-T} \mathbf{C}(q, \dot{q})
                \mathbf{J}(q)^{-1}
                - \mathbf{M}_x(q) \dot{\mathbf{J}}(q, \dot{q})
                \mathbf{J}(q)^{-1}

        The product :math:`\mathbf{C} \dot{x}` is the operational space wrench
        due to joint velocity coupling. This matrix is also known as the
        velocity coupling matrix, since it describes the disturbance forces on
        any joint due to velocity of all other joints.

        The transformation to operational space requires an analytical, rather
        than geometric, Jacobian. ``analytical`` can be one of:

            =============  ========================================
            Value          Rotational representation
            =============  ========================================
            ``'rpy/xyz'``  RPY angular rates in XYZ order (default)
            ``'rpy/zyx'``  RPY angular rates in XYZ order
            ``'eul'``      Euler angular rates in ZYZ order
            ``'exp'``      exponential coordinate rates
            =============  ========================================

        **Trajectory operation**

        If ``q`` and `qd` are matrices (m,n), each row is interpreted as a
        joint configuration, and the result is an array (m,6,6) where
        each matrix corresponds to a row of ``q`` and ``qd``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.coriolis_x(puma.qn, 0.5 * np.ones((6,)))

        .. rubric:: Notes

        - Joint viscous friction is also a joint force proportional to
            velocity but it is eliminated in the computation of this value.
        - Computationally slow, involves :math:`n^2/2` invocations of RNE.
        - If the robot is not 6 DOF the ``pinv`` option is set True.
        - ``pinv()`` is around 5x slower than ``inv()``

        .. warning:: Assumes that the operational space has 6 DOF.

        .. seealso:: :func:`coriolis` :func:`inertia_x` :meth:`~roboticstoolbox.robot.Robot.Robot.hessian0`

        """

        q = getmatrix(q, (None, self.n))
        qd = getmatrix(qd, (None, self.n))
        if q.shape[0] != qd.shape[0]:
            raise ValueError("q and qd must have the same number of rows")
        n = q.shape[1]
        if n != 6:
            pinv = True

        Ct = np.zeros((q.shape[0], 6, 6))

        for k, (qk, qdk) in enumerate(zip(q, qd)):
            Jik = Ji
            if Jik is None:
                Ja = J if J is not None else self.jacob0_analytical(qk, representation)
                Jik = np.linalg.pinv(Ja) if pinv else np.linalg.inv(Ja)

            Ck = C if C is not None else self.coriolis(qk, qdk)
            Mxk = Mx if Mx is not None else self.inertia_x(qk, Ji=Jik)
            Jdk = (
                Jd
                if Jd is not None
                else self.jacob0_dot(qk, qdk, representation=representation)
            )

            Ct[k, :, :] = Jik.T @ Ck @ Jik - Mxk @ Jdk @ Jik

        if q.shape[0] == 1:
            return Ct[0, :, :]
        else:
            return Ct

    def gravload_x(
        self: RobotProto,
        q: Any = None,
        gravity: Any = None,
        pinv: bool = False,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] = "rpy/xyz",
        Ji: Any = None,
    ) -> Any:
        r"""
        Operational space gravity load

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); if not supplied, uses the
            ``gravity`` attribute of self
        :type gravity: ndarray(3,)
        :param pinv: use pseudo inverse rather than inverse (Default value = False)
        :param representation: the type of analytical Jacobian to use, default is
            ``'rpy/xyz'``
        :param Ji: pre-computed inverse analytical Jacobian (optional)
        :type Ji: ndarray(n,6)
        :returns: The operational space gravity wrench
        :rtype: ndarray(6,)

        ``robot.gravload_x(q)`` calculates the gravity wrench for
        the robot in the joint configuration ``q`` and using the default
        gravitational acceleration specified in the robot object.

        ``robot.gravload_x(q, gravity=g)`` as above except the gravitational
        acceleration is explicitly specified as ``g``.

        .. math::

            \mathbf{G}_x = \mathbf{J}(q)^{-T} \mathbf{G}(q)

        The transformation to operational space requires an analytical, rather
        than geometric, Jacobian. ``analytical`` can be one of:

            =============  ========================================
            Value          Rotational representation
            =============  ========================================
            ``'rpy/xyz'``  RPY angular rates in XYZ order (default)
            ``'rpy/zyx'``  RPY angular rates in XYZ order
            ``'eul'``      Euler angular rates in ZYZ order
            ``'exp'``      exponential coordinate rates
            =============  ========================================

        **Trajectory operation**

        If q is a matrix (m,n), each row is interpreted as a joint
        configuration vector, and the result is a matrix (m,6) with one
        gravity wrench per row.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.gravload_x(puma.qn)

        .. rubric:: Notes

        - If the robot is not 6 DOF the ``pinv`` option is set True.
        - ``pinv()`` is around 5x slower than ``inv()``

        .. warning:: Assumes that the operational space has 6 DOF.

        .. seealso:: :func:`gravload`

        """

        q = getmatrix(q, (None, self.n))
        if q.shape[1] != 6:
            pinv = True

        taug = np.zeros((q.shape[0], 6))
        for k, qk in enumerate(q):
            Jik = Ji
            if Jik is None:
                Ja = self.jacob0_analytical(qk, representation=representation)
                Jik = np.linalg.pinv(Ja) if pinv else np.linalg.inv(Ja)

            G = self.gravload(qk, gravity=gravity)
            taug[k, :] = Jik.T @ G

        if q.shape[0] == 1:
            return taug[0, :]
        else:
            return taug

    def accel_x(
        self: RobotProto,
        q: Any,
        xd: Any,
        wrench: Any,
        gravity: Any = None,
        pinv: bool = False,
        representation: L["rpy/xyz", "rpy/zyx", "eul", "exp"] = "rpy/xyz",
    ) -> Any:
        r"""
        Operational space acceleration due to applied wrench

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param xd: Operational space velocity of the end-effector
        :type xd: ndarray(6,)
        :param wrench: Wrench applied to the end-effector
        :type wrench: ndarray(6,)
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); if not supplied, uses the
            ``gravity`` attribute of self
        :param pinv: use pseudo inverse rather than inverse
        :param representation: the type of analytical Jacobian to use, default is
            ``'rpy/xyz'``
        :returns: Operational space accelerations of the end-effector
        :rtype: ndarray(6,)

        ``xdd = accel_x(q, xd, wrench)`` is the operational space acceleration
        due to ``wrench`` applied to the end-effector of a robot in joint
        configuration ``q`` and operational space velocity ``xd``.

        .. math::

            \ddot{x} = \dot{\mathbf{J}}_a(q, \dot{q})\dot{q}
                + \mathbf{J}_a(q) \mathbf{M}(q)^{-1} \left(
                    \mathbf{J}_a(q)^T w - \mathbf{C}(q)\dot{q}
                    - \mathbf{g}(q)
                \right)

        **Trajectory operation**

        If ``q`` is a matrix (m,n), and ``xd`` and ``wrench`` are matrices
        (m,6), then ``xdd`` is a matrix (m,6) where each row is the acceleration
        corresponding to the equivalent rows of ``q``, ``xd``, and ``wrench``.

        .. rubric:: Notes

        - Useful for simulation of manipulator dynamics, in
            conjunction with a numerical integration function.
        - Uses the method 1 of Walker and Orin to compute the forward
            dynamics.
        - Featherstone's method is more efficient for robots with large
            numbers of joints.
        - Joint friction is considered.

        .. seealso:: :func:`accel`

        """

        q = getmatrix(q, (None, self.n))
        xd = getmatrix(xd, (None, 6))
        w = getmatrix(wrench, (None, 6))
        if q.shape[0] != xd.shape[0] or q.shape[0] != w.shape[0]:
            raise ValueError("q, xd and wrench must have the same number of rows")
        if q.shape[1] != 6:
            pinv = True

        xdd = np.zeros((q.shape[0], 6))

        for k, (qk, xdk, wk) in enumerate(zip(q, xd, w)):
            Ja = self.jacob0_analytical(qk, representation=representation)
            if pinv:
                Ji = np.linalg.pinv(Ja)
            else:
                Ji = np.linalg.inv(Ja)

            # Compute current manipulator inertia tensor
            # shortcut from torques resulting from unit
            # acceleration of each joint with zero gravity and zero velocity
            qI = (np.c_[qk] @ np.ones((1, self.n))).T
            qdI = np.zeros((self.n, self.n))
            qddI = np.eye(self.n)
            M = self.rne(qI, qdI, qddI, gravity=[0, 0, 0])

            # Compute gravity and coriolis torque torques resulting from zero
            # acceleration at given velocity & with gravity acting.
            tau_rne = self.rne(qk, Ji @ xdk, np.zeros((1, self.n)), gravity=gravity)

            # solve is faster than inv() which is faster than pinv()
            #   tau_rne = C(q,qd) + G(q)
            #   qdd = M^-1 (tau - C(q,qd) - G(q))
            qdd = np.linalg.solve(M, Ja.T @ wk - tau_rne)

            # xd = Ja qd
            # xdd = Jad qd + Ja qdd
            qdk = Ji @ xdk
            Jad = self.jacob0_dot(qk, qdk, representation=representation)

            xdd[k, :] = Jad @ qdk + Ja @ qdd

        if q.shape[0] == 1:
            return xdd[0, :]
        else:
            return xdd

    def itorque(self: RobotProto, q: Any, qdd: Any) -> Any:
        r"""
        Inertia torque

        :param q: Joint coordinates
        :type q: ndarray(n,) or ndarray(m,n)
        :param qdd: Joint acceleration
        :type qdd: ndarray(n,) or ndarray(m,n)
        :returns: The inertia torque vector
        :rtype: ndarray(n,)

        ``itorque(q, qdd)`` is the inertia force/torque vector (n) at
        the specified joint configuration q (n) and acceleration qdd (n), and
        ``n`` is the number of robot joints. It is :math:`\mathbf{I}(q) \ddot{q}`.

        **Trajectory operation**

        If ``q`` and ``qdd`` are matrices (m,n), each row is interpreted as a
        joint configuration, and the result is a matrix (m,n) where each row is
        the corresponding joint torques.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.itorque(puma.qz, 0.5 * np.ones((6,)))

        .. rubric:: Notes

        - If the robot model contains non-zero motor inertia then this
            will be included in the result.

        .. seealso:: :func:`inertia`

        """
        self._require_dynamics()

        q = getmatrix(q, (None, self.n))
        qdd = getmatrix(qdd, (None, self.n))
        if q.shape[0] != qdd.shape[0]:
            raise ValueError("q and qdd must have the same number of rows")

        taui = np.zeros((q.shape[0], self.n))

        for k, (qk, qddk) in enumerate(zip(q, qdd)):
            taui[k, :] = self.rne(qk, np.zeros(self.n), qddk, gravity=[0, 0, 0])

        if q.shape[0] == 1:
            return taui[0, :]
        else:
            return taui

    def perturb(self: RobotProto, p: float = 0.1) -> Any:
        """
        Perturb robot parameters

        :param p: The percent (+/-) to be perturbed. Default 10%
        :returns: A copy of the robot with dynamic parameters perturbed

        rp = perturb(p) is a new robot object in which the dynamic parameters
        (link mass and inertia) have been perturbed. The perturbation is
        multiplicative so that values are multiplied by random numbers in the
        interval (1-p) to (1+p). The name string of the perturbed robot is
        prefixed by 'P/'.

        Useful for investigating the robustness of various model-based control
        schemes. For example to vary parameters in the range +/- 10 percent
        is: r2 = puma.perturb(0.1)

        """

        r2 = self.copy()
        r2.name = "P/" + self.name

        for i in range(self.n):
            s = (2 * np.random.random() - 1) * p + 1
            r2.links[i].m = r2.links[i].m * s

            s = (2 * np.random.random() - 1) * p + 1
            r2.links[i].I = r2.links[i].I * s

        return r2


def _printProgressBar(
    fraction: Any,
    prefix: str = "",
    suffix: str = "",
    decimals: int = 1,
    length: int = 50,
    fill: str = "█",
    printEnd: str = "\r",
) -> None:

    percent = ("{0:." + str(decimals) + "f}").format(fraction * 100)
    filledLength = int(length * fraction)
    bar = fill * filledLength + "-" * (length - filledLength)
    print(f"\r{prefix} |{bar}| {percent}% {suffix}", end=printEnd)


if __name__ == "__main__":  # pragma nocover
    import roboticstoolbox as rtb

    puma = rtb.models.DH.Puma560()  # type: ignore[operator]  # class, not module
