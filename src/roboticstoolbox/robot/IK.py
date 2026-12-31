#!/usr/bin/env python

"""
@author Jesse Haviland
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from spatialmath import SE3

import roboticstoolbox as rtb
from roboticstoolbox.tools.types import ArrayLike, NDArray

if TYPE_CHECKING:  # pragma: nocover
    from roboticstoolbox.ets.ETS import ETS


try:
    import qpsolvers as qp

    _qp = True
except ImportError:  # pragma nocover
    _qp = False


def check_q0(q0: ArrayLike | None, n: int, slimit: int | None = None) -> NDArray | None:
    """
    Check the initial joint coordinates given to a numerical IK solver

    :param q0: initial joint coordinates, or None
    :param n: the number of joints
    :param slimit: if given, ``q0`` may also be a matrix (m, n), one row per search,
        with at most ``slimit`` rows
    :raises ValueError: if ``q0`` does not have the length ``n`` expected of it
    :returns: ``q0`` as an array, or None

    A wrong length used to be accepted without comment by the solvers that are
    written in C++, which then ignored ``q0`` and started from a random vector,
    and to give an unhelpful NumPy error from the ones written in Python.
    """
    if q0 is None:
        return None

    q0a = np.asarray(q0, dtype=float)

    if q0a.ndim == 1:
        if q0a.shape[0] != n:
            raise ValueError(
                f"q0 has length {q0a.shape[0]}, expected {n}, the number of joints"
            )
    elif q0a.ndim == 2 and slimit is not None:
        if q0a.shape[1] != n:
            raise ValueError(
                f"q0 has {q0a.shape[1]} columns, expected {n}, the number of joints"
            )
        if q0a.shape[0] > slimit:
            raise ValueError(f"q0 has {q0a.shape[0]} rows, but slimit is {slimit}")
    else:
        shape = (
            "a vector (n,) or a matrix (m, n)"
            if slimit is not None
            else "a vector (n,)"
        )
        raise ValueError(f"q0 must be {shape}, not an array with shape {q0a.shape}")

    return q0a


def check_mask(mask: ArrayLike | None) -> NDArray | None:
    """
    Check the Cartesian weighting mask given to a numerical IK solver

    :param mask: weights of the six Cartesian degrees of freedom, or None
    :raises ValueError: if ``mask`` is not a vector of 6 elements
    :returns: ``mask`` as an array, or None

    The solvers written in C++ read six elements from the mask, so a shorter one
    was read past its end.
    """
    if mask is None:
        return None

    maska = np.asarray(mask, dtype=float)

    if maska.shape != (6,):
        raise ValueError(
            f"mask must be a vector of 6 elements, not shape {maska.shape}"
        )

    return maska


@dataclass
class IKSolution:
    """
    A dataclass for representing an IK solution

    Attributes
    ----------
    q
        The joint coordinates of the solution (ndarray). Note that these
        will not be valid if failed to find a solution.  The shape is (n,) for a
        single pose, or (N, n) for a trajectory of N poses
    success
        True if a valid solution was found
    iterations
        How many iterations were performed
    searches
        How many searches were performed
    residual
        The final error value from the cost function
    reason
        The reason the IK problem failed if applicable


    .. versionchanged:: 1.0.3
        Added IKSolution dataclass to replace the IKsolution named tuple

    .. versionchanged:: 1.4.2
        Added ``__getitem__`` (positional indexing matching ``__iter__``'s
        order) and a ``__repr__`` matching ``__str__``, so ``ik_LM``/``ik_NR``/
        ``ik_GN`` (which now also return ``IKSolution``, see :meth:`~roboticstoolbox.ETS.ik_LM`)
        remain compatible with code that indexed the old bare tuple return

    .. versionchanged:: 1.5.0
        An ``IKSolution`` is now a sequence of the rows of ``q``, one per pose:
        ``len(sol)`` is the number of poses (1 for a single pose), and
        ``for q in sol`` and ``sol[i]`` give the joint vector of each pose.  This
        replaces iterating over the fields, so ``q, success, ... = sol`` and
        ``sol[1]`` no longer work, use the attributes or ``astuple``.  An
        ``IKSolution`` is true if ``success`` is true.  Printing a trajectory
        shows the number of poses and abbreviates a long ``q``, and the
        residual of a failed solution is no longer rounded to zero.

    The solution is a sequence of the rows of ``q``, one per pose.

    .. runblock:: pycon
    >>> import numpy as np
    >>> import roboticstoolbox as rtb
    >>> panda = rtb.models.Panda()
    >>> T = panda.fkine(panda.qr + np.array([[0], [0.05], [0.1]]))
    >>> sol = panda.ikine_LM(T, q0=panda.qr, seed=0)
    >>> len(sol)
    >>> sol[2]
    >>> sol[:2]
    >>> bool(sol) == sol.success

    A single pose is treated as one row, so ``len(sol)`` is 1 and ``sol[0]`` is
    ``q``.  ``sol[i]`` is the same as ``np.atleast_2d(sol.q)[i]``, it does not
    return an ``IKSolution`` since ``success``, ``residual`` and ``reason`` are
    values for the whole solution, not for each pose.
    """

    q: NDArray
    success: bool
    iterations: int = 0
    searches: int = 0
    residual: float = 0.0
    reason: str = ""

    def _rows(self) -> NDArray:
        # the joint coordinates as an array with one row per pose
        if self.q is None:
            return np.empty((0, 0))
        return np.atleast_2d(self.q)

    def __len__(self) -> int:
        """
        Number of poses, the number of rows of ``q``

        :returns: 1 for a single pose, N for a trajectory of N poses, 0 if ``q`` is
            ``None``
        """
        return 0 if self.q is None else self._rows().shape[0]

    def __iter__(self) -> Any:
        """
        Iterate over the joint coordinates of each pose

        :returns: an iterator over ``q``, one ndarray(n) per pose
        """
        return iter(self._rows())

    def __getitem__(self, i: Any) -> Any:
        """
        Joint coordinates of one or more poses

        :param i: an integer, slice or index array, as for a NumPy array
        :returns: ``np.atleast_2d(self.q)[i]``, an ndarray(n) for an integer index
        :raises IndexError: if the index is out of range
        """
        return self._rows()[i]

    def __bool__(self) -> bool:
        """
        True if the IK solution was successful

        :returns: the value of ``success``
        """
        return bool(self.success)

    def astuple(self) -> tuple:
        """
        The fields of the solution as a tuple

        :returns: ``(q, success, iterations, searches, residual, reason)``

        This is what iterating over an ``IKSolution`` gave before 1.5.0.
        """
        return (
            self.q,
            self.success,
            self.iterations,
            self.searches,
            self.residual,
            self.reason,
        )

    def __repr__(self) -> str:
        return str(self)

    def _q_str(self) -> str | None:
        # joint coordinates as text, a trajectory of many poses is abbreviated
        if self.q is None:
            return None

        fmt = {"float": lambda x: f"{0 if abs(x) < 1e-6 else x:.4g}"}

        def text(a: NDArray) -> str:
            return np.array2string(
                a,
                separator=", ",
                formatter=fmt,  # type: ignore[arg-type]
            )

        if self.q.ndim == 1 or len(self) <= 6:
            return text(self.q)

        # first three poses, an ellipsis, then the last two
        rows = self._rows()
        lines = [text(r) for r in rows[:3]] + ["..."] + [text(r) for r in rows[-2:]]
        return "[" + ",\n ".join(lines) + "]"

    def __str__(self) -> str:
        analytic = self.iterations == 0 and self.searches == 0

        # everything after q
        if self.success:
            status = "success=True"
        else:
            status = f"success=False, reason={self.reason}"
        if analytic:
            # not iterative, show the residual if one was computed
            if self.residual != 0:
                status += f", residual={self.residual:.3g}"
        else:
            status += (
                f", iterations={self.iterations}, searches={self.searches},"
                f" residual={self.residual:.3g}"
            )
            if not self.success:
                # reason comes before the counts for a failure
                status = (
                    f"success=False, reason={self.reason},"
                    f" iterations={self.iterations}, searches={self.searches},"
                    f" residual={self.residual:.3g}"
                )

        if self.q is not None and self.q.ndim == 2 and len(self) > 1:
            return f"IKSolution: {len(self)} poses, {status}\nq={self._q_str()}"
        return f"IKSolution: q={self._q_str()}, {status}"


class IKSolver(ABC):
    r"""
    An abstract super class for numerical inverse kinematics (IK)

    This class provides basic functionality to perform numerical IK. Superclasses
    can inherit this class and implement the ``solve`` method and redefine any other
    methods necessary.

    :param name: The name of the IK algorithm
    :param ilimit: How many iterations are allowed within a search before a new search
        is started
    :param slimit: How many searches are allowed before being deemed unsuccessful
    :param tol: Maximum allowed residual error E, where
        :math:`E = \tfrac{1}{2} \vec{e}^\top \mat{W}_e \vec{e}` is a *quadratic* form
        in the 6-vector angle-axis pose error :math:`\vec{e}` (see :meth:`error`).
        Because ``E`` is quadratic, ``tol`` does not bound the linear-scale position/
        orientation error directly — with the default unit weighting, components of
        :math:`\vec{e}` are only guaranteed to be within roughly
        :math:`\sqrt{2 \cdot \text{tol}}` (e.g. `tol=1e-6` guarantees pose error on
        the order of 1e-3, not 1e-6). Pick ``tol`` accordingly if you need a specific
        linear-scale accuracy
    :param mask: A 6 vector which assigns weights to Cartesian degrees-of-freedom
        error priority
    :param joint_limits: Reject solutions with joint limit violations
    :param seed: A seed for the private RNG used to generate random joint coordinate
        vectors
    :param verbose: If True, print the progress of each search: the error and joint
        coordinates at each iteration, and why a converged solution was rejected

    .. seealso::

        :class:`IK_NR` Implements this class using the Newton-Raphson method

        :class:`IK_GN` Implements this class using the Gauss-Newton method

        :class:`IK_LM` Implements this class using the Levenberg-Marquardt method

        :class:`IK_QP` Implements this class using a quadratic programming approach

    .. versionchanged:: 1.0.3
        Added the abstract super class IKSolver

    """

    def __init__(
        self,
        name: str = "IK Solver",
        ilimit: int = 30,
        slimit: int = 100,
        tol: float = 1e-6,
        mask: ArrayLike | None = None,
        joint_limits: bool = True,
        seed: int | None = None,
        verbose: bool = False,
    ) -> None:
        # Solver parameters
        self.name = name
        self.verbose = verbose
        self.slimit = slimit
        self.ilimit = ilimit
        self.tol = tol

        # Random number generator
        self._private_random = np.random.default_rng(seed=seed)

        mask = check_mask(mask)

        if mask is None:
            mask = np.ones(6)

        self.We = np.diag(mask)
        self.joint_limits = joint_limits

    def solve(
        self,
        ets: ETS,
        Tep: SE3 | ArrayLike,
        q0: ArrayLike | None = None,
    ) -> IKSolution:
        """
        Solves the IK problem

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q0: The initial joint coordinates, a vector (n,), or a matrix (m, n)
            whose rows are the starting points of the first m searches (any
            further searches start from random valid coordinates)
        :returns: An IKSolution containing joint coordinates ``q``, ``success`` flag,
            ``iterations``, ``searches``, ``residual`` error value, and ``reason``
            string if applicable
        :rtype: IKSolution

        This method will attempt to solve the IK problem and obtain joint coordinates
        which result the the end-effector pose ``Tep``.

        If ``Tep`` is an :class:`SE3` containing more than one pose, or an array with
        shape (N, 4, 4), it is treated as a trajectory of N poses.  Each pose is
        solved independently, using the same initial coordinates ``q0`` (and the same
        random restarts) for every pose, so consecutive solutions are not guaranteed
        to lie on the same IK branch.  The returned :class:`IKSolution` has:

        - ``q`` with shape (N, n), one row per pose
        - ``success`` True only if *every* pose was solved
        - ``iterations`` and ``searches`` summed over all poses
        - ``residual`` the *maximum* residual over all poses, the worst case
        - ``reason`` the reason given by the last pose that failed, if any

        .. versionchanged:: 1.5.0
            For a trajectory, ``residual`` is now the maximum over the poses,
            previously it was the minimum, which hid poses that were solved badly.

        .. versionchanged:: 1.6.0
            ``q0`` and the returned ``q`` are in the joint order that
            :meth:`ETS.eval` reads.  When the joint numbers are a permutation of
            ``0..n-1`` that is joint-number order; the solution used to be in order
            along the chain, so it did not reproduce the pose.  A sub-chain whose joint
            numbers are not ``0..n-1`` is unchanged and uses order along the chain.
        """
        # Get the largest jindex in the ETS. If this is greater than ETS.n
        # then we need to pad the q vector with zeros
        max_jindex: int = 0

        for j in ets.joints():
            if j.jindex is not None and j.jindex > max_jindex:
                max_jindex = j.jindex

        q0_method = np.zeros((self.slimit, max_jindex + 1))

        if q0 is None:
            q0_method[:, ets.jindices] = self._random_q(ets, self.slimit)

        q0a = check_q0(q0, ets.n, self.slimit)

        if q0a is not None and q0a.ndim == 1:
            q0_method[:, ets.jindices] = self._random_q(ets, self.slimit)

            q0_method[0, self._user_order(ets)] = q0a

        if q0a is not None and q0a.ndim == 2:
            q0_method[:, ets.jindices] = self._random_q(ets, self.slimit)

            q0_method[: q0a.shape[0], self._user_order(ets)] = q0a

        q0 = q0_method

        traj = False

        methTep: NDArray

        if isinstance(Tep, SE3):
            if len(Tep) > 1:
                traj = True
                methTep = np.empty((len(Tep), 4, 4))

                for i, T in enumerate(Tep):
                    methTep[i] = T.A
            else:
                methTep = cast(NDArray, Tep.A)
        elif np.ndim(Tep) == 3:
            traj = True
            methTep = np.asarray(Tep)
        elif np.shape(Tep) != (4, 4):
            raise ValueError("Tep must be an SE3, a 4x4 array or an (N, 4, 4) array")
        else:
            methTep = np.asarray(Tep)

        if traj:
            q = np.empty((methTep.shape[0], ets.n))
            success = True
            interations = 0
            searches = 0
            residual = 0.0
            reason = ""

            for i, T in enumerate(methTep):
                if self.verbose:
                    print(f"Pose {i + 1} of {len(methTep)}")
                sol = self._solve(ets, T, q0)
                q[i] = sol.q
                if not sol.success:
                    success = False
                    reason = sol.reason
                interations += sol.iterations
                searches += sol.searches

                if sol.residual > residual:
                    residual = sol.residual

            return IKSolution(
                q=q,
                success=success,
                iterations=interations,
                searches=searches,
                residual=residual,
                reason=reason,
            )

        else:
            sol = self._solve(ets, methTep, q0)

        return sol

    @staticmethod
    def _user_order(ets: ETS) -> NDArray:
        """
        Where the joint values that the user gives and receives sit in the solver's vector

        The solver keeps one value per joint number, but updates and limits them in
        order along the chain.  The user's ``q0`` and the returned ``q`` are in the
        order that :meth:`ETS.eval` reads a length-n vector: joint-number order if the
        joint numbers are a permutation of ``0..n-1``, else (a sub-chain such as
        ``7..13``) order along the chain.
        """
        jindices = np.asarray(ets.jindices)
        if np.array_equal(np.sort(jindices), np.arange(ets.n)):
            return np.arange(ets.n)
        return jindices

    def _solve(self, ets: ETS, Tep: NDArray, q0: NDArray) -> IKSolution:
        # Iteration count
        i = 0
        total_i = 0

        # Error flags
        found_with_limits = False
        linalg_error = 0
        diverged = 0

        # Initialise variables
        E = np.inf
        q = q0[0]

        for search in range(self.slimit):
            q = q0[search].copy()
            if self.verbose:
                print(f"Search {search + 1}")
            i = 0

            # Check the initial configuration before attempting an update.
            # An exact or already-converged q0 must not enter a solver step,
            # which can be singular even though the requested pose is solved.
            _, E = self.error(ets.eval(q), Tep)

            while True:
                if self.verbose:
                    self._log("Iteration", E, f"q={self._fmt_q(q[ets.jindices])}", i)

                # Check convergence for the current q before another update.
                if E < self.tol:
                    self._normalise_q(ets, q)

                    # Check if we have violated joint limits
                    jl_valid = self._check_jl(ets, q[ets.jindices])

                    if not jl_valid and self.joint_limits:
                        if self.verbose:
                            self._log(
                                "Converged",
                                E,
                                "rejected: "
                                + self._limit_violations(ets, q[ets.jindices]),
                            )
                        # Abandon search and try again
                        found_with_limits = True
                        break
                    else:
                        if self.verbose:
                            self._log("Converged", E, "accepted")
                        return IKSolution(
                            q=q[self._user_order(ets)],
                            success=True,
                            iterations=total_i + i,
                            searches=search + 1,
                            residual=E,
                            reason="Success",
                        )

                if i >= self.ilimit:
                    if self.verbose:
                        self._log("Abandoned", E, "iteration limit reached")
                    break

                i += 1

                # Attempt a step. step() reports E for the updated q.
                try:
                    E, q[ets.jindices] = self.step(ets, Tep, q)

                except np.linalg.LinAlgError:
                    # Abandon search and try again
                    linalg_error += 1
                    if self.verbose:
                        self._log("Abandoned", E, "numpy.linalg.LinAlgError")
                    break

                except ValueError:
                    # step() updates q in place, so q shows what went wrong. If
                    # it is no longer finite the search has diverged, and the
                    # pure-Python fkine raises where the compiled one returns
                    # NaN. Anything else is a genuine error.
                    if np.all(np.isfinite(q[ets.jindices])):
                        raise
                    E = np.inf

                if not np.isfinite(E):
                    # Abandon search and try again, there is no way back from NaN
                    diverged += 1
                    if self.verbose:
                        self._log("Abandoned", E, "search diverged")
                    break

            total_i += i

        # If we make it here, then we have failed
        reason = "iteration and search limit reached"

        if linalg_error:
            reason += f", {linalg_error} numpy.LinAlgError encountered"

        if diverged:
            reason += f", {diverged} searches diverged"

        if found_with_limits:
            reason += ", solution found but violates joint limits"

        return IKSolution(
            q=q[self._user_order(ets)],
            success=False,
            iterations=total_i,
            searches=self.slimit,
            residual=E,
            reason=reason,
        )

    def error(self, Te: NDArray, Tep: NDArray) -> tuple[NDArray, float]:
        r"""
        Calculates the error between Te and Tep

        :param Te: The current end-effector pose
        :param Tep: The desired end-effector pose
        :returns: Tuple of ``(e, E)`` where ``e`` is the angle-axis error (6 vector)
            and ``E`` is the quadratic error weighted by We
        :rtype: tuple[numpy.ndarray, float]

        Calculates the angle-axis error between current end-effector pose Te and
        the desired end-effector pose Tep. Also calculates the quadratic error E
        which is weighted by the diagonal matrix We.

        .. math::

            E = \frac{1}{2} \vec{e}^{\top} \mat{W}_e \vec{e}

        where :math:`\vec{e} \in \mathbb{R}^6` is the angle-axis error.
        """
        e = rtb.angle_axis(Te, Tep)
        E = float(0.5 * e @ self.We @ e)

        return e, E

    @abstractmethod
    def step(self, ets: ETS, Tep: NDArray, q: NDArray) -> tuple[float, NDArray]:
        """
        Abstract step method

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q: The current joint coordinate vector
        :raises numpy.linalg.LinAlgError: If a step is impossible due to a linear algebra error
        :returns: Tuple of ``(E, q)`` where ``E`` is the new error value and ``q`` is
            the new joint coordinate vector
        :rtype: tuple[float, numpy.ndarray]

        Superclasses will implement this method to perform a step of the
        implemented IK algorithm.
        """
        pass  # pragma: nocover

    def _random_q(self, ets: ETS, i: int = 1) -> NDArray:
        """
        Generate a random valid joint configuration using a private RNG

        :param ets: The ETS representing the manipulators kinematics
        :param i: number of configurations to generate
        :returns: An ``i x n`` ndarray of random valid joint configurations, where n
            is the number of joints in the ``ets``
        :rtype: numpy.ndarray
        :raises ValueError: a joint's qlim is not finite (e.g. ``inf``/``-inf``
            or ``NaN``, typically from a bad value in a robot model's own
            joint-limit data)

        Generates a random q vector within the joint limits defined by ``ets.qlim``.
        """

        qlim = ets.qlim

        if not np.all(np.isfinite(qlim)):
            bad = np.flatnonzero(~np.all(np.isfinite(qlim), axis=0))
            raise ValueError(
                f"Joint limit(s) for joint index(es) {bad.tolist()} are not "
                f"finite (qlim={qlim[:, bad].tolist()}) -- can't generate a "
                "random configuration within an infinite/undefined range."
            )

        if i == 1:
            q = np.zeros((1, ets.n))

            for i in range(ets.n):
                q[0, i] = self._private_random.uniform(qlim[0, i], qlim[1, i])

        else:
            q = np.zeros((i, ets.n))

            for j in range(i):
                for i in range(ets.n):
                    q[j, i] = self._private_random.uniform(qlim[0, i], qlim[1, i])

        return q

    def _normalise_q(self, ets: ETS, q: NDArray) -> None:
        """
        Choose equivalent revolute coordinates without changing prismatic joints.

        :param ets: The ETS defining the joint types and limits
        :param q: Joint coordinates, indexed by joint jindex, modified in place
        :returns: None

        A thin wrapper which maps the jindex-indexed ``q`` onto the joints of the
        ETS and applies :func:`normalise_q`.
        """
        joints = ets.joints()
        jindex = cast(list[int], [joint.jindex for joint in joints])
        revolute = np.array([joint.isrotation for joint in joints])
        q[jindex] = normalise_q(q[jindex], ets.qlim, revolute)

    def _check_jl(self, ets: ETS, q: NDArray) -> bool:
        """
        Checks if the joints are within their respective limits

        :param ets: the ETS
        :param q: the current joint coordinate vector
        :returns: True if joints within feasible limits otherwise False
        :rtype: bool

        A thin wrapper around ``within_limits``.
        """
        return within_limits(q[: ets.n], ets.qlim)

    @staticmethod
    def _fmt_q(q: NDArray) -> str:
        """Joint coordinates formatted for verbose output, fixed width fields"""
        return np.array2string(
            np.asarray(q),
            separator=" ",
            formatter={"float_kind": lambda x: f"{x:9.4f}"},
        )

    @staticmethod
    def _log(label: str, E: float, text: str, n: int | None = None) -> None:
        """
        Print one line of verbose output

        :param label: what happened, for example ``Iteration``
        :param E: the error at this point
        :param text: the rest of the line
        :param n: the iteration number, or None

        The columns line up from one line to the next: the label and number are
        in fixed width fields, and so is the error.
        """
        number = "" if n is None else str(n)
        print(f"  {label:<10}{number:>4}  E={E:9.3e}  {text}")

    def _limit_violations(self, ets: ETS, q: NDArray) -> str:
        """
        Describe the joints that are outside their limits, for verbose output

        :param ets: the ETS
        :param q: joint coordinates, shape (n,), after normalisation
        :returns: for example ``q[2]=-3.177 outside [-2.356, 2.356]``, one entry for
            each joint outside its limits, separated by ``;``

        The revolute coordinates have already been shifted by whole turns towards
        their limits, so a violation here is a violation of every equivalent angle.
        """
        lower, upper = ets.qlim
        bad = [
            f"q[{j}]={q[j]:.4g} outside [{lower[j]:.4g}, {upper[j]:.4g}]"
            for j in range(ets.n)
            if not lower[j] <= q[j] <= upper[j]
        ]
        return "; ".join(bad) if bad else "joint limits violated"


def normalise_q(q: ArrayLike, qlim: ArrayLike, revolute: ArrayLike) -> NDArray:
    """
    Choose equivalent revolute joint coordinates, without changing prismatic joints

    :param q: joint coordinates, shape (n,)
    :param qlim: joint limits, shape (2, n), lower limits in the first row
    :param revolute: True for each revolute joint, shape (n,)
    :returns: the normalised joint coordinates, ``q`` is not modified
    :rtype: ndarray(n)

    Coordinates already within their limits are preserved, including revolute
    joints outside the principal interval :math:`[-\\pi, \\pi)`. Otherwise the
    principal angle is preferred, shifted by whole turns towards the limits if
    necessary. If no equivalent angle lies within the limits the coordinate is
    left as the nearest candidate, and a subsequent ``within_limits`` check
    will reject it.

    This is the joint coordinate convention used by the numerical IK solvers.
    """
    q = np.array(q, dtype=float)
    qlim = np.asarray(qlim, dtype=float)
    revolute = np.asarray(revolute, dtype=bool)

    for i in range(len(q)):
        lower, upper = qlim[:, i]
        if not revolute[i] or lower <= q[i] <= upper:
            continue

        # Avoid rounding a principal angle across a nearby joint limit.
        angle = q[i]
        if not -np.pi <= angle < np.pi:
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
        if angle < lower:
            angle += 2 * np.pi * np.ceil((lower - angle) / (2 * np.pi))
        elif angle > upper:
            angle -= 2 * np.pi * np.ceil((angle - upper) / (2 * np.pi))
        if not lower <= angle <= upper:
            # Argument reduction can round a limit plus whole turns just
            # outside the closed interval. Accept that endpoint only when
            # it reconstructs the original coordinate exactly, without an
            # epsilon that could admit an unrelated out-of-limit angle.
            for bound in (lower, upper):
                turns = np.rint((q[i] - bound) / (2 * np.pi))
                if turns != 0 and bound + turns * (2 * np.pi) == q[i]:
                    angle = bound
                    break
        q[i] = angle

    return q


def within_limits(q: ArrayLike, qlim: ArrayLike) -> bool:
    """
    Test whether joint coordinates are within their limits

    :param q: joint coordinates, shape (n,)
    :param qlim: joint limits, shape (2, n), lower limits in the first row
    :returns: True if every joint is within its limits (inclusive)
    """
    q = np.asarray(q, dtype=float)
    qlim = np.asarray(qlim, dtype=float)
    return not bool(np.any((q < qlim[0]) | (q > qlim[1])))


def _null_Σ(ets: ETS, q: NDArray, ps: float, pi: ArrayLike | float) -> Any:
    """
    Formulates a relationship between joint limits and the joint velocity.
    When this is projected into the null-space of the differential kinematics
    to attempt to avoid exceeding joint limits

    :param q: The joint coordinates of the robot
    :param ps: The minimum angle/distance (in radians or metres) in which the joint is
        allowed to approach to its limit
    :param pi: The influence angle/distance (in radians or metres) in which the velocity
        damper becomes active

    :return: Σ
    """

    if isinstance(pi, float) or isinstance(pi, int):
        pi = pi * np.ones(ets.n)

    # Add cost to going in the direction of joint limits, if they are within
    # the influence distance
    Σ = np.zeros((ets.n, 1))

    for i in range(ets.n):
        qi = q[i]
        ql0 = ets.qlim[0, i]
        ql1 = ets.qlim[1, i]

        if qi - ql0 <= pi[i]:
            Σ[i, 0] = -np.power(((qi - ql0) - pi[i]), 2) / np.power((ps - pi[i]), 2)
        if ql1 - qi <= pi[i]:
            Σ[i, 0] = np.power(((ql1 - qi) - pi[i]), 2) / np.power((ps - pi[i]), 2)

    return -Σ


def _calc_qnull(
    ets: ETS,
    q: NDArray,
    J: NDArray,
    λΣ: float,
    λm: float,
    ps: float,
    pi: ArrayLike | float,
) -> Any:
    """
    Calculates the desired null-space motion according to the gains λΣ and λm.
    This is a helper method that is used within the ``step`` method of an IK solver

    :return: qnull - the desired null-space motion
    """

    qnull_grad = np.zeros(ets.n)
    qnull = np.zeros(ets.n)

    # Add the joint limit avoidance if the gain is above 0
    if λΣ > 0:
        Σ = _null_Σ(ets, q, ps, pi)
        qnull_grad += (1.0 / λΣ * Σ).flatten()

    # Add the manipulability maximisation if the gain is above 0
    if λm > 0:
        Jm = ets.jacobm(q)
        qnull_grad += (1.0 / λm * Jm).flatten()

    # Calculate the null-space motion
    if λΣ > 0 or λm > 0:
        null_space = np.eye(ets.n) - np.linalg.pinv(J) @ J
        qnull = null_space @ qnull_grad

    return qnull.flatten()


class IK_NR(IKSolver):
    r"""
    Newton-Raphson Numerical Inverse Kinematics Solver

    A class which provides functionality to perform numerical inverse kinematics (IK)
    using the Newton-Raphson method. See ``step`` method for mathematical description.

    .. note::

        When using this class with redundant robots (>6 DoF), ``pinv`` must be set to `True`

    :param name: The name of the IK algorithm
    :param ilimit: How many iterations are allowed within a search before a new search
        is started
    :param slimit: How many searches are allowed before being deemed unsuccessful
    :param tol: Maximum allowed residual error E, where
        :math:`E = \tfrac{1}{2} \vec{e}^\top \mat{W}_e \vec{e}` is a *quadratic* form
        in the 6-vector angle-axis pose error :math:`\vec{e}` (see :meth:`error`).
        Because ``E`` is quadratic, ``tol`` does not bound the linear-scale position/
        orientation error directly — with the default unit weighting, components of
        :math:`\vec{e}` are only guaranteed to be within roughly
        :math:`\sqrt{2 \cdot \text{tol}}` (e.g. `tol=1e-6` guarantees pose error on
        the order of 1e-3, not 1e-6). Pick ``tol`` accordingly if you need a specific
        linear-scale accuracy
    :param mask: A 6 vector which assigns weights to Cartesian degrees-of-freedom
        error priority
    :param joint_limits: Reject solutions with joint limit violations
    :param seed: A seed for the private RNG used to generate random joint coordinate
        vectors
    :param verbose: If True, print the progress of each search: the error and joint
        coordinates at each iteration, and why a converged solution was rejected
    :param pinv: If True, will use the pseudoinverse in the ``step`` method instead of
        the normal inverse
    :param kq: The gain for joint limit avoidance. Setting to 0.0 will remove this
        completely from the solution
    :param km: The gain for maximisation. Setting to 0.0 will remove this completely
        from the solution
    :param ps: The minimum angle/distance (in radians or metres) in which the joint is
        allowed to approach to its limit
    :param pi: The influence angle/distance (in radians or metres) in null space motion
        becomes active

    Example::

        The following example gets the ``ets`` of a ``panda`` robot object, instantiates
        the IK_NR solver class using default parameters, makes a goal pose ``Tep``,
        and then solves for the joint coordinates which result in the pose ``Tep``
        using the ``solve`` method.

    .. runblock:: pycon
    >>> import roboticstoolbox as rtb
    >>> panda = rtb.models.Panda().ets()
    >>> solver = rtb.IK_NR(pinv=True)
    >>> Tep = panda.fkine([0, -0.3, 0, -2.2, 0, 2, 0.7854])
    >>> solver.solve(panda, Tep)

    .. rubric:: Notes

    When using the NR method, the initial joint coordinates :math:`q_0`, should correspond
    to a non-singular manipulator pose, since it uses the manipulator Jacobian. When the
    the problem is solvable, it converges very quickly. However, this method frequently
    fails to converge on the goal.

    This class supports null-space motion to assist with maximising manipulability and
    avoiding joint limits. These are enabled by setting kq and km to non-zero values.

    .. rubric:: References

    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
      Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).
    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part II:
      Acceleration and Advanced Applications." arXiv preprint arXiv:2207.01794 (2022).

    .. seealso::

        :class:`IKSolver` An abstract super class for numerical IK solvers

        :class:`IK_GN` Implements the IKSolver class using the Gauss-Newton method

        :class:`IK_LM` Implements the IKSolver class using the Levenberg-Marquardt method

        :class:`IK_QP` Implements the IKSolver class using a quadratic programming approach

    .. versionchanged:: 1.0.3
        Added the Newton-Raphson IK solver class

    """

    def __init__(
        self,
        name: str = "IK Solver",
        ilimit: int = 30,
        slimit: int = 100,
        tol: float = 1e-6,
        mask: ArrayLike | None = None,
        joint_limits: bool = True,
        seed: int | None = None,
        pinv: bool = False,
        kq: float = 0.0,
        km: float = 0.0,
        ps: float = 0.0,
        pi: ArrayLike | float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            ilimit=ilimit,
            slimit=slimit,
            tol=tol,
            mask=mask,
            joint_limits=joint_limits,
            seed=seed,
            **kwargs,
        )

        self.pinv = pinv
        self.kq = kq
        self.km = km
        self.ps = ps
        self.pi = pi

        self.name = f"NR (pinv={pinv})"

        if self.kq > 0.0:
            self.name += " Σ"

        if self.km > 0.0:
            self.name += " Jm"

    def step(self, ets: ETS, Tep: NDArray, q: NDArray) -> tuple[float, NDArray]:
        r"""
        Performs a single iteration of the Newton-Raphson optimisation method

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q: The current joint coordinate vector
        :raises numpy.linalg.LinAlgError: If a step is impossible due to a linear algebra error
        :returns: Tuple of ``(E, q)`` where ``E`` is the new error value and ``q`` is
            the new joint coordinate vector
        :rtype: tuple[float, numpy.ndarray]

        .. math::

            \vec{q}_{k+1} = \vec{q}_k + {^0\mat{J}(\vec{q}_k)}^{-1} \vec{e}_k

        """

        Te = ets.eval(q)
        e, E = self.error(Te, Tep)

        J = ets.jacob0(q)

        # Null-space motion
        qnull = _calc_qnull(
            ets=ets, q=q, J=J, λΣ=self.kq, λm=self.km, ps=self.ps, pi=self.pi
        )

        if self.pinv:
            q[ets.jindices] += np.linalg.pinv(J) @ e + qnull
        else:
            q[ets.jindices] += np.linalg.inv(J) @ e + qnull

        _, E = self.error(ets.eval(q), Tep)
        return E, q[ets.jindices]


class IK_LM(IKSolver):
    r"""
    Levenberg-Marquardt Numerical Inverse Kinematics Solver

    A class which provides functionality to perform numerical inverse kinematics (IK)
    using the Levenberg-Marquardt method. See ``step`` method for mathematical description.

    :param name: The name of the IK algorithm
    :param ilimit: How many iterations are allowed within a search before a new search
        is started
    :param slimit: How many searches are allowed before being deemed unsuccessful
    :param tol: Maximum allowed residual error E, where
        :math:`E = \tfrac{1}{2} \vec{e}^\top \mat{W}_e \vec{e}` is a *quadratic* form
        in the 6-vector angle-axis pose error :math:`\vec{e}` (see :meth:`error`).
        Because ``E`` is quadratic, ``tol`` does not bound the linear-scale position/
        orientation error directly — with the default unit weighting, components of
        :math:`\vec{e}` are only guaranteed to be within roughly
        :math:`\sqrt{2 \cdot \text{tol}}` (e.g. `tol=1e-6` guarantees pose error on
        the order of 1e-3, not 1e-6). Pick ``tol`` accordingly if you need a specific
        linear-scale accuracy
    :param mask: A 6 vector which assigns weights to Cartesian degrees-of-freedom
        error priority
    :param joint_limits: Reject solutions with joint limit violations
    :param seed: A seed for the private RNG used to generate random joint coordinate
        vectors
    :param verbose: If True, print the progress of each search: the error and joint
        coordinates at each iteration, and why a converged solution was rejected
    :param k: Sets the gain value for the damping matrix Wn in the ``step`` method. See
        notes
    :param method: One of "chan", "sugihara" or "wampler". Defines which method is used
        to calculate the damping matrix Wn in the ``step`` method
    :param kq: The gain for joint limit avoidance. Setting to 0.0 will remove this
        completely from the solution
    :param km: The gain for maximisation. Setting to 0.0 will remove this completely
        from the solution
    :param ps: The minimum angle/distance (in radians or metres) in which the joint is
        allowed to approach to its limit
    :param pi: The influence angle/distance (in radians or metres) in null space motion
        becomes active

    Example::

        The following example gets the ``ets`` of a ``panda`` robot object, instantiates
        the IK_LM solver class using default parameters, makes a goal pose ``Tep``,
        and then solves for the joint coordinates which result in the pose ``Tep``
        using the ``solve`` method.

    .. runblock:: pycon
    >>> import roboticstoolbox as rtb
    >>> panda = rtb.models.Panda().ets()
    >>> solver = rtb.IK_LM()
    >>> Tep = panda.fkine([0, -0.3, 0, -2.2, 0, 2, 0.7854])
    >>> solver.solve(panda, Tep)

    .. rubric:: Notes

    The value for the ``k`` kwarg will depend on the ``method`` chosen and the arm you are
    using. Use the following as a rough guide ``chan, k = 1.0 - 0.01``,
    ``wampler, k = 0.01 - 0.0001``, and ``sugihara, k = 0.1 - 0.0001``

    When using the this method, the initial joint coordinates :math:`q_0`, should correspond
    to a non-singular manipulator pose, since it uses the manipulator Jacobian.

    This class supports null-space motion to assist with maximising manipulability and
    avoiding joint limits. These are enabled by setting kq and km to non-zero values.

    .. rubric:: References

    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
      Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).
    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part II:
      Acceleration and Advanced Applications." arXiv preprint arXiv:2207.01794 (2022).

    .. seealso::

        :class:`IKSolver` An abstract super class for numerical IK solvers

        :class:`IK_NR` Implements the IKSolver class using the Newton-Raphson method

        :class:`IK_GN` Implements the IKSolver class using the Gauss-Newton method

        :class:`IK_QP` Implements the IKSolver class using a quadratic programming approach

    .. versionchanged:: 1.0.3
        Added the Levenberg-Marquardt IK solver class

    """

    def __init__(
        self,
        name: str = "IK Solver",
        ilimit: int = 30,
        slimit: int = 100,
        tol: float = 1e-6,
        mask: ArrayLike | None = None,
        joint_limits: bool = True,
        seed: int | None = None,
        k: float = 1.0,
        method: str = "chan",
        kq: float = 0.0,
        km: float = 0.0,
        ps: float = 0.0,
        pi: ArrayLike | float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            ilimit=ilimit,
            slimit=slimit,
            tol=tol,
            mask=mask,
            joint_limits=joint_limits,
            seed=seed,
            **kwargs,
        )

        if method.lower().startswith("sugi"):
            self.method = 1
            method_name = "Sugihara"
        elif method.lower().startswith("wamp"):
            self.method = 2
            method_name = "Wampler"
        else:
            self.method = 0
            method_name = "Chan"

        self.k = k
        self.kq = kq
        self.km = km
        self.ps = ps
        self.pi = pi

        self.name = f"LM ({method_name} λ={k})"

        if self.kq > 0.0:
            self.name += " Σ"

        if self.km > 0.0:
            self.name += " Jm"

    def step(self, ets: ETS, Tep: NDArray, q: NDArray) -> Any:
        r"""
        Performs a single iteration of the Levenberg-Marquardt optimisation

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q: The current joint coordinate vector
        :raises numpy.linalg.LinAlgError: If a step is impossible due to a linear algebra error
        :returns: Tuple of ``(E, q)`` where ``E`` is the new error value and ``q`` is
            the new joint coordinate vector
        :rtype: tuple[float, numpy.ndarray]

        The operation is defined by the choice of ``method`` when instantiating the class.

        The next step is defined as

        .. math::
            \vec{q}_{k+1}
            &=
            \vec{q}_k +
            \left(
                \mat{A}_k
            \right)^{-1}
            \bf{g}_k \\
            %
            \mat{A}_k
            &=
            {\mat{J}(\vec{q}_k)}^\top
            \mat{W}_e \
            {\mat{J}(\vec{q}_k)}
            +
            \mat{W}_n

        where :math:`\mat{W}_n = \text{diag}(\vec{w_n})(\vec{w_n} \in \mathbb{R}^n_{>0})` is a
        diagonal damping matrix. The damping matrix ensures that :math:`\mat{A}_k` is
        non-singular and positive definite. The performance of the LM method largely depends
        on the choice of :math:`\mat{W}_n`.

        **Chan's Method**

        Chan proposed

        .. math::
            \mat{W}_n
            =
            λ E_k \mat{1}_n

        where λ is a constant which reportedly does not have much influence on performance.
        Use the kwarg ``k`` to adjust the weighting term λ.

        **Sugihara's Method**

        Sugihara proposed

        .. math::
            \mat{W}_n
            =
            E_k \mat{1}_n + \text{diag}(\hat{\vec{w}}_n)

        where :math:`\hat{\vec{w}}_n \in \mathbb{R}^n`, :math:`\hat{w}_{n_i} = l^2 \sim 0.01 l^2`,
        and :math:`l` is the length of a typical link within the manipulator. We provide the
        variable ``k`` as a kwarg to adjust the value of :math:`w_n`.

        **Wampler's Method**

        Wampler proposed :math:`\vec{w_n}` to be a constant. This is set through the ``k`` kwarg.
        """

        Te = ets.eval(q)
        e, E = self.error(Te, Tep)

        if self.method == 1:
            # Sugihara's method
            Wn = E * np.eye(ets.n) + self.k * np.eye(ets.n)
        elif self.method == 2:
            # Wampler's method
            Wn = self.k * np.eye(ets.n)
        else:
            # Chan's method
            Wn = self.k * E * np.eye(ets.n)

        J = ets.jacob0(q)
        g = J.T @ self.We @ e

        # Null-space motion
        qnull = _calc_qnull(
            ets=ets, q=q, J=J, λΣ=self.kq, λm=self.km, ps=self.ps, pi=self.pi
        )

        q[ets.jindices] += np.linalg.inv(J.T @ self.We @ J + Wn) @ g + qnull

        _, E = self.error(ets.eval(q), Tep)
        return E, q[ets.jindices]


class IK_GN(IKSolver):
    r"""
    Gauss-Newton Numerical Inverse Kinematics Solver

    A class which provides functionality to perform numerical inverse kinematics (IK)
    using the Gauss-Newton method. See ``step`` method for mathematical description.

    .. note::

        When using this class with redundant robots (>6 DoF), ``pinv`` must be set to ``True``

    :param name: The name of the IK algorithm
    :param ilimit: How many iterations are allowed within a search before a new search
        is started
    :param slimit: How many searches are allowed before being deemed unsuccessful
    :param tol: Maximum allowed residual error E, where
        :math:`E = \tfrac{1}{2} \vec{e}^\top \mat{W}_e \vec{e}` is a *quadratic* form
        in the 6-vector angle-axis pose error :math:`\vec{e}` (see :meth:`error`).
        Because ``E`` is quadratic, ``tol`` does not bound the linear-scale position/
        orientation error directly — with the default unit weighting, components of
        :math:`\vec{e}` are only guaranteed to be within roughly
        :math:`\sqrt{2 \cdot \text{tol}}` (e.g. `tol=1e-6` guarantees pose error on
        the order of 1e-3, not 1e-6). Pick ``tol`` accordingly if you need a specific
        linear-scale accuracy
    :param mask: A 6 vector which assigns weights to Cartesian degrees-of-freedom
        error priority
    :param joint_limits: Reject solutions with joint limit violations
    :param seed: A seed for the private RNG used to generate random joint coordinate
        vectors
    :param verbose: If True, print the progress of each search: the error and joint
        coordinates at each iteration, and why a converged solution was rejected
    :param pinv: If True, will use the pseudoinverse in the ``step`` method instead of
        the normal inverse
    :param kq: The gain for joint limit avoidance. Setting to 0.0 will remove this
        completely from the solution
    :param km: The gain for maximisation. Setting to 0.0 will remove this completely
        from the solution
    :param ps: The minimum angle/distance (in radians or metres) in which the joint is
        allowed to approach to its limit
    :param pi: The influence angle/distance (in radians or metres) in null space motion
        becomes active

    Example::

        The following example gets the ``ets`` of a ``panda`` robot object, instantiates
        the `IK_GN` solver class using default parameters, makes a goal pose ``Tep``,
        and then solves for the joint coordinates which result in the pose ``Tep``
        using the ``solve`` method.

    .. runblock:: pycon
    >>> import roboticstoolbox as rtb
    >>> panda = rtb.models.Panda().ets()
    >>> solver = rtb.IK_GN(pinv=True)
    >>> Tep = panda.fkine([0, -0.3, 0, -2.2, 0, 2, 0.7854])
    >>> solver.solve(panda, Tep)

    .. rubric:: Notes

    When using the this method, the initial joint coordinates :math:`q_0`, should correspond
    to a non-singular manipulator pose, since it uses the manipulator Jacobian. When the
    the problem is solvable, it converges very quickly.

    This class supports null-space motion to assist with maximising manipulability and
    avoiding joint limits. These are enabled by setting kq and km to non-zero values.

    .. rubric:: References

    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part I:
      Kinematics, Velocity, and Applications." arXiv preprint arXiv:2207.01796 (2022).
    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part II:
      Acceleration and Advanced Applications." arXiv preprint arXiv:2207.01794 (2022).

    .. seealso::

        :class:`IKSolver` An abstract super class for numerical IK solvers

        :class:`IK_NR` Implements IKSolver using the Newton-Raphson method

        :class:`IK_LM` Implements IKSolver using the Levenberg-Marquardt method

        :class:`IK_QP` Implements IKSolver using a quadratic programming approach

    .. versionchanged:: 1.0.3
        Added the Gauss-Newton IK solver class

    """

    def __init__(
        self,
        name: str = "IK Solver",
        ilimit: int = 30,
        slimit: int = 100,
        tol: float = 1e-6,
        mask: ArrayLike | None = None,
        joint_limits: bool = True,
        seed: int | None = None,
        pinv: bool = False,
        kq: float = 0.0,
        km: float = 0.0,
        ps: float = 0.0,
        pi: ArrayLike | float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            ilimit=ilimit,
            slimit=slimit,
            tol=tol,
            mask=mask,
            joint_limits=joint_limits,
            seed=seed,
            **kwargs,
        )

        self.pinv = pinv
        self.kq = kq
        self.km = km
        self.ps = ps
        self.pi = pi

        self.name = f"GN (pinv={pinv})"

        if self.kq > 0.0:
            self.name += " Σ"

        if self.km > 0.0:
            self.name += " Jm"

    def step(self, ets: ETS, Tep: NDArray, q: NDArray) -> tuple[float, NDArray]:
        r"""
        Performs a single iteration of the Gauss-Newton optimisation method

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q: The current joint coordinate vector
        :raises numpy.linalg.LinAlgError: If a step is impossible due to a linear algebra error
        :returns: Tuple of ``(E, q)`` where ``E`` is the new error value and ``q`` is
            the new joint coordinate vector
        :rtype: tuple[float, numpy.ndarray]

        The next step is defined as

        .. math::

            \vec{q}_{k+1} &= \vec{q}_k +
            \left(
            {\mat{J}(\vec{q}_k)}^\top
            \mat{W}_e \
            {\mat{J}(\vec{q}_k)}
            \right)^{-1}
            \bf{g}_k \\
            \bf{g}_k &=
            {\mat{J}(\vec{q}_k)}^\top
            \mat{W}_e
            \vec{e}_k

        where :math:`\mat{J} = {^0\mat{J}}` is the base-frame manipulator Jacobian. If
        :math:`\mat{J}(\vec{q}_k)` is non-singular, and :math:`\mat{W}_e = \mat{1}_n`, then
        the above provides the pseudoinverse solution. However, if :math:`\mat{J}(\vec{q}_k)`
        is singular, the above can not be computed and the GN solution is infeasible.

        If ``pinv`` is True the step is the minimum-norm solution of the same weighted
        least-squares problem, which also exists when the matrix above is singular. If
        ``pinv`` is False :math:`\mat{J}(\vec{q}_k)` must be square, the weights cancel
        and the step is :math:`{\mat{J}(\vec{q}_k)}^{-1} \vec{e}_k`.

        .. versionchanged:: 1.7.0
            With ``pinv=True`` the step is weighted by :math:`\mat{W}_e` (the ``mask``),
            it was the unweighted pseudoinverse solution.
        """

        Te = ets.eval(q)
        e, E = self.error(Te, Tep)

        J = ets.jacob0(q)

        # Null-space motion
        qnull = _calc_qnull(
            ets=ets, q=q, J=J, λΣ=self.kq, λm=self.km, ps=self.ps, pi=self.pi
        )

        if self.pinv:
            # The weighted least-squares step.  With S = sqrt(We), pinv(S J) S e is
            # the solution of the normal equations (J^T We J) dq = J^T We e, without
            # squaring the condition number of J
            S = np.sqrt(self.We)
            q[ets.jindices] += np.linalg.pinv(S @ J) @ S @ e + qnull
        else:
            # J is square, so for non-zero weights We cancels:
            # inv(J^T We J) J^T We = inv(J)
            q[ets.jindices] += np.linalg.inv(J) @ e + qnull

        _, E = self.error(ets.eval(q), Tep)
        return E, q[ets.jindices]


class IK_QP(IKSolver):
    r"""
    Quadratic Programming Numerical Inverse Kinematics Solver

    A class which provides functionality to perform numerical inverse kinematics (IK)
    using a quadratic programming approach. See ``step`` method for mathematical
    description.

    .. note::

        This needs the packages ``qpsolvers`` and ``quadprog``, which are not
        installed with the Toolbox by default.  Install them with the ``qp`` extra:
        ``pip install roboticstoolbox-python[qp]``.

    :param name: The name of the IK algorithm
    :param ilimit: How many iterations are allowed within a search before a new search
        is started
    :param slimit: How many searches are allowed before being deemed unsuccessful
    :param tol: Maximum allowed residual error E, where
        :math:`E = \tfrac{1}{2} \vec{e}^\top \mat{W}_e \vec{e}` is a *quadratic* form
        in the 6-vector angle-axis pose error :math:`\vec{e}` (see :meth:`error`).
        Because ``E`` is quadratic, ``tol`` does not bound the linear-scale position/
        orientation error directly — with the default unit weighting, components of
        :math:`\vec{e}` are only guaranteed to be within roughly
        :math:`\sqrt{2 \cdot \text{tol}}` (e.g. `tol=1e-6` guarantees pose error on
        the order of 1e-3, not 1e-6). Pick ``tol`` accordingly if you need a specific
        linear-scale accuracy
    :param mask: A 6 vector which assigns weights to Cartesian degrees-of-freedom
        error priority
    :param joint_limits: Reject solutions with joint limit violations
    :param seed: A seed for the private RNG used to generate random joint coordinate
        vectors
    :param verbose: If True, print the progress of each search: the error and joint
        coordinates at each iteration, and why a converged solution was rejected
    :param kj: A gain for joint velocity norm minimisation
    :param ks: A gain which adjusts the cost of slack (intentional error)
    :param kq: The gain for joint limit avoidance. Setting to 0.0 will remove this
        completely from the solution
    :param km: The gain for maximisation. Setting to 0.0 will remove this completely
        from the solution
    :param ps: The minimum angle/distance (in radians or metres) in which the joint is
        allowed to approach to its limit
    :param pi: The influence angle/distance (in radians or metres) in null space motion
        becomes active
    :raises ImportError: If the package ``qpsolvers`` is not installed, see the note above

    Example::

        The following example gets the ``ets`` of a ``panda`` robot object, instantiates
        the `IK_QP` solver class using default parameters, makes a goal pose ``Tep``,
        and then solves for the joint coordinates which result in the pose ``Tep``
        using the ``solve`` method.

    .. runblock:: pycon
    >>> import roboticstoolbox as rtb
    >>> panda = rtb.models.Panda().ets()
    >>> solver = rtb.IK_QP()
    >>> Tep = panda.fkine([0, -0.3, 0, -2.2, 0, 2, 0.7854])
    >>> solver.solve(panda, Tep)

    .. rubric:: Notes

    When using the this method, the initial joint coordinates :math:`q_0`, should correspond
    to a non-singular manipulator pose, since it uses the manipulator Jacobian. When the
    the problem is solvable, it converges very quickly.

    .. rubric:: References

    - J. Haviland, and P. Corke. "Manipulator Differential Kinematics Part II:
      Acceleration and Advanced Applications." arXiv preprint arXiv:2207.01794 (2022).

    .. seealso::

        :class:`IKSolver` An abstract super class for numerical IK solvers

        :class:`IK_NR` Implements IKSolver class using the Newton-Raphson method

        :class:`IK_GN` Implements IKSolver class using the Gauss-Newton method

        :class:`IK_LM` Implements IKSolver class using the Levenberg-Marquardt method

    .. versionchanged:: 1.0.3
        Added the Quadratic Programming IK solver class

    """

    def __init__(
        self,
        name: str = "IK Solver",
        ilimit: int = 30,
        slimit: int = 100,
        tol: float = 1e-6,
        mask: ArrayLike | None = None,
        joint_limits: bool = True,
        seed: int | None = None,
        kj: float = 0.01,
        ks: float = 1.0,
        kq: float = 0.0,
        km: float = 0.0,
        ps: float = 0.0,
        pi: ArrayLike | float = 0.3,
        **kwargs: Any,
    ) -> None:
        if not _qp:  # pragma: nocover
            raise ImportError(
                "the packages qpsolvers and quadprog are required for this class. "
                "\nInstall them using 'pip install roboticstoolbox-python[qp]'"
            )

        super().__init__(
            name=name,
            ilimit=ilimit,
            slimit=slimit,
            tol=tol,
            mask=mask,
            joint_limits=joint_limits,
            seed=seed,
            **kwargs,
        )

        self.kj = kj
        self.ks = ks
        self.kq = kq
        self.km = km
        self.ps = ps
        self.pi = pi

        self.name = "QP)"

        if self.kq > 0.0:
            self.name += " Σ"

        if self.km > 0.0:
            self.name += " Jm"

    def step(self, ets: ETS, Tep: NDArray, q: NDArray) -> tuple[float, NDArray]:
        r"""
        Performs a single iteration of the QP optimisation method

        :param ets: The ETS representing the manipulators kinematics
        :param Tep: The desired end-effector pose
        :param q: The current joint coordinate vector
        :raises numpy.linalg.LinAlgError: If a step is impossible due to a linear algebra error
        :returns: Tuple of ``(E, q)`` where ``E`` is the new error value and ``q`` is
            the new joint coordinate vector
        :rtype: tuple[float, numpy.ndarray]

        The next step is defined as

        .. math::

            \vec{q}_{k+1} = \vec{q}_{k} + \dot{\vec{q}}.

        where the QP is defined as

        .. math::

            \min_x \quad f_o(\vec{x}) &= \frac{1}{2} \vec{x}^\top \mathcal{Q} \vec{x}+ \mathcal{C}^\top \vec{x}, \\
            \text{subject to} \quad \mathcal{J} \vec{x} &= \vec{\nu},  \\
            \mathcal{A} \vec{x} &\leq \mathcal{B},  \\
            \vec{x}^- &\leq \vec{x} \leq \vec{x}^+

        with

        .. math::

            \vec{x} &=
            \begin{pmatrix}
                \dvec{q} \\ \vec{\delta}
            \end{pmatrix} \in \mathbb{R}^{(n+6)}  \\
            \mathcal{Q} &=
            \begin{pmatrix}
                \lambda_q \mat{1}_{n} & \mathbf{0}_{6 \times 6} \\ \mathbf{0}_{n \times n} & \lambda_\delta \mat{1}_{6}
            \end{pmatrix} \in \mathbb{R}^{(n+6) \times (n+6)} \\
            \mathcal{J} &=
            \begin{pmatrix}
                \mat{J}(\vec{q}) & \mat{1}_{6}
            \end{pmatrix} \in \mathbb{R}^{6 \times (n+6)} \\
            \mathcal{C} &=
            \begin{pmatrix}
                \mat{J}_m \\ \bf{0}_{6 \times 1}
            \end{pmatrix} \in \mathbb{R}^{(n + 6)} \\
            \mathcal{A} &=
            \begin{pmatrix}
                \mat{1}_{n \times n + 6} \\
            \end{pmatrix} \in \mathbb{R}^{(l + n) \times (n + 6)} \\
            \mathcal{B} &=
            \eta
            \begin{pmatrix}
                \frac{\rho_0 - \rho_s}
                        {\rho_i - \rho_s} \\
                \vdots \\
                \frac{\rho_n - \rho_s}
                        {\rho_i - \rho_s}
            \end{pmatrix} \in \mathbb{R}^{n} \\
            \vec{x}^{-, +} &=
            \begin{pmatrix}
                \dvec{q}^{-, +} \\
                \vec{\delta}^{-, +}
            \end{pmatrix} \in \mathbb{R}^{(n+6)},

        where :math:`\vec{\delta} \in \mathbb{R}^6` is the slack vector,
        :math:`\lambda_\delta \in \mathbb{R}^+` is a gain term which adjusts the
        cost of the norm of the slack vector in the optimiser,
        :math:`\dvec{q}^{-,+}` are the minimum and maximum joint velocities, and
        :math:`\dvec{\delta}^{-,+}` are the minimum and maximum slack velocities.

        """

        Te = ets.eval(q)
        e, E = self.error(Te, Tep)
        J = ets.jacob0(q)

        if isinstance(self.pi, float) or isinstance(self.pi, int):
            self.pi = self.pi * np.ones(ets.n)

        # Quadratic component of objective function
        Q = np.eye(ets.n + 6)

        # Joint velocity component of Q
        Q[: ets.n, : ets.n] *= self.kj

        # Slack component of Q
        Q[ets.n :, ets.n :] = self.ks * (1 / np.sum(np.abs(e))) * np.eye(6)

        # The equality constraints
        Aeq = np.concatenate((J, np.eye(6)), axis=1)
        beq = e.reshape((6,))

        # The inequality constraints for joint limit avoidance
        if self.kq > 0.0:
            Ain = np.zeros((ets.n + 6, ets.n + 6))
            bin = np.zeros(ets.n + 6)

            # Form the joint limit velocity damper
            Ain_l = np.zeros((ets.n, ets.n))
            Bin_l = np.zeros(ets.n)

            for i, jindex in enumerate(ets.jindices):
                ql0 = ets.qlim[0, i]
                ql1 = ets.qlim[1, i]
                qi = q[jindex]

                if ql1 - qi <= self.pi[i]:
                    Bin_l[i] = ((ql1 - qi) - self.ps) / (self.pi[i] - self.ps)
                    Ain_l[i, i] = 1

                if qi - ql0 <= self.pi[i]:
                    Bin_l[i] = -(((ql0 - qi) + self.ps) / (self.pi[i] - self.ps))
                    Ain_l[i, i] = -1

            Ain[: ets.n, : ets.n] = Ain_l
            bin[: ets.n] = (1.0 / self.kq) * Bin_l
        else:
            Ain = None
            bin = None

        # Manipulability maximisation
        if self.km > 0.0:
            Jm = ets.jacobm(q).reshape((ets.n,))
            c = np.concatenate(((1.0 / self.km) * -Jm, np.zeros(6)))
        else:
            c = np.zeros(ets.n + 6)

        xd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=None, ub=None, solver="quadprog")

        if xd is None:  # pragma: nocover
            raise np.linalg.LinAlgError("QP Unsolvable")

        q[ets.jindices] += xd[: ets.n]

        _, E = self.error(ets.eval(q), Tep)
        return E, q[ets.jindices]


if __name__ == "__main__":  # pragma nocover
    sol = IKSolution(
        np.array([1, 2, 3]), success=True, iterations=10, searches=100, residual=0.1
    )

    a, b, c, d, e, f = sol.astuple()

    print(a, b, c, d, e, f)
