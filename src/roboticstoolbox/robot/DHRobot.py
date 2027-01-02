#!/usr/bin/env python
"""
@author Jesse Haviland
"""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import spatialmath.base.symbolic as sym

# from scipy.optimize import minimize, Bounds
from ansitable import ANSITable, Column
from numpy import any
from roboticstoolbox.tools.types import ArrayLike, NDArray
from spatialmath import SE3, Twist3

# from spatialmath import base
from spatialmath.base import (
    rotvelxform,
    t2r,
    tr2eul,
    tr2jac,
    tr2rpy,
    trlog,
)
from spatialmath.base.argcheck import getmatrix, getvector, isscalar, verifymatrix

from roboticstoolbox.ets.ETS import ET, ETS
from roboticstoolbox.robot.BaseRobot import _is_symbolic
from roboticstoolbox.robot.DHLink import DHLink
from roboticstoolbox.robot.frne import delete, frne, init
from roboticstoolbox.robot.IK import IKSolution
from roboticstoolbox.robot.Robot import Robot  # DHLink
from roboticstoolbox.tools.data import rtb_path_to_datafile
from roboticstoolbox.tools.params import rtb_get_param

if TYPE_CHECKING:
    from roboticstoolbox.robot.symbolic_ik_rr import AnalyticIK

# iksol = namedtuple("IKsolution", "q, success, reason")


class DHRobot(Robot):
    """
    Class for robots defined using Denavit-Hartenberg notation

    :param L: List of links which define the robot
    :type L: list(n)
    :param name: Name of the robot
    :type name: str
    :param manufacturer: Manufacturer of the robot
    :type manufacturer: str
    :param base: Location of the base
    :type base: SE3
    :param tool: Location of the tool
    :type tool: SE3
    :param gravity: gravitational acceleration in the world frame,
        downwards gravitational force is equivalent to robot base
        acceleration upwards (positive)
    :type gravity: ndarray(3)

    A concrete superclass for arm type robots defined using Denavit-Hartenberg
    notation, that represents a serial-link arm-type robot.  Each link and
    joint in the chain is described by a DHLink-class object using
    Denavit-Hartenberg parameters (standard or modified).

    .. note:: Link subclass elements passed in must be all standard, or all
          modified, DH parameters.

    .. rubric:: References

    - Robotics, Vision & Control in Python, 3e, P. Corke, Springer 2023, Chap 7-9.
    - Robot, Modeling & Control,
      M.Spong, S. Hutchinson & M. Vidyasagar, Wiley 2006.

    """

    # -------------------------------------------------------------------------- #
    # Construction, copying and display
    # -------------------------------------------------------------------------- #

    def __init__(self, links: Any, meshdir: Any = None, **kwargs: Any) -> None:
        # Verify L
        if not isinstance(links, list):
            raise TypeError("The links must be stored in a list.")

        all_links = []
        self._n = 0

        # If we are given a list of standard DH Links, we must convert
        # them to modified DH links
        # if any([isinstance(link, StandardDH) for link in links]):
        #     links = DHLink.StandardDH(links)

        for link in links:
            if isinstance(link, DHLink):
                # got a link
                all_links.append(link)
                link.number = self._n + 1
                link.jindex = self._n
                self._n += 1

                link.name = f"link{self._n}"

            elif isinstance(link, DHRobot):
                # link is actually a robot

                # copy the links
                rlinks = copy.copy(link.links)
                for rlink in rlinks:
                    all_links.append(rlink)
                    rlink.number = self._n
                    rlink.jindex = self._n
                    self._n += 1

                    rlink.name = f"link{self._n}"
            else:
                raise TypeError("Input can be only DHLink or DHRobot")

        for i, link in enumerate(all_links):
            if i > 0:
                link.parent = all_links[i - 1]
            else:
                link.parent = None

        super().__init__(all_links, **kwargs)

        self._ee_links = [self.links[-1]]

        # Check the DH convention
        self._mdh = self.links[0].mdh
        if not all([link.mdh == self.mdh for link in self.links]):
            raise ValueError("Robot has mixed D&H link conventions")

        # load meshes if required
        if meshdir is not None:
            self.meshdir = rtb_path_to_datafile(meshdir)
            self.basemesh = self.meshdir / "link0.stl"
            for j, link in enumerate(self._links, start=1):
                link.mesh = self.meshdir / f"link{j:d}.stl"
            self._hasgeometry = True
        else:
            self.basemesh = None

        # frne parameters
        self._frne = None

    def __add__(self, L: Any) -> Any:
        nlinks = []

        # TODO - Should I do a deep copy here a physically copy the DHLinks
        # and not just the references?
        # Copy DHLink references to new list
        for i in range(self.n):
            nlinks.append(self.links[i])

        if isinstance(L, DHLink):
            nlinks.append(L)
        elif isinstance(L, DHRobot):
            for j in range(L.n):
                nlinks.append(L.links[j])
        else:
            raise TypeError("Can only combine DHRobots with other DHRobots or DHLinks")

        return DHRobot(
            nlinks,
            name=self.name,
            manufacturer=self.manufacturer,
            base=self.base,
            tool=self.tool,
            gravity=self.gravity,
        )

    def __deepcopy__(self, memo: Any) -> Any:
        links = []

        for link in self.links:
            links.append(copy.deepcopy(link))

        name = copy.deepcopy(self.name)
        manufacturer = copy.deepcopy(self.manufacturer)
        comment = copy.deepcopy(self.comment)
        base = copy.deepcopy(self.base)
        tool = copy.deepcopy(self.tool)
        gravity = copy.deepcopy(self.gravity)
        keywords = copy.deepcopy(self.keywords)
        symbolic = copy.deepcopy(self.symbolic)
        configs = copy.deepcopy(self.configs)

        try:
            if self.meshdir:
                meshdir = copy.deepcopy(self.meshdir)
            else:
                meshdir = None
        except AttributeError:
            meshdir = None

        # cls = self.__class__
        result = DHRobot(
            links,
            meshdir=meshdir,
            name=name,
            manufacturer=manufacturer,
            comment=comment,
            base=base,
            tool=tool,
            gravity=gravity,
            keywords=keywords,
            symbolic=symbolic,
            configs=configs,
        )

        # if a configuration was an attribute of original robot, make it an
        # attribute of the deep copy
        for config in configs:
            if hasattr(self, config):
                setattr(result, config, configs[config])

        try:
            setattr(result, "ikine_a", getattr(self, "ikine_a"))
        except AttributeError:
            pass

        memo[id(self)] = result
        return result

    # def copy(self):
    #     """
    #     Copy a robot

    #     :return: A deepish copy of the robot
    #     :rtype: Robot subclass instance
    #     """

    #     L = [link.copy() for link in self]

    #     new = DHRobot(
    #         L,
    #         name=self.name,
    #         manufacturer=self.manufacturer,
    #         base=self.base,
    #         tool=self.tool,
    #         gravity=self.gravity)

    #     new.q = self.q
    #     new.qd = self.qd
    #     new.qdd = self.qdd

    #     return new


    def _set_link_fk(self, q: Any) -> None:
        """
        robot._set_link_fk(q) evaluates fkine for each link within a
        robot and stores that pose in a private variable within the link.

        This method is not for general use.

        :param q: The joint angles/configuration of the robot
        :type q: float ndarray(n)

        .. note::

            - The robot's base transform, if present, are incorporated
              into the result.
        """

        q = getvector(q, self.n)

        # t = self.base

        tall = self.fkine_all(q, old=True)

        for i, link in enumerate(self.links):
            # Update the link model transforms
            for col in link.collision:
                col.wT = tall[i]

            for gi in link.geometry:
                gi.wT = tall[i]

    def __str__(self) -> str:
        """
        Pretty prints the DH Model of the robot. Will output angles in degrees

        :return: Pretty print of the robot model
        :rtype: str
        """

        if np.array_equal(self.base.A, np.eye(4)):
            base = None
        else:
            base = self.base

        if np.array_equal(self.tool.A, np.eye(4)):
            tool = None
        else:
            tool = self.tool

        unicode = rtb_get_param("unicode")
        border = "thin" if unicode else "ascii"
        s = self._title()

        if self.manufacturer is not None and len(self.manufacturer) > 0:
            s += f" (by {self.manufacturer})"
        s += f", {self.n} joints ({self.structure})"

        if self._hasdynamics:
            s += ", dynamics"
        if any([link.mesh is not None for link in self.links]):
            s += ", geometry"

        if self.mdh:
            dh = "modified"
        else:
            dh = "standard"
        s += f", {dh} DH parameters\n"

        s += str(self.table(border))

        # show tool and base
        if tool is not None or base is not None:
            table = ANSITable(
                Column("", colalign=">"),
                Column("", colalign="<"),
                border=border,
                header=False,
            )
            if base is not None:
                table.row(
                    "base",
                    base.printline(orient="rpy/xyz", fmt="{:.2g}", file=None),
                )
            if tool is not None:
                table.row(
                    "tool",
                    tool.strline(orient="rpy/xyz", fmt="{:.2g}"),
                )
            s += "\n" + str(table)

        # show named configurations
        s += self.configurations_str(border=border)

        return s

    def table(self, border: str | None = None) -> ANSITable:
        """
        Table of the Denavit-Hartenberg parameters

        :param border: border style of the table, any style known to
            ``ansitable``, for example ``"ascii"``, ``"thin"`` or ``"thick"``.
            Defaults to ``"thin"`` if the ``unicode`` parameter is set, else
            ``"ascii"``, as used by ``print(robot)``.
        :returns: table of the kinematic parameters, one row per link

        The table has one row per link, giving the link's kinematic parameters
        in standard or modified DH form, as shown by ``print(robot)``, with
        the joint limits if any link has them. Angles are in degrees. Joint
        variables are shown as ``qj``, preceded by a minus sign if the joint
        is flipped, and followed by the joint offset if it is not zero.

        The returned object can be printed as a table with a text border, or
        rendered in a markup format by its methods such as ``markdown()``,
        ``latex()``, ``html()`` or ``rest()``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> print(robot.table())
            >>> robot.table().markdown()

        .. versionadded:: 1.6.0
        """

        if border is None:
            border = "thin" if rtb_get_param("unicode") else "ascii"

        deg = 180 / np.pi

        def qstr(j: Any, link: Any) -> Any:
            j += 1
            if link.isflip:
                s = f"-q{j:d}"
            else:
                s = f" q{j:d}"

            if link.offset != 0:
                sign = "+" if link.offset > 0 else "-"
                offset = abs(link.offset)
                if link.isprismatic:
                    s += f" {sign} {offset:}"
                else:
                    s += f" {sign} {offset * deg:.3g}\u00b0"
            return s

        def angle(theta: Any, fmt: Any = None) -> Any:
            if sym.issymbol(theta):  # pragma nocover
                return "<<red>>" + str(theta)
            else:
                if fmt is not None:
                    return fmt.format(theta * deg) + "\u00b0"
                else:
                    return str(theta * deg) + "\u00b0"

        def format_attr(attr: Any) -> str:
            if isinstance(attr, float):
                return f"{attr:.4g}"
            else:
                return str(attr)

        has_qlim = any([link.qlim is not None for link in self])
        if has_qlim:
            qlim_columns = [
                Column("q⁻", headalign="^"),
                Column("q⁺", headalign="^"),
            ]
            qlim = self.qlim

        else:
            qlim = np.array([])  # satisfy type checker
            qlim_columns = []

        if self.mdh:
            # MDH format
            table = ANSITable(
                Column("aⱼ₋₁", headalign="^"),
                Column("⍺ⱼ₋₁", headalign="^"),
                Column("θⱼ", headalign="^"),
                Column("dⱼ", headalign="^"),
                *qlim_columns,
                border=border,
            )
            for j, L in enumerate(self):
                if has_qlim:
                    if L.isprismatic:
                        ql = [format_attr(qlim[k, j]) for k in [0, 1]]
                    else:
                        ql = [angle(qlim[k, j], "{:.1f}") for k in [0, 1]]
                else:
                    ql = []
                if L.isprismatic:
                    table.row(
                        format_attr(L.a),
                        angle(L.alpha),
                        angle(L.theta),
                        qstr(j, L),
                        *ql,
                    )
                else:
                    table.row(
                        format_attr(L.a),
                        angle(L.alpha),
                        qstr(j, L),
                        format_attr(L.d),
                        *ql,
                    )
        else:
            # DH format
            table = ANSITable(
                Column("θⱼ", headalign="^", colalign="<"),
                Column("dⱼ", headalign="^"),
                Column("aⱼ", headalign="^"),
                Column("⍺ⱼ", headalign="^"),
                *qlim_columns,
                border=border,
            )

            for j, L in enumerate(self):
                if has_qlim:
                    if L.isprismatic:
                        ql = [format_attr(qlim[k, j]) for k in [0, 1]]
                    else:
                        ql = [angle(qlim[k, j], "{:.1f}") for k in [0, 1]]
                else:
                    ql = []
                if L.isprismatic:
                    table.row(
                        angle(L.theta),
                        qstr(j, L),
                        format_attr(L.a),
                        angle(L.alpha),
                        *ql,
                    )
                else:
                    table.row(
                        qstr(j, L),
                        format_attr(L.d),
                        format_attr(L.a),
                        angle(L.alpha),
                        *ql,
                    )

        return table

    # -------------------------------------------------------------------------- #
    # Properties of the links
    # -------------------------------------------------------------------------- #

    @property
    def links(self) -> list[DHLink]:
        return self._links

    @property
    def mdh(self) -> Any:
        """
        Modified Denavit-Hartenberg status

        :return: whether robot is defined using modified Denavit-Hartenberg
            notation
        :rtype: bool

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.mdh
            >>> panda = rtb.models.DH.Panda()
            >>> panda.mdh

        """
        return self._mdh

    @property
    def d(self) -> Any:
        r"""
        Link offset values

        :return: List of link offset values :math:`d_j`.
        :rtype: ndarray(n,)

        The following are equivalent::

                robot.links[j].d
                robot.d[j]

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.d
        """
        v = []
        for i in range(self.n):
            v.append(self.links[i].d)
        return v

    @property
    def a(self) -> Any:
        r"""
        Link length values

        :return: List of link length values :math:`a_j`.
        :rtype: ndarray(n,)

        The following are equivalent::

                robot.links[j].a
                robot.a[j]

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.a
        """
        v = []
        for i in range(self.n):
            v.append(self.links[i].a)
        return v

    @property
    def theta(self) -> Any:
        r"""
        Joint angle values

        :return: List of joint angle values :math:`\theta_j`.
        :rtype: ndarray(n,)

        The following are equivalent::

                robot.links[j].theta
                robot.theta[j]

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.theta
        """
        v = []
        for i in range(self.n):
            v.append(self.links[i].theta)
        return v

    @property
    def alpha(self) -> Any:
        r"""
        Link twist values

        :return: List of link twist values :math:`\alpha_j`.
        :rtype: ndarray(n,)

        The following are equivalent::

                robot.links[j].alpha
                robot.alpha[j]

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.alpha
        """
        v = []
        for i in range(self.n):
            v.append(self.links[i].alpha)
        return v

    @property
    def r(self) -> Any:
        r"""
        Link centre of mass values

        :return: Array of link centre of mass values :math:`r_j`.
        :rtype: ndarray(3,n)

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.r
        """
        # TODO tidyup
        v = np.copy(self.links[0].r)
        for i in range(1, self.n):
            v = np.c_[v, self.links[i].r]
        return v

    @property
    def offset(self) -> Any:
        r"""
        Joint offset values

        :return: List of joint offset values :math:`\bar{q}_j`.
        :rtype: ndarray(n,)

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.offset
        """
        v = []
        for i in range(self.n):
            v.append(self.links[i].offset)
        return v

    @property
    def reach(self) -> Any:
        r"""
        Reach of the robot

        :return: Maximum reach of the robot
        :rtype: float

        A conservative estimate of the reach of the robot. It is computed as
        :math:`\sum_j |a_j| + |d_j|`. For a prismatic joint, :math:`|d_j|` is
        the largest displacement over ``qlim``, including the joint offset
        and flip. Base and tool transforms are not included.

        .. note::

            - This is the *length sum* referred to in Craig's book
            - Probably an overestimate of the actual reach
            - Without prismatic joint limits, only the fixed offset
              contributes; unbounded joint travel cannot be estimated.

        .. warning:: Computed on the first access. If kinematic parameters
              subsequently change this will not be reflected.

        .. versionchanged:: 1.6.0
            Link lengths are counted by magnitude, and the travel of a prismatic joint
            accounts for its limits, offset and flip, so the estimate is a safe upper bound.
            A negative ``d`` used to reduce it, and only the upper joint limit was used.  The
            reach is used only to set the limits of robot plots, which may therefore change
            slightly.
        """
        if self._reach is None:
            d = 0
            for link in self:
                d += abs(link.a)
                if link.isprismatic:
                    if link.qlim is not None:
                        travel = -link.qlim if link.isflip else link.qlim
                        d += max(abs(travel + link.offset))
                    else:
                        d += abs(link.offset)
                else:
                    d += abs(link.d)
            self._reach = d
        return self._reach

    @property
    def nbranches(self) -> Any:
        """
        Number of branches

        :return: number of branches in the robot's kinematic tree
        :rtype: int

        Number of branches in this robot.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Panda()
            >>> robot.nbranches

        .. seealso:: :func:`n`, :func:`nlinks`
        """
        return 1

    # -------------------------------------------------------------------------- #
    # Information about the robot
    # -------------------------------------------------------------------------- #

    def islimit(self, q: Any = None) -> Any:
        """
        Joint limit test

        :param q: The joint configuration of the robot (Optional,
            if not supplied will use the stored q values)
        :type q: ndarray(n
        :return v: is a vector of boolean values, one per joint, False if
            ``q[j]`` is within the joint limits, else True
        :rtype v: bool list

        - ``robot.islimit(q)`` is a list of boolean values indicating if the
          joint configuration ``q`` is in violation of the joint limits.

        - ``robot.jointlimit()`` as above except uses the stored q value of the
          robot object.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.islimit([0, 0, -4, 4, 0, 0])

        """
        if q is None:
            q = self.q

        return [link.islimit(qk) for (link, qk) in zip(self, q)]

    def isspherical(self) -> Any:
        """
        Test for spherical wrist

        :return: True if spherical wrist
        :rtype: bool

        Tests if the robot has a spherical wrist, that is, the last 3 axes are
        revolute and their axes intersect at a point.

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> robot.isspherical()

        """
        if self.n < 3:
            return False

        L = self.links[self.n - 3 : self.n]

        alpha = [-np.pi / 2, np.pi / 2]

        return (
            L[0].a == 0
            and L[1].a == 0
            and L[1].d == 0
            and (
                (L[0].alpha == alpha[0] and L[1].alpha == alpha[1])
                or (L[0].alpha == alpha[1] and L[1].alpha == alpha[0])
            )
            and L[0].sigma == 0
            and L[1].sigma == 0
            and L[2].sigma == 0
        )

    def dhunique(self) -> None:
        """
        Print the unique DH parameters

        Print a table showing all the non-zero DH parameters, and their
        values.  This is the minimum set of kinematic parameters required
        to describe the robot.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.dhunique()
        """

        table = ANSITable(
            Column("param"),
            Column("value", headalign="^", colalign="<", fmt="{:.4g}"),
            border="thin",
        )
        for j, link in enumerate(self):
            if link.isprismatic:
                if link.theta != 0:
                    table.row(f"θ{j}", link.theta)
            elif link.isrevolute:
                if link.d != 0:
                    table.row(f"d{j}", link.d)
            if link.a != 0:
                table.row(f"a{j}", link.a)
            if link.alpha != 0:
                table.row(f"⍺{j}", link.alpha)
        table.print()

    def twists(self, q: Any = None) -> Any:
        """
        Joint axes as  twists

        :param q: The joint configuration of the robot, defaults to zero
        :return: a vector of joint axis twists
        :rtype: Twist3 instance
        :return: Pose of the tool
        :rtype: SE3 instance

        - ``tw, T0 = twists(q)`` calculates a vector of Twist objects (n) that
          represent the axes of the joints for the robot with joint coordinates
          ``q`` (n). Also returns T0 which is an SE3 object representing the
          pose of the tool.

        - ``tw, T0 = twists()`` as above but the joint coordinates are taken
          to be zero.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> robot = rtb.models.DH.Puma560()
            >>> tw, T0 = robot.twists()
            >>> tw
            >>> T0

        """

        if q is None:
            q = np.zeros((self.n,))

        T = self.fkine_all(q)[1:]  # don't use first transform which is base
        tw = Twist3.Alloc(self.n)
        if self.mdh:
            # MDH case
            for j, link in enumerate(self):
                if link.sigma == 0:
                    tw[j] = Twist3.UnitRevolute(T[j].a, T[j].t)
                else:
                    tw[j] = Twist3.UnitPrismatic(T[j].a)
        else:
            # DH case
            for j, link in enumerate(self):
                if j == 0:
                    # first link case
                    if link.sigma == 0:
                        # revolute
                        tw[j] = Twist3.UnitRevolute([0, 0, 1], [0, 0, 0])
                    else:
                        tw[j] = Twist3.UnitPrismatic([0, 0, 1])  # prismatic
                else:
                    # subsequent links
                    if link.sigma == 0:
                        tw[j] = Twist3.UnitRevolute(T[j - 1].a, T[j - 1].t)  # revolute
                    else:
                        tw[j] = Twist3.UnitPrismatic(T[j - 1].a)  # prismatic

        return tw, T[-1]

    def segments(self) -> Any:
        segments: list[Any] = [None]
        segments.extend(self.links)
        return [segments]

    def _resolve_tool(self, tool: NDArray | SE3 | None) -> SE3:  # type: ignore[override]
        """
        Resolve the ``tool`` argument for methods built on :meth:`ets`.

        :meth:`ets` already ends with the robot's own tool, so when no
        explicit tool is given the extra tool is the identity, otherwise
        the tool would be applied twice.

        :param tool: an extra tool transform, or None for the robot's own tool
        :returns: the transform to apply after :meth:`ets`
        """
        if tool is None:
            return SE3()
        return tool if isinstance(tool, SE3) else SE3(tool, check=False)

    def ets(self, *args: Any, **kwargs: Any) -> ETS:  # type: ignore[override]
        """
        Robot kinematics as an elemenary transform sequence

        :return: elementary transform sequence
        :rtype: ETS

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.ets()
        """

        # optionally start with the base transform
        if np.array_equal(self.base.A, np.eye(4)):
            base = None
        else:
            base = self.base.A

        if np.array_equal(self.tool.A, np.eye(4)):
            tool = None
        else:
            tool = self.tool.A

        ets: Any
        if base is None:
            ets = ETS()
        else:
            ets = ET.SE3(base)

        # add the links
        for link in self:
            ets *= link.ets

        # optionally add the base transform
        if tool is not None:
            ets *= ET.SE3(tool)

        return ets

    # -------------------------------------------------------------------------- #
    # Forward kinematics
    # -------------------------------------------------------------------------- #

    def A(self, j: Any, q: Any = None) -> Any:
        """
        Link forward kinematics

        :param j: Joints to compute link transform for
        :type j: int, 2-tuple
        :param q: The joint configuration of the robot (Optional,
            if not supplied will use the stored q values)
        :type q: float ndarray(1,n)
        :return T: The transform between link frames
        :rtype T: SE3

        - ``robot.A(j, q)`` transform between link frames {0} and {j}.  ``q``
          is a vector (n) of joint variables.
        - ``robot.A([j1, j2], q)`` as above between link frames {j1} and {j2}.
        - ``robot.A(j)`` as above except uses the stored q value of the
          robot object.

        .. note:: Base and tool transforms are not applied.

        """

        if isscalar(j):
            j0 = 0
            jn = int(j)
        else:
            j = getvector(j, 2)
            j0 = int(j[0])
            jn = int(j[1])

        jn += 1

        if jn > self.n:
            raise ValueError("The joints value out of range")

        q = getvector(q)

        T = SE3()
        for i in range(j0, jn):
            T *= self.links[i].A(q[i])

        return T

    def fkine(self, q: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        """
        Forward kinematics

        :param q: The joint configuration
        :type q: ndarray(n) or ndarray(m,n)
        :return: Forward kinematics as an SE(3) matrix
        :rtype: SE3 instance

        - ``robot.fkine(q)`` computes the forward kinematics for the robot at
          joint configuration ``q``.

        If q is a 2D array, the rows are interpreted as the generalized joint
        coordinates for a sequence of points along a trajectory. ``q[k,j]`` is
        the j'th joint coordinate for the k'th trajectory configuration, and
        the returned ``SE3`` instance contains ``n`` values.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.fkine([0, 0, 0, 0, 0, 0])

        .. note::

            - The robot's base or tool transform, if present, are incorporated
              into the result.
            - Joint offsets, if defined, are added to ``q`` before the forward
              kinematics are computed.
        """

        if np.array_equal(self.base.A, np.eye(4)):
            base = None
        else:
            base = self.base

        if np.array_equal(self.tool.A, np.eye(4)):
            tool = None
        else:
            tool = self.tool

        T = SE3.Empty()
        for qr in getmatrix(q, (None, self.n)):
            first = True
            for q, L in zip(qr, self.links):
                if first:
                    Tr = L.A(q)
                    first = False
                else:
                    Tr *= L.A(q)

            if base is not None:
                Tr = base * Tr
            if tool is not None:
                Tr = Tr * tool
            T.append(Tr)

        return T

    def fkine_path(self, q: Any, old: Any = None) -> SE3:
        """
        Compute the pose of every link frame

        :param q: The joint configuration
        :type q: array_like(n)
        :param old: Ignored, retained for backwards compatibility
        :returns: A sequence of ``robot.nlinks + 1`` poses

        For ``T = robot.fkine_path(q)``, ``T[0]`` is the base transform and
        ``T[i+1]`` is the pose of link ``i``. The last pose includes the tool
        transform, if present.

        .. rubric:: References

        - Kinematic Derivatives using the Elementary Transform
          Sequence, J. Haviland and P. Corke
        """
        pose = self.base
        path = SE3.Empty()
        path.append(pose)

        for qi, link in zip(getvector(q), self.links):
            pose = pose * link.A(qi)
            path.append(pose)

        if self._tool is not None:
            path[-1] = pose * self.tool

        return path

    def fkine_all(self, q: Any = None, old: bool = True) -> Any:
        """
        Forward kinematics for all link frames

        :param q: The joint configuration of the robot (Optional,
            if not supplied will use the stored q values).
        :type q: ndarray(n) or ndarray(m,n)
        :param old: "old" behaviour, defaults to True
        :type old: bool, optional
        :return: Forward kinematics as an SE(3) matrix
        :rtype: SE3 instance with ``n`` values

        - ``fkine_all(q)`` evaluates fkine for each joint within a robot and
          returns a sequence of link frame poses.

        - ``fkine_all()`` as above except uses the stored q value of the
          robot object.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> T = puma.fkine_all([0, 0, 0, 0, 0, 0])
            >>> len(T)

        .. note::
            - Old behaviour is to return a list of ``n`` frames {1} to {n}, but
              if ``old=False`` it returns ``n`` + 1 frames {0} to {n}, ie. it
              includes the base frame.
            - The robot's base or tool transform, if present, are incorporated
              into the result.
            - Joint offsets, if defined, are added to q before the forward
              kinematics are computed.
        """

        if q is None:
            q = self.q

        Tj = self.base.copy()
        Tall = Tj

        for q, L in zip(q, self.links):
            Tj *= L.A(q)
            Tall.append(Tj)
        return Tall

    # -------------------------------------------------------------------------- #
    # Inverse kinematics
    # -------------------------------------------------------------------------- #

    def analytic_ik(self) -> AnalyticIK:
        """
        Analytic inverse kinematics solver for this robot

        :returns: a solver, which solves for one pose with
            :meth:`~roboticstoolbox.robot.symbolic_ik_rr.AnalyticIK.solve` or
            :meth:`~roboticstoolbox.robot.symbolic_ik_rr.AnalyticIK.ikine`, and
            writes source code with
            :meth:`~roboticstoolbox.robot.symbolic_ik_rr.AnalyticIK.generate`
        :raises ImportError: if SymPy is not installed
        :raises NotImplementedError: if the arm needs the general 6R method but has
            a prismatic joint
        :raises ValueError: if no analytic solution is found for this arm

        The equations are derived symbolically, which takes seconds, and the solver
        is kept, so the cost is paid once for each robot.  An arm with a spherical
        wrist or three parallel axes has a closed form solution, any other 6R arm
        is solved by the method of Raghavan and Roth.  The robot must have six
        joints and standard DH links.

        .. note:: This needs SymPy, which is not installed with the Toolbox by
            default: ``pip install roboticstoolbox-python[ik]``.  The extra also
            installs ``python-flint``, which makes the derivation much faster.

        .. versionadded:: 1.5.0
        """
        key = tuple(
            (link.isrevolute, link.a, link.d, link.alpha, link.theta, link.offset)
            for link in self.links
        )
        cached = getattr(self, "_analytic_ik", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        try:
            from roboticstoolbox.robot.symbolic_ik_rr import make_solver
        except ModuleNotFoundError as err:
            if err.name is not None and err.name.split(".")[0] == "sympy":
                raise ImportError(
                    "analytic inverse kinematics needs SymPy, install it with "
                    "'pip install roboticstoolbox-python[ik]'"
                ) from err
            raise

        solver = make_solver(self)
        self._analytic_ik = (key, solver)
        return solver

    def ikine_analytic(
        self,
        T: SE3 | NDArray,
        q0: ArrayLike | None = None,
        joint_limits: bool = True,
        weights: ArrayLike | None = None,
    ) -> IKSolution:
        """
        Analytic inverse kinematics

        :param T: end-effector pose, or a trajectory of poses
        :param q0: configuration to be near, default zeros
        :param joint_limits: reject solutions that violate the joint limits
        :param weights: weight of each joint in the distance from ``q0``
        :returns: the solution, nearest to ``q0``, see
            :meth:`~roboticstoolbox.robot.symbolic_ik_rr.AnalyticIK.ikine`

        This is ``self.analytic_ik().ikine(...)``.  The first call for a robot
        derives the equations, see :meth:`analytic_ik`, and the solver is kept for
        the calls that follow.

        .. versionadded:: 1.5.0
        """
        return self.analytic_ik().ikine(T, q0, joint_limits, weights)

    def ikine_LM(  # type: ignore[override]
        self, Tep: np.ndarray | SE3, q0: ArrayLike | None = None, **ikargs: Any
    ) -> Any:
        """
        Numerical inverse kinematics by Levenberg-Marquadt optimization

        :param Tep: The desired end-effector pose or pose trajectory, see
            :meth:`~roboticstoolbox.ETS.ikine_LM` for how a trajectory is handled
        :param q0: The initial joint coordinates, a vector (n,), or a matrix (m, n)
            whose rows are the starting points of the first m searches (any
            further searches start from random valid coordinates)
        :param ikargs: |ikargs|
        :returns: An IKSolution containing joint coordinates ``q``, ``success`` flag, ``iterations``, ``searches``, ``residual`` error value, and ``reason`` string if applicable
        :rtype: IKSolution

        This is a thin wrapper around :meth:`~roboticstoolbox.ETS.ikine_LM` -- see that
        method for the full description of the Levenberg-Marquadt solver
        and its ``method``/``kq``/``km`` variants.

        .. seealso:: :meth:`ikine_LM` (:class:`~roboticstoolbox.ETS`)
        """
        return self.ets().ikine_LM(Tep=Tep, q0=q0, **ikargs)

    def ikine_6s(self, T: Any, config: Any, ikfunc: Any) -> Any:
        """
        Analytic inverse kinematics for a robot with a spherical wrist

        .. deprecated:: 1.5.0
            This came from the MATLAB Toolbox and is not general.  It only handles
            the wrist, the user supplied ``ikfunc`` must solve the first three
            joints, and that is specific to one robot geometry.  It also
            mishandles trajectories and unreachable poses.  It is no longer used by
            ``ikine_a``, which is self-contained.  A hand-written
            solution belongs in the class of the robot it is written for.

        :param T: end-effector pose
        :param config: arm configuration string
        :param ikfunc: function ``ikfunc(robot, T, config)`` which returns the
            joint angles of the first three joints
        :returns: an IKSolution
        """
        warnings.warn(
            "ikine_6s is deprecated and will be removed in a future release, "
            "write a hand-written solution for your robot, as Puma560.ikine_a does",
            DeprecationWarning,
            stacklevel=2,
        )

        # Undo base and tool transformations, but if they are not
        # set, skip the operation.  Nicer for symbolics
        if np.array_equal(self.base.A, np.eye(4)):
            base = None
        else:
            base = self.base

        if np.array_equal(self.tool.A, np.eye(4)):
            tool = None
        else:
            tool = self.tool

        if base is not None:
            T = base.inv() * T
        if tool is not None:
            T = T * tool.inv()

        # q = np.zeros((6,))
        solutions = []

        for k, Tk in enumerate(T):
            # get model specific solution for first 3 joints
            theta = ikfunc(self, Tk, config)

            if isinstance(theta, np.ndarray):
                # Solve for the wrist rotation
                # We need to account for some random translations between the
                # first and last 3 joints (d4) and also d6,a6,alpha6 in the
                # final frame.

                # Transform of first 3 joints
                T13 = self.A([0, 2], theta)

                # T = T13 * Tz(d4) * R * Tz(d6) Tx(a5)
                Td4 = SE3(0, 0, self.links[3].d)  # Tz(d4)

                # Tz(d6) Tx(a5) Rx(alpha6)
                Tt = SE3(self.links[5].a, 0, self.links[5].d) * SE3.Rx(
                    self.links[5].alpha
                )

                R = Td4.inv() * T13.inv() * Tk * Tt.inv()

                # The spherical wrist implements Euler angles
                if "f" in config:
                    eul = R.eul(flip=True)
                else:
                    eul = R.eul()
                theta = np.r_[theta, eul]
                if self.links[3].alpha > 0:
                    theta[4] = -theta[4]

                # Remove the link offset angles
                theta = theta - self.offset

                # solution = iksol(theta, True, "")
                solution = IKSolution(q=theta, success=True)

            else:
                # ikfunc can return None or a str reason
                if theta is None:
                    solution = IKSolution(q=None, success=False)  # type: ignore[arg-type]
                else:
                    solution = IKSolution(q=None, success=False, reason=theta)  # type: ignore[arg-type]

            solutions.append(solution)

        if len(T) == 1:
            return solutions[0]
        else:
            # the 2nd and 3rd positional arguments are not what IKSolution
            # takes (success, iterations): see findings
            return IKSolution(
                np.vstack([sol.q for sol in solutions]),
                np.array([sol.success for sol in solutions]),  # type: ignore[arg-type]
                [sol.reason for sol in solutions],  # type: ignore[arg-type]
            )

    def config_validate(self, config: Any, allowables: Any) -> Any:
        """
        Validate a configuration string

        :param config: a configuration string
        :type config: str
        :param allowables: one string of valid characters per choice, default first
        :type allowables: tuple of str
        :raises ValueError: bad character in configuration string
        :return: configuration string
        :rtype: str

        For analytic inverse kinematics the Toolbox uses a string whose
        letters indicate particular solutions, eg. for the Puma 560

            =========  ===================
            Character  Meaning
            =========  ===================
            'l'        lefty
            'r'        righty
            'u'        elbow up
            'd'        elbow down
            'n'        wrist not flipped
            'f'        wrist flipped
            =========  ===================

        This method checks that the configuration string is valid and adds
        default values for missing characters.  For example:

            config = self.config_validate(config, ('lr', 'ud', 'nf'))

        indicates the valid characters, and the first character in each
        string is the default, ie. if neither 'l' or 'r' is given then
        'l' will be added to the string.

        """
        for c in config:
            if not any([c in allowable for allowable in allowables]):
                raise ValueError(f"bad config specifier <{c}>")
        for allowable in allowables:
            if all([a not in config for a in allowable]):
                config += allowable[0]
        return config

    # -------------------------------------------------------------------------- #
    # Jacobians and Hessian
    # -------------------------------------------------------------------------- #

    def jacobe(self, q: Any, half: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        r"""
        Manipulator Jacobian in end-effector frame

        :param q: Joint coordinate vector
        :type q: ndarray(n)
        :param half: return half Jacobian: 'trans' or 'rot'
        :type half: str
        :return J: The manipulator Jacobian in the end-effector frame
        :rtype: ndarray(6,n)

        - ``robot.jacobe(q)`` is the manipulator Jacobian matrix which maps
          joint  velocity to end-effector spatial velocity.

        End-effector spatial velocity :math:`\nu = (v_x, v_y, v_z, \omega_x, \omega_y, \omega_z)^T`
        is related to joint velocity by :math:`{}^{E}\!\nu = \mathbf{J}_m(q) \dot{q}`.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.jacobe([0, 0, 0, 0, 0, 0])

        .. warning:: This is the **geometric Jacobian** as described in texts by
            Corke, Spong etal., Siciliano etal.  The end-effector velocity is
            described in terms of translational and angular velocity, not a
            velocity twist as per the text by Lynch & Park.
        """

        q = getvector(q, self.n)

        n = self.n
        L = self.links
        J = np.zeros((6, self.n), dtype=q.dtype)

        U: NDArray = np.asarray(self.tool.A)

        for j in range(n - 1, -1, -1):
            if self.mdh == 0:
                # standard DH convention
                U = L[j].A(q[j]).A @ U

            if not L[j].sigma:
                # revolute axis
                d = np.array(
                    [
                        -U[0, 0] * U[1, 3] + U[1, 0] * U[0, 3],
                        -U[0, 1] * U[1, 3] + U[1, 1] * U[0, 3],
                        -U[0, 2] * U[1, 3] + U[1, 2] * U[0, 3],
                    ]
                )
                delta = U[2, :3]  # nz oz az
            else:
                # prismatic axis
                d = U[2, :3]  # nz oz az
                delta = np.zeros((3,))

            J[:, j] = np.r_[d, delta]

            if L[j].isflip:
                # the joint variable is -q, so the velocity is reversed
                J[:, j] = -J[:, j]

            if self.mdh != 0:
                # modified DH convention
                U = L[j].A(q[j]).A @ U

        # return top or bottom half if asked
        if half is not None:
            if half == "trans":
                return J[:3, :]
            elif half == "rot":
                return J[3:, :]
            else:
                raise ValueError("bad half specified")

        return J

    def jacob0(  # type: ignore[override]
        self,
        q: Any = None,
        T: Any = None,
        half: Any = None,
        start: Any = None,
        end: Any = None,
    ) -> Any:
        r"""
        Manipulator Jacobian in world frame

        :param q: Joint coordinate vector
        :type q: ndarray(n)
        :param T: Forward kinematics if known, SE(3 matrix)
        :type T: SE3 instance
        :param half: return half Jacobian: 'trans' or 'rot'
        :type half: str
        :return J: The manipulator Jacobian in the world frame
        :rtype: ndarray(6,n)

        - ``robot.jacob0(q)`` is the manipulator geometric Jacobian matrix which maps
          joint velocity to end-effector spatial velocity.

        End-effector spatial velocity :math:`\nu = (v_x, v_y, v_z, \omega_x, \omega_y, \omega_z)^T`
        is related to joint velocity by :math:`{}^{0}\!\nu = \mathbf{J}_0(q) \dot{q}`.

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.jacob0([0, 0, 0, 0, 0, 0])

        .. warning:: This is the **geometric Jacobian** is as described in texts by
            Corke, Spong etal., Siciliano etal.  The end-effector velocity is
            described in terms of translational and angular velocity, not a
            velocity twist as per the text by Lynch & Park.

        .. note:: ``T`` can be passed in to save the cost of computing forward
            kinematics which is needed to transform velocity from end-effector
            frame to world frame.

        """
        q = getvector(q, self.n)

        if T is None:
            T = self.fkine(q)
        T = T.A

        # compute Jacobian in EE frame and transform to world frame
        J0 = tr2jac(T) @ self.jacobe(q)

        # TODO optimize computation above if half matrix is returned

        # return top or bottom half if asked
        if half is not None:
            if half == "trans":
                J0 = J0[:3, :]
            elif half == "rot":
                J0 = J0[3:, :]
            else:
                raise ValueError("bad half specified")
        return J0

    def jacob0_analytical(self, q: Any, representation: Any = None, T: Any = None) -> Any:  # type: ignore[override]
        r"""
        Manipulator Jacobian in world frame

        :param q: Joint coordinate vector
        :type q: ndarray(n)
        :param representation: return analytical Jacobian instead of geometric Jacobian
        :type representation: str
        :param T: Forward kinematics if known, SE(3 matrix)
        :type T: SE3 instance
        :return J: The manipulator analytical Jacobian in the world frame
        :rtype: ndarray(6,n)

        Return the manipulator's analytical Jacobian matrix which maps
        joint velocity to end-effector spatial velocity.

        End-effector spatial velocity :math:`\nu_a = (v_x, v_y, v_z, \dot{\Gamma}_1, \dot{\Gamma}_2, \dot{\Gamma}_3)^T`
        is related to joint velocity by :math:`{}^{0}\!\nu_a = \mathbf{J}_{a,0}(q) \dot{q}`.
        Where :math:`\dvec{\Gamma} = (\dot{\Gamma}_1, \dot{\Gamma}_2, \dot{\Gamma}_3)` is
        orientation rate expressed as one of:

        ==================   ==================================
        ``representation``          Rotational representation
        ==================   ==================================
        ``'rpy/xyz'``        RPY angular rates in XYZ order
        ``'rpy/zyx'``        RPY angular rates in XYZ order
        ``'eul'``            Euler angular rates in ZYZ order
        ``'exp'``            exponential coordinate rates
        ==================   ==================================

        Example:

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> puma = rtb.models.DH.Puma560()
            >>> puma.jacob0_analytical([0, 0, 0, 0, 0, 0], "rpy/xyz")

        .. warning:: The **geometric Jacobian** is as described in texts by
            Corke, Spong etal., Siciliano etal.  The end-effector velocity is
            described in terms of translational and angular velocity, not a
            velocity twist as per the text by Lynch & Park.

        .. note:: ``T`` can be passed in to save the cost of computing forward
            kinematics which is needed to transform velocity from end-effector
            frame to world frame.

        """
        q = getvector(q, self.n)

        # compute forward kinematics if not provided
        if T is None:
            T = self.fkine(q)

        # compute Jacobian in world frame
        J0 = self.jacob0(q, T)

        if representation is None:
            return J0

        # compute rotational transform if analytical Jacobian required

        if representation == "rpy/xyz":
            gamma = tr2rpy(T.A, order="xyz")
        elif representation == "rpy/zyx":
            gamma = tr2rpy(T.A, order="zyx")
        elif representation == "eul":
            gamma = tr2eul(T.A)
        elif representation == "exp":
            # TODO: move to SMTB.base, Horner form with skew(v)
            gamma = trlog(t2r(T.A), twist=True)
        else:
            raise ValueError("bad analytical value specified")

        A = rotvelxform(gamma, representation=representation, inverse=True, full=True)
        return A @ J0

    def hessian0(  # type: ignore[override]
        self, q: Any = None, J0: Any = None, start: Any = None, end: Any = None
    ) -> Any:
        r"""
        Manipulator Hessian in base frame

        :param q: joint coordinates
        :type q: array_like
        :param J0: Jacobian in {0} frame
        :type J0: ndarray(6,n)
        :return: Hessian matrix
        :rtype: ndarray(6,n,n)

        This method calculates the Hessian in the base frame. One of ``J0`` or
        ``q`` is required. If ``J0`` is already calculated for the joint
        coordinates ``q`` it can be passed in to to save computation time.

        If we take the time derivative of the differential kinematic
        relationship

        .. math::

            \nu    &= \mat{J}(\vec{q}) \dvec{q} \\
            \alpha &= \dmat{J} \dvec{q} + \mat{J} \ddvec{q}

        where

        .. math::

            \dmat{J} = \mat{H} \dvec{q}

        and :math:`\mat{H} \in \mathbb{R}^{6\times n \times n}` is the
        Hessian tensor.

        The elements of the Hessian are

        .. math::

            \mat{H}_{i,j,k} =  \frac{d^2 u_i}{d q_j d q_k}

        where :math:`u = \{t_x, t_y, t_z, r_x, r_y, r_z\}` are the elements
        of the spatial velocity vector.

        Similarly, we can write

        .. math::

            \mat{J}_{i,j} = \frac{d u_i}{d q_j}

        .. rubric:: References

        - Kinematic Derivatives using the Elementary Transform
          Sequence, J. Haviland and P. Corke

        .. seealso:: :func:`jacob0`, ``jacob_dot``
        """

        return self.ets().hessian0(q, J0)

    def _get_limit_links(self, end: Any = None, start: Any = None) -> Any:  # type: ignore[override]
        # For compatibility with ERobot

        return None, None, None

    # -------------------------------------------------------------------------- #
    # Dynamics
    # -------------------------------------------------------------------------- #

    def _copy_to_cpp(self) -> None:
        # Compress link data into a 1D array
        L = np.zeros(25 * self.n)

        for i in range(self.n):
            j = i * 25
            L[j] = self.links[i].alpha
            L[j + 1] = self.links[i].a
            L[j + 2] = self.links[i].theta
            L[j + 3] = self.links[i].d
            L[j + 4] = self.links[i].sigma
            L[j + 5] = self.links[i].offset
            L[j + 6] = self.links[i].m
            L[j + 7 : j + 10] = self.links[i].r.flatten()
            L[j + 10 : j + 19] = self.links[i].I.flatten()
            L[j + 19] = self.links[i].Jm
            L[j + 20] = self.links[i].G
            L[j + 21] = self.links[i].B
            L[j + 22 : j + 24] = self.links[i].Tc.flatten()
            L[j + 24] = self.links[i].isflip

        if self._frne is not None:
            delete(self._frne)
        self._frne = init(self.n, self.mdh, L)
        self._frne_stale = False

    def delete_rne(self) -> None:
        """
        Frees the memory holding the robot object in C if it has been
        initialised.  Not normally needed — the destructor handles this
        automatically.  Use as an explicit early-free escape hatch.
        """
        if self._frne is not None:
            delete(self._frne)
            self._frne = None
            self._frne_stale = True

    def rne(  # type: ignore[override]
        self,
        q: Any,
        qd: Any = None,
        qdd: Any = None,
        gravity: Any = None,
        fext: Any = None,
        base_wrench: bool = False,
    ) -> Any:
        r"""
        Inverse dynamics

        :param q: Joint coordinates
        :type q: ndarray(n)
        :param qd: Joint velocity
        :type qd: ndarray(n)
        :param qdd: The joint accelerations of the robot
        :type qdd: ndarray(n)
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); overrides robot's gravity
            value if given
        :type gravity: ndarray(3)
        :param fext: Specify wrench acting on the end-effector
                     :math:`W=[F_x F_y F_z M_x M_y M_z]`
        :type fext: ndarray(6)

        ``tau = rne(q, qd, qdd, grav, fext)`` is the joint torque required for
        the robot to achieve the specified joint position ``q`` (1xn), velocity
        ``qd`` (1xn) and acceleration ``qdd`` (1xn), where n is the number of
        robot joints. ``fext`` describes the wrench acting on the end-effector

        Trajectory operation:
        If q, qd and qdd (mxn) are matrices with m cols representing a
        trajectory then tau (mxn) is a matrix with cols corresponding to each
        trajectory step.

        .. note::
            - The torque computed contains a contribution due to armature
              inertia and joint friction.
            - If a model has no dynamic parameters set the result is zero.

        .. seealso:: :func:`rne_python`
        """
        self._require_dynamics()

        # Symbolic-aware dispatch (rne.md issues 1/2/4): the C extension
        # requires float64 link/state data throughout, so route straight to
        # rne_python() -- the always-works fallback -- if the model itself
        # was built from symbolic parameters (self.symbolic, now
        # auto-detected at construction time regardless of whether the
        # caller remembered to pass symbolic=True -- see BaseRobot.__init__)
        # or if q/qd/qdd for *this call* are symbolic, mirroring the same
        # is-symbolic-before-touching-C idiom used throughout
        # roboticstoolbox.ets.fknm for fkine/jacobian dispatch.
        if self.symbolic or _is_symbolic(q) or _is_symbolic(qd) or _is_symbolic(qdd):
            return self.rne_python(
                q, qd, qdd, gravity=gravity, fext=fext, base_wrench=base_wrench
            )

        if self._frne is None or self._frne_stale:
            self._copy_to_cpp()

        if self._frne is None:
            return self.rne_python(
                q, qd, qdd, gravity=gravity, fext=fext, base_wrench=base_wrench
            )

        # Belt-and-suspenders: any *other* unanticipated incompatibility
        # with the C path (e.g. a shape/type quirk the checks above didn't
        # anticipate) degrades gracefully to the pure-Python implementation
        # rather than propagating a raw TypeError/ValueError from the C
        # extension's argument marshalling.
        q_in, qd_in, qdd_in = q, qd, qdd
        try:
            trajn = 1

            try:
                q = getvector(q, self.n, "row")
                qd = getvector(qd, self.n, "row")
                qdd = getvector(qdd, self.n, "row")
            except ValueError:
                trajn = q.shape[0]
                verifymatrix(q, (trajn, self.n))
                verifymatrix(qd, (trajn, self.n))
                verifymatrix(qdd, (trajn, self.n))

            # Ensure row slices are C-contiguous (frne C code assumes stride-1 arrays)
            q = np.ascontiguousarray(q, dtype=float)
            qd = np.ascontiguousarray(qd, dtype=float)
            qdd = np.ascontiguousarray(qdd, dtype=float)

            if gravity is None:
                gravity = self.gravity
            else:
                gravity = getvector(gravity, 3)
            gravity = np.ascontiguousarray(gravity, dtype=float)

            # base rotation and the gravity sign convention are handled inside
            # frne() itself now -- pass self.base.R through rather than
            # pre-rotating/negating by hand (see rne.md)
            base_rot = np.ascontiguousarray(self.base.R, dtype=float)

            if fext is None:
                fext = np.zeros(6)
            else:
                fext = getvector(fext, 6)

            # Whole trajectory in a single C call -- frne() loops over all
            # trajn rows internally now, rather than once per Python->C
            # round trip (rne.md plan step 7: ~35% of wall time on a
            # 1000-row trajectory was previously Python-side looping/
            # marshalling overhead, not the C computation itself).
            tau_flat, wbase_flat = frne(
                self._frne,
                q,
                qd,
                qdd,
                gravity,
                base_rot,
                fext,
            )
            tau = np.asarray(tau_flat).reshape(trajn, self.n)
            wbase = np.asarray(wbase_flat).reshape(trajn, 6)
        except (TypeError, ValueError):
            return self.rne_python(
                q_in, qd_in, qdd_in,
                gravity=gravity, fext=fext, base_wrench=base_wrench,
            )

        if base_wrench:
            if trajn == 1:
                return tau[0, :], wbase[0, :]
            else:
                return tau, wbase
        else:
            if trajn == 1:
                return tau[0, :]
            else:
                return tau

    def rne_python(
        self,
        Q: Any,
        QD: Any = None,
        QDD: Any = None,
        gravity: Any = None,
        fext: Any = None,
        debug: bool = False,
        base_wrench: bool = False,
    ) -> Any:
        """
        Compute inverse dynamics via recursive Newton-Euler formulation

        :param Q: Joint coordinates
        :param QD: Joint velocity
        :param QDD: Joint acceleration
        :param gravity: gravitational acceleration in the world frame,
            downwards gravitational force is equivalent to robot base
            acceleration upwards (positive); defaults to attribute of self
        :type gravity: array_like(3), optional
        :param fext: end-effector wrench, defaults to None
        :type fext: array-like(6), optional
        :param debug: print debug information to console, defaults to False
        :type debug: bool, optional
        :param base_wrench: compute the base wrench, defaults to False
        :type base_wrench: bool, optional
        :raises ValueError: for misshaped inputs
        :return: Joint force/torques
        :rtype: NumPy array

        Recursive Newton-Euler for standard or modified Denavit-Hartenberg notation.

        - ``rne_python(q, qd, qdd)`` where the arguments have shape (n,) where
          n is the number of robot joints.  The result has shape (n,).
        - ``rne_python(q, qd, qdd)`` where the arguments have shape (m,n)
          where n is the number of robot joints and where m is the number of
          steps in the joint trajectory.  The result has shape (m,n).
        - ``rne_python(p)`` where the input is a 1D array ``p`` = [q, qd, qdd]
          with shape (3n,), and the result has shape (n,).
        - ``rne_python(p)`` where the input is a 2D array ``p`` = [q, qd, qdd]
          with shape (m,3n) and the result has shape (m,n).

        .. note::
            - This is a pure Python implementation and slower than the .rne()
              which is written in C.
            - This version supports symbolic model parameters
            - Verified against MATLAB code

        .. seealso:: :func:`rne`
        """
        self._require_dynamics()

        if np.array_equal(self.base.A, np.eye(4)):
            base = None
        else:
            base = self.base.A

        def removesmall(x: Any) -> Any:
            return x

        n = self.n

        # dtype must reflect this *call's* symbolic-ness, not just the
        # model's: self.symbolic is a construction-time flag over the link
        # parameters, but Q/QD/QDD can be symbolic even for a robot built
        # entirely from numeric parameters (e.g. differentiating tau
        # symbolically w.r.t. q for a concrete, numeric-mass robot) -- see
        # rne.md issue 4. Using only self.symbolic here left rne_python()
        # allocating float64 arrays that crashed on the first symbolic
        # intermediate value, even though it's supposed to be the
        # always-works fallback DHRobot.rne() dispatches to.
        symbolic_call = (
            self.symbolic or _is_symbolic(Q) or _is_symbolic(QD) or _is_symbolic(QDD)
        )
        if symbolic_call:
            dtype = "O"
        else:
            dtype = None

        z0 = np.array([0, 0, 1], dtype=dtype)

        if gravity is None:
            gravity = self.gravity  # default gravity from the object
        else:
            gravity = getvector(gravity, 3)

        if fext is None:
            fext = np.zeros((6,), dtype=dtype)
        else:
            fext = getvector(fext, 6)

        if debug:
            print("grav", gravity)
            print("fext", fext)

        # unpack the joint coordinates and derivatives
        if Q is not None and QD is None and QDD is None:
            # single argument case
            Q = getmatrix(Q, (None, self.n * 3))
            q = Q[:, 0:n]
            qd = Q[:, n : 2 * n]
            qdd = Q[:, 2 * n :]

        else:
            # 3 argument case
            q = getmatrix(Q, (None, self.n))
            qd = getmatrix(QD, (None, self.n))
            qdd = getmatrix(QDD, (None, self.n))

        nk = q.shape[0]

        tau = np.zeros((nk, n), dtype=dtype)
        if base_wrench:
            # always 6 (a wrench), not n (joint count) -- previously used n,
            # which happened to work for 6-DOF robots by coincidence and
            # crashed with a shape mismatch for any other DOF count
            wbase = np.zeros((nk, 6), dtype=dtype)

        for k in range(nk):
            # take the k'th row of data
            q_k = q[k, :]
            qd_k = qd[k, :]
            qdd_k = qdd[k, :]

            if debug:
                print("q_k", q_k)
                print("qd_k", qd_k)
                print("qdd_k", qdd_k)
                print()

            # joint vector quantities stored columwise in matrix
            #  m suffix for matrix
            Fm = np.zeros((3, n), dtype=dtype)
            Nm = np.zeros((3, n), dtype=dtype)
            # if robot.issym
            #     pstarm = sym([]);
            # else
            #     pstarm = [];
            pstarm = np.zeros((3, n), dtype=dtype)
            Rm = []

            # rotate base velocity and acceleration into L1 frame
            # base has zero angular velocity
            w = np.zeros((3,), dtype=dtype)
            # base has zero angular acceleration
            wd = np.zeros((3,), dtype=dtype)
            vd = -gravity

            if base is not None:
                Rb = t2r(base).T
                w = Rb @ w
                wd = Rb @ wd
                # rotate the already-negated vd (was missing the negation --
                # this branch used to compute +Rb @ gravity while the
                # identity-base case above correctly used -gravity)
                vd = Rb @ vd

            # ----------------  initialize some variables ----------------- #

            for j in range(n):
                link = self.links[j]

                # compute the link rotation matrix
                if link.sigma == 0:
                    # revolute axis
                    Tj = link.A(q_k[j]).A
                    d = link.d
                else:
                    # prismatic
                    Tj = link.A(q_k[j]).A
                    d = (-q_k[j] if link.isflip else q_k[j]) + link.offset

                # compute pstar:
                #   O_{j-1} to O_j in {j}, negative inverse of link xform
                alpha = link.alpha
                if self.mdh:
                    pstar = np.r_[link.a, -d * sym.sin(alpha), d * sym.cos(alpha)]
                    # NOT baking base into Tj/pstar here (this block used to,
                    # before being removed): base rotation is already applied
                    # exactly once, to gravity/vd before this loop starts.
                    # Also folding it into Rm[0] here double-counted it --
                    # confirmed by tracing TwoLink(mdh=True)'s gravity-only
                    # case, where vd ended up rotated by the base twice.
                    # ne.c matches this: it only ever rotates gravity by the
                    # base (in the nanobind glue), never any per-link R.
                else:
                    pstar = np.r_[link.a, d * sym.sin(alpha), d * sym.cos(alpha)]

                # stash them for later
                Rm.append(t2r(Tj))
                pstarm[:, j] = pstar

            # -----------------  the forward recursion -------------------- #

            for j, link in enumerate(self.links):
                Rt = Rm[j].T  # transpose!!
                pstar = pstarm[:, j]
                r = link.r
                # a flipped joint moves in the negative direction of its axis
                zj = -z0 if link.isflip else z0

                # statement order is important here

                if self.mdh:
                    if link.isrevolute:
                        # revolute axis
                        w_ = Rt @ w + zj * qd_k[j]
                        wd_ = Rt @ wd + zj * qdd_k[j] + _cross(Rt @ w, zj * qd_k[j])
                        # Rt must distribute over the whole bracket, not just
                        # the first term -- matches ne.c's MODIFIED-DH branch,
                        # which does rot_trans_vect_mult() (= Rt @ ...) on the
                        # full OMEGADOT(j-1)xPSTAR + OMEGA(j-1)x(OMEGA(j-1)xPSTAR)
                        # + ACC(j-1) sum. The prismatic case below already has
                        # this right; this revolute case was missing the
                        # parentheses (and therefore wrong for any MDH robot).
                        vd_ = Rt @ (_cross(wd, pstar) + _cross(w, _cross(w, pstar)) + vd)
                    else:
                        # prismatic axis
                        w_ = Rt @ w
                        wd_ = Rt @ wd
                        vd_ = (
                            Rt @ (_cross(wd, pstar) + _cross(w, _cross(w, pstar)) + vd)
                            + 2 * _cross(Rt @ w, zj * qd_k[j])
                            + zj * qdd_k[j]
                        )
                    # trailing underscore means new value, update here
                    w = w_
                    wd = wd_
                    vd = vd_
                else:
                    if link.isrevolute:
                        # revolute axis
                        wd = Rt @ (wd + zj * qdd_k[j] + _cross(w, zj * qd_k[j]))
                        w = Rt @ (w + zj * qd_k[j])
                        vd = _cross(wd, pstar) + _cross(w, _cross(w, pstar)) + Rt @ vd
                    else:
                        # prismatic axis
                        w = Rt @ w
                        wd = Rt @ wd
                        vd = (
                            Rt @ (zj * qdd_k[j] + vd)
                            + _cross(wd, pstar)
                            + 2 * _cross(w, Rt @ zj * qd_k[j])
                            + _cross(w, _cross(w, pstar))
                        )

                vhat = _cross(wd, r) + _cross(w, _cross(w, r)) + vd
                Fm[:, j] = link.m * vhat
                Nm[:, j] = link.I @ wd + _cross(w, link.I @ w)

                if debug:
                    print("w:     ", removesmall(w))
                    print("wd:    ", removesmall(wd))
                    print("vd:    ", removesmall(vd))
                    print("vdbar: ", removesmall(vhat))
                    print()

            if debug:
                print("Fm\n", Fm)
                print("Nm\n", Nm)

            # -----------------  the backward recursion -------------------- #

            f = fext[:3]  # force/moments on end of arm
            nn = fext[3:]

            for j in range(n - 1, -1, -1):
                link = self.links[j]
                r = link.r
                zj = -z0 if link.isflip else z0  # as in the forward recursion

                #
                # order of these statements is important, since both
                # nn and f are functions of previous f.
                #
                if self.mdh:
                    if j == (n - 1):
                        R = np.eye(3, dtype=dtype)
                        pstar = np.zeros((3,), dtype=dtype)
                    else:
                        R = Rm[j + 1]
                        pstar = pstarm[:, j + 1]

                    f_ = R @ f + Fm[:, j]
                    nn_ = (
                        R @ nn
                        + _cross(pstar, R @ f)
                        # this link's own force acts through its own CoM
                        # offset r, not pstar (which is the offset to the
                        # *next* link's origin) -- matches ne.c's MODIFIED
                        # branch: vect_cross(&t2, R_COG(j), &F) uses R_COG(j)
                        # (this link's r), not PSTAR(j+1)
                        + _cross(r, Fm[:, j])
                        + Nm[:, j]
                    )
                    f = f_
                    nn = nn_

                else:
                    pstar = pstarm[:, j]
                    if j == (n - 1):
                        R = np.eye(3, dtype=dtype)
                    else:
                        R = Rm[j + 1]

                    nn = (
                        R @ (nn + _cross(R.T @ pstar, f))
                        + _cross(pstar + r, Fm[:, j])
                        + Nm[:, j]
                    )
                    f = R @ f + Fm[:, j]

                if debug:
                    print("f: ", removesmall(f))
                    print("n: ", removesmall(nn))

                R = Rm[j]
                if self.mdh:
                    if link.isrevolute:
                        # revolute axis
                        t = nn @ zj
                    else:
                        # prismatic
                        t = f @ zj
                else:
                    if link.isrevolute:
                        # revolute axis
                        t = nn @ (R.T @ zj)
                    else:
                        # prismatic
                        t = f @ (R.T @ zj)

                # add joint inertia and friction
                #  no Coulomb friction if model is symbolic
                tau[k, j] = (
                    t
                    + link.G**2 * link.Jm * qdd_k[j]
                    - link.friction(qd_k[j], coulomb=not symbolic_call)
                )
                if debug:
                    print(
                        f"j={j:}, G={link.G:}, Jm={link.Jm:},"
                        f" friction={link.friction(qd_k[j], coulomb=False):}"
                    )
                    print()

            # compute the base wrench and save it
            if base_wrench:
                R = Rm[0]
                nn = R @ nn
                f = R @ f
                wbase[k, :] = np.r_[f, nn]

        if base_wrench:
            if tau.shape[0] == 1:
                return tau.flatten(), wbase.flatten()
            else:
                return tau, wbase
        else:
            if tau.shape[0] == 1:
                return tau.flatten()
            else:
                return tau


class SerialLink(DHRobot):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warnings.warn(
            "SerialLink is deprecated, use DHRobot instead", DeprecationWarning
        )
        super().__init__(*args, **kwargs)


def _cross(a: Any, b: Any) -> Any:
    return np.r_[
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
    ]


if __name__ == "__main__":  # pragma nocover
    import roboticstoolbox as rtb

    # import spatialmath.base.symbolic as sym

    # planar = rtb.models.DH.Planar2()
    # J = puma.jacob0(puma.qn)
    # print(J)
    # print(puma.manipulability(puma.qn))
    # print(puma.manipulability(puma.qn, 'asada'))
    # tw, T0 = puma.twists(puma.qz)
    # print(planar)

    puma = rtb.models.DH.Puma560()
    print(puma)
    # print(puma.jacob0(puma.qn, analytical="eul"))
    # puma.base = None
    # print('base', puma.base)
    # print('tool', puma.tool)

    # print(puma.ets())

    # puma[2].flip = True
    # puma[3].offset = 1
    # puma[4].flip = True
    # puma[4].offset = -1
    # print(puma)
    # print(puma.ets())

    # print(puma.dyntable())
