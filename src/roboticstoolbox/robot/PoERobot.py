
from __future__ import annotations

from typing import Any

# PoERobot
import numpy as np
from ansitable import ANSITable, Column
from spatialmath import SE3, Twist3
from spatialmath.base import skew

from roboticstoolbox.ets.ET import ET
from roboticstoolbox.ets.ETS import ETS
from roboticstoolbox.robot.Link import Link
from roboticstoolbox.robot.Robot import Robot
from roboticstoolbox.tools.params import rtb_get_param
from roboticstoolbox.tools.types import ArrayLike


class PoELink(Link):
    """
    Product of exponential link class

    This is a subclass of the base Link class.

    .. seealso:: :class:`Link`
    """

    def __init__(self, twist: Any, name: str | None = None) -> None:
        # get ETS of the link in the world frame, given by its twist
        ets = self._ets_world(twist)

        # initialize the link with its world frame ETS
        super().__init__(ets)
        self.S = Twist3(twist)
        self.name = name if name is not None else ""

    def __repr__(self) -> str:
        s = f"PoELink({np.array2string(self.S.S, separator=',')}"
        if self.name:
            s += f', name="{self.name}"'
        s += ")"
        return s

    def __str__(self) -> str:
        s = f"{self.__class__.__name__}[twist={self.S}"
        if self.name is not None:
            s += f', name="{self.name}"'
        s += "]"
        return s

    def _ets_world(self, twist: Twist3) -> ETS:
        """
        Convert twist to its corresponding ETS

        This method obtains an SE3 object that corresponds to a given twist and
        returns its ETS in the world frame.

        :param twist: given twist as Twist3 object

        .. rubric:: References

        - D. Huczala, T. Kot, J. Mlotek, J. Suder and M. Pfurner, *An Automated
          Conversion Between Selected Robot Kinematic Representations*, ICCMA 2022,
          Luxembourg, doi: 10.1109/ICCMA56665.2022.10011595

        """

        # set base of the robot to the origin
        base = SE3()
        # get screw axis components
        w = twist.w
        v = twist.v

        if isinstance(self, PoEPrismatic):
            # get the prismatic axis's directional vector component
            a_vec = v
            # vector of the x-axis (default to origin's n vector)
            n_vec = base.n
            # set point on screw axis to origin (prismatic joint has no moment)
            t_vec = base.t

        elif isinstance(self, PoERevolute):
            # get the nearest point of the screw axis closest to the origin
            principal_point = np.cross(w, v)

            # get vector of the x-axis
            if np.isclose(np.linalg.norm(principal_point), 0.0):  # the points are
                # coincident
                n_vec = base.n
            else:  # along the direction to principal point
                n_vec = principal_point / np.linalg.norm(principal_point)

            # get the revolute axis directional vector component
            a_vec = w
            # point on screw axis
            t_vec = principal_point

        else:  # not a joint
            n_vec = base.n
            a_vec = base.a
            t_vec = v

        o_vec = np.cross(a_vec, n_vec)
        if np.isclose(np.linalg.norm(o_vec), 0.0):
            # The default x direction can be parallel to the screw axis.
            o_vec = np.cross(a_vec, base.o)

        # construct transform from obtained vectors
        twist_as_SE3 = SE3.OA(o_vec, a_vec)
        twist_as_SE3.t = t_vec
        # get RPY parameters
        rpy = twist_as_SE3.rpy()

        # prepare list of ETs, due to RPY convention the RPY order is reversed
        et_list = [
            ET.tx(twist_as_SE3.t[0]),
            ET.ty(twist_as_SE3.t[1]),
            ET.tz(twist_as_SE3.t[2]),
            ET.Rz(rpy[2]),
            ET.Ry(rpy[1]),
            ET.Rx(rpy[0]),
        ]
        # remove ETs with empty transform (param=None means joint variable, skip)
        et_list = [et for et in et_list if et.param is None or not np.isclose(et.param, 0.0)]

        # assign joint variable at the end of list (if the frame is not base or tool
        # frame)
        if isinstance(self, PoEPrismatic):
            et_list.append(ET.tz())
        elif isinstance(self, PoERevolute):
            et_list.append(ET.Rz())

        return ETS(et_list)


class PoERevolute(PoELink):
    def __init__(self, axis: Any, point: Any, **kwargs: Any) -> None:
        """
        Construct revolute product of exponential link

        :param axis: axis of rotation
        :type axis: array_like(3)
        :param point: point on axis of rotation
        :type point: array_like(3)

        Construct a link and revolute joint for a PoE Robot.

        .. seealso:: :class:`Link` :class:`Robot`
        """

        super().__init__(Twist3.UnitRevolute(axis, point), **kwargs)


class PoEPrismatic(PoELink):
    def __init__(self, axis: Any, **kwargs: Any) -> None:
        """
        Construct prismatic product of exponential link

        :param axis: direction of motion
        :type axis: array_like(3)

        Construct a link and prismatic joint for a PoE Robot.

        .. seealso:: :class:`Link` :class:`Robot`
        """
        super().__init__(Twist3.UnitPrismatic(axis), **kwargs)


class PoERobot(Robot):
    def __init__(self, links: Any, T0: Any, **kwargs: Any) -> None:
        """
        Product of exponential robot class

        :param links: robot links
        :type links: list of ``PoELink``
        :param T0: end effector pose for zero joint coordinates
        :type T0: SE3

        This is a subclass of the abstract base Robot class that provides
        only forward kinematics and world-frame Jacobian.

        .. seealso:: :class:`PoEPrismatic` :class:`PoERevolute`
        """

        # add base link and end-effector link
        links.insert(0, PoELink(Twist3()))
        links.append(PoELink(T0.twist()))

        super().__init__(links, **kwargs)
        self.T0 = T0

        # update ETS according to the given links order (in PoELink their ETS is
        # given WITH relation to base frame, NOT to previous joint's ETS)
        self._update_ets()

    @property
    def links(self) -> list[PoELink]:
        return self._links

    def __str__(self) -> str:
        """
        Pretty prints the PoE Model of the robot.

        :returns: Pretty print of the robot model

        The table of screw axes and the home pose is the one given by
        :meth:`table`.
        """
        unicode = rtb_get_param("unicode")
        border = "thin" if unicode else "ascii"

        s = f"{self._class_label()}: {self.name}"
        if self.manufacturer is not None and len(self.manufacturer) > 0:
            s += f" (by {self.manufacturer})"
        s += f", {self.n} joints ({self.structure}), product of exponentials\n"

        s += str(self.table(border))

        # show named configurations
        s += self.configurations_str(border=border)

        return s

    def table(self, border: str | None = None) -> ANSITable:
        """
        Table of the screw axes and the home pose

        :param border: border style of the table, any style known to
            ``ansitable``, for example ``"ascii"``, ``"thin"`` or ``"thick"``.
            Defaults to ``"thin"`` if the ``unicode`` parameter is set, else
            ``"ascii"``, as used by ``print(robot)``.
        :returns: table of the screw axes, one row per joint, then the home pose

        The table has one row per joint, giving the joint's type and its screw
        axis in the base frame, as shown by ``print(robot)``: the unit
        direction of the axis and, for a revolute joint, the point on the axis
        closest to the origin. The axis of a prismatic joint has a direction
        but no fixed point, so its point is left blank.

        The last row is the home pose ``T0``, the end-effector pose when all
        the joint coordinates are zero, as roll-pitch-yaw angles in degrees
        (XYZ order) and a translation. A horizontal rule separates it from the
        joints in the text table.

        The returned object can be printed as a table with a text border, or
        rendered in a markup format by its methods such as ``markdown()``,
        ``latex()``, ``html()`` or ``rest()``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> from roboticstoolbox import PoERobot, PoERevolute, PoEPrismatic
            >>> from spatialmath import SE3
            >>> link1 = PoERevolute([0, 0, 1], [0, 0, 0])
            >>> link2 = PoERevolute([0, 1, 0], [0, 0, 0.2])
            >>> link3 = PoEPrismatic([0, 1, 0])
            >>> robot = PoERobot([link1, link2, link3], SE3.Trans(0.3, 0, 0.5))
            >>> print(robot.table())
            >>> robot.table().markdown()

        .. versionadded:: 1.5.1
        """

        if border is None:
            border = "thin" if rtb_get_param("unicode") else "ascii"

        def vec(v: ArrayLike, unit: str = "") -> str:
            # 4 significant figures, as for the DH parameters, with rounding
            # error and -0 shown as 0
            a = np.where(np.abs(v) < 1e-12, 0.0, v) + 0.0
            return ", ".join(f"{x:.4g}{unit}" for x in a)

        table = ANSITable(
            Column("joint", headalign="^", colalign=">"),
            Column("type", headalign="^", colalign="<"),
            Column("direction", headalign="^", colalign="<"),
            Column("point", headalign="^", colalign="<"),
            border=border,
        )

        # the first link is the base and the last link is the end effector,
        # neither of them has a joint
        for j, link in enumerate(self.links[1:-1]):
            S = link.S
            if link.isrevolute:
                # unit revolute twist: w is the direction of the axis, and
                # the pole is the point on the axis closest to the origin
                table.row(f"q{j + 1}", "revolute", vec(S.w), vec(S.pole))
            else:
                # unit prismatic twist: w is zero and v is the direction
                table.row(f"q{j + 1}", "prismatic", vec(S.v), "")

        table.rule()
        T0 = self.T0
        table.row(
            "T0",
            "home pose",
            "rpy/xyz = " + vec(T0.rpy(unit="deg", order="xyz"), unit="\u00b0"),
            "t = " + vec(T0.t),
        )

        return table

    def __repr__(self) -> str:
        s = "PoERobot([\n"
        s += "\n".join(["    " + repr(link) + "," for link in self])
        s += "\n    ],\n"
        s += f"    T0=SE3({np.array_repr(self.T0.A)}),\n"
        s += f'    name="{self.name}",\n'
        s += ")"
        return s

    def nbranches(self) -> Any:  # type: ignore[override]
        return 0

    def fkine(self, q: Any) -> Any:  # type: ignore[override]
        """
        Forward kinematics

        :param q: joint configuration
        :type q: array_like(n)
        :return: end effector pose
        :rtype: SE3
        """
        T = None
        for i in range(self.n):
            if T is None:
                T = self.links[i + 1].S.exp(q[i])
            else:
                T *= self.links[i + 1].S.exp(q[i])

        return T * self.T0

        # T = reduce(lambda x, y: x * y,
        #           [link.A(qk) for link, qk in zip(self, q)])

    def jacob0(self, q: Any) -> Any:  # type: ignore[override]
        """
        Jacobian in world frame

        :param q: joint configuration
        :type q: array_like(n)
        :return: Jacobian matrix
        :rtype: ndarray(6,n)
        """
        columns = []
        T = SE3()
        for i in range(self.n):
            columns.append(T.Ad() @ self.links[i + 1].S.S)
            T *= self.links[i + 1].S.exp(q[i])
        T *= self.T0
        J = np.column_stack(columns)

        # convert Jacobian from velocity twist to spatial velocity
        Jsv = np.eye(6)
        Jsv[:3, 3:] = -skew(T.t)
        return Jsv @ J

    def jacobe(self, q: Any) -> Any:  # type: ignore[override]
        """
        Jacobian in end-effector frame

        :param q: joint configuration
        :type q: array_like(n)
        :return: Jacobian matrix
        :rtype: ndarray(6,n)
        """
        columns = []
        T = SE3()
        for i in range(self.n):
            columns.append(T.Ad() @ self.links[i + 1].S.S)
            T *= self.links[i + 1].S.exp(q[i])
        T *= self.T0
        J = np.column_stack(columns)

        # convert velocity twist from world frame to EE frame
        return T.inv().Ad() @ J

    def _update_ets(self) -> None:
        """
        Updates ETS of links when PoERobot is initialized according to joint order

        By default, PoE representation specifies twists in relation to the base frame
        of a robot. Since the PoELinks are initialized prior to PoERobot, their ETS is
        given in the base frame, not in relation between links. This method creates
        partial transforms between links and obtains new ETSs that respect the links
        order.
        """

        # initialize transformations between joints from joint 1 to ee, related to
        # the world (base) frame
        twist_as_SE3_world = [SE3(link.Ts if link.Ts is not None else np.eye(4)) for link in self.links]

        # update the ee since its twist can provide transform with different x-, y-axes
        twist_as_SE3_world[-1] = self.T0

        # initialize partial transforms
        twist_as_SE3_partial = [SE3()] * (self.n + 2)

        # get partial transforms between links
        for i in reversed(range(1, self.n + 2)):
            twist_as_SE3_partial[i] = (
                twist_as_SE3_world[i - 1].inv() * twist_as_SE3_world[i]
            )

        # prepare ET sequence
        for i, tf in enumerate(twist_as_SE3_partial):
            # get RPY parameters
            rpy = tf.rpy()

            # prepare list of ETs, due to RPY convention the RPY order is reversed
            et_list = [
                ET.tx(tf.t[0]),
                ET.ty(tf.t[1]),
                ET.tz(tf.t[2]),
                ET.Rz(rpy[2]),
                ET.Ry(rpy[1]),
                ET.Rx(rpy[0]),
            ]
            # remove ETs with empty transform
            et_list = [et for et in et_list if et.param is None or not np.isclose(et.param, 0.0)]

            # assign joint variable with corresponding index
            if self.links[i].isrevolute:
                et_list.append(ET.Rz(jindex=i - 1))
            elif self.links[i].isprismatic:
                et_list.append(ET.tz(jindex=i - 1))

            # update the ETS for given link
            self.links[i].ets = ETS(et_list)


if __name__ == "__main__":  # pragma nocover
    T0 = SE3.Trans(2, 0, 0)

    # rotate about z-axis, through (0,0,0)
    link1 = PoERevolute([0, 0, 1], [0, 0, 0], name="foo")
    # rotate about z-axis, through (1,0,0)
    link2 = PoERevolute([0, 0, 1], [1, 0, 0])
    # end-effector pose when q=[0,0]
    TE0 = SE3.Trans(2, 0, 0)

    print(repr(link1))
    print(link1)

    robot = PoERobot([link1, link2], T0)

    q = [0, np.pi / 2]
    # q = [0, 0]

    # robot.fkine(q).printline()
    # print(robot.jacob0(q))
    # print(robot.jacobe(q))
    print(repr(robot))
    print(robot)
