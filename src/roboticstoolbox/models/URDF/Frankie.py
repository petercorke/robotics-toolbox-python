
from __future__ import annotations

#!/usr/bin/env python
import numpy as np
from spatialmath import SE3

from roboticstoolbox.models.URDF.URDFRobot import URDFRobot


class Frankie(URDFRobot):
    """
    Class that imports a Frankie URDF model

    ``Frankie()`` is a class which imports a Frankie robot definition
    from a URDF file.  The model describes its kinematic and graphical
    characteristics.

    The model is a mobile manipulator: a non-holonomic base (rotation about the
    vertical axis, joint 0, then translation along its x-axis, joint 1) carrying
    a Franka Emika Panda arm (joints 2 to 8), 9 joints in all.  For an
    omnidirectional base see :class:`~roboticstoolbox.models.URDF.FrankieOmni.FrankieOmni`.

    .. runblock:: pycon

        >>> import roboticstoolbox as rtb
        >>> robot = rtb.models.URDF.Frankie()
        >>> print(robot)

    Defined joint configurations are:

    - qz, zero joint angle configuration, 'L' shaped configuration
    - qr, vertical 'READY' configuration

    It is loaded from the bundled ``qut_frankie_description`` xacro, which has
    no inertial data, so the dynamics methods (:meth:`rne`, :meth:`inertia`,
    :meth:`gravload`) raise ``ValueError``.  See the wiki's `Panda models
    <https://github.com/petercorke/robotics-toolbox-python/wiki/Panda-models>`_
    page.

    .. versionchanged:: 1.5.1
        Restored the mobile base.  Since 1.5.0 this was just a Panda arm, with 7
        joints and no base, which broke the holistic mobile manipulation examples.

    .. codeauthor:: Jesse Haviland
    .. sectionauthor:: Peter Corke
    """

    def __init__(self) -> None:
        super().__init__(
            "qut_frankie_description/robots/frankie_arm_hand.urdf.xacro",
            manufacturer="Franka Emika",
            gripper_link_index=12,
        )

        self.grippers[0].tool = SE3(0, 0, 0.1034)

        self.qdlim = np.array(
            [4.0, 4.0, 2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100, 3.0, 3.0]
        )

        self.qr = np.array([0, 0, 0, -0.3, 0, -2.2, 0, 2.0, np.pi / 4])
        self.qz = np.zeros(9)

        self.addconfiguration("qr", self.qr)
        self.addconfiguration("qz", self.qz)


if __name__ == "__main__":  # pragma nocover
    robot = Frankie()
    print(robot)

    for link in robot.links:
        print(link.name)
        print(link.isjoint)
        print(len(link.collision))

    print()

    for link in robot.grippers[0].links:
        print(link.name)
        print(link.isjoint)
        print(len(link.collision))
