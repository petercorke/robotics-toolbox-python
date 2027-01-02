"""
URDF <dynamics damping="d" friction="f"/> gives a joint torque d*qd + f*sign(qd):
damping is viscous (Link.B) and friction is Coulomb (Link.Tc).
"""

import io

import numpy.testing as nt

import roboticstoolbox as rtb
from roboticstoolbox.models.URDF.URDFRobot import URDF_file

URDF = """<robot name="one_link"><link name="base"/>
<link name="arm"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="j1" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
<limit lower="-3" upper="3" effort="10" velocity="5"/><dynamics damping="0.5" friction="0.2"/></joint></robot>"""


def _robot():
    return rtb.Robot(URDF_file(io.StringIO(URDF))[0])


def test_damping_is_viscous_and_friction_is_coulomb():
    link = _robot().links[1]
    nt.assert_allclose(link.B, 0.5)
    nt.assert_allclose(link.Tc, [0.2, -0.2])


def test_rne_friction_torque():
    robot = _robot()
    nt.assert_allclose(robot.rne([0.0], [1.5], [0.0]), [0.95])
    nt.assert_allclose(robot.rne([0.0], [-1.5], [0.0]), [-0.95])
