"""
URDF joints whose axis is not along x, y or z.

The joint has to turn about, or slide along, the axis given in the file, and the
frame of the child link has to stay where the URDF puts it: at the origin of the
joint, moved by the joint and nothing else.
"""

import io
import unittest

import numpy as np
import numpy.testing as nt
from spatialmath import SE3

import roboticstoolbox as rtb
from roboticstoolbox.models.URDF.URDFRobot import URDF_file

TEMPLATE = """<?xml version="1.0"?>
<robot name="tilted">
  <link name="base"/>
  <link name="arm">
    <inertial>
      <origin xyz="0.1 0.2 0.3" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="1" iyy="2" izz="3" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="tool"/>
  <joint name="j1" type="{kind}">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0.1 0.2 0.3" rpy="0.3 0.5 -2"/>
    <axis xyz="{axis}"/>
    <limit lower="-1" upper="2" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="fixed">
    <parent link="arm"/>
    <child link="tool"/>
    <origin xyz="0 0.4 0" rpy="0.2 0 0"/>
  </joint>
</robot>
"""

ORIGIN = SE3(0.1, 0.2, 0.3) * SE3.RPY(0.3, 0.5, -2)
TOOL = SE3(0, 0.4, 0) * SE3.Rx(0.2)

# the last three are aligned up to rounding, as CAD programs export them
AXES = [
    [0.638404, 0, -0.769701],
    [1, 1, 0],
    [-0.48, 0.6, 0.64],
    [1e-9, 0, 1],
    [0, 1e-9, -1],
    [1, 0, -1e-17],
]


def robot(axis, kind):
    text = TEMPLATE.format(axis=" ".join(str(x) for x in axis), kind=kind)
    links, _, _ = URDF_file(io.StringIO(text))
    return rtb.Robot(links)


class TestURDFTiltedAxis(unittest.TestCase):
    def test_revolute(self):
        for axis in AXES:
            r = robot(axis, "revolute")
            for q in (0.0, 0.7, -0.9):
                arm = ORIGIN * SE3.AngleAxis(q, axis)
                with self.subTest(axis=axis, q=q):
                    nt.assert_allclose(r.fkine([q], end="arm").A, arm.A, atol=1e-8)
                    nt.assert_allclose(
                        r.fkine([q], end="tool").A, (arm * TOOL).A, atol=1e-8
                    )
                    # the angular velocity is along the joint axis
                    unit = np.array(axis) / np.linalg.norm(axis)
                    nt.assert_allclose(
                        r.jacob0([q], end="tool")[3:, 0], ORIGIN.R @ unit, atol=1e-8
                    )

    def test_prismatic(self):
        for axis in AXES:
            r = robot(axis, "prismatic")
            unit = np.array(axis) / np.linalg.norm(axis)
            for q in (0.0, 0.7, -0.9):
                with self.subTest(axis=axis, q=q):
                    nt.assert_allclose(
                        r.fkine([q], end="arm").A,
                        (ORIGIN * SE3(*(q * unit))).A,
                        atol=1e-8,
                    )

    def test_joint_and_link_properties(self):
        r = robot([1, 1, 0], "revolute")
        self.assertEqual(r.n, 1)
        nt.assert_allclose(r.qlim, [[-1], [2]])
        # mass and inertia stay in the frame of the link
        nt.assert_allclose(r["arm"].r, [0.1, 0.2, 0.3])
        nt.assert_allclose(r["arm"].I, np.diag([1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
