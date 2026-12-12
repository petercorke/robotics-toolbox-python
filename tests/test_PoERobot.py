"""
@author: Daniel Huczala
"""

import unittest
import numpy.testing as nt
import numpy as np
from roboticstoolbox import Robot, PoERobot, PoERevolute, PoEPrismatic
from spatialmath import SE3
from spatialmath.base import trnorm


class TestPoERobot(unittest.TestCase):
    def test_poe2ets_conversion(self):
        # 2RPR standard structure
        link1 = PoERevolute([0, 0, 1], [0, 0, 0])
        link2 = PoERevolute([0, 1, 0], [0, 0, 0.2])
        link3 = PoEPrismatic([0, 1, 0])
        link4 = PoERevolute([0, -1, 0], [0.2, 0, 0.5])
        tool = SE3(
            np.array([[1, 0, 0, 0.3], [0, 0, -1, 0], [0, 1, 0, 0.5], [0, 0, 0, 1]])
        )

        r = PoERobot([link1, link2, link3, link4], tool)
        r_as_ets = Robot(r.ets())

        q = [-1.3, 0, 2.5, -1.7]

        # test fkine
        nt.assert_almost_equal(r.fkine(q).A, r_as_ets.fkine(q).A)

        # test jacobians
        nt.assert_almost_equal(r.jacob0(q), r_as_ets.jacob0(q))
        nt.assert_almost_equal(r.jacobe(q), r_as_ets.jacobe(q))

        #########################
        # 3RP arbitrary structure
        link1a = PoERevolute([0, 0, 1], [0, 0, 0])

        w = [-0.635, 0.495, 0.592]
        w = w / np.linalg.norm(w)
        p = [-0.152, -0.023, -0.144]
        link2a = PoERevolute(w, p)

        w = [-0.280, 0.790, 0.544]
        w = w / np.linalg.norm(w)
        p = [-0.300, -0.003, -0.150]
        link3a = PoERevolute(w, p)

        w = [-0.280, 0.790, 0.544]
        w = w / np.linalg.norm(w)
        link4a = PoEPrismatic(w)

        toola = np.array(
            [
                [0.2535, -0.5986, 0.7599, 0.2938],
                [-0.8063, 0.3032, 0.5078, -0.0005749],
                [-0.5344, -0.7414, -0.4058, 0.08402],
                [0, 0, 0, 1],
            ]
        )
        toola = SE3(trnorm(toola))

        ra = PoERobot([link1a, link2a, link3a, link4a], toola)
        ra_as_ets = Robot(ra.ets())

        qa = [-1.3, -0.4, 2.5, -1.7]

        # test fkine
        nt.assert_almost_equal(ra.fkine(qa).A, ra_as_ets.fkine(qa).A)

        # test jacobians
        nt.assert_almost_equal(ra.jacob0(qa), ra_as_ets.jacob0(qa))
        nt.assert_almost_equal(ra.jacobe(qa), ra_as_ets.jacobe(qa))

    def test_table(self):
        from ansitable import ANSITable

        # RRP: revolute axes through and off the origin, then a prismatic axis
        link1 = PoERevolute([0, 0, 1], [0, 0, 0])
        link2 = PoERevolute([0, 1, 0], [0.2, 0.5, 0.3])
        link3 = PoEPrismatic([0, 1, 0])
        T0 = SE3.Trans(0.3, 0, 0.5)
        robot = PoERobot([link1, link2, link3], T0)

        # the table is the one that print(robot) shows
        table = robot.table()
        self.assertIsInstance(table, ANSITable)
        self.assertIn(str(table), str(robot))

        # header row, separator row, one row per joint, then the home pose
        # (markdown has no rule between the joints and the home pose)
        md = table.markdown()
        lines = [line for line in md.splitlines() if line.strip()]
        self.assertEqual(len(lines), robot.n + 3)
        rows = [
            [cell.strip() for cell in line.strip()[1:-1].split("|")]
            for line in lines[2:]
        ]
        self.assertEqual(rows[0], ["q1", "revolute", "0, 0, 1", "0, 0, 0"])
        # the point on the axis closest to the origin, not the point given
        self.assertEqual(rows[1], ["q2", "revolute", "0, 1, 0", "0.2, 0, 0.3"])
        self.assertEqual(rows[2], ["q3", "prismatic", "0, 1, 0", ""])
        self.assertEqual(
            rows[3], ["T0", "home pose", "rpy/xyz = 0\u00b0, 0\u00b0, 0\u00b0", "t = 0.3, 0, 0.5"]
        )

        # ASCII border has no Unicode box-drawing characters
        s = str(robot.table(border="ascii"))
        self.assertFalse(any("\u2500" <= c <= "\u257f" for c in s))


if __name__ == "__main__":
    unittest.main()
