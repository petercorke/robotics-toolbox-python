#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Peter Corke
"""

import roboticstoolbox.tools.trajectory as tr
from roboticstoolbox import xplot
import numpy as np
import numpy.testing as nt
import matplotlib.pyplot as plt
import unittest
from spatialmath import SE3
from math import pi

_eps = np.finfo(np.float64).eps


class TestTrajectory(unittest.TestCase):
    def test_scalar_plot_time_origin(self) -> None:
        elapsed = np.linspace(0, 3, 13)
        for generator in (tr.quintic, tr.trapezoidal):
            for start in (-5, -1, 5):
                with self.subTest(generator=generator.__name__, start=start):
                    times = elapsed + start
                    trajectory = generator(0, 1, times)
                    try:
                        trajectory.plot()
                        axes = plt.gcf().axes
                        for axis in axes:
                            nt.assert_allclose(axis.get_xlim(), [start, start + 3])
                        for axis, values in zip(
                            axes[1:], (trajectory.qd, trajectory.qdd)
                        ):
                            nt.assert_array_equal(axis.lines[0].get_xdata(), times)
                            nt.assert_array_equal(axis.lines[0].get_ydata(), values)
                        if generator is tr.trapezoidal:
                            # A three-second default profile blends for one second.
                            for line, samples, color in (
                                (axes[0].lines[0], slice(0, 5), "red"),
                                (axes[0].lines[1], slice(5, 9), "green"),
                                (axes[0].lines[3], slice(9, 13), "blue"),
                            ):
                                self.assertEqual(line.get_color(), color)
                                nt.assert_array_equal(line.get_xdata(), times[samples])
                                nt.assert_array_equal(
                                    line.get_ydata(), trajectory.q[samples]
                                )
                        else:
                            nt.assert_array_equal(axes[0].lines[0].get_xdata(), times)
                            nt.assert_array_equal(
                                axes[0].lines[0].get_ydata(), trajectory.q
                            )
                    finally:
                        plt.close(plt.gcf())

    def test_quintic_time_origin(self) -> None:
        elapsed = np.linspace(0, 2, 9)
        expected = tr.quintic(0, 1, elapsed, qd0=0.2, qdf=-0.1)
        for start in (-5, 5):
            with self.subTest(start=start):
                times = elapsed + start
                actual = tr.quintic(0, 1, times, qd0=0.2, qdf=-0.1)
                nt.assert_array_equal(actual.t, times)
                self.assertTrue(actual.istime)
                nt.assert_allclose(actual.q[[0, -1]], [0, 1], atol=1e-12)
                nt.assert_allclose(actual.qd[[0, -1]], [0.2, -0.1], atol=1e-12)
                for field in ("q", "qd", "qdd"):
                    nt.assert_allclose(
                        getattr(actual, field), getattr(expected, field), atol=1e-12
                    )

    def test_trapezoidal_time_origin(self) -> None:
        elapsed = np.linspace(0, 2, 9)
        for start in (-5, 5):
            for velocity in (None, 0.75):
                with self.subTest(start=start, velocity=velocity):
                    times = elapsed + start
                    expected = tr.trapezoidal(0, 1, elapsed, V=velocity)
                    actual = tr.trapezoidal(0, 1, times, V=velocity)
                    nt.assert_array_equal(actual.t, times)
                    self.assertTrue(actual.istime)
                    self.assertAlmostEqual(actual.tblend, expected.tblend)
                    nt.assert_allclose(actual.q[[0, -1]], [0, 1], atol=1e-12)
                    for field in ("q", "qd", "qdd"):
                        nt.assert_allclose(
                            getattr(actual, field), getattr(expected, field), atol=1e-12
                        )

    def test_trapezoidal_zero_blend_velocity_boundary(self) -> None:
        for q0, qf in ((0.0, 1.0), (1.0, 0.0)):
            with self.subTest(q0=q0, qf=qf):
                trajectory = tr.trapezoidal(q0, qf, np.array([0.0, 0.5, 1.0]), V=1.0)

                self.assertEqual(trajectory.tblend, 0.0)
                nt.assert_allclose(trajectory.q, [q0, 0.5, qf])
                nt.assert_allclose(trajectory.qd, np.full(3, qf - q0))
                nt.assert_allclose(trajectory.qdd, np.zeros(3))

    def test_mtraj_time_origin(self) -> None:
        elapsed = np.linspace(0, 2, 9)
        for generator in (tr.quintic, tr.trapezoidal):
            with self.subTest(generator=generator.__name__):
                expected = tr.mtraj(generator, [0, 2], [1, -1], elapsed)
                actual = tr.mtraj(generator, [0, 2], [1, -1], elapsed + 5)
                nt.assert_array_equal(actual.t, elapsed + 5)
                for field in ("q", "qd", "qdd"):
                    nt.assert_allclose(
                        getattr(actual, field), getattr(expected, field), atol=1e-12
                    )

    def test_quintic(self):
        s1 = 1
        s2 = 2
        # no boundary conditions

        tg = tr.quintic(s1, s2, 11)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertTrue(np.all(np.diff(s) > 0))  # output is monotonic
        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)
        self.assertAlmostEqual(s[5], 1.5)

        self.assertTrue(np.all(sd >= -10 * _eps))  # velocity is >= 0
        self.assertAlmostEqual(sd[0], 0)
        self.assertAlmostEqual(sd[-1], 0)

        self.assertAlmostEqual(sdd[0], 0)
        self.assertAlmostEqual(sdd[5], 0)
        self.assertAlmostEqual(sdd[-1], 0)
        self.assertAlmostEqual(sum(sdd), 0)

        # time vector version
        t = np.linspace(0, 1, 11)

        tg = tr.quintic(s1, s2, t)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertTrue(np.all(np.diff(s) > 0))  # output is monotonic
        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)
        self.assertAlmostEqual(s[5], 1.5)

        # velocity is >= 0, some numeric issues hence the possible small
        # negative allowance
        self.assertTrue(np.all(sd >= -1000 * _eps))
        self.assertAlmostEqual(sd[0], 0)
        self.assertAlmostEqual(sd[-1], 0)

        self.assertAlmostEqual(sdd[0], 0)
        self.assertAlmostEqual(sdd[5], 0)
        self.assertAlmostEqual(sdd[-1], 0)
        self.assertAlmostEqual(sum(sdd), 0)

        # boundary conditions
        tg = tr.quintic(s1, s2, 11, -1, 1)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)

        self.assertAlmostEqual(sd[0], -1)
        self.assertAlmostEqual(sd[-1], 1)

        self.assertAlmostEqual(sdd[0], 0)
        self.assertAlmostEqual(sdd[-1], 0)

        with self.assertRaises(TypeError):
            tr.quintic(s1, s2, "not time")

    def test_quintic_plot(self):
        t = tr.quintic(0, 1, 50)
        t.plot()

        t = tr.quintic(0, 1, np.linspace(0, 1, 50))
        t.plot()

    def test_trapezoidal(self):
        s1 = 1.0
        s2 = 2.0

        # no boundary conditions

        tg = tr.trapezoidal(s1, s2, 11)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertTrue(np.all(np.diff(s) > 0))  # output is monotonic
        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)
        self.assertAlmostEqual(s[5], 1.5)

        self.assertTrue(np.all(sd >= -10 * _eps))  # velocity is >= 0
        self.assertAlmostEqual(sd[0], 0)
        self.assertAlmostEqual(sd[-1], 0)

        self.assertAlmostEqual(np.sum(sdd), 0)

        # time vector version
        t = np.linspace(0, 1, 11)

        tg = tr.trapezoidal(s1, s2, t)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertTrue(np.all(np.diff(s) > 0))  # output is monotonic
        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)
        self.assertAlmostEqual(s[5], 1.5)

        self.assertTrue(np.all(sd >= -10 * _eps))  # velocity is >= 0
        self.assertAlmostEqual(sd[0], 0)
        self.assertAlmostEqual(sd[-1], 0)

        self.assertAlmostEqual(np.sum(sdd), 0)

        # specify velocity
        tg = tr.trapezoidal(s1, s2, 11, 0.2)
        s = tg.s
        sd = tg.sd
        sdd = tg.sdd

        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(s[-1], s2)

        self.assertAlmostEqual(sd[5], 0.2)

        with self.assertRaises(TypeError):
            tr.trapezoidal(s1, s2, "not time")

        with self.assertRaises(ValueError):
            tr.trapezoidal(s1, s2, t, V=0.000000001)

        with self.assertRaises(ValueError):
            tr.trapezoidal(s1, s2, t, V=10000000000000000000)

    def test_trapezoidal_plot(self):
        t = tr.trapezoidal(0, 1, 50)
        t.plot()
        t = tr.trapezoidal(0, 1, np.linspace(0, 1, 50))
        t.plot()

    def test_plot(self):
        # 6 joints is special
        q1 = np.r_[1, 2, 3, 4, 5, 6]
        q2 = -q1
        q = tr.jtraj(q1, q2, 50)
        xplot(q.s, block=False)

        # 4 joints
        q1 = np.r_[1, 2, 3, 4]
        q2 = -q1
        q = tr.jtraj(q1, q2, 50)
        xplot(q.s, block=False)

    def test_jtraj_sample_count_time(self):
        # with a number of samples, time runs from 0 to 1
        q0 = np.r_[1, 2, 3]
        qf = np.r_[-1, 4, 2]
        tg = tr.jtraj(q0, qf, 50)
        nt.assert_array_almost_equal(tg.t, np.linspace(0, 1, 50))

        # and the velocity is the slope of the position over that time
        slope = np.gradient(tg.q, tg.t, axis=0)
        nt.assert_allclose(tg.qd[1:-1], slope[1:-1], atol=0.02)

    def test_ctraj(self):
        # unit testing ctraj with T0 and T1 and N
        T0 = SE3(1, 2, 3)
        T1 = SE3(-1, -2, -3)

        T = tr.ctraj(T0, T1, 3)
        self.assertEqual(len(T), 3)
        nt.assert_array_almost_equal(T[0].A, T0.A)
        nt.assert_array_almost_equal(T[2].A, T1.A)
        nt.assert_array_almost_equal(T[1].A, SE3().A)

        # unit testing ctraj with T0 and T1 and S[i]
        T = tr.ctraj(T0, T1, [1, 0, 0.5])
        self.assertEqual(len(T), 3)

        nt.assert_array_almost_equal(T[0].A, T1.A)
        nt.assert_array_almost_equal(T[1].A, T0.A)
        nt.assert_array_almost_equal(T[2].A, SE3().A)

        T0 = SE3.Rx(-pi / 2)
        T1 = SE3.Rx(pi / 2)

        T = tr.ctraj(T0, T1, 3)
        self.assertEqual(len(T), 3)
        nt.assert_array_almost_equal(T[0].A, T0.A)
        nt.assert_array_almost_equal(T[2].A, T1.A)
        nt.assert_array_almost_equal(T[1].A, SE3().A)

        with self.assertRaises(TypeError):
            tr.ctraj(T0, T1, "hello")

    def test_ctraj_honours_nonzero_time_origin(self):
        T0 = SE3()
        T1 = SE3(1, 0, 0)

        trajectory = tr.ctraj(T0, T1, t=[5, 6])

        nt.assert_array_almost_equal(trajectory[0].A, T0.A)
        nt.assert_array_almost_equal(trajectory[-1].A, T1.A)

    def test_ctraj_needs_two_time_samples(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            tr.ctraj(SE3(), SE3(1, 0, 0), t=[5])

    def test_ctraj_needs_nonzero_time_span(self):
        with self.assertRaisesRegex(ValueError, "non-zero duration"):
            tr.ctraj(SE3(), SE3(1, 0, 0), t=[5, 5])

    def test_ctraj_needs_finite_time_span(self):
        with self.assertRaisesRegex(ValueError, "finite, non-zero duration"):
            tr.ctraj(SE3(), SE3(1, 0, 0), t=[0, np.inf])

    def test_cmstraj(self):
        tr.cmstraj()

    def test_mtraj(self):
        # unit testing jtraj with quintic
        q1 = np.r_[1, 2, 3, 4, 5, 6]
        q2 = -q1

        tg = tr.mtraj(tr.quintic, q1, q2, 11)
        q = tg.s
        qd = tg.sd
        qdd = tg.sdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qdd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        # with a time vector
        t = np.linspace(0, 2, 11)

        tg = tr.mtraj(tr.quintic, q1, q2, 11)
        q = tg.s
        qd = tg.sd
        qdd = tg.sdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qdd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        # unit testing jtraj with trapezoidal
        q1 = np.r_[1, 2, 3, 4, 5, 6]
        q2 = -q1

        tg = tr.mtraj(tr.trapezoidal, q1, q2, 11)
        q = tg.s
        qd = tg.sd
        qdd = tg.sdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))

        # with a time vector
        t = np.linspace(0, 2, 11)

        tg = tr.mtraj(tr.trapezoidal, q1, q2, 11)
        q = tg.s
        qd = tg.sd
        qdd = tg.sdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))

    def test_jtraj(self):
        # unit testing jtraj with
        q1 = np.r_[1, 2, 3, 4, 5, 6]
        q2 = -q1

        tg = tr.jtraj(q1, q2, 11)
        q = tg.q
        qd = tg.qd
        qdd = tg.qdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qdd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        # with a time vector
        t = np.linspace(0, 2, 11)

        tg = tr.jtraj(q1, q2, t)
        q = tg.q
        qd = tg.qd
        qdd = tg.qdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))
        self.assertTrue(
            np.allclose(
                q[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        self.assertAlmostEqual(qdd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qdd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[5, :],
                np.zeros(
                    6,
                ),
            )
        )

        # test with boundary conditions
        qone = np.ones((6,))
        tg = tr.jtraj(q1, q2, 11, -qone, qone)
        q = tg.q
        qd = tg.qd
        qdd = tg.qdd

        self.assertAlmostEqual(q.shape, (11, 6))
        self.assertTrue(np.allclose(q[0, :], q1))
        self.assertTrue(np.allclose(q[-1, :], q2))

        self.assertAlmostEqual(qd.shape, (11, 6))
        self.assertTrue(np.allclose(qd[0, :], -qone))
        self.assertTrue(np.allclose(qd[-1, :], qone))

        self.assertAlmostEqual(qdd.shape, (11, 6))
        self.assertTrue(
            np.allclose(
                qdd[0, :],
                np.zeros(
                    6,
                ),
            )
        )
        self.assertTrue(
            np.allclose(
                qdd[-1, :],
                np.zeros(
                    6,
                ),
            )
        )

        with self.assertRaises(ValueError):
            tr.jtraj(q1, [1, 1, 2], t)

        with self.assertRaises(ValueError):
            tr.jtraj(q1, q2, t, qd1=[1, 1])

        with self.assertRaises(ValueError):
            tr.jtraj(q1, q2, t, qd0=[1, 1])

    def test_mstraj(self):
        via = np.array([[4, 1], [4, 4], [5, 2], [2, 5]])

        # Test with QDMAX
        out = tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1], q0=[4, 1])

        # expected_out = mstraj(via, [ 2 1 ],[],[4 1],1,1,1);
        # The first row is the start, then the rows of the MATLAB Toolbox, which has no
        # start row and here gets the start as its first row from q0 being via[0].
        expected_out = np.array(
            [
                [4.0000, 1.0000],
                [4.0000, 1.0000],
                [4.0000, 1.7500],
                [4.0000, 2.5000],
                [4.0000, 3.2500],
                [4.3333, 3.3333],
                [4.6667, 2.6667],
                [4.2500, 2.7500],
                [3.5000, 3.5000],
                [2.7500, 4.2500],
                [2.0000, 5.0000],
            ]
        )
        nt.assert_array_almost_equal(out.q, expected_out, decimal=4)

        # Test with QO
        # expected_out = mstraj(via, [], [2 1 3 4],[4 1],1,1,1);
        out = tr.mstraj(via, dt=1, tacc=1, tsegment=[2, 1, 3, 4], q0=[4, 1])
        expected_out = np.array(
            [
                [4.0000, 1.0000],
                [4.0000, 1.0000],
                [4.0000, 4.0000],
                [4.3333, 3.3333],
                [4.6667, 2.6667],
                [4.2500, 2.7500],
                [3.5000, 3.5000],
                [2.7500, 4.2500],
                [2.0000, 5.0000],
            ]
        )
        nt.assert_array_almost_equal(out.q, expected_out, decimal=4)

        out = tr.mstraj(via, dt=1, tacc=1, tsegment=[1, 2, 3, 4], q0=via[0, :])
        self.assertEqual(out.t.shape[0], out.q.shape[0])

        self.assertIsInstance(out.info, list)
        self.assertEqual(len(out.info), via.shape[0] + 1)

        tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1])
        tr.mstraj(via, dt=1, tacc=1, qdmax=2)

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1], q0=[1, 2, 3])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1], tsegment=[1, 2, 3, 4])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1)

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, tsegment=[3, 4])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1, 3])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=[1, 2, 3, 4, 5], qdmax=[2, 1])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1], qd0=[1, 2, 3], q0=[1, 2])

        with self.assertRaises(ValueError):
            tr.mstraj(via, dt=1, tacc=1, qdmax=[2, 1], qdf=[1, 2, 3], q0=[1, 2])

    def test_mstraj_derivatives_without_blends(self):
        via = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])
        out = tr.mstraj(via, dt=0.1, tacc=0, tsegment=[1.0, 2.0])

        # the start, then 10 steps to the first via point and 20 to the second
        self.assertEqual(out.q.shape, (31, 2))
        self.assertEqual(out.qd.shape, out.q.shape)
        self.assertEqual(out.qdd.shape, out.q.shape)
        self.assertTrue(out.istime)
        nt.assert_allclose(out.q[0], via[0])
        nt.assert_allclose(out.q[10], via[1])
        nt.assert_allclose(out.q[30], via[2])
        nt.assert_allclose(out.qd[0], [0.0, 0.0])
        nt.assert_allclose(out.qd[1:11], np.tile([1.0, 2.0], (10, 1)))
        nt.assert_allclose(out.qd[11:], np.tile([1.0, -1.0], (20, 1)))
        nt.assert_array_equal(out.qdd, np.zeros_like(out.q))

    def test_mstraj_derivatives_with_blends(self):
        dt = 0.005
        qdf = [-0.05, 0.1]
        out = tr.mstraj(
            np.array([[0.0, 0.0], [1.0, -2.0]]),
            dt=dt,
            tacc=0.4,
            qdmax=1.0,
            qd0=[0.1, -0.2],
            qdf=qdf,
        )

        self.assertEqual(out.qd.shape, out.q.shape)
        self.assertEqual(out.qdd.shape, out.q.shape)
        self.assertTrue(np.isfinite(out.qd).all())
        self.assertTrue(np.isfinite(out.qdd).all())
        nt.assert_allclose(out.qd[-1], qdf, atol=1e-12)
        nt.assert_allclose(out.qdd[-1], [0, 0], atol=1e-10)

        # Sampled velocities and accelerations must describe the returned path,
        # including the polynomial blends at either end of the segment.
        for i in (5, 10, -11, -6):
            with self.subTest(index=i):
                nt.assert_allclose(
                    out.qd[i], (out.q[i + 1] - out.q[i - 1]) / (2 * dt), atol=0.01
                )
                nt.assert_allclose(
                    out.qdd[i],
                    (out.q[i + 1] - 2 * out.q[i] + out.q[i - 1]) / dt**2,
                    atol=0.1,
                )


if __name__ == "__main__":  # pragma nocover
    unittest.main()

    # function mtraj_quintic_test(tc)
    #     q1 = [1 2 3 4 5 6]
    #     q2 = -q1

    #     q = mtraj(@quintic, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     [q,qd] = mtraj(@quintic, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     [q,qd,qdd] = mtraj(@quintic, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qdd,1), 11)
    #     self.assertAlmostEqual(size(qdd,2), 6)
    #     self.assertAlmostEqual(qdd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qdd(6,:), zeros(1,6))

    #     self.assertAlmostEqual(qdd(end,:), zeros(1,6))

    #     ## with a time vector
    #     t = linspace(0, 1, 11)

    #     q = mtraj(@quintic, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     [q,qd] = mtraj(@quintic, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     [q,qd,qdd] = mtraj(@quintic, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qdd,1), 11)
    #     self.assertAlmostEqual(size(qdd,2), 6)
    #     self.assertAlmostEqual(qdd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qdd(6,:), zeros(1,6))

    #     self.assertAlmostEqual(qdd(end,:), zeros(1,6))
    # end

    # function mtraj_trapezoidal_test(tc)
    #     q1 = [1 2 3 4 5 6]
    #     q2 = -q1

    #     q = mtraj(@trapezoidal, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     [q,qd] = mtraj(@trapezoidal, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     [q,qd,qdd] = mtraj(@trapezoidal, q1,q2,11)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qdd,1), 11)
    #     self.assertAlmostEqual(size(qdd,2), 6)

    #     self.assertAlmostEqual(sum(qdd), zeros(1,6))

    #     ## with a time vector
    #     t = linspace(0, 1, 11)

    #     q = mtraj(@trapezoidal, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     [q,qd] = mtraj(@trapezoidal, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     [q,qd,qdd] = mtraj(@trapezoidal, q1,q2,t)
    #     self.assertAlmostEqual(size(q,1), 11)
    #     self.assertAlmostEqual(size(q,2), 6)
    #     self.assertAlmostEqual(q(1,:), q1)
    #     self.assertAlmostEqual(q(end,:), q2)
    #     self.assertAlmostEqual(q(6,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qd,1), 11)
    #     self.assertAlmostEqual(size(qd,2), 6)
    #     self.assertAlmostEqual(qd(1,:), zeros(1,6))
    #     self.assertAlmostEqual(qd(end,:), zeros(1,6))

    #     self.assertAlmostEqual(size(qdd,1), 11)
    #     self.assertAlmostEqual(size(qdd,2), 6)

    #     self.assertAlmostEqual(sum(qdd), zeros(1,6))
