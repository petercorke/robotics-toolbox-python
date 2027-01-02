"""
@author: Peter Corke
"""

import numpy.testing as nt
import numpy as np
import roboticstoolbox as rtb
import unittest
import os
import warnings
import spatialgeometry as sg
from spatialmath.base import tr2jac
from tests import fknm_compiled, skip_no_collision_checking

# from spatialmath import SE3


class TestRobot(unittest.TestCase):
    def test_fkine(self):
        panda = rtb.models.ETS.Panda()
        q1 = np.array([1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9])
        # q2 = [1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9]
        # q3 = np.expand_dims(q1, 0)

        ans = np.array(
            [
                [-0.50827907, -0.57904589, 0.63746234, 0.44682295],
                [0.83014553, -0.52639462, 0.18375824, 0.16168396],
                [0.22915229, 0.62258699, 0.74824773, 0.96798113],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

        nt.assert_array_almost_equal(panda.fkine(q1).A, ans)

    def test_jacob0(self):
        panda = rtb.models.ETS.Panda()
        q1 = np.array([1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9])
        q2 = [1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9]
        q3 = np.expand_dims(q1, 0)
        q4 = np.expand_dims(q1, 1)

        ans = np.array(
            [
                [
                    -1.61683957e-01,
                    1.07925929e-01,
                    -3.41453006e-02,
                    3.35029257e-01,
                    -1.07195463e-02,
                    1.03187865e-01,
                    0.00000000e00,
                ],
                [
                    4.46822947e-01,
                    6.25741987e-01,
                    4.16474664e-01,
                    -8.04745724e-02,
                    7.78257566e-02,
                    -1.17720983e-02,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    -2.35276631e-01,
                    -8.20187641e-02,
                    -5.14076923e-01,
                    -9.98040745e-03,
                    -2.02626953e-01,
                    0.00000000e00,
                ],
                [
                    1.29458954e-16,
                    -9.85449730e-01,
                    3.37672585e-02,
                    -6.16735653e-02,
                    6.68449878e-01,
                    -1.35361558e-01,
                    6.37462344e-01,
                ],
                [
                    9.07021273e-18,
                    1.69967143e-01,
                    1.95778638e-01,
                    9.79165111e-01,
                    1.84470262e-01,
                    9.82748279e-01,
                    1.83758244e-01,
                ],
                [
                    1.00000000e00,
                    -2.26036604e-17,
                    9.80066578e-01,
                    -1.93473657e-01,
                    7.20517510e-01,
                    -1.26028049e-01,
                    7.48247732e-01,
                ],
            ]
        )

        panda.q = q1
        # nt.assert_array_almost_equal(panda.jacob0(), ans)
        nt.assert_array_almost_equal(panda.jacob0(q2), ans)
        nt.assert_array_almost_equal(panda.jacob0(q3), ans)
        nt.assert_array_almost_equal(panda.jacob0(q4), ans)
        self.assertRaises(TypeError, panda.jacob0, "Wfgsrth")

    def test_hessian0(self):
        panda = rtb.models.ETS.Panda()
        q1 = np.array([1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9])
        q2 = [1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9]
        q3 = np.expand_dims(q1, 0)
        q4 = np.expand_dims(q1, 1)

        ans = np.array(
            [
                [
                    [
                        -4.46822947e-01,
                        -6.25741987e-01,
                        -4.16474664e-01,
                        8.04745724e-02,
                        -7.78257566e-02,
                        1.17720983e-02,
                        0.00000000e00,
                    ],
                    [
                        -6.25741987e-01,
                        -3.99892968e-02,
                        -1.39404950e-02,
                        -8.73761859e-02,
                        -1.69634134e-03,
                        -3.44399243e-02,
                        0.00000000e00,
                    ],
                    [
                        -4.16474664e-01,
                        -1.39404950e-02,
                        -4.24230421e-01,
                        -2.17748413e-02,
                        -7.82283735e-02,
                        -2.81325889e-02,
                        0.00000000e00,
                    ],
                    [
                        8.04745724e-02,
                        -8.73761859e-02,
                        -2.17748413e-02,
                        -5.18935898e-01,
                        5.28476698e-03,
                        -2.00682834e-01,
                        0.00000000e00,
                    ],
                    [
                        -7.78257566e-02,
                        -1.69634134e-03,
                        -7.82283735e-02,
                        5.28476698e-03,
                        -5.79159088e-02,
                        -2.88966443e-02,
                        0.00000000e00,
                    ],
                    [
                        1.17720983e-02,
                        -3.44399243e-02,
                        -2.81325889e-02,
                        -2.00682834e-01,
                        -2.88966443e-02,
                        -2.00614904e-01,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                ],
                [
                    [
                        -1.61683957e-01,
                        1.07925929e-01,
                        -3.41453006e-02,
                        3.35029257e-01,
                        -1.07195463e-02,
                        1.03187865e-01,
                        0.00000000e00,
                    ],
                    [
                        1.07925929e-01,
                        -2.31853293e-01,
                        -8.08253690e-02,
                        -5.06596965e-01,
                        -9.83518983e-03,
                        -1.99678676e-01,
                        0.00000000e00,
                    ],
                    [
                        -3.41453006e-02,
                        -8.08253690e-02,
                        -3.06951191e-02,
                        3.45709946e-01,
                        -1.01688580e-02,
                        1.07973135e-01,
                        0.00000000e00,
                    ],
                    [
                        3.35029257e-01,
                        -5.06596965e-01,
                        3.45709946e-01,
                        -9.65242924e-02,
                        1.45842251e-03,
                        -3.24608603e-02,
                        0.00000000e00,
                    ],
                    [
                        -1.07195463e-02,
                        -9.83518983e-03,
                        -1.01688580e-02,
                        1.45842251e-03,
                        -1.05221866e-03,
                        2.09794626e-01,
                        0.00000000e00,
                    ],
                    [
                        1.03187865e-01,
                        -1.99678676e-01,
                        1.07973135e-01,
                        -3.24608603e-02,
                        2.09794626e-01,
                        -4.04324654e-02,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                ],
                [
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        -6.34981134e-01,
                        -4.04611266e-01,
                        2.23596800e-02,
                        -7.48714002e-02,
                        -5.93773551e-03,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        -4.04611266e-01,
                        2.07481281e-02,
                        -6.83089775e-02,
                        4.72662062e-03,
                        -2.05994912e-02,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        2.23596800e-02,
                        -6.83089775e-02,
                        -3.23085806e-01,
                        5.69641385e-03,
                        -1.00311930e-01,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        -7.48714002e-02,
                        4.72662062e-03,
                        5.69641385e-03,
                        5.40000550e-02,
                        -2.69041502e-02,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        -5.93773551e-03,
                        -2.05994912e-02,
                        -1.00311930e-01,
                        -2.69041502e-02,
                        -9.98142073e-02,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                ],
                [
                    [
                        -9.07021273e-18,
                        -2.77555756e-17,
                        -2.77555756e-17,
                        -1.11022302e-16,
                        -2.77555756e-17,
                        0.00000000e00,
                        -2.77555756e-17,
                    ],
                    [
                        -1.69967143e-01,
                        -1.97756387e-17,
                        4.11786040e-17,
                        -1.48932398e-16,
                        -5.07612940e-17,
                        -8.38219650e-17,
                        -4.90138154e-17,
                    ],
                    [
                        -1.95778638e-01,
                        1.66579116e-01,
                        -1.38777878e-17,
                        1.04083409e-17,
                        -1.38777878e-17,
                        3.46944695e-18,
                        0.00000000e00,
                    ],
                    [
                        -9.79165111e-01,
                        -3.28841647e-02,
                        -9.97525009e-01,
                        -4.16333634e-17,
                        -1.14491749e-16,
                        1.38777878e-17,
                        -6.24500451e-17,
                    ],
                    [
                        -1.84470262e-01,
                        1.22464303e-01,
                        -3.97312016e-02,
                        7.41195745e-01,
                        -2.77555756e-17,
                        1.12757026e-16,
                        2.77555756e-17,
                    ],
                    [
                        -9.82748279e-01,
                        -2.14206274e-02,
                        -9.87832342e-01,
                        6.67336352e-02,
                        -7.31335770e-01,
                        2.08166817e-17,
                        -6.07153217e-17,
                    ],
                    [
                        -1.83758244e-01,
                        1.27177529e-01,
                        -3.36043908e-02,
                        7.68210453e-01,
                        5.62842325e-03,
                        7.58497864e-01,
                        0.00000000e00,
                    ],
                ],
                [
                    [
                        1.29458954e-16,
                        -1.11022302e-16,
                        8.67361738e-17,
                        -4.16333634e-17,
                        5.55111512e-17,
                        2.77555756e-17,
                        5.55111512e-17,
                    ],
                    [
                        -9.85449730e-01,
                        -6.36381327e-17,
                        -1.02735399e-16,
                        -1.83043043e-17,
                        -5.63484308e-17,
                        8.08886307e-18,
                        1.07112702e-18,
                    ],
                    [
                        3.37672585e-02,
                        9.65806345e-01,
                        8.32667268e-17,
                        -2.55871713e-17,
                        1.07552856e-16,
                        2.08166817e-17,
                        -5.20417043e-18,
                    ],
                    [
                        -6.16735653e-02,
                        -1.90658563e-01,
                        -5.39111251e-02,
                        -6.59194921e-17,
                        -2.77555756e-17,
                        2.38524478e-17,
                        -4.16333634e-17,
                    ],
                    [
                        6.68449878e-01,
                        7.10033786e-01,
                        6.30795483e-01,
                        -8.48905588e-02,
                        0.00000000e00,
                        3.46944695e-17,
                        2.77555756e-17,
                    ],
                    [
                        -1.35361558e-01,
                        -1.24194307e-01,
                        -1.28407717e-01,
                        1.84162966e-02,
                        -1.32869389e-02,
                        2.77555756e-17,
                        -2.08166817e-17,
                    ],
                    [
                        6.37462344e-01,
                        7.37360525e-01,
                        5.99489263e-01,
                        -7.71850655e-02,
                        -4.08633244e-02,
                        2.09458434e-02,
                        0.00000000e00,
                    ],
                ],
                [
                    [
                        0.00000000e00,
                        -6.59521910e-17,
                        -1.31033786e-16,
                        -1.92457571e-16,
                        1.54134782e-17,
                        -7.69804929e-17,
                        1.11140361e-17,
                    ],
                    [
                        0.00000000e00,
                        -2.77555756e-17,
                        7.15573434e-17,
                        1.65666092e-16,
                        1.38777878e-17,
                        -8.67361738e-18,
                        3.46944695e-17,
                    ],
                    [
                        0.00000000e00,
                        -1.98669331e-01,
                        8.67361738e-18,
                        -1.46584134e-16,
                        6.02816408e-17,
                        -3.12250226e-17,
                        6.11490025e-17,
                    ],
                    [
                        0.00000000e00,
                        -9.54435515e-01,
                        4.51380881e-02,
                        1.38777878e-17,
                        1.08420217e-16,
                        3.46944695e-18,
                        6.24500451e-17,
                    ],
                    [
                        0.00000000e00,
                        -2.95400686e-01,
                        -1.24639152e-01,
                        -6.65899738e-01,
                        -4.85722573e-17,
                        -5.20417043e-18,
                        -5.55111512e-17,
                    ],
                    [
                        0.00000000e00,
                        -9.45442009e-01,
                        5.96856167e-02,
                        7.19317248e-02,
                        6.81888149e-01,
                        -2.77555756e-17,
                        1.04083409e-17,
                    ],
                    [
                        0.00000000e00,
                        -2.89432165e-01,
                        -1.18596498e-01,
                        -6.35513913e-01,
                        5.24032975e-03,
                        -6.51338823e-01,
                        0.00000000e00,
                    ],
                ],
            ]
        )

        ans_new = np.empty((7, 6, 7))

        for i in range(7):
            ans_new[i, :, :] = ans[:, :, i]

        nt.assert_array_almost_equal(panda.hessian0(q1), ans_new)
        nt.assert_array_almost_equal(panda.hessian0(q2), ans_new)
        nt.assert_array_almost_equal(panda.hessian0(q3), ans_new)
        nt.assert_array_almost_equal(panda.hessian0(q4), ans_new)
        nt.assert_array_almost_equal(panda.hessian0(J0=panda.jacob0(q1)), ans_new)
        nt.assert_array_almost_equal(
            panda.hessian0(q=None, J0=panda.jacob0(q1)), ans_new
        )

    def test_manipulability(self):
        panda = rtb.models.ETS.Panda()
        q1 = np.array([1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9])
        q2 = [1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9]

        ans = 0.006559178039088341

        panda.q = q1
        nt.assert_array_almost_equal(panda.manipulability(q2), ans)
        # self.assertRaises(ValueError, panda.manipulability)
        self.assertRaises(TypeError, panda.manipulability, "Wfgsrth")
        self.assertRaises(ValueError, panda.manipulability, [1, 3])

    def test_qlim(self):
        panda = rtb.models.ETS.Panda()

        self.assertEqual(panda.qlim.shape[0], 2)
        self.assertEqual(panda.qlim.shape[1], panda.n)

    def test_manuf(self):
        panda = rtb.models.ETS.Panda()

        self.assertIsInstance(panda.manufacturer, str)

    def test_complex(self):
        l0 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.Rx())
        l1 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.Ry(), parent=l0)
        l2 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.Rz(), parent=l1)
        l3 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.tx(), parent=l2)
        l4 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.ty(), parent=l3)
        l5 = rtb.Link(rtb.ET.tx(0.1) * rtb.ET.tz(), parent=l4)

        r = rtb.Robot([l0, l1, l2, l3, l4, l5])
        q = [1.0, 2, 3, 1, 2, 3]

        ans = np.array(
            [
                [-0.0, 0.08752679, -0.74761985, 0.41198225, 0.05872664, 0.90929743],
                [
                    1.46443609,
                    2.80993063,
                    0.52675075,
                    -0.68124272,
                    -0.64287284,
                    0.35017549,
                ],
                [
                    -1.04432,
                    -1.80423571,
                    -2.20308833,
                    0.60512725,
                    -0.76371834,
                    -0.2248451,
                ],
                [1.0, 0.0, 0.90929743, 0.0, 0.0, 0.0],
                [0.0, 0.54030231, 0.35017549, 0.0, 0.0, 0.0],
                [0.0, 0.84147098, -0.2248451, 0.0, 0.0, 0.0],
            ]
        )

        nt.assert_array_almost_equal(r.jacob0(q), ans)

    def test_copy_init(self):
        r = rtb.models.Panda()

        r2 = rtb.Robot(r)

        r2.jacob0(r.q)

        self.assertEqual(r.n, r2.n)

    def test_copy_init_inherits_source_attributes(self):
        # Cloning via Robot(other_robot) with no overrides should carry
        # over the source robot's own name/base/tool/etc, not silently
        # reset them to the class defaults.

        r = rtb.models.Panda()

        r2 = rtb.Robot(r)

        self.assertEqual(r2.name, r.name)
        self.assertEqual(r2.manufacturer, r.manufacturer)
        nt.assert_array_almost_equal(r2.base.A, r.base.A)
        nt.assert_array_almost_equal(r2.tool.A, r.tool.A)
        nt.assert_array_almost_equal(r2.gravity, r.gravity)

    def test_copy_init_overrides_attributes(self):
        # Cloning via Robot(other_robot, name=..., base=..., tool=...)
        # should apply the overrides rather than dropping them.
        from spatialmath import SE3

        r = rtb.models.Panda()
        base = SE3(0.1, 0.2, 0.3)
        tool = SE3(0, 0, 0.05)

        r2 = rtb.Robot(r, name="panda2", base=base, tool=tool)

        self.assertEqual(r2.name, "panda2")
        nt.assert_array_almost_equal(r2.base.A, base.A)
        nt.assert_array_almost_equal(r2.tool.A, tool.A)

    def test_init2(self):
        r = rtb.Robot(rtb.ETS(rtb.ET.Ry(qlim=[-1, 1])))

        self.assertEqual(r.n, 1)

    def test_to_dict(self):
        r = rtb.models.Panda()

        rdict = r._to_dict(collision_alpha=0.5)
        rdict2 = r._to_dict()

        self.assertTrue(len(rdict) > len(rdict2))

        self.assertIsInstance(rdict, list)

    def test_fk_dict(self):
        r = rtb.models.Panda()

        rdict = r._fk_dict(collision_alpha=0.5)
        rdict2 = r._fk_dict()

        self.assertTrue(len(rdict) > len(rdict2))

    def test_URDF(self):
        with self.assertWarns(DeprecationWarning):
            r = rtb.Robot.URDF(
                "unimation_puma560_description/urdf/puma560_robot.urdf.xacro",
                gripper=6,
            )
        self.assertEqual(r.n, 5)

    def test_URDF2(self):
        with self.assertWarns(DeprecationWarning):
            r = rtb.Robot.URDF(
                "unimation_puma560_description/urdf/puma560_robot.urdf.xacro",
                gripper="link6",
            )
        self.assertEqual(r.n, 4)

    def test_showgraph(self):
        r = rtb.models.Panda()

        file = r.showgraph(display_graph=False)

        self.assertIsNotNone(file)

        self.assertTrue(file[-4:] == ".pdf")  # type: ignore

    def test_dotfile(self):
        r = rtb.models.Panda()

        r.dotfile("test.dot")
        try:
            os.remove("test.dot")
        except PermissionError:
            pass

    def test_dotfile2(self):
        # branched robot built dynamically — two end-effectors sharing a common base
        from roboticstoolbox.robot.Link import Link
        from roboticstoolbox.ets.ET import ET
        from roboticstoolbox.ets.ETS import ETS

        L0 = Link(name="base")
        L1 = Link(ETS(ET.Rz()), name="joint1", parent=L0)
        L2 = Link(ETS(ET.Rz()), name="joint2", parent=L1)
        L3 = Link(ETS(ET.Rz()), name="branch_a", parent=L1)
        r = rtb.Robot([L0, L1, L2, L3], name="branched")

        r.dotfile("test.dot", jtype=True, etsbox=True)
        try:
            os.remove("test.dot")
        except PermissionError:
            pass

    def test_dotfile3(self):
        r = rtb.models.Panda()

        r.dotfile("test.dot", ets="brief")
        try:
            os.remove("test.dot")
        except PermissionError:
            pass

    def test_dotfile4(self):
        r = rtb.models.Panda()

        r.dotfile("test.dot", ets="None")  # type: ignore
        try:
            os.remove("test.dot")
        except PermissionError:
            pass

    def test_graph_dot_matches_dotfile(self):
        r = rtb.models.Panda()

        import io

        stream = io.StringIO()
        r.dotfile(stream)

        self.assertEqual(r.graph(format="dot"), stream.getvalue())

    def test_graph_dot_kwargs_forwarded(self):
        r = rtb.models.Panda()

        text = r.graph(format="dot", jtype=True, etsbox=True)
        self.assertIn("_ets", text)  # etsbox=True boxes the ETS as its own node

    def test_graph_mermaid(self):
        r = rtb.models.Panda()

        text = r.graph(format="mermaid")
        self.assertTrue(text.startswith("flowchart LR\n"))
        self.assertIn('BASE["BASE"]', text)
        # end-effector rendered as a double circle
        self.assertIn('(("panda_link8"))', text)
        # gripper links rendered as hexagons
        self.assertIn('{{"panda_hand"}}', text)
        # revolute joints labelled R<jindex>, prismatic P<jindex>
        self.assertIn("|R0|", text)
        self.assertIn("|P0|", text)

    def test_graph_mermaid_fenced(self):
        r = rtb.models.Panda()

        text = r.graph(format="mermaid_fenced")
        self.assertTrue(text.startswith("```mermaid\nflowchart LR\n"))
        self.assertTrue(text.endswith("```\n"))

    def test_graph_multiple_end_effectors(self):
        # branched robot — two end-effectors sharing a common base, same
        # construction as test_dotfile2
        from roboticstoolbox.robot.Link import Link
        from roboticstoolbox.ets.ET import ET
        from roboticstoolbox.ets.ETS import ETS

        L0 = Link(name="base")
        L1 = Link(ETS(ET.Rz()), name="joint1", parent=L0)
        L2 = Link(ETS(ET.Rz()), name="joint2", parent=L1)
        L3 = Link(ETS(ET.Rz()), name="branch_a", parent=L1)
        r = rtb.Robot([L0, L1, L2, L3], name="branched")

        text = r.graph(format="mermaid")
        self.assertIn('(("joint2"))', text)
        self.assertIn('(("branch_a"))', text)

    def test_graph_writes_to_filename(self):
        r = rtb.models.Panda()

        r.graph(format="mermaid", filename="test_graph.mmd")
        try:
            with open("test_graph.mmd", encoding="utf-8") as f:
                self.assertTrue(f.read().startswith("flowchart LR\n"))
        finally:
            os.remove("test_graph.mmd")

    def test_graph_bad_format_raises(self):
        r = rtb.models.Panda()

        with self.assertRaises(ValueError):
            r.graph(format="not-a-real-format")  # type: ignore

    def test_fkine_all(self):
        r = rtb.models.ETS.Panda()

        r.fkine_all(r.q)

    def test_fkine_all2(self):
        r = rtb.models.YuMi()

        r.fkine_all(r.q)

    def test_fkine_compact_q_branched_robot(self):
        # regression (issue #379): fkine()/jacob0() on a branched robot
        # must accept the compact, per-arm q that ikine_LM/ik_LM return for
        # a sub-chain (e.g. YuMi's l_gripper, global jindex 7-13) directly,
        # not just a full-robot, jindex-addressed q.
        from spatialmath import SE3

        robot = rtb.models.YuMi()
        Tep = SE3(0.4, 0.2, 0.3) * SE3.Rx(0.2)

        sol = robot.ikine_LM(Tep, end="l_gripper", method="chan", k=0.1, seed=0)
        self.assertTrue(sol.success)
        self.assertEqual(sol.q.shape[0], 7)

        T = robot.fkine(sol.q, end="l_gripper")
        nt.assert_almost_equal(T.A, Tep.A, decimal=4)

        J = robot.jacob0(sol.q, end="l_gripper")
        self.assertEqual(J.shape, (6, 7))

    def test_tool_defaults_and_ik_support(self):
        # regression (issue #452): self.tool, if set, was silently ignored
        # by fkine/jacob0/jacobe/hessian0/hessiane unless the caller passed
        # an explicit tool= -- despite fkine's own docstring claiming it
        # was incorporated -- and none of ik_LM/ik_NR/ik_GN/ikine_LM/
        # ikine_NR/ikine_GN/ikine_QP accepted a tool= at all.
        from spatialmath import SE3

        panda = rtb.models.Panda()
        q = panda.qr
        tool = SE3.Tz(0.1)
        Tep = panda.fkine(q, tool=tool)

        panda.tool = tool

        # self.tool, once set, is picked up automatically (no explicit
        # tool= needed) and matches passing the same transform explicitly
        for method, args in (
            ("fkine", (q,)),
            ("jacob0", (q,)),
            ("jacobe", (q,)),
            ("hessian0", (q,)),
            ("hessiane", (q,)),
        ):
            auto = getattr(panda, method)(*args)
            explicit = getattr(panda, method)(*args, tool=tool)
            auto_a = auto.A if hasattr(auto, "A") else auto
            explicit_a = explicit.A if hasattr(explicit, "A") else explicit
            nt.assert_almost_equal(auto_a, explicit_a, err_msg=method)

        # ik_LM/ik_NR/ik_GN/ikine_LM/ikine_QP: solving with tool= round-trips
        # back through fkine(sol.q, tool=tool) to the original target
        # (ikine_NR/ikine_GN are excluded -- confirmed separately, this
        # session, to fail on Panda universally, tool or not: 0/10 random
        # targets converge -- a pre-existing, unrelated solver-robustness
        # gap, not something this fix touches)
        solvers = [("ikine_LM", {"seed": 0})]
        if fknm_compiled:
            # the C++ solvers
            solvers += [("ik_LM", {}), ("ik_NR", {}), ("ik_GN", {})]
        for method, kwargs in solvers:
            sol = getattr(panda, method)(Tep, tool=tool, **kwargs)
            self.assertTrue(sol.success, msg=method)
            T_check = panda.fkine(sol.q, tool=tool)
            # loose bound -- these solvers converge on a weighted residual
            # metric (tol=1e-6 by default), not directly on raw position
            # error, so a tight atol here is testing solver tuning, not
            # whether tool support is wired up correctly
            self.assertLess(np.linalg.norm(T_check.t - Tep.t), 5e-3, msg=method)
            self.assertLess(T_check.angdist(Tep), 5e-3, msg=method)

    def test_fkine_all_past_ee_link(self):
        # fkine_all() used to stop recursing the instant it reached a
        # link registered in self.ee_links, even when that link has real
        # children (e.g. Panda's panda_link8 -> panda_hand -> fingers) --
        # those children's poses were silently left at the Alloc()
        # default (identity) rather than computed. Also checks that
        # gripper-owned joints correctly source their value from the
        # gripper's own separate .q, not the main arm q passed in here.
        from spatialmath import SE3

        panda = rtb.models.Panda()
        panda.q = panda.qr
        panda.grippers[0].q = [0.01, 0.02]

        T_all = panda.fkine_all(panda.q)

        hand, leftfinger, rightfinger = panda.grippers[0].links

        self.assertIn("panda_link8", [l.name for l in panda.ee_links])

        # panda_hand is past the nominal ee_links (panda_link8) -- must
        # match fkine(end=...) exactly, not sit at the identity default.
        nt.assert_allclose(
            T_all[hand.number].A,
            panda.fkine(panda.q, end="panda_hand").A,
            atol=1e-9,
        )

        # finger poses must be hand's pose composed with each finger's
        # own A(), evaluated at the gripper's own q -- not the arm's q.
        T_hand = T_all[hand.number]
        nt.assert_allclose(
            T_all[leftfinger.number].A,
            (T_hand * SE3(leftfinger.A(panda.grippers[0].q[0]))).A,
            atol=1e-9,
        )
        nt.assert_allclose(
            T_all[rightfinger.number].A,
            (T_hand * SE3(rightfinger.A(panda.grippers[0].q[1]))).A,
            atol=1e-9,
        )

    def test_fkine_all_gripper_q_moves_fingers(self):
        # Changing gripper.q must actually move the finger link poses
        # returned by fkine_all() -- individually (each finger tracks
        # only its own jindex) and together -- and must never disturb
        # panda_hand or the main arm chain, which don't depend on
        # gripper.q at all.
        panda = rtb.models.Panda()
        panda.q = panda.qr

        hand, leftfinger, rightfinger = panda.grippers[0].links

        def poses():
            T = panda.fkine_all(panda.q)
            return T[hand.number].A.copy(), T[leftfinger.number].A.copy(), T[
                rightfinger.number
            ].A.copy()

        panda.grippers[0].q = [0.0, 0.0]
        hand0, left0, right0 = poses()

        # move only the left finger
        panda.grippers[0].q = [0.03, 0.0]
        hand1, left1, right1 = poses()
        nt.assert_allclose(hand1, hand0, atol=1e-9)
        self.assertFalse(np.allclose(left1, left0))
        nt.assert_allclose(right1, right0, atol=1e-9)

        # move only the right finger
        panda.grippers[0].q = [0.0, 0.03]
        hand2, left2, right2 = poses()
        nt.assert_allclose(hand2, hand0, atol=1e-9)
        nt.assert_allclose(left2, left0, atol=1e-9)
        self.assertFalse(np.allclose(right2, right0))

        # move both together
        panda.grippers[0].q = [0.03, 0.03]
        hand3, left3, right3 = poses()
        nt.assert_allclose(hand3, hand0, atol=1e-9)
        self.assertFalse(np.allclose(left3, left0))
        self.assertFalse(np.allclose(right3, right0))
        # combined motion matches each finger's individually-moved pose
        nt.assert_allclose(left3, left1, atol=1e-9)
        nt.assert_allclose(right3, right2, atol=1e-9)

    def test_fkine_geometry_matches_scene_graph(self):
        # fkine_geometry() computes geometry-part world poses purely
        # from q (see Robot.fkine_geometry's docstring) -- this checks
        # it agrees with the existing SceneNode-based
        # _update_link_tf()/_propogate_scene_tree()/_fk_dict() path
        # (main chain, base offset, and gripper joints) to numerical
        # precision, for a robot with a gripper.
        from spatialmath import SE3
        from spatialmath.base import r2q

        np.random.seed(0)
        panda = rtb.models.Panda()

        for trial in range(5):
            q = panda.qr if trial == 0 else np.random.uniform(-1, 1, panda.n)
            panda.q = q
            if trial == 2:
                panda.base = SE3(0.3, -0.2, 0.1) * SE3.RPY(0.1, 0.2, 0.3)
            if trial >= 3:
                panda.grippers[0].q = np.random.uniform(0, 0.03, panda.grippers[0].n)
                panda.grippers[0]._update_link_tf()

            panda._update_link_tf()
            panda._propogate_scene_tree()

            expected = panda._fk_dict(robot_alpha=1.0, collision_alpha=0.0)
            actual = panda.fkine_geometry(q, robot_alpha=1.0, collision_alpha=0.0)

            self.assertEqual(len(expected), len(actual))

            for e, a in zip(expected, actual):
                nt.assert_allclose(e["t"], a.t, atol=1e-9)
                aq = r2q(a.R, order="xyzs")
                # quaternion sign is ambiguous (q and -q are the same
                # rotation), so accept either
                self.assertTrue(
                    np.allclose(e["q"], aq, atol=1e-9)
                    or np.allclose(e["q"], -np.array(aq), atol=1e-9)
                )

    def test_yoshi(self):
        puma = rtb.models.Puma560()
        q = puma.qn  # type: ignore

        m1 = puma.manipulability(q)
        m2 = puma.manipulability(np.c_[q, q].T)
        m3 = puma.manipulability(q, axes="trans")
        m4 = puma.manipulability(q, axes="rot")

        a0 = 0.0805
        a2 = 0.1354
        a3 = 2.44949

        nt.assert_almost_equal(m1, a0, decimal=4)
        nt.assert_almost_equal(m2[0], a0, decimal=4)  # type: ignore
        nt.assert_almost_equal(m2[1], a0, decimal=4)  # type: ignore
        nt.assert_almost_equal(m3, a2, decimal=4)
        nt.assert_almost_equal(m4, a3, decimal=4)

        with self.assertRaises(ValueError):
            puma.manipulability(axes="abcdef")  # type: ignore

    def test_asada(self):
        l1 = rtb.Link(ets=rtb.ETS(rtb.ET.Ry()), m=1, r=[0.5, 0, 0], name="l1")
        l2 = rtb.Link(
            ets=rtb.ETS(rtb.ET.tx(1)) * rtb.ET.Ry(),
            m=1,
            r=[0.5, 0, 0],
            parent=l1,
            name="l2",
        )
        r = rtb.Robot([l1, l2], name="simple 2 link")
        q = np.array([1.0, 1.5])

        m1 = r.manipulability(q, method="asada")
        m2 = r.manipulability(np.c_[q, q].T, method="asada")
        m3 = r.manipulability(q, axes="trans", method="asada")
        m4 = r.manipulability(q, axes="rot", method="asada")

        a0 = 0.0
        a2 = 0.0
        a3 = 0.0

        nt.assert_almost_equal(m1, a0, decimal=4)
        nt.assert_almost_equal(m2[0], a0, decimal=4)  # type: ignore
        nt.assert_almost_equal(m2[1], a0, decimal=4)  # type: ignore
        nt.assert_almost_equal(m3, a2, decimal=4)
        nt.assert_almost_equal(m4, a3, decimal=4)

    def test_cond(self):
        r = rtb.models.Panda()

        m = r.manipulability(r.qr, method="invcondition")

        self.assertAlmostEqual(m, 0.11222, places=4)  # type: ignore

    def test_minsingular(self):
        r = rtb.models.Panda()

        m = r.manipulability(r.qr, method="minsingular")

        self.assertAlmostEqual(m, 0.209013, places=4)  # type: ignore

    def test_jtraj(self):
        # joint coordinates in, the pure form, no warning
        r = rtb.models.Panda()
        q1 = r.q + 0.2

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            traj = r.jtraj(q1, r.qr, 5)

        self.assertEqual(traj.s.shape, (5, 7))
        self.assertEqual(traj.q.shape, (5, 7))
        nt.assert_allclose(traj.q[0], q1, atol=1e-12)
        nt.assert_allclose(traj.q[-1], r.qr, atol=1e-12)

        # the same as the function
        nt.assert_allclose(traj.q, rtb.jtraj(q1, r.qr, 5).q)

    def test_jtraj_velocities(self):
        r = rtb.models.Panda()
        qd0 = np.full(7, 0.1)
        qd1 = np.full(7, -0.1)

        traj = r.jtraj(r.qz, r.qr, 50, qd0=qd0, qd1=qd1)

        nt.assert_allclose(traj.qd[0], qd0, atol=1e-9)
        nt.assert_allclose(traj.qd[-1], qd1, atol=1e-9)

    def test_jtraj_unexpected_keyword(self):
        # these used to be forwarded to the inverse kinematics method
        r = rtb.models.Panda()
        with self.assertRaises(TypeError):
            r.jtraj(r.qz, r.qr, 5, foo=1)

    def test_jtraj_rejects_poses(self):
        # deprecated in 1.5.0, the message says what to do instead
        for r in (rtb.models.Panda(), rtb.models.DH.Puma560()):
            T = r.fkine(r.qr)

            with self.assertRaisesRegex(TypeError, "deprecated.*ikine"):
                r.jtraj(T, r.qr, 5)

            with self.assertRaisesRegex(TypeError, "deprecated.*ikine"):
                r.jtraj(r.qr, T, 5)

            with self.assertRaisesRegex(TypeError, "deprecated.*ikine"):
                r.jtraj(T, T, 5)

    def test_manip(self):
        r = rtb.models.Panda()
        q = r.qr

        m1 = r.manipulability(q)
        m2 = r.manipulability(q, axes="trans")
        m3 = r.manipulability(q, axes="rot")

        nt.assert_almost_equal(m1, 0.0837, decimal=4)
        nt.assert_almost_equal(m2, 0.1438, decimal=4)
        nt.assert_almost_equal(m3, 2.7455, decimal=4)

        with self.assertRaises(ValueError):
            r.manipulability(axes="abcdef")  # type: ignore

    def test_jacobm(self):
        r = rtb.models.Panda()
        q = r.qr

        m1 = r.jacobm(q)
        m2 = r.jacobm(q, axes="trans")
        m3 = r.jacobm(q, axes="rot")

        a1 = np.array(
            [
                [0.00000000e00],
                [-2.62678438e-03],
                [1.18662211e-19],
                [4.06398364e-02],
                [1.21226717e-19],
                [-2.73383661e-02],
                [0.00000000e00],
            ]
        )

        a2 = np.array(
            [
                [-4.03109907e-32],
                [2.14997718e-02],
                [2.57991732e-18],
                [9.51555140e-02],
                [1.09447194e-18],
                [3.78529920e-02],
                [0.00000000e00],
            ]
        )

        a3 = np.array(
            [
                [-1.22157098e-31],
                [-7.51299508e-01],
                [9.51556025e-17],
                [7.49956218e-01],
                [8.40346012e-18],
                [-5.17677915e-01],
                [0.00000000e00],
            ]
        )

        nt.assert_almost_equal(m1, a1, decimal=4)
        nt.assert_almost_equal(m2, a2, decimal=4)
        nt.assert_almost_equal(m3, a3, decimal=4)

        with self.assertRaises(ValueError):
            r.jacobm(axes="abcdef")  # type: ignore

    def test_jacobm_given_hessian(self):
        # hessian0 returns ndarray(n,6,n), which for the 7-joint Panda is not
        # 6xnxn
        r = rtb.models.Panda()
        q = r.qr
        J = r.jacob0(q)
        H = r.hessian0(q)

        for axes in ("all", "trans", "rot"):
            nt.assert_almost_equal(
                r.jacobm(q, J=J, H=H, axes=axes), r.jacobm(q, J=J, axes=axes)
            )

        with self.assertRaises(ValueError):
            r.jacobm(q, J=J, H=H[:, :, :-1])

    @skip_no_collision_checking
    def test_collided2(self):
        p = rtb.models.Panda()
        s0 = sg.Cuboid([0.01, 0.01, 0.01], pose=p.fkine(p.q))

        c0 = p.iscollided(p.q, s0)

        self.assertTrue(c0)

    def test_velocity_damper(self):
        r = rtb.models.Panda()

        Ain, Bin = r.joint_velocity_damper()

        a1 = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )

        a2 = np.array([0.0, 0.0, 0.0, -2.396, 0.0, -0.65, 0.0])

        nt.assert_almost_equal(Ain, a1, decimal=4)
        nt.assert_almost_equal(Bin, a2, decimal=4)

    @unittest.skip("I have no idea what this does, but it fails on my machine")
    def test_link_collision_damper(self):
        r = rtb.models.Panda()

        s = sg.Cuboid([0.01, 0.01, 0.01])

        Ain, Bin = r.link_collision_damper(s, r.q)

        a1 = np.array(
            [
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -1.93649378e-34,
                    -1.71137143e-18,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    5.05166785e-18,
                    -8.25000000e-02,
                    5.05166785e-18,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    8.25000000e-02,
                    1.01033361e-17,
                    8.25000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -8.25000000e-02,
                    -1.01033361e-17,
                    -8.25000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -2.75268296e-35,
                    2.90883510e-18,
                    -1.55445626e-34,
                    -8.25000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    -8.25000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    -8.25000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -1.57039486e-11,
                    1.11890634e-10,
                    -1.57039486e-11,
                    -6.09481971e-02,
                    -1.57039486e-11,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    -4.89389206e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    -7.69198080e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    1.20407156e-14,
                    -2.80950032e-13,
                    1.20407156e-14,
                    9.05269566e-14,
                    1.20407156e-14,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -1.13663976e-10,
                    6.90000000e-01,
                    -1.13663996e-10,
                    -3.74000000e-01,
                    -1.13663972e-10,
                    1.00000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    1.07768918e-17,
                    -8.80000000e-02,
                    1.07768918e-17,
                    5.50000000e-03,
                    1.07768918e-17,
                    8.80000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -1.07768918e-17,
                    8.80000000e-02,
                    -1.07768918e-17,
                    -5.50000000e-03,
                    -1.07768918e-17,
                    -8.80000000e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -1.42800820e-02,
                    -5.22756456e-01,
                    -1.42800820e-02,
                    2.60933208e-01,
                    -1.42800820e-02,
                    -1.20480747e-01,
                    3.09364536e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    5.96886490e-02,
                    -3.78932484e-01,
                    5.96886490e-02,
                    1.87911850e-01,
                    5.96886490e-02,
                    -9.58635879e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    5.61245282e-02,
                    -3.41025601e-01,
                    5.61245282e-02,
                    1.75113444e-01,
                    5.61245282e-02,
                    -1.05419509e-01,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    6.22253967e-02,
                    -3.91030050e-01,
                    6.22253967e-02,
                    1.67584307e-01,
                    6.22253967e-02,
                    -1.03944697e-01,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -4.90028111e-02,
                    2.75492780e-01,
                    -4.90028111e-02,
                    -1.50373572e-01,
                    -4.90028111e-02,
                    1.14302308e-01,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    4.90028111e-02,
                    -3.83963034e-01,
                    4.90028111e-02,
                    1.57152963e-01,
                    4.90028111e-02,
                    -5.83205400e-03,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    6.22246462e-02,
                    -3.48609107e-01,
                    6.22246462e-02,
                    1.25159489e-01,
                    6.22246462e-02,
                    -1.46371610e-01,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    -2.68888497e-02,
                    1.03162870e-01,
                    -2.68888497e-02,
                    -8.10072778e-02,
                    -2.68888497e-02,
                    1.10725707e-01,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
                [
                    2.68888497e-02,
                    -2.61882491e-01,
                    2.68888497e-02,
                    9.09272541e-02,
                    2.68888497e-02,
                    4.79939142e-02,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                    0.00000000e00,
                ],
            ]
        )
        a2 = np.array(
            [
                2.00000000e-02,
                -1.27216162e-01,
                -3.34978685e-02,
                -2.00000000e-02,
                8.72000000e-01,
                -2.60000000e-01,
                -4.60000000e-01,
                -2.20000000e-01,
                -2.20000000e-01,
                6.00000000e-02,
                4.20000000e-01,
                -1.80000000e-01,
                -4.60000000e-01,
                -2.20000000e-01,
                -2.20000000e-01,
                6.20000000e-01,
                7.80000000e-01,
                3.80000000e-01,
                1.00622747e-01,
                7.36135591e-02,
                5.36875734e-01,
                -2.60000000e-01,
                -3.80000000e-01,
                -1.40000000e-01,
                -3.80000000e-01,
                2.77555756e-17,
                -1.40000000e-01,
                -5.82574174e-02,
                -9.75448830e-02,
                -8.31641223e-02,
                -2.20000000e-01,
                -1.30350690e-01,
                -1.30350690e-01,
                1.00004623e-01,
                1.41807468e-01,
                1.41807468e-01,
            ]
        )

        nt.assert_almost_equal(Ain, a1, decimal=4)  # type: ignore
        nt.assert_almost_equal(Bin, a2, decimal=4)  # type: ignore

    def test_hessiane(self):
        deg = np.pi / 180
        mm = 1e-3
        tool_offset = (103) * mm

        l0 = rtb.ET.tz(0.333) * rtb.ET.Rz(jindex=0)

        l1 = rtb.ET.Rx(-90 * deg) * rtb.ET.Rz(jindex=1)

        l2 = rtb.ET.Rx(90 * deg) * rtb.ET.tz(0.316) * rtb.ET.Rz(jindex=2)

        l3 = rtb.ET.tx(0.0825) * rtb.ET.Rx(90 * deg) * rtb.ET.Rz(jindex=3)

        l4 = (
            rtb.ET.tx(-0.0825)
            * rtb.ET.Rx(-90 * deg)
            * rtb.ET.tz(0.384)
            * rtb.ET.Rz(jindex=4)
        )

        l5 = rtb.ET.Rx(90 * deg) * rtb.ET.Rz(jindex=5)

        l6 = (
            rtb.ET.tx(0.088)
            * rtb.ET.Rx(90 * deg)
            * rtb.ET.tz(0.107)
            * rtb.ET.Rz(jindex=6)
        )

        ee = rtb.ET.tz(tool_offset) * rtb.ET.Rz(-np.pi / 4)

        r = rtb.Robot(l0 + l1 + l2 + l3 + l4 + l5 + l6 + ee)

        q1 = np.array([1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9])
        q2 = [1.4, 0.2, 1.8, 0.7, 0.1, 3.1, 2.9]
        q3 = np.expand_dims(q1, 0)
        q4 = np.expand_dims(q1, 1)

        H0 = r.hessian0(q1)
        He = np.empty((r.n, 6, r.n))
        T = r.fkine(q1, include_base=False).A

        for i in range(r.n):
            He[i, :, :] = tr2jac(T.T) @ H0[i, :, :]

        J = r.jacobe(q1)

        nt.assert_array_almost_equal(r.hessiane(q1), He)
        nt.assert_array_almost_equal(r.hessiane(q2), He)
        nt.assert_array_almost_equal(r.hessiane(q3), He)
        nt.assert_array_almost_equal(r.hessiane(q4), He)

        nt.assert_array_almost_equal(r.hessiane(Je=J), He)
        nt.assert_array_almost_equal(r.hessiane(Je=J), He)
        nt.assert_array_almost_equal(r.hessiane(Je=J), He)
        nt.assert_array_almost_equal(r.hessiane(Je=J), He)

    def test_erobot(self):
        ets = rtb.ETS(rtb.ET.Rz())
        robot = rtb.ERobot(
            ets, name="myname", manufacturer="I made it", comment="other stuff"
        )
        self.assertEqual(robot.name, "myname")
        self.assertEqual(robot.manufacturer, "I made it")
        self.assertEqual(robot.comment, "other stuff")

    def test_erobot2(self):
        ets = rtb.ETS2(rtb.ET2.R())
        robot = rtb.ERobot2(
            ets, name="myname", manufacturer="I made it", comment="other stuff"
        )
        self.assertEqual(robot.name, "myname")
        self.assertEqual(robot.manufacturer, "I made it")
        self.assertEqual(robot.comment, "other stuff")

    def test_qlim_setters(self):
        et = rtb.ET.Rz(qlim=[-1, 1])
        ets = rtb.ETS([et])
        l = rtb.Link(ets)
        r = rtb.Robot([l])

        nt.assert_almost_equal(et.qlim, np.array([-1, 1]))
        nt.assert_almost_equal(ets.qlim, np.array([[-1, 1]]).T)
        nt.assert_almost_equal(l.qlim, np.array([-1, 1]))
        nt.assert_almost_equal(r.qlim, np.array([[-1, 1]]).T)

        et.qlim = [-2, 2]
        nt.assert_almost_equal(et.qlim, np.array([-2, 2]))
        nt.assert_almost_equal(ets.qlim, np.array([[-1, 1]]).T)
        nt.assert_almost_equal(l.qlim, np.array([-1, 1]))
        nt.assert_almost_equal(r.qlim, np.array([[-1, 1]]).T)

        ets.qlim = np.array([[-2, 2]]).T
        nt.assert_almost_equal(et.qlim, np.array([-2, 2]))
        nt.assert_almost_equal(ets.qlim, np.array([[-2, 2]]).T)
        nt.assert_almost_equal(l.qlim, np.array([-2, 2]))
        nt.assert_almost_equal(r.qlim, np.array([[-2, 2]]).T)

        l.qlim = [-3, 3]
        nt.assert_almost_equal(et.qlim, np.array([-2, 2]))
        nt.assert_almost_equal(ets.qlim, np.array([[-3, 3]]).T)
        nt.assert_almost_equal(l.qlim, np.array([-3, 3]))
        nt.assert_almost_equal(r.qlim, np.array([[-3, 3]]).T)

        r.qlim = np.array([[-4, 4]]).T
        nt.assert_almost_equal(et.qlim, np.array([-2, 2]))
        nt.assert_almost_equal(ets.qlim, np.array([[-4, 4]]).T)
        nt.assert_almost_equal(l.qlim, np.array([-4, 4]))
        nt.assert_almost_equal(r.qlim, np.array([[-4, 4]]).T)


    def test_dynamics_requires_dynamic_parameters(self):
        # a kinematics-only model must raise, not return zeros or a confusing error
        robot = rtb.models.Panda()
        q = np.zeros(robot.n)
        self.assertFalse(robot.hasdynamics)
        calls = [
            lambda: robot.gravload(q),
            lambda: robot.inertia(q),
            lambda: robot.coriolis(q, q),
            lambda: robot.rne(q, q, q),
            lambda: robot.accel(q, q, q),
            lambda: robot.itorque(q, q),
        ]
        for call in calls:
            with self.assertRaisesRegex(ValueError, "no dynamic parameters"):
                call()

    def test_hasdynamics(self):
        self.assertTrue(rtb.models.DH.Panda().hasdynamics)
        # the first link of the DH Puma560 has zero mass, the others do not
        puma = rtb.models.DH.Puma560()
        self.assertEqual(puma.links[0].m, 0)
        self.assertTrue(puma.hasdynamics)
        q = np.zeros(puma.n)
        self.assertEqual(puma.gravload(q).shape, (puma.n,))

    def test_table(self):
        from ansitable import ANSITable

        # the link table is the one that print(robot) shows
        for robot in [rtb.models.ETS.Panda(), rtb.models.ETS.Puma560()]:
            table = robot.table()
            self.assertIsInstance(table, ANSITable)
            self.assertIn(str(table), str(robot))

            s = str(robot.table(border="ascii"))
            self.assertFalse(any("\u2500" <= c <= "\u257f" for c in s))
            for line in s.splitlines():
                if line.startswith("+"):
                    self.assertTrue(set(line) <= {"+", "-"})
                elif line:
                    self.assertEqual(line[0], "|")

            md = table.markdown()
            lines = [line for line in md.splitlines() if line.strip()]
            # header row, separator row, then one row per link
            self.assertEqual(len(lines), len(robot.links) + 2)
            self.assertTrue(all(line.startswith("|") for line in lines))


if __name__ == "__main__":  # pragma nocover
    unittest.main()
