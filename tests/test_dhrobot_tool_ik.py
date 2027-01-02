import numpy as np
import pytest

import roboticstoolbox as rtb


@pytest.mark.parametrize("solver", ["ik_LM", "ik_NR", "ik_GN", "ikine_NR", "ikine_GN"])
def test_dh_ik_with_tool_reaches_target(solver):
    # the pure-Python solvers need the pseudo-inverse for a 7-joint robot
    kwargs = {"pinv": True} if solver.startswith("ikine_") else {}
    panda = rtb.models.DH.Panda()  # ships with a 103 mm tool
    T = panda.fkine(panda.qr)
    sol = getattr(panda, solver)(T, q0=panda.qr + 0.1, **kwargs)
    assert sol.success
    assert np.linalg.norm(panda.fkine(sol.q).t - T.t) < 1e-3


def test_dh_jacobian_and_hessian_with_tool_match_ets():
    panda = rtb.models.DH.Panda()
    q = panda.qr
    ets = panda.ets()
    np.testing.assert_allclose(panda.jacob0(q), ets.jacob0(q), atol=1e-9)
    np.testing.assert_allclose(panda.jacobe(q), ets.jacobe(q), atol=1e-9)
    np.testing.assert_allclose(panda.hessiane(q), ets.hessiane(q), atol=1e-9)
