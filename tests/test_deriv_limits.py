"""
Speed and acceleration limits: ``deriv`` applies them but does not change the speed that
the acceleration limit is relative to, only ``step`` does.
"""

import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import Bicycle, DiffSteer, Unicycle


def started(veh):
    veh.init(animate=False)
    return veh


def test_speed_and_acceleration_limits_apply_in_order():
    veh = started(Bicycle(speed_max=1.0, accel_max=2.0, dt=0.1))

    applied = [veh.u_limited((v, 0))[0] for v in [5] * 7 + [0] * 7]

    nt.assert_allclose(
        applied, [0.2, 0.4, 0.6, 0.8, 1, 1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0, 0], atol=1e-12
    )


def test_a_step_applies_the_limits_once():
    veh = started(Bicycle(accel_max=1.0, dt=0.1))

    veh.step((5, 0), animate=False)

    assert veh.x[0] == pytest.approx(0.01)
    assert veh._v_prev[0] == pytest.approx(0.1)


@pytest.mark.parametrize("model", [Bicycle, Unicycle, DiffSteer])
def test_deriv_does_not_change_what_the_next_step_does(model):
    veh = started(model(accel_max=1.0, dt=0.1))
    demand = (5, 5) if model is DiffSteer else (5, 0)

    for _ in range(3):
        veh.deriv([0, 0, 0], demand)
    veh.step(demand, animate=False)

    assert veh.x[0] == pytest.approx(0.01)  # not 0.04


def test_deriv_still_applies_the_limits():
    veh = started(Bicycle(speed_max=2.0, accel_max=1.0, dt=0.1))

    # from rest, the first step can only reach 0.1
    nt.assert_allclose(veh.deriv([0, 0, 0], (5, 0)), [0.1, 0, 0], atol=1e-12)
    # and without limits it is the demand
    nt.assert_allclose(veh.deriv([0, 0, 0], (5, 0), limits=False), [5, 0, 0])


def test_deriv_applies_the_limits_relative_to_the_speed_so_far():
    veh = started(Bicycle(accel_max=1.0, dt=0.1))
    for _ in range(4):
        veh.step((5, 0), animate=False)  # now at 0.4

    nt.assert_allclose(veh.deriv([0, 0, 0], (5, 0)), [0.5, 0, 0], atol=1e-12)
    assert veh._v_prev[0] == pytest.approx(0.4)


@pytest.mark.parametrize("model", [Bicycle, Unicycle])
def test_u_limited_can_be_asked_not_to_remember(model):
    veh = started(model(accel_max=1.0, dt=0.1))

    veh.u_limited((5, 0.5), update=False)
    assert veh._v_prev == [0]

    veh.u_limited((5, 0.5))
    assert veh._v_prev[0] == pytest.approx(0.1)


def test_diffsteer_u_limited_can_be_asked_not_to_remember():
    veh = started(DiffSteer(accel_max=1.0, dt=0.1))

    veh.u_limited((5, 5), update=False)
    assert veh._v_prev_L == [0] and veh._v_prev_R == [0]

    veh.u_limited((5, 5))
    assert veh._v_prev_L[0] == pytest.approx(0.1)
    assert veh._v_prev_R[0] == pytest.approx(0.1)
