"""
Vehicle speed, acceleration and steering limits: ``deriv`` leaves the memory of the
limits alone, the steering rate limit, and the per-wheel limits of ``DiffSteer``.
"""

import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import Bicycle, DiffSteer


def started(veh):
    veh.init(animate=False)
    return veh


# --- speed and acceleration -----------------------------------------------------


def test_the_acceleration_limit_uses_the_time_step_of_the_run():
    for dt in (0.1, 0.01):
        veh = Bicycle(accel_max=1.0, dt=0.5)
        path = veh.run(1.0, control=(5, 0), animate=False, dt=dt)

        # the speed after one step is accel_max * dt
        assert veh._v_prev[0] == pytest.approx(1.0)
        assert path[0][0] == pytest.approx(dt * dt)


# --- the memory of what was applied --------------------------------------------


def test_u_limited_can_be_asked_not_to_remember():
    veh = started(Bicycle(accel_max=1.0, steer_rate_max=1.0, dt=0.1))

    veh.u_limited((5, 0.5), update=False)
    assert veh._v_prev == [0]
    assert veh._steer_prev == [0]

    veh.u_limited((5, 0.5))
    assert veh._v_prev[0] == pytest.approx(0.1)
    assert veh._steer_prev[0] == pytest.approx(0.1)


# --- steering rate --------------------------------------------------------------


def test_there_is_no_steering_rate_limit_by_default():
    veh = started(Bicycle(dt=0.1))

    assert veh.steer_rate_max == np.inf
    assert veh.u_limited((1, 0.3))[1] == pytest.approx(0.3)
    assert "steer_rate_max" not in str(veh)


def test_the_steering_angle_ramps_at_the_rate_limit():
    veh = started(Bicycle(steer_rate_max=1.0, dt=0.1))

    gamma = [veh.u_limited((1, 0.35))[1] for _ in range(5)]

    nt.assert_allclose(gamma, [0.1, 0.2, 0.3, 0.35, 0.35])


def test_the_steering_rate_limit_applies_in_both_directions():
    veh = started(Bicycle(steer_rate_max=1.0, dt=0.1))
    for _ in range(3):
        veh.u_limited((1, 0.3))

    gamma = [veh.u_limited((1, -0.3))[1] for _ in range(7)]

    nt.assert_allclose(gamma, [0.2, 0.1, 0, -0.1, -0.2, -0.3, -0.3], atol=1e-12)


def test_the_steering_angle_never_passes_the_steering_limit():
    veh = started(Bicycle(steer_max=0.25, steer_rate_max=1.0, dt=0.1))

    gamma = [veh.u_limited((1, 1.0))[1] for _ in range(5)]

    nt.assert_allclose(gamma, [0.1, 0.2, 0.25, 0.25, 0.25])


def test_the_steering_rate_limit_uses_the_time_step_of_the_run():
    veh = Bicycle(steer_rate_max=1.0, dt=0.5)

    veh.run(0.3, control=(1, 1.0), animate=False, dt=0.05)

    assert veh._steer_prev[0] == pytest.approx(0.3)


def test_each_run_starts_with_the_wheel_straight():
    veh = Bicycle(steer_rate_max=1.0, dt=0.1)
    veh.run(0.5, control=(1, 1.0), animate=False)
    assert veh._steer_prev[0] == pytest.approx(0.5)

    veh.init(animate=False)

    assert veh._steer_prev == [0]


def test_the_steering_rate_limit_shapes_the_path():
    free = Bicycle(dt=0.01).run(2, control=(1, 0.3), animate=False)
    slow = Bicycle(steer_rate_max=0.1, dt=0.01).run(2, control=(1, 0.3), animate=False)

    # turning in slowly the vehicle has turned less
    assert abs(slow[-1][2]) < abs(free[-1][2])


def test_the_steering_rate_limit_is_in_the_description_when_it_is_set():
    assert "steer_rate_max=0.5" in str(Bicycle(steer_rate_max=0.5))


# --- DiffSteer ------------------------------------------------------------------


def test_diffsteer_limits_each_wheel_so_a_turn_becomes_straight():
    # this is what the warning in the DiffSteer documentation describes
    veh = started(DiffSteer(W=1, speed_max=1.0, dt=0.1))

    nt.assert_allclose(veh.u_limited((1, 2)), [1, 1])
    nt.assert_allclose(veh.deriv([0, 0, 0], (1, 2), limits=True), [1, 0, 0])
