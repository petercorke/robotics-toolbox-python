"""
The poses and hitch points of a vehicle with trailers, and drawing the hitch.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest
from matplotlib.colors import to_rgba

from roboticstoolbox import Bicycle, VehiclePolygon
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# --- VehicleTrailer.poses ---------------------------------------------------------


def test_one_trailer_straight_behind():
    vt = VehicleTrailer(Bicycle(), Trailer(L1=1, L2=2))
    poses, hitches = vt.poses([5, 3, 0, 0])

    nt.assert_allclose(hitches[0], [4, 3])  # L1 behind the vehicle
    nt.assert_allclose(poses[1], [2, 3, 0])  # L2 behind the hitch


def test_the_trailer_heading_is_the_hitch_angle_from_the_vehicle():
    vt = VehicleTrailer(Bicycle(), Trailer(L1=1, L2=2))
    poses, hitches = vt.poses([0, 0, np.pi / 2, 0.5])

    nt.assert_allclose(hitches[0], [0, -1], atol=1e-12)
    nt.assert_allclose(poses[1][2], np.pi / 2 + 0.5)
    # the hitch is L2 in front of the trailer origin, along the trailer heading
    phi = poses[1][2]
    nt.assert_allclose(
        poses[1][:2] + 2 * np.r_[np.cos(phi), np.sin(phi)], hitches[0], atol=1e-12
    )


def test_each_trailer_follows_the_one_before():
    vt = VehicleTrailer(
        Bicycle(), [Trailer(L1=1, L2=1), Trailer(L1=0.5, L2=1.5), Trailer()]
    )
    q = [1, 2, 0.3, 0.4, -0.2, 0.1]
    poses, hitches = vt.poses(q)

    assert len(poses) == 4
    assert len(hitches) == 3
    nt.assert_allclose(poses[0], q[:3])
    # heading accumulates the hitch angles
    nt.assert_allclose([p[2] for p in poses], np.cumsum([0.3, 0.4, -0.2, 0.1]))
    for k, trailer in enumerate(vt.trailers):
        lead, follower = poses[k], poses[k + 1]
        # the hitch is L1 behind the one before, and L2 in front of the trailer
        nt.assert_allclose(
            hitches[k], lead[:2] - trailer._L1 * np.r_[np.cos(lead[2]), np.sin(lead[2])]
        )
        nt.assert_allclose(
            hitches[k],
            follower[:2]
            + trailer._L2 * np.r_[np.cos(follower[2]), np.sin(follower[2])],
        )


# --- hitch_style -----------------------------------------------------------------


def make(hitch_style):
    vt = VehicleTrailer(
        Bicycle(workspace=10, animation=VehiclePolygon("car")),
        Trailer(
            L1=1,
            L2=2,
            animation=VehiclePolygon("box", hitch_style=hitch_style),
        ),
    )
    vt.init(animate=True)
    return vt


def test_there_is_no_hitch_by_default():
    vt = make(None)

    assert vt.trailers[0]._animation._hitch is None


def test_the_hitch_is_a_black_line_with_a_hollow_circle_at_the_hitch_point():
    vt = make({})
    line = vt.trailers[0]._animation._hitch

    assert to_rgba(line.get_color()) == to_rgba("k")
    assert line.get_marker() == "o"
    assert line.get_markerfacecolor() == "none"
    assert line.get_markevery() == [1]  # only the middle point is marked


def test_the_hitch_line_runs_from_the_vehicle_through_the_hitch_to_the_trailer():
    vt = make({})
    vt.run(vt.dt, control=(1, 0.2))  # one step

    poses, hitches = vt.poses(vt._x)
    x, y = vt.trailers[0]._animation._hitch.get_data()
    nt.assert_allclose(np.c_[x, y], [poses[0][:2], hitches[0], poses[1][:2]])


def test_the_hitch_style_can_be_a_dict_or_a_format_string():
    line = make(dict(color="r", markersize=12))
    hitch = line.trailers[0]._animation._hitch
    assert to_rgba(hitch.get_color()) == to_rgba("r")
    assert hitch.get_markersize() == 12
    assert hitch.get_markerfacecolor() == "none"

    hitch = make("b-").trailers[0]._animation._hitch
    assert to_rgba(hitch.get_color()) == to_rgba("b")
    assert hitch.get_markerfacecolor() == "none"


def test_the_hitch_is_removed_with_the_animation():
    vt = make({})
    ax = vt.vehicle._ax
    n = len(ax.lines)

    del vt.trailers[0]._animation

    assert len(ax.lines) == n - 1


# --- the motion model ------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("delta", [0.3, -0.5])
def test_no_trailer_axle_slides_sideways(n, delta):
    # the rear axle of each trailer can only move along the trailer heading
    vt = VehicleTrailer(Bicycle(), [Trailer(L1=1, L2=1.5) for _ in range(n)])
    q = np.r_[0, 0, 0.3, [delta * (-1) ** k for k in range(n)]]

    dq = vt.deriv(q, (1.0, 0.3), limits=False)
    eps = 1e-6
    poses0, _ = vt.poses(q)
    poses1, _ = vt.poses(q + eps * dq)

    for p0, p1 in zip(poses0, poses1):
        v = (p1[:2] - p0[:2]) / eps
        sideways = -np.sin(p0[2]) * v[0] + np.cos(p0[2]) * v[1]
        assert abs(sideways) < 1e-4


def test_the_hitch_angle_rate_is_the_change_of_heading_relative_to_the_one_before():
    vt = VehicleTrailer(Bicycle(), [Trailer(), Trailer()])
    q = np.r_[0, 0, 0.3, 0.4, -0.2]
    dq = vt.deriv(q, (1.0, 0.3), limits=False)
    eps = 1e-6
    poses0, _ = vt.poses(q)
    poses1, _ = vt.poses(q + eps * dq)

    headings_rate = [(b[2] - a[2]) / eps for a, b in zip(poses0, poses1)]
    nt.assert_allclose(headings_rate, np.cumsum(dq[2:]), atol=1e-5)


# --- the rig owns the control ------------------------------------------------------


def seen_by(control_for):
    """Run a short drive, and return what the control was given: (class name, len(x))"""
    seen = []

    def spy(veh, t, x):
        seen.append((type(veh).__name__, len(x)))
        return (1, 0.1)

    vt = control_for(spy)
    vt.run(0.3, animate=False)
    return seen[0]


def rig():
    return VehicleTrailer(Bicycle(dt=0.1), [Trailer(L1=1, L2=1)])


def test_a_control_function_is_given_the_rig_and_the_full_state():
    def make(spy):
        vt = rig()
        vt.control = spy
        return vt

    assert seen_by(make) == ("VehicleTrailer", 4)


def test_a_control_function_given_to_run_is_given_the_rig():
    seen = []
    rig().run(
        0.2, control=lambda veh, t, x: (seen.append(type(veh).__name__), (1, 0))[1],
        animate=False,
    )

    assert seen[0] == "VehicleTrailer"


def test_a_control_given_to_the_vehicle_is_taken_over_by_the_rig():
    def make(spy):
        return VehicleTrailer(Bicycle(dt=0.1, control=spy), [Trailer(L1=1, L2=1)])

    assert seen_by(make) == ("VehicleTrailer", 4)


def test_a_driver_is_attached_to_the_rig_and_initialised_once():
    from roboticstoolbox import RandomPath

    drv = RandomPath(workspace=10)
    inits = []
    original = drv.init
    drv.init = lambda ax=None: (inits.append(ax), original(ax))[1]
    vt = rig()

    vt.run(0.3, control=drv, animate=False)

    assert drv.vehicle is vt
    assert inits == [None]


def test_the_limits_of_the_lead_vehicle_apply_to_the_control_of_the_rig():
    vt = VehicleTrailer(Bicycle(dt=0.1, speed_max=1.0), [Trailer(L1=1, L2=1)])

    vt.run(0.1, control=lambda veh, t, x: (5, 0), animate=False)

    assert vt.vehicle._v_prev[0] == pytest.approx(1.0)


def test_a_control_can_stop_the_simulation_of_the_rig():
    def stop_after_three(veh, t, x):
        if t > 0.25:
            veh.stopsim()
        return (1, 0)

    path = rig().run(5, control=stop_after_three, animate=False)

    assert len(path) < 10


def test_step_takes_an_explicit_control_for_the_rig():
    vt = rig()
    vt.init(animate=False)

    vt.step((1, 0.1), animate=False)

    assert vt.x[0] > 0
