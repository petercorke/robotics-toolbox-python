"""
Drivers: ``goal_error``, a ``controller`` that replaces the default one, ``track`` for
pure pursuit, the renamed options, and a control given to ``run`` for that run only.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE2

from roboticstoolbox import Bicycle, PurePursuit, RandomPath
from roboticstoolbox.mobile.drivers import goal_error
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


PATH = np.array([[0.0, 5, 10, 15], [0, 0, 0, 0]])


def rig(**kwargs):
    return VehicleTrailer(
        Bicycle(dt=0.1, workspace=20, **kwargs),
        [Trailer(L1=1, L2=1), Trailer(L1=1, L2=1)],
    )


# --- goal_error -----------------------------------------------------------------


def test_goal_error_of_a_point_ahead_is_its_distance_and_no_heading_error():
    distance, error = goal_error((1, 2, 0), (4, 2))

    assert distance == pytest.approx(3)
    assert error == pytest.approx(0)


def test_goal_error_is_positive_when_the_point_is_on_the_left():
    assert goal_error((0, 0, 0), (1, 1))[1] == pytest.approx(np.pi / 4)
    assert goal_error((0, 0, 0), (1, -1))[1] == pytest.approx(-np.pi / 4)


def test_goal_error_wraps_the_heading_error():
    # pointing at 170 degrees, the point is at -170 degrees: 20 degrees to turn
    error = goal_error((0, 0, np.radians(170)), (-1, -np.tan(np.radians(10))))[1]

    assert error == pytest.approx(np.radians(20))


@pytest.mark.parametrize("pose", [(1, 2, 0.5), [1, 2, 0.5], np.r_[1, 2, 0.5], SE2(1, 2, 0.5)])
def test_goal_error_takes_a_pose_as_a_sequence_or_an_se2(pose):
    distance, error = goal_error(pose, (3, 5))

    assert distance == pytest.approx(np.hypot(2, 3))
    assert error == pytest.approx(np.arctan2(3, 2) - 0.5)


def test_goal_error_in_reverse_measures_the_rear_of_the_vehicle():
    # facing +x, the point is directly behind: no error in reverse, 180 degrees forwards
    assert goal_error((0, 0, 0), (-2, 0), reverse=True)[1] == pytest.approx(0)
    assert abs(goal_error((0, 0, 0), (-2, 0))[1]) == pytest.approx(np.pi)


def test_goal_error_rejects_a_bad_pose():
    with pytest.raises(ValueError):
        goal_error((1, 2), (3, 4))


def test_the_driver_method_uses_the_pose_of_the_vehicle_or_one_given():
    drv = RandomPath(workspace=10)
    veh = Bicycle(control=drv, x0=[1, 2, 0.5])

    assert drv.goal_error((3, 5)) == pytest.approx(goal_error((1, 2, 0.5), (3, 5)))
    assert drv.goal_error((3, 5), pose=(0, 0, 0)) == pytest.approx(
        goal_error((0, 0, 0), (3, 5))
    )


# --- the default controller and a replacement -----------------------------------


def test_the_default_controller_is_a_constant_speed_and_a_proportional_steer():
    drv = RandomPath(workspace=10, speed=2, heading_gain=0.5)
    Bicycle(control=drv, x0=[0, 0, 0])

    speed, steer = drv.driveto((1, 1))

    assert speed == 2
    assert steer == pytest.approx(0.5 * np.pi / 4)


def test_a_controller_replaces_the_default():
    calls = []

    def controller(vehicle, t, x, goal):
        calls.append((vehicle, t, np.array(x), np.array(goal)))
        return (3, -0.25)

    drv = RandomPath(workspace=10, controller=controller)
    veh = Bicycle(control=drv, x0=[0, 0, 0])

    assert tuple(drv.driveto((1, 1))) == (3, -0.25)
    assert calls[0][0] is veh
    assert calls[0][1] == 0
    nt.assert_allclose(calls[0][2], [0, 0, 0])
    nt.assert_allclose(calls[0][3], [1, 1])


def test_a_controller_drives_the_vehicle():
    drv = PurePursuit(PATH, lookahead=2, controller=lambda veh, t, x, goal: (1, 0))

    path = Bicycle(control=drv, dt=0.1, x0=[0, 1, 0]).run(1, animate=False)

    nt.assert_allclose(path[-1][1:], [1, 0], atol=1e-9)  # straight along y=1


def test_a_controller_must_return_a_speed_and_a_steer():
    drv = RandomPath(workspace=10, controller=lambda veh, t, x, goal: (1, 2, 3))
    Bicycle(control=drv)

    with pytest.raises(ValueError, match="speed, steering"):
        drv.driveto((1, 1))


def test_a_driver_can_be_called_as_a_control_function():
    veh = Bicycle()
    called = RandomPath(workspace=10, seed=1)
    attached = RandomPath(workspace=10, seed=1)
    veh_attached = Bicycle(control=attached)

    nt.assert_allclose(called(veh, 0.0, veh.x), attached.demand())
    assert called.vehicle is veh
    assert attached.vehicle is veh_attached


# --- the renamed options --------------------------------------------------------


def test_the_new_names_are_used():
    drv = RandomPath(arrive_tol=0.2, workspace=10, heading_gain=0.7)

    assert drv._arrive_tol == 0.2
    assert drv._heading_gain == 0.7


@pytest.mark.parametrize(
    "make, old",
    [
        (lambda: RandomPath(workspace=10, dthresh=0.2), "dthresh"),
        (lambda: RandomPath(workspace=10, headinggain=0.7), "headinggain"),
        (lambda: PurePursuit(PATH, headinggain=0.7), "headinggain"),
        (lambda: PurePursuit(PATH, goalmarkerstyle=dict(marker="s")), "goalmarkerstyle"),
    ],
)
def test_an_old_name_still_works_with_a_warning_at_the_caller(make, old):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        drv = make()

    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert old in str(caught[0].message)
    assert caught[0].filename == __file__  # not drivers.py
    assert drv is not None


def test_an_old_name_has_its_value():
    with pytest.warns(DeprecationWarning):
        drv = RandomPath(workspace=10, dthresh=0.2, headinggain=0.7)

    assert drv._arrive_tol == 0.2
    assert drv._heading_gain == 0.7


# --- bugs -----------------------------------------------------------------------


def test_the_goal_marker_is_drawn_in_the_axes_given_not_the_current_axes():
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plt.sca(ax1)
    drv = PurePursuit(PATH, workspace=20)
    Bicycle(control=drv)

    drv.init(ax=ax2)

    assert len(ax2.lines) == 2  # the path and the goal
    assert len(ax1.lines) == 0


@pytest.mark.parametrize("dt", [0.1, 0.01, 0.001])
def test_the_random_path_does_not_think_the_vehicle_has_stopped_at_a_small_dt(dt):
    drv = RandomPath(workspace=10, seed=1)
    veh = Bicycle(control=drv, dt=dt)
    goals = []
    new_goal = drv._new_goal
    drv._new_goal = lambda: (goals.append(1), new_goal())[1]

    veh.run(200 * dt, animate=False)

    assert len(goals) <= 4


# --- track ----------------------------------------------------------------------


def test_the_pure_pursuit_tracks_the_vehicle_by_default():
    drv = PurePursuit(PATH, workspace=20)
    vt = rig()
    vt.control = drv
    vt.init(x0=[2, 1, 0, 0.3, 0.1], animate=False)

    nt.assert_allclose(drv._tracked_pose(), [2, 1, 0])


def test_the_pure_pursuit_can_track_a_trailer():
    vt = rig()
    drv = PurePursuit(PATH, workspace=20, track=vt.trailers[1])
    vt.control = drv
    vt.init(x0=[2, 1, 0, 0.3, 0.1], animate=False)

    poses, _ = vt.poses(vt.x)
    nt.assert_allclose(drv._tracked_pose(), poses[2])
    assert not np.allclose(drv._tracked_pose()[:2], vt.x[:2])


def test_the_pure_pursuit_can_track_the_lead_vehicle_of_a_rig():
    vt = rig()
    drv = PurePursuit(PATH, workspace=20, track=vt.vehicle)
    vt.control = drv
    vt.init(x0=[2, 1, 0, 0.3, 0.1], animate=False)

    nt.assert_allclose(drv._tracked_pose(), [2, 1, 0])


def test_the_goal_is_found_from_the_tracked_part():
    vt = rig()
    drv = PurePursuit(PATH, lookahead=1, workspace=20, track=vt.trailers[1])
    vt.control = drv
    vt.init(x0=[10, 0, 0, 0, 0], animate=False)  # the last trailer is 4 back, at x=6

    goals = []
    drv.driveto = lambda goal: (goals.append(np.array(goal)), np.r_[1, 0])[1]
    drv.demand()

    nt.assert_allclose(goals[0], [10, 0])  # the first point >= 1 beyond x=6 is at 10


def test_a_trailer_of_another_rig_is_an_error_when_the_run_starts():
    other = rig()
    drv = PurePursuit(PATH, workspace=20, track=other.trailers[0])
    vt = rig()

    with pytest.raises(ValueError, match="track"):
        vt.run(0.1, control=drv, animate=False)


def test_a_trailer_cannot_be_tracked_on_a_vehicle_without_trailers():
    vt = rig()
    drv = PurePursuit(PATH, workspace=20, track=vt.trailers[0])

    with pytest.raises(ValueError, match="track"):
        Bicycle(control=drv, dt=0.1).run(0.1, animate=False)


def test_a_track_that_is_a_string_must_be_vehicle():
    with pytest.raises(ValueError, match="track"):
        PurePursuit(PATH, track="trailer")


def test_a_controller_for_reversing_a_trailer_is_given_the_rig_and_the_goal():
    seen = []

    def controller(veh, t, x, goal):
        poses, _ = veh.poses(x)
        distance, error = goal_error(poses[-1], goal, reverse=True)
        seen.append((type(veh).__name__, len(x), distance, error))
        return (-1, 0)

    vt = rig()
    drv = PurePursuit(PATH, lookahead=2, workspace=20, track=vt.trailers[1], controller=controller)

    vt.run(0.3, x0=[8, 0, 0, 0, 0], control=drv, animate=False)

    assert seen[0][:2] == ("VehicleTrailer", 5)
    assert seen[0][2] > 0


# --- a control given to run is for that run --------------------------------------


def test_a_control_given_to_run_is_for_that_run_only():
    veh = Bicycle(control=(1, 0), dt=0.1)

    veh.run(0.5, control=(2, 0), animate=False)

    assert veh.control == (1, 0)


def test_the_vehicle_control_is_used_when_run_has_none():
    veh = Bicycle(control=(1, 0), dt=0.1)
    veh.run(0.5, control=(2, 0), animate=False)

    path = veh.run(0.5, animate=False)

    assert path[-1][0] == pytest.approx(0.5)  # at speed 1, not 2


def test_a_driver_given_to_run_is_not_kept_and_the_old_driver_is_attached_again():
    own = RandomPath(workspace=10, seed=1)
    other = RandomPath(workspace=10, seed=2)
    veh = Bicycle(control=own, dt=0.1)

    veh.run(0.3, control=other, animate=False)

    assert veh.control is own
    assert own.vehicle is veh


def test_the_control_is_put_back_when_the_run_fails():
    veh = Bicycle(control=(1, 0), dt=0.1)

    with pytest.raises(ValueError):
        veh.run(0.5, control="bad", animate=False)

    assert veh.control == (1, 0)


def test_a_vehicle_with_no_control_has_none_again_after_a_run():
    veh = Bicycle(dt=0.1)

    veh.run(0.3, control=(1, 0), animate=False)

    assert veh.control is None


def test_a_rig_puts_its_control_back_too():
    vt = rig()
    vt.control = lambda veh, t, x: (1, 0)
    own = vt.control

    vt.run(0.3, control=lambda veh, t, x: (2, 0), animate=False)

    assert vt.control is own


# --- forward progress along the path ---------------------------------------------


# out along y=0, up at x=10, back along y=5, down at x=5.5: crosses the first leg at (5.5, 0)
CROSSING = np.array(
    [
        list(range(0, 11)) + [10, 10, 10, 10, 10] + [9, 8, 7, 6] + [5.5] * 5,
        [0] * 11 + [1, 2, 3, 4, 5] + [5] * 4 + [4, 3, 2, 1, 0],
    ],
    dtype=float,
)


def test_the_closest_point_is_searched_for_forward_from_the_last_one():
    drv = PurePursuit(CROSSING, lookahead=1, workspace=20)
    veh = Bicycle(control=drv, x0=[5.2, 0, np.pi / 2])  # on the second visit to (5.5, 0)
    drv.init()
    goals = []
    drv.driveto = lambda goal: (goals.append(np.array(goal)), np.r_[1, 0])[1]

    drv._progress = 19  # (5.5, 4), on the way down
    drv.demand()

    assert drv._progress >= 19
    assert goals[0][0] == 5.5  # ahead on the way down, not back on the first leg
    assert goals[0][1] < 4


def test_without_the_progress_the_closest_point_would_have_been_the_first_leg():
    # (5, 0) is 0.2 away, on the first leg, and (5.5, 0) is 0.3 away on the second
    d = np.linalg.norm(CROSSING.T - np.array([5.2, 0]), axis=1)

    assert np.argmin(d) == 5


def test_the_progress_only_goes_forward_and_starts_again_with_each_run():
    path = np.array([np.arange(0.0, 10), np.zeros(10)])
    drv = PurePursuit(path, lookahead=2, workspace=20)
    veh = Bicycle(control=drv, dt=0.1, x0=[0, 0, 0])
    progress = []
    demand = drv.demand
    drv.demand = lambda: (progress.append(drv._progress), demand())[1]

    veh.run(3, animate=False)
    first = drv._progress

    assert first > 0
    assert progress == sorted(progress)

    veh.init(animate=False)
    assert drv._progress == 0


def test_goal_error_is_exported_from_the_package():
    import roboticstoolbox as rtb
    from roboticstoolbox.mobile import goal_error

    assert rtb.goal_error is goal_error
