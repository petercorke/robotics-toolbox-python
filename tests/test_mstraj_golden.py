"""
``mstraj``: golden-file tests and the cases that agree with the MATLAB Toolbox.

The golden file ``tests/data/mstraj_golden.npz`` holds the result of ``mstraj`` for a
few multi-axis cases, as they were when the file was made.  It is a regression
test: it says that the result has not changed, not that it is right, so each case
is also checked against what any correct result must satisfy (the invariants), and
the cases that are in the MATLAB Toolbox are checked against it.

If ``mstraj`` is changed on purpose, make the file again and look at the difference
in the pull request::

    RTB_UPDATE_GOLDEN=1 pytest tests/test_mstraj_golden.py
"""

import os
from pathlib import Path

import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import mstraj

GOLDEN = Path(__file__).parent / "data" / "mstraj_golden.npz"

# five via points for three axes, the first is where the motion starts
VIA = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 2.0, -1.0],
        [3.0, 0.0, 1.0],
        [2.0, -2.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
)

# the arguments of each case, and what makes it different from the others
CASES = {
    # speed limit on each axis, a blend of 0.4 s between segments
    "qdmax_blend": dict(viapoints=VIA, dt=0.05, tacc=0.4, qdmax=[1, 1.5, 2]),
    # the time of each segment is given, not the speed
    "tsegment_blend": dict(viapoints=VIA, dt=0.05, tacc=0.4, tsegment=[1, 1.5, 2, 1]),
    # no blend, so the velocity changes at each via point, one speed for every axis
    "no_blend": dict(viapoints=VIA, dt=0.05, tacc=0, qdmax=1),
    # a blend time for each segment, and a start and finish that are moving
    "tacc_each_start_finish_moving": dict(
        viapoints=VIA,
        dt=0.05,
        tacc=[0.2, 0.4, 0.4, 0.6],
        qdmax=1,
        qd0=[0.1, 0, 0],
        qdf=[0, 0, -0.1],
    ),
    # the start is given, it is not the first via point
    "q0_given": dict(
        viapoints=VIA[1:], dt=0.05, tacc=0.3, qdmax=[2, 2, 2], q0=[-1, 1, 0]
    ),
}


def run(name):
    return mstraj(**CASES[name])


def to_record(traj):
    """The arrays of a trajectory, for the golden file"""
    return {
        "t": traj.t,
        "q": traj.q,
        "qd": traj.qd,
        "qdd": traj.qdd,
        "arrive": traj.arrive,
        # slowest axis (nan if not applicable), segment time and clock of each segment
        "info": np.array(
            [[np.nan if s is None else s, st, c] for s, st, c in traj.info]
        ),
    }


def test_the_golden_file_is_updated_on_request():
    """Not a test: makes the golden file when RTB_UPDATE_GOLDEN is set"""
    if not os.environ.get("RTB_UPDATE_GOLDEN"):
        pytest.skip("RTB_UPDATE_GOLDEN is not set")
    GOLDEN.parent.mkdir(exist_ok=True)
    data = {
        f"{name}/{key}": value
        for name in CASES
        for key, value in to_record(run(name)).items()
    }
    np.savez_compressed(GOLDEN, **data)


@pytest.mark.parametrize("name", CASES)
def test_the_result_has_not_changed(name):
    golden = np.load(GOLDEN)
    for key, value in to_record(run(name)).items():
        expected = golden[f"{name}/{key}"]
        assert value.shape == expected.shape, f"{name}/{key}"
        nt.assert_allclose(
            value, expected, rtol=1e-9, atol=1e-9, err_msg=f"{name}/{key}"
        )


# --- what any correct result satisfies -----------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_time_steps_are_dt_and_the_arrays_are_the_same_length(name):
    traj = run(name)
    n = len(traj.t)

    assert traj.q.shape == traj.qd.shape == traj.qdd.shape == (n, 3)
    nt.assert_allclose(np.diff(traj.t), CASES[name]["dt"])


@pytest.mark.parametrize("name", CASES)
def test_the_motion_ends_at_the_last_via_point(name):
    traj = run(name)

    nt.assert_allclose(traj.q[-1], CASES[name]["viapoints"][-1], atol=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_the_motion_ends_at_the_final_velocity(name):
    traj = run(name)
    qdf = CASES[name].get("qdf", np.zeros(3))

    if CASES[name]["tacc"] != 0:
        nt.assert_allclose(traj.qd[-1], qdf, atol=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_the_path_follows_the_velocity(name):
    traj = run(name)
    dt = CASES[name]["dt"]

    # the change in position over a time step is the mean of the velocity at either
    # end of it, to within the change of the acceleration; not at the corners of a
    # motion without blends, where the velocity jumps
    if CASES[name]["tacc"] != 0:
        step = np.diff(traj.q, axis=0)
        mean_velocity = 0.5 * (traj.qd[1:] + traj.qd[:-1])
        nt.assert_allclose(
            step, mean_velocity * dt, atol=0.25 * np.abs(traj.qdd).max() * dt**2
        )


@pytest.mark.parametrize("name", CASES)
def test_the_speed_limit_is_not_exceeded(name):
    traj = run(name)
    qdmax = CASES[name].get("qdmax")

    if qdmax is not None and CASES[name]["tacc"] == 0:
        # without blends the velocity is the speed of the segment
        assert np.all(np.abs(traj.qd) <= np.broadcast_to(qdmax, (1, 3)) + 1e-9)


@pytest.mark.parametrize("name", CASES)
def test_the_segments_arrive_in_order(name):
    traj = run(name)

    assert np.all(np.diff(traj.arrive) > 0)
    # one planned arrival for each via point that is not the start
    assert len(traj.arrive) == len(CASES[name]["viapoints"]) - (
        1 if "q0" not in CASES[name] else 0
    )


# --- the path starts at the start and is first order continuous --------------------


def start_of(name):
    kw = CASES[name]
    return np.asarray(kw["q0"] if "q0" in kw else kw["viapoints"][0], dtype=float)


@pytest.mark.parametrize("name", CASES)
def test_the_first_row_is_the_start_at_time_zero(name):
    traj = run(name)

    assert traj.t[0] == 0
    nt.assert_allclose(traj.q[0], start_of(name), atol=1e-12)
    nt.assert_allclose(traj.qd[0], CASES[name].get("qd0", np.zeros(3)), atol=1e-12)


@pytest.mark.parametrize("name", CASES)
def test_the_motion_reaches_each_via_point_at_its_arrival_time(name):
    traj = run(name)
    dt = CASES[name]["dt"]
    via = np.asarray(CASES[name]["viapoints"])
    via = via if "q0" in CASES[name] else via[1:]

    if CASES[name]["tacc"] == 0:
        # without blends the path passes through the via points at the planned times
        for t, point in zip(traj.arrive, via):
            nt.assert_allclose(traj.q[round(t / dt)], point, atol=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_the_path_has_no_jumps_in_position(name):
    traj = run(name)
    dt = CASES[name]["dt"]

    # a step is never more than the greatest velocity of the two samples it joins
    step = np.abs(np.diff(traj.q, axis=0))
    greatest = np.maximum(np.abs(traj.qd[1:]), np.abs(traj.qd[:-1]))
    assert np.all(
        step <= greatest * dt + 0.25 * np.abs(traj.qdd).max() * dt**2 + 1e-9
    )


@pytest.mark.parametrize("name", [n for n in CASES if CASES[n]["tacc"] != 0])
def test_the_path_has_no_jumps_in_velocity(name):
    traj = run(name)
    dt = CASES[name]["dt"]

    # a step in velocity is never more than the acceleration times the time step.  Not
    # the first step: the first blend has only a few samples, and the acceleration
    # between the start and the first sample is more than any of the samples show
    jump = np.abs(np.diff(traj.qd, axis=0))[1:]
    assert np.all(jump <= 1.5 * np.abs(traj.qdd).max() * dt + 1e-9)


# --- the ways of giving the time of a segment ---------------------------------------


def test_a_scalar_segment_time_is_the_time_of_every_segment():
    via = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])

    scalar = mstraj(via, dt=0.1, tacc=0.2, tsegment=2.0)
    listed = mstraj(via, dt=0.1, tacc=0.2, tsegment=[2.0, 2.0])

    nt.assert_array_equal(scalar.q, listed.q)


def test_a_function_can_give_the_segment_time():
    via = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 0.0]])

    # a time of the distance divided by 2.5 units per second
    by_function = mstraj(
        via, dt=0.1, tacc=0.2, segtime=lambda dq: np.linalg.norm(dq) / 2.5
    )
    by_list = mstraj(via, dt=0.1, tacc=0.2, tsegment=[2.0, 1.6])

    nt.assert_allclose(by_function.q, by_list.q)
    assert [i.segtime for i in by_function.info[:2]] == pytest.approx([2.0, 1.6])


@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(qdmax=1, tsegment=[1, 1]),
        dict(qdmax=1, segtime=lambda dq: 1.0),
        dict(tsegment=[1, 1], segtime=lambda dq: 1.0),
    ],
)
def test_exactly_one_of_qdmax_tsegment_and_segtime_is_needed(options):
    via = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])

    with pytest.raises(ValueError, match="exactly one"):
        mstraj(via, dt=0.1, tacc=0.2, **options)


# --- the MATLAB Toolbox -------------------------------------------------------


def test_a_motion_without_blends_agrees_with_the_matlab_toolbox():
    # Peter Corke ran, in the MATLAB Robotics Toolbox on 2026-12-20,
    #   via = [0 0; 1 2; 3 0]; mstraj(via(2:end,:), [], [1 2], via(1,:), 0.1, 0)
    # which has 30 rows that start at [0.1 0.2], one time step after the start.  The
    # first segment takes 1 s and goes to [1 2], the second takes 2 s to [3 0].
    # The Python version has the start as well, as its first row.
    via = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])

    traj = mstraj(via, dt=0.1, tacc=0, tsegment=[1.0, 2.0])

    k = np.arange(1, 11)[:, None]
    first = k * 0.1 * np.array([1.0, 2.0])
    k = np.arange(1, 21)[:, None]
    second = np.array([1.0, 2.0]) + k * 0.1 * np.array([1.0, -1.0])
    nt.assert_allclose(traj.q[0], via[0], atol=1e-12)
    nt.assert_allclose(traj.q[1:], np.vstack([first, second]), atol=1e-12)
    assert traj.q.shape == (31, 2)
