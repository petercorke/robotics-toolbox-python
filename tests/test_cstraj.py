"""
``cstraj``: a trajectory through a set of poses, with translation and rotation each
first order continuous.
"""

import numpy as np
import numpy.testing as nt
import pytest
import spatialmath.base as smb
from spatialmath import SE3

from roboticstoolbox import PoseTrajectory, cstraj

# poses that turn about three different axes, so that a blend cannot be about one axis
VIA = SE3(
    [
        SE3.Trans(0, 0, 0),
        SE3.Trans(1, 0, 0.5) * SE3.Rz(np.pi / 2),
        SE3.Trans(1, 1, 0.5) * SE3.Rz(np.pi / 2) * SE3.Rx(np.pi / 3),
        SE3.Trans(0, 1, 0) * SE3.Ry(-0.6),
    ]
)
DT = 0.02


def run(**kwargs):
    options = dict(dt=DT, tacc=0.5, vmax=0.5, wmax=1.0)
    options.update(kwargs)
    return cstraj(VIA, **options)


def turn(a, b):
    """The rotation vector, in the world frame, that turns the rotation a into b"""
    return smb.trlog(b @ a.T, twist=True)


def test_the_result_is_a_pose_trajectory():
    traj = run()

    assert isinstance(traj, PoseTrajectory)
    assert len(traj) == len(traj.T) == len(traj.t)
    assert traj.sd.shape == (len(traj), 6)
    assert traj.t[0] == 0
    nt.assert_allclose(np.diff(traj.t), DT)


def test_it_starts_at_the_first_pose_and_ends_at_the_last():
    traj = run()

    nt.assert_allclose(traj.T[0].A, VIA[0].A, atol=1e-12)
    nt.assert_allclose(traj.T[-1].A, VIA[-1].A, atol=1e-9)


def test_every_orientation_is_a_rotation():
    traj = run()

    for T in traj.T:
        nt.assert_allclose(T.R @ T.R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(T.R) == pytest.approx(1)


def test_without_blends_the_path_passes_through_the_via_poses_at_their_arrival_times():
    traj = run(tacc=0)

    for k, t in enumerate(traj.arrive, start=1):
        nt.assert_allclose(traj.T[round(t / DT)].A, VIA[k].A, atol=1e-9)


def test_the_angular_velocity_is_the_rate_of_change_of_orientation():
    traj = run()
    Rs = [T.R for T in traj.T]
    w_fd = np.array([turn(a, b) / DT for a, b in zip(Rs, Rs[1:])])
    w_mean = 0.5 * (traj.sd[1:, 3:] + traj.sd[:-1, 3:])

    nt.assert_allclose(w_fd, w_mean, atol=0.02)


def test_the_linear_velocity_is_the_rate_of_change_of_position():
    traj = run()
    p = np.array([T.t for T in traj.T])
    v_mean = 0.5 * (traj.sd[1:, :3] + traj.sd[:-1, :3])

    nt.assert_allclose(np.diff(p, axis=0) / DT, v_mean, atol=0.02)


def test_a_motion_without_blends_turns_about_one_axis_at_a_constant_rate_in_each_segment():
    traj = run(tacc=0)
    # the first segment is a turn of 90 degrees about z
    first = traj.sd[1 : round(traj.arrive[0] / DT) + 1, 3:]

    nt.assert_allclose(first, np.tile(first[0], (len(first), 1)), atol=1e-12)
    nt.assert_allclose(first[0] / np.linalg.norm(first[0]), [0, 0, 1], atol=1e-12)


def test_a_turn_about_one_axis_stays_about_that_axis():
    via = SE3([SE3(), SE3.Rz(1.2)])

    traj = cstraj(via, dt=DT, tacc=0.4, tsegment=3.0)

    for T in traj.T:
        nt.assert_allclose(smb.trlog(T.R, twist=True)[:2], [0, 0], atol=1e-12)
    assert np.all(traj.sd[:, 5] >= -1e-12)
    nt.assert_allclose(traj.sd[:, 3:5], 0, atol=1e-12)


def test_the_angular_velocity_has_no_jumps():
    traj = run()

    # a step of the angular velocity is a small part of its greatest value, and it
    # is the same across a blend as in the middle of one
    jump = np.abs(np.diff(traj.sd[:, 3:], axis=0)).max()
    assert jump < 0.25 * np.abs(traj.sd[:, 3:]).max()


def test_the_angular_velocity_joins_the_segment_after_a_blend_without_a_step():
    traj = run()

    for k in range(3):
        # the angular velocity of the constant turn of segment k, in the world frame
        R0, R1 = VIA[k].R, VIA[k + 1].R
        w_line = R0 @ smb.trlog(R0.T @ R1, twist=True) / traj.info[k].segtime
        on_line = np.abs(traj.sd[:, 3:] - w_line).max(axis=1) < 1e-9
        # where the angular velocity first becomes that of the segment, after a blend
        i = next(i for i in range(1, len(on_line)) if on_line[i] and not on_line[i - 1])

        step_in = np.abs(traj.sd[i, 3:] - traj.sd[i - 1, 3:]).max()
        step_before = np.abs(traj.sd[i - 1, 3:] - traj.sd[i - 2, 3:]).max()
        # a blend that ends with the wrong velocity has a step here, many times the
        # steps before it; a blend that ends right has a smaller one, as the
        # acceleration goes to zero
        assert step_in <= 2 * step_before + 1e-3, f"segment {k}"


def test_the_orientation_has_no_jumps():
    traj = run()
    Rs = [T.R for T in traj.T]
    step = np.array([np.linalg.norm(turn(a, b)) for a, b in zip(Rs, Rs[1:])])

    # the greatest step is the greatest angular velocity of two samples times dt
    wmax = np.linalg.norm(traj.sd[:, 3:], axis=1)
    assert np.all(step <= np.maximum(wmax[1:], wmax[:-1]) * DT * 1.05 + 1e-9)


def test_initial_and_final_spatial_velocity_are_obeyed():
    qd0 = np.array([0.05, -0.02, 0.01, 0.1, 0.0, -0.2])
    qdf = np.array([0.0, 0.03, 0.0, -0.1, 0.2, 0.0])

    traj = run(qd0=qd0, qdf=qdf)

    nt.assert_allclose(traj.sd[0], qd0, atol=1e-12)
    nt.assert_allclose(traj.sd[-1], qdf, atol=1e-9)
    nt.assert_allclose(traj.T[-1].A, VIA[-1].A, atol=1e-9)


def test_by_default_it_starts_and_ends_at_rest():
    traj = run()

    nt.assert_allclose(traj.sd[0], 0, atol=1e-12)
    nt.assert_allclose(traj.sd[-1], 0, atol=1e-9)


def test_the_segment_time_is_the_slower_of_translation_and_rotation():
    traj = run(tacc=0, vmax=2.0, wmax=0.5)

    angles = [
        np.linalg.norm(smb.trlog(VIA[k].R.T @ VIA[k + 1].R, twist=True))
        for k in range(3)
    ]
    dist = [np.linalg.norm(VIA[k + 1].t - VIA[k].t) for k in range(3)]
    expected = [np.ceil(max(d / 2.0, a / 0.5) / DT) * DT for d, a in zip(dist, angles)]
    nt.assert_allclose([i.segtime for i in traj.info[:3]], expected)


def test_a_scalar_segment_time_is_the_time_of_every_segment():
    scalar = cstraj(VIA, dt=DT, tacc=0.3, tsegment=2.5)
    listed = cstraj(VIA, dt=DT, tacc=0.3, tsegment=[2.5, 2.5, 2.5])

    nt.assert_array_equal(scalar.T.A, listed.T.A)


def test_a_function_can_give_the_segment_time():
    def segtime(dp, angle):
        return 2.5 + 0 * angle

    by_function = cstraj(VIA, dt=DT, tacc=0.3, segtime=segtime)
    listed = cstraj(VIA, dt=DT, tacc=0.3, tsegment=2.5)

    nt.assert_allclose(by_function.T.A, listed.T.A)


@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(vmax=1.0),
        dict(wmax=1.0),
        dict(vmax=1.0, wmax=1.0, tsegment=2.0),
        dict(tsegment=2.0, segtime=lambda dp, angle: 2.0),
    ],
)
def test_one_way_of_finding_the_segment_time_is_needed(options):
    with pytest.raises(ValueError):
        cstraj(VIA, dt=DT, tacc=0.3, **options)


def test_wrong_sizes_are_errors():
    with pytest.raises(ValueError):
        cstraj(VIA, dt=DT, tacc=0.3, tsegment=[1, 2])
    with pytest.raises(ValueError):
        cstraj(VIA, dt=DT, tacc=[0.3, 0.3], tsegment=2.0)
    with pytest.raises(ValueError):
        cstraj(VIA[0], dt=DT, tacc=0.3, tsegment=2.0)
    with pytest.raises(ValueError):
        run(qd0=[0, 0, 0])
