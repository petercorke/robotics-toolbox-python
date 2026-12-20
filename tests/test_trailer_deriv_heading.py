"""
``VehicleTrailer.deriv``: the second and later trailers follow the trailer before them.
"""

import numpy as np
import pytest

from roboticstoolbox import Bicycle
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer

L1 = L2 = 1.0


def trailer_poses(path, m):
    """Pose of every trailer at every row of ``path``, from the geometry of the hitches"""
    poses = np.zeros((len(path), m, 3))
    for k, q in enumerate(path):
        x, y, theta = q[:3]
        for i in range(m):
            hitch = np.r_[x, y] - L1 * np.r_[np.cos(theta), np.sin(theta)]
            theta = theta + q[3 + i]  # turned by the hitch angle from what is before
            x, y = hitch - L2 * np.r_[np.cos(theta), np.sin(theta)]
            poses[k, i] = x, y, theta
    return poses


def run(m, dt=0.001, T=3):
    vt = VehicleTrailer(
        Bicycle(dt=dt), [Trailer(L1=L1, L2=L2) for _ in range(m)]
    )
    return vt.run(T, control=(1, 0.3), animate=False)


@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_no_trailer_axle_slides_sideways(m):
    path = run(m)
    poses = trailer_poses(path, m)

    for i in range(m):
        velocity = np.diff(poses[:, i, :2], axis=0) / 0.001
        heading = poses[1:, i, 2]
        sideways = -velocity[:, 0] * np.sin(heading) + velocity[:, 1] * np.cos(heading)
        speed = np.linalg.norm(velocity, axis=1)

        # an axle rolls: there is no velocity across it, up to the integration error
        assert np.max(np.abs(sideways)) < 0.01 * np.max(speed)
