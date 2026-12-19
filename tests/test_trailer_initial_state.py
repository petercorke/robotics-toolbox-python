"""
``VehicleTrailer``: every run starts from the initial state, which can be given.
"""

import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import Bicycle
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


def train(**kwargs):
    return VehicleTrailer(
        Bicycle(dt=0.1, **kwargs), [Trailer(L1=1, L2=1), Trailer(L1=1, L2=1)]
    )


def test_every_run_starts_from_the_initial_state():
    vt = train(x0=[1, 2, 0.5])

    first = vt.run(1, control=(1, 0.1), animate=False)
    second = vt.run(1, control=(1, 0.1), animate=False)

    nt.assert_allclose(second, first)


def test_a_run_does_not_change_the_initial_state():
    vt = train(x0=[1, 2, 0.5])
    before = vt.x0.copy()

    vt.run(1, control=(1, 0.1), animate=False)

    nt.assert_array_equal(vt.x0, before)


def test_the_trailers_start_where_the_vehicle_starts_by_default():
    vt = train(x0=[1, 2, 0.5])

    nt.assert_allclose(vt.x0, [1, 2, 0.5, 0, 0])


def test_the_initial_state_of_the_trailers_can_be_given_to_a_run():
    vt = train()

    vt.run(0.1, x0=[3, 4, 1, 0.1, -0.1], control=(0, 0), animate=False)

    nt.assert_allclose(vt.x, [3, 4, 1, 0.1, -0.1])
    nt.assert_allclose(vt.vehicle.x, [3, 4, 1])


def test_the_initial_state_can_be_set_later_and_must_have_every_angle():
    vt = train()
    vt.x0 = [1, 1, 0, 0.2, 0.3]

    first_row = vt.run(0.1, control=(0, 0), animate=False)[0]
    nt.assert_allclose(first_row, [1, 1, 0, 0.2, 0.3])

    with pytest.raises(ValueError):
        vt.x0 = [1, 1, 0]
    with pytest.raises(ValueError):
        VehicleTrailer(Bicycle(), [Trailer()], x0=[0, 0, 0])
