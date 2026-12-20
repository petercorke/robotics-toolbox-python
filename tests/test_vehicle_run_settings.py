"""
``run(dt=..., workspace=...)``: a time step and workspace for one run.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import Bicycle, VehiclePolygon
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def bicycle(**kwargs):
    return Bicycle(workspace=10, animation=VehiclePolygon("car"), **kwargs)


# --- dt ---------------------------------------------------------------------------


def test_dt_defaults_to_the_vehicle_s():
    veh = bicycle(dt=0.1)
    path = veh.run(1, control=(1, 0.2), animate=False)

    assert path.shape[0] == 10


def test_dt_sets_the_number_of_steps_and_the_step():
    veh = bicycle(dt=0.1)
    path = veh.run(1, control=(1, 0), animate=False, dt=0.5)

    assert path.shape[0] == 2
    nt.assert_allclose(path[:, 0], [0.5, 1.0])  # speed 1, 0.5 s a step


def test_dt_applies_to_one_run_only():
    veh = bicycle(dt=0.1)
    veh.run(1, control=(1, 0), animate=False, dt=0.5)

    assert veh.dt == 0.1
    assert veh.run(1, control=(1, 0), animate=False).shape[0] == 10


def test_dt_is_put_back_if_the_run_fails():
    veh = bicycle(dt=0.1)

    with pytest.raises(ValueError):
        veh.run(1, control="not a control", animate=False, dt=0.5)

    assert veh.dt == 0.1


def test_dt_sets_the_acceleration_limit_step():
    # the speed rises by accel_max * dt = 0.5 a step: 0.5, then 1, so the distances
    # moved in the 0.5 s steps are 0.25 and 0.5
    veh = bicycle(dt=0.1, accel_max=1.0)
    path = veh.run(1, control=(10, 0), animate=False, dt=0.5)

    nt.assert_allclose(np.diff(np.r_[0, path[:, 0]]), [0.25, 0.5])


@pytest.mark.parametrize("dt", [0, -0.1])
def test_dt_must_be_positive(dt):
    with pytest.raises(ValueError, match="dt"):
        bicycle().run(1, control=(1, 0), animate=False, dt=dt)


def test_the_time_axis_of_the_plot_uses_the_dt_of_the_run():
    veh = bicycle(dt=0.1)
    veh.run(1, control=(1, 0), animate=False, dt=0.5)
    veh.plot_xyt()

    nt.assert_allclose(plt.gca().lines[0].get_xdata(), [0, 0.5])


# --- workspace --------------------------------------------------------------------


def test_workspace_defaults_to_the_vehicle_s():
    veh = bicycle()
    veh.run(0.3, control=(1, 0))

    nt.assert_allclose(plt.gca().get_xlim(), [-10, 10])


def test_workspace_sets_the_axes_for_one_run_only():
    veh = bicycle()
    veh.run(0.3, control=(1, 0), workspace=[0, 5, -1, 3])

    nt.assert_allclose(plt.gca().get_xlim(), [0, 5])
    nt.assert_allclose(plt.gca().get_ylim(), [-1, 3])
    nt.assert_allclose(veh.workspace, [-10, 10, -10, 10])


# --- vehicle with trailers --------------------------------------------------------


def make_trailer_vehicle():
    return VehicleTrailer(bicycle(dt=0.1), Trailer(L1=1, L2=1))


def test_a_vehicle_with_trailers_takes_dt_and_workspace():
    vt = make_trailer_vehicle()
    path = vt.run(1, control=(1, 0), dt=0.5, workspace=[0, 5, -1, 3])

    assert path.shape[0] == 2
    nt.assert_allclose(plt.gca().get_xlim(), [0, 5])
    assert vt.dt == 0.1
    nt.assert_allclose(vt.vehicle.workspace, [-10, 10, -10, 10])
