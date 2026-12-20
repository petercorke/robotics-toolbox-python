"""
Vehicle plots: ``grid`` and ``follow`` for ``run``, ``animate`` and ``run_animation``.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import Bicycle
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def grid_is_on(ax):
    return all(line.get_visible() for line in ax.xaxis.get_gridlines())


def straight(workspace=(-5, 5, -2, 2)):
    return Bicycle(animation="car", workspace=list(workspace), dt=0.01)


# --- grid -----------------------------------------------------------------------


def test_the_grid_is_on_by_default():
    veh = straight()
    veh.run(0.1, control=(1, 0))

    assert grid_is_on(veh._ax)


def test_the_grid_can_be_turned_off():
    veh = straight()
    veh.run(0.1, control=(1, 0), grid=False)

    assert not grid_is_on(veh._ax)


def test_the_grid_is_on_again_for_the_next_run():
    veh = straight()
    veh.run(0.1, control=(1, 0), grid=False)
    veh.run(0.1, control=(1, 0))

    assert grid_is_on(veh._ax)


# --- follow ---------------------------------------------------------------------


def test_the_plot_is_fixed_by_default():
    veh = straight()
    veh.run(0.5, control=(40, 0))

    nt.assert_allclose(veh._ax.get_xlim(), [-5, 5])
    nt.assert_allclose(veh._ax.get_ylim(), [-2, 2])


def test_the_view_follows_the_vehicle():
    veh = straight()
    path = veh.run(0.5, control=(40, 0), follow=True)
    x, y = path[-1][:2]

    assert x > 5  # it has left the fixed view
    nt.assert_allclose(veh._ax.get_xlim(), [x - 5, x + 5])
    nt.assert_allclose(veh._ax.get_ylim(), [y - 2, y + 2])


def test_the_view_keeps_its_size_and_the_axes_stay_equal():
    veh = straight()
    veh.run(0.5, control=(40, 0), follow=True)
    x0, x1 = veh._ax.get_xlim()
    y0, y1 = veh._ax.get_ylim()

    assert (x1 - x0, y1 - y0) == pytest.approx((10, 4))
    assert veh._ax.get_aspect() == 1.0


def test_follow_is_off_again_for_the_next_run():
    veh = straight()
    veh.run(0.5, control=(40, 0), follow=True)
    veh.run(0.5, control=(40, 0))

    nt.assert_allclose(veh._ax.get_xlim(), [-5, 5])


def test_a_single_number_workspace_gives_a_square_view():
    veh = Bicycle(animation="car", workspace=6, dt=0.01)
    path = veh.run(0.5, control=(40, 0), follow=True)

    nt.assert_allclose(veh._ax.get_xlim(), path[-1][0] + np.array([-6, 6]))
    nt.assert_allclose(veh._ax.get_ylim(), path[-1][1] + np.array([-6, 6]))


def test_the_workspace_for_a_run_is_the_size_of_the_view():
    veh = straight()
    path = veh.run(0.5, control=(40, 0), follow=True, workspace=[-1, 1, -1, 1])

    nt.assert_allclose(veh._ax.get_xlim(), path[-1][0] + np.array([-1, 1]))


def test_follow_needs_a_workspace():
    veh = Bicycle(animation="car", dt=0.01)

    with pytest.raises(ValueError, match="workspace"):
        veh.run(0.1, control=(1, 0), follow=True)


def test_the_view_follows_the_lead_vehicle_of_a_trailer():
    veh = VehicleTrailer(
        Bicycle(animation="car", workspace=[-5, 5, -2, 2], dt=0.01),
        [Trailer(L1=1, L2=1, animation="box"), Trailer(L1=1, L2=1, animation="box")],
    )
    path = veh.run(0.5, control=(40, 0), follow=True)

    x, y = path[-1][:2]
    nt.assert_allclose(veh.vehicle._ax.get_xlim(), [x - 5, x + 5])
    nt.assert_allclose(veh.vehicle._ax.get_ylim(), [y - 2, y + 2])


# --- animate and run_animation --------------------------------------------------


def test_a_replay_follows_the_vehicle_when_it_is_played_later():
    veh = straight()
    path = veh.run(0.5, control=(40, 0), animate=False)

    # the animation is returned and played after animate() has returned
    anim = veh.animate(path, follow=True)
    anim._func(len(path) - 1)

    x, y = path[-1][:2]
    nt.assert_allclose(veh._ax.get_xlim(), [x - 5, x + 5])
    nt.assert_allclose(veh._ax.get_ylim(), [y - 2, y + 2])


def test_a_replay_does_not_follow_by_default():
    veh = straight()
    path = veh.run(0.5, control=(40, 0), animate=False)

    anim = veh.animate(path)
    anim._func(len(path) - 1)

    nt.assert_allclose(veh._ax.get_xlim(), [-5, 5])


def test_a_replay_can_be_made_without_the_grid():
    veh = straight()
    path = veh.run(0.5, control=(1, 0), animate=False)

    veh.animate(path, grid=False)

    assert not grid_is_on(veh._ax)


def test_run_animation_takes_grid_and_follow():
    veh = straight()

    html = veh.run_animation(0.5, control=(40, 0), format="jshtml", follow=True, grid=False)

    assert isinstance(html, str)
    assert not grid_is_on(veh._ax)
    nt.assert_allclose(veh._ax.get_xlim()[1] - veh._ax.get_xlim()[0], 10)


def test_follow_in_a_replay_needs_a_workspace():
    veh = Bicycle(animation="car", dt=0.01)
    path = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)

    with pytest.raises(ValueError, match="workspace"):
        veh.animate(path, follow=True)
