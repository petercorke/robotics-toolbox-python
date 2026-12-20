"""
``animate(path)`` replays a recorded path, and ``run_animation()`` is ``run()`` then it.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest
from matplotlib import animation
from spatialmath import SE2

from roboticstoolbox import Bicycle, RandomPath, VehiclePolygon
from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def bicycle(**kwargs):
    return Bicycle(workspace=10, animation=VehiclePolygon("car"), dt=0.1, **kwargs)


def with_trailers():
    return VehicleTrailer(
        bicycle(),
        [
            Trailer(L1=1, L2=1, animation=VehiclePolygon("box", hitch_style={})),
            Trailer(L1=1, L2=1, animation=VehiclePolygon("box", hitch_style={})),
        ],
    )


# --- animate ----------------------------------------------------------------------


def test_animate_returns_an_animation_with_a_frame_per_row():
    veh = bicycle()
    path = veh.run(1, control=(1, 0.2), animate=False)
    anim = veh.animate(path)

    assert isinstance(anim, animation.FuncAnimation)
    assert anim._save_count == len(path) == 10


def test_a_frame_shows_that_row_of_the_path():
    veh = bicycle()
    path = veh.run(1, control=(1, 0.2), animate=False)
    anim = veh.animate(path)

    anim._func(4)

    # the polygon is at the pose in that row of the path (the polygon is closed, so
    # it repeats the first vertex)
    expected = (SE2(path[4]) * veh._animation._coords).T
    nt.assert_allclose(veh._animation._object.get_xy()[:-1], expected)


def test_animate_does_not_simulate_or_use_the_state():
    veh = bicycle()
    path = veh.run(1, control=(1, 0.2), animate=False)
    x, hist = veh.x.copy(), veh.x_hist.copy()
    anim = veh.animate(path)
    for k in range(len(path)):
        anim._func(k)

    nt.assert_array_equal(veh.x, x)
    nt.assert_array_equal(veh.x_hist, hist)


def test_animate_needs_an_animation():
    veh = Bicycle()
    with pytest.raises(ValueError, match="animation"):
        veh.animate(np.zeros((3, 3)))


@pytest.mark.parametrize("format", ["gif", "mp4"])
def test_a_file_is_required_for_gif_and_mp4(format):
    veh = bicycle()
    with pytest.raises(ValueError, match="file is required"):
        veh.animate(np.zeros((3, 3)), format=format)


def test_an_unknown_format_is_an_error():
    with pytest.raises(ValueError, match="unknown format"):
        bicycle().animate(np.zeros((3, 3)), format="bad")


def test_a_gif_is_written(tmp_path):
    veh = bicycle()
    path = veh.run(0.5, control=(1, 0.2), animate=False)
    out = tmp_path / "v.gif"

    assert veh.animate(path, format="gif", file=str(out)) is None
    assert out.read_bytes()[:3] == b"GIF"


def test_jshtml_is_returned_and_the_figure_is_closed():
    veh = bicycle()
    path = veh.run(0.5, control=(1, 0.2), animate=False)
    html = veh.animate(path, format="jshtml")

    assert "<script" in html
    assert plt.get_fignums() == []


def test_the_figure_is_kept_when_the_animation_is_returned():
    veh = bicycle()
    veh.animate(veh.run(0.3, control=(1, 0), animate=False))

    assert len(plt.get_fignums()) == 1


def test_a_vehicle_with_trailers_is_animated_with_its_hitches(tmp_path):
    vt = with_trailers()
    path = vt.run(1, control=(1, 0.3), animate=False)
    assert path.shape == (10, 5)
    assert plt.get_fignums() == []  # animate=False makes no figure

    anim = vt.animate(path)
    anim._func(7)

    poses, hitches = vt.poses(path[7])
    line = vt.trailers[1]._animation._hitch
    nt.assert_allclose(
        np.c_[line.get_xdata(), line.get_ydata()],
        [poses[1][:2], hitches[1], poses[2][:2]],
    )


# --- run_animation ----------------------------------------------------------------


def test_run_animation_uses_control_and_x0():
    veh = bicycle()
    anim = veh.run_animation(T=1, control=(1, 0), x0=[2, 0, 0])
    for k in range(10):
        anim._func(k)

    # speed 1 from x=2 along x: the history is the path that was animated
    nt.assert_allclose(veh.x_hist[:, 0], 2 + 0.1 * np.arange(1, 11))


def test_run_animation_takes_dt_and_workspace():
    veh = bicycle()
    anim = veh.run_animation(T=1, control=(1, 0), dt=0.5, workspace=[0, 5, -1, 3])

    assert anim._save_count == 2
    nt.assert_allclose(plt.gca().get_xlim(), [0, 5])
    assert veh.dt == 0.1


def test_run_animation_works_with_a_control_set_on_the_vehicle():
    # the book: robot.control = RandomPath(...); robot.run_animation(T=20, format="html")
    veh = bicycle()
    veh.control = RandomPath(workspace=10)
    html = veh.run_animation(T=0.5, format="jshtml")

    assert "<script" in html
