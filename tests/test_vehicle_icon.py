"""
``VehicleIcon``: the marker at the vehicle origin, ``origin_style``.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest
from matplotlib.colors import to_rgba

from roboticstoolbox import Bicycle, VehicleIcon


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def icon_file(tmp_path):
    path = tmp_path / "icon.png"
    plt.imsave(path, np.random.default_rng(0).random((20, 40, 3)))
    return str(path)


def added(icon):
    plt.figure()
    plt.gca().set_aspect("equal")
    icon.add()
    return plt.gca()


def test_there_is_no_origin_marker_by_default(icon_file):
    ax = added(VehicleIcon(icon_file))

    assert len(ax.lines) == 0


def test_an_empty_origin_style_gives_a_black_circle(icon_file):
    icon = VehicleIcon(icon_file, origin_style={})
    ax = added(icon)

    assert len(ax.lines) == 1
    marker = icon._origin_marker
    assert marker.get_marker() == "o"
    assert to_rgba(marker.get_markerfacecolor()) == to_rgba("k")
    assert marker.get_linestyle() == "None"


def test_the_marker_is_drawn_above_the_icon(icon_file):
    icon = VehicleIcon(icon_file, origin_style={})
    added(icon)

    assert icon._origin_marker.get_zorder() > icon._object.get_zorder()


def test_the_marker_moves_with_the_vehicle_not_with_the_icon_origin(icon_file):
    # origin is where the icon rotates about, in the image; the marker is at the
    # vehicle origin, wherever that is in the image
    icon = VehicleIcon(icon_file, origin=0.2, scale=4, origin_style={})
    added(icon)

    for q in ([1, 2, 0.5], [3, 4, np.pi / 2], [-1, 0, 0]):
        icon.update(q)
        nt.assert_allclose(icon._origin_marker.get_xydata(), [q[:2]])


def test_the_origin_style_can_be_a_dict_or_a_format_string(icon_file):
    icon = VehicleIcon(icon_file, origin_style=dict(color="r", marker="s"))
    added(icon)
    assert icon._origin_marker.get_marker() == "s"
    assert to_rgba(icon._origin_marker.get_markerfacecolor()) == to_rgba("r")

    icon = VehicleIcon(icon_file, origin_style="b^")
    added(icon)
    assert icon._origin_marker.get_marker() == "^"
    assert to_rgba(icon._origin_marker.get_markerfacecolor()) == to_rgba("b")


def test_the_marker_is_removed_with_the_icon(icon_file):
    icon = VehicleIcon(icon_file, origin_style={})
    ax = added(icon)
    assert len(ax.lines) == 1

    del icon

    assert len(ax.lines) == 0
    assert len(ax.images) == 0


def test_an_icon_marker_runs_in_a_simulation(icon_file):
    veh = Bicycle(
        workspace=10, animation=VehicleIcon(icon_file, scale=2, origin_style={})
    )
    veh.run(0.5, control=(1, 0.2))

    marker = veh._animation._origin_marker
    nt.assert_allclose(marker.get_xydata(), [veh.x[:2]])


# --- origin ---------------------------------------------------------------------


def extent(icon_file, **kwargs):
    icon = VehicleIcon(icon_file, scale=4, **kwargs)
    added(icon)
    return icon._object.get_extent()  # left, right, bottom, top


def test_the_icon_origin_is_at_the_rear_by_default(icon_file):
    # the image is 40 wide and 20 high, so 4 by 2 at scale 4
    nt.assert_allclose(extent(icon_file), [0, 4, -1, 1])


@pytest.mark.parametrize("origin", [0.25, 0.5, 1])
def test_the_icon_origin_is_a_fraction_of_the_length(icon_file, origin):
    nt.assert_allclose(
        extent(icon_file, origin=origin), [-4 * origin, 4 * (1 - origin), -1, 1]
    )


def test_the_icon_origin_is_at_the_vertical_middle_of_a_tall_image(tmp_path):
    path = tmp_path / "tall.png"
    plt.imsave(path, np.random.default_rng(0).random((40, 20, 3)))

    # the larger side is scale long, so 2 wide and 4 high
    nt.assert_allclose(extent(str(path), origin=0.5), [-1, 1, -2, 2])


def test_a_pair_for_the_icon_origin_is_deprecated_and_its_x_is_used(icon_file):
    with pytest.warns(DeprecationWarning, match="origin"):
        icon = VehicleIcon(icon_file, scale=4, origin=(0.25, 0.9))
    added(icon)

    nt.assert_allclose(icon._object.get_extent(), [-1, 3, -1, 1])
