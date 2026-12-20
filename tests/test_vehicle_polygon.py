"""
``VehiclePolygon``: a scale that is one value or ``(sx, sy)``, and the origin marker.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as nt
import pytest
from matplotlib.colors import to_rgba

from roboticstoolbox.mobile.Animations import VehiclePolygon


@pytest.fixture(autouse=True)
def fresh_axes():
    plt.figure()
    yield plt.gca()
    plt.close("all")


# --- scale ----------------------------------------------------------------------


def test_a_single_scale_scales_x_and_y():
    base = VehiclePolygon("box")._coords
    nt.assert_allclose(VehiclePolygon("box", scale=3)._coords, 3 * base)


@pytest.mark.parametrize("scale", [(2, 3), [2, 3], np.array([2, 3])])
def test_a_pair_scales_x_and_y_separately(scale):
    base = VehiclePolygon("box")._coords
    nt.assert_allclose(
        VehiclePolygon("box", scale=scale)._coords, np.diag([2, 3]) @ base
    )


@pytest.mark.parametrize("scale", [(1, 2, 3), []])
def test_a_scale_of_the_wrong_length_is_an_error(scale):
    with pytest.raises(ValueError, match="scale"):
        VehiclePolygon("box", scale=scale)


def test_the_caller_s_vertices_are_not_changed():
    v = np.array([[0, 1, 1], [0, 0, 1]])
    VehiclePolygon(v, scale=(2, 3))
    nt.assert_array_equal(v, [[0, 1, 1], [0, 0, 1]])


# --- origin_style ---------------------------------------------------------------


def test_there_is_no_origin_marker_by_default(fresh_axes):
    a = VehiclePolygon("car")
    a.add()
    a.update([1, 2, 0])

    assert a._origin_marker is None
    assert len(fresh_axes.lines) == 0


def test_an_empty_origin_style_gives_a_black_circle(fresh_axes):
    a = VehiclePolygon("car", origin_style={})
    a.add()

    assert len(fresh_axes.patches) == 1
    assert len(fresh_axes.lines) == 1
    assert a._origin_marker.get_marker() == "o"
    assert to_rgba(a._origin_marker.get_markerfacecolor()) == to_rgba("k")
    assert a._origin_marker.get_linestyle() == "None"


def test_the_origin_marker_moves_with_the_vehicle():
    a = VehiclePolygon("car", origin_style={})
    a.add()

    for q in ([1, 2, 0.5], [3, 4, np.pi / 2], [-1, 0, 0]):
        a.update(q)
        nt.assert_allclose(a._origin_marker.get_xydata(), [q[:2]])


def test_the_origin_marker_moves_with_a_scaled_vehicle():
    # the marker is at the origin of the vertices, whatever the scale
    a = VehiclePolygon("car", scale=(4, 2), origin_style={})
    a.add()
    a.update([1, 2, 0])

    nt.assert_allclose(a._origin_marker.get_xydata(), [[1, 2]])


def test_the_origin_style_can_be_a_dict():
    a = VehiclePolygon("car", origin_style=dict(color="r", markersize=12, marker="s"))
    a.add()

    assert a._origin_marker.get_marker() == "s"
    assert a._origin_marker.get_markersize() == 12
    assert to_rgba(a._origin_marker.get_markerfacecolor()) == to_rgba("r")


def test_a_dict_is_merged_over_the_defaults():
    a = VehiclePolygon("car", origin_style=dict(markersize=12))
    a.add()

    assert a._origin_marker.get_markersize() == 12
    assert a._origin_marker.get_marker() == "o"
    assert to_rgba(a._origin_marker.get_markerfacecolor()) == to_rgba("k")


def test_the_origin_style_can_be_a_format_string():
    a = VehiclePolygon("car", origin_style="rs")
    a.add()

    assert a._origin_marker.get_marker() == "s"
    assert to_rgba(a._origin_marker.get_markerfacecolor()) == to_rgba("r")
    assert to_rgba(a._origin_marker.get_markeredgecolor()) == to_rgba("r")


def test_a_bad_format_string_is_an_error():
    with pytest.raises(ValueError):
        VehiclePolygon("car", origin_style="rsx!")


def test_the_origin_marker_is_removed_with_the_animation(fresh_axes):
    a = VehiclePolygon("car", origin_style={})
    a.add()
    assert len(fresh_axes.patches) == 1
    assert len(fresh_axes.lines) == 1

    del a

    assert len(fresh_axes.patches) == 0
    assert len(fresh_axes.lines) == 0


# --- origin ---------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["car", "pbox", "box", "triangle"])
def test_a_named_shape_has_its_origin_at_the_rear_by_default(shape):
    x = VehiclePolygon(shape)._coords[0]

    assert x.min() == 0
    assert x.max() == 1


@pytest.mark.parametrize("shape", ["car", "pbox", "box", "triangle"])
def test_the_origin_is_a_fraction_of_the_length(shape):
    for origin in (0, 0.25, 0.5, 1):
        x = VehiclePolygon(shape, origin=origin)._coords[0]

        nt.assert_allclose([x.min(), x.max()], [-origin, 1 - origin], atol=1e-12)


def test_the_origin_is_never_moved_in_y():
    base = VehiclePolygon("car")._coords
    moved = VehiclePolygon("car", origin=0.5)._coords

    nt.assert_allclose(moved[1], base[1])


def test_the_origin_is_before_the_scale():
    x = VehiclePolygon("car", scale=(4, 2), origin=0.25)._coords[0]

    nt.assert_allclose([x.min(), x.max()], [-1, 3])


def test_vertices_are_used_as_they_are_without_an_origin():
    v = np.array([[1.0, 3, 3], [0, 0, 1]])

    nt.assert_allclose(VehiclePolygon(v)._coords, v)


def test_the_origin_of_vertices_is_a_fraction_of_their_x_range():
    v = np.array([[1.0, 3, 3], [0, 0, 1]])

    nt.assert_allclose(VehiclePolygon(v, origin=0)._coords[0], [0, 2, 2])
    nt.assert_allclose(VehiclePolygon(v, origin=0.5)._coords[0], [-1, 1, 1])
    nt.assert_allclose(VehiclePolygon(v, origin=1)._coords[0], [-2, 0, 0])
    nt.assert_array_equal(v, [[1, 3, 3], [0, 0, 1]])  # the caller's array is intact
