"""Tests of the format strings and style merging of ``roboticstoolbox.tools.plot``."""

import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import pytest
from matplotlib.axes._base import _process_plot_format
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.text import Text

from roboticstoolbox.tools.plot import _merge_style, _parse_fmt

COLORS = ["b", "g", "r", "c", "m", "y", "k", "w", "C0", "C3"]
MARKERS = list(".,ov^<>1234sp*hH+xDd|_PX8")
LINESTYLES = ["-", "--", "-.", ":"]


def assert_same_as_matplotlib(fmt):
    """_parse_fmt agrees with what plot() makes of fmt, or both refuse it."""
    try:
        linestyle, marker, color = _process_plot_format(fmt)
    except ValueError:
        with pytest.raises(ValueError):
            _parse_fmt(fmt)
        return
    ours = _parse_fmt(fmt)
    # plot() fills in what the string leaves out, _parse_fmt leaves it out
    assert ours.get("marker", "None") == (marker or "None"), fmt
    assert ours.get("linestyle") == linestyle, fmt
    if color is None:
        assert "color" not in ours, fmt
    else:
        assert mcolors.to_rgba(ours["color"]) == mcolors.to_rgba(color), fmt


class TestParseFmt:
    def test_examples(self):
        assert _parse_fmt("r--") == {"color": "r", "linestyle": "--"}
        assert _parse_fmt("--") == {"linestyle": "--"}
        assert _parse_fmt("go") == {"color": "g", "marker": "o", "linestyle": "None"}
        assert _parse_fmt("C2:") == {"color": "C2", "linestyle": ":"}
        assert _parse_fmt("") == {}
        assert _parse_fmt(None) == {}

    def test_whole_string_color(self):
        assert _parse_fmt("red") == {"color": "red"}
        assert _parse_fmt("#ff8000") == {"color": "#ff8000"}
        assert _parse_fmt("0.5") == {"color": "0.5"}
        # but "1" is the tri_down marker, not a gray level
        assert _parse_fmt("1") == {"marker": "1", "linestyle": "None"}

    def test_invalid(self):
        for fmt in ("rg", "o+", "--:", "q", "C", "rC0"):
            with pytest.raises(ValueError, match="not a valid format string"):
                _parse_fmt(fmt)
        with pytest.raises(TypeError):
            _parse_fmt(3)  # type: ignore[arg-type]

    def test_single_symbols_same_as_matplotlib(self):
        for fmt in COLORS + MARKERS + LINESTYLES:
            assert_same_as_matplotlib(fmt)

    def test_color_marker_linestyle_in_any_order_same_as_matplotlib(self):
        for parts in itertools.product(COLORS, MARKERS, LINESTYLES):
            for order in itertools.permutations(parts):
                assert_same_as_matplotlib("".join(order))


class TestMergeStyle:
    def test_precedence_keywords_then_format_then_defaults(self):
        defaults = {"color": "k", "lw": 2, "linestyle": ":"}
        style = _merge_style(defaults, {"c": "b"}, Line2D, fmt="r--")
        assert style == {"color": "b", "linewidth": 2, "linestyle": "--"}

    def test_format_string_as_the_style(self):
        defaults = {"marker": "*", "markersize": 16, "linestyle": "none"}
        style = _merge_style(defaults, "go", Line2D)
        assert style == {
            "marker": "o",
            "markersize": 16,
            "linestyle": "None",
            "color": "g",
        }

    def test_format_color_is_the_color_of_the_whole_marker(self):
        # without this, "go" over a yellow default marker face would draw a
        # yellow marker
        defaults = {"marker": "*", "markerfacecolor": "y", "markeredgecolor": "k"}
        style = _merge_style(defaults, "go", Line2D)
        assert "markerfacecolor" not in style
        assert "markeredgecolor" not in style
        line = Line2D([0], [0], **style)
        assert line.get_markerfacecolor() == "g"
        assert line.get_markeredgecolor() == "g"

    def test_marker_colors_kept_if_format_has_no_color(self):
        defaults = {"marker": "*", "markerfacecolor": "y", "markeredgecolor": "k"}
        style = _merge_style(defaults, "o", Line2D)
        assert style["markerfacecolor"] == "y"
        assert style["markeredgecolor"] == "k"

    def test_keywords_still_win_over_format_color(self):
        style = _merge_style({}, {"mfc": "y"}, Line2D, fmt="go")
        assert style["color"] == "g"
        assert style["markerfacecolor"] == "y"

    def test_patch(self):
        defaults = {"facecolor": "none", "edgecolor": "k", "linewidth": 2}
        style = _merge_style(defaults, "r--", Polygon)
        assert style == {"linewidth": 2, "color": "r", "linestyle": "--"}
        # Matplotlib warns if color is given with facecolor or edgecolor
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            patch = Polygon([[0, 0], [1, 0], [0, 1]], **style)
        assert patch.get_facecolor() == mcolors.to_rgba("r")
        assert patch.get_edgecolor() == mcolors.to_rgba("r")

    def test_patch_refuses_a_marker(self):
        with pytest.raises(ValueError, match="marker"):
            _merge_style({}, "ro", Polygon)
        with pytest.raises(ValueError, match="marker"):
            _merge_style({}, "o", FancyArrowPatch)

    def test_format_string_only_for_lines_and_patches(self):
        with pytest.raises(ValueError, match="Text"):
            _merge_style({"color": "r"}, "b", Text)
        # but a dict is fine, as before
        assert _merge_style({"color": "r"}, {"c": "b"}, Text) == {"color": "b"}

    def test_one_format_string(self):
        with pytest.raises(ValueError, match="one format string"):
            _merge_style({}, "r", Line2D, fmt="b")

    def test_inputs_not_modified(self):
        defaults = {"color": "k", "markerfacecolor": "y"}
        overrides = {"lw": 3}
        _merge_style(defaults, overrides, Line2D, fmt="go")
        assert defaults == {"color": "k", "markerfacecolor": "y"}
        assert overrides == {"lw": 3}
