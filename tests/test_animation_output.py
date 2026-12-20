"""
The code that turns a Matplotlib animation into a video, shared by the vehicle, the EKF
and the particle filter.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib import animation

from roboticstoolbox.tools.plot import _check_animation_output, _render_animation


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def make_animation():
    fig, ax = plt.subplots()
    (line,) = ax.plot([0], [0])
    anim = animation.FuncAnimation(
        fig, lambda k: line.set_data([0, k], [0, k]), frames=3, interval=10, repeat=False
    )
    return fig, anim


@pytest.mark.parametrize("format", [None, "html", "jshtml", "gif", "mp4"])
def test_the_known_formats_are_accepted(format):
    _check_animation_output(format, "file")


def test_an_unknown_format_is_an_error():
    with pytest.raises(ValueError, match="unknown format"):
        _check_animation_output("avi", "file")


@pytest.mark.parametrize("format", ["gif", "mp4"])
def test_a_video_file_format_needs_a_file_name(format):
    with pytest.raises(ValueError, match="file is required"):
        _check_animation_output(format, None)


@pytest.mark.parametrize("format", [None, "html", "jshtml"])
def test_the_formats_that_can_be_returned_do_not_need_a_file(format):
    _check_animation_output(format, None)


def test_none_returns_the_animation_and_keeps_the_figure():
    fig, anim = make_animation()

    assert _render_animation(anim, fig, None, None, 0.1) is anim
    assert plt.fignum_exists(fig.number)


def test_jshtml_is_returned_as_a_string_and_closes_the_figure():
    fig, anim = make_animation()

    html = _render_animation(anim, fig, "jshtml", None, 0.1)

    assert isinstance(html, str) and "<script" in html
    assert not plt.fignum_exists(fig.number)


def test_jshtml_can_be_written_to_a_file(tmp_path):
    fig, anim = make_animation()
    out = tmp_path / "video.html"

    assert _render_animation(anim, fig, "jshtml", str(out), 0.1) is None

    assert "<script" in out.read_text()
    assert not plt.fignum_exists(fig.number)


def test_a_gif_is_written_to_a_file(tmp_path):
    fig, anim = make_animation()
    out = tmp_path / "video.gif"

    assert _render_animation(anim, fig, "gif", str(out), 0.1) is None

    assert out.read_bytes()[:3] == b"GIF"
    assert not plt.fignum_exists(fig.number)


def test_a_bad_format_stops_before_the_work_of_rendering():
    fig, anim = make_animation()

    with pytest.raises(ValueError):
        _render_animation(anim, fig, "avi", None, 0.1)

    assert plt.fignum_exists(fig.number)
