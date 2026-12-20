from __future__ import annotations

import re
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.artist import Artist
from matplotlib.cbook import normalize_kwargs
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# kept here so that ``roboticstoolbox.tools.plot.isnotebook`` still works
from spatialmath.base import isnotebook  # noqa: F401


#: the view of each plane, for ``view_init``, which is exact: in each the first named
#: axis points to the right and the second up, in an orthographic projection
_PLANE_VIEWS: dict[str, dict[str, float]] = {
    # looking down on the plane from +Z: x to the right, y up
    "xy": {"elev": 90, "azim": -90},
    # looking from -Y: x to the right, z up
    "xz": {"elev": 0, "azim": -90},
    # looking from +X: y to the right, z up
    "yz": {"elev": 0, "azim": 0},
}


# A copy of ``spatialmath.base.parse_fmt``, proposed in
# https://github.com/rai-opensource/spatialmath-python/pull/321, as the Machine
# Vision Toolbox also has, but without its tuple and list forms of ``fmt``.
# Remove it, and import that one, once the spatialmath release that has it is
# the minimum required.
_FMT_LINESTYLES2 = ("--", "-.")
_FMT_LINESTYLES1 = ("-", ":")
_FMT_MARKERS = ".,ov^<>1234sp*hH+xDd|_PX8"
_FMT_COLORS = "bgrcmykw"


def _parse_fmt(fmt: str | None) -> dict[str, str]:
    """
    Parse a MATLAB-style format string into Matplotlib options

    :param fmt: a format string such as ``"r--"``, ``"ko"`` or ``"C2:"``, or None
    :raises TypeError: if ``fmt`` is not a string or None
    :raises ValueError: if the string is not a valid format string
    :return: the options the string sets, as ``color``, ``marker`` and
        ``linestyle`` keys

    The string is a color, a marker and a line style in any order, and each is
    optional:

    - color: one of ``b g r c m y k w``, a cycle color such as ``C0``, or the whole
      string can be any Matplotlib color, such as ``"red"``, ``"0.5"`` or ``"#ff8000"``
    - marker: one of ``. , o v ^ < > 1 2 3 4 8 s p P * h H + x X D d | _``
    - line style: one of ``-``, ``--``, ``-.`` or ``:``

    The result holds only what the string sets, so that it can be merged over
    defaults without wiping them out.  As for ``plot``, a marker with no line style
    means markers only, so ``linestyle`` is ``"None"``::

        >>> _parse_fmt("r--")
        {'color': 'r', 'linestyle': '--'}
        >>> _parse_fmt("go")
        {'color': 'g', 'marker': 'o', 'linestyle': 'None'}
    """
    if fmt is None or fmt == "":
        return {}
    if not isinstance(fmt, str):
        raise TypeError(f"format must be a string, got {type(fmt).__name__}")

    # the whole string is a color, such as "red" or "#ff8000"; "0" and "1" are
    # a gray level to is_color_like, but are a marker ("1" is a tri_down)
    if fmt not in ("0", "1") and mcolors.is_color_like(fmt):
        return {"color": fmt}

    def bad(why: str) -> ValueError:
        return ValueError(f"{fmt!r} is not a valid format string ({why})")

    res: dict[str, str] = {}
    i = 0
    while i < len(fmt):
        c = fmt[i]
        if fmt[i : i + 2] in _FMT_LINESTYLES2:
            if "linestyle" in res:
                raise bad("two linestyle symbols")
            res["linestyle"] = fmt[i : i + 2]
            i += 2
        elif c in _FMT_LINESTYLES1:
            if "linestyle" in res:
                raise bad("two linestyle symbols")
            res["linestyle"] = c
            i += 1
        elif c in _FMT_MARKERS:
            if "marker" in res:
                raise bad("two marker symbols")
            res["marker"] = c
            i += 1
        elif c in _FMT_COLORS:
            if "color" in res:
                raise bad("two color symbols")
            res["color"] = c
            i += 1
        elif c == "C":
            m = re.match(r"C\d+", fmt[i:])
            if m is None:
                raise bad("'C' must be followed by a number")
            if "color" in res:
                raise bad("two color symbols")
            res["color"] = m[0]
            i += len(m[0])
        else:
            raise bad(f"unrecognized character {c!r}")

    # as for plot(): a marker without a line style means no line
    if "marker" in res and "linestyle" not in res:
        res["linestyle"] = "None"
    return res


#: the options that a format string's color replaces, see :func:`_merge_style`
_COLOR_OPTIONS = (
    "color",
    "markerfacecolor",
    "markeredgecolor",
    "facecolor",
    "edgecolor",
)


def _merge_style(
    defaults: dict[str, Any],
    overrides: dict[str, Any] | str | None,
    artist: type[Artist],
    fmt: str | None = None,
) -> dict[str, Any]:
    """
    Merge plotting options: the caller's options, a format string and the defaults

    :param defaults: the default options
    :param overrides: the caller's options, a dict of Matplotlib options or a
        MATLAB-style format string such as ``"go"``
    :param artist: the Matplotlib class that the options are for, such as
        ``Line2D`` or ``Polygon``
    :param fmt: a MATLAB-style format string, such as ``"r--"``
    :raises ValueError: if the format string is not valid, if there are two of
        them, if it has a marker and ``artist`` is a patch, or if ``artist`` is
        neither a line nor a patch
    :return: the merged options

    An option is taken from ``overrides`` if it is there, else from the format
    string, else from ``defaults``.  This is the order of ``mpl_styling`` in the
    Machine Vision Toolbox.  A format string can be given as ``overrides``, which
    is what a ``*_style`` argument passes, or as ``fmt``.

    Matplotlib accepts some options under two names, such as ``lw`` and
    ``linewidth``, so each dict is first converted to the full names for
    ``artist``.  Then ``lw=4`` replaces a default ``linewidth``.

    A color in the format string applies to the whole artist, as it does for
    ``plot``: it replaces the default marker face and edge colors of a line, and
    the default face and edge colors of a patch.  Otherwise ``"go"`` over a
    default yellow marker face would still draw yellow markers.
    """
    if isinstance(overrides, str):
        if fmt is not None:
            raise ValueError("give one format string, not two")
        fmt, overrides = overrides, None

    style = _parse_fmt(fmt)
    if style:
        if not issubclass(artist, (Line2D, Patch)):
            raise ValueError(
                f"a format string, {fmt!r}, does not apply to a {artist.__name__}"
            )
        if issubclass(artist, Patch) and "marker" in style:
            raise ValueError(
                f"format string {fmt!r} has a marker, which a {artist.__name__}"
                " cannot draw"
            )

    defaults = normalize_kwargs(defaults, artist)
    if "color" in style:
        defaults = {k: v for k, v in defaults.items() if k not in _COLOR_OPTIONS}
    return defaults | style | normalize_kwargs(overrides or {}, artist)


def plane_view(plane: str) -> dict[str, float]:
    """
    The elevation and azimuth of an axis-aligned view of a 3D plot

    :param plane: ``"xy"``, ``"xz"`` or ``"yz"``, in any case
    :returns: the arguments for ``Axes3D.view_init``
    :raises ValueError: if ``plane`` is not one of those

    The first axis named is horizontal, increasing to the right, and the second is
    vertical, increasing upwards.  With an orthographic projection, which is what the
    robot plots use, the view is a flat plot of that plane.
    """
    key = plane.lower() if isinstance(plane, str) else plane
    if key not in _PLANE_VIEWS:
        raise ValueError(
            f"unknown view {plane!r}, choose from: {', '.join(_PLANE_VIEWS)}"
        )
    return dict(_PLANE_VIEWS[key])


def set_plane_view(ax: Any, plane: str) -> None:
    """
    Set an axis-aligned view of the plane of a 3D plot

    :param ax: Matplotlib 3D axes
    :param plane: ``"xy"``, ``"xz"`` or ``"yz"``, see :func:`plane_view`
    :raises ValueError: if ``plane`` is not one of those

    This sets the starting view, which is not locked: the plot can be rotated
    interactively as usual afterwards.
    """
    ax.view_init(**plane_view(plane))


def apply_block(block: bool | None) -> None:
    """
    Apply the ``block`` argument of a plot method: whether to show the figure and wait

    :param block: ``None`` does nothing, ``False`` shows the figures and returns at
        once, ``True`` shows them and waits until the windows are closed

    This is the one place that turns ``block`` into a Matplotlib call, so that every
    plot method in the toolbox treats it the same way:

    =========  ===========================  ====================================
    ``block``  call                         use
    =========  ===========================  ====================================
    ``None``   none                         leave showing the figure to the
                                            environment, eg. a notebook
    ``False``  ``plt.show(block=False)``    show the figure, carry on
    ``True``   ``plt.show(block=True)``     show the figure, wait until closed
    =========  ===========================  ====================================

    ``None`` is not Matplotlib's ``block=None``, which shows the figure and decides
    for itself whether to wait.  Notebook backends (``inline``, ``ipympl``) ignore
    the argument.  See the RVC ecosystem ``notebooks.md``.

    .. versionadded:: 1.5.0
    """
    if block is not None:
        plt.show(block=block)


def xplot(
    x: Any,
    y: Any = None,
    wrist: bool = False,
    unwrap: bool = False,
    block: bool = False,
    labels: Any = None,
    loc: Any = None,
    grid: bool = True,
    stack: bool = False,
    **kwargs: Any,
) -> Any:
    r"""
    Plot trajectory data

    :param x: the trajectory, one row per timestep, or the time vector if ``y`` is
        given
    :type x: ndarray(m,n) or ndarray(m)
    :param y: the trajectory, one row per timestep, optional
    :type y: ndarray(m,n)
    :param wrist: distinguish arm and wrist joints with line styles
    :type wrist: bool
    :param unwrap: unwrap joint angles so that they smoothly increase or
        decrease when they pass through :math:`\pm \pi`
    :type unwrap: bool
    :param block: ``None`` leaves showing the figure to the environment (no
        ``plt.show`` call), ``False`` shows it and returns at once, ``True`` shows
        it and waits until it is closed; ignored by notebook backends,
        defaults to False
    :param labels: legend labels, default ``q0``, ``q1``, ...
    :type labels: list of str, or single string with space separated labels
    :param loc: legend location as per pyplot.legend
    :type loc: str
    :param grid: show a grid, defaults to True
    :param stack: plot each column in its own axes, one above the other, defaults
        to False
    :param kwargs: options passed to pyplot.plot
    :return: the axes of the figure

    This is a convenience function to plot trajectories, where each row represents one time step.

    - ``xplot(q)`` plots the joint angles versus row number.  If ``wrist`` is
      true and there are six joints, a conventional 6-axis robot is assumed, and
      the first three joints are shown as solid lines, the last three joints
      (wrist) are shown as dashed lines. A legend is also displayed.

    - ``xplot(t, q)`` as above but displays the joint angle trajectory versus
      time given the time vector ``t``, shape (m,).

    Example, which is not run when the documentation is built::

        import numpy as np
        import roboticstoolbox as rtb

        puma = rtb.models.DH.Puma560()
        tg = rtb.jtraj(puma.qz, puma.qr, 50)  # a trajectory of 50 steps
        rtb.xplot(tg.q, wrist=True, labels="q1 q2 q3 q4 q5 q6")

        t = np.linspace(0, 2, 50)  # with a time vector
        rtb.xplot(t, tg.q)

    .. seealso:: :func:`~roboticstoolbox.tools.trajectory.jtraj`, :func:`numpy.unwrap`

    .. versionchanged:: 1.5.0
        ``block=None`` does not call ``plt.show``, as documented. It used to call
        ``plt.show(block=None)``, which waits in a script. The default, ``False``, is unchanged.
    """
    if y is None:
        q = x
        t = np.arange(0, q.shape[0])
    else:
        t = x
        q = y

    if q.ndim == 1:
        # if 1D, make it Nx1
        q = q[:, np.newaxis]

    if t.ndim != 1 or q.shape[0] != t.shape[0]:
        raise ValueError("dimensions of arguments are not consistent")

    if unwrap:
        q = np.unwrap(q, axis=0)

    n = q.shape[1]

    if labels is None:
        labels = [f"q{i}" for i in range(n)]
    elif isinstance(labels, str):
        labels = labels.split(" ")
    elif not isinstance(labels, (tuple, list)):
        raise TypeError("wrong type for labels")

    fig, ax = plt.subplots()

    if stack:
        for i in range(n):
            ax = plt.subplot(n, 1, i + 1)

            plt.plot(t, q[:, i], **kwargs)

            plt.grid(grid)
            ax.set_ylabel(labels[i])
            ax.set_xlim(t[0], t[-1])

        ax.set_xlabel("Time (s)")

    else:
        if n == 6 and wrist:
            plt.plot(t, q[:, 0:3], **kwargs)
            plt.plot(t, q[:, 3:6], "--", **kwargs)
        else:
            plt.plot(t, q, **kwargs)

        ax.legend(labels, loc=loc)

        plt.grid(grid)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Joint coordinates (rad,m)")
        # ax.set_xlim(t[0], t[-1])  fails with RVC3 Sec 3.3.3

    apply_block(block)

    return fig.get_axes()


_ANIMATION_FORMATS = (None, "html", "jshtml", "gif", "mp4")


def _check_animation_output(format: str | None, file: str | None) -> None:
    """
    Check the output format of an animation, before the work of making it

    :param format: ``None``, ``"html"``, ``"jshtml"``, ``"gif"`` or ``"mp4"``
    :param file: file name, required for ``"gif"`` and ``"mp4"``
    :raises ValueError: unknown format, or a format that needs a file name
    """
    if format not in _ANIMATION_FORMATS:
        raise ValueError("unknown format")
    if format in ("gif", "mp4") and file is None:
        raise ValueError(f"file is required for {format} format, give a file name")


def _render_animation(
    anim: animation.FuncAnimation,
    fig: Any,
    format: str | None,
    file: str | None,
    dt: float,
) -> animation.FuncAnimation | str | None:
    """
    Convert an animation to a video, as used by ``run_animation`` and ``animate``

    :param anim: the animation
    :param fig: the figure of the animation, closed after a video is made, so that a
        notebook does not show it again
    :param format: ``None`` to return ``anim``, ``"html"`` for an HTML5 video,
        ``"jshtml"`` for a JavaScript and HTML video, ``"gif"`` or ``"mp4"``
    :param file: file name for the video, ``None`` to return the HTML as a string
    :param dt: time step in seconds, which sets the frame rate
    :return: ``anim`` for ``format=None``, the HTML if ``file`` is None, otherwise
        None
    :raises ValueError: unknown format, or a format that needs a file name

    ``"html"`` needs ``ffmpeg``.  Check the arguments first with
    :func:`_check_animation_output`, which does not need the animation.
    """
    _check_animation_output(format, file)
    if format is None:
        return anim  # the caller keeps the figure for it

    ret = None
    if format == "html":
        ret = anim.to_html5_video()  # convert to embeddable HTML5 animation
    elif format == "jshtml":
        ret = anim.to_jshtml()  # convert to embeddable Javascript/HTML animation
    elif format == "gif":
        anim.save(file, writer=animation.PillowWriter(fps=1 / dt))  # type: ignore[arg-type]
    elif format == "mp4":
        anim.save(file, writer=animation.FFMpegWriter(fps=1 / dt))  # type: ignore[arg-type]
    if ret is not None and file is not None:
        with open(file, "w") as f:
            f.write(ret)
        ret = None
    if isinstance(fig, Figure):
        plt.close(fig)
    return ret
