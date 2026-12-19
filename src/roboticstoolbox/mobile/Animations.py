"""
@Author: Peter Corke, original MATLAB code and Python version
@Author: Kristian Gibson, initial MATLAB port
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from math import atan2, pi

# from scipy import integrate, linalg, interpolate
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib import colors, patches
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from spatialmath import SE2, Polygon2, base

from roboticstoolbox import rtb_load_data
from roboticstoolbox.tools.plot import _merge_style
from roboticstoolbox.tools.types import ArrayLike, NDArray


class VehicleAnimationBase(ABC):
    """
    Abstract base class to support animation of a vehicle in a Matplotlib plot

    There are three concrete subclasses:

    - ``VehicleMarker`` animates a Matplotlib marker (shows position only)
    - ``VehiclePolygon`` animates a polygon shape (outline or filled), including predefined shapes (shows position and orientation)
    - ``VehicleIcon`` animates an image (shows position and orientation)

    An instance ``a`` of these classes can be used in three different ways, firstly::

        a = VehiclePolygon("car", color="red")
        a.add()

    adds an instance of the animation shape to the plot and subsequent calls
    to::

        a.update(q)

    will animate it with the configuration given by ``q``.

    Secondly, an instance can be passed to a Vehicle subclass object to make an animation
    during simulation::

            a = VehiclePolygon("car", color="red")
            veh = Bicycle(animation=a)

    Thirdly::

        a = VehiclePolygon("car", color="red")
        a.plot(q)

    adds an instance of the animation shape to the plot with the specified
    configuration.  It cannot be moved, but the method does return a reference
    to the Matplotlib object added to the plot.

    """

    def __init__(self) -> None:
        self._object: Any = None  # the Matplotlib artist, once added
        self._ax: Axes | None = None
        self._origin_marker: Line2D | None = None  # marker at the vehicle origin
        self._origin_marker_args: dict[str, Any] | None = None

    def _set_origin_marker(self, origin_style: dict[str, Any] | str | None) -> None:
        """Choose the style of the marker at the vehicle origin, None for no marker"""
        if origin_style is not None:
            # a filled black circle, merged with the caller's options or format string
            self._origin_marker_args = _merge_style(
                {
                    "marker": "o",
                    "color": "k",
                    "markersize": 6,
                    "linestyle": "none",
                    "zorder": 4,  # above the vehicle
                },
                origin_style,
                Line2D,
            )

    def _add_origin_marker(self) -> None:
        """Add the marker at the vehicle origin to the plot, if there is one"""
        if self._origin_marker_args is not None and self._ax is not None:
            self._origin_marker = self._ax.plot(0, 0, **self._origin_marker_args)[0]

    def _update_origin_marker(self, xy: ArrayLike) -> None:
        """Move the marker at the vehicle origin to ``xy``"""
        if self._origin_marker is not None:
            self._origin_marker.set_data([xy[0]], [xy[1]])

    @abstractmethod
    def _add(self, **kwargs: Any) -> None:
        """Create the Matplotlib artist and add it to the plot"""

    @abstractmethod
    def _update(self, x: ArrayLike) -> None:
        """Move the Matplotlib artist to configuration ``x``"""

    def add(self, ax: Axes | None = None, **kwargs: Any) -> None:
        """
        Add vehicle animation to the current plot

        :param ax: Axis to add to, defaults to current axis
        :type ax: Axes, optional
        :param kwargs: additional arguments passed to Matplotlib :meth:`~matplotlib.axes.Axes.plot`, which
            override arguments given to the constructor.

        A reference to the animation object is kept, and it will be deleted
        from the plot when the ``VehicleAnimation`` object is garbage collected.

        The animation is not displayed until :meth:`update` is called.

        .. seealso:: :meth:`update`
        """
        if ax is None:
            self._ax = plt.gca()
        else:
            self._ax = ax

        self._add(**kwargs)

    def update(self, q: ArrayLike) -> None:
        """
        Update the vehicle animation (superclass)

        :param q: vehicle position or configuration
        :type q: array_like(2) or array_like(3)

        The graphical depiction of the vehicle position or configuration is updated.

        .. seealso:: :meth:`add`
        """
        self._update(q)

    def plot(self, q: ArrayLike, **kwargs: Any) -> Any:
        """
        Add vehicle to the current plot (superclass)

        :param q: vehicle position or configuration
        :type q: array_like(2) or array_like(3)
        :param kwargs: additional arguments passed to Matplotlib :meth:`~matplotlib.axes.Axes.plot`, which
            override arguments given to the constructor.
        :return: reference to Matplotlib object

        The animation object is rendered into the current axes.
        """
        self.add(**kwargs)
        self.update(q)
        return self._object

    def __del__(self) -> None:
        if getattr(self, "_origin_marker", None) is not None:
            self._origin_marker.remove()  # type: ignore[union-attr]
        if self._object is not None:
            self._object.remove()


# ========================================================================= #
class VehicleMarker(VehicleAnimationBase):
    """
    Vehicle animation as a Matplotlib marker
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Create graphical animation of vehicle as a Matplotlib marker

        :param kwargs: additional arguments passed to Matplotlib :meth:`~matplotlib.axes.Axes.plot`.
        :return: animation object
        :rtype: VehicleAnimation

        Creates an object that can be passed to a ``Vehicle`` subclass to depict
        the moving robot as a simple Matplotlib marker during simulation.

        The default marker is a red filled circle with a white outline.

        For example, to animate a simulation with a blue square marker::

            a = VehicleMarker(marker="s", markerfacecolor="b")
            veh = Bicycle(control=RandomPath(workspace=10), animation=a)
            veh.run()

        .. note:: A marker can only indicate vehicle position, not orientation.

        .. seealso:: :class:`VehicleBase`
        """
        super().__init__()
        if len(kwargs) == 0:
            kwargs = {
                "marker": "o",
                "markerfacecolor": "r",
                "markeredgecolor": "w",
                "markersize": 12,
            }
        self._args = kwargs

    def _update(self, x: ArrayLike) -> None:
        self._object.set_xdata(x[0])
        self._object.set_ydata(x[1])

    def _add(self, x: ArrayLike | None = None, **kwargs: Any) -> None:
        if x is None:
            x = (0, 0)
        style = _merge_style(self._args, kwargs, Line2D)
        self._object = plt.plot(x[0], x[1], **style)[0]


# ========================================================================= #


class VehiclePolygon(VehicleAnimationBase):
    """
    Vehicle animation as a polygon
    """

    def __init__(
        self,
        shape: str | NDArray | Polygon2 = "car",
        scale: float | ArrayLike = 1,
        origin: float | None = None,
        origin_style: dict[str, Any] | str | None = None,
        hitch_style: dict[str, Any] | str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Create graphical animation of vehicle as a polygon

        :param shape: polygon shape as vertices or a predefined shape, defaults to "car"
        :type shape: ndarray(2,n) or str
        :param scale: scale factor, either one value for both directions or
            ``(sx, sy)``, defaults to 1
        :type scale: float or array_like(2)
        :param origin: position of the vehicle origin along the x-axis of the shape,
            from 0 (rear) to 1 (front), defaults to 0 for a named shape, and for
            an array of vertices to where they are
        :type origin: float, optional
        :param origin_style: if given, a marker is drawn at the vehicle origin,
            with these :class:`~matplotlib.lines.Line2D` options or a MATLAB-style
            format string such as ``"ro"``, defaults to None (no marker)
        :type origin_style: dict or str, optional
        :param hitch_style: if given, and this is the animation of a
            :class:`~roboticstoolbox.mobile.Vehicle.Trailer`, the hitch to the
            preceding vehicle is drawn with these :class:`~matplotlib.lines.Line2D`
            options, defaults to None (no hitch)
        :type hitch_style: dict, optional
        :param kwargs: additional arguments passed to Matplotlib :class:`~matplotlib.patches.Polygon` such as
            ``color`` (face+edge), ``alpha``, ``facecolor``, ``edgecolor``,
            ``linewidth`` etc.
        :raises ValueError: unknown shape name
        :raises TypeError: bad shape argument
        :return: animation object
        :rtype: VehiclePolygon

        Creates an object that can be passed to a ``Vehicle`` subclass to
        depict the moving robot as a polygon during simulation.

        For example, to animate a simulation with a red filled car-shaped polygon::

            a = VehiclePolygon("car", color="r")
            veh = Bicycle(control=RandomPath(workspace=10), animation=a)
            veh.run()

        ``shape`` can be one of the names in this table, all with the vehicle
        pointing in the +x direction and symmetric about the x-axis,

        .. list-table::
           :header-rows: 1

           * - ``shape``
             - length
             - width
             - default ``origin``
             - description
           * - ``"car"``
             - 1
             - 0.6
             - 0
             - a rectangle with chamfered front corners
           * - ``"pbox"``
             - 1
             - 1
             - 0
             - a square with chamfered front corners
           * - ``"box"``
             - 1
             - 1
             - 0
             - a square
           * - ``"triangle"``
             - 1
             - 1
             - 0
             - an isosceles triangle pointing in the forward direction

        or a 2xN NumPy array of vertices, or a
        :class:`~spatialmath.geom2d.Polygon2`, that does not have to be closed.

        ``origin`` is where the vehicle origin, the point that is placed at the
        vehicle position and that the vehicle rotates about, is along the x-axis of
        the shape.  It is a fraction of the length: 0 is the rear of the shape, 0.5
        the middle and 1 the front.  The origin is always at y=0.  For a bicycle
        model, 0 puts it at the rear axle.  For an array of vertices, the length is
        the range of their x-coordinates, and if ``origin`` is not given they are
        used as they are.

        The vertices are multiplied by ``scale``.  A single value scales x and y
        equally, so the shapes above have a length of ``scale`` in the vehicle
        x-direction, in the units of the plot.  A 2-element ``(sx, sy)``, as a
        list, tuple or ndarray, scales the vehicle x- and y-directions
        separately.

        If ``origin_style`` is given, a marker is drawn at the vehicle origin, the
        point ``(0, 0)`` of the vertices, and moves with the vehicle.  By default it
        is a filled black circle.  ``origin_style`` is either a dict of
        :class:`~matplotlib.lines.Line2D` options, which are merged over the
        defaults, or a MATLAB-style format string, whose color and marker replace
        the defaults.  For example, a red square and a larger black circle::

            a = VehiclePolygon("car", origin_style="rs")
            a = VehiclePolygon("car", origin_style=dict(markersize=12))

        An empty dict, ``{}``, gives the default marker.  The size of the marker is
        in points, not in the units of the plot, so it does not scale with the
        vehicle.

        If ``hitch_style`` is given and the animation is used for a trailer in a
        :class:`~roboticstoolbox.mobile.Vehicle.VehicleTrailer`, the hitch is drawn:
        a line from the origin of the preceding vehicle back to the hitch point, a
        line from the hitch point to the origin of the trailer, and a hollow circle
        at the hitch point, all in black by default.  ``hitch_style`` is a dict of
        :class:`~matplotlib.lines.Line2D` options that are merged over the defaults,
        for example ``dict(color="r", markersize=10)``.  It has no effect on a
        vehicle that is not a trailer, because it has nothing to follow.

        .. versionchanged:: 1.6.0
            ``scale`` can be a 2-element ``(sx, sy)``, and ``origin``, the origin
            marker, with ``origin_style``, and the hitch, with ``hitch_style``, are
            new.  The origin of the ``"car"`` shape is now at its rear, as it is for
            the other shapes, not at its middle.

        .. seealso:: :class:`VehicleBase` :class:`matplotlib.patches.Polygon`
        """
        super().__init__()
        self._hitch: Line2D | None = None  # the hitch of a trailer
        # the named shapes have their rear at x=0 and point along +ve x-axis, they
        # are moved to the requested origin below
        W2 = 0.5  # half-width in y direction
        T = 0.8  # start of head taper
        L = 1  # length in x direction

        match shape:
            case np.ndarray() if shape.shape[0] == 2:
                coords = shape
            case Polygon2():
                coords = shape.vertices()
            case "car":
                # a car shape, rectangle with chamfered front corners
                # length 1, width 0.6
                W2 = 0.3
                coords = np.array(
                    [[0, W2], [T, W2], [L, 0], [T, -W2], [0, -W2]]
                ).T
            case "pbox":
                # a box with chamfered front corners
                # length 1, width 1
                coords = np.array(
                    [[0, W2], [T, W2], [L, 0], [T, -W2], [0, -W2]]
                ).T
            case "box":
                # length 1, width 1
                coords = np.array([[0, W2], [L, W2], [L, -W2], [0, -W2]]).T
            case "triangle":
                # length 1, width 1
                coords = np.array([[0, W2], [L, 0], [0, -W2]]).T
            case str():
                raise ValueError("unknown vehicle shape name")
            case _:
                raise TypeError("unknown shape argument")

        if origin is None and isinstance(shape, str):
            origin = 0.0  # the rear of a named shape
        if origin is not None:
            # move the origin to this fraction of the x-extent, along the x-axis
            xmin, xmax = coords[0].min(), coords[0].max()
            coords = coords - np.array([[xmin + origin * (xmax - xmin)], [0.0]])
        self._coords = coords
        s = np.asarray(scale, dtype=float).ravel()
        if s.size == 1:
            s = np.repeat(s, 2)
        elif s.size != 2:
            raise ValueError("scale must be a float or a 2-element (sx, sy)")
        # a new array, so that a shape passed in by the caller is not changed
        self._coords = self._coords * s.reshape(2, 1)
        self._args = kwargs

        self._hitch_args: dict[str, Any] | None = None
        if hitch_style is not None:
            # the hitch is the middle of the three points: preceding vehicle origin,
            # hitch point, trailer origin.  A hollow circle at that point only.
            self._hitch_args = _merge_style(
                {
                    "color": "k",
                    "marker": "o",
                    "markerfacecolor": "none",
                    "markersize": 6,
                    "markevery": [1],
                },
                hitch_style,
                Line2D,
            )
            if isinstance(hitch_style, str):
                # a color in a format string would fill the hollow marker
                self._hitch_args["markerfacecolor"] = "none"

        self._set_origin_marker(origin_style)

    def _add(self, **kwargs: Any) -> None:
        # color is fillcolor + edgecolor
        # facecolor if None is default
        self._ax = plt.gca()
        style = _merge_style(self._args, kwargs, patches.Polygon)
        self._object = patches.Polygon(self._coords.T, **style)
        self._ax.add_patch(self._object)

        self._add_origin_marker()

        if self._hitch_args is not None:
            self._hitch = self._ax.plot([0, 0, 0], [0, 0, 0], **self._hitch_args)[0]

    def _update(self, x: ArrayLike) -> None:

        if self._object is not None:
            # if animation is initialized
            T = SE2(x)
            self._object.set_xy((T * self._coords).T)
            self._update_origin_marker(T.t)

    def update(
        self,
        q: ArrayLike,
        lead: ArrayLike | None = None,
        hitch: ArrayLike | None = None,
    ) -> None:
        """
        Update the vehicle animation

        :param q: vehicle position or configuration
        :type q: array_like(2) or array_like(3)
        :param lead: configuration of the preceding vehicle, if this is a trailer
        :type lead: array_like(3), optional
        :param hitch: position of the hitch, if this is a trailer
        :type hitch: array_like(2), optional

        The hitch is drawn if ``lead`` and ``hitch`` are given and the animation was
        created with ``hitch_style``.

        .. seealso:: :meth:`~VehicleAnimationBase.add`
        """
        self._update(q)
        if self._hitch is not None and lead is not None and hitch is not None:
            self._hitch.set_data(
                [lead[0], hitch[0], q[0]],
                [lead[1], hitch[1], q[1]],
            )

    def __del__(self) -> None:
        if self._hitch is not None:
            self._hitch.remove()
        super().__del__()


# ========================================================================= #


class VehicleIcon(VehicleAnimationBase):
    """
    Vehicle animation as an image icon
    """

    def __init__(
        self,
        filename: str,
        origin: float | ArrayLike | None = None,
        scale: float = 1,
        rotation: float = 0,
        origin_style: dict[str, Any] | str | None = None,
    ) -> None:
        """
        Create graphical animation of vehicle as an image icon

        :param filename: Standard icon name or a path to an image
        :type filename: str
        :param origin: position of the vehicle origin along the x-axis of the image,
            from 0 (left edge) to 1 (right edge), defaults to 0
        :type origin: float, optional
        :param scale: Length of the vehicle on the plot, defaults to 1
        :type scale: float
        :param rotation: Vehicle icon heading in degrees, defaults to 0
        :type rotation: float
        :param origin_style: if given, a marker is drawn at the vehicle origin,
            with these :class:`~matplotlib.lines.Line2D` options or a MATLAB-style
            format string such as ``"ro"``, defaults to None (no marker)
        :type origin_style: dict or str, optional
        :raises ValueError: Icon file not found
        :return: animation object
        :rtype: VehicleAnimation

        Creates an object that can be passed to a ``Vehicle`` subclass to
        depict the moving robot as an image icon during simulation.  The image
        is translated and rotated to represent the vehicle configuration.

        The car is scaled to an image with a horizontal length (width) of
        ``scale`` in the units of the plot. By default the image is assumed to
        contain a car parallel to the x-axis and facing right.  If the vehicle
        is facing upward set ``rotation`` to 90.

        The vehicle rotates about its ``origin``, which is a fraction of the length
        of the image along its x-axis: 0 is the rear of the vehicle, 0.5 the middle
        and 1 the front.  By default it is at the rear, as for
        :class:`VehiclePolygon`, which for a bicycle model is the rear axle.  The
        origin is always at the vertical middle of the image, so the vehicle image
        should be centred vertically.  If the image has been rotated with
        ``rotation``, ``origin`` is still along the horizontal axis of the image.

        If ``origin_style`` is given, a marker is drawn at the vehicle origin, the
        point that the icon rotates about, and moves with the vehicle.  By default it
        is a filled black circle, and an empty dict, ``{}``, gives that.  See
        :class:`VehiclePolygon` for the options.  The size of the marker is in
        points.  This is not ``origin``, which says where the origin is in the image.

        .. versionchanged:: 1.6.0
            ``origin_style`` is new.  ``origin`` is one number, the position along
            the x-axis, and the origin is always at the vertical middle of the image.
            It was a pair of fractions of the image, defaulting to the middle of it.
            A pair is still accepted but is deprecated, and only its first value is
            used.

        .. deprecated:: 1.6.0
            A pair for ``origin``, use a float.

        ``filename`` can be an included image:

            * ``"greycar"`` a grey and white car (top view)
            * ``"redcar"`` a red car (top view)
            * ``"piano"`` a piano (top view)

        or the path to an image file, including extension.

        The included images are:

        .. image:: ../../rtb-data/rtbdata/data/greycar.png
           :width: 200px
           :align: center
           :alt: "greycar"

        .. image:: ../../rtb-data/rtbdata/data/redcar.png
           :width: 300px
           :align: center
           :alt: "redcar"

        .. image:: ../../rtb-data/rtbdata/data/piano.png
           :width: 200px
           :align: center
           :alt: "piano"

        For example, to animate a simulation with the red car icon::

            a = VehicleIcon("redcar", scale=2)
            veh = Bicycle(control=RandomPath(workspace=10), animation=a)
            veh.run(animation=a)

        .. note:: The standard icons are provided in the package ``rtb-data``

        .. seealso:: :class:`Vehicle`
        """
        super().__init__()
        if "." not in filename:
            try:
                # try the default folder first
                image = rtb_load_data(
                    Path("data") / Path(filename + ".png"), plt.imread
                )
            except FileNotFoundError:
                raise ValueError(f"{filename} is not a provided icon")
        else:
            try:
                image = plt.imread(filename)
            except FileNotFoundError:
                raise ValueError(f"icon file {filename} not found")

        self._rotation = rotation
        self._image = image
        self._set_origin_marker(origin_style)

        if origin is None:
            origin = 0.0
        elif np.ndim(origin) > 0:
            warnings.warn(
                "origin as a pair is deprecated, use a float for the position along "
                "the x-axis, the origin is always at the vertical middle of the image",
                DeprecationWarning,
                stacklevel=2,
            )
            origin = np.asarray(origin, dtype=float).ravel()[0]
        self._origin = float(origin)  # type: ignore[arg-type]

        # size of the bounding box the image will fill in data coordinates, the
        # larger side of the image is scale long
        rows, cols = image.shape[:2]
        if rows >= cols:
            self._ylen = scale
            self._xlen = scale * cols / rows
        else:
            self._xlen = scale
            self._ylen = scale * rows / cols

    def _add(self, ax: Axes | None = None, **kwargs: Any) -> None:
        def imshow_affine(ax: Axes, z: NDArray, *args: Any, **kwargs: Any) -> Any:
            im = ax.imshow(z, *args, **kwargs)
            x1, x2, y1, y2 = im.get_extent()
            # im._image_skew_coordinate = (x2, y1)
            return im

        self._ax = plt.gca()
        extent = [
            -self._origin * self._xlen,
            (1 - self._origin) * self._xlen,
            -self._ylen / 2,
            self._ylen / 2,
        ]
        self._ax = plt.gca()

        args: dict[str, Any] = {}
        if "color" in kwargs and self._image.ndim == 2:
            color = kwargs["color"]
            del kwargs["color"]
            rgb = colors.to_rgb(color)
            cmapdata: dict[
                Literal["red", "green", "blue", "alpha"],
                Sequence[tuple[float, ...]],
            ] = {
                "red": [(0.0, 0.0, 0.0), (1.0, rgb[0], 0.0)],
                "green": [(0.0, 0.0, 0.0), (1.0, rgb[1], 0.0)],
                "blue": [(0.0, 0.0, 0.0), (1.0, rgb[2], 0.0)],
            }
            cmap = colors.LinearSegmentedColormap("linear", segmentdata=cmapdata, N=256)
            args = {"cmap": cmap}
        elif self._image.ndim == 2:
            args = {"cmap": "gray"}
        if "zorder" not in kwargs:
            args["zorder"] = 3

        self._object = imshow_affine(
            self._ax,
            self._image,
            interpolation="none",
            extent=extent,
            clip_on=True,
            **{**kwargs, **args},
        )
        self._add_origin_marker()

    def _update(self, x: ArrayLike) -> None:
        assert self._ax is not None  # nosec B101: add() has been called

        # center_x = self._width // 2
        # center_y = self._height // 2
        center_x = 0
        center_y = 0

        T = (
            mtransforms.Affine2D()
            .rotate_deg_around(center_x, center_y, np.degrees(x[2]) - self._rotation)
            .translate(x[0], x[1])
            + self._ax.transData
        )
        self._object.set_transform(T)
        self._update_origin_marker(x)


if __name__ == "__main__":
    from math import pi

    from roboticstoolbox import Bicycle, RandomPath

    V = np.diag(np.r_[0.02, 0.5 * pi / 180] ** 2)

    v = VehiclePolygon(facecolor="None", edgecolor="k")
    # v = VehicleIcon('greycar2', scale=2, rotation=90)

    veh = Bicycle(covar=V, animation=v, control=RandomPath(workspace=10), verbose=False)
    print(veh)

    odo = veh.step([1, 0.3])
    print(odo)

    print(veh.x)

    print(veh.f([0, 0, 0], odo))

    def control(v: Any, t: float, x: NDArray) -> tuple[float, float]:
        goal = (6, 6)
        goal_heading = atan2(goal[1] - x[1], goal[0] - x[0])
        d_heading = base.angdiff(goal_heading, x[2])
        v.stopif(base.norm(x[0:2] - goal) < 0.1)

        return (1, d_heading)

    veh.control = RandomPath(workspace=10)
    p = veh.run(20, animate=True)
    # plt.show()
    print(p)

    veh.plot_xyt()
    plt.show(block=True)
    # veh.plot(p)

    # t, x = veh.path(5, u=control)
    # print(t)

    # fig, ax = plt.subplots()

    # ax.set_xlim(-5, 5)
    # ax.set_ylim(-5, 5)

    # v = VehicleAnimation.Polygon(shape='triangle', maxdim=0.1, color='r')
    # v = VehicleAnimation.Icon('car3.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.Icon('/Users/corkep/Dropbox/code/robotics-toolbox-python/roboticstoolbox/data/car1.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.icon('car3.png', maxdim=2, centre=[0.3, 0.5])
    # v = VehicleAnimation.marker()
    # v.start()
    # plt.grid(True)
    # # plt.axis('equal')

    # for theta in np.linspace(0, 2 * np.pi, 100):
    #     v.update([0, 0, theta])
    #     plt.pause(0.1)
