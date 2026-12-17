Path planning
*************

A set of path planners for robots operating in planar environments with
configuration :math:`\vec{q} \in \mathbb{R}^2` or :math:`\vec{q} \in \mathbb{R}^2 \times S^1 \sim \SE{2}`.
All inherit from :class:`~roboticstoolbox.mobile.PlannerBase`.

Some planners are based on code from the PathPlanning category of
`PythonRobotics <https://github.com/AtsushiSakai/PythonRobotics>`_ by Atsushi Sakai,
see :doc:`third-party`.

.. inheritance-diagram:: roboticstoolbox.mobile.Bug2.Bug2 roboticstoolbox.mobile.DistanceTransformPlanner.DistanceTransformPlanner roboticstoolbox.mobile.DstarPlanner.DstarPlanner roboticstoolbox.mobile.PRMPlanner.PRMPlanner roboticstoolbox.mobile.LatticePlanner.LatticePlanner roboticstoolbox.mobile.DubinsPlanner.DubinsPlanner roboticstoolbox.mobile.ReedsSheppPlanner.ReedsSheppPlanner roboticstoolbox.mobile.CurvaturePolyPlanner.CurvaturePolyPlanner roboticstoolbox.mobile.QuinticPolyPlanner.QuinticPolyPlanner roboticstoolbox.mobile.RRTPlanner.RRTPlanner
    :parts: 1

=========================================================   ====================   ===================   ===================
Planner                                                     Plans in               Discrete/Continuous   Obstacle avoidance
=========================================================   ====================   ===================   ===================
:class:`~roboticstoolbox.mobile.Bug2`                       :math:`\mathbb{R}^2`   discrete              yes
:class:`~roboticstoolbox.mobile.DistanceTransformPlanner`   :math:`\mathbb{R}^2`   discrete              yes
:class:`~roboticstoolbox.mobile.DstarPlanner`               :math:`\mathbb{R}^2`   discrete              yes
:class:`~roboticstoolbox.mobile.PRMPlanner`                 :math:`\mathbb{R}^2`   continuous            yes
:class:`~roboticstoolbox.mobile.LatticePlanner`             :math:`\SE{2}`         discrete              yes
:class:`~roboticstoolbox.mobile.DubinsPlanner`              :math:`\SE{2}`         continuous            no
:class:`~roboticstoolbox.mobile.ReedsSheppPlanner`          :math:`\SE{2}`         continuous            no
:class:`~roboticstoolbox.mobile.CurvaturePolyPlanner`       :math:`\SE{2}`         continuous            no
:class:`~roboticstoolbox.mobile.QuinticPolyPlanner`         :math:`\SE{2}`         continuous            no
:class:`~roboticstoolbox.mobile.RRTPlanner`                 :math:`\SE{2}`         continuous            yes
=========================================================   ====================   ===================   ===================


Using a planner
===============

The planners do not share one call signature, because the algorithms need
different things at different times.  They fall into four families, and the
verbs a planner has are the ones that make sense for it.

.. list-table::
   :header-rows: 1
   :widths: 24 38 18 20

   * - Family
     - Planners
     - ``plan``
     - ``query`` or ``run``
   * - Plan for a goal, then query many starts
     - :class:`~roboticstoolbox.mobile.DistanceTransformPlanner`,
       :class:`~roboticstoolbox.mobile.DstarPlanner`,
       :class:`~roboticstoolbox.mobile.RRTPlanner`
     - ``plan(goal)``
     - ``query(start)``, Dstar also takes a ``sensor`` function
   * - Build a map of the space, then query both ends
     - :class:`~roboticstoolbox.mobile.PRMPlanner`,
       :class:`~roboticstoolbox.mobile.LatticePlanner`
     - ``plan(npoints)`` or ``plan(iterations)``
     - ``query(start, goal)``
   * - Nothing to plan
     - :class:`~roboticstoolbox.mobile.DubinsPlanner`,
       :class:`~roboticstoolbox.mobile.ReedsSheppPlanner`,
       :class:`~roboticstoolbox.mobile.QuinticPolyPlanner`,
       :class:`~roboticstoolbox.mobile.CurvaturePolyPlanner`
     - none
     - ``query(start, goal)``
   * - Reactive
     - :class:`~roboticstoolbox.mobile.Bug2`
     - none
     - ``run(start, goal)``

Failure
-------

- ``ValueError``: the arguments are invalid, for example the start is inside an
  obstacle or has the wrong length.
- :class:`~roboticstoolbox.mobile.PlannerBase.NoPathError`: the problem is valid
  but has no solution, for example the goal is unreachable or the robot is
  trapped.  It is a ``RuntimeError``.
- ``RuntimeError``: ``query`` was called before ``plan``.

Animation
---------

Planners that can animate take ``animate`` and ``movie`` arguments at the
constructor, which set the default for the planner and can be overridden by the
same arguments of the method that runs the animation.  A ``movie`` implies
``animate``.

Plot styles
-----------

The ``*_style`` arguments of the plot methods, such as ``start_style`` and
``goal_style`` of :meth:`~roboticstoolbox.mobile.PlannerBase.plot`, take either a
dict of Matplotlib options or a MATLAB-style format string, as ``plot`` does:

.. code-block:: python

    planner.plot(path, goal_style="go")                  # a green circle
    planner.plot(path, goal_style="r*", start_style="b^")
    planner.plot(path, goal_style=dict(marker="o", mfc="c"))

An option is taken from the first of these that has it:

1. the options that you give as a dict
2. the format string
3. the defaults of the plot

A color in a format string is the color of the whole marker, as for ``plot``: it
replaces the default marker face and edge colors.  So ``"go"`` draws a green
circle, and not a green outline around the default yellow face.  A dict that gives
``color`` does not do this, it is the color of the line and nothing else, so the
default marker face and edge colors remain unless you set ``mfc`` and ``mec``.
A ``mfc`` or ``mec`` that you give in a dict always wins.

A format string is for a line or marker.  The vehicle drawn at the start or goal
(``start_vehicle_style``, ``goal_vehicle_style``) is a polygon, which can take a
color, such as ``"r"``, but not a marker: ``"go"`` raises ``ValueError``.

Text options such as ``label_style``, and ``colorbar_style``, are always dicts.

.. versionadded:: 1.6.0
    Format strings in the ``*_style`` arguments.


.. toctree::
   :maxdepth: 2

   mobile-planner-continuous
   mobile-planner-discrete
   mobile-planner-map
   mobile-planner-base