Backends
========

A *backend* is what draws a robot, and animates it.  The Toolbox talks to a backend through a small, standard interface, so the same program can show a robot in a Matplotlib window, in a notebook or in a web browser, and a new backend can be added without changing the Toolbox.  A backend could equally be a simulator or a physical robot, since all the Toolbox asks of it is to display the objects it is given, and to do something when time advances.

.. list-table::
    :header-rows: 1
    :widths: 14 18 30 20 18

    * - Name
      - Class
      - Display
      - Needs
      - Teach pendant
    * - ``"pyplot"``
      - :py:class:`~roboticstoolbox.backends.PyPlot.PyPlot`
      - 3D, in a Matplotlib window or a notebook
      - nothing extra
      - yes
    * - ``"pyplot2"``
      - :py:class:`~roboticstoolbox.backends.PyPlot.PyPlot2`
      - 2D, for planar robots, in Matplotlib
      - nothing extra
      - yes
    * - ``"swift"``
      - ``Swift``, from the `Swift <https://github.com/jhavl/swift>`_ package
      - 3D, in a web browser, with meshes
      - the ``swift`` extra, see :doc:`install`
      - yes
    * - ``"mujoco"``
      - :py:class:`~roboticstoolbox.backends.mujoco.MuJoCo`
      - 3D, in a window, with meshes
      - the ``mujoco`` extra, see :doc:`install`
      - no

"Teach pendant" in this context means a set of joint configuration sliders that allow you to control the configuration of the displayed robot using the robot's :meth:`~roboticstoolbox.robot.Robot.Robot.teach` method.

What each can do is declared by four flags, see :ref:`backend-contract`:

.. list-table::
    :header-rows: 1
    :widths: 16 21 21 21 21

    * - Name
      - ``supports_teach``
      - ``supports_ellipse``
      - ``embeds_in_notebook``
      - ``supports_movie``
    * - ``"pyplot"``
      - yes
      - yes
      - no
      - yes
    * - ``"pyplot2"``
      - yes
      - yes
      - no
      - no
    * - ``"swift"``
      - yes
      - no
      - yes
      - no
    * - ``"mujoco"``
      - no
      - no
      - no
      - yes

Using a backend
---------------

Most of the time you don't use a backend directly: ``robot.plot(q)`` makes one, adds the robot to it and steps it.  Name the backend to choose one, or set the default for a robot or for all robots.  The name is not case sensitive.

.. code-block:: python

    robot.plot(q, backend="swift")            # use this backend, this time
    robot.default_backend = "swift"           # the default for this robot
    rtb.Robot.set_default_backend("swift")    # the default for all robots

With no explicit choice the robot's own default is used, then the default for all robots.  If there is none, the Toolbox picks one: ``"pyplot"`` for a DH robot, ``"pyplot2"`` for a planar robot, and for any other robot ``"swift"`` if it has geometry to show and ``"pyplot"`` if not.  If Swift is not installed it falls back to ``"pyplot"``.  Swift cannot yet draw a DH robot.

``roboticstoolbox.backends.load_backend`` makes a backend from its name.  To use one directly, which is what ``robot.plot`` does for you:

.. code-block:: python

    import roboticstoolbox as rtb
    from roboticstoolbox.backends import load_backend

    robot = rtb.models.DH.Panda()
    backend = load_backend("pyplot")      # make a backend
    backend.launch()                      # start it with an empty scene
    backend.add(robot)                    # add the robot to the scene
    robot.q = robot.qr                    # set the configuration
    backend.step()                        # update the display
    backend.hold()                        # keep the window open

Registering a backend
---------------------

The backends above are entries in a *registry*, a table of names and of how to make the backend for each.  :func:`~roboticstoolbox.backends.registry.registered_backends` lists the names, and :func:`~roboticstoolbox.backends.registry.register_backend` adds one, so that a backend from anywhere can be chosen by name, as ``robot.plot(q, backend="mysim")`` does.

.. code-block:: python

    from roboticstoolbox.backends import register_backend, registered_backends

    registered_backends()                            # ['mujoco', 'pyplot', 'pyplot2', 'swift']

    register_backend("mysim", "my_package.mysim:MySim")
    robot.plot(q, backend="mysim")                   # my_package is imported now

    register_backend("mysim", MySim, replace=True)   # or give the class itself

The second argument is either a string ``"module:Class"``, which is imported only when the backend is chosen, so registering it costs nothing and the package need not be installed; or a callable, such as a class or a function, that returns a backend.  A name can be registered once, unless ``replace=True`` is given.  The registration lasts for the process, so make it before calling ``plot``.

This is also how a backend can be developed, tested and used outside the Toolbox, and how one that cannot be part of it, because of its licence or because it needs a particular GPU, can be a package of its own.

.. autofunction:: roboticstoolbox.backends.registry.register_backend

.. autofunction:: roboticstoolbox.backends.registry.registered_backends

.. autofunction:: roboticstoolbox.backends.registry.load_backend

.. versionadded:: 1.6.0
    ``register_backend`` and ``registered_backends``.  The name of a backend is no longer case sensitive.

What a backend does
-------------------

The backend holds a *scene*: the robots and other objects that it has been asked to display.  It does not own them.  The user's robot object stays the source of truth, and the backend draws it, so that after ``robot.q = ...`` and ``step()`` the display agrees with the robot.

- **Starting and stopping.**  ``launch`` starts the display with an empty scene, which has to be done before anything is added, ``close`` shuts it down, ``reset`` returns to the state after ``launch``, and ``restart`` closes and relaunches.
- **The scene.**  ``add(obj)`` puts an object in the scene and returns an identifier, and ``remove(id)`` takes it out.  The object must be of a class that the backend knows how to draw, such as a robot, or an ellipsoid if the backend supports them.
- **Time.**  ``step(dt)`` advances the scene by ``dt`` seconds, which makes each robot act according to its control type (position, velocity, acceleration or torque) and updates the display.
- **Waiting.**  ``hold`` keeps the backend running after the script has finished, for as long as the window is open.
- **Optional features**, which a backend declares with four flags, all false unless it says otherwise:

  - ``supports_teach`` is true if it can show the interactive teach pendant of :meth:`~roboticstoolbox.robot.Robot.Robot.teach`
  - ``supports_ellipse`` is true if it can draw the ellipsoids made by :meth:`~roboticstoolbox.robot.Robot.Robot.plot_ellipse`
  - ``embeds_in_notebook`` is true if it is a web page that can be shown in the output of a notebook cell, as well as in a browser window of its own.  :meth:`~roboticstoolbox.robot.Robot.Robot.plot` then asks for that in a notebook, and animates a trajectory in real time
  - ``supports_movie`` is true if it has ``getframe()``, which gives a picture of the scene, so that :meth:`~roboticstoolbox.robot.Robot.Robot.plot` can save an animation as a movie

.. _backend-contract:

The contract
------------

This is written down as the :py:class:`~roboticstoolbox.backends.Connector.Connector` abstract class.  A backend inherits from it, which supplies the default values of the flags and makes a missing method an error when the backend is made.  The arguments differ from one backend to another, so the methods are declared with ``*args, **kwargs``, and the details are in each backend.

.. autosummary::
    :nosignatures:

    ~roboticstoolbox.backends.Connector.Connector.launch
    ~roboticstoolbox.backends.Connector.Connector.close
    ~roboticstoolbox.backends.Connector.Connector.reset
    ~roboticstoolbox.backends.Connector.Connector.restart
    ~roboticstoolbox.backends.Connector.Connector.add
    ~roboticstoolbox.backends.Connector.Connector.remove
    ~roboticstoolbox.backends.Connector.Connector.step
    ~roboticstoolbox.backends.Connector.Connector.hold

.. autoclass:: roboticstoolbox.backends.Connector.Connector
    :members: launch, close, reset, restart, add, remove, step, hold, supports_teach, supports_ellipse, embeds_in_notebook, supports_movie
    :member-order: bysource

The backends
------------

PyPlot and PyPlot2
^^^^^^^^^^^^^^^^^^

Both use Matplotlib, which is a common and highly portable graphics library for Python but has relatively limited 3D capability.  ``PyPlot`` draws robots in 3D axes and is the default.  ``PyPlot2`` is its two-dimensional counterpart for planar robots.  In a notebook they work with the ``inline`` and ``ipympl`` backends of Matplotlib.

.. automodule:: roboticstoolbox.backends.PyPlot
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

Swift
^^^^^

`Swift <https://github.com/jhavl/swift>`_ is a separate package which supports the backend contract, and is installed by the ``swift`` extra.  It shows the robot in a web browser, with its meshes, and the teach pendant as a panel of sliders.  It does not draw ellipsoids.

Swift is a web page served by the Python process, and :py:meth:`~roboticstoolbox.robot.Robot.Robot.plot` works out how to show it:

* In a script it opens a browser window.  ``browser="chrome"``, ``"firefox"`` or ``"safari"`` on macOS, ``"google-chrome"`` or ``"chromium"`` on Linux, or a command line with ``%s`` for any other browser, chooses the browser; the names are those of Python's `webbrowser <https://docs.python.org/3/library/webbrowser.html>`_ module, which depend on the operating system, and ``webbrowser.get(name)`` tells you whether one works on your machine.  The default is the system's browser.  See :py:meth:`swift.Swift.Swift.launch`.
* In a notebook it is shown in a frame of the cell, so the same ``robot.plot(q)`` works whichever you use.  ``notebook=True`` asks for this explicitly, and ``notebook=False`` for a window even in a notebook.  The browser that shows the notebook must be on the machine running the kernel, since the frame points at ``localhost``.  ``browser="notebook"``, the old way, is deprecated.
* A trajectory is animated in real time, one step to each ``dt``.  Swift draws at most 60 frames per second and skips a step that comes sooner, so ``realtime=False`` would show only the first frame of a trajectory.

.. versionchanged:: 1.5.0
    In a notebook Swift is shown in the cell and not in a browser window, and a trajectory is animated.  ``notebook=`` is new.

MuJoCo
^^^^^^

`MuJoCo <https://mujoco.org>`_ is a physics simulator, and is installed by the ``mujoco`` extra.  Here only its viewer is used: the Toolbox works out where each link is, and MuJoCo draws it, so a robot needs no model in MuJoCo's format and its dynamics are not simulated.  A robot with shapes is drawn with them, and any other robot, such as a DH robot, as sticks that join its link frames.

.. code-block:: python

    panda = rtb.models.Panda()
    env = panda.plot(panda.qr, backend="mujoco")
    env.add(panda, q=panda.qz)                       # the same robot, in another pose
    env.step()
    env.getframe().save("panda.png")

``backend.launch(headless=True)`` makes a scene without a window, for use with ``getframe``.  ``plot(q, backend="mujoco", movie="panda.gif")`` saves an animation.  On macOS the window needs the script to be run by ``mjpython``, which comes with MuJoCo.

.. automodule:: roboticstoolbox.backends.mujoco
   :members:
   :show-inheritance:

.. versionadded:: 1.7.0
