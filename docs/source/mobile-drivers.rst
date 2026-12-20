Drivers
=======

These classes define agents that can drive a mobile robot around a workspace, and are
useful for testing localization algorithms.

A driver chooses a goal point, and a controller turns that into the speed and steering
demand for the vehicle.  The default controller drives at a constant speed and steers in
proportion to the heading error to the goal.  Your own function, called as
``controller(vehicle, t, x, goal)`` and returning ``(speed, steering)``, can replace it, using
:func:`~roboticstoolbox.mobile.drivers.goal_error` to find the distance and heading error.
A driver is attached to a vehicle with ``veh.control = driver``, or given to a single
run with ``veh.run(control=driver)``.  A vehicle with trailers is driven in the same way,
see :doc:`mobile-trailer`.

Random Path
^^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.drivers.RandomPath
   :members:
   :undoc-members:
   :inherited-members:
   :special-members: __init__
   :show-inheritance:

Pure Pursuit
^^^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.drivers.PurePursuit
   :members:
   :undoc-members:
   :inherited-members:
   :special-members: __init__
   :show-inheritance:

Goal error
^^^^^^^^^^

.. autofunction:: roboticstoolbox.mobile.drivers.goal_error

Superclass
^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.drivers.VehicleDriverBase
   :members:
   :undoc-members:
   :inherited-members:
   :special-members: __init__
   :show-inheritance:

