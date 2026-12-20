Vehicle animation
-----------------

These classes create a graphical object that can be animated to show vehicle
position or pose.

The vehicle state gives the position of the vehicle *origin*, and the shape is drawn
around it.  By default the origin is at the rear of the shape, for every shape and for an
image, and ``origin`` moves it along the length of the vehicle, from 0 at the rear to 1
at the front.  Set ``origin_style`` to draw a marker at the origin, which is useful to see
which point the vehicle model is controlling.  For a car that steers the front wheels the
origin is the middle of the rear axle.

.. inheritance-diagram:: roboticstoolbox.VehicleMarker roboticstoolbox.VehiclePolygon roboticstoolbox.VehicleIcon
    :parts: 1
    :top-classes: roboticstoolbox.VehicleAnimationBase

.. autoclass:: roboticstoolbox.mobile.VehicleAnimationBase
   :exclude-members: add, update, plot

Simple marker
^^^^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.VehicleMarker
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
   :special-members: __init__

Polygon shape
^^^^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.VehiclePolygon
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
   :special-members: __init__

Image icon
^^^^^^^^^^

.. autoclass:: roboticstoolbox.mobile.VehicleIcon
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
   :special-members: __init__