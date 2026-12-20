Vehicle with trailers
---------------------

Any vehicle model can tow one or more trailers.  A :class:`~roboticstoolbox.mobile.Trailer`
describes one trailer by the two lengths of its hitch, and a
:class:`~roboticstoolbox.mobile.VehicleTrailer` is the rig that combines a vehicle with
its trailers.  Its state is the pose of the vehicle followed by one hitch angle for each
trailer, and it is driven, simulated and animated like any other vehicle, so a driver or
a control function is given the rig and sees the hitch angles::

    veh = Bicycle(L=2)
    rig = VehicleTrailer(veh, [Trailer(L1=0.5, L2=2), Trailer(L1=0.5, L2=2)])
    x = rig.run(20, control=PurePursuit(path, lookahead=5), animate=True)

The rig takes over the control of the vehicle it is made from.  The same vehicle can be
used in more than one rig, since each rig keeps its own state, but they share the
workspace of the vehicle.

.. autoclass:: roboticstoolbox.mobile.VehicleTrailer
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: roboticstoolbox.mobile.Trailer
   :members:
   :undoc-members:
   :special-members: __init__
