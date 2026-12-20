"""The classes that the documentation lists can be imported from the package."""

import pytest

import roboticstoolbox as rtb
from roboticstoolbox import mobile


@pytest.mark.parametrize("name", ["VehicleTrailer", "Trailer", "goal_error"])
def test_names_are_exported_from_the_package_and_from_mobile(name):
    assert getattr(rtb, name) is getattr(mobile, name)
    assert name in rtb.__all__
    assert name in mobile.__all__


def test_the_trailer_classes_are_the_ones_in_the_vehicle_module():
    from roboticstoolbox.mobile.Vehicle import Trailer, VehicleTrailer

    assert rtb.VehicleTrailer is VehicleTrailer
    assert rtb.Trailer is Trailer


def test_diffsteertrailer_is_removed():
    assert not hasattr(mobile, "DiffSteerTrailer")
    assert not hasattr(mobile.Vehicle, "DiffSteerTrailer")
