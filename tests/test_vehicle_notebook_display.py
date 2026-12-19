"""
A vehicle animation in a notebook with the inline backend shows each frame itself, so
the figure must not be left open for the notebook to show again at the end of the cell.
"""

import matplotlib

matplotlib.use("Agg")

import IPython.display
import matplotlib.pyplot as plt
import pytest

from roboticstoolbox import Bicycle, VehiclePolygon
from roboticstoolbox.mobile import Vehicle as vehicle_module


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def run_vehicle(**kwargs):
    veh = Bicycle(workspace=10, animation=VehiclePolygon("car"), dt=0.1)
    veh.run(0.5, control=(1, 0.2), **kwargs)
    return veh


@pytest.fixture
def inline_notebook(monkeypatch):
    shown = []
    monkeypatch.setattr(vehicle_module, "_isnotebook", lambda: True)
    monkeypatch.setattr(
        plt, "get_backend", lambda: "module://matplotlib_inline.backend_inline"
    )
    monkeypatch.setattr(IPython.display, "display", lambda fig: shown.append(fig))
    monkeypatch.setattr(IPython.display, "clear_output", lambda wait=False: None)
    return shown


def test_the_figure_is_closed_after_the_run_in_an_inline_notebook(inline_notebook):
    veh = run_vehicle()

    assert len(inline_notebook) == 5  # every frame was shown, by us
    assert not plt.fignum_exists(veh._ax.figure.number)


def test_the_figure_stays_open_outside_a_notebook():
    veh = run_vehicle()

    assert plt.fignum_exists(veh._ax.figure.number)


def test_no_figure_is_made_or_closed_without_animation(inline_notebook):
    veh = Bicycle(workspace=10, animation=VehiclePolygon("car"), dt=0.1)
    veh.run(0.5, control=(1, 0.2), animate=False)

    assert inline_notebook == []
    assert plt.get_fignums() == []
