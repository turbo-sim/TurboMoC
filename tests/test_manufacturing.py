"""Manufacturing limits of placed blades (IMPROVEMENTS item 6, geometry/manufacturing.py)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from turbo_moc.geometry import manufacturing
from turbo_moc.geometry.stator_blade import parametrize_stator

NOZZLE = json.loads((Path(__file__).parent / "data" / "moc_wall_paper_case1.json").read_text())
WALL_X, WALL_Y = NOZZLE["wall_final"]["x"], NOZZLE["wall_final"]["y"]


def _circle_blade(radius, n_cp=40):
    """A closed cubic B-spline close to a circle of ``radius``: its nose diameter is 2 radius."""
    from scipy.interpolate import make_interp_spline
    t = np.linspace(0, 2 * np.pi, 400)
    points = np.column_stack((radius * np.cos(t), radius * np.sin(t)))
    spline = make_interp_spline(np.linspace(0, 1, len(t)), points, k=3)
    return {"knots": spline.t.tolist(), "control_points": spline.c.tolist(), "r_trailing": 0.3}


def test_round_nose_diameter():
    edges = manufacturing.stator_edges(_circle_blade(2.0))
    assert edges["leading_edge"] == pytest.approx(4.0, rel=1e-3)
    assert edges["trailing_edge"] == pytest.approx(0.6)
    assert edges["leading_edge_measure"].startswith("nose diameter")


def test_passage_stator_reads_its_le_thickness():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blade = parametrize_stator(WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE,
                                   metal_angle_out=70.0, r_trailing=0.5, n_cp=60)
    edges = manufacturing.stator_edges(blade)
    assert edges["leading_edge"] == pytest.approx(blade["le_thickness"])
    assert edges["trailing_edge"] == pytest.approx(1.0)
    assert manufacturing.check(edges, "stator") == []


def test_limits_and_tolerance():
    edges = {"leading_edge": 0.8, "trailing_edge": 0.497, "limits": {"leading_edge": 1.0, "trailing_edge": 0.5}}
    messages = manufacturing.check(edges, "stator")
    assert len(messages) == 1 and "leading edge 0.8 mm" in messages[0]          # 0.497 is within the 2 % tolerance
    with pytest.warns(manufacturing.ManufacturingWarning):
        manufacturing.check(edges, "stator", warn=True)
    assert manufacturing.check(None, "rotor") == []


def test_rotor_edges_scale_to_the_placed_blade():
    rotor = {"pitch": 2.0, "beta_inlet": 60.0, "blade": {"le_radius": 0.01, "te_radius": 0.005, "translate": 0.0}}
    edges = manufacturing.rotor_edges(rotor, {"natural_pitch": 40.0})        # 20 mm per solver unit
    assert edges["leading_edge"] == pytest.approx(0.4) and edges["trailing_edge"] == pytest.approx(0.2)
    assert len(manufacturing.check(edges, "rotor")) == 2
    assert manufacturing.rotor_edges({"pitch": 1.0, "blade": {}}, {"natural_pitch": 1.0}) is None
