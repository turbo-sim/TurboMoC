"""Passage-first stator blades (IMPROVEMENTS item 16, geometry/stator_passage.py): requirements R1-R5 and R7 of
dev/STATOR_PARAMETRIZATION.md on the TurboExpo 2027 paper Case 1 wall (tests/data/moc_wall_paper_case1.json)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from turbo_moc.geometry import stator_passage as sp
from turbo_moc.geometry.stator_blade import (STATOR_PARAMETRIZATIONS, parametrize_stator,
                                             parametrize_stator_blade)
from turbo_moc.geometry.throat import cascade_throat, moc_throat_width

NOZZLE = json.loads((Path(__file__).parent / "data" / "moc_wall_paper_case1.json").read_text())
WALL_X, WALL_Y = np.asarray(NOZZLE["wall_final"]["x"]), np.asarray(NOZZLE["wall_final"]["y"])
Y_T = WALL_Y[0]
CONFIG = {"metal_angle_in": 0.0, "metal_angle_out": 70.0, "r_trailing": 0.5, "inlet_opening_ratio": 1.3, "n_cp": 60,
          "num_baseline_points": 500, "num_curve_points": 500}


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = f(*args, **kwargs)
    return result, caught


@pytest.fixture(scope="module", params=[True, False], ids=["symmetric", "asymmetric"])
def outline(request):
    result, caught = _quiet(sp.passage_outline, WALL_X, WALL_Y, 70.0, symmetric=request.param, r_trailing=0.5e-3,
                            kernel_x=sp.kernel_end(NOZZLE))
    assert not [w for w in caught if issubclass(w.category, sp.PassageFrontWarning)], "the paper wall must be clean"
    return result


@pytest.fixture(scope="module", params=["passage", "passage_semi"])
def blade(request):
    result, caught = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization=request.param, nozzle=NOZZLE,
                            **CONFIG)
    return result, caught


def _cascade(points, alpha):
    a = np.radians(alpha)
    return np.asarray(points) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # back to the MoC frame


def test_supersonic_walls_are_the_moc_wall(outline):
    """R1, construction: the rear suction side is the MoC wall of the neighbouring passage, to round-off."""
    s, a = outline["pitch"], np.radians(70.0)
    rear = _cascade(outline["pieces"]["ss_rear"], 70.0)[:len(WALL_X)]
    expected = np.column_stack((WALL_X - s * np.sin(a), WALL_Y - s * np.cos(a)))
    assert np.max(np.abs(rear - expected)) < 1e-12
    if outline["symmetric"]:
        lower = _cascade(outline["pieces"]["ps_rear"], 70.0)
        assert np.max(np.abs(lower - np.column_stack((WALL_X, -WALL_Y)))) < 1e-12


def test_throat_is_the_moc_throat(outline):
    """R2, construction: the narrowest gap between neighbours is the MoC throat."""
    assert abs(outline["checks"]["throat_error"]) < 1e-4
    assert outline["throat_width"] == pytest.approx((2 if outline["symmetric"] else 1) * Y_T)


def test_passage_contracts_monotonically(outline):
    """R3: the passage width falls from the inlet to the throat, so the quasi-1D pressure does (any fluid)."""
    assert outline["checks"]["width_decreasing"]


def test_joints_are_smooth_and_sides_turn_one_way(outline):
    """R4: tangent-continuous joins into the transonic zone and the MoC throat arc, no inflections in the front."""
    pieces = outline["pieces"]
    for front, after in (("ss_front", "ss_arc"), ("ps_front", "ps_transonic")):
        t_end = pieces[front][-1] - pieces[front][-2]
        t_next = pieces[after][1] - pieces[after][0]
        cosine = t_end @ t_next / np.linalg.norm(t_end) / np.linalg.norm(t_next)
        assert np.degrees(np.arccos(min(cosine, 1.0))) < 1.0
    assert outline["checks"]["inflections_pressure"] == 0
    assert outline["checks"]["inflections_suction"] == 0
    # Curvature continuous along the suction side: front -> MoC throat arc -> MoC wall at the throat (G2). Before the
    # fix of 2026-12-23 the arc ended at 8.78 1/m and the MoC wall started at 10.0 1/m (12 % jump).
    def ends(points):
        p = np.asarray(points)
        first = np.polyfit(np.arange(5), p[:5], 2)
        last = np.polyfit(np.arange(5), p[-5:], 2)
        def kappa(c, t):
            d1, d2 = 2 * c[0] * t + c[1], 2 * c[0]
            return (d1[0] * d2[1] - d1[1] * d2[0]) / np.hypot(*d1) ** 3
        return kappa(first, 0.0), kappa(last, 4.0)
    front, arc, wall = ends(pieces["ss_front"]), ends(pieces["ss_arc"]), ends(pieces["ss_rear"])
    assert front[1] == pytest.approx(arc[0], rel=0.03)
    assert arc[1] == pytest.approx(wall[0], rel=0.03)


def test_manufacturing_limits(outline):
    """R5: round LE circle of diameter max(1 mm, LE_PITCH x pitch), body never thinner than 0.9 x its width where
    the sides leave the circle, TE radius as asked."""
    assert outline["t_le"] == pytest.approx(max(1e-3, sp.LE_PITCH * outline["pitch"]))
    neck = outline["t_le"] * np.cos(np.radians(0.5 * sp.LE_WEDGE))
    assert outline["checks"]["thinnest_body"] >= 0.9 * neck
    assert outline["r_trailing"] == pytest.approx(0.5e-3)


def test_leading_edge_is_a_round_circle_with_a_wedge(outline):
    """The nose is a circle of radius t_le / 2 and the sides leave it tangentially, LE_WEDGE degrees apart."""
    nose, centre, r = outline["nose"], outline["leading_edge_centre"], 0.5 * outline["t_le"]
    assert np.allclose(np.linalg.norm(nose - centre, axis=1), r, rtol=1e-9)
    ps, ss = outline["pieces"]["ps_front"], outline["pieces"]["ss_front"]
    assert np.allclose(ps[0], nose[-1]) and np.allclose(ss[0], nose[0])
    tangents = [-1.5 * c[0] + 2.0 * c[1] - 0.5 * c[2] for c in (ps, ss)]          # second-order one-sided
    direction = [np.degrees(np.arctan2(t[1], t[0])) for t in tangents]
    assert direction[0] - direction[1] == pytest.approx(sp.LE_WEDGE, abs=0.5)


def test_sides_never_cross_and_the_thinnest_place_is_the_trailing_edge(outline):
    """The whole pressure side (front, transonic zone, rear) against the whole suction side: no crossing, and nowhere
    thinner than the TE (2 r_trailing), so the minimum thickness is the TE itself (Andrea 2026-12-23)."""
    checks, t_te = outline["checks"], 2 * outline["r_trailing"]
    assert checks["crossings"] == 0
    assert checks["min_thickness"] >= (1 - sp.THICKNESS_TOLERANCE) * t_te
    assert checks["min_thickness"] <= 1.01 * t_te                       # reached at the trailing edge
    assert checks["transonic_entry"] == 2.5 and checks["transonic_entry_angle"] == 15.0


def test_suction_side_continues_the_nose_curvature(outline):
    """G2 at the nose on the suction side (the pressure side goes from convex to concave and stays G1)."""
    p = outline["pieces"]["ss_front"][:5]

    def circle(a, b, c):                                  # curvature of the circle through three samples
        u, v = b - a, c - a
        return 2 * abs(u[0] * v[1] - u[1] * v[0]) / (np.linalg.norm(u) * np.linalg.norm(c - b) * np.linalg.norm(v))
    k1, k2, k3 = (circle(*p[i - 1:i + 2]) for i in (1, 2, 3))
    kappa = 3 * k1 - 3 * k2 + k3                          # quadratic extrapolation to the nose (s = 0)
    assert kappa == pytest.approx(2 / outline["t_le"], rel=0.03)


def test_user_leading_edge_radius():
    """``r_leading`` [mm] overrides the le_pitch rule; ``le_wedge`` 0 gives sides parallel to the inflow."""
    blade, caught = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE,
                           **{**CONFIG, "r_leading": 20.0, "le_wedge": 0.0})
    assert blade["le_thickness"] == pytest.approx(40.0) and blade["r_leading"] == pytest.approx(20.0)
    assert blade["le_wedge"] == 0.0
    assert not [w for w in caught if "not clean" in str(w.message)]
    with pytest.raises(ValueError, match="not both"):
        parametrize_stator(WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE, r_leading=20.0, t_le=40.0,
                           **CONFIG)


def test_manufacturing_limits_are_enforced():
    with pytest.raises(ValueError, match="stator minimum"):
        sp.passage_outline(WALL_X, WALL_Y, 70.0, r_trailing=0.2e-3)
    with pytest.raises(ValueError, match="stator minimum"):
        sp.passage_outline(WALL_X, WALL_Y, 70.0, t_le=0.5e-3)


def test_blade_dict_matches_the_other_parametrizations(blade):
    """R7: same keys, units and frame as ``full``/``semi``; the fitted throat and walls stay on the MoC ones."""
    result, caught = blade
    reference = parametrize_stator_blade(WALL_X, WALL_Y, metal_angle_out=70.0, n_cp=30)
    shared = set(reference) - {"pressure_throat_point"}
    assert shared <= set(result)
    assert result["units"] == "mm" and result["variant"] in ("passage", "passage_semi")
    assert ("pressure_throat_point" in result) == (result["variant"] == "passage")
    assert moc_throat_width(result) == pytest.approx((2 if result["variant"] == "passage" else 1) * Y_T * 1e3)
    assert abs(cascade_throat(result)["width"] / moc_throat_width(result) - 1) < 1e-3          # R2 on the B-spline
    assert result["moc_wall_fit_deviation"] < 0.02 * Y_T * 1e3                                  # R1 on the B-spline
    assert not [w for w in caught if "not clean" in str(w.message) or "departs" in str(w.message)]
    curve = np.column_stack((result["blade_curve"]["x"], result["blade_curve"]["y"]))
    # flow towards -y, turning towards +x, as the full blade: the TE lies below and to the side of the LE
    le, te = curve[np.argmax(curve[:, 1])], curve[np.argmin(curve[:, 1])]
    assert te[0] > le[0]


def test_mirror_negates_the_pitchwise_coordinate():
    plain, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage", nozzle=NOZZLE, **CONFIG)
    mirrored, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage", nozzle=NOZZLE,
                         **{**CONFIG, "mirror": True})
    assert np.allclose(mirrored["blade_curve"]["x"], -np.asarray(plain["blade_curve"]["x"]))
    assert np.allclose(mirrored["blade_curve"]["y"], plain["blade_curve"]["y"])
    assert mirrored["throat_fit_error"] == pytest.approx(plain["throat_fit_error"], abs=1e-9)


def test_registration_and_inputs():
    assert {"full", "semi", "passage", "passage_semi"} <= set(STATOR_PARAMETRIZATIONS)
    # passage-only inputs are dropped for the paper parametrizations
    full, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="full", nozzle=NOZZLE, le_pitch=0.1,
                     max_chord=300.0, r_leading=10.0, le_wedge=40.0, metal_angle_out=70.0)
    assert full.get("variant", "full") == "full"


def test_missing_kernel_end_is_reported():
    _, caught = _quiet(sp.passage_outline, WALL_X, WALL_Y, 70.0, symmetric=False, r_trailing=0.5e-3)
    assert any("kernel end" in str(w.message) for w in caught)
    assert sp.kernel_end({"axis": {}}) is None


def test_coarse_fit_is_reported():
    _, caught = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage", nozzle=NOZZLE,
                       **{**CONFIG, "n_cp": 20})
    assert any(issubclass(w.category, sp.PassageFitWarning) for w in caught)


def test_min_thickness_is_checked_not_applied():
    """The convergent-body correction of full/semi would move the exact throat; passage blades are only checked."""
    plain, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE, **CONFIG)
    thick, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE,
                      min_thickness_ratio=6.0, **CONFIG)
    assert thick["blade_curve"] == plain["blade_curve"] and thick["min_thickness_ratio_applied"] == 6.0
    with pytest.raises(ValueError, match="r_leading"):
        parametrize_stator(WALL_X, WALL_Y, parametrization="passage_semi", nozzle=NOZZLE, min_thickness_ratio=500.0,
                           **CONFIG)


def test_throat_constraint_is_a_small_correction():
    plain, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage", nozzle=NOZZLE, **CONFIG)
    fixed, _ = _quiet(parametrize_stator, WALL_X, WALL_Y, parametrization="passage", nozzle=NOZZLE,
                      throat_constraint=True, **CONFIG)
    assert abs(fixed["throat_fit_error"]) < 1e-4                    # constrain_throat tolerance
    move = np.abs(np.asarray(fixed["control_points"]) - np.asarray(plain["control_points"])).max()
    assert move < 0.01 * Y_T * 1e3
