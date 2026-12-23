"""Shared geometric throat (geometry.throat) and the stator throat check (IMPROVEMENTS items 3-5, 2026-12-22)."""
import warnings

import numpy as np
import pytest

from turbo_moc.geometry.stator_blade import ThroatFitWarning, parametrize_stator
from turbo_moc.geometry.throat import cascade_throat, moc_throat_width, polyline_distance


def _blade(x, y, pitch):
    return {"blade_curve": {"x": list(x), "y": list(y)}, "pitch": pitch}


def test_rectangle_cascade_is_exact():
    # Plate of thickness 0.3 along y; neighbour one pitch along x: the throat is pitch - thickness
    x = np.array([0.0, 0.3, 0.3, 0.0, 0.0])
    y = np.array([0.0, 0.0, 5.0, 5.0, 0.0])
    throat = cascade_throat(_blade(x, y, 2.0), refine=False)
    assert throat["width"] == pytest.approx(1.7, abs=1e-12)
    assert throat["neighbour_point"][0] - throat["point"][0] == pytest.approx(1.7, abs=1e-12)


def test_staggered_neighbour_vector():
    # A thin vertical plate with the neighbour displaced diagonally: the gap is measured along the true shortest line
    x, y = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    throat = cascade_throat(_blade(x, y, 0.0), pitch_vector=(1.0, 3.0), refine=False)
    assert throat["width"] == pytest.approx(np.hypot(1.0, 2.0), rel=1e-12)  # end of one to end of the other


def test_polyline_distance_uses_segments_not_only_vertices():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])          # long segment, vertices far from b
    b = np.array([[5.0, 1.0], [5.0, 3.0]])
    width, pa, pb = polyline_distance(a, b)
    assert width == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(pa, [5.0, 0.0]) and np.allclose(pb, [5.0, 1.0])


def _stator(small_design, **changes):
    nozzle, config = small_design
    wall = nozzle["wall_final"]
    inputs = {k: v for k, v in config["blade_geometry"].items() if k not in ("control_point_offsets",)}
    inputs.update(num_baseline_points=400, num_curve_points=400)
    inputs.update(changes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        blade = parametrize_stator(wall["x"], wall["y"], **inputs)
    return blade, [w for w in caught if issubclass(w.category, ThroatFitWarning)]


def test_moc_reference_is_the_symmetric_passage(small_design):
    blade, _ = _stator(small_design, n_cp=30)
    # full: the passage at the throat is the MoC wall and its mirror image, 2 y_t
    assert moc_throat_width(blade) == pytest.approx(2 * blade["throat_opening"], rel=1e-9)


def test_throat_is_stored_and_warned_beyond_half_a_percent(small_design):
    for n_cp in (15, 60):
        blade, caught = _stator(small_design, n_cp=n_cp)
        assert blade["throat_fitted"] == pytest.approx(cascade_throat(blade)["width"], rel=1e-12)
        assert blade["throat_fit_error"] == pytest.approx(blade["throat_fitted"] / blade["throat_moc"] - 1, rel=1e-12)
        assert bool(caught) == (abs(blade["throat_fit_error"]) > 0.005)


def test_throat_tolerance_refines_the_fit(small_design):
    coarse, _ = _stator(small_design, n_cp=15)
    assert abs(coarse["throat_fit_error"]) > 0.002, "the fixture should start outside the tolerance"
    refined, caught = _stator(small_design, n_cp=15, throat_tolerance=0.002)
    assert refined["n_cp"] > 15
    assert abs(refined["throat_fit_error"]) <= 0.002 and not caught


def test_throat_tolerance_does_not_refit_edited_blades(small_design):
    blade, _ = _stator(small_design, n_cp=15, throat_tolerance=0.002, control_point_offsets={3: 0.001})
    assert blade["n_cp"] == 15        # edits are indexed by control point: no silent refit


def test_negative_tolerance_is_rejected(small_design):
    with pytest.raises(ValueError, match="throat_tolerance"):
        _stator(small_design, throat_tolerance=-0.01)


def test_placed_throat_to_pitch_equals_the_fit_error_at_the_natural_pitch(small_design):
    """Item 5: the spline fit at the row pitch keeps the MoC throat-to-pitch ratio only at its natural pitch. There the ratio
    differs from the MoC one by the fit error alone; at another pitch-to-chord the throat opens or closes."""
    from turbo_moc.app import blade_counts
    from turbo_moc.geometry import blade_row as geo
    nozzle, config = small_design

    def deviation():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ThroatFitWarning)  # n_cp 15: the fit error is the point here
            blade = geo.build_design(nozzle, config).blade
        return cascade_throat(blade)["width"] / blade["pitch"] / blade["throat_pitch_moc"] - 1, blade

    natural = blade_counts.sizing(config, blade_counts.native_passage(config, nozzle))
    channel = config["meridional_channel"]
    off, _ = deviation()
    factor = natural["natural_num_blades"] / channel["num_blades"]
    channel["hub_chord"] *= factor
    channel["tip_chord"] *= factor
    on, blade = deviation()
    assert on == pytest.approx(blade["throat_fit_error"], abs=2e-4)
    assert abs(off - on) > 0.01


# --- Item 4b: constrained throat fit (opt-in, 2026-12-23) ---------------------------------------------------------

@pytest.mark.parametrize("parametrization", ["full", "semi"])
@pytest.mark.parametrize("n_cp", [15, 30])
def test_throat_constraint_holds_the_moc_throat(small_design, parametrization, n_cp):
    free, _ = _stator(small_design, parametrization=parametrization, n_cp=n_cp)
    held, caught = _stator(small_design, parametrization=parametrization, n_cp=n_cp, throat_constraint=True)
    assert held["n_cp"] == n_cp and held["throat_constraint_applied"]
    assert abs(held["throat_fit_error"]) < 5e-4 and not caught
    assert 0 < held["throat_constraint_shift"] < 0.05
    # The correction is local: the trailing edge (locked control points) and the far end do not move
    a, b = np.asarray(free["control_points"]), np.asarray(held["control_points"])
    assert np.allclose(a[:2], b[:2]) and np.allclose(a[-2:], b[-2:])
    assert np.count_nonzero(np.linalg.norm(a - b, axis=1) > 1e-12) <= 8   # only the throat points' supports


def test_throat_constraint_is_off_by_default(small_design):
    default, _ = _stator(small_design, n_cp=15)
    off, _ = _stator(small_design, n_cp=15, throat_constraint=False)
    assert not default["throat_constraint_applied"]
    assert default["control_points"] == off["control_points"]


def test_throat_constraint_keeps_control_point_edits(small_design):
    held, _ = _stator(small_design, n_cp=15, throat_constraint=True)
    edited, _ = _stator(small_design, n_cp=15, throat_constraint=True, control_point_offsets={3: 0.001})
    moved = np.linalg.norm(np.asarray(edited["control_points"]) - np.asarray(held["control_points"]), axis=1)
    assert moved[3] > 0 and np.count_nonzero(moved > 1e-12) == 1   # the edit applies on the constrained baseline


def test_throat_constraint_must_be_a_flag(small_design):
    with pytest.raises(ValueError, match="throat_constraint"):
        _stator(small_design, throat_constraint="yes")
