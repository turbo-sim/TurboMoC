"""Targeted verification of curvilinear periodic boundaries (euclidean, curvature & containment)."""
from time import perf_counter

import numpy as np
import pytest
from scipy.interpolate import BSpline

from turbo_moc.geometry import blade_row as geo
from turbo_moc.geometry import passage_2d as planar
from turbo_moc.geometry import periodic_boundaries as pb
from turbo_moc.geometry.periodic_boundaries import PERIODIC_METHODS, validate_periodic_method


def test_validate_periodic_method():
    for method in PERIODIC_METHODS:
        assert validate_periodic_method(method) == method
    with pytest.raises(ValueError, match="periodic_method"):
        validate_periodic_method("invalid")


@pytest.mark.parametrize("method", ["euclidean", "curvature", "containment"])
def test_curvilinear_periodic_monotonicity_tangency_and_clearance(small_design, method):
    nozzle, config = small_design
    config["flow_domain"]["periodic_method"] = method
    t0 = perf_counter()
    design = geo.build_design(nozzle, config)
    elapsed_ms = (perf_counter() - t0) * 1e3
    curves = design.curves
    assert curves["periodic_method"] == method
    assert curves["reference_spline_names"] == ["inlet_spline", "blade_reference_spline", "outlet_spline"]

    # Strict y-monotonicity & exact pitch separation across span
    for eta in (0.0, 0.5, 1.0):
        blade_e, curves_e = design.section(eta)
        assert np.all(np.diff(curves_e["passage_reference"][:, 1]) < 0)
        np.testing.assert_allclose(
            curves_e["periodic_right"] - curves_e["periodic_left"],
            np.tile([design.meridional_channel.pitch, 0.0], (len(curves_e["periodic_left"]), 1)),
            atol=1e-12,
        )
        cl = planar.assess_clearance(blade_e, curves_e, clearance_samples=300)
        assert cl["contained"]
        assert cl["minimum_clearance"] > 0.80 * (0.5 * cl["neighbor_gap"])

    # Exact G1 endpoint tangency with inlet/outlet extensions and G2 zero curvature at outlet join
    mid_sp = curves["blade_reference_spline"]
    for side, u_mid, u_ext in (("inlet", 0.0, 1.0), ("outlet", 1.0, 0.0)):
        t_mid = mid_sp(u_mid, 1)
        t_ext = curves[f"{side}_spline"](u_ext, 1)
        np.testing.assert_allclose(
            t_mid / np.linalg.norm(t_mid), t_ext / np.linalg.norm(t_ext), atol=1e-6
        )
    # Zero curvature at both inlet (u = 0.0) and trailing (u = 1.0) joins (G2)
    for u_join in (0.0, 1.0):
        d1 = mid_sp(u_join, 1)
        d2 = mid_sp(u_join, 2)
        kappa_join = abs(d1[0] * d2[1] - d1[1] * d2[0]) / max(np.linalg.norm(d1) ** 3, 1e-18)
        assert kappa_join < 1e-4

    # No inlet counter-steering beyond metal_angle_in
    u_dense = np.linspace(0.0, 1.0, 120)
    d1_all = mid_sp(u_dense, 1)
    phi_deg = np.rad2deg(np.arctan(-d1_all[:, 0] / d1_all[:, 1]))
    beta_in = float(design.blade["metal_angle_in"])
    beta_out = float(design.blade["metal_angle_out"])
    if beta_out > beta_in:
        assert phi_deg.min() >= beta_in - 0.5
    elif beta_out < beta_in:
        assert phi_deg.max() <= beta_in + 0.5
    assert elapsed_ms < 2000.0


def test_span_aware_curvature_beats_or_matches_euclidean_on_tapered_stator(small_design):
    nozzle, config = small_design
    config["meridional_channel"].update(hub_chord=20.0, tip_chord=20.0, num_blades=16)

    config["flow_domain"]["periodic_method"] = "euclidean"
    d_euc = geo.build_design(nozzle, config)
    cl_euc = min(
        planar.assess_clearance(*d_euc.section(e), clearance_samples=300)["minimum_clearance"]
        for e in (0.0, 0.5, 1.0)
    )

    config["flow_domain"]["periodic_method"] = "curvature"
    d_cur = geo.build_design(nozzle, config)
    cl_cur = min(
        planar.assess_clearance(*d_cur.section(e), clearance_samples=300)["minimum_clearance"]
        for e in (0.0, 0.5, 1.0)
    )
    assert cl_cur >= cl_euc - 1e-3


def test_containment_keeps_the_curvature_reference_when_it_is_already_clear(small_design):
    nozzle, config = small_design
    config["flow_domain"]["periodic_method"] = "curvature"
    curvature = geo.build_design(nozzle, config).curves["passage_reference"]
    config["flow_domain"]["periodic_method"] = "containment"
    containment = geo.build_design(nozzle, config).curves["passage_reference"]
    np.testing.assert_allclose(containment, curvature, atol=1e-12)


def test_containment_projection_restores_a_reference_that_crosses_a_boundary(small_design, monkeypatch):
    nozzle, config = small_design
    captured = {}
    stage1 = pb._stage1_medial_spline

    def spy(*args, **kwargs):
        captured["st"] = stage1(*args, **kwargs)
        return captured["st"]

    monkeypatch.setattr(pb, "_stage1_medial_spline", spy)
    config["flow_domain"]["periodic_method"] = "curvature"
    design = geo.build_design(nozzle, config)
    contour = planar.blade_contour(design.blade)
    pitch = float(design.blade["pitch"])
    reference = design.curves["blade_reference_spline"]
    base = pb._reference_quality(reference, contour, pitch, (1.0,))[0]
    assert base >= 0
    for shift in (base + 0.05 * pitch, -(base + 0.05 * pitch)):
        shifted = BSpline(reference.t, reference.c + [shift, 0.0], reference.k)
        if pb._reference_quality(shifted, contour, pitch, (1.0,))[0] < 0:
            break
    else:
        pytest.fail("the shift did not move the reference across a periodic boundary")

    repaired = pb._contained_reference(captured["st"], shifted, contour, pitch, None)
    containment, clearance = pb._reference_quality(repaired, contour, pitch, (1.0,))
    assert containment >= 0
    assert clearance >= 0.5 * pb.CONTAINMENT_CLEARANCE_MM
