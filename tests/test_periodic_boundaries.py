"""Targeted verification of curvilinear periodic boundaries (euclidean & curvature)."""
from time import perf_counter

import numpy as np
import pytest

from turbo_moc.geometry import blade_row as geo
from turbo_moc.geometry import passage_2d as planar
from turbo_moc.geometry.periodic_boundaries import PERIODIC_METHODS, validate_periodic_method


def test_validate_periodic_method():
    for method in PERIODIC_METHODS:
        assert validate_periodic_method(method) == method
    with pytest.raises(ValueError, match="periodic_method"):
        validate_periodic_method("invalid")


@pytest.mark.parametrize("method", ["euclidean", "curvature"])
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
