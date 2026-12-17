"""Tests for 3D spanwise deformation methods (elastic, rbf_tps, harmonic) and wall sliding."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from turbo_moc.app import workflow
from turbo_moc.app.application import controls
from turbo_moc.configuration import project as projects
from turbo_moc.configuration.row import validate_mesh_configuration
from turbo_moc.geometry import blade_row as geo
from turbo_moc.meshing import mesh_3d as mesh
from turbo_moc.meshing.deformation import (
    DEFORMATION_METHODS,
    SeamlessPeriodicDeformer,
    validate_deformation_method,
)
from turbo_moc.meshing.wall_sliding import (
    ExactBladeContour,
    TangentialWallSlideDeformer,
    supports_wall_sliding,
)


def test_older_project_defaults_deformation_method_for_both_rows():
    original = projects.set_design_mode(projects.default_project(), "stator_rotor")
    original["rows"][0]["mesh"]["numerics"].pop("deformation_method")
    original["rows"][1]["mesh"]["numerics"]["deformation_method"] = "rbf_tps"
    before = deepcopy(original)
    normalized = projects.validate_project(projects.normalize_project(original))
    assert original == before
    assert [r["mesh"]["numerics"]["deformation_method"] for r in normalized["rows"]] == [
        "elastic",
        "rbf_tps",
    ]
    assert projects.normalize_project(yaml.safe_load(yaml.safe_dump(normalized))) == normalized
    normalized["rows"][1]["mesh"]["numerics"].pop("deformation_method")
    assert (
        projects.normalize_project(normalized)["rows"][1]["mesh"]["numerics"]["deformation_method"]
        == "elastic"
    )


@pytest.mark.parametrize("value", ["", "unknown", "biharmonic", None, 123, True])
def test_invalid_deformation_method_rejected(value):
    with pytest.raises(ValueError, match="deformation_method"):
        validate_deformation_method(value)
    mesh_cfg = projects.default_project()["rows"][0]["mesh"]
    mesh_cfg["numerics"]["deformation_method"] = value
    with pytest.raises(ValueError, match="deformation_method"):
        validate_mesh_configuration(mesh_cfg)


@pytest.mark.parametrize("method", DEFORMATION_METHODS)
def test_deformation_method_invalidates_volume_only(method):
    config = projects.row_configuration(projects.default_project(), "stator_1")
    before = workflow.keys(config)
    config["mesh"]["numerics"]["deformation_method"] = method
    validate_mesh_configuration(config["mesh"])
    after = workflow.keys(config)
    assert before["nozzle"] == after["nozzle"]
    assert before["geometry"] == after["geometry"]
    assert before["reference"] == after["reference"]
    assert (before["volume"] == after["volume"]) == (method == "elastic")


def test_app_deformation_method_control_renders_dropdown():
    (label,) = controls({"deformation_method": "elastic"}, "mesh.numerics", "stator_1")
    widget = label.children[1]
    assert widget.id["path"] == "mesh.numerics.deformation_method"
    assert widget.value == "elastic"
    values = [opt["value"] for opt in widget.options]
    assert values == list(DEFORMATION_METHODS)
    assert "P1 elasticity" in label.title


def _synthetic_periodic_section():
    points = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)], dtype=float)
    cells = np.array(
        [
            [5 * j + i, 5 * j + i + 1, 5 * (j + 1) + i + 1, 5 * (j + 1) + i]
            for j in range(4)
            for i in range(4)
            if not (i in (1, 2) and j in (1, 2))
        ]
    )
    used = np.unique(cells)
    points, cells = points[used], np.searchsorted(used, cells)
    edges = np.sort(np.concatenate([cells[:, [j, (j + 1) % 4]] for j in range(4)]), axis=1)
    edges, counts = np.unique(edges, return_counts=True, axis=0)
    boundaries = {name: [] for name in ("blade", "inlet", "outlet", "periodic_left", "periodic_right")}
    for edge in edges[counts == 1]:
        ends = points[edge]
        name = (
            "inlet"
            if np.all(ends[:, 1] == 2)
            else "outlet"
            if np.all(ends[:, 1] == -2)
            else "periodic_left"
            if np.all(ends[:, 0] == -2)
            else "periodic_right"
            if np.all(ends[:, 0] == 2)
            else "blade"
        )
        boundaries[name].append(edge)
    section = {
        "xy": points,
        "cells": {3: cells},
        "boundaries": {name: np.array(items) for name, items in boundaries.items()},
        "profile": {"enabled": True, "stack_thickness": 0.8},
        "slave": np.flatnonzero(points[:, 0] == 2),
        "master": np.flatnonzero(points[:, 0] == -2),
    }
    reference = {
        "inlet": np.array([[-2, 2], [2, 2]], float),
        "outlet": np.array([[-2, -2], [2, -2]], float),
        "periodic_left": np.array([[-2, 2], [-2, -2]], float),
        "periodic_right": np.array([[2, 2], [2, -2]], float),
    }
    return section, reference


@pytest.mark.parametrize("method", DEFORMATION_METHODS)
def test_all_methods_preserve_collar_periodicity_and_sliding_cap(method):
    section, reference = _synthetic_periodic_section()
    scale = 1.05
    target = {name: values * [1, scale] for name, values in reference.items()}
    deformation = mesh.CoreDeformation(
        section,
        {"blade_size": 0.25, "deformation_method": method},
        sliding_boundaries=("inlet",),
    )
    result = deformation.deform(scale, reference, target, 4.0)
    points = section["xy"]
    assert np.allclose(result[deformation.collar], points[deformation.collar] * scale)
    inlet = np.flatnonzero(points[:, 1] == 2)
    interior = inlet[np.abs(points[inlet, 0]) < 2]
    assert np.allclose(result[inlet, 1], 2 * scale)
    assert not np.allclose(result[interior, 0], points[interior, 0])
    assert np.all(np.diff(result[inlet, 0]) > 0)
    outlet = np.flatnonzero(points[:, 1] == -2)
    assert np.allclose(result[outlet, 0], points[outlet, 0])
    np.testing.assert_allclose(
        result[section["slave"]] - result[section["master"]],
        np.tile([4.0, 0.0], (len(section["slave"]), 1)),
        atol=1e-10,
    )


def test_real_annular_stator_all_three_deformation_methods(small_design, tmp_path):
    nozzle, config = small_design
    # Ensure non-trivial hub/tip scale variation so CoreDeformation runs on hub and tip
    config["meridional_channel"].update(hub_radius=60.0, blade_height=18.0, hub_chord=20.0, tip_chord=20.0)
    design = geo.build_design(nozzle, config)
    assert supports_wall_sliding(design.blade)

    ref_dir = tmp_path / "reference"
    mesh.reference_mesh(design, config, ref_dir)
    section, loaded_design = mesh.load_section(ref_dir)

    # Verify wall-sliding deformer preserves exact analytic blade CAD at hub scale
    hub_scale = loaded_design.meridional_channel.section_scale(0.0)
    assert not np.isclose(hub_scale, 1.0)
    ws = TangentialWallSlideDeformer(section, loaded_design.blade, loaded_design.meridional_channel.pitch)
    q_ws, ws_info = ws.deform(hub_scale, check_cad=True)
    assert ws_info["n_inverted"] == 0
    assert ws_info["wall_cad_err_mm"] < 1e-6
    assert ws_info["periodic_err_mm"] < 1e-10
    assert ws_info["max_slide_mm"] > 0.0

    # Verify seamless periodic deformer without wall sliding also preserves exact periodicity
    seamless = SeamlessPeriodicDeformer("elastic", section, loaded_design.meridional_channel.pitch)
    q_sm, sm_info = seamless.deform(hub_scale)
    assert sm_info["n_inverted"] == 0
    assert sm_info["periodic_err_mm"] < 1e-10

    # Verify full 3D volume sweep succeeds for all 3 deformation methods
    for method in DEFORMATION_METHODS:
        cfg = deepcopy(config)
        cfg["mesh"]["numerics"]["deformation_method"] = method
        vol_dir = tmp_path / f"vol_{method}"
        summary = mesh.volume_mesh(section, loaded_design, cfg, vol_dir)
        assert summary["deformation_method"] == method
        assert summary["quality"]["min_sicn"] > 0.0
        assert summary["quality"]["min_determinant_jacobian"] > 0.0
        assert summary["quality"]["max_periodic_error_mm"] < 1e-7


def test_exact_blade_contour_round_trip(small_design):
    nozzle, config = small_design
    design = geo.build_design(nozzle, config)
    contour = ExactBladeContour(design.blade)
    pts = np.column_stack((design.blade["blade_curve"]["x"], design.blade["blade_curve"]["y"]))
    proj = contour.project(pts)
    assert float(np.max(proj["dist"])) < 1e-7


def test_coupled_2d_sizing_heuristics_defaults(small_design, tmp_path):
    from turbo_moc.meshing import mesh_2d as msh2

    assert np.isclose(msh2.CORE_AREA_GROWTH, 1.12)
    assert np.isclose(msh2.OUTER_TANGENTIAL_ASPECT_LIMIT, 2.0)

    # Caps requested blade_size to 2 * last_height when inflation is enabled
    profile = {"enabled": True, "last_height": 0.07, "stack_thickness": 0.42}
    assert np.isclose(msh2.effective_blade_size({"blade_size": 0.35}, profile), 0.14)
    # Leaves smaller requested blade_size unchanged
    assert np.isclose(msh2.effective_blade_size({"blade_size": 0.10}, profile), 0.10)
    # Leaves requested blade_size unchanged when inflation is disabled
    disabled = {"enabled": False, "last_height": 0.0, "stack_thickness": 0.0}
    assert np.isclose(msh2.effective_blade_size({"blade_size": 0.35}, disabled), 0.35)

    # Real 2D reference mesh records inflation_front basis and coupled effective blade size
    nozzle, config = small_design
    design = geo.build_design(nozzle, config)
    summary = mesh.reference_mesh(design, config, tmp_path / "coupled_ref")
    trans = summary["core_transition"]
    assert trans["core_transition_basis"] == "inflation_front"
    assert np.isclose(trans["area_growth_target"], 1.12)
    expected_eff = min(
        config["mesh"]["numerics"]["blade_size"],
        2.0 * summary["inflation_profile"]["last_height"],
    )
    assert np.isclose(trans["effective_blade_size_mm"], expected_eff)
    assert trans["tangential_spacing_max_mm"] <= expected_eff * 1.5

