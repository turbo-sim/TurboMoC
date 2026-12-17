"""Stator reference-line option: schema, span-wise geometry, GUI exposure and Gmsh conformity."""
import copy
from pathlib import Path

import numpy as np
import pytest

from turbo_moc.configuration import project as projects
from turbo_moc.configuration.flow_domain import normalize, to_flat, to_passage
from turbo_moc.geometry import blade_row
from turbo_moc.geometry import passage_2d as planar
from turbo_moc.meshing import mesh_2d

CASE = Path(__file__).resolve().parents[1] / "examples/apps/cases/axial_stator.yaml"


def walk(component):
    """Yield every Dash component below ``component`` (depth-first)."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    for child in (children if isinstance(children, (list, tuple)) else [children]):
        if hasattr(child, "children") or hasattr(child, "id"):
            yield from walk(child)


@pytest.fixture
def stator_case(small_design):
    nozzle, _ = small_design
    config = projects.row_configuration(projects.load_project(CASE), "stator_1")
    config["meridional_channel"]["num_blades"] = 12
    config["blade_geometry"].update(r_trailing=0.1, num_baseline_points=100, num_curve_points=100, n_cp=15)
    config["flow_domain"]["number_of_points"] = 40
    config["flow_domain"]["inlet"]["extension_length"] = 0.5
    config["flow_domain"]["outlet"]["extension_length"] = 0.5
    config["mesh"]["numerics"].update(terminal_output=False, blade_size=0.7, domain_size=3,
        curvature_elements=16, smoothing_steps=1, span_layers=3, span_stretch=0.8)
    config["mesh"]["numerics"]["inflation_layers"].update(first_height=0.03, growth_ratio=1.4, thickness=0.15)
    return nozzle, config


def test_reference_line_defaults_to_construction_and_rejects_unknown_values():
    assert planar.validate_flow_domain_settings({})["reference_line"] == "construction"
    assert planar.validate_flow_domain_settings({"reference_line": "midline"})["reference_line"] == "midline"
    with pytest.raises(ValueError, match="reference_line"):
        planar.validate_flow_domain_settings({"reference_line": "spline"})


def test_reference_line_round_trips_and_legacy_inputs_stay_unchanged():
    nested = normalize({"reference_line": "midline"})
    assert to_flat(nested)["reference_line"] == "midline"
    assert to_passage(nested)["smooth"]["reference_line"] == "midline"
    assert "reference_line" not in to_flat(normalize({}))


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_midline_reference_keeps_blade_inside_periodics_at_every_span(stator_case, eta):
    nozzle, config = stator_case
    config["flow_domain"]["reference_line"] = "midline"
    design = blade_row.build_design(nozzle, config)
    blade, curves = design.section(eta)
    clearance = planar.assess_clearance(blade, curves)
    assert clearance["contained"]
    assert clearance["minimum_clearance"] > 0
    assert curves["reference_spline_names"] == ["inlet_spline", "blade_reference_spline", "outlet_spline"]
    np.testing.assert_allclose(curves["periodic_left"], curves["passage_reference"] - [blade["pitch"] / 2, 0])
    np.testing.assert_allclose(curves["periodic_right"], curves["passage_reference"] + [blade["pitch"] / 2, 0])


def test_default_reference_keeps_construction_curves(stator_case):
    nozzle, config = stator_case
    _, curves = blade_row.build_design(nozzle, config).section(0.5)
    assert "convergent" in curves and "divergent" in curves
    assert "blade_reference" not in curves


def test_midline_sections_mesh_with_conforming_periodics(stator_case, tmp_path):
    nozzle, config = stator_case
    config["flow_domain"]["reference_line"] = "midline"
    design = blade_row.build_design(nozzle, config)
    settings = copy.deepcopy(config["mesh"])
    settings.update(show_gui=False, report={"enabled": False})
    settings["cgns"]["enabled"] = False
    settings["matplotlib"]["dpi"] = 40
    for eta in (0.0, 0.5, 1.0):
        blade, curves = design.section(eta)
        stats = mesh_2d.create_mesh(blade, curves, settings, tmp_path / f"eta_{eta}", show_gui=False)
        assert stats["minimum_scaled_jacobian"] > 0
        assert stats["periodic_node_pairs"] > 0


def test_stator_flow_domain_panel_offers_reference_line_dropdown():
    from turbo_moc.app import application

    project = projects.load_project(CASE)
    panel = application.flow_domain_controls(project, projects.get_row(project, "stator_1"))
    identifiers = [getattr(component, "id", None) for component in walk(panel)]
    assert {"type": "parameter", "row": "stator_1", "path": "flow_domain.reference_line"} in identifiers


def test_shape_optimization_flag_is_boolean_and_defaults_off():
    from turbo_moc.configuration.flow_domain import normalize, to_passage
    assert normalize({"2D_shape_optimization": True})["2D_shape_optimization"] is True
    assert "2D_shape_optimization" not in normalize({})
    with pytest.raises(ValueError, match="2D_shape_optimization"):
        normalize({"2D_shape_optimization": "yes"})
    passage = to_passage(normalize({"2D_shape_optimization": True}))
    assert passage["2D_shape_optimization"] is True
    assert "2D_shape_optimization" not in passage["smooth"]


def test_shape_optimization_skips_only_hub_and_tip_containment(stator_case, monkeypatch):
    from turbo_moc.geometry import blade_row

    nozzle, config = stator_case
    calls = []
    original = blade_row.require_containment

    def spy(blade, curves):
        calls.append(1)
        return original(blade, curves)

    monkeypatch.setattr(blade_row, "require_containment", spy)
    blade_row.build_design(nozzle, copy.deepcopy(config))
    assert len(calls) == 3  # midspan, hub and tip

    calls.clear()
    config["flow_domain"]["2D_shape_optimization"] = True
    design = blade_row.build_design(nozzle, config)
    assert len(calls) == 1  # midspan only
    blade, curves = design.section(0.5)
    assert planar.assess_clearance(blade, curves)["contained"]


def test_planar_yaml_exposes_shape_optimization_flag_default_false():
    from turbo_moc.configuration.planar import read_configuration

    source = Path(__file__).resolve().parents[1] / "examples/gmsh_2D/workflow_gmsh_stator_2D.yaml"
    config = read_configuration(source)
    assert config["row_configuration"]["flow_domain"]["2D_shape_optimization"] is False
