"""Section-wise (spanwise) 3D design: radial-equilibrium laws, project settings and the stator/rotor plans."""
import math
from copy import deepcopy

import jaxprop as jxp
import numpy as np
import pytest

from turbo_moc.configuration import project as projects
from turbo_moc.core import spanwise as law
from turbo_moc.workflows import spanwise


@pytest.fixture(scope="module")
def case1():
    """TurboExpo 2027 Case 1 (sf3k70): cyclopentane, P0 1171.764 kPa, Q0 0.05, alpha_2 70 deg, hub impulse."""
    fluid = jxp.Fluid("Cyclopentane", backend="HEOS")
    inlet = fluid.get_state(jxp.PQ_INPUTS, 1171764.0, 0.05)
    return fluid, inlet


def _equilibrium_residual(name, alpha, exponent=1.0, r_ref=397.1):
    """Max |d(c^2/2)/dr + c_theta^2 / r| / (c^2 / r) of a law (simple radial equilibrium, uniform h0, s0)."""
    radius = np.linspace(377.1, 417.1, 401)
    shape = np.array([law.velocity_shape(name, r, r_ref, alpha, exponent) for r in radius])
    c, c_theta = shape[:, 0], shape[:, 2]
    residual = np.gradient(0.5 * c ** 2, radius) + c_theta ** 2 / radius
    return float(np.max(np.abs(residual[2:-2]) / (c[2:-2] ** 2 / radius[2:-2])))


@pytest.mark.parametrize("name, alpha, exponent", [
    ("constant_angle", 70.0, 1.0), ("free_vortex", 70.0, 1.0), ("vortex_exponent", 70.0, 0.0),
    ("vortex_exponent", 70.0, 0.5), ("vortex_exponent", 45.0, -1.0)])  # Forced vortex at 70 deg: no c_m at the tip
def test_laws_satisfy_simple_radial_equilibrium(name, alpha, exponent):
    assert _equilibrium_residual(name, alpha, exponent) < 1e-4


def test_law_closed_forms():
    r_ref, alpha = 397.1, 70.0
    tangent = math.tan(math.radians(alpha))
    for radius in (377.1, 397.1, 417.1):
        c, c_m, c_theta, angle = law.velocity_shape("free_vortex", radius, r_ref, alpha)
        assert c_m == pytest.approx(1.0) and c_theta * radius == pytest.approx(tangent * r_ref)
        c, c_m, c_theta, angle = law.velocity_shape("constant_angle", radius, r_ref, alpha)
        assert angle == pytest.approx(alpha)
        assert c == pytest.approx(math.hypot(1, tangent) * (radius / r_ref) ** (-math.sin(math.radians(alpha)) ** 2))
        assert law.velocity_shape("vortex_exponent", radius, r_ref, alpha, 1.0) == pytest.approx(
            law.velocity_shape("free_vortex", radius, r_ref, alpha))
        c, c_m, c_theta, angle = law.velocity_shape("vortex_exponent", radius, r_ref, alpha, 0.0)
        assert c_theta == pytest.approx(tangent)
        assert c_m ** 2 == pytest.approx(1 - 2 * tangent ** 2 * math.log(radius / r_ref))


def test_law_without_meridional_velocity_raises():
    with pytest.raises(ValueError, match="no meridional velocity"):
        law.velocity_shape("vortex_exponent", 600.0, 397.1, 80.0, -1.0)


def test_case1_stator_exit_matches_paper_sections(case1):
    """Stored TurboExpo sections (three_d/sections_sf3k70): exit pressures 51400 / 63673.26 / 76770.11 Pa."""
    fluid, inlet = case1
    result = law.stator_exit(fluid, inlet, 377.1, 40.0, 70.0, 51400.0)
    pressures = [item["p"] for item in result["stations"]]
    assert pressures == pytest.approx([51400.0, 63673.26, 76770.11], rel=1e-6)
    assert all(item["alpha_deg"] == pytest.approx(70.0) for item in result["stations"])
    assert result["pressure_rise"] == pytest.approx(76770.11 / 51400 - 1, rel=1e-5)
    assert 30 < result["annulus_mass_flow"] < 36
    mid = law.station(result, 0.5)
    again = law.stator_exit(fluid, inlet, 377.1, 40.0, 70.0, mid["p"], anchor="midspan")
    assert [item["p"] for item in again["stations"]] == pytest.approx(pressures, rel=1e-9)
    vortex = law.stator_exit(fluid, inlet, 377.1, 40.0, 70.0, 51400.0, law="free_vortex")
    c_m = [item["c_m"] for item in vortex["stations"]]
    assert c_m == pytest.approx([c_m[0]] * 3) and vortex["stations"][0]["alpha_deg"] > 70 > \
        vortex["stations"][-1]["alpha_deg"]


def test_five_sections_and_names(case1):
    fluid, inlet = case1
    result = law.stator_exit(fluid, inlet, 377.1, 40.0, 70.0, 51400.0, fractions=law.span_fractions(5))
    assert [law.section_name(item["eta"]) for item in result["stations"]] == [
        "hub", "quarter", "mid", "three_quarter", "tip"]
    assert np.all(np.diff([item["p"] for item in result["stations"]]) > 0)
    with pytest.raises(ValueError):
        law.span_fractions(4)


@pytest.mark.parametrize("change, message", [
    ({"law": "spiral"}, "law"), ({"anchor": "tip"}, "anchor"), ({"sections": 4}, "sections"),
    ({"enabled": 1}, "enabled"), ({"exponent": float("nan")}, "exponent"),
    ({"rotor_wall_mach": {"mid": {"M_lower": 1.2}}}, "rotor_wall_mach"),
    ({"rotor_wall_mach": {"tip": {"M_outlet": 1.2}}}, "may set only"),
    ({"rotor_wall_mach": {"tip": {"M_lower": 0.9}}}, "above 1"),
    ({"rotor_wall_mach": {"quarter": {"M_lower": 1.2}}}, "rotor_wall_mach"),
])
def test_validate_rejects(change, message):
    with pytest.raises(ValueError, match=message):
        law.validate({**deepcopy(law.DEFAULTS), **change})


def test_validate_accepts_overrides():
    law.validate({**deepcopy(law.DEFAULTS), "sections": 5,
                  "rotor_wall_mach": {"hub": {"M_lower": 1.2}, "quarter": {"M_upper": 1.7}}})
    with pytest.raises(ValueError, match="exactly"):
        law.validate({**deepcopy(law.DEFAULTS), "extra": 1})


def test_project_defaults_and_saved_projects():
    new = projects.default_project("axial")
    assert new["machine"]["spanwise"] == law.DEFAULTS and spanwise.settings(new) is not None
    saved = deepcopy(new)
    del saved["machine"]["spanwise"]
    loaded = projects.validate_project(projects.normalize_project(saved))
    assert "spanwise" not in loaded["machine"] and spanwise.settings(loaded) is None  # Absent = off, file unchanged
    bad = deepcopy(new)
    bad["machine"]["spanwise"]["law"] = "spiral"
    with pytest.raises(ValueError, match="law"):
        projects.validate_project(bad)
    linear = projects.default_project("linear")
    assert "spanwise" not in linear["machine"] and spanwise.settings(linear) is None  # Axial machines only
    switched = projects.set_machine_type(new, "linear")
    assert switched["machine"]["spanwise"] == law.DEFAULTS and spanwise.settings(switched) is None  # Kept, inactive


def test_stator_plan_sets_midspan_pressure():
    project = projects.default_project("axial")
    config = projects.row_configuration(project, "stator_1")
    inputs = config["method_of_characteristics"]
    from turbo_moc.configuration.fluid_inputs import exit_pressure
    anchor = exit_pressure(inputs)
    block = {**deepcopy(law.DEFAULTS), "rotor_wall_mach": {"tip": {"M_lower": 1.15}}}
    spanwise.stator_plan(block, config)
    plan = config["spanwise"]
    assert "rotor_wall_mach" not in plan and "enabled" not in plan  # Rotor settings do not touch the stator job
    assert plan["anchor_pressure"] == pytest.approx(anchor)
    assert law.station(plan, 0.0)["p"] == pytest.approx(anchor)
    assert inputs["outlet_condition"] == "pressure" and inputs["p_back"] == pytest.approx(law.station(plan, 0.5)["p"])
    assert inputs["p_back"] > anchor


def test_disabled_spanwise_keeps_the_job_identity():
    from turbo_moc.app import workflow as flow
    from turbo_moc.app.rotor_inlet import resolve_configuration
    project = projects.default_project("axial")
    plain = projects.row_configuration(project, "stator_1")
    project["machine"]["spanwise"]["enabled"] = False
    resolved = resolve_configuration(project, "stator_1", {})
    assert "spanwise" not in resolved and flow.keys(resolved) == flow.keys(plain)
    project["machine"]["spanwise"]["enabled"] = True
    assert flow.keys(resolve_configuration(project, "stator_1", {}))["nozzle"] != flow.keys(plain)["nozzle"]


def _rotor_case(case1, anchor="hub"):
    fluid, inlet = case1
    plan = law.stator_exit(fluid, inlet, 377.1, 40.0, 70.0, 51400.0, anchor=anchor)
    stator = {"method_of_characteristics": {"fluid_name": "Cyclopentane"},
              "spanwise": {**{key: law.DEFAULTS[key] for key in spanwise.STATOR_KEYS}, "anchor": anchor, **plan}}
    sections = {"sections": [{"eta": item["eta"], "name": law.section_name(item["eta"]), "radius_mm": item["radius_mm"],
                              "alpha_deg": item["alpha_deg"],
                              "exit_state": {key: item[key] for key in ("p", "T", "rho")} | {"M": item["M"]}}
                             for item in plan["stations"]]}
    rotor = {"rotor_design": {"blade_type": "vortex", "outlet_condition": "reaction", "degree_of_reaction": 0.1},
             "meridional_channel": {"hub_radius": 377.1, "blade_height": 40.0, "num_blades": 175},
             "inlet_coupling": {"stator_efficiency": 0.97}, "rotor_source": {}}
    return rotor, stator, sections


def test_rotor_plan_hub_impulse(case1):
    """Case 1 hub section (sections_final_sf3k70/rotor_hub.json): U 118.47 m/s, M_rel 1.4199, beta 58.31 deg."""
    rotor, stator, sections = _rotor_case(case1)
    omega = 3000 * 2 * math.pi / 60
    spanwise.rotor_plan(rotor, stator, sections, omega, {"tip": {"M_lower": 1.14}})
    source = rotor["rotor_source"]["spanwise"]
    assert rotor["rotor_design"]["p_back"] == pytest.approx(51400.0) == source["outlet_pressure"]
    assert source["replaced_outlet"] == {"outlet_condition": "reaction", "degree_of_reaction": 0.1}
    assert source["wall_mach"] == {"tip": {"M_lower": 1.14}}
    hub = source["stations"][0]
    assert hub["U"] == pytest.approx(118.469, abs=1e-3)
    assert hub["triangle"]["M_rel"] == pytest.approx(1.41988, abs=2e-4)
    assert hub["triangle"]["beta_rel_deg"] == pytest.approx(58.3113, abs=5e-3)


def test_rotor_plan_requirements(case1):
    rotor, stator, sections = _rotor_case(case1, anchor="midspan")
    with pytest.raises(ValueError, match="uniform exit pressure"):
        spanwise.rotor_plan(rotor, stator, sections, 300.0)
    rotor["rotor_design"]["blade_type"] = "reaction"
    with pytest.raises(ValueError, match="vortex blade"):
        spanwise.rotor_plan(rotor, stator, sections, 300.0)


def test_mesh_profiles_and_checks():
    rotor = {"role": "rotor", "sections": [
        {"name": name, "rotor_result": f"{name}.json", "leading_edge_mm": 0.5, "trailing_edge_mm": edge,
         "starts": starts, "starting_margin": margin}
        for name, edge, starts, margin in (("hub", 0.5, True, 1.03), ("mid", 0.5, True, 1.02),
                                           ("tip", 0.3, False, 0.98))]}
    assert spanwise.mesh_profiles(rotor) == {"hub": "hub.json", "mid": "mid.json", "tip": "tip.json"}
    messages = spanwise.checks(rotor)
    assert any("tip section: trailing edge 0.3 mm" in text for text in messages)
    assert any("tip section: starting margin 0.980" in text for text in messages)
    assert len(messages) == 2
    rotor["sections"][0]["warnings"] = ["No unique incidence for M 1.593; the blade is built at zero incidence."]
    assert any(text.startswith("rotor hub section: No unique incidence") for text in spanwise.checks(rotor))
    stator = {"role": "stator", "sections": [{"name": name, "moc_result": f"{name}.json", "alpha_deg": 70.0}
                                             for name in ("hub", "mid", "tip")]}
    with pytest.raises(ValueError, match="stator_geometry"):
        spanwise.mesh_profiles(stator)
    assert spanwise.mesh_profiles(None) is None


def test_sidebar_edits_reach_the_machine_block():
    from turbo_moc.app import workflow as flow
    project = projects.default_project("axial")
    ident = lambda path: {"type": "parameter", "row": "", "path": f"spanwise.{path}"}
    edits = [("law", "free_vortex"), ("sections", 5.0), ("anchor", "midspan"),
             ("rotor_wall_mach.tip.M_lower", 1.14), ("rotor_wall_mach.hub.M_upper", None)]
    edited = projects.validate_project(flow.edited_project(project, [value for _, value in edits],
                                                           [ident(path) for path, _ in edits]))
    block = edited["machine"]["spanwise"]
    assert block["law"] == "free_vortex" and block["sections"] == 5 and isinstance(block["sections"], int)
    assert block["anchor"] == "midspan" and block["rotor_wall_mach"] == {"tip": {"M_lower": 1.14}}
    cleared = flow.edited_project(edited, [None], [ident("rotor_wall_mach.tip.M_lower")])
    assert cleared["machine"]["spanwise"]["rotor_wall_mach"] == {}
    with pytest.raises(ValueError, match="requires a value"):
        flow.edited_project(edited, [None], [ident("law")])
    saved = deepcopy(project)
    del saved["machine"]["spanwise"]  # A saved project without the block: displayed off-state values change nothing
    shown = {**law.DEFAULTS, "enabled": False}
    untouched = flow.edited_project(saved, [shown["enabled"], shown["law"], None],
                                    [ident("enabled"), ident("law"), ident("rotor_wall_mach.tip.M_lower")])
    assert "spanwise" not in untouched["machine"]
    switched_on = flow.edited_project(saved, [True], [ident("enabled")])
    assert switched_on["machine"]["spanwise"] == law.DEFAULTS


def test_app_controls_and_panel_visibility():
    from turbo_moc.app import spanwise_view
    project = projects.default_project("axial")
    paths = set()

    def collect(component):
        identifier = getattr(component, "id", None)
        if isinstance(identifier, dict) and identifier.get("type") == "parameter":
            paths.add(identifier["path"])
        children = getattr(component, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if child is not None and not isinstance(child, str):
                collect(child)

    for component in spanwise_view.controls(project):
        collect(component)
    assert {"spanwise.enabled", "spanwise.law", "spanwise.anchor", "spanwise.sections"} <= paths
    assert not any("rotor_wall_mach" in path for path in paths)  # Stator only: no rotor overrides
    assert spanwise_view.controls(projects.default_project("linear")) == []
    project["machine"]["spanwise"]["enabled"] = False
    message = spanwise_view.panel(project, {})
    assert "off" in message[0].children
