"""Unique incidence in the app (IMPROVEMENTS item 19, 2026-12-22).

The paper's model (TurboExpo 2027, Figure 6) is ported to ``core.unique_incidence``; the rotor job applies it only
when the user selects ``incidence_model: unique`` (default: manual incidence).
"""
import warnings
from math import cos, radians, tan

import pytest

from turbo_moc.core import unique_incidence as ui

# DOE case stage_k70u30_l125_u1940_R20_gc_vortex_mixing (150 C, x0 0.05 cyclopentane, alpha 70, U/c 0.30): the DOE
# (TurboExpo2027/doe/make_doe.py) designed it at incidence 3.8947 deg; the stored blade has metal angle 57.9733 deg
K70U30 = dict(fluid_name="Cyclopentane", P0_rel=184042.97586734017, T0_rel=341.81061224351004,
              Q0_rel=0.4766861257807656, M=1.581891880379219, metal=57.973301209812824, incidence=3.8947)


def test_port_reproduces_the_doe_incidence():
    from turbo_moc.core.rotor_starting import relative_isentrope
    case = K70U30
    curve = ui.isentrope_curve(relative_isentrope(case["fluid_name"], case["P0_rel"], case["T0_rel"], case["Q0_rel"]))
    beta = case["metal"] + case["incidence"]  # The design (triangle) inflow angle
    result = ui.design_incidence(curve, case["M"], beta, 0.5 * 0.032, ratio=ui.LE_ELLIPSE_RATIO)
    assert result["incidence"] == pytest.approx(case["incidence"], abs=5e-3)
    assert result["beta_metal"] == pytest.approx(case["metal"], abs=5e-3)
    assert result["beta_inflow"] == pytest.approx(beta, abs=5e-3)  # The blade at beta - i imposes beta
    assert case["M"] * cos(radians(beta)) < 1.0


def test_perfect_gas_inflow_angle_follows_the_metal_angle():
    # A thicker LE blocks more of the entrance: the imposed inflow angle rises with the LE thickness
    curve = ui.perfect(1.4)
    thin, thick = (ui.solve(curve, 1.4, 55.0, r_s)["beta"] for r_s in (0.01, 0.03))
    assert 55.0 < thin < thick < 70.0


def _rotor(beta):
    return {"fluid_name": "Air", "P0_rel": 2e5, "T0_rel": 400.0, "Q0_rel": float("nan"), "beta_inlet": beta}


def test_supersonic_axial_inflow_warns_and_keeps_zero_incidence():
    calls = []

    def build(incidence):
        calls.append(incidence)
        return _rotor(30.0 - incidence)
    with pytest.warns(ui.UniqueIncidenceWarning, match="axial Mach"):
        rotor, info = ui.solve_blade_incidence(build, 1.5, 30.0)  # M cos(30) = 1.30
    assert calls == [0.0] and info["applied"] is False and rotor["beta_inlet"] == 30.0


@pytest.fixture(scope="module")
def air_curve():
    from turbo_moc.core.rotor_starting import relative_isentrope
    return ui.isentrope_curve(relative_isentrope("Air", 2e5, 400.0, float("nan")))


def test_round_leading_edge_gives_an_inflow_floor(air_curve):
    """Below the plateau edge the characteristic starts on the LE circle: the imposed angle stops depending on the
    metal angle (item 19 follow-up, 2026-12-24: why TurboExpo Cases 2-3 rotors have no unique incidence)."""
    floor = ui.inflow_floor(air_curve, 1.45, 55.0, 0.025)
    deep = [ui.solve(air_curve, 1.45, metal, 0.025)["beta"] for metal in (35.0, 42.0, 50.0)]
    assert deep == pytest.approx([floor["floor_beta"]] * 3, abs=1e-3)  # Interpolation noise ~2e-5 deg
    assert ui.solve(air_curve, 1.45, floor["floor_metal"] - 0.2, 0.025)["phiE"] > 0
    above = ui.solve(air_curve, 1.45, floor["floor_metal"] + 0.5, 0.025)
    assert above["phiE"] == 0.0 and above["beta"] > floor["floor_beta"] + 0.05
    assert floor["floor_incidence"] == pytest.approx(55.0 - floor["floor_metal"], abs=1e-12)
    assert floor["floor_mismatch"] == pytest.approx(floor["floor_beta"] - 55.0, abs=1e-12)
    assert floor["floor_plateau"] is True


def test_elliptic_leading_edge_floor_is_the_minimum(air_curve):
    """On the paper's 3.2 ellipse the imposed angle has a shallow minimum instead of a plateau."""
    floor = ui.inflow_floor(air_curve, 1.45, 55.0, 0.025, ratio=ui.LE_ELLIPSE_RATIO)
    assert floor["floor_plateau"] is False
    at = ui.solve(air_curve, 1.45, floor["floor_metal"], 0.025, ratio=ui.LE_ELLIPSE_RATIO)["beta"]
    assert at == pytest.approx(floor["floor_beta"], abs=2e-3)
    for side in (-2.0, 2.0):
        assert ui.solve(air_curve, 1.45, floor["floor_metal"] + side, 0.025,
                        ratio=ui.LE_ELLIPSE_RATIO)["beta"] > floor["floor_beta"]


def _plate_rotor(beta, le_radius=0.025):
    return dict(_rotor(beta), pitch=1.0, blade={"le_radius": le_radius})


@pytest.mark.parametrize("offset", [-2.0, 0.5])
def test_design_inflow_below_the_floor_builds_the_floor_blade(air_curve, offset):
    """Below the floor no metal angle imposes the design inflow: the blade is built at the floor incidence, the
    closest match (Andrea, 2026-12-25), with a warning."""
    floor = ui.inflow_floor(air_curve, 1.45, 55.0, 0.025)
    beta, calls = floor["floor_beta"] + offset, []

    def build(incidence):
        calls.append(incidence)
        return _plate_rotor(beta - incidence)
    if offset < 0:
        with pytest.warns(ui.UniqueIncidenceWarning, match="built at the floor incidence"):
            rotor, info = ui.solve_blade_incidence(build, 1.45, beta)
        assert info["applied"] is False and info["at_floor"] is True and info["outside_bracket"] is True
        assert info["floor_beta"] == pytest.approx(floor["floor_beta"], abs=1e-3)
        assert info["floor_mismatch"] == pytest.approx(-offset, abs=1e-3)
        assert "lowest inflow angle" in info["reason"]
        # The plateau edge, as found from a design at 55 deg (r_s is fixed here; another scan grid)
        assert info["beta_metal"] == pytest.approx(floor["floor_metal"], abs=0.02)
        assert rotor["beta_inlet"] == pytest.approx(info["beta_metal"], abs=1e-12) and calls[-1] == info["incidence"]
        assert info["beta_inflow"] == pytest.approx(floor["floor_beta"], abs=1e-3)
        assert info["phi_E"] == pytest.approx(0.0, abs=0.05) and info["M_E"] > 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ui.UniqueIncidenceWarning)
            rotor, info = ui.solve_blade_incidence(build, 1.45, beta)
        assert info["applied"] is True and info["outside_bracket"] is False
        assert info["beta_inflow"] == pytest.approx(beta, abs=5e-3)
        assert rotor["beta_inlet"] == pytest.approx(beta - info["incidence"], abs=1e-12)


def _project():
    from turbo_moc.configuration import project as model
    return model.set_design_mode(model.default_project("axial"), "stator_rotor")


def _rotor_design(project):
    return next(row for row in project["rows"] if row["role"] == "rotor")["geometry"]["rotor_design"]


def test_incidence_model_is_opt_in_and_validated():
    from turbo_moc.configuration import project as model
    project = _project()
    assert "incidence_model" not in _rotor_design(model.validate_project(model.normalize_project(project)))
    _rotor_design(project)["incidence"] = "unique"  # YAML shorthand
    design = _rotor_design(model.validate_project(model.normalize_project(project)))
    assert design["incidence_model"] == "unique" and design["incidence"] == 0.0
    _rotor_design(project).update(incidence=1.5, incidence_model="manual")  # The default is stored as absent
    design = _rotor_design(model.validate_project(model.normalize_project(project)))
    assert "incidence_model" not in design and design["incidence"] == 1.5
    _rotor_design(project)["incidence_model"] = "starken"
    with pytest.raises(ValueError, match="incidence_model"):
        model.validate_project(model.normalize_project(project))
    _rotor_design(project).update(incidence_model="unique", blade_type="impulse_thin_arc", impulse_thickness=0.1)
    with pytest.raises(ValueError, match="vortex blade"):
        model.validate_project(model.normalize_project(project))


def test_vortex_parameters_drop_the_model_choice():
    from turbo_moc.configuration.rotor import vortex_parameters
    inputs = vortex_parameters({"beta_inlet": 60.0, "incidence": 2.0, "incidence_model": "unique"})
    assert inputs == {"beta_inlet": 58.0}


def test_statistics_use_the_incidence_the_rotor_job_built_with(monkeypatch):
    """Under unique incidence the configured incidence stays 0: the flow angle is the metal angle + the solved one."""
    from turbo_moc.app import design_statistics as statistics
    monkeypatch.setattr(statistics, "rotor_radii", lambda config: (0.2, 0.2))
    config = {"rotor_design": {"blade_type": "vortex", "incidence": 0.0, "incidence_model": "unique",
                               "M_inlet": 1.5, "beta_inlet": 60.0},
              "inlet_coupling": {"rotational_speed": {"type": "actual", "value": 3000.0}}}
    result = {"beta_inlet": 56.5, "beta_outlet": -56.5, "M_inlet": 1.5, "M_outlet": 1.5, "incidence": 3.5,
              "P0_rel": 5e5, "T0_rel": 450.0, "Q0_rel": float("nan"),
              "unique_incidence": {"applied": True, "M_E": 1.6}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stats = statistics.rotor_statistics({"machine": {"fluid_name": "Air"}}, {"id": "rotor_1"}, config, result)
    performance = dict(stats["performance"])
    assert performance["Relative inlet flow angle [deg]"] == pytest.approx(60.0, abs=1e-12)
    assert performance["Incidence, flow − metal [deg]"] == pytest.approx(3.5, abs=1e-12)
    assert performance["Unique incidence: Mach on the limiting characteristic [-]"] == 1.6
    inlet = next(item for item in stats["stations"] if item["station"] == "Rotor inlet (1)")
    assert inlet["tangential"] / inlet["meridional"] == pytest.approx(tan(radians(60.0)), rel=1e-10)


def test_statistics_show_the_inflow_floor_when_unique_incidence_fails(monkeypatch):
    from turbo_moc.app import design_statistics as statistics
    monkeypatch.setattr(statistics, "rotor_radii", lambda config: (0.2, 0.2))
    config = {"rotor_design": {"blade_type": "vortex", "incidence": 0.0, "incidence_model": "unique",
                               "M_inlet": 1.5, "beta_inlet": 60.0},
              "inlet_coupling": {"rotational_speed": {"type": "actual", "value": 3000.0}}}
    result = {"beta_inlet": 60.0, "beta_outlet": -56.5, "M_inlet": 1.5, "M_outlet": 1.5, "incidence": 0.0,
              "P0_rel": 5e5, "T0_rel": 450.0, "Q0_rel": float("nan"),
              "unique_incidence": {"applied": False, "floor_beta": 62.4, "warnings": ["No unique incidence ..."]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stats = statistics.rotor_statistics({"machine": {"fluid_name": "Air"}}, {"id": "rotor_1"}, config, result)
    performance = dict(stats["performance"])
    assert performance["Unique incidence: lowest imposed inflow angle [deg]"] == 62.4
    assert "Unique incidence: Mach on the limiting characteristic [-]" not in performance


@pytest.fixture(scope="module")
def air_rotor():
    from turbo_moc.core.vortex_blade import design_rotor_vortex_blade
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rotor = design_rotor_vortex_blade(fluid_name="Air", P0_rel=3e5, T0_rel=400.0, M_inlet=1.6, M_outlet=1.6,
                                          M_lower=1.2, M_upper=2.0, beta_inlet=55.0, le_te_ratio=25.0,
                                          le_ellipse_ratio=3.2)
    rotor.update(P0_rel=3e5, T0_rel=400.0, Q0_rel=float("nan"))
    return rotor


def test_starting_panel_shows_the_kantrowitz_check(air_rotor):
    from turbo_moc.app import design_statistics as statistics
    from turbo_moc.core.rotor_starting import starting_check
    starting = statistics.starting_statistics(air_rotor)
    check = starting_check(air_rotor)
    rows = dict(starting["rows"])
    assert rows["Starting margin, throat / Kantrowitz [-]"] == pytest.approx(check["margin"], rel=1e-12)
    assert rows["Throat ratio, geometric [-]"] == pytest.approx(check["throat_ratio"], rel=1e-12)
    expected = ("starts" if check["margin"] >= statistics.STARTING_BAND
                else "marginal" if check["margin"] >= 1 else "unstarted")
    assert starting["status"] == expected
    machs, curves = starting["curves"]
    assert machs[0] < 1.6 < machs[-1]
    assert (curves[:, 1] > curves[:, 0]).all()  # The Kantrowitz (starting) ratio lies above the isentropic one
    figure = statistics.starting_figure(starting)
    names = [trace.name for trace in figure.data]
    assert names == ["Kantrowitz (starting)", "+5 % margin", "Isentropic (started)", "Design"]
    assert figure.data[-1].x[0] == pytest.approx(1.6) and figure.data[-1].y[0] == pytest.approx(check["throat_ratio"])


def test_kantrowitz_takes_the_weak_shock_on_a_wet_inlet():
    """Wet cyclopentane (quality 0.09) has spurious momentum roots near the liquid density at small v2; the
    starting chart dipped to 0.55 at M 1.06 (2026-12-23). The weak shock is the root closest to v1."""
    from turbo_moc.core import rotor_starting as rs
    iso = rs.relative_isentrope("Cyclopentane", 175526.186, 340.17242, 0.0927349, "HEOS")
    ratios = [rs.kantrowitz_ratio(iso, m) for m in (1.04, 1.06, 1.08)]
    assert ratios[0] > ratios[1] > ratios[2] > 0.95
