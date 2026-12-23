"""Stage statistics of the app (IMPROVEMENTS items 1-2, 2026-12-22).

1. The rotor inlet triangle uses the relative FLOW angle, not the blade (metal) angle that unique incidence shifts.
2. The total-to-static isentropic drop is taken from the stage inlet, h00 - h(p2, s00), not at the lossy rotor
   inlet entropy.
"""
from math import cos, radians, sin, sqrt

import jaxprop as jxp
import pytest

from turbo_moc.app import design_statistics as statistics
from turbo_moc.core.coupling import derive_rotor_inlet_from_stator

FLUID = "Air"
P00, T00, P1, ALPHA, U = 5e5, 450.0, 1.5e5, 70.0, 150.0


def _stage(efficiency, incidence, monkeypatch):
    """Coupled impulse stage: stator exit at P1 on the inlet isentrope, rotor M_out = M_in, beta_out = -beta_in."""
    fluid = jxp.Fluid(FLUID)
    total = statistics.state(fluid, jxp.PT_INPUTS, P00, T00)
    exit_state = statistics.state(fluid, jxp.PSmass_INPUTS, P1, total["s"])
    mach = sqrt(2 * (total["h"] - exit_state["h"])) / exit_state["a"]
    nozzle = {"fluid_name": FLUID, "wall_final": {"p": [P1], "T": [exit_state["T"]], "rho": [exit_state["rho"]],
                                                  "M": [mach]}}
    triangle = derive_rotor_inlet_from_stator(nozzle, ALPHA, U, efficiency)
    config = {"rotor_design": {"blade_type": "vortex", "incidence": incidence, "M_inlet": triangle["M_rel"],
                               "beta_inlet": triangle["beta_rel_deg"]},
              "rotor_source": {"triangle": triangle, "rotational_speed": {"rpm": 1000.0}}}
    result = {"beta_inlet": triangle["beta_rel_deg"] - incidence,  # the blade angle, as vortex_parameters builds it
              "beta_outlet": -triangle["beta_rel_deg"], "M_inlet": triangle["M_rel"],
              "M_outlet": triangle["M_rel"]}
    monkeypatch.setattr(statistics, "rotor_radii", lambda config: (0.2, 0.2))  # axial: U1 = U2
    project = {"machine": {"fluid_name": FLUID}}
    stats = statistics.rotor_statistics(project, {"id": "rotor_1"}, config, result,
                                        {"total": total, "mass_flow": None})
    return stats, triangle, total, fluid


@pytest.mark.parametrize("incidence", [0.0, 3.0])
def test_euler_work_uses_the_stator_exit_triangle(incidence, monkeypatch):
    stats, triangle, _, _ = _stage(1.0, incidence, monkeypatch)
    beta = radians(triangle["beta_rel_deg"])
    vt1 = triangle["V_abs"] * sin(radians(ALPHA))                 # absolute swirl at the stator exit
    vt2 = -triangle["W_rel"] * sin(beta) + U                       # impulse: W2 = W1 mirrored
    expected = U * (vt1 - vt2)
    performance = dict(stats["performance"])
    assert performance["Specific work, Euler [kJ/kg]"] * 1e3 == pytest.approx(expected, rel=1e-10)
    assert performance["Relative inlet flow angle [deg]"] == pytest.approx(triangle["beta_rel_deg"], abs=1e-12)
    assert performance["Incidence, flow − metal [deg]"] == pytest.approx(incidence, abs=1e-12)
    # The meridional velocity of the inlet triangle is the stator exit one, whatever the blade angle
    inlet = next(item for item in stats["stations"] if item["station"] == "Rotor inlet (1)"
                 and item["frame"] == "relative")
    assert inlet["meridional"] == pytest.approx(triangle["V_abs"] * cos(radians(ALPHA)), rel=1e-10)


def test_lossless_stage_closes(monkeypatch):
    stats, _, _, _ = _stage(1.0, 2.0, monkeypatch)
    stage = dict(stats["stage"])
    eta, kinetic = stage["Efficiency, total-to-static [-]"], stage["Exit kinetic energy fraction [-]"]
    assert eta + kinetic == pytest.approx(1.0, abs=1e-6)


def test_drop_is_taken_from_the_stage_inlet(monkeypatch):
    stats, _, total, fluid = _stage(0.95, 0.0, monkeypatch)
    stage = dict(stats["stage"])
    exit_static = next(item for item in stats["stations"] if item["station"] == "Rotor exit (2)")
    ideal = statistics.state(fluid, jxp.PSmass_INPUTS, exit_static["p"], total["s"])
    assert stage["Isentropic drop, total-to-static [kJ/kg]"] * 1e3 == pytest.approx(total["h"] - ideal["h"], rel=1e-10)
    # The stator loss is what the work and the exit kinetic energy leave of the drop: positive, a few percent
    loss = 1 - stage["Efficiency, total-to-static [-]"] - stage["Exit kinetic energy fraction [-]"]
    assert 0.0 < loss < 0.1
    assert loss == pytest.approx((exit_static["h"] - ideal["h"]) / (total["h"] - ideal["h"]), rel=1e-6)


def test_choked_mass_flux_matches_the_ideal_gas_value():
    # Air at 5 bar, 450 K behaves as an ideal gas: (rho a)* = rho0 a0 (2 / (g + 1))^((g + 1) / (2 (g - 1)))
    fluid = jxp.Fluid(FLUID)
    total = statistics.state(fluid, jxp.PT_INPUTS, P00, T00)
    gamma = 1.4
    ideal = total["rho"] * total["a"] * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
    assert statistics.choked_mass_flux(fluid, total) == pytest.approx(ideal, rel=5e-3)


def test_mass_flow_follows_the_throat_of_the_placed_blade(small_design):
    import numpy as np
    from turbo_moc.geometry.stator_blade import parametrize_stator
    from turbo_moc.geometry.throat import cascade_throat
    nozzle, config = small_design
    wall = nozzle["wall_final"]
    inputs = {k: v for k, v in config["blade_geometry"].items() if k not in ("control_point_offsets",)}
    inputs.update(n_cp=30, num_baseline_points=400, num_curve_points=400)
    fluid = jxp.Fluid(FLUID)
    total = statistics.state(fluid, jxp.PT_INPUTS, P00, T00)
    channel = {"blade_height": 10.0, "num_blades": 31}
    base = parametrize_stator(wall["x"], wall["y"], **inputs)
    flow, width = statistics.throat_mass_flow(fluid, total, base, channel)
    assert width == pytest.approx(cascade_throat(base)["width"], rel=1e-12)
    assert flow == pytest.approx(statistics.choked_mass_flux(fluid, total) * width * 1e-3 * 10e-3 * 31, rel=1e-12)
    # Narrow the throat by moving the throat region of the blade: the mass flow follows the measured width
    point = cascade_throat(base)["point"]
    control = np.asarray(base["control_points"])
    nearest = int(np.argmin(np.linalg.norm(control - point, axis=1)))
    edited = parametrize_stator(wall["x"], wall["y"], **inputs, control_point_offsets={nearest: 0.002})
    flow_edited, width_edited = statistics.throat_mass_flow(fluid, total, edited, channel)
    assert width_edited != pytest.approx(width, rel=1e-6)
    assert flow_edited / flow == pytest.approx(width_edited / width, rel=1e-9)


def test_edited_blade_at_fixed_count_warns_with_the_restoring_chord(small_design):
    """Item 5: an edit that changes the blade's own pitch-to-chord ratio, packed at a fixed chord and blade count,
    is placed away from its natural pitch. The workflow warns and names the chords that restore it."""
    import warnings

    import numpy as np
    from turbo_moc.app import blade_counts
    from turbo_moc.geometry.stator_blade import editable_control_points, parametrize_stator
    nozzle, config = small_design
    wall = nozzle["wall_final"]
    inputs = {k: v for k, v in config["blade_geometry"].items() if k not in ("control_point_offsets",)}
    base = parametrize_stator(wall["x"], wall["y"], **inputs)
    natural = blade_counts.sizing(config, blade_counts.native_passage(config, nozzle, template=base))
    # Size the row at exactly the natural pitch of the plain blade: no warning
    channel = config["meridional_channel"]
    channel["num_blades"] = int(round(natural["natural_num_blades"]))
    factor = natural["natural_num_blades"] / channel["num_blades"]
    channel["hub_chord"] *= factor
    channel["tip_chord"] *= factor
    plain = blade_counts.sizing(config, blade_counts.native_passage(config, nozzle, template=base))
    with warnings.catch_warnings():
        warnings.simplefilter("error", blade_counts.NaturalPitchWarning)
        assert abs(blade_counts.check_pitch("stator_1", config, plain)["deviation"]) < 1e-9
    # Stretch the blade axially at its leading-edge end: same MoC pitch, longer chord
    control = np.asarray(base["control_points"])
    index = max(editable_control_points(base), key=lambda i: control[i, 1])
    edited = parametrize_stator(wall["x"], wall["y"], **inputs, control_point_displacements={index: [0.0, 0.15]})
    assert np.ptp(np.asarray(edited["blade_curve"]["y"])) > 1.01 * np.ptp(np.asarray(base["blade_curve"]["y"]))
    sized = blade_counts.sizing(config, blade_counts.native_passage(config, nozzle, template=edited))
    with pytest.warns(blade_counts.NaturalPitchWarning, match="restore"):
        result = blade_counts.check_pitch("stator_1", config, sized)
    assert result["deviation"] > 0.01  # longer native chord, lower natural pitch: the placed pitch is above it
    # The suggested chords put the edited blade back at its natural pitch
    for name, value in result["restoring_chords"].items():
        channel[name] = value
    restored = blade_counts.sizing(config, blade_counts.native_passage(config, nozzle, template=edited))
    assert blade_counts.pitch_deviation(config, restored)["deviation"] == pytest.approx(0.0, abs=1e-9)
