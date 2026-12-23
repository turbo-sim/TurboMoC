"""JAX stage statistics (jax_rotor.stage) against the app's NumPy path (design_statistics.rotor_statistics)."""
from math import sqrt

import jax
import jaxprop as jxp
import pytest

from turbo_moc.app import design_statistics as statistics
from turbo_moc.core.coupling import derive_rotor_inlet_from_stator
from turbo_moc.jax_rotor.stage import StageModel

ROWS = {"work": "Specific work [kJ/kg]", "isentropic_drop": "Isentropic drop, total-to-static [kJ/kg]",
        "eta_ts": "Efficiency, total-to-static [-]", "reaction": "Degree of reaction [-]",
        "kinetic_fraction": "Exit kinetic energy fraction [-]", "velocity_ratio": "Velocity ratio U₁/c₀ [-]"}
SCALE = {"work": 1e3, "isentropic_drop": 1e3}
# (fluid, P00, T00, stator exit pressure, alpha, U, stator efficiency, rotor exit Mach / inlet Mach, radius ratio)
CASES = {"air_impulse": ("Air", 5e5, 450.0, 1.5e5, 70.0, 150.0, 0.95, 1.0, 1.0),
         "cyclopentane_reaction": ("Cyclopentane", 1.2e6, 520.0, 2.5e5, 72.0, 120.0, 0.97, 1.15, 1.05)}


def _reference(case, mach_outlet=None, beta_outlet=None, speed=None, monkeypatch=None):
    fluid_name, p00, t00, p1, alpha, u, efficiency, mach_ratio, radius_ratio = CASES[case]
    fluid = jxp.Fluid(fluid_name)
    total = statistics.state(fluid, jxp.PT_INPUTS, p00, t00)
    exit_state = statistics.state(fluid, jxp.PSmass_INPUTS, p1, total["s"])
    mach = sqrt(2 * (total["h"] - exit_state["h"])) / exit_state["a"]
    nozzle = {"fluid_name": fluid_name, "wall_final": {"p": [p1], "T": [exit_state["T"]], "rho": [exit_state["rho"]],
                                                       "M": [mach]}}
    speed = u if speed is None else speed
    triangle = derive_rotor_inlet_from_stator(nozzle, alpha, speed, efficiency)
    result = {"beta_inlet": triangle["beta_rel_deg"], "M_inlet": triangle["M_rel"],
              "beta_outlet": -triangle["beta_rel_deg"] if beta_outlet is None else beta_outlet,
              "M_outlet": triangle["M_rel"] * mach_ratio if mach_outlet is None else mach_outlet}
    config = {"rotor_design": {"blade_type": "vortex", "M_inlet": triangle["M_rel"],
                               "beta_inlet": triangle["beta_rel_deg"]},
              "rotor_source": {"triangle": triangle, "rotational_speed": {"rpm": 1000.0}}}
    monkeypatch.setattr(statistics, "rotor_radii", lambda config: (0.2, 0.2 * radius_ratio))
    stats = statistics.rotor_statistics({"machine": {"fluid_name": fluid_name}}, {"id": "rotor_1"}, config, result,
                                        {"total": total, "mass_flow": None})
    inlet = statistics.state(fluid, jxp.DmassT_INPUTS, triangle["rho_static"], triangle["T_static"])
    inputs = dict(h00=total["h"], s00=total["s"], inlet_h=inlet["h"], inlet_s=inlet["s"],
                  mach_inlet=triangle["M_rel"], mach_outlet=result["M_outlet"], beta_inlet=triangle["beta_rel_deg"],
                  beta_outlet=result["beta_outlet"], speed=speed, radius_ratio=radius_ratio)
    return dict(stats["stage"]), inputs


@pytest.fixture(scope="module")
def models():
    return {name: StageModel(CASES[name][0]) for name in CASES}


@pytest.mark.parametrize("case", CASES)
def test_values_equal_the_numpy_path(case, models, monkeypatch):
    stage, inputs = _reference(case, monkeypatch=monkeypatch)
    values = models[case].performance(**inputs)
    for key, row in ROWS.items():
        assert float(values[key]) / SCALE.get(key, 1.0) == pytest.approx(stage[row], rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_gradients_match_differences_of_the_numpy_path(case, models, monkeypatch):
    """d eta_ts / d (M_out, beta_out) by AD against central differences of rotor_statistics."""
    _, inputs = _reference(case, monkeypatch=monkeypatch)
    model = models[case]

    def eta(mach_outlet, beta_outlet):
        return model.performance(**{**inputs, "mach_outlet": mach_outlet, "beta_outlet": beta_outlet})["eta_ts"]

    grad = jax.grad(eta, argnums=(0, 1))(inputs["mach_outlet"], inputs["beta_outlet"])
    for index, (name, step) in enumerate((("mach_outlet", 1e-4), ("beta_outlet", 1e-3))):
        plus = {name: inputs[name] + step}
        minus = {name: inputs[name] - step}
        up = _reference(case, monkeypatch=monkeypatch, **plus)[0][ROWS["eta_ts"]]
        down = _reference(case, monkeypatch=monkeypatch, **minus)[0][ROWS["eta_ts"]]
        # jaxprop forms some EOS derivatives by finite differences (relative step 1e-4): d a / d h is good to ~1e-5
        # (cyclopentane d eta / d M_out: 9.9e-6 off), the beta derivative (no fluid derivative) to 1e-10
        assert float(grad[index]) == pytest.approx((up - down) / (2 * step), rel=5e-5)


def test_jit_and_inlet_state_derivative(models, monkeypatch):
    _, inputs = _reference("air_impulse", monkeypatch=monkeypatch)
    model = models["air_impulse"]
    work = jax.jit(lambda h: model.performance(**{**inputs, "inlet_h": h})["work"])
    assert float(work(inputs["inlet_h"])) == pytest.approx(float(model.performance(**inputs)["work"]), rel=1e-12)
    # d work / d h1 by AD against a central difference of the JAX path itself (no reference for this partial)
    slope = float(jax.grad(lambda h: model.performance(**{**inputs, "inlet_h": h})["work"])(inputs["inlet_h"]))
    step = 1.0
    fd = (float(work(inputs["inlet_h"] + step)) - float(work(inputs["inlet_h"] - step))) / (2 * step)
    assert slope == pytest.approx(fd, rel=5e-5)


def test_choked_mass_flux(models):
    """(rho V)* equals the NumPy value; its derivative in T00 matches central differences on a smooth (vapour) peak."""
    model = models["cyclopentane_reaction"]
    fluid = jxp.Fluid("Cyclopentane")

    def reference(t00):
        return statistics.choked_mass_flux(fluid, statistics.state(fluid, jxp.PT_INPUTS, 1.2e6, t00))

    def flux(t00):
        return model.choked_mass_flux(*model.total(1.2e6, t00))

    assert float(flux(520.0)) == pytest.approx(reference(520.0), rel=1e-10)
    assert model.choked_is_smooth(*map(float, model.total(1.2e6, 520.0)))
    step = 0.05
    slope = (reference(520.0 + step) - reference(520.0 - step)) / (2 * step)
    assert float(jax.grad(flux)(520.0)) == pytest.approx(slope, rel=1e-4)


@pytest.mark.parametrize("fluid_name, pressure, temperature", [("R245fa", 1.93e6, 351.0),         # flashing liquid
                                                                ("CarbonDioxide", 13e6, 303.15)])  # item 18 case
def test_kink_choked_inlets_are_flagged(fluid_name, pressure, temperature):
    """At a flashing kink the envelope-theorem derivative misses the moving saturation point: the flag says so."""
    model = StageModel(fluid_name)
    assert not model.choked_is_smooth(*map(float, model.total(pressure, temperature)))
