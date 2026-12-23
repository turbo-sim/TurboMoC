"""Fluent stage start for liquid inlets (IMPROVEMENTS item 7): option resolution and the initialization calls."""

from types import SimpleNamespace

import pytest

from turbo_moc.fluent.stage.setup import LIQUID_START_MARGIN, liquid_inlet, resolve_start, start_from_rest

# stage_80: R245fa subcooled liquid, P0 1.93 MPa, flash ~978 kPa at T0
LIQUID = {"fluid_name": "R245fa", "inlet_property_pair": "PT_INPUTS", "inlet_property_1": 1.93e6,
          "inlet_property_2": 351.0}
VAPOUR = {"fluid_name": "Cyclopentane", "inlet_property_pair": "PQ_INPUTS", "inlet_property_1": 1.0e6,
          "inlet_property_2": 1.0}


def test_liquid_inlets_are_recognised():
    flash = liquid_inlet(LIQUID)
    assert flash is not None and 0.5e6 < flash < 1.93e6
    saturated = {**LIQUID, "inlet_property_pair": "PQ_INPUTS", "inlet_property_2": 0.0}
    assert liquid_inlet(saturated) == pytest.approx(1.93e6, rel=1e-6)
    assert liquid_inlet(VAPOUR) is None
    assert liquid_inlet({**LIQUID, "inlet_property_2": 420.0}) is None            # superheated vapour at 1.93 MPa
    assert liquid_inlet({"fluid_name": "CarbonDioxide", "inlet_property_pair": "PT_INPUTS",
                         "inlet_property_1": 13e6, "inlet_property_2": 303.15}) is None  # supercritical pressure


def test_start_resolution():
    default = resolve_start({}, LIQUID)
    assert default["pressure"] == pytest.approx(LIQUID_START_MARGIN * liquid_inlet(LIQUID))
    assert default["outlet_pressures"] == [] and default["reason"] == "liquid inlet"
    assert resolve_start({}, VAPOUR) is None                                       # hybrid, as before
    assert resolve_start({"start": False}, LIQUID) is None                         # explicit opt-out
    user = {"pressure": 1.0e6, "k": 6.0, "omega": 3.5e6}
    assert resolve_start({"start": user}, LIQUID) == user                          # the user's block wins


class _Value:
    def __init__(self, value):
        self.stored = value

    def __call__(self):
        return self.stored

    @property
    def value(self):
        return self

    @value.setter
    def value(self, new):
        self.stored = new


def _settings():
    total, back = _Value(1.93e6), _Value(4.0e5)
    inlet = {"in": SimpleNamespace(momentum=SimpleNamespace(gauge_total_pressure=SimpleNamespace(value=total)))}
    outlet = {"out": SimpleNamespace(momentum=SimpleNamespace(gauge_pressure=SimpleNamespace(value=back.stored)))}

    class Zones(dict):
        def get_object_names(self):
            return list(self)
    calls = []
    initialization = SimpleNamespace(defaults={}, standard_initialize=lambda: calls.append("standard"))
    settings = SimpleNamespace(
        setup=SimpleNamespace(boundary_conditions=SimpleNamespace(pressure_inlet=Zones(inlet),
                                                                  pressure_outlet=Zones(outlet))),
        solution=SimpleNamespace(initialization=initialization,
                                 run_calculation=SimpleNamespace(iterate=lambda iter_count: calls.append(iter_count))))
    outlet["out"].momentum.gauge_pressure = back
    return settings, calls


def test_standard_start_writes_the_defaults_explicitly():
    settings, calls = _settings()
    start_from_rest(settings, {"pressure": 1.0e6, "k": 6.0, "omega": 3.5e6, "outlet_pressures": []})
    defaults = settings.solution.initialization.defaults
    assert settings.solution.initialization.initialization_type == "standard"
    assert defaults["pressure"] == 1.0e6 and defaults["k"] == 6.0 and defaults["omega"] == 3.5e6
    assert all(defaults[name] == 0.0 for name in ("x-velocity", "y-velocity", "z-velocity"))
    assert calls == ["standard"]                                                   # no ramp iterations
    settings, _ = _settings()
    start_from_rest(settings, {})
    assert settings.solution.initialization.defaults["pressure"] == 1.93e6          # old behaviour: inlet P0
