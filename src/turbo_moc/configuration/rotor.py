"""Inputs for the vortex rotor provider and its relative-frame inlet state.

Numerical rotor construction remains in ``rotor.vortex_blade``. This module
owns only configuration, including migration of the earlier planning rows.
"""
from copy import deepcopy

import numpy as np

from turbo_moc.configuration.row import SMOOTH_FIELDS, validate_mesh_configuration
from turbo_moc.configuration.fluid_inputs import INLET_FIELDS, validate_inlet_inputs
from turbo_moc.configuration.flow_domain import DEFAULTS as FLOW_DOMAIN_DEFAULTS, normalize as normalize_domain, to_flat


ROTOR_DEFAULTS = {
    "fluid_name": "Novec649", "P0_rel": 5e5, "T0_rel": 400.0,
    "M_inlet": 1.5, "M_outlet": 1.5, "M_lower": 1.05, "M_upper": 2.0,
    "beta_inlet": 65.0, "num_points": 60, "le_te_ratio": 25.0,
    "outlet_condition": "mach", "p_back": 1e5, "incidence": 0.0,
}
# Optional edge closure and boundary-layer correction settings passed through to design_rotor_vortex_blade.
ROTOR_OPTIONAL = {"le_ellipse_ratio", "te_ellipse_ratio", "te_thickness_ratio", "le_wedge_half_angle", "le_round_tip", "boundary_layer",
                  "blade_type", "impulse_thickness", "section_profiles",  # section_profiles: 3D section-wise blades (meshing.section_morph)
                  "reaction", "constant_passage",
                  "flare",  # Span-flared outlet transition (core.vortex_blade_flared): the channel's {ratio, end[, start]}
                  "degree_of_reaction",  # Target for outlet_condition "reaction" (coupled inlet only)
                  "incidence_model"}  # "manual" (default: the number in incidence) or "unique" (IMPROVEMENTS item 19)
INCIDENCE_MODELS = ("manual", "unique")
# blade_type "impulse_constant_passage" swaps the vortex geometry for the matched Baines baseline (core.impulse_blade).
BLADE_TYPES = ("vortex", "impulse_constant_passage", "impulse_thin_arc", "vortex_straight_transition", "vortex_arc_transition")  # last: vortex arcs, no MoC transitions (core.impulse_blade)
# Geometry-only blades (core.reaction_blade): built from geometric inputs alone, no vortex solve or supersonic inlet.
GEOMETRIC_BLADE_TYPES = ("reaction", "constant_passage")
BLADE_TYPES = BLADE_TYPES + GEOMETRIC_BLADE_TYPES


def is_geometric(design):
    return isinstance(design, dict) and design.get("blade_type", "vortex") in GEOMETRIC_BLADE_TYPES


def with_geometric_defaults(design):
    """Add the selected geometry-only blade's parameter group, keeping saved values (vortex rows unchanged)."""
    if is_geometric(design):
        from turbo_moc.core.reaction_blade import GEOMETRIC_BLADE_TYPES as defaults
        kind = design["blade_type"]
        design[kind] = {**defaults[kind], **(design.get(kind) or {})}
    return design
ROTOR_OUTLET_CONDITIONS = ("mach", "pressure", "reaction")
SPEED_TYPES = {"actual": "Actual speed [rpm]", "blade_velocity_ratio": "Blade velocity ratio U/c₀ [-]",
               "specific": "Specific speed [-]"}
COUPLING_DEFAULTS = {"mode": "manual", "rotational_speed": {"type": "actual", "value": 20716.71}}


def default_axial_interspace_mm(meridional_channel):
    """Initial clearance: 10% of the rotor's midspan axial chord.

    Linear chord variation makes the midspan chord the mean of the hub and
    tip values. This is an initial length, not a constraint: saved gaps remain
    unchanged when the user subsequently edits the rotor dimensions.
    """
    midspan_chord = 0.5 * (meridional_channel["hub_chord"] + meridional_channel["tip_chord"])
    return 0.1 * midspan_chord


def normalize_rotor_geometry(geometry):
    """Upgrade a placeholder without replacing saved dimensions or mesh inputs."""
    result = deepcopy(geometry)
    # "conventional" was a selector on planning-only rows, never a rotor solver.
    # Only migrate it when no implemented rotor inputs were present.
    planning = "rotor_design" not in result
    if planning and result.get("parametrization_type", "conventional") == "conventional":
        result["parametrization_type"] = "vortex"
    result.setdefault("parametrization_type", "vortex")
    result["flow_domain"] = normalize_domain(result.get("flow_domain", {}), defaults=FLOW_DOMAIN_DEFAULTS)
    for name, defaults in (("rotor_design", ROTOR_DEFAULTS),
                           ("inlet_coupling", COUPLING_DEFAULTS)):
        values = result.setdefault(name, {})
        if isinstance(values, dict):
            if name == "inlet_coupling" and "rpm" in values:
                if "rotational_speed" in values:
                    raise ValueError("Specify rotational_speed or legacy rpm, not both.")
                values["rotational_speed"] = {"type": "actual", "value": values.pop("rpm")}
            for key, value in defaults.items():
                if name == "rotor_design" and key in ("P0_rel", "T0_rel") and any(
                        field in values for field in INLET_FIELDS):
                    continue
                values.setdefault(key, deepcopy(value))
    design = result.get("rotor_design")
    if isinstance(design, dict) and design.get("incidence") == "unique":  # YAML shorthand for the model choice
        design["incidence_model"], design["incidence"] = "unique", 0.0
    if isinstance(design, dict) and design.get("incidence_model") == "manual":  # The default, stored as absent
        design.pop("incidence_model")
    with_geometric_defaults(design)
    meridional_channel = result.get("meridional_channel", {})
    if isinstance(meridional_channel, dict) and meridional_channel.get("type") == "axial":
        if "axial_interspace_mm" not in result:
            result["axial_interspace_mm"] = default_axial_interspace_mm(meridional_channel)
    return result


def _finite(value, name, *, minimum=None, strict=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value)):
        raise ValueError(f"{name} must be a finite number.")
    if minimum is not None and (value <= minimum if strict else value < minimum):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {minimum}.")


def inlet_radius_mm(config):
    """Representative blade-speed radius: midspan at the rotor leading edge.

    Linear cascades have no physical radius and can only use a manual inlet.
    The axial gap changes row placement, never this radius.
    """
    meridional_channel = config["meridional_channel"]
    if meridional_channel["type"] == "linear":
        return None
    if meridional_channel["type"] == "radial":
        return float(meridional_channel["inlet_radius"])
    return float(meridional_channel["hub_radius"] + meridional_channel["blade_height"] / 2)


def validate_rotor_configuration(config):
    """Validate a row without solving thermodynamics or requiring an upstream job.

    A saved coupled rotor may temporarily have no active stator (for example
    after switching design mode). Dependency readiness is checked at execution.
    """
    from turbo_moc.geometry.meridional_channel import validate_machine
    from turbo_moc.geometry.passage_2d import validate_domain_shift, validate_flow_domain_settings

    required = {"parametrization_type", "meridional_channel", "rotor_design",
                "inlet_coupling", "flow_domain", "mesh", "workflow"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"Rotor configuration requires {sorted(required)}.")
    if config["parametrization_type"] != "vortex":
        raise ValueError("Rotor parametrization_type must be vortex.")
    validate_machine(config["meridional_channel"])
    design = config["rotor_design"]
    paired_fields = (set(ROTOR_DEFAULTS) - {"P0_rel", "T0_rel"}) | set(INLET_FIELDS)
    if not isinstance(design, dict) or set(design) - ROTOR_OPTIONAL not in (set(ROTOR_DEFAULTS), paired_fields):
        raise ValueError(f"rotor_design requires {tuple(ROTOR_DEFAULTS)}.")
    if not isinstance(design["fluid_name"], str) or not design["fluid_name"].strip():
        raise ValueError("rotor_design.fluid_name must be a non-empty fluid name.")
    validate_inlet_inputs(design)
    for name in ("P0_rel", "T0_rel", "le_te_ratio"):
        if name not in design:
            continue
        _finite(design[name], f"rotor_design.{name}", minimum=0, strict=True)
    # Vortex blades are supersonic. Geometric blades use the Mach numbers only for the ideal statistics: any
    # positive value (M_lower/M_upper are not used by them).
    geometric = is_geometric(design)
    for name in ("M_inlet", "M_outlet", "M_lower", "M_upper"):
        _finite(design[name], f"rotor_design.{name}", minimum=0 if geometric else 1, strict=True)
    _finite(design["beta_inlet"], "rotor_design.beta_inlet")
    if design.get("blade_type", "vortex") not in BLADE_TYPES:
        raise ValueError(f"rotor_design.blade_type must be one of {BLADE_TYPES}.")
    if is_geometric(design):
        from turbo_moc.core import reaction_blade
        kind = design["blade_type"]
        values = design.get(kind)
        if not isinstance(values, dict) or set(values) != set(reaction_blade.GEOMETRIC_BLADE_TYPES[kind]):
            raise ValueError(f"rotor_design.{kind} requires {tuple(reaction_blade.GEOMETRIC_BLADE_TYPES[kind])}.")
        {"reaction": reaction_blade.validate_reaction,
         "constant_passage": reaction_blade.validate_constant_passage}[kind](values)
    if design["outlet_condition"] not in ROTOR_OUTLET_CONDITIONS:
        raise ValueError("rotor_design.outlet_condition must be mach, pressure or reaction.")
    if design["outlet_condition"] == "reaction":
        _finite(design.get("degree_of_reaction", 0.5), "rotor_design.degree_of_reaction", minimum=0)
        if not 0 <= design.get("degree_of_reaction", 0.5) < 1:
            raise ValueError("rotor_design.degree_of_reaction must be in [0, 1).")
    _finite(design["p_back"], "rotor_design.p_back", minimum=0, strict=True)
    if abs(design["beta_inlet"]) >= 90:
        raise ValueError("rotor_design.beta_inlet must be strictly between -90 and 90 degrees.")
    model = design.get("incidence_model", "manual")
    if model not in INCIDENCE_MODELS:
        raise ValueError(f"rotor_design.incidence_model must be one of {INCIDENCE_MODELS}.")
    if model == "unique" and (geometric or design.get("blade_type", "vortex") != "vortex"):
        raise ValueError("rotor_design.incidence_model unique needs a vortex blade (blade_type vortex).")
    _finite(design["incidence"], "rotor_design.incidence")
    if abs(design["incidence"]) >= 30:
        raise ValueError("rotor_design.incidence must be strictly between -30 and 30 degrees.")
    if type(design["num_points"]) is not int or design["num_points"] < 10:
        raise ValueError("rotor_design.num_points must be an integer >= 10.")
    coupling = config["inlet_coupling"]
    if not isinstance(coupling, dict) or set(coupling) - {"stator_efficiency"} != set(COUPLING_DEFAULTS):
        raise ValueError("inlet_coupling requires mode and rotational_speed (optional stator_efficiency).")
    if "stator_efficiency" in coupling:
        _finite(coupling["stator_efficiency"], "inlet_coupling.stator_efficiency", minimum=0, strict=True)
        if coupling["stator_efficiency"] > 1:
            raise ValueError("inlet_coupling.stator_efficiency must not exceed 1.")
    if coupling["mode"] not in ("manual", "stator_exit"):
        raise ValueError("inlet_coupling.mode must be manual or stator_exit.")
    speed = coupling["rotational_speed"]
    if not isinstance(speed, dict) or set(speed) != {"type", "value"}:
        raise ValueError("inlet_coupling.rotational_speed requires type and value.")
    if speed["type"] not in SPEED_TYPES:
        raise ValueError(f"rotational_speed.type must be one of {tuple(SPEED_TYPES)}.")
    # Signed speed represents reversing the rotor's rotation direction.
    _finite(speed["value"], "rotational_speed.value")
    domain = config["flow_domain"]
    if not isinstance(domain, dict) or set(domain) != set(FLOW_DOMAIN_DEFAULTS):
        raise ValueError(f"flow_domain requires {tuple(FLOW_DOMAIN_DEFAULTS)}.")
    domain = to_flat(domain)
    validate_flow_domain_settings({name: domain[name] for name in SMOOTH_FIELDS})
    validate_domain_shift(domain["domain_shift_mode"], domain["domain_shift"])
    for name in ("inlet_chords", "outlet_chords"):
        _finite(domain[name], f"flow_domain.{name}", minimum=0, strict=True)
    validate_mesh_configuration(config["mesh"])
    return config


def vortex_parameters(inputs):
    """Resolve the rotor exit target to the relative exit Mach number of the vortex solver.

    ``incidence`` is the angle by which the cascade's accepted inflow exceeds its
    suction-side inlet line (unique incidence, positive towards the tangential
    direction): the blade is built at ``beta_inlet - incidence`` so that the flow
    arriving at ``beta_inlet`` is the one this blade swallows.
    """
    result = deepcopy(inputs)
    result.pop("incidence_model", None)  # Resolved by the rotor job (core.unique_incidence.solve_blade_incidence)
    result["beta_inlet"] = result["beta_inlet"] - result.pop("incidence", 0.0)
    condition = result.pop("outlet_condition", "mach")
    back_pressure = result.pop("p_back", None)
    result.pop("degree_of_reaction", None)
    if condition == "reaction":
        raise ValueError("A degree-of-reaction outlet needs the rotor inlet coupled to the stator exit "
                         "(Stator + Rotor); use the backpressure or exit Mach number with a manual inlet.")
    if condition != "pressure":
        return result
    import jaxprop as jxp
    fluid = jxp.Fluid(result["fluid_name"], backend=result.get("backend", "HEOS"))
    quality = result.get("Q0_rel", float("nan"))
    if quality is not None and np.isfinite(quality):
        total = fluid.get_state(jxp.PQ_INPUTS, result["P0_rel"], quality)
    else:
        total = fluid.get_state(jxp.PT_INPUTS, result["P0_rel"], result["T0_rel"])
    if not 0 < back_pressure < float(total.p):
        raise ValueError("The rotor backpressure must be below the relative stagnation pressure.")
    exit_state = fluid.get_state(jxp.PSmass_INPUTS, back_pressure, total.s)
    mach = float(np.sqrt(2 * (float(total.h) - float(exit_state.h))) / float(exit_state.a))
    if not mach > 1 and not is_geometric(inputs):  # Geometric blades: subsonic exits allowed
        raise ValueError(f"The rotor backpressure gives a subsonic relative exit (M = {mach:.3f}); "
                         "the vortex rotor requires M > 1.")
    result["M_outlet"] = mach
    return result

