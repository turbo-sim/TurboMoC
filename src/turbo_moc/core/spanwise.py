"""Spanwise stator-exit flow under simple radial equilibrium, for the section-wise design of 3D axial stages.

Simple radial equilibrium at the stator exit, with uniform stagnation enthalpy h0 and entropy s0 (the MoC stator
is isentropic and every section expands from the same inlet state):

    (1/rho) dp/dr = c_theta^2 / r,   dh = dp / rho on the isentrope   =>   d(c^2 / 2)/dr = -c_theta^2 / r.

The velocity distribution therefore follows from the swirl law alone, whatever the equation of state. The EOS only
maps the local speed to the static state, h = h0 - c^2/2 and (p, T, rho, ...) = state(h, s0), so the same relations
hold for perfect gases, real gases and the two-phase equilibrium mixture. Laws (``alpha_ref`` is the exit angle
from axial at the reference radius r_ref, the midspan):

- ``constant_angle``: alpha(r) = alpha_ref, c(r) / c_ref = (r / r_ref)^(-sin^2 alpha) (TurboExpo 2027, Sec. 2.5);
- ``free_vortex``: r c_theta constant and c_m uniform;
- ``vortex_exponent``: r^n c_theta constant (n = 1 free vortex, n = 0 constant swirl, n = -1 forced vortex), with
  c_m^2 / c_m,ref^2 = 1 - ((n - 1) / n) tan^2(alpha_ref) ((r_ref / r)^(2n) - 1), and 1 - 2 tan^2(alpha_ref) ln(r / r_ref)
  for n = 0.

The level of the distribution is fixed by one pressure: at the hub (``anchor`` "hub", the hub-impulse choice of the
paper, where the rotor exit pressure equals the hub stator exit pressure and the reaction is not negative anywhere)
or at midspan (``anchor`` "midspan").
"""

import math

import jaxprop as jxp
import numpy as np

LAWS = ("constant_angle", "free_vortex", "vortex_exponent")
ANCHORS = ("hub", "midspan")
SECTION_COUNTS = (3, 5)
DEFAULTS = {"enabled": True, "law": "constant_angle", "exponent": 1.0, "anchor": "hub", "sections": 3,
            "rotor_wall_mach": {}}  # Optional per-section rotor M_lower / M_upper, e.g. {"tip": {"M_lower": 1.14}}
WALL_MACH = ("M_lower", "M_upper")
NAMES = {0.0: "hub", 0.25: "quarter", 0.5: "mid", 0.75: "three_quarter", 1.0: "tip"}


def span_fractions(sections):
    """Span fractions of the designed sections: hub, midspan and tip, plus the quarter spans for 5 sections."""
    if sections not in SECTION_COUNTS:
        raise ValueError(f"spanwise.sections must be one of {SECTION_COUNTS}.")
    return (0.0, 0.5, 1.0) if sections == 3 else (0.0, 0.25, 0.5, 0.75, 1.0)


def section_name(eta):
    """Stable file name of the section at span fraction ``eta`` (hub, quarter, mid, three_quarter, tip)."""
    for value, name in NAMES.items():
        if math.isclose(float(eta), value, abs_tol=1e-12):
            return name
    raise ValueError(f"No section name for span fraction {eta}.")


def validate(settings):
    """Check a ``machine.spanwise`` block; returns it unchanged."""
    if not isinstance(settings, dict) or set(settings) != set(DEFAULTS):
        raise ValueError(f"machine.spanwise requires exactly {sorted(DEFAULTS)}.")
    if type(settings["enabled"]) is not bool:
        raise ValueError("spanwise.enabled must be true or false.")
    if settings["law"] not in LAWS:
        raise ValueError(f"spanwise.law must be one of {LAWS}.")
    if settings["anchor"] not in ANCHORS:
        raise ValueError(f"spanwise.anchor must be one of {ANCHORS}.")
    exponent = settings["exponent"]
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float)) or not math.isfinite(exponent):
        raise ValueError("spanwise.exponent must be a finite number.")
    span_fractions(settings["sections"])
    overrides = settings["rotor_wall_mach"]
    names = {section_name(eta) for eta in span_fractions(settings["sections"])} - {"mid"}
    if not isinstance(overrides, dict) or set(overrides) - names:
        raise ValueError(f"spanwise.rotor_wall_mach maps section names {sorted(names)} to wall Mach numbers.")
    for name, values in overrides.items():
        if not isinstance(values, dict) or set(values) - set(WALL_MACH):
            raise ValueError(f"spanwise.rotor_wall_mach.{name} may set only {WALL_MACH}.")
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 1:
                raise ValueError(f"spanwise.rotor_wall_mach.{name}.{key} must be a number above 1.")
    return settings


def velocity_shape(law, radius, r_ref, alpha_ref_deg, exponent=1.0):
    """Speed and exit angle at ``radius``, relative to the reference meridional speed c_m,ref = 1.

    Returns ``(c, c_m, c_theta, alpha_deg)``; raises if the law gives no real meridional velocity there.
    """
    ratio = float(radius) / float(r_ref)
    tangent = math.tan(math.radians(alpha_ref_deg))
    if law == "constant_angle":
        scale = ratio ** (-math.sin(math.radians(alpha_ref_deg)) ** 2)
        c_m, c_theta = scale, tangent * scale
    elif law in ("free_vortex", "vortex_exponent"):
        n = 1.0 if law == "free_vortex" else float(exponent)
        c_theta = tangent * ratio ** (-n)
        if math.isclose(n, 0.0, abs_tol=1e-12):
            square = 1.0 - 2.0 * tangent ** 2 * math.log(ratio)
        else:
            square = 1.0 - (n - 1.0) / n * tangent ** 2 * (ratio ** (-2.0 * n) - 1.0)
        if square <= 0:
            raise ValueError(f"The {law} law (exponent {n:g}) gives no meridional velocity at r = {radius:.4g}: "
                             "reduce the exit angle, the span or the exponent.")
        c_m = math.sqrt(square)
    else:
        raise ValueError(f"Unknown spanwise law {law!r}.")
    return math.hypot(c_m, c_theta), c_m, c_theta, math.degrees(math.atan2(c_theta, c_m))


def _static(fluid, h0, s0, speed):
    """Static state at speed ``speed`` on the inlet isentrope, as a plain dict."""
    state = fluid.get_state(jxp.HmassSmass_INPUTS, h0 - 0.5 * speed ** 2, s0)
    two_phase = bool(state.is_two_phase)
    return {"p": float(state.p), "T": float(state.T), "rho": float(state.rho), "a": float(state.a),
            "h": float(state.h), "Q": float(state.Q) if two_phase else float("nan")}


def stator_exit(fluid, inlet, hub_radius, blade_height, alpha_mid_deg, anchor_pressure, *, law="constant_angle",
                anchor="hub", exponent=1.0, fractions=(0.0, 0.5, 1.0), samples=41):
    """Stator exit states at the span fractions ``fractions`` of an axial channel.

    ``fluid``: jaxprop Fluid; ``inlet``: its stagnation state (h, s); radii [mm]; ``alpha_mid_deg``: exit angle
    from axial at midspan (the stator metal angle); ``anchor_pressure`` [Pa]: exit static pressure at the anchor.
    Returns ``{"stations": [...], "annulus_mass_flow": kg/s, ...}``; the annulus mass flow is the exit continuity
    integral 2 pi r rho c_m over the span (no blade blockage), for comparison with the throat mass flow.
    """
    if law not in LAWS or anchor not in ANCHORS:
        raise ValueError(f"law must be one of {LAWS} and anchor one of {ANCHORS}.")
    if not (blade_height > 0 and hub_radius > 0):
        raise ValueError("The spanwise design needs a positive hub radius and blade height.")
    h0, s0 = float(inlet.h), float(inlet.s)
    r_mid = hub_radius + 0.5 * blade_height
    r_anchor = hub_radius if anchor == "hub" else r_mid
    try:
        anchor_state = fluid.get_state(jxp.PSmass_INPUTS, float(anchor_pressure), s0)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Cannot evaluate the anchor pressure {anchor_pressure:.6g} Pa on the inlet isentrope: "
                         f"{exc}") from exc
    drop = h0 - float(anchor_state.h)
    if not (math.isfinite(drop) and drop > 0):
        raise ValueError(f"The anchor pressure {anchor_pressure:.6g} Pa is not below the inlet total pressure.")
    scale = math.sqrt(2.0 * drop) / velocity_shape(law, r_anchor, r_mid, alpha_mid_deg, exponent)[0]

    def station(eta):
        radius = hub_radius + float(eta) * blade_height
        c, c_m, c_theta, alpha = velocity_shape(law, radius, r_mid, alpha_mid_deg, exponent)
        c, c_m, c_theta = scale * c, scale * c_m, scale * c_theta
        if 0.5 * c ** 2 >= h0:
            raise ValueError("The spanwise law exceeds the inlet stagnation enthalpy.")
        static = _static(fluid, h0, s0, c)
        return {"eta": float(eta), "radius_mm": radius, **static, "c": c, "c_m": c_m, "c_theta": c_theta,
                "alpha_deg": alpha, "M": c / static["a"]}

    stations = [station(eta) for eta in fractions]
    grid = np.linspace(0.0, 1.0, samples)
    flux = []
    for eta in grid:
        item = station(eta)
        flux.append(2 * math.pi * item["radius_mm"] * 1e-3 * item["rho"] * item["c_m"])
    annulus = float(np.trapezoid(flux, hub_radius * 1e-3 + grid * blade_height * 1e-3))
    pressures = [item["p"] for item in stations]
    return {"law": law, "anchor": anchor, "exponent": float(exponent), "alpha_mid_deg": float(alpha_mid_deg),
            "anchor_pressure": float(anchor_pressure), "hub_radius_mm": float(hub_radius),
            "blade_height_mm": float(blade_height), "stations": stations, "annulus_mass_flow": annulus,
            "pressure_rise": max(pressures) / min(pressures) - 1.0}


def station(result, eta):
    """The station of ``result`` (``stator_exit``) at span fraction ``eta``."""
    for item in result["stations"]:
        if math.isclose(item["eta"], float(eta), abs_tol=1e-12):
            return item
    raise ValueError(f"No spanwise station at span fraction {eta}.")
