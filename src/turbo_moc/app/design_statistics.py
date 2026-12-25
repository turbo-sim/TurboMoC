"""Meanline design statistics from the stator MoC and rotor vortex solutions."""
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, sqrt

import jaxprop as jxp
import numpy as np
import plotly.graph_objects as go
from dash import dcc, html
from scipy.optimize import brentq

from turbo_moc.app import plots
from turbo_moc.app import workflow as flow
from turbo_moc.app.rotor_speed import resolve_speed
from turbo_moc.configuration import project as projects
from turbo_moc.configuration.fluid_inputs import inlet_values
from turbo_moc.configuration.rotor import inlet_radius_mm
from turbo_moc.geometry import manufacturing

ASSUMPTIONS = [
    "Meanline (midspan) estimates: the MoC and vortex solutions are two-dimensional sections.",
    "Isentropic rotor; the only stator loss is the kinetic-energy efficiency of the coupling (1 = loss-free); "
    "no profile, endwall, trailing-edge or mixing losses.",
    "Stator exit = rotor inlet: the static state at the end of the MoC wall is transferred without an interspace model.",
    "Angles are measured from the axial (meridional) direction; positive tangential components follow the stator turning.",
    "Rotor exit: the relative stagnation enthalpy follows rothalpy conservation between the mean inlet and outlet radii.",
    "Mass flow: choked mass flux of the inlet isentrope through the geometric throat of the placed stator blade "
    "(the final B-spline, after pitch, thickness and control-point edits) × blade height × blade count "
    "(annular machines only).",
]


NOTATION = [
    "V absolute velocity, W relative velocity, U blade speed; V = W + U.",
    "Subscripts m and t: meridional and tangential components. Stations: 0 stator inlet, 1 stator exit / rotor inlet, 2 rotor exit.",
    "Absolute frame: stator and stationary observer. Relative frame: rotating with the rotor at the mean radius.",
    "Efficiency, total-to-static: Euler work / (h₀₀ − h₂ₛ), with h₂ₛ = h(p₂, s₀₀) at the stage inlet entropy; "
    "degree of reaction: (h₁ − h₂)/(h₀₀ − h₂).",
    "Rotor inlet triangle: relative flow angle (stator exit triangle); with unique incidence the blade (metal) angle "
    "differs from it by the incidence.",
]


def state(fluid, kind, a, b):
    result = fluid.get_state(kind, a, b)
    return {"p": float(result.p), "T": float(result.T), "rho": float(result.rho), "h": float(result.h),
            "s": float(result.s), "a": float(result.a)}


def static_from_velocity(fluid, h0, s, mach):
    def residual(h):
        local = fluid.get_state(jxp.HmassSmass_INPUTS, h, s)
        return sqrt(max(2 * (h0 - h), 0.0)) - mach * float(local.a)

    low = h0 - 1.0
    while residual(low) < 0:
        low = h0 - 2 * (h0 - low)
    high = h0 - 1e-6 * max(1.0, abs(h0))
    return state(fluid, jxp.HmassSmass_INPUTS, brentq(residual, low, high, xtol=1e-6), s)


def choked_mass_flux(fluid, total, samples=240):
    """Choking mass flux (rho V)* of the inlet isentrope: the maximum of rho V = rho sqrt(2 (h00 - h)) at s00.

    It is (rho a)* for a smooth equation of state and the flux at the flashing kink for a two-phase (HEM) inlet,
    where the sound speed jumps, so it does not rely on the MoC axis starting at M = 1 (IMPROVEMENTS item 18).
    """
    return choked_point(fluid, total, samples)[0]


def choked_point(fluid, total, samples=240):
    """(rho V)* and the static pressure where it is reached (``choked_mass_flux``; the JAX port needs the pressure)."""
    def flux(p):
        local = fluid.get_state(jxp.PSmass_INPUTS, p, total["s"])
        return float(local.rho) * sqrt(max(2 * (total["h"] - float(local.h)), 0.0))

    pressures = np.linspace(0.05, 0.999, samples) * total["p"]
    values = []
    for p in pressures:
        try:
            values.append(flux(p))
        except (ValueError, RuntimeError):
            values.append(-np.inf)
    k = int(np.argmax(values))
    low, high = pressures[max(k - 1, 0)], pressures[min(k + 1, samples - 1)]
    for _ in range(40):                                   # golden-section refinement around the sampled maximum
        a, b = high - 0.618 * (high - low), low + 0.618 * (high - low)
        if flux(a) > flux(b):
            high = b
        else:
            low = a
    refined = flux(0.5 * (low + high))
    return (refined, 0.5 * (low + high)) if refined >= values[k] else (values[k], pressures[k])


def throat_mass_flow(fluid, total, blade, channel):
    """Stator mass flow through the geometric throat of the spline fit at the row pitch (IMPROVEMENTS item 3):
    (rho V)* x throat width x blade height x blade count. The throat is measured on the final B-spline after the
    pitch replacement, thickening and control-point edits (``geometry.throat.cascade_throat``)."""
    from turbo_moc.geometry.throat import cascade_throat
    width = cascade_throat(blade)["width"]                # mm, in the blade-to-blade section
    mass_flow = choked_mass_flux(fluid, total) * width * 1e-3 * channel["blade_height"] * 1e-3 * channel["num_blades"]
    return mass_flow, width


def station(name, frame, values, velocity=None, meridional=None, tangential=None):
    angle = degrees(atan2(tangential, meridional)) if velocity else None
    mach = velocity / values["a"] if velocity is not None else 0.0
    return {"station": name, "frame": frame, **values, "M": mach, "velocity": velocity,
            "meridional": meridional, "tangential": tangential, "angle": angle}


def rotor_radii(config):
    channel = config["meridional_channel"]
    inlet = inlet_radius_mm(config)
    if inlet is None:
        return None, None
    outlet = float(channel["outlet_radius"]) if channel["type"] == "radial" else inlet
    return inlet / 1000, outlet / 1000


def edge_rows(edges):
    """Card rows for the LE and TE thickness of a placed blade (``geometry.manufacturing``)."""
    if edges is None:
        return []
    leading = "Leading-edge " + ("thickness" if edges["leading_edge_measure"] == "LE thickness"
                                 else "nose diameter")
    return [(f"{leading} [mm] (min {edges['limits']['leading_edge']:g})", edges["leading_edge"]),
            (f"Trailing-edge thickness [mm] (min {edges['limits']['trailing_edge']:g})", edges["trailing_edge"])]


def thickness_fallback(config, blade):
    """Message when the stator min-thickness ratio was lowered (IMPROVEMENTS item 15), else None."""
    requested = float(config["blade_geometry"].get("min_thickness_ratio") or 0.0)
    applied = None if blade is None else blade.get("min_thickness_ratio_applied")
    if not requested or applied is None or float(applied) >= requested:
        return None
    return (f"min_thickness_ratio {requested:g} cannot be reached for this wall; {float(applied):g} applied "
            "(the convergent body is thinner than requested).")


def stator_statistics(project, row, config, data, blade=None):
    """``blade``: the placed stator blade (``design.blade``); without it no mass flow is given."""
    inputs = config["method_of_characteristics"]
    fluid = jxp.Fluid(project["machine"]["fluid_name"])
    values = inlet_values(inputs)
    total = state(fluid, jxp.INPUT_PAIRS[values["inlet_property_pair"]],
                  values["inlet_property_1"], values["inlet_property_2"])
    axis = data["axis"]
    throat = state(fluid, jxp.DmassT_INPUTS, float(axis["rho"][0]), float(axis["T"][0]))
    wall = data["wall_final"]
    exit_state = state(fluid, jxp.DmassT_INPUTS, float(wall["rho"][-1]), float(wall["T"][-1]))
    alpha = config["blade_geometry"]["metal_angle_out"]
    speed = float(wall["M"][-1]) * exit_state["a"]
    stations = [
        station("Stator inlet (0)", "absolute, stagnation", total),
        station("Stator throat (sonic line)", "absolute", throat, throat["a"] * float(axis["M"][0]),
                throat["a"] * float(axis["M"][0]), 0.0),
        station("Stator exit (1)", "absolute", exit_state, speed, speed * cos(radians(alpha)),
                speed * sin(radians(alpha))),
    ]
    drop = total["h"] - exit_state["h"]
    performance = [("Isentropic enthalpy drop, total-to-static [kJ/kg]", drop / 1e3),
                   ("Pressure ratio p₀/p₁ [-]", total["p"] / exit_state["p"]),
                   ("Exit Mach number [-]", float(wall["M"][-1])),
                   ("Exit velocity [m/s]", speed), ("Exit flow angle [deg]", alpha),
                   ("MoC exit Mach, design target [-]", data["design_Noz_Mach"])]
    channel = config["meridional_channel"]
    mass_flow = None
    if blade is not None and channel["type"] in ("axial", "radial"):
        mass_flow, width = throat_mass_flow(fluid, total, blade, channel)
        performance += [("Throat width, spline fit [mm]", width),
                         ("Mass flow, spline-fit throat [kg/s]", mass_flow)]
        if "throat_fit_error" in blade:
            performance.append(("Throat of the spline fit vs MoC [%]", 100 * blade["throat_fit_error"]))
        if "throat_pitch_moc" in blade:  # Item 5: placed pitch-to-chord differs from the edited blade's natural one
            performance.append(("Throat-to-pitch, spline fit vs MoC [%]",
                                100 * (width / float(blade["pitch"]) / blade["throat_pitch_moc"] - 1)))
    if blade is not None:  # IMPROVEMENTS item 6: edges of the placed blade against the manufacturing limits
        performance += edge_rows(manufacturing.stator_edges(blade))
    if blade is not None and blade.get("min_thickness_ratio_applied") is not None:
        performance.append(("Min-thickness ratio, applied [-]", float(blade["min_thickness_ratio_applied"])))
    return {"total": total, "exit": exit_state, "stations": stations, "performance": performance,
            "mass_flow": mass_flow, "fluid": fluid}


def rotor_statistics(project, row, config, result, stator=None):
    fluid = jxp.Fluid(project["machine"]["fluid_name"])
    source = config.get("rotor_source")
    design = config["rotor_design"]
    r1, r2 = rotor_radii(config)
    speed = None
    if source:
        triangle = source["triangle"]
        inlet = state(fluid, jxp.DmassT_INPUTS, triangle["rho_static"], triangle["T_static"])
        speed = triangle["U"]
        rpm = source["rotational_speed"]["rpm"]
    else:
        quality = float(result.get("Q0_rel", float("nan")))
        relative = (state(fluid, jxp.PQ_INPUTS, float(result["P0_rel"]), quality) if isfinite(quality)
                    else state(fluid, jxp.PT_INPUTS, float(result["P0_rel"]), float(result["T0_rel"])))
        inlet = static_from_velocity(fluid, relative["h"], relative["s"], design["M_inlet"])
        specification = config["inlet_coupling"]["rotational_speed"]
        if r1 and specification["type"] == "actual":
            resolved = resolve_speed(specification, r1 * 1000)
            speed, rpm = resolved["U"], resolved["rpm"]
    # The inlet triangle uses the FLOW angle. For a vortex rotor at unique incidence the stored beta_inlet is the
    # blade (metal) angle, built at flow angle - incidence (configuration.rotor.vortex_parameters). Geometric
    # blades (reaction, constant passage) assume ideal flow at the metal angles.
    metal = float(result["beta_inlet"])
    if source:
        flow_angle = float(source["triangle"]["beta_rel_deg"])
    elif design.get("blade_type", "vortex") == "vortex":
        # The rotor job stores the incidence it built with (the solved one under incidence_model unique)
        flow_angle = metal + float(result.get("incidence", design.get("incidence", 0.0)) or 0.0)
    else:
        flow_angle = metal
    beta1, beta2 = radians(flow_angle), radians(result["beta_outlet"])
    w1 = result["M_inlet"] * inlet["a"]
    h0_relative = inlet["h"] + 0.5 * w1 ** 2
    u2 = speed * r2 / r1 if speed is not None else None
    if speed is not None:
        h0_relative -= 0.5 * speed ** 2 - 0.5 * u2 ** 2
    outlet = static_from_velocity(fluid, h0_relative, inlet["s"], result["M_outlet"])
    w2 = result["M_outlet"] * outlet["a"]
    wm1, wt1, wm2, wt2 = w1 * cos(beta1), w1 * sin(beta1), w2 * cos(beta2), w2 * sin(beta2)
    stations = [station("Rotor inlet (1)", "relative", inlet, w1, wm1, wt1),
                station("Rotor exit (2)", "relative", outlet, w2, wm2, wt2)]
    performance = [("Relative inlet Mach [-]", result["M_inlet"]), ("Relative exit Mach [-]", result["M_outlet"]),
                   ("Relative inlet flow angle [deg]", flow_angle),
                   ("Inlet metal angle [deg]", metal),
                   ("Incidence, flow − metal [deg]", flow_angle - metal),
                   *([("Unique incidence: Mach on the limiting characteristic [-]", result["unique_incidence"]["M_E"])]
                     if (result.get("unique_incidence") or {}).get("applied") else []),
                   # Not applied below the inflow floor (core.unique_incidence.inflow_floor): the lowest inflow angle
                   *([("Unique incidence: lowest imposed inflow angle [deg]",
                       result["unique_incidence"]["floor_beta"])]
                     if "floor_beta" in (result.get("unique_incidence") or {}) else []),
                   ("Relative exit angle [deg]", result["beta_outlet"]),
                   # Limit load (Dixon & Hall 3.6): an axially supersonic exit cannot feel the outlet pressure. The CFD
                   # expands further past the TE (blockage, supersonic deviation): keep <= 0.9 (376 cases, 2026-12-02)
                   ("Exit axial Mach, M₂ cos β₂ (keep ≤ 0.9) [-]", result["M_outlet"] * abs(cos(beta2))),
                   ("Flow turning [deg]", abs(flow_angle - result["beta_outlet"])),
                   ("Solidity (chord/pitch) [-]", result.get("solidity", float("nan")))]
    triangles = {"inlet": {"U": None, "W": (wm1, wt1)}, "outlet": {"U": None, "W": (wm2, wt2)}}
    stage = None
    if speed is not None:
        vt1, vt2 = wt1 + speed, wt2 + u2
        stations.insert(1, station("Rotor inlet (1)", "absolute", inlet, hypot(wm1, vt1), wm1, vt1))
        stations.append(station("Rotor exit (2)", "absolute", outlet, hypot(wm2, vt2), wm2, vt2))
        work = speed * vt1 - u2 * vt2
        performance = [("Blade speed, inlet U₁ [m/s]", speed), ("Blade speed, exit U₂ [m/s]", u2),
                       ("Rotational speed [rpm]", rpm), ("Specific work, Euler [kJ/kg]", work / 1e3),
                       *performance]
        triangles = {"inlet": {"U": speed, "W": (wm1, wt1)}, "outlet": {"U": u2, "W": (wm2, wt2)}}
        if stator is not None:
            total = stator["total"]
            # Total-to-static isentropic drop from the stage inlet: h00 - h(p2, s00). The rotor inlet entropy is
            # higher when the coupling carries a stator loss, so h00 - h2 would understate the drop.
            ideal_exit = state(fluid, jxp.PSmass_INPUTS, outlet["p"], total["s"])
            isentropic = total["h"] - ideal_exit["h"]
            kinetic = 0.5 * (wm2 ** 2 + vt2 ** 2)
            stage = [("Isentropic drop, total-to-static [kJ/kg]", isentropic / 1e3),
                     ("Specific work [kJ/kg]", work / 1e3),
                     ("Efficiency, total-to-static [-]", work / isentropic),
                     ("Degree of reaction [-]", (inlet["h"] - outlet["h"]) / (total["h"] - outlet["h"])),
                     ("Exit kinetic energy fraction [-]", kinetic / isentropic),
                     ("Velocity ratio U₁/c₀ [-]", speed / sqrt(2 * isentropic))]
            if stator["mass_flow"]:
                stage.append(("Power, throat mass flow [kW]", stator["mass_flow"] * work / 1e3))
    return {"stations": stations, "performance": performance, "stage": stage, "triangles": triangles}


def _number(value, digits=4):
    if value is None or (isinstance(value, float) and not isfinite(value)):
        return "–"
    return f"{value:.{digits}g}"


def badge(status):
    return html.Span(status.title(), className=f"status-badge {status}")


def geometric_rows(result):
    """Blade geometry of a geometry-only rotor (no flow solution): angles, pitch and thickness."""
    pitch = float(result["pitch"])
    if result.get("blade_type") == "reaction":
        p = result["parameters"]
        return [("Inlet metal angle [deg]", p["inlet_metal_angle_deg"]),
                ("Outlet metal angle [deg]", p["outlet_metal_angle_deg"]),
                ("Camber turning [deg]", p["outlet_metal_angle_deg"] - p["inlet_metal_angle_deg"]),
                ("Half-turning location [-]", p["turning_location"]),
                ("Turning concentration [-]", p["turning_concentration"]),
                ("Pitch / meridional chord [-]", pitch),
                ("Solidity c/s, true chord [-]", 1 / (pitch * cos(radians(.5 * (p["inlet_metal_angle_deg"]
                                                                          + p["outlet_metal_angle_deg"]))))),
                ("Natural solidity c/s, true chord [-]", p.get("solidity_chord", float("nan"))),
                ("Max thickness / chord [-]", p["maximum_thickness"]),
                ("Max thickness location [-]", p["maximum_thickness_location"]),
                ("LE radius / chord [-]", p["leading_edge_radius"]),
                ("TE thickness / chord [-]", p["trailing_edge_thickness"]),
                ("TE wedge angle [deg]", p["trailing_edge_wedge_angle_deg"])]
    chord = float(np.ptp(result["blade"]["x"]))
    return [("Blade angle [deg]", result["beta_inlet"]), ("Outlet metal angle [deg]", result["beta_outlet"]),
            ("Pitch / axial chord [-]", pitch / chord), ("Solidity c/s [-]", chord / pitch),
            ("LE radius / chord [-]", result["blade"]["le_radius"] / chord),
            ("TE radius / chord [-]", result["blade"]["te_radius"] / chord)]


def card(title, subtitle, rows, status=None):
    return html.Section([
        html.Div([html.Div([html.H4(title), html.Small(subtitle)]), badge(status) if status else None],
                    className="stats-card-header"),
        html.Table([html.Tbody([html.Tr([html.Td(name), html.Td(_number(value))]) for name, value in rows])],
                   className="stats-table"),
    ], className="stats-card")


def station_table(stations):
    head = [("Station", ""), ("Frame", ""), ("p", "kPa"), ("T", "K"), ("ρ", "kg/m³"), ("h", "kJ/kg"), ("M", "–"),
            ("|V|, |W|", "m/s"), ("Vm", "m/s"), ("Vt", "m/s"), ("Angle", "deg")]
    body = [html.Tr([html.Td(item["station"]), html.Td(html.Span(item["frame"], className="frame-tag")),
                     *[html.Td(_number(value)) for value in (
                         item["p"] / 1e3, item["T"], item["rho"], item["h"] / 1e3, item["M"], item["velocity"],
                         item["meridional"], item["tangential"], item["angle"])]]) for item in stations]
    return html.Table([html.Thead(html.Tr([html.Th([name, html.Br(), html.Small(unit)]) for name, unit in head])),
                       html.Tbody(body)], className="stats-table stations")


def _arrow(result, start, end, color, label, shift):
    result.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
                          showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.8, arrowcolor=color, text="")
    result.add_annotation(x=0.5 * (start[0] + end[0]), y=0.5 * (start[1] + end[1]), text=f"<b>{label}</b>",
                          showarrow=False, font=dict(color=color, size=13), xshift=shift)


def triangle_figure(stator_exit, triangles):
    result = plots.figure("Velocity triangles", "Meridional [m/s]", "Tangential [m/s]")
    points = [(0.0, 0.0)]
    vectors = []
    if stator_exit and not triangles:
        vectors.append(((0, 0), stator_exit, plots.EDGE, "V₁", -14))
    offset = 0.0
    span = max([abs(t["W"][0]) for t in (triangles or {}).values() if t] + [1.0])
    for key, index in (("inlet", "₁"), ("outlet", "₂")):
        triangle = (triangles or {}).get(key)
        if not triangle:
            continue
        wm, wt = triangle["W"]
        origin, tip_w = (offset, 0.0), (offset + wm, wt)
        vectors.append((origin, tip_w, "#477db3", "W" + index, 14))
        if triangle["U"] is not None:
            tip_v = (offset + wm, wt + triangle["U"])
            vectors += [(origin, tip_v, plots.EDGE, "V" + index, -14), (tip_w, tip_v, "#c94f4f", "U" + index, 14)]
        offset += abs(wm) + span
    for start, end, color, label, shift in vectors:
        _arrow(result, start, end, color, label, shift)
        points += [start, end]
    xs, ys = zip(*points)
    pad_x = 0.08 * (max(xs) - min(xs) or 1.0)
    pad_y = 0.08 * (max(ys) - min(ys) or 1.0)
    result.update_xaxes(range=[min(xs) - pad_x, max(xs) + 2 * pad_x], constrain="domain")
    result.update_yaxes(range=[min(ys) - pad_y, max(ys) + pad_y], scaleanchor="x", scaleratio=1, constrain="domain")
    result.update_layout(margin=dict(l=55, r=15, t=15, b=45))
    return result


STARTING_BAND = 1.05  # +5 % margin band of the paper's starting chart (TurboExpo 2027, Figure 3)
_STARTING_CURVES = {}


def starting_statistics(result):
    """Kantrowitz starting check of a supersonic vortex rotor (IMPROVEMENTS item 19): rows and the chart data.

    Ratios to the captured inlet width s cos(beta_metal), on the rotor's real-gas relative isentrope
    (``core.rotor_starting``). Status: "starts" with a margin of at least ``STARTING_BAND``, "marginal" between 1 and
    the band, "unstarted" below 1."""
    from turbo_moc.core import rotor_starting as starting
    check = starting.starting_check(result)
    mach = float(check["M_inlet"])
    key = (result["fluid_name"], float(result["P0_rel"]), float(result["T0_rel"]),
           float(result.get("Q0_rel", float("nan"))), result.get("backend", "HEOS"), round(mach, 3))
    if key not in _STARTING_CURVES:
        machs = np.linspace(1.02, max(2.0, mach + 0.3), 25)
        _STARTING_CURVES[key] = (machs, starting.starting_curves(result, machs))
    margin = float(check["margin"])
    status = "starts" if margin >= STARTING_BAND else ("marginal" if margin >= 1.0 else "unstarted")
    rows = [("Relative inlet Mach [-]", mach), ("Relative axial Mach [-]", check["axial_mach"]),
            ("Throat ratio, geometric [-]", check["throat_ratio"]),
            ("Kantrowitz ratio [-]", check["kantrowitz_ratio"]), ("Isentropic ratio [-]", check["isentropic_ratio"]),
            ("Starting margin, throat / Kantrowitz [-]", margin)]
    return {"check": check, "rows": rows, "status": status, "curves": _STARTING_CURVES[key]}


def starting_figure(starting):
    """Throat ratio against the relative inlet Mach number: Kantrowitz and isentropic limits, the +5 % band and the
    design point (the layout of the paper's Figure 3)."""
    machs, curves = starting["curves"]
    isentropic, kantrowitz = curves[:, 0], curves[:, 1]
    check = starting["check"]
    result = plots.figure("Starting", "Relative inlet Mach number M_rel [-]", "Throat ratio A_t / A_1 [-]")
    result.update_yaxes(scaleanchor=None)
    result.add_trace(go.Scatter(x=machs, y=kantrowitz, mode="lines", line=dict(color=plots.EDGE, width=1.8),
                                name="Kantrowitz (starting)"))
    result.add_trace(go.Scatter(x=machs, y=STARTING_BAND * kantrowitz, mode="lines", line=dict(width=0),
                                fill="tonexty", fillcolor="rgba(71,125,179,0.18)",
                                name=f"+{100 * (STARTING_BAND - 1):.0f} % margin"))
    result.add_trace(go.Scatter(x=machs, y=isentropic, mode="lines",
                                line=dict(color=plots.EDGE, width=1.4, dash="dash"), name="Isentropic (started)"))
    color = {"starts": "#2f6b3f", "marginal": "#b7791f", "unstarted": "#9c3b2e"}[starting["status"]]
    result.add_trace(go.Scatter(x=[check["M_inlet"]], y=[check["throat_ratio"]], mode="markers",
                                marker=dict(color=color, size=11, symbol="circle", line=dict(color=plots.EDGE, width=1)),
                                name="Design"))
    result.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.22, x=0), margin=dict(l=55, r=15, t=15, b=80))
    return result


def panel(project, registry):
    cards, stations, notes, statuses, starting = [], [], [], {}, None
    stator, stator_exit, triangles, stage = None, None, None, None
    for row in projects.active_rows(project):
        references = (registry or {}).get(row["id"], {})
        role = row["role"].title()
        try:
            config = flow.resolved_configuration(project, row["id"], registry)
            result = flow.load_nozzle(references.get("nozzle"), config)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            notes.append(f"{role}: {exc}")
            continue
        keys = flow.keys(config, references.get("nozzle"))
        status = "current" if flow.current(references.get("nozzle"), keys["nozzle"]) else "outdated"
        statuses[row["role"]] = status
        try:
            if row["role"] == "stator":
                try:  # The mass flow needs the spline fit at the row pitch (its throat); the rest does not
                    blade = flow.get_design(config, references.get("nozzle")).blade
                except (ValueError, OSError, RuntimeError, KeyError) as exc:
                    blade = None
                    notes.append(f"{role}: no mass flow until the blade geometry is available ({exc}).")
                stator = stator_statistics(project, row, config, result, blade)
                fallback = thickness_fallback(config, blade)
                if fallback:
                    notes.append(f"{role}: {fallback}")
                if blade is not None:
                    notes += manufacturing.check(manufacturing.stator_edges(blade), role)
                exit_station = stator["stations"][-1]
                stator_exit = (exit_station["meridional"], exit_station["tangential"])
                cards.append(card("Stator", "Method of characteristics · absolute frame", stator["performance"],
                                  status))
                stations += stator["stations"]
            elif (config["rotor_design"].get("blade_type", "vortex") in ("reaction", "constant_passage")
                  and "M_outlet" not in result):  # Blade computed before flow states were stored
                kind = config["rotor_design"]["blade_type"]
                cards.append(card("Rotor", "Geometric blade · " + ("subsonic reaction" if kind == "reaction"
                                  else "constant passage"), geometric_rows(result), status))
                notes.append(f"{role}: compute the rotor blade again for velocity triangles and stage statistics.")
            else:
                coupled = stator if config.get("rotor_source") else None
                rotor = rotor_statistics(project, row, config, result, coupled)
                try:  # IMPROVEMENTS item 6: edges of the placed rotor blade
                    edges = manufacturing.rotor_edges(result, flow.get_design(config, references.get("nozzle")).blade)
                except (ValueError, OSError, RuntimeError, KeyError):
                    edges = None
                rotor["performance"] += edge_rows(edges)
                notes += manufacturing.check(edges, role)
                # Unique incidence not applied (zero incidence) or outside the DOE bracket (IMPROVEMENTS item 19)
                notes += [f"{role}: {text}" for text in (result.get("unique_incidence") or {}).get("warnings", [])]
                absolute = rotor["triangles"]["inlet"]["U"] is not None
                frame = "relative and absolute frames" if absolute else "relative frame"
                kind = config["rotor_design"].get("blade_type", "vortex")
                if kind in ("reaction", "constant_passage"):
                    cards.append(card("Rotor", "Geometric blade · ideal flow at the metal angles (zero deviation) · "
                                      + frame, rotor["performance"], status))
                    cards.append(card("Rotor blade", "Geometry · " + ("subsonic reaction" if kind == "reaction"
                                      else "constant passage"), geometric_rows(result), status))
                else:
                    cards.append(card("Rotor", f"Vortex method · {frame}", rotor["performance"], status))
                    if float(result.get("M_inlet", 0.0)) > 1.0:  # Supersonic inflow: Kantrowitz starting check
                        try:
                            starting = starting_statistics(result)
                            cards.append(card("Rotor starting", "Kantrowitz criterion · real-gas relative isentrope · "
                                              + {"starts": "starts", "marginal": "starts, margin below 5 %",
                                                 "unstarted": "does not start"}[starting["status"]],
                                              starting["rows"], "current" if starting["status"] == "starts"
                                              else "outdated"))
                        except (ValueError, RuntimeError, StopIteration) as exc:
                            notes.append(f"{role}: starting check unavailable ({exc}).")
                if coupled:
                    stations[-1]["station"] = "Stator exit / rotor inlet (1)"
                    stations += [item for item in rotor["stations"]
                                 if not (item["station"] == "Rotor inlet (1)" and item["frame"] == "absolute")]
                else:
                    stations += rotor["stations"]
                triangles, stage = rotor["triangles"], rotor["stage"]
        except (ValueError, RuntimeError, KeyError, ZeroDivisionError) as exc:
            notes.append(f"{role}: statistics unavailable ({exc}).")
    if stage:
        overall = "current" if all(value == "current" for value in statuses.values()) else "outdated"
        cards.append(card("Stage", "Stator + rotor · ideal rotor, stator loss from the coupling efficiency only",
                          stage, overall))
    if not cards:
        return [html.Small(" ".join(notes) or "Compute the blade design to display its statistics.",
                           className="message")]
    assumptions = html.Section([
        html.Div(html.H4("Assumptions"), className="stats-card-header"),
        html.Ul([html.Li(text) for text in ASSUMPTIONS], className="stats-notes"),
        html.Div(html.H4("Notation"), className="stats-card-header stats-subheader"),
        html.Ul([html.Li(text) for text in NOTATION], className="stats-notes"),
        *([html.Ul([html.Li(note) for note in notes], className="stats-notes warning")] if notes else []),
    ], className="stats-card")
    triangles_card = html.Section([
        html.Div(html.H4("Velocity triangles"), className="stats-card-header"),
        dcc.Graph(figure=triangle_figure(stator_exit, triangles),
                  config={"displaylogo": False, "displayModeBar": False}, style={"height": "400px"}),
    ], className="stats-card")
    tables = [html.Div(cards, className="stats-grid"),
              html.Section([html.Div(html.H4("Flow stations"), className="stats-card-header"),
                            html.Div(station_table(stations), className="stats-scroll")], className="stats-card")]
    if not starting:
        return tables + [html.Div([triangles_card, assumptions], className="stats-columns")]
    chart = html.Section([  # Supersonic rotor: triangles and the starting chart side by side, notes below
        html.Div(html.H4("Rotor starting (Kantrowitz)"), className="stats-card-header"),
        dcc.Graph(figure=starting_figure(starting), config={"displaylogo": False, "displayModeBar": False},
                  style={"height": "400px"}),
    ], className="stats-card")
    return tables + [html.Div([triangles_card, chart], className="stats-columns even"), assumptions]
