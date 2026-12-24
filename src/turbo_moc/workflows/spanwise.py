"""Section-wise design of 3D axial stages (the TurboExpo 2027 recipe, Sec. 2.5, as an app default).

The stator exit follows a swirl law under simple radial equilibrium (``core.spanwise``). Every stator section is an
MoC nozzle at its local exit pressure and exit angle, parametrized with the row's own blade settings; every rotor
section is a vortex blade at its local relative inflow and blade speed, with the row's wall Mach numbers, incidence
model and the midspan LE thickness. The midspan sections are the rows' own 2D designs.

Assumptions (stated in the app):

- uniform h0 and s0 at the stator exit (isentropic MoC sections from one inlet state);
- uniform rotor exit pressure along the span (hub impulse with the "hub" anchor: the rotor exit pressure equals
  the hub stator exit pressure, so the reaction is zero at the hub and positive above it);
- blade speed proportional to radius, rotor inlet at the local stator exit state (no interspace model);
- chord of every section from its natural pitch-to-chord ratio at the row pitch 2 pi r / N (variable chord);
- the 3D mesh blends the hub, midspan and tip sections (``meshing.section_morph``); with 5 sections the quarter-span
  sections are designed and checked, and the mesh still uses three.

Files in a job folder: ``spanwise_sections.json`` (the summary below) and ``spanwise/<role>_<section>...json``.
"""

import functools
import json
import math
import warnings
from copy import deepcopy
from pathlib import Path

import jaxprop as jxp
import numpy as np

from turbo_moc.configuration.fluid_inputs import exit_pressure, inlet_values
from turbo_moc.core import spanwise as law

SUMMARY = "spanwise_sections.json"
MANUFACTURING_SPANS = 21  # Span stations of the interpolated checks between the designed sections


def settings(project):
    """The active ``machine.spanwise`` block, or None (off, not axial, or no stator row in the design mode)."""
    machine = project["machine"]
    block = machine.get("spanwise")
    if not block or not block["enabled"]:
        return None
    if machine["geometry_type"] != "axial" or machine["design_mode"] not in ("stator", "stator_rotor"):
        return None
    return block


def _inlet(inputs):
    fluid = jxp.Fluid(inputs["fluid_name"], backend=inputs.get("backend", "HEOS"))
    values = inlet_values(inputs)
    state = fluid.get_state(jxp.INPUT_PAIRS[values["inlet_property_pair"]], values["inlet_property_1"],
                            values["inlet_property_2"])
    return fluid, state


def row_pitch_mm(config, radius_mm):
    return 2 * math.pi * float(radius_mm) / int(config["meridional_channel"]["num_blades"])


STATOR_KEYS = ("law", "anchor", "exponent", "sections")  # The block entries that shape the stator exit


@functools.lru_cache(maxsize=64)
def _stator_exit(key):
    """``core.spanwise.stator_exit`` for the JSON ``key`` of its inputs (memoized: the app resolves rows on every edit)."""
    inputs, (hub, height), angle, (name, anchor, exponent, sections) = json.loads(key)
    fluid, inlet = _inlet(inputs)
    return law.stator_exit(fluid, inlet, hub, height, angle, exit_pressure(inputs), law=name, anchor=anchor,
                           exponent=exponent, fractions=law.span_fractions(sections))


def stator_plan(block, config):
    """Apply the spanwise law to a stator row configuration (in place) and return it.

    The midspan MoC is designed at the midspan exit pressure of the law; ``config["spanwise"]`` holds the law and its
    stations. The user's outlet input (pressure or Mach number) is the exit pressure at the anchor. Rotor-only
    settings stay out of it, so they do not invalidate the stator job.
    """
    inputs = config["method_of_characteristics"]
    channel = config["meridional_channel"]
    key = json.dumps([inputs, [float(channel["hub_radius"]), float(channel["blade_height"])],
                      float(config["blade_geometry"]["metal_angle_out"]), [block[name] for name in STATOR_KEYS]],
                     sort_keys=True)
    result = deepcopy(_stator_exit(key))
    mid = law.station(result, 0.5)
    inputs["outlet_condition"] = "pressure"
    inputs["p_back"] = mid["p"]
    config["spanwise"] = {**{key: block[key] for key in STATOR_KEYS}, **{key: result[key] for key in (
        "anchor_pressure", "annulus_mass_flow", "pressure_rise", "hub_radius_mm", "blade_height_mm")},
        "stations": result["stations"]}
    return config


def rotor_plan(config, stator_config, stator_sections, omega, wall_mach=None):
    """Add the spanwise rotor inputs to a coupled rotor configuration (in place) and return it.

    ``stator_sections``: the stator job's ``spanwise_sections.json``; ``omega`` [rad/s]; ``wall_mach``: per-section
    M_lower / M_upper overrides. The rotor section at span fraction eta sits at r = r_hub + eta h of the rotor channel
    and takes the exit state of the stator section at the same eta (``core.coupling``). With the hub anchor the rotor
    exit pressure is the hub stator exit pressure (hub impulse) at every section, and replaces the rotor outlet
    input (recorded in ``replaced_outlet``); otherwise the rotor's own exit pressure applies at every section.
    """
    from turbo_moc.core.coupling import derive_rotor_inlet_from_stator
    plan = stator_config["spanwise"]
    design = config["rotor_design"]
    if design.get("blade_type", "vortex") != "vortex":
        raise ValueError("Spanwise rotor sections need the vortex blade type. Switch the rotor to a vortex blade or "
                         "turn the spanwise design off.")
    replaced = None
    if plan["anchor"] == "hub":
        hub = law.station(plan, 0.0)
        replaced = {key: design.get(key) for key in ("outlet_condition", "p_back", "degree_of_reaction", "M_outlet")
                    if key in design}
        design.update(outlet_condition="pressure", p_back=float(hub["p"]))
    elif design.get("outlet_condition") != "pressure":
        raise ValueError("The spanwise rotor needs a uniform exit pressure: set the rotor outlet to a pressure or a "
                         "degree of reaction, or anchor the spanwise law at the hub (hub impulse).")
    channel = config["meridional_channel"]
    efficiency = float(config["inlet_coupling"].get("stator_efficiency", 1.0))
    stations = []
    for section in stator_sections["sections"]:
        radius = float(channel["hub_radius"]) + float(section["eta"]) * float(channel["blade_height"])
        exit_state = {"fluid_name": stator_config["method_of_characteristics"]["fluid_name"],
                      "wall_final": {key: [section["exit_state"][key]] for key in ("p", "T", "rho", "M")}}
        speed = omega * radius * 1e-3
        triangle = derive_rotor_inlet_from_stator(exit_state, float(section["alpha_deg"]), speed, efficiency)
        stations.append({"eta": section["eta"], "name": section["name"], "radius_mm": radius,
                         "stator_radius_mm": float(section["radius_mm"]), "U": speed, "triangle": triangle})
    config["rotor_source"]["spanwise"] = {
        "law": plan["law"], "anchor": plan["anchor"], "sections": plan["sections"],
        "wall_mach": deepcopy(wall_mach or {}), "omega": float(omega),
        "outlet_pressure": float(design["p_back"]), "replaced_outlet": replaced, "stations": stations}
    return config


def _section_contour(contour, scale, points=240):
    """Closed blade contour [mm] for plots: (tangential, meridional), LE at the origin, ``points`` samples."""
    contour = np.asarray(contour, float) * scale
    contour = contour - contour[np.argmax(contour[:, 1])]
    index = np.linspace(0, len(contour) - 1, min(points, len(contour))).round().astype(int)
    return contour[index].tolist()


def rotor_contour(record):
    """Plot contour [mm] of a designed rotor section (``rotor_result`` scaled to its row pitch)."""
    from turbo_moc.geometry import passage_2d as planar
    result = json.loads(Path(record["rotor_result"]).read_text(encoding="utf-8"))
    native = planar.xy(result["blade"])
    return _section_contour(np.column_stack((native[:, 1], -native[:, 0])), record["pitch_mm"] / float(result["pitch"]))


def _stator_section(config, nozzle, section, r_trailing=None):
    """Blade template, natural sizing, throat and edges of one stator section (physical mm at the row pitch).

    ``r_trailing``: the section's TE radius in template units (the row's own when None).
    """
    from turbo_moc.app.blade_counts import native_passage
    from turbo_moc.geometry import manufacturing, passage_2d as planar
    from turbo_moc.geometry.stator_blade import ThroatFitWarning, parametrize_stator
    from turbo_moc.geometry.stator_boundary_layer import displaced_nozzle
    local = deepcopy(config)
    local["blade_geometry"]["metal_angle_out"] = float(section["alpha_deg"])
    local["method_of_characteristics"]["p_back"] = float(section["p_back"])
    if r_trailing is not None:
        local["blade_geometry"]["r_trailing"] = float(r_trailing)
    with warnings.catch_warnings():
        # The displacement model sizes its chord on a fit of the bare wall; only the final blade's throat counts
        warnings.simplefilter("ignore", ThroatFitWarning)
        designed = displaced_nozzle(nozzle, local)
    wall = designed["wall_final"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        template = parametrize_stator(wall["x"], wall["y"], nozzle=designed, **local["blade_geometry"])
    native = native_passage(local, designed, template=template)
    pitch = row_pitch_mm(config, section["radius_mm"])
    scale = pitch / native["pitch"]                     # physical mm per native unit at the natural pitch
    edges = manufacturing.stator_edges(template)
    record = {**section, "pitch_mm": pitch, "pitch_chord": native["pitch"] / native["chord"],
              "chord_mm": pitch * native["chord"] / native["pitch"], "r_trailing": float(local["blade_geometry"]["r_trailing"]),
              "leading_edge_mm": edges["leading_edge"] * scale, "trailing_edge_mm": edges["trailing_edge"] * scale,
              "limits_mm": edges["limits"], "warnings": [str(item.message) for item in caught],
              "blade": {key: np.asarray(template[key]).tolist() for key in ("control_points", "knots")},
              "contour_mm": _section_contour(planar.blade_contour(template), scale)}
    for key in ("throat_moc", "throat_fitted"):
        if key in template:
            record[f"{key}_mm"] = float(template[key]) * scale
    if "throat_fit_error" in template:
        record["throat_fit_error"] = float(template["throat_fit_error"])
    return record


def design_stator_sections(config, mid_nozzle, folder, progress=None):
    """MoC sections of a stator job (the midspan one is ``mid_nozzle``); writes and returns the summary.

    The job stores the MoC sections only. Their blades depend on ``blade_geometry``, which is not part of the MoC
    job identity, so ``stator_geometry`` fits them when they are used.
    """
    from turbo_moc.app import workflow as flow
    from turbo_moc.workflows.nozzle import solve_nozzle
    plan = config["spanwise"]
    folder = Path(folder)
    (folder / "spanwise").mkdir(exist_ok=True)
    sections = []
    for index, section in enumerate(plan["stations"]):
        name = law.section_name(section["eta"])
        if math.isclose(section["eta"], 0.5):
            nozzle, path = mid_nozzle, folder / "moc_result.json"
        else:
            if progress:
                progress(f"Spanwise stator section {name} (r {section['radius_mm']:.2f} mm, "
                         f"p {section['p'] / 1e3:.3f} kPa, alpha {section['alpha_deg']:.2f} deg)",
                         0.5 + 0.45 * index / len(plan["stations"]))
            inputs = dict(config["method_of_characteristics"], p_back=float(section["p"]))
            nozzle = solve_nozzle(inputs)
            path = folder / "spanwise" / f"stator_{name}_moc_result.json"
            flow.write_json(path, nozzle)
        if not nozzle.get("converged"):
            raise ValueError(f"The MoC stator section at {name} (p {section['p']:.6g} Pa) did not converge.")
        sections.append({"eta": section["eta"], "name": name, "radius_mm": section["radius_mm"],
                         "p_back": float(section["p"]), "alpha_deg": float(section["alpha_deg"]),
                         "exit_state": {key: float(nozzle["wall_final"][key][-1]) for key in ("p", "T", "rho", "M")},
                         "design_exit_mach": float(section["M"]), "moc_result": str(path)})
    summary = {"role": "stator", "law": {key: plan[key] for key in ("law", "anchor", "exponent", "sections")},
               "anchor_pressure": plan["anchor_pressure"], "annulus_mass_flow": plan["annulus_mass_flow"],
               "pressure_rise": plan["pressure_rise"], "hub_radius_mm": plan["hub_radius_mm"],
               "blade_height_mm": plan["blade_height_mm"], "sections": sections}
    flow.write_json(folder / SUMMARY, summary)
    return summary


def stator_geometry(config, summary, iterations=6, tolerance=0.002):
    """The stator summary with every section's blade data (``_stator_section``) and the 3D mass flows.

    The midspan section uses the row's blade settings. The other sections keep the midspan physical TE thickness:
    their ``r_trailing`` (template units, TE ~ r_trailing pitch / native pitch) is solved by a fixed point within
    ``tolerance`` mm, as the rotor sections keep the midspan LE.
    """
    load = lambda item: json.loads(Path(item["moc_result"]).read_text(encoding="utf-8"))
    mid = next(item for item in summary["sections"] if math.isclose(item["eta"], 0.5))
    middle = _stator_section(config, load(mid), mid)
    target = middle["trailing_edge_mm"]
    sections = []
    for section in summary["sections"]:
        if section is mid:
            sections.append(middle)
            continue
        nozzle = load(section)
        radius = float(config["blade_geometry"]["r_trailing"])
        for _ in range(iterations):
            record = _stator_section(config, nozzle, section, radius)
            if abs(record["trailing_edge_mm"] - target) < tolerance:
                break
            radius *= target / record["trailing_edge_mm"]
        else:
            record["warnings"].append(f"TE {record['trailing_edge_mm']:.4f} mm, midspan {target:.4f} mm after "
                                      f"{iterations} iterations.")
        sections.append(record)
    result = {**summary, "sections": sections}
    result.update(stator_mass_flow(config, result))
    return result


def stator_mass_flow(config, summary):
    """3D throat mass flow of the stator sections and the midspan-extrusion estimate, kg/s.

    (rho V)* is the same at every span (one inlet isentrope), so m = (rho V)* N int o(r) dr, with the throat width
    o(r) of the spline fits (o/s interpolated linearly in span between the sections, as the mesh blends them).
    The midspan estimate is (rho V)* o_mid h N, the app's 2D value.
    """
    from turbo_moc.app.design_statistics import choked_mass_flux
    inputs = config["method_of_characteristics"]
    fluid, inlet = _inlet(inputs)
    flux = choked_mass_flux(fluid, {"p": float(inlet.p), "h": float(inlet.h), "s": float(inlet.s)})
    sections = summary["sections"]
    if not all("throat_fitted_mm" in item for item in sections):
        return {"choked_mass_flux": flux}
    count = int(config["meridional_channel"]["num_blades"])
    eta = np.array([item["eta"] for item in sections])
    ratio = np.array([item["throat_fitted_mm"] / item["pitch_mm"] for item in sections])
    moc = np.array([item.get("throat_moc_mm", np.nan) / item["pitch_mm"] for item in sections])
    hub, height = summary["hub_radius_mm"], summary["blade_height_mm"]
    grid = np.linspace(0, 1, 201)
    radius = hub + grid * height
    integral = lambda values: float(np.trapezoid(2 * np.pi * radius * np.interp(grid, eta, values), radius)) * 1e-6
    mid = next(item for item in sections if math.isclose(item["eta"], 0.5))
    pitch_mid = row_pitch_mm(config, mid["radius_mm"])
    return {"choked_mass_flux": flux, "throat_mass_flow": flux * integral(ratio),
            "throat_mass_flow_moc": flux * integral(moc) if np.all(np.isfinite(moc)) else None,
            "midspan_extrusion_mass_flow": flux * mid["throat_fitted_mm"] / mid["pitch_mm"] * pitch_mid * height
            * count * 1e-6}


def _rotor_edges(rotor, pitch):
    """Physical LE and TE thickness [mm] of a rotor section placed at the row pitch ``pitch`` [mm]."""
    from turbo_moc.core.unique_incidence import leading_edge
    half, _ = leading_edge(rotor)
    return 2 * half * pitch, 2 * float(rotor["blade"]["te_radius"]) * pitch / float(rotor["pitch"])


def _rotor_record(config, station, rotor, design):
    """Section record of a designed rotor section (physical mm at the row pitch 2 pi r / N)."""
    from turbo_moc.app.blade_counts import native_passage
    from turbo_moc.core.rotor_starting import starting_check
    pitch = row_pitch_mm(config, station["radius_mm"])
    native = native_passage(config, rotor)
    natural = native["pitch"] / native["chord"]
    leading, trailing = _rotor_edges(rotor, pitch)
    check = starting_check(rotor)
    return {"eta": station["eta"], "name": station["name"], "radius_mm": station["radius_mm"], "U": station["U"],
            "M_rel": station["triangle"]["M_rel"], "beta_rel_deg": station["triangle"]["beta_rel_deg"],
            "M_lower": float(design["M_lower"]), "M_upper": float(design["M_upper"]),
            "le_te_ratio": float(design["le_te_ratio"]), "incidence": float(rotor.get("incidence", 0.0)),
            "beta_metal_in": float(rotor["beta_inlet"]), "beta_out": float(rotor["beta_outlet"]),
            "M_outlet": float(rotor["M_outlet"]), "pitch_mm": pitch, "pitch_chord": natural,
            "chord_mm": pitch / natural, "leading_edge_mm": leading, "trailing_edge_mm": trailing,
            "starting_margin": float(check["margin"]), "starts": bool(check["starts"]),
            "kantrowitz_ratio": float(check["kantrowitz_ratio"]), "throat_ratio": float(check["throat_ratio"]),
            # The unique-incidence solve reports a failure (zero incidence used) here, not as a Python warning
            "warnings": list((rotor.get("unique_incidence") or {}).get("warnings", []))}


def rotor_section(config, station, mid_rotor, progress=None, iterations=6, tolerance=0.002):
    """Vortex rotor section at one spanwise station, with the midspan rotor's physical LE thickness.

    The LE closure scales with pitch / le_te_ratio; ``le_te_ratio`` is solved (fixed point, LE ~ 1 / ratio) so that
    the LE equals the midspan one within ``tolerance`` mm, starting from ratio_mid r / r_mid.
    """
    from turbo_moc.workflows.rotor import design_rotor
    source = config["rotor_source"]["spanwise"]
    mid_station = next(item for item in source["stations"] if math.isclose(item["eta"], 0.5))
    design = deepcopy(config["rotor_design"])
    triangle = station["triangle"]
    for name in ("inlet_property_pair", "inlet_property_1", "inlet_property_2", "Q0_rel"):
        design.pop(name, None)
    design.update(P0_rel=triangle["P0_rel"], T0_rel=triangle["T0_rel"], M_inlet=triangle["M_rel"],
                  beta_inlet=triangle["beta_rel_deg"], outlet_condition="pressure", p_back=source["outlet_pressure"])
    if math.isfinite(triangle.get("Q0_rel", float("nan"))):
        design["Q0_rel"] = triangle["Q0_rel"]
    design.update(source["wall_mach"].get(station["name"], {}))
    pitch = row_pitch_mm(config, station["radius_mm"])
    target, _ = _rotor_edges(mid_rotor, row_pitch_mm(config, mid_station["radius_mm"]))
    ratio = float(design["le_te_ratio"]) * station["radius_mm"] / mid_station["radius_mm"]
    for _ in range(iterations):
        design["le_te_ratio"] = ratio
        rotor = design_rotor(design, progress)
        leading, _ = _rotor_edges(rotor, pitch)
        if abs(leading - target) < tolerance:
            break
        ratio *= leading / target
    else:
        warnings.warn(f"Rotor section {station['name']}: LE {leading:.4f} mm, midspan {target:.4f} mm after "
                      f"{iterations} iterations.", RuntimeWarning, stacklevel=2)
    return rotor, _rotor_record(config, station, rotor, design)


def design_rotor_sections(config, mid_rotor, folder, progress=None):
    """Vortex rotor sections of a rotor job (the midspan one is ``mid_rotor``); writes and returns the summary."""
    from turbo_moc.app import workflow as flow
    source = config["rotor_source"]["spanwise"]
    folder = Path(folder)
    (folder / "spanwise").mkdir(exist_ok=True)
    sections = []
    for index, station in enumerate(source["stations"]):
        if math.isclose(station["eta"], 0.5):
            record = _rotor_record(config, station, mid_rotor, config["rotor_design"])
            record["rotor_result"] = str(folder / "rotor_result.json")
        else:
            if progress:
                progress(f"Spanwise rotor section {station['name']} (r {station['radius_mm']:.2f} mm, "
                         f"M_rel {station['triangle']['M_rel']:.3f}, beta {station['triangle']['beta_rel_deg']:.2f} "
                         "deg)", 0.4 + 0.5 * index / len(source["stations"]))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rotor, record = rotor_section(config, station, mid_rotor, progress)
            record["warnings"] += [str(item.message) for item in caught]
            path = folder / "spanwise" / f"rotor_{station['name']}_result.json"
            flow.write_json(path, rotor)
            record["rotor_result"] = str(path)
        sections.append(record)
    summary = {"role": "rotor", "law": {key: source[key] for key in ("law", "anchor", "sections")},
               "outlet_pressure": source["outlet_pressure"], "omega": source["omega"], "sections": sections}
    flow.write_json(folder / SUMMARY, summary)
    return summary


def read_summary(folder):
    """The ``spanwise_sections.json`` of a job folder, or None."""
    path = Path(folder) / SUMMARY
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def mesh_profiles(summary):
    """Section entries for ``meshing.section_morph`` (hub, midspan and tip sections), or None."""
    if not summary:
        return None
    by_name = {item["name"]: item for item in summary["sections"]}
    if not {"hub", "mid", "tip"} <= set(by_name):
        return None
    if summary["role"] == "rotor":
        return {name: by_name[name]["rotor_result"] for name in ("hub", "mid", "tip")}
    if not all("pitch_chord" in by_name[name] for name in ("hub", "mid", "tip")):
        raise ValueError("Stator mesh profiles need the section geometry (stator_geometry).")
    return {name: {"moc_result": by_name[name]["moc_result"], "metal_angle_out": by_name[name]["alpha_deg"],
                   "pitch_chord": by_name[name]["pitch_chord"]} for name in ("hub", "mid", "tip")}


def checks(summary):
    """Readable problems of the designed sections: manufacturing edges, starting, throat fit, convergence."""
    from turbo_moc.geometry.manufacturing import MIN_EDGE, MIN_STATOR_LE, TOLERANCE
    messages = []
    for item in (summary or {}).get("sections", []):
        label = f"{summary['role']} {item['name']} section"
        limits = item.get("limits_mm") or {"leading_edge": MIN_STATOR_LE if summary["role"] == "stator" else MIN_EDGE,
                                           "trailing_edge": MIN_EDGE}
        for key, title in (("leading_edge", "leading edge"), ("trailing_edge", "trailing edge")):
            if item[f"{key}_mm"] < limits[key] * (1 - TOLERANCE):
                messages.append(f"{label}: {title} {item[f'{key}_mm']:.3g} mm is below {limits[key]:g} mm")
        if summary["role"] == "rotor" and not item["starts"]:
            messages.append(f"{label}: starting margin {item['starting_margin']:.3f} < 1 (Kantrowitz)")
        if summary["role"] == "stator" and abs(item.get("throat_fit_error", 0.0)) > 0.005:
            messages.append(f"{label}: spline throat {100 * item['throat_fit_error']:+.2f} % off the MoC throat")
        messages += [f"{label}: {text}" for text in item.get("warnings", []) if "off the MoC throat" not in text]
    return messages
