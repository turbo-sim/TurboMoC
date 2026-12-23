"""Adapt the unchanged vortex solver to the common conformal blade geometry.

The solver's x is downstream and y is tangential. The shared numerical chart
uses q = (y, -x), with clockwise tangential angle and downstream-negative q_y.
Only a similarity transform is applied to the blade. Annular pitch comes from
the blade count; a linear cascade preserves the solver's natural pitch/chord.
"""

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from turbo_moc.geometry import passage_2d as planar
from turbo_moc.configuration.flow_domain import to_flat
from turbo_moc.geometry.blade_row import Design, require_containment
from .flow_interfaces import apply_interfaces
from .linear_cascade import LinearCascadeDefinition, LinearCascadeMapping
from .meridional_channel import MeridionalChannel, geometry_from_machine, validate_machine


def _spline(points, tangents=None):
    """Interpolate a solver boundary segment without smoothing away its shape."""
    points = np.asarray(points, dtype=float)
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, distance > 1e-12]]
    if len(points) < 2:
        return None
    arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    degree = min(3, len(points) - 1)
    # Analytic flow directions give tangent joins at both edge fillets. Tiny
    # tangent discontinuities from unconstrained fitting can invert Gmsh's
    # first inflation cells even when the displayed polygon looks smooth.
    boundary = (None if degree != 3 or tangents is None else
                ([(1, arclength[-1] * tangents[0])], [(1, arclength[-1] * tangents[1])]))
    return make_interp_spline(arclength / arclength[-1], points, k=degree, bc_type=boundary)


def _boundary_splines(result, points):
    """Retain the pressure/TE/stub/suction/stub/LE joins from the solver.

    A sharp (wedge) leading edge is kept as two straight segments meeting at its tip.

    Fitting the entire closed contour as one spline can ring at the joins.
    Separate interpolants preserve the solver's explicitly constructed edges
    and allow Gmsh to share exactly the same endpoint at each join.
    """
    lower, upper = len(result["blade_lower"]["x"]), len(result["blade_upper"]["x"])
    arc = int(result["num_points"])
    lengths = (lower, arc, 2, upper, 2, arc)
    if sum(lengths) - 5 != len(points):
        raise ValueError("Unexpected vortex blade boundary layout; cannot transfer its CAD safely.")
    incoming = planar.metal_direction(result["beta_inlet"])
    outgoing = planar.metal_direction(result["beta_outlet"])
    directions = ((incoming, outgoing), (outgoing, -outgoing),
                  (-outgoing, -outgoing), (-outgoing, -incoming),
                  (-incoming, -incoming), (-incoming, incoming))
    breaks = result["blade"].get("le_breaks") or []
    if not breaks and result["blade"].get("le_radius", 1.0) == 0.0:
        breaks = [None]
    splines, start = [], 0
    for index, (count, tangents) in enumerate(zip(lengths, directions)):
        segment = points[start:start + count]
        if breaks and index == len(lengths) - 1:
            cuts = [int(np.argmin(segment @ incoming))] if breaks == [None] else breaks
            bounds = [0, *cuts, len(segment) - 1]
            for part_index, (low, high) in enumerate(zip(bounds[:-1], bounds[1:])):
                part = segment[low:high + 1]
                degree = 3 if len(cuts) == 2 and part_index == 1 else 1
                splines.append(make_interp_spline(np.linspace(0, 1, len(part)), part, k=degree))
        else:
            spline = _spline(segment, tangents)
            if spline is not None:
                splines.append(spline)
        start += count - 1
    return splines


def _section_splines(result, points):
    """Geometry-only reaction section: one spline from the pressure-side TE round the nose to the suction-side TE
    (the square-root NACA nose is smooth), and the straight trailing-edge cut back to the start."""
    sides = len(result["blade_lower"]["x"]) + len(result["blade_upper"]["x"]) - 1
    if len(points) != sides + 1:
        raise ValueError("Unexpected reaction blade boundary layout; cannot transfer its CAD safely.")
    body = _spline(points[:sides])
    cut = make_interp_spline([0., 1.], points[sides - 1:sides + 1], k=1)
    return [body, cut]


def _flow_domain(blade, settings, *, section_scales=None, max_inlet_lead_mm=None):
    """Build rotor curvilinear periodics using the shared flow-domain engine."""
    flat = to_flat(settings)
    smooth = {key: flat[key] for key in planar.DEFAULTS if key in flat}
    return planar.generate_flow_domain(
        blade,
        inlet_chords=flat["inlet_chords"],
        outlet_chords=flat["outlet_chords"],
        smooth=smooth,
        periodic_method=flat.get("periodic_method", "curvature"),
        section_scales=section_scales,
        max_inlet_lead_mm=max_inlet_lead_mm,
    )


def build_rotor_design(rotor_result, config):
    """Return a canonical Design from one completed vortex-flow blade solution.

    Solver lengths may be metres or sonic-radius units: the common chord
    normalization removes that scale. No thermodynamic or vortex calculations
    are repeated during geometry, span mapping, or mesh generation.
    """
    dimensions = config["meridional_channel"]
    validate_machine(dimensions)
    native = planar.xy(rotor_result["blade"])
    if len(native) < 6 or not np.isfinite(native).all() or not np.allclose(native[0], native[-1]):
        raise ValueError("A finite, closed vortex rotor blade is required.")
    q = np.column_stack((native[:, 1], -native[:, 0]))
    chord = np.ptp(q[:, 1])
    if chord <= 0 or rotor_result["pitch"] <= 0:
        raise ValueError("The vortex rotor must have positive chord and pitch.")
    origin = q[np.argmax(q[:, 1])]
    if "axial_chord" in rotor_result:  # Geometry-only sections declare their camberline chord and leading edge
        chord = float(rotor_result["axial_chord"])
        x0, y0 = rotor_result.get("leading_edge_point", (native[:, 0].min(), 0.))
        origin = np.array([y0, -x0])
    if dimensions["type"] == "linear":
        scale = dimensions["meridional_chord"] / chord
        mapping = LinearCascadeMapping(LinearCascadeDefinition(
            dimensions["meridional_chord"], dimensions["blade_height"],
            float(rotor_result["pitch"] * scale)))
    else:
        mapping = MeridionalChannel(geometry_from_machine(dimensions))
        scale = mapping.reference_chord / chord
    q = (q - origin) * scale
    splines = (_section_splines(rotor_result, q) if rotor_result.get("section_layout") == "le_wrap_te_cut"
               else _boundary_splines(rotor_result, q))
    # Display/clearance use the same spline geometry transferred to Gmsh.
    sampled = np.vstack([spline(np.linspace(0, 1, max(8, len(spline.c) * 3)))[:-1]
                         for spline in splines] + [splines[0](np.array([0.]))])
    blade = {
        "provider": "vortex_rotor", "pitch": mapping.pitch,
        "natural_pitch": float(rotor_result["pitch"] * scale),
        "boundary_splines": splines,
        "blade_curve": {"x": sampled[:, 0].tolist(), "y": sampled[:, 1].tolist()},
        "trailing_edge": {"x": [], "y": []},
        "metal_angle_in": float(rotor_result["beta_inlet"]),
        "metal_angle_out": float(rotor_result["beta_outlet"]),
    }
    assembly = config.get("assembly", {})
    interfaces = assembly.get("interfaces") or {}
    section_scales = (
        None if getattr(mapping, "is_linear", False)
        else tuple(float(mapping.section_scale(e)) for e in (0.0, 0.5, 1.0))
    )
    max_inlet_lead_mm = 0.0 if "inlet" in interfaces else None
    curves = _flow_domain(
        blade, config["flow_domain"],
        section_scales=section_scales, max_inlet_lead_mm=max_inlet_lead_mm,
    )
    curves.update(blade_curve=planar.xy(blade["blade_curve"]), trailing_edge=np.empty((0, 2)))
    curves = apply_interfaces(mapping, blade, curves, assembly, config["flow_domain"], .5)
    require_containment(blade, curves)
    design = Design(mapping, blade, curves, assembly, config["flow_domain"])
    design.section(0.)
    design.section(1.)
    return design
