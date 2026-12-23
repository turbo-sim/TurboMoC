"""Geometry source: blade construction and periodic passage placement.

Sections: input validation; spline construction; clearance and placement;
blade assembly. Matplotlib views live in ../visualization/geometry_mpl.py;
Gmsh operations live in ../meshing/mesh_2d.py.

Coordinates are millimetres: x is pitchwise, y is axial, flow toward -y.
The reference is the integrated convergent metal-angle law followed by the
straight planar MoC symmetry-axis direction, translated to the fitted LE.
It is a construction camberline, not a recovered mean-thickness blade line.
The joins are tangent-continuous (G1); curvature continuity is not imposed.
"""

import numpy as np
from scipy.interpolate import BSpline

from turbo_moc.geometry.periodic_boundaries import (
    PERIODIC_METHODS,
    build_curvilinear_flow_domain,
    validate_periodic_method,
)
from turbo_moc.geometry.stator_blade import parametrize_stator
from ..visualization.geometry_mpl import draw_domain, plot_construction, plot_flow_domain


# =============================================================================
# 1. Geometry defaults and input validation
# All sampled curves and spline control points use millimetres.
# =============================================================================


DEFAULTS = {
    "inlet_extension_type": "bspline",
    "outlet_extension_type": "straight",
    "inlet_axial_tangent": 0.35,
    "inlet_blade_tangent": 0.35,
    "outlet_blade_tangent": 0.35,
    "outlet_axial_tangent": 0.35,
    "num_points": 200,
}


def validate_flow_domain_settings(settings):
    """Validate extension types, dimensionless handles, and sampling resolution."""
    options = DEFAULTS | settings
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown passage.smooth settings: {sorted(unknown)}")
    for side in ("inlet", "outlet"):
        if options[f"{side}_extension_type"] not in ("bspline", "straight"):
            raise ValueError(f"flow_domain.{side}_extension_type must be bspline or straight.")
    for key in DEFAULTS.keys() - {"num_points", "inlet_extension_type", "outlet_extension_type"}:
        value = options[key]
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"passage.smooth.{key} must be in (0, 1).")
    count = options["num_points"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 3:
        raise ValueError("passage.smooth.num_points must be an integer >= 3.")
    return options


def metal_direction(angle):
    """Unit downstream tangent for a signed metal angle in degrees."""
    beta = np.deg2rad(angle)
    if not np.isfinite(beta) or abs(beta) >= np.pi / 2:
        raise ValueError("Metal angles must be finite and strictly between -90 and 90 degrees.")
    return np.array([np.sin(beta), -np.cos(beta)])


# =============================================================================
# 2. Passage extension splines and curvilinear periodic domain construction
# Build the reference curve first; periodic sides are separated by one pitch.
# =============================================================================


def cubic_blend(start, end, tangent_start, tangent_end,
                length_start, length_end, num_points=200):
    """Return samples, control points, and a clamped degree-3 B-spline.

    The four-control-point spline is also a cubic Bezier curve. Endpoint
    derivatives are 3*(P1-P0) and 3*(P3-P2), so handle lengths control the
    rate of turning independently at each end. Lengths are in mm.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    directions = np.asarray([tangent_start, tangent_end], float)
    norms = np.linalg.norm(directions, axis=1)
    if (start.shape != (2,) or end.shape != (2,) or directions.shape != (2, 2)
            or not np.isfinite([start, end, *directions]).all()
            or np.any(norms == 0)):
        raise ValueError("Blend endpoints and nonzero tangents must be finite 2D vectors.")
    if not np.isfinite([length_start, length_end]).all() or min(length_start, length_end) <= 0:
        raise ValueError("Blend handle lengths must be finite and positive.")
    directions /= norms[:, None]
    controls = np.array([start, start + length_start * directions[0],
                         end - length_end * directions[1], end])
    # Descending control-point y guarantees a downstream, non-folding curve.
    if np.any(np.diff(controls[:, 1]) > 0):
        raise ValueError("Blend handles overlap axially; reduce the tangent proportions.")
    spline = BSpline([0, 0, 0, 0, 1, 1, 1, 1], controls, 3)
    return spline(np.linspace(0, 1, num_points)), controls, spline


def extension_curve(start, end, tangent_start, tangent_end,
                    length_start, length_end, num_points, *, kind, side):
    """Smooth blend or tangent-aligned straight line to the same axial cap.

    Straight extensions preserve the blade-reference tangent and cap y,
    allowing the pitchwise cap position to change. Handles apply only to blends.
    """
    if kind == "bspline":
        return cubic_blend(start, end, tangent_start, tangent_end,
                           length_start, length_end, num_points)
    if kind != "straight":
        raise ValueError("Extension type must be bspline or straight.")
    start, end = np.array(start, float), np.array(end, float)
    tangent = np.asarray(tangent_end if side == "inlet" else tangent_start, float)
    travel = (end[1] - start[1]) / tangent[1]
    if side == "inlet":
        start = end - travel * tangent
    else:
        end = start + travel * tangent
    controls = np.array([start, end])
    spline = BSpline([0, 0, 1, 1], controls, 1)
    return spline(np.linspace(0, 1, num_points)), controls, spline


def generate_flow_domain(
    blade,
    wall=None,
    *,
    inlet_chords,
    outlet_chords,
    smooth=None,
    periodic_method="curvature",
    section_scales=None,
    max_inlet_lead_mm=None,
):
    """Build intrinsically centered curvilinear periodic boundaries and flat caps.

    Delegates to :func:`build_curvilinear_flow_domain` using either the
    curvature-optimized corridor (``"curvature"``, default) or the closed-form
    Euclidean medial spline (``"euclidean"``). ``wall`` is retained as an
    optional unused parameter for caller compatibility.
    """
    return build_curvilinear_flow_domain(
        blade,
        inlet_chords=inlet_chords,
        outlet_chords=outlet_chords,
        smooth=smooth,
        periodic_method=periodic_method,
        section_scales=section_scales,
        max_inlet_lead_mm=max_inlet_lead_mm,
    )


# =============================================================================
# 3. Geometric distances, containment, and automatic placement
# These checks operate on sampled geometry independently of Gmsh.
# =============================================================================


def blade_contour(blade):
    """Return the closed fitted blade, including its trailing-edge arc."""
    body = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    arc = np.column_stack((blade["trailing_edge"]["x"], blade["trailing_edge"]["y"]))
    # Match the arc orientation to the end of the fitted body.
    if len(arc) and np.linalg.norm(body[-1] - arc[-1]) < np.linalg.norm(body[-1] - arc[0]):
        arc = arc[::-1]
    points = np.vstack((body, arc, body[:1]))
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]]
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("A finite closed blade contour is required.")
    return points


def _positive(value, name, zero=False):
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")


def _count(value, name, minimum=20):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def resample_curve(points, count):
    """Uniform arclength samples of a polyline."""
    points = np.asarray(points, float)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(lengths) > 1e-12]
    stations = np.linspace(0, lengths[-1], count)
    return np.column_stack([np.interp(stations, lengths[keep], points[keep, axis])
                            for axis in (0, 1)])


def point_segment_distances(points, polyline):
    """Shortest distance and nearest point on polyline for every input point."""
    starts, edges = polyline[:-1], np.diff(polyline, axis=0)
    length2 = np.sum(edges * edges, axis=1)
    valid = length2 > 1e-20
    starts, edges, length2 = starts[valid], edges[valid], length2[valid]
    delta = points[:, None, :] - starts[None, :, :]
    fraction = np.clip(np.einsum("ijk,jk->ij", delta, edges) / length2, 0, 1)
    nearest = starts[None, :, :] + fraction[:, :, None] * edges[None, :, :]
    distance2 = np.sum((points[:, None, :] - nearest) ** 2, axis=2)
    index = np.argmin(distance2, axis=1)
    return np.sqrt(distance2[np.arange(len(points)), index]), nearest[np.arange(len(points)), index]


def _pair_clearance(blade_points, boundary):
    """Check both sampling directions to resolve endpoint/interior minima."""
    first, first_nearest = point_segment_distances(blade_points, boundary)
    second, second_nearest = point_segment_distances(boundary, blade_points)
    i, j = np.argmin(first), np.argmin(second)
    if first[i] <= second[j]:
        return float(first[i]), np.array([blade_points[i], first_nearest[i]])
    return float(second[j]), np.array([second_nearest[j], boundary[j]])


def _domain(reference, pitch):
    left = reference - [pitch / 2, 0.]
    right = reference + [pitch / 2, 0.]
    return {"passage_reference": reference, "periodic_left": left, "periodic_right": right,
            "inlet": np.array([left[0], right[0]]), "outlet": np.array([left[-1], right[-1]])}


def assess_clearance(blade, domain, *, clearance_samples=600,
                     inflation_thickness=0., transition_clearance=0.):
    """Report Euclidean gaps, containment, and protected-envelope feasibility.

    The envelope is the contour dilated by inflation + transition distance.
    Comparing boundary-to-contour distances avoids unreliable normal offsets
    around the rounded LE. Neighbor overlap is checked against blade + pitch.
    """
    _count(clearance_samples, "clearance_samples")
    _positive(inflation_thickness, "inflation_thickness", zero=True)
    _positive(transition_clearance, "transition_clearance", zero=True)
    contour = resample_curve(blade_contour(blade), clearance_samples)
    reference = domain["passage_reference"][::-1]
    center_x = np.interp(contour[:, 1], reference[:, 1], reference[:, 0])
    horizontal_margin = blade["pitch"] / 2 - np.abs(contour[:, 0] - center_x)
    result = {}
    for side in ("left", "right"):
        boundary = resample_curve(domain[f"periodic_{side}"], clearance_samples)
        gap, pair = _pair_clearance(contour, boundary)
        result[f"{side}_clearance"] = gap
        result[f"{side}_closest_pair"] = pair
    required = inflation_thickness + transition_clearance
    neighbor_gap, _ = _pair_clearance(contour, contour + [blade["pitch"], 0.])
    result.update(
        minimum_clearance=min(result["left_clearance"], result["right_clearance"]),
        contained=bool(np.min(horizontal_margin) > 0),
        required_clearance=required, neighbor_gap=neighbor_gap,
        neighbor_envelopes_overlap=bool(neighbor_gap < 2 * required),
    )
    result["target_met"] = result["contained"] and result["minimum_clearance"] >= required - 1e-6
    return result


# =============================================================================
# 4. Blade and passage assembly
# Regenerate the fitted blade and construction curves from a nozzle solution.
# =============================================================================


def xy(surface):
    """Convert a package surface dictionary to an (N, 2) array in mm."""
    return np.column_stack((surface["x"], surface["y"]))


def build_geometry(nozzle, config):
    """Rebuild the blade and periodic passage from the current parameters."""
    wall = nozzle["wall_final"]
    if not nozzle["converged"] or len(wall["x"]) < 2:
        raise RuntimeError("The nozzle design did not converge to a usable wall.")
    blade = parametrize_stator(wall["x"], wall["y"], nozzle=nozzle, **config["blade"])
    passage = config["passage"]
    flow_domain = generate_flow_domain(
        blade,
        wall,
        inlet_chords=passage["inlet_chords"],
        outlet_chords=passage["outlet_chords"],
        smooth=passage.get("smooth", {}),
        periodic_method=passage.get("periodic_method", "curvature"),
    )

    # The full parametrization concatenates the integrated convergent curve,
    # the MoC wall, and a three-point trailing-edge connector into suction.
    # Extract that actual construction curve rather than integrating it again.
    # It is called 'camberline' internally, but forms the convergent suction
    # surface, not the mean-thickness line of the final fitted solid blade.
    n_convergent = len(blade["suction"]["x"]) - len(wall["x"]) - 3
    if n_convergent < 2:
        raise RuntimeError("Unexpected stator suction-surface layout.")
    curves = flow_domain | {
        "blade_curve": xy(blade["blade_curve"]),
        "trailing_edge": xy(blade["trailing_edge"]),
        "suction": xy(blade["suction"]),
        "pressure": xy(blade["pressure"]),
        "control_points": np.asarray(blade["control_points"]),
        "construction_camberline": xy(blade["suction"])[:n_convergent],
    }
    if not all(np.isfinite(points).all() for points in curves.values() if isinstance(points, np.ndarray)):
        raise RuntimeError("The stator geometry contains non-finite coordinates.")
    return blade, curves
