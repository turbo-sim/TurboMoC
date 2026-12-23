"""Manufacturing limits of placed blades, in mm (IMPROVEMENTS item 6).

Every blade, 2D tests included, has LE and TE thicknesses of at least ``MIN_EDGE`` (Andrea, 2026-12-03); a stator LE
is round and at least ``MIN_STATOR_LE`` thick (2026-12-23). The edges are read from what each generator stores, on the
blade as placed in the machine (after the chord scaling), so no thickness is re-measured on a sampled polyline:

- vortex-family rotors: ``blade.le_radius`` / ``blade.te_radius`` (half the closed gaps; a sharp wedge LE reads the
  gap the closure bridges, as ``core.unique_incidence.leading_edge``), scaled by natural pitch / solver pitch;
- stators: TE thickness ``2 r_trailing``; LE thickness ``le_thickness`` for the passage parametrizations, otherwise the
  nose diameter 2 / kappa at the most upstream point of the B-spline (exact for a round nose, conservative for an
  elliptic one).

The check reports; it does not change a blade. An edge counts as below its limit when it is more than
``TOLERANCE`` (2 %) under it. ``check`` returns the violated limits as readable messages and, with
``warn``, emits them as ``ManufacturingWarning``.
"""

import warnings

import numpy as np

MIN_EDGE = 0.5        # mm, LE and TE thickness of every blade
MIN_STATOR_LE = 1.0   # mm, round stator LE
# Relative tolerance on the limits: rotors designed to a 0.5 mm LE/TE measure 0.496-0.498 mm here (11 stored TurboExpo
# stages, 2026-12-23), because their design scripts set the edge on a chord reference 0.4-0.8 % off the placed one.
TOLERANCE = 0.02


class ManufacturingWarning(UserWarning):
    """A placed blade has an edge thinner than the manufacturing limit."""


def _nose_diameter(blade, samples=20001):
    """2 / curvature at the most upstream point (max y; flow towards -y) of the stator B-spline, in its units."""
    from scipy.interpolate import BSpline
    knots, control = np.asarray(blade["knots"], dtype=float), np.asarray(blade["control_points"], dtype=float)
    degree = len(knots) - len(control) - 1
    spline = BSpline(knots, control, degree)
    u = np.linspace(knots[degree], knots[-degree - 1], samples)
    points, first, second = spline(u), spline(u, 1), spline(u, 2)
    curvature = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / np.linalg.norm(first, axis=1) ** 3
    i = int(np.argmax(points[:, 1]))
    return float(2.0 / max(curvature[i], 1e-300))


def stator_edges(blade):
    """LE and TE thickness [mm] of a placed stator blade (``design.blade``), with the limits that apply."""
    leading = (float(blade["le_thickness"]) if "le_thickness" in blade else _nose_diameter(blade))
    return {"leading_edge": leading, "trailing_edge": 2.0 * float(blade["r_trailing"]),
            "limits": {"leading_edge": MIN_STATOR_LE, "trailing_edge": MIN_EDGE},
            "leading_edge_measure": "LE thickness" if "le_thickness" in blade else "nose diameter (2 / curvature)"}


def rotor_edges(rotor_result, placed_blade):
    """LE and TE thickness [mm] of a placed rotor blade, or None when the result stores no edge radii."""
    from turbo_moc.core.unique_incidence import leading_edge
    blade = rotor_result.get("blade") or {}
    if "te_radius" not in blade or "natural_pitch" not in placed_blade:
        return None
    pitch = float(rotor_result["pitch"])
    scale = float(placed_blade["natural_pitch"]) / pitch          # solver units -> mm (geometry.rotor_blade)
    half, _ = leading_edge(rotor_result)
    return {"leading_edge": 2.0 * half * pitch * scale, "trailing_edge": 2.0 * float(blade["te_radius"]) * scale,
            "limits": {"leading_edge": MIN_EDGE, "trailing_edge": MIN_EDGE}, "leading_edge_measure": "LE thickness"}


def check(edges, label, warn=False):
    """Messages for the edges below their limits (empty when the blade is manufacturable)."""
    if edges is None:
        return []
    names = {"leading_edge": "leading edge", "trailing_edge": "trailing edge"}
    messages = [f"{label}: {names[key]} {edges[key]:.3g} mm is below the manufacturing limit {limit:g} mm"
                for key, limit in edges["limits"].items() if edges[key] < limit * (1 - TOLERANCE)]
    if warn:
        for message in messages:
            warnings.warn(message, ManufacturingWarning, stacklevel=2)
    return messages
