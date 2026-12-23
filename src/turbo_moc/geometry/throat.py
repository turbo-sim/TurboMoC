"""Geometric throat of a blade row: the narrowest width between a blade and its neighbour one pitch away.

One function for every place that needs the throat of the FINAL blade geometry (IMPROVEMENTS items 3, 4 and 5):
the stator mass flow (item 3), the check of the fitted B-spline against the MoC throat (item 4) and the chord
after control-point edits (item 5).

The minimum distance between two non-crossing polylines is reached at a vertex of one of them, so the
vertex-to-segment distances in both directions give it exactly for the polylines. A sampled blade outline
(``blade_curve``, 500 points) still differs from its B-spline by the chord sag h^2 / (8 R), a few percent of a
thin throat, so when the blade carries its B-spline (``control_points`` and ``knots``) the throat is refined on the
spline itself, in a window around the polyline minimum.
"""
import numpy as np
from scipy.interpolate import BSpline

DEGREE = 3


def _outline(blade):
    curve = blade["blade_curve"]
    return np.column_stack([np.asarray(curve["x"], dtype=float), np.asarray(curve["y"], dtype=float)])


def _point_segment(points, start, end):
    """Distances from every point to every segment, and the closest points on the segments."""
    edge = end - start                                                     # (m, 2)
    length2 = np.maximum(np.sum(edge ** 2, axis=1), 1e-300)
    t = np.clip(np.einsum("pmk,mk->pm", points[:, None, :] - start[None], edge) / length2, 0.0, 1.0)
    closest = start[None] + t[..., None] * edge[None]                     # (p, m, 2)
    return np.linalg.norm(points[:, None, :] - closest, axis=2), closest


def polyline_distance(a, b):
    """Minimum distance between two polylines (n x 2, m x 2), with the two closest points."""
    best = (np.inf, None, None)
    for points, line, swap in ((a, b, False), (b, a, True)):
        distance, closest = _point_segment(points, line[:-1], line[1:])
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        if distance[i, j] < best[0]:
            pair = (points[i], closest[i, j])
            best = (float(distance[i, j]), *(pair[::-1] if swap else pair))
    return best


def _spline(blade):
    control = np.asarray(blade.get("control_points", []), dtype=float)
    knots = np.asarray(blade.get("knots", []), dtype=float)
    if control.ndim != 2 or len(knots) != len(control) + DEGREE + 1:
        return None
    return BSpline(knots, control, DEGREE), (knots[DEGREE], knots[-DEGREE - 1])


def _local_samples(spline, domain, point, window, count=4000):
    """Dense spline samples within ``window`` of ``point`` (a contiguous parameter interval)."""
    u = np.linspace(*domain, 20000)
    xy = spline(u)
    near = np.flatnonzero(np.linalg.norm(xy - point, axis=1) < window)
    if near.size == 0:
        return None
    u_local = np.linspace(u[max(near.min() - 1, 0)], u[min(near.max() + 1, len(u) - 1)], count)
    return spline(u_local)


def cascade_throat(blade, pitch_vector=None, refine=True):
    """Throat of a linear cascade of ``blade``: the narrowest width between its outline and the neighbour.

    ``pitch_vector`` is the translation from the blade to its neighbour; the default is ``(pitch, 0)``, the
    pitchwise x axis of the stator blade frame (``geometry.stator_blade``). Returns ``width`` and the two closest
    points ``point`` (on the blade) and ``neighbour_point`` (on the neighbour), in the blade's units.
    """
    shift = np.array([blade["pitch"], 0.0] if pitch_vector is None else pitch_vector, dtype=float)
    outline = _outline(blade)
    width, point, neighbour_point = polyline_distance(outline, outline + shift)
    spline = _spline(blade) if refine else None
    if spline is not None:
        curve, domain = spline
        window = 4 * float(np.max(np.linalg.norm(np.diff(outline, axis=0), axis=1)))
        own = _local_samples(curve, domain, point, window)
        other = _local_samples(curve, domain, neighbour_point - shift, window)
        if own is not None and other is not None:
            fine = polyline_distance(own, other + shift)
            if fine[0] <= width:
                width, point, neighbour_point = fine
    return {"width": float(width), "point": np.asarray(point, dtype=float),
            "neighbour_point": np.asarray(neighbour_point, dtype=float)}


def moc_throat_width(blade):
    """Throat width the MoC passage prescribes for ``blade``, before the B-spline fit.

    The pressure side of a stator blade is the mirrored MoC wall shifted by one pitch, so the passage partner of
    its suction-side throat point is its own pressure-side throat point shifted back by one pitch (forward when
    the blade is mirrored, which negates the pitchwise x). Without a ``pressure_throat_point`` the MoC throat is
    ``throat_opening`` (``semi``: the half nozzle) or twice it (``full``: the symmetric nozzle).
    """
    if "pressure_throat_point" not in blade:
        return float(blade["throat_opening"])
    sign = -1.0 if blade.get("mirror") else 1.0
    suction = np.array([blade["throat_point"]["x"], blade["throat_point"]["y"]], dtype=float)
    pressure = np.array([blade["pressure_throat_point"]["x"], blade["pressure_throat_point"]["y"]], dtype=float)
    return float(np.linalg.norm(suction - (pressure - sign * np.array([blade["pitch"], 0.0]))))
