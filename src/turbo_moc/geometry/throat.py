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
from scipy.spatial import cKDTree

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


def _candidates(points, line):
    """Points and segments of ``line`` that can hold the minimum point-to-segment distance (exact pruning).

    The nearest-vertex distance D bounds the minimum from above, and a point within D of a segment lies within
    D + L of one of its end vertices (L the longest segment). So only points with a vertex within D + L can be the
    closest, and only segments ending at such vertices can be the closest segment. The all-pairs step then runs on
    these few instead of on every pair (4000 x 4000 for the spline refinement).
    """
    tree = cKDTree(line)
    vertex_distance = tree.query(points)[0]
    reach = (vertex_distance.min() + np.max(np.linalg.norm(np.diff(line, axis=0), axis=1))) * (1 + 1e-9)
    keep = np.flatnonzero(vertex_distance <= reach)
    vertices = np.unique(np.concatenate([np.asarray(v, dtype=int) for v in tree.query_ball_point(points[keep], reach)]))
    segments = np.unique(np.concatenate([vertices - 1, vertices]))
    return keep, segments[(segments >= 0) & (segments < len(line) - 1)]


def polyline_distance(a, b):
    """Minimum distance between two polylines (n x 2, m x 2), with the two closest points."""
    best = (np.inf, None, None)
    for points, line, swap in ((a, b, False), (b, a, True)):
        keep, segments = _candidates(points, line)
        points = points[keep]
        distance, closest = _point_segment(points, line[segments], line[segments + 1])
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


def _closest_parameters(curve, domain, shift, point, neighbour_point):
    """Spline parameters (u on the blade, v on the neighbour) of the throat, refined from the sampled throat."""
    from scipy.optimize import minimize
    u = np.linspace(*domain, 20000)
    xy = curve(u)
    u0 = u[np.argmin(np.linalg.norm(xy - point, axis=1))]
    v0 = u[np.argmin(np.linalg.norm(xy - (neighbour_point - shift), axis=1))]
    derivative = curve.derivative()

    def objective(z):
        d = curve(z[0]) - curve(z[1]) - shift
        return float(d @ d), np.array([2 * d @ derivative(z[0]), -2 * d @ derivative(z[1])])

    result = minimize(objective, [u0, v0], jac=True, method="L-BFGS-B", bounds=[domain, domain],
                      options={"ftol": 1e-15, "gtol": 1e-12})
    return float(result.x[0]), float(result.x[1])


def constrain_throat(blade, target, tolerance=1e-4, iterations=6, max_shift=0.05):
    """Blade whose B-spline throat equals ``target``, by the smallest change of the curve (IMPROVEMENTS item 4b).

    The throat width ``g = |C(u) - C(v) - s|`` (u on the blade, v on its neighbour one pitch ``s`` away) is stationary in
    u and v, so ``dg/dP_i = n . (B_i(u) - B_i(v))`` exactly, with n the unit throat direction. Each step solves
    ``min |dP|^2`` subject to that linearized constraint, over the editable control points (the first and last two,
    which fix the trailing edge, stay put). The minimum-norm step moves only the control points whose basis
    functions carry the two throat points (at most 4 + 4, along n), so outside their support the blade is the
    plain fit. (Minimizing the change of the whole curve instead spreads the correction over the blade and moves
    the points more: tried 2026-12-23.) The throat is then measured again, since it can slide along the wall. Raises ValueError when the control points would
    move more than ``max_shift`` x chord, instead of distorting the blade silently.
    """
    from turbo_moc.geometry.stator_blade import _with_control_points, blade_chord, editable_control_points
    spline = _spline(blade)
    if spline is None:
        raise ValueError("The throat constraint needs the blade's B-spline (control_points and knots).")
    knots = np.asarray(blade["knots"], dtype=float)
    original = np.asarray(blade["control_points"], dtype=float)
    points = original.copy()
    free = np.asarray(editable_control_points(blade))
    domain = spline[1]
    shift = np.array([blade["pitch"], 0.0], dtype=float)
    chord = blade_chord(blade)
    current, error = blade, np.inf
    for _ in range(iterations + 1):
        throat = cascade_throat(current)
        error = throat["width"] / target - 1
        if abs(error) < tolerance:
            break
        curve = BSpline(knots, points, DEGREE)
        u, v = _closest_parameters(curve, domain, shift, throat["point"], throat["neighbour_point"])
        gap = curve(u) - curve(v) - shift
        width = float(np.linalg.norm(gap))
        normal = gap / width
        rows = BSpline.design_matrix(np.array([u, v]), knots, DEGREE).toarray()[:, free]
        a = rows[0] - rows[1]
        points[free] += np.outer((target - width) / float(a @ a) * a, normal)
        moved = float(np.max(np.linalg.norm(points - original, axis=1)))
        if moved > max_shift * chord:
            raise ValueError(f"Holding the MoC throat ({target:.4g} mm) would move the control points by "
                             f"{100 * moved / chord:.1f} % of the chord (limit {100 * max_shift:g} %); the fit is "
                             "too far from the MoC wall. Raise n_cp instead.")
        current = _with_control_points(blade, points)
    else:
        raise ValueError(f"The throat constraint did not converge (throat {100 * error:+.3f} % off the MoC throat).")
    if current is blade:
        return dict(blade, throat_constraint_shift=0.0)
    return dict(current, throat_constraint_shift=float(np.max(np.linalg.norm(points - original, axis=1)) / chord))
