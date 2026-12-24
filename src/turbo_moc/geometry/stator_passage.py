"""Passage-first stator blades (IMPROVEMENTS item 16; design note dev/STATOR_PARAMETRIZATION.md, sections 6-8).

The passage is designed first and the blade is what lies between two passages. Two variants:

- ``passage`` (symmetric): both passage walls are the exact MoC wall +-y(x) about a straight centreline, as the
  ``full`` blade; pitch (2 y_e + 2 r_te) / cos(alpha).
- ``passage_semi`` (asymmetric): the MoC wall faces a straight back (the nozzle axis), as the ``semi`` blade;
  pitch (y_e + 2 r_te) / cos(alpha). The straight back runs through the throat to the trailing edge.

Zones, inlet to exit (cascade frame X axial, Y tangential, flow turning towards +Y; blade 0 lies between passage -1
below and passage 0 above, its pressure side is the lower wall of passage 0, its suction side the upper wall of
passage -1):

1. Round leading edge, never a wedge: a circle of radius r_leading, by default of diameter max(1 mm, le_pitch x
   pitch) with le_pitch 0.30, a thick round nose like the full/semi blades. The two sides leave it tangentially,
   le_wedge degrees apart (default 40), so the body thickens behind the nose instead of running on as a thin stem.
   The suction side also continues the nose curvature (G2); the pressure side is G1 there (convex nose to concave
   side).
2. Each side is one curvature law kappa(s) = g(s/L)/L, g a degree-6 Bernstein polynomial with g >= 0, so it turns
   one way only. Turn and end point are equality constraints and the scale-free fairness int g'(u)^2 du is
   minimized (SLSQP).

   - The suction side runs from the nose to the start of the exact MoC throat arc, G2 there with the exact arc
     tangent and curvature. Its curvature rises smoothly into the throat, with no shoulder. At the nose it is G2
     too: kappa(s) = kappa_nose exp(-s / l_b) + g(s/L)/L with g(0) = 0 and l_b = LE_BLEND x nose radius, so the
     nose curvature decays quickly and the Bernstein law keeps its shape.
   - The pressure side runs from the nose to the start of a short transonic zone (width w_n y_t -> y_t, convex
     width law, ``convex_width``), G2 there, then follows the zone: the straight back (asymmetric) or the convex
     nozzle wall (symmetric; its one sign change is inherent).

   The leading-edge position is the only outer variable (Nelder-Mead from a scan). Every candidate must have no
   crossing with its own blade or the neighbour, a body no thinner than the leading edge or the trailing edge, a
   passage width that decreases to the throat (so the quasi-1D pressure falls monotonically, whatever the fluid),
   and an optional ``max_chord``.
3. Rear: the exact MoC walls and a trailing-edge circle of radius r_trailing at the exit plane (symmetric) or on
   the straight back at max(kernel_x, L - s sin(alpha)) (asymmetric).

The throat and the supersonic walls are exact in the construction. The returned dict is the one of
``geometry.stator_blade`` (mm, x pitchwise, y chordwise, flow towards -y), with the closed contour fitted by the same
endpoint-fixed cubic B-spline. ``parametrize_stator`` then applies the usual throat check, ``throat_tolerance`` and
``throat_constraint`` to that fit.
"""

import warnings
from collections import OrderedDict
from copy import deepcopy
from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from turbo_moc.geometry.splines import BSplineTool
from turbo_moc.geometry.throat import polyline_distance

__all__ = ["kernel_end", "passage_outline", "parametrize_stator_blade_passage", "parametrize_stator_blade_passage_semi",
           "PassageFrontWarning", "PassageFitWarning"]

LE_PITCH = 0.30           # default leading-edge diameter / pitch: a round, thick nose like full/semi
LE_WEDGE = 40.0           # default angle [deg] between the two sides where they leave the leading-edge circle
LE_MIN = 1.0e-3           # m, stator leading-edge thickness floor (manufacturing)
TE_RADIUS_MIN = 0.25e-3   # m, stator trailing-edge radius floor
WAIST_WARNING = 0.9       # thinnest body / LE thickness below which the front is reported as pinched
THICKNESS_TOLERANCE = 0.02  # the body may not be thinner than the TE (2 r_trailing) by more than this fraction
W_N_MIN = 0.25            # smallest transonic-zone entry width above the throat, per y_t (entry >= 1.25 y_t)
CONV_FALLBACK = (10.0, 8.0, 6.0)  # gentler transonic-zone entry angles [deg] tried when no entry width fits
FRONT_DEGREE = 6          # Bernstein degree of the side curvature laws
INFEASIBLE = 1.0e6        # penalty tier of infeasible leading-edge positions
LE_BLEND = 0.25           # decay length of the suction-side nose curvature, per nose radius (G2 joint)


class PassageFrontWarning(UserWarning):
    """The passage-first front is not clean (inflection, pinched body or passage width not decreasing)."""


# ------------------------------------------------------------------------------------------------ small helpers
def _curvature(c):
    d1 = np.gradient(c, axis=0)
    d2 = np.gradient(d1, axis=0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3


def _inflections(k, scale, tol=0.05):
    """Sign changes of the curvature, ignoring |k| scale < tol (numerical noise on straight parts)."""
    sign = np.sign(k) * (np.abs(k) * scale > tol)
    sign = sign[sign != 0]
    return int(np.sum(np.diff(sign) != 0))


def _crossings(a, b):
    """Number of proper intersections between polylines a and b."""
    a0, a1, b0, b1 = a[:-1, None], a[1:, None], b[None, :-1], b[None, 1:]

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    return int(np.sum((orient(a0, a1, b0) * orient(a0, a1, b1) < 0) & (orient(b0, b1, a0) * orient(b0, b1, a1) < 0)))


def _dense(c, per=6):
    """Polyline resampled with ``per`` points per segment (for nearest-distance queries)."""
    return np.vstack([np.linspace(c[i], c[i + 1], per) for i in range(len(c) - 1)])


def convex_width(w0, d0, w1, d1, k1, lengths, degree=6):
    """Transonic-zone width law w(sigma) with a non-negative second derivative by construction.

    w'' is a Bernstein polynomial of ``degree`` in u = sigma / L with c_0 = 0 (curvature-free joint), c_n = k1 (G2
    into the MoC throat arc) and interior coefficients >= 0. The end slopes d0, d1 and the width change fix two
    linear conditions; the remaining freedom minimizes the jerk (a small QP per length). Convex and decreasing,
    so the quasi-1D pressure falls monotonically. Among the feasible lengths the fairest is taken (L^3 times the
    jerk integral, scale-free). Returns (L, w(sigma)).
    """
    n, m = degree, degree - 1
    gram = np.array([[comb(m, i) * comb(m, j) / (comb(2 * m, i + j) * (2 * m + 1)) for j in range(m + 1)]
                     for i in range(m + 1)])
    diff = np.diff(np.eye(n + 1), axis=0)
    area = np.array([(n + 1 - j) / ((n + 1) * (n + 2)) for j in range(n + 1)])
    best = None
    for length in lengths:
        slope, rise = d1 - d0, w1 - w0 - d0 * length
        if not 0 < rise < slope * length:                       # outside every convex law with these slopes
            continue
        a = np.vstack((np.full(n + 1, length / (n + 1)), length ** 2 * area))
        b = np.array([slope, rise])

        def full(x):
            return np.concatenate(([0.0], x, [k1]))
        h = (n / length) ** 2 * length * (diff.T @ gram @ diff)
        res = minimize(lambda x: full(x) @ h @ full(x), np.full(n - 1, max(k1, slope / length)), method="SLSQP",
                       jac=lambda x: (2 * h @ full(x))[1:-1], bounds=[(0, None)] * (n - 1),
                       constraints=[{"type": "eq", "fun": lambda x: a @ full(x) - b, "jac": lambda x: a[:, 1:-1]}],
                       options={"ftol": 1e-14, "maxiter": 500})
        if not res.success or np.max(np.abs(a @ full(res.x) - b) / np.abs(b)) > 1e-8:
            continue
        cost = res.fun * length ** 3
        if best is None or cost < best[0]:
            best = (cost, length, full(res.x))
    if best is None:
        raise ValueError("no convex transonic-zone width law: raise conv_deg or w_n")
    _, length, c = best

    def law(sig):
        u = np.clip(np.asarray(sig, dtype=float) / length, 0, 1)
        i2 = np.stack([sum((k - j - 1) * comb(n + 2, k) * u ** k * (1 - u) ** (n + 2 - k) for k in range(j + 2, n + 3))
                       / ((n + 1) * (n + 2)) for j in range(n + 1)])          # double integrals of B^n_j from 0
        return w0 + d0 * u * length + length ** 2 * (c @ i2)
    return length, law


def kernel_end(nozzle, tolerance=2e-3):
    """Axial position [m] where the MoC axis reaches the design Mach number for good (end of the kernel).

    Downstream of it the flow on the axis is uniform, so the straight back of the asymmetric blade may end there.
    ``tolerance`` is relative to M_design - 1. Returns None when the result has no axis data.
    """
    axis = (nozzle or {}).get("axis") or {}
    if "x" not in axis or "M" not in axis or "design_Noz_Mach" not in nozzle:
        return None
    x, mach = np.asarray(axis["x"], dtype=float), np.asarray(axis["M"], dtype=float)
    design = float(nozzle["design_Noz_Mach"])
    off = np.flatnonzero(np.abs(mach - design) > tolerance * (design - 1))
    return float(x[min(off[-1] + 1, len(x) - 1)]) if len(off) else 0.0


# ------------------------------------------------------------------------------------------------ pieces of the blade
def _rear(wx, wy, s, a, rot, symmetric, r_trailing, kernel_x):
    """Fixed rear in the frame of passage 0 (x along the axis from the throat): the pressure-side wall ``back``, the
    suction-side MoC wall ``ss_rear`` (straight on to the TE where needed), the TE circle and its axial position."""
    length = float(wx[-1])
    if symmetric:
        x_te = length
        back = np.column_stack((wx, -wy)) @ rot.T
    else:
        if kernel_x is None:
            warnings.warn("asymmetric passage stator without the MoC kernel end: the straight back ends at "
                          "L - s sin(alpha), possibly inside the kernel; pass nozzle= (or kernel_x=)",
                          PassageFrontWarning, stacklevel=4)
        x_te = max(length - s * np.sin(a), kernel_x if kernel_x is not None else -np.inf)
        back = np.column_stack((np.linspace(0, x_te, 80), np.zeros(80))) @ rot.T
    moc_ss = np.column_stack((wx - s * np.sin(a), wy - s * np.cos(a)))
    eta_end = float(moc_ss[-1, 1])
    ext = np.linspace(moc_ss[-1, 0], x_te, 30)[1:] if x_te > moc_ss[-1, 0] + 1e-9 * length else np.empty(0)
    ss_rear = (np.vstack((moc_ss, np.column_stack((ext, np.full_like(ext, eta_end))))) if len(ext) else moc_ss) @ rot.T
    phase = np.linspace(np.pi / 2, -np.pi / 2, 31)
    te = np.column_stack((x_te + r_trailing * np.cos(phase), eta_end + r_trailing + r_trailing * np.sin(phase))) @ rot.T
    return back, ss_rear, te, x_te


def _transonic_zone(candidates, yt, k_t, x_arc, t_c, n_c, symmetric, samples, ss_rear, rear_tree, t_te):
    """First candidate (entry width per y_t, entry angle) whose transonic zone clears the neighbouring MoC wall.

    The zone runs along the straight centreline (asymmetric: the straight back), arc length sigma, throat last at
    (0, 0): a convex width law from the entry to x_arc y_t before the throat, then the MoC throat arc. With a low
    area ratio the symmetric blade is a thin sheet between two nozzles (CO2 flashing, y_e/y_t 2.3), so the zone
    must keep the TE thickness from the suction side of the same blade behind its throat. Returns (index, zone,
    number of candidates with a width law); index None when no candidate fits.
    """
    x_a = x_arc * yt
    w_a = yt + 0.5 * k_t * x_a ** 2
    laws = 0
    for index, (w_try, conv) in enumerate(candidates):
        try:
            l_law, width = convex_width(w_try * yt, -np.tan(np.radians(conv)), w_a, -k_t * x_a, k_t,
                                        yt * np.linspace(0.5, 30.0, 300))
        except ValueError:
            continue
        laws += 1
        l_n = l_law + x_a
        sig = np.linspace(0, l_n, samples)
        w = width(sig)
        arc = sig > l_law
        w[arc] = yt + 0.5 * k_t * (sig[arc] - l_n) ** 2
        centre = np.outer(sig - l_n, t_c)
        if symmetric:  # w is the half width of each side
            lower, upper = centre - w[:, None] * n_c, centre + w[:, None] * n_c
        else:          # w is the full width over the straight back
            lower, upper = centre, centre + w[:, None] * n_c
        if (float(rear_tree.query(lower)[0].min()) >= t_te * (1 - THICKNESS_TOLERANCE)
                and not _crossings(lower, ss_rear)):
            return index, {"entry": (float(w_try), float(conv)), "l_law": l_law, "l_n": l_n, "sig": sig, "w": w,
                           "lower": lower, "upper": upper}, laws
    return None, None, laws


def _nose(t_le, le_aspect, le_wedge, metal_angle_in):
    """Leading-edge ellipse (circle for ``le_aspect`` 1) and the tangent points where the sides leave it.

    The sides leave at +-le_wedge/2 from the inflow (0: parallel to it); q0 is the ellipse parameter of the tangent
    points, nose(q) = c - a_e cos(q) d_in + half sin(q) n_in for q in [-q0, q0].
    """
    if not 1.0 <= le_aspect or not 0.0 <= le_wedge < 90.0:
        raise ValueError(f"le_aspect {le_aspect} must be >= 1 and le_wedge {le_wedge} in [0, 90) deg")
    d_in = np.array([np.cos(metal_angle_in), np.sin(metal_angle_in)])
    n_in = np.array([-d_in[1], d_in[0]])
    th_in = float(np.arctan2(d_in[1], d_in[0]))
    half = 0.5 * t_le
    a_e = float(le_aspect) * half
    delta = 0.5 * np.radians(le_wedge)
    q0 = float(np.arctan2(half * np.cos(delta), a_e * np.sin(delta)))
    return {"d_in": d_in, "n_in": n_in, "half": half, "a_e": a_e, "q0": q0,
            "off_ps": -a_e * np.cos(q0) * d_in + half * np.sin(q0) * n_in,      # tangent points - centre
            "off_ss": -a_e * np.cos(q0) * d_in - half * np.sin(q0) * n_in,
            "th_ps": th_in + delta, "th_ss": th_in - delta,
            "t_neck": 2.0 * half * np.sin(q0),          # body width at the tangent points (t_le without a wedge)
            # curvature at the tangent points; the suction side continues it (G2: nose and side turn the same way),
            # the pressure side cannot (convex nose to concave side), so it stays G1 there
            "k_nose": float(a_e * half / (a_e ** 2 * np.sin(q0) ** 2 + half ** 2 * np.cos(q0) ** 2) ** 1.5)}


# Bernstein basis of the side curvature laws on u in [0, 1], its cumulative integral (the turning angle) and the
# fairness matrix int g'(u)^2 du
_UQ = np.linspace(0.0, 1.0, 161)
_DU = _UQ[1] - _UQ[0]
_BASIS = np.array([comb(FRONT_DEGREE, j) * _UQ ** j * (1 - _UQ) ** (FRONT_DEGREE - j) for j in range(FRONT_DEGREE + 1)]).T
_Q_FAIR = ((np.gradient(_BASIS, _UQ, axis=0).T * np.r_[0.5, np.ones(len(_UQ) - 2), 0.5] * _DU)
           @ np.gradient(_BASIS, _UQ, axis=0))


def _cumulative(f):
    return np.concatenate((np.zeros((1,) + f.shape[1:]), np.cumsum(0.5 * (f[1:] + f[:-1]) * _DU, axis=0)))


_BASIS_CUM = _cumulative(_BASIS)                                 # theta(u) = th0 + _BASIS_CUM @ c + blend
_W_TRAP = np.full(len(_UQ), _DU)
_W_TRAP[[0, -1]] *= 0.5                                          # last row of _cumulative(): trapezoid weights


def _side(warm, key, start, target, tangent, k_end, th0, k_start=0.0):
    """Curvature law from ``start`` (direction th0) to ``target`` (``tangent``, ``k_end``): (points, fairness), or
    (None, penalty) when SLSQP finds none.

    kappa(s) = k_start exp(-s / l_b) + g(s / L) / L, unknowns z = (L, c_0 .. c_{n-1}), with c_n fixed by k_end.
    With ``k_start`` 0 the start curvature g(0) / L is free (G1 at the nose); with ``k_start`` = the nose curvature,
    g(0) = 0 and the side continues the nose curvature (G2), the decaying term (length l_b = LE_BLEND x nose radius)
    carrying it off quickly so that the Bernstein law keeps its shape. Both terms are >= 0: no inflection either
    way. ``warm`` keeps the last solution per ``key`` as the first start of the next solve.
    """
    nb = FRONT_DEGREE
    turn = float(np.arctan2(tangent[1], tangent[0])) - th0
    dist = float(np.linalg.norm(target - start))
    l_b = LE_BLEND / k_start if k_start else 1.0

    # the products use einsum, not BLAS: on these tiny arrays multithreaded OpenBLAS made the whole search 3x slower
    def blend(length, u):                                        # exact turn of the decaying term up to s = u L
        return k_start * l_b * -np.expm1(-length * u / l_b)

    def decay(length):
        return k_start * np.exp(-length / l_b)

    def coefficients(z):
        c = np.empty(nb + 1)
        c[:nb] = z[1:]
        c[nb] = (k_end - decay(z[0])) * z[0]
        return c

    def d_last(z):                                               # d c_nb / d z0
        return k_end - decay(z[0]) * (1.0 - z[0] / l_b)

    def theta(z):
        return th0 + np.einsum("ij,j->i", _BASIS_CUM, coefficients(z)) + blend(z[0], _UQ)

    def fairness(z):
        c = coefficients(z)
        return float(np.einsum("i,ij,j->", c, _Q_FAIR, c))

    # exact gradients of the discrete objective and constraints (finite differences took most of the run time)
    def fairness_grad(z):
        g = 2.0 * np.einsum("ij,j->i", _Q_FAIR, coefficients(z))
        return np.concatenate(([g[nb] * d_last(z)], g[:nb]))

    def turn_grad(z):
        return np.concatenate(([d_last(z) / (nb + 1) + decay(z[0])], np.full(nb, 1.0 / (nb + 1))))

    def end_point(z):
        th = theta(z)
        return (start + z[0] * np.array([np.einsum("i,i->", _W_TRAP, np.cos(th)),
                                         np.einsum("i,i->", _W_TRAP, np.sin(th))]) - target) / dist

    def end_point_jac(z):
        th = theta(z)
        normal = _W_TRAP[:, None] * np.column_stack((-np.sin(th), np.cos(th)))     # d(cos, sin)/d theta, weighted
        d_c = z[0] * np.einsum("ik,ij->kj", normal, _BASIS_CUM)                     # 2 x (nb + 1)
        d_z0 = (np.einsum("i,ik->k", _W_TRAP, np.column_stack((np.cos(th), np.sin(th))))
                + z[0] * np.einsum("ik,i->k", normal, k_start * _UQ * np.exp(-z[0] * _UQ / l_b)))
        return np.column_stack((d_z0 + d_c[:, nb] * d_last(z), d_c[:, :nb])) / dist

    cons = [{"type": "eq", "fun": lambda z: np.array([np.sum(coefficients(z)) / (nb + 1) + blend(z[0], 1.0) - turn]),
             "jac": lambda z: turn_grad(z)[None, :]},
            {"type": "eq", "fun": end_point, "jac": end_point_jac}]
    if k_start:                                                  # g(0) = 0
        cons.append({"type": "eq", "fun": lambda z: np.array([z[1]]), "jac": lambda z: np.eye(nb + 1)[None, 1]})
    # bounds rather than inequalities: SLSQP keeps the iterates inside them, so a diverging attempt cannot overflow
    # (seen on CO2); g >= 0 is the one-way turning, the length can't be shorter than the chord
    bounds = [(1.0001 * dist, 20.0 * dist)] + [(0.0, 1.0e3)] * nb
    guesses = [np.concatenate(([f * dist], np.full(nb, turn - k_start * l_b))) for f in (1.2, 1.05)]
    if k_start:
        for g in guesses:
            g[1] = 0.0
    miss = np.inf
    for z0 in ([warm[key]] if key in warm else []) + guesses:
        res = minimize(fairness, z0, method="SLSQP", jac=fairness_grad, bounds=bounds, constraints=cons,
                       options={"maxiter": 300, "ftol": 1e-12})
        th = theta(res.x)
        xy = start + res.x[0] * _cumulative(np.column_stack((np.cos(th), np.sin(th))))
        miss = float(np.linalg.norm(xy[-1] - target)) / dist
        if res.success and miss < 1e-6 and np.all(res.x[1:] >= -1e-9) and (not k_start or abs(res.x[1]) < 1e-9):
            warm[key] = res.x
            xy[-1] = target
            return xy, fairness(res.x)
    return None, miss + 1.0


# ------------------------------------------------------------------------------------------------ the passage
_CACHE = OrderedDict()
_CACHE_SIZE = 16


def passage_outline(wall_x, wall_y, metal_angle_out=70.0, metal_angle_in=0.0, symmetric=True, r_trailing=0.5e-3,
                    le_pitch=LE_PITCH, t_le=None, max_chord=None, kernel_x=None, w_n=2.5, x_arc=1.0, conv_deg=15.0,
                    samples=300, le_aspect=1.0, le_wedge=LE_WEDGE):
    """Cached ``_passage_outline`` (the leading-edge search takes 10-60 s; refits and app redraws reuse it).

    A cache hit returns a copy and emits the warnings of the original build again.
    """
    wx, wy = np.ascontiguousarray(wall_x, dtype=float), np.ascontiguousarray(wall_y, dtype=float)
    options = (float(metal_angle_out), float(metal_angle_in), bool(symmetric), float(r_trailing), float(le_pitch),
               t_le, max_chord, kernel_x, float(w_n), float(x_arc), float(conv_deg), int(samples), float(le_aspect),
               float(le_wedge))
    key = (wx.tobytes(), wy.tobytes(), repr(options))
    if key not in _CACHE:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _passage_outline(wx, wy, *options)
        _CACHE[key] = (result, [(w.message, w.category) for w in caught])
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(key)
    result, caught = _CACHE[key]
    for message, category in caught:
        warnings.warn(message, category, stacklevel=2)
    return deepcopy(result)


def _passage_outline(wall_x, wall_y, metal_angle_out=70.0, metal_angle_in=0.0, symmetric=True, r_trailing=0.5e-3,
                     le_pitch=LE_PITCH, t_le=None, max_chord=None, kernel_x=None, w_n=2.5, x_arc=1.0, conv_deg=15.0,
                     samples=300, le_aspect=1.0, le_wedge=LE_WEDGE):
    """Exact blade outline and its pieces, in metres, in the cascade frame (X axial, Y tangential).

    ``wall_x``, ``wall_y``: MoC wall in metres, throat at index 0. ``r_trailing``, ``t_le``, ``max_chord``,
    ``kernel_x`` are in metres; ``t_le`` defaults to max(1 mm, ``le_pitch`` x pitch). Returns a dict with the
    ``outline`` (suction side TE -> LE, nose, pressure side LE -> TE, TE circle), the ``pieces``, the throat points,
    ``pitch`` and the quality checks; warns ``PassageFrontWarning`` if the front is not clean.

    The transonic zone starts at ``w_n`` y_t with ``conv_deg``. When the finished blade is thinner than the trailing
    edge or its sides cross, the next entry is tried: narrower in steps of 0.25 y_t down to (1 + W_N_MIN) y_t, then
    the same widths at the gentler CONV_FALLBACK angles. A changed entry is reported with a warning.
    """
    wx, wy = np.asarray(wall_x, dtype=float), np.asarray(wall_y, dtype=float)
    yt, ye = float(wy[0]), float(wy.max())
    if r_trailing < TE_RADIUS_MIN:
        raise ValueError(f"r_trailing {r_trailing * 1e3:.3f} mm is below the {TE_RADIUS_MIN * 1e3:.2f} mm stator minimum")
    # MoC throat wall curvature: y'' of a quadratic through the first 4 wall points (y'(0) = 0, so kappa = y''); a
    # median of np.gradient second differences is pulled down by the one-sided edge values (12 % low on Case 1)
    k_t = float(2.0 * np.polyfit(wx[:4] - wx[0], wy[:4], 2)[0])
    a = np.radians(metal_angle_out)
    s = ((2 if symmetric else 1) * ye + 2 * r_trailing) / np.cos(a)
    w_t = (2 if symmetric else 1) * yt                                                # passage throat width
    if t_le is None:
        t_le = max(LE_MIN, le_pitch * s)
    elif t_le < LE_MIN:
        raise ValueError(f"t_le {t_le * 1e3:.2f} mm is below the {LE_MIN * 1e3:.0f} mm stator minimum")
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t_c, n_c = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    t_te = 2.0 * r_trailing

    back, ss_rear, te, x_te = _rear(wx, wy, s, a, rot, symmetric, r_trailing, kernel_x)
    x_rear = float(max(back[:, 0].max(), ss_rear[:, 0].max(), te[:, 0].max()))
    moc_neighbour = np.column_stack((wx, wy)) @ rot.T                                  # upper MoC wall of passage 0
    rear_tree = cKDTree(_dense(ss_rear, 8))
    back_tree = cKDTree(_dense(back, 8))
    rear_coarse = ss_rear[np.unique(np.r_[np.arange(0, len(ss_rear), max(1, len(ss_rear) // 150)), len(ss_rear) - 1])]
    back_coarse = back[np.unique(np.r_[np.arange(0, len(back), max(1, len(back) // 80)), len(back) - 1])]
    le = _nose(t_le, le_aspect, le_wedge, np.radians(metal_angle_in))
    a_e, t_neck = le["a_e"], le["t_neck"]

    requested = (float(w_n), float(conv_deg))
    steps = np.arange(float(w_n), 1.0 + W_N_MIN - 1e-9, -0.25)
    candidates = [(w_try, float(conv_deg)) for w_try in steps] + [
        (w_try, c) for c in CONV_FALLBACK if c < conv_deg for w_try in steps]
    while True:
        index, zone, laws = _transonic_zone(candidates, yt, k_t, x_arc, t_c, n_c, symmetric, samples, ss_rear,
                                            rear_tree, t_te)
        if zone is None:
            reason = ("no convex transonic-zone width law exists" if not laws else
                      f"every transonic zone comes closer than the TE thickness {t_te * 1e3:.2f} mm to the "
                      f"neighbouring MoC wall (area ratio y_e/y_t {ye / yt:.2f})")
            raise ValueError(f"the {'symmetric' if symmetric else 'asymmetric'} passage stator does not fit: "
                             f"{reason}; use the asymmetric variant or a larger r_trailing")
        candidates = candidates[index + 1:]
        sig, w, lower, upper, l_law, l_n = (zone[k] for k in ("sig", "w", "lower", "upper", "l_law", "l_n"))
        i_arc = int(np.searchsorted(sig, l_law))
        throat_lower, throat_upper = lower[-1].copy(), upper[-1].copy()

        # side end states, exact: PS at the transonic-zone start (straight centreline, w'' = 0 there, so G2 = 0),
        # SS at the start of the MoC throat arc (wall = axis + w n, w = y_t + k_t xr^2 / 2)
        wp0 = float(np.gradient(w, sig)[0])
        p1 = lower[0]
        t1 = t_c - wp0 * n_c if symmetric else t_c.copy()
        t1 /= np.linalg.norm(t1)
        upper = upper[i_arc:]                                                        # SS: straight to the arc
        upper_tail = upper[1:]
        s1 = upper[0] - [0.0, s]
        wp_a = k_t * (sig[i_arc] - l_n)
        u1 = (t_c + wp_a * n_c) / np.hypot(1.0, wp_a)
        k_u = float(k_t / (1.0 + wp_a ** 2) ** 1.5)

        warm, best = {}, {"f": np.inf}

        def legs(start, target, tangent, th0):
            """Leg lengths to the corner of the start ray (direction th0) and the end ray: > 0 for a convex side."""
            return np.linalg.solve(np.column_stack(([np.cos(th0), np.sin(th0)], tangent / np.linalg.norm(tangent))),
                                   target - start)

        def front(prm):
            c = np.asarray(prm, dtype=float)
            short = (np.sum(np.maximum(-legs(c + le["off_ps"], p1, t1, le["th_ps"]), 0))
                     + np.sum(np.maximum(-legs(c + le["off_ss"], s1, u1, le["th_ss"]), 0)))
            if short > 0:
                return None, None, short / s + 1e-3, 0.0
            ps_f, f_ps = _side(warm, "ps", c + le["off_ps"], p1, t1, 0.0, le["th_ps"])
            ss_f, f_ss = _side(warm, "ss", c + le["off_ss"], s1, u1, k_u, le["th_ss"], le["k_nose"])
            return ps_f, ss_f, f_ps, f_ss

        def cost(prm):
            """Fairness of both sides plus penalties: crossings (own blade, neighbour, the fixed rear), a body
            thinner than the TE or than the LE neck, a passage width rising or below the throat width."""
            excess = 0.0 if max_chord is None else max(x_rear - (prm[0] - a_e) - max_chord, 0.0) / s
            ps_f, ss_f, f_ps, f_ss = front(prm)
            if ps_f is None or ss_f is None or excess > 0:
                return INFEASIBLE * (1 + excess + (f_ps if ps_f is None else 0) + (f_ss if ss_f is None else 0))
            ss_full = np.vstack((ss_f, upper_tail - [0, s]))
            ps_full = np.vstack((ps_f, lower[1:]))
            terms = {"fair_ps": f_ps, "fair_ss": f_ss,
                     "cross": 1e4 * (_crossings(ps_full, ss_full[5:]) + _crossings(ps_full, ss_full + [0, s])
                                     + _crossings(ps_f, rear_coarse) + _crossings(ss_f, back_coarse))}
            thin = np.r_[rear_tree.query(ps_f[4:])[0], back_tree.query(ss_f[4:])[0]]
            terms["thin"] = 1e4 * np.sum(np.maximum(t_te * (1 + THICKNESS_TOLERANCE) - thin, 0) ** 2) / t_te ** 2
            own = cKDTree(_dense(ss_full[:min(len(ss_full), 201)]))
            terms["waist"] = 1e4 * np.sum(np.maximum(0.97 * t_neck - own.query(ps_f[4:])[0], 0) ** 2) / t_neck ** 2
            gap = cKDTree(np.vstack((ss_f + [0, s], upper_tail, moc_neighbour))).query(ps_f[::3])[0]
            terms["width_rise"] = 1e3 * np.sum(np.maximum(np.diff(gap), 0) ** 2) / yt ** 2
            terms["width_min"] = 1e3 * np.sum(np.maximum(1.02 * w_t - gap[:-2], 0) ** 2) / yt ** 2
            total = float(sum(terms.values()))
            if total < best["f"]:                # keep the best front: the side solves depend on the warm starts
                best.update(f=total, x=np.array(prm, dtype=float), fronts=(ps_f, ss_f), terms=terms)
            return total

        # starts: balanced legs (each side's corner halfway), a local scan around it, and a box tied to the joints
        def balanced_row(point, tangent, offset):
            c_, s_ = tangent / np.linalg.norm(tangent)
            return np.array([1.0, -(c_ + 1) / s_]), point[0] - offset[0] - (c_ + 1) * (point[1] - offset[1]) / s_
        (r1, q1), (r2, q2) = balanced_row(p1, t1, le["off_ps"]), balanced_row(s1, u1, le["off_ss"])
        balanced = np.linalg.solve(np.vstack((r1, r2)), np.array([q1, q2]))
        x_j, y_lo, y_hi = min(p1[0], s1[0]), min(p1[1], s1[1]), max(p1[1], s1[1])
        x_min = -np.inf
        if max_chord is not None:
            if x_rear - x_j >= max_chord:
                raise ValueError(f"max_chord {max_chord * 1e3:.1f} mm is shorter than the transonic zone and the rear "
                                 f"({(x_rear - x_j) * 1e3:.1f} mm)")
            x_min = x_rear - 0.98 * max_chord + a_e
        grid = np.linspace(-0.6, 0.6, 7) * s
        points = [balanced + np.array([dx, dy]) for dx in grid for dy in grid]
        points += [np.array([x, y]) for x in x_j - np.linspace(0.15, 2.5, 9) * s
                   for y in np.linspace(y_lo - 1.2 * s, y_hi + 0.4 * s, 9)]
        scored = []
        for point in points:
            if point[0] >= x_min:
                warm.clear()
                scored.append((cost(point), point))
        scored.sort(key=lambda item: item[0])
        starts = []
        if np.linalg.norm(balanced - [x_j, 0.5 * (y_lo + y_hi)]) < 5 * s and balanced[0] >= x_min:
            starts.append(balanced)                                                  # unless degenerate
        for _, point in scored:
            if all(np.linalg.norm(point - other) > 0.25 * s for other in starts):
                starts.append(point)
            if len(starts) == 4:
                break
        for x0 in starts:
            warm.clear()
            minimize(cost, x0, method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-4 * s, "fatol": 1e-6})
        if "fronts" not in best:
            raise ValueError("no convex stator front found" + ("" if max_chord is None else
                             f": max_chord {max_chord * 1e3:.1f} mm is probably too short"))

        # whole blade: pressure side (front, transonic zone, rear) against the whole suction side, TE excluded; the
        # thinnest place must be the trailing edge itself, and the sides must never cross
        ps_front, ss_front = best["fronts"]
        ps = np.vstack((ps_front, lower[1:], back[1:]))
        ss = np.vstack((ss_front, upper_tail - [0, s], ss_rear[1:]))
        t_body = float(min(cKDTree(_dense(ss, 8)).query(ps)[0].min(), cKDTree(_dense(ps, 8)).query(ss)[0].min()))
        crossings = _crossings(ps, ss[3:])
        if not (crossings or t_body < t_te * (1 - THICKNESS_TOLERANCE)) or not candidates:
            break

    w_entry, conv_used = zone["entry"]
    c_le = best["x"]
    q0, half = le["q0"], le["half"]
    q = np.linspace(-q0, q0, 41 + 2 * int(np.degrees(q0 - np.pi / 2) / 4.5))
    nose = c_le + np.outer(-a_e * np.cos(q), le["d_in"]) + np.outer(half * np.sin(q), le["n_in"])  # SS -> PS start
    outline = np.vstack((ss[::-1], nose[1:-1], ps, te[1:-1]))

    # checks
    ps_conv = np.vstack((ps_front, lower[1:]))
    ss_body = np.vstack((ss_front, upper_tail - [0, s]))
    t_min = float(cKDTree(_dense(ss_body)).query(ps_conv[4:])[0].min())
    gap = cKDTree(_dense(np.vstack((ss_front + [0, s], upper_tail, moc_neighbour)), 8)).query(ps_conv)[0]
    rise = float(np.max(np.maximum.accumulate(gap[::-1])[::-1] - gap))
    inflect_ps = (_inflections(_curvature(ps_front)[5:-5], s) + _inflections(_curvature(lower)[5:-5], s)) if symmetric \
        else _inflections(_curvature(ps_conv)[5:-5], s)
    inflect_ss = _inflections(_curvature(ss_body)[5:-5], s)
    throat = polyline_distance(outline, outline + [0, s])[0]
    checks = {"inflections_pressure": inflect_ps, "inflections_suction": inflect_ss, "thinnest_body": t_min,
              "min_thickness": t_body, "crossings": int(crossings), "transonic_entry": w_entry,
              "transonic_entry_angle": conv_used,
              "width_rise": rise, "width_decreasing": bool(rise < 1e-4 * w_t), "throat": float(throat),
              "throat_error": float(throat / w_t - 1), "front_cost": float(best["f"]),
              "front_terms": {k: float(v) for k, v in best["terms"].items()}}
    if (w_entry, conv_used) != requested:
        warnings.warn(f"transonic zone entry changed from {requested[0]:.2f} y_t at {requested[1]:.0f} deg to "
                      f"{w_entry:.2f} y_t at {conv_used:.0f} deg so that the body stays at least as thick as the "
                      f"trailing edge (area ratio y_e/y_t {ye / yt:.2f})", PassageFrontWarning, stacklevel=2)
    bad = [f"{k} {checks[k]}" for k in ("inflections_pressure", "inflections_suction") if checks[k]]
    if t_min < WAIST_WARNING * t_neck:
        bad.append(f"body {t_min * 1e3:.2f} mm thinner than the leading edge {t_neck * 1e3:.2f} mm")
    if not checks["width_decreasing"]:
        bad.append("passage width not decreasing to the throat")
    if crossings:
        bad.append(f"pressure and suction sides cross ({crossings} times)")
    if t_body < t_te * (1 - THICKNESS_TOLERANCE):
        bad.append(f"body {t_body * 1e3:.3f} mm thinner than the trailing edge {t_te * 1e3:.2f} mm")
    if bad:
        warnings.warn("stator front not clean: " + ", ".join(bad) + " (a pinched body: lower r_leading or le_wedge; "
                      "an inflection or a rising width: change r_leading or relax max_chord)",
                      PassageFrontWarning, stacklevel=2)
    return {"outline": outline, "suction": ss, "pressure": np.vstack((nose, ps[1:])), "trailing_edge": te,
            "nose": nose, "leading_edge_centre": c_le, "pitch": float(s), "throat_width": float(w_t),
            "throat_suction": throat_upper - [0, s], "throat_pressure": throat_lower, "t_le": float(t_le),
            "r_trailing": float(r_trailing), "x_te": float(x_te), "transonic_length": float(l_n),
            "axial_chord": float(np.ptp(outline[:, 0])), "symmetric": bool(symmetric), "checks": checks,
            "pieces": {"ps_front": ps_front, "ps_transonic": lower, "ss_front": ss_front,
                       "ss_arc": upper - [0, s], "ps_rear": back, "ss_rear": ss_rear}}


# ------------------------------------------------------------------------------------------------ blade dict
WALL_FIT_WARNING = 0.02   # B-spline departure from the exact MoC wall, per throat half-height, that warns


class PassageFitWarning(UserWarning):
    """The B-spline of a passage stator departs from its exact MoC walls beyond WALL_FIT_WARNING."""


def _fit_contour(raw, n_cp, fixed, samples=1000):
    """Cubic B-spline of the open blade contour: least squares on an arc-length parameter, interior knots denser
    where the contour curves (density (kappa L + 1)^(1/2)), both ends and the ``fixed`` points (the throat points,
    vertices of ``raw``) interpolated exactly (KKT). Returns (control points, knots) as ``BSplineTool`` uses them.
    """
    from scipy.interpolate import BSpline
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    total = arc[-1]
    u_fixed = [arc[int(np.argmin(np.linalg.norm(raw - point, axis=1)))] / total for point in fixed]
    u = np.unique(np.r_[np.linspace(0, 1, samples), u_fixed])
    pts = np.column_stack([np.interp(u * total, arc, raw[:, i]) for i in (0, 1)])
    kappa = np.convolve(np.abs(_curvature(pts)), np.ones(9) / 9, "same")
    density = np.sqrt(kappa * total + 1.0)
    cdf = np.r_[0, np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(u))]
    inner = np.interp(np.linspace(0, 1, n_cp - 2)[1:-1], cdf / cdf[-1], u)
    knots = np.r_[[0.0] * 4, inner, [1.0] * 4]
    basis = BSpline.design_matrix(np.minimum(u, 1 - 1e-12), knots, 3).toarray()
    rows = [basis[0], basis[-1]] + [basis[int(np.searchsorted(u, v))] for v in u_fixed]
    values = [pts[0], pts[-1]] + [pts[int(np.searchsorted(u, v))] for v in u_fixed]
    c, m = np.array(rows), len(rows)
    kkt = np.block([[basis.T @ basis, c.T], [c, np.zeros((m, m))]])
    solution = np.linalg.solve(kkt, np.vstack((basis.T @ pts, np.array(values))))
    return solution[:n_cp], knots


def _to_blade_frame(points):
    """Cascade frame (m; X axial, Y tangential) -> blade frame of geometry.stator_blade (mm; x pitchwise, y
    chordwise, flow towards -y). A rotation, not a mirror: (x, y) = (Y, -X)."""
    p = np.atleast_2d(np.asarray(points, dtype=float)) * 1e3
    return np.column_stack((p[:, 1], -p[:, 0]))


def _parametrize(symmetric, wall_x, wall_y, metal_angle_in, metal_angle_out, r_trailing, n_cp, le_pitch, t_le,
                 max_chord, kernel_x, num_baseline_points, num_curve_points, mirror, inlet_opening_ratio, r_leading,
                 le_wedge, le_aspect):
    if r_leading:                                  # user LE radius [mm]; 0 / None = le_pitch rule
        if t_le is not None:
            raise ValueError("give r_leading or t_le, not both")
        t_le = 2.0 * float(r_leading)
    passage = passage_outline(wall_x, wall_y, metal_angle_out=metal_angle_out, metal_angle_in=metal_angle_in,
                              symmetric=symmetric, r_trailing=1e-3 * float(r_trailing), le_pitch=le_pitch,
                              t_le=None if t_le is None else 1e-3 * float(t_le),
                              max_chord=None if max_chord is None else 1e-3 * float(max_chord),
                              kernel_x=kernel_x, le_aspect=le_aspect, le_wedge=le_wedge)
    suction = _to_blade_frame(passage["suction"])
    pressure = _to_blade_frame(passage["pressure"])
    trailing = _to_blade_frame(passage["trailing_edge"])
    throat_suction = _to_blade_frame(passage["throat_suction"])[0]
    throat_pressure = _to_blade_frame(passage["throat_pressure"])[0]

    raw = np.vstack((suction[::-1], pressure[1:]))
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-9]]
    fixed = [throat_suction] + ([throat_pressure] if symmetric else [])
    control_points, knots = _fit_contour(raw, n_cp, fixed, num_baseline_points)
    spline = BSplineTool(degree=3)
    blade_curve = spline.forward(control_points, knots, num_points=num_curve_points)

    # fit accuracy on the exact MoC walls (R1): distance from the exact wall samples to the fitted curve
    moc = np.vstack([_to_blade_frame(passage["pieces"]["ss_rear"])]
                    + ([_to_blade_frame(passage["pieces"]["ps_rear"])] if symmetric else []))
    fine = spline.forward(control_points, knots, num_points=40 * num_curve_points)
    wall_deviation = float(cKDTree(fine).query(moc)[0].max())
    if wall_deviation > WALL_FIT_WARNING * float(wall_y[0]) * 1e3:
        warnings.warn(f"the B-spline of the passage stator departs from the exact MoC wall by {wall_deviation:.3f} mm "
                      f"({wall_deviation / (float(wall_y[0]) * 1e3):.1%} of y_t) at n_cp {n_cp}; raise n_cp "
                      "(60-90 keeps it near 1 %)", PassageFitWarning, stacklevel=3)

    pitch = passage["pitch"] * 1e3
    chord_points = np.vstack((raw, trailing))
    if mirror:
        for arr in (suction, pressure, trailing, blade_curve, control_points):
            arr[:, 0] *= -1
        throat_suction[0] *= -1
        throat_pressure[0] *= -1
    y_throat = throat_suction[1]
    blade = {
        "suction": {"x": suction[:, 0].tolist(), "y": suction[:, 1].tolist()},
        "pressure": {"x": pressure[:, 0].tolist(), "y": pressure[:, 1].tolist()},
        "blade_curve": {"x": blade_curve[:, 0].tolist(), "y": blade_curve[:, 1].tolist()},
        "control_points": control_points.tolist(),
        "knots": knots.tolist(),
        "trailing_edge": {"x": trailing[:, 0].tolist(), "y": trailing[:, 1].tolist()},
        "pitch": float(pitch),
        "throat_opening": float(wall_y[0]) * 1e3,
        "throat_point": {"x": float(throat_suction[0]), "y": float(throat_suction[1])},
        "inlet_opening": float((passage["pitch"] * np.cos(np.radians(metal_angle_in)) - passage["t_le"]) * 1e3),
        "axial_chord_convergent": float(chord_points[:, 1].max() - y_throat),
        "axial_chord_divergent": float(y_throat - chord_points[:, 1].min()),
        "metal_angle_in": float(metal_angle_in),
        "metal_angle_out": float(metal_angle_out),
        "r_trailing": float(r_trailing),
        "n_cp": int(n_cp),
        "mirror": bool(mirror),
        "units": "mm",
        "variant": "passage" if symmetric else "passage_semi",
        "le_thickness": passage["t_le"] * 1e3,
        "r_leading": passage["t_le"] * 0.5e3 / float(le_aspect),     # nose radius of curvature [mm]
        "le_wedge": float(le_wedge),
        "le_aspect": float(le_aspect),
        "le_pitch": float(le_pitch),
        "max_chord": None if max_chord is None else float(max_chord),
        "moc_wall_fit_deviation": wall_deviation,
        "passage_checks": {k: (v * 1e3 if k in ("thinnest_body", "min_thickness", "throat", "width_rise") else v)
                           for k, v in passage["checks"].items()},
    }
    if symmetric:  # the passage partner of the suction-side throat point (geometry.throat.moc_throat_width)
        blade["pressure_throat_point"] = {"x": float(throat_pressure[0]), "y": float(throat_pressure[1])}
    return blade


def parametrize_stator_blade_passage(wall_x, wall_y, metal_angle_in=0.0, metal_angle_out=70.0, r_trailing=0.5,
                                     n_cp=60, le_pitch=LE_PITCH, t_le=None, max_chord=None, kernel_x=None,
                                     num_baseline_points=1000, num_curve_points=500, mirror=False,
                                     inlet_opening_ratio=None, r_leading=None, le_wedge=LE_WEDGE, le_aspect=1.0):
    """Symmetric passage-first stator blade (``passage``), same dict and units as ``parametrize_stator_blade``.

    ``wall_x``, ``wall_y`` in metres; ``r_trailing``, ``r_leading``, ``t_le``, ``max_chord`` in mm; ``kernel_x`` in
    metres (only used by the asymmetric variant). Leading edge: a circle (``le_aspect`` 1; > 1 an ellipse that long
    along the inflow) of radius ``r_leading``, or, when 0/None, of diameter max(1 mm, ``le_pitch`` x pitch); the two
    sides leave it ``le_wedge`` degrees apart, symmetric about the inflow (0: both parallel to it). The inlet is
    designed by the passage, so ``inlet_opening_ratio`` (a ``full``/``semi`` input kept in the configuration) has no
    effect here.
    """
    return _parametrize(True, **locals())


def parametrize_stator_blade_passage_semi(wall_x, wall_y, metal_angle_in=0.0, metal_angle_out=70.0, r_trailing=0.5,
                                          n_cp=60, le_pitch=LE_PITCH, t_le=None, max_chord=None, kernel_x=None,
                                          num_baseline_points=1000, num_curve_points=500, mirror=False,
                                          inlet_opening_ratio=None, r_leading=None, le_wedge=LE_WEDGE,
                                          le_aspect=1.0):
    """Asymmetric passage-first stator blade (``passage_semi``): the MoC wall faces a straight back.

    Same inputs as ``parametrize_stator_blade_passage``. The trailing edge sits on the straight back at
    max(``kernel_x``, L - pitch sin(alpha)).
    """
    return _parametrize(False, **locals())
