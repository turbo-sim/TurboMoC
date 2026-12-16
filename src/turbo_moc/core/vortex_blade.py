"""
turbo_moc.core.vortex_blade -- supersonic impulse/reaction rotor blade design by
the vortex-flow method of Goldman & Scullin (1968), "Analytical Investigation
of Supersonic Turbomachinery Blading, I - Computer Program for Blading
Design", NASA TN D-4421 -- the original, fully-worked, FORTRAN-validated
source both Boxer et al. (1952, NACA RM L52B06) and Paniagua et al. (2014)
build on. Generalized to real gases the same way Bufi & Cinnella (2018,
DGMOC/RODEC) generalized it for dense gases.

This module is a direct, line-for-line port of NASA TN D-4421's FORTRAN
listing (its Main Program's transition-arc marching loops, Eqs. 6/7/9/10/13,
and the GSTAR/CSTAR/SIGMA geometric-parameter calculations), NOT a
reimplementation from the paper's prose or from Paniagua (2014)'s shorter,
closed-form-looking Eqs. 11-19 -- those turned out to describe something
different from what they appear to (see "History" below). Validated (with the
FORTRAN's averaged Mach-line slope) to 4 decimal places against the report's own worked example (Table II: BETAN=65,
VIN=39, VOUT=35, VLOW=18, VUP=59, GAM=1.4 -> BETAT=-68.7395 deg,
GSTAR=0.5544, CSTAR=1.6281, individual transition-arc coordinates matching
point-for-point) before any real-gas generalization was attempted.

Physical picture (TN D-4421 Fig. 1): a uniform inlet flow (far upstream,
flow angle beta_inlet) is turned into a supersonic free-vortex flow
(M*R*=const) by an INLET TRANSITION ARC, held at constant Mach number
through a CIRCULAR ARC concentric with the vortex center, then turned back
into uniform flow (beta_outlet) by an OUTLET TRANSITION ARC. The pressure
(lower/concave) surface and suction (upper/convex) surface are built
independently this way, each with its own constant surface Mach number
(M_lower, M_upper).

IMPORTANT -- what `pressure` and `suction` actually bound: they are NOT the
two sides of one solid blade closing into a simple polygon. Past their far
corners the flow is uniform, so each surface asymptotes to a straight line
at beta_inlet/beta_outlet; extending `suction`'s corners that way lands
exactly `pitch` short of `pressure`'s corners (by construction -- see the
GSTAR discussion below) and the two extensions are parallel, so they never
meet. This is the ordinary cascade far-field picture: THIS blade's suction
surface runs parallel, upstream and downstream, to the NEXT (pitch-shifted)
blade's pressure surface -- together they bound one flow passage. The solid
single-blade cross-section (`blade` in the returned dict) closes pressure
to suction+pitch with a rounded leading/trailing edge: the upper wall is
shifted a bit further than +pitch (by `translate`, solved so the
trailing-edge fillet's radius hits a target pitch/le_te_ratio), then each
end is closed by a straight tangent segment plus a circular arc (built as
a semicircle on that segment's own diameter -- see `_close_blade_le_te`).
TN D-4421 itself only mentions closing segments (BE, GJ in its Fig. 1) and
rounded LE/TE without giving a formula for their size; this module's
choice (pitch/le_te_ratio, default 25) is this project's own, not TN
D-4421's.

History (why this replaced several earlier, unsuccessful attempts in this
module): Paniagua (2014)'s own Eq. 17 (x*=-R*sin(phi), y*=R*cos(phi)) looks
like a closed-form wall-position formula, and was tried literally first --
it produced large, unphysical kinks at the transition-arc/circular-arc
junction. TN D-4421's FORTRAN reveals why: that formula gives the position
along a REFERENCE characteristic curve (the "major vortex-expansion/
compression characteristic"), used only to construct MACH LINES -- the
actual wall position is found by intersecting each such Mach line with the
PREVIOUS wall segment (a genuine two-line intersection, marching step by
step), i.e. real characteristics marching, not a smooth closed-form curve.
Implementing that literal marching (this module) fixes the kink entirely.
Likewise, the earlier "each surface has no natural relationship to the
other, pitch must be guessed" problem is resolved by TN D-4421's own GSTAR
calculation (Eq.-adjacent, "CALCULATE G* -- THE DIMENSIONLESS BLADE
SPACING"): extend the upper surface's own inlet-far point along
beta_inlet until it reaches the same x-coordinate as the lower surface's
own inlet-far point; the resulting y-gap IS the blade pitch -- not a free
input to guess, a derived output of the geometry.

Real-gas generalization: only the thermodynamic relations are replaced --
R*(nu) = a_star/V(nu) (already shown numerically equivalent to inverting
this report's own perfect-gas f(R*) relation, Eq. 10b, for the perfect-gas
case) and local Mach number/Mach angle via this package's own
V_of_nu/a_of_V real-gas Prandtl-Meyer table. The marching recursion itself
(position via Mach-line/wall-segment intersection), the rotation formulas
(Eqs. 6/7), and the GSTAR/CSTAR/SIGMA geometry are pure kinematics/geometry,
unchanged by the thermodynamic model.

beta_outlet: ALWAYS derived from beta_inlet and M_inlet/M_outlet via
mass-flux continuity across the transition, rho*V*cos(beta) = const --
see _solve_beta_outlet's docstring. This is the real-gas generalization
of TN D-4421's own Eq. 9 ("BETAT"), verified to reproduce the report's
own Table II value (-68.7395 deg) to 10+ significant figures when
evaluated with perfect-gas relations, so it is the same physics as
Eq. 9, not a different formula standing in for it. It is deliberately
NOT an overridable free input (unlike Bufi & Cinnella (2018)'s
convention, which this module followed in earlier versions): an
inconsistent beta_outlet doesn't just distort the geometry, it produces
a self-intersecting wall with no warning that anything is wrong --
e.g. M_inlet=M_outlet with beta_inlet=0 has NO consistent solution
except beta_outlet=0 itself, and there is no way to tell from the
output alone that a self-intersecting result traces back to this rather
than a bug. If a specific exit flow angle is the actual design target,
choose M_inlet/M_outlet to hit it via continuity instead.

Units: this module works entirely in the SAME units as its FluidManager
(SI: Pa, K, m/s) for thermodynamic quantities, and returns GEOMETRY
nondimensionalized by r* (the physical radius of the sonic-velocity
streamline for whichever surface's vortex flow, in meters) unless an
explicit `r_star` length scale is supplied to rescale to physical units --
see `design_rotor_vortex_blade`'s docstring.
"""

import warnings

import numpy as np

from turbo_moc.core.thermo_characteristics import get_fluid_manager

__all__ = ["design_rotor_vortex_blade"]


def _solve_beta_outlet(manager, V_inlet, V_outlet, beta_inlet_rad):
    """
    Real-gas generalization of TN D-4421's Eq. 9 ("BETAT"): beta_outlet
    derived from beta_inlet and the inlet/outlet Mach numbers via mass-flux
    continuity across the transition, rho*V*cos(beta) = const, rather than
    taken as an independent free input. Eq. 9 itself is exactly this
    relation specialized to a perfect gas (rho/rho0, V/a0 as closed-form
    functions of M) -- verified numerically here: reproduces TN D-4421's
    own Table II value (BETAT=-68.7395 deg) to 10+ significant figures
    when evaluated with the perfect-gas relations, confirming the general
    (real-gas) form below is the same physics, not a different formula.

    Without this constraint, beta_outlet is a free parameter that can be
    picked inconsistently with beta_inlet/M_inlet/M_outlet for a given
    fluid -- e.g. M_inlet=M_outlet with beta_inlet=0 and a nonzero
    beta_outlet has no valid solution (continuity forces beta_outlet=0
    too) -- and the resulting transition-arc rotations produce a self-
    intersecting wall. Solving for beta_outlet from continuity instead
    guarantees a geometrically valid (though not necessarily still-sane
    for extreme inputs) result whenever one exists.

    Returns beta_outlet in radians, with the same sign convention as the
    rest of this module (negative for the "ordinary" turning direction
    matching TN D-4421's own worked example).
    """
    lhs = manager.rho_of_V(V_inlet) * V_inlet * np.cos(beta_inlet_rad)
    rhs_rate = manager.rho_of_V(V_outlet) * V_outlet
    cos_beta_outlet = lhs / rhs_rate
    if abs(cos_beta_outlet) > 1.0:
        raise ValueError(
            f"No real beta_outlet satisfies mass-flux continuity for these inputs "
            f"(cos(beta_outlet)={cos_beta_outlet:.4f} outside [-1,1]) -- "
            f"M_inlet/M_outlet/beta_inlet are too inconsistent with each other."
        )
    return -np.arccos(np.clip(cos_beta_outlet, -1.0, 1.0))


def _line_intersect(P1, d1, P2, d2):
    """Intersection of line P1+t*d1 with line P2+s*d2."""
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    b = np.array([P2[0] - P1[0], P2[1] - P1[1]])
    t, _s = np.linalg.solve(A, b)
    return np.array(P1) + t * np.array(d1)


def _arc_from_diameter(L, T, interior_ref, num_points=40):
    """
    LE/TE closure arc: a semicircle with L and T as the two ends of a
    DIAMETER (center = midpoint(L,T), radius = |L-T|/2). Tangent to the
    lower wall's own tangent line at L and to the upper wall's tangent
    line at T automatically, with no separate slope/projection step --
    provided T itself was already built as the intersection of the upper
    wall's own tangent line with the normal to the lower wall through L
    (see the LE/TE construction in design_rotor_vortex_blade). This is
    the exactly-determined case of "circle tangent to one point, tangent
    to a second line": 3 constraints on a circle's 3 DOF (center x,y,
    radius), unlike "circle through two points AND tangent at both"
    which is 4 constraints on 3 DOF and has no solution in general.

    Sweep direction is chosen via the sign of a cross product against
    interior_ref (a point inside the passage) so the arc bulges away from
    the passage -- this is what makes the LE and TE arcs come out with
    opposite (CW/CCW) handedness automatically. A raw distance comparison
    between the two candidate centers is NOT used here: since the two
    candidate centers are only 2R apart, their distances to a far
    interior_ref are nearly equal and the comparison is numerically
    unreliable.
    """
    L = np.asarray(L, dtype=float)
    T = np.asarray(T, dtype=float)
    center = 0.5 * (L + T)
    R = np.linalg.norm(T - L) / 2.0
    ang1 = np.arctan2(L[1] - center[1], L[0] - center[0])
    to_center = center - np.asarray(interior_ref, dtype=float)
    radial = L - center
    cross_z = to_center[0] * radial[1] - to_center[1] * radial[0]
    sign = -1.0 if cross_z >= 0 else 1.0
    angles = ang1 + sign * np.linspace(0, np.pi, num_points)
    return center[0] + R * np.cos(angles), center[1] + R * np.sin(angles)


def _wedge_from_gap(L, T, direction, half_angle_rad, num_points=40, tip_radius=0.0):
    """
    Wedge leading-edge closure: a symmetric wedge on the gap L-T, pointing
    upstream along ``direction`` (the inlet flow direction) with the given
    half-angle. Returned from T to L through the tip with ``num_points``
    points, like the semicircle it replaces, so the outline keeps its layout.

    With ``tip_radius`` > 0 the tip is a circular arc of that radius tangent
    to both flanks. Also returns the indices where the flanks end (one index,
    the tip, for a sharp wedge; the two arc ends for a rounded one).
    """
    L = np.asarray(L, dtype=float)
    T = np.asarray(T, dtype=float)
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    half_gap = 0.5 * np.linalg.norm(T - L)
    tip = 0.5 * (L + T) - unit * half_gap / np.tan(half_angle_rad)
    if tip_radius <= 0.0:
        count = max(num_points // 2 + 1, 2)
        to_tip = T + np.linspace(0.0, 1.0, count)[:, None] * (tip - T)
        to_wall = tip + np.linspace(0.0, 1.0, num_points - count + 1)[1:, None] * (L - tip)
        points = np.vstack([to_tip, to_wall])
        return points[:, 0], points[:, 1], [count - 1]
    flank = tip_radius / np.tan(half_angle_rad)
    if flank >= half_gap / np.sin(half_angle_rad):
        raise ValueError("Leading-edge radius too large for the wedge: lower le_te_ratio's radius or the half-angle.")
    center = tip + unit * tip_radius / np.sin(half_angle_rad)
    start = tip + flank * (T - tip) / np.linalg.norm(T - tip)
    end = tip + flank * (L - tip) / np.linalg.norm(L - tip)
    arc = max(num_points // 2, 4)
    first = (num_points - arc + 2) // 2
    last = num_points - first - arc + 2
    angle_start = np.arctan2(*(start - center)[::-1])
    sweep = (np.arctan2(*(end - center)[::-1]) - angle_start + np.pi) % (2 * np.pi) - np.pi
    angles = angle_start + np.linspace(0.0, sweep, arc)
    points = np.vstack([
        T + np.linspace(0.0, 1.0, first)[:, None] * (start - T),
        (center + tip_radius * np.column_stack([np.cos(angles), np.sin(angles)]))[1:],
        end + np.linspace(0.0, 1.0, last)[1:, None] * (L - end),
    ])
    return points[:, 0], points[:, 1], [first - 1, first + arc - 2]


def _ellipse_from_gap(L, T, outward, ratio, num_points=40):
    """
    Half ellipse closing the edge gap L-T: semi-minor axis b along the gap
    (half its width), semi-major axis a = ratio * b along ``outward`` (the
    flow direction pointing away from the blade). Like the semicircle it
    replaces, it runs from L to T with ``num_points`` points and leaves both
    ends tangent to the walls.
    """
    L = np.asarray(L, dtype=float)
    T = np.asarray(T, dtype=float)
    centre = 0.5 * (L + T)
    across = L - centre
    along = ratio * np.linalg.norm(across) * np.asarray(outward, dtype=float) / np.linalg.norm(outward)
    angles = np.linspace(0.0, np.pi, num_points)
    points = centre + np.outer(np.cos(angles), across) + np.outer(np.sin(angles), along)
    return points[:, 0], points[:, 1]


def _close_blade_le_te(lower, upper, pitch, beta_inlet_rad, beta_outlet_rad,
                        le_te_ratio, num_points, le_wedge_half_angle=None, le_round_tip=False,
                        le_ellipse_ratio=None, te_ellipse_ratio=None, translate=None):
    """
    Close the pressure (`lower`) and suction+pitch (`upper`) open walls
    into a finite solid blade with rounded leading/trailing edges, using
    the validated line-first-then-arc construction (see _arc_from_diameter).

    The upper wall is shifted a bit further than the bare `+pitch` used to
    build `upper` itself -- by `translate`, beyond pitch -- so a circular
    arc can be tangent to both walls' own tangent lines at the corners.
    `translate` is not a free guess: it is the unique value that makes the
    trailing-edge arc's radius equal a target r_TE = pitch/le_te_ratio
    (a ratio, so this works whether or not the geometry has been
    dimensionalized yet). The leading-edge radius then falls out as
    whatever that SAME translate produces at the other end -- it is a
    consequence, not an independently chosen target, and will differ from
    r_TE whenever beta_inlet != beta_outlet (a reacting blade).

    With ``le_wedge_half_angle`` [deg] the leading edge is closed by a sharp
    symmetric wedge on the same gap instead of the semicircle, so that a
    supersonic inflow meets weak attached shocks rather than a detached bow
    shock; ``le_radius`` is then zero. With ``le_round_tip`` the wedge tip is a
    circular arc with the trailing-edge radius pitch/le_te_ratio.

    A given ``translate`` is used as is (the edge radii then follow from it).

    Returns (closed_x, closed_y, diagnostics) where diagnostics has
    translate/le_radius/te_radius.
    """
    lower_x = np.asarray(lower["x"], dtype=float)
    lower_y = np.asarray(lower["y"], dtype=float)
    upper_x = np.asarray(upper["x"], dtype=float)
    upper_y = np.asarray(upper["y"], dtype=float)

    tan_bi = np.tan(beta_inlet_rad)
    tan_bo = np.tan(beta_outlet_rad)

    r_TE_target = pitch / le_te_ratio

    u_TE_unit = np.array([1.0, tan_bo])
    u_TE_unit /= np.linalg.norm(u_TE_unit)
    n_TE_unit = np.array([-u_TE_unit[1], u_TE_unit[0]])
    L1_check = np.array([lower_x[-1], lower_y[-1]])
    U1_notranslate = np.array([upper_x[-1], upper_y[-1]])
    D_TE_base = np.dot(U1_notranslate - L1_check, n_TE_unit)
    if translate is None:
        translate = (2.0 * r_TE_target - D_TE_base) / n_TE_unit[1]

    L0 = np.array([lower_x[0], lower_y[0]])
    L1 = np.array([lower_x[-1], lower_y[-1]])
    U0 = np.array([upper_x[0], upper_y[0] + translate])
    U1 = np.array([upper_x[-1], upper_y[-1] + translate])

    u_LE, n_LE = np.array([1.0, tan_bi]), np.array([-tan_bi, 1.0])
    u_TE, n_TE = np.array([1.0, tan_bo]), np.array([-tan_bo, 1.0])

    T_LE = _line_intersect(U0, u_LE, L0, n_LE)
    T_TE = _line_intersect(U1, u_TE, L1, n_TE)

    interior_ref = np.array([
        0.0,
        0.5 * (lower_y[len(lower_y) // 2] + upper_y[len(upper_y) // 2] + translate),
    ])
    le_x, le_y = _arc_from_diameter(L0, T_LE, interior_ref, num_points=num_points)
    te_x, te_y = _arc_from_diameter(L1, T_TE, interior_ref, num_points=num_points)
    if le_ellipse_ratio is not None:
        le_x, le_y = _ellipse_from_gap(L0, T_LE, -u_LE, le_ellipse_ratio, num_points)
    if te_ellipse_ratio is not None:
        te_x, te_y = _ellipse_from_gap(L1, T_TE, u_TE, te_ellipse_ratio, num_points)
    le_radius = float(0.5 * np.linalg.norm(T_LE - L0))
    le_breaks = []
    if le_wedge_half_angle is not None:
        le_radius = r_TE_target if le_round_tip else 0.0
        wedge_x, wedge_y, le_breaks = _wedge_from_gap(L0, T_LE, u_LE, np.radians(le_wedge_half_angle),
                                                      num_points, le_radius)
        le_x, le_y = wedge_x[::-1], wedge_y[::-1]
    te_radius = float(0.5 * np.linalg.norm(T_TE - L1))

    upper_rev_x = upper_x[::-1]
    upper_rev_y = (upper_y + translate)[::-1]
    le_arc_rev_x = np.asarray(le_x)[::-1]
    le_arc_rev_y = np.asarray(le_y)[::-1]

    closed_x = np.concatenate([
        lower_x, np.asarray(te_x)[1:], [U1[0]], upper_rev_x[1:], [T_LE[0]], le_arc_rev_x[1:],
    ])
    closed_y = np.concatenate([
        lower_y, np.asarray(te_y)[1:], [U1[1]], upper_rev_y[1:], [T_LE[1]], le_arc_rev_y[1:],
    ])

    diagnostics = {"translate": float(translate), "le_radius": le_radius, "te_radius": te_radius,
                   "le_breaks": [int(index) for index in le_breaks]}
    return closed_x, closed_y, diagnostics


def _cut_wall(wall, x_cut):
    """Open wall {"x","y"} truncated at the first crossing of x = x_cut (end point interpolated); also returns the
    wall's flow angle [rad] at the cut, from the last two points."""
    x, y = np.asarray(wall["x"], dtype=float), np.asarray(wall["y"], dtype=float)
    after = np.nonzero(x >= x_cut)[0]
    after = after[after > 0]
    if len(after) == 0:
        raise ValueError(f"tail_cut beyond the wall's trailing edge (x_cut {x_cut:.4f}, wall ends at {x.max():.4f})")
    i = int(after[0])
    w = (x_cut - x[i - 1]) / (x[i] - x[i - 1])
    xs = np.append(x[:i], x_cut)
    ys = np.append(y[:i], y[i - 1] + w * (y[i] - y[i - 1]))
    angle = float(np.arctan2(y[i] - y[i - 1], x[i] - x[i - 1]))
    return {"x": xs.tolist(), "y": ys.tolist()}, angle


def _displacement_thickness(manager, x, y, nu, length_scale, viscosity, factor=1.0, method="flat_plate"):
    """Turbulent flat-plate displacement thickness along one wall, from the leading edge, in wall units.

    delta* = 0.046 s Re_s^-0.2 (1/7 power law), with Re_s from the local edge state of the vortex design
    (rho, V at the wall's Prandtl-Meyer angle) and the arc length s in metres (``length_scale`` metres per
    wall unit). Fully turbulent from the leading edge, no pressure-gradient history: a first-order allowance
    in the spirit of Bufi's RODEC correction. A barotropic boundary layer has no density change across it
    (rho = rho(p), p constant across the layer), so the incompressible form applies.
    ``method="head"``: integral method with the wall's pressure gradient instead (`_head_integral`); the CFD suction-
    side delta* in the rear recompression is 2-4 x the flat plate (doe/bl_check.py, 2026-12-03).
    """
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))]) * length_scale
    V = np.array([manager.V_of_nu(float(value)) for value in nu])
    rho = np.array([float(manager.rho_of_V(value)) for value in V])
    if method == "head":
        return factor * _head_integral(s, V, rho, viscosity)[0] / length_scale
    reynolds = np.maximum(rho * V * s / viscosity, 1.0)
    return factor * 0.046 * s * reynolds ** -0.2 / length_scale


H_SEPARATION = 2.4  # Head's method: turbulent separation for a shape factor of about 2.0-2.4 (Cebeci & Bradshaw)


def _head_H1(H):
    H = np.maximum(H, 1.11)
    return np.where(H <= 1.6, 3.3 + 0.8234 * (H - 1.1) ** -1.287, 3.3 + 1.5501 * (H - 0.6778) ** -3.064)


def _head_H(H1):
    """Inverse of _head_H1 (monotone decreasing), by bisection on a table."""
    table = np.linspace(1.11, 3.5, 2000)
    h1 = _head_H1(table)
    return float(np.interp(H1, h1[::-1], table[::-1]))


def _head_integral(s, V, rho, viscosity):
    """Turbulent integral boundary layer with the pressure gradient of the design's own edge velocity (2026-12-03).

    Momentum integral, edge density varying along the wall (barotropic: no density change across the layer):
        d theta/ds = Cf/2 - theta [(H + 2) dV/ds / V + d rho/ds / rho]
    Head's entrainment equation, d(rho V theta H1)/ds = rho V F(H1), F = 0.0306 (H1 - 3)^-0.6169, with Head's H1(H)
    and the Ludwieg-Tillmann skin friction Cf = 0.246 10^(-0.678 H) Re_theta^-0.268. Start: turbulent 1/7 flat plate
    at the first station (theta = 7/72 x 0.37 s Re_s^-0.2, H 1.286). Marched with Heun steps on the wall stations; H is
    capped at H_SEPARATION past separation (the method does not hold there). Returns delta* [m], theta [m], H and the
    first arc length [m] where H reaches H_SEPARATION (None if attached)."""
    s, V, rho = map(np.asarray, (s, V, rho))
    dV, drho = np.gradient(V, s, edge_order=1), np.gradient(rho, s, edge_order=1)
    n = len(s)
    theta, H = np.zeros(n), np.zeros(n)
    s0 = max(s[1], 1e-6)
    theta[0] = 7 / 72 * 0.37 * s0 * max(rho[0] * V[0] * s0 / viscosity, 1.0) ** -0.2
    H[0] = 1.286
    sep = None

    def rhs(i, th, h):
        re_t = max(rho[i] * V[i] * th / viscosity, 10.0)
        cf = 0.246 * 10 ** (-0.678 * h) * re_t ** -0.268
        dth = cf / 2 - th * ((h + 2) * dV[i] / V[i] + drho[i] / rho[i])
        h1 = float(_head_H1(h))
        F = 0.0306 * max(h1 - 3.0, 1e-3) ** -0.6169
        # d(rho V theta H1)/ds = rho V F  ->  dH1/ds = [F - H1 (d theta/ds + theta (dV/V + drho/rho))] / theta
        dh1 = (F - h1 * (dth + th * (dV[i] / V[i] + drho[i] / rho[i]))) / th
        return dth, dh1

    for i in range(n - 1):
        ds = s[i + 1] - s[i]
        th, h = theta[i], H[i]
        h1 = float(_head_H1(h))
        a_th, a_h1 = rhs(i, th, h)
        th_p = max(th + ds * a_th, 1e-9)
        h_p = min(max(_head_H(h1 + ds * a_h1), 1.11), H_SEPARATION)
        b_th, b_h1 = rhs(i + 1, th_p, h_p)
        theta[i + 1] = max(th + 0.5 * ds * (a_th + b_th), 1e-9)
        H[i + 1] = min(max(_head_H(h1 + 0.5 * ds * (a_h1 + b_h1)), 1.11), H_SEPARATION)
        if sep is None and H[i + 1] >= H_SEPARATION:
            sep = float(s[i + 1])
    return H * theta, theta, H, sep


def _offset_into_blade(wall, other, thickness):
    """Move an open wall polyline by ``thickness`` along its normal, towards the blade interior (``other``)."""
    x, y = np.asarray(wall["x"], dtype=float), np.asarray(wall["y"], dtype=float)
    tx, ty = np.gradient(x), np.gradient(y)
    norm = np.hypot(tx, ty)
    nx, ny = -ty / norm, tx / norm
    middle = len(x) // 2
    # Towards the NEAREST point of the other wall (straight across the blade). The mean of the other wall picked the
    # wrong side for the pressure wall of strongly cambered reaction sections (wall midpoint and other-wall mean at
    # nearly the same height): delta* was applied into the passage there (found 2026-11-17).
    ox, oy = np.asarray(other["x"], dtype=float), np.asarray(other["y"], dtype=float)
    nearest = int(np.argmin(np.hypot(ox - x[middle], oy - y[middle])))
    towards = np.array([ox[nearest] - x[middle], oy[nearest] - y[middle]])
    sign = 1.0 if nx[middle] * towards[0] + ny[middle] * towards[1] > 0 else -1.0
    return {"x": (x + sign * thickness * nx).tolist(), "y": (y + sign * thickness * ny).tolist()}


TE_RAMP = 0.25  # Fraction of each wall's arc length over which te_thickness_ratio reshapes the wall


def _te_ramp(wall):
    """Smooth 0 -> 1 weight (C1 smoothstep) over the last TE_RAMP of a wall's arc length."""
    x, y = np.asarray(wall["x"], dtype=float), np.asarray(wall["y"], dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    t = np.clip((s / s[-1] - (1.0 - TE_RAMP)) / TE_RAMP, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _set_te_thickness(lower, upper, pitch, beta_inlet_rad, beta_outlet_rad, diag, ratio, closure, iterations=4):
    """Trailing-edge gap = ratio x leading-edge gap, by a ramped wall offset near the TE (see te_thickness_ratio).
    The closure shift is kept, so the leading edge and the spacing do not change. A few passes absorb the small
    difference between the wall-normal offset and the gap measured normal to the outflow."""
    target = ratio * 2.0 * diag["le_radius"]
    ramp_lower, ramp_upper = _te_ramp(lower), _te_ramp(upper)
    walls, shift = (lower, upper), 0.0
    for _ in range(iterations):
        shift += 0.5 * (target - 2.0 * diag["te_radius"])  # per side, outward positive
        walls = (_offset_into_blade(lower, upper, -shift * ramp_lower),
                 _offset_into_blade(upper, lower, -shift * ramp_upper))
        blade_x, blade_y, diag = _close_blade_le_te(walls[0], walls[1], pitch, beta_inlet_rad, beta_outlet_rad,
                                                    translate=diag["translate"], **closure)
        if abs(2.0 * diag["te_radius"] - target) < 1e-6 * max(target, 1e-12):
            break
    return blade_x, blade_y, diag, walls[0], walls[1]


def _V_of_M(manager, M_target):
    """
    Real-gas velocity at a prescribed Mach number, along the FluidManager's
    own isentrope (self.s0). Inverts M(V) = V / a_of_V(V) by bisection --
    a_of_V is a cheap spline lookup (see FluidManager._build_nu_table), so
    this is not a real thermodynamic call, just root-finding on the table.

    M(V) need not be monotone: on a wet-to-dry expansion the HEM sound speed
    jumps up at the dew line and M drops, so a Mach number in that band is
    reached at up to three velocities. The flow reaches the first one (smallest
    V) first, so the bisection runs in the first table interval where M(V)
    crosses M_target; a warning flags the ambiguity.
    """
    V_nodes = np.asarray(manager._nu_V_table, dtype=float)
    r_nodes = V_nodes / manager._spline_a_of_V(V_nodes) - M_target

    def resid(V):
        return V / manager.a_of_V(V) - M_target

    if r_nodes[0] > 0:
        raise ValueError(f"M_target={M_target} is below the table's minimum resolvable Mach number")
    above = r_nodes >= 0
    if not above.any():
        raise ValueError(f"M_target={M_target} exceeds the table's range -- rebuild with a wider table")
    k = int(np.argmax(above))
    if k == 0:
        return float(V_nodes[0])
    if np.count_nonzero(np.diff(np.sign(r_nodes)) != 0) > 1:
        warnings.warn(f"M(V) is not monotone on this isentrope (wet-to-dry expansion?): M_target={M_target} is "
                      "reached at more than one velocity; using the first one along the expansion.", stacklevel=2)

    lo, hi = float(V_nodes[k - 1]), float(V_nodes[k])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if resid(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _R_star(manager, nu):
    """R*(nu) = a_star/V(nu) -- real-gas generalization of TN D-4421 Eq. 10b/13,
    verified numerically equivalent to inverting that perfect-gas closed form."""
    V = manager.V_of_nu(float(nu))
    return manager.a_star / V


def _mach_angle(manager, R_star):
    """Mach angle mu = arcsin(1/M) at the state whose vortex-flow radius is R_star."""
    V = manager.a_star / R_star
    M = V / manager.a_of_V(V)
    return np.arcsin(np.clip(1.0 / M, -1.0, 1.0))


def _lower_arc_march(manager, nu_far, nu_wall, delnu, num_points):
    """
    Port of TN D-4421's 'CALCULATE COORDINATES FOR LOWER TRANSITION ARC'
    loop: marches from the wall (nu=nu_wall, local (x,y)=(0,R_wall)) toward
    nu_far, finding each wall point as the intersection of the local Mach
    line (through a reference point on the major vortex characteristic)
    with the previous wall segment. Real-gas generalized via _R_star/
    _mach_angle. The Mach line through reference point k is inclined at
    phi_k + mu_k, the exact simple-wave characteristic; the original FORTRAN
    averages this with the previous point's phi + mu, which only lowers the
    first-order discretization error (by ~30 % at a given num_points).
    Returns (x, y) arrays, local unrotated frame, index 0 = wall, index -1 =
    far/uniform-flow end.
    """
    KMN = num_points - 1
    delv = (nu_far - nu_wall) / KMN if KMN > 0 else 0.0
    R_wall = _R_star(manager, nu_wall)
    V = nu_far

    PHIKP1 = -(V - nu_wall) + KMN * delv
    TXLO, TYLO = 0.0, R_wall
    xs, ys = [TXLO], [TYLO]
    ref_xs, ref_ys = [], []

    for KK in range(1, KMN + 1):
        K = (KMN + 1) - KK
        PHIK = PHIKP1 - delv
        nu_k = V - (K - 1) * delv  # matches F(V,FN=K)=2V-...-2(K-1)delv <-> nu_k = V-(K-1)*delv
        TR = _R_star(manager, nu_k)
        TX, TY = TR * np.sin(PHIK), TR * np.cos(PHIK)
        EMWK = np.tan(-PHIKP1)
        UMK = _mach_angle(manager, TR)
        EMK = -np.tan(PHIK + UMK)
        TEMP = TYLO - EMWK * TXLO
        TEMPP = TY - EMK * TX
        TEMPPP = EMK - EMWK
        TXLO = (TEMP - TEMPP) / TEMPPP
        TYLO = (EMK * TEMP - EMWK * TEMPP) / TEMPPP
        PHIKP1 = PHIK
        xs.append(TXLO)
        ys.append(TYLO)
        ref_xs.append(TX)
        ref_ys.append(TY)

    return np.array(xs), np.array(ys), np.array(ref_xs), np.array(ref_ys)


def _upper_arc_march(manager, nu_far, nu_wall, delnu, num_points):
    """
    Port of TN D-4421's 'CALCULATE COORDINATES FOR UPPER TRANSITION ARC'
    loop -- genuinely different sign conventions from the lower-arc block
    in the original FORTRAN (not a simple mirror image), reproduced
    faithfully here. nu_wall > nu_far (the upper/suction surface increases
    the Mach number relative to the far/uniform-flow value). Mach line at
    the exact phi_j + mu_j, as in _lower_arc_march.
    """
    JMN = num_points - 1
    delv = (nu_wall - nu_far) / JMN if JMN > 0 else 0.0
    R_wall = _R_star(manager, nu_wall)
    V = nu_far

    PHIJP1 = -(nu_wall - V) + JMN * delv
    TXUP, TYUP = 0.0, R_wall
    xs, ys = [TXUP], [TYUP]
    ref_xs, ref_ys = [], []

    for JJ in range(1, JMN + 1):
        J = (JMN + 1) - JJ
        PHIJ = PHIJP1 - delv
        FN = -J + 2
        nu_j = V - (FN - 1) * delv
        TR = _R_star(manager, nu_j)
        TX, TY = TR * np.sin(PHIJ), TR * np.cos(PHIJ)
        EMWJ = np.tan(-PHIJP1)
        UMJ = _mach_angle(manager, TR)
        EMJ = np.tan(-PHIJ + UMJ)
        TEMP = TYUP - EMWJ * TXUP
        TEMPP = TY - EMJ * TX
        TEMPPP = EMJ - EMWJ
        TXUP = (TEMP - TEMPP) / TEMPPP
        TYUP = (EMJ * TEMP - EMWJ * TEMPP) / TEMPPP
        PHIJP1 = PHIJ
        xs.append(TXUP)
        ys.append(TYUP)
        ref_xs.append(TX)
        ref_ys.append(TY)

    return np.array(xs), np.array(ys), np.array(ref_xs), np.array(ref_ys)


def _rotate_inlet(x, y, alpha):
    """TN D-4421: XLOWN=Y*sin(a)+X*cos(a), YLOWN=Y*cos(a)-X*sin(a)."""
    s, c = np.sin(alpha), np.cos(alpha)
    return y * s + x * c, y * c - x * s


def _rotate_outlet(x, y, alpha):
    """TN D-4421: XLOWO=Y*sin(a)-X*cos(a), YLOWO=Y*cos(a)+X*sin(a) (note:
    genuinely different sign pattern from _rotate_inlet, not a typo)."""
    s, c = np.sin(alpha), np.cos(alpha)
    return y * s - x * c, y * c + x * s


def _surface(manager, nu_inlet, nu_outlet, nu_wall, beta_inlet_rad, beta_outlet_rad,
             is_upper, num_points):
    """
    One full surface (pressure or suction): inlet transition arc + circular
    arc + outlet transition arc, in a single local frame (own vortex center
    at the origin), per TN D-4421 Eqs. 6/7 (rotation angles) + the marching
    functions above (position).
    """
    if is_upper:
        alpha_in = (nu_wall - nu_inlet) - beta_inlet_rad
        alpha_out = -((nu_wall - nu_outlet) + beta_outlet_rad)
        x_in_l, y_in_l, refx_in_l, refy_in_l = _upper_arc_march(manager, nu_inlet, nu_wall, None, num_points)
        x_out_l, y_out_l, refx_out_l, refy_out_l = _upper_arc_march(manager, nu_outlet, nu_wall, None, num_points)
    else:
        alpha_in = (nu_inlet - nu_wall) - beta_inlet_rad
        alpha_out = -((nu_outlet - nu_wall) + beta_outlet_rad)
        x_in_l, y_in_l, refx_in_l, refy_in_l = _lower_arc_march(manager, nu_inlet, nu_wall, None, num_points)
        x_out_l, y_out_l, refx_out_l, refy_out_l = _lower_arc_march(manager, nu_outlet, nu_wall, None, num_points)

    x_in, y_in = _rotate_inlet(x_in_l, y_in_l, alpha_in)
    x_out, y_out = _rotate_outlet(x_out_l, y_out_l, alpha_out)
    refx_in, refy_in = _rotate_inlet(refx_in_l, refy_in_l, alpha_in)
    refx_out, refy_out = _rotate_outlet(refx_out_l, refy_out_l, alpha_out)

    # Mach-line (characteristic) segments: reference point on the major
    # vortex characteristic -> the wall point it locates via intersection
    # with the previous wall segment. Wall points on the inlet arc are
    # xs[1:] in the ORIGINAL (unreversed) marching order, i.e. x_in[1:]
    # before the [::-1] flip used for the final wall polyline.
    mach_in = [
        (float(refx_in[k]), float(refy_in[k]), float(x_in[k + 1]), float(y_in[k + 1]))
        for k in range(len(refx_in))
    ]
    mach_out = [
        (float(refx_out[k]), float(refy_out[k]), float(x_out[k + 1]), float(y_out[k + 1]))
        for k in range(len(refx_out))
    ]

    R_wall_star = _R_star(manager, nu_wall)
    n_circ = max(num_points, int(abs(np.degrees(alpha_out - alpha_in))) + 2)
    angle_circ = np.linspace(alpha_in, alpha_out, n_circ)
    x_circ = R_wall_star * np.sin(angle_circ)
    y_circ = R_wall_star * np.cos(angle_circ)

    x = np.concatenate([x_in[::-1], x_circ[1:-1], x_out])
    y = np.concatenate([y_in[::-1], y_circ[1:-1], y_out])
    # Wall Prandtl-Meyer angle: the marching steps nu linearly from the arc's wall value to its far value
    nu = np.concatenate([np.linspace(nu_wall, nu_inlet, len(x_in))[::-1], np.full(n_circ - 2, nu_wall),
                         np.linspace(nu_wall, nu_outlet, len(x_out))])

    return {
        "x": x, "y": y, "nu": nu,
        "x_inlet_far": float(x_in[-1]), "y_inlet_far": float(y_in[-1]),
        "x_outlet_far": float(x_out[-1]), "y_outlet_far": float(y_out[-1]),
        "R_wall_star": float(R_wall_star),
        "alpha_inlet": float(alpha_in), "alpha_outlet": float(alpha_out),
        "mach_lines_inlet": mach_in, "mach_lines_outlet": mach_out,
    }


def design_rotor_vortex_blade(
    fluid_name,
    P0_rel, T0_rel,
    M_inlet, M_outlet,
    M_lower, M_upper,
    beta_inlet,
    backend="HEOS",
    Q0_rel=float("nan"),
    r_star=None,
    num_points=60,
    le_te_ratio=25.0,
    le_wedge_half_angle=None,
    le_round_tip=False,
    le_ellipse_ratio=None,
    te_ellipse_ratio=None,
    boundary_layer=None,
    te_thickness_ratio=None,
    flare=None,
):
    """
    Design a supersonic rotor blade section by the vortex-flow method,
    following NASA TN D-4421 (Goldman & Scullin, 1968) -- see this module's
    docstring for exactly how, why it replaced earlier (Paniagua Eq. 17
    based) attempts in this module.

    Parameters
    ----------
    fluid_name : str
        CoolProp fluid name.
    P0_rel, T0_rel : float
        Relative-frame stagnation pressure [Pa] and temperature [K] at the
        rotor inlet (subcooled-liquid/single-phase convention -- pass
        Q0_rel in [0,1] instead for a saturated two-phase inlet).
    M_inlet, M_outlet : float
        Relative Mach number far upstream/downstream of the rotor (in the
        uniform-flow regions, before/after the transition arcs). Together
        with beta_inlet these set the degree of reaction: M_outlet=M_inlet
        is the pure-impulse case (no static enthalpy drop across the
        rotor); M_outlet != M_inlet gives a reacting blade.
    M_lower, M_upper : float
        Constant Mach number held on the pressure (concave/lower) and
        suction (convex/upper) circular arcs.
    beta_inlet : float
        Relative flow angle [deg] from the axial direction at inlet --
        the only free flow-angle input. beta_outlet is ALWAYS derived
        from beta_inlet/M_inlet/M_outlet via mass-flux continuity
        (rho*V*cos(beta) = const across the transition) -- the real-gas
        generalization of TN D-4421's own Eq. 9, see `_solve_beta_outlet`'s
        docstring -- not a free input, by design: an inconsistent
        beta_outlet doesn't just distort the geometry, it produces a
        self-intersecting wall (mass isn't actually conserved), with no
        warning otherwise. If you want a specific exit flow angle, choose
        M_inlet/M_outlet to hit it via continuity rather than overriding
        beta_outlet directly (not currently supported -- would mean
        solving continuity for M_outlet given both betas instead).
    r_star : float or None
        Physical radius [m] of the sonic-velocity streamline to rescale
        the (nondimensional) geometry by. None returns x*, y* (units of
        r*, i.e. dimensionless).
    num_points : int
        Points per transition arc (endpoints included) -- a fine-grained
        stand-in for TN D-4421's explicit Delta-nu marching.
    le_te_ratio : float
        Target pitch/r_TE ratio used to size the rounded leading/trailing
        edges that close the solid blade (default 25). The upper wall's
        extra shift beyond `pitch` is solved so the trailing-edge arc's
        radius hits pitch/le_te_ratio exactly; the leading-edge radius is
        then whatever that same shift produces at the other end (equal to
        the TE radius only for the pure-impulse, beta_inlet==beta_outlet
        case) -- see `_close_blade_le_te`'s docstring.
    le_wedge_half_angle : float or None
        Close the leading edge with a sharp wedge of this half-angle [deg]
        instead of the semicircle (the trailing edge stays rounded).
    le_round_tip : bool
        Round the wedge tip with a circular arc of the trailing-edge radius
        pitch/le_te_ratio.
    le_ellipse_ratio, te_ellipse_ratio : float or None
        Close the leading/trailing edge with a half ellipse of this semiaxis
        ratio a/b instead of the semicircle: b is half the edge gap, a lies
        along the flow direction (Mushtaq et al.: 3.2 at the leading edge,
        5 at the trailing edge).
    boundary_layer : dict or None
        Displacement-thickness correction: ``{"chord": [m], "viscosity": [Pa s], "factor": 1.0}``. Both walls
        move into the blade by the turbulent delta*(s) of their own vortex-design edge state (see
        `_displacement_thickness`), so the viscous passage keeps the inviscid area distribution; ``chord``
        gives the metres per design unit. The spacing stays the inviscid one, so the captured inflow is
        unchanged and the trailing edge thins by the two delta*s.
    te_thickness_ratio : float or None
        Trailing-edge thickness as a fraction of the leading-edge thickness (1.0: equal edges). The single
        closure shift sets both edge gaps, and the boundary-layer offset thins the trailing edge, so the two
        edges otherwise differ. With this option both walls are moved outwards (inwards for a thinner target)
        by a smooth ramp over the last ``TE_RAMP`` of their arc length, zero upstream of it, until the
        trailing-edge gap is the target; the blade is then closed again with the same shift, so the leading
        edge, the spacing, the starting check and the unique incidence are unchanged. None keeps the closure.

    Returns
    -------
    dict
        Flat, JSON-safe dict: ``pressure``/``suction`` (each {"x","y"},
        nondimensional by r* unless r_star given, in each surface's OWN
        local frame -- own vortex center at the origin -- plus
        ``mach_lines_inlet``/``mach_lines_outlet``, lists of
        (x0,y0,x1,y1) characteristic segments from the marching recursion).
        ``suction`` additionally carries ``extension_inlet``/
        ``extension_outlet`` (x0,y0,x1,y1): straight stubs continuing the
        suction surface at beta_inlet/beta_outlet out to pressure's far-
        corner x -- see the module docstring's "IMPORTANT" note for why
        these do NOT meet pressure (they bound the passage to the NEXT
        blade, offset by `pitch`, not this blade's own pressure side).
        Also: ``pitch`` (TN D-4421's GSTAR: the natural blade-to-blade
        spacing derived from the geometry, not a free input), ``chord``
        (CSTAR, the lower surface's own inlet-far-to-outlet-far distance),
        ``solidity`` (chord/pitch), and the design parameters echoed back.
    """
    manager = get_fluid_manager(fluid_name, backend, P0_rel, T0_rel, Q0_rel)

    V_inlet = _V_of_M(manager, M_inlet)
    V_outlet = _V_of_M(manager, M_outlet)
    V_lower = _V_of_M(manager, M_lower)
    V_upper = _V_of_M(manager, M_upper)

    nu_inlet = manager.nu_of_V(V_inlet)
    nu_outlet = manager.nu_of_V(V_outlet)
    nu_lower = manager.nu_of_V(V_lower)
    nu_upper = manager.nu_of_V(V_upper)

    beta_inlet_rad = np.radians(beta_inlet)
    flare_diag = None
    if flare is not None:
        # Span-flared channel (2026-11-28): quasi-3D characteristic outlet transition, exit angle from continuity with
        # the height ratio (core.vortex_blade_flared). ``flare`` is the meridional channel's {ratio, end[, start]}.
        from turbo_moc.core.vortex_blade_flared import flared_surfaces
        pressure, suction, beta_outlet_rad, flare_diag = flared_surfaces(
            manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, flare, num_points=num_points)
    else:
        beta_outlet_rad = _solve_beta_outlet(manager, V_inlet, V_outlet, beta_inlet_rad)
        pressure = _surface(manager, nu_inlet, nu_outlet, nu_lower,
                             beta_inlet_rad, beta_outlet_rad, is_upper=False, num_points=num_points)
        suction = _surface(manager, nu_inlet, nu_outlet, nu_upper,
                            beta_inlet_rad, beta_outlet_rad, is_upper=True, num_points=num_points)
    beta_outlet = float(np.degrees(beta_outlet_rad))

    # TN D-4421 "CALCULATE G*": extend the upper surface's own inlet-far
    # point along beta_inlet until it reaches the lower surface's own
    # inlet-far x-coordinate; the y-gap is the natural blade pitch.
    tan_bi = np.tan(beta_inlet_rad)
    y_last_i = suction["y_inlet_far"] + tan_bi * (pressure["x_inlet_far"] - suction["x_inlet_far"])
    pitch = pressure["y_inlet_far"] - y_last_i

    chord = float(np.hypot(pressure["x_outlet_far"] - pressure["x_inlet_far"],
                            pressure["y_outlet_far"] - pressure["y_inlet_far"]))
    solidity = chord / pitch if pitch != 0 else float("inf")

    scale = 1.0 if r_star is None else float(r_star)

    def _pack(surf):
        def _scale_lines(lines):
            return [(x0 * scale, y0 * scale, x1 * scale, y1 * scale) for x0, y0, x1, y1 in lines]
        return {
            "x": (surf["x"] * scale).tolist(),
            "y": (surf["y"] * scale).tolist(),
            "R_wall_star": surf["R_wall_star"] * scale,
            "mach_lines_inlet": _scale_lines(surf["mach_lines_inlet"]),
            "mach_lines_outlet": _scale_lines(surf["mach_lines_outlet"]),
        }

    pressure_packed = _pack(pressure)
    suction_packed = _pack(suction)

    # Beyond each transition arc's far corner, the flow is uniform (straight,
    # at beta_inlet/beta_outlet), so the surface itself asymptotes to a
    # straight line at that angle -- NOT a diagonal jump to the other
    # surface's corner (that earlier "sharp LE/TE" closure was wrong: pressure
    # and suction of the SAME blade extended this way are PARALLEL lines,
    # offset by exactly `pitch`, so they never meet -- this is the ordinary
    # cascade far-field picture, pressure of one blade running parallel to
    # suction of the next). Extend the suction surface's own corners by a
    # straight stub in the local flow direction, out to the pressure
    # surface's far-corner x, so the two curves can be compared directly;
    # the vertical gap between the stub's end and pressure's actual corner
    # is exactly `pitch` by construction.
    tan_bo = np.tan(beta_outlet_rad)
    x0i, y0i = suction["x_inlet_far"], suction["y_inlet_far"]
    x1i = pressure["x_inlet_far"]
    y1i = y0i + tan_bi * (x1i - x0i)
    x0o, y0o = suction["x_outlet_far"], suction["y_outlet_far"]
    x1o = pressure["x_outlet_far"]
    y1o = y0o + tan_bo * (x1o - x0o)
    suction_packed["extension_inlet"] = (x0i * scale, y0i * scale, x1i * scale, y1i * scale)
    suction_packed["extension_outlet"] = (x0o * scale, y0o * scale, x1o * scale, y1o * scale)

    # Lower/upper walls of the blade as separate OPEN curves (not merged
    # into the closed "blade" polygon above) -- lower is just `pressure`
    # again; upper is `suction` shifted by +pitch (the curve the blade
    # closure actually uses), which isn't otherwise exposed on its own
    # (the plain "suction" key is the UNshifted surface). Handy for
    # scripts that want to translate/compare the two walls independently
    # rather than only the pre-closed polygon.
    blade_lower = {"x": pressure_packed["x"], "y": pressure_packed["y"]}
    blade_upper = {
        "x": suction_packed["x"],
        "y": [y + pitch * scale for y in suction_packed["y"]],
    }
    displacement, translate = None, None
    if boundary_layer is not None:
        # Spacing of the inviscid blade, kept: the inflow captured per passage stays the design one, and the
        # walls alone open by delta* (the trailing edge thins by the two delta*s instead)
        translate = _close_blade_le_te(blade_lower, blade_upper, pitch * scale, beta_inlet_rad, beta_outlet_rad,
                                       le_te_ratio=le_te_ratio, num_points=num_points)[2]["translate"]
        walls_x = np.concatenate([blade_lower["x"], blade_upper["x"]])
        length_scale = float(boundary_layer["chord"]) / float(np.ptp(walls_x))
        factor = float(boundary_layer.get("factor", 1.0))
        bl_method = str(boundary_layer.get("method", "flat_plate"))
        lower_delta = _displacement_thickness(manager, blade_lower["x"], blade_lower["y"], pressure["nu"],
                                              length_scale, float(boundary_layer["viscosity"]), factor, bl_method)
        upper_delta = _displacement_thickness(manager, blade_upper["x"], blade_upper["y"], suction["nu"],
                                              length_scale, float(boundary_layer["viscosity"]), factor, bl_method)
        blade_lower, blade_upper = (_offset_into_blade(blade_lower, blade_upper, lower_delta),
                                    _offset_into_blade(blade_upper, blade_lower, upper_delta))
        displacement = {"lower_max_m": float(lower_delta.max() * length_scale),
                        "upper_max_m": float(upper_delta.max() * length_scale),
                        "lower_m": (lower_delta * length_scale).tolist(), "upper_m": (upper_delta * length_scale).tolist()}

    te_direction_rad = beta_outlet_rad
    uncut_frame = {}
    tail_cut = None if flare is None else flare.get("tail_cut")
    if tail_cut is not None:
        # 2026-11-29: the flare-aware blade ends in a long, almost unloaded sliver (CFD loading of x70u40 fa is zero
        # from ~0.72 c_ax): an unloaded tail leaves w_t unchanged, like a vaneless gap, so it is cut at ``tail_cut``
        # (fraction of the walls' axial extent) and closed there along the local mean wall direction. The spacing
        # stays that of the uncut blade, so the leading edge, the inflow and the starting check are unchanged.
        if translate is None:
            translate = _close_blade_le_te(blade_lower, blade_upper, pitch * scale, beta_inlet_rad, beta_outlet_rad,
                                           le_te_ratio=le_te_ratio, num_points=num_points)[2]["translate"]
        uncut_x, uncut_y, _ = _close_blade_le_te(
            blade_lower, blade_upper, pitch * scale, beta_inlet_rad, beta_outlet_rad, le_te_ratio=le_te_ratio,
            num_points=num_points, le_wedge_half_angle=le_wedge_half_angle, le_round_tip=le_round_tip,
            le_ellipse_ratio=le_ellipse_ratio, te_ellipse_ratio=te_ellipse_ratio, translate=translate)
        # The mesh scales the blade by its axial chord: declare the UNCUT one, so the cut blade keeps the size of the
        # flare-aware design and the channel (chord, flare window) stays that of the uncut blade, the flare then
        # finishing behind the cut trailing edge (geometry.rotor_blade.build_rotor_design reads both keys)
        i_le = int(np.argmin(uncut_x))
        uncut_frame = {"axial_chord": float(np.ptp(uncut_x)),
                       "leading_edge_point": [float(uncut_x[i_le]), float(uncut_y[i_le])]}
        walls_x = np.concatenate([blade_lower["x"], blade_upper["x"]])
        x_cut = float(walls_x.min() + float(tail_cut) * np.ptp(walls_x))
        blade_lower, lower_angle = _cut_wall(blade_lower, x_cut)
        blade_upper, upper_angle = _cut_wall(blade_upper, x_cut)
        te_direction_rad = 0.5 * (lower_angle + upper_angle)
        flare_diag = dict(flare_diag, tail_cut=float(tail_cut), te_direction_deg=float(np.degrees(te_direction_rad)),
                          te_gap=float(np.hypot(blade_upper["x"][-1] - blade_lower["x"][-1],
                                                blade_upper["y"][-1] + translate - blade_lower["y"][-1])))

    # Solid single-blade cross-section, LE/TE closed by circular-arc
    # fillets: lower wall (pressure) -> TE arc -> TE straight stub ->
    # upper wall (suction+pitch, reversed) -> LE straight stub -> LE arc
    # (reversed) -> back to the lower wall's own start. See
    # `_close_blade_le_te`/`_arc_from_diameter` for the construction
    # (line built first via plain 2-line intersection, then the arc is a
    # semicircle on that line as its diameter -- exactly-determined, no
    # circle-through-two-tangent-points overconstraint).
    blade_x, blade_y, le_te_diag = _close_blade_le_te(
        blade_lower, blade_upper, pitch * scale, beta_inlet_rad, te_direction_rad,
        le_te_ratio=le_te_ratio, num_points=num_points, le_wedge_half_angle=le_wedge_half_angle,
        le_round_tip=le_round_tip, le_ellipse_ratio=le_ellipse_ratio, te_ellipse_ratio=te_ellipse_ratio,
        translate=translate,
    )
    if te_thickness_ratio is not None:
        blade_x, blade_y, le_te_diag, blade_lower, blade_upper = _set_te_thickness(
            blade_lower, blade_upper, pitch * scale, beta_inlet_rad, beta_outlet_rad, le_te_diag,
            float(te_thickness_ratio), dict(le_te_ratio=le_te_ratio, num_points=num_points,
                                            le_wedge_half_angle=le_wedge_half_angle, le_round_tip=le_round_tip,
                                            le_ellipse_ratio=le_ellipse_ratio, te_ellipse_ratio=te_ellipse_ratio))

    spacing = pitch * scale + le_te_diag["translate"]
    if flare is not None:  # The flared outlet turns further: the closed blade must still not cross itself
        from shapely.geometry import LinearRing
        if not LinearRing(np.column_stack([blade_x, blade_y])).is_simple:
            raise ValueError("Flared vortex blade crosses itself (negative thickness where the passage turns): "
                             "open the flare earlier or lower its ratio.")
    return {
        "pressure": pressure_packed,
        "suction": suction_packed,
        "blade_lower": blade_lower,
        "blade_upper": blade_upper,
        "blade": {
            "x": blade_x.tolist(), "y": blade_y.tolist(),
            "closure": "circular_arc_le_te_fillet",
            "le_radius": le_te_diag["le_radius"],
            "te_radius": le_te_diag["te_radius"],
            "translate": le_te_diag["translate"],
            "le_breaks": le_te_diag["le_breaks"],
        },
        "fluid_name": fluid_name, "backend": backend,
        "M_inlet": float(M_inlet), "M_outlet": float(M_outlet),
        "M_lower": float(M_lower), "M_upper": float(M_upper),
        "beta_inlet": float(beta_inlet), "beta_outlet": float(beta_outlet),
        "nu_inlet_deg": float(np.degrees(nu_inlet)),
        "nu_outlet_deg": float(np.degrees(nu_outlet)),
        "nu_lower_deg": float(np.degrees(nu_lower)),
        "nu_upper_deg": float(np.degrees(nu_upper)),
        "pitch": spacing,
        "vortex_pitch": pitch * scale,
        "chord": chord * scale,
        "solidity": chord * scale / spacing,
        "units": "m" if r_star is not None else "r*",
        "method": "goldman_1968_tn_d4421",
        "num_points": int(num_points),
        "boundary_layer": displacement,
        "flare": flare_diag,
        **uncut_frame,
    }
