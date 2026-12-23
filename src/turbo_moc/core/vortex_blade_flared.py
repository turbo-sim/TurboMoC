"""Vortex rotor blade in a flared channel: quasi-3D outlet transition by the method of characteristics.

The planar vortex method (vortex_blade, NASA TN D-4421) is kept for the inlet transition and the vortex region,
where the channel height h is constant. The outlet transition, where the channel opens from h_in to h_out (span flare
of the meridional channel, geometry.meridional_channel.flared_wall), is computed by a characteristic net with the
stream-tube thickness term. With quasi-3D continuity div(rho h V) = 0 and irrotational flow, the planar compatibility
relations gain one source term, the same on both families:

    along C+ (theta + mu):  d(nu - theta) = sin(mu) (dlnh/dx) cos(theta) ds
    along C- (theta - mu):  d(nu + theta) = sin(mu) (dlnh/dx) cos(theta) ds

(quasi-1D check: theta = 0 gives dnu = tan(mu) dlnh, the supersonic area rule). h = h(x) only: x is the axial
coordinate of the blade frame, and the flare is the mesh's own clamped cubic B-spline in u = (x - x_LE) / c_x.

Inverse design: from a radial data line in the vortex region, each wall carries a prescribed Prandtl-Meyer angle,
constant (vortex arc) and then ramping smoothly to the outlet value nu_out; the wall shape follows from the incoming
characteristics. The ramp start and length of both walls are chosen to make the exit flow uniform at the outlet
Mach number and at the exit angle that the channel height ratio requires,

    rho_in V_in cos(beta_in) = (h_out / h_in) rho_out V_out cos(beta_out),

which is the constant axial velocity angle for h_out / h_in = rho_in / rho_out. Everything else (pitch, closure,
edges, boundary layer) is the planar routine with that exit angle.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from . import vortex_blade as vb


# ----------------------------------------------------------------------------------------------------------------------
# Flare shape: the meridional channel's B-spline (geometry.meridional_channel.flared_wall), normalised to 0..1
# ----------------------------------------------------------------------------------------------------------------------
def flare_shape(start, end):
    """Normalised opening s(u) of geometry.meridional_channel.flared_wall (0 before ``start``, 1 after ``end``)."""
    if start > 0:
        inner = start + (end - start) * np.asarray([0, 1 / 3, 2 / 3, 1])
        knots = np.concatenate([[0, 0, 0, 0], inner, [1, 1, 1, 1]])
        steps = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    else:
        knots = np.asarray([0, 0, 0, 0, end / 2, end, 1, 1, 1, 1], dtype=float)
        steps = np.asarray([0, 0, 1, 1, 1, 1], dtype=float)
    greville = np.asarray([knots[i + 1:i + 4].mean() for i in range(len(steps))])
    curve = BSpline(knots, np.column_stack([greville, steps]), 3)  # (u, s) parametric; u(t) is not exactly t
    t = np.linspace(0, 1, 2001)
    pts = curve(t)
    return pts[:, 0], pts[:, 1]


class Channel:
    """h(x)/h_in and dlnh/dx for a flare of height ratio k on the blade's axial extent [x_le, x_le + c_x]."""

    def __init__(self, k, start, end, x_le, c_x):
        self.k, self.x_le, self.c_x = float(k), float(x_le), float(c_x)
        self.u, self.s = flare_shape(start, end)
        self.ds = np.gradient(self.s, self.u)

    def h(self, x):
        u = np.clip((x - self.x_le) / self.c_x, 0.0, 1.0)
        return 1.0 + (self.k - 1.0) * np.interp(u, self.u, self.s)

    def dlnh(self, x):
        u = (x - self.x_le) / self.c_x
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return (self.k - 1.0) * float(np.interp(u, self.u, self.ds)) / self.c_x / self.h(x)


# ----------------------------------------------------------------------------------------------------------------------
# Characteristic net
# ----------------------------------------------------------------------------------------------------------------------
class Gas:
    """mu and V as functions of nu on the isentrope of the vortex design, tabulated from vortex_blade's fluid manager."""

    def __init__(self, manager, nu_max=None):
        top = manager.nu_of_V(manager.V_of_nu(10.0)) if nu_max is None else nu_max  # manager clips at its own maximum
        self.nu = np.linspace(1e-6, top, 4001)
        V = np.array([manager.V_of_nu(n) for n in self.nu])
        a = np.array([manager.a_of_V(v) for v in V])
        self.Vt, self.mut = V, np.arcsin(np.clip(a / V, -1.0, 1.0))

    def V(self, nu):
        return float(np.interp(nu, self.nu, self.Vt))

    def mu(self, nu):
        return float(np.interp(nu, self.nu, self.mut))


def _intersect(p, a, q, b):
    """Intersection of p + t (cos a, sin a) and q + s (cos b, sin b): point, t, s."""
    da, db = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
    den = da[0] * (-db[1]) - da[1] * (-db[0])
    if abs(den) < 1e-14:
        raise FloatingPointError("parallel characteristics")
    r = q - p
    t = (r[0] * (-db[1]) - r[1] * (-db[0])) / den
    s = (da[0] * r[1] - da[1] * r[0]) / den
    return p + t * da, t, s


def _source(gas, ch, x, nu, theta):
    return np.sin(gas.mu(nu)) * ch.dlnh(x) * np.cos(theta)


def _interior(gas, ch, L, R):
    """Point downstream of L (left) and R (right): C- from L, C+ from R. Points are (x, y, nu, theta)."""
    pL, pR = np.array(L[:2]), np.array(R[:2])
    aL, aR = L[3] - gas.mu(L[2]), R[3] + gas.mu(R[2])
    nu, th = 0.5 * (L[2] + R[2]), 0.5 * (L[3] + R[3])
    for _ in range(3):
        P, tL, tR = _intersect(pL, aL, pR, aR)
        if tL <= 0 or tR <= 0:
            raise FloatingPointError("characteristics cross (compression)")
        sL = 0.5 * (_source(gas, ch, L[0], L[2], L[3]) + _source(gas, ch, P[0], nu, th))
        sR = 0.5 * (_source(gas, ch, R[0], R[2], R[3]) + _source(gas, ch, P[0], nu, th))
        plus = L[2] + L[3] + sL * tL      # (nu + theta) along C- from L
        minus = R[2] - R[3] + sR * tR     # (nu - theta) along C+ from R
        nu, th = 0.5 * (plus + minus), 0.5 * (plus - minus)
        aL = 0.5 * (L[3] - gas.mu(L[2]) + th - gas.mu(nu))
        aR = 0.5 * (R[3] + gas.mu(R[2]) + th + gas.mu(nu))
    return (float(P[0]), float(P[1]), float(nu), float(th))


def _wall(gas, ch, W, B, s_wall, nu_of_s, left):
    """New wall point from the previous wall point W (with arc length s_wall) and the interior neighbour B.
    Left wall: C+ from B; right wall: C- from B. Returns the point and its arc length."""
    pW, pB = np.array(W[:2]), np.array(B[:2])
    th = W[3]
    aB = B[3] + gas.mu(B[2]) if left else B[3] - gas.mu(B[2])
    for _ in range(4):
        aW = 0.5 * (W[3] + th)
        P, tW, tB = _intersect(pW, aW, pB, aB)
        if tW <= 0 or tB <= 0:
            raise FloatingPointError("wall point upstream")
        s = s_wall + tW
        nu = nu_of_s(s)
        src = 0.5 * (_source(gas, ch, B[0], B[2], B[3]) + _source(gas, ch, P[0], nu, th))
        th = nu - (B[2] - B[3] + src * tB) if left else (B[2] + B[3] + src * tB) - nu
        aB = 0.5 * (B[3] + gas.mu(B[2]) + th + gas.mu(nu)) if left else 0.5 * (B[3] - gas.mu(B[2]) + th - gas.mu(nu))
    return (float(P[0]), float(P[1]), float(nu), float(th)), s


def ramp(nu0, nu1, s0, length):
    """Wall Prandtl-Meyer angle: nu0 up to arc length s0, smooth (cosine) to nu1 over ``length``, then nu1."""
    def f(s):
        if s <= s0:
            return nu0
        t = min(1.0, (s - s0) / max(length, 1e-9))
        return nu0 + (nu1 - nu0) * 0.5 * (1 - np.cos(np.pi * t))
    return f


def march(gas, ch, line, left_nu, right_nu, s_end, max_rows=4000):
    """March the net from ``line`` (points ordered left wall -> right wall, both walls included) until both walls
    have run ``s_end`` of arc length. Returns the wall polylines and the last full row."""
    left, right = [line[0]], [line[-1]]
    sL = sR = 0.0
    row = list(line)
    for _ in range(max_rows):
        inner = [_interior(gas, ch, row[i], row[i + 1]) for i in range(len(row) - 1)]
        pl, sL = _wall(gas, ch, row[0], inner[0], sL, left_nu, left=True)
        pr, sR = _wall(gas, ch, row[-1], inner[-1], sR, right_nu, left=False)
        left.append(pl)
        right.append(pr)
        row = [pl] + [_interior(gas, ch, inner[i], inner[i + 1]) for i in range(len(inner) - 1)] + [pr]
        if sL >= s_end[0] and sR >= s_end[1]:
            return np.array(left), np.array(right), np.array(row)
    raise FloatingPointError("net did not reach the outlet")


# ----------------------------------------------------------------------------------------------------------------------
# Design
# ----------------------------------------------------------------------------------------------------------------------
def exit_angle(manager, V_in, V_out, beta_in_rad, k):
    c = manager.rho_of_V(V_in) * V_in * np.cos(beta_in_rad) / (k * manager.rho_of_V(V_out) * V_out)
    if abs(c) > 1:
        raise ValueError(f"No exit angle satisfies continuity with height ratio {k:.4f} (cos = {c:.4f}).")
    return -float(np.arccos(c))


def _arc_point(R, phi):
    return np.array([R * np.sin(phi), R * np.cos(phi)])


def outlet_transition(manager, R_lower, R_upper, phi0, direction, nu_lower, nu_upper, nu_out, beta_out, ch,
                      n_line=31, params=None, optimise=True):
    """Quasi-3D outlet transition from the radial line at phi0 of the vortex region (centre at the origin).

    ``direction`` (+1 / -1) is the sense of the flow in phi. Returns walls (pressure = R_lower, suction = R_upper)
    as (x, y, nu, theta) arrays from the data line to the exit, the exit row and the ramp parameters."""
    gas = Gas(manager)
    a_star = manager.a_star
    radii = np.linspace(R_upper, R_lower, n_line)
    tangent = direction * np.array([np.cos(phi0), -np.sin(phi0)])
    theta0 = float(np.arctan2(tangent[1], tangent[0]))
    pts = [(*_arc_point(R, phi0), float(manager.nu_of_V(a_star / R)), theta0) for R in radii]
    # Order left -> right of the flow
    normal_left = np.array([-np.sin(theta0), np.cos(theta0)])
    order = np.argsort([-np.dot(normal_left, p[:2]) for p in pts])
    pts = [pts[i] for i in order]
    lower_is_left = np.dot(normal_left, _arc_point(R_lower, phi0)) > np.dot(normal_left, _arc_point(R_upper, phi0))
    width = abs(R_lower - R_upper)

    def run(p):
        s0l, Ll, s0u, Lu = np.abs(p) * width
        nu_l = ramp(nu_lower, nu_out, s0l, Ll)
        nu_u = ramp(nu_upper, nu_out, s0u, Lu)
        left_nu, right_nu = (nu_l, nu_u) if lower_is_left else (nu_u, nu_l)
        s_end_l, s_end_u = s0l + Ll + 1.5 * width, s0u + Lu + 1.5 * width
        s_end = (s_end_l, s_end_u) if lower_is_left else (s_end_u, s_end_l)
        left, right, exit_row = march(gas, ch, pts, left_nu, right_nu, s_end)
        lower, upper = (left, right) if lower_is_left else (right, left)
        return lower, upper, exit_row

    def cost(p):
        try:
            _, _, row = run(p)
        except FloatingPointError:
            return 1e3
        return float(np.mean((row[:, 3] - beta_out) ** 2) + np.mean((row[:, 2] - nu_out) ** 2))

    p0 = np.asarray(params if params is not None else [0.3, 2.0, 0.3, 2.0], dtype=float)
    if optimise:
        best = minimize(cost, p0, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-10, "maxiter": 400})
        p0 = best.x
    lower, upper, row = run(p0)
    return {"lower": lower, "upper": upper, "exit_row": row, "params": np.abs(p0).tolist(),
            "exit_theta_spread_deg": float(np.degrees(np.ptp(row[:, 3]))),
            "exit_theta_mean_deg": float(np.degrees(np.mean(row[:, 3]))),
            "exit_nu_spread_deg": float(np.degrees(np.ptp(row[:, 2]))),
            "rms_deg": float(np.degrees(np.sqrt(cost(p0))))}



# ----------------------------------------------------------------------------------------------------------------------
# Blade surfaces for design_rotor_vortex_blade (flare option, 2026-11-28)
# ----------------------------------------------------------------------------------------------------------------------
DEFAULT_RAMPS = (0.0, 2.5, 0.0, 3.0)
PLANAR_RAMPS = (0.25, 2.97, 0.0, 1.8)  # Planar (k = 1) x70u40 solution: valid start of the continuation  # Wall ramp start/length (lower, upper) in passage widths: x70u40 constant c_m


def _exit_short(ch, row, k):
    """Fraction of the flare not yet open along the exit row (0 when the channel has reached h_out everywhere)."""
    return np.array([k - ch.h(x) for x in row[:, 0]]) / k


def flared_surfaces(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, flare, num_points=60,
                    step=0.05, log=print, **kwargs):
    """flared_surfaces_once at the requested flare; if no valid net is found from the given start, continuation in the
    height ratio: solve at ratio - step (recursively down to the planar blade, always valid) and warm-start from it."""
    try:
        return flared_surfaces_once(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, flare,
                                    num_points=num_points, log=log, **kwargs)
    except (FloatingPointError, ValueError) as error:
        ratio = float(flare["ratio"])
        if ratio <= 1e-9:
            if flare.get("ramps") == list(PLANAR_RAMPS):
                raise
            # Planar blade from the default start (no flare: always a valid TN D-4421 transition)
            planar = {key: value for key, value in flare.items() if key not in ("phi0", "c_x")}
            return flared_surfaces_once(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad,
                                        dict(planar, ramps=list(PLANAR_RAMPS)), num_points=num_points, log=log,
                                        **kwargs)
        lower = dict(flare, ratio=max(ratio - step, 0.0))
        if log:
            log(f"flare ratio {ratio:.3f}: {error}; continuation from {lower['ratio']:.3f}")
        quick = dict(kwargs, outer=2, rotations=2, maxiter=80)  # intermediate steps only need a valid warm start
        *_, diag = flared_surfaces(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, lower,
                                   num_points=num_points, step=step, log=log, **quick)
        warm = dict(flare, ramps=diag["ramps"], phi0=diag["phi0_deg"], c_x=diag["c_x"])
        if flare.get("free_window"):
            warm.update(start=diag["window"][0], end=diag["window"][1])
        return flared_surfaces_once(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, warm,
                                    num_points=num_points, log=log, **kwargs)


def flared_surfaces_once(manager, nu_inlet, nu_outlet, nu_lower, nu_upper, beta_inlet_rad, flare, num_points=60,
                         n_line=9, rotations=3, outer=3, maxiter=150, log=print):
    """Pressure and suction surfaces of a vortex rotor whose outlet transition lies in a span-flared channel.

    ``flare`` is the meridional channel's {ratio, end[, start]} (h_out / h_in = 1 + ratio, opening over the blade's
    axial chord fraction u in [start, end], geometry.meridional_channel.flared_wall); optional ``ramps`` (4 numbers,
    passage widths) start the wall-ramp optimisation; ``free_window: true`` optimises start and end too (the
    result's diagnostics give the window to copy into the meridional channel); ``phi0`` (deg) starts the data line. The inlet transitions and the free vortex are TN D-4421's
    (vortex_blade._surface); from a radial data line in the vortex region the outlet transition is the quasi-3D
    characteristic net, its wall ramps chosen for a uniform exit at nu_outlet, the data line rotated until that exit sits on
    the continuity angle beta_out(k), and the blade's axial extent (x_le, c_x, which place the flare) iterated to a fixed
    point. Returns (pressure, suction, beta_outlet_rad, diagnostics); surfaces in vortex_blade._surface's format."""
    k = 1.0 + float(flare["ratio"])
    start, end = float(flare.get("start", 0.0)), float(flare["end"])
    V_in, V_out = manager.V_of_nu(nu_inlet), manager.V_of_nu(nu_outlet)
    bo = exit_angle(manager, V_in, V_out, beta_inlet_rad, k)
    sl = vb._surface(manager, nu_inlet, nu_outlet, nu_lower, beta_inlet_rad, bo, False, num_points)
    su = vb._surface(manager, nu_inlet, nu_outlet, nu_upper, beta_inlet_rad, bo, True, num_points)
    R_l, R_u = sl["R_wall_star"], su["R_wall_star"]
    width = R_l - R_u
    gas = Gas(manager)
    phi_min = max(sl["alpha_inlet"], su["alpha_inlet"]) + np.radians(2.0)  # data line downstream of both inlet transitions
    phi0 = max(np.radians(float(flare["phi0"])) if "phi0" in flare else -bo - np.radians(35.0), phi_min)
    free = bool(flare.get("free_window", False))
    p = np.asarray(list(flare.get("ramps", DEFAULT_RAMPS)) + ([start, end] if free else []), dtype=float)
    x_le = min(sl["x_inlet_far"], su["x_inlet_far"])
    c_x = float(flare["c_x"]) if "c_x" in flare else None  # Axial chord hint [r*] from a previous design


    pitch = sl["y_inlet_far"] - (su["y_inlet_far"] + np.tan(beta_inlet_rad) * (sl["x_inlet_far"] - su["x_inlet_far"]))
    # Thickness of the VORTEX walls (next suction wall + vortex pitch - pressure wall) / pitch. The closed blade is wider:
    # the LE/TE closure spaces the blades at pitch + translate (about 8 % of the pitch with 3.2:1 ellipse edges), so a small
    # overlap of the vortex walls is allowed; design_rotor_vortex_blade checks the closed blade itself.
    T_MIN = float(flare.get("min_thickness", -0.03))
    TE_FREE = 0.1

    def arc_part(surface, R, phi):
        ang = np.linspace(surface["alpha_inlet"], phi, 60)
        return np.column_stack([R * np.sin(ang), R * np.cos(ang)])

    def thickness(lower, upper, phi):
        """Blade thickness / pitch along x: next passage's suction wall (upper + pitch) minus this pressure wall."""
        lo = np.vstack([arc_part(sl, R_l, phi), lower[:, :2]])
        up = np.vstack([arc_part(su, R_u, phi), upper[:, :2]])
        x0, x1 = max(lo[:, 0].min(), up[:, 0].min()), min(lo[:, 0].max(), up[:, 0].max())
        x = np.linspace(x0, x1, 200)
        ol, ou = np.argsort(lo[:, 0]), np.argsort(up[:, 0])
        t = (np.interp(x, up[ou, 0], up[ou, 1]) + pitch - np.interp(x, lo[ol, 0], lo[ol, 1])) / pitch
        return x, t

    def thin(lower, upper, phi):
        x, t = thickness(lower, upper, phi)
        need = np.where(x < x[0] + (1 - TE_FREE) * (x[-1] - x[0]), T_MIN, 0.0)
        return np.maximum(need - t, 0.0)

    def data_line(phi):
        return [(R * np.sin(phi), R * np.cos(phi), float(manager.nu_of_V(manager.a_star / R)), -phi)
                for R in np.linspace(R_l, R_u, n_line)]  # left (outer, pressure) wall first

    def window(q):
        if not free:
            return start, end
        a, b = float(np.clip(q[4], 0.0, 0.9)), float(np.clip(q[5], 0.0, 1.0))
        return a, max(b, a + 0.05)

    def channel(q):
        a, b = window(q)
        return Channel(k, a, b, x_le, c_x)

    def run(q, pts, ch):
        return run_with(q, pts, channel(q) if free else ch)

    def run_with(q, pts, ch):
        s0l, Ll, s0u, Lu = np.abs(q[:4]) * width
        return march(gas, ch, pts, ramp(nu_lower, nu_outlet, s0l, Ll), ramp(nu_upper, nu_outlet, s0u, Lu),
                     (s0l + Ll + 1.5 * width, s0u + Lu + 1.5 * width))

    def cost(q, pts, ch):
        try:
            lower, upper, row = run(q, pts, ch)
        except FloatingPointError:
            return 1.0
        ch = channel(q) if free else ch
        phi = -pts[0][3]
        return float(np.var(row[:, 3]) + np.mean((row[:, 2] - nu_outlet) ** 2) + 10 * np.mean(_exit_short(ch, row, k) ** 2)
                     + 10 * np.mean(thin(lower, upper, phi) ** 2))

    if c_x is None:
        # The flared walls run much longer than the planar outlet transition (more turning): first guess of the axial
        # chord from the net with the start ramps and the flare applied over the planar-estimate chord, then refined
        c_x = max(sl["x_outlet_far"], su["x_outlet_far"]) - x_le
        for _ in range(4):
            try:
                lw, uw, _ = run_with(p, data_line(phi0), Channel(k, *window(p), x_le, c_x))
            except FloatingPointError:
                lw, uw, _ = run_with(p, data_line(phi0), Channel(1.0, 0.0, 1.0, x_le, c_x))
            new = max(lw[-1, 0], uw[-1, 0]) - x_le
            if abs(new - c_x) < 1e-3 * c_x:
                break
            c_x = new

    for o in range(outer):
        ch = Channel(k, start, end, x_le, c_x)
        for _ in range(rotations):
            pts = data_line(phi0)
            p = minimize(cost, p, args=(pts, ch), method="Nelder-Mead",
                         options={"xatol": 2e-3, "fatol": 1e-12, "maxiter": maxiter}).x
            if cost(p, pts, ch) >= 1.0:
                raise FloatingPointError(f"No shock-free flared outlet transition for h_out/h_in = {k:.4f} "
                                         f"(characteristics cross at every wall ramp tried).")
            lower, upper, row = run(p, pts, ch)
            shift = float(row[:, 3].mean() - bo)
            previous = phi0
            phi0 = max(phi0 + shift, phi_min)
            try:
                run(p, data_line(phi0), ch)
            except FloatingPointError:  # The rotated data line crosses with these ramps: keep the last valid net
                phi0 = previous
                break
            if abs(shift) < np.radians(0.05):
                break
        pts = data_line(phi0)
        lower, upper, row = run(p, pts, ch)
        new_le = min(sl["x_inlet_far"], su["x_inlet_far"])
        new_cx = max(lower[-1, 0], upper[-1, 0]) - new_le
        if log:
            log(f"flared outlet {o}: phi0 {np.degrees(phi0):.2f} deg, exit {np.degrees(row[:, 3].mean()):.2f} "
                f"(target {np.degrees(bo):.2f}) spread {np.degrees(np.ptp(row[:, 3])):.2f} deg, c_x {new_cx:.4f} r*")
        converged = abs(new_cx - c_x) < 1e-3 * c_x and abs(new_le - x_le) < 1e-3 * c_x
        x_le, c_x = new_le, new_cx
        if converged:
            break

    def assemble(surface, wall, nu_wall, alpha_in):
        n = num_points  # inlet transition points come first in vortex_blade._surface
        angle = np.arange(len(surface["x"]))
        ang = np.arctan2(surface["x"], surface["y"])
        arc = (angle >= n) & (ang > alpha_in) & (ang < phi0)
        x = np.concatenate([surface["x"][:n], surface["x"][arc], wall[:, 0]])
        y = np.concatenate([surface["y"][:n], surface["y"][arc], wall[:, 1]])
        nu = np.concatenate([surface["nu"][:n], np.full(int(arc.sum()), nu_wall), wall[:, 2]])
        return dict(surface, x=x, y=y, nu=nu, x_outlet_far=float(wall[-1, 0]), y_outlet_far=float(wall[-1, 1]),
                    alpha_outlet=float(phi0), mach_lines_outlet=[])

    pressure = assemble(sl, lower, nu_lower, sl["alpha_inlet"])
    suction = assemble(su, upper, nu_upper, su["alpha_inlet"])
    start, end = window(p)
    ch = Channel(k, start, end, x_le, c_x)
    xt, tt = thickness(lower, upper, phi0)
    body = xt < xt[0] + (1 - TE_FREE) * (xt[-1] - xt[0])
    if tt[body].min() < T_MIN - 0.02:
        raise ValueError(f"Flared vortex blade with negative thickness ({tt[body].min():.3f} of the pitch at x = "
                         f"{xt[body][tt[body].argmin()]:.3f} r*): the passage is wider than the pitch where it turns.")
    diag = {"window": [round(start, 4), round(end, 4)], "min_thickness_over_pitch": float(tt[body].min()), "height_ratio": k, "beta_outlet_deg": float(np.degrees(bo)),
            "exit_theta_mean_deg": float(np.degrees(row[:, 3].mean())),
            "exit_theta_spread_deg": float(np.degrees(np.ptp(row[:, 3]))),
            "exit_nu_error_deg": float(np.degrees(row[:, 2].mean() - nu_outlet)),
            "flare_open_on_exit_row": float(1 - _exit_short(ch, row, k).max()),
            "ramps": np.abs(p[:4]).tolist(), "phi0_deg": float(np.degrees(phi0)), "x_le": float(x_le), "c_x": float(c_x), "phi0": float(np.degrees(phi0))}
    return pressure, suction, bo, diag
