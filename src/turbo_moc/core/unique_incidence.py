"""Unique incidence of a started supersonic rotor: the model of the TurboExpo 2027 paper (Figure 6, 87 stages).

Starken et al. (1984) and Bufi (thesis, 2017, Sec. 3.3.4) on the real relative isentrope, tabulated in velocity:

- the limiting characteristic may start on the leading-edge ellipse (phi_E > 0) or on the straight suction
  surface behind it (phi_E = 0);
- the bow shock of the adjacent blade stands off its leading edge by Moeckel's distance (thesis Eqs. 3.32-3.33);
- with ``local_mach`` the stand-off follows the Mach number on the limiting characteristic, the flow the adjacent
  blade really sees, instead of the far-field one (not in Starken or Bufi; the paper's choice);
- continuity across the passage entrance and the simple-wave relation along the characteristic fix the inflow angle.

Plate frame: x along the suction surface, the lower blade's LE centre at the origin, the upper blade at
s (sin beta_s, cos beta_s), pitch s = 1. Angles from axial; incidence i = beta_1 - beta_s.

This is a port of ``TurboExpo2027/charts/unique_incidence_model.py`` (the curves of the paper's Figure 6) and of the
design solve of ``TurboExpo2027/doe/make_doe.py`` (IMPROVEMENTS item 19). ``core.rotor_starting.unique_incidence``
is the simpler phi_E = 0 form without the bow shock; it stays for ``jax_rotor`` and the starting diagnostics.
"""
import numpy as np
from scipy.optimize import brentq

LE_ELLIPSE_RATIO = 3.2   # Paper LE ellipse a/b (Mushtaq et al.)
MAX_MACH = 1.9           # Upper end of the paper's tabulated range of inflow Mach numbers
DESIGN_BRACKET = (-8.0, 2.0)  # Metal angles scanned below / above the design flow angle [deg], as the DOE
WIDE_BRACKET = (-25.0, 10.0)  # Scanned when DESIGN_BRACKET has no solution: a root outside it, or the inflow floor


class Curve:
    """rho, a, p on a velocity grid. Shocks: gamma set -> perfect gas; gamma None -> barotropic (mass + momentum on
    rho(p))."""

    def __init__(self, v, rho, a, p, gamma=None):
        o = np.argsort(v)
        self.v, self.rho, self.a, self.p = v[o], rho[o], a[o], p[o]
        self.gamma = gamma
        self.M = self.v / self.a
        y = np.sqrt(np.maximum(self.M ** 2 - 1, 0)) / self.v
        self.nu = np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(self.v))])
        self.vs = float(np.interp(1.0, self.M, self.v))
        self.fluxs = float(np.interp(self.vs, self.v, self.rho * self.v))

    def at(self, v):
        return (float(np.interp(v, self.v, self.rho)), float(np.interp(v, self.v, self.a)),
                float(np.interp(v, self.v, self.nu)))

    def v_of_M(self, M):
        return float(np.interp(M, self.M, self.v))

    def pressure(self, v):
        return float(np.interp(v, self.v, self.p))

    def normal_shock(self, Mn, a1, rho1, p1):
        """Returns u2, a2, total-pressure (perfect) or None (barotropic) ratio."""
        u1 = Mn * a1
        if self.gamma:
            g = self.gamma
            m2 = np.sqrt((1 + 0.5 * (g - 1) * Mn ** 2) / (g * Mn ** 2 - 0.5 * (g - 1)))
            r = (g + 1) * Mn ** 2 / (2 + (g - 1) * Mn ** 2)
            u2 = u1 / r
            pr = r ** (g / (g - 1)) * ((g + 1) / (2 * g * Mn ** 2 - (g - 1))) ** (1 / (g - 1))
            return u2, u2 / m2, pr
        G, I = rho1 * u1, p1 + rho1 * u1 ** 2
        rho_inc, p_inc, a_inc = self.rho[::-1], self.p[::-1], self.a[::-1]

        def f(rho2):
            return float(np.interp(rho2, rho_inc, p_inc)) + G ** 2 / rho2 - I
        grid = np.linspace(rho1 * 1.0005, rho_inc[-1], 300)
        vals = [f(x) for x in grid]
        k = next((i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0), None)
        if k is None:
            return u1, a1, 1.0
        rho2 = brentq(f, grid[k], grid[k + 1])
        return G / rho2, float(np.interp(rho2, rho_inc, a_inc)), None


def isentrope_curve(isentrope, max_mach=MAX_MACH):
    """Tabulate a ``rotor_starting.Isentrope`` as the paper did (``make_unique_incidence_lib.table``)."""
    v = np.concatenate([np.linspace(0.15 * isentrope.v_star, 0.98 * isentrope.v_star, 25),
                        np.linspace(isentrope.v_star, min(isentrope.velocity(max(2.6, max_mach + 1.0)),
                                                          isentrope.v_max * 0.98), 75 if max_mach <= 1.9 else 140)])
    states = [isentrope.state(float(x)) for x in v]
    return Curve(v, np.array([float(x.rho) for x in states]), np.array([float(x.a) for x in states]),
                 np.array([float(x.p) for x in states]))


def perfect(gamma=1.4):
    """Perfect-gas curve (stagnation values 1), for checks against the classical results."""
    M = np.linspace(0.02, 4.5, 3000)
    T = 1 / (1 + 0.5 * (gamma - 1) * M ** 2)
    a = np.sqrt(T)
    return Curve(M * a, T ** (1 / (gamma - 1)), a, T ** (gamma / (gamma - 1)) / gamma, gamma=gamma)


def sonic_shock(c, M1):
    """Shock angle and deflection for M2 = 1 behind an oblique shock (Bufi's iteration, thesis p. 83).

    Depends on the fluid curve and M1 only, so it is cached on the curve: the metal-angle scan of
    ``design_incidence`` asks for the same Mach numbers 26 times (17 s -> under 1 s per pass, 2026-12-23)."""
    cache = c.__dict__.setdefault("_sonic_cache", {})
    key = float(M1)
    if key not in cache:
        cache[key] = _sonic_shock(c, key)
    return cache[key]


def _sonic_shock(c, M1):
    v1 = c.v_of_M(M1)
    rho1, a1, _ = c.at(v1)
    p1 = c.pressure(v1)

    def m2(b):
        Mn = M1 * np.sin(b)
        if Mn <= 1.0005:
            return 3.0, 0.0
        u2, a2, _ = c.normal_shock(Mn, a1, rho1, p1)
        vt = v1 * np.cos(b)
        return float(np.hypot(u2, vt) / a2), float(b - np.arctan2(u2, vt))
    bs = np.linspace(np.arcsin(min(1.0, 1.002 / M1)), np.pi / 2 * 0.9999, 80)
    vals = np.array([m2(b)[0] - 1 for b in bs])
    k = np.where(vals[:-1] * vals[1:] < 0)[0]
    b = brentq(lambda x: m2(x)[0] - 1, bs[k[-1]], bs[k[-1] + 1], xtol=1e-5) if len(k) else np.pi / 2 * 0.9
    return b, m2(b)[1]


def standoff(c, M1, a, b_semi):
    """Moeckel (thesis Eqs. 3.32-3.33). a along x, b_semi = half thickness. D = centre to shock vertex; ys = sonic
    height."""
    beta, th = sonic_shock(c, M1)
    q = np.sqrt((a * np.sin(th)) ** 2 + (b_semi * np.cos(th)) ** 2)
    xb, yb = a * a * np.sin(th) / q, b_semi * b_semi * np.cos(th) / q
    v1 = c.v_of_M(M1)
    rho1, a1, _ = c.at(v1)
    u2, a2, pr = c.normal_shock(M1, a1, rho1, c.pressure(v1))
    CR = rho1 * v1 / (c.fluxs * pr) if c.gamma else rho1 * v1 / c.fluxs
    ys = yb / (1 - CR * np.cos(th))
    bM = np.sqrt(M1 ** 2 - 1)
    Cb = bM * (bM * np.tan(beta) - np.sqrt(max(bM ** 2 * np.tan(beta) ** 2 - 1, 0)))
    L = yb * (ys / yb * (Cb + np.tan(th)) - np.tan(th))
    return xb + L, ys, L, float(np.degrees(th)), CR, beta


def solve(c, M1, bs_deg, r_s, ratio=1.0, local_mach=True):
    """Inflow angle a blade at metal angle ``bs_deg`` imposes on an inflow at M1 (dict, or None without a solution).

    ``r_s``: LE half thickness per unit pitch; ``ratio``: ellipse semi-axis along the surface / half thickness
    (1 for a circle or a sharp wedge). Returns beta [deg], phiE [deg], ME, xE and the stand-off data. The paper's
    option ``with_loss`` (bow-shock loss in the continuity balance) was not used for Figure 6 and is not ported."""
    bs = np.radians(bs_deg)
    b_semi, a = r_s, ratio * r_s
    D, ys, L, th, CR, beta_son = standoff(c, M1, a, b_semi)
    if local_mach:
        Ms = np.linspace(max(M1, 1.1), min(M1 + 1.0, c.M[-1] - 0.05), 8)
        Ds = np.array([standoff(c, m, a, b_semi)[0] for m in Ms])
    v1 = c.v_of_M(M1)
    rho1, a1, nu1 = c.at(v1)
    U = np.array([np.sin(bs), np.cos(bs)])

    def state(t):
        if t >= 0:
            phi, E = 0.0, np.array([t, b_semi])
        else:
            phi = -t
            q = np.sqrt((a * np.sin(phi)) ** 2 + (b_semi * np.cos(phi)) ** 2)
            E = np.array([-a * a * np.sin(phi) / q, b_semi * b_semi * np.cos(phi) / q])
        # Stagnation line along the local flow on the characteristic; with local_mach, D and ME are made consistent
        # by two fixed-point passes
        Dk = D
        for _ in range(3 if local_mach else 1):
            C = U - Dk * np.array([np.cos(phi), np.sin(phi)])
            d = C - E
            alpha = np.arctan2(d[1], d[0]) - phi
            if alpha <= 0 or alpha >= np.pi / 2:
                return None
            ME = 1 / np.sin(alpha)
            if local_mach:
                Dk = float(np.interp(ME, Ms, Ds))
        if ME <= 1.001 or ME >= c.M[-1]:
            return None
        vE = c.v_of_M(ME)
        rE, _, nuE = c.at(vE)
        cb = rE * vE * np.linalg.norm(d) * np.sin(alpha) / (rho1 * v1)
        if not 0 < cb < 1:
            return None
        return np.arccos(cb), bs + phi + nuE - nu1, phi, ME, E[0]
    ts = np.concatenate([-np.linspace(1.2, 0.004, 60), np.linspace(0, 1.0, 100)])
    prev, roots = None, []
    for t in ts:
        s = state(t)
        if s is None:
            prev = None
            continue
        f = s[0] - s[1]
        if prev is not None and prev[1] * f < 0:
            roots.append((prev[0], t))
        prev = (t, f)
    if not roots:
        return None
    out = []
    for lo, hi in roots:
        t = brentq(lambda x: state(x)[0] - state(x)[1], lo, hi, xtol=1e-6)
        s = state(t)
        out.append(dict(beta=float(np.degrees(s[1])), phiE=float(np.degrees(s[2])), ME=s[3], xE=s[4], D=D, L=L,
                        ys=ys, th=th))
    # Unique incidence needs a subsonic axial component; a root with M cos(beta) > 1 is another solution of the same
    # equations
    out = [o for o in out if M1 * np.cos(np.radians(o["beta"])) < 1.0]
    return min(out, key=lambda o: o["beta"]) if out else None


def leading_edge(rotor, ellipse_ratio=None, wedge=False):
    """LE half thickness per unit pitch and ellipse ratio of a vortex rotor result, as the paper's Figure 6.

    Round or elliptic LE: ``blade.le_radius`` (half the closed gap) over the pitch, with ``ellipse_ratio`` (1 for a
    circular arc). Sharp wedge: half the gap the closure bridges, from the lower wall start to the straight upper wall
    (``make_unique_incidence.wedge_half_thickness``), with ratio 1."""
    pitch = float(rotor["pitch"])
    if wedge or not float(rotor["blade"].get("le_radius", 0.0)) > 0:
        beta = np.radians(float(rotor["beta_inlet"]))
        lower = np.array((rotor["blade_lower"]["x"][0], rotor["blade_lower"]["y"][0]))
        upper = np.array((rotor["blade_upper"]["x"][0], rotor["blade_upper"]["y"][0] + rotor["blade"]["translate"]))
        normal = np.array((-np.sin(beta), np.cos(beta)))
        return 0.5 * abs(np.dot(upper - lower, normal)) / pitch, 1.0
    return float(rotor["blade"]["le_radius"]) / pitch, float(ellipse_ratio or 1.0)


def design_incidence(curve, mach, beta, r_s, ratio=1.0, bracket=DESIGN_BRACKET, local_mach=True, step=0.5):
    """Incidence i so that a blade at beta - i imposes the design inflow angle ``beta`` at ``mach``
    (``make_doe.unique_incidence``: scan the metal angle in ``step`` deg steps, then brentq to 1e-3 deg).

    Returns {"incidence", "beta_metal", "beta_inflow", "M_E", "phi_E"}, or None when no metal angle in the bracket
    gives it (supersonic axial inflow, or the passage cannot pass the flow)."""
    if mach * np.cos(np.radians(beta)) >= 1.0:
        return None

    def gap(metal):
        o = solve(curve, mach, metal, r_s, ratio=ratio, local_mach=local_mach)
        return float("nan") if o is None else o["beta"] - beta
    grid = np.arange(beta + bracket[0], beta + bracket[1] + 0.01, step)
    values = [gap(x) for x in grid]
    for k in range(len(grid) - 1):
        if np.isfinite(values[k]) and np.isfinite(values[k + 1]) and values[k] * values[k + 1] <= 0:
            metal = brentq(gap, grid[k], grid[k + 1], xtol=1e-3)
            o = solve(curve, mach, metal, r_s, ratio=ratio, local_mach=local_mach)
            return {"incidence": float(beta - metal), "beta_metal": float(metal), "beta_inflow": float(o["beta"]),
                    "M_E": float(o["ME"]), "phi_E": float(o["phiE"])}
    return None


def inflow_floor(curve, mach, beta, r_s, ratio=1.0, bracket=WIDE_BRACKET, local_mach=True, step=1.0):
    """Lowest inflow angle a blade can impose at ``mach`` over the metal angles beta + ``bracket``, or None.

    Below some metal angle the limiting characteristic starts on the LE (phi_E > 0), and the imposed inflow angle
    stops falling with the metal angle. On a circle (``ratio`` 1) it stays constant (a plateau, the circle is rotation
    invariant); on the paper's 3.2 ellipse it has a shallow minimum near that metal angle and rises again below it.
    A design inflow angle below this floor has no unique incidence for any metal angle (TurboExpo 2027 Cases 2-3
    rotors at M_rel 1.29-1.59 with a 0.5 mm LE, 2026-12-24). Returns {"floor_beta", "floor_metal",
    "floor_incidence", "floor_mismatch", "floor_plateau"}: ``floor_metal`` is the metal angle of the minimum (on a
    circle the plateau edge, where phi_E reaches 0; every lower metal angle imposes the same angle), and
    ``floor_mismatch`` = floor - beta (positive: the design inflow is below the floor).
    """
    found = []
    for metal in np.arange(beta + bracket[0], beta + bracket[1] + 0.01, step):
        o = solve(curve, mach, metal, r_s, ratio=ratio, local_mach=local_mach)
        if o is not None:
            found.append((float(metal), o))
    if not found:
        return None
    k = min(range(len(found)), key=lambda index: found[index][1]["beta"])
    metal, low = found[k][0], found[k][1]["beta"]
    plateau = ratio == 1.0
    if plateau:
        metal, o = max(((m, o) for m, o in found if o["beta"] <= low + 0.01), key=lambda item: item[0])
        metal += o["phiE"]  # The plateau ends where phi_E reaches 0
    elif 0 < k < len(found) - 1 and found[k + 1][0] - found[k - 1][0] == 2 * step:
        # Parabola through the minimum and its neighbours (the ellipse minimum is shallow)
        lo, mid, hi = (found[index][1]["beta"] for index in (k - 1, k, k + 1))
        curvature = lo - 2 * mid + hi
        if curvature > 0:
            shift = 0.5 * (lo - hi) / curvature
            metal, low = metal + shift * step, mid - 0.25 * (lo - hi) * shift
    return {"floor_beta": float(low), "floor_metal": float(metal), "floor_incidence": float(beta - metal),
            "floor_mismatch": float(low - beta), "floor_plateau": plateau}


class UniqueIncidenceWarning(UserWarning):
    """``incidence_model: unique``: the design inflow lies below the inflow floor (the blade is built at the floor
    incidence), the model does not apply (zero incidence), or its solution lies outside the paper's DOE bracket
    (used)."""


def solve_blade_incidence(build, mach, beta, ellipse_ratio=None, wedge=False, tolerance=0.01, passes=4):
    """Design a vortex rotor at unique incidence: the blade at beta - i imposes the design inflow angle beta.

    ``build(incidence)`` returns the rotor result (with ``fluid_name``, ``P0_rel``, ``T0_rel``, ``Q0_rel``) of the
    blade at metal angle beta - incidence. The LE thickness per unit pitch is read from the built blade, so the
    solve is repeated on the rebuilt blade until the incidence changes by less than ``tolerance`` [deg].
    Returns (rotor, info). A root found outside ``DESIGN_BRACKET`` is used, with a warning. When the design inflow
    lies below the inflow floor (``inflow_floor``), no metal angle imposes it: the blade is built at the floor
    incidence, the closest match, with a ``UniqueIncidenceWarning``; ``info["applied"]`` is False,
    ``info["at_floor"]`` True, and ``info`` holds the floor and the reason. ``info["applied"]`` is also False, with a
    warning and the zero-incidence blade, when the axial inflow is supersonic or no metal angle within
    ``WIDE_BRACKET`` passes the flow."""
    import warnings
    from turbo_moc.core.rotor_starting import relative_isentrope
    rotor, incidence = build(0.0), 0.0
    axial = float(mach * np.cos(np.radians(beta)))
    info = {"model": "unique", "applied": False, "incidence": 0.0, "axial_mach": axial}
    if axial >= 1.0:
        warnings.warn(f"Unique incidence does not apply: the relative axial Mach number is {axial:.3f} >= 1; "
                      "the blade is built at zero incidence.", UniqueIncidenceWarning, stacklevel=2)
        return rotor, dict(info, reason="supersonic axial inflow")
    curve = isentrope_curve(relative_isentrope(rotor["fluid_name"], rotor["P0_rel"], rotor["T0_rel"],
                                               rotor.get("Q0_rel", float("nan")), rotor.get("backend", "HEOS")))
    for _ in range(passes):
        r_s, ratio = leading_edge(rotor, ellipse_ratio, wedge)
        result = design_incidence(curve, mach, beta, r_s, ratio)
        outside, floor = result is None, None
        if outside:
            # Not in the DOE bracket: the design inflow lies below the inflow floor, or the root is further out
            floor = inflow_floor(curve, mach, beta, r_s, ratio)
            if floor and floor["floor_mismatch"] < 0:
                result = design_incidence(curve, mach, beta, r_s, ratio, bracket=WIDE_BRACKET, step=1.0)
            elif floor:
                # Below the floor (2026-12-25, Andrea): the blade at the floor, the closest match to the design inflow
                o = solve(curve, mach, floor["floor_metal"], r_s, ratio=ratio)
                result = None if o is None else {
                    "incidence": floor["floor_incidence"], "beta_metal": floor["floor_metal"],
                    "beta_inflow": float(o["beta"]), "M_E": float(o["ME"]), "phi_E": float(o["phiE"]),
                    "at_floor": True}
        if result is None:
            if floor is None:
                reason = f"no metal angle within {WIDE_BRACKET} deg of it passes the flow"
            elif floor["floor_mismatch"] >= 0:
                reason = (f"the blade at the inflow floor (metal angle {floor['floor_metal']:.2f} deg) could not be "
                          "solved")
            else:
                reason = (f"no metal angle within {WIDE_BRACKET} deg of it imposes it, although the lowest imposed "
                          f"inflow angle is {floor['floor_beta']:.2f} deg (no sign change of the scanned mismatch)")
            warnings.warn(f"No unique incidence for M {mach:.3f}, beta {beta:.2f} deg: {reason}; the blade is built "
                          "at zero incidence.", UniqueIncidenceWarning, stacklevel=2)
            return build(0.0) if incidence else rotor, dict(info, reason=reason, r_s=r_s, ellipse_ratio=ratio,
                                                            **(floor or {}))
        change, incidence = result["incidence"] - incidence, result["incidence"]
        rotor = build(incidence)
        if abs(change) < tolerance:
            break
    at_floor = bool(result.get("at_floor"))
    if at_floor:
        reach = ", as every lower metal angle on a round LE" if floor["floor_plateau"] else ""
        reason = (f"the lowest inflow angle this blade can impose is {floor['floor_beta']:.2f} deg, "
                  f"{floor['floor_mismatch']:.2f} deg above the design inflow. A thinner leading edge per unit pitch "
                  "or a lower relative Mach number lowers it")
        warnings.warn(f"No unique incidence for M {mach:.3f}, beta {beta:.2f} deg: {reason}; the blade is built at "
                      f"the floor incidence {incidence:.2f} deg (metal angle {result['beta_metal']:.2f} deg{reach}), "
                      "the closest match.", UniqueIncidenceWarning, stacklevel=2)
        return rotor, dict(info, **floor, reason=reason, r_s=r_s, ellipse_ratio=ratio, outside_bracket=True,
                           **result)
    if outside:
        warnings.warn(f"Unique incidence {incidence:.2f} deg for M {mach:.3f}, beta {beta:.2f} deg lies outside the "
                      f"metal-angle bracket {DESIGN_BRACKET} deg of the paper's DOE.", UniqueIncidenceWarning,
                      stacklevel=2)
    return rotor, dict(info, applied=True, r_s=r_s, ellipse_ratio=ratio, outside_bracket=outside, **result)
