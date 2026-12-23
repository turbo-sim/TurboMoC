"""Starting check of a supersonic vortex rotor passage (Kantrowitz criterion, real gas).

A supersonic passage starts only if a normal shock standing at its entrance can
be swallowed: the throat must pass the inlet mass flow at sonic conditions on
the post-shock isentrope. With A_1 the captured inlet width (pitch times
cos(beta_in)) and A_t the geometric throat, the passage starts when

    A_t / A_1 >= (rho V)_1 / (rho V)*_2,

the right-hand side being the Kantrowitz ratio evaluated with the real-gas
equation of state, including two-phase equilibrium states. Its isentropic
counterpart (rho V)_1 / (rho V)*_0 is the smallest throat the started flow
needs.
"""

import numpy as np
import jaxprop as jxp
from scipy.optimize import brentq, minimize_scalar


class Isentrope:
    """States along one isentrope at a fixed total enthalpy, parametrized by velocity."""

    def __init__(self, fluid, h0, s, T_min):
        self.fluid, self.h0, self.s = fluid, float(h0), float(s)
        self.v_max = 0.999 * np.sqrt(2 * (self.h0 - float(fluid.get_state(jxp.SmassT_INPUTS, s, T_min).h)))
        self.v_star = brentq(lambda v: v - float(self.state(v).a), 1e-3, self.v_max)

    def state(self, v):
        return self.fluid.get_state(jxp.HmassSmass_INPUTS, self.h0 - 0.5 * v * v, self.s)

    def mach(self, v):
        return v / float(self.state(v).a)

    def _mach_samples(self):
        """M(V) on a grid, with every interior maximum located exactly (the dew-line peak of wet-to-dry
        expansions), so that two roots close to a peak are never hidden inside one grid interval."""
        if getattr(self, "_samples", None) is None:
            speeds = list(np.linspace(1e-3, self.v_max, 129))
            machs = [self.mach(v) for v in speeds]
            for i in [i for i in range(1, len(speeds) - 1) if machs[i - 1] <= machs[i] > machs[i + 1]]:
                peak = minimize_scalar(lambda v: -self.mach(v), bounds=(speeds[i - 1], speeds[i + 1]),
                                       method="bounded", options={"xatol": 1e-9 * self.v_max})
                speeds.append(float(peak.x))
                machs.append(-float(peak.fun))
            order = np.argsort(speeds)
            self._samples = (np.asarray(speeds)[order], np.asarray(machs)[order])
        return self._samples

    def velocity(self, mach):
        """Velocity at a Mach number: the first crossing along the expansion (smallest V). M(V) is not monotone
        on wet-to-dry expansions (sound-speed jump at the dew line), as in ``vortex_blade._V_of_M``."""
        speeds, machs = self._mach_samples()
        above = np.flatnonzero(machs >= mach)
        if machs[0] > mach or above.size == 0:
            raise ValueError(f"Mach number {mach} outside the isentrope's range")
        k = int(above[0])
        if k == 0:
            return float(speeds[0])
        return brentq(lambda v: self.mach(v) - mach, speeds[k - 1], speeds[k])

    def flux(self, v):
        return float(self.state(v).rho) * v


def minimum_temperature(fluid_name):
    import CoolProp.CoolProp as CP
    return CP.PropsSI("Tmin", fluid_name) + 5.0


def relative_isentrope(fluid_name, P0_rel, T0_rel, Q0_rel=float("nan"), backend="HEOS"):
    fluid = jxp.Fluid(fluid_name, backend=backend)
    total = (fluid.get_state(jxp.PQ_INPUTS, P0_rel, Q0_rel) if np.isfinite(Q0_rel)
             else fluid.get_state(jxp.PT_INPUTS, P0_rel, T0_rel))
    return Isentrope(fluid, total.h, total.s, minimum_temperature(fluid_name))


def isentropic_ratio(isentrope, mach):
    return isentrope.flux(isentrope.velocity(mach)) / isentrope.flux(isentrope.v_star)


def kantrowitz_ratio(isentrope, mach):
    """Inlet mass flux over the sonic mass flux behind a normal shock at the inlet Mach number."""
    fluid = isentrope.fluid
    v1 = isentrope.velocity(mach)
    upstream = isentrope.state(v1)
    rho1, p1, h1 = float(upstream.rho), float(upstream.p), float(upstream.h)

    def downstream(v2):
        return fluid.get_state(jxp.DmassHmass_INPUTS, rho1 * v1 / v2, h1 + 0.5 * (v1 ** 2 - v2 ** 2))

    def momentum(v2):
        return p1 + rho1 * v1 ** 2 - float(downstream(v2).p) - rho1 * v1 * v2

    def safe_momentum(v2):
        try:
            return momentum(v2)
        except RuntimeError:  # Post-shock density beyond the liquid limit (dense two-phase fluids)
            return np.nan

    grid = np.linspace(0.05 * v1, 0.998 * v1, 120)
    values = [safe_momentum(v) for v in grid]
    # The physical (weak) shock is the root closest to v1. Two-phase inlets can also show spurious roots near the
    # liquid density at small v2 (wet cyclopentane, quality 0.09: v2/v1 = 0.08 and 0.09 at M 1.06, 2026-12-23).
    k = max(i for i in range(len(grid) - 1) if values[i] * values[i + 1] < 0)
    v2 = brentq(momentum, grid[k], grid[k + 1])
    behind = Isentrope(fluid, isentrope.h0, float(downstream(v2).s), minimum_temperature(fluid.name))
    return rho1 * v1 / behind.flux(behind.v_star)


def geometric_throat(rotor):
    """Smallest distance between the closed blade outline and its neighbour one pitch away."""
    outline = np.column_stack([rotor["blade"]["x"], rotor["blade"]["y"]])
    fractions = np.linspace(0, 1, 20, endpoint=False)[:, None]
    dense = np.vstack([a + fractions * (b - a) for a, b in zip(outline[:-1], outline[1:])])
    neighbour = dense[::3] + np.array([0.0, rotor["pitch"]])
    return float(np.min(np.linalg.norm(dense[:, None, :] - neighbour[None, :, :], axis=2)))


def starting_check(rotor):
    """Throat, Kantrowitz and isentropic ratios of a vortex rotor result (as written by the app worker)."""
    isentrope = relative_isentrope(rotor["fluid_name"], rotor["P0_rel"], rotor["T0_rel"],
                                   rotor.get("Q0_rel", float("nan")), rotor.get("backend", "HEOS"))
    mach, beta = float(rotor["M_inlet"]), float(rotor["beta_inlet"])
    throat_ratio = geometric_throat(rotor) / (rotor["pitch"] * np.cos(np.radians(beta)))
    kantrowitz = kantrowitz_ratio(isentrope, mach)
    return {"M_inlet": mach, "beta_inlet": beta, "axial_mach": mach * np.cos(np.radians(beta)),
            "throat_ratio": throat_ratio, "kantrowitz_ratio": kantrowitz,
            "isentropic_ratio": isentropic_ratio(isentrope, mach), "margin": throat_ratio / kantrowitz,
            "starts": bool(throat_ratio >= kantrowitz),
            "leading_edge_radius_over_pitch": rotor["blade"]["le_radius"] / rotor["pitch"]}


SEPARATION_RECOVERY = 0.5  # Goldman (NASA TN D-4422, 1968, p. 5), after Schubauer & Spangenberg (1958)


def pressure_recovery(isentrope, mach_from, mach_to):
    """Static-pressure rise from mach_from to mach_to over the dynamic pressure at mach_from (isentropic)."""
    v = isentrope.velocity(mach_from)
    state = isentrope.state(v)
    return (float(isentrope.state(isentrope.velocity(mach_to)).p) - float(state.p)) / (0.5 * float(state.rho) * v * v)


def design_limits(rotor):
    """Goldman's three blade design limitations (NASA TN D-4422, 1968), on the real-gas relative isentrope.

    - Starting: the Kantrowitz check of `starting_check`.
    - Flow separation: the outlet transition of the upper (suction) surface recompresses M_upper -> M_outlet
      and the inlet transition of the lower (pressure) surface compresses M_inlet -> M_lower. Goldman keeps the
      pressure-recovery coefficient (pressure rise over the dynamic pressure where the rise starts) below about
      1/2, and notes the supersonic separation value may be lower, so the limit is optimistic.
    - Axial Mach: with a subsonic relative axial Mach number the blade imposes its inflow angle (unique
      incidence, `unique_incidence`); the design inflow angle should match it.
    """
    check = starting_check(rotor)
    isentrope = relative_isentrope(rotor["fluid_name"], rotor["P0_rel"], rotor["T0_rel"],
                                   rotor.get("Q0_rel", float("nan")), rotor.get("backend", "HEOS"))
    upper = pressure_recovery(isentrope, float(rotor["M_upper"]), float(rotor["M_outlet"]))
    lower = pressure_recovery(isentrope, float(rotor["M_inlet"]), float(rotor["M_lower"]))
    limits = dict(check, recovery_upper=upper, recovery_lower=lower, recovery_limit=SEPARATION_RECOVERY,
                  attached=bool(max(upper, lower) < SEPARATION_RECOVERY),
                  unique_incidence=bool(check["axial_mach"] < 1.0))
    if limits["unique_incidence"]:
        try:
            unique = unique_incidence(rotor, check["M_inlet"])
            limits.update(unique_beta_inlet=unique["beta_inlet"],
                          unique_incidence_error=unique["beta_inlet"] - check["beta_inlet"])
        except ValueError:
            limits.update(unique_beta_inlet=float("nan"), unique_incidence_error=float("nan"))
    return limits


def design_for_margin(target_margin, M_lower, M_upper_bracket, **design):
    """Starting-constrained vortex design: the M_upper whose exact vortex passage, at its own natural pitch,
    has ``target_margin`` (throat over Kantrowitz ratio, with the delta* correction when ``boundary_layer`` is
    given). Replaces widening the spacing after the design, which breaks the vortex and its wave cancellation.

    ``design`` holds the other `design_rotor_vortex_blade` arguments by keyword (fluid_name, P0_rel, T0_rel,
    M_inlet, M_outlet, beta_inlet, Q0_rel, edges, boundary_layer). The bracket on M_upper must enclose the
    target (at 200 C, fixed M_lower, the margin rises with M_upper). Returns the blade with its starting check under ``"starting"``.
    """
    from turbo_moc.core.vortex_blade import design_rotor_vortex_blade

    def blade(m_upper):
        result = design_rotor_vortex_blade(M_lower=M_lower, M_upper=m_upper, **design)
        check = starting_check(dict(result, P0_rel=design["P0_rel"], T0_rel=design["T0_rel"],
                                    Q0_rel=design.get("Q0_rel", float("nan"))))
        return result, check

    m_upper = brentq(lambda m: blade(m)[1]["margin"] - target_margin, *M_upper_bracket, xtol=1e-4)
    result, check = blade(m_upper)
    return dict(result, starting=check)


def starting_curves(rotor, machs):
    """Isentropic and Kantrowitz ratios along the rotor's relative isentrope, for the starting chart."""
    isentrope = relative_isentrope(rotor["fluid_name"], rotor["P0_rel"], rotor["T0_rel"],
                                   rotor.get("Q0_rel", float("nan")), rotor.get("backend", "HEOS"))
    return np.array([[isentropic_ratio(isentrope, m), kantrowitz_ratio(isentrope, m)] for m in machs])


def prandtl_meyer(isentrope, v, count=400):
    """Real-gas Prandtl-Meyer angle [rad]: the integral of sqrt(M^2 - 1) dV / V from the sonic speed."""
    speeds = np.linspace(isentrope.v_star, v, count)
    machs = np.array([u / float(isentrope.state(u).a) for u in speeds])
    return float(np.trapezoid(np.sqrt(np.maximum(machs ** 2 - 1, 0.0)) / speeds, speeds))


def unique_incidence(rotor, mach):
    """Inflow angle [deg] a started rotor imposes on a supersonic inflow with subsonic axial component.

    Simplified form of Bufi (thesis, Sec. 3.3.4, after Starken et al. 1984): the limiting characteristic meets
    the adjacent suction surface on its straight entrance (phi_E = 0), the flow there runs along the inlet metal
    angle beta_s, and the bow-shock loss is neglected. Continuity across the passage entrance (Eq. 3.31)

        rho_1 W_1 cos(beta_1) s = rho_E W_E (s cos(beta_s) - r)

    and the simple-wave relation along the right-running characteristic (Eq. 3.34)

        beta_1 - beta_s = nu(M_E) - nu(M_1)

    fix beta_1 and M_E; s is the blade spacing and r the leading-edge radius.
    """
    isentrope = relative_isentrope(rotor["fluid_name"], rotor["P0_rel"], rotor["T0_rel"],
                                   rotor.get("Q0_rel", float("nan")), rotor.get("backend", "HEOS"))
    spacing, radius = float(rotor["pitch"]), float(rotor["blade"]["le_radius"])
    metal = np.radians(float(rotor["beta_inlet"]))
    v1 = isentrope.velocity(mach)
    nu1, flux1 = prandtl_meyer(isentrope, v1), isentrope.flux(v1)
    width = spacing * np.cos(metal) - radius

    def angle(v):
        return metal + prandtl_meyer(isentrope, v) - nu1

    def residual(v):
        return flux1 * np.cos(angle(v)) * spacing - isentrope.flux(v) * width

    try:
        v_top = isentrope.velocity(min(2.5 * mach, 4.0))
    except ValueError:  # Mach not reachable before the triple point (dense fluids): search the whole isentrope
        v_top = isentrope.v_max
    grid = np.linspace(1.0001 * isentrope.v_star, v_top, 40)
    values = [residual(v) for v in grid]
    roots = [brentq(residual, grid[i], grid[i + 1]) for i in range(len(grid) - 1) if values[i] * values[i + 1] < 0]
    if mach * np.cos(metal) >= 1.0 or not roots:
        raise ValueError("No unique incidence: the axial inflow is supersonic or the passage cannot pass the flow.")
    vE = min(roots, key=lambda v: abs(angle(v) - metal))
    return {"beta_inlet": float(np.degrees(angle(vE))), "incidence": float(np.degrees(angle(vE) - metal)),
            "M_E": vE / float(isentrope.state(vE).a), "width_ratio": float(width / (spacing * np.cos(metal)))}
