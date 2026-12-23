"""Stage statistics in JAX (JAX plan section 5, item 1): counterpart of the stage chain of ``app.design_statistics``.

Same equations as ``design_statistics.rotor_statistics`` (IMPROVEMENTS items 1-2): the rotor inlet triangle at the
relative FLOW angle, rothalpy conserved through the rotor (axial or radial, U2 = U1 r2/r1), Euler work, and the
total-to-static isentropic drop from the stage inlet, h00 - h(p2, s00).

Fluid properties come from ``jaxprop.FluidJAX`` (CoolProp with derivatives; ``jaxprop.Fluid``, the app's, cannot be
traced). The one root of the chain, the static state at a given (h0, s, M), is the reference's own
(``design_statistics.static_from_velocity``, brentq) through ``jax.pure_callback``, so values equal the NumPy path to its
root tolerance; its derivative follows from the implicit-function theorem on r(h) = sqrt(2 (h0 - h)) - M a(h, s), with
the partials of r from ``FluidJAX``. That keeps the flashing kinks the brentq bracket handles out of a JAX Newton loop.

Accuracy of the derivatives: that of ``FluidJAX``'s, some of which jaxprop forms by finite differences (relative step
1e-4). Measured (2026-12-23): d eta_ts / d beta_out within 1e-10 of central differences of the NumPy path,
d eta_ts / d M_out within 2e-6 (Air) and 1e-5 (cyclopentane), since it goes through d a / d h.
Nothing in the app imports this module; ``tests/test_jax_stage.py`` guards it against the NumPy path.
"""
import jax
import jax.numpy as jnp
import jaxprop as jxp
import numpy as np

import turbo_moc.jax_rotor  # noqa: F401  (float64)


class StageModel:
    """Stage statistics of one fluid, differentiable in every input (``jax.grad`` / ``jacfwd``; ``jit`` works)."""

    def __init__(self, fluid_name, backend="HEOS"):
        self.reference = jxp.Fluid(fluid_name, backend)
        self.fluid = jxp.FluidJAX(fluid_name, backend)
        self.static_enthalpy = self._static_enthalpy()

    def _static_enthalpy(self):
        from turbo_moc.app.design_statistics import static_from_velocity
        reference, fluid = self.reference, self.fluid

        def primal(h0, s, mach):
            return jax.pure_callback(
                lambda a, b, c: np.float64(static_from_velocity(reference, float(a), float(b), float(c))["h"]),
                jax.ShapeDtypeStruct((), jnp.float64), h0, s, mach, vmap_method="sequential")

        def residual(h, h0, s, mach):
            return jnp.sqrt(2.0 * (h0 - h)) - mach * fluid.get_state(jxp.HmassSmass_INPUTS, h, s).a

        @jax.custom_jvp
        def static_enthalpy(h0, s, mach):
            return primal(h0, s, mach)

        @static_enthalpy.defjvp
        def _jvp(primals, tangents):
            h0, s, mach = primals
            h = primal(h0, s, mach)
            dr_h, dr_h0, dr_s, dr_m = jax.grad(residual, argnums=(0, 1, 2, 3))(h, h0, s, mach)
            dh0, ds, dm = tangents
            return h, -(dr_h0 * dh0 + dr_s * ds + dr_m * dm) / dr_h

        return static_enthalpy

    def choked_mass_flux(self, h00, s00):
        """(rho V)* of the isentrope of (h00, s00), as ``design_statistics.choked_mass_flux`` (same search, same value).

        The derivative is the envelope-theorem one, d(rho V)/d(h00, s00) at the fixed arg-max pressure. It holds for a
        smooth maximum (vapour or supercritical inlets). At a flashing kink the maximum sits on the saturation line,
        which moves with s00, and this derivative misses that term: ``choked_is_smooth`` tells the two apart.
        """
        from turbo_moc.app.design_statistics import choked_point
        reference, fluid = self.reference, self.fluid

        def pressure(h, s):
            def search(a, b):
                state = reference.get_state(jxp.HmassSmass_INPUTS, float(a), float(b))
                return np.float64(choked_point(reference, {"p": float(state.p), "h": float(a), "s": float(b)})[1])
            return jax.pure_callback(search, jax.ShapeDtypeStruct((), jnp.float64), h, s, vmap_method="sequential")

        p_star = pressure(jax.lax.stop_gradient(h00), jax.lax.stop_gradient(s00))  # envelope theorem: p* held
        local = fluid.get_state(jxp.PSmass_INPUTS, p_star, s00)
        return local.rho * jnp.sqrt(2.0 * (h00 - local.h))

    def choked_is_smooth(self, h00, s00, relative_step=1e-3):
        """True when the choked state is a smooth maximum of rho V(p), False at a kink (flashing, kink-choked throat).

        Near a smooth maximum the drop of rho V grows quadratically with the distance in p (x100 for 10 x the step), at a
        kink linearly (x10): both sides must grow by more than x30 from ``relative_step`` / 10 to ``relative_step``.
        """
        from turbo_moc.app.design_statistics import choked_point
        state = self.reference.get_state(jxp.HmassSmass_INPUTS, float(h00), float(s00))
        total = {"p": float(state.p), "h": float(h00), "s": float(s00)}
        peak, p_star = choked_point(self.reference, total)

        def drop(step):
            local = self.reference.get_state(jxp.PSmass_INPUTS, p_star * (1 + step), float(s00))
            return peak - float(local.rho) * np.sqrt(max(2 * (float(h00) - float(local.h)), 0.0))
        for sign in (-1, 1):
            near, far = drop(sign * relative_step / 10), drop(sign * relative_step)
            if not (near > 0 and far > 30 * near):
                return False
        return True

    def total(self, pressure, temperature):
        """(h00, s00) of a PT stage inlet."""
        state = self.fluid.get_state(jxp.PT_INPUTS, pressure, temperature)
        return state.h, state.s

    def performance(self, h00, s00, inlet_h, inlet_s, mach_inlet, mach_outlet, beta_inlet, beta_outlet, speed,
                    radius_ratio=1.0):
        """Stage rows of ``rotor_statistics`` for a rotor inlet static state (h, s) and its relative Mach numbers.

        Angles in degrees (``beta_inlet`` is the relative flow angle), ``speed`` = U1 [m/s], ``radius_ratio`` r2/r1.
        Returns a dict of JAX scalars: work, isentropic drop, eta_ts, degree of reaction, exit kinetic-energy fraction,
        velocity ratio U1/c0 and the exit axial Mach number.
        """
        fluid = self.fluid
        inlet = fluid.get_state(jxp.HmassSmass_INPUTS, inlet_h, inlet_s)
        beta1, beta2 = jnp.radians(beta_inlet), jnp.radians(beta_outlet)
        w1 = mach_inlet * inlet.a
        u2 = speed * radius_ratio
        h0_relative = inlet_h + 0.5 * w1 ** 2 - (0.5 * speed ** 2 - 0.5 * u2 ** 2)
        outlet_h = self.static_enthalpy(h0_relative, inlet_s, mach_outlet)
        outlet = fluid.get_state(jxp.HmassSmass_INPUTS, outlet_h, inlet_s)
        w2 = mach_outlet * outlet.a
        wt1, wm2, wt2 = w1 * jnp.sin(beta1), w2 * jnp.cos(beta2), w2 * jnp.sin(beta2)
        vt1, vt2 = wt1 + speed, wt2 + u2
        work = speed * vt1 - u2 * vt2
        ideal = fluid.get_state(jxp.PSmass_INPUTS, outlet.p, s00)
        isentropic = h00 - ideal.h
        return {"work": work, "isentropic_drop": isentropic, "eta_ts": work / isentropic,
                "reaction": (inlet_h - outlet_h) / (h00 - outlet_h),
                "kinetic_fraction": 0.5 * (wm2 ** 2 + vt2 ** 2) / isentropic,
                "velocity_ratio": speed / jnp.sqrt(2.0 * isentropic),
                "exit_axial_mach": mach_outlet * jnp.abs(jnp.cos(beta2))}
