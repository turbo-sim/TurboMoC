"""Coupled tangential wall-node reparametrization along exact stator blade CAD.

Projects blade wall and inflation collar nodes onto the exact analytic blade
CAD contour (cubic B-spline + circular trailing-edge arc, ~1e-13 mm fidelity),
solves a single coupled sparse linear elasticity system (factored once at the
reference span and reused across all spanwise stations) for smooth tangential
arc-length sliding along the wall, reconstructs collar nodes on the exact
curved CAD at the shifted arc-lengths, and completes one final exact seamless
periodic core elasticity back-substitution.

Zero blade geometry change: every wall node moves strictly along the exact
analytic scaled blade contour.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import deformation as dm


def supports_wall_sliding(blade: dict | None) -> bool:
    """Return True when ``blade`` carries the analytic cubic B-spline + circular TE CAD."""
    if not isinstance(blade, dict) or "boundary_splines" in blade:
        return False
    trailing = blade.get("trailing_edge")
    return (
        "control_points" in blade
        and "knots" in blade
        and isinstance(trailing, dict)
        and "x" in trailing
        and "y" in trailing
        and len(trailing["x"]) >= 3
    )


class ExactBladeContour:
    """Exact arc-length-parameterized closed stator blade CAD (cubic B-spline + TE circle).

    Evaluates exact position, unit tangent, and outward (fluid-pointing) unit normal
    for any spline arc-length ``s`` in ``[0, L_spline]`` or TE circular arc ``u`` in ``[0, 1]``.
    """

    def __init__(self, blade: dict, n_table: int = 16001):
        ctrl = np.asarray(blade["control_points"], dtype=float)
        knots = np.asarray(blade["knots"], dtype=float)
        self.spline = BSpline(knots, ctrl, 3)
        self.dspline = self.spline.derivative(1)
        self.d2spline = self.spline.derivative(2)
        self.t0 = float(self.spline.t[self.spline.k])
        self.t1 = float(self.spline.t[-self.spline.k - 1])

        t_grid = np.linspace(self.t0, self.t1, n_table)
        pts = np.asarray(self.spline(t_grid), dtype=float)
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_grid = np.concatenate([[0.0], np.cumsum(ds)])
        self.t_grid = t_grid
        self.s_grid = s_grid
        self.L_spline = float(s_grid[-1])

        # Exact trailing-edge circular arc connecting spline(t1) -> te_mid -> spline(t0)
        te = np.column_stack((blade["trailing_edge"]["x"], blade["trailing_edge"]["y"]))
        p_end = np.asarray(self.spline(self.t1), dtype=float)
        p_start = np.asarray(self.spline(self.t0), dtype=float)
        self.te_center = 0.5 * (p_start + p_end)
        self.te_radius = 0.5 * float(np.linalg.norm(p_end - p_start))
        self.theta_end = float(
            np.arctan2(p_end[1] - self.te_center[1], p_end[0] - self.te_center[0])
        )
        te_mid = te[len(te) // 2]
        theta_mid = float(
            np.arctan2(te_mid[1] - self.te_center[1], te_mid[0] - self.te_center[0])
        )
        diff_pos = (theta_mid - self.theta_end) % (2.0 * np.pi)
        self.te_sweep = np.pi if diff_pos < np.pi else -np.pi
        self.L_te = float(np.pi * self.te_radius)
        self.L_total = self.L_spline + self.L_te

        # Outward normal sign using signed area of closed contour
        theta_arc = np.linspace(self.theta_end, self.theta_end + self.te_sweep, 201)[1:-1]
        arc_pts = self.te_center + self.te_radius * np.column_stack(
            (np.cos(theta_arc), np.sin(theta_arc))
        )
        closed = np.vstack((pts[::8], arc_pts))
        area2 = float(
            np.sum(
                closed[:, 0] * np.roll(closed[:, 1], -1)
                - closed[:, 1] * np.roll(closed[:, 0], -1)
            )
        )
        self.normal_sign = 1.0 if area2 > 0.0 else -1.0

        self.s_le = float(s_grid[int(np.argmax(pts[:, 1]))])

        self._sample_s_sp = s_grid[::2]
        self._sample_t_sp = t_grid[::2]
        self._sample_p_sp = pts[::2]
        self._tree_sp = cKDTree(self._sample_p_sp)

        theta_s = np.linspace(self.theta_end, self.theta_end + self.te_sweep, 401)
        self._sample_th_te = theta_s
        self._sample_p_te = self.te_center + self.te_radius * np.column_stack(
            (np.cos(theta_s), np.sin(theta_s))
        )
        self._tree_te = cKDTree(self._sample_p_te)

    def t_from_s(self, s: np.ndarray) -> np.ndarray:
        """Invert arc-length ``s`` -> spline parameter ``t`` with Simpson + Newton refinement."""
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.L_spline)
        t = np.interp(s, self.s_grid, self.t_grid)
        idx = np.clip(
            np.searchsorted(self.s_grid, s, side="right") - 1, 0, len(self.s_grid) - 2
        )
        t_lo = self.t_grid[idx]
        s_lo = self.s_grid[idx]
        for _ in range(3):
            t_mid = 0.5 * (t_lo + t)
            v_lo = np.linalg.norm(self.dspline(t_lo), axis=-1)
            v_mid = np.linalg.norm(self.dspline(t_mid), axis=-1)
            v_hi = np.linalg.norm(self.dspline(t), axis=-1)
            s_cur = s_lo + (t - t_lo) * (v_lo + 4.0 * v_mid + v_hi) / 6.0
            t = np.clip(t - (s_cur - s) / np.maximum(v_hi, 1e-14), self.t0, self.t1)
        return t

    def eval_spline_at_s(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pos, unit_tangent, unit_outward_normal)`` on exact B-spline at ``s``."""
        t = self.t_from_s(s)
        pos = np.asarray(self.spline(t), dtype=float)
        d = np.asarray(self.dspline(t), dtype=float)
        tn = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-15)
        nm = self.normal_sign * np.column_stack((tn[:, 1], -tn[:, 0]))
        return pos, tn, nm

    def eval_te_at_u(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pos, unit_tangent, unit_outward_normal)`` on exact TE arc for ``u in [0, 1]``."""
        th = self.theta_end + np.clip(u, 0.0, 1.0) * self.te_sweep
        radial = np.column_stack((np.cos(th), np.sin(th)))
        pos = self.te_center + self.te_radius * radial
        sgn = 1.0 if self.te_sweep > 0 else -1.0
        tn = sgn * np.column_stack((-np.sin(th), np.cos(th)))
        nm = self.normal_sign * np.column_stack((tn[:, 1], -tn[:, 0]))
        return pos, tn, nm

    def project(self, xy: np.ndarray) -> dict:
        """Exact orthogonal projection of points ``xy`` onto the closed blade contour."""
        xy = np.asarray(xy, dtype=float)
        _, i_sp = self._tree_sp.query(xy)

        t_cur = self._sample_t_sp[i_sp].copy()
        for _ in range(8):
            c = np.asarray(self.spline(t_cur), dtype=float)
            dc = np.asarray(self.dspline(t_cur), dtype=float)
            d2c = np.asarray(self.d2spline(t_cur), dtype=float)
            diff = c - xy
            f = np.sum(diff * dc, axis=1)
            df = np.sum(dc * dc + diff * d2c, axis=1)
            step = np.where(np.abs(df) > 1e-14, f / df, 0.0)
            t_cur = np.clip(t_cur - step, self.t0, self.t1)
        c_sp = np.asarray(self.spline(t_cur), dtype=float)
        dist_sp = np.linalg.norm(c_sp - xy, axis=1)

        rel = xy - self.te_center
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        if self.te_sweep > 0:
            rel_ang = (ang - self.theta_end) % (2.0 * np.pi)
        else:
            rel_ang = (self.theta_end - ang) % (2.0 * np.pi)
        u_te = np.where(
            rel_ang <= np.pi, rel_ang / np.pi, np.where(rel_ang > 1.5 * np.pi, 0.0, 1.0)
        )
        c_te, tn_te, nm_te = self.eval_te_at_u(u_te)
        dist_te = np.linalg.norm(c_te - xy, axis=1)

        is_te = dist_te < dist_sp - 1e-11

        idx = np.clip(
            np.searchsorted(self.t_grid, t_cur, side="right") - 1, 0, len(self.t_grid) - 2
        )
        t_lo = self.t_grid[idx]
        t_mid = 0.5 * (t_lo + t_cur)
        v_lo = np.linalg.norm(self.dspline(t_lo), axis=-1)
        v_mid = np.linalg.norm(self.dspline(t_mid), axis=-1)
        v_hi = np.linalg.norm(self.dspline(t_cur), axis=-1)
        s_sp = self.s_grid[idx] + (t_cur - t_lo) * (v_lo + 4.0 * v_mid + v_hi) / 6.0

        d_sp_vec = np.asarray(self.dspline(t_cur), dtype=float)
        tn_sp = d_sp_vec / np.maximum(np.linalg.norm(d_sp_vec, axis=1, keepdims=True), 1e-15)
        nm_sp = self.normal_sign * np.column_stack((tn_sp[:, 1], -tn_sp[:, 0]))

        foot = np.where(is_te[:, None], c_te, c_sp)
        tn = np.where(is_te[:, None], tn_te, tn_sp)
        nm = np.where(is_te[:, None], nm_te, nm_sp)
        off = xy - foot
        a_off = np.sum(off * tn, axis=1)
        b_off = np.sum(off * nm, axis=1)
        dist = np.where(is_te, dist_te, dist_sp)

        return {
            "is_te": is_te,
            "s_spline": s_sp,
            "u_te": u_te,
            "foot": foot,
            "tangent": tn,
            "normal": nm,
            "a_off": a_off,
            "b_off": b_off,
            "dist": dist,
        }


class TangentialWallSlideDeformer:
    """Seamless periodic P1 elasticity with coupled tangential wall-node sliding.

    A single sparse linear solve (factored once at the reference span and reused
    across all spanwise stations) computes the smooth arc-length shift ``ds(s)``
    along the exact blade CAD that minimizes fluid-core elastic strain energy
    subject to dimensionless 1D wall stretch (``gamma_stretch``) and spanwise
    anchor (``gamma_anchor``) regularization.
    """

    def __init__(
        self,
        section: dict,
        blade_ref: dict,
        pitch: float,
        *,
        gamma_stretch: float = 0.5,
        gamma_anchor: float = 0.2,
        pin_le: bool = True,
        te_margin_mm: float = 1.5,
        le_margin_mm: float = 1.5,
        elastic_strength: float = 3.0,
        elastic_radius_factor: float = 0.5,
        elastic_nu: float = 0.45,
        max_slide_mm: float = 12.0,
    ):
        t0 = perf_counter()
        self.section = section
        self.pitch = float(pitch)
        self.gamma_stretch = float(gamma_stretch)
        self.gamma_anchor = float(gamma_anchor)
        self.pin_le = bool(pin_le)

        self.xy = np.asarray(section["xy"], dtype=float)
        n_nodes = len(self.xy)
        self.collar = dm.identify_protected_collar(section)
        self.collar_mask = np.zeros(n_nodes, dtype=bool)
        self.collar_mask[self.collar] = True
        self.wall_nodes = np.unique(section["boundaries"]["blade"])

        self.contour = ExactBladeContour(blade_ref)
        # Guard margins for very small blades while preserving exact mm defaults for normal blades
        te_margin = min(float(te_margin_mm), 0.05 * self.contour.L_spline)
        le_margin = min(float(le_margin_mm), 0.05 * self.contour.L_spline)
        self.max_slide_mm = min(float(max_slide_mm), 0.15 * self.contour.L_spline)

        self.collar_proj = self.contour.project(self.xy[self.collar])
        rebuilt = (
            self.collar_proj["foot"]
            + self.collar_proj["a_off"][:, None] * self.collar_proj["tangent"]
            + self.collar_proj["b_off"][:, None] * self.collar_proj["normal"]
        )
        rt_err = float(np.max(np.linalg.norm(rebuilt - self.xy[self.collar], axis=1)))
        wall_proj = self.contour.project(self.xy[self.wall_nodes])
        wall_cad_err = float(np.max(wall_proj["dist"]))
        if rt_err > 1e-10 or wall_cad_err > 1e-5:
            raise RuntimeError(
                f"CAD projection check failed: rt_err={rt_err:.2e}, wall_err={wall_cad_err:.2e}"
            )

        sp_wall_mask = ~wall_proj["is_te"]
        sp_s = wall_proj["s_spline"][sp_wall_mask]
        order = np.argsort(sp_s)
        self.chain_s = sp_s[order]
        self.chain_s_ext = np.concatenate([[0.0], self.chain_s, [self.contour.L_spline]])
        n_chain = len(self.chain_s_ext)
        self.n_chain = n_chain

        pinned_chain = (self.chain_s_ext <= te_margin) | (
            self.chain_s_ext >= self.contour.L_spline - te_margin
        )
        if pin_le:
            pinned_chain |= np.abs(self.chain_s_ext - self.contour.s_le) <= le_margin
        self.pinned_chain = pinned_chain
        self.free_chain = np.flatnonzero(~pinned_chain)
        self.chain_to_free = np.full(n_chain, -1, dtype=int)
        self.chain_to_free[self.free_chain] = np.arange(len(self.free_chain))

        self.core_solver = dm.SeamlessPeriodicDeformer(
            "elastic",
            section,
            pitch,
            free_periodic_y=True,
            elastic_strength=elastic_strength,
            elastic_radius_factor=elastic_radius_factor,
            elastic_nu=elastic_nu,
        )

        # Assemble P1 elasticity strictly on core cells so thin BL cells do not pollute wall-force balance
        core_cells = {}
        for kind, blk in section["cells"].items():
            if not len(blk):
                continue
            keep = ~np.all(self.collar_mask[blk], axis=1)
            if np.any(keep):
                core_cells[kind] = blk[keep]

        n_core_free = len(self.core_solver.free_dofs)
        n_tau_free = len(self.free_chain)
        self.n_core_free = n_core_free
        self.n_tau_free = n_tau_free

        if not core_cells or n_tau_free == 0:
            self.P_slide = None
            self.K_core = None
            self.coupled_factor = None
            self.setup_s = round(perf_counter() - t0, 4)
            return

        K_core = dm.assemble_elastic_stiffness(
            self.xy,
            core_cells,
            self.collar,
            pitch,
            radius_factor=elastic_radius_factor,
            strength=elastic_strength,
            nu=elastic_nu,
            mode="distance",
        )

        collar_lookup = np.full(n_nodes, -1, dtype=int)
        collar_lookup[self.collar] = np.arange(len(self.collar))
        core_node_ids = np.unique(np.concatenate([blk.ravel() for blk in core_cells.values()]))
        front_nodes = core_node_ids[self.collar_mask[core_node_ids]]

        n_total_free = n_core_free + n_tau_free

        red_to_z = np.full(2 * self.core_solver.n_red, -1, dtype=int)
        red_to_z[self.core_solver.free_dofs] = np.arange(n_core_free)

        rows_p, cols_p, vals_p = [], [], []
        inv_map = self.core_solver.inv_map
        for node in range(n_nodes):
            r_id = inv_map[node]
            for comp in (0, 1):
                z_col = red_to_z[2 * r_id + comp]
                if z_col >= 0:
                    rows_p.append(2 * node + comp)
                    cols_p.append(z_col)
                    vals_p.append(1.0)

        for node in front_nodes:
            ci = collar_lookup[node]
            if self.collar_proj["is_te"][ci]:
                continue
            s_val = float(self.collar_proj["s_spline"][ci])
            tn = self.collar_proj["tangent"][ci]
            k = int(
                np.clip(
                    np.searchsorted(self.chain_s_ext, s_val, side="right") - 1,
                    0,
                    n_chain - 2,
                )
            )
            ds_seg = self.chain_s_ext[k + 1] - self.chain_s_ext[k]
            w = (
                0.0
                if ds_seg <= 1e-14
                else float(np.clip((s_val - self.chain_s_ext[k]) / ds_seg, 0.0, 1.0))
            )
            for idx_ch, wt in ((k, 1.0 - w), (k + 1, w)):
                tf = self.chain_to_free[idx_ch]
                if tf >= 0 and wt > 0.0:
                    col = n_core_free + tf
                    rows_p.extend((2 * node, 2 * node + 1))
                    cols_p.extend((col, col))
                    vals_p.extend((wt * float(tn[0]), wt * float(tn[1])))

        self.P_slide = coo_matrix(
            (vals_p, (rows_p, cols_p)), shape=(2 * n_nodes, n_total_free)
        ).tocsc()
        self.K_core = K_core

        L_w = self.contour.L_spline
        r_reg, c_reg, v_reg = [], [], []
        ds_chain = np.diff(self.chain_s_ext)
        ds_dual = np.zeros(n_chain, dtype=float)
        ds_dual[:-1] += 0.5 * ds_chain
        ds_dual[1:] += 0.5 * ds_chain

        for k in range(n_chain - 1):
            dsk = max(float(ds_chain[k]), 1e-9)
            k_st = self.gamma_stretch * L_w / dsk
            fa, fb = self.chain_to_free[k], self.chain_to_free[k + 1]
            if fa >= 0:
                r_reg.append(n_core_free + fa)
                c_reg.append(n_core_free + fa)
                v_reg.append(k_st)
            if fb >= 0:
                r_reg.append(n_core_free + fb)
                c_reg.append(n_core_free + fb)
                v_reg.append(k_st)
            if fa >= 0 and fb >= 0:
                r_reg.extend((n_core_free + fa, n_core_free + fb))
                c_reg.extend((n_core_free + fb, n_core_free + fa))
                v_reg.extend((-k_st, -k_st))

        for k in range(n_chain):
            fa = self.chain_to_free[k]
            if fa >= 0:
                k_an = (self.gamma_anchor / L_w) * float(ds_dual[k])
                r_reg.append(n_core_free + fa)
                c_reg.append(n_core_free + fa)
                v_reg.append(k_an)

        K_reg = coo_matrix((v_reg, (r_reg, c_reg)), shape=(n_total_free, n_total_free)).tocsc()
        K_sys = (self.P_slide.T @ K_core @ self.P_slide + K_reg).tocsc()
        self.coupled_factor = splu(K_sys)
        self.setup_s = round(perf_counter() - t0, 4)

    def slid_collar_target(self, scale: float) -> tuple[np.ndarray, dict]:
        """Solve coupled tangential wall slide and return exact curved collar coordinates."""
        if np.isclose(scale, 1.0, rtol=1e-12, atol=1e-12) or self.coupled_factor is None:
            return self.xy[self.collar] * scale, {
                "slide_s": 0.0,
                "max_slide_mm": 0.0,
                "min_spacing_ratio": 1.0,
                "max_spacing_ratio": 1.0,
                "ds_chain_mm": [0.0] * self.n_chain,
            }
        t0 = perf_counter()
        bg = np.column_stack((self.xy[:, 0], self.xy[:, 1] * scale))
        d_base = np.zeros((len(self.xy), 2), dtype=float)
        d_base[self.collar] = self.xy[self.collar] * scale - bg[self.collar]

        rhs = -(self.P_slide.T @ (self.K_core @ d_base.ravel()))
        z = self.coupled_factor.solve(rhs)
        tau_free = z[self.n_core_free :]

        ds_chain_ref = np.zeros(self.n_chain, dtype=float)
        ds_chain_ref[self.free_chain] = np.clip(
            tau_free / scale, -self.max_slide_mm, self.max_slide_mm
        )

        s_new_chain = self.chain_s_ext + ds_chain_ref
        ds_orig = np.diff(self.chain_s_ext)
        ds_moved = np.diff(s_new_chain)
        valid_seg = ds_orig > 1e-9
        ratios = ds_moved[valid_seg] / ds_orig[valid_seg]
        if float(np.min(ratios)) <= 0.15:
            damp = 1.0
            while (
                damp > 0.05
                and float(
                    np.min(
                        np.diff(self.chain_s_ext + damp * ds_chain_ref)[valid_seg]
                        / ds_orig[valid_seg]
                    )
                )
                < 0.25
            ):
                damp *= 0.7
            ds_chain_ref *= damp
            s_new_chain = self.chain_s_ext + ds_chain_ref
            ratios = np.diff(s_new_chain)[valid_seg] / ds_orig[valid_seg]

        is_te = self.collar_proj["is_te"]
        q_collar = np.empty((len(self.collar), 2), dtype=float)
        q_collar[is_te] = self.xy[self.collar[is_te]] * scale

        sp_m = ~is_te
        s_col_orig = self.collar_proj["s_spline"][sp_m]
        ds_col = np.interp(s_col_orig, self.chain_s_ext, ds_chain_ref)
        s_col_new = np.clip(s_col_orig + ds_col, 0.0, self.contour.L_spline)
        pos_new, tn_new, nm_new = self.contour.eval_spline_at_s(s_col_new)
        q_collar[sp_m] = scale * (
            pos_new
            + self.collar_proj["a_off"][sp_m, None] * tn_new
            + self.collar_proj["b_off"][sp_m, None] * nm_new
        )
        return q_collar, {
            "slide_s": perf_counter() - t0,
            "max_slide_mm": round(float(np.max(np.abs(ds_chain_ref)) * scale), 3),
            "min_spacing_ratio": round(float(np.min(ratios)), 4),
            "max_spacing_ratio": round(float(np.max(ratios)), 4),
            "ds_chain_mm": (ds_chain_ref * scale).tolist(),
        }

    def deform(
        self,
        scale: float,
        *,
        offset=(0.0, 0.0),
        check_cad: bool = False,
    ) -> tuple[np.ndarray, dict]:
        """Deform section to conformal scale ``scale`` using coupled tangential wall sliding."""
        off = np.asarray(offset, dtype=float)
        if np.isclose(scale, 1.0, rtol=1e-12, atol=1e-12) and not np.any(off):
            return self.xy.copy(), {
                "solve_s": 0.0,
                "n_inverted": 0,
                "max_slide_mm": 0.0,
                "min_spacing_ratio": 1.0,
                "max_spacing_ratio": 1.0,
                "wall_cad_err_mm": 0.0,
                "periodic_err_mm": 0.0,
            }

        t0 = perf_counter()
        bg = np.column_stack((self.xy[:, 0] + off[0], self.xy[:, 1] * scale + off[1]))
        q_collar_local, s_info = self.slid_collar_target(scale)
        q_collar = q_collar_local + off

        cs = self.core_solver
        d_red = np.zeros(2 * cs.n_red, dtype=float)
        collar_red = cs.inv_map[self.collar]
        collar_delta = q_collar - bg[self.collar]
        d_red[2 * collar_red] = collar_delta[:, 0]
        d_red[2 * collar_red + 1] = collar_delta[:, 1]
        if cs.factor is not None:
            rhs_final = -cs.coupling @ d_red[cs.fixed_dofs]
            d_red[cs.free_dofs] = cs.factor.solve(rhs_final)
        q = bg + (cs.P_vec @ d_red).reshape(-1, 2)
        q[self.collar] = q_collar

        solve_s = perf_counter() - t0
        n_inv, _ = dm.count_inverted_cells(q, self.section["cells"])
        per_err = float(
            np.max(np.linalg.norm(q[cs.slave] - q[cs.master] - [self.pitch, 0.0], axis=1))
        )
        wall_cad_err = (
            float(
                np.max(self.contour.project((q[self.wall_nodes] - off) / scale)["dist"]) * scale
            )
            if check_cad
            else 0.0
        )

        return q, {
            "solve_s": round(solve_s, 4),
            "n_inverted": int(n_inv),
            "max_slide_mm": s_info["max_slide_mm"],
            "min_spacing_ratio": s_info["min_spacing_ratio"],
            "max_spacing_ratio": s_info["max_spacing_ratio"],
            "wall_cad_err_mm": wall_cad_err,
            "periodic_err_mm": per_err,
            "ds_chain_mm": s_info["ds_chain_mm"],
        }
