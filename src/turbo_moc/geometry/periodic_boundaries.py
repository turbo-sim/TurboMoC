"""Curvilinear periodic flow-domain construction powered by ``nurbspy``.

Implements a 2-stage purely geometric pipeline shared by stators and rotors:

  - ``euclidean``: closed-form vectorized Euclidean medial bisection
    ``d(p, blade_0) == d(p, blade_+1)`` with a smooth trailing-edge exit-ray
    blend, fitted into a clamped C2 strictly y-monotone cubic B-spline via a
    single linear KKT solve (~5 ms).
  - ``curvature`` (default): warm-starts from ``euclidean``, then polishes the
    free interior control points via analytical-gradient L-BFGS-B minimizing
    ``-softmin(d_0, d_1) + w_kappa * int kappa(s)^2 ds``. When ``section_scales``
    varies across span (e.g. annular hub/midspan/shroud), clearance is optimized
    jointly across all supplied scales so every spanwise section stays centered.
  - ``containment`` (opt-in): the ``curvature`` reference, unless a solid point of
    the blade lies beyond a periodic boundary or a boundary is closer than
    ``CONTAINMENT_CLEARANCE_MM``. Then the reference is projected into the feasible
    horizontal band and refit with the same end constraints; the contained candidate
    with the larger clearance is kept.

Outputs turbo_moc's 3-segment CAD contract:
  ``reference_spline_names = ["inlet_spline", "blade_reference_spline", "outlet_spline"]``
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from nurbspy.numpy import compute_basis_polynomials, compute_basis_polynomials_derivatives
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree

PERIODIC_METHODS = ("curvature", "euclidean", "containment")


def validate_periodic_method(method: str) -> str:
    """Validate ``flow_domain.periodic_method``."""
    if method not in PERIODIC_METHODS:
        raise ValueError(
            f"flow_domain.periodic_method must be one of {PERIODIC_METHODS}, got {method!r}."
        )
    return method


def _blade_x_bounds_at_y(contour: np.ndarray, y_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x_min, x_max)`` horizontal slice intersections of a closed contour at ``y_vals``."""
    a, b = contour[:-1], contour[1:]
    dy = b[:, 1] - a[:, 1]
    keep = np.abs(dy) > 1e-12
    a, b, dy = a[keep], b[keep], dy[keep]
    frac = (y_vals[:, None] - a[None, :, 1]) / dy[None, :]
    valid = (frac >= -1e-9) & (frac <= 1.0 + 1e-9)
    xs = a[None, :, 0] + frac * (b - a)[None, :, 0]
    x_min = np.min(np.where(valid, xs, np.inf), axis=1)
    x_max = np.max(np.where(valid, xs, -np.inf), axis=1)
    return x_min, x_max


def _build_nurbspy_basis(
    knots: np.ndarray, degree: int, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate B-spline basis and 1st/2nd derivatives via ``nurbspy.numpy``."""
    n_ctrl = len(knots) - degree - 1
    n = n_ctrl - 1
    B = compute_basis_polynomials(n, degree, knots, u).T
    B1 = compute_basis_polynomials_derivatives(n, degree, knots, u, derivative_order=1).T
    B2 = compute_basis_polynomials_derivatives(n, degree, knots, u, derivative_order=2).T
    return B, B1, B2


def _sample_euclidean_medial_axis(
    blade: dict,
    y_top: float,
    y_bot: float,
    *,
    n_y: int = 160,
    contour0: np.ndarray,
    tree0: cKDTree,
    tree1: cKDTree,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equidistant curve ``x_ref(y)`` via 22-step vectorized bisection."""
    pitch = float(blade["pitch"])
    y_vals = np.linspace(y_top, y_bot, n_y)
    x0_min, x0_max = _blade_x_bounds_at_y(contour0, y_vals)
    x1_min = x0_min + pitch

    le_pt = contour0[np.argmax(contour0[:, 1])]
    te_pt = contour0[np.argmin(contour0[:, 1])]
    slope_in = -np.tan(np.deg2rad(blade["metal_angle_in"]))
    slope_out = -np.tan(np.deg2rad(blade["metal_angle_out"]))

    inside_span = np.isfinite(x0_max) & np.isfinite(x1_min) & (x1_min > x0_max)
    center = np.where(
        y_vals >= le_pt[1],
        le_pt[0] + 0.5 * pitch + slope_in * (y_vals - le_pt[1]),
        te_pt[0] + 0.5 * pitch + slope_out * (y_vals - te_pt[1]),
    )
    lo = np.where(inside_span, x0_max + 1e-6, center - 0.8 * pitch)
    hi = np.where(inside_span, x1_min - 1e-6, center + 0.8 * pitch)

    def eval_phi(x_arr: np.ndarray) -> np.ndarray:
        pts = np.column_stack((x_arr, y_vals))
        return tree0.query(pts)[0] - tree1.query(pts)[0]

    f_lo = eval_phi(lo)
    f_hi = eval_phi(hi)
    bad = (f_lo * f_hi) > 0
    if np.any(bad):
        lo = np.where(bad, lo - 0.6 * pitch, lo)
        hi = np.where(bad, hi + 0.6 * pitch, hi)
        f_lo = eval_phi(lo)

    for _ in range(22):
        mid = 0.5 * (lo + hi)
        f_mid = eval_phi(mid)
        go_right = (f_lo * f_mid) > 0
        lo = np.where(go_right, mid, lo)
        f_lo = np.where(go_right, f_mid, f_lo)
        hi = np.where(go_right, hi, mid)

    x_right = 0.5 * (lo + hi)
    return y_vals, x_right - 0.5 * pitch


def _stage1_medial_spline(
    blade: dict,
    y_inlet: float,
    y_outlet: float,
    *,
    lead_fraction: float = 0.50,
    max_inlet_lead_mm: float | None = None,
    inlet_extension_type: str = "bspline",
    n_interior_knots: int = 12,
    smoothing_weight: float = 0.03,
    n_eval: int = 160,
    contour0: np.ndarray,
    tree0: cKDTree,
    tree1: cKDTree,
) -> dict:
    """Shared Stage-1 clamped cubic B-spline fit with exact endpoint slopes and G2 zero endpoint curvature."""
    y_max, y_min = float(contour0[:, 1].max()), float(contour0[:, 1].min())
    chord = y_max - y_min

    avail_in = max(y_inlet - y_max, 0.0)
    if inlet_extension_type == "bspline" and abs(float(blade["metal_angle_in"])) > 5.0 and avail_in < 0.5 * chord:
        lead_in = 0.0
    else:
        lead_in = min(lead_fraction * chord, 0.55 * avail_in)
        if max_inlet_lead_mm is not None:
            lead_in = min(lead_in, max(0.0, float(max_inlet_lead_mm)))
    y_top = y_max + lead_in
    y_bot = y_min
    span_y = y_top - y_bot

    beta_in = float(np.deg2rad(blade["metal_angle_in"]))
    beta_out = float(np.deg2rad(blade["metal_angle_out"]))
    slope_in = -np.tan(beta_in)
    slope_out = -np.tan(beta_out)

    k = 3
    interior = np.linspace(0.0, 1.0, n_interior_knots + 2)[1:-1]
    knots = np.concatenate(([0.0] * (k + 1), interior, [1.0] * (k + 1)))
    n_ctrl = len(knots) - k - 1
    if n_ctrl < 6:
        raise ValueError("n_interior_knots must be at least 2 to satisfy G2 endpoint constraints.")
    greville = np.array([np.mean(knots[i + 1 : i + k + 1]) for i in range(n_ctrl)])
    cy = y_top - span_y * greville
    u_eval = np.linspace(0.0, 1.0, n_eval)

    B, B1, B2 = _build_nurbspy_basis(knots, k, u_eval)
    y_vals, x_med = _sample_euclidean_medial_axis(
        blade, y_top, y_bot, n_y=n_eval, contour0=contour0, tree0=tree0, tree1=tree1
    )

    # Trailing-edge ray blend suppresses Voronoi tip jog at the TE
    y_blend = y_min + 0.14 * chord
    idx_b = int(np.argmin(np.abs(y_vals - y_blend)))
    x_ray = x_med[idx_b] + slope_out * (y_vals - y_vals[idx_b])
    t_blend = np.clip((y_blend - y_vals) / max(y_blend - y_bot, 1e-6), 0.0, 1.0)
    w_ray = t_blend * t_blend * (3.0 - 2.0 * t_blend)
    x_target = (1.0 - w_ray) * x_med + w_ray * x_ray

    # Clamped KKT fit: exact inlet/outlet tangents + zero curvature at both joins (G2)
    h_start = (knots[k + 1] - knots[1]) / k
    h_end = (knots[-2] - knots[-k - 2]) / k
    dc_start = slope_in * (-span_y) * h_start
    dc_end = slope_out * (-span_y) * h_end
    d2_start_row = B2[0]
    d2_end_row = B2[-1]

    A_eq = np.zeros((4, n_ctrl), dtype=float)
    A_eq[0, 0], A_eq[0, 1] = -1.0, 1.0
    A_eq[1] = d2_start_row
    A_eq[2, -2], A_eq[2, -1] = -1.0, 1.0
    A_eq[3] = d2_end_row
    b_eq = np.array([dc_start, 0.0, dc_end, 0.0], dtype=float)

    R = (B2.T @ B2) / n_eval / (span_y ** 2)
    H = (B.T @ B) / n_eval + smoothing_weight * R
    g = (B.T @ x_target) / n_eval
    kkt = np.block([[H, A_eq.T], [A_eq, np.zeros((4, 4))]])
    cx0 = np.linalg.solve(kkt, np.concatenate([g, b_eq]))[:n_ctrl]

    return {
        "spline": BSpline(knots, np.column_stack((cx0, cy)), k),
        "knots": knots,
        "k": k,
        "n_ctrl": n_ctrl,
        "cx0": cx0,
        "cy": cy,
        "y_eval": y_vals,
        "B": B,
        "B1": B1,
        "B2": B2,
        "dc_start": dc_start,
        "dc_end": dc_end,
        "d2_start_row": d2_start_row,
        "d2_end_row": d2_end_row,
        "y_top": y_top,
        "y_bot": y_bot,
        "span_y": span_y,
        "y_inlet": y_inlet,
        "y_outlet": y_outlet,
        "chord": chord,
        "beta_in": beta_in,
        "beta_out": beta_out,
        "slope_in": slope_in,
        "slope_out": slope_out,
    }


def _reparam_matrix(st: dict) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Build linear map ``cx = M @ z + cx_offset`` enforcing exact slopes and ``c''(0) = c''(1) = 0``."""
    n_ctrl = st["n_ctrl"]
    free_idx = [0, *range(3, n_ctrl - 3), n_ctrl - 1]
    d2_start = st["d2_start_row"][:3]
    d2_end = st["d2_end_row"][n_ctrl - 3 :]
    M = np.zeros((n_ctrl, len(free_idx)), dtype=float)
    cx_offset = np.zeros(n_ctrl, dtype=float)
    for col, idx in enumerate(free_idx):
        M[idx, col] = 1.0
    M[1, 0], cx_offset[1] = 1.0, st["dc_start"]
    M[2, 0] = -(d2_start[0] + d2_start[1]) / d2_start[2]
    cx_offset[2] = -(d2_start[1] * st["dc_start"]) / d2_start[2]
    M[-2, -1], cx_offset[-2] = 1.0, -st["dc_end"]
    M[-3, -1] = -(d2_end[1] + d2_end[2]) / d2_end[0]
    cx_offset[-3] = (d2_end[1] * st["dc_end"]) / d2_end[0]
    return free_idx, M, cx_offset


def _make_smoothness_term(
    st: dict,
    B1M: np.ndarray,
    x1_offset: np.ndarray,
    B2M: np.ndarray,
    x2_offset: np.ndarray,
    ref_len: float,
    *,
    bending_weight: float = 0.02,
    turn_in_weight: float = 25.0,
    turn_out_weight: float = 8.0,
    monotone_weight: float = 0.15,
):
    """Return ``val_and_grad(z)`` combining bending energy, angle-envelope, and monotone-turning regularization."""
    span_y = st["span_y"]
    chord = st["chord"]
    n_eval = len(st["y_eval"])
    beta_in, beta_out = st["beta_in"], st["beta_out"]
    phi_lo, phi_hi = min(beta_in, beta_out), max(beta_in, beta_out)
    pos_turn = beta_out >= beta_in
    sign_turn = 1.0 if pos_turn else -1.0
    has_turn = abs(beta_out - beta_in) > np.deg2rad(5.0)

    sc_b = bending_weight * ref_len * (chord * chord) / n_eval
    sc_in = turn_in_weight * ref_len / n_eval
    sc_out = turn_out_weight * ref_len / n_eval
    sc_m = monotone_weight * ref_len * (chord * chord) / n_eval

    def reg_val_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        dx_dy = (B1M @ z + x1_offset) / (-span_y)
        d2x_dy2 = (B2M @ z + x2_offset) / (span_y ** 2)
        inv_d = 1.0 / (1.0 + dx_dy * dx_dy)
        inv_d52 = inv_d ** 2.5

        val = sc_b * float(np.sum((d2x_dy2 * d2x_dy2) * inv_d52))
        df1 = sc_b * (-5.0 * (d2x_dy2 * d2x_dy2) * dx_dy * inv_d52 * inv_d)
        df2 = sc_b * (2.0 * d2x_dy2 * inv_d52)

        # Penalize counter-steering past beta_in and excessive over-turning past beta_out
        phi = np.arctan(-dx_dy)
        if pos_turn:
            ex_in = np.maximum(0.0, phi_lo - phi)
            ex_out = np.maximum(0.0, phi - phi_hi)
            val += sc_in * float(np.sum(ex_in * ex_in)) + sc_out * float(np.sum(ex_out * ex_out))
            df1 += (2.0 * sc_in * ex_in - 2.0 * sc_out * ex_out) * inv_d
        else:
            ex_in = np.maximum(0.0, phi - phi_hi)
            ex_out = np.maximum(0.0, phi_lo - phi)
            val += sc_in * float(np.sum(ex_in * ex_in)) + sc_out * float(np.sum(ex_out * ex_out))
            df1 += (-2.0 * sc_in * ex_in + 2.0 * sc_out * ex_out) * inv_d

        # Penalize reverse bending (S-ripples) more strongly than monotonic turning with the blade
        if has_turn and monotone_weight > 0.0:
            rev = np.maximum(0.0, -sign_turn * d2x_dy2)
            val += sc_m * float(np.sum((rev * rev) * inv_d52))
            df1 += sc_m * (-5.0 * (rev * rev) * dx_dy * inv_d52 * inv_d)
            df2 += sc_m * (-2.0 * sign_turn * rev * inv_d52)

        grad_z = (B1M.T @ (df1 / (-span_y))) + (B2M.T @ (df2 / (span_y ** 2)))
        return val, grad_z

    return reg_val_and_grad


def _optimize_corridor_2d(
    st: dict,
    c0_sub: np.ndarray,
    pitch: float,
    *,
    bending_weight: float = 0.02,
    maxiter_pass1: int = 15,
    maxiter_pass2: int = 15,
) -> BSpline:
    """Stage-2 analytical-gradient 2D curvature-optimized corridor polish."""
    knots, k, n_ctrl = st["knots"], st["k"], st["n_ctrl"]
    B, B1, B2 = st["B"], st["B1"], st["B2"]
    y_eval, cy = st["y_eval"], st["cy"]
    y_top, y_bot, span_y = st["y_top"], st["y_bot"], st["span_y"]
    y_inlet, y_outlet, chord = st["y_inlet"], st["y_outlet"], st["chord"]
    slope_in, slope_out = st["slope_in"], st["slope_out"]

    out_reach = min(0.65 * chord, max(y_bot - y_outlet, 1e-4))
    y_out_ext = y_bot - np.linspace(0.03, 1.0, 14) * out_reach
    dx_out_ext = slope_out * (y_out_ext - y_bot)

    in_reach = min(0.40 * chord, max(y_inlet - y_top, 1e-4))
    y_in_ext = y_top + np.linspace(0.05, 1.0, 8) * in_reach
    dx_in_ext = slope_in * (y_in_ext - y_top)

    y_all = np.concatenate((y_eval, y_out_ext, y_in_ext))
    B_out = np.zeros((len(y_out_ext), n_ctrl), dtype=float)
    B_out[:, -1] = 1.0
    B_in = np.zeros((len(y_in_ext), n_ctrl), dtype=float)
    B_in[:, 0] = 1.0
    B_all = np.vstack((B, B_out, B_in))
    b_all_offset = np.concatenate((
        np.full(len(y_eval), 0.5 * pitch),
        0.5 * pitch + dx_out_ext,
        0.5 * pitch + dx_in_ext,
    ))

    free_idx, M, cx_offset = _reparam_matrix(st)
    BM_all = B_all @ M
    x_all_offset = B_all @ cx_offset + b_all_offset
    B1M, x1_offset = B1 @ M, B1 @ cx_offset
    B2M, x2_offset = B2 @ M, B2 @ cx_offset

    c1_sub = c0_sub + np.array([pitch, 0.0])
    half_gap = 0.5 * float(np.min(cKDTree(c1_sub).query(c0_sub)[0]))
    dy0_sq = (y_all[:, None] - c0_sub[None, :, 1]) ** 2
    dy1_sq = (y_all[:, None] - c1_sub[None, :, 1]) ** 2
    c0_x, c1_x = c0_sub[:, 0], c1_sub[:, 0]

    x0_min_e, x0_max_e = _blade_x_bounds_at_y(c0_sub, y_eval)
    x1_min_e = x0_min_e + pitch
    has_blade_y = np.isfinite(x0_max_e)

    n_eval, n_all, n_c = len(y_eval), len(y_all), len(c0_sub)
    rows, cols = np.arange(n_all), np.arange(n_c)
    reg_vg = _make_smoothness_term(st, B1M, x1_offset, B2M, x2_offset, half_gap, bending_weight=bending_weight)

    def make_vg(tau_val: float):
        def val_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            x_all = BM_all @ z + x_all_offset
            dx0 = x_all[:, None] - c0_x[None, :]
            dx1 = x_all[:, None] - c1_x[None, :]
            d0_mat = np.sqrt(dx0 * dx0 + dy0_sq + 1e-24)
            d1_mat = np.sqrt(dx1 * dx1 + dy1_sq + 1e-24)

            i0, i1 = np.argmin(d0_mat, axis=1), np.argmin(d1_mat, axis=1)
            d0, d1 = d0_mat[rows, i0], d1_mat[rows, i1]

            pen0 = np.zeros(n_all, dtype=bool)
            pen1 = np.zeros(n_all, dtype=bool)
            pen0[:n_eval] = has_blade_y & (x_all[:n_eval] <= x0_max_e)
            pen1[:n_eval] = has_blade_y & (x_all[:n_eval] >= x1_min_e)
            s0, s1 = np.where(pen0, -1.0, 1.0), np.where(pen1, -1.0, 1.0)
            d0_eff = np.where(pen0, -d0 - 0.5, d0)
            d1_eff = np.where(pen1, -d1 - 0.5, d1)
            dd0_dx = s0 * dx0[rows, i0] / d0
            dd1_dx = s1 * dx1[rows, i1] / d1

            j0, j1 = np.argmin(d0_mat, axis=0), np.argmin(d1_mat, axis=0)
            d0r, d1r = d0_mat[j0, cols], d1_mat[j1, cols]
            dd0r_dx, dd1r_dx = dx0[j0, cols] / d0r, dx1[j1, cols] / d1r

            all_d = np.concatenate((d0_eff, d1_eff, d0r, d1r))
            d_min_hard = float(np.min(all_d))
            exps = np.exp(-(all_d - d_min_hard) / tau_val)
            sum_e = float(np.sum(exps))
            smin = d_min_hard - tau_val * np.log(sum_e / len(all_d))
            w = exps / sum_e

            grad_x = w[:n_all] * dd0_dx + w[n_all : 2 * n_all] * dd1_dx
            np.add.at(grad_x, j0, w[2 * n_all : 2 * n_all + n_c] * dd0r_dx)
            np.add.at(grad_x, j1, w[2 * n_all + n_c :] * dd1r_dx)
            grad_z = -(BM_all.T @ grad_x)

            reg_val, reg_grad = reg_vg(z)
            return float(-smin + reg_val), grad_z + reg_grad

        return val_and_grad

    z0 = st["cx0"][free_idx].copy()
    tau1 = max(0.08 * half_gap, 0.15)
    tau2 = max(0.45 * tau1, 0.08)

    fn1 = make_vg(tau1)
    f0, _ = fn1(z0)
    res1 = minimize(fn1, z0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter_pass1, "ftol": 1e-6, "gtol": 1e-4})
    z_mid = res1.x if res1.fun < f0 else z0

    fn2 = make_vg(tau2)
    f_mid, _ = fn2(z_mid)
    res2 = minimize(fn2, z_mid, method="L-BFGS-B", jac=True, options={"maxiter": maxiter_pass2, "ftol": 1e-6, "gtol": 1e-4})
    z_best = res2.x if res2.fun < f_mid else z_mid

    cx_opt = M @ z_best + cx_offset
    return BSpline(knots, np.column_stack((cx_opt, cy)), k)


def _optimize_corridor_3d(
    st: dict,
    warm_spline: BSpline,
    c0_sub: np.ndarray,
    pitch: float,
    scales: tuple[float, ...],
    *,
    bending_weight: float = 0.02,
    maxiter_pass1: int = 35,
    maxiter_pass2: int = 35,
) -> BSpline:
    """Span-aware joint corridor polish across hub/midspan/shroud conformal scales."""
    knots, k, n_ctrl = st["knots"], st["k"], st["n_ctrl"]
    B, B1, B2 = st["B"], st["B1"], st["B2"]
    y_eval, cy = st["y_eval"], st["cy"]
    y_top, y_bot, span_y = st["y_top"], st["y_bot"], st["span_y"]
    y_inlet, y_outlet, chord = st["y_inlet"], st["y_outlet"], st["chord"]
    slope_in, slope_out = st["slope_in"], st["slope_out"]
    n_eval = len(y_eval)

    out_reach = min(0.65 * chord, max(y_bot - y_outlet, 1e-4))
    y_out_ext = y_bot - np.linspace(0.03, 1.0, 14) * out_reach
    dx_out_ext = slope_out * (y_out_ext - y_bot)
    in_reach = min(0.40 * chord, max(y_inlet - y_top, 1e-4))
    y_in_ext = y_top + np.linspace(0.05, 1.0, 8) * in_reach
    dx_in_ext = slope_in * (y_in_ext - y_top)

    y_all = np.concatenate((y_eval, y_out_ext, y_in_ext))
    B_out = np.zeros((len(y_out_ext), n_ctrl), dtype=float)
    B_out[:, -1] = 1.0
    B_in = np.zeros((len(y_in_ext), n_ctrl), dtype=float)
    B_in[:, 0] = 1.0
    B_all = np.vstack((B, B_out, B_in))
    dx_ext_off = np.concatenate((np.zeros(n_eval), dx_out_ext, dx_in_ext))

    free_idx, M, cx_offset = _reparam_matrix(st)
    BM_ref = B_all @ M
    x_ref_off = B_all @ cx_offset + dx_ext_off
    B1M, x1_offset = B1 @ M, B1 @ cx_offset
    B2M, x2_offset = B2 @ M, B2 @ cx_offset

    span_data = []
    min_half_gap = np.inf
    for sc in scales:
        c0_s = c0_sub * sc
        c1_s = c0_s + np.array([pitch, 0.0])
        y_all_s = y_all * sc
        hg_s = 0.5 * float(np.min(cKDTree(c1_s).query(c0_s)[0]))
        min_half_gap = min(min_half_gap, hg_s)
        span_data.append({
            "scale": sc,
            "y_all_s": y_all_s,
            "c0_x": c0_s[:, 0],
            "c1_x": c1_s[:, 0],
            "path0": MplPath(c0_s),
            "path1": MplPath(c1_s),
            "dy0_sq": (y_all_s[:, None] - c0_s[None, :, 1]) ** 2,
            "dy1_sq": (y_all_s[:, None] - c1_s[None, :, 1]) ** 2,
        })

    n_all, n_c = len(y_all), len(c0_sub)
    rows, cols = np.arange(n_all), np.arange(n_c)
    reg_vg = _make_smoothness_term(st, B1M, x1_offset, B2M, x2_offset, min_half_gap, bending_weight=bending_weight)

    def make_vg(tau_val: float):
        def val_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            x_ref = BM_ref @ z + x_ref_off
            all_ds, span_grads = [], []
            for sd in span_data:
                sc = sd["scale"]
                x_r = sc * x_ref + 0.5 * pitch
                pts_r = np.column_stack((x_r, sd["y_all_s"]))
                dx0 = x_r[:, None] - sd["c0_x"][None, :]
                dx1 = x_r[:, None] - sd["c1_x"][None, :]
                d0_mat = np.sqrt(dx0 * dx0 + sd["dy0_sq"] + 1e-24)
                d1_mat = np.sqrt(dx1 * dx1 + sd["dy1_sq"] + 1e-24)

                i0, i1 = np.argmin(d0_mat, axis=1), np.argmin(d1_mat, axis=1)
                d0, d1 = d0_mat[rows, i0], d1_mat[rows, i1]
                s0 = np.where(sd["path0"].contains_points(pts_r), -1.0, 1.0)
                s1 = np.where(sd["path1"].contains_points(pts_r), -1.0, 1.0)
                dd0 = sc * s0 * dx0[rows, i0] / d0
                dd1 = sc * s1 * dx1[rows, i1] / d1

                j0, j1 = np.argmin(d0_mat, axis=0), np.argmin(d1_mat, axis=0)
                d0r, d1r = d0_mat[j0, cols], d1_mat[j1, cols]
                dd0r = sc * dx0[j0, cols] / d0r
                dd1r = sc * dx1[j1, cols] / d1r

                all_ds.append(np.concatenate((s0 * d0, s1 * d1, d0r, d1r)))
                span_grads.append((dd0, dd1, j0, dd0r, j1, dd1r))

            all_d = np.concatenate(all_ds)
            d_min_h = float(np.min(all_d))
            exps = np.exp(-(all_d - d_min_h) / tau_val)
            sum_e = float(np.sum(exps))
            smin = d_min_h - tau_val * np.log(sum_e / len(all_d))
            w = exps / sum_e

            grad_x_ref = np.zeros(n_all, dtype=float)
            chunk = 2 * n_all + 2 * n_c
            for idx_s, (dd0, dd1, j0, dd0r, j1, dd1r) in enumerate(span_grads):
                ws = w[idx_s * chunk : (idx_s + 1) * chunk]
                grad_x_ref += ws[:n_all] * dd0 + ws[n_all : 2 * n_all] * dd1
                np.add.at(grad_x_ref, j0, ws[2 * n_all : 2 * n_all + n_c] * dd0r)
                np.add.at(grad_x_ref, j1, ws[2 * n_all + n_c :] * dd1r)
            grad_z = -(BM_ref.T @ grad_x_ref)

            reg_val, reg_grad = reg_vg(z)
            return float(-smin + reg_val), grad_z + reg_grad

        return val_and_grad

    z0 = warm_spline.c[free_idx, 0].copy()
    tau1 = max(0.10 * min_half_gap, 0.15)
    tau2 = max(0.35 * tau1, 0.05)
    res1 = minimize(make_vg(tau1), z0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter_pass1, "ftol": 1e-9})
    res2 = minimize(make_vg(tau2), res1.x, method="L-BFGS-B", jac=True, options={"maxiter": maxiter_pass2, "ftol": 1e-9})
    cx_opt = M @ res2.x + cx_offset
    return BSpline(knots, np.column_stack((cx_opt, cy)), k)


CONTAINMENT_CLEARANCE_MM = 1.0
CONTAINMENT_TARGET_MM = 2.0
CONTAINMENT_SMOOTHING = 1.0
CONTAINMENT_SLOPE_LIMIT = 4.0


def _scale_set(section_scales):
    """Distinct conformal section scales; a single unit scale for planar passages."""
    if not section_scales:
        return (1.0,)
    return tuple(sorted({round(float(s), 9) for s in section_scales}))


def _reference_quality(spline, raw_contour, pitch, scales):
    """Worst containment and Euclidean clearance (mm) of the blade over all section scales.

    Containment is positive when every solid point lies strictly between both periodic
    boundaries. Clearance is the smallest Euclidean distance from the solid to either boundary.
    A section of scale s is the mid-span blade and reference multiplied by s, with the pitch
    unchanged, so each quantity is evaluated in mid-span units and multiplied by s.
    """
    from . import passage_2d as planar

    reference = spline(np.linspace(0.0, 1.0, 800))
    reference = reference[np.argsort(reference[:, 1])]
    solid = np.vstack((raw_contour, planar.resample_curve(raw_contour, 600)))
    containment, clearance = np.inf, np.inf
    for scale in scales:
        half = pitch / (2.0 * scale)
        centre = np.interp(solid[:, 1], reference[:, 1], reference[:, 0])
        containment = min(containment, scale * float(np.min(half - np.abs(solid[:, 0] - centre))))
        gap = min(
            float(planar.point_segment_distances(solid, reference + offset)[0].min())
            for offset in (np.array([-half, 0.0]), np.array([half, 0.0]))
        )
        clearance = min(clearance, scale * gap)
    return containment, clearance


def _containment_band(raw_contour, heights, half, margin):
    """Horizontal band (lo, hi) keeping the reference clear of the blade at each height.

    ``margin`` is the required horizontal clearance at each of ``heights``. Outside the blade's
    height range the band is unbounded. The blade extent is also taken at the contour vertex
    heights, where it is exact, not only on the sampled heights.
    """
    order = np.argsort(heights)
    vertex_heights = np.unique(raw_contour[:, 1])
    grid = np.unique(np.concatenate((
        vertex_heights, 0.5 * (vertex_heights[1:] + vertex_heights[:-1]), heights,
    )))
    x_min, x_max = _blade_x_bounds_at_y(raw_contour, grid)
    inside = np.isfinite(x_min) & np.isfinite(x_max)
    clearance = np.interp(grid, heights[order], margin[order])
    lo_grid = x_max - half + clearance
    hi_grid = x_min + half - clearance
    lo = np.interp(heights, grid[inside], lo_grid[inside], left=-np.inf, right=-np.inf)
    hi = np.interp(heights, grid[inside], hi_grid[inside], left=np.inf, right=np.inf)
    return lo, hi


def _project_reference(st, target, lo, hi):
    """Closest x(u) to ``target`` that keeps ``lo <= x(y) <= hi`` at the sampled heights.

    Minimizes the stage-1 least-squares objective subject to the stage-1 end constraints (exact
    end tangents, zero end curvature) as equalities and the band as inequalities (SLSQP). The
    band edges have sharp features at the blade's leading and trailing edges that a clipped
    least-squares refit cannot follow, so the band is enforced inside the optimization.
    """
    from scipy.optimize import minimize

    B, B2 = st["B"], st["B2"]
    n_eval, n_ctrl = B.shape
    equality = np.zeros((4, n_ctrl))
    equality[0, 0], equality[0, 1] = -1.0, 1.0
    equality[1] = st["d2_start_row"]
    equality[2, -2], equality[2, -1] = -1.0, 1.0
    equality[3] = st["d2_end_row"]
    rhs = np.array([st["dc_start"], 0.0, st["dc_end"], 0.0])
    H = (B.T @ B) / n_eval + CONTAINMENT_SMOOTHING * (B2.T @ B2) / n_eval / st["span_y"] ** 2
    g = (B.T @ target) / n_eval

    kkt = np.block([[H, equality.T], [equality, np.zeros((4, 4))]])
    x0 = np.linalg.solve(kkt, np.concatenate([g, rhs]))[:n_ctrl]

    lower, upper = np.isfinite(lo), np.isfinite(hi)
    jac = np.vstack((B[lower], -B[upper]))

    def clearance_of(x):
        values = B @ x
        return np.concatenate((values[lower] - lo[lower], hi[upper] - values[upper]))

    result = minimize(
        lambda x: float(x @ H @ x - 2.0 * g @ x),
        x0,
        jac=lambda x: 2.0 * (H @ x - g),
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": lambda x: equality @ x - rhs, "jac": lambda x: equality},
            {"type": "ineq", "fun": clearance_of, "jac": lambda x: jac},
        ],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return result.x


def _contained_reference(st, spline, raw_contour, pitch, section_scales):
    """Return the curvature reference, or a contained candidate with more clearance when needed.

    The curvature reference is kept unchanged whenever it contains every solid point with at
    least CONTAINMENT_CLEARANCE_MM to each boundary. Otherwise the closest reference that stays
    inside a feasible band is projected for each clearance target of CONTAINMENT_TARGET_MM
    then CONTAINMENT_CLEARANCE_MM, and the contained candidate with the largest clearance is
    returned. Bands use the local boundary slope, so the clearance is measured perpendicular to
    the boundary.
    """
    scales = _scale_set(section_scales)
    s_max = max(scales)
    span_scales = np.linspace(scales[0], scales[-1], 5) if len(scales) > 1 else scales
    containment, clearance = _reference_quality(spline, raw_contour, pitch, span_scales)
    if containment > 0 and clearance >= CONTAINMENT_CLEARANCE_MM:
        return spline
    half = pitch / (2.0 * s_max)
    slope = (st["B1"] @ spline.c[:, 0]) / (st["B1"] @ st["cy"])
    slanted = np.minimum(np.sqrt(1.0 + slope ** 2), CONTAINMENT_SLOPE_LIMIT)
    best, best_clearance = (spline, clearance) if containment > 0 else (None, -np.inf)
    for target, factor in ((CONTAINMENT_TARGET_MM, slanted),
                           (CONTAINMENT_CLEARANCE_MM, slanted),
                           (CONTAINMENT_CLEARANCE_MM, np.ones_like(slanted))):
        lo, hi = _containment_band(raw_contour, st["y_eval"], half,
                                   target / s_max * factor)
        if np.any(lo > hi):
            continue
        cx = _project_reference(st, st["B"] @ spline.c[:, 0], lo, hi)
        candidate = BSpline(st["knots"], np.column_stack((cx, st["cy"])), st["k"])
        candidate_containment, candidate_clearance = _reference_quality(
            candidate, raw_contour, pitch, span_scales)
        if candidate_containment > 0 and candidate_clearance > best_clearance:
            best, best_clearance = candidate, candidate_clearance
    if best is None:
        raise ValueError(
            "No periodic passage contains the blade: at some span height the blade is wider "
            "than the pitch, or the boundaries cannot be placed clear of it. Reduce the "
            "control-point displacements or the blade count."
        )
    if best_clearance < CONTAINMENT_CLEARANCE_MM:
        print(
            f"Warning: periodic containment reached {best_clearance:.3f} mm clearance, below the "
            f"{CONTAINMENT_CLEARANCE_MM:.1f} mm target. The blade is contained but close to a "
            "periodic boundary."
        )
    return best


def build_curvilinear_flow_domain(
    blade: dict,
    *,
    inlet_chords: float,
    outlet_chords: float,
    smooth: dict | None = None,
    periodic_method: str = "curvature",
    section_scales: tuple[float, ...] | None = None,
    max_inlet_lead_mm: float | None = None,
    lead_fraction: float = 0.50,
    n_interior_knots: int = 12,
) -> dict:
    """Build a curvilinear periodic flow domain for any stator or rotor blade.

    Parameters
    ----------
    blade : dict
        Blade dictionary containing ``blade_curve``, ``trailing_edge``, ``pitch``,
        ``metal_angle_in``, and ``metal_angle_out``.
    inlet_chords, outlet_chords : float
        Upstream/downstream cap extents as multiples of blade axial chord.
    smooth : dict, optional
        Validated flow-domain extension & sampling settings (``DEFAULTS`` in ``passage_2d``).
    periodic_method : {"curvature", "euclidean", "containment"}, default "curvature"
        ``"euclidean"`` fits a closed-form Euclidean medial B-spline;
        ``"curvature"`` polishes it for maximum wall clearance and minimum curvature
        (automatically span-aware when ``section_scales`` spans multiple scales).
        ``"containment"`` returns the ``"curvature"`` reference unless a blade point
        crosses a periodic boundary or a boundary is closer than
        ``CONTAINMENT_CLEARANCE_MM``; it then projects the reference into the feasible
        band, so the blade stays inside its passage at every span.
    section_scales : tuple of float, optional
        Conformal section scales across span (e.g. hub, midspan, shroud). When
        provided with spread ``> 1e-4`` and ``periodic_method == "curvature"``,
        optimizes clearance jointly across all supplied scales.
    max_inlet_lead_mm : float, optional
        Upper cap on the upstream lead-in of ``blade_reference_spline`` above the LE
        (set to ``0.0`` when a narrow physical shared inlet interface is attached).
    """
    from . import passage_2d as planar

    validate_periodic_method(periodic_method)
    options = planar.validate_flow_domain_settings(smooth or {})
    if not np.isfinite([inlet_chords, outlet_chords, blade["pitch"]]).all() or min(
        inlet_chords, outlet_chords, blade["pitch"]
    ) <= 0:
        raise ValueError("Passage extents and pitch must be finite and positive.")

    planar.metal_direction(blade["metal_angle_in"])
    planar.metal_direction(blade["metal_angle_out"])

    raw_contour = planar.blade_contour(blade)
    contour0 = planar.resample_curve(raw_contour, 450)
    pitch = float(blade["pitch"])
    y_max, y_min = float(raw_contour[:, 1].max()), float(raw_contour[:, 1].min())
    chord = y_max - y_min
    if not np.isfinite(chord) or chord <= 0:
        raise ValueError("Blade contour must have positive axial chord.")

    y_inlet = y_max + float(inlet_chords) * chord
    y_outlet = y_min - float(outlet_chords) * chord

    tree0 = cKDTree(contour0)
    tree1 = cKDTree(contour0 + np.array([pitch, 0.0]))
    st = _stage1_medial_spline(
        blade,
        y_inlet,
        y_outlet,
        lead_fraction=lead_fraction,
        max_inlet_lead_mm=max_inlet_lead_mm,
        inlet_extension_type=options["inlet_extension_type"],
        n_interior_knots=n_interior_knots,
        smoothing_weight=0.03,
        contour0=contour0,
        tree0=tree0,
        tree1=tree1,
    )

    if periodic_method == "euclidean":
        middle_spline = st["spline"]
    else:
        c0_sub = planar.resample_curve(raw_contour, 300)
        middle_spline = _optimize_corridor_2d(st, c0_sub, pitch)
        if section_scales is not None:
            uniq_scales = tuple(sorted({round(float(s), 6) for s in section_scales}))
            if len(uniq_scales) > 1 and (max(uniq_scales) - min(uniq_scales)) > 1e-4:
                middle_spline = _optimize_corridor_3d(st, middle_spline, c0_sub, pitch, uniq_scales)
        if periodic_method == "containment":
            middle_spline = _contained_reference(st, middle_spline, raw_contour, pitch, section_scales)

    # Normalize knot domain to [0, 1] and assemble exact G1 inlet/outlet extensions
    num_points = int(options["num_points"])
    t0 = float(middle_spline.t[middle_spline.k])
    t1 = float(middle_spline.t[-middle_spline.k - 1])
    norm_t = (middle_spline.t - t0) / (t1 - t0)
    middle_spline = BSpline(norm_t, middle_spline.c.copy(), middle_spline.k)
    middle = middle_spline(np.linspace(0.0, 1.0, num_points))
    if np.any(np.diff(middle[:, 1]) >= 0):
        raise ValueError("Periodic reference spline is not strictly descending in y.")

    d_mid = middle_spline.derivative()
    t_start_mid = d_mid(0.0)
    t_start_mid = t_start_mid / np.linalg.norm(t_start_mid)
    t_end_mid = d_mid(1.0)
    t_end_mid = t_end_mid / np.linalg.norm(t_end_mid)

    upstream = y_inlet - float(middle[0, 1])
    downstream = float(middle[-1, 1]) - y_outlet
    if upstream <= 1e-6 or downstream <= 1e-6:
        raise ValueError("Inlet/outlet caps must lie outside the periodic blade reference spline.")

    axial = np.array([0.0, -1.0])
    inlet_tan_angle = abs(np.degrees(np.arctan2(t_start_mid[0], -t_start_mid[1])))
    in_kind = "straight" if inlet_tan_angle < 1e-3 else options["inlet_extension_type"]
    inlet_point = middle[0] + [-0.5 * upstream * (t_start_mid[0] / (-t_start_mid[1])), upstream]
    inlet, inlet_cp, inlet_spline = planar.extension_curve(
        inlet_point,
        middle[0],
        axial,
        t_start_mid,
        upstream * options["inlet_axial_tangent"],
        upstream * options["inlet_blade_tangent"],
        num_points,
        kind=in_kind,
        side="inlet",
    )

    outlet_point = middle[-1] + [0.5 * downstream * (t_end_mid[0] / (-t_end_mid[1])), -downstream]
    outlet, outlet_cp, outlet_spline = planar.extension_curve(
        middle[-1],
        outlet_point,
        t_end_mid,
        axial,
        downstream * options["outlet_blade_tangent"],
        downstream * options["outlet_axial_tangent"],
        num_points,
        kind=options["outlet_extension_type"],
        side="outlet",
    )

    # Exact endpoint coincidence for OpenCASCADE/Gmsh CAD wire healing
    inlet_spline = BSpline(inlet_spline.t.copy(), inlet_spline.c.copy(), inlet_spline.k)
    inlet_spline.c[-1] = middle_spline.c[0]
    outlet_spline = BSpline(outlet_spline.t.copy(), outlet_spline.c.copy(), outlet_spline.k)
    outlet_spline.c[0] = middle_spline.c[-1]

    inlet = inlet_spline(np.linspace(0.0, 1.0, num_points))
    middle = middle_spline(np.linspace(0.0, 1.0, num_points))
    outlet = outlet_spline(np.linspace(0.0, 1.0, num_points))
    reference = np.vstack((inlet, middle[1:], outlet[1:]))

    domain = planar._domain(reference, pitch) | {
        "blade_reference": middle,
        "blade_reference_spline": middle_spline,
        "inlet_extension": inlet,
        "outlet_extension": outlet,
        "inlet_control_points": inlet_cp,
        "outlet_control_points": outlet_cp,
        "inlet_spline": inlet_spline,
        "outlet_spline": outlet_spline,
        "reference_spline_names": ["inlet_spline", "blade_reference_spline", "outlet_spline"],
        "reference_sample_counts": [num_points, num_points, num_points],
        "periodic_method": periodic_method,
    }
    if not planar.assess_clearance(blade, domain, clearance_samples=300)["contained"]:
        raise ValueError("No periodic passage contains the blade: reduce blade count or exit angle.")
    return domain
