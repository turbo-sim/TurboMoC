"""
turbo_moc.geometry.stator_blade -- stator blade parametrization built on top of a MOC
nozzle wall contour (the suction side).

Ported from opt_framework/test_2/01_geometry_parametrization/1.1_stator_axial.py,
refactored into turbo_moc.design_nozzle()'s "plain args in, flat JSON-safe dict
out" pattern: parametrize_stator_blade(...) takes the nozzle wall contour
(x, y in meters, matching design_nozzle()'s wall_final schema) plus blade
parameters (previously hardcoded module globals in the original script),
and returns a flat dict (all lengths in mm, matching the original script's
working units) -- no solver/UI objects. The geometry helpers below are a
line-for-line port of the original script's module-level functions.

export_blade_step(...) is kept separate/optional since it depends on
cadquery, which the rest of turbo_moc does not otherwise require.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline

from turbo_moc.legacy.geometry.annular import wrap_blade_annular
from turbo_moc.geometry.splines import BSplineTool

__all__ = [
    "parametrize_stator_blade", "parametrize_stator_blade_semi", "parametrize_stator", "STATOR_PARAMETRIZATIONS",
    "apply_control_point_offsets", "apply_control_point_displacements", "apply_geometry_uncertainty",
    "validate_geometry_uncertainty",
    "find_side_intersections",
    "correct_suction_intersections",
    "editable_control_points", "edit_blade_geometry", "blade_self_intersects",
    "export_blade_step", "export_flared_blade_step", "export_annular_blade_step",
    "move_control_point_along_normal",
]


# --------------------------------------------------------------------------
# Geometry helpers (ported verbatim from 1.1_stator_axial.py)
# --------------------------------------------------------------------------

def _halfcircle_4cp(p_start, p_end, type="leading_edge", slope_end=None, num_plot_points=50):
    x0, y0 = p_start
    x3, y3 = p_end

    if type == "leading_edge":
        radius = abs(x3 - x0) / 2
        x1, y1 = x0, y0 + radius
        y2 = y1
        if slope_end is not None:
            x2 = x3 + slope_end * (y1 - y0)
        else:
            x2 = x3
    else:
        radius = abs(y3 - y0) / 2
        x1, y1 = x0 + radius, y0
        x2, y2 = x1, y3

    control_pts = [(x0, y0, 0), (x1, y1, 0), (x2, y2, 0), (x3, y3, 0)]

    t = np.linspace(0, 1, num_plot_points)
    x_curve = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t ** 2 * x2 + t ** 3 * x3
    y_curve = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3 * y3

    return control_pts, x_curve, y_curve


def _create_trailing_edge_points(last_original, last_mirrored, trailing_edge_radius, num_points=50):
    mx, my, mz = last_mirrored[0], last_mirrored[1], last_mirrored[2]

    center_x = mx
    center_y = my - trailing_edge_radius
    center_z = mz

    angle_start = np.pi / 2
    angle_end = -np.pi / 2

    t = np.linspace(angle_start, angle_end, num_points + 1)
    x = center_x + trailing_edge_radius * np.cos(t)
    y = center_y + trailing_edge_radius * np.sin(t)
    z = np.full_like(x, center_z)

    return x, y, z


def _rotate_points(x, y, angle_deg, clockwise=True):
    theta = np.radians(angle_deg)
    if clockwise:
        theta = -theta
    return (
        x * np.cos(theta) - y * np.sin(theta),
        x * np.sin(theta) + y * np.cos(theta),
    )


def _translate_points(x, y, dx=0, dy=0):
    x = np.asarray(x)
    y = np.asarray(y)
    return x + dx, y + dy


def _create_straight_line(p1, p2, N=50):
    p1, p2 = np.array(p1), np.array(p2)
    t = np.linspace(0, 1, N).reshape(-1, 1)
    pts = p1 + t * (p2 - p1)
    return pts[:, 0], pts[:, 1]


def _get_arc_coordinates(p_start, p_end, num_points=10, clockwise=True):
    x1, y1 = float(p_start[0]), float(p_start[1])
    x2, y2 = float(p_end[0]), float(p_end[1])

    dx = x2 - x1
    dy = y2 - y1
    if dy <= 0:
        raise ValueError("End point y must be > start point y for start to be at the bottom.")

    radius = (dx ** 2 + dy ** 2) / (2 * dy)
    center_x = x1
    center_y = y1 + radius

    start_angle = 1.5 * np.pi
    end_angle_raw = np.arctan2(y2 - center_y, x2 - center_x)

    if clockwise:
        end_angle = end_angle_raw
        while end_angle > start_angle:
            end_angle -= 2 * np.pi
        if (start_angle - end_angle) > 2 * np.pi:
            end_angle += 2 * np.pi
    else:
        end_angle = end_angle_raw
        while end_angle < start_angle:
            end_angle += 2 * np.pi
        if (end_angle - start_angle) > 2 * np.pi:
            end_angle -= 2 * np.pi

    angles = np.linspace(start_angle, end_angle, num_points)
    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)

    x[0], y[0] = x1, y1
    x[-1], y[-1] = x2, y2

    return x, y


def _get_cubic_spline_points(P0, P3, tangent_start, tangent_end, scale_factor=None, num_points=100):
    P0 = np.array(P0)
    P3 = np.array(P3)
    t_start = np.array(tangent_start, dtype=float)
    t_end = np.array(tangent_end, dtype=float)

    t_start /= np.linalg.norm(t_start)
    t_end /= np.linalg.norm(t_end)

    chord = np.linalg.norm(P3 - P0)

    if scale_factor is None:
        delta = np.abs(P3 - P0)
        scale_start = min(chord / 2, delta[0], delta[1])
        scale_end = min(chord / 10, delta[0], delta[1])
    else:
        scale_start = scale_factor
        scale_end = scale_factor

    P1 = P0 + (t_start * scale_start)
    P2 = P3 - (t_end * scale_end)

    v_start = (P1 - P0) * 3
    v_end = (P3 - P2) * 3

    spline = CubicHermiteSpline(x=[0, 1], y=[P0, P3], dydx=[v_start, v_end])
    t_steps = np.linspace(0, 1, num_points)
    curve_points = spline(t_steps)

    return curve_points[:, 0], curve_points[:, 1]


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def parametrize_stator_blade(
    wall_x,
    wall_y,
    metal_angle_in=0.0,
    metal_angle_out=70.0,
    r_trailing=0.5,
    inlet_opening_ratio=1.8,
    n_cp=30,
    num_baseline_points=500,
    num_curve_points=500,
    mirror=False,
):
    """
    Build a closed stator blade profile from a MOC nozzle wall contour
    (used as the divergent-section suction side), following the approach
    of opt_framework's 1.1_stator_axial.py.

    Parameters
    ----------
    wall_x, wall_y : array_like
        Nozzle wall contour, in METERS, matching design_nozzle()'s
        ``wall_final["x"]``/``["y"]`` (throat at index 0, increasing x
        downstream). Converted to mm internally -- all lengths in the
        returned dict are in mm, matching the original script's units.
    metal_angle_in, metal_angle_out : float
        Camberline metal angles [deg] at the convergent-section inlet and
        at the throat (matching the divergent-section wall angle).
    r_trailing : float
        Trailing-edge circle radius [mm].
    inlet_opening_ratio : float
        pitch / inlet_opening (throat pitch to passage-inlet-opening ratio),
        sets how far upstream the pressure-side Hermite spline reaches.
    n_cp : int
        Number of B-spline control points fitted to the closed contour.
    num_baseline_points, num_curve_points : int
        Resampling / evaluation resolution for the B-spline fit.
    mirror : bool
        Flip the blade's concavity (which side is suction/pressure) by
        reflecting the finished shape across the chordwise (y) axis --
        i.e. negating every "x" (pitchwise) coordinate in the returned
        dict, post-construction. NOT the same as negating metal_angle_out:
        that feeds a turning-angle profile AND a separate frame rotation,
        both driven by metal_angle_out, and negating it does not cancel
        cleanly -- it produces a self-crossing, invalid shape (confirmed
        by direct comparison, not assumed). Reflecting the finished 2D
        points is the only method that's actually been verified to give a
        clean mirror image.

    Returns
    -------
    dict
        Flat, JSON-safe dict: ``suction`` / ``pressure`` (raw sides, mm),
        ``blade_curve`` (closed B-spline-fitted contour, mm),
        ``control_points`` (n_cp x 2, mm), ``trailing_edge`` (mm),
        ``pitch``, ``throat_opening``, ``inlet_opening`` (mm), and the
        input parameters echoed back.
    """
    x_vals = np.array(wall_x, dtype=float) * 1e3
    y_vals = np.array(wall_y, dtype=float) * 1e3

    x_mirrored = x_vals
    y_mirrored = -y_vals

    n_prefix = min(130, len(x_mirrored))
    prefix_x = -x_mirrored[:n_prefix]
    prefix_y = y_mirrored[:n_prefix]

    x_mirrored = np.concatenate((prefix_x[::-1], x_mirrored))
    y_mirrored = np.concatenate((prefix_y[::-1], y_mirrored))

    throat_opening = y_vals[0]
    pitch = (2 * max(y_vals) + 2 * r_trailing) / np.cos(np.deg2rad(metal_angle_out))
    axial_chord_divergent = (np.max(x_vals) - np.min(x_vals)) * np.cos(np.deg2rad(metal_angle_out))
    axial_chord_convergent = 0.5 * axial_chord_divergent
    inlet_opening = pitch / inlet_opening_ratio

    # --- Camberline: integrate a linear metal-angle blend from inlet to throat.
    def beta(x):
        return metal_angle_in + (metal_angle_out - metal_angle_in) * x / axial_chord_convergent

    def camberline_slope(x, y):
        return np.tan(np.deg2rad(beta(x)))

    def target_angle_event(x, y):
        return beta(x) - metal_angle_out

    target_angle_event.terminal = True
    target_angle_event.direction = 1

    sol = solve_ivp(
        camberline_slope,
        [0.0, 1000.0],
        [0.0],
        events=target_angle_event,
        rtol=1e-8,
        atol=1e-8,
    )
    x_raw, y_raw = sol.t, sol.y[0]
    x_convergent = np.linspace(x_raw[0], x_raw[-1], len(x_raw))
    y_convergent = np.interp(x_convergent, x_raw, y_raw)

    x_rot, y_rot = _rotate_points(x_convergent, y_convergent, metal_angle_out)
    x_rot = x_rot - x_rot.max()
    y_rot = y_rot + abs(y_rot.min()) + throat_opening
    # Index of the throat point (wall_x/wall_y's own index 0, the nozzle
    # throat) within suction_x/suction_y -- the convergent-camberline
    # prefix (x_rot/y_rot) comes first, so the throat is the FIRST point
    # of the appended wall segment. Every later transform below (translate/
    # rotate) is a whole-array operation preserving order/length, so this
    # index stays valid all the way to the final returned "suction" arrays.
    idx_throat = len(x_rot)

    # --- Suction side: convergent camberline + divergent nozzle wall.
    x_vals, y_vals = _translate_points(x_vals, y_vals, dx=0, dy=(throat_opening - min(y_vals)))
    suction_x = np.concatenate([x_rot, x_vals])
    suction_y = np.concatenate([y_rot, y_vals])
    trailing_x, trailing_y, _ = _create_trailing_edge_points(
        [suction_x[-1], suction_y[-1], 0],
        [suction_x[-1], suction_y[-1] + 2 * r_trailing, 0],
        r_trailing,
    )

    theta = np.deg2rad(90 - metal_angle_out)
    trailing_x, trailing_y = _translate_points(trailing_x, trailing_y, abs(suction_x[0]) + pitch * np.cos(theta))
    trailing_x, trailing_y = _rotate_points(trailing_x, trailing_y, 90 - metal_angle_out)
    suction_x, suction_y = _translate_points(suction_x, suction_y, abs(suction_x[0]))
    x_mirrored, y_mirrored = _translate_points(x_mirrored, y_mirrored, abs(suction_x[-1] - x_mirrored[-1]))

    suction_x, suction_y = _rotate_points(suction_x, suction_y, 90 - metal_angle_out)
    x_mirrored, y_mirrored = _rotate_points(x_mirrored, y_mirrored, 90 - metal_angle_out)
    divergent_straight_x, divergent_straight_y = _create_straight_line(
        [suction_x[-1], suction_y[-1]], [trailing_x[-1], trailing_y[-1]], N=3
    )
    x_mirrored_trans, y_mirrored_trans = _translate_points(x_mirrored, y_mirrored, pitch)

    # --- Pressure side: mirrored wall (translated by pitch) + Hermite spline
    #     bridging the leading-edge region. Tangent is the normal of the
    #     suction side's start direction.
    dxg, dyg = np.gradient(suction_x), np.gradient(suction_y)
    tx, ty = -dyg[0], dxg[0]
    target_tangent = np.array([tx, ty])

    P0 = [suction_x[0] + pitch - inlet_opening, suction_y[0]]
    P3 = [x_mirrored_trans[0], y_mirrored_trans[0]]
    pressure_x, pressure_y = _get_cubic_spline_points(
        P0=P0, P3=P3, tangent_start=[1, -1], tangent_end=target_tangent
    )

    # --- Leading edge fillet joining suction side start to pressure side start.
    dy_pressure, dx_pressure = np.gradient(pressure_y), np.gradient(pressure_x)
    slope_pressure = dy_pressure / dx_pressure
    p_le_start = (suction_x[0], suction_y[0])
    p_le_end = (pressure_x[0], pressure_y[0])
    _, le_x, le_y = _halfcircle_4cp(
        p_le_start, p_le_end, slope_end=slope_pressure[0], type="leading_edge"
    )

    # Throat of the mirrored wall on the pressure side: upstream of it the pressure side is the subsonic
    # (convergent) construction, downstream it is the MoC wall (index n_prefix of the mirrored wall).
    pressure_throat = (float(x_mirrored_trans[n_prefix]), float(y_mirrored_trans[n_prefix]))
    pressure_x = np.concatenate([le_x, pressure_x, x_mirrored_trans])
    pressure_y = np.concatenate([le_y, pressure_y, y_mirrored_trans])
    suction_x = np.concatenate([suction_x, divergent_straight_x])
    suction_y = np.concatenate([suction_y, divergent_straight_y])

    # --- Assemble closed contour, dedupe (stable, order-preserving).
    full_blade_x = np.concatenate([suction_x[::-1], pressure_x])
    full_blade_y = np.concatenate([suction_y[::-1], pressure_y])
    raw_pts = np.vstack((full_blade_x, full_blade_y)).T
    _, unique_indices = np.unique(raw_pts, axis=0, return_index=True)
    cleaned_pts = raw_pts[np.sort(unique_indices)]

    # --- Fit a fixed-endpoint cubic B-spline through the closed contour.
    spline3 = BSplineTool(degree=3)
    baseline_equi = spline3.reparameterize_equidistant(cleaned_pts, num_points=num_baseline_points)
    control_points, knots = spline3.backward_fixed(baseline_equi, n_cp)
    blade_curve = spline3.forward(control_points, knots, num_points=num_curve_points)

    if mirror:
        suction_x = -suction_x
        pressure_x = -pressure_x
        trailing_x = -trailing_x
        blade_curve = np.column_stack([-blade_curve[:, 0], blade_curve[:, 1]])
        control_points = np.column_stack([-control_points[:, 0], control_points[:, 1]])
        pressure_throat = (-pressure_throat[0], pressure_throat[1])

    return {
        "pressure_throat_point": {"x": pressure_throat[0], "y": pressure_throat[1]},
        "suction": {"x": suction_x.tolist(), "y": suction_y.tolist()},
        "pressure": {"x": pressure_x.tolist(), "y": pressure_y.tolist()},
        "blade_curve": {"x": blade_curve[:, 0].tolist(), "y": blade_curve[:, 1].tolist()},
        "control_points": control_points.tolist(),
        "knots": knots.tolist(),
        "trailing_edge": {"x": trailing_x.tolist(), "y": trailing_y.tolist()},
        "pitch": float(pitch),
        "throat_opening": float(throat_opening),
        "throat_point": {"x": float(suction_x[idx_throat]), "y": float(suction_y[idx_throat])},
        "inlet_opening": float(inlet_opening),
        "axial_chord_convergent": float(axial_chord_convergent),
        "axial_chord_divergent": float(axial_chord_divergent),
        "metal_angle_in": float(metal_angle_in),
        "metal_angle_out": float(metal_angle_out),
        "r_trailing": float(r_trailing),
        "n_cp": int(n_cp),
        "mirror": bool(mirror),
        "units": "mm",
    }


def parametrize_stator_blade_semi(
    wall_x,
    wall_y,
    metal_angle_in=0.0,
    metal_angle_out=70.0,
    r_trailing=0.5,
    inlet_opening_ratio=2.5,
    n_cp=30,
    num_baseline_points=500,
    num_curve_points=500,
    trailing_edge_num_points=15,
    mirror=False,
):
    """
    Build a closed stator blade profile from a MOC nozzle wall contour,
    following opt_framework's stator_parametrization_semi_nozzle.py --
    a lighter-weight alternative to parametrize_stator_blade() that only
    needs the suction-side wall, not a mirrored copy of it:

    - Pressure side: a single circular arc between two points (near the
      leading and trailing edge), not a mirrored-wall-plus-Hermite-spline
      bridge -- so pitch/inlet_opening/the arc's own geometry set the
      passage shape directly, rather than the wall's own divergence.
    - Control points: an endpoint-fixed least-squares B-spline fit
      (BSplineTool.backward_fixed), as in parametrize_stator_blade(), so the
      fitted curve closes exactly on the trailing-edge arc for meshing.

    Same "plain args in, flat JSON-safe dict out" pattern, same units
    convention (wall_x/wall_y in METERS, everything in the returned dict
    in mm) as parametrize_stator_blade() -- see its docstring for the
    parameter meanings shared between the two. inlet_opening_ratio
    defaults to 2.5 here (vs. 1.8 for the mirrored-wall variant) and
    trailing_edge_num_points to 15 (vs. 50), matching the two original
    scripts' own defaults.
    """
    x_vals = np.array(wall_x, dtype=float) * 1e3
    y_vals = np.array(wall_y, dtype=float) * 1e3

    throat_opening = y_vals[0]
    pitch = (max(y_vals) + 2 * r_trailing) / np.cos(np.deg2rad(metal_angle_out))
    axial_chord_divergent = (np.max(x_vals) - np.min(x_vals)) * np.cos(np.deg2rad(metal_angle_out))
    axial_chord_convergent = 0.5 * axial_chord_divergent
    inlet_opening = pitch / inlet_opening_ratio

    # --- Camberline: integrate a linear metal-angle blend from inlet to throat.
    def beta(x):
        return metal_angle_in + (metal_angle_out - metal_angle_in) * x / axial_chord_convergent

    def camberline_slope(x, y):
        return np.tan(np.deg2rad(beta(x)))

    def target_angle_event(x, y):
        return beta(x) - metal_angle_out

    target_angle_event.terminal = True
    target_angle_event.direction = 1

    sol = solve_ivp(
        camberline_slope,
        [0.0, 1000.0],
        [0.0],
        events=target_angle_event,
        rtol=1e-8,
        atol=1e-8,
    )
    x_raw, y_raw = sol.t, sol.y[0]
    x_convergent = np.linspace(x_raw[0], x_raw[-1], len(x_raw))
    y_convergent = np.interp(x_convergent, x_raw, y_raw)

    x_rot, y_rot = _rotate_points(x_convergent, y_convergent, metal_angle_out)
    x_rot = x_rot - x_rot.max()
    y_rot = y_rot + abs(y_rot.min()) + throat_opening
    # See parametrize_stator_blade's matching comment: index of the throat
    # point within suction_x/suction_y, valid all the way to the final
    # returned "suction" arrays (only whole-array transforms follow).
    idx_throat = len(x_rot)

    # --- Suction side: convergent camberline + divergent nozzle wall.
    x_vals, y_vals = _translate_points(x_vals, y_vals, dx=0, dy=(throat_opening - min(y_vals)))
    suction_x = np.concatenate([x_rot, x_vals])
    suction_y = np.concatenate([y_rot, y_vals])
    trailing_x, trailing_y, _ = _create_trailing_edge_points(
        [suction_x[-1], suction_y[-1], 0],
        [suction_x[-1], suction_y[-1] + 2 * r_trailing, 0],
        r_trailing,
        num_points=trailing_edge_num_points,
    )
    trailing_x, trailing_y = _translate_points(trailing_x, trailing_y, abs(suction_x[0]))
    trailing_x, trailing_y = _rotate_points(trailing_x, trailing_y, 90 - metal_angle_out)
    suction_x, suction_y = _translate_points(suction_x, suction_y, abs(suction_x[0]))

    theta = np.deg2rad(90 - metal_angle_out)

    # --- Pressure side: a single circular arc between a point near the
    #     trailing edge and a point near the leading edge (no mirrored
    #     wall involved).
    # Clamp to the trailing-edge x: at steep metal angles pitch*cos(theta) grows and would otherwise push the
    # arc start downstream of the TE, which the control-point fit then overshoots.
    p1 = np.array([
        min(suction_x[-1] - (x_vals[-1] - pitch * np.cos(theta)), suction_x[-1]),
        suction_y[-1] + 2 * r_trailing,
    ])
    p2 = np.array([
        min(suction_x[0] + (pitch - inlet_opening) * np.cos(theta), suction_x[-1]),
        suction_y[0] + (pitch - inlet_opening) * np.sin(theta),
    ])
    pressure_x, pressure_y = _get_arc_coordinates(p1, p2, len(x_rot))
    pressure_x, pressure_y = _rotate_points(pressure_x, pressure_y, 90 - metal_angle_out)
    suction_x, suction_y = _rotate_points(suction_x, suction_y, 90 - metal_angle_out)

    # --- Straight segment bridging the pressure-side arc to the trailing edge.
    straight_x, straight_y = _create_straight_line(
        [pressure_x[0], pressure_y[0]], [trailing_x[0], trailing_y[0]], N=3
    )
    pressure_x = np.concatenate([pressure_x[::-1], straight_x])
    pressure_y = np.concatenate([pressure_y[::-1], straight_y])

    # --- Leading edge fillet joining suction side start to pressure side start.
    dy_pressure, dx_pressure = np.gradient(pressure_y), np.gradient(pressure_x)
    slope_pressure = dy_pressure / dx_pressure
    p_le_start = (suction_x[0], suction_y[0])
    p_le_end = (pressure_x[0], pressure_y[0])
    _, le_x, le_y = _halfcircle_4cp(
        p_le_start, p_le_end, slope_end=slope_pressure[0], type="leading_edge"
    )
    pressure_x = np.concatenate([le_x, pressure_x])
    pressure_y = np.concatenate([le_y, pressure_y])

    # --- Assemble closed contour, dedupe (stable, order-preserving).
    full_blade_x = np.concatenate([suction_x[::-1], pressure_x])
    full_blade_y = np.concatenate([suction_y[::-1], pressure_y])
    raw_pts = np.vstack((full_blade_x, full_blade_y)).T
    _, unique_indices = np.unique(raw_pts, axis=0, return_index=True)
    cleaned_pts = raw_pts[np.sort(unique_indices)]

    # --- Fit an endpoint-fixed cubic B-spline through the contour.
    spline3 = BSplineTool(degree=3)
    baseline_equi = spline3.reparameterize_equidistant(cleaned_pts, num_points=num_baseline_points)
    control_points, knots = spline3.backward_fixed(baseline_equi, n_cp)
    blade_curve = spline3.forward(control_points, knots, num_points=num_curve_points)

    if mirror:
        suction_x = -suction_x
        pressure_x = -pressure_x
        trailing_x = -trailing_x
        blade_curve = np.column_stack([-blade_curve[:, 0], blade_curve[:, 1]])
        control_points = np.column_stack([-control_points[:, 0], control_points[:, 1]])

    return {
        "suction": {"x": suction_x.tolist(), "y": suction_y.tolist()},
        "pressure": {"x": pressure_x.tolist(), "y": pressure_y.tolist()},
        "blade_curve": {"x": blade_curve[:, 0].tolist(), "y": blade_curve[:, 1].tolist()},
        "control_points": control_points.tolist(),
        "knots": knots.tolist(),
        "trailing_edge": {"x": trailing_x.tolist(), "y": trailing_y.tolist()},
        "pitch": float(pitch),
        "throat_opening": float(throat_opening),
        "throat_point": {"x": float(suction_x[idx_throat]), "y": float(suction_y[idx_throat])},
        "inlet_opening": float(inlet_opening),
        "axial_chord_convergent": float(axial_chord_convergent),
        "axial_chord_divergent": float(axial_chord_divergent),
        "metal_angle_in": float(metal_angle_in),
        "metal_angle_out": float(metal_angle_out),
        "r_trailing": float(r_trailing),
        "n_cp": int(n_cp),
        "mirror": bool(mirror),
        "units": "mm",
        "variant": "semi",
    }


def move_control_point_along_normal(blade_data, cp_index, distance, num_curve_points=None):
    """
    Nudge one B-spline control point of a parametrized blade by `distance`
    (mm, positive/negative) along its local normal -- estimated as the
    90-degree rotation of the discrete tangent through its neighboring
    control points -- then re-evaluate the fitted curve from the updated
    control points.

    True click-and-drag isn't practical in a Plotly/Dash app without heavy
    custom clientside JS (Plotly's `editable` config covers shapes/
    annotations, not scatter markers), so this select-a-point-then-nudge
    workflow is the supported editing mode for turbo_moc.legacy.app's Phase 2.

    Moving cp_index 0 or -1 (the fixed leading/trailing anchor points from
    backward_fixed) will break their exact match to the raw suction/
    pressure endpoints -- allowed, but usually not what you want.

    Returns a new blade_data dict (does not mutate the input): only
    "control_points" and "blade_curve" change, everything else (pitch,
    trailing_edge, suction/pressure raw sides, knots, ...) is carried over.
    """
    cps = np.array(blade_data["control_points"], dtype=float)
    knots = np.array(blade_data["knots"], dtype=float)
    n = len(cps)
    if not (0 <= cp_index < n):
        raise ValueError(f"cp_index {cp_index} out of range [0, {n - 1}]")

    i_prev = max(cp_index - 1, 0)
    i_next = min(cp_index + 1, n - 1)
    tangent = cps[i_next] - cps[i_prev]
    tangent_norm = np.linalg.norm(tangent)
    if tangent_norm < 1e-12:
        tangent = np.array([1.0, 0.0])
    else:
        tangent = tangent / tangent_norm
    normal = np.array([-tangent[1], tangent[0]])

    cps_new = cps.copy()
    cps_new[cp_index] = cps_new[cp_index] + distance * normal

    n_curve = num_curve_points or len(blade_data["blade_curve"]["x"])
    spline3 = BSplineTool(degree=3)
    curve_pts = spline3.forward(cps_new, knots, num_points=n_curve)

    new_data = dict(blade_data)
    new_data["control_points"] = cps_new.tolist()
    new_data["blade_curve"] = {"x": curve_pts[:, 0].tolist(), "y": curve_pts[:, 1].tolist()}
    return new_data


def export_blade_step(blade_data, face_path, solid_path=None, extrude_length=1.0):
    """
    Export the closed blade contour (from parametrize_stator_blade) to
    STEP: a 2D face and, optionally, an extruded 3D solid.

    Requires cadquery (not a core turbo_moc dependency -- import kept local so
    the rest of turbo_moc.geometry works without it installed).
    """
    import cadquery as cq

    curve = blade_data["blade_curve"]
    te = blade_data["trailing_edge"]

    curve_pts = [cq.Vector(x, y, 0) for x, y in zip(curve["x"], curve["y"])]
    te_pts = [cq.Vector(x, y, 0) for x, y in zip(te["x"], te["y"])]

    blade_wire = (
        cq.Workplane("XY")
        .moveTo(curve_pts[-1].x, curve_pts[-1].y)
        .polyline(te_pts)
        .spline(curve_pts[:-1])
        .close()
    )
    blade_face = cq.Face.makeFromWires(blade_wire.val())
    cq.exporters.export(blade_face, str(face_path))

    if solid_path is not None:
        blade_solid = cq.Workplane("XY").add(blade_face).extrude(extrude_length)
        cq.exporters.export(blade_solid, str(solid_path))


def _closed_wire_2d(cq, curve_xy, te_xy=None):
    """Closed wire from 2D (x,y) point lists -- TE as a sharp polyline plus
    the rest as a smooth spline (curve_xy) when te_xy is given (stator
    convention: parametrize_stator_blade's blade_curve/trailing_edge kept
    separate), or a single smooth closed spline through curve_xy alone
    (rotor convention: design_rotor_vortex_blade's "blade" is already one
    closed, LE/TE-rounded contour)."""
    if te_xy:
        wp = (
            cq.Workplane("XY")
            .moveTo(*curve_xy[-1])
            .polyline(te_xy)
            .spline(curve_xy[:-1])
            .close()
        )
    else:
        wp = cq.Workplane("XY").moveTo(*curve_xy[0]).spline(curve_xy[1:]).close()
    return wp.val()


def export_flared_blade_step(blade_data, r_hub_in, r_hub_out, r_tip_in, r_tip_out,
                              face_path, solid_path=None, source="stator"):
    """
    Export a FLARED 3D blade solid: lofts between a hub-radius copy of the
    2D blade profile (at Z=0) and a tip-radius copy (at Z=blade_height)
    whose pitchwise (tangential) extent is scaled by r_tip_mean/r_hub_mean
    -- pitch = 2*pi*r/Z_blades at constant blade count, so this is the
    physically-correct scaling for "same blade count, wider pitch at
    larger radius", not an arbitrary stretch.

    See turbo_moc.legacy.geometry.meridional's module docstring for why this needs no
    separate axial (chordwise) shift between hub and tip: flare is
    assumed to share the same axial stations for hub/tip (Anderson et
    al.'s own convention), so it shows up as radius change (the
    meridional view, build_meridional_view) and this pitch scaling here
    -- the two share the SAME hub/tip radii inputs, not independently
    guessed ones.

    Parameters
    ----------
    blade_data : dict
        A stator blade dict (parametrize_stator_blade/_semi's output,
        needs "blade_curve"/"trailing_edge") or a rotor blade dict
        (design_rotor_vortex_blade's output, needs "blade") -- pick which
        via `source`.
    r_hub_in, r_hub_out, r_tip_in, r_tip_out : float
        Hub/tip radii at this row's own inlet/outlet (same length units
        as blade_data, typically mm) -- blade_height and the pitch-scale
        factor are both derived from these, not separate inputs.
    source : str
        "stator" or "rotor" -- which blade_data shape to expect.

    Requires cadquery (not a core turbo_moc dependency -- import kept local so
    the rest of turbo_moc.geometry works without it installed).
    """
    import cadquery as cq

    if source == "stator":
        curve = blade_data["blade_curve"]
        te = blade_data["trailing_edge"]
        curve_xy = list(zip(curve["x"], curve["y"]))
        te_xy = list(zip(te["x"], te["y"]))
    elif source == "rotor":
        blade = blade_data["blade"]
        curve_xy = list(zip(blade["x"], blade["y"]))
        te_xy = None
    else:
        raise ValueError(f"source must be 'stator' or 'rotor', got {source!r}")

    hub_wire = _closed_wire_2d(cq, curve_xy, te_xy)
    hub_face = cq.Face.makeFromWires(hub_wire)
    cq.exporters.export(hub_face, str(face_path))
    if solid_path is None:
        return

    r_hub_mean = 0.5 * (r_hub_in + r_hub_out)
    r_tip_mean = 0.5 * (r_tip_in + r_tip_out)
    pitch_scale = r_tip_mean / r_hub_mean
    blade_height = r_tip_mean - r_hub_mean

    curve_xy_tip = [(x * pitch_scale, y) for x, y in curve_xy]
    te_xy_tip = [(x * pitch_scale, y) for x, y in te_xy] if te_xy else None
    tip_wire_flat = _closed_wire_2d(cq, curve_xy_tip, te_xy_tip)
    tip_wire = tip_wire_flat.translate((0, 0, blade_height))

    loft_solid = cq.Solid.makeLoft([hub_wire, tip_wire])
    cq.exporters.export(loft_solid, str(solid_path))


# OCCT's own working precision is ~1e-7 (mm, this codebase's convention);
# a segment shorter than that is "degenerate" to it even when nonzero, and
# silently corrupts downstream topology (wire mis-ordering, failed lofts)
# instead of raising -- real blade data hits this routinely (e.g. a
# trailing-edge/main-curve junction that's 0.0 by construction, or a
# neighbour a few nanometers off after the 3D wrap's floating-point ops).
# 1e-6 mm (1 nm) comfortably clears that floor while staying far below any
# real geometric feature.
_MIN_EDGE_LENGTH = 1e-6


def _maybe_line_edge(cq, p1, p2, tol=_MIN_EDGE_LENGTH):
    """A straight edge p1->p2, or None if the two points already coincide
    (within tol) -- cq.Edge.makeLine raises on a zero-length line, which a
    literal "closed" input curve (e.g. design_rotor_vortex_blade's "blade",
    whose first and last points are identical by construction) triggers
    every time otherwise."""
    if sum((a - b) ** 2 for a, b in zip(p1, p2)) < tol ** 2:
        return None
    return cq.Edge.makeLine(cq.Vector(*p1), cq.Vector(*p2))


def _dedupe_consecutive(pts, tol=_MIN_EDGE_LENGTH):
    """Drop each point that coincides (within tol) with the one before it --
    cq.Edge.makeSpline's underlying GeomAPI_Interpolate raises
    Standard_ConstructionError on a duplicate/near-zero-length leading
    segment, which real blade data hits routinely (a stator's trailing-edge
    arc and its main curve share an exact junction point by construction).
    Workplane's own .spline() tolerates this silently; raw cq.Edge.makeSpline
    does not, hence this explicit pass before every use of it below."""
    out = [pts[0]]
    for p in pts[1:]:
        if sum((a - b) ** 2 for a, b in zip(p, out[-1])) >= tol ** 2:
            out.append(p)
    return out


def _closed_wire_3d(cq, curve_xyz, te_xyz=None):
    """3D analog of _closed_wire_2d -- same TE-polyline + spline-curve
    split, but built from raw (x, y, z) point lists via cq.Edge/cq.Wire
    directly, since Workplane sketching (moveTo/spline/polyline) is
    plane-locked and these span-station wires lie on a curved (cylindrical)
    surface, not a flat plane.

    Edges are added to the wire builder ONE AT A TIME, in known order, not
    via cq.Wire.assembleEdges's batch add -- that method's underlying
    BRepBuilderAPI_MakeWire.Add(TopTools_ListOfShape) auto-solves edge
    connectivity order-independently, which a near-degenerate segment (see
    _MIN_EDGE_LENGTH) was found to occasionally mis-solve into a
    self-crossing wire (ShapeAnalysis_Wire.CheckOrder() confirmed this on
    real blade data) even though every individual edge/vertex still passed
    validity checks -- feeding edges in already-known sequence order avoids
    that ambiguity entirely."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire

    if te_xyz:
        line_pts = [curve_xyz[-1], *te_xyz]
        line_edges = [
            e for i in range(len(line_pts) - 1)
            if (e := _maybe_line_edge(cq, line_pts[i], line_pts[i + 1])) is not None
        ]
        spline_pts = _dedupe_consecutive([te_xyz[-1], *curve_xyz[:-1]])
        spline_edge = cq.Edge.makeSpline([cq.Vector(*p) for p in spline_pts])
        close_edge = _maybe_line_edge(cq, curve_xyz[-2], curve_xyz[-1])
        edges = [*line_edges, spline_edge, *([close_edge] if close_edge is not None else [])]
    else:
        spline_pts = _dedupe_consecutive(curve_xyz)
        spline_edge = cq.Edge.makeSpline([cq.Vector(*p) for p in spline_pts])
        close_edge = _maybe_line_edge(cq, curve_xyz[-1], curve_xyz[0])
        edges = [spline_edge, *([close_edge] if close_edge is not None else [])]

    builder = BRepBuilderAPI_MakeWire()
    for e in edges:
        builder.Add(e.wrapped)
    return cq.Wire(builder.Wire())


def _cap_wire(cq, wire):
    """A free-form (not necessarily planar) surface patch filling `wire`,
    via BRepOffsetAPI_MakeFilling -- cq.Face.makeFromWires only builds
    planar faces, but the hub/shroud boundary here curves around the
    cylinder axis, so it needs a genuine filling surface instead."""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.GeomAbs import GeomAbs_C0

    filler = BRepOffsetAPI_MakeFilling()
    for e in wire.Edges():
        filler.Add(e.wrapped, GeomAbs_C0)
    filler.Build()
    return cq.Face(filler.Shape())


def _close_loft_solid(cq, wires):
    """cq.Solid.makeLoft(wires) leaves the hub/shroud ends OPEN here (an
    unfilled hole at each end, not a real solid) -- BRepOffsetAPI_
    ThruSections's automatic end-capping only works for PLANAR boundary
    sections, and both ends of this loft are the same curved-around-the-
    cylinder, non-planar wires as every other span station. This caps
    both ends explicitly (_cap_wire) and sews loft + caps into one
    watertight shell, then builds a genuine closed Solid from it -- so
    CAD software sees a real body, not a surface with holes at the ends."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopoDS import TopoDS

    loft_shell = cq.Solid.makeLoft(wires)
    hub_cap = _cap_wire(cq, wires[0])
    tip_cap = _cap_wire(cq, wires[-1])

    sewing = BRepBuilderAPI_Sewing(1e-6)
    for shape in (loft_shell, hub_cap, tip_cap):
        sewing.Add(shape.wrapped)
    sewing.Perform()
    shell = TopoDS.Shell_s(sewing.SewedShape())

    solid_maker = BRepBuilderAPI_MakeSolid(shell)
    return cq.Solid(solid_maker.Solid())


def export_annular_blade_step(blade_data, r_hub, r_shroud, face_path, solid_path=None,
                               n_blades=1, flare="pitch_scale", n_span=13, theta0=0.0,
                               source="stator", z_offset=0.0):
    """
    Export a TRUE annular 3D blade solid: the profile is wrapped
    circumferentially at every span station from r_hub to r_shroud (see
    turbo_moc.legacy.geometry.annular's module docstring for the wrap math), then
    lofted through all n_span sections and capped at the hub/shroud ends
    (_close_loft_solid) into one watertight body -- unlike
    :func:`export_flared_blade_step`'s flat 2-wire loft between parallel planes, this actually
    curves around the machine axis. Always exports a SINGLE blade;
    n_blades only affects the pitch-scale flare physics (pitch =
    2*pi*r/n_blades convention) and is not used to multiply the exported
    solid.

    Requires cadquery (not a core turbo_moc dependency -- import kept local
    so the rest of turbo_moc.geometry works without it installed).

    Unlike export_flared_blade_step's hub_face (flat, so a genuine planar
    Face), the hub SECTION here is a non-planar 3D curve -- it curves
    around the cylinder AND varies axially along the profile at the same
    time -- so cq.Face.makeFromWires (planar faces only) can't build a
    face from it. face_path therefore gets the hub WIRE itself (a valid
    STEP curve, still useful as a reference/sketch import), not a face.

    z_offset : float
        Added to every axial (Z) coordinate -- positions this solid in a
        shared global frame against an already-placed neighbor (e.g. a
        rotor STEP file), same purpose as turbo_moc.geometry.
        export_turbogrid_blade's x_offset. No sign/orientation logic is
        applied here (unlike that function's axial_sign) -- a STEP solid
        has no inherent "inlet/outlet" semantics, so z_offset is a plain
        additive shift; figure out which end of THIS blade (its wrapped
        curve/trailing_edge z-range) needs to land where before picking
        a value.
    """
    import cadquery as cq

    wires, solid = _build_annular_blade_solid(
        cq, blade_data, r_hub, r_shroud, n_blades=n_blades,
        flare=flare, n_span=n_span, theta0=theta0, source=source, z_offset=z_offset,
        build_solid=solid_path is not None,
    )
    cq.exporters.export(wires[0], str(face_path))
    if solid_path is None:
        return
    cq.exporters.export(solid, str(solid_path))


def _build_annular_blade_solid(cq, blade_data, r_hub, r_shroud, n_blades=1, flare="pitch_scale",
                                n_span=13, theta0=0.0, source="stator", z_offset=0.0, build_solid=True):
    """Shared by export_annular_blade_step and export_annular_blade_stl --
    builds the per-span wires and (optionally) the watertight lofted+capped
    solid once, so both export formats come from the exact same body
    instead of two independently-built shapes that could drift apart."""
    wrapped = wrap_blade_annular(blade_data, r_hub, r_shroud, n_blades=n_blades,
                                  flare=flare, n_span=n_span, theta0=theta0, source=source)
    curve = wrapped["curve"]
    te = wrapped["trailing_edge"]

    wires = []
    for i in range(wrapped["n_span"]):
        curve_xyz = list(zip(curve["x"][0, i], curve["y"][0, i], curve["z"][0, i] + z_offset))
        te_xyz = (list(zip(te["x"][0, i], te["y"][0, i], te["z"][0, i] + z_offset))
                  if te is not None else None)
        wires.append(_closed_wire_3d(cq, curve_xyz, te_xyz))

    solid = _close_loft_solid(cq, wires) if build_solid else None
    return wires, solid


def export_annular_blade_stl(blade_data, r_hub, r_shroud, stl_path,
                              n_blades=1, flare="pitch_scale", n_span=13, theta0=0.0,
                              source="stator", z_offset=0.0):
    """Export the same watertight annular blade solid as
    export_annular_blade_step, but as an STL mesh -- for CAD-quality (true
    solid, properly shaded) 3D preview in the app via dash-vtk, which reads
    triangulated meshes, not BREP/STEP. Requires cadquery."""
    import cadquery as cq

    _, solid = _build_annular_blade_solid(
        cq, blade_data, r_hub, r_shroud, n_blades=n_blades,
        flare=flare, n_span=n_span, theta0=theta0, source=source, z_offset=z_offset,
    )
    cq.exporters.export(solid, str(stl_path))


def _build_radial_blade_solid(cq, blade_data, r1, r2, depth, source="stator",
                               theta0=0.0, z_offset=0.0, build_solid=True):
    """One radial-wrapped blade (single copy, index 0) as a flat prism of
    thickness `depth` along Z. Unlike the annular wrap, turbo_moc.geometry.
    radial's log-spiral conformal map has no spanwise dimension of its own
    (it maps a 2D cascade profile onto a 2D annulus footprint only), so
    `depth` is a plain extrusion thickness -- the same semantics as the
    app's VTK-only radial preview, built here as a real watertight solid.

    The section is a fine POLYLINE through the wrapped points, not the
    single closed interpolating spline _closed_wire_3d builds: on the
    rotor's contour (long straight LE/TE stubs between densely sampled
    walls) a solid bounded by that one closed spline edge passes
    isValid() but reports a wrong volume under both makeLoft (~0.35x) and
    extrudeLinear (~1.3x), while the polyline prism matches the shoelace
    area * depth to ~10 significant figures. Point spacing is already
    sub-mm, so the faceting is not visible."""
    from turbo_moc.legacy.geometry.radial import (
        wrap_blade_radial,
        wrap_rotor_blade_radial,
    )

    if source == "stator":
        wrapped = wrap_blade_radial(blade_data, r1, r2, n_blades=1, theta0=theta0)
        x = wrapped["blades"][0]["x"] + wrapped["trailing_edges"][0]["x"]
        y = wrapped["blades"][0]["y"] + wrapped["trailing_edges"][0]["y"]
    elif source == "rotor":
        wrapped = wrap_rotor_blade_radial(blade_data, r1, r2, n_blades=1, theta0=theta0)
        x, y = wrapped["blades"][0]["x"], wrapped["blades"][0]["y"]
    else:
        raise ValueError(f"source must be 'stator' or 'rotor', got {source!r}")

    pts = _dedupe_consecutive(list(zip(x, y, [z_offset] * len(x))))
    if len(pts) > 1 and np.linalg.norm(np.subtract(pts[0], pts[-1])) < _MIN_EDGE_LENGTH:
        pts = pts[:-1]
    bottom = cq.Wire.makePolygon([cq.Vector(*p) for p in pts], close=True)
    top = bottom.translate(cq.Vector(0.0, 0.0, depth))
    solid = (cq.Solid.extrudeLinear(cq.Face.makeFromWires(bottom), cq.Vector(0.0, 0.0, depth))
             if build_solid else None)
    return [bottom, top], solid


def export_radial_blade_step(blade_data, r1, r2, depth, face_path, solid_path=None,
                              source="stator", theta0=0.0, z_offset=0.0):
    """Export a radial-wrapped blade (see _build_radial_blade_solid) as
    STEP -- face_path gets the bottom (z = z_offset) section wire,
    solid_path gets the watertight extruded solid. Requires cadquery (not
    a core dependency -- import kept local)."""
    import cadquery as cq

    wires, solid = _build_radial_blade_solid(
        cq, blade_data, r1, r2, depth, source=source,
        theta0=theta0, z_offset=z_offset, build_solid=solid_path is not None,
    )
    cq.exporters.export(wires[0], str(face_path))
    if solid_path is not None:
        cq.exporters.export(solid, str(solid_path))


def export_radial_blade_stl(blade_data, r1, r2, depth, stl_path,
                             source="stator", theta0=0.0, z_offset=0.0):
    """Export the same watertight radial blade solid as
    export_radial_blade_step, but as an STL mesh for CAD-quality 3D preview
    via dash-vtk. Requires cadquery."""
    import cadquery as cq

    _, solid = _build_radial_blade_solid(cq, blade_data, r1, r2, depth, source=source,
                                          theta0=theta0, z_offset=z_offset)
    cq.exporters.export(solid, str(stl_path))


STATOR_PARAMETRIZATIONS = {"full": parametrize_stator_blade, "semi": parametrize_stator_blade_semi}


LOCKED_CONTROL_POINTS = 2


def parametrize_stator(wall_x, wall_y, parametrization="full", control_point_offsets=None,
                      control_point_displacements=None, geometry_uncertainty=None,min_thickness_ratio=0.0,  **kwargs):
    if parametrization not in STATOR_PARAMETRIZATIONS:
        raise ValueError(f"Stator parametrization must be one of {tuple(STATOR_PARAMETRIZATIONS)}.")
    blade = STATOR_PARAMETRIZATIONS[parametrization](wall_x, wall_y, **kwargs)
    if control_point_offsets and control_point_displacements:
        raise ValueError("Use control_point_offsets or control_point_displacements, not both.")
    # The minimum-thickness correction is part of the baseline: the control-point editor shows it, and the
    # user's own edits are displacements relative to it.
    if min_thickness_ratio:
        # A 3D hub/tip (or displaced) wall may not reach the midspan ratio: use the largest reachable one (step 0.1)
        ratio = float(min_thickness_ratio)
        while True:
            try:
                blade = enforce_min_thickness(blade, ratio)
                break
            except ValueError:
                if ratio <= 1.0:
                    raise
                ratio = round(ratio - 0.1, 3)
        blade["min_thickness_ratio_applied"] = ratio
    if control_point_displacements:
        blade = apply_control_point_displacements(blade, control_point_displacements)
    elif control_point_offsets:
        blade = apply_control_point_offsets(blade, control_point_offsets)
    if isinstance(geometry_uncertainty, dict) and (
        "Xi" in geometry_uncertainty or "xi" in geometry_uncertainty
    ):
        from turbo_moc.geometry.karhunen_loeve import (
            SigmaProfile,
            build_kl_expansion,
            define_perturbed_blade,
        )

        xi = geometry_uncertainty.get("Xi", geometry_uncertainty.get("xi"))
        xi = np.asarray(xi, dtype=float)
        if xi.ndim != 1 or not np.isfinite(xi).all():
            raise ValueError("geometry_uncertainty Xi must be a finite one-dimensional coefficient array.")

        sigma0 = geometry_uncertainty.get("sigma0", 1.5)
        if isinstance(sigma0, bool) or not isinstance(sigma0, (int, float, np.number)) or not np.isfinite(sigma0):
            raise ValueError("geometry_uncertainty sigma0 must be finite.")
        sigma0 = float(sigma0)

        if "sigma1" in geometry_uncertainty:
            sigma1 = geometry_uncertainty["sigma1"]
            if isinstance(sigma1, bool) or not isinstance(sigma1, (int, float, np.number)) or not np.isfinite(sigma1):
                raise ValueError("geometry_uncertainty sigma1 must be finite.")

            profile_parameters = (
                ("cp_te_pressure", 0.25),
                ("cp_te_suction", 0.75),
            )
            profile_values = {}
            for name, default in profile_parameters:
                value = geometry_uncertainty.get(name, default)
                if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
                    raise ValueError(f"geometry_uncertainty {name} must be finite.")
                profile_values[name] = float(value)

            sigma0 = SigmaProfile(
                profile_values["cp_te_pressure"],
                profile_values["cp_te_suction"],
                sigma0=sigma0,
                sigma1=float(sigma1),
            )

        scalar_parameters = ("L0", "L_le", "omega", "energy_threshold")
        values = {}
        defaults = (0.1, 1e-2, 0.1, 0.99)
        for name, default in zip(scalar_parameters, defaults):
            value = geometry_uncertainty.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
                raise ValueError(f"geometry_uncertainty {name} must be finite.")
            values[name] = float(value)

        n_quad = geometry_uncertainty.get("n_quad", 500)
        if isinstance(n_quad, bool) or not isinstance(n_quad, (int, np.integer)) or n_quad < 1:
            raise ValueError("geometry_uncertainty n_quad must be a positive integer.")

        expansion = build_kl_expansion(
            n_quad=int(n_quad),
            sigma0=sigma0,
            L0=values["L0"],
            L_le=values["L_le"],
            omega=values["omega"],
            energy_threshold=values["energy_threshold"],
        )
        result = define_perturbed_blade(expansion, blade, xi=xi, stop_intersections=True)
        if len(result["blades"]) != 1:
            raise ValueError("geometry_uncertainty Xi must generate exactly one blade realization.")
        blade = result["blades"][0]
        blade["geometry_uncertainty"] = dict(geometry_uncertainty)
        return blade
    return apply_geometry_uncertainty(blade, geometry_uncertainty)


def _ray_hit(origin, direction, polyline):
    """Distance along a ray to the nearest crossing of an open polyline (inf if none)."""
    a, b = polyline[:-1], polyline[1:]
    e = b - a
    denominator = direction[0] * e[:, 1] - direction[1] * e[:, 0]
    ok = np.abs(denominator) > 1e-14
    safe = np.where(ok, denominator, 1.0)
    w = a - origin
    s = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / safe
    u = (w[:, 0] * direction[1] - w[:, 1] * direction[0]) / safe
    valid = ok & (s > 1e-9) & (u >= 0) & (u <= 1)
    return float(s[valid].min()) if valid.any() else np.inf


def convergent_thickness(blade, samples=160, end=None):
    """Body thickness from the leading edge to the throat (the convergent, subsonic part).

    At stations on each side: distance along the local normal to the opposite side (the nearer of the two
    normal directions that hits it). The leading-edge nose (first 2% of the axial extent) is excluded.
    Returns (x, thickness) arrays.
    """
    curve = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    le = int(np.argmin(curve[:, 0]))
    first, second = curve[:le + 1], curve[le:]
    start = curve[le, 0] + 0.02 * np.ptp(curve[:, 0])
    if end is None:
        end = max(float(blade["throat_point"]["x"]), float(blade.get("pressure_throat_point", {}).get(
            "x", curve[:, 0].max() - 0.15 * np.ptp(curve[:, 0]))))
    x_out, t_out = [], []
    for side, other in ((first, second), (second, first)):
        tangent = np.gradient(side, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-14)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        stations = np.flatnonzero((side[:, 0] > start) & (side[:, 0] < end))
        if not len(stations):
            continue
        for i in stations[np.linspace(0, len(stations) - 1, min(samples, len(stations))).astype(int)]:
            x_out.append(side[i, 0])
            t_out.append(min(_ray_hit(side[i], normal[i], other), _ray_hit(side[i], -normal[i], other)))
    return np.asarray(x_out), np.asarray(t_out)


def enforce_min_thickness(blade, ratio, max_iterations=300):
    """Thicken the convergent body to at least ``ratio`` x the trailing-edge thickness (2 r_trailing).

    Only editable control points upstream of the throat move; the supersonic MoC walls downstream of the
    throat are untouched. They move outward (away from the opposite side) along their control-polygon
    normals, weighted by a Gaussian around the thinnest station, until the minimum is met. The movement is
    recorded as ``min_thickness_displacements`` (XY / chord), separate from the user's control-point edits.
    """
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not np.isfinite(ratio) or ratio < 0:
        raise ValueError("blade_geometry.min_thickness_ratio must be a finite number >= 0.")
    if not ratio:
        return blade
    target = 2.0 * float(blade["r_trailing"]) * float(ratio)
    original = np.asarray(blade["control_points"], dtype=float)
    points = original.copy()
    chord = blade_chord(blade)
    le_cp = int(np.argmin(points[:, 0]))
    x_te = float(np.max(points[:, 0]))
    suction_limit = float(blade["throat_point"]["x"])
    pressure_limit = float(blade.get("pressure_throat_point", {}).get("x", x_te - 0.15 * np.ptp(points[:, 0])))
    sign = -1.0 if blade.get("mirror") else 1.0  # Mirrored blades: x is negated
    movable = [i for i in editable_control_points(blade) if i != le_cp
               and sign * points[i, 0] < sign * (suction_limit if i < le_cp else pressure_limit)]
    if not movable:
        return blade
    width = 0.08 * chord
    reach = float(max(points[i, 0] for i in movable))
    current, best, stalled = blade, -np.inf, 0
    for _ in range(max_iterations):
        # Only stations the movable points control: up to the last movable control point (beyond it the
        # section lies between the two MoC walls)
        x, thickness = convergent_thickness(current, end=reach)
        if not len(thickness) or thickness.min() >= target * (1 - 1e-3):
            break
        worst = int(np.argmin(thickness))
        deficit = target - thickness[worst]
        # The thinnest section may be shaped by points that must not move: stop instead of diverging
        stalled = 0 if thickness[worst] > best + 1e-4 * target else stalled + 1
        best = max(best, thickness[worst])
        if stalled > 15 or np.max(np.linalg.norm(points - original, axis=1)) > 0.25 * chord:
            raise ValueError(f"blade_geometry.min_thickness_ratio = {ratio:g} cannot be reached by moving the "
                             f"subsonic control points (thinnest section {best:.3g} mm, target {target:.3g} mm); "
                             "lower the ratio or edit the blade by hand.")
        curve = np.column_stack((current["blade_curve"]["x"], current["blade_curve"]["y"]))
        area = 0.5 * np.sum(curve[:-1, 0] * curve[1:, 1] - curve[1:, 0] * curve[:-1, 1])
        tangent = np.gradient(curve, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-14)
        # Outward normal of the closed contour (counterclockwise: right-hand normal points out)
        outward_curve = np.sign(area) * np.column_stack((tangent[:, 1], -tangent[:, 0]))
        step = np.zeros_like(points)
        for i in movable:
            nearest = int(np.argmin(np.linalg.norm(curve - points[i], axis=1)))
            step[i] = (0.25 * deficit * np.exp(-((points[i, 0] - x[worst]) / width) ** 2)
                       * outward_curve[nearest])
        points = points + step
        current = _with_control_points(blade, points)
    else:
        raise ValueError("Could not reach blade_geometry.min_thickness_ratio by moving the convergent control "
                         "points; lower the ratio or edit the blade by hand.")
    if current is blade:
        return blade
    result = dict(current)
    moved = (points - original) / chord
    result["min_thickness_displacements"] = {str(i): moved[i].tolist() for i in movable
                                             if np.any(np.abs(moved[i]) > 0)}
    if blade_self_intersects(result):
        raise ValueError("Thickening the convergent body made the blade self-intersect; lower "
                         "blade_geometry.min_thickness_ratio.")
    return result


def editable_control_points(blade):
    count = len(blade["control_points"])
    return list(range(LOCKED_CONTROL_POINTS, count - LOCKED_CONTROL_POINTS))


def edit_blade_geometry(
    baseline_nozzle,
    editable_control_points,
    normalized_values: Sequence[float] | np.ndarray,
    bounds: Sequence[Sequence[float]] | np.ndarray,
    blade_parameters: Mapping | None = None,
) -> np.ndarray:
    """Return complete CP displacements relative to a nominal blade.

    ``baseline_nozzle`` is the frozen baseline nozzle object, as
    stored in ``baseline["nozzle"]``. Its wall is used to rebuild the blade
    control points. ``blade_parameters`` is the corresponding
    ``baseline["config"]["blade"]`` mapping and may contain fixed
    control-point displacements or offsets.

    The normalized random values are mapped to physical normal offsets using
    one ``(lower, upper)`` pair per editable CP. Fixed baseline displacement
    vectors and random offsets are both divided by the nominal blade chord and
    combined. Locked CPs are zero.
    """
    if not isinstance(baseline_nozzle, Mapping):
        raise ValueError("baseline_nozzle must be a frozen nozzle mapping.")
    try:
        wall = baseline_nozzle["wall_final"]
        wall_x = np.asarray(wall["x"], dtype=float)
        wall_y = np.asarray(wall["y"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("baseline_nozzle must contain wall_final x and y arrays.") from error
    if wall_x.ndim != 1 or wall_y.shape != wall_x.shape or len(wall_x) < 2:
        raise ValueError("baseline_nozzle wall_final x and y arrays must have matching shapes.")
    if not np.isfinite(wall_x).all() or not np.isfinite(wall_y).all():
        raise ValueError("baseline_nozzle wall_final coordinates must be finite.")

    if blade_parameters is None or not isinstance(blade_parameters, Mapping):
        raise ValueError("blade_parameters must contain the baseline blade configuration.")
    parameters = dict(blade_parameters)
    nominal_parameters = dict(parameters)
    for key in ("control_point_offsets", "control_point_displacements", "geometry_uncertainty"):
        nominal_parameters.pop(key, None)

    try:
        nominal_blade = parametrize_stator(wall_x, wall_y, **nominal_parameters)
        fixed_parameters = dict(parameters)
        fixed_parameters.pop("geometry_uncertainty", None)
        fixed_blade = parametrize_stator(wall_x, wall_y, **fixed_parameters)
    except (TypeError, ValueError) as error:
        raise ValueError("Could not build baseline control points from blade_parameters.") from error
    nominal = np.asarray(nominal_blade["control_points"], dtype=float)
    fixed = np.asarray(fixed_blade["control_points"], dtype=float)
    nominal_chord = blade_chord(nominal_blade)
    fixed_displacements = (fixed - nominal) / nominal_chord

    indices = np.asarray(editable_control_points)
    values = np.asarray(normalized_values, dtype=float)
    bounds_array = np.asarray(bounds, dtype=float)
    if indices.ndim != 1 or values.ndim != 1 or values.size != indices.size:
        raise ValueError("editable_control_points and normalized_values must have matching one-dimensional shapes.")
    if bounds_array.shape != (indices.size, 2):
        raise ValueError("bounds must have shape (number of editable control points, 2).")
    if (not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0)
            or np.any(indices >= len(nominal))):
        raise ValueError("editable_control_points must contain unique valid integer indices.")
    if np.any(~np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("normalized_values must be finite and in [0, 1].")
    if np.any(~np.isfinite(bounds_array)) or np.any(bounds_array[:, 1] < bounds_array[:, 0]):
        raise ValueError("bounds must contain finite lower/upper pairs.")

    physical_offsets = bounds_array[:, 0] + values * (bounds_array[:, 1] - bounds_array[:, 0])
    perturbations = np.zeros_like(nominal)
    perturbations[indices] = (
        control_point_normals(nominal)[indices] * physical_offsets[:, None]
        / nominal_chord
    )
    result = fixed_displacements + perturbations
    result[[0, 1, -2, -1]] = 0.0
    return result


def blade_chord(blade):
    points = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    return float(np.linalg.norm(np.ptp(points, axis=0)))


def control_point_normals(control_points):
    points = np.asarray(control_points, dtype=float)
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangent[0], tangent[-1] = points[1] - points[0], points[-1] - points[-2]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    return np.column_stack((-tangent[:, 1], tangent[:, 0]))


def _curve_normals(points):
    """Return unit left-hand normals from the cyclic profile tangent."""
    points = np.asarray(points, dtype=float)
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    return np.column_stack((-tangent[:, 1], tangent[:, 0]))


def validate_geometry_uncertainty(blade, uncertainty):
    """Validate dense or sparse signed chord-fraction profile perturbations."""
    if uncertainty is None:
        return {}
    count = len(blade["blade_curve"]["x"])
    if isinstance(uncertainty, dict):
        values = {}
        for key, value in uncertainty.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError("geometry_uncertainty indices must be integers.") from exc
            if index != key and not (isinstance(key, str) and str(index) == key):
                raise ValueError("geometry_uncertainty indices must be integers.")
            if not 0 <= index < count:
                raise ValueError(f"geometry_uncertainty index {index} is outside [0, {count - 1}].")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"geometry_uncertainty[{index}] must be finite.")
            if value:
                values[index] = float(value)
        return values
    if isinstance(uncertainty, (list, tuple, np.ndarray)):
        if len(uncertainty) != count:
            raise ValueError(
                f"Dense geometry_uncertainty must contain {count} values, got {len(uncertainty)}."
            )
        values = {}
        for index, value in enumerate(uncertainty):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
                raise ValueError(f"geometry_uncertainty[{index}] must be finite.")
            if value:
                values[index] = float(value)
        return values
    raise ValueError("geometry_uncertainty must be a dense list or sparse index mapping.")


def _uncertainty_reference_axial_extent(blade):
    if "geometry_uncertainty_reference_axial_extent" in blade:
        return blade["geometry_uncertainty_reference_axial_extent"]
    axial = list(blade["blade_curve"]["y"])
    if "trailing_edge" in blade:
        axial.extend(blade["trailing_edge"]["y"])
    return float(np.ptp(axial))


def apply_geometry_uncertainty(blade, uncertainty):
    """Move sampled profile points along their local normals by chord fractions."""
    values = validate_geometry_uncertainty(blade, uncertainty)
    if not values:
        return blade
    points = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    moved = points.copy()
    chord = blade_chord(blade)
    profile_values = np.asarray([values.get(index, 0.0) for index in range(len(points))])
    moved += chord * _curve_normals(points) * profile_values[:, None]
    profile_s = _normalized_arclength(points)
    result = dict(blade)
    result["geometry_uncertainty_reference_axial_extent"] = _uncertainty_reference_axial_extent(blade)
    result["blade_curve"] = {"x": moved[:, 0].tolist(), "y": moved[:, 1].tolist()}
    for side_name in ("suction", "pressure"):
        side = blade.get(side_name)
        if side is None:
            continue
        side_points = np.column_stack((side["x"], side["y"]))
        side_s = _normalized_arclength(side_points)
        side_values = np.interp(side_s, profile_s, profile_values)
        side_moved = side_points + blade_chord(blade) * _curve_normals(side_points) * side_values[:, None]
        result[side_name] = {"x": side_moved[:, 0].tolist(), "y": side_moved[:, 1].tolist()}
    trailing_edge = blade.get("trailing_edge")
    if trailing_edge is not None:
        trailing_points = np.column_stack((trailing_edge["x"], trailing_edge["y"]))
        if len(trailing_points) >= 2:
            profile = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
            profile_moved = np.column_stack((
                result["blade_curve"]["x"],
                result["blade_curve"]["y"],
            ))
            endpoint_indices = [
                int(np.argmin(np.linalg.norm(profile - point, axis=1)))
                for point in trailing_points[[0, -1]]
            ]

            # Keep the baseline arch rigid: uncertainty changes its location,
            # while its sampled shape remains identical to the nominal one.
            displacement = profile_moved[endpoint_indices] - profile[endpoint_indices]
            moved_trailing = trailing_points + displacement.mean(axis=0)
            result["trailing_edge"] = {
                "x": moved_trailing[:, 0].tolist(),
                "y": moved_trailing[:, 1].tolist(),
            }

            # The two profile endpoints must be the endpoints of the moved
            # arch, rather than being snapped back to the nominal geometry.
            for side_name in ("blade_curve", "suction", "pressure"):
                side = blade.get(side_name)
                perturbed = result.get(side_name)
                if side is None or perturbed is None:
                    continue
                nominal_points = np.column_stack((side["x"], side["y"]))
                perturbed_points = np.column_stack((perturbed["x"], perturbed["y"]))
                if side_name == "suction":
                    side_endpoint_indices = [(len(nominal_points) - 1, moved_trailing[-1])]
                elif side_name == "pressure":
                    side_endpoint_indices = [(len(nominal_points) - 1, moved_trailing[0])]
                else:
                    side_endpoint_indices = [
                        (int(np.argmin(np.linalg.norm(nominal_points - point, axis=1))), trailing_point)
                        for point, trailing_point in zip(
                            trailing_points[[0, -1]], moved_trailing[[0, -1]]
                        )
                    ]
                for index, trailing_point in side_endpoint_indices:
                    perturbed_points[index] = trailing_point
                result[side_name] = {
                    "x": perturbed_points[:, 0].tolist(),
                    "y": perturbed_points[:, 1].tolist(),
                }
    result["geometry_uncertainty"] = {str(index): value for index, value in values.items()}
    return result


def _normalized_arclength(points):
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arclength = np.concatenate(([0.0], np.cumsum(distances)))
    if arclength[-1] <= 0.0:
        raise ValueError("The side curve must have positive arclength.")
    return arclength / arclength[-1]


def find_side_intersections(suction, pressure, tolerance=1e-12):
    """Find geometric intersections between suction and pressure polylines."""
    suction = np.asarray(suction, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    if suction.ndim != 2 or suction.shape[1] != 2:
        raise ValueError("suction must have shape (N, 2).")
    if pressure.ndim != 2 or pressure.shape[1] != 2:
        raise ValueError("pressure must have shape (N, 2).")

    def cross_2d(first, second):
        return first[0] * second[1] - first[1] * second[0]

    intersections = []
    for first in range(len(suction) - 1):
        start = suction[first]
        direction = suction[first + 1] - start
        for second in range(len(pressure) - 1):
            other = pressure[second]
            other_direction = pressure[second + 1] - other
            denominator = cross_2d(direction, other_direction)
            offset = other - start
            if abs(denominator) <= tolerance:
                continue
            first_fraction = cross_2d(offset, other_direction) / denominator
            second_fraction = cross_2d(offset, direction) / denominator
            if (-tolerance <= first_fraction <= 1.0 + tolerance
                    and -tolerance <= second_fraction <= 1.0 + tolerance):
                intersections.append(start + first_fraction * direction)
    if not intersections:
        return np.empty((0, 2))
    points = np.asarray(intersections)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > tolerance]
    return points[keep]


def correct_suction_intersections(
    blade, intersections=None, minimum_gap=2.0, max_iterations=1000
):
    """Redraw the blade curve repeatedly until its two sides do not intersect.

    The transformed ``blade_curve`` is split into its two contour sides and
    corrected directly. The first side is kept fixed and the second side is
    moved away by ``minimum_gap``; the corrected closed curve is returned in
    ``blade_curve``.
    """
    if isinstance(minimum_gap, bool) or not np.isfinite(minimum_gap) or minimum_gap <= 0.0:
        raise ValueError("minimum_gap must be a positive finite number.")
    if "blade_curve" not in blade:
        raise ValueError("blade must contain a blade_curve.")
    if "suction" not in blade or "pressure" not in blade:
        raise ValueError("blade must contain suction and pressure sides.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)):
        raise ValueError("max_iterations must be a positive integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    curve = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"])).astype(float)
    suction_count = len(blade["suction"]["x"])
    pressure_count = len(blade["pressure"]["x"])
    if suction_count < 2 or pressure_count < 2:
        raise ValueError("blade sides must each contain at least two points.")
    split = round(len(curve) * suction_count / (suction_count + pressure_count))
    fixed = curve[:split][::-1]
    moved = curve[split:].copy()
    fixed_x_order = np.argsort(fixed[:, 0])
    fixed_sorted = fixed[fixed_x_order]
    intersections = find_side_intersections(fixed, moved) if intersections is None else np.asarray(
        intersections, dtype=float
    )
    if intersections.size == 0:
        return blade
    if intersections.ndim != 2 or intersections.shape[1] != 2 or not np.isfinite(intersections).all():
        raise ValueError("intersections must have shape (N, 2) and contain finite values.")
    lower_x = max(fixed_sorted[:, 0].min(), moved[:, 0].min())
    upper_x = min(fixed_sorted[:, 0].max(), moved[:, 0].max())
    affected = (moved[:, 0] >= lower_x) & (moved[:, 0] <= upper_x)

    for _ in range(max_iterations):
        current = find_side_intersections(fixed, moved)
        if not len(current):
            result = dict(blade)
            corrected_curve = np.vstack((fixed[::-1], moved))
            result["blade_curve"] = {
                "x": corrected_curve[:, 0].tolist(),
                "y": corrected_curve[:, 1].tolist(),
            }
            return result
        if np.any(affected):
            fixed_y = np.interp(moved[affected, 0], fixed_sorted[:, 0], fixed_sorted[:, 1])
            moved[affected, 1] = np.maximum(moved[affected, 1], fixed_y + minimum_gap)
        if len(find_side_intersections(fixed, moved)):
            moved[:, 1] += minimum_gap

    raise ValueError(
        f"Could not remove blade-curve intersections after {max_iterations} iterations."
    )


def validate_control_point_offsets(blade, offsets):
    editable = set(editable_control_points(blade))
    result = {}
    for key, value in (offsets or {}).items():
        index = int(key)
        if index not in editable:
            raise ValueError(f"Control point {index} cannot be moved; editable points are "
                             f"{min(editable)} to {max(editable)}.")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Control point {index} needs a finite offset.")
        if value:
            result[index] = float(value)
    return result


def apply_control_point_offsets(blade, offsets):
    """Move control points along their normals by offset x chord, then re-evaluate the blade curve."""
    offsets = validate_control_point_offsets(blade, offsets)
    if not offsets:
        return blade
    points = np.asarray(blade["control_points"], dtype=float)
    normals = control_point_normals(points)
    moved = points.copy()
    chord = blade_chord(blade)
    for index, value in offsets.items():
        moved[index] += value * chord * normals[index]
    result = _with_control_points(blade, moved)
    result["control_point_offsets"] = {str(index): value for index, value in offsets.items()}
    return result


def validate_control_point_displacements(blade, displacements):
    """Validate sparse [dx, dy] displacements as fractions of the baseline chord."""
    if displacements is not None and not isinstance(displacements, dict):
        raise ValueError("control_point_displacements must map point indices to [dx, dy].")
    editable = set(editable_control_points(blade))
    result = {}
    for key, value in (displacements or {}).items():
        index = int(key)
        if index not in editable:
            raise ValueError(f"Control point {index} cannot be moved.")
        vector = np.asarray(value)
        if (vector.shape != (2,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all()
                or any(isinstance(component, (bool, np.bool_)) for component in value)):
            raise ValueError(f"Control point {index} needs two finite displacements [dx, dy].")
        if np.any(vector):
            result[index] = vector.astype(float).tolist()
    return result


def apply_control_point_displacements(blade, displacements):
    """Apply total XY displacements to an unedited MoC-derived baseline."""
    displacements = validate_control_point_displacements(blade, displacements)
    if not displacements:
        return blade
    moved = np.asarray(blade["control_points"], dtype=float).copy()
    chord = blade_chord(blade)
    for index, value in displacements.items():
        moved[index] += chord * np.asarray(value)
    result = _with_control_points(blade, moved)
    result["control_point_displacements"] = {str(index): value for index, value in displacements.items()}
    return result


def _with_control_points(blade, moved):
    curve = BSplineTool(degree=3).forward(moved, np.asarray(blade["knots"], dtype=float),
                                          num_points=len(blade["blade_curve"]["x"]))
    result = dict(blade)
    result["control_points"] = moved.tolist()
    result["blade_curve"] = {"x": curve[:, 0].tolist(), "y": curve[:, 1].tolist()}
    return result


def blade_self_intersects(blade):
    curve = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    edge = np.column_stack((blade["trailing_edge"]["x"], blade["trailing_edge"]["y"]))
    points = np.vstack((curve, edge))
    start, end = points[:-1], points[1:]
    keep = np.linalg.norm(end - start, axis=1) > 1e-12
    start, end = start[keep], end[keep]
    count = len(start)

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    d = end - start
    rel = start[None, :, :] - start[:, None, :]
    denominator = cross(d[:, None, :], d[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(rel, d[None, :, :]) / denominator
        u = cross(rel, d[:, None, :]) / denominator
    hits = (np.abs(denominator) > 1e-14) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
    index = np.arange(count)
    separation = np.abs(index[:, None] - index[None, :])
    hits &= (separation > 1) & (separation < count - 1)
    return bool(hits.any())


def cascade_throat_opening(blade):
    """Cascade throat gap: minimum distance from the suction-side throat point to the pressure side.

    Unlike ``blade["throat_opening"]`` (the MoC nozzle half-height ``y_t``), this is the actual gap
    between adjacent blades. It is returned in the units of the blade dict (mm for the stator
    parametrization, or the physical units after ``scale_blade``).
    """
    point = np.array([blade["throat_point"]["x"], blade["throat_point"]["y"]], dtype=float)
    pressure = np.column_stack((blade["pressure"]["x"], blade["pressure"]["y"])).astype(float)
    start, segment = pressure[:-1], np.diff(pressure, axis=0)
    length_sq = np.einsum("ij,ij->i", segment, segment)
    t = np.einsum("ij,ij->i", point - start, segment) / np.where(length_sq > 0.0, length_sq, 1.0)
    closest = start + np.clip(t, 0.0, 1.0)[:, None] * segment
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


def cascade_throat_area(blade, blade_height):
    """Throat area of one passage: ``cascade_throat_opening(blade) * blade_height``.

    ``blade_height`` must use the same length unit as the blade dict (mm for the unscaled stator
    parametrization); the area is in that unit squared.
    """
    return cascade_throat_opening(blade) * float(blade_height)
