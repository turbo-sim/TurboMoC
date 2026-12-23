"""Spanwise 2D-section mesh deformation operators for 3D volume sweeping.

Public ``mesh.numerics.deformation_method`` values:
  - ``"elastic"``  : Collar-stiffened P1 plane-strain vector elasticity
                     (nu=0.45, smooth 4:1 stiffness ramp over 0.5*pitch) with
                     algebraically coupled seamless periodic boundaries (plus
                     analytic tangential wall sliding for stator CAD).
  - ``"rbf_tps"``  : Global thin-plate spline radial basis function
                     interpolation with affine tail and periodic-guide
                     background transport (chunked evaluation for fine meshes).
  - ``"harmonic"`` : Legacy inverse-squared-edge-length scalar graph Laplacian
                     (1/||e||^2 weights).

Additional research operators (``"inv_dist"``, ``"elastic_uniform"``,
``"biharmonic"``, ``"rbf_wendland"``, and mean-value ``"harmonic"`` inside
:class:`SectionDeformer`) are retained for benchmarking studies.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


DEFORMATION_METHODS = ("elastic", "rbf_tps", "harmonic")

ALL_METHODS = (
    "inv_dist",
    "harmonic",
    "elastic_uniform",
    "elastic",
    "biharmonic",
    "rbf_tps",
    "rbf_wendland",
)

METHOD_LABELS = {
    "inv_dist": "Legacy turbo_moc (1/L² harmonic)",
    "harmonic": "Mean-value harmonic",
    "elastic_uniform": "P1 Elasticity (uniform, ν=0.45)",
    "elastic": "P1 Elasticity (collar-stiffened 4:1)",
    "biharmonic": "Graph biharmonic (LᵀL)",
    "rbf_tps": "Global thin-plate RBF",
    "rbf_wendland": "Compact Wendland C2 RBF (3P)",
}


def validate_deformation_method(method: str) -> str:
    """Validate ``mesh.numerics.deformation_method``."""
    if not isinstance(method, str) or method not in DEFORMATION_METHODS:
        raise ValueError(
            f"mesh.numerics.deformation_method must be one of {DEFORMATION_METHODS}; "
            f"got {method!r}."
        )
    return method


def infer_section_pitch(section: dict) -> float:
    """Infer positive circumferential pitch from periodic master/slave pairs."""
    xy = np.asarray(section["xy"], dtype=float)
    slave = np.asarray(section["slave"], dtype=int)
    master = np.asarray(section["master"], dtype=int)
    if len(slave) == 0 or len(slave) != len(master):
        raise ValueError("Cannot infer pitch: section has empty or mismatched periodic pairs.")
    pitch = float(np.mean(xy[slave, 0] - xy[master, 0]))
    if not np.isfinite(pitch) or pitch <= 0.0:
        raise ValueError(f"Inferred non-positive section pitch ({pitch!r}).")
    return pitch


def _extract_edges(section: dict) -> np.ndarray:
    return np.unique(
        np.sort(
            np.concatenate(
                [
                    np.stack((block, np.roll(block, -1, axis=1)), axis=-1).reshape(-1, 2)
                    for block in section["cells"].values()
                    if len(block)
                ]
            ),
            axis=1,
        ),
        axis=0,
    )


def _virtual_triangles(cells: dict) -> np.ndarray:
    parts = []
    for block in cells.values():
        if not len(block):
            continue
        parts.append(block[:, :3])
        if block.shape[1] == 4:
            parts.append(block[:, [0, 2, 3]])
    return np.concatenate(parts)


def mean_value_adjacency(xy: np.ndarray, cells: dict):
    """Positive, affine-precise mean-value weights on a mixed-cell mesh."""
    triangles = _virtual_triangles(cells)
    rows, columns, weights = [], [], []
    for corner in range(3):
        i, j, k = (triangles[:, (corner + offset) % 3] for offset in range(3))
        a, b = xy[j] - xy[i], xy[k] - xy[i]
        length_a, length_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        dot, product = np.sum(a * b, axis=1), length_a * length_b
        if np.any(cross <= 0) or not np.isfinite(product).all():
            raise ValueError("Mean-value weights require nondegenerate reference cells.")
        half_angle = np.empty_like(cross)
        acute = dot >= 0
        half_angle[acute] = cross[acute] / (product[acute] + dot[acute])
        half_angle[~acute] = (product[~acute] - dot[~acute]) / cross[~acute]
        rows.extend((i, i))
        columns.extend((j, k))
        weights.extend((half_angle / length_a, half_angle / length_b))
    return coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(len(xy), len(xy)),
    ).tocsc()


def assemble_elastic_stiffness(
    xy: np.ndarray,
    cells: dict,
    collar: np.ndarray,
    pitch: float,
    *,
    radius_factor: float = 0.5,
    strength: float = 3.0,
    nu: float = 0.45,
    mode: str = "distance",
):
    """P1 plane-strain vector elasticity on virtual quad diagonals (0, 2)."""
    triangles = _virtual_triangles(cells)
    p = xy[triangles]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    twice = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if np.any(twice == 0):
        raise ValueError("A reference triangle is degenerate.")
    area = 0.5 * np.abs(twice)
    dx = (np.roll(p[:, :, 1], -1, axis=1) - np.roll(p[:, :, 1], -2, axis=1)) / twice[:, None]
    dy = (np.roll(p[:, :, 0], -2, axis=1) - np.roll(p[:, :, 0], -1, axis=1)) / twice[:, None]
    B = np.zeros((len(p), 3, 6))
    B[:, 0, 0::2], B[:, 1, 1::2] = dx, dy
    B[:, 2, 0::2], B[:, 2, 1::2] = dy, dx
    D = np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]]) / (
        (1 + nu) * (1 - 2 * nu)
    )
    if mode == "constant":
        E = np.ones(len(p))
    elif mode == "distance":
        distance = cKDTree(xy[collar]).query(p.mean(axis=1))[0]
        s = np.clip(1.0 - distance / (radius_factor * pitch), 0.0, 1.0)
        E = 1.0 + strength * s * s * (3.0 - 2.0 * s)
    elif mode == "area":
        E = np.clip(np.median(area) / area, 0.1, 1000.0)
    else:
        raise ValueError("mode must be 'constant', 'distance', or 'area'.")
    Ke = np.einsum("eai,ab,ebj,e->eij", B, D, B, area * E, optimize=True)
    dofs = (2 * triangles[:, :, None] + [0, 1]).reshape(-1, 6)
    K = coo_matrix(
        (
            Ke.ravel(),
            (np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel()),
        ),
        shape=(2 * len(xy), 2 * len(xy)),
    ).tocsc()
    return K


def _rbf_kernel(distance: np.ndarray, name: str) -> np.ndarray:
    if name == "rbf_tps":
        result = np.zeros_like(distance)
        positive = distance > 0
        result[positive] = distance[positive] ** 2 * np.log(distance[positive])
        return result
    t = distance / 3.0
    return np.maximum(1.0 - t, 0.0) ** 4 * (4.0 * t + 1.0)


def periodic_x_at_y(y: np.ndarray, curves: dict, name: str = "periodic_left") -> np.ndarray:
    """Evaluate exact CAD periodic boundary graph x(y) across spline segments."""
    y = np.asarray(y, dtype=float)
    result = np.empty_like(y)
    assigned = np.zeros(len(y), dtype=bool)
    names = curves.get("reference_spline_names") or (
        "inlet_spline",
        "convergent_spline",
        "divergent",
        "outlet_spline",
    )
    if all(key in curves for key in names) and "passage_reference" in curves:
        offset = float(curves[name][0, 0] - curves["passage_reference"][0, 0])
        for key in names:
            curve = curves[key]
            if isinstance(curve, BSpline):
                lo_t, hi_t = float(curve.t[curve.k]), float(curve.t[-curve.k - 1])
                endpoints = curve(np.array([lo_t, hi_t]))
            else:
                lo_t, hi_t = 0.0, 1.0
                endpoints = np.asarray(curve)[[0, -1]]
            upper, lower = float(endpoints[0, 1]), float(endpoints[1, 1])
            chosen = (~assigned) & (y <= upper + 1e-8) & (y >= lower - 1e-8)
            if not np.any(chosen):
                continue
            if isinstance(curve, BSpline):
                low = np.full(int(chosen.sum()), lo_t)
                high = np.full(int(chosen.sum()), hi_t)
                yc = y[chosen]
                for _ in range(44):
                    mid = 0.5 * (low + high)
                    before = curve(mid)[:, 1] > yc
                    low = np.where(before, mid, low)
                    high = np.where(before, high, mid)
                result[chosen] = curve(0.5 * (low + high))[:, 0] + offset
            else:
                fraction = (upper - y[chosen]) / (upper - lower)
                result[chosen] = (
                    endpoints[0, 0] + fraction * (endpoints[1, 0] - endpoints[0, 0]) + offset
                )
            assigned[chosen] = True
    if not assigned.all():
        rem = ~assigned
        poly = np.asarray(curves[name], dtype=float)
        result[rem] = np.interp(y[rem], poly[::-1, 1], poly[::-1, 0])
    return result


def identify_protected_collar(section: dict) -> np.ndarray:
    """Identify the blade wall + full inflation stack nodes to protect during deformation."""
    xy = np.asarray(section["xy"], dtype=float)
    wall_edges = section["boundaries"]["blade"]
    wall = np.unique(wall_edges)
    distance = cKDTree(xy[wall]).query(xy)[0]
    thickness = (
        section["profile"]["stack_thickness"] if section["profile"]["enabled"] else 0.0
    )
    outer = np.unique(
        np.concatenate(
            [edges.ravel() for name, edges in section["boundaries"].items() if name != "blade"]
        )
    )
    pts = xy[wall_edges]
    half_max_edge = 0.5 * float(np.max(np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)))
    required = float(np.hypot(thickness, half_max_edge)) if thickness else 0.0
    clearance = float(np.min(distance[outer]))
    if clearance <= required:
        raise ValueError(
            f"Insufficient sampled wall clearance to protect the full inflation stack "
            f"(clearance {clearance:.4g} <= required {required:.4g} at "
            f"{np.array2string(xy[outer[np.argmin(distance[outer])]], precision=4)}). "
            "Increase the blade gap/domain clearance or reduce the requested inflation thickness."
        )
    return np.flatnonzero(distance <= required)


def count_inverted_cells(xy: np.ndarray, cells: dict) -> tuple[int, np.ndarray | None]:
    """Count cells with any non-convex / inverted corner and return first centroid."""
    total_bad = 0
    first_loc = None
    for block in cells.values():
        if not len(block):
            continue
        p = xy[block]
        a = np.roll(p, -1, axis=1) - p
        b = np.roll(p, -2, axis=1) - np.roll(p, -1, axis=1)
        bad = np.any(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0] <= 0.0, axis=1)
        nb = int(bad.sum())
        if nb > 0 and first_loc is None:
            first_loc = p[bad].mean(axis=1)[0]
        total_bad += nb
    return total_bad, first_loc


def section_2d_skewness(xy: np.ndarray, cells: dict) -> tuple[float, float]:
    """Return ``(max_skewness, p99_skewness)`` for a 2D deformed section."""
    skews = []
    for kind, ideal in ((2, np.pi / 3.0), (3, np.pi / 2.0)):
        conn = cells.get(kind)
        if conn is None or not len(conn):
            continue
        pts = xy[conn]
        nv = conn.shape[1]
        angs = []
        for i in range(nv):
            v1 = pts[:, (i - 1) % nv] - pts[:, i]
            v2 = pts[:, (i + 1) % nv] - pts[:, i]
            denom = np.maximum(
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-18
            )
            angs.append(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)))
        ang = np.column_stack(angs)
        skews.append(
            np.maximum(
                (np.max(ang, axis=1) - ideal) / (np.pi - ideal),
                (ideal - np.min(ang, axis=1)) / ideal,
            )
        )
    all_s = np.concatenate(skews)
    return float(np.max(all_s)), float(np.percentile(all_s, 99))


def untangle_core(
    coordinates: np.ndarray,
    reference_xy: np.ndarray,
    cells: dict,
    free_nodes: np.ndarray,
    *,
    rings: int = 8,
    maxiter: int = 1000,
) -> tuple[np.ndarray, dict]:
    """Local Jacobian-deficit L-BFGS-B untangler (moves only free core nodes)."""
    t0 = perf_counter()
    corners = np.concatenate(
        [
            block[:, [j, (j + 1) % block.shape[1], (j + 2) % block.shape[1]]]
            for block in cells.values()
            if len(block)
            for j in range(block.shape[1])
        ]
    )

    def jacobian(points, triples):
        a = points[triples[:, 1]] - points[triples[:, 0]]
        b = points[triples[:, 2]] - points[triples[:, 0]]
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    original = coordinates.copy()
    result = coordinates.copy()
    bad = jacobian(result, corners) <= 0.0
    if not np.any(bad):
        return result, {"ran": False, "initial_bad": 0, "remaining_bad": 0, "elapsed_s": 0.0}

    region = np.unique(corners[bad])
    for _ in range(rings):
        region = np.unique(corners[np.isin(corners, region).any(axis=1)])
    movable = np.intersect1d(region, free_nodes)
    if not len(movable):
        return result, {
            "ran": True,
            "initial_bad": int(bad.sum()),
            "remaining_bad": int(bad.sum()),
            "error": "Prescribed cells inverted",
            "elapsed_s": perf_counter() - t0,
        }

    active = np.isin(corners, movable).any(axis=1)
    triples = corners[active]
    reference_j = jacobian(reference_xy, triples)

    points = original[triples]
    hessian_diag = np.zeros_like(result)
    for j in range(3):
        nxt, prv = (j + 1) % 3, (j + 2) % 3
        deriv = (
            np.column_stack(
                (
                    points[:, nxt, 1] - points[:, prv, 1],
                    points[:, prv, 0] - points[:, nxt, 0],
                )
            )
            / reference_j[:, None]
        )
        np.add.at(hessian_diag, triples[:, j], 2.0 * deriv**2)
    length_scale = 1.0 / np.sqrt(hessian_diag[movable] + 1e-10)
    reg = 1e-6

    def objective(values):
        disp = values.reshape(-1, 2) * length_scale
        result[movable] = original[movable] + disp
        deficit = np.maximum(0.0, 0.2 - jacobian(result, triples) / reference_j)
        val = float(np.sum(deficit**2) + reg * np.sum(disp**2))
        pts = result[triples]
        grad = np.zeros_like(result)
        coeff = -2.0 * deficit / reference_j
        for j in range(3):
            nxt, prv = (j + 1) % 3, (j + 2) % 3
            deriv = np.column_stack(
                (
                    pts[:, nxt, 1] - pts[:, prv, 1],
                    pts[:, prv, 0] - pts[:, nxt, 0],
                )
            )
            np.add.at(grad, triples[:, j], coeff[:, None] * deriv)
        return val, ((grad[movable] + 2.0 * reg * disp) * length_scale).ravel()

    class _EarlyStop(Exception):
        pass

    def callback(values):
        result[movable] = original[movable] + values.reshape(-1, 2) * length_scale
        if (
            np.isfinite(result).all()
            and np.min(jacobian(result, triples) / reference_j) >= 0.19
            and np.all(jacobian(result, corners) > 0.0)
        ):
            raise _EarlyStop()

    try:
        opt = minimize(
            objective,
            np.zeros(2 * len(movable)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "maxcor": 25, "maxls": 50, "ftol": 1e-15, "gtol": 1e-8},
            callback=callback,
        )
        objective(opt.x)
        nit = int(opt.nit)
    except _EarlyStop:
        nit = -1

    rem_bad = int(np.count_nonzero(jacobian(result, corners) <= 0.0))
    return result, {
        "ran": True,
        "initial_bad": int(bad.sum()),
        "remaining_bad": rem_bad,
        "movable_nodes": int(len(movable)),
        "nit": nit,
        "elapsed_s": round(perf_counter() - t0, 3),
    }


class SectionDeformer:
    """Pinned-boundary spanwise section deformer supporting PDE and RBF operators."""

    def __init__(
        self,
        method: str,
        section: dict,
        ref_curves: dict | None,
        pitch: float,
        *,
        background_mode: str = "periodic_guide",
        collar_mode: str = "scaled",
        sliding_boundaries: tuple[str, ...] = (),
        elastic_strength: float = 3.0,
        elastic_radius_factor: float = 0.5,
        elastic_nu: float = 0.45,
        rbf_ridge: float = 1e-12,
        untangle: bool = False,
    ):
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method {method!r}; choose from {ALL_METHODS}")
        if background_mode not in ("scale", "periodic_guide"):
            raise ValueError("background_mode must be 'scale' or 'periodic_guide'")
        if collar_mode not in ("scaled", "constant_chart_offset"):
            raise ValueError("collar_mode must be 'scaled' or 'constant_chart_offset'")
        if set(sliding_boundaries) - {"inlet", "outlet"}:
            raise ValueError("Tangential sliding is supported on inlet/outlet caps only.")

        if background_mode == "periodic_guide" and ref_curves is None:
            background_mode = "scale"

        t0 = perf_counter()
        self.method = method
        self.section = section
        self.ref_curves = ref_curves
        self.pitch = float(pitch)
        self.background_mode = background_mode
        self.collar_mode = collar_mode
        self.sliding_boundaries = tuple(sliding_boundaries)
        self.untangle = bool(untangle)

        self.xy = np.asarray(section["xy"], dtype=float)
        n_nodes = len(self.xy)
        self.collar = identify_protected_collar(section)
        boundary = np.unique(
            np.concatenate([edges.ravel() for edges in section["boundaries"].values()])
        )
        outer = np.unique(
            np.concatenate(
                [edges.ravel() for name, edges in section["boundaries"].items() if name != "blade"]
            )
        )
        self.fixed = np.union1d(boundary, self.collar)
        self.free = np.setdiff1d(np.arange(n_nodes), self.fixed)

        if self.sliding_boundaries:
            anchored_outer = np.unique(
                np.concatenate(
                    [
                        edges.ravel()
                        for name, edges in section["boundaries"].items()
                        if name != "blade" and name not in self.sliding_boundaries
                    ]
                )
            )
            self.fixed_x = np.union1d(self.collar, anchored_outer)
            self.free_x = np.setdiff1d(np.arange(n_nodes), self.fixed_x)
        else:
            self.fixed_x = self.fixed
            self.free_x = self.free

        # Precompute reference pitchwise fraction for periodic_guide background
        if background_mode == "periodic_guide":
            left_ref = periodic_x_at_y(self.xy[:, 1], ref_curves, "periodic_left")
            self.pitch_fraction = (self.xy[:, 0] - left_ref) / self.pitch
        else:
            self.pitch_fraction = None

        # Precompute nearest blade-wall point for constant_chart_offset collar mode
        if collar_mode == "constant_chart_offset":
            wall = np.unique(section["boundaries"]["blade"])
            _, idx = cKDTree(self.xy[wall]).query(self.xy[self.collar])
            self._collar_wall_xy = self.xy[wall[idx]]
            self._collar_offset = self.xy[self.collar] - self._collar_wall_xy
        else:
            self._collar_wall_xy = None
            self._collar_offset = None

        self.setup_info: dict = {
            "method": method,
            "background_mode": background_mode,
            "collar_mode": collar_mode,
            "n_nodes": int(n_nodes),
            "n_collar": int(len(self.collar)),
            "n_fixed": int(len(self.fixed)),
            "n_free": int(len(self.free)),
        }

        self.factor = None
        self.coupling = None
        self.tangential = None
        self._rbf_factor_x = None
        self._rbf_controls_x = None
        self._rbf_eval_x = None
        self._rbf_locs_x = None
        self._rbf_coords_free_x = None

        if method == "inv_dist":
            edges = _extract_edges(section)
            w = 1.0 / np.sum((self.xy[edges[:, 1]] - self.xy[edges[:, 0]]) ** 2, axis=1)
            adj = coo_matrix(
                (np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                shape=(n_nodes, n_nodes),
            ).tocsc()
            K = diags(np.asarray(adj.sum(1)).ravel()) - adj
            self.factor = splu(K[self.free][:, self.free].tocsc()) if len(self.free) else None
            self.coupling = K[self.free][:, self.fixed].tocsc()
            if self.sliding_boundaries:
                fx = splu(K[self.free_x][:, self.free_x].tocsc()) if len(self.free_x) else None
                self.tangential = (self.fixed_x, self.free_x, fx, K[self.free_x][:, self.fixed_x].tocsc())
        elif method in ("harmonic", "biharmonic"):
            adj = mean_value_adjacency(self.xy, section["cells"])
            deg = np.asarray(adj.sum(1)).ravel()
            K = diags(deg) - adj
            if method == "biharmonic":
                L = diags(1.0 / deg) @ K
                K = (L.T @ L).tocsc()
            self.factor = splu(K[self.free][:, self.free].tocsc()) if len(self.free) else None
            self.coupling = K[self.free][:, self.fixed].tocsc()
            if self.sliding_boundaries:
                fx = splu(K[self.free_x][:, self.free_x].tocsc()) if len(self.free_x) else None
                self.tangential = (self.fixed_x, self.free_x, fx, K[self.free_x][:, self.fixed_x].tocsc())
        elif method in ("elastic", "elastic_uniform"):
            K = assemble_elastic_stiffness(
                self.xy,
                section["cells"],
                self.collar,
                self.pitch,
                radius_factor=elastic_radius_factor,
                strength=elastic_strength,
                nu=elastic_nu,
                mode="distance" if method == "elastic" else "constant",
            )
            fixed_mask = np.zeros((n_nodes, 2), dtype=bool)
            fixed_mask[self.fixed_x, 0] = True
            fixed_mask[self.fixed, 1] = True
            self.fixed_dofs = np.flatnonzero(fixed_mask.ravel())
            self.free_dofs = np.flatnonzero(~fixed_mask.ravel())
            self.factor = (
                splu(K[self.free_dofs][:, self.free_dofs].tocsc())
                if len(self.free_dofs)
                else None
            )
            self.coupling = K[self.free_dofs][:, self.fixed_dofs].tocsc()
        else:
            mesh_edges = _extract_edges(section)
            fixed_edge = np.isin(mesh_edges, self.fixed)
            crossing = fixed_edge.any(1) & (~fixed_edge).any(1)
            front = np.unique(mesh_edges[crossing][fixed_edge[crossing]])
            coords = (self.xy - self.xy.mean(axis=0)) / self.pitch

            def _build_rbf(ctrl_nodes, eval_nodes):
                locs = coords[ctrl_nodes]
                poly = np.column_stack((np.ones(len(locs)), locs))
                m_cnt = len(locs)
                mat = np.zeros((m_cnt + 3, m_cnt + 3), dtype=float)
                mat[:-3, :-3] = _rbf_kernel(cdist(locs, locs), method)
                mat[np.arange(m_cnt), np.arange(m_cnt)] += rbf_ridge
                mat[:-3, -3:] = poly
                mat[-3:, :-3] = poly.T
                fac = lu_factor(mat, check_finite=False)
                c_eval = coords[eval_nodes]
                if len(eval_nodes) * (m_cnt + 3) * 8 <= 320 * 1024**2:
                    ev = np.column_stack(
                        (
                            _rbf_kernel(cdist(c_eval, locs), method),
                            np.ones(len(eval_nodes)),
                            c_eval,
                        )
                    )
                else:
                    ev = None
                return fac, locs, c_eval, ev

            self.controls = np.union1d(front, outer)
            if not len(self.controls):
                self.controls = self.fixed
            self.factor, self._rbf_locs, self._rbf_coords_free, self.evaluation = _build_rbf(
                self.controls, self.free
            )
            self.setup_info["eval_mib"] = (
                round(self.evaluation.nbytes / 1024**2, 2) if self.evaluation is not None else 0.0
            )
            self.setup_info["n_controls"] = int(len(self.controls))

            if self.sliding_boundaries:
                fixed_x_edge = np.isin(mesh_edges, self.fixed_x)
                crossing_x = fixed_x_edge.any(1) & (~fixed_x_edge).any(1)
                front_x = np.unique(mesh_edges[crossing_x][fixed_x_edge[crossing_x]])
                ctrl_x = np.union1d(front_x, anchored_outer)
                if len(ctrl_x) < 3:
                    ctrl_x = self.fixed_x
                self._rbf_controls_x = ctrl_x
                (
                    self._rbf_factor_x,
                    self._rbf_locs_x,
                    self._rbf_coords_free_x,
                    self._rbf_eval_x,
                ) = _build_rbf(ctrl_x, self.free_x)

        self.setup_info["setup_s"] = round(perf_counter() - t0, 4)

    def _eval_rbf(self, factor, controls, locs, eval_mat, coords_free, rhs_vals):
        rhs = np.zeros((len(controls) + 3, rhs_vals.shape[1]), dtype=float)
        rhs[:-3] = rhs_vals
        coeff = lu_solve(factor, rhs, check_finite=False)
        if eval_mat is not None:
            return eval_mat @ coeff
        c_w, c_p = coeff[:-3], coeff[-3:]
        out = np.empty((len(coords_free), rhs_vals.shape[1]), dtype=float)
        chunk = 4096
        for start in range(0, len(coords_free), chunk):
            end = min(start + chunk, len(coords_free))
            sub = coords_free[start:end]
            phi = _rbf_kernel(cdist(sub, locs), self.method)
            out[start:end] = phi @ c_w + c_p[0] + sub @ c_p[1:]
        return out

    def build_background_and_target(
        self,
        scale: float,
        target_curves: dict,
        corresponding_boundary_fn,
        collar_target: np.ndarray | None = None,
        *,
        offset=(0.0, 0.0),
        wall_move: np.ndarray | None = None,
        periodic_shift: np.ndarray | None = None,
        reference_curves: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build ``(q_bg, q_target)`` for a span section."""
        off = np.asarray(offset, dtype=float)
        ref = self.ref_curves if reference_curves is None else reference_curves
        if self.background_mode == "scale":
            bg = self.xy * scale + off
        else:
            bg = self.xy.copy()
            bg[:, 1] = self.xy[:, 1] * scale + off[1]
            bg[:, 0] = (
                periodic_x_at_y(bg[:, 1], target_curves, "periodic_left")
                + self.pitch_fraction * self.pitch
            )

        target = bg.copy()
        if collar_target is not None:
            target[self.collar] = collar_target
        elif self.collar_mode == "scaled":
            target[self.collar] = self.xy[self.collar] * scale + off
        else:
            target[self.collar] = self._collar_wall_xy * scale + self._collar_offset + off

        if wall_move is not None:
            target[self.collar] += wall_move[self.collar]

        for name, edges in self.section["boundaries"].items():
            if name != "blade":
                ids = np.unique(edges)
                target[ids] = corresponding_boundary_fn(
                    self.xy[ids], name, ref, target_curves
                )

        if periodic_shift is not None:
            target += periodic_shift
        return bg, target

    def deform(
        self,
        scale: float,
        target_curves: dict,
        corresponding_boundary_fn,
        collar_target: np.ndarray | None = None,
        *,
        offset=(0.0, 0.0),
        wall_move: np.ndarray | None = None,
        periodic_shift: np.ndarray | None = None,
        reference_curves: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Deform the reference section to ``scale`` / ``target_curves``."""
        off = np.asarray(offset, dtype=float)
        if (
            np.isclose(scale, 1.0, rtol=1e-12, atol=1e-12)
            and collar_target is None
            and not np.any(off)
            and wall_move is None
            and periodic_shift is None
        ):
            return self.xy.copy(), {"solve_s": 0.0, "n_inverted": 0, "untangle": None}

        t0 = perf_counter()
        bg, target = self.build_background_and_target(
            scale,
            target_curves,
            corresponding_boundary_fn,
            collar_target=collar_target,
            offset=off,
            wall_move=wall_move,
            periodic_shift=periodic_shift,
            reference_curves=reference_curves,
        )
        q = bg.copy()

        if self.method.startswith("rbf_"):
            if self.sliding_boundaries and self._rbf_factor_x is not None:
                if len(self.free):
                    dy = self._eval_rbf(
                        self.factor,
                        self.controls,
                        self._rbf_locs,
                        self.evaluation,
                        self._rbf_coords_free,
                        (target[self.controls, 1] - bg[self.controls, 1])[:, None],
                    )
                    q[self.free, 1] += dy[:, 0]
                if len(self.free_x):
                    dx = self._eval_rbf(
                        self._rbf_factor_x,
                        self._rbf_controls_x,
                        self._rbf_locs_x,
                        self._rbf_eval_x,
                        self._rbf_coords_free_x,
                        (target[self._rbf_controls_x, 0] - bg[self._rbf_controls_x, 0])[:, None],
                    )
                    q[self.free_x, 0] += dx[:, 0]
                q[self.fixed_x, 0] = target[self.fixed_x, 0]
                q[self.fixed, 1] = target[self.fixed, 1]
            else:
                if len(self.free):
                    q[self.free] += self._eval_rbf(
                        self.factor,
                        self.controls,
                        self._rbf_locs,
                        self.evaluation,
                        self._rbf_coords_free,
                        target[self.controls] - bg[self.controls],
                    )
                q[self.fixed] = target[self.fixed]
        elif self.method.startswith("elastic"):
            delta_full = (target - bg).ravel()
            sol = delta_full.copy()
            if self.factor is not None:
                sol[self.free_dofs] = self.factor.solve(-self.coupling @ delta_full[self.fixed_dofs])
            q = bg + sol.reshape(-1, 2)
            q[self.fixed_x, 0] = target[self.fixed_x, 0]
            q[self.fixed, 1] = target[self.fixed, 1]
        else:
            delta = target[self.fixed] - bg[self.fixed]
            if self.factor is not None:
                q[self.free] += self.factor.solve(-self.coupling @ delta)
            q[self.fixed] = target[self.fixed]
            if self.tangential is not None:
                fixed_x, free_x, factor_x, coupling_x = self.tangential
                if factor_x is not None:
                    dx_prescribed = q[fixed_x, 0] - bg[fixed_x, 0]
                    q[free_x, 0] = bg[free_x, 0] + factor_x.solve(-coupling_x @ dx_prescribed)

        solve_s = perf_counter() - t0

        n_inv, first_loc = count_inverted_cells(q, self.section["cells"])
        untangle_info = None
        if n_inv > 0 and self.untangle:
            q, untangle_info = untangle_core(q, self.xy, self.section["cells"], self.free)
            n_inv, first_loc = count_inverted_cells(q, self.section["cells"])

        per_err = float(
            np.max(
                np.linalg.norm(
                    q[self.section["slave"]] - q[self.section["master"]] - [self.pitch, 0.0],
                    axis=1,
                )
            )
        )
        s_max, s_p99 = section_2d_skewness(q, self.section["cells"])
        return q, {
            "solve_s": round(solve_s, 4),
            "n_inverted": int(n_inv),
            "first_inv_loc": None if first_loc is None else np.round(first_loc, 2).tolist(),
            "periodic_err_mm": per_err,
            "skew_max": round(s_max, 4),
            "skew_p99": round(s_p99, 4),
            "untangle": untangle_info,
        }


class SeamlessPeriodicDeformer:
    """Seamless periodic-coupled P1 elasticity or mean-value harmonic deformer.

    Every slave node on ``periodic_right`` is algebraically tied to its master
    partner on ``periodic_left`` (``d_slave == d_master``), preserving
    ``q_slave - q_master == [pitch, 0]`` to machine precision while allowing the
    periodic boundary and interior core to relax together as one continuous
    minimum-energy periodic field.
    """

    def __init__(
        self,
        method: str,
        section: dict,
        pitch: float,
        *,
        free_periodic_y: bool = True,
        elastic_strength: float = 3.0,
        elastic_radius_factor: float = 0.5,
        elastic_nu: float = 0.45,
        mode: str = "distance",
    ):
        t0 = perf_counter()
        self.method = method
        self.section = section
        self.pitch = float(pitch)
        self.free_periodic_y = bool(free_periodic_y)

        self.xy = np.asarray(section["xy"], dtype=float)
        n_nodes = len(self.xy)
        self.collar = identify_protected_collar(section)
        self.master = np.asarray(section["master"], dtype=int)
        self.slave = np.asarray(section["slave"], dtype=int)
        inlet_nodes = np.unique(section["boundaries"]["inlet"])
        outlet_nodes = np.unique(section["boundaries"]["outlet"])
        cap_nodes = np.union1d(inlet_nodes, outlet_nodes)

        slave_to_master = dict(zip(self.slave.tolist(), self.master.tolist()))
        canon_node = np.arange(n_nodes, dtype=int)
        for s_id, m_id in slave_to_master.items():
            canon_node[s_id] = m_id

        unique_nodes, inv_map = np.unique(canon_node, return_inverse=True)
        n_red = len(unique_nodes)
        self.n_red = n_red
        self.inv_map = inv_map

        P_node = coo_matrix(
            (np.ones(n_nodes), (np.arange(n_nodes), inv_map)), shape=(n_nodes, n_red)
        ).tocsc()

        rows_v = np.concatenate([2 * np.arange(n_nodes), 2 * np.arange(n_nodes) + 1])
        cols_v = np.concatenate([2 * inv_map, 2 * inv_map + 1])
        P_vec = coo_matrix(
            (np.ones(2 * n_nodes), (rows_v, cols_v)), shape=(2 * n_nodes, 2 * n_red)
        ).tocsc()
        self.P_vec = P_vec

        fixed_x = np.zeros(n_red, dtype=bool)
        fixed_y = np.zeros(n_red, dtype=bool)
        fixed_x[inv_map[self.collar]] = True
        fixed_y[inv_map[self.collar]] = True
        fixed_y[inv_map[cap_nodes]] = True
        if not free_periodic_y:
            fixed_y[inv_map[self.master]] = True

        self.fixed_dofs = np.flatnonzero(np.column_stack((fixed_x, fixed_y)).ravel())
        self.free_dofs = np.flatnonzero(~np.column_stack((fixed_x, fixed_y)).ravel())

        if method in ("elastic", "elastic_uniform"):
            K_full = assemble_elastic_stiffness(
                self.xy,
                section["cells"],
                self.collar,
                self.pitch,
                radius_factor=elastic_radius_factor,
                strength=elastic_strength,
                nu=elastic_nu,
                mode=mode if method == "elastic" else "constant",
            )
            K_red = (P_vec.T @ K_full @ P_vec).tocsc()
            self.is_vector = True
        elif method == "harmonic":
            adj = mean_value_adjacency(self.xy, section["cells"])
            deg = np.asarray(adj.sum(1)).ravel()
            K_scalar = diags(deg) - adj
            K_red_s = (P_node.T @ K_scalar @ P_node).tocsc()
            rows_s, cols_s = K_red_s.nonzero()
            vals_s = np.asarray(K_red_s[rows_s, cols_s]).ravel()
            K_red = coo_matrix(
                (
                    np.r_[vals_s, vals_s],
                    (np.r_[2 * rows_s, 2 * rows_s + 1], np.r_[2 * cols_s, 2 * cols_s + 1]),
                ),
                shape=(2 * n_red, 2 * n_red),
            ).tocsc()
            self.is_vector = True
        else:
            raise ValueError(
                "SeamlessPeriodicDeformer supports 'elastic', 'elastic_uniform', 'harmonic'"
            )

        self.factor = (
            splu(K_red[self.free_dofs][:, self.free_dofs].tocsc())
            if len(self.free_dofs)
            else None
        )
        self.coupling = K_red[self.free_dofs][:, self.fixed_dofs].tocsc()
        self.setup_s = round(perf_counter() - t0, 4)

    def deform(
        self,
        scale: float,
        bg_xy: np.ndarray | None = None,
        *,
        offset=(0.0, 0.0),
    ) -> tuple[np.ndarray, dict]:
        """Solve seamless periodic deformation for conformal scale ``scale``."""
        off = np.asarray(offset, dtype=float)
        if np.isclose(scale, 1.0, rtol=1e-12, atol=1e-12) and not np.any(off):
            return self.xy.copy(), {"solve_s": 0.0, "n_inverted": 0, "skew_max": 0.0, "skew_p99": 0.0}

        t0 = perf_counter()
        if bg_xy is None:
            bg = np.column_stack((self.xy[:, 0] + off[0], self.xy[:, 1] * scale + off[1]))
        else:
            bg = bg_xy.copy()

        d_red = np.zeros(2 * self.n_red, dtype=float)
        collar_red = self.inv_map[self.collar]
        collar_target = self.xy[self.collar] * scale + off
        collar_delta = collar_target - bg[self.collar]
        d_red[2 * collar_red] = collar_delta[:, 0]
        d_red[2 * collar_red + 1] = collar_delta[:, 1]

        if self.factor is not None:
            rhs = -self.coupling @ d_red[self.fixed_dofs]
            d_red[self.free_dofs] = self.factor.solve(rhs)

        d_full = (self.P_vec @ d_red).reshape(-1, 2)
        q = bg + d_full
        q[self.collar] = collar_target
        solve_s = perf_counter() - t0

        n_inv, first_loc = count_inverted_cells(q, self.section["cells"])
        per_err = float(
            np.max(np.linalg.norm(q[self.slave] - q[self.master] - [self.pitch, 0.0], axis=1))
        )
        s_max, s_p99 = section_2d_skewness(q, self.section["cells"])
        return q, {
            "solve_s": round(solve_s, 4),
            "n_inverted": int(n_inv),
            "first_inv_loc": None if first_loc is None else np.round(first_loc, 2).tolist(),
            "periodic_err_mm": per_err,
            "skew_max": round(s_max, 4),
            "skew_p99": round(s_p99, 4),
        }
