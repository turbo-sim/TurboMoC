"""
05_contour_plot.py -- offline plots from the saved Fluent case+data.
Restores archived Fluent state when needed, then reads fluid_domain.cas.h5
(+ matching .dat.h5). PyVista exposes Fluent's raw
solver variables (SV_*) as CELL data, not friendly names, so we map them here.

Two rendering backends:
  --backend pyvista (default)  interactive 3D-style VTK view, good for exploring
  --backend matplotlib         static, camera-ready figure: precise crops, vector
                                (PDF/SVG) export, panel labels -- for papers/reports

    python 05_contour_plot.py                       # pressure, from --case-dir (default 01_baseline)
    python 05_contour_plot.py --list-fields          # see every plottable field name and exit
    python 05_contour_plot.py --case-dir case_7      # a specific DOE case
    python 05_contour_plot.py --field velocity       # |V| (computed from SV_U,SV_V)
    python 05_contour_plot.py --field density_gradient  # schlieren-like shock/expansion-front view
    python 05_contour_plot.py --field pressure --screenshot p.png
    python 05_contour_plot.py --field pressure --periodic-copies 3  # 3 adjacent passages, periodicity check
    python 05_contour_plot.py --save-vtk fields.vtu # bank a VTK with friendly names
    python 05_contour_plot.py --case path/to/fluid_domain.cas.h5  # explicit path override
    python countour_post_processing.py --case-name case_symmetric_TE_2  # a folder under cases/

    python 05_contour_plot.py --field density_gradient --periodic-copies 3 \\
        --backend matplotlib --extent -0.02 0.10 -0.05 0.02 --no-axes \\
        --cmap inferno --panel-label "(e)" --mpl-out figure.pdf
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pyvista as pv

import sys

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT / "pyfluent_pipeline_scripts"
sys.path.insert(0, str(PIPELINE_DIR))


HERE = ROOT
CASES_DIR = Path(__file__).resolve().parent / "cases"

# Fluent raw solver var -> friendly name
SV = {
    "SV_P": "pressure",
    "SV_DENSITY": "density",
    "SV_U": "x_velocity",
    "SV_V": "y_velocity",
    "SV_K": "tke",
    "SV_O": "omega",
    "SV_MU_LAM": "viscosity_lam",
    "SV_MU_T": "viscosity_turb",
    "SV_WALL_DIST": "wall_distance",
}


MACH_POLYNOMIAL_VARIABLES = ("density", "viscosity", "speed_of_sound", "void_fraction", "vapor_quality")


def load(case):
    mesh = pv.read(str(case))
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    # add friendly-named copies of whatever is present
    for raw, nice in SV.items():
        if raw in mesh.array_names and nice not in mesh.array_names:
            mesh[nice] = mesh[raw]
    # derived: velocity magnitude
    if "x_velocity" in mesh.array_names and "y_velocity" in mesh.array_names:
        mesh["velocity"] = np.hypot(mesh["x_velocity"], mesh["y_velocity"])
    # derived: density-gradient magnitude (schlieren-like -- highlights shock/expansion
    # fronts in the barotropic two-phase flow). compute_derivative() works directly on
    # the SV_* cell data here (verified: no point-data conversion needed).
    if "density" in mesh.array_names:
        grad = mesh.compute_derivative(scalars="density", gradient=True)
        mesh["density_gradient"] = np.linalg.norm(grad["gradient"], axis=1)
    return mesh


def periodic_translation_m(case_dir):
    """Periodic translation vector (metres), master(periodic_right) -> slave(periodic_left).

    Legacy geometry_doe cases store it in domain_boundaries.json (mm). cases/<name>
    folders store the 2D pitch in output/fluent/setup_summary.json; the 2D workflow
    pairs periodic_left with periodic_right one pitch along +x, so the translation
    is (-pitch, 0).
    """
    case_path = Path(case_dir)
    if not case_path.is_absolute():
        case_path = HERE / "geometry_doe" / case_path
    bnd_path = case_path / "domain_boundaries.json"
    if bnd_path.is_file():
        per = json.loads(bnd_path.read_text())["periodic"]
        return np.array(per["translation"], dtype=float) * 1e-3
    summary_path = case_path / "output" / "fluent" / "setup_summary.json"
    pitch_m = float(json.loads(summary_path.read_text())["pitch_m"])
    return np.array([-pitch_m, 0.0])


def add_mach_field(mesh, case_dir):
    """Barotropic Mach = velocity / speed_of_sound(pressure).

    "barotropic_mach" only exists as a live Fluent named expression, so it is never
    written into the exported .dat.h5 and PyVista can't see it directly. This re-solves
    the barotropic EOS with the inputs recorded in the case's output/verification.json
    and evaluates its fitted speed-of-sound polynomial at this mesh's "pressure" field.
    """
    import barotropy as bpy

    if "velocity" not in mesh.array_names or "pressure" not in mesh.array_names:
        raise SystemExit("need 'velocity' and 'pressure' fields to derive 'mach'")

    verification_path = Path(case_dir) / "output" / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    operating = verification["case_operating_conditions"]
    settings = verification["barotropic"]
    if operating.get("inlet_property_pair") != "PQ_INPUTS":
        raise SystemExit(
            f"Unsupported inlet pair {operating.get('inlet_property_pair')!r}; expected PQ_INPUTS"
        )
    fluid_name, backend = operating["fluid_name"], operating["backend"]
    p_in = float(operating["inlet_property_1"])
    q_in = float(operating["inlet_property_2"])

    fluid = bpy.Fluid(name=fluid_name, backend=backend)
    state_in = fluid.get_state(bpy.PQ_INPUTS, p_in, q_in)
    model = bpy.BarotropicModel(
        fluid_name=fluid_name, backend=backend,
        p_in=p_in, rho_in=state_in.rho,
        p_out=p_in / float(settings["pressure_ratio"]),
        efficiency=settings["efficiency"], calculation_type=settings["calculation_type"],
        ODE_solver=settings["ODE_solver"], ODE_tolerance=settings["ODE_tolerance"],
        polynomial_degree=settings["polynomial_degree"],
        polynomial_variables=list(MACH_POLYNOMIAL_VARIABLES),
    )
    print("[05] re-solving barotropic EOS to get speed_of_sound(pressure) for the Mach field...")
    model.solve()
    model.fit_polynomials()

    a = model.poly_fitter.evaluate_polynomial(mesh["pressure"], "speed_of_sound", print_warning=False)
    mesh["speed_of_sound"] = a
    mesh["mach"] = mesh["velocity"] / a
    return mesh


# Sequential, perceptually-uniform default per field family -- never a rainbow map
# (matplotlib's turbo/jet aren't perceptually uniform; viridis/inferno/magma are).
DEFAULT_CMAP = {
    "density_gradient": "inferno",   # schlieren-style: dark background, bright fronts
    "mach": "viridis",
    "pressure": "viridis",
}


def _cell_polygons(mesh, field):
    """Actual 2D cell polygons + per-cell values (NOT a re-triangulation of
    scattered cell centers). tripcolor()'s auto-Delaunay over cell-center points
    doesn't know this mesh's real (highly anisotropic boundary-layer) cell
    connectivity, so it draws spurious sliver-triangle streaks across the domain.
    Rendering the true cells via PolyCollection matches PyVista's own native
    rendering exactly, with no interpolation artifacts."""
    values = np.asarray(mesh.cell_data[field], dtype=float)
    polys = [mesh.get_cell(i).points[:, :2] for i in range(mesh.n_cells)]
    return polys, values


def plot_matplotlib(mesh, field, case_dir, out, periodic_copies=1, extent=None,
                     cmap=None, dpi=300, no_axes=False, panel_label=None, figsize=None,
                     log_scale=False, vmin_pct=1.0, vmax_pct=99.0):
    """Static, camera-ready figure via matplotlib PolyCollection over the mesh's
    actual cell polygons -- precise --extent crop, vector (PDF/SVG) export, panel
    labels: what PyVista's interactive 3D viewer isn't built for.

    Color range is percentile-clipped (default 1st-99th), not raw min/max: fields
    like density_gradient span orders of magnitude with a handful of extreme
    single-cell outliers (e.g. a singular corner), and a linear min/max scale
    crushes everything else near-black. --log-scale is the more standard
    convention for a true numerical-schlieren look on such fields.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.collections import PolyCollection

    cmap = cmap or DEFAULT_CMAP.get(field, "viridis")

    # Crop with the actual mesh BEFORE extracting per-cell polygons (not after) --
    # iterating every one of ~1.4M cells in Python is slow; a tight passage-only
    # --extent crop first cuts that down by 10-50x, which is the point of this
    # backend anyway (a whole-domain publication figure is unusual).
    render_mesh = mesh
    if extent:
        xmin, xmax, ymin, ymax = extent
        render_mesh = mesh.clip_box((xmin, xmax, ymin, ymax, -1e6, 1e6), invert=False)
        if render_mesh.n_cells == 0:
            raise SystemExit(f"--extent {extent} contains no cells")

    polys = [render_mesh.get_cell(i).points[:, :2] for i in range(render_mesh.n_cells)]
    values = np.asarray(render_mesh.cell_data[field], dtype=float)

    if log_scale:
        floor = values[values > 0].min() if (values > 0).any() else 1e-12
        norm = LogNorm(vmin=max(floor, np.percentile(values, vmin_pct)),
                        vmax=np.percentile(values, vmax_pct))
    else:
        vmin, vmax = np.percentile(values, [vmin_pct, vmax_pct])
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=figsize or (6, 5), dpi=dpi)

    offsets = [(0.0, 0.0)]
    if periodic_copies > 1:
        pitch_vec = -periodic_translation_m(case_dir)  # +pitch = -translation
        n = periodic_copies
        offsets = [(k * pitch_vec[0], k * pitch_vec[1]) for k in range(-(n // 2), n - n // 2)]

    pc = None
    for dx, dy in offsets:
        shifted = [p + [dx, dy] for p in polys] if (dx, dy) != (0.0, 0.0) else polys
        pc = PolyCollection(
            shifted,
            cmap=cmap,
            norm=norm,
        )
        pc.set_array(values)
        ax.add_collection(pc)

    ax.set_aspect("equal")
    if extent:
        xmin, xmax, ymin, ymax = extent
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    else:
        ax.autoscale_view()

    if no_axes:
        ax.set_axis_off()
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        cb = fig.colorbar(pc, ax=ax, shrink=0.85)
        cb.set_label(field)

    if panel_label:
        ax.text(0.03, 0.06, panel_label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", color="white", ha="left", va="bottom")

    fig.tight_layout(pad=0.2 if no_axes else 1.0)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.02 if no_axes else 0.1)
    print(f"wrote {out}")
    plt.close(fig)


def _restore_case(case_dir):
    from run_case import restore_case_state

    case_path = Path(case_dir)
    if restore_case_state(case_path):
        print(f"[05] restored archived state in {case_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", default=os.environ.get("PIPELINE_CASE_DIR", "01_baseline"),
                     help="Case folder name under geometry_doe/ (default: 01_baseline)")
    ap.add_argument("--case", default=None,
                     help="Explicit path to a fluid_domain.cas.h5 file (overrides --case-dir if given)")
    ap.add_argument("--case-name", default=None,
                     help="Case folder under cases/ (e.g. case_symmetric_TE_2); reads "
                          "output/fluent/fluid_domain.cas.h5 from it")
    ap.add_argument("--field", default="pressure",
                     help="Field to contour, e.g. pressure, density, velocity, density_gradient, mach, "
                          "speed_of_sound, tke, omega, viscosity_lam, viscosity_turb, wall_distance")
    ap.add_argument("--list-fields", action="store_true",
                     help="Print every plottable field name for this case and exit")
    ap.add_argument("--periodic-copies", type=int, default=1,
                     help="Plot N adjacent passages side by side (e.g. 3), shifted by the case's "
                          "periodic translation, to visually check periodicity across blade passages")
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--save-vtk", default=None)
    ap.add_argument("--backend", choices=["pyvista", "matplotlib"], default="pyvista",
                     help="pyvista: interactive 3D-style view (default). matplotlib: static "
                          "camera-ready figure (precise --extent crop, vector PDF/SVG export)")
    ap.add_argument("--mpl-out", default=None,
                     help="Output path for --backend matplotlib, e.g. figure.pdf/.svg/.png (required). "
                          "Relative paths are written into the --case-name folder")
    ap.add_argument("--extent", type=float, nargs=4, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                     help="Crop the matplotlib figure to this rectangle, in metres (e.g. cut out just "
                          "the blade passage instead of the whole domain incl. inlet/outlet extensions)")
    ap.add_argument("--cmap", default=None,
                     help="Matplotlib colormap (default: inferno for density_gradient, viridis otherwise)")
    ap.add_argument("--no-axes", action="store_true",
                     help="Hide axes/box/colorbar for a clean schlieren-style figure (matplotlib backend)")
    ap.add_argument("--panel-label", default=None, help='e.g. "(e)" -- drawn in the lower-left corner')
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--log-scale", action="store_true",
                     help="Log-scale color mapping (matplotlib backend) -- the standard convention for "
                          "a true numerical-schlieren look on density_gradient (needs positive values)")
    ap.add_argument("--vmin-pct", type=float, default=1.0,
                     help="Lower percentile for the color range (matplotlib backend, default 1)")
    ap.add_argument("--vmax-pct", type=float, default=99.0,
                     help="Upper percentile for the color range (matplotlib backend, default 99)")
    args = ap.parse_args()

    case_path = Path(args.case) if args.case else (
        HERE / "geometry_doe" / args.case_dir / "fluid_domain.cas.h5"
    )
    if args.case_name:
        if args.case:
            raise SystemExit("--case-name cannot be combined with --case")
        case_path = CASES_DIR / args.case_name / "output" / "fluent" / "fluid_domain.cas.h5"
        if not case_path.is_file():
            available = sorted(p.name for p in CASES_DIR.iterdir() if p.is_dir())
            raise SystemExit(f"{case_path} not found. Available cases: {available}")
    else:
        _restore_case(case_path.parent)
    case_root = CASES_DIR / args.case_name if args.case_name else case_path.parent
    print(f"[05] loading {case_path}")
    mesh = load(case_path)

    print("fields available:", sorted(mesh.array_names))

    if args.list_fields:
        print("derived on request (barotropic re-solve): mach, speed_of_sound")
        return

    # mach/speed_of_sound aren't in the raw case+data -- only derived on request, since
    # it costs an extra barotropic-EOS solve (see add_mach_field()).
    if args.field in ("mach", "speed_of_sound"):
        mesh = add_mach_field(mesh, case_root)

    if args.save_vtk:
        mesh.save(args.save_vtk)
        print(f"wrote {args.save_vtk}")

    if args.field not in mesh.array_names:
        raise SystemExit(f"'{args.field}' not available. Pick one of: "
                         f"{sorted(mesh.array_names)}")

    if args.backend == "matplotlib":
        if not args.mpl_out:
            raise SystemExit("--backend matplotlib needs --mpl-out <path.png/.pdf/.svg>")
        mpl_out = Path(args.mpl_out)
        if args.case_name and not mpl_out.is_absolute():
            mpl_out = case_root / mpl_out
        plot_matplotlib(mesh, args.field, case_root, mpl_out,
                         periodic_copies=args.periodic_copies, extent=args.extent,
                         cmap=args.cmap, dpi=args.dpi, no_axes=args.no_axes,
                         panel_label=args.panel_label, log_scale=args.log_scale,
                         vmin_pct=args.vmin_pct, vmax_pct=args.vmax_pct)
        return

    p = pv.Plotter(off_screen=bool(args.screenshot))

    if args.periodic_copies > 1:
        # +pitch = -translation (translation maps periodic_right -> periodic_left = -pitch)
        pitch_vec = np.append(-periodic_translation_m(case_root), 0.0)
        n = args.periodic_copies
        offsets = range(-(n // 2), n - n // 2)  # e.g. n=3 -> [-1, 0, 1]
        clim = mesh.get_data_range(args.field)  # shared color scale across copies
        for i, k in enumerate(offsets):
            copy = mesh.translate(k * pitch_vec, inplace=False)
            p.add_mesh(copy, scalars=args.field, cmap="turbo", clim=clim,
                       show_scalar_bar=(i == 0), scalar_bar_args={"title": args.field})
    else:
        p.add_mesh(mesh, scalars=args.field, cmap="turbo",
                   scalar_bar_args={"title": args.field})

    p.view_xy()
    if args.screenshot:
        p.screenshot(args.screenshot); print(f"wrote {args.screenshot}")
    else:
        p.show()


if __name__ == "__main__":
    main()