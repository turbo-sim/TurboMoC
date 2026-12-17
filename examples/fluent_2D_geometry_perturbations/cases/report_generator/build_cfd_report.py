"""Build a standalone HTML report for the cases/ folder.

    python build_cfd_report.py

Writes cfd_report.html alongside this script. three.js is embedded in the file,
so the report opens offline. Each case gets an interactive three.js flow view
that draws several adjacent blade passages from one solution. The view can show
pressure, Mach, velocity magnitude, density or a schlieren image (log10 of the
density gradient magnitude), with optional mesh edges and streamlines.
"""
import base64
import html
import importlib.util
import json
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
import yaml

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE.parent
EXAMPLE_DIR = CASES_DIR.parent
OUT_FILE = HERE / "cfd_report.html"
THREE_FILE = HERE / "vendor" / "three.r149.min.js"
THREE_URL = "https://unpkg.com/three@0.149.0/build/three.min.js"
EXCLUDED_CASES = {"case_asymmetric_yt_2_TE_2_pitch_135_43", "case_asymmetric_yt_2_TE_05_pitch_135_47"}


def _load_flow_helpers():
    spec = importlib.util.spec_from_file_location("cpp", EXAMPLE_DIR / "countour_post_processing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cpp = _load_flow_helpers()


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def read_json(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def ensure_three():
    if THREE_FILE.is_file() and THREE_FILE.stat().st_size > 100_000:
        return THREE_FILE.read_text(encoding="utf-8")
    THREE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(THREE_URL) as response:
        THREE_FILE.write_bytes(response.read())
    return THREE_FILE.read_text(encoding="utf-8")


STREAM_SEEDS = 80

# key, label, source array (from countour_post_processing.load), log-scale before encoding
FIELD_SPECS = [
    ("pressure", "Pressure [Pa]", "pressure", False),
    ("mach", "Mach [-]", "mach", False),
    ("velocity", "Velocity magnitude [m/s]", "velocity", False),
    ("density", "Density [kg/m3]", "density", False),
    ("schlieren", "Schlieren: log10 |grad rho| [-]", "density_gradient", True),
]


def scalar_values(values, log_scale):
    values = np.asarray(values, dtype=float)
    return np.log10(np.maximum(values, 1e-12)) if log_scale else values


def encode(values, lo, hi):
    span = max(hi - lo, 1e-12)
    return np.clip(np.round((np.asarray(values, dtype=float) - lo) / span * 255.0), 0, 255).astype(np.uint8)


def field_entry(values, label):
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1e-12
    return {"label": label, "min": float(lo), "max": float(hi), "idx": b64(encode(values, lo, hi))}


def mesh_edges(mesh):
    """Unique edges of the original cell polygons (not triangulation diagonals), as point index pairs."""
    connectivity = np.asarray(mesh.cell_connectivity)
    offsets = np.asarray(mesh.cell_offsets)
    pairs = set()
    for i in range(mesh.n_cells):
        ids = connectivity[offsets[i]:offsets[i + 1]]
        for a, b in zip(ids, np.roll(ids, -1)):
            pairs.add((min(int(a), int(b)), max(int(a), int(b))))
    return np.asarray(sorted(pairs), dtype=np.uint32).reshape(-1, 2)


def stream_data(mesh, fields):
    """Streamlines seeded from fluid points in the upstream quarter of the domain (x near x_min)."""
    if "x_velocity" not in mesh.array_names or "y_velocity" not in mesh.array_names:
        return None
    point_mesh = mesh.cell_data_to_point_data()
    u = np.asarray(point_mesh.point_data["x_velocity"], dtype=float)
    v = np.asarray(point_mesh.point_data["y_velocity"], dtype=float)
    point_mesh["flow_vector"] = np.column_stack([u, v, np.zeros_like(u)])
    xmin, xmax = mesh.bounds[0], mesh.bounds[1]
    xyz = np.asarray(point_mesh.points, dtype=float)
    upstream = np.flatnonzero(xyz[:, 0] < xmin + 0.25 * (xmax - xmin))
    picked = np.random.default_rng(0).choice(upstream, size=min(STREAM_SEEDS, upstream.size), replace=False)
    stream = point_mesh.streamlines_from_source(
        pv.PolyData(xyz[picked]), vectors="flow_vector", integration_direction="both",
        initial_step_length=0.004, step_unit="l", max_length=2.0, terminal_speed=1e-9,
    )
    if stream.n_lines == 0:
        return None
    raw = np.asarray(stream.lines)
    pairs = []
    i = 0
    while i < raw.size:
        n = int(raw[i])
        ids = raw[i + 1:i + 1 + n]
        pairs.extend(zip(ids[:-1], ids[1:]))
        i += n + 1
    stream_fields = {}
    for key, _label, source, log_scale in FIELD_SPECS:
        if key in fields and source in stream.point_data.keys():
            values = scalar_values(stream.point_data[source], log_scale)
            stream_fields[key] = b64(encode(values, fields[key]["min"], fields[key]["max"]))
    return {
        "points": b64(np.asarray(stream.points[:, :2], dtype=np.float32)),
        "segments": b64(np.asarray(pairs, dtype=np.uint32).reshape(-1, 2)),
        "fields": stream_fields,
    }


def triangulate(mesh):
    connectivity = np.asarray(mesh.cell_connectivity)
    offsets = np.asarray(mesh.cell_offsets)
    tris, cell_ids = [], []
    for i in range(mesh.n_cells):
        pts = connectivity[offsets[i]:offsets[i + 1]]
        for j in range(1, len(pts) - 1):
            tris.append((pts[0], pts[j], pts[j + 1]))
            cell_ids.append(i)
    return np.asarray(tris, dtype=np.uint32), np.asarray(cell_ids, dtype=np.uint32)


def boundary_loops(mesh):
    """Closed boundary polylines (N, 2) of the mesh, one per hole or outer boundary."""
    edges_mesh = mesh.extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False
    )
    coords = edges_mesh.points[:, :2]
    unique, inverse = np.unique(np.round(coords, 9), axis=0, return_inverse=True)
    lines = np.asarray(edges_mesh.lines).reshape(-1, 3)
    edges = inverse.ravel()[lines[:, 1:3]]
    adjacency = defaultdict(list)
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    used, loops = set(), []
    for a, b in edges:
        key = (min(a, b), max(a, b))
        if key in used:
            continue
        used.add(key)
        loop, cur = [a], b
        while cur != a:
            loop.append(cur)
            nxt = None
            for neighbour in adjacency[cur]:
                edge_key = (min(cur, neighbour), max(cur, neighbour))
                if edge_key not in used:
                    nxt = neighbour
                    used.add(edge_key)
                    break
            if nxt is None:
                break
            cur = nxt
        loops.append(unique[loop])
    return loops


def blade_loops(mesh):
    """Boundary loops that lie strictly inside the domain bounding box, i.e. blade walls."""
    xmin, xmax, ymin, ymax = mesh.bounds[:4]
    tol = 1e-6
    blades = []
    for loop in boundary_loops(mesh):
        x0, y0 = loop.min(axis=0)
        x1, y1 = loop.max(axis=0)
        if x0 > xmin + tol and x1 < xmax - tol and y0 > ymin + tol and y1 < ymax - tol:
            blades.append(loop)
    return blades


def row_settings(case_dir):
    config = yaml.safe_load((case_dir / "case_1.yaml").read_text(encoding="utf-8"))
    row = config["rows"][0]
    geometry = row["geometry"]
    blade = geometry.get("blade_geometry", {})
    channel = geometry.get("meridional_channel", {})
    moc = geometry.get("method_of_characteristics", {})
    fluent = config.get("fluent", {})
    barotropic = config.get("barotropic", {})
    return {
        "num_blades": channel.get("num_blades"),
        "r_trailing": blade.get("r_trailing"),
        "metal_angle_in": blade.get("metal_angle_in"),
        "metal_angle_out": blade.get("metal_angle_out"),
        "inlet_opening_ratio": blade.get("inlet_opening_ratio"),
        "control_point_displacements": blade.get("control_point_displacements") or {},
        "y_t": moc.get("y_t"),
        "exit_mach": moc.get("exit_mach"),
        "p_back": moc.get("p_back"),
        "P0": moc.get("inlet_property_1"),
        "Q0": moc.get("inlet_property_2"),
        "backend": moc.get("backend"),
        "barotropic": barotropic,
        "solution_strategy": fluent.get("solution_strategy", []),
        "residual_equations": fluent.get("residual_equations", {}),
    }


def build_case_data(case_dir):
    """Flow-view payload for one case (mesh, fields, edges, streamlines and blade walls)."""
    cas = case_dir / "output" / "fluent" / "fluid_domain.cas.h5"
    mesh = cpp.load(cas)
    has_fields = "pressure" in mesh.array_names
    if has_fields and (case_dir / "output" / "verification.json").is_file():
        mesh = cpp.add_mach_field(mesh, case_dir)
    fields = {}
    if has_fields:
        for key, label, source, log_scale in FIELD_SPECS:
            if source in mesh.array_names:
                fields[key] = field_entry(scalar_values(mesh.cell_data[source], log_scale), label)
    points = np.asarray(mesh.points[:, :2], dtype=np.float32)
    tris, tri_cell = triangulate(mesh)
    blades = blade_loops(mesh)
    edges = mesh_edges(mesh)
    streams = stream_data(mesh, fields) if has_fields else None
    pitch = -float(cpp.periodic_translation_m(case_dir)[0])
    xmin, xmax, ymin, ymax = mesh.bounds[:4]
    colormap = matplotlib.colormaps["turbo"].resampled(256)
    lut = (colormap(np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).round().astype(np.uint8)
    return {
        "has_fields": has_fields,
        "pitch": pitch,
        "bounds": [float(xmin), float(xmax), float(ymin), float(ymax)],
        "points": b64(points),
        "tris": b64(tris),
        "tri_cell": b64(tri_cell),
        "edges": b64(edges),
        "fields": fields,
        "streams": streams,
        "blades": [b64(loop.astype(np.float32)) for loop in blades],
        "lut": b64(lut),
    }


def fmt(value, digits=5):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if value != 0 and (abs(value) >= 1e5 or abs(value) < 1e-3):
            return f"{value:.{digits}e}"
        return f"{value:.{digits}g}" if isinstance(value, float) else str(value)
    return html.escape(str(value))


def table(rows, headers=None):
    parts = ['<table>']
    if headers:
        parts.append("<thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead>")
    parts.append("<tbody>")
    for row in rows:
        parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def run_info(case_dir):
    run = read_json(case_dir / "output" / "fluent" / "run_summary.json") or {}
    optimizer = run.get("optimizer", {})
    return {
        "raw": run,
        "status": run.get("status", "missing"),
        "completed": run.get("status") == "completed",
        "converged": run.get("converged"),
        "efficiency": run.get("objective_isentropic_efficiency", optimizer.get("objective_isentropic_efficiency")),
        "mass_in": run.get("mass_flow_inlet", optimizer.get("mass_flow_inlet")),
        "mass_out": run.get("mass_flow_outlet", optimizer.get("mass_flow_outlet")),
        "flow_angle_in": run.get("flow_angle_inlet_deg", optimizer.get("flow_angle_inlet_deg")),
        "flow_angle_out": run.get("flow_angle_outlet_deg", optimizer.get("flow_angle_outlet_deg")),
        "velocity_out": run.get("report_velocity_magnitude_outlet", optimizer.get("report_velocity_magnitude_outlet")),
        "vapor_quality": run.get("mass_weighted_vapor_quality_outlet", optimizer.get("mass_weighted_vapor_quality_outlet")),
        "isentropic": run.get("isentropic_reference", optimizer.get("isentropic_reference")),
        "residuals": run.get("last_residuals", {}),
        "last_iteration": run.get("last_iteration"),
        "stage_results": run.get("stage_results", []),
        "completed_stages": run.get("completed_stages", []),
        "init_attempts": run.get("initialization_attempts"),
        "max_init_attempts": run.get("max_init_attempts"),
        "pressure_outside_fit": run.get("pressure_outside_fit"),
        "imbalance": (run.get("diagnostics") or {}).get("relative_mass_imbalance"),
        "duration_s": run.get("duration_s"),
    }


def case_info(case_dir):
    name = case_dir.name
    run = run_info(case_dir)
    settings = row_settings(case_dir)
    geometry = "asymmetric" if "asymmetric" in name else "symmetric"
    if "TE_2" in name:
        trailing = "2"
    elif "TE_05" in name:
        trailing = "0.5"
    else:
        trailing = "—"
    return {"dir": case_dir, "name": name, "geometry": geometry, "trailing": trailing,
            "run": run, "settings": settings}


def config_table(info):
    s = info["settings"]
    rows = [
        ["Geometry", info["geometry"]],
        ["Trailing-edge radius (r_trailing)", fmt(s["r_trailing"])],
        ["Blade count (num_blades)", fmt(s["num_blades"])],
        ["Metal angle in / out [deg]", f"{fmt(s['metal_angle_in'])} / {fmt(s['metal_angle_out'])}"],
        ["Inlet opening ratio", fmt(s["inlet_opening_ratio"])],
        ["Control-point displacements", fmt(len(s["control_point_displacements"]))],
        ["Y_t (MoC)", fmt(s["y_t"])],
        ["Exit Mach (MoC)", fmt(s["exit_mach"])],
        ["Inlet total pressure P0 [Pa]", fmt(s["P0"])],
        ["Inlet quality Q0 [-]", fmt(s["Q0"])],
        ["Outlet back pressure [Pa]", fmt(s["p_back"])],
        ["Fluid backend", fmt(s["backend"])],
        ["Barotropic pressure ratio", fmt(s["barotropic"].get("pressure_ratio"))],
        ["Barotropic polynomial degree", fmt(s["barotropic"].get("polynomial_degree"))],
    ]
    return table(rows, ["Parameter", "Value"])


def results_table(info):
    r = info["run"]
    iso = r["isentropic"] or {}
    rows = [
        ["Mass flow inlet [kg/s]", fmt(r["mass_in"])],
        ["Mass flow outlet [kg/s]", fmt(r["mass_out"])],
        ["Flow angle inlet / outlet [deg]", f"{fmt(r['flow_angle_in'])} / {fmt(r['flow_angle_out'])}"],
        ["Outlet velocity magnitude [m/s]", fmt(r["velocity_out"])],
        ["Isentropic outlet velocity [m/s]", fmt(iso.get("velocity_out_isentropic"))],
        ["Mass-weighted vapor quality (outlet)", fmt(r["vapor_quality"])],
        ["Isentropic efficiency (objective)", fmt(r["efficiency"])],
        ["Relative mass imbalance", fmt(r["imbalance"])],
        ["Converged flag", fmt(r["converged"])],
        ["Solver duration [s]", fmt(r["duration_s"], 6)],
    ]
    return table(rows, ["Quantity", "Value"])


def convergence_block(info, case_dir):
    r = info["run"]
    stage_rows = []
    for stage in r["stage_results"]:
        stage_rows.append([
            html.escape(stage.get("name", "")), html.escape(str(stage.get("order", ""))),
            fmt(stage.get("time_scale_factor")), fmt(stage.get("requested_iterations")),
            fmt(stage.get("actual_iterations")),
        ])
    stages = table(stage_rows, ["Stage", "Order", "Time scale", "Requested iterations", "Actual iterations"]) if stage_rows else "<p>No stage results recorded.</p>"
    residual_rows = [[html.escape(k), fmt(v)] for k, v in r["residuals"].items()]
    residuals = table(residual_rows, ["Equation", "Last residual"]) if residual_rows else ""
    plot = ""
    residual_png = case_dir / "output" / "fluent" / "residuals.png"
    if residual_png.is_file():
        plot = (f'<img class="residual-plot" alt="Residual history" '
                f'src="data:image/png;base64,{base64.b64encode(residual_png.read_bytes()).decode("ascii")}">')
    return (f"<p>Last iteration: {fmt(r['last_iteration'])}. Initialization attempts: "
            f"{fmt(r['init_attempts'])} of {fmt(r['max_init_attempts'])}.</p>"
            f"{stages}{residuals}{plot}")


def notes_for(info):
    r = info["run"]
    notes = []
    if not r["completed"]:
        notes.append(f"The run did not complete: status <code>{html.escape(str(r['status']))}</code>, "
                     f"completed stages: {html.escape(', '.join(r['completed_stages']) or 'none')}. "
                     "No solution data was exported, so the flow view shows the mesh only.")
    if r["converged"] is False:
        notes.append("The solver flags this run as not converged.")
    if r["pressure_outside_fit"]:
        notes.append("The CFD pressure range extends beyond the barotropic fit.")
    if not notes:
        return ""
    return "<ul class='notes'>" + "".join(f"<li>{note}</li>" for note in notes) + "</ul>"


def flow_view(index, data):
    options = [f'<option value="{key}">{html.escape(field["label"])}</option>' for key, field in data["fields"].items()]
    options.append('<option value="none">No field (mesh only)</option>')
    has_streams = data["streams"] is not None
    stream_attrs = "" if has_streams else ' disabled title="No velocity data for this case"'
    if data["has_fields"]:
        hint = ("Drag to pan, scroll to zoom, hover for values. Tick Mesh edges to overlay the grid, or Streamlines "
                "to trace the flow; streamlines switch between black and white to contrast with the colormap. "
                "The copies are periodic passages of the same solution.")
    else:
        hint = "No solution data for this case; showing the mesh and blade only."
    return f"""
<div class="viewer" data-index="{index}">
  <div class="controls">
    <label>Field <select class="field">{''.join(options)}</select></label>
    <label>Passages <select class="passages">
      <option value="1">1</option><option value="3">3</option><option value="5" selected>5</option><option value="7">7</option>
    </select></label>
    <label><input type="checkbox" class="edges"> Mesh edges</label>
    <label><input type="checkbox" class="streams"{stream_attrs}> Streamlines</label>
    <button class="reset" type="button">Reset view</button>
    <span class="readout"></span>
  </div>
  <div class="stage"><canvas class="scene"></canvas></div>
  <canvas class="legend" height="54"></canvas>
  <p class="hint">{hint}</p>
</div>"""


def case_section(index, info, data):
    s = info["settings"]
    status_class = "ok" if info["run"]["completed"] else "warn"
    displacements = s["control_point_displacements"]
    displacement_rows = [[html.escape(str(k)), fmt(v[0]), fmt(v[1])] for k, v in displacements.items()]
    displacement_block = ""
    if displacement_rows:
        displacement_block = ("<details><summary>Control-point displacements (x, y) [m]</summary>"
                              + table(displacement_rows, ["Control point", "dx", "dy"]) + "</details>")
    return f"""
<section id="case-{index}">
  <h2>{index + 1}. {html.escape(info['name'])}</h2>
  <p class="status {status_class}">Status: <strong>{html.escape(str(info['run']['status']))}</strong>
     &middot; {html.escape(info['geometry'])} &middot; TE {html.escape(info['trailing'])}</p>
  {notes_for(info)}
  <h3>Configuration</h3>
  {config_table(info)}
  <h3>Results</h3>
  {results_table(info)}
  <h3>Convergence</h3>
  {convergence_block(info, info['dir'])}
  <h3>Flow field</h3>
  {flow_view(index, data)}
  {displacement_block}
</section>"""


def summary_table(infos):
    rows = []
    for i, info in enumerate(infos):
        r = info["run"]
        rows.append([
            f'<a href="#case-{i}">{html.escape(info["name"])}</a>',
            html.escape(info["geometry"]),
            html.escape(info["trailing"]),
            fmt(info["settings"]["num_blades"]),
            html.escape(str(r["status"])),
            fmt(r["efficiency"]),
            fmt(r["mass_in"]),
            fmt(r["residuals"].get("continuity")),
        ])
    return table(rows, ["Case", "Geometry", "TE", "Blades", "Status", "Efficiency", "Mass in [kg/s]",
                        "Last continuity residual"])


DISCUSSION = """
<ul>
  <li><strong>Symmetric runs.</strong> The symmetric TE 2 and TE 0.5 runs converge well; the residuals are in the table of each case.</li>
  <li><strong>Blade count.</strong> The TE 2 symmetric run uses 18 blades, while the natural blade count in TurboMoC is 18.45.
      Keeping the count about 0.2&ndash;0.3 above the integer is considered the safer choice for the optimizer.</li>
  <li><strong>Hub span section.</strong> The blade is built at hub, mid and tip, although the simulation is 2D. At the hub the
      passage is restrictive, which triggers the error &ldquo;A span section does not fit the fixed reference passage placement&rdquo;.</li>
  <li><strong>Mass flow comparison.</strong> The working notes give 42.52 kg/s for the symmetric TE 2 run, compared with 39.21 kg/s (TurboMoC) and 36.44 kg/s (thermopt). The run summaries in the tables above may differ from these notes.</li>
  <li><strong>Asymmetric runs.</strong> These show convergence problems, probably from strong shocks. Runs diverge when the blade count is close to an integer.
      Open question: how to improve convergence for these cases.</li>
  <li><strong>Asymmetric TE 0.5 (yt 1).</strong> This run stopped in stage 3 after the maximum number of initialization attempts, so it has no solution field.</li>
</ul>
"""

CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; color: #1d1d1f; margin: 0; background: #f5f6f8; }
header { background: #1f3b57; color: #fff; padding: 28px 40px; }
header h1 { margin: 0 0 6px 0; font-size: 26px; }
header p { margin: 0; opacity: 0.85; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 32px 60px; background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }
h2 { border-bottom: 2px solid #1f3b57; padding-bottom: 4px; margin-top: 40px; }
h3 { margin-top: 24px; color: #1f3b57; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 16px; font-size: 14px; }
th, td { border: 1px solid #d5d9e0; padding: 6px 10px; text-align: left; }
th { background: #eef2f7; }
td a { color: #1f5fa8; }
.status { padding: 6px 10px; border-radius: 4px; }
.status.ok { background: #e7f5ea; }
.status.warn { background: #fdf1e0; }
.notes { background: #fff8e6; border-left: 4px solid #e0a000; padding: 6px 16px; }
img.residual-plot { max-width: 100%; border: 1px solid #d5d9e0; margin-top: 8px; }
.viewer { border: 1px solid #d5d9e0; border-radius: 6px; padding: 12px; margin: 12px 0; }
.controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 8px; font-size: 14px; }
.controls select, .controls button { font-size: 14px; padding: 3px 6px; }
.readout { font-family: Consolas, monospace; font-size: 13px; color: #334; }
.stage { height: 460px; background: #fff; border: 1px solid #e4e7ec; }
.stage canvas.scene { width: 100%; height: 100%; display: block; cursor: grab; }
canvas.legend { width: 100%; height: 54px; display: block; margin-top: 8px; }
.hint { color: #667; font-size: 13px; margin: 6px 0 0; }
details { margin-top: 12px; }
footer { color: #667; font-size: 13px; margin-top: 30px; }
"""

SCRIPT = """
const LUT = new Uint8Array(b64ToBuf(LUT_B64_PLACEHOLDER));
function b64ToBuf(s) {
  const bin = atob(s);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}
function lutColor(i) { return [LUT[3 * i] / 255, LUT[3 * i + 1] / 255, LUT[3 * i + 2] / 255]; }
function passageOffsets(n) {
  const offsets = [];
  for (let k = -Math.floor(n / 2); k <= n - 1 - Math.floor(n / 2); k++) offsets.push(k);
  return offsets;
}
function createViewer(root, c) {
  const canvas = root.querySelector('canvas.scene');
  const legend = root.querySelector('canvas.legend');
  const readout = root.querySelector('.readout');
  const fieldSelect = root.querySelector('.field');
  const passageSelect = root.querySelector('.passages');
  const edgeToggle = root.querySelector('.edges');
  const streamToggle = root.querySelector('.streams');
  const pts = new Float32Array(b64ToBuf(c.points));
  const tris = new Uint32Array(b64ToBuf(c.tris));
  const triCell = new Uint32Array(b64ToBuf(c.tri_cell));
  const nTri = tris.length / 3;
  const pos = new Float32Array(nTri * 9);
  for (let t = 0; t < nTri; t++) {
    for (let k = 0; k < 3; k++) {
      const id = tris[3 * t + k];
      pos[9 * t + 3 * k] = pts[2 * id];
      pos[9 * t + 3 * k + 1] = pts[2 * id + 1];
    }
  }
  const flowGeometry = new THREE.BufferGeometry();
  flowGeometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const colors = new Float32Array(nTri * 9).fill(0.85);
  flowGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const flowMaterial = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });

  const edgeSegments = new Uint32Array(b64ToBuf(c.edges));
  const edgePos = new Float32Array(edgeSegments.length * 3);
  for (let k = 0; k < edgeSegments.length; k++) {
    const id = edgeSegments[k];
    edgePos[3 * k] = pts[2 * id];
    edgePos[3 * k + 1] = pts[2 * id + 1];
    edgePos[3 * k + 2] = 0.001;
  }
  const edgeGeometry = new THREE.BufferGeometry();
  edgeGeometry.setAttribute('position', new THREE.BufferAttribute(edgePos, 3));
  const edgeMaterial = new THREE.LineBasicMaterial({ color: 0x1d2630, transparent: true, opacity: 0.2, depthTest: false });

  const streams = c.streams;
  let streamGeometry = null, streamMaterial = null, streamVertexPoint = null;
  if (streams) {
    const streamPts = new Float32Array(b64ToBuf(streams.points));
    streamVertexPoint = new Uint32Array(b64ToBuf(streams.segments));
    const streamPos = new Float32Array(streamVertexPoint.length * 3);
    for (let k = 0; k < streamVertexPoint.length; k++) {
      const id = streamVertexPoint[k];
      streamPos[3 * k] = streamPts[2 * id];
      streamPos[3 * k + 1] = streamPts[2 * id + 1];
      streamPos[3 * k + 2] = 0.002;
    }
    streamGeometry = new THREE.BufferGeometry();
    streamGeometry.setAttribute('position', new THREE.BufferAttribute(streamPos, 3));
    streamGeometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(streamPos.length), 3));
    streamMaterial = new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false });
  }
  let currentStreamIdx = null;
  function updateStreamColors() {
    if (!streamGeometry) return;
    const col = streamGeometry.attributes.color.array;
    for (let k = 0; k < streamVertexPoint.length; k++) {
      let value = 0;
      if (currentStreamIdx) {
        const [r, g, b] = lutColor(currentStreamIdx[streamVertexPoint[k]]);
        value = (0.2126 * r + 0.7152 * g + 0.0722 * b) > 0.5 ? 0 : 1;
      }
      col[3 * k] = value; col[3 * k + 1] = value; col[3 * k + 2] = value;
    }
    streamGeometry.attributes.color.needsUpdate = true;
  }
  function applyVisibility() {
    const meshOnly = currentField === null;
    const showEdges = meshOnly || edgeToggle.checked;
    const showStreams = !!streamGeometry && streamToggle.checked;
    edgeMaterial.opacity = meshOnly ? 0.85 : 0.2;
    world.traverse((o) => {
      if (o.userData.layer === 'edges') o.visible = showEdges;
      if (o.userData.layer === 'streams') o.visible = showStreams;
    });
    requestRender();
  }

  const bladeShapes = [];
  const bladeOutlines = [];
  c.blades.forEach((encoded) => {
    const p = new Float32Array(b64ToBuf(encoded));
    const shape = new THREE.Shape();
    shape.moveTo(p[0], p[1]);
    for (let i = 2; i < p.length; i += 2) shape.lineTo(p[i], p[i + 1]);
    shape.closePath();
    bladeShapes.push(new THREE.ShapeGeometry(shape));
    const z = new Float32Array((p.length / 2) * 3);
    for (let i = 0; i < p.length / 2; i++) { z[3 * i] = p[2 * i]; z[3 * i + 1] = p[2 * i + 1]; }
    const outline = new THREE.BufferGeometry();
    outline.setAttribute('position', new THREE.BufferAttribute(z, 3));
    bladeOutlines.push(outline);
  });
  const bladeMaterial = new THREE.MeshBasicMaterial({ color: 0xc9ced6, side: THREE.DoubleSide });
  const outlineMaterial = new THREE.LineBasicMaterial({ color: 0x111111 });

  const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor(0xffffff, 1);
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -10, 10);
  camera.position.set(0, 0, 5);
  const world = new THREE.Group();
  scene.add(world);

  const bounds = c.bounds;
  const pitch = c.pitch;
  const view = { cx: 0, cy: 0, half: 1 };
  let centralFlow = null;
  let currentIdx = null;
  let currentField = null;
  let currentLabel = '';
  let currentMin = 0, currentMax = 1;
  let renderQueued = false;

  function aspect() { return canvas.clientWidth / Math.max(1, canvas.clientHeight); }
  function updateCamera() {
    const hw = view.half * aspect();
    camera.left = view.cx - hw; camera.right = view.cx + hw;
    camera.top = view.cy + view.half; camera.bottom = view.cy - view.half;
    camera.updateProjectionMatrix();
  }
  function requestRender() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => { renderQueued = false; renderer.render(scene, camera); });
  }
  function extent(n) {
    const offs = passageOffsets(n).map((k) => k * pitch);
    return [bounds[0] + Math.min(...offs), bounds[1] + Math.max(...offs)];
  }
  function fitView() {
    const [xlo, xhi] = extent(parseInt(passageSelect.value, 10));
    view.cx = (xlo + xhi) / 2;
    view.cy = (bounds[2] + bounds[3]) / 2;
    view.half = Math.max((bounds[3] - bounds[2]) / 2 * 1.15, (xhi - xlo) / 2 / aspect() * 1.05);
    updateCamera();
    requestRender();
  }
  function buildPassages(n) {
    while (world.children.length) world.remove(world.children[0]);
    centralFlow = null;
    passageOffsets(n).forEach((k) => {
      const group = new THREE.Group();
      group.position.x = k * pitch;
      const flow = new THREE.Mesh(flowGeometry, flowMaterial);
      group.add(flow);
      if (k === 0) centralFlow = flow;
      bladeShapes.forEach((geom, i) => {
        group.add(new THREE.Mesh(geom, bladeMaterial));
        group.add(new THREE.LineLoop(bladeOutlines[i], outlineMaterial));
      });
      const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial);
      edges.userData.layer = 'edges';
      edges.renderOrder = 2;
      group.add(edges);
      if (streamGeometry) {
        const lines = new THREE.LineSegments(streamGeometry, streamMaterial);
        lines.userData.layer = 'streams';
        lines.renderOrder = 3;
        group.add(lines);
      }
      world.add(group);
    });
    applyVisibility();
  }
  function drawLegend() {
    const w = legend.clientWidth, h = legend.clientHeight;
    legend.width = w * (window.devicePixelRatio || 1);
    legend.height = h * (window.devicePixelRatio || 1);
    const g = legend.getContext('2d');
    g.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0);
    g.clearRect(0, 0, w, h);
    if (currentField === null) { g.fillStyle = '#334'; g.font = '13px Segoe UI, Arial'; g.fillText('No field: geometry only', 10, 24); return; }
    const barX = 40, barW = w - 80, barY = 6, barH = 16;
    for (let i = 0; i < barW; i++) {
      const [r, gg, b] = lutColor(Math.round(i / (barW - 1) * 255));
      g.fillStyle = `rgb(${Math.round(r * 255)},${Math.round(gg * 255)},${Math.round(b * 255)})`;
      g.fillRect(barX + i, barY, 1, barH);
    }
    g.strokeStyle = '#667'; g.strokeRect(barX, barY, barW, barH);
    g.fillStyle = '#334'; g.font = '12px Segoe UI, Arial';
    g.textAlign = 'left'; g.fillText(currentMin.toPrecision(4), barX, barY + barH + 16);
    g.textAlign = 'right'; g.fillText(currentMax.toPrecision(4), barX + barW, barY + barH + 16);
    g.textAlign = 'center'; g.fillText(currentLabel, barX + barW / 2, barY + barH + 16);
  }
  function setField(name) {
    if (name === 'none' || !c.fields[name]) {
      currentField = null; currentIdx = null; currentStreamIdx = null;
      colors.fill(0.85);
    } else {
      const field = c.fields[name];
      currentField = name; currentLabel = field.label;
      currentMin = field.min; currentMax = field.max;
      currentIdx = new Uint8Array(b64ToBuf(field.idx));
      currentStreamIdx = streams && streams.fields[name] ? new Uint8Array(b64ToBuf(streams.fields[name])) : null;
      for (let t = 0; t < nTri; t++) {
        const [r, g, b] = lutColor(currentIdx[triCell[t]]);
        for (let k = 0; k < 3; k++) {
          const o = 9 * t + 3 * k;
          colors[o] = r; colors[o + 1] = g; colors[o + 2] = b;
        }
      }
    }
    flowGeometry.attributes.color.needsUpdate = true;
    updateStreamColors();
    applyVisibility();
    drawLegend();
    requestRender();
  }
  function resize() {
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    updateCamera();
    drawLegend();
    requestRender();
  }

  const raycaster = new THREE.Raycaster();
  let hoverPending = null;
  function hoverReadout(event) {
    if (!centralFlow) return;
    const rect = canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1,
                                  -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObject(centralFlow, false);
    if (!hits.length) { readout.textContent = ''; return; }
    const hit = hits[0];
    let text = `x = ${hit.point.x.toFixed(4)} m, y = ${hit.point.y.toFixed(4)} m`;
    if (currentIdx) {
      const value = currentMin + currentIdx[triCell[hit.faceIndex]] / 255 * (currentMax - currentMin);
      text += `, ${currentLabel.split(' [')[0]} = ${value.toPrecision(4)}`;
    }
    readout.textContent = text;
  }
  canvas.addEventListener('pointermove', (event) => {
    if (dragging) {
      const scale = 2 * view.half / canvas.clientHeight;
      view.cx -= (event.clientX - lastPoint[0]) * scale;
      view.cy += (event.clientY - lastPoint[1]) * scale;
      lastPoint = [event.clientX, event.clientY];
      updateCamera(); requestRender();
      return;
    }
    hoverPending = event;
    requestAnimationFrame(() => { if (hoverPending) { hoverReadout(hoverPending); hoverPending = null; } });
  });
  let dragging = false, lastPoint = [0, 0];
  canvas.addEventListener('pointerdown', (event) => {
    dragging = true; lastPoint = [event.clientX, event.clientY];
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointerup', () => { dragging = false; canvas.style.cursor = 'grab'; });
  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const nx = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    const hw = view.half * aspect();
    const wx = view.cx + nx * hw, wy = view.cy + ny * view.half;
    view.half *= event.deltaY > 0 ? 1.1 : 0.9;
    const hw2 = view.half * aspect();
    view.cx = wx - nx * hw2;
    view.cy = wy - ny * view.half;
    updateCamera(); requestRender();
  }, { passive: false });

  fieldSelect.addEventListener('change', () => setField(fieldSelect.value));
  edgeToggle.addEventListener('change', applyVisibility);
  streamToggle.addEventListener('change', applyVisibility);
  passageSelect.addEventListener('change', () => { buildPassages(parseInt(passageSelect.value, 10)); fitView(); });
  root.querySelector('.reset').addEventListener('click', fitView);
  new ResizeObserver(() => resize()).observe(canvas.parentElement);

  buildPassages(parseInt(passageSelect.value, 10));
  setField(fieldSelect.value);
  resize();
  fitView();
}
document.querySelectorAll('.viewer').forEach((root) => {
  const c = CASES_DATA[parseInt(root.dataset.index, 10)];
  createViewer(root, c);
});
"""


def build_report():
    cases = sorted(
        (p for p in CASES_DIR.iterdir()
         if p.is_dir() and p.name not in EXCLUDED_CASES and (p / "output").is_dir()),
        key=lambda p: p.name,
    )
    infos = [case_info(p) for p in cases]
    payloads = [build_case_data(p) for p in cases]
    for index, payload in enumerate(payloads):
        payload["name"] = cases[index].name

    sections = "".join(case_section(i, infos[i], payloads[i]) for i in range(len(infos)))
    toc = "".join(f'<li><a href="#case-{i}">{html.escape(info["name"])}</a></li>' for i, info in enumerate(infos))
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    three_source = ensure_three()
    lut_b64 = payloads[0]["lut"] if payloads else b64(np.zeros((256, 3), dtype=np.uint8))
    script = SCRIPT.replace("LUT_B64_PLACEHOLDER", json.dumps(lut_b64))
    data_json = json.dumps([{k: v for k, v in p.items() if k != "lut"} for p in payloads])

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurboMoC stator 2D cases: CFD report</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <h1>Stator 2D geometry perturbations: CFD report</h1>
  <p>Generated {stamp} from {len(infos)} cases in <code>cases/</code>.</p>
</header>
<main>
<h2>Contents</h2>
<ol>{toc}<li><a href="#discussion">Discussion</a></li></ol>
<h2>Summary</h2>
{summary_table(infos)}
<p>The flow views draw the mesh of each case with its blades. Each view repeats the periodic passage of the same
solution, so the flow through neighbouring blades can be compared directly.</p>
{sections}
<section id="discussion">
<h2>Discussion</h2>
{DISCUSSION}
</section>
<footer>Built by build_cfd_report.py. three.js r149 is embedded in this file.</footer>
</main>
<script>{three_source}</script>
<script>
const CASES_DATA = {data_json};
{script}
</script>
</body>
</html>
"""
    OUT_FILE.write_text(document, encoding="utf-8")
    print(f"wrote {OUT_FILE} ({OUT_FILE.stat().st_size / 1e6:.1f} MB) with {len(infos)} cases")


if __name__ == "__main__":
    build_report()
