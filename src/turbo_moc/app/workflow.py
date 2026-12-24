"""Stage dependencies, durable job snapshots, and local worker orchestration."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from copy import deepcopy
from uuid import uuid4

import diskcache
import numpy as np
import yaml
from flask import current_app, has_app_context

from turbo_moc.configuration.row import read_configuration
from turbo_moc.geometry import blade_row as geo

APP_DIR = Path(__file__).resolve().parent
SOURCE_DIR = APP_DIR.parent
OUTPUT = Path("output").resolve()
INTEGER_KEYS = {"n", "n_cp", "num_baseline_points", "num_curve_points", "num_points", "number_of_points",
                "num_blades", "curvature_elements", "algorithm", "recombination_algorithm",
                "smoothing_steps", "span_layers", "verbosity", "axial_cells", "radial_cells",
                "circumferential_cells", "depth_cells", "span_sections", "linear_blades"}


def digest(value):
    """Hash numerical inputs consistently across Python/browser round trips.

    JavaScript has one number type, so a computed ``65.0`` can return from a
    Dash store as ``65``. These are the same input, especially in the derived
    rotor inlet state. Raw JSON hashing would mark the completed job stale and
    hide its geometry immediately. Canonicalize only integral floats: retain
    every other numeric value exactly, and keep booleans distinct from numbers.
    """
    def canonical(item):
        if isinstance(item, dict):
            return {key: canonical(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [canonical(value) for value in item]
        if isinstance(item, float) and item.is_integer():
            return int(item)
        return item

    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True).encode()).hexdigest()


# Include the numerical implementation in artifact identities. Compute once at
# startup, not on every slider event. View settings never enter these identities.
SOURCE_REVISION = hashlib.sha256(b"".join(
    p.read_bytes() for p in sorted(SOURCE_DIR.rglob("*.py"))
    if "legacy" not in p.relative_to(SOURCE_DIR).parts
)).hexdigest()


def keys(config, nozzle_reference=None):
    rotor = "rotor_design" in config
    solver_inputs = ([config["rotor_design"], config.get("rotor_source")]
                     if rotor else config["method_of_characteristics"])
    if not rotor and "spanwise" in config:  # The stator job also solves the spanwise MoC sections
        solver_inputs = [solver_inputs, config["spanwise"]]
    design = {n: config[n] for n in (
        "method_of_characteristics", "blade_geometry", "rotor_design", "rotor_source",
        "flow_domain", "meridional_channel", "assembly", "spanwise") if n in config}
    numerics = {k: v for k, v in config["mesh"]["numerics"].items()
                if k not in ("span_layers", "span_stretch", "deformation_method", "verbosity", "terminal_output")}
    # A fresh Compute MoC action must invalidate its downstream geometry even
    # when the input settings match a previous solve. Identify the explicitly
    # selected job, rather than searching for a saved nozzle with those inputs.
    nozzle_job = [nozzle_reference.get(n) for n in ("session", "job")] if nozzle_reference else None
    geometry = digest([SOURCE_REVISION, design, nozzle_job])
    # A generated mesh now includes CGNS; BC/unit/filename edits invalidate
    # the deliverable instead of silently offering an older CGNS snapshot.
    cgns = {k: v for k, v in config["mesh"]["cgns"].items() if k != "enabled"}
    reference = digest([geometry, numerics, cgns, config["mesh"].get("nozzle")])
    volume = digest([reference, config["mesh"]["numerics"]["span_layers"],
                     config["mesh"]["numerics"]["span_stretch"],
                     config["mesh"]["numerics"].get("deformation_method", "elastic")])
    # Retain the original stage name in saved references; for a rotor this
    # stage contains its vortex solution, not a fictitious nozzle computation.
    cad = digest([geometry, config["mesh"].get("cad"), config["mesh"].get("nozzle")])
    return {"nozzle": digest([SOURCE_REVISION, "rotor" if rotor else "stator", solver_inputs]), "geometry": geometry,
            "reference": reference, "volume": volume, "cad": cad, "bladegen": geometry}


def resolved_configuration(project, row_id, registry):
    from turbo_moc.app.rotor_inlet import resolve_configuration
    from turbo_moc.configuration.project import row_assembly
    config = resolve_configuration(project, row_id, registry)
    assembly = row_assembly(project, row_id)
    if assembly is not None:
        config["assembly"] = assembly
    return config


def output_directory():
    """Use the owning app's output directory, or the standalone default."""
    if has_app_context():
        return current_app.config.get("TURBO_MOC_OUTPUT_DIR", OUTPUT)
    return OUTPUT


def directory(reference):
    """Browser data contains opaque identifiers, never arbitrary file paths."""
    if not reference or any(not re.fullmatch(r"[0-9a-f]{32}", str(reference.get(n, "")))
                            for n in ("session", "job")):
        raise ValueError("Invalid job reference.")
    return output_directory() / reference["session"] / reference["job"]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    # Windows may briefly refuse replacement while Dash/OneDrive reads the
    # previous status. Preserve atomic publication and retry that short lock.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.025)


def read_json(path):
    """Read an atomically published snapshot despite a brief Windows lock."""
    # Replacement can momentarily overlap a reader on Windows/OneDrive.
    # Retry only sharing failures; missing files or invalid JSON remain errors.
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.025)


def current(reference, key):
    return bool(reference and reference.get("key") == key)


def load_nozzle(reference, config):
    """Read the selected completed job's output for subsequent design stages."""
    rotor = "rotor_design" in config
    action = "Compute rotor blade" if rotor else "Compute MoC"
    if not current(reference, keys(config)["nozzle"]):
        raise ValueError(f"{action} for the current inputs first.")
    try:
        name = "rotor_result.json" if rotor else "moc_result.json"
        result = json.loads((directory(reference) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"The selected design result is missing or unreadable. {action} again.") from exc
    if rotor:
        return result
    from turbo_moc.geometry.stator_boundary_layer import displaced_nozzle
    return displaced_nozzle(result, config)


def get_stator_template(config, nozzle_reference, nozzle=None):
    """Cache the native MoC passage before any annular pitch replacement."""
    cache = diskcache.Cache(str(output_directory() / "geometry_cache"))
    try:
        template_key = digest([nozzle_reference["session"], nozzle_reference["job"], config["blade_geometry"]])
        template = cache.get(("template", template_key))
        if template is not None:
            return geo.decode(template)
        from turbo_moc.geometry.stator_blade import parametrize_stator
        nozzle = load_nozzle(nozzle_reference, config) if nozzle is None else nozzle
        wall = nozzle["wall_final"]
        template = parametrize_stator(wall["x"], wall["y"], nozzle=nozzle, **config["blade_geometry"])
        cache.set(("template", template_key), geo.encode(template))
        return template
    finally:
        cache.close()


def get_spanwise_stator(config, nozzle_reference):
    """Section blades of a spanwise stator job (``workflows.spanwise.stator_geometry``), cached like the template.

    None when the job has no spanwise sections. The blades depend on the blade settings and the blade count, which
    are not part of the MoC job identity.
    """
    from turbo_moc.workflows import spanwise
    summary = spanwise.read_summary(directory(nozzle_reference))
    if summary is None:
        return None
    cache = diskcache.Cache(str(output_directory() / "geometry_cache"))
    try:
        key = digest([SOURCE_REVISION, nozzle_reference["session"], nozzle_reference["job"], config["blade_geometry"],
                      config["meridional_channel"], config.get("method_of_characteristics", {}).get("boundary_layer")])
        result = cache.get(("spanwise", key))
        if result is None:
            result = spanwise.stator_geometry(config, summary)
            cache.set(("spanwise", key), result)
        return result
    finally:
        cache.close()


def stator_control_points_csv(config, nozzle_reference, label="stator"):
    """CSV of the stator blade B-spline: control points with the applied control-point offsets, in MoC wall
    units (the editor's frame) and as placed in the design (blade-to-blade section, the design's units), plus
    degree and knots (shared by both) in the header."""
    template = get_stator_template(config, nozzle_reference)
    native = np.asarray(template["control_points"], dtype=float)
    blade = get_design(config, nozzle_reference).blade
    placed = np.asarray(blade["control_points"], dtype=float)
    knots = np.asarray(template["knots"], dtype=float)
    offsets = {int(key): float(value) for key, value in (template.get("control_point_offsets") or {}).items()}
    displacements = {int(key): value for key, value in
                     (template.get("control_point_displacements") or {}).items()}
    from turbo_moc.geometry.stator_blade import editable_control_points
    editable = set(editable_control_points(template))
    lines = [f"# {label} blade B-spline control points (TurboMoC)",
             f"# degree {len(knots) - len(native) - 1}, {len(native)} control points, "
             f"{len(offsets.keys() | displacements.keys())} moved by the control-point editor",
             "# knots " + " ".join(f"{value:.12g}" for value in knots),
             f"# x, y: MoC wall units; x_placed, y_placed: blade-to-blade section as placed in the design "
             f"[{blade.get('units', 'mm')}]; offset: legacy normal / chord; dx, dy: XY displacement / chord",
             "index,x,y,x_placed,y_placed,editable,offset,dx,dy"]
    lines += [f"{i},{x:.12g},{y:.12g},{xm:.12g},{ym:.12g},{int(i in editable)},{offsets.get(i, 0.0):.12g},"
              f"{displacements.get(i, [0.0, 0.0])[0]:.12g},{displacements.get(i, [0.0, 0.0])[1]:.12g}"
              for i, ((x, y), (xm, ym)) in enumerate(zip(native, placed))]
    return "\n".join(lines) + "\n"


def get_design(config, nozzle_reference):
    """Cache template separately: passage/machine edits do not refit the blade."""
    cache = diskcache.Cache(str(output_directory() / "geometry_cache"))
    try:
        nozzle = load_nozzle(nozzle_reference, config)
        geometry_key = keys(config, nozzle_reference)["geometry"]
        data = cache.get(("design", geometry_key))
        if data is not None:
            return geo.load_design(data)
        if "rotor_design" in config:
            from turbo_moc.geometry.rotor_blade import build_rotor_design
            design = build_rotor_design(nozzle, config)
            cache.set(("design", geometry_key), geo.design_data(design))
            return design
        template = get_stator_template(config, nozzle_reference, nozzle)
        design = geo.build_design(nozzle, config, template=template)
        cache.set(("design", geometry_key), geo.design_data(design))
        return design
    finally:
        cache.close()


def start_job(session, action, config, references, *, inspection=None,
              row_id="stator_1", row_role="stator", project=None, registry=None):
    """Launch a dedicated Gmsh/VTK process and immediately return to Dash."""
    if row_role not in ("stator", "rotor") or (row_role == "rotor") != ("rotor_design" in config):
        raise ValueError("Blade-row role does not match its design configuration.")
    if project is not None:
        from turbo_moc.configuration.project import get_row, active_rows, row_configuration
        row = get_row(project, row_id)
        if row["role"] != row_role or row not in active_rows(project):
            raise ValueError("The requested blade row is not active in this machine project.")
        if config != resolved_configuration(project, row_id, registry):
            raise ValueError("The submitted row configuration does not match the machine-project snapshot.")
    from turbo_moc.app.rotor_inlet import require_supersonic_inlet
    require_supersonic_inlet(config)
    for reference in references.values():
        # Historical handles belong to the former single stator. They must not
        # be silently interpreted as an artifact of an arbitrary new row.
        if reference and reference.get("row_id", "stator_1") != row_id:
            raise ValueError("A blade-row job cannot use artifacts from another row.")
    stage = keys(config, references.get("nozzle"))
    if action != "nozzle":
        load_nozzle(references.get("nozzle"), config)
    if action == "volume" and not current(references.get("reference"), stage["reference"]):
        raise ValueError("Generate an up-to-date 2D reference mesh first.")
    if action == "export_2d" and not current(references.get("reference"), stage["reference"]):
        raise ValueError("Generate an up-to-date 2D reference mesh before exporting it.")
    if action in ("export", "inspect") and not current(references.get("volume"), stage["volume"]):
        raise ValueError("Generate an up-to-date 3D mesh first.")
    handle = {"session": session, "job": uuid4().hex, "action": action,
              "key": stage["reference"] if action == "export_2d" else stage.get(action, stage["volume"]),
              "row_id": row_id, "row_role": row_role, "started": time.time()}
    folder = directory(handle)
    folder.mkdir(parents=True)
    write_json(folder / "request.json", {"handle": handle, "config": config,
               "source_revision": SOURCE_REVISION,
               "references": references, "inspection": inspection,
               "project": project})
    (folder / "configuration.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(folder / "status.json", {"state": "running", "message": f"[{row_id}] Starting worker",
                                      "fraction": None, "started": handle["started"], "row_id": row_id})
    if project is not None:
        (folder / "project.yaml").write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")
    with (folder / "activity.log").open("ab", buffering=0) as stream:
        process = subprocess.Popen([sys.executable, "-u", "-m",
            "turbo_moc.app.worker", str(folder / "request.json")],
            cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    handle["pid"] = process.pid
    # Keep and reap child handles in the server; no zombie workers on Unix.
    PROCESSES[(session, handle["job"])] = process
    return handle


PROCESSES = {}


def poll_job(handle):
    folder = directory(handle)
    state = read_json(folder / "status.json")
    process = PROCESSES.get((handle["session"], handle["job"]))
    if process is not None and process.poll() is not None:
        PROCESSES.pop((handle["session"], handle["job"]), None)
        if state["state"] == "running":
            row_id = handle.get("row_id", "stator_1")
            state.update(state="failed", message=f"[{row_id}] Worker exited with code {process.returncode}.",
                         row_id=row_id)
            write_json(folder / "status.json", state)
    # Read a bounded tail. Gmsh's native stdout is redirected by Popen as well.
    with (folder / "activity.log").open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 16000))
        log = stream.read().decode("utf-8", errors="replace")
    return state, log


def cancel_job(handle):
    process = PROCESSES.pop((handle["session"], handle["job"]), None)
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=10)
    row_id = handle.get("row_id", "stator_1")
    state = {"state": "cancelled", "message": f"[{row_id}] Cancelled; previous artifacts retained.",
             "fraction": None, "started": handle["started"], "row_id": row_id}
    write_json(directory(handle) / "status.json", state)


def edited_configuration(base, values, identifiers):
    config = deepcopy(base)
    for value, identifier in zip(values, identifiers):
        path = identifier["path"].split(".")
        target = config
        for name in path[:-1]:
            target = target[name]
        # A meridional channel family change replaces just its controls. Ignore obsolete
        # fields during the brief browser transition to the new family.
        if path[0] == "meridional_channel" and path[-1] not in target:
            continue
        if value is None:
            raise ValueError(f"{identifier['path']} requires a value.")
        if identifier["path"] == "rotor_design.incidence_model" and value == "manual":
            target.pop("incidence_model", None)  # Manual is the default: stored as absent, so job identities stay
            continue
        if path[-1] in INTEGER_KEYS:
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{identifier['path']} requires an integer.")
            value = int(value)
        target[path[-1]] = value
    return config


def _edit_spanwise(machine, path, value):
    """Machine-level spanwise setting. An empty rotor wall-Mach override means the rotor row's own value.

    A project without the block (off) gains it only when a value differs from the displayed off-state defaults, so
    saved projects stay unchanged by unrelated edits.
    """
    from turbo_moc.core.spanwise import DEFAULTS
    if "spanwise" not in machine:
        shown = {**DEFAULTS, "enabled": False}
        if (value in (None, "")) if path[0] == "rotor_wall_mach" else value == shown[path[0]]:
            return
        machine["spanwise"] = deepcopy(shown)
    block = machine["spanwise"]
    if path[0] == "rotor_wall_mach":
        section, name = path[1:]
        overrides = block.setdefault("rotor_wall_mach", {})
        if value is None or value == "":
            overrides.get(section, {}).pop(name, None)
            if not overrides.get(section, True):
                overrides.pop(section)
        else:
            overrides.setdefault(section, {})[name] = value
        return
    if value is None:
        raise ValueError(f"machine.spanwise.{path[0]} requires a value.")
    if path[0] == "sections":
        if isinstance(value, bool) or int(value) != value:
            raise ValueError("machine.spanwise.sections requires an integer.")
        value = int(value)
    block[path[0]] = value


def edited_project(base, values, identifiers):
    """Apply sidebar changes by stable row ID, independent of selected-row order."""
    from turbo_moc.configuration.project import get_row, GEOMETRY_SECTIONS

    project = deepcopy(base)
    from turbo_moc.configuration.rotor import GEOMETRIC_BLADE_TYPES, with_geometric_defaults
    # Geometry-only blade groups are always mounted; only the selected type's group is applied.
    selected = {identifier["row"]: value for value, identifier in zip(values, identifiers)
                if identifier["path"] == "rotor_design.blade_type"}
    for value, identifier in zip(values, identifiers):
        path = identifier["path"].split(".")
        if len(path) > 2 and path[0] == "rotor_design" and path[1] in GEOMETRIC_BLADE_TYPES:
            design = get_row(project, identifier["row"])["geometry"]["rotor_design"]
            if selected.get(identifier["row"], design.get("blade_type", "vortex")) != path[1]:
                continue
            design["blade_type"] = path[1]
            with_geometric_defaults(design)
        if identifier["row"] == "" and identifier["path"] == "fluid_name":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("machine.fluid_name requires a value.")
            project["machine"]["fluid_name"] = value
            continue
        if identifier["row"] == "" and identifier["path"].startswith("spanwise."):
            _edit_spanwise(project["machine"], identifier["path"].split(".")[1:], value)
            continue
        row = get_row(project, identifier["row"])
        path = identifier["path"].split(".")
        if path[0] == "axial_interspace_mm" and row["geometry"]["meridional_channel"]["type"] != "axial":
            # The previous family's controls can arrive during the sidebar
            # replacement. An axial-gap field must not reappear in a radial or
            # linear row after the machine-family switch has removed it.
            continue
        target = row["geometry"] if path[0] in GEOMETRY_SECTIONS or path[0] in (
            "parametrization_type", "axial_interspace_mm", "rotor_design", "inlet_coupling") else row
        for name in path[:-1]:
            target = target[name]
        if path[0] == "meridional_channel" and path[-1] not in target:
            # Ignore the old family's controls during a selector transition.
            continue
        if value is None:
            raise ValueError(f"{row['id']}.{identifier['path']} requires a value.")
        if identifier["path"] == "rotor_design.incidence_model" and value == "manual":
            target.pop("incidence_model", None)  # Manual is the default: stored as absent, so job identities stay
            continue
        if path[-1] in INTEGER_KEYS:
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{row['id']}.{identifier['path']} requires an integer.")
            value = int(value)
        target[path[-1]] = value
    # The visible pair controls replace the historical PT/PQ fields together.
    # Keep untouched historical rows unchanged, including inactive rows.
    from turbo_moc.configuration.fluid_inputs import INLET_FIELDS
    for row in project["rows"]:
        for section, legacy in (("method_of_characteristics", ("P0", "T0", "Q0")),
                                ("rotor_design", ("P0_rel", "T0_rel", "Q0_rel"))):
            inputs = row["geometry"].get(section, {})
            if any(name in inputs for name in INLET_FIELDS):
                for name in legacy:
                    inputs.pop(name, None)
    # Selecting a geometry-only rotor blade adds its parameter group (saved values kept).
    for row in project["rows"]:
        design = row["geometry"].get("rotor_design")
        with_geometric_defaults(design)
        if isinstance(design, dict) and design.get("blade_type", "vortex") != "vortex":
            design.pop("incidence_model", None)  # Its selector is hidden for other blade types: manual incidence
    return project

