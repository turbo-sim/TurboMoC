"""Design the stage with the app pipeline and open a configured, unsolved 3D Fluent case."""

import json
import sys
import time
from pathlib import Path

import yaml

from . import case, design

VELOCITIES = ("x-velocity", "y-velocity", "z-velocity")


LIQUID_START_MARGIN = 1.02   # uniform start pressure / p_sat(T0) for a liquid inlet (stage_80: 1.0 MPa, p_sat 978 kPa)


def liquid_inlet(parameters):
    """p_sat(T0) [Pa] when the stator inlet is a subcooled or saturated liquid (IMPROVEMENTS item 7), else None.

    ``parameters``: the stator ``method_of_characteristics`` block (PT or PQ inputs, ``fluid_name``).
    """
    import jaxprop as jxp
    from ...configuration.fluid_inputs import inlet_values
    values = inlet_values(parameters)
    fluid = jxp.Fluid(parameters["fluid_name"])
    critical = getattr(fluid, "critical_point", None)
    pressure = float(values["inlet_property_1"])
    if critical is None or pressure >= float(critical.p):
        return None
    saturated = fluid.get_state(jxp.PQ_INPUTS, pressure, 0.0)
    if values["inlet_property_pair"] == "PQ_INPUTS":
        return float(saturated.p) if float(values["inlet_property_2"]) <= 0.0 else None
    temperature = float(values["inlet_property_2"])
    if temperature >= float(saturated.T):
        return None
    return float(fluid.get_state(jxp.QT_INPUTS, 0.0, temperature).p)


def resolve_start(options, parameters):
    """The ``start`` block that ``solve`` uses: the user's, or the liquid-inlet default, or None (hybrid).

    Hybrid initialization diverges in continuity within ~15 iterations on a flashing liquid inlet (stage_80,
    R245fa); a uniform liquid at rest just above the flash pressure survives. So a liquid inlet without a ``start``
    block gets ``{pressure: 1.02 p_sat(T0), outlet_pressures: []}``, and this is printed. ``start: false`` keeps the
    hybrid initialization.
    """
    start = options.get("start")
    if start is False:
        return None
    if start is not None:
        return dict(start)
    flash = liquid_inlet(parameters)
    if flash is None:
        return None
    return {"pressure": LIQUID_START_MARGIN * flash, "outlet_pressures": [], "reason": "liquid inlet"}


def start_from_rest(settings, start, velocities=VELOCITIES):
    """Fluid at rest at a uniform pressure, then the outlet pressure lowered step by step (optional).

    Near the saturated liquid the density falls by orders of magnitude through
    the stage; a hybrid initialization then starts far from a consistent field
    and the inlet reverses or the solver diverges. Ramping the outlet establishes
    the flow subsonically first.

    ``start``: ``pressure`` [Pa, gauge = absolute, operating pressure 0; default the inlet total pressure],
    ``k`` [m2/s2] and ``omega`` [1/s] (default Fluent's), ``outlet_pressures`` [Pa] (default none), with
    ``iterations`` and ``time_scale_factor`` for each ramp step.
    """
    from ..common import set_order
    inlet = settings.setup.boundary_conditions.pressure_inlet
    outlet = settings.setup.boundary_conditions.pressure_outlet
    total = inlet[inlet.get_object_names()[0]].momentum.gauge_total_pressure.value()
    back = outlet[outlet.get_object_names()[0]].momentum.gauge_pressure
    target = back.value()
    initialization = settings.solution.initialization
    initialization.initialization_type = "standard"
    initialization.reference_frame = "absolute"
    # pyfluent's compute_defaults is inactive here and its TUI form does nothing: write the defaults explicitly
    initialization.defaults["pressure"] = float(start.get("pressure", total))
    for component in velocities:
        initialization.defaults[component] = 0.0
    for name in ("k", "omega"):
        if name in start:
            initialization.defaults[name] = float(start[name])
    print(f"    start: standard initialization at rest, {float(start.get('pressure', total)) / 1e3:.1f} kPa"
          + (f" ({start['reason']})" if "reason" in start else ""), flush=True)
    initialization.standard_initialize()
    ramp = list(start.get("outlet_pressures", []))
    if ramp:
        set_order(settings, first_order=True)
        settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor = (
            start["time_scale_factor"])
    for pressure in ramp:
        back.value = pressure
        print(f"    start-up: outlet {pressure / 1e3:.0f} kPa, {start['iterations']} iterations")
        settings.solution.run_calculation.iterate(iter_count=start["iterations"])
    back.value = target


def solve(solver, options, velocities=VELOCITIES):
    """Initialize and run the staged solution strategy, each stage with its own order and time scale."""
    from ..common import set_order
    settings = solver.settings
    if options.get("start") not in (None, False):
        start_from_rest(settings, options["start"], velocities)
    else:
        settings.solution.initialization.initialize()
    for stage in options["solution_strategy"]:
        set_order(settings, first_order=stage["order"] == "first")
        settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor = (
            stage["time_scale_factor"])
        print(f"    {stage['iterations']} iterations, {stage['order']} order")
        settings.solution.run_calculation.iterate(iter_count=stage["iterations"])


def main(config_file):
    config_file = Path(config_file).resolve()
    workflow = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if "project_file" in workflow:
        workflow["project_file"] = str((config_file.parent / workflow["project_file"]).resolve())
    output_dir = (config_file.parent / workflow["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Blade designs and 3D meshes (app jobs)")
    project, registry = design.prepare(workflow, output_dir)
    point, summary = design.write_operating_point(output_dir, project, registry)
    print("    operating point:", json.dumps({key: value for key, value in summary.items() if key != "design"},
                                              default=float)[:400])

    from ..barotropic_model import generate_barotropic_model
    from ..common import load_dependencies
    barotropy, pyfluent = load_dependencies(False)
    print("2/5 Barotropic model along the stator inlet isentrope")
    parameters = dict(point["stator_config"]["method_of_characteristics"])
    if "backend" in workflow["barotropic"]:
        parameters["backend"] = workflow["barotropic"]["backend"]
    expressions, state = generate_barotropic_model(barotropy, {"nozzle": parameters}, point["nozzle"],
                                                   workflow["barotropic"], output_dir / "barotropy")

    options = dict(workflow["fluent"])
    start = resolve_start(options, parameters)
    options["start"] = start
    if start and start.get("reason"):
        print(f"    liquid stator inlet: standard start at {start['pressure'] / 1e3:.1f} kPa (1.02 p_sat(T0)), "
              "not hybrid; set fluent.start: false to keep hybrid")
    print(f"3/5 Launch Fluent ({options['ui_mode']}) and import the stage mesh")
    fluent_dir = output_dir / "fluent"
    fluent_dir.mkdir(exist_ok=True)
    launched = time.time()
    solver = pyfluent.launch_fluent(product_version=options["product_version"], mode="solver", dimension=3,
                                    precision="double", processor_count=options["processor_count"],
                                    ui_mode=options["ui_mode"], start_timeout=options["start_timeout"],
                                    cwd=str(fluent_dir), cleanup_on_exit=False, start_watchdog=False)
    print("4/5 Configure materials, rotating rotor zone, mixing plane, periodicity and boundaries")
    if options.get("rotor_only", False):  # Rotor alone with the design relative inflow (Smith-chart screening)
        inflow = case.design_relative_inflow(output_dir, point)
        print("    rotor only, design inflow:", json.dumps(inflow, default=float))
        configured = case.configure_rotor_only(solver, output_dir / "mesh" / "stage.cgns", state, expressions, point,
                                               options, inflow)
    else:
        configured = case.configure_stage(solver, output_dir / "mesh" / "stage.cgns", state, expressions, point, options)
    case_file = fluent_dir / options["case_filename"]
    solver.settings.file.batch_options.confirm_overwrite = False
    solver.settings.file.write_case(file_name=str(case_file))
    (fluent_dir / "setup_summary.json").write_text(json.dumps(
        {**configured, "inlet_state": state, **summary, "case_file": str(case_file)}, indent=2, default=float),
        encoding="utf-8")
    print(f"5/5 Case saved: {case_file}")
    if options.get("solve", False):
        print(f"    Solve ({'standard start' if options['start'] is not None else 'hybrid initialization'}, staged strategy) "
              "and save case and data")
        from ..divergence import save_checked
        try:
            solve(solver, options)
            save_checked(solver, case_file, launched)  # raises on divergence, after saving <name>_diverged
            print(f"    Solved case and data saved: {case_file}")
        finally:
            if options["ui_mode"] == "no_gui":
                solver.exit()
    elif options["ui_mode"] == "no_gui":
        from .planar import close_fluent
        close_fluent(solver, fluent_dir)
    else:
        print("    Fluent is open: check the setup, initialize ("
              + (("standard, at rest, " + (f"{options['start']['pressure'] / 1e3:.1f} kPa"
                                           if "pressure" in options["start"] else "inlet total pressure"))
                 if options["start"] is not None else "hybrid") + ") and run the calculation.")
    return case_file


if __name__ == "__main__":
    main(sys.argv[1])
