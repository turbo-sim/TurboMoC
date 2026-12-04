> **App YAML compatibility:** see [Reuse an app project](../workflow_configuration.md) for the shared schema, copy/paste instructions, and 2D/3D restrictions.

> Run the adjacent Python script without arguments. Its configuration path
> resolves relative to the script; this example writes to its adjacent `output/`.
> Package numerical callables require an explicit configuration path and contain
> no references to example YAML locations.

# Frozen MoC stator perturbation workflow

The adjacent runner is a two-phase DOE workflow. Phase 1 solves the reference
MoC project once with geometry perturbations removed from the solver inputs,
then retains the reference YAML's `control_point_displacements` in the frozen
baseline blade. It writes `output/frozen_baseline.json`. Phase 2 loads that
fixed wall and baseline blade, applies the case
`control_point_displacements` or `geometry_uncertainty`, writes a baseline
versus perturbed control-point figure, and generates a new mesh from the
perturbed blade. The case pressure, quality, and back-pressure remain case
inputs for barotropic/Fluent configuration and are never passed to the
phase-2 MoC solve.

When `prepare_only: false`, the runner then builds the barotropic model and
launches Fluent using the case YAML's `fluent` settings. With
`run_case: true`, Fluent initializes and executes the configured solution
strategy after importing the CGNS mesh generated from the perturbed blade.
Case, data, transcript, residual, contour, and `run_summary.json` files are
written below `output/fluent/`.

Run a different case with:

```powershell
python run_perturbed_case.py --baseline base_line_fluent_stator_2D.yaml `
  --case cases/case_1/case_1.yaml --output cases/case_1/output
```

`output/verification.json` records the frozen MoC reference, case operating
conditions, Fluent/barotropic settings, generated perturbed mesh, and the
wall-identity check. The geometry figure is saved before meshing so control
point arrows can be reviewed independently.

This workflow builds a 2D stator passage, creates its barotropic material,
configures Fluent, runs first- and second-order stages, and exports static-pressure
and barotropic Mach-number PNGs with three periodic blade instances. Geometry and
mesh generation are shared with [../gmsh_2D](../gmsh_2D/readme.md).

## Installation and execution

From the method_of_characteristics repository root, install the optional
PyFluent dependency with Poetry's `fluent` extra:

```powershell
poetry install --extras fluent
```

This installs `ansys-fluent-core` without making it a mandatory dependency.
Then install the companion barotropy checkout into the Poetry environment and
run the workflow:

```powershell
poetry run python -m pip install -e ../barotropy
poetry run python -m examples.fluent_2D.run_fluent_case
# Use a different optimizer-generated workflow YAML:
poetry run python -m examples.fluent_2D.run_fluent_case path/to/iteration.yaml
# Equivalent explicit form:
poetry run python -m examples.fluent_2D.run_fluent_case --config path/to/iteration.yaml
```

Fluent must be installed and licensed. The default selects Fluent 2024 R2,
2D double precision and a hidden GUI capable of rendering images. The processor
count is configurable through `fluent.processor_count`.
PyFluent is an optional `fluent` extra; barotropy uses the companion checkout.

Edit the adjacent `workflow_fluent_stator_2D.yaml`, or pass another YAML as the
runner's positional argument/`--config` option. The launcher is small; the
implementation lives in [workflow_2d.py](../../src/turbo_moc/fluent/workflow_2d.py)
and uses the shared `../../src/turbo_moc/geometry/` and
`../../src/turbo_moc/meshing/` modules. Relative paths in each iteration
resolve from that YAML, independently of the optimizer's working directory.

Each invocation calculates a fresh MoC design once. Blade construction and the
barotropic model use that same solved result. This also applies to preparation-only
and case-creation runs.

For a completed solver run, `output/fluent/run_summary.json` contains an
`optimizer` object with absolute inlet/outlet mass flow, inlet/outlet flow
angles in degrees, the outlet velocity used by the objective, and an
`isentropic_reference` containing inlet entropy/enthalpy, outlet pressure,
isentropic outlet enthalpy and velocity. When all values are valid,
`objective_isentropic_efficiency` is `(v_out / v_is)**2`; otherwise
`isentropic_efficiency_status` is `unavailable` with an explanatory error.
The report also includes `mass_weighted_vapor_quality_outlet`, the mass-weighted
outlet average of the barotropic vapor-quality expression.
`duration_s` records the solver simulation stage duration, including failed
runs where the summary can be finalized.

## Configuration

Stator profiles may include `blade_geometry.geometry_uncertainty`. Values are
signed fractions of the profile chord and are applied along the local sampled
profile normal before mesh generation. Use a sparse mapping from
`blade_curve` point indices to values, or a dense list containing one value per
`num_curve_points`; omitted or zero values leave points unchanged. See
[../perturbated_blade](../perturbated_blade/readme.md) for a complete geometry
comparison and Fluent run.

The YAML embeds the app's `machine`, `workflow`, and `rows` blocks, followed by Fluent-only settings. Replace those three blocks with an app download and retain the Fluent-only settings. `row_id` selects the active stator. This 2D workflow requires a linear cascade; use Fluent 3D for axial/radial app geometries. The example embeds the same project as Gmsh 2D. Top-level Fluent viewer switches control this run independently of the app workflow preferences.

| Workflow setting | Purpose |
| --- | --- |
| `output_dir: output` | Root for the three output subfolders below |
| `geometry_figure.save` / `.show` | Export or display blade/passage construction figures |
| `geometry_figure.size`, `.dpi`, `.formats` | Figure dimensions in inches, export DPI and extensions |
| `show_gmsh` | Inspect the generated mesh in Gmsh before Fluent/model preparation |
| `fluent.residual_figure_dpi` | Export resolution of `residuals.png` |
| `prepare_only: true` | Generate the mesh and barotropic model, then stop before Fluent |
| `run_case: false` | Create and save the configured Fluent case without initializing or solving |
| `run_case: true` | Create the case, solve using the strategy below, and save the final case, data and figures |
| `barotropic.pressure_ratio: 8.0` | Barotropic exit pressure = actual inlet pressure / 8 |
| `barotropic.polynomial_degree` | Polynomial degree within each pressure/phase segment |
| `fluent.solution_strategy` | List of dictionaries with `iterations`, `time_scale_factor` and `order: first` or `second` |
| `fluent.max_init_attempts` | Maximum hybrid-initialization/staged-solve attempts after a Fluent divergence; defaults to `1` |
| `fluent.boundaries` | Actual mesh-zone names for inlet, outlet, blade and periodic sides |
| `fluent.residual_equations` | Equation names and their individual normalized residual tolerances |
| `fluent.plot_residuals: true` | Save `residuals.png` using `barotropy.plot_residuals()` |
| `fluent.high_order_relaxation_factor: 0.25` | Enable high-order term relaxation for all flow variables |
| `fluent.density_relaxation: 1.0` | Update density consistently with the pressure-dependent material |
| `fluent.print_transcript: true` | Stream Fluent console output, including each iteration's convergence table |
| `fluent.pressure_contour` / `fluent.mach_contour` | Enable each PNG and choose its filename and pixel dimensions |
| `fluent.periodic_instancing` | Enable native translational display copies; `repeats: 3` shows three blades |
| `reporting.level: INFO` | Workflow progress and summaries; `DEBUG` adds diagnostics, `WARNING` shows warnings/errors |
| `reporting.filename: workflow.log` | UTF-8 execution log under `output_dir`, replaced on each run |

### Execution reporting

Numbered sections follow configuration, the MoC design, blade geometry, mesh
generation, barotropic-model generation, Fluent setup, solving and contour export.
Preparation-only mode has five steps and case-creation mode has six. Each solver
stage announces its spatial order, timescale, iteration budget and stopping rule.
Stages advance directly without intermediate diagnostic reports. After the final
stage, the workflow checks pressure/property extrema, residuals and mass balance.
A final results section lists convergence, residuals and generated files.

Workflow messages are printed to the console and written immediately to
`output/workflow.log` with the same formatting. The file is flushed after every
record. Once logging starts, failures include a traceback in the log, and warnings
identify an unconverged final solution or pressures outside the fitted barotropic range.
All execution-time decorators and measurements have been removed.

Reporting uses Python's standard `logging` module through
[`turbo_moc.reporting`](../../src/turbo_moc/reporting.py). Only the entry point installs
handlers; imported Gmsh and barotropic helpers share them. This does not configure
logging for MoC, Gmsh, barotropy or PyFluent themselves.

With `fluent.print_transcript: true`, Fluent's native convergence table continues
to stream to the terminal. Its detailed native output is saved separately in
`output/fluent/stator_fluent.trn`, including when console streaming is disabled.
The workflow log contains stage headings and final results rather than a duplicate
of every Fluent iteration. MoC's native messages remain unchanged.

### Thermodynamics and boundaries

The barotropic model uses the **same actual inlet state as MoC**, including any
quality adjustment recorded in the solved nozzle. Pressure/quality is resolved
before passing inlet pressure and density to barotropy; a single-phase inlet
uses pressure/temperature.

The barotropic model's exit pressure is configured independently of the MoC
back pressure. With the current YAML, the model covers **251,300 to 31,412.5 Pa**,
while the Fluent pressure outlet remains **95,000 Pa**, from the selected row's `geometry.method_of_characteristics.p_back`.
The model's minimum pressure must be strictly below the CFD outlet pressure;
both must exceed the fluid's triple-point pressure.

The workflow requires `calculation_type: equilibrium` and `efficiency: 1.0`
to follow the MoC inlet isentrope; other values are rejected during validation.
Piecewise polynomials preserve phase boundaries and have continuous values at
segment endpoints. Independent EOS samples check density, viscosity and speed
of sound to within 1% and check positive properties and compressibility.
Viscosity is held at its fitted endpoint outside the fitted range to avoid the
exponential extrapolation underflow found during troubleshooting.

Fluent imports metre-scaled CGNS coordinates (`length_scale: 0.001`), assigns
pressure inlet/outlet conditions, a stationary no-slip blade, and a conformal
translational periodic pair verified against the blade pitch. The inlet total
pressure is resolved from the row's stagnation property pair; zero operating pressure makes gauge pressure equal
absolute pressure. Turbulence intensity and viscosity ratio are configurable.

### Solver and export

The solver is steady, pressure based and coupled, with SST k-omega turbulence
and the energy equation disabled. Density and viscosity use the barotropic
named expressions. Speed of sound, void fraction and vapour quality are
exported as diagnostic expressions; Fluent derives acoustic speed from its
pressure-dependent density expression.

Global pseudo time stepping uses conservative length scales, density
relaxation 1.0 and k/omega relaxation 0.5. The workflow runs **hybrid initialization once before the first stage** by
default. Set `fluent.max_init_attempts` to a larger positive integer to retry
hybrid initialization and the complete stage schedule after a transcript
divergence; the example uses three attempts. Subsequent stages continue from
the preceding solution without reinitializing. The saved setup case also selects
hybrid initialization; `run_case: false` does not execute initialization.
For the expression-based material, Fluent may print that it performs preliminary
standard initialization before hybrid initialization; this is part of Fluent's
hybrid procedure, which finishes before the first solver stage.

The current `fluent.solution_strategy` in `workflow_fluent_stator_2D.yaml` is:

```yaml
solution_strategy:
  - {iterations: 200, time_scale_factor: 0.5, order: first}
  - {iterations: 200, time_scale_factor: 1.0, order: first}
  - {iterations: 200, time_scale_factor: 2.0, order: first}
  - {iterations: 200, time_scale_factor: 4.0, order: first}
  - {iterations: 200, time_scale_factor: 1.0, order: second}
  - {iterations: 1000, time_scale_factor: 3.0, order: second}
```

| Stage | Spatial order | Iterations | Timescale factor | Early convergence stop |
| --- | --- | --- | --- | --- |
| `stage_1` | First | Up to 200 | 0.5 | Enabled at normalized residuals of 1e-6 |
| `stage_2` | First | Up to 200 | 1.0 | Enabled at normalized residuals of 1e-6 |
| `stage_3` | First | Up to 200 | 2.0 | Enabled at normalized residuals of 1e-6 |
| `stage_4` | First | Up to 200 | 4.0 | Enabled at normalized residuals of 1e-6 |
| `stage_5` | Second | Up to 200 | 1.0 | Enabled at normalized residuals of 1e-6 |
| `stage_6` | Second | Up to 1000 | 3.0 | Enabled at normalized residuals of 1e-6 |

Each block's `order` switches pressure, density, momentum, k and omega together.
Every block stops as soon as all configured residual tolerances are met or its
maximum iteration count is reached, then advances to the next block. Convergence
in an earlier block does not skip subsequent blocks or the switch to second order.
The strategy can contain first- or second-order blocks in any sequence.
Fluent exceptions abort the run immediately. After the final block, the workflow
checks the overall transcript for numerical failures, computes pressure/property
extrema and inlet/outlet mass balance, and reads/plots the residual history.
Failed solution data are not saved. There are no intermediate diagnostic reports
or case/data checkpoints.

High-order term relaxation is enabled with factor 0.25 and Fluent's **Flow Variables
Only** selection, which includes the SST turbulence quantities. This follows the
[Fluent 2024 R2 HOTR controls](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/flu_ug/flu_ug_sec_solve_choose_disc.html).

Residual equations and individual tolerances are defined under
`fluent.residual_equations`. Barotropy's `read_residual_file()` reads the overall
transcript for the CSV and summary. With `fluent.plot_residuals: true`, its
`plot_residuals()` function draws the residual history, saved as one PNG.

After solving, Fluent renders two contours over the entire fluid domain:

- `contour_pressure.png`: static pressure in Pa. Zero operating pressure makes this
  equal to absolute static pressure.
- `contour_mach.png`: the named expression `barotropic_mach_number`, defined as
  `VelocityMagnitude / barotropic_speed_of_sound`. This uses the acoustic-speed
  expression fitted by barotropy.

Native Periodic Instancing translates the displayed domain by minus the blade
pitch in x, with three repeats by default, matching the GUI panel. These are
graphics copies; the solver still computes one periodic passage. Set
`fluent.periodic_instancing.enabled: false` to display one passage. Both contour
definitions and the instancing settings are stored in the saved cases. The PNGs
show the final iterate, which may be unconverged.

## Outputs

With the current YAML, outputs are under `examples/fluent_2D/output/`;
`output_dir` selects their root location and resolves relative to the supplied
YAML. There are no packaged YAML defaults or special-case output locations.

The root `workflow.log` covers the entire execution, including preparation and
Fluent shutdown. Its filename is configurable under `reporting`.

| Folder | Files |
| --- | --- |
| `barotropy/` | Fluent expressions (safe text/JSON and raw comparison), inlet state, fit validation, phase diagram and property-fit figures |
| `gmsh/` | Geometry PNG/SVG, CGNS mesh, mesh PNG, quality report HTML/JSON/CSV/PNG |
| `fluent/` | Final `stator_fluent.cas.h5` and matching `stator_fluent.dat.h5`, overall `stator_fluent.trn`, setup/run summaries, residual CSV and optional PNG, `contour_pressure.png`, `contour_mach.png` |

The table describes a complete run with the current enabled export settings.
Geometry figures, barotropic figures, mesh reports and each Fluent contour have
their own switches. `prepare_only: true` generates mesh/model artifacts and the
workflow log without launching Fluent; it takes precedence over `run_case` and
does not require PyFluent, but still requires barotropy and valid workflow settings.

The setup case is saved before initialization. After the final block and solution
checks, Fluent writes the final case and matching data together, replacing the
setup case at the same filename. The case retains the final block's discretization,
timescale and solver settings; the data contain the final solution. This also
happens when convergence stops the final block early. To view or resume the
solution in Fluent, read the case and its matching data file.
With `run_case: false`, this run produces only the setup case, setup summary
and overall transcript in this folder.

A run that reaches its iteration limit with valid fields also saves the final
case/data pair; `run_summary.json` reports `converged: false`. Solver failures
or invalid final fields prevent this final save. The summary records the saved
`case_file` and `data_file` paths after the paired write succeeds.

The run summary records requested and actual iterations for each stage, spatial
order, timescale factors, hybrid initialization, final residuals, pressure/property
extrema, inlet/outlet mass flows, mass imbalance and whether pressures exceed
the thermodynamic fit. The `diagnostics` object contains only the final checks.
Its `converged` flag requires all residuals at or below their configured
tolerances and relative mass imbalance below 0.1%. Completing the iteration
budget alone does not imply convergence. Failed stages retain the transcript
for diagnosis; failed solution data are not saved.

The pressure ratio is set by YAML rather than by the outlet boundary condition.
Local static pressure can leave the fitted range even when the outlet pressure
is inside it. Such cells use extrapolation or endpoint limits and set
`pressure_outside_fit: true` in the run summary; the independent EOS accuracy
checks apply within the fitted pressure range.

On repeat runs, generated files use the same names and are overwritten without
interactive prompts or timestamped case copies. Historical files from the earlier
workflow are not removed automatically. The MoC design, mesh and property artifacts are regenerated.
The Fluent transcript is cleared before recording, so residual plots and iteration
counts include only the current run.

## Source files and checks

| File | Responsibility |
| --- | --- |
| `run_perturbed_case.py` | Thin script using its adjacent YAML and output folder |
| `../../src/turbo_moc/fluent/workflow_2d.py` | YAML loading, shared mesh orchestration, Fluent configuration, staged solve, periodic instancing and both PNGs |
| `../../src/turbo_moc/fluent/barotropic_model.py` | Inlet resolution, model generation, piecewise fits, validation and safe expression export |
| `../../src/turbo_moc/workflows/nozzle.py` | Fresh MoC solve and converged-wall validation |
| `../../src/turbo_moc/geometry/passage_2d.py` | Planar blade construction and periodic passage definition |
| `../../src/turbo_moc/meshing/mesh_2d.py` | Gmsh mesh generation, mesh checks, CGNS export and quality reports |
| `../../src/turbo_moc/configuration/planar.py` | Shared planar design/mesh YAML reader and validation |
| `workflow_fluent_stator_2D.yaml` | Workflow, thermodynamic range, solver, iteration and image settings |
| `../../src/turbo_moc/reporting.py` | Shared console/file reporting, numbered sections, summaries and failure tracebacks |

For the fast mesh/Fluent automation smoke suite, run:

```powershell
poetry run pytest tests/test_stator_mesh.py tests/fluent -q
```

The Fluent module checks inlet/fit consistency, case-only creation and cleanup,
hybrid startup, stage transitions after early convergence, final-only checks and
case/data saving, numerical failures and both contour exports. Fluent sessions and
the barotropy residual reader are mocked; no Fluent installation/license or companion
barotropy checkout is needed. The fit check uses jaxprop and real equilibrium EOS
states. These checks do not validate the live Fluent settings API or rendering.

For a full execution check, run the current example using the command above, then inspect
`setup_summary.json`, `run_summary.json`, the overall transcript and the images.

The Python files use Black formatting, descriptive helper functions, docstrings
and comments explaining thermodynamic and solver choices. To format them again,
install Black as a local development tool and run:

```powershell
poetry run python -m pip install black
poetry run python -m black src/turbo_moc/fluent examples/fluent_2D
```

Black is not required to run the workflow.

The Fluent workflow owns its geometry-figure and Gmsh-viewer settings independently
of the mesh-only example. `show_gmsh: false` keeps automated runs unattended;
`true` opens the generated mesh and waits for that window to close. Construction
viewing behaves the same way when `geometry_figure.show` is enabled. Output and
logging paths continue to resolve from this workflow's YAML. No runner flags
are needed; older Fluent YAML copies should replace `save_geometry_figure`
with the `geometry_figure` mapping and add `show_gmsh` and residual figure DPI.
