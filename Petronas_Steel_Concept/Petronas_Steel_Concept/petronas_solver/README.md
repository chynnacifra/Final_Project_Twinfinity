# Petronas Solver

Python project scaffold for a conceptual, Petronas-inspired twin-tower steel
frame. The model is not designed or construction-ready. Its AISC unity check
is a screening feature only; unverified inputs produce incomplete checks, and
the feature is not a verified or code-certified member-design workflow.

## Status

The PySide6 editor is integrated with the structural model, load-case editor,
background solver, model checks, and results views. The headless command-line
entry point is a project-name stub; it is not a separate analysis workflow.
Core element stiffness, sparse global assembly, support maps, optional rigid
floor diaphragm constraints, load-case solving, reactions, and equilibrium
checks are available as modules.

## Application revision tracking

The application header displays the semantic version stored in `version.py`.
The `.githooks/post-commit` hook automatically updates the version and
`CHANGELOG.md` after each Git commit, then stages those metadata changes for
the next commit. This avoids rewriting commits; the version badge updates
immediately, while the history change is included in the following commit.
Use `feat:` or `minor:` for a minor revision; use `major:`, a breaking-change
marker such as `feat!:`, or a `BREAKING CHANGE:` footer for a major revision.
Other commit messages default to a patch revision. To enable it in a fresh
clone, run `git config core.hooksPath .githooks`. Earlier revisions are not
reconstructed because the repository has no tagged release history.

## Install

Use Python 3.10 or later. In PowerShell, from this directory:

```text
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the application

From the directory containing the `petronas_solver` package:

```text
python -m petronas_solver --gui
```

Without `--gui`, the command prints the project name and exits. Run the tests
from the package's parent directory:

```text
python -m pytest -q petronas_solver/tests
```

## Multicore analysis

The sparse solver requests up to eight BLAS threads during factorization and
back-substitution, bounded by the available CPU count. For large models with
multiple result cases, member-force recovery can also use up to four worker
processes. Qt and Matplotlib model loading and viewport drawing remain on the UI
thread.

## Core model data classes

`core.model` defines `Node`, `Member`, `Support`, `Release`, `Diaphragm`, and
`StructuralModel`. Node coordinates and member lengths use meters; the global
axes are right-handed with Z vertical and positive upward. Member beta angles
are in degrees. Support and release tuples use the order
`(ux, uy, uz, rx, ry, rz)` and must contain exactly six booleans. A diaphragm
defaults to constraining `UX`, `UY`, and `RZ`.

Add entities through `StructuralModel.add_node`, `add_member`, `add_support`,
and `add_diaphragm`. Member endpoints, support nodes, and diaphragm nodes must
already exist. Editing an attached node or member marks `results_stale` true;
new model changes do the same. `summary()` returns node, member, and support
counts, and `member_length(id)` returns the geometric length in meters.

### Structural model definition and traceability

The core model retains the required structural-definition data for B1/B6/B8/B9:

- `Node` stores `id`, `x`, `y`, `z`, plus optional `story` and `grid` metadata,
  so story and grid assignments are retained as part of the saved model.
- `Member` stores `id`, start/end node IDs, member type, section label, material
  label, beta angle, and end releases; the CSV importer validates the geometry,
  zero-length members, and missing endpoints before it adds nodes and members.
- `StructuralModel.analysis_assumptions` and `analysis_limits` record the
  analytical assumptions and declared limits such as a 3D linear-elastic frame,
  Z-up axes, diaphragm idealization, and the conceptual member-design exclusion.
- `save_model(...)` and `load_model(...)` preserve geometry, unit metadata,
  supports, diaphragms, load cases, assumptions, and limits, and a reopen test
  verifies the geometry and IDs are retained without lost data.

This is the project-level evidence for the B1/B6/B8/B9 checklist items: the
model is explicitly defined, limits are stated, and every reopen/analysis cycle
retains the same identifying input data and analytical assumptions.

## Importing the Petronas CSV geometry

`core.io_csv.load_petronas_csv(nodes_path, members_path)` reads the exact
`NodeID, X, Y, Z` and `MemberID, StartNodeID, EndNodeID, MemberType` headers
using Python's standard-library `csv` module. It validates IDs, member endpoint
references, member types, malformed rows, and zero-length geometry; applies fixed six-DOF supports to nodes with
`abs(Z) <= 1e-6 m`; and prints total node/member/support counts and member
counts by type.

## Project requirements checklist

`data/project_requirements.csv` records the agreed project scope, geometry,
analysis constraints, and implementation requirements. Its `status` column
distinguishes confirmed requirements, verified geometry, derived values,
user-specified inputs, unverified values, and items removed from scope. The
selected material label is A992. The A992 material row is marked
`VERIFIED - source`; its notes document that the RISA workbook's Fu=58 ksi
entry was rejected as conflicting, while the project retains Fu=450 MPa as
the A992M metric value.
The project uses the supplied project section catalog and does not read or
depend on an external section workbook at runtime.

`data/member_type_assignments.csv` supplies section labels, material labels,
release masks, verification status, and source citations by member type and
floor zone. All 32 rows now use real labels from `sections.csv` and the A992
label, and remain `TRIAL - not designed`; data-integrity checks do not make
the mapping an engineering design recommendation.

The bridge-leg assignment is intentionally asymmetric: the leg ends at the
internal nodes 4493-4496 are moment-continuous, while the tower-tip ends remain
pinned. The original all-pinned leg/tie subassembly formed a rotational
mechanism and made the full model stiffness matrix singular; this correction
is a conceptual connectivity assumption, not a verified connection design.

`data/materials/materials.csv` stores material properties in Pa and kg/m^3.
Its A992 row is `VERIFIED - source`. The RISA workbook says Fu = 58 ksi
(399.896 MPa), versus 450 MPa retained for A992M; the rejected RISA value and
the cited AISC 65 ksi (448 MPa) ASTM A992 minimum are recorded in the row
notes.
`data/sections/sections.csv` stores area in m^2, inertias and torsion constant
in m^4, dimensions in m, and mass per length in kg/m. Its provided mm and mm^4
values have been converted to SI; Iy is the source weak-axis inertia and Iz
the source strong-axis inertia. The section records are checked against the
AISC Shapes Database v16.0 and marked `VERIFIED - source`.

`properties.type_table.apply_type_table(model)` applies the assignment table.
The CSV property loaders reject missing rows and nonpositive properties.
Before any analysis, call
`core.checks.require_analysis_ready(model)`. It requires every used assignment
to be marked `VERIFIED` with a source citation, each member to match its
assignment, and each referenced material/section to have a complete positive
property record marked `VERIFIED` with a source citation. The supplied
Petronas model is expected to fail this check because the assignment table is
still `TRIAL - not designed`; verified property records do not validate the
member sizes. A status flag is not a substitute for checking those sources.

The user-selected A992 label and current trial assignment do not establish
that these member sizes are suitable for the tower. The core solver does not
enforce the readiness check; call it before treating any project-model result
as a verified analysis. A member-design module is not implemented, and solver
results do not establish that the model is suitable for the tower.

## Load combinations and response envelopes

`loads.combinations` keeps the basic cases `D`, `SD`, `L`, `WX`, `WY`, `EX`,
and `EY` separate from editable LRFD, ASD, and serviceability combination
rows. Combination factors default to unset, and every new row is marked
`UNVERIFIED`; no NSCP factors are supplied. Enter and cite factors only after
checking the selected project code edition and its primary source. Rows marked
`VERIFIED` require a nonempty source citation.

`combine_solved_cases` linearly superposes solved basic-case displacement and
reaction vectors (and any supplied scalar response values). This is valid
only for linear analysis with the same stiffness, supports, releases, and
boundary conditions in every case. The current solver does not recover
member end forces or story responses, so populate `member_responses`,
`story_responses`, and `support_responses` from verified postprocessing before
requesting their envelopes. `build_envelope` reports max/min values with the
governing combination ID and response location; it raises an explicit error
when no scalar responses were provided rather than presenting an incomplete
envelope as complete.

The GUI Results panel includes Member envelope and Story envelope tabs. These
tables list the governing combination, entity, quantity, extreme, value, and
location when corresponding response maps are supplied. They remain empty when
member/story postprocessing has not supplied data; displacement values are not
used as fabricated substitutes.

## Skybridge Lab

The Home ribbon's **Study** group opens Skybridge Lab. It uses `BRIDGE_*`
member types first, then detects inclined candidates in the plan gap between
the two tower footprints at the suggested bridge elevations. The preview
highlights candidates in 3D, supports selection by member type, and allows the
elevation window and individual member checks to be adjusted. Member Groups
are derived from `member_type`; the saved model does not have a separate
user-defined group object.

Select an existing session combination or create one from the supported
D/SD/L/WX/WY/EX/EY cases. If the Results panel is currently showing a
combination, that combination is preselected. Otherwise the first available
definition is offered by default. Definitions remain session-only, matching
the current model format; load cases are not modified.

Each scenario is assembled on a deep copy and solved again with the sparse
solver because the stiffness changes:

1. **No bridge** removes the confirmed bridge and strut members. Nodes that
   become isolated keep their original node/DOF indices, are restrained only
   in the copied model to eliminate disconnected zero-stiffness DOFs, and have
   their combination loads omitted. Loads at nodes still connected to a tower
   remain, since the current nodal-load model cannot identify a load's source
   member. Skybridge-floor diaphragms are also disabled in this scenario so
   they cannot create a hidden kinematic link between the towers.
2. **Pinned bridge** retains the members and releases the local `RY`/`RZ`
   bending rotations at selected-member ends shared with tower members. Axial
   and shear transfer remains; local `RX` torsion is retained to match the
   editor's established Pinned convention. A real connection detail should
   determine whether torsion should also be released.
3. **Rigid bridge** retains the members and clears all end-release flags at
   those tower connection ends, making this the explicit rigid reference even
   if the open editor is currently set to Pinned.

The three copies use the same nodes, sorted-node DOF ordering, load factors,
and diaphragm settings. A singular or otherwise unstable case is reported
alongside the stable results instead of terminating the comparison. The
background worker checks cancellation between scenarios; an in-progress
sparse factorization is allowed to finish before cancellation takes effect.
The source model, its results, and its load cases are not marked stale or
changed by the study.

The comparison reports roof X/Y displacement per tower, maximum displacement,
average-level resultant inter-story drift and its elevation, base reactions
for each tower and the total (overturning moments about the global origin),
peak bridge/strut forces, peak tower moment, peak support reaction, solve time,
and global force/moment equilibrium residuals. Scenario identifiers are shown
with their labels: A - No bridge, B - Pinned bridge, and C - Rigid bridge
(reference). Displacement is shown in mm, drift in percent, force in kN, and
moment in kN*m. Relative changes use `(A or B - C) / |C| x 100`; positive
values mean larger than the rigid reference, while `N/A` marks unavailable
comparisons, zero references, or non-comparable metrics. Hover over metric
names for definitions. The findings explain key comparisons and note that
force and moment results are demands, not capacity checks. **Export to report**
writes labeled PNG/CSV assets and a calculation-report PDF with the complete
metric comparison, definitions, findings, scenario summary, and charts.

For a hand-checkable smoke test, `tests/test_skybridge_lab.py` builds two
fixed-base portal frames with a bridge chord, a bridge diagonal, and one
inclined strut. It verifies automatic selection, member removal, pinned and
rigid release masks, source-model/result preservation, equilibrium, and the
three re-solves. Run it with
`python -m pytest tests/test_skybridge_lab.py tests/test_calc_report_pdf.py`.

## Gravity, wind, and seismic load generators

Open **Advanced > Demo generators** to create load cases from editable inputs.
Gravity prompts for DL, SDL, and LL in kPa and skybridge deck areas; D includes
member self-weight plus floor DL, while SDL and LL are separate cases. Nodal
floor loads are formed from the model's tributary areas. Wind prompts for the
risk category and basic speed, exposure, Kzt, Kd, gust factor, enclosure/Cp,
and X/Y direction. It reports height-dependent qz, story pressures and forces,
base shear, overturning moment, and an arrow field in the 3D view. Seismic
prompts for zone, soil, near-source factors, I, R, live-load participation,
and period method; it uses stored D/SDL/L cases to calculate floor weights,
base shear, Ft, and floor forces.
Wind story forces are distributed to the tower perimeter nodes by projected
tributary width; the declared eccentricity is distributed as nodal torsion.

Each generator displays a calculation-basis report, its level-by-level
schedule, and an equilibrium check. A **Show calculation sheet** button lists
the equations and substituted results. Generated cases are stored as named
basic cases and solved together once; existing combinations can refer to them
through the D/SD/L/WX/WY/EX/EY aliases.

The controls below the 3D model animate the selected solved displacement
vector: gravity ramps from zero to full load, wind varies from zero to full
load as an illustrative gust cycle, and seismic oscillates the equivalent
static vector. Play, pause, stop, speed, frame count, loop, and displacement
exaggeration are available; GIF and MP4 export require the corresponding
Matplotlib writer. Frames scale one static solution and do not perform a
transient or nonlinear analysis. The wind arrow length scales with qz, and the
displacement legend tracks the displayed frame.

These are educational calculations, not a design certification. Review every
input and source. In particular, NSCP 2015 requires dynamic analysis for
structures at least 75 m tall; the 264 m concept model's equivalent-static
seismic case is therefore flagged and must not be used as a design result.

## Sparse stiffness assembly

`core.elements` provides the Z-up 3D frame element stiffness operations.
`core.solver.assemble_global_stiffness(model)` assembles assigned member
stiffnesses into a symmetric CSC matrix with six DOFs per node in
`(UX, UY, UZ, RX, RY, RZ)` order; node IDs are sorted for deterministic matrix
indices. For the supplied model the full matrix is 26,976 by 26,976.
`build_dof_maps(model)` maps fixed supports to restrained reduced DOFs and
builds the rigid-diaphragm transformation for 25-node tower floors. Bridge-only
nodes are excluded from inferred tower floor groups; floors 41 and 42 are
disabled by default. Pass `disabled_diaphragm_floors=()` to
`build_dof_maps` or `assemble_global_stiffness` to request every inferable
floor. The assembled matrix remains full-size; call
`reduce_global_stiffness(matrix, dof_maps)` to apply diaphragm constraints.
`solve(model, load_vectors)` accepts either a single full-size load vector or
a mapping from case names to full-size vectors. It factorizes the constrained
free stiffness once for all named cases, returns full displacement and support
reaction vectors, and includes the `K u - F` residual and free-DOF residual
norm for each case. Singular systems raise `SolverError`; zero-pivot reports
include likely node/DOF locations when available. Unloaded free rotational
DOFs with exactly zero stiffness (such as released member-end rotations) are
not silently restrained. With rigid diaphragms enabled, each load case also
exposes `diaphragm_reactions`: six-component constraint reactions at constrained
slave nodes plus the balancing master-node contribution. These are separate
from support reactions and can be supplied to `core.results.joint_equilibrium`
through its `diaphragm_reactions` argument.
omitted from factorization; a load on one is an error. Zero-stiffness
translational DOFs remain a singularity rather than being silently omitted.

`global_equilibrium_check(model, loads, reactions, ref_point=(0, 0, 0))`
returns the force and moment residuals about the supplied global reference
point. Both vectors must use the full sorted-node DOF ordering described above.
All outputs are numerical solver checks only; the tower member assignments
remain `TRIAL - not designed`.

## Detailed analysis-results PDF

The GUI's Detailed Results Report gathers every available solved load case and
combination in the selected sections. It includes per-node displacements,
support reactions, analysis summaries, and per-member local end actions plus
sampled minimum/maximum axial force, both shear components, torsion, and both
bending moments. Response diagrams include a 50× visually exaggerated deformed
shape, reaction contour, axial force, shear-Y, and bending-moment-Y for each
solved result; the selected case is simply shown first. Result tables use the
selected display units, while diagram axes retain solver units. Full reports
can be large. Results are analysis outputs, not member-capacity checks or
certification of design adequacy.

## Calculation report PDF

`outputs.calc_report_pdf.generate_calculation_report(model, output_path, run)`
creates a calculation report with a generated run ID, model identity, member
type and release table, supplied load/wind/seismic schedules, combinations,
solver residual summaries, supplied governing results, validation evidence,
warnings, and limitations. Pass a `CalculationReportRun` when typed run
metadata or post-processing schedules are available; missing schedules are
reported as missing rather than synthesized. The report includes a table of
contents, page numbers, and a `STALE RESULTS` watermark whenever
`model.results_stale` is true. It intentionally reports no member design
metrics and does not invent NSCP values or references.

## Coordinated drawing set

`outputs.drawings_pdf.generate_drawings_pdf(model, output_path, options)` writes
a nine-page vector PDF from the actual model entities: four S-101 setback-zone
plans, S-102 skybridge plans, S-103 roof plan, S-201 front elevation, S-202
side elevation, and S-301 skybridge section. Each page includes model-derived
member lines, level/elevation marks, grid bubbles, legends, section labels
where available, title-block metadata, scale text, and the conceptual-model
warning. The exporter does not create decorative geometry in place of missing
analysis members; an empty view is reported by the resulting sheet rather than
being presented as a structural drawing.

## CSV result exports

`outputs.csv_export.export_csv_results(model, output_directory, run)` writes
run-ID-named CSV files for nodes, members, reactions, displacements, recovered
member end/station forces, envelopes, floor displacement and drift rows, and
story/base-shear responses. Every file begins with a metadata row containing the
run ID, date, and units, followed by a unit-labelled header row. Optional
post-processing schedules are exported only when supplied; missing schedules
remain empty rather than being synthesized. Nodal vectors use sorted node IDs
and `(UX, UY, UZ, RX, RY, RZ)` ordering.

## A1 landscape poster

`outputs.poster_a1.generate_poster_a1(model, output_pdf, run, options)` writes
an A1 landscape PDF and a PNG at the requested DPI from the same
`CalculationReportRun` data used by the calculation report. It includes the
actual model projections, annotated plan and elevation, workflow, numerical
method, load summary, supplied force diagram and deformed shape, validation
evidence, run identity, key findings, limitations, and the required statement
that the topic was assigned by the course professor. Missing schedules are
shown as missing; the poster does not invent numerical results or report member
design metrics. A stale model receives a visible `STALE RESULTS` watermark.

## Validation report

`validation.validation_report.generate_validation_report(output_path, run)`
generates a PDF from `validation/benchmark_data.json` and
`validation/benchmark_results.txt`. It records the simply supported beam,
cantilever, and portal assumptions, reference comparison tables, proposed
tolerances, refinement evidence, equilibrium evidence, invalid-model test
results when supplied, warnings, and the conclusion that benchmark agreement
does not validate the full Petronas frame. A blocked or singular full-model
equilibrium run remains blocked in the report; it is never converted to a
pass.

## Load case data and self-weight

`loads.cases` defines `NodalLoad`, `MemberUniformLoad`, `MemberPointLoad`,
`FloorAreaLoad`, and `LoadCase`. Load-case categories are `Dead`, `SuperDead`,
`Live`, `WindX`, `WindY`, `SeismicX`, and `SeismicY`. All modeled loads use SI
units. NSCP coefficients are not inferred by these data classes.

`self_weight_loads(model, direction="-Z")` calculates member weight from
`section A * member length * material unit_weight_kN_m3`, converts kN/m³ to
N/m³, and transfers the consistent vertical load to both end nodes. Inclined
members receive equivalent end couples; released local end rotations do not
receive those couples. The result prints a member-type and grand-total table
in N and kN and can be converted to the solver's full nodal vector with
`SelfWeightResult.as_vector(model)`. The calculation requires assigned
material/section records and a declared material unit weight. It does not infer
floor dead or live loads.

Each `LoadCase` carries a `self_weight_factor`; when assembling the complete
set of basic cases, call `validate_self_weight_assignment(load_cases)` to
require exactly one positive self-weight assignment and prevent duplicated
member self-weight between cases.

## Floor tributary-area load transfer

`loads.tributary.distribute_area_load(model, floor_id, q_kPa)` processes both
towers for a numbered floor. The tower perimeter is recovered from the 16
nodes connected by same-floor `BEAM_PERIMETER` members; the core is identified
as the convex hull of the 9 nodes connected by same-floor `BEAM_CORE` members.
The core polygon is reported but remains inside the gross loaded floor area.

The allocation method is a nearest-member-midpoint Voronoi partition: the
perimeter is ear-clipped into triangles, and each triangle is clipped by the
half-planes defining each floor beam/girder midpoint's Voronoi region. Eligible
members are same-floor `BEAM_CORE`, `BEAM_PERIMETER`, and `GIRDER_RADIAL`
members. This partitions the whole perimeter exactly and preserves area, but
is a geometric allocation idealization—not a slab finite-element analysis or
a code-based one-way/two-way action determination.

The returned `FloorLoadDistribution` provides the loaded polygon area, core
area, each member's tributary area and uniform line load (kN/m), and consistent
equivalent nodal forces/moments (N and N*m). `tributary_table()` formats the
floor/member schedule; `as_vector(model)` creates a solver vector. Use
`plot_tributary_areas(distribution, "Tower A")` to plot the allocated polygons
and floor/core boundaries. The pressure must be a nonnegative input in kPa;
no dead/live load value is assumed. The helper validates conservation against
`q_kPa * loaded_area_m2` for every tower and for the combined floor.

Generate a sample image with an explicitly supplied illustrative pressure:

```text
python -m petronas_solver.validation.plot_tributary_example --floor 1 --tower "Tower A" --q-kpa 1.0
```

The drawing is saved under `outputs/`; `1.0 kPa` here is only a plotting
example and is not an adopted project load.

## Gravity load cases

`loads.cases.GravityPressureInput` holds a user-provided pressure in kPa and
defaults to `UNVERIFIED`. No floor finish, ceiling, services, partition, or
live-load pressure is embedded in the generator. `GravityLoadInputs` requires
separate superimposed-dead inputs for those four components by floor type, and
live pressures by floor type. Mark an input `VERIFIED` only after checking its
source; a source citation is required for that status.

`generate_gravity_load_cases(model, inputs)` creates unfactored DEAD (member
self-weight only), SUPER DEAD (the four declared components), and LIVE cases.
Tower floors are classified as office by default with the highest framed level
classified as roof; pass `floor_type_by_floor` to specify another complete
classification. Tower area loads are transferred through
`distribute_area_load`. The skybridge deck has no modeled slab polygon, so the
input must include explicit nodal tributary areas at both bridge levels (41 and
42); pressure values are taken from the `skybridge` floor type. Missing bridge
areas fail explicitly rather than being omitted or inferred from tower areas.
All gravity forces act downward in global `-Z`.

The function prints and returns a summary of total vertical load (kN), loaded
member count, and input status. Each `GravityCaseResult.vector` is a full
solver-order nodal force/moment vector ready for `core.solver.solve`; it already
contains the self-weight or area-load transfer, so do not apply those loads a
second time. `store_on_model(model)` stores the vector as a named nodal load
case and marks previous results stale. These are unfactored input cases, not
load combinations or design checks. The model remains conceptual and its
member assignments remain trial.

## Wind loads (NSCP 2015 inputs and project assumptions)

For a runnable classroom demonstration only, `loads.demo_inputs` provides
complete illustrative wind, seismic, gravity, drift, and combination inputs.
The supplied NSCP 2015 copy verifies the wind pressure coefficient `0.613`
(Section 207B.3.2, PDF p. 139) and the main-wind-force-resisting-system
directionality factor `Kd = 0.85` (Section 207A.6, Table 207A.6-1, PDF
p. 114). The preset's wind speed, exposure, terrain, enclosure, importance,
gust response, pressure coefficients, and other site or response selections
remain `UNVERIFIED` because the code book does not establish those facts for
this hypothetical project.

`loads.wind.WindInputs` and all `WindParameter` fields default to `None` and
`UNVERIFIED`. `calculate_wind_loads(model, inputs)` raises `WindInputError`
until every required value has been entered with its units. Verified values
require a source citation. The function does not provide basic wind speeds,
exposure/topographic/directionality/importance factors, coefficients,
applicability thresholds, or dynamic response values. Those must be taken
from the selected code source and checked by the project team.
The synthetic values in `tests/test_wind.py` are arithmetic fixtures only.

The calculation reports and evaluates:

```text
qz = Cq * Kz * Kzt * Kd * I * V^2
G  = Cg * (1 + Cresp * Iz * sqrt((gQ * Q)^2 + (gR * R)^2))
     / (1 + Cresp * Cspeed * Iz)
F  = qz * G * (Cp,windward - Cp,leeward) * projected_width * tributary_height
```

`Cq`, every `Kz`, the gust equation multipliers, height-dependent `Iz`, `Q`,
and `R`, pressure coefficients, and the height/frequency applicability limits
are required explicit inputs. `natural_frequency_estimate` and `damping_ratio`
are recorded for the flexibility check; the supplied response terms must be
derived using the applicable code procedure rather than guessed. The module
records the windward, leeward, and side surface pressures using the entered
internal-pressure coefficient. The global lateral resultant uses the
windward/leeward external coefficient difference.

For each tower and floor, width is projected from the perimeter-node geometry
onto global X or Y. The measured tip/notch radii must match the specified
setback zones (floors 1-48: 26.0/19.0 m; 49-68: 22.0/17.5 m; 69-80:
18.5/15.5 m; 81-88: 16.0/14.0 m). Tributary floor heights use midpoint
boundaries, from the ground to the roof, and sum to the 264 m roof height.
Floor forces and signed eccentricity torsion are placed at each tower's floor
diaphragm master. A positive signed eccentricity produces positive global Mz.

The spire is loaded separately using explicit projected area (m²) at spire
nodes for both directions; no spire area is inferred from structural member
sections. Height-dependent inputs are required at every tower-floor and
loaded-spire elevation. The returned `WindX` and `WindY` vectors include both
floor and spire contributions, and their row forces are checked against the
base shear. The simple-procedure applicability flag compares building roof
height and natural frequency against the supplied thresholds; these criteria
are also UNVERIFIED until checked against NSCP. The calculation is a
transparent input-driven framework, not a claim that the selected procedure
or any inputs are code-verified.

## Seismic loads (NSCP 2015 inputs and project assumptions)

`loads.seismic.SeismicInputs` contains zone factor, soil profile, near-source
factors, importance factor, response modification and overstrength factors,
period coefficients, spectral coefficients, base-shear limits, live-load
fraction, vertical-distribution breakpoints/exponents, height applicability
limit, and direction/floor eccentricities. All are `None` and `UNVERIFIED` by
default. The demonstration `Ca = 0.44` and `Cv = 0.64` are source-backed
conditional values for the selected SD/Zone 4 example (Section 208.4.4.4,
Table 208-7, PDF p. 278). The zone, soil, occupancy, near-source condition,
structural system, `R`, and height applicability selections remain
`UNVERIFIED` project assumptions. `calculate_seismic_loads` refuses to run until required inputs and
the DEAD, SUPER DEAD, and LIVE `GravityLoadCases` vectors have been supplied.
Do not treat the synthetic inputs in `tests/test_seismic.py` as code values.

Floor weights are derived from the gravity cases' actual full-order nodal
vectors, not an independent assumed mass. Nodal downward forces are converted
to kN and assigned to the nearest floor elevation by linear interpolation;
loads at/below the first floor go to floor 1, and loads above the roof go to
floor 88. The live contribution is multiplied by the explicit
`live_load_fraction` input; enter zero if the approved procedure does not
include live load. The module checks that member self-weight appears exactly
once and is assigned to DEAD.

The reported calculation is explicit and input-driven:

```text
Ta = Ct * hn^x
T  = min(Ta, Cu * Ta)
Cs,raw = Ccv * Nv * I / (R * T)
Cs,max = Cmax * Ca * Na * I / R
Cs,min = max(Cmin * Ca * Na * I, Czone * Z * Nv * I / R)
V = max(min(Cs,raw, Cs,max), Cs,min) * W
Cvx = wx * hx^k / sum(wi * hi^k)
Fx = Cvx * V
```

The response-spectrum terms and equation multipliers (`Ca`, `Cv`, `Ccv`,
`Cmax`, `Cmin`, `Czone`) are required user inputs: this package neither looks
up nor verifies code provisions. Confirm the formula form and each value
against the selected code edition before use. `Ω0` is recorded for future
overstrength combinations and is not applied to the basic equivalent-static
base shear. Forces are divided between the two tower diaphragm masters
according to the gravity weight nearest each master, with equal shares only
when a floor has no assigned weight. Signed eccentricities create global Mz.

The report includes floor dead/super-dead/included-live weights, period,
period cap, raw/minimum/maximum/selected base-shear coefficients, floor force,
story shear, cumulative overturning moment, and torsion. Each direction's
floor forces are checked to sum to base shear. The height-applicability check
is based on an explicitly supplied UNVERIFIED cutoff and is not an approval of
the method. **A 264 m building would require dynamic analysis in real design.**
This equivalent-static implementation is educational only; the tower remains a
conceptual model and is not design- or construction-ready.

## Solver benchmarks

The educational references and project-defined benchmark tolerances are in
`validation/benchmark_data.json`. From the parent directory that contains the
`petronas_solver` package, run:

```text
python -m petronas_solver.validation.bench_ss_beam
python -m petronas_solver.validation.bench_cantilever
python -m petronas_solver.validation.bench_portal
python -m petronas_solver.validation.bench_petronas_equilibrium
```

The first three scripts compare reactions, internal moments recovered from
equilibrium or local released-end actions, and displacements against hand
calculations. They also report 1/2/4/8-element-per-member mesh refinement.
The beam's one-element midspan
deflection does not meet the reference tolerance; the reference comparison
uses the eight-element result, and the refinement table exposes that
convergence behavior. Benchmark property catalogs are generated in a temporary
directory from the JSON's test-only E/A/I values; they do not alter project
material or section records.

The tolerance status in the JSON is `PROJECT_DEFINED`; PASS/FAIL entries use
these values only for the educational benchmark comparisons and they are not
engineering acceptance criteria. The Petronas equilibrium script reports
BLOCKED/FAIL when the full model cannot be solved. These benchmarks do not
verify the tower's member sizes, code compliance, or construction
readiness.

`core.checks.run_model_checks(model)` returns `ModelCheckIssue` entries with
`ERROR` or `WARNING` severity and a stable issue code. It checks nodes,
members, connectivity and skybridge linkage, pin-only rotational connections,
support restraint count and rigid-body rank, and diaphragm planarity.
`stale_results_banner(model)` returns `STALE: ...` whenever the model has
changed since the last successful solve. Successful solves clear
`model.results_stale`; failed solves leave its prior state unchanged. Model
edits through the `StructuralModel` add methods or tracked entity attributes
mark results stale, and assigning `False` directly is rejected. Future report
and viewer implementations must show the banner when this helper returns
nonempty text; those output/viewer surfaces are not implemented yet.

## JSON model files

`core.model.save_model(model, path)` and `load_model(path)` write and read
versioned JSON files containing project metadata, nodes, members and release
settings, supports, diaphragms, and named nodal load cases. Load cases store
six global force/moment components per node; use
`model.set_load_case(name, {node_id: (Fx, Fy, Fz, Mx, My, Mz)})` and pass no
explicit vector to `core.solver.solve(model)` to solve stored cases. Reopened
models start with `results_stale=True` and must be solved again before results
are current.

`data/models/petronas_demo.json` contains the Petronas geometry, provisional
member assignments, and 11 illustrative load cases. The current full model
passes model checks and solves those cases with the generated floor diaphragms.
Scale-normalized global force and moment residuals are below 1e-9 for every
case. Member-force recovery was also exercised for all 13,806 members under
`Wind Load +X`, with balanced checks at a support and a diaphragm master.
These are solver consistency checks only: they do not verify the load inputs,
trial member assignments, or building design. The solver produces identical
displacements after save/reopen for the stable cantilever persistence test.

## Member end forces and section diagrams

`core.results.member_end_forces(model, displacements)` recovers each element's
local resisting end actions in `(Fx, Fy, Fz, Mx, My, Mz)` order at start then
end, and samples internal section force/moment resultants at 11 stations by
default. End actions are `q = K_condensed d - f_condensed`; the action exerted
by the member on a joint is `-q`. Section resultants are the cut actions on
the left segment needed to balance its end action and member loads. Positive
forces follow the local axes and moments follow the right-hand rule; the
local x-axis points from member start to end. The sign/axis sketch is
[member_local_axes.svg](./docs/member_local_axes.svg), and
`plot_member_local_axes(model, member_id)` can create a model-specific view.

The optional `MemberUniformLoad`, `MemberPointLoad`, and `MemberCoupleLoad`
inputs are included in
force recovery. Build their consistent nodal vector with
`member_load_equivalent_vector(model, member_loads)`, include that vector in
the solver load case, and pass the same member-load objects to force recovery.
Member end releases are statically condensed; every released end action is
reported as exactly zero. Point-load locations and their left/right shear
limits are added to the station list; a point load at the member end is
excluded from the section immediately inside that end. Reported maxima/minima
are sampled at stations, so add enough stations when response gradients are
localized. A member couple is a concentrated N*m moment at a station, with
local/global direction, consistent torsional and bending nodal moments, and a
corresponding section-moment jump.

`joint_equilibrium` reports the applied nodal load, each connected member's
global action on the joint, support reaction, and six-component residual.
The isolated-column test uses actual Petronas geometry and trial project
properties; it is a software check, not validation of the trial section.
The current full model can be solved and its member forces recovered. For local
joint checks, pass `LoadCaseResult.diaphragm_reactions` to `joint_equilibrium`
so constraint reactions are included in the reported joint balance. The
full-model checks are numerical consistency evidence, not validation of trial
sections, loading assumptions, or design adequacy.

## Joint displacement and inter-story drift

`core.results.joint_displacement_table(model, displacements)` lists global
joint translations in meters and rotations in radians. To report all
combinations together, call
`core.results.displacement_drift_report(model, combinations, inputs=...)`,
where `combinations` maps each combination ID to a full displacement vector
or a `CombinedResult`. Floor rows report each tower diaphragm master's X/Y
translations and RZ rotation. Inter-story rows report relative X/Y
displacement, the corresponding directional drift ratios, and resultant
drift. Story height comes from adjacent reported master elevations; if
intermediate diaphragms are disabled, the full elevation gap is used.

`DisplacementDriftInputs` holds a displacement adjustment multiplier, drift
criterion, and serviceability-basis description. Both numeric inputs default
to `None` and `UNVERIFIED`; no code adjustment or project drift limit is
assumed. Raw values are always included. Supplying an adjustment produces
separate adjusted outputs and marks their verification status. The criterion
compares the maximum absolute directional drift (X or Y); it is reported as
`NOT CHECKED` when unset, and any unverified threshold is labeled provisional.
Each combination's tower summary gives the maximum drift and its lower/upper
floor, axis, adjustment status, and criterion status. These numerical results
do not establish code compliance or design adequacy.
`format_drift_summary_table(reports)` prints the maximum/raw drift and
governing story for each tower and combination.

## Building response: story shear, overturning, and reactions

`core.results.building_response_report(model, cases, combinations=...)` reports
story shear and cumulative overturning by tower, applied/resisted base shear,
all support reaction force/moment components, and global equilibrium for each
basic case and optional combination. Create each `BuildingResponseCase` with
the exact applied full nodal load vector and corresponding solver reactions;
`BuildingResponseCase.from_solver_result` pairs a named solver case with its
load vector. Combination factors are applied to both loads and reactions and
retain the definition's verification status.

All reported forces and reactions are in global X/Y/Z; forces are N and
moments are N*m. Local member forces can be transformed with
`local_to_global_forces(local_forces, ex, ey, ez)`, which uses the same
right-handed element axes as force recovery.

Tower/story attribution assigns each loaded node to its nearest diaphragm
master in plan. Story shear is the sum of external nodal lateral forces at or
above each story cut; overturning is the sum of nodal couples and `r x F`
about the horizontal cut at that story elevation. This is a transparent
equilibrium accounting method, not a section cut through the member-force
field; tower-by-tower results can reflect load transfer through the skybridge.
The `GLOBAL` base-shear row is the system-level check: applied lateral load
must equal the negative sum of base support reactions.

Global force and moment residuals are summed about the declared reference
point (default origin at grade). Balance uses infinity-norm residuals with
default tolerances `1e-6 N + 1e-9 * force_scale` and
`1e-6 N*m + 1e-9 * moment_scale`, where each scale is the larger norm of
applied and reaction resultants. `GlobalBalance.is_balanced` is false if either
residual exceeds its tolerance. `format_building_response_table` prints base
shear and the residual/tolerance comparison. This result audit does not make
the conceptual model or provisional inputs code-verified.

## Structural force and deformed-shape plots

`views.structural` provides `plot_force_diagrams` for selected member IDs and
axial, local shear, bending-moment, or torsional resultants; `plot_axial_force`
colors a selected set by maximum absolute axial force; and
`plot_deformed_shape` overlays the selected model members' deformed geometry
on the original gray geometry. Force plots label the sampled peak with units,
state local x (start-to-end) and the local-axis/right-hand-rule sign convention,
and display the diagram scale. Deformed-shape titles print the caller's scale
factor. The basic `select_results(results, case_id)` selector resolves a named
basic case or combination to a displacement vector; use
`recover_selected_member_forces` to recover forces for only the members being
plotted instead of processing the entire frame.

Diagrams are limited to 100 members per plot for legibility. Plot calls use
matplotlib's active backend and return `(figure, axes)` for display or saving.
Every plot carries an illustrative/not-design-approved label; if model edits
make `results_stale` true, a prominent `STALE` banner is also shown. Stale
plots remain useful only as visual comparison of old result vectors against
the current model and must not be presented as current analysis.

## Architectural and analytical model views

`views.architectural.plot_architectural_view(model)` draws a 16-vertex
alternating-radius decorative envelope for each inferred tower center. The
envelope uses the project setback radii in floors 1-48 (26.0/19.0 m),
49-68 (22.0/17.5 m), 69-80 (18.5/15.5 m), and 81-88 (16.0/14.0 m), plus a
decorative skybridge envelope at floors 41-42 and schematic spires up to
337.5 m. These envelope, bridge, and spire surfaces do **not** participate in
analysis.

`views.structural.plot_structural_model(model)` shows the actual analytical
members, colored by `MemberType`. If section labels are assigned, section depth
sets schematic line width; it does not draw detailed section solids. Both
functions return a `ModelView` with its Matplotlib `figure` and 3D `axes`.
Use the Matplotlib toolbar to rotate, pan, or zoom. The checkbox panel toggles
each available tower and, in the structural view, each member type; the
architectural view toggles each tower and its decorative components. The
`ModelView.set_visible(group, visible)` method provides the same controls
programmatically. The two views use shared global coordinates and matching
scene limits so they can be compared directly.

The legends explicitly distinguish **DECORATIVE** envelope geometry from
**ANALYTICAL** members, which carry model stiffness, mass, and member loads.
These are illustrative conceptual-model views, not design or construction
approval.

## Qt model editor and results interface

The editor opens and saves versioned model JSON and imports project geometry
CSVs. It has a File/Home/Modify/View/Advanced ribbon and a resizable Properties,
Workspace, and Explorer layout. The workspace tabs are 3D View and Load Cases. Current solve results
appear within the 3D View as a deformed-shape or member-force overlay on the
original model and as result tables below the viewport. The Axial, Shear, and
Moment controls beside Deflected display recovered force results directly on
the 3D model for the selected case or combination. Each result mode has a
matching color legend: Deflected uses green for maximum endpoint displacement,
Axial uses blue/yellow/red for signed force, Shear uses orange for the resultant
of its local Y/Z components, and Moment uses magenta for the resultant of its
local Y/Z components. Shear and Moment appear as filled bands from each member's
centerline to the diagram; signed local components determine the offset
direction. Diagram offsets are scaled for visibility and labeled with their
scale. The View ribbon's Diagram view command opens detailed response diagrams
in a separate window. Clear results hides the result tables and overlay without
discarding the solve.
Section and material assignments are edited
from Modify > Sections in a modal form. Modify > Members opens the searchable
member schedule; boundary conditions are edited from Modify > Supports. The
Explorer also opens supported geometry, diaphragm, property, load, and
unit-system schedules in searchable dialogs.
Project Information is collapsed by default; the Selection section shows the
picked node or member.

The View ribbon opens Model View Settings, which provides Members, Nodes,
Supports, and Loads tabs for supported display options, plus Preview, Apply,
Cancel, and Set as default. Camera presets and navigation are kept with the 3D
viewport; its toolbar also provides rotation-step controls, node/label/support
toggles, and a load-case selector. The viewport's Legend option displays member
color categories and, when member labels are enabled, a neighboring color-coded
label legend whose category colors match the labels in the viewport (or the
local-axis key). Explorer is the
single entry point for model schedules. Results remain disabled until a current
solve is available. The collapsible Warnings and diagnostics dock is separate
from the single-line status bar, which displays model state, counts, units, and
vertical axis.
The File ribbon includes Recent Projects, Export, Print, and Help. Export
provides model/results data and drawing formats; Help includes searchable
topics, context help, sample projects, and the documented theory and limits.
See `docs/user_manual.md` for feature instructions. The solver runs in a
`QThread`.

The Properties pane includes project information and selection details; the
Explorer Data Entry tree contains the supported model schedules and settings.
The Load Cases workspace displays actual equivalent nodal loads with
force/moment units, can show the selected case in 3D, and exports the selected
basic case's displayed table to CSV. The status indicator changes to STALE
after model edits and returns to SOLVED after a successful analysis.

The solver represents frame members and equivalent nodal loads; plates,
solids, wall panels, member/connection/seismic design rules, point loads, and
distributed member loads are not implemented and are omitted from the UI.

Load-table forces are entered in kN and moments in kN*m, then converted to the
solver's N and N*m. These are equivalent nodal load inputs. The Advanced tab's
Generators group contains Demo generators and Animate Results buttons. The Demo
generators button opens the explicit demonstration generators for gravity
floor-area and tributary loads, analytical WindX/WindY loads, and
equivalent-static seismic loads. They call the same `loads` modules
used by the non-GUI workflow and store editable nodal load cases. The presets
are illustrative; generated loads remain `UNVERIFIED` and must not be
presented as professional NSCP design inputs. After a generated case finishes
solving, its load animation opens in the Animate Results dialog. After a demo
generator runs, the dropdown is scoped to that generator's load cases and
solved combinations that use them, including the other solved cases used by
those combinations. The button reopens the selected animation. The animation
controls are no longer in the Properties pane. The animated structural view
is rendered inside the dialog and does not replace the main 3D viewport.

Opening the saved Petronas demo also prepares signed wind and equivalent-static
seismic cases in both axes, a live-load case, and the existing illustrative
combination set. After solving, these combinations appear in the same results
selector as basic cases and can be displayed on the 3D model. Combination
factors and generated loads must be checked against project-approved design
criteria before any engineering use.

After an analysis, Results selects a solved basic case or an explicitly
entered linear combination, and shows a deformed-shape plot. Joint
translations, support reactions, and envelope tables open as dialogs.
Member-force diagram data are precomputed in separate CPU processes for
large models with multiple results (up to four workers); small models use one
worker to avoid process-startup overhead. The compact cache serves both the
3D result buttons and response-diagram dialogs. The shared stiffness
factorization is still reused for the load cases, and final GUI drawing runs
on the UI thread.
Combination factors are session-only and are not saved to model JSON. The
Petronas demo loads its illustrative preset combinations; custom combinations
are UNVERIFIED by default. A displayed status or source citation does not
validate the complete model or its generated loads. Model edits and solver
setting changes mark results STALE; a successful solve is required to clear
that state.

For final submission artifacts, create one immutable
`outputs.FinalizedRun` after the analysis and pass it to
`outputs.generate_coordinated_outputs(model, output_directory, run)`. That
coordinator generates the calculation report, drawings, CSV schedules, poster,
and validation report from the same run object and run ID. This prevents
independently generated artifacts from carrying different numerical results or
run metadata.

`core.io_dxf.read_dxf_lines(dxf_path)` reads DXF `LINE` entities as endpoint
coordinate tuples. `compare_dxf_to_model(model, dxf_path, tol=1e-3)` performs
a one-to-one, direction-independent endpoint comparison with the model, using
the drawing's coordinate units (meters for the supplied project DXF). Its
report includes the DXF line count, matched count, unmatched DXF line
positions, and model member IDs without a corresponding line.

## Input conventions

- Coordinates and lengths are in meters; X runs between towers, Y is
  transverse, and Z is vertical and positive upward.
- The coordinate system is right-handed.
- Each node has six analysis DOF: three translations and three rotations.
- Nodes at Z = 0 m are reported as fixed-base candidates; restraints are not
  applied by the CSV loader.
- A positive global Z force acts upward. Member-local axes, load signs, and
  rotational conventions must be documented with the relevant analysis
  implementation before results are reported.

## Code and engineering limitations

NSCP 2015 coefficients and other code-dependent values must be named inputs
marked `UNVERIFIED` until checked against the selected project code source.
The seismic equivalent-static procedure is a conceptual project limitation;
it does not replace dynamic analysis required for real design of a tall
building. The site in this exercise is hypothetical and in the Philippines.

Results must be marked stale after a model or load change. Do not interpret
this conceptual model as a design or construction document.
