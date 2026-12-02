# User Manual

This project is a conceptual steel model and is not construction-ready.

## Run the application

From the directory containing the `petronas_solver` package, run
`python -m petronas_solver --gui` to open the editor. Native projects are JSON
files; importing CSV geometry does not create a native project file. The
headless command-line entry point is not a separate analysis workflow.

## AISC Unity Check

The **Home > AISC Design** ribbon group contains **Design Input Template**,
**Import Design Inputs**, and **Unity Check**. Export the template for the
current model, enter verified values for each member, then import the completed
CSV. `Kx`, `Ky`, and `Kz` are effective-length factors for the principal and
torsional buckling checks; `Lb_m` is the lateral unbraced length in metres.
`Ae_m2` is the effective net area in square metres and is required where
tensile rupture can govern. The solver intentionally supplies no defaults. The CSV also has `Status` and
`Source` columns. Keep the status `UNVERIFIED` until the member-specific values
have been reviewed; the source should identify the applicable calculation,
model, or approved design basis. Citing AISC alone does not establish a
project's effective-length factors or bracing.

Run **Solve** first and provide source-verified LRFD combinations. A member
with a trial section/type assignment, unverified section or material data,
missing design inputs, or unsupported load effects is shown as **INCOMPLETE**
without a pass/fail ratio. Use the unity-check window's 3D color diagram and
member data table to inspect screening ratios; export the table as CSV or the
calculation notes and member schedule as PDF.

The implementation targets AISC 360-22 LRFD W-shape member strength provisions.
It is a screening feature only: this project's linear first-order analysis
does not certify AISC Chapter C second-order/stability requirements. Connection
design, nonzero torsion, and other listed unsupported effects are not silently
ignored. A screening pass is not a code-certified or construction-ready design.

## Static lateral wind study

The wind-load generator creates equivalent static X/Y nodal forces from the
entered wind pressures and distributes them to the modeled floors and spire.
It does not run a wind-tunnel analysis and does not apply an automatic 50%
reduction. In the NSCP strength combinations, the wind factor is distinct from
the accompanying live-load factor; do not halve wind because a tunnel study
was mentioned.

Load Cases displays each case as **Illustrative Results** because the current
model stores nodal force vectors but does not retain their source or
verification status. This is a presentation label only; underlying input
status remains `UNVERIFIED`. The displayed force totals are useful
equilibrium/input diagnostics, but do not verify the wind, seismic, dead, or
live-load assumptions.

Use the wind schedule to check floor forces, base shear, and overturning, and
check the solved model's deflections, reactions, and equilibrium. The
demonstration wind parameters and combinations remain **UNVERIFIED** until
their site/building assumptions and source clauses have been reviewed. The
bundled model is conceptual, and static first-order analysis does not establish
design adequacy for this tall structure.

The bundled demo file has 11 illustrative load cases. When opened in the GUI,
it also generates a distinct `SUPER DEAD - floor finish, ceiling, services,
partitions` case for use as the `SD` combination term. `Service Dead Load` is
the total of `DEAD + SUPER DEAD`, not the separate `SD` term. If an older model
has only `Service Dead Load`, the combination resolver will leave `SD`
unassigned rather than silently counting dead load twice.

A software regression check recovers finite member end forces for the full
model under `Wind Load +X`. These checks establish that the analysis workflow
runs; they do not verify the loads, trial member sizes, or building response. The
illustrative equivalent-static `Seismic Load +Y` case produces a maximum
translational nodal displacement magnitude of about 3.54 m. Treat that as a
prompt to review the demonstration assumptions, geometry, and method
applicability against the project's stated code basis, not as a prediction or
acceptance check for the real building.

## Recent Projects

Open the File tab and choose **Recent Projects** to reopen a recently opened or
saved native JSON project. Each entry shows its project name, containing folder,
and last opened/saved date. Choose an entry to open it, pin or unpin it, remove
it from the list, or open its containing folder. **More...** opens a searchable
project list; **Clear List...** removes pinned and unpinned entries. The list
keeps the ten most recent unpinned projects in addition to pinned projects and
is retained between application sessions using QSettings.

When opening another project, the editor asks whether to save, discard, or
cancel if the current model has unsaved changes. Missing recent files are
identified and can be removed from the list.

## Export

In the File tab, choose **Export** for Excel model data, Excel analysis results,
CSV model data, CSV analysis results, DXF drawings, or PDF drawings. Model
exports can include nodes, members, sections, materials, supports, and loads.
Results exports can include displacements, support reactions, member end
forces, floor displacement and drift, and a maximum-value summary; run analysis
again after changing the model before exporting results.

CSV creates a separate file for each selected table in the chosen folder.
Excel exports use separate sheets. DXF drawings contain 3D wireframe, level
plans, and elevations on distinct member-category and support layers. PDF
drawings can include plans, elevations, a 3D view, and an analyzed deformed
shape at true 1.0x scale. All exports identify their units; metric and imperial
presets are available for tabular data and drawing geometry. Existing image
capture and calculation-report PDF exports remain available from the same
menu.

## Print

Choose **Print** in the File tab or press **Ctrl+P** to open the print preview.
Select a printer or **Save as PDF**, paper, orientation, margins, content,
load case or combination, scale, color mode, units, and decimal precision.
Printer-specific paper sizes and color modes are filtered to the selected
printer. Result tables, diagrams, and the full report require current analysis
results; rerun analysis after changing the model.

The dialog also supports page ranges, font settings, copies where supported,
headers and footers, project title, preparer, date, and repeated table headers.
Use **Save as default** to retain print settings or **Reset** to restore the
defaults. Printed content labels its output units and includes the academic
concept-model notice.

## Help

Open **File > Help** for searchable Help Contents, Quick Start, Keyboard
Shortcuts, Sample Projects, Theory and Assumptions, the Error Guide, and About.
The bundled Petronas Demo can be opened from Sample Projects; opening it uses
the normal unsaved-changes prompt. Ribbon buttons have tooltips and
context-sensitive What's This? descriptions. Press **F1** for the topic
associated with the most recently used ribbon tool.

The theory topic documents the current solver scope and units. NSCP 2015
demonstration inputs and user-entered combinations are not automatically
verified. The About dialog reports version, course, and professor as
**Not specified** because those details are not defined in project metadata.

## Unit Selection

Choose **Home > Unit Selection** to select Standard Metric, Standard Imperial,
or individual units from the quantity dropdowns. The editor converts displayed
values to the selected units while the model and solver continue to store
physical values in SI. Unit changes do not invalidate analysis results.

With **Convert existing data display** checked, existing model schedules and
result tables use the new display units. When unchecked, existing data keeps
its current display units and the selected profile is used for future nodal
load inputs. Values entered in the load editor are converted to SI before they
are applied. Each applied load case keeps the force and moment units used for
that case; the display profile and per-case units are saved with the native
project. **Set as Default** saves the selected profile in application settings.
Export and Print retain their separate unit selectors.

## Units and axes

Geometry is stored in meters. Display units can be changed in the Home ribbon;
the coordinate system is right-handed, X runs from tower A to tower B, Y is
transverse, and Z is vertical and positive upward.

## Code values and results

NSCP 2015 values must remain named inputs marked `UNVERIFIED` until checked
against the selected project code source. AISC unity ratios are screening
results only; never present them as a certified design or treat this geometry
as construction-ready.
