# Input verification log

Date: 2026-11-29

## Files checked or changed

- `data/materials/materials.csv`
- `data/sections/sections.csv`
- `data/member_type_assignments.csv`
- `data/petronas/nodes.csv`
- `data/petronas/member_incidences.csv`
- `properties/libraries.py`
- `properties/type_table.py`
- `core/checks.py`
- `verify_inputs.py`
- `tests/test_input_verification.py`
- `tests/test_type_table.py`
- `tests/test_property_libraries.py`
- `tests/test_checks.py`
- `requirements.txt`
- `data/reference/README.md`
- `data/reference/aisc-a992-material-properties.pdf`
- `docs/section_comparison.csv`

## A992 workbook discrepancy

RISA workbook lists Fu = 58 ksi for A992. This equals the A36 minimum Fu. AISC Manual Table 2-4 gives 65 ksi. Value used: 65 ksi (450 MPa).

For this material row, the RISA Fu value is excluded as conflicting; the supplied AISC Engineering Journal paper is the cited source for the 65 ksi minimum. The project keeps the existing 450 MPa A992M metric value.

## Item-by-item status

| Item | Status before | Status after | Evidence | Still needed from me |
|---|---|---|---|---|
| A992 row data integrity | VERIFIED - data integrity | VERIFIED - data integrity | G formula difference 0.3845% (limit 1%); unit-weight difference 0.0000% (limit 1%); Fy/Fu=0.7667 (limit 0.85). | None |
| A992 material source status | VERIFIED - source | VERIFIED - source | RISA_Materials_Library.xlsx, All Materials sheet, A992 row 7; converted property differences from RISA (1% tolerance): E_Pa 0.0260%, G_Pa 0.4107%, Density_kg_m3 0.0121%, Fy_Pa 0.0760%, Poisson 0.0000%; RISA Fu 399.896 MPa excluded due to conflict (12.53% from retained Fu); AISC journal source supports minimum Fu 65 ksi (448 MPa) | 450 MPa retained as the A992M metric value; exact metric figure is not separately stated by the cited journal |
| A992 Fy | UNVERIFIED | VERIFIED - source | data/reference/aisc-360-22.pdf; ANSI/AISC 360-22, Commentary, page 16.1-354 (PDF page 422); A992/A992M minimum yield stress 50 ksi (345 MPa); PDF page 422 text confirms 50 ksi (345 MPa) | None; recorded in Fy_source |
| A992 Fu | UNVERIFIED | VERIFIED - source | data/reference/aisc-a992-material-properties.pdf; Bartlett et al., “Updating Standard Shape Material Properties Database for Design and Reliability,” AISC Engineering Journal, First Quarter 2003, page 2 (PDF page 1); A992 minimum ultimate tensile strength Fu = 65 ksi (448 MPa) | No additional source needed for the A992 65 ksi minimum Fu cited here. |
| Section W12X58 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.48118985% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X109 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.26246719% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X120 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.10051935% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X132 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.14524883% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X145 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.16211209% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X159 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.12154521% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X176 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.08538089% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X211 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.06056935% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X233 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.08094783% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X257 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.09342053% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X342 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.06056935% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X370 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.08538089% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X398 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.09342053% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X500 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.04674073% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X550 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.07940184% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X665 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.02504104% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X730 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.02821309% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W14X90 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.21474588% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W24X76 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.21474588% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W24X84 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.31831127% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W24X94 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.14524883% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Section W30X108 source | VERIFIED - source | VERIFIED - source | All nine properties within 0.5%. max difference 0.31062631% | None; source checked against AISC Shapes Database v16.0 (August 2023) |
| Assignment COLUMN_CORE/F1-24 -> W14X730 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 450 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_CORE/F25-48 -> W14X665 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 432 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_CORE/F49-68 -> W14X550 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 360 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_CORE/F69-80 -> W14X398 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 216 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_CORE/F81-88 -> W14X257 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 126 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_PERIMETER/F1-24 -> W14X500 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 800 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_PERIMETER/F25-48 -> W14X398 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 768 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_PERIMETER/F49-68 -> W14X342 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 640 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_PERIMETER/F69-80 -> W14X257 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 384 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment COLUMN_PERIMETER/F81-88 -> W14X211 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 224 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_CORE/F1-24 -> W14X233 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 400 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_CORE/F25-48 -> W14X211 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 384 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_CORE/F49-68 -> W14X176 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 320 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_CORE/F69-80 -> W14X159 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 192 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_CORE/F81-88 -> W14X145 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 112 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_OUTRIGGER/F1-24 -> W14X257 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 32 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_OUTRIGGER/F25-48 -> W14X233 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 32 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_OUTRIGGER/F49-68 -> W14X211 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 32 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_OUTRIGGER/F69-80 -> W14X176 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 32 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRACE_OUTRIGGER/F81-88 -> W14X159 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 0 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BEAM_CORE/ALL -> W24X76 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 2112 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BEAM_PERIMETER/ALL -> W24X84 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 2816 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment GIRDER_RADIAL/ALL -> W24X94 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 2816 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_CHORD/ALL -> W30X108 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 32 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_POST/ALL -> W14X145 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 18 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_DIAGONAL/ALL -> W14X132 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 16 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_CROSS/ALL -> W12X58 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 22 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_PLAN_BRACE/ALL -> W12X58 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 16 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_LEG/ALL -> W14X176 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 4 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment BRIDGE_LEG_TIE/ALL -> W14X109 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 4 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment SPIRE_LEG/ALL -> W14X120 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 8 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |
| Assignment SPIRE_MAST/ALL -> W14X90 + A992 | VERIFIED - data integrity | VERIFIED - data integrity; TRIAL - not designed | section/material labels exist; 6 model members mapped; release rules and zone coverage checked | TRIAL - not designed; not checked for member demands, buckling, drift or serviceability |

## Results

- Section reference workbook: C:\Users\chynn\OneDrive\Desktop\Petronas\Petronas_Steel_Concept\Petronas_Steel_Concept\petronas_solver\data\sections\aisc-shapes-database-v160-2.xlsx.
- AISC Shapes Database comparison: 22 matched, 0 unmatched at the 0.5% threshold; see `docs/section_comparison.csv`.
- Petronas model members checked: 13,806.
- Member counts by type:
  - BEAM_CORE: 2,112
  - BEAM_PERIMETER: 2,816
  - BRACE_CORE: 1,408
  - BRACE_OUTRIGGER: 128
  - BRIDGE_CHORD: 32
  - BRIDGE_CROSS: 22
  - BRIDGE_DIAGONAL: 16
  - BRIDGE_LEG: 4
  - BRIDGE_LEG_TIE: 4
  - BRIDGE_PLAN_BRACE: 16
  - BRIDGE_POST: 18
  - COLUMN_CORE: 1,584
  - COLUMN_PERIMETER: 2,816
  - GIRDER_RADIAL: 2,816
  - SPIRE_LEG: 8
  - SPIRE_MAST: 6
- Assignment sizing warnings: 0.
- Material-integrity errors: 0.
- Section-integrity errors: 0.
- Assignment-integrity errors: 0.

## Remaining documents / decisions needed

- Fu was source-checked against the supplied AISC Engineering Journal paper; the ASTM specification itself was not supplied.
- AISC Shapes Database source comparison was performed using the workbook listed above.
- Member assignments remain trial input values and are not checked for member demand, buckling, drift, or serviceability.

## Solver verification refresh

Date: 2026-12-01

The current saved Petronas model differs from the earlier solver status above:
it contains 11 illustrative load cases and now solves with generated rigid
floor diaphragms enabled. This updates the previous "full model singular"
finding; it does not change the trial status of any member assignment or load.

The saved `Service Dead Load` vector is `DEAD + SUPER DEAD`, not a pure
super-dead vector. The GUI now generates a separate super-dead case and maps
only that case to the `SD` combination term. A model without a separate
super-dead case leaves `SD` unassigned instead of double-counting dead load.
The existing service-total case is retained for compatibility and display.

Evidence collected:

- `run_model_checks` returned no issues for the saved model (4,496 nodes,
  13,806 members, 50 supports).
- All 11 saved load cases solved with 14,592 independent DOFs. Scale-normalized
  global force and moment equilibrium residuals were below 1e-9 for every
  case.
- For `Wind Load +X`, member-force recovery returned finite results for all
  13,806 members. Joint equilibrium passed at support node 1 and diaphragm
  master node 30, including recovered diaphragm constraint reactions.
- Analytical simply supported beam, cantilever, and pinned-top portal
  benchmarks all passed their documented project-defined comparison
  tolerances. These tolerances are software benchmark criteria, not design
  acceptance criteria.
- `require_analysis_ready` remains blocked by 31 used assignments marked
  `TRIAL - not designed`. Load case vectors do not retain their generating
  inputs or verification status.
- The illustrative equivalent-static `Seismic Load +Y` case produced a maximum
  translational nodal displacement magnitude of about 3.54 m. This is an
  output of the current demo assumptions and trial stiffness, not a validated
  response or a pass/fail criterion.

Interpretation: the frame solver, result recovery, and selected equilibrium
checks have materially better software-verification evidence. The 3D model
results are still not verified as a design. The inputs include illustrative
wind/seismic assumptions. The demo's equivalent-static seismic height limit
is 200 m while the tower roof is at 264 m (the spire reaches 337.5 m), so the
generated seismic cases do not establish that this method is applicable;
the method remains flagged under the configured NSCP 2015 demo criterion.
The member sizes, stability/bracing assumptions, and code combinations also
remain unverified.
Do not report the calculated displacements or unity results as evidence that
the actual building is safe.

## Regenerated educational demonstration run

Date: 2026-12-01

The demo inputs were regenerated in memory from the saved model geometry. The
saved JSON was not overwritten. This run checks reproducibility, numerical
equilibrium, and the corrected `SD` case mapping; it does not verify the
physical suitability of the assumptions.

- The saved `Dead Load`, `Live Load`, wind, and seismic vectors match the
  regenerated cases within floating-point tolerance. `Service Dead Load`
  matches `DEAD + SUPER DEAD` within relative L2 difference 4.11e-16. The
  saved file has no separate pure super-dead case; the GUI now generates it.
- The regenerated run solved 12 basic cases with 14,592 independent DOFs and
  superposed 27 combinations. Maximum scaled free-DOF residual was 2.93e-11.
  Maximum scaled global force and moment residuals were 2.93e-13 and
  7.14e-13 for basic cases, and 2.04e-13 and 4.82e-13 for combinations.
- `run_model_checks` returned no issues. `require_analysis_ready` remains
  blocked by 31 used trial assignments; the assignment file contains 32
  trial rows, including one that is not used by a model member.
- Regenerated unfactored gravity totals were 226,556 kN DEAD, 446,753 kN
  SUPER DEAD, and 536,600 kN LIVE. Wind base shear was 26,066 kN per axis.
  The illustrative seismic base shear was 78,904 kN per axis, but the
  equivalent-static method was flagged as inapplicable for the 264 m roof
  height under the configured 200 m limit.
- The maximum reported translation was 3.537 m for `Seismic Load +Y`; the
  largest combination translation was 3.539 m for
  `1.2D-1.0EY+0.5L`. Both depend on unverified assumptions, and the seismic
  combination uses a method flagged as inapplicable.
- The generated PDF and CSV are compact summaries of this run. They report
  `Illustrative Results` for cases and combinations and `Illustrative inputs`
  for demo-generated load summaries. These are display labels only; internal
  verification statuses remain `UNVERIFIED`. The exports do not contain member
  design checks or establish building safety.

Interpretation: software assembly, solution, and linear combination
equilibrium are reproducible for these vectors. This is not verification of
the load magnitudes, code applicability, trial member sizes, or the real
building's structural response.
