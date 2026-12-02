# Local reference documents

The following references are bundled for checking formulas and catalog
properties. Their presence does not verify project-specific loads, member
assignments, or structural behavior.

## NSCP 2015

`NSCP 2015.pdf` is the project-selected learning reference. Relevant static
wind/load-combination clauses include Section 203.3.1 (strength combinations,
including Equations 203-4 and 203-6, PDF page 85), Section 207A (wind speed,
directionality, exposure, topography, enclosure, and internal pressure), and
Section 207B.3.1-207B.4 (exposure coefficients, velocity pressure, and
external-pressure procedure; PDF pages 139-141).

The code can provide the calculation method; it cannot choose the actual site,
map wind speed, risk category, exposure, topography, pressure coefficients,
gust response, or spire force model for this conceptual building. Those inputs
remain unverified until the instructor-approved basis and project assumptions
are recorded. The static workflow is not a substitute for dynamic analysis or
physical wind-tunnel evidence where required.

## AISC 360-22

`aisc-360-22.pdf` is the basis for the member-strength screening equations and
A992 minimum yield stress. The implementation uses the applicable provisions
for stability, tension, compression, flexure, shear, and combined forces
(Chapters C and D-H); it does not implement every requirement of the standard.
In particular, K factors, unbraced lengths, effective net areas, member
assignments, connections, and stability analysis require project-specific
engineering evidence. A code citation alone is not that evidence.

`aisc-a992-material-properties.pdf` is the AISC Engineering Journal article
“Updating Standard Shape Material Properties Database for Design and
Reliability” (First Quarter 2003). Its printed page 2 (PDF page 1) states the
ASTM A992 minimum ultimate tensile strength of 65 ksi (448 MPa). The stored
450 MPa represents the A992M metric value; this article is not the ASTM
specification.

The AISC Shapes Database workbook may be saved here as
`aisc_shapes_database.xlsx`. A supplied workbook in `data/sections/` is also
checked; the verification log records its actual path, sheet, version, edition
date, and per-property comparisons in `docs/section_comparison.csv`.

The checked catalog is `data/sections/aisc-shapes-database-v160-2.xlsx`,
Database v16.0 (August 2023). The material and section CSVs retain their
individual source notes, integrity status, and comparison results.
