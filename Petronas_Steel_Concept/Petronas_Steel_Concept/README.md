# Petronas-Inspired Steel Concept Model

Conceptual geometry only. This model has not been structurally designed or verified for construction. Section sizes, materials and loads are not assigned.

## Files

- `petronas_solver/data/petronas/nodes.csv`: `NodeID, X, Y, Z`
- `petronas_solver/data/petronas/member_incidences.csv`: `MemberID, StartNodeID, EndNodeID, MemberType`
- `petronas_solver/data/petronas/petronas_steel_concept.dxf`: 3D wireframe (LINE entities), generated directly from the two CSV files
- `petronas_solver/data/petronas/petronas_steel_concept_preview.png`: 3D view, front elevation and a close-up of the floor framing

## Units and coordinate system

- Units: meters (DXF `$INSUNITS` = 6).
- Right-handed, Z is vertical (up). X runs from Tower A to Tower B, Y is the transverse direction.
- Origin: midpoint between the two towers at grade (Z = 0).
- Coordinates are written to 4 decimal places in both CSV and DXF.

## Assumptions (all simplified and labeled as such)

| Item | Value |
|---|---|
| Towers | 2, Tower A at X = -55.2 m, Tower B at X = +55.2 m, Y = 0 (110.4 m center to center) |
| Floors per tower | 88, every floor 3.0 m high (floor n is at Z = 3n m). Roof (floor 88) at Z = 264.0 m |
| Spire tip | Z = 337.5 m |
| Plan | 8-point star: 16 perimeter columns (8 tips, 8 notches) around an 18 m x 18 m core with 3 x 3 columns (9 m bays) |
| Setbacks (tip / notch radius) | 26.0 / 19.0 m (floors 1-48), 22.0 / 17.5 m (49-68), 18.5 / 15.5 m (69-80), 16.0 / 14.0 m (81-88). Perimeter columns incline in the first story above each setback |
| Beams on every floor (1 to 88) | Core grid beams (12 per floor), perimeter beams between adjacent perimeter columns (16 per floor), and radial girders from each perimeter column to the nearest core node (16 per floor) |
| Columns | 9 core and 16 perimeter columns in every story |
| Lateral bracing | One zigzag diagonal per core face bay per story (8 per story), plus outrigger diagonals (perimeter to core) in stories 24, 44, 64 and 80 |
| Skybridge | Two-level truss at floors 41 and 42 (Z = 123.0 m and 126.0 m), clear span 58.4 m, two trusses at Y = +/-4 m, 8 panels, with posts, diagonals, cross beams and plan bracing. End cross beams are split at the tower tip nodes, so the bridge is tied to both towers |
| Skybridge legs | Inverted V legs from the tip columns at floor 29 (Z = 87.0 m) to the bridge lower chord at midspan |
| Spires | Per tower: 4 legs from the roof core mid-face nodes to a hub at roof + 24 m, then a mast to roof + 52 m and on to the tip |
| Supports | Nodes at Z = 0 (50 nodes). The CSV does not flag supports, so apply fixed restraints to nodes with Z = 0 |

## DXF layers

`COLUMNS`, `BEAMS` (core beams, perimeter beams, radial girders), `BRACES` (core braces, outrigger braces), `SKYBRIDGE` (all bridge members and legs), `SPIRES`.

## MemberType values

`COLUMN_CORE`, `COLUMN_PERIMETER`, `BEAM_CORE`, `BEAM_PERIMETER`, `GIRDER_RADIAL`, `BRACE_CORE`, `BRACE_OUTRIGGER`, `BRIDGE_CHORD`, `BRIDGE_POST`, `BRIDGE_DIAGONAL`, `BRIDGE_CROSS`, `BRIDGE_PLAN_BRACE`, `BRIDGE_LEG`, `BRIDGE_LEG_TIE`, `SPIRE_LEG`, `SPIRE_MAST`.

## Totals

- Nodes: 4,496
- Members: 13,806 (columns 4,400; beams and girders 7,744; braces 1,536; skybridge 112; spires 14)
- Member length range: 3.00 m to 46.35 m

## Validation results

Checks were run by a separate script that reads only the CSV and DXF files.

- Node IDs unique and contiguous (1 to 4,496): pass
- Member IDs unique: pass
- Duplicate nodes (1 mm tolerance): 0
- Zero-length members and self-loops: 0
- Members referencing a missing node: 0
- Duplicate members (same node pair): 0
- Orphan nodes (not used by any member): 0
- Connectivity: 1 connected component. Without the skybridge members, the two tower frames are separate, so the bridge is what connects them
- Members touching or crossing without a shared node, or nodes lying inside a member: 0
- DXF has 13,806 LINE entities, and its endpoint geometry matches the CSV members exactly: pass

## Notes

- Crossing diagonals are avoided by using one zigzag diagonal per bay, so no member intersections need splitting. Any extra connection you add (for example secondary floor beams) should have nodes at its intersections.
- The base level (Z = 0) has columns and braces only, since it is the support level. Beams start at floor 1.

## Validating the input model

The `petronas_solver` package provides a standard-library-only loader for the
two CSV files. It checks the CSV schema, positive and unique IDs, finite
coordinates (in meters), valid member types and endpoints, nonzero member
lengths, duplicate members, and unreferenced nodes. It does not create analysis
restraints or assign loads, materials, or sections.

From this directory, run the summary and validation with:

```text
python -m petronas_solver
```

Run the unit and supplied-model integration tests with:

```text
python -m unittest discover -s tests -v
```

The API is `load_model(nodes_csv, members_csv)`. The returned model exposes
`nodes`, `members`, `nodes_by_id`, `dof_count`, `base_node_ids`, and coordinate
`bounds_m`. Base nodes are reported as candidates at Z = 0 m; fixed restraints
remain an analysis setup decision and are not applied by the loader.
