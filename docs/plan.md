# Development plan

## Intent and defaults

Build a fun, responsive browser wave toy with custom numerical methods. Triangles
establish the implementation; IGA is an intended destination, not an optional
justification for spline geometry.

Initial defaults:

- Dimensionless scalar, EM-ish waves with adjustable coefficients, damping, and
  sources. This is not initially a full Maxwell solver.
- Fixed outer computational box and editable closed internal obstacle loops.
- Periodic cubic B-splines with equal weights and nonuniform knot intervals;
  rational weights remain a possible extension.
- Geometry editing with approximate preservation of the field. Physical moving
  boundary effects are a possible later experiment.
- Reject self-intersections, obstacle contact/mergers, and nested/outside loops
  from the accepted scene while keeping invalid drafts editable after release.
- WebGPU required, desktop browser first, with native builds useful for development.
- egui for panels and controls; direct manipulation in the Bevy viewport.
- Custom math without numerical library dependencies, apart from a possible solver
  exception. Bevy/wgpu/egui infrastructure is outside that restriction.

Energy drift during editing is acceptable. Runaway numerical growth, mixed
simulation revisions, and unbounded work per frame are not.

## 0. Repository setup and project initialization

- Initialize a Rust workspace and a dependency-free numerical core crate.
- Write the README, this plan, and initial architecture notes.
- Establish `docs/engineering-log.md` for low-effort dated notes, TODOs, plans,
  experiment results, and open issues.
- Add basic formatting/ignore configuration and reproducible dependency locking.

**Completion:** the workspace passes formatting and compiler/lint checks, and the
documentation captures the agreed scope and next steps. App initialization and
browser execution belong to milestone 1.

## 1. Browser application and spline editor

Implementation is present. Native startup and automated tests pass; real-browser
interaction and performance checks remain pending. See [browser checks](browser-checks.md).

- Add the Bevy application and `bevy_egui` panels; choose compatible versions and
  the browser build/serve workflow, and commit the dependency lockfile updates.
- Establish a minimal browser GPU path and useful native development path.
- Implement pan/zoom, selection, control-point dragging, point insertion/removal,
  and obstacle creation/deletion.
- Implement periodic cubic spline evaluation and display sampling in our core.
- Distinguish proposed curves from accepted simulation geometry. Before there is
  a mesher, geometric validation supplies the acceptance boundary.
- Keep editor pointer/keyboard input separate from egui panel interaction.
- Add scene save/load and space for simulation controls; unavailable actions must
  be visibly unavailable until implemented.

**Completion:** several spline loops can be edited smoothly in a WebGPU browser,
invalid geometry is detected, scenes round-trip, and egui interaction does not
accidentally manipulate geometry underneath.

## 2. Custom triangular mesher

Implemented with automated topology/quality coverage. The user has deferred a
fresh interactive browser pass for the mesh overlay.

- Implement robust geometric predicates, constrained triangulation, domain
  classification, and bounded quality refinement.
- Preserve boundary and region identities independently of temporary mesh indices.
- Start with complete mesh construction, including concave domains and holes.
- Add mesh overlays and invalid/poor-element diagnostics to the editor.
- Establish mesh-size and geometry-resolution limits and explicit failure results.

**Completion:** representative domains produce valid meshes within configured
limits; difficult or invalid inputs fail without disrupting the editor. Predicate
and topology tests include degeneracies and near-degeneracies.

**Performance follow-up implemented:** persistent adjacency, a local edge queue,
and an ordered quality queue replace global refinement sweeps. Topology searches
and verification are resumable, and the app targets 2 ms of meshing per frame.
The engineering log records native timings. The first geometry-only part of
milestone 5 has also been brought forward: bounded local repair for coordinate
edits, with full rebuilding as a fallback.

## 3. Static-domain GPU waves

The P1 baseline and enriched-quadratic comparison are recorded. The selected
seven-node mass-lumped quadratic is integrated with GPU evolution, field display,
and live-edit state transfer; its native Metal results agree with the f64 reference.
A fresh interactive browser performance and long-run pass remains deferred at the
user's request.

- Implement linear triangular FEM, lumped mass, second-order explicit stepping,
  and conservative timestep selection. Start with reflecting boundaries.
- Use GPU gather operations and keep evolving state resident on the GPU.
- Retain a small CPU reference path for numerical comparison.
- Render the field; add pulse placement, continuous sources, run/pause, reset,
  single-step, simulation speed, and basic diagnostics.
- Expose mesh size, timestep, substeps, simulation speed, and energy diagnostics.
- Establish a wavelength-based P1 baseline before claiming solver performance:
  use a reference wavelength of 0.4 in the width-2 box, with maximum edges 0.04
  and 0.02 (10 and 20 edge lengths per wavelength), then refine further if error
  requires it. These are starting resolutions, not accuracy guarantees. For
  broadband sources, document the frequency cutoff used for shortest wavelength.
- Measure spatial dispersion against analytic reflecting-box modes over one and
  five crossing times. Reduce the timestep independently to separate temporal
  error from spatial error. Report phase/amplitude error, DOFs, memory, stable
  timestep, and achieved simulated time per wall-clock second together.
- If P1 refinement cannot meet the measured accuracy/throughput target, compare
  modest-order triangular elements (p=2 or p=3) with an explicitly chosen mass
  treatment at equal error. Enriched mass-lumped triangles or an element-local
  DG mass inverse are candidates; a polynomial-degree knob alone is insufficient.
  The p=2 enriched mass-lumped comparison is complete and substantially improves
  phase error at lower DOF than the fine P1 baseline. GPU evolution, field display,
  and transaction transfer now use it at parent h=0.08 by default.

**Completion:** GPU and CPU results agree to an appropriate tolerance; propagation
and fixed-domain energy behavior are sensible; long runs stay bounded. Record
performance versus mesh size and substeps on named hardware/browser versions.
Treat display rate, mesh preparation, and simulated-time throughput as separate
measurements. Include a wave-resolution convergence study; the earlier editor
preview mesh benchmarks do not establish wave-solver performance.

## 4. Transactional live editing with full remeshing

Core geometry-edit transactions and GPU transfer are implemented. Candidate mesh
construction is resumable; operator and transfer-map preparation still form a
short synchronous tail and should be made resumable if larger discretizations make
it visible. Boundary-condition transactions reuse the current mesh and preserve
the live field. Material-coefficient transactions also reuse the current mesh and
preserve the live field.

- Prepare candidate geometry, mesh, operators, boundary state policy, transfer map,
  and timestep while continuing to simulate on the accepted revision.
- Apply the transfer to the latest state at commit, between complete timesteps.
- Coalesce pointer updates into the latest request; maintain at most one active
  candidate. Let useful intermediate builds complete rather than restarting on
  every pointer event.
- Bound preparation work across frames. A monolithic synchronous rebuild does not
  satisfy the responsiveness requirement; use resumable work or a worker.
- Validate candidates and preserve the accepted simulation when preparation fails.
- Define initialization for newly exposed regions and treatment of boundary data.
- Boundary-condition and material-coefficient transactions are complete.

**Completion:** sustained dragging and parameter edits remain responsive, commits
never mix revisions, rejected candidates recover cleanly, and the transfer uses
the state at commit time rather than the state when preparation began.

## 5. Bounded incremental adaptation

**Spatial-field foundation implemented:** control-coordinate edits reuse the
previous mesh, move a bounded region, and repair with constrained flips,
refinement, and conservative interior coarsening. A separate resumable adaptation
transaction now refines and coarsens bulk and constrained boundaries against an
immutable spatial edge-size field. It preserves vertex lineage, applies generation
cooldown, distinguishes mesh identity from geometry identity, and carries the live
quadratic field through the normal atomic GPU handoff. The internal native check
moves the target and requires refinement, coarsening, and zero exposed transfer
nodes. A resumable solution indicator supplies recovery, strong cell, flux-jump,
and physical-boundary residuals plus active-source wavelength limits. It samples
spatial material profiles, includes variable-stiffness divergence, and drives an
optional target-field overlay.

- Implement local mesh motion, retriangulation, refinement, and coarsening, keeping
  full remeshing as a fallback.
- Limit vertex/element counts, repair work per update, and substeps per frame.
- Enforce admissible element quality/scale, with explicit policies when geometry
  cannot be represented within the budget.
- Preserve unaffected regions. Add hysteresis and cooldown to avoid adaptation
  oscillation.
- Start with geometry/quality indicators. Add user wavelength targets and then
  investigate solution-driven indicators.

**Completion:** local edits normally preserve most of the mesh, adaptation advances
across frames without starvation, and challenging edits respect the budgets.

## 6. Higher-order boundary radiation

The first higher-order condition is implemented. Reflecting, first-order outgoing,
and second-order Engquist-Majda auxiliary modes are selectable at runtime. The
second-order mode retains explicit lumped stepping, couples the two incident sides
through shared corner nodes, and transactionally preserves its boundary memory
through geometry edits. CPU and GPU evolution, state handoff, reflection, and
long-time stability have automated checks.

- Extend the reflection benchmark across more angles and frequencies.
- Add higher auxiliary orders only after comparing their cost and stability with
  the implemented second-order condition; use a symmetric formulation compatible
  with explicit mass lumping.
- Keep codimension-1 absorption as the intended design. A damping layer or PML is
  only an optional intermediate experiment, not the target implementation.

**Completion achieved for second order:** it outperforms first order over the
documented angle/frequency cases, its GPU and f64 implementations agree, corner
coupling and transactions are covered, and long runs have no unexplained growing
modes.

## 7. Interior topology and material assignment

Implemented for closed spline loops, open material dividers, and open baffles. Stable regions
and materials distinguish holes and conforming transmitting interfaces. Closed
walls and open baffles have two finite-element traces; baffle traces reconnect at
their free tips so waves can diffract around them. Nested
ownership is validated, triangles carry regions, P2e assembly is piecewise, and
coefficient edits use a same-mesh field-transfer transaction. Version 4 scene
files introduced open-spline span laws; version 5 also preserves periodic hole-span
conditions. Older loops migrate to reflecting spans. Multi-region coordinate edits
took the full-mesh path until carving arrived on 2026-09-15; the carve relabels
kept elements from the compiled topology, so region changes need no special case.

Open dividers stay staged until both ends attach to an outer edge or another divider.
Curve attachment inserts a shape-preserving C0 breakpoint and junction automatically.
The graph stores per-span left/right regions and explicit junctions,
meshes all transmitting branches as one conforming trace, and supports T/crossing
sector relabeling, junction dragging, and region-merge removal by selected
junction-to-junction section. Version 21 persists the graph in draft and accepted
scenes. Since 2026-09-15 coordinate and graph edits repair the mesh by carving
(see the engineering log); only the outer rectangle and the resolution rebuild.

- Give regions, materials, interfaces, and internal walls stable semantic IDs
  independent of mesh vertices and element indices. Keep holes, transmitting
  material interfaces, and two-sided walls distinct.
- Let closed interior loops create material regions without removing their
  interiors. Replace blanket nested-loop rejection with topology-aware containment
  validation and explicit region ownership.
- Store per-material mass density, stiffness, and volume damping. Label mesh
  elements and interface edges from geometry rather than rediscovering regions
  from coordinates after every rebuild.
- Assemble piecewise P2e operators with conforming transmission across material
  interfaces. A true internal wall must separate the two traces; a constrained
  mesh edge alone does not create that separation.
- Represent a free-ended internal boundary as a clamped nonuniform cubic spline.
  Recover it as a constrained mesh chain, duplicate both faces away from shared
  tips, and use mesh-path source stencils so excitation cannot jump through it.
- Add viewport region selection, material creation/assignment, clear material
  colors and legends, and versioned scene persistence with migration from version 1.
- Treat coefficient-only edits as same-mesh simulation transactions. Topology
  changes use the normal remesh and field-transfer path.

**Completion achieved:** nested material inclusions and internal boundaries mesh with stable
labels, piecewise coefficients reach both CPU and GPU solvers, assignments survive
save/load and undo/redo, and coefficient edits preserve the running field without
remeshing.

### Unified curve and face topology refactor

The first open-divider implementation exposed a structural split between closed
`Obstacle` loops, open `InternalBoundary` baffles, and `MaterialInterface` graph
edges. It prevents an open curve from changing role, prevents a divider from
attaching to a legacy closed interface, duplicates curve editing and hit testing,
and leaves the editor overlay and mesher with different notions of a region. The
replacement is one planar arrangement of curves and topology vertices.

The target model has four independent layers:

- A curve is a stable `CurveId`, an open or closed cubic spline, stable logical
  spans, and optional topology-vertex references at spline breakpoints. Open and
  periodic splines retain their existing exact insertion, continuity, and editing
  operations; the surrounding object type no longer determines which operations
  are available.
- A topology vertex is free, interior, or constrained to an outer side and a
  normalized side fraction. Every incident curve breakpoint references the same
  vertex. The vertex position is authoritative, so moving a junction updates all
  incident splines and resizing the rectangle recomputes every attached endpoint.
- The topology compiler derives directed half-edges, ordered sectors, boundary
  cycles, and planar faces from the domain and curves. Each curve side points to a
  derived face. The two sides of a free-ended baffle may deliberately point to the
  same face while retaining distinct finite-element traces.
- Span behavior is separate from curve geometry. A span either transmits with one
  shared trace, separates its two traces with independent per-side boundary
  conditions, or separates them with an explicit coupling such as the thin-gap
  law. An active face owns a stable `RegionId`, material/frame assignment, and
  region source. The exterior and hole interiors are excluded faces.

`Hole`, `material region`, `divider`, and `baffle` remain useful drawing presets,
but are not stored geometry classes. The rectangular outer domain remains a
special editable primitive for this refactor, while its four sides participate in
the same compiled face adjacency and boundary-law representation. General outer
curves are a later slice.

#### Stage 1: topology kernel and immutable snapshots

- Introduce `CurveId`, `CurveSpanId`, `TopologyVertexId`, and `FaceId`, plus unified
  open/closed curve and span-behavior types in `funfern-core`. Keep the types free
  of Bevy, egui, and serde.
- Add exact spline operations needed by topology edits: cut a periodic spline at a
  breakpoint, join compatible open pieces, insert a breakpoint with the required
  knot multiplicity without changing shape, and propagate stable span identities
  through insertion, deletion, split, and merge.
- Build a revisioned, resumable arrangement compiler. It adaptively samples curves
  at the fixed validation tolerance, uses exact orientation predicates for
  intersections, orders incident arms around vertices, traces all face cycles,
  and exposes face lookup for a point and directed adjacency for every span.
- Treat a proper crossing of transmitting spans as an inserted junction. Reject
  tangencies, overlaps, near-contact ambiguity, and crossings involving separated
  or coupled traces until the user resolves them explicitly. Bound subdivision,
  intersection work, vertices, faces, and total compiler work.
- Define draft validity in topology terms. A transmitting open curve is incomplete
  until its endpoints participate in closed face cycles. A separated curve may
  have zero, one, or two free ends. Coupled spans require two active sides. Invalid
  or unfinished graphs remain editable and never replace the accepted snapshot.
- Return structured errors with curve/span/vertex IDs and locations so the UI can
  highlight the exact cause rather than report a generic invalid scene.

The kernel test matrix covers an empty rectangle, nested closed loops, a divider
between outer sides, a branch into a closed interface, T and X junctions, a
same-face free baffle, a one-ended baffle, mixed transmitting/separated sectors,
hole exclusion, crossings, tangencies, overlaps, exhausted work, and domain
resize with attached vertices. Face cycles, orientation, adjacency, and point
lookup are checked without a browser.

**Exit criterion:** the compiler deterministically produces the expected faces and
span adjacency for these fixtures, and stale jobs cannot publish their result.

#### Stage 2: mesher, solver, AMR, transfer, and probes

In progress. The topology snapshot now derives snapshot-local trace-vertex
equivalence from the ordered sectors at every arrangement vertex. Transmitting
spans union the sectors on their two sides, separated spans retain distinct
traces, and a free baffle tip reconnects because it has one surrounding sector.
`TopologyMeshPlan` validates total active/excluded face assignment and projects
compiled face cycles and oriented curve sides into region-labelled trace cycles.
The full-rebuild triangulator now consumes that plan directly, preserving stable
curve/span labels and snapshot trace identities through holes, transmitting
interfaces, free and attached baffles, outer dividers, and junctions. Quadratic
solution transfer now follows unified curve sides and junction-sector traces;
transmitting face split/merge handoffs use geometric overlap instead of requiring
the same region ID on both plans. The app, mesh-repair path, and probes still use
the legacy scene path. The quadratic operator now also assembles directly from the
plan: it evaluates each triangle's assigned region, resolves outer and curve-side
conditions from stable labels, supports paired thin-gap traces, and accepts
multi-region junction nodes.
Separated T-junctions are recovered only after all incident arms are installed, so
the mesher emits the same sector equivalence as the topology compiler; mixed
transmitting/separated junctions retain their conforming paths.
Law-only plan changes reuse the existing mesh. The application cutover waits for
the remaining numerical consumers so one transaction cannot mix label models.
GPU upload no longer caps a node at two incident regions: host-filtered source
weights plus a per-node source-membership flag support arbitrary junction degree
without increasing the portable WebGPU binding count. The point source drives
only the nodes it sees in a straight line, at their distance: nothing behind a
wall, any element edge no other element shares, so nothing beyond a baffle, a
separated curve or a hole (2026-09-29). Volume sources
now compile from active plan regions and the shared material library, retain their
resumable snapshot semantics, and use sparse GPU channel/weight records so every
driven face at a multi-region junction contributes without a two-channel cap. The
solution-error indicator now samples topology-assigned materials, treats
transmitting curve labels as interior flux jumps, and resolves separated boundary
laws and thin-gap pairs directly from the plan. Its adaptive size field remains
keyed by the mesh's explicit `RegionId` labels.

Ordinary probe stencils now have topology entry points as well. Point and line
samples reject ambiguous curve traces, disk and region integrals use active face
assignments and topology material evaluation, and boundary samples validate their
curve/span/side/parameter/region target against the plan before selecting an
adjacent element. Application-level boundary-path metadata and far-field
upload remain for the atomic application cutover. The core far-field compiler now
derives one exterior face from the topology plan, checks compiled curve clearance,
and rejects spatial, anisotropic, lossy, or driven exterior media before producing
its rectangular Huygens stencils.

##### Topology-aware fixed-geometry AMR slice (implemented)

This slice migrates solution-driven refinement and coarsening on an unchanged
`TopologyMeshPlan`. It does not migrate coordinate-edit repair; that arrived
separately as carving (`TopologyMeshUpdateAction::Repair`), which takes the
adapted mesh as its input and keeps the refinement outside the carved band. Only
a changed outer rectangle still goes through `FullRebuild`. The AMR transaction
itself stays local: its input geometry, face graph, trace equivalence, and
boundary sampling are immutable for the lifetime of the job.

**Geometry contract and preflight**

- Give `MeshAdaptationJob` the same dual-input shape as the operator, source, and
  indicator jobs: retain `new` for legacy tests and add `new_topology`, which owns a
  cloned plan. Keep one refinement/coarsening engine and isolate differences behind
  geometry-contract helpers.
- Build a compact topology adaptation index from the plan: active regions; canonical
  physical chains; sampled parameter intervals; expected one- or two-element
  adjacency; planned endpoint trace IDs and points; and opposite-side keys for
  separated curves. A transmitting span has one physical chain keyed by
  `(curve, span)` even though the plan describes both adjacent faces. A separated
  span has independent left and right chains keyed by `(curve, span, side)`.
- Validate the source mesh against that index before changing it. Every triangle
  region must be active. Every constrained edge must lie inside exactly one planned
  interval with the expected label, parameter direction, geometry, adjacency, and
  incident region. Every planned interval must be covered once without gaps or
  overlaps. Every planned `TraceVertexId` must occur once at its exact plan point
  with the expected incident region sectors. Missing separated partners, duplicate
  traces, unknown spans, and a transmitting edge represented as two cracks are hard
  input errors.
- Preserve `MeshVertex::trace` while importing and compacting. It is independent of
  AMR vertex lineage: lineage tracks discretization history, while a trace ID tracks
  a topology sector at a sampled endpoint or junction.

**Legal refinement and coarsening**

- Treat each `PlannedBoundaryEdge` as an immutable straight geometric atom. Boundary
  refinement may insert a no-trace vertex only inside that atom, with its position
  obtained by parameter interpolation on the atom. This preserves the full mesher's
  sampled spline exactly instead of re-evaluating a mutable curve or introducing a
  second approximation.
- Refine outer and transmitting constraints once. Refine a separated constraint by
  locating its opposite side through stable curve/span and normalized parameter
  interval, then split both traces at the same parameter in one operation. Physical
  coordinate equality is an asserted consequence, never the lookup key.
- Pin every vertex carrying a `TraceVertexId`, every outer corner, and every planned
  interval endpoint. These include spline sampling vertices, span boundaries, free
  tips, attached endpoints, and all junction sectors. Only AMR-created boundary
  vertices inside one planned interval may be removed.
- Permit transmitting-boundary coarsening within one atom when the ordinary
  orientation, target-length, region, and quality tests pass. Coarsen separated
  sides as one paired operation and require both sides to choose the same retained
  parameter. Never merge across plan atoms or spans, change a trace equivalence
  class, remove a face's last element, or collapse an interior vertex into a
  different region or constrained sector.
- Classify constrained vertices from both boundary-edge incidence and trace IDs;
  topology junction endpoints often intentionally have `boundary == None`. Extend
  the existing relaxed angle test only to triangles touching a separated trace, not
  to ordinary transmitting material interfaces.
- Share the boundary-adjacency rule used by full topology meshing and AMR
  verification: outer and separated edges have one incident triangle; transmitting
  topology curves have two. Edge legalization remains unable to cross any
  constrained chain and must retain equal region IDs across every unconstrained
  edge it flips.

**Publication and failure behavior**

- Add a topology-aware final verification pass over triangles, constrained chains,
  separated pairs, trace vertices, and active regions. It must prove that refinement
  merely subdivided planned atoms and coarsening merely removed AMR-created
  subdivisions. Preserve the source geometry revision, publish a fresh mesh
  revision, and remap lineage, cooldown, boundary metadata, and trace IDs together.
- Keep construction and mesh scans resumable under the existing work budget. A
  topology-change or capacity limit may publish a verified partial adaptation as it
  does today; a work-limit or contract error publishes nothing and leaves the source
  mesh and adaptation state untouched.
- The job owns its plan snapshot. The later application cutover must still reject a
  completed job whose source mesh/settings token is stale before operator assembly
  or field handoff.

**Tests and cutover gates**

- Retain the legacy AMR suite and add slice-size determinism for the topology path.
  Compare legacy and topology results for a one-face rectangle, including repeated
  refine/coarsen generations and cooldown lineage.
- Exercise region-dependent targets on a transmitting divider and a closed material
  interface. Verify both incident regions remain connected and their shared chain
  retains two-element adjacency.
- Refine and coarsen a free baffle, an outer-attached baffle, a fully separated
  T-junction, a mixed transmitting/separated junction, and a paired thin gap. Assert
  stable trace-sector identity, coincident opposite chains, preserved free-tip
  reconnection, and pinned junction vertices.
- Cover malformed meshes explicitly: missing or misoriented separated partners,
  a lost/duplicated trace ID, a boundary edge spanning two planned atoms, an unknown
  region or span, and incorrect one-/two-sided adjacency. Each must fail before
  publication without mutating the source or state.
- Run an end-to-end core regression from topology indicator to AMR, topology
  operator assembly, quadratic transfer, and several finite wave steps. With an
  unchanged topology plan, transfer must report no exposed nodes and preserve a
  quadratic field to tolerance.
- Completion requires formatting, workspace tests, Clippy with warnings denied,
  native release compilation, and a release Trunk/WebGPU build. The application
  continues using legacy AMR until the atomic document cutover; this slice proves
  the topology numerical path directly without temporarily mixing label models.

- Make meshing consume a completed topology snapshot instead of independently
  rediscovering loop nesting and open-divider regions. Triangulate each active face
  and recover each logical span as a constrained chain with `CurveSpanId`, side,
  and adjacent `RegionId` labels.
- Derive degree-of-freedom equivalence from span behavior. Transmitting spans share
  nodes across material jumps; separated spans duplicate their traces; coupled
  spans use the duplicated traces plus the coupling operator. At a junction,
  sector connectivity determines which coincident nodes are shared.
- Replace the current assumption that a wave node belongs to at most two regions
  with topology-supplied trace/sector memberships. This is required for three or
  more regions meeting at a point.
- Update local-repair eligibility and application-level probe metadata to consume
  the new labels. Core point/line/boundary/area stencils already use the topology
  plan. Preserve the existing full-remesh transaction as the safe first path for
  graph edits; local graph repair is a later optimization.
- Compile far-field contours only when the inset contour lies wholly in one
  uniform exterior face. Disable it with a precise reason when interfaces or
  varying exterior material cross that face. This is implemented in the core
  topology path; application upload switches during the atomic cutover.
- Add numerical comparisons for old supported scenes, multi-region junction
  assembly, separated same-face traces, transfer through face split/merge, AMR
  commit continuity, and finite long runs with all supported boundary laws.
- Preserve expected active area, boundary chains, side orientation,
  material-at-point results, and region connectivity from representative current
  examples as fixtures. Do not retain a production legacy-geometry adapter solely
  for these comparisons.
- Keep exact mesh reuse for unchanged topology plans and skip remeshing for
  boundary-law-only changes. Coordinate motion and graph edits repair the mesh
  by carving the changed atoms' band (done 2026-09-15); no spline evaluation is
  needed because the plan's atoms are straight.

**Exit criterion:** the solver and probes use no coordinate-side guesses for
region or trace identity, existing examples retain their behavior, and junction
fixtures assemble and step without leaks or invalid node-membership errors.

#### Stage 3: document model, face assignments, and persistence

In progress. The dependency-free authored `TopologyScene`, explicit active or
excluded face dispositions, oriented boundary anchors, structured assignment
errors, same-face separator endpoint check, synchronous convenience compiler, and
resumable scene compiler are implemented in the core. The headless application
document now creates closed curves, free or attached baffles, and attached
separators; it remaps split-span anchors and boundary probes and resolves curve
removal ownership atomically. The strict version-22 codec and all eight built-in
examples now use this document directly, including sources, probes, materials,
frames, boundary laws, far-field settings, and presentation state. Loading reseeds
stable IDs and begins with empty history. Remaining spline topology edits and the
live atomic UI/runtime switch still await the cut.

The application cutover needs a stable authored face reference. `FaceId` is an
ordinal in one compiled snapshot, so persisting it would make material ownership
change when an unrelated edit changes face traversal order. A point seed is also
unsafe because a moving divider can pass over it. Persist an oriented boundary
anchor instead:

```text
TopologyScene
  geometry: TopologyGeometry
  physics: PhysicsModel
  materials: [Material]
  regions: [Region]
  face_assignments: [AuthoredFaceAssignment]
  volume_sources: [VolumeSource]
  outer_boundaries: OuterBoundaryConditions

AuthoredFaceAssignment
  anchor: Outer(side, fraction)
        | Curve(curve, span, side, parameter)
  region: RegionId | Excluded
```

The parameter is inside the referenced logical span. It disambiguates faces when
a crossing divides one span into several compiled atoms. `resolve_face_anchor`
maps the anchor to a snapshot-local `FaceId`; derived `FaceRegionAssignment`s then
feed `TopologyMeshPlan`. Anchors at an endpoint, on an ambiguous crossing, on a
deleted span, or on the wrong side of an excluded face fail with an ID-bearing
validation issue. Every active region resolves to exactly one bounded face, no two
assignments may resolve to the same face, and every valid bounded face has exactly
one active or excluded assignment. A face omitted from the assignment list is a
persistent invalid-draft state until the user chooses a material or hole. The
exterior is never assignable.

- Replace `Scene.obstacles`, `Scene.internal_boundaries`,
  `Scene.material_interfaces`, and `Scene.junctions` in the application document
  with `TopologyScene`. Materials remain a library; region material/frame state
  and volume sources keep their stable `RegionId` references.
- Store only authored geometry, anchors, laws, probes, sources, and presentation
  settings. Keep the compiled topology snapshot and mesh plan in a revision-keyed
  cache, never in serialization or undo history. Draft and accepted scenes each
  have independent cache entries.
- Centralize topology mutations as editor commands. Insertion, control removal,
  split/join, curve reversal, junction materialization, attachment, detachment, and
  deletion must return an ID-remap record. Apply that record to region anchors,
  selected spans, and boundary probes before the command is committed. Coordinate
  movement does not need a remap.
- Normalize a proper transmitting crossing into authored C0 breakpoints and one
  stable topology vertex before accepting or persisting it. A derived crossing
  must not become an unselectable, unstable junction in the editor.
- When a face splits, its existing anchor determines which daughter retains the
  old `RegionId`. A creation command either gives the other daughter a new region
  and anchor or leaves it visibly unassigned. When faces merge and assignments
  differ, the delete command must carry the surviving assignment; it must never
  select one by traversal order. Deleting a hole or separated baffle is
  unambiguous.
- Keep region probes and sources with the surviving `RegionId`. Deleting their
  region removes or retargets them as part of the same visible, undoable command;
  never leave a probe silently sampling a different face.
- Replace legacy boundary-probe targets with stable topology paths. An outer target
  stores ordered outer sides. A curve target stores `CurveId`, an ordered bounded
  list of `CurveSpanId`s, `CurveTraceSide`, direction, and sampling preset. Knot
  insertion expands the path, reversal reverses it and swaps orientation, and
  removal is rejected if the remaining path is no longer contiguous.
- [x] Add scene-file version 22 as a deliberate compatibility break with no
  versions 1 through 21 decoder. Rewrite the built-in examples directly in the
  version-22 model.
- [x] Switch shared-link and recovery payloads to version 22 during the atomic live
  cut. Ignore obsolete local storage with one clear notice; loading an obsolete or
  malformed file must leave the current document untouched. The payloads moved
  with the Stage 6 switch on 2026-09-14 (the link's `scene=v1.` names its packing,
  not the scene); the notices followed on 2026-10-03, in a window held until
  closed: an autosave that does not open says "Previous session not restored"
  and is replaced at the next autosave, and a link that does not open says why
  and still restores the autosave. The same day the address's link again
  follows the document, which the switch had dropped.
- [x] Keep one complete topology edit as one `DocumentModel` history entry. Loading
  clears history as it does now. Invalid drafts, including unresolved anchors and
  incomplete transmitting dividers, remain serializable and undoable.

Before changing the live application, add document-level tests for anchor
resolution across coordinate movement, curve sampling changes, crossings, knot
insertion/removal, split/join, and reversal. Cover face split/merge ownership,
dependent probe/source handling, exact version-22 round trips, invalid-draft round
trips, stale compilation rejection, and atomic failure of old or malformed files.

**Exit criterion:** version 22 round-trips exact semantic state, obsolete schemas
fail atomically with a useful message, and undo/redo restores geometry, face
assignments, probes, sources, and accepted/draft pairs together.

#### Stage 4: cooperative rebuild and atomic runtime contract

In progress. `TopologyMeshingJob` now cooperatively bridges cycles, clips faces,
legalizes, refines, recovers separated curves, and verifies output, with exact
slice-size determinism. The application library now carries one immutable accepted
topology bundle through meshing, assembly, transfer, volume-source compilation,
ordinary probes, and far-field compilation. A coordinator retains the active state
until the caller explicitly acknowledges successful GPU upload and rejects stale or
failed candidates without publication. Source/probe/far-field-only edits reuse the
exact topology, mesh, and operator; material and boundary-law changes reuse the mesh
and build an exact transfer; coordinate and graph changes take the typed cooperative
full rebuild. The visible application still launches its legacy transaction until
Stage 5 removes its object-specific editor dependencies.

The topology mesher was originally synchronous while the live legacy mesher
yielded after a small work slice. Switching it directly would have frozen the
browser during a full rebuild, so the topology full-rebuild path must remain a
deterministic cooperative job before the application document changes over.

- Split topology meshing into bounded phases: plan import, one-face triangulation
  and refinement, separated-trace recovery, junction/slit recovery, legalization,
  verification, and publication. Yield on both primitive work and elapsed frame
  budget. The final mesh must be identical for every slice size.
- Carry one immutable accepted bundle through the complete transaction:

  ```text
  AcceptedTopology
    document_revision
    topology_revision
    authored: Arc<TopologyScene>
    snapshot: Arc<TopologySnapshot>
    plan: Arc<TopologyMeshPlan>
  ```

  Mesh, assembly, volume-source compilation, transfer, GPU upload, probes, AMR,
  indicators, overlays, and far-field compilation must all reference this bundle
  or its token. No candidate may combine an old scene with a newly compiled plan.
- Keep the last accepted bundle and GPU state running while draft compilation,
  meshing, assembly, transfer, or upload is pending or fails. Publish the complete
  candidate atomically only after GPU resources are ready. Preserve requested
  run/pause state, simulation time, and compatible probe histories across a normal
  handoff; example load and explicit reset still request a fresh field.
- Use `topology_mesh_update_action` for transaction classification. Material,
  formula, source, boundary-law, and presentation changes reuse geometry. Curve
  coordinate and graph changes took the verified full topology rebuild initially,
  reported as a typed `CoordinateRepairDeferred` decision; that decision became
  `Repair` by carving on 2026-09-15 without a change of UI policy.
- Route production calls through `assemble_topology`, topology volume-source and
  probe compilers, `SolutionIndicatorJob::new_topology`,
  `MeshAdaptationJob::new_topology`, and topology far-field compilation. Material
  property overlays resolve the same active face assignments. Point-source region
  lookup uses the committed plan; a source exactly on an interface gets a precise
  ambiguous-placement status.
- Include document, topology, mesh, adaptation, and GPU generations in stale-result
  checks. Cancellation discards partial output without touching the active bundle.

Core tests compare topology mesh output across tiny and large work slices and
exercise cancellation at every phase. Application transaction tests cover
material-only reuse, law-only reuse, graph and coordinate rebuilds, failed draft
compilation, failed mesh or upload, AMR handoff, ordinary probes, far field, and a
stale completion arriving after a newer edit.

**Exit criterion:** a topology rebuild never monopolizes a browser frame, every
published numerical object names the same topology token, and failure at any stage
leaves the running simulation intact.

#### Stage 5: drawing, selection, attachment, and face UI

The UI stays geometry-first. **Closed curves** and **Open curves** are the two
object families; a compact purpose choice only supplies their initial face or span
configuration. Purpose does not create a separate stored object type and does not
restrict later editing.

**Draw popover**

- Keep the top-bar **+ Draw** entry. Divide the popover into two clearly labelled
  groups:
  - **Closed curve** contains Circle, Rectangle, Polygon, and Spline.
  - **Open curve** contains Polyline and Spline.
- Each group has one compact initial-purpose control next to or directly below its
  tools. Closed curves choose **Subdomain** or **Hole**. Open curves choose
  **Subdomain separator** or **BC baffle**. Present each pair as two mutually
  exclusive checkbox choices, remember the last choice per family, and do not make
  users choose it again for repeated drawing.
- A closed **Subdomain** starts transmitting and asks for its interior material. A
  **Hole** starts separated and asks for its domain-side condition. A **Subdomain
  separator** starts transmitting and asks for the new side's material. A **BC
  baffle** starts separated and asks for its initial condition. Thin gap remains a
  coupling in the contextual editor.
- A Subdomain separator can start only on the boundary of an active face. Once its
  first segment establishes which incident face it enters, only boundary points of
  that same face are valid completion targets. Outer sides, closed curves, existing
  open curves, and authored junctions participate when their relevant side bounds
  that face. At a multi-sector junction, the hovered sector and live path preview
  disambiguate the intended face.
- While drawing a separator, show valid start and completion targets in gold and
  dim invalid boundary targets. Enter or clicking the final point commits only when
  both endpoints are attached, the path lies inside the selected face, and the
  result creates two valid daughter faces without an illegal crossing or contact.
  Otherwise keep the construction gesture active with a short reason; Escape
  cancels it without changing the document. A later edit may still invalidate
  an accepted separator, in which case the normal persistent-invalid-draft
  behavior applies. Detaching one of its ends is not such an edit: the end is
  pulled back off what it held and the two daughter faces merge, the user
  asked which keeps its material as a deletion asks, so the draft stays
  valid (since 2026-11-03).
- A completed separator keeps the old material on the daughter containing the old
  face anchor; the other daughter receives the selected material. This avoids
  asking the user to reason about left/right before the curve has a direction.
- Preserve the two-point spline-baffle shortcut that inserts equidistant internal
  controls for a straight cubic. Drawing stays active until explicitly dismissed
  where the current tool already has repeat placement.
- Use one attachment hit-testing path for all open curves: authored junctions,
  loose ends of other open curves, vertex-less breakpoints, then outer sides and
  any curve interior, in that precedence. Separators filter it through the
  same-face completion rule; BC baffles allow free, singly attached, or doubly
  attached endpoints. A curve-interior drop performs exact C0 breakpoint insertion
  and creates or reuses a topology vertex in one history action; a breakpoint drop
  makes that breakpoint the junction without inserting a span. A loose-end drop
  welds the curves into one — valence two is one curve, never a junction — and a
  loose end meeting its own curve's other end closes the loop. The same targets
  serve when a loose end is dragged: the weld happens on release and is one
  history action together with the drag. Render targets above geometry and law
  strokes. Keyboard-accessible **Attach endpoint** and **Detach endpoint** actions
  provide a precise fallback.

**Viewport selection and manipulation**

- Replace object-specific selection with `CurveId`/`CurveSpanId`. One ordinary
  control selects and moves only that control. An attached breakpoint selects its
  authoritative `TopologyVertexId`; dragging it moves all incident curves once.
  Dragging the control of a loose end is the weld gesture above.
- Deleting spans or curves that merge several subdomains into one highlights the
  candidates in the scene and takes a click as the survivor, independent of
  which panels are open; a deletion that would merge subdomains in more than one
  place is refused with a reason.
  Multiple selected spans remain a rigid transform selection, including the
  existing translation, scale, rotation gizmos, snapping, and marquee behavior.
- Keep handle priority over spans, Shift span toggling, command-click whole-curve
  selection, and right-drag/two-finger viewport navigation. Preserve the
  direction-dependent marquee: left-to-right fully encloses, right-to-left hits.
- A rigid transform changes nothing outside its selection. A selection holding
  only some arms of a shared junction, or one whose boundary knot is smooth, is
  therefore not rigidly movable, and the gizmo does not appear for it. If every
  incident arm is selected, transform the vertex once. Marquee selection and
  **Isolate at C0** are how the user widens a selection until it moves.
- Draw a small direction arrow on the focused curve and tint the selected trace
  side. `Left` and `Right` always mean relative to increasing curve parameter;
  bulk edits across curves apply that same coherent rule.
- Keep outer-edge/corner selection and extent editing in the same contextual area
  as curve editing. A topology vertex attached to an outer side follows a domain
  resize through its stored fraction.

**Edit panel**

- Keep one lean contextual inspector below the collapsible feature list. Do not
  reintroduce operation modes, a collapsible Transform group, or explanatory
  paragraphs. Geometry moves remain available immediately after selection.
- Order controls as: selection/coordinates, transform and gizmos, spline tools,
  attachment/topology actions, then span behavior and boundary laws. Show only
  controls that act on the current selection.
- Selected spans expose **Transmit** or **Boundary**. For a separated span with one
  active side, show a single **Domain side** law. With two active sides, show the
  Left/Right picker and highlight that side in the viewport; show coupling only
  when both traces support it. Mixed multi-selection remains editable through
  explicit common-value actions.
- A closed curve with one well-defined interior face gets a compact
  `Inside: Hole | <material>` shortcut. Full region frame, source, and library
  editing remains in **Materials**. Divider removal previews the merged face and,
  only if assignments differ, presents **Keep <material A>** and
  **Keep <material B>** before committing.
- Delete acts on the current semantic selection. Deleting a control, span path,
  curve, junction, or dependent probe is one history action and either includes a
  complete ownership choice or leaves the document unchanged with a specific
  reason. Escape restores the pre-drag document as today.

**Materials, overlays, probes, and status**

- Build Materials > **Subdomain assignment** from the current compiled draft.
  Rows show stable region/material names and swatches, never `FaceId`. Picking a
  face highlights its complete derived boundary. An unassigned face offers
  **Assign material** or **Make hole**; the latter is disabled when transmitting
  adjacency would make the mesh plan invalid.
- Keep **Library** unchanged. A region frame remains fixed unless the complete
  defining boundary undergoes one rigid/similarity transform; do not infer a new
  local frame orientation from a general junction graph.
- Derive both **Materials** and **Subdomains** overlays from the draft snapshot.
  Materials uses the assigned material colors; Subdomains uses categorical region
  colors so adjacent equal-material faces remain distinct. A compilable but
  unassigned face gets an amber hatch. Never preview draft topology using the last
  committed mesh.
- Preserve probe panel and floating readouts. Boundary probes pick the same span
  and side highlights as boundary editing. Area-region probes follow `RegionId`.
  Double-click behavior and view toggles stay unchanged.
- Use one status-bar sentence for the active phase, such as
  `Geometry invalid: divider endpoint is free`, `Topology rebuilding: tracing
  faces`, `Mesh rebuilding: recovering junctions`, or `Simulation ready`. Do not
  add a second permanent progress label to the Simulation panel.
- If geometry compilation fails, draw the authored draft in red over a subdued
  accepted reference. If geometry compiles but assignment fails, retain normal
  curves and highlight the relevant face/anchor in amber or red. The invalid draft
  remains fully selectable and editable in either case.

Editor tests use synthesized egui pointer events for inner and outer attachment,
both curve families and all four initial purposes, separator start and same-face
completion filtering, refusal of unattached separator completion, selection
priority, junction dragging and partial-arm blocking, detach, divider removal and
ownership choice, bulk span conditions, side orientation, overlay face picking,
Delete, Escape, and one-entry history.
A short manual native/browser pass checks visual layering, narrow layout, touch
targets, and gestures. Browser WebGPU execution remains a local smoke check rather
than a CI requirement.

**Exit criterion:** users can build, attach, reconfigure, and remove the same curve
without knowing its former object class, and the draft overlay agrees with the mesh
that will be committed.

#### Stage 6: atomic application switch and legacy removal

**Implemented 2026-09-14.** The production path now uses version 22 and unified
topology identities end to end. The legacy editor and codecs were removed on
2026-09-16, once the shared value codecs moved into `topology_persistence`.

- Land the new document/editor commands, cooperative mesh job, and UI structures
  behind non-production tests first. Switch document loading, validation,
  rendering, hit testing, simulation transactions, AMR, probes, far field, and
  overlays in one integration change so a frame cannot mix legacy and topology
  identities.
- Rewrite every bundled example in the new authored model and make the first
  example the startup document. Check its sources, probes, boundary laws, material
  frames, view settings, and readout state rather than comparing geometry alone.
- Delete production uses of `ObstacleId`, `InternalBoundaryId`,
  `MaterialInterfaceId`, `JunctionId`, object-specific `GeometrySpan` variants,
  legacy boundary-probe targets, and legacy mesher/operator/probe/AMR entry points.
  Keep legacy core algorithms temporarily only where they provide numerical
  equivalence fixtures; do not ship a compatibility adapter.
- Update architecture notes, file-format documentation, examples, help text, and
  the engineering log. Topology coordinate movement's initial full-rebuild
  behavior and its replacement by carving are both recorded there.
- Run formatting, Clippy with warnings denied, the complete core/app suite, native
  release compilation, release Trunk/WebGPU compilation, scene fixtures, and the
  local browser smoke suite where WebGPU is available. Record handoff times for a
  multi-region junction example and confirm that the cooperative topology job
  stays inside its frame budget.
- Use a source audit as a final gate: the application production path must contain
  no old geometry IDs and no calls to legacy scene meshing, assembly, indicator,
  adaptation, transfer, source, ordinary-probe, or far-field compilers.

**Completion:** one stored curve model, one compiled face map, and one span-law
model drive validation, rendering, meshing, simulation, probes, persistence, and
editing. Inner-loop attachment, outer-resize propagation, same-material subdomain
display, divider removal, and multi-region junction behavior all have direct
non-browser regressions.

## 8. Boundary spans and assigned conditions

Open-baffle knot spans are implemented. A selected span exposes its left and right
faces independently; each face can reflect, use driven Dirichlet/Neumann data, or
use either outgoing order. Alternatively, the pair can use one conservative
thin-gap spring. Assignments survive resampling,
knot insertion, undo/redo, and versioned persistence. Removal rejects a merge when
the two affected spans disagree. Outer sides, hole spans, and baffle spans now use
the same viewport selection and inspector workflow.

- Represent selectable logical spans independently of sampled mesh edges. Outer
  sides and spline knot spans retain stable assignments through resampling and
  ordinary control-point motion.
- Assign the existing reflecting, first-order outgoing, and second-order auxiliary conditions per span,
  with explicit defaults and visible viewport/panel labels. Add further fixed or
  prescribed conditions only with defined scalar-wave semantics.
- Keep independent baffle face laws and paired thin-gap coupling as exclusive span
  modes. Include coupling in the explicit timestep bound and treat
  frequency-dependent laws as auxiliary boundary state.
- Define how insertion, removal, seam changes, splitting, and merging inherit or
  combine span assignments. Ambiguous edits remain drafts until resolved.
- Assemble mixed boundary conditions and handle junction nodes where neighboring
  spans use different conditions.
- Generalize the completed higher-order outer-side condition to assigned exterior
  spans, preserving its endpoint/corner coupling and auxiliary-state transactions.

**Completion:** mixed conditions can be painted onto stable spans, survive all
document operations, assemble consistently on remeshed edges, and pass reflection,
junction, transaction, and long-time stability checks.

## 9. Product spline editing

The transform slice is implemented with exclusive single-control editing and
multi-span selection. Selected spans support bulk boundary assignment; complete
curves support rigid pivot-snapped dragging, numeric affine transforms, and a
viewport rotation gizmo. Duplication and exact baffle straightening retain span
assignments. Repeated knots now expose C1/C0 refinement on loops and baffles;
open baffles split and merge without losing span laws or oriented face semantics.
Contiguous and disjoint partial-span selections can be isolated at their exposed
C0 knots and transformed rigidly, including across a periodic seam. Smoothing
uses exact knot removal where possible and an explicit least-squares reshape with
a reported displacement bound otherwise. Selected loops can convert between
hole, material-interface, and closed-wall roles with explicit region ownership.

- Keep complete-curve translate/rotate/scale, duplication, snapping, and alignment
  predictable under span selection.
- Expose knot-interval and seam editing without conflating control positions with
  interpolation points. Preserve or clearly report changes to span assignments.
- Add direct span selection and the topology operations needed by interior regions,
  including explicit loop role changes and safe split/merge workflows.
- Keep every completed gesture as one history action, retain invalid drafts, and
  make dense scenes manageable through selection filtering and clearer overlays.
- Evaluate rational weights and additional continuity/corner controls after the
  product workflows identify a concrete need.

**Completion:** common geometry and assignment tasks do not require editing JSON,
all new actions round-trip and undo correctly, and viewport interactions remain
predictable on representative dense scenes.

## 10. Single-patch IGA

- Implement an untrimmed spline patch and spline solution basis, quadrature,
  operators, field evaluation, and state transfer.
- Investigate mass treatment and timestep restrictions rather than assuming the
  triangle solver's diagonal mass treatment transfers unchanged. Spikes 1 and 2
  measured on 2026-10-03 (`docs/spikes/funfern-iga-feasibility-spike.md`):
  row-sum lumping alone is 280 times worse than the seven-node triangle at
  equal dofs; the lumped diagonal followed by two Jacobi sweeps toward the
  consistent mass, applied through the sample tables, is symmetric
  positive-definite, matrix-free, nine times more accurate than the triangle
  at equal dofs on quadratic splines, and about half its CPU time at equal
  spatial accuracy. Gauss 2 × 2 has no spurious modes; one point per span
  does. The clamped corner function is an outlier that costs a factor of two
  to three in the step; an unclamped basis of the same space takes most of it
  back. Leapfrog's temporal error dominates at the larger stable step; the
  modified-equation Störmer scheme (spike T, same day) is fourth order in
  time for one extra pass a step and a √3 larger step, 13% of the throughput,
  and cuts that error 50 to 60 times; it fits the triangle solver the same
  way. Spike 3 (same day): a Coons patch over a smooth closed boundary keeps
  its accuracy (a disk's J3 mode to 3e-6) but loses the step, 1 to 2% of an
  equal-area box's, because a single bijective patch of a smooth domain has
  singular corners; condensing or mass-scaling the corner functions buys the
  step back only at the same rate it costs accuracy. A deformed box keeps
  about half the step, 0.52 to 0.56 with one side pushed out by a fifth of
  its width (first read as 0.82 to 0.87 over a quarter of the patch, VER-38
  of the 2026-10-20 review). So the single patch is the scene's own box, with
  the curves inside it as materials; a curved outer wall needs multipatch.
  Spike 4 (same day): a
  material interface on a knot line with the right continuity (plain basis
  for a density jump, a C⁰ knot for a stiffness jump) reflects a pulse to
  Fresnel's value at high order; an interface between knot lines, or a kink
  the basis cannot make, is second order, about 1% of the reflected energy
  at 6 spans per pulse width. An IGA scene is therefore a box patch whose
  material regions are parametric rectangles, curved through the control
  net; free curves inside it are immersed and below the conforming
  triangle. Spike 5 (same day): a control-point move rebuilds 3% of the
  samples with no artifact, knot refinement carries field and flux exactly
  through the flux's potential, and a deformed box costs only its smaller
  step. The spikes are complete; the single-patch IGA scene is feasible as
  a deformed box with knot-aligned regions. The design note
  `docs/spikes/funfern-iga-scene-design.md` (2026-10-03) lays out that
  document kind, what it reuses and what is new, and proposes milestones:
  M0 the fourth-order integrator for the triangle solver (regardless), M1
  the CPU patch path as the decision checkpoint, M2 the device, M3 the
  editor and a patch gallery. **Postponed on 2026-10-04** by the user's
  decision. The bar for any IGA in this product: it does everything the
  triangle solver does and most of it better, or it is not incorporated; and
  it is automatic, building its own spline space from today's documents with
  usage roughly as now, patch editing exposed only in an advanced mode. The
  box-patch document kind fails both: today's scenes do not transfer, and net
  and knot editing is its main way of working. Automatic routes exist only
  on paper (automatic multipatch, immersed curves, smooth splines on the
  triangle mesh; see Later experiments), and every one degrades from the
  flat box the spikes measured at about twice the triangle's speed at equal
  accuracy. The fourth-order integrator, the spikes' largest transferable
  gain, goes ahead on the triangle solver (Later experiments). The spike
  module and examples stay as reference.
- Reuse the UI and transaction lifecycle, with discretization-specific numerical
  kernels where appropriate.
- Compare propagation, editing behavior, and cost against the triangular solver.

**Completion:** an interactive browser IGA wave example works on one patch, with
documented numerical and performance observations.

## Later experiments

Multipatch/trimmed IGA, higher-order triangles, and physical moving-boundary effects.
Time-domain FEM-BEM coupling is not planned for the initial implementation.

- [x] Pulsed and gated signals. `TimeSignal` was harmonic only, so a document
  could not hold a pulse, and the run-time pulse act is not a document feature.
  That kept time of flight, group delay in a Klein-Gordon medium, echoes, an
  ellipse refocusing a flash and pulsed Doppler out of the gallery
  (`docs/spikes/funfern-gallery-plan.md`, "Blocked"). Done on 2026-09-29
  (`docs/engineering-log.md`): a `Pulsed` variant with a flat-top, Gaussian or
  sinc envelope, a start and a repeat, imposed as authored by point and volume
  sources and Dirichlet and Neumann walls and faces, persisted in version 22,
  run on the device, edited in one signal editor with a shape window, and read
  by probe spectra. Batches F and G built four of the scenes on 2026-09-30:
  the time of flight and the group delay as one, the plasma group delay, the
  ellipse flash and the echo comb. Pulsed Doppler was dropped: the moving
  grating adds its frequency to every one rather than scaling them, and a
  faithful Doppler needs moving geometry, above
  (`docs/spikes/funfern-gallery-plan.md`, G3).

- [x] Pulsed and gated material time drives, straight after the signals: the
  same envelopes on a material's `TimeDrive`. Unlike a signal it enters the
  step's timestep bound through its extrema and the energy balance through its
  rate, so it takes its own admission and temporal-work terms. Done on
  2026-09-29 (`docs/engineering-log.md`): a gate beside each drive, on both
  coefficient rows and both loss channels, its carrier counted from each
  pulse's centre. Every envelope stays within ±1, so the extrema are the
  ungated carrier's and no admission term was needed; the temporal work took
  only the product rule. Run on the device with one window per lane, and set
  from a Timing row in the Advanced drive editor. Batches F and G built the
  temporal slab, the pump burst, as the pumped drum, and the chopper on
  2026-09-30 (`docs/spikes/funfern-gallery-plan.md`, G2 and G4).

- [ ] Pulse start marks on the probe time plots, so a time of flight or an
  echo reads straight off a trace. Waiting on a way to draw them that does not
  clutter plots of scenes with many pulses.

- [x] A transfer spectrum between two probes: one broadband pulse (a sinc is
  flat across its band) measures what a frequency sweep does now. Done on
  2026-09-29 and 30 (`docs/engineering-log.md`): a point readout's **Transfer
  from** divides its field by another point probe's or by what a source
  imposes, averaged over Hann-tapered segments (Welch) of its own length, 8 s
  by default, and draws the ratio as one more plot, zoomed and panned with the
  spectra. Measured on the CPU: an empty channel reads flat at one between
  probes and at `(w/2c) sinc(πfw/c)` from a launcher, and in an open box the
  readout matches a whole pulse's unwindowed ratio to 1.5% from 4 s segments
  up. Batch F (2026-09-30) reads the photonic crystal, the etalon and the
  cavity filter with it, each sample divided by an empty reference arm.

- [ ] A time-of-flight or arrival readout, and a probe's envelope trace (the
  magnitude of its analytic signal), for group delay. Waiting on the same kind
  of readout design.

- [x] An authored viscous loss channel: the Gate O short-wave viscosity
  (`docs/spikes/funfern-gate-o.md`, "The short-wave limit") as a named,
  persisted loss channel on any material, off by default, its rate `α/h`
  scaled to each element's own ceiling. It damps a mode by the square of
  its share of that ceiling, so it trims mesh-scale residue and spares
  resolved waves, and it would let a scene band-limit its own gain.
  Measured on 2026-09-27 (`docs/engineering-log.md`): on the unpumped fiber
  at edge 0.04, where the signal has about seven nodes per wavelength, it
  takes 20% of the far-end signal at α = 0.25 and 4% at α = 0.05. On the
  dispersive fiber α = 0.05 halves the leftover 17.5 Hz rung, and on the
  Kerr slab α = 0.25 halves its 17.5 Hz residue for 1.5% of the signal.
  The device already applies the stress for van der Pol. The work is the
  authoring, persistence, its own loss lane, the law summary and a preset.
  Done on 2026-10-03 (`docs/engineering-log.md`): `Material::short_wave_loss`,
  α in [0, 1], catalogue row D4, saved only when on; its own CPU energy lane,
  the device's primary-loss lane; an Advanced group with the Mesh-scale trim
  preset at α = 0.05. The parametric fiber carries α = 0.5 and the Kerr
  slab α = 0.25. Since a later
  change on 2026-10-03 it composes with every field law, Kerr and saturable
  in either row: the nonlinear kick applies the stress, the lane is counted
  through the law's own store, and the cap sees the law's effective mass and
  stiffness.

- [x] Van der Pol beside a field law. Its loss stage solves
  `Q̇ = −(β + αu²)Q` exactly because `u = Q/m`; under a Kerr or saturable
  map there is no closed form. Done on 2026-10-03
  (`docs/spikes/funfern-gate-o.md`, "Van der Pol beside a field law";
  `docs/engineering-log.md`): the stage reads the node's field through its
  own map, the exact Bernoulli map at the secant `α(u/Q)²` taken at the
  stage's midpoint flux in two passes, second order; the weighting is the
  one passive losses already used beside a field law. It also fixed van der
  Pol beside a pumped mass, which failed on its first step.

- [ ] Smooth splines on the triangle mesh, the one IGA route that meets the
  bar of §10 on paper: a C¹ quadratic space such as Powell–Sabin splines
  built on the mesher's own triangulation, so documents, the editor and live
  edits stay as they are. Unmeasured: lumping and sweeps on such a basis,
  dispersion per dof against P2e, stencil width on the device, walls, and
  where the continuity must break at material interfaces. A spike series of
  its own before any design, measured against the box-patch numbers in
  `docs/spikes/funfern-iga-feasibility-spike.md`.

- [x] A fourth-order time integrator for the triangle solver: the
  modified-equation Störmer step, `b` drifting on `P (Q − dt²/12 · K u)`,
  one extra gather, scatter and field pass before the drift and a √3 larger
  stable step. On the spline patch it cut the temporal error 50 to 60 times
  for 13% of the throughput (`docs/spikes/funfern-iga-feasibility-spike.md`,
  "Spike T"); the app runs P2e where its temporal error, about +0.064 rad at
  t = 10, is seven times its spatial error. Needs a design check first: the
  production step holds implicit boundary kicks, loss stages and nonlinear
  maps, and the dt⁴ correction is exact for the linear part only. Stage A,
  the design check, done on 2026-10-04 (`docs/spikes/funfern-fourth-order-step.md`):
  on the production CPU path the box mode's temporal error at the app's step
  is 2.1e-5 rad against 6.4e-2, so the step is spatial-error limited; every
  composition of the step is 5 to 19 times more accurate at that step, the
  short-wave rows excepted (first order under any integrator, until the
  split below). Two forms: the
  correction in the drift for most generations, in the kicks where a
  stiffness-side field law is present, because each is symplectic only when
  the other side is quadratic (the drift form leaks 38% of a stiffness-side
  Kerr medium's energy by t = 160); in the kicks too, since 2026-11-02,
  beside a restoring law whose stiffness follows `r` (IV-07). Sources need
  a fourth-order kick quadrature; a prescribed node reads its signal
  expanded as the free nodes' field is. Stage B, both CPU paths with tests,
  done the same day.
  Stages C and D, done the same day: the device takes its integrator from the
  CPU state it is compiled from; the drift form is three passes before the
  drift, the kick form two before each kick; every canonical GPU example and
  its modes (130 runs) agree with the fourth-order reference to their gates,
  and fail at 1e-3 to 6e-2 against a leapfrog device. It costs 1.07 to 1.08×
  a step on fixed and driven generations and 1.19× under the kick form. The
  fourth-order step is the production integrator. The short-wave split,
  done the same day before the merge: the viscosity sits outside the core in
  two halves, a forward Euler one before the first kick and a predicted one
  after the second, second order together; the short-wave rows reach order
  two under both integrators (smooth short-wave loss 1.7e-3 to 1.5e-5 at the
  app's step) and the ledger closes as before. On the device it is eight
  passes on short-wave generations, which also run the loss stages now,
  1.16 to 1.23× a step under van der Pol and 1.47 to 1.62× under a short-wave
  loss alone; other generations are unchanged.

- [x] A larger step under the fourth-order integrator, the conservative
  variant, 2026-10-04 (`docs/spikes/funfern-fourth-order-step.md`, "The
  larger step"). `CanonicalIntegrator` carries its ceiling over the leapfrog
  bound (leapfrog 1, fourth order √6/2, where its dispersion turns) and its
  recommended share (0.9 and 1.2); validation, the GPU plan's bound and
  `recommended_time_step` read them. Generations with a field law keep 0.9:
  over a long run at 1.2 they gained energy 10 to 4,000 times as fast as at
  0.9, where linear media and the restoring laws stayed bounded. At 1.2 the
  box mode's temporal phase error is 6.6e-5 rad at t = 10 against a 9e-3
  spatial one, and every composition's error at t = 1 is 1.5 to 3 times
  0.9's, below the leapfrog's at 0.9 everywhere.

- [x] Step throughput, lossless (`docs/spikes/funfern-step-throughput.md`),
  2026-10-04. A dispatch costs 2 to 3 µs, so merging passes buys little;
  the kicks were two thirds of a step. Each time-driven kick now reads every
  sample's drive factor from the secant pass instead of evaluating it at
  every node the sample meets, and the first kick applies the short-wave
  split's first half, so a short-wave-only generation drops the loss stages
  (seven passes, not eight). Bit-identical state on all 14 timing fixtures;
  0.80× a step fixed and driven, 0.90× van der Pol, 0.76× short-wave loss,
  0.92× Kerr, 0.67× short-wave loss with Kerr.
- [x] Interleaved entry tables, 2026-10-04 (same spike doc). Both per-node
  tables, the force entries and the fixed plan's stiffness rows, in slices
  of 32 nodes with entry `k` side by side (`pack_entry_slices`); the fixed
  plan's kick skips its gap-spring walk where there are none. Bit-identical
  on 14 temporal and 14 plain fixtures. 0.70× a step on the plain box,
  0.81 to 0.82× on its walls, gap and forcing, 0.88× fixed-temporal and
  driven, 0.89 to 0.92× short-wave and van der Pol, 0.97 to 0.99× under
  field laws; tables 5.75 to 7.09 MiB on 15,264 dofs.

- [x] The solver's own submission, spike first
  (`docs/spikes/funfern-solver-submission.md`; the TODO in
  `docs/engineering-log.md`). Closed on 2026-10-05, not worth building: the
  queue runs its command buffers in order, so the frame's draws wait
  behind every piece of solver work committed before them whatever the
  submission, 75 fps on a 13.9 ms pass in every placement; a feeder that
  bounds the work ahead of the draws to a chunk reaches the panel's rate
  but trades steps for frames at a worse rate than the controller's one
  pass a frame already gets (controller 120 fps at 757 steps a second
  against 118 fps at 259 for the best feeder). What it leaves is a
  feed-forward step budget from the timer, listed in the log's TODOs. The
  original reasoning follows. Every frame's steps are encoded in the render
  graph before the cameras and go out in the frame's submission, and a frame
  whose pass outruns the interval is late: where the solver fills the frame
  the picture draws at 55–57 fps with 10–20 % wobble
  (`docs/spikes/funfern-drawn-pacing.md`). The solver's and the cameras'
  command buffers are already separate and the drawing reads nothing the
  solver writes, so what ties the present to the pass is the queue's order
  or the drawable's release, not the data, and the question is whether a
  submission of the solver's own, before or after the frame's, frees the
  present from it, on Metal and in Chrome. The spike: (a) the pass on its
  own encoder and submit, placed after the frame's draws and, separately,
  before them, the batch forced past the interval, late frames, fps and
  picture wobble against the pass share on the heavy and the light scene,
  60 s alternating against main at 60 and 120 Hz; (b) the gallery classified
  by pass share and speed reached, each scene run from the autosave in an
  isolated HOME, so the gain has a size; (c) the GPU's idle share a frame
  from the timer's readings, which is what feeding it continuously could
  claim. The architecture only if (a) keeps the frame on time while the pass
  spills: a submission module in the render world owning the pass, the
  handoff, the snapshot and the state readbacks on its own fence, which also
  shortens the picture's lag; `desired_steps` kept as the interface; the
  per-frame step ceiling replaced by a GPU-time budget from the timer, and
  the blame rule with it; one path for native and the browser, since it is
  one submit a frame from the render schedule. Otherwise the TODO closes
  with the numbers.

- [x] Streamlines for the vector overlay. Done 2026-10-05: a Style choice on
  the energy-flow overlay, arrows by default; a cell-centre lattice a third of
  the line spacing from the same sampler, read bilinearly; RK4 both ways,
  Jobard–Lefer placement from the previous frame's seeds, dashes drifting in
  simulated time; the complementary field keeps its arrows. The field lines of
  the oscillating complementary field remain a question for another day. The
  arrows show the energy flow
  and the complementary field at lattice points 28 to 120 px apart;
  streamlines show where the energy goes, through a lens, along a fiber,
  round a resonator, which arrows at that spacing cannot. Built on the
  overlay's own samples, the lattice the GPU already samples and the host
  already filters (AC coupling, low-pass) and exposes: bilinear
  interpolation, RK4 both ways from seeds placed by Jobard–Lefer (evenly
  spaced lines, a separation and a half-separation test), stopped where the
  magnitude falls below the exposure's floor or the lattice ends, drawn as
  polylines whose width or alpha follows the exposure as the arrows' length
  does, direction as drifting dashes, since a line alone has none. A
  presentation key for the overlay's style, arrows or streamlines,
  defaulting to arrows, so no schema break. To settle first: the lattice
  spacing against the lines' smoothness (a finer lattice for lines is one
  cheap extra dispatch); frame-to-frame coherence of the seeding, so lines
  do not jump as the field evolves (reseed from the previous frame's lines
  first); whether the oscillating complementary field gets lines at all, as
  field lines without arrowheads, or energy flow comes first.

- [x] An onboarding scene with an overlaid interactive guide. Done 2026-10-05:
  `guide_scene` (not a gallery entry), nine steps as data in `ui/guide.rs`
  with done tests on the state, spotlights recorded by the bar and the
  panels each frame with a Panels fallback, a `guide-seen` marker beside the
  autosave, re-entry from the Examples window and the scene card. The
  browser at 360-1280 px remains a manual check. A first launch
  opens a random example with its card, and nothing says what to do.
  Instead it opens a guide scene, simple and quick (one source, one
  obstacle, a region to repaint), with a guide laid over the viewport that
  walks through the app in steps, each naming one action and waiting for
  it: pause and resume; drag the source; draw a wall; give a region a
  material; drop a probe and read it; open the gallery. Each step
  spotlights its control, the rest dimmed and the control's rect outlined,
  the rect taken from where the panel drew it that frame so it follows the
  top bar's folds, and advances when the document or the state shows the
  action done, with Next and Skip. Re-entered from the Examples menu and
  the scene card; seen once, kept beside the autosave, not in the scene.
  Checked step by step with the egui input harness
  (`crates/funfern-app/src/ui/test_support.rs`) and in the browser build at
  360–1280 px. To settle first: which scene (a candidate: the obstacle over
  a mirror, trimmed); whether the steps are data the gallery descriptions
  could share; the phone layout, where the panel a step points at may be
  folded away.

## Maintenance

- [x] Phase out the legacy parts, next after the 2026-10-20 review's fixes
  (the user's call, 2026-10-23). The `Scene` model, the
  obstacle-and-internal-boundary scene of the editor before the topology
  editor, is gone: the tests and device examples moved off it, the scene
  adapters and `mesh_scene` went (2026-10-26 to 10-28), and the model with
  `assemble_scene`, its validation and the boundary labels only it used
  (2026-10-29); its local repair, `MeshUpdateJob`, went in area 5 of those
  fixes. The legacy `damping` coefficient went for the named loss channels
  in file version 23 (2026-10-29), which opens a version-22 damping as the
  skin's primary loss channel.
- [x] Retire the scalar stepper's second-order wall, after the review's fixes
  and the legacy phase-out (the user's call, 2026-10-25; reshaped 2026-10-29).
  VER-63 of the 2026-10-20 review asked for that wall's own energy:
  `discrete_energy_with_auxiliary` added `½ψᵀK_auxψ`, an energy times a time.
  The wall was Engquist and Majda's truncation `1 + a²/(2s²)`, whose real
  part is negative at low frequency (docs/spikes/funfern-boundary-auxiliary-spike.md,
  §2), so it had no energy it dissipates. The production wall, that spike's
  passive fraction, dissipates its own, `½zᵀz` beside the bulk's: checked on
  a box and on curved and baffle faces, and `QuadraticWaveState`, which only
  tests and `wave_boundary_reflection` stepped, refuses a second-order wall
  (2026-10-29).
- [x] Refill a repair's band by a free tip as well as a full build meshes it.
  Dragging a welded baffle 0.025 to 0.038 a step, the refill beside its free
  tip reached 4.2° to 8°, against 16° to 22° in the drag's first full build
  (2026-10-23). A full build of each moved scene was as thin, 4.48° at worst:
  the chain cut left the remainder at the tip as one atom, 0.011 beside atoms
  of 0.08, and a slit is cut in after refinement, so nothing graded the
  elements beside it. The cut now takes the fewest runs with the longest
  shortest atom where that gains more than the chord tolerance. Over 160
  moves at 0.01 to 0.05 a step, with one baffle and two, full builds under 5°
  went from 9 to none (6.55° the worst), refills from one at 4.25° to none
  (5.12°), moves carved wider from 8 to none and rebuilt in full from one to
  none. Of the 92 regression and gallery scenes, 7 mesh differently, none
  with a shorter step. The wider carve and MESH-14's floor keep their tests
  on a baffle whose last span is a few thousandths long (2026-10-30).
- [x] Accept a crossing near a hidden sample of both curves. MESH-9 of the
  2026-10-20 review moved a transmitting crossing within the tolerance of one
  curve's hidden sample onto that sample, which took a line swept across a
  circle from 47 refused heights in 1,000 to none. Where a sample of each
  curve lay within the tolerance, the draft was still refused as a near
  contact: 9 of 2,000 positions of one circle across another, against 447
  before (2026-10-23). The crossed curve's sample now merges into the
  junction, and every pair of segments touching either sample recomputes the
  junction from the same crossing, so they agree: a circle dragged across
  another along three lines went from 140 refused positions in 6,000 to 28,
  all where the circles touch inside (2026-10-29).
- [x] Testing campaign, structure first: configuration sweeps at the
  preparation layer, regression scenes that prepare, an audit of what the
  tests feed the solvers and mutations that prove the gate bites, then the
  architecture's own physics (independent b, boundary memory through handoff),
  then cavity modes and planar reflection, each a single three-level test
  with its reference computed offline (or a closed form in the test, rule 7
  as amended on 2026-10-13); the 11 October fixture list follows
  under those rules. Plan: `docs/spikes/funfern-testing-campaign-plan.md`
  (2026-10-12). A0.1, the wall sweep, landed on 2026-10-12
  (`docs/engineering-log.md`): `crates/funfern-app/tests/wall_sweep.rs` over
  the gallery through the app's own path and a core twin over the `Scene`
  path (removed on 2026-10-26 with the `Scene` path itself), with the two
  findings below, both fixed the same day. A0.2, the
  regression scenes that prepare, landed the same day:
  `tests/fixtures/scenes-regressions` with the 12 October autosave first,
  and `tests/regression_scenes.rs` over it, the frozen scenes and the
  gallery at their own edge. A0.3, the audit of what the tests feed the
  solvers, landed the same day: the GPU plan packer, the component-total
  correction and the outgoing boundary's reuse and refusals covered with
  production-shaped twins, the far-field recorder and the probe estimators
  deferred to PH-18. A0.4, the mutations, landed the same day:
  `scripts/mutations.sh` over six deliberate defects under `tests/mutations/`,
  each caught by the test its manifest names, in a nightly job. A0.5 landed
  the same day: the suite hard-links every binary it runs into its log
  directory and checks the linked app for its driver, and the fixture
  wrapper links its binary too. Stage A0 is complete. Stages A1 to A3 and
  milestone B followed (sections 4 to 6i of the plan), PH-19, the
  manufactured solutions, last, on 2026-11-06 after stage C6. Milestone C's P1 invariants were planned on
  2026-10-31 (section 6j): IV-03, mesh renumbering, landed the same day in
  `crates/funfern-app/tests/invariants.rs`, with the point locator's fix it
  found, and IV-02, identifiers, and IV-01, superposition, the same day,
  which completes stage C1. C2, equivalent scenes at three levels, began
  with IV-04, symmetry, and IV-09, equivalent curves, on 2026-10-31, and
  closed with IV-08's static half, a separator within one medium, on
  2026-11-01, which found the editor giving such a separator's new face a
  frame of its own (fixed). Stage C3, the remesh family, began on
  2026-11-01 with IV-10, a neutral remesh, whose CPU half found a remesh
  feeding a curved wall's nodes from its other side and shrinking a
  component's total with its area (both fixed), and its device half, the
  `neutral-remesh` fixture, the same day. IV-11, repeated remeshing,
  followed the same day: it found the complementary transfer magnifying
  the part of `b` that changes from sample to sample, until a field
  remeshed back and forth grew without bound (fixed by an L2 projection).
  IV-12, baffle sides, followed on 2026-11-02: it found a baffle an edit
  moved leaving its jump in the medium where it had stood, and holding none
  itself (fixed: ground the wall swept over extends from its own side), and
  its device half, the `baffle-move` fixture, the same day. IV-08 edited
  mid-run followed the same day, its CPU half. Its study saw the box with
  outgoing walls converge at about first order below the default edge; the
  cause proved the tests' strike, which starts with a share of the pulse at
  the walls, not the walls. IV-08's device half, the `separator-mid-run`
  fixture, followed the same day, which completes stage C3. Stage C4, the
  device, began the same day with IV-05, observers, the `observers`
  fixture, and closed with IV-01 within f32, the `superposition` fixture,
  which completes milestone C's P1 invariants. The P2 invariants were
  planned on 2026-11-02 (section 6k) as stage C5. IV-07, time
  reversibility, landed the same day: it found sine-Gordon and φ⁴ media
  stepped by the fourth-order step's drift form, which reads `V″` at the
  step's start and does not step back (fixed: they take the kick form).
  IV-06, similarity scaling, followed the same day: a scene sooner or
  larger by 4 runs to the original's bits, and no time or length in the
  solver is absolute. Its device half, the `similarity` fixture, followed
  on 2026-11-03: the device is as homogeneous in time, but for f32's
  floor, which a pulse that leaves nodes to the stencil reaches. IV-13,
  split/merge reversal, followed the same day, which completes stage C5: a
  box split and merged back sixteen times keeps its field, and its
  second-order walls gain up to 3.2e-4 of its energy where the split meets
  them (Worth checking sometime). The rest of milestone C was planned on
  2026-11-03 (section 6l). C6, adaptation on the CPU: AMR-01, the adaptive
  loop closed (2026-11-04), AMR-02, the estimator's index under refinement,
  AMR-03, long adaptation, and AMR-04, edits during adaptation (2026-11-05),
  and the `adaptive` and `adaptive-slow` fixtures on the device. C7, the
  runtime on the device: RT-03, late completions (2026-11-06), RT-02,
  batching, and RT-04, event ordering (2026-11-07), RT-05, failure and
  rollback (2026-11-08), and RT-01, seeded actions on the host and on the
  device, the `interleaved` fixture (2026-11-09 and 10). C8, robustness:
  the edge cases on the CPU (2026-11-11) and on the device, the `edges`
  gate, RT-06, the clock's rebases and retimes, and RT-07 with 5.4, the
  `lifecycle` fixture's counts (2026-11-12), and RT-08, preparation
  scheduling (2026-11-13). C9, long runs, closed it (2026-11-14 and 15),
  with the device's force cache rebuilt from the flux. The campaign was audited
  against its definition of done on 2026-11-16 (section 10 of the plan):
  every fixture landed or was changed with a reason, and the follow-ups
  listed there are left, a few checks of the device's convergence in CI,
  three mutations, IV-11's device half and the far field's array among them.
  They landed by 2026-11-18, the array recorded as covered by the double
  slit's far field.
- [x] Spike: recover the transverse field a point probe reads from its
  neighbours' samples, measured before anything is built. The reading is the
  quadratic through its element's own six samples, 0.4% to 1.8% of the
  amplitude off by where the point falls in the element (Worth checking
  sometime). Done on 2026-10-31
  (`docs/spikes/funfern-point-recovery-spike.md`). Nine rules were read
  against exact fields: on uniform, graded and sliver meshes, beside walls,
  slits and material interfaces, through runs of the `observables` channel
  and of travelling packets, and on all 45 gallery scenes. The samples carry
  the error, but it alternates from element to element, so a fit over
  several cancels much of it. Zienkiewicz and Zhu's patch recovery, with a
  second ring where a vertex's patch meets another material, is never worse
  than today. It cuts the worst error by 2.2 to 6 in the bulk, 1.6 to 4.7 at
  interfaces and 1.13 to 4 at walls, where a fit still reaches only one way.
  It reads the fixture's upstream point within 2.6e-3 on five meshes, where
  today's reading is up to 9.0e-3. The rule set before measuring asked for
  halving at walls and interfaces too. That was relaxed to "never worse",
  and the recovery taken.
- [x] Read a point's transverse field by patch recovery, with a second ring
  at material interfaces (`docs/spikes/funfern-point-recovery-spike.md`,
  "For production"). Done on 2026-10-31 for the point probe alone
  (`canonical_recovery`): each point's weights over the samples around it
  are fixed when its stencil is built, the device reads them from a table
  at the point recorder's eighth binding, and the CPU twins read the same.
  The `observables` fixture's points read their transverse field within
  1.9e-3, where they read 9.0e-3, and its three bounds narrow to 4e-3, 2e-3
  and 2e-3. A line probe keeps its element's own six samples: recovered, its
  integrals got worse, a segment's flux on a well resolved packet ten times
  and the energy down the fixture's wall 2.0% high against 1.5% (the spike
  doc's "Line probes"). The vector overlay keeps them too.
- [x] A separated span the mesher samples as one segment, its two sides the
  same pair of trace vertices where transmitting neighbours merge the
  junctions, could not be cut: every face-law case of every crystal rod in
  the nightly wall sweep of 2026-10-12, "separated trace edge has invalid
  adjacency", at every edge. Fixed the same day (`docs/engineering-log.md`):
  such an edge is expanded with two pieces at the least, on the full rebuild
  and the carving path alike, with no authored mesh changed.
- [x] The end-to-end fixture driver (`src/ui/e2e.rs`) lives in the shipped
  binary behind the `e2e` feature, which is why a plain build could replace
  the suite's app under its fixtures on 2026-10-12. Move the fixtures out:
  a second binary that builds the same app with the driver added, for the
  native suite, the lavapipe job and the mutation runner, and a second
  browser bundle for the SwiftShader fixtures; switch every script and job
  to it; then remove the feature from the main binary, once nothing builds
  it. Deprecated from 2026-10-12: the feature stays only until the move is
  complete. Done the same day (`docs/engineering-log.md`): the
  `funfern-fixtures` binary, the device suite, the fixture wrapper, the
  lavapipe and mutation jobs on it, then the browser bundles from the page
  `scripts/fixtures-page.sh` writes, and the feature removed once nothing
  built it.
- [x] No fixture or device example hands off a generation with a driven
  wall: a prescribed Dirichlet or Neumann node's carried phase across a
  handoff can be zeroed in the runtime transfer shader and nothing fails,
  found by the A0.4 mutations on 2026-10-12. The `handoff` fixture's cavity
  has a pulse and no prescribed node; the handoff examples drive a point
  source, which the forcing carries by another path. Closed on 2026-10-13
  (`docs/engineering-log.md`): the five `handoff-memory` fixtures drive the
  cavity's top side, and the mutation `drive-phase-reset-on-handoff` proves
  `handoff-memory-running` fails on the zeroed delta. The delta shifts only
  what the new generation starts, a drive switched on or a pulse, and only
  by the time the device ran on during the candidate's preparation; a held
  run has none of it, and a carried drive takes its phase from the old
  generation's clock, which the four held fixtures read.
- [x] The remesh's carry of the wall's memory raises its stored energy by a
  fifth: `handoff-memory-remesh` hands the cavity's field from the 0.07 mesh
  to the 0.06 one with the wall holding 8.7e-5 of energy, and the physical
  carry, pole currents interpolated onto the finer trace and projected onto
  its basis, holds 1.05e-4 afterwards, 2.3e-2 of the memory outside the new
  basis, which the device's normalized matrix reproduces to 6e-7. Found on
  2026-10-13 by PH-10. Fixed the same day (`docs/engineering-log.md`): the
  carried pole currents were nodal values holding the square root of each
  node's length; they are now the flux each pole puts through the wall per
  unit length, the remesh moves the energy by -2.4e-3 with 4.8e-4 outside
  the basis, the edit's +0.22 goes with it, and the fixtures hold the
  energy's change to 1e-2.
- [x] `aligned_indicator_auxiliary` in `ui.rs` aligns the display's
  auxiliary lane for the AMR indicator with `snapshot_current +
  snapshot_current` where a trapezoid would take the previous snapshot,
  and the lane it aligns is a zero vector, resized and never written. What
  it produces reaches the indicator's scalar snapshot, whose boundary term
  reads it only for a second-order record, which the canonical estimator
  skips: dormant since the scalar solver retired. Found by the A0.3 audit
  on 2026-10-12. Remove the lane, the alignment and the scalar snapshot's
  auxiliary with them, and test the snapshot builder on a prepared scene
  once it builds only what the estimator reads. Done on 2026-10-13
  (`docs/engineering-log.md`): the lane, the alignment and the field are
  gone, with two more lanes of the kind, `snapshot_previous` and
  `snapshot_velocity`, cleared and never written; the builder is
  `indicator_snapshots` in `ui/amr.rs`, tested on the default scene and on
  a pumped one.
- [x] Configurations the editor accepts and the mesher cannot build, found by
  the wall sweep on 2026-10-12 and listed in its `KNOWN` table until fixed.
  Fixed the same day (`docs/engineering-log.md`): a span the face walks
  twice leaves the polygon whichever way it transmits, as the carving path
  had done since 2026-09-16, and the table is gone. As found:
  a span of the acoustic whispering gallery made transmitting (spans 2, 4, 5
  and 7, at every edge: "ear clipping stalled", "could not recover an
  internal-boundary segment", "edge has invalid triangle adjacency"); span
  12 of the bent fiber made separated under any law, and its spans 9 and 11
  made separated together where each alone is fine (every edge: "ear
  clipping stalled", "face cycle is incomplete"); spans 4 and 7 of the
  Fresnel zone plate made
  transmitting at the Coarse preset ("face cycle is incomplete"); and at the
  slider's coarsest reach, 0.2, the double slit's back wall made transmitting
  ("zero-area triangle"), the Talbot grating's bars and two more zone-plate
  spans. Every one is a change of a span between transmitting and separated,
  so the topology plan's face cycles under that change are the first place
  to look.
- [x] Two Dirichlet traces meeting at a trace vertex with different signals
  were refused by the assembly, "Dirichlet conditions disagree at a shared
  boundary node", after validation had accepted the document: a driven
  Dirichlet face beside a pinned one, or beside an electric wall in TM,
  reached the user as a diagnostics error rather than a refusal at
  acceptance, where the corner rule for the outer sides already lived. Found
  by the wall sweep and fixed on 2026-10-12 (`docs/engineering-log.md`):
  `TopologyScene::validate_dirichlet_traces` walks the plan as the assembly
  does and refuses at acceptance; the assembly's rule stays as the backstop.
- [x] A self-oscillating gain lased on the mesh's shortest waves, at a
  van der Pol region's rim. Fixed on 2026-09-25 by a short-wave viscosity
  on the self-oscillating elements (`docs/spikes/funfern-gate-o.md`, "The
  short-wave limit").

- [x] Mixing scenes filled with mesh-sized excitations: the parametric fiber
  amplifier, the Kerr slab and the travelling modulation. Measured on
  2026-09-27 up the sum-frequency ladder at edges 0.08, 0.04 and 0.02. The
  dispersionless fiber was ill-posed. Its pump phase-matched the whole
  ladder, and the rungs grew and the gain fell with each refinement. It is
  now slightly dispersive, by a Klein-Gordon cutoff, which ends the ladder
  and holds the gain across meshes (`docs/spikes/funfern-gallery-plan.md`,
  item 11). The Kerr slab's speckle was resolution: at edge 0.04 its
  harmonics are clean, and the size rule now resolves the odd harmonics a
  field law makes where its field is strong. The travelling modulation's
  ladder is bounded, each
  rung about half the last. The grid filter could not touch any of it, and
  a loss that rises with frequency cost the resolved signal too much. That
  loss is filed under "Later experiments".

- [x] Element-scale modes faded slowly, on linear media as well as Kerr
  ones. Fixed on 2026-09-28. The grid filter scaled itself by one bound for
  the whole mesh, set by its stiffest rows: the elements adaptation refined
  most, or a fast medium beside a slow one. Everywhere else it was 16 to 256
  times weaker, and the speckle there took 9-93 s to fade. Each node now
  carries its own reach (`grid_filter_reach`), which a Schur-test bound keeps
  a contraction up to twice the strength, compiled over a driven or
  field-dependent generation's whole trajectory. At the calibrated
  `CANONICAL_GRID_FILTER_STRENGTH` of one, the band fades in 0.1-2.4 s and a
  wave at the twelve nodes per wavelength adaptation asks for keeps 97-98%
  of its energy over 32 s. `grid_filter_calibration` measures both.

- [x] A scene change stops the old field at once. Fixed on 2026-09-26.
  New, a load, an example, a link, and Undo or Redo across any of them go
  through `scene_replaced`, which drops the outgoing generation at the next
  runtime update rather than pausing it: `CanonicalGpuRequest::clear` on the
  device, `WaveGpuRequest::clear_recorders`, and on the host
  `TopologyRuntime::clear_active` with the clock, serials, probe traces,
  exposures and adaptation back at their launch values. The state is the
  one launch already has, a document with nothing active, so nothing paints,
  steps or samples, and the new scene's first preparation is a fresh full
  build. The gap shows the new geometry over a cleared field, with the
  status line shimmering. Live edits keep the handoff. History steps record
  whether they replaced the scene, so undoing an opened example no longer
  carries its field onto the previous scene's mesh. A mid-run check with
  scene switches found `clear` leaving the old step backlog outstanding,
  which held the next upload forever; it now owes no steps.

- [x] Outgoing walls made a fine mesh slow to prepare. Fixed on 2026-09-28.
  The outgoing trace's eigensystem was a dense cyclic Jacobi, and on the
  empty 2 × 2 domain with second-order walls it took 30.7 s of a 33 s
  preparation at 1,042 trace nodes (edge 0.02), where reflecting walls take
  0.25 s. `SymmetricEigenJob` is now Householder tridiagonalization and
  implicit QL, EISPACK's `tred2` and `tql2`, in units of at most 8,192 inner
  iterations. That preparation takes 3.4 s, the eigensolve 1.2 s of it, with
  eigen residuals of 1.7e-14 of the matrix where the Jacobi left 3.9e-11.
  Whether this was the 25.7 s "constitutive compile" of 2026-09-26 is not
  checked.

- [x] The outgoing trace's eigensolve was still cubic in the trace, 1.0 s of
  a 1.13 s compile at 1,062 trace nodes (edge 0.02), all of it the dense
  eigenvector work. Done on 2026-10-12 (`docs/engineering-log.md`): the
  operator has at most five nonzeros a row, so `trace_eigen::BandedEigenJob`
  orders each connected piece by reverse Cuthill-McKee (a four-walled trace
  is one cycle of bandwidth 4), reduces the band to a tridiagonal by Givens
  rotations, takes the eigenvalues by scalar QL and each eigenvector by
  inverse iteration on the band, LAPACK's `dstein` rules with a window in
  place of its chained groups. The solve takes 137 ms at 1,062 nodes and 8
  at 276, the compile 242 and 16 ms where it took 1,134 and 25; residuals
  3e-15 of the matrix and orthogonality 4e-15 where the dense solve gave
  1.7e-14 and 1e-13, checked against it as the oracle under test. Left: the
  banded LU and its two substitutions are about three quarters of the solve;
  a cycle ordered along itself with its wrap as a border would halve the
  bandwidth, and a second preparation thread would halve the wall time again.
  The first scene with two pieces an element apart, the U's one-sided arms
  beside the line between them, failed to load the same day: the mesh
  pattern holds zeros between pieces, and one written at the other piece's
  position erased an arm's diagonal. Entries between pieces are skipped, a
  nonzero outside a band is refused in every build, and the oracle test
  hands the solve the signature's entries, zeros included, with that scene
  among them.

- [x] Adaptation keeps running while the simulation is paused. Reported by
  the user on 2026-10-03, not yet reproduced. `refresh_amr`
  (`crates/funfern-app/src/ui/amr.rs`) stops for adaptation being off, a
  background failure, a mesh changed under a job and an edit in progress,
  but not for the pause, so it presumably keeps estimating and adapting a
  field that is not moving. Reproduce against the autosave first, then decide
  what a pause holds: estimates, an adaptation in flight, or both. Fixed on
  2026-10-03 (`docs/engineering-log.md`): a pause holds both, and a mesh is
  estimated only once it has stepped since its handoff.

- [x] A travelling drive's pattern floor binds the whole domain. Found on
  2026-10-03 from the user's report on the parametric fiber (error 2%
  against a 12% target, refining on). `CanonicalTemporalResolution::of_materials`
  takes the shortest pattern over every material and the estimator applies
  it to every element, so the vacuum is held to the fiber's 0.029 edge: on
  the user's autosave at edge 0.08 all 2,861 elements were limit-bound, 2,448
  of them outside the fiber, where the 2.5 Hz wave asks for 0.067. The
  limit rule refines whatever the error reads. The fix is a per-element
  floor from the element's own material, as the harmonic frequency already
  is, and an AMR status that names the size rule when it is what refines.
  Fixed on 2026-10-03 (`docs/engineering-log.md`): the estimator takes a
  pattern per material (`with_coefficient_patterns`), and the estimate line
  adds "refining to resolve wavelengths" when the size rule refines.

- [x] A refinement the size rule asks for applies the error targets too.
  Found on 2026-10-03 on the parametric fiber: 18,968 triangles by 53 s at
  2-3% of a 12% target, then coarsening back. The adaptation took the
  estimate's full field, the smaller of the limit and the error target per
  element. Fixed on 2026-10-03 (`docs/engineering-log.md`): the estimator
  returns the limits' graded field beside it, and a size-rule refinement
  applies that; the fiber settles at 7,348 triangles within 5 s.

- [x] The simulation panel jumps under the pointer. Reported on 2026-10-03:
  the speed note and the note on a forcing under the floor come and go and
  move every control below them. Fixed on 2026-10-03
  (`docs/engineering-log.md`): the speed row is always there and takes a
  clear recovery to stop reading short, the forcing note and the estimate
  line read the last estimate's report across handoffs, and the adaptation
  status and estimate hold one row each.

- [x] Coarsen decisions that change nothing. Found on 2026-10-03: the
  settled parametric fiber decides Coarsen on every estimate, about 520
  candidates, and the transactions it starts collapse nothing. Closed on
  2026-10-03 as correct, no change (`docs/engineering-log.md`): every
  collapse is refused for leaving an edge past its target, which only the
  transaction can judge, and the transaction is the cheapest exact check,
  50 ms on the worker every 2 s with no mesh revision or handoff.

- Test a larger wasm memory cap on iOS Safari before shipping one. The
  threaded web build caps its shared memory at 1 GiB (`--max-memory` in
  `scripts/trunk`). After the memory fixes of 2026-09-28, Parametric pump at
  a 0.3% target still peaks at 1005–1019 MiB at 128–137k DOFs, so that mesh
  runs out of memory in the browser; a 2 GiB scratch build ran it on desktop
  Chrome. A browser reserves a shared memory's maximum up front, which is
  where mobile Safari is the risk, so the check is an iPhone through a
  tunnel, as for the iOS start-up fix of 2026-09-27.

- [x] Enable fat LTO and `codegen-units = 1` for the native release build, as
  the browser bundle has had through `scripts/trunk` since that took 822 KB
  off its gzipped size. Measured on 2026-10-11 (`docs/engineering-log.md`)
  and left off: the clean app build takes 449 s against 150, the release
  test build that the gate and the device suite link 1025 s against 124, for
  30% off a binary nobody downloads, 7 to 9% off the driven temporal step
  and parity elsewhere; `cargo test --release` builds under the release
  profile, so the setting would reach them. The mesher read 1.75 times
  slower under it until the one inlining decision behind that was found and
  settled with a hint, which the browser bundle gains too. Fat LTO stays
  with the web bundle, where it buys size.

- [x] Refinement located each insertion by scanning every live triangle
  (`containing_triangle` in `crates/funfern-core/src/mesh.rs`), up to three
  times an insertion, and its coincidence check scanned the vertices once
  more, so meshing was quadratic: the scan was 42% of a `mesh_timing` run's
  samples. Done on 2026-10-11 (`docs/engineering-log.md`): each candidate is
  located once by a walk from the element being refined, the scan kept as
  the walk's fallback and, under test, its oracle on every meshing test, and
  the coincidence check goes through the vertex grid, now kept current by
  `add_vertex` and rebuilt when outgrown. The mesh is unchanged; a full mesh
  at h = 0.02 takes 0.64 s instead of 2.28 on one obstacle and 2.12 instead
  of 3.58 on 32, and the walk never fell back. Left, from the profile after:
  `region_at`'s polygon test (15%), its outlines' edges binned by height on
  2026-12-13, and the encroachment search over every boundary edge (18%).

- [x] Narrow what each `ui` submodule touches. `crates/funfern-app/src/ui.rs` was
  2,823 lines over 41 submodules on 2026-11-29, with every test beside the code
  it exercises, but the split relocated the coupling rather than reducing it:
  `Playground` in `ui/state.rs` carried 201 fields and 314 methods, nearly
  every one taking `&mut self` over all of them. Counted that day, about 50 of
  the methods touch one group of fields alone, logging and the status line
  aside; the per-frame ones touch 5 to 15 groups and stay on `Playground`. So
  the fields go into groups, each with its own `Default` and its own resets, in
  six commits, and only a method that touches its group alone moves onto it.
  Done on 2026-11-29 and 30 (`docs/engineering-log.md`): 46 fields, 19 of
  them groups, each in its own module or beside its functions: the view
  (`ViewCamera`, `VectorOverlayView`, `FieldDisplay`), the probes
  (`ProbeRecorders`, `ProbePanel`), `Adaptation`, `Capture`, `Files`,
  `Pacing`, `EventLog`, `DeviceStatus`, `HandoffTimeline`, `EditTools`,
  `RegionPanel`, `Gallery`, `PulseTool`, `MaterialOverlayView`,
  `EnergyReadout` and the tests' `TestHooks`. 34 of `Playground`'s methods
  moved onto them, and 9 more were carved out of its resets, the handoff's
  record and the frame systems. What is left on `Playground` is the editor,
  runtime, coordinator and workers, the selection and the inspector, the
  run's clock and controls, and the status line. Two smaller follow-ups
  belong with it:
  `crates/funfern-app/src/topology_editor.rs` is 12,365 lines, 5,700 of them
  code, most in one 3,000-line `impl` over 16 fields, so its treatment is a
  split by operation rather than by field; and the carving pass marked every
  moved method `pub(super)`, 457 of them, without working out which are
  actually called from outside their module, so a visibility pass (make
  private, compile, promote only what fails) is cheap once the boundaries stop
  moving. The visibility pass is done (2026-11-30): of the 540 functions,
  methods and constants under `ui/` marked `pub(super)`, 139 are private,
  the compiler finding the 401 another module reaches on all three builds.
  The split of `topology_editor.rs` is done too (2026-12-02, two commits):
  a module root of 1,104 lines keeps the public types, the struct, the
  transaction and history core and their tests, and eleven submodules by
  operation hold the rest with their own tests: `scene`, `probes`,
  `controls`, `spans`, `transforms`, `drawing`, `attachments`, `welds`,
  `merges`, `faces` and `removal`, the largest `removal` at 2,325 lines with
  27 tests.

- [x] Factor the built-in example scenes out of
  `crates/funfern-app/src/topology_examples.rs` into `examples/`. The gallery
  scenes are compiled in while `examples/` carries one standalone file, so the
  two can disagree with nothing to catch it. Done on 2026-10-03: `examples/`
  holds all 45 scenes, one file each named after its scene, and
  `crates/funfern-app/tests/examples.rs` fails on a file that differs by a byte
  from its scene's `save`, a scene without a file or a file without a scene.
  The builders stay the source, since the claim tests build variants of them;
  `FUNFERN_BLESS_EXAMPLES=1` regenerates the files.

- [x] Decide what `experiments/material-laws-spike/` is for. It is 500 KB committed,
  160 KB of it results JSON, referenced from the spike reports in `docs/spikes/`.
  Keeping it as the record behind those reports is a fine answer; drifting into
  it is not. Kept on 2026-12-02 as that record: the spikes it holds are
  concluded and their reports cite it. It holds four spikes' harnesses and
  results, not the material laws' alone: those, the boundary auxiliary and
  boundary scattering spikes', and since 2026-10-10 the outgoing-wall step
  spike's, each named by its report. The name stays, since seven documents in
  `docs/spikes/` link to it.

- [x] An energy-minimizing (root-node) hierarchy for the flux cleanup's
  solve on rotated anisotropic media, next after the preparation's clock
  readings and region index (the user's call, 2026-12-13). First the cleanup
  study's matrices, 22,134 nodes at axis ratios 1, 2.4, 64 and 1e4 turned
  0.5 rad, through PyAMG's smoothed-aggregation and root-node solvers in a
  scratch environment: unless root-node beats smoothed aggregation several
  times on these quadratic elements, it is not built. Built, it is about the
  size of the smoothed-aggregation commit (d7bfc25), with an estimated three
  to six times its setup, so it joins only for every medium mostly better or
  by an automatic switch on the media's axis ratio. Worth checking sometime
  holds the cheap remedies already tried. Checked on 2026-12-13
  (`docs/engineering-log.md`, `experiments/flux-multigrid/`) and not built,
  the user's call: PyAMG's root-node solver, with the evolution measure and
  its prolongation energy-minimized at degree 3, cut the work 2.8 to 3.7
  times at axis ratios 64 and 1e4 on 22,134 and 85,826 nodes, for five to
  twelve times the setup, and left 3,853 iterations at 1e4 on 85,826; on
  the isotropic medium and at the gallery's 2.4 its setup outweighed what
  it saved.

## Worth checking sometime

Known inaccuracies judged not worth fixing now. Nothing on screen shows them,
but each is a real departure from the reference, worth a look when its area
is next touched.

- The `device-loss` fixture hung once to its 300 s timeout, on 2026-10-12
  in a run started beside a plain rebuild of the app, after it had opened its window and found the device; it passed in
  2 s when rerun alone and in every suite of the day. One occurrence; worth a
  look if it recurs.
- The browser's SwiftShader pages wait about six and a half minutes for
  their first frame: every page compiles the app's 91 compute pipelines at
  load, 391 s on CI's software adapter against 10.7 s on the M1 Max's GPU,
  and Chrome's disk cache does not keep SwiftShader's compiles, even in a
  persistent profile. `kick_first` and `kick_second` take 205 s of it: with
  the nonlinear Newton path compiled out a kick takes 5.6 s, and the same
  code as three pipelines (the plain kick, the nonlinear and the
  trapezoid-nonlinear paths) 48 s against the one's 104 (2026-11-25). Each
  kick split into a dispatch over every node and one over the nonlinear
  nodes would save about 110 s a page, all still compiled at load;
  compiling the nonlinear kick only when a nonlinear medium first appears
  was declined, since it moves the wait into a run. CI time only. The
  lavapipe half of this (the field paint's first paint waiting 20 s behind
  the pipelines on Bevy's one async compute thread) was fixed by giving that
  pool four threads.
- `canonical_gpu_cavity_modes --physics te` hung to the suite's limit in all
  three device suite runs between 18:27 and 19:35 local on 2026-11-01, just
  after opening its window, and in no run since. It passed at every commit
  back to the last suite it passed in, in the suite on the same tree that
  evening, and with its window hidden; the display was on throughout. The
  suite now samples a run's stacks before stopping it at the limit, into
  `<log>.stacks.txt`: read them when it recurs.
- The `canonical_gpu_temporal_amr` example's transfer-alone diagnostic reads
  its complementary error as 0 on some runs and 4.8e-8 on others of the same
  build, with every other readout identical (2026-10-12, three device-suite
  runs): which readback frame the comparison catches, presumably. Harmless,
  within its bound, and the only line of the suite that moves between runs.
- The device accumulates the integrated field `r` in f32, and a handoff that
  rebuilds `b` about the new `r` carries that rounding amplified through the
  gradient: 5.4e-5 in `canonical_gpu_oscillator_handoff`'s opened mode
  against 3e-5, with the check there relaxed to 1e-4 for rebuilt handoffs.
- A step that alternates between two values every few steps pumps the
  grid-scale modes parametrically: on the box mode at the app's mesh, the
  step switched between 0.9 and 0.675 of the bound every 4 steps grows the
  leapfrog's energy 1e9 times by t = 10 (the fourth-order step's about 4
  times). Every 25 steps nothing shows by t = 10, but by t = 40 the
  leapfrog's energy has grown 2.1e4 times, the fourth-order step's by
  4.6e-4 of it at 0.9 and by 0.51 of it at the app's 1.2 (alternating with
  0.9). The app's pacing changes the
  step only when a new generation's stiffest row moves it, so nothing on
  screen should reach this; worth a look if a drag ever re-steps quickly
  (`docs/spikes/funfern-fourth-order-step.md`, "Handoffs").
- The fixed estimator's outgoing-trace defect does not take out the primary
  loss the step applies at trace nodes, a defect of order `γh` in the trace
  flux. Measured on a static box behind second-order walls with a primary loss
  of 1/s and 3/s, the term reads about 1000 times its lossless value and stops
  converging, but stays 10 to 11 orders below the estimate, which is the same
  to four digits either way. The driven estimate's trace defect has the same
  omission.
- `RateLaw::VanDerPol`'s `amplitude_bound`, "the largest `|u|` it is meant
  to see", is checked positive when authored and enforced nowhere: neither the
  CPU step nor the device refuses a field past it, as both refuse one past a
  field law's or φ⁴'s bound. The van der Pol map is solved in closed form, so
  a field past it still steps correctly and the bound is advisory in effect
  (the law editor authors 1e3). Worth deciding whether it should refuse or
  say it is advisory (found by PH-16 on 2026-10-18).
- The transverse field a probe reconstructs on a first-order outgoing wall's
  elements is off by a share that falls as the square of the edge: on the
  `observables` channel at edge 0.07, for a 2 Hz plane wave leaving through
  the wall, 1.5% high at the wall and 0.7% low half an element in, against
  0.07% across the channel, while the field reads exact. A segment down the
  wall reads the power leaving 1.5% high, which the wall's ledger books to
  1.8e-4. The fixture's CPU test holds it within 3% (found by PH-18 on
  2026-10-18).
- The transverse field a line probe reads at each of its points, the
  quadratic through its element's six samples, is 0.4% to 1.8% of the
  amplitude off by where the point falls in the element. It is worst near an
  edge, where the quadratic is extrapolated: the samples sit at least 0.09 in
  from every edge in barycentric terms. A point probe recovers its field from
  the samples around it instead. A line integrates its points, and the own
  fit's errors alternate and cancel along it, where the recovered field's
  smaller, smooth error adds up: recovered, a segment's flux on a well
  resolved packet read ten times further off, and the energy down the
  `observables` channel's wall 2.0% high against 1.5%
  (`docs/spikes/funfern-point-recovery-spike.md`, "Line probes",
  2026-10-31). A recovery that keeps each element's own mean was not tried.
- Late in an epoch the device's local time is one f32 under 16 s, at most
  9.5e-7 s apart, and the drives' phases carry up to 3e-4 rad from it at
  50 Hz: C8.3's clock cases read up to 3.2e-5 off the f64 reference late in
  an epoch (a 50 Hz source at 0.0025 s), where early they read 9e-7. Until
  C8.3 an epoch ran to 256 s, 1.5e-5 s apart, and `far-field-late` read
  1.25e-4 (found by PH-18 on 2026-10-18). On an integrated source it is a
  mean-rate bias as well: the carrier's phase in the rate rounds against the
  grid of the local time's magnitude, a steady offset for the epoch. On
  epochs of 256 s a uniformly driven box's total flux read 2.8e-3 of its
  swing off after 127 s inside one epoch (`canonical_gpu_integrated_rebase`
  with its start moved to the epoch's start), where 8 s after a rebase it
  read 2.4e-5. Each rebase draws the bias afresh, so the total walks rather
  than drifts (found with GPU-6 on 2026-10-22). A live source patch anchors the new drive on the old one
  evaluated at the running time, so that instant's bias stays in the new
  drive's mean rate for good, an offset of the same size each edit; forming
  both from their reduced phases, as `carried_rate_anchor` does at a rebase
  and a handoff, would keep it out.
- `CanonicalForcing::handed_on`, the reference's statement of how the device
  runs a generation's drives from a handoff, does not model a harmonic source
  or flux carried across a handoff with new parameters. The device's
  `replace_drive` keeps the drive's rate and carrier continuous; `handed_on`
  refuses the case rather than run it from the authored anchor. No fixture
  edits a harmonic drive through a handoff, so nothing holds the device's rule
  there (found while fixing GPU-2 of the 2026-10-20 review).
- The timing fixture's reference ledger leaves more on the topology
  mesh than it did on the legacy scene's (2026-10-26, legacy phase-out 6).
  With a step 1.46 times longer, the trapezoid remainder went from 7.7e-4
  to 1.9e-3 of the energy over 144 steps, about as dt² grows, and the bulk
  with no walls from 4.9e-7 to 3.2e-6, about as dt⁵ does. The half kicks, which
  docs/checks.md had called roundoff, went from 1.8e-7 to 1.3e-5: seventy
  times, which no power of the step explains. The device matches the
  reference in every run. Worth a look beside VER-63's wall energy.
- The throughput figures docs/checks.md gives for
  `canonical_gpu_temporal_timing` (517 and 1045 us/step) were measured on
  the legacy scene's mesh, 15264 DOFs; the topology mesh has 14984 and a
  332-node trace. Re-time them on a quiet host at 20,000 steps.
- A span much shorter than the elements beside it at a baffle's free tip
  meshes slivers, in a full build as in a repair: a slit is cut in after
  refinement, so nothing grades the elements beside it. On a 0.18 mesh, a
  welded baffle whose last span is 0.012 long meshes at 4.2° to 5.3°, and
  one 0.006 long at 2.1° to 2.7° (the carve tests' `short_tip_geometry`).
  Since the chain cut stopped leaving a short atom at a tip, only authored
  geometry makes such a span (2026-10-30); grading it would take refinement
  after the slit is cut in.
- A box split and merged back again and again gains energy at its
  second-order outgoing walls where the split meets them. Sixteen cycles of
  a wall-to-wall separator drawn and deleted at the default edge end 3.2e-4
  above the run left unedited (TM), growing with the cycles; at half the
  edge the gain falls with them, and reflecting or first-order walls show
  none. Each deletion, which takes the separator's junctions out of the top
  and bottom sides' traces, raises the energy the walls' memory holds by up
  to 2.5e-4 of it, a third of the gain; the rest comes in the steps after
  and is not pinned down. The memory crosses a handoff by interpolating the
  walls' pole currents with the bulk transfer's quadratic weights, as `b`
  crossed before IV-11's projection; a projection along the trace is the
  candidate. IV-13 holds the energy within 4e-4 (found by IV-13 on
  2026-11-03).
- A coarsening of a dormant field can raise its energy: in AMR-01's study
  of 2026-11-05 the rings' dormant coarsenings added up to 131% and 144% of
  what was left, at 3e-5 to 8e-5 of their peaks, and the slow packet's 42%,
  where every handoff while the field held 1% of its peak took energy away
  or kept it to 3e-13. Not the total correction, which a dormant
  adaptation's handoff no longer makes (it had a coarsening refused past its
  limit): the quarter-speed ring's 131% is the same without it. Presumably
  the primary field's carry, which interpolates nodal values where the flux
  is projected, sampling a grid-scale leftover at coarser nodes. At that
  level nothing shows it and dormancy has stopped the estimate reading it,
  but a gain can lift the field back over the dormant floor for a while, or
  gather enough that the reach restores an element (2026-11-04, 2026-11-05).
  Just above the floor too: the `adaptive-slow` fixture's coarsenings while
  the ring held 1 to 2% of its peak gained 3e-7 to 3.3e-6 of its energy in 6
  runs of 21 on lavapipe, past AMR-01's 1e-6; the fixture allows 1e-5
  (2026-11-09).
- The reach holds an element by its own average density, against 1% of the
  experiment's peak spread over the box, while AMR-01 and the device fixtures
  read where the field is at lattice points. At the floor the two part: with
  the reach restoring however few elements, a drained leftover still read
  1.00 to 1.03 of the floor on elements 1.25 to 1.42 authored edges, near the
  box's corners, in 3 `adaptive-slow` runs of 10. The fixture counts the
  field on such an element from twice the floor (2026-11-09).
- Adaptation estimates no sooner than 0.75 s of wall time after the last, so
  a device that runs under the speed ceiling estimates more often per
  simulated second and refines further for the same field. The 0.04 ring at
  full speed, as `adaptive` clicks it, peaks at 13,300 to 14,330 triangles
  on lavapipe, at about an eighth of the ceiling and estimating every 0.25
  to 0.5 s of simulated time, and at 5,809 on Metal, estimating every 0.75;
  the slow device then steps the finer mesh slower still. A floor in
  simulated time under the wall-clock gap would make the two adapt alike,
  later in wall time on the slow one (2026-11-09).
- The cleanup's solve for a handoff's stationary flux is preconditioned by
  a smoothed-aggregation V-cycle, which lumps nodes by the strength of
  their couplings and so misreads a medium rotated off the mesh's lines: on
  the box at axis ratio 1e4 turned 0.5 rad it takes about a third of the
  node count, 6,919 iterations and 12.9 s on 22,134 nodes, where an
  isotropic medium takes 20 at any size (2026-12-12; Jacobi's diagonal took
  2.73 to 3.30 times the node count, 12 minutes on the worker at 87,451
  nodes, C8.1, 2026-11-10). It is allowed four times. On 2026-12-13 at
  22,134 nodes the cheap remedies cut the count 1.6 times at most, each at a
  cost elsewhere: two sweeps a level, 4,787 at 1e4 but no faster; an
  evolution measure of strength (Olson, Schroder and Tuminaro, 2010), 564 at
  64 at its best filter and 7,765 at 1e4, 31 on the isotropic medium; the
  prolongation smoothed by the matrix with its weak couplings lumped, 513 at
  64; a strength threshold of 0.15, 329 and 4,170, but 111 on the isotropic
  medium. On 85,826 nodes the solve took 554 iterations at 64 and 15,815,
  119 s, at 1e4. PyAMG's root-node solver cut the work 2.8 to 3.7 times at
  64 and 1e4, for five to twelve times the setup, and left 3,853 iterations
  at 1e4 on 85,826 nodes: not built (2026-12-13, `experiments/flux-multigrid/`).
- A plan whose widest pass needs more than the 65,535 workgroups a
  dimension holds is refused: the scratch clear's, about 15 words a node,
  passes it near 0.96M nodes. An 8 × 8 domain at the Fine edge reaches
  63,804 and an 11 × 11 one 120,437, prepared in 10 s. Splitting the step's
  passes over two dimensions would lift it, if a refused scene of that size
  turns up (C8.2, 2026-11-12).
- The device holds a harmonic's angular frequency as an f32, up to 6e-8 of
  itself off, and its rebase adds the frequency times the epoch's time to
  the phase in f32, rounding once an epoch. Against the absolute clock a
  50 Hz source's phase walks 0.15 to 0.23 rad over 7 hours, emulated at
  1/120 s and 0.0025 s (0.78 rad on the epochs of 256 s before C8.3), the
  same for every source of that frequency, so nothing on screen shows it. A
  phase advance per epoch formed on the host in f64 and stored beside each
  harmonic record would hold 7 hours within 2.4e-4 rad, for a record word,
  a runtime slot's layout, and the patch and handoff paths that fill it
  (C8.3, 2026-11-12).
- `reduced_phase`, which the rebase takes the carriers' phases through,
  reduces once: past an argument of 1e6 it leaves [-π, π], though it stays
  the phase, 6e-5 rad off by 1e9. Inside an epoch of 16 s a carrier gets
  there only above about 10 kHz, which aliases at the app's steps; a second
  pass, as the sine has, would cost little (C8.2 and C8.3, 2026-11-12).
- A pulse's carrier counts from the pulse's centre and holds no phase past an
  argument of 1e7, 1.6 s from it at 1 MHz; below the step's Nyquist
  frequency, only pulses longer than about 26,000 s get there (C8.2 and
  C8.3, 2026-11-12).
- The CPU reference's temporal clock adds its step each step: 7e-8 s off
  after 2,000 steps from 1e6 s (C8.1), 6e-15 s after C8.3's 300 from zero.
  Counting the origin plus the steps times the step would make it exact
  (C8.3, 2026-11-12).
- Without workers, as the static-host page runs when its worker pool cannot
  start, the cooperative runner meets no unit past its 4 ms that we know of
  at 87,000 nodes on the M1 Max at a quiet load, since 2026-12-06. The
  longest left are the outgoing boundary's modes, 190 units at 88,000 nodes
  of 3.1 to 3.8 ms each, and the last over 4, a long separated curve's
  recovery (5.0 to 5.7 ms for the double slit's 137 samples), now takes 32
  samples a step, as the outgoing-history transfer's check (5.2 to 7.5)
  now sums its dampings a mode a step. At a load of 25 to 50 units read up
  to twice as long (C8.5, 2026-11-13; 2026-12-05; 2026-12-06; 2026-12-12).
- And a preparation there gets 4 ms of each frame, the stationary flux's
  solve 2, or half the frames' wait for the GPU where that is more (up to
  50 ms, 2026-11-15; the shorter of two frames' waits, up to 500 ms,
  2026-11-27): on a software adapter's slow frames that lends them many
  times their floors, but at 60 frames a second about the floors. Natively
  on the M1 Max at 88,000 nodes, the double slit's large remesh and density
  edit show their new mesh after 296 and 197 frames of preparation, pack
  and upload, against 169 and 92 with the workers, and come to rest 90 to
  194 frames later over two runs, the handoff's stationary flux solved 2 ms
  a frame under the new mesh running: 4.1 to 4.7 and 3.8 s, against 1.7 to
  2.3 with the workers (2026-12-12, where the composition of the
  outgoing-history bases had made the edit's preparation 630 frames,
  Jacobi's preconditioning the flux's solve about 1,200 and the trace
  system's inverse the pack 132 and 171, 22.7 and 22.8 s to rest). The
  preparation, 226 and 121 frames, is now the longest wait; a budget that
  grows while the frames stay short would trade smoothness for it (C8.5,
  2026-11-13). In Chrome on the same machine it took 293 and 185 frames,
  the acts at rest in 8.2 and 6.4 s; read once a unit rather than three
  times, the clock took them to 255 and 162, 12 to 14 per cent off the
  work, and 4 to 7 natively (2026-12-13). The share settles at a third of
  what a frame leaves free, 4.8 ms of a 60 Hz frame, and the frames now
  learn what more they have, a quarter of the frames' interval left idle:
  in Chrome the large remesh and the edit took 118 and 78 frames of
  preparation against 241 and 159, at rest in 3.8 and 3.1 s against 7.1
  and 5.9, none late; in Chrome in Low Power Mode 4.8 and 4.3 s against
  9.3 and 7.9, and natively there, at 60 Hz, 3.7 and 3.0 against 6.9 and
  5.6. Natively at 120 Hz the preparation's frames have no time to spare
  and lend what they did (2026-12-13).
- A dormant field coarsened below the authored mesh fades half as fast as
  on it. In C9's long adaptive run (480 s of strikes, 2026-11-14), after the
  last strike the mesh coarsened from 2772 to 1890 triangles at 61 to 78 s;
  those handoffs added 22.5%, 7.4%, 5.4% and 2.7% of a residual at 5e-6 of
  the peak, which then fell at 7.4e-3/s against the authored mesh's
  1.47e-2/s: 9.6e-8 of the peak at 480 s against 4.4e-10. Above the
  exposure floor of 1% amplitude the tail paints about 20%, 10% at 150 s
  and 3% at 450 s, where the authored mesh's paints 10% and then 2%. Of a
  kind with the dormant coarsening above that raised AMR-01's rings.
- Adaptation (`ui/amr.rs`), the flux cleanup (`ui/flux_cleanup.rs`), the
  energy diagnostics (`ui/runtime.rs`) and the field's snapshot for the
  display (`ui.rs`) act on a state readback only when the newest is a full one
  (`full_readback_at == readbacks`). Where several readbacks complete in one
  frame the full one is rarely the last: on lavapipe under amd64 emulation
  about five land a frame, and C9's device harness, gated the same way
  without continuous full readbacks, waited 30 to 45 s for each sample.
  Not seen on Metal or on CI's lavapipe (C9, 2026-11-14).
- The energy readout (`snapshot_energy`, `ui/runtime.rs`) reads the newest
  full snapshot on the main thread every quarter second: at 87,000 nodes
  natively on the M1 Max 1.6 ms for the fixed breakdown and 1.3 for a
  restoring store, and 5.3 more where a coefficient varies in time or
  follows its field (`energy_at`), about one and a half times that in
  Chrome. A large mesh of such a scene carries one frame in 16 at 60 Hz
  that may overrun its refresh. Spreading the readout over frames, or onto
  a worker, would remove it; a medium with a restoring law alone takes the
  breakdown's bulk energy since 2026-12-17.

## Working practice

Keep the engineering log brief and useful. Update it after meaningful work with
decisions, verification, remaining issues, and next actions. Move durable changes
to the plan or architecture rather than leaving conflicting policy in log entries.
Use focused numerical tests and browser interaction checks as features arrive;
avoid placeholder tests and a generic solver framework ahead of implementation.
