# Architecture notes

The spline editor, constrained mesher, bounded coordinate-edit repair, enriched
quadratic GPU wave solver, and geometry-edit simulation transactions are
implemented. Outer sides, hole spans, and baffle faces support reflecting or
prescribed Neumann data, prescribed Dirichlet data, and first- or second-order
radiation. Stable material regions, closed and open transmitting interfaces,
explicit material junctions, closed two-sided walls, and open baffles with
independent face laws or coupled thin-gap spans are
implemented. The closed-wall representation is retained for scene compatibility,
but the current editor does not offer it as a normal role. A first spatial
edge-size adaptation transaction is implemented; user wavelength and active
solution indicators drive bounded bidirectional refinement and coarsening.
The same scalar weak form now has explicit Mechanical, electromagnetic TM (`E_z`),
and electromagnetic TE (`H_z`) scene semantics.

## Responsibilities and dependencies

| Part | Responsibility | Intended execution |
| --- | --- | --- |
| Numerical core | Splines, predicates, meshing, assembly, transfer preparation | Rust/WASM CPU |
| Application | Input, editor, egui panels, scene lifecycle, scheduling | Bevy |
| GPU evolution | Wave steps, commit-time transfer, later auxiliary states | WGSL through Bevy/wgpu |
| Visualization | Field, accepted mesh, proposed curves, handles | Bevy rendering |

Keep our geometry and numerical code free of external math/meshing libraries. A
solver dependency can be considered if it solves a concrete problem. Framework
transitive math dependencies do not imply using them in the numerical core.

The core must not depend on Bevy ECS, egui, or GPU handles. Do not make an ECS entity
for every numerical degree of freedom. Add an app crate in milestone 1; split GPU
code further only when the implementation benefits from it.

Use egui for panels, controls, and diagnostics. Render the field and directly
manipulated geometry in the viewport. Coordinate panel input capture and the usable
viewport rectangle with the camera and editor.

The application shell is canvas-first: a top action bar owns document, view,
inspector, Draw, and wave playback actions, while a hideable contextual right
inspector exposes one of five panels: Edit, View, Simulation, Materials, or Probes. The
solver starts in the running state after its initial operator is committed.
Selection remains contextual rather than introducing separate selection modes.
Draw opens a transient role/primitive popover: holes and interfaces offer Circle,
Rectangle, Polygon, and Spline, while baffles offer Polyline and Spline.
Polygonal tools accept interpolation vertices; Spline accepts control points. A
single `InteractionMode` owns draw, pulse-placement, and probe placement state.
Placement modes are shown over the viewport and survive inspector changes;
constrained finite constructions are deliberately one-shot, while pulse placement
remains active until toggled off, ended with the overlay, or cancelled with Escape.
The point source is manipulated directly through its viewport marker.

The lower-right status control carries a compact performance summary (FPS, solver
steps per second, DOFs, mesh size, and timestep). Detailed performance measurements
are UI-only diagnostics in one draggable, scrollable window with Frame, Topology,
Mesh, Handoff, and Solver sections. It includes a rolling frame-time plot and
aggregate frame statistics. The sections follow one transaction end to end: the
accepted token and the live preparation breakdown, the committed mesh and its
adaptation, the handoff phases (CPU preparation, the short complete-step drain,
GPU upload/admission) with what each transaction reused, and the running
solver's throughput and outstanding step backlog. Preparation carries its own
wall-clock buckets so the cooperative mesh, assembly, and transfer phases and the
remaining synchronous probe and far-field tail are distinguishable. Preparation and
adaptation errors open diagnostics and light the warning marker;
ordinary rebuilding does neither. Validation, mesh, and handoff stages share the
middle of the status strip, while successful document and handoff actions appear as
short-lived notices.

Probe definitions are application-document data with stable IDs and participate in
the same bounded snapshot history as geometry. They are serialized in scene files,
shared links, and recovery data; sampled traces and floating-window layout remain
transient. The Probes inspector owns creation, configuration, and the receiver list,
while each receiver has one independent closeable readout window. The target model
covers points, independent straight line segments, geometry-attached boundary runs,
free disks, and stable material regions. The far-field monitor is singleton
document state rather than another selectable probe: it is enabled with one inset
distance and derives its contour from the outer domain. Point readouts share one
pan/zoom time window across their independently hideable observable sections; Live
mode follows the newest solver-clock sample. Under the trace of a signed quantity (a
point probe's field and its rate, an area probe's mean field) a readout can draw
its amplitude spectrum over the span the traces show, which panning and zooming
move, as a real-time analyser's does. Magnitudes, RMS values and energies are
never negative, and their spectra would be a rectified signal's, so they have
none. The records are resampled at their median spacing, since a handoff that
changes the step changes it, Hann-windowed and transformed by the core's radix-2
FFT, so a steady tone reads its amplitude. A live readout redraws its spectra four times a second, only
when new samples have come. A point readout's transfer divides its field by a
reference, frequency by frequency, averaged as a two-channel analyser averages
(Welch): each live refresh takes one more segment of both records, of the
readout's own segment length rather than the span in view, Hann-tapered as the
spectra are, into the core's `TransferAverage`, which divides the summed
cross spectrum `Σ Y X̄` by the reference's summed power `Σ |X|²` and leaves
out what the reference holds under 1% of its strongest. A single window's ratio
wobbles as it slides, since two records a delay apart hold different parts of
a signal and leak differently; the sum settles, reading low only by the
window's overlap with itself shifted by the delay, which a segment many times
the delay keeps small. The reference is another point probe, resampled on the
response's own timing, or what a source imposes, evaluated on it as the solver
runs it: a harmonic source or Neumann signal integrated from
`SOURCE_ANCHOR_TIME`, a pulse or a pinned field as authored. The average is
per readout view, not saved, and starts over at its Reset, for another reference
or segment, when any source of the running scene changes, and when a live
view's time goes back. The core's unwindowed `transfer_spectrum` stays for the
CPU claims, which measure whole lone pulses exactly. A readout's spectra and
transfer share one frequency band the user zooms and pans, as its traces share
a time window. Clear empties a probe's traces from the current time on: every
readback carries the device's whole ring, which a trace takes only where it is
newer than its last time. A recorder bound to the running generation misses no
step it is due on: the solver's steps wait for its pipelines as they wait for
their own, since Bevy compiles them in the background and on a slow device the
first steps once ran unrecorded (fixed 2026-10-19). Probe timestamps come
directly from the solver's transferred absolute clock. A point, line or area
record carries its time as two f32 parts, the epoch origin's coarse part and its
fine part plus the epoch-local time, which the host adds in f64
(`stamp_seconds`), as the vector overlay's readback does; the epoch rebases within
256 s, so a stamp keeps 3e-5 s however long the run. Summed into one f32 on the
device, a stamp kept f32's spacing at the run's absolute time: 1.2e-4 s after an
hour, 2e-3 s after ten, 18% of a 120 Hz record's spacing, which the readouts'
resampling turned into a spectral floor (fixed 2026-10-18). The far field carries
its times the same way. The host handoff offset is
only used to map the continuous accepted-step total across timestep changes; a
fresh install establishes a new rate baseline instead of treating its absolute
counter value as progress.

Control handles are exclusive selections. Boundary spans support click, Shift
toggle, Command/Ctrl whole-curve selection, and marquee selection with optional
filters. Whole-object role and delete actions appear only when one complete curve
is selected, so a mixed selection cannot accidentally act on its last member.
Selected spans move as rigid pieces and expose the transform, boundary, and
topology controls together. A viewport rotation ring, uniform scale grip, and
movable pivot complement numeric transforms. Boundary laws may be visualized in
place for the outer box, hole spans, and both baffle traces; selection is drawn over
that diagnostic layer.
Closed two-sided loops remain load-compatible but are omitted from normal creation
and role controls because open baffles cover the useful two-trace workflow.

## Geometry and discretization

Geometry owns curves, loops, boundary labels, materials, and regions.
Discretization owns basis coefficients, operators, evaluation, and state transfer.
Do not expose all solution coefficients as geometric vertex values: that works for
linear triangles but not generally for a spline basis.

Sample initial cubic spline loops into constrained mesh segments using geometric
tolerance and an element-size target. Stable geometry IDs must survive remeshing.

Keep these semantics distinct as they arrive:

- An obstacle removes its interior and supplies boundary conditions.
- A material interface retains both sides with appropriate coefficient/continuity
  treatment.
- A thin wall needs the correct separation of the two sides' degrees of freedom;
  a constrained edge alone is insufficient.
- An open baffle has two traces but does not define separate material regions.
  Its free endpoints reconnect the domain and admit diffraction around the tips.

The topology model has stable `RegionId` and `MaterialId`; logical span identities
arrive with assigned boundary conditions. A closed loop has
an explicit role; its winding or containment must not silently decide whether it
is a hole, a transmitting material interface, or a two-sided wall. Closed regions
form a validated containment graph. Open transmitting dividers form a planar graph
with stable interface, breakpoint-node, and junction IDs. Each interface span stores
coherent left/right regions; attached breakpoints are C0, while outer junctions
retain their side and normalized side coordinate. Mesh triangles carry their owning region/material ID,
while constrained edges carry their logical boundary/span ID and side information.
Those labels survive remeshing even though numerical indices do not.

The replacement topology kernel removes those stored object roles. It stores one
open/closed curve type, optional shared topology vertices at spline breakpoints,
and a behavior on each stable span: transmitting or separated, with coupling
orthogonal to the two side conditions. A bounded compiler derives directed
half-edges and planar faces. `TopologyScene` keeps materials and stable regions
beside explicit authored face dispositions. Each disposition uses an oriented
outer-side or curve-span anchor to recover its snapshot-local `FaceId`; it assigns
either one `RegionId` or deliberate exclusion. A missing disposition is an invalid
draft rather than an implicit hole. Compiled face IDs never enter persistence or
history. Hole, material-region, divider, and baffle choices are initial curve
configurations rather than geometry classes.

Face exclusion also resolves the effective boundary law. An authored transmitting
span between two active faces remains conforming. If exactly one neighboring face
is excluded, the active side compiles as a homogeneous Neumann wall while the
authored span remains transmitting; reactivating the excluded face therefore
restores transmission without losing intent. A curve with no active neighboring
face is inert and omitted from the mesh. Coupled two-trace laws still require both
sides to be active.

At an arrangement vertex, angular sectors determine finite-element trace identity.
Crossing a transmitting ray joins the adjacent sectors; crossing a separated ray
does not. A free baffle tip has one surrounding sector and therefore reconnects
without a special coordinate test. The compiled snapshot exposes these trace IDs
on both endpoints and sides of every edge. `TopologyMeshPlan` then combines them
with explicit active/excluded face assignments, so meshing and assembly do not
infer trace connectivity or region identity from point coordinates. This kernel
and projection are implemented alongside the current pipeline while consumers are
being changed over.

During divider drawing, the outer boundary and existing divider curves are attachment
targets. Attaching to the interior of a divider inserts a shape-preserving knot,
raises that breakpoint to C0 without moving the curve, and creates the junction as
part of the same staged document edit.

The headless topology editor represents an attachment hit as either an oriented
boundary anchor or an authored junction plus its selected incident face. Creating
a separator validates both targets against one compiled draft, requires the same
active face, attaches both endpoints, then assigns the single new daughter face in
one document command. Span insertion remaps face anchors and expands boundary-probe
paths before validation. Removal is planned on a copy: the geometry is cut or
removed, dangling junctions pruned, loose ends left alone at a junction fused,
and the result compiled; the region merge is then read off that result
as the regions landing on one face rather than inferred from edge adjacency.
Several regions landing on one face require an explicit survivor and remove
probes or sources owned by the dropped regions atomically; regions landing on
several faces at once is refused. The outer domain retains the stable background
region identity; choosing the other side's material transfers that side's
material and dependents into the background identity and removes dependents
belonging to the discarded side.

Two open-curve ends that meet form one curve, not a junction: an authored
topology vertex exists only where three or more arms meet or where a curve
attaches to the outer domain. Welding a loose end onto another concatenates the
splines — the stationary curve keeps its identity and direction, the other is
reversed when the ends demand it, which swaps its separated laws and flips the
side of its face anchors and boundary probes while reversing the probes' paths —
and leaves a plain multiplicity-3 breakpoint that continuity edits may smooth. A
loose end dropped on a vertex-less breakpoint makes that breakpoint the junction
without inserting a span, and a removal that leaves exactly two open-curve ends
at a junction fuses them in the same command. The arrangement compiler rejects
coincident endpoints and T-contacts that carry no authored vertex, so an authored
vertex or a single joined curve is what makes a touch compile, not only what
keeps it stable under editing. No edit changes a span's behaviour as a side
effect: an open curve may end in open space with a transmitting span, so a
curve a deletion, a cut or a weld frees keeps every span as it was. Until
2026-10-20 such curves were demoted to reflecting baffles, everywhere in the
scene, on a compiler rule 31c0d7e had removed. A closed
curve's seam is node zero, which the span that ends there reaches at the period
rather than at zero, so every parameter comparison against a closed curve's nodes
wraps; without that the seam's junction is invisible from one side and a contact
there reads as accidental.

A periodic cubic needs at least four control points, and a closed curve's control
count is the sum of its breakpoint multiplicities, so smoothing a knot on a small
loop can run out of room. That floor is bought past rather than enforced: an
operation that needs controls refines the curve by exact knot insertion first,
inside its own command, so the curve does not move and the gesture stays one
history entry. What refinement cannot buy is the opposite wall — sharpening to a
corner and attaching a junction both spend controls against a 128-control ceiling
— or a topological rule: a node carrying a junction is always a C0 corner.

Viewport interaction uses the authored identities directly. Its transient
selection is either one curve control or authoritative topology vertex, or a set
of stable outer/curve spans. Adaptive display samples retain their originating
span ID, and screen-space hit testing prefers junctions and controls over curve
strokes. Shift toggles spans, whole-curve selection expands through the authored
curve, and marquee direction selects by enclosure or crossing. Rigid span
transforms operate on spline support controls only when a partial section is
isolated by C0 breakpoints. If only some arms incident to a shared junction are
selected, the transform is rejected with the missing incident span set; a complete
selection moves the authoritative vertex once and synchronizes every attached
breakpoint. Attachment hit testing may use snapshot-local faces to filter the
gesture, but the stored command target remains an oriented stable anchor or
topology-vertex ID.

Material interfaces use a conforming scalar field with three base material
properties. Mechanical scenes interpret them as density `rho`, stiffness `k`, and
damping `d`. EM scenes store permittivity `epsilon`, permeability `mu`, and reduced
loss rate `alpha`, then compile TM to `(mass, stiffness, damping) =
(epsilon, 1/mu, epsilon*alpha)` and TE to `(mu, 1/epsilon, mu*alpha)`. Both give
`c = 1/sqrt(epsilon*mu)` and `Z = sqrt(mu/epsilon)`. An optional directional
axis-ratio field `a >= 1` resolves in the region's orthonormal material frame to
`A_local = k diag(a, 1/a)`. Its determinant remains `k^2`, its principal wave-speed
ratio is `a`, and `a = 1` is exactly the prior isotropic model. Mechanical, TM, and
TE compilation all use this same flux tensor, so changing the physics skin leaves
the directional law unchanged. Each scalar
coefficient is either constant or a bounded compiled expression over local `x`,
`y`, `r`, and `theta` plus material-level named parameters. The local coordinates
always have world units. Their frame contains only an origin, an angle, and a
world/follow-region attachment policy; it is rigid and orthonormal, with no scale.
A whole-loop similarity transform carries an attached origin and orientation, but
uniformly scaling geometry does not change the spatial wavelength of its material
profile. Non-rigid control edits leave the frame unchanged. Coefficients are sampled
at volume and boundary quadrature points and at probe positions, so assembly,
energy, directional boundary impedance, and timestep limits use the same material definition. Invalid
runtime values abort the candidate operator and leave the current solver running.
Material formulas parse through a private expression tree before compiling to the
bounded postfix evaluator. Ordinary edits retain their original source verbatim and
do not run algebraic simplification. A Mechanical/EM physics switch transforms the
tree using `epsilon = 1/k`, `mu = rho`, and `alpha = d/rho`, or the inverse mapping,
then applies only finite constant folding, neutral-element removal, double-reciprocal
elimination, and exact structural product/quotient cancellation. This preserves local
wave speed, characteristic impedance, and normalized damping rate without formula
growth under repeated switches. The complete material library converts before the
document transaction begins; a formula-limit failure leaves the document untouched.
Internal walls require separate traces on their two sides and therefore a
topology/DOF operation, not merely a coefficient label. Material-value changes
reuse the current mesh and enter the same transactional operator replacement path
as boundary changes. The View inspector can render density, stiffness, damping,
wave speed, impedance, or anisotropy on the quadratic display topology. The
anisotropy view colors `log(a)` and draws sparse marks along the fast principal
axis. Overlay vertices
include region identity so a shared interface retains a sharp coefficient jump. A
revision-keyed cooperative cache evaluates all properties once, allowing property
switches without resampling; invalid samples are localized in red and never affect
solver acceptance. Profile placement belongs to a region and has both numeric
controls and a rigid origin/rotation viewport gizmo. Solution AMR samples spatial
coefficients at element and boundary quadrature points. Its strong residual includes
the tensor-divergence term, recovered and interface fluxes use `A grad(u)`,
and each element's active-frequency ceiling uses its slowest sampled wave speed.
The element stiffness gradient is the piecewise-linear reconstruction from vertex
samples, keeping the estimator dependency-free and convergent under refinement.

A distributed source belongs to one region rather than to its reusable passive
material. It combines a signed scalar profile over that region's rigid local frame
and source-local parameters with `bias + amplitude sin(2 pi frequency t + phase)`.
Quadratic element mass weights assemble the body acceleration into mass-normalized
nodal weights. Point sources, distributed sources, and prescribed boundary data all
own the same dependency-free `TimeSignal`. Its harmonic variant keeps offset,
amplitude, frequency, and phase together from t = 0; its pulsed variant runs the
same carrier, counted from the pulse's centre, under a flat-top, Gaussian or sinc
envelope that is exactly zero outside its duration, once or repeated. Waveforms stay
independent of each spatial carrier. Compilation is resumable, and temporal-only source edits
replace the forcing buffer while retaining compiled spatial weights, the mesh,
operator, solution levels, solver clock, and probe history. Conforming material
junctions share one scalar DOF while incident triangle regions retain their own
element coefficients.

Boundary conditions attach to logical parameter spans rather than individual mesh
segments. Sampling copies a span assignment onto every resulting constrained edge.
Knot insertion can split an assignment exactly; removal, seam movement, and span
merging need explicit inheritance rules and must reject ambiguous drafts. Junction
nodes and higher-order auxiliary fields belong to this semantic boundary graph.
The editor represents an outer edge, hole span, or baffle span/face with one
transient boundary-selection type. Viewport hit testing creates that selection and
one inspector dispatches to the conditions supported by its target; selection is
excluded from scene files and document history.

The replacement topology document's scene JSON broke compatibility at version
22, deliberately: its decoder accepts versions 22 and 23 only, rejects unknown
fields and malformed or excessive data before replacement, and has no versions 1–21
adapter. Both draft and accepted authored topology are stored, so an invalid but
structurally sound draft survives a round trip while the accepted scene must compile.
Stable curve, span, topology-vertex, region, material, probe, and source references
are checked during decoding. Compiled faces, mesh plans, caches, history, camera,
selection, panel state, floating-window positions, and solver state are omitted.

A topology `Document` owns one undoable model plus `PresentationSettings`. The model
contains draft and accepted scenes, probes, point-source configuration, and far-field
settings; it is the exact snapshot type stored by Undo/Redo. Presentation contains
the View inspector's visibility, field-intensity, and material-overlay controls,
and the solver's speed ceiling, which travels with a document for the same reason
the view does. It
travels through scene files, examples, shared links, and recovery, but stays outside
history, so model edits never rewind the user's current view. Loading validates the
accepted scene, reseeds every stable-ID allocator from both snapshots, and starts
with empty history. The eight built-in examples are authored directly as topology
documents and exercise geometry, sources, probes, spatial materials, EM modes,
far-field settings, and presentation presets without a legacy conversion layer.

The production application writes version 23 and reads versions 22 and 23,
through the only decoder in the tree. The pre-cutover `editor` and `persistence` modules were
removed once the value codecs they held — physics, material coefficients, time
signals, wall and face conditions, splines, presentation, sampling presets —
moved into `topology_persistence`, beside the schema that is their only caller.
There is no compatibility adapter before version 22: an older file is turned away
by its version header, and the decoder accepts only the tagged value shapes it
writes. Version 23 (2026-10-29) dropped the material's legacy `damping`, the
primary field's rate in every skin; a version-22 file's damping opens as the
skin's primary loss channel at the same rate, a zero one goes, and one beside
that channel is refused by the material's name. Several presentation keys carry
serde defaults so that a version-22 file written by an earlier build still loads,
and the retired adaptation-target flag still migrates to the material overlay it
became; those and the damping are the only tolerances.

Versions 1 to 21 are recorded below because they explain the shape of the current
file, not because anything still reads them. Version 21 added open
material-interface splines, stable breakpoint nodes, per-span left/right regions,
and explicit interior/outer junctions. Version 20 added the optional material
axis-ratio field and anisotropy presentation overlay. Version 19 moved the
editable axis-aligned domain into both draft and accepted scenes. Version 18
added the scene physics model, polarization, explicit electric/magnetic wall
variants, and a tagged material law whose serialized property names follow the
active physics; it also persisted the derived vector-overlay mode, its then-current
smoothing flag, density, and gain. The compatible version-22 presentation record
now writes that retired flag as false and separately stores optional arrow AC
coupling. Version 17 introduced the tagged shared time-signal
representation and moved the point source into the numerical core alongside its
spatial carrier. Version 16 added presentation settings. Version 15 added
region-owned volume sources and their profiles, parameters, and harmonic signals
to both draft and accepted scenes. Version 14 stored constant/formula coefficient
variants, material parameters, and every region's material frame.

File loading, bundled examples,
crash recovery, and shared links all pass through the same structural decoder and
bounded accepted-scene validator before replacing the editor document. Examples
carry names and descriptions and render their thumbnails directly from the accepted
spline geometry. Spatial-material examples overlay a cached, bounded sampling of
their initial property view in the thumbnail. Each catalog entry supplies a complete
document and can include a point source or driven boundary, probes, and an initial
material-overlay preset. Opening one is a single model-history action, installs its
presentation preset, and starts a fresh zero field; it does not transfer the field
from the previously open scene. Ordinary edits and AMR retain their normal
field-preserving handoff.

Physics is part of the undoable `TopologyScene` and operator equality, while geometry
equality deliberately ignores it. A physics or polarization change reassembles
the presentation-specific coefficient roles on the existing mesh and transfers
the live canonical state at the same accepted-step boundary as other generation
edits. Point and line histories are cleared because their labels and physical
meaning change; the evolving field is not reset. EM wall semantics are explicit
at the scene layer: PEC is zero `E_z` for TM and zero normal `H_z` flux for TE;
PMC is the dual. Assembly and the static-linear AMR adapter resolve those
semantic variants to canonical prescribed/free ownership before numerical work.

The production solver stores integrated nodal primary flux `Q` and an independent
two-component complementary flux `b` at six quadrature samples per element. A
consumer obtains `u=Q/M`, evaluates the physical complementary field `c=B^-1 b`,
and uses `orientation*u*R*c` for directed energy flow.

Where each of those is evaluated is part of the contract, not an implementation
detail. A constitutive inverse is applied only where the solver owns one: the
assembled nodal map at a node, and the element's own six samples for `b`. The
recovered physical fields are then interpolated to wherever a consumer reports
them, and densities and flow use forward coefficients at that point. Consumers
originally interpolated `b` first and inverted once at the report point, which
is identical for a uniform linear element and cheaper. It was replaced because
it invents a constitutive evaluation site the solver does not have: under a
travelling drive the two orders differ across one element, and a nonlinear law
would need an extra uncached bracketed solve per reported point. The point,
line, area and arrow consumers therefore carry the element's per-sample
inverses, and the two point-family shaders share one reconstruction block that
a test holds byte-identical. Mechanical, TM and TE are
presentations of this same state. No skin reconstructs a transverse field from a
bulk potential or inverse derivative, so stationary complementary modes remain
part of the physical state across handoff and remain visible to direct probes and diagnostics.
The complementary-field arrow view can explicitly AC-couple its presentation at
the old 0.08 Hz corner; this subtracts only a slow per-arrow display baseline.
Its lazy state is keyed by physical mesh element, not screen bin, so panning does
not reinterpret a spatial jump as temporal signal. State is kept only for elements
that have actually been sampled in the current mesh discretization. A newly visible
element cold-starts at zero output until a second accepted sample supplies temporal
history. A solver-generation handoff on the same mesh and physics retains that
history. Across a same-physics remesh, new screen-lattice samples inherit the
nearest old sample's decayed AC output and rebase their raw input to the
transferred field, avoiding a zero-frame blink without interpreting remap error
as temporal signal. A physics-skin change discards the old identities and
meaning. Fresh zero-state installation also clears it explicitly. Energy-flow
arrows never use AC coupling because their temporal mean is meaningful; they are
low-passed instead: three identical first-order stages at a corner the presentation
stores in Hz, advanced together by the chain's exact response to the sample held
over the simulated time since the previous readback, so neither readback cadence
nor simulation speed moves the corner. The default 0.5 Hz was measured across
eight gallery scenes: three stages leave at most 2.5 % of the raw flow level at
any arrow and reach nine tenths of a changed flow in 1.7 s. Their exposure is
measured from the raw samples, because measured from the averaged ones a region
where the wave stands renormalises the ripple that leaks. A new flow arrow seeds
from the nearest arrow updated at the previous readback within 1.5 spacings and
starts silent without one; a same-physics remesh carries the average whole. Quiet-tail
visibility is applied after each arrow saturates, so a sparse numerical outlier
cannot defeat the overlay-wide fade; sub-pixel residual arrows are not drawn. The
overlay's run peak provides the global quiet reference: below `10⁻²` of that
amplitude, a squared smoothstep suppresses normalized arrows. This prevents
arbitrary directions in f32 residue from being amplified back into view.

The energy flow has a second style, streamlines, chosen per document and
defaulting to arrows; the complementary field keeps its arrows, since lines of
a field that oscillates at the source's frequency would change their topology
every half period. Streamlines are a presentation of the same filtered lattice
samples, through a different lattice: cells about a third of the line spacing
on a √2 ladder, each sampled at its exact centre in the element that holds it,
so the lattice is regular and the field between its centres reads bilinearly;
a centre no element holds has no sample, and lines end there. The same
sampler, bind group, dispatch and readback serve both lattices; only the
layout the CPU builds differs, and the filter history is keyed by world cell
rather than element, which a pan keeps just as well. Lines are integrated with
RK4 both ways from a seed through the unit direction field, stopped where the
magnitude falls below the arrows' culling floor, where the lattice ends, within
half a spacing of another line or of themselves, or at twice the view's
diagonal. They are placed after Jobard and Lefer: candidate seeds one spacing
beside every line, accepted when no line passes within nine tenths of a
spacing, tested through an occupancy grid. A line also ends at a wall or a
baffle, a separated span with independent sides: the lattice reads
bilinearly across a zero-thickness span and blends the flow on its two
sides, so a step is tested against the sampled spans' segments, bucketed by
cells of one spacing, and stops short of one it would cross. Transmitting
spans and thin gaps, which pass energy, do not stop a line. The previous frame's seeds are
placed first, in their order and with a quarter of a spacing more tolerance,
so a line that still has room stays where it was as the flow evolves, and
only a line crowded out by the field's drift dies. A line is drawn as dashes,
anchored at its seed and shifted by a phase that advances with the readback's
simulated time, so the dashes drift the way the energy goes, stand when the
simulation is paused, and do not jump when a line's extent changes. Each
dash's alpha is the arrows' exposed strength over a floor of three tenths,
under the overlay's shared quiet fade.

The accepted primary field is drawn directly, including a real free-component
constant. There is no display-only mean subtraction or hidden gauge correction.
The paired grid-scale filter is an explicit accepted-state event at its exact
cadence boundary; it is not a presentation transform. It preserves constants and
stationary force-free complementary flux and is not a terminal-silence control.
Because it flips the accepted lane without advancing time, its other lane is the
pre-filter state rather than the endpoint one `dt` earlier. Temporal consumers
must either consume explicit endpoint metadata or skip/rebase that maintenance
boundary. Every consumer that differences the two lanes does so, which is the
point probe's rate and the far field's, and both take their sample one step
later when it would fall on a commit; the deferred sample keeps its ring slot,
and at a stride of one the boundary sample is dropped. This matters more than
it looks, because below about `0.3x` the paced step is the speed over 120, so
a recorder's stride follows the speed control and can share every factor with
the cadence. The production AMR adapter skips it; complementary-arrow AC presentation
advances through the explicitly sampled pre-filter endpoint, then rebases its
input to the post-filter state without presenting the zero-duration correction
as a wave.

A harmonic source switches on as a cosine: `SWITCH_ON_PHASE` is the phase a new
source is given. A sine started from rest at a phase whose cosine is not zero
injects a net impulse, and no outer condition can remove the uniform offset it
becomes: a constant lies in the stiffness operator's null space, and a radiating
wall adds damping without a restoring term, so it is transparent to a static
field. Where a wall damps, the drift settles into a permanent offset; where none
does, it ramps without bound. The phase is authored and persisted, so the cosine
is where a source starts rather than a rule, and a scene that picks another phase
carries the impulse it asked for. There is no shared start-up envelope; the scalar
solver's tests still ease a sine in with a smoothstep of their own.

A pulse is imposed as authored rather than integrated: a source takes it as its
field rate, a Neumann side as its flux and a Dirichlet side as its field, through
`CanonicalRateDrive::Direct`. Integrated the way a harmonic source's version-22
acceleration is, a pulse would leave its area behind as a steady drive, which a
closed scene turns into a drift without end. Imposed directly, it leaves at most its
area as a static offset, and a sine carrier, odd about the centre of an even
envelope, has none. A pulse is a function of absolute simulated time alone, so it
carries no running state across a handoff, a train repeats exactly, and Reset
fires it again.

On the device a pulse's start is held relative to the epoch origin, a train's
within one repeat before it, and it moves at each clock rebase and handoff while
the carrier, counted from the pulse's centre, stays put. A pinned node keeps its
own window after the drive records, found through its flags. A live source
patch's records are relative to t = 0, so a pulse's start comes up as a
compensated pair that the device moves onto its running epoch. A patch rewrites
a drive's numbers but never turns a harmonic into a pulse or back; that edit
takes a handoff, which starts the new drive as a new source would start.

Both the scalar field and the vector overlay are drawn against a scale measured
from the field rather than a fixed gain. The shipped examples span a hundredfold
in amplitude, which is wider than the intensity slider's whole range, so no fixed
gain can serve them: at the default seven of the eight painted under a tenth of
full colour, and at the slider's maximum three still did. The scale is a high
quantile of the current frame — the 98th over a strided sample of the nodes for
the field, the 90th over the drawn arrows for the overlay. It rises to a louder
field at once, so nothing is clipped, and falls back by at most a fixed factor a
second. Falling by a factor rather than by a difference is what makes a spike of
any size take the same time to walk off. That factor has to be smaller than the
field's own decay, or the scale merely follows a draining domain down and the
wave looks like it never left; the rate trades the brightness a decayed field
settles at against how long a placed pulse holds the scale, and is set from a
recorded level series rather than by taste. The scale never falls below a
hundredth of the loudest level the run has reached. Below that floor a squared
smoothstep visibility factor takes both scalar colour and arrow length to zero;
flooring the denominator alone still left late f32 residue visible as a
full-domain static pattern.

The scale starts again only when a field replaced with zeros actually arrives —
the frame the upload commits — and never at the moment one is asked for. A reset
or a document load zeroes the field on the GPU, but the outgoing scene stays on
display until its replacement is ready, so a scale cleared at the request
measures that residue and paints it at full brightness for as long as the gap
lasts. Restarting keeps how loud the session has been, because the first frames
of a new field are numerical dust and an instant attack onto a scale with nothing
behind it latches onto that instead; the remembered peak holds the quiet floor
above it. A handoff that carries the field onto a new mesh changes nothing — it
is the same field, renumbered. Keying any of this on the solver's generation is
wrong, because adaptation bumps the generation every second or two and each bump
would drop the scale onto the instantaneous level, which a decaying field shows
as visible steps rather than a steady fall. Field intensity and arrow
gain trim the automatic scale rather than replacing it, and their persisted
ranges and defaults are unchanged; the intensity default of 2.0 places the
reference level at `tanh(1.0)`. `field_auto_exposure` turns the automatic scale
off, which puts the intensity slider back in charge of the whole scale exactly as
it was before; the subdomain centring above is a separate concern and stays on. The View inspector prints the level the colours
are relative to, because relative colours otherwise make a decaying field
indistinguishable from a steady one.

Autosave retains both the accepted scene and any invalid editable draft, writing to
browser local storage or an atomic per-user native recovery file after a short
debounce. Beside the autosave sits one more per-user marker, that the guided
tour has been seen: a launch with nothing to restore opens the tour's own
scene with the tour over it until then, and a random example with its card
after. The tour's steps are data, each with a done test on the state and the
controls it lights in order of preference; the top bar and the panels record
where they drew those controls each frame, so the light follows the bar's
folds, and a panel's tab folded into the Panels menu lights the menu with a
hint. The dimming is paint on a foreground layer, no widget, so the controls
underneath stay clickable. On browser startup, a `#scene=v1.…` fragment takes precedence over local
recovery. Its URL-safe payload is zlib-compressed versioned scene JSON, capped before
and after decompression. Once sharing is active, autosave updates the fragment with
`history.replaceState`, avoiding a browser-history entry for every edit. Scene-only
SVG export samples the accepted curves independently of camera and transient UI.

Open splines store one law per nonempty knot span. A span either has independent
left and right face conditions or one paired thin-gap law. These modes are mutually
exclusive. Reflecting faces add no weak boundary term. Prescribed Neumann data adds
a quadratic boundary load, prescribed Dirichlet data owns the trace nodes strongly,
and both use the same harmonic time law as outer boundaries. A first-order outgoing
face multiplies the adjacent material's characteristic impedance
`sqrt(rho * kappa)` by its adjustable ratio and contributes positive lumped
boundary damping. Second-order outgoing faces also assemble the tangential
auxiliary operator along curved or open spans. The thin-gap law adds a symmetric
positive-semidefinite spring for the trace jump, scaled by material stiffness. It
enters the assembled spectral bound and can reduce the explicit time step. A
dissipative relative dashpot is deferred because preserving the centered scheme
would require an off-diagonal damping solve.

Periodic loops likewise store one exterior-face condition per knot interval. Hole
spans support reflecting, driven Neumann or Dirichlet, and first- or second-order
outgoing behavior against the material in the hole's exterior region. Periodic
knot insertion copies the split condition to both child spans, including across the
stored seam. Removal
merges the deleted interval into its predecessor and is rejected when those two
conditions differ. Boundary-law edits are excluded from geometry equality, so an
accepted condition change rebuilds the operator on the existing mesh.

The outer domain is an editable axis-aligned rectangle with stable bottom, right,
top, and left side identities. More involved outer-boundary topology remains a
future extension.

## Milestone 1 spline and document model

`funfern-core` depends on no engine or GPU crate: its only dependencies are
`rustc-hash` and `smallvec`, for the mesher's edge map and its short lists
(2026-12-19). It owns `Point2`, `PeriodicCubicSpline` and
parameter-bearing samples; this milestone's `Scene`, `ObstacleId` and
structured validation results went with the `Scene` model in October 2026.
Controls and one period of positive nonuniform knot intervals are f64.
There are 4–128 controls, each associated with its same-index knot. Knots and
controls extend periodically; de Boor evaluates positions and the differentiated
control/knot sequences. Intervals below 1e-12 of a period are rejected as
numerically ill-conditioned. Parameters wrap over one period.

Exact polyline constructors expand each vertex-to-vertex edge into one collinear
cubic Bézier span. Interior or periodic breakpoints have multiplicity three, making
the vertex an interpolated C0 corner while retaining the normal open or periodic
spline representation. A two-control baffle Spline expands its endpoints into one
such exact straight span, and the rectangular tool uses the periodic constructor;
no separate polygon geometry reaches validation or meshing.

The contextual straightening tools have two scopes. Per-span straightening raises
every selected span boundary to C0 exactly, then places that span's four Bézier
controls along its own endpoint chord. Selection straightening treats each already
isolated contiguous run as one chord. Both prepare all affected splines before an
atomic document update, retain logical span indices and assignments, and create at
most one history entry.

Periodic knot insertion updates a whole period of the affected control sequence,
including controls crossing the seam, and preserves position and derivatives.
Existing knots select their associated handles. Removal drops a control and its
knot, merges the neighboring intervals, and is explicitly allowed to reshape.
The UI snaps a curve click within four logical pixels of an existing knot's
curve position to that knot, after giving control handles hit-test priority.

Adaptive sampling handles each knot span using its exact cubic Bezier control
hull and requires monotone projection onto the chord. This catches inflections
and small reversals that a midpoint-only flatness test can miss. Every sample
retains its parameter. Rendering uses a 0.6 logical-pixel tolerance, up to 2,048
points per obstacle at depth 14, cached by revision and scale.

The `Scene` model's `ValidationJob` checked contact and crossings within a
caller-supplied work budget, as an editor guard rather than a meshing
certificate. It was retired with that model in October 2026; a topology
document is checked by `TopologyJob`, which resumes across calls under a work
budget in the same way.

The application owns a `Document { draft, accepted }`. Every edit advances a
monotonic revision and invalidates outstanding draft validation. At the end of
each frame, validation advances for the latest draft. Only a matching valid
revision promotes the complete draft. Invalid drafts remain editable and preserve
the accepted reference; release never silently rolls them back. Escape restores
the pre-drag document, and Undo restores earlier document snapshots.

History stores both scenes in document snapshots, grouping drags and numeric
edits into transactions. It retains 100 actions, clears redo on a new edit, and
excludes selection and navigation. Stable obstacle IDs increase independently of
undo, preventing reuse after undoing creation. Loading derives the next ID from
both scenes and clears history.

Selection is either one spline control or a transient set of topological spans.
Handles always select one control for local deformation; spans support bulk
boundary assignment, while a set containing every span of movable curves also
supports exact affine transforms. A left-to-right screen-space marquee selects
logical spans fully enclosed by its rectangle; right-to-left selects spans that
cross or lie inside it. Its geometry-kind filter can restrict the operation to
loops, baffles, or outer edges. Replace, Add, and Subtract update live with keyboard
modifiers and all produce the same transient span set used by click selection.
Repeated-knot multiplicity is stored separately from positive knot intervals, so
C2, C1, and C0 joins do not create empty boundary-condition spans. Raising
multiplicity uses exact knot insertion and
leaves geometry and span assignments unchanged, including at the periodic seam.
Complete curves are always transformable. A partial selection is transformable
when every exposed end is a C0 knot or an open-curve endpoint. The union of the
four controls active on each selected span receives one affine map, which moves
the selected subcurve rigidly; an adjacent unselected span can change only through
its shared corner control. An atomic isolation action inserts every missing C0
knot first. This also works for selection components wrapping across a periodic
seam. Rigid dragging and snapping use the selected arcs' length-weighted centroid.
Shift distinguishes a click from a drag before toggling an already selected span;
during translation it temporarily enables grid snapping, and during rotation or
uniform scaling it selects the transform's fixed increment. The transform pivot is
transient, as are selection, transform inputs, and snapping preferences. An open
complete curve or a partial spline piece with C0-bounded support can be straightened
by distributing its active controls along the chord between its fixed endpoints.
This changes only control positions, preserving knot topology, span laws, and
geometry-attached probe spans. Complete periodic curves are excluded. Bulk boundary
edits validate all outer, hole, and oriented
baffle-face targets before one revision and history transaction. Baffle left/right
always follows increasing spline parameter.

Open baffles split at an existing breakpoint after exact refinement to C0. The
start half retains its stable ID and the end half receives a new one. Exact shared
tips in the same region are valid topology junctions. Merging chooses the nearest
pair of tips; any parameter reversal also reverses span-law order and exchanges
left/right face assignments. Smoothing removes one repeated knot by solving for
the lower-multiplicity controls and reinserting the knot as a verification step.
An exact reconstruction is used when it matches within a scale-aware tolerance.
Otherwise the least-squares lower-multiplicity projection is committed as an
explicit reshape; the maximum refined-control residual provides a convex-hull
upper bound on curve displacement. Each continuity change is one undoable action.

Loop role conversion preserves the stable obstacle ID and span assignments.
Changing a hole to a material interface or closed wall allocates a new owned
region with the selected material. Interface/wall conversion retains the region.
Changing either to a hole removes an empty interior region; direct child loops or
baffles make the conversion fail atomically because they cannot remain inside a
void.

Duplication creates new stable geometry IDs, copies knot intervals,
multiplicities, and span laws, and gives duplicated material-interface or wall
loops their own interior region with the same material.

Version 22 JSON stores unified open and closed curves, stable spans and shared
topology vertices, oriented region anchors, all assigned boundary laws, materials,
regions, controls, intervals, knot multiplicities, and both draft and accepted
scenes. It also stores sources, probes, far-field configuration, and presentation
settings. Versions 1–21 are intentionally rejected by this production decoder.
Serde and rfd live only in the app crate. Round-trip f64 parsing preserves exact
stored values. Files have a 2 MiB limit, strict fields/version/domain, finite
values, and scene/control-count checks. A prospective load validates its accepted
scene incrementally while the existing document stays intact. Invalid draft
geometry is allowed. Failed parsing or validation never replaces the document.

The viewport and panels share egui's event routing and logical-pixel coordinates.
Geometry is drawn with the egui painter on Bevy's wgpu device. Input gestures
start in the viewport; panel/text capture prevents accidental geometry edits.
Mouse and touch share the same feature-hit priority, with larger invisible touch
targets. Empty one-finger drags use the ordinary directional marquee, while the
explicit Area-select mode supplies persistent replace/add/subtract operations.
Egui's multi-touch centroid supplies cursor-centered pinch zoom and pan; once a
second finger joins, navigation owns the gesture until every finger lifts and any
tentative document drag or marquee is rolled back. Marquee direction distinguishes
fully enclosed logical spans from crossing spans.

Viewport capture has one coordinator and presentation fence for still images and
video. A request remains pending through the menu-click frame, enters preparation
at the beginning of the following UI frame, and only then suppresses transient
editor emphasis and floating windows. Persisted View overlays and the logo remain.
This deferred transition prevents the already-painted Export popup from entering a
PNG or the first video frame. Capture state, framing, and output never enter the
document or history.

PNG export uses Bevy's primary-window screenshot pipeline on the existing wgpu
device, maps the logical central-panel rectangle onto the returned physical image,
and crops before encoding. Video fixes its even-pixel output dimensions at start
and contains a resized viewport within that frame after a window resize. Browser
recording copies the WebGPU canvas viewport into a hidden 2D canvas and gives its
30 FPS stream to `MediaRecorder`; codec selection prefers VP9, VP8, WebM, then MP4.
Native recording keeps one Bevy screenshot readback in flight and passes completed
images through a two-frame bounded queue to a worker streaming raw RGBA into an
FFmpeg H.264/VP9/VP8 encoder. Missing native timing slots repeat the latest frame
rather than changing wall-clock duration. The common status UI, start/stop states,
crop calculation, presentation policy, and error recovery do not depend on the
backend.

Canvas resize/display scale comes from Bevy/egui, and Fit View frames the current
draft domain. JSON excludes the viewport. There is no independent wgpu device, WebGL
fallback, audio subsystem, or 3D rendering pipeline. This editor acceptance model
is separate from the future solver transaction machinery below.

## Custom triangular meshing

Milestone 2 keeps meshing in `funfern-core` with no numerical dependencies. The
predicate layer first evaluates orientation and incircle determinants with a
certified floating-point error bound. Ambiguous results fall back to exact-sign
non-overlapping expansions. Tests compare thousands of integer-coordinate cases
against `i128` determinants and exercise nearly collinear and cocircular inputs.
The editor's proximity tolerance remains separate: exact predicate signs answer
topology questions, while the editor tolerance decides whether near-contact is
acceptable input.

Mesh construction samples the accepted axis-aligned outer rectangle and every accepted spline. It
builds one polygonal domain per retained region. A material interface reuses one
vertex trace for its exterior and interior domains; a wall duplicates the trace
so the two sides have independent DOFs. A visibility bridge turns each domain and
its direct child holes into one weakly-simple polygon; a bridge to a vertex that
already carries one leaves through the copy whose wedge it runs into. Exact-sign
ear clipping creates the initial constrained triangulation. Boundary segments
are authoritative constraints. Queued edge legalization flips only unconstrained
convex diagonals, using the robust incircle predicate, to produce a locally
constrained-Delaunay mesh. Triangle centroids are checked against the sampled
domain before a result is published.

Open baffles are inserted after the closed-region mesh reaches its requested bulk
resolution. Each sampled open curve is recovered as a constrained edge chain by
deterministic diagonal flips. Interior chain vertices are duplicated and the
triangle fan on one bank is rewired to the duplicate; the two free tips stay
shared. Both banks are labeled independently. Before insertion, a nearby free bulk
vertex may be relocated onto the exact curve sample when every triangle in its fan
remains positively oriented and in the assigned region. This prevents short edges
caused by nearly coincident free and constrained vertices. After each open segment
is recovered, a free opposite vertex that would form a narrow trace sliver is moved
away from the segment only if its complete fan remains positively oriented. The
constraint itself never moves. Minimum-angle refinement is completed before the cut
because a zero-thickness crack tip is a reentrant singular point; the final mesh
reports the resulting tip quality instead of repeatedly refining the coincident
faces. Final verification rejects area that is negligible relative to the
triangle's longest edge.

Quality refinement selects the worst size or angle violation from an ordered
queue. Persistent edge adjacency and triangle quality entries are updated only
for changed triangles; removed/replaced entries leave no stale quality records.
An edge queue with duplicate suppression revisits the neighborhood of each split
or flip, rather than rebuilding connectivity and sweeping all edges. It inserts a
circumcenter when that point remains in the meshed domain and otherwise uses the
triangle centroid. A candidate that encroaches a constrained edge splits that
edge and carries its label and continuous parameter range to both children.
Interior insertions split their containing triangle or edge, followed by robust
legalization. Core defaults target an 18° minimum angle and 0.18 edge length.
The application uses 12° and offers maximum-edge settings 0.16 (preview), 0.04
(default), and 0.02 (fine). Its internal target is requested maximum / 1.05,
compensating for the refiner's 5% slack. Curve tolerance is min(0.0015, h/50),
so finer meshes also resolve the curved boundary more closely. App capacities
are 50,000 vertices, 100,000 triangles, and 50,000 insertions. These limits do
not promise either a particular wave accuracy or interactive rebuild latency.

`TriMesh` stores separate geometry and mesh revisions, f64 vertices,
counter-clockwise triangle indices with stable
region IDs, labeled outer/hole/interface/wall/baffle edges, stable curve IDs, continuous
boundary parameters, and aggregate quality. Boundary labels are independent of
temporary vertex and triangle indices. Verification requires positive triangle
orientation, manifold edge adjacency, two incident triangles for a transmitting
interface and one for each other boundary trace, region classification of every
centroid, and configured size/angle targets.

`TopologyMeshingJob` meshes one plan of an accepted topology revision. Bridge
visibility, ear clipping, legalization, refinement and output verification
resume across calls. Bridge and ear searches yield between segment/vertex tests.
The bridge search tries the shortest pair first and falls back to a complete
visible bridge search if it is blocked. Each legalization unit checks at most
one edge; one insertion changes at most four triangles. `mesh_topology_plan`
drives the same state machine, so slice sizes do not change results. The
legacy `Scene` mesher, `MeshingJob` and `mesh_scene`, was retired with the
`Scene` model in October 2026.

A document meshes to the same bits on every platform. Platform `libm` may round
a transcendental function differently in the last bit (macOS and glibc on an
FMA machine disagree on `acos(0.2)`), and the refinement queue orders its bad
triangles by those bits, so one ulp reorders refinement and yields a different
mesh. Every meshing decision is therefore IEEE-exact arithmetic: angles through
`portable_acos` and `portable_tan` (the fdlibm algorithms written with `+ - * /`
and `sqrt`), direction orderings through `pseudo_angle` (a monotone stand-in for
`atan2` with one division), lengths as an explicit square root rather than
`hypot`, and the built-in scenes' circles and arcs through `portable_sin_cos`.
A pinned-digest test holds the result.

The application checks a portable monotonic clock between units, targeting 2 ms
of meshing per frame, with a ceiling of 100,000 units. This is a soft deadline:
boundary assembly, point location, insertion checks, and domain classification
still use linear capacity-bounded scans, and OS scheduling can delay a call.
There is also a 50-million-unit job ceiling, a per-legalization work ceiling, and
the existing refinement/vertex/triangle limits. Deterministic counters report
quality evaluations, edge tests/flips, and insertions. The UI reports elapsed
request-to-ready time, accumulated active work, time outside mesh slices, and the
longest mesh slice, separately from its existing display frame-time indicator.
Request-to-ready starts when accepted geometry requests a mesh; the opt-in native
benchmark additionally measures from the control edit, including editor validation.

Jobs run after an edit transaction ends and are replaced when a newer accepted
scene arrives. The previous accepted mesh remains available during preparation
and invalid drafts, and is retained if candidate preparation fails. The displayed
mesh has its own committed scene and resolution, separate from the latest request.
Superseding a job always starts from that committed pair, so a half-finished
candidate cannot become the source of a later edit.

An edit to the topology is repaired by carving (`TopologyCarveJob`): the
triangles away from the changed atoms are kept frozen and the band around them
is meshed again. The `Scene` model's own local repair, `MeshUpdateJob`, which
moved boundary vertices onto an edited spline and smoothed the interior, was
removed in area 5 of the 2026-10-20 review's fixes, which the app did not
reach. Resolution remains an application preference, excluded from geometry
files and undo history.

A transmitting curve may end in open space. Such an end divides nothing: the
same face lies on both sides of the span, which carries no boundary condition
and changes no material, so the curve is inert until an end is attached. It is
how a wall is switched off without being deleted, how a divider is drawn before
it is attached, and how a probe is carried on a curve that changes nothing. Such
a chain is topologically a baffle whose two sides are not separated: the face
walks out along it and back, so the plan carries an atom for each direction even
though both name the same face, which is what lets carving follow the rim round
the free tip and lets a probe read either side. Carving leaves any slit - either
kind - out of the cavity polygon and recovers it into the triangulation
afterwards, because a boundary that walks out and back encloses no area and so
has no orientation to be sorted by; only the tail differs, a separated slit
being cut apart and a transmitting one only labelled. Every reader of that list asks
whether some atom matches rather than summing over it, so the pair costs nothing
elsewhere. A separator only receives the material chosen while drawing it if it
encloses a face there and then; a face enclosed later inherits the region it was
cut out of.

An open curve belongs to one face, and the editor reads which one from the
curve itself: the faces sampled along the drawn path, falling back to the sides
the attachments named and then to the only face the two ends share. A click on a
boundary names the boundary, not a side of it - which side it reports follows
from the pixel the pointer landed on, and near a breakpoint that is the far side
often enough to refuse ordinary work. Attachments therefore offer every face
they could belong to, and the path settles which one they do.

The unified topology path has its own full-rebuild baseline. `TopologyMeshPlan`
supplies directed face cycles, stable curve/span labels, and snapshot-local sector
trace IDs; the triangulator no longer infers region ownership from object classes.
Transmitting sides share the same constrained vertex chain. Separated free or
attached baffles are recovered into the face mesh and cut into the exact trace
sectors, including distinct coincident vertices at an outer attachment. At a
branched separated junction, recovery first installs every incident run; a final
fan pass crosses transmitting edges, stops at separated edges, and duplicates the
junction vertex once per compiled sector trace. An
unchanged plan reuses its mesh, and changing only a boundary law does not remesh.
Reuse carries the mesh's trace ids forward, so it holds only while both plans
name the same traces. The arrangement issues one id per sector, so switching a
span between transmitting and separated renumbers every trace from there on even
when the atoms come out identical - which they do when the far face is excluded
and the span is walled either way. The atoms line the two numberings up, since
the same boundary in the same place ends at the same two topological points, and
the reused mesh is rewritten through that map or rebuilt when no such map exists.
A slit - a separated span whose two sides face the same face - is left out of
the polygon and cut back in after the face is triangulated, so removing it may
break the face cycle it sits in into several closed stretches: a slit bridging
two holes, joining a hole to the outer boundary, or meeting itself is walked
twice by a cycle that runs through both of the loops it joins. Each stretch
becomes its own polygon, and outer versus hole follows the orientation rather
than the order, counter-clockwise being the outer boundary, since such a split
can produce one of each from the face's first cycle. A stretch that leaves a
junction through one sector and returns through another closes on a different
trace at the same point; the two are one mesh vertex while the face is
triangulated, and the final fan pass separates the sectors again.
`TopologyMeshingJob` runs the full baseline cooperatively: bridge search, ear
clipping, legalization, refinement, separated-curve recovery, and verification
are explicit phases, and changing the caller work slice does not change the
published mesh. The two sides of a separated span between two active faces are
distinct chains that must subdivide identically; chain expansion computes their
pieces from the lower parameter upwards for both, and every midpoint split of a
boundary edge also splits the partner edge at the same parameter.

Every plan difference other than a changed outer rectangle, a resolution change
or a requested rebuild is a repair by carving (`TopologyCarveJob`). The plan is a
set of straight atoms, and only the atoms that differ matter to the mesh. Two
atoms are the same when their label, separated flag, parameter range and
endpoints agree; trace ids are reissued by every compile and faces and regions
belong to the triangles, so a face that only changes its material or its id
keeps every atom. Triangles incident to a changed old atom, triangles a changed
new atom passes through, one more ring, and tiny kept islands are removed. The
kept remainder is flood-filled across unconstrained edges; each component lies in
one face of the new topology, so one face lookup relabels it or, for an excluded
face, removes it. A separated curve that a removed triangle touches is rebuilt
whole, so slit recovery always sees complete runs, and a junction whose kept
atoms disagree about its sectors has every atom meeting there rebuilt; the
selection repeats until both sets are stable. Kept atoms' endpoints receive their
new trace ids through the kept boundary edges, changed atoms are expanded with
the mesher's chain expansion, and the rim edges of the removed triangles plus the
new chains are walked into cavity cycles, counter-clockwise ones being
components and clockwise ones holes. The meshing job then resumes at its bridge
state with the imported triangles frozen: legalization, refinement and splits
skip anything that would change one, so the kept part comes out exactly as it
went in, and an element whose circumcenter falls outside the cavity is left as
it is rather than split at its centroid. Refinement and chain subdivision in
the cavity work towards, per removed triangle, the coarser of the edge length
adaptation *requested* there and the edge length the triangle had, capped by the
meshing target. The request is a ceiling and the existing density the floor, for
two reasons. Reading measured sizes back as targets made repeated repairs of one
curve refine the mesh without bound: a refill has to meet frozen rim vertices and
the boundary's own chords with elements smaller than the target, and each repair
took the minimum again. And refining a frozen cavity finer than its rim is
unsafe: the cavity's initial triangulation spans nearly collinear rim vertices
with slivers that the fresh mesher would split away through its boundary edges,
but rim edges can be neither split nor flipped, so refinement pressure leaves
them in the mesh. The indicator's targets are steps from the current size, not
final sizes, so the floor also keeps a repair from out-refining what adaptation
has reached. Refill triangles inherit the request beneath them, ground a moved
hole uncovers has none, and a mesh no adaptation has touched refills at the
meshing target; the application passes its adaptation switch to the carve, and
with it off the band returns to the target regardless of stale requests. A carve
verifies its refill: an inserted element below half the mesher's minimum angle,
or half the worst angle the repaired mesh already had, is a defect, and the carve
fails with the count, the worst angle and its place rather than hand the solver
a collapsed timestep. A refill under the floor carves again one ring wider, up to
six extra rings: the elements beside the frozen rim cannot be refined, and the
floor sits close enough to what a narrow cavity reaches that the refill's order
decides it. Only when the widest cavity still fails does the runtime fall back to
the full rebuild, and the panel shows that message. The mesher's capacity caps bound what a repair adds, not what
it inherits, since an adapted mesh may already exceed them. There is no motion
cap and no patch cap; a
carve that fails falls back to the full rebuild with the reason attached to the
candidate. Because coarsening merges arrangement segments but never splits one,
an outer wall is a single atom per side and a wall attachment move rebuilds the
whole wall band.

Application preparation binds these objects with a `TopologyToken` containing the
document and topology revisions. `AcceptedTopology` owns the authored scene,
compiled arrangement, and mesh plan behind shared immutable pointers.
`TopologyPreparationJob` carries that bundle through cooperative meshing, quadratic
assembly, solution-transfer construction, cooperative volume-source compilation,
ordinary probe stencils, and far-field compilation. A ready candidate does not
replace the active runtime: the caller first uploads it and then acknowledges the
same token through `TopologyRuntime::commit_ready`. Upload rejection, preparation
failure, supersession, or a stale token leaves the previous runtime untouched.
Document-only changes to point sources, probes, and far-field settings preserve the
topology token and reuse the exact mesh and operator. Material and boundary-law
changes retain the mesh but assemble a new operator; coordinate and graph changes
carve the active mesh, adapted or not, in a Repairing phase, assemble a new
operator, and carry the field across a transfer that copies every node outside
the band exactly. The prepared topology carries the carve report, or the reason a
carve fell back to the full rebuild, for the Performance panel.

The enriched-quadratic CPU operator has a topology-plan assembly entry point.
Materials and local frames come from the region library keyed by each triangle's
`RegionId`; outer segments and curve traces resolve their owning region and law
through the plan's parameter intervals. Transmitting labels verify two-sided
adjacency and add no boundary term. Separated labels assemble the selected
left/right condition, while a thin gap pairs matching curve/span parameter ranges
and adds a symmetric spring between the two trace DOFs. The same face-condition
routine is shared with legacy assembly, so impedance, prescribed data, and the
second-order auxiliary term retain their numerical definitions. Plan revisions
that change only laws may rebuild the operator on the existing mesh; the operator
retains the mesh's revisions for upload and transfer compatibility.

GPU node packing does not encode a bounded list of incident regions. Point and
pulse stencils are filtered on the host, and each packed node carries one boolean
for membership in the current continuous-source region so transfer-time
acceleration can be reconstructed. Moving that source between regions replaces
the membership buffer together with its weights. This admits arbitrary-degree
material junctions without another storage binding. The upload/handoff boundary
therefore accepts topology-plan meshes and operators. Quadratic solution transfer
also consumes the unified mesh lineage: separated nodes prefer source elements on
the same stable curve side, and matching snapshot trace IDs narrow coincident
junction candidates to the same angular sector. Volume-source compilation also
consumes the topology plan directly. It validates carriers against active face
assignments and evaluates profiles and mass density in the assigned region's
orthonormal material frame. The resumable job owns its material/source snapshot,
so editor changes cannot alter an in-flight result. Shared nodes accumulate every
incident driven region; the GPU keeps the existing forcing-weight binding by
storing a fixed node header followed by sparse channel/weight pairs. This removes
the old two-source junction limit without making every node carry the maximum 33
source channels. Scene and topology paths use one material-library evaluator,
including the mechanical/EM coefficient conversion. Core point, line-sample,
boundary-side, disk, and region probe stencils also accept the topology plan and
material model directly. Production probe targets use stable topology span/side
references and the same transaction token as the displayed mesh.

The residual-based AMR estimator has a topology entry point with the same
cooperative work phases as the scene path. Its owned plan/model snapshot resolves
outer laws by side and parameter interval, skips transmitting curve traces as
interior edges, evaluates separated left/right laws, and pairs thin-gap traces by
stable curve/span plus parameter range. Gradient recovery remains keyed by mesh
vertex and `RegionId`, so a shared multi-region junction cannot average fluxes from
different material sectors. The resulting size field uses the triangle's explicit
region for interpolation. Fixed-geometry mesh adaptation also consumes an owned
topology plan. It validates the existing mesh against the plan before changing it,
pins every sampled endpoint and junction-sector trace, and restricts boundary
changes to AMR-created vertices inside one sampled plan segment. Transmitting
constraints remain shared, while two active sides of a separated constraint split
and collapse atomically by curve/span/parameter identity. Every pass stamps each
triangle with the size the field asks for where it lies, read from the finished
mesh. Refinement an adaptation added survives a repair outside the carved band,
the band itself is refilled no finer than it was and no finer than those
requests, and a refilled band is ordinary mesh to the next pass, which refines
or collapses it as the field asks; the application uses the unified topology
path end to end.

The static-linear AMR controller keeps a canonical-energy peak across ordinary
mesh and solver-generation handoffs and resets it only when a fresh zero field is
accepted. Below `10⁻⁴` of that peak energy, relative residual normalization is
dormant: element error indicators become coarsening targets and the reported
whole-field relative error is zero. Wavelength and configured maximum-element
limits are evaluated independently and remain binding. An aligned full snapshot
at a resident-filter cadence boundary is deferred until the next ordinary solver
endpoint because the filter's zero-time lane flip does not provide the previous
`dt` endpoint required by the temporal residual.

Every full canonical state snapshot carries a metadata word in the same GPU
buffer copy: accepted lane and absolute accepted step. AMR and energy decode the
state with that word rather than pairing it with the separately arriving
continuous control readback. The latter remains appropriate for live status, but
cannot identify the lane or time of an asynchronous state snapshot.

On a time-driven generation the accepted material runtime bank follows that
word in the same buffer, three words per material, republished by whichever
commit wrote the state around it. It travels with the state for the same
reason the metadata word does, and for a sharper one: a Switch origin is
stamped at a commit boundary and a carrier is re-anchored at one, so a
consumer reporting the power a driven material pumps into the field cannot
reconstruct either from the clock. The host adopts those anchors onto the
operator's own material set, taking IDs and names from compilation and only
the runtime values from the solver. Suppressing the bank in a test left the
reported pump power 41% wrong and the energy split 1.2% wrong after a
Switch.

The overlay draws all accepted triangle edges, emphasizes boundary labels, colors
elements below 15° amber, and reports counts and extrema. A meshing failure is a
structured diagnostic and never changes the draft, accepted geometry, or history.
The current bridge search is deliberately simple and deterministic. Difficult
valid arrangements may return a topology or capacity error rather than attempting
unbounded recovery.

## Production canonical evolution model

The production linear core advances direct physical state

```text
Qdot = -orientation C^T W J b + integrated sources
bdot =  orientation C u,                 u = Q / M
```

with endpoint/midpoint kick-drift-kick composition. Fixed primary and
complementary loss, prescribed exchange, thin-gap jump history, first-order
outgoing impedance and the passive nonlocal three-state second-order boundary all
participate in the same accepted/candidate transaction. The paired grid filter,
pulses, maintenance and linear-law events use that global acceptance boundary as
well, and so does the flux maintenance that takes away the stationary part of
`b` a handoff's L2 projection leaves: inert, it is the same at every step of its
generation, so the host solves for it from a readback (`CanonicalStationaryFluxJob`)
and the event subtracts it whenever it lands. Its fixed-cadence production filter is resident in the solver command
stream; authored pulses and edits remain host-queued events. A rejected step or
event leaves accepted physical state and its clock unchanged.

The GPU manifest stays within eight storage bindings and owns explicit accepted
and candidate lanes for `Q`, `b`, physical auxiliaries, force caches, energy
accounting and the bounded epoch clock. A fixed generation without
complementary loss keeps each node's `Cᵀ b` in its force cache and advances
it beside `b`, `F += h K u`; every sixteenth step the drift sets it from the
accepted flux instead, so the two integrations cannot round apart: left to
themselves in f32 they did, and a reflecting box's total of `Q` integrated
the walk (C9, 2026-11-14). The rebuild costs 1.3% of a step on the M1 Max.
Every topology/material generation is
prepared while the current one evolves, maps the latest accepted direct state and
physical histories on GPU, validates the complete target, then switches all
resources together. Upload and asynchronous admission do not freeze the source:
the transfer records its exact absolute and epoch-local snapshot steps, subsequent
requests keep the source display live, and the admitted target consumes that short
step backlog from the transferred clock. A rejected target leaves the continuing
source authoritative. The [material-law Stage 4](spikes/funfern-material-laws-stage4-report.md),
[Stage 5](spikes/funfern-material-laws-stage5-report.md) and
[Stage 6](spikes/funfern-material-laws-stage6-report.md) reports contain the equations,
layouts, transfer contracts and measured acceptance results. Which laws a material
can carry, what each does to a wave and which of them run today is the
[material law catalogue](material-law-catalogue.md); its slot IDs are the names
the preset selector and the engineering log use.

### Time-driven and field-dependent media

A material's two constitutive rows each carry a `CoefficientLaw`: a field
response (linear, Kerr, saturable), a time drive (pump, time crystal, travelling
modulation), a Switch alternate and a divide flag. A coefficient is
`c₀(x)·ḡ(|field|)·d(t)·s(t)`. The mass row reads the primary field and the
other row the magnitude of the complementary field. The Mechanical stiffness
row's law multiplies the reciprocal stiffness `s₀ = 1/k₀`, so it divides `k`.
The Hamiltonian stays separable, so the kick-drift-kick split is unchanged.
Only `U = P⁻¹(Q)` and `v(b)` become inverses, solved per stage by a
safeguarded, bracketed Newton at a declared tolerance (`8ε` in f64, `4ε₃₂` on
the device). A solve outside its domain fails the step and leaves the accepted
state unchanged.

The shaders take no sine or cosine from WGSL. Its builtins are promised only to
2⁻¹¹ absolute, and a conformant device can be that coarse: SwiftShader's are
1.9e-4 off everywhere, which put a harmonically driven field 2e-4 off the
reference where Metal's 4e-7 kept it at 7e-7. Every shader that needs them
carries one block of `portable_sin_cos`, `portable_sin`, `portable_cos` and
`reduced_phase`, built from multiply-adds alone - a three-part reduction by
π/2 through `fma`, which fast math cannot fold, and single-precision minimax
polynomials - good to about 1e-7 to ten thousand radians on any device. A test
holds the copies identical and the builtins out, and the browser's shader spec
measures the block on the page's device.

This gives up the GPU's special-function units on purpose. A builtin is one or
two of their instructions and the block about twenty multiply-adds, but the
canonical step is bound by memory, not arithmetic: on the M1 Max the driven
step costs 0.3% more for it and the sine-Gordon step, which takes two of the
calls per node a stage, 1.9%. Many calls repeat across nodes - a pump's or a
time crystal's carrier is its material's, a harmonic source's phase is the
source's - yet each is made in place rather than once a stage, since handing
the values on through memory would add to the traffic the step is bound by,
for a saving the measurement does not show. Accuracy is chosen over the
hardware's speed in every shader alike, so every device computes the same
arithmetic: Metal and SwiftShader read the same errors at the same arguments.

The laws compile into a `CanonicalTemporalWaveOperator` over the same base as
the fixed operator, which the application assembles from the law-stripped
model. Every coefficient is evaluated at its own stage instant. Between TM
and TE a named loss channel (electric, magnetic) follows its physical field; a
switch between Mechanical and either electromagnetic skin carries each by its
role, the primary field's channel to the other skin's primary field, as legacy
`damping` crossed. A version-22 file's legacy `damping` opens as the
channel on the primary field. The timestep ceiling covers the whole coefficient
trajectory: each row's lowest tangent factor over every drive phase, Switch
state and admitted amplitude.

A drive can be gated. A `PulseTrain` beside it on the law, the envelope, start
and repeat a pulsed signal has, makes its multiplier `1 + e(τ)·(d − 1)`. The
carrier counts from each pulse's centre, so every pulse of a train is the same
and none has a running carrier to keep, and between pulses the coefficient is
exactly its base. Every envelope stays within ±1, so a gated drive never leaves
the range its carrier sweeps ungated: the timestep ceiling and every admission
taken over that range hold as they are, and the temporal work adds only the
envelope's own rate by the product rule. At 0 Hz a gated pump is a temporal
slab, `1 + d·e`.

On the device, laws are records beside the node and sample tables, and runtime
phases and Switch states live in a bank carried with the state snapshot. A
material's runtime record also holds one gate window per lane after its two
slots, and a record's flags say whether its drive is gated and under which
envelope. Like a pulse's, a gate's start is held against the epoch origin and
moved at each rebase and handoff. A gate is authored, not stamped at a commit,
so it is not in the published bank; the live temporal-law patch refuses a
generation holding one, and the application takes a new generation for every
material edit anyway, a Fire included.
- **Clock:** the epoch-local time is `step count × dt` in f32, formed each
  step, never a running sum.
  - **Origins in whole seconds.** The epoch origin is whole seconds in its
    first f32 and the fraction, in [0, 1), in its second (`split_f64`). A
    rebase, within 256 s, and a handoff move it on by `advance_origin`: the
    local time's whole seconds added to whole seconds, exactly, and its
    fraction to the fraction, `floor` carrying the rest.
  - **Why not a compensated sum.** That replaced a compensated sum, which
    recovered its rounding by cancellation. Metal's fast math folded the
    rounding to zero: a rebase 36 hours in kept only the rounded sum, 3.5e-3 s
    short, and the clock drifted by up to half of f32's spacing at its
    absolute time each epoch. Guarded by a product with a 1 the compiler could
    not see, it still lost the rounding in Chrome's transfer (fixed
    2026-10-18).
  - **Differences of two times** are taken part by part: the handoff's delay
    from the origins' parts and the old local time, a live pulse's start from
    its pair less the origin's. The coarse difference passes through
    `opaque_one`, so fast math cannot sum the parts first.
  - **Handoff candidates.** A handoff's candidate is packed against the time
    the run had reached when it was prepared. The device moves each drive the
    new generation starts on by the delay since, a phase step `ω × delay` in
    f32. Packed against zero, the delay was the run's whole age, and a drive
    started 36 hours in landed 0.02 to 0.05 rad off (fixed 2026-10-18).
  - **Driven candidates.** A driven candidate's state is built at rest at its
    clock's own time, which the transfer then replaces. Built at zero, its
    state and clock stopped sharing a boundary once the clock started at the
    running time, and every driven handoff was refused once a run had
    advanced (fixed 2026-10-20).
  - **Drives a handoff starts.** A harmonic source or flux that a handoff
    starts begins at rest at the handoff instant, its carrier at its own
    phase there: `start_drive`, the stage-6 rule.
    - The host packs a rate anchor for a generation installed afresh: the
      drive's authored integral at the candidate's origin. The transfer drops
      it for a drive it starts. Kept, a candidate packed against the running
      time started at the integral reached by its preparation, a steady rate
      the walls trapped (fixed 2026-10-20).
    - The f64 side of the rule is `CanonicalForcing::handed_on`. It carries on
      unchanged what the old generation ran, and refuses a harmonic drive
      carried with new parameters, the one case it does not model yet.
  - **Late in an epoch.** The local time is one f32 near 256 s, 3e-5 s apart,
    and drive phases carry about 1e-4 rad from it.
- **Loss:** a lossy time-driven generation carries one loss record per
  coefficient record, in a block of its own. Each loss stage reads the rate at
  its half-interval's midpoint: a node's is its materials' rates weighed by
  the masses in force, a sample's its own. Lost energy is charged at the
  stores in force. A live law patch that would change a loss record is
  refused and takes a new generation.
- **Grid filter:** runs on every composition the stepper admits. A time-driven
  generation first freezes each site's map at the event instant (`m⁻¹(t)` or
  the tangent inverse at nodes, secant and radial tangent at samples). On a
  field-dependent generation a candidate that would add energy is skipped,
  not faulted. Each node's reach `1/Λ̃` is compiled with the generation
  (`grid_filter_reach`) over everything its maps can do, and packed in the
  node record; a wave is damped by its share of its own rows' ceiling, not
  the stiffest row's anywhere on the mesh.
- **Consumers:** probes, the area readout and the AMR estimator read fields
  through the same inverses. The area readout splits each node's stored
  energy over its materials as `Σ m_c (ḡ_c U² − G_c)`, and the size rule
  divides its wavelength floor by the primary row's tangent at the field
  envelope. It also resolves, element by element, the odd harmonics of the
  carrier that the coefficient's swing `(c(A) − c(0)) / (c(A) + c(0))` makes,
  counted down to 1% of the carrier. Of a drive, the size rule resolves only
  the spatial pattern a travelling one writes into the coefficients; the
  sidebands a drive mixes into the field are left to the estimate.

The per-stage reports in `docs/spikes/funfern-material-laws-stage{7,8,9,10}-report.md`
hold the measurements.

## Legacy scalar evolution model

The following centered scalar formulation is retained on the CPU as a numerical
comparison path and as historical context for older fixtures. It is not selected
by any production skin after the canonical Stage 6 cutover, and its f32 device
kernel was removed on 2026-09-29.

Use a dimensionless scalar model

```text
m(x) u_tt + d(x) u_t - div(a(x) grad(u)) = f
m > 0, a > 0, d >= 0
```

The implemented operator uses linear triangular FEM with row-wise CSR stiffness,
lumped mass, and lumped damping. Reflecting outer and obstacle boundaries are the
natural Neumann condition, so all mesh vertices remain DOFs. The centered update is

```text
(M + dt D/2) u[n+1] = (2M - dt² K) u[n] - (M - dt D/2) u[n-1] + dt² f[n]
```

It is second order for zero damping and treats diagonal damping symmetrically. A
Gershgorin bound on `M^-1 K` supplies `dt_max = 2/sqrt(bound)`; the app uses 90%
of that bound. Quadratic assembly rejects a bound that is numerically absurd
relative to the mesh's shortest edge and fastest material wave speed, preventing
a near-degenerate element from silently reducing the timestep by many orders of
magnitude. The f64 CPU implementation is the reference and conserves the scheme's
discrete half-step energy to roundoff in the undamped test.

Both stiffness operators are applied in difference form, `Σ_j K_ij (u_j - u_i)`.
Every assembled row sums to zero in exact arithmetic, so the two forms agree, but
only the difference form is exactly zero on a constant field once the rows have
been rounded. On the removed f32 device kernel the plain row product left a
residual of about `1e-7` relative that acted as a permanent force on the free
constant mode of a reflecting cavity and grew a uniform offset quadratically in
time; Dirichlet walls pin that mode, which is why they seemed immune. A row-sum
test covers every assembly path.
The operator, state, sources, and controls use Bevy's render-world buffers and its
existing wgpu device. State remains GPU-resident; asynchronous primary readback
supplies the egui field colors, while lower-cadence full snapshots supply the
canonical energy and AMR diagnostics. A snapshot's energy and its field laws'
strengths are read over frames, a range of nodes and samples at a time in the
frame's cooperative share (`CanonicalEnergyReading`, `EnergyJob`), with the
same sums in the same order as the one-pass readouts. Vector arrows use a separate compact
display-rate consumer: the CPU chooses one stencil per cell of a quantized,
world-origin-anchored lattice covering the view plus a one-cell apron. Panning
therefore translates the existing interior arrows with the scene and rebuilds
only when a view edge crosses a world cell; zoom changes density only at the
lattice's scale thresholds. The streamline style builds its finer cell-centre
lattice for the same consumer, locating each centre among the elements whose
bounding boxes cover its cell. The GPU samples complementary field and energy flow
after each rendered solver batch, and only the arrow records cross back. Each readback
carries a GPU-written step marker and compensated two-f32 absolute time. Stale
asynchronous results cannot be mistaken for a newer level, and presentation
filters retain their physical decay across timestep-changing handoffs. Camera
changes coalesce behind at most one in-flight sampling-lattice replacement; the
last completed world-space lattice remains drawable and is reprojected during
pan/zoom or a mesh handoff until its replacement has actually arrived.
Continuous buffer readback is the application's own (`paced_readback`), not
Bevy's `Readback`: a readback entity names a buffer or a range of one, the render
world claims one of at most three slots per entity and a pooled staging buffer,
encodes the copy after the frame's rendering, maps it once the frame is
submitted, and the next extraction triggers the completion event on the main
world and frees the slot. A map that fails - the device lost - frees the slot
and delivers nothing, where Bevy's mapping panicked inside the render schedule,
so a lost device reaches the render error handler instead. Requested full-state
snapshots map their own buffer the same tolerant way, while handoff admission
polls its pending marker through the same bounded gate until the transfer
pipeline has run. Independently, the host request
clock and render-world encoded clock stay within one 64-step interactive batch of
the last GPU-completed boundary. A slow or background-throttled GPU therefore
loses obsolete wall-time catch-up and reports a speed shortfall instead of
accumulating unbounded command buffers and staging resources.
The wave layout already occupies WebGPU's portable eight-storage-binding budget.
Volume-source weights therefore share the existing point/pulse forcing-weight
buffer. Each DOF has a compact header containing point/pulse weights plus an
offset/count into packed pairs that follow the headers; only nodes touching a
driven region consume pair records. Point, volume, and boundary drives use one
fixed-size GPU signal record with reserved space for later waveform parameters;
the volume signal table shares the existing forcing buffer. No second wgpu device
or extra storage binding is needed.

Point probes compile seven-node primary interpolation plus the six independent
complementary samples of the containing element. A dedicated canonical compute
pipeline samples `u=Q/M`, its accepted endpoint rate, `c=B^-1 b`, canonical energy
density and `orientation*u*R*c` flow at uniform accepted-step intervals. The rate
is the backward difference across the step, `(u_n − u_{n−1})/Δt`, which stands half a
step before the stamp it shares with the field: against `u̇` at that stamp it reads
`ωΔt/2` off, 3.7e-2 for 2 Hz at the default step, and half a step back within the
difference's own second-order error. Plotted, the rate is half a step late, under
the record spacing at every preset. Mechanical
and EM skins expose the same quantities with presentation-appropriate names. The
bounded time-stamped ring has its own portable layout. Host history survives an
ordinary remesh/AMR handoff only when probe identity, skin and canonical semantics
still match; skin changes, reset and fresh scene loads clear it. Locations on
duplicated or material-interface traces are inactive until moved away because
their pointwise physical side is ambiguous.

Straight line and geometry-attached boundary probes use their own bounded
five-binding compute recorder. Sampling
presets pair 32/64/128 uniformly spaced enriched-quadratic stencils with 30/60/120
samples per simulated second; all line probes share a 512-point document budget and
a 64-frame GPU ring. Each valid point records primary field/rate, complementary
magnitude, local canonical energy density and directed flow. Normal flow is
`orientation*u*(R c) dot n`, where `n` is the left normal of the ordered
start-to-end segment for free lines. Boundary probes compile directly from
mesh boundary labels and parameter intervals, select one explicit physical trace,
and carry an outward normal per sample. They store a contiguous spline-span run,
follow topology edits by best-overlap remapping, and retain their probe ID through
solver handoffs. A line compiles whole or not at all: one sample outside the domain
or on a two-trace boundary fails the probe, which reads red with its reason. The
recorder and the readouts still carry NaN gaps, the trapezoidal aggregates
integrating only adjacent valid samples and reporting their covered fraction, but
no compiled line reaches them today. Line
definitions survive history, files, links, and recovery while trace data remains
transient like point-probe history.

Mechanical line readouts form a 3×3 quantity/representation matrix: field, signed
normal energy flux, and energy may each be shown versus arclength, as a
time/arclength waterfall, or as an arclength integral versus time. EM readouts add
transverse-field magnitude and relabel directed flux as normal Poynting flux. A
compact checkbox menu controls the combinations and starts with four views active.
Every active view shares the same time window.
Horizontal dragging pans time traces; vertical dragging pans waterfalls along their
vertical time axis.

Area probes compile either a free disk or one stable material region into compact
clipped element contributions. Region targets integrate complete mesh triangles;
disk targets clip each triangle against a bounded, world-space approximation of the
circle before applying a degree-six triangle rule. Each contribution uploads the
canonical primary and six-sample complementary interpolation required by the shared
physical quadrature. A first compute dispatch evaluates its primary integral/RMS,
complementary-field RMS, canonical energy and area; a second dispatch reduces the
probe's contiguous contributions to
one compact ring record. Readback size therefore depends on the 16-probe, 2048-frame
ring rather than mesh density. The recorder runs at most 120 samples per simulated
second and limits one compiled set to 200,000 element contributions. CPU and GPU
paths report mean and RMS primary field, mean energy density, total energy, covered
area, geometric coverage and RMS in-plane complementary-field magnitude.

Field statistics come from the smooth twelve-point rule, but the reported energy
does not. It is the solver's own discrete energy restricted to the covered
elements: each node's lumped energy apportioned by that element's share of the
node's mass, plus the element's sample energies, scaled by the piece's covered
fraction of its parent. A probe covering every face therefore reports exactly
the bulk energy in the diagnostics panel and the accounting lanes, which an
integral of a pointwise density cannot do, because the primary energy the solver
conserves is mass-lumped. The price is that a partly covered element contributes
in proportion to its area rather than exactly, which shows only at the clipped
rim of a disk.
Definitions and host histories survive ordinary
solver handoffs; stencils rebuild for each committed mesh.

The singleton far-field monitor derives a counterclockwise rectangular contour from
the outer domain and a document-level inset. It uses 256 equal-arclength midpoint
samples with outward normals and accepts the configuration only when the contour
encloses all modeled boundaries and every sample lies in the same lossless
exterior region. The topology compiler derives that exterior from outer-boundary
face ownership, requires exactly one exterior face, and checks every compiled curve
segment against the inset shell. The exterior material must be uniform, isotropic,
lossless, and free of region sources; a localized point source must lie inside the
contour. Spatial or driven materials remain valid in fully enclosed faces. The
legacy path checks adaptively subdivided periodic and open spline traces with the
same fixed world-space margin. Both paths deliberately ignore control polygons
because their hull may extend beyond a fully enclosed curve.
For exterior speed `c`, the canonical GPU records each contour frame centred on
the step it is taken over: direct `u=Q/M` and `grad(u) dot n`, each the mean of
the step's two accepted lanes, and the backward difference of `u` across it, all
three stamped half a step back. Frames stamped at the step's end paired the
gradient with a rate half a step older, which left an outgoing wave's
contribution from the contour's far side uncancelled by about `ωΔt/2` and moved
a pattern's intensity by 4% at 1 Hz and 10% at 3 Hz at the default step (fixed
2026-10-18).

Every far-field time is a stamp in two parts, as a probe record's is, and every
difference of two is taken part by part, the coarse difference kept apart from
the fine one. Recorder passes come every quarter period, and a pass records a
frame once its stamp stands a period, 1/60 s, past the ring's newest frame's, into
the slot after it. One single-thread dispatch decides and another moves the ring
on, around the sampling and the projection, so no thread reads a slot while it
changes. The ring is keyed to its own count, held in its own state, so a new mesh
or step keeps writing after the frames it inherits, a period on, and nothing reads
the absolute time. A
projection evaluates 96 directions from its frame's stamp: each contour point's
retarded time is found by bisection over the frames by age, and the directional
Huygens integrand `grad(u) dot n - (n dot d) u_t / c` is interpolated between the
two about it. A directional record is the amplitude, the far time's stamp and a
validity flag; the host forms the intensity and the far time in f64. Summed into
one f32, the stamps and their differences kept f32's spacing at the run's absolute
time, 2e-3 s after ten hours, and past 36 hours a time could not tell one 1/60 s
bucket from the next (fixed 2026-10-18). The observation timestamp is delayed by
the largest contour projection, so every direction refers to the same far time.
The 512-frame raw ring must span the full propagation-delay range; an
explicit configuration error replaces truncated output when it cannot.

Only the compact 96-direction, 512-frame ring is read back. Its host history stays
continuous across remesh and AMR generations when the inset and background wave
speed remain compatible. The readout shares the other probes' time-navigation
semantics across a direction/time waterfall, normalized 40 dB instantaneous and
visible-window-averaged polar patterns, and radiated power versus time. The power
trace is the directional intensity integrated over observation angle, so it remains
a relative nondimensional quantity rather than an absolutely calibrated flux. The
contour is derived display state, not selectable geometry, and its visibility has an
independent View toggle.

The previous h≈0.16 overlay was an editor preview. Wave benchmarks start with
h≤0.04 and h≤0.02, corresponding to 10 and 20 maximum-edge lengths per reference
wavelength 0.4 (five wavelengths across the box). P1 has one scalar spatial DOF
per vertex before essential boundary elimination; reflecting Neumann boundaries
retain all vertices. Resolution relative to wavelength is only a starting point:
phase error accumulates with propagation distance and must be measured. Use
analytic reflecting-box modes, e.g. cos(10π(x+1)/2) with the matching temporal
frequency at c=1, and compare over one and five box crossing times. Vary timestep
independently. Obstacle cases subsequently need a sufficiently refined reference
and a stated source bandwidth.

The measured P1 baseline confirms material dispersion. At 0.225 of the
conservative timestep, h=0.04 accumulates about 0.96 rad of phase error over five
box crossings; h=0.02 accumulates about 0.24 rad. Temporal halving changes these
figures only slightly, so spatial error dominates.

The selected higher-order candidate is the seven-node enriched quadratic triangle
`P2 + span(27 λ0 λ1 λ2)`. Vertex, edge-midpoint, and centroid quadrature weights are
respectively 1/20, 2/15, and 9/20 of element area, producing a positive diagonal
mass. Shared edge nodes remain conforming and each element owns its centroid node.
The formulation and positive nodal quadrature follow the [TUM analysis of
higher-order mass-lumped triangular elements](https://mediatum.ub.tum.de/doc/1452928/376222.pdf).
The stiffness uses a separate symmetric six-point rule exact through degree four,
which exactly integrates products of the enriched basis gradients.

At parent h=0.08, this reference has 9,215 DOFs and accumulates 0.00519 rad phase
error at t≈10, compared with 0.238 rad for 25,218-DOF P1 at h=0.02. Estimated GPU
buffers are 1.15 MiB versus 2.20 MiB; measured f64 CPU throughput is 8.61 versus
3.61 simulated seconds per wall second on Apple M1 Max. Halving the timestep moves
the quadratic phase error to 0.00818 rad, exposing some cancellation between
spatial and temporal dispersion at the larger step. Keep both refinements in
comparisons. The finer parent-h=0.04 quadratic case reaches roughly 0.0005 rad
phase error, but its 37,443 DOFs, 4.70 MiB estimate, smaller timestep, and dense
element rows reduce CPU throughput to about one simulated second per wall second.

The production application now uses this enriched quadratic operator at parent
h=0.08 by default. The CSR gather evolution is independent of element degree; GPU
node data includes the parent vertices, shared edge midpoints, and element bubble
centroids. Field display splits each parent triangle into six visual triangles so
all seven coefficients contribute. Canonical transaction transfer locates target
primary support in source parent triangles for bounded conservative `Q` mapping,
and reconstructs the six complementary samples in physical coordinates. Ordinary
higher-degree triangular Lagrange bases must not inherit P1 lumping. Report mesh
preparation, operator preparation, display time, and stepping throughput separately,
with DOFs, memory, timestep, and phase/amplitude error.

The solver is paced to a persisted ceiling on simulated seconds per wall second
rather than to real time: the wall-clock time a frame took is scaled by that
ceiling before being spent at one time step a substep, so half the speed asks for
half the substeps. Below a ceiling of one time step per frame budget that count
floors to zero on most frames and the picture judders, so beneath that point the
step itself shrinks to `PACING_FRAME_SECONDS` times the ceiling and every frame
gets one. Shrinking is always safe — the mesh's figure is a stability limit, an
upper bound — and the step never goes above it. A ceiling that wants a different
step republishes the scene unchanged, so the preparation reuses the plan, the
mesh and the operator and the field crosses on the identity transfer; that is the
same path an adaptation handoff takes, which already changes the step on nearly
every run. At most `MAX_STEPS_PER_FRAME` are requested in a frame and the
leftover is capped at one frame's worth, so unspent time is dropped rather than
queued into a backlog that never drains — which is also why asking for more than
a scene can afford falls short instead of running away. The reached rate is
reported beside the ceiling, read from a held best rather than the raw windowed
measurement, because that measurement dips to about three quarters whenever a
handoff withholds stepping inside its window; comparing it directly would report
a shortfall on scenes that are keeping up perfectly well. Pulse injection is an
accepted `Q` increment and remains an initial-condition action rather than a time
signal. Version-22 point and volume sources author acceleration waveforms; the
canonical forcing path uses their zero-initial-rate analytic antiderivative and
the immutable generation reference mass. A pulsed source is imposed directly. The default frequency is 2.5 cycles per
dimensionless time, corresponding to wavelength 0.4 at wave speed one.

The accepted canonical generation keeps running while a replacement is prepared.
Invalid drafts do not alter it. Reset is explicit; accepted geometry edits carry
the direct field and physical histories through the transaction lifecycle below.

## Transaction lifecycle

The implementation maintains an accepted simulation revision, at most one active
candidate, and the latest requested geometry revision.

1. Capture a candidate request and its accepted source-discretization revision.
2. Prepare geometry, mesh, connectivity, scalar comparison and canonical operators,
   boundary labels, direct-state/history transfer maps, forcing and timestep under
   a bounded work budget. Continue evolution on the accepted generation.
3. Validate the candidate. Preparation errors discard the candidate, not the
   accepted simulation.
4. At a complete timestep boundary, verify the transfer's source generation is
   still current and apply it to the latest accepted GPU `Q,b` and physical history.
5. Initialize or transfer auxiliary state as specified, enforce constraints, and
   validate the resulting state before activating it. Preserve old buffers until
   the candidate can safely become active.
6. Switch all accepted resources together, then schedule the latest outstanding
   request if necessary.

Not every document revision is a solver-generation replacement. Dependency
classification admits two narrower transactions on the current generation:

- measurement-only changes compile/adopt probe and far-field metadata without
  transferring state, packing a solver plan, draining steps, or changing the GPU
  generation;
- source-drive-only changes use a staged GPU table event and publish the CPU
  candidate only after that serial is accepted. This path requires unchanged
  spatial weights, prescribed data, drive count and timestep; it keeps the
  carrier running from its instantaneous phase, then steps it by the edit's
  change of authored phase, and preserves the integrated-rate anchor. A
  handoff that replaces an edited drive or pin does the same.
- source-weight changes with identical explicit structural support stage
  candidate weights in unused table lanes, validate them, and atomically promote
  weights and drive runtime together. Point-source support is its selected
  physical trace side, not the exact nonzero pattern of its Gaussian values, so
  underflow, motion, width and enable/disable edits do not manufacture layout
  changes. A changed structural support mask is not eligible for this event.

Spatial source support/layout, prescribed data, operator, mesh or timestep changes retain
the full lifecycle above. A narrow transaction that fails its dependency check
must fall back to a full candidate rather than partially updating accepted data.

Candidate mesh construction, scalar/canonical operator assembly, and scalar/vector/
physical-history transfer maps are resumable and yield under the frame's work
budget. Changed probe and far-field stencils are compiled as measurement work;
unchanged stencils survive revisions. The
native application packs the immutable GPU plan and transfer tables on a worker;
the accepted generation keeps running while that result is pending. GPU asset
serialization adopts the encoder's owned byte vectors rather than duplicating a
whole generation on the UI thread. The
accepted canonical generation continues until all previously requested steps have
been encoded. The application then pauses scheduling, dispatches transfer and
validation, and waits for one global accepted-generation commit before switching
mesh, operators, timestep, recorders and displayed state together. A rejected
candidate leaves the retained accepted buffers active.

Canonical reassembly fingerprints the exact sparse input to the second-order
outgoing trace eigensystem: trace-node order, impedance weights, and tangential
operator entries. If that signature is unchanged, the candidate retains the
accepted immutable modal system by shared ownership and skips the dense
eigensolve. Any signature difference takes the ordinary cooperative compile;
reuse is never inferred merely from an unchanged boundary-condition label.

The source mesh/operators remain fixed during candidate preparation; only their
state evolves. Transfer maps target that discretization, not a captured field
snapshot. Primary `Q` uses support-aware conservative seven-node interpolation and
bounded component correction. Complementary `b` reconstructs six physical-coordinate
samples locally through a uniform source-element index rather than scanning the
source mesh per sample. Thin-gap and outgoing maps transfer physical jump/trace histories,
not modal indices. The CPU locator uses a uniform spatial bin index rather than
testing every source triangle for every target node.

Coalesce pointer events. Do not restart all preparation on every event: useful
intermediate shapes may commit while a newer request waits. Obsolete or invalid
candidates may be discarded. Show proposed and accepted geometry separately so
latency is visible and understandable.

## State transfer and stability

Transfer integrated primary flux, independent complementary flux, physical boundary
histories, forcing runtime anchors, accounting and the exact accepted clock. Respect
time staggering; changing the timestep cannot reinterpret endpoint data. A target
node maps only through source support that contains it, so transfer does not cross
an excluded obstacle. Bounded local extension supplies new connected support;
disconnected new islands start at zero. Transfer is deliberately local and bounded,
not a claim of exact global energy conservation.

Legacy transfer for closed regions respects topological connectivity. Regions
joined through material interfaces form one transferable component, while a
two-sided wall separates its components even where old and new domains overlap
geometrically. Closed-wall sources use the same region membership.

Unified-topology transfer does not require target region IDs to exist in the
source. This lets a transmitting divider split one face into several assigned
regions, or let several faces merge, while field values follow geometric overlap.
Quadratic nodes on a separated curve carry its stable curve side; authored and
derived junction nodes additionally carry their sector trace ID. At a coincident
location, the locator first intersects those two restrictions. Because trace IDs
are snapshot-local, a changed or absent ID falls back to the curve-side lineage;
if a moved trace no longer overlaps an old face element, location finally falls
back to the containing bulk element. Thus stationary jumps are not mixed during
handoff, harmless span splitting keeps the same side lineage, and new regions from
a transmitting face split inherit the old field. Pulse and continuous source
stencils separately use shortest paths through the cut finite-element graph, so
they can reach the opposite bank only by travelling around a free tip.

GPU transfer reads the latest accepted source lanes, maps `Q,b` and physical
auxiliaries, rebuilds target force caches and prescribed ownership, validates the
whole candidate, then commits one generation serial. Source and prescribed edits
install target authored parameters while preserving accepted runtime anchors where
the contract requires continuity. Every transfer/evolution pipeline stays within
WebGPU's portable eight-storage-buffer-per-stage limit.

Validate finite values, positive areas/masses, operator consistency, and admissible
timesteps. State magnitude guards and recovery behavior can be added based on
observed failures. A sudden material edit may legitimately change energy; do not
globally renormalize it automatically.

Geometry editing initially means changing the domain and carrying the wave forward
approximately. It does not claim to model wall work or Doppler effects.

## Bounded adaptation

Budget mesh size, adaptation work, and simulation work separately. Use minimum
admissible scales and element quality checks to prevent tiny features from silently
forcing unlimited stepping work. Budget exhaustion can defer acceptance, limit the
accepted geometry, or reduce simulated-time throughput; keep the UI responsive and
report the chosen outcome.

Use resumable CPU work across frames first, or a worker if measurements warrant
one. Merely putting a non-yielding rebuild in an async function does not amortize
its CPU cost. Browser threading is not a prerequisite for the initial design.

Adapt to geometry/quality first, then user wavelength targets and potentially the
field. Use hysteresis and cooldown for refinement/coarsening. Retain full remeshing
as a fallback for large or troublesome edits.

`MeshAdaptationJob` is the first broader adaptation path. One immutable transaction
samples a spatial target length at triangle vertices, edge midpoints, and centroids;
coarsens short edges; restores local constrained-Delaunay legality; refines long
edges; verifies the result; and compacts it. Every phase resumes under the caller's
work budget. The app gives it a soft 2 ms frame slice. Ordinary topology
preparation is advanced for 4 ms of wall time per frame rather than a fixed step
count: its cooperative steps are so fine that 256 steps per frame stretched a
60 ms single-loop rebuild across more than eight hundred frames, most visibly
as seconds spent in "Connecting holes".
Refinement starts above `1.05 h_target`; collapse uses a configurable lower ratio.
Automatic solution adaptation uses `0.65 h_target`, with post-collapse size and
quality checks providing the final guard. Both directions work in passes: one
sweep of the mesh gathers every candidate, the whole list is applied worst first
with stale entries skipped, and the mesh is swept again only when a pass changed
it. A pass therefore costs one sweep however many edges it splits or collapses;
the earlier one-sweep-per-change loop made a few hundred changes on a medium mesh
exhaust the work budget.
Persistent vertex lineage records the generation of each topology change, and a
configurable generation cooldown prevents an immediately changed vertex from
oscillating on the next pass.

Outer corners, spline seams and logical knot breakpoints, and open-curve tips are
anchors. Other constraint vertices may coarsen if the merged chord still represents
the exact cubic span within the fixed curve tolerance. Material interfaces keep a
shared trace. Closed walls and open baffles refine or collapse their two coincident,
oppositely oriented traces atomically; each face retains its own periodic parameter
interval. Malformed pair topology is an error, while a locally unsafe collapse is
skipped. Capacity or topology-change exhaustion publishes a valid partial result
with an explicit limit report; malformed input and total work exhaustion discard
the candidate.

For a unified topology plan, each `PlannedBoundaryEdge` is the immutable geometric
atom. The compiled plan carries one atom per arrangement segment, sampled finely
enough to intersect curves robustly; the plan the mesh is built from merges runs
of those segments (`TopologyMeshPlan::coarsened`) while every joint stays within
the meshing curve tolerance of the chord and the chord stays under the target
edge. Runs never cross an authored vertex, a span boundary, an outer corner, a
change of the faces or behaviour beside them, or a trace shared with another
source, and both sides of a span merge over the same runs so paired traces stay
paired. Within each chain of segments that may merge, runs as long as they may be
left the chain's remainder as one short atom, down to a single segment, and the
elements beside it set the time step; so the chain is also cut into as many runs
at the joints nearest equal arc lengths, kept when every run is within the
tolerance and the cap and its shortest atom is the longer (`split_chain`). The
remaining short atoms are the joints' own spacing: a chain of 32 segments that
needs 11 runs has runs of two. Before any merging, every curved span was cut into
segments about 7e-3 long and the time step followed; the coarsened plan on a single-hole scene gave a time
step more than three times larger with the same interior mesh. Refinement
linearly subdivides an atom, which the chord tolerance keeps within the same
distance of the curve, and coarsening cannot cross
one of its endpoints. `TraceVertexId` and AMR lineage remain separate: trace identity
pins a face sector at a sampling point or junction, while lineage controls cooldown
and preserved-element accounting. Preflight and final publication both verify exact
plan-interval coverage, active region membership, endpoint trace identity,
one-versus-two-element adjacency, and matching subdivisions for paired separated
traces. A one-sided hole boundary has no artificial partner.

Geometry revision identifies the accepted scene, while mesh revision identifies a
particular discretization of it. Scalar comparison and canonical operators plus
their transfer maps validate both. A successful adaptation prepares a candidate
canonical generation from the still-running source mesh and commits mesh,
operators, direct state, physical history, timestep and lineage together after the
tagged GPU handoff. The target field is transient and is not serialized.

For a static-linear generation, continuous synchronized canonical readback carries
the primary state needed to render `u=Q/M`. Where a coefficient varies in time or
follows its field, the painted field is the flux read through the maps, which the
device reads after a frame's last commit (`paint_node_fields`), each node's word
tagged with the state it read; the live copy carries those words after the
primary ones. A copy whose words do not all name its own state, read before,
never read, or with a node whose inverse failed, is read on the host as before,
which reports the fallback. The latest copy's field is painted only until a
generation's first picture plays out, and is likewise taken as the device read it
where it carries one. A handoff's receipt carries the device's read of the state
it commits (`paint_node_fields`, run after the commit), so a new mesh's first
frame reads none of it on the host; a full snapshot landing before the first
picture, which carries no read, keeps the field shown. A full primary/complementary/auxiliary
snapshot is requested at the slower diagnostic/AMR cadence; the vector overlay's
compact consumer is independent of it. AMR starts only from an aligned full
snapshot. The frame that starts an estimate only copies the snapshot's lanes;
the estimate job reads the field once, as the display would paint it, then
the endpoint rate, then the canonical supplement, which reads the same field,
on whichever thread runs the job: the AMR worker, or the main thread's
cooperative frames without one. The field and the supplement stop between
units of about a millisecond (`Pace`), the rate is a slice of its own; the
maps they read across the mesh share each item's kernel with the stepper's
one-pass reads, and come out bit for bit as those however they are cut. The acceleration
is left at zero, since the canonical estimator excludes the scalar strong
residual that would read it. The established scalar
spatial estimator retains recovered-flux, strong interior, interface-jump and
ordinary boundary terms, with primary loss included in the acceleration adapter.
A canonical supplement adds direct primary/complementary energy normalization,
the complementary curl/half-loss endpoint defect, and thin-gap/outgoing endpoint
defects plus their stored boundary energy. Those residuals are distributed to the
adjacent elements; retired scalar gap and second-order-memory terms are disabled
when the supplement is present. Prescribed mismatch remains a diagnostic because
strong ownership already enforces it. Recovery never averages across a material
region or duplicated baffle/wall trace. Time-driven and nonlinear generations do
not use this adapter until their residual/work contracts are derived.

The indicator weighs each element's error against its share of the whole field's
energy at the field's mean density, the same sum the global estimate takes, so an
element at the target's share holds the target and a nearly empty element's
leftovers count for as little as they are; a field holding less than 1% of its
experiment's peak energy is measured against that 1% (`error_energy_floor`), and
an adaptation a dormant estimate asked for hands its leftover over without the
component-total correction (`PreparedTopology::carries_totals`). It
maps error to local edge length, caps that length by the
shortest wavelength of every active time-varying point, volume, or boundary drive, and grades
neighboring targets. Quiet-element growth factors and collapse thresholds are paired
so a low-error mesh can actually coarsen. Graded targets stay local to each source
triangle instead of taking the minimum over an entire vertex star; evaluation still
chooses the conservative side on a shared edge. Fast, Balanced, and Detailed presets
select tolerance, elements per wavelength, topology budget, and maximum coarsening
step. Advanced minimum/maximum limits keep capacity explicit and allow quiet regions
to become coarser than the initial mesh, but only beyond the field's reach
(`FieldReach`): the distance its fastest wave, drives and field laws included,
covers in twice the time until adaptation next acts, measured from the elements
denser than 1% of the experiment's peak energy spread over the domain, on an
exact distance transform of a raster over the mesh. Within it the largest element is
the authored mesh's, a limit that refines a coarsened element back as the field
approaches, and it grows linearly to the Advanced maximum at twice the reach.

The app advances coefficient sampling, indicator, adaptation and snapshot-energy jobs in soft 2 ms
slices, rejects stale mesh/GPU/settings generations, and waits between estimates.
Each of these floors, the stationary flux's 2 ms and the preparation's 4 ms
among them, grows with the frames' own waits: a job on the main thread is lent
half the time the thread waited between one frame's work and the next one's,
the shorter of the last two such waits, up to 500 ms (`Pacing::frame_lends`).
Where the GPU sets the pace that time was free, and a software adapter's frames,
seconds apart with the thread busy about 10 ms, then lend the jobs up to 250
times their floors; a single long wait, a hidden page or a stall, lends what the
frame before it did. That share settles at a third of the time a frame leaves
free, and what more there is the frames learn (`FrameLending`): against the
median interval of recent frames that lent no more than the share, each frame's
lend moves halfway toward leaving a quarter of that interval idle, a frame the
lend made late halves it and widens the margin, and one frame in eight lends the
share alone so that the interval goes on being read. The jobs a frame runs share
its learned lend, each still lent its share at least, and frames slower than
50 ms lend the share alone. At 60 Hz that is about 12.5 ms of a 16.7 ms frame
busy where the share left 7; at 120 Hz on the M1 Max it is the share.
Refinement can start
after one estimate. Coarsening requires two consecutive estimates on the same mesh,
and consumes at most half of one automatic transaction so refinement retains a
separate topology budget. Geometry editing cancels estimator/adaptation preparation
and takes priority. An optional heatmap shows the transient target.

Coordinate-only edits of closed holes, transmitting material interfaces, and open
baffles first try local mesh repair. Each attempt imports the immutable committed
mesh afresh; failed topology changes never become the input to the next attempt.
The first patch contains vertices within `max(4h, 4d)` of each moved loop's old/new
bounds plus one triangle guard ring. Retry attempts add `2h` and another guard ring,
up to three attempts total. Curved-boundary and refinement budgets also grow per
attempt. A motion over `4h`, a patch larger than `max(256, triangle_count/3)`, invalid input,
capacity exhaustion, or the aggregate local-work ceiling goes directly to a full
rebuild. Inversion, contact with the frozen patch boundary, curved subdivision
exhaustion, and refinement exhaustion retry first. Stable loop IDs associate mesh
vertices with splines, while closed boundary cycles are reconstructed in scene
order so nested material regions keep their explicit ownership. Open baffles are
imported as parameter-keyed pairs of oppositely oriented left/right edges. Their
interior vertices stay distinct and coincident, their free tips stay shared, and any
curvature or length subdivision splits both faces at the same parameter. Segment
capsules select a narrow repair strip instead of the bounding box of the whole open
curve. Trace coarsening, baffle topology changes, and two-trace closed-wall motion
remain on the full-build path.

## Radiation and IGA

The absorber lives on the one-dimensional outer boundary. The implemented
first-order condition is `∂n u = -u_t/c`. In the weak equation it contributes the
positive boundary damping `∫Γ sqrt(rho k) v u_t ds`. Each quadratic boundary edge
uses the diagonal endpoint/midpoint/endpoint Simpson weights `L/6, 2L/3, L/6`, so
the explicit solver retains a diagonal damping operation. Only edges labeled as
the four outer rectangle sides receive this term; obstacle edges stay reflecting. At a
corner, the two incident edge integrals both contribute to the corner node.

Reflecting remains the startup default. Each fixed-box side is one logical span.
Its prescribed Neumann value is the outward flux `k ∂n u = q(t)` and contributes
`∫Γ N_i q(t) ds` with the same quadratic Simpson weights used for impedance.
Dirichlet data strongly sets every boundary time level to `g(t)`, including
initialization and operator-transfer commits. Both use
`offset + amplitude sin(2π f t + phase)`, so constants need no separate mode.
Adjacent Dirichlet sides must carry identical signals at their shared corner;
contradictory assignments remain an invalid editable draft. At a mixed
Dirichlet/second-order corner, the essential value wins and auxiliary memory is
disabled on that node.

Switching modes assembles a replacement
operator on the same mesh, constructs a direct identity quadratic transfer without
spatial point location, then uses the normal GPU transaction to carry displacement
and velocity into the new centered time levels. The operator and live field
therefore change together without invoking the mesher.

Finite Gaussian-packet measurements at parent h=.08 for wavelength .4 give
energy-equivalent amplitude reflections .0257 at normal incidence and .0981 at
30 degrees; the continuous first-order plane-wave values are 0 and .0718. At
parent h=.04 and wavelength .2 the measured values are .0106 and .0978. The
normal wavelength-.4 case remains finite through t=10 with 4.80e-5 of its initial
energy. These measurements include finite-beam bandwidth, diffraction, spatial
discretization, and time integration, so the plane-wave values are context rather
than exact expected outputs.

The production higher-order option is the passive three-state-per-mode rational
condition

```text
d = sqrt(7/8) c |k_tau|
Y(s)/Y0 = 1 + (6d/7)/s - (8d/7)/(s+d) + (2d/7)/(s+2d).
```

For each normalized trace mode it stores energy-normalized forms of three states

```text
xdot = -d diag(0,1,2) x + sqrt(d) [1,1,1]^T w
j = w + sqrt(d) [6/7,-8/7,2/7] x.
```

The trace graph diagonalizes the normalized tangential stiffness, applies the
three-state response independently per mode and transforms the flux back to the
physical trace. Stored variables `z=H^(1/2)x` have energy `|z|^2/2`; the prepared
positive storage matrix gives an explicit passive bulk-plus-boundary balance.
Zero tangential modes reduce exactly to first order. The corrected implementation
uses force-coupled implicit midpoint boundary kicks around the explicit interior
drift, rather than a separate boundary-only split.

This is a genuinely nonlocal trace operation. Disconnected trace components are
prepared separately, while corners share the assembled trace graph. Generation
handoff maps physical trace histories and then composes the target modal basis;
it never interpolates modal indices. The histories are pole-current densities,
the trace flux each pole's state puts through the wall per unit length, so a
finer trace holds the same memory at the same energy, and an edit holds the
flux while the new medium sets the state, as the bulk's fluxes are held. Prescribed trace intersections use a cached
constrained factor and essential ownership wins at mixed junctions. A driven or
nonlinear generation pins a trace node at its kick's own instant through the map
in force there, and the node enters the wall's solve at that pinned flux, so its
field through the kick is its signal, as an interior pin's is.

The candidate retains the quadratic angular expansion of the old Engquist-Majda
condition but trades some planar reflection accuracy for passivity and robustness.
On curved/corner traces the graph realization is passive, not an exact exterior
DtN map. The [auxiliary derivation](spikes/funfern-boundary-auxiliary-spike.md) and
[corrected scattering study](spikes/funfern-boundary-scattering-spike.md) document the
energy proof, reflection tradeoff and rejected split. Higher-order CRBC or
shape-specific DtN variants remain future work behind this power-conjugate
boundary interface.

IGA follows the interior-region, assigned-boundary, and expanded spline-editing
product work. Start with an untrimmed single patch. Boundary splines alone do not
supply an interior parameterization. Evaluate quadrature, mass treatment, spectral
behavior, timestep restrictions, and transfer on their own merits before extending
to multipatch or trimmed geometry.

## Reference starting points

These are implementation/research references, not numerical dependencies:

- [Bevy WebGPU examples](https://bevy.org/examples-webgpu/)
- [bevy_egui documentation](https://docs.rs/bevy_egui/)
- [DUNE wave equation with mass lumping](https://www.dune-project.org/sphinx/content/sphinx/dune-fem/wave_nb.html)
- [WGSL specification](https://www.w3.org/TR/WGSL/)
- [Hagstrom-Warburton complete radiation conditions](https://doi.org/10.1137/090745477)
- [Mass lumping and outlier removal for complex IGA geometry](https://arxiv.org/abs/2402.14956)
