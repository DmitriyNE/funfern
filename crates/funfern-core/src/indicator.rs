use std::{collections::BTreeMap, sync::Arc};

use crate::SymmetricTensor2;
use crate::canonical_consumer::complementary_interpolation_weights;
use crate::field_reach::FieldReachRaster;
use crate::pace::{Pace, finish};
use crate::wave::TimedDirectionalWaveCoefficients;
use crate::{
    BoundaryLabel, CanonicalForcing, CanonicalMaterialRuntimeState, CanonicalRateDrive,
    CanonicalWaveOperator, DirectionalWaveCoefficients, FaceBoundaryCondition,
    InternalBoundaryCoupling, MaterialId, MeshSizeField, MeshTriangle, OuterBoundaryCondition,
    OwnedTopologyWaveModel, PlannedBoundarySource, Point2, QuadraticWaveOperator, RegionId,
    SOURCE_ANCHOR_TIME, SpanBehavior, TopologyMeshPlan, TopologyWaveModel, TriMesh, WaveError,
    enriched_quadratic_basis, enriched_quadratic_basis_gradients,
    enriched_quadratic_basis_hessians,
};

#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticSolutionSnapshot {
    pub mesh_revision: u64,
    pub displacement: Vec<f64>,
    pub velocity: Vec<f64>,
    pub acceleration: Vec<f64>,
    pub volume_acceleration: Vec<f64>,
    pub time: f64,
    pub time_step: f64,
}

/// Two accepted direct-state endpoints used by the static-linear estimator.
/// Differences are evaluated in stored `Q,b` coordinates before converting to
/// scalar-equivalent fields, so gap and outgoing histories retain their own
/// physical contracts.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalIndicatorSnapshot {
    pub mesh_revision: u64,
    pub primary_flux: Vec<f64>,
    pub previous_primary_flux: Vec<f64>,
    pub complementary_flux: Vec<Point2>,
    pub previous_complementary_flux: Vec<Point2>,
    pub auxiliary: Vec<f64>,
    pub previous_auxiliary: Vec<f64>,
    /// Gate O: the integrated field `r` at both endpoints, empty without a
    /// restoring law.
    pub integrated_field: Vec<f64>,
    pub previous_integrated_field: Vec<f64>,
    pub time: f64,
    pub time_step: f64,
}

/// Direct-state defect terms that make up the spatial estimate. With one
/// attached, the estimate reads the solver's own state in the units of its
/// store: the complementary recovery, the flux jump across faces, the wall
/// flux, the drift, thin-gap history and nonlocal outgoing-state defects, and
/// the store itself. The scalar terms are still measured and reported.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalIndicatorSupplement {
    pub mesh_revision: u64,
    pub element_complementary_recovery: Vec<f64>,
    /// The face jump of the solver's own flux, per element.
    pub element_complementary_jump: Vec<f64>,
    pub element_cell_residual: Vec<f64>,
    pub element_boundary_residual: Vec<f64>,
    pub element_energy: Vec<f64>,
    pub drift_contribution: f64,
    pub complementary_recovery_contribution: f64,
    pub complementary_jump_contribution: f64,
    pub thin_gap_contribution: f64,
    pub outgoing_contribution: f64,
    /// The solver's own outward normal flux on every face with one side only,
    /// keyed by its vertices in increasing order. The wall residual reads it,
    /// as the interior jump reads the solver's own flux across a face.
    pub wall_flux: BTreeMap<(usize, usize), CanonicalWallFlux>,
}

/// The solver's normal flux on one side of a mesh face that has an element on
/// that side only. Values sit at the face's three Gauss points, ordered from
/// its lower-indexed vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalWallFlux {
    pub element: usize,
    /// `σ·n`, outward: the flux integrated in time, as the direct state holds
    /// it, which is what a wall's condition constrains in the kick.
    pub normal_flux: [f64; 3],
    /// The constitutive scale a residual there divides by, as the interior
    /// flux jump does.
    pub scale: [f64; 3],
}

/// The face terms every canonical supplement carries, read from the solver's
/// own complementary field: the jump of its normal flux across each interior
/// face, and the outward normal flux on each face with one side only.
pub(crate) struct CanonicalFaceTerms {
    pub element_jump: Vec<f64>,
    pub jump_contribution: f64,
    pub wall_flux: BTreeMap<(usize, usize), CanonicalWallFlux>,
}

/// Area-weighted sums at mesh vertices, one for each region that meets
/// there: what a recovery averages. A vertex meets one region or a few, so
/// each keeps a short list of its own, where one ordered map of them all took
/// 27 ms of the 87k-node double slit's estimate (2026-12-18).
pub(crate) struct VertexRegionSums {
    vertices: Vec<Vec<(RegionId, (Point2, f64))>>,
}

impl VertexRegionSums {
    pub(crate) fn new(vertex_count: usize) -> Self {
        Self {
            vertices: vec![Vec::new(); vertex_count],
        }
    }

    /// Adds `value` over `area` to `vertex`'s sum in `region`.
    pub(crate) fn add(&mut self, vertex: usize, region: RegionId, value: Point2, area: f64) {
        let sums = &mut self.vertices[vertex];
        let index = match sums.iter().position(|(owner, _)| *owner == region) {
            Some(index) => index,
            None => {
                sums.push((region, (Point2::default(), 0.0)));
                sums.len() - 1
            }
        };
        let entry = &mut sums[index].1;
        entry.0 = entry.0 + value * area;
        entry.1 += area;
    }

    /// The sums at `triangle`'s three vertices, in its region.
    pub(crate) fn of(&self, triangle: &MeshTriangle) -> Result<[(Point2, f64); 3], WaveError> {
        let at = |vertex: usize| {
            self.vertices[vertex]
                .iter()
                .find(|(owner, _)| *owner == triangle.region)
                .map(|(_, entry)| *entry)
                .ok_or(WaveError::InvalidState)
        };
        Ok([
            at(triangle.vertices[0])?,
            at(triangle.vertices[1])?,
            at(triangle.vertices[2])?,
        ])
    }
}

/// The elements each node belongs to, in increasing order: a boundary defect
/// measured at a node is shared among them, the elements a refinement for it
/// would split. One list holds every node's, a span each, where a list a
/// node took 87k allocations at 87k nodes, and as many frees.
pub(crate) struct NodeElements {
    offsets: Vec<usize>,
    elements: Vec<usize>,
}

impl NodeElements {
    pub(crate) fn of(&self, node: usize) -> &[usize] {
        &self.elements[self.offsets[node]..self.offsets[node + 1]]
    }
}

/// The [`NodeElements`] of a generation with thin gaps or an outgoing wall,
/// which share their defects among them; none for another.
pub(crate) async fn node_elements(operator: &CanonicalWaveOperator, pace: &Pace) -> NodeElements {
    let node_count = operator.degrees_of_freedom();
    let mut offsets = vec![0usize; node_count + 1];
    if operator.thin_gap_samples().is_empty() && operator.outgoing_boundary().is_none() {
        return NodeElements {
            offsets,
            elements: Vec::new(),
        };
    }
    // An element lists a node of its own once.
    let first = |nodes: &[u32], local: usize| !nodes[..local].contains(&nodes[local]);
    for nodes in operator.element_nodes() {
        for local in 0..nodes.len() {
            if first(nodes, local) {
                offsets[nodes[local] as usize + 1] += 1;
            }
        }
        pace.tick(SUPPLEMENT_ITEMS.node_elements).await;
    }
    for node in 0..node_count {
        offsets[node + 1] += offsets[node];
    }
    let mut filled = offsets[..node_count].to_vec();
    let mut elements = vec![0; offsets[node_count]];
    for (element, nodes) in operator.element_nodes().iter().enumerate() {
        for local in 0..nodes.len() {
            if first(nodes, local) {
                let node = nodes[local] as usize;
                elements[filled[node]] = element;
                filled[node] += 1;
            }
        }
        pace.tick(SUPPLEMENT_ITEMS.node_elements).await;
    }
    NodeElements { offsets, elements }
}

/// The paced work of each of a supplement's passes for one of the things it
/// passes over, in items of about 20 ns of the M1 Max's
/// ([`crate::pace::UNIT_ITEMS`]).
pub(crate) struct SupplementItems {
    /// An element's three vertex sums, and its six samples' defects.
    pub recovery_sums: usize,
    pub recovery_defects: usize,
    /// A vertex's faces gathered from the elements at it, and an element
    /// counted and listed at its vertices.
    pub face_vertex: usize,
    pub face_element: usize,
    /// A face with two sides and one with one, and a face skipped.
    pub interior_face: usize,
    pub wall_face: usize,
    pub skipped_face: usize,
    /// A primary contribution's energy, and a sample's energy and drift.
    pub primary_energy: usize,
    pub sample_energy: usize,
    pub node_elements: usize,
}

pub(crate) const SUPPLEMENT_ITEMS: SupplementItems = SupplementItems {
    recovery_sums: 10,
    recovery_defects: 8,
    face_vertex: 8,
    face_element: 2,
    interior_face: 24,
    wall_face: 8,
    skipped_face: 1,
    primary_energy: 1,
    sample_energy: 1,
    node_elements: 4,
};

/// Each face with the elements on it, in the order of its vertices and then
/// of the elements: what sorting every element's three faces by both gives,
/// gathered a vertex at a time from the elements at it, so that it stops
/// between vertices.
async fn sorted_faces(mesh: &TriMesh, pace: &Pace) -> Vec<((usize, usize), usize)> {
    let vertex_count = mesh.vertices.len();
    // The elements at each vertex, in increasing order, an element as often
    // as it lists the vertex.
    let mut offsets = vec![0usize; vertex_count + 1];
    for triangle in &mesh.triangles {
        for vertex in triangle.vertices {
            offsets[vertex + 1] += 1;
        }
        pace.tick(SUPPLEMENT_ITEMS.face_element).await;
    }
    for vertex in 0..vertex_count {
        offsets[vertex + 1] += offsets[vertex];
    }
    let mut filled = offsets[..vertex_count].to_vec();
    let mut incident = vec![0usize; offsets[vertex_count]];
    for (element, triangle) in mesh.triangles.iter().enumerate() {
        for vertex in triangle.vertices {
            incident[filled[vertex]] = element;
            filled[vertex] += 1;
        }
        pace.tick(SUPPLEMENT_ITEMS.face_element).await;
    }
    let mut faces = Vec::with_capacity(3 * mesh.triangles.len());
    let mut at_vertex = Vec::new();
    for vertex in 0..vertex_count {
        let elements = &incident[offsets[vertex]..offsets[vertex + 1]];
        for (position, element) in elements.iter().copied().enumerate() {
            if position > 0 && elements[position - 1] == element {
                continue;
            }
            let triangle = &mesh.triangles[element];
            for local in 0..3 {
                let start = triangle.vertices[local];
                let end = triangle.vertices[(local + 1) % 3];
                if start.min(end) == vertex {
                    at_vertex.push((start.max(end), element));
                }
            }
        }
        at_vertex.sort_unstable();
        faces.extend(
            at_vertex
                .drain(..)
                .map(|(end, element)| ((vertex, end), element)),
        );
        pace.tick(SUPPLEMENT_ITEMS.face_vertex).await;
    }
    faces
}

/// `physical_at` is the physical complementary field at a sample and `map_at`
/// the map that produced it from the flux, in force at the snapshot: the
/// authored one on a fixed generation, the instantaneous or tangent one on a
/// driven or field-dependent one.
pub(crate) async fn canonical_face_terms(
    mesh: &TriMesh,
    orientation: f64,
    sample_points: [[f64; 3]; 6],
    physical_at: &(dyn Fn(usize) -> Point2 + Sync),
    map_at: &(dyn Fn(usize) -> SymmetricTensor2 + Sync),
    pace: &Pace,
) -> Result<CanonicalFaceTerms, WaveError> {
    // The direct state keeps its complementary variable in a frame rotated by
    // a quarter turn - the reference map is `rotate_tensor(stiffness)` - and
    // `b` evolves from the curl of the primary field. So `(S b) . n` across a
    // face is a tangential derivative of a single-valued edge trace and is
    // identical from both sides by construction: measured, that jump is `1e-32`
    // against a scalar jump of `1e-5`, which is structural zero, not a small
    // error. The informative component is the tangential one, which is the
    // scalar `[[A grad(u) . n]]` carried through that rotation.
    //
    // What makes it a candidate at all is where it comes from. The scalar term
    // differentiates the nodal primary quotient `Q/M`, and a spatially
    // patterned mass makes that quotient carry a patterned lumping error. This
    // one reads a variable the solver stores independently per element and
    // inverts at that element's own six samples, so no nodal mass enters it.
    let element_count = mesh.triangles.len();
    let mut element_complementary_jump = vec![0.0; element_count];
    let faces = sorted_faces(mesh, pace).await;
    let face_sides = || faces.chunk_by(|left, right| left.0 == right.0);
    const FACE_GAUSS: [(f64, f64); 3] = [
        (0.112_701_665_379_258_3, 5.0 / 18.0),
        (0.5, 8.0 / 18.0),
        (0.887_298_334_620_741_7, 5.0 / 18.0),
    ];
    // Every element's samples sit where the first one's do, so a face
    // point's interpolation weights depend only on the edge it lies on, which
    // way along it, and which Gauss point it is: eighteen solves, where one a
    // point took 42 ms of the 87k-node Kerr slab's estimate (2026-12-18).
    let mut face_weights = [[[[0.0; 6]; 3]; 3]; 3];
    for local_start in 0..3 {
        for local_end in (0..3).filter(|local_end| *local_end != local_start) {
            for (slot, (fraction, _)) in FACE_GAUSS.into_iter().enumerate() {
                let mut barycentric = [0.0; 3];
                barycentric[local_start] = 1.0 - fraction;
                barycentric[local_end] = fraction;
                face_weights[local_start][local_end][slot] =
                    complementary_interpolation_weights(sample_points, barycentric)?;
            }
        }
    }
    // One element's physical complementary field at the Gauss point `slot`
    // along its face from `start_vertex`, and the scale that normalizes a
    // flux there.
    let face_point = |element: usize,
                      start_vertex: usize,
                      end_vertex: usize,
                      slot: usize|
     -> Result<(Point2, f64), WaveError> {
        let triangle = mesh.triangles[element];
        // The point sits on one of this element's own edges, so its
        // barycentric coordinates are exact rather than solved for.
        let local_start = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == start_vertex)
            .ok_or(WaveError::InvalidMesh("a face is not on its own element"))?;
        let local_end = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == end_vertex)
            .ok_or(WaveError::InvalidMesh("a face is not on its own element"))?;
        let interpolation = face_weights[local_start][local_end][slot];
        let start = element * 6;
        let mut flux = Point2::default();
        let mut map = SymmetricTensor2::default();
        for (sample, weight) in interpolation.into_iter().enumerate() {
            let inverse = map_at(start + sample);
            flux = flux + physical_at(start + sample) * weight;
            map = SymmetricTensor2::new(
                map.xx + inverse.xx * weight,
                map.xy + inverse.xy * weight,
                map.yy + inverse.yy * weight,
            );
        }
        // The interpolated map normalizes the jump exactly as the
        // scalar term's pointwise stiffness does. An extrapolating
        // weight can leave it indefinite, which the six-sample mean
        // cannot, and the two differ by `O(h)` in a smooth medium.
        let scale = map.determinant().sqrt();
        if scale.is_finite() && scale > 0.0 {
            return Ok((flux, scale));
        }
        let mean = (start..start + 6).fold(SymmetricTensor2::default(), |sum, index| {
            let map = map_at(index);
            SymmetricTensor2::new(
                sum.xx + map.xx / 6.0,
                sum.xy + map.xy / 6.0,
                sum.yy + map.yy / 6.0,
            )
        });
        let mean = mean.determinant().sqrt();
        if mean.is_finite() && mean > 0.0 {
            Ok((flux, mean))
        } else {
            Err(WaveError::Unsupported(
                "an element's mean constitutive inverse is not positive",
            ))
        }
    };
    let face_length = |start_vertex: usize, end_vertex: usize| {
        let ends = [
            mesh.vertices[start_vertex].point,
            mesh.vertices[end_vertex].point,
        ];
        let length = (ends[1] - ends[0]).norm();
        if length.is_finite() && length > 0.0 {
            Ok((ends, length))
        } else {
            Err(WaveError::InvalidMesh("invalid canonical indicator face"))
        }
    };
    for sides in face_sides() {
        let [((start_vertex, end_vertex), left), (_, right)] = *sides else {
            pace.tick(SUPPLEMENT_ITEMS.skipped_face).await;
            continue;
        };
        let (ends, length) = face_length(start_vertex, end_vertex)?;
        let mut integrals = [0.0; 2];
        for (slot, (_, weight)) in FACE_GAUSS.into_iter().enumerate() {
            let mut difference = Point2::default();
            let mut scales = [0.0; 2];
            for (side, element) in [left, right].into_iter().enumerate() {
                let (flux, scale) = face_point(element, start_vertex, end_vertex, slot)?;
                scales[side] = scale;
                difference = difference + flux * if side == 0 { 1.0 } else { -1.0 };
            }
            let tangent = (ends[1] - ends[0]) / length;
            let jump = difference.dot(tangent);
            for (integral, scale) in integrals.iter_mut().zip(scales) {
                *integral += weight * length * jump * jump / scale;
            }
        }
        for (element, integral) in [left, right].into_iter().zip(integrals) {
            element_complementary_jump[element] += 0.5 * length * integral;
        }
        pace.tick(SUPPLEMENT_ITEMS.interior_face).await;
    }
    let complementary_jump_contribution = element_complementary_jump.iter().sum();

    // The same flux on a face with one side only - an outer wall, a hole's
    // rim, one side of a baffle - as the outward normal flux `σ·n` a wall
    // condition constrains. The direct state holds `v = η R σ`, with `R` the
    // quarter turn the curls carry and `σ = A∇r` the flux integrated in
    // time, so `σ = η Rᵀ v`. What each wall imposes on it is the scalar
    // job's to say, since it holds the conditions.
    let mut wall_flux = BTreeMap::new();
    for sides in face_sides() {
        let [((start_vertex, end_vertex), element)] = *sides else {
            pace.tick(SUPPLEMENT_ITEMS.skipped_face).await;
            continue;
        };
        let (ends, length) = face_length(start_vertex, end_vertex)?;
        let opposite = mesh.triangles[element]
            .vertices
            .into_iter()
            .find(|vertex| *vertex != start_vertex && *vertex != end_vertex)
            .ok_or(WaveError::InvalidMesh("a face is not on its own element"))?;
        let tangent = (ends[1] - ends[0]) / length;
        let mut normal = Point2::new(tangent.y, -tangent.x);
        if normal.dot(mesh.vertices[opposite].point - ends[0]) > 0.0 {
            normal = normal * -1.0;
        }
        let mut normal_flux = [0.0; 3];
        let mut scale = [0.0; 3];
        for slot in 0..FACE_GAUSS.len() {
            let (flux, point_scale) = face_point(element, start_vertex, end_vertex, slot)?;
            normal_flux[slot] = orientation * (flux.y * normal.x - flux.x * normal.y);
            scale[slot] = point_scale;
        }
        wall_flux.insert(
            (start_vertex, end_vertex),
            CanonicalWallFlux {
                element,
                normal_flux,
                scale,
            },
        );
        pace.tick(SUPPLEMENT_ITEMS.wall_face).await;
    }

    Ok(CanonicalFaceTerms {
        element_jump: element_complementary_jump,
        jump_contribution: complementary_jump_contribution,
        wall_flux,
    })
}

/// Reconstructs the instantaneous scalar-field rate from the accepted direct
/// canonical state for pointwise boundary and energy diagnostics. This avoids
/// differencing adjacent stored endpoints, but the nodal force still contains
/// f32 cancellation and therefore must not be spatially differentiated for AMR
/// recovery; that phase-paired term comes directly from complementary state.
pub fn canonical_primary_rate(
    operator: &CanonicalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
) -> Result<Vec<f64>, WaveError> {
    let node_count = operator.degrees_of_freedom();
    let gap_count = operator.thin_gap_samples().len();
    let outgoing_count = operator
        .outgoing_boundary()
        .map_or(0, |boundary| boundary.auxiliary_count());
    if snapshot.primary_flux.len() != node_count
        || snapshot.previous_primary_flux.len() != node_count
        || snapshot.complementary_flux.len() != operator.complementary_degrees_of_freedom()
        || snapshot.previous_complementary_flux.len() != operator.complementary_degrees_of_freedom()
        || snapshot.auxiliary.len() != gap_count + outgoing_count
        || snapshot.previous_auxiliary.len() != gap_count + outgoing_count
        || forcing.prescribed().len() != node_count
        || !snapshot.time.is_finite()
    {
        return Err(WaveError::InvalidState);
    }

    let field = operator.primary_field(&snapshot.primary_flux)?;
    let force = force_with_gaps(operator, &snapshot.complementary_flux, &snapshot.auxiliary)?;
    let source = forcing.integrated_rate(snapshot.time)?;
    let mut integrated_rate = source
        .iter()
        .zip(&force)
        .zip(operator.first_order_boundary_damping())
        .zip(operator.primary_loss_rate())
        .zip(&snapshot.primary_flux)
        .zip(&field)
        .map(
            |(((((source, force), boundary_damping), loss), flux), field)| {
                source - force - boundary_damping * field - loss * flux
            },
        )
        .collect::<Vec<_>>();

    // The nonlocal boundary generator owns both its local impedance term and
    // pole-memory feedback. Replace the ordinary local boundary contribution
    // on trace nodes with that complete autonomous derivative.
    if let Some(boundary) = operator.outgoing_boundary() {
        let trace = boundary
            .trace_nodes()
            .iter()
            .map(|node| snapshot.primary_flux[*node as usize])
            .collect::<Vec<_>>();
        let derivative =
            boundary.diagnostic_derivative(operator, &trace, &snapshot.auxiliary[gap_count..])?;
        for (position, node) in boundary.trace_nodes().iter().copied().enumerate() {
            let node = node as usize;
            integrated_rate[node] = source[node]
                - force[node]
                - operator.primary_loss_rate()[node] * snapshot.primary_flux[node]
                + derivative[position];
        }
    }

    // Prescribed primary data owns the endpoint regardless of every force or
    // passive channel assembled at that node.
    for (node, signal) in forcing.prescribed().iter().enumerate() {
        if let Some(signal) = signal {
            integrated_rate[node] =
                operator.primary_mass()[node] * signal.derivative(snapshot.time);
        }
    }
    if integrated_rate.iter().any(|value| !value.is_finite()) {
        return Err(WaveError::InvalidState);
    }
    Ok(integrated_rate
        .iter()
        .zip(operator.primary_mass())
        .map(|(rate, mass)| rate / mass)
        .collect())
}

pub fn canonical_indicator_supplement(
    mesh: &TriMesh,
    operator: &CanonicalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    finish(canonical_indicator_supplement_paced(
        mesh,
        operator,
        forcing,
        snapshot,
        &Pace::default(),
    ))
}

/// [`canonical_indicator_supplement`], stopping between units of its work on
/// `pace`: in one piece it took up to 41 ms at 88k nodes on the M1 Max, a
/// frame of the main thread's where no worker takes the estimate
/// (2026-12-19). It adds up what it does in the same order however it is
/// cut, so it comes out bit for bit as it does at once.
pub async fn canonical_indicator_supplement_paced(
    mesh: &TriMesh,
    operator: &CanonicalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    pace: &Pace,
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    let node_count = operator.degrees_of_freedom();
    let sample_count = operator.complementary_degrees_of_freedom();
    let gap_count = operator.thin_gap_samples().len();
    let outgoing_count = operator
        .outgoing_boundary()
        .map_or(0, |boundary| boundary.auxiliary_count());
    if snapshot.mesh_revision != mesh.mesh_revision
        || operator.generation().mesh_revision != mesh.mesh_revision
        || operator.element_nodes().len() != mesh.triangles.len()
        || snapshot.primary_flux.len() != node_count
        || snapshot.previous_primary_flux.len() != node_count
        || snapshot.complementary_flux.len() != sample_count
        || snapshot.previous_complementary_flux.len() != sample_count
        || snapshot.auxiliary.len() != gap_count + outgoing_count
        || snapshot.previous_auxiliary.len() != gap_count + outgoing_count
        || !snapshot.time.is_finite()
        || !snapshot.time_step.is_finite()
        || snapshot.time_step <= 0.0
    {
        return Err(WaveError::InvalidState);
    }
    let current_field = operator.primary_field(&snapshot.primary_flux)?;
    let previous_field = operator.primary_field(&snapshot.previous_primary_flux)?;
    let midpoint_field = current_field
        .iter()
        .zip(&previous_field)
        .map(|(current, previous)| 0.5 * (current + previous))
        .collect::<Vec<_>>();
    let element_count = mesh.triangles.len();
    let mut element_complementary_recovery = vec![0.0; element_count];
    let mut element_cell_residual = vec![0.0; element_count];
    let mut element_boundary_residual = vec![0.0; element_count];
    let mut element_energy = vec![0.0; element_count];

    // Recover the complementary physical field Jb, whose defect
    // ||Jb-recovered(Jb)||_{J^-1} is in the units of the store, as every term
    // here is. The scalar path's phase-paired term used grad(u_dot) instead,
    // which from an f32 direct state needs a tiny endpoint difference or a
    // cancellation-heavy nodal force, and which sits one time derivative above
    // the store: this term used to carry `omega^2` for that, from the forcing's
    // frequency, and read a field of any other frequency off by its ratio.
    let mut recovered_complementary = VertexRegionSums::new(mesh.vertices.len());
    let first_samples = operator
        .constitutive_samples()
        .get(..6)
        .ok_or(WaveError::InvalidState)?;
    let sample_points: [[f64; 3]; 6] = first_samples
        .iter()
        .map(|sample| sample.barycentric)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| WaveError::InvalidState)?;
    let vertex_weights = [0, 1, 2]
        .map(|local| {
            let target = std::array::from_fn(|coordinate| (coordinate == local) as u8 as f64);
            complementary_interpolation_weights(sample_points, target)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    for (element, triangle) in mesh.triangles.iter().enumerate() {
        let points = triangle.vertices.map(|vertex| mesh.vertices[vertex].point);
        let area = 0.5 * (points[1] - points[0]).cross(points[2] - points[0]);
        if !area.is_finite() || area <= 0.0 {
            return Err(WaveError::InvalidMesh(
                "invalid canonical indicator element",
            ));
        }
        let start = element * 6;
        let samples = operator
            .constitutive_samples()
            .get(start..start + 6)
            .ok_or(WaveError::InvalidState)?;
        for (local, interpolation_weights) in vertex_weights.iter().enumerate() {
            let value = interpolation_weights.iter().zip(samples).enumerate().fold(
                Point2::default(),
                |sum, (sample, (weight, law))| {
                    sum + law
                        .complementary_inverse
                        .apply(snapshot.complementary_flux[start + sample])
                        * *weight
                },
            );
            recovered_complementary.add(triangle.vertices[local], triangle.region, value, area);
        }
        pace.tick(SUPPLEMENT_ITEMS.recovery_sums).await;
    }
    for (element, triangle) in mesh.triangles.iter().enumerate() {
        let start = element * 6;
        let sums = recovered_complementary.of(triangle)?;
        for (sample_index, sample) in operator.constitutive_samples()[start..start + 6]
            .iter()
            .enumerate()
        {
            let recovered = sums
                .iter()
                .zip(sample.barycentric)
                .fold(Point2::default(), |sum, (entry, weight)| {
                    sum + entry.0 * (weight / entry.1)
                });
            let physical = sample
                .complementary_inverse
                .apply(snapshot.complementary_flux[start + sample_index]);
            let defect = physical - recovered;
            let reference = sample
                .complementary_inverse
                .inverse()
                .ok_or(WaveError::InvalidState)?;
            element_complementary_recovery[element] +=
                sample.integration_weight * defect.dot(reference.apply(defect));
        }
        pace.tick(SUPPLEMENT_ITEMS.recovery_defects).await;
    }
    let complementary_recovery_contribution = element_complementary_recovery.iter().sum();

    let physical = |index: usize| {
        operator.constitutive_samples()[index]
            .complementary_inverse
            .apply(snapshot.complementary_flux[index])
    };
    let map = |index: usize| operator.constitutive_samples()[index].complementary_inverse;
    let faces = canonical_face_terms(
        mesh,
        operator.orientation(),
        sample_points,
        &physical,
        &map,
        pace,
    )
    .await?;

    for contribution in operator.primary_contributions() {
        let node = contribution.node as usize;
        let mass_share = contribution.geometric_weight * contribution.reference_coefficient;
        element_energy[contribution.element as usize] +=
            0.5 * snapshot.primary_flux[node] * snapshot.primary_flux[node]
                / operator.primary_mass()[node]
                * mass_share
                / operator.primary_mass()[node];
        pace.tick(SUPPLEMENT_ITEMS.primary_energy).await;
    }
    for (sample_index, sample) in operator.constitutive_samples().iter().enumerate() {
        let element = sample.element as usize;
        let current = snapshot.complementary_flux[sample_index];
        let previous = snapshot.previous_complementary_flux[sample_index];
        element_energy[element] += 0.5
            * sample.integration_weight
            * current.dot(sample.complementary_inverse.apply(current));
        let nodes = operator.element_nodes()[element];
        let reference = midpoint_field[nodes[0] as usize];
        let mut curl = Point2::default();
        for local in 1..nodes.len() {
            curl =
                curl + sample.curls()[local] * (midpoint_field[nodes[local] as usize] - reference);
        }
        // The accepted endpoints straddle two exact half-loss stages:
        // b[n+1] = exp(-gamma dt) b[n]
        //          + exp(-gamma dt/2) dt C u[n+1/2].
        // Removing that known physical contraction leaves only constitutive
        // compatibility/integration drift for the estimator.
        let rate = operator.complementary_loss_rate()[sample_index];
        let full_loss = (-rate * snapshot.time_step).exp();
        let half_loss = (-0.5 * rate * snapshot.time_step).exp();
        let expected =
            previous * full_loss + curl * (operator.orientation() * snapshot.time_step * half_loss);
        let defect = current - expected;
        element_cell_residual[element] += 0.5
            * sample.integration_weight
            * defect.dot(sample.complementary_inverse.apply(defect));
        pace.tick(SUPPLEMENT_ITEMS.sample_energy).await;
    }
    let drift_contribution = element_cell_residual.iter().sum();

    let node_elements = node_elements(operator, pace).await;
    let mut thin_gap_contribution = 0.0;
    for (index, gap) in operator.thin_gap_samples().iter().enumerate() {
        let left = gap.left_node as usize;
        let right = gap.right_node as usize;
        let expected = snapshot.time_step
            * 0.5
            * ((current_field[left] - current_field[right])
                + (previous_field[left] - previous_field[right]));
        let defect = snapshot.auxiliary[index] - snapshot.previous_auxiliary[index] - expected;
        let residual = 0.5 * gap.stiffness * defect * defect;
        thin_gap_contribution += residual;
        let mut owners = node_elements.of(left).to_vec();
        for element in node_elements.of(right) {
            if !owners.contains(element) {
                owners.push(*element);
            }
        }
        let share = residual / owners.len().max(1) as f64;
        let energy_share =
            0.5 * gap.stiffness * snapshot.auxiliary[index].powi(2) / owners.len().max(1) as f64;
        for element in owners {
            element_boundary_residual[element] += share;
            element_energy[element] += energy_share;
        }
    }

    let mut outgoing_contribution = 0.0;
    if let Some(boundary) = operator.outgoing_boundary() {
        let current_z = &snapshot.auxiliary[gap_count..];
        let previous_z = &snapshot.previous_auxiliary[gap_count..];
        let current_trace = boundary
            .trace_nodes()
            .iter()
            .map(|node| snapshot.primary_flux[*node as usize])
            .collect::<Vec<_>>();
        let previous_trace = boundary
            .trace_nodes()
            .iter()
            .map(|node| snapshot.previous_primary_flux[*node as usize])
            .collect::<Vec<_>>();
        let midpoint_trace = current_trace
            .iter()
            .zip(&previous_trace)
            .map(|(current, previous)| 0.5 * (current + previous))
            .collect::<Vec<_>>();
        let midpoint_z = current_z
            .iter()
            .zip(previous_z)
            .map(|(current, previous)| 0.5 * (current + previous))
            .collect::<Vec<_>>();
        let mut derivative = boundary
            .diagnostic_derivative_with_paced(
                operator,
                operator.primary_mass(),
                &midpoint_trace,
                &midpoint_z,
                pace,
            )
            .await?;
        let current_force = force_with_gaps_paced(
            operator,
            &snapshot.complementary_flux,
            &snapshot.auxiliary,
            pace,
        )
        .await?;
        let previous_force = force_with_gaps_paced(
            operator,
            &snapshot.previous_complementary_flux,
            &snapshot.previous_auxiliary,
            pace,
        )
        .await?;
        let current_source = forcing.integrated_rate(snapshot.time)?;
        let previous_source = forcing.integrated_rate(snapshot.time - snapshot.time_step)?;
        for (trace, node) in boundary.trace_nodes().iter().enumerate() {
            if forcing.prescribed()[*node as usize].is_none() {
                derivative[trace] += 0.5
                    * (current_source[*node as usize] + previous_source[*node as usize]
                        - current_force[*node as usize]
                        - previous_force[*node as usize]);
            }
        }
        let mut residual = 0.0;
        for (trace, node) in boundary.trace_nodes().iter().enumerate() {
            if forcing.prescribed()[*node as usize].is_some() {
                continue;
            }
            let defect = current_trace[trace]
                - previous_trace[trace]
                - snapshot.time_step * derivative[trace];
            residual += 0.5 * defect * defect / operator.primary_mass()[*node as usize];
        }
        for auxiliary in 0..outgoing_count {
            let defect = current_z[auxiliary]
                - previous_z[auxiliary]
                - snapshot.time_step * derivative[boundary.trace_nodes().len() + auxiliary];
            residual += 0.5 * defect * defect;
        }
        outgoing_contribution = residual;
        let mut owners = boundary
            .trace_nodes()
            .iter()
            .flat_map(|node| node_elements.of(*node as usize).iter().copied())
            .collect::<Vec<_>>();
        owners.sort_unstable();
        owners.dedup();
        let share = residual / owners.len().max(1) as f64;
        let energy_share = current_z
            .iter()
            .map(|value| 0.5 * value * value)
            .sum::<f64>()
            / owners.len().max(1) as f64;
        for element in owners {
            element_boundary_residual[element] += share;
            element_energy[element] += energy_share;
        }
    }

    Ok(CanonicalIndicatorSupplement {
        mesh_revision: mesh.mesh_revision,
        element_complementary_recovery,
        element_complementary_jump: faces.element_jump,
        element_cell_residual,
        element_boundary_residual,
        element_energy,
        drift_contribution,
        complementary_recovery_contribution,
        complementary_jump_contribution: faces.jump_contribution,
        thin_gap_contribution,
        outgoing_contribution,
        wall_flux: faces.wall_flux,
    })
}

fn force_with_gaps(
    operator: &CanonicalWaveOperator,
    complementary: &[Point2],
    auxiliary: &[f64],
) -> Result<Vec<f64>, WaveError> {
    finish(force_with_gaps_paced(
        operator,
        complementary,
        auxiliary,
        &Pace::default(),
    ))
}

async fn force_with_gaps_paced(
    operator: &CanonicalWaveOperator,
    complementary: &[Point2],
    auxiliary: &[f64],
    pace: &Pace,
) -> Result<Vec<f64>, WaveError> {
    let mut force = operator.force_paced(complementary, pace).await?;
    for (gap, jump) in operator.thin_gap_samples().iter().zip(auxiliary) {
        let value = gap.stiffness * jump;
        force[gap.left_node as usize] += value;
        force[gap.right_node as usize] -= value;
    }
    Ok(force)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolutionIndicatorOptions {
    pub minimum_edge_length: f64,
    pub maximum_edge_length: f64,
    pub relative_tolerance: f64,
    pub elements_per_wavelength: f64,
    /// Frequency at which the field itself oscillates, used as the spectral
    /// scale that converts the complementary recovery channel into a
    /// displacement-equivalent one and weights the energy denominator, and
    /// as the frequency the size rule's wavelength floor resolves.
    ///
    /// This is the driving frequency, not what a modulated medium generates.
    /// Raising it for a driven medium inflates the recovery term by its
    /// square while the field oscillates no faster, which measurably wrecked
    /// the estimator's calibration: the efficiency index went from about 1.4
    /// and flat to between 4 and 9 and climbing. The sidebands a drive mixes
    /// in are left to the error estimate, which reads them where they exist.
    pub forcing_frequency_hz: f64,
    /// The highest frequency a source puts appreciable content at, which the
    /// size rule's wavelength floor resolves along with the forcing
    /// frequency. A pulse's envelope widens its carrier's band this far.
    /// Unlike the forcing frequency it does not scale the estimate: the field
    /// spends most of its energy nearer the carrier.
    pub band_edge_hz: f64,
    pub grading_ratio: f64,
    pub minimum_scale: f64,
    pub maximum_scale: f64,
    pub coarsen_ratio: f64,
    /// Absolute whole-field energy below which relative error has no useful
    /// meaning. Error-driven targets become quiet/coarsening targets there;
    /// wavelength and configured-size limits remain authoritative. Zero keeps
    /// the scale-free standalone estimator behavior.
    pub dormant_below_energy: f64,
    /// The least energy the field's error is measured against: a field
    /// holding less is held to the error this energy would allow, its own
    /// and each element's share alike, so that what a fading field leaves
    /// stops driving refinement as it fades rather than reading larger
    /// against its vanishing self. Zero measures against the field's own
    /// energy, the standalone estimator's behaviour.
    pub error_energy_floor: f64,
    /// Holds the mesh at its authored size wherever the field can get before
    /// adaptation next acts; `None` lets every quiet element grow to the
    /// largest allowed, as the standalone estimator does.
    pub field_reach: Option<FieldReach>,
    pub max_work_units: usize,
}

/// Where a mesh may grow past its authored size: only where the field cannot
/// get before a later transaction could shrink it back.
///
/// Judged by where the field is now, a region a wave is about to enter reads
/// as quiet, and coarsened, the wave scatters off it. A packet at a quarter
/// of the speed ceiling crossed elements twice the authored edge that a
/// coarsening had made just ahead of it, sent a few percent of its energy
/// back, and the refinements that followed chased what it sent: adapting
/// left that run less accurate than never adapting.
///
/// The reach is the fastest wave speed the generation can reach, the
/// authored one times `speed_factor`, over `horizon`. Within it the largest
/// element allowed is `authored_edge`, a limit rather than a judgement, so
/// an element coarsened past it refines back on its own account once the
/// field draws near; from there it grows linearly to the largest allowed at
/// twice the reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldReach {
    /// Simulated seconds until a later transaction could land.
    pub horizon: f64,
    /// How much faster than its authored media a generation's drives and
    /// field laws can make its waves; one for a fixed linear generation.
    pub speed_factor: f64,
    /// The largest element allowed within reach: the authored mesh's own.
    pub authored_edge: f64,
    /// The energy which, spread evenly over the domain, is the density an
    /// element must exceed to hold the field.
    pub holding_energy: f64,
}

impl FieldReach {
    fn valid(self) -> bool {
        self.horizon.is_finite()
            && self.horizon > 0.0
            && self.speed_factor.is_finite()
            && self.speed_factor > 0.0
            && self.authored_edge.is_finite()
            && self.authored_edge > 0.0
            && self.holding_energy.is_finite()
            && self.holding_energy >= 0.0
    }
}

impl Default for SolutionIndicatorOptions {
    fn default() -> Self {
        Self {
            minimum_edge_length: 0.02,
            maximum_edge_length: 0.16,
            relative_tolerance: 0.06,
            elements_per_wavelength: 5.0,
            forcing_frequency_hz: 0.0,
            band_edge_hz: 0.0,
            grading_ratio: 1.5,
            minimum_scale: 0.6,
            maximum_scale: 2.2,
            coarsen_ratio: 0.65,
            dormant_below_energy: 0.0,
            error_energy_floor: 0.0,
            field_reach: None,
            max_work_units: 5_000_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolutionIndicatorReport {
    pub work_units: usize,
    pub minimum_indicator: f64,
    pub maximum_indicator: f64,
    pub minimum_target: f64,
    pub maximum_target: f64,
    pub refine_candidates: usize,
    /// Of `refine_candidates`, the ones the error estimate asks for, its own
    /// or graded in from a neighbour's. These are the ones an accuracy target
    /// has authority over.
    pub error_refine_candidates: usize,
    /// Of `refine_candidates`, the ones an unconditional constraint asks for:
    /// too coarse to carry the forced wavelength or larger than the largest
    /// element allowed. The constraint owns an element when it and the error
    /// estimate both bind; no accuracy target answers for these.
    pub limit_refine_candidates: usize,
    /// Of `limit_refine_candidates`, the ones the field's reach binds: an
    /// element coarsened while the field was away, which the reach asks back
    /// to the authored size as the field comes.
    pub reach_refine_candidates: usize,
    pub coarsen_candidates: usize,
    pub recovery_contribution: f64,
    pub displacement_recovery_contribution: f64,
    pub velocity_recovery_contribution: f64,
    pub complementary_recovery_contribution: f64,
    /// Measured on the temporal path and summed into nothing, so the candidate
    /// term can be compared against the scalar jump it would replace before
    /// anything depends on it.
    pub complementary_jump_contribution: f64,
    pub cell_residual_contribution: f64,
    pub interior_jump_contribution: f64,
    pub boundary_residual_contribution: f64,
    pub canonical_drift_contribution: f64,
    pub thin_gap_history_contribution: f64,
    pub outgoing_history_contribution: f64,
    pub boundary_edges_evaluated: usize,
    pub maximum_dirichlet_mismatch: f64,
    /// Energy of the whole field, the denominator `global_indicator` is taken
    /// against.
    pub total_energy: f64,
    /// Every error contribution summed over every element.
    pub total_residual: f64,
    /// Estimated relative error of the whole field in the energy norm. Element
    /// indicators say where the error is; this says how much of it there is,
    /// and is the quantity an accuracy target names.
    pub global_indicator: f64,
    /// Relative error is suppressed because the whole field has fallen below
    /// the experiment-relative energy floor supplied by the controller.
    pub dormant: bool,
    /// The smallest element the wavelength rule asked for anywhere, or infinity
    /// where nothing is forced. Below the smallest element allowed it, rather
    /// than the accuracy target, is what holds the mesh at its floor.
    pub smallest_wavelength_target: f64,
    /// The largest field tangent `ḡ + Aḡ′` any element's size rule was
    /// divided by, one where no field law reached it.
    pub largest_field_tangent: f64,
    /// The most odd harmonics a field law's own swing asked any element's
    /// size rule to resolve: one for the third, two for the fifth, zero
    /// where none did.
    pub field_law_harmonics: u32,
    /// How far the field can get before a later transaction could land, zero
    /// without a [`FieldReach`].
    pub field_reach: f64,
    /// The elements the reach held under the largest element allowed.
    pub reach_held_elements: usize,
}

impl Default for SolutionIndicatorReport {
    fn default() -> Self {
        Self {
            work_units: 0,
            minimum_indicator: f64::INFINITY,
            maximum_indicator: 0.0,
            minimum_target: f64::INFINITY,
            maximum_target: 0.0,
            refine_candidates: 0,
            error_refine_candidates: 0,
            limit_refine_candidates: 0,
            reach_refine_candidates: 0,
            coarsen_candidates: 0,
            recovery_contribution: 0.0,
            displacement_recovery_contribution: 0.0,
            velocity_recovery_contribution: 0.0,
            complementary_recovery_contribution: 0.0,
            complementary_jump_contribution: 0.0,
            cell_residual_contribution: 0.0,
            interior_jump_contribution: 0.0,
            boundary_residual_contribution: 0.0,
            canonical_drift_contribution: 0.0,
            thin_gap_history_contribution: 0.0,
            outgoing_history_contribution: 0.0,
            boundary_edges_evaluated: 0,
            maximum_dirichlet_mismatch: 0.0,
            total_energy: 0.0,
            total_residual: 0.0,
            global_indicator: 0.0,
            dormant: false,
            smallest_wavelength_target: f64::INFINITY,
            largest_field_tangent: 1.0,
            field_law_harmonics: 0,
            field_reach: 0.0,
            reach_held_elements: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolutionIndicatorResult {
    pub field: Arc<AdaptiveSizeField>,
    /// The size rule's targets alone, graded the same way: what a refinement
    /// the limits ask for should apply when the error estimate is inside its
    /// target. Handed `field`, such a refinement splits whatever the estimate
    /// would like finer too, an accuracy the target did not ask for.
    pub limit_field: Arc<AdaptiveSizeField>,
    pub element_indicators: Vec<f64>,
    pub element_targets: Vec<f64>,
    /// The elements counted in the report's `coarsen_candidates`, in order:
    /// what a coarsening the mesher could not make was asked for, so that the
    /// same request on the same mesh is not made again.
    pub coarsen_elements: Vec<usize>,
    pub report: SolutionIndicatorReport,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolutionIndicatorError {
    InvalidOptions,
    InvalidMesh,
    InvalidOperator,
    InvalidMaterials,
    InvalidTopology,
    MaterialEvaluation {
        region: RegionId,
        point: Point2,
        reason: String,
    },
    InvalidSnapshot,
    WorkLimit,
}

impl std::fmt::Display for SolutionIndicatorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidOptions => "Invalid solution-indicator options",
            Self::InvalidMesh => "Invalid solution-indicator mesh",
            Self::InvalidOperator => "Wave operator does not match the indicator mesh",
            Self::InvalidMaterials => "material samples do not match the indicator mesh",
            Self::InvalidTopology => "Topology coefficients do not match the indicator mesh",
            Self::InvalidSnapshot => "Invalid solution-indicator field snapshot",
            Self::WorkLimit => "Solution-indicator work limit reached",
            Self::MaterialEvaluation {
                region,
                point,
                reason,
            } => {
                return write!(
                    f,
                    "Material in region {} is invalid at ({:.4}, {:.4}): {reason}",
                    region.0, point.x, point.y
                );
            }
        };
        f.write_str(message)
    }
}

impl std::error::Error for SolutionIndicatorError {}

#[derive(Clone, Debug)]
pub struct AdaptiveSizeField {
    mesh: Arc<TriMesh>,
    triangle_targets: Vec<[f64; 3]>,
    bins: Vec<Vec<u32>>,
    dimension: usize,
    minimum: Point2,
    cell: Point2,
    fallback: f64,
    lower_bound: f64,
    upper_bound: f64,
}

impl AdaptiveSizeField {
    fn new(
        mesh: Arc<TriMesh>,
        triangle_targets: Vec<[f64; 3]>,
        lower_bound: f64,
        upper_bound: f64,
    ) -> Self {
        let mut minimum = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut maximum = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for vertex in &mesh.vertices {
            minimum.x = minimum.x.min(vertex.point.x);
            minimum.y = minimum.y.min(vertex.point.y);
            maximum.x = maximum.x.max(vertex.point.x);
            maximum.y = maximum.y.max(vertex.point.y);
        }
        let dimension = (mesh.triangles.len() as f64).sqrt().ceil() as usize;
        let dimension = dimension.clamp(8, 128);
        let extent = Point2::new(
            (maximum.x - minimum.x).max(1.0e-12),
            (maximum.y - minimum.y).max(1.0e-12),
        );
        let cell = extent / dimension as f64;
        let mut bins = vec![Vec::new(); dimension * dimension];
        for (index, triangle) in mesh.triangles.iter().enumerate() {
            let points = triangle.vertices.map(|vertex| mesh.vertices[vertex].point);
            let lo = Point2::new(
                points
                    .iter()
                    .map(|point| point.x)
                    .fold(f64::INFINITY, f64::min),
                points
                    .iter()
                    .map(|point| point.y)
                    .fold(f64::INFINITY, f64::min),
            );
            let hi = Point2::new(
                points
                    .iter()
                    .map(|point| point.x)
                    .fold(f64::NEG_INFINITY, f64::max),
                points
                    .iter()
                    .map(|point| point.y)
                    .fold(f64::NEG_INFINITY, f64::max),
            );
            let [x0, y0] = bin_index(lo, minimum, cell, dimension);
            let [x1, y1] = bin_index(hi, minimum, cell, dimension);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    bins[y * dimension + x].push(index as u32);
                }
            }
        }
        Self {
            mesh,
            triangle_targets,
            bins,
            dimension,
            minimum,
            cell,
            fallback: upper_bound,
            lower_bound,
            upper_bound,
        }
    }

    pub fn element_target(&self, index: usize) -> Option<f64> {
        self.triangle_targets
            .get(index)
            .map(|values| values.iter().sum::<f64>() / 3.0)
    }
}

impl MeshSizeField for AdaptiveSizeField {
    fn target_edge_length(&self, point: Point2, region: RegionId) -> f64 {
        let [x, y] = bin_index(point, self.minimum, self.cell, self.dimension);
        let mut target = None::<f64>;
        for &triangle_index in &self.bins[y * self.dimension + x] {
            let index = triangle_index as usize;
            let triangle = self.mesh.triangles[index];
            if triangle.region != region {
                continue;
            }
            let points = triangle
                .vertices
                .map(|vertex| self.mesh.vertices[vertex].point);
            if let Some(weights) = barycentric(point, points) {
                let value = weights
                    .into_iter()
                    .zip(self.triangle_targets[index])
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
                target = Some(target.map_or(value, |current| current.min(value)));
            }
        }
        target
            .unwrap_or(self.fallback)
            .clamp(self.lower_bound, self.upper_bound)
    }
}

/// What the estimate is multiplied by so that an accuracy target names a true
/// accuracy.
///
/// The estimate reads the solver's own state in the units of its store, on a
/// fixed generation and a driven one alike, so one factor serves both. It is
/// set where the scalar estimator it replaced was calibrated: a production run
/// settling at the 6 percent target delivered about 4.4 percent true error, an
/// efficiency index of about 1.4, which is what that estimator read on the
/// `temporal_amr_calibration` example's smooth reflecting-box mode (1.41, the
/// geometric mean over a refinement sequence). The solver-flux estimate reads
/// 3.79 there, and this is their ratio.
///
/// It is a calibration and not a correction: the index is not one, and the
/// claim is only that one target delivers one true error whatever the medium
/// and whatever the field's frequency. Scaled, the index runs 1.26 to 1.67
/// across the example's rows - media driven, patterned, nonlinear and
/// oscillating, prescribed and Neumann sides, absorbing walls, loss, and the
/// box mode at two and three times the wavenumber - with the pumped interface
/// down to 1.04 on its finest mesh and a self-oscillating medium at 0.86 to
/// 0.90. The scalar estimator read 1.3 to 1.6 on smooth content and up to 19
/// on a material interface, because it measured `∇u`, one time derivative
/// above the store, which weighs whatever part of the error is fastest.
const INDICATOR_CALIBRATION: f64 = 0.372;

#[derive(Clone, Copy, Default)]
struct Recovery {
    displacement: Point2,
    velocity: Point2,
    weight: f64,
}

#[derive(Clone, Copy, Default)]
struct ElementEstimate {
    recovery: f64,
    displacement_recovery: f64,
    velocity_recovery: f64,
    cell_residual: f64,
    interior_jump: f64,
    boundary_residual: f64,
    energy: f64,
    area: f64,
    edge: f64,
}

#[derive(Clone, Copy)]
struct ElementMaterialSamples {
    vertex_stiffness: [crate::SymmetricTensor2; 3],
    quadrature: [DirectionalWaveCoefficients; 6],
    stiffness_divergence: Point2,
    minimum_wave_speed: f64,
    /// The highest odd harmonic of the carrier the element's field law makes
    /// at the field's envelope, zero where it makes none worth resolving.
    harmonic_frequency_hz: f64,
    /// The shortest coefficient pattern the element's material carries,
    /// infinity where it carries none.
    pattern_wavelength: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BoundaryPairKey {
    carrier: BoundaryPairCarrier,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BoundaryPairCarrier {
    Topology(crate::CurveId, crate::CurveSpanId),
}

#[derive(Clone, Copy)]
struct BoundaryRecord {
    triangle: usize,
    region: RegionId,
    nodes: [usize; 3],
    /// The face's mesh vertices, in the order of `nodes`.
    vertices: [usize; 2],
    condition: FaceBoundaryCondition,
    /// A thin gap's pair, this side's slot in it, the gap's stiffness ratio
    /// and this side's stiffness; the spring takes both sides' (MESH-18 of
    /// the 2026-10-20 review).
    pair: Option<(BoundaryPairKey, usize, f64, f64)>,
}

enum IndicatorPhase {
    Validate,
    BuildEdges(usize),
    BuildBoundary(usize),
    SampleMaterials(usize),
    Recover(usize),
    Estimate(usize),
    Jump(usize),
    Boundary(usize),
    ReachMark(usize),
    ReachTransform(usize),
    ReachRead(usize),
    Target(usize),
    Grade { pass: usize, edge: usize },
    Finish,
    Done,
}

pub struct SolutionIndicatorJob {
    mesh: Arc<TriMesh>,
    operator: Arc<QuadraticWaveOperator>,
    input: IndicatorInput,
    snapshot: QuadraticSolutionSnapshot,
    options: SolutionIndicatorOptions,
    phase: IndicatorPhase,
    edges: BTreeMap<(usize, usize), Vec<usize>>,
    edge_list: Vec<((usize, usize), Vec<usize>)>,
    boundary_records: Vec<BoundaryRecord>,
    boundary_pairs: BTreeMap<BoundaryPairKey, [Option<usize>; 2]>,
    material_samples: Vec<Option<ElementMaterialSamples>>,
    recovery: BTreeMap<(usize, RegionId), Recovery>,
    estimates: Vec<ElementEstimate>,
    indicators: Vec<f64>,
    targets: Vec<f64>,
    /// Whether an unconditional wavelength or maximum-edge limit wants the
    /// element finer. This is kept independently because both the estimator
    /// and a limit can bind at once; the limit must win that classification or
    /// a satisfied global accuracy target can suppress a mandatory refinement.
    limit_bound: Vec<bool>,
    /// Of those, whether the limit is the field's reach rather than the
    /// wavelength or the largest element allowed.
    reach_bound: Vec<bool>,
    /// The limits' targets without the estimate's, graded beside `targets`.
    limit_targets: Vec<f64>,
    total_energy: f64,
    total_area: f64,
    /// The fastest authored wave speed of any material sample.
    fastest_wave_speed: f64,
    /// The field's raster while the reach is measured, and each element's
    /// distance from the field once it has been; see [`FieldReach`].
    reach_raster: Option<FieldReachRaster>,
    reach_distances: Vec<f64>,
    report: SolutionIndicatorReport,
    canonical: Option<CanonicalIndicatorSupplement>,
    runtime: Option<CanonicalMaterialRuntimeState>,
    /// Each material's shortest coefficient pattern; see
    /// [`SolutionIndicatorJob::with_coefficient_patterns`].
    coefficient_patterns: BTreeMap<MaterialId, f64>,
}

/// The plan and model an estimate reads, snapshotted for the job's lifetime.
struct IndicatorInput {
    plan: TopologyMeshPlan,
    model: OwnedTopologyWaveModel,
}

impl SolutionIndicatorJob {
    /// Starts a resumable estimate using unified face, curve-side, and material
    /// labels. The plan and model are snapshotted for the lifetime of the job.
    pub fn new_topology(
        mesh: Arc<TriMesh>,
        operator: Arc<QuadraticWaveOperator>,
        plan: &TopologyMeshPlan,
        model: TopologyWaveModel<'_>,
        snapshot: QuadraticSolutionSnapshot,
        options: SolutionIndicatorOptions,
    ) -> Self {
        Self::from_input(
            mesh,
            operator,
            IndicatorInput {
                plan: plan.clone(),
                model: model.to_owned(),
            },
            snapshot,
            options,
        )
    }

    fn from_input(
        mesh: Arc<TriMesh>,
        operator: Arc<QuadraticWaveOperator>,
        input: IndicatorInput,
        snapshot: QuadraticSolutionSnapshot,
        options: SolutionIndicatorOptions,
    ) -> Self {
        let count = mesh.triangles.len();
        Self {
            mesh,
            operator,
            input,
            snapshot,
            options,
            phase: IndicatorPhase::Validate,
            edges: BTreeMap::new(),
            edge_list: Vec::new(),
            boundary_records: Vec::new(),
            boundary_pairs: BTreeMap::new(),
            material_samples: vec![None; count],
            recovery: BTreeMap::new(),
            estimates: vec![ElementEstimate::default(); count],
            indicators: vec![0.0; count],
            targets: vec![0.0; count],
            limit_bound: vec![false; count],
            reach_bound: vec![false; count],
            limit_targets: vec![0.0; count],
            total_energy: 0.0,
            total_area: 0.0,
            fastest_wave_speed: 0.0,
            reach_raster: None,
            reach_distances: Vec::new(),
            report: SolutionIndicatorReport::default(),
            canonical: None,
            runtime: None,
            coefficient_patterns: BTreeMap::new(),
        }
    }

    /// The shortest spatial period each material's own coefficients carry,
    /// from a travelling modulation; a material not named carries none.
    ///
    /// This is a property of the operator rather than of the field, so it
    /// binds even where nothing is propagating: a mesh that cannot resolve
    /// the pattern written into the coefficients is assembling the wrong
    /// operator, and no error estimate on the field would say so. It binds
    /// only on the elements of the material that carries it. Held to the
    /// shortest pattern anywhere, a pumped fiber held the vacuum around it
    /// to the fiber's own floor, and refined it whatever the error read. The
    /// caller supplies it because the model a driven generation hands over
    /// has its laws stripped.
    pub fn with_coefficient_patterns(mut self, patterns: BTreeMap<MaterialId, f64>) -> Self {
        self.coefficient_patterns = patterns;
        self
    }

    /// Adds direct-state consistency terms to the scalar-equivalent spatial
    /// estimator. The caller must provide the same accepted mesh generation.
    pub fn with_canonical_supplement(mut self, supplement: CanonicalIndicatorSupplement) -> Self {
        self.canonical = Some(supplement);
        self
    }

    /// Gives the snapshot its field and rate. A caller that reads them on the
    /// thread the job runs on builds the job without them, and hands them
    /// over before its first slice; the job checks their lengths then.
    pub fn with_primary_fields(mut self, displacement: Vec<f64>, velocity: Vec<f64>) -> Self {
        self.snapshot.displacement = displacement;
        self.snapshot.velocity = velocity;
        self
    }

    /// Samples every material at the instant the snapshot belongs to rather
    /// than at its authored coefficients.
    ///
    /// A time-driven medium makes the two differ, and leaving them authored
    /// charges the estimator for the medium's own modulation. The interior
    /// flux jump is where it shows: it then measures a static stiffness
    /// against a driven gradient, and that mismatch is patterned wherever the
    /// drive is, so the estimate inflates and stops converging with the mesh.
    /// Measured on a smooth reflecting-box problem, a travelling modulation
    /// took the efficiency index from about 1.4 to between 7 and 17, climbing
    /// with refinement, which is what makes a fixed accuracy target
    /// meaningless rather than merely pessimistic.
    ///
    /// The runtime has to be the solver's own accepted one, not a recomputed
    /// one: a Switch is stamped at its GPU commit boundary and a frequency
    /// edit re-anchors a carrier at one, so the clock alone does not
    /// determine the factor.
    ///
    /// The wavelength limit deliberately keeps the authored wave speed. A
    /// limit that breathed with the drive would retarget the same element
    /// every cycle. What a drive writes into the operator in space belongs to
    /// [`Self::with_coefficient_patterns`], which the caller supplies for it;
    /// the sidebands it mixes into the field are measured, not predicted.
    pub fn with_instantaneous_materials(mut self, runtime: CanonicalMaterialRuntimeState) -> Self {
        self.runtime = Some(runtime);
        self
    }

    pub fn phase(&self) -> &'static str {
        match self.phase {
            IndicatorPhase::Validate
            | IndicatorPhase::BuildEdges(_)
            | IndicatorPhase::BuildBoundary(_) => "Preparing AMR estimate",
            IndicatorPhase::SampleMaterials(_) => "Sampling material profiles",
            IndicatorPhase::Recover(_) => "Recovering wave gradients",
            IndicatorPhase::Estimate(_) | IndicatorPhase::Jump(_) | IndicatorPhase::Boundary(_) => {
                "Estimating wave error"
            }
            IndicatorPhase::ReachMark(_)
            | IndicatorPhase::ReachTransform(_)
            | IndicatorPhase::ReachRead(_) => "Measuring the field's reach",
            IndicatorPhase::Target(_) | IndicatorPhase::Grade { .. } => "Grading AMR target",
            IndicatorPhase::Finish | IndicatorPhase::Done => "AMR estimate ready",
        }
    }

    pub fn report(&self) -> &SolutionIndicatorReport {
        &self.report
    }

    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<SolutionIndicatorResult, SolutionIndicatorError>> {
        for _ in 0..budget {
            if matches!(self.phase, IndicatorPhase::Done) {
                return None;
            }
            self.report.work_units += 1;
            if self.report.work_units > self.options.max_work_units {
                self.phase = IndicatorPhase::Done;
                return Some(Err(SolutionIndicatorError::WorkLimit));
            }
            match self.step() {
                Ok(Some(result)) => {
                    self.phase = IndicatorPhase::Done;
                    return Some(Ok(result));
                }
                Ok(None) => {}
                Err(error) => {
                    self.phase = IndicatorPhase::Done;
                    return Some(Err(error));
                }
            }
        }
        None
    }

    fn step(&mut self) -> Result<Option<SolutionIndicatorResult>, SolutionIndicatorError> {
        let phase = std::mem::replace(&mut self.phase, IndicatorPhase::Done);
        match phase {
            IndicatorPhase::Validate => {
                self.validate()?;
                self.phase = IndicatorPhase::BuildEdges(0);
            }
            IndicatorPhase::BuildEdges(index) => {
                if index == self.mesh.triangles.len() {
                    self.edge_list = std::mem::take(&mut self.edges).into_iter().collect();
                    self.phase = IndicatorPhase::BuildBoundary(0);
                } else {
                    let vertices = self.mesh.triangles[index].vertices;
                    for edge in [
                        [vertices[0], vertices[1]],
                        [vertices[1], vertices[2]],
                        [vertices[2], vertices[0]],
                    ] {
                        self.edges.entry(edge_key(edge)).or_default().push(index);
                    }
                    self.phase = IndicatorPhase::BuildEdges(index + 1);
                }
            }
            IndicatorPhase::BuildBoundary(index) => self.build_boundary(index)?,
            IndicatorPhase::SampleMaterials(index) => self.sample_materials(index)?,
            IndicatorPhase::Recover(index) => self.recover(index)?,
            IndicatorPhase::Estimate(index) => self.estimate(index)?,
            IndicatorPhase::Jump(index) => self.jump(index)?,
            IndicatorPhase::Boundary(index) => self.boundary(index)?,
            IndicatorPhase::ReachMark(index) => self.reach_mark(index),
            IndicatorPhase::ReachTransform(line) => self.reach_transform(line),
            IndicatorPhase::ReachRead(index) => self.reach_read(index),
            IndicatorPhase::Target(index) => self.target(index)?,
            IndicatorPhase::Grade { pass, edge } => self.grade(pass, edge),
            IndicatorPhase::Finish => return Ok(Some(self.finish())),
            IndicatorPhase::Done => unreachable!(),
        }
        Ok(None)
    }

    fn validate(&self) -> Result<(), SolutionIndicatorError> {
        let options = self.options;
        if !options.minimum_edge_length.is_finite()
            || !options.maximum_edge_length.is_finite()
            || options.minimum_edge_length <= 0.0
            || options.maximum_edge_length < options.minimum_edge_length
            || !options.relative_tolerance.is_finite()
            || options.relative_tolerance <= 0.0
            || !options.elements_per_wavelength.is_finite()
            || options.elements_per_wavelength <= 0.0
            || !options.forcing_frequency_hz.is_finite()
            || options.forcing_frequency_hz < 0.0
            || !options.band_edge_hz.is_finite()
            || options.band_edge_hz < 0.0
            || !options.grading_ratio.is_finite()
            || options.grading_ratio <= 1.0
            || !options.minimum_scale.is_finite()
            || !options.maximum_scale.is_finite()
            || options.minimum_scale <= 0.0
            || options.minimum_scale >= 1.0
            || options.maximum_scale <= 1.0
            || options.maximum_scale <= options.minimum_scale
            || !options.coarsen_ratio.is_finite()
            || options.coarsen_ratio <= 0.0
            || options.coarsen_ratio >= 1.0
            || !options.dormant_below_energy.is_finite()
            || options.dormant_below_energy < 0.0
            || !options.error_energy_floor.is_finite()
            || options.error_energy_floor < 0.0
            || options.field_reach.is_some_and(|reach| !reach.valid())
            || options.max_work_units == 0
        {
            return Err(SolutionIndicatorError::InvalidOptions);
        }
        if self.mesh.vertices.is_empty() || self.mesh.triangles.is_empty() {
            return Err(SolutionIndicatorError::InvalidMesh);
        }
        if self.operator.mesh_revision() != self.mesh.mesh_revision
            || self.operator.geometry_revision() != self.mesh.geometry_revision
            || self.operator.element_nodes().len() != self.mesh.triangles.len()
        {
            return Err(SolutionIndicatorError::InvalidOperator);
        }
        let IndicatorInput { plan, model } = &self.input;
        if !model.as_model().valid_for(plan)
            || self.mesh.triangles.iter().any(|triangle| {
                plan.domains
                    .iter()
                    .all(|domain| domain.region != triangle.region)
            })
        {
            return Err(SolutionIndicatorError::InvalidTopology);
        }
        let count = self.operator.degrees_of_freedom();
        if self.snapshot.mesh_revision != self.mesh.mesh_revision
            || self.snapshot.displacement.len() != count
            || self.snapshot.velocity.len() != count
            || self.snapshot.acceleration.len() != count
            || self.snapshot.volume_acceleration.len() != count
            || !self.snapshot.time.is_finite()
            || !self.snapshot.time_step.is_finite()
            || self.snapshot.time_step <= 0.0
            || self
                .snapshot
                .displacement
                .iter()
                .chain(&self.snapshot.velocity)
                .chain(&self.snapshot.acceleration)
                .chain(&self.snapshot.volume_acceleration)
                .any(|value| !value.is_finite())
        {
            return Err(SolutionIndicatorError::InvalidSnapshot);
        }
        if self.canonical.as_ref().is_some_and(|supplement| {
            supplement.mesh_revision != self.mesh.mesh_revision
                || supplement.element_complementary_recovery.len() != self.mesh.triangles.len()
                || supplement.element_complementary_jump.len() != self.mesh.triangles.len()
                || supplement.element_cell_residual.len() != self.mesh.triangles.len()
                || supplement.element_boundary_residual.len() != self.mesh.triangles.len()
                || supplement.element_energy.len() != self.mesh.triangles.len()
                || supplement
                    .element_complementary_recovery
                    .iter()
                    .chain(&supplement.element_complementary_jump)
                    .chain(&supplement.element_cell_residual)
                    .chain(&supplement.element_boundary_residual)
                    .chain(&supplement.element_energy)
                    .any(|value| !value.is_finite() || *value < 0.0)
        }) {
            return Err(SolutionIndicatorError::InvalidSnapshot);
        }
        Ok(())
    }

    fn build_boundary(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.mesh.boundary_edges.len() {
            self.phase = IndicatorPhase::SampleMaterials(0);
            return Ok(());
        }
        let edge = self.mesh.boundary_edges[index];
        if edge.vertices[0] >= self.mesh.vertices.len()
            || edge.vertices[1] >= self.mesh.vertices.len()
            || edge.vertices[0] == edge.vertices[1]
            || !edge.parameters.iter().all(|value| value.is_finite())
            || edge.parameters[0] == edge.parameters[1]
        {
            return Err(SolutionIndicatorError::InvalidMesh);
        }
        let key = edge_key(edge.vertices);
        let sides = self
            .edge_list
            .binary_search_by_key(&key, |(candidate, _)| *candidate)
            .ok()
            .map(|found| &self.edge_list[found].1)
            .ok_or(SolutionIndicatorError::InvalidMesh)?;
        self.build_topology_boundary(index, edge, sides.clone())
    }

    fn build_topology_boundary(
        &mut self,
        index: usize,
        edge: crate::BoundaryEdge,
        sides: Vec<usize>,
    ) -> Result<(), SolutionIndicatorError> {
        let IndicatorInput { plan, model } = &self.input;
        let midpoint = 0.5 * (edge.parameters[0] + edge.parameters[1]);
        let (source, transmitting) = match edge.label {
            BoundaryLabel::Outer(side) => (PlannedBoundarySource::Outer(side), false),
            BoundaryLabel::Curve {
                curve,
                span,
                side,
                separated,
            } => (
                PlannedBoundarySource::Curve { curve, span, side },
                !separated,
            ),
        };
        let planned = plan
            .boundary_at(source, midpoint)
            .ok_or(SolutionIndicatorError::InvalidTopology)?;
        if transmitting {
            if sides.len() != 2
                || planned.behavior != Some(SpanBehavior::Transmitting)
                || !sides
                    .iter()
                    .any(|triangle| self.mesh.triangles[*triangle].region == planned.region)
            {
                return Err(SolutionIndicatorError::InvalidMesh);
            }
            self.phase = IndicatorPhase::BuildBoundary(index + 1);
            return Ok(());
        }
        if sides.len() != 1 {
            return Err(SolutionIndicatorError::InvalidMesh);
        }
        let triangle = sides[0];
        let region = self.mesh.triangles[triangle].region;
        if planned.region != region {
            return Err(SolutionIndicatorError::InvalidMesh);
        }
        let raw_nodes = self.boundary_edge_nodes(triangle, edge.vertices)?;
        let (nodes, vertices) = if edge.parameters[0] < edge.parameters[1] {
            (raw_nodes, edge.vertices)
        } else {
            (
                [raw_nodes[2], raw_nodes[1], raw_nodes[0]],
                [edge.vertices[1], edge.vertices[0]],
            )
        };
        let (condition, pair) = match source {
            PlannedBoundarySource::Outer(side) => {
                let condition = match model.outer_boundaries.get(side).resolved(model.physics) {
                    OuterBoundaryCondition::Reflecting => FaceBoundaryCondition::Reflecting,
                    OuterBoundaryCondition::FirstOrderOutgoing => {
                        FaceBoundaryCondition::Impedance { ratio: 1.0 }
                    }
                    OuterBoundaryCondition::SecondOrderOutgoing => {
                        FaceBoundaryCondition::SecondOrderOutgoing
                    }
                    OuterBoundaryCondition::Neumann { signal } => {
                        FaceBoundaryCondition::Neumann { signal }
                    }
                    OuterBoundaryCondition::Dirichlet { signal } => {
                        FaceBoundaryCondition::Dirichlet { signal }
                    }
                    OuterBoundaryCondition::ElectricWall | OuterBoundaryCondition::MagneticWall => {
                        unreachable!()
                    }
                };
                (condition, None)
            }
            PlannedBoundarySource::Curve { curve, span, side } => {
                let SpanBehavior::Separated {
                    left,
                    right,
                    coupling,
                } = planned
                    .behavior
                    .ok_or(SolutionIndicatorError::InvalidTopology)?
                else {
                    return Err(SolutionIndicatorError::InvalidTopology);
                };
                let condition = match side {
                    crate::CurveTraceSide::Left => left,
                    crate::CurveTraceSide::Right => right,
                };
                let pair = match coupling {
                    InternalBoundaryCoupling::Independent => None,
                    InternalBoundaryCoupling::ThinGap { stiffness_ratio } => {
                        let start = edge.parameters[0].min(edge.parameters[1]).to_bits();
                        let end = edge.parameters[0].max(edge.parameters[1]).to_bits();
                        let slot = match side {
                            crate::CurveTraceSide::Left => 0,
                            crate::CurveTraceSide::Right => 1,
                        };
                        let point = self.operator.node_points()[nodes[0]]
                            .lerp(self.operator.node_points()[nodes[2]], 0.5);
                        let stiffness = self.material_at(region, point)?.geometric_mean_stiffness();
                        Some((
                            BoundaryPairKey {
                                carrier: BoundaryPairCarrier::Topology(curve, span),
                                start,
                                end,
                            },
                            slot,
                            stiffness_ratio,
                            stiffness,
                        ))
                    }
                };
                (condition.resolved(model.physics), pair)
            }
        };
        let record_index = self.boundary_records.len();
        self.boundary_records.push(BoundaryRecord {
            triangle,
            region,
            nodes,
            vertices,
            condition,
            pair,
        });
        if let Some((key, slot, _, _)) = pair {
            let entry = self.boundary_pairs.entry(key).or_default();
            if entry[slot].replace(record_index).is_some() {
                return Err(SolutionIndicatorError::InvalidMesh);
            }
        }
        self.phase = IndicatorPhase::BuildBoundary(index + 1);
        Ok(())
    }

    fn sample_materials(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.mesh.triangles.len() {
            self.phase = IndicatorPhase::Recover(0);
            return Ok(());
        }
        let triangle = self.mesh.triangles[index];
        let geometry = element_geometry(&self.mesh, triangle.vertices)?;
        let mut vertex_stiffness = [crate::SymmetricTensor2::default(); 3];
        let mut minimum_wave_speed = f64::INFINITY;
        // Every error term samples the instant; the wavelength limit samples
        // the authored medium. One lookup answers both, so making the
        // estimator instantaneous costs two factor evaluations per point and
        // no extra material evaluation.
        for (local, point) in geometry.points.into_iter().enumerate() {
            let material = self.timed_material_at(triangle.region, point)?;
            vertex_stiffness[local] = material.instantaneous.stiffness;
            minimum_wave_speed = minimum_wave_speed.min(material.authored.minimum_wave_speed());
            self.fastest_wave_speed = self
                .fastest_wave_speed
                .max(material.authored.maximum_wave_speed());
        }
        let mut samples = [None; 6];
        for (sample, (barycentric, _)) in samples.iter_mut().zip(quadrature()) {
            let material = self.timed_material_at(
                triangle.region,
                barycentric_point(geometry.points, barycentric),
            )?;
            minimum_wave_speed = minimum_wave_speed.min(material.authored.minimum_wave_speed());
            self.fastest_wave_speed = self
                .fastest_wave_speed
                .max(material.authored.maximum_wave_speed());
            *sample = Some(material.instantaneous);
        }
        let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)] = samples else {
            return Err(SolutionIndicatorError::InvalidMaterials);
        };
        let samples = [a, b, c, d, e, f];
        let mut dxx = Point2::default();
        let mut dxy = Point2::default();
        let mut dyy = Point2::default();
        for (basis, stiffness) in geometry.gradients.into_iter().zip(vertex_stiffness) {
            dxx = dxx + basis * stiffness.xx;
            dxy = dxy + basis * stiffness.xy;
            dyy = dyy + basis * stiffness.yy;
        }
        let stiffness_divergence = Point2::new(dxx.x + dxy.y, dxy.x + dyy.y);
        // A self-focusing law slows a small wave riding on a strong field by
        // the square root of its tangent, so the wavelength the size rule has
        // to resolve shrinks with it. The amplitude is the field's envelope at
        // the resolved frequency, `√(U² + (U̇/ω)²)`, not its instantaneous
        // value, which crosses zero twice a cycle and would retarget the same
        // element every period. A tangent below one - a defocusing law, whose
        // waves run faster - never coarsens the mesh.
        let response = self.field_response(index, triangle.region, &geometry.points)?;
        let tangent = response.tangent;
        self.report.largest_field_tangent = self.report.largest_field_tangent.max(tangent);
        let minimum_wave_speed = minimum_wave_speed / tangent.sqrt();
        // The same law makes odd harmonics of the carrier where the field is
        // strong, and they are resolved where they are made. Outside the
        // medium a harmonic that has left it is linear and makes no more.
        let harmonics = crate::CanonicalTemporalResolution::field_law_harmonics(response.depth);
        self.report.field_law_harmonics = self.report.field_law_harmonics.max(harmonics);
        let harmonic_frequency_hz = if harmonics > 0 {
            f64::from(1 + 2 * harmonics) * self.options.forcing_frequency_hz
        } else {
            0.0
        };
        let pattern_wavelength = self
            .region_material(triangle.region)
            .and_then(|material| self.coefficient_patterns.get(&material))
            .copied()
            .unwrap_or(f64::INFINITY);
        self.material_samples[index] = Some(ElementMaterialSamples {
            vertex_stiffness,
            quadrature: samples,
            stiffness_divergence,
            minimum_wave_speed,
            harmonic_frequency_hz,
            pattern_wavelength,
        });
        self.phase = IndicatorPhase::SampleMaterials(index + 1);
        Ok(())
    }

    /// The primary field law's largest tangent and depth over the element's
    /// vertices at its field's envelope; linear before instantaneous
    /// materials are attached.
    fn field_response(
        &self,
        index: usize,
        region: RegionId,
        points: &[Point2; 3],
    ) -> Result<crate::wave::PrimaryFieldResponse, SolutionIndicatorError> {
        if self.runtime.is_none() {
            return Ok(crate::wave::PrimaryFieldResponse::LINEAR);
        }
        let model = &self.input.model;
        let (physics, materials, regions) =
            (model.physics, &model.materials[..], &model.regions[..]);
        let omega = std::f64::consts::TAU * self.options.forcing_frequency_hz;
        let amplitude = self.operator.element_nodes()[index]
            .iter()
            .map(|node| {
                let node = *node as usize;
                let field = self.snapshot.displacement.get(node).copied().unwrap_or(0.0);
                let rate = self.snapshot.velocity.get(node).copied().unwrap_or(0.0);
                if omega > 0.0 {
                    (field * field + (rate / omega).powi(2)).sqrt()
                } else {
                    field.abs()
                }
            })
            .fold(0.0_f64, f64::max);
        let mut response = crate::wave::PrimaryFieldResponse::LINEAR;
        for point in points {
            let value = crate::wave::primary_field_response_at(
                physics, materials, regions, region, *point, amplitude,
            )
            .map_err(|error| SolutionIndicatorError::MaterialEvaluation {
                region,
                point: *point,
                reason: error.to_string(),
            })?;
            response.tangent = response.tangent.max(value.tangent);
            response.depth = response.depth.max(value.depth);
        }
        Ok(response)
    }

    fn boundary_edge_nodes(
        &self,
        triangle_index: usize,
        edge: [usize; 2],
    ) -> Result<[usize; 3], SolutionIndicatorError> {
        let triangle = self.mesh.triangles[triangle_index];
        let a = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == edge[0])
            .ok_or(SolutionIndicatorError::InvalidMesh)?;
        let b = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == edge[1])
            .ok_or(SolutionIndicatorError::InvalidMesh)?;
        let midpoint = match (a.min(b), a.max(b)) {
            (0, 1) => 3,
            (1, 2) => 4,
            (0, 2) => 5,
            _ => return Err(SolutionIndicatorError::InvalidMesh),
        };
        Ok([
            edge[0],
            self.operator.element_nodes()[triangle_index][midpoint] as usize,
            edge[1],
        ])
    }

    /// Whether the gradient-based error terms read the solver's own flux
    /// instead of a gradient of the reconstructed scalar field: whenever a
    /// canonical supplement is attached, on a fixed generation as on a driven
    /// one. The scalar terms differentiate the nodal primary quotient
    /// `Q/M`, and a spatially patterned mass makes that quotient carry a
    /// lumping error patterned at the modulation wavenumber - invisible in the
    /// field's own norm, and dominant in anything that differentiates it
    /// across a face. Measured on a travelling mass modulation, the scalar
    /// interior jump converges at `h^1.2` and the scalar displacement recovery
    /// at `h^1.5`, while the flux terms converge at `h^4` on the same runs.
    /// And they measure `∇u`, one time derivative above the store, which on
    /// any medium weighs the fastest part of the error most: a material
    /// interface read an index of 9 to 19, climbing with refinement.
    fn substitutes_canonical_gradients(&self) -> bool {
        self.canonical.is_some()
    }

    /// The factor from raw residual to a number an accuracy target can name:
    /// [`INDICATOR_CALIBRATION`] on the solver's own terms, and one on the
    /// scalar terms alone, which an estimate without a supplement still is.
    fn indicator_calibration(&self) -> f64 {
        if self.substitutes_canonical_gradients() {
            INDICATOR_CALIBRATION
        } else {
            1.0
        }
    }

    /// The coefficients every error term measures against. Under a runtime
    /// these are the instantaneous ones; the authored form survives only where
    /// a size limit needs it.
    fn material_at(
        &self,
        region: RegionId,
        point: Point2,
    ) -> Result<DirectionalWaveCoefficients, SolutionIndicatorError> {
        self.timed_material_at(region, point)
            .map(|timed| timed.instantaneous)
    }

    /// The material a region is assigned.
    fn region_material(&self, region: RegionId) -> Option<MaterialId> {
        self.input
            .model
            .regions
            .iter()
            .find(|candidate| candidate.id == region)
            .map(|candidate| candidate.material)
    }

    fn timed_material_at(
        &self,
        region: RegionId,
        point: Point2,
    ) -> Result<TimedDirectionalWaveCoefficients, SolutionIndicatorError> {
        let model = &self.input.model;
        let result = match &self.runtime {
            Some(runtime) => crate::wave::evaluate_timed_directional_material_library_at(
                model.physics,
                &model.materials,
                &model.regions,
                region,
                point,
                self.snapshot.time,
                runtime,
            ),
            None => model
                .as_model()
                .directional_material_at(region, point)
                .map(TimedDirectionalWaveCoefficients::fixed),
        };
        result.map_err(|error| SolutionIndicatorError::MaterialEvaluation {
            region,
            point,
            reason: error.to_string(),
        })
    }

    fn recover(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.mesh.triangles.len() {
            self.phase = IndicatorPhase::Estimate(0);
            return Ok(());
        }
        let triangle = self.mesh.triangles[index];
        let geometry = element_geometry(&self.mesh, triangle.vertices)?;
        let nodes = self.operator.element_nodes()[index].map(|node| node as usize);
        let material =
            self.material_samples[index].ok_or(SolutionIndicatorError::InvalidMaterials)?;
        for local in 0..3 {
            let mut barycentric = [0.0; 3];
            barycentric[local] = 1.0;
            let gradients = enriched_quadratic_basis_gradients(barycentric, geometry.gradients);
            let displacement = gradient(&self.snapshot.displacement, nodes, gradients);
            let entry = self
                .recovery
                .entry((triangle.vertices[local], triangle.region))
                .or_default();
            entry.displacement = entry.displacement
                + material.vertex_stiffness[local].apply(displacement) * geometry.area;
            if self.canonical.is_none() {
                let velocity = gradient(&self.snapshot.velocity, nodes, gradients);
                entry.velocity = entry.velocity
                    + material.vertex_stiffness[local].apply(velocity) * geometry.area;
            }
            entry.weight += geometry.area;
        }
        self.phase = IndicatorPhase::Recover(index + 1);
        Ok(())
    }

    fn estimate(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.mesh.triangles.len() {
            self.phase = IndicatorPhase::Jump(0);
            return Ok(());
        }
        let triangle = self.mesh.triangles[index];
        let geometry = element_geometry(&self.mesh, triangle.vertices)?;
        let nodes = self.operator.element_nodes()[index].map(|node| node as usize);
        let material =
            self.material_samples[index].ok_or(SolutionIndicatorError::InvalidMaterials)?;
        let omega = (std::f64::consts::TAU * self.options.forcing_frequency_hz).max(1.0);
        let recovered = triangle.vertices.map(|vertex| {
            let value = self.recovery[&(vertex, triangle.region)];
            (
                value.displacement / value.weight,
                value.velocity / value.weight,
            )
        });
        let mut estimate = ElementEstimate {
            area: geometry.area,
            edge: geometry.maximum_edge,
            ..Default::default()
        };
        let substitutes = self.substitutes_canonical_gradients();
        let mut scalar_energy = 0.0;
        for ((barycentric, weight), coefficients) in
            quadrature().into_iter().zip(material.quadrature)
        {
            let basis = enriched_quadratic_basis(barycentric);
            let gradients = enriched_quadratic_basis_gradients(barycentric, geometry.gradients);
            let u = scalar(&self.snapshot.displacement, nodes, basis);
            let v = scalar(&self.snapshot.velocity, nodes, basis);
            let grad_u = gradient(&self.snapshot.displacement, nodes, gradients);
            let recovered_u = recovered[0].0 * barycentric[0]
                + recovered[1].0 * barycentric[1]
                + recovered[2].0 * barycentric[2];
            let flux_u = coefficients.stiffness.apply(grad_u);
            let stiffness_scale = coefficients.geometric_mean_stiffness();
            let displacement_recovery =
                weight * geometry.area * (flux_u - recovered_u).dot(flux_u - recovered_u)
                    / stiffness_scale;
            // Still reported when it is not used, because the breakdown is
            // what shows the substitution doing its job.
            estimate.displacement_recovery += displacement_recovery;
            if !self.substitutes_canonical_gradients() {
                estimate.recovery += displacement_recovery;
            }
            if self.canonical.is_none() {
                let grad_v = gradient(&self.snapshot.velocity, nodes, gradients);
                let recovered_v = recovered[0].1 * barycentric[0]
                    + recovered[1].1 * barycentric[1]
                    + recovered[2].1 * barycentric[2];
                let flux_v = coefficients.stiffness.apply(grad_v);
                let velocity_recovery =
                    weight * geometry.area * (flux_v - recovered_v).dot(flux_v - recovered_v)
                        / (omega * omega * stiffness_scale);
                estimate.velocity_recovery += velocity_recovery;
                estimate.recovery += velocity_recovery;
                let a = scalar(&self.snapshot.acceleration, nodes, basis);
                let source = scalar(&self.snapshot.volume_acceleration, nodes, basis);
                let hessians = enriched_quadratic_basis_hessians(barycentric, geometry.gradients);
                let hessian_u = tensor(&self.snapshot.displacement, nodes, hessians);
                let residual = coefficients.mass_density * (a - source) + coefficients.damping * v
                    - coefficients.stiffness.contract(hessian_u)
                    - material.stiffness_divergence.dot(grad_u);
                estimate.cell_residual +=
                    weight * geometry.area * geometry.maximum_edge.powi(2) * residual.powi(2)
                        / stiffness_scale;
            }
            scalar_energy += weight
                * geometry.area
                * (coefficients.stiffness.quadratic_form(grad_u)
                    + coefficients.mass_density * (omega * omega * u * u + v * v));
        }
        // An estimate is relative to an energy in its residual's own units.
        // The scalar terms differentiate the displayed field, so they measure
        // against `A∇u·∇u`; the solver-flux terms measure the flux integrated
        // in time, whose store is the solver's own. That scalar energy is one
        // time derivative higher - `ω²` times the store for a component of
        // frequency `ω` - so dividing the flux terms by it read an estimate
        // that fell as the field's frequency rose.
        if !substitutes {
            estimate.energy += scalar_energy;
            self.total_energy += scalar_energy;
        }
        self.total_area += estimate.area;
        if let Some(canonical) = &self.canonical {
            estimate.recovery += canonical.element_complementary_recovery[index];
            // Only where the scalar jump stepped aside for it. A supplement
            // can carry the term without the estimator having substituted,
            // and adding both would count one defect twice.
            if substitutes {
                estimate.interior_jump += canonical.element_complementary_jump[index];
            }
            estimate.cell_residual += canonical.element_cell_residual[index];
            estimate.boundary_residual += canonical.element_boundary_residual[index];
            estimate.energy += canonical.element_energy[index];
            self.total_energy += canonical.element_energy[index];
        }
        self.estimates[index] = estimate;
        self.phase = IndicatorPhase::Estimate(index + 1);
        Ok(())
    }

    fn jump(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.edge_list.len() {
            self.phase = IndicatorPhase::Boundary(0);
            return Ok(());
        }
        let (edge, sides) = &self.edge_list[index];
        if sides.len() == 2 && !self.substitutes_canonical_gradients() {
            let points = [
                self.mesh.vertices[edge.0].point,
                self.mesh.vertices[edge.1].point,
            ];
            let length = (points[1] - points[0]).norm();
            let mut integrals = [0.0; 2];
            for (fraction, weight) in [
                (0.112_701_665_379_258_3, 5.0 / 18.0),
                (0.5, 8.0 / 18.0),
                (0.887_298_334_620_741_7, 5.0 / 18.0),
            ] {
                let point = points[0].lerp(points[1], fraction);
                let mut jump = 0.0;
                let mut stiffnesses = [0.0; 2];
                for (side, triangle_index) in sides.iter().enumerate() {
                    let triangle = self.mesh.triangles[*triangle_index];
                    let geometry = element_geometry(&self.mesh, triangle.vertices)?;
                    let barycentric = barycentric(point, geometry.points)
                        .ok_or(SolutionIndicatorError::InvalidMesh)?;
                    let gradients =
                        enriched_quadratic_basis_gradients(barycentric, geometry.gradients);
                    let nodes =
                        self.operator.element_nodes()[*triangle_index].map(|node| node as usize);
                    let grad = gradient(&self.snapshot.displacement, nodes, gradients);
                    let stiffness = self.material_at(triangle.region, point)?.stiffness;
                    stiffnesses[side] = stiffness.determinant().sqrt();
                    jump += stiffness
                        .apply(grad)
                        .dot(outward_normal(geometry.points, points));
                }
                for (integral, stiffness) in integrals.iter_mut().zip(stiffnesses) {
                    *integral += weight * length * jump * jump / stiffness;
                }
            }
            for (triangle_index, integral) in sides.iter().zip(integrals) {
                self.estimates[*triangle_index].interior_jump += 0.5 * length * integral;
            }
        }
        self.phase = IndicatorPhase::Jump(index + 1);
        Ok(())
    }

    fn boundary(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.boundary_records.len() {
            self.phase = if self.options.field_reach.is_some() {
                IndicatorPhase::ReachMark(0)
            } else {
                IndicatorPhase::Target(0)
            };
            return Ok(());
        }
        let record = self.boundary_records[index];
        if matches!(record.condition, FaceBoundaryCondition::SecondOrderOutgoing)
            || (self.canonical.is_some() && record.pair.is_some())
        {
            // Direct gap and nonlocal outgoing states are assessed from their
            // accepted endpoint equations, not reinterpreted as the retired
            // scalar auxiliary potential. No state holds that potential any
            // more, so a scalar estimate has no memory to read a second-order
            // wall's residual from and leaves its edges out as well.
            self.report.boundary_edges_evaluated += 1;
            self.phase = IndicatorPhase::Boundary(index + 1);
            return Ok(());
        }
        let triangle = self.mesh.triangles[record.triangle];
        let geometry = element_geometry(&self.mesh, triangle.vertices)?;
        let edge_points = [
            self.operator.node_points()[record.nodes[0]],
            self.operator.node_points()[record.nodes[2]],
        ];
        let length = (edge_points[1] - edge_points[0]).norm();
        if !length.is_finite() || length <= 0.0 {
            return Err(SolutionIndicatorError::InvalidMesh);
        }
        let normal = outward_normal(geometry.points, edge_points);
        let paired_nodes = if let Some((key, slot, ratio, stiffness)) = record.pair {
            let pair = self
                .boundary_pairs
                .get(&key)
                .ok_or(SolutionIndicatorError::InvalidMesh)?;
            let partner_index = pair[1 - slot].ok_or(SolutionIndicatorError::InvalidMesh)?;
            let partner = self.boundary_records[partner_index];
            let Some((partner_key, partner_slot, partner_ratio, partner_stiffness)) = partner.pair
            else {
                return Err(SolutionIndicatorError::InvalidMesh);
            };
            // As the operator springs it, from the stiffness on both sides.
            let spring = ratio * (stiffness * partner_stiffness).sqrt();
            if partner_key != key
                || partner_slot == slot
                || (partner_ratio - ratio).abs() > 1.0e-12 * ratio.abs().max(1.0)
                || [0, 2].into_iter().any(|endpoint| {
                    (self.operator.node_points()[record.nodes[endpoint]]
                        - self.operator.node_points()[partner.nodes[endpoint]])
                        .norm()
                        > 1.0e-10 * length.max(1.0)
                })
            {
                return Err(SolutionIndicatorError::InvalidMesh);
            }
            Some((partner.nodes, spring))
        } else {
            None
        };
        // Where the gradient terms read the solver's own flux, so does the
        // wall: `∇(Q/M)` carries a mass's lumping pattern and an oscillator's
        // nodal force, neither of which converges at a wall.
        let wall = match self
            .canonical
            .as_ref()
            .map(|canonical| &canonical.wall_flux)
        {
            Some(walls) if self.substitutes_canonical_gradients() => {
                let face = walls
                    .get(&edge_key(record.vertices))
                    .ok_or(SolutionIndicatorError::InvalidMesh)?;
                if face.element != record.triangle {
                    return Err(SolutionIndicatorError::InvalidMesh);
                }
                // Stored from the lower-indexed vertex; the Gauss points
                // are symmetric, so the other direction reads them reversed.
                Some((*face, record.vertices[0] < record.vertices[1]))
            }
            _ => None,
        };
        let mut integral = 0.0;
        for (slot, (fraction, weight)) in line_quadrature().into_iter().enumerate() {
            let point = edge_points[0].lerp(edge_points[1], fraction);
            let timed = self.timed_material_at(record.region, point)?;
            let material = timed.instantaneous;
            let barycentric =
                barycentric(point, geometry.points).ok_or(SolutionIndicatorError::InvalidMesh)?;
            let gradients = enriched_quadratic_basis_gradients(barycentric, geometry.gradients);
            let nodes = self.operator.element_nodes()[record.triangle].map(|node| node as usize);
            let flux = material
                .stiffness
                .apply(gradient(&self.snapshot.displacement, nodes, gradients))
                .dot(normal);
            let displacement = line_scalar(&self.snapshot.displacement, record.nodes, fraction);
            let velocity = line_scalar(&self.snapshot.velocity, record.nodes, fraction);
            if let FaceBoundaryCondition::Dirichlet { signal } = record.condition {
                self.report.maximum_dirichlet_mismatch = self
                    .report
                    .maximum_dirichlet_mismatch
                    .max((displacement - signal.value(self.snapshot.time)).abs());
                continue;
            }
            if let Some((face, forward)) = wall {
                let slot = if forward { slot } else { 2 - slot };
                // What the kick imposes on the time-integrated flux: nothing
                // on a reflecting wall, the integrated load on a Neumann one
                // (a pulse as authored), and `−Z u` on an absorbing one,
                // whose kick term is `−d u` at the impedance the step freezes.
                let imposed = match record.condition {
                    FaceBoundaryCondition::Reflecting => 0.0,
                    FaceBoundaryCondition::Neumann { signal } => {
                        CanonicalRateDrive::authored(signal, SOURCE_ANCHOR_TIME)
                            .and_then(|drive| drive.value(self.snapshot.time))
                            .map_err(|_| SolutionIndicatorError::InvalidMesh)?
                    }
                    FaceBoundaryCondition::Impedance { ratio } => {
                        -ratio * timed.authored.normal_impedance(normal) * displacement
                    }
                    _ => return Err(SolutionIndicatorError::InvalidMesh),
                };
                let residual = face.normal_flux[slot] - imposed;
                integral += weight * length * residual * residual / face.scale[slot];
                continue;
            }
            let mut residual = match record.condition {
                FaceBoundaryCondition::Reflecting => flux,
                FaceBoundaryCondition::Neumann { signal } => {
                    flux - signal.value(self.snapshot.time)
                }
                FaceBoundaryCondition::Impedance { ratio } => {
                    // The impedance the wall applies, which a driven step
                    // freezes at the authored medium (`forced_kick`). The
                    // instantaneous one would charge that documented
                    // approximation to the mesh on every cycle of a drive.
                    let impedance = ratio * timed.authored.normal_impedance(normal);
                    flux + impedance * velocity
                }
                FaceBoundaryCondition::Dirichlet { .. }
                | FaceBoundaryCondition::SecondOrderOutgoing => unreachable!(),
                FaceBoundaryCondition::ElectricWall | FaceBoundaryCondition::MagneticWall => {
                    unreachable!()
                }
            };
            if let Some((partner, spring)) = paired_nodes {
                residual += spring
                    * (displacement - line_scalar(&self.snapshot.displacement, partner, fraction));
            }
            integral += weight * length * residual * residual / material.geometric_mean_stiffness();
        }
        self.estimates[record.triangle].boundary_residual += length * integral;
        self.report.boundary_edges_evaluated += 1;
        self.phase = IndicatorPhase::Boundary(index + 1);
        Ok(())
    }

    /// Marks where the field is: the elements whose energy density exceeds
    /// the reach's holding energy spread over the domain.
    fn reach_mark(&mut self, index: usize) {
        let Some(reach) = self.options.field_reach else {
            self.phase = IndicatorPhase::Target(0);
            return;
        };
        if index == 0 {
            let (low, high) = self.mesh.vertices.iter().fold(
                (
                    Point2::new(f64::INFINITY, f64::INFINITY),
                    Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
                ),
                |(low, high), vertex| {
                    (
                        Point2::new(low.x.min(vertex.point.x), low.y.min(vertex.point.y)),
                        Point2::new(high.x.max(vertex.point.x), high.y.max(vertex.point.y)),
                    )
                },
            );
            self.reach_raster = Some(FieldReachRaster::new(low, high));
            self.report.field_reach = reach.horizon * reach.speed_factor * self.fastest_wave_speed;
        }
        if index == self.mesh.triangles.len() {
            self.phase = IndicatorPhase::ReachTransform(0);
            return;
        }
        let estimate = self.estimates[index];
        if estimate.energy * self.total_area > reach.holding_energy * estimate.area {
            let points = self.mesh.triangles[index]
                .vertices
                .map(|vertex| self.mesh.vertices[vertex].point);
            if let Some(raster) = &mut self.reach_raster {
                raster.mark(points);
            }
        }
        self.phase = IndicatorPhase::ReachMark(index + 1);
    }

    fn reach_transform(&mut self, line: usize) {
        let Some(raster) = &mut self.reach_raster else {
            self.phase = IndicatorPhase::Target(0);
            return;
        };
        if line == raster.lines() {
            self.reach_distances = vec![f64::INFINITY; self.mesh.triangles.len()];
            self.phase = IndicatorPhase::ReachRead(0);
            return;
        }
        raster.transform_line(line);
        self.phase = IndicatorPhase::ReachTransform(line + 1);
    }

    fn reach_read(&mut self, index: usize) {
        if index == self.mesh.triangles.len() {
            self.reach_raster = None;
            self.phase = IndicatorPhase::Target(0);
            return;
        }
        if let Some(raster) = &self.reach_raster {
            let points = self.mesh.triangles[index]
                .vertices
                .map(|vertex| self.mesh.vertices[vertex].point);
            self.reach_distances[index] = raster.distance(points);
        }
        self.phase = IndicatorPhase::ReachRead(index + 1);
    }

    /// The energy the field's error is measured against: its own, or the
    /// floor where it holds less.
    fn measured_energy(&self) -> f64 {
        self.total_energy.max(self.options.error_energy_floor)
    }

    /// The largest element allowed at element `index`: the authored size
    /// within the field's reach, growing linearly to the largest allowed at
    /// twice it, and the largest allowed everywhere without a reach.
    fn largest_allowed(&mut self, index: usize) -> f64 {
        let (minimum, maximum) = (
            self.options.minimum_edge_length,
            self.options.maximum_edge_length,
        );
        let (Some(reach), Some(distance)) =
            (self.options.field_reach, self.reach_distances.get(index))
        else {
            return maximum;
        };
        let authored = reach.authored_edge.clamp(minimum, maximum);
        let extent = self.report.field_reach;
        let share = if extent > 0.0 {
            ((distance - extent) / extent).clamp(0.0, 1.0)
        } else if *distance > 0.0 {
            1.0
        } else {
            0.0
        };
        let largest = authored + (maximum - authored) * share;
        if largest < maximum {
            self.report.reach_held_elements += 1;
        }
        largest
    }

    fn target(&mut self, index: usize) -> Result<(), SolutionIndicatorError> {
        if index == self.mesh.triangles.len() {
            self.phase = IndicatorPhase::Grade { pass: 0, edge: 0 };
            return Ok(());
        }
        let estimate = self.estimates[index];
        // An element's error is weighed against its share of the whole
        // field's energy, at the field's mean density over the domain, not
        // against its own: the global estimate is the same sum, so an element
        // at the target's share holds the target exactly, and where the field
        // is weak its error is as small as it is. Against its own energy a
        // nearly empty element read its leftovers over themselves and ranked
        // first: the tenth of the box an estimate of a ring or a packet ranked
        // highest held under 4% of the error the best tenth held, where its
        // contributions ranked held 93-99% (AMR-02, 2026-11-04), and a
        // refinement spent its splits where there was no field.
        let share = self.measured_energy().max(f64::MIN_POSITIVE) * estimate.area
            / self.total_area.max(f64::MIN_POSITIVE);
        let residual = estimate.recovery
            + estimate.cell_residual
            + estimate.interior_jump
            + estimate.boundary_residual;
        let dormant = self.options.dormant_below_energy > 0.0
            && self.total_energy <= self.options.dormant_below_energy;
        let indicator = if dormant {
            0.0
        } else {
            self.indicator_calibration() * (residual / share).sqrt()
        };
        let scale = if indicator <= f64::MIN_POSITIVE {
            self.options.maximum_scale
        } else {
            (self.options.relative_tolerance / indicator)
                .sqrt()
                .clamp(self.options.minimum_scale, self.options.maximum_scale)
        };
        let material =
            self.material_samples[index].ok_or(SolutionIndicatorError::InvalidMaterials)?;
        // Carrying a forced wavelength is a floor, not an error target: too few
        // elements across a wave is wrong however small the estimate reads. It
        // applies wherever the material carries that wave, so which of the two
        // rules set this element's size is worth keeping - only one of them
        // answers to an accuracy target.
        let resolved_frequency_hz = self
            .options
            .forcing_frequency_hz
            .max(self.options.band_edge_hz)
            .max(material.harmonic_frequency_hz);
        let wavelength_target = (resolved_frequency_hz > 0.0).then(|| {
            material.minimum_wave_speed
                / (resolved_frequency_hz * self.options.elements_per_wavelength)
        });
        // A travelling modulation patterns the coefficients themselves, so
        // the same elements-per-wavelength rule applies to that pattern
        // whether or not a wave is riding on it, in the material carrying it.
        let wavelength_target = if material.pattern_wavelength.is_finite() {
            let pattern = material.pattern_wavelength / self.options.elements_per_wavelength;
            Some(wavelength_target.map_or(pattern, |wave: f64| wave.min(pattern)))
        } else {
            wavelength_target
        };
        if let Some(wavelength) = wavelength_target {
            self.report.smallest_wavelength_target =
                self.report.smallest_wavelength_target.min(wavelength);
        }
        let error_target = (estimate.edge * scale).clamp(
            self.options.minimum_edge_length,
            self.options.maximum_edge_length,
        );
        let largest = self.largest_allowed(index);
        let limit_target = wavelength_target
            .unwrap_or(largest)
            .clamp(self.options.minimum_edge_length, largest);
        self.limit_bound[index] = estimate.edge > 1.05 * limit_target;
        self.reach_bound[index] = self.limit_bound[index]
            && largest < self.options.maximum_edge_length
            && limit_target >= largest;
        let target = error_target.min(limit_target);
        self.indicators[index] = indicator;
        self.targets[index] = target;
        self.limit_targets[index] = limit_target;
        self.report.minimum_indicator = self.report.minimum_indicator.min(indicator);
        self.report.maximum_indicator = self.report.maximum_indicator.max(indicator);
        self.phase = IndicatorPhase::Target(index + 1);
        Ok(())
    }

    fn grade(&mut self, pass: usize, edge: usize) {
        if pass == 2 {
            self.phase = IndicatorPhase::Finish;
            return;
        }
        if edge == self.edge_list.len() {
            self.phase = IndicatorPhase::Grade {
                pass: pass + 1,
                edge: 0,
            };
            return;
        }
        let sides = &self.edge_list[edge].1;
        if sides.len() == 2 {
            let ratio = self.options.grading_ratio;
            grade_across(&mut self.targets, [sides[0], sides[1]], ratio);
            grade_across(&mut self.limit_targets, [sides[0], sides[1]], ratio);
        }
        self.phase = IndicatorPhase::Grade {
            pass,
            edge: edge + 1,
        };
    }

    fn finish(&mut self) -> SolutionIndicatorResult {
        for estimate in &self.estimates {
            self.report.recovery_contribution += estimate.recovery;
            self.report.displacement_recovery_contribution += estimate.displacement_recovery;
            self.report.velocity_recovery_contribution += estimate.velocity_recovery;
            self.report.cell_residual_contribution += estimate.cell_residual;
            self.report.interior_jump_contribution += estimate.interior_jump;
            self.report.boundary_residual_contribution += estimate.boundary_residual;
        }
        let per_triangle = |targets: &[f64]| {
            targets
                .iter()
                .map(|target| [*target; 3])
                .collect::<Vec<_>>()
        };
        let triangle_targets = per_triangle(&self.targets);
        let limit_targets = per_triangle(&self.limit_targets);
        self.report.minimum_target = self.targets.iter().copied().fold(f64::INFINITY, f64::min);
        self.report.maximum_target = self.targets.iter().copied().fold(0.0, f64::max);
        self.report.total_energy = self.total_energy;
        self.report.total_residual = self.report.recovery_contribution
            + self.report.cell_residual_contribution
            + self.report.interior_jump_contribution
            + self.report.boundary_residual_contribution;
        if let Some(canonical) = &self.canonical {
            self.report.canonical_drift_contribution = canonical.drift_contribution;
            self.report.complementary_recovery_contribution =
                canonical.complementary_recovery_contribution;
            self.report.complementary_jump_contribution = canonical.complementary_jump_contribution;
            self.report.thin_gap_history_contribution = canonical.thin_gap_contribution;
            self.report.outgoing_history_contribution = canonical.outgoing_contribution;
        }
        self.report.dormant = self.options.dormant_below_energy > 0.0
            && self.total_energy <= self.options.dormant_below_energy;
        // A field with no meaningful energy has no relative error to speak of,
        // whatever the residuals of its numerical dust add up to.
        self.report.global_indicator = if self.total_energy > 0.0 && !self.report.dormant {
            self.indicator_calibration()
                * (self.report.total_residual / self.measured_energy()).sqrt()
        } else {
            0.0
        };
        let mut coarsen_elements = Vec::new();
        for (index, (triangle, target)) in self.mesh.triangles.iter().zip(&self.targets).enumerate()
        {
            let points = triangle
                .vertices
                .map(|vertex| self.mesh.vertices[vertex].point);
            let lengths = [
                (points[1] - points[0]).norm(),
                (points[2] - points[1]).norm(),
                (points[0] - points[2]).norm(),
            ];
            if lengths.iter().copied().fold(0.0, f64::max) > 1.05 * target {
                self.report.refine_candidates += 1;
                // Only an element past its own resolution floor is a limit
                // candidate, which refines whatever the estimate reads. One
                // that grading pulled below its edge belongs to the error
                // refinement it grades out from, and answers to the global
                // accuracy gate with it.
                if self.limit_bound[index] {
                    self.report.limit_refine_candidates += 1;
                    if self.reach_bound[index] {
                        self.report.reach_refine_candidates += 1;
                    }
                } else {
                    self.report.error_refine_candidates += 1;
                }
            }
            if lengths
                .iter()
                .any(|length| *length < self.options.coarsen_ratio * target)
            {
                self.report.coarsen_candidates += 1;
                coarsen_elements.push(index);
            }
        }
        let field = |targets| {
            Arc::new(AdaptiveSizeField::new(
                self.mesh.clone(),
                targets,
                self.options.minimum_edge_length,
                self.options.maximum_edge_length,
            ))
        };
        SolutionIndicatorResult {
            field: field(triangle_targets),
            limit_field: field(limit_targets),
            element_indicators: self.indicators.clone(),
            element_targets: self.targets.clone(),
            coarsen_elements,
            report: self.report.clone(),
        }
    }
}

#[derive(Clone, Copy)]
struct ElementGeometry {
    points: [Point2; 3],
    gradients: [Point2; 3],
    area: f64,
    maximum_edge: f64,
}

/// Holds two neighbouring targets within `ratio` of each other by shrinking
/// the larger.
fn grade_across(targets: &mut [f64], [a, b]: [usize; 2], ratio: f64) {
    let low = targets[a].min(targets[b]);
    if targets[a].max(targets[b]) > low * ratio {
        if targets[a] > targets[b] {
            targets[a] = low * ratio;
        } else {
            targets[b] = low * ratio;
        }
    }
}

fn element_geometry(
    mesh: &TriMesh,
    vertices: [usize; 3],
) -> Result<ElementGeometry, SolutionIndicatorError> {
    if vertices.iter().any(|vertex| *vertex >= mesh.vertices.len()) {
        return Err(SolutionIndicatorError::InvalidMesh);
    }
    let points = vertices.map(|vertex| mesh.vertices[vertex].point);
    let twice_area = (points[1] - points[0]).cross(points[2] - points[0]);
    if !twice_area.is_finite() || twice_area <= 0.0 {
        return Err(SolutionIndicatorError::InvalidMesh);
    }
    let gradients = [
        Point2::new(points[1].y - points[2].y, points[2].x - points[1].x) / twice_area,
        Point2::new(points[2].y - points[0].y, points[0].x - points[2].x) / twice_area,
        Point2::new(points[0].y - points[1].y, points[1].x - points[0].x) / twice_area,
    ];
    let maximum_edge = [
        (points[1] - points[0]).norm(),
        (points[2] - points[1]).norm(),
        (points[0] - points[2]).norm(),
    ]
    .into_iter()
    .fold(0.0, f64::max);
    Ok(ElementGeometry {
        points,
        gradients,
        area: 0.5 * twice_area,
        maximum_edge,
    })
}

fn scalar(values: &[f64], nodes: [usize; 7], basis: [f64; 7]) -> f64 {
    nodes
        .into_iter()
        .zip(basis)
        .map(|(node, weight)| values[node] * weight)
        .sum()
}

fn gradient(values: &[f64], nodes: [usize; 7], basis: [Point2; 7]) -> Point2 {
    nodes
        .into_iter()
        .zip(basis)
        .fold(Point2::default(), |sum, (node, weight)| {
            sum + weight * values[node]
        })
}

fn tensor(
    values: &[f64],
    nodes: [usize; 7],
    basis: [crate::SymmetricTensor2; 7],
) -> crate::SymmetricTensor2 {
    nodes
        .into_iter()
        .zip(basis)
        .fold(crate::SymmetricTensor2::default(), |sum, (node, weight)| {
            let value = values[node];
            crate::SymmetricTensor2::new(
                sum.xx + weight.xx * value,
                sum.xy + weight.xy * value,
                sum.yy + weight.yy * value,
            )
        })
}

fn barycentric_point(points: [Point2; 3], weights: [f64; 3]) -> Point2 {
    points
        .into_iter()
        .zip(weights)
        .fold(Point2::default(), |point, (vertex, weight)| {
            point + vertex * weight
        })
}

fn line_scalar(values: &[f64], nodes: [usize; 3], fraction: f64) -> f64 {
    let basis = [
        (1.0 - fraction) * (1.0 - 2.0 * fraction),
        4.0 * fraction * (1.0 - fraction),
        fraction * (2.0 * fraction - 1.0),
    ];
    nodes
        .into_iter()
        .zip(basis)
        .map(|(node, weight)| values[node] * weight)
        .sum()
}

fn line_quadrature() -> [(f64, f64); 3] {
    [
        (0.112_701_665_379_258_3, 5.0 / 18.0),
        (0.5, 8.0 / 18.0),
        (0.887_298_334_620_741_7, 5.0 / 18.0),
    ]
}

fn edge_key([a, b]: [usize; 2]) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn outward_normal(triangle: [Point2; 3], edge: [Point2; 2]) -> Point2 {
    let tangent = edge[1] - edge[0];
    let mut normal = Point2::new(tangent.y, -tangent.x) / tangent.norm();
    let third = triangle
        .into_iter()
        .find(|point| *point != edge[0] && *point != edge[1])
        .unwrap();
    if normal.dot(third - edge[0]) > 0.0 {
        normal = normal * -1.0;
    }
    normal
}

fn bin_index(point: Point2, minimum: Point2, cell: Point2, dimension: usize) -> [usize; 2] {
    let index = |value: f64, min: f64, width: f64| {
        (((value - min) / width).floor() as isize).clamp(0, dimension as isize - 1) as usize
    };
    [
        index(point.x, minimum.x, cell.x),
        index(point.y, minimum.y, cell.y),
    ]
}

fn barycentric(point: Point2, triangle: [Point2; 3]) -> Option<[f64; 3]> {
    let denominator = (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]);
    if !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let w1 = (point - triangle[0]).cross(triangle[2] - triangle[0]) / denominator;
    let w2 = (triangle[1] - triangle[0]).cross(point - triangle[0]) / denominator;
    let values = [1.0 - w1 - w2, w1, w2];
    values
        .iter()
        .all(|value| *value >= -1.0e-10 && *value <= 1.0 + 1.0e-10)
        .then_some(values)
}

fn quadrature() -> [([f64; 3], f64); 6] {
    const A: f64 = 0.445_948_490_915_965;
    const B: f64 = 0.108_103_018_168_070;
    const C: f64 = 0.091_576_213_509_771;
    const D: f64 = 0.816_847_572_980_459;
    const W0: f64 = 0.223_381_589_678_011;
    const W1: f64 = 0.109_951_743_655_322;
    [
        ([A, A, B], W0),
        ([A, B, A], W0),
        ([B, A, A], W0),
        ([C, C, D], W1),
        ([C, D, C], W1),
        ([D, C, C], W1),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scenes::*;
    use crate::{
        BACKGROUND_REGION, CanonicalSource, CurveId, CurveNode, CurveSpan, CurveSpanId,
        CurveSpline, CurveTraceSide, DomainRect, FaceRegionAssignment, Material, MaterialId,
        MeshAdaptationJob, MeshAdaptationOptions, MeshAdaptationState, MeshQuality, MeshTriangle,
        MeshVertex, MeshingOptions, OpenCubicSpline, OuterBoundaryCondition,
        OuterBoundaryConditions, OuterSide, Region, SpanBehavior, TimeSignal, TopologyCurve,
        TopologyGeometry, TopologyScene, TopologyVertex, TopologyVertexId, TopologyVertexLocation,
        compile_topology, mesh_topology_plan,
    };

    /// The unit square in two triangles, with the plan of its rectangle.
    fn square() -> Arc<Meshed> {
        let mesh = TriMesh {
            geometry_revision: 4,
            mesh_revision: 7,
            vertices: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                .into_iter()
                .map(|[x, y]| MeshVertex {
                    point: Point2::new(x, y),
                    boundary: None,
                    trace: None,
                })
                .collect(),
            triangles: vec![
                MeshTriangle {
                    vertices: [0, 1, 2],
                    region: BACKGROUND_REGION,
                },
                MeshTriangle {
                    vertices: [0, 2, 3],
                    region: BACKGROUND_REGION,
                },
            ],
            boundary_edges: vec![],
            requested_sizes: vec![],
            quality: MeshQuality {
                minimum_angle_degrees: 45.0,
                maximum_edge_length: 2.0_f64.sqrt(),
            },
        };
        Arc::new(Meshed::by_hand(
            mesh,
            box_plan(DomainRect::new(0.0, 1.0, 0.0, 1.0)),
        ))
    }

    fn setup() -> (Arc<Meshed>, Arc<QuadraticWaveOperator>, TopologyScene) {
        let mesh = square();
        let scene = TopologyScene {
            outer_boundaries: OuterBoundaryConditions::default(),
            ..TopologyScene::default()
        };
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        (mesh, operator, scene)
    }

    fn snapshot(
        mesh: &TriMesh,
        operator: &QuadraticWaveOperator,
        value: impl Fn(Point2) -> f64,
    ) -> QuadraticSolutionSnapshot {
        let displacement = operator.node_points().iter().copied().map(value).collect();
        let zeros = vec![0.0; operator.degrees_of_freedom()];
        QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement,
            velocity: zeros.clone(),
            acceleration: zeros.clone(),
            volume_acceleration: zeros,
            time: 0.25,
            time_step: 0.01,
        }
    }

    fn meshed_setup(
        scene: TopologyScene,
        revision: u64,
    ) -> (Arc<Meshed>, Arc<QuadraticWaveOperator>, TopologyScene) {
        let mesh = Arc::new(
            meshed(
                &scene,
                revision,
                MeshingOptions {
                    curve_tolerance: 1.0e-3,
                    target_edge_length: 0.18,
                    minimum_angle_degrees: 12.0,
                    max_vertices: 20_000,
                    max_triangles: 40_000,
                    max_refinement_steps: 20_000,
                },
            )
            .unwrap(),
        );
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        (mesh, operator, scene)
    }

    fn constant_signal(value: f64) -> TimeSignal {
        TimeSignal::harmonic(value, 0.0, 1.0, 0.0)
    }

    fn test_boundary_nodes(
        mesh: &TriMesh,
        operator: &QuadraticWaveOperator,
        edge: &crate::BoundaryEdge,
    ) -> [usize; 3] {
        let (triangle_index, triangle) = mesh
            .triangles
            .iter()
            .enumerate()
            .find(|(_, triangle)| {
                edge.vertices
                    .iter()
                    .all(|vertex| triangle.vertices.contains(vertex))
            })
            .unwrap();
        let a = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == edge.vertices[0])
            .unwrap();
        let b = triangle
            .vertices
            .iter()
            .position(|vertex| *vertex == edge.vertices[1])
            .unwrap();
        let midpoint = match (a.min(b), a.max(b)) {
            (0, 1) => 3,
            (1, 2) => 4,
            (0, 2) => 5,
            _ => unreachable!(),
        };
        [
            edge.vertices[0],
            operator.element_nodes()[triangle_index][midpoint] as usize,
            edge.vertices[1],
        ]
    }

    fn run(
        mut job: SolutionIndicatorJob,
        budget: usize,
    ) -> Result<SolutionIndicatorResult, SolutionIndicatorError> {
        loop {
            if let Some(result) = job.advance(budget) {
                return result;
            }
        }
    }

    fn topology_setup(
        geometry: TopologyGeometry,
        revision: u64,
    ) -> (
        TopologyMeshPlan,
        Arc<TriMesh>,
        Arc<QuadraticWaveOperator>,
        TopologyScene,
    ) {
        let topology = compile_topology(&geometry, revision).unwrap();
        let assignments = topology
            .faces
            .iter()
            .enumerate()
            .map(|(index, face)| FaceRegionAssignment {
                face: face.id,
                region: Some(RegionId(index as u64 + 1)),
            })
            .collect::<Vec<_>>();
        let plan = TopologyMeshPlan::new(&topology, &assignments).unwrap();
        let mesh = Arc::new(
            mesh_topology_plan(
                &plan,
                revision + 100,
                MeshingOptions {
                    target_edge_length: 0.3,
                    minimum_angle_degrees: 8.0,
                    max_vertices: 20_000,
                    max_triangles: 40_000,
                    max_refinement_steps: 20_000,
                    ..MeshingOptions::default()
                },
            )
            .unwrap(),
        );
        let scene = TopologyScene {
            regions: assignments
                .iter()
                .map(|assignment| Region {
                    id: assignment.region.unwrap(),
                    material: crate::DEFAULT_MATERIAL,
                    frame: crate::MaterialFrame::world(),
                })
                .collect(),
            ..TopologyScene::default()
        };
        let operator = Arc::new(
            QuadraticWaveOperator::assemble_topology(
                &mesh,
                &plan,
                TopologyWaveModel::from_topology_scene(&scene),
            )
            .unwrap(),
        );
        (plan, mesh, operator, scene)
    }

    fn crossing_dividers() -> TopologyGeometry {
        let ids = [
            TopologyVertexId(1),
            TopologyVertexId(2),
            TopologyVertexId(3),
            TopologyVertexId(4),
        ];
        let make_curve = |id, points: Vec<Point2>, endpoints: [TopologyVertexId; 2]| {
            let mut curve = TopologyCurve::new(
                CurveId(id),
                CurveSpline::Open(OpenCubicSpline::polyline(points).unwrap()),
                vec![CurveSpan {
                    id: CurveSpanId(id),
                    behavior: SpanBehavior::Transmitting,
                }],
            )
            .unwrap();
            curve.nodes = endpoints
                .map(|vertex| CurveNode {
                    vertex: Some(vertex),
                })
                .to_vec();
            curve
        };
        TopologyGeometry {
            curves: vec![
                make_curve(
                    1,
                    vec![Point2::new(-1.0, 0.0), Point2::new(1.0, 0.0)],
                    [ids[0], ids[1]],
                ),
                make_curve(
                    2,
                    vec![Point2::new(0.0, -1.0), Point2::new(0.0, 1.0)],
                    [ids[2], ids[3]],
                ),
            ],
            vertices: vec![
                TopologyVertex {
                    id: ids[0],
                    location: TopologyVertexLocation::Outer {
                        side: OuterSide::Left,
                        fraction: 0.5,
                    },
                },
                TopologyVertex {
                    id: ids[1],
                    location: TopologyVertexLocation::Outer {
                        side: OuterSide::Right,
                        fraction: 0.5,
                    },
                },
                TopologyVertex {
                    id: ids[2],
                    location: TopologyVertexLocation::Outer {
                        side: OuterSide::Bottom,
                        fraction: 0.5,
                    },
                },
                TopologyVertex {
                    id: ids[3],
                    location: TopologyVertexLocation::Outer {
                        side: OuterSide::Top,
                        fraction: 0.5,
                    },
                },
            ],
            ..TopologyGeometry::default()
        }
    }

    #[test]
    fn affine_solution_has_zero_defect_and_deterministic_slices() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| point.x + 2.0 * point.y);
        let options = SolutionIndicatorOptions {
            maximum_edge_length: 2.0,
            ..Default::default()
        };
        let one = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                options,
            ),
            1,
        )
        .unwrap();
        let many = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                options,
            ),
            10_000,
        )
        .unwrap();
        assert_eq!(one.element_targets, many.element_targets);
        assert!(one.element_indicators.iter().all(|value| *value < 1.0e-10));
        assert!(one.element_targets.iter().all(|value| value.is_finite()));
        assert!(
            one.field
                .target_edge_length(Point2::new(0.25, 0.25), BACKGROUND_REGION)
                .is_finite()
        );
    }

    #[test]
    fn topology_indicator_pairs_both_sides_of_a_thin_gap_baffle() {
        let behavior = SpanBehavior::Separated {
            left: FaceBoundaryCondition::Reflecting,
            right: FaceBoundaryCondition::Reflecting,
            coupling: InternalBoundaryCoupling::ThinGap {
                stiffness_ratio: 0.7,
            },
        };
        let curve = TopologyCurve::new(
            CurveId(1),
            CurveSpline::Open(
                OpenCubicSpline::polyline(vec![Point2::new(-0.55, 0.0), Point2::new(0.55, 0.0)])
                    .unwrap(),
            ),
            vec![CurveSpan {
                id: CurveSpanId(1),
                behavior,
            }],
        )
        .unwrap();
        let (plan, mesh, operator, scene) = topology_setup(
            TopologyGeometry {
                curves: vec![curve],
                ..TopologyGeometry::default()
            },
            71,
        );
        assert_eq!(plan.domains.len(), 1);
        let expected_boundary_edges = mesh.boundary_edges.len();
        let state = snapshot(&mesh, &operator, |point| point.x + 0.4 * point.y);
        let result = run(
            SolutionIndicatorJob::new_topology(
                mesh,
                operator,
                &plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            3,
        )
        .unwrap();
        assert_eq!(
            result.report.boundary_edges_evaluated,
            expected_boundary_edges
        );
        assert!(result.report.boundary_residual_contribution > 0.0);
    }

    /// MESH-18 of the 2026-10-20 review: the operator springs a thin gap at
    /// its stiffness ratio times the geometric mean of the two sides'
    /// stiffness, and the estimate took each side's own. With two materials
    /// across the gap the partners disagreed and the estimate was refused as
    /// an invalid mesh.
    #[test]
    fn topology_indicator_pairs_a_thin_gap_between_two_materials() {
        let behavior = SpanBehavior::Separated {
            left: FaceBoundaryCondition::Reflecting,
            right: FaceBoundaryCondition::Reflecting,
            coupling: InternalBoundaryCoupling::ThinGap {
                stiffness_ratio: 0.7,
            },
        };
        let mut curve = TopologyCurve::new(
            CurveId(1),
            CurveSpline::Open(
                OpenCubicSpline::polyline(vec![Point2::new(-1.0, 0.0), Point2::new(1.0, 0.0)])
                    .unwrap(),
            ),
            vec![CurveSpan {
                id: CurveSpanId(1),
                behavior,
            }],
        )
        .unwrap();
        curve.nodes[0].vertex = Some(crate::TopologyVertexId(1));
        curve.nodes[1].vertex = Some(crate::TopologyVertexId(2));
        let (plan, mesh, _, mut scene) = topology_setup(
            TopologyGeometry {
                curves: vec![curve],
                vertices: [(1, crate::OuterSide::Left), (2, crate::OuterSide::Right)]
                    .map(|(id, side)| crate::TopologyVertex {
                        id: crate::TopologyVertexId(id),
                        location: crate::TopologyVertexLocation::Outer {
                            side,
                            fraction: 0.5,
                        },
                    })
                    .to_vec(),
                ..TopologyGeometry::default()
            },
            74,
        );
        assert_eq!(plan.domains.len(), 2);
        scene.materials.push(Material {
            id: MaterialId(2),
            name: "Stiffer".into(),
            stiffness: crate::ScalarField::constant(2.5),
            ..Material::default_medium()
        });
        scene.regions[1].material = MaterialId(2);
        let operator = Arc::new(
            QuadraticWaveOperator::assemble_topology(
                &mesh,
                &plan,
                TopologyWaveModel::from_topology_scene(&scene),
            )
            .unwrap(),
        );
        let expected_boundary_edges = mesh.boundary_edges.len();
        let state = snapshot(&mesh, &operator, |point| point.x + 0.4 * point.y);
        let result = run(
            SolutionIndicatorJob::new_topology(
                mesh,
                operator,
                &plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            3,
        )
        .expect("a thin gap between two materials is estimated");
        assert_eq!(
            result.report.boundary_edges_evaluated,
            expected_boundary_edges
        );
        assert!(result.report.boundary_residual_contribution > 0.0);
    }

    #[test]
    fn topology_indicator_keeps_four_junction_regions_distinct() {
        let (plan, mesh, operator, scene) = topology_setup(crossing_dividers(), 72);
        assert_eq!(plan.domains.len(), 4);
        let state = snapshot(&mesh, &operator, |point| {
            0.4 * point.x * point.x + point.x * point.y - 0.2 * point.y
        });
        let result = run(
            SolutionIndicatorJob::new_topology(
                mesh.clone(),
                operator,
                &plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            2,
        )
        .unwrap();
        assert_eq!(result.element_targets.len(), mesh.triangles.len());
        assert!(
            result
                .element_indicators
                .iter()
                .chain(&result.element_targets)
                .all(|value| value.is_finite())
        );
        for (index, triangle) in mesh.triangles.iter().enumerate() {
            let center = triangle
                .vertices
                .map(|vertex| mesh.vertices[vertex].point)
                .into_iter()
                .fold(Point2::default(), |sum, point| sum + point)
                / 3.0;
            let target = result.field.target_edge_length(center, triangle.region);
            assert!((target - result.element_targets[index]).abs() < 1.0e-12);
        }
    }

    /// A field that meets each outer law has no boundary residual, and one that
    /// breaks them has. The second-order top side is counted and left out:
    /// its law needs the wall's memory, which no scalar snapshot holds, and
    /// read without it the side would put a residual of one on every edge.
    #[test]
    fn manufactured_outer_laws_have_zero_boundary_residual_and_detect_mismatch() {
        let mut scene = TopologyScene::default();
        scene.outer_boundaries.sides[OuterSide::Bottom.index()] = OuterBoundaryCondition::Neumann {
            signal: constant_signal(-2.0),
        };
        scene.outer_boundaries.sides[OuterSide::Right.index()] =
            OuterBoundaryCondition::FirstOrderOutgoing;
        scene.outer_boundaries.sides[OuterSide::Top.index()] =
            OuterBoundaryCondition::SecondOrderOutgoing;
        scene.outer_boundaries.sides[OuterSide::Left.index()] = OuterBoundaryCondition::Neumann {
            signal: constant_signal(-1.0),
        };
        let (mesh, operator, scene) = meshed_setup(scene, 71);
        let mut state = snapshot(&mesh, &operator, |point| point.x + 2.0 * point.y);
        state.velocity.fill(-1.0);
        let options = SolutionIndicatorOptions::default();
        let one = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                options,
            ),
            1,
        )
        .unwrap();
        let many = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                options,
            ),
            10_000,
        )
        .unwrap();
        assert_eq!(one.element_indicators, many.element_indicators);
        assert_eq!(one.report, many.report);
        assert_eq!(
            one.report.boundary_edges_evaluated,
            mesh.boundary_edges.len()
        );
        assert!(
            one.report.boundary_residual_contribution < 1.0e-20,
            "{:?}",
            one.report
        );

        state.velocity.fill(0.0);
        let mismatch = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                options,
            ),
            10_000,
        )
        .unwrap();
        assert!(mismatch.report.boundary_residual_contribution > 1.0e-3);
    }

    #[test]
    fn dirichlet_mismatch_is_diagnostic_only() {
        let scene = TopologyScene {
            outer_boundaries: OuterBoundaryConditions::uniform(OuterBoundaryCondition::Dirichlet {
                signal: TimeSignal::ZERO,
            }),
            ..TopologyScene::default()
        };
        let (mesh, operator, scene) = meshed_setup(scene, 72);
        let exact = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot(&mesh, &operator, |_| 0.0),
                SolutionIndicatorOptions::default(),
            ),
            10_000,
        )
        .unwrap();
        assert_eq!(exact.report.maximum_dirichlet_mismatch, 0.0);
        assert_eq!(exact.report.boundary_residual_contribution, 0.0);

        let mismatch = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot(&mesh, &operator, |_| 0.25),
                SolutionIndicatorOptions::default(),
            ),
            10_000,
        )
        .unwrap();
        assert!((mismatch.report.maximum_dirichlet_mismatch - 0.25).abs() < 1.0e-12);
        assert_eq!(mismatch.report.boundary_residual_contribution, 0.0);
    }

    #[test]
    fn hole_impedance_contributes_to_its_adjacent_elements() {
        let mut scene = initial();
        scene.materials[0].mass_density = crate::ScalarField::formula("1 + 0.1 * x").unwrap();
        scene.outer_boundaries =
            OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting);
        set_rim(
            &mut scene,
            CurveId(1),
            FaceBoundaryCondition::Impedance { ratio: 1.0 },
        );
        let (mesh, operator, scene) = meshed_setup(scene, 73);
        let mut state = snapshot(&mesh, &operator, |_| 0.0);
        state.velocity.fill(1.0);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            10_000,
        )
        .unwrap();
        assert!(result.report.boundary_residual_contribution > 0.0);
        assert_eq!(
            result.report.boundary_edges_evaluated,
            mesh.boundary_edges.len()
        );
    }

    #[test]
    fn thin_gap_faces_add_without_cancelling_and_require_a_pair() {
        let mut scene = TopologyScene {
            outer_boundaries: OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting),
            ..TopologyScene::default()
        };
        scene.materials[0].stiffness = crate::ScalarField::formula("1 + 0.1 * x").unwrap();
        add_baffle(
            &mut scene,
            CurveId(4),
            vec![
                Point2::new(-0.75, 0.0),
                Point2::new(-0.25, 0.0),
                Point2::new(0.25, 0.0),
                Point2::new(0.75, 0.0),
            ],
            thin_gap(3.0),
        );
        let (mesh, gap_operator, gap_scene) = meshed_setup(scene, 74);
        let mut state = snapshot(&mesh, &gap_operator, |_| 0.0);
        for (node, point) in gap_operator.node_points().iter().enumerate() {
            state.displacement[node] = if point.y > 1.0e-10 {
                1.0
            } else if point.y < -1.0e-10 {
                -1.0
            } else {
                0.0
            };
        }
        for edge in &mesh.boundary_edges {
            let BoundaryLabel::Curve { side, .. } = edge.label else {
                continue;
            };
            let value = match side {
                CurveTraceSide::Left => 1.0,
                CurveTraceSide::Right => -1.0,
            };
            for node in test_boundary_nodes(&mesh, &gap_operator, edge) {
                state.displacement[node] = value;
            }
        }
        let malformed_state = state.clone();
        let options = SolutionIndicatorOptions::default();
        let gap = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                gap_operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&gap_scene),
                state.clone(),
                options,
            ),
            10_000,
        )
        .unwrap();

        // The same mesh under the plan of the independent law: a law-only
        // edit, as the runtime reuses a mesh across one.
        let mut independent_scene = gap_scene.clone();
        for span in &mut independent_scene.geometry.curves[0].spans {
            span.behavior = SpanBehavior::REFLECTING;
        }
        let independent_mesh = mesh.under(&independent_scene);
        let independent_operator = Arc::new(
            assembled_with(
                &independent_mesh,
                &independent_scene,
                independent_scene.outer_boundaries,
            )
            .unwrap(),
        );
        assert_eq!(
            independent_operator.node_points(),
            gap_operator.node_points()
        );
        let independent = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                independent_operator,
                &independent_mesh.plan,
                TopologyWaveModel::from_topology_scene(&independent_scene),
                state,
                options,
            ),
            10_000,
        )
        .unwrap();
        assert!(
            gap.report.boundary_residual_contribution
                > independent.report.boundary_residual_contribution
        );

        let mut malformed = mesh.as_ref().clone();
        let right = malformed
            .boundary_edges
            .iter()
            .position(|edge| {
                matches!(
                    edge.label,
                    BoundaryLabel::Curve {
                        side: CurveTraceSide::Right,
                        ..
                    }
                )
            })
            .unwrap();
        malformed.mesh.boundary_edges.remove(right);
        let malformed = Arc::new(malformed);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(malformed.mesh.clone()),
                gap_operator,
                &malformed.plan,
                TopologyWaveModel::from_topology_scene(&gap_scene),
                malformed_state,
                options,
            ),
            10_000,
        );
        assert_eq!(result.unwrap_err(), SolutionIndicatorError::InvalidMesh);
    }

    #[test]
    fn spatial_material_interface_uses_each_sides_local_flux() {
        let mut scene = initial();
        let interior = RegionId(2);
        fill_hole(&mut scene, CurveId(1), interior);
        scene.materials[0].stiffness = crate::ScalarField::formula("1 + 0.1 * x").unwrap();
        scene.materials.push(Material {
            id: MaterialId(2),
            name: "Profile interior".into(),
            mass_density: crate::ScalarField::constant(1.0),
            stiffness: crate::ScalarField::formula("2 + 0.1 * x").unwrap(),
            axis_ratio: crate::ScalarField::constant(1.0),
            parameters: vec![],
            color: [80, 120, 160],
            ..Material::default_medium()
        });
        scene.regions.push(Region {
            id: interior,
            material: MaterialId(2),
            frame: crate::MaterialFrame::world(),
        });
        let (mesh, operator, scene) = meshed_setup(scene, 75);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot(&mesh, &operator, |point| point.x),
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap();

        assert!(result.report.interior_jump_contribution > 0.0);
        assert!(result.report.interior_jump_contribution.is_finite());
    }

    #[test]
    fn relative_indicator_is_invariant_to_field_amplitude() {
        let (mesh, operator, scene) = setup();
        let options = SolutionIndicatorOptions {
            maximum_edge_length: 2.0,
            ..Default::default()
        };
        let first = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot(&mesh, &operator, |point| point.x * point.x),
                options,
            ),
            100,
        )
        .unwrap();
        let scaled = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot(&mesh, &operator, |point| 7.0 * point.x * point.x),
                options,
            ),
            100,
        )
        .unwrap();
        for (a, b) in first
            .element_indicators
            .iter()
            .zip(&scaled.element_indicators)
        {
            assert!((a - b).abs() < 1.0e-10, "{a} != {b}");
        }
    }

    #[test]
    fn a_run_relative_energy_floor_makes_a_terminal_field_dormant() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| {
            point.x.powi(3) - 0.4 * point.y.powi(2)
        });
        let options = SolutionIndicatorOptions {
            minimum_edge_length: 0.005,
            maximum_edge_length: 2.0,
            relative_tolerance: 1.0e-6,
            ..Default::default()
        };
        let active = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                options,
            ),
            100,
        )
        .unwrap();
        assert!(active.report.total_energy > 0.0);
        assert!(active.report.global_indicator > 0.0);
        assert!(!active.report.dormant);

        let dormant = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                SolutionIndicatorOptions {
                    dormant_below_energy: 2.0 * active.report.total_energy,
                    ..options
                },
            ),
            100,
        )
        .unwrap();
        assert!(dormant.report.dormant);
        assert_eq!(dormant.report.global_indicator, 0.0);
        assert_eq!(dormant.report.error_refine_candidates, 0);
        assert!(
            dormant
                .element_indicators
                .iter()
                .all(|indicator| *indicator == 0.0)
        );

        // A pulse's band edge is resolved as a floor, but the estimate does
        // not scale with it as it does with the forcing frequency.
        let banded = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                SolutionIndicatorOptions {
                    band_edge_hz: 10.0,
                    ..options
                },
            ),
            100,
        )
        .unwrap();
        assert_eq!(
            banded.report.global_indicator,
            active.report.global_indicator
        );
        let widened = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state.clone(),
                SolutionIndicatorOptions {
                    dormant_below_energy: f64::MAX,
                    band_edge_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..options
                },
            ),
            100,
        )
        .unwrap();

        // Dormancy suppresses only relative-error chasing. A declared forcing
        // wavelength remains a hard resolution floor.
        let forced = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    dormant_below_energy: f64::MAX,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..options
                },
            ),
            100,
        )
        .unwrap();
        assert!(forced.report.dormant);
        assert!(forced.report.limit_refine_candidates > 0);
        assert_eq!(
            widened.report.limit_refine_candidates,
            forced.report.limit_refine_candidates
        );
    }

    #[test]
    fn matched_volume_acceleration_removes_the_cell_residual() {
        let (mesh, operator, scene) = setup();
        let mut state = snapshot(&mesh, &operator, |_| 0.0);
        state.acceleration.fill(3.0);
        state.volume_acceleration.fill(3.0);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap();
        assert_eq!(result.report.maximum_indicator, 0.0);
    }

    #[test]
    fn repeated_quiet_estimates_coarsen_a_fine_mesh_without_refinement() {
        let scene = TopologyScene::default();
        let meshing = MeshingOptions {
            curve_tolerance: 1.0e-3,
            target_edge_length: 0.12,
            minimum_angle_degrees: 12.0,
            max_vertices: 20_000,
            max_triangles: 40_000,
            max_refinement_steps: 20_000,
        };
        let mut mesh = Arc::new(meshed(&scene, 10, meshing).unwrap());
        let mut adaptation_state = MeshAdaptationState::from_mesh(&mesh);
        let initial_triangles = mesh.triangles.len();
        let mut coarsening_changes = 0;

        for pass in 0..2 {
            let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
            let estimate = run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator.clone(),
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(&scene),
                    snapshot(&mesh, &operator, |_| 0.0),
                    SolutionIndicatorOptions {
                        minimum_edge_length: 0.06,
                        maximum_edge_length: 0.30,
                        maximum_scale: 2.2,
                        coarsen_ratio: 0.65,
                        ..Default::default()
                    },
                ),
                1_000,
            )
            .unwrap();
            assert_eq!(estimate.report.refine_candidates, 0);

            let mut job = MeshAdaptationJob::new_topology(
                Arc::new(mesh.mesh.clone()),
                &mesh.plan,
                adaptation_state,
                11 + pass,
                estimate.field,
                MeshAdaptationOptions {
                    meshing,
                    minimum_target_edge_length: 0.06,
                    maximum_target_edge_length: 0.30,
                    collapse_ratio: 0.65,
                    max_topology_changes: 160,
                    max_coarsening_changes: 80,
                    max_work_units: 20_000_000,
                    ..Default::default()
                },
            );
            let adapted = loop {
                if let Some(result) = job.advance(1_000) {
                    break result.unwrap();
                }
            };
            assert_eq!(adapted.report.inserted_vertices, 0);
            coarsening_changes += adapted.report.coarsening_changes;
            mesh = Arc::new(Meshed {
                mesh: adapted.mesh,
                plan: mesh.plan.clone(),
                source: mesh.source,
            });
            adaptation_state = adapted.state;
        }

        assert!(coarsening_changes > 0);
        assert!(mesh.triangles.len() < initial_triangles);
    }

    #[test]
    fn active_frequency_caps_targets_by_local_wavelength() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| point.x);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!(
            result
                .element_targets
                .iter()
                .all(|target| *target <= 0.020_000_001)
        );
    }

    /// A target accuracy is compared against the estimate for the whole field,
    /// so that estimate has to fall when the mesh resolves the field. This is a
    /// real instant of a real solution - a bump carrying the acceleration the
    /// wave equation asks of it, died away long before the wall - so resolution
    /// is the only thing left for the estimate to find. Note what the finest
    /// mesh reports: the whole field is within a few percent while thousands of
    /// elements individually still ask to be refined, which is the disagreement
    /// an accuracy target is there to settle.
    #[test]
    fn the_whole_field_estimate_falls_as_the_mesh_resolves_the_field() {
        let sigma = 0.15;
        let mut previous = f64::INFINITY;
        let mut asking = 0;
        for (edge, revision) in [(0.16, 11), (0.08, 12), (0.04, 13)] {
            let scene = TopologyScene::default();
            let mesh = Arc::new(
                meshed(
                    &scene,
                    revision,
                    MeshingOptions {
                        curve_tolerance: 1.0e-3,
                        target_edge_length: edge,
                        minimum_angle_degrees: 12.0,
                        max_vertices: 50_000,
                        max_triangles: 100_000,
                        max_refinement_steps: 50_000,
                    },
                )
                .unwrap(),
            );
            let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
            let bump = |point: Point2| (-point.dot(point) / (2.0 * sigma * sigma)).exp();
            let zeros = vec![0.0; operator.degrees_of_freedom()];
            let state = QuadraticSolutionSnapshot {
                mesh_revision: mesh.mesh_revision,
                displacement: operator.node_points().iter().map(|p| bump(*p)).collect(),
                velocity: zeros.clone(),
                acceleration: operator
                    .node_points()
                    .iter()
                    .map(|p| bump(*p) * (p.dot(*p) / sigma.powi(4) - 2.0 / (sigma * sigma)))
                    .collect(),
                volume_acceleration: zeros,
                time: 0.25,
                time_step: 0.01,
            };
            let result = run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator,
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(&scene),
                    state,
                    SolutionIndicatorOptions::default(),
                ),
                4096,
            )
            .unwrap();
            let estimate = result.report.global_indicator;
            assert!(
                estimate * 3.0 < previous,
                "halving the edge to {edge} left the estimate at {estimate}, against {previous}",
            );
            previous = estimate;
            asking = result.report.error_refine_candidates;
        }
        assert!(
            previous < 0.06,
            "the finest mesh still estimates {previous}"
        );
        assert!(
            asking > 0,
            "no element asked to be refined, so nothing is settled"
        );
    }

    /// A forced wavelength is a floor rather than a judgement about error, so
    /// the refinements it asks for are counted apart from the ones the estimate
    /// asks for. On a field this coarse mesh carries exactly, the estimate has
    /// nothing to say.
    #[test]
    fn a_forced_wavelength_refines_without_the_error_estimate_asking() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| point.x);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!((result.report.smallest_wavelength_target - 0.02).abs() < 1.0e-12);
        assert_eq!(result.report.refine_candidates, 2);
        assert_eq!(result.report.limit_refine_candidates, 2);
        assert_eq!(result.report.reach_refine_candidates, 0);
        assert_eq!(result.report.error_refine_candidates, 0);
    }

    /// Grading shrinks a neighbour's target without that neighbour's own error
    /// or wavelength asking. Such an element belongs to the error refinement
    /// it grades out from, and answers to the global accuracy gate with it;
    /// counted as a limit candidate, it let a local patch refine a field the
    /// estimate was satisfied with. With no wavelength floor and a generous
    /// largest element nothing is limit-bound, so every candidate - the graded
    /// ones included - is an error candidate.
    #[test]
    fn a_graded_neighbour_is_an_error_candidate() {
        let (mesh, operator, scene) = meshed_setup(TopologyScene::default(), 1);
        // A steep bump off centre: its error binds a few elements, and grading
        // pulls their neighbours in.
        let state = snapshot(&mesh, &operator, |point| {
            (-((point.x - 0.6).powi(2) + (point.y - 0.6).powi(2)) / 0.01).exp()
        });
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    relative_tolerance: 1.0e-3,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!(result.report.refine_candidates > 0);
        assert_eq!(result.report.limit_refine_candidates, 0);
        assert_eq!(
            result.report.error_refine_candidates,
            result.report.refine_candidates
        );
    }

    /// The size rule's own field carries the limits and nothing the estimate
    /// asked for. Here the largest element allowed binds everywhere and a
    /// steep bump binds the estimate near it: the full field holds the bump
    /// finer than the limit, the limits' field holds every element to the
    /// limit, so a refinement the error target did not ask for can apply the
    /// limit alone.
    #[test]
    fn the_limits_field_leaves_out_the_estimates_targets() {
        let (mesh, operator, scene) = meshed_setup(TopologyScene::default(), 1);
        let state = snapshot(&mesh, &operator, |point| {
            (-((point.x - 0.6).powi(2) + (point.y - 0.6).powi(2)) / 0.01).exp()
        });
        let count = mesh.triangles.len();
        let largest = 0.15;
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: largest,
                    relative_tolerance: 1.0e-3,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!(result.report.limit_refine_candidates > 0);
        let limits = (0..count)
            .map(|index| result.limit_field.element_target(index).unwrap())
            .collect::<Vec<_>>();
        assert!(limits.iter().all(|target| *target == largest));
        let finer = (0..count)
            .filter(|index| result.field.element_target(*index).unwrap() < 0.9 * largest)
            .count();
        assert!(finer > 0, "the bump asked for nothing finer than the limit");
    }

    /// A wavelength remains an unconditional resolution floor when the error
    /// estimator asks for the same element too. Classifying this overlap as
    /// error-only lets the global accuracy gate discard the wavelength request.
    #[test]
    fn a_forced_wavelength_wins_when_error_and_limit_both_bind() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| point.x.powi(3));
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    relative_tolerance: 1.0e-6,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert_eq!(result.report.refine_candidates, 2);
        assert_eq!(result.report.limit_refine_candidates, 2);
        assert_eq!(result.report.error_refine_candidates, 0);
    }

    /// The largest element allowed is the other limit that shrinks a target
    /// without the estimate having asked, and with nothing forced there is no
    /// wavelength to report.
    #[test]
    fn the_largest_element_allowed_refines_as_a_limit_not_an_error() {
        let (mesh, operator, scene) = setup();
        let state = snapshot(&mesh, &operator, |point| point.x);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 0.5,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!(result.report.smallest_wavelength_target.is_infinite());
        assert_eq!(result.report.refine_candidates, 2);
        assert_eq!(result.report.limit_refine_candidates, 2);
        assert_eq!(result.report.error_refine_candidates, 0);
    }

    /// A box meshed at 0.12 with a narrow bump near its left side, the
    /// options of an estimate of it and the bump's centre.
    fn bump_setup() -> (
        Arc<Meshed>,
        Arc<QuadraticWaveOperator>,
        TopologyScene,
        QuadraticSolutionSnapshot,
        SolutionIndicatorOptions,
        Point2,
    ) {
        let scene = TopologyScene::default();
        let mesh = Arc::new(
            meshed(
                &scene,
                10,
                MeshingOptions {
                    curve_tolerance: 1.0e-3,
                    target_edge_length: 0.12,
                    minimum_angle_degrees: 12.0,
                    max_vertices: 20_000,
                    max_triangles: 40_000,
                    max_refinement_steps: 20_000,
                },
            )
            .unwrap(),
        );
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        let (low, high) = mesh.vertices.iter().fold(
            (
                Point2::new(f64::INFINITY, f64::INFINITY),
                Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
            ),
            |(low, high), vertex| {
                (
                    Point2::new(low.x.min(vertex.point.x), low.y.min(vertex.point.y)),
                    Point2::new(high.x.max(vertex.point.x), high.y.max(vertex.point.y)),
                )
            },
        );
        let centre = Point2::new(low.x + 0.2 * (high.x - low.x), 0.5 * (low.y + high.y));
        let state = snapshot(&mesh, &operator, |point| {
            (-(point - centre).dot(point - centre) / 0.01).exp()
        });
        let options = SolutionIndicatorOptions {
            minimum_edge_length: 0.02,
            maximum_edge_length: 0.5,
            ..Default::default()
        };
        (mesh, operator, scene, state, options, centre)
    }

    fn estimate_with(
        setup: &(
            Arc<Meshed>,
            Arc<QuadraticWaveOperator>,
            TopologyScene,
            QuadraticSolutionSnapshot,
            SolutionIndicatorOptions,
            Point2,
        ),
        reach: Option<FieldReach>,
    ) -> SolutionIndicatorResult {
        let (mesh, operator, scene, state, options, _) = setup;
        run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(scene),
                state.clone(),
                SolutionIndicatorOptions {
                    field_reach: reach,
                    ..*options
                },
            ),
            1_000,
        )
        .unwrap()
    }

    #[test]
    fn the_field_holds_its_reach_at_the_authored_size_and_lets_the_rest_grow() {
        let setup = bump_setup();
        let free = estimate_with(&setup, None);
        let reach = FieldReach {
            horizon: 0.3,
            speed_factor: 1.0,
            authored_edge: 0.12,
            holding_energy: 1.0e-2 * free.report.total_energy,
        };
        let held = estimate_with(&setup, Some(reach));
        // The default medium's waves run at one.
        assert!(
            (held.report.field_reach - 0.3).abs() < 1e-12,
            "{:?}",
            held.report
        );
        let mesh = &setup.0;
        let centre = setup.5;
        let distance = |index: usize| {
            let points = mesh.triangles[index]
                .vertices
                .map(|vertex| mesh.vertices[vertex].point);
            crate::field_reach::point_triangle_distance(centre, points)
        };
        let (mut near, mut far) = (0, 0);
        for index in 0..mesh.triangles.len() {
            let limit = held.limit_field.element_target(index).unwrap();
            // The bump's middle holds the field, so what lies within the reach
            // of it is held to the authored size.
            if distance(index) <= 0.3 {
                assert!(limit <= 0.12 + 1e-12, "{index}: {limit} near the field");
                near += 1;
            }
            // Past the bump's tail, twice the reach and the grading out of it,
            // the largest element allowed is the configured one, as without a
            // reach.
            if distance(index) >= 1.4 {
                assert_eq!(limit, free.limit_field.element_target(index).unwrap());
                assert_eq!(limit, 0.5);
                far += 1;
            }
        }
        assert!(near > 0 && far > 0, "{near} near, {far} far");
        assert!(held.report.reach_held_elements > 0);
        assert!(held.report.reach_held_elements < mesh.triangles.len());
        // Elements at the authored size already satisfy it: nothing refines
        // for the reach alone.
        assert_eq!(
            held.report.limit_refine_candidates,
            free.report.limit_refine_candidates
        );
    }

    #[test]
    fn an_authored_size_at_the_largest_allowed_changes_nothing() {
        let setup = bump_setup();
        let free = estimate_with(&setup, None);
        let held = estimate_with(
            &setup,
            Some(FieldReach {
                horizon: 0.3,
                speed_factor: 1.0,
                authored_edge: 0.5,
                holding_energy: 0.0,
            }),
        );
        assert_eq!(held.element_targets, free.element_targets);
        assert_eq!(held.element_indicators, free.element_indicators);
        for index in 0..setup.0.triangles.len() {
            assert_eq!(
                held.limit_field.element_target(index),
                free.limit_field.element_target(index)
            );
        }
        assert_eq!(held.report.refine_candidates, free.report.refine_candidates);
        assert_eq!(
            held.report.coarsen_candidates,
            free.report.coarsen_candidates
        );
    }

    #[test]
    fn an_element_coarser_than_authored_within_reach_refines_as_a_limit() {
        let setup = bump_setup();
        let free = estimate_with(&setup, None);
        // Authored at half the mesh's own edge: every element the field can
        // reach is too coarse for it, as one coarsened past the authored size
        // is once the field draws near.
        let held = estimate_with(
            &setup,
            Some(FieldReach {
                horizon: 0.3,
                speed_factor: 1.0,
                authored_edge: 0.06,
                holding_energy: 1.0e-2 * free.report.total_energy,
            }),
        );
        assert_eq!(free.report.limit_refine_candidates, 0);
        assert!(held.report.limit_refine_candidates > 0, "{:?}", held.report);
        // Each of them the reach's, which the decision restores however few.
        assert_eq!(
            held.report.reach_refine_candidates,
            held.report.limit_refine_candidates
        );
        // A refinement the limits alone ask for splits only what the reach
        // holds: its field leaves the far side at the largest allowed.
        assert!(held.report.limit_refine_candidates < setup.0.triangles.len());
    }

    #[test]
    fn a_wavelength_finer_than_the_reach_owns_its_elements() {
        let mut setup = bump_setup();
        let free = estimate_with(&setup, None);
        let reach = FieldReach {
            horizon: 0.3,
            speed_factor: 1.0,
            authored_edge: 0.06,
            holding_energy: 1.0e-2 * free.report.total_energy,
        };
        // A forced wave of 0.025 at five elements a wavelength asks for 0.025,
        // finer than the reach's 0.06 everywhere: the floor binds, not the
        // reach, and keeps its own threshold.
        setup.4.forcing_frequency_hz = 8.0;
        setup.4.elements_per_wavelength = 5.0;
        let forced = estimate_with(&setup, Some(reach));
        assert!(
            forced.report.limit_refine_candidates > 0,
            "{:?}",
            forced.report
        );
        assert_eq!(forced.report.reach_refine_candidates, 0);
    }

    #[test]
    fn a_drive_that_speeds_the_waves_widens_the_reach() {
        let setup = bump_setup();
        let free = estimate_with(&setup, None);
        let reach = FieldReach {
            horizon: 0.3,
            speed_factor: 1.0,
            authored_edge: 0.12,
            holding_energy: 1.0e-2 * free.report.total_energy,
        };
        let slow = estimate_with(&setup, Some(reach));
        let fast = estimate_with(
            &setup,
            Some(FieldReach {
                speed_factor: 2.0,
                ..reach
            }),
        );
        assert!((fast.report.field_reach - 2.0 * slow.report.field_reach).abs() < 1e-12);
        assert!(fast.report.reach_held_elements > slow.report.reach_held_elements);
    }

    fn estimate_floored(
        setup: &(
            Arc<Meshed>,
            Arc<QuadraticWaveOperator>,
            TopologyScene,
            QuadraticSolutionSnapshot,
            SolutionIndicatorOptions,
            Point2,
        ),
        floor: f64,
    ) -> SolutionIndicatorResult {
        let (mesh, operator, scene, state, options, _) = setup;
        run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(scene),
                state.clone(),
                SolutionIndicatorOptions {
                    error_energy_floor: floor,
                    ..*options
                },
            ),
            1_000,
        )
        .unwrap()
    }

    #[test]
    fn a_field_under_its_error_floor_is_measured_against_the_floor() {
        let setup = bump_setup();
        let free = estimate_with(&setup, None);
        let energy = free.report.total_energy;
        // Under the field's own energy the floor is not there.
        let above = estimate_floored(&setup, 0.5 * energy);
        assert_eq!(above.report.global_indicator, free.report.global_indicator);
        assert_eq!(above.element_indicators, free.element_indicators);
        // A field a tenth of its floor is held to the floor's error: the
        // whole field and every element read √0.1 of what they did.
        let below = estimate_floored(&setup, 10.0 * energy);
        let factor = 0.1_f64.sqrt();
        assert!(
            (below.report.global_indicator - factor * free.report.global_indicator).abs()
                <= 1e-12 * free.report.global_indicator
        );
        for (floored, own) in below
            .element_indicators
            .iter()
            .zip(&free.element_indicators)
        {
            assert!((floored - factor * own).abs() <= 1e-12 * own.max(f64::MIN_POSITIVE));
        }
        assert_eq!(below.report.total_energy, energy);
    }

    #[test]
    fn a_malformed_reach_is_refused() {
        let setup = bump_setup();
        for reach in [
            FieldReach {
                horizon: 0.0,
                speed_factor: 1.0,
                authored_edge: 0.12,
                holding_energy: 0.0,
            },
            FieldReach {
                horizon: 0.3,
                speed_factor: f64::NAN,
                authored_edge: 0.12,
                holding_energy: 0.0,
            },
            FieldReach {
                horizon: 0.3,
                speed_factor: 1.0,
                authored_edge: -1.0,
                holding_energy: 0.0,
            },
            FieldReach {
                horizon: 0.3,
                speed_factor: 1.0,
                authored_edge: 0.12,
                holding_energy: -1.0,
            },
        ] {
            let (mesh, operator, scene, state, options, _) = &setup;
            let refused = run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator.clone(),
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(scene),
                    state.clone(),
                    SolutionIndicatorOptions {
                        field_reach: Some(reach),
                        ..*options
                    },
                ),
                1_000,
            );
            assert!(
                matches!(refused, Err(SolutionIndicatorError::InvalidOptions)),
                "{reach:?}"
            );
        }
    }

    #[test]
    fn spatial_interpolation_cannot_escape_configured_size_limits() {
        let mesh = Arc::new(square().mesh.clone());
        let field = AdaptiveSizeField::new(
            mesh,
            vec![[0.02, 0.02, 0.16], [0.16, 0.16, 0.16]],
            0.02,
            0.16,
        );
        // The point is within the deliberate barycentric edge tolerance. Its
        // tiny negative weight would extrapolate below 0.02 without the final
        // clamp and be rejected by MeshAdaptationJob.
        assert_eq!(
            field.target_edge_length(Point2::new(0.5, -5.0e-11), BACKGROUND_REGION),
            0.02
        );
        assert_eq!(
            field.target_edge_length(Point2::new(2.0, 2.0), BACKGROUND_REGION),
            0.16
        );
    }

    #[test]
    fn rejects_stale_and_malformed_snapshots() {
        let (mesh, operator, scene) = setup();
        let mut state = snapshot(&mesh, &operator, |_| 0.0);
        state.mesh_revision += 1;
        assert_eq!(
            run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator.clone(),
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(&scene),
                    state,
                    SolutionIndicatorOptions::default()
                ),
                100,
            )
            .unwrap_err(),
            SolutionIndicatorError::InvalidSnapshot
        );
        let mut state = snapshot(&mesh, &operator, |_| 0.0);
        state.velocity.pop();
        assert_eq!(
            run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator.clone(),
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(&scene),
                    state,
                    SolutionIndicatorOptions::default()
                ),
                100,
            )
            .unwrap_err(),
            SolutionIndicatorError::InvalidSnapshot
        );
        let mut state = snapshot(&mesh, &operator, |_| 0.0);
        state.acceleration[0] = f64::NAN;
        assert_eq!(
            run(
                SolutionIndicatorJob::new_topology(
                    std::sync::Arc::new(mesh.mesh.clone()),
                    operator,
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(&scene),
                    state,
                    SolutionIndicatorOptions::default()
                ),
                100,
            )
            .unwrap_err(),
            SolutionIndicatorError::InvalidSnapshot
        );
    }

    #[test]
    fn constant_formulas_match_uniform_material_indicator() {
        let mesh = square();
        let uniform_scene = TopologyScene::default();
        let uniform_operator = Arc::new(
            assembled_with(&mesh, &uniform_scene, uniform_scene.outer_boundaries).unwrap(),
        );
        let state = snapshot(&mesh, &uniform_operator, |point| {
            point.x * point.x + point.y
        });
        let uniform = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                uniform_operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&uniform_scene),
                state.clone(),
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap();

        let mut formula_scene = TopologyScene::default();
        formula_scene.materials[0].mass_density = crate::ScalarField::formula("1").unwrap();
        formula_scene.materials[0].stiffness = crate::ScalarField::formula("1").unwrap();
        set_primary_loss(
            &mut formula_scene.materials[0],
            formula_scene.physics,
            crate::ScalarField::formula("0").unwrap(),
        );
        let formula_operator = Arc::new(
            assembled_with(&mesh, &formula_scene, formula_scene.outer_boundaries).unwrap(),
        );
        let formula = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                formula_operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&formula_scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            1,
        )
        .unwrap();

        assert_eq!(formula.element_indicators, uniform.element_indicators);
        assert_eq!(formula.element_targets, uniform.element_targets);
    }

    #[test]
    fn stiffness_gradient_completes_the_manufactured_cell_residual_in_a_rotated_frame() {
        let mesh = square();
        let mut scene = TopologyScene::default();
        scene.materials[0].stiffness = crate::ScalarField::formula("1 + x").unwrap();
        scene.regions[0].frame.angle_radians = std::f64::consts::FRAC_PI_2;
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        let mut state = snapshot(&mesh, &operator, |point| point.y);
        state.acceleration.fill(1.0);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            1,
        )
        .unwrap();

        assert!(result.report.recovery_contribution < 1.0e-20);
        assert!(result.report.cell_residual_contribution < 1.0e-20);
        assert!(result.report.interior_jump_contribution < 1.0e-20);
    }

    #[test]
    fn spatial_wave_speed_caps_each_element_by_its_slowest_sample() {
        let mesh = square();
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_density = crate::ScalarField::formula("1 + 3 * x").unwrap();
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        let state = snapshot(&mesh, &operator, |_| 0.0);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();

        assert!(
            result
                .element_targets
                .iter()
                .all(|target| *target <= 0.010_000_001)
        );
    }

    #[test]
    fn directional_wavelength_guard_uses_the_slow_principal_axis() {
        let mesh = square();
        let mut scene = TopologyScene::default();
        scene.materials[0].axis_ratio = crate::ScalarField::constant(4.0);
        let operator = Arc::new(assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap());
        let state = snapshot(&mesh, &operator, |_| 0.0);
        let result = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions {
                    minimum_edge_length: 0.005,
                    maximum_edge_length: 2.0,
                    forcing_frequency_hz: 10.0,
                    elements_per_wavelength: 5.0,
                    ..Default::default()
                },
            ),
            100,
        )
        .unwrap();
        assert!(
            result
                .element_targets
                .iter()
                .all(|target| *target <= 0.010_000_001)
        );
    }

    #[test]
    fn spatial_density_and_damping_enter_the_cell_residual() {
        let mesh = square();
        let uniform_scene = TopologyScene::default();
        let uniform_operator = Arc::new(
            assembled_with(&mesh, &uniform_scene, uniform_scene.outer_boundaries).unwrap(),
        );
        let mut uniform_state = snapshot(&mesh, &uniform_operator, |_| 0.0);
        uniform_state.velocity.fill(1.0);
        uniform_state.acceleration.fill(1.0);
        let uniform = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                uniform_operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&uniform_scene),
                uniform_state,
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap();

        let mut profile_scene = TopologyScene::default();
        profile_scene.materials[0].mass_density = crate::ScalarField::formula("1 + x").unwrap();
        set_primary_loss(
            &mut profile_scene.materials[0],
            profile_scene.physics,
            crate::ScalarField::formula("y").unwrap(),
        );
        let profile_operator = Arc::new(
            assembled_with(&mesh, &profile_scene, profile_scene.outer_boundaries).unwrap(),
        );
        let mut profile_state = snapshot(&mesh, &profile_operator, |_| 0.0);
        profile_state.velocity.fill(1.0);
        profile_state.acceleration.fill(1.0);
        let profile = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                profile_operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&profile_scene),
                profile_state,
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap();

        assert!(
            profile.report.cell_residual_contribution > uniform.report.cell_residual_contribution
        );
    }

    #[test]
    fn material_sampling_failure_reports_region_and_point() {
        let (mesh, operator, mut scene) = setup();
        scene.materials[0].stiffness = crate::ScalarField::formula("1 / x").unwrap();
        let state = snapshot(&mesh, &operator, |_| 0.0);
        let error = run(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                state,
                SolutionIndicatorOptions::default(),
            ),
            100,
        )
        .unwrap_err();

        assert_eq!(
            error,
            SolutionIndicatorError::MaterialEvaluation {
                region: BACKGROUND_REGION,
                point: Point2::new(0.0, 0.0),
                reason: "formula produced an invalid value".into(),
            }
        );
    }

    #[test]
    fn canonical_supplement_is_zero_for_stationary_state_and_detects_drift_defect() {
        let mut scene = initial();
        scene.outer_boundaries =
            OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting);
        let mesh = meshed(
            &scene,
            91,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let forcing = CanonicalForcing::none(&canonical);
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            previous_primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            complementary_flux: vec![
                Point2::default();
                canonical.complementary_degrees_of_freedom()
            ],
            previous_complementary_flux: vec![
                Point2::default();
                canonical.complementary_degrees_of_freedom()
            ],
            auxiliary: vec![],
            previous_auxiliary: vec![],
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: 0.01,
            time_step: 0.01,
        };
        let quiet = canonical_indicator_supplement(&mesh, &canonical, &forcing, &snapshot).unwrap();
        assert_eq!(quiet.drift_contribution, 0.0);
        assert_eq!(quiet.thin_gap_contribution, 0.0);
        assert_eq!(quiet.outgoing_contribution, 0.0);

        let mut broken = snapshot;
        broken.complementary_flux[0] = Point2::new(0.1, -0.2);
        let detected =
            canonical_indicator_supplement(&mesh, &canonical, &forcing, &broken).unwrap();
        assert!(detected.drift_contribution > 0.0);
        assert!(detected.complementary_recovery_contribution > 0.0);
        assert!(
            detected
                .element_cell_residual
                .iter()
                .any(|value| *value > 0.0)
        );
    }

    /// The recovery averages a vertex's field within each region that meets
    /// there, never across them: a uniform flux, whose physical field steps
    /// at an inclusion's rim and is uniform on either side, is recovered
    /// exactly, where an average across the rim reads a defect along it.
    #[test]
    fn the_recovery_averages_within_each_region() {
        let mut scene = TopologyScene {
            outer_boundaries: OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting),
            ..TopologyScene::default()
        };
        let mut second = scene.materials[0].clone();
        second.id = MaterialId(2);
        second.name = "Second".into();
        second.stiffness = crate::ScalarField::constant(3.0);
        scene.materials.push(second);
        scene.regions.push(Region {
            id: RegionId(2),
            material: MaterialId(2),
            frame: crate::MaterialFrame::world(),
        });
        add_inclusion(
            &mut scene,
            CurveId(1),
            Point2::new(0.2, 0.1),
            0.4,
            RegionId(2),
        );
        let mesh = meshed(
            &scene,
            91,
            MeshingOptions {
                target_edge_length: 0.2,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        assert!(
            mesh.triangles
                .iter()
                .any(|triangle| triangle.region == RegionId(2))
        );
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let potential = canonical
            .node_points()
            .iter()
            .map(|point| 0.3 * point.x + 0.1 * point.y)
            .collect::<Vec<_>>();
        let flux = canonical.compatible_flux(&potential).unwrap();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            previous_primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            complementary_flux: flux.clone(),
            previous_complementary_flux: flux,
            auxiliary: vec![],
            previous_auxiliary: vec![],
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: 0.01,
            time_step: 0.01,
        };
        let supplement = canonical_indicator_supplement(
            &mesh,
            &canonical,
            &CanonicalForcing::none(&canonical),
            &snapshot,
        )
        .unwrap();
        let energy = supplement.element_energy.iter().sum::<f64>();
        let recovery = supplement.complementary_recovery_contribution;
        assert!(energy > 0.0);
        assert!(
            recovery <= 1.0e-24 * energy,
            "the recovery read {recovery:e} of a uniform flux whose energy is {energy:e}"
        );
    }

    #[test]
    fn canonical_primary_rate_uses_balance_and_prescribed_derivative() {
        let mut scene = initial();
        scene.outer_boundaries =
            OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting);
        let mesh = meshed(
            &scene,
            92,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let mut snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            previous_primary_flux: vec![0.0; canonical.degrees_of_freedom()],
            complementary_flux: vec![
                Point2::default();
                canonical.complementary_degrees_of_freedom()
            ],
            previous_complementary_flux: vec![
                Point2::default();
                canonical.complementary_degrees_of_freedom()
            ],
            auxiliary: vec![],
            previous_auxiliary: vec![],
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: 0.125,
            time_step: 0.01,
        };
        snapshot.complementary_flux[0] = Point2::new(0.2, -0.1);
        let force = canonical.force(&snapshot.complementary_flux).unwrap();

        let mut forcing = CanonicalForcing::none(&canonical);
        forcing
            .push_source(
                CanonicalSource::direct(
                    &canonical,
                    canonical.primary_mass().to_vec(),
                    TimeSignal::harmonic(1.25, 0.0, 1.0, 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        let rate = canonical_primary_rate(&canonical, &forcing, &snapshot).unwrap();
        for ((rate, force), mass) in rate.iter().zip(force).zip(canonical.primary_mass()) {
            assert!((*rate - (1.25 - force / mass)).abs() < 2.0e-13);
        }

        let prescribed = TimeSignal::harmonic(0.4, 0.7, 2.0, 0.3);
        let mut prescribed_nodes = vec![None; canonical.degrees_of_freedom()];
        prescribed_nodes[0] = Some(prescribed);
        let prescribed_forcing =
            CanonicalForcing::from_prescribed(&canonical, prescribed_nodes).unwrap();
        let prescribed_rate =
            canonical_primary_rate(&canonical, &prescribed_forcing, &snapshot).unwrap();
        assert!((prescribed_rate[0] - prescribed.derivative(snapshot.time)).abs() < 2.0e-13);
    }
}
