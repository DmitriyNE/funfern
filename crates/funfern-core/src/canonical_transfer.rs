//! CPU reference maps for integrated primary flux and independent vector flux.
//!
//! These are event/handoff oracles, not a live CPU readback service. Geometry
//! prepares every stencil; later GPU stages apply the same maps to the latest
//! accepted state.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use crate::transfer::SweptGround;
use crate::{
    CanonicalOutgoingBoundary, CanonicalOutgoingPhysicalMemory, CanonicalTemporalWaveOperator,
    CanonicalThinGapMemory, CanonicalWaveOperator, Point2, PredicateSign, QuadraticTransferMap,
    QuadraticTransferSample, ThinGapSample, ThinGapTraceKey, TriMesh, WaveError, orient2d,
};

const QUADRATURE_SAMPLES: usize = 6;
const CORRECTION_LIMIT: f64 = 0.05;
/// How far an extension looks for its donor, in longest edges of the element
/// the extended value belongs to. A value within the two-ring reach has its
/// covered neighbours' donors a few edges away even across graded elements;
/// a donor further off is unrelated ground, and the value stays unextended.
const DONOR_REACH: f64 = 8.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanonicalTransferReport {
    pub maximum_correction_ratio: f64,
    pub exposed_values: usize,
    pub extended_values: usize,
}

/// Backend-neutral scalar-transfer row. Coefficients already include the
/// source and target geometric supports, so applying a row directly to
/// integrated source `Q` produces integrated target `Q`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalPrimaryTransferTarget {
    pub source_nodes: [u32; 7],
    pub coefficients: [f64; 7],
    pub source_count: u8,
    pub target_component: u32,
    pub target_support: f64,
    pub exact: bool,
}

/// Support-aware scalar map. Desired component totals are supplied by the
/// prepared topology transaction because split/merge retained shares are
/// semantic data, not something point interpolation can infer.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalPrimaryTransferMap {
    identity: bool,
    target_nodes: usize,
    samples: Vec<Option<QuadraticTransferSample>>,
    source_support: Vec<f64>,
    target_support: Vec<f64>,
    target_components: Vec<u32>,
    component_count: usize,
    exact: Vec<bool>,
    extensions: Vec<Option<[u32; 7]>>,
}

impl CanonicalPrimaryTransferMap {
    pub fn prepare(
        interpolation: &QuadraticTransferMap,
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
    ) -> Result<Self, WaveError> {
        if interpolation.source_dofs() != source.degrees_of_freedom()
            || interpolation.samples().len() != target.degrees_of_freedom()
        {
            return Err(WaveError::InvalidMesh(
                "the scalar transfer map does not match the canonical generations",
            ));
        }
        let identity = interpolation.source_dofs() == target.degrees_of_freedom()
            && interpolation
                .samples()
                .iter()
                .enumerate()
                .all(|(target_node, sample)| {
                    sample.as_ref().is_some_and(|sample| {
                        sample.nodes[0] as usize == target_node
                            && sample.weights[0] == 1.0
                            && sample.weights[1..].iter().all(|weight| *weight == 0.0)
                            && source.geometric_support()[target_node].to_bits()
                                == target.geometric_support()[target_node].to_bits()
                    })
                });
        if identity {
            return Ok(Self {
                identity: true,
                target_nodes: target.degrees_of_freedom(),
                samples: Vec::new(),
                source_support: source.geometric_support().to_vec(),
                target_support: Vec::new(),
                target_components: target.component_labels().to_vec(),
                component_count: target.component_count(),
                exact: Vec::new(),
                extensions: Vec::new(),
            });
        }
        let exact = interpolation
            .samples()
            .iter()
            .enumerate()
            .map(|(target_node, sample)| {
                sample.as_ref().is_some_and(|sample| {
                    let source_node = sample.nodes[0] as usize;
                    sample.weights[0] == 1.0
                        && sample.weights[1..].iter().all(|weight| *weight == 0.0)
                        && source
                            .geometric_support()
                            .get(source_node)
                            .is_some_and(|support| {
                                support.to_bits()
                                    == target.geometric_support()[target_node].to_bits()
                            })
                })
            })
            .collect();
        Ok(Self {
            identity: false,
            target_nodes: target.degrees_of_freedom(),
            samples: interpolation.samples().to_vec(),
            source_support: source.geometric_support().to_vec(),
            target_support: target.geometric_support().to_vec(),
            target_components: target.component_labels().to_vec(),
            component_count: target.component_count(),
            exact,
            extensions: vec![None; target.degrees_of_freedom()],
        })
    }

    /// Adds the agreed bounded constant-preserving initialization for target
    /// support outside the old domain but connected within two element rings,
    /// and for ground a moved wall swept over, from its own side.
    /// The already prepared quadratic map supplies all side restrictions.
    /// [`CanonicalPrimaryTransferJob`] runs the same steps across frames.
    pub fn prepare_with_meshes(
        interpolation: &QuadraticTransferMap,
        source_mesh: &TriMesh,
        source: &CanonicalWaveOperator,
        target_mesh: &TriMesh,
        target: &CanonicalWaveOperator,
    ) -> Result<Self, WaveError> {
        let mut work = CanonicalPrimaryTransferWork::new();
        loop {
            if let Some(map) = work.step(interpolation, source_mesh, source, target_mesh, target)? {
                return Ok(map);
            }
        }
    }

    /// The quadratic interpolation rows the map was prepared from, one per
    /// target node (`None` where the source does not cover it), or `None` for
    /// an identity map, where every target node copies its own source node.
    /// A nodal field that is interpolated rather than conserved, such as the
    /// integrated field `r`, crosses the handoff on exactly these rows.
    pub fn interpolation_samples(&self) -> Option<&[Option<QuadraticTransferSample>]> {
        (!self.identity).then_some(self.samples.as_slice())
    }

    pub fn exact_nodes(&self) -> usize {
        if self.identity {
            return self.target_nodes;
        }
        self.exact.iter().filter(|exact| **exact).count()
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    pub fn target_node_count(&self) -> usize {
        self.target_nodes
    }

    pub fn source_support(&self) -> &[f64] {
        &self.source_support
    }

    /// The source element whose nodes seed an uncovered target node: new
    /// support within two element rings of the old domain, or ground a moved
    /// wall swept over, wherever it lies. `None` for a node the source
    /// covers, for new support beyond that reach, and on an identity map.
    pub fn extension(&self, target_node: usize) -> Option<[u32; 7]> {
        self.extensions.get(target_node).copied().flatten()
    }

    pub fn target_component_count(&self) -> usize {
        self.component_count
    }

    /// Exports the prepared density interpolation/extension without exposing
    /// the quadratic mesher's internal sample representation.
    pub fn targets(&self) -> Vec<CanonicalPrimaryTransferTarget> {
        if self.identity {
            return (0..self.target_nodes)
                .map(|target| CanonicalPrimaryTransferTarget {
                    source_nodes: [target as u32, 0, 0, 0, 0, 0, 0],
                    coefficients: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    source_count: 7,
                    target_component: self.target_components[target],
                    target_support: self.source_support[target],
                    exact: true,
                })
                .collect();
        }
        self.samples
            .iter()
            .enumerate()
            .map(|(target, sample)| {
                let mut source_nodes = [0_u32; 7];
                let mut coefficients = [0.0; 7];
                let source_count = match sample {
                    Some(sample) => {
                        source_nodes = sample.nodes;
                        for (slot, (source, weight)) in
                            sample.nodes.iter().zip(sample.weights).enumerate()
                        {
                            coefficients[slot] = weight * self.target_support[target]
                                / self.source_support[*source as usize];
                        }
                        7
                    }
                    None => match self.extensions[target] {
                        Some(nodes) => {
                            source_nodes = nodes;
                            for (slot, source) in nodes.iter().enumerate() {
                                coefficients[slot] = self.target_support[target]
                                    / (nodes.len() as f64 * self.source_support[*source as usize]);
                            }
                            7
                        }
                        None => 0,
                    },
                };
                CanonicalPrimaryTransferTarget {
                    source_nodes,
                    coefficients,
                    source_count,
                    target_component: self.target_components[target],
                    target_support: self.target_support[target],
                    exact: self.exact[target],
                }
            })
            .collect()
    }

    pub fn transfer(
        &self,
        source_flux: &[f64],
        desired_component_totals: &[Option<f64>],
        prescribed_target: &[bool],
    ) -> Result<(Vec<f64>, CanonicalTransferReport), WaveError> {
        if source_flux.len() != self.source_support.len()
            || desired_component_totals.len() != self.component_count
            || prescribed_target.len() != self.target_nodes
            || source_flux.iter().any(|value| !value.is_finite())
        {
            return Err(WaveError::InvalidState);
        }
        if self.identity {
            return Ok((source_flux.to_vec(), CanonicalTransferReport::default()));
        }
        let density = source_flux
            .iter()
            .zip(&self.source_support)
            .map(|(flux, support)| flux / support)
            .collect::<Vec<_>>();
        let mut target = Vec::with_capacity(self.samples.len());
        let mut exposed = 0;
        let mut extended = 0;
        for (node, sample) in self.samples.iter().enumerate() {
            let value = match sample {
                Some(sample) => {
                    sample
                        .nodes
                        .iter()
                        .zip(sample.weights)
                        .map(|(source, weight)| density[*source as usize] * weight)
                        .sum::<f64>()
                        * self.target_support[node]
                }
                None => match self.extensions[node] {
                    Some(nodes) => {
                        extended += 1;
                        nodes
                            .iter()
                            .map(|source| density[*source as usize] / nodes.len() as f64)
                            .sum::<f64>()
                            * self.target_support[node]
                    }
                    None => {
                        exposed += 1;
                        0.0
                    }
                },
            };
            target.push(value);
        }
        let rms_density = (density.iter().map(|value| value * value).sum::<f64>()
            / density.len().max(1) as f64)
            .sqrt();
        let floor = rms_density.max(1.0e-12);
        let mut maximum_ratio = 0.0_f64;
        for (component, desired) in desired_component_totals.iter().enumerate() {
            let Some(desired) = desired else { continue };
            if !desired.is_finite() {
                return Err(WaveError::InvalidState);
            }
            let affected = (0..target.len())
                .filter(|node| {
                    self.target_components[*node] as usize == component
                        && !self.exact[*node]
                        && !prescribed_target[*node]
                })
                .collect::<Vec<_>>();
            let total = target
                .iter()
                .zip(&self.target_components)
                .filter(|(_, label)| **label as usize == component)
                .map(|(value, _)| value)
                .sum::<f64>();
            let delta = desired - total;
            let scale = affected
                .iter()
                .map(|node| target[*node].abs() + floor * self.target_support[*node])
                .sum::<f64>();
            if affected.is_empty() {
                if delta.abs() > 1.0e-11 * desired.abs().max(1.0) {
                    return Err(WaveError::InvalidState);
                }
                continue;
            }
            let ratio = delta.abs() / scale.max(1.0e-300);
            maximum_ratio = maximum_ratio.max(ratio);
            if ratio > CORRECTION_LIMIT {
                return Err(WaveError::InvalidState);
            }
            let support = affected
                .iter()
                .map(|node| self.target_support[*node])
                .sum::<f64>();
            for node in affected {
                target[node] += delta * self.target_support[node] / support;
            }
            let corrected = target
                .iter()
                .zip(&self.target_components)
                .filter(|(_, label)| **label as usize == component)
                .map(|(value, _)| value)
                .sum::<f64>();
            if (corrected - desired).abs() > 1.0e-11 * scale.max(desired.abs()).max(1.0) {
                return Err(WaveError::InvalidState);
            }
        }
        if target.iter().any(|value| !value.is_finite()) {
            return Err(WaveError::InvalidState);
        }
        Ok((
            target,
            CanonicalTransferReport {
                maximum_correction_ratio: maximum_ratio,
                exposed_values: exposed,
                extended_values: extended,
            },
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CanonicalPrimaryTransferPhase {
    Interpolate,
    Reach,
    Distances,
    Nearest,
    Index,
    Extend(usize),
    Done,
}

impl CanonicalPrimaryTransferPhase {
    const fn label(self) -> &'static str {
        match self {
            Self::Interpolate => "Preparing primary transfer",
            Self::Reach | Self::Distances | Self::Nearest => {
                "Finding the primary extension's reach"
            }
            Self::Index => "Indexing primary donors",
            Self::Extend(_) => "Extending primary values",
            Self::Done => "Finished",
        }
    }
}

/// Resumable construction of a `CanonicalPrimaryTransferMap` with its
/// extension: the interpolation rows in one step, the uncovered nodes within
/// reach in one, the donor index in one, then one node per step. The extension
/// once ran in a single call that looked up every uncovered node's elements
/// by scanning the whole target mesh and its donor by scanning the whole
/// source mesh, which held a preparation slice for seconds when a hole was
/// filled or deleted on a large mesh.
struct CanonicalPrimaryTransferWork {
    phase: CanonicalPrimaryTransferPhase,
    map: Option<CanonicalPrimaryTransferMap>,
    /// Uncovered target nodes within reach and swept ones wherever they
    /// lie, each with its nearest element and whether a moved wall swept
    /// over it, in node order.
    pending: Vec<(u32, u32, bool)>,
    /// Each target element's distance in rings from one the interpolation
    /// covers, and the walk that extends it.
    distance: Vec<usize>,
    distances: Option<ElementDistances>,
    walls: Vec<[usize; 2]>,
    donors: Option<RegionCentroidIndex>,
    sight: Option<WallGrid>,
    swept_ground: Option<SweptGround>,
}

impl CanonicalPrimaryTransferWork {
    fn new() -> Self {
        Self {
            phase: CanonicalPrimaryTransferPhase::Interpolate,
            map: None,
            pending: Vec::new(),
            distance: Vec::new(),
            distances: None,
            walls: Vec::new(),
            donors: None,
            sight: None,
            swept_ground: None,
        }
    }

    fn step(
        &mut self,
        interpolation: &QuadraticTransferMap,
        source_mesh: &TriMesh,
        source: &CanonicalWaveOperator,
        target_mesh: &TriMesh,
        target: &CanonicalWaveOperator,
    ) -> Result<Option<CanonicalPrimaryTransferMap>, WaveError> {
        match self.phase {
            CanonicalPrimaryTransferPhase::Interpolate => {
                if source_mesh.triangles.len() != source.element_nodes().len()
                    || target_mesh.triangles.len() != target.element_nodes().len()
                {
                    return Err(WaveError::InvalidMesh(
                        "the scalar extension meshes do not match their canonical operators",
                    ));
                }
                let map = CanonicalPrimaryTransferMap::prepare(interpolation, source, target)?;
                if map.identity {
                    self.phase = CanonicalPrimaryTransferPhase::Done;
                    return Ok(Some(map));
                }
                self.map = Some(map);
                self.phase = CanonicalPrimaryTransferPhase::Reach;
            }
            CanonicalPrimaryTransferPhase::Reach => {
                let samples = &self.map.as_ref().unwrap().samples;
                let mut distance = vec![usize::MAX; target_mesh.triangles.len()];
                for (element, nodes) in target.element_nodes().iter().enumerate() {
                    if nodes.iter().any(|node| samples[*node as usize].is_some()) {
                        distance[element] = 0;
                    }
                }
                self.distance = distance;
                self.distances = Some(ElementDistances::new(2));
                self.phase = CanonicalPrimaryTransferPhase::Distances;
            }
            CanonicalPrimaryTransferPhase::Distances => {
                let walk = self.distances.as_mut().unwrap();
                if walk.step(target_mesh, &mut self.distance) {
                    self.walls = self.distances.take().unwrap().walls;
                    self.phase = CanonicalPrimaryTransferPhase::Nearest;
                }
            }
            CanonicalPrimaryTransferPhase::Nearest => {
                let samples = &self.map.as_ref().unwrap().samples;
                let distance = std::mem::take(&mut self.distance);
                // Each uncovered node takes its nearest element within reach,
                // the lowest-numbered of equals.
                let mut nearest = vec![None::<(usize, usize)>; samples.len()];
                for (element, nodes) in target.element_nodes().iter().enumerate() {
                    if distance[element] > 2 {
                        continue;
                    }
                    for node in nodes {
                        let node = *node as usize;
                        if samples[node].is_none()
                            && nearest[node].is_none_or(|(closest, _)| distance[element] < closest)
                        {
                            nearest[node] = Some((distance[element], element));
                        }
                    }
                }
                // Swept ground extends whatever its distance: a wall dragged
                // across many elements in one handoff leaves the same field
                // as one dragged in many short ones.
                let swept = interpolation.swept_nodes();
                for (element, nodes) in target.element_nodes().iter().enumerate() {
                    for node in nodes {
                        let node = *node as usize;
                        if nearest[node].is_none() && swept.binary_search(&(node as u32)).is_ok() {
                            nearest[node] = Some((usize::MAX, element));
                        }
                    }
                }
                self.pending = nearest
                    .iter()
                    .enumerate()
                    .filter_map(|(node, nearest)| {
                        nearest.map(|(_, element)| {
                            let node = node as u32;
                            (node, element as u32, swept.binary_search(&node).is_ok())
                        })
                    })
                    .collect();
                if self.pending.is_empty() {
                    self.phase = CanonicalPrimaryTransferPhase::Done;
                    return Ok(self.map.take());
                }
                self.phase = CanonicalPrimaryTransferPhase::Index;
            }
            CanonicalPrimaryTransferPhase::Index => {
                self.donors = Some(RegionCentroidIndex::new(source_mesh)?);
                self.sight = Some(WallGrid::new(target_mesh, &self.walls));
                self.swept_ground = SweptGround::new(source_mesh, target_mesh);
                self.phase = CanonicalPrimaryTransferPhase::Extend(0);
            }
            CanonicalPrimaryTransferPhase::Extend(index) => {
                let Some(&(node, element, swept)) = self.pending.get(index) else {
                    self.phase = CanonicalPrimaryTransferPhase::Done;
                    return Ok(self.map.take());
                };
                let donor = nearest_donor_in_sight(
                    self.donors.as_ref().unwrap(),
                    self.sight.as_ref().unwrap(),
                    self.swept_ground.as_ref(),
                    target_mesh,
                    element as usize,
                    target.node_points()[node as usize],
                    if swept { f64::INFINITY } else { DONOR_REACH },
                );
                self.map.as_mut().unwrap().extensions[node as usize] =
                    donor.map(|element| source.element_nodes()[element]);
                self.phase = CanonicalPrimaryTransferPhase::Extend(index + 1);
            }
            CanonicalPrimaryTransferPhase::Done => {}
        }
        Ok(None)
    }
}

/// Builds a `CanonicalPrimaryTransferMap` across frames. It owns both
/// generations so a preparation can yield without borrowing application
/// state.
pub struct CanonicalPrimaryTransferJob {
    interpolation: Arc<QuadraticTransferMap>,
    source_mesh: Arc<TriMesh>,
    source: Arc<CanonicalWaveOperator>,
    target_mesh: Arc<TriMesh>,
    target: Arc<CanonicalWaveOperator>,
    work: CanonicalPrimaryTransferWork,
    done: bool,
}

impl CanonicalPrimaryTransferJob {
    pub fn new(
        interpolation: Arc<QuadraticTransferMap>,
        source_mesh: Arc<TriMesh>,
        source: Arc<CanonicalWaveOperator>,
        target_mesh: Arc<TriMesh>,
        target: Arc<CanonicalWaveOperator>,
    ) -> Self {
        Self {
            interpolation,
            source_mesh,
            source,
            target_mesh,
            target,
            work: CanonicalPrimaryTransferWork::new(),
            done: false,
        }
    }

    pub fn phase(&self) -> &'static str {
        self.work.phase.label()
    }

    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<CanonicalPrimaryTransferMap, WaveError>> {
        for _ in 0..budget {
            if self.done {
                return None;
            }
            match self.work.step(
                &self.interpolation,
                &self.source_mesh,
                &self.source,
                &self.target_mesh,
                &self.target,
            ) {
                Ok(Some(map)) => {
                    self.done = true;
                    return Some(Ok(map));
                }
                Ok(None) => {}
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            }
        }
        None
    }
}

/// Source triangle centroids grouped by region, each region on its own
/// uniform grid, for the extensions' nearest same-region donor. Both
/// extensions once scanned every source triangle for every value they
/// extended; an expanding ring search over the region's own grid visits only
/// the cells near the answer, and a region the source does not hold answers
/// at once. The answer is the nearest accepted centroid within the limit,
/// the lowest-numbered of equals.
struct RegionCentroidIndex {
    regions: BTreeMap<crate::RegionId, CentroidGrid>,
}

struct CentroidGrid {
    minimum: Point2,
    cell: Point2,
    dimension: usize,
    cells: Vec<Vec<(u32, Point2)>>,
}

impl RegionCentroidIndex {
    fn new(source: &TriMesh) -> Result<Self, WaveError> {
        let mut grouped = BTreeMap::<crate::RegionId, Vec<(u32, Point2)>>::new();
        for (element, triangle) in source.triangles.iter().enumerate() {
            if triangle
                .vertices
                .iter()
                .any(|vertex| *vertex >= source.vertices.len())
            {
                return Err(WaveError::InvalidMesh(
                    "the extension source has invalid triangles",
                ));
            }
            let element = u32::try_from(element)
                .map_err(|_| WaveError::InvalidMesh("too many extension donor elements"))?;
            grouped
                .entry(triangle.region)
                .or_default()
                .push((element, triangle_centroid(source, triangle.vertices)));
        }
        Ok(Self {
            regions: grouped
                .into_iter()
                .map(|(region, centroids)| (region, CentroidGrid::new(centroids)))
                .collect(),
        })
    }

    /// The source element of `region` whose centroid is nearest `point`
    /// among those no further than `limit` (squared) that `accept` takes.
    fn nearest(
        &self,
        region: crate::RegionId,
        point: Point2,
        limit: f64,
        accept: impl FnMut(Point2) -> bool,
    ) -> Option<usize> {
        self.regions.get(&region)?.nearest(point, limit, accept)
    }
}

impl CentroidGrid {
    fn new(centroids: Vec<(u32, Point2)>) -> Self {
        let mut minimum = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut maximum = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (_, centroid) in &centroids {
            minimum.x = minimum.x.min(centroid.x);
            minimum.y = minimum.y.min(centroid.y);
            maximum.x = maximum.x.max(centroid.x);
            maximum.y = maximum.y.max(centroid.y);
        }
        let dimension = (centroids.len() as f64).sqrt().ceil().clamp(1.0, 512.0) as usize;
        // A flat extent keeps every centroid in the first cell of that axis.
        let width = |extent: f64| {
            if extent > 0.0 {
                extent / dimension as f64
            } else {
                1.0
            }
        };
        let mut grid = Self {
            minimum,
            cell: Point2::new(width(maximum.x - minimum.x), width(maximum.y - minimum.y)),
            dimension,
            cells: vec![Vec::new(); dimension * dimension],
        };
        for (element, centroid) in centroids {
            let [x, y] = grid.bin(centroid);
            grid.cells[y * dimension + x].push((element, centroid));
        }
        grid
    }

    fn bin(&self, point: Point2) -> [usize; 2] {
        let index = |value: f64, minimum: f64, width: f64| {
            (((value - minimum) / width).floor() as isize).clamp(0, self.dimension as isize - 1)
                as usize
        };
        [
            index(point.x, self.minimum.x, self.cell.x),
            index(point.y, self.minimum.y, self.cell.y),
        ]
    }

    /// Searches square rings of cells outward from `point`'s cell and stops
    /// once the best centroid, or the limit before one is found, is nearer
    /// than anything outside the cells searched. The slack covers a centroid
    /// binned a rounding error past its cell's edge. `accept` is asked only
    /// about a centroid that would become the best.
    fn nearest(
        &self,
        point: Point2,
        limit: f64,
        mut accept: impl FnMut(Point2) -> bool,
    ) -> Option<usize> {
        let [cx, cy] = self.bin(point);
        let last = self.dimension - 1;
        let slack = 1.0e-9 * (self.cell.x + self.cell.y);
        let mut best = None::<(f64, u32)>;
        for ring in 0..=last {
            let (x0, x1) = (cx.saturating_sub(ring), (cx + ring).min(last));
            let (y0, y1) = (cy.saturating_sub(ring), (cy + ring).min(last));
            for y in y0..=y1 {
                let edge_row = y.abs_diff(cy) == ring;
                for x in x0..=x1 {
                    if !edge_row && x.abs_diff(cx) != ring {
                        continue;
                    }
                    for &(element, centroid) in &self.cells[y * self.dimension + x] {
                        let offset = centroid - point;
                        let distance = offset.dot(offset);
                        if distance <= limit
                            && best.is_none_or(|(nearest, holder)| {
                                distance < nearest || (distance == nearest && element < holder)
                            })
                            && accept(centroid)
                        {
                            best = Some((distance, element));
                        }
                    }
                }
            }
            let mut outside = f64::INFINITY;
            if x0 > 0 {
                outside = outside.min(point.x - (self.minimum.x + x0 as f64 * self.cell.x));
            }
            if x1 < last {
                outside = outside.min(self.minimum.x + (x1 + 1) as f64 * self.cell.x - point.x);
            }
            if y0 > 0 {
                outside = outside.min(point.y - (self.minimum.y + y0 as f64 * self.cell.y));
            }
            if y1 < last {
                outside = outside.min(self.minimum.y + (y1 + 1) as f64 * self.cell.y - point.y);
            }
            if outside == f64::INFINITY {
                break;
            }
            let reach = outside - slack;
            let bound = best.map_or(limit, |(nearest, _)| nearest);
            if reach > 0.0 && bound < reach * reach {
                break;
            }
        }
        best.map(|(_, element)| element as usize)
    }
}

/// A mesh's walls on a uniform grid, so an extension can ask whether a donor
/// is in sight without crossing the outer boundary, a hole or either side of
/// a curve.
struct WallGrid {
    minimum: Point2,
    cell: Point2,
    dimension: usize,
    cells: Vec<Vec<u32>>,
    walls: Vec<[Point2; 2]>,
}

impl WallGrid {
    fn new(mesh: &TriMesh, walls: &[[usize; 2]]) -> Self {
        let walls = walls
            .iter()
            .map(|wall| wall.map(|vertex| mesh.vertices[vertex].point))
            .collect::<Vec<_>>();
        let mut minimum = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut maximum = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for point in walls.iter().flatten() {
            minimum.x = minimum.x.min(point.x);
            minimum.y = minimum.y.min(point.y);
            maximum.x = maximum.x.max(point.x);
            maximum.y = maximum.y.max(point.y);
        }
        let dimension = (walls.len() as f64).sqrt().ceil().clamp(1.0, 512.0) as usize;
        let width = |extent: f64| {
            if extent > 0.0 {
                extent / dimension as f64
            } else {
                1.0
            }
        };
        let mut grid = Self {
            minimum,
            cell: Point2::new(width(maximum.x - minimum.x), width(maximum.y - minimum.y)),
            dimension,
            cells: vec![Vec::new(); dimension * dimension],
            walls,
        };
        for (index, [start, end]) in grid.walls.iter().enumerate() {
            let ([x0, y0], [x1, y1]) = grid.span(*start, *end);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    grid.cells[y * dimension + x].push(index as u32);
                }
            }
        }
        grid
    }

    /// The cells covering the box of a segment.
    fn span(&self, start: Point2, end: Point2) -> ([usize; 2], [usize; 2]) {
        let index = |value: f64, minimum: f64, width: f64| {
            (((value - minimum) / width).floor() as isize).clamp(0, self.dimension as isize - 1)
                as usize
        };
        let [low, high] = [
            Point2::new(start.x.min(end.x), start.y.min(end.y)),
            Point2::new(start.x.max(end.x), start.y.max(end.y)),
        ];
        (
            [
                index(low.x, self.minimum.x, self.cell.x),
                index(low.y, self.minimum.y, self.cell.y),
            ],
            [
                index(high.x, self.minimum.x, self.cell.x),
                index(high.y, self.minimum.y, self.cell.y),
            ],
        )
    }

    /// Whether the segment from `eye` to `target` crosses a wall: its ends
    /// lie strictly on opposite sides of the wall's line and the wall meets
    /// the segment. Passing through a wall's endpoint counts, so a sight line
    /// through a vertex between two edges of one curve stays blocked.
    fn blocks(&self, eye: Point2, target: Point2) -> bool {
        fn sign(sign: PredicateSign) -> i8 {
            match sign {
                PredicateSign::Negative => -1,
                PredicateSign::Zero => 0,
                PredicateSign::Positive => 1,
            }
        }
        if self.walls.is_empty() {
            return false;
        }
        let ([x0, y0], [x1, y1]) = self.span(eye, target);
        (y0..=y1).any(|y| {
            (x0..=x1).any(|x| {
                self.cells[y * self.dimension + x].iter().any(|wall| {
                    let [start, end] = self.walls[*wall as usize];
                    sign(orient2d(start, end, eye)) * sign(orient2d(start, end, target)) < 0
                        && sign(orient2d(eye, target, start)) * sign(orient2d(eye, target, end))
                            <= 0
                })
            })
        })
    }
}

/// The donor of a value extended at `point` for target `element`: the
/// nearest source centroid of the element's region within `reach` of the
/// element's longest edges, [`DONOR_REACH`] but on swept ground, that the
/// element's centroid sees without crossing a wall of the new mesh and that
/// lay on the element's side of every curve an edit moved.
/// The centroid rather than `point` looks, because a node on a curve sits on
/// a wall and a curved element's point can lie past its straight edge.
fn nearest_donor_in_sight(
    donors: &RegionCentroidIndex,
    sight: &WallGrid,
    swept_ground: Option<&SweptGround>,
    mesh: &TriMesh,
    element: usize,
    point: Point2,
    reach: f64,
) -> Option<usize> {
    let triangle = &mesh.triangles[element];
    let corners = triangle.vertices.map(|vertex| mesh.vertices[vertex].point);
    let eye = (corners[0] + corners[1] + corners[2]) / 3.0;
    let edge = (0..3)
        .map(|corner| (corners[(corner + 1) % 3] - corners[corner]).norm())
        .fold(0.0, f64::max);
    let limit = (reach * edge).powi(2);
    donors.nearest(triangle.region, point, limit, |centroid| {
        !sight.blocks(eye, centroid)
            && !swept_ground.is_some_and(|ground| {
                ground.across((centroid, &BTreeSet::new()), (eye, &BTreeSet::new()))
            })
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum VectorTarget {
    /// One of the samples of an element the projection carries whole.
    Projected,
    Reconstruct {
        source_element: u32,
        weights: [f64; 6],
    },
    ExtendConstant {
        source_element: u32,
    },
    Exposed,
    /// On ground a moved wall swept over: extended however far its own side
    /// lies.
    Swept,
}

/// What one new element's samples take from one old element's: row `i`
/// holds new sample `i`'s weights on the old element's six samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalVectorTransferBlock {
    pub source_element: u32,
    pub weights: [[f64; QUADRATURE_SAMPLES]; QUADRATURE_SAMPLES],
}

/// The complementary samples of each new element as weighted sums of the
/// old elements' samples, the six samples of an element standing for the
/// quadratic through them.
///
/// A new element the old mesh covers on its own side takes the L2
/// projection of the old piecewise quadratic, integrated over the exact
/// overlaps. That is exact for a quadratic and never enlarges `b`. Evaluating
/// the old element's quadratic at each new sample, as the map did before,
/// magnified the part of `b` that changes from sample to sample, by up to the
/// samples' Lebesgue constant, 3.55, at an element's corners: remeshed back
/// and forth, that part grew threefold a round trip once it took over. An
/// element the old mesh leaves mostly uncovered, as an edit can, still takes
/// each sample from the old element under it, or extends one. Ground a
/// moved wall swept over takes nothing from the side it lay on before: its
/// elements and samples extend from their own side, however far.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalVectorTransferMap {
    source_samples: usize,
    identity: bool,
    /// Each new element's first block and its number of blocks.
    ranges: Vec<[u32; 2]>,
    blocks: Vec<CanonicalVectorTransferBlock>,
    extended: usize,
    exposed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CanonicalVectorTransferPhase {
    Validate,
    Bins(usize),
    Locate(usize),
    PrepareExtension,
    ExtensionReach,
    IndexDonors,
    Extend(usize),
    Pack(usize),
    Done,
}

impl CanonicalVectorTransferPhase {
    const fn label(self) -> &'static str {
        match self {
            Self::Validate => "Checking complementary transfer",
            Self::Bins(_) => "Indexing complementary transfer",
            Self::Locate(_) => "Locating complementary samples",
            Self::PrepareExtension | Self::ExtensionReach => "Indexing complementary extension",
            Self::IndexDonors => "Indexing complementary donors",
            Self::Extend(_) => "Extending complementary samples",
            Self::Pack(_) => "Packing complementary transfer",
            Self::Done => "Finished",
        }
    }
}

/// Uniform source-element grid for complementary sample transfer. Canonical
/// samples are much more numerous than scalar nodes, so scanning every source
/// triangle for every target sample made an adaptive handoff quadratic in mesh
/// size. The grid is constructed cooperatively, one triangle per work unit,
/// and restricts a lookup to one region when the caller names one.
struct CanonicalSourceBins {
    minimum: Point2,
    maximum: Point2,
    cell: Point2,
    dimension: usize,
    bins: Vec<Vec<u32>>,
}

impl CanonicalSourceBins {
    fn new(source: &TriMesh) -> Result<Self, WaveError> {
        let mut minimum = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut maximum = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for vertex in &source.vertices {
            minimum.x = minimum.x.min(vertex.point.x);
            minimum.y = minimum.y.min(vertex.point.y);
            maximum.x = maximum.x.max(vertex.point.x);
            maximum.y = maximum.y.max(vertex.point.y);
        }
        let extent = Point2::new(maximum.x - minimum.x, maximum.y - minimum.y);
        if !(extent.x > 0.0 && extent.y > 0.0) {
            return Err(WaveError::InvalidMesh(
                "the complementary transfer source has no extent",
            ));
        }
        let dimension = (source.triangles.len() as f64)
            .sqrt()
            .ceil()
            .clamp(8.0, 512.0) as usize;
        Ok(Self {
            minimum,
            maximum,
            cell: Point2::new(extent.x / dimension as f64, extent.y / dimension as f64),
            dimension,
            bins: vec![Vec::new(); dimension * dimension],
        })
    }

    fn insert(&mut self, source: &TriMesh, element: usize) -> Result<(), WaveError> {
        let triangle = source.triangles[element];
        let points = triangle
            .vertices
            .map(|vertex| source.vertices.get(vertex).map(|vertex| vertex.point));
        let [Some(a), Some(b), Some(c)] = points else {
            return Err(WaveError::InvalidMesh(
                "the complementary transfer source has invalid triangles",
            ));
        };
        let points = [a, b, c];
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
        let [x0, y0] = self.bin_index(lo);
        let [x1, y1] = self.bin_index(hi);
        let element = u32::try_from(element)
            .map_err(|_| WaveError::InvalidMesh("too many complementary donor elements"))?;
        for y in y0..=y1 {
            for x in x0..=x1 {
                self.bins[y * self.dimension + x].push(element);
            }
        }
        Ok(())
    }

    fn locate(
        &self,
        source: &TriMesh,
        point: Point2,
        region: Option<crate::RegionId>,
    ) -> Option<(usize, [f64; 3])> {
        if point.x < self.minimum.x
            || point.x > self.maximum.x
            || point.y < self.minimum.y
            || point.y > self.maximum.y
        {
            return None;
        }
        let [x, y] = self.bin_index(point);
        self.bins[y * self.dimension + x]
            .iter()
            .find_map(|element| {
                let triangle = source.triangles[*element as usize];
                if region.is_some_and(|region| triangle.region != region) {
                    return None;
                }
                barycentric(source, triangle.vertices, point)
                    .filter(|weights| weights.iter().all(|weight| *weight >= -2.0e-11))
                    .map(|weights| (*element as usize, weights))
            })
    }

    /// Every source element filed in a bin that `lo..hi` touches, in
    /// `elements`, sorted.
    fn around(&self, lo: Point2, hi: Point2, elements: &mut Vec<usize>) {
        let [x0, y0] = self.bin_index(lo);
        let [x1, y1] = self.bin_index(hi);
        elements.clear();
        for y in y0..=y1 {
            for x in x0..=x1 {
                elements.extend(
                    self.bins[y * self.dimension + x]
                        .iter()
                        .map(|element| *element as usize),
                );
            }
        }
        elements.sort_unstable();
        elements.dedup();
    }

    fn bin_index(&self, point: Point2) -> [usize; 2] {
        let index = |value: f64, minimum: f64, width: f64| {
            (((value - minimum) / width).floor() as isize).clamp(0, self.dimension as isize - 1)
                as usize
        };
        [
            index(point.x, self.minimum.x, self.cell.x),
            index(point.y, self.minimum.y, self.cell.y),
        ]
    }
}

struct CanonicalVectorTransferWork {
    phase: CanonicalVectorTransferPhase,
    identity: bool,
    /// Whether a sample's donor must share its region. Unified topology meshes
    /// gain and lose region IDs when a divider splits a face or a removal
    /// merges two, so there the ground's position decides, as it does for the
    /// scalar transfer; requiring the ID left a new region's samples with no
    /// donor and zeroed its field.
    same_region: bool,
    bins: Option<CanonicalSourceBins>,
    donors: Option<RegionCentroidIndex>,
    sight: Option<WallGrid>,
    targets: Vec<VectorTarget>,
    ranges: Vec<[u32; 2]>,
    blocks: Vec<CanonicalVectorTransferBlock>,
    extended: usize,
    exposed: usize,
    distance: Vec<usize>,
    distances: Option<ElementDistances>,
    walls: Vec<[usize; 2]>,
    swept_ground: Option<SweptGround>,
    projection: ProjectionScratch,
}

impl CanonicalVectorTransferWork {
    fn new() -> Self {
        Self {
            phase: CanonicalVectorTransferPhase::Validate,
            identity: false,
            same_region: true,
            bins: None,
            donors: None,
            sight: None,
            targets: Vec::new(),
            ranges: Vec::new(),
            blocks: Vec::new(),
            extended: 0,
            exposed: 0,
            distance: Vec::new(),
            distances: None,
            walls: Vec::new(),
            swept_ground: None,
            projection: ProjectionScratch::default(),
        }
    }

    fn step(
        &mut self,
        source_mesh: &TriMesh,
        source: &CanonicalWaveOperator,
        target_mesh: &TriMesh,
        target: &CanonicalWaveOperator,
    ) -> Result<Option<CanonicalVectorTransferMap>, WaveError> {
        match self.phase {
            CanonicalVectorTransferPhase::Validate => {
                if source_mesh.triangles.len() * QUADRATURE_SAMPLES
                    != source.complementary_degrees_of_freedom()
                    || target_mesh.triangles.len() * QUADRATURE_SAMPLES
                        != target.complementary_degrees_of_freedom()
                {
                    return Err(WaveError::InvalidMesh(
                        "the vector transfer generations have inconsistent sample layouts",
                    ));
                }
                // Reusing the exact immutable operator proves every carrier,
                // coordinate and ordering identical. Source-layout-only full
                // handoffs must not spend one cooperative work unit checking
                // every complementary sample again.
                if std::ptr::eq(source, target) {
                    self.phase = CanonicalVectorTransferPhase::Done;
                    return Ok(Some(CanonicalVectorTransferMap::identity(source)));
                }
                // Revisions identify transactions, not discretizations. A
                // law-only rebuild commonly republishes an identical mesh
                // under a new revision; its quadrature carriers still copy
                // one-for-one and must not fall through to spatial search.
                self.identity = source_mesh.vertices == target_mesh.vertices
                    && source_mesh.triangles == target_mesh.triangles
                    && source.constitutive_samples().len() == target.constitutive_samples().len();
                if self.identity {
                    self.phase = CanonicalVectorTransferPhase::Locate(0);
                } else {
                    self.same_region = !crate::transfer::has_unified_topology(source_mesh)
                        && !crate::transfer::has_unified_topology(target_mesh);
                    self.targets = Vec::with_capacity(target.complementary_degrees_of_freedom());
                    self.ranges = vec![[0, 0]; target_mesh.triangles.len()];
                    self.bins = Some(CanonicalSourceBins::new(source_mesh)?);
                    self.swept_ground = SweptGround::new(source_mesh, target_mesh);
                    self.phase = CanonicalVectorTransferPhase::Bins(0);
                }
            }
            CanonicalVectorTransferPhase::Bins(index) => {
                if index == source_mesh.triangles.len() {
                    self.phase = CanonicalVectorTransferPhase::Locate(0);
                } else {
                    self.bins.as_mut().unwrap().insert(source_mesh, index)?;
                    self.phase = CanonicalVectorTransferPhase::Bins(index + 1);
                }
            }
            CanonicalVectorTransferPhase::Locate(target_index) => {
                let samples = target.constitutive_samples();
                if target_index == samples.len() {
                    if self.identity {
                        self.phase = CanonicalVectorTransferPhase::Done;
                        return Ok(Some(CanonicalVectorTransferMap::identity(source)));
                    }
                    self.phase = CanonicalVectorTransferPhase::PrepareExtension;
                    return Ok(None);
                }
                let sample = &samples[target_index];
                if self.identity {
                    if source.constitutive_samples()[target_index].point != sample.point
                        || source.constitutive_samples()[target_index].barycentric
                            != sample.barycentric
                    {
                        return Err(WaveError::InvalidMesh(
                            "identity complementary samples do not share physical coordinates",
                        ));
                    }
                    self.phase = CanonicalVectorTransferPhase::Locate(target_index + 1);
                    return Ok(None);
                }
                let target_region = self
                    .same_region
                    .then(|| target_mesh.triangles[sample.element as usize].region);
                if target_index % QUADRATURE_SAMPLES == 0 {
                    let element = target_index / QUADRATURE_SAMPLES;
                    let start = self.blocks.len();
                    let projected = projected_blocks(
                        self.bins.as_ref().unwrap(),
                        self.swept_ground.as_ref(),
                        (source_mesh, source),
                        (target_mesh, target),
                        (element, target_region),
                        &mut self.projection,
                        &mut self.blocks,
                    )?;
                    if projected {
                        let [start, count] = [start, self.blocks.len() - start].map(|value| {
                            u32::try_from(value).map_err(|_| {
                                WaveError::InvalidMesh("too many complementary transfer blocks")
                            })
                        });
                        self.ranges[element] = [start?, count?];
                        self.targets
                            .extend([VectorTarget::Projected; QUADRATURE_SAMPLES]);
                        self.phase =
                            CanonicalVectorTransferPhase::Locate(target_index + QUADRATURE_SAMPLES);
                        return Ok(None);
                    }
                }
                let element = sample.element as usize;
                let donor = self
                    .bins
                    .as_ref()
                    .and_then(|bins| bins.locate(source_mesh, sample.point, target_region));
                let swept = donor.is_some_and(|(source_element, _)| {
                    self.swept_ground.as_ref().is_some_and(|ground| {
                        ground.across(
                            (
                                triangle_centroid(
                                    source_mesh,
                                    source_mesh.triangles[source_element].vertices,
                                ),
                                &BTreeSet::new(),
                            ),
                            (
                                triangle_centroid(
                                    target_mesh,
                                    target_mesh.triangles[element].vertices,
                                ),
                                &BTreeSet::new(),
                            ),
                        )
                    })
                });
                if swept {
                    self.targets.push(VectorTarget::Swept);
                } else if let Some((source_element, source_barycentric)) = donor {
                    self.targets.push(VectorTarget::Reconstruct {
                        source_element: source_element as u32,
                        weights: quadratic_sample_weights(
                            &source.constitutive_samples()[source_element * QUADRATURE_SAMPLES
                                ..(source_element + 1) * QUADRATURE_SAMPLES],
                            source_barycentric,
                        )?,
                    });
                } else {
                    self.targets.push(VectorTarget::Exposed);
                }
                self.phase = CanonicalVectorTransferPhase::Locate(target_index + 1);
            }
            CanonicalVectorTransferPhase::PrepareExtension => {
                self.distance = vec![usize::MAX; target_mesh.triangles.len()];
                for (sample_index, target_sample) in self.targets.iter().enumerate() {
                    if !matches!(target_sample, VectorTarget::Exposed | VectorTarget::Swept) {
                        self.distance[sample_index / QUADRATURE_SAMPLES] = 0;
                    }
                }
                self.distances = Some(ElementDistances::new(2));
                self.phase = CanonicalVectorTransferPhase::ExtensionReach;
            }
            CanonicalVectorTransferPhase::ExtensionReach => {
                let walk = self.distances.as_mut().unwrap();
                if walk.step(target_mesh, &mut self.distance) {
                    self.walls = self.distances.take().unwrap().walls;
                    self.phase = CanonicalVectorTransferPhase::IndexDonors;
                }
            }
            CanonicalVectorTransferPhase::IndexDonors => {
                let reachable = self.targets.iter().enumerate().any(|(index, entry)| {
                    matches!(entry, VectorTarget::Swept)
                        || matches!(entry, VectorTarget::Exposed)
                            && self.distance[index / QUADRATURE_SAMPLES] <= 2
                });
                if reachable {
                    self.donors = Some(RegionCentroidIndex::new(source_mesh)?);
                    self.sight = Some(WallGrid::new(target_mesh, &self.walls));
                }
                self.phase = CanonicalVectorTransferPhase::Extend(0);
            }
            CanonicalVectorTransferPhase::Extend(target_index) => {
                if target_index == self.targets.len() {
                    self.phase = CanonicalVectorTransferPhase::Pack(0);
                    return Ok(None);
                }
                let entry = &mut self.targets[target_index];
                let swept = matches!(entry, VectorTarget::Swept);
                if swept
                    || matches!(entry, VectorTarget::Exposed)
                        && self.distance[target_index / QUADRATURE_SAMPLES] <= 2
                {
                    let sample = &target.constitutive_samples()[target_index];
                    let donor = nearest_donor_in_sight(
                        self.donors.as_ref().unwrap(),
                        self.sight.as_ref().unwrap(),
                        self.swept_ground.as_ref(),
                        target_mesh,
                        sample.element as usize,
                        sample.point,
                        if swept { f64::INFINITY } else { DONOR_REACH },
                    )
                    .map(|element| element as u32);
                    *entry = match donor {
                        Some(source_element) => VectorTarget::ExtendConstant { source_element },
                        None => VectorTarget::Exposed,
                    };
                }
                self.phase = CanonicalVectorTransferPhase::Extend(target_index + 1);
            }
            CanonicalVectorTransferPhase::Pack(element) => {
                if element == self.ranges.len() {
                    self.phase = CanonicalVectorTransferPhase::Done;
                    return Ok(Some(CanonicalVectorTransferMap {
                        source_samples: source.complementary_degrees_of_freedom(),
                        identity: false,
                        ranges: std::mem::take(&mut self.ranges),
                        blocks: std::mem::take(&mut self.blocks),
                        extended: self.extended,
                        exposed: self.exposed,
                    }));
                }
                // An element taken sample by sample: a block for each old
                // element its samples draw on, holding the rows of those
                // samples.
                let samples =
                    &self.targets[element * QUADRATURE_SAMPLES..(element + 1) * QUADRATURE_SAMPLES];
                if samples[0] != VectorTarget::Projected {
                    let start = self.blocks.len();
                    for (row, sample) in samples.iter().enumerate() {
                        let (source_element, weights) = match *sample {
                            VectorTarget::Reconstruct {
                                source_element,
                                weights,
                            } => (source_element, weights),
                            VectorTarget::ExtendConstant { source_element } => {
                                self.extended += 1;
                                (source_element, [1.0 / QUADRATURE_SAMPLES as f64; 6])
                            }
                            VectorTarget::Exposed | VectorTarget::Swept => {
                                self.exposed += 1;
                                continue;
                            }
                            VectorTarget::Projected => return Err(WaveError::InvalidState),
                        };
                        let block = match self.blocks[start..]
                            .iter()
                            .position(|block| block.source_element == source_element)
                        {
                            Some(offset) => start + offset,
                            None => {
                                self.blocks.push(CanonicalVectorTransferBlock {
                                    source_element,
                                    weights: [[0.0; QUADRATURE_SAMPLES]; QUADRATURE_SAMPLES],
                                });
                                self.blocks.len() - 1
                            }
                        };
                        self.blocks[block].weights[row] = weights;
                    }
                    let [start, count] = [start, self.blocks.len() - start].map(|value| {
                        u32::try_from(value).map_err(|_| {
                            WaveError::InvalidMesh("too many complementary transfer blocks")
                        })
                    });
                    self.ranges[element] = [start?, count?];
                }
                self.phase = CanonicalVectorTransferPhase::Pack(element + 1);
            }
            CanonicalVectorTransferPhase::Done => {}
        }
        Ok(None)
    }
}

/// Resumable construction of the local physical-coordinate complementary map.
/// It owns both generations so a UI preparation can yield without borrowing
/// mutable application state.
pub struct CanonicalVectorTransferJob {
    source_mesh: Arc<TriMesh>,
    source: Arc<CanonicalWaveOperator>,
    target_mesh: Arc<TriMesh>,
    target: Arc<CanonicalWaveOperator>,
    work: CanonicalVectorTransferWork,
    done: bool,
}

impl CanonicalVectorTransferJob {
    pub fn new(
        source_mesh: Arc<TriMesh>,
        source: Arc<CanonicalWaveOperator>,
        target_mesh: Arc<TriMesh>,
        target: Arc<CanonicalWaveOperator>,
    ) -> Self {
        Self {
            source_mesh,
            source,
            target_mesh,
            target,
            work: CanonicalVectorTransferWork::new(),
            done: false,
        }
    }

    pub fn phase(&self) -> &'static str {
        self.work.phase.label()
    }

    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<CanonicalVectorTransferMap, WaveError>> {
        for _ in 0..budget {
            if self.done {
                return None;
            }
            match self.work.step(
                &self.source_mesh,
                &self.source,
                &self.target_mesh,
                &self.target,
            ) {
                Ok(Some(map)) => {
                    self.done = true;
                    return Some(Ok(map));
                }
                Ok(None) => {}
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            }
        }
        None
    }
}

impl CanonicalVectorTransferMap {
    fn identity(source: &CanonicalWaveOperator) -> Self {
        Self {
            source_samples: source.complementary_degrees_of_freedom(),
            identity: true,
            ranges: Vec::new(),
            blocks: Vec::new(),
            extended: 0,
            exposed: 0,
        }
    }

    pub fn prepare(
        source_mesh: &TriMesh,
        source: &CanonicalWaveOperator,
        target_mesh: &TriMesh,
        target: &CanonicalWaveOperator,
    ) -> Result<Self, WaveError> {
        let mut work = CanonicalVectorTransferWork::new();
        loop {
            if let Some(map) = work.step(source_mesh, source, target_mesh, target)? {
                return Ok(map);
            }
        }
    }

    pub fn exact_samples(&self) -> usize {
        if self.identity {
            return self.source_samples;
        }
        0
    }

    pub fn source_sample_count(&self) -> usize {
        self.source_samples
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// New elements the map describes; none on an identity map, which
    /// copies every sample.
    pub fn target_element_count(&self) -> usize {
        self.ranges.len()
    }

    /// New element `element`'s blocks, in the order they are summed.
    pub fn element_blocks(&self, element: usize) -> &[CanonicalVectorTransferBlock] {
        let [start, count] = self.ranges[element].map(|value| value as usize);
        &self.blocks[start..start + count]
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn transfer(
        &self,
        source: &[Point2],
    ) -> Result<(Vec<Point2>, CanonicalTransferReport), WaveError> {
        if source.len() != self.source_samples || source.iter().any(|value| !value.finite()) {
            return Err(WaveError::InvalidState);
        }
        if self.identity {
            return Ok((source.to_vec(), CanonicalTransferReport::default()));
        }
        let mut values = vec![Point2::default(); self.ranges.len() * QUADRATURE_SAMPLES];
        for (element, values) in values.chunks_exact_mut(QUADRATURE_SAMPLES).enumerate() {
            for block in self.element_blocks(element) {
                let start = block.source_element as usize * QUADRATURE_SAMPLES;
                let donors = &source[start..start + QUADRATURE_SAMPLES];
                for (value, weights) in values.iter_mut().zip(&block.weights) {
                    *value = weights
                        .iter()
                        .zip(donors)
                        .fold(*value, |value, (weight, donor)| value + *donor * *weight);
                }
            }
        }
        if values.iter().any(|value| !value.finite()) {
            return Err(WaveError::InvalidState);
        }
        Ok((
            values,
            CanonicalTransferReport {
                maximum_correction_ratio: 0.0,
                exposed_values: self.exposed,
                extended_values: self.extended,
            },
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanonicalHistoryTransferReport {
    pub source_energy: f64,
    pub target_energy: f64,
    /// Energy assigned to the topology/material edit. Positive means the edit
    /// introduced stored history energy; negative means it removed energy.
    pub edit_exchange: f64,
    pub physical_residual_norm: f64,
    pub exact_samples: usize,
    pub new_samples: usize,
    pub deleted_samples: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GapGroup {
    Topology(crate::CurveId, crate::CurveSpanId),
}

#[derive(Clone, Debug, PartialEq)]
enum GapTarget {
    Exact(usize),
    Interpolate {
        donors: Vec<(usize, f64)>,
        orientation: f64,
    },
    New,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalThinGapTransferTarget {
    pub donors: Vec<(u32, f64)>,
    pub exact: bool,
}

/// Prepared transfer of the physical thin-gap jump, independent of Q and b.
/// Matching is by stable object/span identity and authored parameter, so mesh
/// split/merge order cannot turn a physical trace into an unrelated donor.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalThinGapHistoryTransferMap {
    source_samples: Vec<ThinGapSample>,
    target_samples: Vec<ThinGapSample>,
    targets: Vec<GapTarget>,
    deleted_samples: usize,
}

impl CanonicalThinGapHistoryTransferMap {
    pub fn prepare(source: &[ThinGapSample], target: &[ThinGapSample]) -> Result<Self, WaveError> {
        let mut source_keys = BTreeSet::new();
        let mut target_keys = BTreeSet::new();
        if source.iter().any(|sample| {
            let (_, start, end, local) = gap_key_parts(sample.key);
            !sample.stiffness.is_finite()
                || sample.stiffness <= 0.0
                || !start.is_finite()
                || !end.is_finite()
                || start == end
                || local > 2
                || !source_keys.insert(sample.key)
        }) || target.iter().any(|sample| {
            let (_, start, end, local) = gap_key_parts(sample.key);
            !sample.stiffness.is_finite()
                || sample.stiffness <= 0.0
                || !start.is_finite()
                || !end.is_finite()
                || start == end
                || local > 2
                || !target_keys.insert(sample.key)
        }) {
            return Err(WaveError::InvalidMesh(
                "thin-gap history keys must be unique with positive stiffness",
            ));
        }
        let mut used = vec![false; source.len()];
        let mut targets = Vec::with_capacity(target.len());
        for target_sample in target {
            if let Some(index) = source
                .iter()
                .position(|source_sample| source_sample.key == target_sample.key)
            {
                used[index] = true;
                targets.push(GapTarget::Exact(index));
                continue;
            }
            let (target_group, target_start, target_end, target_local) =
                gap_key_parts(target_sample.key);
            let target_parameter = local_parameter(target_start, target_end, target_local);
            let donor_segment = source
                .iter()
                .enumerate()
                .filter_map(|(index, source_sample)| {
                    let (group, start, end, _) = gap_key_parts(source_sample.key);
                    if group != target_group
                        || target_parameter < start.min(end) - 2.0e-12
                        || target_parameter > start.max(end) + 2.0e-12
                    {
                        return None;
                    }
                    Some((index, start, end, (end - start).abs()))
                })
                .min_by(|left, right| left.3.total_cmp(&right.3));
            let Some((_, source_start, source_end, _)) = donor_segment else {
                targets.push(GapTarget::New);
                continue;
            };
            let mut segment_samples = Vec::new();
            for (index, source_sample) in source.iter().enumerate() {
                let (group, start, end, local) = gap_key_parts(source_sample.key);
                if group == target_group
                    && start.to_bits() == source_start.to_bits()
                    && end.to_bits() == source_end.to_bits()
                {
                    segment_samples.push((index, local_parameter(source_start, source_end, local)));
                }
            }
            if segment_samples.is_empty()
                || segment_samples
                    .iter()
                    .any(|(_, parameter)| !parameter.is_finite())
            {
                return Err(WaveError::InvalidMesh(
                    "a thin-gap segment has no valid history samples",
                ));
            }
            let donors = segment_samples
                .iter()
                .enumerate()
                .map(|(here, (index, parameter))| {
                    let weight = segment_samples
                        .iter()
                        .enumerate()
                        .filter(|(other, _)| *other != here)
                        .map(|(_, (_, other_parameter))| {
                            (target_parameter - other_parameter) / (parameter - other_parameter)
                        })
                        .product::<f64>();
                    (*index, weight)
                })
                .collect::<Vec<_>>();
            let orientation = if (source_end - source_start) * (target_end - target_start) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            for (donor, _) in &donors {
                used[*donor] = true;
            }
            targets.push(GapTarget::Interpolate {
                donors,
                orientation,
            });
        }
        Ok(Self {
            source_samples: source.to_vec(),
            target_samples: target.to_vec(),
            targets,
            deleted_samples: used.iter().filter(|used| !**used).count(),
        })
    }

    pub fn transfer(
        &self,
        source: &[CanonicalThinGapMemory],
    ) -> Result<(Vec<CanonicalThinGapMemory>, CanonicalHistoryTransferReport), WaveError> {
        if source.len() != self.source_samples.len() {
            return Err(WaveError::InvalidState);
        }
        let by_key = source
            .iter()
            .map(|entry| (entry.key, entry.jump))
            .collect::<BTreeMap<_, _>>();
        if by_key.len() != source.len() || source.iter().any(|entry| !entry.jump.is_finite()) {
            return Err(WaveError::InvalidState);
        }
        let source_values = self
            .source_samples
            .iter()
            .map(|sample| {
                by_key
                    .get(&sample.key)
                    .copied()
                    .ok_or(WaveError::InvalidState)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut exact_samples = 0;
        let mut new_samples = 0;
        let target = self
            .targets
            .iter()
            .zip(&self.target_samples)
            .map(|(mapping, sample)| {
                let jump = match mapping {
                    GapTarget::Exact(index) => {
                        exact_samples += 1;
                        source_values[*index]
                    }
                    GapTarget::Interpolate {
                        donors,
                        orientation,
                    } => {
                        orientation
                            * donors
                                .iter()
                                .map(|(donor, weight)| source_values[*donor] * weight)
                                .sum::<f64>()
                    }
                    GapTarget::New => {
                        new_samples += 1;
                        0.0
                    }
                };
                CanonicalThinGapMemory {
                    key: sample.key,
                    jump,
                }
            })
            .collect::<Vec<_>>();
        let source_energy = source_values
            .iter()
            .zip(&self.source_samples)
            .map(|(jump, sample)| 0.5 * sample.stiffness * jump * jump)
            .sum::<f64>();
        let target_energy = target
            .iter()
            .zip(&self.target_samples)
            .map(|(memory, sample)| 0.5 * sample.stiffness * memory.jump * memory.jump)
            .sum::<f64>();
        Ok((
            target,
            CanonicalHistoryTransferReport {
                source_energy,
                target_energy,
                edit_exchange: target_energy - source_energy,
                exact_samples,
                new_samples,
                deleted_samples: self.deleted_samples,
                ..CanonicalHistoryTransferReport::default()
            },
        ))
    }

    pub fn targets(&self) -> Vec<CanonicalThinGapTransferTarget> {
        self.targets
            .iter()
            .map(|target| match target {
                GapTarget::Exact(index) => CanonicalThinGapTransferTarget {
                    donors: vec![(*index as u32, 1.0)],
                    exact: true,
                },
                GapTarget::Interpolate {
                    donors,
                    orientation,
                } => CanonicalThinGapTransferTarget {
                    donors: donors
                        .iter()
                        .map(|(index, weight)| (*index as u32, *weight * *orientation))
                        .collect(),
                    exact: false,
                },
                GapTarget::New => CanonicalThinGapTransferTarget {
                    donors: Vec::new(),
                    exact: false,
                },
            })
            .collect()
    }

    pub fn source_energy_weights(&self) -> Vec<f64> {
        self.source_samples
            .iter()
            .map(|sample| sample.stiffness)
            .collect()
    }

    pub fn target_energy_weights(&self) -> Vec<f64> {
        self.target_samples
            .iter()
            .map(|sample| sample.stiffness)
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
enum TraceTarget {
    Map(Vec<(usize, f64)>),
    New,
}

/// Stable physical-trace transfer for outgoing pole currents. Modal indices
/// never cross the generation boundary; the target boundary performs its own
/// minimum-energy projection after this map is applied.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalOutgoingHistoryTransferMap {
    targets: Vec<TraceTarget>,
    source_trace_count: usize,
    deleted_samples: usize,
}

impl CanonicalOutgoingHistoryTransferMap {
    pub fn prepare(
        interpolation: &QuadraticTransferMap,
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
    ) -> Result<Self, WaveError> {
        if interpolation.source_dofs() != source.degrees_of_freedom()
            || interpolation.samples().len() != target.degrees_of_freedom()
        {
            return Err(WaveError::InvalidMesh(
                "the outgoing history map does not match the canonical generations",
            ));
        }
        let source_nodes = source
            .outgoing_boundary()
            .map(|boundary| boundary.trace_nodes())
            .unwrap_or_default();
        let source_positions = source_nodes
            .iter()
            .enumerate()
            .map(|(position, node)| (*node, position))
            .collect::<BTreeMap<_, _>>();
        let target_nodes = target
            .outgoing_boundary()
            .map(|boundary| boundary.trace_nodes())
            .unwrap_or_default();
        let mut used = vec![false; source_nodes.len()];
        let mut targets = Vec::with_capacity(target_nodes.len());
        for node in target_nodes {
            let Some(sample) = interpolation.samples()[*node as usize] else {
                targets.push(TraceTarget::New);
                continue;
            };
            let mut donors = BTreeMap::<usize, f64>::new();
            let mut valid = true;
            for (source_node, weight) in sample.nodes.iter().zip(sample.weights) {
                if weight.abs() <= 2.0e-13 {
                    continue;
                }
                let Some(position) = source_positions.get(source_node).copied() else {
                    valid = false;
                    break;
                };
                *donors.entry(position).or_default() += weight;
            }
            if !valid || donors.is_empty() {
                targets.push(TraceTarget::New);
                continue;
            }
            let weight_sum = donors.values().sum::<f64>();
            if (weight_sum - 1.0).abs() > 2.0e-11 {
                return Err(WaveError::InvalidMesh(
                    "the outgoing trace interpolation does not preserve constants",
                ));
            }
            for donor in donors.keys() {
                used[*donor] = true;
            }
            targets.push(TraceTarget::Map(donors.into_iter().collect()));
        }
        Ok(Self {
            targets,
            source_trace_count: source_nodes.len(),
            deleted_samples: used.iter().filter(|used| !**used).count(),
        })
    }

    pub fn transfer(
        &self,
        source_operator: &CanonicalWaveOperator,
        target_operator: &CanonicalWaveOperator,
        source: Option<&CanonicalOutgoingPhysicalMemory>,
    ) -> Result<
        (
            Option<CanonicalOutgoingPhysicalMemory>,
            CanonicalHistoryTransferReport,
        ),
        WaveError,
    > {
        let source_energy = match (source_operator.outgoing_boundary(), source) {
            (None, None) => 0.0,
            (Some(boundary), Some(memory)) => {
                if memory
                    .pole_currents
                    .iter()
                    .any(|values| values.len() != self.source_trace_count)
                {
                    return Err(WaveError::InvalidState);
                }
                boundary.project_physical_memory(memory)?.1.projected_energy
            }
            _ => return Err(WaveError::InvalidState),
        };
        let Some(target_boundary) = target_operator.outgoing_boundary() else {
            return Ok((
                None,
                CanonicalHistoryTransferReport {
                    source_energy,
                    edit_exchange: -source_energy,
                    deleted_samples: self.deleted_samples,
                    ..CanonicalHistoryTransferReport::default()
                },
            ));
        };
        let zero_source = CanonicalOutgoingPhysicalMemory {
            pole_currents: std::array::from_fn(|_| vec![0.0; self.source_trace_count]),
        };
        let source = source.unwrap_or(&zero_source);
        let mut exact_samples = 0;
        let mut new_samples = 0;
        let pole_currents = std::array::from_fn(|pole| {
            self.targets
                .iter()
                .map(|target| match target {
                    TraceTarget::Map(donors) => {
                        if donors.len() == 1 && donors[0].1 == 1.0 {
                            exact_samples += usize::from(pole == 0);
                        }
                        donors
                            .iter()
                            .map(|(donor, weight)| source.pole_currents[pole][*donor] * weight)
                            .sum()
                    }
                    TraceTarget::New => {
                        new_samples += usize::from(pole == 0);
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        });
        let physical = CanonicalOutgoingPhysicalMemory { pole_currents };
        let (_, projection) = target_boundary.project_physical_memory(&physical)?;
        let target_energy = projection.projected_energy;
        Ok((
            Some(physical),
            CanonicalHistoryTransferReport {
                source_energy,
                target_energy,
                edit_exchange: target_energy - source_energy,
                physical_residual_norm: projection.physical_residual_norm,
                exact_samples,
                new_samples,
                deleted_samples: self.deleted_samples,
            },
        ))
    }

    /// Composes physical-trace interpolation with the source and target
    /// energy-normalized modal bases. The returned row-major matrix maps the
    /// source normalized auxiliary vector directly to the target vector while
    /// remaining invariant to modal signs, ordering, and degenerate rotations.
    pub fn normalized_matrix(
        &self,
        source_operator: &CanonicalWaveOperator,
        target_operator: &CanonicalWaveOperator,
    ) -> Result<CanonicalOutgoingNormalizedTransfer, WaveError> {
        let mut work = CanonicalOutgoingNormalizedTransferWork::new();
        loop {
            if let Some(map) = work.step(self, source_operator, target_operator)? {
                return Ok(map);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalOutgoingNormalizedTransfer {
    pub source_count: usize,
    pub target_count: usize,
    pub identity: bool,
    pub values: Vec<f64>,
}

impl CanonicalOutgoingNormalizedTransfer {
    /// The target's normalized memory from the source's, as the device's
    /// handoff applies the matrix: a wall that only the target has starts at
    /// rest, and a wall the target lost takes its memory with it.
    pub fn apply(&self, source: &[f64]) -> Result<Vec<f64>, WaveError> {
        if source.len() != self.source_count || source.iter().any(|value| !value.is_finite()) {
            return Err(WaveError::InvalidState);
        }
        if self.identity {
            return Ok(source.to_vec());
        }
        if self.source_count == 0 || self.target_count == 0 {
            return Ok(vec![0.0; self.target_count]);
        }
        if self.values.len() != self.source_count * self.target_count {
            return Err(WaveError::InvalidState);
        }
        Ok(self
            .values
            .chunks_exact(self.source_count)
            .map(|row| {
                row.iter()
                    .zip(source)
                    .map(|(weight, value)| weight * value)
                    .sum()
            })
            .collect())
    }
}

/// The maps a generation's running state crosses to the next one through, as
/// the topology transaction prepares them for the device.
#[derive(Clone, Copy, Debug)]
pub struct CanonicalHandoffMaps<'a> {
    pub primary: &'a CanonicalPrimaryTransferMap,
    pub complementary: &'a CanonicalVectorTransferMap,
    pub thin_gap: &'a CanonicalThinGapHistoryTransferMap,
    pub outgoing: &'a CanonicalOutgoingNormalizedTransfer,
}

/// What a generation handoff reads of the state it carries, fixed or driven.
pub(crate) struct HandoffSource<'a> {
    pub operator: &'a CanonicalWaveOperator,
    pub primary_flux: &'a [f64],
    pub complementary_flux: &'a [Point2],
    /// `r`, empty without a restoring law.
    pub integrated_field: &'a [f64],
    pub thin_gaps: Vec<CanonicalThinGapMemory>,
    pub outgoing_z: &'a [f64],
}

/// What a handoff carries onto its target, before it is made a state there.
pub(crate) struct HandedFields {
    pub primary_flux: Vec<f64>,
    pub complementary_flux: Vec<Point2>,
    pub integrated: CanonicalIntegratedFieldTransfer,
    pub thin_gaps: Vec<CanonicalThinGapMemory>,
    pub outgoing_z: Vec<f64>,
}

/// The fields a generation handoff carries, as the device carries them,
/// whichever path either side runs: `Q` through the primary map with each
/// component's total where `desired_totals` puts it and the target's
/// `prescribed` nodes left to their signals, `r` on the primary map's rows
/// onto a target that keeps one ([`transfer_integrated_field`]), `b` through its
/// map - rebuilt about the target's `r` where both sides carry one
/// ([`transfer_oscillator_flux`]) - and the gaps' jumps and the wall's memory
/// through theirs. `target_temporal` is the target's driven operator, absent
/// on a fixed generation, which keeps no `r`.
pub(crate) fn hand_fields(
    source: &HandoffSource<'_>,
    target: &CanonicalWaveOperator,
    target_temporal: Option<&CanonicalTemporalWaveOperator>,
    prescribed: &[bool],
    maps: CanonicalHandoffMaps<'_>,
    desired_totals: &[Option<f64>],
) -> Result<HandedFields, WaveError> {
    let (primary_flux, _) =
        maps.primary
            .transfer(source.primary_flux, desired_totals, prescribed)?;
    let integrated = match target_temporal.filter(|temporal| temporal.has_restoring()) {
        Some(temporal) => {
            transfer_integrated_field(maps.primary, source.integrated_field, temporal)?
        }
        None => CanonicalIntegratedFieldTransfer {
            discarded: !source.integrated_field.is_empty(),
            ..CanonicalIntegratedFieldTransfer::default()
        },
    };
    let complementary_flux = if source.integrated_field.is_empty() || integrated.field.is_empty() {
        maps.complementary.transfer(source.complementary_flux)?.0
    } else {
        transfer_oscillator_flux(
            maps.complementary,
            source.operator,
            source.complementary_flux,
            source.integrated_field,
            target,
            &integrated.field,
        )?
        .0
    };
    let (thin_gaps, _) = maps.thin_gap.transfer(&source.thin_gaps)?;
    let outgoing_z = maps.outgoing.apply(source.outgoing_z)?;
    Ok(HandedFields {
        primary_flux,
        complementary_flux,
        integrated,
        thin_gaps,
        outgoing_z,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CanonicalOutgoingNormalizedTransferPhase {
    Validate,
    /// Each source trace node's damping, the modes' squares summed mode by
    /// mode, then the density it gives.
    SourceDamping(usize),
    /// Each target trace node's damping, then the projection it gives.
    TargetDamping(usize),
    /// A source mode's row carried onto the target trace, mode by mode.
    Carry(usize),
    /// A target mode's row through the target's projection, mode by mode.
    Project(usize),
    /// The pairs of a block of [`COMPOSED_TILE`] target modes, from this
    /// target mode, with source modes from this one.
    Tiles {
        target: usize,
        source: usize,
    },
    ValidateValues(usize),
    Done,
}

impl CanonicalOutgoingNormalizedTransferPhase {
    const fn label(self) -> &'static str {
        match self {
            Self::Validate => "Checking outgoing-history transfer",
            Self::SourceDamping(_)
            | Self::TargetDamping(_)
            | Self::Carry(_)
            | Self::Project(_)
            | Self::Tiles { .. } => "Composing outgoing-history bases",
            Self::ValidateValues(_) => "Validating outgoing-history transfer",
            Self::Done => "Finished",
        }
    }
}

/// The modes on either side a tile of the composition pairs: its sixteen
/// sums run side by side, each over the target trace in its own order.
const COMPOSED_TILE: usize = 4;

/// About the products a step of the composition takes, a block of target
/// modes against as many source modes as the trace allows: some 0.1 ms
/// natively.
const COMPOSED_PRODUCTS_PER_STEP: usize = 1 << 19;

struct CanonicalOutgoingNormalizedTransferWork {
    phase: CanonicalOutgoingNormalizedTransferPhase,
    source_count: usize,
    target_count: usize,
    /// What turns a source mode's trace row into its pole-current density,
    /// one over each node's length.
    source_density: Vec<f64>,
    /// What projects a target node's density onto a target mode's trace row,
    /// its length over its damping.
    target_projection: Vec<f64>,
    pole_transform: [[f64; 3]; 3],
    /// Each source mode's pole-current density interpolated onto the target
    /// trace, a row of the target's trace length per source mode.
    carried: Vec<f64>,
    /// Each target mode's trace row through the target's projection, a row
    /// per target mode.
    projected: Vec<f64>,
    values: Vec<f64>,
    /// About the products a step of the tiles takes:
    /// [`COMPOSED_PRODUCTS_PER_STEP`], or a test's tile a step.
    products_per_step: usize,
}

impl CanonicalOutgoingNormalizedTransferWork {
    fn new() -> Self {
        Self {
            phase: CanonicalOutgoingNormalizedTransferPhase::Validate,
            source_count: 0,
            target_count: 0,
            source_density: Vec::new(),
            target_projection: Vec::new(),
            pole_transform: [[0.0; 3]; 3],
            carried: Vec::new(),
            projected: Vec::new(),
            values: Vec::new(),
            products_per_step: COMPOSED_PRODUCTS_PER_STEP,
        }
    }

    fn step(
        &mut self,
        map: &CanonicalOutgoingHistoryTransferMap,
        source_operator: &CanonicalWaveOperator,
        target_operator: &CanonicalWaveOperator,
    ) -> Result<Option<CanonicalOutgoingNormalizedTransfer>, WaveError> {
        match self.phase {
            CanonicalOutgoingNormalizedTransferPhase::Validate => {
                self.source_count = source_operator
                    .outgoing_boundary()
                    .map_or(0, CanonicalOutgoingBoundary::auxiliary_count);
                self.target_count = target_operator
                    .outgoing_boundary()
                    .map_or(0, CanonicalOutgoingBoundary::auxiliary_count);
                let (Some(source), Some(target)) = (
                    source_operator.outgoing_boundary(),
                    target_operator.outgoing_boundary(),
                ) else {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Done;
                    return Ok(Some(CanonicalOutgoingNormalizedTransfer {
                        source_count: self.source_count,
                        target_count: self.target_count,
                        identity: self.source_count == 0 && self.target_count == 0,
                        values: Vec::new(),
                    }));
                };
                // The rows the composition carries and projects lie end to
                // end, a trace's length each.
                if map.source_trace_count != source.trace_nodes().len()
                    || map.targets.len() != target.trace_nodes().len()
                    || source.trace_lengths().len() != map.source_trace_count
                    || target.trace_lengths().len() != map.targets.len()
                    || source
                        .modes()
                        .iter()
                        .any(|mode| mode.trace().len() != map.source_trace_count)
                    || target
                        .modes()
                        .iter()
                        .any(|mode| mode.trace().len() != map.targets.len())
                {
                    return Err(WaveError::InvalidState);
                }
                let identity = self.source_count == self.target_count
                    && source == target
                    && map.targets.iter().enumerate().all(|(index, target)| {
                        matches!(target, TraceTarget::Map(donors) if donors.as_slice() == [(index, 1.0)])
                    });
                if identity {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Done;
                    return Ok(Some(CanonicalOutgoingNormalizedTransfer {
                        source_count: self.source_count,
                        target_count: self.target_count,
                        identity: true,
                        values: Vec::new(),
                    }));
                }
                self.values = vec![0.0; self.source_count * self.target_count];
                let (energy, inverse_energy) = crate::canonical_wave::pole_energy_transform()?;
                self.pole_transform = std::array::from_fn(|row| {
                    std::array::from_fn(|column| {
                        (0..3)
                            .map(|index| energy[row][index] * inverse_energy[index][column])
                            .sum()
                    })
                });
                // The physical carry, `CanonicalOutgoingBoundary::physical_memory`,
                // the trace map and `project_physical_memory`, composed: a
                // source row over each node's length, interpolated, then
                // projected through each target node's length over its damping.
                // The dampings sum here first, a mode a step.
                self.source_density = vec![0.0; map.source_trace_count];
                self.target_projection = vec![0.0; map.targets.len()];
                self.carried = Vec::with_capacity(source.modes().len() * map.targets.len());
                self.projected = Vec::with_capacity(target.modes().len() * map.targets.len());
                self.phase = CanonicalOutgoingNormalizedTransferPhase::SourceDamping(0);
            }
            CanonicalOutgoingNormalizedTransferPhase::SourceDamping(mode) => {
                let source = source_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                if let Some(source_mode) = source.modes().get(mode) {
                    for (damping, trace) in self.source_density.iter_mut().zip(source_mode.trace())
                    {
                        *damping += trace.powi(2);
                    }
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::SourceDamping(mode + 1);
                } else {
                    for (density, length) in
                        self.source_density.iter_mut().zip(source.trace_lengths())
                    {
                        *density = if *density > 0.0 && *length > 0.0 {
                            1.0 / length
                        } else {
                            0.0
                        };
                    }
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::TargetDamping(0);
                }
            }
            CanonicalOutgoingNormalizedTransferPhase::TargetDamping(mode) => {
                let target = target_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                if let Some(target_mode) = target.modes().get(mode) {
                    for (damping, trace) in
                        self.target_projection.iter_mut().zip(target_mode.trace())
                    {
                        *damping += trace.powi(2);
                    }
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::TargetDamping(mode + 1);
                } else {
                    for (projection, length) in self
                        .target_projection
                        .iter_mut()
                        .zip(target.trace_lengths())
                    {
                        let damping = *projection;
                        *projection = if damping > 0.0 && *length > 0.0 {
                            length / damping
                        } else {
                            0.0
                        };
                    }
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Carry(0);
                }
            }
            CanonicalOutgoingNormalizedTransferPhase::Carry(mode) => {
                let source = source_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                let Some(source_mode) = source.modes().get(mode) else {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Project(0);
                    return Ok(None);
                };
                self.carried.extend(map.targets.iter().map(|mapping| {
                    match mapping {
                        TraceTarget::Map(donors) => donors
                            .iter()
                            .map(|(source_trace, weight)| {
                                weight
                                    * source_mode.trace()[*source_trace]
                                    * self.source_density[*source_trace]
                            })
                            .sum::<f64>(),
                        TraceTarget::New => 0.0,
                    }
                }));
                self.phase = CanonicalOutgoingNormalizedTransferPhase::Carry(mode + 1);
            }
            CanonicalOutgoingNormalizedTransferPhase::Project(mode) => {
                let target = target_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                let Some(target_mode) = target.modes().get(mode) else {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Tiles {
                        target: 0,
                        source: 0,
                    };
                    return Ok(None);
                };
                self.projected.extend(
                    target_mode
                        .trace()
                        .iter()
                        .zip(&self.target_projection)
                        .map(|(trace, projection)| trace * projection),
                );
                self.phase = CanonicalOutgoingNormalizedTransferPhase::Project(mode + 1);
            }
            CanonicalOutgoingNormalizedTransferPhase::Tiles { target, source } => {
                let source_boundary = source_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                let target_boundary = target_operator
                    .outgoing_boundary()
                    .ok_or(WaveError::InvalidState)?;
                let (source_modes, target_modes) =
                    (source_boundary.modes(), target_boundary.modes());
                if target >= target_modes.len() || source_modes.is_empty() {
                    self.carried = Vec::new();
                    self.projected = Vec::new();
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::ValidateValues(0);
                    return Ok(None);
                }
                let trace = map.targets.len();
                let reach = (self.products_per_step / (COMPOSED_TILE * trace.max(1)))
                    .max(COMPOSED_TILE)
                    / COMPOSED_TILE
                    * COMPOSED_TILE;
                let targets = target..(target + COMPOSED_TILE).min(target_modes.len());
                let end = (source + reach).min(source_modes.len());
                for first in (source..end).step_by(COMPOSED_TILE) {
                    let sources = first..(first + COMPOSED_TILE).min(end);
                    let overlaps = composed_overlaps(
                        &self.projected,
                        &self.carried,
                        trace,
                        targets.clone(),
                        sources.clone(),
                    );
                    for (target_index, overlaps) in targets.clone().zip(overlaps) {
                        let target_mode = &target_modes[target_index];
                        for (source_index, overlap) in sources.clone().zip(overlaps) {
                            let source_mode = &source_modes[source_index];
                            let (Some(target_offset), Some(source_offset)) = (
                                target_mode.auxiliary_offset(),
                                source_mode.auxiliary_offset(),
                            ) else {
                                continue;
                            };
                            let spatial = overlap * (source_mode.decay / target_mode.decay).sqrt();
                            for target_row in 0..3 {
                                for source_column in 0..3 {
                                    self.values[(target_offset + target_row)
                                        * self.source_count
                                        + source_offset
                                        + source_column] +=
                                        spatial * self.pole_transform[target_row][source_column];
                                }
                            }
                        }
                    }
                }
                self.phase = if end < source_modes.len() {
                    CanonicalOutgoingNormalizedTransferPhase::Tiles {
                        target,
                        source: end,
                    }
                } else {
                    CanonicalOutgoingNormalizedTransferPhase::Tiles {
                        target: targets.end,
                        source: 0,
                    }
                };
            }
            CanonicalOutgoingNormalizedTransferPhase::ValidateValues(start) => {
                const VALIDATION_BLOCK: usize = 4096;
                let end = (start + VALIDATION_BLOCK).min(self.values.len());
                if self.values[start..end]
                    .iter()
                    .any(|value| !value.is_finite())
                {
                    return Err(WaveError::InvalidState);
                }
                if end < self.values.len() {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::ValidateValues(end);
                } else {
                    self.phase = CanonicalOutgoingNormalizedTransferPhase::Done;
                    return Ok(Some(CanonicalOutgoingNormalizedTransfer {
                        source_count: self.source_count,
                        target_count: self.target_count,
                        identity: false,
                        values: std::mem::take(&mut self.values),
                    }));
                }
            }
            CanonicalOutgoingNormalizedTransferPhase::Done => {}
        }
        Ok(None)
    }
}

/// The values the composition makes as it made them before its rows were
/// carried and projected once and its pairs summed in tiles: the dampings
/// summed a node at a time, then a mode pair at a time over the trace map.
/// The oracle of [`CanonicalOutgoingNormalizedTransferWork`], to the bit.
#[cfg(test)]
fn pairwise_normalized_values(
    map: &CanonicalOutgoingHistoryTransferMap,
    source_operator: &CanonicalWaveOperator,
    target_operator: &CanonicalWaveOperator,
) -> Vec<f64> {
    let source = source_operator.outgoing_boundary().unwrap();
    let target = target_operator.outgoing_boundary().unwrap();
    let (source_count, target_count) = (source.auxiliary_count(), target.auxiliary_count());
    let (energy, inverse_energy) = crate::canonical_wave::pole_energy_transform().unwrap();
    let pole_transform: [[f64; 3]; 3] = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|index| energy[row][index] * inverse_energy[index][column])
                .sum()
        })
    });
    let damping = |boundary: &CanonicalOutgoingBoundary, trace: usize| {
        boundary
            .modes()
            .iter()
            .map(|mode| mode.trace()[trace].powi(2))
            .sum::<f64>()
    };
    let source_density = source
        .trace_lengths()
        .iter()
        .enumerate()
        .map(|(trace, length)| {
            if damping(source, trace) > 0.0 && *length > 0.0 {
                1.0 / length
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let target_projection = target
        .trace_lengths()
        .iter()
        .enumerate()
        .map(|(trace, length)| {
            let damping = damping(target, trace);
            if damping > 0.0 && *length > 0.0 {
                length / damping
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mut values = vec![0.0; source_count * target_count];
    for target_mode in target.modes() {
        for source_mode in source.modes() {
            let (Some(target_offset), Some(source_offset)) = (
                target_mode.auxiliary_offset(),
                source_mode.auxiliary_offset(),
            ) else {
                continue;
            };
            let mut overlap = 0.0;
            for (target_trace, mapping) in map.targets.iter().enumerate() {
                let target_weight =
                    target_mode.trace()[target_trace] * target_projection[target_trace];
                let source_weight = match mapping {
                    TraceTarget::Map(donors) => donors
                        .iter()
                        .map(|(source_trace, weight)| {
                            weight
                                * source_mode.trace()[*source_trace]
                                * source_density[*source_trace]
                        })
                        .sum::<f64>(),
                    TraceTarget::New => 0.0,
                };
                overlap += target_weight * source_weight;
            }
            let spatial = overlap * (source_mode.decay / target_mode.decay).sqrt();
            for target_row in 0..3 {
                for source_column in 0..3 {
                    values[(target_offset + target_row) * source_count
                        + source_offset
                        + source_column] += spatial * pole_transform[target_row][source_column];
                }
            }
        }
    }
    values
}

/// The overlaps of the projected target rows `targets` with the carried
/// source rows `sources`, rows of `trace` values, at most a
/// [`COMPOSED_TILE`] of each: `overlaps[target][source]`. Each is the sum
/// over the trace in its order from zero, as a pair at a time took it, so
/// the values are the same to the bit; a full tile runs its sixteen sums
/// side by side. Kept out of line: inlined into the step, whether the
/// sixteen sums stayed in registers turned on what else the module held, and
/// the projection's reused buffers (2026-12-19) spilled them, the double
/// slit's composition 81 ms a remesh where it took 109.
#[inline(never)]
fn composed_overlaps(
    projected: &[f64],
    carried: &[f64],
    trace: usize,
    targets: std::ops::Range<usize>,
    sources: std::ops::Range<usize>,
) -> [[f64; COMPOSED_TILE]; COMPOSED_TILE] {
    fn row(rows: &[f64], trace: usize, index: usize) -> &[f64] {
        &rows[index * trace..(index + 1) * trace]
    }
    let mut overlaps = [[0.0; COMPOSED_TILE]; COMPOSED_TILE];
    if targets.len() == COMPOSED_TILE && sources.len() == COMPOSED_TILE {
        let projected: [&[f64]; COMPOSED_TILE] =
            std::array::from_fn(|index| row(projected, trace, targets.start + index));
        let carried: [&[f64]; COMPOSED_TILE] =
            std::array::from_fn(|index| row(carried, trace, sources.start + index));
        for node in 0..trace {
            let target_weights = projected.map(|row| row[node]);
            let source_weights = carried.map(|row| row[node]);
            for (sums, target_weight) in overlaps.iter_mut().zip(target_weights) {
                for (sum, source_weight) in sums.iter_mut().zip(source_weights) {
                    *sum += target_weight * source_weight;
                }
            }
        }
    } else {
        for (sums, target) in overlaps.iter_mut().zip(targets) {
            for (sum, source) in sums.iter_mut().zip(sources.clone()) {
                for (target_weight, source_weight) in row(projected, trace, target)
                    .iter()
                    .zip(row(carried, trace, source))
                {
                    *sum += target_weight * source_weight;
                }
            }
        }
    }
    overlaps
}

/// Resumable composition of physical outgoing-trace correspondence with the
/// source and target energy-normalized modal bases.
pub struct CanonicalOutgoingNormalizedTransferJob {
    map: Arc<CanonicalOutgoingHistoryTransferMap>,
    source: Arc<CanonicalWaveOperator>,
    target: Arc<CanonicalWaveOperator>,
    work: CanonicalOutgoingNormalizedTransferWork,
    done: bool,
}

impl CanonicalOutgoingNormalizedTransferJob {
    pub fn new(
        map: Arc<CanonicalOutgoingHistoryTransferMap>,
        source: Arc<CanonicalWaveOperator>,
        target: Arc<CanonicalWaveOperator>,
    ) -> Self {
        Self {
            map,
            source,
            target,
            work: CanonicalOutgoingNormalizedTransferWork::new(),
            done: false,
        }
    }

    pub fn phase(&self) -> &'static str {
        self.work.phase.label()
    }

    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<CanonicalOutgoingNormalizedTransfer, WaveError>> {
        for _ in 0..budget {
            if self.done {
                return None;
            }
            match self.work.step(&self.map, &self.source, &self.target) {
                Ok(Some(map)) => {
                    self.done = true;
                    return Some(Ok(map));
                }
                Ok(None) => {}
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            }
        }
        None
    }
}

fn gap_key_parts(key: ThinGapTraceKey) -> (GapGroup, f64, f64, u8) {
    match key {
        ThinGapTraceKey::Topology {
            curve,
            span,
            start_bits,
            end_bits,
            local,
        } => (
            GapGroup::Topology(curve, span),
            f64::from_bits(start_bits),
            f64::from_bits(end_bits),
            local,
        ),
    }
}

fn local_parameter(start: f64, end: f64, local: u8) -> f64 {
    match local {
        0 => start,
        1 => 0.5 * (start + end),
        2 => end,
        _ => f64::NAN,
    }
}

fn triangle_centroid(mesh: &TriMesh, vertices: [usize; 3]) -> Point2 {
    vertices.iter().fold(Point2::default(), |sum, vertex| {
        sum + mesh.vertices[*vertex].point
    }) / 3.0
}

/// Grows `distance` by up to `rings` element rings across shared edges and
/// returns the mesh's walls, the edges only one element owns: the outer
/// boundary, hole rims and each side of a curve. The two sides of a curve are
/// separate vertices, so no ring crosses one.
/// Extends each element's distance in rings from those at zero, up to
/// `rings`, across shared sides, and finds the sides only one element has,
/// a slice at a time: the sides filed, their adjacency, each ring and the
/// walls, [`DISTANCE_SLICE`] a step, in the order one pass takes them. In one
/// step it was 11.6 to 13 ms at 88,000 nodes on the M1 Max (2026-12-05).
struct ElementDistances {
    rings: usize,
    stage: DistanceStage,
    sides: BTreeMap<(usize, usize), Vec<usize>>,
    adjacent: Vec<Vec<usize>>,
    /// The sides only one element has, in side order.
    walls: Vec<[usize; 2]>,
}

/// Where an [`ElementDistances`] is: the next element whose sides it files,
/// the last side whose adjacency or wall it took, or the ring and element it
/// extends from.
#[derive(Clone, Copy)]
enum DistanceStage {
    Sides(usize),
    Adjacent(Option<(usize, usize)>),
    Rings(usize, usize),
    Walls(Option<(usize, usize)>),
    Done,
}

/// The elements or sides an [`ElementDistances`] takes a step.
const DISTANCE_SLICE: usize = 4096;

impl ElementDistances {
    fn new(rings: usize) -> Self {
        Self {
            rings,
            stage: DistanceStage::Sides(0),
            sides: BTreeMap::new(),
            adjacent: Vec::new(),
            walls: Vec::new(),
        }
    }

    /// One slice of the walk over `mesh`, extending `distance`: whether the
    /// distances and the walls are done.
    fn step(&mut self, mesh: &TriMesh, distance: &mut [usize]) -> bool {
        let count = mesh.triangles.len();
        let after = |side: Option<(usize, usize)>| {
            (
                side.map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded),
                std::ops::Bound::Unbounded,
            )
        };
        match self.stage {
            DistanceStage::Sides(start) => {
                let end = (start + DISTANCE_SLICE).min(count);
                for (triangle, element) in mesh.triangles[start..end].iter().enumerate() {
                    for [left, right] in [
                        [element.vertices[0], element.vertices[1]],
                        [element.vertices[1], element.vertices[2]],
                        [element.vertices[2], element.vertices[0]],
                    ] {
                        self.sides
                            .entry((left.min(right), left.max(right)))
                            .or_default()
                            .push(start + triangle);
                    }
                }
                self.stage = if end < count {
                    DistanceStage::Sides(end)
                } else {
                    self.adjacent = vec![Vec::new(); count];
                    DistanceStage::Adjacent(None)
                };
            }
            DistanceStage::Adjacent(last) => {
                let mut taken = None;
                for (side, triangles) in self.sides.range(after(last)).take(DISTANCE_SLICE) {
                    for &left in triangles {
                        for &right in triangles {
                            if left != right {
                                self.adjacent[left].push(right);
                            }
                        }
                    }
                    taken = Some(*side);
                }
                self.stage = match taken {
                    Some(side) => DistanceStage::Adjacent(Some(side)),
                    None => DistanceStage::Rings(0, 0),
                };
            }
            DistanceStage::Rings(ring, _) if ring >= self.rings => {
                self.stage = DistanceStage::Walls(None);
            }
            DistanceStage::Rings(ring, start) => {
                let end = (start + DISTANCE_SLICE).min(count);
                for left in start..end {
                    if distance[left] != ring {
                        continue;
                    }
                    for &right in &self.adjacent[left] {
                        if distance[right] > ring + 1 {
                            distance[right] = ring + 1;
                        }
                    }
                }
                self.stage = if end < count {
                    DistanceStage::Rings(ring, end)
                } else {
                    DistanceStage::Rings(ring + 1, 0)
                };
            }
            DistanceStage::Walls(last) => {
                let mut taken = None;
                for (side, triangles) in self.sides.range(after(last)).take(DISTANCE_SLICE) {
                    if triangles.len() == 1 {
                        self.walls.push([side.0, side.1]);
                    }
                    taken = Some(*side);
                }
                self.stage = match taken {
                    Some(side) => DistanceStage::Walls(Some(side)),
                    None => DistanceStage::Done,
                };
            }
            DistanceStage::Done => {}
        }
        matches!(self.stage, DistanceStage::Done)
    }
}

fn barycentric(mesh: &TriMesh, vertices: [usize; 3], point: Point2) -> Option<[f64; 3]> {
    let [a, b, c] = vertices.map(|vertex| mesh.vertices.get(vertex).map(|vertex| vertex.point));
    let [a, b, c] = [a?, b?, c?];
    let area = (b - a).cross(c - a);
    if !area.is_finite() || area <= 0.0 {
        return None;
    }
    let l1 = (point - a).cross(c - a) / area;
    let l2 = (b - a).cross(point - a) / area;
    Some([1.0 - l1 - l2, l1, l2])
}

/// The share of a new element the old mesh must cover on its side for the
/// element to take the projection. A curve meshed again with other chords
/// leaves a new element's corner on the curve beyond the old chord: IV-10
/// saw new nodes up to 0.065 of an element's height outside the old mesh,
/// a sliver under a tenth of the element, which the projection's quadratic
/// is fitted across. An edit that uncovers more leaves the element to its
/// samples, each taken as before.
const PROJECTED_COVER: f64 = 0.75;

/// A sample layout, its samples' barycentric coordinates bit for bit, and
/// its [`lagrange`] basis.
type LayoutBasis = ([[u64; 3]; QUADRATURE_SAMPLES], [[f64; 6]; 6]);

/// What [`projected_blocks`] keeps from one element to the next: the Lagrange
/// bases of the sample layouts it has met, which depend only on where the
/// samples sit in their element, and its working lists.
#[derive(Default)]
struct ProjectionScratch {
    bases: Vec<LayoutBasis>,
    donors: Vec<usize>,
    /// The overlaps' polygons one after another, each overlap's donor and
    /// range in `points`.
    points: Vec<Point2>,
    overlaps: Vec<(usize, std::ops::Range<usize>)>,
    clip: [Vec<Point2>; 2],
    reached: Vec<bool>,
    frontier: Vec<usize>,
}

impl ProjectionScratch {
    /// [`lagrange`] of `samples`, solved once for each layout.
    fn basis(
        bases: &mut Vec<LayoutBasis>,
        samples: &[crate::LinearConstitutiveSample],
    ) -> Result<[[f64; 6]; 6], WaveError> {
        let Ok(samples) = <&[_; QUADRATURE_SAMPLES]>::try_from(samples) else {
            return lagrange(samples);
        };
        let layout = samples.map(|sample| sample.barycentric.map(f64::to_bits));
        if let Some((_, basis)) = bases.iter().find(|(seen, _)| *seen == layout) {
            return Ok(*basis);
        }
        let basis = lagrange(samples)?;
        bases.push((layout, basis));
        Ok(basis)
    }
}

/// New element `element`'s samples as the L2 projection of the old
/// piecewise quadratic over the part of it the old mesh covers on its side:
/// a block for each old element it overlaps there, pushed onto `blocks`.
/// `false`, and `blocks` as it was, where its centre lies outside the old
/// mesh or the old mesh covers too little of it.
fn projected_blocks(
    bins: &CanonicalSourceBins,
    swept_ground: Option<&SweptGround>,
    (source_mesh, source): (&TriMesh, &CanonicalWaveOperator),
    (target_mesh, target): (&TriMesh, &CanonicalWaveOperator),
    (element, region): (usize, Option<crate::RegionId>),
    scratch: &mut ProjectionScratch,
    blocks: &mut Vec<CanonicalVectorTransferBlock>,
) -> Result<bool, WaveError> {
    let triangle = target_mesh.triangles[element];
    let corners = triangle
        .vertices
        .map(|vertex| target_mesh.vertices[vertex].point);
    let area = polygon_area(&corners);
    let centre = (corners[0] + corners[1] + corners[2]) / 3.0;
    let Some((home, _)) = bins.locate(source_mesh, centre, region) else {
        return Ok(false);
    };
    if swept_ground.is_some_and(|ground| {
        ground.across(
            (
                triangle_centroid(source_mesh, source_mesh.triangles[home].vertices),
                &BTreeSet::new(),
            ),
            (centre, &BTreeSet::new()),
        )
    }) {
        return Ok(false);
    }
    let lo = Point2::new(
        corners[0].x.min(corners[1].x).min(corners[2].x),
        corners[0].y.min(corners[1].y).min(corners[2].y),
    );
    let hi = Point2::new(
        corners[0].x.max(corners[1].x).max(corners[2].x),
        corners[0].y.max(corners[1].y).max(corners[2].y),
    );
    let ProjectionScratch {
        bases,
        donors,
        points,
        overlaps,
        clip: [polygon, input],
        reached,
        frontier,
    } = scratch;
    bins.around(lo, hi, donors);
    points.clear();
    overlaps.clear();
    for &donor in donors.iter() {
        let donor_triangle = source_mesh.triangles[donor];
        if region.is_some_and(|region| donor_triangle.region != region) {
            continue;
        }
        clip(
            corners,
            donor_triangle
                .vertices
                .map(|vertex| source_mesh.vertices[vertex].point),
            polygon,
            input,
        );
        if polygon_area(polygon) > 0.0 {
            overlaps.push((donor, points.len()..points.len() + polygon.len()));
            points.extend_from_slice(polygon);
        }
    }
    // Its own side's: the overlaps reached from the one under its centre
    // through the edges they share. A reflecting wall gives each side its
    // own nodes, so the walk never crosses one, where the other side's
    // elements, across a curve meshed again, overlap it in a sliver.
    let edges = |donor: usize| &source.element_nodes()[donor][3..6];
    reached.clear();
    reached.extend(overlaps.iter().map(|(donor, _)| *donor == home));
    frontier.clear();
    frontier.extend(reached.iter().position(|reached| *reached));
    while let Some(from) = frontier.pop() {
        for to in 0..overlaps.len() {
            if !reached[to]
                && edges(overlaps[from].0)
                    .iter()
                    .any(|node| edges(overlaps[to].0).contains(node))
            {
                reached[to] = true;
                frontier.push(to);
            }
        }
    }
    let own = element_samples(target, element);
    let basis = ProjectionScratch::basis(bases, own)?;
    // `mass` and each block's `weights` are the integrals of products of
    // the new element's Lagrange functions with its own and with the old
    // element's, over the overlap, in units of the new element's area. A
    // product is quartic, which the six-point rule takes exactly.
    let mut mass = [[0.0; 6]; 6];
    let mut covered = 0.0;
    let first = blocks.len();
    for ((donor, range), _) in overlaps
        .iter()
        .zip(reached.iter())
        .filter(|(_, reached)| **reached)
    {
        let polygon = &points[range.clone()];
        let donor_triangle = source_mesh.triangles[*donor];
        let theirs = element_samples(source, *donor);
        let donor_basis = if theirs
            .iter()
            .zip(own)
            .all(|(theirs, own)| theirs.barycentric == own.barycentric)
        {
            basis
        } else {
            ProjectionScratch::basis(bases, theirs)?
        };
        let mut weights = [[0.0; 6]; 6];
        for fan in 1..polygon.len() - 1 {
            let piece = [polygon[0], polygon[fan], polygon[fan + 1]];
            let share = polygon_area(&piece) / area;
            if share <= 0.0 {
                continue;
            }
            covered += share;
            for (at, weight) in crate::wave_quadratic::stiffness_quadrature() {
                let point = piece[0] * at[0] + piece[1] * at[1] + piece[2] * at[2];
                let (Some(here), Some(there)) = (
                    barycentric(target_mesh, triangle.vertices, point),
                    barycentric(source_mesh, donor_triangle.vertices, point),
                ) else {
                    return Err(WaveError::InvalidMesh(
                        "the vector projection meets a degenerate element",
                    ));
                };
                let (here, there) = (evaluate(&basis, here), evaluate(&donor_basis, there));
                for row in 0..6 {
                    for column in 0..6 {
                        weights[row][column] += share * weight * here[row] * there[column];
                        mass[row][column] += share * weight * here[row] * here[column];
                    }
                }
            }
        }
        blocks.push(CanonicalVectorTransferBlock {
            source_element: u32::try_from(*donor)
                .map_err(|_| WaveError::InvalidMesh("too many complementary donor elements"))?,
            weights,
        });
    }
    if covered < PROJECTED_COVER {
        blocks.truncate(first);
        return Ok(false);
    }
    // The mass matrix's inverse, column by column.
    let inverse = inverse_six(mass)?;
    for block in &mut blocks[first..] {
        let integrals = block.weights;
        block.weights = std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                inverse
                    .iter()
                    .zip(&integrals)
                    .map(|(inverse, integrals)| inverse[row] * integrals[column])
                    .sum()
            })
        });
    }
    Ok(true)
}

fn element_samples(
    operator: &CanonicalWaveOperator,
    element: usize,
) -> &[crate::LinearConstitutiveSample] {
    &operator.constitutive_samples()
        [element * QUADRATURE_SAMPLES..(element + 1) * QUADRATURE_SAMPLES]
}

/// `subject` cut to `clipper`, both counter-clockwise, in `polygon`: empty,
/// or fewer than three corners, where they do not overlap. `input` is the
/// space each cut reads the last one's corners from.
fn clip(
    subject: [Point2; 3],
    clipper: [Point2; 3],
    polygon: &mut Vec<Point2>,
    input: &mut Vec<Point2>,
) {
    polygon.clear();
    polygon.extend_from_slice(&subject);
    for edge in 0..3 {
        let (a, b) = (clipper[edge], clipper[(edge + 1) % 3]);
        let side = |point: Point2| (b - a).cross(point - a);
        std::mem::swap(polygon, input);
        polygon.clear();
        for (index, &current) in input.iter().enumerate() {
            let previous = input[(index + input.len() - 1) % input.len()];
            let (here, before) = (side(current), side(previous));
            if (here >= 0.0) != (before >= 0.0) {
                polygon.push(previous + (current - previous) * (before / (before - here)));
            }
            if here >= 0.0 {
                polygon.push(current);
            }
        }
        if polygon.is_empty() {
            break;
        }
    }
}

fn polygon_area(polygon: &[Point2]) -> f64 {
    if polygon.len() < 3 {
        return 0.0;
    }
    0.5 * (1..polygon.len() - 1)
        .map(|fan| (polygon[fan] - polygon[0]).cross(polygon[fan + 1] - polygon[0]))
        .sum::<f64>()
}

/// Rows `L` with `L · monomials(λ)` the six Lagrange functions of `samples`.
fn lagrange(samples: &[crate::LinearConstitutiveSample]) -> Result<[[f64; 6]; 6], WaveError> {
    let mut basis = [[0.0; 6]; 6];
    for column in 0..6 {
        let mut monomial = [0.0; 6];
        monomial[column] = 1.0;
        let weights = quadratic_sample_weights_for(samples, monomial)?;
        for row in 0..6 {
            basis[row][column] = weights[row];
        }
    }
    Ok(basis)
}

fn evaluate(basis: &[[f64; 6]; 6], at: [f64; 3]) -> [f64; 6] {
    let values = monomials(at);
    std::array::from_fn(|row| (0..6).map(|k| basis[row][k] * values[k]).sum())
}

fn monomials([_l0, l1, l2]: [f64; 3]) -> [f64; 6] {
    [1.0, l1, l2, l1 * l1, l1 * l2, l2 * l2]
}

fn quadratic_sample_weights(
    samples: &[crate::LinearConstitutiveSample],
    target: [f64; 3],
) -> Result<[f64; 6], WaveError> {
    quadratic_sample_weights_for(samples, monomials(target))
}

/// The weights on `samples` that give the quadratic whose monomials, as
/// [`monomials`] orders them, take the values `target`.
fn quadratic_sample_weights_for(
    samples: &[crate::LinearConstitutiveSample],
    target: [f64; 6],
) -> Result<[f64; 6], WaveError> {
    if samples.len() != QUADRATURE_SAMPLES {
        return Err(WaveError::InvalidMesh(
            "a vector donor element has the wrong quadrature layout",
        ));
    }
    // A^T w=p(target), where rows of A evaluate the quadratic monomials at
    // the six old samples.
    let mut matrix = [[0.0; 6]; 6];
    for (sample, row) in samples.iter().zip(0..6) {
        let values = monomials(sample.barycentric);
        for column in 0..6 {
            matrix[column][row] = values[column];
        }
    }
    solve_six(matrix, target)
}

/// The solutions of `matrix` against the six unit vectors, row `index` the
/// one against unit vector `index`: [`solve_six`]'s six solves, bit for bit,
/// with the matrix eliminated once for all of them.
fn inverse_six(mut matrix: [[f64; 6]; 6]) -> Result<[[f64; 6]; 6], WaveError> {
    // Column `index` of `right` is unit vector `index`, as the rows move.
    let mut right: [[f64; 6]; 6] =
        std::array::from_fn(|row| std::array::from_fn(|index| f64::from(row == index)));
    for pivot in 0..6 {
        let best = (pivot..6)
            .max_by(|left, right_row| {
                matrix[*left][pivot]
                    .abs()
                    .total_cmp(&matrix[*right_row][pivot].abs())
            })
            .ok_or(WaveError::InvalidMesh(
                "the vector reconstruction is singular",
            ))?;
        if matrix[best][pivot].abs() <= 1.0e-14 {
            return Err(WaveError::InvalidMesh(
                "the vector reconstruction is singular",
            ));
        }
        matrix.swap(pivot, best);
        right.swap(pivot, best);
        let pivot_values = matrix[pivot];
        let pivot_right = right[pivot];
        for row in pivot + 1..6 {
            let factor = matrix[row][pivot] / matrix[pivot][pivot];
            for (column, value) in matrix[row].iter_mut().enumerate().skip(pivot) {
                *value -= factor * pivot_values[column];
            }
            for (value, pivot) in right[row].iter_mut().zip(pivot_right) {
                *value -= factor * pivot;
            }
        }
    }
    let mut inverse = [[0.0; 6]; 6];
    for (index, solution) in inverse.iter_mut().enumerate() {
        for row in (0..6).rev() {
            solution[row] = (right[row][index]
                - (row + 1..6)
                    .map(|column| matrix[row][column] * solution[column])
                    .sum::<f64>())
                / matrix[row][row];
        }
        if !solution.iter().all(|value| value.is_finite()) {
            return Err(WaveError::InvalidState);
        }
    }
    Ok(inverse)
}

fn solve_six(mut matrix: [[f64; 6]; 6], mut right: [f64; 6]) -> Result<[f64; 6], WaveError> {
    for pivot in 0..6 {
        let best = (pivot..6)
            .max_by(|left, right_row| {
                matrix[*left][pivot]
                    .abs()
                    .total_cmp(&matrix[*right_row][pivot].abs())
            })
            .ok_or(WaveError::InvalidMesh(
                "the vector reconstruction is singular",
            ))?;
        if matrix[best][pivot].abs() <= 1.0e-14 {
            return Err(WaveError::InvalidMesh(
                "the vector reconstruction is singular",
            ));
        }
        matrix.swap(pivot, best);
        right.swap(pivot, best);
        let pivot_values = matrix[pivot];
        for row in pivot + 1..6 {
            let factor = matrix[row][pivot] / matrix[pivot][pivot];
            for (column, value) in matrix[row].iter_mut().enumerate().skip(pivot) {
                *value -= factor * pivot_values[column];
            }
            right[row] -= factor * right[pivot];
        }
    }
    let mut solution = [0.0; 6];
    for row in (0..6).rev() {
        solution[row] = (right[row]
            - (row + 1..6)
                .map(|column| matrix[row][column] * solution[column])
                .sum::<f64>())
            / matrix[row][row];
    }
    if solution.iter().all(|value| value.is_finite()) {
        Ok(solution)
    } else {
        Err(WaveError::InvalidState)
    }
}

/// Gate O: what became of the integrated field `r = ∫u dt` across a handoff.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanonicalIntegratedFieldTransfer {
    /// The target's `r`, one value per target node, or empty when the target
    /// carries no restoring law.
    pub field: Vec<f64>,
    /// Uncovered target nodes seeded from their neighbours, as `Q` is: new
    /// support within two element rings of the old domain.
    pub extended_nodes: usize,
    /// Uncovered target nodes beyond that reach, which start at `r = 0`.
    pub exposed_nodes: usize,
    /// The source held an `r` and the target has no restoring law to keep it.
    pub discarded: bool,
    /// The target has a restoring law and the source had no `r` (a static or
    /// driven generation), so the target starts from `r = 0` everywhere.
    pub started_at_zero: bool,
}

/// Hands the integrated field to the next generation.
///
/// `r` is a nodal field, not an integrated quantity like `Q`, so it is
/// interpolated as the displayed field is, through the same quadratic map;
/// nothing about it is conserved. Its uniform part is physical for every
/// restoring law, so it is carried rather than rebuilt from `b`. A node the
/// source does not cover, where a moved boundary opened new ground, takes the
/// average of the same neighbouring nodes `Q`'s extension reads, so the
/// field runs on into it: starting it at `r = 0` put a mesh-thin strip on the
/// unstable top of φ⁴ at every drag and fed the scene the barrier's energy.
/// Only a node beyond that reach, an island the source never touched, starts
/// at `r = 0`, the vacuum of Klein-Gordon and sine-Gordon. The report says
/// when a target drops an `r` it has no law for, and when one starts from
/// zero because its source had none.
pub fn transfer_integrated_field(
    primary: &CanonicalPrimaryTransferMap,
    source_field: &[f64],
    target: &CanonicalTemporalWaveOperator,
) -> Result<CanonicalIntegratedFieldTransfer, WaveError> {
    let target_nodes = target.base().degrees_of_freedom();
    if primary.target_node_count() != target_nodes {
        return Err(WaveError::SizeMismatch {
            expected: target_nodes,
            actual: primary.target_node_count(),
        });
    }
    if !target.has_restoring() {
        return Ok(CanonicalIntegratedFieldTransfer {
            discarded: !source_field.is_empty(),
            ..CanonicalIntegratedFieldTransfer::default()
        });
    }
    if source_field.is_empty() {
        return Ok(CanonicalIntegratedFieldTransfer {
            field: vec![0.0; target_nodes],
            started_at_zero: true,
            ..CanonicalIntegratedFieldTransfer::default()
        });
    }
    let (field, extended_nodes, exposed_nodes) = integrated_field_values(primary, source_field)?;
    Ok(CanonicalIntegratedFieldTransfer {
        field,
        extended_nodes,
        exposed_nodes,
        ..CanonicalIntegratedFieldTransfer::default()
    })
}

/// Hands `b` to a generation that carries an integrated field.
///
/// With `ḃ = ηC u` and `ṙ = u`, the difference `D = b − ηC r` does not move
/// while `b` itself carries no loss; loss on the complementary row is the
/// only thing that changes it. The stiffness force reads `b` and the restoring
/// force reads `r`, so any `D` a handoff introduces is a stress the field then
/// settles against and can never shed: moving a boundary through a pinned φ⁴
/// wall left 60% of `b` in it, imprinted as a crack. So `D` crosses on the
/// vector map, as `b` used to, and the target's `b` is rebuilt about the
/// target's own `r`: `b = ηC r_target + V(b_source − ηC r_source)`. Where `D`
/// is zero, as in a medium with no complementary loss, the target is exactly
/// consistent; where complementary loss has parted `b` from `ηC r`, that part
/// is carried. `source_field` and `target_field` are each generation's `r`,
/// the target's already handed over (`transfer_integrated_field`).
pub fn transfer_oscillator_flux(
    vector: &CanonicalVectorTransferMap,
    source: &CanonicalWaveOperator,
    source_flux: &[Point2],
    source_field: &[f64],
    target: &CanonicalWaveOperator,
    target_field: &[f64],
) -> Result<(Vec<Point2>, CanonicalTransferReport), WaveError> {
    if source_flux.len() != source.complementary_degrees_of_freedom() {
        return Err(WaveError::SizeMismatch {
            expected: source.complementary_degrees_of_freedom(),
            actual: source_flux.len(),
        });
    }
    // By linearity, `V(b) + (ηC r_target − V(ηC r_source))`: a sample the
    // handoff leaves as it was has its correction exactly zero, so its `b`
    // is `V(b)` bit for bit, and an identity handoff stays a copy.
    let (mut flux, report) = vector.transfer(source_flux)?;
    let (carried, _) = vector.transfer(&source.compatible_flux(source_field)?)?;
    for ((value, potential), carried) in flux
        .iter_mut()
        .zip(target.compatible_flux(target_field)?)
        .zip(carried)
    {
        *value = *value + (potential - carried);
    }
    if flux.iter().any(|value| !value.finite()) {
        return Err(WaveError::InvalidState);
    }
    Ok((flux, report))
}

/// `r` on the target nodes: interpolated where the source covers them, the
/// plain average of the extension donors where it does not, and zero beyond
/// their reach; with the counts of the last two.
/// `r` on the primary map's own interpolation rows, which is how the device
/// carries it: an identity map copies it, and a target node no row covers
/// takes the average of `Q`'s extension donors, or zero beyond their reach.
fn integrated_field_values(
    primary: &CanonicalPrimaryTransferMap,
    source_field: &[f64],
) -> Result<(Vec<f64>, usize, usize), WaveError> {
    if source_field.len() != primary.source_support().len() {
        return Err(WaveError::SizeMismatch {
            expected: primary.source_support().len(),
            actual: source_field.len(),
        });
    }
    if source_field.iter().any(|value| !value.is_finite()) {
        return Err(WaveError::InvalidState);
    }
    let Some(samples) = primary.interpolation_samples() else {
        return Ok((source_field.to_vec(), 0, 0));
    };
    let mut field = vec![0.0; samples.len()];
    let (mut extended, mut exposed) = (0, 0);
    for (node, sample) in samples.iter().enumerate() {
        if let Some(sample) = sample {
            field[node] = sample
                .nodes
                .iter()
                .zip(sample.weights)
                .map(|(&index, weight)| source_field[index as usize] * weight)
                .sum();
            continue;
        }
        match primary.extension(node) {
            Some(donors) => {
                field[node] = donors
                    .iter()
                    .map(|donor| source_field[*donor as usize])
                    .sum::<f64>()
                    / donors.len() as f64;
                extended += 1;
            }
            None => exposed += 1,
        }
    }
    Ok((field, extended, exposed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scenes::*;
    use crate::{
        BACKGROUND_REGION, BoundaryEdge, BoundaryLabel, CanonicalAuxiliaryState, CanonicalForcing,
        CanonicalStepAccounting, CanonicalTemporalWaveState, CanonicalWaveOperator,
        CanonicalWaveState, CurveId, CurveSpanId, DrivenHandoff, MeshQuality, MeshTriangle,
        MeshVertex, MeshingOptions, OuterBoundaryCondition, OuterSide, QuadraticWaveOperator,
        TimeDriveValues, TimeSignal, TopologyScene, TopologyWaveModel,
    };

    fn mesh(revision: u64, points: &[[f64; 2]], triangles: &[[usize; 3]]) -> TriMesh {
        TriMesh {
            geometry_revision: 5,
            mesh_revision: revision,
            vertices: points
                .iter()
                .map(|point| MeshVertex {
                    point: Point2::new(point[0], point[1]),
                    boundary: None,
                    trace: None,
                })
                .collect(),
            triangles: triangles
                .iter()
                .map(|vertices| MeshTriangle {
                    vertices: *vertices,
                    region: BACKGROUND_REGION,
                })
                .collect(),
            boundary_edges: vec![],
            quality: MeshQuality {
                minimum_angle_degrees: 45.0,
                maximum_edge_length: 2.0_f64.sqrt(),
            },
            requested_sizes: vec![],
        }
    }

    fn compile(mesh: &TriMesh) -> (QuadraticWaveOperator, CanonicalWaveOperator) {
        let scene = TopologyScene::default();
        compile_with_scene(mesh, &scene)
    }

    fn compile_with_scene(
        mesh: &TriMesh,
        scene: &TopologyScene,
    ) -> (QuadraticWaveOperator, CanonicalWaveOperator) {
        let quadratic = hand_assembled(mesh, scene, OuterBoundaryCondition::Reflecting).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap();
        (quadratic, canonical)
    }

    fn weighted_nodal_error(
        flux: &[f64],
        operator: &CanonicalWaveOperator,
        expected: impl Fn(Point2) -> f64,
    ) -> f64 {
        let (error, scale) = flux
            .iter()
            .zip(operator.geometric_support())
            .zip(operator.node_points())
            .fold((0.0, 0.0), |(error, scale), ((flux, support), point)| {
                let actual = flux / support;
                let expected = expected(*point);
                (
                    error + support * (actual - expected).powi(2),
                    scale + support * expected.powi(2),
                )
            });
        (error / scale).sqrt()
    }

    /// The field's error against `expected` with each one's support-weighted
    /// mean taken off, relative to the expected fluctuation: a transfer that
    /// kept only the mean reads 1.
    fn fluctuation_error(
        flux: &[f64],
        operator: &CanonicalWaveOperator,
        expected: impl Fn(Point2) -> f64,
    ) -> f64 {
        let support = operator.geometric_support();
        let total = support.iter().sum::<f64>();
        let read_mean = flux.iter().sum::<f64>() / total;
        let expected_mean = support
            .iter()
            .zip(operator.node_points())
            .map(|(support, point)| support * expected(*point))
            .sum::<f64>()
            / total;
        let (error, scale) = flux.iter().zip(support).zip(operator.node_points()).fold(
            (0.0, 0.0),
            |(error, scale), ((flux, support), point)| {
                let read = flux / support - read_mean;
                let want = expected(*point) - expected_mean;
                (
                    error + support * (read - want).powi(2),
                    scale + support * want.powi(2),
                )
            },
        );
        (error / scale).sqrt()
    }

    fn weighted_vector_error(
        values: &[Point2],
        operator: &CanonicalWaveOperator,
        expected: impl Fn(Point2) -> Point2,
    ) -> f64 {
        let (error, scale) = values.iter().zip(operator.constitutive_samples()).fold(
            (0.0, 0.0),
            |(error, scale), (actual, sample)| {
                let expected = expected(sample.point);
                (
                    error
                        + sample.integration_weight * (*actual - expected).dot(*actual - expected),
                    scale + sample.integration_weight * expected.dot(expected),
                )
            },
        );
        (error / scale).sqrt()
    }

    fn compile_with_boundary(
        mesh: &TriMesh,
        boundary: OuterBoundaryCondition,
    ) -> (QuadraticWaveOperator, CanonicalWaveOperator) {
        let scene = TopologyScene::default();
        let quadratic = hand_assembled(mesh, &scene, boundary).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        (quadratic, canonical)
    }

    fn bounded_square(revision: u64) -> TriMesh {
        let mut mesh = mesh(
            revision,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        mesh.boundary_edges = [
            ([0, 1], OuterSide::Bottom),
            ([1, 2], OuterSide::Right),
            ([2, 3], OuterSide::Top),
            ([3, 0], OuterSide::Left),
        ]
        .map(|(vertices, side)| BoundaryEdge {
            vertices,
            label: BoundaryLabel::Outer(side),
            parameters: [0.0, 1.0],
        })
        .to_vec();
        mesh
    }

    #[test]
    fn unchanged_scalar_and_vector_samples_copy_bit_exactly() {
        let mesh = mesh(
            1,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let (quadratic, canonical) = compile(&mesh);
        let nodal = QuadraticTransferMap::identity_on_mesh(&mesh, &quadratic, &quadratic).unwrap();
        let primary = CanonicalPrimaryTransferMap::prepare(&nodal, &canonical, &canonical).unwrap();
        assert!(primary.is_identity());
        assert!(primary.samples.is_empty());
        let q = (0..canonical.degrees_of_freedom())
            .map(|index| (index as f64 + 0.25).sin())
            .collect::<Vec<_>>();
        let totals = vec![Some(q.iter().sum())];
        let (copied, report) = primary
            .transfer(&q, &totals, &vec![false; q.len()])
            .unwrap();
        assert_eq!(copied, q);
        assert_eq!(report.maximum_correction_ratio, 0.0);

        let vector =
            CanonicalVectorTransferMap::prepare(&mesh, &canonical, &mesh, &canonical).unwrap();
        assert!(vector.is_identity());
        assert!(vector.ranges.is_empty() && vector.blocks.is_empty());
        let b = canonical
            .constitutive_samples()
            .iter()
            .map(|sample| Point2::new(sample.point.x.exp(), sample.point.y.sin()))
            .collect::<Vec<_>>();
        let (copied, report) = vector.transfer(&b).unwrap();
        assert_eq!(copied, b);
        assert_eq!(report.exposed_values, 0);

        let mut republished = mesh.clone();
        republished.geometry_revision += 1;
        republished.mesh_revision += 1;
        let (_, republished_canonical) = compile(&republished);
        let vector = CanonicalVectorTransferMap::prepare(
            &mesh,
            &canonical,
            &republished,
            &republished_canonical,
        )
        .unwrap();
        assert!(vector.is_identity());
        assert!(vector.ranges.is_empty() && vector.blocks.is_empty());
        assert_eq!(
            vector.exact_samples(),
            canonical.complementary_degrees_of_freedom(),
            "transaction revisions do not make an unchanged discretization non-identity",
        );

        let mut moved = mesh.clone();
        moved.mesh_revision = 3;
        moved.vertices[2].point = Point2::new(0.9, 0.9);
        let (_, moved_canonical) = compile(&moved);
        let vector =
            CanonicalVectorTransferMap::prepare(&mesh, &canonical, &moved, &moved_canonical)
                .unwrap();
        assert!(!vector.is_identity());
        assert_eq!(
            vector.exact_samples(),
            0,
            "equal connectivity is not an identity transfer after coordinates move",
        );
    }

    #[test]
    fn quadratic_vector_reconstruction_is_exact_across_refinement() {
        let coarse = mesh(
            1,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let fine = mesh(
            2,
            &[
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],
                [0.0, 0.5],
                [0.5, 0.5],
                [1.0, 0.5],
                [0.0, 1.0],
                [0.5, 1.0],
                [1.0, 1.0],
            ],
            &[
                [0, 1, 4],
                [0, 4, 3],
                [1, 2, 5],
                [1, 5, 4],
                [3, 4, 7],
                [3, 7, 6],
                [4, 5, 8],
                [4, 8, 7],
            ],
        );
        let (_, source) = compile(&coarse);
        let (_, target) = compile(&fine);
        let polynomial = |point: Point2| {
            Point2::new(
                0.2 + point.x - 0.4 * point.y + 0.7 * point.x * point.y,
                -0.3 + 0.2 * point.x * point.x + 0.5 * point.y * point.y,
            )
        };
        let old = source
            .constitutive_samples()
            .iter()
            .map(|sample| polynomial(sample.point))
            .collect::<Vec<_>>();
        let map = CanonicalVectorTransferMap::prepare(&coarse, &source, &fine, &target).unwrap();
        let mut job = CanonicalVectorTransferJob::new(
            Arc::new(coarse.clone()),
            Arc::new(source.clone()),
            Arc::new(fine.clone()),
            Arc::new(target.clone()),
        );
        let mut slices = 0;
        let prepared = loop {
            slices += 1;
            if let Some(result) = job.advance(3) {
                break result.unwrap();
            }
        };
        assert!(slices > 1);
        assert_eq!(prepared, map);
        let (new, report) = map.transfer(&old).unwrap();
        assert_eq!(report.exposed_values, 0);
        let error = new
            .iter()
            .zip(target.constitutive_samples())
            .map(|(actual, sample)| (*actual - polynomial(sample.point)).norm())
            .fold(0.0, f64::max);
        assert!(error < 2.0e-13, "quadratic transfer error {error:e}");
    }

    #[test]
    fn reused_operator_complementary_identity_finishes_in_one_work_unit() {
        let mesh = Arc::new(mesh(
            1,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        ));
        let (_, operator) = compile(&mesh);
        let operator = Arc::new(operator);
        let mut job =
            CanonicalVectorTransferJob::new(mesh.clone(), operator.clone(), mesh, operator);

        let map = job.advance(1).unwrap().unwrap();
        assert!(map.is_identity());
        assert_eq!(job.phase(), "Finished");
    }

    #[test]
    fn support_aware_q_transfer_conserves_totals_through_repeated_mesh_cycles() {
        let coarse = mesh(
            1,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let fine = mesh(
            2,
            &[
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],
                [0.0, 0.5],
                [0.5, 0.5],
                [1.0, 0.5],
                [0.0, 1.0],
                [0.5, 1.0],
                [1.0, 1.0],
            ],
            &[
                [0, 1, 4],
                [0, 4, 3],
                [1, 2, 5],
                [1, 5, 4],
                [3, 4, 7],
                [3, 7, 6],
                [4, 5, 8],
                [4, 8, 7],
            ],
        );
        let (coarse_quadratic, coarse_operator) = compile(&coarse);
        let (fine_quadratic, fine_operator) = compile(&fine);
        let to_fine =
            QuadraticTransferMap::build(&coarse, &coarse_quadratic, &fine, &fine_quadratic)
                .unwrap();
        let to_coarse =
            QuadraticTransferMap::build(&fine, &fine_quadratic, &coarse, &coarse_quadratic)
                .unwrap();
        let to_fine =
            CanonicalPrimaryTransferMap::prepare(&to_fine, &coarse_operator, &fine_operator)
                .unwrap();
        let to_coarse =
            CanonicalPrimaryTransferMap::prepare(&to_coarse, &fine_operator, &coarse_operator)
                .unwrap();
        let initial = coarse_operator
            .node_points()
            .iter()
            .zip(coarse_operator.geometric_support())
            .map(|(point, support)| support * (1.0 + 0.1 * point.x - 0.08 * point.y))
            .collect::<Vec<_>>();
        let expected_total = initial.iter().sum::<f64>();
        let mut coarse_q = initial.clone();
        for _ in 0..12 {
            let (fine_q, fine_report) = to_fine
                .transfer(
                    &coarse_q,
                    &[Some(expected_total)],
                    &vec![false; fine_operator.degrees_of_freedom()],
                )
                .unwrap();
            assert!(fine_report.maximum_correction_ratio <= CORRECTION_LIMIT);
            let (next, coarse_report) = to_coarse
                .transfer(
                    &fine_q,
                    &[Some(expected_total)],
                    &vec![false; coarse_operator.degrees_of_freedom()],
                )
                .unwrap();
            assert!(coarse_report.maximum_correction_ratio <= CORRECTION_LIMIT);
            coarse_q = next;
        }
        let error = coarse_q
            .iter()
            .zip(&initial)
            .map(|(actual, expected)| (actual - expected).powi(2))
            .sum::<f64>()
            .sqrt()
            / initial
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
        // Nested meshes and a linear field, which the transfer and both
        // supports reproduce exactly: roundoff, where 5% let a flat Q, at
        // 0.036, through (VER-56 of the 2026-10-20 review).
        assert!(error < 1.0e-12, "repeated scalar transfer error {error:e}");
        assert!((coarse_q.iter().sum::<f64>() - expected_total).abs() < 1.0e-11);
    }

    #[test]
    fn connected_new_support_gets_bounded_constant_extension_but_new_island_stays_zero() {
        let source_mesh = mesh(1, &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], &[[0, 1, 2]]);
        let target_mesh = mesh(
            2,
            &[
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [3.0, 0.0],
                [4.0, 0.0],
                [3.0, 1.0],
            ],
            &[[0, 1, 2], [1, 3, 2], [4, 5, 6]],
        );
        let (source_quadratic, source) = compile(&source_mesh);
        let (target_quadratic, target) = compile(&target_mesh);
        let interpolation = QuadraticTransferMap::build(
            &source_mesh,
            &source_quadratic,
            &target_mesh,
            &target_quadratic,
        )
        .unwrap();
        let transfer = CanonicalPrimaryTransferMap::prepare_with_meshes(
            &interpolation,
            &source_mesh,
            &source,
            &target_mesh,
            &target,
        )
        .unwrap();
        let source_q = source
            .geometric_support()
            .iter()
            .map(|support| 2.0 * support)
            .collect::<Vec<_>>();
        let (target_q, report) = transfer
            .transfer(
                &source_q,
                &[None, None],
                &vec![false; target.degrees_of_freedom()],
            )
            .unwrap();
        assert!(report.extended_values > 0);
        assert!(report.exposed_values > 0);
        for (element, nodes) in target.element_nodes().iter().enumerate() {
            for node in nodes {
                let density = target_q[*node as usize] / target.geometric_support()[*node as usize];
                if element < 2 {
                    assert!((density - 2.0).abs() < 2.0e-13);
                } else {
                    assert_eq!(density, 0.0);
                }
            }
        }

        // The integrated field runs on into the connected new support from
        // the same neighbours, and only the island starts at zero.
        let source_r = vec![0.7; source.degrees_of_freedom()];
        let (target_r, extended, exposed) = integrated_field_values(&transfer, &source_r).unwrap();
        assert!(
            extended > 0 && exposed > 0,
            "{extended} extended, {exposed} exposed"
        );
        for (element, nodes) in target.element_nodes().iter().enumerate() {
            for node in nodes {
                let value = target_r[*node as usize];
                if element < 2 {
                    assert!((value - 0.7).abs() < 1.0e-13, "{value}");
                } else {
                    assert_eq!(value, 0.0);
                }
            }
        }

        let vector =
            CanonicalVectorTransferMap::prepare(&source_mesh, &source, &target_mesh, &target)
                .unwrap();
        let source_b = vec![Point2::new(0.4, -0.2); source.complementary_degrees_of_freedom()];
        let (target_b, vector_report) = vector.transfer(&source_b).unwrap();
        assert!(vector_report.extended_values > 0);
        assert!(vector_report.exposed_values > 0);
        for (element, samples) in target_b.chunks_exact(QUADRATURE_SAMPLES).enumerate() {
            if element < 2 {
                assert!(
                    samples
                        .iter()
                        .all(|value| (*value - Point2::new(0.4, -0.2)).norm() < 2.0e-13)
                );
            } else {
                assert!(samples.iter().all(|value| *value == Point2::default()));
            }
        }
    }

    /// `b − ηC r` crosses a handoff unchanged: a source consistent with its
    /// `r` hands over a target consistent with its own, however the meshes
    /// differ, and a source that complementary loss has parted from its `r`
    /// hands over exactly that part, carried on the vector map.
    #[test]
    fn the_oscillator_flux_carries_the_invariant_across_a_handoff() {
        let source_mesh = mesh(1, &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], &[[0, 1, 2]]);
        let target_mesh = mesh(
            2,
            &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            &[[0, 1, 2], [1, 3, 2]],
        );
        let (source_quadratic, source) = compile(&source_mesh);
        let (target_quadratic, target) = compile(&target_mesh);
        let interpolation = QuadraticTransferMap::build(
            &source_mesh,
            &source_quadratic,
            &target_mesh,
            &target_quadratic,
        )
        .unwrap();
        let primary = CanonicalPrimaryTransferMap::prepare_with_meshes(
            &interpolation,
            &source_mesh,
            &source,
            &target_mesh,
            &target,
        )
        .unwrap();
        let vector =
            CanonicalVectorTransferMap::prepare(&source_mesh, &source, &target_mesh, &target)
                .unwrap();
        let source_r = source
            .node_points()
            .iter()
            .map(|point| 0.8 + 1.3 * point.x - 0.6 * point.y * point.y)
            .collect::<Vec<_>>();
        let (target_r, _, _) = integrated_field_values(&primary, &source_r).unwrap();
        let invariant = |operator: &CanonicalWaveOperator, flux: &[Point2], field: &[f64]| {
            flux.iter()
                .zip(operator.compatible_flux(field).unwrap())
                .map(|(flux, potential)| *flux - potential)
                .collect::<Vec<_>>()
        };
        for parted in [Point2::default(), Point2::new(0.3, -0.1)] {
            let source_b = source
                .compatible_flux(&source_r)
                .unwrap()
                .into_iter()
                .map(|potential| potential + parted)
                .collect::<Vec<_>>();
            let (target_b, _) = transfer_oscillator_flux(
                &vector, &source, &source_b, &source_r, &target, &target_r,
            )
            .unwrap();
            let carried = vector
                .transfer(&invariant(&source, &source_b, &source_r))
                .unwrap()
                .0;
            for (got, want) in invariant(&target, &target_b, &target_r)
                .iter()
                .zip(&carried)
            {
                assert!((*got - *want).norm() < 1.0e-13, "{got:?} against {want:?}");
            }
        }
    }

    /// IV-11: a field with no smoothness at all, as the part of `b` that
    /// changes from sample to sample is, carried between two irregular
    /// meshes of the box with a hole and back twelve times. Each carry is a
    /// projection but for the slivers the two meshes' chords leave by the
    /// rim, so its energy, the samples' weighted squares, must never rise.
    /// It falls to 0.73 and then 0.86 of itself on the first round trip and
    /// by about 1% on the twelfth. With each new sample evaluated on the old
    /// element's quadratic, as before 2026-11-01, it rose 0.5% and then 8.5%
    /// on the first, and twelve took it to 3.4e5 times the start.
    #[test]
    fn a_rough_field_carried_back_and_forth_never_gains_energy() {
        let scene = initial();
        let mesh_at = |seed, edge| {
            meshed(
                &scene,
                seed,
                MeshingOptions {
                    target_edge_length: edge,
                    ..MeshingOptions::default()
                },
            )
            .unwrap()
        };
        let (coarse_mesh, fine_mesh) = (mesh_at(41, 0.28), mesh_at(42, 0.18));
        let (_, coarse) = compile_with_scene(&coarse_mesh, &scene);
        let (_, fine) = compile_with_scene(&fine_mesh, &scene);
        let to_fine =
            CanonicalVectorTransferMap::prepare(&coarse_mesh, &coarse, &fine_mesh, &fine).unwrap();
        let to_coarse =
            CanonicalVectorTransferMap::prepare(&fine_mesh, &fine, &coarse_mesh, &coarse).unwrap();
        let energy = |operator: &CanonicalWaveOperator, field: &[Point2]| {
            field
                .iter()
                .zip(operator.constitutive_samples())
                .map(|(value, sample)| sample.integration_weight * value.dot(*value))
                .sum::<f64>()
        };
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut rough = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        };
        let mut field = coarse
            .constitutive_samples()
            .iter()
            .map(|_| Point2::new(rough(), rough()))
            .collect::<Vec<_>>();
        let mut before = energy(&coarse, &field);
        for trip in 1..=12 {
            let carried = to_fine.transfer(&field).unwrap().0;
            let there = energy(&fine, &carried);
            field = to_coarse.transfer(&carried).unwrap().0;
            let back = energy(&coarse, &field);
            assert!(
                there <= before * (1.0 + 1.0e-12) && back <= there * (1.0 + 1.0e-12),
                "round trip {trip}: {before:e} carried to {there:e} and back to {back:e}"
            );
            before = back;
        }
    }

    #[test]
    fn irregular_production_meshes_meet_one_handoff_and_repeated_transfer_limits() {
        let scene = initial();
        let coarse_mesh = meshed(
            &scene,
            41,
            MeshingOptions {
                target_edge_length: 0.28,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let fine_mesh = meshed(
            &scene,
            42,
            MeshingOptions {
                target_edge_length: 0.18,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let (coarse_quadratic, coarse) = compile_with_scene(&coarse_mesh, &scene);
        let (fine_quadratic, fine) = compile_with_scene(&fine_mesh, &scene);
        let coarse_to_fine = QuadraticTransferMap::build(
            &coarse_mesh,
            &coarse_quadratic,
            &fine_mesh,
            &fine_quadratic,
        )
        .unwrap();
        let fine_to_coarse = QuadraticTransferMap::build(
            &fine_mesh,
            &fine_quadratic,
            &coarse_mesh,
            &coarse_quadratic,
        )
        .unwrap();
        let q_to_fine = CanonicalPrimaryTransferMap::prepare_with_meshes(
            &coarse_to_fine,
            &coarse_mesh,
            &coarse,
            &fine_mesh,
            &fine,
        )
        .unwrap();
        let q_to_coarse = CanonicalPrimaryTransferMap::prepare_with_meshes(
            &fine_to_coarse,
            &fine_mesh,
            &fine,
            &coarse_mesh,
            &coarse,
        )
        .unwrap();
        let b_to_fine =
            CanonicalVectorTransferMap::prepare(&coarse_mesh, &coarse, &fine_mesh, &fine).unwrap();
        let b_to_coarse =
            CanonicalVectorTransferMap::prepare(&fine_mesh, &fine, &coarse_mesh, &coarse).unwrap();
        let q_field = |point: Point2| 1.0 + 0.04 * (2.1 * point.x).sin() * (1.7 * point.y).cos();
        let b_field = |point: Point2| {
            Point2::new(
                0.3 + 0.05 * (1.9 * point.x + 0.3 * point.y).sin(),
                -0.2 + 0.04 * (0.4 * point.x - 1.6 * point.y).cos(),
            )
        };
        let initial_q = coarse
            .node_points()
            .iter()
            .zip(coarse.geometric_support())
            .map(|(point, support)| support * q_field(*point))
            .collect::<Vec<_>>();
        let initial_b = coarse
            .constitutive_samples()
            .iter()
            .map(|sample| b_field(sample.point))
            .collect::<Vec<_>>();
        let total = initial_q.iter().sum::<f64>();
        let (fine_q, _) = q_to_fine
            .transfer(
                &initial_q,
                &[Some(total)],
                &vec![false; fine.degrees_of_freedom()],
            )
            .unwrap();
        let (fine_b, _) = b_to_fine.transfer(&initial_b).unwrap();
        let q_error = weighted_nodal_error(&fine_q, &fine, q_field);
        let b_error = weighted_vector_error(&fine_b, &fine, b_field);
        assert!(q_error <= 0.03, "irregular Q handoff error {q_error:e}");
        // Q's fluctuation about its mean, 4% of it, which the whole field's
        // error hardly sees: a transfer that flattened Q to its mean read
        // 0.021 there, under both bounds (VER-10 of the 2026-10-20 review).
        let q_fluctuation = fluctuation_error(&fine_q, &fine, q_field);
        // 6.1e-4 here; a flattened Q reads 1.
        assert!(
            q_fluctuation <= 1.5e-3,
            "irregular Q handoff fluctuation error {q_fluctuation:e}"
        );
        assert!(b_error <= 0.03, "irregular b handoff error {b_error:e}");

        let mut coarse_q = initial_q.clone();
        let mut coarse_b = initial_b.clone();
        for _ in 0..12 {
            let (fine_q, _) = q_to_fine
                .transfer(
                    &coarse_q,
                    &[Some(total)],
                    &vec![false; fine.degrees_of_freedom()],
                )
                .unwrap();
            let (fine_b, _) = b_to_fine.transfer(&coarse_b).unwrap();
            coarse_q = q_to_coarse
                .transfer(
                    &fine_q,
                    &[Some(total)],
                    &vec![false; coarse.degrees_of_freedom()],
                )
                .unwrap()
                .0;
            coarse_b = b_to_coarse.transfer(&fine_b).unwrap().0;
        }
        let q_error = weighted_nodal_error(&coarse_q, &coarse, q_field);
        let b_error = weighted_vector_error(&coarse_b, &coarse, b_field);
        assert!(q_error <= 0.05, "repeated irregular Q error {q_error:e}");
        let q_fluctuation = fluctuation_error(&coarse_q, &coarse, q_field);
        // 8.6e-4 here after twelve cycles.
        assert!(
            q_fluctuation <= 2.0e-3,
            "repeated irregular Q fluctuation error {q_fluctuation:e}"
        );
        assert!(b_error <= 0.05, "repeated irregular b error {b_error:e}");

        // A stationary field carried to the fine mesh and back through the
        // maps a handoff uses stays force-free to the transfer's accuracy.
        // Through the identity map, as it was, the field was copied and
        // read against the projector's own refusal at 2e-10 (VER-17 of the
        // 2026-10-20 review); a smooth field, since the stationary part of a
        // rough one is itself rough on both meshes.
        let smooth = coarse
            .constitutive_samples()
            .iter()
            .map(|sample| b_field(sample.point))
            .collect::<Vec<_>>();
        let stationary = coarse.stationary_complementary_component(&smooth).unwrap();
        let leakage = |operator: &CanonicalWaveOperator, field: &[Point2]| {
            let force = operator.force(field).unwrap();
            force.iter().map(|value| value * value).sum::<f64>().sqrt()
                / field
                    .iter()
                    .map(|value| value.dot(*value))
                    .sum::<f64>()
                    .sqrt()
                    .max(1.0)
        };
        let carried = b_to_fine.transfer(&stationary).unwrap().0;
        let back = b_to_coarse.transfer(&carried).unwrap().0;
        let (there, again) = (leakage(&fine, &carried), leakage(&coarse, &back));
        // 4.7e-4 carried and 3.1e-4 back here; an element's samples
        // reconstructed by their mean, which the errors above let through,
        // leak 3.7e-3 and 5.2e-3.
        assert!(
            there <= 1.0e-3 && again <= 1.0e-3,
            "a stationary field carried leaks {there:e}, and {again:e} back"
        );
    }

    #[test]
    fn thin_gap_history_handles_split_reverse_new_and_deleted_energy() {
        let sample = |start: f64, end: f64, local: u8, stiffness: f64| ThinGapSample {
            key: ThinGapTraceKey::Topology {
                curve: CurveId(4),
                span: CurveSpanId(1),
                start_bits: start.to_bits(),
                end_bits: end.to_bits(),
                local,
            },
            left_node: local as u32,
            right_node: local as u32 + 10,
            stiffness,
        };
        let source = (0..3)
            .map(|local| sample(0.0, 1.0, local, 1.0))
            .collect::<Vec<_>>();
        let split = [(0.0, 0.5), (0.5, 1.0)]
            .into_iter()
            .flat_map(|(start, end)| (0..3).map(move |local| sample(start, end, local, 0.5)))
            .collect::<Vec<_>>();
        let memory = [0.0_f64, 0.5, 1.0]
            .into_iter()
            .zip(&source)
            .map(|(jump, sample)| CanonicalThinGapMemory {
                key: sample.key,
                jump,
            })
            .collect::<Vec<_>>();
        let map = CanonicalThinGapHistoryTransferMap::prepare(&source, &split).unwrap();
        let (transferred, report) = map.transfer(&memory).unwrap();
        let expected = [0.0, 0.25, 0.5, 0.5, 0.75, 1.0];
        assert!(
            transferred
                .iter()
                .zip(expected)
                .all(|(actual, expected)| (actual.jump - expected).abs() < 2.0e-15)
        );
        assert_eq!(report.new_samples, 0);
        assert_eq!(report.deleted_samples, 0);

        // A lengthened gap: the part past the old one's end is new, starts at
        // rest and is counted. Every target above lay inside a source
        // segment, so a new sample was never made (VER-58 of the 2026-10-20
        // review).
        let lengthened = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5)]
            .into_iter()
            .flat_map(|(start, end)| (0..3).map(move |local| sample(start, end, local, 0.5)))
            .collect::<Vec<_>>();
        let longer = CanonicalThinGapHistoryTransferMap::prepare(&source, &lengthened).unwrap();
        let (transferred, report) = longer.transfer(&memory).unwrap();
        assert_eq!(report.new_samples, 2);
        assert_eq!(
            transferred
                .iter()
                .map(|entry| entry.jump)
                .collect::<Vec<_>>(),
            vec![0.0, 0.25, 0.5, 0.5, 0.75, 1.0, 1.0, 0.0, 0.0]
        );

        let reversed = (0..3)
            .map(|local| sample(1.0, 0.0, local, 1.0))
            .collect::<Vec<_>>();
        let reverse_map = CanonicalThinGapHistoryTransferMap::prepare(&source, &reversed).unwrap();
        let (transferred, _) = reverse_map.transfer(&memory).unwrap();
        assert_eq!(
            transferred
                .iter()
                .map(|entry| entry.jump)
                .collect::<Vec<_>>(),
            vec![-1.0, -0.5, 0.0]
        );

        // A reconnected baffle tip can omit the coincident endpoint lump. The
        // remaining samples still provide a well-defined linear history map.
        let tip_source = source[1..].to_vec();
        let tip_memory = memory[1..].to_vec();
        let tip_target = vec![sample(0.5, 1.0, 1, 1.0)];
        let tip_map =
            CanonicalThinGapHistoryTransferMap::prepare(&tip_source, &tip_target).unwrap();
        let (tip_transferred, _) = tip_map.transfer(&tip_memory).unwrap();
        assert!((tip_transferred[0].jump - 0.75).abs() < 2.0e-15);

        let deleted = CanonicalThinGapHistoryTransferMap::prepare(&source, &[]).unwrap();
        let (_, report) = deleted.transfer(&memory).unwrap();
        assert_eq!(report.deleted_samples, 3);
        assert_eq!(report.edit_exchange, -report.source_energy);
    }

    #[test]
    fn outgoing_history_maps_physical_trace_and_accounts_creation_and_deletion() {
        let mesh = bounded_square(3);
        let (second_quadratic, second) =
            compile_with_boundary(&mesh, OuterBoundaryCondition::SecondOrderOutgoing);
        let (reflecting_quadratic, reflecting) =
            compile_with_boundary(&mesh, OuterBoundaryCondition::Reflecting);
        let identity =
            QuadraticTransferMap::identity_on_mesh(&mesh, &second_quadratic, &second_quadratic)
                .unwrap();
        let boundary = second.outgoing_boundary().unwrap();
        let normalized = (0..boundary.auxiliary_count())
            .map(|index| (0.31 * index as f64 + 0.4).sin())
            .collect::<Vec<_>>();
        let physical = boundary.physical_memory(&normalized).unwrap();
        let map =
            CanonicalOutgoingHistoryTransferMap::prepare(&identity, &second, &second).unwrap();
        let normalized_map = map.normalized_matrix(&second, &second).unwrap();
        assert!(normalized_map.identity);
        // Applied: compared as a clone of itself, the check could not fail
        // (VER-57 of the 2026-10-20 review).
        let mapped = normalized_map.apply(&normalized).unwrap();
        assert!(
            mapped
                .iter()
                .zip(&normalized)
                .all(|(actual, expected)| (actual - expected).abs() < 3.0e-12)
        );
        let (copied, report) = map.transfer(&second, &second, Some(&physical)).unwrap();
        assert_eq!(copied.unwrap(), physical);
        assert!(report.physical_residual_norm < 2.0e-10);
        assert!(report.edit_exchange.abs() < 2.0e-10 * report.source_energy.max(1.0));

        let mut changed_scene = TopologyScene::default();
        changed_scene.materials[0].mass_density = crate::ScalarField::constant(1.7);
        changed_scene.materials[0].stiffness = crate::ScalarField::constant(2.3);
        let changed_quadratic = hand_assembled(
            &mesh,
            &changed_scene,
            OuterBoundaryCondition::SecondOrderOutgoing,
        )
        .unwrap();
        let changed = CanonicalWaveOperator::compile(
            &mesh,
            &changed_quadratic,
            TopologyWaveModel::from_topology_scene(&changed_scene),
            2,
        )
        .unwrap();
        let changed_identity =
            QuadraticTransferMap::identity_on_mesh(&mesh, &second_quadratic, &changed_quadratic)
                .unwrap();
        let changed_map =
            CanonicalOutgoingHistoryTransferMap::prepare(&changed_identity, &second, &changed)
                .unwrap();
        let changed_normalized = changed_map.normalized_matrix(&second, &changed).unwrap();
        assert!(!changed_normalized.identity);
        assert_eq!(
            changed_normalized.values.len(),
            changed_normalized.source_count * changed_normalized.target_count
        );
        let mut normalized_job = CanonicalOutgoingNormalizedTransferJob::new(
            Arc::new(changed_map.clone()),
            Arc::new(second.clone()),
            Arc::new(changed.clone()),
        );
        let mut slices = 0;
        let prepared_normalized = loop {
            slices += 1;
            if let Some(result) = normalized_job.advance(7) {
                break result.unwrap();
            }
        };
        assert!(slices > 1);
        assert_eq!(prepared_normalized, changed_normalized);
        let (changed_physical, report) = changed_map
            .transfer(&second, &changed, Some(&physical))
            .unwrap();
        assert_eq!(changed_physical.unwrap(), physical);
        assert!(report.edit_exchange.is_finite());
        assert!(report.physical_residual_norm < 2.0e-10);

        let remove_identity =
            QuadraticTransferMap::identity_on_mesh(&mesh, &second_quadratic, &reflecting_quadratic)
                .unwrap();
        let remove =
            CanonicalOutgoingHistoryTransferMap::prepare(&remove_identity, &second, &reflecting)
                .unwrap();
        let (none, report) = remove
            .transfer(&second, &reflecting, Some(&physical))
            .unwrap();
        assert!(none.is_none());
        assert_eq!(report.edit_exchange, -report.source_energy);

        let create_identity =
            QuadraticTransferMap::identity_on_mesh(&mesh, &reflecting_quadratic, &second_quadratic)
                .unwrap();
        let create =
            CanonicalOutgoingHistoryTransferMap::prepare(&create_identity, &reflecting, &second)
                .unwrap();
        let (created, report) = create.transfer(&reflecting, &second, None).unwrap();
        assert!(
            created
                .unwrap()
                .pole_currents
                .iter()
                .flatten()
                .all(|value| *value == 0.0)
        );
        assert_eq!(report.target_energy, 0.0);
        assert!(report.new_samples > 0);
    }

    /// The donor index answers as a scan: the nearest same-region centroid
    /// within the limit that the filter accepts, the lowest-numbered of
    /// equals. The lattice puts many centroids at equal distances from its
    /// vertices, a region of one triangle has a single cell, and a region the
    /// source does not hold has no donor.
    #[test]
    fn the_donor_index_answers_as_the_filtered_whole_mesh_scan() {
        let n = 24;
        let mut points = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                points.push([x as f64 * 0.1, y as f64 * 0.1]);
            }
        }
        let vertex = |x: usize, y: usize| y * (n + 1) + x;
        let mut triangles = Vec::new();
        for y in 0..n {
            for x in 0..n {
                triangles.push([vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1)]);
                triangles.push([vertex(x, y), vertex(x + 1, y + 1), vertex(x, y + 1)]);
            }
        }
        let mut source = mesh(1, &points, &triangles);
        for (index, triangle) in source.triangles.iter_mut().enumerate() {
            let cell = index / 2;
            let (x, y) = (cell % n, cell / n);
            triangle.region = crate::RegionId(1 + ((x / 5 + 2 * (y / 7)) % 3) as u64);
        }
        source.triangles[301].region = crate::RegionId(4);
        let index = RegionCentroidIndex::new(&source).unwrap();
        // Every third column of centroids is out of sight, as behind a wall.
        let accept = |centroid: Point2| (centroid.x * 10.0).floor() as i64 % 3 != 0;
        let scan = |region: crate::RegionId, point: Point2, limit: f64, filtered: bool| {
            source
                .triangles
                .iter()
                .enumerate()
                .filter(|(_, triangle)| triangle.region == region)
                .filter(|(_, triangle)| {
                    let centroid = triangle_centroid(&source, triangle.vertices);
                    let offset = centroid - point;
                    offset.dot(offset) <= limit && (!filtered || accept(centroid))
                })
                .min_by(|(_, left), (_, right)| {
                    let left = triangle_centroid(&source, left.vertices) - point;
                    let right = triangle_centroid(&source, right.vertices) - point;
                    left.dot(left).total_cmp(&right.dot(right))
                })
                .map(|(element, _)| element)
        };
        let mut queries = points
            .iter()
            .map(|point| Point2::new(point[0], point[1]))
            .collect::<Vec<_>>();
        queries.extend(
            source
                .triangles
                .iter()
                .map(|triangle| triangle_centroid(&source, triangle.vertices)),
        );
        queries.extend([
            Point2::new(-3.0, 1.2),
            Point2::new(9.0, -4.0),
            Point2::new(1.2, 40.0),
        ]);
        let mut seed = 0x2545_f491_u64;
        for _ in 0..500 {
            let mut next = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 11) as f64 / (1_u64 << 53) as f64
            };
            queries.push(Point2::new(next() * 3.4 - 0.5, next() * 3.4 - 0.5));
        }
        for region in [1, 2, 3, 4, 9].map(crate::RegionId) {
            for point in &queries {
                for limit in [f64::INFINITY, 0.3 * 0.3, 0.12 * 0.12] {
                    for filtered in [false, true] {
                        assert_eq!(
                            index.nearest(region, *point, limit, |centroid| !filtered
                                || accept(centroid)),
                            scan(region, *point, limit, filtered),
                            "{region:?} at {point:?} within {limit}, filtered {filtered}"
                        );
                    }
                }
            }
        }
    }

    /// Run a node a slice, the primary job prepares the map the one call
    /// does, extension included.
    #[test]
    fn the_primary_job_prepares_the_one_call_map_across_slices() {
        let source_mesh = mesh(1, &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], &[[0, 1, 2]]);
        let target_mesh = mesh(
            2,
            &[
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [3.0, 0.0],
                [4.0, 0.0],
                [3.0, 1.0],
            ],
            &[[0, 1, 2], [1, 3, 2], [4, 5, 6]],
        );
        let (source_quadratic, source) = compile(&source_mesh);
        let (target_quadratic, target) = compile(&target_mesh);
        let interpolation = QuadraticTransferMap::build(
            &source_mesh,
            &source_quadratic,
            &target_mesh,
            &target_quadratic,
        )
        .unwrap();
        let map = CanonicalPrimaryTransferMap::prepare_with_meshes(
            &interpolation,
            &source_mesh,
            &source,
            &target_mesh,
            &target,
        )
        .unwrap();
        assert!((0..target.degrees_of_freedom()).any(|node| map.extension(node).is_some()));
        let mut job = CanonicalPrimaryTransferJob::new(
            Arc::new(interpolation),
            Arc::new(source_mesh),
            Arc::new(source),
            Arc::new(target_mesh),
            Arc::new(target),
        );
        let mut slices = 0;
        let prepared = loop {
            slices += 1;
            if let Some(result) = job.advance(1) {
                break result.unwrap();
            }
        };
        assert!(slices > 4);
        assert_eq!(job.phase(), "Finished");
        assert_eq!(prepared, map);
    }

    /// A handoff from free to zero-pinned sides on one mesh moves the
    /// second-order wall's memory onto a trace that ends before the corners:
    /// the map builds for the shorter trace, the corners' pole currents go
    /// nowhere, and what is carried is exactly the rest, no more than it was.
    /// The way back lengthens the trace again: the corners are new trace
    /// nodes, with no donor on the pinned trace, and start at rest, as a
    /// gap's new samples do; the rest takes back what the pinned trace held.
    #[test]
    fn outgoing_history_moves_onto_a_trace_that_pinned_sides_end() {
        let scene = TopologyScene::default();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.2,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let compile = |sides| {
            let quadratic = assembled_with(&mesh, &scene, sides).unwrap();
            let canonical = CanonicalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            (quadratic, canonical)
        };
        let mut sides = crate::OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting);
        sides.sides[OuterSide::Right.index()] = OuterBoundaryCondition::SecondOrderOutgoing;
        let (free_quadratic, free) = compile(sides);
        let zero = OuterBoundaryCondition::Dirichlet {
            signal: crate::TimeSignal::ZERO,
        };
        sides.sides[OuterSide::Top.index()] = zero;
        sides.sides[OuterSide::Bottom.index()] = zero;
        let (pinned_quadratic, pinned) = compile(sides);
        let free_boundary = free.outgoing_boundary().unwrap();
        let pinned_boundary = pinned.outgoing_boundary().unwrap();
        assert_eq!(
            pinned_boundary.trace_nodes().len() + 2,
            free_boundary.trace_nodes().len()
        );

        let onto_pinned =
            QuadraticTransferMap::identity_on_mesh(&mesh, &free_quadratic, &pinned_quadratic)
                .unwrap();
        let map =
            CanonicalOutgoingHistoryTransferMap::prepare(&onto_pinned, &free, &pinned).unwrap();
        let normalized = map.normalized_matrix(&free, &pinned).unwrap();
        assert!(!normalized.identity);
        assert_eq!(normalized.source_count, free_boundary.auxiliary_count());
        assert_eq!(normalized.target_count, pinned_boundary.auxiliary_count());
        let memory = (0..free_boundary.auxiliary_count())
            .map(|index| (0.31 * index as f64 + 0.4).sin())
            .collect::<Vec<_>>();
        let physical = free_boundary.physical_memory(&memory).unwrap();
        let (moved, report) = map.transfer(&free, &pinned, Some(&physical)).unwrap();
        let moved = moved.unwrap();
        assert!(
            moved
                .pole_currents
                .iter()
                .all(|pole| pole.len() == pinned_boundary.trace_nodes().len())
        );
        assert!(
            moved
                .pole_currents
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
        assert!(report.physical_residual_norm.is_finite());
        eprintln!(
            "onto pinned: {:.5} -> {:.5}, exchange {:.2e}, residual {:.2e}",
            report.source_energy,
            report.target_energy,
            report.edit_exchange,
            report.physical_residual_norm
        );
        assert!(report.target_energy >= 0.0);
        assert!(report.target_energy <= report.source_energy * (1.0 + 1.0e-9));

        let onto_free =
            QuadraticTransferMap::identity_on_mesh(&mesh, &pinned_quadratic, &free_quadratic)
                .unwrap();
        let back =
            CanonicalOutgoingHistoryTransferMap::prepare(&onto_free, &pinned, &free).unwrap();
        let (returned, report) = back.transfer(&pinned, &free, Some(&moved)).unwrap();
        let returned = returned.unwrap();
        assert_eq!(
            returned.pole_currents[0].len(),
            free_boundary.trace_nodes().len()
        );
        eprintln!(
            "back onto free: {:.5} -> {:.5}, exchange {:.2e}",
            report.source_energy, report.target_energy, report.edit_exchange
        );
        assert!(report.target_energy.is_finite());
        // The corners, the two trace nodes only the free sides have, start at
        // rest, and the rest of the trace takes back what the pinned one held,
        // each from its own node. The energy compared against the edit's own
        // definition could not fail (VER-18 of the 2026-10-20 review).
        let corners = free_boundary
            .trace_nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| !pinned_boundary.trace_nodes().contains(node))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        assert_eq!(corners.len(), 2);
        assert_eq!(report.new_samples, 2);
        for (back, there) in returned.pole_currents.iter().zip(&moved.pole_currents) {
            assert!(corners.iter().all(|corner| back[*corner] == 0.0));
            let rest = back
                .iter()
                .enumerate()
                .filter(|(index, _)| !corners.contains(index))
                .map(|(_, value)| *value)
                .collect::<Vec<_>>();
            assert_eq!(&rest, there);
        }
    }

    /// Meshes, assembles and compiles a scene at an edge sized for its domain.
    fn compile_at_edge(
        scene: &TopologyScene,
        edge: f64,
    ) -> (Meshed, QuadraticWaveOperator, CanonicalWaveOperator) {
        let mesh = meshed(
            scene,
            1,
            MeshingOptions {
                target_edge_length: edge,
                curve_tolerance: (edge * 0.02).min(5.0e-4),
                ..MeshingOptions::default()
            }
            .sized_for_area(scene.geometry.domain.width() * scene.geometry.domain.height()),
        )
        .unwrap();
        let quadratic = assembled_with(&mesh, scene, scene.outer_boundaries).unwrap();
        let canonical = CanonicalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap();
        (mesh, quadratic, canonical)
    }

    /// A smooth pole-current density, sampled at an operator's trace nodes.
    fn smooth_pole_currents(operator: &CanonicalWaveOperator) -> CanonicalOutgoingPhysicalMemory {
        let functions: [fn(Point2) -> f64; 3] = [
            |p| (2.0 * p.x).sin() + 0.3 * (1.3 * p.y).cos(),
            |p| 0.7 * (1.1 * p.y).cos() + 0.2 * p.x,
            |p| 0.4 * (p.x * p.y).sin() - 0.5,
        ];
        let boundary = operator.outgoing_boundary().unwrap();
        CanonicalOutgoingPhysicalMemory {
            pole_currents: std::array::from_fn(|pole| {
                boundary
                    .trace_nodes()
                    .iter()
                    .map(|node| functions[pole](operator.node_points()[*node as usize]))
                    .collect()
            }),
        }
    }

    /// The wall's pole currents are a density along the trace, so a remesh of
    /// the same geometry carries the memory at its energy: a smooth memory on
    /// the default scene's four walls, meshed at 0.07, keeps its energy to
    /// 7e-8 onto the traces of meshes at 0.06, 0.05 and 0.035, and the new
    /// basis represents all of it but 9e-8. Carried as the nodal
    /// values `V sqrt(d) x`, each of which holds the square root of its
    /// node's length, it gained 0.28, 0.44 and 0.98 and left 2e-2 to 3e-2
    /// outside the new basis. The same density sampled on either trace
    /// holds the same energy, and the device's normalized matrix composes
    /// the carry the reference makes.
    #[test]
    fn a_remesh_carries_the_walls_memory_at_its_energy() {
        let scene = TopologyScene::default();
        let (coarse_mesh, coarse_quadratic, coarse) = compile_at_edge(&scene, 0.07);
        let coarse_boundary = coarse.outgoing_boundary().unwrap();
        let (normalized, start) = coarse_boundary
            .project_physical_memory(&smooth_pole_currents(&coarse))
            .unwrap();
        let memory = coarse_boundary.physical_memory(&normalized).unwrap();
        for edge in [0.06, 0.05, 0.035] {
            let (fine_mesh, fine_quadratic, fine) = compile_at_edge(&scene, edge);
            let fine_boundary = fine.outgoing_boundary().unwrap();
            assert!(fine_boundary.trace_nodes().len() > coarse_boundary.trace_nodes().len());
            let sampled = fine_boundary
                .project_physical_memory(&smooth_pole_currents(&fine))
                .unwrap()
                .1;
            let interpolation = QuadraticTransferMap::build(
                &coarse_mesh,
                &coarse_quadratic,
                &fine_mesh,
                &fine_quadratic,
            )
            .unwrap();
            let map = CanonicalOutgoingHistoryTransferMap::prepare(&interpolation, &coarse, &fine)
                .unwrap();
            let (carried, report) = map.transfer(&coarse, &fine, Some(&memory)).unwrap();
            let (carried, projection) = fine_boundary
                .project_physical_memory(&carried.unwrap())
                .unwrap();
            let matrix = map.normalized_matrix(&coarse, &fine).unwrap();
            assert!(!matrix.identity);
            let applied = (0..matrix.target_count)
                .map(|row| {
                    (0..matrix.source_count)
                        .map(|column| {
                            matrix.values[row * matrix.source_count + column] * normalized[column]
                        })
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let norm =
                |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>().sqrt();
            let matrix_error = norm(
                &applied
                    .iter()
                    .zip(&carried)
                    .map(|(applied, carried)| applied - carried)
                    .collect::<Vec<_>>(),
            ) / norm(&carried);
            eprintln!(
                "0.07 onto {edge}: sampled {:.3e}, carried {:.3e}, residual {:.3e}, matrix {matrix_error:.3e}",
                sampled.projected_energy / start.projected_energy - 1.0,
                report.target_energy / report.source_energy - 1.0,
                projection.physical_residual_norm / projection.physical_norm,
            );
            assert!((sampled.projected_energy / start.projected_energy - 1.0).abs() < 1.0e-6);
            assert!((report.target_energy / report.source_energy - 1.0).abs() < 1.0e-6);
            assert!(projection.physical_residual_norm < 1.0e-6 * projection.physical_norm);
            assert!(matrix_error < 1.0e-13, "{matrix_error:e}");
        }
    }

    /// The projection's mass matrix inverted in one elimination is the six
    /// solves against the unit vectors to the bit: a mass matrix of a real
    /// element's overlap, a matrix every pivot of which swaps rows, and one
    /// whose last pivot is singular, refused as each solve refused it.
    #[test]
    fn the_inverse_in_one_elimination_is_the_six_solves_to_the_bit() {
        let square = mesh(
            1,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let (_, operator) = compile(&square);
        let basis = lagrange(element_samples(&operator, 0)).unwrap();
        let mut mass = [[0.0; 6]; 6];
        for (at, weight) in crate::wave_quadratic::stiffness_quadrature() {
            let here = evaluate(&basis, at);
            for row in 0..6 {
                for column in 0..6 {
                    mass[row][column] += 0.8 * weight * here[row] * here[column];
                }
            }
        }
        // Each column's largest entry lies one row further down.
        let swapping: [[f64; 6]; 6] = std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                let distance = (row + 6 - column) % 6;
                if distance == 1 {
                    4.0 + column as f64
                } else {
                    0.3 / (1.0 + (row * 6 + column) as f64)
                }
            })
        });
        for matrix in [mass, swapping] {
            let inverse = inverse_six(matrix).unwrap();
            for (index, row) in inverse.iter().enumerate() {
                let solved =
                    solve_six(matrix, std::array::from_fn(|at| f64::from(at == index))).unwrap();
                assert_eq!(
                    row.map(f64::to_bits),
                    solved.map(f64::to_bits),
                    "column {index}"
                );
            }
        }
        let mut singular = mass;
        singular[5] = singular[4];
        assert!(matches!(
            inverse_six(singular),
            Err(WaveError::InvalidMesh(_))
        ));
        assert!(matches!(
            solve_six(singular, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Err(WaveError::InvalidMesh(_))
        ));
    }

    /// The composition carries each source mode's row onto the target trace
    /// and projects each target mode's once, then sums tiles of mode pairs
    /// side by side. Each pair's sum runs over the trace in the order a pair
    /// at a time took it, so the matrix is that one's to the bit: a remesh of
    /// the default scene's walls from 0.07 onto 0.05, interpolated, and a
    /// density edit at 0.05, with mode counts that leave part tiles, in steps
    /// of the products budget and of a tile each.
    #[test]
    fn the_tiled_composition_is_the_pairwise_one_to_the_bit() {
        let scene = TopologyScene::default();
        let mut denser = scene.clone();
        denser.materials[0].mass_density = crate::ScalarField::constant(1.7);
        let coarse = compile_at_edge(&scene, 0.07);
        let fine = compile_at_edge(&scene, 0.05);
        let dense = compile_at_edge(&denser, 0.05);
        let mut part_tiles = false;
        for (name, source, target) in [("remesh", &coarse, &fine), ("edit", &fine, &dense)] {
            let interpolation =
                QuadraticTransferMap::build(&source.0, &source.1, &target.0, &target.1).unwrap();
            let map =
                CanonicalOutgoingHistoryTransferMap::prepare(&interpolation, &source.2, &target.2)
                    .unwrap();
            let pairwise = pairwise_normalized_values(&map, &source.2, &target.2);
            assert!(pairwise.iter().any(|value| *value != 0.0), "{name}");
            let modes = [&source.2, &target.2]
                .map(|operator| operator.outgoing_boundary().unwrap().modes().len());
            part_tiles |= modes.iter().any(|count| count % COMPOSED_TILE != 0);
            // In steps of the products budget, and of a tile each.
            let mut tile_steps = CanonicalOutgoingNormalizedTransferWork::new();
            tile_steps.products_per_step = 1;
            for (mut work, least_steps) in [
                (CanonicalOutgoingNormalizedTransferWork::new(), 1),
                (
                    tile_steps,
                    modes[0].div_ceil(COMPOSED_TILE) * modes[1].div_ceil(COMPOSED_TILE),
                ),
            ] {
                let mut tile_phases = 0;
                let composed = loop {
                    tile_phases += usize::from(matches!(
                        work.phase,
                        CanonicalOutgoingNormalizedTransferPhase::Tiles { .. }
                    ));
                    if let Some(composed) = work.step(&map, &source.2, &target.2).unwrap() {
                        break composed;
                    }
                };
                assert!(
                    tile_phases > least_steps,
                    "{name}: {tile_phases} steps of tiles"
                );
                assert!(!composed.identity, "{name}");
                assert_eq!(composed.values.len(), pairwise.len(), "{name}");
                let differing = composed
                    .values
                    .iter()
                    .zip(&pairwise)
                    .filter(|(composed, pairwise)| composed.to_bits() != pairwise.to_bits())
                    .count();
                assert_eq!(
                    differing, 0,
                    "{name}: {differing} values differ from the pairwise ones in their bits"
                );
            }
        }
        assert!(part_tiles, "every mode count a whole number of tiles");
    }

    /// An edit holds the flux the wall's memory puts through the trace and
    /// lets the new medium set the state, as the bulk's fluxes are held: a
    /// medium half again as heavy keeps the memory's energy, its wave speed
    /// and its impedance changing by reciprocal factors, and a medium twice
    /// as stiff halves it, as a held stress halves its strain energy there.
    #[test]
    fn an_edit_holds_the_flux_the_walls_memory_puts_through_it() {
        let base = TopologyScene::default();
        let (mesh, base_quadratic, source) = compile_at_edge(&base, 0.1);
        let boundary = source.outgoing_boundary().unwrap();
        let (normalized, _) = boundary
            .project_physical_memory(&smooth_pole_currents(&source))
            .unwrap();
        let memory = boundary.physical_memory(&normalized).unwrap();
        for (density, stiffness, expected) in [(1.5, 1.0, 1.0), (1.0, 2.0, 0.5)] {
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_density = crate::ScalarField::constant(density);
            scene.materials[0].stiffness = crate::ScalarField::constant(stiffness);
            let quadratic = assembled_with(&mesh, &scene, scene.outer_boundaries).unwrap();
            let target = CanonicalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let identity =
                QuadraticTransferMap::identity_on_mesh(&mesh, &base_quadratic, &quadratic).unwrap();
            let map =
                CanonicalOutgoingHistoryTransferMap::prepare(&identity, &source, &target).unwrap();
            let (carried, report) = map.transfer(&source, &target, Some(&memory)).unwrap();
            assert_eq!(carried.unwrap(), memory);
            let ratio = report.target_energy / report.source_energy;
            assert!(
                (ratio - expected).abs() < 1.0e-9,
                "density {density}, stiffness {stiffness}: {ratio}"
            );
            assert!(report.physical_residual_norm < 1.0e-12);
        }
    }

    /// The default scene with a thin gap across its middle, so a handoff has
    /// every kind of state to carry: the bulk, the gap's jumps and the
    /// walls' memory.
    fn gapped_scene() -> TopologyScene {
        let mut scene = TopologyScene::default();
        add_baffle(
            &mut scene,
            CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            thin_gap(120.0),
        );
        scene
    }

    /// A smooth field and flux on `operator`, run long enough for the gap and
    /// the walls to hold memory of their own.
    fn running_state(operator: &CanonicalWaveOperator) -> CanonicalWaveState {
        let primary = operator
            .node_points()
            .iter()
            .zip(operator.primary_mass())
            .map(|(point, mass)| mass * (1.4 * point.x - 0.9 * point.y).sin())
            .collect();
        let potential = operator
            .node_points()
            .iter()
            .map(|point| 0.6 * (0.8 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = operator.compatible_flux(&potential).unwrap();
        let mut state = CanonicalWaveState::new(
            operator,
            0.4 * operator.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap();
        for _ in 0..40 {
            state.step(operator).unwrap();
        }
        let CanonicalAuxiliaryState::Linear(auxiliaries) = state.auxiliaries() else {
            panic!("a gapped, walled generation carries auxiliaries");
        };
        assert!(auxiliaries.thin_gap_jump().iter().any(|jump| *jump != 0.0));
        assert!(auxiliaries.outgoing_z().iter().any(|z| *z != 0.0));
        state
    }

    /// The maps a handoff from one compiled generation to another carries its
    /// state through, prepared as the topology transaction prepares them.
    struct Handoff {
        primary: CanonicalPrimaryTransferMap,
        complementary: CanonicalVectorTransferMap,
        thin_gap: CanonicalThinGapHistoryTransferMap,
        outgoing: CanonicalOutgoingNormalizedTransfer,
    }

    impl Handoff {
        fn prepare(
            source: (&TriMesh, &QuadraticWaveOperator, &CanonicalWaveOperator),
            target: (&TriMesh, &QuadraticWaveOperator, &CanonicalWaveOperator),
        ) -> Self {
            let interpolation = if std::ptr::eq(source.0, target.0) {
                QuadraticTransferMap::identity_on_mesh(target.0, source.1, target.1).unwrap()
            } else {
                QuadraticTransferMap::build(source.0, source.1, target.0, target.1).unwrap()
            };
            Self {
                primary: CanonicalPrimaryTransferMap::prepare(&interpolation, source.2, target.2)
                    .unwrap(),
                complementary: CanonicalVectorTransferMap::prepare(
                    source.0, source.2, target.0, target.2,
                )
                .unwrap(),
                thin_gap: CanonicalThinGapHistoryTransferMap::prepare(
                    source.2.thin_gap_samples(),
                    target.2.thin_gap_samples(),
                )
                .unwrap(),
                outgoing: CanonicalOutgoingHistoryTransferMap::prepare(
                    &interpolation,
                    source.2,
                    target.2,
                )
                .unwrap()
                .normalized_matrix(source.2, target.2)
                .unwrap(),
            }
        }

        fn maps(&self) -> CanonicalHandoffMaps<'_> {
            CanonicalHandoffMaps {
                primary: &self.primary,
                complementary: &self.complementary,
                thin_gap: &self.thin_gap,
                outgoing: &self.outgoing,
            }
        }
    }

    fn component_totals(operator: &CanonicalWaveOperator, primary: &[f64]) -> Vec<f64> {
        let mut totals = vec![0.0; operator.component_count()];
        for (value, label) in primary.iter().zip(operator.component_labels()) {
            totals[*label as usize] += value;
        }
        totals
    }

    /// `scene`'s driven generation on `edge`, meshed and assembled as the
    /// topology runtime does it: on the scene with its temporal laws
    /// stripped, the driven operator compiled from the authored one.
    fn compile_driven_at_edge(
        scene: &TopologyScene,
        edge: f64,
    ) -> (Meshed, QuadraticWaveOperator, CanonicalTemporalWaveOperator) {
        let mut base = scene.clone();
        crate::canonical_temporal::strip_temporal_laws(&mut base.materials);
        let (mesh, quadratic, _) = compile_at_edge(&base, edge);
        let temporal = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap();
        (mesh, quadratic, temporal)
    }

    /// `gapped_scene` with everything a driven generation carries: its
    /// density pumped, its stiffness switching to one and a half times over
    /// a second and a half, and Klein-Gordon's restoring force.
    fn driven_scene() -> TopologyScene {
        let mut scene = gapped_scene();
        let material = &mut scene.materials[0];
        material.mass_law.drive = crate::TimeDrive::ParametricPump {
            depth: crate::ScalarField::constant(0.2),
            frequency_hz: crate::ScalarField::constant(1.3),
            phase_radians: crate::ScalarField::constant(0.4),
        };
        material.stiffness_law.alternate = Some(crate::ScalarField::constant(1.5));
        material.switch_ramp = 1.5;
        material.restoring = crate::RestoringLaw::KleinGordon {
            omega0: crate::ScalarField::constant(1.5),
        };
        scene
    }

    /// `running_state`'s field on a driven generation, run until the gap,
    /// the walls and `r` hold memory, with the Switch begun partway and
    /// still ramping, and the pump's carrier re-anchored early on as a
    /// frequency edit from 0.9 Hz leaves it, so its anchors are no longer
    /// the ones the scene authored.
    fn running_driven(operator: &CanonicalTemporalWaveOperator) -> CanonicalTemporalWaveState {
        let fixed = running_state(operator.base());
        let mut state = CanonicalTemporalWaveState::new(
            operator,
            fixed.time_step(),
            fixed.primary_flux().to_vec(),
            fixed.complementary_flux().to_vec(),
        )
        .unwrap();
        let material = operator.initial_runtime().records()[0].material();
        for step in 0..40 {
            if step == 10 {
                let now = state.time();
                state
                    .runtime_mut()
                    .preserve_carrier(
                        material,
                        crate::CanonicalMaterialDrive::MassCoefficient,
                        TimeDriveValues::ParametricPump {
                            depth: 0.2,
                            frequency_hz: 0.9,
                            phase_radians: 0.4,
                        },
                        now,
                    )
                    .unwrap();
            }
            if step == 25 {
                let now = state.time();
                state
                    .runtime_mut()
                    .begin_switch(material, true, now, 1.5)
                    .unwrap();
            }
            state.step(operator).unwrap();
        }
        assert!(state.thin_gap_jump().iter().any(|jump| *jump != 0.0));
        assert!(state.outgoing_pole_currents().iter().any(|z| *z != 0.0));
        assert!(state.integrated_field().iter().any(|r| *r != 0.0));
        state
    }

    /// The largest difference between two records, relative to the first's
    /// largest value.
    fn apart(left: &[f64], right: &[f64]) -> f64 {
        assert_eq!(left.len(), right.len());
        let scale = left.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
        left.iter()
            .zip(right)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale.max(f64::MIN_POSITIVE)
    }

    fn flattened(flux: &[Point2]) -> Vec<f64> {
        flux.iter().flat_map(|value| [value.x, value.y]).collect()
    }

    /// A driven state handed onto its own generation, mid-pump, mid-Switch,
    /// with `r`, the gap's jumps and the walls' memory, books nothing and
    /// runs on as the run it left, to the roundoff of re-anchoring its
    /// carrier at the handoff.
    #[test]
    fn a_driven_handoff_onto_its_own_generation_runs_on_as_the_run_it_left() {
        let scene = driven_scene();
        let (mesh, quadratic, operator) = compile_driven_at_edge(&scene, 0.15);
        let mut running = running_driven(&operator);
        let handoff = Handoff::prepare(
            (&mesh, &quadratic, operator.base()),
            (&mesh, &quadratic, operator.base()),
        );
        let energy = running.energy(&operator).unwrap();
        let DrivenHandoff {
            state: mut handed,
            accounting,
            integrated,
        } = running
            .handed_over(
                &operator,
                &operator,
                &CanonicalForcing::none(operator.base()),
                handoff.maps(),
                &vec![None; operator.base().component_count()],
                running.time_step(),
            )
            .unwrap();
        assert!(
            accounting.edit_exchange.abs() < 1.0e-12 * energy,
            "{accounting:?}"
        );
        assert_eq!(accounting.prescribed_exchange, 0.0);
        assert!(!integrated.discarded && !integrated.started_at_zero);
        assert_eq!(handed.time(), running.time());
        assert_eq!(
            handed.runtime().records()[0].switch(),
            running.runtime().records()[0].switch()
        );
        for _ in 0..30 {
            running.step(&operator).unwrap();
            handed.step(&operator).unwrap();
        }
        for (what, distance) in [
            ("Q", apart(running.primary_flux(), handed.primary_flux())),
            (
                "b",
                apart(
                    &flattened(running.complementary_flux()),
                    &flattened(handed.complementary_flux()),
                ),
            ),
            (
                "r",
                apart(running.integrated_field(), handed.integrated_field()),
            ),
            (
                "gap",
                apart(running.thin_gap_jump(), handed.thin_gap_jump()),
            ),
            (
                "wall",
                apart(
                    running.outgoing_pole_currents(),
                    handed.outgoing_pole_currents(),
                ),
            ),
        ] {
            assert!(distance < 1.0e-11, "{what}: {distance:e}");
        }
    }

    /// Across a remesh the driven handoff books what its carry changed the
    /// stored energy by, each side valued under its own runtime, keeps the
    /// pump's carrier where it had got to and the Switch where it was in its
    /// ramp.
    #[test]
    fn a_driven_remesh_books_its_carry_and_keeps_the_drives_where_they_were() {
        let scene = driven_scene();
        let coarse = compile_driven_at_edge(&scene, 0.15);
        let fine = compile_driven_at_edge(&scene, 0.1);
        let running = running_driven(&coarse.2);
        let handoff = Handoff::prepare(
            (&coarse.0, &coarse.1, coarse.2.base()),
            (&fine.0, &fine.1, fine.2.base()),
        );
        let desired = component_totals(coarse.2.base(), running.primary_flux())
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        let before = running.energy(&coarse.2).unwrap();
        let handoff = running
            .handed_over(
                &coarse.2,
                &fine.2,
                &CanonicalForcing::none(fine.2.base()),
                handoff.maps(),
                &desired,
                0.4 * fine.2.maximum_time_step(),
            )
            .unwrap();
        let after = handoff.state.energy(&fine.2).unwrap();
        assert!(
            (handoff.accounting.edit_exchange - (after - before)).abs() < 1.0e-12 * before,
            "{:?}",
            handoff.accounting
        );
        assert!(
            handoff.accounting.edit_exchange.abs() < 1.0e-2 * before,
            "{} of {before}",
            handoff.accounting.edit_exchange
        );
        for (total, desired) in component_totals(fine.2.base(), handoff.state.primary_flux())
            .into_iter()
            .zip(&desired)
        {
            let desired = desired.unwrap();
            assert!(
                (total - desired).abs() < 1.0e-12 * desired.abs(),
                "{total} {desired}"
            );
        }
        let (old, new) = (
            &running.runtime().records()[0],
            &handoff.state.runtime().records()[0],
        );
        assert_eq!(new.switch(), old.switch());
        let pump = scene.materials[0]
            .mass_law
            .drive
            .evaluate(&scene.materials[0].parameters)
            .unwrap();
        let time = running.time();
        let phase = |record: &crate::CanonicalMaterialRuntimeRecord, at: f64| {
            record
                .drive(crate::CanonicalMaterialDrive::MassCoefficient)
                .carrier_phase(pump, at)
                .unwrap()
        };
        for at in [time, time + 0.7] {
            assert!((phase(new, at) - phase(old, at)).abs() < 1.0e-12, "{at}");
        }
    }

    /// A fixed generation handed to a driven one starts its runtime as the
    /// target authored it and `r` from zero, and back again drops both: each
    /// says so, books its change of the stored energy, and on one mesh the
    /// round trip returns every field it carried.
    #[test]
    fn handoffs_between_fixed_and_driven_generations_start_or_drop_what_one_lacks() {
        let scene = driven_scene();
        let (mesh, quadratic, driven) = compile_driven_at_edge(&scene, 0.15);
        let fixed = driven.base();
        let state = running_state(fixed);
        let handoff = Handoff::prepare((&mesh, &quadratic, fixed), (&mesh, &quadratic, fixed));
        let totals = vec![None; fixed.component_count()];
        let before = state.energy(fixed).unwrap();
        let onward = CanonicalTemporalWaveState::handed_from_fixed(
            &state,
            fixed,
            &driven,
            &CanonicalForcing::none(fixed),
            handoff.maps(),
            &totals,
            state.time_step(),
        )
        .unwrap();
        assert!(onward.integrated.started_at_zero && !onward.integrated.discarded);
        assert!(onward.state.integrated_field().iter().all(|r| *r == 0.0));
        assert_eq!(onward.state.runtime(), &driven.initial_runtime());
        let carried = onward.state.energy(&driven).unwrap();
        assert!((onward.accounting.edit_exchange - (carried - before)).abs() < 1.0e-12 * before);

        let mut moved = onward.state.clone();
        for _ in 0..10 {
            moved.step(&driven).unwrap();
        }
        let driven_energy = moved.energy(&driven).unwrap();
        let (back, accounting, integrated) = CanonicalWaveState::handed_from_driven(
            &moved,
            &driven,
            fixed,
            &CanonicalForcing::none(fixed),
            handoff.maps(),
            &totals,
            moved.time_step(),
        )
        .unwrap();
        assert!(integrated.discarded && !integrated.started_at_zero);
        assert_eq!(back.time(), moved.time());
        let fixed_energy = back.energy(fixed).unwrap();
        assert!(
            (accounting.edit_exchange - (fixed_energy - driven_energy)).abs()
                < 1.0e-12 * driven_energy
        );
        assert_eq!(back.primary_flux(), moved.primary_flux());
        assert_eq!(back.complementary_flux(), moved.complementary_flux());

        let (returned, _, _) = CanonicalWaveState::handed_from_driven(
            &onward.state,
            &driven,
            fixed,
            &CanonicalForcing::none(fixed),
            handoff.maps(),
            &totals,
            state.time_step(),
        )
        .unwrap();
        assert_eq!(returned.primary_flux(), state.primary_flux());
        assert_eq!(returned.complementary_flux(), state.complementary_flux());
        assert_eq!(returned.auxiliaries(), state.auxiliaries());
    }

    /// Handed onto its own generation, a running state comes across bit for
    /// bit - field, flux, the gap's jumps and the walls' memory - with its
    /// clock, books no exchange, and runs on as the state it came from.
    #[test]
    fn a_handoff_onto_the_same_generation_carries_everything_and_books_nothing() {
        let (mesh, quadratic, operator) = compile_at_edge(&gapped_scene(), 0.15);
        let mut running = running_state(&operator);
        let handoff = Handoff::prepare(
            (&mesh, &quadratic, &operator),
            (&mesh, &quadratic, &operator),
        );
        let (mut handed, accounting) = running
            .handed_over(
                &operator,
                &operator,
                &CanonicalForcing::none(&operator),
                handoff.maps(),
                &vec![None; operator.component_count()],
                running.time_step(),
            )
            .unwrap();
        assert_eq!(accounting, CanonicalStepAccounting::default());
        assert_eq!(handed.time(), running.time());
        for _ in 0..5 {
            running.step(&operator).unwrap();
            handed.step(&operator).unwrap();
        }
        assert_eq!(handed.primary_flux(), running.primary_flux());
        assert_eq!(handed.complementary_flux(), running.complementary_flux());
        assert_eq!(handed.auxiliaries(), running.auxiliaries());
    }

    /// Across a remesh the handoff books what the carry changed the stored
    /// energy by, every part of it: the bulk's, the gap's - which the gap's
    /// own map reports - and the walls' memory's. Each component keeps the
    /// total it is handed, and the change is the transfer's error, not a
    /// share of the energy.
    #[test]
    fn a_remesh_books_what_its_carry_changed_the_energy_by() {
        let scene = gapped_scene();
        let (coarse_mesh, coarse_quadratic, coarse) = compile_at_edge(&scene, 0.15);
        let (fine_mesh, fine_quadratic, fine) = compile_at_edge(&scene, 0.1);
        assert_eq!(coarse.component_count(), fine.component_count());
        let running = running_state(&coarse);
        let handoff = Handoff::prepare(
            (&coarse_mesh, &coarse_quadratic, &coarse),
            (&fine_mesh, &fine_quadratic, &fine),
        );
        let desired = component_totals(&coarse, running.primary_flux())
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        let time_step = 0.4 * fine.maximum_time_step();
        let (handed, accounting) = running
            .handed_over(
                &coarse,
                &fine,
                &CanonicalForcing::none(&fine),
                handoff.maps(),
                &desired,
                time_step,
            )
            .unwrap();
        let parts = |operator: &CanonicalWaveOperator, state: &CanonicalWaveState| {
            let CanonicalAuxiliaryState::Linear(auxiliaries) = state.auxiliaries() else {
                panic!("a gapped, walled generation carries auxiliaries");
            };
            let auxiliary = auxiliaries
                .thin_gap_jump()
                .iter()
                .chain(auxiliaries.outgoing_z())
                .copied()
                .collect::<Vec<_>>();
            crate::canonical_energy_breakdown(
                operator,
                state.primary_flux(),
                state.complementary_flux(),
                &auxiliary,
            )
            .unwrap()
        };
        let (before, after) = (parts(&coarse, &running), parts(&fine, &handed));
        let (_, gap_report) = handoff
            .thin_gap
            .transfer(&running.thin_gap_memory(&coarse).unwrap())
            .unwrap();
        let bulk = after.primary + after.complementary - before.primary - before.complementary;
        let memory = after.outgoing - before.outgoing;
        eprintln!(
            "0.15 onto 0.1: edit {:.3e} of {:.3e}; bulk {bulk:.3e}, gap {:.3e}, memory {memory:.3e}",
            accounting.edit_exchange,
            before.total(),
            after.thin_gap - before.thin_gap,
        );
        assert_eq!(accounting.prescribed_exchange, 0.0);
        let scale = before.total();
        assert!(
            (accounting.edit_exchange - (after.total() - before.total())).abs() < 1e-13 * scale
        );
        assert!(
            (after.thin_gap - before.thin_gap - gap_report.edit_exchange).abs() < 1e-13 * scale
        );
        assert!(accounting.edit_exchange != 0.0);
        assert!(accounting.edit_exchange.abs() < 1e-2 * scale);
        for (total, desired) in component_totals(&fine, handed.primary_flux())
            .into_iter()
            .zip(&desired)
        {
            let desired = desired.unwrap();
            assert!((total - desired).abs() < 1e-12 * desired.abs().max(1.0));
        }
        assert_eq!(handed.time(), running.time());
        assert_eq!(handed.time_step(), time_step);
    }

    /// The new generation's prescribed nodes are held at their signals once
    /// the state has crossed, and what holding them exchanged is booked apart
    /// from the remesh's own change: the two lanes add to the energy's.
    #[test]
    fn a_handoff_books_its_prescribed_nodes_apart_from_the_edit() {
        let scene = gapped_scene();
        let (coarse_mesh, coarse_quadratic, coarse) = compile_at_edge(&scene, 0.15);
        let (fine_mesh, fine_quadratic, fine) = compile_at_edge(&scene, 0.1);
        let running = running_state(&coarse);
        let handoff = Handoff::prepare(
            (&coarse_mesh, &coarse_quadratic, &coarse),
            (&fine_mesh, &fine_quadratic, &fine),
        );
        let held = 0.17;
        let prescribed = fine
            .node_points()
            .iter()
            .map(|point| {
                (point.x < -0.999).then_some(TimeSignal::Harmonic {
                    offset: held,
                    amplitude: 0.0,
                    frequency_hz: 0.0,
                    phase_radians: 0.0,
                })
            })
            .collect::<Vec<_>>();
        assert!(prescribed.iter().any(Option::is_some));
        let forcing = CanonicalForcing::from_prescribed(&fine, prescribed).unwrap();
        let desired = vec![None; fine.component_count()];
        let time_step = 0.4 * fine.maximum_time_step();
        let (handed, accounting) = running
            .handed_over(
                &coarse,
                &fine,
                &forcing,
                handoff.maps(),
                &desired,
                time_step,
            )
            .unwrap();
        let (free, unforced) = running
            .handed_over(
                &coarse,
                &fine,
                &CanonicalForcing::none(&fine),
                handoff.maps(),
                &desired,
                time_step,
            )
            .unwrap();
        for (node, signal) in forcing.prescribed().iter().enumerate() {
            if signal.is_some() {
                assert_eq!(
                    handed.primary_flux()[node],
                    fine.primary_mass()[node] * held
                );
            }
        }
        let before = running.energy(&coarse).unwrap();
        let after = handed.energy(&fine).unwrap();
        let pinned = after - free.energy(&fine).unwrap();
        eprintln!(
            "held at {held}: prescribed {:.3e}, edit {:.3e}",
            accounting.prescribed_exchange, accounting.edit_exchange
        );
        assert!(accounting.prescribed_exchange.abs() > 1e-6 * before);
        assert!((accounting.prescribed_exchange - pinned).abs() < 1e-13 * before);
        assert!(
            (accounting.prescribed_exchange + accounting.edit_exchange - (after - before)).abs()
                < 1e-13 * before
        );
        assert!((accounting.edit_exchange - unforced.edit_exchange).abs() < 1e-13 * before);
    }
}
