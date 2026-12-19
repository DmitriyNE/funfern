use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, OnceLock};

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::WORLD_TOLERANCE;
use crate::{BACKGROUND_REGION, Point2, PredicateSign, RegionId, Sample, incircle, orient2d};
mod amr;
mod carve;
mod topology_plan;
pub use amr::*;
pub use carve::*;
pub use topology_plan::*;

pub(super) fn boundary_adjacency(label: BoundaryLabel) -> usize {
    match label {
        BoundaryLabel::Curve {
            separated: false, ..
        } => 2,
        BoundaryLabel::Curve {
            separated: true, ..
        }
        | BoundaryLabel::Outer(_) => 1,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OuterSide {
    Bottom,
    Right,
    Top,
    Left,
}

impl OuterSide {
    pub const ALL: [Self; 4] = [Self::Bottom, Self::Right, Self::Top, Self::Left];

    pub const fn index(self) -> usize {
        match self {
            Self::Bottom => 0,
            Self::Right => 1,
            Self::Top => 2,
            Self::Left => 3,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bottom => "Bottom",
            Self::Right => "Right",
            Self::Top => "Top",
            Self::Left => "Left",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryLabel {
    Outer(OuterSide),
    /// Boundary chain emitted by the unified topology compiler. Transmitting
    /// chains have one shared trace; separated chains have one label per side.
    Curve {
        curve: crate::CurveId,
        span: crate::CurveSpanId,
        side: CurveTraceSide,
        separated: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryPoint {
    pub label: BoundaryLabel,
    pub parameter: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    pub point: Point2,
    /// A boundary vertex can be shared by two outer-side labels at a corner;
    /// edge labels remain authoritative in that case.
    pub boundary: Option<BoundaryPoint>,
    /// Snapshot-local sector identity at an authored or derived junction.
    /// Interior samples on a span are identified by boundary label + parameter.
    pub trace: Option<crate::TraceVertexId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshTriangle {
    pub vertices: [usize; 3],
    pub region: RegionId,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryEdge {
    pub vertices: [usize; 2],
    pub label: BoundaryLabel,
    /// Continuous parameters along this oriented edge. The last obstacle edge
    /// ends at one period rather than wrapping its second value to zero.
    pub parameters: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshQuality {
    pub minimum_angle_degrees: f64,
    pub maximum_edge_length: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TriMesh {
    pub geometry_revision: u64,
    /// Identifies this particular discretization. Several meshes may represent
    /// the same accepted geometry revision after resolution changes or AMR.
    pub mesh_revision: u64,
    pub vertices: Vec<MeshVertex>,
    pub triangles: Vec<MeshTriangle>,
    pub boundary_edges: Vec<BoundaryEdge>,
    pub quality: MeshQuality,
    /// Per triangle, the edge length adaptation last asked for where it lies;
    /// empty until an adaptation has run. A repair refills the band it removes
    /// at these requested sizes rather than at the sizes it measures, so a
    /// sliver the refill itself produced never becomes a target.
    pub requested_sizes: Vec<Option<f64>>,
}

impl TriMesh {
    /// The edge length adaptation last requested for a triangle, if any.
    pub fn requested_size(&self, index: usize) -> Option<f64> {
        self.requested_sizes.get(index).copied().flatten()
    }

    pub fn triangle_quality(&self, index: usize) -> Option<MeshQuality> {
        let triangle = self.triangles.get(index)?;
        Some(triangle_quality_of(
            triangle.vertices.map(|vertex| self.vertices[vertex].point),
        ))
    }

    pub fn poor_triangles(&self, minimum_angle_degrees: f64) -> Vec<usize> {
        self.triangles
            .iter()
            .enumerate()
            .filter_map(|(index, _)| {
                (self.triangle_quality(index)?.minimum_angle_degrees < minimum_angle_degrees)
                    .then_some(index)
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshingOptions {
    pub curve_tolerance: f64,
    pub target_edge_length: f64,
    pub minimum_angle_degrees: f64,
    pub max_vertices: usize,
    pub max_triangles: usize,
    pub max_refinement_steps: usize,
}

impl MeshingOptions {
    /// The triangles this mesher makes over a domain of `area` at
    /// `target_edge_length`: 1.9 times the equilateral count
    /// `area / (√3/4 · h²)`, because it refines until no edge exceeds the
    /// target, which leaves the mean edge shorter. Measured 1.92 to 1.95 on
    /// the empty 2 × 2 domain at 0.08 to 0.03, and 1.90 on a scene with a
    /// curved hole at 0.04 to 0.02.
    pub fn expected_triangles(area: f64, target_edge_length: f64) -> f64 {
        1.9 * area / (3.0_f64.sqrt() / 4.0 * target_edge_length * target_edge_length)
    }

    /// These options with their caps sized for a domain of `area`: four
    /// times the triangles expected at the target edge, half that in
    /// vertices and insertions, and never below the defaults. The caps are
    /// there to stop runaway refinement. Fixed, they refused the finer end of
    /// the resolutions the application offers: a 2 × 2 domain could not mesh
    /// below an edge of about 0.034.
    pub fn sized_for_area(mut self, area: f64) -> Self {
        let triangles = 4.0 * Self::expected_triangles(area, self.target_edge_length);
        if !triangles.is_finite() {
            return self;
        }
        let defaults = Self::default();
        self.max_triangles = self
            .max_triangles
            .max(defaults.max_triangles)
            .max(triangles.ceil() as usize);
        let half = (triangles / 2.0).ceil() as usize;
        self.max_vertices = self.max_vertices.max(defaults.max_vertices).max(half);
        self.max_refinement_steps = self
            .max_refinement_steps
            .max(defaults.max_refinement_steps)
            .max(half);
        self
    }
}

impl Default for MeshingOptions {
    fn default() -> Self {
        Self {
            curve_tolerance: 5.0e-4,
            target_edge_length: 0.18,
            minimum_angle_degrees: 18.0,
            max_vertices: 12_000,
            max_triangles: 24_000,
            max_refinement_steps: 8_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MeshError {
    InvalidOptions,
    Capacity {
        vertices: usize,
        triangles: usize,
    },
    Topology(&'static str),
    /// Refinement used up its insertions with triangles still too large or
    /// too sharp: the quality it reached, the insertions spent, and the
    /// edge that was asked for.
    RefinementLimit {
        quality: MeshQuality,
        insertions: usize,
        target_edge_length: f64,
    },
    /// A repair's refill produced elements below the angle floor. The carve
    /// is refused rather than handing the solver a collapsed timestep, and
    /// the error names the defect so a fallback in the panel says what it is.
    DegenerateRepair {
        count: usize,
        worst_angle_degrees: f64,
        floor_degrees: f64,
        point: Point2,
    },
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidOptions => write!(f, "Invalid meshing options"),
            Self::Capacity {
                vertices,
                triangles,
            } => write!(
                f,
                "Mesh capacity reached at {vertices} vertices and {triangles} triangles"
            ),
            Self::Topology(reason) => write!(f, "Could not construct a constrained mesh: {reason}"),
            Self::RefinementLimit {
                quality,
                insertions,
                target_edge_length,
            } => write!(
                f,
                "Refinement stopped after {insertions} insertions with edges still up to \
                 {:.3} against the {target_edge_length:.3} asked for (smallest angle {:.1}°)",
                quality.maximum_edge_length, quality.minimum_angle_degrees
            ),
            Self::DegenerateRepair {
                count,
                worst_angle_degrees,
                floor_degrees,
                point,
            } => write!(
                f,
                "Mesh repair produced {count} degenerate elements, the worst with a \
                 {worst_angle_degrees:.4}° angle near ({:.3}, {:.3}) against a \
                 {floor_degrees:.1}° floor",
                point.x, point.y
            ),
        }
    }
}

impl std::error::Error for MeshError {}

#[derive(Clone)]
struct TriangulationDomain {
    region: RegionId,
    outer: Vec<usize>,
    holes: Vec<Vec<usize>>,
}

/// The triangles beside an edge, each with its vertex opposite the edge: one
/// or two but while a flip or a split replaces them.
type EdgeSides = SmallVec<[(usize, usize); 2]>;

/// The triangles around a vertex, in ascending order: what a `BTreeSet` gave,
/// for the half dozen a vertex has, inline.
#[derive(Clone, Debug, Default)]
struct IncidentTriangles(SmallVec<[usize; 8]>);

impl IncidentTriangles {
    fn insert(&mut self, triangle: usize) {
        if let Err(at) = self.0.binary_search(&triangle) {
            self.0.insert(at, triangle);
        }
    }

    fn remove(&mut self, triangle: &usize) {
        if let Ok(at) = self.0.binary_search(triangle) {
            self.0.remove(at);
        }
    }

    fn iter(&self) -> std::slice::Iter<'_, usize> {
        self.0.iter()
    }

    fn first(&self) -> Option<&usize> {
        self.0.first()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<'a> IntoIterator for &'a IncidentTriangles {
    type Item = &'a usize;
    type IntoIter = std::slice::Iter<'a, usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

struct MeshBuilder {
    vertices: Vec<MeshVertex>,
    triangles: Vec<MeshTriangle>,
    boundary_edges: Vec<BoundaryEdge>,
    boundary_keys: BTreeSet<(usize, usize)>,
    boundary_regions: Vec<(BoundaryLabel, BTreeSet<RegionId>)>,
    internal_samples: Vec<Vec<Sample>>,
    internal_chains: Vec<Vec<(usize, f64)>>,
    internal_trace_vertices: BTreeSet<usize>,
    constraint_target_regions: Vec<RegionId>,
    domains: Vec<TriangulationDomain>,
    /// The domains' outlines binned for [`MeshBuilder::region_at`]; dropped
    /// by [`MeshBuilder::push_domain`], [`MeshBuilder::replace_domains`] and
    /// every move of a vertex.
    region_index: OnceLock<RegionIndex>,
    options: MeshingOptions,
    /// Looked up by key alone: where the edges are walked, they are ordered
    /// first, so the mesh does not follow the hasher.
    adjacency: FxHashMap<(usize, usize), EdgeSides>,
    dirty_edges: VecDeque<(usize, usize)>,
    queued_edges: FxHashSet<(usize, usize)>,
    bad_triangles: BTreeSet<(u64, usize)>,
    scores: Vec<Option<u64>>,
    stats: MeshingStats,
    incident: Vec<IncidentTriangles>,
    repair_region: Option<Vec<bool>>,
    /// Triangles below this index were imported from an earlier mesh and are
    /// never flipped, split or refined; edges they share with new triangles
    /// behave as constraints. Used by carving, where the imported part of the
    /// mesh must come out exactly as it went in.
    frozen_triangles: usize,
    /// Vertices below this index came with the frozen triangles. A refinement
    /// candidate lies strictly inside a live triangle, so only vertices added
    /// since can coincide with it, and the duplicate scan starts here.
    frozen_vertices: usize,
    /// Local edge-length targets sampled from triangles that a repair removed,
    /// so a rebuilt band keeps the density it had.
    size_field: Option<Arc<carve::LocalSizeField>>,
    /// Vertex positions on a grid while an open constraint's points go in,
    /// between [`MeshBuilder::begin_constraint_points`] and
    /// [`MeshBuilder::end_constraint_points`]; nothing else moves or adds a
    /// vertex meanwhile, and the insertion keeps it current.
    vertex_grid: Option<VertexGrid>,
    /// A segment being recovered by flips that may still cross it.
    queued_flips: Option<QueuedFlips>,
}

/// The segment [`MeshBuilder::recover_by_queued_flips`] is recovering, the
/// crossing edges waiting their turn and the turns left.
struct QueuedFlips {
    segment: (usize, usize),
    waiting: VecDeque<(usize, usize)>,
    turns: usize,
}

/// Vertex indices binned by position on a uniform grid over the vertices'
/// extent. Positions outside it fall in the edge cells, so a query box
/// clamped the same way still finds them.
struct VertexGrid {
    minimum: Point2,
    cell: Point2,
    dimension: usize,
    cells: Vec<Vec<usize>>,
    /// The vertex count the cells were sized for, about one a cell.
    sized_for: usize,
}

impl VertexGrid {
    fn new(vertices: &[MeshVertex]) -> Self {
        let mut minimum = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut maximum = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for vertex in vertices {
            minimum.x = minimum.x.min(vertex.point.x);
            minimum.y = minimum.y.min(vertex.point.y);
            maximum.x = maximum.x.max(vertex.point.x);
            maximum.y = maximum.y.max(vertex.point.y);
        }
        let dimension = (vertices.len() as f64).sqrt().ceil().clamp(1.0, 1024.0) as usize;
        let width = |extent: f64| {
            if extent > 0.0 {
                extent / dimension as f64
            } else {
                1.0
            }
        };
        let mut grid = Self {
            minimum: if minimum.x.is_finite() {
                minimum
            } else {
                Point2::default()
            },
            cell: Point2::new(width(maximum.x - minimum.x), width(maximum.y - minimum.y)),
            dimension,
            cells: vec![Vec::new(); dimension * dimension],
            sized_for: vertices.len(),
        };
        for (index, vertex) in vertices.iter().enumerate() {
            grid.insert(index, vertex.point);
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

    fn insert(&mut self, vertex: usize, point: Point2) {
        let [x, y] = self.bin(point);
        self.cells[y * self.dimension + x].push(vertex);
    }

    fn moved(&mut self, vertex: usize, from: Point2, to: Point2) {
        self.remove(vertex, from);
        self.insert(vertex, to);
    }

    fn remove(&mut self, vertex: usize, point: Point2) {
        let [x, y] = self.bin(point);
        self.cells[y * self.dimension + x].retain(|candidate| *candidate != vertex);
    }

    /// Whether `count` vertices have outgrown the cells, twice what they were
    /// sized for; a rebuild then costs what the insertions since did.
    fn crowded(&self, count: usize) -> bool {
        count > 2 * self.sized_for
    }

    /// Every vertex binned in a cell the box of half-width `radius` around
    /// `point` touches, a superset of those within `radius`.
    fn near(&self, point: Point2, radius: f64) -> impl Iterator<Item = usize> + '_ {
        let [x0, y0] = self.bin(Point2::new(point.x - radius, point.y - radius));
        let [x1, y1] = self.bin(Point2::new(point.x + radius, point.y + radius));
        (y0..=y1).flat_map(move |y| {
            (x0..=x1).flat_map(move |x| self.cells[y * self.dimension + x].iter().copied())
        })
    }

    /// A vertex binned nearest `point`'s cell, searching square rings of
    /// cells outward; a start for a walk, not the nearest vertex.
    fn any_near(&self, point: Point2) -> Option<usize> {
        let [cx, cy] = self.bin(point);
        for ring in 0..self.dimension {
            let (x0, x1) = (cx.saturating_sub(ring), (cx + ring).min(self.dimension - 1));
            let (y0, y1) = (cy.saturating_sub(ring), (cy + ring).min(self.dimension - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if let Some(vertex) = self.cells[y * self.dimension + x].first() {
                        return Some(*vertex);
                    }
                }
            }
        }
        None
    }
}

/// Deterministic counters for profiling without introducing a clock dependency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshingStats {
    pub work_units: usize,
    pub quality_evaluations: usize,
    pub edge_tests: usize,
    pub edge_flips: usize,
    pub refinement_insertions: usize,
    /// Refinement points the walk from their element could not locate, so
    /// every live triangle was scanned for them.
    pub location_scans: usize,
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn on_segment(point: Point2, a: Point2, b: Point2) -> bool {
    orient2d(a, b, point) == PredicateSign::Zero
        && point.x >= a.x.min(b.x)
        && point.x <= a.x.max(b.x)
        && point.y >= a.y.min(b.y)
        && point.y <= a.y.max(b.y)
}

/// What a walk along a requested segment meets.
enum SegmentWalk {
    /// The vertex on the open segment nearest its start, at that fraction.
    Vertex(usize, f64),
    /// Every edge the segment properly crosses, in order from its start.
    Crossings(Vec<(usize, usize)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentRelation {
    Disjoint,
    Touching,
    ProperIntersection,
    Overlapping,
}

/// Exact-sign segment classification. Bounding comparisons are exact comparisons
/// of the supplied floating-point coordinates; no geometric epsilon is used.
pub fn segment_relation(a: Point2, b: Point2, c: Point2, d: Point2) -> SegmentRelation {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return SegmentRelation::Disjoint;
    }
    let ab_c = orient2d(a, b, c);
    let ab_d = orient2d(a, b, d);
    let cd_a = orient2d(c, d, a);
    let cd_b = orient2d(c, d, b);
    if ab_c == PredicateSign::Zero
        && ab_d == PredicateSign::Zero
        && cd_a == PredicateSign::Zero
        && cd_b == PredicateSign::Zero
    {
        let overlap_x = a.x.max(b.x).min(c.x.max(d.x)) - a.x.min(b.x).max(c.x.min(d.x));
        let overlap_y = a.y.max(b.y).min(c.y.max(d.y)) - a.y.min(b.y).max(c.y.min(d.y));
        let overlap = if (a.x - b.x).abs() >= (a.y - b.y).abs() {
            overlap_x
        } else {
            overlap_y
        };
        return if overlap > 0.0 {
            SegmentRelation::Overlapping
        } else if overlap == 0.0 {
            SegmentRelation::Touching
        } else {
            SegmentRelation::Disjoint
        };
    }
    if ab_c != PredicateSign::Zero
        && ab_d != PredicateSign::Zero
        && cd_a != PredicateSign::Zero
        && cd_b != PredicateSign::Zero
        && ab_c != ab_d
        && cd_a != cd_b
    {
        return SegmentRelation::ProperIntersection;
    }
    if (ab_c == PredicateSign::Zero && on_segment(c, a, b))
        || (ab_d == PredicateSign::Zero && on_segment(d, a, b))
        || (cd_a == PredicateSign::Zero && on_segment(a, c, d))
        || (cd_b == PredicateSign::Zero && on_segment(b, c, d))
    {
        SegmentRelation::Touching
    } else {
        SegmentRelation::Disjoint
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolygonLocation {
    Outside,
    Inside,
    Boundary,
}

pub fn locate_in_polygon(point: Point2, polygon: &[Point2]) -> PolygonLocation {
    let mut inside = false;
    for (a, b) in polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .take(polygon.len())
    {
        if edge_holds_or_crosses(point, *a, *b, &mut inside) {
            return PolygonLocation::Boundary;
        }
    }
    if inside {
        PolygonLocation::Inside
    } else {
        PolygonLocation::Outside
    }
}

/// One edge of [`locate_in_polygon`]'s walk: whether `point` lies on the
/// edge, and if not, `inside` flipped where the edge crosses the point's
/// height on its side. Either needs the point's height within the edge's,
/// `on_segment` the closed range and a crossing the half-open one.
#[inline]
fn edge_holds_or_crosses(point: Point2, a: Point2, b: Point2, inside: &mut bool) -> bool {
    if on_segment(point, a, b) {
        return true;
    }
    if (a.y > point.y) != (b.y > point.y) {
        let side = orient2d(a, b, point);
        if (b.y > a.y && side == PredicateSign::Positive)
            || (b.y < a.y && side == PredicateSign::Negative)
        {
            *inside = !*inside;
        }
    }
    false
}

/// The most height bins a [`BinnedPolygon`] takes.
const MAX_POLYGON_BINS: usize = 4_096;

/// A polygon's edges binned by height, for locating many points in it: an
/// edge sits in every bin its closed height range meets, and a point is
/// walked against the edges of its height's bin alone. A bin is a monotone
/// function of the height, so an edge left out has the point's height
/// outside its own, where [`edge_holds_or_crosses`] neither finds the point
/// on it nor flips anything: [`BinnedPolygon::locate`] answers exactly as
/// [`locate_in_polygon`] does. The mesher asks for a region at every
/// refinement and every finished triangle; binned rather than walking each
/// outline's every edge, the double slit's remesh to 88,000 nodes took 7 per
/// cent less time and the plasma mirror's 14 to 15 (2026-12-13).
struct BinnedPolygon {
    edges: Vec<[Point2; 2]>,
    low: f64,
    step: f64,
    starts: Vec<u32>,
    members: Vec<u32>,
}

impl BinnedPolygon {
    fn new(points: &[Point2]) -> Self {
        let edges = points
            .iter()
            .zip(points.iter().cycle().skip(1))
            .take(points.len())
            .map(|(a, b)| [*a, *b])
            .collect::<Vec<_>>();
        let low = points
            .iter()
            .fold(f64::INFINITY, |low, point| low.min(point.y));
        let high = points
            .iter()
            .fold(f64::NEG_INFINITY, |high, point| high.max(point.y));
        let bins = edges.len().clamp(1, MAX_POLYGON_BINS);
        let step = (high - low) / bins as f64;
        let mut polygon = Self {
            edges,
            low,
            // Without a height to divide, every edge falls in the first bin.
            step: if step > 0.0 && step.is_finite() {
                step
            } else {
                f64::INFINITY
            },
            starts: vec![0; bins + 1],
            members: vec![],
        };
        let ranges = polygon
            .edges
            .iter()
            .map(|[a, b]| (polygon.bin(a.y.min(b.y)), polygon.bin(a.y.max(b.y))))
            .collect::<Vec<_>>();
        for (first, last) in &ranges {
            for bin in *first..=*last {
                polygon.starts[bin + 1] += 1;
            }
        }
        for bin in 0..bins {
            polygon.starts[bin + 1] += polygon.starts[bin];
        }
        let mut filled = polygon.starts[..bins].to_vec();
        polygon.members = vec![0; polygon.starts[bins] as usize];
        for (edge, (first, last)) in ranges.into_iter().enumerate() {
            for next in &mut filled[first..=last] {
                polygon.members[*next as usize] = edge as u32;
                *next += 1;
            }
        }
        polygon
    }

    /// The bin of a height: monotone, those below the polygon in the first
    /// and those above it in the last.
    fn bin(&self, y: f64) -> usize {
        (((y - self.low) / self.step) as usize).min(self.starts.len() - 2)
    }

    fn locate(&self, point: Point2) -> PolygonLocation {
        let bin = self.bin(point.y);
        let mut inside = false;
        for edge in &self.members[self.starts[bin] as usize..self.starts[bin + 1] as usize] {
            let [a, b] = self.edges[*edge as usize];
            if edge_holds_or_crosses(point, a, b, &mut inside) {
                return PolygonLocation::Boundary;
            }
        }
        if inside {
            PolygonLocation::Inside
        } else {
            PolygonLocation::Outside
        }
    }
}

/// [`MeshBuilder::region_at`]'s domains with their outlines binned, built
/// from the vertices where they stand when first asked and dropped when one
/// moves or the domains change.
struct RegionIndex {
    domains: Vec<(RegionId, BinnedPolygon, Vec<BinnedPolygon>)>,
}

impl RegionIndex {
    fn new(builder: &MeshBuilder) -> Self {
        let polygon = |indices: &[usize]| {
            BinnedPolygon::new(
                &indices
                    .iter()
                    .map(|index| builder.point(*index))
                    .collect::<Vec<_>>(),
            )
        };
        Self {
            domains: builder
                .domains
                .iter()
                .map(|domain| {
                    (
                        domain.region,
                        polygon(&domain.outer),
                        domain.holes.iter().map(|hole| polygon(hole)).collect(),
                    )
                })
                .collect(),
        }
    }

    fn region_at(&self, point: Point2) -> Option<RegionId> {
        self.domains.iter().find_map(|(region, outer, holes)| {
            if outer.locate(point) == PolygonLocation::Outside {
                return None;
            }
            let inside_hole = holes
                .iter()
                .any(|hole| hole.locate(point) == PolygonLocation::Inside);
            (!inside_hole).then_some(*region)
        })
    }
}

#[inline]
fn point_in_triangle(point: Point2, triangle: [Point2; 3]) -> PolygonLocation {
    if point.x < triangle[0].x.min(triangle[1].x).min(triangle[2].x)
        || point.x > triangle[0].x.max(triangle[1].x).max(triangle[2].x)
        || point.y < triangle[0].y.min(triangle[1].y).min(triangle[2].y)
        || point.y > triangle[0].y.max(triangle[1].y).max(triangle[2].y)
    {
        return PolygonLocation::Outside;
    }
    let signs = triangle.map_with_index(|index, a| orient2d(a, triangle[(index + 1) % 3], point));
    if signs.contains(&PredicateSign::Negative) {
        PolygonLocation::Outside
    } else if signs.contains(&PredicateSign::Zero) {
        PolygonLocation::Boundary
    } else {
        PolygonLocation::Inside
    }
}

/// Whether a segment from `vertex` towards `target` leaves into the polygon
/// at a corner walked `previous → vertex → next` counterclockwise, the
/// interior on the left: the wedge from the next edge counterclockwise round
/// to the previous one, both edges excluded. Exact signs only.
fn wedge_holds(previous: Point2, vertex: Point2, next: Point2, target: Point2) -> bool {
    let beyond_next = orient2d(vertex, next, target) == PredicateSign::Positive;
    let before_previous = orient2d(vertex, previous, target) == PredicateSign::Negative;
    match orient2d(previous, vertex, next) {
        PredicateSign::Positive => beyond_next && before_previous,
        PredicateSign::Negative => beyond_next || before_previous,
        // Along one line the differences' signs are exact, and so are the
        // signs of these dot products.
        PredicateSign::Zero if (previous - vertex).dot(next - vertex) < 0.0 => beyond_next,
        // A slit's tip: the polygon is all round it but along the slit.
        PredicateSign::Zero => {
            orient2d(vertex, next, target) != PredicateSign::Zero
                || (target - vertex).dot(next - vertex) < 0.0
        }
    }
}

/// Where in `polygon` a bridge from the vertex at `found` to `target` is
/// spliced. A vertex that already carries a bridge is in the polygon once for
/// each wedge the bridges split it into, all at one point, so visibility
/// cannot tell the copies apart; spliced at a copy whose wedge the bridge
/// does not run into, the polygon crosses itself there and no ear passes.
/// `found` stays when its wedge holds the bridge, and when no copy's does, as
/// for a bridge along one of the vertex's edges.
fn bridge_copy(builder: &MeshBuilder, polygon: &[usize], found: usize, target: Point2) -> usize {
    let count = polygon.len();
    let vertex = polygon[found];
    (0..count)
        .map(|offset| (found + offset) % count)
        .filter(|&index| polygon[index] == vertex)
        .find(|&index| {
            wedge_holds(
                builder.point(polygon[(index + count - 1) % count]),
                builder.point(vertex),
                builder.point(polygon[(index + 1) % count]),
                target,
            )
        })
        .unwrap_or(found)
}

trait ArrayMapWithIndex<T, const N: usize> {
    fn map_with_index<U>(self, map: impl FnMut(usize, T) -> U) -> [U; N];
}

impl<T, const N: usize> ArrayMapWithIndex<T, N> for [T; N] {
    fn map_with_index<U>(self, mut map: impl FnMut(usize, T) -> U) -> [U; N] {
        let mut index = 0;
        self.map(|value| {
            let result = map(index, value);
            index += 1;
            result
        })
    }
}

impl MeshBuilder {
    fn new(options: MeshingOptions) -> Self {
        Self {
            vertices: vec![],
            triangles: vec![],
            boundary_edges: vec![],
            boundary_keys: BTreeSet::new(),
            boundary_regions: vec![],
            internal_samples: vec![],
            internal_chains: vec![],
            internal_trace_vertices: BTreeSet::new(),
            constraint_target_regions: vec![],
            domains: vec![],
            region_index: OnceLock::new(),
            options,
            adjacency: FxHashMap::default(),
            dirty_edges: VecDeque::new(),
            queued_edges: FxHashSet::default(),
            bad_triangles: BTreeSet::new(),
            scores: vec![],
            stats: MeshingStats::default(),
            incident: vec![],
            repair_region: None,
            frozen_triangles: 0,
            frozen_vertices: 0,
            size_field: None,
            vertex_grid: None,
            queued_flips: None,
        }
    }

    /// The edge length a triangle is refined towards: the global target, or a
    /// smaller local size where a repair removed finer triangles.
    fn local_target(&self, triangle: MeshTriangle) -> f64 {
        let target = self.options.target_edge_length;
        let Some(field) = &self.size_field else {
            return target;
        };
        let [a, b, c] = self.triangle_points(triangle);
        field
            .size_at((a + b + c) / 3.0)
            .map_or(target, |size| size.min(target))
    }

    /// The edge length a boundary chain is subdivided towards: the global
    /// target, or the finest local size a repair removed along the chord.
    fn chain_target(&self, points: [Point2; 2]) -> f64 {
        let target = self.options.target_edge_length;
        let Some(field) = &self.size_field else {
            return target;
        };
        // Both sides of a separated span must subdivide identically, so the
        // samples are taken along the chord in one canonical direction.
        let [a, b] = points;
        let (a, b) = if (a.x, a.y) <= (b.x, b.y) {
            (a, b)
        } else {
            (b, a)
        };
        [0.0, 0.25, 0.5, 0.75, 1.0]
            .into_iter()
            .filter_map(|fraction| field.size_at(a.lerp(b, fraction)))
            .fold(target, f64::min)
    }

    /// Whether an edge borders a frozen imported triangle.
    fn edge_touches_frozen(&self, edge: (usize, usize)) -> bool {
        self.frozen_triangles > 0
            && self.adjacency.get(&edge).is_some_and(|sides| {
                sides
                    .iter()
                    .any(|(triangle, _)| *triangle < self.frozen_triangles)
            })
    }

    fn queue_edge(&mut self, edge: (usize, usize)) {
        if self.queued_edges.insert(edge) {
            self.dirty_edges.push_back(edge);
        }
    }

    fn register_triangle(&mut self, index: usize) {
        let triangle = self.triangles[index];
        for vertex in triangle.vertices {
            self.incident[vertex].insert(index);
        }
        for opposite in 0..3 {
            let edge = edge_key(
                triangle.vertices[(opposite + 1) % 3],
                triangle.vertices[(opposite + 2) % 3],
            );
            self.adjacency
                .entry(edge)
                .or_default()
                .push((index, triangle.vertices[opposite]));
            self.queue_edge(edge);
        }
        let quality = self.triangle_quality(triangle);
        self.stats.quality_evaluations += 1;
        let touches_trace = triangle
            .vertices
            .iter()
            .any(|vertex| self.internal_trace_vertices.contains(vertex));
        let target = self.local_target(triangle);
        let long = quality.maximum_edge_length > target * 1.05;
        let narrow = !touches_trace
            && quality.minimum_angle_degrees + 1.0e-9 < self.options.minimum_angle_degrees;
        if long || narrow {
            // Nonnegative IEEE floats have the same ordering as their bit patterns.
            let score = (quality.maximum_edge_length / target)
                .max(if touches_trace {
                    0.0
                } else {
                    self.options.minimum_angle_degrees / quality.minimum_angle_degrees
                })
                .to_bits();
            self.scores[index] = Some(score);
            self.bad_triangles.insert((score, index));
        }
    }

    fn unregister_triangle(&mut self, index: usize) {
        let old = self.triangles[index];
        for vertex in old.vertices {
            self.incident[vertex].remove(&index);
        }
        for opposite in 0..3 {
            let edge = edge_key(
                old.vertices[(opposite + 1) % 3],
                old.vertices[(opposite + 2) % 3],
            );
            let sides = self.adjacency.get_mut(&edge).expect("registered triangle");
            sides.retain(|(owner, _)| *owner != index);
            if sides.is_empty() {
                self.adjacency.remove(&edge);
            }
        }
        if let Some(score) = self.scores[index].take() {
            self.bad_triangles.remove(&(score, index));
        }
    }

    fn replace_triangle(&mut self, index: usize, triangle: MeshTriangle) {
        self.unregister_triangle(index);
        self.triangles[index] = triangle;
        self.register_triangle(index);
    }

    fn push_triangle(&mut self, triangle: MeshTriangle) -> Result<(), MeshError> {
        if self.triangles.len() >= self.options.max_triangles {
            return Err(self.capacity_error());
        }
        let index = self.triangles.len();
        self.triangles.push(triangle);
        self.scores.push(None);
        self.register_triangle(index);
        Ok(())
    }

    fn add_vertex(
        &mut self,
        point: Point2,
        boundary: Option<BoundaryPoint>,
    ) -> Result<usize, MeshError> {
        if self.vertices.len() >= self.options.max_vertices {
            return Err(self.capacity_error());
        }
        let index = self.vertices.len();
        self.vertices.push(MeshVertex {
            point,
            boundary,
            trace: None,
        });
        self.incident.push(IncidentTriangles::default());
        if let Some(region) = &mut self.repair_region {
            region.push(true);
        }
        if let Some(grid) = &mut self.vertex_grid {
            grid.insert(index, point);
        }
        Ok(index)
    }

    fn add_boundary_edge(&mut self, edge: BoundaryEdge) {
        self.boundary_keys
            .insert(edge_key(edge.vertices[0], edge.vertices[1]));
        self.boundary_edges.push(edge);
    }

    fn capacity_error(&self) -> MeshError {
        MeshError::Capacity {
            vertices: self.vertices.len(),
            triangles: self.triangles.len(),
        }
    }

    fn point(&self, index: usize) -> Point2 {
        self.vertices[index].point
    }

    fn ccw_triangle(
        &self,
        vertices: [usize; 3],
        region: RegionId,
    ) -> Result<MeshTriangle, MeshError> {
        match orient2d(
            self.point(vertices[0]),
            self.point(vertices[1]),
            self.point(vertices[2]),
        ) {
            PredicateSign::Positive => Ok(MeshTriangle { vertices, region }),
            PredicateSign::Negative => Ok(MeshTriangle {
                vertices: [vertices[0], vertices[2], vertices[1]],
                region,
            }),
            PredicateSign::Zero => Err(MeshError::Topology("zero-area triangle")),
        }
    }

    fn push_domain(&mut self, domain: TriangulationDomain) {
        self.domains.push(domain);
        self.region_index.take();
    }

    fn replace_domains(&mut self, domains: Vec<TriangulationDomain>) {
        self.domains = domains;
        self.region_index.take();
    }

    fn region_at(&self, point: Point2) -> Option<RegionId> {
        let found = self
            .region_index
            .get_or_init(|| RegionIndex::new(self))
            .region_at(point);
        #[cfg(test)]
        assert_eq!(found, self.region_at_by_scan(point));
        found
    }

    /// Each domain's outline walked edge by edge, as [`MeshBuilder::region_at`]
    /// did before its index, which test builds check it against.
    #[cfg(test)]
    fn region_at_by_scan(&self, point: Point2) -> Option<RegionId> {
        self.domains.iter().find_map(|domain| {
            let outer = domain
                .outer
                .iter()
                .map(|index| self.point(*index))
                .collect::<Vec<_>>();
            if locate_in_polygon(point, &outer) == PolygonLocation::Outside {
                return None;
            }
            let inside_hole = domain.holes.iter().any(|hole| {
                let points = hole
                    .iter()
                    .map(|index| self.point(*index))
                    .collect::<Vec<_>>();
                locate_in_polygon(point, &points) == PolygonLocation::Inside
            });
            (!inside_hole).then_some(domain.region)
        })
    }

    fn boundary_relevant_to_region(&self, label: BoundaryLabel, region: RegionId) -> bool {
        if let Some((_, regions)) = self
            .boundary_regions
            .iter()
            .find(|(candidate, _)| *candidate == label)
        {
            return regions.contains(&region);
        }
        matches!(label, BoundaryLabel::Outer(_)) && region == BACKGROUND_REGION
    }

    /// Test one queued edge, updating only the two incident triangles after a flip.
    fn legalize_one(&mut self) -> Result<(), MeshError> {
        let Some(edge @ (a, b)) = self.dirty_edges.pop_front() else {
            return Ok(());
        };
        self.queued_edges.remove(&edge);
        self.stats.edge_tests += 1;
        let Some(sides) = self.adjacency.get(&edge) else {
            return Ok(());
        };
        if sides.len() != 2 || self.boundary_keys.contains(&edge) {
            return Ok(());
        }
        let [(left_index, c), (right_index, d)] = [sides[0], sides[1]];
        if left_index < self.frozen_triangles || right_index < self.frozen_triangles {
            return Ok(());
        }
        let region = self.triangles[left_index].region;
        if self.triangles[right_index].region != region {
            return Err(MeshError::Topology(
                "an unconstrained edge crosses a material interface",
            ));
        }
        let [pa, pb, pc, pd] = [a, b, c, d].map(|v| self.point(v));
        // Both diagonals must lie inside a strictly convex quadrilateral.
        let opposite = |x, y| {
            matches!(
                (x, y),
                (PredicateSign::Positive, PredicateSign::Negative)
                    | (PredicateSign::Negative, PredicateSign::Positive)
            )
        };
        if !opposite(orient2d(pa, pb, pc), orient2d(pa, pb, pd))
            || !opposite(orient2d(pc, pd, pa), orient2d(pc, pd, pb))
        {
            return Ok(());
        }
        let [x, y, z] = self.triangle_points(self.triangles[left_index]);
        if incircle(x, y, z, pd) != PredicateSign::Positive {
            return Ok(());
        }
        if self
            .repair_region
            .as_ref()
            .is_some_and(|region| [a, b, c, d].iter().any(|i| !region[*i]))
        {
            return Err(MeshError::Topology(
                "edge legalization reached the fixed patch boundary",
            ));
        }
        let left = self.ccw_triangle([c, d, a], region)?;
        let right = self.ccw_triangle([d, c, b], region)?;
        self.replace_triangle(left_index, left);
        self.replace_triangle(right_index, right);
        self.stats.edge_flips += 1;
        Ok(())
    }

    fn triangle_points(&self, triangle: MeshTriangle) -> [Point2; 3] {
        triangle.vertices.map(|vertex| self.point(vertex))
    }

    fn triangle_quality(&self, triangle: MeshTriangle) -> MeshQuality {
        triangle_quality_of(self.triangle_points(triangle))
    }

    /// The error for refinement that ran out of insertions.
    pub(crate) fn refinement_limit(&self) -> MeshError {
        MeshError::RefinementLimit {
            quality: self.quality(),
            insertions: self.stats.refinement_insertions,
            target_edge_length: self.options.target_edge_length,
        }
    }

    fn quality(&self) -> MeshQuality {
        self.triangles.iter().fold(
            MeshQuality {
                minimum_angle_degrees: 180.0,
                maximum_edge_length: 0.0,
            },
            |quality, triangle| {
                let triangle = self.triangle_quality(*triangle);
                MeshQuality {
                    minimum_angle_degrees: quality
                        .minimum_angle_degrees
                        .min(triangle.minimum_angle_degrees),
                    maximum_edge_length: quality
                        .maximum_edge_length
                        .max(triangle.maximum_edge_length),
                }
            },
        )
    }

    fn circumcenter(&self, triangle: MeshTriangle) -> Option<Point2> {
        let [a, b, c] = self.triangle_points(triangle);
        let denominator = 2.0 * (b - a).cross(c - a);
        if denominator == 0.0 {
            return None;
        }
        let b2 = (b - a).dot(b - a);
        let c2 = (c - a).dot(c - a);
        Some(
            a + Point2::new(
                ((c.y - a.y) * b2 - (b.y - a.y) * c2) / denominator,
                ((b.x - a.x) * c2 - (c.x - a.x) * b2) / denominator,
            ),
        )
    }

    /// Locates a point among the triangles that may still change, by scanning
    /// every one of them. Frozen imported triangles are skipped: no insertion
    /// may land in them. [`Self::walk_from`] answers the same in far fewer
    /// steps; this is its fallback, and under test its oracle.
    fn containing_triangle(&self, point: Point2) -> Option<(usize, PolygonLocation)> {
        let mut boundary = None;
        for (index, triangle) in self
            .triangles
            .iter()
            .enumerate()
            .skip(self.frozen_triangles)
        {
            let location = point_in_triangle(point, self.triangle_points(*triangle));
            if location == PolygonLocation::Inside {
                return Some((index, location));
            }
            if location == PolygonLocation::Boundary && boundary.is_none() {
                boundary = Some((index, location));
            }
        }
        boundary
    }

    fn split_boundary(&mut self, edge_index: usize) -> Result<(), MeshError> {
        let edge = self.boundary_edges[edge_index];
        let point = self
            .point(edge.vertices[0])
            .lerp(self.point(edge.vertices[1]), 0.5);
        let parameter = (edge.parameters[0] + edge.parameters[1]) * 0.5;
        let vertex = self.add_vertex(
            point,
            Some(BoundaryPoint {
                label: edge.label,
                parameter,
            }),
        )?;
        self.split_boundary_at_vertex(edge_index, vertex, parameter)
    }

    fn split_boundary_at_vertex(
        &mut self,
        edge_index: usize,
        vertex: usize,
        parameter: f64,
    ) -> Result<(), MeshError> {
        let edge = self.boundary_edges[edge_index];
        self.boundary_keys
            .remove(&edge_key(edge.vertices[0], edge.vertices[1]));
        self.boundary_edges[edge_index] = BoundaryEdge {
            vertices: [edge.vertices[0], vertex],
            label: edge.label,
            parameters: [edge.parameters[0], parameter],
        };
        self.boundary_keys
            .insert(edge_key(edge.vertices[0], vertex));
        self.add_boundary_edge(BoundaryEdge {
            vertices: [vertex, edge.vertices[1]],
            label: edge.label,
            parameters: [parameter, edge.parameters[1]],
        });
        self.split_edge(edge.vertices, vertex)
    }

    fn split_edge(&mut self, edge: [usize; 2], vertex: usize) -> Result<(), MeshError> {
        let adjacent = self
            .adjacency
            .get(&edge_key(edge[0], edge[1]))
            .cloned()
            .unwrap_or_default();
        if adjacent.is_empty() || adjacent.len() > 2 {
            return Err(MeshError::Topology("edge has invalid triangle adjacency"));
        }
        if self.repair_region.as_ref().is_some_and(|region| {
            adjacent
                .iter()
                .any(|(i, _)| self.triangles[*i].vertices.iter().any(|v| !region[*v]))
        }) {
            return Err(MeshError::Topology(
                "edge split reached the fixed patch boundary",
            ));
        }
        for (index, opposite) in adjacent.into_iter().rev() {
            let region = self.triangles[index].region;
            self.replace_triangle(
                index,
                self.ccw_triangle([edge[0], vertex, opposite], region)?,
            );
            self.push_triangle(self.ccw_triangle([vertex, edge[1], opposite], region)?)?;
        }
        Ok(())
    }

    /// Inserts a refinement point at `located`, its containing triangle and
    /// whether it lies inside or on an edge, as [`Self::locate_from`] found it.
    fn insert_located_point(
        &mut self,
        point: Point2,
        located: Option<(usize, PolygonLocation)>,
    ) -> Result<(), MeshError> {
        let (triangle_index, location) = located.ok_or(MeshError::Topology(
            "refinement point is outside the domain",
        ))?;
        if location == PolygonLocation::Boundary
            && self.triangles[triangle_index]
                .vertices
                .iter()
                .any(|vertex| {
                    (self.point(*vertex) - point).norm() <= self.options.curve_tolerance * 0.1
                })
        {
            return Err(MeshError::Topology(
                "refinement point duplicates an existing vertex",
            ));
        }
        let vertex = self.add_vertex(point, None)?;
        let triangle = self.triangles[triangle_index];
        if location == PolygonLocation::Boundary {
            let edge = (0..3)
                .map(|index| [triangle.vertices[index], triangle.vertices[(index + 1) % 3]])
                .find(|edge| on_segment(point, self.point(edge[0]), self.point(edge[1])))
                .ok_or(MeshError::Topology("could not locate containing edge"))?;
            if let Some(boundary_index) = self.boundary_edges.iter().position(|boundary| {
                edge_key(boundary.vertices[0], boundary.vertices[1]) == edge_key(edge[0], edge[1])
            }) {
                // The caller should normally catch encroachment first. Reuse the
                // exact candidate only when it is the segment midpoint.
                let midpoint = self.point(edge[0]).lerp(self.point(edge[1]), 0.5);
                self.vertices.pop();
                self.incident.pop();
                if let Some(region) = &mut self.repair_region {
                    region.pop();
                }
                if let Some(grid) = &mut self.vertex_grid {
                    grid.remove(vertex, point);
                }
                if midpoint != point {
                    return Err(MeshError::Topology(
                        "refinement point lies on a constrained edge",
                    ));
                }
                return self.split_boundary_paired(boundary_index);
            }
            self.split_edge(edge, vertex)
        } else {
            self.replace_triangle(
                triangle_index,
                self.ccw_triangle(
                    [triangle.vertices[0], triangle.vertices[1], vertex],
                    triangle.region,
                )?,
            );
            self.push_triangle(self.ccw_triangle(
                [triangle.vertices[1], triangle.vertices[2], vertex],
                triangle.region,
            )?)?;
            self.push_triangle(self.ccw_triangle(
                [triangle.vertices[2], triangle.vertices[0], vertex],
                triangle.region,
            )?)?;
            Ok(())
        }
    }

    /// Holds vertex positions on a grid while an open constraint's points
    /// go in, so each point finds its neighbours without scanning every
    /// vertex; that held a preparation slice for tens of milliseconds when a
    /// baffle went into a fine mesh.
    fn begin_constraint_points(&mut self) {
        self.vertex_grid = Some(VertexGrid::new(&self.vertices));
    }

    fn end_constraint_points(&mut self) {
        self.vertex_grid = None;
    }
    /// The vertex grid for refinement's coincidence checks: built when there
    /// is none and rebuilt when the vertices have outgrown it, so its cells
    /// stay about one vertex each. [`Self::add_vertex`] keeps it current.
    fn ensure_vertex_grid(&mut self) {
        if self
            .vertex_grid
            .as_ref()
            .is_none_or(|grid| grid.crowded(self.vertices.len()))
        {
            self.vertex_grid = Some(VertexGrid::new(&self.vertices));
        }
    }
    /// Whether a vertex the imports did not freeze lies within a tenth of the
    /// curve tolerance of `point`: through the grid, held under test to the
    /// scan of every vertex it replaced.
    fn coincides_with_vertex(&mut self, point: Point2) -> bool {
        self.ensure_vertex_grid();
        let tolerance = self.options.curve_tolerance * 0.1;
        let frozen = self.frozen_vertices;
        let by_grid = self.vertex_grid.as_ref().is_some_and(|grid| {
            grid.near(point, tolerance)
                .any(|vertex| vertex >= frozen && (self.point(vertex) - point).norm() <= tolerance)
        });
        #[cfg(test)]
        assert_eq!(
            by_grid,
            self.vertices
                .iter()
                .skip(frozen)
                .any(|vertex| (vertex.point - point).norm() <= tolerance)
        );
        by_grid
    }

    /// The lowest-numbered vertex within a tenth of the curve tolerance of
    /// `point`, found by scanning every vertex.
    fn coincident_vertex_by_scan(&self, point: Point2) -> Option<usize> {
        self.vertices
            .iter()
            .position(|vertex| (vertex.point - point).norm() <= self.options.curve_tolerance * 0.1)
    }

    /// Whether `vertex` came with a repair's frozen triangles. Every vertex of
    /// a frozen triangle did, so a vertex that did not has none in its fan.
    /// Slit recovery snapped and pushed such vertices like any other, and a
    /// rim vertex that moved reshaped kept triangles the carve still counted
    /// as kept (MESH-8 of the 2026-10-20 review).
    fn imported(&self, vertex: usize) -> bool {
        vertex < self.frozen_vertices
    }

    /// Chain vertices and trace vertices, which a constraint point never moves.
    fn protected_constraint_vertices(&self) -> BTreeSet<usize> {
        self.internal_chains
            .iter()
            .flat_map(|chain| chain.iter().map(|(vertex, _)| *vertex))
            .chain(self.internal_trace_vertices.iter().copied())
            .collect()
    }

    /// Whether `vertex` is free and moving it onto `point` keeps its whole fan
    /// oriented and in the constraint's region. The distance is the caller's.
    fn relocatable_onto(
        &self,
        boundary: usize,
        protected: &BTreeSet<usize>,
        vertex: usize,
        point: Point2,
    ) -> bool {
        let target_region = self.constraint_target_regions[boundary];
        self.vertices[vertex].boundary.is_none()
            && !protected.contains(&vertex)
            && !self.imported(vertex)
            && !self.incident[vertex].is_empty()
            && self.incident[vertex].iter().all(|triangle_index| {
                let triangle = self.triangles[*triangle_index];
                if triangle.region != target_region {
                    return false;
                }
                let points = triangle.vertices.map(|corner| {
                    if corner == vertex {
                        point
                    } else {
                        self.point(corner)
                    }
                });
                orient2d(points[0], points[1], points[2]) == PredicateSign::Positive
            })
    }

    /// The nearest relocatable vertex within the snap distance, the
    /// lowest-numbered of equals, found by scanning every vertex.
    fn relocatable_vertex_by_scan(&self, boundary: usize, point: Point2) -> Option<usize> {
        let protected = self.protected_constraint_vertices();
        let snap_distance = self.options.target_edge_length * 0.3;
        self.vertices
            .iter()
            .enumerate()
            .filter(|(index, vertex)| {
                (vertex.point - point).norm() <= snap_distance
                    && self.relocatable_onto(boundary, &protected, *index, point)
            })
            .min_by(|(_, left), (_, right)| {
                (left.point - point)
                    .norm()
                    .total_cmp(&(right.point - point).norm())
            })
            .map(|(index, _)| index)
    }

    /// The triangle holding `point`, as [`Self::containing_triangle`] answers
    /// it, found by walking from a triangle around `start` towards the point.
    /// `None` when the walk gives up, and the caller scans; see
    /// [`Self::walk_from`].
    fn walk_to_point(&self, start: usize, point: Point2) -> Option<(usize, PolygonLocation)> {
        self.walk_from(*self.incident.get(start)?.first()?, point)
    }

    /// The triangle holding `point`, as [`Self::containing_triangle`] answers
    /// it, found by walking from triangle `start` towards the point, out
    /// through an edge the point lies beyond at each step. A point inside one
    /// triangle has that one; a point on the edge of two has the
    /// lower-numbered, as the scan takes it. `None` when the walk leaves the
    /// mesh, meets a frozen triangle, runs too long, or reaches a vertex,
    /// where the scan's lowest incident triangle is not the edge's; the
    /// caller scans then.
    fn walk_from(&self, start: usize, point: Point2) -> Option<(usize, PolygonLocation)> {
        let mut triangle = start;
        for _ in 0..self.triangles.len() {
            if triangle < self.frozen_triangles {
                return None;
            }
            let vertices = self.triangles[triangle].vertices;
            let corners = self.triangle_points(self.triangles[triangle]);
            match point_in_triangle(point, corners) {
                PolygonLocation::Inside => return Some((triangle, PolygonLocation::Inside)),
                PolygonLocation::Boundary => {
                    let on_edge = (0..3).filter(|index| {
                        orient2d(corners[*index], corners[(index + 1) % 3], point)
                            == PredicateSign::Zero
                    });
                    let [edge] = on_edge.collect::<Vec<_>>().try_into().ok()?;
                    let key = edge_key(vertices[edge], vertices[(edge + 1) % 3]);
                    let lowest = self
                        .adjacency
                        .get(&key)?
                        .iter()
                        .map(|(candidate, _)| *candidate)
                        .filter(|candidate| *candidate >= self.frozen_triangles)
                        .min()?;
                    return Some((lowest, PolygonLocation::Boundary));
                }
                PolygonLocation::Outside => {
                    let edge = (0..3).find(|index| {
                        orient2d(corners[*index], corners[(index + 1) % 3], point)
                            == PredicateSign::Negative
                    })?;
                    let key = edge_key(vertices[edge], vertices[(edge + 1) % 3]);
                    triangle = self
                        .adjacency
                        .get(&key)?
                        .iter()
                        .map(|(candidate, _)| *candidate)
                        .find(|candidate| *candidate != triangle)?;
                }
            }
        }
        None
    }

    /// The triangle holding `point`, by the walk from `start` and by the scan
    /// where the walk gives up, counted. Every meshing test holds the walk to
    /// the scan. A point on a separated wall lies on an edge of a triangle on
    /// each side, the two sides' copies of one segment, and the walk stops on
    /// the side it came from where the scan takes the lower-numbered; on an
    /// edge two triangles share, both take the lower.
    fn locate_from(&mut self, start: usize, point: Point2) -> Option<(usize, PolygonLocation)> {
        if let Some(found) = self.walk_from(start, point) {
            #[cfg(test)]
            {
                let scanned = self.containing_triangle(point);
                if found.1 == PolygonLocation::Boundary {
                    assert_eq!(
                        scanned.map(|(_, location)| location),
                        Some(PolygonLocation::Boundary)
                    );
                } else {
                    assert_eq!(Some(found), scanned);
                }
            }
            return Some(found);
        }
        self.stats.location_scans += 1;
        self.containing_triangle(point)
    }

    fn insert_constraint_point(
        &mut self,
        boundary: usize,
        point: Point2,
    ) -> Result<usize, MeshError> {
        let coincident = match &self.vertex_grid {
            Some(grid) => {
                let tolerance = self.options.curve_tolerance * 0.1;
                grid.near(point, tolerance)
                    .filter(|vertex| (self.point(*vertex) - point).norm() <= tolerance)
                    .min()
            }
            None => self.coincident_vertex_by_scan(point),
        };
        // Every meshing test holds the grid to the scans it replaced.
        #[cfg(test)]
        assert_eq!(coincident, self.coincident_vertex_by_scan(point));
        if let Some(index) = coincident {
            return Ok(index);
        }
        // Inserting a constraint point just beside a free bulk vertex creates a
        // tiny element and can collapse an explicit solver's CFL timestep. Move
        // the free vertex onto the exact curve sample when its complete triangle
        // fan remains oriented and belongs to this material region. Constraint
        // vertices and points already used by another open chain stay fixed.
        let relocatable = match &self.vertex_grid {
            Some(grid) => {
                let snap_distance = self.options.target_edge_length * 0.3;
                let mut nearby = grid
                    .near(point, snap_distance)
                    .map(|vertex| ((self.point(vertex) - point).norm(), vertex))
                    .filter(|(distance, _)| *distance <= snap_distance)
                    .collect::<Vec<_>>();
                nearby.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
                let protected = if nearby.is_empty() {
                    BTreeSet::new()
                } else {
                    self.protected_constraint_vertices()
                };
                nearby
                    .into_iter()
                    .map(|(_, vertex)| vertex)
                    .find(|vertex| self.relocatable_onto(boundary, &protected, *vertex, point))
            }
            None => self.relocatable_vertex_by_scan(boundary, point),
        };
        #[cfg(test)]
        assert_eq!(
            relocatable,
            self.relocatable_vertex_by_scan(boundary, point)
        );
        if let Some(vertex) = relocatable {
            let incident = self.incident[vertex].iter().copied().collect::<Vec<_>>();
            let from = self.vertices[vertex].point;
            if let Some(grid) = &mut self.vertex_grid {
                grid.moved(vertex, from, point);
            }
            self.vertices[vertex].point = point;
            self.region_index.take();
            for triangle in incident {
                let unchanged = self.triangles[triangle];
                self.replace_triangle(triangle, unchanged);
            }
            return Ok(vertex);
        }
        let located = self
            .vertex_grid
            .as_ref()
            .and_then(|grid| self.walk_to_point(grid.any_near(point)?, point))
            .or_else(|| self.containing_triangle(point));
        #[cfg(test)]
        assert_eq!(located, self.containing_triangle(point));
        let (triangle_index, location) = located.ok_or(MeshError::Topology(
            "internal boundary leaves its material region",
        ))?;
        let triangle = self.triangles[triangle_index];
        if triangle.region != self.constraint_target_regions[boundary] {
            return Err(MeshError::Topology(
                "internal boundary has the wrong containing region",
            ));
        }
        let vertex = self.add_vertex(point, None)?;
        if location == PolygonLocation::Boundary {
            let edge = (0..3)
                .map(|index| [triangle.vertices[index], triangle.vertices[(index + 1) % 3]])
                .find(|edge| on_segment(point, self.point(edge[0]), self.point(edge[1])))
                .ok_or(MeshError::Topology(
                    "could not locate internal-boundary edge",
                ))?;
            if self.boundary_keys.contains(&edge_key(edge[0], edge[1])) {
                let boundary_index = self
                    .boundary_edges
                    .iter()
                    .position(|boundary| {
                        edge_key(boundary.vertices[0], boundary.vertices[1])
                            == edge_key(edge[0], edge[1])
                    })
                    .ok_or(MeshError::Topology("constrained edge metadata is missing"))?;
                let boundary = self.boundary_edges[boundary_index];
                let delta = self.point(boundary.vertices[1]) - self.point(boundary.vertices[0]);
                let denominator = delta.dot(delta);
                if denominator <= 0.0 {
                    return Err(MeshError::Topology("constrained edge is degenerate"));
                }
                let fraction = (point - self.point(boundary.vertices[0])).dot(delta) / denominator;
                let parameter = boundary.parameters[0]
                    + fraction.clamp(0.0, 1.0) * (boundary.parameters[1] - boundary.parameters[0]);
                self.vertices[vertex].boundary = Some(BoundaryPoint {
                    label: boundary.label,
                    parameter,
                });
                return self
                    .split_boundary_at_vertex(boundary_index, vertex, parameter)
                    .map(|_| vertex);
            }
            self.split_edge(edge, vertex)?;
        } else {
            self.replace_triangle(
                triangle_index,
                self.ccw_triangle(
                    [triangle.vertices[0], triangle.vertices[1], vertex],
                    triangle.region,
                )?,
            );
            self.push_triangle(self.ccw_triangle(
                [triangle.vertices[1], triangle.vertices[2], vertex],
                triangle.region,
            )?)?;
            self.push_triangle(self.ccw_triangle(
                [triangle.vertices[2], triangle.vertices[0], vertex],
                triangle.region,
            )?)?;
        }
        Ok(vertex)
    }

    /// Moves an unconstrained vertex away from a recovered open constraint when
    /// their separation would form a CFL-limiting sliver. The move is accepted
    /// only while every triangle in the complete vertex fan stays oriented.
    fn repair_constraint_edge_slivers(&mut self, requested: [usize; 2]) {
        let key = edge_key(requested[0], requested[1]);
        let adjacent = self.adjacency.get(&key).cloned().unwrap_or_default();
        let a = self.point(requested[0]);
        let b = self.point(requested[1]);
        let edge = b - a;
        let length = edge.norm();
        if !length.is_finite() || length <= 0.0 {
            return;
        }
        let protected = self
            .internal_chains
            .iter()
            .flat_map(|chain| chain.iter().map(|(vertex, _)| *vertex))
            .chain(self.internal_trace_vertices.iter().copied())
            .collect::<BTreeSet<_>>();
        let normal = Point2::new(-edge.y, edge.x) / length;
        let desired_altitude = (length
            * crate::portable_tan(self.options.minimum_angle_degrees.to_radians()))
        .min(self.options.target_edge_length * 0.3);

        for (_, vertex) in adjacent {
            if protected.contains(&vertex)
                || self.vertices[vertex].boundary.is_some()
                || self.imported(vertex)
            {
                continue;
            }
            let point = self.point(vertex);
            let fraction = (point - a).dot(edge) / edge.dot(edge);
            if !(0.0..1.0).contains(&fraction) {
                continue;
            }
            let signed_altitude = (point - a).dot(normal);
            let altitude = signed_altitude.abs();
            if altitude >= desired_altitude || signed_altitude == 0.0 {
                continue;
            }
            let direction = signed_altitude.signum();
            for step in [1.0, 0.75, 0.5, 0.25] {
                let target_altitude = altitude + step * (desired_altitude - altitude);
                let target = point + normal * direction * (target_altitude - altitude);
                let incident = self.incident[vertex].iter().copied().collect::<Vec<_>>();
                let valid = incident.iter().all(|triangle_index| {
                    let triangle = self.triangles[*triangle_index];
                    let points = triangle.vertices.map(|candidate| {
                        if candidate == vertex {
                            target
                        } else {
                            self.point(candidate)
                        }
                    });
                    orient2d(points[0], points[1], points[2]) == PredicateSign::Positive
                });
                if !valid {
                    continue;
                }
                self.vertices[vertex].point = target;
                self.region_index.take();
                for triangle in incident {
                    let unchanged = self.triangles[triangle];
                    self.replace_triangle(triangle, unchanged);
                }
                break;
            }
        }
    }

    /// The vertex nearest the start of `requested` that lies strictly inside
    /// it. Such a vertex blocks recovery outright: no edge properly crosses the
    /// segment, because the way through is a point rather than a gap. The
    /// segment has to be split there instead, which is what the legacy
    /// interface recovery does as well.
    fn vertex_inside_segment(&self, requested: [usize; 2]) -> Option<(usize, f64)> {
        let found = match self.walk_segment(requested) {
            Some(SegmentWalk::Vertex(vertex, fraction)) => Some((vertex, fraction)),
            Some(SegmentWalk::Crossings(_)) => None,
            None => self.vertex_inside_segment_by_scan(requested),
        };
        // Every meshing test holds the walk to the scan it replaced.
        #[cfg(test)]
        assert_eq!(
            found,
            self.vertex_inside_segment_by_scan(requested),
            "the segment walk found another vertex than the scan"
        );
        found
    }

    fn vertex_inside_segment_by_scan(&self, requested: [usize; 2]) -> Option<(usize, f64)> {
        let start = self.point(requested[0]);
        let end = self.point(requested[1]);
        let delta = end - start;
        self.vertices
            .iter()
            .enumerate()
            .filter(|(vertex, _)| !requested.contains(vertex))
            .filter(|(_, candidate)| {
                orient2d(start, end, candidate.point) == PredicateSign::Zero
                    && on_segment(candidate.point, start, end)
            })
            .map(|(vertex, candidate)| {
                (
                    vertex,
                    (candidate.point - start).dot(delta) / delta.dot(delta),
                )
            })
            .filter(|(_, fraction)| *fraction > 0.0 && *fraction < 1.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The first edge, in key order, that `requested` properly crosses and
    /// that one flip can take out of its way, found by scanning every edge.
    fn crossing_by_scan(&self, requested: [usize; 2]) -> Option<(usize, usize)> {
        self.adjacency
            .keys()
            .filter(|edge| self.flippable_crossing(requested, edge))
            .min()
            .copied()
    }

    /// Whether `edge` is unconstrained, properly crosses `requested` away
    /// from its ends, and bounds a convex quadrilateral whose other diagonal
    /// does not cross `requested` in turn.
    fn flippable_crossing(&self, requested: [usize; 2], edge: &(usize, usize)) -> bool {
        let a = self.point(requested[0]);
        let b = self.point(requested[1]);
        !self.boundary_keys.contains(edge)
            && ![edge.0, edge.1]
                .iter()
                .any(|vertex| requested.contains(vertex))
            && segment_relation(a, b, self.point(edge.0), self.point(edge.1))
                == SegmentRelation::ProperIntersection
            && self.adjacency.get(edge).is_some_and(|sides| {
                if sides.len() != 2 {
                    return false;
                }
                let c = self.point(sides[0].1);
                let d = self.point(sides[1].1);
                matches!(
                    (
                        orient2d(c, d, self.point(edge.0)),
                        orient2d(c, d, self.point(edge.1))
                    ),
                    (PredicateSign::Positive, PredicateSign::Negative)
                        | (PredicateSign::Negative, PredicateSign::Positive)
                ) && segment_relation(a, b, c, d) != SegmentRelation::ProperIntersection
            })
    }

    /// Walks the triangles `requested` passes through, from its start to its
    /// end, meeting only the edges it crosses and the vertex it would run
    /// into. Recovering a segment used to scan every edge of the mesh for
    /// each flip, which held a preparation slice for over a second when a
    /// baffle was recovered through a fine mesh. `None` when the walk cannot
    /// stay inside the mesh, and the callers scan as before.
    fn walk_segment(&self, requested: [usize; 2]) -> Option<SegmentWalk> {
        let [start, end] = requested;
        let (a, b) = (self.point(start), self.point(end));
        let delta = b - a;
        let inside = |vertex: usize| {
            let point = self.point(vertex);
            if vertex == start || vertex == end || !on_segment(point, a, b) {
                return None;
            }
            let fraction = (point - a).dot(delta) / delta.dot(delta);
            (fraction > 0.0 && fraction < 1.0).then_some((vertex, fraction))
        };
        if self.adjacency.contains_key(&edge_key(start, end)) {
            return Some(SegmentWalk::Crossings(vec![]));
        }
        // A fan vertex on the segment is the nearest one: nothing lies on an
        // edge between it and the start.
        let mut exit = None;
        for &triangle in self.incident.get(start)? {
            let vertices = self.triangles[triangle].vertices;
            let corner = vertices.iter().position(|vertex| *vertex == start)?;
            let [p, q] = [vertices[(corner + 1) % 3], vertices[(corner + 2) % 3]];
            for vertex in [p, q] {
                if let Some((vertex, fraction)) = inside(vertex) {
                    return Some(SegmentWalk::Vertex(vertex, fraction));
                }
            }
            if segment_relation(a, b, self.point(p), self.point(q))
                == SegmentRelation::ProperIntersection
            {
                exit = Some((triangle, edge_key(p, q)));
            }
        }
        let (mut triangle, mut edge) = exit?;
        let mut crossings = vec![edge];
        for _ in 0..self.triangles.len() {
            let [(first, first_opposite), (second, second_opposite)] =
                self.adjacency.get(&edge)?.as_slice()
            else {
                return None;
            };
            let (next, opposite) = if *first == triangle {
                (*second, *second_opposite)
            } else {
                (*first, *first_opposite)
            };
            if opposite == end {
                return Some(SegmentWalk::Crossings(crossings));
            }
            if let Some((vertex, fraction)) = inside(opposite) {
                return Some(SegmentWalk::Vertex(vertex, fraction));
            }
            let side = orient2d(a, b, self.point(opposite));
            if side == PredicateSign::Zero {
                return None;
            }
            // Out through the edge whose ends lie on either side of the line.
            edge = if orient2d(a, b, self.point(edge.0)) == side {
                edge_key(edge.1, opposite)
            } else {
                edge_key(edge.0, opposite)
            };
            triangle = next;
            crossings.push(edge);
        }
        None
    }

    /// Recovers one constrained segment by flipping one intersecting diagonal.
    /// Returns true once the requested edge exists.
    fn recover_constraint_edge(&mut self, requested: [usize; 2]) -> Result<bool, MeshError> {
        let requested_key = edge_key(requested[0], requested[1]);
        if self.adjacency.contains_key(&requested_key) {
            self.queued_flips = None;
            self.repair_constraint_edge_slivers(requested);
            return Ok(true);
        }
        let crossing = match self.walk_segment(requested) {
            Some(SegmentWalk::Crossings(edges)) => edges
                .into_iter()
                .filter(|edge| self.flippable_crossing(requested, edge))
                .min(),
            _ => self.crossing_by_scan(requested),
        };
        #[cfg(test)]
        assert_eq!(
            crossing,
            self.crossing_by_scan(requested),
            "the segment walk chose another edge to flip than the scan"
        );
        let Some(edge) = crossing else {
            return self.recover_by_queued_flips(requested);
        };
        self.flip_crossing(edge)?;
        Ok(false)
    }

    /// Recovery where no flip takes a crossing edge out of `requested`'s way,
    /// as Sloan's does it: the crossing edges are taken in turn, each flipped
    /// where its quadrilateral is convex and queued again if the new diagonal
    /// still crosses, a non-convex one left for a later turn. Refusing every
    /// flip whose new diagonal still crossed left a valid scene, a baffle
    /// folded back on itself, unmeshable (MESH-19 of the 2026-10-20 review).
    /// The turns are bounded, and running out is the refusal it was.
    fn recover_by_queued_flips(&mut self, requested: [usize; 2]) -> Result<bool, MeshError> {
        let key = edge_key(requested[0], requested[1]);
        let a = self.point(requested[0]);
        let b = self.point(requested[1]);
        let crosses = |builder: &Self, edge: (usize, usize)| {
            ![edge.0, edge.1]
                .iter()
                .any(|vertex| requested.contains(vertex))
                && builder.adjacency.contains_key(&edge)
                && segment_relation(a, b, builder.point(edge.0), builder.point(edge.1))
                    == SegmentRelation::ProperIntersection
        };
        if self
            .queued_flips
            .as_ref()
            .is_none_or(|queued| queued.segment != key)
        {
            let mut crossings = self
                .adjacency
                .keys()
                .copied()
                .filter(|edge| crosses(self, *edge))
                .collect::<Vec<_>>();
            crossings.sort_by(|left, right| {
                let along = |edge: &(usize, usize)| {
                    let middle = self.point(edge.0).lerp(self.point(edge.1), 0.5);
                    (middle - a).dot(b - a)
                };
                along(left).total_cmp(&along(right)).then(left.cmp(right))
            });
            self.queued_flips = Some(QueuedFlips {
                segment: key,
                turns: 16 * crossings.len() + 64,
                waiting: crossings.into(),
            });
        }
        loop {
            let queued = self.queued_flips.as_mut().unwrap();
            let next = queued.waiting.pop_front();
            let exhausted = queued.turns == 0;
            queued.turns = queued.turns.saturating_sub(1);
            let (Some(edge), false) = (next, exhausted) else {
                self.queued_flips = None;
                return Err(MeshError::Topology(
                    "could not recover an internal-boundary segment",
                ));
            };
            if !crosses(self, edge) {
                continue;
            }
            if self.boundary_keys.contains(&edge) {
                self.queued_flips = None;
                return Err(MeshError::Topology(
                    "internal boundary crosses a constrained edge",
                ));
            }
            let convex = self.adjacency.get(&edge).is_some_and(|sides| {
                sides.len() == 2 && {
                    let c = self.point(sides[0].1);
                    let d = self.point(sides[1].1);
                    let [p, q] = [self.point(edge.0), self.point(edge.1)];
                    let opposite = |x: PredicateSign, y: PredicateSign| {
                        x != PredicateSign::Zero && y != PredicateSign::Zero && x != y
                    };
                    opposite(orient2d(c, d, p), orient2d(c, d, q))
                        && opposite(orient2d(p, q, c), orient2d(p, q, d))
                }
            });
            if !convex {
                self.queued_flips.as_mut().unwrap().waiting.push_back(edge);
                continue;
            }
            let flipped = self.flip_crossing(edge)?;
            if crosses(self, flipped) {
                self.queued_flips
                    .as_mut()
                    .unwrap()
                    .waiting
                    .push_back(flipped);
            }
            return Ok(false);
        }
    }

    /// Flips `edge`, an unconstrained edge crossing a segment being
    /// recovered, to the other diagonal of its convex quadrilateral, which it
    /// returns.
    fn flip_crossing(&mut self, edge: (usize, usize)) -> Result<(usize, usize), MeshError> {
        let sides = self
            .adjacency
            .get(&edge)
            .cloned()
            .ok_or(MeshError::Topology("missing intersecting-edge adjacency"))?;
        if sides.len() != 2 {
            return Err(MeshError::Topology(
                "internal-boundary recovery reached a mesh boundary",
            ));
        }
        let [(first_index, c), (second_index, d)] = [sides[0], sides[1]];
        let first = self.triangles[first_index];
        let second = self.triangles[second_index];
        if first.region != second.region {
            return Err(MeshError::Topology(
                "internal boundary crosses a material interface",
            ));
        }
        let pa = self.point(edge.0);
        let pb = self.point(edge.1);
        let pc = self.point(c);
        let pd = self.point(d);
        let opposite = |x, y| {
            matches!(
                (x, y),
                (PredicateSign::Positive, PredicateSign::Negative)
                    | (PredicateSign::Negative, PredicateSign::Positive)
            )
        };
        if !opposite(orient2d(pc, pd, pa), orient2d(pc, pd, pb)) {
            return Err(MeshError::Topology(
                "internal-boundary recovery found a non-convex edge",
            ));
        }
        let region = first.region;
        let first_new = self.ccw_triangle([c, d, edge.0], region)?;
        let second_new = self.ccw_triangle([d, c, edge.1], region)?;
        self.replace_triangle(first_index, first_new);
        self.replace_triangle(second_index, second_new);
        self.stats.edge_flips += 1;
        Ok(edge_key(c, d))
    }

    /// Cuts the mesh along constraint `index`'s recovered chain, giving each
    /// side its own vertices; `label` names a side's label at a curve
    /// parameter, for the faces and the vertices along them.
    fn cut_internal_boundary(
        &mut self,
        index: usize,
        label: &dyn Fn(CurveTraceSide, f64) -> Result<BoundaryLabel, MeshError>,
    ) -> Result<(), MeshError> {
        let chain = self.internal_chains[index].clone();
        if chain.len() < 3 {
            return Err(MeshError::Topology(
                "internal boundary needs at least two mesh segments",
            ));
        }
        for pair in chain.windows(2) {
            if self
                .adjacency
                .get(&edge_key(pair[0].0, pair[1].0))
                .is_none_or(|sides| sides.len() != 2)
            {
                return Err(MeshError::Topology(
                    "internal-boundary segment was not recovered",
                ));
            }
        }
        if self.vertices.len() + chain.len() - 2 > self.options.max_vertices {
            return Err(self.capacity_error());
        }
        let mut duplicates = BTreeMap::new();
        self.internal_trace_vertices
            .extend(chain.iter().map(|(vertex, _)| *vertex));
        for (vertex, parameter) in [chain[0], chain[chain.len() - 1]] {
            self.vertices[vertex].boundary = Some(BoundaryPoint {
                label: label(CurveTraceSide::Left, parameter)?,
                parameter,
            });
        }
        for &(vertex, parameter) in &chain[1..chain.len() - 1] {
            self.vertices[vertex].boundary = Some(BoundaryPoint {
                label: label(CurveTraceSide::Left, parameter)?,
                parameter,
            });
            let duplicate = self.add_vertex(
                self.point(vertex),
                Some(BoundaryPoint {
                    label: label(CurveTraceSide::Right, parameter)?,
                    parameter,
                }),
            )?;
            duplicates.insert(vertex, duplicate);
            self.internal_trace_vertices.insert(duplicate);
        }

        let mut replacements = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        for local in 1..chain.len() - 1 {
            let vertex = chain[local].0;
            let previous_edge = edge_key(chain[local - 1].0, vertex);
            let next_edge = edge_key(vertex, chain[local + 1].0);
            let seed = self
                .adjacency
                .get(&next_edge)
                .and_then(|sides| {
                    sides.iter().find_map(|(triangle, opposite)| {
                        (orient2d(
                            self.point(vertex),
                            self.point(chain[local + 1].0),
                            self.point(*opposite),
                        ) == PredicateSign::Negative)
                            .then_some(*triangle)
                    })
                })
                .ok_or(MeshError::Topology(
                    "internal-boundary trace has no right-side element",
                ))?;
            let mut sector = BTreeSet::from([seed]);
            let mut pending = vec![seed];
            while let Some(triangle_index) = pending.pop() {
                let triangle = self.triangles[triangle_index];
                for other in triangle
                    .vertices
                    .iter()
                    .copied()
                    .filter(|candidate| *candidate != vertex)
                {
                    let edge = edge_key(vertex, other);
                    if edge == previous_edge || edge == next_edge {
                        continue;
                    }
                    if let Some(sides) = self.adjacency.get(&edge) {
                        for (neighbor, _) in sides {
                            if *neighbor != triangle_index
                                && self.triangles[*neighbor].vertices.contains(&vertex)
                                && sector.insert(*neighbor)
                            {
                                pending.push(*neighbor);
                            }
                        }
                    }
                }
            }
            for triangle_index in sector {
                replacements
                    .entry(triangle_index)
                    .or_default()
                    .push((vertex, duplicates[&vertex]));
            }
        }
        for (triangle_index, replacements) in replacements {
            let mut triangle = self.triangles[triangle_index];
            for vertex in &mut triangle.vertices {
                if let Some((_, replacement)) = replacements
                    .iter()
                    .find(|(original, _)| *original == *vertex)
                {
                    *vertex = *replacement;
                }
            }
            self.replace_triangle(triangle_index, triangle);
        }

        let right_vertex = |local: usize| {
            let vertex = chain[local].0;
            duplicates.get(&vertex).copied().unwrap_or(vertex)
        };
        for local in 0..chain.len() - 1 {
            let middle = 0.5 * (chain[local].1 + chain[local + 1].1);
            self.add_boundary_edge(BoundaryEdge {
                vertices: [chain[local].0, chain[local + 1].0],
                label: label(CurveTraceSide::Left, middle)?,
                parameters: [chain[local].1, chain[local + 1].1],
            });
            self.add_boundary_edge(BoundaryEdge {
                vertices: [right_vertex(local + 1), right_vertex(local)],
                label: label(CurveTraceSide::Right, middle)?,
                parameters: [chain[local + 1].1, chain[local].1],
            });
        }
        let trace_triangles = chain
            .into_iter()
            .map(|(vertex, _)| vertex)
            .chain(duplicates.values().copied())
            .flat_map(|vertex| self.incident[vertex].iter().copied())
            .collect::<BTreeSet<_>>();
        for &triangle in &trace_triangles {
            let unchanged = self.triangles[triangle];
            self.replace_triangle(triangle, unchanged);
        }
        // The triangles the cut rewired, every one at the trace. The rest it
        // left as they were, and the mesh's last check reads every triangle's
        // orientation; checked here as well, each cut read the whole mesh,
        // 5.5 to 5.7 ms a slit at 88,000 nodes on the M1 Max (2026-12-06).
        if trace_triangles.iter().any(|triangle| {
            let [a, b, c] = self.triangle_points(self.triangles[*triangle]);
            orient2d(a, b, c) != PredicateSign::Positive
        }) {
            return Err(MeshError::Topology(
                "internal-boundary cut created a degenerate element",
            ));
        }
        Ok(())
    }

    /// Performs one bounded refinement insertion. Returns true when all quality
    /// targets are satisfied.
    fn refine_once(&mut self) -> Result<bool, MeshError> {
        let Some(&(_, triangle_index)) = self.bad_triangles.last() else {
            return Ok(true);
        };
        if self.vertices.len() >= self.options.max_vertices
            || self.triangles.len() + 2 > self.options.max_triangles
        {
            return Err(self.capacity_error());
        }
        let triangle = self.triangles[triangle_index];
        if self
            .repair_region
            .as_ref()
            .is_some_and(|region| triangle.vertices.iter().any(|i| !region[*i]))
        {
            return Err(MeshError::Topology(
                "quality repair reached the fixed patch boundary",
            ));
        }
        if triangle_index < self.frozen_triangles {
            self.drop_bad_triangle(triangle_index);
            return Ok(false);
        }
        let points = self.triangle_points(triangle);
        let centroid = (points[0] + points[1] + points[2]) / 3.0;
        // Each candidate is located by a walk from the element being refined,
        // once, and the location serves the checks below and the insertion.
        let mut candidate = centroid;
        let mut located = None;
        if let Some(point) = self.circumcenter(triangle) {
            let location = self.locate_from(triangle_index, point);
            let in_region = location.is_some_and(|(index, _)| {
                self.triangles[index].region == triangle.region
                    && self.repair_region.as_ref().is_none_or(|region| {
                        self.triangles[index].vertices.iter().all(|v| region[*v])
                    })
            });
            if in_region {
                candidate = point;
                located = location;
            }
        }
        if self.region_at(candidate) != Some(triangle.region) {
            candidate = centroid;
            located = None;
        }
        // Beside frozen triangles a circumcenter often falls outside the
        // cavity. Splitting such an element at its centroid instead only
        // breeds nested slivers along the median, so the element stays.
        if self.frozen_triangles > 0 && candidate == centroid {
            self.drop_bad_triangle(triangle_index);
            return Ok(false);
        }
        // Coincident two-faced traces are distinct topological vertices. A
        // circumcenter can land exactly on the opposite trace even though it is
        // unrelated to the element being refined; use the element centroid in
        // that ambiguous geometric case.
        for attempt in 0..8 {
            if !self.coincides_with_vertex(candidate) {
                break;
            }
            candidate = centroid.lerp(points[attempt % 3], 0.01 * (attempt + 1) as f64);
            located = None;
        }
        if self.coincides_with_vertex(candidate) {
            self.drop_bad_triangle(triangle_index);
            return Ok(false);
        }
        // A candidate on an edge shared with a frozen triangle would split
        // that triangle; the band accepts the element as it is instead.
        if self.frozen_triangles > 0 && located.is_none() {
            located = self.locate_from(triangle_index, candidate);
        }
        if self.frozen_triangles > 0
            && let Some((index, PolygonLocation::Boundary)) = located
        {
            let host = self.triangles[index];
            let frozen = (0..3).any(|corner| {
                let edge = [host.vertices[corner], host.vertices[(corner + 1) % 3]];
                on_segment(candidate, self.point(edge[0]), self.point(edge[1]))
                    && self.edge_touches_frozen(edge_key(edge[0], edge[1]))
            });
            if frozen {
                self.drop_bad_triangle(triangle_index);
                return Ok(false);
            }
        }
        if let Some(edge_index) = self.boundary_edges.iter().position(|edge| {
            if !self.boundary_relevant_to_region(edge.label, triangle.region) {
                return false;
            }
            let a = self.point(edge.vertices[0]);
            let b = self.point(edge.vertices[1]);
            (candidate - a).dot(candidate - b) < 0.0
        }) {
            if self.repair_region.as_ref().is_some_and(|region| {
                self.boundary_edges[edge_index]
                    .vertices
                    .iter()
                    .any(|v| !region[*v])
            }) {
                return Err(MeshError::Topology("boundary repair left the local patch"));
            }
            let encroached = self.boundary_edges[edge_index].vertices;
            let partner = self.paired_boundary_edge(edge_index);
            let frozen = self.edge_touches_frozen(edge_key(encroached[0], encroached[1]))
                || partner.is_some_and(|partner| {
                    let vertices = self.boundary_edges[partner].vertices;
                    self.edge_touches_frozen(edge_key(vertices[0], vertices[1]))
                });
            if frozen {
                self.drop_bad_triangle(triangle_index);
                return Ok(false);
            }
            self.split_boundary_paired(edge_index)?;
        } else {
            if located.is_none() {
                located = self.locate_from(triangle_index, candidate);
            }
            self.insert_located_point(candidate, located)?;
        }
        self.stats.refinement_insertions += 1;
        Ok(false)
    }

    /// Splits a boundary edge at its midpoint. The two sides of a separated
    /// span between two faces are distinct chains that must stay subdivided
    /// alike, so the partner edge splits at the same parameter with a
    /// coincident vertex.
    fn split_boundary_paired(&mut self, edge_index: usize) -> Result<(), MeshError> {
        let partner = self.paired_boundary_edge(edge_index);
        self.split_boundary(edge_index)?;
        if let Some(partner) = partner {
            let point = self.vertices[self.vertices.len() - 1].point;
            let edge = self.boundary_edges[partner];
            let parameter = (edge.parameters[0] + edge.parameters[1]) * 0.5;
            let vertex = self.add_vertex(
                point,
                Some(BoundaryPoint {
                    label: edge.label,
                    parameter,
                }),
            )?;
            self.split_boundary_at_vertex(partner, vertex, parameter)?;
        }
        Ok(())
    }

    /// The other side of a separated curve span covering the same parameter
    /// interval as boundary edge `index`, when both sides are meshed.
    fn paired_boundary_edge(&self, index: usize) -> Option<usize> {
        let edge = self.boundary_edges[index];
        let BoundaryLabel::Curve {
            curve,
            span,
            side,
            separated: true,
        } = edge.label
        else {
            return None;
        };
        let partner = BoundaryLabel::Curve {
            curve,
            span,
            side: side.opposite(),
            separated: true,
        };
        let interval = |parameters: [f64; 2]| {
            (
                parameters[0].min(parameters[1]),
                parameters[0].max(parameters[1]),
            )
        };
        let wanted = interval(edge.parameters);
        self.boundary_edges.iter().position(|candidate| {
            candidate.label == partner && interval(candidate.parameters) == wanted
        })
    }

    /// Leaves a triangle as it is: it is removed from the refinement queue
    /// without changing the mesh.
    fn drop_bad_triangle(&mut self, index: usize) {
        if let Some(score) = self.scores[index].take() {
            self.bad_triangles.remove(&(score, index));
        }
    }
}

/// A triangle's smallest angle and longest side. The smallest angle is the
/// one opposite the shortest side, so one angle is formed, by the law of
/// cosines and the portable `acos`: refinement ranks triangles by it, and the
/// platform's `acos`, a last bit apart between macOS and Linux, reordered
/// that ranking and meshed the same geometry differently.
fn triangle_quality_of(points: [Point2; 3]) -> MeshQuality {
    let sides = [
        (points[1] - points[2]).norm(),
        (points[2] - points[0]).norm(),
        (points[0] - points[1]).norm(),
    ];
    let shortest = (0..3)
        .min_by(|a, b| sides[*a].total_cmp(&sides[*b]))
        .expect("three sides");
    let (opposite, adjacent_a, adjacent_b) = (
        sides[shortest],
        sides[(shortest + 1) % 3],
        sides[(shortest + 2) % 3],
    );
    let cosine = ((adjacent_a * adjacent_a + adjacent_b * adjacent_b - opposite * opposite)
        / (2.0 * adjacent_a * adjacent_b))
        .clamp(-1.0, 1.0);
    let angle = crate::portable_acos(cosine).to_degrees();
    MeshQuality {
        // A triangle with every corner at one point has no angle to rank.
        minimum_angle_degrees: if angle.is_nan() { f64::INFINITY } else { angle },
        maximum_edge_length: sides.into_iter().fold(0.0, f64::max),
    }
}

fn valid_options(options: MeshingOptions) -> bool {
    options.curve_tolerance.is_finite()
        && options.curve_tolerance > 0.0
        && options.curve_tolerance <= WORLD_TOLERANCE * 10.0
        && options.target_edge_length.is_finite()
        && options.target_edge_length > options.curve_tolerance * 4.0
        && options.minimum_angle_degrees.is_finite()
        && (0.0..30.0).contains(&options.minimum_angle_degrees)
        && options.max_vertices >= 16
        && options.max_triangles >= 16
        && options.max_refinement_steps > 0
}

struct BridgeSearch {
    polygon: Vec<usize>,
    holes: Vec<Vec<usize>>,
    hole: usize,
    domain: usize,
    region: RegionId,
    outer_index: usize,
    hole_index: usize,
    best: Option<(f64, usize, usize)>,
    visibility: Option<(u8, usize, f64)>,
    seeding: bool,
    testing_seed: bool,
}

struct EarSearch {
    polygon: Vec<usize>,
    domain: usize,
    region: RegionId,
    index: usize,
    degenerate_pass: bool,
    stage: EarStage,
}

enum EarStage {
    Start,
    Diagonal(usize),
    Contains(usize),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertex's triangles answer as the `BTreeSet` they replace: in
    /// ascending order whatever order they came in, each once, the least
    /// first, a removal of one never held changing nothing, and past the
    /// eight held inline too.
    #[test]
    fn a_vertexs_triangles_answer_as_the_ordered_set() {
        let mut held = IncidentTriangles::default();
        let mut set = BTreeSet::new();
        let arrivals = [9, 3, 14, 3, 0, 27, 11, 9, 5, 21, 2, 30, 8];
        for triangle in arrivals {
            held.insert(triangle);
            set.insert(triangle);
            assert!(held.iter().eq(set.iter()), "after {triangle} came");
            assert_eq!(held.first(), set.first());
        }
        for triangle in [3, 4, 30, 0, 30, 21] {
            held.remove(&triangle);
            set.remove(&triangle);
            assert!((&held).into_iter().eq(set.iter()), "after {triangle} left");
            assert_eq!(held.first(), set.first());
        }
        for triangle in set.clone() {
            held.remove(&triangle);
        }
        assert!(held.is_empty() && held.first().is_none());
    }

    /// The scan takes the flippable crossing least in key order, the one the
    /// ordered map's walk met first, whatever order the hash map holds its
    /// edges in: on a lattice, a segment across many of its edges.
    #[test]
    fn the_crossing_scan_takes_the_least_key() {
        let mut b = MeshBuilder::new(MeshingOptions::default());
        let n = 6;
        for y in 0..=n {
            for x in 0..=n {
                let at = |i: usize| -1.0 + 2.0 * i as f64 / n as f64;
                b.add_vertex(Point2::new(at(x), at(y)), None).unwrap();
            }
        }
        let vertex = |x: usize, y: usize| y * (n + 1) + x;
        for y in 0..n {
            for x in 0..n {
                for corners in [
                    [vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1)],
                    [vertex(x, y), vertex(x + 1, y + 1), vertex(x, y + 1)],
                ] {
                    b.push_triangle(b.ccw_triangle(corners, BACKGROUND_REGION).unwrap())
                        .unwrap();
                }
            }
        }
        for requested in [[vertex(0, 1), vertex(n, 4)], [vertex(n, 0), vertex(0, 5)]] {
            let ordered = b.adjacency.keys().copied().collect::<BTreeSet<_>>();
            let crossings = ordered
                .iter()
                .filter(|edge| b.flippable_crossing(requested, edge))
                .copied()
                .collect::<Vec<_>>();
            assert!(crossings.len() > 4, "{crossings:?}");
            assert_eq!(
                b.crossing_by_scan(requested),
                crossings.first().copied(),
                "{requested:?} crosses {crossings:?}"
            );
        }
    }

    /// A constraint's points go in the same with the vertex grid as by the
    /// scans: on a lattice edge and a diagonal, where the walk ends on an
    /// edge shared by two triangles, inside one far from the walk's start,
    /// on an existing vertex, and beside a free vertex that moves onto it.
    /// Binned, a polygon locates every point as the walk over all its edges
    /// does: its vertices, its edges' midpoints and quarters, points a hair
    /// and an ulp beside each vertex, and points scattered over and around
    /// it, for a box, a comb of long horizontal teeth on short edges, a
    /// star, a slit walked out and back, and a polygon of no height.
    #[test]
    fn binned_polygons_locate_points_as_the_full_walk_does() {
        let point = |x: f64, y: f64| Point2::new(x, y);
        let mut comb = vec![point(0.0, 0.0), point(4.0, 0.0)];
        for tooth in 0..12 {
            let y = 0.25 + f64::from(tooth) * 0.3;
            comb.extend([
                point(4.0, y),
                point(1.0, y),
                point(1.0, y + 0.1),
                point(4.0, y + 0.1),
            ]);
        }
        comb.push(point(0.0, 4.0));
        let star = (0..40)
            .map(|corner| {
                let angle = f64::from(corner) * std::f64::consts::TAU / 40.0;
                let radius = if corner % 2 == 0 { 1.0 } else { 0.45 };
                point(radius * angle.cos(), radius * angle.sin())
            })
            .collect::<Vec<_>>();
        let polygons = [
            vec![
                point(0.0, 0.0),
                point(2.0, 0.0),
                point(2.0, 1.0),
                point(0.0, 1.0),
            ],
            comb,
            star,
            vec![
                point(0.0, 0.0),
                point(2.0, 0.0),
                point(2.0, 2.0),
                point(1.0, 2.0),
                point(1.0, 1.0),
                point(1.0, 2.0),
                point(0.0, 2.0),
            ],
            vec![point(0.0, 0.0), point(1.0, 0.0), point(2.0, 0.0)],
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut outcomes = [0_usize; 3];
        for polygon in &polygons {
            let binned = BinnedPolygon::new(polygon);
            let low = polygon
                .iter()
                .fold(point(f64::INFINITY, f64::INFINITY), |low, p| {
                    point(low.x.min(p.x), low.y.min(p.y))
                });
            let high = polygon
                .iter()
                .fold(point(f64::NEG_INFINITY, f64::NEG_INFINITY), |high, p| {
                    point(high.x.max(p.x), high.y.max(p.y))
                });
            let mut points = vec![];
            for (index, a) in polygon.iter().enumerate() {
                let b = polygon[(index + 1) % polygon.len()];
                points.extend([*a, a.lerp(b, 0.5), a.lerp(b, 0.25)]);
                for step in [1e-12, -1e-12] {
                    points.extend([point(a.x + step, a.y), point(a.x, a.y + step)]);
                }
                points.extend([
                    point(a.x, f64::from_bits(a.y.to_bits() + 1)),
                    point(a.x, a.y.next_down()),
                ]);
            }
            for _ in 0..4_000 {
                points.push(point(
                    low.x - 0.5 + (high.x - low.x + 1.0) * unit(),
                    low.y - 0.5 + (high.y - low.y + 1.0) * unit(),
                ));
            }
            for at in points {
                let expected = locate_in_polygon(at, polygon);
                assert_eq!(
                    binned.locate(at),
                    expected,
                    "binned and full walks disagree at {at:?}"
                );
                outcomes[expected as usize] += 1;
            }
        }
        assert!(outcomes.iter().all(|count| *count > 0), "{outcomes:?}");
    }

    /// The walk answers as the scan does inside a triangle and on an edge,
    /// and gives up at a vertex, where the scan's lowest incident triangle is
    /// not the edge's, and outside the mesh; the located lookup scans then.
    #[test]
    fn the_refinement_walk_answers_as_the_scan_or_gives_up() {
        let mut b = MeshBuilder::new(MeshingOptions::default());
        let n = 4;
        for y in 0..=n {
            for x in 0..=n {
                let at = |i: usize| -1.0 + 2.0 * i as f64 / n as f64;
                b.add_vertex(Point2::new(at(x), at(y)), None).unwrap();
            }
        }
        let vertex = |x: usize, y: usize| y * (n + 1) + x;
        for y in 0..n {
            for x in 0..n {
                for corners in [
                    [vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1)],
                    [vertex(x, y), vertex(x + 1, y + 1), vertex(x, y + 1)],
                ] {
                    b.push_triangle(b.ccw_triangle(corners, BACKGROUND_REGION).unwrap())
                        .unwrap();
                }
            }
        }
        let far = b.triangles.len() - 1;
        let inside = Point2::new(-0.9, -0.95);
        let on_edge = Point2::new(-0.5, -0.9);
        let at_vertex = Point2::new(-0.5, -0.5);
        let outside = Point2::new(1.5, 0.0);
        assert!(matches!(
            b.walk_from(far, inside),
            Some((_, PolygonLocation::Inside))
        ));
        assert_eq!(b.walk_from(far, inside), b.containing_triangle(inside));
        assert!(matches!(
            b.walk_from(far, on_edge),
            Some((_, PolygonLocation::Boundary))
        ));
        assert_eq!(b.walk_from(far, on_edge), b.containing_triangle(on_edge));
        assert_eq!(b.walk_from(far, at_vertex), None);
        assert_eq!(
            b.locate_from(far, at_vertex),
            b.containing_triangle(at_vertex)
        );
        assert_eq!(b.locate_from(far, outside), None);
        assert_eq!(b.stats.location_scans, 2);
        assert_eq!(b.locate_from(far, inside), b.containing_triangle(inside));
        assert_eq!(b.stats.location_scans, 2);
    }

    #[test]
    fn constraint_points_go_in_alike_with_and_without_the_vertex_grid() {
        let lattice = || {
            let mut b = MeshBuilder::new(MeshingOptions::default());
            let n = 8;
            for y in 0..=n {
                for x in 0..=n {
                    let at = |i: usize| -1.0 + 2.0 * i as f64 / n as f64;
                    b.add_vertex(Point2::new(at(x), at(y)), None).unwrap();
                }
            }
            let vertex = |x: usize, y: usize| y * (n + 1) + x;
            for y in 0..n {
                for x in 0..n {
                    for corners in [
                        [vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1)],
                        [vertex(x, y), vertex(x + 1, y + 1), vertex(x, y + 1)],
                    ] {
                        b.push_triangle(b.ccw_triangle(corners, BACKGROUND_REGION).unwrap())
                            .unwrap();
                    }
                }
            }
            b.constraint_target_regions.push(BACKGROUND_REGION);
            b.internal_chains.push(vec![]);
            b
        };
        let points = [
            Point2::new(0.125, 0.0),
            Point2::new(0.375, 0.375),
            Point2::new(-0.9, 0.85),
            Point2::new(0.5, 0.5),
            Point2::new(0.28, -0.48),
            Point2::new(0.6, 0.35),
        ];
        let insert = |grid: bool| {
            let mut b = lattice();
            if grid {
                b.begin_constraint_points();
            }
            let inserted = points
                .iter()
                .map(|point| b.insert_constraint_point(0, *point).unwrap())
                .collect::<Vec<_>>();
            b.end_constraint_points();
            (inserted, b)
        };
        let (with_grid, gridded) = insert(true);
        let (by_scan, scanned) = insert(false);
        assert_eq!(with_grid, by_scan);
        assert_eq!(gridded.triangles, scanned.triangles);
        assert_eq!(
            gridded
                .vertices
                .iter()
                .map(|vertex| vertex.point)
                .collect::<Vec<_>>(),
            scanned
                .vertices
                .iter()
                .map(|vertex| vertex.point)
                .collect::<Vec<_>>()
        );
        // The vertex at (0.5, 0.5) is reused and the one at (0.25, -0.5) moved.
        assert_eq!(with_grid[3], 6 * 9 + 6);
        assert_eq!(with_grid[4], 2 * 9 + 5);
        assert_eq!(gridded.vertices.len(), 81 + 4);
        for triangle in &gridded.triangles {
            let [a, b, c] = gridded.triangle_points(*triangle);
            assert_eq!(orient2d(a, b, c), PredicateSign::Positive);
        }
    }
}
