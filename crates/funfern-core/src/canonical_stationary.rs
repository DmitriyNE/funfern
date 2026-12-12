//! The stationary part of a complementary flux, solved for cooperatively.
//!
//! A flux splits into the flux of a potential, which moves the field, and a
//! part `C^T W J` takes to no force, which never moves and never leaves: no
//! wall absorbs it and the grid filter keeps it on purpose. A fixed
//! generation started from rest holds none, since its flux only ever grows by
//! `C u`. A handoff makes some: its L2 projection carries each old element's
//! flux onto the new elements, and on one that straddles old elements, as an
//! adaptive refinement's edge flips and every remesh leave, the projection of
//! a potential's flux is the flux of no potential the new mesh can hold
//! (2026-11-03). Being inert, the part is the same at every step of its
//! generation, so it can be found from any readback and taken away whenever
//! that lands, and taking it away changes nothing of how the field moves.
//!
//! [`CanonicalWaveOperator::stationary_complementary_component`] is the
//! oracle: it solves the same system in one call, unpreconditioned, to
//! `2e-12`. This job assembles the same operator, `C^T W J C`, from its
//! element matrices and takes it through conjugate gradients preconditioned
//! by a smoothed-aggregation V-cycle ([`crate::multigrid`]), in paced units.

use crate::multigrid::{Multigrid, SparseRows};
use crate::pace::{Pace, Stepped, UNIT_ITEMS};
use crate::{CanonicalWaveOperator, LinearConstitutiveSample, Point2, SymmetricTensor2, WaveError};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Where the solve stops: the residual of the potential's equation against
/// the flux's own force. Measured on the default box at the smallest element
/// adaptation allows, 45,203 triangles, `1e-4` already left 1e-8 of the
/// stationary energy behind and `1e-6` 1e-12, in 1,224 and 1,665 iterations.
/// What the solve leaves is the flux of a potential, and moves: at `1e-6`,
/// taken away after a handoff, it moved the box's field 4e-7 off its course
/// over 400 steps, under the f32 device's own departure from the f64
/// reference.
///
/// That is an isotropic medium's. What a residual leaves behind is bounded
/// by its square times the operator's condition number, which anisotropy
/// multiplies: at `1e-6` the box at axis ratios of 1e4 to 1e6, a tensor's
/// eigenvalues 1e8 to 1e12 apart, left 1e-7 to 5e-5 of a potential's flux
/// behind as stationary (C8.1, 2026-11-10). A job divides this by the root
/// of the largest axis ratio its medium has, up to `TIGHTENED_TO_AXIS_RATIO`.
/// At 1e4 the box then left 2e-13 at edge 0.1 and 7e-14 at 0.025.
pub const STATIONARY_FLUX_TOLERANCE: f64 = 1.0e-6;

/// The axis ratio past which the tolerance tightens no further. At 1e6 the
/// box held 4.8e-10 of its flux stationary at edge 0.1 and 1.4e-10 at 0.05
/// at any tolerance from `3e-9` to `1e-10`, a stationary part the run's own
/// rounding made rather than the solve's; at edge 0.025 `1e-9` did not
/// converge in four times the node count, where `1e-8` took 2.74 times it
/// and left 3e-8 (C8.1, 2026-11-10).
const TIGHTENED_TO_AXIS_RATIO: f64 = 1.0e4;

/// What a [`CanonicalStationaryFluxJob`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalStationaryFlux {
    /// The stationary part, sample by sample.
    pub stationary: Vec<Point2>,
    /// The part's stored energy, and the whole flux's.
    pub energy: f64,
    pub flux_energy: f64,
    pub iterations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The element matrices, the system they sum to, and the flux's force.
    Gather,
    /// The multigrid hierarchy over the system.
    Coarsen,
    Solve,
    Finish,
    Done,
}

impl Phase {
    const ALL: [Self; 5] = [
        Self::Gather,
        Self::Coarsen,
        Self::Solve,
        Self::Finish,
        Self::Done,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Gather => "Gathering the flux's force",
            Self::Coarsen => "Coarsening the flux's system",
            Self::Solve => "Solving for the flux's potential",
            Self::Finish => "Separating the stationary flux",
            Self::Done => "Finished",
        }
    }
}

/// Where the solve stands, as the job reads it between units.
#[derive(Debug, Default)]
struct Progress {
    phase: AtomicU8,
    iterations: AtomicUsize,
}

impl Progress {
    fn enter(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Relaxed);
    }
}

/// Finds the stationary part of a complementary flux on `operator`, a paced
/// unit at a time.
pub struct CanonicalStationaryFluxJob {
    solve: Stepped<Result<CanonicalStationaryFlux, WaveError>>,
    progress: Arc<Progress>,
    tolerance: f64,
    limit: usize,
}

impl CanonicalStationaryFluxJob {
    pub fn new(operator: Arc<CanonicalWaveOperator>, flux: Vec<Point2>) -> Result<Self, WaveError> {
        if flux.len() != operator.complementary_degrees_of_freedom()
            || flux.iter().any(|value| !value.finite())
        {
            return Err(WaveError::InvalidState);
        }
        let nodes = operator.degrees_of_freedom();
        // Under Jacobi's diagonal, conjugate gradients took some square root
        // of the condition number, which grows as the mesh's node count
        // does: 1,665 iterations on 136,131 nodes. Twenty of that root and a
        // floor were far past it on an isotropic medium and an even mesh,
        // but not on an anisotropic one or a graded one: the box at axis
        // ratio 64 took 4,233 on 5,485 nodes, at 1e4 45,279 on 21,931, and a
        // channel 3e-4 wide past the root's 2,980 (C8.1, 2026-11-10). At the
        // tolerance anisotropy tightens to, the box at axis ratio 1e4 took
        // 2.73 times the node count at edge 0.05 and 3.30 at 0.025, 87,451
        // nodes, and four times it bounded every mesh measured. The
        // multigrid cycle takes tens on an isotropic medium at any size, but
        // aggregation by the strength of a coupling misreads a medium
        // rotated off the mesh's lines, and the box at 1e4 still took a
        // third of its node count (2026-12-12): the limit stays.
        let limit = (20 * (nodes as f64).sqrt().ceil() as usize + 1_000).max(4 * nodes);
        // A medium's axis ratio is the root of its tensor's eigenvalue ratio.
        let axis_ratio = operator
            .constitutive_samples()
            .iter()
            .map(|sample| eigenvalue_ratio(sample.complementary_inverse))
            .fold(1.0, f64::max)
            .sqrt();
        let tolerance = STATIONARY_FLUX_TOLERANCE / axis_ratio.min(TIGHTENED_TO_AXIS_RATIO).sqrt();
        let progress = Arc::new(Progress::default());
        let solve = Stepped::new({
            let progress = Arc::clone(&progress);
            async move {
                let pace = Pace::default();
                stationary_part(&operator, &flux, tolerance, limit, &progress, &pace).await
            }
        });
        Ok(Self {
            solve,
            progress,
            tolerance,
            limit,
        })
    }

    pub fn phase(&self) -> &'static str {
        Phase::ALL[usize::from(self.progress.phase.load(Ordering::Relaxed))].label()
    }

    /// The residual the solve stops at, against the flux's force.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The iterations the solve may take.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// The iterations the solve has taken.
    pub fn iterations(&self) -> usize {
        self.progress.iterations.load(Ordering::Relaxed)
    }

    /// Runs up to `budget` of the solve's units, one at least, each about
    /// [`crate::pace::UNIT_ITEMS`] products: 0.2 to 0.35 ms on average on
    /// the M1 Max at 85,826 nodes, none past 1.8 (2026-12-12). Its result
    /// once, when it ends, and nothing after.
    pub fn advance(&mut self, budget: usize) -> Option<Result<CanonicalStationaryFlux, WaveError>> {
        for _ in 0..budget.max(1) {
            if let Some(found) = self.solve.step() {
                self.progress.enter(Phase::Done);
                return Some(found);
            }
            if self.solve.spent() {
                return None;
            }
        }
        None
    }
}

const SAMPLES: usize = 6;
const LOCAL_NODES: usize = 7;

async fn stationary_part(
    operator: &CanonicalWaveOperator,
    flux: &[Point2],
    tolerance: f64,
    limit: usize,
    progress: &Progress,
    pace: &Pace,
) -> Result<CanonicalStationaryFlux, WaveError> {
    let (matrix, mut residual) = gathered(operator, flux, pace).await;
    let labels = operator.component_labels();
    let components = operator.component_count();
    project_component_means(&mut residual, labels, components);
    let force_norm = dot(&residual, &residual).sqrt();
    if !force_norm.is_finite() {
        return Err(WaveError::InvalidState);
    }
    let nodes = residual.len();
    let mut potential = vec![0.0; nodes];
    let mut iterations = 0;
    if force_norm > 0.0 {
        progress.enter(Phase::Coarsen);
        let mut multigrid = Multigrid::new(matrix, pace).await;
        progress.enter(Phase::Solve);
        let mut preconditioned = vec![0.0; nodes];
        multigrid
            .precondition(&residual, &mut preconditioned, pace)
            .await;
        project_component_means(&mut preconditioned, labels, components);
        let mut direction = preconditioned.clone();
        let mut residual_dot = dot(&residual, &preconditioned);
        let mut product = vec![0.0; nodes];
        loop {
            multigrid
                .matrix()
                .apply(&direction, &mut product, pace)
                .await;
            let curvature = dot(&direction, &product);
            if !curvature.is_finite() || curvature <= 0.0 {
                return Err(WaveError::InvalidState);
            }
            let step = residual_dot / curvature;
            for (((potential, residual), direction), product) in potential
                .iter_mut()
                .zip(&mut residual)
                .zip(&direction)
                .zip(&product)
            {
                *potential += step * direction;
                *residual -= step * product;
            }
            project_component_means(&mut residual, labels, components);
            iterations += 1;
            progress.iterations.store(iterations, Ordering::Relaxed);
            let remaining = dot(&residual, &residual).sqrt();
            if !remaining.is_finite() {
                return Err(WaveError::InvalidState);
            }
            if remaining <= tolerance * force_norm {
                break;
            }
            if iterations >= limit {
                return Err(WaveError::NotConverged {
                    solve: "solve for the flux's potential",
                    limit,
                });
            }
            pace.tick(4 * nodes).await;
            multigrid
                .precondition(&residual, &mut preconditioned, pace)
                .await;
            project_component_means(&mut preconditioned, labels, components);
            let next = dot(&residual, &preconditioned);
            let ratio = next / residual_dot;
            residual_dot = next;
            for (direction, preconditioned) in direction.iter_mut().zip(&preconditioned) {
                *direction = preconditioned + ratio * *direction;
            }
            pace.tick(3 * nodes).await;
        }
    }
    progress.enter(Phase::Finish);
    pace.tick(UNIT_ITEMS).await;
    separated(operator, flux, &potential, iterations, pace).await
}

/// The system's matrix, `C^T W J C` summed from each element's, and the
/// flux's force, as [`CanonicalWaveOperator::force`] gathers it.
async fn gathered(
    operator: &CanonicalWaveOperator,
    flux: &[Point2],
    pace: &Pace,
) -> (SparseRows, Vec<f64>) {
    let orientation = operator.orientation();
    let elements = operator.element_nodes();
    let samples = operator.constitutive_samples();
    let mut force = vec![0.0; operator.degrees_of_freedom()];
    let mut matrices = Vec::with_capacity(elements.len());
    for (element, nodes) in elements.iter().enumerate() {
        let mut matrix = [[0.0; LOCAL_NODES]; LOCAL_NODES];
        for index in element * SAMPLES..(element + 1) * SAMPLES {
            let sample = &samples[index];
            let curls = sample.curls();
            let field = sample.complementary_inverse.apply(flux[index]);
            for (local, node) in nodes.iter().enumerate() {
                force[*node as usize] +=
                    orientation * sample.integration_weight * curls[local].dot(field);
                // The orientation enters twice and squares away.
                let image = sample.complementary_inverse.apply(curls[local]);
                for other in 0..=local {
                    matrix[local][other] += sample.integration_weight * curls[other].dot(image);
                }
            }
        }
        for local in 1..LOCAL_NODES {
            let (above, below) = matrix.split_at_mut(local);
            for (row, value) in above.iter_mut().zip(below[0]) {
                row[local] = value;
            }
        }
        matrices.push(matrix);
        pace.tick(SAMPLES * LOCAL_NODES * LOCAL_NODES).await;
    }
    let matrix = SparseRows::assembled(force.len(), elements, &matrices, pace).await;
    (matrix, force)
}

/// The flux less the potential's, and the two energies, an element's
/// samples at a time.
async fn separated(
    operator: &CanonicalWaveOperator,
    flux: &[Point2],
    potential: &[f64],
    iterations: usize,
    pace: &Pace,
) -> Result<CanonicalStationaryFlux, WaveError> {
    let energy_of = |sample: &LinearConstitutiveSample, value: Point2| {
        0.5 * sample.integration_weight * value.dot(sample.complementary_inverse.apply(value))
    };
    let samples = operator.constitutive_samples();
    let mut stationary = Vec::with_capacity(flux.len());
    let (mut energy, mut flux_energy) = (0.0, 0.0);
    for (index, (sample, value)) in samples.iter().zip(flux).enumerate() {
        let part = *value - operator.compatible_flux_at(potential, index);
        if !part.finite() {
            return Err(WaveError::InvalidState);
        }
        energy += energy_of(sample, part);
        flux_energy += energy_of(sample, *value);
        stationary.push(part);
        if index % SAMPLES == SAMPLES - 1 {
            pace.tick(SAMPLES * 2 * LOCAL_NODES).await;
        }
    }
    let found = CanonicalStationaryFlux {
        energy,
        flux_energy,
        stationary,
        iterations,
    };
    if !found.energy.is_finite() || !found.flux_energy.is_finite() {
        return Err(WaveError::InvalidState);
    }
    Ok(found)
}

/// A symmetric positive tensor's largest eigenvalue over its smallest, as
/// the largest's square over the determinant, which has no cancellation:
/// exactly 1 for an isotropic one.
fn eigenvalue_ratio(tensor: SymmetricTensor2) -> f64 {
    let largest = tensor.eigenvalues()[1];
    (largest * largest / tensor.determinant()).max(1.0)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

/// Each connected component's mean taken out, as the oracle's solve does:
/// the potential is free by a constant on each, and the force of any flux
/// sums to nothing over one but for rounding.
fn project_component_means(values: &mut [f64], labels: &[u32], count: usize) {
    let mut sums = vec![0.0; count];
    let mut sizes = vec![0usize; count];
    for (value, label) in values.iter().zip(labels) {
        sums[*label as usize] += value;
        sizes[*label as usize] += 1;
    }
    for (value, label) in values.iter_mut().zip(labels) {
        *value -= sums[*label as usize] / sizes[*label as usize] as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pace::finish;
    use crate::test_scenes::*;
    use crate::{MeshingOptions, OuterBoundaryCondition, TopologyWaveModel};

    fn operator(edge: f64) -> Arc<CanonicalWaveOperator> {
        let scene = initial();
        let mesh = meshed(
            &scene,
            7,
            MeshingOptions {
                target_edge_length: edge,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::FirstOrderOutgoing).unwrap();
        Arc::new(
            CanonicalWaveOperator::compile(
                &mesh,
                &scalar,
                TopologyWaveModel::from_topology_scene(&scene),
                7,
            )
            .unwrap(),
        )
    }

    fn smooth(operator: &CanonicalWaveOperator) -> Vec<Point2> {
        operator
            .constitutive_samples()
            .iter()
            .map(|sample| {
                let p = sample.point;
                Point2::new(
                    (5.0 * p.x).sin() * (3.0 * p.y).cos(),
                    (4.0 * p.y).sin() + p.x,
                )
            })
            .collect()
    }

    fn solved(
        operator: &Arc<CanonicalWaveOperator>,
        flux: Vec<Point2>,
        budget: usize,
    ) -> CanonicalStationaryFlux {
        let mut job = CanonicalStationaryFluxJob::new(operator.clone(), flux).unwrap();
        loop {
            if let Some(found) = job.advance(budget) {
                return found.unwrap();
            }
        }
    }

    fn energy(operator: &CanonicalWaveOperator, flux: &[Point2]) -> f64 {
        operator
            .constitutive_samples()
            .iter()
            .zip(flux)
            .map(|(sample, value)| {
                0.5 * sample.integration_weight
                    * value.dot(sample.complementary_inverse.apply(*value))
            })
            .sum()
    }

    /// The job's stationary part is the oracle's, to what the tolerance
    /// leaves, whatever slices it is taken in: a third of a smooth field's
    /// energy here, found to 1e-12 of it.
    #[test]
    fn the_stationary_flux_is_the_oracles_in_any_slices() {
        let operator = operator(0.1);
        let flux = smooth(&operator);
        let exact = operator.stationary_complementary_component(&flux).unwrap();
        let whole = solved(&operator, flux.clone(), usize::MAX);
        let sliced = solved(&operator, flux.clone(), 3);
        assert_eq!(whole, sliced, "the slices changed the answer");
        let share = whole.energy / whole.flux_energy;
        assert!((0.1..0.9).contains(&share), "a stationary share of {share}");
        let gap = whole
            .stationary
            .iter()
            .zip(&exact)
            .map(|(found, exact)| *found - *exact)
            .collect::<Vec<_>>();
        let left = energy(&operator, &gap) / energy(&operator, &exact);
        assert!(
            left < 1.0e-10,
            "the job is {left:e} of the oracle's part off it"
        );
        assert_eq!(whole.energy, energy(&operator, &whole.stationary));
    }

    /// The flux of a potential has no stationary part, and a stationary
    /// part has nothing but: what the job finds is the whole of it, and it
    /// pushes no node.
    #[test]
    fn a_potentials_flux_is_kept_and_a_stationary_one_found_whole() {
        let operator = operator(0.1);
        let potential = operator
            .node_points()
            .iter()
            .map(|point| (3.0 * point.x).sin() + 0.4 * point.y * point.y)
            .collect::<Vec<_>>();
        let compatible = operator.compatible_flux(&potential).unwrap();
        let found = solved(&operator, compatible.clone(), usize::MAX);
        assert!(
            found.energy < 1.0e-12 * found.flux_energy,
            "a potential's flux was {:e} stationary",
            found.energy / found.flux_energy
        );

        let stationary = operator
            .stationary_complementary_component(&smooth(&operator))
            .unwrap();
        let found = solved(&operator, stationary.clone(), usize::MAX);
        let kept = found.energy / energy(&operator, &stationary);
        assert!(
            (kept - 1.0).abs() < 1.0e-9,
            "found {kept} of a stationary part"
        );
        let force = operator.force(&found.stationary).unwrap();
        let pushed = force.iter().map(|value| value * value).sum::<f64>().sqrt();
        let scale = operator
            .force(&smooth(&operator))
            .unwrap()
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        assert!(pushed < 1.0e-9 * scale, "the part found pushes {pushed:e}");
    }

    /// On the default box at 32,914 nodes the hierarchy coarsens to 3,961,
    /// 402 and 45 unknowns, and the solve takes 18 iterations, where Jacobi
    /// took hundreds and a cycle without coarse grids does; it finds the
    /// oracle's part to 4e-14 of it, alike in one call and a unit at a time
    /// (2026-12-12).
    #[test]
    fn the_cycle_keeps_the_solve_to_tens_of_iterations() {
        let operator = operator(0.04);
        let pace = Pace::default();
        let flux = smooth(&operator);
        let grids = finish(Multigrid::new(
            finish(gathered(&operator, &flux, &pace)).0,
            &pace,
        ))
        .sizes();
        let whole = solved(&operator, flux.clone(), usize::MAX);
        assert!(
            whole.iterations <= 30,
            "{} iterations on grids of {grids:?} unknowns",
            whole.iterations
        );
        assert!(grids.len() >= 3, "grids of {grids:?} unknowns");
        let sliced = solved(&operator, flux.clone(), 1);
        assert_eq!(whole, sliced, "the units changed the answer");
        let exact = operator.stationary_complementary_component(&flux).unwrap();
        let gap = whole
            .stationary
            .iter()
            .zip(&exact)
            .map(|(found, exact)| *found - *exact)
            .collect::<Vec<_>>();
        let left = energy(&operator, &gap) / energy(&operator, &exact);
        assert!(
            left < 1.0e-10,
            "the job is {left:e} of the oracle's part off it"
        );
    }

    #[test]
    fn a_flux_of_the_wrong_shape_is_refused() {
        let operator = operator(0.2);
        let mut flux = smooth(&operator);
        flux.pop();
        assert!(CanonicalStationaryFluxJob::new(operator.clone(), flux).is_err());
        let mut flux = smooth(&operator);
        flux[0].x = f64::NAN;
        assert!(CanonicalStationaryFluxJob::new(operator, flux).is_err());
    }
}
