//! Automatic mesh adaptation's decisions, apart from when they are made:
//! what an estimate of the running field is asked, what its answer decides,
//! what an adaptation transaction is asked to do, and the history those
//! decisions keep from one estimate to the next. The frame loop (`ui::amr`)
//! schedules this work across frames and a worker thread, and keeps it off
//! a mesh that changed underneath it; a test drives it by hand, estimate by
//! estimate, on a run stepped on the CPU (AMR-01 to AMR-04 of
//! `docs/spikes/funfern-testing-campaign-plan.md`, section 6l).

use crate::document::{AdaptationSettings, PresentationSettings};
use crate::topology_runtime::{PreparedTopology, TopologyRuntime};
use funfern_core::pace::{Pace, Stepped, UNIT_ITEMS};
use funfern_core::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Below one percent of the experiment's meaningful amplitude, automatic exposure is
/// more likely to reveal the slowly decaying numerical tail than useful wave
/// content. The saved-scene drain fixture plateaus at roughly 0.2--0.3% even
/// with resident damping, so the former 0.1% floor still normalized that tail.
pub const PRESENTATION_QUIET_AMPLITUDE_RATIO: f64 = 1.0e-2;
/// Energy is quadratic in amplitude. AMR's relative residual becomes dormant
/// below the energy counterpart of the presentation floor.
pub const DORMANT_ENERGY_RATIO: f64 =
    PRESENTATION_QUIET_AMPLITUDE_RATIO * PRESENTATION_QUIET_AMPLITUDE_RATIO;
/// The share of the experiment's peak energy a field's error is measured
/// against once it holds less. Below it the error a target allows stops
/// shrinking with the field: what a draining field leaves, divided by its
/// vanishing energy, read up to 0.27 against the 0.12 target as the ring at
/// a tenth of the speed faded from 1e-3 to 1e-4 of its peak, and refined 512
/// splits at every estimate until the field went dormant (AMR-02,
/// 2026-11-05).
pub const AMR_ERROR_FLOOR_RATIO: f64 = 1.0e-2;
/// Coarsening starts only well below the requested global error. The interval
/// between this threshold and the target is the controller's global deadband:
/// an estimate wobbling near the target cannot alternate the mesh direction.
pub const AMR_COARSEN_GLOBAL_RATIO: f64 = 0.65;
/// An edge must be substantially shorter than its requested size before it may
/// be collapsed. This is below half the 1.05 refinement threshold, so an edge
/// split just above that threshold is not immediately eligible for reversal.
pub const AMR_COARSEN_EDGE_RATIO: f64 = 0.45;
/// A vertex changed by one transaction must survive the immediately following
/// generation. Together with the size deadband this prevents split/collapse
/// ping-pong when a moving wave nudges a target across a threshold.
pub const AMR_TOPOLOGY_COOLDOWN_GENERATIONS: u64 = 2;
/// Estimates in a row that must ask to coarsen before a coarsening runs: one
/// taken just after a wave has passed may read a field the next one no
/// longer sees.
pub const AMR_COARSEN_CONFIRMATIONS: u8 = 2;
/// The most estimates a coarsening waits after the last refused one. Each
/// refusal in a row doubles the wait from two, to this, some 24 s at the
/// estimates' cadence at speed one: a mesh refined for a source whose
/// frequency was then halved kept 450 to 500 candidates the mesher refused,
/// shifting with the field faster than [`RefusedCoarsening`] gathered them,
/// and asked at every second estimate again (AMR-04, 2026-11-05).
pub const AMR_COARSEN_BACKOFF_ESTIMATES: u32 = 32;
/// The fewest solver steps between the snapshots of two estimates.
pub const AMR_ESTIMATE_STEPS: u64 = 8;
/// The fewest wall-clock seconds between the starts of two estimates, which
/// at a simulation speed of one is as many simulated seconds.
pub const AMR_ESTIMATE_SECONDS: f64 = 0.75;
/// How many times over the field's reach ([`FieldReach`]) covers the time
/// until adaptation can next act: an element the field may get to is
/// refined back a cycle before it can, and a cycle up to this much longer
/// than the last still finds it refined.
pub const AMR_REACH_MARGIN: f64 = 2.0;
/// An element holds the field when its energy density exceeds this share of
/// the experiment's peak energy spread evenly over the domain. Tied to the
/// peak, as dormancy is, a leftover that has spread thin stops holding the
/// mesh at its authored size once it fades; a weak field that stays
/// localized still holds it.
pub const AMR_FIELD_PRESENCE_RATIO: f64 = 1.0e-2;
/// The authored mesh's largest element over its target edge: the mesher
/// splits every edge past this of its target, as adaptation does, so a limit
/// at it never refines the authored mesh.
pub const AMR_AUTHORED_EDGE_SLACK: f64 = 1.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmrDecision {
    Hold,
    Refine,
    Coarsen,
}

impl AmrDecision {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hold => "settled",
            Self::Refine => "refining",
            Self::Coarsen => "coarsening",
        }
    }
}

/// The estimated error of the whole field `settings` aim for, as a fraction
/// rather than as the control shows it.
pub fn target_accuracy(settings: AdaptationSettings) -> f64 {
    settings.accuracy_percent / 100.0
}

/// Chooses one topology direction for the next adaptation transaction.
///
/// A limit is a floor rather than a judgement: too few elements across a forced
/// wavelength, or an element larger than the largest allowed, is wrong however
/// small the error reads, so those refine on their own account. What the error
/// estimate asks for answers to the accuracy target instead, and it answers to
/// it for the field as a whole rather than element by element. Without that
/// second clause anything the estimate cannot satisfy - a boundary the field
/// disagrees with, the grid-scale leftovers of a wave that has passed - shrinks
/// by the estimator's step every cycle until it reaches the smallest element
/// allowed, and no accuracy setting reaches far enough to stop it: the step is
/// clamped, so it is the same step whatever the target says.
///
/// The cost is that error concentrated in a small part of a domain the estimate
/// is otherwise happy with stops being chased once the whole field is inside
/// the target. That is the trade a single number for the whole field makes.
///
/// Refinement stops at the requested error, but coarsening does not begin until
/// the estimate is substantially below it. That deadband, plus choosing only
/// one direction per transaction, prevents a moving wave from making the same
/// patch alternate between splitting and collapsing.
///
/// A limit refines once four elements ask, so that a floor a few elements
/// brush against does not hand off a mesh for each. The field's reach is the
/// exception: an element coarsened while the field was away, and asked back
/// to the authored size as it comes, is restored however few there are. Held
/// to four, one to three such elements waited, and a leftover gathering there
/// stood on elements 1.4 times the authored size, in four of ten slow runs on
/// the device (2026-11-09).
pub fn adaptation_decision(report: &SolutionIndicatorReport, target_accuracy: f64) -> AmrDecision {
    if report.limit_refine_candidates >= 4
        || report.reach_refine_candidates > 0
        || (report.error_refine_candidates >= 4 && report.global_indicator > target_accuracy)
    {
        AmrDecision::Refine
    } else if report.coarsen_candidates >= 4
        && report.global_indicator < target_accuracy * AMR_COARSEN_GLOBAL_RATIO
    {
        AmrDecision::Coarsen
    } else {
        AmrDecision::Hold
    }
}

/// Whether a refinement is the size rule's rather than the accuracy
/// target's: elements past their wavelength floor, with the error itself
/// under target or too sparse to refine for. The estimate line says so, or
/// an error well under its target beside a mesh still refining reads as a
/// contradiction.
pub fn size_rule_refines(report: &SolutionIndicatorReport, target_accuracy: f64) -> bool {
    adaptation_decision(report, target_accuracy) == AmrDecision::Refine
        && !(report.error_refine_candidates >= 4 && report.global_indicator > target_accuracy)
}

/// The size field a refinement applies. One the size rule asks for alone
/// applies the limits alone: handed the full field it also splits whatever
/// the estimate would like finer, which the accuracy target has just said is
/// not needed, and the parametric fiber climbed to 19,000 triangles at 2% of
/// a 12% target before coarsening back what the floor never asked for.
pub fn adaptation_field(
    result: &SolutionIndicatorResult,
    target_accuracy: f64,
) -> Arc<AdaptiveSizeField> {
    if size_rule_refines(&result.report, target_accuracy) {
        result.limit_field.clone()
    } else {
        result.field.clone()
    }
}

/// What each material's own drives demand of the mesh beyond the sources.
///
/// A travelling drive patterns the coefficients in space whether or not a
/// wave is present, and only where its material is; the sidebands any drive
/// mixes into the field are left to the error estimate. The scene is
/// authored, so this holds for materials whose drives are not yet
/// executable: it is the mesh rule, not the solver path.
pub fn scene_resolution_demand(scene: &TopologyScene) -> BTreeMap<MaterialId, f64> {
    CanonicalTemporalResolution::of_each_material(&scene.materials).unwrap_or_default()
}

/// The most `measure` gives of any signal the scene drives with: the point
/// source, the driven walls and faces, and the region sources.
pub fn highest_forcing(
    scene: &TopologyScene,
    source: PointSource,
    measure: impl Fn(TimeSignal) -> f64,
) -> f64 {
    let mut frequency = if source.enabled {
        measure(source.signal)
    } else {
        0.0
    };
    for condition in scene.outer_boundaries.sides {
        if let Some(signal) = condition.signal() {
            frequency = frequency.max(measure(signal));
        }
    }
    for curve in &scene.geometry.curves {
        for span in &curve.spans {
            if let SpanBehavior::Separated { left, right, .. } = span.behavior {
                for condition in [left, right] {
                    if let Some(signal) = condition.signal() {
                        frequency = frequency.max(measure(signal));
                    }
                }
            }
        }
    }
    for source in &scene.volume_sources {
        if source.enabled {
            frequency = frequency.max(measure(source.signal));
        }
    }
    frequency
}

/// How an estimate reads its scalar snapshot's field from the canonical
/// snapshot's flux.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldRead {
    /// As the solver reads it, in f64: a run stepped on the CPU.
    Solver,
    /// As the field display paints a device snapshot, narrowed to the f32
    /// it holds. The estimate read the display's field until it read its
    /// own; narrowing it the same way keeps its numbers.
    Painted,
}

/// The estimator's snapshot of one accepted state, the runtime a driven one
/// was stepped under, and how its scalar field is read. The estimate reads
/// that field and its rate on the thread it runs on, before anything else.
pub struct IndicatorSnapshots {
    pub canonical: CanonicalIndicatorSnapshot,
    /// Present when the generation is driven, in which case the estimate is
    /// built from it instead: the fixed supplement's residual, energy and
    /// recovery all read authored coefficients, and on a driven medium that
    /// charges the estimator for the medium's own modulation.
    ///
    /// It travels with the runtime the accepted state was stepped under -
    /// carrier phases and Switch trajectories as the solver holds them - not
    /// the operator's authored one. A handoff carries a live carrier's phase
    /// into the new generation and re-anchors it, so after a drive edit the
    /// authored anchors describe a coefficient the field never saw.
    pub temporal: Option<(
        Arc<CanonicalTemporalWaveOperator>,
        CanonicalMaterialRuntimeState,
    )>,
    pub field_read: FieldRead,
}

impl IndicatorSnapshots {
    /// The primary field at the snapshot's time, as the solver's maps read it
    /// under the runtime it was stepped with; `operator` is the generation's
    /// fixed one. The rate and the supplement read this same field.
    pub fn field(&self, operator: &CanonicalWaveOperator) -> Result<Vec<f64>, WaveError> {
        let flux = &self.canonical.primary_flux;
        match &self.temporal {
            Some((temporal, runtime)) => {
                temporal.primary_field_at(flux, self.canonical.time, runtime)
            }
            None => operator.primary_field(flux),
        }
    }

    /// [`Self::field`], stopping between units of its work on `pace`.
    async fn field_paced(
        &self,
        operator: &CanonicalWaveOperator,
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        let flux = &self.canonical.primary_flux;
        match &self.temporal {
            Some((temporal, runtime)) => {
                temporal
                    .primary_field_at_paced(flux, self.canonical.time, runtime, pace)
                    .await
            }
            None => operator.primary_field(flux),
        }
    }

    /// The scalar snapshot's field, of the solver's `field`.
    pub fn displacement(&self, field: &[f64]) -> Vec<f64> {
        match self.field_read {
            FieldRead::Solver => field.to_vec(),
            FieldRead::Painted => field.iter().map(|value| f64::from(*value as f32)).collect(),
        }
    }

    /// The field's rate the generation's own operator gives the snapshot's
    /// pair, of the solver's `field`. A driven generation's rate is its own:
    /// the fixed operator's reads the authored mass and force, and knows no
    /// loss law or restoring force, which is not the field the solver stepped.
    pub fn velocity(
        &self,
        operator: &CanonicalWaveOperator,
        forcing: &CanonicalForcing,
        field: &[f64],
    ) -> Result<Vec<f64>, WaveError> {
        match &self.temporal {
            Some((temporal, runtime)) => canonical_temporal_primary_rate_with_field(
                temporal,
                forcing,
                &self.canonical,
                runtime,
                field,
            ),
            None => canonical_primary_rate(operator, forcing, &self.canonical),
        }
    }

    /// The scalar snapshot of `active`'s state, read at once: what an
    /// estimate reads in its first slices.
    pub fn scalar(
        &self,
        active: &PreparedTopology,
    ) -> Result<QuadraticSolutionSnapshot, WaveError> {
        let operator = &active.canonical_operator;
        let field = self.field(operator)?;
        let velocity = self.velocity(operator, &active.canonical_forcing, &field)?;
        Ok(self.scalar_snapshot(
            active.operator.degrees_of_freedom(),
            self.displacement(&field),
            velocity,
        ))
    }

    fn scalar_snapshot(
        &self,
        dofs: usize,
        displacement: Vec<f64>,
        velocity: Vec<f64>,
    ) -> QuadraticSolutionSnapshot {
        // The canonical estimator deliberately excludes the scalar strong cell
        // residual: applying the semidiscrete stiffness and feeding it back as
        // a pointwise acceleration produced a nonconvergent residual floor.
        // Keep shape-valid placeholders for the shared resumable job instead
        // of paying for an unused sparse multiply at every estimate.
        QuadraticSolutionSnapshot {
            mesh_revision: self.canonical.mesh_revision,
            displacement,
            velocity,
            acceleration: vec![0.0; dofs],
            volume_acceleration: vec![0.0; dofs],
            time: self.canonical.time,
            time_step: self.canonical.time_step,
        }
    }

    /// The snapshots of a fixed generation's run stepped on the CPU, from its
    /// `state` and the state a step `previous`, its lanes as a full readback
    /// of the device's holds them.
    pub fn of_fixed_run(
        active: &PreparedTopology,
        state: &CanonicalWaveState,
        previous: &CanonicalWaveState,
    ) -> Self {
        let history = |state: &CanonicalWaveState| match state.auxiliaries() {
            CanonicalAuxiliaryState::Linear(auxiliaries) => auxiliaries
                .thin_gap_jump()
                .iter()
                .chain(auxiliaries.outgoing_z())
                .copied()
                .collect(),
            _ => Vec::new(),
        };
        let canonical = CanonicalIndicatorSnapshot {
            mesh_revision: active.mesh.mesh_revision,
            primary_flux: state.primary_flux().to_vec(),
            previous_primary_flux: previous.primary_flux().to_vec(),
            complementary_flux: state.complementary_flux().to_vec(),
            previous_complementary_flux: previous.complementary_flux().to_vec(),
            auxiliary: history(state),
            previous_auxiliary: history(previous),
            integrated_field: Vec::new(),
            previous_integrated_field: Vec::new(),
            time: state.time(),
            time_step: state.time_step(),
        };
        Self {
            canonical,
            temporal: None,
            field_read: FieldRead::Solver,
        }
    }

    /// The snapshots of a driven generation's run stepped on the CPU under
    /// `operator`, as [`Self::of_fixed_run`] reads a fixed one's, taken
    /// under the runtime `state` was stepped to.
    pub fn of_temporal_run(
        active: &PreparedTopology,
        operator: &Arc<CanonicalTemporalWaveOperator>,
        state: &CanonicalTemporalWaveState,
        previous: &CanonicalTemporalWaveState,
    ) -> Self {
        let history = |state: &CanonicalTemporalWaveState| {
            state
                .thin_gap_jump()
                .iter()
                .chain(state.outgoing_pole_currents())
                .copied()
                .collect()
        };
        let canonical = CanonicalIndicatorSnapshot {
            mesh_revision: active.mesh.mesh_revision,
            primary_flux: state.primary_flux().to_vec(),
            previous_primary_flux: previous.primary_flux().to_vec(),
            complementary_flux: state.complementary_flux().to_vec(),
            previous_complementary_flux: previous.complementary_flux().to_vec(),
            auxiliary: history(state),
            previous_auxiliary: history(previous),
            integrated_field: state.integrated_field().to_vec(),
            previous_integrated_field: previous.integrated_field().to_vec(),
            time: state.time(),
            time_step: state.time_step(),
        };
        Self {
            canonical,
            temporal: Some((operator.clone(), state.runtime().clone())),
            field_read: FieldRead::Solver,
        }
    }
}

/// What the estimate needs beside the scalar job: the solver's own state, of
/// which the scalar snapshot's field and rate and the canonical supplement
/// are made on the thread the job runs on, a unit of work a slice. A
/// main-thread estimate spreads them over frames: on an 87k-node Kerr slab
/// the field took 17 ms in one slice, its rate 24 and the supplement 89
/// (2026-12-19). The field and the supplement now stop between units of
/// about a millisecond; the rate is still a slice of its own.
struct CanonicalAmrPreparation {
    reading: Stepped<Result<CanonicalAmrPrepared, WaveError>>,
    /// The runtime a driven snapshot was stepped under, which the scalar
    /// job reads the instantaneous materials at.
    runtime: Option<CanonicalMaterialRuntimeState>,
}

/// The preparation's reads, done.
struct CanonicalAmrPrepared {
    displacement: Vec<f64>,
    velocity: Vec<f64>,
    supplement: CanonicalIndicatorSupplement,
}

impl CanonicalAmrPreparation {
    fn new(
        mesh: Arc<TriMesh>,
        operator: Arc<CanonicalWaveOperator>,
        forcing: Arc<CanonicalForcing>,
        snapshots: IndicatorSnapshots,
    ) -> Self {
        let runtime = snapshots
            .temporal
            .as_ref()
            .map(|(_, runtime)| runtime.clone());
        let reading = Stepped::new(async move {
            let pace = Pace::default();
            let field = snapshots.field_paced(&operator, &pace).await?;
            // The rate, a slice of its own.
            pace.tick(UNIT_ITEMS).await;
            let velocity = snapshots.velocity(&operator, &forcing, &field)?;
            let displacement = snapshots.displacement(&field);
            pace.tick(UNIT_ITEMS).await;
            let supplement = match &snapshots.temporal {
                Some((temporal, runtime)) => {
                    canonical_temporal_indicator_supplement_paced(
                        &mesh,
                        temporal,
                        &forcing,
                        &snapshots.canonical,
                        runtime,
                        // The spectral scale the supplement's own recovery
                        // uses. Zero is what the calibration sweep
                        // validated; the size rule's frequency is a
                        // separate option on the job.
                        0.0,
                        &field,
                        &pace,
                    )
                    .await
                }
                None => {
                    canonical_indicator_supplement_paced(
                        &mesh,
                        &operator,
                        &forcing,
                        &snapshots.canonical,
                        &pace,
                    )
                    .await
                }
            }?;
            Ok(CanonicalAmrPrepared {
                displacement,
                velocity,
                supplement,
            })
        });
        Self { reading, runtime }
    }

    /// Runs the reads' next unit, and once they are done takes them into
    /// `job`; `true` then.
    fn advance(&mut self, job: &mut Option<SolutionIndicatorJob>) -> Result<bool, WaveError> {
        let Some(prepared) = self.reading.step() else {
            return Ok(false);
        };
        let prepared = prepared?;
        *job = job.take().map(|job| {
            let job = job
                .with_primary_fields(prepared.displacement, prepared.velocity)
                .with_canonical_supplement(prepared.supplement);
            match &self.runtime {
                Some(runtime) => job.with_instantaneous_materials(runtime.clone()),
                None => job,
            }
        });
        Ok(true)
    }
}

/// An error estimate of one accepted state, resumable in slices of work.
pub struct AmrIndicatorJob {
    job: Option<SolutionIndicatorJob>,
    canonical: Option<CanonicalAmrPreparation>,
}

impl AmrIndicatorJob {
    /// The estimate `job` makes of `snapshots`, a state of the generation
    /// `mesh`, `operator` and `forcing` belong to. The job's snapshot takes
    /// its field and rate from the first slices, whatever it was built with.
    pub fn with_canonical(
        job: SolutionIndicatorJob,
        mesh: Arc<TriMesh>,
        operator: Arc<CanonicalWaveOperator>,
        forcing: Arc<CanonicalForcing>,
        snapshots: IndicatorSnapshots,
    ) -> Self {
        Self {
            job: Some(job),
            canonical: Some(CanonicalAmrPreparation::new(
                mesh, operator, forcing, snapshots,
            )),
        }
    }

    pub fn phase(&self) -> &'static str {
        if self.canonical.is_some() {
            "Preparing canonical AMR estimate"
        } else {
            self.job
                .as_ref()
                .map_or("AMR estimate ready", SolutionIndicatorJob::phase)
        }
    }

    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<SolutionIndicatorResult, AmrIndicatorError>> {
        if let Some(canonical) = &mut self.canonical {
            match canonical.advance(&mut self.job) {
                Ok(true) => self.canonical = None,
                Ok(false) => return None,
                Err(error) => {
                    self.job = None;
                    self.canonical = None;
                    return Some(Err(AmrIndicatorError::Canonical(error)));
                }
            }
        }
        self.job
            .as_mut()
            .and_then(|job| job.advance(budget))
            .map(|result| result.map_err(AmrIndicatorError::Indicator))
    }
}

#[derive(Debug)]
pub enum AmrIndicatorError {
    Canonical(WaveError),
    Indicator(SolutionIndicatorError),
}

impl std::fmt::Display for AmrIndicatorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Canonical(error) => write!(formatter, "Canonical AMR estimate failed: {error}"),
            Self::Indicator(error) => error.fmt(formatter),
        }
    }
}

/// What an estimate decided.
pub enum AdaptationStep {
    /// The mesh matches the solution.
    Hold,
    /// The estimate asked to coarsen, which waits for the next ones to ask
    /// again.
    Confirming,
    /// The mesh had no adaptation history, and has one now: the next
    /// estimate that asks for a change may make it.
    Initialized,
    /// The transaction to run on the mesh estimated.
    Adapt(Box<MeshAdaptationJob>),
}

/// The coarsenings the mesher could make none of on one mesh: its revision,
/// and every element the estimates asked to coarsen there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefusedCoarsening {
    pub mesh_revision: u64,
    /// In order, as [`SolutionIndicatorResult::coarsen_elements`] lists them.
    pub elements: Vec<usize>,
}

/// What adaptation keeps from one estimate to the next.
#[derive(Clone, Debug, Default)]
pub struct AdaptationController {
    /// The running mesh's vertex lineage and cooldowns, once a decision has
    /// needed them.
    pub state: Option<MeshAdaptationState>,
    /// An adapted mesh's, until its handoff publishes.
    pub pending: Option<MeshAdaptationState>,
    /// Estimates in a row that asked to coarsen.
    pub coarsen_streak: u8,
    /// The most energy the field has held since the experiment began, which
    /// sets the floor under which its error is no longer chased.
    pub energy_peak: f64,
    /// The simulated time of the last estimate's snapshot: the next one's,
    /// less it, is how long adaptation last took to come round.
    pub last_estimate_time: Option<f64>,
    /// Whether the transaction [`Self::decide`] last started was asked for by
    /// a dormant estimate, whose handoff carries a leftover and keeps no
    /// totals ([`crate::topology_runtime::PreparedTopology::carries_totals`]).
    pub dormant_transaction: bool,
    /// The elements the transaction [`Self::decide`] last started was asked
    /// to coarsen, when it coarsens.
    pub coarsening: Option<Vec<usize>>,
    /// The coarsenings on the running mesh that could make none of their
    /// changes with nothing cooling down. The estimate counts an element by
    /// its shortest edge, and each collapse the transaction finds would leave
    /// an edge past its target (2026-10-03): a settled source and the
    /// parametric fiber asked every second estimate, 14 and 32 ms of work
    /// each, forever. Asked again of the same elements on the same mesh, a
    /// collapse succeeds only where a target has grown enough since, which
    /// the fiber found once in a minute; with the user, those few are given
    /// up (AMR-03, 2026-11-05). Every refusal's elements are kept, not the
    /// last one's: a driven field's wobble moves a borderline edge in and
    /// out of the candidates, and the last alone was asked past at every
    /// second estimate still.
    pub refused_coarsening: Option<RefusedCoarsening>,
    /// Coarsenings refused in a row, as [`Self::refused_coarsening`] keeps
    /// them, since the mesh last needed refining or what it holds last
    /// changed; a coarsening that makes changes leaves the count, so that
    /// the next refusal waits longer still.
    pub refusals_in_a_row: u32,
    /// Estimates the next coarsening still waits: twice as many after each
    /// refusal in a row, up to [`AMR_COARSEN_BACKOFF_ESTIMATES`].
    pub coarsen_wait: u32,
}

impl AdaptationController {
    /// A new experiment: the user put energy in, by a pulse, a Switch or an
    /// edit of a source, and the device has it. What the run held before is
    /// another experiment's, and a weaker one after a loud one would sit
    /// under its floor, neither refined nor painted; the peak starts again
    /// from the field as it next reads, which holds whatever still rings.
    pub fn mark_experiment(&mut self) {
        self.energy_peak = 0.0;
        self.forget_refusals_in_a_row();
    }

    /// What the mesh holds, or what it is asked to resolve, has changed: a
    /// coarsening refused before may be made now, and waits no longer.
    pub fn forget_refusals_in_a_row(&mut self) {
        self.refusals_in_a_row = 0;
        self.coarsen_wait = 0;
    }

    /// Raises the experiment's energy peak to `energy`, a stored energy of
    /// the field the solver accepted.
    pub fn observe_energy(&mut self, energy: f64) {
        if energy.is_finite() && energy > 0.0 {
            self.energy_peak = self.energy_peak.max(energy);
        }
    }

    /// How far, in simulated seconds, the field may run before a transaction
    /// an estimate at `time` leads to could be followed by another: the
    /// longer of the last cycle, snapshot to snapshot, and the estimates'
    /// cadence at the speed ceiling `simulation_speed`, which covers a
    /// ceiling raised since, [`AMR_REACH_MARGIN`] times over. A first
    /// estimate, or one after the clock went back, has the cadence alone.
    pub fn reach_horizon(&self, time: f64, simulation_speed: f64) -> f64 {
        let cadence = simulation_speed * AMR_ESTIMATE_SECONDS;
        let cycle = self
            .last_estimate_time
            .map(|last| time - last)
            .filter(|cycle| cycle.is_finite() && *cycle > 0.0)
            .unwrap_or(0.0);
        AMR_REACH_MARGIN * cycle.max(cadence)
    }

    /// The estimate of `snapshots`, a state of `active`, under `presentation`'s
    /// adaptation settings, its authored mesh edge and its speed ceiling.
    pub fn estimate(
        &mut self,
        active: &PreparedTopology,
        snapshots: IndicatorSnapshots,
        presentation: &PresentationSettings,
    ) -> AmrIndicatorJob {
        let settings = presentation.adaptation;
        let time = snapshots.canonical.time;
        let horizon = self.reach_horizon(time, presentation.simulation_speed);
        self.last_estimate_time = Some(time);
        // The drives' and field laws' floors bound how far under the authored
        // coefficients the solver's divisors fall, which is how much faster
        // than authored any wave of the generation runs. Never under one: the
        // authored speed the estimate samples is the fixed medium's.
        let speed_factor = active
            .canonical_temporal_operator
            .as_ref()
            .map_or(1.0, |operator| {
                let bound = operator.time_step_bound();
                (1.0 / (bound.primary_floor * bound.complementary_floor)).sqrt()
            })
            .max(1.0);
        let patterns = scene_resolution_demand(&active.bundle.authored);
        let job = SolutionIndicatorJob::new_topology(
            active.mesh.clone(),
            active.operator.clone(),
            &active.bundle.plan,
            active.bundle.model(),
            // Its field and rate are read on the thread the job runs on.
            snapshots.scalar_snapshot(active.operator.degrees_of_freedom(), Vec::new(), Vec::new()),
            SolutionIndicatorOptions {
                minimum_edge_length: settings.minimum_edge,
                maximum_edge_length: settings.maximum_edge,
                relative_tolerance: target_accuracy(settings),
                elements_per_wavelength: settings.elements_per_wavelength,
                // What the field oscillates at: the estimator's spectral
                // scale, and a frequency the size rule resolves.
                forcing_frequency_hz: highest_forcing(
                    &active.bundle.authored,
                    active.point_source,
                    TimeSignal::carrier_frequency_hz,
                ),
                // How far a pulse's envelope widens that band, which the size
                // rule resolves too.
                band_edge_hz: highest_forcing(
                    &active.bundle.authored,
                    active.point_source,
                    TimeSignal::frequency_ceiling_hz,
                ),
                coarsen_ratio: AMR_COARSEN_EDGE_RATIO,
                dormant_below_energy: self.energy_peak * DORMANT_ENERGY_RATIO,
                error_energy_floor: self.energy_peak * AMR_ERROR_FLOOR_RATIO,
                field_reach: Some(FieldReach {
                    horizon,
                    speed_factor,
                    authored_edge: AMR_AUTHORED_EDGE_SLACK * presentation.mesh_edge,
                    holding_energy: self.energy_peak * AMR_FIELD_PRESENCE_RATIO,
                }),
                ..Default::default()
            },
        )
        .with_coefficient_patterns(patterns);
        AmrIndicatorJob::with_canonical(
            job,
            active.mesh.clone(),
            active.canonical_operator.clone(),
            active.canonical_forcing.clone(),
            snapshots,
        )
    }

    /// The direction an estimate of the mesh at `mesh_revision`, its `report`
    /// and the `coarsen_elements` it counted, asks for under
    /// `target_accuracy`: [`adaptation_decision`]'s, except that a coarsening
    /// holds while it waits after a refusal, and when it is of no element but
    /// those the mesher refused on this mesh. One element more, and it may be
    /// the one that collapses.
    pub fn direction(
        &self,
        report: &SolutionIndicatorReport,
        coarsen_elements: &[usize],
        mesh_revision: u64,
        target_accuracy: f64,
    ) -> AmrDecision {
        let decision = adaptation_decision(report, target_accuracy);
        let refused = self.refused_coarsening.as_ref().is_some_and(|refused| {
            refused.mesh_revision == mesh_revision
                && coarsen_elements
                    .iter()
                    .all(|element| refused.elements.binary_search(element).is_ok())
        });
        if decision == AmrDecision::Coarsen && (refused || self.coarsen_wait > 0) {
            AmrDecision::Hold
        } else {
            decision
        }
    }

    /// [`Self::direction`], taken at an estimate: the wait after a refusal
    /// runs down by one, a refinement forgets the refusals in a row, and the
    /// estimates in a row asking to coarsen are counted.
    pub fn next_direction(
        &mut self,
        report: &SolutionIndicatorReport,
        coarsen_elements: &[usize],
        mesh_revision: u64,
        target_accuracy: f64,
    ) -> AmrDecision {
        let decision = self.direction(report, coarsen_elements, mesh_revision, target_accuracy);
        self.coarsen_wait = self.coarsen_wait.saturating_sub(1);
        if decision == AmrDecision::Refine {
            self.forget_refusals_in_a_row();
        }
        self.coarsen_streak = if decision == AmrDecision::Coarsen {
            self.coarsen_streak.saturating_add(1)
        } else {
            0
        };
        decision
    }

    /// What `result`, an estimate of `active`, decides under `settings`; a
    /// transaction takes its target revision from `runtime`.
    pub fn decide(
        &mut self,
        result: &SolutionIndicatorResult,
        active: &PreparedTopology,
        settings: AdaptationSettings,
        runtime: &mut TopologyRuntime,
    ) -> AdaptationStep {
        self.observe_energy(result.report.total_energy);
        let target = target_accuracy(settings);
        let decision = self.next_direction(
            &result.report,
            &result.coarsen_elements,
            active.mesh.mesh_revision,
            target,
        );
        if decision == AmrDecision::Hold {
            return AdaptationStep::Hold;
        }
        if decision == AmrDecision::Coarsen && self.coarsen_streak < AMR_COARSEN_CONFIRMATIONS {
            return AdaptationStep::Confirming;
        }
        let Some(state) = self
            .state
            .clone()
            .filter(|state| state.mesh_revision == active.mesh.mesh_revision)
        else {
            self.state = Some(MeshAdaptationState::from_mesh(&active.mesh));
            return AdaptationStep::Initialized;
        };
        let target_revision = runtime.reserve_mesh_revision();
        let options = MeshAdaptationOptions {
            meshing: MeshingOptions {
                curve_tolerance: (settings.minimum_edge * 0.02).min(1.5e-3),
                target_edge_length: settings.maximum_edge / 1.05,
                minimum_angle_degrees: 12.0,
                max_vertices: 50_000,
                max_triangles: 100_000,
                max_refinement_steps: 50_000,
            },
            minimum_target_edge_length: settings.minimum_edge,
            maximum_target_edge_length: settings.maximum_edge,
            collapse_ratio: AMR_COARSEN_EDGE_RATIO,
            max_topology_changes: 512,
            max_refinement_changes: if decision == AmrDecision::Refine {
                usize::MAX
            } else {
                0
            },
            max_coarsening_changes: if decision == AmrDecision::Coarsen {
                256
            } else {
                0
            },
            max_work_units: 5_000_000,
            cooldown_generations: AMR_TOPOLOGY_COOLDOWN_GENERATIONS,
            ..Default::default()
        };
        let field: Arc<dyn MeshSizeField> = adaptation_field(result, target);
        self.dormant_transaction = result.report.dormant;
        self.coarsening =
            (decision == AmrDecision::Coarsen).then(|| result.coarsen_elements.clone());
        AdaptationStep::Adapt(Box::new(MeshAdaptationJob::new_topology(
            active.mesh.clone(),
            &active.bundle.plan,
            state,
            target_revision,
            field,
            options,
        )))
    }

    /// Takes in a finished transaction, and answers its report and the mesh
    /// to hand off. A transaction that could apply none of its changes hands
    /// off nothing: it must not manufacture a new mesh revision and force a
    /// GPU handoff. Its history still moves on, onto the `active` mesh, so
    /// that cooldowns expire on an otherwise unchanged mesh.
    pub fn adapted(
        &mut self,
        result: MeshAdaptationResult,
        active: Option<&TriMesh>,
    ) -> (MeshAdaptationReport, Option<TriMesh>) {
        let MeshAdaptationResult {
            mesh,
            mut state,
            report,
        } = result;
        let coarsening = self.coarsening.take();
        if report.topology_changes == 0 {
            if let Some(active) = active {
                state.mesh_revision = active.mesh_revision;
                // A vertex still cooling down may collapse once it has
                // cooled, so only a refusal with none is for good.
                if let Some(elements) = coarsening.filter(|_| cooled(&state)) {
                    let mut refused = self
                        .refused_coarsening
                        .take()
                        .filter(|refused| refused.mesh_revision == active.mesh_revision)
                        .map_or_else(Vec::new, |refused| refused.elements);
                    refused.extend(elements);
                    refused.sort_unstable();
                    refused.dedup();
                    self.refused_coarsening = Some(RefusedCoarsening {
                        mesh_revision: active.mesh_revision,
                        elements: refused,
                    });
                    self.refusals_in_a_row = self.refusals_in_a_row.saturating_add(1);
                    self.coarsen_wait = 1_u32
                        .checked_shl(self.refusals_in_a_row)
                        .unwrap_or(u32::MAX)
                        .min(AMR_COARSEN_BACKOFF_ESTIMATES);
                }
                self.state = Some(state);
            }
            self.pending = None;
            self.coarsen_streak = 0;
            return (report, None);
        }
        self.pending = Some(state);
        (report, Some(mesh))
    }

    /// A generation has published, `active` now running. An adapted one
    /// takes the history its transaction left; any other starts one.
    pub fn published(&mut self, active: &PreparedTopology) {
        self.state = if active.adapted {
            self.pending
                .take()
                .filter(|state| state.mesh_revision == active.mesh.mesh_revision)
                .or_else(|| Some(MeshAdaptationState::from_mesh(&active.mesh)))
        } else {
            self.pending = None;
            self.forget_refusals_in_a_row();
            Some(MeshAdaptationState::from_mesh(&active.mesh))
        };
        // A streak of estimates asking to coarsen was of the old mesh:
        // carried over, the new one was coarsened on a single estimate taken
        // right after its transfer (MESH-4 of the 2026-10-20 review).
        self.coarsen_streak = 0;
    }
}

/// Whether every vertex of `state` has been left alone for its cooldown, so
/// that the transaction which left it could move any of them.
fn cooled(state: &MeshAdaptationState) -> bool {
    state.last_modified.iter().all(|modified| {
        state.generation.saturating_sub(*modified) >= AMR_TOPOLOGY_COOLDOWN_GENERATIONS
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An estimate asking to coarsen `elements`, well inside its target.
    fn coarsening(elements: &[usize]) -> SolutionIndicatorReport {
        SolutionIndicatorReport {
            coarsen_candidates: elements.len(),
            global_indicator: 0.01,
            ..Default::default()
        }
    }

    /// A mesh of `vertices` at `mesh_revision`, and a transaction on it that
    /// changed nothing, run at `generation` on vertices last moved at
    /// `last_modified`.
    fn empty_transaction(
        mesh_revision: u64,
        generation: u64,
        last_modified: Vec<u64>,
    ) -> (TriMesh, MeshAdaptationResult) {
        let mesh = TriMesh {
            geometry_revision: 1,
            mesh_revision,
            vertices: Vec::new(),
            triangles: Vec::new(),
            boundary_edges: Vec::new(),
            quality: MeshQuality {
                minimum_angle_degrees: 30.0,
                maximum_edge_length: 0.1,
            },
            requested_sizes: Vec::new(),
        };
        let mut state = MeshAdaptationState::from_mesh(&mesh);
        state.generation = generation;
        state.vertex_lineage = (0..last_modified.len() as u64).collect();
        state.last_modified = last_modified;
        let result = MeshAdaptationResult {
            mesh: mesh.clone(),
            state,
            report: MeshAdaptationReport::default(),
        };
        (mesh, result)
    }

    #[test]
    fn a_coarsening_the_mesher_refused_is_not_asked_for_again_on_its_mesh() {
        let mut controller = AdaptationController {
            coarsening: Some(vec![3, 5, 8, 13, 21]),
            ..Default::default()
        };
        let (mesh, result) = empty_transaction(7, 4, vec![0, 1, 2]);
        let (_, handed) = controller.adapted(result, Some(&mesh));
        assert!(handed.is_none());
        // Past the wait a refusal sets
        // (`each_refusal_in_a_row_waits_twice_as_long`).
        controller.coarsen_wait = 0;
        let direction = |controller: &AdaptationController, elements: &[usize], mesh_revision| {
            controller.direction(&coarsening(elements), elements, mesh_revision, 0.12)
        };
        // The same elements, or some of them, on the same mesh: settled.
        assert_eq!(
            direction(&controller, &[3, 5, 8, 13, 21], 7),
            AmrDecision::Hold
        );
        assert_eq!(
            direction(&controller, &[3, 8, 13, 21], 7),
            AmrDecision::Hold
        );
        // An element it did not ask for then may be the one that collapses.
        assert_eq!(
            direction(&controller, &[3, 5, 8, 13, 21, 34], 7),
            AmrDecision::Coarsen
        );
        // Another mesh is another question.
        assert_eq!(
            direction(&controller, &[3, 5, 8, 13, 21], 9),
            AmrDecision::Coarsen
        );
        // Refused again with a borderline element come and another gone,
        // the mesh's refusals are all kept: the wobble between them holds.
        controller.coarsening = Some(vec![3, 5, 8, 13, 34]);
        let (mesh, result) = empty_transaction(7, 5, vec![0, 1, 2]);
        controller.adapted(result, Some(&mesh));
        controller.coarsen_wait = 0;
        assert_eq!(
            direction(&controller, &[3, 5, 8, 13, 21], 7),
            AmrDecision::Hold
        );
        assert_eq!(
            direction(&controller, &[3, 5, 8, 13, 34], 7),
            AmrDecision::Hold
        );
        // And a refinement is never held by it.
        let refining = SolutionIndicatorReport {
            limit_refine_candidates: 4,
            ..coarsening(&[3, 5, 8, 13, 21])
        };
        assert_eq!(
            controller.direction(&refining, &[3, 5, 8, 13, 21], 7, 0.12),
            AmrDecision::Refine
        );
    }

    #[test]
    fn a_coarsening_refused_while_a_vertex_cooled_down_is_asked_again() {
        let mut controller = AdaptationController {
            coarsening: Some(vec![3, 5, 8, 13]),
            ..Default::default()
        };
        // The vertex the last transaction moved, at generation 3, is still
        // cooling down in the one at 4.
        let (mesh, result) = empty_transaction(7, 4, vec![0, 3, 0]);
        controller.adapted(result, Some(&mesh));
        assert_eq!(controller.refused_coarsening, None);
        assert_eq!(
            controller.direction(&coarsening(&[3, 5, 8, 13]), &[3, 5, 8, 13], 7, 0.12),
            AmrDecision::Coarsen
        );
    }

    /// The settled source with its frequency halved kept 450 to 500
    /// candidates the mesher refused, a set that moved with the field: the
    /// refusals kept never held it. Each refusal in a row waits twice as many
    /// estimates as the one before, from two, to the cap.
    #[test]
    fn each_refusal_in_a_row_waits_twice_as_long() {
        let mut controller = AdaptationController::default();
        // Estimates held after the refusal of `element`, each asking to
        // coarsen elements no refusal named.
        let held_after = |controller: &mut AdaptationController, element: usize| {
            controller.coarsening = Some(vec![element]);
            let (mesh, result) = empty_transaction(7, 10 + element as u64, vec![0, 1, 2]);
            controller.adapted(result, Some(&mesh));
            let asked = (0..4).map(|k| 1000 + 10 * element + k).collect::<Vec<_>>();
            (0..100)
                .take_while(|_| {
                    controller.next_direction(&coarsening(&asked), &asked, 7, 0.12)
                        == AmrDecision::Hold
                })
                .count()
        };
        let waits = (0..7)
            .map(|element| held_after(&mut controller, element))
            .collect::<Vec<_>>();
        assert_eq!(waits, [2, 4, 8, 16, 32, 32, 32]);

        // A coarsening that makes changes leaves the count where it is.
        controller.forget_refusals_in_a_row();
        held_after(&mut controller, 20);
        held_after(&mut controller, 21);
        let (mut mesh, mut result) = empty_transaction(7, 40, vec![0, 1, 2]);
        result.report.topology_changes = 1;
        mesh.mesh_revision = 8;
        result.mesh = mesh.clone();
        controller.coarsening = Some(vec![22]);
        controller.adapted(result, Some(&mesh));
        assert_eq!(held_after(&mut controller, 23), 8);

        // A refinement, or a new experiment, starts the count again.
        let refining = SolutionIndicatorReport {
            limit_refine_candidates: 4,
            ..coarsening(&[1])
        };
        controller.next_direction(&refining, &[1], 7, 0.12);
        assert_eq!(held_after(&mut controller, 30), 2);
        controller.mark_experiment();
        assert_eq!(held_after(&mut controller, 31), 2);
    }

    #[test]
    fn the_reach_restores_its_elements_however_few() {
        for few in 1..4 {
            // The reach's own, at the size rule's authority.
            let reach = SolutionIndicatorReport {
                refine_candidates: few,
                limit_refine_candidates: few,
                reach_refine_candidates: few,
                global_indicator: 0.02,
                ..Default::default()
            };
            assert_eq!(adaptation_decision(&reach, 0.12), AmrDecision::Refine);
            assert!(size_rule_refines(&reach, 0.12));
            // A wavelength floor as few elements brush against waits for four.
            let floor = SolutionIndicatorReport {
                reach_refine_candidates: 0,
                ..reach
            };
            assert_eq!(adaptation_decision(&floor, 0.12), AmrDecision::Hold);
        }
    }

    #[test]
    fn a_first_estimate_reaches_as_far_as_the_cadence_at_the_ceiling() {
        let controller = AdaptationController::default();
        let horizon = controller.reach_horizon(3.0, 0.5);
        assert_eq!(horizon, AMR_REACH_MARGIN * 0.5 * AMR_ESTIMATE_SECONDS);
    }

    #[test]
    fn a_slow_cycle_reaches_as_far_as_it_took() {
        let controller = AdaptationController {
            last_estimate_time: Some(1.0),
            ..Default::default()
        };
        // A transaction and its handoff stretched the last cycle past the
        // cadence: the next may take as long.
        assert_eq!(controller.reach_horizon(2.5, 1.0), AMR_REACH_MARGIN * 1.5);
    }

    #[test]
    fn a_ceiling_raised_since_the_last_cycle_reaches_at_once() {
        let controller = AdaptationController {
            last_estimate_time: Some(1.0),
            ..Default::default()
        };
        // The last cycle ran at a tenth of the speed; the ceiling is two now.
        let horizon = controller.reach_horizon(1.075, 2.0);
        assert_eq!(horizon, AMR_REACH_MARGIN * 2.0 * AMR_ESTIMATE_SECONDS);
    }

    #[test]
    fn a_clock_gone_back_reaches_as_far_as_the_cadence() {
        let controller = AdaptationController {
            last_estimate_time: Some(40.0),
            ..Default::default()
        };
        // A Reset restarts the clock at zero.
        assert_eq!(
            controller.reach_horizon(0.2, 1.0),
            AMR_REACH_MARGIN * AMR_ESTIMATE_SECONDS
        );
    }
}
