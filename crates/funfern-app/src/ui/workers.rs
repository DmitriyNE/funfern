//! Work that runs off the UI thread: solver preparation, the AMR indicator,
//! and the GPU upload compile, with the thread and worker-message plumbing
//! each target needs.
#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
use super::BROWSER_BACKGROUND_POOL_READY;
use super::PreparedGpuUpload;
use crate::adaptation::{AmrIndicatorError, AmrIndicatorJob};
use crate::canonical_gpu::{
    CanonicalGpuClock, CanonicalGpuGenerationLayout, CanonicalGpuPlan, CanonicalGpuRuntimeTransfer,
    CanonicalGpuTransferPlan, CanonicalGpuTransferUpload, CanonicalGpuUpload,
};
use crate::topology_runtime::{
    PreparedTopology, TopologyPreparationError, TopologyPreparationJob, TopologyPreparationPhase,
    TopologyPreparationTiming, TopologyToken, corrects_component_totals,
};
#[cfg(any(
    not(target_arch = "wasm32"),
    all(target_arch = "wasm32", feature = "browser-threads")
))]
use bevy::platform::time::Instant;
use funfern_core::pace::{Pace, Stepped, finish};
use funfern_core::*;
#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
use std::sync::atomic::Ordering;
use std::sync::{
    Arc, Mutex,
    mpsc::{self, Receiver, Sender},
};

#[cfg_attr(
    all(target_arch = "wasm32", not(feature = "browser-threads")),
    allow(dead_code)
)]
pub(super) enum BackgroundPreparationEvent {
    WorkerStarted,
    Progress {
        token: TopologyToken,
        phase: TopologyPreparationPhase,
        detail: &'static str,
        timing: TopologyPreparationTiming,
    },
    Finished {
        token: TopologyToken,
        result: Box<Result<PreparedTopology, TopologyPreparationError>>,
    },
    /// The worker's end of the channel is gone: it stopped, as a panic in a
    /// native job stops it. `drain` reports it; the worker never sends it.
    Stopped,
}

/// One long-lived worker owns CPU candidate preparation. New jobs queue through
/// one channel; between bounded quanta the worker drains that queue to its newest
/// member, so rapid edits cannot create a growing set of competing assembly
/// threads. Native uses an OS thread and an isolated browser uses one shared-
/// memory Web Worker in the threaded browser bundle. The static-host bundle and
/// browser worker bootstrap failure retain the cooperative main-thread runner.
pub(super) struct BackgroundPreparationWorker {
    pub(super) sender: Sender<TopologyPreparationJob>,
    pub(super) receiver: Mutex<Receiver<BackgroundPreparationEvent>>,
    pub(super) token: Option<TopologyToken>,
    pub(super) phase: Option<TopologyPreparationPhase>,
    pub(super) detail: Option<&'static str>,
    pub(super) timing: Option<TopologyPreparationTiming>,
}

impl BackgroundPreparationWorker {
    #[cfg(any(
        not(target_arch = "wasm32"),
        all(target_arch = "wasm32", feature = "browser-threads")
    ))]
    const QUANTUM: std::time::Duration = std::time::Duration::from_millis(8);

    pub(super) fn spawn() -> Option<Self> {
        let (job_sender, job_receiver) = mpsc::channel::<TopologyPreparationJob>();
        let (event_sender, event_receiver) = mpsc::channel::<BackgroundPreparationEvent>();
        if !spawn_preparation_worker(job_receiver, event_sender) {
            return None;
        }
        Some(Self {
            sender: job_sender,
            receiver: Mutex::new(event_receiver),
            token: None,
            phase: None,
            detail: None,
            timing: None,
        })
    }

    pub(super) fn submit(
        &mut self,
        job: TopologyPreparationJob,
    ) -> Option<Box<TopologyPreparationJob>> {
        self.token = Some(job.token());
        self.phase = Some(job.phase());
        self.detail = Some(job.detail());
        self.timing = Some(job.timing());
        self.sender.send(job).err().map(|error| Box::new(error.0))
    }

    pub(super) fn drain(&self) -> Vec<BackgroundPreparationEvent> {
        let receiver = self.receiver.lock().unwrap();
        let mut events = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(event) => events.push(event),
                Err(mpsc::TryRecvError::Empty) => return events,
                // Not an empty queue: the job the worker held will never
                // finish (RT-8 of the 2026-10-20 review).
                Err(mpsc::TryRecvError::Disconnected) => {
                    events.push(BackgroundPreparationEvent::Stopped);
                    return events;
                }
            }
        }
    }

    pub(super) fn observe(&mut self, event: &BackgroundPreparationEvent) {
        match event {
            BackgroundPreparationEvent::WorkerStarted => {}
            BackgroundPreparationEvent::Progress {
                token,
                phase,
                detail,
                timing,
            } if self.token == Some(*token) => {
                self.phase = Some(*phase);
                self.detail = Some(*detail);
                self.timing = Some(*timing);
            }
            BackgroundPreparationEvent::Finished { token, .. } if self.token == Some(*token) => {
                self.token = None;
                self.phase = None;
                self.detail = None;
                self.timing = None;
            }
            _ => {}
        }
    }
}

#[cfg(any(
    not(target_arch = "wasm32"),
    all(target_arch = "wasm32", feature = "browser-threads")
))]
fn run_preparation_worker(
    job_receiver: Receiver<TopologyPreparationJob>,
    event_sender: Sender<BackgroundPreparationEvent>,
) {
    let _live = crate::live_resources::live_thread();
    if event_sender
        .send(BackgroundPreparationEvent::WorkerStarted)
        .is_err()
    {
        return;
    }
    while let Ok(mut job) = job_receiver.recv() {
        loop {
            loop {
                match job_receiver.try_recv() {
                    Ok(newer) => job = newer,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                }
            }
            let token = job.token();
            let result = job.advance_for(BackgroundPreparationWorker::QUANTUM);
            if let Some(result) = result {
                if event_sender
                    .send(BackgroundPreparationEvent::Finished {
                        token,
                        result: Box::new(result),
                    })
                    .is_err()
                {
                    return;
                }
                break;
            }
            if event_sender
                .send(BackgroundPreparationEvent::Progress {
                    token,
                    phase: job.phase(),
                    detail: job.detail(),
                    timing: job.timing(),
                })
                .is_err()
            {
                return;
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_preparation_worker(
    job_receiver: Receiver<TopologyPreparationJob>,
    event_sender: Sender<BackgroundPreparationEvent>,
) -> bool {
    std::thread::Builder::new()
        .name("funfern-cpu-prepare".into())
        .spawn(move || run_preparation_worker(job_receiver, event_sender))
        .is_ok()
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
fn spawn_preparation_worker(
    job_receiver: Receiver<TopologyPreparationJob>,
    event_sender: Sender<BackgroundPreparationEvent>,
) -> bool {
    if !BROWSER_BACKGROUND_POOL_READY.load(Ordering::Acquire) {
        return false;
    }
    crate::set_browser_preparation_worker_status("scheduled");
    rayon::spawn(move || run_preparation_worker(job_receiver, event_sender));
    true
}

#[cfg(all(target_arch = "wasm32", not(feature = "browser-threads")))]
fn spawn_preparation_worker(
    _job_receiver: Receiver<TopologyPreparationJob>,
    _event_sender: Sender<BackgroundPreparationEvent>,
) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BackgroundAmrKind {
    Indicator,
    Adaptation,
    /// The stationary flux a handoff left, solved for; see `flux_cleanup`.
    Stationary,
}

pub(super) enum BackgroundAmrJob {
    Indicator(Box<AmrIndicatorJob>),
    Adaptation(Box<MeshAdaptationJob>),
    Stationary(Box<CanonicalStationaryFluxJob>),
}

impl BackgroundAmrJob {
    fn kind(&self) -> BackgroundAmrKind {
        match self {
            Self::Indicator(_) => BackgroundAmrKind::Indicator,
            Self::Adaptation(_) => BackgroundAmrKind::Adaptation,
            Self::Stationary(_) => BackgroundAmrKind::Stationary,
        }
    }

    fn phase(&self) -> &'static str {
        match self {
            Self::Indicator(job) => job.phase(),
            Self::Adaptation(job) => job.phase(),
            Self::Stationary(job) => job.phase(),
        }
    }
}

#[cfg_attr(
    all(target_arch = "wasm32", not(feature = "browser-threads")),
    allow(dead_code)
)]
pub(super) enum BackgroundAmrCommand {
    Run { serial: u64, job: BackgroundAmrJob },
    Cancel,
}

#[cfg_attr(
    all(target_arch = "wasm32", not(feature = "browser-threads")),
    allow(dead_code)
)]
pub(super) enum BackgroundAmrResult {
    Indicator(Result<SolutionIndicatorResult, AmrIndicatorError>),
    Adaptation(Result<MeshAdaptationResult, MeshAdaptationError>),
    Stationary(Result<CanonicalStationaryFlux, WaveError>),
}

#[cfg_attr(
    all(target_arch = "wasm32", not(feature = "browser-threads")),
    allow(dead_code)
)]
pub(super) enum BackgroundAmrEvent {
    WorkerStarted,
    Progress {
        serial: u64,
        kind: BackgroundAmrKind,
        phase: &'static str,
    },
    Finished {
        serial: u64,
        result: Box<BackgroundAmrResult>,
    },
    /// The worker's end of the channel is gone: it stopped, as a panic in a
    /// native job stops it. `drain` reports it; the worker never sends it.
    Stopped,
}

impl BackgroundAmrEvent {
    fn serial(&self) -> Option<u64> {
        match self {
            Self::WorkerStarted | Self::Stopped => None,
            Self::Progress { serial, .. } | Self::Finished { serial, .. } => Some(*serial),
        }
    }
}

/// One independent worker advances the immutable solution estimate and the
/// subsequent mesh transaction. Their old two-millisecond UI slices made total
/// AMR throughput proportional to display FPS: precisely when the GPU was
/// overloaded, adaptation also appeared to stop. Assembly has its own worker,
/// so accepting an adapted mesh can start candidate preparation without either
/// job sharing a queue or a core with the other.
pub(super) struct BackgroundAmrWorker {
    pub(super) sender: Sender<BackgroundAmrCommand>,
    pub(super) receiver: Mutex<Receiver<BackgroundAmrEvent>>,
    pub(super) next_serial: u64,
    pub(super) active_serial: Option<u64>,
    pub(super) kind: Option<BackgroundAmrKind>,
    pub(super) phase: Option<&'static str>,
}

impl BackgroundAmrWorker {
    #[cfg(any(
        not(target_arch = "wasm32"),
        all(target_arch = "wasm32", feature = "browser-threads")
    ))]
    const QUANTUM: std::time::Duration = std::time::Duration::from_millis(8);

    pub(super) fn spawn() -> Option<Self> {
        let (job_sender, job_receiver) = mpsc::channel::<BackgroundAmrCommand>();
        let (event_sender, event_receiver) = mpsc::channel::<BackgroundAmrEvent>();
        if !spawn_amr_worker(job_receiver, event_sender) {
            return None;
        }
        Some(Self {
            sender: job_sender,
            receiver: Mutex::new(event_receiver),
            next_serial: 0,
            active_serial: None,
            kind: None,
            phase: None,
        })
    }

    pub(super) fn submit(&mut self, job: BackgroundAmrJob) -> Result<(), BackgroundAmrJob> {
        let kind = job.kind();
        let phase = job.phase();
        let serial = self.next_serial.wrapping_add(1).max(1);
        self.next_serial = serial;
        match self.sender.send(BackgroundAmrCommand::Run { serial, job }) {
            Ok(()) => {
                self.active_serial = Some(serial);
                self.kind = Some(kind);
                self.phase = Some(phase);
                Ok(())
            }
            Err(error) => match error.0 {
                BackgroundAmrCommand::Run { job, .. } => Err(job),
                BackgroundAmrCommand::Cancel => unreachable!(),
            },
        }
    }

    fn cancel(&mut self) {
        self.active_serial = None;
        self.kind = None;
        self.phase = None;
        let _ = self.sender.send(BackgroundAmrCommand::Cancel);
    }

    pub(super) fn cancel_kind(&mut self, kind: BackgroundAmrKind) {
        if self.kind == Some(kind) {
            self.cancel();
        }
    }

    pub(super) fn drain(&mut self) -> Vec<BackgroundAmrEvent> {
        let events = {
            let receiver = self.receiver.lock().unwrap();
            let mut events = Vec::new();
            loop {
                match receiver.try_recv() {
                    Ok(event) => events.push(event),
                    Err(mpsc::TryRecvError::Empty) => break,
                    // Not an empty queue: the job the worker held will never
                    // finish (RT-8 of the 2026-10-20 review).
                    Err(mpsc::TryRecvError::Disconnected) => {
                        events.push(BackgroundAmrEvent::Stopped);
                        break;
                    }
                }
            }
            events
        };
        let mut current = Vec::new();
        for event in events {
            let Some(serial) = event.serial() else {
                current.push(event);
                continue;
            };
            if self.active_serial != Some(serial) {
                continue;
            }
            match &event {
                BackgroundAmrEvent::WorkerStarted | BackgroundAmrEvent::Stopped => {
                    unreachable!("handled above")
                }
                BackgroundAmrEvent::Progress { kind, phase, .. } => {
                    self.kind = Some(*kind);
                    self.phase = Some(*phase);
                }
                BackgroundAmrEvent::Finished { .. } => {
                    self.active_serial = None;
                    self.kind = None;
                    self.phase = None;
                }
            }
            current.push(event);
        }
        current
    }
}

#[cfg(any(
    not(target_arch = "wasm32"),
    all(target_arch = "wasm32", feature = "browser-threads")
))]
fn run_amr_worker(
    job_receiver: Receiver<BackgroundAmrCommand>,
    event_sender: Sender<BackgroundAmrEvent>,
) {
    let _live = crate::live_resources::live_thread();
    if event_sender
        .send(BackgroundAmrEvent::WorkerStarted)
        .is_err()
    {
        return;
    }
    while let Ok(command) = job_receiver.recv() {
        let BackgroundAmrCommand::Run {
            mut serial,
            mut job,
        } = command
        else {
            continue;
        };
        loop {
            let mut cancelled = false;
            loop {
                match job_receiver.try_recv() {
                    Ok(BackgroundAmrCommand::Run {
                        serial: newer_serial,
                        job: newer,
                    }) => {
                        serial = newer_serial;
                        job = newer;
                        cancelled = false;
                    }
                    Ok(BackgroundAmrCommand::Cancel) => cancelled = true,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                }
            }
            if cancelled {
                break;
            }

            let started = Instant::now();
            let result = loop {
                let result = match &mut job {
                    BackgroundAmrJob::Indicator(job) => {
                        job.advance(64).map(BackgroundAmrResult::Indicator)
                    }
                    BackgroundAmrJob::Adaptation(job) => {
                        job.advance(64).map(BackgroundAmrResult::Adaptation)
                    }
                    BackgroundAmrJob::Stationary(job) => {
                        job.advance(1).map(BackgroundAmrResult::Stationary)
                    }
                };
                if result.is_some() || started.elapsed() >= BackgroundAmrWorker::QUANTUM {
                    break result;
                }
            };
            if let Some(result) = result {
                if event_sender
                    .send(BackgroundAmrEvent::Finished {
                        serial,
                        result: Box::new(result),
                    })
                    .is_err()
                {
                    return;
                }
                break;
            }
            if event_sender
                .send(BackgroundAmrEvent::Progress {
                    serial,
                    kind: job.kind(),
                    phase: job.phase(),
                })
                .is_err()
            {
                return;
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_amr_worker(
    job_receiver: Receiver<BackgroundAmrCommand>,
    event_sender: Sender<BackgroundAmrEvent>,
) -> bool {
    std::thread::Builder::new()
        .name("funfern-amr".into())
        .spawn(move || run_amr_worker(job_receiver, event_sender))
        .is_ok()
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
fn spawn_amr_worker(
    job_receiver: Receiver<BackgroundAmrCommand>,
    event_sender: Sender<BackgroundAmrEvent>,
) -> bool {
    if !BROWSER_BACKGROUND_POOL_READY.load(Ordering::Acquire) {
        return false;
    }
    crate::set_browser_amr_worker_status("scheduled");
    rayon::spawn(move || run_amr_worker(job_receiver, event_sender));
    true
}

#[cfg(all(target_arch = "wasm32", not(feature = "browser-threads")))]
fn spawn_amr_worker(
    _job_receiver: Receiver<BackgroundAmrCommand>,
    _event_sender: Sender<BackgroundAmrEvent>,
) -> bool {
    false
}

/// Packs `candidate` for the device. A fresh generation starts its clock at
/// zero. A handoff's candidate is packed against `running_time`, the time the
/// run had reached when it was prepared: the device moves every drive the new
/// generation starts on by the time between that and its arrival, a phase step
/// `ω × delay` in f32. Packed against zero, the delay was the run's whole age,
/// and a drive started 36 hours in landed 0.02 to 0.05 rad off; against the
/// running time it is the preparation's own, a second or less.
pub(super) fn compile_gpu_upload(
    candidate: PreparedTopology,
    active: Option<Arc<PreparedTopology>>,
    time_step: f64,
    running_time: f64,
    runtime_serials: [u32; 4],
) -> Result<PreparedGpuUpload, String> {
    finish(pack_gpu_upload(
        candidate,
        active,
        time_step,
        running_time,
        runtime_serials,
        &Pace::default(),
    ))
}

/// [`compile_gpu_upload`], stopping between units of its work
/// (`funfern_core::pace`). On the M1 Max a pack at 87,000 nodes takes 250 to
/// 650 ms (2026-12-02): a fixed generation's wall inverts its trace system,
/// 420 to 510 ms of it at 1,061 to 1,085 trace nodes; a driven one's rows and
/// laws take most of the rest; serializing it 16 to 66 ms.
pub(super) async fn pack_gpu_upload(
    candidate: PreparedTopology,
    active: Option<Arc<PreparedTopology>>,
    time_step: f64,
    running_time: f64,
    runtime_serials: [u32; 4],
    pace: &Pace,
) -> Result<PreparedGpuUpload, String> {
    let clock = if candidate.fresh || active.is_none() {
        super::e2e::fresh_clock(time_step)?
    } else {
        CanonicalGpuClock {
            epoch_origin_seconds: running_time,
            ..CanonicalGpuClock::initial(time_step).map_err(|error| format!("{error:?}"))?
        }
    };
    let plan = compile_generation_plan(&candidate, time_step, clock, pace).await?;
    if candidate.fresh || active.is_none() {
        return Ok(PreparedGpuUpload {
            plan: CanonicalGpuUpload::serialized(plan, pace).await,
            transfer: None,
        });
    }
    let active = active.unwrap();
    let transfer = candidate
        .canonical_transfer
        .as_ref()
        .ok_or_else(|| "Canonical handoff maps are not prepared".to_owned())?;
    let runtime = CanonicalGpuRuntimeTransfer::from_primary_transfer_paced(
        &active.canonical_operator,
        &candidate.canonical_operator,
        &active.canonical_forcing,
        &candidate.canonical_forcing,
        &transfer.primary,
        runtime_serials,
        pace,
    )
    .await
    .map_err(|error| format!("{error:?}"))?;
    let runtime = if corrects_component_totals(&candidate, &active) {
        runtime
    } else {
        runtime.without_total_correction()
    };
    let gpu_transfer = CanonicalGpuTransferPlan::compile_prepared_paced(
        &active.canonical_operator,
        &candidate.canonical_operator,
        &active.canonical_forcing,
        &candidate.canonical_forcing,
        &transfer.primary,
        &transfer.complementary,
        &transfer.thin_gap,
        &transfer.outgoing,
        &runtime,
        pace,
    )
    .await
    .map_err(|error| format!("{error:?}"))?;
    // Two driven generations also carry a material runtime bank - each drive's
    // carrier phase and each material's Switch trajectory - and the handoff
    // checks that the transfer describes as many records as the plans hold. It
    // is also what keeps a pump's phase and a Switch mid-ramp across an edit
    // rather than restarting them from their authored anchors.
    //
    // The running generation's side is read off its prepared operators, not
    // packed again: the request holds its device buffers rather than the plan
    // they came from, and only its layout and its drives' identities are
    // read. Packing it once more cost as much memory as the candidate's own
    // plan, at the moment the handoff already holds both generations.
    let gpu_transfer = if active.driven() || candidate.driven() {
        let source = CanonicalGpuGenerationLayout::of_generation_paced(
            &active.canonical_operator,
            active.canonical_temporal_operator.as_deref(),
            pace,
        )
        .await
        .map_err(|error| format!("{error:?}"))?;
        let target = plan
            .layout_paced(pace)
            .await
            .map_err(|error| format!("{error:?}"))?;
        let gpu_transfer = gpu_transfer
            .with_temporal_material_runtime_of(&source, &target)
            .map_err(|error| format!("{error:?}"))?;
        // Gate O: an oscillator generation on either side carries the
        // integrated field across, starts it from zero, or drops it, and the
        // handoff refuses a transfer that does not say which.
        if source.integrated_count() != 0 || target.integrated_count() != 0 {
            gpu_transfer
                .with_integrated_field_of_paced(&transfer.primary, &source, &target, pace)
                .await
                .map_err(|error| format!("{error:?}"))?
        } else {
            gpu_transfer
        }
    } else {
        gpu_transfer
    };
    Ok(PreparedGpuUpload {
        plan: CanonicalGpuUpload::serialized(plan, pace).await,
        transfer: Some(CanonicalGpuTransferUpload::serialized(gpu_transfer, pace).await),
    })
}

/// The device plan for one prepared generation, driven or not.
async fn compile_generation_plan(
    prepared: &PreparedTopology,
    time_step: f64,
    clock: CanonicalGpuClock,
    pace: &Pace,
) -> Result<CanonicalGpuPlan, String> {
    match &prepared.canonical_temporal_operator {
        // At rest at the clock's own time: a handoff's candidate starts its
        // clock where the run is, and its transfer replaces this state on the
        // device; only a fresh one starts at zero. Built at zero, every driven
        // handoff was refused as soon as a run had advanced, since a temporal
        // plan holds its state and clock to one boundary.
        Some(temporal) => {
            let state = CanonicalTemporalWaveState::new_at(
                temporal,
                time_step,
                vec![0.0; temporal.base().degrees_of_freedom()],
                vec![Point2::default(); temporal.base().complementary_degrees_of_freedom()],
                clock.time(),
            )
            .map_err(|error| error.to_string())?;
            CanonicalGpuPlan::compile_temporal_paced(
                temporal,
                &state,
                &prepared.canonical_forcing,
                clock,
                pace,
            )
            .await
        }
        // A fixed generation inverts its trace system here, once, so the device
        // applies it in one pass where a driven one has to sweep.
        None => {
            let state =
                CanonicalWaveState::zero_paced(&prepared.canonical_operator, time_step, pace)
                    .await
                    .map_err(|error| error.to_string())?;
            CanonicalGpuPlan::compile_with_quadratic_paced(
                &prepared.canonical_operator,
                &prepared.operator,
                &state,
                &prepared.canonical_forcing,
                clock,
                pace,
            )
            .await
        }
    }
    .map_err(|error| format!("{error:?}"))
}

/// A pack the frame runs a slice at a time, where no thread takes it: the
/// static-host page whose worker pool did not start, which prepares on the
/// frame too. A pack there was one frame of 250 to 650 ms at 87,000 nodes
/// (C8.5); stepped, its units take 2 to 5 ms each (2026-12-03). Done, it
/// sends its result where a thread's goes.
pub(super) struct SteppedPack {
    pack: Stepped<Result<PreparedGpuUpload, String>>,
    sender: Sender<Result<PreparedGpuUpload, String>>,
}

impl SteppedPack {
    pub(super) fn new(
        sender: Sender<Result<PreparedGpuUpload, String>>,
        candidate: PreparedTopology,
        active: Option<Arc<PreparedTopology>>,
        time_step: f64,
        running_time: f64,
        runtime_serials: [u32; 4],
    ) -> Self {
        Self {
            pack: Stepped::new(async move {
                let pace = Pace::default();
                pack_gpu_upload(
                    candidate,
                    active,
                    time_step,
                    running_time,
                    runtime_serials,
                    &pace,
                )
                .await
            }),
            sender,
        }
    }

    /// Runs the pack's units until `lent` has passed, one at least. Whether
    /// it is done, and its result sent.
    pub(super) fn advance_for(&mut self, lent: std::time::Duration) -> bool {
        let started = bevy::platform::time::Instant::now();
        loop {
            if self.step() {
                return true;
            }
            if started.elapsed() >= lent {
                return false;
            }
        }
    }

    /// Runs `units` of the pack's units, for tests that decide when it is
    /// done. Whether it is, and its result sent.
    #[cfg(test)]
    pub(super) fn advance_units(&mut self, units: usize) -> bool {
        (0..units).any(|_| self.step())
    }

    fn step(&mut self) -> bool {
        let Some(result) = self.pack.step() else {
            return false;
        };
        let _ = self.sender.send(result);
        true
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn dispatch_gpu_upload_preparation(
    sender: Sender<Result<PreparedGpuUpload, String>>,
    candidate: PreparedTopology,
    active: Option<Arc<PreparedTopology>>,
    time_step: f64,
    running_time: f64,
    runtime_serials: [u32; 4],
) {
    let failure_sender = sender.clone();
    if std::thread::Builder::new()
        .name("funfern-gpu-pack".into())
        .spawn(move || {
            let _live = crate::live_resources::live_thread();
            let _ = sender.send(compile_gpu_upload(
                candidate,
                active,
                time_step,
                running_time,
                runtime_serials,
            ));
        })
        .is_err()
    {
        let _ = failure_sender.send(Err("Canonical GPU packing worker did not start".into()));
    }
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub(super) fn dispatch_gpu_upload_preparation(
    sender: Sender<Result<PreparedGpuUpload, String>>,
    candidate: PreparedTopology,
    active: Option<Arc<PreparedTopology>>,
    time_step: f64,
    running_time: f64,
    runtime_serials: [u32; 4],
) {
    if BROWSER_BACKGROUND_POOL_READY.load(Ordering::Acquire) {
        crate::set_browser_gpu_pack_status("scheduled");
        rayon::spawn(move || {
            let _live = crate::live_resources::live_thread();
            let _ = sender.send(compile_gpu_upload(
                candidate,
                active,
                time_step,
                running_time,
                runtime_serials,
            ));
        });
    } else {
        let _ = sender.send(compile_gpu_upload(
            candidate,
            active,
            time_step,
            running_time,
            runtime_serials,
        ));
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "browser-threads")))]
pub(super) fn dispatch_gpu_upload_preparation(
    sender: Sender<Result<PreparedGpuUpload, String>>,
    candidate: PreparedTopology,
    active: Option<Arc<PreparedTopology>>,
    time_step: f64,
    running_time: f64,
    runtime_serials: [u32; 4],
) {
    let _ = sender.send(compile_gpu_upload(
        candidate,
        active,
        time_step,
        running_time,
        runtime_serials,
    ));
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::topology_editor::TopologyAcceptance;
    use funfern_core::test_scenes::*;

    /// The gallery scene `name` prepared at `edge` from nothing, and again a
    /// little finer as a remesh handed off from it: the running generation,
    /// and the candidate as prepared, before its commit releases the handoff
    /// maps a pack reads.
    fn running_and_remeshed(name: &str, edge: f64) -> (Arc<PreparedTopology>, PreparedTopology) {
        use crate::topology_editor::TopologyEditor;
        use crate::topology_examples::catalog;
        use crate::topology_runtime::TopologyRuntime;
        let example = catalog()
            .iter()
            .find(|example| example.name == name)
            .unwrap();
        let editor = TopologyEditor::from_document(example.document.clone()).unwrap();
        let mut runtime = TopologyRuntime::default();
        let mut prepare = |edge: f64, fresh: bool| {
            let domain = editor.document.model.accepted.geometry.domain;
            let options = MeshingOptions {
                target_edge_length: edge,
                curve_tolerance: (edge * 0.02).min(5e-4),
                ..MeshingOptions::default()
            }
            .sized_for_area(domain.width() * domain.height());
            let token = runtime
                .request(
                    editor.revision,
                    &editor.document,
                    editor.compiled_accepted.clone(),
                    options,
                    fresh,
                )
                .unwrap();
            loop {
                if let Some(result) = runtime.advance(1 << 16) {
                    result.unwrap();
                    let prepared = runtime.ready().unwrap().clone();
                    runtime.commit_ready(token).unwrap();
                    return prepared;
                }
            }
        };
        let running = Arc::new(prepare(edge, true));
        let remeshed = prepare(0.97 * edge, false);
        (running, remeshed)
    }

    /// C8.5 left the pack one step where the page has no thread for it, a
    /// frame of 250 to 650 ms at 87,000 nodes on the M1 Max. Paced, it stops
    /// at least once for every 4,096 of the nodes and samples it packs, and
    /// stepped a unit at a time it packs what it packs at once, byte for
    /// byte: a fixed generation whose wall's trace it inverts, a driven one,
    /// and one carrying an integrated field, each fresh and handed off.
    #[test]
    fn a_pack_stepped_a_unit_at_a_time_packs_what_it_packs_at_once() {
        use funfern_core::pace::Stepped;
        for name in ["Double slit", "Parametric pump", "Josephson line"] {
            let (running, remeshed) = running_and_remeshed(name, 0.06);
            match name {
                "Double slit" => assert!(
                    running.canonical_operator.outgoing_boundary().is_some() && !running.driven()
                ),
                "Parametric pump" => assert!(running.driven()),
                _ => assert!(
                    CanonicalGpuGenerationLayout::of_generation(
                        &running.canonical_operator,
                        running.canonical_temporal_operator.as_deref(),
                    )
                    .unwrap()
                    .integrated_count()
                        > 0
                ),
            }
            let step = running.recommended_time_step();
            let handoff_step = remeshed.recommended_time_step().min(step);
            for (label, candidate, active, time_step, running_time) in [
                ("fresh", (*running).clone(), None, step, 0.0),
                (
                    "handoff",
                    remeshed.clone(),
                    Some(running.clone()),
                    handoff_step,
                    37.25,
                ),
            ] {
                let sites = candidate.canonical_operator.degrees_of_freedom()
                    + candidate
                        .canonical_operator
                        .complementary_degrees_of_freedom();
                let at_once = compile_gpu_upload(
                    candidate.clone(),
                    active.clone(),
                    time_step,
                    running_time,
                    [1, 2, 3, 4],
                )
                .unwrap();
                let mut stepped = Stepped::new(async move {
                    let pace = Pace::default();
                    pack_gpu_upload(
                        candidate,
                        active,
                        time_step,
                        running_time,
                        [1, 2, 3, 4],
                        &pace,
                    )
                    .await
                });
                let mut units = 1;
                let stepped = loop {
                    if let Some(result) = stepped.step() {
                        break result.unwrap();
                    }
                    units += 1;
                };
                assert!(
                    units * 4096 >= sites,
                    "{name}, {label}: {sites} nodes and samples packed in {units} units"
                );
                assert_eq!(
                    stepped.plan.digest(),
                    at_once.plan.digest(),
                    "{name}, {label}"
                );
                assert_eq!(
                    stepped
                        .transfer
                        .as_ref()
                        .map(CanonicalGpuTransferUpload::digest),
                    at_once
                        .transfer
                        .as_ref()
                        .map(CanonicalGpuTransferUpload::digest),
                    "{name}, {label}"
                );
                assert_eq!(stepped.transfer.is_some(), label == "handoff", "{name}");
            }
        }
    }

    /// A handoff describes the running generation from its prepared operators
    /// instead of packing it again. That description has to be the one its
    /// packed plan carries, for every kind of generation the gallery holds:
    /// fixed, driven, nonlinear and oscillating.
    #[test]
    fn a_generations_layout_reads_the_same_off_its_operators_as_off_its_plan() {
        use crate::topology_editor::TopologyEditor;
        use crate::topology_examples::catalog;
        use crate::topology_runtime::TopologyRuntime;
        for example in catalog() {
            let editor = TopologyEditor::from_document(example.document.clone()).unwrap();
            let mut runtime = TopologyRuntime::default();
            let token = runtime
                .request(
                    editor.revision,
                    &editor.document,
                    editor.compiled_accepted.clone(),
                    MeshingOptions {
                        target_edge_length: 0.2,
                        ..MeshingOptions::default()
                    },
                    true,
                )
                .unwrap();
            let prepared = loop {
                if let Some(result) = runtime.advance(1 << 16) {
                    result.unwrap();
                    break runtime.commit_ready(token).unwrap();
                }
            };
            let step = prepared.recommended_time_step();
            let plan = finish(compile_generation_plan(
                &prepared,
                step,
                CanonicalGpuClock::initial(step).unwrap(),
                &Pace::default(),
            ))
            .unwrap();
            assert_eq!(
                CanonicalGpuGenerationLayout::of_generation(
                    &prepared.canonical_operator,
                    prepared.canonical_temporal_operator.as_deref(),
                )
                .unwrap(),
                plan.layout().unwrap(),
                "{}",
                example.name
            );
        }
    }

    /// Adding a hole, and taking it away again, used to be refused about half
    /// the time: the handoff enforced an area-weighted share of the old flux
    /// total, and a hole across a wave crest removes more than its area's
    /// share. An edit has no total to enforce; a remesh of the same geometry
    /// still does.
    #[test]
    fn only_a_remesh_of_the_same_geometry_restores_component_totals() {
        fn prepare(state: &mut Playground, edge: f64, fresh: bool) -> Arc<PreparedTopology> {
            let options = MeshingOptions {
                target_edge_length: edge,
                ..MeshingOptions::default()
            };
            let token = state
                .runtime
                .request(
                    state.editor.revision,
                    &state.editor.document,
                    state.editor.compiled_accepted.clone(),
                    options,
                    fresh,
                )
                .unwrap();
            for _ in 0..1_000_000 {
                if let Some(result) = state.runtime.advance(4096) {
                    result.unwrap();
                    // As prepared: the commit releases the handoff maps the
                    // pack below reads, as the app packs before it commits.
                    let prepared = Arc::new(state.runtime.ready().unwrap().clone());
                    state.runtime.commit_ready(token).unwrap();
                    return prepared;
                }
            }
            panic!("topology preparation did not finish");
        }
        let mut state = Playground {
            editor: crate::topology_editor::TopologyEditor::default(),
            ..Playground::default()
        };
        test_support::settle(&mut state.editor);
        let plain = prepare(&mut state, 0.18, true);

        state
            .editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.3, 0.2), 0.2),
                crate::topology_editor::ClosedCurvePurpose::Hole,
            )
            .unwrap();
        test_support::settle(&mut state.editor);
        let holed = prepare(&mut state, 0.18, false);
        assert!(holed.canonical_transfer.is_some(), "the hole is a handoff");
        assert!(!corrects_component_totals(&holed, &plain));

        let refined = prepare(&mut state, 0.12, false);
        assert!(
            refined.canonical_transfer.is_some(),
            "the refinement is a handoff"
        );
        assert!(corrects_component_totals(&refined, &holed));

        assert!(state.editor.undo());
        test_support::settle(&mut state.editor);
        let refilled = prepare(&mut state, 0.12, false);
        assert!(!corrects_component_totals(&refilled, &refined));
    }

    /// An adaptation a dormant estimate asked for carries a leftover and
    /// keeps no totals; one a live estimate asked for keeps them, as any
    /// remesh of the same geometry does.
    #[test]
    fn a_dormant_adaptation_carries_without_its_totals() {
        let mut state = Playground {
            editor: crate::topology_editor::TopologyEditor::default(),
            ..Playground::default()
        };
        test_support::settle(&mut state.editor);
        let token = state
            .runtime
            .request(
                state.editor.revision,
                &state.editor.document,
                state.editor.compiled_accepted.clone(),
                MeshingOptions {
                    target_edge_length: 0.18,
                    ..MeshingOptions::default()
                },
                true,
            )
            .unwrap();
        let finish = |state: &mut Playground| {
            for _ in 0..1_000_000 {
                if let Some(result) = state.runtime.advance(4096) {
                    return result.unwrap();
                }
            }
            panic!("topology preparation did not finish");
        };
        assert_eq!(finish(&mut state), token);
        let plain = state.runtime.commit_ready(token).unwrap();
        for carries in [true, false] {
            let mut mesh = (*plain.mesh).clone();
            mesh.mesh_revision = state.runtime.reserve_mesh_revision();
            state
                .runtime
                .request_adapted_carrying(mesh, carries)
                .unwrap();
            finish(&mut state);
            let adapted = state.runtime.ready().unwrap();
            assert!(adapted.adapted);
            assert_eq!(corrects_component_totals(adapted, &plain), carries);
        }
    }

    /// Reported: a drive took over the runtime of whichever drive had its
    /// position. Boundaries compile ahead of the point source, so a driven
    /// side added before it took the point source's phase and integrated-rate
    /// anchor, `[Some(0), None]`, and the point source started over.
    #[test]
    fn a_drive_carries_on_from_the_source_that_authored_it() {
        fn prepare(state: &mut Playground, fresh: bool) -> Arc<PreparedTopology> {
            let token = state
                .runtime
                .request(
                    state.editor.revision,
                    &state.editor.document,
                    state.editor.compiled_accepted.clone(),
                    MeshingOptions::default(),
                    fresh,
                )
                .unwrap();
            for _ in 0..1_000_000 {
                if let Some(result) = state.runtime.advance(4096) {
                    result.unwrap();
                    let prepared = Arc::new(state.runtime.ready().unwrap().clone());
                    state.runtime.commit_ready(token).unwrap();
                    return prepared;
                }
            }
            panic!("topology preparation did not finish");
        }
        fn drive_sources(before: &PreparedTopology, after: &PreparedTopology) -> Vec<Option<u32>> {
            let transfer = after.canonical_transfer.as_ref().unwrap();
            CanonicalGpuRuntimeTransfer::from_primary_transfer(
                &before.canonical_operator,
                &after.canonical_operator,
                &before.canonical_forcing,
                &after.canonical_forcing,
                &transfer.primary,
                [0; 4],
            )
            .unwrap()
            .drive_sources
        }
        let mut state = Playground {
            editor: crate::topology_editor::TopologyEditor::default(),
            ..Playground::default()
        };
        test_support::settle(&mut state.editor);
        let set_left = |state: &mut Playground, condition| {
            let left = [funfern_core::OuterSide::Left].into_iter().collect();
            state.editor.set_outer_condition(&left, condition).unwrap();
            test_support::settle(&mut state.editor);
        };
        let plain = prepare(&mut state, true);
        set_left(
            &mut state,
            funfern_core::OuterBoundaryCondition::Neumann {
                signal: funfern_core::TimeSignal::default(),
            },
        );
        let driven = prepare(&mut state, false);
        assert_eq!(drive_sources(&plain, &driven), [None, Some(0)]);
        set_left(&mut state, funfern_core::OuterBoundaryCondition::Reflecting);
        let undriven = prepare(&mut state, false);
        assert_eq!(drive_sources(&driven, &undriven), [Some(1)]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn background_worker_returns_a_candidate_to_the_runtime_transaction() {
        let mut state = Playground::default();
        assert!(state.background_preparation.is_some());
        for _ in 0..100_000 {
            state.editor.validate_frame(64);
            if state.editor.acceptance != TopologyAcceptance::Pending {
                break;
            }
        }
        assert_eq!(state.editor.acceptance, TopologyAcceptance::Valid);
        state.request_runtime();
        assert!(state.runtime.phase().is_some());

        state.advance_runtime_preparation();
        assert!(state.runtime.phase().is_none());
        assert!(state.preparation_in_progress());

        let started = std::time::Instant::now();
        while state.runtime.ready().is_none()
            && state.runtime.last_error().is_none()
            && started.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::yield_now();
            state.advance_runtime_preparation();
        }
        assert!(state.runtime.last_error().is_none());
        assert!(
            state.runtime.ready().is_some(),
            "native preparation timed out"
        );
        assert!(state.handoff.ready.is_some());
    }

    /// RT-8 of the 2026-10-20 review: a worker that stopped, as a panic in a
    /// native job stops it, read as one with nothing to say yet, so the job
    /// it held stood preparing for good and nothing was reported. It fails
    /// that job, is reported, and is replaced.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_stopped_preparation_worker_fails_its_job_and_is_replaced() {
        let mut state = Playground::default();
        settle(&mut state.editor);
        state.request_runtime();
        let job = state
            .runtime
            .take_preparing_job()
            .expect("a job to hand out");
        let token = job.token();
        // The worker took the job and stopped: its end of the channel is gone.
        let (sender, _jobs) = mpsc::channel();
        let (_, events) = mpsc::channel();
        state.background_preparation = Some(BackgroundPreparationWorker {
            sender,
            receiver: Mutex::new(events),
            token: Some(token),
            phase: Some(job.phase()),
            detail: Some(job.detail()),
            timing: Some(job.timing()),
        });
        assert!(state.preparation_in_progress());
        state.advance_runtime_preparation();
        assert!(
            !state.preparation_in_progress(),
            "the job is not left preparing"
        );
        assert!(
            state
                .runtime
                .last_error()
                .is_some_and(|failure| failure.token == token)
        );
        assert!(state.diagnostics_warning());
        assert!(
            state
                .background_preparation
                .as_ref()
                .is_some_and(|worker| worker.token.is_none()),
            "a fresh worker takes the next job"
        );
    }

    /// RT-8 of the 2026-10-20 review, for the AMR worker: an adaptation it
    /// held stood running for good.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_stopped_amr_worker_fails_its_adaptation_and_is_replaced() {
        let mut state = Playground::default();
        let (sender, _jobs) = mpsc::channel();
        let (_, events) = mpsc::channel();
        state.background_amr = Some(BackgroundAmrWorker {
            sender,
            receiver: Mutex::new(events),
            next_serial: 1,
            active_serial: Some(1),
            kind: Some(BackgroundAmrKind::Adaptation),
            phase: Some("Adapting mesh"),
        });
        state.adaptation.mesh_source = Some(AdaptationSource {
            mesh_revision: 1,
            geometry_revision: 1,
        });
        assert!(state.adaptation_in_flight());
        state.drain_background_amr();
        assert!(
            !state.adaptation_in_flight(),
            "the adaptation is not left running"
        );
        assert!(state.adaptation.error.is_some() && state.diagnostics_warning());
        assert!(
            state
                .background_amr
                .as_ref()
                .is_some_and(|worker| worker.kind.is_none()),
            "a fresh worker takes the next job"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn background_amr_worker_finishes_a_mesh_transaction() {
        let scene = TopologyScene::default();
        let Meshed { mesh, plan, .. } = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.2,
                ..Default::default()
            },
        )
        .unwrap();
        let mesh = Arc::new(mesh);
        let job = MeshAdaptationJob::new_topology(
            mesh.clone(),
            &plan,
            MeshAdaptationState::from_mesh(&mesh),
            2,
            Arc::new(|_, _| 0.2),
            MeshAdaptationOptions {
                minimum_target_edge_length: 0.01,
                maximum_target_edge_length: 0.3,
                max_refinement_changes: 0,
                max_coarsening_changes: 0,
                ..Default::default()
            },
        );
        let mut worker = BackgroundAmrWorker::spawn().expect("native AMR worker");
        worker
            .submit(BackgroundAmrJob::Adaptation(Box::new(job)))
            .map_err(|_| ())
            .unwrap();

        let started = std::time::Instant::now();
        loop {
            for event in worker.drain() {
                if let BackgroundAmrEvent::Finished { result, .. } = event {
                    let BackgroundAmrResult::Adaptation(result) = *result else {
                        panic!("wrong AMR result kind");
                    };
                    let result = result.unwrap();
                    assert_eq!(result.report.topology_changes, 0);
                    return;
                }
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "native AMR worker timed out"
            );
            std::thread::yield_now();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn background_amr_worker_prepares_the_canonical_supplement() {
        let mut scene = initial();
        scene.outer_boundaries =
            OuterBoundaryConditions::uniform(OuterBoundaryCondition::Reflecting);
        let mesh = Arc::new(
            meshed(
                &scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.2,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let operator =
            Arc::new(assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap());
        let canonical = Arc::new(
            CanonicalWaveOperator::compile(
                &mesh,
                &operator,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap(),
        );
        let forcing = Arc::new(CanonicalForcing::none(&canonical));
        let dofs = operator.degrees_of_freedom();
        let snapshot = QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: vec![0.0; dofs],
            velocity: vec![0.0; dofs],
            acceleration: vec![0.0; dofs],
            volume_acceleration: vec![0.0; dofs],
            time: 0.01,
            time_step: 0.01,
        };
        let canonical_snapshot = CanonicalIndicatorSnapshot {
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
            auxiliary: Vec::new(),
            previous_auxiliary: Vec::new(),
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: 0.01,
            time_step: 0.01,
        };
        let job = AmrIndicatorJob::with_canonical(
            SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                operator,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot,
                SolutionIndicatorOptions::default(),
            ),
            Arc::new(mesh.mesh.clone()),
            canonical,
            forcing,
            IndicatorSnapshots {
                canonical: canonical_snapshot,
                temporal: None,
                field_read: FieldRead::Solver,
            },
        );
        assert_eq!(job.phase(), "Preparing canonical AMR estimate");

        let mut worker = BackgroundAmrWorker::spawn().expect("native AMR worker");
        worker
            .submit(BackgroundAmrJob::Indicator(Box::new(job)))
            .map_err(|_| ())
            .unwrap();

        let started = std::time::Instant::now();
        loop {
            for event in worker.drain() {
                if let BackgroundAmrEvent::Finished { result, .. } = event {
                    let BackgroundAmrResult::Indicator(result) = *result else {
                        panic!("wrong AMR result kind");
                    };
                    let result = result.unwrap();
                    assert_eq!(result.report.canonical_drift_contribution, 0.0);
                    assert_eq!(result.report.complementary_recovery_contribution, 0.0);
                    return;
                }
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "native canonical AMR worker timed out"
            );
            std::thread::yield_now();
        }
    }
}
