//! Driving the solver runtime: preparation phases, the handoff transaction,
//! and the per-frame refresh that commits a candidate and advances the wave.

use super::coordinator::Press;
use crate::canonical_gpu::{
    CANONICAL_FAILURE_NON_FINITE, CanonicalGpuClock, CanonicalGpuDisplay,
    CanonicalGpuHandoffOutcome, CanonicalGpuLiveEvent, CanonicalGpuPlan, CanonicalGpuRequest,
    CanonicalGpuUpload, LiveEventRefusal, canonical_failure_description,
};
use crate::drawn_pacing::PacingNote;
use crate::gpu_frame_timer::GpuFrameReading;
use crate::topology_editor::TopologyAcceptance;
use crate::topology_runtime::{
    PreparedSolverUpdate, PreparedTopology, TopologyPreparationError, TopologyPreparationPhase,
    TopologyPreparationTiming, TopologyToken,
};
use crate::wave_gpu::{VectorOverlayDisplay, WaveGpuRequest};
use bevy::platform::time::Instant;
use bevy::prelude::*;
use bevy::render::storage::ShaderBuffer;
use funfern_core::*;
use funfern_protocol::Acceptance;
use funfern_protocol::decisions::{
    FaultSeen, LiveEventFallback, RequestSeen, Route, Settlement, Supervision, Update, UploadSeen,
    carry, live_event_fallback, request_due, settle_upload, standing, steps_withheld,
    supervise_fault, upload_may_begin,
};
use std::sync::{
    Arc, Mutex,
    mpsc::{self},
};

use super::*;

/// Marks the frame's start: how long the thread waited since the last
/// frame's work ended, and kept, how long it waited before that.
pub(crate) fn frame_began(mut state: ResMut<Playground>) {
    state.pacing.begin_frame();
}

/// Marks the end of the frame's work on this thread.
pub(crate) fn frame_work_ended(mut state: ResMut<Playground>) {
    state.pacing.end_frame_work();
}

impl Playground {
    /// Wall time a frame lends to topology preparation at least. The runtime
    /// checks the deadline between individual work units, including each
    /// formula-heavy canonical element, so this remains a latency bound
    /// rather than only an average throughput target.
    const PREPARATION_FRAME_BUDGET: std::time::Duration = std::time::Duration::from_millis(4);
    /// Wall time a frame lends at least to the other jobs that run here when
    /// no worker takes them: a handoff's stationary flux, and the AMR
    /// estimate and adaptation.
    pub(super) const COOPERATIVE_FRAME_BUDGET: std::time::Duration =
        std::time::Duration::from_millis(2);

    /// Candidate state can live either in the cooperative runtime runner or in
    /// a background worker. Keep that placement detail out of UI/status policy.
    pub(super) fn preparation_phase(&self) -> Option<TopologyPreparationPhase> {
        self.runtime.phase().or_else(|| {
            self.background_preparation
                .as_ref()
                .and_then(|worker| worker.phase)
        })
    }

    pub(super) fn preparation_detail(&self) -> Option<&'static str> {
        self.runtime.detail().or_else(|| {
            self.background_preparation
                .as_ref()
                .and_then(|worker| worker.detail)
        })
    }

    pub(super) fn preparation_timing(&self) -> Option<TopologyPreparationTiming> {
        self.runtime.preparing_timing().or_else(|| {
            self.background_preparation
                .as_ref()
                .and_then(|worker| worker.timing)
        })
    }

    /// The host side of dropping a replaced scene's generation, beside the
    /// device's `CanonicalGpuRequest::clear`: no active topology, nothing
    /// uploading or committing, and the clock, the live-event serials, the
    /// probe traces, the exposures and adaptation back where launch has them.
    /// The new scene's first request then sees nothing active and prepares a
    /// fresh full build, which is the launch path.
    pub(super) fn drop_generation(&mut self) {
        self.runtime.clear_active();
        self.coordinator.dropped();
        self.sim_time_offset = 0.0;
        self.sim_time_step = 0.0;
        self.pacing.accumulator = 0.0;
        self.device_status.step_backlog = 0;
        self.probe_recorders.upload = None;
        self.restart_probe_traces();
        self.clear_exposures();
        // The arrow lattices are the outgoing scene's: kept, they were drawn
        // over the new scene and fed its exposure peak until a layout of the
        // new generation replaced them, so a quieter scene's arrows stayed
        // faded for 16 s or more, or vanished (UI-12 of the 2026-10-20
        // review). A failed layout was the old scene's too.
        self.vector_overlay.layout = None;
        self.vector_overlay.previous_layout = None;
        self.vector_overlay.failed_layout = None;
        self.reset_adaptation();
    }

    pub(super) fn preparation_in_progress(&self) -> bool {
        self.preparation_phase().is_some()
    }

    /// A preparation worker that stopped, which only a defect does, fails the
    /// job it held and is replaced, with the diagnostics warning lit. The
    /// next job runs on the new worker.
    fn replace_stopped_preparation_worker(&mut self) {
        let Some(worker) = self.background_preparation.take() else {
            return;
        };
        #[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
        crate::set_browser_preparation_worker_status("stopped");
        if let (Some(token), Some(phase)) = (worker.token, worker.phase) {
            self.runtime
                .finish_external_preparation(Err(TopologyPreparationError {
                    token,
                    phase,
                    message: "the preparation worker stopped".into(),
                }));
        }
        self.message = "The preparation worker stopped and was restarted".into();
        self.event_log.unseen_error = true;
        self.background_preparation = BackgroundPreparationWorker::spawn();
    }

    /// Advances candidate assembly without making its execution placement part
    /// of the topology transaction. Native and cross-origin-isolated browser
    /// builds hand the immutable job to one long-lived worker; failed worker
    /// bootstrap or channels use the existing bounded cooperative runner.
    pub(super) fn advance_runtime_preparation(&mut self) {
        #[cfg(test)]
        if let Some(slices) = self.test_hooks.preparation_grant {
            for _ in 0..slices {
                if self.runtime.preparing_timing().is_none() {
                    break;
                }
                match self.runtime.advance(4096) {
                    Some(Ok(_)) => {
                        self.protocol_log.push(ProtocolNote::Prepared(true));
                        self.handoff.ready = Some(Instant::now());
                    }
                    Some(Err(_)) => self.protocol_log.push(ProtocolNote::Prepared(false)),
                    None => {}
                }
            }
            return;
        }
        let events = self
            .background_preparation
            .as_ref()
            .map_or_else(Vec::new, BackgroundPreparationWorker::drain);
        for event in events {
            #[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
            if matches!(event, BackgroundPreparationEvent::WorkerStarted) {
                crate::set_browser_preparation_worker_status("active");
            }
            if matches!(event, BackgroundPreparationEvent::Stopped) {
                self.replace_stopped_preparation_worker();
                continue;
            }
            if let Some(worker) = &mut self.background_preparation {
                worker.observe(&event);
            }
            if let BackgroundPreparationEvent::Finished { result, .. } = event {
                let settled = self.runtime.finish_external_preparation(*result);
                self.protocol_log.push(match &settled {
                    Some(settled) => ProtocolNote::Prepared(settled.is_ok()),
                    None => ProtocolNote::Discarded,
                });
                if let Some(Ok(_)) = settled {
                    self.handoff.ready = Some(Instant::now());
                }
            }
        }

        if let Some(job) = self.runtime.take_preparing_job() {
            let rejected = match &mut self.background_preparation {
                Some(worker) => worker.submit(job),
                None => Some(Box::new(job)),
            };
            if let Some(job) = rejected {
                self.background_preparation = None;
                self.runtime.restore_preparing_job(*job);
            }
        }

        if self.background_preparation.is_some() {
            return;
        }

        if !self.runtime.is_preparing() {
            return;
        }
        let lent = self.pacing.frame_lends(Self::PREPARATION_FRAME_BUDGET);
        let started = Instant::now();
        let advanced = self.runtime.advance_for(lent);
        self.pacing
            .frame_spent(Self::PREPARATION_FRAME_BUDGET, started.elapsed());
        if let Some(Ok(_)) = advanced {
            self.handoff.ready = Some(Instant::now());
        }
    }

    /// Whether the document as it stands takes a new request: the
    /// protocol's [`request_due`], of what the host holds now.
    pub(super) fn request_is_due(&self) -> bool {
        let acceptance = match self.editor.acceptance {
            TopologyAcceptance::Pending => Acceptance::Pending,
            TopologyAcceptance::Valid => Acceptance::Valid,
            TopologyAcceptance::Invalid(_) => Acceptance::Invalid,
        };
        request_due(RequestSeen {
            acceptance,
            standing: standing(
                acceptance,
                self.editor.revision,
                self.coordinator.requested_revision,
                || {
                    self.coordinator
                        .requested_inputs
                        .as_ref()
                        .is_some_and(|inputs| inputs.read(&self.editor.document))
                },
            ),
            requested: self.coordinator.requested_revision,
            same_edge: self.coordinator.requested_edge
                == self.editor.document.presentation.mesh_edge,
            remesh: self.coordinator.remesh_requested,
            in_flight: self.preparation_in_progress(),
            active: self
                .runtime
                .active()
                .map(|active| active.bundle.token.document_revision),
            failed: self
                .runtime
                .last_error()
                .map(|failure| failure.token.document_revision),
        })
    }

    pub(super) fn request_runtime(&mut self) {
        if self.editor.editing()
            || self.mesh_edge_dragging
            || self.coordinator.source_commit.is_some()
        {
            return;
        }
        if !self.request_is_due() {
            return;
        }
        let domain = self.editor.document.model.accepted.geometry.domain;
        let options = MeshingOptions {
            target_edge_length: self.editor.document.presentation.mesh_edge,
            curve_tolerance: (self.editor.document.presentation.mesh_edge * 0.02).min(5e-4),
            ..MeshingOptions::default()
        }
        .sized_for_area(domain.width() * domain.height());
        let fresh = starts_from_zero(
            self.runtime.active().is_some(),
            self.coordinator.reset_requested,
            self.coordinator.fresh_requested,
        );
        if std::mem::take(&mut self.coordinator.remesh_requested) {
            self.runtime.request_full_rebuild();
        }
        self.runtime
            .set_preserve_adaptation(self.editor.document.presentation.adaptation.enabled);
        let require_solver_handoff = self.coordinator.uploaded_time_step > 0.0
            && self.runtime.active().is_some_and(|active| {
                let wanted = paced_time_step(
                    active.recommended_time_step(),
                    self.editor.document.presentation.simulation_speed,
                );
                (wanted - self.coordinator.uploaded_time_step).abs()
                    > 1.0e-12
                        * wanted
                            .abs()
                            .max(self.coordinator.uploaded_time_step.abs())
                            .max(1.0)
            });
        match self.runtime.request_with_handoff(
            self.editor.revision,
            &self.editor.document,
            self.editor.compiled_accepted.clone(),
            options,
            fresh,
            require_solver_handoff,
        ) {
            Ok(token) => {
                self.protocol_log.push(ProtocolNote::Requested(token));
                self.coordinator.requested(
                    self.editor.revision,
                    PreparedInputs::of(&self.editor.document),
                    self.editor.document.presentation.mesh_edge,
                );
                self.handoff.begin();
            }
            // The runtime holds the failure for this revision, which lights
            // the diagnostics warning and accounts for the revision.
            Err(error) => {
                self.coordinator.request_failed(
                    self.editor.revision,
                    PreparedInputs::of(&self.editor.document),
                    self.editor.document.presentation.mesh_edge,
                );
                self.message = error;
            }
        }
    }
    /// Packs `candidate` for the device off the frame where a thread takes
    /// it, and returns it for the frame to run a slice at a time where none
    /// does; in tests that ask for it, on the frame at once or when they say,
    /// so that when the device sees it is theirs to say.
    fn dispatch_pack(
        &mut self,
        sender: mpsc::Sender<Result<PreparedGpuUpload, String>>,
        candidate: PreparedTopology,
        active: Option<Arc<PreparedTopology>>,
        time_step: f64,
        runtime_serials: [u32; 4],
    ) -> Option<SteppedPack> {
        let running_time = self.simulated_time();
        #[cfg(test)]
        if let Some(held) = &mut self.test_hooks.held_packs {
            held.push(HeldPack {
                sender,
                candidate,
                active,
                time_step,
                running_time,
                runtime_serials,
            });
            return None;
        }
        #[cfg(test)]
        if self.test_hooks.pack_inline {
            let _ = sender.send(compile_gpu_upload(
                candidate,
                active,
                time_step,
                running_time,
                runtime_serials,
            ));
            return None;
        }
        // Where the preparation has no worker, nor does the pack: the
        // static-host page whose pool did not start, and natively a worker
        // that refused its job. Both run on the frame, a slice at a time.
        if self.background_preparation.is_none() {
            return Some(SteppedPack::new(
                sender,
                candidate,
                active,
                time_step,
                running_time,
                runtime_serials,
            ));
        }
        dispatch_gpu_upload_preparation(
            sender,
            candidate,
            active,
            time_step,
            running_time,
            runtime_serials,
        );
        None
    }

    /// A recorder whose pipeline failed for good records nothing, and the
    /// steps go on without it; only a defect fails a shader the suite builds,
    /// so it lights the diagnostics warning, once (PR-11 of the 2026-10-20
    /// review: waited for, it held the solver at step 0 with nothing said).
    fn report_recorder_failure(&mut self, failed: bool) {
        if failed && !self.event_log.recorder_failure_reported {
            self.event_log.recorder_failure_reported = true;
            self.message =
                "A probe or far-field recorder's shader failed to build: it records nothing".into();
            self.event_log.unseen_error = true;
        }
    }

    fn record_handoff(&mut self, active: &Arc<PreparedTopology>) {
        self.handoff.record(active);
        // A fallback is only in the record until the next transaction replaces
        // it, and the record says nothing about how often one has happened.
        if let Some(fallback) = &active.repair_fallback {
            self.event_log.pending_repairs.push(fallback.clone());
        }
    }

    fn commit_in_place(&mut self, token: TopologyToken, message: &'static str) {
        match self.runtime.commit_ready(token) {
            Ok(_) => {
                if let Some(worker) = &mut self.background_amr {
                    worker.cancel_kind(BackgroundAmrKind::Indicator);
                }
                self.adaptation.indicator_job = None;
                self.adaptation.indicator_completed = None;
                self.adaptation.indicator_source = None;
                self.adaptation.indicator_result = None;
                self.adaptation.last_analyzed_step = None;
                self.message = message.into();
                // No generation was installed, so the last handoff's record
                // stands: recorded here, with next to no pack and upload, it
                // shortened the lead `fire_times` gives the next fire that
                // takes a generation (UI-11 of the 2026-10-20 review). The
                // timeline this commit began is over.
                self.handoff.clear();
            }
            Err(error) => self.message = error,
        }
    }

    fn finish_source_commit(&mut self, request: &CanonicalGpuRequest) {
        let Some(pending) = self.coordinator.source_commit.as_ref() else {
            return;
        };
        let processed = request.stats().processed_event();
        if processed < pending.serial {
            return;
        }
        let pending = self.coordinator.source_commit.take().unwrap();
        self.coordinator.canonical_event_observed = processed;
        let rejection = request.stats().event_rejection();
        if rejection != 0 {
            self.runtime.reject_ready(
                pending.token,
                format!("Canonical source update failed (failure code {rejection})"),
            );
            self.message = format!(
                "Canonical source update was rejected without changing the accepted state (failure code {rejection})"
            );
            self.event_log.unseen_error = true;
        } else {
            self.commit_in_place(pending.token, "Simulation sources committed");
        }
    }

    /// Whether `candidate`, paced, steps at the step the device runs.
    fn same_time_step(&self, candidate: &PreparedTopology) -> bool {
        let wanted = paced_time_step(
            candidate.recommended_time_step(),
            self.editor.document.presentation.simulation_speed,
        );
        (wanted - self.coordinator.uploaded_time_step).abs()
            <= 1.0e-12
                * wanted
                    .abs()
                    .max(self.coordinator.uploaded_time_step.abs())
                    .max(1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refresh_runtime(
        &mut self,
        request: &mut CanonicalGpuRequest,
        display: &CanonicalGpuDisplay,
        recorders: &mut WaveGpuRequest,
        vector_display: &VectorOverlayDisplay,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        delta: f64,
    ) {
        if std::mem::take(&mut self.coordinator.drop_requested) {
            request.clear(assets, commands);
            recorders.clear_recorders(assets, commands);
            self.drop_generation();
        }
        request.set_grid_scale_filter(self.editor.document.presentation.grid_scale_filter);
        if let Some(generation) = self.field_display.restart_at_generation
            && display.generation >= generation
        {
            self.field_display.restart_at_generation = None;
            self.restart_exposures_after_handoff(true);
        }
        // The runtime the display reads through until a snapshot and the
        // clock next agree (UI-3 of the 2026-10-20 review).
        if let Some(active) = self.runtime.active()
            && let Some(temporal) = &active.canonical_temporal_operator
            && let Some(runtime) = display.accepted_material_runtime(&temporal.initial_runtime())
        {
            self.field_display.material_runtime = Some(runtime);
        }
        self.finish_source_commit(request);
        // Before any press goes out, so that it reads where the medium is.
        self.coordinator.switch_answered(
            request.stats().processed_event(),
            request.stats().event_rejection(),
        );
        self.supervise_solver_fault(request, assets, commands);
        self.refresh_switch_states(display, request);
        // Starting another preparation mid-upload clears `runtime.ready`, and
        // would make the accepted GPU generation impossible to publish under
        // its immutable topology token. A later frame picks the edit up.
        // What the frame actually cost decides what the next one may spend on
        // the solver. Both readings are of this frame, before anything is asked
        // for, so a batch is always sized by an outcome rather than a guess.
        self.pacing.display_cadence.observe(delta);
        // Taken, so that a frame which asked for nothing - paused, or with a
        // handoff withholding steps - is not read as the solver's doing.
        let batch = core::mem::take(&mut self.pacing.last_batch);
        // The solver's steady share of the frame, from the GPU's own clock on
        // its passes, decides whether a late frame is its doing.
        let now = Instant::now();
        let readings = request.gpu_frames().recent();
        let fresh: Vec<&GpuFrameReading> = readings
            .iter()
            .filter(|reading| {
                now.saturating_duration_since(reading.taken_at)
                    .as_secs_f64()
                    <= SOLVER_SHARE_FRESH_SECONDS
            })
            .collect();
        let passes: Vec<f64> = fresh.iter().map(|reading| reading.pass_seconds()).collect();
        // A step's cost is this generation's: another mesh's steps cost
        // something else, so the first frames after a handoff go without.
        let costs: Vec<(f64, u64)> = fresh
            .iter()
            .filter(|reading| reading.generation == request.generation())
            .map(|reading| (reading.pass_seconds(), reading.steps))
            .collect();
        self.pacing.solver_share = solver_share(&passes, self.pacing.display_cadence.seconds());
        self.pacing.step_seconds = step_seconds(&costs);
        self.pacing.step_budget.update(
            delta,
            self.pacing.display_cadence.seconds(),
            batch,
            self.pacing.solver_share,
            self.pacing.step_seconds,
        );
        if self.coordinator.uploading.is_none()
            && self.coordinator.source_commit.is_none()
            && self.coordinator.gpu_upload_preparation.is_none()
        {
            self.retime_for_speed();
            self.request_runtime();
        }
        self.advance_runtime_preparation();
        if self
            .coordinator
            .gpu_upload_preparation
            .as_ref()
            .is_some_and(|job| {
                self.runtime
                    .ready()
                    .is_none_or(|candidate| candidate.bundle.token != job.token)
            })
        {
            self.coordinator.gpu_upload_preparation = None;
        }
        if self.coordinator.uploading.is_none()
            && self.coordinator.source_commit.is_none()
            && self.coordinator.gpu_upload_preparation.is_none()
            && let Some(candidate) = self.runtime.ready().cloned()
        {
            let dt = paced_time_step(
                candidate.recommended_time_step(),
                self.editor.document.presentation.simulation_speed,
            );
            let token = candidate.bundle.token;
            let update = match candidate.solver_update {
                PreparedSolverUpdate::MeasurementsOnly => Update::Measurements,
                PreparedSolverUpdate::SourceWeightsOnly
                | PreparedSolverUpdate::SourceDrivesOnly => Update::Sources,
                PreparedSolverUpdate::FullHandoff => Update::Full,
            };
            let same_step = self.same_time_step(&candidate);
            self.protocol_log
                .push(ProtocolNote::Carry { same_step, update });
            let mut needs_gpu_pack = false;
            match carry(self.coordinator.uploaded_time_step > 0.0, same_step, update) {
                Route::InPlace => {
                    self.commit_in_place(token, "Simulation measurements committed");
                }
                Route::Patch => {
                    if !request.live_event_pending() {
                        let serial = self
                            .coordinator
                            .canonical_event_serial
                            .max(request.stats().processed_event())
                            .saturating_add(1)
                            .max(1);
                        let event = self
                            .runtime
                            .active()
                            .ok_or_else(|| "Canonical source generation is missing".into())
                            .and_then(|active| {
                                let current = &active.canonical_forcing;
                                let target = &candidate.canonical_forcing;
                                match candidate.solver_update {
                                    PreparedSolverUpdate::SourceWeightsOnly => {
                                        CanonicalGpuLiveEvent::source_weight_patch(
                                            current, target, dt, serial,
                                        )
                                    }
                                    PreparedSolverUpdate::SourceDrivesOnly => {
                                        CanonicalGpuLiveEvent::source_patch(
                                            current,
                                            target,
                                            dt,
                                            // The device's origin, read as the
                                            // running generation's; a readback
                                            // of the one before reads a time
                                            // within an epoch of it (GPU-8).
                                            display.clock.map_or(0.0, |clock| {
                                                if display.generation == request.generation() {
                                                    clock.epoch_origin_seconds
                                                } else {
                                                    clock.absolute_seconds
                                                }
                                            }),
                                            serial,
                                        )
                                    }
                                    _ => unreachable!("a patch carries a source-only update"),
                                }
                                .map_err(|error| format!("{error:?}"))
                            });
                        self.protocol_log.push(ProtocolNote::Patch {
                            built: event.is_ok(),
                            packable: candidate.canonical_transfer.is_some(),
                        });
                        match event
                            .map_err(LiveEventRefusal::Refused)
                            .and_then(|event| request.queue_live_event(assets, event))
                        {
                            Ok(()) => {
                                self.coordinator.canonical_event_serial = serial;
                                self.coordinator.experiment_mark = Some(serial);
                                self.handoff.packed = self.handoff.ready;
                                self.handoff.upload = Some(Instant::now());
                                self.coordinator.source_commit =
                                    Some(PendingSourceCommit { token, serial });
                            }
                            Err(refusal) => match live_event_fallback(
                                refusal.busy(),
                                candidate.canonical_transfer.is_some(),
                            ) {
                                LiveEventFallback::Retry => {}
                                LiveEventFallback::Pack => needs_gpu_pack = true,
                                LiveEventFallback::Refuse => {
                                    let refusal = format!(
                                        "{refusal}, and this edit was prepared without the \
                                         handoff maps a packed generation needs"
                                    );
                                    self.runtime.reject_ready(token, refusal.clone());
                                    self.message = refusal;
                                }
                            },
                        }
                    }
                }
                Route::Pack => needs_gpu_pack = true,
            }
            if needs_gpu_pack {
                let active = self.runtime.active().cloned();
                let runtime_serials = display.runtime_serials;
                let (sender, receiver) = mpsc::channel();
                let stepped = self.dispatch_pack(sender, candidate, active, dt, runtime_serials);
                self.coordinator.gpu_upload_preparation = Some(GpuUploadPreparation {
                    token,
                    time_step: dt,
                    receiver: Mutex::new(receiver),
                    stepped: stepped.map(Mutex::new),
                    result: None,
                });
            }
        }
        let lent = self.pacing.frame_lends(Self::PREPARATION_FRAME_BUDGET);
        if let Some(job) = &mut self.coordinator.gpu_upload_preparation
            && job.result.is_none()
        {
            // A pack no thread took takes the frame's lend, as a preparation
            // on the frame does, and sends its result once done.
            if let Some(stepped) = &mut job.stepped {
                let stepped = stepped.get_mut().unwrap();
                let started = Instant::now();
                #[cfg(test)]
                let done = match self.test_hooks.pack_grant {
                    Some(units) => stepped.advance_units(units),
                    None => stepped.advance_for(lent),
                };
                #[cfg(not(test))]
                let done = stepped.advance_for(lent);
                self.pacing
                    .frame_spent(Self::PREPARATION_FRAME_BUDGET, started.elapsed());
                if done {
                    job.stepped = None;
                }
            }
            let received = job.receiver.lock().unwrap().try_recv();
            match received {
                Ok(result) => {
                    job.result = Some(result);
                    self.handoff.packed = Some(Instant::now());
                    self.protocol_log.push(ProtocolNote::Packed);
                    #[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
                    crate::set_browser_gpu_pack_status("finished");
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    job.result = Some(Err("Canonical GPU packing worker stopped".into()));
                    self.handoff.packed = Some(Instant::now());
                    self.protocol_log.push(ProtocolNote::Packed);
                }
            }
        }
        let packed_waits = self.coordinator.uploading.is_none()
            && request.caught_up()
            && self
                .coordinator
                .gpu_upload_preparation
                .as_ref()
                .is_some_and(|job| job.result.is_some());
        if packed_waits {
            let token = self
                .coordinator
                .gpu_upload_preparation
                .as_ref()
                .map(|job| job.token);
            if self
                .runtime
                .ready()
                .is_none_or(|candidate| Some(candidate.bundle.token) != token)
            {
                self.coordinator.gpu_upload_preparation = None;
                return;
            }
            // A corrective edit on a paused, failed run hands off from the
            // accepted state, which the failure never touched; the latched
            // status would otherwise reject the new generation as its own.
            // Cleared first; a live event behind the failure is answered,
            // refused by the latch (C8.2), and the upload waits for it.
            if request.failed() && request.clear_failure(assets, commands).is_ok() {
                self.coordinator.solver_fault = None;
            }
        }
        // A handoff and a live event share the target's bind groups and its
        // clock: the upload begins with no live event in flight.
        if packed_waits && upload_may_begin(true, request.live_event_pending()) {
            let mut job = self.coordinator.gpu_upload_preparation.take().unwrap();
            let token = job.token;
            let dt = job.time_step;
            let candidate = self
                .runtime
                .ready()
                .filter(|candidate| candidate.bundle.token == token)
                .cloned()
                .expect("the candidate checked ready above");
            let mut handed_off = false;
            let mut installed_origin = 0.0;
            let fail_handoff = &mut self.e2e_steps.fail_handoff;
            let upload = job.result.take().unwrap().and_then(|mut prepared| {
                request.admit(&prepared.plan, prepared.transfer.as_ref())?;
                if let Some(transfer) = prepared.transfer {
                    handed_off = true;
                    // A fixture's fault: the device refuses this candidate.
                    if let Some(word) = fail_handoff.take() {
                        prepared
                            .plan
                            .stage_failure_injection(CANONICAL_FAILURE_NON_FINITE, word)
                            .map_err(|error| format!("{error:?}"))?;
                    }
                    request
                        .begin_handoff(assets, commands, prepared.plan, transfer)
                        .map_err(str::to_owned)
                } else {
                    installed_origin = prepared.plan.clock_origin_seconds();
                    request.install(assets, commands, prepared.plan);
                    Ok(())
                }
            });
            self.protocol_log.push(ProtocolNote::Begin {
                install: !handed_off,
                ok: upload.is_ok(),
            });
            match upload {
                Ok(()) => {
                    // An install starts its clock where its plan does, at
                    // zero but where a fixture starts it late, and its step
                    // count at the clock's step in the epoch; the host's time
                    // carries on from that until the device's clock arrives,
                    // which a handoff prepared before then packs against.
                    // It publishes at once: its first steps are the new
                    // generation's. A
                    // handoff's are not until it publishes, and one that is
                    // rejected leaves the accepted generation stepping at its
                    // own step - taking the candidate's here kept it after a
                    // rejection, mispaced the solver, and made the speed
                    // ceiling request the rejected revision again.
                    if !handed_off {
                        self.coordinator.uploaded_time_step = dt;
                        self.sim_time_offset = installed_origin;
                        self.sim_time_step = dt;
                    }
                    self.handoff.upload = Some(Instant::now());
                    self.coordinator.uploading = Some(Uploading {
                        token,
                        // Which generation to wait for follows the path just
                        // taken, not whether the candidate starts from zero.
                        // An install publishes its generation immediately; a
                        // handoff publishes on completion, so the one to wait
                        // for is the next. Those agreed only while a fresh
                        // candidate meant an install - and a candidate whose
                        // medium starts or stops being driven now installs
                        // too, because the two generations share no state to
                        // transfer. Reading `fresh` here left such an edit
                        // waiting for a generation that never arrives, with
                        // Reset gated behind the upload it was stuck in.
                        generation: if handed_off {
                            request.generation().wrapping_add(1).max(1)
                        } else {
                            request.generation()
                        },
                        fresh: candidate.fresh,
                        degrees_of_freedom: candidate.canonical_operator.degrees_of_freedom(),
                        time_step: dt,
                    });
                }
                Err(error) => {
                    self.runtime.reject_ready(token, error.clone());
                    self.message = error;
                }
            }
        }
        if let Some(upload) = &self.coordinator.uploading {
            let outcome = request.handoff_outcome();
            let seen = UploadSeen {
                runs_candidate: request.generation() == upload.generation,
                failed: request.failed(),
                refused: matches!(outcome, CanonicalGpuHandoffOutcome::Rejected(_)),
                ready: request.ready(),
                shown: display.generation == upload.generation
                    && display.primary_flux.len() == upload.degrees_of_freedom,
                handoff_pending: outcome == CanonicalGpuHandoffOutcome::Pending,
            };
            let settlement = settle_upload(seen);
            let failure = match settlement {
                Settlement::Withdraw => {
                    request.withdraw_handoff(assets, commands);
                    let reason = request.stats().failure();
                    Some(format!(
                        "Accepted canonical GPU generation faulted: {} (failure code {reason}); candidate was not committed",
                        canonical_failure_description(reason),
                    ))
                }
                Settlement::Refused => {
                    let CanonicalGpuHandoffOutcome::Rejected(reason) = outcome else {
                        unreachable!("a refusal is a rejected handoff");
                    };
                    Some(format!(
                        "Canonical GPU handoff rejected: {} (failure code {reason}); accepted generation was retained",
                        canonical_failure_description(reason),
                    ))
                }
                Settlement::Publish | Settlement::Wait => None,
            };
            if let Some(failure) = failure {
                let token = upload.token;
                self.runtime.reject_ready(token, failure.clone());
                self.message = failure;
                self.event_log.unseen_error = true;
                self.coordinator.uploading = None;
            } else if settlement == Settlement::Publish {
                // The device has published the candidate.
                let upload = self.coordinator.published();
                match self.runtime.commit_ready(upload.token) {
                    Ok(active) => {
                        if upload.fresh {
                            self.coordinator.started_afresh();
                            self.pacing.accumulator = 0.0;
                            self.restart_probe_traces();
                            self.energy.total = None;
                            self.energy.nonlinear_strength.clear();
                            self.energy.job = None;
                            self.adaptation.controller.energy_peak = 0.0;
                        } else if let Some(snapshot) = request.handed_over_at() {
                            // The recorders are set up for the target later
                            // this frame, so the upload still names the source.
                            let source = self
                                .probe_recorders
                                .upload
                                .map_or(0, |upload| upload.generation);
                            self.probe_recorders
                                .take_back_to(source, self.simulated_time_at(snapshot));
                        }
                        self.restart_exposures_after_handoff(upload.fresh);
                        self.adaptation.controller.published(&active);
                        // A fresh field started from rest holds no stationary
                        // flux; a handoff's carry may.
                        self.drop_flux_cleanup();
                        if !upload.fresh {
                            self.adaptation.cleanup =
                                FluxCleanup::after_handoff(&active, request.generation());
                            if self.adaptation.cleanup.is_some() {
                                self.protocol_log.push(ProtocolNote::CleanupDue);
                            }
                        }
                        if let Some(worker) = &mut self.background_amr {
                            worker.cancel_kind(BackgroundAmrKind::Indicator);
                        }
                        self.adaptation.indicator_job = None;
                        self.adaptation.indicator_completed = None;
                        self.adaptation.indicator_source = None;
                        self.adaptation.indicator_result = None;
                        self.adaptation.last_analyzed_step = None;
                        self.message = "Simulation topology committed".into();
                        self.record_handoff(&active);
                    }
                    Err(error) => self.message = error,
                }
            }
        }
        if self.coordinator.reset_requested
            && self.coordinator.uploading.is_none()
            && self.coordinator.source_commit.is_none()
        {
            if let Some(active) = self.runtime.active() {
                let dt = paced_time_step(
                    active.recommended_time_step(),
                    self.editor.document.presentation.simulation_speed,
                );
                let reset = CanonicalGpuClock::initial(dt)
                    .map_err(|error| format!("{error:?}"))
                    .and_then(|clock| match &active.canonical_temporal_operator {
                        Some(temporal) => CanonicalTemporalWaveState::zero(temporal, dt)
                            .map_err(|error| error.to_string())
                            .and_then(|state| {
                                CanonicalGpuPlan::compile_temporal(
                                    temporal,
                                    &state,
                                    &active.canonical_forcing,
                                    clock,
                                )
                                .map_err(|error| format!("{error:?}"))
                            }),
                        None => CanonicalWaveState::zero(&active.canonical_operator, dt)
                            .map_err(|error| error.to_string())
                            .and_then(|state| {
                                CanonicalGpuPlan::compile_with_quadratic(
                                    &active.canonical_operator,
                                    &active.operator,
                                    &state,
                                    &active.canonical_forcing,
                                    clock,
                                )
                                .map_err(|error| format!("{error:?}"))
                            }),
                    });
                #[cfg(test)]
                let reset = if self.test_hooks.reset_plan_fails {
                    Err("the reset plan was made to fail".to_owned())
                } else {
                    reset
                };
                let reset = reset
                    .map(CanonicalGpuUpload::from)
                    .and_then(|upload| request.admit(&upload, None).map(|()| upload));
                match reset {
                    Ok(upload) => {
                        request.install(assets, commands, upload);
                        self.coordinator.reset_installed(dt);
                        self.sim_time_offset = 0.0;
                        self.sim_time_step = dt;
                        // Adaptation starts the run again too: an estimate or a
                        // mesh still computing is of the field Reset discarded,
                        // and the last step estimated and the energy peak belong
                        // to a step counter that now starts at zero. The mesh and
                        // its adaptation history stay; Reset did not change them.
                        self.stop_adaptation_work();
                        self.drop_flux_cleanup();
                        self.adaptation.last_analyzed_step = None;
                        self.adaptation.last_started = None;
                        self.adaptation.controller.energy_peak = 0.0;
                        // A Reset runs the authored runtime from the start.
                        self.field_display.material_runtime = None;
                        self.restart_probe_traces();
                        // The outgoing field stays on display until the zeroed
                        // generation's first picture arrives; the scale
                        // restarted here measured that residue, a field at 6%
                        // of its peak repainted at about 76% for a tenth of a
                        // second (UI-13 of the 2026-10-20 review). It restarts
                        // when the picture does.
                        self.field_display.restart_at_generation = Some(request.generation());
                    }
                    // A zero state the running generation cannot be compiled
                    // for is a defect's failure. Unreported, Reset did nothing,
                    // stayed latched and recompiled the plan every frame, and
                    // the latch zeroed the field at the next, unrelated edit
                    // (RT-6 of the 2026-10-20 review).
                    Err(error) => {
                        self.coordinator.reset_requested = false;
                        self.message = format!("Reset failed: {error}");
                        self.event_log.unseen_error = true;
                    }
                }
            }
        }
        recorders.adopt_canonical_generation(request.generation());
        let overlay_active = self.runtime.active().cloned().filter(|active| {
            display.generation == request.generation()
                && display.primary_flux.len() == active.canonical_operator.degrees_of_freedom()
        });
        self.refresh_vector_overlay(
            recorders,
            vector_display,
            assets,
            commands,
            overlay_active
                .as_ref()
                .and_then(|active| Some((active, RecorderSource::of(active, request)?))),
            request.generation(),
        );
        self.report_recorder_failure(request.stats().recorder_pipeline_failed());
        if self.coordinator.uploading.is_none()
            && let Some(active) = self.runtime.active().cloned()
            && probes_need_upload(
                self.probe_recorders.upload,
                active.bundle.token,
                request.generation(),
            )
            && let Some(source) = RecorderSource::of(&active, request)
        {
            self.configure_probes(recorders, assets, commands, &active, source);
        }
        if let Some(active) = self.runtime.active() {
            let dt = self.solver_time_step();
            // A pulse leaves the queue once the device has it. A generation
            // busy with another event takes it a frame or two later; taken off
            // before it was sent, the second of two quick clicks was lost.
            // Pulses and Switch presses go in the order pressed.
            if let Some((position, region)) = (self.coordinator.uploading.is_none()
                && self.coordinator.source_commit.is_none()
                && self.coordinator.next_press() == Some(Press::Pulse))
            .then(|| self.coordinator.pending_pulses.front().copied())
            .flatten()
            {
                let serial = self
                    .coordinator
                    .canonical_event_serial
                    .max(request.stats().processed_event())
                    .saturating_add(1)
                    .max(1);
                let built = pulse_increment(
                    active,
                    position,
                    region,
                    f64::from(self.pulse.amplitude),
                    f64::from(self.pulse.width),
                )
                .and_then(|increment| {
                    CanonicalGpuLiveEvent::primary_pulse(
                        &active.canonical_operator,
                        &increment,
                        serial,
                    )
                    .map_err(|error| format!("{error:?}"))
                });
                self.protocol_log.push(ProtocolNote::Pulse(built.is_ok()));
                match built
                    .map_err(LiveEventRefusal::Refused)
                    .and_then(|event| request.queue_live_event(assets, event))
                {
                    Ok(()) => {
                        self.coordinator.canonical_event_serial = serial;
                        self.coordinator.experiment_mark = Some(serial);
                        self.coordinator.take_pulse();
                    }
                    Err(refusal) => {
                        if live_event_fallback(refusal.busy(), false) != LiveEventFallback::Retry {
                            self.coordinator.take_pulse();
                            self.message = refusal.to_string();
                        }
                    }
                }
            }
            // A Switch press waits for a busy generation as a pulse does.
            if let Some(material) = (self.coordinator.uploading.is_none()
                && self.coordinator.source_commit.is_none()
                && self.coordinator.next_press() == Some(Press::Switch))
            .then(|| self.coordinator.pending_switches.front().copied())
            .flatten()
            {
                let active = active.clone();
                match self.send_material_switch(&active, display, request, assets, material) {
                    Ok(()) => {
                        self.coordinator.take_switch();
                    }
                    Err(refusal) => {
                        if live_event_fallback(refusal.busy(), false) != LiveEventFallback::Retry {
                            self.coordinator.take_switch();
                            self.message = refusal.to_string();
                        }
                    }
                }
            }
            if let Some(active) = self.runtime.active().cloned() {
                self.send_flux_cleanup(&active, request, assets);
            }
            // Drain once the packed candidate is ready so begin_handoff gets a
            // complete requested-step boundary. After that, keep advancing the
            // accepted generation while the target assets upload; the render
            // graph snapshots one complete boundary while later requests keep
            // the source display live; the target consumes that short backlog
            // after admission. Fresh installs have no outgoing generation.
            let packed_candidate_waiting = self.coordinator.uploading.is_none()
                && self
                    .coordinator
                    .gpu_upload_preparation
                    .as_ref()
                    .is_some_and(|job| job.result.is_some());
            let fresh_upload = self
                .coordinator
                .uploading
                .as_ref()
                .is_some_and(|upload| upload.fresh);
            let withheld = steps_withheld(packed_candidate_waiting, fresh_upload);
            let mut note = PacingNote {
                frame_seconds: delta,
                speed: self.editor.document.presentation.simulation_speed,
                time_step: dt,
                ceiling: self.pacing.step_budget.ceiling,
                running: self.wave_running,
                withheld,
                picture: display.picture().map_or(0, |copy| copy.serial),
                picture_step: display.picture().map_or(0, |copy| copy.step),
                picture_generation: display.generation,
                solver_share: self.pacing.solver_share.unwrap_or(f64::NAN),
                step_seconds: self.pacing.step_seconds.unwrap_or(f64::NAN),
                target: self.pacing.step_budget.target,
                ..PacingNote::default()
            };
            if !withheld {
                if self.wave_running {
                    let batch = steps_for_frame(
                        &mut self.pacing.accumulator,
                        delta,
                        self.editor.document.presentation.simulation_speed,
                        dt,
                        self.pacing.step_budget.ceiling,
                    );
                    // Spike (2026-10-05, `docs/spikes/funfern-solver-submission.md`):
                    // a fixed batch, so the pass spills past the interval
                    // whatever the controller would have done.
                    let batch = fixed_batch().map_or(batch, |steps| FrameBatch {
                        steps,
                        ceiling_bound: false,
                    });
                    let batch = self.e2e_steps.batch.map_or(batch, |steps| FrameBatch {
                        steps,
                        ceiling_bound: false,
                    });
                    // A fixture's burst asks for every step to its stop at
                    // once, which only the endpoint below bounds.
                    let backpressured = if self.e2e_steps.burst && self.e2e_steps.limit.is_some() {
                        u64::MAX
                    } else {
                        steps_with_gpu_backpressure(
                            request.stats().retired_steps(),
                            request.requested_steps(),
                            batch.steps,
                        )
                    };
                    // An end-to-end fixture's endpoint: the steps asked for
                    // stop there.
                    let admitted = self.e2e_steps.limit.map_or(backpressured, |limit| {
                        backpressured.min(limit.saturating_sub(request.requested_steps()))
                    });
                    if admitted > 0 {
                        request.request_steps(admitted);
                        self.e2e_steps.most = self.e2e_steps.most.max(admitted);
                    }
                    note.asked = batch.steps;
                    note.admitted = admitted;
                    self.pacing.last_batch = FrameBatch {
                        steps: admitted,
                        ceiling_bound: batch.ceiling_bound,
                    };
                    // The cadence reads what the frame asked for, not what
                    // the queue let in: a frame backpressure clamped ran with
                    // a full queue behind it, and its timing is the solver's
                    // however few steps it added (RT-10 of the 2026-10-20
                    // review). A fixture's endpoint stops the steps outright,
                    // and those frames are quiet.
                    self.pacing
                        .display_cadence
                        .record_batch(if admitted < backpressured {
                            admitted
                        } else {
                            batch.steps
                        });
                } else if self.wave_step {
                    request.request_steps(1);
                    self.pacing.display_cadence.record_batch(1);
                    self.wave_step = false;
                }
                self.pacing.speed_reached = hold_rate(
                    self.pacing.speed_reached,
                    self.pacing.steps_per_second * dt,
                    delta,
                );
                self.pacing.speed_short = speed_short(
                    self.pacing.speed_reached,
                    self.editor.document.presentation.simulation_speed,
                    self.pacing.speed_short,
                );
            }
            request.set_pacing_note(note);
        } else {
            request.set_pacing_note(PacingNote::default());
        }
        self.completed_steps = request.stats().completed_steps();
        self.device_status.status = request.stats().status();
        self.device_status.grid_filter_refused = request.grid_scale_filter_refused();
        self.device_status.dispatches = request.stats().dispatches();
        self.land_experiment_mark(display);
        let processed_event = request.stats().processed_event();
        if processed_event != self.coordinator.canonical_event_observed {
            self.coordinator.canonical_event_observed = processed_event;
            let rejection = request.stats().event_rejection();
            if rejection != 0 {
                self.event_log.unseen_error = true;
                self.notify(format!(
                    "Canonical event {processed_event} was rejected without changing the accepted state (failure code {rejection})"
                ));
            }
        }
        self.device_status.steady_bytes = request
            .manifest()
            .map(|manifest| manifest.bytes.steady_bytes());
        self.device_status.step_backlog = request
            .requested_steps()
            .saturating_sub(self.completed_steps);
        // Full physical snapshots are for AMR and energy diagnostics. The
        // vector overlay has its own compact display-rate GPU sampler, and
        // the integrated-field view its own stream of `r` alone.
        request.set_integrated_display(commands, self.integrated_field_shown());
        if self.full_snapshot_requested.elapsed().as_secs_f64() >= 0.25
            && request.request_full_state_readback()
        {
            self.full_snapshot_requested = Instant::now();
        }
        if let Some(active) = self.runtime.active()
            && display.generation == request.generation()
            && display.primary_flux.len() == active.canonical_operator.degrees_of_freedom()
        {
            if self.energy.job.is_none()
                && display.full_readbacks != self.energy.readback
                && display.full_readback_at == display.readbacks
                && self.energy.updated.elapsed().as_secs_f64() >= 0.25
            {
                let primary = display
                    .primary_flux
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>();
                let complementary = display
                    .complementary_flux
                    .iter()
                    .map(|value| Point2::new(f64::from(value[0]), f64::from(value[1])))
                    .collect::<Vec<_>>();
                // The gap and pole lanes alone; an oscillator's `r` sits after
                // them and is stored energy of its own.
                let auxiliary = display
                    .history_auxiliary()
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>();
                let integrated = display
                    .integrated_field()
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>();
                // A field-dependent medium stores the Legendre dual of its
                // co-energy, not the quadratic form, and an oscillator's
                // integrated field stores `Σ m₀V(r)`; the gap and pole stores
                // are unchanged by either.
                let held = self.field_display.material_runtime.as_ref();
                let view = super::stored_energy_view(active, display, held);
                // A snapshot the clock does not agree with is read through a
                // runtime that may not be the solver's: its energy is held
                // until the two align, and never fed to the peak - a
                // straddling snapshot read four times the energy and raised
                // the dormant threshold for good (UI-3 of the 2026-10-20
                // review).
                if view.as_ref().is_none_or(|(.., aligned)| *aligned) {
                    self.energy.job = Some(EnergyJob::new(
                        active.clone(),
                        request.generation(),
                        view.map(|(temporal, runtime, time, _)| (temporal, runtime, time)),
                        primary,
                        complementary,
                        auxiliary,
                        integrated,
                    ));
                }
                self.energy.readback = display.full_readbacks;
                self.energy.updated = Instant::now();
            }
            if let Some(clock) = display.clock {
                self.read_device_clock(clock);
            }
        }
        self.read_energy(request.generation());
        self.pacing.accumulate_step_rate(
            request.generation(),
            self.completed_steps,
            self.pacing.rate_started.elapsed().as_secs_f64(),
        );
    }

    /// Takes the newest snapshot's energy reading further in the frame's
    /// cooperative share, and reports it once done. A reading of a
    /// generation no longer running is dropped.
    fn read_energy(&mut self, generation: u64) {
        let Some(job) = &mut self.energy.job else {
            return;
        };
        if !job.belongs_to(self.runtime.active(), generation) {
            self.energy.job = None;
            return;
        }
        let lent = self.pacing.frame_lends(Self::COOPERATIVE_FRAME_BUDGET);
        let started = Instant::now();
        let mut done = false;
        while !done && started.elapsed() < lent {
            done = job.advance(EnergyJob::UNIT);
        }
        self.pacing
            .frame_spent(Self::COOPERATIVE_FRAME_BUDGET, started.elapsed());
        if !done {
            return;
        }
        let Some(job) = self.energy.job.take() else {
            return;
        };
        let energy = job.energy();
        if let Some(energy) = energy.filter(|energy| energy.is_finite() && *energy > 0.0) {
            // Full snapshots run throughout the simulation, whether AMR is
            // currently enabled or not. Preserve that history so AMR enabled
            // after a pulse does not establish its "run" peak from the
            // numerical tail it is meant to ignore.
            self.adaptation.controller.observe_energy(energy);
        }
        self.energy.total = energy;
        self.energy.nonlinear_strength = job.strengths();
    }

    /// Banks the progress the solver made since the previous frame and closes
    /// the averaging window when it is full.
    ///
    /// Accepted-step totals survive a handover, while a fresh install/reset may
    /// start a new generation at zero. The first observation of any generation
    /// is therefore a baseline, not progress: counting its absolute total
    /// credited the whole run again after every adaptive handover and could
    /// leave the reported real-time rate falsely high for many seconds.
    /// Each Switch material's accepted ramp, read from the runtime bank the
    /// latest full snapshot carries, at that snapshot's clock.
    fn refresh_switch_states(
        &mut self,
        display: &CanonicalGpuDisplay,
        request: &CanonicalGpuRequest,
    ) {
        self.switch_states.clear();
        let Some(temporal) = self
            .runtime
            .active()
            .and_then(|active| active.canonical_temporal_operator.clone())
        else {
            return;
        };
        let runtime = running_material_runtime(display, request, temporal.initial_runtime());
        let time = display.clock.map_or(0.0, |clock| clock.absolute_seconds);
        for material in &self.editor.document.model.accepted.materials {
            if material.mass_law.alternate.is_none() && material.stiffness_law.alternate.is_none() {
                continue;
            }
            let Some(record) = runtime
                .records()
                .iter()
                .find(|record| record.material() == material.id)
            else {
                continue;
            };
            let switch = record.switch();
            let now = switch.blend(time).unwrap_or(switch.target_blend());
            self.switch_states
                .push((material.id, switch.target_blend(), now));
        }
    }

    /// Sends one material's Switch towards whichever state it is not headed
    /// for, over the material's authored ramp. The device stamps the start;
    /// nothing is written to the document.
    /// Begins a new experiment once a readback holds the event that began
    /// it: adaptation's energy peak and both exposures' loudest levels start
    /// again from the field it holds, so neither the floor under which error
    /// is not chased nor the one under which nothing is painted belongs to a
    /// louder experiment before it. Reset and a new scene begin one already.
    fn land_experiment_mark(&mut self, display: &CanonicalGpuDisplay) {
        let Some(serial) = self.coordinator.experiment_mark else {
            return;
        };
        if display
            .clock
            .is_some_and(|clock| clock.event_serial >= serial)
        {
            self.coordinator.experiment_mark = None;
            self.adaptation.controller.mark_experiment();
            self.field_display.exposure.mark_experiment();
            self.vector_overlay.exposure.mark_experiment();
        }
    }

    fn send_material_switch(
        &mut self,
        active: &PreparedTopology,
        display: &CanonicalGpuDisplay,
        request: &mut CanonicalGpuRequest,
        assets: &mut Assets<ShaderBuffer>,
        material: MaterialId,
    ) -> Result<(), LiveEventRefusal> {
        let Some(temporal) = &active.canonical_temporal_operator else {
            self.protocol_log.push(ProtocolNote::Switch(false));
            return Err("This medium has no Switch to throw".into());
        };
        let runtime = running_material_runtime(display, request, temporal.initial_runtime());
        let Some(ramp) = self
            .editor
            .document
            .model
            .accepted
            .materials
            .iter()
            .find(|candidate| candidate.id == material)
            .map(|found| found.switch_ramp)
        else {
            self.protocol_log.push(ProtocolNote::Switch(false));
            return Ok(());
        };
        let heading = self
            .coordinator
            .switch_targets
            .get(&material)
            .copied()
            .or_else(|| {
                runtime
                    .records()
                    .iter()
                    .find(|record| record.material() == material)
                    .map(|record| record.switch().target_blend() >= 0.5)
            });
        let Some(heading) = heading else {
            self.protocol_log.push(ProtocolNote::Switch(false));
            return Err("This material has no Switch in the running generation".into());
        };
        let serial = self
            .coordinator
            .canonical_event_serial
            .max(request.stats().processed_event())
            .saturating_add(1)
            .max(1);
        let event =
            CanonicalGpuLiveEvent::temporal_switch_in(&runtime, material, !heading, ramp, serial)
                .map_err(|error| format!("{error:?}"));
        self.protocol_log.push(ProtocolNote::Switch(event.is_ok()));
        request.queue_live_event(assets, event.map_err(LiveEventRefusal::Refused)?)?;
        self.coordinator.canonical_event_serial = serial;
        self.coordinator.experiment_mark = Some(serial);
        let before = self.coordinator.switch_targets.insert(material, !heading);
        self.coordinator.switch_sent = Some(PendingSwitch {
            serial,
            material,
            before,
        });
        Ok(())
    }

    /// A device failure during a run pauses it at the last accepted step,
    /// names the reason in the log and lights the badge. Nothing is clipped
    /// or reset: Run or Step clears the latch and retries from that step, and
    /// an edit prepares a generation that hands off from it.
    fn supervise_solver_fault(
        &mut self,
        request: &mut CanonicalGpuRequest,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
    ) {
        let failure = request.stats().failure();
        match supervise_fault(FaultSeen {
            failed: failure != 0,
            uploading: self.coordinator.uploading.is_some(),
            latched: self.coordinator.solver_fault == Some(failure),
            resuming: self.wave_running || self.wave_step,
        }) {
            Supervision::Clear => self.coordinator.solver_fault = None,
            Supervision::Pause => {
                self.coordinator.solver_fault = Some(failure);
                self.wave_running = false;
                self.wave_step = false;
                self.message = format!(
                    "Paused at the last accepted step: {} (failure code {failure}). Edit the scene, \
                     or press Run to retry from that step",
                    canonical_failure_description(failure)
                );
                // The run stopped on its own, and the status line keeps the
                // reason only until the next message.
                let description = canonical_failure_description(failure);
                let mut reason = description[..1].to_uppercase();
                reason.push_str(&description[1..]);
                self.raise_notice(
                    "Simulation paused",
                    format!(
                        "{reason} (failure code {failure}).\n\nThe field is held at the last accepted step. \
                         Edit the scene, or press Run to retry from that step."
                    ),
                );
                self.event_log.unseen_error = true;
            }
            Supervision::Resume => {
                if request.clear_failure(assets, commands).is_ok() {
                    self.coordinator.solver_fault = None;
                    self.message = "Resumed from the last accepted step".into();
                }
            }
            Supervision::Hold => {}
        }
    }
}

/// Spike (2026-10-05): `FUNFERN_FIXED_BATCH=N` asks N steps every running
/// frame in place of the controller's batch; the GPU backpressure still
/// bounds what is admitted.
fn fixed_batch() -> Option<u64> {
    static FIXED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FIXED.get_or_init(|| std::env::var("FUNFERN_FIXED_BATCH").ok()?.parse().ok())
}

/// The material runtime the running generation stepped with: the display's
/// bank once it belongs to that generation, and the authored runtime before.
/// A Reset installs a new generation while the display still holds the old
/// one's readbacks, whose Switches may sit at the alternate.
fn running_material_runtime(
    display: &CanonicalGpuDisplay,
    request: &CanonicalGpuRequest,
    authored: CanonicalMaterialRuntimeState,
) -> CanonicalMaterialRuntimeState {
    if display.generation != request.generation() {
        return authored;
    }
    display
        .accepted_material_runtime(&authored)
        .unwrap_or(authored)
}

/// The field a pulse of `amplitude` and `width` at `position` adds, over the
/// elements of `region`: the point source's carrier there, so it reaches
/// only what a source at that spot would. Spread by straight-line distance,
/// a pulse beside a baffle went straight through it.
pub(super) fn pulse_increment(
    active: &PreparedTopology,
    position: Point2,
    region: RegionId,
    amplitude: f64,
    width: f64,
) -> Result<Vec<f64>, String> {
    let elements = active
        .mesh
        .triangles
        .iter()
        .map(|triangle| triangle.region == region)
        .collect::<Vec<_>>();
    let profile =
        CanonicalForcing::point_profile(&active.canonical_operator, &elements, position, width)
            .map_err(|error| error.to_string())?;
    Ok(profile.into_iter().map(|value| amplitude * value).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical_gpu::test_device::{self, TestDevice};

    /// A cooperative job takes its own budget where the thread had no time
    /// to spare, half the wait where it had, and never more than the most a
    /// frame lends; the wait is the time from one frame's work ending to the
    /// next one's start, the shorter of the frame's and the last one's.
    #[test]
    fn a_frame_lends_its_floor_or_half_the_wait_before_it() {
        let ms = std::time::Duration::from_millis;
        let mut state = Playground::default();
        let floor = Playground::COOPERATIVE_FRAME_BUDGET;
        assert_eq!(state.pacing.frame_lends(floor), floor, "before any frame");
        // A steady pace: 60 Hz, a slower adapter, and CI's SwiftShader
        // without the pool, its frames 16 to 33 s apart (2026-11-26).
        for (waited, lent) in [
            (0, 2),
            (3, 2),
            (10, 5),
            (40, 20),
            (100, 50),
            (1_000, 500),
            (18_000, 500),
        ] {
            state.pacing.previous_frame_idle = ms(waited);
            state.pacing.frame_idle = ms(waited);
            assert_eq!(
                state.pacing.frame_lends(floor),
                ms(lent),
                "after two {waited} ms waits"
            );
        }
        // One long wait, a hidden page or a stall, either side of a frame at
        // 60 Hz, lends what the short wait does.
        for (previous, waited) in [(10, 60_000), (60_000, 10)] {
            state.pacing.previous_frame_idle = ms(previous);
            state.pacing.frame_idle = ms(waited);
            assert_eq!(
                state.pacing.frame_lends(floor),
                ms(5),
                "after {previous} and {waited} ms waits"
            );
        }
        for (waited, lent) in [(6, 4), (10, 5)] {
            state.pacing.previous_frame_idle = ms(waited);
            state.pacing.frame_idle = ms(waited);
            assert_eq!(
                state
                    .pacing
                    .frame_lends(Playground::PREPARATION_FRAME_BUDGET),
                ms(lent),
                "preparation after two {waited} ms waits"
            );
        }

        let mut app = App::new();
        app.init_resource::<Playground>()
            .add_systems(First, frame_began)
            .add_systems(Last, frame_work_ended);
        app.update();
        assert_eq!(
            app.world().resource::<Playground>().pacing.frame_idle,
            ms(0)
        );
        std::thread::sleep(ms(30));
        app.update();
        let waited = app.world().resource::<Playground>().pacing.frame_idle;
        assert!(waited >= ms(30), "waited {waited:?}");
        app.update();
        let state = app.world().resource::<Playground>();
        assert_eq!(
            state.pacing.previous_frame_idle, waited,
            "the last frame's wait kept"
        );
    }

    /// RT-6 of the 2026-10-20 review: a Reset whose zero-state plan fails is
    /// reported, and is not left latched to recompile every frame and zero
    /// the field at the next edit.
    #[test]
    fn a_reset_that_cannot_be_compiled_is_reported_and_let_go() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut state = Playground::default();
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.test_hooks.reset_plan_fails = true;
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            state.refresh_runtime(
                &mut request,
                &display,
                &mut recorders,
                &vector,
                &mut assets,
                &mut commands,
                1.0 / 60.0,
            );
        });
        assert!(!state.coordinator.reset_requested, "Reset is let go");
        assert!(
            state.event_log.unseen_error,
            "the diagnostics warning is lit"
        );
        assert!(state.message.contains("Reset failed"), "{}", state.message);
    }

    /// RT-7 of the 2026-10-20 review: a request whose job cannot be created
    /// lights the diagnostics warning, and its revision is not built again
    /// every frame, rewriting the status line each time.
    #[test]
    fn a_job_that_cannot_be_created_is_reported_and_not_built_again() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    &mut request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };
        // Only a defect makes one: here a compiled scene of other geometry.
        let mut state = with_baffles(&[]);
        state.editor.compiled_accepted =
            with_baffles(&[[Point2::new(0.3, -0.4), Point2::new(0.3, 0.4)]])
                .editor
                .compiled_accepted
                .clone();
        frame(&mut state);
        assert!(
            state.message.contains("does not match"),
            "{}",
            state.message
        );
        assert!(state.diagnostics_warning());
        state.message = "read".into();
        frame(&mut state);
        assert_eq!(state.message, "read", "the revision is not built again");
    }

    /// A recorder failed for good is a defect's failure: it lights the
    /// diagnostics warning, and says so once rather than every frame.
    #[test]
    fn a_failed_recorder_pipeline_is_reported_once() {
        let mut state = Playground::default();
        state.report_recorder_failure(false);
        assert!(!state.event_log.unseen_error && state.message.is_empty());
        state.report_recorder_failure(true);
        assert!(state.event_log.unseen_error, "the warning is lit");
        assert!(state.message.contains("recorder"), "{}", state.message);
        state.message.clear();
        state.event_log.unseen_error = false;
        state.report_recorder_failure(true);
        assert!(
            !state.event_log.unseen_error && state.message.is_empty(),
            "said once"
        );
    }

    /// Handover generations preserve the accepted-step total. Their first
    /// observation establishes a baseline instead of re-crediting the run;
    /// genuinely new steps on either side remain in the same rate window.
    #[test]
    fn the_step_rate_survives_a_handover() {
        let mut state = Playground::default();
        // Four frames of a settled generation, then the window closes.
        state.pacing.accumulate_step_rate(7, 0, 0.0);
        for (frame, completed) in [(1, 300_u64), (2, 600), (3, 900), (4, 1200)] {
            state
                .pacing
                .accumulate_step_rate(7, completed, if frame == 4 { 0.5 } else { 0.1 });
        }
        assert_eq!(state.pacing.steps_per_second, 2400.0);
        assert_eq!(
            state.pacing.rate_window_steps, 0,
            "a closed window starts empty"
        );

        // A handover mid-window preserves its total, and the steps already
        // banked stay without the preserved total being counted a second time.
        state.pacing.accumulate_step_rate(7, 1500, 0.1);
        assert_eq!(state.pacing.rate_window_steps, 300);
        state.pacing.accumulate_step_rate(8, 1500, 0.1);
        assert_eq!(
            state.pacing.rate_window_steps, 300,
            "the preserved total is a baseline and the old progress is kept"
        );
        state.pacing.accumulate_step_rate(8, 1700, 0.5);
        assert_eq!(state.pacing.steps_per_second, 1000.0);

        // A window holding only the frames either side of another handover.
        state.pacing.accumulate_step_rate(8, 5000, 0.1);
        state.pacing.accumulate_step_rate(9, 5000, 0.5);
        assert_eq!(state.pacing.steps_per_second, 3300.0 / 0.5);
        assert!(
            state.pacing.steps_per_second > 0.0,
            "a handover is not a stall in the solver"
        );

        // A fresh install may reset the counter; its first observation is also
        // only a baseline, and subsequent progress is measured normally.
        state.pacing.accumulate_step_rate(10, 0, 0.1);
        state.pacing.accumulate_step_rate(10, 250, 0.5);
        assert_eq!(state.pacing.steps_per_second, 500.0);
    }

    /// Reset starts the medium again at its authored laws, so the Switch
    /// direction last sent no longer says where it is headed: the next press
    /// heads for the alternate again rather than for the base it is at. Until
    /// the reset generation's first readback, the display still holds the old
    /// generation's bank, which says alternate too.
    #[test]
    fn reset_forgets_where_a_switch_was_sent() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         display: &CanonicalGpuDisplay| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };

        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let switch = law_presets()
            .iter()
            .find(|preset| preset.name == "Switchable medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(switch, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, &display);
        let installed = request.generation();

        state.request_material_switch();
        frame(&mut state, &mut request, &display);
        assert_eq!(
            state.coordinator.switch_targets.get(&material.id),
            Some(&true)
        );
        let records = state
            .runtime
            .active()
            .and_then(|active| active.canonical_temporal_operator.as_ref())
            .unwrap()
            .initial_runtime()
            .records()
            .len();
        display.hold_switched_snapshot(installed, records);

        state.coordinator.reset_requested = true;
        frame(&mut state, &mut request, &display);
        assert!(!state.coordinator.reset_requested && request.generation() > installed);
        assert!(state.coordinator.switch_targets.is_empty());

        state.request_material_switch();
        frame(&mut state, &mut request, &display);
        assert_eq!(
            state.coordinator.switch_targets.get(&material.id),
            Some(&true),
            "the press after Reset heads for the alternate"
        );
        assert_eq!(
            state.switch_states.first().map(|(_, target, _)| *target),
            Some(0.0),
            "the reset medium reads as at its base"
        );
    }

    /// A Switch the device refuses leaves the medium where it was, so the
    /// direction recorded before it comes back: the button shows where the
    /// medium is headed and the next press heads away from there. Kept, the
    /// refused direction showed, and the next press sent the medium where it
    /// already was (RT-05, 2026-11-08).
    #[test]
    fn a_refused_switch_puts_its_direction_back() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground, request: &mut CanonicalGpuRequest| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };

        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let switch = law_presets()
            .iter()
            .find(|preset| preset.name == "Switchable medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(switch, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request);
        let heading =
            |state: &Playground| state.coordinator.switch_targets.get(&material.id).copied();

        state.request_material_switch();
        frame(&mut state, &mut request);
        assert_eq!(heading(&state), Some(true));
        request.answer_live_event(CANONICAL_FAILURE_NON_FINITE);
        frame(&mut state, &mut request);
        assert_eq!(
            heading(&state),
            None,
            "the first Switch refused, the medium reads as the device holds it"
        );

        state.request_material_switch();
        frame(&mut state, &mut request);
        assert_eq!(
            heading(&state),
            Some(true),
            "the press after the refused one heads for the alternate"
        );
        request.answer_live_event(0);
        state.request_material_switch();
        frame(&mut state, &mut request);
        assert_eq!(heading(&state), Some(false));
        request.answer_live_event(CANONICAL_FAILURE_NON_FINITE);
        frame(&mut state, &mut request);
        assert_eq!(
            heading(&state),
            Some(true),
            "the refused Switch back to the base leaves the medium headed for its alternate"
        );

        state.request_material_switch();
        frame(&mut state, &mut request);
        assert_eq!(
            heading(&state),
            Some(false),
            "the next press heads back for the base"
        );
        request.answer_live_event(0);
        frame(&mut state, &mut request);
        assert_eq!(heading(&state), Some(false));
    }

    /// Reported: Reset restarted the solver's step counter but kept the AMR
    /// history of the run it discarded. After an estimate at step 50,000 the
    /// new run waited for step 50,008 before another, under the old run's
    /// energy peak.
    #[test]
    fn reset_starts_adaptation_again() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground, request: &mut CanonicalGpuRequest| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };
        let mut state = Playground::default();
        let active = activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request);
        let installed = request.generation();

        state.adaptation.last_analyzed_step = Some(50_000);
        state.adaptation.last_started = Some(Instant::now());
        state.adaptation.controller.energy_peak = 5.0;
        state.adaptation.controller.coarsen_streak = 2;
        let history = MeshAdaptationState::from_mesh(&active.mesh);
        state.adaptation.controller.state = Some(history.clone());
        state.coordinator.reset_requested = true;
        frame(&mut state, &mut request);
        assert!(!state.coordinator.reset_requested && request.generation() > installed);
        assert_eq!(state.adaptation.last_analyzed_step, None);
        assert!(state.adaptation.last_started.is_none());
        assert_eq!(state.adaptation.controller.energy_peak, 0.0);
        assert_eq!(state.adaptation.controller.coarsen_streak, 0);
        assert_eq!(
            state
                .adaptation
                .controller
                .state
                .map(|state| state.mesh_revision),
            Some(history.mesh_revision),
            "the mesh Reset kept keeps its history"
        );
    }

    /// Reported: the stored energy read a full snapshot's fields through the
    /// coefficients at the latest clock. A pumped medium's mass has moved on
    /// by then, so a snapshot that lagged the clock reported an energy it
    /// never held.
    #[test]
    fn a_pumped_snapshot_stores_the_energy_of_its_own_step() {
        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let pump = law_presets()
            .iter()
            .find(|preset| preset.name == "Parametric pump" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(pump, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        let active = activate(&mut state);
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        let mut display = CanonicalGpuDisplay::default();
        display.hold_switched_snapshot(1, temporal.initial_runtime().records().len());
        // The snapshot is of step 0; the clock has run 37 steps on.
        let mut clock = display.clock.unwrap();
        clock.accepted_steps = 37;
        clock.step_in_epoch = 37;
        clock.absolute_seconds = 37.0 * f64::from(clock.time_step);
        display.clock = Some(clock);

        let operator = &active.canonical_operator;
        let primary = operator.primary_mass().to_vec();
        let complementary = vec![Point2::default(); operator.complementary_degrees_of_freedom()];
        let (temporal, runtime, time, aligned) =
            super::super::stored_energy_view(&active, &display, None)
                .expect("a pumped medium's energy is read through its runtime");
        assert!(aligned);
        assert!(time.abs() < 1.0e-12, "read at {time}");
        let reported = temporal
            .energy_at(&primary, &complementary, time, &runtime)
            .unwrap();
        let at_snapshot = temporal
            .energy_at(&primary, &complementary, 0.0, &runtime)
            .unwrap();
        let at_clock = temporal
            .energy_at(&primary, &complementary, clock.absolute_seconds, &runtime)
            .unwrap();
        assert_eq!(reported, at_snapshot);
        assert!(
            (at_clock - at_snapshot).abs() > 1.0e-3 * at_snapshot,
            "the pump moved the mass between the two: {at_snapshot} and {at_clock}"
        );
    }

    /// Reported: the field AMR estimates from was the snapshot's flux read
    /// through the maps at the latest clock. A pumped medium's mass moves on
    /// over a snapshot's lag: 400 steps behind, its field read 1.193 where the
    /// snapshot held 0.833, while the rest of the estimate was taken at the
    /// snapshot's own step.
    #[test]
    fn a_snapshot_field_is_read_at_the_snapshots_step() {
        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let pump = law_presets()
            .iter()
            .find(|preset| preset.name == "Parametric pump" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(pump, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        let active = activate(&mut state);
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        let request = CanonicalGpuRequest::default();
        let mut canonical = CanonicalGpuDisplay::default();
        canonical.hold_switched_snapshot(
            request.generation(),
            temporal.initial_runtime().records().len(),
        );
        // The snapshot is of step 0; the clock has run 400 steps on.
        let mut clock = canonical.clock.unwrap();
        clock.accepted_steps = 400;
        clock.step_in_epoch = 400;
        clock.absolute_seconds = 400.0 * f64::from(clock.time_step);
        canonical.clock = Some(clock);
        let flux = active
            .canonical_operator
            .primary_mass()
            .iter()
            .map(|mass| *mass as f32)
            .collect::<Vec<_>>();
        canonical.hold_full_snapshot_flux(&flux);

        let snapshots = super::super::amr::indicator_snapshots(
            &active,
            &canonical,
            canonical.full_snapshot_completed_steps(),
            f64::from(clock.time_step),
            clock.absolute_seconds,
        )
        .expect("a snapshot at its clock's epoch reads");
        let operator = &active.canonical_operator;
        let snapshot = snapshots.displacement(&snapshots.field(operator).unwrap());
        let runtime = canonical
            .accepted_material_runtime(&temporal.initial_runtime())
            .unwrap();
        let flux = flux
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>();
        let at = |time| temporal.primary_field_at(&flux, time, &runtime).unwrap();
        let (at_snapshot, at_clock) = (at(0.0), at(clock.absolute_seconds));
        assert_eq!(snapshot.len(), at_snapshot.len());
        for (read, held) in snapshot.iter().zip(&at_snapshot) {
            assert!((read - held).abs() < 1.0e-5, "{read} for {held}");
        }
        assert!(
            (at_clock[0] - at_snapshot[0]).abs() > 0.1,
            "the pump moved the mass between the two: {} and {}",
            at_snapshot[0],
            at_clock[0]
        );
    }

    /// The picture of a medium whose coefficients follow their field is the
    /// field the device read from the copy's own state, shown as read; the
    /// host reads a copy's flux only where the device read none. The latest
    /// copy's field, which is painted only until a generation's first picture
    /// is played out, is taken only until then, and as the device read it
    /// where it did: through a field law's maps every read took 14 to 18 ms
    /// at 87,000 nodes natively, two a frame, and in Chrome the host's read
    /// of a copy the device had read held a running frame 25 to 31 ms. A
    /// full snapshot, which carries no read, keeps the field shown, unless
    /// it is the generation's first copy.
    #[test]
    fn a_painted_picture_is_shown_as_the_device_read_it() {
        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let kerr = law_presets()
            .iter()
            .find(|preset| preset.name == "Kerr medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(kerr, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        let active = activate(&mut state);
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        assert!(temporal.has_field_laws());
        let request = CanonicalGpuRequest::default();
        let mut canonical = CanonicalGpuDisplay::default();
        canonical.hold_switched_snapshot(
            request.generation(),
            temporal.initial_runtime().records().len(),
        );
        let runtime = canonical
            .accepted_material_runtime(&temporal.initial_runtime())
            .unwrap();
        let flux = active
            .canonical_operator
            .primary_mass()
            .iter()
            .map(|mass| (0.5 * mass) as f32)
            .collect::<Vec<_>>();
        let read = temporal
            .primary_field_at(
                &flux
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>(),
                0.0,
                &runtime,
            )
            .unwrap();
        let near_read = |values: &[f32]| {
            values.len() == read.len()
                && values
                    .iter()
                    .zip(&read)
                    .all(|(value, held)| (f64::from(*value) - held).abs() < 1.0e-5)
        };
        // Not the host's read of the flux: one it would not paint.
        let painted = vec![7.0_f32; flux.len()];
        let mut display = WaveDisplay::default();
        let refresh = |canonical: &CanonicalGpuDisplay, display: &mut WaveDisplay| {
            assert!(!super::super::refresh_canonical_wave_display(
                Some(&active),
                canonical,
                &request,
                None,
                display,
            ));
        };

        // A generation's first copy, a full snapshot, which carries no field
        // of the device's: the host reads its field, though the display
        // still shows another generation's of as many nodes, as after an
        // edit of a material alone.
        display.generation = canonical.generation.wrapping_add(1);
        display.current = vec![3.0; flux.len()];
        canonical.hold_full_snapshot_flux(&flux);
        refresh(&canonical, &mut display);
        assert!(near_read(&display.current), "a first full snapshot unread");
        // A copy the device read nothing from lands before any picture is
        // played out, as a receipt whose read failed would: the host reads
        // its field.
        display.current.clear();
        canonical.hold_live_copy(&flux, &[]);
        refresh(&canonical, &mut display);
        assert!(display.picture.is_empty());
        assert!(near_read(&display.current), "the latest copy unread");
        // The next copy carries the device's read, which is taken as read.
        canonical.hold_live_copy(&flux, &painted);
        refresh(&canonical, &mut display);
        assert!(display.picture.is_empty());
        assert_eq!(
            display.current, painted,
            "the device's read of the latest copy read again on the host"
        );
        // A full snapshot lands before the first picture: the field shown
        // stays the copy's before it.
        canonical.hold_full_snapshot_flux(&flux);
        refresh(&canonical, &mut display);
        assert_eq!(
            display.current, painted,
            "a full snapshot read on the host before the first picture"
        );
        // Played out, the picture is the device's read, and the next copy's
        // field is no longer read: the first release shows the copy without
        // one, the second waits for another, the third shows the second.
        for _ in 0..3 {
            canonical.release_pictures();
        }
        refresh(&canonical, &mut display);
        assert_eq!(
            display.picture, painted,
            "the device's read repainted by the host"
        );
        canonical.hold_live_copy(&flux, &painted);
        refresh(&canonical, &mut display);
        assert!(
            display.current.is_empty(),
            "a copy read past the first picture"
        );
        // A copy the device read nothing from is read by the host.
        canonical.hold_live_copy(&flux, &[]);
        for _ in 0..3 {
            canonical.release_pictures();
        }
        refresh(&canonical, &mut display);
        assert!(
            near_read(&display.picture),
            "a copy without a field left unread"
        );
    }

    /// Reported: a pulse went straight through a baffle. It was spread by
    /// straight-line distance over its region, and a unit pulse 0.03 from a
    /// reflecting baffle put 0.39 on its far side, where a point source at
    /// the same spot puts nothing.
    #[test]
    fn a_pulse_reaches_what_a_point_source_there_would() {
        let mut state = super::super::test_support::with_baffles(&[]);
        let active = activate(&mut state);
        let position = Point2::new(-0.03, 0.0);
        let region = state.region_at(position).unwrap();
        let width = f64::from(state.pulse.width);
        let increment = pulse_increment(&active, position, region, 1.0, width).unwrap();
        let operator = &active.canonical_operator;
        let elements = active
            .mesh
            .triangles
            .iter()
            .map(|triangle| triangle.region == region)
            .collect::<Vec<_>>();
        let source = funfern_core::PointSource {
            position,
            width,
            region,
            enabled: true,
            ..Default::default()
        };
        let weights = CanonicalForcing::point_source(operator, source, &elements, 0.0).unwrap();
        let points = operator.node_points();
        // Behind the baffle within the pulse's reach, and in front of it.
        let far = (0..points.len())
            .filter(|node| points[*node].x > 0.0 && points[*node].y.abs() < 0.4)
            .map(|node| increment[node])
            .fold(0.0, f64::max);
        let near = (0..points.len())
            .filter(|node| points[*node].x < 0.0)
            .map(|node| increment[node])
            .fold(0.0, f64::max);
        assert_eq!(far, 0.0, "the pulse reached behind the baffle");
        assert!(near > 0.5, "the pulse reached {near} on its own side");
        for (node, (pulse, weight)) in increment.iter().zip(weights.weights()).enumerate() {
            assert_eq!(
                *pulse > 0.0,
                *weight > 0.0,
                "node {node} at {:?}",
                points[node]
            );
        }
    }

    /// Reported: a pulse placed while the device was still taking another
    /// event was lost. It came off its slot before it was sent, and the
    /// refusal of a busy generation dropped it. A Switch pressed then went
    /// the same way. Both now wait for the generation to take them.
    #[test]
    fn a_pulse_or_switch_waits_for_a_busy_generation() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        test_device::connect(&mut world);
        let mut device = TestDevice::default();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         processed: bool| {
            if processed {
                test_device::lend(&mut world, request, &mut display, |world| {
                    device.answer(world, |device, world| device.process(world, true));
                    TestDevice::settle(world);
                });
            }
            let mut queue = world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
                queue
            });
            queue.apply(&mut world);
            test_device::lend(&mut world, request, &mut display, |world| {
                device.take(world)
            });
        };
        let mut state = Playground::default();
        let material = state.editor.document.model.draft.materials[0].clone();
        let switch = law_presets()
            .iter()
            .find(|preset| preset.name == "Switchable medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        state
            .editor
            .update_material(apply_law_preset(switch, &material).unwrap())
            .unwrap();
        settle(&mut state.editor);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, false);

        state.place_pulse(Point2::new(-0.2, 0.1));
        state.place_pulse(Point2::new(-0.1, 0.1));
        frame(&mut state, &mut request, false);
        assert!(request.live_event_pending());
        // What a fixture held at rest names (`lifecycle::rest_report`).
        assert_eq!(
            request.live_event_in_flight().map(|(_, kind)| kind),
            Some("pulse")
        );
        assert_eq!(
            state.coordinator.pending_pulses.len(),
            1,
            "the second waits"
        );
        frame(&mut state, &mut request, false);
        assert_eq!(
            state.coordinator.pending_pulses.len(),
            1,
            "{}",
            state.message
        );
        state.request_material_switch();
        frame(&mut state, &mut request, false);
        assert_eq!(
            state.coordinator.pending_switches,
            [material.id],
            "{}",
            state.message
        );

        frame(&mut state, &mut request, true);
        assert!(
            state.coordinator.pending_pulses.is_empty(),
            "the second pulse went"
        );
        assert_eq!(
            state.coordinator.pending_switches,
            [material.id],
            "the Switch waits for it"
        );
        frame(&mut state, &mut request, true);
        assert!(
            state.coordinator.pending_switches.is_empty(),
            "{}",
            state.message
        );
        assert_eq!(
            state.coordinator.switch_targets.get(&material.id),
            Some(&true)
        );
        assert!(request.live_event_pending());
        assert_eq!(
            request.live_event_in_flight().map(|(_, kind)| kind),
            Some("temporal switch")
        );
    }

    /// UI-11 of the 2026-10-20 review: `fire_times` leads a fire that takes
    /// a new generation by the last handoff's wall time, and `commit_in_place`
    /// recorded one for a live source patch or a measurements commit, with
    /// next to no pack and upload, so the next gate or Dirichlet fire started
    /// 0.1 to 0.5 s early. A commit that installs no generation leaves the
    /// record of the last one that did.
    #[test]
    fn an_in_place_commit_leaves_the_last_handoffs_record_alone() {
        let mut state = Playground::default();
        settle(&mut state.editor);
        activate(&mut state);
        // The record of a handoff that took its time, as in the fire-time test.
        state.handoff.last = Some(HandoffRecord {
            prepare_ms: 250.0,
            pack_ms: 60.0,
            drain_ms: 30.0,
            upload_ms: 60.0,
            timing: TopologyPreparationTiming::default(),
            action: TopologyMeshUpdateAction::Reuse,
            operator_reused: true,
            adapted: false,
            transferred: false,
            exact_nodes: 0,
            fresh: false,
            degrees_of_freedom: 0,
            triangles: 0,
            carve: None,
            repair_fallback: None,
        });
        // A probe is a measurement: the runtime commits its candidate in
        // place, installing no generation.
        state
            .editor
            .create_probe(
                "area".into(),
                [91, 220, 194],
                crate::topology_editor::TopologyProbeTarget::AreaRegion(BACKGROUND_REGION),
            )
            .unwrap();
        settle(&mut state.editor);
        let token = state
            .runtime
            .request(
                state.editor.revision,
                &state.editor.document,
                state.editor.compiled_accepted.clone(),
                funfern_core::MeshingOptions {
                    target_edge_length: 0.18,
                    ..funfern_core::MeshingOptions::default()
                },
                false,
            )
            .unwrap();
        for _ in 0..1_000_000 {
            if let Some(result) = state.runtime.advance(4096) {
                result.unwrap();
                break;
            }
        }
        state.commit_in_place(token, "Simulation measurements committed");
        assert_eq!(state.message, "Simulation measurements committed");
        let after = state.handoff.last.clone().unwrap();
        assert_eq!(
            (
                after.prepare_ms,
                after.pack_ms,
                after.drain_ms,
                after.upload_ms
            ),
            (250.0, 60.0, 30.0, 60.0),
            "the in-place commit rewrote the last handoff's record"
        );
    }

    /// A pulse, a Switch or a source edit begins an experiment once a readback
    /// holds it, and not before: adaptation's energy peak and the exposures'
    /// loudest levels start again then, from the field the readback holds.
    #[test]
    fn an_experiment_begins_with_the_readback_that_holds_its_event() {
        let mut state = Playground::default();
        state.adaptation.controller.energy_peak = 5.0;
        state.field_display.exposure.update(1.0, 0.0);
        state.coordinator.experiment_mark = Some(7);
        let mut display = CanonicalGpuDisplay::default();
        display.clock = Some(crate::canonical_gpu::CanonicalGpuDisplayClock {
            epoch: 0,
            epoch_origin_seconds: 0.0,
            absolute_seconds: 0.0,
            step_in_epoch: 0,
            accepted_steps: 0,
            local_seconds: 0.0,
            time_step: 0.01,
            event_serial: 6,
        });
        state.land_experiment_mark(&display);
        assert_eq!(state.adaptation.controller.energy_peak, 5.0);
        assert_eq!(state.coordinator.experiment_mark, Some(7));
        display.clock.as_mut().unwrap().event_serial = 7;
        state.land_experiment_mark(&display);
        assert_eq!(state.adaptation.controller.energy_peak, 0.0);
        assert_eq!(state.coordinator.experiment_mark, None);
        state.field_display.exposure.update(1.0e-3, 0.0);
        assert_eq!(state.field_display.exposure.visibility(1.0e-3), 1.0);
    }

    /// A Reset zeroes the field on the GPU, but the outgoing field stays on
    /// display until the zeroed generation's first picture arrives, a few
    /// frames; a scale restarted at the request measured that residue and
    /// painted it at full brightness, a field at 6% of its peak repainted at
    /// about 76% for a tenth of a second. The scale restarts when the new
    /// picture is on display. The guard this replaces set the Reset flag and
    /// never ran the Reset path (UI-13 of the 2026-10-20 review).
    #[test]
    fn asking_for_a_new_field_does_not_magnify_the_outgoing_one() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         display: &CanonicalGpuDisplay| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };
        let mut state = Playground::default();
        settle(&mut state.editor);
        activate(&mut state);
        state.field_display.exposure.update(3.0e-2, 0.016);
        let residue = 3.8e-6;
        let held = state.field_display.exposure.update(residue, 0.016).unwrap();
        assert!(residue / held < 0.01, "the residue was not already dark");

        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, &display);
        assert!(
            !state.coordinator.reset_requested,
            "the Reset was installed: {}",
            state.message
        );
        // The outgoing field is still what the display shows.
        let after = state.field_display.exposure.update(residue, 0.016).unwrap();
        assert!(
            residue / after < 0.01,
            "the outgoing field was magnified to {:.0}%",
            100.0 * residue / after
        );
        // The restart waits for the zeroed generation's picture; a frame with
        // it on display restarts the scale. The residue reads about 1% either
        // way, since the remembered peak holds the quiet floor above dust, so
        // the mechanism is what is checked.
        assert!(
            state.field_display.restart_at_generation.is_some(),
            "the restart waits for the picture"
        );
        display.generation = request.generation();
        frame(&mut state, &mut request, &display);
        assert!(
            state.field_display.restart_at_generation.is_none(),
            "the picture arrived and the scale restarted"
        );
    }

    /// Reported: Switch pressed on one material and then on another while
    /// the device was busy sent only the second. Each waited in the same
    /// slot, so the later press replaced the earlier one. Both now wait their
    /// turn, and a second press of a material already waiting is the same
    /// request.
    #[test]
    fn switches_on_two_materials_both_wait_for_a_busy_generation() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        test_device::connect(&mut world);
        let mut device = TestDevice::default();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         processed: bool| {
            if processed {
                test_device::lend(&mut world, request, &mut display, |world| {
                    device.answer(world, |device, world| device.process(world, true));
                    TestDevice::settle(world);
                });
            }
            let mut queue = world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
                queue
            });
            queue.apply(&mut world);
            test_device::lend(&mut world, request, &mut display, |world| {
                device.take(world)
            });
        };
        let mut state = Playground::default();
        let switch = law_presets()
            .iter()
            .find(|preset| preset.name == "Switchable medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        let first = state.editor.document.model.draft.materials[0].clone();
        state
            .editor
            .update_material(apply_law_preset(switch, &first).unwrap())
            .unwrap();
        let second = state.editor.add_material().unwrap();
        let added = state
            .editor
            .document
            .model
            .draft
            .material(second)
            .unwrap()
            .clone();
        state
            .editor
            .update_material(apply_law_preset(switch, &added).unwrap())
            .unwrap();
        state
            .editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.5, 0.3), 0.15),
                crate::topology_editor::ClosedCurvePurpose::Subdomain { material: second },
            )
            .unwrap();
        settle(&mut state.editor);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, false);

        state.place_pulse(Point2::new(-0.2, 0.1));
        frame(&mut state, &mut request, false);
        assert!(request.live_event_pending(), "the pulse holds the device");
        state.queue_switch(first.id);
        state.queue_switch(second);
        state.queue_switch(first.id);
        assert_eq!(state.coordinator.pending_switches, [first.id, second]);

        frame(&mut state, &mut request, true);
        frame(&mut state, &mut request, true);
        assert!(
            state.coordinator.pending_switches.is_empty(),
            "{}",
            state.message
        );
        assert_eq!(state.coordinator.switch_targets.get(&first.id), Some(&true));
        assert_eq!(state.coordinator.switch_targets.get(&second), Some(&true));
    }

    /// RT-04: a pulse clicked after a Switch press waits for it. The two
    /// wait in queues of their own, and a frame offered the pulses first, so
    /// in most of the event fixtures' bursts a click landed before a Switch
    /// pressed before it (2026-11-07). They now go in the order pressed.
    #[test]
    fn a_pulse_clicked_after_a_switch_press_waits_for_it() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        test_device::connect(&mut world);
        let mut device = TestDevice::default();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         processed: bool| {
            if processed {
                test_device::lend(&mut world, request, &mut display, |world| {
                    device.answer(world, |device, world| device.process(world, true));
                    TestDevice::settle(world);
                });
            }
            let mut queue = world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
                queue
            });
            queue.apply(&mut world);
            test_device::lend(&mut world, request, &mut display, |world| {
                device.take(world)
            });
        };
        let mut state = Playground::default();
        let switch = law_presets()
            .iter()
            .find(|preset| preset.name == "Switchable medium" && preset.row == LawPresetRow::Mass)
            .unwrap();
        let medium = state.editor.document.model.draft.materials[0].clone();
        state
            .editor
            .update_material(apply_law_preset(switch, &medium).unwrap())
            .unwrap();
        settle(&mut state.editor);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, false);

        state.place_pulse(Point2::new(-0.2, 0.1));
        frame(&mut state, &mut request, false);
        assert!(request.live_event_pending(), "the pulse holds the device");
        state.queue_switch(medium.id);
        state.place_pulse(Point2::new(0.3, -0.2));

        frame(&mut state, &mut request, true);
        assert!(
            state.coordinator.pending_switches.is_empty()
                && state.coordinator.pending_pulses.len() == 1,
            "the Switch pressed first goes first: {} Switches and {} pulses wait",
            state.coordinator.pending_switches.len(),
            state.coordinator.pending_pulses.len()
        );
        frame(&mut state, &mut request, true);
        assert!(
            state.coordinator.pending_pulses.is_empty(),
            "{}",
            state.message
        );
        assert!(state.coordinator.presses.is_empty());
    }

    /// Reported: Reset replayed a waiting pulse. With one pulse sent and one
    /// waiting, Reset installed the new generation and the waiting pulse
    /// went into its cleared field in the same frame.
    #[test]
    fn reset_drops_what_waits_for_the_old_run() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground, request: &mut CanonicalGpuRequest| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };
        let mut state = Playground::default();
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request);
        state.place_pulse(Point2::new(-0.2, 0.1));
        state.place_pulse(Point2::new(-0.1, 0.1));
        frame(&mut state, &mut request);
        assert_eq!(
            state.coordinator.pending_pulses.len(),
            1,
            "the second waits"
        );
        let material = state.editor.document.model.draft.materials[0].id;
        state.queue_switch(material);

        let before = request.generation();
        state.coordinator.reset_requested = true;
        frame(&mut state, &mut request);
        assert!(request.generation() > before, "{}", state.message);
        assert!(
            !request.live_event_pending(),
            "a waiting pulse reached the reset run"
        );
        assert!(state.coordinator.pending_pulses.is_empty());
        assert!(state.coordinator.pending_switches.is_empty());
    }

    /// A medium switched to twice its mass, with the snapshot that says so.
    fn doubled_mass_medium() -> (Arc<PreparedTopology>, CanonicalGpuDisplay) {
        let mut state = Playground::default();
        let mut material = state.editor.document.model.draft.materials[0].clone();
        material.mass_law.alternate = Some(ScalarField::constant(2.0));
        state.editor.update_material(material).unwrap();
        settle(&mut state.editor);
        let active = activate(&mut state);
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        assert!(!temporal.has_field_laws() && !temporal.has_restoring());
        let mut display = CanonicalGpuDisplay::default();
        display.hold_switched_snapshot(1, temporal.initial_runtime().records().len());
        (active, display)
    }

    /// Reported: a switched or pumped linear medium was painted through its
    /// authored mass, since only a field law sent the picture through the
    /// time-driven maps. At twice the mass, the authored unit field is 0.5.
    #[test]
    fn a_switched_medium_paints_the_field_at_its_current_mass() {
        let (active, display) = doubled_mass_medium();
        let flux = active
            .canonical_operator
            .primary_mass()
            .iter()
            .map(|mass| *mass as f32)
            .collect::<Vec<_>>();
        let clock = super::super::latest_clock(&display);
        let (field, fell_back) = super::super::primary_field(&active, &display, None, &flux, clock);
        assert!(!field.is_empty() && !fell_back);
        for value in field {
            assert!((value - 0.5).abs() < 1.0e-6, "painted {value}");
        }
    }

    /// UI-19 of the 2026-10-20 review: where a field-law map could not be
    /// inverted the painted field fell back to the linear `Q/M`, a different
    /// field from the one the solver steps, and nothing was reported. The
    /// fallback is reported, and the log carries it as a display error.
    #[test]
    fn a_field_laws_fallback_is_reported() {
        let mut state = Playground::default();
        let mut material = state.editor.document.model.draft.materials[0].clone();
        material.mass_law.field = FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(-0.2),
            amplitude_bound: Some(ScalarField::constant(1.0)),
        };
        state.editor.update_material(material).unwrap();
        settle(&mut state.editor);
        let active = activate(&mut state);
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        assert!(temporal.has_field_laws());
        let mut display = CanonicalGpuDisplay::default();
        display.hold_switched_snapshot(1, temporal.initial_runtime().records().len());
        let clock = super::super::latest_clock(&display);
        let mass = active.canonical_operator.primary_mass();
        let gentle = mass
            .iter()
            .map(|mass| (0.1 * mass) as f32)
            .collect::<Vec<_>>();
        let (_, fell_back) = super::super::primary_field(&active, &display, None, &gentle, clock);
        assert!(!fell_back, "a field inside its bound maps");
        let wild = mass
            .iter()
            .map(|mass| (50.0 * mass) as f32)
            .collect::<Vec<_>>();
        let (field, fell_back) = super::super::primary_field(&active, &display, None, &wild, clock);
        assert!(fell_back, "a flux past the bound has no field");
        assert!(field.iter().all(|value| (*value - 50.0).abs() < 1.0e-3));
        state.field_display.fell_back = fell_back;
        state.record_events(1.0);
        assert_eq!(
            state.event_log.entries.len(),
            1,
            "{:?}",
            state.event_log.entries
        );
        assert_eq!(state.event_log.entries[0].source, EventSource::Display);
        assert!(state.diagnostics_warning());
    }

    /// UI-3 of the 2026-10-20 review: after every generation change, and
    /// across a rebase until the next snapshot, no snapshot and clock agree
    /// on an epoch, and the display read the field through the authored
    /// runtime while the device ran the carried one: a thrown Switch painted
    /// E_z four times too large for 0.25 to 0.5 s, and a straddling snapshot
    /// put four times the energy into the latched peak. The display reads
    /// through the last runtime a snapshot and the clock agreed on, and says
    /// when the two do not.
    #[test]
    fn a_switched_medium_paints_through_the_runtime_last_agreed_on() {
        let (active, mut display) = doubled_mass_medium();
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        let held = display
            .accepted_material_runtime(&temporal.initial_runtime())
            .expect("the snapshot and the clock agree");
        let flux = active
            .canonical_operator
            .primary_mass()
            .iter()
            .map(|mass| *mass as f32)
            .collect::<Vec<_>>();
        // The clock moves to an epoch the snapshot is not of.
        display.clock.as_mut().unwrap().epoch = 1;
        assert!(
            display
                .accepted_material_runtime(&temporal.initial_runtime())
                .is_none(),
            "the two still agree"
        );
        let clock = super::super::latest_clock(&display);
        let (_, _, _, aligned) = super::super::stored_energy_view(&active, &display, Some(&held))
            .expect("a switched medium's energy is read through a runtime");
        assert!(!aligned, "a disagreement must be reported");
        let (field, _) = super::super::primary_field(&active, &display, Some(&held), &flux, clock);
        assert!(!field.is_empty());
        for value in field {
            assert!(
                (value - 0.5).abs() < 1.0e-6,
                "painted {value} through the authored mass"
            );
        }
        // Nothing agreed on yet: the authored runtime is all there is.
        let (authored, _) = super::super::primary_field(&active, &display, None, &flux, clock);
        assert!(authored.iter().all(|value| (value - 1.0).abs() < 1.0e-6));
    }

    /// Reported: the stored energy of a switched or pumped linear medium was
    /// the authored quadratic form, which also fed the AMR energy peak. The
    /// authored unit field at twice the mass is half the field, and half the
    /// energy.
    #[test]
    fn a_switched_medium_stores_the_energy_of_its_current_mass() {
        let (active, display) = doubled_mass_medium();
        let operator = &active.canonical_operator;
        let primary = operator.primary_mass().to_vec();
        let complementary = vec![Point2::default(); operator.complementary_degrees_of_freedom()];
        let auxiliary = operator.thin_gap_samples().len()
            + operator
                .outgoing_boundary()
                .map_or(0, |boundary| boundary.auxiliary_count());
        let authored =
            canonical_energy_breakdown(operator, &primary, &complementary, &vec![0.0; auxiliary])
                .unwrap()
                .total();
        let (temporal, runtime, time, _) =
            super::super::stored_energy_view(&active, &display, None)
                .expect("a switched medium's energy is read through its runtime");
        let energy = temporal
            .energy_at(&primary, &complementary, time, &runtime)
            .unwrap();
        assert!(
            (energy - 0.5 * authored).abs() <= 1.0e-9 * authored,
            "stored {energy}, authored {authored}"
        );
    }

    /// A snapshot's fields on `active`'s operator: fluxes that vary from
    /// node to node, `amplitude` times the authored field, and lanes and an
    /// `r` of their own.
    fn snapshot_fields(
        active: &PreparedTopology,
        amplitude: f64,
    ) -> (Vec<f64>, Vec<Point2>, Vec<f64>, Vec<f64>) {
        let operator = &active.canonical_operator;
        let primary = operator
            .primary_mass()
            .iter()
            .enumerate()
            .map(|(node, mass)| amplitude * mass * (node as f64 * 0.37).sin())
            .collect::<Vec<_>>();
        let complementary = operator
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, sample)| {
                let field = Point2::new((index as f64 * 0.11).cos(), (index as f64 * 0.23).sin());
                let inverse = sample.complementary_inverse;
                // The flux whose authored field is `field`.
                let det = inverse.xx * inverse.yy - inverse.xy * inverse.xy;
                Point2::new(
                    (inverse.yy * field.x - inverse.xy * field.y) / det,
                    (inverse.xx * field.y - inverse.xy * field.x) / det,
                ) * amplitude
            })
            .collect::<Vec<_>>();
        let lanes = operator.thin_gap_samples().len()
            + operator
                .outgoing_boundary()
                .map_or(0, |boundary| boundary.auxiliary_count());
        let auxiliary = (0..lanes)
            .map(|lane| 0.01 * (lane as f64 * 0.53).sin())
            .collect::<Vec<_>>();
        let integrated = (0..operator.degrees_of_freedom())
            .map(|node| amplitude * (node as f64 * 0.19).cos())
            .collect::<Vec<_>>();
        (primary, complementary, auxiliary, integrated)
    }

    /// The energy and strengths a reading of `fields` reports, advanced by
    /// each of `units` in turn, the last until it is done, through
    /// `active`'s temporal operator at `time` where it has one.
    fn read_in_units(
        active: &Arc<PreparedTopology>,
        fields: &(Vec<f64>, Vec<Point2>, Vec<f64>, Vec<f64>),
        time: f64,
        units: &[usize],
    ) -> (Option<f64>, Vec<CanonicalNonlinearStrength>) {
        let maps = active
            .canonical_temporal_operator
            .clone()
            .map(|temporal| (temporal.clone(), temporal.initial_runtime(), time));
        let mut job = EnergyJob::new(
            active.clone(),
            1,
            maps,
            fields.0.clone(),
            fields.1.clone(),
            fields.2.clone(),
            fields.3.clone(),
        );
        let mut advances = 0;
        while !job.advance(units[advances.min(units.len() - 1)]) {
            advances += 1;
            assert!(advances < 10_000_000, "the reading never ends");
        }
        (job.energy(), job.strengths())
    }

    /// `material` updated through `change`, prepared and activated.
    fn medium(change: impl FnOnce(&mut Material)) -> Arc<PreparedTopology> {
        let mut state = Playground::default();
        let mut material = state.editor.document.model.draft.materials[0].clone();
        change(&mut material);
        state.editor.update_material(material).unwrap();
        settle(&mut state.editor);
        activate(&mut state)
    }

    /// The reading reads a switched medium's snapshot through its maps, at
    /// half the authored energy here, and never takes the fixed breakdown's.
    #[test]
    fn a_switched_snapshots_reading_reads_its_current_mass() {
        let (active, display) = doubled_mass_medium();
        let operator = &active.canonical_operator;
        let primary = operator.primary_mass().to_vec();
        let complementary = vec![Point2::default(); operator.complementary_degrees_of_freedom()];
        let auxiliary = operator.thin_gap_samples().len()
            + operator
                .outgoing_boundary()
                .map_or(0, |boundary| boundary.auxiliary_count());
        let authored =
            canonical_energy_breakdown(operator, &primary, &complementary, &vec![0.0; auxiliary])
                .unwrap()
                .total();
        let (temporal, runtime, time, _) =
            super::super::stored_energy_view(&active, &display, None).unwrap();
        let mut job = EnergyJob::new(
            active.clone(),
            1,
            Some((temporal, runtime, time)),
            primary,
            complementary,
            vec![0.0; auxiliary],
            Vec::new(),
        );
        while !job.advance(EnergyJob::UNIT) {}
        let energy = job.energy().unwrap();
        assert!(
            (energy - 0.5 * authored).abs() <= 1.0e-9 * authored,
            "read {energy}, authored {authored}"
        );
    }

    /// A medium with a restoring law alone keeps the authored coefficients:
    /// the reading takes the fixed breakdown's bulk energy, which is the one
    /// its maps read, and adds the restoring store; a snapshot without its
    /// `r` has none.
    #[test]
    fn a_restoring_snapshots_reading_takes_the_fixed_bulk_energy() {
        let active = medium(|material| {
            material.restoring = RestoringLaw::KleinGordon {
                omega0: ScalarField::constant(3.0),
            };
        });
        let temporal = active.canonical_temporal_operator.as_ref().unwrap();
        assert!(
            temporal.has_restoring() && !temporal.has_temporal_laws() && !temporal.has_field_laws()
        );
        let fields = snapshot_fields(&active, 0.01);
        let (primary, complementary, auxiliary, integrated) = &fields;
        let breakdown = canonical_energy_breakdown(
            &active.canonical_operator,
            primary,
            complementary,
            auxiliary,
        )
        .unwrap();
        let store = temporal.restoring_energy(integrated);
        let (energy, strengths) = read_in_units(&active, &fields, 1.0, &[EnergyJob::UNIT]);
        let energy = energy.unwrap();
        assert_eq!(
            energy,
            breakdown.primary
                + breakdown.complementary
                + breakdown.thin_gap
                + breakdown.outgoing
                + store
        );
        assert!(store > 1.0e-2 * energy, "a store of {store} in {energy}");
        let through_maps = temporal
            .energy_at(primary, complementary, 1.0, &temporal.initial_runtime())
            .unwrap()
            + breakdown.thin_gap
            + breakdown.outgoing
            + store;
        assert!(
            (energy - through_maps).abs() <= 1.0e-12 * energy,
            "read {energy}, through the maps {through_maps}"
        );
        assert!(strengths.is_empty());
        let without_r = (
            primary.clone(),
            complementary.clone(),
            auxiliary.clone(),
            Vec::new(),
        );
        assert_eq!(
            read_in_units(&active, &without_r, 1.0, &[EnergyJob::UNIT]).0,
            None
        );
    }

    /// The reading spread over frames reports what the one-pass readouts it
    /// replaced did, bit for bit, however it is cut: the fixed breakdown on
    /// an authored medium, and the maps' energy and the strengths on a
    /// pumped medium and on a Kerr one.
    #[test]
    fn a_reading_cut_into_units_reports_what_the_one_pass_readouts_did() {
        let preset = |name: &str| {
            law_presets()
                .iter()
                .find(|preset| preset.name == name && preset.row == LawPresetRow::Mass)
                .unwrap()
        };
        let media = [
            ("authored", medium(|_| {})),
            (
                "pumped",
                medium(|material| {
                    *material = apply_law_preset(preset("Parametric pump"), material).unwrap();
                }),
            ),
            (
                "Kerr",
                medium(|material| {
                    *material = apply_law_preset(preset("Kerr medium"), material).unwrap();
                }),
            ),
        ];
        let time = 0.37;
        for (name, active) in &media {
            let fields = snapshot_fields(active, 0.6);
            let (primary, complementary, auxiliary, _) = &fields;
            let breakdown = canonical_energy_breakdown(
                &active.canonical_operator,
                primary,
                complementary,
                auxiliary,
            )
            .unwrap();
            let (energy, strengths) = match &active.canonical_temporal_operator {
                None => (breakdown.total(), Vec::new()),
                Some(temporal) => {
                    let runtime = temporal.initial_runtime();
                    let bulk = temporal
                        .energy_at(primary, complementary, time, &runtime)
                        .unwrap();
                    (
                        bulk + breakdown.thin_gap + breakdown.outgoing + 0.0,
                        temporal
                            .nonlinear_strength(primary, complementary, time, &runtime)
                            .unwrap(),
                    )
                }
            };
            assert_eq!(
                *name == "Kerr",
                !strengths.is_empty(),
                "{name}: a field law's strengths and no other's"
            );
            if *name == "pumped" {
                assert!(
                    (energy - breakdown.total()).abs() > 1.0e-6 * energy,
                    "the pump moves the mass at {time}"
                );
            }
            for units in [
                &[1][..],
                &[7],
                &[EnergyJob::UNIT],
                &[usize::MAX],
                &[7, usize::MAX],
            ] {
                let read = read_in_units(active, &fields, time, units);
                assert_eq!(
                    read,
                    (Some(energy), strengths.clone()),
                    "{name} in units of {units:?}"
                );
            }
        }
    }

    /// A reading of a generation no longer running is dropped, never
    /// reported or fed to the AMR peak.
    #[test]
    fn a_reading_of_a_generation_no_longer_running_is_dropped() {
        let mut state = Playground::default();
        let active = activate(&mut state);
        let fields = snapshot_fields(&active, 0.6);
        let job = || {
            EnergyJob::new(
                active.clone(),
                4,
                None,
                fields.0.clone(),
                fields.1.clone(),
                fields.2.clone(),
                fields.3.clone(),
            )
        };
        state.energy.job = Some(job());
        state.read_energy(5);
        assert!(state.energy.job.is_none());
        assert_eq!(state.energy.total, None, "a stale reading reported");
        assert_eq!(state.adaptation.controller.energy_peak, 0.0);
        state.energy.job = Some(job());
        state.read_energy(4);
        assert!(
            state.energy.job.is_none(),
            "a small reading ends in its frame"
        );
        assert!(state.energy.total.is_some_and(|energy| energy > 0.0));
        assert!(state.adaptation.controller.energy_peak > 0.0);
    }

    /// GPU-7 of the 2026-10-20 review: a candidate with a buffer past what
    /// the device binds is refused before its upload, the running generation
    /// kept and the refusal in the diagnostics warning. Uploaded, its bind
    /// group failed validation and stopped rendering for good.
    #[test]
    fn a_candidate_past_the_device_limits_is_refused_before_its_upload() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground, request: &mut CanonicalGpuRequest| {
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
            });
        };
        let mut state = with_baffles(&[]);
        let accepted = activate(&mut state).bundle.token;
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request);
        let generation = request.generation();
        assert_ne!(generation, 0, "Reset installed the running generation");

        // A device that binds a kibibyte at most, and a finer mesh to hand
        // off to.
        request.set_limits(Some(crate::canonical_gpu::CanonicalGpuLimits {
            max_storage_buffer_binding_size: 1024,
            max_buffer_size: 1 << 30,
            max_compute_workgroups_per_dimension: 65_535,
        }));
        state.editor.document.presentation.mesh_edge *= 0.5;
        for _ in 0..100_000 {
            if state.runtime.last_error().is_some() || state.coordinator.uploading.is_some() {
                break;
            }
            frame(&mut state, &mut request);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(state.coordinator.uploading.is_none(), "no upload began");
        assert_eq!(request.generation(), generation);
        assert_eq!(request.handoff_outcome(), CanonicalGpuHandoffOutcome::None);
        assert_eq!(state.runtime.active().unwrap().bundle.token, accepted);
        let refusal = state.runtime.last_error().expect("the refusal is recorded");
        assert!(
            refusal.message.contains("this device binds"),
            "{}",
            refusal.message
        );
        assert!(state.diagnostics_warning());
    }

    /// MESH-4 of the 2026-10-20 review: a committed mesh starts the coarsening
    /// confirmation afresh. A streak left from the old mesh let the new one be
    /// coarsened on a single estimate taken right after its transfer, an extra
    /// handoff each time, each with its interpolation error.
    #[test]
    fn a_committed_mesh_starts_the_coarsening_confirmation_afresh() {
        fn frame(
            world: &mut World,
            device: &mut TestDevice,
            state: &mut Playground,
            request: &mut CanonicalGpuRequest,
            display: &mut CanonicalGpuDisplay,
        ) {
            let mut recorders = WaveGpuRequest::default();
            let vector = VectorOverlayDisplay::default();
            let mut queue = world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
                queue
            });
            queue.apply(world);
            test_device::lend(world, request, display, |world| device.take(world));
        }
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        test_device::connect(&mut world);
        let mut device = TestDevice::default();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut state = with_baffles(&[]);
        activate(&mut state);
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(
            &mut world,
            &mut device,
            &mut state,
            &mut request,
            &mut display,
        );

        // One estimate on the old mesh asked to coarsen; a finer mesh hands off.
        state.adaptation.controller.coarsen_streak = 1;
        state.editor.document.presentation.mesh_edge *= 0.5;
        for _ in 0..100_000 {
            if state.coordinator.uploading.is_some() {
                break;
            }
            frame(
                &mut world,
                &mut device,
                &mut state,
                &mut request,
                &mut display,
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            request.handoff_outcome(),
            CanonicalGpuHandoffOutcome::Pending,
            "the handoff began"
        );
        test_device::lend(&mut world, &mut request, &mut display, |world| {
            device.answer(world, |device, world| device.admit(world, true));
            TestDevice::settle(world);
        });
        frame(
            &mut world,
            &mut device,
            &mut state,
            &mut request,
            &mut display,
        );
        assert!(
            state.coordinator.uploading.is_none(),
            "the mesh is committed"
        );
        assert_eq!(
            state.adaptation.controller.coarsen_streak, 0,
            "the old mesh's streak is gone"
        );
    }

    /// Reported: a rejected handoff kept the candidate's step. The upload took
    /// it when it started, and the rejection left it in place under the
    /// retained generation - mispacing the solver, and making the speed ceiling
    /// see a step it had not asked for and request the rejected revision again,
    /// past the guard that stops a failed revision being retried every frame.
    #[test]
    fn a_rejected_handoff_keeps_the_accepted_step() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        test_device::connect(&mut world);
        let mut device = TestDevice::default();
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        let mut recorders = WaveGpuRequest::default();
        let vector = VectorOverlayDisplay::default();
        let mut frame = |state: &mut Playground,
                         request: &mut CanonicalGpuRequest,
                         admitted: Option<bool>| {
            if let Some(admit) = admitted {
                test_device::lend(&mut world, request, &mut display, |world| {
                    device.answer(world, |device, world| device.admit(world, admit));
                    TestDevice::settle(world);
                });
            }
            let mut queue = world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                state.refresh_runtime(
                    request,
                    &display,
                    &mut recorders,
                    &vector,
                    &mut assets,
                    &mut commands,
                    1.0 / 60.0,
                );
                queue
            });
            queue.apply(&mut world);
            test_device::lend(&mut world, request, &mut display, |world| {
                device.take(world)
            });
        };

        // A running generation, installed by Reset. Paused, so that no steps
        // are owed and the handoff finds the complete-step boundary it needs.
        let mut state = with_baffles(&[]);
        let accepted = activate(&mut state).bundle.token;
        state.coordinator.requested_revision = Some(state.editor.revision);
        state.coordinator.requested_edge = state.editor.document.presentation.mesh_edge;
        state.coordinator.reset_requested = true;
        state.wave_running = false;
        frame(&mut state, &mut request, None);
        let step = state.coordinator.uploaded_time_step;
        assert!(step > 0.0);

        // A finer mesh wants a smaller step, so its candidate hands off.
        state.editor.document.presentation.mesh_edge *= 0.5;
        for _ in 0..100_000 {
            if state.coordinator.uploading.is_some() {
                break;
            }
            frame(&mut state, &mut request, None);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let candidate = state
            .coordinator
            .uploading
            .as_ref()
            .expect("the handoff began")
            .time_step;
        assert_eq!(
            request.handoff_outcome(),
            CanonicalGpuHandoffOutcome::Pending
        );
        assert!(
            (candidate / step - 1.0).abs() > TIME_STEP_HYSTERESIS,
            "the candidate must want a different step: {candidate:e} against {step:e}"
        );
        assert_eq!(
            state.solver_time_step(),
            step,
            "until the device publishes it, the accepted generation is stepping"
        );

        frame(&mut state, &mut request, Some(false));
        assert!(state.coordinator.uploading.is_none());
        assert_eq!(state.runtime.active().unwrap().bundle.token, accepted);
        assert_eq!(state.solver_time_step(), step);

        frame(&mut state, &mut request, None);
        assert!(
            !state.preparation_in_progress()
                && state
                    .runtime
                    .last_error()
                    .is_some_and(|failure| failure.message.contains("handoff rejected")),
            "the rejected revision is not prepared again"
        );
    }
}
