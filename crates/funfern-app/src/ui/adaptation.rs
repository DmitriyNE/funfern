//! Adaptation as the app keeps it between frames: the error estimate and the
//! new mesh in flight or done, what the panel says of them, the controller
//! that decides from one estimate to the next, and the cleanup of the
//! stationary flux a handoff leaves.

use super::*;
use bevy::platform::time::Instant;

pub(super) struct Adaptation {
    /// What the panel says adaptation is doing.
    pub(super) status: String,
    pub(super) error: Option<String>,
    pub(super) last_started: Option<Instant>,
    pub(super) last_analyzed_step: Option<u64>,
    /// The GPU generation the estimator last saw and the solver step it
    /// first showed, so a mesh is estimated only once it has stepped.
    pub(super) generation_start: Option<(u64, u64)>,
    pub(super) indicator_job: Option<AmrIndicatorJob>,
    pub(super) indicator_completed: Option<Result<SolutionIndicatorResult, AmrIndicatorError>>,
    pub(super) indicator_source: Option<AmrIndicatorSource>,
    pub(super) indicator_result: Option<SolutionIndicatorResult>,
    /// The last estimate's report as the panel states it. A handoff drops the
    /// estimate, whose targets belong to the mesh it left, but what the panel
    /// says of it - the error, the size rule, a forcing under the floor - holds
    /// until the next estimate replaces it, rather than leaving the panel for
    /// the half second between them and shifting everything below.
    pub(super) shown_report: Option<SolutionIndicatorReport>,
    pub(super) mesh_job: Option<MeshAdaptationJob>,
    pub(super) mesh_completed: Option<Result<MeshAdaptationResult, MeshAdaptationError>>,
    /// Revision of the active mesh the running adaptation started from. The
    /// job is dropped as soon as that mesh is no longer the active one.
    pub(super) mesh_source: Option<AdaptationSource>,
    pub(super) mesh_report: Option<MeshAdaptationReport>,
    /// What adaptation keeps from one estimate to the next.
    pub(super) controller: AdaptationController,
    /// Taking away the stationary flux the last handoff left; see
    /// `flux_cleanup`.
    pub(super) cleanup: Option<FluxCleanup>,
    /// Its solve where no worker took it, and a solve's answer not yet read.
    pub(super) cleanup_job: Option<CanonicalStationaryFluxJob>,
    pub(super) cleanup_completed: Option<Result<CanonicalStationaryFlux, WaveError>>,
}

impl Default for Adaptation {
    fn default() -> Self {
        Self {
            status: "waiting for solution".into(),
            error: None,
            last_started: None,
            last_analyzed_step: None,
            generation_start: None,
            indicator_job: None,
            indicator_completed: None,
            indicator_source: None,
            indicator_result: None,
            shown_report: None,
            mesh_job: None,
            mesh_completed: None,
            mesh_source: None,
            mesh_report: None,
            controller: AdaptationController::default(),
            cleanup: None,
            cleanup_job: None,
            cleanup_completed: None,
        }
    }
}

impl Adaptation {
    /// Forgets every estimate and adaptation in flight and their results;
    /// what the worker holds is the caller's to cancel.
    pub(super) fn forget_work(&mut self) {
        self.indicator_job = None;
        self.indicator_completed = None;
        self.indicator_source = None;
        self.mesh_job = None;
        self.mesh_completed = None;
        self.mesh_source = None;
        self.controller.pending = None;
        self.controller.coarsening = None;
        self.indicator_result = None;
        self.shown_report = None;
        self.controller.coarsen_streak = 0;
        self.controller.forget_refusals_in_a_row();
    }

    /// Forgets what adaptation knew of the outgoing mesh, as at launch.
    pub(super) fn forget_mesh(&mut self) {
        self.controller.state = None;
        self.mesh_report = None;
        self.error = None;
        self.last_started = None;
        self.last_analyzed_step = None;
        self.controller.energy_peak = 0.0;
        self.status = "waiting for solution".into();
    }

    /// Forgets the flux cleanup, its solve and the solve's answer; what the
    /// worker holds is the caller's to cancel.
    pub(super) fn drop_cleanup(&mut self) {
        self.cleanup = None;
        self.cleanup_job = None;
        self.cleanup_completed = None;
    }

    /// Whether the running generation's handoff flux is still to be taken
    /// away. Estimates wait for it: what they read of it is error the next
    /// event removes.
    pub(super) fn cleanup_pending(&self, generation: u64) -> bool {
        self.cleanup
            .as_ref()
            .is_some_and(|cleanup| cleanup.generation == generation)
    }
}
