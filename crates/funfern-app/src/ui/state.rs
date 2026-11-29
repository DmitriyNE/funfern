//! The editor resource itself: every piece of state one Playground carries,
//! and the scene it starts on.

use crate::topology_editor::TopologyEditor;
use crate::topology_runtime::TopologyRuntime;
use crate::topology_viewport::TopologySelection;
use bevy::platform::time::Instant;
use bevy::prelude::*;
use bevy_egui::egui;
use funfern_core::*;

use super::workers::{BackgroundAmrWorker, BackgroundPreparationWorker};
use super::*;

/// The mesh an adaptation started from: its revision and its geometry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AdaptationSource {
    pub(super) mesh_revision: u64,
    pub(super) geometry_revision: u64,
}

impl AdaptationSource {
    pub(super) fn of(mesh: &funfern_core::TriMesh) -> Self {
        Self {
            mesh_revision: mesh.mesh_revision,
            geometry_revision: mesh.geometry_revision,
        }
    }
}

#[derive(Resource)]
pub struct Playground {
    pub(super) editor: TopologyEditor,
    pub(super) runtime: TopologyRuntime,
    /// The runtime's bookkeeping between the host and the device.
    pub(super) coordinator: Coordinator,
    pub(super) background_preparation: Option<BackgroundPreparationWorker>,
    pub(super) background_amr: Option<BackgroundAmrWorker>,
    /// What host tests set to decide when the app's own work lands.
    #[cfg(test)]
    pub(super) test_hooks: TestHooks,
    /// What the runtime decided, where something runs the protocol model
    /// beside it.
    pub(super) protocol_log: ProtocolLog,
    /// Where an end-to-end fixture holds the run.
    pub(super) e2e_steps: e2e::E2eSteps,
    pub(super) selection: TopologySelection,
    pub(super) inspector: Option<InspectorPanel>,
    /// The editing tools and the gestures that drive them.
    pub(super) tools: EditTools,
    /// Where the view looks.
    pub(super) camera: ViewCamera,
    /// The vector overlay's lattice, filters and scale.
    pub(super) vector_overlay: VectorOverlayView,
    /// How the field is painted.
    pub(super) field_display: FieldDisplay,
    /// The Materials panel's open material and what is staged or typed for
    /// it.
    pub(super) material_session: MaterialSession,
    /// The Materials panel's selected region or hole, and its name being typed.
    pub(super) region_panel: RegionPanel,
    /// Whether the formula reference is showing. It is a window rather than a
    /// menu so it stays readable while a formula is being typed.
    pub(super) formula_help_open: bool,
    /// The example gallery and the scene card.
    pub(super) gallery: Gallery,
    /// The guided tour, and where the controls it lights were drawn this
    /// frame.
    pub(super) guide: Guide,
    pub(super) spotlights: Spotlights,
    /// The slider produces a value per frame; the rebuild waits for release.
    pub(super) mesh_edge_dragging: bool,
    pub(super) wave_running: bool,
    pub(super) wave_step: bool,
    /// How the frames and the solver's steps are paced, and what was measured
    /// of them.
    pub(super) pacing: Pacing,
    /// The diagnostics log and the flags that light its marker.
    pub(super) event_log: EventLog,
    /// What the device said of itself at the last frame.
    pub(super) device_status: DeviceStatus,
    /// The handoff under way's timeline, and the last one's record.
    pub(super) handoff: HandoffTimeline,
    /// The device clock the app last read, as an offset from the accepted-step
    /// count and the step that clock ran at. `simulated_time` carries it on by
    /// the steps accepted since.
    pub(super) sim_time_offset: f64,
    pub(super) sim_time_step: f64,
    pub(super) completed_steps: u64,
    /// The pulse tool and the pulse it sends.
    pub(super) pulse: PulseTool,
    /// The pulse shape window, which a signal editor's "Shape" opens.
    pub(super) pulse_preview: PulsePreview,
    /// Each Switch material's accepted ramp from the latest snapshot:
    /// `(material, target blend, blend now)`.
    pub(super) switch_states: Vec<(MaterialId, f64, f64)>,
    /// What the probes recorded, and the device's recorders it came from.
    pub(super) probe_recorders: ProbeRecorders,
    /// The probes as the editor shows them: placement, selection, readouts.
    pub(super) probe_panel: ProbePanel,
    pub(super) logo_texture: Option<egui::TextureHandle>,
    pub(super) message: String,
    /// What the status line would lose, held in a window until closed.
    pub(super) notices: Vec<super::session::Notice>,
    /// Snapshots and video recordings of the viewport.
    pub(super) capture: Capture,
    /// The file dialogs, a load, the autosave and the address's link.
    pub(super) files: Files,
    pub(super) startup_done: bool,
    /// The run's energy, read from the full readbacks.
    pub(super) energy: EnergyReadout,
    pub(super) full_snapshot_requested: Instant,
    /// The material overlay's job, snapshot and error.
    pub(super) material_overlay: MaterialOverlayView,
    /// The error estimate, the new mesh and the flux cleanup, in flight or
    /// done.
    pub(super) adaptation: Adaptation,
    pub(super) ready: bool,
}

impl Default for Playground {
    fn default() -> Self {
        let document = crate::topology_examples::catalog()[0].document.clone();
        let editor = TopologyEditor::from_document(document.clone()).unwrap_or_default();
        Self {
            editor,
            runtime: TopologyRuntime::default(),
            coordinator: Coordinator::default(),
            background_preparation: BackgroundPreparationWorker::spawn(),
            background_amr: BackgroundAmrWorker::spawn(),
            #[cfg(test)]
            test_hooks: TestHooks::default(),
            protocol_log: ProtocolLog::default(),
            e2e_steps: e2e::E2eSteps::default(),
            selection: TopologySelection::None,
            inspector: Some(InspectorPanel::Edit),
            tools: EditTools::default(),
            camera: ViewCamera::default(),
            vector_overlay: VectorOverlayView::default(),
            field_display: FieldDisplay::default(),
            material_session: MaterialSession::default(),
            region_panel: RegionPanel::default(),
            formula_help_open: false,
            gallery: Gallery::default(),
            guide: Guide::default(),
            spotlights: Spotlights::default(),
            mesh_edge_dragging: false,
            wave_running: true,
            wave_step: false,
            pacing: Pacing::default(),
            event_log: EventLog::default(),
            device_status: DeviceStatus::default(),
            handoff: HandoffTimeline::default(),
            sim_time_offset: 0.0,
            sim_time_step: 0.0,
            completed_steps: 0,
            pulse: PulseTool::default(),
            pulse_preview: PulsePreview::default(),
            switch_states: Vec::new(),
            probe_recorders: ProbeRecorders::default(),
            probe_panel: ProbePanel::default(),
            logo_texture: None,
            message: String::new(),
            notices: vec![],
            capture: Capture::default(),
            files: Files::new(document),
            startup_done: false,
            energy: EnergyReadout::default(),
            full_snapshot_requested: Instant::now(),
            material_overlay: MaterialOverlayView::default(),
            adaptation: Adaptation::default(),
            ready: false,
        }
    }
}
