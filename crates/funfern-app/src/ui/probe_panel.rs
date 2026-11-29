//! The probes as the editor shows them: the placement tool, the selected
//! probe, the readout windows and their views, the name being typed, and
//! what the last compilation said of each probe.

use super::probe_view::ProbeViewState;
use super::*;
use crate::document::ProbeId;
use crate::topology_editor::TopologyProbeDefinition;
use crate::topology_runtime::TopologyToken;

pub(super) struct ProbePanel {
    /// The kind of probe the viewport places, while that tool is armed.
    pub(super) placement: Option<ProbePlacement>,
    pub(super) selected: Option<ProbeId>,
    /// The probes whose readout windows are open.
    pub(super) windows: BTreeSet<ProbeId>,
    pub(super) far_field_window: bool,
    pub(super) views: BTreeMap<ProbeId, ProbeViewState>,
    pub(super) far_field_view: ProbeViewState,
    /// How many seconds the time plots show.
    pub(super) history_seconds: f64,
    pub(super) name_edit: Option<(ProbeId, String)>,
    /// Whether `name_edit` was typed into since it was last taken from the
    /// document: only typing is committed when the field goes.
    pub(super) name_typed: bool,
    /// The probe whose name field this frame drew, so a frame that did not
    /// draw it - the tab switched or closed - commits the typing (UI-27 of
    /// the 2026-10-20 review).
    pub(super) name_drawn: Option<ProbeId>,
    /// Why a probe does not record, from the committed compilation.
    pub(super) status: BTreeMap<ProbeId, String>,
    /// A line probe's length and whether it closes on itself.
    pub(super) metrics: BTreeMap<ProbeId, (f64, bool)>,
    /// Where a subdomain probe's marker sits, from the compiled geometry.
    pub(super) anchors: BTreeMap<ProbeId, Point2>,
    /// The candidate and editor revision `status`, `metrics` and `anchors`
    /// were taken from.
    pub(super) metadata_token: Option<(Option<TopologyToken>, u64)>,
}

impl Default for ProbePanel {
    fn default() -> Self {
        Self {
            placement: None,
            selected: None,
            windows: BTreeSet::new(),
            far_field_window: false,
            views: BTreeMap::new(),
            far_field_view: ProbeViewState::new(crate::document::ProbeReadout::default()),
            history_seconds: 10.0,
            name_edit: None,
            name_typed: false,
            name_drawn: None,
            status: BTreeMap::new(),
            metrics: BTreeMap::new(),
            anchors: BTreeMap::new(),
            metadata_token: None,
        }
    }
}

impl ProbePanel {
    /// Forgets what is shown of probes not in `ids`.
    pub(super) fn retain(&mut self, ids: &BTreeSet<ProbeId>) {
        self.status.retain(|id, _| ids.contains(id));
        self.metrics.retain(|id, _| ids.contains(id));
        self.views.retain(|id, _| ids.contains(id));
        self.windows.retain(|id| ids.contains(id));
        self.anchors.retain(|id, _| ids.contains(id));
    }

    /// Colour rule shared by markers and labels: a probe that is not recording
    /// reads grey, one that failed to compile reads red. Off first: a disabled
    /// probe carries a "Recording is off" status too, and read as red behind
    /// it (UI-30 of the 2026-10-20 review).
    pub(super) fn color(&self, probe: &TopologyProbeDefinition) -> Color32 {
        if !probe.enabled {
            Color32::from_rgb(112, 130, 143)
        } else if self.status.contains_key(&probe.id) {
            RED
        } else {
            Color32::from_rgb(probe.color[0], probe.color[1], probe.color[2])
        }
    }
}
