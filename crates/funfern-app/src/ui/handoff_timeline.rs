//! A handoff's timeline: when it was asked for, prepared, packed and
//! uploaded, and the record of the last one, which the diagnostics show.

use super::*;
use crate::topology_runtime::PreparedTopology;
use bevy::platform::time::Instant;

#[derive(Default)]
pub(super) struct HandoffTimeline {
    pub(super) requested: Option<Instant>,
    pub(super) ready: Option<Instant>,
    pub(super) packed: Option<Instant>,
    pub(super) upload: Option<Instant>,
    pub(super) last: Option<HandoffRecord>,
}

impl HandoffTimeline {
    pub(super) fn begin(&mut self) {
        self.requested = Some(Instant::now());
        self.ready = None;
        self.packed = None;
        self.upload = None;
    }

    pub(super) fn clear(&mut self) {
        self.requested = None;
        self.ready = None;
        self.packed = None;
        self.upload = None;
    }

    /// Records the handoff that just landed, `active`, from the stamps, and
    /// clears them for the next.
    pub(super) fn record(&mut self, active: &PreparedTopology) {
        let now = Instant::now();
        let millis = |from: Option<Instant>, to: Instant| {
            from.map_or(0.0, |from| (to - from).as_secs_f64() * 1000.0)
        };
        let ready = self.ready.unwrap_or(now);
        let packed = self.packed.unwrap_or(ready);
        let upload = self.upload.unwrap_or(packed);
        self.last = Some(HandoffRecord {
            prepare_ms: millis(self.requested, ready),
            pack_ms: millis(Some(ready), packed),
            drain_ms: millis(Some(packed), upload),
            upload_ms: millis(Some(upload), now),
            timing: active.timing,
            action: active.mesh_action,
            operator_reused: active.operator_reused,
            adapted: active.adapted,
            transferred: active.exact_transfer_nodes.is_some(),
            exact_nodes: active.exact_transfer_nodes.unwrap_or(0),
            fresh: active.fresh,
            degrees_of_freedom: active.operator.degrees_of_freedom(),
            triangles: active.mesh.triangles.len(),
            carve: active.carve,
            repair_fallback: active.repair_fallback.clone(),
        });
        self.clear();
    }
}
