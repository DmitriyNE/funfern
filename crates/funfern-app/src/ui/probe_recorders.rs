//! What the probes recorded: each probe's trace, the readbacks it was taken
//! from, and the device's recorders those came from.

use super::probe_view::{AreaTrace, CurveTrace, FarFieldTrace, ProbeTrace};
use super::*;
use crate::document::ProbeId;

/// How far past a handoff's snapshot a record may stand and still be of it:
/// over the 3e-5 s an f32 stamp's fine part resolves, under the 2e-3 s
/// between the fastest recorder's samples.
const HANDOFF_CUT_SLACK: f64 = 1.0e-4;

pub(super) struct ProbeRecorders {
    pub(super) point_traces: BTreeMap<ProbeId, ProbeTrace>,
    pub(super) curve_traces: BTreeMap<ProbeId, CurveTrace>,
    pub(super) area_traces: BTreeMap<ProbeId, AreaTrace>,
    pub(super) far_field: FarFieldTrace,
    /// Each line probe's arclength by the line recorder's revision, the
    /// current and the one before: what each frame is integrated over.
    pub(super) curve_lengths: Vec<(u64, BTreeMap<u64, f64>)>,
    /// The readback each kind was last taken from.
    pub(super) point_readback: u64,
    pub(super) curve_readback: u64,
    pub(super) area_readback: u64,
    pub(super) far_field_readback: u64,
    pub(super) upload: Option<ProbeUpload>,
    /// The upload before it, kept because the readback it issued is still in
    /// flight when the next one is made, and the samples in it are the last of
    /// the old mesh rather than anything the new one will record again.
    pub(super) previous_upload: Option<ProbeUpload>,
    /// The clock started over since the last upload, so the next one starts
    /// the device's rings again rather than taking them over.
    pub(super) clock_restarted: bool,
    /// Skin whose physical labels and observable meanings own the current
    /// traces. A skin change starts a new history segment rather than joining
    /// differently named fields into one plot.
    pub(super) history_physics: Option<PhysicsModel>,
    /// Simulated time the far-field ring started recording from, or `None`
    /// when no recorder is running.
    pub(super) far_field_from: Option<f64>,
    /// Why the far-field recorder refused the active contour, if it did.
    pub(super) far_field_refused: Option<String>,
    /// The source generation of the last handoff and its snapshot's time:
    /// that generation's readbacks bring nothing past it.
    pub(super) handoff_cut: Option<(u64, f64)>,
}

impl Default for ProbeRecorders {
    fn default() -> Self {
        Self {
            point_traces: BTreeMap::new(),
            curve_traces: BTreeMap::new(),
            area_traces: BTreeMap::new(),
            far_field: FarFieldTrace::default(),
            curve_lengths: Vec::new(),
            point_readback: 0,
            curve_readback: 0,
            area_readback: 0,
            far_field_readback: 0,
            upload: None,
            previous_upload: None,
            clock_restarted: true,
            history_physics: None,
            far_field_from: None,
            far_field_refused: None,
            handoff_cut: None,
        }
    }
}

impl ProbeRecorders {
    /// Forgets the traces of probes not in `ids`.
    pub(super) fn retain(&mut self, ids: &BTreeSet<ProbeId>) {
        self.point_traces.retain(|id, _| ids.contains(id));
        self.curve_traces.retain(|id, _| ids.contains(id));
        self.area_traces.retain(|id, _| ids.contains(id));
    }

    /// A handoff from the source generation `source` published, its snapshot
    /// taken at `time`. The source stepped on while the handoff waited for
    /// admission, and what its recorders took past the snapshot is of the
    /// trajectory the target discards: ingested, the target's own samples of
    /// the same times were refused as not newer, and the traces showed the
    /// discarded physics and then a jump (PR-5 of the 2026-10-20 review).
    /// Each trace goes back to the snapshot, and the source's readbacks still
    /// on their way bring nothing past it; the target restarts there and
    /// records those times again, its kept rings' frames past the snapshot
    /// marked unrecorded on the device (`mark_handed_over_ring_frames`).
    pub(super) fn take_back_to(&mut self, source: u64, time: f64) {
        let cut = time + HANDOFF_CUT_SLACK;
        let back = |last_time: &mut f64, newest: Option<f64>| {
            if *last_time > cut {
                *last_time = newest.unwrap_or(cut).min(cut);
            }
        };
        for trace in self.point_traces.values_mut() {
            trace.samples.retain(|sample| sample.time <= cut);
            back(
                &mut trace.last_time,
                trace.samples.back().map(|sample| sample.time),
            );
        }
        for trace in self.curve_traces.values_mut() {
            trace.records.retain(|record| record.time <= cut);
            back(
                &mut trace.last_time,
                trace.records.back().map(|record| record.time),
            );
        }
        for trace in self.area_traces.values_mut() {
            trace.records.retain(|record| record.time <= cut);
            back(
                &mut trace.last_time,
                trace.records.back().map(|record| record.time),
            );
        }
        let far = &mut self.far_field;
        far.records.retain(|record| record.time <= cut);
        back(
            &mut far.last_time,
            far.records.back().map(|record| record.time),
        );
        self.handoff_cut = Some((source, cut));
    }

    /// The latest time a readback of `generation` may bring, past which its
    /// records are a handed-over source's discarded trajectory.
    fn readback_cut(&self, generation: u64) -> f64 {
        self.handoff_cut
            .filter(|(source, _)| *source == generation)
            .map_or(f64::INFINITY, |(_, cut)| cut)
    }

    /// A readback carries the generation and the revision it was recorded
    /// against. Anything else is a ring the app no longer owns — the tail of the
    /// run before a reset, or of the probe set before an edit — and its times
    /// belong to a clock the traces have left behind.
    pub(super) fn readback_is_current(
        &self,
        generation: u64,
        revision: u64,
        recorded: impl Fn(&ProbeUpload) -> u64,
    ) -> bool {
        [&self.upload, &self.previous_upload]
            .into_iter()
            .flatten()
            .any(|upload| upload.generation == generation && recorded(upload) == revision)
    }

    /// Every recorder stamps its samples with the solver's own clock, which the
    /// transfer carries into the buffers that replace it. That clock is already
    /// the app's, and adding `sim_time_offset` to it counted the run so far a
    /// second time — a jump the width of the previous mesh's whole lifetime at
    /// every handoff, which is what put the holes in these traces.
    pub(super) fn ingest_points(&mut self, display: &ProbeDisplay) {
        if display.readbacks == self.point_readback
            || !self.readback_is_current(display.generation, display.revision, |upload| {
                upload.revision
            })
        {
            return;
        }
        self.point_readback = display.readbacks;
        let cut = self.readback_cut(display.generation);
        for record in display.records.iter().filter(|record| record.time <= cut) {
            let trace = self
                .point_traces
                .entry(ProbeId(record.probe_id))
                .or_default();
            let record = *record;
            if record.time > trace.last_time {
                trace.last_time = record.time;
                trace.samples.push_back(record);
                while trace.samples.len() > 4096 {
                    trace.samples.pop_front();
                }
            }
        }
    }

    pub(super) fn ingest_spatial(
        &mut self,
        curves: &CurveProbeDisplay,
        areas: &AreaProbeDisplay,
        far: &FarFieldDisplay,
    ) {
        if curves.readbacks != self.curve_readback
            && self.readback_is_current(curves.generation, curves.revision, |upload| {
                upload.curve_revision
            })
        {
            self.curve_readback = curves.readbacks;
            let lengths = self
                .curve_lengths
                .iter()
                .find(|(revision, _)| *revision == curves.revision)
                .map(|(_, lengths)| lengths.clone())
                .unwrap_or_default();
            let cut = self.readback_cut(curves.generation);
            for record in curves.records.iter().filter(|record| record.time <= cut) {
                let trace = self
                    .curve_traces
                    .entry(ProbeId(record.probe_id))
                    .or_default();
                let mut record = record.clone();
                record.length = lengths.get(&record.probe_id).copied().unwrap_or(f64::NAN);
                if record.time > trace.last_time {
                    trace.last_time = record.time;
                    trace.records.push_back(record);
                    while trace.records.len() > CURVE_TRACE_FRAMES {
                        trace.records.pop_front();
                    }
                }
            }
        }
        if areas.readbacks != self.area_readback
            && self.readback_is_current(areas.generation, areas.revision, |upload| {
                upload.area_revision
            })
        {
            self.area_readback = areas.readbacks;
            let cut = self.readback_cut(areas.generation);
            for record in areas.records.iter().filter(|record| record.time <= cut) {
                let trace = self
                    .area_traces
                    .entry(ProbeId(record.probe_id))
                    .or_default();
                let record = *record;
                if record.time > trace.last_time {
                    trace.last_time = record.time;
                    trace.records.push_back(record);
                    while trace.records.len() > 4096 {
                        trace.records.pop_front();
                    }
                }
            }
        }
        if far.readbacks != self.far_field_readback
            && self.readback_is_current(far.generation, far.revision, |upload| {
                upload.far_field_revision
            })
        {
            self.far_field_readback = far.readbacks;
            let cut = self.readback_cut(far.generation);
            for record in far.records.iter().filter(|record| record.time <= cut) {
                // Stamped on the app's clock by the recorder, which has to hold
                // one across the mesh swaps its ring survives.
                let record = record.clone();
                if record.time > self.far_field.last_time {
                    self.far_field.last_time = record.time;
                    self.far_field.records.push_back(record);
                    while self.far_field.records.len() > 512 {
                        self.far_field.records.pop_front();
                    }
                }
            }
        }
    }
}
