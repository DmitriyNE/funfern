//! The field as the view paints it: its scale, the surface it is painted on,
//! and the material runtime the paint reads it through.

use super::*;
use crate::field_paint::FieldPaintTopology;

#[derive(Default)]
pub(super) struct FieldDisplay {
    pub(super) exposure: AutoExposure,
    /// Whether `exposure` measures the integrated field `r` rather than the
    /// field.
    pub(super) integrated: bool,
    /// Static field-surface geometry. Egui's ordinary mesh path recopies every
    /// index every frame; the paint callback keeps this topology on the GPU.
    pub(super) paint_topology: Option<Arc<FieldPaintTopology>>,
    /// Reused by the field's quantile so a frame's sample costs no allocation.
    pub(super) scratch: Vec<f64>,
    /// The last material runtime a snapshot and the clock agreed on, which
    /// the display reads through where they do not: after a generation
    /// change and across a rebase the device runs the runtime it carried,
    /// not the authored one (UI-3 of the 2026-10-20 review). A Reset starts
    /// from the authored one again.
    pub(super) material_runtime: Option<CanonicalMaterialRuntimeState>,
    /// A Reset installed this generation: the exposures restart when its
    /// first picture is on display, not while the outgoing field still is.
    pub(super) restart_at_generation: Option<u64>,
    /// This frame's painted field fell back to the linear `Q/M`, for the log
    /// (UI-19 of the 2026-10-20 review).
    pub(super) fell_back: bool,
}

impl FieldDisplay {
    /// The integrated field `r` is another quantity than the field, in other
    /// units, so switching between them starts the field's scale again rather
    /// than measuring one against the other's loudest level. Keyed on what the
    /// view asks for, not on which copy arrived this frame: a handoff can leave
    /// a frame without `r`, and that must not cost the scale its history.
    pub(super) fn follow_quantity(&mut self, integrated: bool) {
        if integrated != self.integrated {
            self.exposure.clear();
            self.integrated = integrated;
        }
    }
}
