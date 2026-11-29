//! The material overlay as the view keeps it: the job sampling it, the last
//! snapshot it drew, and why the last one failed.

use crate::material_overlay::{MaterialOverlayJob, MaterialOverlaySnapshot};

#[derive(Default)]
pub(super) struct MaterialOverlayView {
    pub(super) job: Option<MaterialOverlayJob>,
    pub(super) snapshot: Option<MaterialOverlaySnapshot>,
    pub(super) error: Option<String>,
}
