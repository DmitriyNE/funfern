//! The Materials panel's region side: the selected region or hole, the
//! roster's filter, and the region name being typed.

use super::*;

pub(super) struct RegionPanel {
    pub(super) selected: RegionId,
    /// Whether the roster leaves the holes out.
    pub(super) hide_holes: bool,
    /// Index into `face_assignments` of the selected face; kept on the
    /// selected region's face, and on a hole while one is selected.
    pub(super) face: usize,
    /// Whether the selection is a hole, which has no region: the face at
    /// `face`, outlined, with no region detail below the roster.
    pub(super) hole_selected: bool,
    /// The selected region's name while its field is being typed in.
    pub(super) name_edit: Option<(RegionId, String)>,
    /// Whether `name_edit` was typed into since it was last taken from the
    /// document: only typing is committed when the field goes.
    pub(super) name_typed: bool,
    /// The region whose name field this frame drew, so a frame that did not
    /// draw it commits the typing, as the probe panel's `name_drawn` does.
    pub(super) name_drawn: Option<RegionId>,
}

impl Default for RegionPanel {
    fn default() -> Self {
        Self {
            selected: BACKGROUND_REGION,
            hide_holes: false,
            face: 0,
            hole_selected: false,
            name_edit: None,
            name_typed: false,
            name_drawn: None,
        }
    }
}
