//! The editing tools and the gestures that drive them: the Draw palette and
//! a drawing under way, a drag, the gizmo's pivot, a merge waiting on its
//! answer, the transform fields, and what the pointer, touch and keyboard
//! did last.

use super::*;
use crate::topology_viewport::TopologySpanTarget;

pub(super) struct EditTools {
    pub(super) draw_open: bool,
    /// Whether placing and dragging land on the grid as Shift makes them,
    /// Shift then inverting it: the way to snap without a keyboard.
    pub(super) snap_to_grid: bool,
    pub(super) closed_purpose: ClosedPurpose,
    pub(super) open_purpose: OpenPurpose,
    /// The material a new separator gets.
    pub(super) new_separator_material: MaterialId,
    pub(super) draw: Option<DrawGesture>,
    /// The latest viewport click finished a drawing, so the second click of
    /// a double click on it belongs to the drawing rather than to whatever
    /// the drawing was made onto.
    pub(super) click_finished_draw: bool,
    pub(super) drag: Option<DragGesture>,
    pub(super) gizmo_pivot: Option<(BTreeSet<TopologySpanTarget>, Point2)>,
    pub(super) pending_merge: Option<PendingMerge>,
    /// What the inspector's transform fields hold, and the side of a curve
    /// its trace is read on.
    pub(super) transform_translation: Point2,
    pub(super) transform_rotation_degrees: f64,
    pub(super) transform_scale: f64,
    pub(super) selected_side: CurveTraceSide,
    pub(super) touch_navigation: bool,
    pub(super) touch_active: bool,
    pub(super) suppress_touch_click: bool,
    /// Whether a widget held keyboard focus when the previous frame ended. egui
    /// clears focus on Escape before any app code runs, so the live predicate is
    /// already false on the one frame where it matters.
    pub(super) keyboard_focus_previous: bool,
}

impl Default for EditTools {
    fn default() -> Self {
        Self {
            draw_open: false,
            snap_to_grid: false,
            closed_purpose: ClosedPurpose::Subdomain,
            open_purpose: OpenPurpose::Baffle,
            new_separator_material: DEFAULT_MATERIAL,
            draw: None,
            click_finished_draw: false,
            drag: None,
            gizmo_pivot: None,
            pending_merge: None,
            transform_translation: Point2::default(),
            transform_rotation_degrees: 0.0,
            transform_scale: 1.0,
            selected_side: CurveTraceSide::Left,
            touch_navigation: false,
            touch_active: false,
            suppress_touch_click: false,
            keyboard_focus_previous: false,
        }
    }
}

impl EditTools {
    /// Takes the latest point back out of the drawing: Backspace, or Undo
    /// point in the Draw palette.
    pub(super) fn undo_draw_point(&mut self) {
        if let Some(draw) = &mut self.draw {
            draw.points.pop();
            draw.attachments.pop();
        }
    }

    /// Opens or closes the Draw palette. It holds the drawing's own controls,
    /// so closing it gives the drawing up rather than leave one going that
    /// only a keyboard could finish or cancel.
    pub(super) fn set_draw_open(&mut self, open: bool) {
        if !open {
            self.draw = None;
        }
        self.draw_open = open;
    }

    /// Whether what is placed or dragged now lands on the grid: the Snap
    /// setting, inverted while Shift is held.
    pub(super) fn snapping(&self, shift: bool) -> bool {
        self.snap_to_grid != shift
    }

    /// The Snap setting, shown in View and in the Draw palette.
    pub(super) fn snap_checkbox(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.snap_to_grid, "Snap to grid")
            .on_hover_text(
                "Place and drag on the grid, rotate in 15° steps and scale in tenths, as \
             holding Shift does. Shift inverts it.",
            );
    }

    pub(super) fn hit_tolerance(&self, mouse: f32) -> f32 {
        if self.touch_active {
            mouse.max(18.0)
        } else {
            mouse
        }
    }
}
