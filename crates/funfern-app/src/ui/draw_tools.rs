//! The drawing tools: placing points, finishing a curve, creating it in the
//! topology, and deleting a selection back out of it.

use crate::topology_editor::{
    ClosedCurvePurpose, OpenCurvePurpose, TopologyRemoval, TopologyRemovalTarget,
};
use crate::topology_viewport::{
    ScreenPoint, TopologyHandle, TopologySelection, TopologySpanTarget,
};
use bevy::prelude::*;
use bevy_egui::egui::Rect;
use funfern_core::*;
use std::collections::BTreeSet;

use super::*;

impl DrawGesture {
    /// Why Finish refused the points as they are, if it did.
    pub(super) fn refusal(&self) -> Option<&str> {
        self.refused
            .as_ref()
            .filter(|(points, _)| *points == self.points)
            .map(|(_, reason)| reason.as_str())
    }
    /// The curve the points placed so far make: what Finish commits and what
    /// the overlay previews, built once so that what is drawn is what is
    /// committed.
    pub(super) fn curve(&self) -> Result<CurveSpline, String> {
        let points = &self.points;
        if !self.tool.finishes_with(points.len()) {
            return Err("Add enough points to finish this curve".into());
        }
        match self.tool {
            DrawTool::Rectangle => {
                let [a, b] = [points[0], points[1]];
                PeriodicCubicSpline::polygon(vec![
                    Point2::new(a.x, a.y),
                    Point2::new(b.x, a.y),
                    Point2::new(b.x, b.y),
                    Point2::new(a.x, b.y),
                ])
                .map(CurveSpline::Closed)
            }
            DrawTool::Polygon => {
                PeriodicCubicSpline::polygon(points.clone()).map(CurveSpline::Closed)
            }
            DrawTool::ClosedSpline => {
                PeriodicCubicSpline::uniform(points.clone()).map(CurveSpline::Closed)
            }
            DrawTool::Polyline => OpenCubicSpline::polyline(points.clone()).map(CurveSpline::Open),
            DrawTool::OpenSpline if points.len() == 2 => {
                OpenCubicSpline::polyline(points.clone()).map(CurveSpline::Open)
            }
            // Three points are one arc through the two ends, drawn toward the
            // middle one as the spline draws toward every inner control: the
            // quadratic they define, raised exactly to the cubic a curve is.
            DrawTool::OpenSpline if points.len() == 3 => {
                let [start, middle, end] = [points[0], points[1], points[2]];
                OpenCubicSpline::uniform(vec![
                    start,
                    start.lerp(middle, 2.0 / 3.0),
                    end.lerp(middle, 2.0 / 3.0),
                    end,
                ])
                .map(CurveSpline::Open)
            }
            DrawTool::OpenSpline => OpenCubicSpline::uniform(points.clone()).map(CurveSpline::Open),
            DrawTool::Circle => {
                let [center, rim] = [points[0], points[1]];
                let radius = (rim - center).norm();
                if radius <= 0.0 {
                    return Err("Place the second point away from the centre".into());
                }
                Ok(CurveSpline::Closed(PeriodicCubicSpline::rounded(
                    center, radius,
                )))
            }
        }
        .map_err(|error| error.to_string())
    }
}

/// What the Delete key would remove of the selection, for a button that
/// does the same.
pub(super) struct DeletionOffer {
    /// The button's name.
    pub(super) label: &'static str,
    /// What it removes, said on hover.
    pub(super) hover: &'static str,
    /// Why the deletion would be refused, when it would.
    pub(super) refusal: Option<String>,
}

/// A deletion of curve spans, `whole` of the curves in full: its button's
/// name and what it does.
pub(super) fn span_deletion(whole: usize) -> (&'static str, &'static str) {
    match whole {
        0 => (
            "Delete spans",
            "Delete the selected spans and leave the rest as baffles",
        ),
        1 => ("Delete curve", "Delete the selected curve"),
        _ => ("Delete curves", "Delete the selected curves"),
    }
}

/// The smallest circle a second click makes, on screen: one nearer the
/// centre is taken as a slip rather than a circle.
const CIRCLE_MIN_PIXELS: f64 = 4.0;

impl Playground {
    /// The way from a circle's centre to a click, along which its rim point
    /// is kept; a click on the centre itself, a snapped radius's, goes right.
    pub(super) fn circle_direction(center: Point2, clicked: Point2) -> Point2 {
        let offset = clicked - center;
        let length = offset.norm();
        if length > 0.0 {
            offset * (1.0 / length)
        } else {
            Point2::new(1.0, 0.0)
        }
    }

    pub(super) fn draw_click(
        &mut self,
        mut point: Point2,
        screen: ScreenPoint,
        r: Rect,
        snap_to_grid: bool,
    ) {
        let hit = self.draw_attachment_hit(screen, r);
        let Some(mut gesture) = self.tools.draw.take() else {
            return;
        };
        let clicked = point;
        let open = matches!(gesture.tool, DrawTool::Polyline | DrawTool::OpenSpline);
        let mut attachment = None;
        // An attachment is a snap of its own and outranks the grid: the point
        // being welded to is where the curve has to land.
        if open && let Some(hit) = hit {
            point = hit.point;
            attachment = Some(hit.attachment);
        } else if snap_to_grid {
            point = Self::snap_point(point, self.camera.snap_step());
        }
        // A circle's second click sets its radius: the distance from the
        // centre, in whole grid steps when snapping, as a disk probe's, so the
        // point kept is on the circle along the click's direction.
        if gesture.tool == DrawTool::Circle
            && let Some(&center) = gesture.points.first()
        {
            let radius =
                Self::placed_disk_radius(center, clicked, snap_to_grid, self.camera.snap_step());
            if radius * self.camera.scale < CIRCLE_MIN_PIXELS {
                self.notify("Click away from the centre to set the radius");
                self.tools.draw = Some(gesture);
                return;
            }
            point = center + Self::circle_direction(center, clicked) * radius;
        }
        if gesture
            .points
            .first()
            .is_some_and(|first| (point - *first).norm() < 8.0 / self.camera.scale)
            && gesture.points.len() >= 3
            && !open
        {
            self.tools.draw = Some(gesture);
            self.finish_draw();
            return;
        }
        gesture.points.push(point);
        gesture.attachments.push(attachment);
        // An open curve attaches only at its ends, so an attachment after the
        // first point is where it ends. Kept as an inner point it was drawn
        // through as if it were free, and the curve crossed what it touched.
        let ends_here = attachment.is_some() && gesture.points.len() > 1;
        let finish = matches!(gesture.tool, DrawTool::Rectangle | DrawTool::Circle)
            && gesture.points.len() == 2;
        self.tools.draw = Some(gesture);
        if finish || ends_here {
            self.finish_draw();
            // Refused: the click that finished comes back off, the attachment
            // so the curve can still be taken elsewhere, a two-click shape's
            // second so the next click tries again rather than add a point
            // to a shape that finishes only at two; the reason stays in the
            // status.
            if let Some(gesture) = &mut self.tools.draw {
                gesture.points.pop();
                gesture.attachments.pop();
            }
        }
    }
    pub(super) fn finish_draw(&mut self) {
        let Some(gesture) = self.tools.draw.take() else {
            return;
        };
        let result = gesture.curve().and_then(|spline| match spline {
            CurveSpline::Closed(spline) => self.create_closed(spline),
            CurveSpline::Open(spline) => self.create_open(spline, &gesture),
        });
        match result {
            Ok(curve) => {
                self.select_curve(curve);
                self.notify("Curve added");
                self.camera.invalidate_samples();
            }
            Err(error) => {
                self.message = error.clone();
                self.tools.draw = Some(DrawGesture {
                    refused: Some((gesture.points.clone(), error)),
                    ..gesture
                });
            }
        }
    }
    pub(super) fn create_closed(&mut self, spline: PeriodicCubicSpline) -> Result<CurveId, String> {
        let purpose = match self.tools.closed_purpose {
            ClosedPurpose::Subdomain => ClosedCurvePurpose::Subdomain {
                material: self.resolved_material_selection(),
            },
            ClosedPurpose::Hole => ClosedCurvePurpose::Hole,
        };
        self.editor.create_closed_curve(spline, purpose)
    }
    pub(super) fn create_open(
        &mut self,
        spline: OpenCubicSpline,
        gesture: &DrawGesture,
    ) -> Result<CurveId, String> {
        let purpose = match self.tools.open_purpose {
            OpenPurpose::Separator => OpenCurvePurpose::SubdomainSeparator {
                material: self.tools.new_separator_material,
            },
            OpenPurpose::Baffle => OpenCurvePurpose::BoundaryBaffle,
        };
        let start = gesture.attachments.first().copied().flatten();
        let end = gesture.attachments.last().copied().flatten();
        self.editor
            .create_open_curve(spline, purpose, start, end)
            .map(|edit| edit.curve)
    }
    /// Selects every span of a curve, and nothing else: a probe left
    /// selected outranked the curve for Delete.
    pub(super) fn select_curve(&mut self, id: CurveId) {
        if let Some(curve) = self
            .editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == id)
        {
            self.probe_panel.selected = None;
            self.selection = TopologySelection::Spans(
                curve
                    .spans
                    .iter()
                    .map(|span| TopologySpanTarget::Curve(span.id))
                    .collect(),
            );
        }
    }
    /// What of the selection [`Self::delete_selection`] would remove: a
    /// probe, a control or curve spans. The outer boundary and a junction
    /// are not deleted, and nothing is while a gesture is under way.
    pub(super) fn deletion_offer(&self) -> Option<DeletionOffer> {
        if self.interaction_in_progress() {
            return None;
        }
        if self.probe_panel.selected.is_some() {
            return Some(DeletionOffer {
                label: "Delete probe",
                hover: "Delete the selected probe",
                refusal: None,
            });
        }
        match &self.selection {
            TopologySelection::Handle(TopologyHandle::Control { curve, control }) => {
                Some(DeletionOffer {
                    label: "Delete control",
                    hover: "Delete the selected control",
                    refusal: self.editor.control_removal_error(*curve, *control),
                })
            }
            TopologySelection::Spans(targets) => {
                let spans = targets
                    .iter()
                    .filter_map(|target| match target {
                        TopologySpanTarget::Curve(span) => Some(*span),
                        TopologySpanTarget::Outer(_) => None,
                    })
                    .collect::<BTreeSet<_>>();
                if spans.is_empty() {
                    return None;
                }
                let (label, hover) = span_deletion(self.selected_complete_curves(&spans).len());
                Some(DeletionOffer {
                    label,
                    hover,
                    refusal: None,
                })
            }
            _ => None,
        }
    }
    pub(super) fn delete_selection(&mut self) {
        // Nothing is deleted while a gesture is under way, as `deletion_offer`
        // already says: Delete during a control drag removed the control and
        // the drag went on moving its neighbour (UI-25 of the 2026-10-20
        // review).
        if self.interaction_in_progress() {
            return;
        }
        if let Some(probe) = self.probe_panel.selected {
            match self.editor.delete_probe(probe) {
                Ok(()) => {
                    self.probe_panel.selected = None;
                    self.probe_panel.windows.remove(&probe);
                }
                Err(error) => self.message = error,
            }
            return;
        }
        if let TopologySelection::Handle(TopologyHandle::Control { curve, control }) =
            &self.selection
        {
            let (curve, control) = (*curve, *control);
            match self.editor.remove_control(curve, control) {
                Ok(()) => {
                    self.selection = TopologySelection::None;
                    self.camera.invalidate_samples();
                }
                Err(error) => self.message = error,
            }
            return;
        }
        let TopologySelection::Spans(targets) = &self.selection else {
            return;
        };
        let spans = targets
            .iter()
            .filter_map(|target| match target {
                TopologySpanTarget::Curve(span) => Some(*span),
                TopologySpanTarget::Outer(_) => None,
            })
            .collect::<BTreeSet<_>>();
        if spans.is_empty() {
            return;
        }
        // The whole selection is one removal, planned once. Which subdomains a
        // deletion merges is a property of all of it together, so asking curve
        // by curve asked the wrong question, closed the history entry to ask it,
        // and left everything after the first question undeleted.
        let target = match self.editor.removal_target(&spans) {
            Ok(target) => target,
            Err(error) => {
                self.message = error;
                return;
            }
        };
        let choices = match self.editor.removal_choices(&target) {
            Ok(choices) => choices,
            Err(error) => {
                self.message = error;
                return;
            }
        };
        // Merging two assigned subdomains needs an explicit survivor, so hand
        // the choice to the scene instead of failing the gesture.
        if choices.len() > 1 {
            self.tools.pending_merge = Some(PendingMerge {
                action: MergeAction::Delete(spans),
                choices,
            });
            return;
        }
        match self.editor.remove(&target, choices.first().copied()) {
            Ok(removal) => {
                self.selection = TopologySelection::None;
                self.material_session.reload();
                self.camera.invalidate_samples();
                self.report_removal(&target, &removal);
            }
            Err(error) => self.message = error,
        }
    }
    /// Says what the deletion did beyond the selection: a curve fused or a
    /// probe dropped is not something to discover later.
    pub(super) fn report_removal(
        &mut self,
        target: &TopologyRemovalTarget,
        removal: &TopologyRemoval,
    ) {
        let curves = target.whole_curves();
        let pieces = removal.pieces.len();
        let lead = match (curves, pieces) {
            (0 | 1, 0) => "Curve deleted".to_owned(),
            (0, 1) => "Deleted spans; the rest stays as an open curve".to_owned(),
            (0, pieces) => format!("Deleted spans; the rest is {pieces} open curves"),
            (curves, 0) => format!("{curves} curves deleted"),
            (curves, pieces) => format!(
                "{curves} curve{} deleted and one cut, leaving {pieces} open curve{}",
                if curves == 1 { "" } else { "s" },
                if pieces == 1 { "" } else { "s" },
            ),
        };
        let TopologyRemoval {
            joined,
            removed_probes,
            removed_regions,
            ..
        } = removal;
        let mut parts = vec![lead];
        let closed = joined
            .iter()
            .filter(|record| record.survivor == record.absorbed)
            .count();
        let fused = joined.len() - closed;
        if fused > 0 {
            parts.push(format!(
                "{} pair{} of loose ends welded into one curve",
                fused,
                if fused == 1 { "" } else { "s" }
            ));
        }
        if closed > 0 {
            parts.push(format!(
                "{} curve{} closed into a loop",
                closed,
                if closed == 1 { "" } else { "s" }
            ));
        }
        if !removed_probes.is_empty() {
            parts.push(format!("{} probe(s) removed", removed_probes.len()));
        }
        if !removed_regions.is_empty() {
            parts.push(format!("{} subdomain(s) merged", removed_regions.len()));
        }
        self.notify(parts.join(" · "));
    }
    /// Stable region owning the committed face under a world point.
    pub(super) fn region_at(&self, point: Point2) -> Option<RegionId> {
        let active = self.runtime.active()?;
        let face = active.bundle.snapshot.face_at(point)?;
        active
            .bundle
            .plan
            .domains
            .iter()
            .find(|domain| domain.face == face)
            .map(|domain| domain.region)
    }
    pub(super) fn place_pulse(&mut self, point: Point2) {
        let Some(active) = self.runtime.active() else {
            // Said, as the other refusal is: dropped without a word while a
            // new scene prepared (UI-26 of the 2026-10-20 review).
            self.message = "No simulation is running yet to pulse".into();
            return;
        };
        let region = active.bundle.snapshot.face_at(point).and_then(|face| {
            active
                .bundle
                .plan
                .domains
                .iter()
                .find(|domain| domain.face == face)
                .map(|domain| domain.region)
        });
        let Some(region) = region else {
            self.message = "Pulse must be inside an active subdomain".into();
            return;
        };
        self.coordinator.queue_pulse(point, region);
        self.message = format!("Pulse queued in region {}", region.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::{TopologyAcceptance, TopologyEditor};

    /// A selection made in one document is not a material of the next. An
    /// undo past the material's creation leaves the Materials panel pointing
    /// at nothing, and the subdomain drawn next was refused with no control in
    /// Draw to pick another. It now falls back to the default material, and a
    /// selection that does exist is kept.
    #[test]
    fn a_subdomain_drawn_after_its_material_vanished_takes_the_default() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            tools: EditTools {
                closed_purpose: ClosedPurpose::Subdomain,
                ..EditTools::default()
            },
            ..Playground::default()
        };
        let added = state.editor.add_material().unwrap();
        state.material_session.selection = added;
        assert!(state.editor.undo(), "the material's creation is undone");
        assert!(state.editor.document.model.draft.material(added).is_none());

        state
            .create_closed(PeriodicCubicSpline::rounded(Point2::new(0.5, 0.5), 0.1))
            .expect("the subdomain is drawn with a material that exists");
        let draft = &state.editor.document.model.draft;
        let materials = draft
            .regions
            .iter()
            .map(|region| region.material)
            .collect::<Vec<_>>();
        assert!(
            materials
                .iter()
                .all(|material| draft.material(*material).is_some())
        );
        assert_eq!(state.material_session.selection, DEFAULT_MATERIAL);

        let kept = state.editor.add_material().unwrap();
        state.material_session.selection = kept;
        state
            .create_closed(PeriodicCubicSpline::rounded(Point2::new(-0.5, -0.5), 0.1))
            .unwrap();
        assert_eq!(state.material_session.selection, kept);
        assert!(
            state
                .editor
                .document
                .model
                .draft
                .regions
                .iter()
                .any(|region| region.material == kept)
        );
    }

    /// Two subdomains selected and deleted in one gesture. Asking curve by
    /// curve asked about the first one only, closed the history entry to ask,
    /// and then returned - so the rest of the selection was never deleted and
    /// nothing said so. One question over the whole deletion, one entry.
    /// UI-25 of the 2026-10-20 review: Delete during a control drag removed
    /// the control under the pointer, and the drag went on moving its
    /// neighbour. `deletion_offer` already refuses while a gesture is under
    /// way; `delete_selection`, which the Delete key and the inspector's
    /// button call, does the same now.
    #[test]
    fn delete_during_a_drag_removes_nothing() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            ..Playground::default()
        };
        let curve = state
            .editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.5, 0.0),
                    Point2::new(-0.3, 0.1),
                    Point2::new(-0.1, 0.0),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut state.editor);
        let handle = TopologyHandle::Control { curve, control: 1 };
        state.selection = TopologySelection::Handle(handle);
        state.tools.drag = Some(super::super::gesture::DragGesture::Handle { handle });
        let before = state.editor.document.model.draft.geometry.clone();
        let history = state.editor.history_len();
        state.delete_selection();
        assert_eq!(state.editor.document.model.draft.geometry, before);
        assert_eq!(state.editor.history_len(), history);
        assert!(state.tools.drag.is_some(), "the gesture goes on");
        state.tools.drag = None;
        state.delete_selection();
        assert_ne!(
            state.editor.document.model.draft.geometry, before,
            "released, the control is deleted"
        );
    }

    /// UI-26 of the 2026-10-20 review: a pulse clicked while no generation
    /// was active, as when the tool is armed while a new scene prepares, was
    /// dropped without a word; the other refusal sets a status message.
    #[test]
    fn a_pulse_with_no_generation_says_so() {
        let mut state = Playground::default();
        assert!(state.runtime.active().is_none());
        state.place_pulse(Point2::new(0.0, 0.0));
        assert_eq!(state.message, "No simulation is running yet to pulse");
        assert!(state.coordinator.pending_pulses.is_empty());
    }

    #[test]
    fn a_multi_curve_deletion_asks_once_and_takes_everything() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            ..Playground::default()
        };
        for centre in [Point2::new(-0.4, 0.0), Point2::new(0.4, 0.0)] {
            state
                .editor
                .create_closed_curve(
                    PeriodicCubicSpline::rounded(centre, 0.25),
                    ClosedCurvePurpose::Subdomain {
                        material: DEFAULT_MATERIAL,
                    },
                )
                .unwrap();
            settle(&mut state.editor);
        }
        state.selection = TopologySelection::Spans(every_span(&state));
        let history = state.editor.history_len();

        state.delete_selection();
        let pending = state
            .tools
            .pending_merge
            .clone()
            .expect("a survivor question");
        assert_eq!(
            pending.choices.len(),
            3,
            "both subdomains and the background meet in one face: {:?}",
            pending.choices
        );
        assert_eq!(
            state.editor.history_len(),
            history,
            "nothing is deleted until the question is answered"
        );

        state.pick_merge_survivor(Point2::new(0.0, 0.95));
        settle(&mut state.editor);
        assert!(state.tools.pending_merge.is_none());
        assert!(
            state.editor.document.model.draft.geometry.curves.is_empty(),
            "the whole selection goes, not the curve the question was about"
        );
        assert_eq!(
            state.editor.history_len(),
            (history.0 + 1, history.1),
            "one gesture, one entry"
        );
        assert!(state.editor.undo());
        settle(&mut state.editor);
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            2,
            "one undo brings the whole gesture back"
        );
    }

    /// A selection covering one curve whole and part of another used to delete
    /// the whole one and ignore the spans on the other without a word.
    #[test]
    fn a_deletion_of_one_whole_curve_and_part_of_another_takes_both() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            ..Playground::default()
        };
        let mut holes = vec![];
        for centre in [Point2::new(-0.4, 0.0), Point2::new(0.4, 0.0)] {
            holes.push(
                state
                    .editor
                    .create_closed_curve(
                        PeriodicCubicSpline::rounded(centre, 0.25),
                        ClosedCurvePurpose::Hole,
                    )
                    .unwrap(),
            );
            settle(&mut state.editor);
        }
        let geometry = &state.editor.document.model.draft.geometry;
        let whole = geometry.curve(holes[0]).unwrap();
        let cut = geometry.curve(holes[1]).unwrap();
        let spans = whole
            .spans
            .iter()
            .map(|span| TopologySpanTarget::Curve(span.id))
            .chain(
                cut.spans
                    .iter()
                    .take(2)
                    .map(|span| TopologySpanTarget::Curve(span.id)),
            )
            .collect::<BTreeSet<_>>();
        let survivors = cut.spans.len() - 2;
        state.selection = TopologySelection::Spans(spans);
        let history = state.editor.history_len();

        state.delete_selection();
        settle(&mut state.editor);
        assert!(state.tools.pending_merge.is_none(), "{}", state.message);
        let curves = &state.editor.document.model.draft.geometry.curves;
        assert_eq!(curves.len(), 1, "one baffle is left, and only that");
        assert_eq!(
            curves[0].spans.len(),
            survivors,
            "the run went, the rest stayed"
        );
        assert_eq!(
            state.editor.history_len(),
            (history.0 + 1, history.1),
            "one gesture, one entry"
        );
    }
    /// The frame gizmo must be reachable wherever the numeric placement controls
    /// are, otherwise a region-local profile can only be aligned by typing.
    /// Deleting a selection is one gesture, so it is one undo step however many
    /// curves it covers.
    #[test]
    fn deleting_several_curves_is_one_history_entry() {
        // The default playground opens an example, which this test is not about.
        let mut state = Playground {
            editor: crate::topology_editor::TopologyEditor::default(),
            ..Playground::default()
        };
        let settle = |state: &mut Playground| {
            for _ in 0..100_000 {
                state.editor.validate_frame(4096);
                if state.editor.acceptance != TopologyAcceptance::Pending {
                    return;
                }
            }
            panic!("validation did not terminate")
        };
        settle(&mut state);
        let mut curves = vec![];
        for (index, y) in [0.3f64, 0.0, -0.3].into_iter().enumerate() {
            let x = -0.4 + 0.1 * index as f64;
            curves.push(
                state
                    .editor
                    .create_boundary_baffle(
                        OpenCubicSpline::polyline(vec![
                            Point2::new(x, y),
                            Point2::new(x + 0.2, y + 0.08),
                            Point2::new(x + 0.4, y),
                        ])
                        .unwrap(),
                    )
                    .unwrap(),
            );
            settle(&mut state);
        }
        assert_eq!(state.editor.acceptance, TopologyAcceptance::Valid);
        let before = state.editor.history_len().0;
        state.selection = TopologySelection::Spans(
            state
                .editor
                .document
                .model
                .draft
                .geometry
                .curves
                .iter()
                .flat_map(|curve| curve.spans.iter())
                .map(|span| TopologySpanTarget::Curve(span.id))
                .collect(),
        );

        state.delete_selection();
        settle(&mut state);
        assert_eq!(state.editor.acceptance, TopologyAcceptance::Valid);
        assert!(
            state.editor.document.model.draft.geometry.curves.is_empty(),
            "every selected curve went"
        );
        assert_eq!(
            state.editor.history_len().0,
            before + 1,
            "three curves, one entry"
        );

        assert!(state.editor.undo());
        settle(&mut state);
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            curves.len(),
            "one undo brings all three back"
        );
    }
    /// Reported: a probe selected before a rectangle was drawn stayed
    /// selected under the new curve's highlight, and Delete took the probe
    /// and left the rectangle. A curve selected from the Edit panel's
    /// Features list did the same.
    #[test]
    fn a_new_shape_replaces_a_selected_probe_for_delete() {
        let viewport = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        // A hole, so its deletion merges no subdomains and asks nothing.
        let mut state = Playground {
            tools: EditTools {
                closed_purpose: ClosedPurpose::Hole,
                ..EditTools::default()
            },
            ..Playground::default()
        };
        let probe = state.editor.document.model.probes[0].id;
        state.probe_panel.selected = Some(probe);
        let curves = state.editor.document.model.draft.geometry.curves.len();
        state.begin_draw(DrawTool::Rectangle);
        for point in [Point2::new(0.537, 0.562), Point2::new(0.873, 0.818)] {
            state.draw_click(point, ScreenPoint::new(0.0, 0.0), viewport, true);
        }
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            curves + 1,
            "the rectangle was refused: {}",
            state.message
        );
        assert_eq!(state.probe_panel.selected, None);
        assert_eq!(
            state.deletion_offer().map(|offer| offer.label),
            Some("Delete curve")
        );
        settle(&mut state.editor);
        state.delete_selection();
        assert!(state.tools.pending_merge.is_none(), "{}", state.message);
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            curves
        );
        assert_eq!(state.editor.document.model.probes.len(), 1);

        // From the Features list.
        state.probe_panel.selected = Some(probe);
        let context = egui::Context::default();
        context.enable_accesskit();
        let mut time = 0.0;
        let mut pass = |state: &mut Playground, events| {
            time += 1.0;
            let input = egui::RawInput {
                time: Some(time),
                events,
                ..Default::default()
            };
            let output = context.run_ui(input, |ui| state.edit_panel(ui));
            super::super::test_support::laid_out(&output)
        };
        let widgets = pass(&mut state, vec![]);
        let features = widgets
            .iter()
            .find(|widget| widget.label == "Features")
            .expect("the Features fold");
        pass(&mut state, super::super::test_support::click(features));
        pass(&mut state, vec![]);
        let widgets = pass(&mut state, vec![]);
        let curve = widgets
            .iter()
            .find(|widget| widget.label.starts_with("Closed curve"))
            .expect("the scene's loop is listed");
        pass(&mut state, super::super::test_support::click(curve));
        assert_eq!(state.probe_panel.selected, None);
        assert!(matches!(state.selection, TopologySelection::Spans(_)));
    }

    /// Shift places a point on the same 0.05 grid every drag snaps to. A
    /// default editor has compiled nothing, so no attachment can outrank it and
    /// this is the grid path.
    #[test]
    fn shift_places_a_drawn_point_on_the_grid() {
        let viewport = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        // The grid belongs to the zoom, so the zoom is named: 400 pixels per
        // unit divides fifths of a unit in four, landing on 0.05.
        let mut state = Playground {
            camera: ViewCamera {
                scale: 400.0,
                ..ViewCamera::default()
            },
            ..Playground::default()
        };
        state.begin_draw(DrawTool::Polyline);
        state.draw_click(
            Point2::new(0.117, -0.233),
            ScreenPoint::new(0.0, 0.0),
            viewport,
            true,
        );
        state.draw_click(
            Point2::new(-0.481, 0.062),
            ScreenPoint::new(0.0, 0.0),
            viewport,
            false,
        );
        let points = &state.tools.draw.as_ref().unwrap().points;
        assert_eq!(points[0], Point2::new(0.10, -0.25));
        assert_eq!(
            points[1],
            Point2::new(-0.481, 0.062),
            "without shift the point stays where it was put"
        );

        // Every tool goes through the same place, the two-click rectangle
        // included. Clear of the default scene's loop, so it compiles.
        let before = state.editor.document.model.draft.geometry.curves.len();
        state.begin_draw(DrawTool::Rectangle);
        for point in [Point2::new(0.537, 0.562), Point2::new(0.873, 0.818)] {
            state.draw_click(point, ScreenPoint::new(0.0, 0.0), viewport, true);
        }
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            before + 1,
            "the rectangle was refused: {}",
            state.message
        );
        let rectangle = state
            .editor
            .document
            .model
            .draft
            .geometry
            .curves
            .last()
            .expect("the rectangle was created")
            .spline
            .clone();
        assert_eq!(rectangle.node_count(), 4);
        for index in 0..rectangle.node_count() {
            let corner = rectangle.node_point(index).unwrap();
            for value in [corner.x, corner.y] {
                let steps = value / 0.05;
                assert!(
                    (steps - steps.round()).abs() < 1.0e-9,
                    "corner off the grid at {value}"
                );
            }
        }
    }

    fn click_at(state: &mut Playground, point: Point2) {
        let viewport = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let screen = state.camera.screen(point, viewport);
        state.draw_click(
            point,
            ScreenPoint::new(screen.x as f64, screen.y as f64),
            viewport,
            false,
        );
    }

    fn last_curve(state: &Playground) -> &TopologyCurve {
        state
            .editor
            .document
            .model
            .draft
            .geometry
            .curves
            .last()
            .unwrap()
    }

    /// An open curve attaches only at its ends, so clicking an attachment after
    /// the first point ends it there. The attachment used to be kept as an
    /// inner point: the polyline through it was refused for touching the
    /// baffle with no junction, and the spline was drawn past it unattached.
    #[test]
    fn an_attachment_ends_the_curve_drawn_to_it() {
        for tool in [DrawTool::Polyline, DrawTool::OpenSpline] {
            let mut state = with_baffles(&[]);
            state.begin_draw(tool);
            for point in [
                Point2::new(-0.6, 0.3),
                Point2::new(-0.3, 0.25),
                Point2::new(0.0, 0.1),
            ] {
                click_at(&mut state, point);
            }
            assert!(state.tools.draw.is_none(), "{tool:?}: {}", state.message);
            let nodes = &last_curve(&state).nodes;
            assert!(nodes[0].vertex.is_none(), "{tool:?} starts free");
            assert!(
                nodes.last().unwrap().vertex.is_some(),
                "{tool:?} ends attached"
            );

            // Starting on one leaves the curve open; the next ends it.
            settle(&mut state.editor);
            state.begin_draw(tool);
            click_at(&mut state, Point2::new(0.0, -0.2));
            assert_eq!(
                state.tools.draw.as_ref().map(|draw| draw.points.len()),
                Some(1)
            );
            click_at(&mut state, Point2::new(-1.0, -0.3));
            assert!(state.tools.draw.is_none(), "{tool:?}: {}", state.message);
            let nodes = &last_curve(&state).nodes;
            assert!(nodes.iter().all(|node| node.vertex.is_some()), "{tool:?}");
            settle(&mut state.editor);
            assert_eq!(state.editor.acceptance, TopologyAcceptance::Valid);
        }
    }

    /// An ending that is refused takes the attachment back off: the drawing
    /// stays open with the reason, and the attachment never becomes an inner
    /// point of whatever is drawn next.
    #[test]
    fn a_refused_ending_takes_the_attachment_back_off() {
        let mut state = with_baffles(&[[Point2::new(-0.3, -0.5), Point2::new(-0.3, 0.5)]]);
        let curves = state.editor.document.model.draft.geometry.curves.len();
        state.begin_draw(DrawTool::Polyline);
        click_at(&mut state, Point2::new(-0.6, 0.0));
        // Straight across the other baffle to this one.
        click_at(&mut state, Point2::new(0.0, 0.1));
        let draw = state.tools.draw.as_ref().expect("the drawing stays open");
        assert_eq!(draw.points, vec![Point2::new(-0.6, 0.0)]);
        assert_eq!(draw.attachments, vec![None]);
        assert!(state.message.contains("cross"), "{}", state.message);
        assert_eq!(
            state.editor.document.model.draft.geometry.curves.len(),
            curves
        );

        click_at(&mut state, Point2::new(-0.6, 0.7));
        state.finish_draw();
        assert!(state.tools.draw.is_none(), "{}", state.message);
        assert!(
            last_curve(&state)
                .nodes
                .iter()
                .all(|node| node.vertex.is_none())
        );
    }

    /// Three points make a spline too: the arc through the two ends that the
    /// middle one draws toward. It used to take two points or four and more.
    #[test]
    fn three_points_make_a_spline_arc() {
        let mut state = with_baffles(&[]);
        state.begin_draw(DrawTool::OpenSpline);
        let [start, middle, end] = [
            Point2::new(-0.6, 0.6),
            Point2::new(-0.3, 0.9),
            Point2::new(0.0, 0.6),
        ];
        for point in [start, middle, end] {
            click_at(&mut state, point);
        }
        state.finish_draw();
        assert!(state.tools.draw.is_none(), "{}", state.message);
        let CurveSpline::Open(spline) = &last_curve(&state).spline else {
            panic!("an open curve");
        };
        let close = |a: Point2, b: Point2| (a - b).norm() < 1.0e-12;
        assert!(close(spline.evaluate(0.0), start));
        assert!(close(spline.evaluate(spline.period()), end));
        assert!(close(
            spline.evaluate(0.5 * spline.period()),
            (start + middle * 2.0 + end) * 0.25
        ));
    }

    /// What Finish offers is what finishing takes, and what the overlay
    /// previews is what it commits: the button is enabled by the rule
    /// `finish_draw` refuses by, a preview exists exactly then, and the curve
    /// committed is the one previewed, for every tool and count.
    #[test]
    fn finishing_takes_what_the_finish_button_offers_and_commits_the_preview() {
        for tool in [
            DrawTool::Circle,
            DrawTool::Rectangle,
            DrawTool::Polygon,
            DrawTool::ClosedSpline,
            DrawTool::Polyline,
            DrawTool::OpenSpline,
        ] {
            for count in 0..=5 {
                let mut state = Playground {
                    editor: TopologyEditor::default(),
                    ..Playground::default()
                };
                // Close enough together that a circle round the first
                // through the second stays inside the domain.
                let points = (0..count)
                    .map(|index| {
                        let angle = std::f64::consts::TAU * index as f64 / 5.0;
                        Point2::new(0.4 + 0.15 * angle.cos(), 0.4 + 0.15 * angle.sin())
                    })
                    .collect::<Vec<_>>();
                let gesture = DrawGesture {
                    tool,
                    attachments: vec![None; count],
                    points,
                    refused: None,
                };
                let preview = gesture.curve();
                assert_eq!(
                    preview.is_ok(),
                    tool.finishes_with(count),
                    "{tool:?} {count}"
                );
                state.tools.draw = Some(gesture);
                state.finish_draw();
                assert_eq!(
                    state.tools.draw.is_none(),
                    tool.finishes_with(count),
                    "{tool:?} with {count}: {}",
                    state.message
                );
                if let Ok(preview) = preview {
                    assert_eq!(last_curve(&state).spline, preview, "{tool:?} {count}");
                }
            }
        }
    }

    /// A circle is a centre and then a point on it: the second click sets
    /// the radius, in whole grid steps when snapping, and commits the
    /// circle as the purpose chosen. Unsnapped, a second click on the
    /// centre is taken as a slip and the drawing goes on; snapped, the
    /// radius is never under one step.
    #[test]
    fn a_circle_takes_its_centre_and_then_its_radius() {
        let viewport = Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0));
        let click = |state: &mut Playground, point: Point2, snap: bool| {
            let screen = state.camera.screen(point, viewport);
            state.draw_click(
                point,
                ScreenPoint::new(screen.x as f64, screen.y as f64),
                viewport,
                snap,
            )
        };
        let center = Point2::new(0.2, 0.1);
        let rim = Point2::new(0.2, 0.1 + 0.27);
        for (snap, hole) in [(false, false), (true, true)] {
            let mut state = Playground {
                editor: TopologyEditor::default(),
                ..Playground::default()
            };
            if hole {
                state.tools.closed_purpose = ClosedPurpose::Hole;
            }
            let step = state.camera.snap_step();
            let placed = if snap {
                Playground::snap_point(center, step)
            } else {
                center
            };
            state.begin_draw(DrawTool::Circle);
            click(&mut state, center, snap);
            assert_eq!(state.tools.draw.as_ref().unwrap().points, vec![placed]);
            if !snap {
                click(&mut state, center, snap);
                assert_eq!(
                    state.tools.draw.as_ref().map(|draw| draw.points.len()),
                    Some(1),
                    "a click on the centre is a slip"
                );
            }
            let curves = state.editor.document.model.draft.geometry.curves.len();
            let regions = state.editor.document.model.draft.regions.len();
            click(&mut state, rim, snap);
            assert!(state.tools.draw.is_none(), "{}", state.message);
            assert_eq!(
                state.editor.document.model.draft.geometry.curves.len(),
                curves + 1
            );
            let radius = if snap {
                Playground::placed_disk_radius(placed, rim, true, step)
            } else {
                0.27
            };
            if snap {
                assert!((radius / step - (radius / step).round()).abs() < 1.0e-9);
            }
            let curve = last_curve(&state);
            let CurveSpline::Closed(spline) = &curve.spline else {
                panic!("not closed");
            };
            let expected = PeriodicCubicSpline::rounded(placed, radius);
            for (got, want) in spline.controls().iter().zip(expected.controls()) {
                assert!(
                    (*got - *want).norm() < 1.0e-9,
                    "snap {snap}: {got:?} {want:?}"
                );
            }
            // A subdomain is a region of its own; a hole is none.
            assert_eq!(
                state.editor.document.model.draft.regions.len(),
                regions + usize::from(!hole)
            );
        }
    }

    /// A two-click shape refused at its second click takes that click back
    /// off and keeps the first, so the next click tries again: it kept both,
    /// and every click after added a point to a shape that finishes only at
    /// two, a line that could never be finished.
    #[test]
    fn a_refused_two_click_shape_takes_its_second_click_back() {
        use crate::topology_examples::guide_scene;
        let viewport = Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0));
        // Both overlap the round region at the bottom, which a subdomain may
        // not; the retries stay clear of it.
        for (tool, first, refused, clear) in [
            (
                DrawTool::Circle,
                Point2::new(-0.35, -0.45),
                Point2::new(-0.35, -0.2),
                Point2::new(-0.35, -0.38),
            ),
            (
                DrawTool::Rectangle,
                Point2::new(-0.3, -0.6),
                Point2::new(0.0, -0.3),
                Point2::new(-0.2, -0.5),
            ),
        ] {
            let mut state = Playground::default();
            state.set_document(guide_scene(), false, true).unwrap();
            settle(&mut state.editor);
            let click = |state: &mut Playground, point: Point2| {
                let screen = state.camera.screen(point, viewport);
                state.draw_click(
                    point,
                    ScreenPoint::new(screen.x as f64, screen.y as f64),
                    viewport,
                    false,
                )
            };
            let curves = state.editor.document.model.draft.geometry.curves.len();
            state.begin_draw(tool);
            click(&mut state, first);
            click(&mut state, refused);
            assert!(!state.message.is_empty(), "{tool:?}: the reason is said");
            assert_eq!(
                state.tools.draw.as_ref().map(|draw| draw.points.clone()),
                Some(vec![first]),
                "{tool:?}: the refused click comes back off"
            );
            click(&mut state, clear);
            settle(&mut state.editor);
            assert!(state.tools.draw.is_none(), "{tool:?}: {}", state.message);
            assert_eq!(
                state.editor.document.model.draft.geometry.curves.len(),
                curves + 1,
                "{tool:?}"
            );
        }
    }

    /// The palette carries the drawing's controls, so closing it gives the
    /// drawing up: it used to leave one going that only a keyboard could
    /// finish or cancel, and the next tap added a point to it.
    #[test]
    fn closing_the_draw_palette_gives_the_drawing_up() {
        let mut state = Playground {
            tools: EditTools {
                draw_open: true,
                ..EditTools::default()
            },
            ..Playground::default()
        };
        state.begin_draw(DrawTool::Polyline);
        state.tools.set_draw_open(false);
        assert!(state.tools.draw.is_none());
        assert!(!state.tools.draw_open);
        state.tools.set_draw_open(true);
        assert!(
            state.tools.draw.is_none(),
            "opening it again starts nothing"
        );
    }

    /// Reported: dragging the point source left it at the raw pointer with
    /// Snap to grid on or Shift held, where every other drag lands on the
    /// grid. Shift inverts the setting for it as for the rest.
    #[test]
    fn a_dragged_source_snaps_as_other_drags_do() {
        for (setting, modifiers, snapped) in [
            (true, egui::Modifiers::NONE, true),
            (false, egui::Modifiers::SHIFT, true),
            (false, egui::Modifiers::NONE, false),
            (true, egui::Modifiers::SHIFT, false),
        ] {
            let mut state = with_baffles(&[]);
            state.tools.snap_to_grid = setting;
            state.editor.document.model.source.enabled = true;
            let context = viewport_context(&mut state);
            assert_eq!(state.camera.snap_step(), 0.1);
            let from = state
                .camera
                .screen(state.editor.document.model.source.position, viewport());
            let to = state.camera.screen(Point2::new(0.237, 0.133), viewport());
            let button = |pos, pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers,
            };
            let events = vec![egui::Event::PointerMoved(from), button(from, true)];
            viewport_frame(&mut state, &context, 1.0, modifiers, events);
            for step in 1..=8 {
                let at = from + (to - from) * (step as f32 / 8.0);
                let moved = vec![egui::Event::PointerMoved(at)];
                viewport_frame(
                    &mut state,
                    &context,
                    1.0 + 0.02 * step as f64,
                    modifiers,
                    moved,
                );
            }
            viewport_frame(
                &mut state,
                &context,
                1.3,
                modifiers,
                vec![button(to, false)],
            );
            let position = state.editor.document.model.source.position;
            let expected = if snapped {
                Point2::new(0.2, 0.1)
            } else {
                state.camera.world(to, viewport())
            };
            assert!(
                (position - expected).norm() < 1.0e-12,
                "setting {setting}, shift {}: {position:?}",
                modifiers.shift
            );
        }
    }

    /// Reported: with the far-field contour hidden in View, a double click on
    /// a curve beside it opened the contour's readout in place of inserting a
    /// control. A shown contour still takes it.
    #[test]
    fn a_hidden_far_field_contour_leaves_a_double_click_to_the_curve() {
        for shown in [false, true] {
            let mut state = with_baffles(&[[Point2::new(0.86, -0.3), Point2::new(0.86, 0.3)]]);
            state.editor.document.model.far_field.enabled = true;
            state.editor.document.presentation.far_field_contour = shown;
            let context = viewport_context(&mut state);
            let controls =
                |state: &Playground| match &state.editor.document.model.draft.geometry.curves[1]
                    .spline
                {
                    CurveSpline::Open(spline) => spline.controls().len(),
                    CurveSpline::Closed(spline) => spline.controls().len(),
                };
            let before = controls(&state);
            // 5 px inside the contour, at x 0.88.
            let at = state.camera.screen(Point2::new(0.86, 0.1), viewport());
            let mut time = 1.0;
            for _ in 0..2 {
                time = viewport_click(&mut state, &context, time, egui::Modifiers::NONE, at);
            }
            assert_eq!(state.probe_panel.far_field_window, shown, "shown {shown}");
            assert_eq!(
                controls(&state),
                before + usize::from(!shown),
                "shown {shown}: {}",
                state.message
            );
        }
    }

    /// Reported: with + Point armed, a press and drag over a baffle reshaped
    /// it, the placement still armed; a pulse armed let it through the same
    /// way. Only a placement's clicks reach the viewport.
    #[test]
    fn a_drag_while_placing_leaves_the_geometry_alone() {
        for pulse in [false, true] {
            let mut state = with_baffles(&[]);
            let context = viewport_context(&mut state);
            let geometry = state.editor.document.model.draft.geometry.clone();
            let history = state.editor.history_len();
            if pulse {
                state.pulse.armed = true;
            } else {
                state.probe_panel.placement = Some(super::super::ProbePlacement::Point);
            }
            let from = state.camera.screen(Point2::new(0.0, 0.25), viewport());
            let none = egui::Modifiers::NONE;
            let button = |pos, pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: none,
            };
            let events = vec![egui::Event::PointerMoved(from), button(from, true)];
            viewport_frame(&mut state, &context, 1.0, none, events);
            for step in 1..=8 {
                let at = from + egui::vec2(10.0 * step as f32, 0.0);
                let moved = vec![egui::Event::PointerMoved(at)];
                viewport_frame(&mut state, &context, 1.0 + 0.02 * step as f64, none, moved);
            }
            let to = from + egui::vec2(80.0, 0.0);
            viewport_frame(&mut state, &context, 1.3, none, vec![button(to, false)]);
            assert_eq!(
                state.editor.document.model.draft.geometry, geometry,
                "pulse {pulse}"
            );
            assert_eq!(state.editor.history_len(), history, "pulse {pulse}");
            assert!(state.tools.drag.is_none() && !state.editor.editing());
            assert_eq!(state.pulse.armed, pulse);
            assert_eq!(state.probe_panel.placement.is_some(), !pulse);
        }
    }

    /// Reported: two quick clicks beside a baffle placed one pulse, and the
    /// second, a double click, inserted a control into the baffle. Placing a
    /// segment probe the same way kept its start and inserted a control in
    /// place of its end. A placement owns the viewport as a drawing does.
    #[test]
    fn a_double_click_while_placing_places_twice() {
        let controls =
            |state: &Playground| match &state.editor.document.model.draft.geometry.curves[0].spline
            {
                CurveSpline::Open(spline) => spline.controls().len(),
                CurveSpline::Closed(spline) => spline.controls().len(),
            };
        let mut state = with_baffles(&[]);
        super::super::test_support::activate(&mut state);
        let context = viewport_context(&mut state);
        let before = controls(&state);
        let near_baffle = state.camera.screen(Point2::new(-0.01, 0.1), viewport());
        state.pulse.armed = true;
        let mut time = 1.0;
        let mut pulses = 0;
        for _ in 0..2 {
            time = viewport_click(
                &mut state,
                &context,
                time,
                egui::Modifiers::NONE,
                near_baffle,
            );
            pulses = state.coordinator.pending_pulses.len();
        }
        assert_eq!(pulses, 2, "{}", state.message);
        assert_eq!(controls(&state), before);

        let mut state = with_baffles(&[]);
        super::super::test_support::activate(&mut state);
        let context = viewport_context(&mut state);
        state.probe_panel.placement = Some(super::super::ProbePlacement::Segment { start: None });
        let start = state.camera.screen(Point2::new(-0.3, 0.1), viewport());
        let time = viewport_click(&mut state, &context, 1.0, egui::Modifiers::NONE, start);
        let mut time = time + 1.0;
        let near_baffle = state.camera.screen(Point2::new(-0.01, 0.1), viewport());
        for _ in 0..2 {
            time = viewport_click(
                &mut state,
                &context,
                time,
                egui::Modifiers::NONE,
                near_baffle,
            );
        }
        assert_eq!(controls(&state), before, "{}", state.message);
        assert_eq!(
            state.editor.document.model.probes.len(),
            1,
            "{}",
            state.message
        );
    }

    /// Reported: arming "+ Point" after a rectangle's first corner left the
    /// rectangle under way, and the next click finished it rather than
    /// placing the probe. The other way round, a drawing started with a probe
    /// tool armed left it armed for the first click after the drawing.
    #[test]
    fn one_tool_owns_the_viewport() {
        let probes = |state: &Playground| state.editor.document.model.probes.len();
        let curves = |state: &Playground| state.editor.document.model.draft.geometry.curves.len();
        let mut state = with_baffles(&[]);
        super::super::test_support::activate(&mut state);
        let context = viewport_context(&mut state);
        let (before_probes, before_curves) = (probes(&state), curves(&state));
        state.begin_draw(DrawTool::Rectangle);
        let corner = state.camera.screen(Point2::new(-0.6, 0.3), viewport());
        let time = viewport_click(&mut state, &context, 1.0, egui::Modifiers::NONE, corner);
        state.toggle_probe_mode(super::super::ProbePlacement::Point);
        assert!(state.tools.draw.is_none());
        let at = state.camera.screen(Point2::new(-0.4, 0.2), viewport());
        let time = viewport_click(&mut state, &context, time + 1.0, egui::Modifiers::NONE, at);
        assert_eq!(probes(&state), before_probes + 1, "{}", state.message);
        assert_eq!(curves(&state), before_curves);

        state.toggle_probe_mode(super::super::ProbePlacement::Point);
        state.toggle_pulse_mode();
        state.begin_draw(DrawTool::Rectangle);
        assert!(!state.pulse.armed && state.probe_panel.placement.is_none());
        state.toggle_probe_mode(super::super::ProbePlacement::Point);
        state.begin_draw(DrawTool::Rectangle);
        assert!(state.probe_panel.placement.is_none());
        let far = state.camera.screen(Point2::new(-0.3, -0.2), viewport());
        let time = viewport_click(
            &mut state,
            &context,
            time + 1.0,
            egui::Modifiers::NONE,
            corner,
        );
        viewport_click(&mut state, &context, time + 1.0, egui::Modifiers::NONE, far);
        assert_eq!(curves(&state), before_curves + 1, "{}", state.message);
        assert_eq!(probes(&state), before_probes + 1);
    }

    /// Reported: with Fit on, a domain edge dragged towards the viewport's
    /// edge and held there went on growing, 1.9 to 67 in a second, the
    /// pointer still: each frame set the edge under the pointer and Fit then
    /// reframed, moving the pointer's world point. Fit holds the view during
    /// a gesture and frames its result when it ends.
    #[test]
    fn a_held_domain_edge_stays_under_the_pointer_with_fit_on() {
        let mut state = Playground {
            camera: ViewCamera {
                fit: true,
                ..ViewCamera::default()
            },
            ..Playground::default()
        };
        let context = viewport_context(&mut state);
        let frame = |state: &mut Playground, time: f64, events: Vec<egui::Event>| {
            state.refit(viewport());
            viewport_frame(state, &context, time, egui::Modifiers::NONE, events);
        };
        frame(&mut state, 0.5, vec![]);
        let domain = state.editor.document.model.draft.geometry.domain;
        let middle = 0.5 * (domain.min_y + domain.max_y);
        let edge = state
            .camera
            .screen(Point2::new(domain.max_x, middle), viewport());
        let button = |pressed, pos| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let mut time = 1.0;
        frame(
            &mut state,
            time,
            vec![egui::Event::PointerMoved(edge), button(true, edge)],
        );
        let target = egui::pos2(viewport().right() - 10.0, edge.y);
        for step in 1..=10 {
            time += 1.0 / 60.0;
            let at = edge + (target - edge) * (step as f32 / 10.0);
            frame(&mut state, time, vec![egui::Event::PointerMoved(at)]);
        }
        let max_x = |state: &Playground| state.editor.document.model.draft.geometry.domain.max_x;
        let stopped = max_x(&state);
        assert!(
            (stopped - state.camera.world(target, viewport()).x).abs() < 1.0e-9,
            "the edge is under the pointer"
        );
        for _ in 0..60 {
            time += 1.0 / 60.0;
            frame(&mut state, time, vec![]);
        }
        assert_eq!(max_x(&state), stopped, "held still, the domain moved");

        time += 1.0 / 60.0;
        frame(&mut state, time, vec![button(false, target)]);
        frame(&mut state, time + 1.0 / 60.0, vec![]);
        assert!(state.tools.drag.is_none() && state.camera.fit);
        let framed = state
            .camera
            .screen(Point2::new(max_x(&state), middle), viewport());
        assert!(framed.x < target.x, "Fit framed the result: {framed:?}");
    }

    /// A drawing owns the viewport. A double click beside a curve while
    /// drawing a loop places the drawing's points and leaves the curve
    /// alone, and a double click whose first click ends an open curve on a
    /// baffle does not go on to insert a control into it.
    #[test]
    fn a_double_click_while_drawing_stays_with_the_drawing() {
        let controls =
            |state: &Playground| match &state.editor.document.model.draft.geometry.curves[0].spline
            {
                CurveSpline::Open(spline) => spline.controls().len(),
                CurveSpline::Closed(spline) => spline.controls().len(),
            };
        let mut state = with_baffles(&[]);
        let context = viewport_context(&mut state);
        let before = controls(&state);
        let on_baffle = state.camera.screen(Point2::new(0.0, 0.1), viewport());
        state.begin_draw(DrawTool::Polygon);
        let mut time = 1.0;
        for _ in 0..2 {
            time = viewport_click(&mut state, &context, time, egui::Modifiers::NONE, on_baffle);
        }
        assert_eq!(controls(&state), before, "{}", state.message);
        assert_eq!(
            state.tools.draw.as_ref().map(|draw| draw.points.len()),
            Some(2)
        );

        let mut state = with_baffles(&[]);
        let context = viewport_context(&mut state);
        state.begin_draw(DrawTool::Polyline);
        let start = state.camera.screen(Point2::new(-0.6, 0.3), viewport());
        let mut time = viewport_click(&mut state, &context, 1.0, egui::Modifiers::NONE, start);
        time += 1.0;
        for _ in 0..2 {
            time = viewport_click(&mut state, &context, time, egui::Modifiers::NONE, on_baffle);
        }
        assert!(state.tools.draw.is_none());
        assert_eq!(state.message, "Curve added");
        assert!(
            matches!(state.selection, TopologySelection::Spans(_)),
            "the new curve stays selected: {:?}",
            state.selection
        );
    }

    /// The Snap setting lands a click on the grid as Shift does, and Shift
    /// inverts it, so a touchscreen can snap and a keyboard can still place a
    /// point off the grid.
    #[test]
    fn shift_inverts_the_snap_setting() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            camera: ViewCamera {
                scale: 400.0,
                ..ViewCamera::default()
            },
            tools: EditTools {
                snap_to_grid: true,
                ..EditTools::default()
            },
            ..Playground::default()
        };
        let context = viewport_context(&mut state);
        state.begin_draw(DrawTool::Polygon);
        let at = egui::pos2(437.3, 211.9);
        let time = viewport_click(&mut state, &context, 1.0, egui::Modifiers::NONE, at);
        viewport_click(&mut state, &context, time + 1.0, egui::Modifiers::SHIFT, at);
        let points = &state.tools.draw.as_ref().unwrap().points;
        let on_grid = |point: Point2| {
            [point.x, point.y]
                .iter()
                .all(|value| ((value / 0.05) - (value / 0.05).round()).abs() < 1.0e-9)
        };
        assert!(on_grid(points[0]), "{:?}", points[0]);
        assert!(!on_grid(points[1]), "{:?}", points[1]);
        assert_eq!(points[1], state.camera.world(at, viewport()));
    }

    /// Picking a tool starts the gesture and leaves the palette up, so one
    /// primitive can follow another without a trip back to the toolbar.
    #[test]
    fn the_draw_palette_outlives_the_gesture_it_starts() {
        let mut state = Playground {
            tools: EditTools {
                draw_open: true,
                ..EditTools::default()
            },
            ..Playground::default()
        };
        state.begin_draw(DrawTool::Circle);
        assert!(state.tools.draw.is_some());
        assert!(
            state.tools.draw_open,
            "the palette closes only when it is closed"
        );
        state.begin_draw(DrawTool::Polyline);
        assert!(state.tools.draw_open);
    }
}
