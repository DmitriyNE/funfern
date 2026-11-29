//! Attaching an open end: what a drag can join to, the highlights that say
//! so, and the weld that commits it.

use crate::topology_editor::{TopologyAttachment, TopologyDetachOutcome, TopologyWeldOutcome};
use crate::topology_viewport::{
    AttachmentHit, ScreenPoint, TopologyHandle, TopologySelection, weld_hit,
};
use bevy::prelude::*;
use bevy_egui::egui::{self, Color32, Pos2, Rect, Stroke};
use funfern_core::*;

use super::*;

/// Whether the vertex-less node `index` of `curve` is drawn as a weld target
/// while `dragged` is on the move: every node but the dragged end itself,
/// which is what `weld_hit` accepts.
fn weld_target_shown(dragged: Option<(CurveId, usize)>, curve: CurveId, index: usize) -> bool {
    !matches!(dragged, Some((dragged_curve, dragged_node)) if dragged_curve == curve && dragged_node == index)
}

impl Playground {
    pub(super) fn draw_attachment_hit(
        &self,
        pointer: ScreenPoint,
        r: Rect,
    ) -> Option<AttachmentHit> {
        let draw = self.tools.draw.as_ref()?;
        if !matches!(draw.tool, DrawTool::Polyline | DrawTool::OpenSpline) {
            return None;
        }
        let compiled = self.editor.compiled_draft.as_ref()?;
        // No face restriction, for either purpose. Which side of a boundary the
        // pointer is on is not what the user is choosing by clicking it, and
        // the editor settles the face from the drawn path instead.
        let hit = weld_hit(
            compiled,
            &self.editor.document.model.draft.geometry,
            self.camera.transform(r),
            pointer,
            self.tools.hit_tolerance(14.0) as f64,
            None,
            None,
        )?;
        Some(hit)
    }
    pub(super) fn draw_attachment_targets(
        &self,
        painter: &egui::Painter,
        r: Rect,
        draw: &DrawGesture,
    ) {
        if !matches!(draw.tool, DrawTool::Polyline | DrawTool::OpenSpline) {
            return;
        }
        let Some(compiled) = &self.editor.compiled_draft else {
            return;
        };
        // Every boundary is a target for either purpose. A separator no longer
        // has to divide something the moment it is drawn, and which side of a
        // boundary a click lands on is not a choice the user is making.
        let stroke = Stroke::new(2.2, Color32::from_rgba_unmultiplied(248, 196, 112, 105));
        for edge in &compiled.topology.edges {
            painter.line_segment(
                [
                    self.camera.screen(edge.points[0], r),
                    self.camera.screen(edge.points[1], r),
                ],
                stroke,
            );
        }
        for vertex in &compiled.topology.vertices {
            if vertex.authored.is_some() {
                painter.circle_filled(self.camera.screen(vertex.point, r), 5.0, GOLD);
            }
        }
        self.draw_vertexless_nodes(painter, r, None);
        if let Some(pointer) = painter.ctx().pointer_hover_pos()
            && r.contains(pointer)
            && let Some(hit) =
                self.draw_attachment_hit(ScreenPoint::new(pointer.x as f64, pointer.y as f64), r)
        {
            self.draw_snap_ring(painter, r, &hit, None);
        }
    }
    /// Gold dots on every loose end and vertex-less breakpoint a curve may be
    /// welded onto, its own included: `dragged` is the end on the move, the
    /// one node that is no target. Drawn for the dragged curve's other end
    /// only, the dots left out its own breakpoints, which `weld_hit` accepts
    /// and the weld snaps to (UI-20 of the 2026-10-20 review).
    pub(super) fn draw_vertexless_nodes(
        &self,
        painter: &egui::Painter,
        r: Rect,
        dragged: Option<(CurveId, usize)>,
    ) {
        for candidate in &self.editor.document.model.draft.geometry.curves {
            let open = candidate.spline.is_open();
            let count = candidate.nodes.len();
            for (index, node) in candidate.nodes.iter().enumerate() {
                let is_end = open && (index == 0 || index + 1 == count);
                let eligible = weld_target_shown(dragged, candidate.id, index);
                if node.vertex.is_some() || !eligible {
                    continue;
                }
                let Some(point) = candidate.spline.node_point(index) else {
                    continue;
                };
                painter.circle_filled(
                    self.camera.screen(point, r),
                    if is_end { 5.0 } else { 3.5 },
                    GOLD,
                );
            }
        }
    }
    pub(super) fn draw_snap_ring(
        &self,
        painter: &egui::Painter,
        r: Rect,
        hit: &AttachmentHit,
        dragged: Option<CurveId>,
    ) {
        let point = self.camera.screen(hit.point, r);
        painter.circle_filled(point, 4.0, GOLD);
        painter.circle_stroke(point, 9.0, Stroke::new(2.0, GOLD));
        let label = match hit.attachment {
            TopologyAttachment::LooseEnd { curve, .. } if Some(curve) == dragged => "Close",
            TopologyAttachment::LooseEnd { .. } => "Weld",
            _ => "Attach",
        };
        painter.text(
            point + egui::vec2(11.0, -11.0),
            egui::Align2::LEFT_BOTTOM,
            label,
            egui::FontId::proportional(11.0),
            GOLD,
        );
    }
    /// Targets and the live snap while a loose end is being dragged.
    pub(super) fn draw_weld_targets(&self, painter: &egui::Painter, r: Rect) {
        if self.capture.capturing() {
            return;
        }
        let Some(DragGesture::Endpoint { curve, node, snap }) = &self.tools.drag else {
            return;
        };
        self.draw_vertexless_nodes(painter, r, Some((*curve, *node)));
        if let Some(hit) = snap {
            self.draw_snap_ring(painter, r, hit, Some(*curve));
        }
    }
    /// The node of a loose end when `control` is that end's on-curve control.
    pub(super) fn loose_end_of_control(&self, curve: CurveId, control: usize) -> Option<usize> {
        let curve = self.editor.document.model.draft.geometry.curve(curve)?;
        let CurveSpline::Open(spline) = &curve.spline else {
            return None;
        };
        let node = if control == 0 {
            0
        } else if control + 1 == spline.controls().len() {
            curve.nodes.len() - 1
        } else {
            return None;
        };
        curve.nodes[node].vertex.is_none().then_some(node)
    }
    pub(super) fn endpoint_control(&self, curve: CurveId, node: usize) -> Option<usize> {
        let curve = self.editor.document.model.draft.geometry.curve(curve)?;
        let CurveSpline::Open(spline) = &curve.spline else {
            return None;
        };
        Some(if node == 0 {
            0
        } else {
            spline.controls().len() - 1
        })
    }
    /// What a dragged loose end would weld onto at `pos`. Point targets come
    /// from the draft; junctions and edges from the last valid compile, as the
    /// editor's weld command resolves them.
    pub(super) fn weld_hit_for(
        &self,
        pos: Pos2,
        r: Rect,
        exclude: Option<(CurveId, usize)>,
    ) -> Option<AttachmentHit> {
        let compiled = self
            .editor
            .compiled_draft
            .as_ref()
            .unwrap_or(&self.editor.compiled_accepted);
        weld_hit(
            compiled,
            &self.editor.document.model.draft.geometry,
            self.camera.transform(r),
            ScreenPoint::new(pos.x as f64, pos.y as f64),
            self.tools.hit_tolerance(14.0) as f64,
            exclude,
            None,
        )
    }
    /// Welds the released end onto whatever it landed on. The snap is recomputed
    /// here rather than taken from the gesture: one captured mid-drag may name a
    /// face of a snapshot that validation has since replaced.
    pub(super) fn finish_endpoint_drag(
        &mut self,
        curve: CurveId,
        node: usize,
        pointer: Option<Pos2>,
        r: Rect,
    ) {
        let Some(pos) = pointer else {
            return;
        };
        let Some(hit) = self.weld_hit_for(pos, r, Some((curve, node))) else {
            return;
        };
        let endpoint = if node == 0 { 0 } else { 1 };
        self.weld(curve, node, endpoint, hit.attachment, None);
    }

    /// Welds, or stages the question first. A weld that would fold two
    /// subdomains into one face reports the regions instead of performing it,
    /// and the scene asks the same way a deletion does. Answers whether the
    /// weld is settled, so a question that still stands is not cleared.
    pub(super) fn weld(
        &mut self,
        curve: CurveId,
        node: usize,
        endpoint: usize,
        attachment: TopologyAttachment,
        keep_region: Option<RegionId>,
    ) -> bool {
        let welded = match self
            .editor
            .weld_endpoint(curve, endpoint, attachment, keep_region)
        {
            Ok(TopologyWeldOutcome::Welded(weld)) => weld,
            Ok(TopologyWeldOutcome::NeedsSurvivor(choices)) => {
                self.tools.pending_merge = Some(PendingMerge {
                    action: MergeAction::Weld {
                        curve,
                        node,
                        endpoint,
                        target: attachment,
                    },
                    choices,
                });
                return false;
            }
            Err(error) => {
                self.message = error;
                return false;
            }
        };
        self.selection = match welded.seam_control {
            Some(control) => TopologySelection::Handle(TopologyHandle::Control {
                curve: welded.curve,
                control,
            }),
            None => self
                .endpoint_control(curve, node)
                .map_or(TopologySelection::None, |control| {
                    TopologySelection::Handle(TopologyHandle::Control { curve, control })
                }),
        };
        self.camera.invalidate_samples();
        let what = match attachment {
            TopologyAttachment::LooseEnd { curve: other, .. } if other == curve => {
                "Closed into a loop"
            }
            TopologyAttachment::LooseEnd { .. } => "Welded into one curve",
            TopologyAttachment::Junction { .. } | TopologyAttachment::Breakpoint { .. } => {
                "Attached to junction"
            }
            TopologyAttachment::Boundary(FaceAnchor::Outer { .. }) => {
                "Attached to the outer boundary"
            }
            TopologyAttachment::Boundary(FaceAnchor::Curve { .. }) => "Attached to the curve",
        };
        let mut parts = vec![what.to_owned()];
        if !welded.span_splits.is_empty() {
            parts.push("junction inserted".to_owned());
        }
        if !welded.removed_regions.is_empty() {
            parts.push(format!(
                "{} subdomain{} merged away",
                welded.removed_regions.len(),
                if welded.removed_regions.len() == 1 {
                    ""
                } else {
                    "s"
                }
            ));
        }
        if !welded.removed_probes.is_empty() {
            parts.push(format!(
                "{} probe{} dropped",
                welded.removed_probes.len(),
                if welded.removed_probes.len() == 1 {
                    ""
                } else {
                    "s"
                }
            ));
        }
        self.notify(parts.join(" · "));
        true
    }

    /// Detaches an end, or stages the question first, as `weld` does: a
    /// divider whose end comes free folds the two subdomains it separated
    /// into one face. The freed end is selected, pulled back off where it was
    /// attached, for the drag that usually follows. Answers whether the
    /// detach is settled, so a question that still stands is not cleared.
    pub(super) fn detach(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        keep_region: Option<RegionId>,
    ) -> bool {
        let detached = match self.editor.detach_endpoint(curve, endpoint, keep_region) {
            Ok(TopologyDetachOutcome::Detached(detached)) => detached,
            Ok(TopologyDetachOutcome::NeedsSurvivor(choices)) => {
                self.tools.pending_merge = Some(PendingMerge {
                    action: MergeAction::Detach { curve, endpoint },
                    choices,
                });
                return false;
            }
            Err(error) => {
                self.message = error;
                return false;
            }
        };
        self.selection = TopologySelection::Handle(TopologyHandle::Control {
            curve,
            control: detached.control,
        });
        self.camera.invalidate_samples();
        let mut parts = vec![format!(
            "Detached the {} of curve {}",
            if endpoint == 0 { "start" } else { "end" },
            curve.0
        )];
        if !detached.removed_regions.is_empty() {
            parts.push(format!(
                "{} subdomain{} merged away",
                detached.removed_regions.len(),
                if detached.removed_regions.len() == 1 {
                    ""
                } else {
                    "s"
                }
            ));
        }
        if !detached.removed_probes.is_empty() {
            parts.push(format!(
                "{} probe{} dropped",
                detached.removed_probes.len(),
                if detached.removed_probes.len() == 1 {
                    ""
                } else {
                    "s"
                }
            ));
        }
        self.notify(parts.join(" · "));
        true
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;

    /// UI-20 of the 2026-10-20 review: the weld target dots left out the
    /// dragged curve's own breakpoints, which `weld_hit` accepts and the weld
    /// snaps to, so the user saw no target where the end would land. Every
    /// node but the dragged end is shown.
    #[test]
    fn the_dragged_curves_own_breakpoints_are_shown_as_targets() {
        let dragged = Some((CurveId(3), 0));
        assert!(
            !weld_target_shown(dragged, CurveId(3), 0),
            "the dragged end"
        );
        assert!(
            weld_target_shown(dragged, CurveId(3), 1),
            "its own breakpoint"
        );
        assert!(weld_target_shown(dragged, CurveId(3), 2), "its other end");
        assert!(weld_target_shown(dragged, CurveId(4), 0), "another curve");
        assert!(weld_target_shown(None, CurveId(3), 0), "no drag");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::{
        OpenCurvePurpose, TopologyAcceptance, TopologyAttachment, TopologyEditor,
    };

    /// The scene asks for a weld the same way it asks for a deletion: the
    /// question is staged, nothing is welded, and the click that names a
    /// subdomain finishes the weld that raised it.
    #[test]
    fn a_weld_that_merges_subdomains_is_staged_for_the_picker() {
        let mut state = Playground {
            editor: TopologyEditor::default(),
            ..Playground::default()
        };
        let free = state
            .editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.4, -0.3),
                    Point2::new(0.4, 0.0),
                    Point2::new(0.4, 0.3),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut state.editor);
        let divider = state
            .editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, -0.8),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, 0.8),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Bottom,
                    fraction: 0.5,
                })),
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Top,
                    fraction: 0.5,
                })),
            )
            .unwrap()
            .curve;
        settle(&mut state.editor);
        assert_eq!(state.editor.document.model.draft.regions.len(), 2);

        // Anchor on the middle of the free baffle, whichever side resolves.
        let compiled = &state.editor.compiled_accepted;
        let owner = compiled.geometry.curve(free).unwrap();
        let span = owner.spans[1].id;
        let [a, b] = owner.spline.span_bounds(1).unwrap();
        let parameter = (a + b) * 0.5;
        let side = [CurveTraceSide::Left, CurveTraceSide::Right]
            .into_iter()
            .find(|side| {
                FaceAnchor::Curve {
                    curve: free,
                    span,
                    side: *side,
                    parameter,
                }
                .resolve(&compiled.topology)
                .is_ok()
            })
            .expect("a resolvable side");
        let onto = TopologyAttachment::Boundary(FaceAnchor::Curve {
            curve: free,
            span,
            side,
            parameter,
        });
        // As a detach left it until 2026-11-03, which an autosave may hold.
        state.editor.loosen_endpoint(divider, 1);
        settle(&mut state.editor);
        let node = state
            .editor
            .document
            .model
            .draft
            .geometry
            .curve(divider)
            .unwrap()
            .nodes
            .len()
            - 1;

        state.weld(divider, node, 1, onto, None);
        let pending = state
            .tools
            .pending_merge
            .clone()
            .expect("a survivor question");
        assert!(matches!(pending.action, MergeAction::Weld { .. }));
        assert_eq!(pending.choices.len(), 2);
        assert_eq!(state.editor.document.model.draft.regions.len(), 2);

        state.pick_merge_survivor(Point2::new(-0.5, 0.0));
        settle(&mut state.editor);
        assert!(state.tools.pending_merge.is_none(), "{}", state.message);
        assert_eq!(state.editor.document.model.draft.regions.len(), 1);
        assert_eq!(state.editor.acceptance, TopologyAcceptance::Valid);
    }
}
