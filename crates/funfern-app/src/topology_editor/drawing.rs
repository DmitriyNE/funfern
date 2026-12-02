//! Drawing curves: closed curves as subdomains or holes, open curves as
//! separators or baffles, and the faces a new curve's ends fall in.

use super::*;

impl TopologyEditor {
    pub fn create_closed_curve(
        &mut self,
        spline: PeriodicCubicSpline,
        purpose: ClosedCurvePurpose,
    ) -> Result<CurveId, String> {
        let curve_id = self.allocate_curve()?;
        let behavior = match purpose {
            ClosedCurvePurpose::Subdomain { material } => {
                self.require_material(material)?;
                SpanBehavior::Transmitting
            }
            ClosedCurvePurpose::Hole => SpanBehavior::REFLECTING,
        };
        let spans = self.allocate_spans(spline.intervals().len(), behavior)?;
        let curve = TopologyCurve::new(curve_id, CurveSpline::Closed(spline), spans)
            .map_err(|issue| issue.to_string())?;

        let mut candidate = self.document.model.draft.clone();
        candidate.geometry.curves.push(curve);
        let topology = compile_topology(&candidate.geometry, self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        let assigned = candidate
            .face_assignments
            .iter()
            .map(|assignment| assignment.anchor.resolve(&topology))
            .collect::<Result<BTreeSet<_>, _>>()
            .map_err(|issue| issue.to_string())?;
        let curve = candidate.geometry.curves.last().unwrap();
        let bounds = curve.spline.span_bounds(0).unwrap();
        let parameter = (bounds[0] + bounds[1]) * 0.5;
        let mut anchors =
            [CurveTraceSide::Left, CurveTraceSide::Right].map(|side| FaceAnchor::Curve {
                curve: curve_id,
                span: curve.spans[0].id,
                side,
                parameter,
            });
        let anchor = anchors
            .iter_mut()
            .find(|anchor| {
                anchor
                    .resolve(&topology)
                    .is_ok_and(|face| !assigned.contains(&face))
            })
            .copied()
            .ok_or("Closed curve does not create one new interior face")?;
        // The face round the loop, on its other side, and that face's region.
        let around = anchors
            .iter()
            .find(|other| **other != anchor)
            .and_then(|other| other.resolve(&topology).ok())
            .and_then(|face| {
                candidate.face_assignments.iter().find(|assignment| {
                    assignment
                        .anchor
                        .resolve(&topology)
                        .is_ok_and(|resolved| resolved == face)
                })
            })
            .and_then(|assignment| assignment.region)
            .and_then(|region| candidate.region(region))
            .copied();
        let region = match purpose {
            ClosedCurvePurpose::Subdomain { material } => {
                let id = self.allocate_region()?;
                candidate.regions.push(Region {
                    id,
                    material,
                    // A loop of the material round it keeps that region's
                    // frame, so a medium that turns or varies with its frame
                    // goes on across the loop unchanged; one of another
                    // material starts centred on its own face.
                    frame: match around {
                        Some(around) if around.material == material => around.frame,
                        _ => face_frame(&topology, anchor.resolve(&topology).ok()),
                    },
                });
                Some(id)
            }
            ClosedCurvePurpose::Hole => None,
        };
        candidate
            .face_assignments
            .push(AuthoredFaceAssignment { anchor, region });
        candidate
            .compile(self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        self.begin();
        self.document.model.draft = candidate;
        self.changed();
        self.commit();
        Ok(curve_id)
    }

    pub fn create_boundary_baffle(&mut self, spline: OpenCubicSpline) -> Result<CurveId, String> {
        self.create_open_curve(spline, OpenCurvePurpose::BoundaryBaffle, None, None)
            .map(|edit| edit.curve)
    }

    pub fn create_open_curve(
        &mut self,
        spline: OpenCubicSpline,
        purpose: OpenCurvePurpose,
        start: Option<TopologyAttachment>,
        end: Option<TopologyAttachment>,
    ) -> Result<TopologyCurveEdit, String> {
        let compiled = self
            .compiled_draft
            .clone()
            .ok_or("Finish the current invalid topology edit before drawing a new open curve")?;
        // Both ends on one loose end would close the drawn curve onto the
        // other curve's tip, a loop no single curve represents; the join
        // took its closing branch there and left a loop of neither shape,
        // or refused for the wrong reason (ED-4 of the 2026-10-20 review).
        // The weld refuses the same end in these words.
        if let (
            Some(TopologyAttachment::LooseEnd {
                curve: start_curve,
                endpoint: start_end,
            }),
            Some(TopologyAttachment::LooseEnd {
                curve: end_curve,
                endpoint: end_end,
            }),
        ) = (start, end)
            && start_curve == end_curve
            && start_end == end_end
        {
            return Err("Choose a different end to weld to".into());
        }
        let source_face = open_curve_face(&compiled, &spline, start, end)?;
        let source_region = compiled
            .assignments
            .iter()
            .find(|assignment| assignment.face == source_face)
            .map(|assignment| assignment.region)
            .ok_or("Attachment face no longer exists")?;
        let new_material = match purpose {
            // A separator with a free end divides nothing yet, which is a
            // reasonable thing to draw: it is inert until an end is attached,
            // and the material chosen here applies only if it encloses
            // something now. A face enclosed later inherits from the region it
            // was cut out of, as attaching an end already does.
            OpenCurvePurpose::SubdomainSeparator { material } => {
                self.require_material(material)?;
                Some(material)
            }
            OpenCurvePurpose::BoundaryBaffle => None,
        };

        let curve_id = self.allocate_curve()?;
        let behavior = match purpose {
            OpenCurvePurpose::SubdomainSeparator { .. } => SpanBehavior::Transmitting,
            OpenCurvePurpose::BoundaryBaffle => SpanBehavior::REFLECTING,
        };
        let spans = self.allocate_spans(spline.intervals().len(), behavior)?;
        let mut curve = TopologyCurve::new(curve_id, CurveSpline::Open(spline), spans)
            .map_err(|issue| issue.to_string())?;
        let mut candidate = self.document.model.clone();
        let mut span_splits = vec![];
        // Loose ends are welded after the curve exists; everything else pins
        // the new end onto a materialised vertex.
        let mut loose = vec![];
        let last = curve.nodes.len() - 1;
        for (node, target) in [(0, start), (last, end)] {
            let Some(target) = target else { continue };
            if let TopologyAttachment::LooseEnd {
                curve: other,
                endpoint,
            } = target
            {
                let other_curve = candidate
                    .draft
                    .geometry
                    .curve(other)
                    .ok_or("Attachment curve no longer exists")?;
                let other_node = loose_end_node(other_curve, endpoint)?;
                let tip = other_curve
                    .spline
                    .node_point(other_node)
                    .ok_or("Attachment curve end no longer exists")?;
                curve
                    .spline
                    .set_node_point(node, tip)
                    .map_err(|error| error.to_string())?;
                // The endpoint, not the node it is at: materialising the other
                // attachment can split a span of this same curve, and every
                // node index past the split shifts by one.
                loose.push((node, other, endpoint));
                continue;
            }
            // A breakpoint names its node by index, and the other end's
            // attachment may already have split a span of that curve, moving
            // every node past the split by one: drawn from the rim between
            // dots 0 and 1 to dot 3, the end landed on the old dot 2 (ED-2 of
            // the 2026-10-20 review).
            let target = breakpoint_after_splits(&candidate.draft.geometry, target, &span_splits);
            let (vertex, point) = self.materialize_attachment(
                &mut candidate.draft,
                &mut candidate.probes,
                target,
                &mut span_splits,
            )?;
            curve
                .spline
                .set_node_point(node, point)
                .map_err(|error| error.to_string())?;
            curve.nodes[node].vertex = Some(vertex);
        }
        candidate.draft.geometry.curves.push(curve);

        // The start-side existing curve keeps its identity: the drawn curve
        // dissolves into it, and an end-side curve is then absorbed in turn.
        let mut surviving = curve_id;
        let mut far_node = last;
        let mut joined = vec![];
        for (node, other, endpoint) in loose {
            if other == surviving {
                refine_curve_to_spans(&mut candidate, &mut self.next_span, surviving, 2)?;
                close_curve_geometry(&mut candidate, surviving)?;
                break;
            }
            let other_node = loose_end_node(
                candidate
                    .draft
                    .geometry
                    .curve(other)
                    .ok_or("Attachment curve no longer exists")?,
                endpoint,
            )?;
            let record = if node == 0 {
                join_curves(&mut candidate, (other, other_node), (surviving, 0))?
            } else {
                join_curves(&mut candidate, (surviving, far_node), (other, other_node))?
            };
            surviving = record.survivor;
            far_node = record.absorbed_far_node;
            joined.push(record);
        }

        let topology = compile_topology(&candidate.draft.geometry, self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        self.assign_new_faces(
            &mut candidate.draft,
            &topology,
            surviving,
            source_region,
            new_material,
        )?;
        candidate
            .draft
            .compile(self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;

        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(TopologyCurveEdit {
            curve: surviving,
            span_splits,
        })
    }
}

/// Every face an attachment can name.
///
/// A click names a boundary, not a side of one. Which side it reports is
/// decided by the pixel the pointer landed on, and near a breakpoint that can
/// be the far side even when the pointer is clearly outside the curve - the
/// user chose a boundary, and the side was never theirs to choose. So an
/// attachment offers the faces it could belong to and something else settles
/// which one it does.
pub fn attachment_faces(
    target: TopologyAttachment,
    compiled: &CompiledTopologyScene,
) -> Vec<FaceId> {
    let both_sides = |curve, span, parameter| {
        [CurveTraceSide::Left, CurveTraceSide::Right]
            .into_iter()
            .filter_map(|side| {
                FaceAnchor::Curve {
                    curve,
                    span,
                    side,
                    parameter,
                }
                .resolve(&compiled.topology)
                .ok()
            })
            .collect::<Vec<_>>()
    };
    let faces = match target {
        TopologyAttachment::Boundary(FaceAnchor::Curve {
            curve,
            span,
            parameter,
            ..
        }) => both_sides(curve, span, parameter),
        TopologyAttachment::Breakpoint { curve, node, .. } => compiled
            .geometry
            .curve(curve)
            .and_then(|target| {
                let span = breakpoint_span(target, node).ok()?;
                let [a, b] = target.spline.span_bounds(span)?;
                Some(both_sides(curve, target.spans[span].id, (a + b) * 0.5))
            })
            .unwrap_or_default(),
        TopologyAttachment::Junction { vertex, .. } => compiled
            .topology
            .vertices
            .iter()
            .filter(|candidate| candidate.authored == Some(vertex))
            .flat_map(|candidate| candidate.traces.iter().map(|trace| trace.face))
            .filter(|face| {
                compiled
                    .assignments
                    .iter()
                    .any(|assignment| assignment.face == *face)
            })
            .collect(),
        _ => attachment_face(target, compiled).into_iter().collect(),
    };
    let mut unique = Vec::with_capacity(faces.len());
    for face in faces {
        if !unique.contains(&face) {
            unique.push(face);
        }
    }
    unique
}

/// The face an open curve drawn between these attachments belongs to.
///
/// The drawn path decides it, because that is the thing the user placed: a
/// curve is on one side of the boundary it starts from or the other, and which
/// one is visible on screen. The attachments only have to be able to reach it.
/// When the path cannot say - every sample sits on a boundary - the sides the
/// clicks happened to report are tried, and then the only face the two ends
/// share.
fn open_curve_face(
    compiled: &CompiledTopologyScene,
    spline: &OpenCubicSpline,
    start: Option<TopologyAttachment>,
    end: Option<TopologyAttachment>,
) -> Result<FaceId, String> {
    let reachable = |target: Option<TopologyAttachment>| {
        target.map(|target| attachment_faces(target, compiled))
    };
    let start_faces = reachable(start);
    let end_faces = reachable(end);
    let shared = match (&start_faces, &end_faces) {
        (Some(start), Some(end)) => start
            .iter()
            .copied()
            .filter(|face| end.contains(face))
            .collect::<Vec<_>>(),
        (Some(faces), None) | (None, Some(faces)) => faces.clone(),
        (None, None) => vec![],
    };
    if start_faces.is_some() && end_faces.is_some() && shared.is_empty() {
        return Err("The two ends of an open curve must touch the same subdomain".into());
    }
    // Away from the ends, where the curve is unambiguously on one side.
    for fraction in [0.5, 0.25, 0.75] {
        let Some(face) = compiled
            .topology
            .face_at(spline.evaluate(spline.period() * fraction))
        else {
            continue;
        };
        if shared.is_empty() || shared.contains(&face) {
            return Ok(face);
        }
    }
    for stated in [start, end].into_iter().flatten() {
        if let Ok(face) = attachment_face(stated, compiled)
            && shared.contains(&face)
        {
            return Ok(face);
        }
    }
    match shared.as_slice() {
        [face] => Ok(*face),
        [] => Err("Open curve must lie in a bounded face".into()),
        _ => Err("Draw this curve inside the subdomain it belongs to".into()),
    }
}

pub(super) fn attachment_face(
    target: TopologyAttachment,
    compiled: &CompiledTopologyScene,
) -> Result<FaceId, String> {
    match target {
        TopologyAttachment::Boundary(anchor) => anchor
            .resolve(&compiled.topology)
            .map_err(|issue| issue.to_string()),
        TopologyAttachment::Junction { vertex, face } => {
            let incident = compiled.topology.vertices.iter().any(|candidate| {
                candidate.authored == Some(vertex)
                    && candidate.traces.iter().any(|trace| trace.face == face)
            });
            if incident
                && compiled
                    .assignments
                    .iter()
                    .any(|assignment| assignment.face == face)
            {
                Ok(face)
            } else {
                Err("Selected junction sector no longer exists".into())
            }
        }
        TopologyAttachment::Breakpoint { curve, node, side } => {
            let target = compiled
                .geometry
                .curve(curve)
                .ok_or("Attachment curve no longer exists")?;
            let span = breakpoint_span(target, node)?;
            let [a, b] = target
                .spline
                .span_bounds(span)
                .ok_or("Attachment breakpoint no longer exists")?;
            // The node owns no vertex, so the face beside the span starting at
            // it is the face beside the node.
            FaceAnchor::Curve {
                curve,
                span: target.spans[span].id,
                side,
                parameter: (a + b) * 0.5,
            }
            .resolve(&compiled.topology)
            .map_err(|issue| issue.to_string())
        }
        TopologyAttachment::LooseEnd { curve, endpoint } => {
            let target = compiled
                .geometry
                .curve(curve)
                .ok_or("Attachment curve no longer exists")?;
            let node = loose_end_node(target, endpoint)?;
            // A free tip is a slit inside one face: the end span sees that face
            // on both sides, so either side of its compiled edge names it.
            let span = if node == 0 {
                target.spans[0].id
            } else {
                target.spans[target.spans.len() - 1].id
            };
            compiled
                .topology
                .edges
                .iter()
                .find(|edge| edge.source == CompiledEdgeSource::Curve(span))
                .map(|edge| edge.left)
                .or_else(|| {
                    let point = target.spline.node_point(node)?;
                    compiled.topology.face_at(point)
                })
                .ok_or("Loose end no longer lies in a face".into())
        }
    }
}

/// The span that starts at an interior breakpoint, or why the node is not one.
/// Every node of a closed curve qualifies; an open curve's ends do not.
/// `target` with a breakpoint's node index moved past the spans `splits`
/// inserted ahead of it on its curve, so that it names the node it was
/// clicked on after those splits; a split's inserted span sits at the index
/// of the node it added. Any other attachment is returned as it is.
fn breakpoint_after_splits(
    geometry: &TopologyGeometry,
    target: TopologyAttachment,
    splits: &[TopologySpanSplit],
) -> TopologyAttachment {
    let TopologyAttachment::Breakpoint { curve, node, side } = target else {
        return target;
    };
    let Some(target_curve) = geometry.curve(curve) else {
        return target;
    };
    let mut node = node;
    for split in splits.iter().filter(|split| split.curve == curve) {
        if let Some(position) = target_curve
            .spans
            .iter()
            .position(|span| span.id == split.inserted)
            && position <= node
        {
            node += 1;
        }
    }
    TopologyAttachment::Breakpoint { curve, node, side }
}

/// The node index of a free end of an open curve, or why it is not one.
pub(super) fn loose_end_node(curve: &TopologyCurve, endpoint: usize) -> Result<usize, String> {
    if !curve.spline.is_open() || !matches!(endpoint, 0 | 1) {
        return Err("Choose the start or end of an open curve".into());
    }
    let node = if endpoint == 0 {
        0
    } else {
        curve.nodes.len() - 1
    };
    if curve.nodes[node].vertex.is_some() {
        return Err("Endpoint is already attached".into());
    }
    Ok(node)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    #[test]
    fn closed_subdomain_and_hole_are_atomic_history_commands() {
        let mut editor = TopologyEditor::default();
        let original = editor.document.model.clone();
        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.35, 0.0), 0.2),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.draft.regions.len(), 2);
        assert_eq!(editor.history_len(), (1, 0));

        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.35, 0.0), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.compiled_accepted.plan.domains.len(), 2);
        assert_eq!(editor.history_len(), (2, 0));
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.geometry.curves.len(), 1);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model, original);
    }

    #[test]
    fn free_baffle_is_valid_and_keeps_both_trace_sides() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_boundary_baffle(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.5, 0.0),
                    Point2::new(0.0, 0.2),
                    Point2::new(0.5, 0.0),
                ])
                .unwrap(),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let sides = editor
            .compiled_accepted
            .plan
            .boundaries
            .iter()
            .filter_map(|boundary| match boundary.source {
                PlannedBoundarySource::Curve {
                    curve: candidate,
                    side,
                    ..
                } if candidate == curve => Some(side),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(
            sides,
            BTreeSet::from([CurveTraceSide::Left, CurveTraceSide::Right])
        );
        assert_eq!(editor.history_len(), (1, 0));
    }

    #[test]
    fn outer_to_outer_separator_splits_and_assigns_one_new_region_atomically() {
        let mut editor = TopologyEditor::default();
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, -0.8),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, 0.8),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(outer(OuterSide::Bottom, 0.5)),
                Some(outer(OuterSide::Top, 0.5)),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.draft.regions.len(), 2);
        assert_eq!(editor.compiled_accepted.plan.domains.len(), 2);
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == edit.curve)
            .unwrap();
        assert!(curve.nodes.first().unwrap().vertex.is_some());
        assert!(curve.nodes.last().unwrap().vertex.is_some());
        assert!(
            curve
                .spans
                .iter()
                .all(|span| span.behavior == SpanBehavior::Transmitting)
        );
        assert_eq!(editor.history_len(), (1, 0));
    }

    #[test]
    fn separator_can_split_an_inner_face_between_two_curve_attachments() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.55),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let loop_curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == loop_id)
            .unwrap();
        let make_target = |span_index: usize| {
            let span = loop_curve.spans[span_index].id;
            let [a, b] = loop_curve.spline.span_bounds(span_index).unwrap();
            let parameter = (a + b) * 0.5;
            let side = [CurveTraceSide::Left, CurveTraceSide::Right]
                .into_iter()
                .find(|side| {
                    FaceAnchor::Curve {
                        curve: loop_id,
                        span,
                        side: *side,
                        parameter,
                    }
                    .resolve(&editor.compiled_accepted.topology)
                    .is_ok_and(|face| {
                        editor
                            .compiled_accepted
                            .assignments
                            .iter()
                            .any(|assignment| {
                                assignment.face == face
                                    && assignment.region != Some(BACKGROUND_REGION)
                            })
                    })
                })
                .unwrap();
            (
                evaluate_curve(loop_curve, parameter),
                TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: loop_id,
                    span,
                    side,
                    parameter,
                }),
            )
        };
        let (start_point, start) = make_target(0);
        let (end_point, end) = make_target(4);
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![start_point, Point2::default(), end_point]).unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(start),
                Some(end),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(edit.span_splits.len(), 2);
        assert_eq!(editor.document.model.draft.regions.len(), 3);
        assert_eq!(editor.compiled_accepted.plan.domains.len(), 3);
    }

    /// Which face an open curve belongs to is read from the curve, not from the
    /// side of a boundary a click happened to land on. A baffle bridging two
    /// loops is drawn in the background however the two clicks were reported.
    #[test]
    fn a_bridge_between_two_loops_ignores_the_side_the_clicks_reported() {
        for (first_inside, second_inside) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut editor = TopologyEditor::default();
            let left = subdomain_ring(&mut editor, Point2::new(-0.5, 0.0), 0.25);
            let right = subdomain_ring(&mut editor, Point2::new(0.5, 0.0), 0.25);
            // Span 0 of the left ring and span 4 of the right one face each
            // other across the gap, so the straight path between them stays in
            // the background whatever the anchors say.
            let facing = |editor: &TopologyEditor, curve: CurveId, background: bool| {
                (0..8)
                    .map(|index| span_anchor(editor, curve, index, background))
                    .max_by(|a, b| {
                        let toward = |point: Point2| {
                            if curve == left { point.x } else { -point.x }
                        };
                        toward(a.0).total_cmp(&toward(b.0))
                    })
                    .unwrap()
            };
            let (start_point, start) = facing(&editor, left, !first_inside);
            let (end_point, end) = facing(&editor, right, !second_inside);
            let edit = editor
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![start_point, end_point]).unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    Some(start),
                    Some(end),
                )
                .unwrap_or_else(|error| panic!("inside {first_inside}/{second_inside}: {error}"));
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            let bridge = editor
                .document
                .model
                .draft
                .geometry
                .curve(edit.curve)
                .expect("the bridge");
            assert!(
                bridge.nodes.first().unwrap().vertex.is_some()
                    && bridge.nodes.last().unwrap().vertex.is_some(),
                "both ends are attached"
            );
            // The bridge joins the two loops without enclosing anything.
            assert_eq!(editor.document.model.draft.regions.len(), 3);
        }
    }

    /// The other direction: a chord drawn through a loop's interior belongs to
    /// the interior even when both clicks reported the outside. A baffle there
    /// cuts the subdomain in two, and the daughter face inherits the material
    /// of the subdomain the curve was drawn in - not of the background the
    /// clicks happened to name.
    #[test]
    fn a_chord_drawn_inside_splits_the_inside_whatever_the_clicks_reported() {
        for stated_background in [false, true] {
            let mut editor = TopologyEditor::default();
            let ring = subdomain_ring(&mut editor, Point2::new(0.03, 0.05), 0.45);
            let inner_material = editor.add_material().unwrap();
            let inner_region = editor
                .document
                .model
                .draft
                .regions
                .iter()
                .map(|region| region.id)
                .find(|region| *region != BACKGROUND_REGION)
                .expect("the ring's own region");
            editor
                .set_region_material(inner_region, inner_material)
                .unwrap();
            settle(&mut editor);

            let (start_point, start) = span_anchor(&editor, ring, 0, stated_background);
            let (end_point, end) = span_anchor(&editor, ring, 4, stated_background);
            editor
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![
                        start_point,
                        Point2::new(0.03, 0.05),
                        end_point,
                    ])
                    .unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    Some(start),
                    Some(end),
                )
                .unwrap_or_else(|error| panic!("stated background {stated_background}: {error}"));
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

            let daughter = editor
                .document
                .model
                .draft
                .regions
                .iter()
                .find(|region| region.id != BACKGROUND_REGION && region.id != inner_region)
                .unwrap_or_else(|| panic!("stated background {stated_background}: no new region"));
            assert_eq!(
                daughter.material, inner_material,
                "stated background {stated_background}: the daughter belongs to the subdomain \
                 the chord was drawn in"
            );
        }
    }

    /// Drawing from a curve's loose end round onto its own middle works in both
    /// directions. The middle attachment splits a span of that same curve, and
    /// the loose end is behind the split, so its node index moves: reading it
    /// before the split made one of the two directions refuse with a message
    /// about welding at an end, which is exactly what the gesture was doing.
    #[test]
    fn a_curve_may_be_drawn_onto_itself_from_either_end() {
        for loose_first in [false, true] {
            let mut editor = TopologyEditor::default();
            let stem = editor
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![
                        Point2::new(-0.61, 0.33),
                        Point2::new(-0.23, 0.19),
                        Point2::new(0.17, 0.07),
                        Point2::new(0.59, -0.11),
                    ])
                    .unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    None,
                    None,
                )
                .unwrap()
                .curve;
            settle(&mut editor);
            let interior = {
                let owner = editor.document.model.draft.geometry.curve(stem).unwrap();
                let span = owner.spans[1].id;
                let [a, b] = owner.spline.span_bounds(1).unwrap();
                let parameter = (a + b) * 0.5;
                (
                    evaluate_curve(owner, parameter),
                    TopologyAttachment::Boundary(FaceAnchor::Curve {
                        curve: stem,
                        span,
                        side: CurveTraceSide::Left,
                        parameter,
                    }),
                )
            };
            let tip = {
                let owner = editor.document.model.draft.geometry.curve(stem).unwrap();
                let last = owner.spline.node_count() - 1;
                owner.spline.node_point(last).unwrap()
            };
            let loose = TopologyAttachment::LooseEnd {
                curve: stem,
                endpoint: 1,
            };
            let around = [
                Point2::new(interior.0.x + 0.11, interior.0.y - 0.62),
                Point2::new(0.53, -0.71),
                Point2::new(0.67, -0.29),
            ];
            let (points, start, end) = if loose_first {
                (
                    [tip]
                        .into_iter()
                        .chain(around.into_iter().rev())
                        .chain([interior.0])
                        .collect::<Vec<_>>(),
                    Some(loose),
                    Some(interior.1),
                )
            } else {
                (
                    [interior.0]
                        .into_iter()
                        .chain(around)
                        .chain([tip])
                        .collect::<Vec<_>>(),
                    Some(interior.1),
                    Some(loose),
                )
            };
            let edit = editor
                .create_open_curve(
                    OpenCubicSpline::polyline(points).unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    start,
                    end,
                )
                .unwrap_or_else(|error| panic!("loose end first {loose_first}: {error}"));
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            let joined = editor
                .document
                .model
                .draft
                .geometry
                .curve(edit.curve)
                .expect("the two curves became one");
            let pinch = joined
                .nodes
                .iter()
                .filter_map(|node| node.vertex)
                .collect::<BTreeSet<_>>();
            assert_eq!(
                pinch.len(),
                1,
                "loose end first {loose_first}: the curve meets itself at one vertex"
            );
            assert_eq!(
                editor.document.model.draft.geometry.curves.len(),
                1,
                "loose end first {loose_first}: the drawn curve dissolved into the stem"
            );
        }
    }

    /// A separator that meets nothing divides nothing, which is a state worth
    /// holding: a wall switched off without being deleted, or a separator drawn
    /// before it is attached. The material chosen while drawing it goes unused,
    /// because there is no new face to give it to.
    #[test]
    fn a_separator_may_be_drawn_with_free_ends() {
        let mut editor = TopologyEditor::default();
        let unused_material = editor.add_material().unwrap();
        settle(&mut editor);
        let regions_before = editor.document.model.draft.regions.len();
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.41, 0.13),
                    Point2::new(0.02, -0.07),
                    Point2::new(0.37, -0.19),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: unused_material,
                },
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let drawn = editor
            .document
            .model
            .draft
            .geometry
            .curve(separator)
            .expect("the separator");
        assert!(
            drawn
                .spans
                .iter()
                .all(|span| span.behavior == SpanBehavior::Transmitting),
            "it transmits"
        );
        assert!(
            drawn.nodes.iter().all(|node| node.vertex.is_none()),
            "both ends stay free"
        );
        assert_eq!(
            editor.document.model.draft.regions.len(),
            regions_before,
            "dividing nothing creates no region"
        );
        assert_eq!(
            editor.compiled_accepted.topology.faces.len(),
            1,
            "the domain is still one face"
        );
    }

    /// A region-local profile is unusable if its frame starts at the world
    /// origin while the region sits somewhere else: a subdomain of a new
    /// material starts centred on its own face.
    #[test]
    fn a_new_subdomain_frame_starts_inside_its_own_face() {
        let mut editor = TopologyEditor::default();
        let material = editor.add_material().unwrap();
        settle(&mut editor);
        let centre = Point2::new(-0.42, 0.31);
        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(centre, 0.18),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.id != BACKGROUND_REGION)
            .expect("the subdomain allocated a region");
        assert!(
            (region.frame.origin - centre).norm() < 0.02,
            "frame started at {:?} instead of the face centre {centre:?}",
            region.frame.origin
        );
        assert_eq!(region.frame.angle_radians, 0.0);
        assert_eq!(
            region.frame.attachment,
            MaterialFrameAttachment::FollowRegion
        );

        // The background keeps the frame it was authored with.
        let background = editor
            .document
            .model
            .draft
            .region(BACKGROUND_REGION)
            .unwrap();
        assert_eq!(background.frame.origin, Point2::default());
    }

    /// A separator's new daughter of a new material should centre on the
    /// face it actually owns, not on the whole parent.
    #[test]
    fn a_separator_daughter_frame_starts_inside_its_own_face() {
        let mut editor = TopologyEditor::default();
        let material = editor.add_material().unwrap();
        settle(&mut editor);
        let start = TopologyAttachment::Boundary(FaceAnchor::Outer {
            side: OuterSide::Bottom,
            fraction: 0.5,
        });
        let end = TopologyAttachment::Boundary(FaceAnchor::Outer {
            side: OuterSide::Top,
            fraction: 0.5,
        });
        let domain = editor.document.model.draft.geometry.domain;
        editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, domain.min_y),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, domain.max_y),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material },
                Some(start),
                Some(end),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let daughter = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.id != BACKGROUND_REGION)
            .expect("the separator allocated a region");
        assert!(
            daughter.frame.origin.x.abs() > 0.2,
            "the daughter frame stayed on the separator at {:?}",
            daughter.frame.origin
        );
        assert!(daughter.frame.origin.y.abs() < 0.05);
    }

    /// ED-4 of the 2026-10-20 review: an open curve drawn from a loose end
    /// back to the same loose end took the join's closing branch and left a
    /// loop of neither the drawn nor the original shape, or was refused as
    /// "Both curve ends must be free to close the loop"; `weld_endpoint`
    /// already refuses the same end in its own words. The model is untouched.
    #[test]
    fn drawing_from_a_loose_end_back_to_itself_is_refused() {
        let mut editor = TopologyEditor::default();
        let (a, _) = two_baffles(&mut editor);
        let before = editor.document.model.draft.clone();
        let history = editor.history_len();
        let refusal = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.1, 0.0),
                    Point2::new(0.2, 0.2),
                    Point2::new(-0.05, 0.05),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::LooseEnd {
                    curve: a,
                    endpoint: 1,
                }),
                Some(TopologyAttachment::LooseEnd {
                    curve: a,
                    endpoint: 1,
                }),
            )
            .unwrap_err();
        assert_eq!(refusal, "Choose a different end to weld to");
        assert_eq!(editor.document.model.draft, before);
        assert_eq!(editor.history_len(), history);
    }

    /// Drawing from one loose end to another dissolves the new curve into the
    /// existing ones and the start-side curve keeps its identity; both ends on
    /// the same curve close it into a loop.
    #[test]
    fn drawing_between_loose_ends_welds_the_curves() {
        let mut editor = TopologyEditor::default();
        let (a, b) = two_baffles(&mut editor);
        let a_spans = span_ids(&editor, a);
        let b_spans = span_ids(&editor, b);
        let history = editor.history_len().0;
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(-0.1, 0.0), Point2::new(0.1, 0.3)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::LooseEnd {
                    curve: a,
                    endpoint: 1,
                }),
                Some(TopologyAttachment::LooseEnd {
                    curve: b,
                    endpoint: 0,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(edit.curve, a);
        assert_eq!(editor.document.model.draft.geometry.curves.len(), 1);
        let spans = span_ids(&editor, a);
        assert_eq!(spans.len(), 5);
        assert_eq!(&spans[..2], &a_spans[..]);
        assert_eq!(&spans[3..], &b_spans[..]);
        assert_eq!(editor.history_len().0, history + 1);

        let mut editor = TopologyEditor::default();
        let angle = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.3, -0.3),
                    Point2::new(0.3, -0.3),
                    Point2::new(0.3, 0.3),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.3, 0.3), Point2::new(-0.3, -0.3)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::LooseEnd {
                    curve: angle,
                    endpoint: 1,
                }),
                Some(TopologyAttachment::LooseEnd {
                    curve: angle,
                    endpoint: 0,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(edit.curve, angle);
        let geometry = &editor.document.model.draft.geometry;
        assert_eq!(geometry.curves.len(), 1);
        assert!(!geometry.curve(angle).unwrap().spline.is_open());
        assert_eq!(span_ids(&editor, angle).len(), 3);
        assert_eq!(editor.document.model.draft.regions.len(), 2);
    }
}
