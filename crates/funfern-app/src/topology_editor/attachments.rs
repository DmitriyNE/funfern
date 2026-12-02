//! Landing a curve's end on what it was dropped on: an existing vertex, a
//! node of a curve, a point inside a span, or the outer wall, and carrying
//! what depended on a span that landing splits.

use super::*;

impl TopologyEditor {
    pub(super) fn materialize_attachment(
        &mut self,
        scene: &mut TopologyScene,
        probes: &mut [TopologyProbeDefinition],
        target: TopologyAttachment,
        splits: &mut Vec<TopologySpanSplit>,
    ) -> Result<(TopologyVertexId, Point2), String> {
        match target {
            TopologyAttachment::Junction { vertex, .. } => {
                if !scene
                    .geometry
                    .vertices
                    .iter()
                    .any(|candidate| candidate.id == vertex)
                {
                    let restored = self
                        .document
                        .model
                        .accepted
                        .geometry
                        .vertices
                        .iter()
                        .find(|candidate| candidate.id == vertex)
                        .copied()
                        .ok_or("Junction no longer exists")?;
                    scene.geometry.vertices.push(restored);
                    scene.geometry.vertices.sort_by_key(|vertex| vertex.id);
                }
                let point = scene
                    .geometry
                    .vertices
                    .iter()
                    .find(|candidate| candidate.id == vertex)
                    .and_then(|vertex| vertex.point(scene.geometry.domain))
                    .ok_or("Junction no longer exists")?;
                Ok((vertex, point))
            }
            TopologyAttachment::Boundary(FaceAnchor::Outer { side, fraction }) => {
                let point = outer_attachment_point(scene.geometry.domain, side, fraction)?;
                if let Some(vertex) = scene.geometry.vertices.iter().find(|vertex| {
                    matches!(
                        vertex.location,
                        TopologyVertexLocation::Outer {
                            side: candidate_side,
                            fraction: candidate_fraction,
                        } if candidate_side == side
                            && (candidate_fraction - fraction).abs() <= 1.0e-12
                    )
                }) {
                    return Ok((vertex.id, point));
                }
                let vertex = self.allocate_vertex()?;
                scene.geometry.vertices.push(TopologyVertex {
                    id: vertex,
                    location: TopologyVertexLocation::Outer { side, fraction },
                });
                remap_outer_anchor_dependencies(scene, side, fraction);
                Ok((vertex, point))
            }
            TopologyAttachment::LooseEnd { .. } => {
                Err("Loose ends are welded, not attached to a vertex".into())
            }
            TopologyAttachment::Breakpoint { curve, node, .. } => {
                let curve_index = scene
                    .geometry
                    .curves
                    .iter()
                    .position(|candidate| candidate.id == curve)
                    .ok_or("Attachment curve no longer exists")?;
                let target = &scene.geometry.curves[curve_index];
                breakpoint_span(target, node)?;
                if let Some(vertex) = target.nodes[node].vertex {
                    let point = scene
                        .geometry
                        .vertices
                        .iter()
                        .find(|candidate| candidate.id == vertex)
                        .and_then(|vertex| vertex.point(scene.geometry.domain))
                        .ok_or("Junction no longer exists")?;
                    return Ok((vertex, point));
                }
                self.attach_vertex_to_node(scene, curve_index, node)
            }
            TopologyAttachment::Boundary(FaceAnchor::Curve {
                curve, parameter, ..
            }) => {
                let curve_index = scene
                    .geometry
                    .curves
                    .iter()
                    .position(|candidate| candidate.id == curve)
                    .ok_or("Attachment curve no longer exists")?;
                if let Some((vertex, point)) = existing_curve_vertex(
                    &scene.geometry.curves[curve_index],
                    &scene.geometry,
                    parameter,
                ) {
                    return Ok((vertex, point));
                }
                // A breakpoint that owns no vertex yet — an earlier weld's seam,
                // say — becomes the junction itself: raised to a corner, no span
                // inserted. A free tip is a loose end and welds instead.
                if let Some(node) =
                    vertexless_node_at(&scene.geometry.curves[curve_index], parameter)
                {
                    let target = &scene.geometry.curves[curve_index];
                    if target.spline.is_open() && (node == 0 || node + 1 == target.nodes.len()) {
                        return Err("That is a loose end; weld to it instead".into());
                    }
                    return self.attach_vertex_to_node(scene, curve_index, node);
                }
                let point = evaluate_curve(&scene.geometry.curves[curve_index], parameter);
                let span_index = containing_span(&scene.geometry.curves[curve_index], parameter)
                    .ok_or("Attachment point is no longer inside a curve span")?;
                let original = scene.geometry.curves[curve_index].spans[span_index].id;
                let vertex = self.allocate_vertex()?;
                let inserted = self.allocate_span_id()?;
                let insertion = scene.geometry.curves[curve_index]
                    .insert_topology_vertex(parameter, vertex, inserted)
                    .map_err(|error| error.to_string())?;
                if !insertion.inserted_span {
                    return Err("Attachment point must be inside a curve span".into());
                }
                scene.geometry.vertices.push(TopologyVertex {
                    id: vertex,
                    location: TopologyVertexLocation::Interior(point),
                });
                remap_split_dependencies(scene, probes, curve, original, inserted, parameter);
                splits.push(TopologySpanSplit {
                    curve,
                    original,
                    inserted,
                    parameter,
                });
                Ok((vertex, point))
            }
        }
    }

    /// Makes an interior breakpoint that owns no vertex into a junction: raised
    /// to a corner without moving the curve, then bound to a fresh vertex.
    fn attach_vertex_to_node(
        &mut self,
        scene: &mut TopologyScene,
        curve_index: usize,
        node: usize,
    ) -> Result<(TopologyVertexId, Point2), String> {
        let target = &mut scene.geometry.curves[curve_index];
        let point = target
            .spline
            .node_point(node)
            .ok_or("Attachment breakpoint no longer exists")?;
        let vertex = self.allocate_vertex()?;
        match &mut target.spline {
            CurveSpline::Open(spline) => {
                while spline
                    .continuity(node)
                    .is_some_and(|continuity| continuity > 0)
                {
                    spline
                        .increase_multiplicity(node)
                        .map_err(|error| error.to_string())?;
                }
            }
            CurveSpline::Closed(spline) => {
                while spline
                    .continuity(node)
                    .is_some_and(|continuity| continuity > 0)
                {
                    spline
                        .increase_multiplicity(node)
                        .map_err(|error| error.to_string())?;
                }
            }
        }
        target.nodes[node].vertex = Some(vertex);
        scene.geometry.vertices.push(TopologyVertex {
            id: vertex,
            location: TopologyVertexLocation::Interior(point),
        });
        Ok((vertex, point))
    }
}

pub(super) fn breakpoint_span(curve: &TopologyCurve, node: usize) -> Result<usize, String> {
    if node >= curve.nodes.len()
        || (curve.spline.is_open() && (node == 0 || node + 1 == curve.nodes.len()))
    {
        return Err("Choose an interior breakpoint".into());
    }
    Ok(node)
}

pub(super) fn evaluate_curve(curve: &TopologyCurve, parameter: f64) -> Point2 {
    match &curve.spline {
        CurveSpline::Closed(spline) => spline.evaluate(parameter),
        CurveSpline::Open(spline) => spline.evaluate(parameter),
    }
}

pub(super) fn containing_span(curve: &TopologyCurve, parameter: f64) -> Option<usize> {
    curve.spans.iter().enumerate().find_map(|(index, _)| {
        let [a, b] = curve.spline.span_bounds(index)?;
        let tolerance = (b - a).abs().max(1.0) * 1.0e-10;
        (parameter > a.min(b) + tolerance && parameter < a.max(b) - tolerance).then_some(index)
    })
}

/// The node sitting at `parameter` that owns no vertex yet, if any.
fn vertexless_node_at(curve: &TopologyCurve, parameter: f64) -> Option<usize> {
    let tolerance = curve_period(&curve.spline).max(1.0) * 1.0e-10;
    curve.nodes.iter().enumerate().find_map(|(index, node)| {
        let node_parameter = curve.spline.node_parameter(index)?;
        (node.vertex.is_none() && parameter_distance(curve, node_parameter, parameter) <= tolerance)
            .then_some(index)
    })
}

/// Distance between two parameters on one curve. A closed curve's seam is node
/// zero, which the last span reaches again at the period, so the comparison has
/// to wrap or every lookup at the seam misses.
fn parameter_distance(curve: &TopologyCurve, left: f64, right: f64) -> f64 {
    let period = curve_period(&curve.spline);
    let distance = (left - right).abs();
    if curve.spline.is_open() {
        distance
    } else {
        distance.min(period - distance)
    }
}

fn existing_curve_vertex(
    curve: &TopologyCurve,
    geometry: &TopologyGeometry,
    parameter: f64,
) -> Option<(TopologyVertexId, Point2)> {
    let tolerance = curve_period(&curve.spline).max(1.0) * 1.0e-10;
    curve.nodes.iter().enumerate().find_map(|(index, node)| {
        let node_parameter = curve.spline.node_parameter(index)?;
        if parameter_distance(curve, node_parameter, parameter) > tolerance {
            return None;
        }
        let vertex = node.vertex?;
        let point = geometry
            .vertices
            .iter()
            .find(|candidate| candidate.id == vertex)?
            .point(geometry.domain)?;
        Some((vertex, point))
    })
}

pub(super) fn curve_period(spline: &CurveSpline) -> f64 {
    match spline {
        CurveSpline::Closed(spline) => spline.period(),
        CurveSpline::Open(spline) => spline.period(),
    }
}

pub(super) fn remap_split_dependencies(
    scene: &mut TopologyScene,
    probes: &mut [TopologyProbeDefinition],
    curve_id: CurveId,
    original: CurveSpanId,
    inserted: CurveSpanId,
    parameter: f64,
) {
    let Some(curve) = scene
        .geometry
        .curves
        .iter()
        .find(|curve| curve.id == curve_id)
    else {
        return;
    };
    for assignment in &mut scene.face_assignments {
        let FaceAnchor::Curve {
            curve: anchor_curve,
            span,
            parameter: anchor_parameter,
            ..
        } = &mut assignment.anchor
        else {
            continue;
        };
        if *anchor_curve != curve_id || *span != original {
            continue;
        }
        if let Some(index) = containing_span(curve, *anchor_parameter) {
            *span = curve.spans[index].id;
        } else if (*anchor_parameter - parameter).abs() <= 1.0e-10
            && let Some(index) = curve.spans.iter().position(|span| span.id == original)
            && let Some([a, b]) = curve.spline.span_bounds(index)
        {
            *anchor_parameter = (a + b) * 0.5;
        }
    }

    let mut pieces = [original, inserted];
    pieces.sort_by_key(|span| {
        curve
            .spans
            .iter()
            .position(|candidate| candidate.id == *span)
            .unwrap_or(usize::MAX)
    });
    for probe in probes {
        let TopologyProbeTarget::Boundary(target) = &mut probe.target else {
            continue;
        };
        if target.curve != curve_id || !target.spans.contains(&original) {
            continue;
        }
        let mut remapped = Vec::with_capacity(target.spans.len() + 1);
        for span in &target.spans {
            if *span == original {
                remapped.extend(pieces);
            } else {
                remapped.push(*span);
            }
        }
        target.spans = remapped;
    }
}

fn remap_outer_anchor_dependencies(scene: &mut TopologyScene, side: OuterSide, fraction: f64) {
    let mut breakpoints = scene
        .geometry
        .vertices
        .iter()
        .filter_map(|vertex| match vertex.location {
            TopologyVertexLocation::Outer {
                side: candidate,
                fraction,
            } if candidate == side => Some(fraction),
            _ => None,
        })
        .chain([0.0, 1.0])
        .collect::<Vec<_>>();
    breakpoints.sort_by(f64::total_cmp);
    breakpoints.dedup_by(|left, right| (*left - *right).abs() <= 1.0e-12);
    let previous = breakpoints
        .iter()
        .copied()
        .rfind(|candidate| *candidate < fraction - 1.0e-12);
    let next = breakpoints
        .iter()
        .copied()
        .find(|candidate| *candidate > fraction + 1.0e-12);
    let replacement = previous
        .map(|previous| (previous + fraction) * 0.5)
        .or_else(|| next.map(|next| (fraction + next) * 0.5));
    let Some(replacement) = replacement else {
        return;
    };
    for assignment in &mut scene.face_assignments {
        if let FaceAnchor::Outer {
            side: anchor_side,
            fraction: anchor_fraction,
        } = &mut assignment.anchor
            && *anchor_side == side
            && (*anchor_fraction - fraction).abs() <= 1.0e-12
        {
            *anchor_fraction = replacement;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// ED-2 of the 2026-10-20 review: the start's attachment can split a
    /// span of the curve the end attaches to by breakpoint, and every node
    /// past the split shifts by one, while the breakpoint still named its
    /// node by the old index. Drawn from the rim between dots 0 and 1 to
    /// dot 3 of a rounded loop, the end landed on the old dot 2.
    #[test]
    fn a_breakpoint_end_lands_on_its_dot_after_the_starts_span_split() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.25),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curve(loop_id)
            .unwrap()
            .clone();
        let original = curve.spans[0].id;
        let [a, b] = curve.spline.span_bounds(0).unwrap();
        let parameter = (a + b) * 0.5;
        let start = evaluate_curve(&curve, parameter);
        let dot = curve.spline.node_point(3).unwrap();
        let background = FaceAnchor::Outer {
            side: OuterSide::Right,
            fraction: 0.5,
        }
        .resolve(&editor.compiled_accepted.topology)
        .unwrap();
        // The side facing the disk: the chord runs inside it.
        let side = [CurveTraceSide::Left, CurveTraceSide::Right]
            .into_iter()
            .find(|side| {
                FaceAnchor::Curve {
                    curve: loop_id,
                    span: original,
                    side: *side,
                    parameter,
                }
                .resolve(&editor.compiled_accepted.topology)
                .is_ok_and(|face| face != background)
            })
            .unwrap();
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![start, dot]).unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: loop_id,
                    span: original,
                    side,
                    parameter,
                })),
                Some(TopologyAttachment::Breakpoint {
                    curve: loop_id,
                    node: 3,
                    side,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(edit.span_splits.len(), 1, "the start split a span");
        let geometry = &editor.document.model.draft.geometry;
        let drawn = geometry.curve(edit.curve).unwrap();
        assert!(drawn.spline.is_open(), "the drawn curve is no loop");
        let end = drawn
            .nodes
            .last()
            .unwrap()
            .vertex
            .expect("the end is a junction");
        let landed = geometry
            .vertices
            .iter()
            .find(|vertex| vertex.id == end)
            .and_then(|vertex| vertex.point(geometry.domain))
            .unwrap();
        assert!(
            (landed - dot).norm() < 1.0e-9,
            "the end landed at {landed:?}, dot 3 is at {dot:?}"
        );
    }

    #[test]
    fn curve_interior_attachment_remaps_face_anchor_and_boundary_probe() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.25),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == loop_id)
            .unwrap();
        let original = curve.spans[0].id;
        let [a, b] = curve.spline.span_bounds(0).unwrap();
        let parameter = (a + b) * 0.5;
        let point = evaluate_curve(curve, parameter);
        let background_face = FaceAnchor::Outer {
            side: OuterSide::Right,
            fraction: 0.5,
        }
        .resolve(&editor.compiled_accepted.topology)
        .unwrap();
        let side = [CurveTraceSide::Left, CurveTraceSide::Right]
            .into_iter()
            .find(|side| {
                FaceAnchor::Curve {
                    curve: loop_id,
                    span: original,
                    side: *side,
                    parameter,
                }
                .resolve(&editor.compiled_accepted.topology)
                .is_ok_and(|face| face == background_face)
            })
            .unwrap();
        editor.document.model.probes.push(TopologyProbeDefinition {
            id: ProbeId(1),
            name: "loop trace".into(),
            color: [91, 220, 194],
            enabled: true,
            target: TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                curve: loop_id,
                spans: vec![original],
                side,
                reversed: false,
                preset: ProbeSamplingPreset::Medium,
            }),
        });
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![point, Point2::new(0.65, point.y + 0.1)]).unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: loop_id,
                    span: original,
                    side,
                    parameter,
                })),
                None,
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(edit.span_splits.len(), 1);
        let target = match &editor.document.model.probes[0].target {
            TopologyProbeTarget::Boundary(target) => target,
            _ => unreachable!(),
        };
        assert_eq!(target.spans.len(), 2);
        assert!(target.spans.contains(&original));
        assert!(target.spans.contains(&edit.span_splits[0].inserted));
        for assignment in &editor.document.model.draft.face_assignments {
            assignment
                .anchor
                .resolve(&editor.compiled_accepted.topology)
                .unwrap();
        }
    }

    #[test]
    fn existing_junction_accepts_a_new_baffle_arm() {
        let mut editor = TopologyEditor::default();
        let separator = editor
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
        let divider = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == separator.curve)
            .unwrap();
        let vertex = divider.nodes[0].vertex.unwrap();
        let face = editor
            .compiled_accepted
            .topology
            .face_at(Point2::new(-0.1, -0.9))
            .unwrap();
        let baffle = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.0, -1.0), Point2::new(-0.35, -0.65)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(TopologyAttachment::Junction { vertex, face }),
                None,
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == baffle.curve)
            .unwrap();
        assert_eq!(curve.nodes[0].vertex, Some(vertex));
    }

    /// A welded loop's seam is node zero, which the last span reaches at the
    /// period rather than at zero. Attaching there is a junction like any other.
    #[test]
    fn a_curve_attaches_to_a_closed_curves_seam() {
        let mut editor = TopologyEditor::default();
        let ring = editor
            .create_open_curve(
                OpenCubicSpline::new(
                    vec![
                        Point2::new(-0.2, 0.0),
                        Point2::new(-0.5, 0.6),
                        Point2::new(0.5, 0.6),
                        Point2::new(0.3, 0.1),
                        Point2::new(0.2, 0.0),
                    ],
                    vec![1.0, 1.0],
                )
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        editor
            .weld_for_test(
                ring,
                1,
                TopologyAttachment::LooseEnd {
                    curve: ring,
                    endpoint: 0,
                },
            )
            .unwrap();
        settle(&mut editor);
        let closed = editor.document.model.draft.geometry.curve(ring).unwrap();
        assert!(!closed.spline.is_open());
        assert!(
            closed.nodes[0].vertex.is_none(),
            "the seam carries no junction yet"
        );
        let seam = closed.spline.node_point(0).unwrap();
        let span = closed.spans[0].id;

        // Reach the seam from the span that ends there, at the period.
        let period = match &closed.spline {
            CurveSpline::Closed(spline) => spline.period(),
            CurveSpline::Open(spline) => spline.period(),
        };
        let last = closed.spans[closed.spans.len() - 1].id;
        for (name, target_span, parameter) in [
            ("from the first span", span, 0.0),
            ("from the last span", last, period),
        ] {
            let mut trial = TopologyEditor::from_document(editor.document.clone()).unwrap();
            settle(&mut trial);
            let side = [CurveTraceSide::Left, CurveTraceSide::Right]
                .into_iter()
                .find(|side| {
                    FaceAnchor::Curve {
                        curve: ring,
                        span: target_span,
                        side: *side,
                        parameter,
                    }
                    .resolve(&trial.compiled_accepted.topology)
                    .is_ok()
                })
                .unwrap_or_else(|| panic!("{name}: neither side resolves"));
            trial
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![seam, Point2::new(seam.x, seam.y - 0.4)])
                        .unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    Some(TopologyAttachment::Boundary(FaceAnchor::Curve {
                        curve: ring,
                        span: target_span,
                        side,
                        parameter,
                    })),
                    None,
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            settle(&mut trial);
            assert_eq!(trial.acceptance, TopologyAcceptance::Valid, "{name}");
            let ringed = trial.document.model.draft.geometry.curve(ring).unwrap();
            assert!(
                ringed.nodes[0].vertex.is_some(),
                "{name}: the seam became the junction"
            );
            assert_eq!(
                ringed.spans.len(),
                closed.spans.len(),
                "{name}: attaching at a node splits nothing"
            );
        }
    }
}
