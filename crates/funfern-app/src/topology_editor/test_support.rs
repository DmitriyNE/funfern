//! What the editor's tests share: scenes to start from, the spans and
//! anchors they ask about, and the steps they repeat.

use super::*;

/// Welds with no survivor answer and insists the weld was possible, which
/// is what every test here but the merge ones expects.
pub(super) trait WeldForTest {
    fn weld_for_test(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        target: TopologyAttachment,
    ) -> Result<TopologyWeld, String>;
}

impl WeldForTest for TopologyEditor {
    fn weld_for_test(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        target: TopologyAttachment,
    ) -> Result<TopologyWeld, String> {
        match self.weld_endpoint(curve, endpoint, target, None)? {
            TopologyWeldOutcome::Welded(weld) => Ok(weld),
            TopologyWeldOutcome::NeedsSurvivor(choices) => {
                Err(format!("the weld needs a survivor from {choices:?}"))
            }
        }
    }
}

pub(super) fn settle(editor: &mut TopologyEditor) {
    for _ in 0..100_000 {
        editor.validate_frame(64);
        if editor.acceptance != TopologyAcceptance::Pending {
            return;
        }
    }
    panic!("topology editor validation did not finish");
}

pub(super) fn outer(side: OuterSide, fraction: f64) -> TopologyAttachment {
    TopologyAttachment::Boundary(FaceAnchor::Outer { side, fraction })
}

/// Every span of the named curves, which is what a selection covering them
/// whole gives the editor.
pub(super) fn all_spans(editor: &TopologyEditor, curves: &[CurveId]) -> BTreeSet<CurveSpanId> {
    editor
        .document
        .model
        .draft
        .geometry
        .curves
        .iter()
        .filter(|curve| curves.contains(&curve.id))
        .flat_map(|curve| curve.spans.iter().map(|span| span.id))
        .collect()
}

/// A weld never removes an edge, but it does move the end it welds, and a
/// divider separates two faces only while its circuit closes. Welding a
/// divider's loose end onto a baffle that reaches no wall opens that
/// circuit: the two regions become one face, and nothing says which
/// material survives. The weld reports that instead of performing it.
/// The end is loosened as a detach left it before 2026-11-03, which an
/// autosave may hold: a detach now merges the faces itself.
pub(super) fn divider_welded_onto_a_free_baffle() -> (TopologyEditor, CurveId, TopologyAttachment) {
    let mut editor = TopologyEditor::default();
    let free = editor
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
    settle(&mut editor);
    let divider = editor
        .create_open_curve(
            OpenCubicSpline::polyline(vec![
                Point2::new(0.0, -0.8),
                Point2::new(0.0, 0.0),
                Point2::new(0.0, 0.8),
            ])
            .unwrap(),
            OpenCurvePurpose::BoundaryBaffle,
            Some(outer(OuterSide::Bottom, 0.5)),
            Some(outer(OuterSide::Top, 0.5)),
        )
        .unwrap()
        .curve;
    settle(&mut editor);
    assert_eq!(editor.document.model.draft.regions.len(), 2);
    let (_, onto) = span_anchor(&editor, free, 1, true);
    editor.loosen_endpoint(divider, 1);
    settle(&mut editor);
    (editor, divider, onto)
}

/// An anchor on the middle of a span, naming the side whose face is - or is
/// not - the background. Naming the wrong one is what a click a pixel off
/// the outline reports, and nothing downstream should depend on it.
pub(super) fn span_anchor(
    editor: &TopologyEditor,
    curve: CurveId,
    span_index: usize,
    background: bool,
) -> (Point2, TopologyAttachment) {
    let compiled = &editor.compiled_accepted;
    let outside = compiled
        .topology
        .face_at(Point2::new(0.0, 0.95))
        .expect("a background face");
    let owner = compiled.geometry.curve(curve).expect("curve");
    let span = owner.spans[span_index].id;
    let [a, b] = owner.spline.span_bounds(span_index).expect("span bounds");
    let parameter = (a + b) * 0.5;
    let side = [CurveTraceSide::Left, CurveTraceSide::Right]
        .into_iter()
        .find(|side| {
            FaceAnchor::Curve {
                curve,
                span,
                side: *side,
                parameter,
            }
            .resolve(&compiled.topology)
            .is_ok_and(|face| (face == outside) == background)
        })
        .expect("a side on the requested face");
    (
        evaluate_curve(owner, parameter),
        TopologyAttachment::Boundary(FaceAnchor::Curve {
            curve,
            span,
            side,
            parameter,
        }),
    )
}

pub(super) fn subdomain_ring(editor: &mut TopologyEditor, centre: Point2, radius: f64) -> CurveId {
    let id = editor
        .create_closed_curve(
            PeriodicCubicSpline::rounded(centre, radius),
            ClosedCurvePurpose::Subdomain {
                material: DEFAULT_MATERIAL,
            },
        )
        .unwrap();
    settle(editor);
    id
}

pub(super) fn span_ids(editor: &TopologyEditor, curve: CurveId) -> Vec<CurveSpanId> {
    editor
        .document
        .model
        .draft
        .geometry
        .curve(curve)
        .unwrap()
        .spans
        .iter()
        .map(|span| span.id)
        .collect()
}

/// A curve's spans, each with its behaviour.
pub(super) fn spans_of(editor: &TopologyEditor, curve: CurveId) -> Vec<CurveSpan> {
    editor
        .document
        .model
        .draft
        .geometry
        .curve(curve)
        .unwrap()
        .spans
        .clone()
}

/// Whether each of `curve`'s spans still behaves as it did in `before`.
pub(super) fn behaviours_kept(
    editor: &TopologyEditor,
    curve: CurveId,
    before: &[CurveSpan],
) -> bool {
    spans_of(editor, curve)
        .iter()
        .all(|span| before.iter().any(|old| old == span))
}

pub(super) fn all_separated(editor: &TopologyEditor, curve: CurveId) -> bool {
    editor
        .document
        .model
        .draft
        .geometry
        .curve(curve)
        .unwrap()
        .spans
        .iter()
        .all(|span| matches!(span.behavior, SpanBehavior::Separated { .. }))
}

/// A separator across the default domain from the middle of the bottom to
/// the middle of the top, cutting a new material off on the right, and a
/// baffle hanging off the middle of the right side. Answers the two curves
/// and the new material.
pub(super) fn attached_to_three_sides() -> (TopologyEditor, [CurveId; 2], MaterialId) {
    let mut editor = TopologyEditor::default();
    let material = editor.add_material().unwrap();
    settle(&mut editor);
    let outer = |side, fraction| {
        Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
            side,
            fraction,
        }))
    };
    let mut curves = vec![];
    for (points, purpose, start, end) in [
        (
            [(0.0, -1.0), (0.0, 0.0), (0.0, 1.0)],
            OpenCurvePurpose::SubdomainSeparator { material },
            outer(OuterSide::Bottom, 0.5),
            outer(OuterSide::Top, 0.5),
        ),
        (
            [(1.0, 0.0), (0.8, 0.1), (0.6, 0.0)],
            OpenCurvePurpose::BoundaryBaffle,
            outer(OuterSide::Right, 0.5),
            None,
        ),
    ] {
        let spline =
            OpenCubicSpline::polyline(points.into_iter().map(|(x, y)| Point2::new(x, y)).collect())
                .unwrap();
        curves.push(
            editor
                .create_open_curve(spline, purpose, start, end)
                .unwrap()
                .curve,
        );
        settle(&mut editor);
    }
    assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    (editor, curves.try_into().unwrap(), material)
}

pub(super) fn curve_ends(editor: &TopologyEditor, curve: CurveId) -> [Point2; 2] {
    let curve = editor.document.model.draft.geometry.curve(curve).unwrap();
    [0, curve.nodes.len() - 1].map(|node| curve.spline.node_point(node).unwrap())
}

pub(super) fn material_at(editor: &TopologyEditor, point: Point2) -> Option<MaterialId> {
    let compiled = editor.compiled_draft.as_ref()?;
    let face = compiled.topology.face_at(point)?;
    let region = compiled
        .assignments
        .iter()
        .find(|assignment| assignment.face == face)?
        .region?;
    Some(editor.document.model.draft.region(region)?.material)
}

pub(super) fn three_span_baffle(editor: &mut TopologyEditor) -> CurveId {
    let domain = editor.document.model.draft.geometry.domain;
    let curve = editor
        .create_open_curve(
            OpenCubicSpline::polyline(vec![
                Point2::new(0.0, domain.min_y),
                Point2::new(0.0, -0.3),
                Point2::new(0.0, 0.1),
                Point2::new(0.0, 0.4),
            ])
            .unwrap(),
            OpenCurvePurpose::BoundaryBaffle,
            Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                side: OuterSide::Bottom,
                fraction: 0.5,
            })),
            None,
        )
        .unwrap()
        .curve;
    settle(editor);
    curve
}

/// A boundary attachment on the interior (non-background) side of one span
/// of a closed subdomain, at that span's midpoint.
/// Samples a curve evenly over its whole parameter range, for asserting
/// that a structural edit left the geometry where it was.
pub(super) fn sample_curve(editor: &TopologyEditor, curve: CurveId, count: usize) -> Vec<Point2> {
    let curve = editor.document.model.draft.geometry.curve(curve).unwrap();
    let period = match &curve.spline {
        CurveSpline::Closed(spline) => spline.period(),
        CurveSpline::Open(spline) => spline.period(),
    };
    (0..count)
        .map(|index| {
            let parameter = period * index as f64 / (count - 1) as f64;
            match &curve.spline {
                CurveSpline::Closed(spline) => spline.evaluate(parameter),
                CurveSpline::Open(spline) => spline.evaluate(parameter),
            }
        })
        .collect()
}

pub(super) fn curve_target(
    editor: &TopologyEditor,
    loop_id: CurveId,
    span_index: usize,
) -> (Point2, TopologyAttachment) {
    let loop_curve = editor.document.model.draft.geometry.curve(loop_id).unwrap();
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
                        assignment.face == face && assignment.region != Some(BACKGROUND_REGION)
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
}

/// A closed subdomain split by a chord into two lobes. The lobe that
/// existed first stays anchored on the loop; the new one is anchored on the
/// chord. Returns `(loop, chord)`.
pub(super) fn figure_eight(editor: &mut TopologyEditor) -> (CurveId, CurveId) {
    let loop_id = editor
        .create_closed_curve(
            PeriodicCubicSpline::rounded(Point2::default(), 0.55),
            ClosedCurvePurpose::Subdomain {
                material: DEFAULT_MATERIAL,
            },
        )
        .unwrap();
    settle(editor);
    let (start_point, start) = curve_target(editor, loop_id, 0);
    let (end_point, end) = curve_target(editor, loop_id, 4);
    let chord = editor
        .create_open_curve(
            OpenCubicSpline::polyline(vec![start_point, Point2::default(), end_point]).unwrap(),
            OpenCurvePurpose::SubdomainSeparator {
                material: DEFAULT_MATERIAL,
            },
            Some(start),
            Some(end),
        )
        .unwrap()
        .curve;
    settle(editor);
    assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    (loop_id, chord)
}

pub(super) fn region_anchored_on(editor: &TopologyEditor, curve: CurveId) -> Option<RegionId> {
    editor
        .document
        .model
        .draft
        .face_assignments
        .iter()
        .find(|assignment| {
            matches!(assignment.anchor, FaceAnchor::Curve { curve: owner, .. } if owner == curve)
        })
        .and_then(|assignment| assignment.region)
}

/// Loop spans bordering `region`, in curve order.
pub(super) fn loop_spans_beside(
    editor: &TopologyEditor,
    loop_id: CurveId,
    region: RegionId,
) -> Vec<CurveSpanId> {
    let compiled = editor.compiled_draft.as_ref().unwrap();
    let faces = compiled
        .assignments
        .iter()
        .filter(|assignment| assignment.region == Some(region))
        .map(|assignment| assignment.face)
        .collect::<BTreeSet<_>>();
    let beside = compiled
        .topology
        .edges
        .iter()
        .filter(|edge| {
            edge.curve == Some(loop_id)
                && (faces.contains(&edge.left) || faces.contains(&edge.right))
        })
        .filter_map(|edge| match edge.source {
            CompiledEdgeSource::Curve(span) => Some(span),
            CompiledEdgeSource::Outer(_) => None,
        })
        .collect::<BTreeSet<_>>();
    span_ids(editor, loop_id)
        .into_iter()
        .filter(|span| beside.contains(span))
        .collect()
}

/// The loop span starting at the first junction node, and the one before.
pub(super) fn junction_run(editor: &TopologyEditor, loop_id: CurveId) -> BTreeSet<CurveSpanId> {
    let loop_curve = editor.document.model.draft.geometry.curve(loop_id).unwrap();
    let junction = loop_curve
        .nodes
        .iter()
        .position(|node| node.vertex.is_some())
        .unwrap();
    let count = loop_curve.spans.len();
    [
        loop_curve.spans[(junction + count - 1) % count].id,
        loop_curve.spans[junction].id,
    ]
    .into_iter()
    .collect()
}

/// Two two-span baffles with all ends loose: `a` along y = 0 on the left,
/// `b` along y = 0.3 on the right.
pub(super) fn two_baffles(editor: &mut TopologyEditor) -> (CurveId, CurveId) {
    let mut baffle = |points: Vec<Point2>| {
        let curve = editor
            .create_open_curve(
                OpenCubicSpline::polyline(points).unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(editor);
        curve
    };
    let a = baffle(vec![
        Point2::new(-0.5, 0.0),
        Point2::new(-0.3, 0.0),
        Point2::new(-0.1, 0.0),
    ]);
    let b = baffle(vec![
        Point2::new(0.1, 0.3),
        Point2::new(0.3, 0.3),
        Point2::new(0.5, 0.3),
    ]);
    (a, b)
}
