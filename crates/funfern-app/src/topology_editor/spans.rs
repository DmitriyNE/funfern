//! Edits to selected spans: isolating and straightening them, their
//! behaviour and boundary conditions, and the outer walls' conditions.

use super::*;

impl TopologyEditor {
    /// Refines every selected/unselected transition to C0 without changing the
    /// represented curves. Stable span IDs and attached document data survive.
    pub fn isolate_span_boundaries(
        &mut self,
        selected: &BTreeSet<CurveSpanId>,
    ) -> Result<(), String> {
        if selected.is_empty() {
            return Err("Select curve spans to isolate".into());
        }
        let mut candidate = self.document.model.clone();
        let mut found = false;
        let mut changed = false;
        for curve in &mut candidate.draft.geometry.curves {
            let chosen = curve
                .spans
                .iter()
                .map(|span| selected.contains(&span.id))
                .collect::<Vec<_>>();
            if !chosen.iter().any(|value| *value) {
                continue;
            }
            found = true;
            if chosen.iter().all(|value| *value) {
                continue;
            }
            let count = chosen.len();
            let breakpoints = match &curve.spline {
                CurveSpline::Closed(_) => (0..count)
                    .filter(|node| chosen[*node] != chosen[(*node + count - 1) % count])
                    .collect::<Vec<_>>(),
                CurveSpline::Open(_) => (1..count)
                    .filter(|node| chosen[*node - 1] != chosen[*node])
                    .collect::<Vec<_>>(),
            };
            for breakpoint in breakpoints {
                match &mut curve.spline {
                    CurveSpline::Closed(spline) => {
                        while spline.continuity(breakpoint).unwrap() > 0 {
                            spline
                                .increase_multiplicity(breakpoint)
                                .map_err(|error| error.to_string())?;
                            changed = true;
                        }
                    }
                    CurveSpline::Open(spline) => {
                        while spline.continuity(breakpoint).unwrap() > 0 {
                            spline
                                .increase_multiplicity(breakpoint)
                                .map_err(|error| error.to_string())?;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !found {
            return Err("Selected spans no longer exist".into());
        }
        if !changed {
            return Ok(());
        }
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(())
    }

    /// Makes each selected logical span a straight cubic between its own
    /// endpoints. The span ends are first isolated at C0 and the complete edit
    /// is recorded as one history action.
    pub fn straighten_spans(&mut self, selected: &BTreeSet<CurveSpanId>) -> Result<(), String> {
        if selected.is_empty() {
            return Err("Select curve spans to straighten".into());
        }
        let mut candidate = self.document.model.clone();
        let mut found = false;
        for curve in &mut candidate.draft.geometry.curves {
            let chosen = curve
                .spans
                .iter()
                .enumerate()
                .filter_map(|(index, span)| selected.contains(&span.id).then_some(index))
                .collect::<Vec<_>>();
            if chosen.is_empty() {
                continue;
            }
            found = true;
            let count = curve.spans.len();
            let breakpoints = chosen
                .iter()
                .flat_map(|span| match &curve.spline {
                    CurveSpline::Closed(_) => vec![*span, (*span + 1) % count],
                    CurveSpline::Open(_) => vec![*span, *span + 1],
                })
                .filter(|node| match &curve.spline {
                    CurveSpline::Closed(_) => true,
                    CurveSpline::Open(_) => *node > 0 && *node < count,
                })
                .collect::<BTreeSet<_>>();
            for breakpoint in breakpoints {
                match &mut curve.spline {
                    CurveSpline::Closed(spline) => {
                        while spline.continuity(breakpoint).unwrap() > 0 {
                            spline
                                .increase_multiplicity(breakpoint)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    CurveSpline::Open(spline) => {
                        while spline.continuity(breakpoint).unwrap() > 0 {
                            spline
                                .increase_multiplicity(breakpoint)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
            for span in chosen {
                match &mut curve.spline {
                    CurveSpline::Closed(spline) => {
                        let [start_t, end_t] =
                            spline.span_bounds(span).ok_or("Missing curve span")?;
                        let start = spline.evaluate(start_t);
                        let end = spline.evaluate(end_t);
                        if (end - start).norm() <= f64::EPSILON {
                            return Err("Cannot straighten a span with coincident endpoints".into());
                        }
                        for (offset, control) in spline
                            .span_control_indices(span)
                            .ok_or("Missing curve span")?
                            .into_iter()
                            .enumerate()
                        {
                            spline
                                .set_control(control, start.lerp(end, offset as f64 / 3.0))
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    CurveSpline::Open(spline) => {
                        let [start_t, end_t] =
                            spline.span_bounds(span).ok_or("Missing curve span")?;
                        let start = spline.evaluate(start_t);
                        let end = spline.evaluate(end_t);
                        if (end - start).norm() <= f64::EPSILON {
                            return Err("Cannot straighten a span with coincident endpoints".into());
                        }
                        for (offset, control) in spline
                            .span_control_indices(span)
                            .ok_or("Missing curve span")?
                            .into_iter()
                            .enumerate()
                        {
                            spline
                                .set_control(control, start.lerp(end, offset as f64 / 3.0))
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
        }
        if !found {
            return Err("Selected spans no longer exist".into());
        }
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(())
    }

    /// Whether every curve touched by the selection contributes exactly one
    /// contiguous run, which is what [`Self::straighten_span_sections`] needs.
    pub fn selection_is_contiguous(&self, selected: &BTreeSet<CurveSpanId>) -> bool {
        if selected.is_empty() {
            return false;
        }
        let mut found = false;
        for curve in &self.document.model.draft.geometry.curves {
            match contiguous_run(curve, selected) {
                Ok(Some(_)) => found = true,
                Ok(None) => {}
                Err(_) => return false,
            }
        }
        found
    }

    /// Collapses one contiguous selected run onto a single straight chord between
    /// its outer breakpoints. Every span inside the run keeps its stable identity,
    /// laws, and attached probes; they simply become collinear pieces of one
    /// segment. Interior knots are raised to C0 first so the straight result is
    /// exact rather than a least-squares fit.
    pub fn straighten_span_sections(
        &mut self,
        selected: &BTreeSet<CurveSpanId>,
    ) -> Result<(), String> {
        if selected.is_empty() {
            return Err("Select curve spans to straighten".into());
        }
        let mut candidate = self.document.model.clone();
        let mut found = false;
        for curve in &mut candidate.draft.geometry.curves {
            let Some(run) = contiguous_run(curve, selected)? else {
                continue;
            };
            found = true;
            let count = curve.spans.len();
            let last_node = match &curve.spline {
                CurveSpline::Closed(_) => (run[run.len() - 1] + 1) % count,
                CurveSpline::Open(_) => run[run.len() - 1] + 1,
            };
            // A junction strictly inside the run would have to move off the
            // curves that share it, so refuse instead of tearing it loose.
            if run
                .iter()
                .skip(1)
                .any(|span| curve.nodes[*span].vertex.is_some())
            {
                return Err(
                    "A junction inside the selection cannot move; straighten each side".into(),
                );
            }
            let mut breakpoints = run.clone();
            breakpoints.push(last_node);
            for node in breakpoints {
                match &mut curve.spline {
                    CurveSpline::Closed(spline) => {
                        while spline.continuity(node).unwrap_or(0) > 0 {
                            spline
                                .increase_multiplicity(node)
                                .map_err(|error| error.to_string())?;
                        }
                    }
                    CurveSpline::Open(spline) => {
                        if node == 0 || node == count {
                            continue;
                        }
                        while spline.continuity(node).unwrap_or(0) > 0 {
                            spline
                                .increase_multiplicity(node)
                                .map_err(|error| error.to_string())?;
                        }
                    }
                }
            }
            let mut controls: Vec<usize> = Vec::new();
            for span in &run {
                let active = match &curve.spline {
                    CurveSpline::Closed(spline) => spline.span_control_indices(*span),
                    CurveSpline::Open(spline) => spline.span_control_indices(*span),
                }
                .ok_or("Missing curve span")?;
                if controls.is_empty() {
                    controls.extend(active);
                } else if controls.last() == Some(&active[0]) {
                    controls.extend_from_slice(&active[1..]);
                } else {
                    return Err("Selected curve section is not one continuous chain".into());
                }
            }
            let control_points = match &curve.spline {
                CurveSpline::Closed(spline) => spline.controls(),
                CurveSpline::Open(spline) => spline.controls(),
            };
            let start = control_points[controls[0]];
            let end = control_points[*controls.last().unwrap()];
            if (end - start).norm() <= f64::EPSILON {
                return Err("Cannot straighten a section with coincident endpoints".into());
            }
            let denominator = (controls.len() - 1) as f64;
            for (offset, control) in controls.into_iter().enumerate() {
                let point = start.lerp(end, offset as f64 / denominator);
                match &mut curve.spline {
                    CurveSpline::Closed(spline) => spline.set_control(control, point),
                    CurveSpline::Open(spline) => spline.set_control(control, point),
                }
                .map_err(|error| error.to_string())?;
            }
        }
        if !found {
            return Err("Selected spans no longer exist".into());
        }
        candidate
            .draft
            .geometry
            .synchronize_vertices()
            .map_err(|issue| issue.to_string())?;
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_span_behavior(
        &mut self,
        spans: &BTreeSet<CurveSpanId>,
        behavior: SpanBehavior,
    ) -> Result<(), String> {
        if !behavior.valid() {
            return Err("Boundary behavior is invalid".into());
        }
        self.begin();
        let mut changed = false;
        for curve in &mut self.document.model.draft.geometry.curves {
            for span in &mut curve.spans {
                if spans.contains(&span.id) && span.behavior != behavior {
                    span.behavior = behavior;
                    changed = true;
                }
            }
        }
        if !changed {
            self.before = None;
            return Err("Select existing curve spans".into());
        }
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_span_face_condition(
        &mut self,
        spans: &BTreeSet<CurveSpanId>,
        side: CurveTraceSide,
        condition: FaceBoundaryCondition,
    ) -> Result<(), String> {
        if !condition.valid() {
            return Err("Boundary condition is invalid".into());
        }
        self.begin();
        let mut changed = false;
        for curve in &mut self.document.model.draft.geometry.curves {
            for span in &mut curve.spans {
                if !spans.contains(&span.id) {
                    continue;
                }
                let (mut left, mut right, mut coupling) = match span.behavior {
                    SpanBehavior::Transmitting => (
                        FaceBoundaryCondition::Reflecting,
                        FaceBoundaryCondition::Reflecting,
                        InternalBoundaryCoupling::Independent,
                    ),
                    SpanBehavior::Separated {
                        left,
                        right,
                        coupling,
                    } => (left, right, coupling),
                };
                match side {
                    CurveTraceSide::Left => left = condition,
                    CurveTraceSide::Right => right = condition,
                }
                if condition != FaceBoundaryCondition::Reflecting {
                    coupling = InternalBoundaryCoupling::Independent;
                }
                let behavior = SpanBehavior::Separated {
                    left,
                    right,
                    coupling,
                };
                if span.behavior != behavior {
                    span.behavior = behavior;
                    changed = true;
                }
            }
        }
        if !changed {
            self.before = None;
            return Err("Select existing curve spans".into());
        }
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_span_coupling(
        &mut self,
        spans: &BTreeSet<CurveSpanId>,
        coupling: InternalBoundaryCoupling,
    ) -> Result<(), String> {
        if !coupling.valid() {
            return Err("Boundary coupling is invalid".into());
        }
        self.begin();
        let mut changed = false;
        for curve in &mut self.document.model.draft.geometry.curves {
            for span in &mut curve.spans {
                if !spans.contains(&span.id) {
                    continue;
                }
                let (left, right) = match span.behavior {
                    SpanBehavior::Transmitting => (
                        FaceBoundaryCondition::Reflecting,
                        FaceBoundaryCondition::Reflecting,
                    ),
                    SpanBehavior::Separated { left, right, .. } => (left, right),
                };
                let behavior = SpanBehavior::Separated {
                    left: if matches!(coupling, InternalBoundaryCoupling::ThinGap { .. }) {
                        FaceBoundaryCondition::Reflecting
                    } else {
                        left
                    },
                    right: if matches!(coupling, InternalBoundaryCoupling::ThinGap { .. }) {
                        FaceBoundaryCondition::Reflecting
                    } else {
                        right
                    },
                    coupling,
                };
                if span.behavior != behavior {
                    span.behavior = behavior;
                    changed = true;
                }
            }
        }
        if !changed {
            self.before = None;
            return Err("Select existing curve spans".into());
        }
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_outer_condition(
        &mut self,
        sides: &BTreeSet<OuterSide>,
        condition: OuterBoundaryCondition,
    ) -> Result<(), String> {
        if !condition.valid() || sides.is_empty() {
            return Err("Outer boundary condition is invalid".into());
        }
        self.begin();
        let mut changed = false;
        for side in sides {
            let slot = &mut self.document.model.draft.outer_boundaries.sides[side.index()];
            if *slot != condition {
                *slot = condition;
                changed = true;
            }
        }
        if !changed {
            self.before = None;
            return Ok(());
        }
        self.changed();
        self.commit();
        Ok(())
    }
}

pub(super) fn contiguous_run(
    curve: &TopologyCurve,
    selected: &BTreeSet<CurveSpanId>,
) -> Result<Option<Vec<usize>>, String> {
    let chosen = curve
        .spans
        .iter()
        .map(|span| selected.contains(&span.id))
        .collect::<Vec<_>>();
    if !chosen.iter().any(|value| *value) {
        return Ok(None);
    }
    let count = chosen.len();
    let closed = !curve.spline.is_open();
    if closed && chosen.iter().all(|value| *value) {
        return Err("A complete closed curve cannot become one chord".into());
    }
    let starts = (0..count)
        .filter(|span| {
            chosen[*span]
                && if closed {
                    !chosen[(*span + count - 1) % count]
                } else {
                    *span == 0 || !chosen[*span - 1]
                }
        })
        .collect::<Vec<_>>();
    let [start] = starts.as_slice() else {
        return Err("Select one contiguous run of spans on each curve".into());
    };
    let mut run = vec![*start];
    loop {
        let next = if closed {
            (run[run.len() - 1] + 1) % count
        } else {
            run[run.len() - 1] + 1
        };
        if next >= count || next == *start || !chosen[next] {
            break;
        }
        run.push(next);
    }
    Ok(Some(run))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    #[test]
    fn bulk_span_behavior_is_one_undoable_action() {
        let mut editor = TopologyEditor::default();
        let _curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let spans = editor.document.model.draft.geometry.curves[0]
            .spans
            .iter()
            .take(3)
            .map(|span| span.id)
            .collect();
        let coupled = SpanBehavior::Separated {
            left: FaceBoundaryCondition::Reflecting,
            right: FaceBoundaryCondition::Reflecting,
            coupling: InternalBoundaryCoupling::ThinGap {
                stiffness_ratio: 1.0,
            },
        };
        editor.set_span_behavior(&spans, coupled).unwrap();
        settle(&mut editor);
        assert!(matches!(editor.acceptance, TopologyAcceptance::Invalid(_)));
        assert_eq!(editor.history_len(), (2, 0));
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(
            editor.document.model.draft.geometry.curves[0]
                .spans
                .iter()
                .all(|span| span.behavior == SpanBehavior::REFLECTING)
        );
    }

    #[test]
    fn bulk_curve_side_and_outer_conditions_are_atomic() {
        let mut editor = TopologyEditor::default();
        editor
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
        let spans = editor.document.model.draft.geometry.curves[0]
            .spans
            .iter()
            .map(|span| span.id)
            .collect::<BTreeSet<_>>();
        let before = editor.history_len().0;
        editor
            .set_span_face_condition(
                &spans,
                CurveTraceSide::Right,
                FaceBoundaryCondition::Dirichlet {
                    signal: TimeSignal::harmonic(0.0, 2.0, 3.0, 0.4),
                },
            )
            .unwrap();
        assert_eq!(editor.history_len().0, before + 1);
        assert!(
            editor.document.model.draft.geometry.curves[0]
                .spans
                .iter()
                .all(|span| matches!(
                    span.behavior,
                    SpanBehavior::Separated {
                        right: FaceBoundaryCondition::Dirichlet { .. },
                        coupling: InternalBoundaryCoupling::Independent,
                        ..
                    }
                ))
        );

        let sides = BTreeSet::from([OuterSide::Left, OuterSide::Top]);
        let before = editor.history_len().0;
        editor
            .set_outer_condition(&sides, OuterBoundaryCondition::FirstOrderOutgoing)
            .unwrap();
        assert_eq!(editor.history_len().0, before + 1);
        assert_eq!(
            editor.document.model.draft.outer_boundaries.sides[OuterSide::Left.index()],
            OuterBoundaryCondition::FirstOrderOutgoing
        );
        assert_eq!(
            editor.document.model.draft.outer_boundaries.sides[OuterSide::Top.index()],
            OuterBoundaryCondition::FirstOrderOutgoing
        );
    }

    #[test]
    fn span_isolation_is_exact_stable_and_one_history_action() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.3),
                ClosedCurvePurpose::Hole,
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
            .find(|curve| curve.id == curve_id)
            .unwrap();
        let span_ids = curve.spans.iter().map(|span| span.id).collect::<Vec<_>>();
        let before = (0..257)
            .map(|sample| {
                let spline = match &curve.spline {
                    CurveSpline::Closed(spline) => spline,
                    _ => unreachable!(),
                };
                spline.evaluate(spline.period() * sample as f64 / 257.0)
            })
            .collect::<Vec<_>>();
        let history = editor.history_len().0;

        editor
            .isolate_span_boundaries(&BTreeSet::from([span_ids[1], span_ids[2]]))
            .unwrap();

        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .unwrap();
        let spline = match &curve.spline {
            CurveSpline::Closed(spline) => spline,
            _ => unreachable!(),
        };
        assert_eq!(spline.continuity(1), Some(0));
        assert_eq!(spline.continuity(3), Some(0));
        assert_eq!(
            curve.spans.iter().map(|span| span.id).collect::<Vec<_>>(),
            span_ids
        );
        for (sample, expected) in before.into_iter().enumerate() {
            let actual = spline.evaluate(spline.period() * sample as f64 / 257.0);
            assert!((actual - expected).norm() < 1.0e-11);
        }
        assert_eq!(editor.history_len().0, history + 1);
        assert!(editor.undo());
        let restored = &editor.document.model.draft.geometry.curves[0];
        let restored = match &restored.spline {
            CurveSpline::Closed(spline) => spline,
            _ => unreachable!(),
        };
        assert_eq!(restored.continuity(1), Some(2));
    }

    #[test]
    fn straighten_selected_spans_preserves_ids_and_makes_chords() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.3),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let curve = &editor.document.model.draft.geometry.curves[0];
        let selected = BTreeSet::from([curve.spans[0].id, curve.spans[2].id]);
        let ids = curve.spans.iter().map(|span| span.id).collect::<Vec<_>>();
        let history = editor.history_len().0;

        editor.straighten_spans(&selected).unwrap();

        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .unwrap();
        assert_eq!(
            curve.spans.iter().map(|span| span.id).collect::<Vec<_>>(),
            ids
        );
        let spline = match &curve.spline {
            CurveSpline::Closed(spline) => spline,
            _ => unreachable!(),
        };
        for span in [0, 2] {
            let [start_t, end_t] = spline.span_bounds(span).unwrap();
            let start = spline.evaluate(start_t);
            let end = spline.evaluate(end_t);
            let middle = spline.evaluate((start_t + end_t) * 0.5);
            assert!((middle - start.lerp(end, 0.5)).norm() < 1.0e-12);
        }
        assert_eq!(editor.history_len().0, history + 1);
    }

    /// The whole selected run must end up on one straight line, not on a chain
    /// of per-span chords the way `straighten_spans` leaves it.
    #[test]
    fn straighten_selection_lays_the_whole_run_on_one_line() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.5),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let spans = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .unwrap()
            .spans
            .iter()
            .map(|span| span.id)
            .collect::<Vec<_>>();
        let selected = spans[1..4].iter().copied().collect::<BTreeSet<_>>();
        editor.straighten_span_sections(&selected).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.history_len(), (2, 0));

        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .unwrap();
        assert_eq!(
            curve.spans.iter().map(|span| span.id).collect::<Vec<_>>(),
            spans,
            "span identities must survive"
        );
        let [start, _] = curve.spline.span_bounds(1).unwrap();
        let [_, end] = curve.spline.span_bounds(3).unwrap();
        let first = evaluate_curve(curve, start);
        let last = evaluate_curve(curve, end);
        let direction = last - first;
        let length = direction.norm();
        assert!(length > 0.1);
        for step in 0..=60 {
            let parameter = start + (end - start) * step as f64 / 60.0;
            let point = evaluate_curve(curve, parameter) - first;
            let offset = (direction.x * point.y - direction.y * point.x).abs() / length;
            assert!(
                offset < 1.0e-9,
                "run left the chord by {offset:.3e} at step {step}"
            );
        }
    }

    #[test]
    fn straighten_selection_needs_one_contiguous_run() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.5),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let spans = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .unwrap()
            .spans
            .iter()
            .map(|span| span.id)
            .collect::<Vec<_>>();
        let split = [spans[0], spans[1], spans[4]]
            .into_iter()
            .collect::<BTreeSet<_>>();
        assert!(!editor.selection_is_contiguous(&split));
        assert!(editor.straighten_span_sections(&split).is_err());
        let wrapping = [spans[7], spans[0], spans[1]]
            .into_iter()
            .collect::<BTreeSet<_>>();
        assert!(
            editor.selection_is_contiguous(&wrapping),
            "a run through the seam is still contiguous"
        );
        let whole = spans.iter().copied().collect::<BTreeSet<_>>();
        assert!(!editor.selection_is_contiguous(&whole));
    }

    #[test]
    fn straighten_selection_replaces_a_c0_run_with_one_chord() {
        let mut editor = TopologyEditor::default();
        editor
            .create_closed_curve(
                PeriodicCubicSpline::polygon(vec![
                    Point2::new(-0.3, -0.3),
                    Point2::new(0.3, -0.3),
                    Point2::new(0.3, 0.3),
                    Point2::new(-0.3, 0.3),
                ])
                .unwrap(),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let curve = &editor.document.model.draft.geometry.curves[0];
        let selected = BTreeSet::from([curve.spans[0].id, curve.spans[1].id]);
        let start = curve.spline.node_point(0).unwrap();
        let old_corner = curve.spline.node_point(1).unwrap();
        let end = curve.spline.node_point(2).unwrap();

        editor.straighten_span_sections(&selected).unwrap();

        let curve = &editor.document.model.draft.geometry.curves[0];
        let new_corner = curve.spline.node_point(1).unwrap();
        assert!((new_corner - old_corner).norm() > 0.1);
        let chord = end - start;
        for span in 0..=1 {
            let [a, b] = curve.spline.span_bounds(span).unwrap();
            for step in 0..=8 {
                let point = match &curve.spline {
                    CurveSpline::Closed(spline) => spline.evaluate(a + (b - a) * step as f64 / 8.0),
                    _ => unreachable!(),
                };
                assert!((point - start).cross(chord).abs() < 1.0e-12);
            }
        }
    }
}
