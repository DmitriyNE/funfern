//! A curve's control points and the continuity at its nodes: moving,
//! inserting and deleting controls, and sharpening or smoothing a node.

use super::*;

impl TopologyEditor {
    pub fn set_control(
        &mut self,
        curve: CurveId,
        control: usize,
        point: Point2,
    ) -> Result<(), String> {
        let curve = self
            .document
            .model
            .draft
            .geometry
            .curves
            .iter_mut()
            .find(|candidate| candidate.id == curve)
            .ok_or("Curve no longer exists")?;
        match &mut curve.spline {
            CurveSpline::Closed(spline) => spline.set_control(control, point),
            CurveSpline::Open(spline) => spline.set_control(control, point),
        }
        .map_err(|error| error.to_string())?;
        self.changed();
        Ok(())
    }

    /// Inserts a simple knot without changing the curve and splits the stable
    /// span identity. Boundary probes and face anchors follow both pieces.
    pub fn insert_control(
        &mut self,
        curve_id: CurveId,
        parameter: f64,
    ) -> Result<(usize, Option<CurveSpanId>), String> {
        if !parameter.is_finite() {
            return Err("Insertion parameter must be finite".into());
        }
        let inserted_span = self.allocate_span_id()?;
        let mut candidate = self.document.model.clone();
        let outcome = insert_curve_control(&mut candidate, curve_id, parameter, inserted_span)?;
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(outcome)
    }

    /// Removes one control and its associated knot span. This is a reshaping
    /// edit; attached topology vertices and incompatible adjacent span laws are
    /// protected from an ambiguous merge.
    pub fn remove_control(&mut self, curve_id: CurveId, control: usize) -> Result<(), String> {
        let mut candidate = self.document.model.clone();
        remove_curve_control(&mut candidate, curve_id, control)?;
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(())
    }

    /// Why deleting this control would be refused, or `None` when it would
    /// succeed. The answer runs the real removal on a copy, so it cannot drift
    /// from the command, and it lets the UI disable an action rather than let
    /// the user discover the refusal by clicking.
    pub fn control_removal_error(&self, curve_id: CurveId, control: usize) -> Option<String> {
        let mut candidate = self.document.model.clone();
        remove_curve_control(&mut candidate, curve_id, control).err()
    }

    /// Changes the continuity at one authored curve node. Sharpening is exact;
    /// smoothing uses an exact knot removal when possible and otherwise the
    /// spline's bounded least-squares projection. Topology junctions remain C0.
    pub fn set_curve_continuity(
        &mut self,
        curve_id: CurveId,
        breakpoint: usize,
        target: u8,
    ) -> Result<f64, String> {
        if target > 2 {
            return Err("Cubic continuity must be C0, C1, or C2".into());
        }
        let mut candidate = self.document.model.clone();
        let curve = candidate
            .draft
            .geometry
            .curve(curve_id)
            .ok_or("Curve no longer exists")?;
        if target > 0
            && curve
                .nodes
                .get(breakpoint)
                .is_some_and(|node| node.vertex.is_some())
        {
            return Err("A topology junction must remain a C0 corner".into());
        }
        // A closed curve's control count is the sum of its multiplicities and
        // may not fall below four, so promoting a knot on a small loop has to
        // buy room first. Knot insertion is exact, so nothing moves, and the
        // refinement rides inside this command's single history entry.
        let deficit = promotion_control_deficit(curve, breakpoint, target);
        let breakpoint = if deficit == 0 {
            breakpoint
        } else {
            let parameter = curve
                .spline
                .node_parameter(breakpoint)
                .ok_or("Choose an existing curve knot")?;
            let spans = curve.spans.len() + deficit;
            refine_curve_to_spans(&mut candidate, &mut self.next_span, curve_id, spans)?;
            let refined = candidate
                .draft
                .geometry
                .curve(curve_id)
                .ok_or("Curve no longer exists")?;
            node_index_at_parameter(refined, parameter).ok_or("Refined curve lost its knot")?
        };
        let curve = candidate
            .draft
            .geometry
            .curves
            .iter_mut()
            .find(|curve| curve.id == curve_id)
            .ok_or("Curve no longer exists")?;
        let mut displacement = 0.0;
        match &mut curve.spline {
            CurveSpline::Closed(spline) => {
                let current = spline
                    .continuity(breakpoint)
                    .ok_or("Choose an existing loop knot")?;
                if current == target {
                    return Ok(0.0);
                }
                while spline.continuity(breakpoint).unwrap() > target {
                    spline
                        .increase_multiplicity(breakpoint)
                        .map_err(|error| error.to_string())?;
                }
                while spline.continuity(breakpoint).unwrap() < target {
                    match spline.decrease_multiplicity(breakpoint, 1.0e-10) {
                        Ok(()) => {}
                        Err(SplineError::NotRemovable) => {
                            displacement += spline
                                .decrease_multiplicity_approximate(breakpoint)
                                .map_err(|error| error.to_string())?;
                        }
                        Err(error) => return Err(error.to_string()),
                    }
                }
            }
            CurveSpline::Open(spline) => {
                let current = spline
                    .continuity(breakpoint)
                    .ok_or("Choose an interior curve knot")?;
                if current == target {
                    return Ok(0.0);
                }
                while spline.continuity(breakpoint).unwrap() > target {
                    spline
                        .increase_multiplicity(breakpoint)
                        .map_err(|error| error.to_string())?;
                }
                while spline.continuity(breakpoint).unwrap() < target {
                    match spline.decrease_multiplicity(breakpoint, 1.0e-10) {
                        Ok(()) => {}
                        Err(SplineError::NotRemovable) => {
                            displacement += spline
                                .decrease_multiplicity_approximate(breakpoint)
                                .map_err(|error| error.to_string())?;
                        }
                        Err(error) => return Err(error.to_string()),
                    }
                }
            }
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
        Ok(displacement)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlRemovalTarget {
    Closed { node: usize },
    OpenStart { control: usize },
    OpenInterior { node: usize },
    OpenEnd { from_end: usize },
}

/// Closes an open curve whose two free ends meet into a loop. Node 0 becomes
/// the seam, spans and every parameter on the curve are unchanged, so no
/// dependency moves. Faces are not assigned here: inside a removal no new face
/// can arise, and `weld_endpoint` runs the face step itself.
/// Deletes one control and its knot span, merging the spans on either side.
/// Attached junctions and mismatched span laws block the merge, and the spline
/// keeps its four-control floor.
fn remove_curve_control(
    model: &mut TopologyDocumentModel,
    curve_id: CurveId,
    control: usize,
) -> Result<(), String> {
    let curve = model
        .draft
        .geometry
        .curves
        .iter_mut()
        .find(|curve| curve.id == curve_id)
        .ok_or("Curve no longer exists")?;
    let target = control_removal_target(&curve.spline, control)?;
    let (removed_span_index, retained_span_index, removed_node) =
        control_removal_indices(target, curve.spans.len())?;
    if curve
        .nodes
        .get(removed_node)
        .is_some_and(|node| node.vertex.is_some())
    {
        return Err("Detach this topology junction before deleting its control".into());
    }
    let removed = curve.spans[removed_span_index];
    let retained = curve.spans[retained_span_index];
    if removed.behavior != retained.behavior {
        return Err("Adjacent spans have different boundary settings".into());
    }
    let parameter_shift = leading_interval_shift(&curve.spline, target);
    remove_attributed_control(&mut curve.spline, target)?;
    curve.spans.remove(removed_span_index);
    curve.nodes.remove(removed_node);
    if curve.spans.len() + usize::from(curve.spline.is_open()) != curve.nodes.len() {
        return Err("Removed curve topology is inconsistent".into());
    }
    model
        .draft
        .geometry
        .synchronize_vertices()
        .map_err(|issue| issue.to_string())?;
    remap_removed_span_dependencies(
        &mut model.draft,
        &mut model.probes,
        curve_id,
        removed.id,
        retained.id,
        parameter_shift,
    );
    Ok(())
}

/// Splits one span by exact knot insertion. The curve keeps its shape exactly;
/// only its control and span structure is refined. Anchors and probes follow
/// the split, so this is safe to run inside another command's candidate.
fn insert_curve_control(
    model: &mut TopologyDocumentModel,
    curve_id: CurveId,
    parameter: f64,
    inserted_span: CurveSpanId,
) -> Result<(usize, Option<CurveSpanId>), String> {
    let curve = model
        .draft
        .geometry
        .curves
        .iter_mut()
        .find(|curve| curve.id == curve_id)
        .ok_or("Curve no longer exists")?;
    let old_span_count = curve.spans.len();
    let old_span_index = (0..old_span_count)
        .find(|index| {
            curve
                .spline
                .span_bounds(*index)
                .is_some_and(|[start, end]| parameter >= start && parameter <= end)
        })
        .ok_or("Insertion parameter is outside the curve")?;
    let original = curve.spans[old_span_index];
    let insertion = match &mut curve.spline {
        CurveSpline::Closed(spline) => spline.insert(parameter),
        CurveSpline::Open(spline) => spline.insert(parameter),
    }
    .map_err(control_count_message)?;
    let control = match insertion {
        Insertion::Existing(control) => return Ok((control, None)),
        Insertion::Inserted(control) => control,
    };
    let node = match &curve.spline {
        CurveSpline::Closed(spline) => spline
            .knots()
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| {
                (**left - parameter)
                    .abs()
                    .total_cmp(&(**right - parameter).abs())
            })
            .map(|(index, _)| index),
        CurveSpline::Open(spline) => (0..=spline.intervals().len())
            .filter_map(|index| spline.breakpoint(index).map(|value| (index, value)))
            .min_by(|(_, left), (_, right)| {
                (*left - parameter)
                    .abs()
                    .total_cmp(&(*right - parameter).abs())
            })
            .map(|(index, _)| index),
    }
    .ok_or("Inserted knot could not be located")?;
    curve.nodes.insert(node, CurveNode::default());
    curve.spans.insert(
        node,
        CurveSpan {
            id: inserted_span,
            behavior: original.behavior,
        },
    );
    if curve.spans.len() != old_span_count + 1 || curve.nodes.len() != curve.spline.node_count() {
        return Err("Inserted curve topology is inconsistent".into());
    }
    remap_split_dependencies(
        &mut model.draft,
        &mut model.probes,
        curve_id,
        original.id,
        inserted_span,
        parameter,
    );
    Ok((control, Some(inserted_span)))
}

/// A spline carries a hard ceiling on its control points, which no amount of
/// refinement can buy past. Say so instead of leaking the error name.
fn control_count_message(error: SplineError) -> String {
    match error {
        SplineError::ControlCount => {
            "This curve already carries as many control points as a spline allows".to_owned()
        }
        other => other.to_string(),
    }
}

/// Refines a curve by exact knot insertion until it carries at least `spans`
/// spans, splitting the widest span each time. Knot insertion does not move the
/// curve, so the refinement is invisible; it only buys the control points that
/// an operation needs to stay inside the spline's four-control floor.
pub(super) fn refine_curve_to_spans(
    model: &mut TopologyDocumentModel,
    next_span: &mut u64,
    curve_id: CurveId,
    spans: usize,
) -> Result<(), String> {
    loop {
        let curve = model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == curve_id)
            .ok_or("Curve no longer exists")?;
        if curve.spans.len() >= spans {
            return Ok(());
        }
        let parameter = widest_span_midpoint(curve).ok_or("Curve has no span to refine")?;
        let id = CurveSpanId(*next_span);
        *next_span = next_span.checked_add(1).ok_or("Span IDs exhausted")?;
        let (_, inserted) = insert_curve_control(model, curve_id, parameter, id)?;
        if inserted.is_none() {
            return Err("Curve could not be refined".into());
        }
    }
}

fn widest_span_midpoint(curve: &TopologyCurve) -> Option<f64> {
    (0..curve.spans.len())
        .filter_map(|index| {
            let [start, end] = curve.spline.span_bounds(index)?;
            Some((end - start, (start + end) * 0.5))
        })
        .max_by(|(left, _), (right, _)| left.total_cmp(right))
        .map(|(_, middle)| middle)
}

/// How many extra control points a promotion needs before the periodic spline's
/// four-control floor allows it. An open spline has no floor, and sharpening a
/// knot only ever adds controls.
fn promotion_control_deficit(curve: &TopologyCurve, breakpoint: usize, target: u8) -> usize {
    let CurveSpline::Closed(spline) = &curve.spline else {
        return 0;
    };
    let Some(current) = spline.continuity(breakpoint) else {
        return 0;
    };
    if current >= target {
        return 0;
    }
    let spent = usize::from(current.abs_diff(target));
    let remaining = spline.controls().len().saturating_sub(spent);
    4usize.saturating_sub(remaining)
}

/// Locates a node by its parameter. Refinement preserves every existing knot,
/// so a breakpoint index taken before a refinement is recovered through this.
fn node_index_at_parameter(curve: &TopologyCurve, parameter: f64) -> Option<usize> {
    (0..curve.nodes.len()).find(|index| {
        curve
            .spline
            .node_parameter(*index)
            .is_some_and(|node| (node - parameter).abs() <= 1.0e-9)
    })
}

/// Reports how far the curve's parameter origin moves when a removal consumes
/// the first knot interval. Every other removal merges into the preceding
/// interval and leaves existing parameters untouched.
fn leading_interval_shift(spline: &CurveSpline, target: ControlRemovalTarget) -> f64 {
    if !matches!(
        target,
        ControlRemovalTarget::Closed { node: 0 } | ControlRemovalTarget::OpenStart { .. }
    ) {
        return 0.0;
    }
    match spline {
        CurveSpline::Closed(spline) => spline.intervals().first().copied(),
        CurveSpline::Open(spline) => spline.intervals().first().copied(),
    }
    .unwrap_or(0.0)
}

fn control_removal_target(
    spline: &CurveSpline,
    control: usize,
) -> Result<ControlRemovalTarget, String> {
    match spline {
        CurveSpline::Closed(spline) => {
            if control >= spline.controls().len() {
                return Err("Control no longer exists".into());
            }
            let mut end = 0usize;
            let node = spline
                .multiplicities()
                .iter()
                .position(|multiplicity| {
                    end += *multiplicity as usize;
                    control < end
                })
                .ok_or("Control has no associated curve span")?;
            Ok(ControlRemovalTarget::Closed { node })
        }
        CurveSpline::Open(spline) => {
            let count = spline.controls().len();
            if control >= count {
                return Err("Control no longer exists".into());
            }
            if control <= 1 {
                return Ok(ControlRemovalTarget::OpenStart { control });
            }
            if control + 2 >= count {
                return Ok(ControlRemovalTarget::OpenEnd {
                    from_end: count - 1 - control,
                });
            }
            let mut end = 2usize;
            let slot = spline
                .multiplicities()
                .iter()
                .position(|multiplicity| {
                    end += *multiplicity as usize;
                    control < end
                })
                .ok_or("Control has no associated curve span")?;
            Ok(ControlRemovalTarget::OpenInterior { node: slot + 1 })
        }
    }
}

fn control_removal_indices(
    target: ControlRemovalTarget,
    span_count: usize,
) -> Result<(usize, usize, usize), String> {
    if span_count < 2 {
        return Err("At least four spline controls must remain".into());
    }
    match target {
        ControlRemovalTarget::Closed { node } if node < span_count => {
            Ok((node, (node + span_count - 1) % span_count, node))
        }
        ControlRemovalTarget::OpenStart { .. } => Ok((0, 1, 0)),
        ControlRemovalTarget::OpenInterior { node } if node < span_count => {
            Ok((node, node - 1, node))
        }
        ControlRemovalTarget::OpenEnd { .. } => Ok((span_count - 1, span_count - 2, span_count)),
        _ => Err("Control has no associated curve span".into()),
    }
}

fn smooth_periodic_breakpoint(
    spline: &mut PeriodicCubicSpline,
    breakpoint: usize,
) -> Result<(), String> {
    while spline.continuity(breakpoint).unwrap_or(2) < 2 {
        match spline.decrease_multiplicity(breakpoint, 1.0e-10) {
            Ok(()) => {}
            Err(SplineError::NotRemovable) => {
                spline
                    .decrease_multiplicity_approximate(breakpoint)
                    .map_err(|error| error.to_string())?;
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(())
}

fn smooth_open_breakpoint(spline: &mut OpenCubicSpline, breakpoint: usize) -> Result<(), String> {
    while spline.continuity(breakpoint).unwrap_or(2) < 2 {
        match spline.decrease_multiplicity(breakpoint, 1.0e-10) {
            Ok(()) => {}
            Err(SplineError::NotRemovable) => {
                spline
                    .decrease_multiplicity_approximate(breakpoint)
                    .map_err(|error| error.to_string())?;
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(())
}

fn remove_attributed_control(
    spline: &mut CurveSpline,
    target: ControlRemovalTarget,
) -> Result<(), String> {
    match (spline, target) {
        (CurveSpline::Closed(spline), ControlRemovalTarget::Closed { node }) => {
            smooth_periodic_breakpoint(spline, node)?;
            let control = spline.multiplicities()[..node]
                .iter()
                .map(|value| *value as usize)
                .sum::<usize>();
            let mut controls = spline.controls().to_vec();
            controls.remove(control);
            let mut intervals = spline.intervals().to_vec();
            let previous = (node + intervals.len() - 1) % intervals.len();
            intervals[previous] += intervals[node];
            intervals.remove(node);
            let mut multiplicities = spline.multiplicities().to_vec();
            multiplicities.remove(node);
            *spline =
                PeriodicCubicSpline::new_with_multiplicities(controls, intervals, multiplicities)
                    .map_err(|error| error.to_string())?;
        }
        (CurveSpline::Open(spline), ControlRemovalTarget::OpenStart { control }) => {
            if spline.intervals().len() > 1 {
                smooth_open_breakpoint(spline, 1)?;
            }
            let mut controls = spline.controls().to_vec();
            controls.remove(control);
            let mut intervals = spline.intervals().to_vec();
            intervals.remove(0);
            let mut multiplicities = spline.multiplicities().to_vec();
            if !multiplicities.is_empty() {
                multiplicities.remove(0);
            }
            *spline = OpenCubicSpline::new_with_multiplicities(controls, intervals, multiplicities)
                .map_err(|error| error.to_string())?;
        }
        (CurveSpline::Open(spline), ControlRemovalTarget::OpenInterior { node }) => {
            smooth_open_breakpoint(spline, node)?;
            let control = 2 + spline.multiplicities()[..node - 1]
                .iter()
                .map(|value| *value as usize)
                .sum::<usize>();
            let mut controls = spline.controls().to_vec();
            controls.remove(control);
            let mut intervals = spline.intervals().to_vec();
            intervals[node - 1] += intervals[node];
            intervals.remove(node);
            let mut multiplicities = spline.multiplicities().to_vec();
            multiplicities.remove(node - 1);
            *spline = OpenCubicSpline::new_with_multiplicities(controls, intervals, multiplicities)
                .map_err(|error| error.to_string())?;
        }
        (CurveSpline::Open(spline), ControlRemovalTarget::OpenEnd { from_end }) => {
            let spans = spline.intervals().len();
            if spans > 1 {
                smooth_open_breakpoint(spline, spans - 1)?;
            }
            let mut controls = spline.controls().to_vec();
            let control = controls.len() - 1 - from_end;
            controls.remove(control);
            let mut intervals = spline.intervals().to_vec();
            intervals.pop();
            let mut multiplicities = spline.multiplicities().to_vec();
            multiplicities.pop();
            *spline = OpenCubicSpline::new_with_multiplicities(controls, intervals, multiplicities)
                .map_err(|error| error.to_string())?;
        }
        _ => return Err("Control attribution does not match the curve".into()),
    }
    Ok(())
}

fn remap_removed_span_dependencies(
    scene: &mut TopologyScene,
    probes: &mut [TopologyProbeDefinition],
    curve_id: CurveId,
    removed: CurveSpanId,
    retained: CurveSpanId,
    parameter_shift: f64,
) {
    let curve = scene
        .geometry
        .curves
        .iter()
        .find(|curve| curve.id == curve_id);
    for assignment in &mut scene.face_assignments {
        let FaceAnchor::Curve {
            curve: anchor_curve,
            span,
            parameter,
            ..
        } = &mut assignment.anchor
        else {
            continue;
        };
        if *anchor_curve != curve_id {
            continue;
        }
        let Some(curve) = curve else {
            if *span == removed {
                *span = retained;
            }
            continue;
        };
        if parameter_shift != 0.0 {
            *parameter -= parameter_shift;
            if !curve.spline.is_open() {
                let period = curve_period(&curve.spline);
                if *parameter < 0.0 {
                    *parameter += period;
                }
            }
        }
        if let Some(index) = containing_span(curve, *parameter) {
            *span = curve.spans[index].id;
            continue;
        }
        if *span == removed {
            *span = retained;
        }
        if let Some(index) = curve
            .spans
            .iter()
            .position(|candidate| candidate.id == *span)
            && let Some([start, end]) = curve.spline.span_bounds(index)
        {
            *parameter = (start + end) * 0.5;
        }
    }
    for probe in probes {
        let TopologyProbeTarget::Boundary(target) = &mut probe.target else {
            continue;
        };
        if target.curve != curve_id || !target.spans.contains(&removed) {
            continue;
        }
        for span in &mut target.spans {
            if *span == removed {
                *span = retained;
            }
        }
        target.spans.dedup();
        // A whole loop runs from the merged span back to it across the seam;
        // it is walked once.
        if target.spans.len() > 1 && target.spans.first() == target.spans.last() {
            target.spans.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// Deleting a loop's seam control merges its first span into its last, so
    /// a probe around the whole loop named the merged span at both ends: the
    /// two are not adjacent, `dedup` kept both, and the file refused the probe.
    #[test]
    fn deleting_the_seam_control_keeps_a_whole_loop_probe_saveable() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.0, 0.0), 0.4),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let spans = editor
            .document
            .model
            .draft
            .geometry
            .curve(loop_id)
            .unwrap()
            .spans
            .iter()
            .map(|span| span.id)
            .collect::<Vec<_>>();
        editor
            .create_probe(
                "Boundary".into(),
                [1, 2, 3],
                TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                    curve: loop_id,
                    spans: spans.clone(),
                    side: CurveTraceSide::Left,
                    reversed: false,
                    preset: ProbeSamplingPreset::Medium,
                }),
            )
            .unwrap();
        editor.remove_control(loop_id, 0).unwrap();
        settle(&mut editor);
        let TopologyProbeTarget::Boundary(target) = &editor.document.model.probes[0].target else {
            panic!("the probe is still a boundary probe");
        };
        let curve = editor.document.model.draft.geometry.curve(loop_id).unwrap();
        assert_eq!(target.spans.len(), spans.len() - 1, "{:?}", target.spans);
        assert_eq!(target.spans.len(), curve.spans.len());
        assert!(contiguous_span_path(curve, &target.spans));
        crate::topology_persistence::save(&editor.document).unwrap();
    }

    #[test]
    fn control_insertion_preserves_shape_and_splits_one_stable_span() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let before = match &editor.document.model.draft.geometry.curves[0].spline {
            CurveSpline::Closed(spline) => (0..=128)
                .map(|index| spline.evaluate(spline.period() * index as f64 / 128.0))
                .collect::<Vec<_>>(),
            CurveSpline::Open(_) => unreachable!(),
        };
        let old_spans = editor.document.model.draft.geometry.curves[0].spans.len();
        let old_history = editor.history_len().0;
        let (control, inserted) = editor.insert_control(curve, 0.5).unwrap();
        settle(&mut editor);
        let authored = &editor.document.model.draft.geometry.curves[0];
        let after = match &authored.spline {
            CurveSpline::Closed(spline) => (0..=128)
                .map(|index| spline.evaluate(spline.period() * index as f64 / 128.0))
                .collect::<Vec<_>>(),
            CurveSpline::Open(_) => unreachable!(),
        };
        assert!(inserted.is_some());
        assert!(
            control
                < match &authored.spline {
                    CurveSpline::Closed(spline) => spline.controls().len(),
                    CurveSpline::Open(spline) => spline.controls().len(),
                }
        );
        assert_eq!(authored.spans.len(), old_spans + 1);
        assert_eq!(editor.history_len().0, old_history + 1);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(
            before
                .iter()
                .zip(after)
                .all(|(left, right)| (*left - right).norm() <= 1.0e-11)
        );
        let history = editor.history_len().0;
        editor.remove_control(curve, control).unwrap();
        settle(&mut editor);
        assert_eq!(
            editor.document.model.draft.geometry.curves[0].spans.len(),
            old_spans
        );
        assert_eq!(editor.history_len().0, history + 1);
    }

    #[test]
    fn repeated_knot_control_deletion_smooths_only_its_attributed_corner() {
        let mut editor = TopologyEditor::default();
        let curve = editor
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
        let history = editor.history_len().0;
        let last_control = match &editor.document.model.draft.geometry.curves[0].spline {
            CurveSpline::Closed(spline) => spline.controls().len() - 1,
            CurveSpline::Open(_) => unreachable!(),
        };

        editor.remove_control(curve, last_control).unwrap();
        let curve = &editor.document.model.draft.geometry.curves[0];
        assert_eq!(curve.spans.len(), 3);
        assert_eq!(curve.nodes.len(), 3);
        let CurveSpline::Closed(spline) = &curve.spline else {
            unreachable!()
        };
        assert_eq!(spline.controls().len(), 9);
        assert_eq!(spline.multiplicities(), &[3, 3, 3]);
        assert_eq!(editor.history_len().0, history + 1);
    }

    #[test]
    fn control_deletion_retains_unrelated_repeated_knots() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.3),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        editor.set_curve_continuity(curve_id, 1, 0).unwrap();
        let control_for_node_four = match &editor.document.model.draft.geometry.curves[0].spline {
            CurveSpline::Closed(spline) => spline.multiplicities()[..4]
                .iter()
                .map(|value| *value as usize)
                .sum(),
            CurveSpline::Open(_) => unreachable!(),
        };

        editor
            .remove_control(curve_id, control_for_node_four)
            .unwrap();
        let CurveSpline::Closed(spline) = &editor.document.model.draft.geometry.curves[0].spline
        else {
            unreachable!()
        };
        assert_eq!(spline.multiplicities()[1], 3);
        assert_eq!(spline.intervals().len(), 7);
    }

    #[test]
    fn open_curve_end_control_deletion_smooths_the_adjacent_corner() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
            .create_boundary_baffle(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.6, -0.2),
                    Point2::new(-0.2, 0.2),
                    Point2::new(0.2, -0.2),
                    Point2::new(0.6, 0.2),
                ])
                .unwrap(),
            )
            .unwrap();
        settle(&mut editor);
        let last_control = match &editor.document.model.draft.geometry.curves[0].spline {
            CurveSpline::Open(spline) => spline.controls().len() - 1,
            CurveSpline::Closed(_) => unreachable!(),
        };

        editor.remove_control(curve_id, last_control).unwrap();
        let curve = &editor.document.model.draft.geometry.curves[0];
        assert_eq!(curve.spans.len(), 2);
        assert_eq!(curve.nodes.len(), 3);
        let CurveSpline::Open(spline) = &curve.spline else {
            unreachable!()
        };
        assert_eq!(spline.multiplicities(), &[3]);
    }

    /// A reshaping control deletion must not tear an incident junction off its
    /// authoritative topology vertex, and must not let a face anchor drift
    /// across a junction into a face that another assignment already owns.
    #[test]
    fn seam_control_deletion_keeps_junctions_pinned_and_anchors_on_their_face() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.5),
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
        let inner_target = |span_index: usize, fraction: f64| {
            let span = loop_curve.spans[span_index].id;
            let [a, b] = loop_curve.spline.span_bounds(span_index).unwrap();
            let parameter = a + (b - a) * fraction;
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
        // The first attachment sits early inside span 1, so the seam removal
        // below moves the loop's own anchor backwards past that junction.
        let (start_point, start) = inner_target(1, 0.3);
        let (end_point, end) = inner_target(5, 0.5);
        editor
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
        let regions = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .map(|region| region.id)
            .collect::<BTreeSet<_>>();
        assert_eq!(editor.compiled_accepted.plan.domains.len(), 3);

        for control in [0usize, 1] {
            let mut candidate = TopologyEditor::from_document(editor.document.clone()).unwrap();
            settle(&mut candidate);
            candidate.remove_control(loop_id, control).unwrap();
            settle(&mut candidate);
            assert_eq!(
                candidate.acceptance,
                TopologyAcceptance::Valid,
                "control {control} left the document invalid"
            );
            let geometry = &candidate.document.model.draft.geometry;
            for curve in &geometry.curves {
                for (index, node) in curve.nodes.iter().enumerate() {
                    let Some(vertex) = node.vertex else {
                        continue;
                    };
                    let target = geometry
                        .vertices
                        .iter()
                        .find(|candidate| candidate.id == vertex)
                        .and_then(|candidate| candidate.point(geometry.domain))
                        .unwrap();
                    let point = curve.spline.node_point(index).unwrap();
                    assert!(
                        (point - target).norm() <= 1.0e-12,
                        "control {control} moved junction {vertex:?} off its vertex"
                    );
                }
            }
            assert_eq!(candidate.compiled_accepted.plan.domains.len(), 3);
            assert_eq!(
                candidate
                    .document
                    .model
                    .draft
                    .regions
                    .iter()
                    .map(|region| region.id)
                    .collect::<BTreeSet<_>>(),
                regions
            );
        }
    }

    #[test]
    fn continuity_upgrade_reshapes_and_topology_nodes_stay_c0() {
        let mut editor = TopologyEditor::default();
        let curve_id = editor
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
        assert!(editor.set_curve_continuity(curve_id, 1, 2).unwrap() > 0.0);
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
            match &curve.spline {
                CurveSpline::Closed(spline) => spline.continuity(1),
                _ => unreachable!(),
            },
            Some(2)
        );

        editor.document.model.draft.geometry.curves[0].nodes[2].vertex =
            Some(TopologyVertexId(999));
        assert_eq!(
            editor.set_curve_continuity(curve_id, 2, 1).unwrap_err(),
            "A topology junction must remain a C0 corner"
        );
    }

    /// A curve's two loose ends meeting close it into a loop that owns a face;
    /// a single span has too few controls for that, and an end cannot meet
    /// itself.
    /// A loop small enough to sit on the periodic spline's four-control floor
    /// cannot spend a control on smoothing. Promotion refines it first by exact
    /// knot insertion, inside the one history entry the gesture earns.
    #[test]
    fn promoting_a_floor_bound_seam_refines_the_loop_first() {
        for (target, expected_spans) in [(1u8, 3usize), (2, 4)] {
            let mut editor = TopologyEditor::default();
            let curve = editor
                .create_open_curve(
                    OpenCubicSpline::new(
                        vec![
                            Point2::new(-0.2, 0.0),
                            Point2::new(-0.45, 0.55),
                            Point2::new(0.45, 0.55),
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
                    curve,
                    1,
                    TopologyAttachment::LooseEnd { curve, endpoint: 0 },
                )
                .unwrap();
            settle(&mut editor);
            let loop_curve = editor.document.model.draft.geometry.curve(curve).unwrap();
            let CurveSpline::Closed(spline) = &loop_curve.spline else {
                panic!("the weld closed the curve")
            };
            assert_eq!(spline.controls().len(), 4, "the loop sits on the floor");
            assert_eq!(spline.continuity(0), Some(0), "the seam is a corner");

            let before = editor.document.model.clone();
            let history = editor.history_len().0;
            let sampled = sample_curve(&editor, curve, 401);
            let bound = editor.set_curve_continuity(curve, 0, target).unwrap();
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            assert_eq!(
                editor.history_len().0,
                history + 1,
                "the refinement rides inside the promotion"
            );
            let promoted = editor.document.model.draft.geometry.curve(curve).unwrap();
            assert_eq!(promoted.spans.len(), expected_spans);
            let CurveSpline::Closed(spline) = &promoted.spline else {
                panic!("still closed")
            };
            assert_eq!(
                spline.continuity(0),
                Some(target),
                "the seam reached C{target}"
            );
            assert!(
                spline.controls().len() >= 4,
                "the refined loop stays above the floor"
            );
            let moved = sampled
                .iter()
                .zip(sample_curve(&editor, curve, 401))
                .map(|(before, after)| (*before - after).norm())
                .fold(0.0, f64::max);
            assert!(
                moved <= bound + 1.0e-9,
                "the curve moves no further than the reported bound: {moved} > {bound}"
            );
            assert!(editor.undo());
            settle(&mut editor);
            assert_eq!(
                editor.document.model, before,
                "one undo restores the unrefined loop"
            );
        }
    }

    /// Refinement buys control points; it can never buy a junction the right to
    /// stop being a corner.
    #[test]
    fn a_junction_still_refuses_promotion_after_refinement_is_available() {
        let mut editor = TopologyEditor::default();
        let ring = editor
            .create_closed_curve(
                PeriodicCubicSpline::polygon(vec![
                    Point2::new(-0.4, -0.4),
                    Point2::new(0.4, -0.4),
                    Point2::new(0.0, 0.4),
                ])
                .unwrap(),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        // Hang a baffle off the ring so one of its nodes becomes a junction.
        let (point, attachment) = curve_target(&editor, ring, 0);
        editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![point, Point2::new(point.x, point.y - 0.35)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(attachment),
                None,
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let junction = editor
            .document
            .model
            .draft
            .geometry
            .curve(ring)
            .unwrap()
            .nodes
            .iter()
            .position(|node| node.vertex.is_some())
            .expect("the baffle planted a junction on the ring");
        let before = editor.document.model.clone();
        for target in [1u8, 2] {
            assert_eq!(
                editor.set_curve_continuity(ring, junction, target),
                Err("A topology junction must remain a C0 corner".to_owned())
            );
        }
        assert_eq!(
            editor.document.model, before,
            "a refused promotion refines nothing"
        );
    }

    /// The delete action reports its own refusal ahead of the click, so the UI
    /// can disable it rather than let the user discover the wall.
    #[test]
    fn control_deletion_reports_its_refusal_before_the_click() {
        let mut editor = TopologyEditor::default();
        let minimal = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(-0.3, 0.2), Point2::new(0.3, 0.2)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        for control in 0..4 {
            let refusal = editor
                .control_removal_error(minimal, control)
                .unwrap_or_else(|| panic!("control {control} of a minimal curve is not deletable"));
            assert!(refusal.contains("four"), "{refusal}");
        }

        let roomy = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.3, -0.2),
                    Point2::new(0.0, -0.3),
                    Point2::new(0.3, -0.2),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        assert_eq!(
            editor.control_removal_error(roomy, 2),
            None,
            "an interior control of a two-span curve deletes"
        );
        assert!(
            editor.control_removal_error(roomy, 99).is_some(),
            "a control that does not exist is refused"
        );
        // The prediction is the command: what it allows, the command performs.
        assert!(editor.remove_control(roomy, 2).is_ok());
    }
}
