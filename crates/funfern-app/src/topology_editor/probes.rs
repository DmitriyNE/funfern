//! Probes: placing, editing and deleting them, the far-field readout, and the
//! span paths a boundary probe walks.

use super::*;

impl TopologyEditor {
    pub fn set_far_field(&mut self, settings: FarFieldSettings) -> Result<(), String> {
        if !settings.valid() {
            return Err("Far-field settings are invalid".into());
        }
        if self.document.model.far_field == settings {
            return Ok(());
        }
        self.begin();
        self.document.model.far_field = settings;
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn create_probe(
        &mut self,
        name: String,
        color: [u8; 3],
        target: TopologyProbeTarget,
    ) -> Result<ProbeId, String> {
        if self.document.model.probes.len() >= MAX_PROBES {
            return Err(format!("Maximum {MAX_PROBES} probes"));
        }
        let id = ProbeId(self.next_probe);
        self.next_probe = self
            .next_probe
            .checked_add(1)
            .ok_or("Probe IDs exhausted")?;
        let probe = TopologyProbeDefinition {
            id,
            name,
            color,
            enabled: true,
            target,
        };
        if !probe_definition_valid(&probe, &self.document.model.draft) {
            return Err("Probe settings are invalid".into());
        }
        line_probe_budget(
            line_probe_points(&self.document.model.probes) + probe.target.line_points(),
        )?;
        self.begin();
        self.document.model.probes.push(probe);
        self.changed();
        self.commit();
        Ok(id)
    }

    pub fn update_probe(&mut self, probe: TopologyProbeDefinition) -> Result<(), String> {
        self.begin();
        if let Err(error) = self.update_probe_during_edit(probe) {
            self.cancel();
            return Err(error);
        }
        self.commit();
        Ok(())
    }

    pub fn update_probe_during_edit(
        &mut self,
        probe: TopologyProbeDefinition,
    ) -> Result<(), String> {
        if !probe_definition_valid(&probe, &self.document.model.draft) {
            return Err("Probe settings are invalid".into());
        }
        let index = self
            .document
            .model
            .probes
            .iter()
            .position(|candidate| candidate.id == probe.id)
            .ok_or("Probe no longer exists")?;
        if self.document.model.probes[index] == probe {
            return Ok(());
        }
        line_probe_budget(
            line_probe_points(&self.document.model.probes)
                - self.document.model.probes[index].target.line_points()
                + probe.target.line_points(),
        )?;
        self.document.model.probes[index] = probe;
        self.changed();
        Ok(())
    }

    pub fn delete_probe(&mut self, id: ProbeId) -> Result<(), String> {
        let index = self
            .document
            .model
            .probes
            .iter()
            .position(|probe| probe.id == id)
            .ok_or("Probe no longer exists")?;
        self.begin();
        self.document.model.probes.remove(index);
        self.changed();
        self.commit();
        Ok(())
    }
}

/// The line and boundary probes' points together. The curve recorders share
/// `MAX_SEGMENT_PROBE_POINTS` of them, and a scene asking for more is refused
/// by the file and by the device alike.
pub fn line_probe_points(probes: &[TopologyProbeDefinition]) -> usize {
    probes.iter().map(|probe| probe.target.line_points()).sum()
}

fn line_probe_budget(points: usize) -> Result<(), String> {
    if points > MAX_SEGMENT_PROBE_POINTS {
        return Err(format!(
            "Line and boundary probes share {MAX_SEGMENT_PROBE_POINTS} sample points; lower a \
             probe's sampling or delete one"
        ));
    }
    Ok(())
}

pub(super) fn probe_definition_valid(
    probe: &TopologyProbeDefinition,
    scene: &TopologyScene,
) -> bool {
    if probe.id.0 == 0
        || probe.name.trim().is_empty()
        || probe.name.len() > 64
        || scene
            .regions
            .iter()
            .all(|region| region.id != BACKGROUND_REGION)
    {
        return false;
    }
    match &probe.target {
        TopologyProbeTarget::Point(point) => point.finite(),
        TopologyProbeTarget::Segment { start, end, .. } => {
            start.finite() && end.finite() && (*end - *start).norm() >= 1.0e-6
        }
        TopologyProbeTarget::Boundary(target) => scene
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == target.curve)
            .is_some_and(|curve| {
                !target.spans.is_empty() && contiguous_span_path(curve, &target.spans)
            }),
        TopologyProbeTarget::AreaDisk { center, radius } => {
            center.finite()
                && radius.is_finite()
                && *radius > 0.0
                && (std::f64::consts::PI * radius * radius).is_finite()
        }
        TopologyProbeTarget::AreaRegion(region) => scene.region(*region).is_some(),
    }
}

/// Whether `spans` are distinct spans of `curve` walked in order, each
/// following the last; on a closed curve the walk may cross from the last
/// span to the first. A boundary probe samples its spans in this order.
pub fn contiguous_span_path(curve: &TopologyCurve, spans: &[CurveSpanId]) -> bool {
    let indices = spans
        .iter()
        .map(|span| {
            curve
                .spans
                .iter()
                .position(|candidate| candidate.id == *span)
        })
        .collect::<Option<Vec<_>>>();
    let Some(indices) = indices else { return false };
    let mut unique = BTreeSet::new();
    indices.iter().all(|index| unique.insert(*index))
        && indices.windows(2).all(|pair| {
            pair[1] == pair[0] + 1
                || matches!(curve.spline, CurveSpline::Closed(_))
                    && pair[0] + 1 == curve.spans.len()
                    && pair[1] == 0
        })
}

/// A set of `curve`'s spans as the path a boundary probe walks: in curve
/// order, and on a closed curve starting after the gap, so a run across the
/// seam reads last span first. `None` if the spans do not form one connected
/// run of this curve.
pub fn span_path(curve: &TopologyCurve, spans: &BTreeSet<CurveSpanId>) -> Option<Vec<CurveSpanId>> {
    let selected = curve
        .spans
        .iter()
        .map(|span| spans.contains(&span.id))
        .collect::<Vec<_>>();
    let count = selected.iter().filter(|chosen| **chosen).count();
    if count == 0 || count != spans.len() {
        return None;
    }
    let len = selected.len();
    let start = if matches!(curve.spline, CurveSpline::Closed(_)) && count < len {
        (0..len).find(|&index| selected[index] && !selected[(index + len - 1) % len])?
    } else {
        selected.iter().position(|chosen| *chosen)?
    };
    let path = (start..start + count)
        .map(|index| selected[index % len].then_some(curve.spans[index % len].id))
        .collect::<Option<Vec<_>>>()?;
    contiguous_span_path(curve, &path).then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// The line and boundary probes share the curve recorders' points, which
    /// the file refuses to exceed; the editor refuses to exceed them first,
    /// whether a probe is added or its sampling raised.
    #[test]
    fn line_probes_keep_to_the_shared_sampling_budget() {
        let mut editor = TopologyEditor::default();
        let line = |index: usize, preset| TopologyProbeTarget::Segment {
            start: Point2::new(-0.5, -0.8 + 0.1 * index as f64),
            end: Point2::new(0.5, -0.8 + 0.1 * index as f64),
            preset,
        };
        let budget = MAX_SEGMENT_PROBE_POINTS / ProbeSamplingPreset::Medium.spatial_points();
        for index in 0..budget {
            editor
                .create_probe(
                    format!("Line {index}"),
                    [1, 2, 3],
                    line(index, ProbeSamplingPreset::Medium),
                )
                .unwrap();
        }
        assert_eq!(
            line_probe_points(&editor.document.model.probes),
            MAX_SEGMENT_PROBE_POINTS
        );
        crate::topology_persistence::save(&editor.document).unwrap();

        let history = editor.history_len();
        assert!(
            editor
                .create_probe(
                    "One too many".into(),
                    [1, 2, 3],
                    line(budget, ProbeSamplingPreset::Low),
                )
                .is_err()
        );
        let mut raised = editor.document.model.probes[0].clone();
        raised.target = line(0, ProbeSamplingPreset::High);
        assert!(editor.update_probe(raised).is_err());
        assert_eq!(editor.history_len(), history, "a refusal leaves no history");
        crate::topology_persistence::save(&editor.document).unwrap();

        // Points other probes give up are free again; a point probe takes none.
        for index in 0..2 {
            let mut lowered = editor.document.model.probes[index].clone();
            lowered.target = line(index, ProbeSamplingPreset::Low);
            editor.update_probe(lowered).unwrap();
        }
        editor
            .create_probe(
                "Low line".into(),
                [1, 2, 3],
                line(budget, ProbeSamplingPreset::Medium),
            )
            .unwrap();
        editor
            .create_probe(
                "Point".into(),
                [1, 2, 3],
                TopologyProbeTarget::Point(Point2::new(0.0, 0.0)),
            )
            .unwrap();
        assert_eq!(
            line_probe_points(&editor.document.model.probes),
            MAX_SEGMENT_PROBE_POINTS
        );
        crate::topology_persistence::save(&editor.document).unwrap();
    }

    /// A boundary probe walks its spans in order, so the file keeps only a
    /// connected run, crossing a loop's seam from its last span to its first.
    /// The editor refuses any other order, and `span_path` puts a selection
    /// in the one the file keeps.
    #[test]
    fn a_boundary_probe_walks_one_connected_run_of_spans() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.0, 0.0), 0.4),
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
            .find(|curve| curve.id == loop_id)
            .unwrap()
            .clone();
        let ids = curve.spans.iter().map(|span| span.id).collect::<Vec<_>>();
        let last = ids.len() - 1;
        assert!(last >= 3);
        let path = |chosen: &[usize]| span_path(&curve, &chosen.iter().map(|&i| ids[i]).collect());
        let ordered = |chosen: &[usize]| chosen.iter().map(|&i| ids[i]).collect::<Vec<_>>();
        assert_eq!(path(&[0, last]), Some(ordered(&[last, 0])));
        assert_eq!(
            path(&[0, 1, last - 1, last]),
            Some(ordered(&[last - 1, last, 0, 1]))
        );
        assert_eq!(path(&[1, 2]), Some(ordered(&[1, 2])));
        assert_eq!(path(&(0..=last).collect::<Vec<_>>()), Some(ids.clone()));
        assert_eq!(path(&[0, 2]), None);
        assert_eq!(path(&[]), None);

        let probe = |spans: Vec<CurveSpanId>| {
            TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                curve: loop_id,
                spans,
                side: CurveTraceSide::Left,
                reversed: false,
                preset: ProbeSamplingPreset::Medium,
            })
        };
        for refused in [ordered(&[0, last]), ordered(&[0, 2]), ordered(&[1, 1])] {
            assert!(
                editor
                    .create_probe("Boundary".into(), [1, 2, 3], probe(refused))
                    .is_err()
            );
        }
        let id = editor
            .create_probe("Boundary".into(), [1, 2, 3], probe(ordered(&[last, 0])))
            .unwrap();
        crate::topology_persistence::save(&editor.document).unwrap();
        let mut reordered = editor.document.model.probes[0].clone();
        assert_eq!(reordered.id, id);
        reordered.target = probe(ordered(&[0, last]));
        assert!(editor.update_probe(reordered).is_err());
        crate::topology_persistence::save(&editor.document).unwrap();
    }
}
