//! A curve's ends: loosening one from its junction, detaching it, attaching
//! it, and welding it onto whatever it was dropped on, two loose ends fusing
//! into one curve.

use super::*;

impl TopologyEditor {
    /// Frees an end from its junction and does nothing more, as a detach did
    /// until 2026-11-03: the end left where it was attached and a divider's
    /// two faces not merged. An autosave from before then may hold a draft so
    /// left, which a weld must still mend.
    #[cfg(test)]
    pub(crate) fn loosen_endpoint(&mut self, curve: CurveId, endpoint: usize) {
        let mut candidate = self.document.model.clone();
        let target = candidate
            .draft
            .geometry
            .curves
            .iter_mut()
            .find(|candidate| candidate.id == curve)
            .expect("the curve to loosen");
        let node = if endpoint == 0 {
            0
        } else {
            target.nodes.len() - 1
        };
        target.nodes[node].vertex = None;
        prune_unreferenced_vertices(&mut candidate.draft.geometry);
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
    }

    /// Frees `endpoint` of open `curve` from its junction, as one edit that
    /// leaves the draft valid: the end is pulled back along the curve off
    /// what it was attached to, and a divider's two faces, which its circuit
    /// no longer separates, merge into the region `keep_region` names. Until
    /// it is named, a detach that merges reports the regions it would fold
    /// together and changes nothing.
    pub fn detach_endpoint(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        keep_region: Option<RegionId>,
    ) -> Result<TopologyDetachOutcome, String> {
        let revision = self.revision.wrapping_add(1);
        // A draft already invalid, or not yet validated and invalid, would
        // refuse the detach for what it already was.
        if matches!(self.acceptance, TopologyAcceptance::Invalid(_))
            || self.acceptance == TopologyAcceptance::Pending
                && self.document.model.draft.compile(revision).is_err()
        {
            return Err("Resolve the invalid draft before detaching".into());
        }
        let mut candidate = self.document.model.clone();
        let target = candidate
            .draft
            .geometry
            .curves
            .iter_mut()
            .find(|candidate| candidate.id == curve)
            .ok_or("Curve no longer exists")?;
        if !target.spline.is_open() || !matches!(endpoint, 0 | 1) {
            return Err("Choose the start or end of an open curve".into());
        }
        let node = if endpoint == 0 {
            0
        } else {
            target.nodes.len() - 1
        };
        if target.nodes[node].vertex.take().is_none() {
            return Err("Endpoint is already free".into());
        }
        prune_unreferenced_vertices(&mut candidate.draft.geometry);
        let freed = candidate.draft.geometry.clone();
        let mut refusal = None;
        let mut pulled = None;
        for share in DETACH_PULL_BACK {
            let mut geometry = freed.clone();
            let control = pull_back_end(&mut geometry, curve, endpoint, share)?;
            match compile_topology(&geometry, revision) {
                Ok(topology) => {
                    pulled = Some((geometry, control, topology));
                    break;
                }
                Err(issue) => refusal = Some(issue),
            }
        }
        let Some((geometry, control, topology)) = pulled else {
            return Err(match refusal {
                Some(issue) => format!("This end cannot come free here: {issue}"),
                None => "This end cannot come free here".into(),
            });
        };
        candidate.draft.geometry = geometry;
        // Nothing is deleted by a detach, so every anchor still resolves; two
        // of them resolving to one face is the whole question.
        let landings = weld_landings(&candidate, &topology)?;
        if landings.merges.len() > 1 {
            return Err(
                "This detach would merge subdomains in more than one place; detach a smaller part"
                    .into(),
            );
        }
        if landings.merge().is_some() && keep_region.is_none() {
            return Ok(TopologyDetachOutcome::NeedsSurvivor(landings.choices()));
        }
        // Settled even with nothing to ask: two anchors that name no region
        // between them, holes run together, still have to become one.
        let settlement = settle_merge(&mut candidate, &topology, &landings, keep_region)?;
        candidate
            .draft
            .compile(revision)
            .map_err(|issue| issue.to_string())?;
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(TopologyDetachOutcome::Detached(TopologyDetach {
            curve,
            control,
            removed_regions: settlement.removed_regions,
            region_remaps: settlement.region_remaps,
            removed_probes: settlement.removed_probes,
        }))
    }

    pub fn attach_endpoint(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        target: TopologyAttachment,
    ) -> Result<Vec<TopologySpanSplit>, String> {
        if matches!(target, TopologyAttachment::LooseEnd { .. }) {
            return Err("Weld loose ends with weld_endpoint".into());
        }
        let compiled = self
            .compiled_draft
            .as_ref()
            .unwrap_or(&self.compiled_accepted)
            .clone();
        let mut candidate = self.document.model.clone();
        let (source_region, span_splits) =
            self.attach_end_to_vertex(&mut candidate, &compiled, curve, endpoint, target)?;
        if let Ok(topology) =
            compile_topology(&candidate.draft.geometry, self.revision.wrapping_add(1))
        {
            self.assign_new_faces(&mut candidate.draft, &topology, curve, source_region, None)?;
        }
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(span_splits)
    }

    /// Materialises `target` as a vertex and pins one free end of `curve` onto
    /// it. Shared by [`Self::attach_endpoint`] and [`Self::weld_endpoint`].
    fn attach_end_to_vertex(
        &mut self,
        candidate: &mut TopologyDocumentModel,
        compiled: &CompiledTopologyScene,
        curve: CurveId,
        endpoint: usize,
        target: TopologyAttachment,
    ) -> Result<(Option<RegionId>, Vec<TopologySpanSplit>), String> {
        let dragged = candidate
            .draft
            .geometry
            .curve(curve)
            .ok_or("Curve no longer exists")?;
        let source_face = attached_end_face(compiled, dragged, target)?;
        let source_region = compiled
            .assignments
            .iter()
            .find(|assignment| assignment.face == source_face)
            .map(|assignment| assignment.region)
            .ok_or("Attachment face no longer exists")?;
        loose_end_node(
            candidate
                .draft
                .geometry
                .curve(curve)
                .ok_or("Curve no longer exists")?,
            endpoint,
        )?;
        let mut span_splits = vec![];
        let (vertex, point) = self.materialize_attachment(
            &mut candidate.draft,
            &mut candidate.probes,
            target,
            &mut span_splits,
        )?;
        // A curve may attach to itself, and the split that made the junction
        // then inserted a node ahead of the tip, so locate the tip again.
        let node = loose_end_node(
            candidate
                .draft
                .geometry
                .curve(curve)
                .ok_or("Curve no longer exists")?,
            endpoint,
        )?;
        let attached = candidate
            .draft
            .geometry
            .curves
            .iter_mut()
            .find(|candidate| candidate.id == curve)
            .ok_or("Curve no longer exists")?;
        attached
            .spline
            .set_node_point(node, point)
            .map_err(|error| error.to_string())?;
        attached.nodes[node].vertex = Some(vertex);
        Ok((source_region, span_splits))
    }

    /// Welds a loose end onto whatever the user dropped it on. Two loose ends
    /// fuse into one curve (or close a loop when they belong to the same
    /// curve); a junction, an outer side, a curve interior, or a vertex-less
    /// breakpoint gains an arm. The arrangement must compile afterwards or the
    /// weld is refused and only the drag remains.
    ///
    /// A weld that folds two subdomains into one face reports the regions
    /// rather than performing it, so the caller can ask which material
    /// survives and weld again with the answer.
    pub fn weld_endpoint(
        &mut self,
        curve: CurveId,
        endpoint: usize,
        target: TopologyAttachment,
        keep_region: Option<RegionId>,
    ) -> Result<TopologyWeldOutcome, String> {
        // A weld that turns out to need an answer must leave nothing behind,
        // the id allocators included: the caller asks and welds again, and the
        // ids the first attempt reserved would otherwise be spent twice.
        let allocators = (self.next_curve, self.next_span, self.next_region);
        let compiled = self
            .compiled_draft
            .as_ref()
            .unwrap_or(&self.compiled_accepted)
            .clone();
        let mut candidate = self.document.model.clone();
        let dragged = candidate
            .draft
            .geometry
            .curve(curve)
            .ok_or("Curve no longer exists")?
            .clone();
        let node = loose_end_node(&dragged, endpoint)?;
        let region_at = |point: Point2| {
            compiled.topology.face_at(point).and_then(|face| {
                compiled
                    .assignments
                    .iter()
                    .find(|assignment| assignment.face == face)
                    .and_then(|assignment| assignment.region)
            })
        };
        let mut span_splits = vec![];
        let mut seam_control = None;
        let mut face_curve = curve;
        let source_region;
        match target {
            TopologyAttachment::LooseEnd {
                curve: other,
                endpoint: other_end,
            } if other == curve => {
                if other_end == endpoint {
                    return Err("Choose a different end to weld to".into());
                }
                let CurveSpline::Open(spline) = &dragged.spline else {
                    return Err("Curve is already closed".into());
                };
                source_region = region_at(open_spline_midpoint(spline));
                // A single span cannot become a loop: a periodic cubic needs
                // four controls. Refine first, exactly, so the weld still lands.
                refine_curve_to_spans(&mut candidate, &mut self.next_span, curve, 2)?;
                close_curve_geometry(&mut candidate, curve)?;
                seam_control =
                    candidate
                        .draft
                        .geometry
                        .curve(curve)
                        .and_then(|closed| match &closed.spline {
                            CurveSpline::Closed(spline) => Some(spline.controls().len() - 1),
                            CurveSpline::Open(_) => None,
                        });
            }
            TopologyAttachment::LooseEnd {
                curve: other,
                endpoint: other_end,
            } => {
                let other_curve = candidate
                    .draft
                    .geometry
                    .curve(other)
                    .ok_or("Attachment curve no longer exists")?;
                let other_node = loose_end_node(other_curve, other_end)?;
                let tip = other_curve
                    .spline
                    .node_point(other_node)
                    .ok_or("Attachment curve end no longer exists")?;
                source_region = region_at(tip);
                let record = join_curves(&mut candidate, (other, other_node), (curve, node))?;
                face_curve = record.survivor;
                seam_control = Some(record.seam_control);
            }
            _ => {
                let (region, splits) =
                    self.attach_end_to_vertex(&mut candidate, &compiled, curve, endpoint, target)?;
                source_region = region;
                span_splits = splits;
            }
        }
        // A join can leave the curve's other end free; a transmitting span
        // there is as valid as anywhere, so the curve keeps every behaviour.
        let topology = compile_topology(&candidate.draft.geometry, self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        self.assign_new_faces(
            &mut candidate.draft,
            &topology,
            face_curve,
            source_region,
            None,
        )?;
        // Nothing is deleted by a weld, so every anchor still resolves; two of
        // them resolving to one face is the whole question.
        let landings = weld_landings(&candidate, &topology)?;
        if landings.merges.len() > 1 {
            return Err(
                "This weld would merge subdomains in more than one place; weld a smaller part"
                    .into(),
            );
        }
        let settlement = match (landings.merge(), keep_region) {
            (None, _) => MergeSettlement::default(),
            (Some(_), None) => {
                (self.next_curve, self.next_span, self.next_region) = allocators;
                return Ok(TopologyWeldOutcome::NeedsSurvivor(landings.choices()));
            }
            (Some(_), Some(_)) => settle_merge(&mut candidate, &topology, &landings, keep_region)?,
        };
        candidate
            .draft
            .compile(self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(TopologyWeldOutcome::Welded(TopologyWeld {
            curve: face_curve,
            seam_control,
            span_splits,
            removed_regions: settlement.removed_regions,
            region_remaps: settlement.region_remaps,
            removed_probes: settlement.removed_probes,
        }))
    }
}

/// The face a curve being welded belongs to. The same reasoning as
/// `open_curve_face`, with the curve already in the document standing in for
/// the one being drawn: its own path answers which side of the boundary it is
/// on, and the end being attached only has to reach that face. A target that
/// names one face on its own is left to settle it.
fn attached_end_face(
    compiled: &CompiledTopologyScene,
    curve: &TopologyCurve,
    target: TopologyAttachment,
) -> Result<FaceId, String> {
    let faces = attachment_faces(target, compiled);
    if faces.len() < 2 {
        return attachment_face(target, compiled);
    }
    let Ok(period) = open_period(curve) else {
        return attachment_face(target, compiled);
    };
    for fraction in [0.5, 0.25, 0.75] {
        if let Some(face) = compiled
            .topology
            .face_at(evaluate_curve(curve, period * fraction))
            && faces.contains(&face)
        {
            return Ok(face);
        }
    }
    attachment_face(target, compiled)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CurveEnd {
    Start,
    End,
}

fn curve_end(curve: &TopologyCurve, node: usize) -> Result<CurveEnd, String> {
    if node == 0 {
        Ok(CurveEnd::Start)
    } else if node + 1 == curve.nodes.len() {
        Ok(CurveEnd::End)
    } else {
        Err("Weld a curve at one of its ends".into())
    }
}

fn open_period(curve: &TopologyCurve) -> Result<f64, String> {
    match &curve.spline {
        CurveSpline::Open(spline) => Ok(spline.period()),
        CurveSpline::Closed(_) => Err("Only open curves can be welded".into()),
    }
}

/// Fuses two open curves whose named ends are both free into one curve. The
/// stationary curve keeps its identity and direction; the absorbed curve is
/// reversed when the ends demand it and disappears. Span ids survive, every
/// face anchor and boundary probe on either curve is carried onto the result,
/// and the seam is an ordinary C0 breakpoint with no vertex. Nothing is
/// compiled here: callers validate the arrangement afterwards.
pub(super) fn join_curves(
    model: &mut TopologyDocumentModel,
    stationary: (CurveId, usize),
    absorbed: (CurveId, usize),
) -> Result<JoinRecord, String> {
    let (s_id, s_node) = stationary;
    let (a_id, a_node) = absorbed;
    if s_id == a_id {
        return Err("Choose two different curves to weld".into());
    }
    let geometry = &model.draft.geometry;
    let s = geometry
        .curve(s_id)
        .ok_or("Curve no longer exists")?
        .clone();
    let mut a = geometry
        .curve(a_id)
        .ok_or("Curve no longer exists")?
        .clone();
    let s_end = curve_end(&s, s_node)?;
    let a_end = curve_end(&a, a_node)?;
    if s.nodes[s_node].vertex.is_some() || a.nodes[a_node].vertex.is_some() {
        return Err("Both curve ends must be free to weld them".into());
    }
    open_period(&s)?;
    open_period(&a)?;
    // Pin the absorbed end onto the stationary tip so the seam control `join`
    // averages is exact.
    let tip = s
        .spline
        .node_point(s_node)
        .ok_or("Curve end no longer exists")?;
    a.spline
        .set_node_point(a_node, tip)
        .map_err(|error| error.to_string())?;
    // The joined spline runs head -> tail; the stationary curve is never
    // reversed, so the absorbed one turns around when the ends demand it.
    let (head, tail, a_reversed) = match (s_end, a_end) {
        (CurveEnd::End, CurveEnd::Start) => (s.clone(), a, false),
        (CurveEnd::End, CurveEnd::End) => (
            s.clone(),
            a.reversed().map_err(|issue| issue.to_string())?,
            true,
        ),
        (CurveEnd::Start, CurveEnd::End) => (a, s.clone(), false),
        (CurveEnd::Start, CurveEnd::Start) => (
            a.reversed().map_err(|issue| issue.to_string())?,
            s.clone(),
            true,
        ),
    };
    let head_is_s = s_end == CurveEnd::End;
    let (CurveSpline::Open(head_spline), CurveSpline::Open(tail_spline)) =
        (&head.spline, &tail.spline)
    else {
        return Err("Only open curves can be welded".into());
    };
    let head_period = head_spline.period();
    let tail_period = tail_spline.period();
    // (reversed, offset, period) for every parameter that lived on S or on A.
    let (s_map, a_map) = if head_is_s {
        (
            (false, 0.0, head_period),
            (a_reversed, head_period, tail_period),
        )
    } else {
        (
            (false, head_period, tail_period),
            (a_reversed, 0.0, head_period),
        )
    };
    let spline = head_spline
        .clone()
        .join(tail_spline.clone(), 1.0e-9)
        .map_err(|error| match error {
            SplineError::ControlCount => {
                "The welded curve would have too many control points".to_owned()
            }
            other => other.to_string(),
        })?;
    let seam_node = head.spans.len();
    let seam_control = spline
        .span_control_indices(seam_node - 1)
        .ok_or("Welded curve lost its seam")?[3];
    let spans = head
        .spans
        .iter()
        .chain(&tail.spans)
        .copied()
        .collect::<Vec<_>>();
    // The two seam nodes collapse into one, which is free by construction.
    let nodes = head.nodes[..seam_node]
        .iter()
        .chain(&tail.nodes)
        .copied()
        .collect::<Vec<_>>();
    let mut joined = TopologyCurve::new(s_id, CurveSpline::Open(spline), spans)
        .map_err(|issue| issue.to_string())?;
    if nodes.len() != joined.nodes.len() {
        return Err("Welded curve has inconsistent nodes".into());
    }
    joined.nodes = nodes;
    let absorbed_far_node = if head_is_s { joined.nodes.len() - 1 } else { 0 };

    let remap = |curve: CurveId, parameter: f64| -> Option<(f64, bool)> {
        let (reversed, offset, period) = if curve == s_id {
            s_map
        } else if curve == a_id {
            a_map
        } else {
            return None;
        };
        let local = if reversed {
            period - parameter
        } else {
            parameter
        };
        Some((offset + local, reversed))
    };
    for assignment in &mut model.draft.face_assignments {
        let FaceAnchor::Curve {
            curve,
            side,
            parameter,
            ..
        } = &mut assignment.anchor
        else {
            continue;
        };
        let Some((mapped, reversed)) = remap(*curve, *parameter) else {
            continue;
        };
        if reversed {
            *side = side.opposite();
        }
        *parameter = mapped;
        *curve = s_id;
    }
    for probe in &mut model.probes {
        let TopologyProbeTarget::Boundary(target) = &mut probe.target else {
            continue;
        };
        if target.curve == a_id && a_reversed {
            target.spans.reverse();
            target.reversed = !target.reversed;
            target.side = target.side.opposite();
        }
        if target.curve == a_id || target.curve == s_id {
            target.curve = s_id;
        }
    }
    let curves = &mut model.draft.geometry.curves;
    let position = curves
        .iter()
        .position(|curve| curve.id == s_id)
        .ok_or("Curve no longer exists")?;
    curves[position] = joined;
    curves.retain(|curve| curve.id != a_id);
    Ok(JoinRecord {
        survivor: s_id,
        absorbed: a_id,
        seam_node,
        seam_control,
        absorbed_far_node,
    })
}

pub(super) fn close_curve_geometry(
    model: &mut TopologyDocumentModel,
    curve_id: CurveId,
) -> Result<(), String> {
    let curve = model
        .draft
        .geometry
        .curves
        .iter_mut()
        .find(|curve| curve.id == curve_id)
        .ok_or("Curve no longer exists")?;
    let CurveSpline::Open(spline) = &curve.spline else {
        return Err("Curve is already closed".into());
    };
    let last = curve.nodes.len() - 1;
    if curve.nodes[0].vertex.is_some() || curve.nodes[last].vertex.is_some() {
        return Err("Both curve ends must be free to close the loop".into());
    }
    if curve.spans.len() < 2 {
        return Err("Add a control point before closing a single-span curve".into());
    }
    let mut spline = spline.clone();
    let start = spline.evaluate(0.0);
    spline
        .set_breakpoint_point(last, start)
        .map_err(|error| error.to_string())?;
    let closed = spline.close(1.0e-9).map_err(|error| error.to_string())?;
    curve.spline = CurveSpline::Closed(closed);
    curve.nodes.pop();
    Ok(())
}

fn open_spline_midpoint(spline: &OpenCubicSpline) -> Point2 {
    spline.evaluate(spline.period() * 0.5)
}

/// Rebuilds the authored face assignments after a removal compiled. `live`
/// pairs every surviving anchor with the face it now resolves to; `forced`
/// names the faces whose region the removal decided — the merged face takes the
/// survivor, a face that lost its only anchor keeps its region under a fresh
/// one. Every other face must have inherited exactly one anchor.
/// Where a weld's authored assignments land. A weld deletes nothing, so every
/// anchor still resolves and there is nothing vanishing to account for.
fn weld_landings(
    candidate: &TopologyDocumentModel,
    topology: &TopologySnapshot,
) -> Result<Landings, String> {
    let mut faces = BTreeMap::<FaceId, Landing>::new();
    let mut live = vec![];
    for assignment in &candidate.draft.face_assignments {
        let face = assignment
            .anchor
            .resolve(topology)
            .map_err(|issue| issue.to_string())?;
        faces.entry(face).or_default().live.push(*assignment);
        live.push((face, *assignment));
    }
    Ok(Landings::new(faces, live, BTreeSet::new()))
}

/// Drops only the vertices nothing references at all. Detaching one arm of a
/// shared junction uses this rather than [`prune_dangling_junctions`]: the other
/// arm keeps its breakpoint, so re-attaching to the same junction restores the
/// scene exactly instead of materialising a second vertex beside the first.
/// How far a detached end is pulled back along its end tangent, as shares of
/// the way to the control before it, tried in turn: 0.3 takes it about a
/// tenth of its end span back from where it was attached, beside it, where it
/// can be taken, and an end too short for that to clear what it touched goes
/// further. Short of that control, the curve cannot fold back on itself, as
/// it does where the end control is set past it.
const DETACH_PULL_BACK: [f64; 3] = [0.3, 0.6, 0.9];

/// Moves `endpoint` of open `curve` back along its end tangent, `share` of
/// the way to the control before it, as a drag of its end control would,
/// and answers that control.
fn pull_back_end(
    geometry: &mut TopologyGeometry,
    curve: CurveId,
    endpoint: usize,
    share: f64,
) -> Result<usize, String> {
    let owner = geometry
        .curves
        .iter_mut()
        .find(|candidate| candidate.id == curve)
        .ok_or("Curve no longer exists")?;
    let CurveSpline::Open(spline) = &mut owner.spline else {
        return Err("Choose the start or end of an open curve".into());
    };
    let last = spline.controls().len() - 1;
    let (control, before) = if endpoint == 0 {
        (0, 1)
    } else {
        (last, last - 1)
    };
    let point = spline.controls()[control].lerp(spline.controls()[before], share);
    spline
        .set_control(control, point)
        .map_err(|error| error.to_string())?;
    geometry
        .synchronize_vertices()
        .map_err(|issue| issue.to_string())?;
    Ok(control)
}

fn prune_unreferenced_vertices(geometry: &mut TopologyGeometry) {
    prune_vertices(geometry, |_, references| references == 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::probes::probe_definition_valid;
    use crate::topology_editor::test_support::*;

    #[test]
    fn a_weld_that_merges_subdomains_asks_before_it_welds() {
        let (mut editor, divider, onto) = divider_welded_onto_a_free_baffle();
        let before = editor.document.model.clone();
        let allocators = (editor.next_curve, editor.next_span, editor.next_region);
        let history = editor.history_len();

        let outcome = editor.weld_endpoint(divider, 1, onto, None).unwrap();
        let TopologyWeldOutcome::NeedsSurvivor(choices) = outcome else {
            panic!("the weld went ahead: {outcome:?}");
        };
        assert_eq!(choices.len(), 2, "{choices:?}");
        assert_eq!(
            editor.document.model, before,
            "nothing is welded until it is answered"
        );
        assert_eq!(
            (editor.next_curve, editor.next_span, editor.next_region),
            allocators,
            "a question spends no ids"
        );
        assert_eq!(editor.history_len(), history);

        let kept = choices[1];
        let TopologyWeldOutcome::Welded(weld) =
            editor.weld_endpoint(divider, 1, onto, Some(kept)).unwrap()
        else {
            panic!("the answered weld still asks");
        };
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert_eq!(weld.removed_regions.len(), 1);
        assert_eq!(editor.history_len(), (history.0 + 1, history.1));
    }

    /// The same weld, answered with each candidate. Region 1 keeps the
    /// exterior identity either way, so the answer decides the material rather
    /// than the id. The divider is a baffle, whose face takes its parent's
    /// material, so one of the two is given another first: with one material
    /// on both, any survivor read right (VER-21 of the 2026-10-20 review).
    #[test]
    fn the_weld_survivor_decides_which_material_is_left() {
        for answer in 0..2 {
            let (mut editor, divider, onto) = divider_welded_onto_a_free_baffle();
            let TopologyWeldOutcome::NeedsSurvivor(choices) =
                editor.weld_endpoint(divider, 1, onto, None).unwrap()
            else {
                panic!("the weld went ahead");
            };
            let material = editor.add_material().unwrap();
            editor.set_region_material(choices[1], material).unwrap();
            settle(&mut editor);
            let materials = choices
                .iter()
                .map(|region| {
                    editor
                        .document
                        .model
                        .draft
                        .region(*region)
                        .unwrap()
                        .material
                })
                .collect::<Vec<_>>();
            assert_ne!(materials[0], materials[1]);
            let TopologyWeldOutcome::Welded(_) = editor
                .weld_endpoint(divider, 1, onto, Some(choices[answer]))
                .unwrap()
            else {
                panic!("the answered weld still asks");
            };
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            assert_eq!(editor.document.model.draft.regions.len(), 1);
            let left = editor.document.model.draft.regions[0];
            assert_eq!(
                left.material, materials[answer],
                "the chosen material survived"
            );
        }
    }

    /// Attaching both ends of a free separator is when it finally divides, and
    /// the daughter face inherits the material of the region it was cut out of,
    /// rather than whatever the draw panel had selected when the curve was
    /// drawn, which by then is long forgotten.
    #[test]
    fn a_separator_attached_later_inherits_the_material_it_divides() {
        let mut editor = TopologyEditor::default();
        let ring = subdomain_ring(&mut editor, Point2::new(0.03, 0.05), 0.45);
        let enclosing_material = editor.add_material().unwrap();
        let drawn_material = editor.add_material().unwrap();
        let enclosing_region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .map(|region| region.id)
            .find(|region| *region != BACKGROUND_REGION)
            .expect("the ring's own region");
        editor
            .set_region_material(enclosing_region, enclosing_material)
            .unwrap();
        settle(&mut editor);

        let (start_point, start) = span_anchor(&editor, ring, 0, false);
        let (end_point, end) = span_anchor(&editor, ring, 4, false);
        // Strictly inside: until its ends are attached the separator must touch
        // nothing, or the two curves meet with no junction between them.
        let centre = Point2::new(0.03, 0.05);
        let inset = |point: Point2| {
            Point2::new(
                centre.x + (point.x - centre.x) * 0.8,
                centre.y + (point.y - centre.y) * 0.8,
            )
        };
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![inset(start_point), centre, inset(end_point)])
                    .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: drawn_material,
                },
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        assert_eq!(
            editor.document.model.draft.regions.len(),
            2,
            "free ends divide nothing yet"
        );

        editor.attach_endpoint(separator, 0, start).unwrap();
        settle(&mut editor);
        assert_eq!(
            editor.document.model.draft.regions.len(),
            2,
            "one attached end still divides nothing"
        );
        editor.attach_endpoint(separator, 1, end).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

        let daughter = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.id != BACKGROUND_REGION && region.id != enclosing_region)
            .expect("the ring's interior was divided");
        assert_eq!(
            daughter.material, enclosing_material,
            "the daughter keeps what it was cut out of"
        );
        assert_ne!(daughter.material, drawn_material);
    }

    /// A wall-to-wall divider, separator or reflecting baffle, with an end
    /// detached divides nothing, so its two faces merge, and the detach asks
    /// which region keeps the merged face before it changes anything. Once
    /// answered it is one edit with a valid draft, the freed end pulled back
    /// off the side, and one undo restores the divider. Until 2026-11-03 the
    /// detach left the end on the side, an invalid draft, and dragged off,
    /// the merged face kept both regions' anchors: two anchors claimed one
    /// subdomain, every later edit was refused, and only undo or attaching
    /// the end again mended it.
    #[test]
    fn detaching_a_divider_asks_which_region_survives_and_leaves_a_valid_draft() {
        for purpose in [
            OpenCurvePurpose::SubdomainSeparator {
                material: DEFAULT_MATERIAL,
            },
            OpenCurvePurpose::BoundaryBaffle,
        ] {
            let mut editor = TopologyEditor::default();
            let other = editor.add_material().unwrap();
            settle(&mut editor);
            let purpose = match purpose {
                OpenCurvePurpose::SubdomainSeparator { .. } => {
                    OpenCurvePurpose::SubdomainSeparator { material: other }
                }
                purpose => purpose,
            };
            let divider = editor
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![
                        Point2::new(0.0, -0.8),
                        Point2::new(0.0, 0.0),
                        Point2::new(0.0, 0.8),
                    ])
                    .unwrap(),
                    purpose,
                    Some(outer(OuterSide::Bottom, 0.5)),
                    Some(outer(OuterSide::Top, 0.5)),
                )
                .unwrap()
                .curve;
            settle(&mut editor);
            let divided = editor.document.model.clone();
            let history = editor.history_len();
            assert_eq!(divided.draft.regions.len(), 2, "{purpose:?}");

            let outcome = editor.detach_endpoint(divider, 0, None).unwrap();
            let TopologyDetachOutcome::NeedsSurvivor(choices) = outcome else {
                panic!("{purpose:?}: the detach went ahead: {outcome:?}");
            };
            assert_eq!(choices.len(), 2, "{purpose:?}: {choices:?}");
            assert_eq!(
                editor.document.model, divided,
                "nothing changes until it is answered"
            );
            assert_eq!(editor.history_len(), history);

            let kept = *choices
                .iter()
                .find(|region| **region != BACKGROUND_REGION)
                .unwrap();
            let kept_material = divided.draft.region(kept).unwrap().material;
            let outcome = editor.detach_endpoint(divider, 0, Some(kept)).unwrap();
            let TopologyDetachOutcome::Detached(detached) = outcome else {
                panic!("{purpose:?}: answered, the detach asked again: {outcome:?}");
            };
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid, "{purpose:?}");
            let draft = &editor.document.model.draft;
            assert_eq!(draft.regions.len(), 1, "{purpose:?}");
            assert_eq!(
                draft.region(BACKGROUND_REGION).unwrap().material,
                kept_material,
                "{purpose:?}: the exterior takes the kept region's material"
            );
            assert_eq!(detached.removed_regions, vec![kept], "{purpose:?}");
            let curve = draft.geometry.curve(divider).unwrap();
            assert_eq!(curve.nodes[0].vertex, None, "{purpose:?}");
            let CurveSpline::Open(spline) = &curve.spline else {
                panic!("the divider closed");
            };
            assert_eq!(detached.control, 0);
            let tip = spline.controls()[0];
            let gap = tip.y - draft.geometry.domain.min_y;
            assert!(
                gap > 10.0 * WORLD_TOLERANCE && gap < 0.25,
                "{purpose:?}: the freed end stands {gap} off the side"
            );
            assert_eq!(editor.history_len(), (history.0 + 1, 0), "one edit");

            assert!(editor.undo());
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            assert_eq!(
                editor.document.model, divided,
                "{purpose:?}: one undo restores it"
            );
        }
    }

    /// A curve that divides nothing detaches without a question, its end
    /// pulled back off the side; on a draft already invalid a detach is
    /// refused, so a merge it causes is never left unsettled.
    #[test]
    fn detaching_a_curve_that_divides_nothing_asks_nothing() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, -0.8),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, 0.5),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(outer(OuterSide::Bottom, 0.5)),
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        let outcome = editor.detach_endpoint(curve, 0, None).unwrap();
        let TopologyDetachOutcome::Detached(detached) = outcome else {
            panic!("a free curve asked: {outcome:?}");
        };
        assert!(detached.removed_regions.is_empty());
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(editor.document.model.draft.geometry.vertices.is_empty());
        let error = editor.detach_endpoint(curve, 0, None).unwrap_err();
        assert!(error.contains("already free"), "{error}");

        let mut editor = TopologyEditor::default();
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
        // Its middle dragged out of the domain.
        editor
            .set_control(divider, 1, Point2::new(9.0, 0.0))
            .unwrap();
        settle(&mut editor);
        assert!(matches!(editor.acceptance, TopologyAcceptance::Invalid(_)));
        let before = editor.document.model.clone();
        let error = editor.detach_endpoint(divider, 0, None).unwrap_err();
        assert!(error.contains("invalid draft"), "{error}");
        assert_eq!(editor.document.model, before);
    }

    /// Detaching one arm of a shared junction must leave the other arm's
    /// breakpoint bound, so re-attaching to that junction restores the scene
    /// rather than materialising a second vertex beside the first.
    #[test]
    fn detaching_one_arm_keeps_the_junction_for_the_other() {
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.4),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let interior = editor
            .compiled_accepted
            .topology
            .face_at(Point2::default())
            .unwrap();
        let target = |editor: &TopologyEditor, index: usize| {
            let curve = editor.document.model.draft.geometry.curve(loop_id).unwrap();
            let span = curve.spans[index].id;
            let [a, b] = curve.spline.span_bounds(index).unwrap();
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
                    .is_ok_and(|face| face == interior)
                })
                .unwrap();
            (
                TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: loop_id,
                    span,
                    side,
                    parameter,
                }),
                evaluate_curve(curve, parameter),
            )
        };
        let (start, start_point) = target(&editor, 0);
        let (end, end_point) = target(&editor, 4);
        let separator = editor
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
        let host_links = |editor: &TopologyEditor| {
            editor
                .document
                .model
                .draft
                .geometry
                .curve(loop_id)
                .unwrap()
                .nodes
                .iter()
                .filter_map(|node| node.vertex)
                .collect::<Vec<_>>()
        };
        let before = host_links(&editor);
        assert_eq!(before.len(), 2, "both separator ends sit on the loop");
        let vertex = editor
            .document
            .model
            .draft
            .geometry
            .curve(separator.curve)
            .unwrap()
            .nodes[0]
            .vertex
            .unwrap();

        // The chord divided the loop's inside; freed, it divides nothing.
        let outcome = editor
            .detach_endpoint(separator.curve, 0, Some(BACKGROUND_REGION))
            .unwrap_err();
        assert!(outcome.contains("not adjacent"), "{outcome}");
        let TopologyDetachOutcome::NeedsSurvivor(choices) =
            editor.detach_endpoint(separator.curve, 0, None).unwrap()
        else {
            panic!("the chord's detach did not ask");
        };
        editor
            .detach_endpoint(separator.curve, 0, Some(choices[0]))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        // Off the chord, which still runs through the centre.
        let interior = editor
            .compiled_accepted
            .topology
            .face_at(Point2::new(0.2, 0.0))
            .unwrap();
        assert_eq!(
            host_links(&editor),
            before,
            "the loop keeps its breakpoint while the separator tip is free"
        );
        assert!(
            editor
                .document
                .model
                .draft
                .geometry
                .vertices
                .iter()
                .any(|candidate| candidate.id == vertex),
            "the junction survives for re-attachment"
        );

        editor
            .attach_endpoint(
                separator.curve,
                0,
                TopologyAttachment::Junction {
                    vertex,
                    face: interior,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(host_links(&editor), before);
        assert_eq!(
            editor.document.model.draft.geometry.vertices.len(),
            2,
            "re-attaching must not add a second vertex at the same junction"
        );
    }

    /// Detaching an outer-attached endpoint must take its vertex with it. An
    /// unreferenced outer vertex still subdivides its domain side and still
    /// draws a junction handle, so it reads as a ghost the user cannot remove.
    #[test]
    fn detaching_an_outer_endpoint_leaves_no_orphan_vertex() {
        let mut editor = TopologyEditor::default();
        let domain = editor.document.model.draft.geometry.domain;
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, domain.min_y),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, domain.max_y),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Bottom,
                    fraction: 0.5,
                })),
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Top,
                    fraction: 0.5,
                })),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.geometry.vertices.len(), 2);

        editor
            .detach_endpoint(edit.curve, 0, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let orphans = |editor: &TopologyEditor| {
            let referenced = editor
                .document
                .model
                .draft
                .geometry
                .curves
                .iter()
                .flat_map(|curve| &curve.nodes)
                .filter_map(|node| node.vertex)
                .collect::<BTreeSet<_>>();
            editor
                .document
                .model
                .draft
                .geometry
                .vertices
                .iter()
                .filter(|vertex| !referenced.contains(&vertex.id))
                .count()
        };
        assert_eq!(orphans(&editor), 0, "the detached outer vertex must go");
        assert_eq!(editor.document.model.draft.geometry.vertices.len(), 1);

        // Re-attaching somewhere else must not accumulate a second ghost.
        editor
            .set_control(edit.curve, 0, Point2::new(0.35, domain.min_y))
            .unwrap();
        editor
            .attach_endpoint(
                edit.curve,
                0,
                TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Bottom,
                    fraction: 0.75,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(orphans(&editor), 0);
        assert_eq!(editor.document.model.draft.geometry.vertices.len(), 2);
    }

    /// Every way two loose ends can meet fuses the curves into one: the
    /// stationary curve keeps its identity and direction, the dragged one turns
    /// around when it must, and the seam is a plain corner that can be smoothed.
    #[test]
    fn welding_loose_ends_fuses_curves_in_every_orientation() {
        let wall = SpanBehavior::Separated {
            left: FaceBoundaryCondition::Reflecting,
            right: FaceBoundaryCondition::Impedance { ratio: 1.0 },
            coupling: InternalBoundaryCoupling::Independent,
        };
        // (dragged end of a, target end of b, span order as (curve, index), a reversed)
        for (dragged, target, order, reversed) in [
            (1, 0, [(0, 0), (0, 1), (1, 0), (1, 1)], false),
            (1, 1, [(1, 0), (1, 1), (0, 1), (0, 0)], true),
            (0, 1, [(1, 0), (1, 1), (0, 0), (0, 1)], false),
            (0, 0, [(0, 1), (0, 0), (1, 0), (1, 1)], true),
        ] {
            let mut editor = TopologyEditor::default();
            let (a, b) = two_baffles(&mut editor);
            for span in &mut editor
                .document
                .model
                .draft
                .geometry
                .curves
                .iter_mut()
                .find(|curve| curve.id == a)
                .unwrap()
                .spans
            {
                span.behavior = wall;
            }
            let a_spans = span_ids(&editor, a);
            let b_spans = span_ids(&editor, b);
            let history = editor.history_len().0;
            let weld = editor
                .weld_for_test(
                    a,
                    dragged,
                    TopologyAttachment::LooseEnd {
                        curve: b,
                        endpoint: target,
                    },
                )
                .unwrap();
            settle(&mut editor);
            assert_eq!(
                editor.acceptance,
                TopologyAcceptance::Valid,
                "{dragged}->{target}"
            );
            assert_eq!(weld.curve, b);
            assert!(editor.document.model.draft.geometry.curve(a).is_none());
            let expected = order
                .iter()
                .map(|(which, index)| {
                    if *which == 0 {
                        a_spans[*index]
                    } else {
                        b_spans[*index]
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(span_ids(&editor, b), expected, "{dragged}->{target}");
            let joined = editor.document.model.draft.geometry.curve(b).unwrap();
            let CurveSpline::Open(spline) = &joined.spline else {
                panic!("welding two open curves keeps the result open");
            };
            let a_behavior = joined
                .spans
                .iter()
                .find(|span| span.id == a_spans[0])
                .unwrap()
                .behavior;
            assert_eq!(
                a_behavior,
                if reversed { wall.mirrored() } else { wall },
                "{dragged}->{target}"
            );
            assert_eq!(spline.continuity(2), Some(0), "the seam is a corner");
            assert_eq!(
                weld.seam_control,
                Some(spline.span_control_indices(1).unwrap()[3])
            );
            assert!(joined.nodes[2].vertex.is_none(), "no vertex at valence two");
            assert_eq!(editor.history_len().0, history + 1);
            editor.set_curve_continuity(b, 2, 2).unwrap();
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        }
    }

    #[test]
    fn welding_a_curve_onto_itself_closes_a_loop() {
        let mut editor = TopologyEditor::default();
        let curve = editor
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
        let spans = span_ids(&editor, curve);
        let history = editor.history_len().0;
        let weld = editor
            .weld_for_test(
                curve,
                1,
                TopologyAttachment::LooseEnd { curve, endpoint: 0 },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(weld.curve, curve);
        assert!(weld.seam_control.is_some());
        assert!(
            !editor
                .document
                .model
                .draft
                .geometry
                .curve(curve)
                .unwrap()
                .spline
                .is_open()
        );
        assert_eq!(span_ids(&editor, curve), spans);
        assert_eq!(
            editor.document.model.draft.regions.len(),
            2,
            "the loop encloses a face"
        );
        assert_eq!(editor.history_len().0, history + 1);

        let mut editor = TopologyEditor::default();
        let single = editor
            .create_open_curve(
                OpenCubicSpline::new(
                    vec![
                        Point2::new(-0.2, 0.0),
                        Point2::new(-0.45, 0.55),
                        Point2::new(0.45, 0.55),
                        Point2::new(0.2, 0.0),
                    ],
                    vec![1.0],
                )
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        let before = editor.document.model.clone();
        assert_eq!(
            editor
                .weld_for_test(
                    single,
                    1,
                    TopologyAttachment::LooseEnd {
                        curve: single,
                        endpoint: 1,
                    },
                )
                .unwrap_err(),
            "Choose a different end to weld to"
        );
        assert_eq!(editor.document.model, before);

        // One span cannot span a loop, so the weld refines the curve first.
        // Knot insertion is exact, so the closed curve runs where the open one
        // did, and the whole thing is still a single history entry.
        let history = editor.history_len().0;
        editor
            .weld_for_test(
                single,
                1,
                TopologyAttachment::LooseEnd {
                    curve: single,
                    endpoint: 0,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let closed = editor.document.model.draft.geometry.curve(single).unwrap();
        assert!(!closed.spline.is_open(), "the single span closed");
        assert_eq!(closed.spans.len(), 2, "refined to the smallest legal loop");
        assert_eq!(editor.history_len().0, history + 1);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model, before, "one undo restores one span");
    }

    /// A loose end dropped on a junction, a curve interior, or a vertex-less
    /// seam becomes an arm of that point; a curve cannot attach to itself.
    #[test]
    fn welding_a_loose_end_onto_junctions_interiors_and_seams() {
        let mut editor = TopologyEditor::default();
        let host = three_span_baffle(&mut editor);
        let free = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.4, 0.0), Point2::new(0.6, 0.0)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        let geometry = |editor: &TopologyEditor| editor.document.model.draft.geometry.clone();

        // Onto the outer junction the host hangs from.
        let vertex = geometry(&editor).curve(host).unwrap().nodes[0]
            .vertex
            .unwrap();
        let face = editor
            .compiled_draft
            .as_ref()
            .unwrap()
            .topology
            .vertices
            .iter()
            .find(|candidate| candidate.authored == Some(vertex))
            .unwrap()
            .traces[0]
            .face;
        let weld = editor
            .weld_for_test(free, 0, TopologyAttachment::Junction { vertex, face })
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(weld.seam_control.is_none() && weld.span_splits.is_empty());
        assert_eq!(
            geometry(&editor).curve(free).unwrap().nodes[0].vertex,
            Some(vertex)
        );
        assert!(editor.undo());
        settle(&mut editor);

        // Onto the host's interior: a new junction splits the span.
        let host_curve = geometry(&editor).curve(host).unwrap().clone();
        let [a, b] = host_curve.spline.span_bounds(1).unwrap();
        let weld = editor
            .weld_for_test(
                free,
                0,
                TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: host,
                    span: host_curve.spans[1].id,
                    side: CurveTraceSide::Right,
                    parameter: (a + b) * 0.5,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(weld.span_splits.len(), 1);
        assert_eq!(span_ids(&editor, host).len(), 4);
        let attached = geometry(&editor).curve(free).unwrap().nodes[0].vertex;
        assert!(attached.is_some());
        assert!(editor.undo());
        settle(&mut editor);

        // Onto the seam an earlier weld left: the breakpoint becomes the
        // junction, no span is split. Both baffles sit clear of the host.
        let baffle = |editor: &mut TopologyEditor, points: Vec<Point2>| {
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
        let first = baffle(
            &mut editor,
            vec![
                Point2::new(0.2, 0.6),
                Point2::new(0.3, 0.6),
                Point2::new(0.4, 0.6),
            ],
        );
        let second = baffle(
            &mut editor,
            vec![
                Point2::new(0.6, 0.6),
                Point2::new(0.7, 0.6),
                Point2::new(0.8, 0.6),
            ],
        );
        editor
            .weld_for_test(
                first,
                1,
                TopologyAttachment::LooseEnd {
                    curve: second,
                    endpoint: 0,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(
            geometry(&editor).curve(second).unwrap().nodes[2]
                .vertex
                .is_none()
        );
        let weld = editor
            .weld_for_test(
                free,
                0,
                TopologyAttachment::Breakpoint {
                    curve: second,
                    node: 2,
                    side: CurveTraceSide::Left,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(weld.span_splits.is_empty());
        assert_eq!(span_ids(&editor, second).len(), 4);
        let seam_vertex = geometry(&editor).curve(second).unwrap().nodes[2].vertex;
        assert!(seam_vertex.is_some());
        assert_eq!(
            geometry(&editor).curve(free).unwrap().nodes[0].vertex,
            seam_vertex
        );
        let seam = geometry(&editor)
            .curve(second)
            .unwrap()
            .spline
            .node_point(2)
            .unwrap();
        assert!(
            (geometry(&editor)
                .curve(free)
                .unwrap()
                .spline
                .node_point(0)
                .unwrap()
                - seam)
                .norm()
                < 1.0e-9
        );
    }

    /// A curve is as good a target as any other, including for its own loose
    /// end: the tip may land on one of its own breakpoints or inside one of its
    /// own spans, and the result is a loop hanging off a stem.
    #[test]
    fn a_loose_end_welds_onto_its_own_curve() {
        let hook = |editor: &mut TopologyEditor| {
            let id = editor
                .create_open_curve(
                    OpenCubicSpline::polyline(vec![
                        Point2::new(0.0, -0.4),
                        Point2::new(0.0, 0.0),
                        Point2::new(0.0, 0.3),
                        Point2::new(0.25, 0.15),
                        Point2::new(0.06, 0.03),
                    ])
                    .unwrap(),
                    OpenCurvePurpose::BoundaryBaffle,
                    None,
                    None,
                )
                .unwrap()
                .curve;
            settle(editor);
            id
        };

        // Onto one of its own vertex-less breakpoints: no span is split.
        let mut editor = TopologyEditor::default();
        settle(&mut editor);
        let id = hook(&mut editor);
        let spans_before = editor
            .document
            .model
            .draft
            .geometry
            .curve(id)
            .unwrap()
            .spans
            .len();
        let history = editor.history_len().0;
        editor
            .weld_for_test(
                id,
                1,
                TopologyAttachment::Breakpoint {
                    curve: id,
                    node: 1,
                    side: CurveTraceSide::Left,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let curve = editor.document.model.draft.geometry.curve(id).unwrap();
        assert_eq!(curve.spans.len(), spans_before, "a node needs no split");
        let vertex = curve.nodes[1]
            .vertex
            .expect("the breakpoint became a junction");
        assert_eq!(
            curve.nodes.last().unwrap().vertex,
            Some(vertex),
            "the tip joined the same junction"
        );
        assert_eq!(editor.history_len().0, history + 1);
        assert!(editor.undo());
        settle(&mut editor);
        assert!(
            editor
                .document
                .model
                .draft
                .geometry
                .curve(id)
                .unwrap()
                .nodes
                .iter()
                .all(|node| node.vertex.is_none()),
            "one undo unpicks the whole weld"
        );

        // Onto the inside of one of its own spans: that span splits, and the
        // tip is found again on the far side of the inserted node.
        let mut editor = TopologyEditor::default();
        settle(&mut editor);
        let id = hook(&mut editor);
        let curve = editor.document.model.draft.geometry.curve(id).unwrap();
        let span = curve.spans[0].id;
        let [a, b] = curve.spline.span_bounds(0).unwrap();
        let spans_before = curve.spans.len();
        editor
            .weld_for_test(
                id,
                1,
                TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: id,
                    span,
                    side: CurveTraceSide::Left,
                    parameter: (a + b) * 0.5,
                }),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let curve = editor.document.model.draft.geometry.curve(id).unwrap();
        assert_eq!(curve.spans.len(), spans_before + 1, "the span split");
        let vertex = curve.nodes[1]
            .vertex
            .expect("the split node is the junction");
        assert_eq!(
            curve.nodes.last().unwrap().vertex,
            Some(vertex),
            "the tip landed on it, not on a stale index"
        );
    }

    /// Reversing the absorbed curve keeps every dependency on the geometry it
    /// described: anchors flip side and map their parameter, boundary probes
    /// reverse their path, flip side, and toggle their direction.
    #[test]
    fn join_maps_anchors_and_probes_of_a_reversed_curve() {
        let mut editor = TopologyEditor::default();
        let (a, b) = two_baffles(&mut editor);
        let mut model = editor.document.model.clone();
        let a_spans = span_ids(&editor, a);
        let a_period = open_period(model.draft.geometry.curve(a).unwrap()).unwrap();
        let b_period = open_period(model.draft.geometry.curve(b).unwrap()).unwrap();
        let probed = 0.25 * a_period;
        model.draft.face_assignments.push(AuthoredFaceAssignment {
            anchor: FaceAnchor::Curve {
                curve: a,
                span: a_spans[0],
                side: CurveTraceSide::Left,
                parameter: probed,
            },
            region: Some(BACKGROUND_REGION),
        });
        model.probes.push(TopologyProbeDefinition {
            id: ProbeId(7),
            name: "wall".into(),
            color: [1, 2, 3],
            enabled: true,
            target: TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                curve: a,
                spans: a_spans.clone(),
                side: CurveTraceSide::Left,
                reversed: false,
                preset: ProbeSamplingPreset::Medium,
            }),
        });
        let expected_point = evaluate_curve(model.draft.geometry.curve(a).unwrap(), probed);
        let a_last = model.draft.geometry.curve(a).unwrap().nodes.len() - 1;
        let b_last = model.draft.geometry.curve(b).unwrap().nodes.len() - 1;
        // b's end meets a's end: b stays put, a turns around and follows.
        let record = join_curves(&mut model, (b, b_last), (a, a_last)).unwrap();
        assert_eq!((record.survivor, record.absorbed), (b, a));
        let FaceAnchor::Curve {
            curve,
            span,
            side,
            parameter,
        } = model.draft.face_assignments.last().unwrap().anchor
        else {
            panic!("the anchor stays a curve anchor");
        };
        assert_eq!((curve, span, side), (b, a_spans[0], CurveTraceSide::Right));
        assert!((parameter - (b_period + a_period - probed)).abs() < 1.0e-9);
        let joined = model.draft.geometry.curve(b).unwrap();
        assert!((evaluate_curve(joined, parameter) - expected_point).norm() < 1.0e-9);
        let TopologyProbeTarget::Boundary(target) = &model.probes.last().unwrap().target else {
            panic!("the probe stays a boundary probe");
        };
        assert_eq!(target.curve, b);
        assert_eq!(
            target.spans,
            a_spans.iter().rev().copied().collect::<Vec<_>>()
        );
        assert_eq!(target.side, CurveTraceSide::Right);
        assert!(target.reversed);
        assert!(probe_definition_valid(
            model.probes.last().unwrap(),
            &model.draft
        ));
    }

    /// A weld the arrangement rejects leaves the document as the drag left it.
    #[test]
    fn weld_that_breaks_the_arrangement_is_refused() {
        let mut editor = TopologyEditor::default();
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
            settle(&mut editor);
            curve
        };
        let a = baffle(vec![Point2::new(-0.5, 0.0), Point2::new(-0.3, 0.0)]);
        baffle(vec![Point2::new(0.0, -0.3), Point2::new(0.0, 0.3)]);
        let b = baffle(vec![Point2::new(0.3, 0.0), Point2::new(0.5, 0.0)]);
        let before = editor.document.model.clone();
        let history = editor.history_len();
        let error = editor
            .weld_for_test(
                a,
                1,
                TopologyAttachment::LooseEnd {
                    curve: b,
                    endpoint: 0,
                },
            )
            .unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(editor.document.model, before);
        assert_eq!(editor.history_len(), history);
    }
}
