//! Deleting curves and spans: what a selection deletes and which regions it
//! would merge, the removal planned on a copy of the document and applied
//! as one history entry, the cuts it makes, the faces it leaves dead and the
//! ends it joins again.

use super::*;

impl TopologyEditor {
    /// Active regions a removal would merge into one. More than one means the
    /// deletion merges subdomains and the caller must say which survives; a
    /// deletion that would merge subdomains in more than one place is refused
    /// here rather than asked about. The answer comes from compiling the whole
    /// removal, so it already accounts for curves it cuts or fuses.
    pub fn removal_choices(&self, target: &TopologyRemovalTarget) -> Result<Vec<RegionId>, String> {
        Ok(self.plan_removal(target)?.landings.choices())
    }

    /// `removal_choices` for one whole curve.
    pub fn curve_removal_choices(&self, curve: CurveId) -> Result<Vec<RegionId>, String> {
        self.removal_choices(&TopologyRemovalTarget::curve(curve))
    }

    /// What a span selection deletes, as one target.
    ///
    /// A curve every one of whose spans is selected goes whole. One curve may be
    /// selected in part, and is cut down to the spans outside a contiguous run.
    /// Two partly selected curves are refused: a cut is only defined against one
    /// contiguous run, and two of them are two questions about where the pieces
    /// land rather than one deletion.
    pub fn removal_target(
        &self,
        selected: &BTreeSet<CurveSpanId>,
    ) -> Result<TopologyRemovalTarget, String> {
        if selected.is_empty() {
            return Err("Select curve spans to delete".into());
        }
        let mut target = TopologyRemovalTarget::default();
        for curve in &self.document.model.draft.geometry.curves {
            if !curve.spans.iter().any(|span| selected.contains(&span.id)) {
                continue;
            }
            if curve.spans.iter().all(|span| selected.contains(&span.id)) {
                target.curves.insert(curve.id);
                continue;
            }
            if target.run.is_some() {
                return Err(
                    "Delete part of one curve at a time; whole curves may go together".into(),
                );
            }
            let run = contiguous_run(curve, selected)?.ok_or("Selected spans no longer exist")?;
            target.run = Some((curve.id, run));
        }
        if target.is_empty() {
            return Err("Selected spans no longer exist".into());
        }
        Ok(target)
    }

    /// `removal_choices` for a span selection.
    pub fn span_removal_choices(
        &self,
        selected: &BTreeSet<CurveSpanId>,
    ) -> Result<Vec<RegionId>, String> {
        self.removal_choices(&self.removal_target(selected)?)
    }

    /// Deletes everything the target names as one history entry, resolving any
    /// face merge with `keep_region`.
    ///
    /// A curve cut in part leaves the spans outside the run as open pieces, each
    /// span keeping its behaviour, and two loose ends left at a junction fuse
    /// into one curve. Nothing is demoted to a wall: an open curve may end in
    /// open space with a transmitting span (31c0d7e), which is how a wall is
    /// switched off, and a deletion used to turn every such curve in the scene
    /// back into one.
    pub fn remove(
        &mut self,
        target: &TopologyRemovalTarget,
        keep_region: Option<RegionId>,
    ) -> Result<TopologyRemoval, String> {
        let plan = self.plan_removal(target)?;
        let outcome = self.apply_removal(plan, keep_region)?;
        Ok(TopologyRemoval {
            pieces: outcome.pieces,
            joined: outcome.joined,
            removed_regions: outcome.removed_regions,
            region_remaps: outcome.region_remaps,
            removed_probes: outcome.removed_probes,
        })
    }

    /// `remove` for a span selection.
    pub fn remove_spans(
        &mut self,
        selected: &BTreeSet<CurveSpanId>,
        keep_region: Option<RegionId>,
    ) -> Result<TopologyRemoval, String> {
        let target = self.removal_target(selected)?;
        self.remove(&target, keep_region)
    }

    /// `remove` for one whole curve.
    pub fn remove_curve(
        &mut self,
        curve: CurveId,
        keep_region: Option<RegionId>,
    ) -> Result<TopologyRemoval, String> {
        self.remove(&TopologyRemovalTarget::curve(curve), keep_region)
    }

    /// Works a removal out on a copy of the document: cuts or removes the
    /// geometry, prunes dangling junctions, fuses loose ends the removal leaves at a
    /// two-arm junction, compiles, and finds where every old face landed. The
    /// editor is untouched and no id is allocated — a second cut piece takes the
    /// next curve id provisionally and `apply_removal` claims it.
    fn plan_removal(&self, target: &TopologyRemovalTarget) -> Result<RemovalPlan, String> {
        let compiled = self
            .compiled_draft
            .as_ref()
            .ok_or("Resolve the invalid draft before deleting")?;
        let mut candidate = self.document.model.clone();
        let mut removed_probes = vec![];
        let mut pieces = vec![];
        let mut provisional_curve = false;
        let mut dead_spans = BTreeSet::new();
        let mut touched = BTreeSet::new();
        let mut reparameterised = BTreeSet::new();
        // The curves that go whole first, so the cut below plans against the
        // geometry the rest of the deletion leaves - a junction the other
        // curves vacated is already gone by then.
        for curve_id in &target.curves {
            let curve = candidate
                .draft
                .geometry
                .curve(*curve_id)
                .ok_or("Curve no longer exists")?
                .clone();
            touched.extend(curve.nodes.iter().filter_map(|node| node.vertex));
            dead_spans.extend(curve.spans.iter().map(|span| span.id));
            candidate
                .draft
                .geometry
                .curves
                .retain(|candidate| candidate.id != *curve_id);
            reparameterised.insert(*curve_id);
        }
        if !target.curves.is_empty() {
            candidate.probes.retain(|probe| {
                let gone = matches!(
                    &probe.target,
                    TopologyProbeTarget::Boundary(probed) if target.curves.contains(&probed.curve)
                );
                if gone {
                    removed_probes.push(probe.id);
                }
                !gone
            });
        }
        if let Some((curve_id, run)) = &target.run {
            let curve = candidate
                .draft
                .geometry
                .curve(*curve_id)
                .ok_or("Curve no longer exists")?
                .clone();
            let cut = CurveCut::plan(&curve, run)?;
            dead_spans.extend(run.iter().map(|index| curve.spans[*index].id));
            touched.extend(curve.nodes.iter().filter_map(|node| node.vertex));
            reparameterised.insert(curve.id);
            let mut built = Vec::new();
            let mut rebased = Vec::new();
            for (index, piece) in cut.pieces.iter().enumerate() {
                let id = if index == 0 {
                    curve.id
                } else {
                    provisional_curve = true;
                    CurveId(self.next_curve)
                };
                let spans = piece
                    .spans
                    .iter()
                    .map(|span| curve.spans[*span])
                    .collect::<Vec<_>>();
                let mut built_piece = TopologyCurve::new(id, piece.spline.clone(), spans)
                    .map_err(|issue| issue.to_string())?;
                for (node, original) in piece.nodes.iter().enumerate() {
                    built_piece.nodes[node] = curve.nodes[*original];
                }
                for (position, span) in piece.spans.iter().enumerate() {
                    let old = curve
                        .spline
                        .span_bounds(*span)
                        .ok_or("Missing curve span")?;
                    let new = built_piece
                        .spline
                        .span_bounds(position)
                        .ok_or("Missing curve span")?;
                    rebased.push((curve.spans[*span].id, id, old, new));
                }
                built.push(built_piece);
            }
            let position = candidate
                .draft
                .geometry
                .curves
                .iter()
                .position(|candidate| candidate.id == curve.id)
                .ok_or("Curve no longer exists")?;
            candidate.draft.geometry.curves.remove(position);
            for (offset, piece) in built.iter().enumerate() {
                candidate
                    .draft
                    .geometry
                    .curves
                    .insert(position + offset, piece.clone());
            }
            // Anchors on kept spans follow their span onto its piece, with
            // the parameter rebased into the piece's own domain.
            for assignment in &mut candidate.draft.face_assignments {
                let FaceAnchor::Curve {
                    curve: anchor_curve,
                    span,
                    parameter,
                    ..
                } = &mut assignment.anchor
                else {
                    continue;
                };
                if *anchor_curve != curve.id {
                    continue;
                }
                let Some((_, piece, old, new)) = rebased
                    .iter()
                    .find(|(candidate, _, _, _)| candidate == span)
                else {
                    continue;
                };
                let width = old[1] - old[0];
                let fraction = if width.abs() > f64::MIN_POSITIVE {
                    ((*parameter - old[0]) / width).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                *anchor_curve = *piece;
                *parameter = new[0] + (new[1] - new[0]) * fraction;
            }
            removed_probes.extend(remap_cut_boundary_probes(
                &mut candidate.probes,
                curve.id,
                &curve,
                &cut,
                &built,
            ));
            pieces = built.iter().map(|piece| piece.id).collect();
        }
        prune_dangling_junctions(&mut candidate.draft.geometry);
        let joined = join_valence_two_ends(&mut candidate, &touched);
        for record in &joined {
            reparameterised.insert(record.survivor);
            reparameterised.insert(record.absorbed);
        }
        let existing = candidate
            .draft
            .geometry
            .curves
            .iter()
            .map(|curve| curve.id)
            .collect::<BTreeSet<_>>();
        pieces.retain(|piece| existing.contains(piece));

        // Every old face paired with its anchor as the cut and the fusions left
        // it: the face comes from the original anchor against the old snapshot,
        // the anchor from the candidate, which the loops above rewrote in place.
        let old_assignments = self
            .document
            .model
            .draft
            .face_assignments
            .iter()
            .zip(&candidate.draft.face_assignments)
            .map(|(original, rebased)| {
                original
                    .anchor
                    .resolve(&compiled.topology)
                    .map(|face| (face, *rebased))
                    .map_err(|issue| issue.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let topology = compile_topology(&candidate.draft.geometry, self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        let dead = |anchor: &FaceAnchor| matches!(anchor, FaceAnchor::Curve { span, .. } if dead_spans.contains(span));
        let mut landings = BTreeMap::<FaceId, Landing>::new();
        let mut live = vec![];
        let mut vanishing = BTreeSet::new();
        for (old_face, assignment) in &old_assignments {
            if dead(&assignment.anchor) {
                if let Some(region) = assignment.region {
                    vanishing.insert(region);
                }
                let Some(new_face) = attribute_dead_face(
                    compiled,
                    &topology,
                    *old_face,
                    &dead_spans,
                    &reparameterised,
                ) else {
                    continue;
                };
                let landing = landings.entry(new_face).or_default();
                match assignment.region {
                    Some(region) => {
                        landing.dead_regions.insert(region);
                    }
                    None => landing.dead_hole = true,
                }
            } else {
                let new_face = assignment.anchor.resolve(&topology).map_err(|issue| {
                    format!("Face anchor no longer resolves after removal: {issue}")
                })?;
                landings.entry(new_face).or_default().live.push(*assignment);
                live.push((new_face, *assignment));
            }
        }
        let landings = Landings::new(landings, live, vanishing);
        if landings.merges.len() > 1 {
            return Err(
                "This deletion would merge subdomains in more than one place; delete a smaller part"
                    .into(),
            );
        }
        Ok(RemovalPlan {
            candidate,
            topology,
            landings,
            pieces,
            joined,
            removed_probes,
            provisional_curve,
        })
    }

    /// Settles a planned removal with the caller's survivor choice and commits
    /// it as one history entry.
    fn apply_removal(
        &mut self,
        plan: RemovalPlan,
        keep_region: Option<RegionId>,
    ) -> Result<RemovalOutcome, String> {
        let outcome = self.apply_removal_during_edit(plan, keep_region)?;
        self.commit();
        Ok(outcome)
    }

    fn apply_removal_during_edit(
        &mut self,
        plan: RemovalPlan,
        keep_region: Option<RegionId>,
    ) -> Result<RemovalOutcome, String> {
        let RemovalPlan {
            mut candidate,
            topology,
            landings,
            pieces,
            joined,
            mut removed_probes,
            provisional_curve,
        } = plan;
        let MergeSettlement {
            removed_regions,
            region_remaps,
            removed_probes: mut merged_probes,
        } = settle_merge(&mut candidate, &topology, &landings, keep_region)?;
        removed_probes.append(&mut merged_probes);
        candidate
            .draft
            .compile(self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        if provisional_curve {
            self.allocate_curve()?;
        }
        // `begin` is idempotent, so several removals inside one bracket stay a
        // single history entry; the caller decides when to close it.
        self.begin();
        self.document.model = candidate;
        self.changed();
        Ok(RemovalOutcome {
            pieces,
            joined,
            removed_regions,
            region_remaps,
            removed_probes,
        })
    }
}

/// The single contiguous run of selected spans on one curve, in curve order.
/// A closed curve may wrap through its seam. Returns `None` when the curve has
/// no selected span and an error when the selection breaks into several runs.
/// One surviving piece of a cut curve, described in the original curve's index
/// space so span identities, node vertices, and anchors can be carried across.
struct CutPiece {
    spline: CurveSpline,
    spans: Vec<usize>,
    nodes: Vec<usize>,
}

/// How a contiguous run of spans divides a curve into surviving pieces.
struct CurveCut {
    pieces: Vec<CutPiece>,
}

impl CurveCut {
    /// Plans the cut without mutating anything. `run` is a contiguous run of span
    /// indices in curve order, wrapping the seam on a closed curve, and must not
    /// cover the whole curve.
    fn plan(curve: &TopologyCurve, run: &[usize]) -> Result<Self, String> {
        let count = curve.spans.len();
        if run.is_empty() || run.len() >= count {
            return Err("Select part of a curve to delete".into());
        }
        let first = run[0];
        let last = run[run.len() - 1];
        let mut pieces = Vec::new();
        match &curve.spline {
            CurveSpline::Closed(spline) => {
                let start = (last + 1) % count;
                let kept = count - run.len();
                let opened = spline
                    .clone()
                    .open_at(start)
                    .map_err(|error| error.to_string())?;
                let (piece, _) = opened.split(kept).map_err(|error| error.to_string())?;
                let spans = (0..kept).map(|offset| (start + offset) % count).collect();
                pieces.push(CutPiece {
                    spline: CurveSpline::Open(piece),
                    spans,
                    nodes: vec![],
                });
            }
            CurveSpline::Open(spline) => {
                let keeps_prefix = first > 0;
                let keeps_suffix = last + 1 < count;
                match (keeps_prefix, keeps_suffix) {
                    (true, false) => {
                        let (prefix, _) = spline.clone().split(first).map_err(|e| e.to_string())?;
                        pieces.push(CutPiece {
                            spline: CurveSpline::Open(prefix),
                            spans: (0..first).collect(),
                            nodes: vec![],
                        });
                    }
                    (false, true) => {
                        let (_, suffix) =
                            spline.clone().split(last + 1).map_err(|e| e.to_string())?;
                        pieces.push(CutPiece {
                            spline: CurveSpline::Open(suffix),
                            spans: (last + 1..count).collect(),
                            nodes: vec![],
                        });
                    }
                    (true, true) => {
                        let (prefix, rest) =
                            spline.clone().split(first).map_err(|e| e.to_string())?;
                        let (_, suffix) = rest
                            .split(last + 1 - first)
                            .map_err(|error| error.to_string())?;
                        pieces.push(CutPiece {
                            spline: CurveSpline::Open(prefix),
                            spans: (0..first).collect(),
                            nodes: vec![],
                        });
                        pieces.push(CutPiece {
                            spline: CurveSpline::Open(suffix),
                            spans: (last + 1..count).collect(),
                            nodes: vec![],
                        });
                    }
                    (false, false) => return Err("Select part of a curve to delete".into()),
                }
            }
        }
        let closed = !curve.spline.is_open();
        for piece in &mut pieces {
            let mut nodes = vec![piece.spans[0]];
            for span in &piece.spans {
                nodes.push(if closed { (span + 1) % count } else { span + 1 });
            }
            piece.nodes = nodes;
        }
        Ok(Self { pieces })
    }
}

/// Moves boundary probes onto the surviving piece that keeps more of their path,
/// mirroring the pre-topology baffle split, and drops the probes that keep
/// nothing or would no longer describe one contiguous run.
fn remap_cut_boundary_probes(
    probes: &mut Vec<TopologyProbeDefinition>,
    cut: CurveId,
    original: &TopologyCurve,
    plan: &CurveCut,
    pieces: &[TopologyCurve],
) -> Vec<ProbeId> {
    let span_weight = |index: usize| {
        original
            .spline
            .span_bounds(index)
            .map_or(0.0, |[start, end]| (end - start).abs())
    };
    let mut removed = vec![];
    probes.retain_mut(|probe| {
        let TopologyProbeTarget::Boundary(target) = &mut probe.target else {
            return true;
        };
        if target.curve != cut {
            return true;
        }
        let mut best: Option<(f64, usize, Vec<usize>)> = None;
        for (index, piece) in plan.pieces.iter().enumerate() {
            let mut positions = vec![];
            let mut weight = 0.0;
            for (position, span) in piece.spans.iter().enumerate() {
                if target.spans.contains(&original.spans[*span].id) {
                    positions.push(position);
                    weight += span_weight(*span);
                }
            }
            if positions.is_empty() {
                continue;
            }
            if best
                .as_ref()
                .is_none_or(|(current, _, _)| weight > *current)
            {
                best = Some((weight, index, positions));
            }
        }
        let Some((_, index, positions)) = best else {
            removed.push(probe.id);
            return false;
        };
        // The remaining path must still be one contiguous run on that piece.
        if positions.windows(2).any(|pair| pair[1] != pair[0] + 1) {
            removed.push(probe.id);
            return false;
        }
        target.curve = pieces[index].id;
        target.spans = positions
            .into_iter()
            .map(|position| pieces[index].spans[position].id)
            .collect();
        true
    });
    removed
}

/// A removal worked out to the point where only the survivor choice is missing.
/// Nothing in it has touched the editor: `candidate` is the geometry after the
/// cut, pruning and fusing, compiled into `topology`.
struct RemovalPlan {
    candidate: TopologyDocumentModel,
    topology: TopologySnapshot,
    landings: Landings,
    pieces: Vec<CurveId>,
    joined: Vec<JoinRecord>,
    removed_probes: Vec<ProbeId>,
    provisional_curve: bool,
}

struct RemovalOutcome {
    pieces: Vec<CurveId>,
    joined: Vec<JoinRecord>,
    removed_regions: Vec<RegionId>,
    region_remaps: Vec<(RegionId, RegionId)>,
    removed_probes: Vec<ProbeId>,
}

/// The face of the compiled removal that an old face whose anchor died now
/// belongs to. Prefers an edge of the old face on geometry the removal left
/// alone, and falls back to the old face's centroid.
fn attribute_dead_face(
    compiled: &CompiledTopologyScene,
    topology: &TopologySnapshot,
    old_face: FaceId,
    dead_spans: &BTreeSet<CurveSpanId>,
    reparameterised: &BTreeSet<CurveId>,
) -> Option<FaceId> {
    compiled
        .topology
        .edges
        .iter()
        .find_map(|edge| {
            let side = if edge.left == old_face {
                CurveTraceSide::Left
            } else if edge.right == old_face {
                CurveTraceSide::Right
            } else {
                return None;
            };
            let parameter = (edge.parameter[0] + edge.parameter[1]) * 0.5;
            let anchor = match edge.source {
                CompiledEdgeSource::Outer(outer) => {
                    if side != CurveTraceSide::Left {
                        return None;
                    }
                    FaceAnchor::Outer {
                        side: outer,
                        fraction: parameter,
                    }
                }
                CompiledEdgeSource::Curve(span) => {
                    let curve = edge.curve?;
                    if dead_spans.contains(&span) || reparameterised.contains(&curve) {
                        return None;
                    }
                    FaceAnchor::Curve {
                        curve,
                        span,
                        side,
                        parameter,
                    }
                }
            };
            anchor.resolve(topology).ok()
        })
        .or_else(|| {
            compiled
                .topology
                .face(old_face)
                .and_then(CompiledFace::centroid)
                .and_then(|centroid| topology.face_at(centroid))
        })
}

/// Fuses the two loose ends a removal left at a junction that dropped to
/// valence two: two open curves become one, or one curve closes into a loop.
/// Only vertices the removal touched are considered, and a fusion the geometry
/// refuses (a single-span loop, too many controls) leaves that junction as it
/// was. A record with `survivor == absorbed` is a curve that closed.
fn join_valence_two_ends(
    model: &mut TopologyDocumentModel,
    touched: &BTreeSet<TopologyVertexId>,
) -> Vec<JoinRecord> {
    let mut records = vec![];
    for vertex_id in touched {
        let geometry = &model.draft.geometry;
        if !geometry.vertices.iter().any(|vertex| {
            vertex.id == *vertex_id
                && matches!(vertex.location, TopologyVertexLocation::Interior(_))
        }) {
            continue;
        }
        let references = geometry
            .curves
            .iter()
            .flat_map(|curve| {
                curve
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, node)| node.vertex == Some(*vertex_id))
                    .map(move |(node, _)| {
                        let endpoint =
                            curve.spline.is_open() && (node == 0 || node + 1 == curve.nodes.len());
                        (curve.id, node, endpoint)
                    })
            })
            .collect::<Vec<_>>();
        let [
            (first, first_node, first_end),
            (second, second_node, second_end),
        ] = references[..]
        else {
            continue;
        };
        if !first_end || !second_end {
            continue;
        }
        let before = model.clone();
        for (curve, node) in [(first, first_node), (second, second_node)] {
            if let Some(curve) = model
                .draft
                .geometry
                .curves
                .iter_mut()
                .find(|candidate| candidate.id == curve)
            {
                curve.nodes[node].vertex = None;
            }
        }
        model
            .draft
            .geometry
            .vertices
            .retain(|vertex| vertex.id != *vertex_id);
        let fused = if first == second {
            close_curve_geometry(model, first).map(|()| {
                let seam_control = model
                    .draft
                    .geometry
                    .curve(first)
                    .and_then(|curve| match &curve.spline {
                        CurveSpline::Closed(spline) => Some(spline.controls().len() - 1),
                        CurveSpline::Open(_) => None,
                    })
                    .unwrap_or_default();
                JoinRecord {
                    survivor: first,
                    absorbed: first,
                    seam_node: 0,
                    seam_control,
                    absorbed_far_node: 0,
                }
            })
        } else {
            join_curves(model, (first, first_node), (second, second_node))
        };
        match fused {
            Ok(record) => records.push(record),
            Err(_) => *model = before,
        }
    }
    records
}

/// Drops interior topology vertices that no longer join anything and clears the
/// breakpoints still pointing at them. Attaching a separator to a curve
/// materialises a shared vertex on that curve's new C0 breakpoint; detaching or
/// deleting the separator used to leave the vertex behind, so an ordinary corner
/// stayed permanently locked out of a continuity change. Outer attachments and
/// free tips are kept: they still constrain their breakpoint.
fn prune_dangling_junctions(geometry: &mut TopologyGeometry) {
    prune_vertices(geometry, |location, references| {
        // A vertex nothing references at all is dead whatever its location: an
        // outer attachment with no curve on it still subdivides its side and
        // still draws a junction handle. An interior vertex additionally needs
        // two incident breakpoints to be joining anything.
        references == 0
            || (references < 2 && matches!(location, TopologyVertexLocation::Interior(_)))
    });
}

pub(super) fn prune_vertices(
    geometry: &mut TopologyGeometry,
    dead: impl Fn(TopologyVertexLocation, usize) -> bool,
) {
    let orphans = geometry
        .vertices
        .iter()
        .filter(|vertex| {
            let references = geometry
                .curves
                .iter()
                .flat_map(|curve| &curve.nodes)
                .filter(|node| node.vertex == Some(vertex.id))
                .count();
            dead(vertex.location, references)
        })
        .map(|vertex| vertex.id)
        .collect::<BTreeSet<_>>();
    if orphans.is_empty() {
        return;
    }
    for curve in &mut geometry.curves {
        for node in &mut curve.nodes {
            if node.vertex.is_some_and(|vertex| orphans.contains(&vertex)) {
                node.vertex = None;
            }
        }
    }
    geometry
        .vertices
        .retain(|candidate| !orphans.contains(&candidate.id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// A loop with a separator across it, both deleted in one gesture. Nothing
    /// the deletion leaves behind is anchored on either curve, so where the
    /// three faces landed has to be worked out from the faces themselves, and
    /// all three regions become one question rather than none.
    #[test]
    fn a_loop_and_the_separator_across_it_delete_together() {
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
        let (start_point, start) = span_anchor(&editor, loop_id, 0, false);
        let (end_point, end) = span_anchor(&editor, loop_id, 4, false);
        let separator = editor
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
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.regions.len(), 3);

        let spans = all_spans(&editor, &[loop_id, separator]);
        let target = editor.removal_target(&spans).unwrap();
        assert_eq!(target.whole_curves(), 2);
        let choices = editor.removal_choices(&target).unwrap();
        assert_eq!(
            choices.len(),
            3,
            "every region meets in one face: {choices:?}"
        );
        let history = editor.history_len();
        editor.remove(&target, Some(BACKGROUND_REGION)).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(editor.document.model.draft.geometry.curves.is_empty());
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert_eq!(
            editor.history_len(),
            (history.0 + 1, history.1),
            "one gesture, one entry"
        );
    }

    /// Two subdomains in two halves of a split domain. Either deleted alone is
    /// an ordinary two-way question; the two together would merge subdomains in
    /// two separate places, and there is no single answer to that.
    #[test]
    fn a_deletion_that_merges_subdomains_in_two_places_is_refused() {
        let mut editor = TopologyEditor::default();
        editor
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
        let mut loops = vec![];
        for x in [-0.5, 0.5] {
            loops.push(
                editor
                    .create_closed_curve(
                        PeriodicCubicSpline::rounded(Point2::new(x, 0.0), 0.2),
                        ClosedCurvePurpose::Subdomain {
                            material: DEFAULT_MATERIAL,
                        },
                    )
                    .unwrap(),
            );
            settle(&mut editor);
        }
        assert_eq!(editor.document.model.draft.regions.len(), 4);

        let target = editor.removal_target(&all_spans(&editor, &loops)).unwrap();
        let before = editor.document.model.clone();
        let history = editor.history_len();
        let error = editor.removal_choices(&target).unwrap_err();
        assert!(error.contains("more than one place"), "{error}");
        assert!(editor.remove(&target, Some(BACKGROUND_REGION)).is_err());
        assert_eq!(editor.document.model, before);
        assert_eq!(editor.history_len(), history);
        for curve in loops {
            assert_eq!(editor.curve_removal_choices(curve).unwrap().len(), 2);
        }
    }

    /// A selection may take any number of curves whole and cut one more. Two
    /// curves cut in part are two questions about where the pieces land, and
    /// the target says so rather than silently dropping one of them.
    #[test]
    fn a_removal_target_takes_whole_curves_and_at_most_one_cut() {
        let mut editor = TopologyEditor::default();
        let mut loops = vec![];
        for x in [-0.5, 0.5] {
            loops.push(
                editor
                    .create_closed_curve(
                        PeriodicCubicSpline::rounded(Point2::new(x, 0.0), 0.2),
                        ClosedCurvePurpose::Subdomain {
                            material: DEFAULT_MATERIAL,
                        },
                    )
                    .unwrap(),
            );
            settle(&mut editor);
        }
        let part = |editor: &TopologyEditor, curve: CurveId| {
            editor
                .document
                .model
                .draft
                .geometry
                .curve(curve)
                .unwrap()
                .spans
                .iter()
                .take(2)
                .map(|span| span.id)
                .collect::<BTreeSet<_>>()
        };
        let mut mixed = all_spans(&editor, &loops[..1]);
        mixed.extend(part(&editor, loops[1]));
        let target = editor.removal_target(&mixed).unwrap();
        assert_eq!(target.whole_curves(), 1);

        let mut both_cut = part(&editor, loops[0]);
        both_cut.extend(part(&editor, loops[1]));
        let error = editor.removal_target(&both_cut).unwrap_err();
        assert!(error.contains("one curve at a time"), "{error}");
    }

    #[test]
    fn divider_removal_requires_ownership_and_removes_dropped_dependents() {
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
        let created_region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .map(|region| region.id)
            .find(|region| *region != BACKGROUND_REGION)
            .unwrap();
        let span = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == separator.curve)
            .unwrap()
            .spans[0]
            .id;
        editor.document.model.probes.extend([
            TopologyProbeDefinition {
                id: ProbeId(1),
                name: "divider".into(),
                color: [91, 220, 194],
                enabled: true,
                target: TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                    curve: separator.curve,
                    spans: vec![span],
                    side: CurveTraceSide::Left,
                    reversed: false,
                    preset: ProbeSamplingPreset::Medium,
                }),
            },
            TopologyProbeDefinition {
                id: ProbeId(2),
                name: "new face".into(),
                color: [248, 196, 112],
                enabled: true,
                target: TopologyProbeTarget::AreaRegion(created_region),
            },
        ]);
        let before = editor.document.model.clone();
        assert!(editor.remove_curve(separator.curve, None).is_err());
        assert_eq!(editor.document.model, before);
        assert_eq!(editor.history_len(), (1, 0));

        let removal = editor
            .remove_curve(separator.curve, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.removed_regions, vec![created_region]);
        assert_eq!(removal.removed_probes, vec![ProbeId(1), ProbeId(2)]);
        assert!(editor.document.model.draft.geometry.curves.is_empty());
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert!(editor.document.model.probes.is_empty());
        assert_eq!(editor.history_len(), (2, 0));
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model.probes.len(), 2);
        assert_eq!(editor.document.model.draft.regions.len(), 2);
    }

    #[test]
    fn hole_removal_keeps_its_only_active_neighbor_without_a_choice() {
        let mut editor = TopologyEditor::default();
        let hole = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.25),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        editor.remove_curve(hole, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(editor.document.model.draft.geometry.curves.is_empty());
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert_eq!(editor.compiled_accepted.plan.domains.len(), 1);
    }

    /// ED-5 of the 2026-10-20 review: an exterior merge that keeps the
    /// subdomain's material copied the material and reset region 1's frame
    /// to world, so a source at the kept frame's origin moved to the domain
    /// centre and its anisotropy turned back to world without a word. The
    /// kept region's origin and angle stay, with the World attachment the
    /// background has to have.
    #[test]
    fn an_exterior_merge_keeping_a_material_keeps_its_frame() {
        let mut editor = TopologyEditor::default();
        let glass = editor.add_material().unwrap();
        settle(&mut editor);
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, -0.8),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, 0.8),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material: glass },
                Some(outer(OuterSide::Bottom, 0.5)),
                Some(outer(OuterSide::Top, 0.5)),
            )
            .unwrap();
        settle(&mut editor);
        let glass_region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.material == glass)
            .unwrap()
            .id;
        let frame = MaterialFrame {
            origin: Point2::new(0.5, 0.0),
            angle_radians: 0.4,
            attachment: MaterialFrameAttachment::World,
        };
        editor.set_region_frame(glass_region, frame).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        editor
            .remove_curve(separator.curve, Some(glass_region))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let regions = &editor.document.model.draft.regions;
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].material, glass);
        assert_eq!(
            regions[0].frame, frame,
            "the kept region's frame stays, World attached"
        );
    }

    #[test]
    fn exterior_merge_can_keep_the_other_material_via_background_identity() {
        let mut editor = TopologyEditor::default();
        let mut glass = Material::default_medium();
        glass.id = MaterialId(2);
        glass.name = "Glass".into();
        glass.color = [80, 120, 180];
        editor.document.model.draft.materials.push(glass.clone());
        editor.document.model.accepted.materials.push(glass);
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, -0.8),
                    Point2::new(0.0, 0.0),
                    Point2::new(0.0, 0.8),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: MaterialId(2),
                },
                Some(outer(OuterSide::Bottom, 0.5)),
                Some(outer(OuterSide::Top, 0.5)),
            )
            .unwrap();
        settle(&mut editor);
        let glass_region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.material == MaterialId(2))
            .unwrap()
            .id;
        editor.document.model.probes.extend([
            TopologyProbeDefinition {
                id: ProbeId(10),
                name: "old exterior".into(),
                color: [91, 220, 194],
                enabled: true,
                target: TopologyProbeTarget::AreaRegion(BACKGROUND_REGION),
            },
            TopologyProbeDefinition {
                id: ProbeId(11),
                name: "glass side".into(),
                color: [248, 196, 112],
                enabled: true,
                target: TopologyProbeTarget::AreaRegion(glass_region),
            },
        ]);
        let removal = editor
            .remove_curve(separator.curve, Some(glass_region))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            removal.region_remaps,
            vec![(glass_region, BACKGROUND_REGION)]
        );
        assert_eq!(removal.removed_probes, vec![ProbeId(10)]);
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert_eq!(
            editor.document.model.draft.regions[0].material,
            MaterialId(2)
        );
        assert_eq!(editor.document.model.probes.len(), 1);
        assert!(matches!(
            editor.document.model.probes[0].target,
            TopologyProbeTarget::AreaRegion(BACKGROUND_REGION)
        ));
    }

    /// Removing several curves in one gesture must remove all of them.    /// Removing several curves in one gesture must remove all of them. Each
    /// command invalidates the compiled draft, which the next one needs, so the
    /// caller has to revalidate between them.
    #[test]
    fn removing_several_curves_needs_revalidation_between_commands() {
        let mut editor = TopologyEditor::default();
        let first = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.6, 0.0), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        let second = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.6, 0.0), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);

        editor.remove_curve(first, None).unwrap();
        assert!(
            editor.curve_removal_choices(second).is_err(),
            "the compiled draft is stale until validation runs again"
        );
        settle(&mut editor);
        assert!(editor.curve_removal_choices(second).is_ok());
        editor.remove_curve(second, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(editor.document.model.draft.geometry.curves.is_empty());
    }

    /// Deleting part of a closed subdomain opens the loop into a baffle and    /// Deleting part of a closed subdomain opens the loop into a baffle and
    /// merges the interior into its neighbour.
    #[test]
    fn deleting_part_of_a_closed_subdomain_leaves_one_open_curve() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.4),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let spans = span_ids(&editor, curve);
        let before = spans_of(&editor, curve);
        let selected = [spans[2]].into_iter().collect::<BTreeSet<_>>();
        let choices = editor.span_removal_choices(&selected).unwrap();
        assert_eq!(choices.len(), 2, "background and interior both qualify");
        assert!(editor.remove_spans(&selected, None).is_err());

        let removal = editor
            .remove_spans(&selected, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.pieces, vec![curve]);

        let remaining = editor.document.model.draft.geometry.curve(curve).unwrap();
        assert!(remaining.spline.is_open(), "the loop became an open curve");
        assert_eq!(remaining.spans.len(), spans.len() - 1);
        assert!(
            behaviours_kept(&editor, curve, &before),
            "every span the deletion left keeps its behaviour"
        );
        let kept = span_ids(&editor, curve)
            .into_iter()
            .collect::<BTreeSet<_>>();
        assert!(!kept.contains(&spans[2]), "the deleted span is gone");
        assert_eq!(
            kept,
            spans
                .iter()
                .copied()
                .filter(|span| *span != spans[2])
                .collect::<BTreeSet<_>>(),
            "every other span keeps its identity"
        );
        assert_eq!(
            editor.document.model.draft.regions.len(),
            1,
            "the interior merged away"
        );
        assert_eq!(editor.history_len().0, 2);
    }

    /// Deleting the middle of an attached separator leaves two pieces, each still
    /// attached at its outer end and transmitting as the separator did.
    #[test]
    fn deleting_the_middle_of_a_separator_leaves_two_attached_pieces() {
        let mut editor = TopologyEditor::default();
        let domain = editor.document.model.draft.geometry.domain;
        let edit = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, domain.min_y),
                    Point2::new(0.0, -0.3),
                    Point2::new(0.0, 0.3),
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
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let spans = span_ids(&editor, edit.curve);
        assert_eq!(spans.len(), 3);
        let before = spans_of(&editor, edit.curve);

        let selected = [spans[1]].into_iter().collect::<BTreeSet<_>>();
        let choices = editor.span_removal_choices(&selected).unwrap();
        let removal = editor
            .remove_spans(&selected, choices.first().copied())
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.pieces.len(), 2, "a prefix and a suffix survive");
        assert_eq!(
            removal.pieces[0], edit.curve,
            "the first piece keeps the id"
        );
        assert_ne!(removal.pieces[1], edit.curve, "the second takes a fresh id");

        for piece in &removal.pieces {
            let curve = editor.document.model.draft.geometry.curve(*piece).unwrap();
            assert!(curve.spline.is_open());
            assert_eq!(curve.spans.len(), 1);
            assert!(behaviours_kept(&editor, *piece, &before));
            let attached = [curve.nodes.first(), curve.nodes.last()]
                .into_iter()
                .flatten()
                .filter(|node| node.vertex.is_some())
                .count();
            assert_eq!(attached, 1, "each piece keeps its outer attachment only");
        }
        assert_eq!(
            editor.document.model.draft.regions.len(),
            1,
            "the split faces merged back"
        );
    }

    /// Deleting a run at one end leaves a single piece, and a whole-curve
    /// selection still behaves as ordinary curve removal.
    #[test]
    fn deleting_an_end_run_and_a_whole_curve() {
        let mut editor = TopologyEditor::default();
        let curve = three_span_baffle(&mut editor);
        let spans = span_ids(&editor, curve);
        let selected = [spans[0]].into_iter().collect::<BTreeSet<_>>();
        let removal = editor.remove_spans(&selected, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.pieces, vec![curve]);
        assert_eq!(span_ids(&editor, curve), spans[1..].to_vec());

        let remaining = span_ids(&editor, curve)
            .into_iter()
            .collect::<BTreeSet<_>>();
        let removal = editor.remove_spans(&remaining, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(
            removal.pieces.is_empty(),
            "a whole selection removes the curve"
        );
        assert!(editor.document.model.draft.geometry.curves.is_empty());
    }

    /// A boundary probe follows the piece that keeps more of its path, and one
    /// left with nothing is removed and reported.
    #[test]
    fn boundary_probes_follow_the_surviving_piece() {
        let mut editor = TopologyEditor::default();
        let curve = three_span_baffle(&mut editor);
        let spans = span_ids(&editor, curve);
        let probe = |editor: &mut TopologyEditor, name: &str, covered: Vec<CurveSpanId>| {
            editor
                .create_probe(
                    name.to_owned(),
                    [248, 196, 112],
                    TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                        curve,
                        spans: covered,
                        side: CurveTraceSide::Left,
                        reversed: false,
                        preset: ProbeSamplingPreset::Medium,
                    }),
                )
                .unwrap()
        };
        let crossing = probe(&mut editor, "Crossing", vec![spans[0], spans[1]]);
        let doomed = probe(&mut editor, "Doomed", vec![spans[0]]);
        settle(&mut editor);

        let selected = [spans[0]].into_iter().collect::<BTreeSet<_>>();
        let removal = editor.remove_spans(&selected, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.removed_probes, vec![doomed]);

        let kept = editor
            .document
            .model
            .probes
            .iter()
            .find(|candidate| candidate.id == crossing)
            .expect("the crossing probe survives on the remaining piece");
        let TopologyProbeTarget::Boundary(target) = &kept.target else {
            panic!("expected a boundary probe")
        };
        assert_eq!(target.curve, curve);
        assert_eq!(target.spans, vec![spans[1]], "the deleted span is trimmed");
        assert!(
            editor
                .document
                .model
                .probes
                .iter()
                .all(|candidate| candidate.id != doomed)
        );
    }

    /// Deleting an interior span cuts the curve in two: each probe follows the
    /// piece that keeps more of its path, which may be the new curve, trimmed
    /// to that piece. The test above deletes an end run, which never makes a
    /// second piece (VER-23 of the 2026-10-20 review).
    #[test]
    fn boundary_probes_follow_their_piece_of_a_cut_curve() {
        let mut editor = TopologyEditor::default();
        let domain = editor.document.model.draft.geometry.domain;
        let curve = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.0, domain.min_y),
                    Point2::new(0.0, -0.5),
                    Point2::new(0.0, -0.1),
                    Point2::new(0.0, 0.2),
                    Point2::new(0.0, 0.5),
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
        settle(&mut editor);
        let spans = span_ids(&editor, curve);
        assert_eq!(spans.len(), 4);
        let probe = |editor: &mut TopologyEditor, name: &str, covered: Vec<CurveSpanId>| {
            editor
                .create_probe(
                    name.to_owned(),
                    [248, 196, 112],
                    TopologyProbeTarget::Boundary(TopologyBoundaryProbeTarget {
                        curve,
                        spans: covered,
                        side: CurveTraceSide::Left,
                        reversed: false,
                        preset: ProbeSamplingPreset::Medium,
                    }),
                )
                .unwrap()
        };
        let lower = probe(&mut editor, "Lower", vec![spans[0], spans[1]]);
        let upper = probe(&mut editor, "Upper", vec![spans[1], spans[2], spans[3]]);
        let whole = probe(&mut editor, "Whole", spans.clone());
        let doomed = probe(&mut editor, "Doomed", vec![spans[1]]);
        settle(&mut editor);

        let selected = [spans[1]].into_iter().collect::<BTreeSet<_>>();
        let removal = editor.remove_spans(&selected, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.pieces.len(), 2, "{:?}", removal.pieces);
        assert_eq!(removal.removed_probes, vec![doomed]);
        let piece_of = |span: CurveSpanId| {
            removal
                .pieces
                .iter()
                .copied()
                .find(|piece| span_ids(&editor, *piece).contains(&span))
                .expect("a piece keeps the span")
        };
        assert_ne!(piece_of(spans[0]), piece_of(spans[2]));
        let target = |id: ProbeId| {
            let probe = editor
                .document
                .model
                .probes
                .iter()
                .find(|candidate| candidate.id == id)
                .expect("the probe survives");
            let TopologyProbeTarget::Boundary(target) = &probe.target else {
                panic!("expected a boundary probe")
            };
            (target.curve, target.spans.clone())
        };
        assert_eq!(target(lower), (piece_of(spans[0]), vec![spans[0]]));
        assert_eq!(
            target(upper),
            (piece_of(spans[2]), vec![spans[2], spans[3]])
        );
        assert_eq!(
            target(whole),
            (piece_of(spans[2]), vec![spans[2], spans[3]]),
            "two spans of its path against one"
        );
    }

    /// One deletion is one history entry, and undo restores the geometry it cut.
    #[test]
    fn partial_deletion_is_one_undoable_action() {
        let mut editor = TopologyEditor::default();
        let curve = three_span_baffle(&mut editor);
        let before = editor.document.model.clone();
        let history = editor.history_len().0;
        let spans = span_ids(&editor, curve);
        let selected = [spans[1]].into_iter().collect::<BTreeSet<_>>();
        editor.remove_spans(&selected, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.history_len().0, history + 1);
        assert_ne!(editor.document.model, before);

        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            editor.document.model, before,
            "undo restores the cut geometry exactly"
        );
    }

    /// A separator attached inside the deleted run would be left transmitting    /// Reported by the 2026-10-20 review (ED-1): a free baffle switched to
    /// Transmit is how a wall is held switched off without deleting it, and
    /// deleting a hole elsewhere in the scene turned it back into a wall, a
    /// scatterer far from the edit, named only as "1 attached curve promoted
    /// to baffles".
    #[test]
    fn deleting_a_curve_leaves_an_unrelated_transmitting_baffle_alone() {
        let mut editor = TopologyEditor::default();
        let baffle = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-0.6, -0.3),
                    Point2::new(-0.6, 0.0),
                    Point2::new(-0.6, 0.3),
                ])
                .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                None,
                None,
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        let spans = span_ids(&editor, baffle)
            .into_iter()
            .collect::<BTreeSet<_>>();
        editor
            .set_span_behavior(&spans, SpanBehavior::Transmitting)
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let hole = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.5, 0.0), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);

        editor
            .remove(&TopologyRemovalTarget::curve(hole), None)
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let kept = editor.document.model.draft.geometry.curve(baffle).unwrap();
        assert!(
            kept.spans
                .iter()
                .all(|span| span.behavior == SpanBehavior::Transmitting),
            "the switched-off baffle is a wall again"
        );
    }

    /// A separator attached inside the deleted run is left transmitting with a
    /// free tip, which is valid (31c0d7e): it divides nothing now, and keeps
    /// its behaviour rather than turning into a wall. The host is a baffle with
    /// a free end, so only the separator's own two sides merge and the
    /// two-region cap is not what is under test here.
    #[test]
    fn deleting_a_run_leaves_the_curve_it_frees_transmitting() {
        let mut editor = TopologyEditor::default();
        let domain = editor.document.model.draft.geometry.domain;
        let host = editor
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
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            editor.document.model.draft.regions.len(),
            1,
            "a slit with a free tip splits nothing"
        );

        let middle = span_ids(&editor, host.curve)[1];
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curve(host.curve)
            .unwrap();
        let [low, high] = curve.spline.span_bounds(1).unwrap();
        let parameter = (low + high) * 0.5;
        let attachment_point = evaluate_curve(curve, parameter);
        let side = [CurveTraceSide::Left, CurveTraceSide::Right]
            .into_iter()
            .find(|side| {
                FaceAnchor::Curve {
                    curve: host.curve,
                    span: middle,
                    side: *side,
                    parameter,
                }
                .resolve(&editor.compiled_accepted.topology)
                .is_ok()
            })
            .unwrap();
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    attachment_point,
                    Point2::new(-0.4, -0.1),
                    Point2::new(domain.min_x, -0.1),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(TopologyAttachment::Boundary(FaceAnchor::Curve {
                    curve: host.curve,
                    span: middle,
                    side,
                    parameter,
                })),
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Left,
                    fraction: 0.5,
                })),
            )
            .expect("a separator attached to the slit");
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.draft.regions.len(), 2);

        // The attachment split the host's middle span, so delete the run that
        // still contains the junction between them.
        let host_spans = span_ids(&editor, host.curve);
        let selected = host_spans[1..3].iter().copied().collect::<BTreeSet<_>>();
        let choices = editor.span_removal_choices(&selected).unwrap();
        assert!(choices.len() <= 2, "expected at most two merging regions");
        let freed = spans_of(&editor, separator.curve);
        assert!(!all_separated(&editor, separator.curve));
        match editor.remove_spans(&selected, choices.last().copied()) {
            Ok(_) => {}
            Err(error) => panic!("partial deletion refused: {error}"),
        }
        settle(&mut editor);
        assert_eq!(
            editor.acceptance,
            TopologyAcceptance::Valid,
            "a transmitting curve with a free end is valid"
        );
        assert!(
            behaviours_kept(&editor, separator.curve, &freed),
            "the freed separator keeps its behaviour"
        );
    }

    /// Opening a hole's contour lets its interior back into the neighbour it
    /// sat in. That is a merge the caller is never asked about - a hole can
    /// only become the region around it - but two anchors do land on one face,
    /// and the rebuild has to be told which of them decides it. Every span but
    /// the one carrying the hole's own anchor used to be refused.
    #[test]
    fn opening_a_hole_absorbs_it_without_a_question() {
        let mut editor = TopologyEditor::default();
        let background = editor.document.model.draft.face_assignments[0]
            .region
            .expect("the background carries a region");
        let material = editor
            .document
            .model
            .draft
            .region(background)
            .unwrap()
            .material;
        let hole = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.3),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let spans = span_ids(&editor, hole);
        assert!(
            editor.document.model.draft.face_assignments.iter().any(
                |assignment| assignment.region.is_none()
                    && matches!(assignment.anchor, FaceAnchor::Curve { span, .. } if span == spans[0])
            ),
            "the hole is anchored on the span this test leaves alone"
        );

        // Any span but the first: the hole's anchor survives the removal and
        // lands on the face its interior just joined.
        let selection = BTreeSet::from([spans[3]]);
        assert_eq!(
            editor.span_removal_choices(&selection).unwrap(),
            vec![],
            "absorbing a hole merges no active regions"
        );
        editor.remove_spans(&selection, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            editor.document.model.draft.face_assignments.len(),
            1,
            "the hole's face is gone"
        );
        assert_eq!(
            editor.document.model.draft.face_assignments[0].region,
            Some(background)
        );
        assert_eq!(
            editor
                .document
                .model
                .draft
                .region(background)
                .unwrap()
                .material,
            material,
            "the background kept what it had"
        );

        editor.undo();
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.face_assignments.len(), 2);
        assert!(
            editor
                .document
                .model
                .draft
                .face_assignments
                .iter()
                .any(|assignment| assignment.region.is_none()),
            "undo brings the hole back"
        );
    }

    /// Two holes meeting across the span that divided them leave a face with
    /// two anchors and no region at all, which is decided the same way.
    #[test]
    fn opening_a_divider_between_two_holes_keeps_the_face_empty() {
        let mut editor = TopologyEditor::default();
        let material = editor.document.model.draft.materials[0].id;
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.4),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        let (start_point, start) = curve_target(&editor, loop_id, 0);
        let (end_point, end) = curve_target(&editor, loop_id, 4);
        let separator = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![start_point, Point2::default(), end_point]).unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material },
                Some(start),
                Some(end),
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        // Empty both halves, so the separator divides two holes.
        while let Some(index) = editor
            .document
            .model
            .draft
            .face_assignments
            .iter()
            .position(|assignment| {
                assignment
                    .region
                    .is_some_and(|region| region != BACKGROUND_REGION)
            })
        {
            editor.set_face_disposition(index, None).unwrap();
            settle(&mut editor);
        }
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

        let selection = BTreeSet::from([span_ids(&editor, separator)[0]]);
        assert_eq!(editor.span_removal_choices(&selection).unwrap(), vec![]);
        editor.remove_spans(&selection, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let holes = editor
            .document
            .model
            .draft
            .face_assignments
            .iter()
            .filter(|assignment| assignment.region.is_none())
            .count();
        assert_eq!(holes, 1, "the two holes became one");
    }

    /// Removing a curve between two assigned subdomains must offer both, so the
    /// caller can answer the question the command asks.
    #[test]
    fn divider_removal_reports_its_survivor_choices() {
        let mut editor = TopologyEditor::default();
        let material = editor.add_material().unwrap();
        settle(&mut editor);
        let hole = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.5, 0.5), 0.15),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(
            editor.curve_removal_choices(hole).unwrap(),
            vec![],
            "a hole merges no active regions and removes without a question"
        );
        assert!(editor.remove_curve(hole, None).is_ok());
        settle(&mut editor);

        let subdomain = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.4),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        let choices = editor.curve_removal_choices(subdomain).unwrap();
        assert_eq!(choices.len(), 2, "background and interior both qualify");
        assert!(editor.remove_curve(subdomain, None).is_err());
        assert!(editor.remove_curve(subdomain, Some(choices[0])).is_ok());
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    }

    /// Removing the curve that created a junction must release the breakpoint it
    /// materialised, so the corner can be smoothed again.
    #[test]
    fn removing_a_separator_releases_its_host_junction() {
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
        let junctions = |editor: &TopologyEditor| {
            editor
                .document
                .model
                .draft
                .geometry
                .curves
                .iter()
                .flat_map(|curve| &curve.nodes)
                .filter(|node| node.vertex.is_some())
                .count()
        };
        assert_eq!(junctions(&editor), 4, "two shared vertices, two arms each");

        let survivor = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .map(|region| region.id)
            .find(|region| *region != BACKGROUND_REGION)
            .unwrap();
        editor.remove_curve(edit.curve, Some(survivor)).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            junctions(&editor),
            0,
            "the host curve kept ghost junctions after the separator was removed"
        );
        assert!(editor.document.model.draft.geometry.vertices.is_empty());

        // The released corners can be smoothed again, which is what the ghosts blocked.
        let curve = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == loop_id)
            .unwrap();
        let CurveSpline::Closed(spline) = &curve.spline else {
            panic!("expected a closed curve")
        };
        let corner = (0..spline.intervals().len())
            .find(|node| spline.continuity(*node) == Some(0))
            .expect("the inserted C0 corners remain");
        editor.set_curve_continuity(loop_id, corner, 2).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    }

    /// Deleting a span beside the lobe anchored through the chord must leave
    /// the other lobe — anchored on the loop, whose parameters the cut rebased —
    /// with its region and material intact.
    #[test]
    fn deleting_a_span_beside_a_loop_anchored_lobe_keeps_that_lobe() {
        let mut editor = TopologyEditor::default();
        let (loop_id, chord) = figure_eight(&mut editor);
        let chord_lobe =
            region_anchored_on(&editor, chord).expect("the new lobe anchors on the chord");
        let loop_lobe =
            region_anchored_on(&editor, loop_id).expect("the old lobe anchors on the loop");
        let glass = editor.add_material().unwrap();
        settle(&mut editor);
        editor.set_region_material(loop_lobe, glass).unwrap();
        settle(&mut editor);
        let history = editor.history_len().0;
        let target = loop_spans_beside(&editor, loop_id, chord_lobe)[0];
        let selected = [target].into_iter().collect::<BTreeSet<_>>();
        assert_eq!(
            editor.span_removal_choices(&selected).unwrap(),
            vec![BACKGROUND_REGION, chord_lobe]
        );
        editor
            .remove_spans(&selected, Some(BACKGROUND_REGION))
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
            .collect::<Vec<_>>();
        assert!(regions.contains(&loop_lobe) && !regions.contains(&chord_lobe));
        assert_eq!(
            editor
                .document
                .model
                .draft
                .region(loop_lobe)
                .unwrap()
                .material,
            glass
        );
        assert_eq!(editor.history_len().0, history + 1);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.regions.len(), 3);
    }

    /// One contiguous run through a junction node frees the chord and merges
    /// all three faces; every survivor is a legal answer and the chord keeps
    /// its behaviour, a separator that divides nothing now.
    #[test]
    fn deleting_through_a_junction_offers_three_survivors_and_keeps_the_chord() {
        let mut editor = TopologyEditor::default();
        let (loop_id, _) = figure_eight(&mut editor);
        let selected = junction_run(&editor, loop_id);
        let choices = editor.span_removal_choices(&selected).unwrap();
        assert_eq!(choices.len(), 3);
        assert!(editor.remove_spans(&selected, None).is_err());
        for index in 0..3 {
            let mut editor = TopologyEditor::default();
            let (loop_id, chord) = figure_eight(&mut editor);
            let before = spans_of(&editor, chord);
            let selected = junction_run(&editor, loop_id);
            let choices = editor.span_removal_choices(&selected).unwrap();
            let removal = editor
                .remove_spans(&selected, Some(choices[index]))
                .unwrap();
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            assert!(behaviours_kept(&editor, chord, &before));
            assert_eq!(editor.document.model.draft.regions.len(), 1);
            assert_eq!(removal.removed_regions.len(), 2);
        }
    }

    /// Removing a baffle merges nothing and asks nothing.
    #[test]
    fn baffle_removal_asks_no_question() {
        let mut editor = TopologyEditor::default();
        let baffle = three_span_baffle(&mut editor);
        assert!(editor.curve_removal_choices(baffle).unwrap().is_empty());
        editor.remove_curve(baffle, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    }

    /// A curve bordering two separate pairs of subdomains cannot be removed in
    /// one go: the merge would happen in two places with no single survivor.
    #[test]
    fn removal_merging_in_two_places_is_refused() {
        let mut editor = TopologyEditor::default();
        let glass = editor.add_material().unwrap();
        settle(&mut editor);
        let bar = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(-1.0, 0.0),
                    Point2::new(0.0, 0.0),
                    Point2::new(1.0, 0.0),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material: glass },
                Some(outer(OuterSide::Left, 0.5)),
                Some(outer(OuterSide::Right, 0.5)),
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        // The bar runs left to right, so its left is up: the new glass region.
        let up = editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.0, 0.0), Point2::new(0.0, 1.0)])
                    .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material: glass },
                Some(TopologyAttachment::Breakpoint {
                    curve: bar,
                    node: 1,
                    side: CurveTraceSide::Left,
                }),
                Some(outer(OuterSide::Top, 0.5)),
            )
            .unwrap()
            .curve;
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let vertex = editor
            .document
            .model
            .draft
            .geometry
            .curve(bar)
            .unwrap()
            .nodes[1]
            .vertex
            .expect("the bar's corner became a junction");
        let compiled = editor.compiled_draft.as_ref().unwrap();
        let bottom = compiled
            .topology
            .vertices
            .iter()
            .find(|candidate| candidate.authored == Some(vertex))
            .unwrap()
            .traces
            .iter()
            .map(|trace| trace.face)
            .find(|face| {
                compiled.assignments.iter().any(|assignment| {
                    assignment.face == *face && assignment.region == Some(BACKGROUND_REGION)
                })
            })
            .unwrap();
        editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.0, 0.0), Point2::new(0.0, -1.0)])
                    .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material: glass },
                Some(TopologyAttachment::Junction {
                    vertex,
                    face: bottom,
                }),
                Some(outer(OuterSide::Bottom, 0.5)),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.draft.regions.len(), 4);

        let before = editor.document.model.clone();
        let history = editor.history_len();
        let error = editor.curve_removal_choices(bar).unwrap_err();
        assert!(error.contains("more than one place"), "{error}");
        assert!(editor.remove_curve(bar, Some(BACKGROUND_REGION)).is_err());
        assert_eq!(editor.document.model, before);
        assert_eq!(editor.history_len(), history);
        assert_eq!(editor.curve_removal_choices(up).unwrap().len(), 2);
    }

    /// Removing the loop frees both chord ends: the chord keeps its spans as
    /// they were, a separator that divides nothing, and the draft stays valid.
    #[test]
    fn removing_the_loop_leaves_the_chord_as_it_was() {
        let mut editor = TopologyEditor::default();
        let (loop_id, chord) = figure_eight(&mut editor);
        let before = spans_of(&editor, chord);
        assert!(!all_separated(&editor, chord));
        assert_eq!(editor.curve_removal_choices(loop_id).unwrap().len(), 3);
        editor
            .remove_curve(loop_id, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(behaviours_kept(&editor, chord, &before));
        assert_eq!(editor.document.model.draft.geometry.curves.len(), 1);
        assert_eq!(editor.document.model.draft.regions.len(), 1);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.geometry.curves.len(), 2);
        assert_eq!(editor.document.model.draft.regions.len(), 3);
    }

    /// Cutting the loop right beside a junction leaves the arc's new end and
    /// the chord's end alone at that point: valence two, so they become one
    /// curve — and the chord keeps transmitting, because the free tip is on the
    /// wall side. One undo restores both curves and the junction.
    #[test]
    fn cutting_beside_a_junction_welds_the_arc_and_the_chord() {
        let mut editor = TopologyEditor::default();
        let (loop_id, chord) = figure_eight(&mut editor);
        let loop_curve = editor
            .document
            .model
            .draft
            .geometry
            .curve(loop_id)
            .unwrap()
            .clone();
        let junction = loop_curve
            .nodes
            .iter()
            .position(|node| node.vertex.is_some())
            .unwrap();
        let vertex = loop_curve.nodes[junction].vertex.unwrap();
        let chord_spans = span_ids(&editor, chord);
        let selected = [loop_curve.spans[junction].id]
            .into_iter()
            .collect::<BTreeSet<_>>();
        let history = editor.history_len().0;
        let removal = editor
            .remove_spans(&selected, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(removal.joined.len(), 1);
        let record = removal.joined[0];
        assert_eq!((record.survivor, record.absorbed), (loop_id, chord));
        let geometry = &editor.document.model.draft.geometry;
        assert!(geometry.curve(chord).is_none());
        assert!(
            !geometry
                .vertices
                .iter()
                .any(|candidate| candidate.id == vertex)
        );
        let joined = geometry.curve(loop_id).unwrap();
        assert!(joined.spline.is_open());
        assert!(
            joined.spans.iter().any(
                |span| span.id == chord_spans[0] && span.behavior == SpanBehavior::Transmitting
            ),
            "the chord still separates the surviving lobe"
        );
        assert!(joined.nodes[record.seam_node].vertex.is_none());
        assert_eq!(editor.document.model.draft.regions.len(), 2);
        assert_eq!(editor.history_len().0, history + 1);
        editor
            .set_curve_continuity(loop_id, record.seam_node, 1)
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(editor.undo() && editor.undo());
        settle(&mut editor);
        let geometry = &editor.document.model.draft.geometry;
        assert_eq!(geometry.curves.len(), 2);
        assert!(
            geometry
                .vertices
                .iter()
                .any(|candidate| candidate.id == vertex)
        );
        assert_eq!(editor.document.model.draft.regions.len(), 3);
    }

    /// A two-arm junction the removal never touched keeps its arms, valence two
    /// or not: only junctions the command released are fused.
    #[test]
    fn auto_join_only_touches_junctions_the_removal_released() {
        let template = TopologyEditor::default();
        let mut model = template.document.model.clone();
        let vertex = TopologyVertexId(50);
        model.draft.geometry.vertices.push(TopologyVertex {
            id: vertex,
            location: TopologyVertexLocation::Interior(Point2::new(0.5, 0.5)),
        });
        let mut first = TopologyCurve::new(
            CurveId(50),
            CurveSpline::Open(
                OpenCubicSpline::polyline(vec![Point2::new(0.2, 0.5), Point2::new(0.5, 0.5)])
                    .unwrap(),
            ),
            vec![CurveSpan {
                id: CurveSpanId(50),
                behavior: SpanBehavior::REFLECTING,
            }],
        )
        .unwrap();
        first.nodes[1].vertex = Some(vertex);
        let mut second = TopologyCurve::new(
            CurveId(51),
            CurveSpline::Open(
                OpenCubicSpline::polyline(vec![Point2::new(0.5, 0.5), Point2::new(0.5, 0.8)])
                    .unwrap(),
            ),
            vec![CurveSpan {
                id: CurveSpanId(51),
                behavior: SpanBehavior::REFLECTING,
            }],
        )
        .unwrap();
        second.nodes[0].vertex = Some(vertex);
        model.draft.geometry.curves.extend([first, second]);
        model.accepted = model.draft.clone();
        let mut editor = TopologyEditor::from_document(TopologyDocument {
            model,
            ..template.document.clone()
        })
        .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.4, -0.4), 0.2),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let removal = editor
            .remove_curve(loop_id, Some(BACKGROUND_REGION))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert!(removal.joined.is_empty());
        let geometry = &editor.document.model.draft.geometry;
        assert!(
            geometry
                .vertices
                .iter()
                .any(|candidate| candidate.id == vertex)
        );
        assert_eq!(geometry.curves.len(), 2);
    }
}
