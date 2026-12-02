//! Settling a merge of faces, which a weld, a detach and a removal may each
//! make: which face survives, where the others' anchors and probes land, and
//! the face assignments rebuilt after.

use super::*;

/// Follows area probes through a region merge: a probe on a region that folded
/// into the exterior identity moves with it, a probe on a region that ceased to
/// exist is dropped and reported.
fn settle_region_probes(
    probes: &mut Vec<TopologyProbeDefinition>,
    remaps: &[(RegionId, RegionId)],
    dropped: &BTreeSet<RegionId>,
) -> Vec<ProbeId> {
    let mut removed = vec![];
    probes.retain_mut(|probe| {
        let TopologyProbeTarget::AreaRegion(region) = &mut probe.target else {
            return true;
        };
        if let Some((_, to)) = remaps.iter().find(|(from, _)| *from == *region) {
            *region = *to;
            return true;
        }
        if dropped.contains(region) {
            removed.push(probe.id);
            return false;
        }
        true
    });
    removed
}

/// Settles a compiled change that may have folded regions together: which face
/// keeps which region, and what becomes of the regions, sources and probes a
/// merge leaves without one. Region 1 keeps the exterior identity, so an
/// exterior merge takes the chosen region's material into it rather than the
/// other way round.
pub(super) fn settle_merge(
    candidate: &mut TopologyDocumentModel,
    topology: &TopologySnapshot,
    landings: &Landings,
    keep_region: Option<RegionId>,
) -> Result<MergeSettlement, String> {
    let merge = landings.merge();
    let choices = merge.map(|merge| merge.regions.clone()).unwrap_or_default();
    let (chosen_survivor, survivor) = resolve_survivor(&choices, keep_region)?;
    let region_remaps = match (chosen_survivor, survivor) {
        (Some(from), Some(to)) if from != to => vec![(from, to)],
        _ => vec![],
    };

    // Faces whose region the change decides: the merged face takes the
    // survivor; a face that lost its only anchor but absorbed nothing keeps
    // what it had under a fresh anchor.
    let mut forced = BTreeMap::<FaceId, Option<RegionId>>::new();
    let mut kept = BTreeSet::new();
    for (face, landing) in &landings.faces {
        if merge.is_some_and(|merge| merge.face == *face) {
            forced.insert(*face, survivor);
            continue;
        }
        if landing.live.is_empty() {
            let mut regions = landing.dead_regions.iter().copied();
            match (regions.next(), regions.next()) {
                (Some(region), None) => {
                    forced.insert(*face, Some(region));
                    kept.insert(region);
                }
                (None, None) if landing.dead_hole => {
                    forced.insert(*face, None);
                }
                _ => {}
            }
        } else if landing.live.len() > 1 {
            // Several anchors landed on one face naming at most one region
            // between them - a hole absorbed into its neighbour, or two
            // holes merging. Two or more would have been the merge face
            // above. There is nothing to ask, since the face can only
            // become that one region, but the rebuild still has to be told
            // which of the anchors decides it.
            forced.insert(*face, landing.regions().into_iter().next());
        }
    }
    candidate.draft.face_assignments = rebuild_face_assignments(&landings.live, topology, &forced)?;

    if let Some((from, to)) = region_remaps.first().copied() {
        // The name goes with the region chosen, as its sources and probes do.
        match candidate.region_names.remove(&from) {
            Some(name) => {
                candidate.region_names.insert(to, name);
            }
            None => {
                candidate.region_names.remove(&to);
            }
        }
        let replacement = candidate
            .draft
            .region(from)
            .copied()
            .ok_or("Selected surviving region no longer exists")?;
        let exterior = candidate
            .draft
            .regions
            .iter_mut()
            .find(|region| region.id == to)
            .ok_or("Exterior region no longer exists")?;
        exterior.material = replacement.material;
        // The kept region's origin and angle, with the World attachment the
        // background has to have: reset to world, its source moved to the
        // domain centre and its anisotropy turned back without a word (ED-5
        // of the 2026-10-20 review).
        exterior.frame = MaterialFrame {
            attachment: MaterialFrameAttachment::World,
            ..replacement.frame
        };
    }
    // Regions leave the document relative to the surviving identity, but
    // their dependents follow the user's choice: keeping the other material
    // across an exterior merge moves its sources and probes onto region 1
    // and drops region 1's own, whose material just got replaced.
    let removed_regions = choices
        .iter()
        .chain(&landings.vanishing)
        .copied()
        .filter(|region| Some(*region) != survivor && !kept.contains(region))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let dropped = choices
        .iter()
        .chain(&landings.vanishing)
        .copied()
        .filter(|region| Some(*region) != chosen_survivor && !kept.contains(region))
        .collect::<BTreeSet<_>>();
    candidate
        .draft
        .regions
        .retain(|region| !removed_regions.contains(&region.id));
    candidate.draft.volume_sources.retain_mut(|source| {
        if let Some((_, to)) = region_remaps
            .iter()
            .find(|(from, _)| source.region == *from)
        {
            source.region = *to;
            true
        } else {
            !dropped.contains(&source.region)
        }
    });
    let removed_probes = settle_region_probes(&mut candidate.probes, &region_remaps, &dropped);
    Ok(MergeSettlement {
        removed_regions,
        region_remaps,
        removed_probes,
    })
}

fn rebuild_face_assignments(
    live: &[(FaceId, AuthoredFaceAssignment)],
    topology: &TopologySnapshot,
    forced: &BTreeMap<FaceId, Option<RegionId>>,
) -> Result<Vec<AuthoredFaceAssignment>, String> {
    let mut rebuilt = vec![];
    for face in &topology.faces {
        let candidates = live
            .iter()
            .filter(|(candidate, _)| *candidate == face.id)
            .map(|(_, assignment)| *assignment)
            .collect::<Vec<_>>();
        if let Some(region) = forced.get(&face.id) {
            let anchor = candidates
                .first()
                .map(|assignment| assignment.anchor)
                .or_else(|| any_face_anchor(topology, face.id))
                .ok_or("Merged face has no stable boundary anchor")?;
            rebuilt.push(AuthoredFaceAssignment {
                anchor,
                region: *region,
            });
        } else if candidates.len() == 1 {
            rebuilt.push(candidates[0]);
        } else if candidates.is_empty() {
            return Err("Removal left a face without an anchor".into());
        } else {
            return Err("Removal merged unrelated face assignments".into());
        }
    }
    Ok(rebuilt)
}

/// Which old face contributions land on one face of the compiled removal.
#[derive(Default)]
pub(super) struct Landing {
    pub(super) live: Vec<AuthoredFaceAssignment>,
    pub(super) dead_regions: BTreeSet<RegionId>,
    pub(super) dead_hole: bool,
}

impl Landing {
    fn regions(&self) -> BTreeSet<RegionId> {
        self.live
            .iter()
            .filter_map(|assignment| assignment.region)
            .chain(self.dead_regions.iter().copied())
            .collect()
    }
}

/// A face of the recompiled arrangement that absorbed two or more active
/// regions.
pub(super) struct Merge {
    face: FaceId,
    regions: BTreeSet<RegionId>,
}

/// Where every authored face assignment landed once a change was compiled, and
/// what that says about regions folding together.
///
/// Deletion and welding arrive at the same question from opposite directions.
/// One removes the edge that separated two faces; the other moves an endpoint
/// until the circuit that separated them no longer closes. Either way two
/// regions end up naming one face, and nothing in the document says which
/// material survives.
pub(super) struct Landings {
    faces: BTreeMap<FaceId, Landing>,
    live: Vec<(FaceId, AuthoredFaceAssignment)>,
    /// Faces two or more active regions landed on together. One is a survivor
    /// question; more than one is more questions than a single answer settles,
    /// and each caller refuses that in its own words.
    pub(super) merges: Vec<Merge>,
    /// Regions whose only anchor did not survive the change.
    vanishing: BTreeSet<RegionId>,
}

impl Landings {
    pub(super) fn new(
        faces: BTreeMap<FaceId, Landing>,
        live: Vec<(FaceId, AuthoredFaceAssignment)>,
        vanishing: BTreeSet<RegionId>,
    ) -> Self {
        let merges = faces
            .iter()
            .filter_map(|(face, landing)| {
                let regions = landing.regions();
                (regions.len() >= 2).then_some(Merge {
                    face: *face,
                    regions,
                })
            })
            .collect();
        Self {
            faces,
            live,
            merges,
            vanishing,
        }
    }

    pub(super) fn merge(&self) -> Option<&Merge> {
        match self.merges.as_slice() {
            [merge] => Some(merge),
            _ => None,
        }
    }

    /// The regions a merge would fold together, for the caller to ask about.
    pub(super) fn choices(&self) -> Vec<RegionId> {
        self.merge()
            .map(|merge| merge.regions.iter().copied().collect())
            .unwrap_or_default()
    }
}

/// What settling a merge did to the regions hanging off the folded faces.
#[derive(Default)]
pub(super) struct MergeSettlement {
    pub(super) removed_regions: Vec<RegionId>,
    pub(super) region_remaps: Vec<(RegionId, RegionId)>,
    pub(super) removed_probes: Vec<ProbeId>,
}

/// Resolves the caller's survivor choice against the regions a removal merges.
/// Region 1 is the stable exterior identity: an exterior merge always keeps it
/// and transfers the chosen region's material into it instead.
fn resolve_survivor(
    choices: &BTreeSet<RegionId>,
    keep_region: Option<RegionId>,
) -> Result<(Option<RegionId>, Option<RegionId>), String> {
    let chosen = match choices.len() {
        0 => {
            if keep_region.is_some() {
                return Err("An inactive curve has no material region to keep".into());
            }
            None
        }
        1 => {
            let only = *choices.iter().next().unwrap();
            if keep_region.is_some_and(|selected| selected != only) {
                return Err("Selected surviving material is not adjacent to this curve".into());
            }
            Some(only)
        }
        _ => {
            let selected =
                keep_region.ok_or("Choose which adjacent material survives this deletion")?;
            if !choices.contains(&selected) {
                return Err("Selected surviving material is not adjacent to this curve".into());
            }
            Some(selected)
        }
    };
    let survivor = if choices.contains(&BACKGROUND_REGION) {
        Some(BACKGROUND_REGION)
    } else {
        chosen
    };
    Ok((chosen, survivor))
}
