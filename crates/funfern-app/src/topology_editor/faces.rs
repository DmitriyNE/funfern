//! The faces' assignments: the region or hole a face carries, turning a face
//! into a hole or back, and the assignments and frames of new faces.

use super::*;

impl TopologyEditor {
    /// The face a closed curve encloses, identified through the authored anchor
    /// that curve owns rather than through snapshot traversal order.
    /// The face assignment anchored on `curve`, by document index. A curve that
    /// bounds more than one face owns more than one; this returns the first, so
    /// callers that must be exact should pick the face themselves.
    pub fn enclosed_assignment(&self, curve: CurveId) -> Option<usize> {
        self.document
            .model
            .draft
            .face_assignments
            .iter()
            .position(|assignment| {
                matches!(
                    assignment.anchor,
                    FaceAnchor::Curve { curve: owner, .. } if owner == curve
                )
            })
    }

    /// The region an assignment carries, or `None` when that face is a hole.
    pub fn assignment_region(&self, assignment: usize) -> Option<RegionId> {
        self.document
            .model
            .draft
            .face_assignments
            .get(assignment)
            .and_then(|assignment| assignment.region)
    }

    /// Turns one assigned face into a hole, or back into a subdomain carrying
    /// `material`. Only that face's own boundary is re-walled, and only where it
    /// genuinely divides two faces: such a span transmits exactly when the faces
    /// on both of its sides are active subdomains. A slit inside the face keeps
    /// whatever the user gave it, and nothing outside the face is touched.
    pub fn set_face_disposition(
        &mut self,
        assignment: usize,
        material: Option<MaterialId>,
    ) -> Result<(), String> {
        if let Some(material) = material {
            self.require_material(material)?;
        }
        let compiled = self
            .compiled_draft
            .clone()
            .ok_or("Resolve the invalid draft before changing this subdomain".to_owned())?;
        let current = self
            .document
            .model
            .draft
            .face_assignments
            .get(assignment)
            .copied()
            .ok_or("That subdomain no longer exists")?;
        if current.region.is_some() == material.is_some() {
            if let (Some(region), Some(material)) = (current.region, material) {
                return self.set_region_material(region, material);
            }
            return Ok(());
        }
        let face = current
            .anchor
            .resolve(&compiled.topology)
            .map_err(|issue| issue.to_string())?;

        // Which faces carry a material once this change lands.
        let mut active = compiled
            .assignments
            .iter()
            .filter(|assignment| assignment.region.is_some())
            .map(|assignment| assignment.face)
            .collect::<BTreeSet<_>>();
        if material.is_some() {
            active.insert(face);
        } else {
            active.remove(&face);
        }
        let mut walls = BTreeSet::new();
        let mut openings = BTreeSet::new();
        for edge in &compiled.topology.edges {
            let CompiledEdgeSource::Curve(span) = edge.source else {
                continue;
            };
            if edge.left == edge.right || (edge.left != face && edge.right != face) {
                continue;
            }
            if active.contains(&edge.left) && active.contains(&edge.right) {
                openings.insert(span);
            } else {
                walls.insert(span);
            }
        }

        let mut candidate = self.document.model.clone();
        for curve in &mut candidate.draft.geometry.curves {
            for span in &mut curve.spans {
                if walls.contains(&span.id) {
                    span.behavior = SpanBehavior::REFLECTING;
                } else if openings.contains(&span.id) {
                    span.behavior = SpanBehavior::Transmitting;
                }
            }
        }
        let slot = candidate
            .draft
            .face_assignments
            .get_mut(assignment)
            .ok_or("That subdomain no longer exists")?;
        // Provisional, like a removal's second curve: the allocator only moves
        // once the candidate has compiled, so a refused command burns no id.
        let allocated = match material {
            Some(material) => {
                let id = RegionId(self.next_region);
                slot.region = Some(id);
                let frame = face_frame(&compiled.topology, Some(face));
                candidate.draft.regions.push(Region {
                    id,
                    material,
                    frame,
                });
                true
            }
            None => {
                slot.region = None;
                if let Some(region) = current.region {
                    drop_region_dependents(&mut candidate, region);
                }
                false
            }
        };
        candidate
            .draft
            .compile(self.revision.wrapping_add(1))
            .map_err(|issue| issue.to_string())?;
        if allocated {
            self.next_region = self
                .next_region
                .checked_add(1)
                .ok_or("Region IDs exhausted")?;
        }
        self.begin();
        self.document.model = candidate;
        self.changed();
        self.commit();
        Ok(())
    }

    pub(super) fn assign_new_faces(
        &mut self,
        scene: &mut TopologyScene,
        topology: &TopologySnapshot,
        new_curve: CurveId,
        source_region: Option<RegionId>,
        separator_material: Option<MaterialId>,
    ) -> Result<(), String> {
        let mut assigned = BTreeSet::new();
        for assignment in &scene.face_assignments {
            assigned.insert(
                assignment
                    .anchor
                    .resolve(topology)
                    .map_err(|issue| issue.to_string())?,
            );
        }
        let new_faces = topology
            .faces
            .iter()
            .map(|face| face.id)
            .filter(|face| !assigned.contains(face))
            .collect::<Vec<_>>();
        if separator_material.is_some() && new_faces.len() > 1 {
            return Err("A subdomain separator cannot divide more than one face at once".into());
        }
        if separator_material.is_some() && !new_faces.is_empty() && source_region.is_none() {
            return Err("A subdomain separator cannot split an excluded face".into());
        }
        let source = source_region
            .map(|region| {
                scene
                    .region(region)
                    .copied()
                    .ok_or("Source region no longer exists")
            })
            .transpose()?;
        for face in new_faces {
            let anchor = curve_face_anchor(topology, new_curve, face)
                .ok_or("New face has no stable anchor on the drawn curve")?;
            let region = match source {
                Some(source) => {
                    let id = self.allocate_region()?;
                    scene.regions.push(Region {
                        id,
                        material: separator_material.unwrap_or(source.material),
                        // A daughter that keeps the old material keeps the old
                        // frame, a separator drawn with that material
                        // included: a medium that turns or varies with its
                        // frame would otherwise change across the line. A
                        // genuinely new subdomain starts centred on the face
                        // it owns instead of at the world origin.
                        frame: match separator_material {
                            Some(material) if material != source.material => {
                                face_frame(topology, Some(face))
                            }
                            _ => source.frame,
                        },
                    });
                    Some(id)
                }
                None => None,
            };
            scene
                .face_assignments
                .push(AuthoredFaceAssignment { anchor, region });
        }
        Ok(())
    }
}

fn curve_face_anchor(
    topology: &TopologySnapshot,
    curve: CurveId,
    face: FaceId,
) -> Option<FaceAnchor> {
    topology.edges.iter().find_map(|edge| {
        let CompiledEdgeSource::Curve(span) = edge.source else {
            return None;
        };
        if edge.curve != Some(curve) {
            return None;
        }
        let side = if edge.left == face {
            CurveTraceSide::Left
        } else if edge.right == face {
            CurveTraceSide::Right
        } else {
            return None;
        };
        Some(FaceAnchor::Curve {
            curve,
            span,
            side,
            parameter: (edge.parameter[0] + edge.parameter[1]) * 0.5,
        })
    })
}

pub(super) fn any_face_anchor(topology: &TopologySnapshot, face: FaceId) -> Option<FaceAnchor> {
    topology.edges.iter().find_map(|edge| {
        let parameter = (edge.parameter[0] + edge.parameter[1]) * 0.5;
        match edge.source {
            CompiledEdgeSource::Outer(side) if edge.left == face => Some(FaceAnchor::Outer {
                side,
                fraction: parameter,
            }),
            CompiledEdgeSource::Curve(span) => {
                let curve = edge.curve?;
                let side = if edge.left == face {
                    CurveTraceSide::Left
                } else if edge.right == face {
                    CurveTraceSide::Right
                } else {
                    return None;
                };
                Some(FaceAnchor::Curve {
                    curve,
                    span,
                    side,
                    parameter,
                })
            }
            _ => None,
        }
    })
}

/// Removes everything that only existed because a region did: its distributed
/// source and any probe integrating over it.
fn drop_region_dependents(model: &mut TopologyDocumentModel, region: RegionId) {
    model
        .draft
        .regions
        .retain(|candidate| candidate.id != region);
    model
        .draft
        .volume_sources
        .retain(|source| source.region != region);
    model.probes.retain(|probe| {
        !matches!(probe.target, TopologyProbeTarget::AreaRegion(candidate) if candidate == region)
    });
}

/// Seeds a new subdomain's local frame at the centre of the face it owns, so a
/// region-local profile or source starts somewhere inside the region rather than
/// at the world origin. It follows the subdomain, so moving the subdomain
/// carries the profile with it.
pub(super) fn face_frame(topology: &TopologySnapshot, face: Option<FaceId>) -> MaterialFrame {
    let mut frame = MaterialFrame {
        attachment: MaterialFrameAttachment::FollowRegion,
        ..MaterialFrame::world()
    };
    if let Some(origin) = face
        .and_then(|face| topology.face(face))
        .and_then(CompiledFace::centroid)
    {
        frame.origin = origin;
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// A transmitting span with an excluded face on one side has nothing to
    /// transmit into, so the plan walls it. The Edit panel calls that walled,
    /// and reads the two halves of the claim - the authored behaviour and the
    /// one live side - straight off the span context.
    #[test]
    fn a_transmitting_span_against_a_hole_reports_itself_walled() {
        use crate::topology_viewport::span_context;
        let mut editor = TopologyEditor::default();
        let loop_id = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.4),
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
            .collect::<BTreeSet<_>>();
        let walled = |editor: &TopologyEditor| {
            let compiled = editor.compiled_draft.as_ref().unwrap();
            spans
                .iter()
                .filter(|span| {
                    span_context(compiled, **span).is_some_and(|context| {
                        context.behavior == SpanBehavior::Transmitting
                            && context.left.active != context.right.active
                    })
                })
                .count()
        };
        assert_eq!(
            walled(&editor),
            0,
            "a hole's wall is authored as a boundary"
        );

        editor
            .set_span_behavior(&spans, SpanBehavior::Transmitting)
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(walled(&editor), spans.len());
        // What the badge claims: the plan reflects the whole curve back.
        let plan = &editor.compiled_draft.as_ref().unwrap().plan;
        assert!(
            plan.boundaries
                .iter()
                .filter(|boundary| matches!(
                    boundary.source,
                    PlannedBoundarySource::Curve { curve, .. } if curve == loop_id
                ))
                .all(|boundary| boundary.behavior == Some(SpanBehavior::REFLECTING)),
            "a walled span is planned reflecting on the side that is live"
        );
    }

    /// A span with an excluded face on either side bounds nothing the simulation
    /// solves, which is what the Edit panel calls inactive. Reachable now that a
    /// split subdomain's halves are emptied one at a time.
    #[test]
    fn a_span_between_two_holes_reports_itself_inactive() {
        use crate::topology_viewport::span_context;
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
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

        let inactive = |editor: &TopologyEditor, curve: CurveId| {
            let compiled = editor.compiled_draft.as_ref().unwrap();
            editor
                .document
                .model
                .draft
                .geometry
                .curve(curve)
                .unwrap()
                .spans
                .iter()
                .map(|span| {
                    span_context(compiled, span.id)
                        .is_some_and(|context| !context.left.active && !context.right.active)
                })
                .collect::<Vec<_>>()
        };
        assert!(
            inactive(&editor, separator).iter().all(|dead| !*dead),
            "the separator divides two live subdomains"
        );

        // Empty both halves; the separator then sits between two holes.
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
        assert!(
            inactive(&editor, separator).iter().all(|dead| *dead),
            "every separator span is now excluded on both sides"
        );
        assert!(
            inactive(&editor, loop_id).iter().all(|dead| !*dead),
            "the loop still divides the holes from the live background"
        );
    }

    /// Emptying a face walls only that face's own boundary. A span dividing two
    /// faces that both stay active is left alone, and a round trip reopens the
    /// spans whose far side is still a subdomain.
    #[test]
    fn a_face_disposition_rewalls_only_that_face() {
        let mut editor = TopologyEditor::default();
        let material = editor.document.model.draft.materials[0].id;
        let left = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.45, 0.0), 0.25),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        let right = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.45, 0.0), 0.25),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let face = editor.enclosed_assignment(left).expect("an enclosed face");
        let behavior = |editor: &TopologyEditor, curve: CurveId| {
            editor
                .document
                .model
                .draft
                .geometry
                .curve(curve)
                .unwrap()
                .spans
                .iter()
                .map(|span| matches!(span.behavior, SpanBehavior::Transmitting))
                .collect::<Vec<_>>()
        };
        let untouched = behavior(&editor, right);
        assert!(
            untouched.iter().all(|open| *open),
            "both start transmitting"
        );

        editor.set_face_disposition(face, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.assignment_region(face), None);
        assert!(
            behavior(&editor, left).iter().all(|open| !*open),
            "the emptied face is walled all the way round"
        );
        assert_eq!(
            behavior(&editor, right),
            untouched,
            "the other subdomain is not touched"
        );

        // A refused command must not spend a region id, so the allocator only
        // moves once the candidate has compiled. The refusal has to reach the
        // compile to test that: an id already in use, which the compile
        // refuses, where a missing subdomain is refused before any id is
        // drawn (VER-22 of the 2026-10-20 review).
        let before_allocator = editor.next_region;
        let before = editor.document.model.clone();
        let taken = editor
            .assignment_region(editor.enclosed_assignment(right).unwrap())
            .unwrap();
        editor.next_region = taken.0;
        assert!(
            editor.set_face_disposition(face, Some(material)).is_err(),
            "a region id already in use"
        );
        assert_eq!(editor.next_region, taken.0, "the refusal spent no id");
        assert_eq!(editor.document.model, before);
        editor.next_region = before_allocator;
        assert!(
            editor
                .set_face_disposition(usize::MAX, Some(material))
                .is_err(),
            "no such subdomain"
        );
        assert_eq!(editor.next_region, before_allocator);
        editor.set_face_disposition(face, Some(material)).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            editor.next_region,
            before_allocator + 1,
            "one subdomain, one id"
        );
        assert_eq!(
            editor.assignment_region(face),
            Some(RegionId(before_allocator)),
            "the region kept the id the candidate compiled with"
        );
        assert!(
            behavior(&editor, left).iter().all(|open| *open),
            "its boundary reopens onto the background, which is active"
        );
        assert!(editor.undo(), "one entry per command");
        settle(&mut editor);
        assert_eq!(editor.assignment_region(face), None, "back to the hole");
        assert!(editor.undo());
        settle(&mut editor);
        assert!(
            editor.assignment_region(face).is_some(),
            "back to the original subdomain"
        );
        assert!(
            behavior(&editor, left).iter().all(|open| *open),
            "and to its original transmitting boundary"
        );
    }

    /// A subdomain split by a separator is two faces, and each is disposed of
    /// on its own: emptying one leaves the other alive behind a new wall.
    #[test]
    fn half_of_a_split_subdomain_becomes_a_hole_on_its_own() {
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
        // Each half is its own face, so one of them becomes a hole on its own
        // and the separator between them turns into the wall that divides them.
        let faces = editor.document.model.draft.face_assignments.len();
        let half = editor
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
            .expect("a split half");
        editor.set_face_disposition(half, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            editor.document.model.draft.face_assignments.len(),
            faces,
            "the other half keeps its own assignment"
        );
        assert_eq!(editor.assignment_region(half), None, "that half is a hole");
        assert!(
            editor
                .document
                .model
                .draft
                .face_assignments
                .iter()
                .filter(|assignment| assignment.region.is_some())
                .count()
                >= 2,
            "the background and the surviving half stay active"
        );
        let separator = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id != loop_id)
            .expect("the separator");
        assert!(
            separator
                .spans
                .iter()
                .all(|span| !matches!(span.behavior, SpanBehavior::Transmitting)),
            "the separator now walls the hole off from its neighbour"
        );
    }

    /// A closed curve must be able to change between enclosing a subdomain and
    /// enclosing a hole without being deleted and redrawn.
    #[test]
    fn a_closed_curve_switches_between_subdomain_and_hole() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.1, -0.2), 0.3),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        let face = editor.enclosed_assignment(curve).expect("an enclosed face");
        let region = editor.assignment_region(face).expect("a subdomain");
        editor
            .set_volume_source(
                region,
                Some(VolumeSource {
                    region,
                    enabled: true,
                    profile: ScalarField::constant(1.0),
                    parameters: vec![],
                    signal: TimeSignal::harmonic(0.0, 1.0, 2.0, 0.0),
                }),
            )
            .unwrap();
        settle(&mut editor);

        editor.set_face_disposition(face, None).unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.assignment_region(face), None, "now a hole");
        assert!(
            editor.document.model.draft.region(region).is_none(),
            "the region and its dependents go with the interior"
        );
        assert!(editor.document.model.draft.volume_sources.is_empty());
        let curve_spans = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|candidate| candidate.id == curve)
            .unwrap();
        assert!(
            curve_spans
                .spans
                .iter()
                .all(|span| matches!(span.behavior, SpanBehavior::Separated { .. })),
            "a hole separates its traces"
        );

        editor
            .set_face_disposition(face, Some(DEFAULT_MATERIAL))
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let restored = editor.assignment_region(face).expect("a subdomain");
        assert_ne!(
            restored, region,
            "the interior takes a fresh stable identity"
        );
        let curve_spans = editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|candidate| candidate.id == curve)
            .unwrap();
        assert!(
            curve_spans
                .spans
                .iter()
                .all(|span| span.behavior == SpanBehavior::Transmitting)
        );
        let frame = editor.document.model.draft.region(restored).unwrap().frame;
        assert!((frame.origin - Point2::new(0.1, -0.2)).norm() < 0.05);
    }

    /// A face that keeps the material of the region it is cut from keeps
    /// that region's frame, whether a loop or a separator cuts it, so a
    /// medium that turns or varies with its frame goes on across the line
    /// unchanged. Until 2026-11-01 both were centred on their faces and
    /// turned by nothing, and IV-08 read an anisotropic medium in a frame
    /// turned by 0.4 apart across either by 0.3.
    #[test]
    fn a_face_that_keeps_its_material_keeps_its_frame() {
        let turned = MaterialFrame {
            origin: Point2::new(0.11, -0.07),
            angle_radians: 0.4,
            attachment: MaterialFrameAttachment::World,
        };
        let mut document = TopologyDocument::default();
        for scene in [&mut document.model.draft, &mut document.model.accepted] {
            scene.regions[0].frame = turned;
        }
        let mut editor = TopologyEditor::from_document(document).unwrap();
        settle(&mut editor);
        let daughters = |editor: &TopologyEditor| {
            editor
                .document
                .model
                .draft
                .regions
                .iter()
                .filter(|region| region.id != BACKGROUND_REGION)
                .map(|region| region.frame)
                .collect::<Vec<_>>()
        };
        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.42, 0.31), 0.18),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(daughters(&editor), vec![turned], "the loop's face");
        let domain = editor.document.model.draft.geometry.domain;
        editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    Point2::new(0.3, domain.min_y),
                    Point2::new(0.3, domain.max_y),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator {
                    material: DEFAULT_MATERIAL,
                },
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Bottom,
                    fraction: 0.65,
                })),
                Some(TopologyAttachment::Boundary(FaceAnchor::Outer {
                    side: OuterSide::Top,
                    fraction: 0.35,
                })),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(
            daughters(&editor),
            vec![turned, turned],
            "the loop's face and the separator's"
        );
    }
}
