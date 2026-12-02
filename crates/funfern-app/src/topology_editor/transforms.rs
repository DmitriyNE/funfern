//! Moving geometry: the viewport's transforms of a selection, with the frames
//! that follow them, and the outer domain's resize with the anchors attached
//! to its sides.

use super::*;

impl TopologyEditor {
    /// Resizes the outer rectangle with what is attached to it, as
    /// `resize_outer_domain` carries it. A resize that leaves an attachment
    /// nowhere to go changes nothing.
    pub fn set_domain_during_edit(&mut self, domain: DomainRect) -> Result<(), String> {
        if !domain.valid() {
            return Err("Domain extents are invalid".into());
        }
        if self.document.model.draft.geometry.domain != domain {
            let mut draft = self.document.model.draft.clone();
            resize_outer_domain(&mut draft, domain)?;
            self.document.model.draft = draft;
            self.changed();
        }
        Ok(())
    }

    pub fn set_domain(&mut self, domain: DomainRect) -> Result<(), String> {
        if self.document.model.draft.geometry.domain == domain {
            return Ok(());
        }
        self.begin();
        if let Err(error) = self.set_domain_during_edit(domain) {
            self.cancel();
            return Err(error);
        }
        self.commit();
        Ok(())
    }

    /// Applies a topology-native viewport transform without opening or closing
    /// a history transaction. Drag gestures call this repeatedly between
    /// [`Self::begin`] and [`Self::commit`], so one complete drag remains one
    /// undo entry.
    pub fn apply_transform_updates_during_edit(
        &mut self,
        updates: &[TopologyTransformUpdate],
    ) -> Result<(), String> {
        let geometry = self.document.model.draft.geometry.clone();
        self.apply_transform_updates_to_during_edit(geometry, updates)
    }

    /// Applies a transform to `start` rather than to the draft, for a drag that
    /// applies its whole transform so far to the geometry it began with every
    /// frame. The result is compared with the draft as it stands, so a drag
    /// brought back to its start still restores the geometry, revalidates and
    /// puts the frames back.
    pub fn apply_transform_updates_from_during_edit(
        &mut self,
        start: &TopologyGeometry,
        updates: &[TopologyTransformUpdate],
    ) -> Result<(), String> {
        self.apply_transform_updates_to_during_edit(start.clone(), updates)
    }

    fn apply_transform_updates_to_during_edit(
        &mut self,
        mut geometry: TopologyGeometry,
        updates: &[TopologyTransformUpdate],
    ) -> Result<(), String> {
        if updates.is_empty() {
            return Err("Transform has no geometry to update".into());
        }
        for update in updates {
            match *update {
                TopologyTransformUpdate::Control {
                    curve,
                    control,
                    point,
                } => {
                    let curve = geometry
                        .curves
                        .iter_mut()
                        .find(|candidate| candidate.id == curve)
                        .ok_or("Curve no longer exists")?;
                    match &mut curve.spline {
                        CurveSpline::Closed(spline) => spline.set_control(control, point),
                        CurveSpline::Open(spline) => spline.set_control(control, point),
                    }
                    .map_err(|error| error.to_string())?;
                }
                TopologyTransformUpdate::Vertex { vertex, point } => {
                    if !point.finite() {
                        return Err("Junction position must be finite".into());
                    }
                    let domain = geometry.domain;
                    let vertex = geometry
                        .vertices
                        .iter_mut()
                        .find(|candidate| candidate.id == vertex)
                        .ok_or("Junction no longer exists")?;
                    vertex.location = match vertex.location {
                        TopologyVertexLocation::Free(_) => TopologyVertexLocation::Free(point),
                        TopologyVertexLocation::Interior(_) => {
                            TopologyVertexLocation::Interior(point)
                        }
                        TopologyVertexLocation::Outer { side, .. } => {
                            TopologyVertexLocation::Outer {
                                side,
                                fraction: outer_fraction(domain, side, point),
                            }
                        }
                    };
                }
            }
        }
        geometry
            .synchronize_vertices()
            .map_err(|issue| issue.to_string())?;
        if geometry == self.document.model.draft.geometry {
            return Ok(());
        }
        let followed = self.followed_frames(&geometry);
        let draft = &mut self.document.model.draft;
        for (region, frame) in followed {
            if let Some(region) = draft.regions.iter_mut().find(|item| item.id == region) {
                region.frame = frame;
            }
        }
        // From where the draft's vertices stand to where they go, so a drag
        // applying its whole transform to its start geometry each frame
        // carries the anchors once per frame, not once per frame from the
        // start.
        let moves = geometry
            .vertices
            .iter()
            .filter_map(|vertex| {
                let TopologyVertexLocation::Outer { side, fraction: to } = vertex.location else {
                    return None;
                };
                let from = draft
                    .geometry
                    .vertices
                    .iter()
                    .find(|previous| previous.id == vertex.id)?;
                let TopologyVertexLocation::Outer {
                    side: previous_side,
                    fraction: from,
                } = from.location
                else {
                    return None;
                };
                (previous_side == side && from != to).then_some((side, from, to))
            })
            .collect::<Vec<_>>();
        carry_outer_anchors(&mut draft.face_assignments, &moves);
        draft.geometry = geometry;
        self.changed();
        Ok(())
    }

    /// The frames that travel with a transform. A region whose frame follows
    /// it moves with its subdomain when the whole outer boundary of the face it
    /// owns has moved by one similarity - a translation, rotation or uniform
    /// scale - and stays where it is otherwise: a reshaped subdomain has no
    /// motion to follow, and one touching the outer domain cannot move whole.
    /// Only the outer cycle counts, so a hole inside the subdomain does not
    /// have to move with it.
    ///
    /// Both the motion and the frame are taken from where the edit began. A
    /// drag applies its whole transform so far to the geometry it began with
    /// every frame, so a frame moved from where it had got to would be moved
    /// once per frame. For the same reason a frame that does not follow is
    /// given the one it began with: a drag brought back to its start, or on to
    /// a shape that is no similarity, must not keep a frame an earlier drag
    /// frame moved.
    fn followed_frames(&self, moved: &TopologyGeometry) -> Vec<(RegionId, MaterialFrame)> {
        let topology = &self
            .compiled_draft
            .as_ref()
            .unwrap_or(&self.compiled_accepted)
            .topology;
        let draft = self
            .before
            .as_ref()
            .map_or(&self.document.model.draft, |before| &before.draft);
        let mut owners = BTreeMap::<RegionId, usize>::new();
        for assignment in &draft.face_assignments {
            if let Some(region) = assignment.region {
                *owners.entry(region).or_default() += 1;
            }
        }
        let controls = |geometry: &TopologyGeometry, curve: CurveId| {
            geometry
                .curves
                .iter()
                .find(|candidate| candidate.id == curve)
                .map(|curve| match &curve.spline {
                    CurveSpline::Closed(spline) => spline.controls().to_vec(),
                    CurveSpline::Open(spline) => spline.controls().to_vec(),
                })
        };
        let mut followed = Vec::new();
        for assignment in &draft.face_assignments {
            let Some(region) = assignment.region.and_then(|region| draft.region(region)) else {
                continue;
            };
            // A region spread over several faces has no single boundary whose
            // motion it could follow.
            if region.frame.attachment != MaterialFrameAttachment::FollowRegion
                || owners.get(&region.id) != Some(&1)
            {
                continue;
            }
            let Some(face) = assignment
                .anchor
                .resolve(topology)
                .ok()
                .and_then(|face| topology.face(face))
            else {
                continue;
            };
            let Some(outer) = face.boundaries.first() else {
                continue;
            };
            let curves = outer
                .iter()
                .map(|step| topology.edges.get(step.edge).and_then(|edge| edge.curve))
                .collect::<Option<BTreeSet<_>>>();
            let Some(curves) = curves else { continue };
            let (mut old, mut new) = (Vec::new(), Vec::new());
            for curve in curves {
                let (Some(before), Some(after)) =
                    (controls(&draft.geometry, curve), controls(moved, curve))
                else {
                    old.clear();
                    break;
                };
                old.extend(before);
                new.extend(after);
            }
            if old.is_empty() {
                continue;
            }
            let motion = (old != new).then(|| similarity(&old, &new)).flatten();
            let Some((old_center, new_center, a, b)) = motion else {
                followed.push((region.id, region.frame));
                continue;
            };
            let relative = region.frame.origin - old_center;
            followed.push((
                region.id,
                MaterialFrame {
                    origin: new_center
                        + Point2::new(
                            a * relative.x - b * relative.y,
                            b * relative.x + a * relative.y,
                        ),
                    angle_radians: region.frame.angle_radians + b.atan2(a),
                    attachment: region.frame.attachment,
                },
            ));
        }
        followed
    }

    pub fn apply_transform_updates(
        &mut self,
        updates: &[TopologyTransformUpdate],
    ) -> Result<(), String> {
        self.begin();
        if let Err(error) = self.apply_transform_updates_during_edit(updates) {
            self.cancel();
            return Err(error);
        }
        self.commit();
        Ok(())
    }
}

/// Carries each Outer face anchor along with the breakpoints of its side -
/// the corners and the vertices on it - as `moves` take a vertex from one
/// fraction to another, so the anchor keeps its place between them and
/// names the same face. A domain resize moves every vertex this way; a
/// junction dragged along its side moves one, and left where it was, an
/// anchor the junction passed over named the face on the other side,
/// DuplicateFace and an invalid draft (ED-3 of the 2026-10-20 review).
fn carry_outer_anchors(
    assignments: &mut [AuthoredFaceAssignment],
    moves: &[(OuterSide, f64, f64)],
) {
    const END: f64 = 1.0e-12;
    let mut breakpoints = OuterSide::ALL.map(|_| vec![(0.0, 0.0), (1.0, 1.0)]);
    for (side, from, to) in moves {
        breakpoints[side.index()].push((*from, *to));
    }
    for points in &mut breakpoints {
        points.sort_by(|left, right| left.0.total_cmp(&right.0));
    }
    for assignment in assignments {
        let FaceAnchor::Outer { side, fraction } = &mut assignment.anchor else {
            continue;
        };
        let points = &breakpoints[side.index()];
        let Some(pair) = points
            .windows(2)
            .find(|pair| (pair[0].0..=pair[1].0).contains(fraction))
        else {
            continue;
        };
        let [(start, start_moved), (end, end_moved)] = [pair[0], pair[1]];
        let within = if end - start > END {
            (*fraction - start) / (end - start)
        } else {
            0.0
        };
        *fraction = start_moved + within * (end_moved - start_moved);
    }
}

pub(super) fn outer_attachment_point(
    domain: DomainRect,
    side: OuterSide,
    fraction: f64,
) -> Result<Point2, String> {
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        return Err("Outer attachment fraction is invalid".into());
    }
    Ok(match side {
        OuterSide::Bottom => Point2::new(domain.min_x + domain.width() * fraction, domain.min_y),
        OuterSide::Right => Point2::new(domain.max_x, domain.min_y + domain.height() * fraction),
        OuterSide::Top => Point2::new(domain.max_x - domain.width() * fraction, domain.max_y),
        OuterSide::Left => Point2::new(domain.min_x, domain.max_y - domain.height() * fraction),
    })
}

fn outer_fraction(domain: DomainRect, side: OuterSide, point: Point2) -> f64 {
    fraction_along(domain, side, point).clamp(0.0, 1.0)
}

/// Where `point` projects onto `side`, as a fraction of it that is not held to
/// the side: below zero or past one is off its ends.
fn fraction_along(domain: DomainRect, side: OuterSide, point: Point2) -> f64 {
    match side {
        OuterSide::Bottom => (point.x - domain.min_x) / domain.width(),
        OuterSide::Right => (point.y - domain.min_y) / domain.height(),
        OuterSide::Top => (domain.max_x - point.x) / domain.width(),
        OuterSide::Left => (domain.max_y - point.y) / domain.height(),
    }
}

/// Moves the outer rectangle of `scene` to `domain` and takes what is attached
/// to it along. A vertex on a side keeps its place along that side, so the
/// side it is on carries it and a neighbour's growing or shrinking does not
/// slide it. The curves ending there follow their vertices, and a face
/// anchored on a side keeps its place between the corners and vertices
/// either side of it, so it still names the same face. A side carried past a
/// vertex on its neighbour would leave that vertex off the rectangle, and is
/// refused.
fn resize_outer_domain(scene: &mut TopologyScene, domain: DomainRect) -> Result<(), String> {
    const END: f64 = 1.0e-12;
    let previous = scene.geometry.domain;
    let mut moves = vec![];
    for vertex in &mut scene.geometry.vertices {
        let TopologyVertexLocation::Outer { side, fraction } = &mut vertex.location else {
            continue;
        };
        let point = outer_attachment_point(previous, *side, *fraction)?;
        let moved = fraction_along(domain, *side, point);
        if !(END..=1.0 - END).contains(&moved) {
            return Err(format!(
                "An attachment on the {} side is in the way",
                side.label().to_lowercase()
            ));
        }
        moves.push((*side, *fraction, moved));
        *fraction = moved;
    }
    carry_outer_anchors(&mut scene.face_assignments, &moves);
    scene.geometry.domain = domain;
    scene
        .geometry
        .synchronize_vertices()
        .map_err(|issue| issue.to_string())
}

/// The similarity `new = new_center + [a -b; b a] (old - old_center)` that maps
/// one point set onto another, when there is one to within rounding: a
/// translation, a rotation and a uniform scale, nothing that shears or bends.
fn similarity(old: &[Point2], new: &[Point2]) -> Option<(Point2, Point2, f64, f64)> {
    if old.len() != new.len() || old.len() < 2 {
        return None;
    }
    let old_center = old.iter().copied().reduce(|a, b| a + b)? / old.len() as f64;
    let new_center = new.iter().copied().reduce(|a, b| a + b)? / new.len() as f64;
    let (mut denominator, mut dot, mut cross) = (0.0, 0.0, 0.0);
    for (old, new) in old.iter().zip(new) {
        let old = *old - old_center;
        let new = *new - new_center;
        denominator += old.dot(old);
        dot += old.dot(new);
        cross += old.cross(new);
    }
    if !denominator.is_finite() || denominator <= f64::EPSILON {
        return None;
    }
    let (a, b) = (dot / denominator, cross / denominator);
    if !a.is_finite() || !b.is_finite() || a.hypot(b) <= 1.0e-8 {
        return None;
    }
    let scale = old
        .iter()
        .chain(new)
        .map(|point| point.norm())
        .fold(1.0_f64, f64::max);
    let residual = old
        .iter()
        .zip(new)
        .map(|(old, new)| {
            let relative = *old - old_center;
            let predicted = new_center
                + Point2::new(
                    a * relative.x - b * relative.y,
                    b * relative.x + a * relative.y,
                );
            (predicted - *new).norm()
        })
        .fold(0.0_f64, f64::max);
    (residual <= 1.0e-8 * scale).then_some((old_center, new_center, a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// ED-3 of the 2026-10-20 review: a separator's outer junction moved
    /// along its side left that side's Outer face anchors where they were,
    /// so a junction carried past the background's anchor left the anchor
    /// naming the face on the other side, DuplicateFace and an invalid
    /// draft. A domain resize already carried the anchors between a side's
    /// breakpoints; a junction move carries them the same way.
    #[test]
    fn moving_an_outer_junction_along_its_side_carries_the_sides_anchors() {
        let mut editor = TopologyEditor::default();
        let glass = editor.add_material().unwrap();
        settle(&mut editor);
        let domain = editor.document.model.draft.geometry.domain;
        let bottom_at =
            |fraction: f64| outer_attachment_point(domain, OuterSide::Bottom, fraction).unwrap();
        editor
            .create_open_curve(
                OpenCubicSpline::polyline(vec![
                    bottom_at(0.3),
                    outer_attachment_point(domain, OuterSide::Top, 0.3).unwrap(),
                ])
                .unwrap(),
                OpenCurvePurpose::SubdomainSeparator { material: glass },
                Some(outer(OuterSide::Bottom, 0.3)),
                Some(outer(OuterSide::Top, 0.3)),
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let bottom_anchor = |editor: &TopologyEditor| {
            editor
                .document
                .model
                .draft
                .face_assignments
                .iter()
                .find_map(|assignment| match assignment.anchor {
                    FaceAnchor::Outer {
                        side: OuterSide::Bottom,
                        fraction,
                    } => Some((assignment.region, fraction)),
                    _ => None,
                })
                .expect("the background is anchored on the bottom side")
        };
        let (region, before) = bottom_anchor(&editor);
        assert!(
            before > 0.3,
            "the anchor starts past the junction, at {before}"
        );
        let junction = editor
            .document
            .model
            .draft
            .geometry
            .vertices
            .iter()
            .find(|vertex| {
                matches!(
                    vertex.location,
                    TopologyVertexLocation::Outer {
                        side: OuterSide::Bottom,
                        ..
                    }
                )
            })
            .map(|vertex| vertex.id)
            .unwrap();
        editor
            .apply_transform_updates(&[TopologyTransformUpdate::Vertex {
                vertex: junction,
                point: bottom_at(0.7),
            }])
            .unwrap();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        let (region_after, after) = bottom_anchor(&editor);
        assert_eq!(region_after, region);
        // Carried between the moved junction and the corner, where it was
        // between the junction and the corner before.
        let expected = 0.7 + (before - 0.3) / 0.7 * 0.3;
        assert!(
            (after - expected).abs() < 1.0e-9,
            "the anchor sits at {after}, not {expected}"
        );
    }

    #[test]
    fn viewport_drag_is_one_history_entry_and_cancel_restores_geometry() {
        use crate::topology_viewport::{RigidTransform, TopologySpanTarget, plan_rigid_transform};

        let mut editor = TopologyEditor::default();
        editor
            .create_boundary_baffle(
                OpenCubicSpline::polyline(vec![Point2::new(-0.4, -0.2), Point2::new(0.4, -0.2)])
                    .unwrap(),
            )
            .unwrap();
        settle(&mut editor);
        let original = editor.document.model.draft.geometry.clone();
        let span = original.curves[0].spans[0].id;
        let selected = BTreeSet::from([TopologySpanTarget::Curve(span)]);

        editor.begin();
        for _ in 0..2 {
            let updates = plan_rigid_transform(
                &editor.document.model.draft.geometry,
                &selected,
                RigidTransform {
                    pivot: Point2::default(),
                    translation: Point2::new(0.05, 0.0),
                    rotation_radians: 0.0,
                    scale: 1.0,
                },
            )
            .unwrap();
            editor
                .apply_transform_updates_during_edit(&updates)
                .unwrap();
        }
        editor.commit();
        assert_eq!(editor.history_len(), (2, 0));
        assert_ne!(editor.document.model.draft.geometry, original);
        assert!(editor.undo());
        assert_eq!(editor.document.model.draft.geometry, original);

        let updates = plan_rigid_transform(
            &editor.document.model.draft.geometry,
            &selected,
            RigidTransform {
                pivot: Point2::default(),
                translation: Point2::new(0.0, 0.2),
                rotation_radians: 0.0,
                scale: 1.0,
            },
        )
        .unwrap();
        editor.begin();
        editor
            .apply_transform_updates_during_edit(&updates)
            .unwrap();
        editor.cancel();
        assert_eq!(editor.document.model.draft.geometry, original);
    }

    /// The outer rectangle takes what is attached to it along. Its vertices
    /// used to stay put as fractions of their sides while the curves ending
    /// on them did not move, so every resize of an attached scene was refused
    /// with a vertex mismatch, and a grown side slid the vertices on its
    /// neighbours along with it.
    #[test]
    fn a_domain_resize_carries_what_is_attached_to_it() {
        let close = |a: Point2, b: Point2| (a - b).norm() < 1.0e-12;
        let resized = |edit: fn(DomainRect) -> DomainRect| {
            let (mut editor, curves, material) = attached_to_three_sides();
            let domain = edit(editor.document.model.draft.geometry.domain);
            editor.set_domain(domain).unwrap();
            settle(&mut editor);
            assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
            assert_eq!(editor.document.model.accepted.geometry.domain, domain);
            (editor, curves, material)
        };

        // The top goes up and the separator's top end with it; the right
        // side's vertex stays where it is along that side.
        let (editor, [separator, side], _) = resized(|domain| DomainRect {
            max_y: 1.3,
            ..domain
        });
        assert!(close(
            curve_ends(&editor, separator)[1],
            Point2::new(0.0, 1.3)
        ));
        assert!(close(
            curve_ends(&editor, separator)[0],
            Point2::new(0.0, -1.0)
        ));
        assert!(close(curve_ends(&editor, side)[0], Point2::new(1.0, 0.0)));

        // The right side goes out and carries its own vertex; the vertices on
        // the top and bottom stay at x = 0.
        let (editor, [separator, side], _) = resized(|domain| DomainRect {
            max_x: 1.5,
            ..domain
        });
        assert!(close(
            curve_ends(&editor, separator)[0],
            Point2::new(0.0, -1.0)
        ));
        assert!(close(
            curve_ends(&editor, separator)[1],
            Point2::new(0.0, 1.0)
        ));
        assert!(close(curve_ends(&editor, side)[0], Point2::new(1.5, 0.0)));

        // The left side comes in close to the separator. The background's
        // anchor on the bottom keeps its place between the corner and the
        // separator's vertex; as a plain fraction it would have landed past
        // the vertex, in the new material's face.
        let (editor, [separator, ..], material) = resized(|domain| DomainRect {
            min_x: -0.2,
            ..domain
        });
        assert!(close(
            curve_ends(&editor, separator)[0],
            Point2::new(0.0, -1.0)
        ));
        assert_eq!(
            material_at(&editor, Point2::new(-0.1, 0.5)),
            Some(DEFAULT_MATERIAL)
        );
        assert_eq!(material_at(&editor, Point2::new(0.5, -0.5)), Some(material));

        // A drag is many small resizes in one edit, and lands where one does.
        let (one, ..) = resized(|domain| DomainRect {
            max_x: 1.5,
            ..domain
        });
        let (mut dragged, ..) = attached_to_three_sides();
        let start = dragged.document.model.draft.geometry.domain;
        dragged.begin();
        for step in 1..=50 {
            dragged
                .set_domain_during_edit(DomainRect {
                    max_x: 1.0 + 0.5 * step as f64 / 50.0,
                    ..start
                })
                .unwrap();
        }
        dragged.commit();
        settle(&mut dragged);
        assert_eq!(dragged.acceptance, TopologyAcceptance::Valid);
        for (a, b) in one
            .document
            .model
            .draft
            .geometry
            .vertices
            .iter()
            .zip(&dragged.document.model.draft.geometry.vertices)
        {
            let domain = one.document.model.draft.geometry.domain;
            assert!(close(a.point(domain).unwrap(), b.point(domain).unwrap()));
        }
        assert_eq!(dragged.history_len().0, one.history_len().0, "one entry");
    }

    /// A side cannot be carried past a vertex on its neighbour, which would
    /// leave the vertex off the rectangle: the resize is refused and nothing
    /// moves. A resize that is taken is one undo step, curves and all.
    #[test]
    fn a_resize_past_an_attachment_is_refused_and_one_that_is_taken_undoes() {
        let (mut editor, [separator, ..], _) = attached_to_three_sides();
        let before = editor.document.model.clone();
        let domain = before.draft.geometry.domain;
        let error = editor
            .set_domain(DomainRect {
                max_x: -0.1,
                ..domain
            })
            .unwrap_err();
        assert!(error.contains("bottom") || error.contains("top"), "{error}");
        assert_eq!(editor.document.model, before);
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

        editor
            .set_domain(DomainRect {
                max_y: 1.4,
                ..domain
            })
            .unwrap();
        settle(&mut editor);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.document.model.draft.geometry.domain, domain);
        assert_eq!(curve_ends(&editor, separator)[1], Point2::new(0.0, 1.0));
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
    }

    /// A subdomain's frame travels with it. Moving and turning the whole curve
    /// carries the origin through the same similarity and adds the turn to the
    /// angle; reshaping the curve leaves the frame where it was, and so does a
    /// frame attached to the world. A subdomain of a new material, whose frame
    /// is its own.
    #[test]
    fn a_moved_subdomain_carries_its_frame() {
        let mut editor = TopologyEditor::default();
        let material = editor.add_material().unwrap();
        settle(&mut editor);
        let centre = Point2::new(-0.42, 0.31);
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(centre, 0.18),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        let region = editor
            .document
            .model
            .draft
            .regions
            .iter()
            .find(|region| region.id != BACKGROUND_REGION)
            .unwrap()
            .id;
        let frame =
            |editor: &TopologyEditor| editor.document.model.draft.region(region).unwrap().frame;
        let controls = |editor: &TopologyEditor| match &editor
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|candidate| candidate.id == curve)
            .unwrap()
            .spline
        {
            CurveSpline::Closed(spline) => spline.controls().to_vec(),
            CurveSpline::Open(_) => unreachable!("the subdomain curve is closed"),
        };
        // An offset origin, so a rotation about the curve's centre has to move it.
        let mut authored = frame(&editor);
        authored.origin = centre + Point2::new(0.05, -0.02);
        authored.angle_radians = 0.2;
        editor.set_region_frame(region, authored).unwrap();

        let turn = 0.6_f64;
        let shift = Point2::new(0.3, -0.25);
        let authored_controls = controls(&editor);
        let pivot = controls(&editor)
            .iter()
            .copied()
            .reduce(|a, b| a + b)
            .unwrap()
            / controls(&editor).len() as f64;
        let rotate = |point: Point2| {
            let relative = point - pivot;
            pivot
                + shift
                + Point2::new(
                    turn.cos() * relative.x - turn.sin() * relative.y,
                    turn.sin() * relative.x + turn.cos() * relative.y,
                )
        };
        let updates = controls(&editor)
            .iter()
            .enumerate()
            .map(|(control, point)| TopologyTransformUpdate::Control {
                curve,
                control,
                point: rotate(*point),
            })
            .collect::<Vec<_>>();
        editor.apply_transform_updates(&updates).unwrap();
        let moved = frame(&editor);
        assert!(
            (moved.origin - rotate(authored.origin)).norm() < 1.0e-9,
            "the origin went to {:?}, not {:?}",
            moved.origin,
            rotate(authored.origin)
        );
        assert!((moved.angle_radians - (authored.angle_radians + turn)).abs() < 1.0e-9);
        assert_eq!(moved.attachment, MaterialFrameAttachment::FollowRegion);
        // Undo takes a frame that moved back with its curve, and redo brings
        // both again.
        let turned = controls(&editor);
        assert!(editor.undo());
        assert_eq!(frame(&editor), authored);
        assert_eq!(controls(&editor), authored_controls);
        assert!(editor.redo());
        assert_eq!(frame(&editor), moved);
        assert_eq!(controls(&editor), turned);

        // A drag applies its whole transform so far to the geometry it began
        // with every frame. The frame must land where one transform puts it,
        // not be moved once per frame.
        let start = editor.document.model.draft.geometry.clone();
        let base = controls(&editor);
        let origin = frame(&editor).origin;
        let shifted = |offset: Point2| {
            base.iter()
                .enumerate()
                .map(|(control, point)| TopologyTransformUpdate::Control {
                    curve,
                    control,
                    point: *point + offset,
                })
                .collect::<Vec<_>>()
        };
        editor.begin();
        for step in 1..=5 {
            let offset = Point2::new(0.02 * step as f64, 0.01 * step as f64);
            editor
                .apply_transform_updates_from_during_edit(&start, &shifted(offset))
                .unwrap();
        }
        editor.commit();
        assert!(
            (frame(&editor).origin - (origin + Point2::new(0.1, 0.05))).norm() < 1.0e-9,
            "five drag frames moved the origin to {:?}",
            frame(&editor).origin
        );
        editor.undo();
        settle(&mut editor);
        let moved = frame(&editor);

        // Reported: a drag taken 0.3 across and back to its start, each frame
        // validated, left the outline home but the accepted geometry and the
        // frame 0.3 across, and called that Valid.
        editor.begin();
        for offset in [Point2::new(0.3, 0.0), Point2::default()] {
            editor
                .apply_transform_updates_from_during_edit(&start, &shifted(offset))
                .unwrap();
            settle(&mut editor);
        }
        editor.commit();
        settle(&mut editor);
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);
        assert_eq!(editor.document.model.accepted.geometry, start);
        assert_eq!(frame(&editor), moved);
        assert_eq!(
            editor.document.model.accepted.region(region).unwrap().frame,
            moved
        );

        // Reshaping moves one control only: nothing to follow.
        let nudged = controls(&editor)[0] + Point2::new(0.03, 0.0);
        editor
            .apply_transform_updates(&[TopologyTransformUpdate::Control {
                curve,
                control: 0,
                point: nudged,
            }])
            .unwrap();
        assert_eq!(frame(&editor), moved);

        // A world frame stays in the world.
        let mut world = moved;
        world.attachment = MaterialFrameAttachment::World;
        editor.set_region_frame(region, world).unwrap();
        let before_world_move = controls(&editor);
        let updates = controls(&editor)
            .iter()
            .enumerate()
            .map(|(control, point)| TopologyTransformUpdate::Control {
                curve,
                control,
                point: *point + Point2::new(-0.1, 0.1),
            })
            .collect::<Vec<_>>();
        editor.apply_transform_updates(&updates).unwrap();
        assert_eq!(frame(&editor), world);

        // Undo takes the curve back and the world frame stays with it. The
        // frame alone is the same before and after, so compared alone the
        // check could not fail (VER-53 of the 2026-10-20 review).
        assert!(editor.undo());
        assert_eq!(controls(&editor), before_world_move);
        assert_eq!(frame(&editor), world);
    }
}
