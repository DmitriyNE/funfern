//! Headless document and command layer for the unified topology application.
//!
//! The visible editor consumes this layer through stable topology viewport
//! commands; no legacy object-role adapter belongs here.

use crate::document::{
    FarFieldSettings, MAX_PROBES, MAX_SEGMENT_PROBE_POINTS, PresentationSettings, ProbeId,
    ProbeReadouts, ProbeSamplingPreset,
};
use crate::topology_viewport::TopologyTransformUpdate;
use funfern_core::*;
use std::collections::{BTreeMap, BTreeSet};

mod attachments;
mod controls;
mod drawing;
mod faces;
mod merges;
mod probes;
mod removal;
mod scene;
mod spans;
#[cfg(test)]
mod test_support;
mod transforms;
mod welds;

use attachments::*;
use controls::*;
pub use drawing::attachment_faces;
use drawing::*;
use faces::*;
use merges::*;
pub use probes::{contiguous_span_path, line_probe_points, span_path};
use removal::*;
use spans::*;
use transforms::*;
use welds::*;

const HISTORY_LIMIT: usize = 100;

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyBoundaryProbeTarget {
    pub curve: CurveId,
    pub spans: Vec<CurveSpanId>,
    pub side: CurveTraceSide,
    pub reversed: bool,
    pub preset: ProbeSamplingPreset,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TopologyProbeTarget {
    Point(Point2),
    Segment {
        start: Point2,
        end: Point2,
        preset: ProbeSamplingPreset,
    },
    Boundary(TopologyBoundaryProbeTarget),
    AreaDisk {
        center: Point2,
        radius: f64,
    },
    AreaRegion(RegionId),
}

impl TopologyProbeTarget {
    /// The points a line or boundary probe samples along its path; the other
    /// probes sample none.
    pub fn line_points(&self) -> usize {
        match self {
            Self::Segment { preset, .. } => preset.spatial_points(),
            Self::Boundary(target) => target.preset.spatial_points(),
            Self::Point(_) | Self::AreaDisk { .. } | Self::AreaRegion(_) => 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyProbeDefinition {
    pub id: ProbeId,
    pub name: String,
    pub color: [u8; 3],
    pub enabled: bool,
    pub target: TopologyProbeTarget,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyDocumentModel {
    pub draft: TopologyScene,
    pub accepted: TopologyScene,
    pub probes: Vec<TopologyProbeDefinition>,
    pub source: PointSource,
    pub far_field: FarFieldSettings,
    /// The names given to regions, and with them to their faces; a region
    /// without one is called Background (the outer one) or Region n. Only
    /// regions the draft holds keep a name.
    pub region_names: BTreeMap<RegionId, String>,
}

/// The longest region name kept.
pub const REGION_NAME_LIMIT: usize = 64;

impl Default for TopologyDocumentModel {
    fn default() -> Self {
        let scene = TopologyScene::default();
        Self {
            draft: scene.clone(),
            accepted: scene,
            probes: vec![],
            source: PointSource::default(),
            far_field: FarFieldSettings::default(),
            region_names: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologyDocument {
    pub model: TopologyDocumentModel,
    pub presentation: PresentationSettings,
    /// What each probe's readout shows. Kept with the view, like
    /// `presentation`: an edit's undo leaves it, a replaced scene's brings it
    /// back with that scene, and the solver never sees it.
    pub readouts: ProbeReadouts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyAcceptance {
    Pending,
    Valid,
    Invalid(TopologySceneIssue),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedCurvePurpose {
    Subdomain { material: MaterialId },
    Hole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenCurvePurpose {
    SubdomainSeparator { material: MaterialId },
    BoundaryBaffle,
}

/// A viewport hit resolved against the editor's current compiled draft.
/// Snapshot-local face IDs are command input only and never enter the document.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopologyAttachment {
    Boundary(FaceAnchor),
    Junction {
        vertex: TopologyVertexId,
        face: FaceId,
    },
    /// A free endpoint of an open curve: `endpoint` is 0 for its start and 1
    /// for its end. Attaching here welds the two curves into one rather than
    /// materialising a vertex.
    LooseEnd {
        curve: CurveId,
        endpoint: usize,
    },
    /// An interior breakpoint that owns no vertex yet, such as the seam an
    /// earlier weld left. Attaching here turns the breakpoint into a junction
    /// without splitting a span; `side` says which face the arm comes from.
    Breakpoint {
        curve: CurveId,
        node: usize,
        side: CurveTraceSide,
    },
}

/// Two open curves fused end to end into one. `survivor` kept its identity and
/// direction; `absorbed` is gone, reversed first when the ends demanded it. The
/// seam is node `seam_node` of the survivor and `seam_control` is its on-curve
/// control, so the UI can select it. `absorbed_far_node` is where the absorbed
/// curve's other end landed on the survivor. `survivor == absorbed` records a
/// curve whose two loose ends met and closed into a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinRecord {
    pub survivor: CurveId,
    pub absorbed: CurveId,
    pub seam_node: usize,
    pub seam_control: usize,
    pub absorbed_far_node: usize,
}

/// What welding a loose end did. `curve` is the curve the dragged end now
/// belongs to; `seam_control` is set when two curves fused or a loop closed.
#[derive(Clone, Debug, PartialEq)]
pub struct TopologyWeld {
    pub curve: CurveId,
    pub seam_control: Option<usize>,
    pub span_splits: Vec<TopologySpanSplit>,
    pub removed_regions: Vec<RegionId>,
    pub region_remaps: Vec<(RegionId, RegionId)>,
    pub removed_probes: Vec<ProbeId>,
}

/// What detaching an end did. `control` is the control the freed end now
/// sits on, pulled back off what it was attached to.
#[derive(Clone, Debug, PartialEq)]
pub struct TopologyDetach {
    pub curve: CurveId,
    pub control: usize,
    pub removed_regions: Vec<RegionId>,
    pub region_remaps: Vec<(RegionId, RegionId)>,
    pub removed_probes: Vec<ProbeId>,
}

/// What a detach did, or what it needs before it can be done.
///
/// A divider separates two faces only while its circuit closes, and freeing
/// one of its ends opens it: the two regions become one face, and nothing
/// says which material survives. The detach reports that instead of
/// performing it, as a weld or a deletion that merges does.
#[derive(Clone, Debug, PartialEq)]
pub enum TopologyDetachOutcome {
    Detached(TopologyDetach),
    /// The regions the detach would fold together. Ask, then detach again
    /// with the answer.
    NeedsSurvivor(Vec<RegionId>),
}

/// What a weld did, or what it needs before it can be done.
///
/// A weld never removes an edge, but it does move the end it welds, and a
/// divider separates two faces only while its circuit closes. Welding a
/// divider's loose end onto something that does not reach a wall opens that
/// circuit, and the two regions it separated become one face with nothing to
/// say which material survives.
#[derive(Clone, Debug, PartialEq)]
pub enum TopologyWeldOutcome {
    Welded(TopologyWeld),
    /// The regions the weld would fold together. Ask, then weld again with the
    /// answer.
    NeedsSurvivor(Vec<RegionId>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopologySpanSplit {
    pub curve: CurveId,
    pub original: CurveSpanId,
    pub inserted: CurveSpanId,
    pub parameter: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyCurveEdit {
    pub curve: CurveId,
    pub span_splits: Vec<TopologySpanSplit>,
}

/// What a deletion changed beyond the spans it named. `pieces` are the curves a
/// partial cut left behind, in order, the first keeping the original identity;
/// `joined` records the pairs of loose ends it left at a two-arm junction and
/// fused.
#[derive(Clone, Debug, PartialEq)]
pub struct TopologyRemoval {
    pub pieces: Vec<CurveId>,
    pub joined: Vec<JoinRecord>,
    pub removed_regions: Vec<RegionId>,
    pub region_remaps: Vec<(RegionId, RegionId)>,
    pub removed_probes: Vec<ProbeId>,
}

/// Everything one deletion gesture removes: whole curves, and at most one curve
/// cut down to the spans outside a contiguous run.
///
/// It is one target rather than a list of them because which subdomains a
/// deletion merges is a property of the whole of it - two curves that each
/// merge nothing can merge two subdomains between them - and because one
/// gesture is one history entry. Build it with
/// [`TopologyEditor::removal_target`], which is where the one-partial-curve
/// rule is enforced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopologyRemovalTarget {
    curves: BTreeSet<CurveId>,
    run: Option<(CurveId, Vec<usize>)>,
}

impl TopologyRemovalTarget {
    pub fn curve(curve: CurveId) -> Self {
        Self {
            curves: BTreeSet::from([curve]),
            run: None,
        }
    }

    /// How many curves go whole. The rest of the deletion, if any, is the one
    /// curve it cuts.
    pub fn whole_curves(&self) -> usize {
        self.curves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.curves.is_empty() && self.run.is_none()
    }
}

/// One step of the undo or redo history: the model to return to, and, where
/// moving across the step swaps the whole scene, as New, an opened example or
/// a load does, rather than edit it, the presentation and readouts that came
/// with that scene. An edit leaves those as they are; a replaced scene's came
/// back without them, and the outgoing mesh edge, adaptation and readouts were
/// lost for good (PER-3 of the 2026-10-20 review).
#[derive(Clone, Debug)]
struct HistoryStep {
    model: TopologyDocumentModel,
    scene_view: Option<(PresentationSettings, ProbeReadouts)>,
}

impl HistoryStep {
    fn replaces_scene(&self) -> bool {
        self.scene_view.is_some()
    }
}

pub struct TopologyEditor {
    pub document: TopologyDocument,
    pub revision: u64,
    pub acceptance: TopologyAcceptance,
    pub compiled_draft: Option<CompiledTopologyScene>,
    pub compiled_accepted: CompiledTopologyScene,
    undo: Vec<HistoryStep>,
    redo: Vec<HistoryStep>,
    before: Option<TopologyDocumentModel>,
    job: Option<TopologySceneJob>,
    next_curve: u64,
    next_span: u64,
    next_region: u64,
    next_vertex: u64,
    next_material: u64,
    next_probe: u64,
}

impl Default for TopologyEditor {
    fn default() -> Self {
        let document = TopologyDocument::default();
        let compiled = document.model.accepted.compile(0).unwrap();
        Self {
            document,
            revision: 0,
            acceptance: TopologyAcceptance::Valid,
            compiled_draft: Some(compiled.clone()),
            compiled_accepted: compiled,
            undo: vec![],
            redo: vec![],
            before: None,
            job: None,
            next_curve: 1,
            next_span: 1,
            next_region: BACKGROUND_REGION.0 + 1,
            next_vertex: 1,
            next_material: DEFAULT_MATERIAL.0 + 1,
            next_probe: 1,
        }
    }
}

impl TopologyEditor {
    pub fn from_document(document: TopologyDocument) -> Result<Self, String> {
        // As the file holds it, a rule added since it was written aside: the
        // draft, validated as it is edited, names the rule until it is mended.
        let compiled_accepted = document
            .model
            .accepted
            .compile_structure(0)
            .map_err(|issue| format!("Accepted topology is invalid: {issue}"))?;
        let next_curve = next_id(
            document
                .model
                .draft
                .geometry
                .curves
                .iter()
                .chain(&document.model.accepted.geometry.curves)
                .map(|curve| curve.id.0),
        )?;
        let next_span = next_id(
            document
                .model
                .draft
                .geometry
                .curves
                .iter()
                .chain(&document.model.accepted.geometry.curves)
                .flat_map(|curve| curve.spans.iter().map(|span| span.id.0)),
        )?;
        let next_region = next_id(
            document
                .model
                .draft
                .regions
                .iter()
                .chain(&document.model.accepted.regions)
                .map(|region| region.id.0),
        )?;
        let next_vertex = next_id(
            document
                .model
                .draft
                .geometry
                .vertices
                .iter()
                .chain(&document.model.accepted.geometry.vertices)
                .map(|vertex| vertex.id.0),
        )?;
        let next_material = next_id(
            document
                .model
                .draft
                .materials
                .iter()
                .chain(&document.model.accepted.materials)
                .map(|material| material.id.0),
        )?;
        let next_probe = next_id(document.model.probes.iter().map(|probe| probe.id.0))?;
        let mut editor = Self {
            document,
            revision: 0,
            acceptance: TopologyAcceptance::Pending,
            compiled_draft: None,
            compiled_accepted,
            undo: vec![],
            redo: vec![],
            before: None,
            job: None,
            next_curve,
            next_span,
            next_region,
            next_vertex,
            next_material,
            next_probe,
        };
        editor.changed();
        Ok(editor)
    }

    pub fn begin(&mut self) {
        if self.before.is_none() {
            self.before = Some(self.document.model.clone());
        }
    }

    pub fn commit(&mut self) {
        let Some(before) = self.before.take() else {
            return;
        };
        if before == self.document.model {
            return;
        }
        self.undo.push(HistoryStep {
            model: before,
            scene_view: None,
        });
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn cancel(&mut self) {
        if let Some(before) = self.before.take() {
            let left = std::mem::replace(&mut self.document.model, before);
            self.changed();
            self.follow_accepted(&left.accepted);
        }
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.undo.pop() else {
            return false;
        };
        self.before = None;
        let left = std::mem::replace(&mut self.document.model, previous.model);
        let accepted = left.accepted.clone();
        let scene_view = previous.scene_view.map(|view| self.swap_scene_view(view));
        self.redo.push(HistoryStep {
            model: left,
            scene_view,
        });
        self.changed();
        self.follow_accepted(&accepted);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        self.before = None;
        let left = std::mem::replace(&mut self.document.model, next.model);
        let accepted = left.accepted.clone();
        let scene_view = next.scene_view.map(|view| self.swap_scene_view(view));
        self.undo.push(HistoryStep {
            model: left,
            scene_view,
        });
        self.changed();
        self.follow_accepted(&accepted);
        true
    }

    /// Compiles the model's accepted scene again when a whole model has come
    /// back with another one than `left`'s: an undo, a redo, a cancelled
    /// edit. Validation compiles it only when it accepts a draft, so a model
    /// restored with an invalid draft kept the compilation of the scene
    /// accepted since, which painting, hit tests and preparation read in the
    /// invalid draft's place.
    fn follow_accepted(&mut self, left: &TopologyScene) {
        if self.document.model.accepted != *left
            && let Ok(compiled) = self
                .document
                .model
                .accepted
                .compile_structure(self.revision)
        {
            self.compiled_accepted = compiled;
        }
    }

    /// Puts a replaced scene's presentation and readouts in place, and answers
    /// the ones it took the place of.
    fn swap_scene_view(
        &mut self,
        (presentation, readouts): (PresentationSettings, ProbeReadouts),
    ) -> (PresentationSettings, ProbeReadouts) {
        (
            std::mem::replace(&mut self.document.presentation, presentation),
            std::mem::replace(&mut self.document.readouts, readouts),
        )
    }

    /// Whether the next undo swaps in a whole other scene: it steps back over
    /// a New, an opened example or a load rather than an edit.
    pub fn undo_replaces_scene(&self) -> bool {
        self.undo.last().is_some_and(HistoryStep::replaces_scene)
    }

    /// Whether the next redo swaps in a whole other scene.
    pub fn redo_replaces_scene(&self) -> bool {
        self.redo.last().is_some_and(HistoryStep::replaces_scene)
    }

    pub fn history_len(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }

    pub fn editing(&self) -> bool {
        self.before.is_some()
    }

    pub fn replace_validated(&mut self, document: TopologyDocument) -> Result<(), String> {
        *self = Self::from_document(document)?;
        Ok(())
    }

    pub fn replace_validated_with_history(
        &mut self,
        document: TopologyDocument,
    ) -> Result<(), String> {
        let mut loaded = Self::from_document(document)?;
        // The allocators carry on from the outgoing scene's, because Undo can
        // bring it back: started over from the new scene's IDs, they handed
        // out ones the restored scene already used.
        loaded.next_curve = loaded.next_curve.max(self.next_curve);
        loaded.next_span = loaded.next_span.max(self.next_span);
        loaded.next_region = loaded.next_region.max(self.next_region);
        loaded.next_vertex = loaded.next_vertex.max(self.next_vertex);
        loaded.next_material = loaded.next_material.max(self.next_material);
        loaded.next_probe = loaded.next_probe.max(self.next_probe);
        let mut undo = std::mem::take(&mut self.undo);
        if loaded.document == self.document {
            // The same scene again, as a second New, is no step, as an edit
            // that changes nothing is none, and a redo waiting stays. Taken,
            // its Undo brought back what was there and, as a scene
            // replacement, restarted the run besides. Over other settings or
            // readouts it is a step, which brings them back.
            loaded.redo = std::mem::take(&mut self.redo);
        } else {
            undo.push(HistoryStep {
                model: self.document.model.clone(),
                scene_view: Some((self.document.presentation, self.document.readouts.clone())),
            });
            if undo.len() > HISTORY_LIMIT {
                undo.remove(0);
            }
        }
        loaded.undo = undo;
        *self = loaded;
        Ok(())
    }

    pub fn changed(&mut self) {
        // A name leaves with its region, whichever edit took the region.
        let regions = &self.document.model.draft.regions;
        self.document
            .model
            .region_names
            .retain(|id, _| regions.iter().any(|region| region.id == *id));
        self.revision = self.revision.wrapping_add(1);
        self.acceptance = TopologyAcceptance::Pending;
        self.compiled_draft = None;
        self.job = Some(TopologySceneJob::new(
            self.document.model.draft.clone(),
            self.revision,
        ));
    }

    pub fn validate_frame(&mut self, budget: usize) {
        let Some(result) = self.job.as_mut().and_then(|job| job.advance(budget)) else {
            return;
        };
        self.job = None;
        match result {
            Ok(compiled) if compiled.topology.revision == self.revision => {
                self.document.model.accepted = self.document.model.draft.clone();
                self.compiled_accepted = compiled.clone();
                self.compiled_draft = Some(compiled);
                self.acceptance = TopologyAcceptance::Valid;
            }
            Err(issue) => self.acceptance = TopologyAcceptance::Invalid(issue),
            Ok(_) => {}
        }
    }

    fn require_material(&self, material: MaterialId) -> Result<(), String> {
        self.document
            .model
            .draft
            .material(material)
            .map(|_| ())
            .ok_or("Choose an existing material".into())
    }

    fn allocate_curve(&mut self) -> Result<CurveId, String> {
        let id = CurveId(self.next_curve);
        self.next_curve = self
            .next_curve
            .checked_add(1)
            .ok_or("Curve IDs exhausted")?;
        Ok(id)
    }

    fn allocate_spans(
        &mut self,
        count: usize,
        behavior: SpanBehavior,
    ) -> Result<Vec<CurveSpan>, String> {
        (0..count)
            .map(|_| {
                let id = CurveSpanId(self.next_span);
                self.next_span = self.next_span.checked_add(1).ok_or("Span IDs exhausted")?;
                Ok(CurveSpan { id, behavior })
            })
            .collect()
    }

    fn allocate_span_id(&mut self) -> Result<CurveSpanId, String> {
        let id = CurveSpanId(self.next_span);
        self.next_span = self.next_span.checked_add(1).ok_or("Span IDs exhausted")?;
        Ok(id)
    }

    fn allocate_region(&mut self) -> Result<RegionId, String> {
        let id = RegionId(self.next_region);
        self.next_region = self
            .next_region
            .checked_add(1)
            .ok_or("Region IDs exhausted")?;
        Ok(id)
    }

    fn allocate_vertex(&mut self) -> Result<TopologyVertexId, String> {
        let id = TopologyVertexId(self.next_vertex);
        self.next_vertex = self
            .next_vertex
            .checked_add(1)
            .ok_or("Topology vertex IDs exhausted")?;
        Ok(id)
    }
}

fn next_id(ids: impl Iterator<Item = u64>) -> Result<u64, String> {
    ids.max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("Document IDs exhausted".into())
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    /// A replaced document is a scene-replacing history step both ways; an
    /// edit is not.
    #[test]
    fn history_knows_which_steps_replace_the_scene() {
        let mut editor = TopologyEditor::default();
        // Another scene: the same one again is no step at all.
        let mut other = TopologyDocument::default();
        other.model.source.enabled = true;
        editor.replace_validated_with_history(other).unwrap();
        assert!(editor.undo_replaces_scene());
        editor
            .set_domain(DomainRect {
                max_x: 1.4,
                ..DomainRect::UNIT
            })
            .unwrap();
        assert!(!editor.undo_replaces_scene());
        assert!(editor.undo());
        assert!(!editor.redo_replaces_scene());
        assert!(editor.undo_replaces_scene());
        assert!(editor.undo());
        assert!(editor.redo_replaces_scene());
        assert!(editor.redo());
        assert!(editor.undo_replaces_scene());
    }

    /// Found by the runtime sequences once an invalid draft no longer held the
    /// run back: an undo to a model whose draft is invalid brought back its
    /// accepted scene but kept the compilation of the one accepted since,
    /// which painting, hit tests and preparation read in the invalid draft's
    /// place. A redo has to bring the other back as well.
    #[test]
    fn undoing_to_an_invalid_draft_compiles_its_accepted_scene() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.3, 0.0), 0.25),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let start = match &editor
            .document
            .model
            .draft
            .geometry
            .curve(curve)
            .unwrap()
            .spline
        {
            CurveSpline::Closed(spline) => spline.controls()[0],
            CurveSpline::Open(_) => unreachable!(),
        };
        let moved = |editor: &mut TopologyEditor, point: Point2| {
            editor.begin();
            editor.set_control(curve, 0, point).unwrap();
            editor.commit();
            settle(editor);
        };
        // Out of the domain, so invalid, the accepted scene left alone.
        moved(&mut editor, Point2::new(start.x, start.y + 2.0));
        assert!(matches!(editor.acceptance, TopologyAcceptance::Invalid(_)));
        // Back in and a little moved, so accepted.
        moved(&mut editor, Point2::new(start.x + 0.05, start.y));
        assert_eq!(editor.acceptance, TopologyAcceptance::Valid);

        assert!(editor.undo());
        settle(&mut editor);
        assert!(matches!(editor.acceptance, TopologyAcceptance::Invalid(_)));
        assert_eq!(
            editor.compiled_accepted.geometry, editor.document.model.accepted.geometry,
            "the compiled accepted scene is the restored model's"
        );
        assert!(editor.redo());
        settle(&mut editor);
        assert_eq!(
            editor.compiled_accepted.geometry,
            editor.document.model.accepted.geometry
        );
    }

    /// Found by the generated sequences as `[New, New]`: a scene replacing an
    /// identical one took a history step, so the next Undo changed nothing in
    /// the scene and, as a scene replacement, restarted the run. Now it leaves
    /// both stacks as they were, as an edit that changes nothing does; one
    /// that differs is still a step.
    #[test]
    fn replacing_a_scene_with_the_same_one_takes_no_history_step() {
        let mut editor = TopologyEditor::default();
        // New's scene, which runs: the default one has its source off.
        let mut new = TopologyDocument::default();
        new.model.source.enabled = true;
        editor.replace_validated_with_history(new.clone()).unwrap();
        settle(&mut editor);
        assert_eq!(editor.history_len(), (1, 0), "a different scene is a step");

        editor.replace_validated_with_history(new.clone()).unwrap();
        settle(&mut editor);
        assert_eq!(editor.history_len(), (1, 0), "the same scene is not");
        assert!(editor.undo_replaces_scene());

        // A redo waiting survives it too.
        editor
            .set_domain(DomainRect {
                max_x: 1.4,
                ..DomainRect::UNIT
            })
            .unwrap();
        settle(&mut editor);
        assert!(editor.undo());
        settle(&mut editor);
        assert_eq!(editor.history_len(), (1, 1));
        editor.replace_validated_with_history(new).unwrap();
        settle(&mut editor);
        assert_eq!(editor.history_len(), (1, 1));
        assert!(editor.redo());
        assert_eq!(editor.document.model.draft.geometry.domain.max_x, 1.4);
    }

    /// Reported: after New and Undo, a new probe took the ID of one already in
    /// the restored scene, which then failed to save. The allocators started
    /// over from the empty scene's IDs.
    #[test]
    fn undoing_a_new_scene_hands_out_unused_ids() {
        let mut editor = TopologyEditor::default();
        let point = |x| TopologyProbeTarget::Point(Point2::new(x, 0.0));
        editor
            .create_probe("A".into(), [1, 2, 3], point(0.1))
            .unwrap();
        let material = editor.add_material().unwrap();
        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.4, 0.0), 0.2),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        editor
            .replace_validated_with_history(TopologyDocument::default())
            .unwrap();
        settle(&mut editor);
        assert!(editor.undo());
        settle(&mut editor);

        let model = &editor.document.model;
        let unused = |next: u64, ids: Vec<u64>| ids.iter().all(|id| *id < next);
        let curves = || model.draft.geometry.curves.iter();
        assert!(unused(
            editor.next_curve,
            curves().map(|curve| curve.id.0).collect()
        ));
        assert!(unused(
            editor.next_span,
            curves()
                .flat_map(|curve| curve.spans.iter().map(|span| span.id.0))
                .collect()
        ));
        assert!(unused(
            editor.next_region,
            model
                .draft
                .regions
                .iter()
                .map(|region| region.id.0)
                .collect()
        ));
        assert!(unused(
            editor.next_vertex,
            model
                .draft
                .geometry
                .vertices
                .iter()
                .map(|vertex| vertex.id.0)
                .collect()
        ));
        assert!(unused(
            editor.next_material,
            model
                .draft
                .materials
                .iter()
                .map(|material| material.id.0)
                .collect()
        ));
        assert!(unused(
            editor.next_probe,
            model.probes.iter().map(|probe| probe.id.0).collect()
        ));

        editor
            .create_probe("B".into(), [1, 2, 3], point(0.3))
            .unwrap();
        let material = editor.add_material().unwrap();
        editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.4, 0.0), 0.2),
                ClosedCurvePurpose::Subdomain { material },
            )
            .unwrap();
        settle(&mut editor);
        assert_eq!(
            editor.document.model.draft.regions.len(),
            3,
            "the background and two subdomains"
        );
        crate::topology_persistence::save(&editor.document).unwrap();
    }

    #[test]
    fn loaded_document_clears_history_and_reseeds_stable_ids() {
        let mut original = TopologyEditor::default();
        let first_curve = original
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(-0.35, 0.0), 0.15),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut original);
        original
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(-0.6, -1.0), Point2::new(-0.45, -0.65)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(outer(OuterSide::Bottom, 0.2)),
                None,
            )
            .unwrap();
        settle(&mut original);
        assert_eq!(original.history_len(), (2, 0));

        let old_curve_ids = original
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .map(|curve| curve.id)
            .collect::<BTreeSet<_>>();
        let old_span_ids = original
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .flat_map(|curve| curve.spans.iter().map(|span| span.id))
            .collect::<BTreeSet<_>>();
        let old_vertex_ids = original
            .document
            .model
            .draft
            .geometry
            .vertices
            .iter()
            .map(|vertex| vertex.id)
            .collect::<BTreeSet<_>>();
        let old_region_ids = original
            .document
            .model
            .draft
            .regions
            .iter()
            .map(|region| region.id)
            .collect::<BTreeSet<_>>();

        let mut loaded = TopologyEditor::from_document(original.document.clone()).unwrap();
        settle(&mut loaded);
        assert_eq!(loaded.history_len(), (0, 0));
        assert_eq!(loaded.acceptance, TopologyAcceptance::Valid);

        let second_curve = loaded
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::new(0.35, 0.0), 0.15),
                ClosedCurvePurpose::Subdomain {
                    material: DEFAULT_MATERIAL,
                },
            )
            .unwrap();
        settle(&mut loaded);
        assert_ne!(second_curve, first_curve);
        assert!(!old_curve_ids.contains(&second_curve));
        let second = loaded
            .document
            .model
            .draft
            .geometry
            .curves
            .iter()
            .find(|curve| curve.id == second_curve)
            .unwrap();
        assert!(
            second
                .spans
                .iter()
                .all(|span| !old_span_ids.contains(&span.id))
        );
        assert!(
            loaded
                .document
                .model
                .draft
                .regions
                .iter()
                .any(|region| !old_region_ids.contains(&region.id))
        );

        loaded
            .create_open_curve(
                OpenCubicSpline::polyline(vec![Point2::new(0.6, -1.0), Point2::new(0.45, -0.65)])
                    .unwrap(),
                OpenCurvePurpose::BoundaryBaffle,
                Some(outer(OuterSide::Bottom, 0.8)),
                None,
            )
            .unwrap();
        settle(&mut loaded);
        assert!(
            loaded
                .document
                .model
                .draft
                .geometry
                .vertices
                .iter()
                .any(|vertex| !old_vertex_ids.contains(&vertex.id))
        );
        assert_eq!(loaded.history_len(), (2, 0));
    }

    #[test]
    fn loaded_material_and_probe_ids_are_reseeded_and_document_edits_are_atomic() {
        let document = crate::topology_examples::catalog()
            .iter()
            .find(|example| example.name == "GRIN collimator")
            .unwrap()
            .document
            .clone();
        let maximum_material = document
            .model
            .draft
            .materials
            .iter()
            .map(|material| material.id.0)
            .max()
            .unwrap();
        let maximum_probe = document
            .model
            .probes
            .iter()
            .map(|probe| probe.id.0)
            .max()
            .unwrap();
        let mut editor = TopologyEditor::from_document(document).unwrap();
        settle(&mut editor);

        let material = editor.add_material().unwrap();
        settle(&mut editor);
        assert!(material.0 > maximum_material);
        let probe = editor
            .create_probe(
                "new receiver".into(),
                [91, 220, 194],
                TopologyProbeTarget::Point(Point2::new(0.8, 0.0)),
            )
            .unwrap();
        settle(&mut editor);
        assert!(probe.0 > maximum_probe);
        assert_eq!(editor.history_len(), (2, 0));

        let mut source = editor.document.model.source;
        source.enabled = false;
        editor.set_point_source(source).unwrap();
        settle(&mut editor);
        assert_eq!(editor.history_len(), (3, 0));
        assert!(editor.undo());
        settle(&mut editor);
        assert_ne!(editor.document.model.source, source);
        assert!(editor.redo());
        settle(&mut editor);
        assert_eq!(editor.document.model.source, source);
    }

    #[test]
    fn invalid_drag_preserves_accepted_scene_and_cancels_exactly() {
        let mut editor = TopologyEditor::default();
        let curve = editor
            .create_closed_curve(
                PeriodicCubicSpline::rounded(Point2::default(), 0.2),
                ClosedCurvePurpose::Hole,
            )
            .unwrap();
        settle(&mut editor);
        let accepted = editor.document.model.accepted.clone();
        editor.begin();
        editor.set_control(curve, 0, Point2::new(4.0, 0.0)).unwrap();
        settle(&mut editor);
        assert!(matches!(editor.acceptance, TopologyAcceptance::Invalid(_)));
        assert_eq!(editor.document.model.accepted, accepted);
        editor.cancel();
        settle(&mut editor);
        assert_eq!(editor.document.model.draft, accepted);
        assert_eq!(editor.history_len(), (1, 0));
    }
}
