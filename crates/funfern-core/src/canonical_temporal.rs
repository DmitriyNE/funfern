//! f64 reference for time-driven and field-dependent media.
//!
//! The fixed linear [`CanonicalWaveOperator`] stays the base. This wrapper
//! compiles exact material-frame law samples beside it and evaluates them at
//! synchronized stage times. Time-driven, field-linear generations run on the
//! device from this contract (Stage 7). Field-dependent ones (Kerr and
//! saturable, Stage 8) need each stage to invert the assembled nodal map and
//! the radial quadrature map with a bracketed solve; this reference defines
//! it, and the device has run the same solve in f32 since Stage 9.

use std::collections::BTreeSet;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::canonical_wave::{
    CanonicalIntegrator, CanonicalWallStep, FilterSampleBound, FourthOrderForm,
    apply_outgoing_generator, fourth_order_source, grid_filter_reach_paced, trace_state,
    trapezoid_trace_implicit_half, trapezoid_wall_dissipation,
};
use crate::pace::{Pace, Stepped, finish};
use crate::{
    CanonicalAreaContribution, CanonicalAreaSample, CanonicalForcing, CanonicalIndicatorSnapshot,
    CanonicalIndicatorSupplement, CanonicalPointSample, CanonicalPointStencil,
    CanonicalWaveOperator, CoefficientLaw, CoefficientLawValues, ComplementaryRecovery,
    ConstitutiveInverseError, ConstitutiveSite, ConstitutiveTerm, DampingLaw, DampingLawValues,
    ElectromagneticPolarization, FieldLawValues, LossChannel, Material, MaterialCoordinates,
    MaterialError, MaterialId, MaterialSwitchRuntime, OwnedTopologyWaveModel, PhysicsModel, Point2,
    QuadraticAreaElement, QuadraticAreaStencil, QuadraticPointStencil, QuadraticWaveOperator,
    RateLaw, RateLawValues, RestoringLaw, RestoringLawValues, SymmetricTensor2, TimeDriveRuntime,
    TimeDriveValues, TopologyWaveModel, TriMesh, WaveError, canonical_area_contribution,
    complementary_interpolation_weights,
};

mod reading;
pub use reading::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalMaterialDrive {
    MassCoefficient,
    StiffnessCoefficient,
    ElectricLoss,
    MagneticLoss,
}

impl CanonicalMaterialDrive {
    /// Independently driven rows per material: the two constitutive
    /// coefficients and the two named loss channels.
    pub const COUNT: usize = 4;

    const fn index(self) -> usize {
        match self {
            Self::MassCoefficient => 0,
            Self::StiffnessCoefficient => 1,
            Self::ElectricLoss => 2,
            Self::MagneticLoss => 3,
        }
    }
}

/// Runtime state whose stable owner is an authored material ID, never an
/// editor array position or a mesh-local region number.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalMaterialRuntimeRecord {
    material: MaterialId,
    material_name: String,
    drives: [TimeDriveRuntime; CanonicalMaterialDrive::COUNT],
    switch: MaterialSwitchRuntime,
}

impl CanonicalMaterialRuntimeRecord {
    fn authored(material: &Material) -> Result<Self, MaterialError> {
        let none = TimeDriveValues::None;
        let values = [
            material.mass_law.drive.evaluate(&material.parameters)?,
            material
                .stiffness_law
                .drive
                .evaluate(&material.parameters)?,
            material.electric_loss.as_ref().map_or(Ok(none), |loss| {
                loss.law.drive.evaluate(&material.parameters)
            })?,
            material.magnetic_loss.as_ref().map_or(Ok(none), |loss| {
                loss.law.drive.evaluate(&material.parameters)
            })?,
        ];
        let drives = values.map(TimeDriveRuntime::authored);
        let [mass, stiffness, electric_loss, magnetic_loss] = drives;
        Ok(Self {
            material: material.id,
            material_name: material.name.clone(),
            drives: [mass?, stiffness?, electric_loss?, magnetic_loss?],
            switch: MaterialSwitchRuntime::default(),
        })
    }

    pub fn material(&self) -> MaterialId {
        self.material
    }

    pub fn material_name(&self) -> &str {
        &self.material_name
    }

    pub fn switch(&self) -> MaterialSwitchRuntime {
        self.switch
    }

    pub fn drive(&self, drive: CanonicalMaterialDrive) -> TimeDriveRuntime {
        self.drives[drive.index()]
    }
}

/// CPU representation of the material-runtime table that later occupies the
/// reserved accepted/candidate GPU runtime slot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanonicalMaterialRuntimeState {
    records: Vec<CanonicalMaterialRuntimeRecord>,
}

impl CanonicalMaterialRuntimeState {
    pub(crate) fn authored(
        materials: impl IntoIterator<Item = Material>,
    ) -> Result<Self, WaveError> {
        let mut records = materials
            .into_iter()
            .map(|material| {
                CanonicalMaterialRuntimeRecord::authored(&material).map_err(|error| {
                    WaveError::MaterialEvaluation {
                        material: material.name,
                        coefficient: "time drive",
                        point: Point2::default(),
                        reason: error.to_string(),
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        records.sort_by_key(|record| record.material);
        if records
            .windows(2)
            .any(|pair| pair[0].material == pair[1].material)
        {
            return Err(WaveError::Unsupported(
                "one material holds two runtime records",
            ));
        }
        Ok(Self { records })
    }

    pub fn records(&self) -> &[CanonicalMaterialRuntimeRecord] {
        &self.records
    }

    /// Adopts one material's accepted anchors and Switch trajectory as read
    /// back from the solver.
    ///
    /// The material set, its IDs and its names stay as the operator compiled
    /// them; only the runtime values move. They have to come from the solver
    /// rather than be recomputed here, because a Switch is stamped at its
    /// actual GPU commit boundary and a frequency edit re-anchors a carrier
    /// at one, neither of which the host can reconstruct from the clock.
    pub fn adopt(
        &mut self,
        material: MaterialId,
        drives: [TimeDriveRuntime; CanonicalMaterialDrive::COUNT],
        switch: MaterialSwitchRuntime,
    ) -> Result<(), WaveError> {
        let record = self.record_mut(material)?;
        record.drives = drives;
        record.switch = switch;
        Ok(())
    }

    pub fn begin_switch(
        &mut self,
        material: MaterialId,
        switched: bool,
        commit_time: f64,
        duration: f64,
    ) -> Result<(), WaveError> {
        let record = self.record_mut(material)?;
        record.switch = record
            .switch
            .begin(switched, commit_time, duration)
            .map_err(|_| WaveError::InvalidState)?;
        Ok(())
    }

    /// Reanchors a frequency edit. Explicit phase edits instead replace this
    /// lane with `TimeDriveRuntime::authored(new_drive)`.
    pub fn preserve_carrier(
        &mut self,
        material: MaterialId,
        drive: CanonicalMaterialDrive,
        old_drive: TimeDriveValues,
        commit_time: f64,
    ) -> Result<(), WaveError> {
        let record = self.record_mut(material)?;
        record.drives[drive.index()] = TimeDriveRuntime::preserving_carrier_from(
            old_drive,
            record.drives[drive.index()],
            commit_time,
        )
        .map_err(|_| WaveError::InvalidState)?;
        Ok(())
    }

    pub fn reset_phase(
        &mut self,
        material: MaterialId,
        drive: CanonicalMaterialDrive,
        new_drive: TimeDriveValues,
    ) -> Result<(), WaveError> {
        let record = self.record_mut(material)?;
        record.drives[drive.index()] =
            TimeDriveRuntime::authored(new_drive).map_err(|_| WaveError::InvalidState)?;
        Ok(())
    }

    /// The runtime `target` runs on with after a handoff at `time` from this
    /// one, `source`'s, by the rule [`CanonicalRuntimeLayout::carries_to`]
    /// states: a record's Switch from its material's record, a lane's carrier
    /// from the lane holding its drive, re-anchored at `time` with the phase
    /// it had reached, so a frequency edit keeps its phase as the device's
    /// does; anything else as `target` authored it.
    pub fn carried_onto(
        &self,
        source: &CanonicalTemporalWaveOperator,
        target: &CanonicalTemporalWaveOperator,
        time: f64,
    ) -> Result<Self, WaveError> {
        let source_layout = CanonicalRuntimeLayout::of(Some(source))?;
        if source_layout.records().len() != self.records.len()
            || source_layout
                .records()
                .iter()
                .zip(&self.records)
                .any(|(layout, record)| layout.material != record.material)
        {
            return Err(WaveError::InvalidState);
        }
        let mut drives = vec![[None; CanonicalMaterialDrive::COUNT]; self.records.len()];
        for sample in source
            .primary_coefficient_samples()
            .chain(source.complementary_coefficient_samples())
        {
            let record = self.record_index(sample.material)?;
            drives[record][sample.drive.index()] = Some(sample.law.drive);
        }
        for sample in source
            .primary_loss_samples()
            .chain(source.complementary_loss_samples())
        {
            let Some(lane) = sample.drive else {
                continue;
            };
            let record = self.record_index(sample.material)?;
            drives[record][lane.index()] = Some(sample.law.drive);
        }
        let mut carried = target.initial_runtime();
        for (record, carry) in carried
            .records
            .iter_mut()
            .zip(source_layout.carries_to(&CanonicalRuntimeLayout::of(Some(target))?))
        {
            let Some(from) = carry.source else {
                continue;
            };
            let old = &self.records[from];
            record.switch = old.switch;
            for (lane, source_lane) in carry.lanes.into_iter().enumerate() {
                let Some(source_lane) = source_lane else {
                    continue;
                };
                let drive = drives[from][source_lane].ok_or(WaveError::InvalidState)?;
                record.drives[lane] =
                    TimeDriveRuntime::preserving_carrier_from(drive, old.drives[source_lane], time)
                        .map_err(|_| WaveError::InvalidState)?;
            }
        }
        Ok(carried)
    }

    fn record_index(&self, material: MaterialId) -> Result<usize, WaveError> {
        self.records
            .binary_search_by_key(&material, |record| record.material)
            .map_err(|_| WaveError::InvalidState)
    }

    /// The instantaneous factor one authored coefficient law reaches under
    /// this runtime.
    ///
    /// The operator's own samples carry their law already compiled, so they go
    /// through the internal path. This is for a consumer that samples
    /// materials at its own points instead of the operator's - the scalar
    /// estimator does, at element vertices, interior quadrature and edge
    /// quadrature - and so holds the law rather than a compiled sample.
    pub fn coefficient_law_factor(
        &self,
        material: MaterialId,
        drive: CanonicalMaterialDrive,
        law: CoefficientLawValues,
        coordinates: MaterialCoordinates,
        time: f64,
    ) -> Result<f64, MaterialError> {
        let record = self
            .records
            .binary_search_by_key(&material, |record| record.material)
            .map(|index| &self.records[index])
            .map_err(|_| MaterialError::InvalidValue)?;
        law.temporal_factor(time, coordinates, record.drive(drive), record.switch)
    }

    fn record(&self, material: MaterialId) -> Result<&CanonicalMaterialRuntimeRecord, WaveError> {
        self.records
            .binary_search_by_key(&material, |record| record.material)
            .ok()
            .map(|index| &self.records[index])
            .ok_or(WaveError::InvalidState)
    }

    fn record_mut(
        &mut self,
        material: MaterialId,
    ) -> Result<&mut CanonicalMaterialRuntimeRecord, WaveError> {
        self.records
            .binary_search_by_key(&material, |record| record.material)
            .ok()
            .map(|index| &mut self.records[index])
            .ok_or(WaveError::InvalidState)
    }
}

/// A drive's kind, as a handoff tells drives apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalDriveKind {
    None,
    ParametricPump,
    TimeCrystal,
    TravellingModulation,
}

/// What a handoff knows a drive by: its kind and its authored phase. A
/// frequency edit keeps both, and the carrier runs on from where it had got
/// to; a phase edit, or another kind of drive, starts from its own anchors.
/// The phase is held as the device packs it, in `f32`, so that the device,
/// which reads a candidate's drives back from its packed plan, and the host
/// match the same drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalDriveSignature {
    kind: CanonicalDriveKind,
    phase_bits: u32,
}

impl CanonicalDriveSignature {
    pub fn new(kind: CanonicalDriveKind, phase_radians: f32) -> Result<Self, WaveError> {
        phase_radians
            .is_finite()
            .then_some(Self {
                kind,
                phase_bits: phase_radians.to_bits(),
            })
            .ok_or(WaveError::InvalidState)
    }

    pub fn of(drive: TimeDriveValues) -> Result<Self, WaveError> {
        let kind = match drive {
            TimeDriveValues::None => CanonicalDriveKind::None,
            TimeDriveValues::ParametricPump { .. } => CanonicalDriveKind::ParametricPump,
            TimeDriveValues::TimeCrystal { .. } => CanonicalDriveKind::TimeCrystal,
            TimeDriveValues::TravellingModulation { .. } => {
                CanonicalDriveKind::TravellingModulation
            }
        };
        let phase = drive.authored_phase_radians();
        if !phase.is_finite() || phase.abs() > f64::from(f32::MAX) {
            return Err(WaveError::Unsupported(
                "a drive's authored phase does not fit the device's precision",
            ));
        }
        Self::new(kind, phase as f32)
    }

    pub fn kind(self) -> CanonicalDriveKind {
        self.kind
    }

    pub fn phase_radians(self) -> f32 {
        f32::from_bits(self.phase_bits)
    }
}

/// One material runtime record as a handoff matches it: its material and the
/// drive each of its lanes carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalRuntimeRecordLayout {
    pub material: MaterialId,
    pub drives: [Option<CanonicalDriveSignature>; CanonicalMaterialDrive::COUNT],
}

/// A generation's material runtime as a handoff matches it, in its records'
/// order; a fixed generation holds none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CanonicalRuntimeLayout {
    records: Vec<CanonicalRuntimeRecordLayout>,
}

/// How a handoff carries one target record: from the source record of the
/// same material, if the source has one, and per lane the source lane that
/// holds the same drive, whose carrier the lane keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanonicalRuntimeCarry {
    pub source: Option<usize>,
    pub lanes: [Option<usize>; CanonicalMaterialDrive::COUNT],
}

impl CanonicalRuntimeLayout {
    /// The layout of a generation, driven when `temporal` is present.
    pub fn of(temporal: Option<&CanonicalTemporalWaveOperator>) -> Result<Self, WaveError> {
        crate::pace::finish(Self::of_paced(temporal, &crate::pace::Pace::default()))
    }

    /// [`Self::of`], stopping between units of its work: it reads every
    /// coefficient and loss sample, about 1.4 million at 87,000 nodes.
    pub async fn of_paced(
        temporal: Option<&CanonicalTemporalWaveOperator>,
        pace: &crate::pace::Pace,
    ) -> Result<Self, WaveError> {
        let Some(temporal) = temporal else {
            return Ok(Self::default());
        };
        let mut layout = Self::with_materials(
            temporal
                .initial_runtime()
                .records()
                .iter()
                .map(CanonicalMaterialRuntimeRecord::material),
        );
        for sample in temporal
            .primary_coefficient_samples()
            .chain(temporal.complementary_coefficient_samples())
        {
            let record = layout
                .records
                .iter()
                .position(|record| record.material == sample.material)
                .ok_or(WaveError::Unsupported(
                    "a temporal coefficient has no material runtime record",
                ))?;
            layout.set_drive(
                record,
                sample.drive.index(),
                CanonicalDriveSignature::of(sample.law.drive)?,
            )?;
            pace.tick(4).await;
        }
        // A loss channel's drive lives on a loss lane, and a handoff carries
        // its carrier as it does a coefficient's; named by the coefficient
        // samples alone, a frequency edit on an electric-loss pump restarted
        // its carrier while a coefficient pump's ran on (NUM-13 of the
        // 2026-10-20 review). An undriven channel has no carrier to carry and
        // packs as a site no channel reaches does, so neither names a lane.
        for sample in temporal
            .primary_loss_samples()
            .chain(temporal.complementary_loss_samples())
        {
            pace.tick(4).await;
            let Some(lane) = sample.drive else {
                continue;
            };
            if sample.law.drive == TimeDriveValues::None {
                continue;
            }
            let record = layout
                .records
                .iter()
                .position(|record| record.material == sample.material)
                .ok_or(WaveError::Unsupported(
                    "a temporal loss has no material runtime record",
                ))?;
            layout.set_drive(
                record,
                lane.index(),
                CanonicalDriveSignature::of(sample.law.drive)?,
            )?;
        }
        Ok(layout)
    }

    /// Records for `materials` with no drive yet, which [`Self::set_drive`]
    /// fills: how a layout read from somewhere other than an operator is
    /// built.
    pub fn with_materials(materials: impl IntoIterator<Item = MaterialId>) -> Self {
        Self {
            records: materials
                .into_iter()
                .map(|material| CanonicalRuntimeRecordLayout {
                    material,
                    drives: [None; CanonicalMaterialDrive::COUNT],
                })
                .collect(),
        }
    }

    /// Names the drive on `record`'s `lane`. Every coefficient on a lane
    /// names it, so a lane named twice must be named alike.
    pub fn set_drive(
        &mut self,
        record: usize,
        lane: usize,
        signature: CanonicalDriveSignature,
    ) -> Result<(), WaveError> {
        let slot = self
            .records
            .get_mut(record)
            .and_then(|record| record.drives.get_mut(lane))
            .ok_or(WaveError::Unsupported(
                "a temporal coefficient names an invalid runtime drive",
            ))?;
        if slot.is_some_and(|existing| existing != signature) {
            return Err(WaveError::Unsupported(
                "one material runtime lane has inconsistent drive metadata",
            ));
        }
        *slot = Some(signature);
        Ok(())
    }

    pub fn records(&self) -> &[CanonicalRuntimeRecordLayout] {
        &self.records
    }

    /// The handoff's rule, on the device and the host alike: each of
    /// `target`'s records carries on from this layout's record of the same
    /// material, its Switch and, lane by lane, the carrier of the lane that
    /// holds the same drive. A carrier follows its own drive, not the lane it
    /// used to sit in: a physics skin change moves one, the mass and stiffness
    /// rows swapping when `k` and `ε` exchange places, so the lane a pump
    /// occupies changes while the pump does not. A signature leaves the
    /// frequency out, so that a frequency edit keeps its carrier, and two
    /// lanes can share one while running at different frequencies: a lane
    /// whose own index holds its signature in the source reads its own,
    /// and only a lane whose drive moved searches for it. Taking the first
    /// match for every lane gave a stiffness row pumped at 1.5 Hz the mass
    /// row's 1 Hz carrier at each handoff (NUM-1 of the 2026-10-20 review).
    /// Two such lanes that swap rows are still told apart by nothing. A
    /// record or lane with nothing to carry starts from the target's own
    /// authored anchors, as a drive just switched on should.
    pub fn carries_to(&self, target: &Self) -> Vec<CanonicalRuntimeCarry> {
        target
            .records
            .iter()
            .map(|record| {
                let Some(source) = self
                    .records
                    .iter()
                    .position(|candidate| candidate.material == record.material)
                else {
                    return CanonicalRuntimeCarry::default();
                };
                let drives = &self.records[source].drives;
                CanonicalRuntimeCarry {
                    source: Some(source),
                    lanes: std::array::from_fn(|lane| {
                        let signature = record.drives[lane]?;
                        if drives[lane] == Some(signature) {
                            return Some(lane);
                        }
                        drives.iter().position(|drive| *drive == Some(signature))
                    }),
                }
            })
            .collect()
    }
}

/// Probe and area consumers interpolate linear maps. On a field-dependent
/// medium they would read the wrong field without a word, so they refuse
/// until they are ported onto the solver-site inverses.
const CONSUMER_FIELD_LAWS: &str =
    "probes and area readouts are not yet ported to field-dependent media";

#[derive(Clone, Copy, Debug, PartialEq)]
struct TemporalCoefficientSample {
    material: MaterialId,
    point: Point2,
    coordinates: MaterialCoordinates,
    drive: CanonicalMaterialDrive,
    law: CoefficientLawValues,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TemporalLossSample {
    material: MaterialId,
    point: Point2,
    coordinates: MaterialCoordinates,
    drive: Option<CanonicalMaterialDrive>,
    base_rate: f64,
    law: DampingLawValues,
}

impl TemporalLossSample {
    fn zero(material: MaterialId, point: Point2, coordinates: MaterialCoordinates) -> Self {
        Self {
            material,
            point,
            coordinates,
            drive: None,
            base_rate: 0.0,
            law: DampingLawValues {
                rate: RateLawValues::Constant,
                drive: TimeDriveValues::None,
                gate: None,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TemporalPrimarySample {
    coefficient: TemporalCoefficientSample,
    loss: TemporalLossSample,
    /// The restoring law on the integrated field at this contribution's
    /// point. Gate O: it acts on `r = ∫u dt` with the authored mass.
    restoring: RestoringLawValues,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TemporalComplementarySample {
    coefficient: TemporalCoefficientSample,
    loss: TemporalLossSample,
}

/// A sample that knows where it sits, so a table can store its law record once
/// and its place at each site.
trait TemporalSited: Copy + PartialEq {
    fn material(&self) -> MaterialId;
    fn point(&self) -> Point2;
    fn coordinates(&self) -> MaterialCoordinates;
    /// The same record at another site.
    fn placed(self, point: Point2, coordinates: MaterialCoordinates) -> Self;
}

impl TemporalSited for TemporalPrimarySample {
    fn material(&self) -> MaterialId {
        self.coefficient.material
    }

    fn point(&self) -> Point2 {
        self.coefficient.point
    }

    fn coordinates(&self) -> MaterialCoordinates {
        self.coefficient.coordinates
    }

    fn placed(mut self, point: Point2, coordinates: MaterialCoordinates) -> Self {
        self.coefficient.point = point;
        self.coefficient.coordinates = coordinates;
        self.loss.point = point;
        self.loss.coordinates = coordinates;
        self
    }
}

impl TemporalSited for TemporalComplementarySample {
    fn material(&self) -> MaterialId {
        self.coefficient.material
    }

    fn point(&self) -> Point2 {
        self.coefficient.point
    }

    fn coordinates(&self) -> MaterialCoordinates {
        self.coefficient.coordinates
    }

    fn placed(mut self, point: Point2, coordinates: MaterialCoordinates) -> Self {
        self.coefficient.point = point;
        self.coefficient.coordinates = coordinates;
        self.loss.point = point;
        self.loss.coordinates = coordinates;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TemporalSite {
    point: Point2,
    coordinates: MaterialCoordinates,
    record: u32,
}

/// One law sample per compiled site, held as each site's place and an index
/// into the distinct law records.
///
/// A record is the whole law - coefficient, drive, loss and restoring law, some
/// 400 bytes - and a generation samples it at every primary contribution and
/// every quadrature point, 590k sites at 130k DOFs. A material whose laws read
/// no coordinate evaluates to the same record everywhere, so its sites share
/// one. Sharing is decided on equal values alone: a site reuses the record its
/// material used last only when that record, placed at the site, is the sample
/// the site evaluated. A spatial law therefore keeps a record per site and
/// nothing it holds is approximated.
#[derive(Clone, Debug, PartialEq)]
struct TemporalSites<S> {
    records: Vec<S>,
    sites: Vec<TemporalSite>,
}

impl<S: TemporalSited> TemporalSites<S> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            records: Vec::new(),
            sites: Vec::with_capacity(capacity),
        }
    }

    /// Adds the next site. `last` holds each material's latest record.
    fn push(&mut self, sample: S, last: &mut BTreeMap<MaterialId, u32>) -> Result<(), WaveError> {
        let (point, coordinates) = (sample.point(), sample.coordinates());
        debug_assert!(sample.placed(point, coordinates) == sample);
        let reused = last
            .get(&sample.material())
            .copied()
            .filter(|record| self.records[*record as usize].placed(point, coordinates) == sample);
        let record = match reused {
            Some(record) => record,
            None => {
                let record = u32::try_from(self.records.len())
                    .map_err(|_| WaveError::InvalidMesh("too many temporal law records"))?;
                self.records.push(sample);
                last.insert(sample.material(), record);
                record
            }
        };
        self.sites.push(TemporalSite {
            point,
            coordinates,
            record,
        });
        Ok(())
    }

    fn len(&self) -> usize {
        self.sites.len()
    }

    fn place(&self, site: &TemporalSite) -> S {
        self.records[site.record as usize].placed(site.point, site.coordinates)
    }

    /// The sample at one site; out of range panics, as indexing does.
    fn at(&self, index: usize) -> S {
        self.place(&self.sites[index])
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = S> + '_ {
        self.sites.iter().map(|site| self.place(site))
    }

    /// The samples at `count` consecutive sites from `start`, if all exist.
    fn window(&self, start: usize, count: usize) -> Option<Vec<S>> {
        let sites = self.sites.get(start..start.checked_add(count)?)?;
        Some(sites.iter().map(|site| self.place(site)).collect())
    }
}

/// GPU-facing, field-linear coefficient metadata at one compiled physical
/// sample. Runtime phase/Switch ownership remains material-wide and is exposed
/// separately through [`CanonicalMaterialRuntimeState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalTemporalCoefficientSample {
    pub material: MaterialId,
    pub coordinates: MaterialCoordinates,
    pub drive: CanonicalMaterialDrive,
    pub law: CoefficientLawValues,
}

impl CanonicalTemporalCoefficientSample {
    pub fn factor_at(
        self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        if !time.is_finite() {
            return Err(WaveError::InvalidState);
        }
        let record = runtime.record(self.material)?;
        self.law
            .temporal_factor(
                time,
                self.coordinates,
                record.drive(self.drive),
                record.switch(),
            )
            .map_err(|_| WaveError::InvalidState)
    }
}

/// Synchronized endpoint reconstruction for a point consumer in a driven
/// field-linear material. Nodal primary masses use the complete assembled map
/// (including junction contributions), while the local energy and
/// complementary observable use the owning element's law at the actual probe
/// point rather than borrowing one quadrature sample.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalTemporalPointStencil {
    fixed: CanonicalPointStencil,
    primary: CanonicalTemporalCoefficientSample,
    /// The law at each sample the field is recovered from, in the fixed
    /// stencil's order, where the constitutive inverse is applied before the
    /// physical fields are combined.
    sample_coefficients: Vec<CanonicalTemporalCoefficientSample>,
    /// The same law at the probe point, for the pointwise energy density.
    complementary: CanonicalTemporalCoefficientSample,
}

impl CanonicalTemporalPointStencil {
    /// A point probe's stencil, its field recovered from the samples around
    /// it over media that tell the laws apart.
    pub fn from_quadratic(
        stencil: QuadraticPointStencil,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Result<Self, WaveError> {
        Self::recovered_by(stencil, operator, true)
    }

    /// A line probe's or the vector overlay's, from the element's own six
    /// samples ([`CanonicalPointStencil::from_quadratic_own`]).
    pub fn from_quadratic_own(
        stencil: QuadraticPointStencil,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Result<Self, WaveError> {
        Self::recovered_by(stencil, operator, false)
    }

    fn recovered_by(
        stencil: QuadraticPointStencil,
        operator: &CanonicalTemporalWaveOperator,
        recovered: bool,
    ) -> Result<Self, WaveError> {
        let fixed = CanonicalPointStencil::recovered_by(
            stencil,
            operator.base(),
            recovered.then_some(&operator.recovery),
        )?;
        let element = stencil.element as usize;
        let start = element
            .checked_mul(6)
            .ok_or(WaveError::InvalidMesh("invalid complementary sample range"))?;
        let samples = operator
            .complementary
            .window(start, 6)
            .ok_or(WaveError::InvalidMesh(
                "the point stencil has no temporal complementary samples",
            ))?;
        let material = samples[0].coefficient.material;
        if samples
            .iter()
            .any(|sample| sample.coefficient.material != material)
        {
            return Err(WaveError::InvalidMesh(
                "one element has several temporal materials",
            ));
        }
        let x = fixed
            .complementary_weights
            .iter()
            .zip(&samples)
            .map(|(weight, sample)| weight * sample.coefficient.coordinates.x)
            .sum::<f64>();
        let y = fixed
            .complementary_weights
            .iter()
            .zip(&samples)
            .map(|(weight, sample)| weight * sample.coefficient.coordinates.y)
            .sum::<f64>();
        let coordinates = MaterialCoordinates {
            x,
            y,
            r: x.hypot(y),
            theta: y.atan2(x),
        };
        let sample_coefficients = fixed
            .recovery
            .iter()
            .map(|entry| {
                let sample = entry.sample as usize;
                if sample < operator.complementary.len() {
                    Ok(operator.complementary.at(sample).coefficient.into())
                } else {
                    Err(WaveError::InvalidMesh(
                        "a recovered sample has no temporal complementary sample",
                    ))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut complementary: CanonicalTemporalCoefficientSample = samples[0].coefficient.into();
        complementary.coordinates = coordinates;
        // The contributions are pushed seven to an element in element order,
        // the layout the GPU's table index relies on too, so the element's
        // own sit at `element × 7`. Scanning every contribution per stencil
        // cost 10 µs a point: 50 to 80 ms for a streamline lattice on a Kerr
        // scene, at every zoom step. The scan remains the fallback for any
        // layout that does not hold the block.
        let contributions = operator.base.primary_contributions();
        let owns = |contribution: &crate::LinearPrimaryContribution,
                    sample: &TemporalPrimarySample| {
            contribution.element as usize == element && sample.coefficient.material == material
        };
        let block = element
            .checked_mul(7)
            .and_then(|first| {
                contributions
                    .get(first..first + 7)
                    .zip(operator.primary.window(first, 7))
            })
            .and_then(|(contributions, samples)| {
                contributions
                    .iter()
                    .zip(samples)
                    .find(|(contribution, sample)| owns(contribution, sample))
                    .map(|(_, sample)| sample.coefficient)
            });
        let coefficient = match block {
            Some(coefficient) => coefficient,
            None => contributions
                .iter()
                .zip(operator.primary.iter())
                .find(|(contribution, sample)| owns(contribution, sample))
                .map(|(_, sample)| sample.coefficient)
                .ok_or(WaveError::InvalidMesh(
                    "the point stencil has no temporal primary samples",
                ))?,
        };
        let mut primary: CanonicalTemporalCoefficientSample = coefficient.into();
        primary.coordinates = coordinates;
        Ok(Self {
            fixed,
            primary,
            sample_coefficients,
            complementary,
        })
    }

    pub fn fixed(&self) -> &CanonicalPointStencil {
        &self.fixed
    }

    pub fn element(&self) -> u32 {
        self.fixed.complementary_samples[0] / 6
    }

    pub fn primary_coefficient(&self) -> CanonicalTemporalCoefficientSample {
        self.primary
    }

    pub fn complementary_coefficient(&self) -> CanonicalTemporalCoefficientSample {
        self.complementary
    }

    pub fn sample_coefficients(&self) -> &[CanonicalTemporalCoefficientSample] {
        &self.sample_coefficients
    }

    /// The physical complementary field at the probe point. Each sample is
    /// divided by its own instantaneous factor before the fields are
    /// combined, so a travelling modulation is resolved at the samples rather
    /// than smeared through one factor at the probe.
    pub fn complementary_field(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Point2, WaveError> {
        // Without the operator a field law has no inverse to apply; the
        // nonlinear field is read through [`Self::sample`].
        if self
            .sample_coefficients
            .iter()
            .any(|sample| sample.law.field != FieldLawValues::Linear)
        {
            return Err(WaveError::Unsupported(CONSUMER_FIELD_LAWS));
        }
        let mut field = Point2::default();
        for (entry, coefficient) in self.fixed.recovery.iter().zip(&self.sample_coefficients) {
            let Some(flux) = complementary_flux.get(entry.sample as usize) else {
                return Err(WaveError::InvalidState);
            };
            let factor = coefficient.factor_at(time, runtime)?;
            field = field + entry.inverse.apply(*flux) / factor * entry.weight;
        }
        if field.finite() {
            Ok(field)
        } else {
            Err(WaveError::InvalidState)
        }
    }

    /// Samples an ordinary completed step. `previous_primary_flux` belongs to
    /// `time-time_step`; zero-duration filter/event boundaries must continue
    /// to use their explicit consumer deferral/rebase policy instead.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        operator: &CanonicalTemporalWaveOperator,
        primary_flux: &[f64],
        previous_primary_flux: &[f64],
        complementary_flux: &[Point2],
        time: f64,
        time_step: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<CanonicalPointSample, WaveError> {
        if !time.is_finite() || !time_step.is_finite() || time_step <= 0.0 {
            return Err(WaveError::InvalidState);
        }
        let current = operator.primary_field_at(primary_flux, time, runtime)?;
        let previous =
            operator.primary_field_at(previous_primary_flux, time - time_step, runtime)?;
        let mut primary = 0.0;
        let mut previous_primary = 0.0;
        for local in 0..self.fixed.nodes.len() {
            let node = self.fixed.nodes[local] as usize;
            let (Some(current), Some(previous)) = (current.get(node), previous.get(node)) else {
                return Err(WaveError::InvalidState);
            };
            primary += self.fixed.primary_weights[local] * current;
            previous_primary += self.fixed.primary_weights[local] * previous;
        }
        let primary_rate = (primary - previous_primary) / time_step;
        let primary_factor = self.primary.factor_at(time, runtime)?;
        let complementary_factor = self.complementary.factor_at(time, runtime)?;
        let (complementary, energy_density) = if operator.has_field_laws {
            // Each sample is inverted at its own site, as the solver does,
            // and only the physical fields are combined. The density is the
            // stored energy of the combined fields under the laws at the
            // probe, `c (ḡ(r) r² − G(r))` per row, whose linear form is the
            // `c r²/2` below.
            let mut field = Point2::default();
            for entry in &self.fixed.recovery {
                let sample = entry.sample as usize;
                let flux = complementary_flux
                    .get(sample)
                    .ok_or(WaveError::InvalidState)?;
                field = field
                    + operator.complementary_sample_field(sample, *flux, time, runtime)?
                        * entry.weight;
            }
            let store = |law: FieldLawValues, r: f64| law.multiplier(r) * r * r - law.coenergy(r);
            let reference = self.fixed.complementary_reference;
            let scale = reference.xx.abs().max(reference.yy.abs());
            let isotropic = self.complementary.law.field == FieldLawValues::Linear
                || (reference.xy.abs() <= 1e-12 * scale
                    && (reference.xx - reference.yy).abs() <= 1e-12 * scale);
            if !isotropic {
                return Err(WaveError::InvalidState);
            }
            let complementary_store = if self.complementary.law.field == FieldLawValues::Linear {
                0.5 * reference.quadratic_form(field)
            } else {
                reference.xx * store(self.complementary.law.field, field.norm())
            };
            (
                field,
                self.fixed.primary_reference
                    * primary_factor
                    * store(self.primary.law.field, primary.abs())
                    + complementary_factor * complementary_store,
            )
        } else {
            let complementary = self.complementary_field(complementary_flux, time, runtime)?;
            (
                complementary,
                0.5 * (self.fixed.primary_reference * primary_factor * primary * primary
                    + complementary_factor
                        * self
                            .fixed
                            .complementary_reference
                            .quadratic_form(complementary)),
            )
        };
        let energy_flow =
            Point2::new(-complementary.y, complementary.x) * (self.fixed.orientation * primary);
        if [
            primary,
            primary_rate,
            energy_density,
            energy_flow.x,
            energy_flow.y,
        ]
        .into_iter()
        .all(f64::is_finite)
            && complementary.finite()
        {
            Ok(CanonicalPointSample {
                primary,
                primary_rate,
                complementary,
                energy_density,
                energy_flow,
            })
        } else {
            Err(WaveError::InvalidState)
        }
    }
}

/// One clipped area piece compiled against a time-driven generation.
///
/// The fixed record already carries the geometry, the samples' constitutive
/// inverses and each local node's time-independent mass contribution. What a
/// driven material adds is a factor on each of those: one per primary
/// contribution and one per complementary sample.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalTemporalAreaContribution {
    fixed: CanonicalAreaContribution,
    primary: [CanonicalTemporalCoefficientSample; 7],
    samples: [CanonicalTemporalCoefficientSample; 6],
}

impl CanonicalTemporalAreaContribution {
    pub fn from_element(
        element: QuadraticAreaElement,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Result<Self, WaveError> {
        let fixed = canonical_area_contribution(element, operator.base())?;
        let parent = element.element as usize;
        let start = parent
            .checked_mul(6)
            .ok_or(WaveError::InvalidMesh("invalid complementary sample range"))?;
        let samples = operator
            .complementary
            .window(start, 6)
            .ok_or(WaveError::InvalidMesh(
                "the area element has no temporal complementary samples",
            ))?;
        // The parent's seven contributions are emitted together in local
        // order, so they are a direct slice rather than a scan.
        let contributions = operator.base().primary_contributions();
        let first = parent
            .checked_mul(7)
            .ok_or(WaveError::InvalidMesh("invalid primary contribution range"))?;
        let owned = contributions
            .get(first..first + 7)
            .filter(|owned| {
                owned.iter().enumerate().all(|(local, contribution)| {
                    contribution.element as usize == parent
                        && contribution.local_node as usize == local
                        && contribution.node == element.nodes[local]
                })
            })
            .ok_or(WaveError::InvalidMesh(
                "area element does not match the canonical primary contributions",
            ))?;
        let temporal =
            operator
                .primary
                .window(first, owned.len())
                .ok_or(WaveError::InvalidMesh(
                    "the area element has no temporal primary samples",
                ))?;
        let primary: [CanonicalTemporalCoefficientSample; 7] =
            std::array::from_fn(|local| temporal[local].coefficient.into());
        Ok(Self {
            fixed,
            primary,
            samples: std::array::from_fn(|local| samples[local].coefficient.into()),
        })
    }

    pub fn fixed(&self) -> &CanonicalAreaContribution {
        &self.fixed
    }

    pub fn primary_coefficients(&self) -> [CanonicalTemporalCoefficientSample; 7] {
        self.primary
    }

    pub fn sample_coefficients(&self) -> [CanonicalTemporalCoefficientSample; 6] {
        self.samples
    }
}

/// The indicator's direct-state defect terms over a time-driven generation.
///
/// This is the variable-coefficient counterpart of
/// [`canonical_indicator_supplement`]. Every map is evaluated at the time it
/// belongs to rather than at the authored coefficients: the two endpoint
/// fields use the mass at their own endpoints, the drift the residual
/// measures against uses the midpoint law, and the energy and recovery norms
/// use the instantaneous constitutive inverse. Reusing the fixed maps would
/// charge the estimator for the medium's own modulation and refine against
/// it.
///
/// Thin gaps and open boundaries are covered: their defects are the fixed
/// path's own, with the mass and force in force at the instant standing in for
/// the authored ones. So is boundary data: a Neumann load is a flux sourced
/// alike at both kicks, and a pinned node takes no part in the defects that
/// measure the kick. So is an absorbing wall, whose residual the scalar job
/// measures from the wall flux reported here, at the impedance the step
/// freezes. Loss is refused rather than reported with its term missing,
/// because it contracts `b` between the endpoints and the drift defect would
/// charge that to the mesh.
///
/// Gate O: an oscillator medium's store includes `Σ m₀ V(r)`, split over the
/// elements each contribution belongs to, and the outgoing trace's force
/// includes the restoring force at each endpoint's own `r`. The drift of `r`
/// adds no term of its own: it is `ṙ = u` on the same midpoint field whose
/// defect the `b` drift residual already measures through `ηC`, and its
/// uniform part is not a spatial error. A kink's steepness is in `b = ηC r`,
/// where the complementary recovery sees it.
pub fn canonical_temporal_indicator_supplement(
    mesh: &TriMesh,
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    resolved_frequency_hz: f64,
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    finish(temporal_indicator_supplement(
        mesh,
        operator,
        forcing,
        snapshot,
        runtime,
        resolved_frequency_hz,
        None,
        &Pace::default(),
    ))
}

/// [`canonical_temporal_indicator_supplement`], given `current_field`, the
/// field [`CanonicalTemporalWaveOperator::primary_field_at`] reads from the
/// snapshot's flux at its time under `runtime`, which an estimate has read
/// already for its snapshot and its rate: the same numbers, one read fewer.
pub fn canonical_temporal_indicator_supplement_with_field(
    mesh: &TriMesh,
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    resolved_frequency_hz: f64,
    current_field: &[f64],
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    finish(temporal_indicator_supplement(
        mesh,
        operator,
        forcing,
        snapshot,
        runtime,
        resolved_frequency_hz,
        Some(current_field),
        &Pace::default(),
    ))
}

/// [`canonical_temporal_indicator_supplement_with_field`], stopping between
/// units of its work on `pace`: in one piece it took up to 89 ms at 87k
/// nodes on the M1 Max, frames of the main thread's where no worker takes
/// the estimate (2026-12-19). It adds up what it does in the same order
/// however it is cut, so it comes out bit for bit as it does at once.
#[allow(clippy::too_many_arguments)]
pub async fn canonical_temporal_indicator_supplement_paced(
    mesh: &TriMesh,
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    resolved_frequency_hz: f64,
    current_field: &[f64],
    pace: &Pace,
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    temporal_indicator_supplement(
        mesh,
        operator,
        forcing,
        snapshot,
        runtime,
        resolved_frequency_hz,
        Some(current_field),
        pace,
    )
    .await
}

/// The paced work of one of the things the time-varying supplement and the
/// maps it reads pass over, in items of about 20 ns of the M1 Max's
/// ([`crate::pace::UNIT_ITEMS`]).
struct PacedItems {
    /// A primary contribution's mass, loss or restoring force, and its
    /// constitutive term, which is read in the nodes' order and so out of
    /// its own: four times the time a contribution.
    primary_contribution: usize,
    primary_term: usize,
    /// A node's field or tangent through its assembled map.
    primary_inverse: usize,
    /// A sample's tangent map, its field, its share of a force, its loss
    /// rate, its instantaneous inverse.
    complementary_tangent: usize,
    complementary_field: usize,
    sample_force: usize,
    complementary_loss: usize,
    complementary_inverse: usize,
    /// A primary contribution's energy, and a sample's energy and drift,
    /// through a field law's map or a linear one.
    nonlinear_primary_energy: usize,
    nonlinear_sample_energy: usize,
}

const PACED_ITEMS: PacedItems = PacedItems {
    primary_contribution: 2,
    primary_term: 8,
    primary_inverse: 8,
    complementary_tangent: 8,
    complementary_field: 8,
    sample_force: 1,
    complementary_loss: 1,
    complementary_inverse: 2,
    nonlinear_primary_energy: 4,
    nonlinear_sample_energy: 8,
};

#[allow(clippy::too_many_arguments)]
async fn temporal_indicator_supplement(
    mesh: &TriMesh,
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    resolved_frequency_hz: f64,
    current_field: Option<&[f64]>,
    pace: &Pace,
) -> Result<CanonicalIndicatorSupplement, WaveError> {
    let base = operator.base();
    let node_count = base.degrees_of_freedom();
    let sample_count = base.complementary_degrees_of_freedom();
    let gap_count = base.thin_gap_samples().len();
    let outgoing_count = base
        .outgoing_boundary()
        .map_or(0, |boundary| boundary.auxiliary_count());
    if snapshot.auxiliary.len() != gap_count + outgoing_count
        || snapshot.previous_auxiliary.len() != gap_count + outgoing_count
    {
        return Err(WaveError::InvalidState);
    }
    let integrated_count = if operator.has_restoring() {
        node_count
    } else {
        0
    };
    if snapshot.integrated_field.len() != integrated_count
        || snapshot.previous_integrated_field.len() != integrated_count
    {
        return Err(WaveError::InvalidState);
    }
    if snapshot.mesh_revision != mesh.mesh_revision
        || base.generation().mesh_revision != mesh.mesh_revision
        || base.element_nodes().len() != mesh.triangles.len()
        || snapshot.primary_flux.len() != node_count
        || snapshot.previous_primary_flux.len() != node_count
        || snapshot.complementary_flux.len() != sample_count
        || snapshot.previous_complementary_flux.len() != sample_count
        || !snapshot.time.is_finite()
        || !snapshot.time_step.is_finite()
        || snapshot.time_step <= 0.0
        || !resolved_frequency_hz.is_finite()
        || resolved_frequency_hz < 0.0
    {
        return Err(WaveError::InvalidState);
    }
    let time = snapshot.time;
    let previous_time = time - snapshot.time_step;

    // Each endpoint field divides by the mass in force at that endpoint. The
    // average of the two is the estimator's midpoint proxy, as on the fixed
    // path; what changes is that the two masses now differ.
    let current_field: std::borrow::Cow<[f64]> = match current_field {
        Some(field) if field.len() == node_count => field.into(),
        Some(_) => return Err(WaveError::InvalidState),
        None => operator
            .primary_field_at_paced(&snapshot.primary_flux, time, runtime, pace)
            .await?
            .into(),
    };
    let previous_field = operator
        .primary_field_at_paced(
            &snapshot.previous_primary_flux,
            previous_time,
            runtime,
            pace,
        )
        .await?;
    let midpoint_field = current_field
        .iter()
        .zip(&previous_field)
        .map(|(current, previous)| 0.5 * (current + previous))
        .collect::<Vec<_>>();

    let element_count = mesh.triangles.len();
    let mut element_complementary_recovery = vec![0.0; element_count];
    let mut element_cell_residual = vec![0.0; element_count];
    let mut element_boundary_residual = vec![0.0; element_count];
    let mut element_energy = vec![0.0; element_count];

    // Instantaneous complementary inverses, once per sample rather than once
    // per use: the recovery, the residual norm and the energy all need them.
    //
    // On a field-dependent medium the physical field is the nonlinear inverse
    // of `b`, and every norm is the tangent map at the snapshot, `J_b`: the
    // energy of a small defect `δ` is `½ δ·J_b δ`, which is what the linear
    // `J` meant. A linear sample's tangent is its own `J / factor`.
    let nonlinear = operator.has_field_laws();
    let mut inverses = Vec::with_capacity(sample_count);
    let mut sample_fields = Vec::new();
    if nonlinear {
        inverses = operator
            .complementary_tangents_at_paced(&snapshot.complementary_flux, time, runtime, pace)
            .await?;
        sample_fields = operator
            .complementary_field_at_paced(&snapshot.complementary_flux, time, runtime, pace)
            .await?;
    }
    // A field-law medium's are its tangents, above; walking its samples here
    // only to skip each placed every one's laws.
    let linear_sites = if nonlinear { 0 } else { sample_count };
    for (sample, temporal) in base
        .constitutive_samples()
        .iter()
        .zip(operator.complementary.iter())
        .take(linear_sites)
    {
        let factor = coefficient_factor(temporal.coefficient, time, runtime)?;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(WaveError::Unsupported(
                "a driven medium's instantaneous complementary factor is not positive",
            ));
        }
        inverses.push(SymmetricTensor2::new(
            sample.complementary_inverse.xx / factor,
            sample.complementary_inverse.xy / factor,
            sample.complementary_inverse.yy / factor,
        ));
        pace.tick(PACED_ITEMS.complementary_inverse).await;
    }

    // The physical complementary field at every sample.
    let physical_at = |index: usize| -> Point2 {
        if nonlinear {
            sample_fields[index]
        } else {
            inverses[index].apply(snapshot.complementary_flux[index])
        }
    };

    let omega = (std::f64::consts::TAU * resolved_frequency_hz).max(1.0);
    let mut recovered = crate::indicator::VertexRegionSums::new(mesh.vertices.len());
    let sample_points: [[f64; 3]; 6] = base
        .constitutive_samples()
        .get(..6)
        .ok_or(WaveError::InvalidState)?
        .iter()
        .map(|sample| sample.barycentric)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| WaveError::InvalidState)?;
    let vertex_weights = [0, 1, 2]
        .map(|local| {
            let target = std::array::from_fn(|coordinate| (coordinate == local) as u8 as f64);
            complementary_interpolation_weights(sample_points, target)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;

    for (element, triangle) in mesh.triangles.iter().enumerate() {
        let points = triangle.vertices.map(|vertex| mesh.vertices[vertex].point);
        let area = 0.5 * (points[1] - points[0]).cross(points[2] - points[0]);
        if !area.is_finite() || area <= 0.0 {
            return Err(WaveError::InvalidMesh("invalid temporal indicator element"));
        }
        let start = element * 6;
        for (local, interpolation) in vertex_weights.iter().enumerate() {
            let value = interpolation
                .iter()
                .enumerate()
                .fold(Point2::default(), |sum, (sample, weight)| {
                    sum + physical_at(start + sample) * *weight
                });
            recovered.add(triangle.vertices[local], triangle.region, value, area);
        }
        pace.tick(crate::indicator::SUPPLEMENT_ITEMS.recovery_sums)
            .await;
    }

    for (element, triangle) in mesh.triangles.iter().enumerate() {
        let start = element * 6;
        let sums = recovered.of(triangle)?;
        for local in 0..6 {
            let sample = base.constitutive_samples()[start + local];
            let smoothed = sums
                .iter()
                .zip(sample.barycentric)
                .fold(Point2::default(), |sum, (entry, weight)| {
                    sum + entry.0 * (weight / entry.1)
                });
            let physical = physical_at(start + local);
            let defect = physical - smoothed;
            let reference = inverses[start + local]
                .inverse()
                .ok_or(WaveError::InvalidState)?;
            element_complementary_recovery[element] +=
                omega * omega * sample.integration_weight * defect.dot(reference.apply(defect));
        }
        pace.tick(crate::indicator::SUPPLEMENT_ITEMS.recovery_defects)
            .await;
    }
    let complementary_recovery_contribution = element_complementary_recovery.iter().sum();

    // The face terms, from the solver's own flux at the instant.
    let faces = crate::indicator::canonical_face_terms(
        mesh,
        base.orientation(),
        sample_points,
        &physical_at,
        &|index| inverses[index],
        pace,
    )
    .await?;
    let element_complementary_jump = faces.element_jump;
    let complementary_jump_contribution = faces.jump_contribution;
    let wall_flux = faces.wall_flux;

    // Primary energy uses the mass in force now, so a modulated element is
    // not credited with the storage its authored coefficient would have.
    //
    // A nonlinear node's store splits exactly by term: with
    // `Q = Σ mᵢ ḡᵢ(U) U`, `T = U·Q − Σ mᵢ Gᵢ(U) = Σ mᵢ (ḡᵢ U² − Gᵢ(U))`.
    let mass = operator.primary_mass_at_paced(time, runtime, pace).await?;
    let primary_terms = if nonlinear {
        Some(operator.primary_terms_at_paced(time, runtime, pace).await?)
    } else {
        None
    };
    for (index, contribution) in base.primary_contributions().iter().enumerate() {
        let node = contribution.node as usize;
        if let Some(terms) = &primary_terms {
            let field = current_field[node].abs();
            let range = operator.primary_range(node);
            let position = operator.node_contributions[range.clone()]
                .iter()
                .position(|entry| *entry as usize == index)
                .ok_or(WaveError::InvalidState)?;
            let term = terms[range.start + position];
            element_energy[contribution.element as usize] += term.coefficient
                * (term.law.multiplier(field) * field * field - term.law.coenergy(field));
            pace.tick(PACED_ITEMS.nonlinear_primary_energy).await;
            continue;
        }
        let element = contribution.element as usize;
        let factor = coefficient_factor(
            operator
                .primary
                .at(element * 7 + contribution.local_node as usize)
                .coefficient,
            time,
            runtime,
        )?;
        let share = contribution.geometric_weight * contribution.reference_coefficient * factor;
        element_energy[element] +=
            0.5 * share * snapshot.primary_flux[node] * snapshot.primary_flux[node]
                / (mass[node] * mass[node]);
        pace.tick(PACED_ITEMS.primary_contribution).await;
    }

    // The restoring store, each contribution's share on its own element.
    if operator.has_restoring() {
        for (contribution, sample) in base
            .primary_contributions()
            .iter()
            .zip(operator.primary.iter())
        {
            element_energy[contribution.element as usize] += contribution.geometric_weight
                * contribution.reference_coefficient
                * sample
                    .restoring
                    .potential(snapshot.integrated_field[contribution.node as usize]);
            pace.tick(PACED_ITEMS.primary_contribution).await;
        }
    }

    // The drift the residual measures against is the one the solver takes:
    // the midpoint primary field, between the two exact half maps a lossy
    // medium's step contracts `b` by, each at the rate in force at the middle
    // of its own half interval (`decay`):
    // `b₊ = e^{−γ₂h/2} (e^{−γ₁h/2} b₋ + h η C u)`. On a fixed rate that is
    // the fixed path's own expected flux. The primary side's maps and a
    // self-oscillating medium's viscosity change `u` between the endpoints
    // only at second order, which is the proxy's own, and are left in.
    let complementary_decay = if operator.has_loss {
        let first = operator
            .loss_rates_at_paced(previous_time + 0.25 * snapshot.time_step, runtime, pace)
            .await?
            .complementary;
        let second = operator
            .loss_rates_at_paced(previous_time + 0.75 * snapshot.time_step, runtime, pace)
            .await?
            .complementary;
        Some((first, second))
    } else {
        None
    };
    for (sample_index, sample) in base.constitutive_samples().iter().enumerate() {
        let element = sample.element as usize;
        let current = snapshot.complementary_flux[sample_index];
        let previous = snapshot.previous_complementary_flux[sample_index];
        element_energy[element] += if nonlinear {
            operator.complementary_sample_energy(sample_index, current, time, runtime)?
        } else {
            0.5 * sample.integration_weight * current.dot(inverses[sample_index].apply(current))
        };
        let nodes = base.element_nodes()[element];
        let reference = midpoint_field[nodes[0] as usize];
        let mut curl = Point2::default();
        for local in 1..nodes.len() {
            curl =
                curl + sample.curls()[local] * (midpoint_field[nodes[local] as usize] - reference);
        }
        let drifted = curl * (base.orientation() * snapshot.time_step);
        let expected = match &complementary_decay {
            Some((first, second)) => {
                let half = 0.5 * snapshot.time_step;
                (previous * (-half * first[sample_index]).exp() + drifted)
                    * (-half * second[sample_index]).exp()
            }
            None => previous + drifted,
        };
        let defect = current - expected;
        element_cell_residual[element] +=
            0.5 * sample.integration_weight * defect.dot(inverses[sample_index].apply(defect));
        pace.tick(if nonlinear {
            PACED_ITEMS.nonlinear_sample_energy
        } else {
            crate::indicator::SUPPLEMENT_ITEMS.sample_energy
        })
        .await;
    }
    let drift_contribution = element_cell_residual.iter().sum();

    // Which elements own a node, so a boundary defect measured at the trace
    // lands on the elements that would have to be refined for it.
    let node_elements = crate::indicator::node_elements(base, pace).await;

    // A gap stores `stiffness * jump^2 / 2` against the field across it, and
    // the field is the instantaneous one computed above.
    let mut thin_gap_contribution = 0.0;
    for (index, gap) in base.thin_gap_samples().iter().enumerate() {
        let left = gap.left_node as usize;
        let right = gap.right_node as usize;
        let expected = snapshot.time_step
            * 0.5
            * ((current_field[left] - current_field[right])
                + (previous_field[left] - previous_field[right]));
        let defect = snapshot.auxiliary[index] - snapshot.previous_auxiliary[index] - expected;
        let residual = 0.5 * gap.stiffness * defect * defect;
        thin_gap_contribution += residual;
        let mut owners = node_elements.of(left).to_vec();
        for element in node_elements.of(right) {
            if !owners.contains(element) {
                owners.push(*element);
            }
        }
        let share = residual / owners.len().max(1) as f64;
        let energy_share =
            0.5 * gap.stiffness * snapshot.auxiliary[index].powi(2) / owners.len().max(1) as f64;
        for element in owners {
            element_boundary_residual[element] += share;
            element_energy[element] += energy_share;
        }
    }

    // The outgoing wall's own defect. Everything that divides by the nodal
    // mass takes the one in force at this instant, which is the whole
    // difference from the fixed term: the trace admittance and the modal
    // couplings inside the generator, and the residual's own normalization.
    let mut outgoing_contribution = 0.0;
    if let Some(boundary) = base.outgoing_boundary() {
        let current_z = &snapshot.auxiliary[gap_count..];
        let previous_z = &snapshot.previous_auxiliary[gap_count..];
        let trace_of = |flux: &[f64]| {
            boundary
                .trace_nodes()
                .iter()
                .map(|node| flux[*node as usize])
                .collect::<Vec<_>>()
        };
        let current_trace = trace_of(&snapshot.primary_flux);
        let previous_trace = trace_of(&snapshot.previous_primary_flux);
        let midpoint_trace = current_trace
            .iter()
            .zip(&previous_trace)
            .map(|(current, previous)| 0.5 * (current + previous))
            .collect::<Vec<_>>();
        let midpoint_z = current_z
            .iter()
            .zip(previous_z)
            .map(|(current, previous)| 0.5 * (current + previous))
            .collect::<Vec<_>>();
        let midpoint_mass = operator
            .primary_mass_at_paced(time - 0.5 * snapshot.time_step, runtime, pace)
            .await?;
        // A nonlinear trace is stepped on the discrete gradient `ū`, so the
        // generator is read at `ū` with unit mass - the linear kick's
        // `Q_mid/m` in field form - and the residual is weighted by the
        // tangent `∂U/∂Q` in place of `1/m`.
        let (mut derivative, residual_weight) = if nonlinear {
            let midpoint_time = time - 0.5 * snapshot.time_step;
            let terms = operator
                .primary_terms_at_paced(midpoint_time, runtime, pace)
                .await?;
            let mut gradient = Vec::with_capacity(midpoint_trace.len());
            for (trace, node) in boundary.trace_nodes().iter().enumerate() {
                let (value, _) = operator.primary_discrete_gradient(
                    &terms,
                    *node as usize,
                    previous_trace[trace],
                    current_trace[trace],
                    runtime,
                )?;
                gradient.push(value);
            }
            let unit = vec![1.0; node_count];
            let field = operator
                .primary_field_at_paced(
                    &midpoint_flux_of(&snapshot.primary_flux, &snapshot.previous_primary_flux),
                    midpoint_time,
                    runtime,
                    pace,
                )
                .await?;
            let weight = operator
                .primary_tangent_inverse_at_paced(&field, midpoint_time, runtime, pace)
                .await?;
            (
                boundary
                    .diagnostic_derivative_with_paced(base, &unit, &gradient, &midpoint_z, pace)
                    .await?,
                weight,
            )
        } else {
            (
                boundary
                    .diagnostic_derivative_with_paced(
                        base,
                        &midpoint_mass,
                        &midpoint_trace,
                        &midpoint_z,
                        pace,
                    )
                    .await?,
                midpoint_mass.iter().map(|mass| 1.0 / mass).collect(),
            )
        };
        let instantaneous_force = async |complementary: &[Point2],
                                         auxiliary: &[f64],
                                         integrated: &[f64],
                                         at: f64|
               -> Result<Vec<f64>, WaveError> {
            let mut force = operator
                .force_at_paced(complementary, at, runtime, pace)
                .await?;
            add_gap_force(operator, &auxiliary[..gap_count], &mut force)?;
            add_restoring_force_paced(operator, integrated, &mut force, pace).await?;
            Ok(force)
        };
        let current_force = instantaneous_force(
            &snapshot.complementary_flux,
            &snapshot.auxiliary,
            &snapshot.integrated_field,
            time,
        )
        .await?;
        let previous_force = instantaneous_force(
            &snapshot.previous_complementary_flux,
            &snapshot.previous_auxiliary,
            &snapshot.previous_integrated_field,
            previous_time,
        )
        .await?;
        let current_source = forcing.integrated_rate(time)?;
        let previous_source = forcing.integrated_rate(previous_time)?;
        for (trace, node) in boundary.trace_nodes().iter().enumerate() {
            if forcing.prescribed()[*node as usize].is_none() {
                derivative[trace] += 0.5
                    * (current_source[*node as usize] + previous_source[*node as usize]
                        - current_force[*node as usize]
                        - previous_force[*node as usize]);
            }
        }
        let mut residual = 0.0;
        for (trace, node) in boundary.trace_nodes().iter().enumerate() {
            if forcing.prescribed()[*node as usize].is_some() {
                continue;
            }
            let defect = current_trace[trace]
                - previous_trace[trace]
                - snapshot.time_step * derivative[trace];
            residual += 0.5 * defect * defect * residual_weight[*node as usize];
        }
        for auxiliary in 0..outgoing_count {
            let defect = current_z[auxiliary]
                - previous_z[auxiliary]
                - snapshot.time_step * derivative[boundary.trace_nodes().len() + auxiliary];
            residual += 0.5 * defect * defect;
        }
        outgoing_contribution = residual;
        // Each element once, as the fixed supplement takes them.
        let mut owners = boundary
            .trace_nodes()
            .iter()
            .flat_map(|node| node_elements.of(*node as usize).iter().copied())
            .collect::<Vec<_>>();
        owners.sort_unstable();
        owners.dedup();
        let share = residual / owners.len().max(1) as f64;
        // The pole store's energy, shared along the wall as the fixed
        // supplement shares it (MESH-15 of the 2026-10-20 review).
        let energy_share = current_z
            .iter()
            .map(|value| 0.5 * value * value)
            .sum::<f64>()
            / owners.len().max(1) as f64;
        for element in owners {
            element_boundary_residual[element] += share;
            element_energy[element] += energy_share;
        }
    }

    Ok(CanonicalIndicatorSupplement {
        mesh_revision: mesh.mesh_revision,
        element_complementary_recovery,
        element_complementary_jump,
        element_cell_residual,
        element_boundary_residual,
        element_energy,
        drift_contribution,
        complementary_recovery_contribution,
        complementary_jump_contribution,
        thin_gap_contribution,
        outgoing_contribution,
        wall_flux,
    })
}

fn midpoint_flux_of(current: &[f64], previous: &[f64]) -> Vec<f64> {
    current
        .iter()
        .zip(previous)
        .map(|(current, previous)| 0.5 * (current + previous))
        .collect()
}

/// The primary field's rate `u̇` at the snapshot's current endpoint: the
/// time-driven counterpart of [`crate::canonical_primary_rate`], which reads
/// the authored mass and force.
///
/// It is the balance form rather than an endpoint difference, for the reason
/// the fixed one is: a device snapshot is f32, and the difference of two
/// adjacent endpoints is mostly rounding. The flux rate `Q̇` is every term the
/// step integrates, read at the instant - sources, the force with the gap
/// springs and the restoring force, the absorbing wall's `d u`, the loss the
/// decay maps integrate, and a self-oscillating medium's short-wave viscosity.
/// The field then follows from `Q = P(u, t)` as `u̇ = (Q̇ − ∂ₜP)/∂ᵤP`: on a
/// linear row `(Q̇ − Ṁu)/M`, so a breathing mass is not read as motion of the
/// field. A second-order wall's trace nodes take the wall's own generator,
/// and a prescribed node its signal's derivative, as on the fixed path.
pub fn canonical_temporal_primary_rate(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<Vec<f64>, WaveError> {
    temporal_primary_rate(operator, forcing, snapshot, runtime, None)
}

/// [`canonical_temporal_primary_rate`], given `field`, the field
/// [`CanonicalTemporalWaveOperator::primary_field_at`] reads from the
/// snapshot's flux at its time under `runtime`, which an estimate has read
/// already for its snapshot: the same numbers, one read fewer.
pub fn canonical_temporal_primary_rate_with_field(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    field: &[f64],
) -> Result<Vec<f64>, WaveError> {
    temporal_primary_rate(operator, forcing, snapshot, runtime, Some(field))
}

fn temporal_primary_rate(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    snapshot: &CanonicalIndicatorSnapshot,
    runtime: &CanonicalMaterialRuntimeState,
    field: Option<&[f64]>,
) -> Result<Vec<f64>, WaveError> {
    let base = operator.base();
    let node_count = base.degrees_of_freedom();
    let gap_count = base.thin_gap_samples().len();
    let outgoing_count = base
        .outgoing_boundary()
        .map_or(0, |boundary| boundary.auxiliary_count());
    let integrated_count = if operator.has_restoring() {
        node_count
    } else {
        0
    };
    if snapshot.primary_flux.len() != node_count
        || snapshot.complementary_flux.len() != base.complementary_degrees_of_freedom()
        || snapshot.auxiliary.len() != gap_count + outgoing_count
        || snapshot.integrated_field.len() != integrated_count
        || forcing.prescribed().len() != node_count
        || !snapshot.time.is_finite()
    {
        return Err(WaveError::InvalidState);
    }
    let time = snapshot.time;
    let flux = &snapshot.primary_flux;
    // A pinned node's field is its signal, which is what the step's own
    // field-reading terms see there.
    let mut field = match field {
        Some(field) if field.len() == node_count => field.to_vec(),
        Some(_) => return Err(WaveError::InvalidState),
        None => operator.primary_field_at(flux, time, runtime)?,
    };
    for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
        if let Some(signal) = signal {
            *value = signal.value(time);
        }
    }
    let mut force = operator.force_at(&snapshot.complementary_flux, time, runtime)?;
    add_gap_force(operator, &snapshot.auxiliary[..gap_count], &mut force)?;
    add_restoring_force(operator, &snapshot.integrated_field, &mut force)?;
    let source = forcing.integrated_rate(time)?;
    // The decay maps integrate `Q̇ = −λ Q` exactly, with `λ` the channel's
    // rate or, on a self-oscillating node, `β + α u²` with `u` the node's own
    // field, as the step reads it. Taken as `Q/m`, it was 20 to 70% off the
    // gain term beside a field law (NUM-3 of the 2026-10-20 review).
    let loss = if operator.has_active_loss {
        let (beta, alpha, _) = operator.active_loss_coefficients(time, runtime)?;
        flux.iter()
            .enumerate()
            .map(|(node, flux)| (beta[node] + alpha[node] * field[node] * field[node]) * flux)
            .collect::<Vec<_>>()
    } else if operator.has_loss {
        let rates = operator.loss_rates_at(time, runtime)?;
        flux.iter()
            .zip(&rates.primary)
            .map(|(flux, rate)| rate * flux)
            .collect()
    } else {
        vec![0.0; node_count]
    };
    let damping = base.first_order_boundary_damping();
    let mut flux_rate = (0..node_count)
        .map(|node| source[node] - force[node] - damping[node] * field[node] - loss[node])
        .collect::<Vec<_>>();
    // The step skips pinned and trace nodes here; both are replaced below.
    if let Some(short_wave) = operator.short_wave_force(&field, time, runtime)? {
        for (rate, value) in flux_rate.iter_mut().zip(short_wave) {
            *rate -= value;
        }
    }
    if let Some(boundary) = base.outgoing_boundary() {
        let memory = &snapshot.auxiliary[gap_count..];
        // As the kick does: a trace with a nonlinear node is driven by its
        // field at unit mass, a linear one by its flux at the mass in force.
        let nonlinear_trace = operator.has_field_laws() && {
            let (terms, _) = operator.primary_terms_at(time, runtime)?;
            boundary.trace_nodes().iter().any(|node| {
                !ConstitutiveSite::new(&terms[operator.primary_range(*node as usize)]).is_linear()
            })
        };
        let derivative = if nonlinear_trace {
            let trace = boundary
                .trace_nodes()
                .iter()
                .map(|node| field[*node as usize])
                .collect::<Vec<_>>();
            boundary.diagnostic_derivative_with(base, &vec![1.0; node_count], &trace, memory)?
        } else {
            let mass = operator.primary_mass_at(time, runtime)?;
            let trace = boundary
                .trace_nodes()
                .iter()
                .map(|node| flux[*node as usize])
                .collect::<Vec<_>>();
            boundary.diagnostic_derivative_with(base, &mass, &trace, memory)?
        };
        for (position, node) in boundary.trace_nodes().iter().enumerate() {
            let node = *node as usize;
            flux_rate[node] = source[node] - force[node] - loss[node] + derivative[position];
        }
    }
    let mut rate = if operator.has_field_laws() {
        let (terms, term_rates) = operator.primary_terms_at(time, runtime)?;
        (0..node_count)
            .map(|node| {
                let range = operator.primary_range(node);
                let magnitude = field[node].abs();
                let explicit = terms[range.clone()]
                    .iter()
                    .zip(&term_rates[range.clone()])
                    .map(|(term, rate)| rate * term.law.multiplier(magnitude))
                    .sum::<f64>()
                    * field[node];
                (flux_rate[node] - explicit)
                    / ConstitutiveSite::new(&terms[range]).tangent(magnitude)
            })
            .collect::<Vec<_>>()
    } else {
        let (mass, mass_rate) = operator.primary_mass_and_rate_at(time, runtime)?;
        (0..node_count)
            .map(|node| (flux_rate[node] - mass_rate[node] * field[node]) / mass[node])
            .collect()
    };
    for (value, signal) in rate.iter_mut().zip(forcing.prescribed()) {
        if let Some(signal) = signal {
            *value = signal.derivative(time);
        }
    }
    validate_finite(&rate)?;
    Ok(rate)
}

/// What a driven medium demands of the mesh on its own, whatever the field.
///
/// A travelling modulation writes a spatial pattern into the operator
/// itself, which the mesh has to resolve whether or not a wave is present: a
/// mesh too coarse for it assembles the wrong operator, and no estimate of
/// the field would say so. The sidebands a drive mixes into the field are not
/// part of this demand. They are field content, which the error estimate
/// reads from the solver's own flux; a floor predicted from the drive alone
/// missed them in both directions, because how strong they grow depends on
/// how long the wave spends in the medium, not on the material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalTemporalResolution {
    /// Shortest spatial period any travelling modulation writes into the
    /// coefficients, or infinity where none does. This is a property of the
    /// operator, so it binds even on a quiet field.
    pub coefficient_wavelength: f64,
}

impl CanonicalTemporalResolution {
    /// Share of the carrier below which a harmonic a field law makes is not
    /// worth resolving.
    const HARMONIC_FLOOR: f64 = 1.0e-2;
    /// Harmonics counted at most, whatever the depth. The depth of a field
    /// law's swing is below one, so this is a guard against a pathological
    /// law rather than a physical limit.
    const MAX_HARMONICS: u32 = 8;

    /// The odd harmonics a field law makes of a wave whose coefficient swings
    /// through `depth` about its mean over a cycle,
    /// `(c(A) − c(0)) / (c(A) + c(0))` at the wave's envelope `A`.
    ///
    /// An even law moves the coefficient at twice the wave's frequency, so
    /// the medium pumps the wave with a depth of its own making: each odd
    /// harmonic carries about `depth/2` of the one below, and `n` of them
    /// reach `(1 + 2n)` times the wave's frequency. They are counted while
    /// that share stays at or above the 1% floor, so a weak field counts none
    /// and the mesh may coarsen again where the field fades.
    pub fn field_law_harmonics(depth: f64) -> u32 {
        let ratio = 0.5 * depth.abs();
        if !(Self::HARMONIC_FLOOR..1.0).contains(&ratio) {
            return 0;
        }
        let count = (Self::HARMONIC_FLOOR.ln() / ratio.ln()).floor();
        if count.is_finite() {
            (count as u32).min(Self::MAX_HARMONICS)
        } else {
            Self::MAX_HARMONICS
        }
    }

    /// Accumulates the demand of a set of evaluated drives.
    pub fn of_drives(drives: impl IntoIterator<Item = TimeDriveValues>) -> Self {
        let mut demand = Self {
            coefficient_wavelength: f64::INFINITY,
        };
        for drive in drives {
            if let TimeDriveValues::TravellingModulation {
                depth, wavenumber, ..
            } = drive
            {
                let wavenumber = wavenumber.abs();
                if depth != 0.0 && wavenumber > 0.0 {
                    demand.coefficient_wavelength = demand
                        .coefficient_wavelength
                        .min(std::f64::consts::TAU / wavenumber);
                }
            }
        }
        demand
    }

    /// The demand of authored materials, for callers sizing a mesh before a
    /// temporal operator exists.
    pub fn of_materials<'a>(
        materials: impl IntoIterator<Item = &'a Material>,
    ) -> Result<Self, MaterialError> {
        let mut drives = Vec::new();
        for material in materials {
            let parameters = &material.parameters;
            drives.push(material.mass_law.drive.evaluate(parameters)?);
            drives.push(material.stiffness_law.drive.evaluate(parameters)?);
            for channel in [&material.electric_loss, &material.magnetic_loss]
                .into_iter()
                .flatten()
            {
                drives.push(channel.law.drive.evaluate(parameters)?);
            }
        }
        Ok(Self::of_drives(drives))
    }

    /// Each authored material's own pattern wavelength, naming only the
    /// materials that carry one: the size rule applies a pattern only where
    /// its material is.
    pub fn of_each_material<'a>(
        materials: impl IntoIterator<Item = &'a Material>,
    ) -> Result<BTreeMap<MaterialId, f64>, MaterialError> {
        let mut patterns = BTreeMap::new();
        for material in materials {
            let wavelength = Self::of_materials([material])?.coefficient_wavelength;
            if wavelength.is_finite() {
                patterns.insert(material.id, wavelength);
            }
        }
        Ok(patterns)
    }
}

impl CanonicalTemporalWaveOperator {
    /// [`Self::resolution_demand`] material by material, naming only the
    /// materials whose drives write a pattern.
    pub fn resolution_demand_by_material(&self) -> BTreeMap<MaterialId, f64> {
        let mut patterns = BTreeMap::new();
        if !self.has_temporal_laws {
            return patterns;
        }
        let drives = self
            .primary
            .iter()
            .flat_map(|sample| {
                [
                    (sample.material(), sample.coefficient.law.drive),
                    (sample.material(), sample.loss.law.drive),
                ]
            })
            .chain(self.complementary.iter().flat_map(|sample| {
                [
                    (sample.material(), sample.coefficient.law.drive),
                    (sample.material(), sample.loss.law.drive),
                ]
            }));
        for (material, drive) in drives {
            let wavelength = CanonicalTemporalResolution::of_drives([drive]).coefficient_wavelength;
            if wavelength.is_finite() {
                let entry = patterns.entry(material).or_insert(f64::INFINITY);
                *entry = f64::min(*entry, wavelength);
            }
        }
        patterns
    }

    /// What this operator's drives demand of the mesh whatever the field: the
    /// spatial pattern a travelling drive writes into the coefficients.
    pub fn resolution_demand(&self) -> CanonicalTemporalResolution {
        if !self.has_temporal_laws {
            return CanonicalTemporalResolution::of_drives([]);
        }
        CanonicalTemporalResolution::of_drives(
            self.primary
                .iter()
                .map(|sample| sample.coefficient.law.drive)
                .chain(
                    self.complementary
                        .iter()
                        .map(|sample| sample.coefficient.law.drive),
                )
                .chain(self.primary.iter().map(|sample| sample.loss.law.drive))
                .chain(
                    self.complementary
                        .iter()
                        .map(|sample| sample.loss.law.drive),
                ),
        )
    }
}

/// Bulk energy split by storage, with the power an authored material
/// trajectory is pumping into it at this instant.
///
/// `temporal_power` is the explicit partial time derivative of the
/// Hamiltonian at fixed canonical state, evaluated from analytic coefficient
/// rates. It is not a finite difference between steps, so a consumer can
/// report it from one snapshot without keeping history, and it is the term
/// that makes a driven medium's energy change legitimate rather than drift.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanonicalTemporalEnergyBreakdown {
    pub primary: f64,
    pub complementary: f64,
    pub temporal_power: f64,
}

impl CanonicalTemporalEnergyBreakdown {
    pub fn total(self) -> f64 {
        self.primary + self.complementary
    }
}

/// Splits the conservative bulk energy and reports the instantaneous material
/// pump power.
///
/// The conservative bulk contract excludes gaps, open boundaries, losses and
/// forcing, so unlike the fixed breakdown there are no auxiliary terms to
/// report; a generation carrying them is rejected rather than summarised
/// with the driven terms missing.
pub fn canonical_temporal_energy_breakdown(
    operator: &CanonicalTemporalWaveOperator,
    primary_flux: &[f64],
    complementary_flux: &[Point2],
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<CanonicalTemporalEnergyBreakdown, WaveError> {
    if !operator.conservative_bulk_supported() {
        return Err(WaveError::Unsupported(
            "no energy breakdown for a generation beyond the conservative bulk",
        ));
    }
    let (primary, primary_rate) = operator.primary_energy_and_rate(primary_flux, time, runtime)?;
    let (complementary, complementary_rate) =
        operator.complementary_energy_and_rate(complementary_flux, time, runtime)?;
    let result = CanonicalTemporalEnergyBreakdown {
        primary,
        complementary,
        temporal_power: primary_rate + complementary_rate,
    };
    if [result.primary, result.complementary, result.temporal_power]
        .into_iter()
        .all(f64::is_finite)
    {
        Ok(result)
    } else {
        Err(WaveError::InvalidState)
    }
}

/// Area statistics and energy over a time-driven generation.
///
/// The field statistics are moments of the interpolated physical fields, and
/// the energy is the solver's own discrete energy restricted to the covered
/// elements, both evaluated with the laws in force at `time`.
///
/// `integrated_field` is the state's `r` (Gate O), empty without a restoring
/// law. Each contribution's restoring store `m₀V(r)` is part of the energy it
/// holds, so a full-coverage probe still equals the solver's energy.
#[allow(clippy::too_many_arguments)]
pub fn sample_temporal_canonical_area(
    stencil: &QuadraticAreaStencil,
    operator: &CanonicalTemporalWaveOperator,
    primary_flux: &[f64],
    complementary_flux: &[Point2],
    integrated_field: &[f64],
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<CanonicalAreaSample, WaveError> {
    let integrated_count = if operator.has_restoring() {
        operator.base().degrees_of_freedom()
    } else {
        0
    };
    if primary_flux.len() != operator.base().degrees_of_freedom()
        || integrated_field.len() != integrated_count
        || complementary_flux.len() != operator.base().complementary_degrees_of_freedom()
        || stencil.covered_area <= 0.0
        || stencil.target_area <= 0.0
        || !time.is_finite()
    {
        return Err(WaveError::InvalidState);
    }
    // The nodal field the solver would step with at `time`: the assembled
    // map's inverse, which on a linear node is the division by its mass.
    let nodal_field = operator.primary_field_at(primary_flux, time, runtime)?;
    let mut primary_integral = 0.0;
    let mut primary_squared = 0.0;
    let mut complementary_squared = 0.0;
    let mut total_energy = 0.0;

    for element in &stencil.elements {
        let compiled = CanonicalTemporalAreaContribution::from_element(*element, operator)?;
        let contribution = compiled.fixed();
        let start = element.element as usize * 6;

        let mut sample_fields = [Point2::default(); 6];
        let mut sample_energy = 0.0;
        for (local, field) in sample_fields.iter_mut().enumerate() {
            let Some(flux) = complementary_flux.get(start + local) else {
                return Err(WaveError::InvalidState);
            };
            let (value, energy) = operator.complementary_sample_field_and_energy(
                start + local,
                *flux,
                time,
                runtime,
            )?;
            *field = value;
            sample_energy += energy;
        }

        for point in contribution.quadrature {
            let mut value = 0.0;
            for (local, basis) in point.primary_weights.iter().enumerate() {
                let node = element.nodes[local] as usize;
                let Some(field) = nodal_field.get(node) else {
                    return Err(WaveError::InvalidState);
                };
                value += basis * field;
            }
            let complementary = point
                .complementary_weights
                .iter()
                .zip(sample_fields)
                .fold(Point2::default(), |sum, (weight, field)| {
                    sum + field * *weight
                });
            primary_integral += point.physical_weight * value;
            primary_squared += point.physical_weight * value * value;
            complementary_squared += point.physical_weight * complementary.dot(complementary);
        }

        // A node's stored energy splits exactly over the materials meeting
        // there: with `Q = Σ m_c ḡ_c(U) U`, it is `Σ m_c (ḡ_c(U) U² − G_c(U))`,
        // `G_c` the unit law's co-energy. On a linear contribution that is
        // `½ m_c U²`, the mass-weighted share it always was.
        let mut energy = sample_energy;
        for (local, reference) in contribution.node_references.into_iter().enumerate() {
            let node = element.nodes[local] as usize;
            let Some(field) = nodal_field.get(node) else {
                return Err(WaveError::InvalidState);
            };
            let sample = compiled.primary[local];
            let coefficient = reference * sample.factor_at(time, runtime)?;
            let r = field.abs();
            let law = sample.law.field;
            energy += coefficient * (law.multiplier(r) * r * r - law.coenergy(r));
            if let Some(integrated) = integrated_field.get(node) {
                let restoring = operator
                    .primary
                    .at(element.element as usize * 7 + local)
                    .restoring;
                energy += reference * restoring.potential(*integrated);
            }
        }
        total_energy += contribution.covered_fraction * energy;
    }

    let result = CanonicalAreaSample {
        mean_primary: primary_integral / stencil.covered_area,
        rms_primary: (primary_squared / stencil.covered_area).max(0.0).sqrt(),
        rms_complementary: (complementary_squared / stencil.covered_area)
            .max(0.0)
            .sqrt(),
        mean_energy_density: total_energy / stencil.covered_area,
        total_energy,
        covered_area: stencil.covered_area,
        coverage: (stencil.covered_area / stencil.target_area).clamp(0.0, 1.0),
    };
    if [
        result.mean_primary,
        result.rms_primary,
        result.rms_complementary,
        result.mean_energy_density,
        result.total_energy,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        Ok(result)
    } else {
        Err(WaveError::InvalidState)
    }
}

impl From<TemporalLossSample> for CanonicalTemporalLossSample {
    fn from(sample: TemporalLossSample) -> Self {
        Self {
            material: sample.material,
            coordinates: sample.coordinates,
            drive: sample.drive,
            base_rate: sample.base_rate,
            law: sample.law,
        }
    }
}

impl From<TemporalCoefficientSample> for CanonicalTemporalCoefficientSample {
    fn from(sample: TemporalCoefficientSample) -> Self {
        Self {
            material: sample.material,
            coordinates: sample.coordinates,
            drive: sample.drive,
            law: sample.law,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalTemporalLossRates {
    pub primary: Vec<f64>,
    pub complementary: Vec<f64>,
}

/// The time-driven and field-dependent f64 oracle. The kick/drift split is
/// unchanged by a field law, because the Hamiltonian stays separable,
/// `H_Q(Q, t) + H_b(b, t)`: only the two observables `U(Q)` and `v(b)` become
/// inverses of nonlinear maps.
/// One loss contribution or sample as the device packs it: the channel's base
/// rate and its drive, evaluated where the solver evaluates it. `drive` names
/// the runtime lane its carrier phase lives in; `None` is a site no channel
/// reaches, whose rate is zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalTemporalLossSample {
    pub material: MaterialId,
    pub coordinates: MaterialCoordinates,
    pub drive: Option<CanonicalMaterialDrive>,
    pub base_rate: f64,
    pub law: DampingLawValues,
}

/// How far one field-dependent material has moved from its small-signal
/// response: the signed departure of the coefficient's factor from one with
/// the largest magnitude over its sites on each row, `ḡ(|field|) − 1`, or
/// `1/ḡ − 1` on a Divide row. For Kerr that is `χ|u|²`, the relative change
/// of the coefficient itself, negative for a defocusing law; a row without a
/// field law reads zero. Seeded at zero and raised with `max`, a defocusing
/// law or a Divide row read zero (UI-5 of the 2026-10-20 review).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalNonlinearStrength {
    pub material: MaterialId,
    pub primary: f64,
    pub complementary: f64,
}

/// What sets a time-driven generation's timestep ceiling. `trajectory` is at
/// least `fixed · √(primary_floor · complementary_floor)`, each floor the
/// lowest tangent factor that row reaches over every drive phase, Switch
/// state and admitted amplitude, and that is where it stays when the weakest
/// factor falls where the medium is fastest. Taken node by node it is longer
/// wherever it does not: a driven region that stays slower than its
/// surroundings leaves the fixed ceiling. A floor of one leaves the fixed
/// medium's ceiling; a self-focusing field law never lowers it, because it
/// only slows the wave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalTimeStepBound {
    pub fixed: f64,
    pub trajectory: f64,
    pub primary_floor: f64,
    pub complementary_floor: f64,
    /// Gate O: the largest `V″` a restoring law reaches, over the lowest mass
    /// factor, which tightens the step as `1/dt² = 1/dt_bound² + V″/4`. Zero
    /// without one.
    pub restoring_curvature: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalTemporalWaveOperator {
    /// Shared, because an application that assembled this base through its own
    /// resumable job holds it too and must not carry a second copy.
    base: Arc<CanonicalWaveOperator>,
    primary: TemporalSites<TemporalPrimarySample>,
    complementary: TemporalSites<TemporalComplementarySample>,
    initial_runtime: CanonicalMaterialRuntimeState,
    has_temporal_laws: bool,
    /// Whether any sample's coefficient follows its own field. Such a
    /// generation inverts its constitutive maps by the bracketed solve at
    /// every stage; without one, every map is the linear division it was.
    has_field_laws: bool,
    /// Whether any complementary sample follows its own field: a field law on
    /// the stiffness side, which picks the fourth-order step's kick form.
    has_complementary_field_laws: bool,
    /// Whether any contribution carries a restoring law whose stiffness `V″`
    /// follows `r`, sine-Gordon or φ⁴, which picks the kick form too.
    has_nonlinear_restoring: bool,
    /// Primary contributions grouped by node, in contribution order, so each
    /// node's assembled nonlinear map is one contiguous run of terms. Empty
    /// when no law follows the field.
    node_contribution_offsets: Vec<usize>,
    node_contributions: Vec<u32>,
    has_loss: bool,
    conservative_bulk_supported: bool,
    maximum_time_step: f64,
    primary_floor: f64,
    complementary_floor: f64,
    /// The restoring law's step contribution, as the bound reports it.
    restoring_curvature: f64,
    /// Whether any contribution carries a restoring law, so the state holds
    /// the integrated field `r = ∫u dt` and the kick feels `−Σ m₀ V′(r)`.
    has_restoring: bool,
    /// Whether any primary contribution carries a van der Pol channel, whose
    /// rate follows the field and is stepped by its exact node map.
    has_active_loss: bool,
    /// The short-wave viscosity `τ` of each complementary sample, zero off
    /// the self-oscillating elements and those with an authored short-wave
    /// loss, and empty without either; see [`short_wave_viscosity_paced`].
    short_wave: Vec<f64>,
    /// The samples whose `τ` is not zero, so the step visits only those.
    short_wave_samples: Vec<u32>,
    /// The nodes a van der Pol channel makes active, where the short-wave
    /// force's energy is the gain lane's; empty unless an authored short-wave
    /// loss shares the generation with one, since otherwise every node it
    /// reaches is one or the other.
    active_nodes: Vec<bool>,
    /// The grid filter's reach at each node over the whole trajectory; see
    /// [`trajectory_grid_filter_reach`].
    grid_filter_reach: Vec<f64>,
    /// The base's recovery with the laws told apart: a driven region is
    /// another medium than a neighbour of the same base coefficients.
    recovery: ComplementaryRecovery,
}

/// How far a self-oscillating element's viscosity reaches: `τ·G = κ·γ₀`,
/// with `G` the largest Gershgorin bound on the element's nodes. Calibrated
/// on a van der Pol disk at gain 5 in a plasma, whose rim lased at 11.5 Hz
/// within 20 s at edge 0.08: `κ = 1` held it to 21 s, 4 to 50 s, when a
/// 22 Hz mode rose to 0.08, and 8 kept the rim to the tone's harmonics for
/// the 78 s run with the tone itself unchanged.
const SHORT_WAVE_VISCOSITY: f64 = 8.0;

/// Sites one step of [`TemporalLawWork`] samples: a fraction of a
/// millisecond of law evaluation.
const TEMPORAL_SITES_PER_STEP: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemporalLawPhase {
    Primary(usize),
    Complementary(usize),
    Reach,
    Recovery,
    Finish,
    Done,
}

impl TemporalLawPhase {
    const fn label(self) -> &'static str {
        match self {
            Self::Primary(_) | Self::Complementary(_) => "Sampling the media's laws",
            Self::Reach => "Bounding the laws' filter reach",
            Self::Recovery => "Compiling the laws' recovery",
            Self::Finish | Self::Done => "Bounding the laws' time step",
        }
    }
}

/// Resumable [`CanonicalTemporalWaveOperator::from_base`]: the law samples a
/// thousand sites per step, primary and then complementary, and then hands
/// them to a [`TemporalTail`] for the grid filter's reach, the complementary
/// recovery and the bounds, which stops between units of its work.
/// `from_base` drives both to completion in one call;
/// [`CanonicalTemporalAssemblyJob`] spreads the same steps across frames, so
/// both build the same operator. Until C8.5 it was one step: 100 to 120 ms
/// at 87k nodes, a frame of the static-host page's.
struct TemporalLawWork {
    base: Arc<CanonicalWaveOperator>,
    model: OwnedTopologyWaveModel,
    phase: TemporalLawPhase,
    primary: TemporalSites<TemporalPrimarySample>,
    complementary: TemporalSites<TemporalComplementarySample>,
    last_record: BTreeMap<MaterialId, u32>,
    used_materials: BTreeSet<MaterialId>,
    has_temporal_laws: bool,
    /// Each element's authored short-wave loss α, read from its material.
    element_short_wave: Vec<f64>,
}

/// Whether any site's coefficient follows a field law.
fn any_field_law(
    primary: &TemporalSites<TemporalPrimarySample>,
    complementary: &TemporalSites<TemporalComplementarySample>,
) -> bool {
    primary
        .iter()
        .map(|sample| sample.coefficient)
        .chain(complementary.iter().map(|sample| sample.coefficient))
        .any(|coefficient| coefficient.law.field != FieldLawValues::Linear)
}

/// Whether any primary site carries a restoring law (Gate O).
fn any_restoring(primary: &TemporalSites<TemporalPrimarySample>) -> bool {
    primary.iter().any(|sample| !sample.restoring.is_none())
}

impl TemporalLawWork {
    fn new(base: Arc<CanonicalWaveOperator>, model: TopologyWaveModel<'_>) -> Self {
        Self {
            primary: TemporalSites::with_capacity(base.primary_contributions().len()),
            complementary: TemporalSites::with_capacity(base.constitutive_samples().len()),
            element_short_wave: vec![0.0_f64; base.element_nodes().len()],
            base,
            model: model.to_owned(),
            phase: TemporalLawPhase::Primary(0),
            last_record: BTreeMap::new(),
            used_materials: BTreeSet::new(),
            has_temporal_laws: false,
        }
    }

    /// One step of sampling: whether every site is sampled and the tail is
    /// due. An error spends the work.
    fn sample(&mut self, mesh: &TriMesh) -> Result<bool, WaveError> {
        let sampled = self.unit(mesh);
        if sampled.is_err() {
            self.phase = TemporalLawPhase::Done;
        }
        sampled
    }

    fn unit(&mut self, mesh: &TriMesh) -> Result<bool, WaveError> {
        let base = self.base.clone();
        let authored = self.model.as_model();
        match self.phase {
            TemporalLawPhase::Primary(start) => {
                let contributions = base.primary_contributions();
                let end = (start + TEMPORAL_SITES_PER_STEP).min(contributions.len());
                for contribution in &contributions[start..end] {
                    let triangle = mesh.triangles.get(contribution.element as usize).ok_or(
                        WaveError::InvalidMesh("a canonical contribution has no element"),
                    )?;
                    let point = base.node_points()[contribution.node as usize];
                    let sample = temporal_material_sample(authored, triangle.region, point, true)?;
                    self.has_temporal_laws |= sample.coefficient.law.drive != TimeDriveValues::None
                        || sample.coefficient.law.alternate.is_some()
                        || sample.loss.law.drive != TimeDriveValues::None;
                    self.used_materials.insert(sample.coefficient.material);
                    self.primary.push(
                        TemporalPrimarySample {
                            coefficient: sample.coefficient,
                            loss: sample.loss,
                            restoring: sample.restoring,
                        },
                        &mut self.last_record,
                    )?;
                }
                self.phase = if end < contributions.len() {
                    TemporalLawPhase::Primary(end)
                } else {
                    self.last_record.clear();
                    TemporalLawPhase::Complementary(0)
                };
            }
            TemporalLawPhase::Complementary(start) => {
                let samples = base.constitutive_samples();
                let end = (start + TEMPORAL_SITES_PER_STEP).min(samples.len());
                for sample in &samples[start..end] {
                    let triangle = mesh
                        .triangles
                        .get(sample.element as usize)
                        .ok_or(WaveError::InvalidMesh("a canonical sample has no element"))?;
                    let temporal =
                        temporal_material_sample(authored, triangle.region, sample.point, false)?;
                    if let Some(material) = authored.material(temporal.coefficient.material) {
                        self.element_short_wave[sample.element as usize] = material.short_wave_loss;
                    }
                    self.has_temporal_laws |= temporal.coefficient.law.drive
                        != TimeDriveValues::None
                        || temporal.coefficient.law.alternate.is_some()
                        || temporal.loss.law.drive != TimeDriveValues::None;
                    self.used_materials.insert(temporal.coefficient.material);
                    self.complementary.push(
                        TemporalComplementarySample {
                            coefficient: temporal.coefficient,
                            loss: temporal.loss,
                        },
                        &mut self.last_record,
                    )?;
                }
                self.phase = if end < samples.len() {
                    TemporalLawPhase::Complementary(end)
                } else {
                    TemporalLawPhase::Reach
                };
            }
            TemporalLawPhase::Reach
            | TemporalLawPhase::Recovery
            | TemporalLawPhase::Finish
            | TemporalLawPhase::Done => {}
        }
        Ok(self.phase == TemporalLawPhase::Reach)
    }

    /// The sampled sites, moved into the tail that bounds them.
    fn tail(&mut self) -> TemporalTail {
        TemporalTail {
            base: self.base.clone(),
            model: self.model.clone(),
            primary: std::mem::replace(&mut self.primary, TemporalSites::with_capacity(0)),
            complementary: std::mem::replace(
                &mut self.complementary,
                TemporalSites::with_capacity(0),
            ),
            used_materials: std::mem::take(&mut self.used_materials),
            element_short_wave: std::mem::take(&mut self.element_short_wave),
            has_temporal_laws: self.has_temporal_laws,
        }
    }
}

/// What a temporal operator's tail reads, owned, so that it can run a unit
/// at a time: the sites the work sampled and the base they sit on.
struct TemporalTail {
    base: Arc<CanonicalWaveOperator>,
    model: OwnedTopologyWaveModel,
    primary: TemporalSites<TemporalPrimarySample>,
    complementary: TemporalSites<TemporalComplementarySample>,
    used_materials: BTreeSet<MaterialId>,
    element_short_wave: Vec<f64>,
    has_temporal_laws: bool,
}

/// The stages [`TemporalTail::run`] passes, which its job reports.
const TAIL_REACH: u8 = 0;
const TAIL_RECOVERY: u8 = 1;
const TAIL_FINISH: u8 = 2;

impl TemporalTail {
    /// The grid filter's reach, the recovery, then the bounds, the short-wave
    /// viscosity and the operator. Until 2026-12-05 these were a step each,
    /// 19 to 20, 5 to 6 and 13.6 to 37.5 ms at 87,000 nodes on the M1 Max.
    async fn run(
        self,
        mesh: &TriMesh,
        quadratic: &QuadraticWaveOperator,
        stage: &AtomicU8,
        pace: &Pace,
    ) -> Result<CanonicalTemporalWaveOperator, WaveError> {
        let TemporalTail {
            base,
            model,
            primary,
            complementary,
            used_materials,
            element_short_wave,
            has_temporal_laws,
        } = self;
        stage.store(TAIL_REACH, Ordering::Relaxed);
        let trajectory =
            has_temporal_laws || any_field_law(&primary, &complementary) || any_restoring(&primary);
        pace.tick(primary.len() + complementary.len()).await;
        let grid_filter_reach = if trajectory {
            trajectory_grid_filter_reach(&base, &primary, &complementary, pace).await?
        } else {
            base.grid_filter_reach().to_vec()
        };
        stage.store(TAIL_RECOVERY, Ordering::Relaxed);
        let recovery = ComplementaryRecovery::new_paced(
            mesh,
            base.element_nodes(),
            base.degrees_of_freedom(),
            model.as_model(),
            pace,
        )
        .await?;
        stage.store(TAIL_FINISH, Ordering::Relaxed);
        let authored = model.as_model();
        let has_field_laws = any_field_law(&primary, &complementary);
        let has_complementary_field_laws = complementary
            .iter()
            .any(|sample| sample.coefficient.law.field != FieldLawValues::Linear);
        pace.tick(primary.len() + complementary.len()).await;
        let (node_contribution_offsets, node_contributions) = if has_field_laws {
            nonlinear_admission(&base, &primary, &complementary, authored, pace).await?;
            group_by_node(
                base.primary_contributions(),
                base.degrees_of_freedom(),
                pace,
            )
            .await
        } else {
            (Vec::new(), Vec::new())
        };
        let initial_runtime = CanonicalMaterialRuntimeState::authored(
            authored
                .materials
                .iter()
                .filter(|material| used_materials.contains(&material.id))
                .cloned(),
        )?;
        let has_loss = primary.iter().any(|sample| sample.loss.base_rate != 0.0)
            || complementary
                .iter()
                .any(|sample| sample.loss.base_rate != 0.0);
        pace.tick(primary.len() + complementary.len()).await;
        // Each site's tangent range is a law's evaluation: the two scans took
        // 3.9 to 4 ms in one unit at 87,000 nodes on the M1 Max (2026-12-06).
        let mut minimum_primary_factor = f64::INFINITY;
        for sample in primary.iter() {
            if let Some(range) = sample.coefficient.law.tangent_range() {
                minimum_primary_factor = minimum_primary_factor.min(range.0);
            }
            pace.tick(8).await;
        }
        let mut minimum_complementary_factor = f64::INFINITY;
        for sample in complementary.iter() {
            if let Some(range) = sample.coefficient.law.tangent_range() {
                minimum_complementary_factor = minimum_complementary_factor.min(range.0);
            }
            pace.tick(8).await;
        }
        // A row with no samples leaves the other to set the bound alone.
        let primary_floor = if minimum_primary_factor.is_finite() {
            minimum_primary_factor
        } else {
            1.0
        };
        let complementary_floor = if minimum_complementary_factor.is_finite() {
            minimum_complementary_factor
        } else {
            1.0
        };
        let maximum_time_step = base.maximum_time_step()
            * (minimum_primary_factor * minimum_complementary_factor).sqrt();
        // Gate O: Verlet on `M⁻¹K + V″` is stable for `h²(λ + V″)/4 ≤ 1`.
        // The restoring force uses the authored mass while the step divides by
        // the mass in force, so its curvature is scaled by the lowest mass
        // factor the trajectory reaches.
        let has_restoring = any_restoring(&primary);
        let has_nonlinear_restoring = primary.iter().any(|sample| !sample.restoring.is_linear());
        let has_active_loss = primary
            .iter()
            .any(|sample| matches!(sample.loss.law.rate, RateLawValues::VanDerPol { .. }));
        let has_short_wave_loss = element_short_wave.iter().any(|alpha| *alpha > 0.0);
        let restoring_curvature = primary
            .iter()
            .map(|sample| sample.restoring.curvature_bound())
            .fold(0.0_f64, f64::max)
            / primary_floor_of(minimum_primary_factor);
        pace.tick(4 * primary.len() + element_short_wave.len())
            .await;
        let maximum_time_step = if restoring_curvature > 0.0 {
            1.0 / (1.0 / (maximum_time_step * maximum_time_step) + 0.25 * restoring_curvature)
                .sqrt()
        } else {
            maximum_time_step
        };
        // Node by node, the same minima leave a driven region that stays
        // slower than its surroundings, even at its drive's lowest, out of the
        // ceiling, where the global form above lowers every node by the
        // weakest factor anywhere. Both bound every instant, so the step
        // takes the longer.
        let maximum_time_step = if has_temporal_laws || has_field_laws || has_restoring {
            match per_node_eigenvalue_bound(&base, quadratic, &primary, &complementary, pace)
                .await?
            {
                Some(bound) => maximum_time_step.max(2.0 / bound.sqrt()),
                None => maximum_time_step,
            }
        } else {
            maximum_time_step
        };
        if !maximum_time_step.is_finite() || maximum_time_step <= 0.0 {
            return Err(WaveError::Unsupported(
                "a driven medium's coefficient trajectory leaves no usable timestep",
            ));
        }
        // This reference state deliberately covers only the freely evolving
        // bulk Poisson system. Open boundaries, imposed fields, sources,
        // losses and auxiliary memories keep their existing passive or
        // transactional compositions; they do not justify a global solve just
        // to attach a full-system symplectic label.
        // What the stepper can compose, and what the conservative-bulk claim
        // covers, are two different questions. Prescribed data and sources are
        // stepped exactly - each is an accounted exchange lane of its own - but
        // they put energy in and take it out, so the freely evolving Poisson
        // system is no longer the whole story and the bulk claim has to
        // exclude them. Loss, thin gaps, boundary damping and open boundaries
        // are excluded from both until each closes its own gate.
        // First-order outgoing is admitted here; it is a local damping term in
        // the kick and nothing more. The second-order boundary carries pole
        // currents of its own and stays refused until that state exists on
        // this path, as do thin gaps.
        // Thin gaps are admitted: a gap is a local spring with its own
        // displacement, which the specification calls a cheap exact local
        // split, and it carries its own stored energy into the balance.
        // Every boundary capability composes now, prescribed data on an
        // outgoing trace included. What is left in the bulk claim is the
        // absence of each, not the inability to run any.
        let open = base.outgoing_boundary().is_some();
        let ungapped = base.thin_gap_samples().is_empty();
        let undamped_boundary = base
            .first_order_boundary_damping()
            .iter()
            .all(|value| *value == 0.0);
        let undriven_boundary = quadratic.dirichlet_signals().iter().all(Option::is_none)
            && quadratic
                .normalized_neumann_weights()
                .iter()
                .flatten()
                .all(|weight| *weight == 0.0)
            && quadratic
                .face_neumann_loads()
                .iter()
                .flatten()
                .all(|load| load.normalized_weight == 0.0);
        let conservative_bulk_supported =
            !open && ungapped && undamped_boundary && !has_loss && undriven_boundary;
        pace.tick(4 * base.degrees_of_freedom()).await;
        let short_wave = if has_active_loss || has_short_wave_loss {
            let rows = if has_field_laws {
                let masses = trajectory_masses(&base, &primary, pace).await;
                Some(
                    trajectory_stiffness_rows(&base, quadratic, &masses, &complementary, pace)
                        .await?,
                )
            } else {
                None
            };
            short_wave_viscosity_paced(
                &base,
                quadratic,
                &primary,
                &element_short_wave,
                maximum_time_step,
                rows.as_deref(),
                pace,
            )
            .await?
        } else {
            Vec::new()
        };
        let active_nodes = if has_active_loss && has_short_wave_loss {
            active_nodes(&base, &primary, pace).await
        } else {
            Vec::new()
        };
        let short_wave_samples = short_wave
            .iter()
            .enumerate()
            .filter(|(_, value)| **value > 0.0)
            .map(|(index, _)| index as u32)
            .collect();
        pace.tick(short_wave.len()).await;
        Ok(CanonicalTemporalWaveOperator {
            base,
            primary,
            complementary,
            initial_runtime,
            has_temporal_laws,
            has_field_laws,
            has_complementary_field_laws,
            has_nonlinear_restoring,
            node_contribution_offsets,
            node_contributions,
            has_loss,
            conservative_bulk_supported,
            maximum_time_step,
            primary_floor,
            complementary_floor,
            has_restoring,
            has_active_loss,
            restoring_curvature,
            short_wave,
            short_wave_samples,
            active_nodes,
            grid_filter_reach,
            recovery,
        })
    }
}

/// Builds a [`CanonicalTemporalWaveOperator`] over its base across frames,
/// as [`CanonicalTemporalWaveOperator::from_base`] does in one call. It owns
/// both discretizations, so a preparation can hold it while the document
/// keeps changing.
pub struct CanonicalTemporalAssemblyJob {
    mesh: Arc<TriMesh>,
    quadratic: Arc<QuadraticWaveOperator>,
    work: TemporalLawWork,
    /// The reach, the recovery and the bounds, run a unit at a time once the
    /// laws are sampled, and the stage they have reached.
    tail: Option<Stepped<Result<CanonicalTemporalWaveOperator, WaveError>>>,
    stage: Arc<AtomicU8>,
}

impl CanonicalTemporalAssemblyJob {
    pub fn new(
        base: Arc<CanonicalWaveOperator>,
        mesh: Arc<TriMesh>,
        quadratic: Arc<QuadraticWaveOperator>,
        model: TopologyWaveModel<'_>,
    ) -> Self {
        Self {
            mesh,
            quadratic,
            work: TemporalLawWork::new(base, model),
            tail: None,
            stage: Arc::new(AtomicU8::new(TAIL_REACH)),
        }
    }

    pub fn phase(&self) -> &'static str {
        if self.tail.is_none() {
            return self.work.phase.label();
        }
        match self.stage.load(Ordering::Relaxed) {
            TAIL_REACH => TemporalLawPhase::Reach,
            TAIL_RECOVERY => TemporalLawPhase::Recovery,
            _ => TemporalLawPhase::Finish,
        }
        .label()
    }

    /// Runs up to `budget` steps. `Some` carries the operator or the first
    /// error, after which the job is spent.
    pub fn advance(
        &mut self,
        budget: usize,
    ) -> Option<Result<CanonicalTemporalWaveOperator, WaveError>> {
        for _ in 0..budget {
            if let Some(tail) = &mut self.tail {
                if let Some(result) = tail.step() {
                    self.tail = None;
                    self.work.phase = TemporalLawPhase::Done;
                    return Some(result);
                }
                continue;
            }
            if self.work.phase == TemporalLawPhase::Done {
                return None;
            }
            match self.work.sample(&self.mesh) {
                Err(error) => return Some(Err(error)),
                Ok(false) => {}
                Ok(true) => {
                    let tail = self.work.tail();
                    let (mesh, quadratic) = (self.mesh.clone(), self.quadratic.clone());
                    let stage = self.stage.clone();
                    self.tail = Some(Stepped::new(async move {
                        let pace = Pace::default();
                        tail.run(&mesh, &quadratic, &stage, &pace).await
                    }));
                }
            }
        }
        None
    }
}

impl CanonicalTemporalWaveOperator {
    pub fn compile(
        mesh: &TriMesh,
        quadratic: &QuadraticWaveOperator,
        model: TopologyWaveModel<'_>,
        constitutive_revision: u64,
    ) -> Result<Self, WaveError> {
        let mut stripped = model.to_owned();
        strip_temporal_laws(&mut stripped.materials);
        let base = CanonicalWaveOperator::compile(
            mesh,
            quadratic,
            stripped.as_model(),
            constitutive_revision,
        )?;
        Self::from_base(Arc::new(base), mesh, quadratic, model)
    }

    /// The law samples alone, over a base someone else has already compiled.
    ///
    /// The base must come from this model with its temporal laws stripped,
    /// which is what [`Self::compile`] does before calling this. An
    /// application whose assembly is incremental builds that base through its
    /// own resumable job and would otherwise compile it twice: once for the
    /// solver and once inside here. Everything this adds is per-sample law
    /// evaluation with no linear algebra, so it is cheap next to the assembly
    /// it reuses.
    ///
    /// Splitting it out is also what lets an application hold a law-carrying
    /// document at all. The fixed compiler refuses one - that is the gate
    /// stopping a law from being executed as a static medium - so the stripped
    /// model is not an optimization there, it is the only thing that compiles.
    pub fn from_base(
        base: Arc<CanonicalWaveOperator>,
        mesh: &TriMesh,
        quadratic: &QuadraticWaveOperator,
        model: TopologyWaveModel<'_>,
    ) -> Result<Self, WaveError> {
        let mut work = TemporalLawWork::new(base, model);
        while !work.sample(mesh)? {}
        finish(work.tail().run(
            mesh,
            quadratic,
            &AtomicU8::new(TAIL_REACH),
            &Pace::default(),
        ))
    }

    /// Each complementary sample's short-wave viscosity `τ`, in sample order;
    /// empty when no self-oscillating law or short-wave loss acts.
    pub fn short_wave_viscosity(&self) -> &[f64] {
        &self.short_wave
    }

    /// The short-wave force `Cᵀ W v(τ η C u)` of a primary field, over the
    /// samples with a viscosity alone: a viscous stress on the field's
    /// gradient, with `v` the complementary map in force at `time`. `None`
    /// when no self-oscillating law or short-wave loss acts.
    fn short_wave_force(
        &self,
        primary_field: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Option<Vec<f64>>, WaveError> {
        if self.short_wave_samples.is_empty() {
            return Ok(None);
        }
        let orientation = self.base.orientation();
        let mut force = vec![0.0; self.base.degrees_of_freedom()];
        for index in &self.short_wave_samples {
            let index = *index as usize;
            let sample = &self.base.constitutive_samples()[index];
            let nodes = self.base.element_nodes()[index / 6];
            // The drift's gradient, in the drift's difference form.
            let reference = primary_field[nodes[0] as usize];
            let mut curl = Point2::default();
            for (node, shape_curl) in nodes[1..].iter().zip(&sample.curls()[1..]) {
                curl = curl
                    + *shape_curl * stable_difference(primary_field[*node as usize], reference);
            }
            let stress = curl * (orientation * self.short_wave[index]);
            let factor =
                coefficient_factor(self.complementary.at(index).coefficient, time, runtime)?;
            let field = sample.complementary_inverse.apply(stress) / factor;
            for (node, shape_curl) in nodes.iter().zip(sample.curls()) {
                force[*node as usize] +=
                    orientation * sample.integration_weight * shape_curl.dot(field);
            }
        }
        validate_finite(&force)?;
        Ok(Some(force))
    }

    /// Whether a self-oscillating law or a short-wave loss gives the
    /// generation a short-wave viscosity.
    fn has_short_wave(&self) -> bool {
        !self.short_wave_samples.is_empty()
    }

    /// The nodes whose flux the short-wave force moves. A prescribed node
    /// holds its pin and an outgoing trace node is the wall's, as on the
    /// device, where both are stepped outside the bulk kick.
    fn short_wave_moved(&self, forcing: &CanonicalForcing) -> Vec<bool> {
        let mut moved = forcing
            .prescribed()
            .iter()
            .map(|signal| signal.is_none())
            .collect::<Vec<_>>();
        if let Some(boundary) = self.base.outgoing_boundary() {
            for node in boundary.trace_nodes() {
                moved[*node as usize] = false;
            }
        }
        moved
    }

    /// Whether the generation carries a restoring law (Gate O).
    pub fn has_restoring(&self) -> bool {
        self.has_restoring
    }

    /// Each node's rate as `β + α u²`, mass-weighted over its contributions
    /// at `time`, with the mass it is weighed by: a constant channel adds its
    /// rate to `β`; a van der Pol one `−base` to `β` and `base/a²` to `α`.
    fn active_loss_coefficients(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<ActiveLossCoefficients, WaveError> {
        let count = self.base.degrees_of_freedom();
        let (mut mass, mut beta, mut alpha) =
            (vec![0.0; count], vec![0.0; count], vec![0.0; count]);
        for (contribution, sample) in self
            .base
            .primary_contributions()
            .iter()
            .zip(self.primary.iter())
        {
            let share = contribution.geometric_weight
                * contribution.reference_coefficient
                * coefficient_factor(sample.coefficient, time, runtime)?;
            let node = contribution.node as usize;
            mass[node] += share;
            match sample.loss.law.rate {
                RateLawValues::VanDerPol { threshold, .. } => {
                    beta[node] -= share * sample.loss.base_rate;
                    alpha[node] += share * sample.loss.base_rate / (threshold * threshold);
                }
                _ => beta[node] += share * loss_rate(sample.loss, time, runtime)?,
            }
        }
        validate_positive(&mass)?;
        for node in 0..count {
            beta[node] /= mass[node];
            alpha[node] /= mass[node];
        }
        Ok((beta, alpha, mass))
    }

    /// `R_i(r) = Σ_c m₀_c V_c′(r_i)`: each contribution's restoring force on
    /// the integrated field, at its authored lumped mass. A node past a law's
    /// declared amplitude bound refuses the step, as a field law's inverse
    /// does; nothing is clipped.
    fn restoring_force(&self, integrated: &[f64]) -> Result<Vec<f64>, WaveError> {
        let mut force = vec![0.0; self.base.degrees_of_freedom()];
        if !self.has_restoring {
            return Ok(force);
        }
        for index in 0..self.primary_sites() {
            self.add_restoring_force_at(index, integrated, &mut force)?;
        }
        validate_finite(&force)?;
        Ok(force)
    }

    /// [`Self::restoring_force`], stopping between contributions on `pace`.
    async fn restoring_force_paced(
        &self,
        integrated: &[f64],
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        let mut force = vec![0.0; self.base.degrees_of_freedom()];
        if !self.has_restoring {
            return Ok(force);
        }
        for index in 0..self.primary_sites() {
            self.add_restoring_force_at(index, integrated, &mut force)?;
            pace.tick(PACED_ITEMS.primary_contribution).await;
        }
        validate_finite(&force)?;
        Ok(force)
    }

    /// The primary contribution `index`'s restoring force on `integrated`,
    /// added at its node.
    fn add_restoring_force_at(
        &self,
        index: usize,
        integrated: &[f64],
        force: &mut [f64],
    ) -> Result<(), WaveError> {
        let sample = self.primary.at(index);
        if sample.restoring.is_none() {
            return Ok(());
        }
        let contribution = &self.base.primary_contributions()[index];
        let node = contribution.node as usize;
        let r = integrated[node];
        if sample
            .restoring
            .amplitude_bound()
            .is_some_and(|bound| r.abs() > bound)
        {
            return Err(WaveError::Unsupported(
                "the integrated field passed its restoring law's amplitude bound",
            ));
        }
        let mass = contribution.geometric_weight * contribution.reference_coefficient;
        force[node] += mass * sample.restoring.slope(r);
        Ok(())
    }

    /// `Σ_i Σ_c m₀_c V_c(r_i)`, the restoring store: the part of the energy
    /// the integrated field holds (Gate O), zero without a restoring law.
    pub fn restoring_energy(&self, integrated: &[f64]) -> f64 {
        if !self.has_restoring {
            return 0.0;
        }
        self.base
            .primary_contributions()
            .iter()
            .zip(self.primary.iter())
            .map(|(contribution, sample)| {
                contribution.geometric_weight
                    * contribution.reference_coefficient
                    * sample
                        .restoring
                        .potential(integrated[contribution.node as usize])
            })
            .sum()
    }

    /// The timestep ceiling and what lowers it below the fixed medium's.
    pub fn time_step_bound(&self) -> CanonicalTimeStepBound {
        CanonicalTimeStepBound {
            fixed: self.base.maximum_time_step(),
            trajectory: self.maximum_time_step,
            primary_floor: self.primary_floor,
            complementary_floor: self.complementary_floor,
            restoring_curvature: self.restoring_curvature,
        }
    }

    /// Each field-dependent material's peak response at the given fluxes,
    /// read through the maps the solver inverts: the nodal field for the
    /// primary row, each sample's complementary field for the other. Materials
    /// without a field law are left out.
    pub fn nonlinear_strength(
        &self,
        primary_flux: &[f64],
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<CanonicalNonlinearStrength>, WaveError> {
        let mut strengths: Vec<CanonicalNonlinearStrength> = Vec::new();
        fn slot(
            strengths: &mut Vec<CanonicalNonlinearStrength>,
            material: MaterialId,
        ) -> &mut CanonicalNonlinearStrength {
            let index = match strengths
                .iter()
                .position(|found| found.material == material)
            {
                Some(index) => index,
                None => {
                    strengths.push(CanonicalNonlinearStrength {
                        material,
                        primary: 0.0,
                        complementary: 0.0,
                    });
                    strengths.len() - 1
                }
            };
            &mut strengths[index]
        }
        if !self.has_field_laws {
            return Ok(Vec::new());
        }
        let field = self.primary_field_at(primary_flux, time, runtime)?;
        for (node, value) in field.iter().enumerate() {
            for index in &self.node_contributions[self.primary_range(node)] {
                let coefficient = self.primary.at(*index as usize).coefficient;
                if coefficient.law.field == FieldLawValues::Linear {
                    continue;
                }
                let response = coefficient.law.field_departure(value.abs());
                let found = slot(&mut strengths, coefficient.material);
                if response.abs() > found.primary.abs() {
                    found.primary = response;
                }
            }
        }
        let fields = self.complementary_field_at(complementary_flux, time, runtime)?;
        for (sample, value) in self.complementary.iter().zip(&fields) {
            let coefficient = sample.coefficient;
            if coefficient.law.field == FieldLawValues::Linear {
                continue;
            }
            let response = coefficient.law.field_departure(value.norm());
            let found = slot(&mut strengths, coefficient.material);
            if response.abs() > found.complementary.abs() {
                found.complementary = response;
            }
        }
        Ok(strengths)
    }

    pub fn base(&self) -> &CanonicalWaveOperator {
        &self.base
    }

    /// The media and vertex stars point readings are fitted over, laws told
    /// apart.
    pub fn recovery(&self) -> &ComplementaryRecovery {
        &self.recovery
    }

    pub fn initial_runtime(&self) -> CanonicalMaterialRuntimeState {
        self.initial_runtime.clone()
    }

    pub fn has_temporal_laws(&self) -> bool {
        self.has_temporal_laws
    }

    pub fn has_loss(&self) -> bool {
        self.has_loss
    }

    /// Whether any coefficient follows its own field, so that the maps are
    /// inverted by the bracketed solve. The device does not execute such a
    /// generation yet.
    pub fn has_field_laws(&self) -> bool {
        self.has_field_laws
    }

    /// Where this generation's fourth-order step puts its correction: in the
    /// kicks beside a stiffness-side field law or a restoring law whose
    /// stiffness follows `r`, in the drift otherwise. The drift form reads
    /// `V″(r)` at the step's start, so beside sine-Gordon or φ⁴ a step back
    /// read it at the other end: one step there and back missed by 4e-10,
    /// and a φ⁴ scene's energy rose by 9e-3 over 8192 steps (found by
    /// IV-07, 2026-11-02).
    pub fn fourth_order_form(&self) -> FourthOrderForm {
        if self.has_complementary_field_laws || self.has_nonlinear_restoring {
            FourthOrderForm::Kick
        } else {
            FourthOrderForm::Drift
        }
    }

    /// Whether the exact kick/drift bulk split can run without composing any
    /// lossy, forced, prescribed-boundary, or auxiliary subsystem.
    pub fn conservative_bulk_supported(&self) -> bool {
        self.conservative_bulk_supported
    }

    /// Conservative spatial CFL bound over the entire authored coefficient
    /// trajectory. Resolving a temporal carrier is a separate admission gate.
    pub fn maximum_time_step(&self) -> f64 {
        self.maximum_time_step
    }

    /// The grid filter's reach `1/Λ̃` at each node, holding at every instant
    /// of the trajectory; see [`trajectory_grid_filter_reach`].
    pub fn grid_filter_reach(&self) -> &[f64] {
        &self.grid_filter_reach
    }

    /// The same generation with its filter reach replaced, so a test can hold
    /// two generations' filters to one bound and compare their maps alone.
    #[cfg(test)]
    fn with_grid_filter_reach(mut self, reach: Vec<f64>) -> Self {
        self.grid_filter_reach = reach;
        self
    }

    /// The step a caller should actually take: the production integrator's
    /// share of the bound, [`CanonicalIntegrator::recommended`], carried onto
    /// the trajectory bound, or [`FIELD_LAW_STEP_SHARE`] beside a field law.
    ///
    /// A driven generation's ceiling is the tighter of the two, because the
    /// bound covers every phase the coefficients reach rather than one set of
    /// them. That is where a drive's cost lands: measured on the GPU core it
    /// is free per step and about `1.23x` per simulated second, and this is
    /// the factor.
    pub fn recommended_time_step(&self) -> f64 {
        let share = if self.has_field_laws {
            FIELD_LAW_STEP_SHARE
        } else {
            CanonicalIntegrator::default().recommended()
        };
        let base = self.base.maximum_time_step();
        if base > 0.0 {
            share * base * (self.maximum_time_step / base)
        } else {
            self.maximum_time_step
        }
    }

    pub fn primary_coefficient_samples(
        &self,
    ) -> impl ExactSizeIterator<Item = CanonicalTemporalCoefficientSample> + '_ {
        self.primary.iter().map(|sample| sample.coefficient.into())
    }

    pub fn complementary_coefficient_samples(
        &self,
    ) -> impl ExactSizeIterator<Item = CanonicalTemporalCoefficientSample> + '_ {
        self.complementary
            .iter()
            .map(|sample| sample.coefficient.into())
    }

    /// One primary contribution's coefficient, by its contribution index.
    pub fn primary_coefficient_sample(
        &self,
        contribution: usize,
    ) -> Option<CanonicalTemporalCoefficientSample> {
        (contribution < self.primary.len())
            .then(|| self.primary.at(contribution).coefficient.into())
    }

    /// One primary contribution's loss, by its contribution index.
    pub fn primary_loss_sample(&self, contribution: usize) -> Option<CanonicalTemporalLossSample> {
        (contribution < self.primary.len()).then(|| self.primary.at(contribution).loss.into())
    }

    /// One primary contribution's restoring law, by its contribution index.
    pub fn primary_restoring_sample(
        &self,
        contribution: usize,
    ) -> Option<crate::RestoringLawValues> {
        (contribution < self.primary.len()).then(|| self.primary.at(contribution).restoring)
    }

    /// Each primary contribution's loss, in contribution order.
    pub fn primary_loss_samples(
        &self,
    ) -> impl ExactSizeIterator<Item = CanonicalTemporalLossSample> + '_ {
        self.primary.iter().map(|sample| sample.loss.into())
    }

    /// Each primary contribution's restoring law on the integrated field,
    /// in contribution order. Its force is weighed by the contribution's
    /// authored lumped mass, `geometric_weight · reference_coefficient`.
    pub fn primary_restoring_samples(
        &self,
    ) -> impl ExactSizeIterator<Item = crate::RestoringLawValues> + '_ {
        self.primary.iter().map(|sample| sample.restoring)
    }

    /// Each complementary sample's loss, in sample order.
    pub fn complementary_loss_samples(
        &self,
    ) -> impl ExactSizeIterator<Item = CanonicalTemporalLossSample> + '_ {
        self.complementary.iter().map(|sample| sample.loss.into())
    }

    pub fn primary_mass_at(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<f64>, WaveError> {
        self.primary_mass_and_rate_at(time, runtime)
            .map(|(mass, _)| mass)
    }

    pub fn primary_mass_and_rate_at(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(Vec<f64>, Vec<f64>), WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return Ok((
                self.base.primary_mass().to_vec(),
                vec![0.0; self.base.degrees_of_freedom()],
            ));
        }
        let mut mass = vec![0.0; self.base.degrees_of_freedom()];
        let mut rate = vec![0.0; self.base.degrees_of_freedom()];
        for index in 0..self.primary_sites() {
            self.add_primary_mass(index, time, runtime, &mut mass, &mut rate)?;
        }
        validate_positive(&mass)?;
        validate_finite(&rate)?;
        Ok((mass, rate))
    }

    /// [`Self::primary_mass_and_rate_at`]'s mass, stopping between
    /// contributions on `pace`.
    async fn primary_mass_at_paced(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return Ok(self.base.primary_mass().to_vec());
        }
        let mut mass = vec![0.0; self.base.degrees_of_freedom()];
        let mut rate = vec![0.0; self.base.degrees_of_freedom()];
        for index in 0..self.primary_sites() {
            self.add_primary_mass(index, time, runtime, &mut mass, &mut rate)?;
            pace.tick(PACED_ITEMS.primary_contribution).await;
        }
        validate_positive(&mass)?;
        validate_finite(&rate)?;
        Ok(mass)
    }

    /// One primary contribution's mass and its rate at `time`, added at its
    /// node.
    fn add_primary_mass(
        &self,
        index: usize,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        mass: &mut [f64],
        rate: &mut [f64],
    ) -> Result<(), WaveError> {
        let contribution = &self.base.primary_contributions()[index];
        let temporal = self.primary.at(index);
        let (factor, factor_rate) =
            coefficient_factor_and_rate(temporal.coefficient, time, runtime)?;
        let reference = contribution.geometric_weight * contribution.reference_coefficient;
        mass[contribution.node as usize] += reference * factor;
        rate[contribution.node as usize] += reference * factor_rate;
        Ok(())
    }

    pub fn primary_field_at(
        &self,
        primary_flux: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<f64>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.primary_field(primary_flux);
        }
        if primary_flux.len() != self.base.degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.degrees_of_freedom(),
                actual: primary_flux.len(),
            });
        }
        if self.has_field_laws {
            let (terms, _) = self.primary_terms_at(time, runtime)?;
            let field = primary_flux
                .iter()
                .enumerate()
                .map(|(node, flux)| self.primary_inverse(&terms, node, *flux, runtime))
                .collect::<Result<Vec<_>, _>>()?;
            validate_finite(&field)?;
            return Ok(field);
        }
        let mass = self.primary_mass_at(time, runtime)?;
        let field = primary_flux
            .iter()
            .zip(mass)
            .map(|(flux, mass)| flux / mass)
            .collect::<Vec<_>>();
        validate_finite(&field)?;
        Ok(field)
    }

    /// [`Self::primary_field_at`], stopping between nodes and contributions
    /// on `pace`. A field-law medium's took 17 to 19 ms at 87k nodes on the
    /// M1 Max in one piece (2026-12-18).
    pub async fn primary_field_at_paced(
        &self,
        primary_flux: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.primary_field(primary_flux);
        }
        if primary_flux.len() != self.base.degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.degrees_of_freedom(),
                actual: primary_flux.len(),
            });
        }
        if self.has_field_laws {
            let terms = self.primary_terms_at_paced(time, runtime, pace).await?;
            let mut field = Vec::with_capacity(primary_flux.len());
            for (node, flux) in primary_flux.iter().enumerate() {
                field.push(self.primary_inverse(&terms, node, *flux, runtime)?);
                pace.tick(PACED_ITEMS.primary_inverse).await;
            }
            validate_finite(&field)?;
            return Ok(field);
        }
        let mass = self.primary_mass_at_paced(time, runtime, pace).await?;
        let field = primary_flux
            .iter()
            .zip(mass)
            .map(|(flux, mass)| flux / mass)
            .collect::<Vec<_>>();
        validate_finite(&field)?;
        Ok(field)
    }

    /// Every primary contribution's constitutive term at `time`, in the
    /// node-grouped order of `node_contributions`, with each coefficient's
    /// explicit time derivative beside it.
    fn primary_terms_at(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(Vec<ConstitutiveTerm>, Vec<f64>), WaveError> {
        let mut terms = Vec::with_capacity(self.node_contributions.len());
        let mut rates = Vec::with_capacity(self.node_contributions.len());
        for index in &self.node_contributions {
            let (term, rate) = self.primary_term_at(*index as usize, time, runtime)?;
            terms.push(term);
            rates.push(rate);
        }
        Ok((terms, rates))
    }

    /// [`Self::primary_terms_at`]'s terms, stopping between contributions on
    /// `pace`.
    async fn primary_terms_at_paced(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<ConstitutiveTerm>, WaveError> {
        let mut terms = Vec::with_capacity(self.node_contributions.len());
        for index in &self.node_contributions {
            terms.push(self.primary_term_at(*index as usize, time, runtime)?.0);
            pace.tick(PACED_ITEMS.primary_term).await;
        }
        Ok(terms)
    }

    /// The constitutive term of the primary contribution `index` at `time`,
    /// with its coefficient's time derivative.
    fn primary_term_at(
        &self,
        index: usize,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(ConstitutiveTerm, f64), WaveError> {
        let contribution = &self.base.primary_contributions()[index];
        let temporal = self.primary.at(index);
        let (factor, factor_rate) =
            coefficient_factor_and_rate(temporal.coefficient, time, runtime)?;
        let reference = contribution.geometric_weight * contribution.reference_coefficient;
        Ok((
            ConstitutiveTerm {
                coefficient: reference * factor,
                law: temporal.coefficient.law.field,
            },
            reference * factor_rate,
        ))
    }

    fn primary_range(&self, node: usize) -> std::ops::Range<usize> {
        self.node_contribution_offsets[node]..self.node_contribution_offsets[node + 1]
    }

    /// The field at one node from its flux, through the node's assembled map.
    fn primary_inverse(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        flux: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        let range = self.primary_range(node);
        let site = ConstitutiveSite::new(&terms[range.clone()]);
        signed_inverse(site, flux).map_err(|error| {
            let contribution = self.node_contributions[range.start] as usize;
            let coefficient = self.primary.at(contribution).coefficient;
            inverse_error(error, coefficient, runtime)
        })
    }

    /// The flux a node holds at `field`, and the energy it stores there: the
    /// forward map a prescribed value or a field pulse is written through.
    ///
    /// A field past a declared amplitude bound is refused, as the inverse
    /// refuses the flux that would hold it.
    fn primary_flux_and_energy_of_field(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        field: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        let range = self.primary_range(node);
        let site = ConstitutiveSite::new(&terms[range.clone()]);
        if !field.is_finite()
            || site
                .amplitude_bound()
                .is_some_and(|bound| field.abs() > bound)
        {
            let contribution = self.node_contributions[range.start] as usize;
            return Err(inverse_error(
                ConstitutiveInverseError::OutsideDomain,
                self.primary.at(contribution).coefficient,
                runtime,
            ));
        }
        let magnitude = site.value(field.abs());
        Ok((
            magnitude.copysign(field),
            site.energy(magnitude, field.abs()),
        ))
    }

    /// Energy stored at one node holding `flux`.
    fn primary_node_energy(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        flux: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        let field = self.primary_inverse(terms, node, flux, runtime)?;
        let site = ConstitutiveSite::new(&terms[self.primary_range(node)]);
        Ok(site.energy(flux.abs(), field.abs()))
    }

    /// The discrete gradient `ū = [T(new) − T(old)]/(new − old)` of one
    /// node's stored energy and its slope `dū/d new`.
    ///
    /// The quotient cancels as `new → old`, so below a relative separation
    /// of `1e-4` the mean of `U` over the interval is taken by four-point
    /// Gauss-Legendre instead. That is the same integral, to an error many
    /// orders below roundoff at that separation. The slope there is its limit,
    /// `1/(2P′)` at the midpoint.
    fn primary_discrete_gradient(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        old: f64,
        new: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        let site = ConstitutiveSite::new(&terms[self.primary_range(node)]);
        let separation = new - old;
        if separation.abs() > 1e-4 * old.abs().max(new.abs()) {
            let gradient = (self.primary_node_energy(terms, node, new, runtime)?
                - self.primary_node_energy(terms, node, old, runtime)?)
                / separation;
            let field = self.primary_inverse(terms, node, new, runtime)?;
            return Ok((gradient, (field - gradient) / separation));
        }
        const POINTS: [(f64, f64); 4] = [
            (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
            (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
        ];
        let middle = 0.5 * (old + new);
        let mut gradient = 0.0;
        for (point, weight) in POINTS {
            gradient += 0.5
                * weight
                * self.primary_inverse(terms, node, middle + 0.5 * point * separation, runtime)?;
        }
        let field = self.primary_inverse(terms, node, middle, runtime)?;
        Ok((gradient, 0.5 / site.tangent(field.abs())))
    }

    /// `U(Q)` at one node and its slope `dU/dQ = 1/P′(U)`.
    fn primary_field_and_slope(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        flux: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        let field = self.primary_inverse(terms, node, flux, runtime)?;
        let tangent = ConstitutiveSite::new(&terms[self.primary_range(node)]).tangent(field.abs());
        Ok((field, 1.0 / tangent))
    }

    /// `Q` solving `Q + τd·U(Q) = held` at one absorbing node: the trapezoid
    /// wall step's implicit half at a nonlinear site, on the field the half
    /// ends with. `f(Q)` rises with slope at least one, so every trial `x`
    /// brackets the root with `x − f(x)`.
    fn implicit_damped_site(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        held: f64,
        admittance: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        let residual = |flux: f64| -> Result<(f64, f64), WaveError> {
            let (field, slope) = self.primary_field_and_slope(terms, node, flux, runtime)?;
            Ok((flux + admittance * field - held, 1.0 + admittance * slope))
        };
        let mut flux = held;
        let (value, _) = residual(flux)?;
        let (mut low, mut high) = if value > 0.0 {
            (flux - value, flux)
        } else {
            (flux, flux - value)
        };
        let scale = held.abs().max(f64::MIN_POSITIVE);
        for _ in 0..100 {
            let (value, slope) = residual(flux)?;
            if value == 0.0 {
                return Ok(flux);
            }
            if value > 0.0 {
                high = high.min(flux);
            } else {
                low = low.max(flux);
            }
            let newton = flux - value / slope;
            let next = if newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            if (next - flux).abs() <= 1e-13 * scale.max(next.abs()) {
                return Ok(next);
            }
            flux = next;
        }
        Err(WaveError::Unsupported(
            "the nonlinear absorbing-wall kick did not converge",
        ))
    }

    /// `Q` solving `Q − old = impulse − τd·ū(old, Q)` at one absorbing node:
    /// the discrete-gradient first-order wall. `f(Q)` rises with slope at
    /// least one, so every trial `x` brackets the root with `x − f(x)`.
    fn damped_nonlinear_kick(
        &self,
        terms: &[ConstitutiveTerm],
        node: usize,
        old: f64,
        impulse: f64,
        admittance: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        let residual = |flux: f64| -> Result<(f64, f64), WaveError> {
            let (gradient, slope) =
                self.primary_discrete_gradient(terms, node, old, flux, runtime)?;
            Ok((
                flux - old - impulse + admittance * gradient,
                1.0 + admittance * slope,
            ))
        };
        let mut flux = old + impulse;
        let (value, _) = residual(flux)?;
        let (mut low, mut high) = if value > 0.0 {
            (flux - value, flux)
        } else {
            (flux, flux - value)
        };
        let scale = old.abs().max(impulse.abs()).max(f64::MIN_POSITIVE);
        for _ in 0..100 {
            let (value, slope) = residual(flux)?;
            if value == 0.0 {
                return Ok(flux);
            }
            if value > 0.0 {
                high = high.min(flux);
            } else {
                low = low.max(flux);
            }
            let newton = flux - value / slope;
            let next = if newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            if (next - flux).abs() <= 1e-13 * scale.max(next.abs()) {
                return Ok(next);
            }
            flux = next;
        }
        Err(WaveError::Unsupported(
            "the nonlinear absorbing-wall kick did not converge",
        ))
    }

    /// `∂U/∂Q = 1/P′(U)` at every node, for the field `field` already
    /// reconstructed from the flux.
    fn primary_tangent_inverse_at(
        &self,
        field: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<f64>, WaveError> {
        let (terms, _) = self.primary_terms_at(time, runtime)?;
        let tangent = field
            .iter()
            .enumerate()
            .map(|(node, field)| {
                1.0 / ConstitutiveSite::new(&terms[self.primary_range(node)]).tangent(field.abs())
            })
            .collect::<Vec<_>>();
        validate_positive(&tangent)?;
        Ok(tangent)
    }

    /// [`Self::primary_tangent_inverse_at`], stopping between contributions
    /// and nodes on `pace`.
    async fn primary_tangent_inverse_at_paced(
        &self,
        field: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        let terms = self.primary_terms_at_paced(time, runtime, pace).await?;
        let mut tangent = Vec::with_capacity(field.len());
        for (node, field) in field.iter().enumerate() {
            tangent.push(
                1.0 / ConstitutiveSite::new(&terms[self.primary_range(node)]).tangent(field.abs()),
            );
            pace.tick(PACED_ITEMS.primary_inverse).await;
        }
        validate_positive(&tangent)?;
        Ok(tangent)
    }

    /// `J_b = ∂v/∂b` at every sample and the current flux.
    ///
    /// For the radial map `|b| = c′ ḡ(r) r` it is
    /// `(r/|b|)(I − b̂b̂ᵀ) + b̂b̂ᵀ / (c′ (ḡ + rḡ′))`: the secant response across
    /// the field and the radial tangent along it. A linear sample's is its
    /// `J / factor`.
    fn complementary_tangents_at(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<SymmetricTensor2>, WaveError> {
        let mut tangents = Vec::with_capacity(complementary_flux.len());
        for (index, flux) in complementary_flux
            .iter()
            .enumerate()
            .take(self.complementary_sites())
        {
            tangents.push(self.complementary_tangent_at(index, *flux, time, runtime)?);
        }
        Ok(tangents)
    }

    /// [`Self::complementary_tangents_at`], stopping between samples on
    /// `pace`.
    async fn complementary_tangents_at_paced(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<SymmetricTensor2>, WaveError> {
        let mut tangents = Vec::with_capacity(complementary_flux.len());
        for (index, flux) in complementary_flux
            .iter()
            .enumerate()
            .take(self.complementary_sites())
        {
            tangents.push(self.complementary_tangent_at(index, *flux, time, runtime)?);
            pace.tick(PACED_ITEMS.complementary_tangent).await;
        }
        Ok(tangents)
    }

    /// The complementary samples that have both a base sample and laws:
    /// every one, in a well-formed operator.
    fn complementary_sites(&self) -> usize {
        self.base
            .complementary_degrees_of_freedom()
            .min(self.complementary.len())
    }

    /// `J_b` at the sample `index` holding `flux`.
    fn complementary_tangent_at(
        &self,
        index: usize,
        flux: Point2,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<SymmetricTensor2, WaveError> {
        let temporal = self.complementary.at(index);
        if temporal.coefficient.law.field == FieldLawValues::Linear {
            let factor = coefficient_factor(temporal.coefficient, time, runtime)?;
            let inverse = self.base.constitutive_samples()[index].complementary_inverse;
            return Ok(SymmetricTensor2::new(
                inverse.xx / factor,
                inverse.xy / factor,
                inverse.yy / factor,
            ));
        }
        let (term, _) = self.complementary_term_at(index, time, runtime)?;
        let terms = [term];
        let site = ConstitutiveSite::new(&terms);
        let magnitude = flux.norm();
        let radius = radial_inverse(term, flux, temporal.coefficient, runtime)?.norm();
        let radial = 1.0 / site.tangent(radius);
        if magnitude == 0.0 {
            return Ok(SymmetricTensor2::isotropic(radial));
        }
        let secant = radius / magnitude;
        let (x, y) = (flux.x / magnitude, flux.y / magnitude);
        Ok(SymmetricTensor2::new(
            secant + (radial - secant) * x * x,
            (radial - secant) * x * y,
            secant + (radial - secant) * y * y,
        ))
    }

    /// The physical complementary field at one sample holding `flux`.
    pub fn complementary_sample_field(
        &self,
        index: usize,
        flux: Point2,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Point2, WaveError> {
        let sample = self
            .base
            .constitutive_samples()
            .get(index)
            .ok_or(WaveError::InvalidState)?;
        let temporal = self.complementary.at(index).coefficient;
        if temporal.law.field == FieldLawValues::Linear {
            let factor = coefficient_factor(temporal, time, runtime)?;
            return Ok(sample.complementary_inverse.apply(flux) / factor);
        }
        let (term, _) = self.complementary_term_at(index, time, runtime)?;
        radial_inverse(term, flux, temporal, runtime)
    }

    /// Stored energy of one sample holding `flux`, weight included.
    fn complementary_sample_energy(
        &self,
        index: usize,
        flux: Point2,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        let sample = &self.base.constitutive_samples()[index];
        let temporal = self.complementary.at(index).coefficient;
        if temporal.law.field == FieldLawValues::Linear {
            let factor = coefficient_factor(temporal, time, runtime)?;
            return Ok(0.5
                * sample.integration_weight
                * flux.dot(sample.complementary_inverse.apply(flux))
                / factor);
        }
        let (term, _) = self.complementary_term_at(index, time, runtime)?;
        let radius = radial_inverse(term, flux, temporal, runtime)?.norm();
        let terms = [term];
        Ok(sample.integration_weight * ConstitutiveSite::new(&terms).energy(flux.norm(), radius))
    }

    /// One nonlinear complementary sample's map at `time`: the direct
    /// coefficient over the isotropic reference inverse, `|b| = (c/j)·ḡ(r)·r`,
    /// with that coefficient's time derivative.
    fn complementary_term_at(
        &self,
        index: usize,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(ConstitutiveTerm, f64), WaveError> {
        let temporal = self.complementary.at(index).coefficient;
        let (factor, factor_rate) = coefficient_factor_and_rate(temporal, time, runtime)?;
        let reference = self.base.constitutive_samples()[index]
            .complementary_inverse
            .xx;
        Ok((
            ConstitutiveTerm {
                coefficient: factor / reference,
                law: temporal.law.field,
            },
            factor_rate / reference,
        ))
    }

    pub fn complementary_field_at(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<Point2>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.complementary_field(complementary_flux);
        }
        if complementary_flux.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.complementary_degrees_of_freedom(),
                actual: complementary_flux.len(),
            });
        }
        let mut field = Vec::with_capacity(complementary_flux.len());
        for (index, flux) in complementary_flux
            .iter()
            .enumerate()
            .take(self.complementary_sites())
        {
            field.push(self.complementary_field_of(index, *flux, time, runtime)?);
        }
        if field.iter().all(|value| value.finite()) {
            Ok(field)
        } else {
            Err(WaveError::InvalidState)
        }
    }

    /// [`Self::complementary_field_at`], stopping between samples on `pace`.
    async fn complementary_field_at_paced(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<Point2>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.complementary_field(complementary_flux);
        }
        if complementary_flux.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.complementary_degrees_of_freedom(),
                actual: complementary_flux.len(),
            });
        }
        let mut field = Vec::with_capacity(complementary_flux.len());
        for (index, flux) in complementary_flux
            .iter()
            .enumerate()
            .take(self.complementary_sites())
        {
            field.push(self.complementary_field_of(index, *flux, time, runtime)?);
            pace.tick(PACED_ITEMS.complementary_field).await;
        }
        if field.iter().all(|value| value.finite()) {
            Ok(field)
        } else {
            Err(WaveError::InvalidState)
        }
    }

    /// The physical field at the sample `index` holding `flux`, unchecked.
    fn complementary_field_of(
        &self,
        index: usize,
        flux: Point2,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Point2, WaveError> {
        let temporal = self.complementary.at(index);
        if temporal.coefficient.law.field != FieldLawValues::Linear {
            let (term, _) = self.complementary_term_at(index, time, runtime)?;
            return radial_inverse(term, flux, temporal.coefficient, runtime);
        }
        let factor = coefficient_factor(temporal.coefficient, time, runtime)?;
        Ok(self.base.constitutive_samples()[index]
            .complementary_inverse
            .apply(flux)
            / factor)
    }

    pub fn force_at(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<Vec<f64>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.force(complementary_flux);
        }
        let fields = self.complementary_field_at(complementary_flux, time, runtime)?;
        self.gather_force(&fields)
    }

    /// [`Self::force_at`], stopping between samples on `pace`.
    async fn force_at_paced(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<Vec<f64>, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return self.base.force_paced(complementary_flux, pace).await;
        }
        let fields = self
            .complementary_field_at_paced(complementary_flux, time, runtime, pace)
            .await?;
        if fields.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::InvalidState);
        }
        let mut force = vec![0.0; self.base.degrees_of_freedom()];
        for (sample_index, field) in fields.iter().copied().enumerate() {
            self.gather_sample_force(sample_index, field, &mut force);
            pace.tick(PACED_ITEMS.sample_force).await;
        }
        validate_finite(&force)?;
        Ok(force)
    }

    /// `Cᵀ W v`: the nodal force of a complementary field given at every
    /// sample.
    fn gather_force(&self, fields: &[Point2]) -> Result<Vec<f64>, WaveError> {
        if fields.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::InvalidState);
        }
        let mut force = vec![0.0; self.base.degrees_of_freedom()];
        for (sample_index, field) in fields.iter().copied().enumerate() {
            self.gather_sample_force(sample_index, field, &mut force);
        }
        validate_finite(&force)?;
        Ok(force)
    }

    /// One sample's share of [`Self::gather_force`] gathered into `force`.
    fn gather_sample_force(&self, sample_index: usize, field: Point2, force: &mut [f64]) {
        let sample = &self.base.constitutive_samples()[sample_index];
        let nodes = self.base.element_nodes()[sample_index / 6];
        for (node, curl) in nodes.iter().zip(sample.curls()) {
            force[*node as usize] +=
                self.base.orientation() * sample.integration_weight * curl.dot(field);
        }
    }

    pub fn loss_rates_at(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<CanonicalTemporalLossRates, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return Ok(CanonicalTemporalLossRates {
                primary: self.base.primary_loss_rate().to_vec(),
                complementary: self.base.complementary_loss_rate().to_vec(),
            });
        }
        let mut mass = vec![0.0; self.base.degrees_of_freedom()];
        let mut weighted_loss = vec![0.0; self.base.degrees_of_freedom()];
        for index in 0..self.primary_sites() {
            self.add_primary_loss(index, time, runtime, &mut mass, &mut weighted_loss)?;
        }
        validate_positive(&mass)?;
        let primary = weighted_loss
            .into_iter()
            .zip(mass)
            .map(|(loss, mass)| loss / mass)
            .collect::<Vec<_>>();
        let complementary = self
            .complementary
            .iter()
            .map(|sample| loss_rate(sample.loss, time, runtime))
            .collect::<Result<Vec<_>, _>>()?;
        validate_nonnegative(&primary)?;
        validate_nonnegative(&complementary)?;
        Ok(CanonicalTemporalLossRates {
            primary,
            complementary,
        })
    }

    /// [`Self::loss_rates_at`], stopping between contributions and samples
    /// on `pace`.
    async fn loss_rates_at_paced(
        &self,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        pace: &Pace,
    ) -> Result<CanonicalTemporalLossRates, WaveError> {
        if !self.has_temporal_laws && !self.has_field_laws {
            return Ok(CanonicalTemporalLossRates {
                primary: self.base.primary_loss_rate().to_vec(),
                complementary: self.base.complementary_loss_rate().to_vec(),
            });
        }
        let mut mass = vec![0.0; self.base.degrees_of_freedom()];
        let mut weighted_loss = vec![0.0; self.base.degrees_of_freedom()];
        for index in 0..self.primary_sites() {
            self.add_primary_loss(index, time, runtime, &mut mass, &mut weighted_loss)?;
            pace.tick(PACED_ITEMS.primary_contribution).await;
        }
        validate_positive(&mass)?;
        let primary = weighted_loss
            .into_iter()
            .zip(mass)
            .map(|(loss, mass)| loss / mass)
            .collect::<Vec<_>>();
        let mut complementary = Vec::with_capacity(self.complementary.len());
        for sample in self.complementary.iter() {
            complementary.push(loss_rate(sample.loss, time, runtime)?);
            pace.tick(PACED_ITEMS.complementary_loss).await;
        }
        validate_nonnegative(&primary)?;
        validate_nonnegative(&complementary)?;
        Ok(CanonicalTemporalLossRates {
            primary,
            complementary,
        })
    }

    /// The primary contributions that have both a base contribution and
    /// laws: every one, in a well-formed operator.
    fn primary_sites(&self) -> usize {
        self.base
            .primary_contributions()
            .len()
            .min(self.primary.len())
    }

    /// One primary contribution's mass share and its share weighted by its
    /// passive loss rate at `time`, added at its node.
    fn add_primary_loss(
        &self,
        index: usize,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
        mass: &mut [f64],
        weighted_loss: &mut [f64],
    ) -> Result<(), WaveError> {
        let contribution = &self.base.primary_contributions()[index];
        let temporal = self.primary.at(index);
        let coefficient = coefficient_factor(temporal.coefficient, time, runtime)?;
        let share =
            contribution.geometric_weight * contribution.reference_coefficient * coefficient;
        // A van der Pol contribution's rate follows the field and is the
        // active stage's (`active_loss_coefficients`); read at rest it
        // would be the negative gain, which no passive rate may be.
        let rate = if matches!(temporal.loss.law.rate, RateLawValues::VanDerPol { .. }) {
            0.0
        } else {
            loss_rate(temporal.loss, time, runtime)?
        };
        mass[contribution.node as usize] += share;
        weighted_loss[contribution.node as usize] += share * rate;
        Ok(())
    }

    /// Physical bulk Hamiltonian and its explicit partial time derivative at
    /// fixed canonical state. The derivative is the power exchanged with an
    /// authored material trajectory, not a finite difference between steps.
    pub fn energy_and_rate_at(
        &self,
        primary_flux: &[f64],
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        if !time.is_finite() {
            return Err(WaveError::InvalidState);
        }
        let (primary_energy, primary_rate) =
            self.primary_energy_and_rate(primary_flux, time, runtime)?;
        let (complementary_energy, complementary_rate) =
            self.complementary_energy_and_rate(complementary_flux, time, runtime)?;
        let energy = primary_energy + complementary_energy;
        let rate = primary_rate + complementary_rate;
        if energy.is_finite() && rate.is_finite() {
            Ok((energy, rate))
        } else {
            Err(WaveError::InvalidState)
        }
    }

    pub fn energy_at(
        &self,
        primary_flux: &[f64],
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<f64, WaveError> {
        self.energy_and_rate_at(primary_flux, complementary_flux, time, runtime)
            .map(|(energy, _)| energy)
    }

    fn primary_energy_and_rate(
        &self,
        primary_flux: &[f64],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        if primary_flux.len() != self.base.degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.degrees_of_freedom(),
                actual: primary_flux.len(),
            });
        }
        if self.has_field_laws {
            // `T = Σ ∫₀^Q U`, and at fixed Q its explicit rate is minus the
            // co-energy's: `∂T/∂t = −Σ ṁᵢ Gᵢ(U)`.
            let (terms, term_rates) = self.primary_terms_at(time, runtime)?;
            let mut energy = 0.0;
            let mut rate = 0.0;
            for (node, flux) in primary_flux.iter().enumerate() {
                let field = self.primary_inverse(&terms, node, *flux, runtime)?;
                let range = self.primary_range(node);
                let site = ConstitutiveSite::new(&terms[range.clone()]);
                energy += site.energy(flux.abs(), field.abs());
                for (term, term_rate) in terms[range.clone()].iter().zip(&term_rates[range]) {
                    rate -= term_rate * term.law.coenergy(field.abs());
                }
            }
            return if energy.is_finite() && rate.is_finite() {
                Ok((energy, rate))
            } else {
                Err(WaveError::InvalidState)
            };
        }
        let (mass, mass_rate) = self.primary_mass_and_rate_at(time, runtime)?;
        let mut energy = 0.0;
        let mut rate = 0.0;
        for ((flux, mass), mass_rate) in primary_flux.iter().zip(mass).zip(mass_rate) {
            energy += 0.5 * flux * flux / mass;
            rate -= 0.5 * flux * flux * mass_rate / (mass * mass);
        }
        if energy.is_finite() && rate.is_finite() {
            Ok((energy, rate))
        } else {
            Err(WaveError::InvalidState)
        }
    }

    /// One sample's complementary field and stored energy, its weight
    /// included, through the same map the solver inverts there.
    fn complementary_sample_field_and_energy(
        &self,
        index: usize,
        flux: Point2,
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(Point2, f64), WaveError> {
        let base = self
            .base
            .constitutive_samples()
            .get(index)
            .ok_or(WaveError::InvalidState)?;
        if index >= self.complementary.len() {
            return Err(WaveError::InvalidState);
        }
        let temporal = self.complementary.at(index);
        if temporal.coefficient.law.field != FieldLawValues::Linear {
            let (term, _) = self.complementary_term_at(index, time, runtime)?;
            let field = radial_inverse(term, flux, temporal.coefficient, runtime)?;
            let site_terms = [term];
            let energy = base.integration_weight
                * ConstitutiveSite::new(&site_terms).energy(flux.norm(), field.norm());
            return Ok((field, energy));
        }
        let factor = coefficient_factor(temporal.coefficient, time, runtime)?;
        let field = base.complementary_inverse.apply(flux) / factor;
        Ok((field, 0.5 * base.integration_weight * flux.dot(field)))
    }

    fn complementary_energy_and_rate(
        &self,
        complementary_flux: &[Point2],
        time: f64,
        runtime: &CanonicalMaterialRuntimeState,
    ) -> Result<(f64, f64), WaveError> {
        if complementary_flux.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.complementary_degrees_of_freedom(),
                actual: complementary_flux.len(),
            });
        }
        let mut energy = 0.0;
        let mut rate = 0.0;
        for (index, ((base, temporal), flux)) in self
            .base
            .constitutive_samples()
            .iter()
            .zip(self.complementary.iter())
            .zip(complementary_flux)
            .enumerate()
        {
            if temporal.coefficient.law.field != FieldLawValues::Linear {
                let (term, term_rate) = self.complementary_term_at(index, time, runtime)?;
                let field = radial_inverse(term, *flux, temporal.coefficient, runtime)?;
                let (target, r) = (flux.norm(), field.norm());
                let site_terms = [term];
                let site = ConstitutiveSite::new(&site_terms);
                energy += base.integration_weight * site.energy(target, r);
                rate -= base.integration_weight * term_rate * term.law.coenergy(r);
                continue;
            }
            let (factor, factor_rate) =
                coefficient_factor_and_rate(temporal.coefficient, time, runtime)?;
            let reference =
                0.5 * base.integration_weight * flux.dot(base.complementary_inverse.apply(*flux));
            energy += reference / factor;
            rate -= reference * factor_rate / (factor * factor);
        }
        if energy.is_finite() && rate.is_finite() {
            Ok((energy, rate))
        } else {
            Err(WaveError::InvalidState)
        }
    }

    /// Drifts `b` on a primary field the caller has already reconstructed at
    /// the drift's own instant, prescribed values included.
    fn drift_on(
        &self,
        complementary_flux: &mut [Point2],
        primary_field: &[f64],
        duration: f64,
    ) -> Result<(), WaveError> {
        if complementary_flux.len() != self.base.complementary_degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: self.base.complementary_degrees_of_freedom(),
                actual: complementary_flux.len(),
            });
        }
        if !duration.is_finite() {
            return Err(WaveError::InvalidState);
        }
        if primary_field.len() != self.base.degrees_of_freedom() {
            return Err(WaveError::InvalidState);
        }
        for (sample_index, (sample, flux)) in self
            .base
            .constitutive_samples()
            .iter()
            .zip(complementary_flux)
            .enumerate()
        {
            let nodes = self.base.element_nodes()[sample_index / 6];
            let reference = primary_field[nodes[0] as usize];
            let mut curl = Point2::default();
            for (node, shape_curl) in nodes[1..].iter().zip(&sample.curls()[1..]) {
                curl = curl
                    + *shape_curl * stable_difference(primary_field[*node as usize], reference);
            }
            *flux = *flux + curl * (self.base.orientation() * duration);
            if !flux.finite() {
                return Err(WaveError::InvalidState);
            }
        }
        Ok(())
    }
}

/// Per-step ledger for the conservative bulk split. `temporal_work` is the
/// explicit material-pump exchange from the extended `(t, p_t)` Hamiltonian;
/// `splitting_residual` is the remaining discrete defect.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanonicalTemporalStepAccounting {
    /// Energy the medium's own modulation put into the field.
    pub temporal_work: f64,
    /// Energy volume sources put into the field.
    pub source_work: f64,
    /// Energy the primary loss channel removed. Never negative.
    pub primary_loss: f64,
    /// Energy the complementary loss channel removed. Never negative.
    pub complementary_loss: f64,
    /// Energy an absorbing wall carried out of the domain. Never negative.
    pub boundary_loss: f64,
    /// Energy that crossed a prescribed node, either sign.
    ///
    /// A prescribed node holds `Q = M(t) g(t)`, so under modulation this is
    /// nonzero even when `g` is constant: holding a field fixed while the
    /// medium's inertia breathes takes work, and it arrives from outside the
    /// domain rather than from the drive.
    pub prescribed_exchange: f64,
    /// Energy an active (van der Pol) channel put into the field, either
    /// sign: gain below its threshold, loss above it. Passive channels on the
    /// same node's other materials are counted here with it, because one map
    /// acts on the node.
    pub active_gain: f64,
    /// Energy an authored short-wave loss removed. It removes energy over a
    /// run, but one step can read a little either side of zero: the stress is
    /// formed on the drift's midpoint field and applied to the field after
    /// the kick, so a step's change is a quadrature of the dissipation rather
    /// than the dissipation itself. Where it acts on a van der Pol node it is
    /// counted in `active_gain` instead, as the passive channels there are.
    pub short_wave_loss: f64,
    /// The change a generation handoff made to the stored energy, either
    /// sign, each side valued under its own law and runtime: the transfer's
    /// error, and what a target that keeps less - no `r`, no drive - leaves
    /// behind. Zero on a step.
    pub edit_exchange: f64,
    pub energy_change: f64,
    /// What the lanes above fail to account for. The splitting's own error
    /// and nothing else.
    pub splitting_residual: f64,
}

/// A driven generation's handoff: the state it carries on, what it booked,
/// and what became of `r`.
#[derive(Clone, Debug)]
pub struct DrivenHandoff {
    pub state: CanonicalTemporalWaveState,
    pub accounting: CanonicalTemporalStepAccounting,
    pub integrated: crate::CanonicalIntegratedFieldTransfer,
}

/// Dormant Stage 7 CPU oracle for the exact bulk kick/drift subflows. The
/// autonomous extension is symplectic on every nondegenerate leaf of the bulk
/// Poisson system. Boundary, loss, source, filter and handoff compositions are
/// intentionally outside this claim.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalTemporalWaveState {
    primary_flux: Vec<f64>,
    complementary_flux: Vec<Point2>,
    /// Pole currents for a second-order outgoing boundary, in the compiled
    /// auxiliary order. Empty on any other generation.
    outgoing_z: Vec<f64>,
    /// One integrated field jump per thin-gap sample. The gap is a spring
    /// across a trace with a displacement of its own, and it stores
    /// `stiffness * jump^2 / 2`, so it belongs to the state and to the energy
    /// rather than being reconstructible from the bulk.
    thin_gap_jump: Vec<f64>,
    /// Gate O: the integrated primary field `r = ∫u dt` per node, on a
    /// generation carrying a restoring law. Its uniform part is physical, so
    /// it is authoritative state and not reconstructed from `b`.
    integrated_field: Vec<f64>,
    runtime: CanonicalMaterialRuntimeState,
    time_step: f64,
    time: f64,
    integrator: CanonicalIntegrator,
    /// A form forced over the operator's choice, for the tests that compare
    /// the two.
    form_override: Option<FourthOrderForm>,
    wall_step: CanonicalWallStep,
}

impl CanonicalTemporalWaveState {
    pub fn new(
        operator: &CanonicalTemporalWaveOperator,
        time_step: f64,
        primary_flux: Vec<f64>,
        complementary_flux: Vec<Point2>,
    ) -> Result<Self, WaveError> {
        Self::new_at(operator, time_step, primary_flux, complementary_flux, 0.0)
    }

    /// Constructs an accepted conservative-bulk state at an existing clock
    /// boundary. This is used by generation handoff and clock-rebase
    /// validation; the authored material runtime remains anchored to absolute
    /// time until an explicit accepted event changes it.
    pub fn new_at(
        operator: &CanonicalTemporalWaveOperator,
        time_step: f64,
        primary_flux: Vec<f64>,
        complementary_flux: Vec<Point2>,
        time: f64,
    ) -> Result<Self, WaveError> {
        Self::new_under(
            operator,
            time_step,
            primary_flux,
            complementary_flux,
            time,
            operator.initial_runtime(),
        )
    }

    /// [`Self::new_at`] under `runtime` rather than the operator's as
    /// authored: the fluxes are checked against the maps it puts in force. A
    /// handoff carries its runtime, and checked against the authored one a
    /// state a switched coefficient holds was refused (NUM-2 of the
    /// 2026-10-20 review).
    fn new_under(
        operator: &CanonicalTemporalWaveOperator,
        time_step: f64,
        primary_flux: Vec<f64>,
        complementary_flux: Vec<Point2>,
        time: f64,
        runtime: CanonicalMaterialRuntimeState,
    ) -> Result<Self, WaveError> {
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(WaveError::Unsupported(
                "the time-driven state was given a time step that is not positive and finite",
            ));
        }
        if time_step > CanonicalIntegrator::default().ceiling() * operator.maximum_time_step() {
            return Err(WaveError::Unsupported(
                "the time step exceeds what the time-driven trajectory holds stable",
            ));
        }
        if !time.is_finite() {
            return Err(WaveError::Unsupported(
                "the time-driven state was given a start time that is not finite",
            ));
        }
        if primary_flux.len() != operator.base().degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: operator.base().degrees_of_freedom(),
                actual: primary_flux.len(),
            });
        }
        if complementary_flux.len() != operator.base().complementary_degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: operator.base().complementary_degrees_of_freedom(),
                actual: complementary_flux.len(),
            });
        }
        validate_finite(&primary_flux)?;
        if complementary_flux.iter().any(|value| !value.finite()) {
            return Err(WaveError::InvalidState);
        }
        if operator.has_field_laws() {
            // A state has to be one the maps can hold: a flux past a declared
            // amplitude bound has no field, and is refused here rather than
            // on the first step.
            operator.primary_field_at(&primary_flux, time, &runtime)?;
            operator.complementary_field_at(&complementary_flux, time, &runtime)?;
        }
        Ok(Self {
            primary_flux,
            complementary_flux,
            // A new generation's gaps start closed, which is the unexcited
            // physical history the specification asks for. A nonzero one needs
            // an explicit initializer rather than being implied by zero bulk.
            outgoing_z: vec![
                0.0;
                operator
                    .base()
                    .outgoing_boundary()
                    .map_or(0, |boundary| boundary.auxiliary_count())
            ],
            thin_gap_jump: vec![0.0; operator.base().thin_gap_samples().len()],
            // A fresh generation starts at rest in `r` too: the vacuum of
            // Klein-Gordon and sine-Gordon, the unstable top of φ⁴.
            integrated_field: vec![
                0.0;
                if operator.has_restoring() {
                    operator.base().degrees_of_freedom()
                } else {
                    0
                }
            ],
            runtime,
            time_step,
            time,
            integrator: CanonicalIntegrator::default(),
            form_override: None,
            wall_step: crate::canonical_wave::default_wall_step(),
        })
    }

    pub fn zero(
        operator: &CanonicalTemporalWaveOperator,
        time_step: f64,
    ) -> Result<Self, WaveError> {
        Self::new(
            operator,
            time_step,
            vec![0.0; operator.base().degrees_of_freedom()],
            vec![Point2::default(); operator.base().complementary_degrees_of_freedom()],
        )
    }

    pub fn primary_flux(&self) -> &[f64] {
        &self.primary_flux
    }

    pub fn complementary_flux(&self) -> &[Point2] {
        &self.complementary_flux
    }

    pub fn runtime(&self) -> &CanonicalMaterialRuntimeState {
        &self.runtime
    }

    pub fn runtime_mut(&mut self) -> &mut CanonicalMaterialRuntimeState {
        &mut self.runtime
    }

    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    pub fn integrator(&self) -> CanonicalIntegrator {
        self.integrator
    }

    pub fn with_integrator(mut self, integrator: CanonicalIntegrator) -> Self {
        self.integrator = integrator;
        self
    }

    pub fn wall_step(&self) -> CanonicalWallStep {
        self.wall_step
    }

    /// The same state stepping its walls the other way. Nothing is prepared
    /// ahead: a driven generation prepares its wall solve at each step's
    /// stage, for the duration its way takes.
    pub fn with_wall_step(mut self, wall_step: CanonicalWallStep) -> Self {
        self.wall_step = wall_step;
        self
    }

    #[cfg(test)]
    fn with_fourth_order_form(mut self, form: FourthOrderForm) -> Self {
        self.integrator = CanonicalIntegrator::FourthOrder;
        self.form_override = Some(form);
        self
    }

    /// The fourth-order form this state steps with, `None` under the
    /// leapfrog.
    pub fn fourth_order_form(
        &self,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Option<FourthOrderForm> {
        match self.integrator {
            CanonicalIntegrator::Leapfrog => None,
            CanonicalIntegrator::FourthOrder => {
                Some(self.form_override.unwrap_or(operator.fourth_order_form()))
            }
        }
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// Energy stored in the thin-gap springs and the outgoing pole currents,
    /// which is part of the state's total and not reconstructible from the
    /// bulk fields. The pole currents are already in energy coordinates, which
    /// is what the compiled transform is for, so their store is a plain sum of
    /// squares.
    fn history_energy(&self, operator: &CanonicalTemporalWaveOperator) -> f64 {
        history_energy_of(
            operator,
            &self.thin_gap_jump,
            &self.outgoing_z,
            &self.integrated_field,
        )
    }

    /// The second-order outgoing walls' pole currents, in energy coordinates.
    pub fn outgoing_z(&self) -> &[f64] {
        &self.outgoing_z
    }

    pub fn thin_gap_jump(&self) -> &[f64] {
        &self.thin_gap_jump
    }

    /// The integrated field `r`, empty without a restoring law.
    pub fn integrated_field(&self) -> &[f64] {
        &self.integrated_field
    }

    /// The same state holding a given integrated field, which is how a kink,
    /// a domain wall or a displaced vacuum is initialized.
    pub fn with_integrated_field(
        mut self,
        operator: &CanonicalTemporalWaveOperator,
        integrated_field: Vec<f64>,
    ) -> Result<Self, WaveError> {
        if !operator.has_restoring()
            || integrated_field.len() != operator.base().degrees_of_freedom()
        {
            return Err(WaveError::InvalidState);
        }
        validate_finite(&integrated_field)?;
        operator.restoring_force(&integrated_field)?;
        self.integrated_field = integrated_field;
        Ok(self)
    }

    pub fn outgoing_pole_currents(&self) -> &[f64] {
        &self.outgoing_z
    }

    /// The gaps' jumps keyed by their trace, as a handoff's map reads them.
    fn thin_gap_memory(
        &self,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Result<Vec<crate::CanonicalThinGapMemory>, WaveError> {
        let samples = operator.base().thin_gap_samples();
        if self.thin_gap_jump.len() != samples.len() {
            return Err(WaveError::InvalidState);
        }
        Ok(samples
            .iter()
            .zip(&self.thin_gap_jump)
            .map(|(sample, jump)| crate::CanonicalThinGapMemory {
                key: sample.key,
                jump: *jump,
            })
            .collect())
    }

    pub(crate) fn handoff_source<'a>(
        &'a self,
        operator: &'a CanonicalTemporalWaveOperator,
    ) -> Result<crate::canonical_transfer::HandoffSource<'a>, WaveError> {
        Ok(crate::canonical_transfer::HandoffSource {
            operator: operator.base(),
            primary_flux: &self.primary_flux,
            complementary_flux: &self.complementary_flux,
            integrated_field: &self.integrated_field,
            thin_gaps: self.thin_gap_memory(operator)?,
            outgoing_z: &self.outgoing_z,
        })
    }

    /// The state carried onto `target` as the device carries it at a
    /// generation handoff, the driven counterpart of
    /// [`crate::CanonicalWaveState::handed_over`]: its fields as that carries them,
    /// with `r` on the primary map's rows - started from zero on a target
    /// that gains a restoring law, dropped from one that loses it, as the
    /// report says - and `b` about the target's `r` where both keep one; the clock
    /// running on from the time this state reached, at the step `time_step`;
    /// the material runtime by [`CanonicalMaterialRuntimeState::carried_onto`].
    /// The target's prescribed nodes are then held at their signals. The
    /// accounting books what holding them exchanged as `prescribed_exchange`
    /// and every other change of the stored energy as `edit_exchange`, each
    /// side valued under its own law and runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn handed_over(
        &self,
        source: &CanonicalTemporalWaveOperator,
        target: &CanonicalTemporalWaveOperator,
        target_forcing: &CanonicalForcing,
        maps: crate::CanonicalHandoffMaps<'_>,
        desired_totals: &[Option<f64>],
        time_step: f64,
    ) -> Result<DrivenHandoff, WaveError> {
        let before = self.energy(source)?;
        let fields = crate::canonical_transfer::hand_fields(
            &self.handoff_source(source)?,
            target.base(),
            Some(target),
            &crate::canonical_wave::prescribed_nodes(target.base(), target_forcing)?,
            maps,
            desired_totals,
        )?;
        let runtime = self.runtime.carried_onto(source, target, self.time)?;
        let carried = (self.time, self.integrator, self.wall_step);
        Self::from_handed(
            target,
            target_forcing,
            fields,
            runtime,
            carried,
            time_step,
            before,
        )
    }

    /// The state a fixed generation hands a driven one, as the device hands
    /// it: [`Self::handed_over`]'s fields from `state` on `source`, the
    /// target's runtime as it authored it - nothing was running to carry -
    /// and `r` from zero where the target keeps one.
    #[allow(clippy::too_many_arguments)]
    pub fn handed_from_fixed(
        state: &crate::CanonicalWaveState,
        source: &CanonicalWaveOperator,
        target: &CanonicalTemporalWaveOperator,
        target_forcing: &CanonicalForcing,
        maps: crate::CanonicalHandoffMaps<'_>,
        desired_totals: &[Option<f64>],
        time_step: f64,
    ) -> Result<DrivenHandoff, WaveError> {
        let before = state.energy(source)?;
        let fields = crate::canonical_transfer::hand_fields(
            &crate::canonical_transfer::HandoffSource {
                operator: source,
                primary_flux: state.primary_flux(),
                complementary_flux: state.complementary_flux(),
                integrated_field: &[],
                thin_gaps: state.thin_gap_memory(source)?,
                outgoing_z: state.outgoing_z(),
            },
            target.base(),
            Some(target),
            &crate::canonical_wave::prescribed_nodes(target.base(), target_forcing)?,
            maps,
            desired_totals,
        )?;
        let carried = (state.time(), state.integrator(), state.wall_step());
        Self::from_handed(
            target,
            target_forcing,
            fields,
            target.initial_runtime(),
            carried,
            time_step,
            before,
        )
    }

    fn from_handed(
        target: &CanonicalTemporalWaveOperator,
        target_forcing: &CanonicalForcing,
        fields: crate::canonical_transfer::HandedFields,
        runtime: CanonicalMaterialRuntimeState,
        (time, integrator, wall_step): (f64, CanonicalIntegrator, CanonicalWallStep),
        time_step: f64,
        before: f64,
    ) -> Result<DrivenHandoff, WaveError> {
        let maximum = integrator.ceiling() * target.maximum_time_step();
        if time_step > maximum {
            return Err(WaveError::InvalidTimeStep {
                requested: time_step,
                maximum,
            });
        }
        let mut handed = Self::new_under(
            target,
            time_step,
            fields.primary_flux,
            fields.complementary_flux,
            time,
            runtime,
        )?
        .with_integrator(integrator)
        .with_wall_step(wall_step);
        if !fields.integrated.field.is_empty() {
            handed = handed.with_integrated_field(target, fields.integrated.field.clone())?;
        }
        for (jump, sample) in handed
            .thin_gap_jump
            .iter_mut()
            .zip(target.base().thin_gap_samples())
        {
            *jump = fields
                .thin_gaps
                .iter()
                .find(|entry| entry.key == sample.key)
                .map_or(0.0, |entry| entry.jump);
        }
        if !fields.outgoing_z.is_empty() {
            if handed.outgoing_z.len() != fields.outgoing_z.len() {
                return Err(WaveError::InvalidState);
            }
            handed.outgoing_z = fields.outgoing_z;
        }
        let energy = handed.energy(target)?;
        let handed = handed.pinned(target, target_forcing)?;
        let prescribed_exchange = handed.energy(target)? - energy;
        let edit_exchange = energy - before;
        if !edit_exchange.is_finite() || !prescribed_exchange.is_finite() {
            return Err(WaveError::InvalidState);
        }
        Ok(DrivenHandoff {
            state: handed,
            accounting: CanonicalTemporalStepAccounting {
                prescribed_exchange,
                edit_exchange,
                ..CanonicalTemporalStepAccounting::default()
            },
            integrated: fields.integrated,
        })
    }

    pub fn energy(&self, operator: &CanonicalTemporalWaveOperator) -> Result<f64, WaveError> {
        Ok(operator.energy_at(
            &self.primary_flux,
            &self.complementary_flux,
            self.time,
            &self.runtime,
        )? + self.history_energy(operator))
    }

    /// Zero-duration paired grid filter with the material maps frozen at the
    /// accepted event time. This is the time-driven extension of the fixed
    /// linear polynomial: every `M^-1` and `J` application uses the same
    /// instantaneous coefficients, while the trajectory-wide CFL bound keeps
    /// the polynomial contract valid for every authored phase and Switch.
    /// A pulse authored as a field increment, added at the mass the medium has
    /// right now.
    ///
    /// The canonical state is the integrated nodal flux, so a field increment
    /// becomes a flux increment only once it is scaled by the nodal mass. On a
    /// time-driven medium that mass is the one at this instant, and it is not
    /// the authored one: a pump whose factor bottoms near a fifth of its
    /// authored value would take a pulse several times too large or too small
    /// if the authored mass were used. Nothing here can be deferred to the
    /// caller, because the caller does not know when the pulse will land.
    ///
    /// Free primary nodes only. A pinned node's flux is whatever its prescribed
    /// data says it is, so a pulse cannot move it.
    pub fn apply_primary_pulse(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        field_increment: &[f64],
    ) -> Result<(), WaveError> {
        if field_increment.len() != operator.base().degrees_of_freedom()
            || field_increment.iter().any(|value| !value.is_finite())
        {
            return Err(WaveError::InvalidState);
        }
        if operator.has_field_laws {
            // The increment is to the field, so on a nonlinear node it lands
            // through the map: `Q ← P(U(Q) + δ)`, not `Q + m·δ`.
            let (terms, _) = operator.primary_terms_at(self.time, &self.runtime)?;
            let mut next = self.primary_flux.clone();
            for (node, (flux, increment)) in next.iter_mut().zip(field_increment).enumerate() {
                if forcing.prescribed()[node].is_some() {
                    continue;
                }
                let field = operator.primary_inverse(&terms, node, *flux, &self.runtime)?;
                *flux = operator
                    .primary_flux_and_energy_of_field(
                        &terms,
                        node,
                        field + increment,
                        &self.runtime,
                    )?
                    .0;
            }
            validate_finite(&next)?;
            self.primary_flux = next;
            return Ok(());
        }
        let mass = operator.primary_mass_at(self.time, &self.runtime)?;
        let mut next = self.primary_flux.clone();
        for (node, (flux, (increment, mass))) in next
            .iter_mut()
            .zip(field_increment.iter().zip(&mass))
            .enumerate()
        {
            if forcing.prescribed()[node].is_some() {
                continue;
            }
            *flux += increment * mass;
        }
        validate_finite(&next)?;
        self.primary_flux = next;
        Ok(())
    }

    pub fn apply_grid_filter(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        strength: f64,
    ) -> Result<f64, WaveError> {
        let forcing = CanonicalForcing::none(operator.base());
        self.apply_grid_filter_with_forcing(operator, &forcing, strength)
    }

    /// The grid filter beside the forced composition: open walls of either
    /// order, thin gaps, loss and prescribed data.
    ///
    /// The fixed path's rules carry over unchanged. The correction is a
    /// `Cᵀ(·)` in `Q` and a `C(·)` in `b`, so constants, component totals and
    /// compatibility hold whatever the boundary does. A prescribed node is
    /// skipped: its flux is whatever its data made it at this endpoint, so
    /// there is no exchange to account. The pole currents and gap jumps are
    /// left as they are, and their stored energy is part of the commit test,
    /// which admits only a candidate whose total energy does not rise.
    ///
    /// Gate O: on an oscillator medium the complementary correction is a
    /// correction to the integrated field, `δb = ηC δψ`, and `r` takes the
    /// same `δψ`, so the step's invariant `b = ηC r` survives the filter. It
    /// filters the total force on `ψ`, `δψ = −α S A K A S (F + R)` with `S`
    /// each node's reach, whose first-order energy change
    /// `−α (F + R)ᵀ S A K A S (F + R)` is not positive, and which is zero at
    /// an equilibrium: a static kink, a wall or a well balances
    /// `F(b) + R(r) = 0` with `F` itself nonzero, and a filter on `F` alone
    /// would wear it away event by event.
    pub fn apply_grid_filter_with_forcing(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        strength: f64,
    ) -> Result<f64, WaveError> {
        if forcing.prescribed().len() != operator.base().degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: operator.base().degrees_of_freedom(),
                actual: forcing.prescribed().len(),
            });
        }
        if !strength.is_finite() || !(0.0..=crate::GRID_SCALE_FILTER_LIMIT).contains(&strength) {
            return Err(WaveError::Unsupported(
                "the time-driven grid filter strength is outside the range its bound admits",
            ));
        }
        if strength == 0.0 {
            return Ok(0.0);
        }
        let before = self.energy(operator)?;
        // The free nodes' field only, as the fixed path reads it (NUM-9 of
        // the 2026-10-20 review).
        let pinned = forcing
            .prescribed()
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>();
        let (primary_correction, integrated_correction) = if operator.has_field_laws {
            self.tangent_grid_filter_corrections(operator, &pinned)?
        } else {
            self.frozen_grid_filter_corrections(operator, &pinned)?
        };

        let scale = strength;
        let mut next_primary = self.primary_flux.clone();
        let mut next_complementary = self.complementary_flux.clone();
        for ((value, correction), pinned) in next_primary
            .iter_mut()
            .zip(primary_correction)
            .zip(forcing.prescribed())
        {
            if pinned.is_none() {
                *value -= scale * correction;
            }
        }
        let complementary_correction = operator.base().compatible_flux(&integrated_correction)?;
        for (value, correction) in next_complementary.iter_mut().zip(complementary_correction) {
            *value = *value - correction * scale;
        }
        let mut next_integrated = self.integrated_field.clone();
        for (value, correction) in next_integrated.iter_mut().zip(&integrated_correction) {
            *value -= scale * correction;
        }
        validate_finite(&next_primary)?;
        validate_finite(&next_integrated)?;
        if next_complementary.iter().any(|value| !value.finite()) {
            return Err(WaveError::InvalidState);
        }
        let after =
            operator.energy_at(&next_primary, &next_complementary, self.time, &self.runtime)?
                + history_energy_of(
                    operator,
                    &self.thin_gap_jump,
                    &self.outgoing_z,
                    &next_integrated,
                );
        let tolerance = 2.0e-12 * before.abs().max(after.abs()).max(1.0);
        if after > before + tolerance {
            return Err(WaveError::InvalidState);
        }
        self.primary_flux = next_primary;
        self.complementary_flux = next_complementary;
        self.integrated_field = next_integrated;
        Ok((before - after).max(0.0))
    }

    /// The time-driven linear polynomial's two corrections, every map frozen
    /// at the event instant: the one to `Q`, and the one to the integrated
    /// field, which `b` takes through `ηC`. Each node's reach `s` stands where
    /// the fixed path's does: `K S² M⁻¹ K M⁻¹ Q`, and `S M⁻¹ K M⁻¹ S` on the
    /// total force.
    fn frozen_grid_filter_corrections(
        &self,
        operator: &CanonicalTemporalWaveOperator,
        pinned: &[bool],
    ) -> Result<(Vec<f64>, Vec<f64>), WaveError> {
        let mass = operator.primary_mass_at(self.time, &self.runtime)?;
        let reach = operator.grid_filter_reach();
        let inverse_mass = |values: Vec<f64>, squared: bool| {
            values
                .into_iter()
                .zip(&mass)
                .zip(reach)
                .map(|((value, mass), reach)| {
                    if squared {
                        value * reach * reach / mass
                    } else {
                        value * reach / mass
                    }
                })
                .collect::<Vec<_>>()
        };
        let stiffness = |field: &[f64]| -> Result<Vec<f64>, WaveError> {
            let flux = operator.base().compatible_flux(field)?;
            operator.force_at(&flux, self.time, &self.runtime)
        };
        let primary_field = self
            .primary_flux
            .iter()
            .zip(&mass)
            .zip(pinned)
            .map(|((flux, mass), pinned)| if *pinned { 0.0 } else { flux / mass })
            .collect::<Vec<_>>();
        let primary_correction = stiffness(&inverse_mass(stiffness(&primary_field)?, true))?;
        let mut gathered = operator.force_at(&self.complementary_flux, self.time, &self.runtime)?;
        add_restoring_force(operator, &self.integrated_field, &mut gathered)?;
        let integrated_correction = inverse_mass(stiffness(&inverse_mass(gathered, false))?, false);
        Ok((primary_correction, integrated_correction))
    }

    /// Corrects only roundoff-sized drift from already accounted component
    /// totals, as the fixed path's `maintain_component_totals` does, with the
    /// correction spread by positive tangent weights.
    ///
    /// The fixed path spreads `δ` by nodal mass, which shifts the field
    /// uniformly. On a field-dependent medium the weight that does the same is
    /// the tangent `P′(U)`, and it is the instantaneous mass at a linear node.
    /// The corrected fluxes are then reinverted: a correction that would carry
    /// a node past its declared bound is refused and the state is kept. A
    /// mismatch above roundoff is physical or a broken ledger, and is refused
    /// rather than projected away.
    pub fn maintain_component_totals(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        intended_totals: &[f64],
    ) -> Result<f64, WaveError> {
        let base = operator.base();
        if intended_totals.len() != base.component_count()
            || forcing.prescribed().len() != base.degrees_of_freedom()
            || intended_totals.iter().any(|value| !value.is_finite())
        {
            return Err(WaveError::InvalidState);
        }
        let weights = if operator.has_field_laws {
            let field = operator.primary_field_at(&self.primary_flux, self.time, &self.runtime)?;
            operator
                .primary_tangent_inverse_at(&field, self.time, &self.runtime)?
                .into_iter()
                .map(|inverse| 1.0 / inverse)
                .collect::<Vec<_>>()
        } else {
            operator.primary_mass_at(self.time, &self.runtime)?
        };
        let scale = self
            .primary_flux
            .iter()
            .map(|value| value.abs())
            .sum::<f64>()
            .max(1.0);
        let mut next = self.primary_flux.clone();
        let mut maximum = 0.0_f64;
        for (component, intended) in intended_totals.iter().enumerate() {
            let owned = |node: usize| base.component_labels()[node] as usize == component;
            let current = (0..next.len())
                .filter(|node| owned(*node))
                .map(|node| next[node])
                .sum::<f64>();
            let delta = intended - current;
            maximum = maximum.max(delta.abs());
            if delta.abs() > 1.0e-10 * scale {
                return Err(WaveError::InvalidState);
            }
            let eligible = (0..next.len())
                .filter(|node| owned(*node) && forcing.prescribed()[*node].is_none())
                .map(|node| weights[node])
                .sum::<f64>();
            if delta != 0.0 && eligible == 0.0 {
                return Err(WaveError::InvalidState);
            }
            for node in 0..next.len() {
                if owned(node) && forcing.prescribed()[node].is_none() {
                    next[node] += delta * weights[node] / eligible;
                }
            }
        }
        validate_finite(&next)?;
        if operator.has_field_laws {
            operator.primary_field_at(&next, self.time, &self.runtime)?;
        }
        self.primary_flux = next;
        Ok(maximum)
    }

    /// Gate F: the grid filter on a field-dependent medium.
    ///
    /// The linear polynomial with every map frozen at its tangent at the
    /// event state:
    /// - `M⁻¹` becomes `A = ∂U/∂Q`, the diagonal `1/P′(U)`;
    /// - `J` becomes `J_b = ∂v/∂b` at each sample;
    /// - the outer operators act on the actual observables `U(Q)` and `F(b)`.
    ///
    /// ```text
    /// Q ← Q − α K_t A K_t U / Λ²
    /// b ← b − α C A K_t A F(b) / Λ²,   K_t = Cᵀ W J_b C
    /// ```
    ///
    /// To first order in `α` the energy change is
    /// `−α/Λ² [(K_t U)ᵀ A (K_t U) + Fᵀ A K_t A F] ≤ 0`, because `A` and
    /// `K_t` are positive (semi)definite for every executed law. The
    /// trajectory bound `Λ = 4/dt_max²` covers the tangent over all admitted
    /// amplitudes. The correction is a `Cᵀ(·)` in `Q` and a `C(·)` in `b`,
    /// so a constant field, component totals and compatibility are kept
    /// exactly. At small amplitude every tangent is the linear map and this is
    /// the linear filter. The higher orders are not signed, so the commit
    /// keeps the existing rule: only when the nonlinear energy does not rise
    /// and the new state is inside its domain.
    fn tangent_grid_filter_corrections(
        &self,
        operator: &CanonicalTemporalWaveOperator,
        pinned: &[bool],
    ) -> Result<(Vec<f64>, Vec<f64>), WaveError> {
        let (time, runtime) = (self.time, &self.runtime);
        let field = operator.primary_field_at(&self.primary_flux, time, runtime)?;
        let tangent = operator.primary_tangent_inverse_at(&field, time, runtime)?;
        let sample_tangents =
            operator.complementary_tangents_at(&self.complementary_flux, time, runtime)?;
        let reach = operator.grid_filter_reach();
        let weighted = |values: Vec<f64>, squared: bool| {
            values
                .into_iter()
                .zip(&tangent)
                .zip(reach)
                .map(|((value, tangent), reach)| {
                    if squared {
                        value * reach * reach * tangent
                    } else {
                        value * reach * tangent
                    }
                })
                .collect::<Vec<_>>()
        };
        let stiffness = |field: &[f64]| -> Result<Vec<f64>, WaveError> {
            let flux = operator.base().compatible_flux(field)?;
            let fields = flux
                .iter()
                .zip(&sample_tangents)
                .map(|(flux, tangent)| tangent.apply(*flux))
                .collect::<Vec<_>>();
            operator.gather_force(&fields)
        };
        let free_field = field
            .iter()
            .zip(pinned)
            .map(|(value, pinned)| if *pinned { 0.0 } else { *value })
            .collect::<Vec<_>>();
        let primary_correction = stiffness(&weighted(stiffness(&free_field)?, true))?;
        let mut gathered = operator.force_at(&self.complementary_flux, time, runtime)?;
        add_restoring_force(operator, &self.integrated_field, &mut gathered)?;
        let integrated_correction = weighted(stiffness(&weighted(gathered, false))?, false);
        Ok((primary_correction, integrated_correction))
    }

    pub fn step(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
    ) -> Result<CanonicalTemporalStepAccounting, WaveError> {
        self.step_by(operator, self.time_step)
    }

    /// A state whose prescribed nodes already hold `Q = M(t) g(t)`.
    ///
    /// Anything else is not a state of the constrained system, and stepping it
    /// charges the difference to the boundary on the first step alone.
    pub fn pinned(
        mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
    ) -> Result<Self, WaveError> {
        if forcing.prescribed().len() != operator.base().degrees_of_freedom() {
            return Err(WaveError::SizeMismatch {
                expected: operator.base().degrees_of_freedom(),
                actual: forcing.prescribed().len(),
            });
        }
        let mass = operator.primary_mass_at(self.time, &self.runtime)?;
        let terms = if operator.has_field_laws {
            Some(operator.primary_terms_at(self.time, &self.runtime)?.0)
        } else {
            None
        };
        for (node, signal) in forcing.prescribed().iter().enumerate() {
            if let Some(signal) = signal {
                let value = signal.value(self.time);
                self.primary_flux[node] = match terms.as_deref() {
                    Some(terms) => {
                        operator
                            .primary_flux_and_energy_of_field(terms, node, value, &self.runtime)?
                            .0
                    }
                    None => mass[node] * value,
                };
            }
        }
        validate_finite(&self.primary_flux)?;
        Ok(self)
    }

    /// One step with prescribed data and volume sources composed into it.
    ///
    /// The ordering is the fixed path's, stage for stage, so the two can be
    /// compared directly and an inert generation reproduces
    /// `CanonicalWaveState::step_with_forcing` exactly. What changes is that
    /// every place the fixed path multiplies by the nodal mass, this one
    /// multiplies by the mass in force at that stage's own instant.
    ///
    /// That is the whole content of the composition. A prescribed node pins
    /// `Q = M(t) g(t)`, so a constant `g` over a breathing `M` still moves
    /// flux across the boundary, and the accounting has to call that
    /// prescribed exchange rather than temporal work. Sources integrate at the
    /// two endpoints as they do on the fixed path, which is what preserves a
    /// run's frozen startup envelope through a material edit.
    ///
    /// Initialization is a requirement, not a convenience: a prescribed node's
    /// initial flux must already satisfy `Q = M(t0) g(t0)`. The fixed path
    /// hides a violation by pinning before its first kick and charging the
    /// correction to prescribed exchange; this one pins at the stage, so an
    /// inconsistent start shows up as a first step that does not balance.
    /// [`Self::pinned`] builds a consistent state.
    pub fn step_with_forcing(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
    ) -> Result<CanonicalTemporalStepAccounting, WaveError> {
        self.step_with_forcing_by(operator, forcing, self.time_step)
    }

    /// Signed stepping is exposed for the reversibility gate. Production uses
    /// `step`; a negative duration applies the exact inverse composition.
    pub fn step_by(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        duration: f64,
    ) -> Result<CanonicalTemporalStepAccounting, WaveError> {
        let forcing = CanonicalForcing::none(operator.base());
        self.step_with_forcing_by(operator, &forcing, duration)
    }

    /// Signed stepping with forcing, for the reversibility gate.
    pub fn step_with_forcing_by(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        duration: f64,
    ) -> Result<CanonicalTemporalStepAccounting, WaveError> {
        if forcing.prescribed().len() != operator.base().degrees_of_freedom() {
            return Err(WaveError::Unsupported(
                "the time-driven operator cannot compose the forcing it was handed",
            ));
        }
        if !duration.is_finite()
            || duration == 0.0
            || duration.abs() > self.integrator.ceiling() * operator.maximum_time_step()
        {
            return Err(WaveError::Unsupported(
                "the signed step duration is outside what the time-driven trajectory allows",
            ));
        }
        let start_time = self.time;
        let middle_time = start_time + 0.5 * duration;
        let end_time = start_time + duration;
        if !middle_time.is_finite() || !end_time.is_finite() {
            return Err(WaveError::InvalidState);
        }
        let before = self.energy(operator)?;

        let form = self.fourth_order_form(operator);
        let mut primary = self.primary_flux.clone();
        let mut complementary = self.complementary_flux.clone();
        let mut outgoing_z = self.outgoing_z.clone();
        let mut source_work = 0.0;
        let mut prescribed_exchange = 0.0;
        let mut boundary_loss = 0.0;

        // Strang: half the dissipation, the conservative core, half again.
        // Each half map is instantaneous at the step endpoint it sits on - so
        // the temporal-work quadrature between those endpoints is untouched -
        // but it stands for evolution over its own half interval, so its rate
        // is read at that interval's midpoint. Reading it at the endpoint
        // instead would be first order for a driven loss.
        let (first_primary_loss, first_complementary_loss, first_gain) = decay(
            operator,
            &mut primary,
            &mut complementary,
            0.5 * duration,
            start_time,
            start_time + 0.25 * duration,
            &self.runtime,
        )?;
        // The conservative core runs between the two half maps, so its
        // temporal work is the trapezoid of the rate on the flux the first
        // half leaves and the flux the second half finds. Read before the
        // first half, a pumped complementary row with a loss of its own was
        // booked at first order, the splitting residual taking the rest
        // (found by PH-17, 2026-10-15).
        let (_, complementary_rate_start) =
            operator.complementary_energy_and_rate(&complementary, start_time, &self.runtime)?;

        // Both kicks pin and sample at their own stage instant, which is the
        // step's endpoints - the same two instants the autonomous extension
        // stages at and the same two the temporal-work quadrature integrates
        // between. The fixed path instead pins the first kick half a step in,
        // which is free to choose when the mass is constant. It is not free
        // here: a pin at an instant the work quadrature does not know about
        // leaves a first-order hole in the energy balance, measured at order
        // 0.99 before this was moved.
        // The short-wave viscosity of a self-oscillating medium or a
        // short-wave loss, split about the conservative core as the loss
        // stages are: a forward Euler half here, on the field the core starts
        // from, and after the second kick a half that predicts before it
        // applies. Together they are second order, the core included, and
        // on the viscosity alone they are `1 − x + x²/2` of a step. The core
        // itself is left whole, so its energy identity, and the balance,
        // close as they do without the viscosity. Read once on the drift's
        // midpoint field and applied after the second kick, as it was, the
        // step was first order.
        let (mut short_wave_gain, mut short_wave_loss) = (0.0, 0.0);
        if operator.has_short_wave() {
            let (gain, loss) = short_wave_half(
                operator,
                &mut primary,
                forcing,
                0.5 * duration,
                start_time,
                false,
                &self.runtime,
            )?;
            short_wave_gain += gain;
            short_wave_loss += loss;
        }
        // Without a wall the trapezoid wall step is the half kicks' step.
        let trapezoid =
            self.wall_step == CanonicalWallStep::Trapezoid && operator.base().has_walls();
        let wall_start = trapezoid.then(|| (primary.clone(), outgoing_z.clone()));
        let mut first_force = operator.force_at(&complementary, start_time, &self.runtime)?;
        add_gap_force(operator, &self.thin_gap_jump, &mut first_force)?;
        add_restoring_force(operator, &self.integrated_field, &mut first_force)?;
        let mut first_source = forcing.integrated_rate(start_time)?;
        if form.is_some() {
            fourth_order_source(forcing, start_time, duration, &mut first_source)?;
        }
        if form == Some(FourthOrderForm::Kick) {
            let wall_rate = trapezoid
                .then(|| {
                    wall_rate_at(
                        operator,
                        forcing,
                        &primary,
                        &outgoing_z,
                        start_time,
                        &self.runtime,
                    )
                })
                .transpose()?
                .map(|(rate, _)| rate);
            first_force = fourth_order_kick_force(
                operator,
                forcing,
                &first_force,
                &first_source,
                &complementary,
                &self.integrated_field,
                start_time,
                duration,
                &self.runtime,
                wall_rate.as_deref(),
            )?;
        }
        let (work, exchange, escaped) = if trapezoid {
            trapezoid_forced_first_kick(
                operator,
                &mut primary,
                &mut outgoing_z,
                &first_force,
                &first_source,
                0.5 * duration,
                forcing,
                start_time,
                &self.runtime,
            )?
        } else {
            forced_kick(
                operator,
                &mut primary,
                &mut outgoing_z,
                &first_force,
                &first_source,
                0.5 * duration,
                forcing,
                start_time,
                &self.runtime,
            )?
        };
        source_work += work;
        prescribed_exchange += exchange;
        boundary_loss += escaped;
        validate_finite(&primary)?;

        let (_, primary_rate_middle) =
            operator.primary_energy_and_rate(&primary, middle_time, &self.runtime)?;
        // The gap's own displacement drifts on the same field and over the
        // same interval as the complementary flux does: both are the drift
        // subflow, and splitting them would break the exactness the local gap
        // split is admitted for, so both read the one field built here.
        //
        // A prescribed node's field during the drift is its signal at the
        // drift's instant. Its flux is pinned at the endpoints, where the
        // kicks and the work quadrature stage, so reading the field back from
        // that flux would hand the drift `g(t_n)` - and, under a breathing
        // mass, `M(t_n) g(t_n) / M(t_n+½)` - which is first order in both the
        // trajectory and the balance. The energy that crosses the pin this way
        // is the pinned nodes' force work, which the kicks already charge to
        // the prescribed exchange.
        let midpoint_field = {
            let mut field = operator.primary_field_at(&primary, middle_time, &self.runtime)?;
            for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
                if let Some(signal) = signal {
                    *value = signal.value(middle_time);
                }
            }
            field
        };
        // Everything that drifts reads the integrator's field.
        let drift_field = if form == Some(FourthOrderForm::Drift) {
            fourth_order_temporal_field(
                operator,
                forcing,
                &midpoint_field,
                &complementary,
                &self.integrated_field,
                middle_time,
                duration,
                &self.runtime,
                trapezoid.then_some(TemporalWallAcceleration {
                    outgoing_z: &outgoing_z,
                    force: &first_force,
                }),
            )?
        } else {
            let mut field = midpoint_field.clone();
            if form == Some(FourthOrderForm::Kick) {
                // The kick form's drift reads the leapfrog's predictor, which
                // stands `h²/8 · ü` below the midpoint field; a pinned node
                // reads its signal expanded the same way.
                for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
                    if let Some(signal) = signal
                        && !pins_read_plainly()
                    {
                        *value -= (signal.value(middle_time + duration) - 2.0 * *value
                            + signal.value(middle_time - duration))
                            / 8.0;
                    }
                }
            }
            field
        };
        let mut gap_jump = self.thin_gap_jump.clone();
        if !gap_jump.is_empty() {
            for (sample, jump) in operator.base().thin_gap_samples().iter().zip(&mut gap_jump) {
                *jump += duration
                    * (drift_field[sample.left_node as usize]
                        - drift_field[sample.right_node as usize]);
            }
            validate_finite(&gap_jump)?;
        }
        operator.drift_on(&mut complementary, &drift_field, duration)?;
        // The integrated field drifts with `b`, on the same midpoint field and
        // over the same interval: `ṙ = u` is the same subflow as `ḃ = ηCu`.
        let mut integrated = self.integrated_field.clone();
        for (value, field) in integrated.iter_mut().zip(&drift_field) {
            *value += duration * field;
        }
        validate_finite(&integrated)?;
        let (_, complementary_rate_end) =
            operator.complementary_energy_and_rate(&complementary, end_time, &self.runtime)?;
        let mut second_force = operator.force_at(&complementary, end_time, &self.runtime)?;
        add_gap_force(operator, &gap_jump, &mut second_force)?;
        add_restoring_force(operator, &integrated, &mut second_force)?;
        let mut second_source = forcing.integrated_rate(end_time)?;
        if form.is_some() {
            fourth_order_source(forcing, end_time, duration, &mut second_source)?;
        }
        if form == Some(FourthOrderForm::Kick) {
            let wall_rate = trapezoid
                .then(|| {
                    wall_rate_at(
                        operator,
                        forcing,
                        &primary,
                        &outgoing_z,
                        end_time,
                        &self.runtime,
                    )
                })
                .transpose()?
                .map(|(rate, _)| rate);
            second_force = fourth_order_kick_force(
                operator,
                forcing,
                &second_force,
                &second_source,
                &complementary,
                &integrated,
                end_time,
                duration,
                &self.runtime,
                wall_rate.as_deref(),
            )?;
        }
        let (work, exchange, escaped) = if trapezoid {
            trapezoid_forced_second_kick(
                operator,
                &mut primary,
                &mut outgoing_z,
                &second_force,
                &second_source,
                0.5 * duration,
                forcing,
                end_time,
                &self.runtime,
            )?
        } else {
            forced_kick(
                operator,
                &mut primary,
                &mut outgoing_z,
                &second_force,
                &second_source,
                0.5 * duration,
                forcing,
                end_time,
                &self.runtime,
            )?
        };
        source_work += work;
        prescribed_exchange += exchange;
        boundary_loss += escaped;
        validate_finite(&primary)?;
        if let Some((start_primary, start_z)) = &wall_start {
            let (loss, exchange) = trapezoid_forced_wall_loss(
                operator,
                (start_primary, start_z),
                (&primary, &outgoing_z),
                start_time,
                end_time,
                duration,
                forcing,
                &self.runtime,
            )?;
            boundary_loss += loss;
            prescribed_exchange += exchange;
        }
        if operator.has_short_wave() {
            let (gain, loss) = short_wave_half(
                operator,
                &mut primary,
                forcing,
                0.5 * duration,
                end_time,
                true,
                &self.runtime,
            )?;
            short_wave_gain += gain;
            short_wave_loss += loss;
        }

        let (second_primary_loss, second_complementary_loss, second_gain) = decay(
            operator,
            &mut primary,
            &mut complementary,
            0.5 * duration,
            end_time,
            start_time + 0.75 * duration,
            &self.runtime,
        )?;
        let primary_loss = first_primary_loss + second_primary_loss;
        let active_gain = first_gain + second_gain + short_wave_gain;
        let complementary_loss = first_complementary_loss + second_complementary_loss;

        // Measured like `before`, stores included. Leaving them out charged
        // every gap spring and pole current to the splitting residual.
        let after = operator.energy_at(&primary, &complementary, end_time, &self.runtime)?
            + history_energy_of(operator, &gap_jump, &outgoing_z, &integrated);
        let temporal_work = duration
            * (0.5 * complementary_rate_start + primary_rate_middle + 0.5 * complementary_rate_end);
        let energy_change = after - before;
        let accounting = CanonicalTemporalStepAccounting {
            temporal_work,
            source_work,
            primary_loss,
            complementary_loss,
            boundary_loss,
            prescribed_exchange,
            active_gain,
            short_wave_loss,
            edit_exchange: 0.0,
            energy_change,
            splitting_residual: energy_change
                - temporal_work
                - source_work
                - prescribed_exchange
                - active_gain
                + primary_loss
                + complementary_loss
                + boundary_loss
                + short_wave_loss,
        };
        if !accounting.temporal_work.is_finite()
            || !accounting.source_work.is_finite()
            || !accounting.primary_loss.is_finite()
            || !accounting.complementary_loss.is_finite()
            || !accounting.boundary_loss.is_finite()
            || !accounting.prescribed_exchange.is_finite()
            || !accounting.active_gain.is_finite()
            || !accounting.short_wave_loss.is_finite()
            || !accounting.energy_change.is_finite()
            || !accounting.splitting_residual.is_finite()
        {
            return Err(WaveError::InvalidState);
        }
        self.primary_flux = primary;
        self.complementary_flux = complementary;
        self.thin_gap_jump = gap_jump;
        self.outgoing_z = outgoing_z;
        self.integrated_field = integrated;
        self.time = end_time;
        Ok(accounting)
    }
}

/// The fourth-order kick force `F̃ = F + dt²/12 · L_b u̇` at the kick's own
/// instant, `u̇ = M⁻¹(s − F)` at
/// a free node and the signal's central difference at a prescribed one, `L_b`
/// the stiffness of everything that drifts at the kick's `b` and `r`. Over a
/// linear mass it is the gradient of `U − dt²/24 · Fᵀ M⁻¹ F`, so a
/// stiffness-side or restoring law keeps the step symplectic.
#[allow(clippy::too_many_arguments)]
fn fourth_order_kick_force(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    force: &[f64],
    source: &[f64],
    complementary: &[Point2],
    integrated: &[f64],
    time: f64,
    duration: f64,
    runtime: &CanonicalMaterialRuntimeState,
    wall_rate: Option<&[f64]>,
) -> Result<Vec<f64>, WaveError> {
    let base = operator.base();
    let mass = operator.primary_mass_at(time, runtime)?;
    // Under the trapezoid wall step a wall node's rate carries the wall's own
    // `G X` beside `s − F`, as the drift form's `ũ` carries its acceleration.
    let rate = force
        .iter()
        .zip(source)
        .zip(&mass)
        .zip(forcing.prescribed())
        .enumerate()
        .map(|(node, (((force, source), mass), signal))| match signal {
            Some(signal) => {
                (signal.value(time + duration) - signal.value(time - duration)) / (2.0 * duration)
            }
            None => (source - force + wall_rate.map_or(0.0, |rate| rate[node])) / mass,
        })
        .collect::<Vec<_>>();
    let tangents = operator.complementary_tangents_at(complementary, time, runtime)?;
    let flux = base.compatible_flux(&rate)?;
    let fields = flux
        .iter()
        .zip(&tangents)
        .map(|(flux, tangent)| tangent.apply(*flux))
        .collect::<Vec<_>>();
    let mut stiffness = operator.gather_force(&fields)?;
    for sample in base.thin_gap_samples() {
        let (left, right) = (sample.left_node as usize, sample.right_node as usize);
        let value = sample.stiffness * (rate[left] - rate[right]);
        stiffness[left] += value;
        stiffness[right] -= value;
    }
    if operator.has_restoring() {
        for (contribution, sample) in base
            .primary_contributions()
            .iter()
            .zip(operator.primary.iter())
        {
            if sample.restoring.is_none() {
                continue;
            }
            let node = contribution.node as usize;
            stiffness[node] += contribution.geometric_weight
                * contribution.reference_coefficient
                * sample.restoring.curvature(integrated[node])
                * rate[node];
        }
    }
    let scale = duration * duration / 12.0;
    let corrected = force
        .iter()
        .zip(&stiffness)
        .map(|(force, stiffness)| force + scale * stiffness)
        .collect::<Vec<_>>();
    validate_finite(&corrected)?;
    Ok(corrected)
}

/// The fourth-order drift field on a time-driven or field-dependent
/// generation: `ũ = u − dt²/12 · A (L u − ṡ)` at a free node, where `A` is
/// `∂u/∂Q` at the midpoint (the inverse mass, or a field law's inverse
/// tangent) and `L` the stiffness of everything that drifts: the bulk through
/// each sample's tangent `J_b` at the current flux and the midpoint instant,
/// the gap springs, and the restoring law's `m₀ V″(r)` at the step's `r`. A
/// prescribed node reads its signal less `h²/24` of its second difference,
/// the offset the free nodes' `ũ` carries.
///
/// With `L` independent of what the drift moves (a linear bulk, linear gaps,
/// Klein-Gordon) this is the gradient of the modified store
/// `E_Q − dt²/24 · uᵀ L u`, so the step stays symplectic under any
/// mass-side law. A stiffness-side law or a nonlinear restoring law freezes
/// its tangent at the step's start.
#[allow(clippy::too_many_arguments)]
fn fourth_order_temporal_field(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    field: &[f64],
    complementary: &[Point2],
    integrated: &[f64],
    middle_time: f64,
    duration: f64,
    runtime: &CanonicalMaterialRuntimeState,
    wall: Option<TemporalWallAcceleration<'_>>,
) -> Result<Vec<f64>, WaveError> {
    let base = operator.base();
    let tangents = operator.complementary_tangents_at(complementary, middle_time, runtime)?;
    let flux = base.compatible_flux(field)?;
    let fields = flux
        .iter()
        .zip(&tangents)
        .map(|(flux, tangent)| tangent.apply(*flux))
        .collect::<Vec<_>>();
    let mut stiffness = operator.gather_force(&fields)?;
    for sample in base.thin_gap_samples() {
        let (left, right) = (sample.left_node as usize, sample.right_node as usize);
        let value = sample.stiffness * (field[left] - field[right]);
        stiffness[left] += value;
        stiffness[right] -= value;
    }
    if operator.has_restoring() {
        for (contribution, sample) in base
            .primary_contributions()
            .iter()
            .zip(operator.primary.iter())
        {
            if sample.restoring.is_none() {
                continue;
            }
            let node = contribution.node as usize;
            stiffness[node] += contribution.geometric_weight
                * contribution.reference_coefficient
                * sample.restoring.curvature(integrated[node])
                * field[node];
        }
    }
    let inverse = if operator.has_field_laws() {
        operator.primary_tangent_inverse_at(field, middle_time, runtime)?
    } else {
        operator
            .primary_mass_at(middle_time, runtime)?
            .into_iter()
            .map(|mass| 1.0 / mass)
            .collect()
    };
    let wall_share = match wall {
        Some(wall) => temporal_wall_acceleration(
            operator,
            forcing,
            field,
            &wall,
            &stiffness,
            &inverse,
            middle_time,
            duration,
        )?,
        None => Vec::new(),
    };
    if !forcing.sources().is_empty() {
        let later = forcing.integrated_rate(middle_time + 0.5 * duration)?;
        let earlier = forcing.integrated_rate(middle_time - 0.5 * duration)?;
        for ((value, later), earlier) in stiffness.iter_mut().zip(later).zip(earlier) {
            *value -= (later - earlier) / duration;
        }
    }
    let scale = duration * duration / 12.0;
    let corrected = field
        .iter()
        .zip(&stiffness)
        .zip(&inverse)
        .zip(forcing.prescribed())
        .map(|(((field, stiffness), inverse), signal)| match signal {
            // A free node's `ũ` stands `h²/24 · ü` below its midpoint field,
            // the predictor's `−h²/8` and the correction's `+h²/12`; a pinned
            // node reads its signal expanded the same way.
            Some(signal) => {
                let value = signal.value(middle_time);
                if pins_read_plainly() {
                    value
                } else {
                    value
                        - (signal.value(middle_time + duration) - 2.0 * value
                            + signal.value(middle_time - duration))
                            / 24.0
                }
            }
            None => field - scale * stiffness * inverse,
        })
        .collect::<Vec<_>>();
    let mut corrected = corrected;
    for (node, share) in wall_share {
        corrected[node] += share;
    }
    validate_finite(&corrected)?;
    Ok(corrected)
}

/// What the trapezoid wall step's drift reads beside the field to give a
/// wall node its share of `dt²/12 · ü`: the pole currents after the first
/// kick and that kick's force.
struct TemporalWallAcceleration<'a> {
    outgoing_z: &'a [f64],
    force: &'a [f64],
}

/// The walls' share of the drift's `dt²/12 · ü` at their free nodes on a
/// driven generation: `dt²/12 · A (G Ẋ)_Q`, `A = ∂u/∂Q` at the middle, with
/// `Ẋ = G X + E (s − F)` at the drift's field `U` and `F` at the drift's
/// middle, the first kick's force advanced half a step by `L u`. The
/// generator reads a field, so the rate it is applied to is `u̇ = A Q̇`, and a
/// pinned node's `u̇` is its signal's; see the fixed path's
/// `wall_acceleration`.
#[allow(clippy::too_many_arguments)]
fn temporal_wall_acceleration(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    field: &[f64],
    wall: &TemporalWallAcceleration<'_>,
    stiffness: &[f64],
    inverse: &[f64],
    middle_time: f64,
    duration: f64,
) -> Result<Vec<(usize, f64)>, WaveError> {
    let base = operator.base();
    let scale = duration * duration / 12.0;
    let source = if forcing.sources().is_empty() {
        None
    } else {
        Some(forcing.integrated_rate(middle_time)?)
    };
    // `u̇` at a node whose wall rate there is `held`, in flux units.
    let field_rate = |node: usize, held: f64| match forcing.prescribed()[node] {
        Some(signal) => {
            (signal.value(middle_time + 0.5 * duration)
                - signal.value(middle_time - 0.5 * duration))
                / duration
        }
        None => {
            inverse[node]
                * (held + source.as_ref().map_or(0.0, |source| source[node])
                    - (wall.force[node] + 0.5 * duration * stiffness[node]))
        }
    };
    let mut on_trace = vec![false; field.len()];
    if let Some(boundary) = base.outgoing_boundary() {
        for node in boundary.trace_nodes() {
            on_trace[*node as usize] = true;
        }
    }
    let mut share = Vec::new();
    for (node, damping) in base.first_order_boundary_damping().iter().enumerate() {
        if *damping > 0.0 && !on_trace[node] && forcing.prescribed()[node].is_none() {
            let rate = field_rate(node, -damping * field[node]);
            share.push((node, scale * inverse[node] * (-damping * rate)));
        }
    }
    if let Some(boundary) = base.outgoing_boundary() {
        let unit_mass = vec![1.0; base.degrees_of_freedom()];
        let held = apply_outgoing_generator(
            base,
            boundary,
            &unit_mass,
            &trace_state(boundary, field, wall.outgoing_z)?,
        )?;
        let mut rate = held.clone();
        for (position, node) in boundary.trace_nodes().iter().enumerate() {
            rate[position] = field_rate(*node as usize, held[position]);
        }
        let acceleration = apply_outgoing_generator(base, boundary, &unit_mass, &rate)?;
        for (position, node) in boundary.trace_nodes().iter().enumerate() {
            let node = *node as usize;
            if forcing.prescribed()[node].is_none() {
                share.push((node, scale * inverse[node] * acceleration[position]));
            }
        }
    }
    Ok(share)
}

/// The stores the bulk fields do not hold: the gap springs, the outgoing pole
/// currents (already in energy coordinates, so a plain sum of squares) and the
/// restoring potential on the integrated field.
fn history_energy_of(
    operator: &CanonicalTemporalWaveOperator,
    gaps: &[f64],
    poles: &[f64],
    integrated: &[f64],
) -> f64 {
    let gaps = gaps
        .iter()
        .zip(operator.base().thin_gap_samples())
        .map(|(jump, sample)| 0.5 * sample.stiffness * jump * jump)
        .sum::<f64>();
    let poles = poles.iter().map(|value| 0.5 * value * value).sum::<f64>();
    gaps + poles + operator.restoring_energy(integrated)
}

/// The lowest primary tangent factor, or one where no row has any samples.
fn primary_floor_of(minimum: f64) -> f64 {
    if minimum.is_finite() && minimum > 0.0 {
        minimum
    } else {
        1.0
    }
}

/// Adds the thin-gap spring force, which pushes the two sides of a trace apart
/// in proportion to the field jump the gap has integrated.
fn add_gap_force(
    operator: &CanonicalTemporalWaveOperator,
    gap_jump: &[f64],
    force: &mut [f64],
) -> Result<(), WaveError> {
    if gap_jump.is_empty() {
        return Ok(());
    }
    if gap_jump.len() != operator.base().thin_gap_samples().len() {
        return Err(WaveError::InvalidState);
    }
    for (sample, jump) in operator.base().thin_gap_samples().iter().zip(gap_jump) {
        let value = sample.stiffness * jump;
        force[sample.left_node as usize] += value;
        force[sample.right_node as usize] -= value;
    }
    validate_finite(force)
}

/// [`add_restoring_force`], stopping between contributions on `pace`.
async fn add_restoring_force_paced(
    operator: &CanonicalTemporalWaveOperator,
    integrated: &[f64],
    force: &mut [f64],
    pace: &Pace,
) -> Result<(), WaveError> {
    if !operator.has_restoring() {
        return Ok(());
    }
    for (total, value) in force
        .iter_mut()
        .zip(operator.restoring_force_paced(integrated, pace).await?)
    {
        *total += value;
    }
    validate_finite(force)
}

/// Adds the restoring force on the integrated field, which acts like a spring
/// on `r` in the same kick slot as the gap springs.
fn add_restoring_force(
    operator: &CanonicalTemporalWaveOperator,
    integrated: &[f64],
    force: &mut [f64],
) -> Result<(), WaveError> {
    if !operator.has_restoring() {
        return Ok(());
    }
    for (total, value) in force.iter_mut().zip(operator.restoring_force(integrated)?) {
        *total += value;
    }
    validate_finite(force)
}

/// The grid filter's reach at each node over everything this generation's
/// maps can do, so one bound serves every event instant.
///
/// A sample enters at the largest map its coefficient reaches over the drive,
/// the switch and the field: `1/ĥ_min` of its reference, `ĥ` the tangent in
/// units of the base coefficient. A field law's tangent also turns with the
/// flux, by the spread of the field's own tangents at the drive's largest
/// map, `(1/t_min)(1/f_min − 1/f_max)`; at zero response that is zero and the
/// sample is the linear one. A node enters at the least mass its
/// contributions reach, and a restoring law adds `Σ m₀ V″_max / m_min` to its
/// row, as the step bound adds the curvature to the ceiling. The step bound
/// uses the same minima, node by node (`per_node_eigenvalue_bound`).
async fn trajectory_grid_filter_reach(
    base: &CanonicalWaveOperator,
    primary: &TemporalSites<TemporalPrimarySample>,
    complementary: &TemporalSites<TemporalComplementarySample>,
    pace: &Pace,
) -> Result<Vec<f64>, WaveError> {
    let lowest = lowest_tangent;
    let TrajectoryMasses {
        minimum: minimum_mass,
        curvature,
        ..
    } = trajectory_masses(base, primary, pace).await;
    let mut bounds = Vec::with_capacity(complementary.len());
    for sample in complementary.iter() {
        let law = sample.coefficient.law;
        let low = lowest(law);
        let turning = match law.field.tangent_range(law.inverted) {
            Some((field_low, field_high)) if law.field != FieldLawValues::Linear => {
                // `low = f_min t_min`, so `1/t_min = f_min / low`.
                (1.0 - field_low / field_high) / low
            }
            _ => 0.0,
        };
        bounds.push(FilterSampleBound {
            largest: 1.0 / low,
            turning,
        });
        pace.tick(2).await;
    }
    grid_filter_reach_paced(
        base.element_nodes(),
        base.constitutive_samples(),
        |sample| bounds[sample],
        &minimum_mass,
        &curvature,
        pace,
    )
    .await
}

/// The lowest factor a coefficient law's tangent reaches over its drive, its
/// switch and its field, or one where it names none.
fn lowest_tangent(law: CoefficientLawValues) -> f64 {
    law.tangent_range()
        .map(|range| range.0)
        .filter(|low| low.is_finite() && *low > 0.0)
        .unwrap_or(1.0)
}

/// Each node's mass as authored, the least its contributions reach over the
/// trajectory, and its restoring curvature over that least mass.
struct TrajectoryMasses {
    reference: Vec<f64>,
    minimum: Vec<f64>,
    curvature: Vec<f64>,
}

async fn trajectory_masses(
    base: &CanonicalWaveOperator,
    primary: &TemporalSites<TemporalPrimarySample>,
    pace: &Pace,
) -> TrajectoryMasses {
    let mut reference = vec![0.0; base.degrees_of_freedom()];
    let mut minimum = vec![0.0; base.degrees_of_freedom()];
    let mut restoring = vec![0.0; base.degrees_of_freedom()];
    for (contribution, sample) in base.primary_contributions().iter().zip(primary.iter()) {
        let authored = contribution.geometric_weight * contribution.reference_coefficient;
        let node = contribution.node as usize;
        reference[node] += authored;
        minimum[node] += authored * lowest_tangent(sample.coefficient.law);
        restoring[node] += authored * sample.restoring.curvature_bound();
        pace.tick(2).await;
    }
    let curvature = restoring
        .iter()
        .zip(&minimum)
        .map(|(restoring, mass)| restoring / mass)
        .collect();
    pace.tick(base.degrees_of_freedom()).await;
    TrajectoryMasses {
        reference,
        minimum,
        curvature,
    }
}

/// The largest eigenvalue any instant of the trajectory can give the step,
/// bounded node by node, or `None` where a row has no finite bound.
///
/// At every instant `xᵀM(t)x ≥ Σᵢ mᵢ,min xᵢ²`, each node at the least mass its
/// contributions reach, and `xᵀK(t)x ≤ xᵀK_S x`, `K_S` the stiffness with every
/// sample at the largest map it reaches, since each sample's share `w Cᵀ J C`
/// is positive semidefinite. So the largest `λ` of `M(t)⁻¹K(t)` is at most
/// that of `(K_S, M_min)`, which Gershgorin bounds row by row: the row's
/// `Σⱼ |K_S,ij|` over the node's own least mass, plus its restoring curvature.
/// The assembled rows are the fixed ceiling's own, over its lumped mass,
/// scaled by the node's authored over least mass; `K_S` is `K` plus each
/// driven sample's `(S − 1) w Cᵀ J C`, added where it lands. A driven region
/// that stays slower than what surrounds it, even at its drive's lowest,
/// then leaves the ceiling to the surroundings.
async fn per_node_eigenvalue_bound(
    base: &CanonicalWaveOperator,
    quadratic: &QuadraticWaveOperator,
    primary: &TemporalSites<TemporalPrimarySample>,
    complementary: &TemporalSites<TemporalComplementarySample>,
    pace: &Pace,
) -> Result<Option<f64>, WaveError> {
    let masses = trajectory_masses(base, primary, pace).await;
    let rows = trajectory_stiffness_rows(base, quadratic, &masses, complementary, pace).await?;
    let mut largest = 0.0_f64;
    for (row, stiffness) in rows.iter().enumerate() {
        let bound = stiffness + masses.curvature[row];
        if !bound.is_finite() || bound < 0.0 {
            return Ok(None);
        }
        largest = largest.max(bound);
    }
    pace.tick(rows.len()).await;
    Ok((largest > 0.0).then_some(largest))
}

/// Each row's `Σⱼ |K_S,ij|` over the node's least mass: the stiffness part of
/// [`per_node_eigenvalue_bound`]'s Gershgorin rows, with every sample at the
/// largest map and every node at the least mass the trajectory reaches. A
/// row may be infinite where a law names no bound.
async fn trajectory_stiffness_rows(
    base: &CanonicalWaveOperator,
    quadratic: &QuadraticWaveOperator,
    masses: &TrajectoryMasses,
    complementary: &TemporalSites<TemporalComplementarySample>,
    pace: &Pace,
) -> Result<Vec<f64>, WaveError> {
    if quadratic.degrees_of_freedom() != base.degrees_of_freedom() {
        return Err(WaveError::InvalidState);
    }
    let (offsets, columns, lumped) = (
        quadratic.row_offsets(),
        quadratic.columns(),
        quadratic.lumped_mass(),
    );
    // The assembled values, copied a slice at a time once a driven sample
    // first changes them: 1.7 million at 88,000 nodes, a 13 MiB copy.
    let mut driven: Option<Vec<f64>> = None;
    for (index, (sample, temporal)) in base
        .constitutive_samples()
        .iter()
        .zip(complementary.iter())
        .enumerate()
    {
        pace.tick(1).await;
        let extra = 1.0 / lowest_tangent(temporal.coefficient.law) - 1.0;
        if extra <= 0.0 {
            continue;
        }
        if driven.is_none() {
            let assembled = quadratic.stiffness_values();
            let mut copy = Vec::with_capacity(assembled.len());
            for slice in assembled.chunks(1 << 14) {
                copy.extend_from_slice(slice);
                pace.tick(slice.len()).await;
            }
            driven = Some(copy);
        }
        let values = driven.as_mut().expect("copied just above");
        let nodes = base.element_nodes()[index / 6];
        let curls = sample.curls();
        for (row, row_curl) in nodes.iter().zip(curls) {
            let row = *row as usize;
            let entries = offsets[row] as usize..offsets[row + 1] as usize;
            let mapped = sample.complementary_inverse.apply(*row_curl);
            for (column, column_curl) in nodes.iter().zip(curls) {
                let entry = columns[entries.clone()]
                    .binary_search(column)
                    .map_err(|_| WaveError::InvalidState)?;
                values[entries.start + entry] +=
                    extra * sample.integration_weight * mapped.dot(*column_curl);
            }
        }
        // An element's seven rows by seven columns.
        pace.tick(49).await;
    }
    let stiffness = driven
        .as_deref()
        .unwrap_or_else(|| quadratic.stiffness_values());
    let mut rows = Vec::with_capacity(lumped.len());
    for row in 0..lumped.len() {
        let entries = &stiffness[offsets[row] as usize..offsets[row + 1] as usize];
        let sum = entries.iter().map(|value| value.abs()).sum::<f64>();
        rows.push(sum / lumped[row] * (masses.reference[row] / masses.minimum[row]));
        pace.tick(entries.len() + 1).await;
    }
    Ok(rows)
}

/// Gate O: a self-oscillating law's short-wave limit.
///
/// The step a generation with a field law takes, over the leapfrog bound.
/// Over a long run at 1.2 the field-dependent media gained energy 10 to
/// 4,000 times as fast as at 0.9 (Kerr on the mass side +2.2e2 by t = 160
/// against +5.4e-2), where linear media and the restoring laws stayed
/// bounded, so these keep the leapfrog-era step
/// (`docs/spikes/funfern-fourth-order-step.md`, "The larger step").
pub const FIELD_LAW_STEP_SHARE: f64 = 0.9;

/// The van der Pol rate is local, so it lifts every nodal pattern alike,
/// including those near the mesh's own ceiling. In the continuum a wave that
/// short would travel out of wherever the main oscillation leaves the gain
/// unsaturated; on the mesh it has almost no group velocity, so it stays and
/// lases: at a region's rim, at a node of a standing pattern. A viscous
/// stress `τ η C u` on the gradient, `Cᵀ W v(τ η C u)` in the kick's slot,
/// damps a mode of stiffness eigenvalue `λ` at `τλ/2` against the gain's
/// `γ₀/2`. Each element's `τ` is `κ γ₀ / G`, with `G` the largest Gershgorin
/// bound `Σ|K_ij| / m_i` on its nodes, so the damping outweighs the gain
/// near that element's own ceiling whatever its size or speed, trims a
/// resolved wave by the square of its share of the ceiling, and vanishes as
/// the mesh refines. A uniform oscillation has no gradient and feels none of
/// it. The step is explicit, so `τ G` is capped at `1/h_max`, the largest
/// step; past a gain of `1/(κ h_max)` the suppression is partial. Not every such pattern is a
/// defect in the continuum, only the ones the mesh cannot carry.
///
/// A material's authored short-wave loss α is the same stress at
/// `τ G = α/h_max`, added to the van der Pol term under the same cap: a mode
/// at the element's ceiling decays at about `α/(2 h_max)`.
///
/// Beside a field law the node's field is no longer its flux over a fixed
/// mass: a stiffening law in the kick's slot or a softening one in the
/// mass's raises the effective `G`, and the explicit cap has to see that. There
/// `G` is the row the step's own bound uses, `rows`
/// ([`trajectory_stiffness_rows`]): every sample at the largest map and every
/// node at the least mass its laws reach. The stress itself reads the
/// complementary map without the field law's tangent, so this overstates the
/// viscous operator's reach a little and the cap errs safe. Without a field
/// law `rows` is `None` and `G` is the assembled row, as it always was.
///
/// It stops between units of its work.
async fn short_wave_viscosity_paced(
    base: &CanonicalWaveOperator,
    quadratic: &QuadraticWaveOperator,
    primary: &TemporalSites<TemporalPrimarySample>,
    element_short_wave: &[f64],
    maximum_time_step: f64,
    rows: Option<&[f64]>,
    pace: &Pace,
) -> Result<Vec<f64>, WaveError> {
    if quadratic.degrees_of_freedom() != base.degrees_of_freedom() {
        return Err(WaveError::InvalidState);
    }
    let mut gain = vec![0.0_f64; base.element_nodes().len()];
    for (contribution, sample) in base.primary_contributions().iter().zip(primary.iter()) {
        if matches!(sample.loss.law.rate, RateLawValues::VanDerPol { .. }) {
            let element = contribution.element as usize;
            gain[element] = gain[element].max(sample.loss.base_rate);
        }
        pace.tick(1).await;
    }
    let (offsets, stiffness, mass) = (
        quadratic.row_offsets(),
        quadratic.stiffness_values(),
        quadratic.lumped_mass(),
    );
    let gershgorin = |node: usize| match rows {
        Some(rows) => rows[node],
        None => {
            (offsets[node] as usize..offsets[node + 1] as usize)
                .map(|entry| stiffness[entry].abs())
                .sum::<f64>()
                / mass[node]
        }
    };
    let ceiling = 1.0 / maximum_time_step;
    let mut viscosity = vec![0.0; base.constitutive_samples().len()];
    for (index, value) in viscosity.iter_mut().enumerate() {
        pace.tick(7).await;
        let element = index / 6;
        let authored = element_short_wave.get(element).copied().unwrap_or(0.0);
        if gain[element] <= 0.0 && authored <= 0.0 {
            continue;
        }
        let bound = base.element_nodes()[element]
            .iter()
            .map(|node| gershgorin(*node as usize))
            .fold(0.0_f64, f64::max);
        if bound > 0.0 && bound.is_finite() {
            let reach = SHORT_WAVE_VISCOSITY * gain[element] + authored * ceiling;
            *value = reach.min(ceiling) / bound;
        }
    }
    validate_finite(&viscosity)?;
    Ok(viscosity)
}

/// The nodes a van der Pol channel makes active, as the device marks them: a
/// contribution carrying the law at a positive rate.
async fn active_nodes(
    base: &CanonicalWaveOperator,
    primary: &TemporalSites<TemporalPrimarySample>,
    pace: &Pace,
) -> Vec<bool> {
    let mut active = vec![false; base.degrees_of_freedom()];
    for (contribution, sample) in base.primary_contributions().iter().zip(primary.iter()) {
        if matches!(sample.loss.law.rate, RateLawValues::VanDerPol { .. })
            && sample.loss.base_rate > 0.0
        {
            active[contribution.node as usize] = true;
        }
    }
    pace.tick(primary.len()).await;
    active
}

/// One half of the short-wave viscosity's split, over `duration` at `time`,
/// and the energy it put in and took out, as [`apply_short_wave`] returns them.
/// The first half is forward Euler on the field it is handed. The second
/// predicts the flux a forward Euler half would reach and applies the force
/// read there, so that on the viscosity alone the pair is `1 − x + x²/2`.
fn short_wave_half(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    forcing: &CanonicalForcing,
    duration: f64,
    time: f64,
    predicted: bool,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64), WaveError> {
    let field = short_wave_field(operator, primary, forcing, time, runtime)?;
    let Some(mut force) = operator.short_wave_force(&field, time, runtime)? else {
        return Ok((0.0, 0.0));
    };
    if predicted {
        let mut flux = primary.to_vec();
        for ((flux, value), moved) in flux
            .iter_mut()
            .zip(&force)
            .zip(operator.short_wave_moved(forcing))
        {
            if moved {
                *flux -= duration * value;
            }
        }
        let field = short_wave_field(operator, &flux, forcing, time, runtime)?;
        force = operator
            .short_wave_force(&field, time, runtime)?
            .ok_or(WaveError::InvalidState)?;
    }
    apply_short_wave(operator, primary, &force, duration, forcing, time, runtime)
}

/// The field the short-wave stress reads: the flux's, and a pin's signal.
fn short_wave_field(
    operator: &CanonicalTemporalWaveOperator,
    primary: &[f64],
    forcing: &CanonicalForcing,
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<Vec<f64>, WaveError> {
    let mut field = operator.primary_field_at(primary, time, runtime)?;
    for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
        if let Some(signal) = signal {
            *value = signal.value(time);
        }
    }
    Ok(field)
}

/// Applies the short-wave force over `duration` and returns the energy it put
/// in at active nodes and the energy it took out elsewhere; see
/// [`CanonicalTemporalStepAccounting::short_wave_loss`] for their sign. At an
/// active node it is part of the self-oscillating law's
/// own exchange, so it is charged with that law's gain; elsewhere it is an
/// authored short-wave loss with a lane of its own. A prescribed node holds
/// its pin and an outgoing trace node is the wall's, as on the device, where
/// both are stepped outside the bulk kick.
///
/// Beside a field law a node's energy is its law's store, not `½Q²/m`, read
/// through the node's own map before and after.
fn apply_short_wave(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    force: &[f64],
    duration: f64,
    forcing: &CanonicalForcing,
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64), WaveError> {
    let mass = operator.primary_mass_at(time, runtime)?;
    let moved = operator.short_wave_moved(forcing);
    let active = |node: usize| match operator.active_nodes.get(node) {
        Some(active) => *active,
        None => operator.has_active_loss,
    };
    let terms = if operator.has_field_laws {
        Some(operator.primary_terms_at(time, runtime)?.0)
    } else {
        None
    };
    let (mut gained, mut lost) = (0.0, 0.0);
    for (node, value) in force.iter().enumerate() {
        if *value == 0.0 || !moved[node] {
            continue;
        }
        let old = primary[node];
        let next = old - duration * value;
        let change = match &terms {
            Some(terms) => {
                operator.primary_node_energy(terms, node, next, runtime)?
                    - operator.primary_node_energy(terms, node, old, runtime)?
            }
            None => 0.5 * (next * next - old * old) / mass[node],
        };
        if active(node) {
            gained += change;
        } else {
            lost -= change;
        }
        primary[node] = next;
    }
    validate_finite(primary)?;
    Ok((gained, lost))
}

/// One half of the Strang dissipation map, and the energy it removed.
///
/// `stage_time` is where the map sits, which is what the energies are measured
/// against; `rate_time` is the midpoint of the half interval it stands for,
/// which is what the decay rate is read at. On a fixed rate the two choices
/// coincide and this reduces to the fixed path's exponential exactly.
///
/// Beside a field law a node's energy is its law's store, read node by node
/// through its own map, and a van der Pol node's map follows its field; see
/// [`active_node_map`].
fn decay(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    complementary: &mut [Point2],
    duration: f64,
    stage_time: f64,
    rate_time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64, f64), WaveError> {
    if !operator.has_loss {
        return Ok((0.0, 0.0, 0.0));
    }
    let rates = operator.loss_rates_at(rate_time, runtime)?;
    let active = if operator.has_active_loss {
        Some(operator.active_loss_coefficients(rate_time, runtime)?)
    } else {
        None
    };
    let primary_before = operator
        .primary_energy_and_rate(primary, stage_time, runtime)?
        .0;
    let complementary_before = operator
        .complementary_energy_and_rate(complementary, stage_time, runtime)?
        .0;
    let primary_mass = operator.primary_mass_at(stage_time, runtime)?;
    // A store per node only matters where an active node's change has to be
    // told from a passive one's.
    let stage_terms = if operator.has_field_laws && active.is_some() {
        Some(operator.primary_terms_at(stage_time, runtime)?.0)
    } else {
        None
    };
    let node_energy = |flux: &[f64]| -> Result<Vec<f64>, WaveError> {
        if let Some(terms) = &stage_terms {
            return flux
                .iter()
                .enumerate()
                .map(|(node, flux)| operator.primary_node_energy(terms, node, *flux, runtime))
                .collect();
        }
        if operator.has_field_laws {
            return Ok(Vec::new());
        }
        Ok(flux
            .iter()
            .zip(&primary_mass)
            .map(|(flux, mass)| 0.5 * flux * flux / mass)
            .collect())
    };
    let before_nodes = node_energy(primary)?;
    match &active {
        Some((beta, alpha, mass)) => {
            let rate_terms = if operator.has_field_laws {
                Some(operator.primary_terms_at(rate_time, runtime)?.0)
            } else {
                None
            };
            for (node, flux) in primary.iter_mut().enumerate() {
                *flux = match &rate_terms {
                    Some(terms) if alpha[node] != 0.0 => {
                        active_node_map(*flux, beta[node], alpha[node], duration, |flux| {
                            operator.primary_inverse(terms, node, flux, runtime)
                        })?
                    }
                    _ => bernoulli_map(
                        *flux,
                        beta[node],
                        alpha[node] / (mass[node] * mass[node]),
                        duration,
                    ),
                };
            }
        }
        None => {
            for (flux, rate) in primary.iter_mut().zip(&rates.primary) {
                *flux *= (-duration * rate).exp();
            }
        }
    }
    for (flux, rate) in complementary.iter_mut().zip(&rates.complementary) {
        *flux = *flux * (-duration * rate).exp();
    }
    validate_finite(primary)?;
    let removed_complementary = complementary_before
        - operator
            .complementary_energy_and_rate(complementary, stage_time, runtime)?
            .0;
    let Some((_, alpha, _)) = &active else {
        let removed_primary = primary_before
            - operator
                .primary_energy_and_rate(primary, stage_time, runtime)?
                .0;
        // A passive channel cannot add energy. Anything else is a defect in
        // the rate, not a small negative to be clamped away quietly.
        if removed_primary < -1.0e-12 || removed_complementary < -1.0e-12 {
            return Err(WaveError::InvalidState);
        }
        return Ok((
            removed_primary.max(0.0),
            removed_complementary.max(0.0),
            0.0,
        ));
    };
    // An active node's change is gain, of either sign; the rest is passive.
    let after_nodes = node_energy(primary)?;
    let (mut removed_primary, mut gained) = (0.0, 0.0);
    for node in 0..primary.len() {
        let change = after_nodes[node] - before_nodes[node];
        if alpha[node] != 0.0 {
            gained += change;
        } else {
            removed_primary -= change;
        }
    }
    if removed_primary < -1.0e-12 || removed_complementary < -1.0e-12 {
        return Err(WaveError::InvalidState);
    }
    Ok((
        removed_primary.max(0.0),
        removed_complementary.max(0.0),
        gained,
    ))
}

/// A van der Pol node beside a field law over `duration`:
/// `Q̇ = −(β + α u²) Q` with `u = field(Q)` the node's own map. There is no
/// closed form, so the stage writes `α u² = k Q²` with `k = α (u/Q)²`, the
/// node's secant, and takes the exact Bernoulli map at that `k`, read at the
/// stage's midpoint flux: once from `Q₀` to a predictor, then from the mean of
/// `Q₀` and the predictor. That is second order in the stage, keeps `Q`'s sign
/// and stays bounded at any step, as the map does at any fixed `k`; a node
/// on its limit cycle, `β + α u² = 0`, is a fixed point of both passes; and on
/// a linear map `u/Q` is the node's mass and both passes are the linear map.
/// Exactly two passes, so the device can take the same two.
fn active_node_map(
    flux: f64,
    beta: f64,
    alpha: f64,
    duration: f64,
    field: impl Fn(f64) -> Result<f64, WaveError>,
) -> Result<f64, WaveError> {
    let secant = |at: f64| -> Result<f64, WaveError> {
        if at == 0.0 {
            return Ok(0.0);
        }
        let ratio = field(at)? / at;
        Ok(alpha * ratio * ratio)
    };
    let predictor = bernoulli_map(flux, beta, secant(flux)?, duration);
    Ok(bernoulli_map(
        flux,
        beta,
        secant(0.5 * (flux + predictor))?,
        duration,
    ))
}

/// Per node: the rate's constant part `β`, its `u²` coefficient `α`, and the
/// mass they were weighed by.
type ActiveLossCoefficients = (Vec<f64>, Vec<f64>, Vec<f64>);

/// `Q̇ = −(β + k Q²) Q` over `duration`, exactly: in `y = Q²` it is the
/// Bernoulli equation `ẏ = −2(β + k y) y`, whose solution keeps `Q`'s sign.
/// A van der Pol node has `β < 0` (gain below threshold) and `k > 0`.
fn bernoulli_map(flux: f64, beta: f64, k: f64, duration: f64) -> f64 {
    // The rate over the duration either way: read as `|β|·τ`, every
    // backward map took the guard and dropped `β` (NUM-14 of the 2026-10-20
    // review).
    let grown = if (beta * duration).abs() < 1.0e-12 {
        2.0 * duration
    } else {
        // `1 − e^{−2βτ}` over `β`, formed without cancellation.
        -(-2.0 * beta * duration).exp_m1() / beta
    };
    // `Q e^{−βτ}/√(1 + kQ²g)`, a multiplier on `Q` as the device forms it.
    // Formed in `y = Q²`, a flux below 1e-154 squared to nothing and the
    // map took it to zero (C8.1, 2026-11-10).
    let denominator = 1.0 + k * flux * flux * grown;
    if denominator < 0.0 || denominator.is_nan() {
        // Past where a backward map blows up, as the square's form held it.
        return flux.signum() * 0.0;
    }
    flux * ((-beta * duration).exp() / denominator.sqrt())
}

/// The field the walls read at a state at `time`: `U` of the flux each node
/// holds, and a pinned node's signal at that instant, as
/// [`crate::canonical_wave::TracePinField::Staged`] has it. The flux a pin
/// carries was pinned against another stage's map and, beside a loss, decayed
/// by the loss stage since: read as the pin's field, either is first order.
fn wall_field_at(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    primary: &[f64],
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<Vec<f64>, WaveError> {
    let mut field = operator.primary_field_at(primary, time, runtime)?;
    for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
        if let Some(signal) = signal {
            *value = signal.value(time);
        }
    }
    Ok(field)
}

/// The walls' rate `G X` at a state, in flux units, with the field the walls
/// read at `time` ([`wall_field_at`]): `−D U` at a first-order wall's node,
/// the generator on `(U, z)` along the trace. Returns the flux rates and the
/// pole currents'.
fn wall_rate_at(
    operator: &CanonicalTemporalWaveOperator,
    forcing: &CanonicalForcing,
    primary: &[f64],
    outgoing_z: &[f64],
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(Vec<f64>, Vec<f64>), WaveError> {
    let base = operator.base();
    let field = wall_field_at(operator, forcing, primary, time, runtime)?;
    let mut rate = base
        .first_order_boundary_damping()
        .iter()
        .zip(&field)
        .map(|(damping, field)| -damping * field)
        .collect::<Vec<_>>();
    let mut z_rate = Vec::new();
    if let Some(boundary) = base.outgoing_boundary() {
        let unit_mass = vec![1.0; base.degrees_of_freedom()];
        let derivative = apply_outgoing_generator(
            base,
            boundary,
            &unit_mass,
            &trace_state(boundary, &field, outgoing_z)?,
        )?;
        let trace_count = boundary.trace_nodes().len();
        for (position, node) in boundary.trace_nodes().iter().enumerate() {
            rate[*node as usize] = derivative[position];
        }
        z_rate = derivative[trace_count..].to_vec();
    }
    validate_finite(&rate)?;
    Ok((rate, z_rate))
}

/// The bulk's kick at every node, `wall_rate` added, a pinned node set to its
/// signal at `target_time`, with the work the forced kick charges: the
/// midpoint field at a linear node, the discrete gradient at a nonlinear one,
/// the signal at a pinned one. Returns the source work and what the pins put
/// in beyond the kick's own terms.
#[allow(clippy::too_many_arguments)]
fn plain_forced_kick(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    force: &[f64],
    source: &[f64],
    wall_rate: &[f64],
    duration: f64,
    forcing: &CanonicalForcing,
    target_time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64), WaveError> {
    let mass = operator.primary_mass_at(target_time, runtime)?;
    let nonlinear = if operator.has_field_laws {
        Some(operator.primary_terms_at(target_time, runtime)?.0)
    } else {
        None
    };
    let mut source_work = 0.0;
    let mut prescribed_exchange = 0.0;
    for node in 0..primary.len() {
        let old = primary[node];
        let rate = source[node] - force[node] + wall_rate[node];
        let signal = forcing.prescribed()[node];
        if let Some(terms) = nonlinear.as_deref()
            && !ConstitutiveSite::new(&terms[operator.primary_range(node)]).is_linear()
        {
            let old_energy = operator.primary_node_energy(terms, node, old, runtime)?;
            let (new, new_energy, gradient) = match signal {
                Some(signal) => {
                    let value = signal.value(target_time);
                    let (new, energy) =
                        operator.primary_flux_and_energy_of_field(terms, node, value, runtime)?;
                    (new, energy, value)
                }
                None => {
                    let new = old + duration * rate;
                    let (gradient, _) =
                        operator.primary_discrete_gradient(terms, node, old, new, runtime)?;
                    (
                        new,
                        operator.primary_node_energy(terms, node, new, runtime)?,
                        gradient,
                    )
                }
            };
            let node_source_work = duration * gradient * source[node];
            source_work += node_source_work;
            if signal.is_some() {
                prescribed_exchange +=
                    new_energy - old_energy - node_source_work + duration * gradient * force[node];
            }
            primary[node] = new;
            continue;
        }
        let new = match signal {
            Some(signal) => mass[node] * signal.value(target_time),
            None => old + duration * rate,
        };
        let midpoint_field = match signal {
            Some(signal) => signal.value(target_time),
            None => 0.5 * (old + new) / mass[node],
        };
        let node_source_work = duration * midpoint_field * source[node];
        source_work += node_source_work;
        if signal.is_some() {
            prescribed_exchange += 0.5 * (new * new - old * old) / mass[node] - node_source_work
                + duration * midpoint_field * force[node];
        }
        primary[node] = new;
    }
    validate_finite(primary)?;
    if source_work.is_finite() && prescribed_exchange.is_finite() {
        Ok((source_work, prescribed_exchange))
    } else {
        Err(WaveError::InvalidState)
    }
}

/// The trapezoid wall step's first kick on a driven generation: the plain
/// kick with the walls' explicit half `dt/2 · G X`, read at the state the
/// step starts from and the mass in force there.
#[allow(clippy::too_many_arguments)]
fn trapezoid_forced_first_kick(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    outgoing_z: &mut [f64],
    force: &[f64],
    source: &[f64],
    duration: f64,
    forcing: &CanonicalForcing,
    target_time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64, f64), WaveError> {
    let (rate, z_rate) =
        wall_rate_at(operator, forcing, primary, outgoing_z, target_time, runtime)?;
    for (z, rate) in outgoing_z.iter_mut().zip(&z_rate) {
        *z += duration * rate;
    }
    let (source_work, prescribed_exchange) = plain_forced_kick(
        operator,
        primary,
        force,
        source,
        &rate,
        duration,
        forcing,
        target_time,
        runtime,
    )?;
    Ok((source_work, prescribed_exchange, 0.0))
}

/// The trapezoid wall step's second kick on a driven generation: the plain
/// kick, then the walls' implicit half `(I − dt/2 · G) X′ = X` at the mass in
/// force at the step's end - the trapezoid rule for a wall whose admittance
/// moves with the mass. A nonlinear site reads the field the half ends with.
#[allow(clippy::too_many_arguments)]
fn trapezoid_forced_second_kick(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    outgoing_z: &mut [f64],
    force: &[f64],
    source: &[f64],
    duration: f64,
    forcing: &CanonicalForcing,
    target_time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64, f64), WaveError> {
    let base = operator.base();
    let no_rate = vec![0.0; primary.len()];
    let entered = primary.to_vec();
    let (mut source_work, prescribed_exchange) = plain_forced_kick(
        operator,
        primary,
        force,
        source,
        &no_rate,
        duration,
        forcing,
        target_time,
        runtime,
    )?;
    let kicked = primary.to_vec();
    let mass = operator.primary_mass_at(target_time, runtime)?;
    let nonlinear = if operator.has_field_laws {
        Some(operator.primary_terms_at(target_time, runtime)?.0)
    } else {
        None
    };
    let mut on_trace = vec![false; primary.len()];
    if let Some(boundary) = base.outgoing_boundary() {
        for node in boundary.trace_nodes() {
            on_trace[*node as usize] = true;
        }
    }
    for (node, damping) in base.first_order_boundary_damping().iter().enumerate() {
        if *damping == 0.0 || on_trace[node] || forcing.prescribed()[node].is_some() {
            continue;
        }
        primary[node] = match nonlinear.as_deref() {
            Some(terms)
                if !ConstitutiveSite::new(&terms[operator.primary_range(node)]).is_linear() =>
            {
                operator.implicit_damped_site(
                    terms,
                    node,
                    primary[node],
                    duration * damping,
                    runtime,
                )?
            }
            _ => primary[node] / (1.0 + duration * damping / mass[node]),
        };
    }
    if let Some(boundary) = base.outgoing_boundary() {
        let factor = crate::canonical_wave::CanonicalOutgoingMidpointFactor::prepare(
            base,
            boundary,
            2.0 * duration,
        )?;
        let nonlinear_trace = nonlinear.as_deref().filter(|terms| {
            boundary.trace_nodes().iter().any(|node| {
                !ConstitutiveSite::new(&terms[operator.primary_range(*node as usize)]).is_linear()
            })
        });
        let trace = nonlinear_trace.map(|terms| TemporalTrace {
            operator,
            terms,
            runtime,
        });
        trapezoid_trace_implicit_half(
            primary,
            outgoing_z,
            &mut None,
            &factor,
            base,
            boundary,
            &mass,
            forcing,
            trace
                .as_ref()
                .map(|trace| trace as &dyn crate::canonical_wave::TraceConstitutive),
        )?;
    }
    validate_finite(primary)?;
    // The plain kick charged the source at the field it left; the walls'
    // implicit half then moved their nodes on, and the source works over the
    // whole kick, to the field the node ends it with: at a linear node half
    // the kick's source times the field the half moved it by, at a nonlinear
    // one the discrete gradient across the whole kick in place of the plain
    // kick's (PH-05, 2026-10-15).
    for node in 0..primary.len() {
        if primary[node] == kicked[node] || source[node] == 0.0 {
            continue;
        }
        source_work += match nonlinear.as_deref() {
            Some(terms)
                if !ConstitutiveSite::new(&terms[operator.primary_range(node)]).is_linear() =>
            {
                let (whole, _) = operator.primary_discrete_gradient(
                    terms,
                    node,
                    entered[node],
                    primary[node],
                    runtime,
                )?;
                let (plain, _) = operator.primary_discrete_gradient(
                    terms,
                    node,
                    entered[node],
                    kicked[node],
                    runtime,
                )?;
                duration * source[node] * (whole - plain)
            }
            _ => 0.5 * duration * source[node] * (primary[node] - kicked[node]) / mass[node],
        };
    }
    if !source_work.is_finite() {
        return Err(WaveError::InvalidState);
    }
    Ok((source_work, prescribed_exchange, 0.0))
}

/// The trapezoid wall step's loss on a driven generation, from the state the
/// core started from and the one it ends with, each read as the walls read
/// it at its own instant ([`wall_field_at`]); see
/// `trapezoid_wall_dissipation`. Its sign is the step's, so
/// a step taken backwards books none, as the half kicks' trace does.
#[allow(clippy::too_many_arguments)]
fn trapezoid_forced_wall_loss(
    operator: &CanonicalTemporalWaveOperator,
    start: (&[f64], &[f64]),
    end: (&[f64], &[f64]),
    start_time: f64,
    end_time: f64,
    duration: f64,
    forcing: &CanonicalForcing,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64), WaveError> {
    let first = wall_field_at(operator, forcing, start.0, start_time, runtime)?;
    let last = wall_field_at(operator, forcing, end.0, end_time, runtime)?;
    let (loss, prescribed_exchange) = trapezoid_wall_dissipation(
        operator.base(),
        (&first, start.1),
        (&last, end.1),
        duration,
        forcing,
    )?;
    Ok((loss.max(0.0), prescribed_exchange))
}

/// One half kick with the sources, the pins and both walls folded into it, as
/// the fixed path's `force_coupled_kick` does.
///
/// The mass is the one in force at `target_time`, which is the instant the
/// prescribed signal is sampled at, so a pinned node's `Q` and the `M` it is
/// pinned against belong to the same moment.
#[allow(clippy::too_many_arguments)]
fn forced_kick(
    operator: &CanonicalTemporalWaveOperator,
    primary: &mut [f64],
    outgoing_z: &mut [f64],
    force: &[f64],
    source: &[f64],
    duration: f64,
    forcing: &CanonicalForcing,
    target_time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64, f64), WaveError> {
    let damping = operator.base().first_order_boundary_damping();
    let damped = damping.iter().any(|value| *value != 0.0);
    if !forcing.drives_any() && !damped && operator.base().outgoing_boundary().is_none() {
        for (flux, force) in primary.iter_mut().zip(force) {
            *flux -= duration * force;
        }
        return Ok((0.0, 0.0, 0.0));
    }
    let mass = operator.primary_mass_at(target_time, runtime)?;
    let nonlinear = if operator.has_field_laws {
        Some(operator.primary_terms_at(target_time, runtime)?.0)
    } else {
        None
    };
    let mut source_work = 0.0;
    let mut prescribed_exchange = 0.0;
    let mut boundary_loss = 0.0;

    // A second-order wall is a nonlocal implicit solve over its trace and its
    // pole currents, and the trace admittance, the modal couplings and the
    // Schur complement all scale with the nodal mass. A fixed generation
    // factorizes once at construction; a driven one cannot, because the mass
    // it is built from belongs to the stage. The trace nodes it owns are then
    // skipped by the local loop below, exactly as on the fixed path.
    let mut trace_nodes = BTreeSet::new();
    if let Some(boundary) = operator.base().outgoing_boundary() {
        let factor = crate::canonical_wave::CanonicalOutgoingMidpointFactor::prepare(
            operator.base(),
            boundary,
            duration,
        )?;
        let nonlinear_trace = nonlinear.as_deref().filter(|terms| {
            boundary.trace_nodes().iter().any(|node| {
                !ConstitutiveSite::new(&terms[operator.primary_range(*node as usize)]).is_linear()
            })
        });
        let (work, escaped, exchange) = if let Some(terms) = nonlinear_trace {
            let trace = TemporalTrace {
                operator,
                terms,
                runtime,
            };
            crate::canonical_wave::nonlinear_outgoing_kick_with(
                primary,
                outgoing_z,
                &factor,
                operator.base(),
                boundary,
                &mass,
                &trace,
                force,
                source,
                duration,
                forcing,
                target_time,
            )?
        } else {
            let mut prescribed_cache = None;
            crate::canonical_wave::force_coupled_outgoing_kick_with(
                primary,
                outgoing_z,
                &mut prescribed_cache,
                &factor,
                operator.base(),
                boundary,
                &mass,
                force,
                source,
                duration,
                forcing,
                target_time,
                crate::canonical_wave::TracePinField::Staged,
            )?
        };
        source_work += work;
        boundary_loss += escaped;
        prescribed_exchange += exchange;
        trace_nodes.extend(boundary.trace_nodes().iter().map(|node| *node as usize));
    }

    for node in 0..primary.len() {
        if trace_nodes.contains(&node) {
            continue;
        }
        let old = primary[node];
        if let Some(terms) = nonlinear.as_deref()
            && !ConstitutiveSite::new(&terms[operator.primary_range(node)]).is_linear()
        {
            // The kick charges its work through the discrete gradient
            // `ū = ΔT/ΔQ`, the one field whose work across the kick is exactly
            // the stored-energy change. The midpoint field the linear path
            // uses is that same quotient only for a quadratic `T`. An
            // absorbing wall makes the kick implicit in `ū`:
            // `Q − Q_old = τ(s − F − d·ū(Q))`, which is increasing in `Q`
            // with slope at least one, so its root is bracketed by any trial
            // point `x` and `x − f(x)` and found by safeguarded Newton.
            let old_energy = operator.primary_node_energy(terms, node, old, runtime)?;
            let rhs = source[node] - force[node];
            let (new, new_energy, gradient) = match forcing.prescribed()[node] {
                Some(signal) => {
                    let value = signal.value(target_time);
                    let (new, energy) =
                        operator.primary_flux_and_energy_of_field(terms, node, value, runtime)?;
                    (new, energy, value)
                }
                None => {
                    let new = if damping[node] == 0.0 {
                        old + duration * rhs
                    } else {
                        operator.damped_nonlinear_kick(
                            terms,
                            node,
                            old,
                            duration * rhs,
                            duration * damping[node],
                            runtime,
                        )?
                    };
                    let (gradient, _) =
                        operator.primary_discrete_gradient(terms, node, old, new, runtime)?;
                    (
                        new,
                        operator.primary_node_energy(terms, node, new, runtime)?,
                        gradient,
                    )
                }
            };
            if !new.is_finite() {
                return Err(WaveError::InvalidState);
            }
            let node_source_work = duration * gradient * source[node];
            let node_force_work = duration * gradient * force[node];
            let node_boundary_loss = duration * damping[node] * gradient * gradient;
            source_work += node_source_work;
            boundary_loss += node_boundary_loss;
            if forcing.prescribed()[node].is_some() {
                prescribed_exchange += new_energy - old_energy - node_source_work
                    + node_force_work
                    + node_boundary_loss;
            }
            primary[node] = new;
            continue;
        }
        let mass = mass[node];
        // The absorbing wall's admittance is `damping / mass`, and the mass is
        // the instantaneous one while the damping is not: it was assembled
        // from the authored medium and stays there. That is the frozen
        // reference impedance the specification allows only as a documented,
        // tested approximation, and this is the line it lives on.
        let ratio = 0.5 * duration * damping[node] / mass;
        let rhs = source[node] - force[node];
        let unconstrained = ((1.0 - ratio) * old + duration * rhs) / (1.0 + ratio);
        let new = forcing.prescribed()[node]
            .map_or(unconstrained, |signal| mass * signal.value(target_time));
        if !new.is_finite() {
            return Err(WaveError::InvalidState);
        }
        // A pinned node's field at the stage is its signal. Its work into the
        // bulk is then the trapezoid of `g·F` over the step, which is what the
        // drift's midpoint `g(t_n+½)` exchanges to second order. The quotient
        // of the pin's flux jump would mix in the mass it was pinned against
        // at the other endpoint, an error of order `h` under a pump.
        let midpoint_field = match forcing.prescribed()[node] {
            Some(signal) => signal.value(target_time),
            None => 0.5 * (old + new) / mass,
        };
        let node_source_work = duration * midpoint_field * source[node];
        let node_force_work = duration * midpoint_field * force[node];
        let node_boundary_loss = duration * damping[node] * midpoint_field * midpoint_field;
        source_work += node_source_work;
        boundary_loss += node_boundary_loss;
        if forcing.prescribed()[node].is_some() {
            let energy_change = 0.5 * (new * new - old * old) / mass;
            prescribed_exchange +=
                energy_change - node_source_work + node_force_work + node_boundary_loss;
        }
        primary[node] = new;
    }
    if source_work.is_finite() && prescribed_exchange.is_finite() && boundary_loss >= 0.0 {
        Ok((source_work, prescribed_exchange, boundary_loss))
    } else {
        Err(WaveError::InvalidState)
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only: pinned nodes read their signal plainly in the fourth-order
    /// step, without the offset the free nodes carry, so a test can measure
    /// what that offset buys (VER-14 of the 2026-10-20 review).
    static PLAIN_PINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the fourth-order step reads pinned nodes plainly: only ever in a
/// test that asks for it.
fn pins_read_plainly() -> bool {
    #[cfg(test)]
    {
        PLAIN_PINS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub(crate) fn strip_temporal_laws(materials: &mut [Material]) {
    for material in materials {
        material.mass_law = CoefficientLaw::linear();
        material.stiffness_law = CoefficientLaw::linear();
        if let Some(loss) = &mut material.electric_loss {
            loss.law = DampingLaw::constant();
        }
        if let Some(loss) = &mut material.magnetic_loss {
            loss.law = DampingLaw::constant();
        }
        material.restoring = RestoringLaw::None;
        material.short_wave_loss = 0.0;
    }
}

#[derive(Clone, Copy)]
struct CompiledTemporalMaterialSample {
    coefficient: TemporalCoefficientSample,
    loss: TemporalLossSample,
    restoring: RestoringLawValues,
}

fn temporal_material_sample(
    model: TopologyWaveModel<'_>,
    region_id: crate::RegionId,
    point: Point2,
    primary: bool,
) -> Result<CompiledTemporalMaterialSample, WaveError> {
    let region = model.region(region_id).ok_or(WaveError::Unsupported(
        "a compiled element names a region the scene does not hold",
    ))?;
    let material = model
        .material(region.material)
        .ok_or(WaveError::Unsupported(
            "a region names a material the scene does not hold",
        ))?;
    if !material.switch_ramp.is_finite() || material.switch_ramp < 0.0 {
        return material_error(
            material,
            "Switch ramp",
            point,
            "duration must be finite and nonnegative",
        );
    }
    if !(0.0..=crate::MAX_SHORT_WAVE_LOSS).contains(&material.short_wave_loss) {
        return material_error(
            material,
            "Short-wave loss",
            point,
            "α must lie between 0 and 1",
        );
    }
    let coordinates = region.frame.coordinates(point);
    // Gate O: a restoring law acts on the integrated primary field, so only
    // the primary row carries it.
    let restoring = if primary && !material.restoring.is_none() {
        if !material.restoring.valid(&material.parameters) {
            return material_error(
                material,
                "restoring law",
                point,
                "authored frequency, strength or bound is invalid",
            );
        }
        material
            .restoring
            .evaluate_at(coordinates, &material.parameters)
            .map_err(|error| WaveError::MaterialEvaluation {
                material: material.name.clone(),
                coefficient: "restoring law",
                point,
                reason: error.to_string(),
            })?
    } else {
        RestoringLawValues::None
    };
    let (coefficient_drive, law) = coefficient_for(model.physics, material, primary);
    if !law.valid(&material.parameters) {
        return material_error(
            material,
            "coefficient law",
            point,
            "authored drive, alternate, or response is invalid",
        );
    }
    let law = law
        .evaluate_at(coordinates, &material.parameters)
        .map_err(|error| WaveError::MaterialEvaluation {
            material: material.name.clone(),
            coefficient: "coefficient law",
            point,
            reason: error.to_string(),
        })?;
    if let Err(refusal) = law.field.executable(law.inverted) {
        return material_error(material, "field law", point, refusal.reason());
    }
    let (minimum_tangent, maximum_tangent) =
        law.tangent_range()
            .ok_or_else(|| WaveError::MaterialEvaluation {
                material: material.name.clone(),
                coefficient: "coefficient trajectory",
                point,
                reason: "the full drive/Switch trajectory is not positive".into(),
            })?;
    if !minimum_tangent.is_finite()
        || minimum_tangent <= 0.0
        || maximum_tangent.is_nan()
        || maximum_tangent <= 0.0
    {
        return material_error(
            material,
            "coefficient trajectory",
            point,
            "the full drive/Switch tangent range must stay positive",
        );
    }
    let loss = loss_for(model.physics, material, primary, coordinates, point)?;
    Ok(CompiledTemporalMaterialSample {
        restoring,
        coefficient: TemporalCoefficientSample {
            material: material.id,
            point,
            coordinates,
            drive: coefficient_drive,
            law,
        },
        loss,
    })
}

/// Which authored coefficient law drives one solver row. The physics skin
/// decides, through [`primary_coefficient_row`]: the TE skin carries the
/// medium's permeability on the primary row, so the authored mass and
/// stiffness laws swap places there.
pub(crate) fn coefficient_for(
    physics: PhysicsModel,
    material: &Material,
    primary: bool,
) -> (CanonicalMaterialDrive, &CoefficientLaw) {
    let mass = (CanonicalMaterialDrive::MassCoefficient, &material.mass_law);
    let stiffness = (
        CanonicalMaterialDrive::StiffnessCoefficient,
        &material.stiffness_law,
    );
    let primary_is_mass = matches!(
        crate::primary_coefficient_row(physics),
        crate::LawPresetRow::Mass
    );
    if primary == primary_is_mass {
        mass
    } else {
        stiffness
    }
}

fn loss_for(
    physics: PhysicsModel,
    material: &Material,
    primary: bool,
    coordinates: MaterialCoordinates,
    point: Point2,
) -> Result<TemporalLossSample, WaveError> {
    let (channel, drive) = match (physics, primary) {
        (PhysicsModel::Mechanical, true)
        | (
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Te,
            },
            true,
        ) => (
            material.magnetic_loss.as_ref(),
            CanonicalMaterialDrive::MagneticLoss,
        ),
        (PhysicsModel::Mechanical, false)
        | (
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Te,
            },
            false,
        ) => (
            material.electric_loss.as_ref(),
            CanonicalMaterialDrive::ElectricLoss,
        ),
        (
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Tm,
            },
            true,
        ) => (
            material.electric_loss.as_ref(),
            CanonicalMaterialDrive::ElectricLoss,
        ),
        (
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Tm,
            },
            false,
        ) => (
            material.magnetic_loss.as_ref(),
            CanonicalMaterialDrive::MagneticLoss,
        ),
    };
    let Some(channel) = channel else {
        return Ok(TemporalLossSample::zero(material.id, point, coordinates));
    };
    compile_loss(material, channel, drive, primary, coordinates, point)
}

fn compile_loss(
    material: &Material,
    channel: &LossChannel,
    drive: CanonicalMaterialDrive,
    primary: bool,
    coordinates: MaterialCoordinates,
    point: Point2,
) -> Result<TemporalLossSample, WaveError> {
    if !channel.valid(&material.parameters) {
        return material_error(material, "loss law", point, "authored loss law is invalid");
    }
    match &channel.law.rate {
        RateLaw::Constant => {}
        // Gate O: van der Pol acts on the primary field, where the node map
        // is solved exactly; an undriven rate keeps that map closed-form.
        RateLaw::VanDerPol { .. } if primary && channel.law.drive.is_none() => {}
        RateLaw::VanDerPol { .. } => {
            return material_error(
                material,
                "loss law",
                point,
                "van der Pol acts on the primary field only, without a drive",
            );
        }
        _ => {
            return material_error(
                material,
                "loss law",
                point,
                "a field-dependent passive loss remains gated (C)",
            );
        }
    }
    let base_rate = evaluated_nonnegative(
        material,
        &channel.base_rate,
        "loss rate",
        coordinates,
        point,
    )?;
    let law = channel
        .law
        .evaluate_at(coordinates, &material.parameters)
        .map_err(|error| WaveError::MaterialEvaluation {
            material: material.name.clone(),
            coefficient: "loss law",
            point,
            reason: error.to_string(),
        })?;
    Ok(TemporalLossSample {
        material: material.id,
        point,
        coordinates,
        drive: Some(drive),
        base_rate,
        law,
    })
}

fn evaluated_nonnegative(
    material: &Material,
    field: &crate::ScalarField,
    coefficient: &'static str,
    coordinates: MaterialCoordinates,
    point: Point2,
) -> Result<f64, WaveError> {
    let value = field
        .evaluate(coordinates, &material.parameters)
        .map_err(|error| WaveError::MaterialEvaluation {
            material: material.name.clone(),
            coefficient,
            point,
            reason: error.to_string(),
        })?;
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        material_error(
            material,
            coefficient,
            point,
            "value must be finite and nonnegative",
        )
    }
}

fn coefficient_factor(
    sample: TemporalCoefficientSample,
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<f64, WaveError> {
    coefficient_factor_and_rate(sample, time, runtime).map(|(factor, _)| factor)
}

fn coefficient_factor_and_rate(
    sample: TemporalCoefficientSample,
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<(f64, f64), WaveError> {
    let runtime = runtime.record(sample.material)?;
    sample
        .law
        .temporal_factor_and_rate(
            time,
            sample.coordinates,
            runtime.drive(sample.drive),
            runtime.switch,
        )
        .map_err(|error| WaveError::MaterialEvaluation {
            material: runtime.material_name.clone(),
            coefficient: "coefficient trajectory",
            point: sample.point,
            reason: error.to_string(),
        })
}

fn loss_rate(
    sample: TemporalLossSample,
    time: f64,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<f64, WaveError> {
    let record = runtime.record(sample.material)?;
    let drive_runtime = match sample.drive {
        Some(drive) => record.drive(drive),
        None => TimeDriveRuntime::authored(TimeDriveValues::None)
            .map_err(|_| WaveError::InvalidState)?,
    };
    let multiplier = sample
        .law
        .multiplier(0.0, time, sample.coordinates, drive_runtime)
        .map_err(|error| WaveError::MaterialEvaluation {
            material: record.material_name.clone(),
            coefficient: "loss trajectory",
            point: sample.point,
            reason: error.to_string(),
        })?;
    let rate = sample.base_rate * multiplier;
    if rate.is_finite() && rate >= 0.0 {
        Ok(rate)
    } else {
        Err(WaveError::InvalidState)
    }
}

fn validate_positive(values: &[f64]) -> Result<(), WaveError> {
    values
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
        .then_some(())
        .ok_or(WaveError::Unsupported(
            "a driven medium's instantaneous mass is not finite and positive",
        ))
}

fn validate_nonnegative(values: &[f64]) -> Result<(), WaveError> {
    values
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0)
        .then_some(())
        .ok_or(WaveError::Unsupported(
            "a driven medium's instantaneous loss rate is negative or not finite",
        ))
}

fn validate_finite(values: &[f64]) -> Result<(), WaveError> {
    values
        .iter()
        .all(|value| value.is_finite())
        .then_some(())
        .ok_or(WaveError::InvalidState)
}

fn stable_difference(value: f64, reference: f64) -> f64 {
    let difference = value - reference;
    // Relative to the values themselves: with a floor of 1 every difference
    // under 1.8e-15 went, in a scene at small amplitude real gradients with
    // them (NUM-12 of the 2026-10-20 review).
    let roundoff = 8.0 * f64::EPSILON * value.abs().max(reference.abs());
    if difference.abs() <= roundoff {
        0.0
    } else {
        difference
    }
}

/// A time-driven generation's trace maps at one stage, as the nonlinear
/// boundary kick reads them.
struct TemporalTrace<'a> {
    operator: &'a CanonicalTemporalWaveOperator,
    terms: &'a [ConstitutiveTerm],
    runtime: &'a CanonicalMaterialRuntimeState,
}

impl crate::canonical_wave::TraceConstitutive for TemporalTrace<'_> {
    fn discrete_gradient(&self, node: usize, old: f64, new: f64) -> Result<(f64, f64), WaveError> {
        self.operator
            .primary_discrete_gradient(self.terms, node, old, new, self.runtime)
    }

    fn energy(&self, node: usize, flux: f64) -> Result<f64, WaveError> {
        self.operator
            .primary_node_energy(self.terms, node, flux, self.runtime)
    }

    fn flux_of_field(&self, node: usize, field: f64) -> Result<f64, WaveError> {
        self.operator
            .primary_flux_and_energy_of_field(self.terms, node, field, self.runtime)
            .map(|(flux, _)| flux)
    }

    fn field_and_slope(&self, node: usize, flux: f64) -> Result<(f64, f64), WaveError> {
        self.operator
            .primary_field_and_slope(self.terms, node, flux, self.runtime)
    }
}

/// `U = P⁻¹(Q)` at a scalar site. Every executed law is even, so the map is
/// odd and the solve runs on `|Q|`.
fn signed_inverse(site: ConstitutiveSite<'_>, flux: f64) -> Result<f64, ConstitutiveInverseError> {
    site.invert(flux.abs(), f64::NAN)
        .map(|field| field.copysign(flux))
}

/// `v` from independent `b` at one isotropic quadrature sample: the radius
/// from the scalar solve, the direction from `b` itself, and the zero vector
/// explicitly.
fn radial_inverse(
    term: ConstitutiveTerm,
    flux: Point2,
    coefficient: TemporalCoefficientSample,
    runtime: &CanonicalMaterialRuntimeState,
) -> Result<Point2, WaveError> {
    let mut magnitude = flux.norm();
    // Below 1e-154 the square underflows, and a flux of 1e-200 had no
    // field at all (C8.1, 2026-11-10); past 1e154 it overflows. There the
    // norm is taken over the larger component; elsewhere it keeps its bits.
    if !(magnitude >= f64::MIN_POSITIVE.sqrt() && magnitude.is_finite()) {
        let scale = flux.x.abs().max(flux.y.abs());
        if scale == 0.0 {
            return Ok(Point2::default());
        }
        magnitude = scale * Point2::new(flux.x / scale, flux.y / scale).norm();
    }
    let terms = [term];
    let radius = ConstitutiveSite::new(&terms)
        .invert(magnitude, f64::NAN)
        .map_err(|error| inverse_error(error, coefficient, runtime))?;
    Ok(flux * (radius / magnitude))
}

fn inverse_error(
    error: ConstitutiveInverseError,
    coefficient: TemporalCoefficientSample,
    runtime: &CanonicalMaterialRuntimeState,
) -> WaveError {
    let reason = match error {
        ConstitutiveInverseError::OutsideDomain => {
            "the field has left the law's declared amplitude bound"
        }
        ConstitutiveInverseError::NotConverged => "the constitutive inverse did not converge",
        ConstitutiveInverseError::InvalidInput => "the constitutive map is not positive and finite",
    };
    WaveError::MaterialEvaluation {
        material: runtime
            .record(coefficient.material)
            .map_or_else(|_| String::new(), |record| record.material_name.clone()),
        coefficient: "field response",
        point: coefficient.point,
        reason: reason.into(),
    }
}

/// What a field-dependent generation composes today, checked once at
/// compile time so an unsupported combination is refused with its material
/// rather than stepped.
///
/// - A nonlinear complementary law needs an isotropic reference tensor: the
///   radial map `|b| = c·ḡ(|v|)·|v|/j` is the whole vector law only there.
///   Nonlinear anisotropy is Gate C's.
///
/// A nonlinear primary map at an outgoing trace or an absorbing wall is
/// admitted: its kick is the discrete-gradient counterpart of the linear one
/// (`nonlinear_outgoing_kick_with`, `damped_nonlinear_kick`).
async fn nonlinear_admission(
    base: &CanonicalWaveOperator,
    _primary: &TemporalSites<TemporalPrimarySample>,
    complementary: &TemporalSites<TemporalComplementarySample>,
    model: TopologyWaveModel<'_>,
    pace: &Pace,
) -> Result<(), WaveError> {
    let name = |material: MaterialId| {
        model
            .material(material)
            .map_or_else(String::new, |material| material.name.clone())
    };
    for (sample, temporal) in base.constitutive_samples().iter().zip(complementary.iter()) {
        pace.tick(1).await;
        let coefficient = temporal.coefficient;
        if coefficient.law.field == FieldLawValues::Linear {
            continue;
        }
        let tensor = sample.complementary_inverse;
        let scale = tensor.xx.abs().max(tensor.yy.abs());
        if tensor.xy.abs() > 1e-12 * scale || (tensor.xx - tensor.yy).abs() > 1e-12 * scale {
            return Err(WaveError::MaterialEvaluation {
                material: name(coefficient.material),
                coefficient: "field law",
                point: coefficient.point,
                reason: "a field response on an anisotropic medium awaits its vector law \
                         (Gate C)"
                    .into(),
            });
        }
    }
    Ok(())
}

/// Contribution indices grouped by node, stable within each node, as CSR
/// offsets and entries.
async fn group_by_node(
    contributions: &[crate::LinearPrimaryContribution],
    node_count: usize,
    pace: &Pace,
) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = vec![0usize; node_count + 1];
    for contribution in contributions {
        offsets[contribution.node as usize + 1] += 1;
    }
    for node in 0..node_count {
        offsets[node + 1] += offsets[node];
    }
    pace.tick(contributions.len() + node_count).await;
    let mut cursor = offsets.clone();
    let mut entries = vec![0u32; contributions.len()];
    for (index, contribution) in contributions.iter().enumerate() {
        let slot = &mut cursor[contribution.node as usize];
        entries[*slot] = index as u32;
        *slot += 1;
    }
    pace.tick(contributions.len()).await;
    (offsets, entries)
}

fn material_error<T>(
    material: &Material,
    coefficient: &'static str,
    point: Point2,
    reason: &str,
) -> Result<T, WaveError> {
    Err(WaveError::MaterialEvaluation {
        material: material.name.clone(),
        coefficient,
        point,
        reason: reason.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scenes::*;
    use crate::{
        BACKGROUND_REGION, CanonicalSource, CanonicalWaveState, CurveId,
        ElectromagneticPolarization, FieldLaw, LossChannel, MaterialFrame, MeshingOptions,
        OuterBoundaryCondition, PulseEnvelope, PulseTrain, QuadraticSolutionSnapshot, Region,
        RegionId, ScalarField, SolutionIndicatorJob, SolutionIndicatorOptions, SymmetricTensor2,
        TimeDrive, TimeSignal, TopologyScene, enriched_quadratic_basis, sample_canonical_area,
    };

    fn compile(scene: &TopologyScene) -> Result<CanonicalTemporalWaveOperator, WaveError> {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting)?;
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
    }

    fn pump(depth: f64, frequency_hz: f64, phase_radians: f64) -> TimeDrive {
        TimeDrive::ParametricPump {
            depth: ScalarField::constant(depth),
            frequency_hz: ScalarField::constant(frequency_hz),
            phase_radians: ScalarField::constant(phase_radians),
        }
    }

    #[test]
    fn inert_temporal_wrapper_is_exactly_the_fixed_operator() {
        let temporal = compile(&initial()).unwrap();
        assert!(!temporal.has_temporal_laws());
        let runtime = temporal.initial_runtime();
        let primary = temporal
            .base()
            .primary_mass()
            .iter()
            .enumerate()
            .map(|(index, mass)| mass * (0.2 + index as f64 * 0.001))
            .collect::<Vec<_>>();
        let complementary = temporal
            .base()
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, _)| Point2::new(index as f64 * 0.002, -0.1))
            .collect::<Vec<_>>();
        assert_eq!(
            temporal.primary_field_at(&primary, 91.0, &runtime).unwrap(),
            temporal.base().primary_field(&primary).unwrap()
        );
        assert_eq!(
            temporal
                .complementary_field_at(&complementary, 91.0, &runtime)
                .unwrap(),
            temporal.base().complementary_field(&complementary).unwrap()
        );
        assert_eq!(
            temporal.force_at(&complementary, 91.0, &runtime).unwrap(),
            temporal.base().force(&complementary).unwrap()
        );
        assert_eq!(
            temporal.loss_rates_at(91.0, &runtime).unwrap(),
            CanonicalTemporalLossRates {
                primary: temporal.base().primary_loss_rate().to_vec(),
                complementary: temporal.base().complementary_loss_rate().to_vec(),
            }
        );
    }

    #[test]
    fn frozen_time_filter_reduces_energy_and_preserves_primary_total() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.22),
            frequency_hz: ScalarField::constant(0.8),
            phase_radians: ScalarField::constant(0.31),
            wavenumber: ScalarField::constant(2.6),
            angle_radians: ScalarField::constant(-0.37),
        };
        scene.materials[0].stiffness_law.drive = TimeDrive::TimeCrystal {
            depth: ScalarField::constant(0.16),
            frequency_hz: ScalarField::constant(0.55),
            phase_radians: ScalarField::constant(-0.21),
            sharpness: ScalarField::constant(2.9),
        };
        let temporal = compile(&scene).unwrap();
        let time_step = 0.35 * temporal.maximum_time_step();
        let initial_runtime = temporal.initial_runtime();
        let instantaneous_mass = temporal.primary_mass_at(0.0, &initial_runtime).unwrap();
        let constant_primary = instantaneous_mass
            .iter()
            .map(|mass| 0.037 * mass)
            .collect::<Vec<_>>();
        let mut constant_state = CanonicalTemporalWaveState::new(
            &temporal,
            time_step,
            constant_primary.clone(),
            vec![Point2::default(); temporal.base().complementary_degrees_of_freedom()],
        )
        .unwrap();
        assert_eq!(
            constant_state.apply_grid_filter(&temporal, 0.72).unwrap(),
            0.0
        );
        assert_eq!(constant_state.primary_flux(), constant_primary);

        let potential = (0..temporal.base().degrees_of_freedom())
            .map(|index| (index as f64 * 1.713).sin())
            .collect::<Vec<_>>();
        let compatible = temporal.base().compatible_flux(&potential).unwrap();
        let mut compatible_state = CanonicalTemporalWaveState::new(
            &temporal,
            time_step,
            vec![0.0; temporal.base().degrees_of_freedom()],
            compatible,
        )
        .unwrap();
        compatible_state.apply_grid_filter(&temporal, 0.72).unwrap();
        let stationary = temporal
            .base()
            .stationary_complementary_component(compatible_state.complementary_flux())
            .unwrap();
        let stationary_norm = stationary
            .iter()
            .map(|value| value.norm().powi(2))
            .sum::<f64>()
            .sqrt();
        let compatible_norm = compatible_state
            .complementary_flux()
            .iter()
            .map(|value| value.norm().powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            stationary_norm < 2.0e-10 * compatible_norm.max(1.0),
            "stationary residual {stationary_norm:e} for compatible norm {compatible_norm:e}"
        );

        let arbitrary = (0..temporal.base().complementary_degrees_of_freedom())
            .map(|index| Point2::new((index as f64 * 1.137).sin(), (index as f64 * 0.831).cos()))
            .collect::<Vec<_>>();
        let stationary = temporal
            .base()
            .stationary_complementary_component(&arbitrary)
            .unwrap();
        let mut stationary_state = CanonicalTemporalWaveState::new(
            &temporal,
            time_step,
            vec![0.0; temporal.base().degrees_of_freedom()],
            stationary.clone(),
        )
        .unwrap();
        stationary_state.apply_grid_filter(&temporal, 0.72).unwrap();
        assert!(
            stationary_state
                .complementary_flux()
                .iter()
                .zip(stationary)
                .all(|(actual, expected)| (*actual - expected).norm() < 2.0e-10)
        );

        let primary = temporal
            .base()
            .primary_mass()
            .iter()
            .enumerate()
            .map(|(index, mass)| mass * (0.03 + 0.025 * (index as f64 * 2.173).sin()))
            .collect::<Vec<_>>();
        let complementary = temporal
            .base()
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, _)| {
                Point2::new(
                    0.018 * (index as f64 * 1.713).cos(),
                    -0.014 * (index as f64 * 1.291).sin(),
                )
            })
            .collect::<Vec<_>>();
        let mut state =
            CanonicalTemporalWaveState::new(&temporal, time_step, primary, complementary).unwrap();
        for _ in 0..7 {
            state.step(&temporal).unwrap();
        }
        let before = state.energy(&temporal).unwrap();
        let total = state.primary_flux().iter().sum::<f64>();
        let time = state.time();
        let removed = state.apply_grid_filter(&temporal, 0.72).unwrap();
        let after = state.energy(&temporal).unwrap();
        let next_total = state.primary_flux().iter().sum::<f64>();
        assert!(removed > 0.0);
        assert!(after < before);
        assert_eq!(state.time(), time);
        assert!((next_total - total).abs() < 2.0e-12 * total.abs().max(1.0));

        let unchanged = state.clone();
        assert_eq!(state.apply_grid_filter(&temporal, 0.0).unwrap(), 0.0);
        assert_eq!(state, unchanged);
    }

    /// The reason the consumers carry per-sample data at all. A travelling
    /// complementary drive gives each of an element's six samples a different
    /// instantaneous factor, so inverting at the samples and interpolating the
    /// physical field is not the same as interpolating the flux and inverting
    /// once at the probe. Nonlinear laws cannot do the latter at all.
    #[test]
    fn temporal_point_consumer_inverts_at_the_samples_and_weighs_density_at_the_point() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.24),
            frequency_hz: ScalarField::constant(0.8),
            phase_radians: ScalarField::constant(0.31),
            wavenumber: ScalarField::constant(2.7),
            angle_radians: ScalarField::constant(-0.4),
        };
        scene.materials[0].stiffness_law.drive = TimeDrive::TimeCrystal {
            depth: ScalarField::constant(0.17),
            frequency_hz: ScalarField::constant(0.6),
            phase_radians: ScalarField::constant(-0.23),
            sharpness: ScalarField::constant(3.2),
        };
        let operator = compile(&scene).unwrap();
        let barycentric = [0.19, 0.33, 0.48];
        let nodes = operator.base().element_nodes()[0];
        let quadratic = QuadraticPointStencil {
            element: 0,
            barycentric,
            nodes,
            value_weights: enriched_quadratic_basis(barycentric),
            gradient_weights: [Point2::default(); 7],
            region: BACKGROUND_REGION,
            mass_density: 2.3,
            stiffness: SymmetricTensor2::new(1.7, 0.18, 1.25),
        };
        let stencil = CanonicalTemporalPointStencil::from_quadratic(quadratic, &operator).unwrap();
        let expected_point = stencil
            .fixed()
            .primary_weights
            .iter()
            .zip(nodes)
            .fold(Point2::default(), |sum, (weight, node)| {
                sum + operator.base().node_points()[node as usize] * *weight
            });
        let coordinates = stencil.primary_coefficient().coordinates;
        assert!((Point2::new(coordinates.x, coordinates.y) - expected_point).norm() < 2.0e-12);

        let runtime = operator.initial_runtime();
        let time_step = 0.21 * operator.maximum_time_step();
        let time = 0.37;
        let current_value = 0.42;
        let previous_value = 0.39;
        let primary = operator
            .primary_mass_at(time, &runtime)
            .unwrap()
            .into_iter()
            .map(|mass| mass * current_value)
            .collect::<Vec<_>>();
        let previous = operator
            .primary_mass_at(time - time_step, &runtime)
            .unwrap()
            .into_iter()
            .map(|mass| mass * previous_value)
            .collect::<Vec<_>>();
        let flux = Point2::new(0.31, -0.22);
        let complementary = vec![flux; operator.base().complementary_degrees_of_freedom()];
        let sample = stencil
            .sample(
                &operator,
                &primary,
                &previous,
                &complementary,
                time,
                time_step,
                &runtime,
            )
            .unwrap();
        let fixed = stencil.fixed();
        let primary_factor = stencil
            .primary_coefficient()
            .factor_at(time, &runtime)
            .unwrap();
        let complementary_factor = stencil
            .complementary_coefficient()
            .factor_at(time, &runtime)
            .unwrap();
        // The rule, spelled out: invert at each sample the field is
        // recovered from, divide by that sample's own factor, combine the
        // physical fields, and only then evaluate the density with the probe
        // point's forward coefficient.
        let mut expected_complementary = Point2::default();
        for (entry, coefficient) in fixed.recovery.iter().zip(stencil.sample_coefficients()) {
            let factor = coefficient.factor_at(time, &runtime).unwrap();
            expected_complementary =
                expected_complementary + entry.inverse.apply(flux) / factor * entry.weight;
        }
        let expected_energy = 0.5
            * (fixed.primary_reference * primary_factor * current_value.powi(2)
                + complementary_factor
                    * fixed
                        .complementary_reference
                        .quadratic_form(expected_complementary));
        assert!((sample.primary - current_value).abs() < 2.0e-12);
        assert!(
            (sample.primary_rate - (current_value - previous_value) / time_step).abs() < 2.0e-12
        );
        assert!((sample.complementary - expected_complementary).norm() < 2.0e-12);
        assert!((sample.energy_density - expected_energy).abs() < 2.0e-12);
        assert!(
            (sample.energy_flow
                - Point2::new(-expected_complementary.y, expected_complementary.x)
                    * (fixed.orientation * current_value))
                .norm()
                < 2.0e-12
        );
    }

    /// The scalar estimator's own material samples, which it takes from the
    /// scene rather than from the operator.
    ///
    /// Two contracts, checked on each constitutive row in turn. A uniform pump
    /// is exactly a scene whose coefficient was authored at the pumped value,
    /// so every error term has to come out identical to that scene's - that is
    /// what makes the instantaneous samples a reconstruction of the medium
    /// rather than a correction to it. And the wavelength limit has to stay on
    /// the authored speed, because a limit that breathed with the drive would
    /// retarget the same element every cycle.
    ///
    /// Running both rows is the point. They scale in opposite directions - the
    /// primary row multiplies the mass, while the complementary row is
    /// authored on the reciprocal stiffness, so its factor divides the
    /// stiffness tensor - and a test on one row alone cannot see the other's
    /// direction at all.
    #[test]
    fn instantaneous_samples_match_a_scene_authored_at_the_driven_value() {
        const BASE_MASS: f64 = 1.3;
        const BASE_STIFFNESS: f64 = 0.7;
        for mass_row in [true, false] {
            let mut driven = TopologyScene::default();
            driven.materials[0].mass_density = ScalarField::constant(BASE_MASS);
            driven.materials[0].stiffness = ScalarField::constant(BASE_STIFFNESS);
            let pump = TimeDrive::ParametricPump {
                depth: ScalarField::constant(0.2),
                frequency_hz: ScalarField::constant(0.8),
                phase_radians: ScalarField::constant(0.4),
            };
            if mass_row {
                driven.materials[0].mass_law.drive = pump;
            } else {
                driven.materials[0].stiffness_law.drive = pump;
            }
            let mut authored = driven.clone();
            strip_temporal_laws(&mut authored.materials);

            let mesh = std::sync::Arc::new(
                meshed(
                    &authored,
                    1,
                    MeshingOptions {
                        target_edge_length: 0.3,
                        ..MeshingOptions::default()
                    },
                )
                .unwrap(),
            );
            let quadratic = std::sync::Arc::new(
                assembled(&mesh, &authored, OuterBoundaryCondition::Reflecting).unwrap(),
            );
            let temporal = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&driven),
                1,
            )
            .unwrap();
            let runtime = temporal.initial_runtime();
            let time = 0.37;

            // The pump is uniform in space, so the whole row moves by one
            // factor. Reading it off the operator's own two evaluations of
            // that row derives the expectation from a path that is not the one
            // under test.
            let factor = if mass_row {
                let pumped = temporal.primary_mass_at(time, &runtime).unwrap();
                let base = temporal.base().primary_mass();
                let factor = pumped[0] / base[0];
                for (pumped, base) in pumped.iter().zip(base) {
                    assert!((pumped / base - factor).abs() < 1.0e-12);
                }
                factor
            } else {
                let probe =
                    vec![Point2::new(1.0, 0.0); temporal.base().complementary_degrees_of_freedom()];
                let pumped = temporal
                    .complementary_field_at(&probe, time, &runtime)
                    .unwrap();
                let base = temporal.base().complementary_field(&probe).unwrap();
                let factor = base[0].x / pumped[0].x;
                for (pumped, base) in pumped.iter().zip(&base) {
                    assert!((base.x / pumped.x - factor).abs() < 1.0e-12);
                }
                factor
            };
            assert!(factor.is_finite() && (factor - 1.0).abs() > 1.0e-3);

            let mut equivalent = authored.clone();
            if mass_row {
                equivalent.materials[0].mass_density = ScalarField::constant(BASE_MASS * factor);
            } else {
                equivalent.materials[0].stiffness = ScalarField::constant(BASE_STIFFNESS / factor);
            }

            let count = quadratic.degrees_of_freedom();
            let points = quadratic.node_points();
            let snapshot = QuadraticSolutionSnapshot {
                mesh_revision: mesh.mesh_revision,
                displacement: points
                    .iter()
                    .map(|point| 0.08 * (1.7 * point.x - 1.1 * point.y).sin())
                    .collect(),
                velocity: points
                    .iter()
                    .map(|point| 0.05 * (0.9 * point.x + 1.4 * point.y).cos())
                    .collect(),
                acceleration: vec![0.0; count],
                volume_acceleration: vec![0.0; count],
                time,
                time_step: 1.0e-3,
            };
            let options = SolutionIndicatorOptions {
                forcing_frequency_hz: 2.0,
                ..SolutionIndicatorOptions::default()
            };
            let report =
                |scene: &TopologyScene, runtime: Option<&CanonicalMaterialRuntimeState>| {
                    let mut job = SolutionIndicatorJob::new_topology(
                        std::sync::Arc::new(mesh.mesh.clone()),
                        quadratic.clone(),
                        &mesh.plan,
                        TopologyWaveModel::from_topology_scene(scene),
                        snapshot.clone(),
                        options,
                    );
                    if let Some(runtime) = runtime {
                        job = job.with_instantaneous_materials(runtime.clone());
                    }
                    loop {
                        if let Some(result) = job.advance(8_192) {
                            return result.unwrap().report;
                        }
                    }
                };

            let instantaneous = report(&driven, Some(&runtime));
            let equivalent = report(&equivalent, None);
            let close = |left: f64, right: f64| {
                (left - right).abs() <= 1.0e-12 * left.abs().max(right.abs()).max(1.0)
            };
            assert!(close(instantaneous.total_energy, equivalent.total_energy));
            assert!(close(
                instantaneous.global_indicator,
                equivalent.global_indicator
            ));
            assert!(close(
                instantaneous.interior_jump_contribution,
                equivalent.interior_jump_contribution
            ));
            assert!(close(
                instantaneous.displacement_recovery_contribution,
                equivalent.displacement_recovery_contribution
            ));

            // A pumped row moves the wave speed, so the equivalent scene's
            // wavelength target moved with it. The driven run's did not,
            // because the limit reads the authored medium.
            let inert = report(&authored, None);
            assert!(close(
                instantaneous.smallest_wavelength_target,
                inert.smallest_wavelength_target
            ));
            assert!(!close(
                instantaneous.smallest_wavelength_target,
                equivalent.smallest_wavelength_target
            ));
        }
    }

    /// The substitution that makes the estimate survive a patterned medium:
    /// under a runtime the gradient-based terms read the solver's own flux
    /// instead of differentiating the reconstructed scalar field.
    ///
    /// Three things have to hold at once. The scalar interior jump has to step
    /// aside entirely, or its stalling term would still dominate. The scalar
    /// displacement recovery has to leave the total while staying in the
    /// breakdown, because that is what shows the substitution happened. And a
    /// runtime paired with a supplement that carries no flux jump must change
    /// nothing at all, or a caller could silently replace the scalar terms
    /// with nothing.
    #[test]
    fn a_runtime_moves_the_gradient_terms_onto_the_solver_flux() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.22),
            frequency_hz: ScalarField::constant(0.9),
            phase_radians: ScalarField::constant(0.15),
            wavenumber: ScalarField::constant(3.0),
            angle_radians: ScalarField::constant(0.3),
        };
        let mut authored = scene.clone();
        strip_temporal_laws(&mut authored.materials);

        let mesh = std::sync::Arc::new(
            meshed(
                &authored,
                1,
                MeshingOptions {
                    target_edge_length: 0.3,
                    ..MeshingOptions::default()
                },
            )
            .unwrap(),
        );
        let quadratic = std::sync::Arc::new(
            assembled(&mesh, &authored, OuterBoundaryCondition::Reflecting).unwrap(),
        );
        let temporal = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let runtime = temporal.initial_runtime();
        let base = temporal.base();
        let time_step = 0.4 * temporal.maximum_time_step();
        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.07 + 0.04 * (1.9 * point.x - 1.2 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (1.4 * point.x + 1.1 * point.y).cos())
            .collect::<Vec<_>>();
        let state =
            CanonicalWaveState::from_primary_and_potential(base, time_step, &primary, &potential)
                .unwrap();
        let mut next = state.clone();
        next.step(base).unwrap();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: next.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: next.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            auxiliary: vec![],
            previous_auxiliary: vec![],
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: time_step,
            time_step,
        };
        let supplement = canonical_temporal_indicator_supplement(
            &mesh,
            &temporal,
            &CanonicalForcing::none(temporal.base()),
            &snapshot,
            &runtime,
            0.0,
        )
        .unwrap();
        assert!(supplement.complementary_jump_contribution > 0.0);

        let count = quadratic.degrees_of_freedom();
        let field = temporal
            .primary_field_at(&snapshot.primary_flux, snapshot.time, &runtime)
            .unwrap();
        let scalar_snapshot = QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: field,
            velocity: vec![0.0; count],
            acceleration: vec![0.0; count],
            volume_acceleration: vec![0.0; count],
            time: snapshot.time,
            time_step,
        };
        let options = SolutionIndicatorOptions::default();
        let report = |supplement: CanonicalIndicatorSupplement, driven: bool| {
            let mut job = SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                quadratic.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(if driven { &scene } else { &authored }),
                scalar_snapshot.clone(),
                options,
            )
            .with_canonical_supplement(supplement);
            if driven {
                job = job.with_instantaneous_materials(runtime.clone());
            }
            loop {
                if let Some(result) = job.advance(8_192) {
                    return result.unwrap().report;
                }
            }
        };

        let substituted = report(supplement.clone(), true);
        // The scalar jump contributed nothing, so the whole interior jump is
        // the flux one.
        let close = |left: f64, right: f64| {
            (left - right).abs() <= 1.0e-12 * left.abs().max(right.abs()).max(1.0)
        };
        assert!(close(
            substituted.interior_jump_contribution,
            substituted.complementary_jump_contribution
        ));
        // Measured but not counted.
        assert!(substituted.displacement_recovery_contribution > 0.0);
        assert!(close(
            substituted.recovery_contribution,
            supplement.complementary_recovery_contribution
        ));

        // The reported indicator is the calibrated one, and the calibration
        // applies exactly where the substitution does. Checking it against the
        // report's own residual and energy is what keeps the constant from
        // drifting away from the number it is documented as.
        let raw = |report: &crate::SolutionIndicatorReport| {
            (report.total_residual / report.total_energy).sqrt()
        };
        let calibration = substituted.global_indicator / raw(&substituted);
        assert!(
            (calibration - 0.372).abs() < 1.0e-9,
            "the driven estimate must carry its calibration, got {calibration}"
        );
        // And it is relative to the solver's own store, in its residual's
        // units, rather than to the scalar `A∇u·∇u` one time derivative above.
        assert!(close(
            substituted.total_energy,
            supplement.element_energy.iter().sum::<f64>()
        ));

        // Same supplement, no runtime: the solver-flux terms are the estimate
        // on a fixed generation as on a driven one, so it substitutes and
        // carries the one calibration either way.
        let fixed = report(supplement.clone(), false);
        assert!((fixed.global_indicator / raw(&fixed) - 0.372).abs() < 1.0e-9);
        assert!(close(
            fixed.interior_jump_contribution,
            fixed.complementary_jump_contribution
        ));
        assert!(close(
            fixed.total_energy,
            supplement.element_energy.iter().sum::<f64>()
        ));
    }

    /// An inert medium must not notice the runtime at all, or the temporal
    /// path would report a different error for the same physics.
    #[test]
    fn instantaneous_samples_leave_an_inert_medium_untouched() {
        let scene = TopologyScene::default();
        let mesh = std::sync::Arc::new(
            meshed(
                &scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.3,
                    ..MeshingOptions::default()
                },
            )
            .unwrap(),
        );
        let quadratic = std::sync::Arc::new(
            assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap(),
        );
        let temporal = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let runtime = temporal.initial_runtime();

        let count = quadratic.degrees_of_freedom();
        let points = quadratic.node_points();
        let snapshot = QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: points
                .iter()
                .map(|point| 0.08 * (1.7 * point.x - 1.1 * point.y).sin())
                .collect(),
            velocity: points
                .iter()
                .map(|point| 0.05 * (0.9 * point.x + 1.4 * point.y).cos())
                .collect(),
            acceleration: vec![0.0; count],
            volume_acceleration: vec![0.0; count],
            time: 0.37,
            time_step: 1.0e-3,
        };
        let options = SolutionIndicatorOptions {
            forcing_frequency_hz: 2.0,
            ..SolutionIndicatorOptions::default()
        };
        let report = |runtime: Option<&CanonicalMaterialRuntimeState>| {
            let mut job = SolutionIndicatorJob::new_topology(
                std::sync::Arc::new(mesh.mesh.clone()),
                quadratic.clone(),
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&scene),
                snapshot.clone(),
                options,
            );
            if let Some(runtime) = runtime {
                job = job.with_instantaneous_materials(runtime.clone());
            }
            loop {
                if let Some(result) = job.advance(8_192) {
                    return result.unwrap().report;
                }
            }
        };
        assert_eq!(report(Some(&runtime)), report(None));
    }

    /// The composition's own falsifier, with every other physics removed.
    ///
    /// Hold the whole field at one constant value through prescribed nodes
    /// everywhere and pump the mass. The truth is known without a solver: the
    /// field is that constant, the complementary flux stays zero, no wave ever
    /// moves, and the energy is `0.5 M(t) g^2`, which breathes because `M`
    /// does. Every joule that moves came across the prescribed boundary.
    ///
    /// This is what separates the two accounting lanes. Charging that breathing
    /// to temporal work would make the balance close for entirely the wrong
    /// reason, and no fixture with a real wave in it could tell the difference.
    #[test]
    fn a_constant_prescribed_field_over_a_pumped_mass_is_all_boundary_exchange() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.3),
            frequency_hz: ScalarField::constant(1.1),
            phase_radians: ScalarField::constant(0.35),
        };
        let operator = compile(&scene).unwrap();
        let base = operator.base();
        const HELD: f64 = 0.4;

        // Every node prescribed, so nothing is free to evolve.
        let prescribed = vec![
            Some(TimeSignal::Harmonic {
                offset: HELD,
                amplitude: 0.0,
                frequency_hz: 0.0,
                phase_radians: 0.0,
            });
            base.degrees_of_freedom()
        ];
        let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();

        let runtime = operator.initial_runtime();
        let ceiling = 0.4 * operator.maximum_time_step();
        let target = 0.35;
        let mut previous: Option<(f64, f64)> = None;
        for refinement in [1.0, 0.5, 0.25] {
            let steps = (target / (ceiling * refinement)).ceil() as u64;
            let time_step = target / steps as f64;
            let primary = operator
                .primary_mass_at(0.0, &runtime)
                .unwrap()
                .iter()
                .map(|mass| mass * HELD)
                .collect::<Vec<_>>();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let mut state =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap();
            let before = state.energy(&operator).unwrap();
            let mut exchange = 0.0;
            let mut work = 0.0;
            for _ in 0..steps {
                let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
                exchange += accounting.prescribed_exchange;
                work += accounting.temporal_work;
            }
            let after = state.energy(&operator).unwrap();

            // The field never moved, so nothing radiated and it is still held.
            assert!(
                state
                    .complementary_flux()
                    .iter()
                    .all(|flux| flux.norm() < 1.0e-12),
                "a held field must not radiate"
            );
            let mass = operator.primary_mass_at(state.time(), &runtime).unwrap();
            for (flux, mass) in state.primary_flux().iter().zip(&mass) {
                assert!((flux / mass - HELD).abs() < 1.0e-12);
            }

            // Both lanes are genuinely active, and in the ratio the stage
            // equations predict: holding `u` fixed while `M` breathes gives
            // the drive `-M' g^2 / 2` and the boundary `+M' g^2`.
            assert!(work.abs() > 1.0e-3, "the fixture must pump, got {work}");
            assert!(
                (exchange + 2.0 * work).abs() < 2.0e-2 * work.abs(),
                "exchange should be twice the drive and opposite, got {exchange} against {work}"
            );

            let residual = after - before - work - exchange;
            if let Some((coarse_step, coarse_residual)) = previous {
                let order = (coarse_residual.abs() / residual.abs()).log2()
                    / (coarse_step / time_step).log2();
                assert!(
                    order > 1.7,
                    "the unaccounted remainder must be the splitting's own, which is second \
                     order; measured {order:.2} between dt {coarse_step:.3e} and {time_step:.3e}"
                );
            }
            previous = Some((time_step, residual));
        }
    }

    /// An inert generation must step a source and a prescribed wall exactly as
    /// the fixed path does, or the two paths mean different things by the same
    /// scene and no comparison between them is worth anything.
    ///
    /// One deliberate difference is checked rather than hidden: the fixed path
    /// samples a prescribed signal half a step in on the first kick, and the
    /// temporal path samples it at the stage. With a constant signal the two
    /// coincide exactly, which is what this pins down; a varying signal differs
    /// at second order, which is the accuracy both paths already claim. Beside
    /// a second-order wall the prescribed side is on the wall's trace, where
    /// the two paths hold a pin at different fields and the same constant.
    #[test]
    fn an_inert_generation_steps_forcing_exactly_as_the_fixed_path_does() {
        crate::canonical_wave::under_each_wall_step(|_| {
            for condition in [
                OuterBoundaryCondition::Reflecting,
                OuterBoundaryCondition::SecondOrderOutgoing,
            ] {
                for integrator in [
                    CanonicalIntegrator::Leapfrog,
                    CanonicalIntegrator::FourthOrder,
                ] {
                    inert_forcing_matches_the_fixed_path(condition, integrator);
                }
            }
        });
    }

    fn inert_forcing_matches_the_fixed_path(
        condition: OuterBoundaryCondition,
        integrator: CanonicalIntegrator,
    ) {
        let scene = TopologyScene::default();
        let operator = walled(condition, &scene);
        let base = operator.base();
        let count = base.degrees_of_freedom();

        // A wall of prescribed nodes on one side, at a constant value.
        let mut prescribed = vec![None; count];
        for (node, point) in base.node_points().iter().enumerate() {
            if point.x < -0.999 {
                prescribed[node] = Some(TimeSignal::Harmonic {
                    offset: 0.17,
                    amplitude: 0.0,
                    frequency_hz: 0.0,
                    phase_radians: 0.0,
                });
            }
        }
        assert!(
            prescribed.iter().any(Option::is_some),
            "the fixture needs a prescribed wall"
        );
        let mut forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        // And a volume source, so both exchange lanes are exercised at once.
        forcing
            .push_source(
                CanonicalSource::direct(
                    base,
                    base.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.0, 0.9, 1.7, 0.4),
                )
                .unwrap(),
            )
            .unwrap();

        let time_step = 0.4 * operator.maximum_time_step();
        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.06 * (1.3 * point.x - 0.9 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (0.8 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();

        // Both paths start from a state that already satisfies the constraint,
        // which is what the constrained system's initial condition means. The
        // fixed path would otherwise absorb the violation into its first step.
        let temporal =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary.clone())
                .unwrap();
        let mut temporal = temporal
            .pinned(&operator, &forcing)
            .unwrap()
            .with_integrator(integrator);
        let mut fixed = CanonicalWaveState::new(
            base,
            time_step,
            temporal.primary_flux().to_vec(),
            complementary,
        )
        .unwrap()
        .with_integrator(integrator);

        for _ in 0..24 {
            let temporal_accounting = temporal.step_with_forcing(&operator, &forcing).unwrap();
            let fixed_accounting = fixed.step_with_forcing(base, &forcing).unwrap();
            assert!(
                (temporal_accounting.source_work - fixed_accounting.source_work).abs() < 1.0e-12,
                "{condition:?}"
            );
            assert!(
                (temporal_accounting.prescribed_exchange - fixed_accounting.prescribed_exchange)
                    .abs()
                    < 1.0e-12,
                "{condition:?}"
            );
            assert!(
                (temporal_accounting.boundary_loss - fixed_accounting.boundary_loss).abs()
                    < 1.0e-12,
                "{condition:?}"
            );
            // An inert medium does no temporal work, whatever else it does.
            assert!(temporal_accounting.temporal_work.abs() < 1.0e-12);
        }
        for (temporal, fixed) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
            assert!((temporal - fixed).abs() < 1.0e-12, "{condition:?}");
        }
        for (temporal, fixed) in temporal
            .complementary_flux()
            .iter()
            .zip(fixed.complementary_flux())
        {
            assert!((*temporal - *fixed).norm() < 1.0e-12, "{condition:?}");
        }
    }

    /// A pumped row whose own flux carries a loss: the complementary row in
    /// each skin - the stiffness row in Mechanical and TM, the density row in
    /// TE - with the loss on the field that row holds. The pump's work is the
    /// trapezoid over the conservative core, which starts where the first
    /// loss half leaves the flux; read before that half, it was booked at
    /// first order, 1.3e-3 of the energy off over three seconds at the
    /// production step, and the splitting residual took the difference
    /// (PH-17, 2026-10-15).
    #[test]
    fn a_pumped_complementary_row_with_its_own_loss_balances_at_second_order() {
        let tm = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Tm,
        };
        let te = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Te,
        };
        let loss = || {
            Some(LossChannel {
                base_rate: ScalarField::constant(0.6),
                law: DampingLaw::constant(),
            })
        };
        for physics in [PhysicsModel::Mechanical, tm, te] {
            let mut scene = TopologyScene {
                physics,
                ..TopologyScene::default()
            };
            let material = &mut scene.materials[0];
            if physics == te {
                material.mass_law.drive = pump(0.25, 1.3, 0.2);
                material.electric_loss = loss();
            } else {
                material.stiffness_law.drive = pump(0.25, 1.3, 0.2);
                if physics == tm {
                    material.magnetic_loss = loss();
                } else {
                    material.electric_loss = loss();
                }
            }
            let operator = compile(&scene).unwrap();
            let forcing = CanonicalForcing::none(operator.base());
            let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.6, 1.0);
            assert!(total.temporal_work.abs() > 1.0e-4, "{physics:?}: {total:?}");
            assert!(total.complementary_loss > 1.0e-4, "{physics:?}: {total:?}");
            assert_eq!(total.primary_loss, 0.0, "{physics:?}: {total:?}");
        }
    }

    /// A dissipating medium whose rate is itself driven.
    ///
    /// The specification concedes first-order accuracy for a varying loss rate
    /// and keeps the second-order lossless step. That concession is about
    /// resolving the *rate*, not about the accounting, so both are measured
    /// rather than assumed: the composed step keeps a second-order energy
    /// balance and the dissipation lanes stay passive.
    #[test]
    fn a_driven_loss_dissipates_passively_and_still_balances_to_second_order() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.25),
            frequency_hz: ScalarField::constant(1.3),
            phase_radians: ScalarField::constant(0.2),
        };
        scene.materials[0].electric_loss = Some(LossChannel {
            base_rate: ScalarField::constant(0.6),
            law: DampingLaw {
                rate: RateLaw::Constant,
                drive: TimeDrive::ParametricPump {
                    depth: ScalarField::constant(0.5),
                    frequency_hz: ScalarField::constant(0.8),
                    phase_radians: ScalarField::constant(-0.3),
                },
                gate: None,
            },
        });
        let operator = compile(&scene).unwrap();
        assert!(
            !operator.conservative_bulk_supported(),
            "but it is not a conservative bulk"
        );
        let base = operator.base();
        let forcing = CanonicalForcing::none(base);

        let ceiling = 0.4 * operator.maximum_time_step();
        let target = 0.3;
        let mut previous: Option<(f64, f64)> = None;
        for refinement in [1.0, 0.5, 0.25] {
            let steps = (target / (ceiling * refinement)).ceil() as u64;
            let time_step = target / steps as f64;
            let primary = base
                .node_points()
                .iter()
                .map(|point| 0.07 * (1.5 * point.x - 1.1 * point.y).sin())
                .collect::<Vec<_>>();
            let potential = base
                .node_points()
                .iter()
                .map(|point| 0.04 * (0.9 * point.x + 1.3 * point.y).cos())
                .collect::<Vec<_>>();
            let complementary = base.compatible_flux(&potential).unwrap();
            let mut state =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap();

            let before = state.energy(&operator).unwrap();
            let mut work = 0.0;
            let mut removed = 0.0;
            for _ in 0..steps {
                let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
                assert!(
                    accounting.primary_loss >= 0.0 && accounting.complementary_loss >= 0.0,
                    "a passive channel cannot add energy"
                );
                work += accounting.temporal_work;
                removed += accounting.primary_loss + accounting.complementary_loss;
            }
            let after = state.energy(&operator).unwrap();
            assert!(removed > 1.0e-6, "the fixture must actually dissipate");

            let residual = after - before - work + removed;
            if let Some((coarse_step, coarse_residual)) = previous {
                let order = (coarse_residual.abs() / residual.abs()).log2()
                    / (coarse_step / time_step).log2();
                assert!(
                    order > 1.7,
                    "the composed step must keep its second-order balance, measured \
                     {order:.2} between dt {coarse_step:.3e} and {time_step:.3e}"
                );
            }
            previous = Some((time_step, residual));
        }
    }

    /// The dissipation map must reduce to the fixed path's exponential when
    /// nothing is driven, or the same scene would decay differently depending
    /// on which stepper ran it.
    #[test]
    fn an_inert_constant_loss_decays_exactly_as_the_fixed_path_does() {
        let mut scene = TopologyScene::default();
        set_primary_loss(
            &mut scene.materials[0],
            scene.physics,
            ScalarField::constant(0.45),
        );
        let operator = compile(&scene).unwrap();
        let base = operator.base();
        let forcing = CanonicalForcing::none(base);
        let time_step = 0.4 * operator.maximum_time_step();

        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.05 * (1.2 * point.x + 0.7 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (1.1 * point.x - 0.6 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let mut temporal = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            primary.clone(),
            complementary.clone(),
        )
        .unwrap();
        let mut fixed = CanonicalWaveState::new(base, time_step, primary, complementary).unwrap();

        for _ in 0..24 {
            let temporal_accounting = temporal.step_with_forcing(&operator, &forcing).unwrap();
            let fixed_accounting = fixed.step_with_forcing(base, &forcing).unwrap();
            assert!(
                (temporal_accounting.primary_loss - fixed_accounting.primary_loss).abs() < 1.0e-12
            );
            assert!(
                (temporal_accounting.complementary_loss - fixed_accounting.complementary_loss)
                    .abs()
                    < 1.0e-12
            );
        }
        for (temporal, fixed) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
            assert!((temporal - fixed).abs() < 1.0e-12);
        }
        for (temporal, fixed) in temporal
            .complementary_flux()
            .iter()
            .zip(fixed.complementary_flux())
        {
            assert!((*temporal - *fixed).norm() < 1.0e-12);
        }
    }

    /// What the frozen reference impedance costs, as far as this fixture can
    /// say.
    ///
    /// An absorbing wall is assembled from the medium it was built against and
    /// stays there; a medium that has since moved leaves the wall mistuned by
    /// exactly that ratio. The specification permits this only as a documented,
    /// tested approximation, so the cost is measured rather than asserted.
    ///
    /// A Switch is the right instrument: it moves the mass to a new constant
    /// value, so the mismatch is steady rather than smeared over a drive's
    /// cycle. Two confounds had to be removed before the signal appeared at
    /// all. Cumulative escape says nothing, because reflected energy simply
    /// leaves on its next encounter; and a heavier medium is slower by
    /// `sqrt(f)`, so a fixed clock scores a wave that has not yet reached the
    /// wall as reflected.
    #[test]
    fn a_frozen_wall_reflects_more_as_the_medium_moves_away_from_it() {
        let mut remaining = Vec::new();
        for alternate in [1.0, 2.2, 6.0] {
            let mut scene = TopologyScene::default();
            if alternate != 1.0 {
                scene.materials[0].mass_law.alternate = Some(ScalarField::constant(alternate));
            }
            scene.materials[0].switch_ramp = 0.0;
            let mut base_scene = scene.clone();
            strip_temporal_laws(&mut base_scene.materials);
            let mesh = meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.22,
                    ..MeshingOptions::default()
                },
            )
            .unwrap();
            let quadratic = assembled(
                &mesh,
                &base_scene,
                OuterBoundaryCondition::FirstOrderOutgoing,
            )
            .unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let base = operator.base();
            let forcing = CanonicalForcing::none(base);
            let time_step = 0.4 * operator.maximum_time_step();

            // A smooth blob in the middle, so what leaves is radiation rather
            // than a boundary artefact.
            let primary = base
                .node_points()
                .iter()
                .map(|point| {
                    let radius = point.norm();
                    0.1 * (-12.0 * radius * radius).exp()
                })
                .collect::<Vec<_>>();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let mut state =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap();
            // Land the Switch immediately, so the medium is already at its new
            // value while the wall still holds the old one.
            if alternate != 1.0 {
                let material = operator.initial_runtime().records()[0].material();
                state
                    .runtime_mut()
                    .begin_switch(material, true, 0.0, 0.0)
                    .unwrap();
            }

            let initial = state.energy(&operator).unwrap();
            // One encounter, not many. Over a long run reflected energy simply
            // leaves on its next pass, so cumulative escape says nothing about
            // the reflection coefficient; what is still inside just after the
            // wave has reached the wall does.
            // Equal propagation distance, not equal time: a heavier medium is
            // slower by `sqrt(f)`, and comparing at a fixed clock would score
            // a wave that has not reached the wall yet as reflected energy.
            let steps = (1.6 * alternate.sqrt() / time_step).round() as u64;
            for _ in 0..steps {
                let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
                assert!(accounting.boundary_loss >= 0.0, "a wall cannot inject");
            }
            remaining.push(state.energy(&operator).unwrap() / initial);
        }

        // A matched wall lets most of one encounter through; what stays is the
        // first-order condition's own angular imperfection, which is large
        // enough that it dominates a small mismatch.
        assert!(
            remaining[0] < 0.15,
            "a matched wall should pass most of the wave, left {}",
            remaining[0]
        );
        // The mismatch is real and grows with it. This deliberately does not
        // assert the continuous normal-incidence coefficient: measured, a
        // mismatch of `f = 2.2` leaves about `0.003` more behind against a
        // predicted `R^2 = 0.038`, and only by `f = 6` does the excess
        // (`0.085`) approach the predicted `0.177`. A blob radiating into a
        // square box is not a normal-incidence experiment, and the matched
        // wall's own residual swamps the moderate case; calibrating that curve
        // needs packet tracking rather than this residual, and is recorded as
        // open rather than asserted here.
        for pair in remaining.windows(2) {
            assert!(
                pair[1] > pair[0],
                "a worse mismatch cannot keep less behind: {remaining:?}"
            );
        }
        assert!(
            remaining[2] > 1.5 * remaining[0],
            "a sixfold mismatch must be unmistakable, {remaining:?}"
        );
    }

    /// An absorbing wall must damp exactly as the fixed path's does when
    /// nothing is driven, or the same scene would radiate differently
    /// depending on which stepper ran it.
    #[test]
    fn an_inert_absorbing_wall_damps_exactly_as_the_fixed_path_does() {
        let scene = TopologyScene::default();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic =
            assembled(&mesh, &scene, OuterBoundaryCondition::FirstOrderOutgoing).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        assert!(
            base.first_order_boundary_damping()
                .iter()
                .any(|value| *value != 0.0),
            "the fixture needs an absorbing wall"
        );
        let forcing = CanonicalForcing::none(base);
        let time_step = 0.4 * operator.maximum_time_step();

        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.06 * (1.4 * point.x - 0.8 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (0.9 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let mut temporal = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            primary.clone(),
            complementary.clone(),
        )
        .unwrap();
        let mut fixed = CanonicalWaveState::new(base, time_step, primary, complementary).unwrap();

        let mut escaped = 0.0;
        for _ in 0..24 {
            let temporal_accounting = temporal.step_with_forcing(&operator, &forcing).unwrap();
            let fixed_accounting = fixed.step_with_forcing(base, &forcing).unwrap();
            assert!(
                (temporal_accounting.boundary_loss - fixed_accounting.boundary_loss).abs()
                    < 1.0e-12
            );
            escaped += temporal_accounting.boundary_loss;
        }
        assert!(escaped > 1.0e-6, "the wall must actually radiate");
        for (temporal, fixed) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
            assert!((temporal - fixed).abs() < 1.0e-12);
        }
        for (temporal, fixed) in temporal
            .complementary_flux()
            .iter()
            .zip(fixed.complementary_flux())
        {
            assert!((*temporal - *fixed).norm() < 1.0e-12);
        }
    }

    /// A second-order outgoing boundary in a driven medium.
    ///
    /// This is the wall whose factorization cannot be cached: the trace
    /// admittance, the modal couplings and the Schur complement all scale with
    /// the nodal mass, so a pumped medium rebuilds them at every stage. What
    /// has to survive that is the balance - the pole currents store energy,
    /// the wall carries some out, and the drive puts some in.
    #[test]
    fn a_driven_open_boundary_keeps_its_balance_second_order() {
        crate::canonical_wave::under_each_wall_step(|_| {
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
                depth: ScalarField::constant(0.18),
                frequency_hz: ScalarField::constant(1.2),
                phase_radians: ScalarField::constant(0.25),
            };
            let mut base_scene = scene.clone();
            strip_temporal_laws(&mut base_scene.materials);
            let mesh = meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.3,
                    ..MeshingOptions::default()
                },
            )
            .unwrap();
            let quadratic = assembled(
                &mesh,
                &base_scene,
                OuterBoundaryCondition::SecondOrderOutgoing,
            )
            .unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let base = operator.base();
            let forcing = CanonicalForcing::none(base);

            let ceiling = 0.4 * operator.maximum_time_step();
            let target = 0.2;
            let mut previous: Option<(f64, f64)> = None;
            for refinement in [1.0, 0.5, 0.25] {
                let steps = (target / (ceiling * refinement)).ceil() as u64;
                let time_step = target / steps as f64;
                let primary = base
                    .node_points()
                    .iter()
                    .map(|point| 0.05 * (1.5 * point.x - 0.9 * point.y).sin())
                    .collect::<Vec<_>>();
                let potential = base
                    .node_points()
                    .iter()
                    .map(|point| 0.03 * (1.0 * point.x + 1.3 * point.y).cos())
                    .collect::<Vec<_>>();
                let complementary = base.compatible_flux(&potential).unwrap();
                let mut state =
                    CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                        .unwrap();

                let before = state.energy(&operator).unwrap();
                let mut work = 0.0;
                let mut escaped = 0.0;
                for _ in 0..steps {
                    let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
                    assert!(accounting.boundary_loss >= 0.0, "a wall cannot inject");
                    work += accounting.temporal_work;
                    escaped += accounting.boundary_loss;
                }
                let after = state.energy(&operator).unwrap();
                assert!(escaped > 1.0e-6, "the wall must actually radiate");

                let residual = after - before - work + escaped;
                if let Some((coarse_step, coarse_residual)) = previous {
                    let order = (coarse_residual.abs() / residual.abs()).log2()
                        / (coarse_step / time_step).log2();
                    assert!(
                        order > 1.7,
                        "a nonlocal wall must not cost the balance its order, measured \
                     {order:.2} between dt {coarse_step:.3e} and {time_step:.3e}"
                    );
                }
                previous = Some((time_step, residual));
            }
        });
    }

    /// A second-order outgoing boundary, inert, must evolve exactly as the
    /// fixed path's does - including its pole currents, which are the only
    /// state on this path that is neither a field nor a local spring.
    #[test]
    fn an_inert_open_boundary_evolves_exactly_as_the_fixed_path_does() {
        crate::canonical_wave::under_each_wall_step(|_| {
            let scene = TopologyScene::default();
            let mesh = meshed(
                &scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.3,
                    ..MeshingOptions::default()
                },
            )
            .unwrap();
            let quadratic =
                assembled(&mesh, &scene, OuterBoundaryCondition::SecondOrderOutgoing).unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let base = operator.base();
            assert!(base.outgoing_boundary().is_some());
            assert!(!operator.conservative_bulk_supported());
            let forcing = CanonicalForcing::none(base);
            let time_step = 0.4 * operator.maximum_time_step();

            let primary = base
                .node_points()
                .iter()
                .map(|point| 0.05 * (1.5 * point.x - 0.9 * point.y).sin())
                .collect::<Vec<_>>();
            let potential = base
                .node_points()
                .iter()
                .map(|point| 0.03 * (1.0 * point.x + 1.3 * point.y).cos())
                .collect::<Vec<_>>();
            let complementary = base.compatible_flux(&potential).unwrap();
            let mut temporal = CanonicalTemporalWaveState::new(
                &operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            let mut fixed =
                CanonicalWaveState::new(base, time_step, primary, complementary).unwrap();

            let mut escaped = 0.0;
            for _ in 0..24 {
                let temporal_accounting = temporal.step_with_forcing(&operator, &forcing).unwrap();
                let fixed_accounting = fixed.step_with_forcing(base, &forcing).unwrap();
                assert!(
                    (temporal_accounting.boundary_loss - fixed_accounting.boundary_loss).abs()
                        < 1.0e-12,
                    "boundary loss diverged"
                );
                escaped += temporal_accounting.boundary_loss;
            }
            assert!(escaped > 1.0e-6, "the wall must actually radiate");
            for (temporal, fixed) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
                assert!((temporal - fixed).abs() < 1.0e-12);
            }
            for (temporal, fixed) in temporal
                .complementary_flux()
                .iter()
                .zip(fixed.complementary_flux())
            {
                assert!((*temporal - *fixed).norm() < 1.0e-12);
            }
        });
    }

    /// The same gap, inert, must evolve exactly as the fixed path's does.
    #[test]
    fn an_inert_thin_gap_evolves_exactly_as_the_fixed_path_does() {
        let mut scene = TopologyScene::default();
        add_baffle(
            &mut scene,
            CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            thin_gap(120.0),
        );
        let mesh = meshed(
            &scene,
            17,
            MeshingOptions {
                target_edge_length: 0.18,
                minimum_angle_degrees: 14.0,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        assert!(!base.thin_gap_samples().is_empty());
        let forcing = CanonicalForcing::none(base);
        let time_step = 0.4 * operator.maximum_time_step();

        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.05 * (1.6 * point.x - 1.0 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (0.8 * point.x + 1.4 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let mut temporal = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            primary.clone(),
            complementary.clone(),
        )
        .unwrap();
        let mut fixed = CanonicalWaveState::new(base, time_step, primary, complementary).unwrap();

        for _ in 0..24 {
            temporal.step_with_forcing(&operator, &forcing).unwrap();
            fixed.step_with_forcing(base, &forcing).unwrap();
        }
        assert!(
            temporal
                .thin_gap_jump()
                .iter()
                .any(|jump| jump.abs() > 1.0e-9),
            "the gap must actually open"
        );
        for (temporal, fixed) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
            assert!((temporal - fixed).abs() < 1.0e-12);
        }
        for (temporal, fixed) in temporal
            .complementary_flux()
            .iter()
            .zip(fixed.complementary_flux())
        {
            assert!((*temporal - *fixed).norm() < 1.0e-12);
        }
        assert!(
            (temporal.energy(&operator).unwrap() - fixed.energy(base).unwrap()).abs() < 1.0e-12
        );
    }

    /// A thin gap across a baffle, in a driven medium.
    ///
    /// The gap is a spring with a displacement of its own, so it stores energy
    /// the bulk fields cannot account for. Two things follow, and both are
    /// checked: that store belongs to the state's total energy, or the balance
    /// charges it to the splitting remainder; and its drift belongs to the
    /// same subflow as the complementary flux's, over the same interval and on
    /// the same midpoint field, which is what makes the local split exact.
    #[test]
    fn a_thin_gap_stores_energy_and_keeps_the_balance_second_order() {
        let mut scene = TopologyScene::default();
        add_baffle(
            &mut scene,
            CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            thin_gap(120.0),
        );
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(1.1),
            phase_radians: ScalarField::constant(0.3),
        };

        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            17,
            MeshingOptions {
                target_edge_length: 0.18,
                minimum_angle_degrees: 14.0,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        assert!(
            !base.thin_gap_samples().is_empty(),
            "the fixture needs a thin gap"
        );
        assert!(!operator.conservative_bulk_supported());
        let forcing = CanonicalForcing::none(base);

        let ceiling = 0.4 * operator.maximum_time_step();
        let target = 0.25;
        let mut previous: Option<(f64, f64)> = None;
        for refinement in [1.0, 0.5, 0.25] {
            let steps = (target / (ceiling * refinement)).ceil() as u64;
            let time_step = target / steps as f64;
            let primary = base
                .node_points()
                .iter()
                .map(|point| 0.05 * (1.6 * point.x - 1.0 * point.y).sin())
                .collect::<Vec<_>>();
            let potential = base
                .node_points()
                .iter()
                .map(|point| 0.03 * (0.8 * point.x + 1.4 * point.y).cos())
                .collect::<Vec<_>>();
            let complementary = base.compatible_flux(&potential).unwrap();
            let mut state =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap();

            let before = state.energy(&operator).unwrap();
            let mut work = 0.0;
            for _ in 0..steps {
                work += state
                    .step_with_forcing(&operator, &forcing)
                    .unwrap()
                    .temporal_work;
            }
            let after = state.energy(&operator).unwrap();
            assert!(
                state.thin_gap_jump().iter().any(|jump| jump.abs() > 1.0e-9),
                "the gap must actually open"
            );

            let residual = after - before - work;
            if let Some((coarse_step, coarse_residual)) = previous {
                let order = (coarse_residual.abs() / residual.abs()).log2()
                    / (coarse_step / time_step).log2();
                assert!(
                    order > 1.7,
                    "a gap must not cost the balance its order, measured {order:.2} between \
                     dt {coarse_step:.3e} and {time_step:.3e}"
                );
            }
            previous = Some((time_step, residual));
        }
    }

    /// The estimate's outgoing-history term checks the wall's state over the
    /// last step against the trapezoid relation `ΔX = dt (G X̂ + E (s̄ − F̄))`.
    /// The trapezoid wall step satisfies that relation, so the term reads
    /// roundoff on either path where the half kicks leave a defect: the
    /// trace's law holds exactly in discrete time.
    #[test]
    fn the_trapezoid_wall_step_leaves_no_outgoing_history_defect() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic =
            assembled(&mesh, &scene, OuterBoundaryCondition::SecondOrderOutgoing).unwrap();
        let inert = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = inert.base();
        let time_step = inert.recommended_time_step();
        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.05 * (1.7 * point.x - 0.9 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (1.1 * point.x + 1.4 * point.y).cos())
            .collect::<Vec<_>>();
        let forcing = CanonicalForcing::none(base);
        let auxiliary_of = |state: &CanonicalWaveState| match state.auxiliaries() {
            crate::CanonicalAuxiliaryState::Linear(auxiliaries) => auxiliaries
                .thin_gap_jump()
                .iter()
                .chain(auxiliaries.outgoing_z())
                .copied()
                .collect::<Vec<_>>(),
            crate::CanonicalAuxiliaryState::None => Vec::new(),
        };
        let defect = |wall_step| {
            let mut state = CanonicalWaveState::from_primary_and_potential(
                base, time_step, &primary, &potential,
            )
            .unwrap()
            .with_wall_step(base, wall_step)
            .unwrap();
            for _ in 0..20 {
                state.step_with_forcing(base, &forcing).unwrap();
            }
            let mut next = state.clone();
            next.step_with_forcing(base, &forcing).unwrap();
            let snapshot = CanonicalIndicatorSnapshot {
                mesh_revision: mesh.mesh_revision,
                primary_flux: next.primary_flux().to_vec(),
                previous_primary_flux: state.primary_flux().to_vec(),
                complementary_flux: next.complementary_flux().to_vec(),
                previous_complementary_flux: state.complementary_flux().to_vec(),
                auxiliary: auxiliary_of(&next),
                previous_auxiliary: auxiliary_of(&state),
                integrated_field: vec![],
                previous_integrated_field: vec![],
                time: next.time(),
                time_step,
            };
            let fixed =
                crate::canonical_indicator_supplement(&mesh, base, &forcing, &snapshot).unwrap();
            let temporal = canonical_temporal_indicator_supplement(
                &mesh,
                &inert,
                &forcing,
                &snapshot,
                &inert.initial_runtime(),
                0.0,
            )
            .unwrap();
            (fixed.outgoing_contribution, temporal.outgoing_contribution)
        };
        let halves = defect(CanonicalWallStep::HalfKicks);
        let trapezoid = defect(CanonicalWallStep::Trapezoid);
        assert!(halves.0 > 0.0 && halves.1 > 0.0, "{halves:?}");
        assert!(
            trapezoid.0 < 1.0e-12 * halves.0,
            "{trapezoid:?} against {halves:?}"
        );
        assert!(
            trapezoid.1 < 1.0e-12 * halves.1,
            "{trapezoid:?} against {halves:?}"
        );
    }

    /// What an application holding a law-carrying document actually hits.
    #[test]
    fn a_law_carrying_scene_needs_a_stripped_base_the_temporal_operator_can_reuse() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(1.0),
            phase_radians: ScalarField::constant(0.0),
        };
        let mut stripped = scene.clone();
        strip_temporal_laws(&mut stripped.materials);
        let mesh = meshed(
            &stripped,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &stripped, OuterBoundaryCondition::Reflecting).unwrap();
        // The fixed compiler refuses it, by the same gate that stops a law
        // being executed as a static medium.
        assert!(
            crate::CanonicalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1
            )
            .is_err()
        );
        // The temporal one strips for its base and keeps the laws for itself.
        let whole = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();

        // And an application that already built that stripped base reuses it
        // rather than compiling the assembly twice. The two routes must agree,
        // or the reuse would be a second definition of the operator.
        let base = std::sync::Arc::new(
            crate::CanonicalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&stripped),
                1,
            )
            .unwrap(),
        );
        let reused = CanonicalTemporalWaveOperator::from_base(
            base.clone(),
            &mesh,
            &quadratic,
            crate::TopologyWaveModel::from_topology_scene(&scene),
        )
        .unwrap();
        assert_eq!(
            whole.maximum_time_step(),
            reused.maximum_time_step(),
            "the reused base must give the same trajectory bound"
        );
        assert_eq!(
            whole.conservative_bulk_supported(),
            reused.conservative_bulk_supported()
        );
        let runtime = whole.initial_runtime();
        assert_eq!(
            whole.primary_mass_at(0.3, &runtime).unwrap(),
            reused.primary_mass_at(0.3, &runtime).unwrap(),
            "the reused base must give the same instantaneous coefficients"
        );

        // A preparation builds it in steps across frames, and builds the
        // same operator (C8.5).
        let mut job = CanonicalTemporalAssemblyJob::new(
            base,
            std::sync::Arc::new(mesh.mesh.clone()),
            std::sync::Arc::new(quadratic.clone()),
            TopologyWaveModel::from_topology_scene(&scene),
        );
        let mut steps = 0;
        let stepped = loop {
            steps += 1;
            if let Some(result) = job.advance(1) {
                break result.unwrap();
            }
        };
        assert!(steps > 3, "{steps} steps");
        assert!(stepped == reused, "the steps built another operator");
        assert!(job.advance(1).is_none(), "a spent job builds nothing more");
    }

    /// Two things the variable-coefficient supplement has to get right. On an
    /// inert medium it must reproduce the fixed one exactly, or the temporal
    /// path would report different errors for the same physics. And on a
    /// driven one it must differ, because reusing the authored coefficients
    /// charges the estimator for the medium's own modulation and refines
    /// against it.
    /// The supplement's boundary defect terms, against the fixed path's own.
    ///
    /// An outgoing wall used to be refused outright here, on a contract written
    /// when the temporal path executed only the conservative bulk. It executes
    /// open boundaries now, so the estimate has to carry their defect - and a
    /// document with an outgoing wall is the default one, which is how this
    /// reached a user as "AMR fails at load". The earlier parity fixture is a
    /// reflecting box, so it could not have caught it.
    fn open_boundary_supplement_matches_the_fixed_one_when_inert() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic =
            assembled(&mesh, &scene, OuterBoundaryCondition::SecondOrderOutgoing).unwrap();
        let inert = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = inert.base();
        assert!(
            base.outgoing_boundary().is_some(),
            "the fixture needs the wall it is about"
        );
        let time_step = 0.4 * inert.maximum_time_step();
        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.05 * (1.7 * point.x - 0.9 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.03 * (1.1 * point.x + 1.4 * point.y).cos())
            .collect::<Vec<_>>();
        // The half kicks leave a defect against the trapezoid relation the
        // outgoing-history term checks; the trapezoid wall step leaves none
        // (`the_trapezoid_wall_step_leaves_no_outgoing_history_defect`).
        let state =
            CanonicalWaveState::from_primary_and_potential(base, time_step, &primary, &potential)
                .unwrap()
                .with_wall_step(base, CanonicalWallStep::HalfKicks)
                .unwrap();
        let forcing = CanonicalForcing::none(base);
        let mut next = state.clone();
        next.step_with_forcing(base, &forcing).unwrap();
        let auxiliary_of = |state: &CanonicalWaveState| match state.auxiliaries() {
            crate::CanonicalAuxiliaryState::Linear(auxiliaries) => auxiliaries
                .thin_gap_jump()
                .iter()
                .chain(auxiliaries.outgoing_z())
                .copied()
                .collect::<Vec<_>>(),
            crate::CanonicalAuxiliaryState::None => Vec::new(),
        };
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: next.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: next.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            auxiliary: auxiliary_of(&next),
            previous_auxiliary: auxiliary_of(&state),
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: time_step,
            time_step,
        };
        let fixed =
            crate::canonical_indicator_supplement(&mesh, base, &forcing, &snapshot).unwrap();
        let runtime = inert.initial_runtime();
        let temporal = canonical_temporal_indicator_supplement(
            &mesh, &inert, &forcing, &snapshot, &runtime, 0.0,
        )
        .expect("an open boundary must not refuse the estimate");
        assert!(
            fixed.outgoing_contribution > 0.0,
            "the fixture must exercise the term it is checking"
        );
        assert!(
            (temporal.outgoing_contribution - fixed.outgoing_contribution).abs()
                <= 1.0e-10 * fixed.outgoing_contribution.abs().max(1.0e-12),
            "inert outgoing defect differs: {} against {}",
            temporal.outgoing_contribution,
            fixed.outgoing_contribution
        );
        for (element, (left, right)) in temporal
            .element_boundary_residual
            .iter()
            .zip(&fixed.element_boundary_residual)
            .enumerate()
        {
            assert!(
                (left - right).abs() <= 1.0e-10 * right.abs().max(1.0e-12),
                "inert boundary residual differs at {element}: {left} against {right}"
            );
        }
        // MESH-15 of the 2026-10-20 review: the wall's pole store is energy
        // too, and the driven supplement left its share out of the elements
        // along the wall, so the indicator jumped when a drive switched on.
        let differing = temporal
            .element_energy
            .iter()
            .zip(&fixed.element_energy)
            .filter(|(left, right)| (*left - *right).abs() > 1.0e-10 * right.abs().max(1.0e-12))
            .count();
        assert_eq!(
            differing, 0,
            "inert element energy differs on {differing} elements"
        );
    }

    #[test]
    fn temporal_supplement_matches_the_fixed_one_when_inert_and_departs_when_driven() {
        open_boundary_supplement_matches_the_fixed_one_when_inert();
        let inert_scene = initial();
        let mesh = meshed(
            &inert_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &inert_scene, OuterBoundaryCondition::Reflecting).unwrap();

        let inert = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&inert_scene),
            1,
        )
        .unwrap();
        let base = inert.base();
        let time_step = 0.4 * inert.maximum_time_step();
        let primary = base
            .node_points()
            .iter()
            .map(|point| 0.09 + 0.05 * (2.0 * point.x - 1.3 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.04 * (1.6 * point.x + 0.9 * point.y).cos())
            .collect::<Vec<_>>();
        let state =
            CanonicalWaveState::from_primary_and_potential(base, time_step, &primary, &potential)
                .unwrap();
        let mut next = state.clone();
        next.step(base).unwrap();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: next.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: next.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            auxiliary: vec![],
            previous_auxiliary: vec![],
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: time_step,
            time_step,
        };

        let forcing = crate::CanonicalForcing::none(base);
        let fixed =
            crate::canonical_indicator_supplement(&mesh, base, &forcing, &snapshot).unwrap();
        let runtime = inert.initial_runtime();
        let temporal = canonical_temporal_indicator_supplement(
            &mesh,
            &inert,
            &CanonicalForcing::none(inert.base()),
            &snapshot,
            &runtime,
            0.0,
        )
        .unwrap();
        for (element, (left, right)) in temporal
            .element_energy
            .iter()
            .zip(&fixed.element_energy)
            .enumerate()
        {
            assert!(
                (left - right).abs() <= 1.0e-12 * right.abs().max(1.0e-12),
                "inert energy differs at {element}: {left} against {right}"
            );
        }
        assert!(
            (temporal.drift_contribution - fixed.drift_contribution).abs()
                <= 1.0e-12 * fixed.drift_contribution.abs().max(1.0e-12),
            "inert drift differs: {} against {}",
            temporal.drift_contribution,
            fixed.drift_contribution
        );
        assert!(
            (temporal.complementary_recovery_contribution
                - fixed.complementary_recovery_contribution)
                .abs()
                <= 1.0e-12 * fixed.complementary_recovery_contribution.abs().max(1.0e-12)
        );

        // Now the same state under a driven medium. The fixed supplement is
        // blind to the modulation; the temporal one is not.
        let mut driven_scene = initial();
        driven_scene.materials[0].mass_law.drive = pump(0.35, 0.8, 0.4);
        driven_scene.materials[0].stiffness_law.drive = pump(0.3, 0.6, -0.2);
        let driven = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&driven_scene),
            1,
        )
        .unwrap();
        let runtime = driven.initial_runtime();
        let driven_supplement = canonical_temporal_indicator_supplement(
            &mesh,
            &driven,
            &CanonicalForcing::none(driven.base()),
            &snapshot,
            &runtime,
            0.0,
        )
        .unwrap();
        let energy: f64 = driven_supplement.element_energy.iter().sum();
        let inert_energy: f64 = fixed.element_energy.iter().sum();
        assert!(
            (energy - inert_energy).abs() > 1.0e-3 * inert_energy.abs(),
            "the drive must move the estimator's energy: {energy} against {inert_energy}"
        );
        assert!(
            driven_supplement
                .element_energy
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );

        // And it reads the runtime it is given. A frequency edit committed
        // some time before the snapshot keeps the old carrier's phase at the
        // commit, so by the snapshot the carrier has drifted from the authored
        // anchor by the frequency change times the elapsed time - here about
        // 1.7 rad. A caller passing the authored runtime estimates a field
        // under a coefficient the solver never used.
        let mut carried = runtime.clone();
        let old_drive = pump(0.35, 1.7, 0.4)
            .evaluate(&driven_scene.materials[0].parameters)
            .unwrap();
        carried
            .preserve_carrier(
                driven_scene.materials[0].id,
                CanonicalMaterialDrive::MassCoefficient,
                old_drive,
                -0.3,
            )
            .unwrap();
        let carried_supplement = canonical_temporal_indicator_supplement(
            &mesh,
            &driven,
            &CanonicalForcing::none(driven.base()),
            &snapshot,
            &carried,
            0.0,
        )
        .unwrap();
        let carried_energy: f64 = carried_supplement.element_energy.iter().sum();
        assert!(
            (carried_energy - energy).abs() > 1.0e-3 * energy.abs(),
            "the carried phase must move the estimate: {carried_energy} against {energy}"
        );
    }

    /// End to end: a travelling modulation must actually shrink the mesh the
    /// indicator asks for, everywhere the pattern reaches, and it must do so
    /// on a field quiet enough that no error estimate would have asked.
    #[test]
    fn a_travelling_modulation_sizes_the_mesh_even_on_a_quiet_field() {
        let mut scene = initial();
        let wavenumber = 24.0;
        scene.materials[0].stiffness_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.25),
            frequency_hz: ScalarField::constant(0.4),
            phase_radians: ScalarField::constant(0.0),
            wavenumber: ScalarField::constant(wavenumber),
            angle_radians: ScalarField::constant(0.2),
        };

        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = std::sync::Arc::new(
            meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.25,
                    ..MeshingOptions::default()
                },
            )
            .unwrap(),
        );
        let quadratic = std::sync::Arc::new(
            assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap(),
        );
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();

        let demand = operator.resolution_demand();
        let elements_per_wavelength = 5.0;
        let pattern_limit = demand.coefficient_wavelength / elements_per_wavelength;
        assert!(
            (demand.coefficient_wavelength - std::f64::consts::TAU / wavenumber).abs() < 1.0e-12
        );

        // A field small enough that the accuracy estimate has nothing to say.
        let count = quadratic.degrees_of_freedom();
        let snapshot = crate::QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: vec![1.0e-9; count],
            velocity: vec![0.0; count],
            acceleration: vec![0.0; count],
            volume_acceleration: vec![0.0; count],
            time: 0.0,
            time_step: 0.4 * operator.maximum_time_step(),
        };
        let mut job = crate::SolutionIndicatorJob::new_topology(
            std::sync::Arc::new(mesh.mesh.clone()),
            quadratic.clone(),
            &mesh.plan,
            TopologyWaveModel::from_topology_scene(&base_scene),
            snapshot,
            crate::SolutionIndicatorOptions {
                minimum_edge_length: 0.005,
                maximum_edge_length: 0.25,
                elements_per_wavelength,
                ..Default::default()
            },
        )
        .with_coefficient_patterns(operator.resolution_demand_by_material());
        let result = loop {
            if let Some(result) = job.advance(4_096) {
                break result.unwrap();
            }
        };

        assert!(
            result.report.smallest_wavelength_target <= pattern_limit * (1.0 + 1.0e-9),
            "the pattern must reach the size rule: {} against {pattern_limit}",
            result.report.smallest_wavelength_target
        );
        assert!(
            result.report.limit_refine_candidates > 0,
            "a mesh at 0.25 cannot carry a {:.4} pattern and must be asked to refine",
            demand.coefficient_wavelength
        );
        assert_eq!(
            result.report.error_refine_candidates, 0,
            "the field is quiet, so nothing here is an accuracy decision"
        );
        for target in &result.element_targets {
            assert!(
                *target <= pattern_limit * (1.0 + 1.0e-9),
                "an element was left at {target}, above the pattern limit {pattern_limit}"
            );
        }
    }

    /// The pattern binds only the material that carries it. A travelling
    /// drive in an inclusion holds the inclusion's elements to its floor and
    /// leaves the background, which carries no pattern and no wave here, to
    /// its own limits; grading spreads the floor a little way out and no
    /// further. Held to the shortest pattern anywhere, the background was
    /// refined to the inclusion's floor whatever the error read.
    #[test]
    fn a_travelling_modulation_sizes_only_its_own_material() {
        let mut scene = initial();
        let interior = RegionId(2);
        fill_hole(&mut scene, CurveId(1), interior);
        let wavenumber = 24.0;
        scene.materials.push(Material {
            id: crate::MaterialId(2),
            name: "pumped".into(),
            stiffness_law: CoefficientLaw {
                drive: TimeDrive::TravellingModulation {
                    depth: ScalarField::constant(0.25),
                    frequency_hz: ScalarField::constant(0.4),
                    phase_radians: ScalarField::constant(0.0),
                    wavenumber: ScalarField::constant(wavenumber),
                    angle_radians: ScalarField::constant(0.2),
                },
                ..CoefficientLaw::linear()
            },
            ..Material::default_medium()
        });
        scene.regions.push(Region {
            id: interior,
            material: crate::MaterialId(2),
            frame: MaterialFrame::world(),
        });
        let (mesh, quadratic, operator) = generation(&scene, 0.25, 1);
        let patterns = operator.resolution_demand_by_material();
        assert_eq!(
            patterns.keys().copied().collect::<Vec<_>>(),
            [crate::MaterialId(2)]
        );
        assert_eq!(
            CanonicalTemporalResolution::of_each_material(&scene.materials).unwrap(),
            patterns
        );
        let elements_per_wavelength = 5.0;
        let pattern_limit = std::f64::consts::TAU / wavenumber / elements_per_wavelength;
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let count = quadratic.degrees_of_freedom();
        let mesh = std::sync::Arc::new(mesh);
        let snapshot = crate::QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: vec![1.0e-9; count],
            velocity: vec![0.0; count],
            acceleration: vec![0.0; count],
            volume_acceleration: vec![0.0; count],
            time: 0.0,
            time_step: 0.4 * operator.maximum_time_step(),
        };
        let mut job = crate::SolutionIndicatorJob::new_topology(
            std::sync::Arc::new(mesh.mesh.clone()),
            std::sync::Arc::new(quadratic),
            &mesh.plan,
            TopologyWaveModel::from_topology_scene(&base_scene),
            snapshot,
            crate::SolutionIndicatorOptions {
                minimum_edge_length: 0.005,
                maximum_edge_length: 0.25,
                elements_per_wavelength,
                ..Default::default()
            },
        )
        .with_coefficient_patterns(patterns);
        let result = loop {
            if let Some(result) = job.advance(4_096) {
                break result.unwrap();
            }
        };
        let (mut inside, mut outside, mut outside_free) = (0, 0, 0);
        for (triangle, target) in mesh.triangles.iter().zip(&result.element_targets) {
            if triangle.region == interior {
                inside += 1;
                assert!(
                    *target <= pattern_limit * (1.0 + 1.0e-9),
                    "an inclusion element was left at {target}, above {pattern_limit}"
                );
            } else {
                outside += 1;
                outside_free += usize::from(*target > 2.0 * pattern_limit);
            }
        }
        assert!(inside > 0 && result.report.limit_refine_candidates > 0);
        assert!(
            2 * outside_free > outside,
            "{outside_free} of {outside} background elements kept clear of the pattern floor"
        );
    }

    /// A drive's sidebands are field content, which the error estimate reads
    /// from the solver's own flux. The one thing a drive demands of the mesh
    /// whatever the field is the spatial pattern a travelling drive writes
    /// into the coefficients.
    #[test]
    fn only_a_travelling_drive_demands_a_mesh_of_its_own() {
        let pattern = |scene: &TopologyScene| {
            compile(scene)
                .unwrap()
                .resolution_demand()
                .coefficient_wavelength
        };
        assert!(pattern(&initial()).is_infinite());

        // Neither a deep pump nor a sharp smoothed square writes a pattern.
        let mut pumped = initial();
        pumped.materials[0].mass_law.drive = pump(0.9, 0.5, 0.0);
        assert!(pattern(&pumped).is_infinite());
        let mut crystal = initial();
        crystal.materials[0].mass_law.drive = TimeDrive::TimeCrystal {
            depth: ScalarField::constant(0.3),
            frequency_hz: ScalarField::constant(1.0),
            phase_radians: ScalarField::constant(0.0),
            sharpness: ScalarField::constant(6.0),
        };
        assert!(pattern(&crystal).is_infinite());

        // A travelling drive patterns the operator in space, which binds the
        // mesh on its own, independently of any source; at zero depth it
        // writes nothing.
        let travelling = |depth: f64| {
            let mut scene = initial();
            scene.materials[0].stiffness_law.drive = TimeDrive::TravellingModulation {
                depth: ScalarField::constant(depth),
                frequency_hz: ScalarField::constant(0.4),
                phase_radians: ScalarField::constant(0.0),
                wavenumber: ScalarField::constant(8.0),
                angle_radians: ScalarField::constant(0.3),
            };
            pattern(&scene)
        };
        let wavelength = travelling(0.2);
        assert!(
            (wavelength - std::f64::consts::TAU / 8.0).abs() < 1.0e-12,
            "got {wavelength}"
        );
        assert!(travelling(0.0).is_infinite());
    }

    /// The pump power must be the actual time derivative of the energy at
    /// fixed state, or a consumer reporting it would mislabel drift as
    /// physics. Checked against a central difference of the energy with the
    /// canonical state held still.
    #[test]
    fn temporal_energy_breakdown_reports_the_actual_pump_power() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.27, 0.72, 0.19);
        scene.materials[0].stiffness_law.drive = TimeDrive::TimeCrystal {
            depth: ScalarField::constant(0.16),
            frequency_hz: ScalarField::constant(0.54),
            phase_radians: ScalarField::constant(-0.21),
            sharpness: ScalarField::constant(2.6),
        };
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let primary = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 0.11 + 0.19 * (0.9 * point.x - 1.3 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 0.06 * (1.4 * point.x + 0.5 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = operator.base().compatible_flux(&potential).unwrap();

        let time = 0.41;
        let breakdown = canonical_temporal_energy_breakdown(
            &operator,
            &primary,
            &complementary,
            time,
            &runtime,
        )
        .unwrap();
        let total = operator
            .energy_at(&primary, &complementary, time, &runtime)
            .unwrap();
        assert!((breakdown.total() - total).abs() < 1.0e-12);
        assert!(breakdown.primary > 0.0 && breakdown.complementary > 0.0);

        let step = 1.0e-5;
        let ahead = operator
            .energy_at(&primary, &complementary, time + step, &runtime)
            .unwrap();
        let behind = operator
            .energy_at(&primary, &complementary, time - step, &runtime)
            .unwrap();
        let difference = (ahead - behind) / (2.0 * step);
        assert!(
            (breakdown.temporal_power - difference).abs() < 1.0e-6 * difference.abs().max(1.0),
            "analytic pump power {} against difference {difference}",
            breakdown.temporal_power
        );
        assert!(
            breakdown.temporal_power.abs() > 1.0e-6,
            "the fixture must pump"
        );
    }

    /// The breakdown covers only the free bulk, so a generation carrying loss
    /// or an open boundary is refused rather than reported with its other
    /// exchanges silently missing.
    #[test]
    fn temporal_energy_breakdown_refuses_a_composed_system() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.2, 0.6, 0.0);
        set_primary_loss(
            &mut scene.materials[0],
            scene.physics,
            ScalarField::constant(0.35),
        );
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let primary = vec![0.1; operator.base().degrees_of_freedom()];
        let complementary =
            vec![Point2::default(); operator.base().complementary_degrees_of_freedom()];
        assert!(!operator.conservative_bulk_supported());
        assert!(
            canonical_temporal_energy_breakdown(
                &operator,
                &primary,
                &complementary,
                0.3,
                &runtime,
            )
            .is_err()
        );
    }

    /// A probe over every face must still report the solver's own energy when
    /// the material is driven, which means evaluating the assembled nodal map
    /// at the sampled instant rather than reusing the authored one.
    #[test]
    fn temporal_area_probe_over_every_face_reports_the_instantaneous_energy() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.31),
            frequency_hz: ScalarField::constant(0.65),
            phase_radians: ScalarField::constant(0.22),
            wavenumber: ScalarField::constant(3.4),
            angle_radians: ScalarField::constant(0.4),
        };
        scene.materials[0].stiffness_law.drive = pump(0.19, 0.5, -0.3);

        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let stencil = QuadraticAreaStencil::build_topology(
            &mesh,
            &quadratic,
            &mesh.plan,
            TopologyWaveModel::from_topology_scene(&base_scene),
            crate::AreaProbeShape::Region(BACKGROUND_REGION),
        )
        .unwrap();

        let runtime = operator.initial_runtime();
        let time = 0.53;
        let primary = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 0.14 + 0.21 * (1.1 * point.x - 0.6 * point.y).sin())
            .collect::<Vec<_>>();
        let potential = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 0.07 * (0.8 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = operator.base().compatible_flux(&potential).unwrap();

        let sample = sample_temporal_canonical_area(
            &stencil,
            &operator,
            &primary,
            &complementary,
            &[],
            time,
            &runtime,
        )
        .unwrap();
        let expected = operator
            .energy_at(&primary, &complementary, time, &runtime)
            .unwrap();
        assert!((sample.coverage - 1.0).abs() < 1.0e-9);
        assert!(
            (sample.total_energy - expected).abs() < 1.0e-9 * expected,
            "area probe reported {} against the solver's {expected}",
            sample.total_energy
        );
        // The driven answer must actually differ from the inert one, or this
        // fixture would pass without exercising any of the new evaluation.
        let inert =
            sample_canonical_area(&stencil, operator.base(), &primary, &complementary).unwrap();
        assert!(
            relative_gap(sample.total_energy, inert.total_energy) > 1.0e-3,
            "the drive must move the energy: {} against {}",
            sample.total_energy,
            inert.total_energy
        );
        assert!(relative_gap(sample.rms_complementary, inert.rms_complementary) > 1.0e-3);
    }

    /// On a field-dependent medium the area readout reads fields through the
    /// maps the solver inverts, and splits each node's stored energy over the
    /// materials meeting there, so a probe over every face reports exactly
    /// the solver's energy, junction nodes included.
    #[test]
    fn a_nonlinear_area_probe_over_every_face_reports_the_solver_energy() {
        // Two materials of different laws meeting on a disk's rim, so its
        // nodes carry a share of each: the scene had one material, so no
        // junction, and a split that read every node through one law summed
        // right (VER-15 of the 2026-10-20 review).
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = kerr(0.8);
        scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
        let mut second = scene.materials[0].clone();
        second.id = MaterialId(2);
        second.name = "Second".into();
        second.mass_density = ScalarField::constant(2.5);
        second.mass_law.field = saturable_law(1.5, 0.3);
        second.stiffness_law.field = saturable_law(3.0, 0.5);
        scene.materials.push(second);
        scene.regions.push(Region {
            id: RegionId(2),
            material: MaterialId(2),
            frame: MaterialFrame::world(),
        });
        add_inclusion(
            &mut scene,
            CurveId(1),
            Point2::new(0.4, 0.3),
            0.35,
            RegionId(2),
        );
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let mut owners = vec![BTreeSet::new(); operator.base().degrees_of_freedom()];
        for (contribution, sample) in operator
            .base()
            .primary_contributions()
            .iter()
            .zip(operator.primary.iter())
        {
            owners[contribution.node as usize].insert(sample.coefficient.material);
        }
        let junctions = owners.iter().filter(|owners| owners.len() == 2).count();
        assert!(junctions >= 3, "{junctions} junction nodes");
        let runtime = operator.initial_runtime();
        let (primary, complementary) = strong_fluxes(&operator, 6.0);
        let expected = operator
            .energy_at(&primary, &complementary, 0.0, &runtime)
            .unwrap();
        let mut total = 0.0;
        for region in &base_scene.regions {
            let stencil = QuadraticAreaStencil::build_topology(
                &mesh,
                &quadratic,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&base_scene),
                crate::AreaProbeShape::Region(region.id),
            )
            .unwrap();
            total += sample_temporal_canonical_area(
                &stencil,
                &operator,
                &primary,
                &complementary,
                &[],
                0.0,
                &runtime,
            )
            .unwrap()
            .total_energy;
        }
        assert!(
            (total - expected).abs() < 1.0e-9 * expected,
            "the faces summed to {total} against the solver's {expected}"
        );
        let linear = sample_canonical_area_total(
            &mesh,
            &quadratic,
            &base_scene,
            &operator,
            &primary,
            &complementary,
        );
        assert!(
            relative_gap(total, linear) > 1.0e-2,
            "a strong field must read differently from the linear map: {total} against {linear}"
        );
    }

    fn sample_canonical_area_total(
        mesh: &Meshed,
        quadratic: &QuadraticWaveOperator,
        scene: &TopologyScene,
        operator: &CanonicalTemporalWaveOperator,
        primary: &[f64],
        complementary: &[Point2],
    ) -> f64 {
        scene
            .regions
            .iter()
            .map(|region| {
                let stencil = QuadraticAreaStencil::build_topology(
                    mesh,
                    quadratic,
                    &mesh.plan,
                    TopologyWaveModel::from_topology_scene(scene),
                    crate::AreaProbeShape::Region(region.id),
                )
                .unwrap();
                sample_canonical_area(&stencil, operator.base(), primary, complementary)
                    .unwrap()
                    .total_energy
            })
            .sum()
    }

    /// The size rule's smallest wavelength target, largest field tangent and
    /// most field-law harmonics on a uniform Kerr medium of `chi` carrying a
    /// 2 Hz harmonic field of envelope one, sampled at `phase`.
    fn kerr_size_rule(chi: f64, phase: f64) -> (f64, f64, u32) {
        let mut scene = initial();
        scene.materials[0].mass_law.field = kerr(chi);
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = std::sync::Arc::new(
            meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.25,
                    ..MeshingOptions::default()
                },
            )
            .unwrap(),
        );
        let quadratic = std::sync::Arc::new(
            assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap(),
        );
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let frequency = 2.0;
        let omega = std::f64::consts::TAU * frequency;
        let count = quadratic.degrees_of_freedom();
        let snapshot = crate::QuadraticSolutionSnapshot {
            mesh_revision: mesh.mesh_revision,
            displacement: vec![phase.cos(); count],
            velocity: vec![-omega * phase.sin(); count],
            acceleration: vec![0.0; count],
            volume_acceleration: vec![0.0; count],
            time: 0.0,
            time_step: 0.4 * operator.maximum_time_step(),
        };
        let mut job = crate::SolutionIndicatorJob::new_topology(
            std::sync::Arc::new(mesh.mesh.clone()),
            quadratic.clone(),
            &mesh.plan,
            TopologyWaveModel::from_topology_scene(&scene),
            snapshot,
            crate::SolutionIndicatorOptions {
                minimum_edge_length: 1.0e-4,
                maximum_edge_length: 10.0,
                forcing_frequency_hz: frequency,
                ..Default::default()
            },
        )
        .with_instantaneous_materials(operator.initial_runtime());
        let report = loop {
            if let Some(result) = job.advance(4_096) {
                break result.unwrap().report;
            }
        };
        (
            report.smallest_wavelength_target,
            report.largest_field_tangent,
            report.field_law_harmonics,
        )
    }

    /// The size rule on a self-focusing medium divides its wavelength floor by
    /// `√(ḡ + Aḡ′)` at the field's envelope `A`, `1 + 3χA²` for Kerr, and reads
    /// the same at every phase of a cycle, so it does not retarget elements
    /// twice a period. At χ = 0.8 the swing also makes the fifth harmonic,
    /// which the floor resolves as well.
    #[test]
    fn the_size_rule_resolves_the_wavelength_a_strong_kerr_field_makes() {
        let (linear, unit, none) = kerr_size_rule(0.0, 0.3);
        assert_eq!((unit, none), (1.0, 0));
        let (kerr_target, tangent, harmonics) = kerr_size_rule(0.8, 0.3);
        assert!(
            (tangent - (1.0 + 3.0 * 0.8)).abs() < 1.0e-12,
            "tangent {tangent}"
        );
        assert_eq!(harmonics, 2);
        assert!(
            (5.0 * kerr_target * tangent.sqrt() - linear).abs() < 1.0e-9 * linear,
            "{kerr_target} against {linear}"
        );
        let (other_phase, _, _) = kerr_size_rule(0.8, 1.9);
        assert!((other_phase - kerr_target).abs() < 1.0e-9 * kerr_target);
    }

    /// A Kerr coefficient swings through `χA²/(2 + χA²)` over a cycle, a pump
    /// of the wave's own making at twice its frequency, and the size rule
    /// resolves each odd harmonic whose share, half that depth per step,
    /// stays at or above 1%. At envelope one: χ = 0.02 makes none, 0.2 the
    /// third, 0.8 the fifth.
    #[test]
    fn the_size_rule_resolves_the_harmonics_a_kerr_field_makes() {
        let (linear, _, _) = kerr_size_rule(0.0, 0.3);
        for (chi, expected) in [(0.02, 0), (0.2, 1), (0.8, 2)] {
            let (target, tangent, harmonics) = kerr_size_rule(chi, 0.3);
            assert_eq!(harmonics, expected, "χ = {chi}");
            let factor = f64::from(1 + 2 * expected) * tangent.sqrt();
            assert!(
                (factor * target - linear).abs() < 1.0e-9 * linear,
                "χ = {chi}: {target} against {linear}"
            );
        }
    }

    /// The count is the drive rule's `depth/2` per step, gated at the same
    /// 1% floor: none below it, and one more each time `(depth/2)ⁿ` stays
    /// above it for another `n`.
    #[test]
    fn a_field_law_counts_the_harmonics_its_depth_keeps_above_the_floor() {
        let count = CanonicalTemporalResolution::field_law_harmonics;
        assert_eq!(count(0.0), 0);
        assert_eq!(count(0.019), 0);
        assert_eq!(count(0.02), 1);
        assert_eq!(count(0.199), 1);
        assert_eq!(count(0.2), 2);
        assert_eq!(count(0.45), 3);
        assert_eq!(count(1.0), 6);
        assert_eq!(count(f64::NAN), 0);
    }

    fn relative_gap(left: f64, right: f64) -> f64 {
        (left - right).abs() / left.abs().max(right.abs()).max(1.0e-12)
    }

    #[test]
    fn travelling_complementary_drive_is_resolved_at_each_sample() {
        let mut scene = initial();
        scene.materials[0].stiffness_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.42),
            frequency_hz: ScalarField::constant(0.7),
            phase_radians: ScalarField::constant(0.15),
            wavenumber: ScalarField::constant(9.0),
            angle_radians: ScalarField::constant(0.3),
        };
        let operator = compile(&scene).unwrap();
        let barycentric = [0.21, 0.37, 0.42];
        let nodes = operator.base().element_nodes()[0];
        let quadratic = QuadraticPointStencil {
            element: 0,
            barycentric,
            nodes,
            value_weights: enriched_quadratic_basis(barycentric),
            gradient_weights: [Point2::default(); 7],
            region: BACKGROUND_REGION,
            mass_density: 1.0,
            stiffness: SymmetricTensor2::isotropic(1.0),
        };
        let stencil = CanonicalTemporalPointStencil::from_quadratic(quadratic, &operator).unwrap();
        let runtime = operator.initial_runtime();
        let time = 0.44;
        let flux = Point2::new(0.27, -0.19);
        let complementary = vec![flux; operator.base().complementary_degrees_of_freedom()];

        let factors = stencil
            .sample_coefficients()
            .iter()
            .map(|coefficient| coefficient.factor_at(time, &runtime).unwrap())
            .collect::<Vec<_>>();
        let spread = factors.iter().copied().fold(f64::MIN, f64::max)
            - factors.iter().copied().fold(f64::MAX, f64::min);
        assert!(
            spread > 0.05,
            "the fixture must actually vary across the element, got {spread}"
        );

        let mut expected = Point2::default();
        for (entry, factor) in stencil.fixed().recovery.iter().zip(&factors) {
            expected = expected + entry.inverse.apply(flux) / *factor * entry.weight;
        }
        let actual = stencil
            .complementary_field(&complementary, time, &runtime)
            .unwrap();
        assert!((actual - expected).norm() < 1.0e-12);

        // The order that a nonlinear law could not serve, kept here only to
        // show the two answers are genuinely different under modulation.
        let probe_factor = stencil
            .complementary_coefficient()
            .factor_at(time, &runtime)
            .unwrap();
        let flux_first = stencil.fixed().sample_inverses[0].apply(flux) / probe_factor;
        assert!((actual - flux_first).norm() > 1.0e-4);
    }

    #[test]
    fn travelling_primary_drive_is_sampled_in_the_region_material_frame() {
        let mut scene = initial();
        scene.regions[0].frame = MaterialFrame {
            origin: Point2::new(0.2, -0.1),
            angle_radians: 0.37,
            ..MaterialFrame::world()
        };
        scene.materials[0].mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.25),
            frequency_hz: ScalarField::constant(0.0),
            phase_radians: ScalarField::constant(0.2),
            wavenumber: ScalarField::constant(4.0),
            angle_radians: ScalarField::constant(-0.3),
        };
        let temporal = compile(&scene).unwrap();
        let runtime = temporal.initial_runtime();
        let mass = temporal.primary_mass_at(0.0, &runtime).unwrap();
        // The frame's coordinates worked out here, from its origin and angle,
        // and the drive's factor from them: read from the coordinates the
        // compile stored, a frame ignored or misread moved the expected mass
        // with the actual one (VER-13 of the 2026-10-20 review).
        let (sin, cos) = 0.37_f64.sin_cos();
        let mut expected = vec![0.0; temporal.base().degrees_of_freedom()];
        for contribution in temporal.base().primary_contributions() {
            let point = temporal.base().node_points()[contribution.node as usize];
            let (dx, dy) = (point.x - 0.2, point.y + 0.1);
            let (x, y) = (cos * dx + sin * dy, -sin * dx + cos * dy);
            let along = x * (-0.3_f64).cos() + y * (-0.3_f64).sin();
            let factor = 1.0 + 0.25 * (0.2 - 4.0 * along).cos();
            expected[contribution.node as usize] +=
                contribution.geometric_weight * contribution.reference_coefficient * factor;
        }
        for (node, (actual, expected)) in mass.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-12 * expected.abs(),
                "node {node}: {actual} against {expected}"
            );
        }
        assert!(
            mass.iter()
                .zip(temporal.base().primary_mass())
                .any(|(actual, base)| (actual / base - 1.0).abs() > 0.05)
        );
    }

    #[test]
    fn shared_nodes_gather_independently_driven_material_contributions() {
        let mut scene = TopologyScene::default();
        let mut second = scene.materials[0].clone();
        second.id = MaterialId(2);
        second.name = "Second".into();
        scene.materials[0].mass_law.drive = pump(0.2, 0.0, 0.0);
        second.mass_law.drive = pump(0.2, 0.0, std::f64::consts::PI);
        scene.materials.push(second);
        scene.regions.push(Region {
            id: RegionId(2),
            material: MaterialId(2),
            frame: MaterialFrame::world(),
        });
        add_inclusion(
            &mut scene,
            CurveId(1),
            Point2::new(0.5, 0.5),
            0.2,
            RegionId(2),
        );
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.15,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let temporal = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let runtime = temporal.initial_runtime();
        let mass = temporal.primary_mass_at(0.0, &runtime).unwrap();
        let mut owners = vec![BTreeSet::new(); temporal.base().degrees_of_freedom()];
        for (contribution, sample) in temporal
            .base()
            .primary_contributions()
            .iter()
            .zip(temporal.primary.iter())
        {
            owners[contribution.node as usize].insert(sample.coefficient.material);
        }
        let mut shared = 0;
        let mut unshared_changed = 0;
        for ((mass, base), owners) in mass.iter().zip(temporal.base().primary_mass()).zip(owners) {
            if owners.len() == 2 {
                shared += 1;
                let ratio = mass / base;
                assert!(ratio > 0.8 + 1.0e-12 && ratio < 1.2 - 1.0e-12);
            } else if (mass - base).abs() > 1.0e-12 {
                unshared_changed += 1;
            }
        }
        assert!(shared >= 3);
        assert!(unshared_changed > 0);
    }

    #[test]
    fn te_places_mass_row_drive_on_the_complementary_field() {
        let mut scene = initial();
        scene.physics = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Te,
        };
        scene.materials[0].mass_law.drive = pump(0.25, 0.0, 0.0);
        let temporal = compile(&scene).unwrap();
        let runtime = temporal.initial_runtime();
        assert_eq!(
            temporal.primary_mass_at(0.0, &runtime).unwrap(),
            temporal.base().primary_mass()
        );
        let flux = vec![Point2::new(0.3, -0.2); temporal.base().complementary_degrees_of_freedom()];
        let base = temporal.base().complementary_field(&flux).unwrap();
        let driven = temporal
            .complementary_field_at(&flux, 0.0, &runtime)
            .unwrap();
        for (base, driven) in base.iter().zip(driven) {
            assert!((driven.x - base.x / 1.25).abs() < 1.0e-12);
            assert!((driven.y - base.y / 1.25).abs() < 1.0e-12);
        }
    }

    /// A uniform medium switched at once to four times its permittivity, no
    /// source, a field in both lanes. A temporal interface keeps `D` and `B`:
    /// the state is untouched, the field the switched coefficient divides -
    /// `E = D/ε`, the primary in TM and the complementary in TE - falls to a
    /// quarter exactly, its energy lane with it, and the other lane keeps its
    /// own. And the switched medium is the unswitched one slowed by two: in
    /// TM `(Q(t/2), b(t/2)/2)`, in TE `(Q(t/2)/2, b(t/2))` solve it, which the
    /// discrete step inherits at half the step - its `dt²/12` correction
    /// included, `dt²ω²` being invariant - so from the switch on the run
    /// matches an unswitched run from the same state at half the step, to
    /// rounding, under each integrator.
    #[test]
    fn a_uniform_permittivity_switch_keeps_d_and_b_and_runs_as_the_slower_medium() {
        for polarization in [
            ElectromagneticPolarization::Tm,
            ElectromagneticPolarization::Te,
        ] {
            let tm = polarization == ElectromagneticPolarization::Tm;
            let mut scene = TopologyScene {
                physics: PhysicsModel::Electromagnetic { polarization },
                ..TopologyScene::default()
            };
            scene.materials[0].mass_law.alternate = Some(ScalarField::constant(4.0));
            scene.materials[0].switch_ramp = 0.0;
            let material = scene.materials[0].id;
            let operator = compile(&scene).unwrap();
            let base = operator.base();
            let h = 0.4 * operator.maximum_time_step();
            for integrator in [
                CanonicalIntegrator::Leapfrog,
                CanonicalIntegrator::FourthOrder,
            ] {
                let primary = base
                    .node_points()
                    .iter()
                    .zip(base.primary_mass())
                    .map(|(p, mass)| {
                        // Two of the box's modes, so the field has no mean,
                        // which would stay in Q, and trades its energy with b.
                        let k = 0.5 * std::f64::consts::PI;
                        mass * ((k * (p.x + 1.0)).cos() * (k * (p.y + 1.0)).cos()
                            + 0.5 * (2.0 * k * (p.x + 1.0)).cos())
                    })
                    .collect();
                let complementary =
                    vec![Point2::default(); base.complementary_degrees_of_freedom()];
                let mut state =
                    CanonicalTemporalWaveState::new(&operator, h, primary, complementary)
                        .unwrap()
                        .with_integrator(integrator);
                // Run until both lanes hold a good share of the energy.
                for _ in 0..2000 {
                    state.step(&operator).unwrap();
                    let share = canonical_temporal_energy_breakdown(
                        &operator,
                        state.primary_flux(),
                        state.complementary_flux(),
                        state.time(),
                        state.runtime(),
                    )
                    .unwrap();
                    if share.complementary > 0.3 * share.total() {
                        break;
                    }
                }
                let (q, b, t) = (
                    state.primary_flux().to_vec(),
                    state.complementary_flux().to_vec(),
                    state.time(),
                );
                let before =
                    canonical_temporal_energy_breakdown(&operator, &q, &b, t, state.runtime())
                        .unwrap();
                let u_before = operator.primary_field_at(&q, t, state.runtime()).unwrap();
                let v_before = operator
                    .complementary_field_at(&b, t, state.runtime())
                    .unwrap();
                assert!(
                    before.primary > 0.1 * before.total()
                        && before.complementary > 0.3 * before.total(),
                    "{polarization:?}: the lanes hold {:.3e} and {:.3e} at {t:.3} s",
                    before.primary,
                    before.complementary,
                );

                state
                    .runtime_mut()
                    .begin_switch(material, true, t, 0.0)
                    .unwrap();

                // D and B are the state, which the switch leaves alone.
                assert_eq!(state.primary_flux(), &q[..]);
                assert_eq!(state.complementary_flux(), &b[..]);
                let after =
                    canonical_temporal_energy_breakdown(&operator, &q, &b, t, state.runtime())
                        .unwrap();
                let u_after = operator.primary_field_at(&q, t, state.runtime()).unwrap();
                let v_after = operator
                    .complementary_field_at(&b, t, state.runtime())
                    .unwrap();
                let u_scale = u_before.iter().fold(0.0_f64, |m, u| m.max(u.abs()));
                let v_scale = v_before.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
                let (u_factor, v_factor) = if tm { (0.25, 1.0) } else { (1.0, 0.25) };
                for (a, b) in u_after.iter().zip(&u_before) {
                    assert!(
                        (a - u_factor * b).abs() <= 1.0e-14 * u_scale,
                        "{polarization:?}: E {a} from {b}"
                    );
                }
                for (a, b) in v_after.iter().zip(&v_before) {
                    assert!(
                        (*a - *b * v_factor).norm() <= 1.0e-14 * v_scale,
                        "{polarization:?}: H {a:?} from {b:?}"
                    );
                }
                let total = before.total();
                assert!((after.primary - u_factor * before.primary).abs() < 1.0e-13 * total);
                assert!(
                    (after.complementary - v_factor * before.complementary).abs() < 1.0e-13 * total
                );

                // From here, the unswitched medium at half the step.
                let (q_reference, b_reference): (Vec<f64>, Vec<Point2>) = if tm {
                    (q.clone(), b.iter().map(|value| *value * 2.0).collect())
                } else {
                    (q.iter().map(|value| value * 2.0).collect(), b.clone())
                };
                let mut reference =
                    CanonicalTemporalWaveState::new(&operator, 0.5 * h, q_reference, b_reference)
                        .unwrap()
                        .with_integrator(integrator);
                for _ in 0..200 {
                    state.step(&operator).unwrap();
                    reference.step(&operator).unwrap();
                }
                let (q_scale, b_scale) = if tm { (1.0, 0.5) } else { (0.5, 1.0) };
                let q_norm = state
                    .primary_flux()
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                let b_norm = state
                    .complementary_flux()
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.norm()));
                let q_error = state
                    .primary_flux()
                    .iter()
                    .zip(reference.primary_flux())
                    .fold(0.0_f64, |m, (a, r)| m.max((a - q_scale * r).abs()))
                    / q_norm;
                let b_error = state
                    .complementary_flux()
                    .iter()
                    .zip(reference.complementary_flux())
                    .fold(0.0_f64, |m, (a, r)| m.max((*a - *r * b_scale).norm()))
                    / b_norm;
                assert!(
                    q_error < 1.0e-11 && b_error < 1.0e-11,
                    "{polarization:?} {integrator:?}: the switched run is {q_error:.2e} and {b_error:.2e} \
                     from the slower medium's"
                );
                // And it moved: the field 200 steps on is not the switch's.
                let moved = state
                    .primary_flux()
                    .iter()
                    .zip(&q)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
                    / q_norm;
                assert!(
                    moved > 0.1,
                    "{polarization:?} {integrator:?}: the field barely moved, {moved:.2e}"
                );
            }
        }
    }

    /// NUM-2 of the 2026-10-20 review: a driven handoff's fluxes were checked
    /// against the target's runtime as authored, and the carried one was
    /// installed only after. A defocusing Kerr medium switched to a heavier
    /// mass holds fluxes its authored mass cannot, and such a state was
    /// refused as past the law's bound.
    #[test]
    fn a_handoff_checks_its_fluxes_under_the_runtime_it_carries() {
        let mut scene = initial();
        scene.materials[0].mass_law.field = bounded_kerr(-0.2, 1.0);
        scene.materials[0].mass_law.alternate = Some(ScalarField::constant(4.0));
        let operator = compile(&scene).unwrap();
        let base = operator.base();
        let mut runtime = operator.initial_runtime();
        runtime
            .begin_switch(scene.materials[0].id, true, 0.0, 0.0)
            .unwrap();
        let primary_flux = base
            .primary_mass()
            .iter()
            .map(|mass| 2.0 * mass)
            .collect::<Vec<_>>();
        assert!(
            operator
                .primary_field_at(&primary_flux, 0.0, &runtime)
                .is_ok()
        );
        assert!(
            operator
                .primary_field_at(&primary_flux, 0.0, &operator.initial_runtime())
                .is_err()
        );
        let fields = crate::canonical_transfer::HandedFields {
            primary_flux,
            complementary_flux: vec![Point2::default(); base.complementary_degrees_of_freedom()],
            integrated: Default::default(),
            thin_gaps: vec![],
            outgoing_z: vec![],
        };
        let handed = CanonicalTemporalWaveState::from_handed(
            &operator,
            &CanonicalForcing::none(base),
            fields,
            runtime.clone(),
            (
                0.0,
                CanonicalIntegrator::default(),
                crate::canonical_wave::default_wall_step(),
            ),
            0.4 * operator.maximum_time_step(),
            0.0,
        )
        .expect("the state is held under the carried runtime");
        assert_eq!(handed.state.runtime, runtime);
    }

    /// NUM-12 of the 2026-10-20 review: the roundoff `stable_difference`
    /// suppresses had a floor of 1, so in a scene authored at small amplitude
    /// every difference under 1.8e-15 was dropped and the CPU reference stood
    /// still where the device propagated. Only a difference at the values'
    /// own roundoff goes: a constant read through two masses still gives
    /// nothing.
    #[test]
    fn a_small_field_keeps_its_gradient() {
        assert_eq!(stable_difference(1.1e-16, 1.0e-16), 1.1e-16 - 1.0e-16);
        assert_eq!(stable_difference(0.3 * (1.0 + f64::EPSILON), 0.3), 0.0);
        assert_eq!(stable_difference(3.0 * (1.0 + f64::EPSILON), 3.0), 0.0);
    }

    /// NUM-14 of the 2026-10-20 review: `bernoulli_map`'s guard for a small
    /// linear rate read `β·τ < 1e-12`, true for every negative duration, so a
    /// backward map dropped `β` and was not the forward one's inverse.
    #[test]
    fn the_van_der_pol_map_runs_backward_with_its_linear_rate() {
        let (flux, beta, k, duration) = (0.4, -0.8, 1.5, 0.3);
        let forward = bernoulli_map(flux, beta, k, duration);
        let back = bernoulli_map(forward, beta, k, -duration);
        assert!((back - flux).abs() < 1.0e-12, "{back} against {flux}");
    }

    #[test]
    fn switch_and_reciprocal_drive_modify_the_complete_primary_map() {
        let mut scene = initial();
        scene.materials[0].mass_law.alternate = Some(ScalarField::constant(4.0));
        scene.materials[0].mass_law.inverted = true;
        scene.materials[0].switch_ramp = 2.0;
        let temporal = compile(&scene).unwrap();
        let mut runtime = temporal.initial_runtime();
        runtime
            .begin_switch(scene.materials[0].id, true, 0.0, 2.0)
            .unwrap();
        let mass = temporal.primary_mass_at(1.0, &runtime).unwrap();
        for (mass, base) in mass.iter().zip(temporal.base().primary_mass()) {
            assert!((mass / base - 0.4).abs() < 1.0e-12);
        }
    }

    #[test]
    fn constant_loss_drive_follows_the_physical_channel() {
        let mut scene = initial();
        scene.physics = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Tm,
        };
        scene.materials[0].electric_loss = Some(LossChannel {
            base_rate: ScalarField::constant(0.4),
            law: DampingLaw {
                rate: RateLaw::Constant,
                drive: pump(0.25, 1.0, 0.0),
                gate: None,
            },
        });
        let temporal = compile(&scene).unwrap();
        let runtime = temporal.initial_runtime();
        let high = temporal.loss_rates_at(0.0, &runtime).unwrap();
        let low = temporal.loss_rates_at(0.5, &runtime).unwrap();
        assert!(
            high.primary
                .iter()
                .all(|rate| (*rate - 0.5).abs() < 1.0e-12)
        );
        assert!(low.primary.iter().all(|rate| (*rate - 0.3).abs() < 1.0e-12));
        assert!(high.complementary.iter().all(|rate| *rate == 0.0));
    }

    #[test]
    fn ordinary_production_compiler_still_rejects_a_driven_material() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.2, 1.0, 0.0);
        // The static assembly reads the medium with its laws stripped, as
        // production does: the assembly refuses a law as well (NUM-15 of the
        // 2026-10-20 review), and the refusal under test is the compiler's
        // own.
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(&base_scene, 1, MeshingOptions::default()).unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        // The refusal names the material and the row, because it shares its
        // error with a genuinely invalid coefficient and the two are
        // indistinguishable to anyone reading the application's message.
        let refusal = CanonicalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        );
        let Err(WaveError::MaterialEvaluation {
            material,
            coefficient,
            ..
        }) = &refusal
        else {
            panic!("expected a named refusal, got {refusal:?}");
        };
        assert_eq!(material, &scene.materials[0].name);
        assert_eq!(*coefficient, "mass law");
        assert_eq!(scene.regions[0].id, BACKGROUND_REGION);
    }

    fn reference_fluxes(operator: &CanonicalTemporalWaveOperator) -> (Vec<f64>, Vec<Point2>) {
        let primary = operator
            .base()
            .primary_mass()
            .iter()
            .enumerate()
            .map(|(index, mass)| mass * (0.07 * (index as f64 * 0.37).sin() + 0.03))
            .collect();
        let complementary = operator
            .base()
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, _)| {
                Point2::new(
                    0.02 * (index as f64 * 0.19).cos(),
                    0.015 * (index as f64 * 0.23).sin(),
                )
            })
            .collect();
        (primary, complementary)
    }

    #[test]
    fn inert_bulk_split_matches_the_existing_kdk_step() {
        let operator = compile(&initial()).unwrap();
        assert!(operator.conservative_bulk_supported());
        let time_step = 0.2 * operator.maximum_time_step();
        let (primary, complementary) = reference_fluxes(&operator);
        let mut fixed = CanonicalWaveState::new(
            operator.base(),
            time_step,
            primary.clone(),
            complementary.clone(),
        )
        .unwrap();
        let mut temporal =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary).unwrap();
        fixed.step(operator.base()).unwrap();
        temporal.step(&operator).unwrap();
        assert_eq!(temporal.primary_flux(), fixed.primary_flux());
        assert_eq!(temporal.complementary_flux(), fixed.complementary_flux());
    }

    #[test]
    fn driven_bulk_split_is_reversible_to_roundoff() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.24, 0.8, 0.31);
        scene.materials[0].stiffness_law.drive = pump(0.17, 0.6, -0.23);
        let operator = compile(&scene).unwrap();
        let time_step = 0.35 * operator.maximum_time_step();
        let (primary, complementary) = reference_fluxes(&operator);
        // Each fourth-order correction is even in the step, so the signed step
        // is the exact inverse under either form too.
        for form in [
            None,
            Some(FourthOrderForm::Drift),
            Some(FourthOrderForm::Kick),
        ] {
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            state = match form {
                None => state.with_integrator(CanonicalIntegrator::Leapfrog),
                Some(form) => state.with_fourth_order_form(form),
            };
            state.step_by(&operator, time_step).unwrap();
            state.step_by(&operator, -time_step).unwrap();
            assert!(state.time().abs() < 1.0e-15);
            for (actual, expected) in state.primary_flux().iter().zip(&primary) {
                assert!((actual - expected).abs() < 2.0e-14, "{form:?}");
            }
            for (actual, expected) in state.complementary_flux().iter().zip(&complementary) {
                assert!((actual.x - expected.x).abs() < 2.0e-14, "{form:?}");
                assert!((actual.y - expected.y).abs() < 2.0e-14, "{form:?}");
            }
        }
    }

    #[test]
    fn bulk_energy_rate_is_the_fixed_state_time_derivative() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.22, 0.9, 0.41);
        scene.materials[0].stiffness_law.drive = pump(0.13, 0.7, -0.19);
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let (primary, complementary) = reference_fluxes(&operator);
        let time = 0.37;
        let epsilon = 1.0e-6;
        let (_, rate) = operator
            .energy_and_rate_at(&primary, &complementary, time, &runtime)
            .unwrap();
        let before = operator
            .energy_at(&primary, &complementary, time - epsilon, &runtime)
            .unwrap();
        let after = operator
            .energy_at(&primary, &complementary, time + epsilon, &runtime)
            .unwrap();
        let numerical = (after - before) / (2.0 * epsilon);
        assert!((rate - numerical).abs() < 2.0e-9 * rate.abs().max(1.0));
    }

    #[test]
    fn temporal_work_residual_converges_at_second_order() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.31, 1.1, 0.27);
        scene.materials[0].stiffness_law.drive = pump(0.21, 0.9, -0.34);
        let operator = compile(&scene).unwrap();
        let coarse_step = 0.6 * operator.maximum_time_step();
        let (primary, complementary) = reference_fluxes(&operator);
        for integrator in [
            CanonicalIntegrator::Leapfrog,
            CanonicalIntegrator::FourthOrder,
        ] {
            let accumulated_residual = |time_step: f64, steps: usize| {
                let mut state = CanonicalTemporalWaveState::new(
                    &operator,
                    time_step,
                    primary.clone(),
                    complementary.clone(),
                )
                .unwrap()
                .with_integrator(integrator);
                (0..steps)
                    .map(|_| state.step(&operator).unwrap().splitting_residual)
                    .sum::<f64>()
            };
            let coarse = accumulated_residual(coarse_step, 16).abs();
            let fine = accumulated_residual(0.5 * coarse_step, 32).abs();
            assert!(coarse > 1.0e-12);
            assert!(
                fine < 0.35 * coarse,
                "{integrator:?}: coarse={coarse:e}, fine={fine:e}"
            );
        }
    }

    /// A gated pump on each row: a flat top on the mass, a Gaussian on the
    /// stiffness, placed by the length `span` of the run that watches them.
    fn gated_scene(span: f64) -> TopologyScene {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.31, 1.1, 0.27);
        scene.materials[0].mass_law.gate = Some(PulseTrain {
            envelope: PulseEnvelope::FlatTop {
                duration: 0.5 * span,
                edge: 0.15 * span,
            },
            start: 0.1 * span,
            repeat: 0.0,
        });
        scene.materials[0].stiffness_law.drive = pump(0.21, 0.9, -0.34);
        scene.materials[0].stiffness_law.gate = Some(PulseTrain {
            envelope: PulseEnvelope::Gaussian { width: 0.06 * span },
            start: 0.3 * span,
            repeat: 0.0,
        });
        scene
    }

    #[test]
    fn a_gated_drive_balances_its_temporal_work_at_second_order() {
        let steps = 48;
        let coarse_step = 0.6 * compile(&gated_scene(1.0)).unwrap().maximum_time_step();
        let operator = compile(&gated_scene(steps as f64 * coarse_step)).unwrap();
        let (primary, complementary) = reference_fluxes(&operator);
        let accumulated_residual = |time_step: f64, steps: usize| {
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            (0..steps)
                .map(|_| state.step(&operator).unwrap().splitting_residual)
                .sum::<f64>()
        };
        let coarse = accumulated_residual(coarse_step, steps).abs();
        let fine = accumulated_residual(0.5 * coarse_step, 2 * steps).abs();
        assert!(coarse > 1.0e-12);
        assert!(fine < 0.35 * coarse, "coarse={coarse:e}, fine={fine:e}");
    }

    /// Between pulses a gated medium is exactly its base: no temporal work
    /// at all, not a small one.
    #[test]
    fn a_gated_drive_does_no_work_between_its_pulses() {
        let steps = 60;
        let time_step = 0.6 * compile(&gated_scene(1.0)).unwrap().maximum_time_step();
        let span = 48.0 * time_step;
        let operator = compile(&gated_scene(span)).unwrap();
        let (primary, complementary) = reference_fluxes(&operator);
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary).unwrap();
        let (mut quiet, mut driven) = (0, 0);
        for _ in 0..steps {
            let start = state.time();
            let work = state.step(&operator).unwrap().temporal_work;
            // The mass pulse runs over [0.1, 0.6] of the span and the
            // stiffness pulse over [0.3, 0.78].
            if state.time() <= 0.1 * span || start >= 0.78 * span {
                assert_eq!(work, 0.0, "at {start}");
                quiet += 1;
            } else if start > 0.15 * span && state.time() < 0.7 * span {
                assert_ne!(work, 0.0, "at {start}");
                driven += 1;
            }
        }
        assert!(quiet > 10 && driven > 10, "{quiet} quiet, {driven} driven");
    }

    /// Raising a uniform mass slowly lowers every mode's frequency by
    /// `1/√(1 + d·g)` while each mode keeps its action `E/ω`. A field with no
    /// static part therefore holds `E₀/√(1 + d·g)` at the pulse's peak and
    /// `E₀` again once it has passed. A Gaussian four periods of the slowest
    /// mode wide excites it at twice its frequency by `e^-79`, nothing at all.
    /// At the peak the energy still sits off the invariant by the adiabatic
    /// term in `g''`, of order `d/(ωσ)²/8 ≈ 1e-3` (3.4e-4 measured); after
    /// it, only the leapfrog's own `(ωh)²/4 ≈ 9e-5` remains (3.6e-5).
    #[test]
    fn a_slow_gate_on_the_mass_keeps_every_modes_action() {
        let depth = 0.3;
        // The slowest mode of the 2 × 2 box runs at 0.25 Hz.
        let width = 4.0;
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = pump(depth, 0.0, 0.0);
        scene.materials[0].mass_law.gate = Some(PulseTrain {
            envelope: PulseEnvelope::Gaussian { width },
            start: 0.0,
            repeat: 0.0,
        });
        let operator = compile(&scene).unwrap();
        let mass = operator.base().primary_mass();
        let points = operator.base().node_points();
        assert_eq!(points.len(), mass.len());
        // Close to the slowest mode, less its mass-weighted mean, which is
        // the static uniform field.
        let field = points
            .iter()
            .map(|point| (0.5 * std::f64::consts::PI * point.x).sin())
            .collect::<Vec<_>>();
        let mean =
            field.iter().zip(mass).map(|(u, m)| u * m).sum::<f64>() / mass.iter().sum::<f64>();
        let primary = field
            .iter()
            .zip(mass)
            .map(|(u, m)| (u - mean) * m)
            .collect::<Vec<_>>();
        let time_step = 0.5 * operator.maximum_time_step();
        let mut state = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            primary,
            vec![Point2::default(); operator.base().complementary_degrees_of_freedom()],
        )
        .unwrap();
        let initial = state.energy(&operator).unwrap();
        let peak_time = 4.0 * width;
        let end_time = 8.0 * width + 1.0;
        let mut peak = None;
        while state.time() < end_time {
            state.step(&operator).unwrap();
            if peak.is_none() && state.time() >= peak_time {
                peak = Some(state.energy(&operator).unwrap());
            }
        }
        let peak = peak.unwrap() / initial;
        let after = state.energy(&operator).unwrap() / initial;
        let expected = 1.0 / (1.0 + depth).sqrt();
        assert!(
            (peak - expected).abs() < 1.0e-3,
            "{peak} against {expected}"
        );
        assert!((after - 1.0).abs() < 2.0e-4, "{after}");
    }

    #[test]
    fn trajectory_cfl_uses_the_worst_bulk_coefficient_factors() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = pump(0.36, 0.8, 0.0);
        scene.materials[0].stiffness_law.drive = pump(0.19, 0.7, 0.0);
        let operator = compile(&scene).unwrap();
        let expected = operator.base().maximum_time_step() * (0.64_f64 * 0.81).sqrt();
        assert!((operator.maximum_time_step() - expected).abs() < 1.0e-14);
    }

    #[test]
    fn the_bulk_claim_narrows_as_each_capability_composes() {
        // Loss used to have no state here at all. It now steps as an accounted
        // dissipation lane, so what it loses is the conservative-bulk claim
        // rather than the ability to run.
        let mut lossy_scene = initial();
        set_primary_loss(
            &mut lossy_scene.materials[0],
            lossy_scene.physics,
            ScalarField::constant(0.1),
        );
        let lossy = compile(&lossy_scene).unwrap();
        assert!(lossy.has_loss());
        assert!(!lossy.conservative_bulk_supported());
        assert!(CanonicalTemporalWaveState::zero(&lossy, 0.1 * lossy.maximum_time_step()).is_ok());

        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        // A first-order wall is a local damping term in the kick and composes.
        let first_order =
            assembled(&mesh, &scene, OuterBoundaryCondition::FirstOrderOutgoing).unwrap();
        let damped = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &first_order,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        assert!(!damped.conservative_bulk_supported());
        assert!(
            CanonicalTemporalWaveState::zero(&damped, 0.1 * damped.maximum_time_step()).is_ok()
        );

        // A second-order wall carries pole currents of its own, and now has
        // state for them.
        let second_order =
            assembled(&mesh, &scene, OuterBoundaryCondition::SecondOrderOutgoing).unwrap();
        let open = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &second_order,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        assert!(!open.conservative_bulk_supported());
        assert!(CanonicalTemporalWaveState::zero(&open, 0.1 * open.maximum_time_step()).is_ok());
    }

    /// A drive on the stiffness row scales an anisotropic medium's whole
    /// inverse, so the field read back is the base inverse applied to the
    /// flux, over the drive's factor, its cross term with the rest. The test
    /// once divided a tensor of its own and called nothing of the solver's
    /// (VER-16 of the 2026-10-20 review).
    #[test]
    fn temporal_tensor_scaling_keeps_the_base_anisotropy_shape() {
        let mut scene = initial();
        scene.materials[0].axis_ratio = ScalarField::constant(1.6);
        scene.regions[0].frame.angle_radians = 0.5;
        // At zero frequency and phase the pump stands at 1 + 0.3 everywhere.
        scene.materials[0].stiffness_law.drive = pump(0.3, 0.0, 0.0);
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let samples = operator.base().constitutive_samples();
        assert!(
            samples
                .iter()
                .all(|sample| sample.complementary_inverse.xy.abs()
                    > 0.05 * sample.complementary_inverse.xx.abs()),
            "the medium must be turned off its axes"
        );
        let flux = (0..samples.len())
            .map(|index| Point2::new(0.3 + 0.01 * (index % 7) as f64, -0.2))
            .collect::<Vec<_>>();
        let field = operator
            .complementary_field_at(&flux, 0.37, &runtime)
            .unwrap();
        for (index, (sample, read)) in samples.iter().zip(&field).enumerate() {
            let expected = sample.complementary_inverse.apply(flux[index]) / 1.3;
            assert!(
                (*read - expected).norm() < 1.0e-12 * expected.norm(),
                "sample {index}: {read:?} against {expected:?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Stage 8: field-dependent response
    // -----------------------------------------------------------------------

    fn kerr(chi2: f64) -> FieldLaw {
        FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(chi2),
            amplitude_bound: None,
        }
    }

    fn bounded_kerr(chi2: f64, bound: f64) -> FieldLaw {
        FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(chi2),
            amplitude_bound: Some(ScalarField::constant(bound)),
        }
    }

    fn saturable_law(chi: f64, saturation: f64) -> FieldLaw {
        FieldLaw::Saturable {
            chi: ScalarField::constant(chi),
            saturation: ScalarField::constant(saturation),
        }
    }

    /// Reference fluxes scaled to an amplitude where the laws below move the
    /// maps by tens of percent.
    fn strong_fluxes(
        operator: &CanonicalTemporalWaveOperator,
        amplitude: f64,
    ) -> (Vec<f64>, Vec<Point2>) {
        let (primary, complementary) = reference_fluxes(operator);
        (
            primary.into_iter().map(|flux| amplitude * flux).collect(),
            complementary
                .into_iter()
                .map(|flux| flux * amplitude)
                .collect(),
        )
    }

    fn kerr_scene() -> TopologyScene {
        let mut scene = initial();
        scene.materials[0].mass_law.field = kerr(0.8);
        scene.materials[0].stiffness_law.field = kerr(20.0);
        scene
    }

    fn field_law_refusal(scene: &TopologyScene) -> Option<String> {
        match compile(scene) {
            Err(WaveError::MaterialEvaluation {
                coefficient: "field law",
                reason,
                ..
            }) => Some(reason),
            _ => None,
        }
    }

    #[test]
    fn field_responses_compile_where_executed_and_refuse_their_gates() {
        let operator = compile(&kerr_scene()).unwrap();
        assert!(operator.has_field_laws());
        assert!(!operator.has_temporal_laws());
        // Self-focusing Kerr never tightens the step: its weakest tangent is
        // the linear one, at rest.
        assert_eq!(
            operator.maximum_time_step(),
            operator.base().maximum_time_step()
        );
        let mut scene = initial();
        scene.materials[0].stiffness_law.field = saturable_law(-0.2, 2.0);
        let operator = compile(&scene).unwrap();
        let expected = operator.base().maximum_time_step() * (1.0_f64 + 9.0 * -0.8 / 8.0).sqrt();
        assert!((operator.maximum_time_step() - expected).abs() < 1e-14 * expected);

        let mut scene = initial();
        scene.materials[0].mass_law.field = FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.3),
            chi2: ScalarField::constant(0.8),
            amplitude_bound: None,
        };
        assert!(field_law_refusal(&scene).unwrap().contains("Gate C"));
        scene.materials[0].mass_law.field = bounded_kerr(0.8, 0.5);
        scene.materials[0].mass_law.inverted = true;
        assert!(field_law_refusal(&scene).unwrap().contains("Gate C"));
        scene.materials[0].mass_law.inverted = false;
        scene.materials[0].mass_law.field = kerr(-0.2);
        // Rejected at authoring validation already: an unbounded defocusing
        // Kerr law has no positive tangent.
        assert!(compile(&scene).is_err());

        // Nonlinear anisotropy is Gate C's; a nonlinear mass row on an
        // anisotropic medium is fine, because the primary map is a scalar.
        let mut scene = initial();
        scene.materials[0].axis_ratio = ScalarField::constant(1.6);
        scene.materials[0].mass_law.field = kerr(0.8);
        assert!(compile(&scene).unwrap().has_field_laws());
        scene.materials[0].stiffness_law.field = kerr(0.8);
        assert!(
            field_law_refusal(&scene)
                .unwrap()
                .contains("anisotropic medium")
        );

        // Field-dependent loss stays gated.
        let mut scene = initial();
        scene.materials[0].electric_loss = Some(LossChannel {
            base_rate: ScalarField::constant(0.1),
            law: DampingLaw {
                rate: RateLaw::SaturableAbsorption {
                    saturation: ScalarField::constant(1.0),
                },
                drive: TimeDrive::None,
                gate: None,
            },
        });
        assert!(matches!(
            compile(&scene),
            Err(WaveError::MaterialEvaluation {
                coefficient: "loss law",
                ..
            })
        ));
    }

    #[test]
    fn sites_share_a_law_record_only_where_its_values_agree() {
        // A uniform law is one record per row, however many sites read it.
        let operator = compile(&kerr_scene()).unwrap();
        assert!(operator.primary.len() > 100);
        assert_eq!(operator.primary.records.len(), 1);
        assert_eq!(operator.complementary.records.len(), 1);

        // A spatial one keeps what each site evaluated, and the uniform row
        // beside it still shares.
        let mut scene = kerr_scene();
        scene.materials[0].mass_law.field = FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::formula("0.5 + 0.2 * x").unwrap(),
            amplitude_bound: None,
        };
        let operator = compile(&scene).unwrap();
        assert!(operator.primary.records.len() > 100);
        assert_eq!(operator.complementary.records.len(), 1);
        let material = &scene.materials[0];
        let mut distinct = Vec::new();
        for sample in operator.primary.iter() {
            let expected = material
                .mass_law
                .evaluate_at(sample.coefficient.coordinates, &material.parameters)
                .unwrap();
            assert_eq!(sample.coefficient.law, expected);
            if !distinct.contains(&expected) {
                distinct.push(expected);
            }
        }
        // Consecutive sites that evaluate alike, such as nodes at one `x`,
        // still share.
        assert!(operator.primary.records.len() >= distinct.len());
        assert!(operator.primary.records.len() < operator.primary.len());
    }

    fn walled(
        condition: OuterBoundaryCondition,
        scene: &TopologyScene,
    ) -> CanonicalTemporalWaveOperator {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, condition).unwrap();
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap()
    }

    const WALLS: [OuterBoundaryCondition; 2] = [
        OuterBoundaryCondition::FirstOrderOutgoing,
        OuterBoundaryCondition::SecondOrderOutgoing,
    ];

    /// A source on a wall's trace: the trapezoid wall step's second kick
    /// books the source's work to the field the walls' implicit half leaves,
    /// not the one the plain kick left, so the source lane meets the
    /// trapezoid of `Σ f u` over the run's states at second order, under
    /// either wall, on the fixed path and the driven one, at a linear site and
    /// a nonlinear one. Charged at the plain kick's field it was first order:
    /// 3.6e-3 of the energy off over three seconds at the production step
    /// (PH-05, 2026-10-15).
    #[test]
    fn a_source_on_a_wall_books_its_work_at_second_order() {
        let mut pumped = TopologyScene::default();
        pumped.materials[0].mass_law.drive = pump(0.25, 1.3, 0.2);
        let mut nonlinear = TopologyScene::default();
        nonlinear.materials[0].mass_law.field = kerr(0.8);
        for condition in WALLS {
            for (label, scene) in [
                ("fixed", TopologyScene::default()),
                ("pumped", pumped.clone()),
                ("Kerr", nonlinear.clone()),
            ] {
                let operator = walled(condition, &scene);
                let base = operator.base();
                let mut forcing = CanonicalForcing::none(base);
                let weights = base
                    .node_points()
                    .iter()
                    .zip(base.primary_mass())
                    .map(|(point, mass)| mass * (1.0 + 0.3 * point.x))
                    .collect::<Vec<_>>();
                forcing
                    .push_source(
                        CanonicalSource::direct(
                            base,
                            weights,
                            TimeSignal::harmonic(0.2, 0.9, 1.1, 0.4),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let target = 0.6;
                let mut offs = Vec::new();
                for refinement in [1.0, 0.5, 0.25] {
                    let steps = (target / (0.4 * operator.maximum_time_step() * refinement)).ceil();
                    let time_step = target / steps;
                    let primary = base
                        .node_points()
                        .iter()
                        .zip(base.primary_mass())
                        .map(|(point, mass)| 0.3 * mass * (1.4 * point.x - 0.9 * point.y).sin())
                        .collect::<Vec<_>>();
                    let potential = base
                        .node_points()
                        .iter()
                        .map(|point| 0.2 * (0.8 * point.x + 1.2 * point.y).cos())
                        .collect::<Vec<_>>();
                    let complementary = base.compatible_flux(&potential).unwrap();
                    // Each path's state, stepped, and the source's power on it:
                    // its nodal rate times the field.
                    let power = |time: f64, field: &[f64]| {
                        forcing
                            .integrated_rate(time)
                            .unwrap()
                            .iter()
                            .zip(field)
                            .map(|(rate, field)| rate * field)
                            .sum::<f64>()
                    };
                    let (mut lane, mut oracle) = (0.0, 0.0);
                    if label == "fixed" {
                        let mut state =
                            CanonicalWaveState::new(base, time_step, primary, complementary)
                                .unwrap();
                        let mut before = power(state.time(), &state.primary_field(base).unwrap());
                        for _ in 0..steps as usize {
                            lane += state.step_with_forcing(base, &forcing).unwrap().source_work;
                            let now = power(state.time(), &state.primary_field(base).unwrap());
                            oracle += 0.5 * time_step * (before + now);
                            before = now;
                        }
                    } else {
                        let mut state = CanonicalTemporalWaveState::new(
                            &operator,
                            time_step,
                            primary,
                            complementary,
                        )
                        .unwrap();
                        let field = |state: &CanonicalTemporalWaveState| {
                            operator
                                .primary_field_at(
                                    state.primary_flux(),
                                    state.time(),
                                    state.runtime(),
                                )
                                .unwrap()
                        };
                        let mut before = power(state.time(), &field(&state));
                        for _ in 0..steps as usize {
                            lane += state
                                .step_with_forcing(&operator, &forcing)
                                .unwrap()
                                .source_work;
                            let now = power(state.time(), &field(&state));
                            oracle += 0.5 * time_step * (before + now);
                            before = now;
                        }
                    }
                    offs.push(lane - oracle);
                }
                let order = (offs[1].abs() / offs[2].abs()).log2();
                assert!(
                    order > 1.7,
                    "{condition:?} {label}: the source lane stands {offs:?} off, order {order:.2}"
                );
            }
        }
    }

    #[test]
    fn a_zero_response_on_a_wall_kicks_as_the_linear_wall_does() {
        crate::canonical_wave::under_each_wall_step(|_| {
            // χ = 0 runs the Newton trace solve and the discrete gradient, which
            // must converge onto the linear midpoint kick, pins on the wall
            // included.
            for (condition, pins) in WALLS
                .into_iter()
                .flat_map(|condition| [false, true].map(|pins| (condition, pins)))
            {
                let mut scene = TopologyScene::default();
                let linear = walled(condition, &scene);
                scene.materials[0].mass_law.field = kerr(0.0);
                let nonlinear = walled(condition, &scene);
                assert!(nonlinear.has_field_laws());
                let time_step = 0.4 * linear.maximum_time_step();
                let (primary, complementary) = strong_fluxes(&linear, 6.0);
                let run = |operator: &CanonicalTemporalWaveOperator| {
                    let base = operator.base();
                    let prescribed = base
                        .node_points()
                        .iter()
                        .map(|point| {
                            (pins && point.x < -0.999 && point.y.abs() < 0.1)
                                .then_some(TimeSignal::harmonic(0.4, 0.2, 1.3, 0.2))
                        })
                        .collect();
                    let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
                    let mut state = CanonicalTemporalWaveState::new(
                        operator,
                        time_step,
                        primary.clone(),
                        complementary.clone(),
                    )
                    .unwrap()
                    .pinned(operator, &forcing)
                    .unwrap();
                    let (mut escaped, mut exchange) = (0.0, 0.0);
                    for _ in 0..20 {
                        let accounting = state.step_with_forcing(operator, &forcing).unwrap();
                        escaped += accounting.boundary_loss;
                        exchange += accounting.prescribed_exchange;
                    }
                    (state.primary_flux().to_vec(), escaped, exchange)
                };
                let (expected, expected_loss, expected_exchange) = run(&linear);
                let (actual, actual_loss, actual_exchange) = run(&nonlinear);
                let scale = expected.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
                for (a, b) in expected.iter().zip(&actual) {
                    assert!((a - b).abs() <= 1e-12 * scale, "{condition:?}, pins {pins}");
                }
                assert!(expected_loss > 0.0);
                assert!((expected_loss - actual_loss).abs() <= 1e-11 * expected_loss);
                assert_eq!(expected_exchange != 0.0, pins);
                assert!(
                    (expected_exchange - actual_exchange).abs() <= 1e-11 * expected_loss,
                    "{condition:?}: {expected_exchange} against {actual_exchange}"
                );
            }
        });
    }

    #[test]
    fn a_nonlinear_trace_radiates_passively_and_balances_at_second_order() {
        crate::canonical_wave::under_each_wall_step(|_| {
            for (condition, pumped) in [(WALLS[0], false), (WALLS[1], false), (WALLS[1], true)] {
                let mut scene = TopologyScene::default();
                scene.materials[0].mass_law.field = kerr(0.8);
                scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
                if pumped {
                    // The trace mass then moves under the wall as well.
                    scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
                }
                let operator = walled(condition, &scene);
                let forcing = CanonicalForcing::none(operator.base());
                let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.2, 0.5);
                assert!(total.boundary_loss > 1e-5, "{condition:?}: {total:?}");
            }
        });
    }

    #[test]
    fn a_nonlinear_wall_reflects_as_the_linear_one_at_small_amplitude() {
        crate::canonical_wave::under_each_wall_step(|_| {
            // The wall's departure from its linear control is cubic in the
            // amplitude, like the bulk's: nothing at the wall is first order in
            // the nonlinearity.
            for condition in WALLS {
                let mut scene = TopologyScene::default();
                let linear = walled(condition, &scene);
                scene.materials[0].mass_law.field = kerr(0.8);
                let nonlinear = walled(condition, &scene);
                let time_step = 0.4 * linear.maximum_time_step();
                let departure = |amplitude: f64| {
                    let run = |operator: &CanonicalTemporalWaveOperator| {
                        let (primary, complementary) = strong_fluxes(&linear, amplitude);
                        let mut state = CanonicalTemporalWaveState::new(
                            operator,
                            time_step,
                            primary,
                            complementary,
                        )
                        .unwrap();
                        for _ in 0..40 {
                            state.step(operator).unwrap();
                        }
                        state.primary_flux().to_vec()
                    };
                    let control = run(&linear);
                    let actual = run(&nonlinear);
                    let norm = control
                        .iter()
                        .map(|value| value * value)
                        .sum::<f64>()
                        .sqrt();
                    control
                        .iter()
                        .zip(&actual)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                        / norm
                };
                let ratio = departure(0.5) / departure(0.25);
                assert!((ratio - 4.0).abs() < 0.3, "{condition:?}: ratio {ratio}");
            }
        });
    }

    #[test]
    fn a_strong_kerr_pulse_leaves_through_an_outgoing_wall() {
        crate::canonical_wave::under_each_wall_step(|_| {
            // A pulse strong enough that the trace map departs from linear by
            // over 50% crosses the second-order wall. Nothing may pile up at the
            // wall: most of the energy leaves, and the budget closes.
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_law.field = kerr(0.8);
            let operator = walled(OuterBoundaryCondition::SecondOrderOutgoing, &scene);
            let base = operator.base();
            let primary = base
                .node_points()
                .iter()
                .zip(base.primary_mass())
                .map(|(point, mass)| {
                    let u = 1.2 * (-(point.x * point.x + point.y * point.y) / 0.08).exp();
                    mass * (1.0 + 0.8 * u * u) * u
                })
                .collect::<Vec<_>>();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let time_step = 0.4 * operator.maximum_time_step();
            let mut state =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap();
            let initial = state.energy(&operator).unwrap();
            let mut escaped = 0.0;
            let steps = (3.0 / time_step).ceil() as usize;
            for _ in 0..steps {
                // The split conserves a nearby energy, not this one, so the
                // stored energy is not monotone step by step; the wall's own
                // dissipation is, and the budget below closes.
                let accounting = state.step(&operator).unwrap();
                assert!(accounting.boundary_loss >= 0.0);
                escaped += accounting.boundary_loss;
            }
            let previous = state.energy(&operator).unwrap();
            assert!(
                previous < 0.2 * initial,
                "{} of the energy stayed",
                previous / initial
            );
            assert!((initial - previous - escaped).abs() < 1e-3 * initial);
        });
    }

    /// A snapshot across one step of `operator` from a strong state, and the
    /// mesh it was compiled on, on the second-order wall.
    fn nonlinear_snapshot(
        scene: &TopologyScene,
    ) -> (
        Meshed,
        CanonicalTemporalWaveOperator,
        CanonicalIndicatorSnapshot,
    ) {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(
            &mesh,
            &base_scene,
            OuterBoundaryCondition::SecondOrderOutgoing,
        )
        .unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap();
        let (primary, complementary) = strong_fluxes(&operator, 6.0);
        let time_step = 0.4 * operator.maximum_time_step();
        // Stepped by the half kicks, so the outgoing-history term has a defect
        // to read; see `open_boundary_supplement_matches_the_fixed_one_when_inert`.
        let state = CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
            .unwrap()
            .with_wall_step(CanonicalWallStep::HalfKicks);
        let mut next = state.clone();
        next.step(&operator).unwrap();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: next.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: next.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            auxiliary: next.outgoing_pole_currents().to_vec(),
            previous_auxiliary: state.outgoing_pole_currents().to_vec(),
            integrated_field: vec![],
            previous_integrated_field: vec![],
            time: time_step,
            time_step,
        };
        (mesh, operator, snapshot)
    }

    /// Polls `future` to its end, a unit of its pace at a time: its result,
    /// and the units it took.
    fn in_units<T>(future: impl std::future::Future<Output = T>) -> (T, usize) {
        use std::task::{Context, Poll, Waker};
        let mut future = std::pin::pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        let mut units = 1;
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return (value, units);
            }
            units += 1;
        }
    }

    /// The units of item counts every test of the paced supplement cuts at:
    /// an item, a few, a few hundred and a frame's.
    const CUTS: [usize; 4] = [1, 7, 256, crate::pace::UNIT_ITEMS];

    /// The snapshots the paced supplement's tests read, each one step on
    /// behind a second-order wall: a field-law medium, a driven lossy one and
    /// an oscillator.
    fn paced_cases() -> Vec<(
        &'static str,
        Meshed,
        CanonicalTemporalWaveOperator,
        CanonicalIndicatorSnapshot,
    )> {
        let mut lossy = TopologyScene::default();
        lossy.materials[0].mass_law.drive = pump(0.25, 1.3, 0.2);
        lossy.materials[0].electric_loss = Some(LossChannel {
            base_rate: ScalarField::constant(0.6),
            law: DampingLaw {
                rate: RateLaw::Constant,
                drive: pump(0.5, 0.8, -0.3),
                gate: None,
            },
        });
        let (field_mesh, field_operator, field_snapshot) = nonlinear_snapshot(&kerr_scene());
        let (lossy_mesh, lossy_operator, lossy_snapshot) = nonlinear_snapshot(&lossy);
        let (oscillator_mesh, oscillator_operator, _, oscillator_snapshot) =
            oscillator_snapshot(OuterBoundaryCondition::SecondOrderOutgoing);
        assert!(field_operator.has_field_laws());
        assert!(lossy_operator.has_temporal_laws() && lossy_operator.has_loss);
        assert!(oscillator_operator.has_restoring());
        vec![
            ("field laws", field_mesh, field_operator, field_snapshot),
            (
                "driven and lossy",
                lossy_mesh,
                lossy_operator,
                lossy_snapshot,
            ),
            (
                "oscillator",
                oscillator_mesh,
                oscillator_operator,
                oscillator_snapshot,
            ),
        ]
    }

    /// The maps the supplement and the estimate's field read are the
    /// stepper's own read a contribution, node, sample or mode at a time. Cut
    /// into units of 1, 7 and 256 items and of a frame's, each reads bit for
    /// bit what its one-pass twin does, and cut an item at a time it stops at
    /// every one it passes.
    #[test]
    fn the_paced_maps_read_what_the_steppers_do_however_they_are_cut() {
        for (name, _, operator, snapshot) in paced_cases() {
            let base = operator.base();
            let runtime = operator.initial_runtime();
            let (time, flux, b) = (
                snapshot.time,
                &snapshot.primary_flux,
                &snapshot.complementary_flux,
            );
            let mapped = operator.has_temporal_laws() || operator.has_field_laws();
            let nodes = base.degrees_of_freedom();
            let samples = base.complementary_degrees_of_freedom();
            let contributions = base.primary_contributions().len();
            let field = operator.primary_field_at(flux, time, &runtime).unwrap();
            let integrated = if operator.has_restoring() {
                snapshot.integrated_field.clone()
            } else {
                vec![0.0; nodes]
            };
            let boundary = base.outgoing_boundary().unwrap();
            let trace = boundary
                .trace_nodes()
                .iter()
                .map(|node| flux[*node as usize])
                .collect::<Vec<_>>();
            let memory = &snapshot.auxiliary[base.thin_gap_samples().len()..];
            let mass = operator.primary_mass_at(time, &runtime).unwrap();
            for unit in CUTS {
                let pace = Pace::with_unit(unit);
                let check = |label: &str, (paced, units): (String, usize), once: String, least| {
                    assert_eq!(paced, once, "{name}, {label}, in units of {unit}");
                    if unit == 1 {
                        assert!(
                            units > least,
                            "{name}, {label}: {units} units for {least} items"
                        );
                    }
                };
                let debug = |value: &dyn std::fmt::Debug| format!("{value:?}");
                check(
                    "the primary field",
                    in_units(async {
                        debug(
                            &operator
                                .primary_field_at_paced(flux, time, &runtime, &pace)
                                .await,
                        )
                    }),
                    debug(&operator.primary_field_at(flux, time, &runtime)),
                    if mapped { nodes } else { 0 },
                );
                check(
                    "the primary mass",
                    in_units(async {
                        debug(&operator.primary_mass_at_paced(time, &runtime, &pace).await)
                    }),
                    debug(&operator.primary_mass_at(time, &runtime)),
                    if mapped { contributions } else { 0 },
                );
                check(
                    "the primary terms",
                    in_units(async {
                        debug(&operator.primary_terms_at_paced(time, &runtime, &pace).await)
                    }),
                    debug(
                        &operator
                            .primary_terms_at(time, &runtime)
                            .map(|(terms, _)| terms),
                    ),
                    // Listed in the nodes' order for a field-law medium only.
                    operator.node_contributions.len(),
                );
                // A field-law medium's alone, which the wall's trace weighs by.
                if operator.has_field_laws() {
                    check(
                        "the primary tangents",
                        in_units(async {
                            debug(
                                &operator
                                    .primary_tangent_inverse_at_paced(&field, time, &runtime, &pace)
                                    .await,
                            )
                        }),
                        debug(&operator.primary_tangent_inverse_at(&field, time, &runtime)),
                        nodes,
                    );
                }
                check(
                    "the complementary tangents",
                    in_units(async {
                        debug(
                            &operator
                                .complementary_tangents_at_paced(b, time, &runtime, &pace)
                                .await,
                        )
                    }),
                    debug(&operator.complementary_tangents_at(b, time, &runtime)),
                    samples,
                );
                check(
                    "the complementary field",
                    in_units(async {
                        debug(
                            &operator
                                .complementary_field_at_paced(b, time, &runtime, &pace)
                                .await,
                        )
                    }),
                    debug(&operator.complementary_field_at(b, time, &runtime)),
                    if mapped { samples } else { 0 },
                );
                check(
                    "the force",
                    in_units(async {
                        debug(&operator.force_at_paced(b, time, &runtime, &pace).await)
                    }),
                    debug(&operator.force_at(b, time, &runtime)),
                    if mapped { 2 * samples } else { samples },
                );
                check(
                    "the fixed force",
                    in_units(async { debug(&base.force_paced(b, &pace).await) }),
                    debug(&base.force(b)),
                    samples,
                );
                check(
                    "the loss rates",
                    in_units(async {
                        debug(&operator.loss_rates_at_paced(time, &runtime, &pace).await)
                    }),
                    debug(&operator.loss_rates_at(time, &runtime)),
                    if mapped { contributions + samples } else { 0 },
                );
                check(
                    "the restoring force",
                    in_units(async {
                        debug(&operator.restoring_force_paced(&integrated, &pace).await)
                    }),
                    debug(&operator.restoring_force(&integrated)),
                    if operator.has_restoring() {
                        contributions
                    } else {
                        0
                    },
                );
                check(
                    "the wall's derivative",
                    in_units(async {
                        debug(
                            &boundary
                                .diagnostic_derivative_with_paced(
                                    base, &mass, &trace, memory, &pace,
                                )
                                .await,
                        )
                    }),
                    debug(&boundary.diagnostic_derivative_with(base, &mass, &trace, memory)),
                    boundary.trace_report().modes,
                );
            }
        }
    }

    /// The supplements cut into units of 1, 7 and 256 items and of a
    /// frame's come out bit for bit as they do at once: the driven one on a
    /// field-law, a driven lossy and an oscillator medium behind a
    /// second-order wall, and the fixed one on each one's base. Cut an item
    /// at a time each stops at every element, face, vertex, sample,
    /// contribution, node and mode of every pass, so that no pass runs whole.
    #[test]
    fn the_supplements_come_out_as_at_once_however_they_are_cut() {
        for (name, mesh, operator, snapshot) in paced_cases() {
            let base = operator.base();
            let forcing = CanonicalForcing::none(base);
            let runtime = operator.initial_runtime();
            let field = operator
                .primary_field_at(&snapshot.primary_flux, snapshot.time, &runtime)
                .unwrap();
            let driven = canonical_temporal_indicator_supplement_with_field(
                &mesh, &operator, &forcing, &snapshot, &runtime, 1.0, &field,
            )
            .unwrap();
            let fixed =
                crate::canonical_indicator_supplement(&mesh, base, &forcing, &snapshot).unwrap();
            // What each pass stops at, cut an item at a time.
            let mapped = operator.has_temporal_laws() || operator.has_field_laws();
            let nonlinear = operator.has_field_laws();
            let (elements, vertices) = (mesh.triangles.len(), mesh.vertices.len());
            let faces = mesh
                .triangles
                .iter()
                .flat_map(|triangle| {
                    (0..3).map(move |local| {
                        let (start, end) =
                            (triangle.vertices[local], triangle.vertices[(local + 1) % 3]);
                        (start.min(end), start.max(end))
                    })
                })
                .collect::<BTreeSet<_>>()
                .len();
            let (nodes, samples) = (
                base.degrees_of_freedom(),
                base.complementary_degrees_of_freedom(),
            );
            let contributions = base.primary_contributions().len();
            let modes = base.outgoing_boundary().unwrap().trace_report().modes;
            let when = |condition: bool, count: usize| if condition { count } else { 0 };
            // The recovery's sums and defects; the faces counted, listed and
            // gathered at each vertex, then passed twice; the samples'
            // energy; the node lists, counted and filled; the wall's modes
            // and both endpoints' forces.
            let shared = 2 * elements + 2 * elements + vertices + 2 * faces + samples;
            let walls = 2 * elements + modes;
            let fixed_stops = shared + contributions + walls + 2 * samples;
            let mapped_field = if nonlinear {
                contributions + nodes
            } else {
                when(mapped, contributions)
            };
            let driven_stops = shared
                + walls
                // The previous field, the complementary tangents and fields
                // or the linear inverses, and the mass now.
                + mapped_field
                + if nonlinear { 2 * samples } else { samples }
                + when(mapped, contributions)
                // The terms, every contribution's energy, its restoring
                // energy, and the loss rates at both quarter steps.
                + when(nonlinear, contributions)
                + contributions
                + when(operator.has_restoring(), contributions)
                + when(operator.has_loss && mapped, 2 * (contributions + samples))
                // The wall's midpoint mass, a field-law medium's midpoint
                // terms, field and tangents, and each endpoint's force with
                // its restoring force.
                + when(mapped, contributions)
                + when(nonlinear, contributions + mapped_field + contributions + nodes)
                + 2 * (if mapped { 2 * samples } else { samples }
                    + when(operator.has_restoring(), contributions));
            for unit in CUTS {
                let pace = Pace::with_unit(unit);
                let (stepped, units) = in_units(canonical_temporal_indicator_supplement_paced(
                    &mesh, &operator, &forcing, &snapshot, &runtime, 1.0, &field, &pace,
                ));
                assert_eq!(
                    format!("{:?}", stepped.unwrap()),
                    format!("{driven:?}"),
                    "{name}, driven, in units of {unit}"
                );
                if unit == 1 {
                    assert_eq!(units, driven_stops + 1, "{name}, driven");
                }
                let pace = Pace::with_unit(unit);
                let (stepped, units) = in_units(crate::canonical_indicator_supplement_paced(
                    &mesh, base, &forcing, &snapshot, &pace,
                ));
                assert_eq!(
                    format!("{:?}", stepped.unwrap()),
                    format!("{fixed:?}"),
                    "{name}, fixed, in units of {unit}"
                );
                if unit == 1 {
                    assert_eq!(units, fixed_stops + 1, "{name}, fixed");
                }
            }
        }
    }

    #[test]
    fn a_point_probe_reads_the_nonlinear_field_the_solver_inverts() {
        let scene = kerr_scene();
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let runtime = operator.initial_runtime();
        // A uniform field and a uniform complementary field: the probe must
        // read exactly those, and the energy density of the stored maps.
        let (u, v) = (0.4, Point2::new(0.05, -0.03));
        let primary = operator
            .base()
            .primary_mass()
            .iter()
            .map(|mass| mass * (1.0 + 0.8 * u * u) * u)
            .collect::<Vec<_>>();
        let r = v.norm();
        let complementary = operator
            .base()
            .constitutive_samples()
            .iter()
            .map(|sample| {
                let j = sample.complementary_inverse.xx;
                v * ((1.0 + 20.0 * r * r) / j)
            })
            .collect::<Vec<_>>();
        let point = Point2::new(0.1, 0.2);
        let stencil = QuadraticPointStencil::build_topology(
            &mesh,
            &quadratic,
            &mesh.plan,
            TopologyWaveModel::from_topology_scene(&base_scene),
            point,
        )
        .unwrap();
        let probe = CanonicalTemporalPointStencil::from_quadratic(stencil, &operator).unwrap();
        let sample = probe
            .sample(
                &operator,
                &primary,
                &primary,
                &complementary,
                0.1,
                0.1,
                &runtime,
            )
            .unwrap();
        assert!((sample.primary - u).abs() < 1e-12);
        assert!((sample.complementary - v).norm() < 1e-12);
        assert!(sample.primary_rate.abs() < 1e-10);
        let density = probe.fixed().primary_reference * (0.5 * u * u + 0.75 * 0.8 * u.powi(4))
            + probe.fixed().complementary_reference.xx * (0.5 * r * r + 0.75 * 20.0 * r.powi(4));
        assert!((sample.energy_density - density).abs() < 1e-12 * density);
        assert!(
            probe
                .complementary_field(&complementary, 0.1, &runtime)
                .is_err()
        );
    }

    #[test]
    fn nonlinear_invariant_maintenance_shifts_the_field_and_respects_the_domain() {
        let mut scene = initial();
        scene.materials[0].mass_law.field = bounded_kerr(-0.2, 1.0);
        let operator = compile(&scene).unwrap();
        let base = operator.base();
        let forcing = CanonicalForcing::none(base);
        let field = |u: f64| (1.0 - 0.2 * u * u) * u;
        let uniform = |u: f64| {
            base.primary_mass()
                .iter()
                .map(|mass| mass * field(u))
                .collect::<Vec<_>>()
        };
        let time_step = 0.3 * operator.maximum_time_step();
        let empty = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, uniform(0.5), empty.clone())
                .unwrap();
        let intended = state.primary_flux().iter().sum::<f64>();
        let drift = 1e-12 * intended;
        state.primary_flux[0] -= drift;
        state.primary_flux[1] += 0.5 * drift;
        let repaired = state
            .maintain_component_totals(&operator, &forcing, &[intended])
            .unwrap();
        assert!((repaired - 0.5 * drift).abs() <= 1e-3 * drift);
        assert!((state.primary_flux().iter().sum::<f64>() - intended).abs() <= 1e-15 * intended);
        // A drift beyond roundoff is refused, not projected away.
        state.primary_flux[0] += 1e-6 * intended;
        let perturbed = state.clone();
        assert!(
            state
                .maintain_component_totals(&operator, &forcing, &[intended])
                .is_err()
        );
        assert_eq!(state, perturbed);
        // At the declared bound a correction outward cannot land.
        let at_bound = uniform(1.0);
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, at_bound, empty).unwrap();
        let total = state.primary_flux().iter().sum::<f64>();
        let kept = state.clone();
        assert!(
            state
                .maintain_component_totals(&operator, &forcing, &[total * (1.0 + 1e-11)])
                .is_err()
        );
        assert_eq!(state, kept);
    }

    #[test]
    fn the_nonlinear_estimate_is_the_linear_one_at_zero_response() {
        let linear_scene = TopologyScene::default();
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = kerr(0.0);
        scene.materials[0].stiffness_law.field = saturable_law(0.0, 1.0);
        let (mesh, linear, snapshot) = nonlinear_snapshot(&linear_scene);
        let (_, nonlinear, _) = nonlinear_snapshot(&scene);
        let forcing = CanonicalForcing::none(linear.base());
        let estimate = |operator: &CanonicalTemporalWaveOperator| {
            canonical_temporal_indicator_supplement(
                &mesh,
                operator,
                &forcing,
                &snapshot,
                &operator.initial_runtime(),
                1.0,
            )
            .unwrap()
        };
        let (expected, actual) = (estimate(&linear), estimate(&nonlinear));
        let close = |a: &[f64], b: &[f64]| {
            let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
            a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-9 * scale)
        };
        assert!(close(&expected.element_energy, &actual.element_energy));
        assert!(close(
            &expected.element_complementary_recovery,
            &actual.element_complementary_recovery
        ));
        assert!(close(
            &expected.element_cell_residual,
            &actual.element_cell_residual
        ));
        assert!(close(
            &expected.element_boundary_residual,
            &actual.element_boundary_residual
        ));
        assert!(expected.outgoing_contribution > 0.0);
    }

    #[test]
    fn the_nonlinear_estimate_splits_the_solver_energy_and_departs_from_linear() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = kerr(0.8);
        scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
        let (mesh, operator, snapshot) = nonlinear_snapshot(&scene);
        let forcing = CanonicalForcing::none(operator.base());
        let runtime = operator.initial_runtime();
        let estimate = canonical_temporal_indicator_supplement(
            &mesh, &operator, &forcing, &snapshot, &runtime, 1.0,
        )
        .unwrap();
        // The element energies are the solver's own nonlinear store, split.
        let stored = operator
            .energy_at(
                &snapshot.primary_flux,
                &snapshot.complementary_flux,
                snapshot.time,
                &runtime,
            )
            .unwrap();
        // With the second-order wall's pole store, shared along the wall as
        // the fixed estimate shares it (MESH-15 of the 2026-10-20 review); the
        // scene has no thin gap, so every auxiliary is the wall's.
        let poles = snapshot
            .auxiliary
            .iter()
            .map(|value| 0.5 * value * value)
            .sum::<f64>();
        assert!(poles > 0.0);
        let split = estimate.element_energy.iter().sum::<f64>();
        assert!(
            (split - stored - poles).abs() <= 1e-12 * (stored + poles),
            "{split} against {stored} and {poles}"
        );
        // Read with the linear maps, the same state is mis-weighed.
        let (_, linear, _) = nonlinear_snapshot(&TopologyScene::default());
        let linear_estimate = canonical_temporal_indicator_supplement(
            &mesh,
            &linear,
            &forcing,
            &snapshot,
            &linear.initial_runtime(),
            1.0,
        )
        .unwrap();
        let linear_split = linear_estimate.element_energy.iter().sum::<f64>();
        assert!((linear_split - stored).abs() > 0.05 * stored);
        assert!(estimate.drift_contribution.is_finite() && estimate.drift_contribution > 0.0);
        assert!(estimate.outgoing_contribution.is_finite() && estimate.outgoing_contribution > 0.0);
    }

    /// The filtered state and the energy it removed, from `primary, complementary`.
    fn filtered(
        operator: &CanonicalTemporalWaveOperator,
        primary: &[f64],
        complementary: &[Point2],
        strength: f64,
    ) -> (CanonicalTemporalWaveState, f64) {
        let mut state = CanonicalTemporalWaveState::new(
            operator,
            0.4 * operator.maximum_time_step(),
            primary.to_vec(),
            complementary.to_vec(),
        )
        .unwrap();
        let removed = state.apply_grid_filter(operator, strength).unwrap();
        (state, removed)
    }

    #[test]
    fn the_tangent_filter_is_the_linear_filter_at_zero_response() {
        let mut scene = initial();
        scene.materials[0].mass_law.field = kerr(0.0);
        scene.materials[0].stiffness_law.field = saturable_law(0.0, 1.0);
        let nonlinear = compile(&scene).unwrap();
        let linear = compile(&initial()).unwrap();
        let (primary, complementary) = strong_fluxes(&linear, 6.0);
        let (expected, expected_removed) = filtered(&linear, &primary, &complementary, 0.8);
        let (actual, actual_removed) = filtered(&nonlinear, &primary, &complementary, 0.8);
        assert!(expected_removed > 0.0);
        assert!((expected_removed - actual_removed).abs() <= 1e-10 * expected_removed);
        let scale = primary.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for (a, b) in expected.primary_flux().iter().zip(actual.primary_flux()) {
            assert!((a - b).abs() <= 1e-12 * scale);
        }
        for (a, b) in expected
            .complementary_flux()
            .iter()
            .zip(actual.complementary_flux())
        {
            assert!((*a - *b).norm() <= 1e-12);
        }
    }

    #[test]
    fn the_tangent_filter_keeps_its_invariants_and_never_adds_energy() {
        let operator = compile(&kerr_scene()).unwrap();
        let base = operator.base();
        // A constant field is untouched, whatever the map: K_t U = 0.
        let held = base
            .primary_mass()
            .iter()
            .map(|mass| mass * (1.0 + 0.8 * 0.09) * 0.3)
            .collect::<Vec<_>>();
        let empty = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let (state, removed) = filtered(&operator, &held, &empty, 1.0);
        assert_eq!(removed, 0.0);
        assert_eq!(state.primary_flux(), held);

        // A strong state keeps its total and its compatibility.
        let (primary, _) = strong_fluxes(&operator, 6.0);
        let potential = (0..base.degrees_of_freedom())
            .map(|index| 0.2 * (index as f64 * 1.713).sin())
            .collect::<Vec<_>>();
        let compatible = base.compatible_flux(&potential).unwrap();
        let (state, removed) = filtered(&operator, &primary, &compatible, 1.0);
        assert!(removed > 0.0);
        let total = |values: &[f64]| values.iter().sum::<f64>();
        let magnitude = primary.iter().map(|value| value.abs()).sum::<f64>();
        assert!((total(state.primary_flux()) - total(&primary)).abs() <= 1e-13 * magnitude);
        let stationary = base
            .stationary_complementary_component(state.complementary_flux())
            .unwrap();
        let norm = |values: &[Point2]| values.iter().map(|v| v.norm().powi(2)).sum::<f64>().sqrt();
        assert!(norm(&stationary) <= 1e-10 * norm(state.complementary_flux()));

        // Interleaved with steps at the strength the bound admits, every
        // filter removes.
        let mut state = CanonicalTemporalWaveState::new(
            &operator,
            0.4 * operator.maximum_time_step(),
            primary,
            compatible,
        )
        .unwrap();
        for _ in 0..20 {
            state.step(&operator).unwrap();
            let removed = state
                .apply_grid_filter(&operator, crate::GRID_SCALE_FILTER_LIMIT)
                .unwrap();
            assert!(removed >= 0.0);
        }
    }

    /// A scene the filter's bound is hard on: a slow disk, whose rows sit far
    /// under the medium's around it, beside a hole the mesh grades down to.
    fn contrasted_scene() -> TopologyScene {
        let mut scene = initial();
        let mut slow = scene.materials[0].clone();
        slow.id = MaterialId(2);
        slow.name = "Slow".into();
        slow.stiffness = ScalarField::constant(0.05);
        scene.materials.push(slow);
        scene.regions.push(Region {
            id: RegionId(2),
            material: MaterialId(2),
            frame: MaterialFrame::world(),
        });
        add_inclusion(
            &mut scene,
            CurveId(2),
            Point2::new(0.5, 0.4),
            0.3,
            RegionId(2),
        );
        scene
    }

    /// The largest eigenvalue of one half of the filter's operator at `time`,
    /// by power iteration through the filter itself: a state holding only
    /// that half, filtered at strength one, loses `P x`. The energy is the
    /// norm `P` is symmetric in, so `⟨x, P x⟩` comes by polarization.
    fn filter_half_eigenvalue(
        operator: &CanonicalTemporalWaveOperator,
        time: f64,
        primary_half: bool,
    ) -> f64 {
        let base = operator.base();
        let dt = 0.4 * operator.maximum_time_step();
        let state_of = |x: &[f64]| {
            let (primary, complementary) = if primary_half {
                (
                    x.to_vec(),
                    vec![Point2::default(); base.complementary_degrees_of_freedom()],
                )
            } else {
                (
                    vec![0.0; base.degrees_of_freedom()],
                    x.chunks(2)
                        .map(|pair| Point2::new(pair[0], pair[1]))
                        .collect(),
                )
            };
            CanonicalTemporalWaveState::new_at(operator, dt, primary, complementary, time).unwrap()
        };
        let flatten = |state: &CanonicalTemporalWaveState| {
            if primary_half {
                state.primary_flux().to_vec()
            } else {
                state
                    .complementary_flux()
                    .iter()
                    .flat_map(|value| [value.x, value.y])
                    .collect()
            }
        };
        let length = if primary_half {
            base.degrees_of_freedom()
        } else {
            2 * base.complementary_degrees_of_freedom()
        };
        let mut x = (0..length)
            .map(|index| (index as f64 * 2.371).sin() + 0.3 * (index as f64 * 0.137).cos())
            .collect::<Vec<_>>();
        let mut eigenvalue = 0.0;
        for _ in 0..400 {
            let energy = state_of(&x).energy(operator).unwrap();
            let mut filtered = state_of(&x);
            let removed = filtered.apply_grid_filter(operator, 1.0).unwrap();
            let image = x
                .iter()
                .zip(flatten(&filtered))
                .map(|(before, after)| before - after)
                .collect::<Vec<_>>();
            let image_energy = state_of(&image).energy(operator).unwrap();
            eigenvalue = (removed + image_energy) / (2.0 * energy);
            let norm = image_energy.sqrt();
            x = image.into_iter().map(|value| value / norm).collect();
        }
        eigenvalue
    }

    /// The Schur bound behind `grid_filter_reach`, measured. On a slow disk
    /// beside a hole the mesh grades to, at rest and pumped, the largest
    /// eigenvalue of each half of the filter is at most one at every instant,
    /// so a strength of two still takes energy and never adds it. At rest it
    /// is 0.42, the stiffest rows' own share of their ceiling, which the
    /// global bound gave as well; pumped it is 0.13-0.37 over the cycle,
    /// where the global bound, spent on the trajectory's worst phase
    /// everywhere at once, held it to 0.02-0.06.
    #[test]
    fn each_half_of_the_filter_stays_within_its_reach() {
        let resting = compile(&contrasted_scene()).unwrap();
        let mut scene = contrasted_scene();
        scene.materials[1].stiffness_law.drive = pump(0.6, 1.3, 0.0);
        scene.materials[0].mass_law.drive = pump(0.3, 0.7, 0.5);
        let pumped = compile(&scene).unwrap();
        assert!(pumped.has_temporal_laws());
        for (label, operator, times) in [
            ("resting", &resting, vec![0.0]),
            ("pumped", &pumped, vec![0.0, 0.21, 0.47, 0.9]),
        ] {
            for time in times {
                for primary_half in [true, false] {
                    let eigenvalue = filter_half_eigenvalue(operator, time, primary_half);
                    assert!(
                        (0.05..=1.0).contains(&eigenvalue),
                        "{label} at {time}, primary half {primary_half}: {eigenvalue}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_tangent_filter_departs_from_the_linear_one_at_the_square_of_the_amplitude() {
        let nonlinear = compile(&kerr_scene()).unwrap();
        // Held to the nonlinear generation's bound, which covers every
        // amplitude its stiffness law admits and so is not the linear one's:
        // what departs is then the tangent maps alone.
        let linear = compile(&initial())
            .unwrap()
            .with_grid_filter_reach(nonlinear.grid_filter_reach().to_vec());
        let departure = |amplitude: f64| {
            let (primary, complementary) = strong_fluxes(&linear, amplitude);
            let (expected, _) = filtered(&linear, &primary, &complementary, 1.0);
            let (actual, _) = filtered(&nonlinear, &primary, &complementary, 1.0);
            // Compare the corrections, not the states: the correction is what
            // the filter adds, and it is small next to the state.
            let correction = |state: &CanonicalTemporalWaveState| {
                state
                    .primary_flux()
                    .iter()
                    .zip(&primary)
                    .map(|(after, before)| after - before)
                    .collect::<Vec<_>>()
            };
            let (a, b) = (correction(&expected), correction(&actual));
            let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            a.iter()
                .zip(&b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt()
                / norm
        };
        let ratio = departure(0.5) / departure(0.25);
        assert!((ratio - 4.0).abs() < 0.3, "ratio {ratio}");
    }

    #[test]
    fn a_zero_response_steps_as_the_linear_medium_does() {
        // χ = 0 takes every nonlinear code path (inverse, discrete energy,
        // forward map) and must reproduce the linear division.
        let mut scene = initial();
        scene.materials[0].mass_law.field = kerr(0.0);
        scene.materials[0].stiffness_law.field = saturable_law(0.0, 1.0);
        let nonlinear = compile(&scene).unwrap();
        assert!(nonlinear.has_field_laws());
        let linear = compile(&initial()).unwrap();
        let time_step = 0.4 * linear.maximum_time_step();
        let (primary, complementary) = strong_fluxes(&linear, 6.0);
        // The stiffness-side law puts the nonlinear generation's fourth-order
        // correction in the kicks, so the linear one is held to the same form.
        for form in [None, Some(FourthOrderForm::Kick)] {
            let start = |operator: &CanonicalTemporalWaveOperator| {
                let state = CanonicalTemporalWaveState::new(
                    operator,
                    time_step,
                    primary.clone(),
                    complementary.clone(),
                )
                .unwrap();
                match form {
                    None => state.with_integrator(CanonicalIntegrator::Leapfrog),
                    Some(form) => state.with_fourth_order_form(form),
                }
            };
            assert_eq!(nonlinear.fourth_order_form(), FourthOrderForm::Kick);
            let mut left = start(&linear);
            let mut right = start(&nonlinear);
            for _ in 0..20 {
                left.step(&linear).unwrap();
                right.step(&nonlinear).unwrap();
            }
            let scale = left
                .primary_flux()
                .iter()
                .fold(0.0_f64, |a, b| a.max(b.abs()));
            for (a, b) in left.primary_flux().iter().zip(right.primary_flux()) {
                assert!((a - b).abs() <= 1e-13 * scale, "{form:?}");
            }
            let energy = left.energy(&linear).unwrap();
            assert!(
                (energy - right.energy(&nonlinear).unwrap()).abs() <= 1e-13 * energy,
                "{form:?}"
            );
        }
    }

    #[test]
    fn the_stored_energy_is_the_potential_of_both_observables() {
        // The Hamiltonian pairing the split relies on: ∂H/∂Q = U and
        // ∂H/∂b = W·v, with the nonlinear maps.
        let operator = compile(&kerr_scene()).unwrap();
        let runtime = operator.initial_runtime();
        let (primary, complementary) = strong_fluxes(&operator, 6.0);
        let field = operator.primary_field_at(&primary, 0.0, &runtime).unwrap();
        let vector = operator
            .complementary_field_at(&complementary, 0.0, &runtime)
            .unwrap();
        let energy = |p: &[f64], c: &[Point2]| operator.energy_at(p, c, 0.0, &runtime).unwrap();
        // The step is set by the field's scale, not the node's value: a
        // millionth of a small node's own flux left the slope to the
        // energy's rounding, 7e-6 of it on the topology mesh's last node.
        let scale = primary
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        for node in [0, 3, primary.len() / 2, primary.len() - 1] {
            let h = 1e-6 * scale;
            let mut plus = primary.clone();
            let mut minus = primary.clone();
            plus[node] += h;
            minus[node] -= h;
            let slope =
                (energy(&plus, &complementary) - energy(&minus, &complementary)) / (2.0 * h);
            assert!((slope - field[node]).abs() <= 1e-6 * field[node].abs().max(1e-3));
        }
        for sample in [0, 7, complementary.len() - 1] {
            let weight = operator.base().constitutive_samples()[sample].integration_weight;
            let h = 1e-4;
            let mut plus = complementary.clone();
            let mut minus = complementary.clone();
            plus[sample].x += h;
            minus[sample].x -= h;
            let slope = (energy(&primary, &plus) - energy(&primary, &minus)) / (2.0 * h);
            assert!(
                (slope - weight * vector[sample].x).abs()
                    <= 1e-6 * weight * vector[sample].norm() + 1e-12
            );
        }
        // And the maps really are nonlinear at this amplitude.
        let linear = operator.base().primary_field(&primary).unwrap();
        let departure = field
            .iter()
            .zip(&linear)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-12))
            .fold(0.0_f64, f64::max);
        assert!(departure > 0.1, "{departure}");
    }

    #[test]
    fn a_kerr_bulk_conserves_its_energy_to_second_order() {
        let operator = compile(&kerr_scene()).unwrap();
        let (primary, complementary) = strong_fluxes(&operator, 6.0);
        let deviation = |fraction: f64, steps: usize| {
            let time_step = fraction * operator.maximum_time_step();
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            let initial = state.energy(&operator).unwrap();
            let mut worst = 0.0_f64;
            for _ in 0..steps {
                let accounting = state.step(&operator).unwrap();
                assert_eq!(accounting.temporal_work, 0.0);
                worst = worst.max((state.energy(&operator).unwrap() - initial).abs() / initial);
            }
            worst
        };
        let coarse = deviation(0.5, 200);
        let fine = deviation(0.25, 400);
        // The fourth-order step's energy breathes about the store it
        // conserves at second order, 3.75e-4 here and a quarter of that at
        // half the step. The legacy scene's mesh, whose smallest element held
        // the step to two thirds of this one's, breathed 2.3e-4 (the
        // leapfrog 1.9e-4).
        assert!(coarse < 4.0e-4, "{coarse:e}");
        assert!(fine < 0.35 * coarse, "coarse {coarse:e}, fine {fine:e}");
    }

    #[test]
    fn a_driven_kerr_bulk_is_reversible_and_balances_its_temporal_work() {
        let mut scene = kerr_scene();
        scene.materials[0].mass_law.drive = pump(0.24, 0.8, 0.31);
        scene.materials[0].stiffness_law.drive = pump(0.17, 0.6, -0.23);
        let operator = compile(&scene).unwrap();
        assert!(operator.has_field_laws() && operator.has_temporal_laws());
        let (primary, complementary) = strong_fluxes(&operator, 6.0);

        let time_step = 0.35 * operator.maximum_time_step();
        let mut state = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            primary.clone(),
            complementary.clone(),
        )
        .unwrap();
        state.step_by(&operator, time_step).unwrap();
        state.step_by(&operator, -time_step).unwrap();
        let scale = primary.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for (actual, expected) in state.primary_flux().iter().zip(&primary) {
            assert!((actual - expected).abs() < 1e-13 * scale);
        }

        // The explicit rate at fixed state is the time derivative of H.
        let runtime = operator.initial_runtime();
        let (_, rate) = operator
            .energy_and_rate_at(&primary, &complementary, 0.37, &runtime)
            .unwrap();
        let epsilon = 1e-6;
        let numerical = (operator
            .energy_at(&primary, &complementary, 0.37 + epsilon, &runtime)
            .unwrap()
            - operator
                .energy_at(&primary, &complementary, 0.37 - epsilon, &runtime)
                .unwrap())
            / (2.0 * epsilon);
        assert!(
            (rate - numerical).abs() < 2e-8 * rate.abs().max(1e-6),
            "{rate} {numerical}"
        );

        let residual = |fraction: f64, steps: usize| {
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                fraction * operator.maximum_time_step(),
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            (0..steps)
                .map(|_| state.step(&operator).unwrap().splitting_residual)
                .sum::<f64>()
                .abs()
        };
        let coarse = residual(0.6, 16);
        let fine = residual(0.3, 32);
        assert!(coarse > 1e-12);
        assert!(fine < 0.35 * coarse, "coarse {coarse:e}, fine {fine:e}");
    }

    #[test]
    fn a_junction_node_holds_the_sum_of_its_materials_maps() {
        let mut scene = TopologyScene::default();
        let mut second = scene.materials[0].clone();
        second.id = MaterialId(2);
        second.name = "Second".into();
        second.mass_density = ScalarField::constant(2.5);
        scene.materials[0].mass_law.field = kerr(0.8);
        second.mass_law.field = saturable_law(1.5, 0.3);
        scene.materials.push(second);
        scene.regions.push(Region {
            id: RegionId(2),
            material: MaterialId(2),
            frame: MaterialFrame::world(),
        });
        add_inclusion(
            &mut scene,
            CurveId(1),
            Point2::new(0.5, 0.5),
            0.2,
            RegionId(2),
        );
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let (primary, complementary) = strong_fluxes(&operator, 6.0);
        let field = operator.primary_field_at(&primary, 0.0, &runtime).unwrap();
        let mut assembled = vec![0.0; primary.len()];
        let mut owners = vec![BTreeSet::new(); primary.len()];
        for (contribution, sample) in operator
            .base()
            .primary_contributions()
            .iter()
            .zip(operator.primary.iter())
        {
            let node = contribution.node as usize;
            let u = field[node];
            assembled[node] += contribution.geometric_weight
                * contribution.reference_coefficient
                * sample.coefficient.law.field.multiplier(u.abs())
                * u;
            owners[node].insert(sample.coefficient.material);
        }
        let mut shared = 0;
        for node in 0..primary.len() {
            shared += usize::from(owners[node].len() == 2);
            assert!(
                (assembled[node] - primary[node]).abs() <= 1e-14 * primary[node].abs().max(1e-12)
            );
        }
        assert!(shared >= 3);
        let time_step = 0.4 * operator.maximum_time_step();
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary).unwrap();
        let initial = state.energy(&operator).unwrap();
        for _ in 0..50 {
            state.step(&operator).unwrap();
        }
        assert!((state.energy(&operator).unwrap() - initial).abs() < 1e-3 * initial);
    }

    #[test]
    fn tm_and_te_exchange_electric_and_magnetic_laws() {
        // Duality: an electric law in TM and the same magnetic law in TE put
        // the identical map on the primary row, so the two evolve alike; the
        // same law on the same slot does not.
        let skin = |polarization| {
            let mut scene = initial();
            scene.physics = PhysicsModel::Electromagnetic { polarization };
            scene
        };
        let mut tm = skin(ElectromagneticPolarization::Tm);
        tm.materials[0].mass_law.field = kerr(0.8);
        let mut te = skin(ElectromagneticPolarization::Te);
        te.materials[0].stiffness_law.field = kerr(0.8);
        let tm = compile(&tm).unwrap();
        let te_operator = compile(&te).unwrap();
        assert_eq!(tm.base().primary_mass(), te_operator.base().primary_mass());
        // TE runs the curl with the opposite orientation, so the dual state
        // carries the opposite complementary flux: `(Q, b) ↦ (Q, −b)` maps
        // one evolution onto the other because every executed map is odd.
        assert_eq!(tm.base().orientation(), -te_operator.base().orientation());
        let run = |operator: &CanonicalTemporalWaveOperator| {
            let (primary, complementary) = strong_fluxes(operator, 6.0);
            let orientation = operator.base().orientation();
            let complementary = complementary
                .into_iter()
                .map(|flux| flux * orientation)
                .collect();
            let mut state = CanonicalTemporalWaveState::new(
                operator,
                0.4 * operator.maximum_time_step(),
                primary,
                complementary,
            )
            .unwrap();
            for _ in 0..30 {
                state.step(operator).unwrap();
            }
            state.primary_flux().to_vec()
        };
        let reference = run(&tm);
        let dual = run(&te_operator);
        let scale = reference.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for (a, b) in reference.iter().zip(&dual) {
            assert!((a - b).abs() <= 1e-12 * scale);
        }
        te.materials[0].stiffness_law.field = FieldLaw::Linear;
        te.materials[0].mass_law.field = kerr(0.8);
        let swapped = run(&compile(&te).unwrap());
        let difference = reference
            .iter()
            .zip(&swapped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(difference > 1e-4 * scale);
    }

    #[test]
    fn a_flux_past_a_declared_bound_is_refused_and_leaves_the_state_intact() {
        let mut scene = initial();
        scene.materials[0].mass_law.field = bounded_kerr(-0.2, 1.0);
        let operator = compile(&scene).unwrap();
        let mass = operator.base().primary_mass().to_vec();
        let time_step = 0.4 * operator.maximum_time_step();
        // P(1) = m·0.8: a field of 0.9 is inside, a flux of 0.9·m is not.
        let mut outside = vec![0.0; mass.len()];
        outside[4] = 0.9 * mass[4];
        let empty = vec![Point2::default(); operator.base().complementary_degrees_of_freedom()];
        assert!(matches!(
            CanonicalTemporalWaveState::new(&operator, time_step, outside, empty.clone()),
            Err(WaveError::MaterialEvaluation {
                coefficient: "field response",
                ..
            })
        ));
        // Q = P(0.3) = m·(1 − 0.2·0.09)·0.3 everywhere.
        let inside = mass
            .iter()
            .map(|m| m * (1.0 - 0.2 * 0.09) * 0.3)
            .collect::<Vec<_>>();
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, inside, empty).unwrap();
        let forcing = CanonicalForcing::none(operator.base());
        let before = state.clone();
        let mut pulse = vec![0.0; mass.len()];
        pulse[4] = 0.8;
        assert!(
            state
                .apply_primary_pulse(&operator, &forcing, &pulse)
                .is_err()
        );
        assert_eq!(state, before);
        // A pulse the domain holds lands through the map: the field moves by
        // exactly the increment.
        pulse[4] = 0.5;
        state
            .apply_primary_pulse(&operator, &forcing, &pulse)
            .unwrap();
        let runtime = operator.initial_runtime();
        let field = operator
            .primary_field_at(state.primary_flux(), 0.0, &runtime)
            .unwrap();
        assert!((field[4] - 0.8).abs() < 1e-14, "{}", field[4]);
        assert!((field[5] - 0.3).abs() < 1e-14);
    }

    #[test]
    fn kerr_departs_from_its_linear_control_at_the_square_of_the_amplitude() {
        // The leading nonlinear effect of a cubic law on a fixed-time
        // trajectory is third order in the amplitude, so its departure from
        // the linear control, relative to the trajectory, grows as A².
        let nonlinear = compile(&kerr_scene()).unwrap();
        let linear = compile(&initial()).unwrap();
        let time_step = 0.4 * linear.maximum_time_step();
        let departure = |amplitude: f64| {
            let run = |operator: &CanonicalTemporalWaveOperator| {
                let (primary, complementary) = strong_fluxes(&linear, amplitude);
                let mut state =
                    CanonicalTemporalWaveState::new(operator, time_step, primary, complementary)
                        .unwrap();
                for _ in 0..60 {
                    state.step(operator).unwrap();
                }
                state.primary_flux().to_vec()
            };
            let control = run(&linear);
            let actual = run(&nonlinear);
            let norm = control
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            control
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                / norm
        };
        let small = departure(0.25);
        let double = departure(0.5);
        let ratio = double / small;
        assert!((ratio - 4.0).abs() < 0.2, "ratio {ratio}");
    }

    #[test]
    fn a_saturated_medium_behaves_as_its_limiting_linear_one() {
        // Far above saturation `ḡ → 1 + χσ²`, so a very strong field runs as
        // a linear medium with that coefficient: the response stays bounded.
        let (chi, saturation) = (0.6, 0.002);
        let mut scene = initial();
        scene.materials[0].mass_law.field =
            saturable_law(chi / (saturation * saturation), saturation);
        let saturated = compile(&scene).unwrap();
        let mut limit = initial();
        limit.materials[0].mass_density = ScalarField::constant(
            limit.materials[0].mass_density.constant_value().unwrap() * (1.0 + chi),
        );
        let limit = compile(&limit).unwrap();
        let time_step = 0.4 * saturated.maximum_time_step().min(limit.maximum_time_step());
        let (primary, complementary) = strong_fluxes(&limit, 30.0);
        let run = |operator: &CanonicalTemporalWaveOperator| {
            let mut state = CanonicalTemporalWaveState::new(
                operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap();
            for _ in 0..60 {
                state.step(operator).unwrap();
            }
            state.primary_flux().to_vec()
        };
        let expected = run(&limit);
        let actual = run(&saturated);
        let norm = expected
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let difference = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(difference < 2e-3 * norm, "{}", difference / norm);
    }

    /// Steps `operator` to `target` at three refinements from a strong field
    /// and asserts that what the lanes leave unaccounted converges at second
    /// order: the composition's own splitting error and nothing else. Returns
    /// the finest run's `(lane total, unaccounted)` for the caller's checks.
    fn nonlinear_balance_is_second_order(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        target: f64,
        amplitude: f64,
    ) -> (CanonicalTemporalStepAccounting, f64) {
        // The fourth-order step keeps the same ledger: its lanes account for
        // the same exchanges, and what they leave is still the splitting.
        balance_is_second_order_with(
            operator,
            forcing,
            target,
            amplitude,
            CanonicalIntegrator::FourthOrder,
        );
        balance_is_second_order_with(
            operator,
            forcing,
            target,
            amplitude,
            CanonicalIntegrator::Leapfrog,
        )
    }

    fn balance_is_second_order_with(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        target: f64,
        amplitude: f64,
        integrator: CanonicalIntegrator,
    ) -> (CanonicalTemporalStepAccounting, f64) {
        let base = operator.base();
        let ceiling = 0.4 * operator.maximum_time_step();
        let mut previous: Option<(f64, f64)> = None;
        let mut finest = (CanonicalTemporalStepAccounting::default(), 0.0);
        for (index, refinement) in [1.0, 0.5, 0.25].into_iter().enumerate() {
            let steps = (target / (ceiling * refinement)).ceil() as u64;
            let time_step = target / steps as f64;
            let mass = base.primary_mass();
            let primary = base
                .node_points()
                .iter()
                .zip(mass)
                .map(|(point, mass)| amplitude * mass * (1.4 * point.x - 0.9 * point.y).sin())
                .collect::<Vec<_>>();
            let potential = base
                .node_points()
                .iter()
                .map(|point| 0.6 * amplitude * (0.8 * point.x + 1.2 * point.y).cos())
                .collect::<Vec<_>>();
            let complementary = base.compatible_flux(&potential).unwrap();
            let mut state =
                CanonicalTemporalWaveState::new(operator, time_step, primary, complementary)
                    .unwrap()
                    .pinned(operator, forcing)
                    .unwrap()
                    .with_integrator(integrator);
            if operator.has_restoring() {
                // Far enough from zero that sine-Gordon is not its tangent.
                let integrated = base
                    .node_points()
                    .iter()
                    .map(|point| 1.2 * (0.7 * point.x + 0.5 * point.y).cos())
                    .collect();
                state = state.with_integrated_field(operator, integrated).unwrap();
            }
            let before = state.energy(operator).unwrap();
            let mut total = CanonicalTemporalStepAccounting::default();
            for _ in 0..steps {
                let step = state.step_with_forcing(operator, forcing).unwrap();
                assert!(step.primary_loss >= 0.0 && step.complementary_loss >= 0.0);
                assert!(step.boundary_loss >= 0.0);
                total.temporal_work += step.temporal_work;
                total.source_work += step.source_work;
                total.prescribed_exchange += step.prescribed_exchange;
                total.primary_loss += step.primary_loss;
                total.complementary_loss += step.complementary_loss;
                total.boundary_loss += step.boundary_loss;
                total.active_gain += step.active_gain;
            }
            let after = state.energy(operator).unwrap();
            let unaccounted = after
                - before
                - total.temporal_work
                - total.source_work
                - total.prescribed_exchange
                - total.active_gain
                + total.primary_loss
                + total.complementary_loss
                + total.boundary_loss;
            if let Some((coarse_step, coarse)) = previous {
                let order =
                    (coarse.abs() / unaccounted.abs()).log2() / (coarse_step / time_step).log2();
                // The coarsest pair may stand before the asymptote where the
                // leading term nearly cancels: a pinned trace beside van der
                // Pol, under the trapezoid wall step and the leapfrog, leaves
                // 1.4e-6 there, a hundredth of its neighbours', and reads 1.70,
                // 1.92 and 1.98 over four refinements. The finest pair is held
                // to 1.7.
                let floor = if index == 1 { 1.6 } else { 1.7 };
                assert!(
                    order > floor,
                    "{integrator:?}: measured order {order:.2} between dt {coarse_step:.3e} and {time_step:.3e}"
                );
            }
            previous = Some((time_step, unaccounted));
            finest = (total, unaccounted);
        }
        finest
    }

    fn nonlinear_default_scene() -> TopologyScene {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = kerr(0.8);
        scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
        scene
    }

    #[test]
    fn nonlinear_media_compose_sources_and_prescribed_data() {
        let mut scene = nonlinear_default_scene();
        scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
        let operator = compile(&scene).unwrap();
        let base = operator.base();
        let mut prescribed = vec![None; base.degrees_of_freedom()];
        for (node, point) in base.node_points().iter().enumerate() {
            if point.x < -0.999 {
                prescribed[node] = Some(TimeSignal::harmonic(0.3, 0.2, 1.3, 0.2));
            }
        }
        assert!(prescribed.iter().any(Option::is_some));
        let mut forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        forcing
            .push_source(
                CanonicalSource::direct(
                    base,
                    base.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.0, 0.9, 1.7, 0.4),
                )
                .unwrap(),
            )
            .unwrap();
        let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.3, 0.5);
        assert!(total.source_work.abs() > 1e-4, "{total:?}");
        assert!(total.prescribed_exchange.abs() > 1e-4, "{total:?}");
    }

    #[test]
    fn a_pinned_nonlinear_node_holds_its_field_not_its_linear_flux() {
        let operator = compile(&nonlinear_default_scene()).unwrap();
        let base = operator.base();
        let held = 0.7;
        let prescribed = vec![
            Some(TimeSignal::Harmonic {
                offset: held,
                amplitude: 0.0,
                frequency_hz: 0.0,
                phase_radians: 0.0,
            });
            base.degrees_of_freedom()
        ];
        let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        let mut state =
            CanonicalTemporalWaveState::zero(&operator, 0.3 * operator.maximum_time_step())
                .unwrap()
                .pinned(&operator, &forcing)
                .unwrap();
        for _ in 0..5 {
            let step = state.step_with_forcing(&operator, &forcing).unwrap();
            // A held field in a fixed medium exchanges nothing.
            assert!(step.prescribed_exchange.abs() < 1e-13);
        }
        let runtime = operator.initial_runtime();
        let field = operator
            .primary_field_at(state.primary_flux(), state.time(), &runtime)
            .unwrap();
        for (field, (flux, mass)) in field
            .iter()
            .zip(state.primary_flux().iter().zip(base.primary_mass()))
        {
            assert!((field - held).abs() < 1e-13);
            assert!((flux - mass * (1.0 + 0.8 * held * held) * held).abs() < 1e-13 * flux);
        }
    }

    #[test]
    fn a_lossy_nonlinear_medium_dissipates_passively_at_second_order() {
        let mut scene = nonlinear_default_scene();
        let channel = |rate: f64| LossChannel {
            base_rate: ScalarField::constant(rate),
            law: DampingLaw {
                rate: RateLaw::Constant,
                drive: TimeDrive::None,
                gate: None,
            },
        };
        scene.materials[0].electric_loss = Some(channel(0.5));
        scene.materials[0].magnetic_loss = Some(channel(0.3));
        let operator = compile(&scene).unwrap();
        let forcing = CanonicalForcing::none(operator.base());
        let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.3, 0.5);
        assert!(
            total.primary_loss > 1e-4 && total.complementary_loss > 1e-4,
            "{total:?}"
        );
    }

    #[test]
    fn a_thin_gap_in_a_nonlinear_medium_keeps_the_balance_second_order() {
        let mut scene = nonlinear_default_scene();
        add_baffle(
            &mut scene,
            CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            thin_gap(120.0),
        );
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            17,
            MeshingOptions {
                target_edge_length: 0.18,
                minimum_angle_degrees: 14.0,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        assert!(!operator.base().thin_gap_samples().is_empty());
        let forcing = CanonicalForcing::none(operator.base());
        nonlinear_balance_is_second_order(&operator, &forcing, 0.25, 0.5);
    }

    #[test]
    fn a_complementary_nonlinearity_radiates_through_both_outgoing_walls() {
        crate::canonical_wave::under_each_wall_step(|_| {
            for condition in [
                OuterBoundaryCondition::FirstOrderOutgoing,
                OuterBoundaryCondition::SecondOrderOutgoing,
            ] {
                let mut scene = TopologyScene::default();
                let mesh = meshed(
                    &scene,
                    1,
                    MeshingOptions {
                        target_edge_length: 0.3,
                        ..MeshingOptions::default()
                    },
                )
                .unwrap();
                let quadratic = assembled(&mesh, &scene, condition).unwrap();
                scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
                let operator = CanonicalTemporalWaveOperator::compile(
                    &mesh,
                    &quadratic,
                    TopologyWaveModel::from_topology_scene(&scene),
                    1,
                )
                .unwrap();
                let forcing = CanonicalForcing::none(operator.base());
                let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.2, 0.5);
                assert!(total.boundary_loss > 1e-5, "{condition:?}: {total:?}");
            }
        });
    }

    /// Prescribed data used to reach the drift through its endpoint flux, so
    /// the drift saw `g(t_n)` and the trajectory was first order (ratios 2.2
    /// and 2.1 here, against the fixed path's 4.1). The drift now reads the
    /// signal at its own instant.
    #[test]
    fn a_varying_prescribed_signal_steps_at_second_order() {
        let operator = compile(&TopologyScene::default()).unwrap();
        let base = operator.base();
        let mut prescribed = vec![None; base.degrees_of_freedom()];
        for (node, point) in base.node_points().iter().enumerate() {
            if point.x < -0.999 {
                prescribed[node] = Some(TimeSignal::harmonic(0.3, 0.2, 1.3, 0.2));
            }
        }
        let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        let run = |steps: u64| {
            let time_step = 0.3 / steps as f64;
            let mut state = CanonicalTemporalWaveState::zero(&operator, time_step)
                .unwrap()
                .pinned(&operator, &forcing)
                .unwrap();
            for _ in 0..steps {
                state.step_with_forcing(&operator, &forcing).unwrap();
            }
            state.complementary_flux().to_vec()
        };
        let reference = run(2000);
        let error = |steps| {
            run(steps)
                .iter()
                .zip(&reference)
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max)
        };
        let (coarse, middle, fine) = (error(50), error(100), error(200));
        assert!(coarse / middle > 3.6, "{coarse:e} {middle:e}");
        assert!(middle / fine > 3.6, "{middle:e} {fine:e}");
    }

    /// Prescribed data on a second-order wall's trace, under a breathing mass.
    /// A pinned trace node's field enters the wall's implicit solve beside the
    /// free trace nodes, so it has to be the signal at the kick's own instant,
    /// as a pinned interior node's is. Formed from the flux the node carried
    /// in, it mixes in the mass that flux was pinned against at the other
    /// stage: these ratios read 2.00 and 2.05, first order, that way. Beside
    /// a loss, the flux carried in has also been decayed by the loss stage,
    /// which the trapezoid wall step's explicit half read as the pin's field
    /// until it took the signal too: 2.02 and 2.09 that way.
    #[test]
    fn a_pinned_trace_under_a_pump_steps_at_second_order() {
        crate::canonical_wave::under_each_wall_step(|_| {
            pinned_trace_steps_at_second_order(None, false);
            pinned_trace_steps_at_second_order(Some(kerr(0.8)), false);
            pinned_trace_steps_at_second_order(None, true);
        });
    }

    fn pinned_trace_steps_at_second_order(field: Option<FieldLaw>, lossy: bool) {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = pump(0.4, 1.1, 0.3);
        if let Some(field) = field {
            scene.materials[0].mass_law.field = field;
        }
        if lossy {
            scene.materials[0].magnetic_loss = Some(LossChannel {
                base_rate: ScalarField::constant(2.0),
                law: DampingLaw {
                    rate: RateLaw::Constant,
                    drive: TimeDrive::None,
                    gate: None,
                },
            });
        }
        let operator = walled(OuterBoundaryCondition::SecondOrderOutgoing, &scene);
        let base = operator.base();
        let boundary = base.outgoing_boundary().unwrap();
        // A short pinned patch among free trace nodes, as a pinned span that
        // ends on the wall makes.
        let mut prescribed = vec![None; base.degrees_of_freedom()];
        for (node, point) in base.node_points().iter().enumerate() {
            if point.x < -0.999 && point.y.abs() < 0.1 {
                prescribed[node] = Some(TimeSignal::harmonic(1.0, 0.2, 1.3, 0.2));
            }
        }
        let pinned = boundary
            .trace_nodes()
            .iter()
            .filter(|node| prescribed[**node as usize].is_some())
            .count();
        assert!(
            pinned > 0 && pinned < boundary.trace_nodes().len() / 4,
            "the fixture pins a few trace nodes"
        );
        let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        let run = |steps: u64| {
            let time_step = 0.3 / steps as f64;
            let mut state = CanonicalTemporalWaveState::zero(&operator, time_step)
                .unwrap()
                .pinned(&operator, &forcing)
                .unwrap();
            for _ in 0..steps {
                state.step_with_forcing(&operator, &forcing).unwrap();
            }
            state
        };
        let reference = run(2000);
        let error = |steps| {
            let state = run(steps);
            let complementary = state
                .complementary_flux()
                .iter()
                .zip(reference.complementary_flux())
                .map(|(a, b)| (*a - *b).norm());
            let primary = state
                .primary_flux()
                .iter()
                .zip(reference.primary_flux())
                .map(|(a, b)| (a - b).abs());
            let poles = state
                .outgoing_pole_currents()
                .iter()
                .zip(reference.outgoing_pole_currents())
                .map(|(a, b)| (a - b).abs());
            complementary
                .chain(primary)
                .chain(poles)
                .fold(0.0_f64, f64::max)
        };
        let (coarse, middle, fine) = (error(50), error(100), error(200));
        assert!(coarse / middle > 3.6, "{coarse:e} {middle:e}");
        assert!(middle / fine > 3.6, "{middle:e} {fine:e}");
    }

    /// A pin on a nonlinear trace holds its field through the map in force at
    /// each stage, `Q = P(g(t))`, beside a pumped Kerr and saturable medium,
    /// and the balance keeps its order with what the pins put in charged to
    /// their own lane.
    #[test]
    fn a_pinned_nonlinear_trace_holds_its_field_and_balances_at_second_order() {
        crate::canonical_wave::under_each_wall_step(|_| {
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_law.field = kerr(0.8);
            scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
            scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
            let operator = walled(OuterBoundaryCondition::SecondOrderOutgoing, &scene);
            let base = operator.base();
            let boundary = base.outgoing_boundary().unwrap();
            let signal = TimeSignal::harmonic(0.4, 0.2, 1.3, 0.2);
            let prescribed = base
                .node_points()
                .iter()
                .map(|point| (point.x < -0.999 && point.y.abs() < 0.1).then_some(signal))
                .collect::<Vec<_>>();
            let pinned = boundary
                .trace_nodes()
                .iter()
                .map(|node| *node as usize)
                .filter(|node| prescribed[*node].is_some())
                .collect::<Vec<_>>();
            assert!(!pinned.is_empty());
            let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
            let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.2, 0.5);
            assert!(total.prescribed_exchange.abs() > 1e-5, "{total:?}");
            assert!(total.boundary_loss > 1e-5, "{total:?}");

            let (primary, complementary) = strong_fluxes(&operator, 4.0);
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                0.4 * operator.maximum_time_step(),
                primary,
                complementary,
            )
            .unwrap()
            .pinned(&operator, &forcing)
            .unwrap();
            for _ in 0..20 {
                state.step_with_forcing(&operator, &forcing).unwrap();
                let (terms, _) = operator
                    .primary_terms_at(state.time(), state.runtime())
                    .unwrap();
                for node in &pinned {
                    let field = operator
                        .primary_inverse(
                            &terms,
                            *node,
                            state.primary_flux()[*node],
                            state.runtime(),
                        )
                        .unwrap();
                    let held = signal.value(state.time());
                    assert!(
                        (field - held).abs() <= 1e-12 * held.abs(),
                        "{field} against {held}"
                    );
                }
            }
        });
    }

    /// A pinned trace node holds `Q = M(t) g(t)` at every step, under a pump,
    /// and the composed step runs backwards onto the state it started from:
    /// both of the wall's kicks are implicit midpoint rules, each the other's
    /// inverse under a reversed step, and a pin depends on the clock alone.
    ///
    /// Neither trip returns to roundoff. The wall damps what the forward steps
    /// send it, so the reversed ones amplify whatever rounding the forward
    /// ones left, by a gain the same wall without pins measures: 1.7e-12 in
    /// `Q` and 7e-10 in `b`, on states of 6e-3 and 2.5e-2. A pin rounds `M(t)
    /// g(t)` afresh at every stage, on the wall itself, so its trip is that
    /// gain on more rounding, and how much more depends on bits no one
    /// chooses. Moving the signal's or the pump's phase by a unit in the last
    /// place puts the pinned trip at 0.7 to 15 times the free one. macOS on
    /// Apple silicon reads 2.0 in `Q`, and Linux on x86_64, whose `sin` rounds
    /// differently, 9.3. A pin read 1e-8 of a step off its instant on the way
    /// back only reads 440 to 650 times, and half a step off 1e10, so the bound
    /// of 32 sits between the two.
    #[test]
    fn a_pinned_trace_holds_its_signal_and_reverses() {
        crate::canonical_wave::under_each_wall_step(|_| {
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_law.drive = pump(0.4, 1.1, 0.3);
            let operator = walled(OuterBoundaryCondition::SecondOrderOutgoing, &scene);
            let base = operator.base();
            let boundary = base.outgoing_boundary().unwrap();
            let signal = TimeSignal::harmonic(1.0, 0.2, 1.3, 0.2);
            let mut prescribed = vec![None; base.degrees_of_freedom()];
            for (node, point) in base.node_points().iter().enumerate() {
                if point.x < -0.999 && point.y.abs() < 0.1 {
                    prescribed[node] = Some(signal);
                }
            }
            let pinned = boundary
                .trace_nodes()
                .iter()
                .map(|node| *node as usize)
                .filter(|node| prescribed[*node].is_some())
                .collect::<Vec<_>>();
            assert!(!pinned.is_empty());
            let time_step = 0.4 * operator.maximum_time_step();
            // How far 30 steps and 30 reversed ones leave a state from its start,
            // in the primary flux, the complementary flux and the pole currents.
            let round_trip =
                |forcing: &CanonicalForcing, holds: &dyn Fn(&CanonicalTemporalWaveState)| {
                    let (primary, complementary) = strong_fluxes(&operator, 1.0);
                    let start = CanonicalTemporalWaveState::new(
                        &operator,
                        time_step,
                        primary,
                        complementary,
                    )
                    .unwrap()
                    .pinned(&operator, forcing)
                    .unwrap();
                    let mut state = start.clone();
                    for _ in 0..30 {
                        state.step_with_forcing(&operator, forcing).unwrap();
                        holds(&state);
                    }
                    assert!(state.outgoing_pole_currents().iter().any(|z| *z != 0.0));
                    for _ in 0..30 {
                        state
                            .step_with_forcing_by(&operator, forcing, -time_step)
                            .unwrap();
                    }
                    [
                        state
                            .primary_flux()
                            .iter()
                            .zip(start.primary_flux())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max),
                        state
                            .complementary_flux()
                            .iter()
                            .zip(start.complementary_flux())
                            .map(|(a, b)| (*a - *b).norm())
                            .fold(0.0_f64, f64::max),
                        state
                            .outgoing_pole_currents()
                            .iter()
                            .fold(0.0_f64, |a, b| a.max(b.abs())),
                    ]
                };
            let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
            let pinned_trip = round_trip(&forcing, &|state| {
                let mass = operator
                    .primary_mass_at(state.time(), state.runtime())
                    .unwrap();
                for node in &pinned {
                    let held = mass[*node] * signal.value(state.time());
                    assert!((state.primary_flux()[*node] - held).abs() <= 1e-14 * held.abs());
                }
            });
            let free_trip = round_trip(&CanonicalForcing::none(base), &|_| {});
            for (pinned, free) in pinned_trip.iter().zip(free_trip) {
                assert!(
                    *pinned <= 32.0 * free.max(1e-13),
                    "{pinned_trip:?} against {free_trip:?}"
                );
            }
        });
    }

    /// The same defect under a breathing mass: a constant held value beside a
    /// moving free field balanced at order 0.5-0.9. Beside a second-order
    /// wall the held side is on the wall's trace.
    #[test]
    fn prescribed_data_beside_a_pumped_mass_balances_at_second_order() {
        for (signal, condition) in [
            TimeSignal::Harmonic {
                offset: 0.3,
                amplitude: 0.0,
                frequency_hz: 0.0,
                phase_radians: 0.0,
            },
            TimeSignal::harmonic(0.3, 0.2, 1.3, 0.2),
        ]
        .into_iter()
        .flat_map(|signal| {
            [
                OuterBoundaryCondition::Reflecting,
                OuterBoundaryCondition::SecondOrderOutgoing,
            ]
            .map(|condition| (signal, condition))
        }) {
            let mut scene = TopologyScene::default();
            scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
            let operator = walled(condition, &scene);
            let base = operator.base();
            let mut prescribed = vec![None; base.degrees_of_freedom()];
            for (node, point) in base.node_points().iter().enumerate() {
                if point.x < -0.999 {
                    prescribed[node] = Some(signal);
                }
            }
            let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
            let (total, _) = nonlinear_balance_is_second_order(&operator, &forcing, 0.3, 0.5);
            assert!(
                total.prescribed_exchange.abs() > 1e-4,
                "{condition:?}: {total:?}"
            );
        }
    }

    /// Mechanical ↔ TE is a presentation change: the compiled maps, and so
    /// the evolution, must be the same before and after. Until 24 September a
    /// stiffness-row drive crossed reciprocated and ran backwards in TE
    /// (`v = 1.3 b` against `b / 1.3` at a pump crest).
    #[test]
    fn mechanical_and_te_evolve_alike_through_a_skin_change() {
        let te = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Te,
        };
        let mut pumped = initial();
        pumped.materials[0].stiffness_law.drive = pump(0.3, 0.9, 0.2);
        pumped.materials[0].stiffness_law.alternate = Some(ScalarField::constant(1.4));
        pumped.materials[0].mass_law.drive = pump(0.2, 0.7, -0.1);
        let mut kerr_medium = kerr_scene();
        kerr_medium.materials[0].stiffness_law.drive = pump(0.2, 0.9, 0.2);
        for (label, mechanical) in [("pumped", pumped), ("kerr", kerr_medium)] {
            let mut electromagnetic = mechanical.clone();
            electromagnetic.physics = te;
            electromagnetic.materials = mechanical
                .materials
                .iter()
                .map(|material| {
                    PhysicsModel::Mechanical
                        .convert_material(te, material)
                        .unwrap()
                })
                .collect();
            let left = compile(&mechanical).unwrap();
            let right = compile(&electromagnetic).unwrap();
            assert_eq!(left.base().orientation(), right.base().orientation());
            assert_eq!(left.maximum_time_step(), right.maximum_time_step());
            let run = |operator: &CanonicalTemporalWaveOperator| {
                let (primary, complementary) = strong_fluxes(operator, 4.0);
                let mut state = CanonicalTemporalWaveState::new(
                    operator,
                    0.4 * operator.maximum_time_step(),
                    primary,
                    complementary,
                )
                .unwrap();
                for _ in 0..40 {
                    state.step(operator).unwrap();
                }
                (
                    state.primary_flux().to_vec(),
                    state.complementary_flux().to_vec(),
                )
            };
            let (expected_primary, expected_complementary) = run(&left);
            let (actual_primary, actual_complementary) = run(&right);
            let scale = expected_primary.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            for (a, b) in expected_primary.iter().zip(&actual_primary) {
                assert!((a - b).abs() <= 1e-12 * scale, "{label}");
            }
            for (a, b) in expected_complementary.iter().zip(&actual_complementary) {
                assert!((*a - *b).norm() <= 1e-12, "{label}");
            }
        }
    }

    /// Each composition the stepper admits beside the bulk: both walls, a
    /// prescribed wall, a thin gap, a constant loss and a prescribed side on
    /// a second-order wall's trace.
    fn filter_compositions() -> Vec<(&'static str, TopologyScene, OuterBoundaryCondition)> {
        let mut gapped = TopologyScene::default();
        add_baffle(
            &mut gapped,
            CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            thin_gap(120.0),
        );
        let mut lossy = TopologyScene::default();
        set_primary_loss(
            &mut lossy.materials[0],
            lossy.physics,
            ScalarField::constant(0.45),
        );
        vec![
            (
                "first-order wall",
                TopologyScene::default(),
                OuterBoundaryCondition::FirstOrderOutgoing,
            ),
            (
                "second-order wall",
                TopologyScene::default(),
                OuterBoundaryCondition::SecondOrderOutgoing,
            ),
            (
                "prescribed wall",
                TopologyScene::default(),
                OuterBoundaryCondition::Reflecting,
            ),
            ("thin gap", gapped, OuterBoundaryCondition::Reflecting),
            ("loss", lossy, OuterBoundaryCondition::Reflecting),
            (
                "pinned trace",
                TopologyScene::default(),
                OuterBoundaryCondition::SecondOrderOutgoing,
            ),
        ]
    }

    fn filter_operator(
        scene: &TopologyScene,
        condition: OuterBoundaryCondition,
    ) -> CanonicalTemporalWaveOperator {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            17,
            MeshingOptions {
                target_edge_length: 0.2,
                minimum_angle_degrees: 14.0,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, condition).unwrap();
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap()
    }

    /// A constant prescribed wall on the left for the cases that ask for one.
    fn filter_forcing(label: &str, base: &CanonicalWaveOperator) -> CanonicalForcing {
        if label != "prescribed wall" && label != "pinned trace" {
            return CanonicalForcing::none(base);
        }
        let prescribed = base
            .node_points()
            .iter()
            .map(|point| {
                (point.x < -0.999).then_some(TimeSignal::Harmonic {
                    offset: 0.17,
                    amplitude: 0.0,
                    frequency_hz: 0.0,
                    phase_radians: 0.0,
                })
            })
            .collect::<Vec<_>>();
        assert!(prescribed.iter().any(Option::is_some));
        CanonicalForcing::from_prescribed(base, prescribed).unwrap()
    }

    fn filter_fluxes(base: &CanonicalWaveOperator, amplitude: f64) -> (Vec<f64>, Vec<Point2>) {
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                // Grid-scale content on a smooth carrier, so the filter has
                // something to remove.
                let rough = if (point.x * 37.0 + point.y * 53.0).sin() > 0.0 {
                    0.3
                } else {
                    -0.3
                };
                amplitude * mass * ((1.4 * point.x - 0.9 * point.y).sin() + rough)
            })
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.6 * amplitude * (0.8 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        (primary, base.compatible_flux(&potential).unwrap())
    }

    /// NUM-9 of the 2026-10-20 review: beside a driven side with every free
    /// node at rest, the filter's update read the pinned field through its
    /// second difference and gained energy, on the fixed path and the driven
    /// one alike, and the fixed path refused the state. Read on the free
    /// nodes only, there is nothing to remove.
    #[test]
    fn the_filter_beside_a_driven_side_at_rest_changes_nothing() {
        let (label, scene, condition) = filter_compositions()
            .into_iter()
            .find(|(label, _, _)| *label == "prescribed wall")
            .unwrap();
        let operator = filter_operator(&scene, condition);
        let base = operator.base();
        let forcing = filter_forcing(label, base);
        let time_step = 0.4 * operator.maximum_time_step();
        let mut temporal = CanonicalTemporalWaveState::new(
            &operator,
            time_step,
            vec![0.0; base.degrees_of_freedom()],
            vec![Point2::default(); base.complementary_degrees_of_freedom()],
        )
        .unwrap()
        .pinned(&operator, &forcing)
        .unwrap();
        let mut fixed = CanonicalWaveState::new(
            base,
            time_step,
            temporal.primary_flux().to_vec(),
            temporal.complementary_flux().to_vec(),
        )
        .unwrap();
        let before = fixed.primary_flux().to_vec();
        let accounting = fixed
            .apply_grid_filter(base, &forcing, 0.8)
            .expect("the fixed filter contracts beside a driven side");
        let removed = temporal
            .apply_grid_filter_with_forcing(&operator, &forcing, 0.8)
            .expect("the driven filter contracts beside a driven side");
        assert_eq!(fixed.primary_flux(), before.as_slice());
        assert_eq!(temporal.primary_flux(), before.as_slice());
        assert!(accounting.filter_removed.abs() <= 1e-14 && removed.abs() <= 1e-14);
    }

    /// Inert, the filter beside every composition is the fixed path's filter.
    #[test]
    fn an_inert_filter_beside_each_composition_is_the_fixed_filter() {
        for (label, scene, condition) in filter_compositions() {
            let operator = filter_operator(&scene, condition);
            let base = operator.base();
            // The prescribed wall is forcing handed to the step, not authored
            // data, so only its operator still reads as a closed bulk.
            assert_eq!(
                operator.conservative_bulk_supported(),
                label == "prescribed wall",
                "{label}"
            );
            let forcing = filter_forcing(label, base);
            let time_step = 0.4 * operator.maximum_time_step();
            let (primary, complementary) = filter_fluxes(base, 0.05);
            let mut temporal =
                CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
                    .unwrap()
                    .pinned(&operator, &forcing)
                    .unwrap();
            let mut fixed = CanonicalWaveState::new(
                base,
                time_step,
                temporal.primary_flux().to_vec(),
                temporal.complementary_flux().to_vec(),
            )
            .unwrap();
            for _ in 0..12 {
                temporal.step_with_forcing(&operator, &forcing).unwrap();
                fixed.step_with_forcing(base, &forcing).unwrap();
            }
            let removed = temporal
                .apply_grid_filter_with_forcing(&operator, &forcing, 0.8)
                .unwrap();
            let accounting = fixed.apply_grid_filter(base, &forcing, 0.8).unwrap();
            assert!(removed > 0.0, "{label}");
            assert!(
                (removed - accounting.filter_removed).abs() <= 1e-12 * removed.max(1e-12),
                "{label}: {removed:e} against {:e}",
                accounting.filter_removed
            );
            assert!(accounting.prescribed_exchange.abs() < 1e-14, "{label}");
            for (a, b) in temporal.primary_flux().iter().zip(fixed.primary_flux()) {
                assert!((a - b).abs() < 1e-12, "{label}");
            }
            for (a, b) in temporal
                .complementary_flux()
                .iter()
                .zip(fixed.complementary_flux())
            {
                assert!((*a - *b).norm() < 1e-12, "{label}");
            }
            assert!(
                (temporal.energy(&operator).unwrap() - fixed.energy(base).unwrap()).abs() < 1e-12,
                "{label}"
            );
        }
    }

    /// Driven and field-dependent media beside every composition: each filter
    /// commits, removes energy, leaves the pins, the pole currents and the gap
    /// jumps where they were, and keeps a free component's total.
    #[test]
    fn a_driven_or_nonlinear_filter_beside_each_composition_only_removes_energy() {
        type Author = fn(&mut TopologyScene);
        let media: [(&str, Author); 5] = [
            ("pumped", |scene| {
                scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
            }),
            ("sine-gordon", |scene| {
                scene.materials[0].restoring = sine_gordon(3.0);
            }),
            ("kerr sine-gordon", |scene| {
                scene.materials[0].restoring = sine_gordon(3.0);
                scene.materials[0].mass_law.field = kerr(0.8);
            }),
            ("kerr and saturable", |scene| {
                scene.materials[0].mass_law.field = kerr(0.8);
                scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
            }),
            ("pumped kerr", |scene| {
                scene.materials[0].mass_law.field = kerr(0.8);
                scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
            }),
        ];
        for (label, scene, condition) in filter_compositions() {
            for (medium, author) in &media {
                let mut scene = scene.clone();
                author(&mut scene);
                let operator = filter_operator(&scene, condition);
                let base = operator.base();
                let forcing = filter_forcing(label, base);
                let (primary, complementary) = filter_fluxes(base, 0.5);
                let mut state = CanonicalTemporalWaveState::new(
                    &operator,
                    0.4 * operator.maximum_time_step(),
                    primary,
                    complementary,
                )
                .unwrap()
                .pinned(&operator, &forcing)
                .unwrap();
                let mut total_removed = 0.0;
                for step in 1..=40 {
                    state.step_with_forcing(&operator, &forcing).unwrap();
                    if step % 4 != 0 {
                        continue;
                    }
                    let pins = state.primary_flux().to_vec();
                    let gaps = state.thin_gap_jump().to_vec();
                    let poles = state.outgoing_pole_currents().to_vec();
                    let total = state.primary_flux().iter().sum::<f64>();
                    let before = state.energy(&operator).unwrap();
                    let removed = state
                        .apply_grid_filter_with_forcing(&operator, &forcing, 1.0)
                        .unwrap_or_else(|error| panic!("{label}, {medium}: {error:?}"));
                    let after = state.energy(&operator).unwrap();
                    assert!(removed >= 0.0, "{label}, {medium}");
                    assert!(
                        (before - after - removed).abs() <= 1e-12 * before.abs().max(1.0),
                        "{label}, {medium}"
                    );
                    total_removed += removed;
                    assert_eq!(state.thin_gap_jump(), gaps, "{label}, {medium}");
                    assert_eq!(state.outgoing_pole_currents(), poles, "{label}, {medium}");
                    for ((after, before), pinned) in state
                        .primary_flux()
                        .iter()
                        .zip(&pins)
                        .zip(forcing.prescribed())
                    {
                        if pinned.is_some() {
                            assert_eq!(after, before, "{label}, {medium}");
                        }
                    }
                    if forcing.prescribed().iter().all(Option::is_none) {
                        let scale = pins.iter().map(|value| value.abs()).sum::<f64>();
                        let moved = state.primary_flux().iter().sum::<f64>() - total;
                        assert!(moved.abs() <= 1e-13 * scale, "{label}, {medium}");
                    }
                }
                assert!(total_removed > 0.0, "{label}, {medium}");
            }
        }
    }

    /// The readout is the coefficient's own relative change: `χu²` for Kerr
    /// at a uniform field, and below `χσ²` for a saturable row however strong
    /// the field.
    #[test]
    fn nonlinear_strength_reads_each_rows_coefficient_change() {
        let mut scene = initial();
        scene.materials[0].mass_law.field = kerr(0.8);
        scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let (terms, _) = operator.primary_terms_at(0.0, &runtime).unwrap();
        let field = 0.5;
        let primary = (0..operator.base().degrees_of_freedom())
            .map(|node| {
                operator
                    .primary_flux_and_energy_of_field(&terms, node, field, &runtime)
                    .unwrap()
                    .0
            })
            .collect::<Vec<_>>();
        let (_, complementary) = strong_fluxes(&operator, 40.0);
        let strengths = operator
            .nonlinear_strength(&primary, &complementary, 0.0, &runtime)
            .unwrap();
        assert_eq!(strengths.len(), 1);
        let strength = strengths[0];
        assert_eq!(strength.material, scene.materials[0].id);
        assert!(
            (strength.primary - 0.8 * field * field).abs() < 1e-12,
            "{strength:?}"
        );
        assert!(strength.complementary > 0.1, "{strength:?}");
        assert!(strength.complementary < 6.0 * 0.3 * 0.3, "{strength:?}");

        // A defocusing law lowers its coefficient: the readout is the signed
        // departure of largest magnitude. Seeded at zero and raised with max,
        // it read +0.00% (UI-5 of the 2026-10-20 review). A Divide row's
        // departure, 1/ḡ − 1, is checked on the law itself, since the solver
        // gates a reciprocal field response (Gate C).
        let mut scene = initial();
        scene.materials[0].mass_law.field = bounded_kerr(-0.2, 1.0);
        let operator = compile(&scene).unwrap();
        let runtime = operator.initial_runtime();
        let (terms, _) = operator.primary_terms_at(0.0, &runtime).unwrap();
        let primary = (0..operator.base().degrees_of_freedom())
            .map(|node| {
                operator
                    .primary_flux_and_energy_of_field(&terms, node, field, &runtime)
                    .unwrap()
                    .0
            })
            .collect::<Vec<_>>();
        let (_, complementary) = strong_fluxes(&operator, 0.5);
        let strengths = operator
            .nonlinear_strength(&primary, &complementary, 0.0, &runtime)
            .unwrap();
        let strength = strengths[0];
        assert!(
            (strength.primary + 0.2 * field * field).abs() < 1e-12,
            "a defocusing Kerr departs by -χu²: {strength:?}"
        );
        assert_eq!(strength.complementary, 0.0, "a linear row departs nowhere");

        // A linear generation has nothing to report.
        let linear = compile(&initial()).unwrap();
        let (primary, complementary) = reference_fluxes(&linear);
        assert!(
            linear
                .nonlinear_strength(&primary, &complementary, 0.0, &runtime)
                .unwrap()
                .is_empty()
        );
    }

    /// The largest eigenvalue of `M(t)⁻¹K(t)` at `time`, by power iteration
    /// through the operator's own maps: `b = Cu` sample by sample, the force
    /// of the complementary field there, over the mass at `time`; read as the
    /// Rayleigh quotient in the mass's inner product.
    fn stiffness_eigenvalue_at(operator: &CanonicalTemporalWaveOperator, time: f64) -> f64 {
        let base = operator.base();
        let runtime = operator.initial_runtime();
        let mass = operator.primary_mass_at(time, &runtime).unwrap();
        let apply = |x: &[f64]| {
            let flux = base
                .constitutive_samples()
                .iter()
                .enumerate()
                .map(|(index, sample)| {
                    base.element_nodes()[index / 6]
                        .iter()
                        .zip(sample.curls())
                        .fold(Point2::new(0.0, 0.0), |sum, (node, curl)| {
                            sum + *curl * x[*node as usize]
                        })
                })
                .collect::<Vec<_>>();
            operator
                .force_at(&flux, time, &runtime)
                .unwrap()
                .into_iter()
                .map(|force| force * base.orientation())
                .collect::<Vec<_>>()
        };
        let mut x = (0..mass.len())
            .map(|index| ((index * 7919) % 1013) as f64 / 1013.0 - 0.5)
            .collect::<Vec<_>>();
        let mut eigenvalue = 0.0;
        for _ in 0..400 {
            let kx = apply(&x);
            eigenvalue = x.iter().zip(&kx).map(|(a, b)| a * b).sum::<f64>()
                / x.iter().zip(&mass).map(|(a, m)| a * a * m).sum::<f64>();
            let y = kx.iter().zip(&mass).map(|(k, m)| k / m).collect::<Vec<_>>();
            let norm = y
                .iter()
                .zip(&mass)
                .map(|(value, m)| value * value * m)
                .sum::<f64>()
                .sqrt();
            x = y.into_iter().map(|value| value / norm).collect();
        }
        eigenvalue
    }

    /// The ceiling, taken node by node, holds at every instant: over a
    /// pump's period the largest eigenvalue of `M(t)⁻¹K(t)` stays under
    /// `4/h²` at it, for a mass drive and a stiffness drive on the slow disk,
    /// whose interface rows then mix driven and undriven samples, on the
    /// medium around it, and for both at once. The disk's drives leave the
    /// fixed ceiling, the medium's lower it by `√0.8`.
    #[test]
    fn the_per_node_step_ceiling_holds_at_every_drive_phase() {
        // Material, whether the drive is on the mass row, and its depth.
        type Drive = (usize, bool, f64);
        let cases: [(&str, &[Drive]); 5] = [
            ("disk mass", &[(1, true, 0.5)]),
            ("disk stiffness", &[(1, false, 0.5)]),
            ("medium mass", &[(0, true, 0.2)]),
            ("medium stiffness", &[(0, false, 0.2)]),
            (
                "medium stiffness, disk mass",
                &[(0, false, 0.2), (1, true, 0.5)],
            ),
        ];
        for (label, drives) in cases {
            let mut scene = contrasted_scene();
            for (material, mass, depth) in drives {
                let law = if *mass {
                    &mut scene.materials[*material].mass_law
                } else {
                    &mut scene.materials[*material].stiffness_law
                };
                law.drive = pump(*depth, 1.1, 0.3);
            }
            let operator = compile(&scene).unwrap();
            let step = operator.maximum_time_step();
            let limit = 4.0 / (step * step);
            let largest = (0..16)
                .map(|phase| stiffness_eigenvalue_at(&operator, phase as f64 / (16.0 * 1.1)))
                .fold(0.0_f64, f64::max);
            // 64% of it in every case: the bound is near enough to bite.
            assert!(
                largest <= limit * (1.0 + 1e-9) && largest > 0.5 * limit,
                "{label}: {largest:.4e} against {limit:.4e}"
            );
        }
    }

    /// A driven region slower than the medium around it, even at its drive's
    /// lowest, leaves the step to that medium: the slow disk pumped down to
    /// half its mass keeps the fixed ceiling, which the global form halved
    /// in the square. The medium pumped instead lowers it by its own factor.
    #[test]
    fn a_slow_driven_region_leaves_the_step_to_the_medium_around_it() {
        let mut scene = contrasted_scene();
        scene.materials[1].mass_law.drive = pump(0.5, 1.1, 0.3);
        let bound = compile(&scene).unwrap().time_step_bound();
        assert!((bound.primary_floor - 0.5).abs() < 1e-12, "{bound:?}");
        assert!(
            (bound.trajectory / bound.fixed - 1.0).abs() < 1e-12,
            "{bound:?}"
        );

        let mut scene = contrasted_scene();
        scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
        let bound = compile(&scene).unwrap().time_step_bound();
        assert!(
            (bound.trajectory / (bound.fixed * 0.8_f64.sqrt()) - 1.0).abs() < 1e-12,
            "{bound:?}"
        );
    }

    /// The per-node ceiling adds a driven sample's share into the assembled
    /// stiffness where it lands, so the samples must assemble exactly that
    /// stiffness, entry for entry, and the lumped mass must be the primary
    /// contributions' mass the ceiling scales it by.
    #[test]
    fn the_samples_assemble_the_fixed_stiffness_and_mass() {
        let scene = contrasted_scene();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        let (offsets, columns) = (quadratic.row_offsets(), quadratic.columns());
        let mut assembled = vec![0.0; quadratic.stiffness_values().len()];
        for (index, sample) in base.constitutive_samples().iter().enumerate() {
            let nodes = base.element_nodes()[index / 6];
            for (row, row_curl) in nodes.iter().zip(sample.curls()) {
                let row = *row as usize;
                let entries = offsets[row] as usize..offsets[row + 1] as usize;
                let mapped = sample.complementary_inverse.apply(*row_curl);
                for (column, column_curl) in nodes.iter().zip(sample.curls()) {
                    let entry = columns[entries.clone()].binary_search(column).unwrap();
                    assembled[entries.start + entry] +=
                        sample.integration_weight * mapped.dot(*column_curl);
                }
            }
        }
        let largest = quadratic
            .stiffness_values()
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for (assembled, fixed) in assembled.iter().zip(quadratic.stiffness_values()) {
            assert!(
                (assembled - fixed).abs() < 1e-12 * largest,
                "{assembled} against {fixed}"
            );
        }
        let mut mass = vec![0.0; base.degrees_of_freedom()];
        for contribution in base.primary_contributions() {
            mass[contribution.node as usize] +=
                contribution.geometric_weight * contribution.reference_coefficient;
        }
        for (mass, lumped) in mass.iter().zip(quadratic.lumped_mass()) {
            assert!(
                (mass / lumped - 1.0).abs() < 1e-12,
                "{mass} against {lumped}"
            );
        }
    }

    /// A pump lowers its row's floor to its lowest factor, and the ceiling
    /// by its square root; a self-focusing law leaves the fixed ceiling.
    #[test]
    fn the_time_step_bound_names_the_row_that_lowers_it() {
        let mut pumped = initial();
        pumped.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
        let bound = compile(&pumped).unwrap().time_step_bound();
        assert!((bound.primary_floor - 0.8).abs() < 1e-12, "{bound:?}");
        assert_eq!(bound.complementary_floor, 1.0);
        assert!((bound.trajectory - bound.fixed * 0.8_f64.sqrt()).abs() < 1e-15);

        let bound = compile(&kerr_scene()).unwrap().time_step_bound();
        assert_eq!(bound.primary_floor, 1.0);
        assert_eq!(bound.complementary_floor, 1.0);
        assert_eq!(bound.trajectory, bound.fixed);
    }

    /// A plane pulse launched along +x in a reflecting channel, stepped for
    /// `seconds`, and the share of its field energy found behind where it
    /// started: what a modulation sent backwards.
    fn backward_share(scene: &TopologyScene, sign: f64, seconds: f64) -> f64 {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.08,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        let (start, width) = (-0.35, 0.08);
        let pulse = |x: f64| (-((x - start) / width).powi(2)).exp();
        // `U = g(x − ct)` with `b = Cψ` and `ψ_t = U`: `ψ = −G/c`, `G′ = g`,
        // by a cumulative sum along x of the same Gaussian.
        let erf_like = |x: f64| {
            let steps = 400;
            let a = start - 6.0 * width;
            let h = (x - a) / steps as f64;
            if h <= 0.0 {
                return 0.0;
            }
            (0..steps)
                .map(|k| pulse(a + (k as f64 + 0.5) * h) * h)
                .sum::<f64>()
        };
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| mass * pulse(point.x))
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| -sign * erf_like(point.x))
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let time_step = 0.4 * operator.maximum_time_step();
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary).unwrap();
        for _ in 0..(seconds / time_step).round() as u64 {
            state.step(&operator).unwrap();
        }
        let field = operator
            .primary_field_at(state.primary_flux(), state.time(), state.runtime())
            .unwrap();
        let weight = |(point, (value, mass)): (&Point2, (&f64, &f64))| -> (bool, f64) {
            (point.x < start - 3.0 * width, mass * value * value)
        };
        let (mut behind, mut total) = (0.0, 0.0);
        for (is_behind, energy) in base
            .node_points()
            .iter()
            .zip(field.iter().zip(base.primary_mass()))
            .map(weight)
        {
            total += energy;
            if is_behind {
                behind += energy;
            }
        }
        behind / total
    }

    fn modulated(depth: f64, invert_stiffness: bool) -> TopologyScene {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = pump(depth, 2.0, 0.0);
        scene.materials[0].stiffness_law.drive = pump(depth, 2.0, 0.0);
        scene.materials[0].stiffness_law.inverted = invert_stiffness;
        scene
    }

    /// The catalogue's falsifiable claim for the reflectionless time
    /// interface. Moving `m` and `K` together so that `√(mK)` holds is, in
    /// rescaled time `dτ = dt/h`, the unmodulated wave equation, so a pulse
    /// running forward sends nothing back. Holding the speed and moving the
    /// impedance - which is what the preset did while it inverted one row -
    /// sends a measurable share back.
    #[test]
    fn a_constant_impedance_modulation_sends_nothing_back() {
        let matched = backward_share(&modulated(0.4, false), 1.0, 0.5);
        let impedance_only = backward_share(&modulated(0.4, true), 1.0, 0.5);
        assert!(matched < 1.0e-3, "matched pair sent back {matched:.3e}");
        assert!(
            impedance_only > 0.02,
            "an impedance modulation sent back only {impedance_only:.3e}"
        );
    }

    /// A reflecting unit box of the default medium carrying one restoring law.
    fn restoring_operator(law: crate::RestoringLaw, edge: f64) -> CanonicalTemporalWaveOperator {
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = law;
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: edge,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap()
    }

    fn klein_gordon(omega0: f64) -> crate::RestoringLaw {
        crate::RestoringLaw::KleinGordon {
            omega0: ScalarField::constant(omega0),
        }
    }

    fn sine_gordon(omega0: f64) -> crate::RestoringLaw {
        crate::RestoringLaw::SineGordon {
            omega0: ScalarField::constant(omega0),
        }
    }

    /// C8.2: past `SINE_GORDON_PHASE_BOUND` the device's f32 sine no longer
    /// follows the field, and the step is refused there as φ⁴'s is past its
    /// own bound; a field a radian inside steps.
    #[test]
    fn sine_gordon_steps_only_within_the_phase_f32_holds() {
        let operator = restoring_operator(sine_gordon(2.0), 0.4);
        let count = operator.base().degrees_of_freedom();
        let bound = crate::SINE_GORDON_PHASE_BOUND;
        let inside = bound - 1.0;
        let mut state = resting_state(&operator, vec![inside; count]);
        state.step(&operator).unwrap();
        let outside = bound + 1.0;
        let base = operator.base();
        let r = vec![outside; count];
        let refusal = CanonicalTemporalWaveState::new(
            &operator,
            0.4 * operator.maximum_time_step(),
            vec![0.0; count],
            base.compatible_flux(&r).unwrap(),
        )
        .and_then(|state| state.with_integrated_field(&operator, r))
        .and_then(|mut state| state.step(&operator).map(|_| state))
        .err();
        assert!(
            matches!(
                &refusal,
                Some(WaveError::Unsupported(reason)) if reason.contains("restoring law's amplitude bound")
            ),
            "{refusal:?}"
        );
    }

    /// The uniform mode carries no gradient, so it is a lone oscillator at
    /// `ω₀`, and velocity Verlet steps it exactly: `u_n = cos(nθ)` and
    /// `r_n = h sin(nθ)/sin θ` with `cos θ = 1 − (ω₀h)²/2`.
    #[test]
    fn a_klein_gordon_uniform_mode_is_the_verlet_oscillator_exactly() {
        let omega0 = 3.0;
        let operator = restoring_operator(klein_gordon(omega0), 0.4);
        assert!(operator.has_restoring());
        let base = operator.base();
        let h = 0.4 * operator.maximum_time_step();
        let primary = base.primary_mass().to_vec();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state = CanonicalTemporalWaveState::new(&operator, h, primary, complementary)
            .unwrap()
            .with_integrator(CanonicalIntegrator::Leapfrog);
        let theta = (1.0 - 0.5 * (omega0 * h).powi(2)).acos();
        for n in 1..=200 {
            state.step(&operator).unwrap();
            let u = state.primary_flux()[0] / base.primary_mass()[0];
            let r = state.integrated_field()[0];
            assert!(
                (u - (n as f64 * theta).cos()).abs() < 1.0e-11,
                "step {n}: u {u}"
            );
            assert!(
                (r - h * (n as f64 * theta).sin() / theta.sin()).abs() < 1.0e-11,
                "step {n}: r {r}"
            );
        }
    }

    /// The fourth-order step's drift reads `ũ = c u`, `c = 1 − (ω₀h)²/12`,
    /// on the uniform mode, so `(u, r/c)` is velocity Verlet at
    /// `ω̃² = c ω₀²`: `u_n = cos(nθ̃)`, `r_n = c h sin(nθ̃)/sin θ̃`, with
    /// `θ̃` within `(ω₀h)⁵/480` of `ω₀h` where the leapfrog's `θ` is
    /// `(ω₀h)³/24` off.
    #[test]
    fn a_klein_gordon_uniform_mode_is_the_modified_oscillator_exactly() {
        let omega0 = 3.0;
        let operator = restoring_operator(klein_gordon(omega0), 0.4);
        let base = operator.base();
        let h = 0.4 * operator.maximum_time_step();
        let primary = base.primary_mass().to_vec();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(&operator, h, primary, complementary).unwrap();
        assert_eq!(state.integrator(), CanonicalIntegrator::FourthOrder);
        let c = 1.0 - (omega0 * h).powi(2) / 12.0;
        let theta = (1.0 - 0.5 * c * (omega0 * h).powi(2)).acos();
        let leapfrog = (1.0 - 0.5 * (omega0 * h).powi(2)).acos();
        assert!((theta - omega0 * h).abs() < (omega0 * h).powi(5) / 400.0);
        assert!((leapfrog - omega0 * h).abs() > 50.0 * (theta - omega0 * h).abs());
        for n in 1..=200 {
            state.step(&operator).unwrap();
            let u = state.primary_flux()[0] / base.primary_mass()[0];
            let r = state.integrated_field()[0];
            assert!(
                (u - (n as f64 * theta).cos()).abs() < 1.0e-11,
                "step {n}: u {u}"
            );
            assert!(
                (r - c * h * (n as f64 * theta).sin() / theta.sin()).abs() < 1.0e-11,
                "step {n}: r {r}"
            );
        }
    }

    /// `K(k)`, the complete elliptic integral of the first kind, by the
    /// arithmetic-geometric mean: `π / (2 AGM(1, √(1 − k²)))`.
    fn complete_elliptic_k(k: f64) -> f64 {
        let (mut a, mut g) = (1.0_f64, (1.0 - k * k).sqrt());
        while (a - g).abs() > 1.0e-15 * a {
            (a, g) = (0.5 * (a + g), (a * g).sqrt());
        }
        std::f64::consts::PI / (2.0 * a)
    }

    /// Classic fourth-order Runge-Kutta over `(r, q)` with `ṙ = field(q)` and
    /// `q̇ = −force(r)`, sampled every `substeps` steps of `h / substeps`:
    /// the reference a uniform mode is checked against, owing nothing to the
    /// solver.
    fn runge_kutta_samples(
        field: impl Fn(f64) -> f64,
        force: impl Fn(f64) -> f64,
        q0: f64,
        h: f64,
        substeps: usize,
        samples: usize,
    ) -> Vec<f64> {
        let rate = |(r, q): (f64, f64)| (field(q), -force(r));
        let dt = h / substeps as f64;
        let (mut r, mut q) = (0.0, q0);
        let mut out = Vec::with_capacity(samples);
        for _ in 0..samples {
            for _ in 0..substeps {
                let k1 = rate((r, q));
                let k2 = rate((r + 0.5 * dt * k1.0, q + 0.5 * dt * k1.1));
                let k3 = rate((r + 0.5 * dt * k2.0, q + 0.5 * dt * k2.1));
                let k4 = rate((r + dt * k3.0, q + dt * k3.1));
                r += dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
                q += dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
            }
            out.push(r);
        }
        out
    }

    /// The times `r` crosses zero upward, linearly interpolated: near a
    /// crossing a restoring force vanishes with `r`, so `r` runs straight.
    fn upward_crossings(series: &[f64], h: f64) -> Vec<f64> {
        series
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
            .map(|(n, pair)| h * (n as f64 + 1.0 + pair[0] / (pair[0] - pair[1])))
            .collect()
    }

    /// One integrator's uniform runs: each step size with the integrated field
    /// at node 0 after every step, and the largest spread across the nodes.
    type UniformRuns = (CanonicalIntegrator, Vec<(f64, Vec<f64>)>, f64);

    /// The uniform mode feels no gradient, so every node is the one
    /// oscillator `q̇ = −V′(r)`, `ṙ = P⁻¹(q)` per unit lumped mass. Run from
    /// `r = 0` at the field `u0`, at `h0` and twice halved, under each
    /// integrator: the integrated field at node 0 at every step, the step
    /// sizes, and the largest spread of `r` across the nodes.
    fn uniform_runs(
        operator: &CanonicalTemporalWaveOperator,
        q0: f64,
        seconds: f64,
    ) -> Vec<UniformRuns> {
        let base = operator.base();
        let h0 = 0.4 * operator.maximum_time_step();
        [
            CanonicalIntegrator::Leapfrog,
            CanonicalIntegrator::FourthOrder,
        ]
        .into_iter()
        .map(|integrator| {
            let mut spread = 0.0_f64;
            let runs = (0..3)
                .map(|halvings| {
                    let h = h0 / f64::from(1 << halvings);
                    let primary = base.primary_mass().iter().map(|mass| mass * q0).collect();
                    let complementary =
                        vec![Point2::default(); base.complementary_degrees_of_freedom()];
                    let mut state =
                        CanonicalTemporalWaveState::new(operator, h, primary, complementary)
                            .unwrap()
                            .with_integrator(integrator);
                    let series = (0..(seconds / h).ceil() as usize)
                        .map(|_| {
                            state.step(operator).unwrap();
                            let r = state.integrated_field();
                            spread = r
                                .iter()
                                .fold(spread, |m, value| m.max((value - r[0]).abs()));
                            r[0]
                        })
                        .collect();
                    (h, series)
                })
                .collect();
            (integrator, runs, spread)
        })
        .collect()
    }

    /// A sine-Gordon medium's uniform mode is the pendulum `r̈ = −ω₀² sin r`,
    /// whose period at amplitude `a` is exactly `4K(sin(a/2))/ω₀`: swung to 2
    /// radians, where the period is a third past the small swing's, it is checked
    /// against that and against RK4, neither of which owes anything to the
    /// solver. Both converge at second order under each integrator - the
    /// production step's fourth order is the linear bulk's, and a nonlinear
    /// restoring law takes the second-order place its form leaves it - and
    /// every node swings alike.
    #[test]
    fn a_sine_gordon_uniform_mode_swings_as_the_pendulum() {
        let omega0 = 3.0;
        let operator = restoring_operator(sine_gordon(omega0), 0.4);
        let amplitude = 2.0_f64;
        let k = (0.5 * amplitude).sin();
        let u0 = 2.0 * omega0 * k;
        let period = 4.0 * complete_elliptic_k(k) / omega0;
        assert!((period * omega0 / std::f64::consts::TAU - 1.329).abs() < 1.0e-3);
        for (integrator, runs, spread) in uniform_runs(&operator, u0, 8.5 * period) {
            // Rounding alone parts the nodes, whose lumped masses differ, by
            // some 4e-9 of the swing over its twelve thousand steps.
            assert!(
                spread < 5.0e-8 * amplitude,
                "{integrator:?}: the nodes parted by {spread:.2e}"
            );
            let errors = runs
                .iter()
                .map(|(h, series)| {
                    let crossings = upward_crossings(&[&[0.0], &series[..]].concat(), *h);
                    let measured = (crossings[crossings.len() - 1] - crossings[0])
                        / (crossings.len() - 1) as f64;
                    let reference = runge_kutta_samples(
                        |q| q,
                        |r| omega0 * omega0 * r.sin(),
                        u0,
                        *h,
                        64,
                        series.len(),
                    );
                    let trajectory = series
                        .iter()
                        .zip(&reference)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max)
                        / amplitude;
                    ((measured / period - 1.0).abs(), trajectory)
                })
                .collect::<Vec<_>>();
            assert!(
                errors[0].0 < 3.0e-4 && errors[0].1 < 2.0e-2,
                "{integrator:?}: period {:.2e}, trajectory {:.2e} at the coarsest step",
                errors[0].0,
                errors[0].1
            );
            for pair in errors.windows(2) {
                let (period_order, trajectory_order) =
                    (pair[0].0 / pair[1].0, pair[0].1 / pair[1].1);
                assert!(
                    period_order > 3.4 && trajectory_order > 3.4,
                    "{integrator:?}: halving the step divides the errors by {period_order:.2} and \
                     {trajectory_order:.2}, not four: {errors:?}"
                );
            }
        }
    }

    /// A Kerr medium with a Klein-Gordon cutoff, its uniform mode the
    /// oscillator `q̇ = −ω₀² r`, `ṙ = u` with `q = u (1 + χ u²)`: the field is
    /// the flux's inverse, which the reference takes by Newton from the law's
    /// definition. Started where the multiplier is above 2, its integrated
    /// field follows RK4's at second order under each integrator, every node
    /// alike.
    #[test]
    fn a_kerr_uniform_mode_follows_its_ode() {
        let omega0 = 3.0;
        let chi2 = 0.5;
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = klein_gordon(omega0);
        scene.materials[0].mass_law.field = crate::FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(chi2),
            amplitude_bound: None,
        };
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.4,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let field = |q: f64| {
            let mut u = q;
            for _ in 0..60 {
                u -= (u * (1.0 + chi2 * u * u) - q) / (1.0 + 3.0 * chi2 * u * u);
            }
            u
        };
        let u0 = 1.5_f64;
        let q0 = u0 * (1.0 + chi2 * u0 * u0);
        assert!(1.0 + chi2 * u0 * u0 > 2.0);
        for (integrator, runs, spread) in uniform_runs(&operator, q0, 6.0) {
            assert!(
                spread < 1.0e-10,
                "{integrator:?}: the nodes parted by {spread:.2e}"
            );
            let errors = runs
                .iter()
                .map(|(h, series)| {
                    let reference = runge_kutta_samples(
                        field,
                        |r| omega0 * omega0 * r,
                        q0,
                        *h,
                        64,
                        series.len(),
                    );
                    let peak = reference.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
                    series
                        .iter()
                        .zip(&reference)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max)
                        / peak
                })
                .collect::<Vec<_>>();
            assert!(
                errors[0] < 1.0e-3,
                "{integrator:?}: {:.2e} from the ODE at the coarsest step",
                errors[0]
            );
            for pair in errors.windows(2) {
                assert!(
                    pair[0] / pair[1] > 3.8,
                    "{integrator:?}: halving the step divides the error by {:.2}, not four: \
                     {errors:?}",
                    pair[0] / pair[1]
                );
            }
        }
    }

    /// The frequency of the reflecting box's Neumann mode
    /// `cos(πm(x + 1)/2) cos(πn(y + 1)/2)` under `law` on a mesh of `edge`,
    /// from the zero crossings of the state's projection on it over eight
    /// periods: the mesh's other modes barely reach the projection.
    fn box_mode_frequency(law: crate::RestoringLaw, edge: f64, (m, n): (i32, i32)) -> f64 {
        let operator = restoring_operator(law, edge);
        let base = operator.base();
        let h = 0.3 * operator.maximum_time_step();
        let half = 0.5 * std::f64::consts::PI;
        let shape = |point: &Point2| {
            (half * f64::from(m) * (point.x + 1.0)).cos()
                * (half * f64::from(n) * (point.y + 1.0)).cos()
        };
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| mass * shape(point))
            .collect::<Vec<_>>();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(&operator, h, primary, complementary).unwrap();
        let projection = |state: &CanonicalTemporalWaveState| {
            state
                .primary_flux()
                .iter()
                .zip(base.node_points())
                .map(|(flux, point)| flux * shape(point))
                .sum::<f64>()
        };
        let mut crossings = Vec::new();
        let mut previous = projection(&state);
        while crossings.len() < 17 {
            state.step(&operator).unwrap();
            let current = projection(&state);
            if previous.signum() != current.signum() {
                crossings.push(state.time() - h + previous / (previous - current) * h);
            }
            previous = current;
        }
        16.0 * std::f64::consts::PI / (crossings[16] - crossings[0])
    }

    /// A spatial mode's frequency moves by exactly the cutoff,
    /// `ω_KG² − ω_linear² = ω₀²`, and meets the continuum's `√(k² + ω₀²)`
    /// (PH-16): the box's modes `(1, 0)`, `(1, 1)` and `(2, 1)`,
    /// `k² = (π/2)²(m² + n²)`, at an edge of 0.25 read their shifts 2e-10,
    /// 3e-8 and 7e-8 off and their frequencies 2e-7, 9e-7 and 8e-6. The
    /// oracle once summed `m + n`, which modes of index 0 and 1 cannot tell
    /// from `m² + n²` (VER-54 of the 2026-10-20 review).
    #[test]
    fn klein_gordon_adds_its_cutoff_to_a_modes_frequency() {
        let omega0 = 2.5;
        for (mode, bound) in [((1, 0), 2.0e-6), ((1, 1), 2.0e-6), ((2, 1), 2.0e-5)] {
            let k2 =
                (0.5 * std::f64::consts::PI).powi(2) * f64::from(mode.0 * mode.0 + mode.1 * mode.1);
            let linear = box_mode_frequency(klein_gordon(0.0), 0.25, mode);
            let shifted = box_mode_frequency(klein_gordon(omega0), 0.25, mode);
            let ratio = (shifted * shifted - linear * linear) / (omega0 * omega0);
            assert!(
                (ratio - 1.0).abs() < 1.0e-6,
                "{mode:?}: ω² moved by {ratio} ω₀²"
            );
            let continuum = (k2 + omega0 * omega0).sqrt();
            eprintln!(
                "{mode:?}: ω² moved by {ratio:.9} ω₀², {:+.1e} from the continuum",
                shifted / continuum - 1.0
            );
            assert!(
                (shifted / continuum - 1.0).abs() < bound,
                "{mode:?}: {shifted} against the continuum's {continuum}"
            );
        }
    }

    /// Both laws balance at second order, and a step and its inverse return
    /// the state, integrated field included.
    /// Each law balances at second order, and runs 40 steps out from a
    /// field displaced as far as it is nonlinear and 40 back to where it
    /// started, to roundoff of what it reached. Held to an absolute 1e-10 on
    /// a small field, sine-Gordon passed while the drift form read `V″` at
    /// the step's start and missed by 4e-10 a step (IV-07, 2026-11-02).
    #[test]
    fn restoring_media_balance_at_second_order_and_reverse() {
        for law in [klein_gordon(2.0), sine_gordon(2.0), phi4(4.0, 2.0)] {
            let operator = restoring_operator(law.clone(), 0.3);
            if !matches!(law, crate::RestoringLaw::Phi4 { .. }) {
                let forcing = CanonicalForcing::none(operator.base());
                nonlinear_balance_is_second_order(&operator, &forcing, 0.4, 0.5);
            }
            let displaced = operator
                .base()
                .node_points()
                .iter()
                .map(|point| 1.2 * (1.3 * point.x + 0.4).sin() * (0.9 * point.y).cos())
                .collect::<Vec<_>>();
            let start = resting_state(&operator, displaced);
            let h = start.time_step();
            let mut state = start.clone();
            for _ in 0..40 {
                state.step_by(&operator, h).unwrap();
            }
            let turn = state.clone();
            for _ in 0..40 {
                state.step_by(&operator, -h).unwrap();
            }
            let largest = |values: &[f64]| {
                values
                    .iter()
                    .fold(0.0_f64, |most, value| most.max(value.abs()))
            };
            let apart = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
            };
            let r = apart(state.integrated_field(), start.integrated_field())
                / largest(start.integrated_field());
            let q =
                apart(state.primary_flux(), start.primary_flux()) / largest(turn.primary_flux());
            eprintln!("{law:?}: r {r:.1e}, Q {q:.1e}");
            assert!(
                r < 1.0e-13 && q < 1.0e-13,
                "{law:?}: r {r:.1e}, Q {q:.1e} apart"
            );
        }
    }

    /// A sine-Gordon kink `4·atan(e^{γ(x − x₀)/ℓ})` across the box, with
    /// `ℓ = c/ω₀` and its velocity field, as the state it is.
    fn kink(
        operator: &CanonicalTemporalWaveOperator,
        length: f64,
        start: f64,
        speed: f64,
    ) -> CanonicalTemporalWaveState {
        let base = operator.base();
        let gamma = 1.0 / (1.0 - speed * speed).sqrt();
        let r = base
            .node_points()
            .iter()
            .map(|point| 4.0 * (gamma * (point.x - start) / length).exp().atan())
            .collect::<Vec<_>>();
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                let s = gamma * (point.x - start) / length;
                mass * (-speed * 2.0 * gamma / length / s.cosh())
            })
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&r).unwrap();
        CanonicalTemporalWaveState::new(
            operator,
            0.4 * operator.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap()
        .with_integrated_field(operator, r)
        .unwrap()
    }

    /// The kink's centre: across a 0→2π kink the box integrates
    /// `∫∫ r dA = 4π(1 − x_c)`, exact for a profile symmetric about it.
    fn kink_centre(
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
    ) -> f64 {
        let integral = state
            .integrated_field()
            .iter()
            .zip(operator.base().primary_mass())
            .map(|(r, mass)| r * mass)
            .sum::<f64>();
        1.0 - integral / (4.0 * std::f64::consts::PI)
    }

    fn steepest(state: &CanonicalTemporalWaveState) -> f64 {
        state
            .complementary_flux()
            .iter()
            .map(|flux| flux.norm())
            .fold(0.0, f64::max)
    }

    /// A kink at rest stays at rest; one launched at `v` runs at `v`,
    /// contracted by `γ`.
    #[test]
    fn a_sine_gordon_kink_holds_still_or_runs_at_its_launched_speed() {
        let omega0 = 4.0;
        let length = 1.0 / omega0;
        let operator = restoring_operator(sine_gordon(omega0), 0.08);
        let run = |speed: f64, start: f64, seconds: f64| {
            let mut state = kink(&operator, length, start, speed);
            let before = (kink_centre(&operator, &state), steepest(&state));
            let energy = state.energy(&operator).unwrap();
            let steps = (seconds / state.time_step()).round() as usize;
            for _ in 0..steps {
                state.step(&operator).unwrap();
            }
            let drift = (state.energy(&operator).unwrap() - energy).abs() / energy;
            assert!(drift < 1.0e-3, "energy moved by {drift:.2e}");
            (
                before,
                (kink_centre(&operator, &state), steepest(&state)),
                state.time(),
            )
        };
        let ((centre, rest_slope), (after, _), _) = run(0.0, 0.0, 1.0);
        assert!(centre.abs() < 1.0e-6, "the kink started at {centre}");
        assert!(after.abs() < 0.01, "a kink at rest moved to {after}");

        // A reflecting wall mirrors a kink into an antikink, and the two
        // attract: a kink near one wall is slowed, near the other sped up.
        // Measured on a path symmetric between them the pulls cancel, and the
        // launched speed is recovered (0.4990 of 0.5 at every mesh tried;
        // from −0.4 to 0 it reads 0.478 whatever the mesh).
        let speed = 0.5;
        let ((start, moving_slope), (end, _), time) = run(speed, -0.3, 1.2);
        let measured = (end - start) / time;
        assert!((measured - speed).abs() < 0.01, "ran at {measured}");
        let contraction = moving_slope / rest_slope;
        let gamma = 1.0 / (1.0 - speed * speed).sqrt();
        assert!(
            (contraction - gamma).abs() < 0.05 * gamma,
            "contracted by {contraction}"
        );
    }

    fn phi4(lambda: f64, bound: f64) -> crate::RestoringLaw {
        crate::RestoringLaw::Phi4 {
            lambda: ScalarField::constant(lambda),
            amplitude_bound: ScalarField::constant(bound),
        }
    }

    fn resting_state(
        operator: &CanonicalTemporalWaveOperator,
        r: Vec<f64>,
    ) -> CanonicalTemporalWaveState {
        let base = operator.base();
        let complementary = base.compatible_flux(&r).unwrap();
        CanonicalTemporalWaveState::new(
            operator,
            0.4 * operator.maximum_time_step(),
            vec![0.0; base.degrees_of_freedom()],
            complementary,
        )
        .unwrap()
        .with_integrated_field(operator, r)
        .unwrap()
    }

    /// φ⁴'s wells hold still exactly, its wall `tanh(x/(√2ℓ))`, `ℓ = c/√λ`,
    /// holds still, and a field set just off the unstable top falls into the
    /// two wells once a loss lets it settle.
    #[test]
    fn phi4_holds_its_wells_and_its_wall_and_breaks_symmetry() {
        let lambda: f64 = 16.0;
        let width = 2.0_f64.sqrt() / lambda.sqrt();
        // The bound only has to clear what the field reaches, √2 from the
        // top; it sets the curvature, and with it the step.
        let operator = restoring_operator(phi4(lambda, 1.6), 0.1);
        let count = operator.base().degrees_of_freedom();
        for well in [1.0, -1.0] {
            let mut state = resting_state(&operator, vec![well; count]);
            for _ in 0..50 {
                state.step(&operator).unwrap();
            }
            assert!(
                state
                    .integrated_field()
                    .iter()
                    .all(|r| (r - well).abs() < 1.0e-12)
            );
        }

        let wall = operator
            .base()
            .node_points()
            .iter()
            .map(|point| (point.x / width).tanh())
            .collect::<Vec<_>>();
        let mut state = resting_state(&operator, wall.clone());
        let energy = state.energy(&operator).unwrap();
        let steps = (1.0 / state.time_step()).round() as usize;
        for _ in 0..steps {
            state.step(&operator).unwrap();
        }
        let moved = state
            .integrated_field()
            .iter()
            .zip(&wall)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(moved < 0.02, "the wall moved by {moved}");
        let drift = (state.energy(&operator).unwrap() - energy).abs() / energy;
        assert!(drift < 1.0e-3, "energy moved by {drift:.2e}");

        // Just off the top, with a loss to settle into.
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = phi4(lambda, 1.6);
        set_primary_loss(
            &mut scene.materials[0],
            scene.physics,
            ScalarField::constant(2.0),
        );
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.15,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let lossy = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let forcing = CanonicalForcing::none(lossy.base());
        let settle = |seed: &dyn Fn(Point2) -> f64| {
            let noise = lossy
                .base()
                .node_points()
                .iter()
                .map(|point| 1.0e-3 * seed(*point))
                .collect::<Vec<_>>();
            let mut state = resting_state(&lossy, noise);
            let steps = (6.0 / state.time_step()).round() as usize;
            for _ in 0..steps {
                state.step_with_forcing(&lossy, &forcing).unwrap();
            }
            state
        };
        // The top stores `λ/4` per unit area, 16 over the box.
        let barrier = 0.25 * lambda * 4.0;
        // A seed of one sign falls wholly into that well.
        let state = settle(&|point| 1.0 + 0.5 * (7.0 * point.x + 3.0 * point.y).sin());
        let left = state.energy(&lossy).unwrap() / barrier;
        assert!(
            state.integrated_field().iter().all(|r| *r > 0.9),
            "not all in the +1 well"
        );
        assert!(left < 1.0e-3, "kept {left:.2e} of the barrier");
        // An antisymmetric one settles into one wall along x = 0, whose
        // tension is `σ = (2√2/3) c √λ`: `2σ` over the box's height.
        let state = settle(&|point| (0.5 * std::f64::consts::PI * point.x).sin());
        let tension = 2.0 * 2.0_f64.sqrt() / 3.0 * lambda.sqrt();
        let ratio = state.energy(&lossy).unwrap() / (2.0 * tension);
        assert!(state.integrated_field().iter().any(|r| *r > 0.9));
        assert!(state.integrated_field().iter().any(|r| *r < -0.9));
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "the wall holds {ratio:.3} of 2σ"
        );
    }

    /// The van der Pol node map is the exact flow of `Q̇ = −(β + kQ²)Q`,
    /// against a fine Runge-Kutta integration of the same equation.
    #[test]
    fn the_van_der_pol_node_map_is_its_ode_flow() {
        for (flux, beta, k) in [
            (0.3, -1.2, 4.0),
            (-0.8, -0.5, 2.0),
            (1.1, 0.7, 3.0),
            (0.4, 0.0, 5.0),
        ] {
            let duration = 0.37;
            let mut q: f64 = flux;
            let steps = 20_000;
            let h = duration / steps as f64;
            let f = |q: f64| -(beta + k * q * q) * q;
            for _ in 0..steps {
                let a = f(q);
                let b = f(q + 0.5 * h * a);
                let c = f(q + 0.5 * h * b);
                let d = f(q + h * c);
                q += h * (a + 2.0 * b + 2.0 * c + d) / 6.0;
            }
            let mapped = bernoulli_map(flux, beta, k, duration);
            assert!(
                (mapped - q).abs() < 1.0e-12,
                "{flux}, {beta}, {k}: {mapped} against {q}"
            );
        }
    }

    /// Beside a field law the van der Pol stage is second order in its
    /// length against a fine Runge-Kutta flow of `Q̇ = −(β + α u(Q)²) Q`
    /// through the node's own map, Kerr and saturable, below and above the
    /// limit cycle; a node on the cycle is a fixed point; and a linear map
    /// gives the linear stage. Over stages of 0.02, 0.01 and 0.005 each
    /// halving takes the error down 7.7-8.5 times, the local third order,
    /// except from far above the cycle under the defocusing law (a field of
    /// 1.4 against a cycle at 0.5, a rate of 8/s), where it is 6.2 then 7.0
    /// on its way there: 4e-6 of the flux at 0.005. At 0.2 the same start
    /// read 6.0 then 6.7 under Kerr: the secant moves within the stage.
    #[test]
    fn the_van_der_pol_stage_follows_a_field_law_at_second_order() {
        let laws = [
            FieldLawValues::Polynomial {
                chi1: 0.0,
                chi2: 0.8,
                amplitude_bound: None,
            },
            FieldLawValues::Saturable {
                chi: 6.0,
                saturation: 0.3,
            },
            FieldLawValues::Saturable {
                chi: -2.0,
                saturation: 0.5,
            },
        ];
        let (mass, beta, alpha) = (1.3, -1.2, 4.8);
        for law in laws {
            let terms = [ConstitutiveTerm {
                coefficient: mass,
                law,
            }];
            let field = |flux: f64| {
                signed_inverse(ConstitutiveSite::new(&terms), flux)
                    .map_err(|_| WaveError::InvalidState)
            };
            let flow = |flux: f64, duration: f64| {
                let steps = 20_000;
                let h = duration / steps as f64;
                let rate = |q: f64| {
                    let u = field(q).unwrap();
                    -(beta + alpha * u * u) * q
                };
                let mut q = flux;
                for _ in 0..steps {
                    let a = rate(q);
                    let b = rate(q + 0.5 * h * a);
                    let c = rate(q + 0.5 * h * b);
                    let d = rate(q + h * c);
                    q += h * (a + 2.0 * b + 2.0 * c + d) / 6.0;
                }
                q
            };
            for flux in [0.15, -0.9] {
                let errors = [0.02, 0.01, 0.005].map(|duration| {
                    (active_node_map(flux, beta, alpha, duration, field).unwrap()
                        - flow(flux, duration))
                    .abs()
                });
                // Second order in the stage: a local error of third.
                assert!(
                    errors[0] > 6.0 * errors[1] && errors[1] > 6.0 * errors[2],
                    "{law:?} from {flux}: {errors:?}"
                );
                assert!(errors[2] < 1.0e-5 * flux.abs(), "{law:?}: {errors:?}");
            }
            // The cycle: `u² = −β/α`, held by its forward map.
            let cycle = (-beta / alpha).sqrt();
            let site = ConstitutiveSite::new(&terms);
            let held = site.value(cycle);
            let mapped = active_node_map(held, beta, alpha, 0.2, field).unwrap();
            assert!(
                (mapped - held).abs() < 1.0e-13 * held,
                "{law:?}: {mapped} against {held}"
            );
        }
        let linear = |flux: f64| Ok(flux / mass);
        for flux in [0.15, -0.9] {
            let mapped = active_node_map(flux, beta, alpha, 0.2, linear).unwrap();
            let exact = bernoulli_map(flux, beta, alpha / (mass * mass), 0.2);
            assert!((mapped - exact).abs() < 1.0e-14, "{mapped} against {exact}");
        }
    }

    fn van_der_pol_operator(
        gain: f64,
        threshold: f64,
        omega0: f64,
    ) -> CanonicalTemporalWaveOperator {
        van_der_pol_operator_with(gain, threshold, omega0, FieldLaw::Linear)
    }

    /// [`van_der_pol_operator`] with `law` on the mass row.
    fn van_der_pol_operator_with(
        gain: f64,
        threshold: f64,
        omega0: f64,
        law: FieldLaw,
    ) -> CanonicalTemporalWaveOperator {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = law;
        scene.materials[0].restoring = klein_gordon(omega0);
        scene.materials[0].magnetic_loss = Some(crate::LossChannel {
            base_rate: ScalarField::constant(gain),
            law: DampingLaw {
                rate: crate::RateLaw::VanDerPol {
                    threshold: ScalarField::constant(threshold),
                    amplitude_bound: ScalarField::constant(10.0),
                },
                drive: TimeDrive::None,
                gate: None,
            },
        });
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.5,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap()
    }

    /// Beside Klein-Gordon the node equation is Rayleigh's form of van der
    /// Pol, `r̈ + γ₀(ṙ²/a² − 1)ṙ + ω₀²r = 0`: a small uniform field grows,
    /// and settles on the limit cycle whose rate amplitude is `2a/√3` for
    /// weak gain. The gain lane accounts for the energy it put in.
    #[test]
    fn van_der_pol_grows_to_its_limit_cycle() {
        let (gain, threshold, omega0) = (1.0, 0.5, 3.0);
        let operator = van_der_pol_operator(gain, threshold, omega0);
        let base = operator.base();
        let forcing = CanonicalForcing::none(base);
        let primary = base
            .primary_mass()
            .iter()
            .map(|mass| 1.0e-3 * mass)
            .collect();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state = CanonicalTemporalWaveState::new(
            &operator,
            0.2 * operator.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap();
        let start = state.energy(&operator).unwrap();
        let mut gained = 0.0;
        let mut peak: f64 = 0.0;
        let steps = (30.0 / state.time_step()).round() as usize;
        for step in 0..steps {
            let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
            gained += accounting.active_gain;
            // The last few periods only.
            if step > steps - (4.0 / state.time_step()) as usize {
                peak = peak.max((state.primary_flux()[0] / base.primary_mass()[0]).abs());
            }
        }
        let predicted = 2.0 * threshold / 3.0_f64.sqrt();
        assert!(
            (peak - predicted).abs() < 0.05 * predicted,
            "limit cycle at {peak} against {predicted}"
        );
        let change = state.energy(&operator).unwrap() - start;
        assert!(
            (change - gained).abs() < 1.0e-3 * change.abs(),
            "the gain lane holds {gained} of {change}"
        );
    }

    /// Beside a field law the gain saturates on the field itself. For a
    /// uniform field under Klein-Gordon, a weak gain settles where it does no
    /// work over a cycle, `⟨(1 − u²/a²) u P(u)⟩ = 0` for `u = U cos θ` with
    /// `P` the node's map: harmonic balance on the field. Reading the gain on
    /// `Q/m` instead would saturate it early, at the field where
    /// `P(u)/m = a·√(4/3)`-ish; both laws here put the measured cycle near the
    /// first prediction and well away from the second. The gain lane holds the
    /// energy it put in, and the splitting residual over the run falls about
    /// four times when the step halves.
    #[test]
    fn van_der_pol_beside_a_field_law_saturates_on_its_field() {
        let (gain, threshold, omega0) = (1.0, 0.5, 3.0);
        let laws = [
            (
                "kerr",
                FieldLaw::Polynomial {
                    chi1: ScalarField::constant(0.0),
                    chi2: ScalarField::constant(0.8),
                    amplitude_bound: None,
                },
                FieldLawValues::Polynomial {
                    chi1: 0.0,
                    chi2: 0.8,
                    amplitude_bound: None,
                },
            ),
            (
                "saturable",
                saturable_law(6.0, 0.3),
                FieldLawValues::Saturable {
                    chi: 6.0,
                    saturation: 0.3,
                },
            ),
        ];
        for (name, law, values) in laws {
            let operator = van_der_pol_operator_with(gain, threshold, omega0, law);
            assert!(operator.has_field_laws(), "{name}");
            let base = operator.base();
            let forcing = CanonicalForcing::none(base);
            let terms = [ConstitutiveTerm {
                coefficient: 1.0,
                law: values,
            }];
            let site = ConstitutiveSite::new(&terms);
            // `⟨(1 − u²/a²) u P(u)⟩` over a cycle of `u = U cos θ`, and its
            // root in `U`; `P` per unit mass. `on_flux` reads the gain on
            // `P(u)` rather than `u`.
            let balance = |amplitude: f64, on_flux: bool| {
                let samples = 720;
                (0..samples)
                    .map(|index| {
                        let u = amplitude
                            * (std::f64::consts::TAU * index as f64 / samples as f64).cos();
                        let p = site.value(u.abs()).copysign(u);
                        let seen = if on_flux { p } else { u };
                        (1.0 - seen * seen / (threshold * threshold)) * u * p
                    })
                    .sum::<f64>()
            };
            let root = |on_flux: bool| {
                let (mut low, mut high) = (1.0e-3, 3.0 * threshold);
                for _ in 0..80 {
                    let middle = 0.5 * (low + high);
                    if balance(middle, on_flux) > 0.0 {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                0.5 * (low + high)
            };
            let (predicted, on_flux) = (root(false), root(true));
            let run = |dt: f64, seconds: f64| {
                let primary = base
                    .primary_mass()
                    .iter()
                    .map(|mass| 1.0e-3 * mass)
                    .collect();
                let complementary =
                    vec![Point2::default(); base.complementary_degrees_of_freedom()];
                let mut state =
                    CanonicalTemporalWaveState::new(&operator, dt, primary, complementary).unwrap();
                let start = state.energy(&operator).unwrap();
                let (mut gained, mut residual, mut peak) = (0.0, 0.0, 0.0_f64);
                let steps = (seconds / dt).round() as usize;
                for step in 0..steps {
                    let accounting = state.step_with_forcing(&operator, &forcing).unwrap();
                    gained += accounting.active_gain;
                    residual += accounting.splitting_residual.abs();
                    if step > steps - (4.0 / dt) as usize {
                        let field = operator
                            .primary_field_at(state.primary_flux(), state.time(), state.runtime())
                            .unwrap();
                        peak = peak.max(field[0].abs());
                    }
                }
                let change = state.energy(&operator).unwrap() - start;
                (peak, gained, change, residual)
            };
            let dt = 0.2 * operator.maximum_time_step();
            let (peak, gained, change, _) = run(dt, 30.0);
            eprintln!("{name}: peak {peak:.4} predicted {predicted:.4} on flux {on_flux:.4}");
            assert!(
                (peak - predicted).abs() < 0.05 * predicted,
                "{name}: limit cycle at {peak} against {predicted}"
            );
            assert!(
                (peak - on_flux).abs() > 0.1 * predicted,
                "{name}: {peak} cannot tell the field's cycle {predicted} from {on_flux}"
            );
            assert!(
                (change - gained).abs() < 1.0e-3 * change.abs(),
                "{name}: the gain lane holds {gained} of {change}"
            );
            let (.., coarse) = run(dt, 6.0);
            let (.., fine) = run(0.5 * dt, 6.0);
            eprintln!("{name}: residual {coarse:.3e} -> {fine:.3e}");
            assert!(
                coarse > 3.0 * fine,
                "{name}: residual {coarse:.3e} then {fine:.3e}"
            );
        }
    }

    /// Van der Pol beside a pumped mass steps, its gain lane closing the
    /// balance with the pump's work. Any drive sends the passive rates
    /// through every contribution, and read at rest van der Pol's rate is
    /// its negative gain: until 3 October 2026 the first step failed with
    /// "formula produced an invalid value".
    #[test]
    fn van_der_pol_beside_a_pumped_mass_steps() {
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = klein_gordon(3.0);
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(1.1),
            phase_radians: ScalarField::constant(0.3),
        };
        scene.materials[0].magnetic_loss = Some(crate::LossChannel {
            base_rate: ScalarField::constant(1.0),
            law: DampingLaw {
                rate: crate::RateLaw::VanDerPol {
                    threshold: ScalarField::constant(0.5),
                    amplitude_bound: ScalarField::constant(10.0),
                },
                drive: TimeDrive::None,
                gate: None,
            },
        });
        let (_, _, operator) = generation(&scene, 0.5, 1);
        let base = operator.base();
        let primary = base.primary_mass().iter().map(|mass| 0.1 * mass).collect();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let dt = 0.2 * operator.maximum_time_step();
        let mut state =
            CanonicalTemporalWaveState::new(&operator, dt, primary, complementary).unwrap();
        let forcing = CanonicalForcing::none(base);
        let (mut gained, mut change, mut residual) = (0.0, 0.0, 0.0);
        for _ in 0..(2.0 / dt).round() as usize {
            let step = state.step_with_forcing(&operator, &forcing).unwrap();
            gained += step.active_gain;
            change += step.energy_change;
            residual += step.splitting_residual;
        }
        assert!(gained > 0.0, "{gained}");
        assert!(
            residual.abs() < 1.0e-3 * change.abs(),
            "{residual} of {change}"
        );
    }

    /// Gate O: the short-wave viscosity turns the mesh's ceiling from growing
    /// to decaying under a van der Pol gain, costs a smooth mode almost
    /// nothing, and leaves a uniform oscillation alone to roundoff: the
    /// reference's gradient guard drops a difference at the values' own
    /// roundoff, and the nodes drift apart by a few ulps over the run, which
    /// the viscosity then reads. It left the oscillation bit for bit alone
    /// while the guard had an absolute floor (NUM-12 of the 2026-10-20
    /// review), at this amplitude 1e3 times the values' roundoff.
    #[test]
    fn the_short_wave_viscosity_damps_the_mesh_ceiling_and_spares_long_waves() {
        // A threshold far above the field keeps the gain linear: `γ₀` on
        // every mode, so the energy grows at `γ₀` less the viscosity's `τλ`.
        let (gain, threshold, omega0) = (2.0, 100.0, 3.0);
        let operator = van_der_pol_operator(gain, threshold, omega0);
        assert!(!operator.short_wave_viscosity().is_empty());
        assert!(
            operator
                .short_wave_viscosity()
                .iter()
                .all(|value| *value > 0.0)
        );
        let mut bare = operator.clone();
        bare.short_wave.clear();
        bare.short_wave_samples.clear();
        let base = operator.base();
        let mass = base.primary_mass().to_vec();
        // `K u` through the operator's own drift and force.
        let stiffness = |field: &[f64]| {
            let mut flux = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            operator.drift_on(&mut flux, field, 1.0).unwrap();
            base.force(&flux).unwrap()
        };
        let normalized = |mut field: Vec<f64>| {
            let norm = field.iter().map(|value| value * value).sum::<f64>().sqrt();
            field.iter_mut().for_each(|value| *value /= norm);
            field
        };
        // The mesh's ceiling by power iteration on `M⁻¹K`.
        let mut ceiling = normalized(
            (0..mass.len())
                .map(|node| ((node * 7919) % 13) as f64 - 6.0)
                .collect(),
        );
        for _ in 0..400 {
            let next = stiffness(&ceiling)
                .iter()
                .zip(&mass)
                .map(|(force, mass)| force / mass)
                .collect();
            ceiling = normalized(next);
        }
        let points = base.node_points();
        let smooth = normalized(
            points
                .iter()
                .map(|point| (0.5 * std::f64::consts::PI * point.x).sin())
                .collect(),
        );
        let uniform = vec![1.0; mass.len()];
        let forcing = CanonicalForcing::none(base);
        let dt = 0.2 * operator.maximum_time_step();
        let steps = (1.0 / dt).round() as usize;
        let run = |operator: &CanonicalTemporalWaveOperator, field: &[f64]| {
            let primary = field
                .iter()
                .zip(&mass)
                .map(|(value, mass)| 1.0e-3 * value * mass)
                .collect();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let mut state =
                CanonicalTemporalWaveState::new(operator, dt, primary, complementary).unwrap();
            let start = state.energy(operator).unwrap();
            for _ in 0..steps {
                state.step_with_forcing(operator, &forcing).unwrap();
            }
            let growth = (state.energy(operator).unwrap() / start).ln() / (steps as f64 * dt);
            (growth, state)
        };
        let (bare_ceiling, _) = run(&bare, &ceiling);
        let (damped_ceiling, _) = run(&operator, &ceiling);
        assert!(
            bare_ceiling > 0.9 * gain && damped_ceiling < 0.0,
            "the ceiling's energy grows at {bare_ceiling:.3} bare and {damped_ceiling:.3} damped"
        );
        let (bare_smooth, _) = run(&bare, &smooth);
        let (damped_smooth, _) = run(&operator, &smooth);
        assert!(
            damped_smooth > 0.9 * bare_smooth,
            "a smooth mode grows at {damped_smooth:.3} against {bare_smooth:.3}"
        );
        let (_, bare_uniform) = run(&bare, &uniform);
        let (_, damped_uniform) = run(&operator, &uniform);
        let scale = bare_uniform
            .primary_flux()
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let apart = bare_uniform
            .primary_flux()
            .iter()
            .zip(damped_uniform.primary_flux())
            .map(|(bare, damped)| (bare - damped).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            apart <= 1.0e-14 * scale,
            "the uniform oscillation's flux moved by {apart:e} on {scale:e}"
        );
        // Neither run gives the uniform oscillation a gradient beyond the
        // roundoff the guard lets through.
        let gradient = bare_uniform
            .complementary_flux()
            .iter()
            .chain(damped_uniform.complementary_flux())
            .map(|flux| flux.norm())
            .fold(0.0_f64, f64::max);
        assert!(
            gradient <= 1.0e-12 * scale,
            "the uniform oscillation has a gradient of {gradient:e} on {scale:e}"
        );
    }

    /// The power-iterated ceiling of `M⁻¹K`, a smooth mode and a uniform
    /// field, each normalized, for the short-wave checks.
    fn short_wave_fields(operator: &CanonicalTemporalWaveOperator) -> [Vec<f64>; 3] {
        let base = operator.base();
        let mass = base.primary_mass().to_vec();
        let stiffness = |field: &[f64]| {
            let mut flux = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            operator.drift_on(&mut flux, field, 1.0).unwrap();
            base.force(&flux).unwrap()
        };
        let normalized = |mut field: Vec<f64>| {
            let norm = field.iter().map(|value| value * value).sum::<f64>().sqrt();
            field.iter_mut().for_each(|value| *value /= norm);
            field
        };
        let mut ceiling = normalized(
            (0..mass.len())
                .map(|node| ((node * 7919) % 13) as f64 - 6.0)
                .collect(),
        );
        for _ in 0..400 {
            let next = stiffness(&ceiling)
                .iter()
                .zip(&mass)
                .map(|(force, mass)| force / mass)
                .collect();
            ceiling = normalized(next);
        }
        let smooth = normalized(
            base.node_points()
                .iter()
                .map(|point| (0.5 * std::f64::consts::PI * point.x).sin())
                .collect(),
        );
        [ceiling, smooth, vec![1.0; mass.len()]]
    }

    /// Steps a field from rest in its flux for `seconds` and returns the
    /// state and the summed accounting.
    fn short_wave_run(
        operator: &CanonicalTemporalWaveOperator,
        field: &[f64],
        dt: f64,
        seconds: f64,
    ) -> (CanonicalTemporalWaveState, CanonicalTemporalStepAccounting) {
        short_wave_run_at(operator, field, dt, seconds, 1.0e-3)
    }

    /// [`short_wave_run`] from a flux `scale` times the field's at authored
    /// mass.
    fn short_wave_run_at(
        operator: &CanonicalTemporalWaveOperator,
        field: &[f64],
        dt: f64,
        seconds: f64,
        scale: f64,
    ) -> (CanonicalTemporalWaveState, CanonicalTemporalStepAccounting) {
        let base = operator.base();
        let primary = field
            .iter()
            .zip(base.primary_mass())
            .map(|(value, mass)| scale * value * mass)
            .collect();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(operator, dt, primary, complementary).unwrap();
        let forcing = CanonicalForcing::none(base);
        let mut total = CanonicalTemporalStepAccounting::default();
        for _ in 0..(seconds / dt).round() as usize {
            let step = state.step_with_forcing(operator, &forcing).unwrap();
            total.primary_loss += step.primary_loss;
            total.active_gain += step.active_gain;
            total.short_wave_loss += step.short_wave_loss;
            total.energy_change += step.energy_change;
            total.splitting_residual += step.splitting_residual;
        }
        (state, total)
    }

    /// An authored short-wave loss α damps the mesh's ceiling at about
    /// `α/(2h)` in amplitude, `α/h` in energy, where `G` bounds the element's
    /// eigenvalues from above; it costs a smooth mode little, leaves a
    /// uniform field bit for bit alone, and charges what it takes to a lane
    /// of its own that closes the balance.
    #[test]
    fn an_authored_short_wave_loss_damps_the_ceiling_and_spares_long_waves() {
        let alpha = 0.25;
        let mut scene = TopologyScene::default();
        scene.materials[0].short_wave_loss = alpha;
        assert!(scene.materials[0].valid());
        assert!(!scene.materials[0].time_invariant());
        let (_, _, operator) = generation(&scene, 0.5, 1);
        assert!(operator.short_wave_viscosity().iter().all(|tau| *tau > 0.0));
        let mut bare = operator.clone();
        bare.short_wave.clear();
        bare.short_wave_samples.clear();
        let h = operator.maximum_time_step();
        let dt = 0.2 * h;
        let [ceiling, smooth, uniform] = short_wave_fields(&operator);
        let rate = |operator: &CanonicalTemporalWaveOperator, field: &[f64]| {
            let start = short_wave_run(operator, field, dt, 0.0).0;
            let (state, total) = short_wave_run(operator, field, dt, 1.0);
            let start = start.energy(operator).unwrap();
            let end = state.energy(operator).unwrap();
            ((end / start).ln(), total, start)
        };
        let (bare_ceiling, ..) = rate(&bare, &ceiling);
        let (damped_ceiling, total, start) = rate(&operator, &ceiling);
        let full = alpha / h;
        // The bare step only breathes about its shadow energy.
        assert!(bare_ceiling.abs() < 1.0e-2, "{bare_ceiling}");
        assert!(
            damped_ceiling < -0.25 * full && damped_ceiling > -1.05 * full,
            "the ceiling's energy decays at {:.3}/s against α/h = {full:.3}/s",
            -damped_ceiling
        );
        // The lane holds what left the field, and the balance closes on it to
        // the step's own breathing about its conserved store, which the bare
        // run shows.
        let breathing = (bare_ceiling.abs() + 1.0e-6) * start;
        assert_eq!(total.active_gain, 0.0);
        assert_eq!(total.primary_loss, 0.0);
        assert!(
            (total.short_wave_loss + total.energy_change).abs() < breathing,
            "{total:?}"
        );
        assert!(total.splitting_residual.abs() < breathing, "{total:?}");
        // At edge 0.5 the smooth mode has about eight elements a wavelength,
        // and loses 0.3% of what the ceiling does: the ratio of their
        // eigenvalues.
        let (damped_smooth, ..) = rate(&operator, &smooth);
        assert!(
            damped_smooth > 0.01 * damped_ceiling,
            "a smooth mode decays at {:.4}/s against the ceiling's {:.3}/s",
            -damped_smooth,
            -damped_ceiling
        );
        let (bare_uniform, _) = short_wave_run(&bare, &uniform, dt, 1.0);
        let (damped_uniform, _) = short_wave_run(&operator, &uniform, dt, 1.0);
        assert_eq!(bare_uniform.primary_flux(), damped_uniform.primary_flux());
        assert_eq!(
            bare_uniform.complementary_flux(),
            damped_uniform.complementary_flux()
        );
    }

    /// Beside a field law the short-wave loss is the same viscosity, its
    /// energy counted through the law's own store and its cap seeing the
    /// effective mass and stiffness the law reaches. For focusing Kerr,
    /// saturable laws of both signs in the mass row, and Kerr and saturable
    /// laws in the kick's slot, from a ceiling field at a peak of 0.5, where
    /// the laws move their maps by tens of percent: the ceiling's energy
    /// decays at 0.36-0.70 of `α/h` (0.36 under the defocusing law, whose cap
    /// sees its lighter mass), a smooth mode at 0.3-0.5% of that, a uniform
    /// field not at all; the lane takes 94-98% of what was there, and the
    /// splitting residual is no larger than the undamped run's own. At the
    /// recommended step the damped ceiling falls below 1e-4 of its start in
    /// 10 s under every law, where undamped it ends at 0.6-3 times its start.
    #[test]
    fn a_short_wave_loss_composes_with_every_field_law() {
        type Author = fn(&mut Material);
        let laws: [(&str, Author); 5] = [
            ("kerr", |material| material.mass_law.field = kerr(0.8)),
            ("saturable", |material| {
                material.mass_law.field = saturable_law(6.0, 0.3)
            }),
            ("defocusing saturable", |material| {
                material.mass_law.field = saturable_law(-2.0, 0.5)
            }),
            ("kerr in the kick's slot", |material| {
                material.stiffness_law.field = kerr(20.0)
            }),
            ("saturable in the kick's slot", |material| {
                material.stiffness_law.field = saturable_law(6.0, 0.3)
            }),
        ];
        let alpha = 0.25;
        for (name, author) in laws {
            let mut scene = TopologyScene::default();
            author(&mut scene.materials[0]);
            scene.materials[0].short_wave_loss = alpha;
            let (_, _, operator) = generation(&scene, 0.5, 1);
            assert!(operator.has_field_laws(), "{name}");
            assert!(!operator.short_wave_viscosity().is_empty(), "{name}");
            let mut bare = operator.clone();
            bare.short_wave.clear();
            bare.short_wave_samples.clear();
            let h = operator.maximum_time_step();
            let dt = 0.2 * h;
            let [ceiling, smooth, uniform] = short_wave_fields(&operator);
            let scale_of =
                |field: &[f64]| 0.5 / field.iter().fold(0.0_f64, |peak, v| peak.max(v.abs()));
            let rate = |operator: &CanonicalTemporalWaveOperator, field: &[f64]| {
                let scale = scale_of(field);
                let start = short_wave_run_at(operator, field, dt, 0.0, scale).0;
                let (state, total) = short_wave_run_at(operator, field, dt, 1.0, scale);
                let start = start.energy(operator).unwrap();
                let end = state.energy(operator).unwrap();
                ((end / start).ln(), total, start)
            };
            let (bare_ceiling, bare_total, _) = rate(&bare, &ceiling);
            let (damped_ceiling, total, start) = rate(&operator, &ceiling);
            let full = alpha / h;
            assert!(bare_ceiling.abs() < 0.05, "{name}: {bare_ceiling}");
            assert!(
                damped_ceiling < -0.25 * full && damped_ceiling > -1.05 * full,
                "{name}: the ceiling's energy decays at {:.3}/s against α/h = {full:.3}/s",
                -damped_ceiling
            );
            assert!(total.short_wave_loss > 0.9 * start, "{name}: {total:?}");
            assert!(
                total.splitting_residual.abs() <= bare_total.splitting_residual.abs(),
                "{name}: {total:?} against {bare_total:?}"
            );
            let (damped_smooth, ..) = rate(&operator, &smooth);
            assert!(
                damped_smooth < 0.0 && damped_smooth > 0.01 * damped_ceiling,
                "{name}: a smooth mode decays at {:.4}/s against the ceiling's {:.3}/s",
                -damped_smooth,
                -damped_ceiling
            );
            let (bare_uniform, _) = short_wave_run_at(&bare, &uniform, dt, 1.0, 0.5);
            let (damped_uniform, _) = short_wave_run_at(&operator, &uniform, dt, 1.0, 0.5);
            assert_eq!(
                bare_uniform.primary_flux(),
                damped_uniform.primary_flux(),
                "{name}"
            );

            let step = operator.recommended_time_step();
            let mut state = short_wave_run_at(&operator, &ceiling, step, 0.0, scale_of(&ceiling)).0;
            let start = state.energy(&operator).unwrap();
            let forcing = CanonicalForcing::none(operator.base());
            for _ in 0..(10.0 / step) as usize {
                state.step_with_forcing(&operator, &forcing).unwrap();
            }
            let end = state.energy(&operator).unwrap();
            assert!(
                end < 1.0e-4 * start,
                "{name}: {end:.3e} of {start:.3e} left"
            );
        }
    }

    /// Beside van der Pol, the authored loss's energy is the gain lane's at
    /// active nodes and its own lane's elsewhere, and the balance closes over
    /// both, on a linear response and beside Kerr; past α = 1 the material is
    /// refused.
    #[test]
    fn a_short_wave_loss_beside_van_der_pol_splits_its_energy_by_node() {
        let mut scene = initial();
        scene.materials[0].restoring = klein_gordon(3.0);
        scene.materials[0].magnetic_loss = Some(crate::LossChannel {
            base_rate: ScalarField::constant(1.0),
            law: DampingLaw {
                rate: crate::RateLaw::VanDerPol {
                    threshold: ScalarField::constant(100.0),
                    amplitude_bound: ScalarField::constant(1000.0),
                },
                drive: TimeDrive::None,
                gate: None,
            },
        });
        let interior = RegionId(2);
        fill_hole(&mut scene, CurveId(1), interior);
        scene.materials.push(Material {
            id: crate::MaterialId(2),
            name: "interior".into(),
            short_wave_loss: 0.5,
            ..Material::default_medium()
        });
        scene.regions.push(Region {
            id: interior,
            material: crate::MaterialId(2),
            frame: MaterialFrame::world(),
        });
        // Beside Kerr on the van der Pol medium too, where both lanes read
        // each node's change through its own map.
        let mut kerr_scene = scene.clone();
        kerr_scene.materials[0].mass_law.field = kerr(0.8);
        for (name, scene) in [("linear", scene), ("kerr", kerr_scene)] {
            let (_, _, operator) = generation(&scene, 0.3, 1);
            assert!(operator.active_nodes.iter().any(|active| *active), "{name}");
            assert!(
                !operator.active_nodes.iter().all(|active| *active),
                "{name}"
            );
            let [ceiling, ..] = short_wave_fields(&operator);
            let dt = 0.2 * operator.maximum_time_step();
            let (_, total) = short_wave_run(&operator, &ceiling, dt, 0.5);
            // The inclusion's share, 9% here with 80 of its triangles, 14% on
            // the legacy mesh, which put 136 there.
            assert!(
                total.short_wave_loss > 0.05 * total.energy_change.abs(),
                "{name}: {total:?}"
            );
            assert!(total.active_gain < 0.0, "{name}: {total:?}");
            // The splitting's own second-order defect, as with van der Pol alone.
            assert!(
                total.splitting_residual.abs() < 1.0e-2 * total.energy_change.abs(),
                "{name}: {total:?}"
            );
        }

        let mut past = TopologyScene::default();
        past.materials[0].short_wave_loss = 1.5;
        assert!(!past.materials[0].valid());
    }

    /// Every oscillator medium beside every composition balances at second
    /// order: walls of both orders, prescribed data, a thin gap, loss and a
    /// source, with a pumped mass row and a Kerr row beside sine-Gordon.
    /// The restoring force enters the same kick as the gaps and the wall
    /// terms, and `r` drifts beside `b`, so nothing here is new code; this is
    /// what shows it composes.
    #[test]
    fn oscillator_media_balance_at_second_order_beside_each_composition() {
        crate::canonical_wave::under_each_wall_step(|_| {
            type Author = fn(&mut TopologyScene);
            let media: [(&str, Author); 5] = [
                ("klein-gordon", |scene| {
                    scene.materials[0].restoring = klein_gordon(2.0);
                }),
                ("sine-gordon", |scene| {
                    scene.materials[0].restoring = sine_gordon(3.0);
                }),
                ("pumped sine-gordon", |scene| {
                    scene.materials[0].restoring = sine_gordon(3.0);
                    scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3);
                }),
                ("kerr sine-gordon", |scene| {
                    scene.materials[0].restoring = sine_gordon(3.0);
                    scene.materials[0].mass_law.field = kerr(0.8);
                }),
                ("van der pol", |scene| {
                    scene.materials[0].restoring = klein_gordon(2.0);
                    scene.materials[0].magnetic_loss = Some(LossChannel {
                        base_rate: ScalarField::constant(0.8),
                        law: DampingLaw {
                            rate: RateLaw::VanDerPol {
                                threshold: ScalarField::constant(0.4),
                                amplitude_bound: ScalarField::constant(10.0),
                            },
                            drive: TimeDrive::None,
                            gate: None,
                        },
                    });
                }),
            ];
            let mut compositions = filter_compositions();
            compositions.push((
                "source",
                TopologyScene::default(),
                OuterBoundaryCondition::Reflecting,
            ));
            for (label, scene, condition) in compositions {
                for (medium, author) in &media {
                    // Van der Pol is the primary row's loss channel; the lossy
                    // composition already holds that row's loss.
                    if label == "loss" && *medium == "van der pol" {
                        continue;
                    }
                    let mut scene = scene.clone();
                    author(&mut scene);
                    let operator = filter_operator(&scene, condition);
                    assert!(operator.has_restoring(), "{label}, {medium}");
                    let base = operator.base();
                    let mut forcing = filter_forcing(label, base);
                    if label == "source" {
                        forcing
                            .push_source(
                                CanonicalSource::direct(
                                    base,
                                    base.primary_mass().to_vec(),
                                    TimeSignal::harmonic(0.0, 0.9, 1.7, 0.4),
                                )
                                .unwrap(),
                            )
                            .unwrap();
                    }
                    let (total, _) =
                        nonlinear_balance_is_second_order(&operator, &forcing, 0.3, 0.5);
                    let exchanged = match label {
                        "first-order wall" | "second-order wall" => total.boundary_loss,
                        "prescribed wall" => total.prescribed_exchange.abs(),
                        "pinned trace" => total.prescribed_exchange.abs().min(total.boundary_loss),
                        "loss" => total.primary_loss,
                        "source" => total.source_work.abs(),
                        _ => 1.0,
                    };
                    assert!(exchanged > 1e-5, "{label}, {medium}: {total:?}");
                    if *medium == "van der pol" {
                        assert!(total.active_gain.abs() > 1e-5, "{label}: {total:?}");
                    }
                }
            }
        });
    }

    /// A pulse is an increment of `u`, and `r = ∫u dt` is continuous in
    /// time, so a pulse leaves it where it was.
    #[test]
    fn a_pulse_leaves_the_integrated_field_where_it_was() {
        let operator = restoring_operator(sine_gordon(3.0), 0.3);
        let base = operator.base();
        let forcing = CanonicalForcing::none(base);
        let integrated = base
            .node_points()
            .iter()
            .map(|point| 1.2 * point.x)
            .collect::<Vec<_>>();
        let mut state =
            CanonicalTemporalWaveState::zero(&operator, 0.4 * operator.maximum_time_step())
                .unwrap()
                .with_integrated_field(&operator, integrated.clone())
                .unwrap();
        let increment = vec![0.5; base.degrees_of_freedom()];
        state
            .apply_primary_pulse(&operator, &forcing, &increment)
            .unwrap();
        assert_eq!(state.integrated_field(), integrated);
        for (flux, mass) in state.primary_flux().iter().zip(base.primary_mass()) {
            assert!((flux - 0.5 * mass).abs() < 1e-14);
        }
    }

    /// The largest gap between `b` and `ηC r`, which the step keeps without
    /// complementary loss and the filter now keeps too.
    fn integrated_mismatch(
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
    ) -> f64 {
        operator
            .base()
            .compatible_flux(state.integrated_field())
            .unwrap()
            .iter()
            .zip(state.complementary_flux())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0, f64::max)
    }

    /// A static kink and a φ⁴ wall balance `F(b) + R(r) = 0` with `F`
    /// nonzero, so the filter acts on the total force and moves `r` with
    /// `b`. Filtered at every cadence, each follows its unfiltered run, and
    /// `b = ηC r` holds through every event.
    ///
    /// A filter on `F` alone that left `r` where it was would part `b` from
    /// `ηC r` by 0.11 on this kink (1.4% of its steepest flux) within 5 s, and
    /// keep that offset; it also took 37% more energy over 20 s. The
    /// centre drifts the same with or without any filter: a kink midway
    /// between two reflecting walls is pulled equally by its two images, an
    /// unstable balance that grows about sixfold every 5 s.
    #[test]
    fn the_grid_filter_keeps_an_oscillator_equilibrium_and_b_equal_to_eta_c_r() {
        let omega0 = 4.0;
        let sine = restoring_operator(sine_gordon(omega0), 0.1);
        let lambda: f64 = 16.0;
        let width = 2.0_f64.sqrt() / lambda.sqrt();
        let quartic = restoring_operator(phi4(lambda, 1.6), 0.1);
        let wall = quartic
            .base()
            .node_points()
            .iter()
            .map(|point| (point.x / width).tanh())
            .collect::<Vec<_>>();
        let cases = [
            ("kink", &sine, kink(&sine, 1.0 / omega0, 0.0, 0.0)),
            ("wall", &quartic, resting_state(&quartic, wall)),
        ];
        for (label, operator, start) in cases {
            let energy = start.energy(operator).unwrap();
            let run = |strength: f64| {
                let mut state = start.clone();
                let mut removed = 0.0;
                let steps = (1.0 / state.time_step()).round() as usize;
                for step in 1..=steps {
                    state.step(operator).unwrap();
                    if step % crate::GRID_SCALE_FILTER_CADENCE as usize == 0 {
                        removed += state.apply_grid_filter(operator, strength).unwrap();
                        let mismatch = integrated_mismatch(operator, &state);
                        assert!(
                            mismatch < 1e-11 * steepest(&state),
                            "{label}, step {step}: {mismatch:e}"
                        );
                    }
                }
                (state, removed)
            };
            let (free, _) = run(0.0);
            let (filtered, removed) = run(1.0);
            assert!(removed > 0.0, "{label}");
            assert!(
                removed < 1e-4 * energy,
                "{label}: removed {removed:e} of {energy}"
            );
            let apart = filtered
                .integrated_field()
                .iter()
                .zip(free.integrated_field())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(apart < 5e-3, "{label}: the filtered run is {apart:e} away");
            if label == "kink" {
                // The discrete kink is not quite a discrete equilibrium: left
                // alone it drifts, 2.2e-6 over this second. What the filter
                // takes is what it sheds doing so, and that is spent by a
                // strength of one: at two it moves the kink by the same
                // 1.5e-8, under 1% of the drift. A filter that wore the
                // equilibrium down would grow with the strength instead.
                let drift = kink_centre(operator, &free) - kink_centre(operator, &start);
                let shift = kink_centre(operator, &filtered) - kink_centre(operator, &free);
                assert!(
                    shift.abs() < 0.01 * drift.abs(),
                    "the filter moved the kink by {shift:e} against its own drift {drift:e}"
                );
            }
        }
    }

    /// One generation of a scene: its mesh, its quadratic operator and its
    /// time-driven operator, for handoff tests that need all three.
    fn generation(
        scene: &TopologyScene,
        edge: f64,
        revision: u64,
    ) -> (Meshed, QuadraticWaveOperator, CanonicalTemporalWaveOperator) {
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            revision,
            MeshingOptions {
                target_edge_length: edge,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(scene),
            revision,
        )
        .unwrap();
        (mesh, quadratic, operator)
    }

    /// Hands a state to a new generation the way a topology transaction
    /// does, through [`CanonicalTemporalWaveState::handed_over`].
    fn hand_off(
        source: &(Meshed, QuadraticWaveOperator, CanonicalTemporalWaveOperator),
        state: &CanonicalTemporalWaveState,
        target: &(Meshed, QuadraticWaveOperator, CanonicalTemporalWaveOperator),
    ) -> (
        CanonicalTemporalWaveState,
        crate::CanonicalIntegratedFieldTransfer,
    ) {
        let same_mesh = std::ptr::eq(source, target);
        let interpolation = if same_mesh {
            crate::QuadraticTransferMap::identity_on_mesh(&source.0, &source.1, &target.1)
        } else {
            crate::QuadraticTransferMap::build(&source.0, &source.1, &target.0, &target.1)
        }
        .unwrap();
        let (source_base, target_base) = (source.2.base(), target.2.base());
        let primary =
            crate::CanonicalPrimaryTransferMap::prepare(&interpolation, source_base, target_base)
                .unwrap();
        let complementary = crate::CanonicalVectorTransferMap::prepare(
            &source.0,
            source_base,
            &target.0,
            target_base,
        )
        .unwrap();
        let thin_gap = crate::CanonicalThinGapHistoryTransferMap::prepare(
            source_base.thin_gap_samples(),
            target_base.thin_gap_samples(),
        )
        .unwrap();
        let outgoing = crate::CanonicalOutgoingHistoryTransferMap::prepare(
            &interpolation,
            source_base,
            target_base,
        )
        .unwrap()
        .normalized_matrix(source_base, target_base)
        .unwrap();
        let handoff = state
            .handed_over(
                &source.2,
                &target.2,
                &CanonicalForcing::none(target_base),
                crate::CanonicalHandoffMaps {
                    primary: &primary,
                    complementary: &complementary,
                    thin_gap: &thin_gap,
                    outgoing: &outgoing,
                },
                &vec![None; target_base.component_count()],
                state.time_step().min(0.4 * target.2.maximum_time_step()),
            )
            .unwrap();
        (handoff.state, handoff.integrated)
    }

    /// An identity handoff copies `r` exactly and the run goes on as if
    /// nothing had happened.
    #[test]
    fn an_identity_handoff_carries_the_integrated_field_exactly() {
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = sine_gordon(3.0);
        let generation = generation(&scene, 0.3, 1);
        let operator = &generation.2;
        let forcing = CanonicalForcing::none(operator.base());
        let (primary, complementary) = reference_fluxes(operator);
        let mut state = CanonicalTemporalWaveState::new(
            operator,
            0.4 * operator.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap();
        for _ in 0..30 {
            state.step_with_forcing(operator, &forcing).unwrap();
        }
        let (mut handed, transfer) = hand_off(&generation, &state, &generation);
        assert_eq!(transfer.exposed_nodes, 0);
        assert!(!transfer.discarded && !transfer.started_at_zero);
        assert_eq!(handed.integrated_field(), state.integrated_field());
        assert_eq!(
            handed.energy(operator).unwrap(),
            state.energy(operator).unwrap()
        );
        for _ in 0..20 {
            state.step_with_forcing(operator, &forcing).unwrap();
            handed.step_with_forcing(operator, &forcing).unwrap();
        }
        assert_eq!(handed.integrated_field(), state.integrated_field());
        assert_eq!(handed.primary_flux(), state.primary_flux());
    }

    fn pump_signature(frequency_hz: f64, phase_radians: f64) -> CanonicalDriveSignature {
        CanonicalDriveSignature::of(TimeDriveValues::ParametricPump {
            depth: 0.2,
            frequency_hz,
            phase_radians,
        })
        .unwrap()
    }

    fn runtime_layout(
        records: &[(u64, [Option<CanonicalDriveSignature>; 4])],
    ) -> CanonicalRuntimeLayout {
        let mut layout =
            CanonicalRuntimeLayout::with_materials(records.iter().map(|(id, _)| MaterialId(*id)));
        for (record, (_, drives)) in records.iter().enumerate() {
            for (lane, drive) in drives.iter().enumerate() {
                if let Some(drive) = drive {
                    layout.set_drive(record, lane, *drive).unwrap();
                }
            }
        }
        layout
    }

    /// Reported by the 2026-10-20 review (NUM-1): a lane's signature leaves
    /// its frequency out, so that a frequency edit keeps the carrier, and a
    /// handoff gave each lane the carrier of the first lane with its
    /// signature. Pumped on both rows at one phase and two frequencies, the
    /// stiffness row took the mass row's carrier at every handoff, its
    /// modulation jumping by 2π · 0.5 Hz · T, an inversion at T = 1 s; the
    /// device takes the host's mapping, so it jumped with it. Carried onto the
    /// same generation, every lane keeps the phase it had reached.
    #[test]
    fn a_handoff_keeps_each_pumped_rows_own_carrier() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.drive = pump(0.1, 1.0, 0.0);
        scene.materials[0].stiffness_law.drive = pump(0.1, 1.5, 0.0);
        let temporal = compile(&scene).unwrap();
        let runtime = temporal.initial_runtime();
        let time = 1.0;
        let carried = runtime.carried_onto(&temporal, &temporal, time).unwrap();
        let mut drives = [None; CanonicalMaterialDrive::COUNT];
        for sample in temporal
            .primary_coefficient_samples()
            .chain(temporal.complementary_coefficient_samples())
        {
            drives[sample.drive.index()] = Some(sample.law.drive);
        }
        let mut checked = 0;
        for (lane, drive) in drives.iter().enumerate() {
            let Some(drive) = *drive else {
                continue;
            };
            let before = runtime.records[0].drives[lane]
                .carrier_phase(drive, time)
                .unwrap();
            let after = carried.records[0].drives[lane]
                .carrier_phase(drive, time)
                .unwrap();
            let apart = (before - after).rem_euclid(std::f64::consts::TAU);
            assert!(
                apart.min(std::f64::consts::TAU - apart) < 1.0e-9,
                "lane {lane}: its carrier stood at {before} rad before the handoff and {after} after"
            );
            checked += 1;
        }
        assert_eq!(checked, 2, "both rows are pumped");
    }

    /// Reported by the 2026-10-20 review (NUM-13): the runtime layout named
    /// the two coefficient lanes only, so a loss channel's drive was carried
    /// by no handoff, and a frequency edit on an electric-loss pump restarted
    /// its carrier at the authored phase while a coefficient pump's ran on.
    /// Carried onto the edited generation, the loss lane keeps the phase it
    /// had reached, as the coefficient lanes do.
    #[test]
    fn a_handoff_keeps_a_loss_drives_carrier_across_a_frequency_edit() {
        let mut scene = TopologyScene {
            physics: PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Tm,
            },
            ..TopologyScene::default()
        };
        scene.materials[0].electric_loss = Some(LossChannel {
            base_rate: ScalarField::constant(0.4),
            law: crate::DampingLaw {
                rate: crate::RateLaw::Constant,
                drive: pump(0.25, 1.0, 0.0),
                gate: None,
            },
        });
        let source = compile(&scene).unwrap();
        let mut edited = scene.clone();
        edited.materials[0]
            .electric_loss
            .as_mut()
            .unwrap()
            .law
            .drive = pump(0.25, 2.5, 0.0);
        let target = compile(&edited).unwrap();
        let lane = CanonicalMaterialDrive::ElectricLoss;
        let drive_of = |operator: &CanonicalTemporalWaveOperator| {
            operator
                .primary_loss_samples()
                .find(|sample| sample.drive == Some(lane))
                .map(|sample| sample.law.drive)
                .expect("TM's primary loss is the electric channel")
        };
        let runtime = source.initial_runtime();
        let time = 1.0;
        let carried = runtime.carried_onto(&source, &target, time).unwrap();
        let before = runtime.records[0].drives[lane.index()]
            .carrier_phase(drive_of(&source), time)
            .unwrap();
        let after = carried.records[0].drives[lane.index()]
            .carrier_phase(drive_of(&target), time)
            .unwrap();
        let apart = (before - after).rem_euclid(std::f64::consts::TAU);
        assert!(
            apart.min(std::f64::consts::TAU - apart) < 1.0e-9,
            "the loss carrier stood at {before} rad before the edit and {after} after"
        );
    }

    /// The handoff's runtime rule: a record carries on from its material's,
    /// in whatever order the generations list them, and a lane keeps the
    /// carrier of the lane holding its drive; a frequency edit keeps the
    /// drive, a phase edit or a new kind does not, and a material new to the
    /// target carries nothing.
    #[test]
    fn a_handoff_carries_each_drive_from_the_lane_that_holds_it() {
        let crystal = CanonicalDriveSignature::of(TimeDriveValues::TimeCrystal {
            depth: 0.1,
            frequency_hz: 1.0,
            phase_radians: 0.3,
            sharpness: 1.0,
        })
        .unwrap();
        assert_eq!(pump_signature(1.0, 0.3), pump_signature(2.5, 0.3));
        assert_ne!(pump_signature(1.0, 0.3), pump_signature(1.0, 0.4));
        assert_ne!(pump_signature(1.0, 0.3), crystal);
        let source = runtime_layout(&[
            (
                1,
                [Some(pump_signature(1.0, 0.3)), Some(crystal), None, None],
            ),
            (4, [None, Some(pump_signature(1.0, 0.0)), None, None]),
        ]);

        // The same generation: every lane its own.
        let carries = source.carries_to(&source);
        assert_eq!(carries[0].source, Some(0));
        assert_eq!(carries[0].lanes, [Some(0), Some(1), None, None]);
        assert_eq!(carries[1].lanes, [None, Some(1), None, None]);

        // A skin change swaps the rows, the pump's frequency was edited, the
        // second material's phase was, and a third material is new.
        let target = runtime_layout(&[
            (2, [Some(pump_signature(1.0, 0.0)), None, None, None]),
            (4, [None, Some(pump_signature(1.0, 0.5)), None, None]),
            (
                1,
                [Some(crystal), Some(pump_signature(3.0, 0.3)), None, None],
            ),
        ]);
        let carries = source.carries_to(&target);
        assert_eq!(carries[0], CanonicalRuntimeCarry::default());
        assert_eq!(carries[1].source, Some(1));
        assert_eq!(carries[1].lanes, [None; 4]);
        assert_eq!(carries[2].source, Some(0));
        assert_eq!(carries[2].lanes, [Some(1), Some(0), None, None]);

        // A fixed generation holds no records.
        assert!(
            CanonicalRuntimeLayout::of(None)
                .unwrap()
                .records()
                .is_empty()
        );
        assert!(
            CanonicalRuntimeLayout::default()
                .carries_to(&target)
                .iter()
                .all(|carry| *carry == CanonicalRuntimeCarry::default())
        );
        let mut inconsistent = source.clone();
        assert!(
            inconsistent
                .set_drive(0, 0, pump_signature(1.0, 0.3))
                .is_ok()
        );
        assert!(inconsistent.set_drive(0, 0, crystal).is_err());
        assert!(inconsistent.set_drive(2, 0, crystal).is_err());
    }

    /// A generation without `r` hands a restoring target zero, which it
    /// reports; a target without a restoring law drops the source's `r`, and
    /// reports that.
    #[test]
    fn a_handoff_reports_an_integrated_field_started_or_dropped() {
        let linear = generation(&TopologyScene::default(), 0.3, 1);
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = klein_gordon(2.0);
        let oscillator = generation(&scene, 0.25, 2);
        let (primary, complementary) = reference_fluxes(&linear.2);
        let state = CanonicalTemporalWaveState::new(
            &linear.2,
            0.4 * oscillator.2.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap();
        let (handed, transfer) = hand_off(&linear, &state, &oscillator);
        assert!(transfer.started_at_zero && !transfer.discarded);
        assert!(handed.integrated_field().iter().all(|r| *r == 0.0));
        assert_eq!(
            handed.integrated_field().len(),
            oscillator.2.base().degrees_of_freedom()
        );

        let mut moved = handed.clone();
        for _ in 0..10 {
            moved.step(&oscillator.2).unwrap();
        }
        assert!(moved.integrated_field().iter().any(|r| *r != 0.0));
        let (back, transfer) = hand_off(&oscillator, &moved, &linear);
        assert!(transfer.discarded && !transfer.started_at_zero);
        assert!(transfer.field.is_empty() && back.integrated_field().is_empty());
    }

    /// Across a remesh a kink at rest stays at rest and one in flight keeps
    /// its speed: `r` is interpolated, `b` reconstructed and `Q` conserved,
    /// and the three agree to the new mesh's interpolation error.
    #[test]
    fn a_kink_crosses_a_remesh_at_rest_or_at_its_speed() {
        let omega0 = 4.0;
        let length = 1.0 / omega0;
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = sine_gordon(omega0);
        let coarse = generation(&scene, 0.1, 1);
        let fine = generation(&scene, 0.07, 2);
        let seconds = |state: &CanonicalTemporalWaveState, time: f64| {
            (time / state.time_step()).round() as usize
        };
        // Both run 1.2 s, handed over at 0.4 s: the moving kink on the path
        // symmetric between the walls, as without a handoff.
        for speed in [0.0, 0.5] {
            let start = if speed == 0.0 { 0.0 } else { -0.3 };
            let mut state = kink(&coarse.2, length, start, speed);
            let centre = kink_centre(&coarse.2, &state);
            assert!(centre.abs() < 1e-6 || speed != 0.0);
            for _ in 0..seconds(&state, 0.4) {
                state.step(&coarse.2).unwrap();
            }
            let before = (
                kink_centre(&coarse.2, &state),
                state.energy(&coarse.2).unwrap(),
                state.time(),
            );
            let (mut handed, transfer) = hand_off(&coarse, &state, &fine);
            assert_eq!(transfer.exposed_nodes, 0);
            let after = (
                kink_centre(&fine.2, &handed),
                handed.energy(&fine.2).unwrap(),
            );
            let mismatch = integrated_mismatch(&fine.2, &handed) / steepest(&handed);
            for _ in 0..seconds(&handed, 0.8) {
                handed.step(&fine.2).unwrap();
            }
            let end = kink_centre(&fine.2, &handed);
            let measured = (end - centre) / handed.time();
            assert!(
                (after.0 - before.0).abs() < 1e-6,
                "the handoff moved the kink from {} to {}",
                before.0,
                after.0
            );
            let energy = (after.1 - before.1).abs() / before.1;
            assert!(
                energy < 1e-4,
                "the handoff moved the energy by {energy:.2e}"
            );
            // Interpolating `r` and reconstructing `b` err differently, and
            // the step keeps whatever offset they leave (3–4% of the
            // steepest flux here; the log has the comparison).
            assert!(mismatch < 0.1, "b and ηC r disagree by {mismatch:.2e}");
            assert!(
                (measured - speed).abs() < 0.01,
                "ran at {measured} after the handoff"
            );
        }
    }

    /// An oscillator state one step on, as the estimator is handed it.
    fn oscillator_snapshot(
        condition: OuterBoundaryCondition,
    ) -> (
        Meshed,
        CanonicalTemporalWaveOperator,
        CanonicalTemporalWaveState,
        CanonicalIndicatorSnapshot,
    ) {
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = sine_gordon(3.0);
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let mut stripped = scene.clone();
        stripped.materials[0].restoring = crate::RestoringLaw::None;
        let quadratic = assembled(&mesh, &stripped, condition).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let (primary, complementary) = reference_fluxes(&operator);
        let integrated = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 1.2 * (0.7 * point.x + 0.5 * point.y).cos())
            .collect();
        let state = CanonicalTemporalWaveState::new(
            &operator,
            0.4 * operator.maximum_time_step(),
            primary,
            complementary,
        )
        .unwrap()
        .with_integrated_field(&operator, integrated)
        .unwrap();
        let mut next = state.clone();
        next.step(&operator).unwrap();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: mesh.mesh_revision,
            primary_flux: next.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: next.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            auxiliary: next.outgoing_pole_currents().to_vec(),
            previous_auxiliary: state.outgoing_pole_currents().to_vec(),
            integrated_field: next.integrated_field().to_vec(),
            previous_integrated_field: state.integrated_field().to_vec(),
            time: next.time(),
            time_step: next.time_step(),
        };
        (mesh, operator, next, snapshot)
    }

    /// The estimate on an oscillator medium splits the solver's whole store,
    /// restoring potential included, and checks the outgoing trace's kick
    /// against the force it was stepped with: leave `R(r)` out and the trace
    /// residual is the restoring force itself.
    #[test]
    fn the_oscillator_estimate_splits_the_store_and_charges_the_trace_its_own_force() {
        let (mesh, operator, state, snapshot) =
            oscillator_snapshot(OuterBoundaryCondition::Reflecting);
        let forcing = CanonicalForcing::none(operator.base());
        let runtime = operator.initial_runtime();
        let estimate = canonical_temporal_indicator_supplement(
            &mesh, &operator, &forcing, &snapshot, &runtime, 1.0,
        )
        .unwrap();
        let stored = state.energy(&operator).unwrap();
        let split = estimate.element_energy.iter().sum::<f64>();
        assert!(
            (split - stored).abs() <= 1e-12 * stored,
            "{split} against {stored}"
        );

        // A snapshot that leaves out `r`, or holds the wrong length, is
        // refused rather than estimated without the store.
        let mut short = snapshot.clone();
        short.integrated_field.clear();
        short.previous_integrated_field.clear();
        assert!(
            canonical_temporal_indicator_supplement(
                &mesh, &operator, &forcing, &short, &runtime, 1.0
            )
            .is_err()
        );

        let (mesh, operator, _, snapshot) =
            oscillator_snapshot(OuterBoundaryCondition::SecondOrderOutgoing);
        let forcing = CanonicalForcing::none(operator.base());
        let consistent = canonical_temporal_indicator_supplement(
            &mesh, &operator, &forcing, &snapshot, &runtime, 1.0,
        )
        .unwrap()
        .outgoing_contribution;
        let mut blind = snapshot.clone();
        blind.integrated_field.iter_mut().for_each(|r| *r = 0.0);
        blind
            .previous_integrated_field
            .iter_mut()
            .for_each(|r| *r = 0.0);
        let without = canonical_temporal_indicator_supplement(
            &mesh, &operator, &forcing, &blind, &runtime, 1.0,
        )
        .unwrap()
        .outgoing_contribution;
        // Measured 2.7e-7 against 6.9e-4.
        assert!(
            without > 500.0 * consistent,
            "trace residual {consistent:e} with the force, {without:e} without"
        );
    }

    /// Loss is in the estimate, and the drift defect is not charged for it.
    /// A complementary loss contracts `b` by `e^{−γh}` over a step, a defect
    /// of order `γh` against the drift's own third-order one; taking the
    /// step's two half maps out leaves the lossless defect. The emitter's
    /// medium: van der Pol gain on the primary row beside Klein-Gordon, from
    /// the same smooth state.
    #[test]
    fn the_drift_defect_takes_the_loss_out() {
        let drift = |complementary_rate: f64| {
            let mut scene = TopologyScene::default();
            scene.materials[0].restoring = klein_gordon(3.0);
            scene.materials[0].magnetic_loss = Some(crate::LossChannel {
                base_rate: ScalarField::constant(4.0),
                law: DampingLaw {
                    rate: crate::RateLaw::VanDerPol {
                        threshold: ScalarField::constant(0.05),
                        amplitude_bound: ScalarField::constant(10.0),
                    },
                    drive: TimeDrive::None,
                    gate: None,
                },
            });
            if complementary_rate > 0.0 {
                scene.materials[0].electric_loss = Some(crate::LossChannel {
                    base_rate: ScalarField::constant(complementary_rate),
                    law: DampingLaw {
                        rate: crate::RateLaw::Constant,
                        drive: TimeDrive::None,
                        gate: None,
                    },
                });
            }
            let mut base_scene = scene.clone();
            strip_temporal_laws(&mut base_scene.materials);
            let mesh = meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.3,
                    ..MeshingOptions::default()
                },
            )
            .unwrap();
            let quadratic =
                assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let time_step = 0.25 * operator.maximum_time_step();
            let mut state = rate_test_state(&operator, time_step, false);
            let previous = state.clone();
            state.step(&operator).unwrap();
            let snapshot = CanonicalIndicatorSnapshot {
                mesh_revision: mesh.mesh_revision,
                primary_flux: state.primary_flux().to_vec(),
                previous_primary_flux: previous.primary_flux().to_vec(),
                complementary_flux: state.complementary_flux().to_vec(),
                previous_complementary_flux: previous.complementary_flux().to_vec(),
                auxiliary: vec![],
                previous_auxiliary: vec![],
                integrated_field: state.integrated_field().to_vec(),
                previous_integrated_field: previous.integrated_field().to_vec(),
                time: state.time(),
                time_step,
            };
            let supplement = canonical_temporal_indicator_supplement(
                &mesh,
                &operator,
                &CanonicalForcing::none(operator.base()),
                &snapshot,
                state.runtime(),
                0.0,
            )
            .unwrap();
            let (stored, _) = operator
                .complementary_energy_and_rate(
                    state.complementary_flux(),
                    state.time(),
                    state.runtime(),
                )
                .unwrap();
            (supplement.drift_contribution, stored, time_step)
        };
        let rate = 5.0;
        let (lossless, _, _) = drift(0.0);
        let (lossy, stored, time_step) = drift(rate);
        // What the defect would read with the contraction left in. Measured,
        // the lossy defect is 0.93 of the lossless one and 1.3e-3 of this:
        // at this gain the drift's own second-order proxy error is large.
        let charged = (rate * time_step).powi(2) * stored;
        assert!(
            lossy < 1.0e-2 * charged && lossy < 2.0 * lossless,
            "the lossy drift defect {lossy:.3e} against the lossless {lossless:.3e} and \
             the contraction's {charged:.3e}"
        );
    }

    /// Gate O: over every face an oscillator state's area readout is the
    /// solver's whole energy, the restoring store included, at a junction of
    /// two materials carrying different laws.
    #[test]
    fn an_oscillator_area_probe_over_every_face_reports_the_solver_energy() {
        let mut scene = initial();
        scene.materials[0].restoring = sine_gordon(3.0);
        let interior = RegionId(2);
        fill_hole(&mut scene, CurveId(1), interior);
        scene.materials.push(Material {
            id: crate::MaterialId(2),
            name: "interior".into(),
            restoring: klein_gordon(2.0),
            ..Material::default_medium()
        });
        scene.regions.push(Region {
            id: interior,
            material: crate::MaterialId(2),
            frame: MaterialFrame::world(),
        });
        let (mesh, quadratic, operator) = generation(&scene, 0.3, 1);
        let base_scene = {
            let mut base = scene.clone();
            strip_temporal_laws(&mut base.materials);
            base
        };
        let runtime = operator.initial_runtime();
        let (primary, complementary) = reference_fluxes(&operator);
        let integrated = operator
            .base()
            .node_points()
            .iter()
            .map(|point| 1.2 * (0.7 * point.x + 0.5 * point.y).cos())
            .collect::<Vec<_>>();
        let state = CanonicalTemporalWaveState::new(
            &operator,
            0.4 * operator.maximum_time_step(),
            primary.clone(),
            complementary.clone(),
        )
        .unwrap()
        .with_integrated_field(&operator, integrated.clone())
        .unwrap();
        let expected = state.energy(&operator).unwrap();
        let mut total = 0.0;
        for region in &base_scene.regions {
            let stencil = QuadraticAreaStencil::build_topology(
                &mesh,
                &quadratic,
                &mesh.plan,
                TopologyWaveModel::from_topology_scene(&base_scene),
                crate::AreaProbeShape::Region(region.id),
            )
            .unwrap();
            total += sample_temporal_canonical_area(
                &stencil,
                &operator,
                &primary,
                &complementary,
                &integrated,
                0.0,
                &runtime,
            )
            .unwrap()
            .total_energy;
        }
        assert!(
            (total - expected).abs() < 1.0e-9 * expected,
            "the faces summed to {total} against the solver's {expected}"
        );
        let without = operator
            .energy_at(&primary, &complementary, 0.0, &runtime)
            .unwrap();
        assert!(
            relative_gap(expected, without) > 0.1,
            "the store must matter"
        );
    }

    /// A state on any generation: a displacement carrier, a compatible
    /// complementary flux and, beside a restoring law, an integrated field.
    /// A uniform one has no gradient anywhere.
    fn rate_test_state(
        operator: &CanonicalTemporalWaveOperator,
        time_step: f64,
        uniform: bool,
    ) -> CanonicalTemporalWaveState {
        let base = operator.base();
        let carrier = |point: &Point2| {
            if uniform {
                1.0
            } else {
                (1.4 * point.x - 0.9 * point.y).sin() + 0.4
            }
        };
        let primary = base
            .primary_mass()
            .iter()
            .zip(base.node_points())
            .map(|(mass, point)| 0.1 * mass * carrier(point))
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| {
                if uniform {
                    0.03
                } else {
                    0.06 * (0.8 * point.x + 1.2 * point.y).cos()
                }
            })
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let state =
            CanonicalTemporalWaveState::new(operator, time_step, primary, complementary).unwrap();
        if operator.has_restoring() {
            state.with_integrated_field(operator, potential).unwrap()
        } else {
            state
        }
    }

    /// The physical field of a state, a pinned node reading its signal.
    fn pinned_field(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        state: &CanonicalTemporalWaveState,
    ) -> Vec<f64> {
        let mut field = operator
            .primary_field_at(state.primary_flux(), state.time(), state.runtime())
            .unwrap();
        for (value, signal) in field.iter_mut().zip(forcing.prescribed()) {
            if let Some(signal) = signal {
                *value = signal.value(state.time());
            }
        }
        field
    }

    /// The rate at the state `steps` steps of `time_step` in, against the
    /// centred difference of the trajectory through it, relative to the
    /// largest rate.
    fn rate_against_trajectory(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        time_step: f64,
        steps: usize,
        uniform: bool,
    ) -> f64 {
        let mut state = rate_test_state(operator, time_step, uniform);
        for _ in 1..steps {
            state.step_with_forcing(operator, forcing).unwrap();
        }
        let before = pinned_field(operator, forcing, &state);
        state.step_with_forcing(operator, forcing).unwrap();
        let auxiliary = state
            .thin_gap_jump()
            .iter()
            .chain(state.outgoing_pole_currents())
            .copied()
            .collect::<Vec<_>>();
        let snapshot = CanonicalIndicatorSnapshot {
            mesh_revision: operator.base().generation().mesh_revision,
            primary_flux: state.primary_flux().to_vec(),
            previous_primary_flux: state.primary_flux().to_vec(),
            complementary_flux: state.complementary_flux().to_vec(),
            previous_complementary_flux: state.complementary_flux().to_vec(),
            previous_auxiliary: auxiliary.clone(),
            auxiliary,
            integrated_field: state.integrated_field().to_vec(),
            previous_integrated_field: state.integrated_field().to_vec(),
            time: state.time(),
            time_step,
        };
        let rate =
            canonical_temporal_primary_rate(operator, forcing, &snapshot, state.runtime()).unwrap();
        state.step_with_forcing(operator, forcing).unwrap();
        let after = pinned_field(operator, forcing, &state);
        let scale = rate
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        assert!(scale > 0.0);
        rate.iter()
            .zip(after.iter().zip(&before))
            .map(|(rate, (after, before))| (rate - (after - before) / (2.0 * time_step)).abs())
            .fold(0.0_f64, f64::max)
            / scale
    }

    /// The balance-form rate is the derivative of the trajectory the step
    /// takes, to second order, on every composition the step runs: halving
    /// the step divides the gap to the centred difference by four.
    ///
    /// That includes the short-wave viscosity. It used to be read once on the
    /// drift's midpoint field and applied after the second kick, forward Euler
    /// in its own subflow, and a self-oscillating medium with a gradient
    /// closed at first order (the gap halved with each halving). The step now
    /// splits it about the core in two halves that are second order together,
    /// and the gradient cases close at second order with the rest. The pumped
    /// short-wave loss reads 2.7 the old way and holds the stress's map to
    /// each half's instant. On the second-order wall the wall's own terms
    /// dominate the gap and it reads 4.0 either way: that case keeps the
    /// halves off the trace nodes, it does not measure the order.
    #[test]
    fn the_temporal_rate_is_the_trajectorys_own_derivative() {
        crate::canonical_wave::under_each_wall_step(|_| {
            let mut pumped = TopologyScene::default();
            pumped.materials[0].mass_law.drive = pump(0.3, 0.9, 0.2);
            let mut stiffness_pumped = TopologyScene::default();
            stiffness_pumped.materials[0].stiffness_law.drive = pump(0.25, 0.7, -0.3);
            let mut lossy_pumped = pumped.clone();
            set_primary_loss(
                &mut lossy_pumped.materials[0],
                lossy_pumped.physics,
                ScalarField::constant(0.45),
            );
            let mut kerr_medium = TopologyScene::default();
            kerr_medium.materials[0].mass_law.field = kerr(0.8);
            kerr_medium.materials[0].stiffness_law.field = kerr(20.0);
            let mut kerr_pumped = kerr_medium.clone();
            kerr_pumped.materials[0].mass_law.drive = pump(0.3, 0.9, 0.2);
            let (_, mut gapped, _) = filter_compositions().remove(3);
            gapped.materials[0].mass_law.drive = pump(0.3, 0.9, 0.2);
            let mut short_wave = TopologyScene::default();
            short_wave.materials[0].short_wave_loss = 1.0;
            let mut short_wave_pumped = short_wave.clone();
            short_wave_pumped.materials[0].stiffness_law.drive = pump(0.25, 0.7, -0.3);
            // Label, generation, prescribed wall, uniform state, least ratio.
            let cases = [
                (
                    "pumped mass, first-order wall",
                    walled(OuterBoundaryCondition::FirstOrderOutgoing, &pumped),
                    false,
                    false,
                    3.5,
                ),
                (
                    "pumped stiffness, second-order wall",
                    walled(
                        OuterBoundaryCondition::SecondOrderOutgoing,
                        &stiffness_pumped,
                    ),
                    false,
                    false,
                    3.5,
                ),
                (
                    "pumped mass, loss, prescribed wall",
                    walled(OuterBoundaryCondition::Reflecting, &lossy_pumped),
                    true,
                    false,
                    3.5,
                ),
                (
                    "Kerr, first-order wall",
                    walled(OuterBoundaryCondition::FirstOrderOutgoing, &kerr_medium),
                    false,
                    false,
                    3.5,
                ),
                (
                    "Kerr, second-order wall",
                    walled(OuterBoundaryCondition::SecondOrderOutgoing, &kerr_medium),
                    false,
                    false,
                    3.5,
                ),
                (
                    "pumped Kerr",
                    walled(OuterBoundaryCondition::Reflecting, &kerr_pumped),
                    false,
                    false,
                    3.5,
                ),
                (
                    "pumped mass, thin gap",
                    walled(OuterBoundaryCondition::Reflecting, &gapped),
                    false,
                    false,
                    3.5,
                ),
                (
                    "Klein-Gordon",
                    restoring_operator(klein_gordon(3.0), 0.3),
                    false,
                    false,
                    3.5,
                ),
                (
                    "van der Pol, uniform",
                    van_der_pol_operator(4.0, 0.05, 3.0),
                    false,
                    true,
                    3.5,
                ),
                (
                    "van der Pol, with a gradient",
                    van_der_pol_operator(4.0, 0.05, 3.0),
                    false,
                    false,
                    3.5,
                ),
                // NUM-3 of the 2026-10-20 review: the rate's van der Pol loss
                // took the field as Q/m, where the step reads the node's own
                // field through the Kerr law.
                (
                    "van der Pol beside Kerr",
                    van_der_pol_operator_with(4.0, 0.05, 3.0, kerr(0.8)),
                    false,
                    false,
                    3.5,
                ),
                (
                    "short-wave loss, second-order wall",
                    walled(OuterBoundaryCondition::SecondOrderOutgoing, &short_wave),
                    false,
                    false,
                    3.5,
                ),
                (
                    "short-wave loss, pumped stiffness, prescribed wall",
                    walled(OuterBoundaryCondition::Reflecting, &short_wave_pumped),
                    true,
                    false,
                    3.5,
                ),
            ];
            for (label, operator, prescribed, uniform, least_ratio) in cases {
                let forcing = if prescribed {
                    let signals = operator
                        .base()
                        .node_points()
                        .iter()
                        .map(|point| {
                            (point.x < -0.999).then_some(TimeSignal::Harmonic {
                                offset: 0.02,
                                amplitude: 0.05,
                                frequency_hz: 0.8,
                                phase_radians: 0.4,
                            })
                        })
                        .collect::<Vec<_>>();
                    CanonicalForcing::from_prescribed(operator.base(), signals).unwrap()
                } else {
                    CanonicalForcing::none(operator.base())
                };
                let time_step = 0.25 * operator.maximum_time_step();
                let coarse = rate_against_trajectory(&operator, &forcing, time_step, 2, uniform);
                let fine =
                    rate_against_trajectory(&operator, &forcing, 0.5 * time_step, 4, uniform);
                println!(
                    "{label}: {coarse:.3e} then {fine:.3e}, ratio {:.2}",
                    coarse / fine
                );
                assert!(
                    fine < 0.025 && coarse / fine > least_ratio,
                    "{label}: the rate missed the trajectory by {coarse:.3e}, then {fine:.3e}"
                );
            }
        });
    }

    /// The wall flux is the outward `σ·n` of the flux the direct state holds,
    /// in every skin: a quadratic integrated field on a uniform medium reads
    /// its flux's normal component on each of the box's four walls, at each
    /// Gauss point's own place counted from the face's lower-indexed vertex,
    /// the flux varying along the wall.
    #[test]
    fn the_wall_flux_is_the_outward_normal_flux() {
        for physics in [
            PhysicsModel::Mechanical,
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Tm,
            },
            PhysicsModel::Electromagnetic {
                polarization: ElectromagneticPolarization::Te,
            },
        ] {
            let mut scene = TopologyScene {
                physics,
                ..TopologyScene::default()
            };
            scene.materials[0].mass_law.drive = pump(0.2, 0.9, 0.0);
            let mut base_scene = scene.clone();
            strip_temporal_laws(&mut base_scene.materials);
            let mesh = meshed(
                &base_scene,
                1,
                MeshingOptions {
                    target_edge_length: 0.4,
                    ..MeshingOptions::default()
                },
            )
            .unwrap();
            let quadratic =
                assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &quadratic,
                TopologyWaveModel::from_topology_scene(&scene),
                1,
            )
            .unwrap();
            let base = operator.base();
            let potential = base
                .node_points()
                .iter()
                .map(|point| {
                    0.3 * point.x + 0.1 * point.y + 0.2 * point.x * point.x
                        - 0.15 * point.x * point.y
                        + 0.1 * point.y * point.y
                })
                .collect::<Vec<_>>();
            let gradient = |point: Point2| {
                Point2::new(
                    0.3 + 0.4 * point.x - 0.15 * point.y,
                    0.1 - 0.15 * point.x + 0.2 * point.y,
                )
            };
            let complementary = base.compatible_flux(&potential).unwrap();
            let primary = vec![0.0; base.degrees_of_freedom()];
            let snapshot = CanonicalIndicatorSnapshot {
                mesh_revision: mesh.mesh_revision,
                primary_flux: primary.clone(),
                previous_primary_flux: primary,
                complementary_flux: complementary.clone(),
                previous_complementary_flux: complementary,
                auxiliary: vec![],
                previous_auxiliary: vec![],
                integrated_field: vec![],
                previous_integrated_field: vec![],
                time: 0.0,
                time_step: 0.01,
            };
            let supplement = canonical_temporal_indicator_supplement(
                &mesh,
                &operator,
                &CanonicalForcing::none(base),
                &snapshot,
                &operator.initial_runtime(),
                0.0,
            )
            .unwrap();
            // The skin's own stiffness as it stands at the snapshot - in TE
            // the permittivity pump drives this row - back through the
            // quarter turn its complementary map carries: `J = R A Rᵀ`.
            let map = operator
                .complementary_tangents_at(
                    &snapshot.complementary_flux,
                    0.0,
                    &operator.initial_runtime(),
                )
                .unwrap()[0];
            let flux = |point: Point2| {
                let gradient = gradient(point);
                Point2::new(
                    map.yy * gradient.x - map.xy * gradient.y,
                    -map.xy * gradient.x + map.xx * gradient.y,
                )
            };
            // The face's three Gauss-Legendre points.
            let fractions = [0.5 - 0.15_f64.sqrt(), 0.5, 0.5 + 0.15_f64.sqrt()];
            let walls = supplement.wall_flux;
            assert!(!walls.is_empty());
            for ((start, end), face) in walls {
                assert!(start < end);
                let ends = [mesh.vertices[start].point, mesh.vertices[end].point];
                let middle = ends[0].lerp(ends[1], 0.5);
                let outward = if (middle.x - 1.0).abs() < 1.0e-9 {
                    |flux: Point2| flux.x
                } else if (middle.x + 1.0).abs() < 1.0e-9 {
                    |flux: Point2| -flux.x
                } else if (middle.y - 1.0).abs() < 1.0e-9 {
                    |flux: Point2| flux.y
                } else if (middle.y + 1.0).abs() < 1.0e-9 {
                    |flux: Point2| -flux.y
                } else {
                    panic!("{physics:?}: a wall face off the box at {middle:?}");
                };
                for (value, fraction) in face.normal_flux.into_iter().zip(fractions) {
                    let point = ends[0].lerp(ends[1], fraction);
                    let expected = outward(flux(point));
                    assert!(
                        (value - expected).abs() < 1.0e-12,
                        "{physics:?}: {value} against {expected} at {point:?}"
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // M0 stage A: the fourth-order drift against every composition
    // -----------------------------------------------------------------------

    struct FourthOrderCase {
        label: &'static str,
        scene: TopologyScene,
        condition: OuterBoundaryCondition,
        prescribed: bool,
        source: bool,
        amplitude: f64,
        integrated: f64,
    }

    fn fourth_order_cases() -> Vec<FourthOrderCase> {
        let case = |label, scene, condition| FourthOrderCase {
            label,
            scene,
            condition,
            prescribed: false,
            source: false,
            amplitude: 1.0,
            integrated: 0.0,
        };
        let reflecting = OuterBoundaryCondition::Reflecting;
        let with = |f: &dyn Fn(&mut TopologyScene)| {
            let mut scene = TopologyScene::default();
            f(&mut scene);
            scene
        };
        let gapped = filter_compositions()
            .into_iter()
            .find(|(label, ..)| *label == "thin gap")
            .unwrap()
            .1;
        vec![
            case("bulk", TopologyScene::default(), reflecting),
            case(
                "first-order wall",
                TopologyScene::default(),
                OuterBoundaryCondition::FirstOrderOutgoing,
            ),
            case(
                "second-order wall",
                TopologyScene::default(),
                OuterBoundaryCondition::SecondOrderOutgoing,
            ),
            FourthOrderCase {
                prescribed: true,
                ..case("prescribed wall", TopologyScene::default(), reflecting)
            },
            FourthOrderCase {
                prescribed: true,
                ..case(
                    "pinned trace",
                    TopologyScene::default(),
                    OuterBoundaryCondition::SecondOrderOutgoing,
                )
            },
            case("thin gap", gapped, reflecting),
            case(
                "loss",
                with(&|scene| {
                    set_primary_loss(
                        &mut scene.materials[0],
                        scene.physics,
                        ScalarField::constant(0.45),
                    )
                }),
                reflecting,
            ),
            FourthOrderCase {
                source: true,
                ..case("source", TopologyScene::default(), reflecting)
            },
            case(
                "pumped mass",
                with(&|scene| scene.materials[0].mass_law.drive = pump(0.2, 1.1, 0.3)),
                reflecting,
            ),
            case(
                "pumped stiffness",
                with(&|scene| scene.materials[0].stiffness_law.drive = pump(0.2, 1.3, 0.1)),
                reflecting,
            ),
            FourthOrderCase {
                amplitude: 0.6,
                ..case(
                    "Kerr mass",
                    with(&|scene| scene.materials[0].mass_law.field = kerr(0.8)),
                    reflecting,
                )
            },
            FourthOrderCase {
                amplitude: 0.6,
                ..case(
                    "Kerr stiffness",
                    with(&|scene| scene.materials[0].stiffness_law.field = kerr(0.8)),
                    reflecting,
                )
            },
            FourthOrderCase {
                amplitude: 0.6,
                ..case(
                    "saturable stiffness",
                    with(&|scene| scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3)),
                    reflecting,
                )
            },
            FourthOrderCase {
                integrated: 0.4,
                ..case(
                    "Klein-Gordon",
                    with(&|scene| scene.materials[0].restoring = klein_gordon(3.0)),
                    reflecting,
                )
            },
            FourthOrderCase {
                integrated: 1.5,
                ..case(
                    "sine-Gordon",
                    with(&|scene| scene.materials[0].restoring = sine_gordon(3.0)),
                    reflecting,
                )
            },
            FourthOrderCase {
                integrated: 0.8,
                ..case(
                    "phi4",
                    with(&|scene| scene.materials[0].restoring = phi4(4.0, 3.0)),
                    reflecting,
                )
            },
            FourthOrderCase {
                integrated: 0.4,
                ..case(
                    "van der Pol",
                    with(&|scene| {
                        scene.materials[0].restoring = klein_gordon(3.0);
                        scene.materials[0].magnetic_loss = Some(crate::LossChannel {
                            base_rate: ScalarField::constant(0.6),
                            law: DampingLaw {
                                rate: crate::RateLaw::VanDerPol {
                                    threshold: ScalarField::constant(0.5),
                                    amplitude_bound: ScalarField::constant(10.0),
                                },
                                drive: TimeDrive::None,
                                gate: None,
                            },
                        });
                    }),
                    reflecting,
                )
            },
            FourthOrderCase {
                source: true,
                amplitude: 0.0,
                ..case("source only", TopologyScene::default(), reflecting)
            },
            FourthOrderCase {
                prescribed: true,
                amplitude: 0.0,
                ..case("prescribed only", TopologyScene::default(), reflecting)
            },
            FourthOrderCase {
                amplitude: 0.6,
                ..case(
                    "Kerr mass and saturable stiffness",
                    with(&|scene| {
                        scene.materials[0].mass_law.field = kerr(0.8);
                        scene.materials[0].stiffness_law.field = saturable_law(6.0, 0.3);
                    }),
                    reflecting,
                )
            },
            case(
                "short-wave loss",
                with(&|scene| scene.materials[0].short_wave_loss = 0.5),
                reflecting,
            ),
        ]
    }

    /// The schemes the measurements compare: the leapfrog and each
    /// fourth-order form, forced whatever the generation would pick.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Scheme {
        Leapfrog,
        Drift,
        Kick,
    }

    struct FourthOrderRun {
        field: Vec<f64>,
        flux: Vec<Point2>,
        residual: f64,
        energy: f64,
    }

    fn fourth_order_run(
        operator: &CanonicalTemporalWaveOperator,
        case: &FourthOrderCase,
        time_step: f64,
        steps: usize,
        scheme: Scheme,
        smooth: bool,
    ) -> FourthOrderRun {
        let base = operator.base();
        let mut prescribed = vec![None; base.degrees_of_freedom()];
        if case.prescribed {
            for (node, point) in base.node_points().iter().enumerate() {
                if point.x < -0.999 {
                    prescribed[node] = Some(if case.amplitude == 0.0 {
                        TimeSignal::harmonic(0.0, 0.2, 1.3, 0.0)
                    } else {
                        TimeSignal::harmonic(0.3, 0.2, 1.3, 0.2)
                    });
                }
            }
        }
        let mut forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        if case.source {
            let weights = base
                .node_points()
                .iter()
                .zip(base.primary_mass())
                .map(|(point, mass)| {
                    mass * (-6.0 * (point.x - 0.2).powi(2) - 6.0 * point.y.powi(2)).exp()
                })
                .collect();
            forcing
                .push_source(
                    CanonicalSource::direct(
                        base,
                        weights,
                        TimeSignal::harmonic(0.0, 0.9, 1.7, 0.4),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                let shape = if smooth {
                    // Cosine modes of the box: no Neumann mismatch at the
                    // walls, so no content near the grid scale.
                    let half = std::f64::consts::FRAC_PI_2;
                    (half * (point.x + 1.0)).cos() * (half * (point.y + 1.0)).cos()
                        + 0.5 * (2.0 * half * (point.x + 1.0)).cos()
                } else {
                    (1.4 * point.x - 0.9 * point.y).sin() + 0.5 * (2.1 * point.y).cos()
                };
                case.amplitude * mass * shape
            })
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| {
                let shape = if smooth {
                    (std::f64::consts::PI * (point.y + 1.0)).cos()
                } else {
                    (0.8 * point.x + 1.2 * point.y).cos()
                };
                0.6 * case.amplitude * shape
            })
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let mut state =
            CanonicalTemporalWaveState::new(operator, time_step, primary, complementary)
                .unwrap()
                .pinned(operator, &forcing)
                .unwrap();
        state = match scheme {
            Scheme::Leapfrog => state.with_integrator(CanonicalIntegrator::Leapfrog),
            Scheme::Drift => state.with_fourth_order_form(FourthOrderForm::Drift),
            Scheme::Kick => state.with_fourth_order_form(FourthOrderForm::Kick),
        };
        if case.integrated != 0.0 {
            let r = base
                .node_points()
                .iter()
                .map(|point| {
                    case.integrated * (-2.0 * (point.x * point.x + point.y * point.y)).exp()
                })
                .collect();
            state = state.with_integrated_field(operator, r).unwrap();
        }
        let mut residual = 0.0;
        for _ in 0..steps {
            residual += state
                .step_with_forcing(operator, &forcing)
                .unwrap()
                .splitting_residual;
        }
        FourthOrderRun {
            field: operator
                .primary_field_at(state.primary_flux(), state.time(), state.runtime())
                .unwrap(),
            flux: state.complementary_flux().to_vec(),
            residual,
            energy: state.energy(operator).unwrap(),
        }
    }

    /// Every composition recommends 1.2 of its trajectory bound, and one
    /// with a field law 0.9, the step it held over a long run.
    #[test]
    fn a_field_law_keeps_the_leapfrog_era_step() {
        let cases = fourth_order_cases();
        let mut field_laws = 0;
        for case in &cases {
            let operator = filter_operator(&case.scene, case.condition);
            let share = operator.recommended_time_step() / operator.maximum_time_step();
            let expected = if operator.has_field_laws() {
                field_laws += 1;
                FIELD_LAW_STEP_SHARE
            } else {
                CanonicalIntegrator::FourthOrder.recommended()
            };
            assert!((share - expected).abs() < 1e-12, "{}: {share}", case.label);
        }
        assert!(field_laws > 0 && field_laws < cases.len());
    }

    /// The step the measurements take over the leapfrog bound,
    /// `FOURTH_ORDER_STEP` or the leapfrog's own 0.9.
    fn measured_step_fraction() -> f64 {
        std::env::var("FOURTH_ORDER_STEP")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0.9)
    }

    fn fourth_order_distance(
        operator: &CanonicalTemporalWaveOperator,
        run: &FourthOrderRun,
        reference: (&[f64], &[Point2]),
    ) -> f64 {
        let base = operator.base();
        let mut difference = 0.0;
        let mut norm = 0.0;
        for ((u, r), m) in run.field.iter().zip(reference.0).zip(base.primary_mass()) {
            difference += m * (u - r) * (u - r);
            norm += m * r * r;
        }
        // The field alone: the fourth-order step carries a bounded
        // `O(dt²)` offset in the flux's amplitude, a processing error that
        // does not grow, and would mask the order of the phase.
        let _ = reference.1;
        (difference / norm).sqrt()
    }

    /// Stage A of M0: each composition's temporal error at the app's step
    /// and two halvings, for both integrators, against a Richardson
    /// extrapolation of the leapfrog at 1/64 and 1/128 of the step, which
    /// does not depend on the scheme under test. Run with `--ignored
    /// --nocapture`; `FOURTH_ORDER_STEP` sets the step over the leapfrog
    /// bound, 0.9 by default, and the leapfrog sits out a step past its own.
    #[test]
    #[ignore = "measurement"]
    fn measure_fourth_order_against_each_composition() {
        let step = measured_step_fraction();
        let fractions = [step, 0.5 * step, 0.25 * step];
        let smooth_only = std::env::var("FOURTH_ORDER_SMOOTH").is_ok();
        let only = std::env::var("FOURTH_ORDER_CASES").ok();
        for case in fourth_order_cases().into_iter().filter(|case| {
            only.as_ref()
                .is_none_or(|only| only.split(',').any(|label| label == case.label))
        }) {
            for smooth in [false, true] {
                if smooth_only && !smooth {
                    continue;
                }
                let operator = filter_operator(&case.scene, case.condition);
                let coarse = step * operator.maximum_time_step();
                let steps = (1.0 / coarse).ceil() as usize;
                let fine = fourth_order_run(
                    &operator,
                    &case,
                    coarse / 128.0,
                    steps * 128,
                    Scheme::Leapfrog,
                    smooth,
                );
                let half = fourth_order_run(
                    &operator,
                    &case,
                    coarse / 64.0,
                    steps * 64,
                    Scheme::Leapfrog,
                    smooth,
                );
                let field = fine
                    .field
                    .iter()
                    .zip(&half.field)
                    .map(|(f, h)| (4.0 * f - h) / 3.0)
                    .collect::<Vec<_>>();
                let flux = fine
                    .flux
                    .iter()
                    .zip(&half.flux)
                    .map(|(f, h)| (*f * 4.0 - *h) * (1.0 / 3.0))
                    .collect::<Vec<_>>();
                println!(
                    "{} ({}): {} dofs, dt_max {:.4e}, t = {:.3}, extrapolation spread {:.1e}",
                    case.label,
                    if smooth { "smooth" } else { "rough" },
                    operator.base().degrees_of_freedom(),
                    operator.maximum_time_step(),
                    steps as f64 * coarse,
                    fourth_order_distance(&operator, &fine, (&field, &flux)),
                );
                for scheme in [Scheme::Leapfrog, Scheme::Drift, Scheme::Kick] {
                    let mut line = format!("  {scheme:?}:");
                    let mut previous: Option<f64> = None;
                    for (index, fraction) in fractions.iter().enumerate() {
                        if scheme == Scheme::Leapfrog
                            && *fraction > CanonicalIntegrator::Leapfrog.ceiling()
                        {
                            line += &format!(" {fraction}: past its bound;");
                            continue;
                        }
                        let refinement = 1usize << index;
                        let run = fourth_order_run(
                            &operator,
                            &case,
                            coarse / refinement as f64,
                            steps * refinement,
                            scheme,
                            smooth,
                        );
                        let error = fourth_order_distance(&operator, &run, (&field, &flux));
                        line += &format!(" {fraction}: {error:.2e}");
                        if let Some(previous) = previous {
                            line += &format!(" (order {:.2})", (previous / error).log2());
                        }
                        if index == 0 {
                            line += &format!(
                                " [residual {:+.1e} of energy {:.3e}]",
                                run.residual, run.energy
                            );
                        }
                        line += ";";
                        previous = Some(error);
                    }
                    println!("{line}");
                }
            }
        }
    }

    /// Stage A of M0: the energy of the conservative nonlinear compositions
    /// over a long run at the app's step. A stiffness-side or restoring law
    /// freezes its tangent in the fourth-order field, which is no longer an
    /// exact gradient; a secular drift would show here. `FOURTH_ORDER_STEP`
    /// as above.
    #[test]
    #[ignore = "measurement"]
    fn measure_fourth_order_long_run_energy() {
        let labels = [
            "bulk",
            "Kerr mass",
            "Kerr stiffness",
            "saturable stiffness",
            "sine-Gordon",
            "phi4",
            "pumped mass",
            "Kerr mass and saturable stiffness",
        ];
        let only = std::env::var("FOURTH_ORDER_CASES").ok();
        let labels = labels
            .into_iter()
            .filter(|label| {
                only.as_ref()
                    .is_none_or(|only| only.split(',').any(|wanted| wanted == *label))
            })
            .collect::<Vec<_>>();
        for case in fourth_order_cases()
            .into_iter()
            .filter(|case| labels.contains(&case.label))
        {
            let operator = filter_operator(&case.scene, case.condition);
            let step = measured_step_fraction();
            let time_step = step * operator.maximum_time_step();
            for scheme in [Scheme::Leapfrog, Scheme::Drift, Scheme::Kick] {
                if scheme == Scheme::Leapfrog && step > CanonicalIntegrator::Leapfrog.ceiling() {
                    continue;
                }
                let mut line = format!("{} {scheme:?}:", case.label);
                let initial =
                    fourth_order_run(&operator, &case, time_step, 0, scheme, false).energy;
                let mut previous = 0usize;
                let mut worst = 0.0_f64;
                for target in [10.0, 40.0, 160.0] {
                    let steps = (target / time_step).round() as usize;
                    let run = fourth_order_run(&operator, &case, time_step, steps, scheme, false);
                    let drift = (run.energy - initial) / initial;
                    worst = worst.max(drift.abs());
                    line += &format!(" t={target}: {drift:+.2e};");
                    previous = steps;
                }
                let _ = previous;
                println!("{line} worst {worst:.1e}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // M0: the fourth-order step
    // -----------------------------------------------------------------------

    /// Steps a smooth field from rest (`b = 0`) on the default box to
    /// `steps · time_step` and returns the field, under `form` or the
    /// leapfrog, with `forcing`.
    fn fourth_order_field_from_rest(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        amplitude: f64,
        time_step: f64,
        steps: usize,
        form: Option<FourthOrderForm>,
    ) -> Vec<f64> {
        let base = operator.base();
        let half = std::f64::consts::FRAC_PI_2;
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                amplitude
                    * mass
                    * ((half * (point.x + 1.0)).cos() * (half * (point.y + 1.0)).cos()
                        + 0.5 * (2.0 * half * (point.x + 1.0)).cos())
            })
            .collect::<Vec<_>>();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(operator, time_step, primary, complementary)
                .unwrap()
                .pinned(operator, forcing)
                .unwrap();
        state = match form {
            None => state.with_integrator(CanonicalIntegrator::Leapfrog),
            Some(form) => state.with_fourth_order_form(form),
        };
        for _ in 0..steps {
            state.step_with_forcing(operator, forcing).unwrap();
        }
        operator
            .primary_field_at(state.primary_flux(), state.time(), state.runtime())
            .unwrap()
    }

    fn mass_weighted_distance(
        base: &CanonicalWaveOperator,
        field: &[f64],
        reference: &[f64],
    ) -> f64 {
        let (mut difference, mut norm) = (0.0, 0.0);
        for ((u, r), m) in field.iter().zip(reference).zip(base.primary_mass()) {
            difference += m * (u - r) * (u - r);
            norm += m * r * r;
        }
        (difference / norm).sqrt()
    }

    /// The fourth-order step's field errors at the app's step for it, its
    /// half and its quarter, for each form, beside the leapfrog's at the
    /// app's step for that, each to the same instant, against a Richardson
    /// extrapolation of the leapfrog at 1/64 and 1/128 of its step: a
    /// reference that does not depend on the scheme under test. Both
    /// schemes once ran at the leapfrog's 0.9 of the bound, where the app
    /// steps a linear generation's fourth-order step at 1.2 (VER-55 of the
    /// 2026-10-20 review).
    fn fourth_order_errors(
        operator: &CanonicalTemporalWaveOperator,
        forcing: &CanonicalForcing,
        amplitude: f64,
    ) -> [(Option<FourthOrderForm>, [f64; 3]); 3] {
        let end = 1.0;
        let step = |integrator: CanonicalIntegrator| {
            let largest = integrator.recommended() * operator.maximum_time_step();
            let steps = (end / largest).ceil();
            (end / steps, steps as usize)
        };
        let run = |refinement: usize, form: Option<FourthOrderForm>| {
            let (step, steps) = step(match form {
                None => CanonicalIntegrator::Leapfrog,
                Some(_) => CanonicalIntegrator::FourthOrder,
            });
            fourth_order_field_from_rest(
                operator,
                forcing,
                amplitude,
                step / refinement as f64,
                steps * refinement,
                form,
            )
        };
        let fine = run(128, None);
        let half = run(64, None);
        let reference = fine
            .iter()
            .zip(&half)
            .map(|(f, h)| (4.0 * f - h) / 3.0)
            .collect::<Vec<_>>();
        [
            None,
            Some(FourthOrderForm::Drift),
            Some(FourthOrderForm::Kick),
        ]
        .map(|form| {
            (
                form,
                [1, 2, 4].map(|refinement| {
                    mass_weighted_distance(operator.base(), &run(refinement, form), &reference)
                }),
            )
        })
    }

    /// From rest every mode starts at its turning point, so the bounded
    /// processing offset any kick-drift-kick step carries does not enter the
    /// field and its error is the phase alone: fourth order under both forms,
    /// which on a linear generation are the same step.
    #[test]
    fn the_fourth_order_step_is_fourth_order_from_rest() {
        let operator = compile(&TopologyScene::default()).unwrap();
        let forcing = CanonicalForcing::none(operator.base());
        let [(_, leapfrog), drift, kick] = fourth_order_errors(&operator, &forcing, 1.0);
        eprintln!(
            "from rest: leapfrog {leapfrog:?}, drift {:?}, kick {:?}",
            drift.1, kick.1
        );
        for (form, errors) in [drift, kick] {
            for pair in errors.windows(2) {
                let order = (pair[0] / pair[1]).log2();
                assert!(order > 3.7, "{form:?}: order {order:.2} in {errors:?}");
            }
            // Nine times the leapfrog's at its own step: 3.9e-5 against 3.5e-4.
            assert!(
                errors[0] < 0.15 * leapfrog[0],
                "{form:?}: {errors:?} {leapfrog:?}"
            );
        }
        for (drift, kick) in drift.1.iter().zip(kick.1) {
            assert!(
                (drift - kick).abs() < 1.0e-9 * drift.max(1.0e-12),
                "{drift} {kick}"
            );
        }
    }

    /// A source or a prescribed signal driving the box from rest. Both stay
    /// second order through the bounded offset a continuously generated wave
    /// carries, but at the app's steps, 1.2 of the bound against the
    /// leapfrog's 0.9, the fourth-order kick quadrature takes a source's
    /// error down 7.1 and 3.7 times (drift and kick form), and a pin read with
    /// the free nodes' own offset (`h²/24` in the drift form, `h²/8` in the
    /// kick form) takes a signal's down 4.6 and 2.8 times, the offset itself
    /// worth 1.24 and 1.70 of that against pins read plainly.
    #[test]
    fn the_fourth_order_step_carries_sources_and_prescribed_signals() {
        let operator = compile(&TopologyScene::default()).unwrap();
        let base = operator.base();
        let mut sourced = CanonicalForcing::none(base);
        let weights = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                mass * (-6.0 * (point.x - 0.2).powi(2) - 6.0 * point.y.powi(2)).exp()
            })
            .collect();
        sourced
            .push_source(
                CanonicalSource::direct(base, weights, TimeSignal::harmonic(0.0, 0.9, 1.7, 0.4))
                    .unwrap(),
            )
            .unwrap();
        let prescribed = base
            .node_points()
            .iter()
            .map(|point| (point.x < -0.999).then(|| TimeSignal::harmonic(0.0, 0.2, 1.3, 0.0)))
            .collect::<Vec<_>>();
        let pinned = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
        for (label, forcing, drift_gain, kick_gain) in [
            ("source", sourced, 6.0, 3.0),
            ("prescribed", pinned, 4.0, 2.4),
        ] {
            let [(_, leapfrog), (_, drift), (_, kick)] =
                fourth_order_errors(&operator, &forcing, 0.0);
            PLAIN_PINS.with(|plain| plain.set(true));
            let [_, (_, plain_drift), (_, plain_kick)] =
                fourth_order_errors(&operator, &forcing, 0.0);
            PLAIN_PINS.with(|plain| plain.set(false));
            eprintln!(
                "{label}: leapfrog {leapfrog:?}, drift {drift:?} (plain pins {plain_drift:?}), \
                 kick {kick:?} (plain pins {plain_kick:?})"
            );
            // What the pins' offset buys, read against pins read plainly: the
            // drift form beat the leapfrog by more than its gain without it,
            // so the gain alone could not see the offset go (VER-14 of the
            // 2026-10-20 review).
            if label == "prescribed" {
                assert!(
                    drift[0] * 1.15 < plain_drift[0] && kick[0] * 1.4 < plain_kick[0],
                    "{drift:?} against {plain_drift:?}, {kick:?} against {plain_kick:?}"
                );
            }
            assert!(
                drift[0] * drift_gain < leapfrog[0],
                "{label}: {drift:?} {leapfrog:?}"
            );
            assert!(
                kick[0] * kick_gain < leapfrog[0],
                "{label}: {kick:?} {leapfrog:?}"
            );
            for errors in [drift, kick] {
                let order = (errors[1] / errors[2]).log2();
                assert!(order > 1.8, "{label}: {errors:?}");
            }
        }
    }

    /// The field laws pick the form: a law on the complementary row, whatever
    /// the skin calls it, takes the kick form; anything else the drift form.
    #[test]
    fn the_field_laws_pick_the_fourth_order_form() {
        let skin = |physics: PhysicsModel, mass: bool, stiffness: bool| {
            let mut scene = initial();
            scene.physics = physics;
            if mass {
                scene.materials[0].mass_law.field = kerr(0.8);
            }
            if stiffness {
                scene.materials[0].stiffness_law.field = kerr(0.8);
            }
            compile(&scene).unwrap()
        };
        let mechanical = PhysicsModel::Mechanical;
        let te = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Te,
        };
        let tm = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Tm,
        };
        for (physics, mass, stiffness) in [
            (mechanical, false, false),
            (mechanical, true, false),
            (mechanical, false, true),
            (mechanical, true, true),
            (tm, true, false),
            (tm, false, true),
            (te, true, false),
            (te, false, true),
        ] {
            let operator = skin(physics, mass, stiffness);
            let complementary = operator
                .complementary
                .iter()
                .any(|sample| sample.coefficient.law.field != FieldLawValues::Linear);
            let expected = if complementary {
                FourthOrderForm::Kick
            } else {
                FourthOrderForm::Drift
            };
            assert_eq!(
                operator.fourth_order_form(),
                expected,
                "{physics:?} {mass} {stiffness}"
            );
        }
        assert_eq!(
            skin(mechanical, false, true).fourth_order_form(),
            FourthOrderForm::Kick
        );
        assert_eq!(
            skin(mechanical, true, false).fourth_order_form(),
            FourthOrderForm::Drift
        );
        assert_eq!(
            skin(te, false, true).fourth_order_form(),
            FourthOrderForm::Drift
        );
        assert_eq!(
            skin(te, true, false).fourth_order_form(),
            FourthOrderForm::Kick
        );
    }

    /// A stiffness-side law over a long run: the drift form freezes the
    /// law's tangent inside the drift and leaks energy steadily; the kick
    /// form, which the generation picks, is the gradient of a modified store
    /// and holds it.
    #[test]
    fn a_stiffness_side_law_keeps_its_energy_in_the_kick_form() {
        let mut scene = TopologyScene::default();
        scene.materials[0].stiffness_law.field = kerr(0.8);
        let operator = compile(&scene).unwrap();
        assert_eq!(operator.fourth_order_form(), FourthOrderForm::Kick);
        let base = operator.base();
        let time_step = 0.9 * operator.maximum_time_step();
        // Rough data, so the mesh's short waves are in play.
        let primary = base
            .node_points()
            .iter()
            .zip(base.primary_mass())
            .map(|(point, mass)| {
                0.6 * mass * ((1.4 * point.x - 0.9 * point.y).sin() + 0.5 * (2.1 * point.y).cos())
            })
            .collect::<Vec<_>>();
        let potential = base
            .node_points()
            .iter()
            .map(|point| 0.36 * (0.8 * point.x + 1.2 * point.y).cos())
            .collect::<Vec<_>>();
        let complementary = base.compatible_flux(&potential).unwrap();
        let drift = |form: FourthOrderForm| {
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                time_step,
                primary.clone(),
                complementary.clone(),
            )
            .unwrap()
            .with_fourth_order_form(form);
            let initial = state.energy(&operator).unwrap();
            for _ in 0..(40.0 / time_step) as usize {
                state.step(&operator).unwrap();
            }
            (state.energy(&operator).unwrap() - initial) / initial
        };
        let kick = drift(FourthOrderForm::Kick);
        let frozen = drift(FourthOrderForm::Drift);
        assert!(kick.abs() < 3.0e-3, "{kick}");
        assert!(frozen.abs() > 5.0 * kick.abs(), "{frozen} {kick}");
    }

    /// A Kerr medium starts from a field whose flux is subnormal at every
    /// node, as a Gaussian's tail is far from its centre, and steps on: each
    /// node's field times its mass is its flux to a few of the smallest
    /// subnormal's spacings, the law linear down there.
    #[test]
    fn a_kerr_state_starts_from_a_subnormal_flux() {
        let mut scene = TopologyScene::default();
        scene.materials[0].mass_law.field = crate::FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(0.5),
            amplitude_bound: None,
        };
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.4,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap();
        let base = operator.base();
        for size in [1.0e-315, 1.0e-310] {
            let primary = base.primary_mass().iter().map(|mass| mass * size).collect();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let mut state = CanonicalTemporalWaveState::new(
                &operator,
                0.4 * operator.maximum_time_step(),
                primary,
                complementary,
            )
            .unwrap_or_else(|error| panic!("a flux of {size:e}: {error}"));
            let field = operator
                .primary_field_at(state.primary_flux(), state.time(), state.runtime())
                .unwrap();
            for ((u, mass), flux) in field
                .iter()
                .zip(base.primary_mass())
                .zip(state.primary_flux())
            {
                assert!(
                    (mass * u - flux).abs() <= f64::from_bits(8),
                    "a flux of {flux:e} at a mass of {mass}: {u:e}"
                );
            }
            for _ in 0..10 {
                state.step(&operator).unwrap();
            }
        }
    }

    // -----------------------------------------------------------------------
    // PH-16: nonlinear oscillators against their own laws.
    // -----------------------------------------------------------------------

    /// PH-16's operator: the reflecting box `[−1, 1]²` meshed at `edge`, its
    /// one material carrying what `author` gives it.
    fn law_operator(
        author: impl FnOnce(&mut Material),
        edge: f64,
    ) -> CanonicalTemporalWaveOperator {
        let mut scene = TopologyScene::default();
        author(&mut scene.materials[0]);
        let mut base_scene = scene.clone();
        strip_temporal_laws(&mut base_scene.materials);
        let mesh = meshed(
            &base_scene,
            1,
            MeshingOptions {
                target_edge_length: edge,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let quadratic = assembled(&mesh, &base_scene, OuterBoundaryCondition::Reflecting).unwrap();
        CanonicalTemporalWaveOperator::compile(
            &mesh,
            &quadratic,
            TopologyWaveModel::from_topology_scene(&scene),
            1,
        )
        .unwrap()
    }

    /// One uniform run at step `h` from the integrated field `r0` and the
    /// flux `q0` per unit lumped mass, at every node: node 0's integrated
    /// field and field after every step, the stored energy over the lumped
    /// mass, and the largest spread of `r` across the nodes.
    struct UniformSeries {
        r: Vec<f64>,
        u: Vec<f64>,
        energy: Vec<f64>,
        spread: f64,
    }

    fn uniform_series(
        operator: &CanonicalTemporalWaveOperator,
        (r0, q0): (f64, f64),
        h: f64,
        seconds: f64,
    ) -> UniformSeries {
        let base = operator.base();
        let masses = base.primary_mass();
        let total = masses.iter().sum::<f64>();
        let primary = masses.iter().map(|mass| mass * q0).collect();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let mut state =
            CanonicalTemporalWaveState::new(operator, h, primary, complementary).unwrap();
        if r0 != 0.0 {
            state = state
                .with_integrated_field(operator, vec![r0; base.degrees_of_freedom()])
                .unwrap();
        }
        let mut series = UniformSeries {
            r: vec![r0],
            u: Vec::new(),
            energy: vec![state.energy(operator).unwrap() / total],
            spread: 0.0,
        };
        let field = |state: &CanonicalTemporalWaveState| {
            operator
                .primary_field_at(state.primary_flux(), state.time(), state.runtime())
                .unwrap()[0]
        };
        series.u.push(field(&state));
        for _ in 0..(seconds / h).ceil() as usize {
            state.step(operator).unwrap();
            let r = if operator.has_restoring() {
                state.integrated_field().to_vec()
            } else {
                vec![0.0; base.degrees_of_freedom()]
            };
            series.spread = r
                .iter()
                .fold(series.spread, |m, value| m.max((value - r[0]).abs()));
            series.r.push(r[0]);
            series.u.push(field(&state));
            series.energy.push(state.energy(operator).unwrap() / total);
        }
        series
    }

    /// RK4 over `(r, q)`, `ṙ = field(q)`, `q̇ = −force(r) − loss(u) q`, from
    /// `(r0, q0)` in `substeps` steps to each of `h`: `r` and `u` after each
    /// `h`, and at the start. The reference a uniform mode is read against.
    fn uniform_reference(
        field: impl Fn(f64) -> f64,
        force: impl Fn(f64) -> f64,
        loss: impl Fn(f64) -> f64,
        (r0, q0): (f64, f64),
        h: f64,
        samples: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let substeps = 64;
        let rate = |(r, q): (f64, f64)| {
            let u = field(q);
            (u, -force(r) - loss(u) * q)
        };
        let dt = h / f64::from(substeps);
        let (mut r, mut q) = (r0, q0);
        let (mut rs, mut us) = (vec![r0], vec![field(q0)]);
        for _ in 0..samples {
            for _ in 0..substeps {
                let k1 = rate((r, q));
                let k2 = rate((r + 0.5 * dt * k1.0, q + 0.5 * dt * k1.1));
                let k3 = rate((r + 0.5 * dt * k2.0, q + 0.5 * dt * k2.1));
                let k4 = rate((r + dt * k3.0, q + dt * k3.1));
                r += dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
                q += dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
            }
            rs.push(r);
            us.push(field(q));
        }
        (rs, us)
    }

    /// `q = P(u)`'s inverse by bisection to adjacent floats, `P` increasing.
    fn bisected(map: impl Fn(f64) -> f64, q: f64) -> f64 {
        let sign = q.signum();
        let target = q.abs();
        let (mut low, mut high) = (0.0_f64, 1.0_f64);
        while map(high) < target {
            high *= 2.0;
        }
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if map(middle) < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        sign * 0.5 * (low + high)
    }

    /// The times a series crosses `level` upward, linearly interpolated.
    fn level_crossings(series: &[f64], h: f64, level: f64) -> Vec<f64> {
        series
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] < level && pair[1] >= level)
            .map(|(n, pair)| h * (n as f64 + (level - pair[0]) / (pair[1] - pair[0])))
            .collect()
    }

    /// The mean period between the first and last upward crossings.
    fn mean_period(crossings: &[f64]) -> f64 {
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    }

    /// `∫_{−π/2}^{π/2} f`, by 64-point Gauss-Legendre in 16 panels.
    fn quarter_turns(f: impl Fn(f64) -> f64) -> f64 {
        let nodes = [
            0.148_874_338_981_631_2,
            0.433_395_394_129_247_2,
            0.679_409_568_299_024_4,
            0.865_063_366_688_984_5,
            0.973_906_528_517_171_7,
        ];
        let weights = [
            0.295_524_224_714_752_9,
            0.269_266_719_309_996_4,
            0.219_086_362_515_982,
            0.149_451_349_150_580_6,
            0.066_671_344_308_688_14,
        ];
        let panels = 32;
        let width = std::f64::consts::PI / f64::from(panels);
        (0..panels)
            .map(|panel| {
                let middle = -0.5 * std::f64::consts::PI + (f64::from(panel) + 0.5) * width;
                nodes
                    .iter()
                    .zip(weights)
                    .map(|(node, weight)| {
                        0.5 * width
                            * weight
                            * (f(middle + 0.5 * width * node) + f(middle - 0.5 * width * node))
                    })
                    .sum::<f64>()
            })
            .sum()
    }

    /// What a PH-16 uniform case reads its period against: a closed form
    /// from `r`'s upward crossings of `level`, for a rotation the times `r`
    /// passes each multiple of 2π, or RK4's own crossings of `level`.
    enum OscillatorPeriod {
        Exact { period: f64, level: f64 },
        Rotation { period: f64 },
        Reference { level: f64 },
    }

    /// One PH-16 uniform case: the laws its medium carries, its start
    /// `(r₀, u₀)`, how long it runs, its own law - the flux of a field, the
    /// force and the loss rate - its period, whether it keeps its energy, and
    /// its bounds at the production step on the trajectory, the field and the
    /// period, about twice what each read there.
    struct OscillatorCase {
        name: String,
        bounds: [f64; 3],
        author: Box<dyn Fn(&mut Material)>,
        start: (f64, f64),
        seconds: f64,
        flux: Box<dyn Fn(f64) -> f64>,
        force: Box<dyn Fn(f64) -> f64>,
        loss: Box<dyn Fn(f64) -> f64>,
        period: OscillatorPeriod,
        conservative: bool,
    }

    /// What a PH-16 uniform run reads against its law: the integrated
    /// field's largest difference from RK4's relative to RK4's largest, the
    /// field's alike, the period's relative error, the stored energy's
    /// largest drift relative to its start where the law keeps it, the last
    /// three periods' field amplitude against RK4's, and the nodes' spread.
    #[derive(Clone, Copy, Debug)]
    struct OscillatorReading {
        trajectory: f64,
        field: f64,
        period: f64,
        energy: f64,
        amplitude: f64,
        spread: f64,
    }

    impl OscillatorCase {
        /// The mean period of `r` sampled every `h`: between its upward
        /// crossings of the case's level, or for a rotation between its
        /// passes of each multiple of 2π.
        fn period_of(&self, r: &[f64], h: f64) -> f64 {
            match self.period {
                OscillatorPeriod::Exact { level, .. } | OscillatorPeriod::Reference { level } => {
                    mean_period(&level_crossings(r, h, level))
                }
                OscillatorPeriod::Rotation { .. } => {
                    let turns = (1..)
                        .map(|n| std::f64::consts::TAU * f64::from(n))
                        .take_while(|level| *level < r[r.len() - 1])
                        .map(|level| level_crossings(r, h, level)[0])
                        .collect::<Vec<_>>();
                    mean_period(&turns)
                }
            }
        }

        fn read(&self, operator: &CanonicalTemporalWaveOperator, h: f64) -> OscillatorReading {
            let (r0, u0) = self.start;
            let q0 = (self.flux)(u0);
            let series = uniform_series(operator, (r0, q0), h, self.seconds);
            let steps = series.r.len() - 1;
            let field = |q: f64| bisected(|u| (self.flux)(u), q);
            let (rs, us) = uniform_reference(field, &self.force, &self.loss, (r0, q0), h, steps);
            let largest = |values: &[f64]| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let difference = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
            };
            let trajectory = difference(&series.r, &rs)
                / largest(&rs).max(
                    std::f64::consts::TAU
                        * f64::from(matches!(self.period, OscillatorPeriod::Rotation { .. }) as u8),
                );
            let field_error = difference(&series.u, &us) / largest(&us);
            let read = self.period_of(&series.r, h);
            let period = match self.period {
                OscillatorPeriod::Exact { period, .. } | OscillatorPeriod::Rotation { period } => {
                    (read / period - 1.0).abs()
                }
                OscillatorPeriod::Reference { .. } => (read / self.period_of(&rs, h) - 1.0).abs(),
            };
            let energy = if self.conservative {
                let start = series.energy[0];
                series
                    .energy
                    .iter()
                    .fold(0.0_f64, |m, e| m.max((e - start).abs()))
                    / start
            } else {
                0.0
            };
            // The last three periods of the field, read and RK4's, where it
            // swings through zero that often.
            let tail = |values: &[f64]| {
                let crossings = level_crossings(values, h, 0.0);
                (crossings.len() >= 4).then(|| {
                    let from = crossings[crossings.len() - 4] / h;
                    largest(&values[from as usize..])
                })
            };
            let amplitude = match (tail(&series.u), tail(&us)) {
                (Some(read), Some(exact)) => (read / exact - 1.0).abs(),
                _ => 0.0,
            };
            OscillatorReading {
                trajectory,
                field: field_error,
                period,
                energy,
                amplitude,
                spread: series.spread,
            }
        }
    }

    /// PH-16's uniform cases, each node of the box the one oscillator.
    fn oscillator_cases() -> Vec<OscillatorCase> {
        let omega0 = 3.0_f64;
        let restoring = |law: crate::RestoringLaw| {
            move |material: &mut Material| material.restoring = law.clone()
        };
        let mut cases = Vec::new();
        // Beside the separatrix the uniform swing is unstable to the box's
        // own modes, which each pass near the top amplifies from rounding:
        // that case runs one period past its first. There too the period
        // diverges, so the production step's second-order energy breathing,
        // 4e-3, moves it most: 2.9 rad reads its period 3.3e-2 off.
        //
        // Sine-Gordon and φ⁴ take the kick form since 2026-11-02 (IV-07):
        // their bounds stand about twice its readings, as they stood over
        // the drift form's. Its phase is up to twice as far off as the drift
        // form's was, and its amplitude 15 to 20 times steadier at the
        // larger swings.
        for (amplitude, periods, bounds) in [
            (1.0e-3_f64, 4.5, [6.0e-3, 3.0e-5, 1.5e-6]),
            (1.0, 4.5, [1.2e-2, 1.0e-2, 4.0e-4]),
            (2.5, 4.5, [0.37, 0.25, 1.05e-2]),
            (2.9, 2.2, [1.25, 0.9, 6.7e-2]),
        ] {
            let k = (0.5 * amplitude).sin();
            let period = 4.0 * complete_elliptic_k(k) / omega0;
            cases.push(OscillatorCase {
                name: format!("sine-Gordon swung to {amplitude} rad"),
                bounds,
                author: Box::new(restoring(sine_gordon(omega0))),
                start: (0.0, 2.0 * omega0 * k),
                seconds: periods * period,
                flux: Box::new(|u| u),
                force: Box::new(move |r| omega0 * omega0 * r.sin()),
                loss: Box::new(|_| 0.0),
                period: OscillatorPeriod::Exact { period, level: 0.0 },
                conservative: true,
            });
        }
        let u0 = 2.5 * omega0;
        let period = 4.0 * complete_elliptic_k(2.0 * omega0 / u0) / u0;
        cases.push(OscillatorCase {
            name: "sine-Gordon rotating".into(),
            bounds: [6.5e-3, 4.5e-2, 5.5e-3],
            author: Box::new(restoring(sine_gordon(omega0))),
            start: (0.0, u0),
            seconds: 6.5 * period,
            flux: Box::new(|u| u),
            force: Box::new(move |r| omega0 * omega0 * r.sin()),
            loss: Box::new(|_| 0.0),
            period: OscillatorPeriod::Rotation { period },
            conservative: true,
        });
        // φ⁴, `V = λ(r² − 1)²/4`: with `s = √(4E/λ)` the turning points are
        // `√(1 ± s)` in a well and `±√(1 + s)` over the barrier, and the
        // period's integral, substituted by a sine between them, is smooth.
        let lambda = 4.0_f64;
        let in_well = |energy: f64| {
            let s = (4.0 * energy / lambda).sqrt();
            let (r1, r2) = ((1.0 - s).sqrt(), (1.0 + s).sqrt());
            let (c, d) = (0.5 * (r1 + r2), 0.5 * (r2 - r1));
            2.0 * quarter_turns(|theta| {
                let r = c + d * theta.sin();
                1.0 / (0.5 * lambda * (r2 + r) * (r + r1)).sqrt()
            })
        };
        let over = |energy: f64| {
            let s = (4.0 * energy / lambda).sqrt();
            let r2 = (1.0 + s).sqrt();
            2.0 * quarter_turns(|theta| {
                let r = r2 * theta.sin();
                1.0 / (0.5 * lambda * (r * r + s - 1.0)).sqrt()
            })
        };
        for (name, start, period, level, bounds) in [
            (
                "φ⁴ in a well, small",
                (1.0, 0.05),
                in_well(0.5 * 0.05 * 0.05),
                1.0,
                [9.5e-5, 9.0e-5, 3.0e-6],
            ),
            (
                "φ⁴ in a well, near the barrier",
                (1.0, (2.0 * 0.95 * lambda / 4.0).sqrt()),
                in_well(0.95 * lambda / 4.0),
                1.0,
                [0.2, 0.8, 1.5e-2],
            ),
            (
                "φ⁴ over the barrier",
                (0.0, 1.0),
                over(0.5 + lambda / 4.0),
                0.0,
                [1.4e-2, 5.1e-2, 6.0e-4],
            ),
        ] {
            cases.push(OscillatorCase {
                name: name.into(),
                bounds,
                author: Box::new(restoring(phi4(lambda, 2.0))),
                start,
                seconds: 4.5 * period,
                flux: Box::new(|u| u),
                force: Box::new(move |r| lambda * (r * r * r - r)),
                loss: Box::new(|_| 0.0),
                period: OscillatorPeriod::Exact { period, level },
                conservative: true,
            });
        }
        let kerr = |chi2: f64| crate::FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(chi2),
            amplitude_bound: None,
        };
        cases.push(OscillatorCase {
            name: "a saturable mass with Klein-Gordon".into(),
            bounds: [1.6e-3, 4.0e-4, 2.5e-5],
            author: Box::new(move |material: &mut Material| {
                material.restoring = klein_gordon(omega0);
                material.mass_law.field = crate::FieldLaw::Saturable {
                    chi: ScalarField::constant(0.8),
                    saturation: ScalarField::constant(0.5),
                };
            }),
            start: (0.0, 1.0),
            seconds: 6.0,
            flux: Box::new(|u| u * (1.0 + 0.8 * u * u / (1.0 + (u / 0.5).powi(2)))),
            force: Box::new(move |r| omega0 * omega0 * r),
            loss: Box::new(|_| 0.0),
            period: OscillatorPeriod::Reference { level: 0.0 },
            conservative: true,
        });
        // The default skin is Mechanical, whose primary row, the
        // displacement, loses through the magnetic channel: it maps onto
        // the TE core, `ρ` on `μ`.
        let loss = |rate: f64, law: crate::RateLaw| crate::LossChannel {
            base_rate: ScalarField::constant(rate),
            law: crate::DampingLaw {
                rate: law,
                drive: crate::TimeDrive::None,
                gate: None,
            },
        };
        cases.push(OscillatorCase {
            name: "Kerr with Klein-Gordon and a constant loss".into(),
            bounds: [1.2e-3, 1.6e-3, 7.0e-5],
            author: Box::new(move |material: &mut Material| {
                material.restoring = klein_gordon(omega0);
                material.mass_law.field = kerr(0.5);
                material.magnetic_loss = Some(loss(0.2, crate::RateLaw::Constant));
            }),
            start: (0.0, 1.5),
            seconds: 8.0,
            flux: Box::new(|u| u * (1.0 + 0.5 * u * u)),
            force: Box::new(move |r| omega0 * omega0 * r),
            loss: Box::new(|_| 0.2),
            period: OscillatorPeriod::Reference { level: 0.0 },
            conservative: false,
        });
        let threshold = 0.5;
        for (name, u0, bounds) in [
            ("from inside", 0.1, [6.0e-3, 6.0e-3, 5.0e-5]),
            ("from outside", 1.5, [3.0e-3, 3.2e-3, 5.0e-5]),
        ] {
            cases.push(OscillatorCase {
                name: format!("van der Pol with Klein-Gordon, {name}"),
                bounds,
                author: Box::new(move |material: &mut Material| {
                    material.restoring = klein_gordon(omega0);
                    material.magnetic_loss = Some(loss(
                        0.5,
                        crate::RateLaw::VanDerPol {
                            threshold: ScalarField::constant(threshold),
                            amplitude_bound: ScalarField::constant(2.0),
                        },
                    ));
                }),
                start: (0.0, u0),
                seconds: 40.0,
                flux: Box::new(|u| u),
                force: Box::new(move |r| omega0 * omega0 * r),
                loss: Box::new(move |u| 0.5 * ((u / threshold).powi(2) - 1.0)),
                period: OscillatorPeriod::Reference { level: 0.0 },
                conservative: false,
            });
        }
        cases
    }

    /// PH-16: each node of a reflecting box carrying the same oscillator,
    /// against RK4 on its own law and its closed-form period where it has
    /// one. At the production step each case keeps within its bounds, a
    /// conservative one keeps its energy within 1e-2, a field's last three
    /// periods keep their amplitude within 2e-3 and the nodes stay together;
    /// halving the step divides the trajectory's error by at least three, as
    /// a second-order step does.
    #[test]
    fn uniform_oscillators_follow_their_laws_at_second_order() {
        for case in oscillator_cases() {
            let operator = law_operator(|material| (case.author)(material), 0.4);
            let h = operator.recommended_time_step();
            let reading = case.read(&operator, h);
            let halved = case.read(&operator, 0.5 * h);
            let name = &case.name;
            let [trajectory, field, period] = case.bounds;
            assert!(
                reading.trajectory <= trajectory
                    && reading.field <= field
                    && reading.period <= period,
                "{name}: {reading:?} past {:?}",
                case.bounds
            );
            assert!(
                reading.energy <= 1.0e-2 && reading.amplitude <= 2.0e-3,
                "{name}: {reading:?}"
            );
            assert!(reading.spread <= 1.0e-6, "{name}: {reading:?}");
            assert!(
                reading.trajectory >= 3.0 * halved.trajectory,
                "{name}: halving the step took the trajectory from {:.2e} to {:.2e}",
                reading.trajectory,
                halved.trajectory
            );
        }
    }

    /// The PH-16 case named `name`.
    fn oscillator_case(name: &str) -> OscillatorCase {
        oscillator_cases()
            .into_iter()
            .find(|case| case.name == name)
            .unwrap_or_else(|| panic!("no PH-16 case {name}"))
    }

    /// C9 (long runs): PH-16's swings that stay uniform, two thousand
    /// seconds at the production step, 44,000 to 59,000 steps. Each keeps
    /// the period error it starts with, read over the first and the last
    /// twentieth, within a tenth of it (4.9e-7 to 2.3e-4 measured, moving by
    /// 4e-8 at most); its phase at the end lags RK4's by that error times
    /// the periods run, within 5% (0.02% to 1% measured), so nothing but a
    /// constant frequency error accumulates. A conservative swing's energy
    /// breathes over the last twentieth as over the first, within 2% (the
    /// same to five digits); van der Pol's limit cycle holds RK4's amplitude
    /// within 1e-4 (3.4e-5 measured);
    /// and the nodes stay together within 1e-9 (1.4e-13 measured).
    #[test]
    #[ignore = "nightly: energy-long-runs"]
    fn long_run_stable_uniform_oscillators_keep_their_period_and_energy() {
        for name in [
            "sine-Gordon swung to 0.001 rad",
            "sine-Gordon swung to 1 rad",
            "φ⁴ in a well, small",
            "van der Pol with Klein-Gordon, from inside",
            "van der Pol with Klein-Gordon, from outside",
        ] {
            let case = oscillator_case(name);
            let operator = law_operator(|material| (case.author)(material), 0.4);
            let h = operator.recommended_time_step();
            let (r0, u0) = case.start;
            let q0 = (case.flux)(u0);
            let series = uniform_series(&operator, (r0, q0), h, 2000.0);
            let steps = series.r.len() - 1;
            let field = |q: f64| bisected(|u| (case.flux)(u), q);
            let (rs, us) = uniform_reference(field, &case.force, &case.loss, (r0, q0), h, steps);
            let window = steps / 20;
            let (first, last) = (0..window, steps - window..steps + 1);
            let error_over = |range: std::ops::Range<usize>| {
                case.period_of(&series.r[range.clone()], h) / case.period_of(&rs[range], h) - 1.0
            };
            let (early, late) = (error_over(first.clone()), error_over(last.clone()));
            assert!(
                (late - early).abs() <= 0.1 * early.abs() + 1.0e-7,
                "{name}: the period's error moved from {early:.3e} to {late:.3e}"
            );
            // The last upward crossing against RK4's nearest, in periods.
            let (OscillatorPeriod::Exact { level, .. } | OscillatorPeriod::Reference { level }) =
                case.period
            else {
                unreachable!("{name} rotates")
            };
            let period = case.period_of(&rs[last.clone()], h);
            let mine = *level_crossings(&series.r, h, level).last().unwrap();
            let nearest = level_crossings(&rs, h, level)
                .into_iter()
                .map(|time| time - mine)
                .fold(f64::INFINITY, |best, gap| {
                    if gap.abs() < best.abs() { gap } else { best }
                });
            let lag = -nearest / period;
            let expected = early * steps as f64 * h / period;
            eprintln!(
                "{name}: period error {early:.3e} first, {late:.3e} last; lag {lag:.4e} periods, \
                 {expected:.4e} from the error"
            );
            assert!(
                (lag - expected).abs() <= 0.05 * expected.abs(),
                "{name}: lags {lag:.4e} periods, the error accounts for {expected:.4e}"
            );
            let largest = |values: &[f64]| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if case.conservative {
                let start = series.energy[0];
                let band = |range: std::ops::Range<usize>| {
                    series.energy[range]
                        .iter()
                        .fold(0.0_f64, |m, e| m.max((e - start).abs()))
                        / start
                };
                let (early, late) = (band(first), band(last));
                eprintln!("{name}: energy breathes {early:.4e} first, {late:.4e} last");
                assert!(
                    late <= 1.02 * early,
                    "{name}: the energy's band grew from {early:.4e} to {late:.4e}"
                );
            } else {
                let amplitude = largest(&series.u[last.clone()]) / largest(&us[last]) - 1.0;
                eprintln!("{name}: the cycle's amplitude {amplitude:.2e} off RK4's");
                assert!(
                    amplitude.abs() <= 1.0e-4,
                    "{name}: amplitude {amplitude:.2e} off"
                );
            }
            assert!(
                series.spread <= 1.0e-9,
                "{name}: the nodes spread {:.2e}",
                series.spread
            );
        }
    }

    /// Floquet's largest growth rate about a PH-16 case's uniform orbit,
    /// whose period it is given: each mode of the reflecting box `[−1, 1]²`,
    /// `k² = (π/2)²(m² + n²)` up to `m, n = 4`, perturbs the swing as
    /// `δr̈ = −(k² + V″(r(t))) δr`, and its monodromy over a period, by RK4
    /// in 4000 steps beside the orbit, grows by its largest multiplier.
    fn floquet_growth(case: &OscillatorCase, period: f64) -> f64 {
        let curvature = |r: f64| ((case.force)(r + 1.0e-5) - (case.force)(r - 1.0e-5)) / 2.0e-5;
        let steps = 4000;
        let h = period / f64::from(steps);
        let (r0, u0) = case.start;
        let mut fastest = f64::NEG_INFINITY;
        for m in 0..=4_u32 {
            for n in 0..=m {
                if m + n == 0 {
                    continue;
                }
                let k2 = (0.5 * std::f64::consts::PI).powi(2) * f64::from(m * m + n * n);
                let rate = |y: [f64; 6]| {
                    let pull = k2 + curvature(y[0]);
                    [
                        y[1],
                        -(case.force)(y[0]),
                        y[3],
                        -pull * y[2],
                        y[5],
                        -pull * y[4],
                    ]
                };
                let along = |y: [f64; 6], slope: [f64; 6], by: f64| -> [f64; 6] {
                    std::array::from_fn(|i| y[i] + by * slope[i])
                };
                let mut y = [r0, u0, 1.0, 0.0, 0.0, 1.0];
                for _ in 0..steps {
                    let s1 = rate(y);
                    let s2 = rate(along(y, s1, 0.5 * h));
                    let s3 = rate(along(y, s2, 0.5 * h));
                    let s4 = rate(along(y, s3, h));
                    y = std::array::from_fn(|i| {
                        y[i] + h / 6.0 * (s1[i] + 2.0 * s2[i] + 2.0 * s3[i] + s4[i])
                    });
                }
                let [_, _, a, da, b, db] = y;
                let (trace, det) = (a + db, a * db - b * da);
                let discriminant = 0.25 * trace * trace - det;
                let multiplier = if discriminant >= 0.0 {
                    0.5 * trace.abs() + discriminant.sqrt()
                } else {
                    det.abs().sqrt()
                };
                fastest = fastest.max(multiplier.ln() / period);
            }
        }
        fastest
    }

    /// C9 (long runs): a large uniform swing does not stay uniform. Its own
    /// motion pumps the box's modes parametrically, as Hill's equation has
    /// it, and rounding seeds them: the nodes part at Floquet's rate, read
    /// here from the largest spread of `r` over each period between 1e-11
    /// and 1e-4, within 5% of the largest rate over the box's modes (1.066
    /// against 1.058 swung to 2.5 rad, 0.730 against 0.742 rotating, 0.633
    /// against 0.626 near φ⁴'s barrier and 0.461 against 0.455 over it). A
    /// swing that stays together has no unstable mode, so what parts the
    /// others is the law and not the solver.
    #[test]
    fn large_uniform_swings_break_up_at_the_floquet_rate() {
        let period_of = |case: &OscillatorCase| match case.period {
            OscillatorPeriod::Exact { period, .. } | OscillatorPeriod::Rotation { period } => {
                period
            }
            OscillatorPeriod::Reference { .. } => unreachable!("{} has a closed form", case.name),
        };
        for name in ["sine-Gordon swung to 1 rad", "φ⁴ in a well, small"] {
            let case = oscillator_case(name);
            let growth = floquet_growth(&case, period_of(&case));
            assert!(growth < 1.0e-6, "{name}: Floquet grows {growth:.3e}");
        }
        for name in [
            "sine-Gordon swung to 2.5 rad",
            "sine-Gordon rotating",
            "φ⁴ in a well, near the barrier",
            "φ⁴ over the barrier",
        ] {
            let case = oscillator_case(name);
            let period = period_of(&case);
            let floquet = floquet_growth(&case, period);
            let operator = law_operator(|material| (case.author)(material), 0.4);
            let h = operator.recommended_time_step();
            let base = operator.base();
            let masses = base.primary_mass();
            let (r0, u0) = case.start;
            let q0 = (case.flux)(u0);
            let primary = masses.iter().map(|mass| mass * q0).collect();
            let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
            let mut state =
                CanonicalTemporalWaveState::new(&operator, h, primary, complementary).unwrap();
            if r0 != 0.0 {
                state = state
                    .with_integrated_field(&operator, vec![r0; base.degrees_of_freedom()])
                    .unwrap();
            }
            // The largest spread over each period, until it passes 1e-3.
            let window = (period / h).round() as usize;
            let mut peaks = vec![0.0_f64];
            for step in 1_usize.. {
                state.step(&operator).unwrap();
                let r = state.integrated_field();
                let spread = r
                    .iter()
                    .fold(0.0_f64, |m, value| m.max((value - r[0]).abs()));
                let peak = peaks.last_mut().unwrap();
                *peak = peak.max(spread);
                if spread > 1.0e-3 || step as f64 * h > 200.0 {
                    break;
                }
                if step.is_multiple_of(window) {
                    peaks.push(0.0);
                }
            }
            let start = peaks.iter().position(|peak| *peak >= 1.0e-11).unwrap();
            let end = start
                + peaks[start..]
                    .iter()
                    .position(|peak| *peak > 1.0e-4)
                    .unwrap();
            assert!(
                end - start >= 3,
                "{name}: {:?} spans too few periods",
                &peaks[start..end]
            );
            let points = (start..end)
                .map(|index| (index as f64 * window as f64 * h, peaks[index].ln()))
                .collect::<Vec<_>>();
            let count = points.len() as f64;
            let (mean_t, mean_y) = points.iter().fold((0.0, 0.0), |(t, y), point| {
                (t + point.0 / count, y + point.1 / count)
            });
            let (covariance, variance) = points.iter().fold((0.0, 0.0), |(c, v), point| {
                (
                    c + (point.0 - mean_t) * (point.1 - mean_y),
                    v + (point.0 - mean_t).powi(2),
                )
            });
            let rate = covariance / variance;
            eprintln!(
                "{name}: the nodes part at {rate:.4}/s over {} periods, Floquet {floquet:.4}/s",
                end - start
            );
            assert!(
                (rate / floquet - 1.0).abs() <= 0.05,
                "{name}: parts at {rate:.4}/s, Floquet {floquet:.4}/s"
            );
        }
    }

    /// PH-16's references against each other before they judge the solver:
    /// RK4's crossings meet each closed-form period, sine-Gordon's elliptic
    /// ones and φ⁴'s quadratures, within 1e-7. Its van der Pol cycle is the
    /// same from inside and outside, within what sampling its peak every
    /// 1e-2 misses, and within 1e-3 of Rayleigh's weak-gain amplitude
    /// `2a/√3`, which it still meets at `γ₀/ω₀ = 1/6`.
    #[test]
    fn the_oscillator_references_agree_with_each_other() {
        let h = 1.0e-2;
        let mut cycles = Vec::new();
        for case in oscillator_cases() {
            let (r0, u0) = case.start;
            let q0 = (case.flux)(u0);
            let field = |q: f64| bisected(|u| (case.flux)(u), q);
            let samples = (case.seconds / h).ceil() as usize;
            let (rs, us) = uniform_reference(field, &case.force, &case.loss, (r0, q0), h, samples);
            if let OscillatorPeriod::Exact { period, .. } | OscillatorPeriod::Rotation { period } =
                case.period
            {
                let error = (case.period_of(&rs, h) / period - 1.0).abs();
                assert!(
                    error < 1.0e-7,
                    "{}: RK4's period {error:.2e} off",
                    case.name
                );
            }
            if case.name.contains("van der Pol") {
                let crossings = level_crossings(&us, h, 0.0);
                let from = (crossings[crossings.len() - 4] / h) as usize;
                cycles.push(us[from..].iter().fold(0.0_f64, |m, u| m.max(u.abs())));
            }
        }
        // The cases' threshold is 0.5.
        let weak = 1.0 / 3.0_f64.sqrt();
        assert!((cycles[0] - cycles[1]).abs() < 1.0e-4, "{cycles:?}");
        assert!((cycles[0] / weak - 1.0).abs() < 1.0e-3, "{cycles:?}");
    }

    /// A run's first refused step, which must leave the state as it found
    /// it: its index, from 0, and the error.
    fn first_refusal(
        operator: &CanonicalTemporalWaveOperator,
        mut state: CanonicalTemporalWaveState,
        steps: usize,
    ) -> Option<(usize, WaveError)> {
        (0..steps).find_map(|n| {
            let before = state.clone();
            let error = state.step(operator).err()?;
            assert_eq!(state, before, "refused step {n} moved the state");
            Some((n, error))
        })
    }

    /// PH-16's domain rejection on the CPU, against the uniform ODE. A
    /// defocusing Kerr mass bounded at 0.5 beside Klein-Gordon starts from an
    /// integrated field at rest, and its field peaks where
    /// `W(u) = u²/2 − 3u⁴/8` holds `ω₀²r₀²/2`, at the bound for `r₀ = 0.150`:
    /// from 0.12 it runs, and from 0.17 the step that carries the field past
    /// the bound is refused, where RK4 crosses it, with the inverse's domain
    /// error. φ⁴'s integrated field swung past its bound is refused alike.
    /// Van der Pol off the primary row, or driven, does not compile.
    #[test]
    fn a_uniform_field_driven_past_its_bound_is_refused_where_its_ode_crosses() {
        let omega0 = 3.0;
        let operator = law_operator(
            |material| {
                material.restoring = klein_gordon(omega0);
                material.mass_law.field = crate::FieldLaw::Polynomial {
                    chi1: ScalarField::constant(0.0),
                    chi2: ScalarField::constant(-0.5),
                    amplitude_bound: Some(ScalarField::constant(0.5)),
                };
            },
            0.4,
        );
        let base = operator.base();
        let h = operator.recommended_time_step();
        let steps = (3.0 / h) as usize;
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let flux = |u: f64| u * (1.0 - 0.5 * u * u);
        for r0 in [0.12, 0.17] {
            let state = CanonicalTemporalWaveState::new(
                &operator,
                h,
                vec![0.0; base.degrees_of_freedom()],
                complementary.clone(),
            )
            .unwrap()
            .with_integrated_field(&operator, vec![r0; base.degrees_of_freedom()])
            .unwrap();
            let (_, us) = uniform_reference(
                |q| bisected(flux, q),
                |r| omega0 * omega0 * r,
                |_| 0.0,
                (r0, 0.0),
                h,
                steps,
            );
            let crossing = us.iter().position(|u| u.abs() > 0.5);
            match (crossing, first_refusal(&operator, state, steps)) {
                (None, None) => {}
                // Step n carries the state from sample n to n + 1.
                (Some(crossing), Some((n, error))) => {
                    assert!(
                        matches!(
                            &error,
                            WaveError::MaterialEvaluation {
                                coefficient: "field response",
                                reason,
                                ..
                            } if reason.contains("declared amplitude bound")
                        ),
                        "{error:?}"
                    );
                    assert!((n + 1).abs_diff(crossing) <= 1, "{n} against {crossing}");
                }
                (crossing, refusal) => {
                    panic!("r₀ = {r0}: RK4 crosses at {crossing:?}, the step refused {refusal:?}")
                }
            }
        }

        let operator = law_operator(|material| material.restoring = phi4(4.0, 2.0), 0.4);
        let base = operator.base();
        let h = operator.recommended_time_step();
        let steps = (2.0 / h) as usize;
        let primary = base.primary_mass().iter().map(|mass| 4.5 * mass).collect();
        let complementary = vec![Point2::default(); base.complementary_degrees_of_freedom()];
        let state = CanonicalTemporalWaveState::new(&operator, h, primary, complementary).unwrap();
        let (rs, _) = uniform_reference(
            |q| q,
            |r| 4.0 * (r * r * r - r),
            |_| 0.0,
            (0.0, 4.5),
            h,
            steps,
        );
        let crossing = rs.iter().position(|r| r.abs() > 2.0).unwrap();
        let (n, error) = first_refusal(&operator, state, steps).unwrap();
        assert!(
            matches!(
                error,
                WaveError::Unsupported(reason) if reason.contains("restoring law's amplitude bound")
            ),
            "{error:?}"
        );
        assert!((n + 1).abs_diff(crossing) <= 1, "{n} against {crossing}");

        let van_der_pol = |drive: TimeDrive| crate::LossChannel {
            base_rate: ScalarField::constant(0.5),
            law: DampingLaw {
                rate: crate::RateLaw::VanDerPol {
                    threshold: ScalarField::constant(0.5),
                    amplitude_bound: ScalarField::constant(2.0),
                },
                drive,
                gate: None,
            },
        };
        let mut off_the_row = TopologyScene::default();
        off_the_row.materials[0].restoring = klein_gordon(omega0);
        off_the_row.materials[0].electric_loss = Some(van_der_pol(TimeDrive::None));
        let mut driven = TopologyScene::default();
        driven.materials[0].restoring = klein_gordon(omega0);
        driven.materials[0].magnetic_loss = Some(van_der_pol(pump(0.2, 1.1, 0.0)));
        for scene in [off_the_row, driven] {
            assert!(matches!(
                compile(&scene),
                Err(WaveError::MaterialEvaluation {
                    coefficient: "loss law",
                    reason,
                    ..
                }) if reason.contains("primary field only")
            ));
        }
    }
}
