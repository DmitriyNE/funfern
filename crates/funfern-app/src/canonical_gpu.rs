//! Production f32 layout and execution path for the canonical integrated-flux
//! solver. Generation acceptance owns state, clock, physical histories and
//! live events atomically; synchronized consumers record only accepted steps.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
};

use bevy::{
    asset::{RenderAssetUsages, embedded_asset, load_embedded_asset},
    core_pipeline::schedule::camera_driver,
    math::{UVec4, Vec4},
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::{ExtractedAssets, RenderAssets, prepare_assets},
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
            BufferDescriptor, BufferUsages, CachedComputePipelineId, CachedPipelineState,
            ComputePassDescriptor, ComputePipelineDescriptor, MapMode, PipelineCache, ShaderSize,
            ShaderStages, ShaderType,
            binding_types::storage_buffer,
            encase::{self, internal::WriteInto},
        },
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
        storage::{GpuShaderBuffer, ShaderBuffer},
    },
};
use funfern_core::{
    CANONICAL_GRID_FILTER_STRENGTH, CanonicalAuxiliaryState, CanonicalDriveKind,
    CanonicalDriveSignature, CanonicalForcing, CanonicalIntegrator, CanonicalMaterialDrive,
    CanonicalMaterialRuntimeState, CanonicalOutgoingHistoryTransferMap,
    CanonicalOutgoingMidpointFactor, CanonicalOutgoingNormalizedTransfer,
    CanonicalPrimaryTransferMap, CanonicalRateDrive, CanonicalRuntimeLayout,
    CanonicalTemporalCoefficientSample, CanonicalTemporalLossSample, CanonicalTemporalWaveOperator,
    CanonicalTemporalWaveState, CanonicalThinGapHistoryTransferMap, CanonicalVectorTransferMap,
    CanonicalWallStep, CanonicalWaveOperator, CanonicalWaveState, CoefficientLawValues,
    FieldLawValues, FourthOrderForm, GRID_SCALE_FILTER_CADENCE, GRID_SCALE_FILTER_LIMIT,
    LinearPrimaryContribution, MaterialId, MaterialSwitchRuntime, Point2, PulseEnvelope,
    PulseTrain, QuadraticWaveOperator, RateLawValues, RestoringLawValues, TimeDriveRuntime,
    TimeDriveValues, TimeSignal, WaveError,
    pace::{Pace, finish},
};

use crate::drawn_pacing::{DrawnFrame, DrawnPacingTrace, PacingNote};
use crate::gpu_frame_timer::{GpuFrameReadings, GpuFrameTimer};
use crate::paced_readback::{PacedReadback, PacedReadbackComplete, PacedReadbackPlugin};
use crate::picture_playout::{PictureCopy, PicturePlayout};
use crate::wave_gpu::{
    AreaProbeBindGroup, CurveProbeBindGroup, FAR_FIELD_CONTOUR_POINTS, FAR_FIELD_DIRECTIONS,
    FarFieldBindGroup, ProbeBindGroup, RecorderStrides, VectorOverlayBindGroup, WaveGpuRequest,
    WavePipeline, device_step, differencing_sample_due, probe_sample_due,
};

// `ShaderBuffer::from(T)` serializes into an owned byte vector and then copies
// that vector once more through `ShaderBuffer::new`. Canonical generations can
// exceed 80 MiB, so doing that for every handoff creates a visible main-thread
// pause. `set_data` keeps the serializer's owned vector directly.
//
// The buffers live in the render world alone. Nothing reads or changes one on
// the CPU once it is added - every readback goes through the device - and the
// default usage kept the whole layout as a main-world copy for the
// generation's life, about as much as the solver's own operator at 130k DOFs,
// on top of a full clone made to extract it.
macro_rules! shader_buffer {
    ($value:expr) => {{
        let mut buffer = ShaderBuffer::default();
        buffer.set_data($value);
        buffer.asset_usage = RenderAssetUsages::RENDER_WORLD;
        buffer
    }};
}

macro_rules! add_shader_buffer {
    ($assets:expr, $value:expr) => {
        $assets.add(shader_buffer!($value))
    };
}

pub const CANONICAL_GPU_LAYOUT_VERSION: u32 = 7;
pub const CANONICAL_GPU_STORAGE_BINDINGS: usize = 8;
/// The width of the step's and the handoff's workgroups, every shader's
/// `WORKGROUP_SIZE`; `the_workgroup_widths_agree_with_the_shaders` holds them.
pub const CANONICAL_GPU_WORKGROUP_SIZE: u32 = 128;
/// The width of the recorders' and the far field's workgroups.
pub const RECORDER_WORKGROUP_SIZE: u32 = 64;
/// The most workgroups one dispatch launches along a dimension, WebGPU's
/// portable `maxComputeWorkgroupsPerDimension`. Each boundary pass gives every
/// trace node a workgroup of its own, so this is the longest outgoing trace the
/// device takes; the passes themselves stride over any length.
pub const CANONICAL_GPU_MAX_WORKGROUPS: usize = 65_535;

const NO_INDEX: u32 = u32::MAX;
const FORCE_KIND_GAP: u32 = 1;
/// Nodes a slice of a per-node entry table interleaves, the shader's
/// `ENTRY_SLICE`; see `pack_entry_slices`.
const ENTRY_SLICE: usize = 32;
/// The values [`pack_scalars`] and [`pack_transfer_scalars`] pack between
/// stops.
const SCALAR_SLICE: usize = 4096;
const MODE_WORDS: usize = 12;
const EVENT_NONE: u32 = 0;
const EVENT_PRIMARY_PULSE: u32 = 1;
const EVENT_GRID_FILTER: u32 = 2;
const EVENT_LINEAR_LAW_PATCH: u32 = 3;
const EVENT_MAINTENANCE: u32 = 4;
const EVENT_SOURCE_PATCH: u32 = 5;
const EVENT_SOURCE_WEIGHT_PATCH: u32 = 6;
const EVENT_TEMPORAL_SWITCH: u32 = 7;
const EVENT_TEMPORAL_LAW_PATCH: u32 = 8;
const EVENT_FLUX_MAINTENANCE: u32 = 9;

/// An event kind's name, for a fixture's diagnostics.
pub(crate) fn event_kind_name(kind: u32) -> &'static str {
    match kind {
        EVENT_NONE => "no event",
        EVENT_PRIMARY_PULSE => "pulse",
        EVENT_GRID_FILTER => "grid filter",
        EVENT_LINEAR_LAW_PATCH => "law patch",
        EVENT_MAINTENANCE => "maintenance",
        EVENT_SOURCE_PATCH => "source patch",
        EVENT_SOURCE_WEIGHT_PATCH => "source weight patch",
        EVENT_TEMPORAL_SWITCH => "temporal switch",
        EVENT_TEMPORAL_LAW_PATCH => "temporal law patch",
        EVENT_FLUX_MAINTENANCE => "flux maintenance",
        _ => "unknown event",
    }
}
const RESIDENT_FILTER_DISPATCHES: u64 = 7;
const RESIDENT_FILTER_ACCOUNTING_DISPATCHES: u64 = 1;
const TRANSFER_LAYOUT_VERSION: u32 = 5;
/// The tenth word locates the integrated-field rows (Gate O), the eleventh
/// the edited carriers' phase steps.
const TRANSFER_HEADER_WORDS: usize = 11;
/// A complementary block: the old element, then its weights in six rows of
/// six, one row for each of the new element's samples.
const VECTOR_BLOCK_WORDS: usize = 10;
const HANDOFF_RECEIPT_MAGIC: u32 = 0x4841_4e44;
const DRIVE_TARGET_PARAMETERS: u32 = 1 << 31;
const DRIVE_INDEX_MASK: u32 = !DRIVE_TARGET_PARAMETERS;
/// A drive record: carrier, runtime and pulse window for each of the two
/// runtime slots. The runtime word is the kind, the integrated-rate anchor,
/// the pulse shape and, in a patch upload, the low half of a pulse's start;
/// in a patch upload a harmonic's carrier phase is the edit's phase step.
const DRIVE_WORDS: usize = 6;
const DRIVE_HARMONIC: u32 = 0;
const DRIVE_INTEGRATED: u32 = 1;
const DRIVE_PULSE: u32 = 2;
const PULSE_FLAT_TOP: u32 = 0;
const PULSE_GAUSSIAN: u32 = 1;
const PULSE_SINC: u32 = 2;
/// A prescribed node's `boundary.z`: the pin bit, two bits of pulse shape,
/// and above them one plus the index of the node's own pulse window, which
/// follow the drive records.
const PRESCRIBED_SHAPE_SHIFT: u32 = 1;
const PRESCRIBED_RECORD_SHIFT: u32 = 3;
const TEMPORAL_TABLE_VERSION: u32 = 2;
const TEMPORAL_ENABLED: u32 = 1;
const TEMPORAL_COEFFICIENT_WORDS: usize = 4;
const TEMPORAL_RUNTIME_WORDS_PER_SLOT: usize = 3;
const TEMPORAL_RUNTIME_SLOTS: usize = 2;
/// A material's runtime record: its two slots, then one gate window per lane,
/// `(start, repeat, half duration, shape parameter)`, as a pulsed signal's.
/// A gate is authored and not stamped, so it needs no second copy; the clock
/// rebase and a handoff move its start in place.
const TEMPORAL_RUNTIME_GATE_WORD: usize = TEMPORAL_RUNTIME_WORDS_PER_SLOT * TEMPORAL_RUNTIME_SLOTS;
const TEMPORAL_RUNTIME_WORDS_PER_MATERIAL: usize = TEMPORAL_RUNTIME_GATE_WORD + 4;
const TEMPORAL_DRIVE_NONE: u32 = 0;
const TEMPORAL_DRIVE_PUMP: u32 = 1;
const TEMPORAL_DRIVE_CRYSTAL: u32 = 2;
const TEMPORAL_DRIVE_TRAVELLING: u32 = 3;
const TEMPORAL_HAS_ALTERNATE: u32 = 1;
const TEMPORAL_INVERTED: u32 = 2;
/// A record's field law, in its flag bits. The fourth record word carries the
/// law's parameters: `(χ, saturation, amplitude bound or 0, minimum ḡ)`.
const TEMPORAL_FIELD_KERR: u32 = 4;
const TEMPORAL_FIELD_SATURABLE: u32 = 8;
/// Control flag: the wall's trace carries a field law, so each kick runs the
/// Newton linearization below around the linear trace solve.
const NONLINEAR_TRACE_FLAG: u32 = 16;
/// Control flag: some record carries a field law, so the per-stage caches of
/// nodal fields and sample secants exist and the step fills them.
const FIELD_LAWS_FLAG: u32 = 32;
/// A time-driven generation that carries loss evaluates each loss stage's
/// rates from its loss records, at the stage's own instant, instead of the
/// fractions packed at compile time: a driven channel moves its rate, and a
/// node shared by materials whose masses move weighs their rates by the
/// masses in force.
const LOSS_RECORDS_FLAG: u32 = 64;
/// Gate O: the generation carries the integrated field `r`, one auxiliary
/// word per node after the gap and outgoing lanes, and one restoring record
/// per primary coefficient record.
const RESTORING_FLAG: u32 = 128;
/// M0: the generation steps the fourth-order scheme
/// (`docs/spikes/funfern-fourth-order-step.md`), with one word per node and
/// one per sample after the secant words for its passes.
const FOURTH_ORDER_FLAG: u32 = 256;
/// The fourth-order correction sits in the kicks, beside a stiffness-side
/// field law, rather than in the drift.
const KICK_FORM_FLAG: u32 = 512;
/// The walls step by the trapezoid rule around the kicks
/// (`docs/spikes/funfern-outgoing-wall-step-spike.md`), the state's
/// `CanonicalWallStep::Trapezoid`.
const TRAPEZOID_WALL_FLAG: u32 = 1024;
/// A trace row is prescribed: the wall's solve holds it.
const PRESCRIBED_TRACE_FLAG: u32 = 8;
/// The nodes keep their constitutive force between kicks, where no
/// complementary loss moves `b` between them.
const FORCE_CACHE_FLAG: u32 = 4;
/// The short-wave split's passes a step: field and stresses before the first
/// kick, which applies them; field, stresses, predict, stresses and apply
/// after the second.
const SHORT_WAVE_DISPATCHES: usize = 7;
/// A loss record whose rate is van der Pol's, `β(u²/a² − 1)`.
const TEMPORAL_LOSS_VAN_DER_POL: u32 = 16;
/// A record whose drive runs under its lane's gate window, with the
/// envelope's shape in the two bits above.
const TEMPORAL_GATED: u32 = 32;
const TEMPORAL_GATE_SHAPE_SHIFT: u32 = 6;
const RESTORING_KLEIN_GORDON: u32 = 1;
const RESTORING_SINE_GORDON: u32 = 2;
const RESTORING_PHI4: u32 = 3;
/// Linear trace solves per kick on a nonlinear wall. The f64 reference
/// converges in three for the fixtures measured (1134 of 1217 kicks) and four
/// for the rest; the finalize pass rejects a kick whose last step has not
/// settled, so this is a budget with a detected overrun, not a hope.
const NONLINEAR_TRACE_SOLVES: usize = 4;
/// Last state-buffer word identifies the accepted lane and clock at the exact
/// instant that buffer was copied. State and control are separate asynchronous
/// readbacks, so the host must not combine their independently arriving values.
const SNAPSHOT_METADATA_MAGIC: f32 = 8_675_309.0;

const _: () = assert!(CANONICAL_GPU_STORAGE_BINDINGS <= 8);

/// The longest a clock epoch runs. The device's epoch-local time is one f32,
/// `steps × dt`, which every source, wall, pump, gate and Switch reads: near
/// 256 s, the epoch it ran to before C8.3, it was 1.5e-5 s apart and a 5 Hz
/// wall read 3.7e-4 off late in an epoch against 3.9e-6 early in it (C8.3,
/// 2026-11-12); near 16 s it is 9.5e-7 s apart.
pub const EPOCH_SECONDS: f64 = 16.0;

/// The steps an epoch holds at `time_step` as the device holds it: the
/// largest power of two of them that fits in [`EPOCH_SECONDS`], and at most
/// 2^16. A power of two makes the epoch's time, `steps × dt`, exact in f32,
/// so the device's rebase moves the origin, the pulses' starts and the
/// Switches' ramps on by exactly the time that passed; a count one short of
/// 256 s rounded it at f32's spacing there, 1.7e-5 s a rebase at 1/120 s,
/// into the clock for good (C8.3).
pub fn epoch_steps(time_step: f64) -> u32 {
    let time_step = f64::from(time_step as f32);
    let mut steps = 1_u32;
    while steps < 1 << 16 && f64::from(2 * steps) * time_step <= EPOCH_SECONDS {
        steps *= 2;
    }
    steps
}

/// `time_step` as the device runs it: the f32 at or below it, so that a
/// stability limit it rounds still holds. The device steps in f32 and the
/// host's clock counts the step in f64: at a step f32 rounds they ran apart,
/// 4.4e-10 s a step at 1/120 s, which each rebase kept (C8.3). The app paces
/// its step through this, so its clock, its state and the CPU reference
/// count what the device steps; the clock takes the step it is given, which
/// must be the state's.
pub fn device_time_step(time_step: f64) -> f64 {
    let single = time_step as f32;
    f64::from(if f64::from(single) > time_step {
        single.next_down()
    } else {
        single
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalGpuClock {
    pub epoch: u64,
    pub epoch_origin_seconds: f64,
    pub step_in_epoch: u32,
    pub time_step: f64,
}

impl CanonicalGpuClock {
    pub fn initial(time_step: f64) -> Result<Self, CanonicalGpuBuildError> {
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(CanonicalGpuBuildError::InvalidClock);
        }
        Ok(Self {
            epoch: 0,
            epoch_origin_seconds: 0.0,
            step_in_epoch: 0,
            time_step,
        })
    }

    pub fn local_seconds(self) -> f64 {
        self.step_in_epoch as f64 * self.time_step
    }

    pub fn time(self) -> f64 {
        self.epoch_origin_seconds + self.local_seconds()
    }

    /// Past its epoch's steps: the device reads the last of them before it
    /// rebases, so a snapshot may carry it.
    pub fn requires_rebase(self) -> bool {
        self.step_in_epoch > epoch_steps(self.time_step)
    }

    pub fn rebased(self) -> Result<Self, CanonicalGpuBuildError> {
        self.retimed(self.time_step)
    }

    pub fn retimed(self, time_step: f64) -> Result<Self, CanonicalGpuBuildError> {
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(CanonicalGpuBuildError::InvalidClock);
        }
        Ok(Self {
            epoch: self
                .epoch
                .checked_add(1)
                .ok_or(CanonicalGpuBuildError::InvalidClock)?,
            epoch_origin_seconds: self.time(),
            step_in_epoch: 0,
            time_step,
        })
    }
}

/// What the device binds and allocates at most, which every plan is admitted
/// against before its buffers are made: past either, its bind group failed
/// validation and rendering stopped for good, with the running generation lost
/// where the scene could have been refused (GPU-7 of the 2026-10-20 review).
/// The workgroups one dimension of a dispatch holds bound the plan the same
/// way: the step's widest pass, the scratch clear's, passed 65,535 at about
/// 0.96M nodes, an 8 × 8 domain at the Fine edge reaching 63,804 (C8.2,
/// 2026-11-11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalGpuLimits {
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_compute_workgroups_per_dimension: u32,
}

impl CanonicalGpuLimits {
    /// The render device's limits, which Bevy's render plugin, added first,
    /// has put in the main world by the time a plugin finishes; none where no
    /// device is.
    pub(crate) fn of_device(world: &World) -> Option<Self> {
        world
            .get_resource::<RenderDevice>()
            .map(|device| device.limits())
            .map(|limits| Self {
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_buffer_size: limits.max_buffer_size,
                max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            })
    }

    /// Refuses a buffer of `bytes` the device cannot bind whole, naming it.
    pub(crate) fn admit(self, name: &str, bytes: usize) -> Result<(), String> {
        let limit = self
            .max_storage_buffer_binding_size
            .min(self.max_buffer_size);
        if bytes as u64 <= limit {
            return Ok(());
        }
        let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        Err(format!(
            "the {name} buffer needs {:.1} MiB, more than the {:.1} MiB this device binds",
            mib(bytes as u64),
            mib(limit)
        ))
    }

    /// Refuses a pass over `items` that `width`-wide workgroups cannot cover
    /// in one dimension, naming it.
    pub(crate) fn admit_dispatch(self, name: &str, items: usize, width: u32) -> Result<(), String> {
        let groups = items.div_ceil(width.max(1) as usize);
        let limit = self.max_compute_workgroups_per_dimension;
        if groups <= limit as usize {
            return Ok(());
        }
        Err(format!(
            "the {name} needs {groups} workgroups, more than the {limit} this device dispatches \
             in one dimension"
        ))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CanonicalGpuBuildError {
    InvalidClock,
    InvalidLayout(&'static str),
    Unrepresentable(&'static str),
    Core(WaveError),
}

impl From<WaveError> for CanonicalGpuBuildError {
    fn from(value: WaveError) -> Self {
        Self::Core(value)
    }
}

#[derive(Clone, Copy, Default, ShaderType)]
pub(crate) struct GpuCanonicalControl {
    /// node, complementary sample, auxiliary scalar, total state-word counts.
    pub counts_a: UVec4,
    /// gap, trace, mode and active-mode counts.
    pub counts_b: UVec4,
    /// force contribution, source contribution, source drive and component counts.
    pub counts_c: UVec4,
    /// gap-record, drive-record, trace-record and mode-record word offsets.
    pub table_offsets: UVec4,
    /// Trace-matrix scalar, inverse-Schur scalar, boundary-word and scratch-word offsets.
    pub boundary_offsets: UVec4,
    /// Accepted epoch low/high, step in epoch and monotonic accepted-step serial.
    pub clock_u32: UVec4,
    /// dt, accepted local seconds, candidate local seconds and maximum admitted dt.
    pub clock_f32: Vec4,
    /// Accepted and candidate epoch origins as compensated f32 high/low pairs.
    pub clock_origin: Vec4,
    /// Accepted event serial, candidate event serial, operation and flags.
    pub event: UVec4,
    /// Last processed event serial/kind, accepted flag and rejection reason.
    pub event_result: UVec4,
    /// Source, law, pulse and maintenance runtime serials.
    pub runtime_serials: UVec4,
    /// Independent accepted slots for source and future material runtime tables.
    pub runtime_slots: UVec4,
    /// Accepted source/prescribed work, primary loss and complementary loss.
    pub accepted_accounting_a: Vec4,
    /// Accepted boundary loss, filter removal, maintenance and edit exchange.
    pub accepted_accounting_b: Vec4,
    /// Candidate counterparts of `accepted_accounting_a`.
    pub candidate_accounting_a: Vec4,
    /// Candidate counterparts of `accepted_accounting_b`.
    pub candidate_accounting_b: Vec4,
    /// The resident filter's strength, orientation, half step and quarter step.
    pub evolution: Vec4,
    /// Gate O: accepted active gain (x); the other lanes are reserved.
    pub accepted_accounting_c: Vec4,
    /// Candidate counterpart of `accepted_accounting_c`.
    pub candidate_accounting_c: Vec4,
}

#[derive(Clone, Copy, Default, ShaderType)]
pub(crate) struct GpuCanonicalStatus {
    /// WGSL declares these four lanes as separate atomic<u32> values.
    pub words: UVec4,
    /// Handoff completion marker followed by reserved transaction lanes.
    pub transaction: UVec4,
}

#[derive(Clone, Copy, Default, ShaderType)]
pub(crate) struct GpuCanonicalStateWord {
    /// Primary/auxiliary: accepted, candidate, scratch, scratch.
    /// Complementary: accepted xy, candidate xy.
    pub values: Vec4,
}

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(crate) struct GpuCanonicalNode {
    /// Mass, inverse mass, accepted and candidate half-stage loss fractions.
    pub mass_loss: Vec4,
    /// Absolute packed-table starts/counts for force and source contributions.
    pub ranges: UVec4,
    /// Trace position, component, the pin's flags (`PRESCRIBED_SHAPE_SHIFT`,
    /// `PRESCRIBED_RECORD_SHIFT`), and whether van der Pol makes the node
    /// active.
    pub boundary: UVec4,
    /// A pin's carrier: offset, amplitude, angular frequency and phase, the
    /// phase anchored at the epoch origin for a harmonic and at the centre of
    /// the pulse for a pulse.
    pub prescribed: Vec4,
    /// First-order damping, geometric support and the grid filter's reach
    /// `1/Λ̃`; the last lane is reserved.
    pub damping_support: Vec4,
    /// Absolute packed-table start/count for the static compatible stiffness.
    pub stiffness: UVec4,
}

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(crate) struct GpuCanonicalSample {
    pub nodes_a: UVec4,
    pub nodes_b: UVec4,
    pub curls_01: Vec4,
    pub curls_23: Vec4,
    pub curls_45: Vec4,
    /// Curl 6 xy, accepted and candidate half-stage loss fractions.
    pub curl_6_loss: Vec4,
    /// inverse constitutive tensor xx, xy, yy and integration weight.
    pub constitutive: Vec4,
}

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(crate) struct GpuCanonicalTableWord {
    /// Integer metadata stays in integer lanes. Floating lanes are stored by
    /// their IEEE bits and explicitly bitcast by the shader.
    pub data: UVec4,
}

#[derive(PartialEq, Clone, Copy, Default, ShaderType)]
pub(crate) struct GpuCanonicalScratchWord {
    pub values: Vec4,
}

#[derive(Clone, Copy, Default, ShaderType)]
pub(crate) struct GpuCanonicalTransferWord {
    pub data: UVec4,
}

/// One target connected component's retained share of source-component
/// integrated flux. An empty row deliberately disables total correction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanonicalComponentTransfer {
    pub sources: Vec<(u32, f64)>,
}

/// Stable runtime correspondences prepared by the topology transaction.
/// `None` denotes a genuinely new prescribed carrier or source drive.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanonicalGpuRuntimeTransfer {
    pub components: Vec<CanonicalComponentTransfer>,
    pub prescribed_sources: Vec<Option<u32>>,
    pub drive_sources: Vec<Option<u32>>,
    pub runtime_serials: [u32; 4],
}

impl CanonicalGpuRuntimeTransfer {
    /// The same ownership with every component's total left to the
    /// interpolation. The correction keeps the constant part of the flux from
    /// drifting across repeated remeshes of one domain, where the total it
    /// restores is the one the domain already had. An edit that changes the
    /// domain has no such total: a hole takes whatever flux was where it now
    /// is, a refilled one starts with the extension, and an area-weighted
    /// share of the old total is a guess that a travelling wave defeats -
    /// measured at 16% of the permitted correction for a hole added across a
    /// crest, against 0.02% for the interpolation it would be correcting.
    pub fn without_total_correction(mut self) -> Self {
        for component in &mut self.components {
            component.sources.clear();
        }
        self
    }

    /// The total each target component's flux keeps across the handoff, from
    /// the source's `Q`: the shares of the source components it names, or
    /// `None` where the interpolation sets it. The device forms the same
    /// totals before its correction pass.
    pub fn desired_totals(
        &self,
        source: &CanonicalWaveOperator,
        primary_flux: &[f64],
    ) -> Vec<Option<f64>> {
        let mut totals = vec![0.0; source.component_count()];
        for (value, label) in primary_flux.iter().zip(source.component_labels()) {
            totals[*label as usize] += value;
        }
        self.components
            .iter()
            .map(|component| {
                (!component.sources.is_empty()).then(|| {
                    component
                        .sources
                        .iter()
                        .map(|(source, share)| share * totals[*source as usize])
                        .sum()
                })
            })
            .collect()
    }

    pub fn identity(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
    ) -> Result<Self, CanonicalGpuBuildError> {
        if source.component_count() != target.component_count()
            || source.degrees_of_freedom() != target.degrees_of_freedom()
            || source_forcing.sources().len() != target_forcing.sources().len()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "identity runtime transfer requires matching stable layouts",
            ));
        }
        Ok(Self {
            components: (0..target.component_count())
                .map(|component| CanonicalComponentTransfer {
                    sources: vec![(component as u32, 1.0)],
                })
                .collect(),
            prescribed_sources: source_forcing
                .prescribed()
                .iter()
                .zip(target_forcing.prescribed())
                .enumerate()
                .map(|(node, (source, target))| {
                    (source.is_some() && target.is_some()).then_some(node as u32)
                })
                .collect(),
            drive_sources: (0..target_forcing.sources().len())
                .map(|drive| Some(drive as u32))
                .collect(),
            runtime_serials: [0; 4],
        })
    }

    /// Builds stable runtime ownership from the already prepared support map.
    /// Each source component's total goes out whole among the target
    /// components that draw on it, by the support each draws: geometric
    /// shares, so a split or merge does not depend on the instantaneous field
    /// being transferred.
    pub fn from_primary_transfer(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
        primary: &CanonicalPrimaryTransferMap,
        runtime_serials: [u32; 4],
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::from_primary_transfer_paced(
            source,
            target,
            source_forcing,
            target_forcing,
            primary,
            runtime_serials,
            &Pace::default(),
        ))
    }

    /// [`Self::from_primary_transfer`], stopping between units of its work.
    pub(crate) async fn from_primary_transfer_paced(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
        primary: &CanonicalPrimaryTransferMap,
        runtime_serials: [u32; 4],
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let targets = primary.targets();
        if targets.len() != target.degrees_of_freedom()
            || primary.source_support().len() != source.degrees_of_freedom()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "runtime ownership requires the generation's primary transfer map",
            ));
        }
        let mut source_support = vec![0.0; source.component_count()];
        for (support, component) in primary
            .source_support()
            .iter()
            .zip(source.component_labels())
        {
            source_support[*component as usize] += support;
        }
        let mut retained = vec![vec![0.0; source.component_count()]; target.component_count()];
        for row in &targets {
            let target_component = row.target_component as usize;
            for slot in 0..row.source_count as usize {
                let source_node = row.source_nodes[slot] as usize;
                let source_component = source.component_labels()[source_node] as usize;
                retained[target_component][source_component] +=
                    row.coefficients[slot] * primary.source_support()[source_node];
            }
            pace.tick(4 * (row.source_count as usize + 1)).await;
        }
        let drawn_from = |component: usize, support: f64| {
            let total = source_support[component];
            support > 1.0e-14 * total.max(1.0) && total > 0.0
        };
        // A share was once the support drawn over the source component's
        // own, a ratio of two meshes' areas of one component where the
        // elements' straight sides trace a curved wall each mesh its own way:
        // a component a remesh left smaller lost that fraction of its total
        // (IV-10 of the testing campaign).
        let mut drawn = vec![0.0; source.component_count()];
        for by_source in &retained {
            for (component, support) in by_source.iter().enumerate() {
                if drawn_from(component, *support) {
                    drawn[component] += support;
                }
            }
        }
        let components = retained
            .into_iter()
            .map(|by_source| CanonicalComponentTransfer {
                sources: by_source
                    .into_iter()
                    .enumerate()
                    .filter(|(component, support)| drawn_from(*component, *support))
                    .map(|(component, support)| {
                        (
                            component as u32,
                            (support / drawn[component]).clamp(0.0, 1.0),
                        )
                    })
                    .collect(),
            })
            .collect();
        pace.tick(targets.len()).await;
        let prescribed_sources = targets
            .iter()
            .enumerate()
            .map(|(target_node, row)| {
                target_forcing.prescribed()[target_node]?;
                // A row's empty slots point at node 0 with no weight: taken
                // as a donor where node 0 was prescribed, they gave a newly
                // driven node its carrier (MESH-3 of the 2026-10-20 review).
                (0..row.source_count as usize)
                    .filter(|slot| row.coefficients[*slot] != 0.0)
                    .filter_map(|slot| {
                        let source_node = row.source_nodes[slot];
                        source_forcing.prescribed()[source_node as usize]
                            .is_some()
                            .then_some((source_node, row.coefficients[slot].abs()))
                    })
                    .max_by(|left, right| left.1.total_cmp(&right.1))
                    .map(|(node, _)| node)
            })
            .collect();
        // A drive carries on the one its source authored; by position, a
        // driven side added ahead of the point source took over its phase.
        let drive_sources = target_forcing
            .keys()
            .iter()
            .map(|key| {
                source_forcing
                    .keys()
                    .iter()
                    .position(|candidate| candidate == key)
                    .map(|drive| drive as u32)
            })
            .collect();
        Ok(Self {
            components,
            prescribed_sources,
            drive_sources,
            runtime_serials,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalGpuTransferManifest {
    pub layout_version: u32,
    pub word_count: usize,
    pub bytes: usize,
    pub dispatches: usize,
    pub exact_primary: usize,
    pub exact_complementary: usize,
    pub target_components: usize,
}

#[derive(Clone)]
pub struct CanonicalGpuTransferPlan {
    pub manifest: CanonicalGpuTransferManifest,
    source_node_count: usize,
    source_sample_count: usize,
    source_gap_count: usize,
    source_outgoing_count: usize,
    target_node_count: usize,
    target_sample_count: usize,
    target_gap_count: usize,
    target_outgoing_count: usize,
    target_component_count: usize,
    source_drive_count: usize,
    target_drive_count: usize,
    source_material_runtime_count: usize,
    target_material_runtime_count: usize,
    /// Gate O: nodes carrying `r` on each side, installed by
    /// [`CanonicalGpuTransferPlan::with_integrated_field`].
    source_integrated_count: usize,
    target_integrated_count: usize,
    words: Vec<GpuCanonicalTransferWord>,
}

#[derive(Clone)]
pub struct CanonicalGpuLiveEvent {
    kind: u32,
    serial: u32,
    dispatches: u64,
    upload: Vec<GpuCanonicalTableWord>,
}

impl CanonicalGpuLiveEvent {
    pub fn primary_pulse(
        operator: &CanonicalWaveOperator,
        field_increment: &[f64],
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        if field_increment.len() != operator.degrees_of_freedom() {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live pulse must cover every primary node",
            ));
        }
        // Uploaded as the authored field increment. The device scales it by
        // the nodal mass at the boundary the event lands on, which is the only
        // place a driven medium's mass is known. See `live_event_stage`.
        let values = field_increment
            .iter()
            .map(|increment| finite_f32(*increment, "live primary pulse"))
            .collect::<Result<Vec<_>, _>>()?;
        Self::scalar_payload(EVENT_PRIMARY_PULSE, serial, 5, &values, 0)
    }

    pub fn maintenance(
        integrated_correction: &[f64],
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let values = integrated_correction
            .iter()
            .copied()
            .map(|value| finite_f32(value, "live maintenance correction"))
            .collect::<Result<Vec<_>, _>>()?;
        Self::scalar_payload(EVENT_MAINTENANCE, serial, 5, &values, 0)
    }

    /// Adds `increment` to the complementary flux, sample by sample, booked
    /// as maintenance. The app takes away the stationary part a handoff left,
    /// which pushes no node, so the field moves on as it would have.
    pub fn flux_maintenance(
        operator: &CanonicalWaveOperator,
        increment: &[Point2],
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        if increment.len() != operator.complementary_degrees_of_freedom() {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a flux maintenance must cover every complementary sample",
            ));
        }
        let mut upload = Vec::with_capacity(increment.len() + 1);
        upload.push(GpuCanonicalTableWord {
            data: UVec4::new(
                EVENT_FLUX_MAINTENANCE,
                serial,
                usize_u32(increment.len())?,
                0,
            ),
        });
        for value in increment {
            upload.push(GpuCanonicalTableWord {
                data: UVec4::new(
                    finite_f32(value.x, "live flux maintenance")?.to_bits(),
                    finite_f32(value.y, "live flux maintenance")?.to_bits(),
                    0,
                    0,
                ),
            });
        }
        Ok(Self {
            kind: EVENT_FLUX_MAINTENANCE,
            serial,
            dispatches: 5,
            upload,
        })
    }

    pub fn grid_filter(strength: f64, serial: u32) -> Result<Self, CanonicalGpuBuildError> {
        if !strength.is_finite() || !(0.0..=GRID_SCALE_FILTER_LIMIT).contains(&strength) {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "grid-filter strength is outside the range its bound admits",
            ));
        }
        Self::scalar_payload(
            EVENT_GRID_FILTER,
            serial,
            7,
            &[],
            finite_f32(strength, "grid-filter strength")?.to_bits(),
        )
    }

    pub fn linear_loss_patch(
        time_step: f64,
        primary_rates: &[f64],
        complementary_rates: &[f64],
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let values = primary_rates
            .iter()
            .chain(complementary_rates)
            .map(|rate| loss_fraction(*rate, 0.5 * time_step, "live linear loss"))
            .collect::<Result<Vec<_>, _>>()?;
        let has_loss = values.iter().any(|value| *value != 0.0);
        let complementary_zero = values[primary_rates.len()..]
            .iter()
            .all(|value| *value == 0.0);
        let event = Self::scalar_payload(
            EVENT_LINEAR_LAW_PATCH,
            serial,
            5,
            &values,
            u32::from(has_loss) | (u32::from(complementary_zero) << 2),
        )?;
        Ok(event)
    }

    /// Rewrites the running drives of `current` as `target` authors them.
    /// A harmonic's carrier runs on through the edit, and its phase steps by
    /// as much as the authored phase did. A pulse train's start is reduced by
    /// its repeat against `origin_seconds`, the device clock's origin as the
    /// host last read it, and the device moves it onto its own origin part by
    /// part: exact at that origin, and to f32's spacing at the distance from
    /// it within an epoch. Reduced against zero, the device formed it as one
    /// f32 at the run's age: 10 hours in, a pulse landed 1.1 ms off (GPU-8 of
    /// the 2026-10-20 review).
    pub fn source_patch(
        current: &CanonicalForcing,
        target: &CanonicalForcing,
        time_step: f64,
        origin_seconds: f64,
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        if current.sources().len() != target.sources().len() {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live source patch must keep the generation's drives",
            ));
        }
        let clock = CanonicalGpuClock {
            epoch_origin_seconds: origin_seconds,
            ..CanonicalGpuClock::initial(time_step)?
        };
        let mut upload = vec![GpuCanonicalTableWord {
            data: UVec4::new(
                EVENT_SOURCE_PATCH,
                serial,
                usize_u32(target.sources().len())?,
                0,
            ),
        }];
        for (current, target) in current.sources().iter().zip(target.sources()) {
            let mut words = patched_drive(current.drive(), target.drive(), clock)?;
            // The device takes a pulse's start as an absolute pair, the
            // window's first lane and the runtime word's last: packed beside
            // the origin, what it subtracts its own from is small.
            if drive_signal(target.drive()).is_pulsed() {
                for slot in [0, 3] {
                    let relative = f64::from(f32::from_bits(words[slot + 2].data.x))
                        + f64::from(f32::from_bits(words[slot + 1].data.w));
                    let start = origin_seconds + relative;
                    let high = finite_f32(start, "pulse start")?;
                    words[slot + 2].data.x = high.to_bits();
                    words[slot + 1].data.w =
                        finite_f32(start - f64::from(high), "pulse start residual")?.to_bits();
                }
            }
            upload.extend(words);
        }
        Ok(Self {
            kind: EVENT_SOURCE_PATCH,
            serial,
            dispatches: 4,
            upload,
        })
    }

    pub fn source_weight_patch(
        current: &CanonicalForcing,
        target: &CanonicalForcing,
        time_step: f64,
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        if current.prescribed() != target.prescribed()
            || current.sources().len() != target.sources().len()
            || current
                .sources()
                .iter()
                .zip(target.sources())
                .any(|(current, target)| {
                    current.weights().len() != target.weights().len()
                        || current.support() != target.support()
                })
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live source-weight patch must preserve structural forcing support",
            ));
        }
        let clock = CanonicalGpuClock::initial(time_step)?;
        let weight_count = target
            .sources()
            .iter()
            .map(|source| {
                source
                    .support()
                    .iter()
                    .filter(|supported| **supported)
                    .count()
            })
            .sum::<usize>();
        let mut upload = vec![GpuCanonicalTableWord {
            data: UVec4::new(
                EVENT_SOURCE_WEIGHT_PATCH,
                serial,
                usize_u32(target.sources().len())?,
                usize_u32(weight_count)?,
            ),
        }];
        for (current, target) in current.sources().iter().zip(target.sources()) {
            upload.extend(patched_drive(current.drive(), target.drive(), clock)?);
        }
        let node_count = target.prescribed().len();
        for node in 0..node_count {
            for source in target.sources() {
                let weight = source.weights()[node];
                if source.support()[node] {
                    upload.push(GpuCanonicalTableWord {
                        data: UVec4::new(
                            finite_f32(weight, "live source weight")?.to_bits(),
                            0,
                            0,
                            0,
                        ),
                    });
                }
            }
        }
        Ok(Self {
            kind: EVENT_SOURCE_WEIGHT_PATCH,
            serial,
            dispatches: 5,
            upload,
        })
    }

    /// Begins or reverses one material-wide Switch at the actual accepted GPU
    /// boundary. The upload deliberately contains no host timestamp: the
    /// shader samples the accepted ramp and stamps the new local-time anchor
    /// in the same zero-duration transaction that publishes the runtime slot.
    pub fn temporal_switch(
        state: &CanonicalTemporalWaveState,
        material: MaterialId,
        switched: bool,
        duration: f64,
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::temporal_switch_in(state.runtime(), material, switched, duration, serial)
    }

    /// The same event from the runtime bank alone, which is what an
    /// application holding no CPU state has: the record's index is all the
    /// upload names, and every generation compiles its records in the order
    /// of this bank.
    pub fn temporal_switch_in(
        runtime: &CanonicalMaterialRuntimeState,
        material: MaterialId,
        switched: bool,
        duration: f64,
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        if !duration.is_finite() || duration < 0.0 {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a material Switch duration must be finite and nonnegative",
            ));
        }
        let runtime_index = runtime
            .records()
            .binary_search_by_key(&material, |record| record.material())
            .map_err(|_| {
                CanonicalGpuBuildError::InvalidLayout(
                    "a material Switch must name a compiled runtime record",
                )
            })?;
        Ok(Self {
            kind: EVENT_TEMPORAL_SWITCH,
            serial,
            dispatches: 4,
            upload: vec![
                GpuCanonicalTableWord {
                    data: UVec4::new(
                        EVENT_TEMPORAL_SWITCH,
                        serial,
                        usize_u32(runtime_index)?,
                        u32::from(switched),
                    ),
                },
                GpuCanonicalTableWord {
                    data: UVec4::new(
                        finite_f32(duration, "material Switch duration")?.to_bits(),
                        0,
                        0,
                        0,
                    ),
                },
            ],
        })
    }

    /// Builds a same-layout field-linear temporal-law update. Carrier phases
    /// are preserved at the eventual GPU commit boundary, including frequency
    /// edits; explicit authored phase jumps require a new generation for now.
    pub fn temporal_law_patch(
        current: &CanonicalGpuPlan,
        target: &CanonicalGpuPlan,
        serial: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        let current_manifest =
            current
                .manifest
                .temporal
                .ok_or(CanonicalGpuBuildError::InvalidLayout(
                    "a temporal-law patch requires a temporal source generation",
                ))?;
        let target_manifest =
            target
                .manifest
                .temporal
                .ok_or(CanonicalGpuBuildError::InvalidLayout(
                    "a temporal-law patch requires a temporal target generation",
                ))?;
        if current_manifest.primary_record_count != target_manifest.primary_record_count
            || current_manifest.complementary_record_count
                != target_manifest.complementary_record_count
            || current_manifest.runtime_record_count != target_manifest.runtime_record_count
            || current_manifest.coefficient_words != TEMPORAL_COEFFICIENT_WORDS
            || target_manifest.coefficient_words != TEMPORAL_COEFFICIENT_WORDS
            || current.node_count != target.node_count
            || current.sample_count != target.sample_count
            || current.time_step != target.time_step
            || current.temporal_runtime_materials != target.temporal_runtime_materials
            || !same_nodes_but_reach(&current.nodes, &target.nodes)
            || current.samples != target.samples
            || current_manifest.header_offset != target_manifest.header_offset
            || current.tables[..current_manifest.header_offset]
                != target.tables[..target_manifest.header_offset]
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live temporal-law patch must preserve the compiled static layout",
            ));
        }
        if target.control.clock_f32.x > target.control.clock_f32.w {
            return Err(CanonicalGpuBuildError::InvalidClock);
        }
        // The patch uploads coefficient records only. Loss records, their
        // drives and the flag that reads them belong to the generation, so a
        // change there takes a new one.
        let loss_block = |plan: &CanonicalGpuPlan, header_offset: usize| {
            let losses = plan.tables[header_offset + 2].data;
            (
                plan.control.boundary_offsets.w & LOSS_RECORDS_FLAG,
                plan.tables[losses.x as usize..].to_vec(),
            )
        };
        if loss_block(current, current_manifest.header_offset)
            != loss_block(target, target_manifest.header_offset)
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live temporal-law patch cannot change a loss channel",
            ));
        }

        let current_header = current.tables[current_manifest.header_offset].data;
        let target_header = target.tables[target_manifest.header_offset].data;
        let current_records = temporal_coefficient_records(current, current_header)?;
        let target_records = temporal_coefficient_records(target, target_header)?;
        if current_records.len() != target_records.len()
            || current_records
                .iter()
                .zip(&target_records)
                .any(|(current, target)| {
                    let current = current[0].data;
                    let target = target[0].data;
                    current.x != target.x || current.y != target.y || current.z != target.z
                })
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a live temporal-law patch cannot change material ownership or drive kind",
            ));
        }
        // Nor a field law, its kind or its parameters: the patch rewrites the
        // records the samples read, while the nodes, the filter and the
        // energy keep the generation's map (GPU-12 of the 2026-10-20 review).
        if current_records
            .iter()
            .zip(&target_records)
            .any(|(current, target)| {
                (current[0].data.w ^ target[0].data.w)
                    & (TEMPORAL_FIELD_KERR | TEMPORAL_FIELD_SATURABLE)
                    != 0
                    || current[3].data != target[3].data
            })
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a field law changes by a generation transition",
            ));
        }
        // A gate is a function of absolute time, with its start on the
        // epoch; the patch carries neither, and the app takes a new
        // generation for every material edit anyway.
        if current_records
            .iter()
            .chain(&target_records)
            .any(|record| record[0].data.w & TEMPORAL_GATED != 0)
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a gated drive changes by a generation transition",
            ));
        }
        if current_records
            .iter()
            .zip(&target_records)
            .any(|(current, target)| current[2].data.z != target[2].data.z)
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "an explicit temporal phase edit requires a generation transition",
            ));
        }

        let mut upload = Vec::with_capacity(
            2 + target_records.len() * TEMPORAL_COEFFICIENT_WORDS
                + target_manifest.runtime_record_count,
        );
        upload.push(GpuCanonicalTableWord {
            data: UVec4::new(
                EVENT_TEMPORAL_LAW_PATCH,
                serial,
                usize_u32(target_manifest.primary_record_count)?,
                usize_u32(target_manifest.complementary_record_count)?,
            ),
        });
        upload.push(GpuCanonicalTableWord {
            data: UVec4::new(
                usize_u32(target_manifest.runtime_record_count)?,
                TEMPORAL_COEFFICIENT_WORDS as u32,
                target.control.clock_f32.w.to_bits(),
                0,
            ),
        });
        upload.extend(target_records.into_iter().flatten());
        let target_runtime_offset = target_header.w as usize;
        let target_slot = (target.control.runtime_slots.y & 1) as usize;
        for runtime in 0..target_manifest.runtime_record_count {
            let word = target_runtime_offset
                + runtime * TEMPORAL_RUNTIME_WORDS_PER_MATERIAL
                + target_slot * TEMPORAL_RUNTIME_WORDS_PER_SLOT
                + 2;
            upload.push(target.tables[word]);
        }
        // The target's filter reach, which bounds its own trajectory rather
        // than the one it replaces, lands with its records.
        upload.extend(target.nodes.iter().map(|node| GpuCanonicalTableWord {
            data: UVec4::new(node.damping_support.z.to_bits(), 0, 0, 0),
        }));
        Ok(Self {
            kind: EVENT_TEMPORAL_LAW_PATCH,
            serial,
            dispatches: 5,
            upload,
        })
    }

    fn scalar_payload(
        kind: u32,
        serial: u32,
        dispatches: u64,
        values: &[f32],
        flags: u32,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::validate_serial(serial)?;
        let mut upload = Vec::with_capacity(values.len() + 1);
        upload.push(GpuCanonicalTableWord {
            data: UVec4::new(kind, serial, usize_u32(values.len())?, flags),
        });
        upload.extend(values.iter().map(|value| GpuCanonicalTableWord {
            data: UVec4::new(value.to_bits(), 0, 0, 0),
        }));
        Ok(Self {
            kind,
            serial,
            dispatches,
            upload,
        })
    }

    fn validate_serial(serial: u32) -> Result<(), CanonicalGpuBuildError> {
        if serial == 0 {
            Err(CanonicalGpuBuildError::InvalidLayout(
                "live canonical events require a nonzero serial",
            ))
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanonicalGpuByteReport {
    pub control: usize,
    pub status: usize,
    pub state: usize,
    pub nodes: usize,
    pub samples: usize,
    pub tables: usize,
    pub scratch: usize,
    pub boundary: usize,
}

impl CanonicalGpuByteReport {
    pub fn steady_bytes(self) -> usize {
        self.control
            + self.status
            + self.state
            + self.nodes
            + self.samples
            + self.tables
            + self.scratch
            + self.boundary
    }

    pub fn accepted_state_bytes(self, plan: &CanonicalGpuPlan) -> usize {
        plan.node_count * size_of::<f32>()
            + plan.sample_count * size_of::<[f32; 2]>()
            + plan.auxiliary_count * size_of::<f32>()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalGpuLayoutManifest {
    pub version: u32,
    pub storage_bindings: usize,
    pub state_word_stride: usize,
    pub node_stride: usize,
    pub sample_stride: usize,
    pub table_word_stride: usize,
    pub accepted_primary_offset: usize,
    pub accepted_complementary_offset: usize,
    pub accepted_auxiliary_offset: usize,
    pub candidate_primary_lane: usize,
    pub candidate_complementary_lane: usize,
    pub candidate_auxiliary_lane: usize,
    pub dispatches_per_step: usize,
    pub event_dispatches: usize,
    pub bytes: CanonicalGpuByteReport,
    pub temporal: Option<CanonicalGpuTemporalManifest>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalGpuTemporalManifest {
    pub header_offset: usize,
    pub primary_record_offset: usize,
    pub complementary_record_offset: usize,
    pub runtime_record_offset: usize,
    pub primary_record_count: usize,
    pub complementary_record_count: usize,
    pub runtime_record_count: usize,
    pub coefficient_words: usize,
    pub runtime_words_per_material: usize,
}

#[derive(Clone)]
pub struct CanonicalGpuPlan {
    pub manifest: CanonicalGpuLayoutManifest,
    pub node_count: usize,
    pub sample_count: usize,
    pub auxiliary_count: usize,
    pub trace_count: usize,
    pub mode_count: usize,
    /// Diagonal-preconditioned passes the trace solve runs, from the factor's
    /// own contraction bound. Zero without an outgoing boundary.
    pub trace_sweeps: usize,
    /// Whether the trace solve applies a packed inverse in one pass instead of
    /// sweeping: a generation whose mass cannot move and whose wall holds no
    /// prescribed row.
    pub trace_direct: bool,
    /// Whether the resident grid filter is validated for this generation: any
    /// the stepper composes, fixed, driven or field-dependent, as on the CPU
    /// reference.
    grid_filter_admitted: bool,
    /// Whether any record carries a field law. Pulses and law patches are
    /// refused on such a generation until their device stages read the
    /// nonlinear maps; the filter reads them through its site pass.
    pub field_laws: bool,
    /// Whether a coefficient varies in time or follows its field: the
    /// painted field is then the flux read through the maps, which the device
    /// reads after a frame's steps (`paint_node_fields`) and the live copy
    /// carries, rather than the host reading every node for every picture.
    pub painted_field: bool,
    /// Gate O: the generation carries a short-wave viscosity, split about
    /// the core: two passes before the first kick, which applies the first
    /// half, and five after the second, on a word a node after the
    /// fourth-order ones.
    pub short_wave: bool,
    /// Gate O: nodes carrying the integrated field `r`, the tail of the
    /// auxiliary lanes. Zero without a restoring law.
    pub integrated_count: usize,
    needs_loss_stages: bool,
    needs_accounting: bool,
    event_kind: u32,
    time_step: f64,
    temporal_runtime_materials: Vec<MaterialId>,
    pub(crate) control: GpuCanonicalControl,
    pub(crate) status: GpuCanonicalStatus,
    pub(crate) state: Vec<GpuCanonicalStateWord>,
    pub(crate) nodes: Vec<GpuCanonicalNode>,
    pub(crate) samples: Vec<GpuCanonicalSample>,
    pub(crate) tables: Vec<GpuCanonicalTableWord>,
    pub(crate) scratch: Vec<GpuCanonicalScratchWord>,
    pub(crate) boundary: Vec<GpuCanonicalTableWord>,
}

impl CanonicalGpuPlan {
    /// The most items one of the generation's passes spreads over
    /// [`CANONICAL_GPU_WORKGROUP_SIZE`]-wide workgroups: every count the
    /// encoder dispatches by, the scratch clear's the widest on any mesh.
    pub fn widest_dispatch(&self) -> usize {
        let counts = &self.control;
        [
            self.scratch.len(),
            counts.counts_a.w as usize,
            (counts.counts_a.x + counts.counts_a.y + counts.counts_b.z) as usize,
            counts.counts_b.x as usize,
            counts.counts_c.z as usize,
            self.manifest
                .temporal
                .map_or(0, |temporal| temporal.runtime_record_count),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// Each buffer the plan's install binds, by name and size, measured on
    /// the words themselves: the manifest's report leaves out the temporal
    /// runtime bank, which the state buffer carries.
    pub fn buffer_bytes(&self) -> [(&'static str, usize); 9] {
        [
            ("control", size_of::<GpuCanonicalControl>()),
            ("status", size_of::<GpuCanonicalStatus>()),
            (
                "state",
                self.state.len() * size_of::<GpuCanonicalStateWord>(),
            ),
            ("node", self.nodes.len() * size_of::<GpuCanonicalNode>()),
            (
                "sample",
                self.samples.len() * size_of::<GpuCanonicalSample>(),
            ),
            (
                "table",
                self.tables.len() * size_of::<GpuCanonicalTableWord>(),
            ),
            (
                "scratch",
                self.scratch.len() * size_of::<GpuCanonicalScratchWord>(),
            ),
            (
                "boundary",
                self.boundary.len() * size_of::<GpuCanonicalTableWord>(),
            ),
            (
                "live-event",
                live_word_count(
                    self.control.counts_a.x,
                    self.integrated_count as u32,
                    self.painted_field,
                ) as usize
                    * size_of::<GpuCanonicalStateWord>(),
            ),
        ]
    }

    /// The epoch origin the plan's clock starts from, in seconds: zero for
    /// the app's fresh generations, the running time for a handoff's
    /// candidate.
    pub fn clock_origin_seconds(&self) -> f64 {
        f64::from(self.control.clock_origin.x) + f64::from(self.control.clock_origin.y)
    }

    /// The two packers' plans compared, naming each part that differs: the
    /// production packer reads the assembled stiffness rows where the
    /// tests' packer rebuilds them from the samples, and a scene prepared
    /// through the app can be packed both ways to show the two agree. The
    /// stiffness rows are compared decoded and in column order, with the
    /// residue of a cancelled pair left out, since the two sum a row's
    /// terms in different orders and agree on everything but the last bits
    /// of a coefficient that is zero up to rounding, which production also
    /// drops when it is exactly zero. Everything else must match word for
    /// word. A diagnostic, not a step.
    pub fn table_differences(&self, other: &Self) -> Vec<&'static str> {
        const RESIDUE: f32 = 1.0e-9;
        let mut differences = Vec::new();
        if self.manifest != other.manifest {
            differences.push("manifest");
        }
        if (
            self.node_count,
            self.sample_count,
            self.auxiliary_count,
            self.trace_count,
            self.mode_count,
            self.integrated_count,
        ) != (
            other.node_count,
            other.sample_count,
            other.auxiliary_count,
            other.trace_count,
            other.mode_count,
            other.integrated_count,
        ) {
            differences.push("counts");
        }
        let entries = |plan: &Self, start: u32, len: u32| -> Vec<GpuCanonicalTableWord> {
            (0..len as usize)
                .map(|k| plan.tables[start as usize + k * ENTRY_SLICE])
                .collect()
        };
        // Source rows are packed one entry after another, not in slices.
        let contiguous = |plan: &Self, start: u32, len: u32| -> Vec<GpuCanonicalTableWord> {
            plan.tables[start as usize..(start + len) as usize].to_vec()
        };
        let stiffness_row = |plan: &Self, node: &GpuCanonicalNode| -> Vec<(u32, f32)> {
            let mut row = entries(plan, node.stiffness.x, node.stiffness.y)
                .into_iter()
                .map(|word| (word.data.x, f32::from_bits(word.data.z)))
                .collect::<Vec<_>>();
            row.sort_by_key(|(column, _)| *column);
            row
        };
        let mut nodes = false;
        let mut forces = false;
        let mut sources = false;
        let mut stiffness = false;
        if self.nodes.len() != other.nodes.len() {
            nodes = true;
        }
        for (mine, theirs) in self.nodes.iter().zip(&other.nodes) {
            let mut masked_mine = *mine;
            let mut masked_theirs = *theirs;
            masked_mine.ranges = UVec4::ZERO;
            masked_theirs.ranges = UVec4::ZERO;
            masked_mine.stiffness = UVec4::ZERO;
            masked_theirs.stiffness = UVec4::ZERO;
            if masked_mine != masked_theirs {
                nodes = true;
            }
            if entries(self, mine.ranges.x, mine.ranges.y)
                != entries(other, theirs.ranges.x, theirs.ranges.y)
            {
                forces = true;
            }
            if contiguous(self, mine.ranges.z, mine.ranges.w)
                != contiguous(other, theirs.ranges.z, theirs.ranges.w)
            {
                sources = true;
            }
            let (mine, theirs) = (stiffness_row(self, mine), stiffness_row(other, theirs));
            let scale = mine
                .iter()
                .chain(&theirs)
                .map(|(_, value)| value.abs())
                .fold(0.0_f32, f32::max);
            let kept = |row: &[(u32, f32)]| {
                row.iter()
                    .copied()
                    .filter(|(_, value)| value.abs() > RESIDUE * scale)
                    .collect::<Vec<_>>()
            };
            if kept(&mine) != kept(&theirs) {
                stiffness = true;
            }
        }
        if nodes {
            differences.push("nodes");
        }
        if forces {
            differences.push("force rows");
        }
        if sources {
            differences.push("source rows");
        }
        if stiffness {
            differences.push("stiffness rows");
        }
        if self.samples != other.samples {
            differences.push("samples");
        }
        if self.scratch != other.scratch {
            differences.push("scratch");
        }
        if self.boundary != other.boundary {
            differences.push("boundary");
        }
        differences
    }

    pub fn compile(
        operator: &CanonicalWaveOperator,
        state: &CanonicalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::compile_paced(
            operator,
            state,
            forcing,
            clock,
            &Pace::default(),
        ))
    }

    async fn compile_paced(
        operator: &CanonicalWaveOperator,
        state: &CanonicalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let mut plan = Self::compile_inner(operator, None, state, forcing, clock, pace).await?;
        plan.apply_integrator(state.integrator(), FourthOrderForm::Drift, pace)
            .await;
        plan.apply_wall_step(state.wall_step(), operator.has_walls());
        Ok(plan)
    }

    /// Production compilation reuses the already assembled scalar CSR for the
    /// compatible stiffness cache. Reconstructing the same rows with millions
    /// of `BTreeMap` insertions accounted for most of the final handoff pause.
    pub fn compile_with_quadratic(
        operator: &CanonicalWaveOperator,
        quadratic: &QuadraticWaveOperator,
        state: &CanonicalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::compile_with_quadratic_paced(
            operator,
            quadratic,
            state,
            forcing,
            clock,
            &Pace::default(),
        ))
    }

    /// [`Self::compile_with_quadratic`], stopping between units of its work
    /// (`funfern_core::pace`), as the static-host page packs without a thread.
    pub(crate) async fn compile_with_quadratic_paced(
        operator: &CanonicalWaveOperator,
        quadratic: &QuadraticWaveOperator,
        state: &CanonicalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        if quadratic.degrees_of_freedom() != operator.degrees_of_freedom()
            || quadratic.row_offsets().len() != operator.degrees_of_freedom() + 1
            || quadratic.columns().len() != quadratic.stiffness_values().len()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "the scalar and canonical operators do not share a CSR layout",
            ));
        }
        let mut plan =
            Self::compile_inner(operator, Some(quadratic), state, forcing, clock, pace).await?;
        plan.apply_integrator(state.integrator(), FourthOrderForm::Drift, pace)
            .await;
        plan.apply_wall_step(state.wall_step(), operator.has_walls());
        Ok(plan)
    }

    /// Sets the time integrator the device steps with, the state's own, so
    /// the device and the CPU reference it is compiled from step alike. The
    /// fourth-order step's words follow every offset the shader derives from
    /// the counts, so they are placed after the last of them.
    async fn apply_integrator(
        &mut self,
        integrator: CanonicalIntegrator,
        form: FourthOrderForm,
        pace: &Pace,
    ) {
        let flags = self.control.boundary_offsets.w;
        if flags & FOURTH_ORDER_FLAG != 0 {
            self.manifest.dispatches_per_step -= fourth_order_dispatches(flags);
        }
        self.manifest.dispatches_per_step -= self.wall_dispatches(flags);
        let mut flags = flags & !(FOURTH_ORDER_FLAG | KICK_FORM_FLAG);
        let fourth_order = integrator == CanonicalIntegrator::FourthOrder;
        if fourth_order {
            flags |= FOURTH_ORDER_FLAG;
            if form == FourthOrderForm::Kick {
                flags |= KICK_FORM_FLAG;
            }
            self.manifest.dispatches_per_step += fourth_order_dispatches(flags);
        }
        self.manifest.dispatches_per_step += self.wall_dispatches(flags);
        // The short-wave prediction's words sit after the fourth-order ones,
        // under either integrator.
        if fourth_order || self.short_wave {
            let control = &self.control;
            let (nodes, samples) = (control.counts_a.x as usize, control.counts_a.y as usize);
            let (traces, modes) = (control.counts_b.y as usize, control.counts_b.z as usize);
            let work = control.counts_a.w as usize + 3 * modes + traces;
            let accounting = nodes + samples + modes;
            let end = work
                + 2 * accounting
                + traces
                + 2 * (nodes + samples)
                + if self.short_wave { nodes } else { 0 };
            if self.scratch.len() < end {
                grow_scratch(&mut self.scratch, end, pace).await;
                self.manifest.bytes.scratch =
                    self.scratch.len() * size_of::<GpuCanonicalScratchWord>();
            }
        }
        self.control.boundary_offsets.w = flags;
    }

    /// Sets how the device steps the walls, the state's own way, so the
    /// device and the CPU reference it is compiled from step alike. The
    /// wall's factor already came from that state, prepared for the duration
    /// its way solves over. Where the scene has no wall the reference kicks
    /// plainly whatever its wall step, and so does the device (GPU-9 of the
    /// 2026-10-20 review).
    fn apply_wall_step(&mut self, wall_step: CanonicalWallStep, walls: bool) {
        let flags = self.control.boundary_offsets.w;
        self.manifest.dispatches_per_step -= self.wall_dispatches(flags);
        let mut flags = flags & !TRAPEZOID_WALL_FLAG;
        if wall_step == CanonicalWallStep::Trapezoid && walls {
            flags |= TRAPEZOID_WALL_FLAG;
        }
        self.manifest.dispatches_per_step += self.wall_dispatches(flags);
        self.control.boundary_offsets.w = flags;
    }

    fn wall_dispatches(&self, flags: u32) -> usize {
        wall_dispatches(
            flags,
            self.trace_count,
            self.trace_sweeps,
            self.trace_direct,
        )
    }

    /// Packs the dormant Stage 7 conservative-bulk plan into the production
    /// eight-binding layout. The application does not submit this plan until
    /// the temporal step/admission gates close, but this is the actual table
    /// representation that the shader path consumes rather than a sidecar
    /// benchmark format.
    pub fn compile_temporal_bulk(
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
        clock: CanonicalGpuClock,
    ) -> Result<Self, CanonicalGpuBuildError> {
        Self::compile_temporal(
            operator,
            state,
            &CanonicalForcing::none(operator.base()),
            clock,
        )
    }

    /// Compiles a time-driven generation with its forcing composed in.
    ///
    /// The pipeline behind this is the fixed one: sources, prescribed data,
    /// loss stages, thin gaps and both outgoing orders are already compiled
    /// and already in the shader. What this widens is the admission - from the
    /// conservative bulk to everything the CPU reference now composes - and
    /// what it therefore exposes is whether each of those stages reads the
    /// instantaneous nodal mass or the authored one. The device gate against
    /// the CPU reference is what answers that; a stage that quietly uses the
    /// frozen mass is correct today only because this combination could not be
    /// compiled.
    ///
    /// Histories start unexcited, as a new generation's do. A nonzero thin-gap
    /// or pole-current history needs an explicit initializer on this path
    /// rather than being carried in implicitly.
    pub fn compile_temporal(
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::compile_temporal_paced(
            operator,
            state,
            forcing,
            clock,
            &Pace::default(),
        ))
    }

    /// [`Self::compile_temporal`], stopping between units of its work.
    pub(crate) async fn compile_temporal_paced(
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let scale = state.time().abs().max(clock.time().abs()).max(1.0);
        if state.time_step() != clock.time_step
            || (state.time() - clock.time()).abs() > 16.0 * f64::EPSILON * scale
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "the temporal state, clock and operator must share one boundary",
            ));
        }
        if state.thin_gap_jump().iter().any(|jump| *jump != 0.0)
            || state.outgoing_pole_currents().iter().any(|z| *z != 0.0)
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a compiled generation starts from unexcited gap and outgoing histories",
            ));
        }
        // A driven generation's device path solves the trace by sweeping,
        // because its mass moves; the inverted lane a stepping state carries
        // could not be used even if it were built. Its wall's tables come
        // from a factor prepared for the duration the state's wall step
        // solves over, as the reference prepares one at each stage.
        let fixed_state = CanonicalWaveState::for_backend(
            operator.base(),
            state.time_step(),
            state.primary_flux().to_vec(),
            state.complementary_flux().to_vec(),
        )?
        .with_wall_step(operator.base(), state.wall_step())?;
        let mut plan =
            Self::compile_paced(operator.base(), &fixed_state, forcing, clock, pace).await?;
        plan.attach_temporal_bulk(operator, state, clock, pace)
            .await?;
        plan.apply_integrator(
            state.integrator(),
            state
                .fourth_order_form(operator)
                .unwrap_or(FourthOrderForm::Drift),
            pace,
        )
        .await;
        Ok(plan)
    }

    async fn attach_temporal_bulk(
        &mut self,
        operator: &CanonicalTemporalWaveOperator,
        state: &CanonicalTemporalWaveState,
        clock: CanonicalGpuClock,
        pace: &Pace,
    ) -> Result<(), CanonicalGpuBuildError> {
        // A field law runs as its record's fourth word, inverted per stage by
        // the shader's bracketed solve. Sources, pins, loss and gaps compose
        // with it: each adds to or scales `Q` and `b`, and a pin is written
        // through the forward map. An absorbing wall kicks through the
        // discrete gradient at its node, and an outgoing wall runs a fixed
        // budget of Newton linearizations around its linear trace solve.
        // Gate O's integrated field is one auxiliary word per node, after
        // the gap and outgoing lanes and before the metadata word, so every
        // stage and event that copies or validates auxiliary lanes carries it.
        // Its restoring force enters the shared nodal force, which every kick
        // path reads, the walls' included.
        if operator.has_restoring() {
            let integrated = state.integrated_field();
            if integrated.len() != self.node_count {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "the integrated field does not match the operator",
                ));
            }
            let words = integrated
                .iter()
                .map(|r| {
                    finite_f32(*r, "integrated field").map(|value| GpuCanonicalStateWord {
                        values: Vec4::new(value, value, 0.0, 0.0),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let at = self.control.counts_a.w as usize;
            self.state.splice(at..at, words);
            let added = usize_u32(self.node_count)?;
            self.control.counts_a.z += added;
            self.control.counts_a.w += added;
            self.auxiliary_count += self.node_count;
            self.integrated_count = self.node_count;
            // Every scratch offset follows the state count, so the scratch
            // grows by the same words.
            let len = self.scratch.len() + self.node_count;
            grow_scratch(&mut self.scratch, len, pace).await;
            self.manifest.bytes.state += self.node_count * size_of::<GpuCanonicalStateWord>();
            self.control.boundary_offsets.w |= RESTORING_FLAG;
        }
        self.field_laws = operator.has_field_laws();
        self.painted_field = operator.has_temporal_laws() || operator.has_field_laws();
        // After both accounting banks: one word per trace (a nonlinear wall's
        // Newton), per node (the drift's field) and per sample (the kick's
        // secant), in that order. Every time-driven generation has them,
        // because the grid filter freezes its maps there too.
        let len = self.scratch.len() + self.trace_count + self.node_count + self.sample_count;
        grow_scratch(&mut self.scratch, len, pace).await;
        self.manifest.bytes.scratch = self.scratch.len() * size_of::<GpuCanonicalScratchWord>();
        // Each kick's secant pass runs on every time-driven generation; the
        // drift's nodal field pass only where a field law needs a solve.
        self.manifest.dispatches_per_step += 2;
        if self.field_laws {
            self.control.boundary_offsets.w |= FIELD_LAWS_FLAG;
            self.manifest.dispatches_per_step += 1;
        }
        if self.field_laws && self.trace_count > 0 {
            if self.trace_direct {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "a nonlinear wall's trace mass moves, so it cannot apply a packed inverse",
                ));
            }
            let flags = self.control.boundary_offsets.w;
            self.manifest.dispatches_per_step = self.manifest.dispatches_per_step
                - self.wall_dispatches(flags)
                + self.wall_dispatches(flags | NONLINEAR_TRACE_FLAG);
            self.control.boundary_offsets.w = flags | NONLINEAR_TRACE_FLAG;
        }
        // The filter composes wherever the stepper does, as the fixed plan
        // this one extends already admits it: the correction keeps pins, pole
        // currents and gap jumps, and commits only when the total stored
        // energy does not rise.
        // Every site's record is read from the operator as it is packed,
        // never gathered first: a generation has one per contribution and one
        // per sample, and a gathered copy of them all cost the pack a few
        // hundred MiB at 130k DOFs.
        let contributions = operator.base().primary_contributions();
        if operator.primary_coefficient_samples().len() != contributions.len()
            || operator.complementary_coefficient_samples().len() != self.sample_count
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "temporal coefficient samples do not match the fixed operator",
            ));
        }

        let runtime_records = state.runtime().records();
        let runtime_indices = runtime_records
            .iter()
            .enumerate()
            .map(|(index, record)| (record.material(), index as u32))
            .collect::<BTreeMap<_, _>>();
        self.temporal_runtime_materials = runtime_records
            .iter()
            .map(|record| record.material())
            .collect();
        let mut drives = BTreeMap::<(MaterialId, u32), TimeDriveValues>::new();
        let mut gates = BTreeMap::<(MaterialId, u32), Option<PulseTrain>>::new();
        for sample in operator
            .primary_coefficient_samples()
            .chain(operator.complementary_coefficient_samples())
        {
            let key = (sample.material, temporal_drive_index(sample.drive));
            if drives
                .insert(key, sample.law.drive)
                .is_some_and(|old| old != sample.law.drive)
                || gates
                    .insert(key, sample.law.gate)
                    .is_some_and(|old| old != sample.law.gate)
            {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "one material runtime lane resolved to multiple drive definitions",
                ));
            }
            pace.tick(4).await;
        }
        let primary_loss_count = operator.primary_loss_samples().len();
        for (index, loss) in operator
            .primary_loss_samples()
            .chain(operator.complementary_loss_samples())
            .enumerate()
        {
            // Van der Pol on the primary row runs as the exact Bernoulli
            // stage map (Gate O); any other field-dependent rate does not.
            let active = index < primary_loss_count
                && matches!(loss.law.rate, RateLawValues::VanDerPol { .. });
            if loss.law.rate != RateLawValues::Constant && !active {
                return Err(CanonicalGpuBuildError::Unrepresentable(
                    "a field-dependent loss rate is not derived on the device",
                ));
            }
            pace.tick(4).await;
            let Some(drive) = loss.drive else { continue };
            let key = (loss.material, temporal_drive_index(drive));
            if drives
                .insert(key, loss.law.drive)
                .is_some_and(|old| old != loss.law.drive)
                || gates
                    .insert(key, loss.law.gate)
                    .is_some_and(|old| old != loss.law.gate)
            {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "one material runtime lane resolved to multiple drive definitions",
                ));
            }
        }
        for sample in operator
            .primary_coefficient_samples()
            .chain(operator.complementary_coefficient_samples())
        {
            if !runtime_indices.contains_key(&sample.material) {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "a temporal coefficient has no material runtime record",
                ));
            }
            pace.tick(2).await;
        }

        // A node's coefficient, loss and restoring records each sit
        // together, in contribution order.
        let (node_offsets, node_contributions) =
            contributions_by_node(contributions, self.node_count)?;
        let node_run =
            |node: usize| &node_contributions[node_offsets[node]..node_offsets[node + 1]];
        let missing = || {
            CanonicalGpuBuildError::InvalidLayout(
                "temporal coefficient samples do not match the fixed operator",
            )
        };

        let header_offset = self.tables.len();
        // Three words: record offsets, record shape, and the loss blocks.
        self.tables.extend([GpuCanonicalTableWord::default(); 3]);
        let primary_offset = self.tables.len();
        for node in 0..self.node_count {
            let start = self.tables.len();
            for index in node_run(node) {
                let contribution = &contributions[*index as usize];
                let sample = operator
                    .primary_coefficient_sample(*index as usize)
                    .ok_or_else(missing)?;
                self.tables.extend(pack_temporal_coefficient(
                    sample,
                    runtime_indices[&sample.material],
                    contribution.geometric_weight * contribution.reference_coefficient,
                )?);
            }
            self.nodes[node].stiffness.z = usize_u32(start)?;
            self.nodes[node].stiffness.w = usize_u32(node_run(node).len())?;
            pace.tick((node_run(node).len() + 1) * TEMPORAL_COEFFICIENT_WORDS)
                .await;
        }

        let complementary_offset = self.tables.len();
        for (index, sample) in operator.complementary_coefficient_samples().enumerate() {
            self.samples[index].nodes_b.w = usize_u32(self.tables.len())?;
            self.tables.extend(pack_temporal_coefficient(
                sample,
                runtime_indices[&sample.material],
                1.0,
            )?);
            pace.tick(TEMPORAL_COEFFICIENT_WORDS).await;
        }

        let runtime_offset = self.tables.len();
        for record in runtime_records {
            let mut phases = [0.0; 4];
            let mut frequencies = [0.0; 4];
            for (lane, phase) in phases.iter_mut().enumerate() {
                if let Some(drive) = drives.get(&(record.material(), lane as u32)).copied() {
                    frequencies[lane] = std::f64::consts::TAU * drive.frequency_hz();
                    *phase = record
                        .drive(temporal_drive_from_index(lane as u32))
                        .carrier_phase(drive, clock.epoch_origin_seconds)
                        .map_err(|_| {
                            CanonicalGpuBuildError::Unrepresentable("material carrier phase")
                        })?;
                }
            }
            let switch = record.switch();
            let phase_word = finite_float_word(phases, "material carrier phase")?;
            let frequency_word = finite_float_word(frequencies, "material angular frequency")?;
            let switch_word = finite_float_word(
                [
                    switch.start_blend(),
                    switch.target_blend(),
                    switch.start_time() - clock.epoch_origin_seconds,
                    switch.duration(),
                ],
                "material Switch runtime",
            )?;
            self.tables.extend([
                phase_word,
                switch_word,
                frequency_word,
                phase_word,
                switch_word,
                frequency_word,
            ]);
            for lane in 0..4 {
                let window = match gates.get(&(record.material(), lane)).copied().flatten() {
                    Some(train) => {
                        gpu_pulse_train_window(train, clock.epoch_origin_seconds)?.window
                    }
                    None => Vec4::ZERO,
                };
                self.tables.push(float_word(window));
            }
        }

        // Loss records mirror the coefficient records one for one, so a
        // node's or sample's loss is found at the same distance into its
        // block as its coefficient is into the coefficient block.
        let primary_loss_offset = self.tables.len();
        for node in 0..self.node_count {
            for index in node_run(node) {
                let loss = operator
                    .primary_loss_sample(*index as usize)
                    .ok_or_else(missing)?;
                // An active node's loss stage is gain, charged to its own lane.
                if matches!(loss.law.rate, RateLawValues::VanDerPol { .. }) && loss.base_rate > 0.0
                {
                    self.nodes[node].boundary.w = 1;
                }
                self.tables
                    .extend(pack_temporal_loss(loss, &runtime_indices)?);
            }
            pace.tick((node_run(node).len() + 1) * TEMPORAL_COEFFICIENT_WORDS)
                .await;
        }
        let complementary_loss_offset = self.tables.len();
        for loss in operator.complementary_loss_samples() {
            self.tables
                .extend(pack_temporal_loss(loss, &runtime_indices)?);
            pace.tick(TEMPORAL_COEFFICIENT_WORDS).await;
        }
        // Restoring records mirror the coefficient records too, one word
        // each, so a node's record for the coefficient `c` words into the
        // coefficient block sits `c / 4` words into this one.
        let restoring_offset = self.tables.len();
        if operator.has_restoring() {
            for node in 0..self.node_count {
                for index in node_run(node) {
                    let contribution = &contributions[*index as usize];
                    let law = operator
                        .primary_restoring_sample(*index as usize)
                        .ok_or_else(missing)?;
                    let mass = contribution.geometric_weight * contribution.reference_coefficient;
                    self.tables.push(pack_restoring(law, mass)?);
                }
                pace.tick(2 * (node_run(node).len() + 1)).await;
            }
        }
        // Gate O: each sample's short-wave viscosity `τ`, four to a word, where
        // a self-oscillating law or a short-wave loss acts. The drift reads it;
        // offset 0 means none.
        let short_wave = operator.short_wave_viscosity();
        let short_wave_offset = if short_wave.is_empty() {
            0
        } else {
            let offset = self.tables.len();
            for chunk in short_wave.chunks(4) {
                let mut data = [0_u32; 4];
                for (lane, value) in chunk.iter().enumerate() {
                    data[lane] = finite_f32(*value, "short-wave viscosity")?.to_bits();
                }
                self.tables.push(GpuCanonicalTableWord {
                    data: UVec4::from_array(data),
                });
            }
            offset
        };
        self.tables[header_offset + 2] = GpuCanonicalTableWord {
            data: UVec4::new(
                usize_u32(primary_loss_offset)?,
                usize_u32(complementary_loss_offset)?,
                usize_u32(restoring_offset)?,
                usize_u32(short_wave_offset)?,
            ),
        };
        if operator.has_loss() {
            self.control.boundary_offsets.w |= LOSS_RECORDS_FLAG;
        }
        // A short-wave loss takes energy in the kick's loss lane with no loss
        // stage of its own, so the step must reduce its lanes even where the
        // fixed operator asked for no accounting.
        if !short_wave.is_empty() && !self.needs_accounting {
            self.needs_accounting = true;
            self.control.boundary_offsets.w |= 2;
            self.manifest.dispatches_per_step += 1;
        }
        if !short_wave.is_empty() && !self.short_wave {
            self.short_wave = true;
            self.manifest.dispatches_per_step += SHORT_WAVE_DISPATCHES;
        }

        self.tables[header_offset] = GpuCanonicalTableWord {
            data: UVec4::new(
                usize_u32(primary_offset)?,
                usize_u32(operator.base().primary_contributions().len())?,
                usize_u32(complementary_offset)?,
                usize_u32(runtime_offset)?,
            ),
        };
        self.tables[header_offset + 1] = GpuCanonicalTableWord {
            data: UVec4::new(
                usize_u32(runtime_records.len())?,
                TEMPORAL_COEFFICIENT_WORDS as u32,
                TEMPORAL_RUNTIME_WORDS_PER_MATERIAL as u32,
                TEMPORAL_TABLE_VERSION,
            ),
        };
        self.control.runtime_slots.y = 0;
        self.control.runtime_slots.z = usize_u32(header_offset)?;
        self.control.runtime_slots.w = TEMPORAL_ENABLED;
        // Room after the metadata word for the accepted runtime bank, which
        // every commit republishes so a full readback is self-describing.
        self.state.extend(std::iter::repeat_n(
            GpuCanonicalStateWord::default(),
            runtime_records.len() * TEMPORAL_RUNTIME_WORDS_PER_SLOT,
        ));
        self.control.boundary_offsets.w &= !4;
        // What a live law patch may lower the step's bound to before the
        // running step stops fitting, under the integrator the state steps.
        self.control.clock_f32.w = finite_f32(
            state.integrator().ceiling() * operator.maximum_time_step(),
            "time step bound",
        )?;
        // The filter's reach over the whole trajectory replaces the fixed
        // one, which holds only at the authored maps.
        for (node, reach) in self.nodes.iter_mut().zip(operator.grid_filter_reach()) {
            node.damping_support.z = finite_f32(*reach, "grid-filter reach")?;
        }
        pace.tick(self.node_count).await;
        self.manifest.bytes.tables = self.tables.len() * size_of::<GpuCanonicalTableWord>();
        self.manifest.temporal = Some(CanonicalGpuTemporalManifest {
            header_offset,
            primary_record_offset: primary_offset,
            complementary_record_offset: complementary_offset,
            runtime_record_offset: runtime_offset,
            primary_record_count: operator.base().primary_contributions().len(),
            complementary_record_count: self.sample_count,
            runtime_record_count: runtime_records.len(),
            coefficient_words: TEMPORAL_COEFFICIENT_WORDS,
            runtime_words_per_material: TEMPORAL_RUNTIME_WORDS_PER_MATERIAL,
        });
        Ok(())
    }

    async fn compile_inner(
        operator: &CanonicalWaveOperator,
        quadratic: Option<&QuadraticWaveOperator>,
        state: &CanonicalWaveState,
        forcing: &CanonicalForcing,
        clock: CanonicalGpuClock,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        if clock.requires_rebase()
            || state.primary_flux().len() != operator.degrees_of_freedom()
            || state.complementary_flux().len() != operator.complementary_degrees_of_freedom()
            || forcing.prescribed().len() != operator.degrees_of_freedom()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "canonical state, forcing and clock must describe one accepted generation",
            ));
        }
        let dt = finite_f32(clock.time_step, "time step")?;
        let maximum_dt = finite_f32(
            state.integrator().ceiling() * operator.maximum_time_step(),
            "maximum time step",
        )?;
        if dt > maximum_dt {
            return Err(CanonicalGpuBuildError::InvalidClock);
        }
        let node_count = operator.degrees_of_freedom();
        let sample_count = operator.complementary_degrees_of_freedom();
        let (gap_values, outgoing_values) = match state.auxiliaries() {
            CanonicalAuxiliaryState::None => (&[][..], &[][..]),
            CanonicalAuxiliaryState::Linear(auxiliary) => {
                (auxiliary.thin_gap_jump(), auxiliary.outgoing_z())
            }
            _ => {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "this GPU stage does not support the auxiliary variant",
                ));
            }
        };
        if gap_values.len() != operator.thin_gap_samples().len() {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "thin-gap state does not match the operator",
            ));
        }
        let auxiliary_count = gap_values.len() + outgoing_values.len();
        let initial_force = operator.force(state.complementary_flux())?;
        let mut state_words = Vec::with_capacity(node_count + sample_count + auxiliary_count);
        for (value, force) in state.primary_flux().iter().zip(initial_force) {
            let value = finite_f32(*value, "primary state")?;
            let force = finite_f32(force, "initial force cache")?;
            state_words.push(GpuCanonicalStateWord {
                values: Vec4::new(value, value, force, force),
            });
        }
        pace.tick(node_count).await;
        for value in state.complementary_flux() {
            let x = finite_f32(value.x, "complementary state")?;
            let y = finite_f32(value.y, "complementary state")?;
            state_words.push(GpuCanonicalStateWord {
                values: Vec4::new(x, y, x, y),
            });
        }
        pace.tick(sample_count).await;
        for value in gap_values.iter().chain(outgoing_values) {
            let value = finite_f32(*value, "auxiliary state")?;
            state_words.push(GpuCanonicalStateWord {
                values: Vec4::new(value, value, 0.0, 0.0),
            });
        }

        let mut force_by_node = vec![Vec::<GpuCanonicalTableWord>::new(); node_count];
        let mut stiffness_by_node = quadratic
            .is_none()
            .then(|| vec![BTreeMap::<u32, f64>::new(); node_count]);
        // Seven force words a sample, and the forty-two products a sample adds
        // into the rows where no scalar operator holds them.
        let sample_items = if quadratic.is_none() { 49 } else { 7 };
        for (sample_index, sample) in operator.constitutive_samples().iter().enumerate() {
            let tensor = sample.complementary_inverse;
            let nodes = operator.element_nodes()[sample.element as usize];
            for (node, curl) in nodes.into_iter().zip(sample.curls()) {
                let scale = operator.orientation() * sample.integration_weight;
                let x = scale * (curl.x * tensor.xx + curl.y * tensor.xy);
                let y = scale * (curl.x * tensor.xy + curl.y * tensor.yy);
                force_by_node[node as usize].push(table_word(
                    sample_index as u32,
                    0,
                    finite_f32(x, "force coefficient")?,
                    finite_f32(y, "force coefficient")?,
                ));
            }
            if let Some(stiffness_by_node) = &mut stiffness_by_node {
                for (row_node, row_curl) in nodes.into_iter().zip(sample.curls()) {
                    for (column_node, column_curl) in nodes.into_iter().zip(sample.curls()) {
                        if row_node == column_node {
                            continue;
                        }
                        let coefficient = sample.integration_weight
                            * row_curl.dot(sample.complementary_inverse.apply(*column_curl));
                        *stiffness_by_node[row_node as usize]
                            .entry(column_node)
                            .or_default() += coefficient;
                    }
                }
            }
            pace.tick(sample_items).await;
        }
        for (gap_index, gap) in operator.thin_gap_samples().iter().enumerate() {
            let stiffness = finite_f32(gap.stiffness, "thin-gap stiffness")?;
            let auxiliary = (gap_index + node_count + sample_count) as u32;
            force_by_node[gap.left_node as usize].push(table_word(
                auxiliary,
                FORCE_KIND_GAP,
                stiffness,
                0.0,
            ));
            force_by_node[gap.right_node as usize].push(table_word(
                auxiliary,
                FORCE_KIND_GAP,
                -stiffness,
                0.0,
            ));
        }

        let mut source_by_node = vec![Vec::<GpuCanonicalTableWord>::new(); node_count];
        for (drive_index, source) in forcing.sources().iter().enumerate() {
            for (node, weight) in source.weights().iter().copied().enumerate() {
                if source.support()[node] {
                    source_by_node[node].push(table_word(
                        drive_index as u32,
                        0,
                        finite_f32(weight, "source weight")?,
                        0.0,
                    ));
                }
            }
            pace.tick(node_count).await;
        }

        let mut tables = Vec::new();
        let force_ranges = pack_entry_slices(&mut tables, &force_by_node, pace).await?;
        drop_paced(force_by_node, pace).await;
        let force_count = tables.len();
        let mut source_ranges = vec![(0_u32, 0_u32); node_count];
        for (node, contributions) in source_by_node.into_iter().enumerate() {
            source_ranges[node] = (usize_u32(tables.len())?, usize_u32(contributions.len())?);
            let items = contributions.len() + 2;
            tables.extend(contributions);
            pace.tick(items).await;
        }
        let source_count = tables.len() - force_count;
        let drive_offset = tables.len();
        for source in forcing.sources() {
            tables.extend(gpu_drive(source.drive(), clock)?);
        }
        // Each pulsed pin owns its window, directly after the drive records,
        // so the rebase that moves its start touches it once.
        let mut prescribed_flags = Vec::with_capacity(node_count);
        let mut prescribed_windows = 0_u32;
        for signal in forcing.prescribed() {
            let Some(signal) = signal else {
                prescribed_flags.push(0);
                continue;
            };
            let Some(pulse) = gpu_pulse_window(*signal, clock.epoch_origin_seconds)? else {
                prescribed_flags.push(1);
                continue;
            };
            prescribed_windows += 1;
            if prescribed_windows >= 1 << (32 - PRESCRIBED_RECORD_SHIFT) {
                return Err(CanonicalGpuBuildError::Unrepresentable("pulsed pin count"));
            }
            tables.push(float_word(pulse.window));
            prescribed_flags.push(
                1 | (pulse.shape << PRESCRIBED_SHAPE_SHIFT)
                    | (prescribed_windows << PRESCRIBED_RECORD_SHIFT),
            );
        }
        pace.tick(node_count).await;
        let gap_offset = tables.len();
        for (gap_index, gap) in operator.thin_gap_samples().iter().enumerate() {
            tables.push(GpuCanonicalTableWord {
                data: UVec4::new(
                    gap.left_node,
                    gap.right_node,
                    usize_u32(node_count + sample_count + gap_index)?,
                    0,
                ),
            });
        }
        let mut rows = vec![Vec::<GpuCanonicalTableWord>::new(); node_count];
        if let Some(quadratic) = quadratic {
            let mut gap_correction = BTreeMap::<(u32, u32), f64>::new();
            for gap in operator.thin_gap_samples() {
                *gap_correction
                    .entry((gap.left_node, gap.right_node))
                    .or_default() += gap.stiffness;
                *gap_correction
                    .entry((gap.right_node, gap.left_node))
                    .or_default() += gap.stiffness;
            }
            for (node, row) in rows.iter_mut().enumerate() {
                let start = quadratic.row_offsets()[node] as usize;
                let end = quadratic.row_offsets()[node + 1] as usize;
                for entry in start..end {
                    let column = quadratic.columns()[entry];
                    if column as usize == node {
                        continue;
                    }
                    let coefficient = quadratic.stiffness_values()[entry]
                        + gap_correction
                            .get(&(node as u32, column))
                            .copied()
                            .unwrap_or(0.0);
                    if coefficient != 0.0 {
                        row.push(table_word(
                            column,
                            0,
                            finite_f32(coefficient, "stiffness coefficient")?,
                            0.0,
                        ));
                    }
                }
                pace.tick(end - start + 1).await;
            }
        } else {
            for (row, entries) in rows.iter_mut().zip(stiffness_by_node.unwrap()) {
                let items = entries.len() + 1;
                for (column, coefficient) in entries {
                    row.push(table_word(
                        column,
                        0,
                        finite_f32(coefficient, "stiffness coefficient")?,
                        0.0,
                    ));
                }
                pace.tick(items).await;
            }
        }
        let stiffness_ranges = pack_entry_slices(&mut tables, &rows, pace).await?;
        drop_paced(rows, pace).await;
        if tables.is_empty() {
            tables.push(GpuCanonicalTableWord::default());
        }

        let prescribed_trace = operator
            .outgoing_boundary()
            .map(|boundary| {
                boundary
                    .trace_nodes()
                    .iter()
                    .map(|node| forcing.prescribed()[*node as usize].is_some())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let CompiledBoundary {
            words: mut boundary,
            trace_positions,
            offsets: boundary_offsets,
            trace_count,
            mode_count,
            trace_sweeps,
            trace_direct,
        } = compile_boundary(
            operator,
            state.outgoing_midpoint_factor(),
            &prescribed_trace,
            pace,
        )
        .await?;
        if boundary.is_empty() {
            boundary.push(GpuCanonicalTableWord::default());
        }
        if outgoing_values.len()
            != operator
                .outgoing_boundary()
                .map_or(0, |value| value.auxiliary_count())
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "outgoing state does not match the boundary",
            ));
        }

        let mut nodes = Vec::with_capacity(node_count);
        for node in 0..node_count {
            let mass = finite_f32(operator.primary_mass()[node], "primary mass")?;
            let primary_loss = loss_fraction(
                operator.primary_loss_rate()[node],
                0.5 * clock.time_step,
                "primary loss",
            )?;
            let damping = finite_f32(
                operator.first_order_boundary_damping()[node],
                "boundary damping",
            )?;
            let prescribed = forcing.prescribed()[node];
            nodes.push(GpuCanonicalNode {
                mass_loss: Vec4::new(mass, mass.recip(), primary_loss, primary_loss),
                ranges: UVec4::new(
                    force_ranges[node].0,
                    force_ranges[node].1,
                    source_ranges[node].0,
                    source_ranges[node].1,
                ),
                boundary: UVec4::new(
                    trace_positions[node],
                    operator.component_labels()[node],
                    prescribed_flags[node],
                    0,
                ),
                prescribed: prescribed
                    .map(|signal| gpu_signal(signal, clock))
                    .transpose()?
                    .unwrap_or(Vec4::ZERO),
                damping_support: Vec4::new(
                    damping,
                    finite_f32(operator.geometric_support()[node], "geometric support")?,
                    finite_f32(operator.grid_filter_reach()[node], "grid-filter reach")?,
                    0.0,
                ),
                stiffness: UVec4::new(stiffness_ranges[node].0, stiffness_ranges[node].1, 0, 0),
            });
            pace.tick(1).await;
        }

        let mut samples = Vec::with_capacity(sample_count);
        for sample in operator.constitutive_samples() {
            let nodes = operator.element_nodes()[sample.element as usize];
            let curls = sample.curls();
            let loss = loss_fraction(
                operator.complementary_loss_rate()[samples.len()],
                0.5 * clock.time_step,
                "complementary loss",
            )?;
            samples.push(GpuCanonicalSample {
                nodes_a: UVec4::new(nodes[0], nodes[1], nodes[2], nodes[3]),
                nodes_b: UVec4::new(nodes[4], nodes[5], nodes[6], 0),
                curls_01: pair(curls[0], curls[1])?,
                curls_23: pair(curls[2], curls[3])?,
                curls_45: pair(curls[4], curls[5])?,
                curl_6_loss: Vec4::new(
                    finite_f32(curls[6].x, "curl")?,
                    finite_f32(curls[6].y, "curl")?,
                    loss,
                    loss,
                ),
                constitutive: Vec4::new(
                    finite_f32(sample.complementary_inverse.xx, "constitutive tensor")?,
                    finite_f32(sample.complementary_inverse.xy, "constitutive tensor")?,
                    finite_f32(sample.complementary_inverse.yy, "constitutive tensor")?,
                    finite_f32(sample.integration_weight, "integration weight")?,
                ),
            });
            pace.tick(1).await;
        }

        let total_state_words = state_words.len();
        let work_scratch_count = total_state_words + mode_count.saturating_mul(3) + trace_count;
        let accounting_item_count = node_count + sample_count + mode_count;
        let scratch_count = (work_scratch_count + 2 * accounting_item_count).max(1);
        let needs_loss_stages = operator.primary_loss_rate().iter().any(|rate| *rate != 0.0)
            || operator
                .complementary_loss_rate()
                .iter()
                .any(|rate| *rate != 0.0)
            || forcing.prescribed().iter().any(Option::is_some);
        let needs_accounting = needs_loss_stages
            || !forcing.sources().is_empty()
            || operator
                .first_order_boundary_damping()
                .iter()
                .any(|damping| *damping != 0.0)
            || trace_count != 0;
        let use_force_cache = operator
            .complementary_loss_rate()
            .iter()
            .all(|rate| *rate == 0.0);
        let dispatches_per_step = 4
            + usize::from(needs_loss_stages) * 2
            + usize::from(needs_accounting)
            + trace_dispatches(trace_count, trace_sweeps as usize, trace_direct);
        let control = GpuCanonicalControl {
            counts_a: UVec4::new(
                usize_u32(node_count)?,
                usize_u32(sample_count)?,
                usize_u32(auxiliary_count)?,
                usize_u32(total_state_words)?,
            ),
            counts_b: UVec4::new(
                usize_u32(gap_values.len())?,
                usize_u32(trace_count)?,
                usize_u32(mode_count)?,
                usize_u32(outgoing_values.len() / 3)?,
            ),
            counts_c: UVec4::new(
                usize_u32(force_count)?,
                usize_u32(source_count)?,
                usize_u32(forcing.sources().len())?,
                usize_u32(operator.component_count())?,
            ),
            table_offsets: UVec4::new(
                usize_u32(gap_offset)?,
                usize_u32(drive_offset)?,
                boundary_offsets.0,
                boundary_offsets.1,
            ),
            boundary_offsets: UVec4::new(
                boundary_offsets.2,
                boundary_offsets.3,
                usize_u32(boundary.len())?,
                u32::from(needs_loss_stages)
                    | (u32::from(needs_accounting) << 1)
                    | (u32::from(use_force_cache) << 2)
                    | (u32::from(prescribed_trace.iter().any(|value| *value)) << 3),
            ),
            clock_u32: UVec4::new(
                clock.epoch as u32,
                (clock.epoch >> 32) as u32,
                clock.step_in_epoch,
                clock.step_in_epoch,
            ),
            clock_f32: Vec4::new(
                dt,
                finite_f32(clock.local_seconds(), "local clock")?,
                finite_f32(clock.local_seconds(), "local clock")?,
                maximum_dt,
            ),
            clock_origin: {
                let [high, low] = split_f64(clock.epoch_origin_seconds)?;
                Vec4::new(high, low, high, low)
            },
            event: UVec4::ZERO,
            event_result: UVec4::ZERO,
            runtime_serials: UVec4::ZERO,
            runtime_slots: UVec4::ZERO,
            accepted_accounting_a: Vec4::ZERO,
            accepted_accounting_b: Vec4::ZERO,
            candidate_accounting_a: Vec4::ZERO,
            candidate_accounting_b: Vec4::ZERO,
            evolution: Vec4::new(
                CANONICAL_GRID_FILTER_STRENGTH as f32,
                operator.orientation() as f32,
                0.5 * dt,
                0.25 * dt,
            ),
            accepted_accounting_c: Vec4::ZERO,
            candidate_accounting_c: Vec4::ZERO,
        };
        // This word is outside `counts_a.w`, so no physical-state dispatch
        // visits it. Commit shaders republish it after every accepted lane or
        // clock change, making a full state readback self-describing.
        state_words.push(GpuCanonicalStateWord {
            values: Vec4::new(
                SNAPSHOT_METADATA_MAGIC,
                (2 * (control.clock_u32.x & 0xffff)) as f32,
                (control.clock_u32.w & 0xffff) as f32,
                (control.clock_u32.w >> 16) as f32,
            ),
        });
        let mut scratch = Vec::new();
        grow_scratch(&mut scratch, scratch_count, pace).await;
        let bytes = CanonicalGpuByteReport {
            control: size_of::<GpuCanonicalControl>(),
            status: size_of::<GpuCanonicalStatus>(),
            state: state_words.len() * size_of::<GpuCanonicalStateWord>(),
            nodes: nodes.len() * size_of::<GpuCanonicalNode>(),
            samples: samples.len() * size_of::<GpuCanonicalSample>(),
            tables: tables.len() * size_of::<GpuCanonicalTableWord>(),
            scratch: scratch_count * size_of::<GpuCanonicalScratchWord>(),
            boundary: boundary.len() * size_of::<GpuCanonicalTableWord>(),
        };
        let manifest = CanonicalGpuLayoutManifest {
            version: CANONICAL_GPU_LAYOUT_VERSION,
            storage_bindings: CANONICAL_GPU_STORAGE_BINDINGS,
            state_word_stride: size_of::<GpuCanonicalStateWord>(),
            node_stride: size_of::<GpuCanonicalNode>(),
            sample_stride: size_of::<GpuCanonicalSample>(),
            table_word_stride: size_of::<GpuCanonicalTableWord>(),
            accepted_primary_offset: 0,
            accepted_complementary_offset: node_count,
            accepted_auxiliary_offset: node_count + sample_count,
            candidate_primary_lane: 1,
            candidate_complementary_lane: 2,
            candidate_auxiliary_lane: 1,
            dispatches_per_step,
            event_dispatches: 0,
            bytes,
            temporal: None,
        };
        Ok(Self {
            manifest,
            node_count,
            sample_count,
            auxiliary_count,
            trace_count,
            mode_count,
            trace_sweeps: trace_sweeps as usize,
            trace_direct,
            grid_filter_admitted: true,
            field_laws: false,
            painted_field: false,
            short_wave: false,
            integrated_count: 0,
            needs_loss_stages,
            needs_accounting,
            event_kind: EVENT_NONE,
            time_step: clock.time_step,
            temporal_runtime_materials: Vec::new(),
            control,
            status: GpuCanonicalStatus::default(),
            state: state_words,
            nodes,
            samples,
            tables,
            scratch,
            boundary,
        })
    }

    /// Stages one field-valued pulse in the plan's candidate scratch. The
    /// shader applies it to free primary nodes at a zero-duration boundary.
    pub fn stage_primary_pulse(
        &mut self,
        field_increment: &[f64],
        serial: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        if self.field_laws {
            return Err(CanonicalGpuBuildError::Unrepresentable(
                "a pulse on a field-dependent medium is not derived on the device",
            ));
        }
        if field_increment.len() != self.node_count {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a GPU pulse must cover every primary node",
            ));
        }
        // Staged as the authored field increment, matching what a live pulse
        // uploads: the device scales by the nodal mass at the boundary.
        let staged = field_increment
            .iter()
            .copied()
            .map(|increment| finite_f32(increment, "primary pulse"))
            .collect::<Result<Vec<_>, _>>()?;
        self.begin_event(EVENT_PRIMARY_PULSE, serial, 4)?;
        for (node, increment) in staged.into_iter().enumerate() {
            self.scratch[node].values.x = increment;
        }
        Ok(())
    }

    /// Stages the paired fixed-linear grid filter. Its matrix applications are
    /// evaluated by the GPU from the accepted Q,b state.
    pub fn stage_grid_filter(
        &mut self,
        strength: f64,
        serial: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        if !strength.is_finite() || !(0.0..=GRID_SCALE_FILTER_LIMIT).contains(&strength) {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "grid-filter strength is outside the range its bound admits",
            ));
        }
        if !self.grid_filter_admitted {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "the grid filter is not validated for this time-driven scene",
            ));
        }
        let dispatches = if self.manifest.temporal.is_some() {
            9
        } else {
            6
        };
        self.begin_event(EVENT_GRID_FILTER, serial, dispatches)?;
        self.control.event.w = finite_f32(strength, "grid-filter strength")?.to_bits();
        Ok(())
    }

    /// Stages accepted/candidate fixed loss rates without mutating the live
    /// rates until global validation has completed.
    pub fn stage_linear_loss_patch(
        &mut self,
        primary_rates: &[f64],
        complementary_rates: &[f64],
        serial: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        if primary_rates.len() != self.node_count || complementary_rates.len() != self.sample_count
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a linear-law patch must cover every compiled coefficient",
            ));
        }
        let primary_rates = primary_rates
            .iter()
            .copied()
            .map(|rate| {
                if rate < 0.0 {
                    return Err(CanonicalGpuBuildError::Unrepresentable("primary loss rate"));
                }
                loss_fraction(rate, 0.5 * self.time_step, "primary loss rate")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let complementary_rates = complementary_rates
            .iter()
            .copied()
            .map(|rate| {
                if rate < 0.0 {
                    return Err(CanonicalGpuBuildError::Unrepresentable(
                        "complementary loss rate",
                    ));
                }
                loss_fraction(rate, 0.5 * self.time_step, "complementary loss rate")
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.begin_event(EVENT_LINEAR_LAW_PATCH, serial, 4)?;
        for (node, rate) in primary_rates.iter().copied().enumerate() {
            self.nodes[node].mass_loss.w = rate;
        }
        for (sample, rate) in complementary_rates.iter().copied().enumerate() {
            self.samples[sample].curl_6_loss.w = rate;
        }
        self.needs_loss_stages = primary_rates.iter().any(|rate| *rate != 0.0)
            || complementary_rates.iter().any(|rate| *rate != 0.0)
            || self.nodes.iter().any(|node| node.boundary.z != 0);
        self.needs_accounting |= self.needs_loss_stages;
        let mut flags = self.control.boundary_offsets.w & !0b111;
        flags |= u32::from(self.needs_loss_stages);
        flags |= u32::from(self.needs_accounting) << 1;
        flags |= u32::from(complementary_rates.iter().all(|rate| *rate == 0.0)) << 2;
        self.control.boundary_offsets.w = flags;
        // The device's commit takes the loss-stage and force-cache flags from
        // the event word, as a live patch's upload carries them.
        self.control.event.w = flags & 0b101;
        self.manifest.dispatches_per_step = 4
            + fourth_order_dispatches(flags)
            + SHORT_WAVE_DISPATCHES * usize::from(self.short_wave)
            + usize::from(self.needs_loss_stages) * 2
            + usize::from(self.needs_accounting)
            + 2 * usize::from(self.manifest.temporal.is_some())
            + usize::from(self.field_laws)
            + self.wall_dispatches(self.control.boundary_offsets.w);
        Ok(())
    }

    /// Stages an already bounded invariant-maintenance correction. Stage 5's
    /// live event scheduler supplies corrections from the latest-state totals.
    pub fn stage_maintenance(
        &mut self,
        integrated_primary_correction: &[f64],
        serial: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        if integrated_primary_correction.len() != self.node_count {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "maintenance correction must cover every primary node",
            ));
        }
        let corrections = integrated_primary_correction
            .iter()
            .copied()
            .map(|correction| finite_f32(correction, "maintenance correction"))
            .collect::<Result<Vec<_>, _>>()?;
        self.begin_event(EVENT_MAINTENANCE, serial, 4)?;
        for (node, correction) in corrections.into_iter().enumerate() {
            self.scratch[node].values.x = correction;
        }
        Ok(())
    }

    fn begin_event(
        &mut self,
        kind: u32,
        serial: u32,
        dispatches: usize,
    ) -> Result<(), CanonicalGpuBuildError> {
        if self.manifest.temporal.is_some()
            && !matches!(kind, EVENT_PRIMARY_PULSE | EVENT_GRID_FILTER)
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "Stage 7 temporal event admission is not closed",
            ));
        }
        if self.event_kind != EVENT_NONE || serial == 0 {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "one nonzero-serial event may be staged per GPU plan",
            ));
        }
        self.event_kind = kind;
        self.control.event.y = serial;
        self.control.event.z = kind << 8;
        self.manifest.event_dispatches = dispatches;
        Ok(())
    }

    pub fn stage_failure_injection(
        &mut self,
        reason: u32,
        state_word: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        if !(CANONICAL_FAILURE_LAYOUT..=CANONICAL_FAILURE_NON_FINITE).contains(&reason)
            || state_word >= self.control.counts_a.w
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "failure injection must name a valid state word and reason",
            ));
        }
        self.status.words.z = reason;
        self.status.words.w = state_word;
        Ok(())
    }
}

impl CanonicalGpuTransferPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
        primary: &CanonicalPrimaryTransferMap,
        complementary: &CanonicalVectorTransferMap,
        thin_gap: &CanonicalThinGapHistoryTransferMap,
        outgoing: &CanonicalOutgoingHistoryTransferMap,
        runtime: &CanonicalGpuRuntimeTransfer,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let outgoing = outgoing.normalized_matrix(source, target)?;
        Self::compile_prepared(
            source,
            target,
            source_forcing,
            target_forcing,
            primary,
            complementary,
            thin_gap,
            &outgoing,
            runtime,
        )
    }

    /// Packs geometry-prepared transfer data without repeating the potentially
    /// nonlocal outgoing-basis composition on the UI thread.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_prepared(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
        primary: &CanonicalPrimaryTransferMap,
        complementary: &CanonicalVectorTransferMap,
        thin_gap: &CanonicalThinGapHistoryTransferMap,
        outgoing: &CanonicalOutgoingNormalizedTransfer,
        runtime: &CanonicalGpuRuntimeTransfer,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::compile_prepared_paced(
            source,
            target,
            source_forcing,
            target_forcing,
            primary,
            complementary,
            thin_gap,
            outgoing,
            runtime,
            &Pace::default(),
        ))
    }

    /// [`Self::compile_prepared`], stopping between units of its work.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn compile_prepared_paced(
        source: &CanonicalWaveOperator,
        target: &CanonicalWaveOperator,
        source_forcing: &CanonicalForcing,
        target_forcing: &CanonicalForcing,
        primary: &CanonicalPrimaryTransferMap,
        complementary: &CanonicalVectorTransferMap,
        thin_gap: &CanonicalThinGapHistoryTransferMap,
        outgoing: &CanonicalOutgoingNormalizedTransfer,
        runtime: &CanonicalGpuRuntimeTransfer,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let primary_identity = primary.is_identity();
        let primary_targets = if primary_identity {
            Vec::new()
        } else {
            primary.targets()
        };
        let vector_identity = complementary.is_identity();
        let gap_targets = thin_gap.targets();
        let source_gap_count = source.thin_gap_samples().len();
        let target_gap_count = target.thin_gap_samples().len();
        let source_outgoing_count = source
            .outgoing_boundary()
            .map_or(0, |boundary| boundary.auxiliary_count());
        let target_outgoing_count = target
            .outgoing_boundary()
            .map_or(0, |boundary| boundary.auxiliary_count());
        if primary.source_support().len() != source.degrees_of_freedom()
            || if primary_identity {
                primary.target_node_count() != target.degrees_of_freedom()
            } else {
                primary_targets.len() != target.degrees_of_freedom()
            }
            || complementary.source_sample_count() != source.complementary_degrees_of_freedom()
            || if vector_identity {
                source.complementary_degrees_of_freedom()
                    != target.complementary_degrees_of_freedom()
            } else {
                complementary.target_element_count() * 6
                    != target.complementary_degrees_of_freedom()
            }
            || gap_targets.len() != target_gap_count
            || thin_gap.source_energy_weights().len() != source_gap_count
            || outgoing.source_count != source_outgoing_count
            || outgoing.target_count != target_outgoing_count
            || runtime.components.len() != target.component_count()
            || runtime.prescribed_sources.len() != target.degrees_of_freedom()
            || runtime.drive_sources.len() != target_forcing.sources().len()
            || source_forcing.prescribed().len() != source.degrees_of_freedom()
            || target_forcing.prescribed().len() != target.degrees_of_freedom()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "canonical transfer maps do not describe the source and target generations",
            ));
        }
        let mut retained = vec![0.0; source.component_count()];
        for component in &runtime.components {
            for (source_component, share) in &component.sources {
                if *source_component as usize >= source.component_count()
                    || !share.is_finite()
                    || *share < 0.0
                    || *share > 1.0
                {
                    return Err(CanonicalGpuBuildError::InvalidLayout(
                        "component retained shares must be finite and lie in [0, 1]",
                    ));
                }
                retained[*source_component as usize] += share;
            }
        }
        if retained.iter().any(|share| *share > 1.0 + 2.0e-12) {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "component split shares exceed the available source total",
            ));
        }
        for (target_node, source_node) in runtime.prescribed_sources.iter().enumerate() {
            if source_node
                .is_some_and(|source_node| source_node as usize >= source.degrees_of_freedom())
                || source_node.is_some()
                    && (source_forcing.prescribed()[source_node.unwrap() as usize].is_none()
                        || target_forcing.prescribed()[target_node].is_none())
            {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "prescribed runtime correspondence is not a prescribed node",
                ));
            }
        }
        if runtime
            .drive_sources
            .iter()
            .flatten()
            .any(|drive| (*drive & DRIVE_INDEX_MASK) as usize >= source_forcing.sources().len())
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "source-drive runtime correspondence is out of range",
            ));
        }

        let mut words = vec![GpuCanonicalTransferWord::default(); TRANSFER_HEADER_WORDS];
        let primary_offset = words.len();
        for target in primary_targets.iter().filter(|_| !primary_identity) {
            words.extend([
                transfer_word(
                    target.source_nodes[0],
                    target.source_nodes[1],
                    target.source_nodes[2],
                    target.source_nodes[3],
                ),
                transfer_float_word([
                    target.coefficients[0],
                    target.coefficients[1],
                    target.coefficients[2],
                    target.coefficients[3],
                ])?,
                transfer_word(
                    target.source_nodes[4],
                    target.source_nodes[5],
                    target.source_nodes[6],
                    u32::from(target.source_count)
                        | (u32::from(target.exact) << 8)
                        | (target.target_component << 9),
                ),
                transfer_float_word([
                    target.coefficients[4],
                    target.coefficients[5],
                    target.coefficients[6],
                    target.target_support,
                ])?,
            ]);
            pace.tick(4).await;
        }
        // A word for each new element, the word its blocks start at and their
        // number, and then the blocks.
        let vector_offset = words.len();
        if !vector_identity {
            let elements = complementary.target_element_count();
            let mut block = vector_offset + elements;
            for element in 0..elements {
                let count = complementary.element_blocks(element).len();
                words.push(transfer_word(usize_u32(block)?, usize_u32(count)?, 0, 0));
                block += count * VECTOR_BLOCK_WORDS;
            }
            pace.tick(elements).await;
            for element in 0..elements {
                for block in complementary.element_blocks(element) {
                    words.push(transfer_word(block.source_element, 0, 0, 0));
                    for weights in block.weights.as_flattened().chunks_exact(4) {
                        words.push(transfer_float_word(weights.try_into().unwrap())?);
                    }
                }
                pace.tick(complementary.element_blocks(element).len() * VECTOR_BLOCK_WORDS + 1)
                    .await;
            }
        }
        let gap_offset = words.len();
        let target_gap_energy = thin_gap.target_energy_weights();
        for (target, energy_weight) in gap_targets.iter().zip(target_gap_energy) {
            if target.donors.len() > 3 {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "thin-gap GPU history transfer supports at most three local donors",
                ));
            }
            let mut indices = [0_u32; 3];
            let mut weights = [0.0; 3];
            for (slot, (index, weight)) in target.donors.iter().enumerate() {
                if *index as usize >= source_gap_count {
                    return Err(CanonicalGpuBuildError::InvalidLayout(
                        "thin-gap history donor is out of range",
                    ));
                }
                indices[slot] = *index;
                weights[slot] = *weight;
            }
            words.extend([
                transfer_word(
                    indices[0],
                    indices[1],
                    indices[2],
                    target.donors.len() as u32 | (u32::from(target.exact) << 8),
                ),
                transfer_float_word([weights[0], weights[1], weights[2], 0.0])?,
                transfer_float_word([energy_weight, 0.0, 0.0, 0.0])?,
            ]);
            pace.tick(3).await;
        }
        let outgoing_offset = words.len();
        if outgoing.source_count != 0 && !outgoing.identity {
            for row in outgoing.values.chunks_exact(outgoing.source_count) {
                pack_transfer_scalars(&mut words, row, pace).await?;
            }
        }
        let source_inverse_support_offset = words.len();
        if !primary_identity {
            pack_transfer_scalars(
                &mut words,
                &primary
                    .source_support()
                    .iter()
                    .map(|support| support.recip())
                    .collect::<Vec<_>>(),
                pace,
            )
            .await?;
        }
        let source_label_offset = words.len();
        if !primary_identity {
            for labels in source.component_labels().chunks(4) {
                let mut packed = [0_u32; 4];
                packed[..labels.len()].copy_from_slice(labels);
                words.push(transfer_word(packed[0], packed[1], packed[2], packed[3]));
            }
        }
        let component_offset = words.len();
        let component_stride = 1 + source.component_count().div_ceil(4);
        if !primary_identity {
            for target_component in &runtime.components {
                words.push(transfer_word(
                    u32::from(!target_component.sources.is_empty()),
                    0,
                    0,
                    0,
                ));
                let mut coefficients = vec![0.0; source.component_count()];
                for (source_component, share) in &target_component.sources {
                    coefficients[*source_component as usize] += *share;
                }
                pack_transfer_scalars(&mut words, &coefficients, pace).await?;
            }
        }
        let prescribed_offset = words.len();
        if target_forcing.prescribed().iter().any(Option::is_some) {
            for (chunk, mappings) in runtime.prescribed_sources.chunks(4).enumerate() {
                let mut packed = [NO_INDEX; 4];
                for (slot, mapping) in mappings.iter().enumerate() {
                    let target = chunk * 4 + slot;
                    packed[slot] = mapping.map_or(NO_INDEX, |source| {
                        let edited = source_forcing.prescribed()[source as usize]
                            != target_forcing.prescribed()[target];
                        source | (u32::from(edited) * DRIVE_TARGET_PARAMETERS)
                    });
                }
                words.push(transfer_word(packed[0], packed[1], packed[2], packed[3]));
            }
        }
        let drive_offset = words.len();
        for (chunk, mappings) in runtime.drive_sources.chunks(4).enumerate() {
            let mut packed = [NO_INDEX; 4];
            for (slot, mapping) in mappings.iter().enumerate() {
                let target = chunk * 4 + slot;
                packed[slot] = mapping.map_or(NO_INDEX, |source| {
                    let edited = source_forcing.sources()[source as usize].drive()
                        != target_forcing.sources()[target].drive();
                    source | (u32::from(edited) * DRIVE_TARGET_PARAMETERS)
                });
            }
            words.push(transfer_word(packed[0], packed[1], packed[2], packed[3]));
        }
        // An edited carrier runs on from the phase it has reached and then
        // steps by as much as its authored phase moved; kept continuous
        // alone, a phase edit across a handoff changed nothing. Packed four
        // to a word, the drives' steps and then the pinned nodes', each
        // section only when it holds a step.
        let drive_steps = runtime
            .drive_sources
            .iter()
            .enumerate()
            .map(|(target, mapping)| {
                let target = target_forcing.sources()[target].drive();
                mapping.map_or(0.0, |source| {
                    let source = source_forcing.sources()[source as usize].drive();
                    let harmonic = |drive| !drive_signal(drive).is_pulsed();
                    if source != target && harmonic(source) && harmonic(target) {
                        carrier_phase_step(source, target)
                    } else {
                        0.0
                    }
                })
            })
            .collect::<Vec<_>>();
        let prescribed_steps = runtime
            .prescribed_sources
            .iter()
            .enumerate()
            .map(|(target, mapping)| {
                let target = target_forcing.prescribed()[target];
                let source =
                    mapping.and_then(|source| source_forcing.prescribed()[source as usize]);
                match (source, target) {
                    (Some(source), Some(target))
                        if source != target && !source.is_pulsed() && !target.is_pulsed() =>
                    {
                        carrier_phase_step(
                            CanonicalRateDrive::Direct(source),
                            CanonicalRateDrive::Direct(target),
                        )
                    }
                    _ => 0.0,
                }
            })
            .collect::<Vec<_>>();
        let mut phase_step_offsets = [0_usize; 2];
        for (offset, steps) in phase_step_offsets
            .iter_mut()
            .zip([&drive_steps, &prescribed_steps])
        {
            if steps.iter().any(|step| *step != 0.0) {
                *offset = words.len();
                for chunk in steps.chunks(4) {
                    let mut packed = [0.0; 4];
                    packed[..chunk.len()].copy_from_slice(chunk);
                    words.push(transfer_float_word(packed)?);
                }
            }
        }
        let source_gap_energy_offset = words.len();
        pack_transfer_scalars(&mut words, &thin_gap.source_energy_weights(), pace).await?;
        let word_count = words.len();
        words[0] = transfer_word(
            TRANSFER_LAYOUT_VERSION,
            usize_u32(source.degrees_of_freedom())?,
            usize_u32(source.complementary_degrees_of_freedom())?,
            usize_u32(source_gap_count)?,
        );
        words[1] = transfer_word(
            usize_u32(source_outgoing_count)?,
            usize_u32(target.degrees_of_freedom())?,
            usize_u32(target.complementary_degrees_of_freedom())?,
            usize_u32(target_gap_count)?,
        );
        words[2] = transfer_word(
            usize_u32(target_outgoing_count)?,
            usize_u32(target.component_count())?,
            usize_u32(source.component_count())?,
            usize_u32(primary_offset)?,
        );
        words[3] = transfer_word(
            usize_u32(vector_offset)?,
            usize_u32(gap_offset)?,
            usize_u32(outgoing_offset)?,
            usize_u32(source_inverse_support_offset)?,
        );
        words[4] = transfer_word(
            usize_u32(source_label_offset)?,
            usize_u32(component_offset)?,
            usize_u32(prescribed_offset)?,
            usize_u32(drive_offset)?,
        );
        words[5] = transfer_word(
            usize_u32(source_gap_energy_offset)?,
            usize_u32(word_count)?,
            usize_u32(source_forcing.sources().len())?,
            usize_u32(target_forcing.sources().len())?,
        );
        words[6] = transfer_word(
            runtime.runtime_serials[0],
            runtime.runtime_serials[1],
            runtime.runtime_serials[2],
            runtime.runtime_serials[3],
        );
        words[7] = transfer_word(
            usize_u32(component_stride)?,
            u32::from(primary_identity),
            u32::from(vector_identity),
            u32::from(outgoing.identity),
        );
        words[10] = transfer_word(
            usize_u32(phase_step_offsets[0])?,
            usize_u32(phase_step_offsets[1])?,
            0,
            0,
        );
        // Once every transfer stage has consumed the packed map, the GPU
        // reuses its prefix as one atomic admission-and-display receipt. Keep
        // enough storage for a header plus every target primary state word
        // and the field the device reads from each (`receipt_words`);
        // `word_count` above remains the immutable packed-map extent.
        words.resize(
            words.len().max(1 + 2 * target.degrees_of_freedom()),
            GpuCanonicalTransferWord::default(),
        );
        Ok(Self {
            manifest: CanonicalGpuTransferManifest {
                layout_version: TRANSFER_LAYOUT_VERSION,
                word_count,
                bytes: words.len() * size_of::<GpuCanonicalTransferWord>(),
                // Runtime, four state maps, reduction/correction, auxiliary
                // energy, two main-energy reductions, finalization, commit and
                // the combined admission/display receipt.
                dispatches: 15,
                exact_primary: primary.exact_nodes(),
                exact_complementary: complementary.exact_samples(),
                target_components: target.component_count(),
            },
            source_node_count: source.degrees_of_freedom(),
            source_sample_count: source.complementary_degrees_of_freedom(),
            source_gap_count,
            source_outgoing_count,
            target_node_count: target.degrees_of_freedom(),
            target_sample_count: target.complementary_degrees_of_freedom(),
            target_gap_count,
            target_outgoing_count,
            target_component_count: target.component_count(),
            source_drive_count: source_forcing.sources().len(),
            target_drive_count: target_forcing.sources().len(),
            source_material_runtime_count: 0,
            target_material_runtime_count: 0,
            source_integrated_count: 0,
            target_integrated_count: 0,
            words,
        })
    }

    /// The words the combined admission/display receipt overwrites at the
    /// front of the consumed map: a header, the target's primary state and,
    /// on an oscillator target, its integrated field, so the first frame after
    /// a handoff can paint `r`; then room for the field the device reads from
    /// that state, which a target that paints copies after them
    /// (`compute_canonical_handoff`).
    fn receipt_words(&self) -> usize {
        1 + 2 * self.target_node_count + self.target_integrated_count
    }

    /// Gate O: how many nodes carry the integrated field on each side of
    /// this transfer. `(n, 0)` drops a source's `r`; `(0, n)` starts the
    /// target from `r = 0`.
    pub fn integrated_counts(&self) -> (usize, usize) {
        (self.source_integrated_count, self.target_integrated_count)
    }

    /// Adds the integrated field `r` to a prepared transfer whenever either
    /// generation carries one. `r` is a nodal field, not a conserved one, so
    /// it crosses on the primary map's interpolation rows rather than its
    /// support-weighted ones. A target node the source does not cover takes
    /// the plain average of the primary map's extension donors, the
    /// neighbours `Q` is extended from, and only one beyond their reach
    /// starts at zero, as on the reference (`transfer_integrated_field`). A
    /// source without `r` hands a restoring target zero everywhere, and a
    /// target without a restoring law drops the source's; the counts say
    /// which. A handoff refuses a transfer whose counts do not match its
    /// plans, so one prepared without this cannot carry `r` by accident.
    pub fn with_integrated_field(
        self,
        primary: &CanonicalPrimaryTransferMap,
        source: &CanonicalGpuPlan,
        target: &CanonicalGpuPlan,
    ) -> Result<Self, CanonicalGpuBuildError> {
        self.with_integrated_field_of(primary, &source.layout()?, &target.layout()?)
    }

    /// [`Self::with_integrated_field`] from the two generations' layouts.
    pub fn with_integrated_field_of(
        self,
        primary: &CanonicalPrimaryTransferMap,
        source: &CanonicalGpuGenerationLayout,
        target: &CanonicalGpuGenerationLayout,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(self.with_integrated_field_of_paced(primary, source, target, &Pace::default()))
    }

    /// [`Self::with_integrated_field_of`], stopping between units of its work.
    pub(crate) async fn with_integrated_field_of_paced(
        mut self,
        primary: &CanonicalPrimaryTransferMap,
        source: &CanonicalGpuGenerationLayout,
        target: &CanonicalGpuGenerationLayout,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        if source.node_count != self.source_node_count
            || target.node_count != self.target_node_count
            || primary.target_node_count() != self.target_node_count
            || self.words[9].data.w != 0
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "the integrated field does not match the transfer generations",
            ));
        }
        self.words.truncate(self.manifest.word_count);
        let rows_offset = self.words.len();
        if source.integrated_count != 0 && target.integrated_count != 0 {
            let samples = primary.interpolation_samples();
            for target_node in 0..self.target_node_count {
                let (nodes, weights, count) = match samples {
                    None => {
                        let mut nodes = [0_u32; 7];
                        let mut weights = [0.0_f64; 7];
                        nodes[0] = usize_u32(target_node)?;
                        weights[0] = 1.0;
                        (nodes, weights, 1)
                    }
                    Some(samples) => {
                        match (&samples[target_node], primary.extension(target_node)) {
                            (Some(sample), _) => (sample.nodes, sample.weights, 7),
                            (None, Some(donors)) => (donors, [1.0 / donors.len() as f64; 7], 7),
                            (None, None) => ([0; 7], [0.0; 7], 0),
                        }
                    }
                };
                let weight = |index: usize| finite_f32(weights[index], "integrated-field weight");
                self.words
                    .push(transfer_word(nodes[0], nodes[1], nodes[2], nodes[3]));
                self.words.push(transfer_word(
                    weight(0)?.to_bits(),
                    weight(1)?.to_bits(),
                    weight(2)?.to_bits(),
                    weight(3)?.to_bits(),
                ));
                self.words
                    .push(transfer_word(nodes[4], nodes[5], nodes[6], count));
                self.words.push(transfer_word(
                    weight(4)?.to_bits(),
                    weight(5)?.to_bits(),
                    weight(6)?.to_bits(),
                    0,
                ));
                pace.tick(4).await;
            }
        }
        self.source_integrated_count = source.integrated_count;
        self.target_integrated_count = target.integrated_count;
        self.words[9] = transfer_word(
            usize_u32(rows_offset)?,
            usize_u32(self.source_integrated_count)?,
            usize_u32(self.target_integrated_count)?,
            1,
        );
        self.manifest.word_count = self.words.len();
        self.words.resize(
            self.words.len().max(self.receipt_words()),
            GpuCanonicalTransferWord::default(),
        );
        self.words[5].data.y = usize_u32(self.manifest.word_count)?;
        self.manifest.bytes = self.words.len() * size_of::<GpuCanonicalTransferWord>();
        Ok(self)
    }

    /// Adds stable material-runtime ownership to an already prepared geometry
    /// transfer. This is deliberately explicit: a static/temporal conversion
    /// has no generally valid physical initialization and must not silently
    /// reset or invent carrier and Switch state.
    /// How many material runtime records this transfer maps on each side.
    ///
    /// A handoff between driven generations checks these against its two plans,
    /// so a transfer that never had the mapping installed reads `(0, 0)` and is
    /// refused as a layout mismatch however well its state maps.
    pub fn material_runtime_counts(&self) -> (usize, usize) {
        (
            self.source_material_runtime_count,
            self.target_material_runtime_count,
        )
    }

    pub fn with_temporal_material_runtime(
        self,
        source: &CanonicalGpuPlan,
        target: &CanonicalGpuPlan,
    ) -> Result<Self, CanonicalGpuBuildError> {
        self.with_temporal_material_runtime_of(&source.layout()?, &target.layout()?)
    }

    /// [`Self::with_temporal_material_runtime`] from the two generations'
    /// layouts, which a handoff reads off the running generation without
    /// packing it again.
    pub fn with_temporal_material_runtime_of(
        mut self,
        source: &CanonicalGpuGenerationLayout,
        target: &CanonicalGpuGenerationLayout,
    ) -> Result<Self, CanonicalGpuBuildError> {
        // Either side may carry no runtime bank at all, because a medium can
        // start or stop being driven. A target record with no source is written
        // from the target's own authored anchors, which is what a drive that
        // was just switched on should begin from - so the two generations still
        // share everything that exists in both, and the field crosses rather
        // than being thrown away.
        let source_records = source.runtime.records().len();
        let target_records = target.runtime.records().len();
        if source.node_count != self.source_node_count
            || source.sample_count != self.source_sample_count
            || target.node_count != self.target_node_count
            || target.sample_count != self.target_sample_count
            || self.words[8].data.w != 0
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "temporal runtime tables do not match the transfer generations",
            ));
        }

        // Remove receipt padding before extending the immutable map payload.
        self.words.truncate(self.manifest.word_count);
        let mapping_offset = self.words.len();
        // The rule is the host's too (`CanonicalRuntimeLayout::carries_to`).
        for carry in source.runtime.carries_to(&target.runtime) {
            let Some(source_index) = carry.source else {
                self.words.push(transfer_word(NO_INDEX, 0, 0, 0));
                continue;
            };
            let mut preserve_carrier = 0_u32;
            let mut carrier_source = 0_u32;
            for (lane, source_lane) in carry.lanes.iter().enumerate() {
                let Some(source_lane) = *source_lane else {
                    continue;
                };
                preserve_carrier |= 1 << lane;
                carrier_source |= usize_u32(source_lane)? << (2 * lane);
            }
            self.words.push(transfer_word(
                usize_u32(source_index)?,
                preserve_carrier,
                carrier_source,
                0,
            ));
        }
        self.source_material_runtime_count = source_records;
        self.target_material_runtime_count = target_records;
        self.words[8] = transfer_word(
            usize_u32(mapping_offset)?,
            usize_u32(self.source_material_runtime_count)?,
            usize_u32(self.target_material_runtime_count)?,
            1,
        );
        self.manifest.word_count = self.words.len();
        self.words.resize(
            self.words.len().max(self.receipt_words()),
            GpuCanonicalTransferWord::default(),
        );
        self.words[5].data.y = usize_u32(self.manifest.word_count)?;
        self.manifest.bytes = self.words.len() * size_of::<GpuCanonicalTransferWord>();
        Ok(self)
    }
}

/// What a handoff's transfer reads of the generation on either side: its
/// counts, its material runtime records, and the drive each record's lanes
/// carry, as kind and authored phase. A packed plan yields it, and so does
/// the prepared generation it would be packed from. The second is what lets a
/// handoff describe the running generation without packing it again: the
/// device holds that generation's buffers, not its plan, and a full pack of
/// it cost as much memory as the candidate's own.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalGpuGenerationLayout {
    node_count: usize,
    sample_count: usize,
    integrated_count: usize,
    runtime: CanonicalRuntimeLayout,
}

impl CanonicalGpuGenerationLayout {
    /// The layout a generation packs to, read from its operators: a fixed one
    /// when `temporal` is absent.
    pub fn of_generation(
        base: &CanonicalWaveOperator,
        temporal: Option<&CanonicalTemporalWaveOperator>,
    ) -> Result<Self, CanonicalGpuBuildError> {
        finish(Self::of_generation_paced(base, temporal, &Pace::default()))
    }

    /// [`Self::of_generation`], stopping between units of its work: it reads
    /// every coefficient and loss sample.
    pub(crate) async fn of_generation_paced(
        base: &CanonicalWaveOperator,
        temporal: Option<&CanonicalTemporalWaveOperator>,
        pace: &Pace,
    ) -> Result<Self, CanonicalGpuBuildError> {
        let node_count = base.degrees_of_freedom();
        let sample_count = base.constitutive_samples().len();
        Ok(Self {
            node_count,
            sample_count,
            integrated_count: if temporal.is_some_and(|temporal| temporal.has_restoring()) {
                node_count
            } else {
                0
            },
            runtime: CanonicalRuntimeLayout::of_paced(temporal, pace).await?,
        })
    }

    /// Nodes carrying the integrated field `r`; zero without a restoring law.
    pub fn integrated_count(&self) -> usize {
        self.integrated_count
    }
}

impl CanonicalGpuPlan {
    /// This plan's layout, read back from its packed records.
    pub fn layout(&self) -> Result<CanonicalGpuGenerationLayout, CanonicalGpuBuildError> {
        finish(self.layout_paced(&Pace::default()))
    }

    /// [`Self::layout`], stopping between units of its work: it reads every
    /// coefficient and loss record.
    pub(crate) async fn layout_paced(
        &self,
        pace: &Pace,
    ) -> Result<CanonicalGpuGenerationLayout, CanonicalGpuBuildError> {
        if self
            .manifest
            .temporal
            .map_or(0, |manifest| manifest.runtime_record_count)
            != self.temporal_runtime_materials.len()
        {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "temporal runtime tables do not match the transfer generations",
            ));
        }
        Ok(CanonicalGpuGenerationLayout {
            node_count: self.node_count,
            sample_count: self.sample_count,
            integrated_count: self.integrated_count,
            runtime: match self.manifest.temporal {
                Some(_) => packed_runtime_layout(self, pace).await?,
                None => CanonicalRuntimeLayout::default(),
            },
        })
    }
}

/// Appends one entry list a node in slices of `ENTRY_SLICE` nodes, entry `k`
/// of each side by side, and returns each node's first word and count. The
/// threads of a SIMD group gather consecutive nodes, so each iteration reads
/// one contiguous stretch where a node's own range would have them read 32;
/// a node with fewer entries than its slice's widest leaves its words empty,
/// and none is read. Each node still visits its entries in order, so every
/// sum keeps its bits.
async fn pack_entry_slices(
    tables: &mut Vec<GpuCanonicalTableWord>,
    by_node: &[Vec<GpuCanonicalTableWord>],
    pace: &Pace,
) -> Result<Vec<(u32, u32)>, CanonicalGpuBuildError> {
    let mut ranges = Vec::with_capacity(by_node.len());
    for slice in by_node.chunks(ENTRY_SLICE) {
        let base = tables.len();
        let width = slice.iter().map(Vec::len).max().unwrap_or(0);
        tables.resize(base + width * ENTRY_SLICE, GpuCanonicalTableWord::default());
        for (lane, entries) in slice.iter().enumerate() {
            ranges.push((usize_u32(base + lane)?, usize_u32(entries.len())?));
            for (k, word) in entries.iter().enumerate() {
                tables[base + k * ENTRY_SLICE + lane] = *word;
            }
        }
        pace.tick(width * ENTRY_SLICE + 1).await;
    }
    Ok(ranges)
}

/// The runtime layout a packed plan holds, read back from its temporal
/// coefficient records: each names its record, its lane, its drive's kind
/// and its authored phase.
async fn packed_runtime_layout(
    plan: &CanonicalGpuPlan,
    pace: &Pace,
) -> Result<CanonicalRuntimeLayout, CanonicalGpuBuildError> {
    let manifest = plan
        .manifest
        .temporal
        .ok_or(CanonicalGpuBuildError::InvalidLayout(
            "a temporal runtime signature requires a temporal generation",
        ))?;
    let header = plan.tables[manifest.header_offset].data;
    let mut layout =
        CanonicalRuntimeLayout::with_materials(plan.temporal_runtime_materials.iter().copied());
    let ranges = [
        (header.x as usize, manifest.primary_record_count),
        (header.z as usize, manifest.complementary_record_count),
    ];
    for (start, count) in ranges {
        for record in temporal_coefficient_range(plan, start, count)? {
            let metadata = record[0].data;
            let kind = temporal_drive_kind_of_code(metadata.z).ok_or(
                CanonicalGpuBuildError::InvalidLayout(
                    "a temporal coefficient names an invalid runtime drive",
                ),
            )?;
            let signature = CanonicalDriveSignature::new(kind, f32::from_bits(record[2].data.z))?;
            layout.set_drive(metadata.x as usize, metadata.y as usize, signature)?;
            pace.tick(TEMPORAL_COEFFICIENT_WORDS).await;
        }
    }
    // The loss records name the driven loss lanes, as the host's layout does
    // (NUM-13 of the 2026-10-20 review). An undriven record is a channel
    // with no carrier or a site no channel reaches, packed alike on the
    // electric lane, and names none.
    let losses = plan.tables[manifest.header_offset + 2].data;
    let loss_ranges = [
        (losses.x as usize, manifest.primary_record_count),
        (losses.y as usize, manifest.complementary_record_count),
    ];
    for (start, count) in loss_ranges {
        for record in temporal_coefficient_range(plan, start, count)? {
            let metadata = record[0].data;
            let kind = temporal_drive_kind_of_code(metadata.z).ok_or(
                CanonicalGpuBuildError::InvalidLayout(
                    "a temporal loss names an invalid runtime drive",
                ),
            )?;
            pace.tick(TEMPORAL_COEFFICIENT_WORDS).await;
            if kind == CanonicalDriveKind::None {
                continue;
            }
            let signature = CanonicalDriveSignature::new(kind, f32::from_bits(record[2].data.z))?;
            layout.set_drive(metadata.x as usize, metadata.y as usize, signature)?;
        }
    }
    Ok(layout)
}

fn transfer_word(x: u32, y: u32, z: u32, w: u32) -> GpuCanonicalTransferWord {
    GpuCanonicalTransferWord {
        data: UVec4::new(x, y, z, w),
    }
}

fn transfer_float_word(
    values: [f64; 4],
) -> Result<GpuCanonicalTransferWord, CanonicalGpuBuildError> {
    Ok(transfer_word(
        finite_f32(values[0], "transfer coefficient")?.to_bits(),
        finite_f32(values[1], "transfer coefficient")?.to_bits(),
        finite_f32(values[2], "transfer coefficient")?.to_bits(),
        finite_f32(values[3], "transfer coefficient")?.to_bits(),
    ))
}

async fn pack_transfer_scalars(
    words: &mut Vec<GpuCanonicalTransferWord>,
    values: &[f64],
    pace: &Pace,
) -> Result<(), CanonicalGpuBuildError> {
    for slice in values.chunks(SCALAR_SLICE) {
        for values in slice.chunks(4) {
            let mut packed = [0.0; 4];
            packed[..values.len()].copy_from_slice(values);
            words.push(transfer_float_word(packed)?);
        }
        pace.tick(slice.len()).await;
    }
    Ok(())
}

struct CompiledBoundary {
    words: Vec<GpuCanonicalTableWord>,
    trace_positions: Vec<u32>,
    offsets: (u32, u32, u32, u32),
    trace_count: usize,
    mode_count: usize,
    /// How many diagonal-preconditioned sweeps the trace solve runs. The host
    /// encodes that many dispatches, alternating two lanes, so the count is the
    /// only thing the device needs to be told about it. Always even, so the
    /// answer lands in the lane the rest of the pass reads.
    trace_sweeps: u32,
    /// Whether a dense inverse follows the transposed trace matrix, in which
    /// case the host encodes one pass in place of the sweeps.
    trace_direct: bool,
}

/// Boundary dispatches a step encodes: prepare, reduce and finalize at each of
/// the two kicks, and between them either one inverse pass or two passes a
/// sweep.
/// The fourth-order step's passes a step: the drift form's three, two of
/// which return at once on a fixed generation's assembled rows, or the kick
/// form's two before each kick.
fn fourth_order_dispatches(flags: u32) -> usize {
    if flags & FOURTH_ORDER_FLAG == 0 {
        0
    } else if flags & KICK_FORM_FLAG != 0 {
        4
    } else {
        3
    }
}

/// Every wall dispatch a step encodes, by the way the plan steps its walls.
/// The trapezoid rule's first kick takes prepare and reduce, which leave the
/// explicit half, after a nonlinear wall's field pass; its second prepare,
/// reduce and the solve - once on a linear wall, a nonlinear one's Newton
/// budget of times, each after its linearization - and finalize; a
/// prescribed trace one more pass for the pins' shares; the drift form four
/// for the walls' share of `ũ`, and the kick form three for the walls' rate
/// before its second kick.
fn wall_dispatches(flags: u32, trace_count: usize, sweeps: usize, direct: bool) -> usize {
    if trace_count == 0 {
        return 0;
    }
    let nonlinear = flags & NONLINEAR_TRACE_FLAG != 0;
    if flags & TRAPEZOID_WALL_FLAG == 0 {
        return if nonlinear {
            nonlinear_trace_dispatches(trace_count, sweeps)
        } else {
            trace_dispatches(trace_count, sweeps, direct)
        };
    }
    let solve = if direct { 1 } else { 2 * sweeps };
    let implicit = if nonlinear {
        NONLINEAR_TRACE_SOLVES * (1 + 2 + solve)
    } else {
        2 + solve
    };
    let fourth_order = flags & FOURTH_ORDER_FLAG != 0;
    let kick_form = fourth_order && flags & KICK_FORM_FLAG != 0;
    usize::from(nonlinear)
        + 2
        + implicit
        + 1
        + usize::from(flags & PRESCRIBED_TRACE_FLAG != 0)
        + 4 * usize::from(fourth_order && !kick_form)
        + 3 * usize::from(kick_form)
}

fn trace_dispatches(trace_count: usize, sweeps: usize, direct: bool) -> usize {
    if trace_count == 0 {
        return 0;
    }
    6 + 2 * if direct { 1 } else { 2 * sweeps }
}

/// The same for a nonlinear wall: per kick, one linearization per solve,
/// then prepare, reduce and the solve itself for each, and one finalize.
fn nonlinear_trace_dispatches(trace_count: usize, sweeps: usize) -> usize {
    if trace_count == 0 {
        return 0;
    }
    2 * (1 + NONLINEAR_TRACE_SOLVES * (3 + 2 * sweeps))
}

async fn compile_boundary(
    operator: &CanonicalWaveOperator,
    factor: Option<&CanonicalOutgoingMidpointFactor>,
    prescribed_trace: &[bool],
    pace: &Pace,
) -> Result<CompiledBoundary, CanonicalGpuBuildError> {
    let mut positions = vec![NO_INDEX; operator.degrees_of_freedom()];
    let Some(outgoing) = operator.outgoing_boundary() else {
        if factor.is_some() {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "an outgoing factor exists without a boundary",
            ));
        }
        return Ok(CompiledBoundary {
            words: Vec::new(),
            trace_positions: positions,
            offsets: (0, 0, 0, 0),
            trace_count: 0,
            mode_count: 0,
            trace_sweeps: 0,
            trace_direct: false,
        });
    };
    let factor = factor.ok_or(CanonicalGpuBuildError::InvalidLayout(
        "the outgoing boundary has no midpoint factor",
    ))?;
    let export = factor.export_with_prescribed(prescribed_trace)?;
    let trace_count = outgoing.trace_nodes().len();
    if export.trace_count != trace_count {
        return Err(CanonicalGpuBuildError::InvalidLayout(
            "the outgoing factor does not match its trace",
        ));
    }
    if trace_count > CANONICAL_GPU_MAX_WORKGROUPS {
        return Err(CanonicalGpuBuildError::InvalidLayout(
            "the outgoing trace has more nodes than a dispatch has workgroups",
        ));
    }
    let mut words = Vec::new();
    let trace_offset = words.len();
    for (position, node) in outgoing.trace_nodes().iter().copied().enumerate() {
        positions[node as usize] = position as u32;
        words.push(GpuCanonicalTableWord {
            data: UVec4::new(
                node,
                finite_f32(1.0 / operator.primary_mass()[node as usize], "trace mass")?.to_bits(),
                finite_f32(
                    operator.first_order_boundary_damping()[node as usize],
                    "trace damping",
                )?
                .to_bits(),
                0,
            ),
        });
    }
    let mode_offset = words.len();
    let elimination_by_mode = export
        .eliminated
        .iter()
        .map(|entry| (entry.mode_index, entry))
        .collect::<std::collections::BTreeMap<_, _>>();
    let energy = export.energy_transform;
    let inverse_energy = export.inverse_energy_transform;
    let residues = [6.0 / 7.0, -8.0 / 7.0, 2.0 / 7.0];
    for (mode_index, mode) in outgoing.modes().iter().enumerate() {
        let root = mode.decay.sqrt();
        let residue_z: [f64; 3] = std::array::from_fn(|column| {
            root * (0..3)
                .map(|pole| residues[pole] * inverse_energy[pole][column])
                .sum::<f64>()
        });
        let input_gain: [f64; 3] =
            std::array::from_fn(|row| root * energy[row].iter().sum::<f64>());
        let generator: [[f64; 3]; 3] = std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                (0..3)
                    .map(|pole| {
                        energy[row][pole]
                            * (-mode.decay * pole as f64)
                            * inverse_energy[pole][column]
                    })
                    .sum()
            })
        });
        let elimination = elimination_by_mode.get(&mode_index).copied();
        let auxiliary = mode
            .auxiliary_offset()
            .map(|offset| offset + operator.thin_gap_samples().len())
            .map_or(NO_INDEX, |offset| offset as u32);
        words.push(GpuCanonicalTableWord {
            data: UVec4::new(
                finite_f32(mode.decay, "outgoing decay")?.to_bits(),
                auxiliary,
                elimination.is_some() as u32,
                0,
            ),
        });
        words.push(f64_triplet(residue_z)?);
        words.push(f64_triplet(input_gain)?);
        for row in generator {
            words.push(f64_triplet(row)?);
        }
        for row in 0..3 {
            words.push(f64_triplet(
                elimination.map_or([0.0; 3], |entry| entry.inverse[row]),
            )?);
        }
        words.push(f64_triplet(
            elimination.map_or([0.0; 3], |entry| entry.aqz_coefficient),
        )?);
        words.push(f64_triplet(
            elimination.map_or([0.0; 3], |entry| entry.solved_column_coefficient),
        )?);
        let b = (31.0_f64 / 7.0).sqrt();
        let ell = [0.0, 1.0 - b, 2.0 * b - 4.0];
        let loss_coefficient: [f64; 3] = std::array::from_fn(|column| {
            root * (0..3)
                .map(|pole| ell[pole] * inverse_energy[pole][column])
                .sum::<f64>()
        });
        words.push(f64_triplet(loss_coefficient)?);
        pace.tick(4 * MODE_WORDS).await;
    }
    debug_assert_eq!(
        words.len(),
        mode_offset + outgoing.modes().len() * MODE_WORDS
    );
    let trace_matrix_offset = words.len();
    let traces = outgoing
        .modes()
        .iter()
        .map(|mode| mode.trace())
        .collect::<Vec<_>>();
    pack_scalars(&mut words, &traces, "outgoing trace matrix", pace).await?;
    // The mass-free trace system: `D + Gamma` per trace row, then `a_k - 1` per
    // mode. Both are divided by, or multiplied into, the stage's own mass on
    // the device, so nothing here has to be rebuilt when a drive moves it. A
    // driven generation's boundary buffer is therefore linear in the trace; a
    // fixed one adds its `trace^2` inverse below.
    let solve_offset = words.len();
    pack_scalars(
        &mut words,
        &[&export.diagonal, &export.modal_correction],
        "outgoing trace system",
        pace,
    )
    .await?;
    let mut transposed = ScalarLanes::default();
    for trace in 0..trace_count {
        for mode in outgoing.modes() {
            transposed.push(
                &mut words,
                mode.trace()[trace],
                "transposed outgoing trace matrix",
            )?;
        }
        pace.tick(outgoing.modes().len()).await;
    }
    transposed.finish(&mut words);
    // A fixed generation's inverse, where the shader finds it without being
    // told: straight after the transposed matrix. With it the solve is one
    // pass of `trace^2` against the sweep's `2 x sweeps x trace x modes`, and
    // the dispatch count drops by the same factor.
    let trace_direct = match &export.direct_inverse {
        Some(inverse) => {
            if inverse.len() != trace_count * trace_count {
                return Err(CanonicalGpuBuildError::InvalidLayout(
                    "the outgoing trace inverse does not match the trace",
                ));
            }
            pack_scalars(&mut words, &[inverse], "outgoing trace inverse", pace).await?;
            true
        }
        None => false,
    };
    modes_within_trace(outgoing.modes().len(), trace_count)?;
    Ok(CompiledBoundary {
        words,
        trace_positions: positions,
        offsets: (
            usize_u32(trace_offset)?,
            usize_u32(mode_offset)?,
            usize_u32(trace_matrix_offset)?,
            usize_u32(solve_offset)?,
        ),
        trace_count,
        mode_count: outgoing.modes().len(),
        trace_sweeps: usize_u32(export.device_sweeps)?,
        trace_direct,
    })
}

/// The wall's per-mode passes take a workgroup a mode but are dispatched by
/// the trace's count, which a mode past it would never reach. A factor holds
/// one mode a trace node, so they agree; nothing held them to.
fn modes_within_trace(mode_count: usize, trace_count: usize) -> Result<(), CanonicalGpuBuildError> {
    if mode_count <= trace_count {
        return Ok(());
    }
    Err(CanonicalGpuBuildError::InvalidLayout(
        "the outgoing boundary has more modes than trace nodes",
    ))
}

fn gpu_signal(
    signal: TimeSignal,
    clock: CanonicalGpuClock,
) -> Result<Vec4, CanonicalGpuBuildError> {
    let [offset, amplitude, frequency, phase] = signal.carrier();
    let omega = std::f64::consts::TAU * frequency;
    let omega_f32 = finite_f32(omega, "signal angular frequency")?;
    if omega_f32.abs() > f32::MAX / 256.0 {
        return Err(CanonicalGpuBuildError::Unrepresentable(
            "signal angular frequency",
        ));
    }
    // A harmonic's phase is anchored at the epoch origin; a pulse's carrier
    // counts from the pulse's own centre.
    let anchor = if signal.is_pulsed() {
        0.0
    } else {
        omega * clock.epoch_origin_seconds
    };
    Ok(Vec4::new(
        finite_f32(offset, "signal offset")?,
        finite_f32(amplitude, "signal amplitude")?,
        omega_f32,
        finite_f32(reduced_phase(phase + anchor), "signal phase anchor")?,
    ))
}

/// A pulse's window as the device reads it: its start relative to the epoch
/// origin, its repeat, its half duration and its shape's own parameter.
struct GpuPulseWindow {
    window: Vec4,
    shape: u32,
    /// What the f32 start leaves of the f64 one, which only a patch upload,
    /// relative to t = 0, needs.
    start_low: f32,
}

/// The start is kept small as the shader keeps it: a train's within one
/// repeat before the origin, and a single pulse's, once it is over, where it
/// cannot come round again.
fn gpu_pulse_window(
    signal: TimeSignal,
    epoch_origin_seconds: f64,
) -> Result<Option<GpuPulseWindow>, CanonicalGpuBuildError> {
    signal
        .train()
        .map(|train| gpu_pulse_train_window(train, epoch_origin_seconds))
        .transpose()
}

/// The shape code a pulse window carries beside it.
fn pulse_shape(envelope: PulseEnvelope) -> u32 {
    match envelope {
        PulseEnvelope::FlatTop { .. } => PULSE_FLAT_TOP,
        PulseEnvelope::Gaussian { .. } => PULSE_GAUSSIAN,
        PulseEnvelope::Sinc { .. } => PULSE_SINC,
    }
}

/// A pulse train's window against the epoch origin, its start kept small as
/// the device's rebase keeps it.
fn gpu_pulse_train_window(
    train: PulseTrain,
    epoch_origin_seconds: f64,
) -> Result<GpuPulseWindow, CanonicalGpuBuildError> {
    let PulseTrain {
        envelope,
        start,
        repeat,
    } = train;
    let shape = pulse_shape(envelope);
    let parameter = match envelope {
        PulseEnvelope::FlatTop { edge, .. } => edge,
        PulseEnvelope::Gaussian { width } => width,
        PulseEnvelope::Sinc { bandwidth_hz, .. } => bandwidth_hz,
    };
    let duration = envelope.duration();
    let mut relative = start - epoch_origin_seconds;
    if repeat > 0.0 {
        if relative < 0.0 {
            relative -= repeat * (relative / repeat).ceil();
        }
    } else {
        relative = relative.max(-(duration + 1.0));
    }
    let high = finite_f32(relative, "pulse start")?;
    let window = Vec4::new(
        high,
        finite_f32(repeat, "pulse repeat")?,
        finite_f32(0.5 * duration, "pulse duration")?,
        finite_f32(parameter, "pulse envelope")?,
    );
    if !(window.z > 0.0 && window.w > 0.0) {
        return Err(CanonicalGpuBuildError::Unrepresentable("pulse envelope"));
    }
    Ok(GpuPulseWindow {
        window,
        shape,
        start_low: finite_f32(relative - f64::from(high), "pulse start residual")?,
    })
}

fn gpu_drive(
    drive: CanonicalRateDrive,
    clock: CanonicalGpuClock,
) -> Result<[GpuCanonicalTableWord; DRIVE_WORDS], CanonicalGpuBuildError> {
    let (signal, kind, rate_anchor) = match drive {
        CanonicalRateDrive::Direct(signal) if signal.is_pulsed() => (signal, DRIVE_PULSE, 0.0),
        CanonicalRateDrive::Direct(signal) => (signal, DRIVE_HARMONIC, 0.0),
        CanonicalRateDrive::LegacyIntegratedHarmonic { acceleration, .. } => (
            acceleration,
            DRIVE_INTEGRATED,
            drive.value(clock.epoch_origin_seconds)?,
        ),
    };
    let parameters = float_word(gpu_signal(signal, clock)?);
    let pulse = gpu_pulse_window(signal, clock.epoch_origin_seconds)?;
    let runtime = GpuCanonicalTableWord {
        data: UVec4::new(
            kind,
            finite_f32(rate_anchor, "source rate anchor")?.to_bits(),
            pulse.as_ref().map_or(0, |pulse| pulse.shape),
            pulse.as_ref().map_or(0, |pulse| pulse.start_low.to_bits()),
        ),
    };
    let window = float_word(pulse.map_or(Vec4::ZERO, |pulse| pulse.window));
    Ok([parameters, runtime, window, parameters, runtime, window])
}

/// The signal a drive's carrier follows.
fn drive_signal(drive: CanonicalRateDrive) -> TimeSignal {
    match drive {
        CanonicalRateDrive::Direct(signal) => signal,
        CanonicalRateDrive::LegacyIntegratedHarmonic { acceleration, .. } => acceleration,
    }
}

/// How far an edit moves a carrier's authored phase, in `(-π, π]`. A
/// running carrier is kept continuous through an edit and then stepped by
/// this, so a phase edit moves the wave as authored while a frequency edit
/// alone does not jump it.
fn carrier_phase_step(current: CanonicalRateDrive, target: CanonicalRateDrive) -> f64 {
    let step = drive_signal(target).carrier()[3] - drive_signal(current).carrier()[3];
    step.sin().atan2(step.cos())
}

/// `target`'s drive as a live patch uploads it: a harmonic's phase word
/// holds the step from `current`'s authored phase, which the device adds to
/// the phase its carrier has reached; a pulse is as authored.
fn patched_drive(
    current: CanonicalRateDrive,
    target: CanonicalRateDrive,
    clock: CanonicalGpuClock,
) -> Result<[GpuCanonicalTableWord; DRIVE_WORDS], CanonicalGpuBuildError> {
    let mut words = gpu_drive(target, clock)?;
    if !drive_signal(target).is_pulsed() {
        let step = finite_f32(carrier_phase_step(current, target), "carrier phase step")?;
        // The carrier word of each of the record's two slots.
        words[0].data.w = step.to_bits();
        words[3].data.w = step.to_bits();
    }
    Ok(words)
}

/// The drive kind a coefficient record carries in its metadata word.
fn temporal_drive_kind(drive: TimeDriveValues) -> u32 {
    match drive {
        TimeDriveValues::None => TEMPORAL_DRIVE_NONE,
        TimeDriveValues::ParametricPump { .. } => TEMPORAL_DRIVE_PUMP,
        TimeDriveValues::TimeCrystal { .. } => TEMPORAL_DRIVE_CRYSTAL,
        TimeDriveValues::TravellingModulation { .. } => TEMPORAL_DRIVE_TRAVELLING,
    }
}

fn temporal_drive_kind_of_code(code: u32) -> Option<CanonicalDriveKind> {
    match code {
        TEMPORAL_DRIVE_NONE => Some(CanonicalDriveKind::None),
        TEMPORAL_DRIVE_PUMP => Some(CanonicalDriveKind::ParametricPump),
        TEMPORAL_DRIVE_CRYSTAL => Some(CanonicalDriveKind::TimeCrystal),
        TEMPORAL_DRIVE_TRAVELLING => Some(CanonicalDriveKind::TravellingModulation),
        _ => None,
    }
}

fn temporal_drive_index(drive: CanonicalMaterialDrive) -> u32 {
    match drive {
        CanonicalMaterialDrive::MassCoefficient => 0,
        CanonicalMaterialDrive::StiffnessCoefficient => 1,
        CanonicalMaterialDrive::ElectricLoss => 2,
        CanonicalMaterialDrive::MagneticLoss => 3,
    }
}

/// Primary contribution indices grouped by node, stable within each node, as
/// CSR offsets and indices: the order a node's records are packed in.
fn contributions_by_node(
    contributions: &[LinearPrimaryContribution],
    node_count: usize,
) -> Result<(Vec<usize>, Vec<u32>), CanonicalGpuBuildError> {
    let mut offsets = vec![0_usize; node_count + 1];
    for contribution in contributions {
        let node = contribution.node as usize;
        if node >= node_count {
            return Err(CanonicalGpuBuildError::InvalidLayout(
                "a primary contribution names a node outside its generation",
            ));
        }
        offsets[node + 1] += 1;
    }
    for node in 0..node_count {
        offsets[node + 1] += offsets[node];
    }
    let mut next = offsets.clone();
    let mut indices = vec![0_u32; contributions.len()];
    for (index, contribution) in contributions.iter().enumerate() {
        let slot = &mut next[contribution.node as usize];
        indices[*slot] = usize_u32(index)?;
        *slot += 1;
    }
    Ok((offsets, indices))
}

/// One block of packed coefficient records, read in place.
fn temporal_coefficient_range(
    plan: &CanonicalGpuPlan,
    start: usize,
    count: usize,
) -> Result<std::slice::ChunksExact<'_, GpuCanonicalTableWord>, CanonicalGpuBuildError> {
    let end = count
        .checked_mul(TEMPORAL_COEFFICIENT_WORDS)
        .and_then(|words| start.checked_add(words))
        .filter(|end| *end <= plan.tables.len())
        .ok_or(CanonicalGpuBuildError::InvalidLayout(
            "a temporal coefficient range exceeds its table",
        ))?;
    Ok(plan.tables[start..end].chunks_exact(TEMPORAL_COEFFICIENT_WORDS))
}

fn temporal_coefficient_records(
    plan: &CanonicalGpuPlan,
    header: UVec4,
) -> Result<Vec<[GpuCanonicalTableWord; TEMPORAL_COEFFICIENT_WORDS]>, CanonicalGpuBuildError> {
    let manifest = plan
        .manifest
        .temporal
        .ok_or(CanonicalGpuBuildError::InvalidLayout(
            "a temporal table has no manifest",
        ))?;
    let ranges = [
        (header.x as usize, manifest.primary_record_count),
        (header.z as usize, manifest.complementary_record_count),
    ];
    let mut records =
        Vec::with_capacity(manifest.primary_record_count + manifest.complementary_record_count);
    for (start, count) in ranges {
        for words in temporal_coefficient_range(plan, start, count)? {
            records.push([words[0], words[1], words[2], words[3]]);
        }
    }
    Ok(records)
}

fn temporal_drive_from_index(index: u32) -> CanonicalMaterialDrive {
    match index {
        0 => CanonicalMaterialDrive::MassCoefficient,
        1 => CanonicalMaterialDrive::StiffnessCoefficient,
        2 => CanonicalMaterialDrive::ElectricLoss,
        3 => CanonicalMaterialDrive::MagneticLoss,
        _ => unreachable!("material runtime lanes are fixed at four"),
    }
}

/// A loss record in the coefficient record's shape: the channel's drive as a
/// linear, unswitched law, and its base rate where a coefficient record holds
/// its reference. A site no channel reaches is a zero rate under no drive.
fn pack_temporal_loss(
    loss: CanonicalTemporalLossSample,
    runtime_indices: &BTreeMap<MaterialId, u32>,
) -> Result<[GpuCanonicalTableWord; TEMPORAL_COEFFICIENT_WORDS], CanonicalGpuBuildError> {
    let runtime_index =
        *runtime_indices
            .get(&loss.material)
            .ok_or(CanonicalGpuBuildError::InvalidLayout(
                "a temporal loss has no material runtime record",
            ))?;
    let sample = CanonicalTemporalCoefficientSample {
        material: loss.material,
        coordinates: loss.coordinates,
        drive: loss.drive.unwrap_or(CanonicalMaterialDrive::ElectricLoss),
        law: CoefficientLawValues {
            field: FieldLawValues::Linear,
            drive: if loss.drive.is_some() {
                loss.law.drive
            } else {
                TimeDriveValues::None
            },
            gate: loss.drive.and(loss.law.gate),
            alternate: None,
            inverted: false,
        },
    };
    let mut words = pack_temporal_coefficient(sample, runtime_index, 1.0)?;
    if !loss.base_rate.is_finite() || loss.base_rate < 0.0 {
        return Err(CanonicalGpuBuildError::Unrepresentable(
            "temporal loss rate",
        ));
    }
    words[1].data.x = finite_f32(loss.base_rate, "temporal loss rate")?.to_bits();
    // Van der Pol carries `1/a²` in the field word a loss never uses.
    if let RateLawValues::VanDerPol { threshold, .. } = loss.law.rate {
        words[0].data.w |= TEMPORAL_LOSS_VAN_DER_POL;
        words[3].data.x =
            finite_f32(1.0 / (threshold * threshold), "van der Pol threshold")?.to_bits();
    }
    Ok(words)
}

/// One restoring record: the law, the authored lumped mass its force is
/// weighed by, and the law's parameters (`ω₀²`, or `λ` and the bound).
fn pack_restoring(
    law: RestoringLawValues,
    mass: f64,
) -> Result<GpuCanonicalTableWord, CanonicalGpuBuildError> {
    let (kind, first, second) = match law {
        RestoringLawValues::None => (0, 0.0, 0.0),
        RestoringLawValues::KleinGordon { omega0 } => {
            (RESTORING_KLEIN_GORDON, omega0 * omega0, 0.0)
        }
        RestoringLawValues::SineGordon { omega0 } => (
            RESTORING_SINE_GORDON,
            omega0 * omega0,
            funfern_core::SINE_GORDON_PHASE_BOUND,
        ),
        RestoringLawValues::Phi4 {
            lambda,
            amplitude_bound,
        } => (RESTORING_PHI4, lambda, amplitude_bound),
    };
    Ok(GpuCanonicalTableWord {
        data: UVec4::new(
            kind,
            finite_f32(mass, "restoring mass")?.to_bits(),
            finite_f32(first, "restoring coefficient")?.to_bits(),
            finite_f32(second, "restoring amplitude bound")?.to_bits(),
        ),
    })
}

fn pack_temporal_coefficient(
    sample: CanonicalTemporalCoefficientSample,
    runtime_index: u32,
    reference: f64,
) -> Result<[GpuCanonicalTableWord; TEMPORAL_COEFFICIENT_WORDS], CanonicalGpuBuildError> {
    let kind = temporal_drive_kind(sample.law.drive);
    let (depth, angular_frequency, shape, spatial_phase) = match sample.law.drive {
        TimeDriveValues::None => (0.0, 0.0, 0.0, 0.0),
        TimeDriveValues::ParametricPump {
            depth,
            frequency_hz,
            ..
        } => (depth, std::f64::consts::TAU * frequency_hz, 0.0, 0.0),
        TimeDriveValues::TimeCrystal {
            depth,
            frequency_hz,
            sharpness,
            ..
        } => (depth, std::f64::consts::TAU * frequency_hz, sharpness, 0.0),
        TimeDriveValues::TravellingModulation {
            depth,
            frequency_hz,
            wavenumber,
            angle_radians,
            ..
        } => {
            let along = sample.coordinates.x * angle_radians.cos()
                + sample.coordinates.y * angle_radians.sin();
            (
                depth,
                std::f64::consts::TAU * frequency_hz,
                0.0,
                wavenumber * along,
            )
        }
    };
    let (field_flag, field_words) = pack_field_law(sample.law.field, sample.law.inverted)?;
    // A gate on no drive has nothing to gate, and the law refuses one.
    let gate_flags = match sample.law.gate {
        Some(train) if sample.law.drive != TimeDriveValues::None => {
            TEMPORAL_GATED | (pulse_shape(train.envelope) << TEMPORAL_GATE_SHAPE_SHIFT)
        }
        _ => 0,
    };
    let flags = (u32::from(sample.law.alternate.is_some()) * TEMPORAL_HAS_ALTERNATE)
        | (u32::from(sample.law.inverted) * TEMPORAL_INVERTED)
        | field_flag
        | gate_flags;
    let reference_f32 = finite_f32(reference, "temporal reference coefficient")?;
    let alternate_f32 = finite_f32(
        sample.law.alternate.unwrap_or(1.0),
        "temporal alternate coefficient",
    )?;
    let depth_f32 = finite_f32(depth, "temporal drive depth")?;
    let drive_minimum = 1.0 - depth_f32;
    let drive_maximum = 1.0 + depth_f32;
    let switch_minimum = 1.0_f32.min(alternate_f32);
    let switch_maximum = 1.0_f32.max(alternate_f32);
    let product_minimum = drive_minimum * switch_minimum;
    let product_maximum = drive_maximum * switch_maximum;
    let (factor_minimum, factor_maximum) = if sample.law.inverted {
        (product_maximum.recip(), product_minimum.recip())
    } else {
        (product_minimum, product_maximum)
    };
    if reference_f32 <= 0.0
        || alternate_f32 <= 0.0
        || factor_minimum <= 0.0
        || !factor_minimum.is_finite()
        || !factor_maximum.is_finite()
    {
        return Err(CanonicalGpuBuildError::Unrepresentable(
            "temporal coefficient trajectory",
        ));
    }
    Ok([
        GpuCanonicalTableWord {
            data: UVec4::new(
                runtime_index,
                temporal_drive_index(sample.drive),
                kind,
                flags,
            ),
        },
        finite_float_word(
            [
                reference,
                sample.law.alternate.unwrap_or(1.0),
                depth,
                angular_frequency,
            ],
            "temporal coefficient",
        )?,
        finite_float_word(
            [
                shape,
                spatial_phase,
                sample.law.drive.authored_phase_radians(),
                0.0,
            ],
            "temporal coefficient",
        )?,
        finite_float_word(field_words, "temporal field law")?,
    ])
}

/// The flag and parameter word of one record's field law. Only the executed
/// subset reaches here - the operator refused the rest at compile time - and
/// a law it executes is refused again rather than dropped if it somehow is
/// not one of the two the device knows.
fn pack_field_law(
    law: FieldLawValues,
    inverted: bool,
) -> Result<(u32, [f64; 4]), CanonicalGpuBuildError> {
    if law.executable(inverted).is_err() {
        return Err(CanonicalGpuBuildError::Unrepresentable(
            "a field law the device does not execute",
        ));
    }
    let bound = law.amplitude_bound().unwrap_or(0.0);
    Ok(match law {
        FieldLawValues::Linear => (0, [0.0; 4]),
        FieldLawValues::Polynomial { chi2, .. } => {
            let minimum = if chi2 >= 0.0 {
                1.0
            } else {
                1.0 + chi2 * bound * bound
            };
            (TEMPORAL_FIELD_KERR, [chi2, 0.0, bound, minimum])
        }
        FieldLawValues::Saturable { chi, saturation } => (
            TEMPORAL_FIELD_SATURABLE,
            [
                chi,
                saturation,
                0.0,
                (1.0 + chi * saturation * saturation).min(1.0),
            ],
        ),
    })
}

fn finite_float_word(
    values: [f64; 4],
    name: &'static str,
) -> Result<GpuCanonicalTableWord, CanonicalGpuBuildError> {
    Ok(float_word(Vec4::new(
        finite_f32(values[0], name)?,
        finite_f32(values[1], name)?,
        finite_f32(values[2], name)?,
        finite_f32(values[3], name)?,
    )))
}

fn pair(a: Point2, b: Point2) -> Result<Vec4, CanonicalGpuBuildError> {
    Ok(Vec4::new(
        finite_f32(a.x, "curl")?,
        finite_f32(a.y, "curl")?,
        finite_f32(b.x, "curl")?,
        finite_f32(b.y, "curl")?,
    ))
}

fn table_word(index: u32, kind: u32, x: f32, y: f32) -> GpuCanonicalTableWord {
    GpuCanonicalTableWord {
        data: UVec4::new(index, kind, x.to_bits(), y.to_bits()),
    }
}

fn float_word(values: Vec4) -> GpuCanonicalTableWord {
    GpuCanonicalTableWord {
        data: UVec4::new(
            values.x.to_bits(),
            values.y.to_bits(),
            values.z.to_bits(),
            values.w.to_bits(),
        ),
    }
}

fn f64_triplet(values: [f64; 3]) -> Result<GpuCanonicalTableWord, CanonicalGpuBuildError> {
    Ok(float_word(Vec4::new(
        finite_f32(values[0], "boundary coefficient")?,
        finite_f32(values[1], "boundary coefficient")?,
        finite_f32(values[2], "boundary coefficient")?,
        0.0,
    )))
}

/// The values of `slices`, end to end, four to a word, the last word padded
/// with zeros. Stops after every [`SCALAR_SLICE`] values.
async fn pack_scalars(
    target: &mut Vec<GpuCanonicalTableWord>,
    slices: &[&[f64]],
    name: &'static str,
    pace: &Pace,
) -> Result<(), CanonicalGpuBuildError> {
    let mut lanes = ScalarLanes::default();
    for slice in slices {
        for values in slice.chunks(SCALAR_SLICE) {
            for value in values {
                lanes.push(target, *value, name)?;
            }
            pace.tick(values.len()).await;
        }
    }
    lanes.finish(target);
    Ok(())
}

/// Frees `vectors` a slice of them at a time, with a stop after each: a
/// generation's per-node tables are 87,000 vectors at 87,000 nodes, and freed
/// at once they took a few milliseconds.
async fn drop_paced<T>(vectors: Vec<Vec<T>>, pace: &Pace) {
    let mut vectors = vectors.into_iter();
    loop {
        let mut freed = 0;
        for vector in vectors.by_ref().take(SERIALIZED_SLICE) {
            freed += vector.len() + 4;
        }
        if freed == 0 {
            return;
        }
        pace.tick(freed).await;
    }
}

/// Scalars packed four to a word as they come.
#[derive(Default)]
struct ScalarLanes {
    lanes: [f32; 4],
    lane: usize,
}

impl ScalarLanes {
    fn push(
        &mut self,
        target: &mut Vec<GpuCanonicalTableWord>,
        value: f64,
        name: &'static str,
    ) -> Result<(), CanonicalGpuBuildError> {
        self.lanes[self.lane] = finite_f32(value, name)?;
        self.lane += 1;
        if self.lane == 4 {
            target.push(float_word(Vec4::from_array(self.lanes)));
            self.lanes = [0.0; 4];
            self.lane = 0;
        }
        Ok(())
    }

    /// Packs what is left, padded with zeros.
    fn finish(self, target: &mut Vec<GpuCanonicalTableWord>) {
        if self.lane != 0 {
            target.push(float_word(Vec4::from_array(self.lanes)));
        }
    }
}

/// Whether two generations' node records match in everything a live law patch
/// must keep, which is all of it but the filter's reach: that follows the law,
/// and the patch carries the target's.
fn same_nodes_but_reach(current: &[GpuCanonicalNode], target: &[GpuCanonicalNode]) -> bool {
    current.len() == target.len()
        && current.iter().zip(target).all(|(current, target)| {
            let mut target = *target;
            target.damping_support.z = current.damping_support.z;
            *current == target
        })
}

fn finite_f32(value: f64, name: &'static str) -> Result<f32, CanonicalGpuBuildError> {
    let converted = value as f32;
    if value.is_finite() && converted.is_finite() {
        Ok(converted)
    } else {
        Err(CanonicalGpuBuildError::Unrepresentable(name))
    }
}

/// An epoch origin as the device keeps it: whole seconds in the first part,
/// exact in f32 up to 2^24 s, and the fraction, in [0, 1), in the second, so
/// that the device moves it on by exact sums (`advance_origin`).
pub(crate) fn split_f64(value: f64) -> Result<[f32; 2], CanonicalGpuBuildError> {
    let whole = value.floor();
    let high = if whole.abs() < 16_777_216.0 {
        whole as f32
    } else {
        finite_f32(value, "clock epoch origin")?
    };
    let low = finite_f32(value - high as f64, "clock epoch origin residual")?;
    Ok([high, low])
}

fn loss_fraction(
    rate: f64,
    duration: f64,
    name: &'static str,
) -> Result<f32, CanonicalGpuBuildError> {
    if !rate.is_finite() || rate < 0.0 || !duration.is_finite() || duration < 0.0 {
        return Err(CanonicalGpuBuildError::Unrepresentable(name));
    }
    finite_f32(-(-duration * rate).exp_m1(), name)
}

fn usize_u32(value: usize) -> Result<u32, CanonicalGpuBuildError> {
    value
        .try_into()
        .map_err(|_| CanonicalGpuBuildError::InvalidLayout("a GPU table exceeds u32 indexing"))
}

fn reduced_phase(value: f64) -> f64 {
    let phase = value.rem_euclid(std::f64::consts::TAU);
    if phase > std::f64::consts::PI {
        phase - std::f64::consts::TAU
    } else {
        phase
    }
}

const GPU_STATUS_READY: u32 = 1;
const GPU_STATUS_FAILED: u32 = 2;
const GPU_HANDOFF_PENDING: u32 = u32::MAX;
pub const CANONICAL_FAILURE_LAYOUT: u32 = 1;
pub const CANONICAL_FAILURE_TIMESTEP: u32 = 2;
pub const CANONICAL_FAILURE_INVERSE_DOMAIN: u32 = 3;
pub const CANONICAL_FAILURE_NON_FINITE: u32 = 4;
pub const CANONICAL_FAILURE_INVERSE_CONVERGENCE: u32 = 5;
pub const CANONICAL_FAILURE_RESTORING_DOMAIN: u32 = 6;

pub const fn canonical_failure_description(reason: u32) -> &'static str {
    match reason {
        CANONICAL_FAILURE_LAYOUT => "layout or transfer consistency check failed",
        CANONICAL_FAILURE_TIMESTEP => "stability or conservative-transfer tolerance failed",
        CANONICAL_FAILURE_INVERSE_DOMAIN => "constitutive inverse left its valid domain",
        CANONICAL_FAILURE_NON_FINITE => "a non-finite field or accounting value was produced",
        CANONICAL_FAILURE_INVERSE_CONVERGENCE => {
            "a constitutive inverse did not converge within its iteration cap"
        }
        CANONICAL_FAILURE_RESTORING_DOMAIN => {
            "the integrated field passed its restoring law's amplitude bound"
        }
        _ => "unknown canonical GPU failure",
    }
}
// Large explicit validation requests are encoded in one command buffer. The
// interactive caller still controls its much smaller per-frame request size.
pub(crate) const MAX_STEPS_PER_FRAME: u64 = 256;
/// Bound CPU-encoded evolution against the steps the queue has retired. Without
/// this fence the render world can keep feeding Metal while a large solve or a
/// backgrounded window completes more slowly, building an unbounded queue of
/// command buffers even though each individual frame is small.
pub(crate) const MAX_ENCODED_STEP_LEAD: u64 = 64;

#[derive(Default)]
pub struct CanonicalGpuStats {
    completed_steps: AtomicU64,
    retired_steps: AtomicU64,
    local_step: AtomicU32,
    dispatches: AtomicU64,
    status: AtomicU32,
    failure: AtomicU32,
    processed_event: AtomicU32,
    event_rejection: AtomicU32,
    /// A probe or far-field recorder's pipeline failed for good, for the
    /// host to report; set by the render world.
    recorder_pipeline_failed: AtomicBool,
    /// The most steps one frame encoded, and the frames the lead fence held
    /// below the per-frame ceiling, for the batching fixture.
    most_encoded: AtomicU64,
    fenced_frames: AtomicU64,
    /// The events the render world encoded for this generation, newest last,
    /// the last [`ENCODED_EVENTS_KEPT`] of them: the timeline the device
    /// was given, for the event fixtures to replay.
    encoded_events: std::sync::Mutex<std::collections::VecDeque<EncodedEvent>>,
}

/// An event as the render world encoded it: its serial, its kind, and the
/// accepted step it lands at, before the steps its frame encodes after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedEvent {
    pub(crate) serial: u32,
    pub(crate) kind: u32,
    pub(crate) step: u64,
}

impl EncodedEvent {
    pub(crate) fn is_pulse(&self) -> bool {
        self.kind == EVENT_PRIMARY_PULSE
    }

    pub(crate) fn is_switch(&self) -> bool {
        self.kind == EVENT_TEMPORAL_SWITCH
    }

    /// Whether it takes away the stationary flux a handoff left.
    pub(crate) fn is_flux_cleanup(&self) -> bool {
        self.kind == EVENT_FLUX_MAINTENANCE
    }
}

/// How many encoded events a generation's stats keep.
const ENCODED_EVENTS_KEPT: usize = 256;

impl CanonicalGpuStats {
    /// Whether a recorder's pipeline has failed for good, so that it records
    /// nothing.
    pub fn recorder_pipeline_failed(&self) -> bool {
        self.recorder_pipeline_failed.load(Ordering::Relaxed)
    }

    pub fn completed_steps(&self) -> u64 {
        self.completed_steps.load(Ordering::Relaxed)
    }

    /// Steps the device has finished executing, learned from the queue rather
    /// than from a readback. This is what the lead fences pace on. The
    /// completed clock arrives with the state it describes, several frames
    /// after the work retired, and a fence counting against it measures that
    /// round trip rather than queue depth: an overloaded scene ran 25-30%
    /// fewer steps under it than the device could execute. It never reads
    /// behind the completed clock, so a queue that has not reported yet leaves
    /// pacing where a readback alone would have put it.
    pub fn retired_steps(&self) -> u64 {
        self.retired_steps
            .load(Ordering::Relaxed)
            .max(self.completed_steps())
    }

    fn retire(&self, steps: u64) {
        self.retired_steps.fetch_max(steps, Ordering::Relaxed);
    }

    pub fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    pub fn local_step(&self) -> u32 {
        self.local_step.load(Ordering::Relaxed)
    }

    pub fn failure(&self) -> u32 {
        self.failure.load(Ordering::Relaxed)
    }

    pub fn status(&self) -> &'static str {
        match self.status.load(Ordering::Relaxed) {
            GPU_STATUS_READY => "ready",
            GPU_STATUS_FAILED => "failed",
            _ => "loading",
        }
    }

    pub fn processed_event(&self) -> u32 {
        self.processed_event.load(Ordering::Relaxed)
    }

    pub fn event_rejection(&self) -> u32 {
        self.event_rejection.load(Ordering::Relaxed)
    }

    /// The most steps one frame has encoded for this generation, and how
    /// many frames the lead fence held below the per-frame ceiling: whether a
    /// schedule met the encoder's bounds at all.
    pub fn encoding_bounds(&self) -> (u64, u64) {
        (
            self.most_encoded.load(Ordering::Relaxed),
            self.fenced_frames.load(Ordering::Relaxed),
        )
    }

    /// The events the render world encoded for this generation, oldest first.
    pub(crate) fn encoded_events(&self) -> Vec<EncodedEvent> {
        self.encoded_events
            .lock()
            .map(|events| events.iter().copied().collect())
            .unwrap_or_default()
    }

    fn note_event(&self, event: EncodedEvent) {
        if let Ok(mut events) = self.encoded_events.lock() {
            if events.len() == ENCODED_EVENTS_KEPT {
                events.pop_front();
            }
            events.push_back(event);
        }
    }

    fn note_encoded(&self, encoded: EncodedSteps) {
        self.most_encoded
            .fetch_max(encoded.steps, Ordering::Relaxed);
        if encoded.fenced {
            self.fenced_frames.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// What a frame encodes of the steps asked for, and whether the lead fence
/// held it below what the per-frame ceiling allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedSteps {
    pub(crate) steps: u64,
    pub(crate) fenced: bool,
}

/// The steps a frame encodes: those asked for and not yet encoded, at most
/// `MAX_STEPS_PER_FRAME`, and unless stepping is unfenced no more than keeps
/// `MAX_ENCODED_STEP_LEAD` encoded past what the queue has retired.
pub(crate) fn steps_to_encode(
    desired: u64,
    encoded: u64,
    retired: u64,
    unfenced: bool,
) -> EncodedSteps {
    let asked = desired.saturating_sub(encoded).min(MAX_STEPS_PER_FRAME);
    if unfenced {
        return EncodedSteps {
            steps: asked,
            fenced: false,
        };
    }
    let room = MAX_ENCODED_STEP_LEAD.saturating_sub(encoded.saturating_sub(retired));
    EncodedSteps {
        steps: asked.min(room),
        fenced: room < asked,
    }
}

#[derive(Clone)]
pub(crate) struct CanonicalGpuBufferHandles {
    pub(crate) control: Handle<ShaderBuffer>,
    pub(crate) status: Handle<ShaderBuffer>,
    pub(crate) state: Handle<ShaderBuffer>,
    pub(crate) nodes: Handle<ShaderBuffer>,
    pub(crate) samples: Handle<ShaderBuffer>,
    pub(crate) tables: Handle<ShaderBuffer>,
    pub(crate) scratch: Handle<ShaderBuffer>,
    pub(crate) boundary: Handle<ShaderBuffer>,
    /// What the continuous readbacks map, copied out of the state each frame
    /// (`copy_canonical_live`): the primary words and then the metadata word,
    /// and with an integrated field its words and the metadata word again.
    live: Handle<ShaderBuffer>,
    pub(crate) node_count: u32,
    pub(crate) sample_count: u32,
    gap_count: u32,
    state_count: u32,
    scratch_count: u32,
    accounting_item_count: u32,
    trace_count: u32,
    trace_sweeps: u32,
    trace_direct: bool,
    grid_filter_admitted: bool,
    field_laws: bool,
    /// The device reads the painted field (`paint_node_fields`) into the
    /// node field words at `field_word_offset`, which the live copy carries.
    painted_field: bool,
    field_word_offset: u32,
    force_cache: bool,
    sample_secants: bool,
    integrated_count: u32,
    nonlinear_trace: bool,
    fourth_order: bool,
    fourth_order_kick_form: bool,
    trapezoid_walls: bool,
    prescribed_trace: bool,
    short_wave: bool,
    drive_count: u32,
    material_runtime_count: u32,
    /// The time-driven path, read from the bit the shader's
    /// `temporal_enabled` reads: the encoder took it from the runtime records'
    /// count, which agreed only because one builder sets both.
    temporal: bool,
    source_count: u32,
    /// The steps an epoch holds, after which the encoder rebases.
    epoch_steps: u32,
    dispatches_per_step: u64,
    needs_loss_stages: bool,
    needs_accounting: bool,
    event_kind: u32,
    event_serial: u32,
    event_dispatches: u64,
    /// The step the generation was packed for, which host tests and the
    /// `interleaved` fixture compare with the step the host believes is
    /// running.
    time_step: f64,
}

impl CanonicalGpuBufferHandles {
    fn all(&self) -> [&Handle<ShaderBuffer>; CANONICAL_GPU_STORAGE_BINDINGS] {
        [
            &self.control,
            &self.status,
            &self.state,
            &self.nodes,
            &self.samples,
            &self.tables,
            &self.scratch,
            &self.boundary,
        ]
    }

    /// Every buffer the generation owns: its bindings and the live copy.
    fn owned(&self) -> impl Iterator<Item = &Handle<ShaderBuffer>> {
        self.all().into_iter().chain([&self.live])
    }
}

#[derive(Default)]
struct CanonicalGpuHandoffReceipt {
    primary: Vec<GpuCanonicalStateWord>,
    /// Gate O: the target's integrated-field words, empty without `r`.
    integrated: Vec<GpuCanonicalStateWord>,
    /// The field the device read from the committed state, each node's word
    /// as `paint_node_fields` leaves it, on a target that paints; empty on
    /// one that does not.
    painted: Vec<GpuCanonicalStateWord>,
    accepted_slot: u32,
}

#[derive(Default)]
struct CanonicalGpuHandoffStats {
    submitted: AtomicU32,
    completed: AtomicU32,
    failure: AtomicU32,
    snapshot_step: AtomicU32,
    snapshot_local_step: AtomicU32,
    receipt: Mutex<Option<CanonicalGpuHandoffReceipt>>,
}

#[derive(Clone)]
struct CanonicalGpuHandoffHandles {
    target: CanonicalGpuBufferHandles,
    transfer: Handle<ShaderBuffer>,
    manifest: CanonicalGpuLayoutManifest,
    transfer_manifest: CanonicalGpuTransferManifest,
    stats: Arc<CanonicalGpuHandoffStats>,
    receipt_entity: Entity,
}

#[derive(Clone)]
struct CanonicalGpuLiveEventHandles {
    upload: Handle<ShaderBuffer>,
    kind: u32,
    serial: u32,
    dispatches: u64,
    upload_words: u32,
}

/// Why the request would not take a live event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiveEventRefusal {
    /// Another transaction is pending; the same event may be taken once it
    /// settles.
    Busy,
    /// The running generation cannot take it, for the reason given.
    Refused(String),
}

impl LiveEventRefusal {
    pub fn busy(&self) -> bool {
        *self == Self::Busy
    }
}

impl From<&str> for LiveEventRefusal {
    fn from(reason: &str) -> Self {
        Self::Refused(reason.into())
    }
}

impl std::fmt::Display for LiveEventRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Busy => formatter.write_str("another canonical transaction is pending"),
            Self::Refused(reason) => formatter.write_str(reason),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CanonicalGpuHandoffOutcome {
    #[default]
    None,
    Pending,
    Accepted,
    Rejected(u32),
}

#[derive(Resource, Clone, ExtractResource)]
pub struct CanonicalGpuRequest {
    generation: u64,
    revision: u64,
    desired_steps: u64,
    buffers: Option<CanonicalGpuBufferHandles>,
    manifest: Option<CanonicalGpuLayoutManifest>,
    stats: Arc<CanonicalGpuStats>,
    readback_entities: Vec<Entity>,
    status_readback_entity: Option<Entity>,
    /// The full-state snapshot asked of the device and not yet received.
    snapshot: Option<CanonicalSnapshotRequest>,
    snapshot_serial: u64,
    continuous_full_state_readback: bool,
    /// Gate O: whether the integrated field is read back every frame, for a
    /// view that paints it, and the readback that does it.
    integrated_display: bool,
    integrated_readback_entity: Option<Entity>,
    unfenced_stepping: bool,
    /// Counts cleared failures, so the render world knows to rewind what it
    /// has encoded to the accepted clock rather than carry it across.
    cleared_failures: u32,
    /// The generation a handoff admitted, the snapshot step it starts from,
    /// and the recorders' strides as the source had them.
    handed_over: Option<HandedOver>,
    grid_scale_filter: bool,
    handoff: Option<CanonicalGpuHandoffHandles>,
    handoff_outcome: CanonicalGpuHandoffOutcome,
    live_event: Option<CanonicalGpuLiveEventHandles>,
    /// What the main world's pacing decided this frame, for the drawn
    /// pacing trace.
    pacing_note: PacingNote,
    /// The GPU's times for recent frames, taken in by the render world. Kept
    /// across generations: what it measures is the frame, not the solver.
    gpu_frames: GpuFrameReadings,
    /// The device's buffer limits, copied in once it exists; none where no
    /// device is, as in host tests, which admits every plan.
    limits: Option<CanonicalGpuLimits>,
}

impl Default for CanonicalGpuRequest {
    fn default() -> Self {
        Self {
            generation: 0,
            revision: 0,
            desired_steps: 0,
            buffers: None,
            manifest: None,
            stats: Arc::new(CanonicalGpuStats::default()),
            readback_entities: Vec::new(),
            status_readback_entity: None,
            snapshot: None,
            snapshot_serial: 0,
            continuous_full_state_readback: false,
            integrated_display: false,
            integrated_readback_entity: None,
            unfenced_stepping: false,
            cleared_failures: 0,
            grid_scale_filter: false,
            handoff: None,
            handoff_outcome: CanonicalGpuHandoffOutcome::None,
            handed_over: None,
            live_event: None,
            pacing_note: PacingNote::default(),
            gpu_frames: GpuFrameReadings::default(),
            limits: None,
        }
    }
}

fn spawn_canonical_state_readback(
    commands: &mut Commands,
    handles: &CanonicalGpuBufferHandles,
    generation: u64,
    full: bool,
) -> Entity {
    let readback = if full {
        PacedReadback::buffer(handles.state.clone())
    } else {
        PacedReadback::buffer_range(
            handles.live.clone(),
            0,
            u64::from(
                handles.node_count + 1 + painted_words(handles.node_count, handles.painted_field),
            ) * size_of::<GpuCanonicalStateWord>() as u64,
        )
    };
    commands
        .spawn((readback, canonical_state_tag(handles, generation, full)))
        .id()
}

/// What a state readback holds: the whole state, or the primary nodes and the
/// metadata word from the live buffer.
fn canonical_state_tag(
    handles: &CanonicalGpuBufferHandles,
    generation: u64,
    full: bool,
) -> CanonicalStateReadback {
    CanonicalStateReadback {
        generation,
        node_count: handles.node_count,
        sample_count: handles.sample_count,
        material_runtime_count: handles.material_runtime_count,
        integrated_count: handles.integrated_count,
        state_count: if full {
            handles.state_count
                + 1
                + handles.material_runtime_count * TEMPORAL_RUNTIME_WORDS_PER_SLOT as u32
        } else {
            handles.node_count + 1 + painted_words(handles.node_count, handles.painted_field)
        },
        painted_count: if full {
            0
        } else {
            painted_words(handles.node_count, handles.painted_field)
        },
        full,
    }
}

struct AddedCanonicalBuffers {
    handles: CanonicalGpuBufferHandles,
    manifest: CanonicalGpuLayoutManifest,
    initial_step: u64,
    local_step: u32,
}

/// The live buffer's words: the primary nodes and a metadata word, then the
/// integrated field and a metadata word when there is one.
fn live_word_count(node_count: u32, integrated_count: u32, painted_field: bool) -> u32 {
    let integrated = if integrated_count == 0 {
        0
    } else {
        integrated_count + 1
    };
    node_count + 1 + painted_words(node_count, painted_field) + integrated
}

/// The painted field's words in a live copy, after the metadata word: each
/// node's field word as `paint_node_fields` leaves it, the field in `y` and
/// the tag of the state it was read from in `w`.
fn painted_words(node_count: u32, painted_field: bool) -> u32 {
    if painted_field { node_count } else { 0 }
}

/// The tag `paint_node_fields` writes beside a field read from the accepted
/// lane `slot` at the step whose low 32 bits are `step`.
fn paint_tag(slot: u32, step: u32) -> f32 {
    (1 + slot + 2 * (step & 0x3f_ffff)) as f32
}

/// A plan made ready to add, its words serialized into the bytes the device
/// takes. Serializing is most of what adding a generation costs the thread
/// that does it, 27 to 50 ms for the 130 to 175 MiB of a generation at 87k
/// nodes on the M1 Max, so the app does it where it packed the plan, off the
/// main thread wherever it has another (C8.5). The control and the status
/// are serialized as they are added: a handoff and a fixture's fault still
/// change them.
pub struct CanonicalGpuUpload {
    /// The plan's description. Its large words are in `buffers`, and its own
    /// are empty.
    plan: CanonicalGpuPlan,
    buffers: SerializedCanonicalBuffers,
    buffer_bytes: [(&'static str, usize); 9],
    widest_dispatch: usize,
    scratch_count: u32,
}

struct SerializedCanonicalBuffers {
    state: ShaderBuffer,
    nodes: ShaderBuffer,
    samples: ShaderBuffer,
    tables: ShaderBuffer,
    scratch: ShaderBuffer,
    boundary: ShaderBuffer,
    live: ShaderBuffer,
}

impl From<CanonicalGpuPlan> for CanonicalGpuUpload {
    fn from(plan: CanonicalGpuPlan) -> Self {
        finish(Self::serialized(plan, &Pace::default()))
    }
}

/// `shader_buffer!` of `values`, serialized [`SERIALIZED_SLICE`] words at a
/// time with a stop after each. The bytes are the same: a storage buffer's
/// runtime-sized array holds its words back to back, so the slices' bytes, end
/// to end, are the whole array's.
async fn paced_shader_buffer<T>(values: Vec<T>, pace: &Pace) -> ShaderBuffer
where
    T: ShaderType + ShaderSize + WriteInto,
{
    if values.len() <= SERIALIZED_SLICE {
        return shader_buffer!(values);
    }
    let mut bytes = Vec::with_capacity(values.size().get() as usize);
    for slice in values.chunks(SERIALIZED_SLICE) {
        let mut wrapper =
            encase::StorageBuffer::new(Vec::with_capacity(slice.size().get() as usize));
        wrapper.write(slice).unwrap();
        bytes.extend_from_slice(&wrapper.into_inner());
        pace.tick(slice.size().get() as usize / 16).await;
    }
    ShaderBuffer {
        data: Some(bytes),
        asset_usage: RenderAssetUsages::RENDER_WORLD,
        ..Default::default()
    }
}

/// The words [`paced_shader_buffer`] serializes, and [`grow_scratch`] adds,
/// between stops.
const SERIALIZED_SLICE: usize = 1 << 14;

/// Grows `scratch` to `len` words of zeros, [`SERIALIZED_SLICE`] words at a
/// time with a stop after each: a generation's scratch is 17 MiB or more at
/// 87,000 nodes.
async fn grow_scratch(scratch: &mut Vec<GpuCanonicalScratchWord>, len: usize, pace: &Pace) {
    // Moved by `reserve_exact`, the words already there are copied in one go,
    // 5 to 8 ms at 87,000 nodes; moved here, a slice at a time.
    if scratch.capacity() < len {
        let mut grown = Vec::with_capacity(len);
        for words in scratch.chunks(SERIALIZED_SLICE) {
            grown.extend_from_slice(words);
            pace.tick(words.len()).await;
        }
        *scratch = grown;
    }
    while scratch.len() < len {
        let words = (len - scratch.len()).min(SERIALIZED_SLICE);
        scratch.extend(std::iter::repeat_n(
            GpuCanonicalScratchWord::default(),
            words,
        ));
        pace.tick(words).await;
    }
}

impl CanonicalGpuUpload {
    /// The plan serialized as `From` serializes it, stopping between units of
    /// its work: 16 to 66 ms of a generation at 87,000 nodes on the M1 Max.
    pub(crate) async fn serialized(mut plan: CanonicalGpuPlan, pace: &Pace) -> Self {
        let buffer_bytes = plan.buffer_bytes();
        let widest_dispatch = plan.widest_dispatch();
        let scratch_count = plan.scratch.len() as u32;
        let live_words = live_word_count(
            plan.control.counts_a.x,
            plan.integrated_count as u32,
            plan.painted_field,
        );
        let buffers = SerializedCanonicalBuffers {
            state: paced_shader_buffer(std::mem::take(&mut plan.state), pace).await,
            nodes: paced_shader_buffer(std::mem::take(&mut plan.nodes), pace).await,
            samples: paced_shader_buffer(std::mem::take(&mut plan.samples), pace).await,
            tables: paced_shader_buffer(std::mem::take(&mut plan.tables), pace).await,
            scratch: paced_shader_buffer(std::mem::take(&mut plan.scratch), pace).await,
            boundary: paced_shader_buffer(std::mem::take(&mut plan.boundary), pace).await,
            live: paced_shader_buffer(
                vec![GpuCanonicalStateWord::default(); live_words as usize],
                pace,
            )
            .await,
        };
        Self {
            plan,
            buffers,
            buffer_bytes,
            widest_dispatch,
            scratch_count,
        }
    }
}

impl CanonicalGpuUpload {
    /// A digest of every byte this upload adds: its buffers, its control and
    /// status serialized, and what describes them.
    #[cfg(test)]
    pub(crate) fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let b = &self.buffers;
        for buffer in [
            &b.state,
            &b.nodes,
            &b.samples,
            &b.tables,
            &b.scratch,
            &b.boundary,
            &b.live,
        ] {
            buffer.data.hash(&mut hasher);
        }
        shader_buffer!(self.plan.control).data.hash(&mut hasher);
        shader_buffer!(self.plan.status).data.hash(&mut hasher);
        format!("{:?}", self.plan.manifest).hash(&mut hasher);
        format!("{:?}", self.buffer_bytes).hash(&mut hasher);
        (
            self.widest_dispatch,
            self.scratch_count,
            self.plan.temporal_runtime_materials.len(),
        )
            .hash(&mut hasher);
        hasher.finish()
    }

    pub fn clock_origin_seconds(&self) -> f64 {
        self.plan.clock_origin_seconds()
    }

    pub fn stage_failure_injection(
        &mut self,
        reason: u32,
        state_word: u32,
    ) -> Result<(), CanonicalGpuBuildError> {
        self.plan.stage_failure_injection(reason, state_word)
    }
}

/// A handoff's transfer made ready to add, its words serialized where a
/// [`CanonicalGpuUpload`]'s are.
pub struct CanonicalGpuTransferUpload {
    /// The transfer's description. Its words are in `words`, and its own are
    /// empty.
    plan: CanonicalGpuTransferPlan,
    words: ShaderBuffer,
    bytes: usize,
}

impl From<CanonicalGpuTransferPlan> for CanonicalGpuTransferUpload {
    fn from(plan: CanonicalGpuTransferPlan) -> Self {
        finish(Self::serialized(plan, &Pace::default()))
    }
}

impl CanonicalGpuTransferUpload {
    /// The transfer serialized as `From` serializes it, stopping between
    /// units of its work.
    pub(crate) async fn serialized(mut plan: CanonicalGpuTransferPlan, pace: &Pace) -> Self {
        let bytes = plan.words.len() * size_of::<GpuCanonicalTransferWord>();
        let words = paced_shader_buffer(std::mem::take(&mut plan.words), pace).await;
        Self { plan, words, bytes }
    }
}

impl CanonicalGpuTransferUpload {
    /// A digest of every byte this transfer adds, and what describes them.
    #[cfg(test)]
    pub(crate) fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.words.data.hash(&mut hasher);
        format!("{:?}", self.plan.manifest).hash(&mut hasher);
        (
            self.bytes,
            self.plan.material_runtime_counts(),
            self.plan.integrated_counts(),
        )
            .hash(&mut hasher);
        hasher.finish()
    }

    /// See [`CanonicalGpuTransferPlan::material_runtime_counts`].
    pub fn material_runtime_counts(&self) -> (usize, usize) {
        self.plan.material_runtime_counts()
    }
}

fn add_canonical_buffers(
    assets: &mut Assets<ShaderBuffer>,
    upload: CanonicalGpuUpload,
) -> AddedCanonicalBuffers {
    let CanonicalGpuUpload {
        plan,
        buffers,
        scratch_count,
        ..
    } = upload;
    let initial_step = plan.control.clock_u32.w as u64;
    let local_step = plan.control.clock_u32.z;
    let node_count = plan.control.counts_a.x;
    let sample_count = plan.control.counts_a.y;
    let gap_count = plan.control.counts_b.x;
    let state_count = plan.control.counts_a.w;
    let trace_count = plan.control.counts_b.y;
    let trace_sweeps = plan.trace_sweeps as u32;
    let drive_count = plan.control.counts_c.z;
    let material_runtime_count = plan
        .manifest
        .temporal
        .map_or(0, |temporal| temporal.runtime_record_count as u32);
    let source_count = plan.control.counts_c.y;
    let epoch_steps = epoch_steps(f64::from(plan.control.clock_f32.x));
    let accounting_item_count = node_count + sample_count + plan.control.counts_b.z;
    // The shader's `node_field_offset`: past the work words, both accounting
    // banks and a nonlinear trace word a trace.
    let field_word_offset = state_count
        + 3 * plan.control.counts_b.z
        + trace_count
        + 2 * accounting_item_count
        + trace_count;
    let dispatches_per_step = plan.manifest.dispatches_per_step as u64;
    let handles = CanonicalGpuBufferHandles {
        control: add_shader_buffer!(assets, plan.control),
        status: add_shader_buffer!(assets, plan.status),
        state: assets.add(buffers.state),
        nodes: assets.add(buffers.nodes),
        samples: assets.add(buffers.samples),
        tables: assets.add(buffers.tables),
        scratch: assets.add(buffers.scratch),
        boundary: assets.add(buffers.boundary),
        live: assets.add(buffers.live),
        node_count,
        sample_count,
        gap_count,
        state_count,
        scratch_count,
        accounting_item_count,
        trace_count,
        trace_sweeps,
        trace_direct: plan.trace_direct,
        grid_filter_admitted: plan.grid_filter_admitted,
        field_laws: plan.field_laws,
        painted_field: plan.painted_field,
        field_word_offset,
        force_cache: plan.control.boundary_offsets.w & FORCE_CACHE_FLAG != 0,
        sample_secants: plan.manifest.temporal.is_some(),
        integrated_count: plan.integrated_count as u32,
        nonlinear_trace: plan.control.boundary_offsets.w & NONLINEAR_TRACE_FLAG != 0,
        fourth_order: plan.control.boundary_offsets.w & FOURTH_ORDER_FLAG != 0,
        fourth_order_kick_form: plan.control.boundary_offsets.w & KICK_FORM_FLAG != 0,
        trapezoid_walls: plan.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG != 0,
        prescribed_trace: plan.control.boundary_offsets.w & PRESCRIBED_TRACE_FLAG != 0,
        short_wave: plan.short_wave,
        drive_count,
        material_runtime_count,
        temporal: plan.control.runtime_slots.w & TEMPORAL_ENABLED != 0,
        source_count,
        epoch_steps,
        dispatches_per_step,
        needs_loss_stages: plan.needs_loss_stages,
        needs_accounting: plan.needs_accounting,
        event_kind: plan.event_kind,
        event_serial: plan.control.event.y,
        event_dispatches: plan.manifest.event_dispatches as u64,
        time_step: plan.time_step,
    };
    AddedCanonicalBuffers {
        handles,
        manifest: plan.manifest,
        initial_step,
        local_step,
    }
}

impl CanonicalGpuRequest {
    pub(crate) fn buffer_handles(&self) -> Option<&CanonicalGpuBufferHandles> {
        self.buffers.as_ref()
    }

    pub fn limits(&self) -> Option<CanonicalGpuLimits> {
        self.limits
    }

    pub fn set_limits(&mut self, limits: Option<CanonicalGpuLimits>) {
        self.limits = limits;
    }

    /// Refuses a plan, or a handoff's transfer, with a buffer the device
    /// cannot bind, before [`Self::install`] or [`Self::begin_handoff`] makes
    /// any: the running generation stays, and the refusal is the caller's to
    /// report.
    pub fn admit(
        &self,
        upload: &CanonicalGpuUpload,
        transfer: Option<&CanonicalGpuTransferUpload>,
    ) -> Result<(), String> {
        let Some(limits) = self.limits else {
            return Ok(());
        };
        for (name, bytes) in upload.buffer_bytes {
            limits.admit(&format!("generation's {name}"), bytes)?;
        }
        // The wall's passes take one workgroup a trace node or mode.
        limits.admit_dispatch("generation's wall passes", upload.plan.trace_count, 1)?;
        limits.admit_dispatch(
            "generation's widest pass",
            upload.widest_dispatch,
            CANONICAL_GPU_WORKGROUP_SIZE,
        )?;
        if let Some(transfer) = transfer {
            limits.admit("generation's handoff transfer", transfer.bytes)?;
        }
        Ok(())
    }

    pub fn install(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        upload: impl Into<CanonicalGpuUpload>,
    ) {
        self.clear(assets, commands);
        let generation = self.generation.wrapping_add(1).max(1);
        self.stats = Arc::new(CanonicalGpuStats::default());
        let added = add_canonical_buffers(assets, upload.into());
        let handles = added.handles;
        let state_entity = spawn_canonical_state_readback(
            commands,
            &handles,
            generation,
            self.continuous_full_state_readback,
        );
        let control_entity = commands
            .spawn((
                PacedReadback::buffer(handles.control.clone()),
                CanonicalControlReadback {
                    generation,
                    stats: self.stats.clone(),
                },
            ))
            .id();
        let status_entity = commands
            .spawn((
                PacedReadback::buffer(handles.status.clone()),
                CanonicalStatusReadback {
                    stats: self.stats.clone(),
                },
            ))
            .id();
        self.generation = generation;
        self.revision = self.revision.wrapping_add(1).max(1);
        let initial_step = added.initial_step;
        self.desired_steps = initial_step;
        self.stats
            .completed_steps
            .store(initial_step, Ordering::Relaxed);
        self.stats
            .local_step
            .store(added.local_step, Ordering::Relaxed);
        self.manifest = Some(added.manifest);
        self.buffers = Some(handles);
        self.readback_entities = vec![state_entity, control_entity, status_entity];
        self.status_readback_entity = Some(status_entity);
        self.snapshot = None;
        self.integrated_readback_entity = None;
        self.spawn_integrated_readback(commands);
        self.handoff_outcome = CanonicalGpuHandoffOutcome::None;
    }

    pub fn clear(&mut self, assets: &mut Assets<ShaderBuffer>, commands: &mut Commands) {
        self.withdraw_handoff(assets, commands);
        if let Some(event) = self.live_event.take() {
            assets.remove(event.upload.id());
        }
        if let Some(handles) = self.buffers.take() {
            for handle in handles.owned() {
                assets.remove(handle.id());
            }
        }
        for entity in self.readback_entities.drain(..) {
            commands.entity(entity).despawn();
        }
        self.status_readback_entity = None;
        self.snapshot = None;
        self.integrated_readback_entity = None;
        self.manifest = None;
        self.handoff_outcome = CanonicalGpuHandoffOutcome::None;
        // The generation's counters go with it, as `install` replaces them:
        // kept, its failure was read as the next scene's, which started
        // paused with a second notice of a fault it never had, and Run could
        // not clear it until something installed. Fresh ones rather than its
        // own reset, since a late readback of the dropped generation still
        // holds those.
        self.stats = Arc::new(CanonicalGpuStats::default());
        // With the generation gone nothing it was asked for can still run, so
        // nothing is outstanding: a backlog left here kept `caught_up` false
        // for good, and the next generation's upload, which waits on it,
        // never started. `install` sets its own count after this.
        self.desired_steps = self.stats.completed_steps();
    }

    /// Drops a pending handoff on the host's word: its target and transfer
    /// go and its receipt is no longer read, so the running generation stays
    /// the running one. One the device has already admitted is not pending
    /// and is left alone.
    pub fn withdraw_handoff(&mut self, assets: &mut Assets<ShaderBuffer>, commands: &mut Commands) {
        let Some(handoff) = self.handoff.take() else {
            return;
        };
        for handle in handoff.target.owned() {
            assets.remove(handle.id());
        }
        assets.remove(handoff.transfer.id());
        commands.entity(handoff.receipt_entity).despawn();
        self.handoff_outcome = CanonicalGpuHandoffOutcome::None;
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn request_steps(&mut self, count: u64) {
        self.desired_steps = self.desired_steps.saturating_add(count);
    }

    pub fn requested_steps(&self) -> u64 {
        self.desired_steps
    }

    pub fn set_pacing_note(&mut self, note: PacingNote) {
        self.pacing_note = note;
    }

    /// The GPU's times for recent frames; empty without timestamp queries.
    pub fn gpu_frames(&self) -> &GpuFrameReadings {
        &self.gpu_frames
    }

    pub fn live_event_pending(&self) -> bool {
        self.live_event.is_some()
    }

    /// The live event in flight, its serial and its kind's name, for a
    /// fixture that waits on it to say which.
    pub(crate) fn live_event_in_flight(&self) -> Option<(u32, &'static str)> {
        self.live_event
            .as_ref()
            .map(|event| (event.serial, event_kind_name(event.kind)))
    }

    /// Enables the resident paired Q,b grid filter. Unlike authored live
    /// events, this deterministic maintenance operation is encoded directly at
    /// the fixed solver-step cadence and never changes buffer ownership or
    /// waits for a host acknowledgement.
    pub fn set_grid_scale_filter(&mut self, enabled: bool) {
        self.grid_scale_filter = enabled;
    }

    pub fn grid_scale_filter(&self) -> bool {
        self.grid_scale_filter
    }

    /// Whether the filter is asked for but the installed generation does not
    /// admit it, so it is not run. Every generation the stepper can compose
    /// admits it today, so this is a guard, not a gap.
    pub fn grid_scale_filter_refused(&self) -> bool {
        self.grid_scale_filter
            && self
                .buffers
                .as_ref()
                .is_some_and(|handles| !handles.grid_filter_admitted)
    }

    /// The snapshot step the running generation was handed over at, if a
    /// handoff admitted it.
    pub fn handed_over_at(&self) -> Option<u64> {
        self.handed_over
            .as_ref()
            .filter(|handed_over| handed_over.generation == self.generation)
            .map(|handed_over| handed_over.snapshot_step)
    }

    pub fn caught_up(&self) -> bool {
        self.stats.completed_steps() >= self.desired_steps || self.stats.failure() != 0
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn ready(&self) -> bool {
        self.buffers.is_some() && self.stats.status() == "ready" && self.stats.failure() == 0
    }

    pub fn failed(&self) -> bool {
        self.stats.failure() != 0
    }

    pub fn manifest(&self) -> Option<&CanonicalGpuLayoutManifest> {
        self.manifest.as_ref()
    }

    /// Validation harnesses need every physical lane on every readback. The
    /// interactive app leaves this disabled and continuously reads only the
    /// primary nodes and their metadata word, requesting full snapshots at
    /// diagnostic cadence.
    pub fn set_continuous_full_state_readback(
        &mut self,
        enabled: bool,
    ) -> Result<(), &'static str> {
        if self.buffers.is_some() || self.handoff.is_some() {
            return Err("state readback mode must be selected before GPU installation");
        }
        self.continuous_full_state_readback = enabled;
        Ok(())
    }

    /// Timing harnesses measure what a step costs the device. The encoded-lead
    /// fence counts against a completion the CPU only learns of through a
    /// readback, so under it a harness measures that round trip instead - 64
    /// steps per one or two frames, whatever the steps cost. Lifting it leaves
    /// the per-frame ceiling as the only bound on a batch. The interactive app
    /// keeps the fence, which is what stops it queueing unbounded work.
    pub fn set_unfenced_stepping(&mut self, enabled: bool) {
        self.unfenced_stepping = enabled;
    }

    /// The per-step branches the encoder and its shaders take for the
    /// installed generation, by name: what the batching fixture's scenes must
    /// cover between them.
    pub(crate) fn step_branches(&self) -> Vec<&'static str> {
        let Some(handles) = &self.buffers else {
            return Vec::new();
        };
        let walls = handles.trace_count > 0;
        let trapezoid = walls && handles.trapezoid_walls;
        [
            ("losses", handles.needs_loss_stages),
            ("accounting", handles.needs_accounting),
            ("material runtime", handles.material_runtime_count > 0),
            ("integrated field", handles.integrated_count > 0),
            ("sample secants", handles.sample_secants),
            ("field laws", handles.field_laws),
            ("short-wave split", handles.short_wave),
            ("half-kick walls", walls && !trapezoid),
            ("trapezoid walls", trapezoid),
            ("direct wall solve", walls && handles.trace_direct),
            (
                "swept wall solve",
                walls && !handles.trace_direct && handles.trace_sweeps > 0,
            ),
            ("nonlinear walls", walls && handles.nonlinear_trace),
            ("prescribed walls", walls && handles.prescribed_trace),
            (
                "fourth-order drift",
                handles.fourth_order && !handles.fourth_order_kick_form,
            ),
            ("fourth-order kick", handles.fourth_order_kick_form),
            (
                "grid filter",
                self.grid_scale_filter && handles.grid_filter_admitted,
            ),
        ]
        .into_iter()
        .filter_map(|(name, taken)| taken.then_some(name))
        .collect()
    }

    /// Gate O: reads the integrated field back every frame while `enabled`,
    /// for a view that paints `r`, instead of waiting for full snapshots. It
    /// reads only `r`'s tail of the state, so it costs a node-sized copy, and
    /// a generation without `r` reads nothing.
    pub fn set_integrated_display(&mut self, commands: &mut Commands, enabled: bool) {
        if enabled == self.integrated_display {
            return;
        }
        self.integrated_display = enabled;
        if enabled {
            self.spawn_integrated_readback(commands);
        } else if let Some(entity) = self.integrated_readback_entity.take() {
            commands.entity(entity).despawn();
            self.readback_entities
                .retain(|candidate| *candidate != entity);
        }
    }

    fn spawn_integrated_readback(&mut self, commands: &mut Commands) {
        if !self.integrated_display || self.integrated_readback_entity.is_some() {
            return;
        }
        let Some(handles) = self.buffers.as_ref() else {
            return;
        };
        if handles.integrated_count == 0 {
            return;
        }
        let word = size_of::<GpuCanonicalStateWord>() as u64;
        let entity = commands
            .spawn((
                PacedReadback::buffer_range(
                    handles.live.clone(),
                    u64::from(
                        handles.node_count
                            + 1
                            + painted_words(handles.node_count, handles.painted_field),
                    ) * word,
                    u64::from(handles.integrated_count + 1) * word,
                ),
                CanonicalIntegratedReadback {
                    generation: self.generation,
                    integrated_count: handles.integrated_count,
                },
            ))
            .id();
        self.integrated_readback_entity = Some(entity);
        self.readback_entities.push(entity);
    }

    /// Queues one full physical-state snapshot without changing the continuous
    /// primary-only display stream. Returns whether a new request was queued.
    pub fn request_full_state_readback(&mut self) -> bool {
        if self.continuous_full_state_readback || self.snapshot.is_some() {
            return false;
        }
        let Some(handles) = self.buffers.as_ref() else {
            return false;
        };
        self.snapshot_serial = self.snapshot_serial.wrapping_add(1);
        self.snapshot = Some(CanonicalSnapshotRequest {
            serial: self.snapshot_serial,
            tag: canonical_state_tag(handles, self.generation, true),
            result: Arc::default(),
        });
        true
    }

    pub fn stats(&self) -> &Arc<CanonicalGpuStats> {
        &self.stats
    }

    pub fn handoff_outcome(&self) -> CanonicalGpuHandoffOutcome {
        self.handoff_outcome
    }

    pub fn handoff_manifest(&self) -> Option<&CanonicalGpuTransferManifest> {
        self.handoff
            .as_ref()
            .map(|handoff| &handoff.transfer_manifest)
    }

    /// Whether the render graph has encoded the transfer from the accepted
    /// generation. The source remains safe to advance for display continuity
    /// afterwards too; those later absolute-step requests become target
    /// catch-up work if admission succeeds.
    pub fn handoff_submitted(&self) -> bool {
        self.handoff
            .as_ref()
            .is_some_and(|handoff| handoff.stats.submitted.load(Ordering::Acquire) != 0)
    }

    /// The step the running generation was packed for.
    pub fn running_time_step(&self) -> Option<f64> {
        self.buffers.as_ref().map(|handles| handles.time_step)
    }

    /// Nodes of the running generation; none with no generation installed.
    pub fn running_node_count(&self) -> Option<usize> {
        self.buffers
            .as_ref()
            .map(|handles| handles.node_count as usize)
    }

    /// Answers the live event in flight as the device would, refused with
    /// `failure` or taken with 0, and frees its slot as the render world
    /// does, for host tests that have neither.
    #[cfg(test)]
    pub fn answer_live_event(&mut self, failure: u32) {
        let event = self.live_event.take().expect("a live event in flight");
        self.stats
            .processed_event
            .store(event.serial, Ordering::Relaxed);
        self.stats.event_rejection.store(failure, Ordering::Relaxed);
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn queue_live_event(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        mut event: CanonicalGpuLiveEvent,
    ) -> Result<(), LiveEventRefusal> {
        if self.buffers.is_none() {
            return Err("canonical GPU is not installed".into());
        }
        if self.handoff.is_some() || self.live_event.is_some() {
            return Err(LiveEventRefusal::Busy);
        }
        if self.stats.failure() != 0 || event.serial <= self.stats.processed_event() {
            return Err("live canonical event serial is stale or the solver has failed".into());
        }
        let handles = self.buffers.as_ref().expect("checked installed buffers");
        if event.kind == EVENT_GRID_FILTER && !handles.grid_filter_admitted {
            return Err("the grid filter is not validated for this time-driven scene".into());
        }
        // A pulse is a field increment scaled by the nodal mass, and a law
        // patch revalidates only positive factors: neither is the nonlinear
        // map's, so a field-dependent generation takes a new generation for
        // either instead.
        if handles.field_laws
            && matches!(
                event.kind,
                EVENT_PRIMARY_PULSE
                    | EVENT_MAINTENANCE
                    | EVENT_TEMPORAL_LAW_PATCH
                    | EVENT_FLUX_MAINTENANCE
            )
        {
            return Err(
                "this event is not derived for a field-dependent medium on the device".into(),
            );
        }
        // A law patch rewrites coefficient records, not restoring ones, so an
        // oscillator generation takes a new generation for it.
        if handles.integrated_count != 0
            && matches!(
                event.kind,
                EVENT_TEMPORAL_LAW_PATCH | EVENT_LINEAR_LAW_PATCH
            )
        {
            return Err("a law patch on an oscillator medium takes a new generation".into());
        }
        // A driven generation's flux moves with its runtime, and an
        // oscillator's carries the integrated field's invariant: neither
        // holds a stationary part that stays put to be taken away.
        if event.kind == EVENT_FLUX_MAINTENANCE
            && (handles.integrated_count != 0
                || self
                    .manifest
                    .as_ref()
                    .is_some_and(|manifest| manifest.temporal.is_some()))
        {
            return Err("a flux maintenance is for a fixed generation".into());
        }
        let payload_valid = match event.kind {
            EVENT_PRIMARY_PULSE | EVENT_MAINTENANCE => {
                event.upload.len() == handles.node_count as usize + 1
            }
            EVENT_FLUX_MAINTENANCE => event.upload.len() == handles.sample_count as usize + 1,
            EVENT_GRID_FILTER => event.upload.len() == 1,
            EVENT_LINEAR_LAW_PATCH => {
                event.upload.len()
                    == handles.node_count as usize + handles.sample_count as usize + 1
            }
            EVENT_SOURCE_PATCH => {
                event.upload.len() == handles.drive_count as usize * DRIVE_WORDS + 1
            }
            EVENT_SOURCE_WEIGHT_PATCH => {
                event.upload.len()
                    == handles.drive_count as usize * DRIVE_WORDS
                        + handles.source_count as usize
                        + 1
                    && event.upload[0].data.w == handles.source_count
            }
            EVENT_TEMPORAL_SWITCH => {
                event.upload.len() == 2
                    && event.upload[0].data.z < handles.material_runtime_count
                    && event.upload[0].data.w <= 1
            }
            EVENT_TEMPORAL_LAW_PATCH => self
                .manifest
                .as_ref()
                .and_then(|manifest| manifest.temporal)
                .is_some_and(|temporal| {
                    event.upload.len()
                        == 2 + TEMPORAL_COEFFICIENT_WORDS
                            * (temporal.primary_record_count + temporal.complementary_record_count)
                            + temporal.runtime_record_count
                            + handles.node_count as usize
                        && event.upload[0].data.z as usize == temporal.primary_record_count
                        && event.upload[0].data.w as usize == temporal.complementary_record_count
                        && event.upload[1].data.x as usize == temporal.runtime_record_count
                        && event.upload[1].data.y as usize == TEMPORAL_COEFFICIENT_WORDS
                }),
            _ => false,
        };
        if !payload_valid {
            return Err("live canonical event does not match the active generation".into());
        }
        // A law patch keeps the generation's force cache as it is. Switched
        // on, the cache held the force of the state it was last refreshed at,
        // and from the next step every node felt the difference (GPU-11 of the
        // 2026-10-20 review).
        if event.kind == EVENT_LINEAR_LAW_PATCH
            && (event.upload[0].data.w & FORCE_CACHE_FLAG != 0) != handles.force_cache
        {
            return Err(
                "a law patch that adds or removes every complementary loss takes a new \
                 generation"
                    .into(),
            );
        }
        // A source edit rewrites the drive table and the nodal weights and
        // nothing else. The weights are normalized by the generation's fixed
        // reference mass, not the moving one, and the carrier is re-anchored
        // on the device's own clock, so a driven medium composes with it
        // unchanged (`canonical_gpu_temporal_live_source`).
        if handles.temporal
            && !matches!(
                event.kind,
                EVENT_PRIMARY_PULSE
                    | EVENT_GRID_FILTER
                    | EVENT_SOURCE_PATCH
                    | EVENT_SOURCE_WEIGHT_PATCH
                    | EVENT_TEMPORAL_SWITCH
                    | EVENT_TEMPORAL_LAW_PATCH
            )
        {
            return Err("this event has not passed its Stage 7 temporal composition gate".into());
        }
        if !handles.temporal
            && matches!(event.kind, EVENT_TEMPORAL_SWITCH | EVENT_TEMPORAL_LAW_PATCH)
        {
            return Err("a temporal material event requires a temporal generation".into());
        }
        if handles.temporal && event.kind == EVENT_GRID_FILTER {
            event.dispatches += 2;
        }
        let upload_words = event
            .upload
            .len()
            .try_into()
            .map_err(|_| "a live canonical event upload exceeds u32 indexing")?;
        // The upload is walked by one pass of its own length, which only the
        // event knows; the plan's admission bounds every other.
        if let Some(limits) = self.limits {
            limits
                .admit_dispatch(
                    "event's upload pass",
                    event.upload.len(),
                    CANONICAL_GPU_WORKGROUP_SIZE,
                )
                .map_err(LiveEventRefusal::Refused)?;
        }
        if event.kind == EVENT_LINEAR_LAW_PATCH {
            let handles = self.buffers.as_mut().expect("checked installed buffers");
            // Conservative host scheduling: extra loss/accounting dispatches
            // are harmless if a later valid patch disables every rate.
            handles.needs_loss_stages = true;
            handles.needs_accounting = true;
        }
        if matches!(event.kind, EVENT_SOURCE_PATCH | EVENT_SOURCE_WEIGHT_PATCH)
            && self.buffers.as_ref().is_some_and(|handles| {
                handles.drive_count as usize != event.upload[0].data.z as usize
            })
        {
            return Err("source patch changes the compiled drive layout".into());
        }
        self.live_event = Some(CanonicalGpuLiveEventHandles {
            upload: add_shader_buffer!(assets, event.upload),
            kind: event.kind,
            serial: event.serial,
            dispatches: event.dispatches,
            upload_words,
        });
        self.revision = self.revision.wrapping_add(1).max(1);
        Ok(())
    }

    /// Begins an all-or-none latest-state GPU generation handoff.
    pub fn begin_handoff(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        upload: impl Into<CanonicalGpuUpload>,
        transfer: impl Into<CanonicalGpuTransferUpload>,
    ) -> Result<(), &'static str> {
        let mut upload = upload.into();
        let CanonicalGpuTransferUpload {
            plan: transfer,
            words: transfer_words,
            ..
        } = transfer.into();
        let target = &upload.plan;
        if self.handoff.is_some() {
            return Err("a canonical GPU handoff is already pending");
        }
        if !self.caught_up() || self.stats.failure() != 0 {
            return Err("canonical GPU handoff requires a healthy complete-step boundary");
        }
        let source = self
            .buffers
            .as_ref()
            .ok_or("canonical GPU is not installed")?;
        if source.event_kind != EVENT_NONE && self.stats.processed_event() < source.event_serial {
            return Err("canonical GPU handoff is waiting for the staged event boundary");
        }
        // The integrated field crosses only on a transfer that was told about
        // it, so neither side can zero or drop it silently.
        if transfer.integrated_counts()
            != (source.integrated_count as usize, target.integrated_count)
        {
            return Err("the handoff does not describe either generation's integrated field");
        }
        if source.node_count as usize != transfer.source_node_count
            || source.sample_count as usize != transfer.source_sample_count
            || source.gap_count as usize != transfer.source_gap_count
            || source.state_count as usize
                != transfer.source_node_count
                    + transfer.source_sample_count
                    + transfer.source_gap_count
                    + transfer.source_outgoing_count
                    + transfer.source_integrated_count
            || source.drive_count as usize != transfer.source_drive_count
            || source.material_runtime_count as usize != transfer.source_material_runtime_count
            || target.node_count != transfer.target_node_count
            || target.sample_count != transfer.target_sample_count
            || target.control.counts_b.x as usize != transfer.target_gap_count
            || target.auxiliary_count
                != transfer.target_gap_count
                    + transfer.target_outgoing_count
                    + transfer.target_integrated_count
            || target.control.counts_c.w as usize != transfer.target_component_count
            || target.control.counts_c.z as usize != transfer.target_drive_count
            || target
                .manifest
                .temporal
                .map_or(0, |manifest| manifest.runtime_record_count)
                != transfer.target_material_runtime_count
            || target.event_kind != EVENT_NONE
        {
            return Err("canonical GPU handoff layouts do not match");
        }
        upload.plan.status.transaction.x = GPU_HANDOFF_PENDING;
        let added = add_canonical_buffers(assets, upload);
        let stats = Arc::new(CanonicalGpuHandoffStats::default());
        let transfer_handle = assets.add(transfer_words);
        let painted_count = painted_words(added.handles.node_count, added.handles.painted_field);
        let receipt_entity = commands
            .spawn((
                // The transfer pipelines may not be ready in the first render
                // frame. Keep polling the transfer-buffer receipt prefix, but
                // allow only one copy to be outstanding at a time.
                PacedReadback::buffer_range(
                    transfer_handle.clone(),
                    0,
                    (added.handles.node_count as u64
                        + 1
                        + added.handles.integrated_count as u64
                        + u64::from(painted_count))
                        * size_of::<GpuCanonicalTransferWord>() as u64,
                ),
                CanonicalHandoffReceiptReadback {
                    stats: stats.clone(),
                    node_count: added.handles.node_count,
                    integrated_count: added.handles.integrated_count,
                    painted_count,
                },
            ))
            .id();
        self.handoff = Some(CanonicalGpuHandoffHandles {
            target: added.handles,
            transfer: transfer_handle,
            manifest: added.manifest,
            transfer_manifest: transfer.manifest,
            stats,
            receipt_entity,
        });
        self.handoff_outcome = CanonicalGpuHandoffOutcome::Pending;
        self.revision = self.revision.wrapping_add(1).max(1);
        Ok(())
    }

    /// Installs a deterministic failure at final validation of the selected
    /// state word. This replaces only the status record and therefore leaves
    /// the accepted lanes and every immutable operator buffer untouched.
    pub fn inject_failure(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        reason: u32,
        state_word: u32,
    ) -> Result<(), &'static str> {
        if !(CANONICAL_FAILURE_LAYOUT..=CANONICAL_FAILURE_NON_FINITE).contains(&reason) {
            return Err("invalid canonical GPU failure code");
        }
        let handles = self
            .buffers
            .as_mut()
            .ok_or("canonical GPU is not installed")?;
        if state_word >= handles.state_count {
            return Err("failure-injection index is outside the state");
        }
        self.replace_status(
            assets,
            commands,
            GpuCanonicalStatus {
                words: UVec4::new(0, 0, reason, state_word),
                transaction: UVec4::ZERO,
            },
        );
        Ok(())
    }

    /// Latches `reason` on the running generation directly, as a failed step
    /// leaves it, with no candidate code: for fixtures that put an event
    /// behind a failure the host has not read yet, where the status readback
    /// and the control readback that answers events can arrive frames apart.
    pub fn inject_latch(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        reason: u32,
    ) -> Result<(), &'static str> {
        if !(CANONICAL_FAILURE_LAYOUT..=CANONICAL_FAILURE_RESTORING_DOMAIN).contains(&reason) {
            return Err("invalid canonical GPU failure code");
        }
        if self.buffers.is_none() {
            return Err("canonical GPU is not installed");
        }
        self.replace_status(
            assets,
            commands,
            GpuCanonicalStatus {
                words: UVec4::new(0, reason, 0, 0),
                transaction: UVec4::ZERO,
            },
        );
        Ok(())
    }

    /// Clears a latched runtime failure after the caller has installed a valid
    /// correction. Failed already-encoded requests are dropped; a subsequent
    /// explicit request resumes from the last accepted step.
    pub fn clear_failure(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
    ) -> Result<(), &'static str> {
        if self.buffers.is_none() {
            return Err("canonical GPU is not installed");
        }
        // Steps encoded after the one that failed ran against a latched status
        // and committed nothing, so the accepted clock is where encoding
        // resumes - for the host's request, the render world's count and the
        // queue's.
        self.desired_steps = self.stats.completed_steps();
        self.stats
            .retired_steps
            .store(self.stats.completed_steps(), Ordering::Relaxed);
        self.cleared_failures = self.cleared_failures.wrapping_add(1);
        self.stats.failure.store(0, Ordering::Relaxed);
        self.stats.status.store(0, Ordering::Relaxed);
        self.replace_status(assets, commands, GpuCanonicalStatus::default());
        Ok(())
    }

    fn replace_status(
        &mut self,
        assets: &mut Assets<ShaderBuffer>,
        commands: &mut Commands,
        value: GpuCanonicalStatus,
    ) {
        let replacement = add_shader_buffer!(assets, value);
        let handles = self.buffers.as_mut().expect("checked installed buffers");
        let old = std::mem::replace(&mut handles.status, replacement);
        assets.remove(old.id());
        if let Some(entity) = self.status_readback_entity.take() {
            commands.entity(entity).despawn();
            self.readback_entities
                .retain(|candidate| *candidate != entity);
        }
        let entity = commands
            .spawn((
                PacedReadback::buffer(handles.status.clone()),
                CanonicalStatusReadback {
                    stats: self.stats.clone(),
                },
            ))
            .id();
        self.status_readback_entity = Some(entity);
        self.readback_entities.push(entity);
        self.revision = self.revision.wrapping_add(1).max(1);
    }
}

impl CanonicalGpuDisplay {
    /// The accepted material runtime from the latest full snapshot, decoded
    /// against the epoch that snapshot belongs to.
    ///
    /// The bank arrives with the state, the epoch origin with the continuous
    /// control readback, and the two can describe different steps. The origin
    /// moves only at a clock rebase, so the pair is trusted only when the
    /// snapshot is no later than the clock and inside the clock's current
    /// epoch - no rebase can lie between them - which the snapshot's own epoch
    /// says. Otherwise this returns `None` and a caller waits a readback
    /// rather than decoding against the wrong origin.
    pub fn accepted_material_runtime(
        &self,
        authored: &CanonicalMaterialRuntimeState,
    ) -> Option<CanonicalMaterialRuntimeState> {
        let clock = self.clock?;
        let behind = clock
            .accepted_steps
            .checked_sub(self.raw_state_completed_steps)?;
        // The snapshot names its own epoch. Its step alone cannot: a rebase is
        // encoded with the step after it, so a snapshot on an epoch's last step
        // is the old epoch's while its step reads as the new one's first, as an
        // install's first step does (RT-5 of the 2026-10-20 review).
        if u64::from(clock.step_in_epoch) < behind
            || self.raw_state_epoch != snapshot_epoch(clock.epoch)
        {
            return None;
        }
        self.material_runtime(authored, clock.epoch_origin_seconds)
    }

    /// The accepted material runtime from the latest full snapshot.
    ///
    /// `authored` supplies the material set, its IDs and its names as the
    /// operator compiled them; only the anchors and Switch trajectories come
    /// from the solver, because those are stamped at GPU commit boundaries.
    /// `epoch_origin_seconds` is the clock origin the bank is relative to,
    /// which the same snapshot's clock carries.
    ///
    /// Returns `None` on a static generation, or before a full snapshot has
    /// arrived, rather than guessing a runtime the solver never published.
    pub fn material_runtime(
        &self,
        authored: &CanonicalMaterialRuntimeState,
        epoch_origin_seconds: f64,
    ) -> Option<CanonicalMaterialRuntimeState> {
        if self.raw_material_runtime.is_empty()
            || self.raw_material_runtime.len()
                != authored.records().len() * TEMPORAL_RUNTIME_WORDS_PER_SLOT
            || !epoch_origin_seconds.is_finite()
        {
            return None;
        }
        let mut adopted = authored.clone();
        for (index, record) in authored.records().iter().enumerate() {
            let base = index * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
            let phases = self.raw_material_runtime[base].values.to_array();
            let switch = self.raw_material_runtime[base + 1].values.to_array();
            let mut drives = [TimeDriveRuntime::new(epoch_origin_seconds, 0.0).ok()?;
                CanonicalMaterialDrive::COUNT];
            for (lane, drive) in drives.iter_mut().enumerate() {
                *drive =
                    TimeDriveRuntime::new(epoch_origin_seconds, f64::from(phases[lane])).ok()?;
            }
            let switch = MaterialSwitchRuntime::restored(
                f64::from(switch[0]),
                f64::from(switch[1]),
                f64::from(switch[2]) + epoch_origin_seconds,
                f64::from(switch[3]),
            )
            .ok()?;
            adopted.adopt(record.material(), drives, switch).ok()?;
        }
        Some(adopted)
    }

    /// Holds a full snapshot whose primary flux is `flux`, as the latest
    /// readback, for host tests that have no render world. It carries no
    /// painted field, as a full snapshot does not.
    #[cfg(test)]
    pub fn hold_full_snapshot_flux(&mut self, flux: &[f32]) {
        self.node_count = flux.len();
        self.raw_primary = flux
            .iter()
            .map(|value| GpuCanonicalStateWord {
                values: Vec4::new(*value, *value, 0.0, 0.0),
            })
            .collect();
        self.raw_primary_slot = 0;
        refresh_canonical_display(self);
        self.painted_field.clear();
        self.readbacks = self.readbacks.saturating_add(1);
        self.full_readback_at = self.readbacks;
    }

    /// Holds a live copy whose primary flux is `flux` and whose painted
    /// field is `field`, empty where the device read none, as the latest
    /// readback, its picture queued to be played out, for host tests that
    /// have no render world.
    #[cfg(test)]
    pub fn hold_live_copy(&mut self, flux: &[f32], field: &[f32]) {
        self.node_count = flux.len();
        self.raw_primary = flux
            .iter()
            .map(|value| GpuCanonicalStateWord {
                values: Vec4::new(*value, *value, 0.0, 0.0),
            })
            .collect();
        self.raw_primary_slot = 0;
        refresh_canonical_display(self);
        self.painted_field = field.to_vec();
        self.readbacks = self.readbacks.saturating_add(1);
        self.picture.push(PictureCopy {
            serial: self.readbacks,
            step: self.raw_primary_step,
            values: PrimaryPicture {
                flux: flux.to_vec(),
                field: field.to_vec(),
            },
        });
    }

    /// Holds a full snapshot of `step` as the latest readback, its lanes as
    /// the readback decodes them: `current` and `previous`, the accepted state
    /// and the one a step earlier, each its primary flux, complementary flux
    /// and auxiliary lanes, the integrated field the last `integrated` of the
    /// auxiliary; a runtime bank of `records` slots of zeros; and a clock at
    /// the snapshot, for host tests that have no render world. The device's
    /// word layout is not here: the end-to-end fixtures read it against the
    /// reference.
    #[cfg(test)]
    pub fn hold_full_snapshot_lanes(
        &mut self,
        step: u32,
        time_step: f32,
        current: (&[f32], &[[f32; 2]], &[f32]),
        previous: (&[f32], &[[f32; 2]], &[f32]),
        integrated: usize,
        records: usize,
    ) {
        self.node_count = current.0.len();
        self.sample_count = current.1.len();
        self.integrated_count = integrated;
        self.primary_flux = current.0.to_vec();
        self.previous_primary_flux = previous.0.to_vec();
        self.constitutive_force = vec![0.0; current.0.len()];
        self.complementary_flux = current.1.to_vec();
        self.previous_complementary_flux = previous.1.to_vec();
        self.auxiliary = current.2.to_vec();
        self.previous_auxiliary = previous.2.to_vec();
        self.raw_material_runtime =
            vec![GpuCanonicalStateWord::default(); records * TEMPORAL_RUNTIME_WORDS_PER_SLOT];
        self.raw_state_completed_steps = u64::from(step);
        let seconds = f64::from(step) * f64::from(time_step);
        self.clock = Some(CanonicalGpuDisplayClock {
            epoch: 0,
            epoch_origin_seconds: 0.0,
            absolute_seconds: seconds,
            step_in_epoch: step,
            accepted_steps: u64::from(step),
            local_seconds: seconds as f32,
            time_step,
            event_serial: 0,
        });
        self.readbacks = self.readbacks.saturating_add(1);
        self.full_readback_at = self.readbacks;
    }

    /// Holds a full snapshot of `generation` whose bank has every one of
    /// `records` Switches settled at its alternate, as the readbacks of an
    /// earlier generation still do until the next one arrives, for host tests
    /// that have no render world.
    #[cfg(test)]
    pub fn hold_switched_snapshot(&mut self, generation: u64, records: usize) {
        let settled = GpuCanonicalStateWord {
            values: Vec4::new(1.0, 1.0, 0.0, 0.0),
        };
        self.generation = generation;
        self.raw_material_runtime = (0..records)
            .flat_map(|_| {
                [
                    GpuCanonicalStateWord::default(),
                    settled,
                    GpuCanonicalStateWord::default(),
                ]
            })
            .collect();
        self.raw_state_completed_steps = 0;
        self.clock = Some(CanonicalGpuDisplayClock {
            epoch: 0,
            epoch_origin_seconds: 0.0,
            absolute_seconds: 0.0,
            step_in_epoch: 0,
            accepted_steps: 0,
            local_seconds: 0.0,
            time_step: 1.0e-3,
            event_serial: 0,
        });
    }
}

#[derive(Resource, Default)]
pub struct CanonicalGpuDisplay {
    pub generation: u64,
    pub primary_flux: Vec<f32>,
    pub previous_primary_flux: Vec<f32>,
    /// Accepted constitutive force cache. Thin-gap and boundary terms remain
    /// separately owned physical contributions and are not folded into it.
    pub constitutive_force: Vec<f32>,
    pub complementary_flux: Vec<[f32; 2]>,
    pub previous_complementary_flux: Vec<[f32; 2]>,
    pub auxiliary: Vec<f32>,
    pub previous_auxiliary: Vec<f32>,
    pub clock: Option<CanonicalGpuDisplayClock>,
    pub accounting: [f32; 8],
    /// Gate O: accepted energy a van der Pol medium's loss stages put in, of
    /// either sign.
    pub active_gain: f32,
    pub readbacks: u64,
    pub full_readbacks: u64,
    /// Control and state copies of the running generation read, and of them
    /// the control copies, for what holds the host to the protocol model:
    /// the device's readbacks, which a handoff's receipt is not, and its
    /// status.
    pub copies: u64,
    pub controls: u64,
    /// Gate O: the accepted integrated field from its own continuous
    /// readback or the latest handoff receipt, for a view that paints `r`;
    /// empty without one. Its own serial, so the full-snapshot rule on
    /// `readbacks` is untouched.
    pub live_integrated: Vec<f32>,
    pub live_integrated_readbacks: u64,
    /// State-readback serial at which the latest full snapshot arrived. Equal
    /// to `readbacks` only while the primary lanes still belong to that same
    /// physical snapshot.
    pub full_readback_at: u64,
    pub runtime_serials: [u32; 4],
    pub event_result: [u32; 4],
    /// The accepted material runtime bank from the same copy as the state,
    /// three words per material. Empty on a static generation or until a
    /// full snapshot arrives. Decode it with
    /// [`CanonicalGpuRequest::decode_material_runtime`].
    raw_material_runtime: Vec<GpuCanonicalStateWord>,
    raw_state: Vec<GpuCanonicalStateWord>,
    raw_primary: Vec<GpuCanonicalStateWord>,
    node_count: usize,
    sample_count: usize,
    integrated_count: usize,
    raw_state_slot: u32,
    /// Absolute accepted step captured inside the state buffer itself. Unlike
    /// the continuously read control buffer, it describes this exact snapshot.
    raw_state_completed_steps: u64,
    /// The low 16 bits of the epoch the snapshot was taken in, which the same
    /// word carries.
    raw_state_epoch: u32,
    /// The accepted lane and step of `raw_primary`, from the metadata word
    /// of the copy it came in.
    raw_primary_slot: u32,
    raw_primary_step: u64,
    /// The painted field the device read from the latest live copy's flux
    /// (`paint_node_fields`), empty where it reads none, where a copy came
    /// before its first read or from another state, or where a node's
    /// inverse failed, and after a full snapshot.
    painted_field: Vec<f32>,
    /// The primary flux of every live copy as it lands, with its painted
    /// field, played out to the painter one a frame (`picture_playout`).
    picture: PicturePlayout<PrimaryPicture>,
    /// The integrated field's copies, played out the same way.
    integrated_picture: PicturePlayout<Vec<f32>>,
}

impl CanonicalGpuDisplay {
    /// Once a frame: the next copy of each stream becomes the one painted.
    pub fn release_pictures(&mut self) {
        self.picture.release();
        self.integrated_picture.release();
    }

    /// The primary flux the frame paints, with its serial and step.
    pub fn picture(&self) -> Option<&PictureCopy<PrimaryPicture>> {
        self.picture.shown()
    }

    /// The field the device read from the latest live copy and that copy's
    /// step, while that copy is the latest state copy and carried one.
    pub fn painted_field(&self) -> Option<(u64, &[f32])> {
        (!self.painted_field.is_empty()).then_some((self.raw_primary_step, &self.painted_field))
    }

    /// The integrated field the frame paints, when that view is chosen.
    pub fn integrated_picture(&self) -> Option<&PictureCopy<Vec<f32>>> {
        self.integrated_picture.shown()
    }

    /// Gate O: the accepted integrated field `r` from the latest full
    /// snapshot, the tail of the auxiliary lanes. Empty without a restoring
    /// law.
    pub fn integrated_field(&self) -> &[f32] {
        let start = self.auxiliary.len().saturating_sub(self.integrated_count);
        if self.integrated_count == 0 || self.auxiliary.len() < self.integrated_count {
            return &[];
        }
        &self.auxiliary[start..]
    }

    /// The gap and outgoing history lanes alone: the auxiliary lanes
    /// without the integrated field at their tail.
    pub fn history_auxiliary(&self) -> &[f32] {
        let end = self.auxiliary.len() - self.integrated_field().len();
        &self.auxiliary[..end]
    }

    /// The history lanes one step earlier, from the same snapshot.
    pub fn previous_history_auxiliary(&self) -> &[f32] {
        let end = self.previous_auxiliary.len() - self.previous_integrated_field().len();
        &self.previous_auxiliary[..end]
    }

    /// The integrated field one step earlier, from the same snapshot.
    pub fn previous_integrated_field(&self) -> &[f32] {
        let start = self
            .previous_auxiliary
            .len()
            .saturating_sub(self.integrated_count);
        if self.integrated_count == 0 || self.previous_auxiliary.len() < self.integrated_count {
            return &[];
        }
        &self.previous_auxiliary[start..]
    }

    pub fn full_snapshot_completed_steps(&self) -> u64 {
        self.raw_state_completed_steps
    }

    /// Whether the latest full snapshot was taken at `step` and the primary
    /// lanes are of that step, whichever copy brought them: a later live copy
    /// of a device held at the step carries the same field. A reader that
    /// asks the snapshot to be the latest copy (`full_readback_at ==
    /// readbacks`) can wait forever where the live stream's copies land after
    /// each snapshot in the same frame: on lavapipe PH-01's device half asked
    /// for 101,537 snapshots and took 3 samples in 20 minutes (2026-11-24).
    pub fn holds_snapshot_at(&self, step: u64) -> bool {
        self.full_readbacks > 0
            && self.raw_state_completed_steps == step
            && self.raw_primary_step == step
    }

    /// The simulated time of the latest full snapshot: the clock's, moved
    /// back by the steps the clock has run past it. Coefficients a full
    /// snapshot is read through are evaluated here, not at the clock, which a
    /// time-driven medium has moved on from. Exact while both share an epoch,
    /// as [`Self::accepted_material_runtime`] requires before it decodes.
    pub fn full_snapshot_seconds(&self) -> Option<f64> {
        self.clock.map(|clock| {
            clock.absolute_seconds
                + (self.raw_state_completed_steps as f64 - clock.accepted_steps as f64)
                    * f64::from(clock.time_step)
        })
    }

    /// Bit-exact accepted physical state plus the accepted force cache. This is
    /// intentionally narrow and exists for transaction rollback verification.
    /// The bits of the accepted material runtime bank, from the same copy as
    /// the state: each drive's phase and each Switch's state.
    pub(crate) fn material_runtime_bits(&self) -> Vec<u32> {
        self.raw_material_runtime
            .iter()
            .flat_map(|word| word.values.to_array())
            .map(f32::to_bits)
            .collect()
    }

    pub fn accepted_storage_bits(&self) -> Vec<u32> {
        let mut result =
            Vec::with_capacity(self.node_count * 2 + self.sample_count * 2 + self.auxiliary.len());
        let second = self.raw_state_slot != 0;
        for word in self.raw_state.iter().take(self.node_count) {
            result.push(if second { word.values.y } else { word.values.x }.to_bits());
            result.push(if second { word.values.w } else { word.values.z }.to_bits());
        }
        for word in self
            .raw_state
            .iter()
            .skip(self.node_count)
            .take(self.sample_count)
        {
            let value = if second {
                word.values.zw()
            } else {
                word.values.xy()
            };
            result.extend([value.x.to_bits(), value.y.to_bits()]);
        }
        for word in self
            .raw_state
            .iter()
            .skip(self.node_count + self.sample_count)
        {
            result.push(if second { word.values.y } else { word.values.x }.to_bits());
        }
        result
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanonicalGpuDisplayClock {
    pub epoch: u64,
    pub epoch_origin_seconds: f64,
    pub absolute_seconds: f64,
    pub step_in_epoch: u32,
    /// Unwrapped from the device's u32 count; see [`unwrap_steps`].
    pub accepted_steps: u64,
    pub local_seconds: f32,
    pub time_step: f32,
    pub event_serial: u32,
}

#[derive(Component, Clone, Copy)]
struct CanonicalStateReadback {
    generation: u64,
    node_count: u32,
    sample_count: u32,
    state_count: u32,
    material_runtime_count: u32,
    integrated_count: u32,
    /// The painted field's words at the end of a live copy.
    painted_count: u32,
    full: bool,
}

/// One full-state snapshot asked of the device. It is copied through the
/// render world's own staging buffer (`CanonicalSnapshotStaging`), which the
/// result slot is filled from once the copy maps.
#[derive(Clone)]
struct CanonicalSnapshotRequest {
    serial: u64,
    tag: CanonicalStateReadback,
    result: Arc<Mutex<CanonicalSnapshotResult>>,
}

#[derive(Default)]
enum CanonicalSnapshotResult {
    #[default]
    Pending,
    Ready(Vec<u8>),
    Failed,
}

/// The render world's staging buffer for full-state snapshots.
///
/// These go through their own buffer rather than a `Readback`. Bevy's
/// readback pool drops a staging buffer once it has sat idle for ten frames,
/// and snapshots are asked for four times a second, so each one was copied
/// into a buffer allocated for it, 6.4 MB at 137k DOFs. On the web wgpu does
/// not destroy a buffer it drops, so each waited for the garbage collector.
/// This one is replaced only when a generation's state changes size or its
/// map failed, and the one it replaces is destroyed.
#[derive(Resource, Default)]
struct CanonicalSnapshotStaging {
    buffer: Option<Buffer>,
    /// The request last copied, so each is copied once.
    copied_serial: u64,
    /// A copy encoded this frame, mapped once the frame is submitted.
    encoded: Option<Arc<Mutex<CanonicalSnapshotResult>>>,
    /// Whether the buffer is mapping or mapped; nothing is copied into it
    /// until it is unmapped.
    busy: Arc<AtomicBool>,
    /// Whether the buffer's last map failed - the device lost. wgpu keeps a
    /// failed map's state on the buffer, so mapping it again would assert
    /// that it is already mapped; the next copy goes to a new one.
    failed: Arc<AtomicBool>,
}

/// Copies the state into the snapshot staging buffer when a snapshot of the
/// current generation is waiting and the buffer is free. It runs after the
/// frame's steps whether or not any were encoded, as a readback would.
fn copy_canonical_snapshot(
    mut render_context: RenderContext,
    request: Option<Res<CanonicalGpuRequest>>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
    render_device: Res<RenderDevice>,
    mut staging: ResMut<CanonicalSnapshotStaging>,
) {
    let Some(request) = request else { return };
    let (Some(snapshot), Some(handles)) = (request.snapshot.as_ref(), request.buffers.as_ref())
    else {
        return;
    };
    if snapshot.serial == staging.copied_serial
        || snapshot.tag.generation != request.generation
        || staging.busy.load(Ordering::Acquire)
    {
        return;
    }
    let Some(state) = gpu_buffers.get(&handles.state) else {
        return;
    };
    let size = state.buffer.size();
    let failed = staging.failed.swap(false, Ordering::AcqRel);
    if failed
        || staging
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() != size)
    {
        if let Some(replaced) = staging.buffer.take() {
            replaced.destroy();
        }
        staging.buffer = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("canonical snapshot staging"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let Some(buffer) = staging.buffer.as_ref() else {
        return;
    };
    render_context
        .command_encoder()
        .copy_buffer_to_buffer(&state.buffer, 0, buffer, 0, size);
    staging.copied_serial = snapshot.serial;
    staging.encoded = Some(snapshot.result.clone());
    staging.busy.store(true, Ordering::Release);
}

/// Copies the accepted primary words into the live buffer the continuous
/// readbacks map, then the painted field's words where the device reads them
/// (`paint_node_fields`), and the integrated field's when that view is on,
/// the primary and integrated words each followed by the state's metadata
/// word, which every commit writes with the
/// accepted lane and step. A continuous copy then says itself which lane is
/// the accepted one and which step it holds. Read against the control
/// stream instead, which is mapped on its own, a state copy landing before
/// the control copy of its frame was decoded through the previous frame's
/// lane and painted the step before. It runs after the frame's steps, as
/// copying straight from the state would.
fn copy_canonical_live(
    mut render_context: RenderContext,
    request: Option<Res<CanonicalGpuRequest>>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    let Some(request) = request else { return };
    let Some(handles) = request.buffers.as_ref() else {
        return;
    };
    let (Some(state), Some(live), Some(scratch)) = (
        gpu_buffers.get(&handles.state),
        gpu_buffers.get(&handles.live),
        gpu_buffers.get(&handles.scratch),
    ) else {
        return;
    };
    let word = size_of::<GpuCanonicalStateWord>() as u64;
    let metadata = u64::from(handles.state_count) * word;
    let nodes = u64::from(handles.node_count) * word;
    let painted = u64::from(painted_words(handles.node_count, handles.painted_field)) * word;
    let encoder = render_context.command_encoder();
    encoder.copy_buffer_to_buffer(&state.buffer, 0, &live.buffer, 0, nodes);
    encoder.copy_buffer_to_buffer(&state.buffer, metadata, &live.buffer, nodes, word);
    if painted > 0 {
        encoder.copy_buffer_to_buffer(
            &scratch.buffer,
            u64::from(handles.field_word_offset) * size_of::<GpuCanonicalScratchWord>() as u64,
            &live.buffer,
            nodes + word,
            painted,
        );
    }
    let integrated = u64::from(handles.integrated_count) * word;
    if request.integrated_display && integrated > 0 {
        let into = nodes + word + painted;
        encoder.copy_buffer_to_buffer(
            &state.buffer,
            metadata - integrated,
            &live.buffer,
            into,
            integrated,
        );
        encoder.copy_buffer_to_buffer(
            &state.buffer,
            metadata,
            &live.buffer,
            into + integrated,
            word,
        );
    }
}

/// Maps the copy encoded this frame, once the frame is submitted.
fn map_canonical_snapshot(mut staging: ResMut<CanonicalSnapshotStaging>) {
    let Some(result) = staging.encoded.take() else {
        return;
    };
    let Some(buffer) = staging.buffer.clone() else {
        return;
    };
    let busy = staging.busy.clone();
    let failed = staging.failed.clone();
    let mapped = buffer.clone();
    buffer.slice(..).map_async(MapMode::Read, move |outcome| {
        let received = match outcome {
            Ok(()) => {
                let data = mapped.slice(..).get_mapped_range().to_vec();
                mapped.unmap();
                CanonicalSnapshotResult::Ready(data)
            }
            Err(_) => {
                failed.store(true, Ordering::Release);
                CanonicalSnapshotResult::Failed
            }
        };
        *result.lock().unwrap() = received;
        busy.store(false, Ordering::Release);
    });
}

/// Hands a mapped snapshot to the decoder, or gives up on one that failed so
/// the next can be asked for.
///
/// A snapshot waits until the clock the control readback brings has reached
/// its step. Its material runtime is decoded against that clock, which refuses
/// a snapshot newer than itself, and the two arrive by different paths: the
/// snapshot here, the clock with Bevy's readbacks at the next extraction. When
/// both were readbacks they came in the same batch, so the clock always had.
/// The wait is a frame, and the snapshot is still the last readback applied
/// when the estimate reads it.
fn receive_canonical_snapshot(
    mut request: ResMut<CanonicalGpuRequest>,
    mut display: ResMut<CanonicalGpuDisplay>,
) {
    let Some(snapshot) = request.snapshot.as_ref() else {
        return;
    };
    let received = std::mem::take(&mut *snapshot.result.lock().unwrap());
    match received {
        CanonicalSnapshotResult::Pending => {}
        CanonicalSnapshotResult::Failed => request.snapshot = None,
        CanonicalSnapshotResult::Ready(data) => {
            let tag = snapshot.tag;
            if snapshot_step(&tag, &data).is_some_and(|step| {
                display.clock.is_none_or(|clock| {
                    clock.accepted_steps < unwrap_steps(clock.accepted_steps, step)
                })
            }) {
                *snapshot.result.lock().unwrap() = CanonicalSnapshotResult::Ready(data);
                return;
            }
            request.snapshot = None;
            // Decoded exactly as a readback's bytes are.
            let words = PacedReadbackComplete {
                entity: Entity::PLACEHOLDER,
                data,
            }
            .to_shader_type();
            apply_canonical_state(
                &tag,
                words,
                &request,
                &mut display,
                CanonicalStateCopy::Snapshot,
            );
        }
    }
}

/// Gate O: a continuous copy of the integrated field's tail of the state.
#[derive(Component)]
struct CanonicalIntegratedReadback {
    generation: u64,
    integrated_count: u32,
}

fn receive_canonical_integrated(
    event: On<PacedReadbackComplete>,
    tags: Query<&CanonicalIntegratedReadback>,
    request: Res<CanonicalGpuRequest>,
    mut display: ResMut<CanonicalGpuDisplay>,
) {
    let Ok(tag) = tags.get(event.entity) else {
        return;
    };
    if tag.generation != request.generation || display.generation != tag.generation {
        return;
    }
    let mut words: Vec<GpuCanonicalStateWord> = event.to_shader_type();
    if words.len() != tag.integrated_count as usize + 1 {
        return;
    }
    // Read in the lane its own copy names, as the primary stream is.
    let Some((slot, step, _)) = words.pop().and_then(snapshot_metadata) else {
        return;
    };
    let step = unwrap_steps(request.stats.completed_steps(), step);
    set_live_integrated(&mut display, &words, slot, step);
}

/// The integrated field from its state words, in the given accepted slot.
fn set_live_integrated(
    display: &mut CanonicalGpuDisplay,
    words: &[GpuCanonicalStateWord],
    slot: u32,
    step: u64,
) {
    display.live_integrated.clear();
    display.live_integrated.extend(words.iter().map(|word| {
        if slot != 0 {
            word.values.y
        } else {
            word.values.x
        }
    }));
    display.live_integrated_readbacks = display.live_integrated_readbacks.wrapping_add(1);
    let copy = PictureCopy {
        serial: display.live_integrated_readbacks,
        step,
        values: display.live_integrated.clone(),
    };
    display.integrated_picture.push(copy);
}

#[derive(Component)]
struct CanonicalControlReadback {
    generation: u64,
    stats: Arc<CanonicalGpuStats>,
}

#[derive(Component)]
struct CanonicalStatusReadback {
    stats: Arc<CanonicalGpuStats>,
}

#[derive(Component)]
struct CanonicalHandoffReceiptReadback {
    stats: Arc<CanonicalGpuHandoffStats>,
    node_count: u32,
    integrated_count: u32,
    painted_count: u32,
}

/// The completed-step count a full snapshot's metadata word carries, read as
/// `apply_canonical_state` reads it; `None` when the bytes hold no metadata.
fn snapshot_step(tag: &CanonicalStateReadback, data: &[u8]) -> Option<u32> {
    let word = size_of::<GpuCanonicalStateWord>();
    let index = (tag.state_count as usize)
        .checked_sub(1 + tag.material_runtime_count as usize * TEMPORAL_RUNTIME_WORDS_PER_SLOT)?;
    let bytes = data.get(index * word..(index + 1) * word)?;
    let lane = |lane: usize| f32::from_le_bytes(bytes[4 * lane..4 * lane + 4].try_into().unwrap());
    (lane(0) == SNAPSHOT_METADATA_MAGIC).then(|| lane(2) as u32 | (lane(3) as u32) << 16)
}

/// The accepted lane, completed steps and epoch a metadata word carries,
/// `None` when the word is not one. Its second lane holds the lane and twice
/// the epoch's low 16 bits, exact in an f32.
fn snapshot_metadata(word: GpuCanonicalStateWord) -> Option<(u32, u32, u32)> {
    let metadata = word.values.to_array();
    if metadata[0] != SNAPSHOT_METADATA_MAGIC
        || !(0.0..=131_071.0).contains(&metadata[1])
        || !(0.0..=65_535.0).contains(&metadata[2])
        || !(0.0..=65_535.0).contains(&metadata[3])
        || metadata[1].fract() != 0.0
        || metadata[2].fract() != 0.0
        || metadata[3].fract() != 0.0
    {
        return None;
    }
    let slot_and_epoch = metadata[1] as u32;
    Some((
        slot_and_epoch & 1,
        metadata[2] as u32 | (metadata[3] as u32) << 16,
        slot_and_epoch >> 1,
    ))
}

/// The count of accepted steps nearest `known` whose low 32 bits are `low`.
/// The device counts them in a u32, which wraps after 2^32 steps, some 6.5
/// days at full speed; the host's counts are u64 and carry on (RT-12 of the
/// 2026-10-20 review). A count the device reports is within a readback's
/// lag of the host's, far inside half the range either way.
fn unwrap_steps(known: u64, low: u32) -> u64 {
    let delta = i64::from(low.wrapping_sub(known as u32) as i32);
    known.checked_add_signed(delta).unwrap_or(u64::from(low))
}

/// The low 16 bits of an epoch, as a snapshot's metadata carries it.
fn snapshot_epoch(epoch: u64) -> u32 {
    (epoch & 0xffff) as u32
}

fn receive_canonical_state(
    event: On<PacedReadbackComplete>,
    tags: Query<&CanonicalStateReadback>,
    request: Res<CanonicalGpuRequest>,
    mut display: ResMut<CanonicalGpuDisplay>,
) {
    let Ok(tag) = tags.get(event.entity) else {
        return;
    };
    apply_canonical_state(
        tag,
        event.to_shader_type(),
        &request,
        &mut display,
        CanonicalStateCopy::Live,
    );
}

/// Which stream a state copy came on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CanonicalStateCopy {
    /// The continuous readback, one copy a frame: the painted picture.
    Live,
    /// A diagnostic snapshot. It is decoded once the clock has reached its
    /// step, so it is never newer than the live copies already queued and is
    /// usually behind them; queued for the painter, it took the field back.
    Snapshot,
}

fn apply_canonical_state(
    tag: &CanonicalStateReadback,
    mut words: Vec<GpuCanonicalStateWord>,
    request: &CanonicalGpuRequest,
    display: &mut CanonicalGpuDisplay,
    copy: CanonicalStateCopy,
) {
    if tag.generation != request.generation {
        return;
    }
    if words.len() != tag.state_count as usize {
        return;
    }
    begin_canonical_display_generation(display, tag.generation);
    display.node_count = tag.node_count as usize;
    display.sample_count = tag.sample_count as usize;
    display.integrated_count = tag.integrated_count as usize;
    if tag.full {
        // The accepted runtime bank sits after the metadata word, published
        // by the same commit that wrote the state around it.
        let runtime_words = tag.material_runtime_count as usize * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
        if words.len() < runtime_words + 1 {
            return;
        }
        let runtime = words.split_off(words.len() - runtime_words);
        let Some((slot, step, epoch)) = words.pop().and_then(snapshot_metadata) else {
            return;
        };
        let step = unwrap_steps(request.stats.completed_steps(), step);
        display.raw_material_runtime = runtime;
        display.raw_state_slot = slot;
        display.raw_state_completed_steps = step;
        display.raw_state_epoch = epoch;
        display.raw_primary_slot = slot;
        display.raw_primary_step = step;
        display.raw_primary.clear();
        display
            .raw_primary
            .extend(words.iter().take(tag.node_count as usize).copied());
        display.raw_state = words;
        display.painted_field.clear();
    } else {
        if words.len() < tag.painted_count as usize {
            return;
        }
        let painted = words.split_off(words.len() - tag.painted_count as usize);
        let Some((slot, step, _)) = words.pop().and_then(snapshot_metadata) else {
            return;
        };
        read_painted_field(&painted, paint_tag(slot, step), &mut display.painted_field);
        let step = unwrap_steps(request.stats.completed_steps(), step);
        display.raw_primary_slot = slot;
        display.raw_primary_step = step;
        display.raw_primary = words;
    }
    refresh_canonical_display(display);
    display.readbacks = display.readbacks.saturating_add(1);
    display.copies = display.copies.wrapping_add(1);
    if copy == CanonicalStateCopy::Live && display.primary_flux.len() == display.node_count {
        display.picture.push(PictureCopy {
            serial: display.readbacks,
            step: display.raw_primary_step,
            values: PrimaryPicture {
                flux: display.primary_flux.clone(),
                field: display.painted_field.clone(),
            },
        });
    }
    if tag.full {
        display.full_readbacks = display.full_readbacks.saturating_add(1);
        display.full_readback_at = display.readbacks;
    }
}

/// The painted field of a live copy's words, into `field`: every word's `y`
/// where each is tagged `expected`, the state the copy's metadata names, and
/// none otherwise. A word not read since its generation began is zero and a
/// node whose inverse failed is tagged zero, which no state is; a word read
/// from an earlier state carries that state's tag.
fn read_painted_field(words: &[GpuCanonicalStateWord], expected: f32, field: &mut Vec<f32>) {
    field.clear();
    if words.iter().all(|word| word.values.w == expected) {
        field.extend(words.iter().map(|word| word.values.y));
    }
}

/// A live copy as the painter takes it: its primary flux, and the field the
/// device read from it, empty where it read none.
#[derive(Clone, Debug, Default)]
pub struct PrimaryPicture {
    pub flux: Vec<f32>,
    pub field: Vec<f32>,
}

fn begin_canonical_display_generation(display: &mut CanonicalGpuDisplay, generation: u64) {
    if display.generation == generation {
        return;
    }
    display.generation = generation;
    display.primary_flux.clear();
    display.previous_primary_flux.clear();
    display.constitutive_force.clear();
    display.complementary_flux.clear();
    display.previous_complementary_flux.clear();
    display.auxiliary.clear();
    display.previous_auxiliary.clear();
    display.clock = None;
    display.raw_primary.clear();
    display.raw_state.clear();
    display.node_count = 0;
    display.sample_count = 0;
    display.raw_material_runtime.clear();
    display.raw_state_slot = 0;
    display.raw_state_completed_steps = 0;
    display.raw_state_epoch = 0;
    display.raw_primary_slot = 0;
    display.raw_primary_step = 0;
    display.full_readback_at = u64::MAX;
    display.live_integrated.clear();
    display.painted_field.clear();
    display.picture.clear();
    display.integrated_picture.clear();
}

fn receive_canonical_control(
    event: On<PacedReadbackComplete>,
    tags: Query<&CanonicalControlReadback>,
    request: Res<CanonicalGpuRequest>,
    mut display: ResMut<CanonicalGpuDisplay>,
) {
    let Ok(tag) = tags.get(event.entity) else {
        return;
    };
    if tag.generation != request.generation {
        return;
    }
    let values: Vec<GpuCanonicalControl> = event.to_shader_type();
    let Some(value) = values.first() else { return };
    read_canonical_control(&tag.stats, &mut display, tag.generation, value);
    display.copies = display.copies.wrapping_add(1);
    display.controls = display.controls.wrapping_add(1);
}

/// What a control readback says, into the generation's stats and the
/// display's clock.
fn read_canonical_control(
    stats: &CanonicalGpuStats,
    display: &mut CanonicalGpuDisplay,
    generation: u64,
    value: &GpuCanonicalControl,
) {
    let step = value.clock_u32.z;
    let accepted_steps = unwrap_steps(stats.completed_steps(), value.clock_u32.w);
    stats
        .completed_steps
        .store(accepted_steps, Ordering::Relaxed);
    stats.local_step.store(step, Ordering::Relaxed);
    stats
        .processed_event
        .store(value.event_result.z, Ordering::Relaxed);
    stats
        .event_rejection
        .store(value.event_result.w, Ordering::Relaxed);
    if stats.failure() == 0 {
        stats.status.store(GPU_STATUS_READY, Ordering::Relaxed);
    }
    begin_canonical_display_generation(display, generation);
    display.clock = Some(CanonicalGpuDisplayClock {
        epoch: value.clock_u32.x as u64 | ((value.clock_u32.y as u64) << 32),
        epoch_origin_seconds: value.clock_origin.x as f64 + value.clock_origin.y as f64,
        absolute_seconds: value.clock_origin.x as f64
            + value.clock_origin.y as f64
            + value.clock_f32.y as f64,
        step_in_epoch: step,
        accepted_steps,
        local_seconds: value.clock_f32.y,
        time_step: value.clock_f32.x,
        event_serial: value.event.x,
    });
    display.accounting[..4].copy_from_slice(&value.accepted_accounting_a.to_array());
    display.accounting[4..].copy_from_slice(&value.accepted_accounting_b.to_array());
    display.active_gain = value.accepted_accounting_c.x;
    display.runtime_serials = value.runtime_serials.to_array();
    display.event_result = value.event_result.to_array();
    refresh_canonical_display(display);
}

fn refresh_canonical_display(display: &mut CanonicalGpuDisplay) {
    let nodes = display.node_count;
    let samples = display.sample_count;
    if display.raw_primary.len() != nodes {
        return;
    }
    let second = display.raw_primary_slot != 0;
    display.primary_flux.clear();
    display.primary_flux.extend(
        display.raw_primary[..nodes]
            .iter()
            .map(|word| if second { word.values.y } else { word.values.x }),
    );
    display.previous_primary_flux.clear();
    display.previous_primary_flux.extend(
        display.raw_primary[..nodes]
            .iter()
            .map(|word| if second { word.values.x } else { word.values.y }),
    );
    display.constitutive_force.clear();
    display.constitutive_force.extend(
        display.raw_primary[..nodes]
            .iter()
            .map(|word| if second { word.values.w } else { word.values.z }),
    );
    if display.raw_state.len() < nodes + samples {
        return;
    }
    let snapshot_second = display.raw_state_slot != 0;
    display.complementary_flux.clear();
    display
        .complementary_flux
        .extend(
            display.raw_state[nodes..nodes + samples]
                .iter()
                .map(|word| {
                    if snapshot_second {
                        [word.values.z, word.values.w]
                    } else {
                        [word.values.x, word.values.y]
                    }
                }),
        );
    display.previous_complementary_flux.clear();
    display.previous_complementary_flux.extend(
        display.raw_state[nodes..nodes + samples]
            .iter()
            .map(|word| {
                if snapshot_second {
                    [word.values.x, word.values.y]
                } else {
                    [word.values.z, word.values.w]
                }
            }),
    );
    display.auxiliary.clear();
    display
        .auxiliary
        .extend(display.raw_state[nodes + samples..].iter().map(|word| {
            if snapshot_second {
                word.values.y
            } else {
                word.values.x
            }
        }));
    display.previous_auxiliary.clear();
    display
        .previous_auxiliary
        .extend(display.raw_state[nodes + samples..].iter().map(|word| {
            if snapshot_second {
                word.values.x
            } else {
                word.values.y
            }
        }));
}

fn receive_canonical_status(
    event: On<PacedReadbackComplete>,
    tags: Query<&CanonicalStatusReadback>,
) {
    let Ok(tag) = tags.get(event.entity) else {
        return;
    };
    let values: Vec<GpuCanonicalStatus> = event.to_shader_type();
    let Some(value) = values.first() else { return };
    let failure = value.words.y.max(value.words.x);
    tag.stats.failure.store(failure, Ordering::Relaxed);
    tag.stats.status.store(
        if failure == 0 {
            GPU_STATUS_READY
        } else {
            GPU_STATUS_FAILED
        },
        Ordering::Relaxed,
    );
}

fn receive_canonical_handoff_receipt(
    event: On<PacedReadbackComplete>,
    tags: Query<&CanonicalHandoffReceiptReadback>,
) {
    let Ok(tag) = tags.get(event.entity) else {
        return;
    };
    if tag.stats.completed.load(Ordering::Acquire) != 0 {
        return;
    }
    let values: Vec<GpuCanonicalTransferWord> = event.to_shader_type();
    let nodes = tag.node_count as usize;
    let integrated_end = 1 + nodes + tag.integrated_count as usize;
    if values.len() != integrated_end + tag.painted_count as usize
        || values[0].data.x != HANDOFF_RECEIPT_MAGIC
    {
        return;
    }
    let header = values[0].data;
    let packed_local_step = header.w;
    let word = |word: &GpuCanonicalTransferWord| GpuCanonicalStateWord {
        values: Vec4::from_array(word.data.to_array().map(f32::from_bits)),
    };
    *tag.stats.receipt.lock().unwrap() = Some(CanonicalGpuHandoffReceipt {
        primary: values[1..1 + nodes].iter().map(word).collect(),
        integrated: values[1 + nodes..integrated_end].iter().map(word).collect(),
        painted: values[integrated_end..].iter().map(word).collect(),
        accepted_slot: packed_local_step & 1,
    });
    tag.stats.failure.store(header.y, Ordering::Relaxed);
    tag.stats.snapshot_step.store(header.z, Ordering::Relaxed);
    tag.stats
        .snapshot_local_step
        .store(packed_local_step >> 1, Ordering::Relaxed);
    tag.stats.completed.store(1, Ordering::Release);
}

/// A handoff admitted: the generation, the snapshot step it starts from, and
/// the recorders' strides as the source generation ran them.
#[derive(Clone, Debug)]
struct HandedOver {
    generation: u64,
    snapshot_step: u64,
    strides: RecorderStrides,
}

fn settle_canonical_handoff(
    mut commands: Commands,
    mut assets: ResMut<Assets<ShaderBuffer>>,
    mut request: ResMut<CanonicalGpuRequest>,
    mut display: ResMut<CanonicalGpuDisplay>,
    recorders: Option<Res<WaveGpuRequest>>,
) {
    let completed = request
        .handoff
        .as_ref()
        .is_some_and(|handoff| handoff.stats.completed.load(Ordering::Acquire) != 0);
    if !completed {
        return;
    }
    let handoff = request.handoff.take().expect("checked pending handoff");
    commands.entity(handoff.receipt_entity).despawn();
    assets.remove(handoff.transfer.id());
    let failure = handoff.stats.failure.load(Ordering::Relaxed);
    if failure != 0 {
        for handle in handoff.target.owned() {
            assets.remove(handle.id());
        }
        request.handoff_outcome = CanonicalGpuHandoffOutcome::Rejected(failure);
        request.revision = request.revision.wrapping_add(1).max(1);
        return;
    }

    if let Some(old) = request.buffers.take() {
        for handle in old.owned() {
            assets.remove(handle.id());
        }
    }
    for entity in request.readback_entities.drain(..) {
        commands.entity(entity).despawn();
    }
    let generation = request.generation.wrapping_add(1).max(1);
    let snapshot_step = handoff.stats.snapshot_step.load(Ordering::Relaxed);
    let completed_steps = unwrap_steps(request.stats.completed_steps(), snapshot_step);
    let local_step = handoff.stats.snapshot_local_step.load(Ordering::Relaxed);
    let receipt = handoff
        .stats
        .receipt
        .lock()
        .unwrap()
        .take()
        .expect("completed GPU handoff has a receipt");
    let desired_steps = request.desired_steps.max(completed_steps);
    let stats = Arc::new(CanonicalGpuStats::default());
    stats
        .completed_steps
        .store(completed_steps, Ordering::Relaxed);
    stats.local_step.store(local_step, Ordering::Relaxed);
    stats.status.store(GPU_STATUS_READY, Ordering::Relaxed);
    let target = handoff.target;
    let target_node_count = target.node_count as usize;
    let target_sample_count = target.sample_count as usize;
    let state_entity = spawn_canonical_state_readback(
        &mut commands,
        &target,
        generation,
        request.continuous_full_state_readback,
    );
    let control_entity = commands
        .spawn((
            PacedReadback::buffer(target.control.clone()),
            CanonicalControlReadback {
                generation,
                stats: stats.clone(),
            },
        ))
        .id();
    let status_entity = commands
        .spawn((
            PacedReadback::buffer(target.status.clone()),
            CanonicalStatusReadback {
                stats: stats.clone(),
            },
        ))
        .id();
    // The recorders are still the source's here: the app sets them up for the
    // target after this, in its own pass.
    request.handed_over = Some(HandedOver {
        generation,
        snapshot_step: completed_steps,
        strides: recorders.map_or_else(RecorderStrides::default, |recorders| {
            recorders.recorder_strides()
        }),
    });
    request.generation = generation;
    request.revision = request.revision.wrapping_add(1).max(1);
    // Requests published while the GPU validated the transfer belong to the
    // target generation. The source remained live for display continuity;
    // target evolution now consumes the same small absolute-step backlog.
    request.desired_steps = desired_steps;
    request.buffers = Some(target);
    request.manifest = Some(handoff.manifest);
    request.stats = stats;
    request.readback_entities = vec![state_entity, control_entity, status_entity];
    request.status_readback_entity = Some(status_entity);
    request.snapshot = None;
    request.integrated_readback_entity = None;
    // Admission and the first target display state came from one GPU receipt.
    // Publish them together, after success, so the UI never waits through a
    // second map and can never observe a rejected candidate generation.
    begin_canonical_display_generation(&mut display, generation);
    display.node_count = target_node_count;
    display.sample_count = target_sample_count;
    display.raw_state_slot = receipt.accepted_slot;
    display.raw_state_completed_steps = completed_steps;
    display.raw_primary_slot = receipt.accepted_slot;
    display.raw_primary_step = completed_steps;
    display.raw_primary = receipt.primary;
    refresh_canonical_display(&mut display);
    // The field the device read from the same state, so the first target
    // frame paints it as read rather than reading the flux through the maps
    // on the host: 25 to 29 ms of the handoff's frame on the 86,979-node Kerr
    // slab in Chrome (2026-12-19).
    read_painted_field(
        &receipt.painted,
        paint_tag(receipt.accepted_slot, snapshot_step),
        &mut display.painted_field,
    );
    display.readbacks = display.readbacks.saturating_add(1);
    // Gate O: `r` from the same receipt, so the first target frame can paint
    // it rather than falling back to the field until a snapshot arrives.
    set_live_integrated(
        &mut display,
        &receipt.integrated,
        receipt.accepted_slot,
        completed_steps,
    );
    request.spawn_integrated_readback(&mut commands);
    request.handoff_outcome = CanonicalGpuHandoffOutcome::Accepted;
}

fn settle_canonical_live_event(
    mut assets: ResMut<Assets<ShaderBuffer>>,
    mut request: ResMut<CanonicalGpuRequest>,
) {
    let completed = request
        .live_event
        .as_ref()
        .is_some_and(|event| request.stats.processed_event() == event.serial);
    if !completed {
        return;
    }
    let event = request.live_event.take().expect("checked live event");
    assets.remove(event.upload.id());
    request.revision = request.revision.wrapping_add(1).max(1);
}

pub struct CanonicalWaveGpuPlugin;

impl Plugin for CanonicalWaveGpuPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<PacedReadbackPlugin>() {
            app.add_plugins(PacedReadbackPlugin);
        }
        embedded_asset!(app, "canonical_wave.wgsl");
        embedded_asset!(app, "canonical_transfer.wgsl");
        embedded_asset!(app, "canonical_transfer_runtime.wgsl");
        embedded_asset!(app, "canonical_transfer_energy.wgsl");
        embedded_asset!(app, "canonical_transfer_invariant.wgsl");
        app.init_resource::<CanonicalGpuRequest>()
            .init_resource::<CanonicalGpuDisplay>()
            .add_observer(receive_canonical_state)
            .add_observer(receive_canonical_control)
            .add_observer(receive_canonical_status)
            .add_observer(receive_canonical_handoff_receipt)
            .add_observer(receive_canonical_integrated)
            .add_systems(
                Update,
                (
                    settle_canonical_handoff,
                    settle_canonical_live_event,
                    receive_canonical_snapshot,
                ),
            )
            .add_plugins(ExtractResourcePlugin::<CanonicalGpuRequest>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<CanonicalSnapshotStaging>()
            .add_systems(
                RenderStartup,
                (
                    init_canonical_pipeline,
                    init_gpu_frame_timer,
                    init_drawn_pacing_trace,
                ),
            )
            .add_systems(
                Render,
                destroy_released_shader_buffers
                    .in_set(RenderSystems::PrepareAssets)
                    .before(prepare_assets::<GpuShaderBuffer>),
            )
            .add_systems(
                Render,
                (
                    mark_handed_over_ring_frames.before(prepare_canonical_bind_group),
                    prepare_canonical_bind_group,
                    prepare_canonical_handoff_bind_groups,
                    prepare_canonical_live_event_bind_group,
                )
                    .in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                RenderGraph,
                (
                    compute_canonical_wave,
                    compute_canonical_handoff.after(compute_canonical_wave),
                    copy_canonical_live.after(compute_canonical_handoff),
                    copy_canonical_snapshot.after(copy_canonical_live),
                    record_drawn_frame.after(copy_canonical_snapshot),
                )
                    .before(camera_driver),
            )
            .add_systems(
                RenderGraph,
                retire_canonical_steps.in_set(RenderGraphSystems::Finish),
            )
            .add_systems(
                Render,
                (
                    map_canonical_snapshot,
                    (collect_gpu_frame_timer, collect_drawn_pacing_trace).chain(),
                )
                    .in_set(RenderSystems::Cleanup),
            );
    }

    fn finish(&self, app: &mut App) {
        let limits = CanonicalGpuLimits::of_device(app.world());
        app.world_mut()
            .resource_mut::<CanonicalGpuRequest>()
            .set_limits(limits);
    }
}

/// Destroys the device buffer of each shader buffer Bevy is about to drop.
///
/// On the web wgpu does not destroy a buffer it drops, so its device memory
/// waits for the garbage collector: at 137k DOFs every handoff left the
/// retired generation's 240 MB there, and after an adaptation the GPU process
/// held 4.9 GiB at rest. A buffer is released only once its last handle is
/// gone, the render world's copy of the request's included, and every bind
/// group built from one is matched to its generation and revision before it
/// is used, so nothing encoded from now on names it. Work already submitted
/// keeps it until that work completes.
fn destroy_released_shader_buffers(
    extracted: Res<ExtractedAssets<GpuShaderBuffer>>,
    buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    for id in &extracted.removed {
        if let Some(buffer) = buffers.get(*id) {
            buffer.buffer.destroy();
        }
    }
}

/// The snapshot's staging and the solver's bind groups, for the `lifecycle`
/// fixture.
pub(crate) fn count_live(world: &World, counts: &mut crate::live_resources::RenderCounts) {
    if let Some(buffer) = world
        .get_resource::<CanonicalSnapshotStaging>()
        .and_then(|staging| staging.buffer.as_ref())
    {
        counts.snapshot_staging.add(buffer);
    }
    counts.bind_groups(
        "step",
        usize::from(world.contains_resource::<CanonicalBindGroup>()),
    );
    counts.bind_groups(
        "handoff",
        6 * usize::from(world.contains_resource::<CanonicalHandoffBindGroups>()),
    );
    counts.bind_groups(
        "live event",
        usize::from(world.contains_resource::<CanonicalLiveEventBindGroup>()),
    );
}

#[derive(Resource)]
struct CanonicalPipeline {
    layout: BindGroupLayoutDescriptor,
    start_loss: CachedComputePipelineId,
    kick_first: CachedComputePipelineId,
    boundary_prepare_first: CachedComputePipelineId,
    boundary_reduce_first: CachedComputePipelineId,
    boundary_sweep_modal: CachedComputePipelineId,
    boundary_finalize_first: CachedComputePipelineId,
    drift: CachedComputePipelineId,
    kick_second: CachedComputePipelineId,
    boundary_prepare_second: CachedComputePipelineId,
    boundary_reduce_second: CachedComputePipelineId,
    boundary_sweep_trace: CachedComputePipelineId,
    boundary_direct_trace: CachedComputePipelineId,
    boundary_finalize_second: CachedComputePipelineId,
    finish_loss_validate: CachedComputePipelineId,
    reduce_accounting: CachedComputePipelineId,
    stage_accounting: CachedComputePipelineId,
    commit_step: CachedComputePipelineId,
    event_begin: CachedComputePipelineId,
    event_simple_stage: CachedComputePipelineId,
    filter_first: CachedComputePipelineId,
    filter_second: CachedComputePipelineId,
    filter_finalize: CachedComputePipelineId,
    event_validate: CachedComputePipelineId,
    event_accept_tables: CachedComputePipelineId,
    commit_event: CachedComputePipelineId,
    rebase_clock_records: CachedComputePipelineId,
    commit_clock_rebase: CachedComputePipelineId,
    handoff_finalize: CachedComputePipelineId,
    handoff_reduce_prescribed: CachedComputePipelineId,
    handoff_clear_scratch: CachedComputePipelineId,
    handoff_commit: CachedComputePipelineId,
    /// Each side's store at the handoff, valued by its own generation.
    handoff_source_energy: CachedComputePipelineId,
    handoff_target_energy: CachedComputePipelineId,
    live_event_stage: CachedComputePipelineId,
    resident_filter_begin: CachedComputePipelineId,
    resident_filter_commit: CachedComputePipelineId,
    filter_temporal_gather: CachedComputePipelineId,
    filter_temporal_samples: CachedComputePipelineId,
    boundary_linearize_begin_first: CachedComputePipelineId,
    boundary_linearize_first: CachedComputePipelineId,
    boundary_linearize_begin_second: CachedComputePipelineId,
    boundary_linearize_second: CachedComputePipelineId,
    sample_secants_first: CachedComputePipelineId,
    sample_secants_second: CachedComputePipelineId,
    nonlinear_node_fields: CachedComputePipelineId,
    filter_temporal_sites: CachedComputePipelineId,
    fourth_order_samples: CachedComputePipelineId,
    fourth_order_nodes: CachedComputePipelineId,
    fourth_order_rates_first: CachedComputePipelineId,
    fourth_order_rates_second: CachedComputePipelineId,
    fourth_order_tangents_first: CachedComputePipelineId,
    fourth_order_tangents_second: CachedComputePipelineId,
    fourth_order_fields: CachedComputePipelineId,
    short_wave_fields_first: CachedComputePipelineId,
    short_wave_stresses_first: CachedComputePipelineId,
    short_wave_fields_second: CachedComputePipelineId,
    short_wave_stresses_second: CachedComputePipelineId,
    short_wave_predict: CachedComputePipelineId,
    short_wave_apply_second: CachedComputePipelineId,
    wall_rate_modes: CachedComputePipelineId,
    wall_rate_trace: CachedComputePipelineId,
    wall_acceleration_modes: CachedComputePipelineId,
    wall_acceleration_trace: CachedComputePipelineId,
    boundary_trapezoid_pins: CachedComputePipelineId,
    boundary_wall_field_first: CachedComputePipelineId,
    boundary_wall_field_second: CachedComputePipelineId,
    kick_wall_rate_modes: CachedComputePipelineId,
    kick_wall_rate_trace: CachedComputePipelineId,
    paint_node_fields: CachedComputePipelineId,
}

#[derive(Resource)]
struct CanonicalTransferPipeline {
    map_layout: BindGroupLayoutDescriptor,
    runtime_layout: BindGroupLayoutDescriptor,
    energy_layout: BindGroupLayoutDescriptor,
    invariant_layout: BindGroupLayoutDescriptor,
    transfer_runtime: CachedComputePipelineId,
    /// The new generation's control, written after `transfer_runtime` has
    /// read the candidate's clock origin in every workgroup.
    transfer_clock: CachedComputePipelineId,
    transfer_primary: CachedComputePipelineId,
    transfer_vector: CachedComputePipelineId,
    transfer_gap: CachedComputePipelineId,
    transfer_outgoing: CachedComputePipelineId,
    transfer_integrated: CachedComputePipelineId,
    reduce_density: CachedComputePipelineId,
    reduce_components: CachedComputePipelineId,
    correct_primary: CachedComputePipelineId,
    reduce_auxiliary_energy: CachedComputePipelineId,
    account_handoff: CachedComputePipelineId,
    /// Gate O: `b` rebuilt about the target's `r`, the invariant carried.
    transfer_invariant: CachedComputePipelineId,
}

fn init_canonical_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "canonical wave buffers",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<GpuCanonicalStatus>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalSample>>(false),
                storage_buffer::<Vec<GpuCanonicalTableWord>>(false),
                storage_buffer::<Vec<GpuCanonicalScratchWord>>(false),
                storage_buffer::<Vec<GpuCanonicalTableWord>>(false),
            ),
        ),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "canonical_wave.wgsl");
    let queue = |entry: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(Cow::Owned(format!("canonical wave {entry}"))),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(Cow::Borrowed(entry)),
            ..default()
        })
    };
    let start_loss = queue("start_loss");
    let kick_first = queue("kick_first");
    let boundary_prepare_first = queue("boundary_prepare_first");
    let boundary_reduce_first = queue("boundary_reduce_first");
    let boundary_sweep_modal = queue("boundary_sweep_modal_pass");
    let boundary_finalize_first = queue("boundary_finalize_first");
    let drift = queue("drift");
    let kick_second = queue("kick_second");
    let boundary_prepare_second = queue("boundary_prepare_second");
    let boundary_reduce_second = queue("boundary_reduce_second");
    let boundary_sweep_trace = queue("boundary_sweep_trace_pass");
    let boundary_direct_trace = queue("boundary_direct_trace_pass");
    let boundary_finalize_second = queue("boundary_finalize_second");
    let finish_loss_validate = queue("finish_loss_validate");
    let reduce_accounting = queue("reduce_accounting");
    let stage_accounting = queue("stage_accounting");
    let commit_step = queue("commit_step");
    let event_begin = queue("event_begin");
    let event_simple_stage = queue("event_simple_stage");
    let filter_first = queue("filter_first");
    let filter_second = queue("filter_second");
    let filter_finalize = queue("filter_finalize");
    let event_validate = queue("event_validate");
    let event_accept_tables = queue("event_accept_tables");
    let commit_event = queue("commit_event");
    let rebase_clock_records = queue("rebase_clock_records");
    let commit_clock_rebase = queue("commit_clock_rebase");
    let handoff_finalize = queue("handoff_finalize");
    let handoff_reduce_prescribed = queue("handoff_reduce_prescribed");
    let handoff_clear_scratch = queue("handoff_clear_scratch");
    let handoff_commit = queue("handoff_commit");
    let handoff_source_energy = queue("handoff_source_energy");
    let handoff_target_energy = queue("handoff_target_energy");
    let live_event_stage = queue("live_event_stage");
    let resident_filter_begin = queue("resident_filter_begin");
    let resident_filter_commit = queue("resident_filter_commit");
    let filter_temporal_gather = queue("filter_temporal_gather");
    let filter_temporal_samples = queue("filter_temporal_samples");
    let boundary_linearize_begin_first = queue("boundary_linearize_begin_first");
    let boundary_linearize_first = queue("boundary_linearize_first");
    let boundary_linearize_begin_second = queue("boundary_linearize_begin_second");
    let boundary_linearize_second = queue("boundary_linearize_second");
    let sample_secants_first = queue("sample_secants_first");
    let sample_secants_second = queue("sample_secants_second");
    let nonlinear_node_fields = queue("nonlinear_node_fields");
    let filter_temporal_sites = queue("filter_temporal_sites");
    let fourth_order_samples = queue("fourth_order_samples");
    let fourth_order_nodes = queue("fourth_order_nodes");
    let fourth_order_rates_first = queue("fourth_order_rates_first");
    let fourth_order_rates_second = queue("fourth_order_rates_second");
    let fourth_order_tangents_first = queue("fourth_order_tangents_first");
    let fourth_order_tangents_second = queue("fourth_order_tangents_second");
    let fourth_order_fields = queue("fourth_order_fields");
    let short_wave_fields_first = queue("short_wave_fields_first");
    let short_wave_stresses_first = queue("short_wave_stresses_first");
    let short_wave_fields_second = queue("short_wave_fields_second");
    let short_wave_stresses_second = queue("short_wave_stresses_second");
    let short_wave_predict = queue("short_wave_predict");
    let short_wave_apply_second = queue("short_wave_apply_second");
    let wall_rate_modes = queue("wall_rate_modes_pass");
    let wall_rate_trace = queue("wall_rate_trace_pass");
    let wall_acceleration_modes = queue("wall_acceleration_modes_pass");
    let wall_acceleration_trace = queue("wall_acceleration_trace_pass");
    let boundary_trapezoid_pins = queue("boundary_trapezoid_pins");
    let boundary_wall_field_first = queue("boundary_wall_field_first");
    let boundary_wall_field_second = queue("boundary_wall_field_second");
    let kick_wall_rate_modes = queue("kick_wall_rate_modes_pass");
    let kick_wall_rate_trace = queue("kick_wall_rate_trace_pass");
    let paint_node_fields = queue("paint_node_fields");
    commands.insert_resource(CanonicalPipeline {
        layout,
        start_loss,
        kick_first,
        boundary_prepare_first,
        boundary_reduce_first,
        boundary_sweep_modal,
        boundary_finalize_first,
        drift,
        kick_second,
        boundary_prepare_second,
        boundary_reduce_second,
        boundary_sweep_trace,
        boundary_direct_trace,
        boundary_finalize_second,
        finish_loss_validate,
        reduce_accounting,
        stage_accounting,
        commit_step,
        event_begin,
        event_simple_stage,
        filter_first,
        filter_second,
        filter_finalize,
        event_validate,
        event_accept_tables,
        commit_event,
        rebase_clock_records,
        commit_clock_rebase,
        handoff_finalize,
        handoff_reduce_prescribed,
        handoff_clear_scratch,
        handoff_commit,
        handoff_source_energy,
        handoff_target_energy,
        live_event_stage,
        resident_filter_begin,
        resident_filter_commit,
        filter_temporal_gather,
        filter_temporal_samples,
        boundary_linearize_begin_first,
        boundary_linearize_first,
        boundary_linearize_begin_second,
        boundary_linearize_second,
        sample_secants_first,
        sample_secants_second,
        nonlinear_node_fields,
        filter_temporal_sites,
        fourth_order_samples,
        fourth_order_nodes,
        fourth_order_rates_first,
        fourth_order_rates_second,
        fourth_order_tangents_first,
        fourth_order_tangents_second,
        fourth_order_fields,
        short_wave_fields_first,
        short_wave_stresses_first,
        short_wave_fields_second,
        short_wave_stresses_second,
        short_wave_predict,
        short_wave_apply_second,
        wall_rate_modes,
        wall_rate_trace,
        wall_acceleration_modes,
        wall_acceleration_trace,
        boundary_trapezoid_pins,
        boundary_wall_field_first,
        boundary_wall_field_second,
        kick_wall_rate_modes,
        kick_wall_rate_trace,
        paint_node_fields,
    });

    let map_layout = BindGroupLayoutDescriptor::new(
        "canonical latest-state transfer buffers",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<GpuCanonicalStatus>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalTransferWord>>(false),
                storage_buffer::<Vec<GpuCanonicalScratchWord>>(false),
            ),
        ),
    );
    let runtime_layout = BindGroupLayoutDescriptor::new(
        "canonical runtime transfer buffers",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalTableWord>>(false),
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<GpuCanonicalStatus>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalTableWord>>(false),
                storage_buffer::<Vec<GpuCanonicalTransferWord>>(false),
            ),
        ),
    );
    let energy_layout = BindGroupLayoutDescriptor::new(
        "canonical handoff energy buffers",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalSample>>(false),
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalNode>>(false),
                storage_buffer::<Vec<GpuCanonicalSample>>(false),
            ),
        ),
    );
    // Both generations' samples beside the transfer table: `ηC r` on either
    // side needs the curl coefficients, which no other layout reaches.
    let invariant_layout = BindGroupLayoutDescriptor::new(
        "canonical handoff invariant buffers",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalSample>>(false),
                storage_buffer::<GpuCanonicalControl>(false),
                storage_buffer::<GpuCanonicalStatus>(false),
                storage_buffer::<Vec<GpuCanonicalStateWord>>(false),
                storage_buffer::<Vec<GpuCanonicalSample>>(false),
                storage_buffer::<Vec<GpuCanonicalTransferWord>>(false),
            ),
        ),
    );
    let invariant_shader =
        load_embedded_asset!(asset_server.as_ref(), "canonical_transfer_invariant.wgsl");
    let transfer_shader = load_embedded_asset!(asset_server.as_ref(), "canonical_transfer.wgsl");
    let runtime_shader =
        load_embedded_asset!(asset_server.as_ref(), "canonical_transfer_runtime.wgsl");
    let energy_shader =
        load_embedded_asset!(asset_server.as_ref(), "canonical_transfer_energy.wgsl");
    let queue_transfer = |label: &'static str,
                          entry: &'static str,
                          layout: BindGroupLayoutDescriptor,
                          shader: Handle<Shader>| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(Cow::Borrowed(label)),
            layout: vec![layout],
            shader,
            entry_point: Some(Cow::Borrowed(entry)),
            ..default()
        })
    };
    commands.insert_resource(CanonicalTransferPipeline {
        map_layout: map_layout.clone(),
        runtime_layout: runtime_layout.clone(),
        energy_layout: energy_layout.clone(),
        invariant_layout: invariant_layout.clone(),
        transfer_runtime: queue_transfer(
            "canonical transfer runtime",
            "transfer_runtime",
            runtime_layout.clone(),
            runtime_shader.clone(),
        ),
        transfer_clock: queue_transfer(
            "canonical transfer clock",
            "transfer_clock",
            runtime_layout,
            runtime_shader,
        ),
        transfer_primary: queue_transfer(
            "canonical transfer Q",
            "transfer_primary",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        transfer_vector: queue_transfer(
            "canonical transfer b",
            "transfer_vector",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        transfer_gap: queue_transfer(
            "canonical transfer gap history",
            "transfer_gap",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        transfer_outgoing: queue_transfer(
            "canonical transfer outgoing history",
            "transfer_outgoing",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        transfer_integrated: queue_transfer(
            "canonical transfer integrated field",
            "transfer_integrated",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        reduce_density: queue_transfer(
            "canonical transfer density reduction",
            "reduce_density",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        reduce_components: queue_transfer(
            "canonical transfer component reduction",
            "reduce_components",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        correct_primary: queue_transfer(
            "canonical transfer Q correction",
            "correct_primary",
            map_layout.clone(),
            transfer_shader.clone(),
        ),
        reduce_auxiliary_energy: queue_transfer(
            "canonical transfer auxiliary energy",
            "reduce_auxiliary_energy",
            map_layout,
            transfer_shader,
        ),
        account_handoff: queue_transfer(
            "canonical transfer energy accounting",
            "account_handoff",
            energy_layout,
            energy_shader,
        ),
        transfer_invariant: queue_transfer(
            "canonical transfer oscillator flux",
            "transfer_invariant",
            invariant_layout,
            invariant_shader,
        ),
    });
}

#[derive(Resource)]
struct CanonicalBindGroup {
    generation: u64,
    revision: u64,
    cleared_failures: u32,
    encoded_steps: u64,
    encoded_local_step: u32,
    encoded_event: bool,
    encoded_live_event: u32,
    /// Whether this group has read the painted field since it was made: a
    /// frame that steps nothing and applies no event reads it only then.
    painted: bool,
    bind_group: BindGroup,
}

#[derive(Resource)]
struct CanonicalHandoffBindGroups {
    revision: u64,
    encoded: bool,
    map: BindGroup,
    runtime: BindGroup,
    energy: BindGroup,
    invariant: BindGroup,
    target: BindGroup,
    /// The running generation's own group, for valuing what it hands over.
    source: BindGroup,
}

#[derive(Resource)]
struct CanonicalLiveEventBindGroup {
    revision: u64,
    bind_group: BindGroup,
}

fn prepare_canonical_bind_group(
    mut commands: Commands,
    request: Option<Res<CanonicalGpuRequest>>,
    existing: Option<Res<CanonicalBindGroup>>,
    pipeline: Res<CanonicalPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    let Some(request) = request else { return };
    let Some(handles) = request.buffers.as_ref() else {
        commands.remove_resource::<CanonicalBindGroup>();
        return;
    };
    if existing.as_ref().is_some_and(|group| {
        group.generation == request.generation && group.revision == request.revision
    }) {
        return;
    }
    let buffers = handles
        .all()
        .into_iter()
        .map(|handle| gpu_buffers.get(handle))
        .collect::<Option<Vec<_>>>();
    let Some(buffers) = buffers else { return };
    let bind_group = render_device.create_bind_group(
        Some("canonical wave bind group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::sequential((
            buffers[0].buffer.as_entire_buffer_binding(),
            buffers[1].buffer.as_entire_buffer_binding(),
            buffers[2].buffer.as_entire_buffer_binding(),
            buffers[3].buffer.as_entire_buffer_binding(),
            buffers[4].buffer.as_entire_buffer_binding(),
            buffers[5].buffer.as_entire_buffer_binding(),
            buffers[6].buffer.as_entire_buffer_binding(),
            buffers[7].buffer.as_entire_buffer_binding(),
        )),
    );
    // A revision within one generation carries the encoded clock across, since
    // steps are in flight. A cleared failure does not: what was encoded after
    // the failure never committed. A live event is encoded again from the
    // serial processed: carried forward as sent, an event the stopped device
    // never answered was waited for for good, a source patch holding every
    // edit and Reset behind it (RT-3 of the 2026-10-20 review). Since C8.2
    // the latch answers one, refused, so its own serial is the one processed
    // unless the clear comes before the answer is read.
    let (encoded_steps, encoded_local_step, encoded_event, encoded_live_event) = existing
        .as_ref()
        .filter(|group| group.generation == request.generation)
        .map(|group| {
            if group.cleared_failures == request.cleared_failures {
                (
                    group.encoded_steps,
                    group.encoded_local_step,
                    group.encoded_event,
                    group.encoded_live_event,
                )
            } else {
                (
                    request.stats.completed_steps(),
                    request.stats.local_step(),
                    group.encoded_event,
                    request.stats.processed_event(),
                )
            }
        })
        .map_or(
            (
                request.stats.completed_steps(),
                request.stats.local_step(),
                false,
                request.stats.processed_event(),
            ),
            |encoded| encoded,
        );
    commands.insert_resource(CanonicalBindGroup {
        generation: request.generation,
        revision: request.revision,
        cleared_failures: request.cleared_failures,
        encoded_steps,
        encoded_local_step,
        encoded_event,
        encoded_live_event,
        painted: false,
        bind_group,
    });
}

/// Starts the GPU frame timer where the device has timestamp queries.
fn init_gpu_frame_timer(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if let Some(timer) = GpuFrameTimer::new(&device, &queue) {
        commands.insert_resource(timer);
    } else {
        info!("no GPU frame times: the device has no timestamp queries");
    }
}

/// Takes in the GPU frame times that have mapped, once the frame is submitted.
fn collect_gpu_frame_timer(
    timer: Option<ResMut<GpuFrameTimer>>,
    request: Option<Res<CanonicalGpuRequest>>,
) {
    if let (Some(mut timer), Some(request)) = (timer, request) {
        timer.collect(&request.gpu_frames);
    }
}

/// Opens the drawn pacing trace when `FUNFERN_PACING_TRACE` names a file.
fn init_drawn_pacing_trace(mut commands: Commands) {
    if let Some(trace) = DrawnPacingTrace::from_environment() {
        commands.insert_resource(trace);
    }
}

/// Records what this frame draws: the encoded step count once the solver and
/// any handoff have encoded, since the drawing that follows samples it.
fn record_drawn_frame(
    trace: Option<ResMut<DrawnPacingTrace>>,
    timer: Option<Res<GpuFrameTimer>>,
    request: Option<Res<CanonicalGpuRequest>>,
    group: Option<Res<CanonicalBindGroup>>,
) {
    let Some(mut trace) = trace else { return };
    let Some(request) = request else { return };
    trace.record(
        DrawnFrame {
            generation: group.as_ref().map_or(0, |group| group.generation),
            drawn_step: group.as_ref().map_or(0, |group| group.encoded_steps),
            requested: request.desired_steps,
            completed: request.stats.completed_steps(),
            note: request.pacing_note,
            ..default()
        },
        timer
            .filter(|timer| timer.timed())
            .map(|timer| timer.frame()),
    );
}

/// Takes in the trace's GPU times and writes what is complete, once the frame
/// is submitted.
fn collect_drawn_pacing_trace(
    trace: Option<ResMut<DrawnPacingTrace>>,
    request: Option<Res<CanonicalGpuRequest>>,
) {
    if let Some(mut trace) = trace {
        trace.collect(request.as_ref().map(|request| &request.gpu_frames));
    }
}

/// Asks the queue to report when everything submitted so far has executed, and
/// credits that to the generation the steps were encoded for. It runs after the
/// frame's submission, so the steps it names are all in flight. Each generation
/// has its own stats, so a report that arrives after a handoff lands on the
/// retired generation's counter and paces nothing.
fn retire_canonical_steps(
    request: Option<Res<CanonicalGpuRequest>>,
    group: Option<Res<CanonicalBindGroup>>,
    queue: Res<RenderQueue>,
    mut registered: Local<(u64, u64)>,
) {
    let (Some(request), Some(group)) = (request, group) else {
        return;
    };
    if group.generation != request.generation {
        return;
    }
    let mark = (group.generation, group.encoded_steps);
    if *registered == mark {
        return;
    }
    *registered = mark;
    let stats = request.stats.clone();
    let steps = group.encoded_steps;
    queue.on_submitted_work_done(move || stats.retire(steps));
}

#[allow(clippy::too_many_arguments)]
fn prepare_canonical_handoff_bind_groups(
    mut commands: Commands,
    request: Option<Res<CanonicalGpuRequest>>,
    existing: Option<Res<CanonicalHandoffBindGroups>>,
    canonical_pipeline: Res<CanonicalPipeline>,
    transfer_pipeline: Res<CanonicalTransferPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    let Some(request) = request else { return };
    let (Some(source), Some(handoff)) = (request.buffers.as_ref(), request.handoff.as_ref()) else {
        commands.remove_resource::<CanonicalHandoffBindGroups>();
        return;
    };
    if existing
        .as_ref()
        .is_some_and(|groups| groups.revision == request.revision)
    {
        return;
    }
    let target = &handoff.target;
    let get = |handle: &Handle<ShaderBuffer>| gpu_buffers.get(handle);
    let (
        Some(old_control),
        Some(old_state),
        Some(old_nodes),
        Some(old_samples),
        Some(old_tables),
        Some(old_status),
        Some(old_scratch),
        Some(old_boundary),
        Some(new_control),
        Some(new_status),
        Some(new_state),
        Some(new_nodes),
        Some(new_samples),
        Some(new_tables),
        Some(new_scratch),
        Some(new_boundary),
        Some(transfer),
    ) = (
        get(&source.control),
        get(&source.state),
        get(&source.nodes),
        get(&source.samples),
        get(&source.tables),
        get(&source.status),
        get(&source.scratch),
        get(&source.boundary),
        get(&target.control),
        get(&target.status),
        get(&target.state),
        get(&target.nodes),
        get(&target.samples),
        get(&target.tables),
        get(&target.scratch),
        get(&target.boundary),
        get(&handoff.transfer),
    )
    else {
        return;
    };
    let map = render_device.create_bind_group(
        Some("canonical latest-state transfer bind group"),
        &pipeline_cache.get_bind_group_layout(&transfer_pipeline.map_layout),
        &BindGroupEntries::sequential((
            old_control.buffer.as_entire_buffer_binding(),
            old_state.buffer.as_entire_buffer_binding(),
            new_control.buffer.as_entire_buffer_binding(),
            new_status.buffer.as_entire_buffer_binding(),
            new_state.buffer.as_entire_buffer_binding(),
            new_nodes.buffer.as_entire_buffer_binding(),
            transfer.buffer.as_entire_buffer_binding(),
            new_scratch.buffer.as_entire_buffer_binding(),
        )),
    );
    let runtime = render_device.create_bind_group(
        Some("canonical runtime transfer bind group"),
        &pipeline_cache.get_bind_group_layout(&transfer_pipeline.runtime_layout),
        &BindGroupEntries::sequential((
            old_control.buffer.as_entire_buffer_binding(),
            old_nodes.buffer.as_entire_buffer_binding(),
            old_tables.buffer.as_entire_buffer_binding(),
            new_control.buffer.as_entire_buffer_binding(),
            new_status.buffer.as_entire_buffer_binding(),
            new_nodes.buffer.as_entire_buffer_binding(),
            new_tables.buffer.as_entire_buffer_binding(),
            transfer.buffer.as_entire_buffer_binding(),
        )),
    );
    let energy = render_device.create_bind_group(
        Some("canonical handoff energy bind group"),
        &pipeline_cache.get_bind_group_layout(&transfer_pipeline.energy_layout),
        &BindGroupEntries::sequential((
            old_control.buffer.as_entire_buffer_binding(),
            old_state.buffer.as_entire_buffer_binding(),
            old_nodes.buffer.as_entire_buffer_binding(),
            old_samples.buffer.as_entire_buffer_binding(),
            new_control.buffer.as_entire_buffer_binding(),
            new_state.buffer.as_entire_buffer_binding(),
            new_nodes.buffer.as_entire_buffer_binding(),
            new_samples.buffer.as_entire_buffer_binding(),
        )),
    );
    let invariant = render_device.create_bind_group(
        Some("canonical handoff invariant bind group"),
        &pipeline_cache.get_bind_group_layout(&transfer_pipeline.invariant_layout),
        &BindGroupEntries::sequential((
            old_control.buffer.as_entire_buffer_binding(),
            old_state.buffer.as_entire_buffer_binding(),
            old_samples.buffer.as_entire_buffer_binding(),
            new_control.buffer.as_entire_buffer_binding(),
            new_status.buffer.as_entire_buffer_binding(),
            new_state.buffer.as_entire_buffer_binding(),
            new_samples.buffer.as_entire_buffer_binding(),
            transfer.buffer.as_entire_buffer_binding(),
        )),
    );
    let target_group = render_device.create_bind_group(
        Some("canonical handoff target bind group"),
        &pipeline_cache.get_bind_group_layout(&canonical_pipeline.layout),
        &BindGroupEntries::sequential((
            new_control.buffer.as_entire_buffer_binding(),
            new_status.buffer.as_entire_buffer_binding(),
            new_state.buffer.as_entire_buffer_binding(),
            new_nodes.buffer.as_entire_buffer_binding(),
            new_samples.buffer.as_entire_buffer_binding(),
            new_tables.buffer.as_entire_buffer_binding(),
            new_scratch.buffer.as_entire_buffer_binding(),
            new_boundary.buffer.as_entire_buffer_binding(),
        )),
    );
    let source_group = render_device.create_bind_group(
        Some("canonical handoff source bind group"),
        &pipeline_cache.get_bind_group_layout(&canonical_pipeline.layout),
        &BindGroupEntries::sequential((
            old_control.buffer.as_entire_buffer_binding(),
            old_status.buffer.as_entire_buffer_binding(),
            old_state.buffer.as_entire_buffer_binding(),
            old_nodes.buffer.as_entire_buffer_binding(),
            old_samples.buffer.as_entire_buffer_binding(),
            old_tables.buffer.as_entire_buffer_binding(),
            old_scratch.buffer.as_entire_buffer_binding(),
            old_boundary.buffer.as_entire_buffer_binding(),
        )),
    );
    // Rebuilt within one handoff, by a revision bump, the groups take over
    // whether its transfer was encoded: the transfer runs once. Rebuilt as
    // not encoded, it ran again against a map whose header the first run had
    // overwritten with its receipt, and the target latched a layout failure
    // or refused the handoff (RT-4 of the 2026-10-20 review).
    commands.insert_resource(CanonicalHandoffBindGroups {
        revision: request.revision,
        encoded: handoff.stats.submitted.load(Ordering::Acquire) != 0,
        map,
        runtime,
        energy,
        invariant,
        target: target_group,
        source: source_group,
    });
}

fn prepare_canonical_live_event_bind_group(
    mut commands: Commands,
    request: Option<Res<CanonicalGpuRequest>>,
    existing: Option<Res<CanonicalLiveEventBindGroup>>,
    pipeline: Res<CanonicalPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    let Some(request) = request else { return };
    let (Some(handles), Some(event)) = (request.buffers.as_ref(), request.live_event.as_ref())
    else {
        commands.remove_resource::<CanonicalLiveEventBindGroup>();
        return;
    };
    if existing
        .as_ref()
        .is_some_and(|group| group.revision == request.revision)
    {
        return;
    }
    let canonical = handles
        .all()
        .into_iter()
        .take(7)
        .map(|handle| gpu_buffers.get(handle))
        .collect::<Option<Vec<_>>>();
    let (Some(canonical), Some(upload)) = (canonical, gpu_buffers.get(&event.upload)) else {
        return;
    };
    let bind_group = render_device.create_bind_group(
        Some("canonical live event bind group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::sequential((
            canonical[0].buffer.as_entire_buffer_binding(),
            canonical[1].buffer.as_entire_buffer_binding(),
            canonical[2].buffer.as_entire_buffer_binding(),
            canonical[3].buffer.as_entire_buffer_binding(),
            canonical[4].buffer.as_entire_buffer_binding(),
            canonical[5].buffer.as_entire_buffer_binding(),
            canonical[6].buffer.as_entire_buffer_binding(),
            upload.buffer.as_entire_buffer_binding(),
        )),
    );
    commands.insert_resource(CanonicalLiveEventBindGroup {
        revision: request.revision,
        bind_group,
    });
}

/// The trace solve between a kick's reduce and finalize: the packed inverse in
/// one pass when the generation has one, or the sweeps.
fn encode_trace_solve(
    pass: &mut bevy::render::render_resource::ComputePass,
    pipelines: &[&bevy::render::render_resource::ComputePipeline],
    handles: &CanonicalGpuBufferHandles,
) {
    if handles.trace_direct {
        pass.set_pipeline(pipelines[31]);
        pass.dispatch_workgroups(handles.trace_count, 1, 1);
        return;
    }
    for _ in 0..handles.trace_sweeps {
        pass.set_pipeline(pipelines[4]);
        pass.dispatch_workgroups(handles.trace_count, 1, 1);
        pass.set_pipeline(pipelines[30]);
        pass.dispatch_workgroups(handles.trace_count, 1, 1);
    }
}

/// One kick's boundary stages: prepare, reduce, the trace solve and finalize.
///
/// One pair of dispatches per sweep. The barrier a pass needs between its two
/// reductions is the one between dispatches, and going through it keeps each
/// half as wide as the boundary is. A fixed generation applies its inverse
/// instead, in one pass. A nonlinear wall wraps prepare, reduce and the solve
/// in a fixed budget of Newton linearizations; its finalize rejects a kick
/// whose last step has not settled.
/// The paired grid filter's passes, between an event's begin and its commit.
/// A time-driven generation first freezes every site's map at the event
/// instant, then takes two more sparse passes than a fixed one.
fn encode_grid_filter(
    pass: &mut bevy::render::render_resource::ComputePass,
    pipelines: &[&bevy::render::render_resource::ComputePipeline],
    handles: &CanonicalGpuBufferHandles,
) {
    let workgroups = |count: u32| count.div_ceil(CANONICAL_GPU_WORKGROUP_SIZE).max(1);
    let temporal = handles.temporal;
    if temporal {
        pass.set_pipeline(pipelines[39]);
        pass.dispatch_workgroups(workgroups(handles.node_count + handles.sample_count), 1, 1);
    }
    pass.set_pipeline(pipelines[16]);
    pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
    pass.set_pipeline(pipelines[17]);
    pass.dispatch_workgroups(
        workgroups(if temporal {
            handles.sample_count
        } else {
            handles.node_count
        }),
        1,
        1,
    );
    if temporal {
        pass.set_pipeline(pipelines[28]);
        pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        pass.set_pipeline(pipelines[29]);
        pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
    }
    pass.set_pipeline(pipelines[18]);
    pass.dispatch_workgroups(workgroups(handles.state_count), 1, 1);
    pass.set_pipeline(pipelines[19]);
    pass.dispatch_workgroups(1, 1, 1);
}

fn encode_boundary_kick(
    pass: &mut bevy::render::render_resource::ComputePass,
    pipelines: &[&bevy::render::render_resource::ComputePipeline],
    handles: &CanonicalGpuBufferHandles,
    second: bool,
) {
    let (prepare, reduce, finalize, begin, linearize) = if second {
        (8, 9, 10, 34, 35)
    } else {
        (2, 3, 5, 32, 33)
    };
    let solves = if handles.nonlinear_trace {
        NONLINEAR_TRACE_SOLVES
    } else {
        1
    };
    for solve in 0..solves {
        if handles.nonlinear_trace {
            pass.set_pipeline(pipelines[if solve == 0 { begin } else { linearize }]);
            pass.dispatch_workgroups(
                handles
                    .trace_count
                    .div_ceil(CANONICAL_GPU_WORKGROUP_SIZE)
                    .max(1),
                1,
                1,
            );
        }
        pass.set_pipeline(pipelines[prepare]);
        pass.dispatch_workgroups(handles.trace_count, 1, 1);
        pass.set_pipeline(pipelines[reduce]);
        pass.dispatch_workgroups(handles.trace_count, 1, 1);
        encode_trace_solve(pass, pipelines, handles);
    }
    pass.set_pipeline(pipelines[finalize]);
    pass.dispatch_workgroups(handles.trace_count, 1, 1);
}

/// A time-series recorder as the step dispatch sees it: whether it is set up,
/// the generation and revision its bind group was built for, the revision it
/// records, and whether its pipelines have compiled.
#[derive(Clone, Copy, Debug)]
struct RecorderReadiness {
    configured: bool,
    group: Option<(u64, u64)>,
    revision: u64,
    pipelines: PipelineReadiness,
}

/// What a recorder's pipelines come to for the steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipelineReadiness {
    Compiled,
    /// Queued, being created, or waiting on a shader Bevy has yet to load,
    /// which it retries.
    Compiling,
    /// Failed for good: a shader that does not process or a module the device
    /// refuses. Waited for, it held every step forever, the solver at 0
    /// steps/s with nothing said (PR-11 of the 2026-10-20 review).
    Failed,
}

impl PipelineReadiness {
    fn of(state: &CachedPipelineState) -> Self {
        use bevy::shader::ShaderCacheError;
        match state {
            CachedPipelineState::Ok(_) => Self::Compiled,
            CachedPipelineState::Queued
            | CachedPipelineState::Creating(_)
            | CachedPipelineState::Err(
                ShaderCacheError::ShaderNotLoaded(_)
                | ShaderCacheError::ShaderImportNotYetAvailable,
            ) => Self::Compiling,
            CachedPipelineState::Err(_) => Self::Failed,
        }
    }

    /// What several pipelines that run together come to: failed if any is,
    /// compiling if any still is.
    fn all(readiness: impl IntoIterator<Item = Self>) -> Self {
        readiness
            .into_iter()
            .fold(Self::Compiled, |all, one| match (all, one) {
                (Self::Failed, _) | (_, Self::Failed) => Self::Failed,
                (Self::Compiling, _) | (_, Self::Compiling) => Self::Compiling,
                _ => Self::Compiled,
            })
    }
}

/// Whether this frame's steps wait for a recorder. One set up and bound for
/// the running generation records every step it is due on, so the steps wait
/// for its pipelines as they wait for their own: Bevy compiles them in the
/// background, and on lavapipe the first steps ran while the point
/// recorder's was still compiling, its trace starting at step 8 or 14 with
/// nothing said. A recorder with no group for the running generation holds
/// them until it has one: the app's pass and the asset events are not
/// ordered, so the stencils of a generation that has just taken over reach
/// the render world a frame late, and its first steps, 48 at 120 Hz behind a
/// backlog, ran unrecorded (PR-9 of the 2026-10-20 review). A recorder whose
/// group is of another revision of this generation does not hold them: a
/// dragged probe makes a revision a frame, and its group comes a frame later.
/// A recorder whose pipelines failed for good holds nothing either: it
/// records nothing, the steps go on without it, and the failure is reported
/// (`recorders_failed`).
fn steps_wait_for_recorders(generation: u64, recorders: &[RecorderReadiness]) -> bool {
    recorders.iter().any(|recorder| {
        recorder.configured
            && match recorder.group {
                Some((bound, revision)) if bound == generation => {
                    revision == recorder.revision
                        && recorder.pipelines == PipelineReadiness::Compiling
                }
                _ => recorder.pipelines != PipelineReadiness::Failed,
            }
    })
}

/// Whether a recorder set up has pipelines that failed for good.
fn recorders_failed(recorders: &[RecorderReadiness]) -> bool {
    recorders
        .iter()
        .any(|recorder| recorder.configured && recorder.pipelines == PipelineReadiness::Failed)
}

/// The rings a handoff keeps hold, in the frames of the steps the source ran
/// past the snapshot while the handoff waited for admission, samples of the
/// trajectory the target discards. The target restarts at the snapshot and
/// writes those frames again only as it gets there, and in between the host
/// read them as the target's (PR-5 of the 2026-10-20 review). Before the
/// target's first step, while the source's group still says how far it ran,
/// they are marked unrecorded: a sample with a NaN stamp is one the host
/// leaves out. Written again on a frame the target's group is not ready yet,
/// they are still the source's.
fn mark_handed_over_ring_frames(
    request: Option<Res<CanonicalGpuRequest>>,
    group: Option<Res<CanonicalBindGroup>>,
    recorders: Option<Res<WaveGpuRequest>>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
    queue: Res<RenderQueue>,
) {
    let (Some(request), Some(group), Some(recorders)) = (request, group, recorders) else {
        return;
    };
    let Some(handed_over) = request
        .handed_over
        .as_ref()
        .filter(|handed_over| handed_over.generation == request.generation)
    else {
        return;
    };
    // The target's group in place: its steps may have begun, and the frames
    // are its own.
    if group.generation == request.generation {
        return;
    }
    let nan = f32::NAN.to_le_bytes();
    for (buffer, offset, length) in recorders.stale_ring_ranges(
        handed_over.snapshot_step,
        group.encoded_steps,
        &handed_over.strides,
    ) {
        let Some(buffer) = gpu_buffers.get(&buffer) else {
            continue;
        };
        let bytes = nan
            .iter()
            .copied()
            .cycle()
            .take(length as usize)
            .collect::<Vec<_>>();
        queue.write_buffer(&buffer.buffer, offset, &bytes);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_canonical_wave(
    mut render_context: RenderContext,
    request: Option<Res<CanonicalGpuRequest>>,
    group: Option<ResMut<CanonicalBindGroup>>,
    live_group: Option<Res<CanonicalLiveEventBindGroup>>,
    recorders: Option<Res<WaveGpuRequest>>,
    probe_group: Option<Res<ProbeBindGroup>>,
    curve_probe_group: Option<Res<CurveProbeBindGroup>>,
    area_probe_group: Option<Res<AreaProbeBindGroup>>,
    far_field_group: Option<Res<FarFieldBindGroup>>,
    mut vector_overlay_group: Option<ResMut<VectorOverlayBindGroup>>,
    consumer_pipeline: Option<Res<WavePipeline>>,
    pipeline: Res<CanonicalPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut timer: Option<ResMut<GpuFrameTimer>>,
) {
    let Some(request) = request else {
        return;
    };
    let Some(mut group) = group else {
        return;
    };
    let Some(handles) = request.buffers.as_ref() else {
        return;
    };
    if group.generation != request.generation || group.revision != request.revision {
        return;
    }
    let pipeline_ids = [
        pipeline.start_loss,
        pipeline.kick_first,
        pipeline.boundary_prepare_first,
        pipeline.boundary_reduce_first,
        pipeline.boundary_sweep_modal,
        pipeline.boundary_finalize_first,
        pipeline.drift,
        pipeline.kick_second,
        pipeline.boundary_prepare_second,
        pipeline.boundary_reduce_second,
        pipeline.boundary_finalize_second,
        pipeline.finish_loss_validate,
        pipeline.reduce_accounting,
        pipeline.commit_step,
        pipeline.event_begin,
        pipeline.event_simple_stage,
        pipeline.filter_first,
        pipeline.filter_second,
        pipeline.filter_finalize,
        pipeline.event_validate,
        pipeline.event_accept_tables,
        pipeline.commit_event,
        pipeline.rebase_clock_records,
        pipeline.commit_clock_rebase,
        pipeline.stage_accounting,
        pipeline.live_event_stage,
        pipeline.resident_filter_begin,
        pipeline.resident_filter_commit,
        pipeline.filter_temporal_gather,
        pipeline.filter_temporal_samples,
        // Appended rather than placed beside its partner so every index below
        // stays put.
        pipeline.boundary_sweep_trace,
        pipeline.boundary_direct_trace,
        pipeline.boundary_linearize_begin_first,
        pipeline.boundary_linearize_first,
        pipeline.boundary_linearize_begin_second,
        pipeline.boundary_linearize_second,
        pipeline.sample_secants_first,
        pipeline.sample_secants_second,
        pipeline.nonlinear_node_fields,
        pipeline.filter_temporal_sites,
        pipeline.fourth_order_samples,
        pipeline.fourth_order_nodes,
        pipeline.fourth_order_rates_first,
        pipeline.fourth_order_rates_second,
        pipeline.fourth_order_tangents_first,
        pipeline.fourth_order_tangents_second,
        pipeline.fourth_order_fields,
        pipeline.short_wave_fields_first,
        pipeline.short_wave_stresses_first,
        pipeline.short_wave_fields_second,
        pipeline.short_wave_stresses_second,
        pipeline.short_wave_predict,
        pipeline.short_wave_apply_second,
        pipeline.wall_rate_modes,
        pipeline.wall_rate_trace,
        pipeline.wall_acceleration_modes,
        pipeline.wall_acceleration_trace,
        pipeline.boundary_trapezoid_pins,
        pipeline.boundary_wall_field_first,
        pipeline.boundary_wall_field_second,
        pipeline.kick_wall_rate_modes,
        pipeline.kick_wall_rate_trace,
        pipeline.paint_node_fields,
    ];
    for id in &pipeline_ids {
        if let CachedPipelineState::Err(error) = pipeline_cache.get_compute_pipeline_state(*id) {
            // Shader assets are extracted asynchronously and Bevy represents
            // that transient state as `ShaderNotLoaded`, then queues a retry.
            // Permanent processing/module errors are logged by PipelineCache.
            trace!("canonical GPU pipeline is waiting: {error}");
            return;
        }
    }
    let pipelines = pipeline_ids
        .iter()
        .map(|id| pipeline_cache.get_compute_pipeline(*id))
        .collect::<Option<Vec<_>>>();
    let Some(pipelines) = pipelines else { return };
    let readiness =
        recorders
            .as_ref()
            .zip(consumer_pipeline.as_ref())
            .map(|(recorders, consumer)| {
                let compiled = |ids: &[CachedComputePipelineId]| {
                    PipelineReadiness::all(ids.iter().map(|id| {
                        PipelineReadiness::of(pipeline_cache.get_compute_pipeline_state(*id))
                    }))
                };
                [
                    RecorderReadiness {
                        configured: recorders.probes.is_some(),
                        group: probe_group.as_ref().map(|g| (g.generation, g.revision)),
                        revision: recorders.probe_revision,
                        pipelines: compiled(&[consumer.canonical_probe]),
                    },
                    RecorderReadiness {
                        configured: recorders.curve_probes.is_some(),
                        group: curve_probe_group
                            .as_ref()
                            .map(|g| (g.generation, g.revision)),
                        revision: recorders.curve_probe_revision,
                        pipelines: compiled(&[consumer.canonical_curve_probe]),
                    },
                    RecorderReadiness {
                        configured: recorders.area_probes.is_some(),
                        group: area_probe_group
                            .as_ref()
                            .map(|g| (g.generation, g.revision)),
                        revision: recorders.area_probe_revision,
                        pipelines: compiled(&[
                            consumer.canonical_area_probe_elements,
                            consumer.canonical_area_probe_reduce,
                        ]),
                    },
                    RecorderReadiness {
                        configured: recorders.far_field.is_some(),
                        group: far_field_group.as_ref().map(|g| (g.generation, g.revision)),
                        revision: recorders.far_field_revision,
                        pipelines: compiled(&[
                            consumer.canonical_far_field_decide,
                            consumer.canonical_far_field_sample,
                            consumer.canonical_far_field_project,
                            consumer.canonical_far_field_advance,
                            consumer.canonical_far_field_rewind,
                        ]),
                    },
                ]
            });
    let recorders_compiling = readiness
        .as_ref()
        .is_some_and(|readiness| steps_wait_for_recorders(request.generation, readiness));
    if readiness
        .as_ref()
        .is_some_and(|readiness| recorders_failed(readiness))
    {
        request
            .stats
            .recorder_pipeline_failed
            .store(true, Ordering::Relaxed);
    }
    // Held, the frame still applies an event and samples the overlay, which
    // the recorders do not read.
    let pending = if recorders_compiling {
        0
    } else {
        let encoded = steps_to_encode(
            request.desired_steps,
            group.encoded_steps,
            request.stats.retired_steps(),
            request.unfenced_stepping,
        );
        request.stats.note_encoded(encoded);
        encoded.steps
    };
    let live_event = request.live_event.as_ref().filter(|event| {
        event.serial != group.encoded_live_event
            && live_group
                .as_ref()
                .is_some_and(|group| group.revision == request.revision)
    });
    let has_pending_event =
        live_event.is_some() || (handles.event_kind != EVENT_NONE && !group.encoded_event);
    let vector_overlay_pending = recorders.as_ref().is_some_and(|recorders| {
        recorders.vector_overlay.as_ref().is_some_and(|overlay| {
            vector_overlay_group.as_ref().is_some_and(|group| {
                group.generation == request.generation
                    && group.revision == recorders.vector_overlay_revision
                    && (!group.sampled || pending != 0 || has_pending_event)
                    && overlay.sample_count != 0
            })
        })
    });
    // The painted field is read after every frame that commits, and once a
    // group, so that a generation paused before its first step is painted
    // too; between them the state, and the field read from it, hold.
    let paint_pending = handles.painted_field && !group.painted;
    if (pending == 0 && !has_pending_event && !vector_overlay_pending && !paint_pending)
        || request.stats.failure() != 0
    {
        return;
    }
    let workgroups = |count: u32| count.div_ceil(CANONICAL_GPU_WORKGROUP_SIZE).max(1);
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("canonical wave evolution"),
            timestamp_writes: timer
                .as_deref_mut()
                .and_then(GpuFrameTimer::pass_timestamps),
        });
    pass.set_bind_group(0, &group.bind_group, &[]);
    if has_pending_event {
        let event_upload_words = live_event.map_or(0, |event| event.upload_words);
        let (event_kind, event_dispatches, is_live) = if let Some(event) = live_event {
            pass.set_bind_group(
                0,
                &live_group.as_ref().expect("filtered live group").bind_group,
                &[],
            );
            pass.set_pipeline(pipelines[25]);
            pass.dispatch_workgroups(
                workgroups(
                    handles
                        .state_count
                        .max(handles.drive_count)
                        .max(handles.material_runtime_count),
                ),
                1,
                1,
            );
            (event.kind, event.dispatches, true)
        } else {
            (handles.event_kind, handles.event_dispatches, false)
        };
        pass.set_pipeline(pipelines[14]);
        pass.dispatch_workgroups(
            workgroups(
                handles
                    .state_count
                    .max(handles.drive_count)
                    .max(handles.accounting_item_count),
            ),
            1,
            1,
        );
        match event_kind {
            EVENT_PRIMARY_PULSE | EVENT_MAINTENANCE | EVENT_FLUX_MAINTENANCE => {
                pass.set_pipeline(pipelines[15]);
                pass.dispatch_workgroups(workgroups(handles.state_count), 1, 1);
                pass.set_pipeline(pipelines[19]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            EVENT_GRID_FILTER => {
                encode_grid_filter(&mut pass, &pipelines, handles);
            }
            EVENT_LINEAR_LAW_PATCH => {
                pass.set_pipeline(pipelines[15]);
                pass.dispatch_workgroups(workgroups(handles.state_count), 1, 1);
                // The acceptance indexes the nodes and then the samples in
                // one range, as the stage passes do.
                pass.set_pipeline(pipelines[20]);
                pass.dispatch_workgroups(
                    workgroups(handles.node_count + handles.sample_count),
                    1,
                    1,
                );
            }
            EVENT_SOURCE_PATCH => {
                pass.set_pipeline(pipelines[19]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            EVENT_TEMPORAL_SWITCH => {
                pass.set_pipeline(pipelines[19]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            EVENT_TEMPORAL_LAW_PATCH => {
                pass.set_pipeline(pipelines[15]);
                pass.dispatch_workgroups(workgroups(handles.state_count), 1, 1);
                pass.set_pipeline(pipelines[20]);
                pass.dispatch_workgroups(workgroups(event_upload_words), 1, 1);
            }
            EVENT_SOURCE_WEIGHT_PATCH => {
                pass.set_pipeline(pipelines[19]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(pipelines[20]);
                pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            }
            _ => unreachable!("validated canonical GPU event kind"),
        }
        pass.set_pipeline(pipelines[21]);
        pass.dispatch_workgroups(1, 1, 1);
        let serial = if is_live {
            let serial = live_event.expect("selected live event").serial;
            group.encoded_live_event = serial;
            serial
        } else {
            group.encoded_event = true;
            handles.event_serial
        };
        request.stats.note_event(EncodedEvent {
            serial,
            kind: event_kind,
            step: group.encoded_steps,
        });
        request
            .stats
            .dispatches
            .fetch_add(event_dispatches, Ordering::Relaxed);
        pass.set_bind_group(0, &group.bind_group, &[]);
    }
    let point_recorder = recorders.as_ref().and_then(|recorders| {
        let consumer_pipeline = consumer_pipeline.as_ref()?;
        let handles = recorders.probes.as_ref()?;
        let bind_group = probe_group.as_ref()?;
        (bind_group.generation == request.generation
            && bind_group.revision == recorders.probe_revision)
            .then(|| {
                (
                    handles,
                    bind_group,
                    pipeline_cache.get_compute_pipeline(consumer_pipeline.canonical_probe),
                )
            })
    });
    let curve_recorder = recorders.as_ref().and_then(|recorders| {
        let consumer_pipeline = consumer_pipeline.as_ref()?;
        let handles = recorders.curve_probes.as_ref()?;
        let bind_group = curve_probe_group.as_ref()?;
        (bind_group.generation == request.generation
            && bind_group.revision == recorders.curve_probe_revision)
            .then(|| {
                (
                    handles,
                    bind_group,
                    pipeline_cache.get_compute_pipeline(consumer_pipeline.canonical_curve_probe),
                )
            })
    });
    let area_recorder = recorders.as_ref().and_then(|recorders| {
        let consumer_pipeline = consumer_pipeline.as_ref()?;
        let handles = recorders.area_probes.as_ref()?;
        let bind_group = area_probe_group.as_ref()?;
        (bind_group.generation == request.generation
            && bind_group.revision == recorders.area_probe_revision)
            .then(|| {
                (
                    handles,
                    bind_group,
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_area_probe_elements),
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_area_probe_reduce),
                )
            })
    });
    let far_recorder = recorders.as_ref().and_then(|recorders| {
        let consumer_pipeline = consumer_pipeline.as_ref()?;
        let handles = recorders.far_field.as_ref()?;
        let bind_group = far_field_group.as_ref()?;
        (bind_group.generation == request.generation
            && bind_group.revision == recorders.far_field_revision)
            .then(|| {
                (
                    handles,
                    bind_group,
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_far_field_decide),
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_far_field_sample),
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_far_field_project),
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_far_field_advance),
                    pipeline_cache
                        .get_compute_pipeline(consumer_pipeline.canonical_far_field_rewind),
                )
            })
    });
    let vector_overlay = recorders.as_ref().and_then(|recorders| {
        let consumer_pipeline = consumer_pipeline.as_ref()?;
        let handles = recorders.vector_overlay.as_ref()?;
        let bind_group = vector_overlay_group.as_ref()?;
        (bind_group.generation == request.generation
            && bind_group.revision == recorders.vector_overlay_revision)
            .then(|| {
                (
                    handles.sample_count,
                    pipeline_cache.get_compute_pipeline(consumer_pipeline.canonical_vector_overlay),
                )
            })
    });
    let resident_filter = request.grid_scale_filter && handles.grid_filter_admitted;
    let mut rebases = 0_u64;
    let mut resident_filters = 0_u64;
    // A handed-over generation's far-field ring holds, newest, the frames the
    // source recorded past the snapshot; before the first step the ring gives
    // them up (PR-5 of the 2026-10-20 review).
    if request.handed_over_at() == Some(group.encoded_steps)
        && let Some((_, bind_group, .., Some(rewind))) = far_recorder
    {
        pass.set_bind_group(0, &bind_group.bind_group, &[]);
        pass.set_pipeline(rewind);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(0, &group.bind_group, &[]);
    }
    for offset in 0..pending {
        if group.encoded_local_step >= handles.epoch_steps {
            pass.set_pipeline(pipelines[22]);
            pass.dispatch_workgroups(
                workgroups(
                    handles
                        .node_count
                        .max(handles.drive_count)
                        .max(handles.material_runtime_count),
                ),
                1,
                1,
            );
            pass.set_pipeline(pipelines[23]);
            pass.dispatch_workgroups(1, 1, 1);
            group.encoded_local_step = 0;
            rebases += 1;
        }
        if handles.needs_loss_stages {
            pass.set_pipeline(pipelines[0]);
            pass.dispatch_workgroups(workgroups(handles.scratch_count), 1, 1);
        }
        // The short-wave split's first half, on the flux the first kick
        // starts from: its field and stresses, which that kick applies.
        if handles.short_wave {
            pass.set_pipeline(pipelines[47]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[48]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
        }
        // A time-driven generation caches each sample's secant once before
        // each kick, the drive's factor and any field law's solve, which the
        // kick's gather would otherwise repeat at every node the sample
        // meets; a field-dependent one also solves the nodes' fields once
        // before the drift.
        if handles.sample_secants {
            pass.set_pipeline(pipelines[36]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
        }
        // The trapezoid rule's first kick: the walls' explicit half before
        // the plain kick, which adds it, as the kick form's rate does; no
        // solve. A nonlinear wall's field comes first.
        let trapezoid_walls = handles.trapezoid_walls && handles.trace_count > 0;
        if trapezoid_walls {
            if handles.nonlinear_trace {
                pass.set_pipeline(pipelines[58]);
                pass.dispatch_workgroups(workgroups(handles.trace_count), 1, 1);
            }
            pass.set_pipeline(pipelines[2]);
            pass.dispatch_workgroups(handles.trace_count, 1, 1);
            pass.set_pipeline(pipelines[3]);
            pass.dispatch_workgroups(handles.trace_count, 1, 1);
        }
        // The fourth-order kick form's `u̇` and `J_b η C u̇` before each kick,
        // after the secants the force reads.
        if handles.fourth_order_kick_form {
            pass.set_pipeline(pipelines[42]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[44]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
        }
        pass.set_pipeline(pipelines[1]);
        pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        if handles.trace_count > 0 && !trapezoid_walls {
            encode_boundary_kick(&mut pass, &pipelines, handles, false);
        }
        if handles.field_laws {
            pass.set_pipeline(pipelines[38]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        }
        // The fourth-order drift form's `ũ`, on the midpoint fields the
        // nodal pass above just cached.
        if handles.fourth_order && !handles.fourth_order_kick_form {
            pass.set_pipeline(pipelines[46]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[40]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
            pass.set_pipeline(pipelines[41]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            // The walls' share of `ũ` along the trace, under the trapezoid
            // rule: two applications of the wall's generator.
            if trapezoid_walls {
                for index in [53, 54, 55, 56] {
                    pass.set_pipeline(pipelines[index]);
                    pass.dispatch_workgroups(handles.trace_count, 1, 1);
                }
            }
        }
        // The drift walks nodes, samples and gaps, each under its own count.
        // Its nodes were reached only because a mesh holds fewer of them than
        // samples; dispatched over all three, they need not be.
        pass.set_pipeline(pipelines[6]);
        pass.dispatch_workgroups(
            workgroups(
                handles
                    .node_count
                    .max(handles.sample_count)
                    .max(handles.gap_count),
            ),
            1,
            1,
        );
        if handles.sample_secants {
            pass.set_pipeline(pipelines[37]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
        }
        if handles.fourth_order_kick_form {
            // The walls' rate at the step's end, of the state the drift left.
            if trapezoid_walls {
                pass.set_pipeline(pipelines[59]);
                pass.dispatch_workgroups(workgroups(handles.trace_count), 1, 1);
                pass.set_pipeline(pipelines[60]);
                pass.dispatch_workgroups(handles.trace_count, 1, 1);
                pass.set_pipeline(pipelines[61]);
                pass.dispatch_workgroups(handles.trace_count, 1, 1);
            }
            pass.set_pipeline(pipelines[43]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[45]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
        }
        pass.set_pipeline(pipelines[7]);
        pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        if trapezoid_walls {
            // The plain kick moved the trace; the implicit half solves from
            // there over the whole step, a nonlinear wall's by Newton, and a
            // prescribed trace's pins then return their shares.
            let solves = if handles.nonlinear_trace {
                NONLINEAR_TRACE_SOLVES
            } else {
                1
            };
            for solve in 0..solves {
                if handles.nonlinear_trace {
                    pass.set_pipeline(pipelines[if solve == 0 { 34 } else { 35 }]);
                    pass.dispatch_workgroups(workgroups(handles.trace_count), 1, 1);
                }
                pass.set_pipeline(pipelines[8]);
                pass.dispatch_workgroups(handles.trace_count, 1, 1);
                pass.set_pipeline(pipelines[9]);
                pass.dispatch_workgroups(handles.trace_count, 1, 1);
                encode_trace_solve(&mut pass, &pipelines, handles);
            }
            pass.set_pipeline(pipelines[10]);
            pass.dispatch_workgroups(handles.trace_count, 1, 1);
            if handles.prescribed_trace {
                pass.set_pipeline(pipelines[57]);
                pass.dispatch_workgroups(handles.trace_count, 1, 1);
            }
        } else if handles.trace_count > 0 {
            encode_boundary_kick(&mut pass, &pipelines, handles, true);
        }
        // The short-wave split's second half: the field, the stresses on it,
        // the prediction, the stresses on that, and the half applied.
        if handles.short_wave {
            pass.set_pipeline(pipelines[49]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[50]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
            pass.set_pipeline(pipelines[51]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
            pass.set_pipeline(pipelines[50]);
            pass.dispatch_workgroups(workgroups(handles.sample_count), 1, 1);
            pass.set_pipeline(pipelines[52]);
            pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        }
        if handles.needs_loss_stages {
            pass.set_pipeline(pipelines[11]);
            pass.dispatch_workgroups(workgroups(handles.state_count), 1, 1);
        }
        if handles.needs_accounting {
            pass.set_pipeline(pipelines[24]);
            pass.dispatch_workgroups(workgroups(handles.accounting_item_count), 1, 1);
        }
        pass.set_pipeline(pipelines[13]);
        pass.dispatch_workgroups(1, 1, 1);
        let step_after = group.encoded_steps + offset + 1;
        let recorder_step = device_step(step_after);
        if resident_filter && step_after.is_multiple_of(GRID_SCALE_FILTER_CADENCE) {
            if handles.needs_accounting {
                // Per-step contributions live in a lane-paired scratch bank.
                // Consolidate them before the zero-duration event flips the
                // accepted lane; event_begin then starts the next bank empty.
                pass.set_pipeline(pipelines[12]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            pass.set_pipeline(pipelines[26]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(pipelines[14]);
            pass.dispatch_workgroups(
                workgroups(
                    handles
                        .state_count
                        .max(handles.drive_count)
                        .max(handles.accounting_item_count),
                ),
                1,
                1,
            );
            encode_grid_filter(&mut pass, &pipelines, handles);
            pass.set_pipeline(pipelines[27]);
            pass.dispatch_workgroups(1, 1, 1);
            resident_filters += 1;
        }
        // Point probes and the far field difference the two state lanes for a
        // rate, so they step past a filter commit; the others read only the
        // accepted lane and sample on their own cadence.
        if let Some((handles, bind_group, Some(consumer))) = point_recorder
            && differencing_sample_due(recorder_step, handles.sample_stride, resident_filter)
        {
            pass.set_bind_group(0, &bind_group.bind_group, &[]);
            pass.set_pipeline(consumer);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(0, &group.bind_group, &[]);
        }
        if let Some((handles, bind_group, Some(consumer))) = curve_recorder
            && handles
                .sample_strides
                .iter()
                .any(|stride| probe_sample_due(recorder_step, *stride))
        {
            pass.set_bind_group(0, &bind_group.bind_group, &[]);
            pass.set_pipeline(consumer);
            pass.dispatch_workgroups(handles.point_count.div_ceil(RECORDER_WORKGROUP_SIZE), 1, 1);
            pass.set_bind_group(0, &group.bind_group, &[]);
        }
        if let Some((handles, bind_group, Some(elements), Some(reduce))) = area_recorder
            && probe_sample_due(recorder_step, handles.sample_stride)
        {
            if handles.contribution_count > 0 {
                pass.set_bind_group(0, &bind_group.bind_group, &[]);
                pass.set_pipeline(elements);
                pass.dispatch_workgroups(
                    handles.contribution_count.div_ceil(RECORDER_WORKGROUP_SIZE),
                    1,
                    1,
                );
            }
            // The reduction reads the descriptors and the output ring, which
            // the element pass does not bind, so it has its own group.
            pass.set_bind_group(0, &bind_group.reduce, &[]);
            pass.set_pipeline(reduce);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(0, &group.bind_group, &[]);
        }
        if let Some((
            handles,
            bind_group,
            Some(decide),
            Some(sample),
            Some(project),
            Some(advance),
            _,
        )) = far_recorder
            && differencing_sample_due(recorder_step, handles.sample_stride, resident_filter)
        {
            // Four dispatches, so that every thread of the middle two reads
            // the decision and the slot the ring stands at, which one thread
            // takes before them and moves on after them.
            pass.set_bind_group(0, &bind_group.bind_group, &[]);
            pass.set_pipeline(decide);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(sample);
            pass.dispatch_workgroups(
                (FAR_FIELD_CONTOUR_POINTS as u32).div_ceil(RECORDER_WORKGROUP_SIZE),
                1,
                1,
            );
            pass.set_pipeline(project);
            pass.dispatch_workgroups(
                (FAR_FIELD_DIRECTIONS as u32).div_ceil(RECORDER_WORKGROUP_SIZE),
                1,
                1,
            );
            pass.set_pipeline(advance);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(0, &group.bind_group, &[]);
        }
        group.encoded_local_step += 1;
    }
    if handles.needs_accounting && pending != 0 {
        pass.set_pipeline(pipelines[12]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    // After the frame's last commit, which the live copy then carries.
    let painted = handles.painted_field && (pending != 0 || has_pending_event || paint_pending);
    if painted {
        pass.set_pipeline(pipelines[62]);
        pass.dispatch_workgroups(workgroups(handles.node_count), 1, 1);
        group.painted = true;
    }
    let mut sampled_vector_overlay = false;
    if vector_overlay_pending
        && let Some((sample_count, Some(consumer))) = vector_overlay
        && let Some(bind_group) = vector_overlay_group.as_deref_mut()
    {
        pass.set_bind_group(0, &bind_group.bind_group, &[]);
        pass.set_pipeline(consumer);
        pass.dispatch_workgroups(sample_count.div_ceil(RECORDER_WORKGROUP_SIZE), 1, 1);
        bind_group.sampled = true;
        sampled_vector_overlay = true;
    }
    drop(pass);
    if let Some(timer) = timer.as_deref_mut() {
        timer.resolve_pass(
            render_context.command_encoder(),
            pending,
            request.generation,
        );
    }
    group.encoded_steps += pending;
    request.stats.dispatches.fetch_add(
        pending
            .saturating_mul(handles.dispatches_per_step)
            .saturating_add(2 * rebases)
            .saturating_add(RESIDENT_FILTER_DISPATCHES * resident_filters)
            .saturating_add(3 * resident_filters * u64::from(handles.temporal))
            .saturating_add(
                RESIDENT_FILTER_ACCOUNTING_DISPATCHES
                    * resident_filters
                    * u64::from(handles.needs_accounting),
            )
            .saturating_add(u64::from(handles.needs_accounting && pending != 0))
            .saturating_add(u64::from(painted))
            .saturating_add(u64::from(sampled_vector_overlay)),
        Ordering::Relaxed,
    );
}

fn compute_canonical_handoff(
    mut render_context: RenderContext,
    request: Option<Res<CanonicalGpuRequest>>,
    groups: Option<ResMut<CanonicalHandoffBindGroups>>,
    canonical: Res<CanonicalPipeline>,
    transfer: Res<CanonicalTransferPipeline>,
    pipeline_cache: Res<PipelineCache>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    let Some(request) = request else { return };
    let Some(mut groups) = groups else { return };
    let Some(handoff) = request.handoff.as_ref() else {
        return;
    };
    if groups.encoded || groups.revision != request.revision {
        return;
    }
    // A target that paints reads its field from the state the handoff
    // commits, and the receipt carries it after its integrated words.
    let painted = if handoff.target.painted_field {
        let (Some(scratch), Some(receipt)) = (
            gpu_buffers.get(&handoff.target.scratch),
            gpu_buffers.get(&handoff.transfer),
        ) else {
            return;
        };
        let Some(paint) = pipeline_cache.get_compute_pipeline(canonical.paint_node_fields) else {
            return;
        };
        Some((paint, scratch.buffer.clone(), receipt.buffer.clone()))
    } else {
        None
    };
    let ids = [
        transfer.transfer_runtime,
        transfer.transfer_primary,
        transfer.transfer_vector,
        transfer.transfer_gap,
        transfer.transfer_outgoing,
        transfer.reduce_density,
        transfer.reduce_components,
        transfer.correct_primary,
        transfer.reduce_auxiliary_energy,
        canonical.handoff_finalize,
        canonical.handoff_reduce_prescribed,
        transfer.account_handoff,
        canonical.handoff_clear_scratch,
        canonical.handoff_commit,
        transfer.correct_primary,
        transfer.transfer_integrated,
        transfer.transfer_invariant,
        transfer.transfer_clock,
        canonical.handoff_source_energy,
        canonical.handoff_target_energy,
    ];
    if ids.iter().any(|id| {
        matches!(
            pipeline_cache.get_compute_pipeline_state(*id),
            CachedPipelineState::Err(_)
        )
    }) {
        return;
    }
    let pipelines = ids
        .iter()
        .map(|id| pipeline_cache.get_compute_pipeline(*id))
        .collect::<Option<Vec<_>>>();
    let Some(pipelines) = pipelines else { return };
    let target = &handoff.target;
    let workgroups = |count: u32| count.div_ceil(CANONICAL_GPU_WORKGROUP_SIZE).max(1);
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("canonical generation handoff"),
            ..default()
        });
    pass.set_bind_group(0, &groups.runtime, &[]);
    pass.set_pipeline(pipelines[0]);
    pass.dispatch_workgroups(
        workgroups(
            target
                .node_count
                .max(target.drive_count)
                .max(target.material_runtime_count),
        ),
        1,
        1,
    );
    // The new control's clock, once every workgroup above has read the
    // origin the candidate was prepared against.
    pass.set_pipeline(pipelines[17]);
    pass.dispatch_workgroups(1, 1, 1);
    // The source's store, in its own group, after the runtime transfer has
    // copied its accounting, so that the word stays the source's.
    pass.set_bind_group(0, &groups.source, &[]);
    pass.set_pipeline(pipelines[18]);
    pass.dispatch_workgroups(1, 1, 1);

    pass.set_bind_group(0, &groups.map, &[]);
    pass.set_pipeline(pipelines[1]);
    pass.dispatch_workgroups(workgroups(target.node_count), 1, 1);
    pass.set_pipeline(pipelines[2]);
    pass.dispatch_workgroups(workgroups(target.sample_count), 1, 1);
    pass.set_pipeline(pipelines[3]);
    pass.dispatch_workgroups(workgroups(target.gap_count), 1, 1);
    pass.set_pipeline(pipelines[4]);
    pass.dispatch_workgroups(
        workgroups(target.state_count - target.node_count - target.sample_count - target.gap_count),
        1,
        1,
    );
    // Gate O: the integrated field, on the interpolation rows, and then `b`
    // rebuilt about it with the invariant `b − ηC r` carried. The rebuild
    // returns at once unless both generations carry `r`.
    pass.set_pipeline(pipelines[15]);
    pass.dispatch_workgroups(workgroups(target.node_count), 1, 1);
    pass.set_bind_group(0, &groups.invariant, &[]);
    pass.set_pipeline(pipelines[16]);
    pass.dispatch_workgroups(workgroups(target.sample_count), 1, 1);
    pass.set_bind_group(0, &groups.map, &[]);
    pass.set_pipeline(pipelines[5]);
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_pipeline(pipelines[6]);
    pass.dispatch_workgroups(
        handoff.transfer_manifest.target_components.max(1) as u32,
        1,
        1,
    );
    pass.set_pipeline(pipelines[7]);
    pass.dispatch_workgroups(workgroups(target.node_count), 1, 1);
    pass.set_pipeline(pipelines[8]);
    pass.dispatch_workgroups(1, 1, 1);

    pass.set_bind_group(0, &groups.target, &[]);
    pass.set_pipeline(pipelines[9]);
    pass.dispatch_workgroups(workgroups(target.state_count), 1, 1);
    pass.set_pipeline(pipelines[10]);
    pass.dispatch_workgroups(1, 1, 1);
    // The target's store, its pins set.
    pass.set_pipeline(pipelines[19]);
    pass.dispatch_workgroups(1, 1, 1);

    pass.set_bind_group(0, &groups.energy, &[]);
    pass.set_pipeline(pipelines[11]);
    pass.dispatch_workgroups(1, 1, 1);

    pass.set_bind_group(0, &groups.target, &[]);
    pass.set_pipeline(pipelines[12]);
    pass.dispatch_workgroups(workgroups(target.scratch_count), 1, 1);
    pass.set_pipeline(pipelines[13]);
    pass.dispatch_workgroups(1, 1, 1);
    // The field the target's first frame paints, read from the state just
    // committed, at the handoff's instant, as each frame's last commit is.
    if let Some((paint, _, _)) = &painted {
        pass.set_pipeline(paint);
        pass.dispatch_workgroups(workgroups(target.node_count), 1, 1);
    }
    pass.set_bind_group(0, &groups.map, &[]);
    pass.set_pipeline(pipelines[14]);
    pass.dispatch_workgroups(workgroups(target.node_count), 1, 1);
    drop(pass);
    if let Some((_, scratch, receipt)) = &painted {
        let word = size_of::<GpuCanonicalTransferWord>() as u64;
        render_context.command_encoder().copy_buffer_to_buffer(
            scratch,
            u64::from(target.field_word_offset) * size_of::<GpuCanonicalScratchWord>() as u64,
            receipt,
            (1 + u64::from(target.node_count) + u64::from(target.integrated_count)) * word,
            u64::from(target.node_count) * word,
        );
    }
    groups.encoded = true;
    handoff.stats.submitted.store(1, Ordering::Release);
    request.stats.dispatches.fetch_add(
        ids.len() as u64 + u64::from(painted.is_some()),
        Ordering::Relaxed,
    );
}

#[cfg(test)]
pub(crate) mod test_device;

#[cfg(test)]
fn packed_table_float(plan: &CanonicalGpuPlan, word: usize, lane: usize) -> f32 {
    f32::from_bits(plan.tables[word].data.to_array()[lane])
}

#[cfg(test)]
fn packed_temporal_factor(
    plan: &CanonicalGpuPlan,
    coefficient_word: usize,
    local_time: f32,
) -> f32 {
    let metadata = plan.tables[coefficient_word].data.to_array();
    let runtime_index = metadata[0] as usize;
    let drive_lane = metadata[1] as usize;
    let drive_kind = metadata[2];
    let flags = metadata[3];
    let root = plan.control.runtime_slots.z as usize;
    let runtime_offset = plan.tables[root].data.w as usize;
    let slot = (plan.control.runtime_slots.y & 1) as usize;
    let runtime_root = runtime_offset + runtime_index * TEMPORAL_RUNTIME_WORDS_PER_MATERIAL;
    let runtime_word = runtime_root + slot * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
    let angular_frequency = packed_table_float(plan, coefficient_word + 1, 3);
    let (gate, phase) = if flags & TEMPORAL_GATED != 0 {
        let window =
            bits_vec4(plan.tables[runtime_root + TEMPORAL_RUNTIME_GATE_WORD + drive_lane].data);
        let offset = host_pulse_offset(window, local_time);
        (
            host_pulse_envelope((flags >> TEMPORAL_GATE_SHAPE_SHIFT) & 3, window, offset),
            packed_table_float(plan, coefficient_word + 2, 2) + angular_frequency * offset,
        )
    } else {
        (
            1.0,
            packed_table_float(plan, runtime_word, drive_lane) + angular_frequency * local_time,
        )
    };
    let depth = packed_table_float(plan, coefficient_word + 1, 2);
    let shape = packed_table_float(plan, coefficient_word + 2, 0);
    let spatial_phase = packed_table_float(plan, coefficient_word + 2, 1);
    let carrier = phase.sin().atan2(phase.cos());
    let swing = match drive_kind {
        TEMPORAL_DRIVE_NONE => 0.0,
        TEMPORAL_DRIVE_PUMP => depth * carrier.cos(),
        TEMPORAL_DRIVE_CRYSTAL => {
            let cosine = carrier.cos();
            let square = if shape.abs() < 1.0e-3 {
                cosine * (1.0 + shape * shape * (1.0 - cosine * cosine) / 3.0)
            } else {
                (shape * cosine).tanh() / shape.tanh()
            };
            depth * square
        }
        TEMPORAL_DRIVE_TRAVELLING => {
            let travelling = carrier - spatial_phase;
            depth * travelling.cos()
        }
        _ => f32::NAN,
    };
    let drive = 1.0 + gate * swing;
    let switch_word = runtime_word + 1;
    let start_blend = packed_table_float(plan, switch_word, 0);
    let target_blend = packed_table_float(plan, switch_word, 1);
    let start_time = packed_table_float(plan, switch_word, 2);
    let duration = packed_table_float(plan, switch_word, 3);
    let blend = if duration == 0.0 {
        target_blend
    } else {
        let z = ((local_time - start_time) / duration).clamp(0.0, 1.0);
        let smoother = z * z * z * (z * (z * 6.0 - 15.0) + 10.0);
        start_blend + (target_blend - start_blend) * smoother
    };
    let alternate = packed_table_float(plan, coefficient_word + 1, 1);
    let switch = if flags & TEMPORAL_HAS_ALTERNATE != 0 {
        1.0 + blend * (alternate - 1.0)
    } else {
        1.0
    };
    let factor = drive * switch;
    if flags & TEMPORAL_INVERTED != 0 {
        factor.recip()
    } else {
        factor
    }
}

#[cfg(test)]
fn bits_vec4(data: UVec4) -> Vec4 {
    Vec4::from_array(data.to_array().map(f32::from_bits))
}

/// `canonical_wave.wgsl`'s `pulse_offset`.
#[cfg(test)]
fn host_pulse_offset(window: Vec4, local_time: f32) -> f32 {
    let mut since = local_time - window.x;
    if window.y > 0.0 && since >= 0.0 {
        since -= window.y * (since / window.y).floor();
    }
    since - window.z
}

/// `canonical_wave.wgsl`'s `pulse_envelope`, through the core's envelope.
#[cfg(test)]
fn host_pulse_envelope(shape: u32, window: Vec4, offset: f32) -> f32 {
    let (half, parameter) = (f64::from(window.z), f64::from(window.w));
    let envelope = match shape {
        PULSE_FLAT_TOP => PulseEnvelope::FlatTop {
            duration: 2.0 * half,
            edge: parameter,
        },
        PULSE_GAUSSIAN => PulseEnvelope::Gaussian { width: parameter },
        _ => PulseEnvelope::Sinc {
            bandwidth_hz: parameter,
            lobes: (2.0 * half * parameter).round() as u32,
        },
    };
    envelope.value_and_rate(f64::from(offset)).0 as f32
}

/// `canonical_wave.wgsl`'s `pulse_start_after`.
#[cfg(test)]
fn host_pulse_start_after(window: Vec4, elapsed: f32) -> f32 {
    let mut start = window.x - elapsed;
    if window.y > 0.0 {
        if start < 0.0 {
            start -= window.y * (start / window.y).ceil();
        }
    } else {
        start = start.max(-(2.0 * window.z + 1.0));
    }
    start
}

#[cfg(test)]
fn packed_primary_mass(plan: &CanonicalGpuPlan, node: usize, local_time: f32) -> f32 {
    let metadata = plan.nodes[node].stiffness.to_array();
    (0..metadata[3] as usize)
        .map(|record| {
            let word = metadata[2] as usize + record * TEMPORAL_COEFFICIENT_WORDS;
            packed_table_float(plan, word + 1, 0) * packed_temporal_factor(plan, word, local_time)
        })
        .sum()
}

#[cfg(test)]
fn packed_temporal_force(
    plan: &CanonicalGpuPlan,
    complementary: &[[f32; 2]],
    local_time: f32,
) -> Vec<f32> {
    plan.nodes
        .iter()
        .map(|node| {
            let range = node.ranges.to_array();
            (0..range[1])
                .map(|k| range[0] + k * ENTRY_SLICE as u32)
                .filter(|entry| plan.tables[*entry as usize].data.y != FORCE_KIND_GAP)
                .map(|entry| {
                    let word = plan.tables[entry as usize].data.to_array();
                    let sample = word[0] as usize;
                    let factor = packed_temporal_factor(
                        plan,
                        plan.samples[sample].nodes_b.w as usize,
                        local_time,
                    );
                    (packed_table_float(plan, entry as usize, 2) * complementary[sample][0]
                        + packed_table_float(plan, entry as usize, 3) * complementary[sample][1])
                        / factor
                })
                .sum()
        })
        .collect()
}

#[cfg(test)]
fn packed_sample_node(sample: &GpuCanonicalSample, local: usize) -> usize {
    if local < 4 {
        sample.nodes_a.to_array()[local] as usize
    } else {
        sample.nodes_b.to_array()[local - 4] as usize
    }
}

#[cfg(test)]
fn packed_sample_curl(sample: &GpuCanonicalSample, local: usize) -> [f32; 2] {
    let pair = match local {
        0 | 1 => sample.curls_01.to_array(),
        2 | 3 => sample.curls_23.to_array(),
        4 | 5 => sample.curls_45.to_array(),
        _ => sample.curl_6_loss.to_array(),
    };
    let offset = usize::from(local < 6 && local % 2 == 1) * 2;
    [pair[offset], pair[offset + 1]]
}

#[cfg(test)]
fn packed_temporal_step(plan: &CanonicalGpuPlan) -> (Vec<f32>, Vec<[f32; 2]>) {
    let mut primary = plan.state[..plan.node_count]
        .iter()
        .map(|word| word.values.x)
        .collect::<Vec<_>>();
    let mut complementary = plan.state[plan.node_count..plan.node_count + plan.sample_count]
        .iter()
        .map(|word| word.values.xy().to_array())
        .collect::<Vec<_>>();
    let start_time = plan.control.clock_f32.y;
    let duration = plan.control.clock_f32.x;
    let first = packed_temporal_force(plan, &complementary, start_time);
    for (flux, force) in primary.iter_mut().zip(first) {
        *flux -= 0.5 * duration * force;
    }
    let middle_time = start_time + 0.5 * duration;
    let field = primary
        .iter()
        .enumerate()
        .map(|(node, flux)| flux / packed_primary_mass(plan, node, middle_time))
        .collect::<Vec<_>>();
    for (sample, flux) in plan.samples.iter().zip(&mut complementary) {
        let reference = field[packed_sample_node(sample, 0)];
        let mut curl = [0.0; 2];
        for local in 1..7 {
            let difference = field[packed_sample_node(sample, local)] - reference;
            let shape = packed_sample_curl(sample, local);
            curl[0] += shape[0] * difference;
            curl[1] += shape[1] * difference;
        }
        flux[0] += plan.control.evolution.y * duration * curl[0];
        flux[1] += plan.control.evolution.y * duration * curl[1];
    }
    let second = packed_temporal_force(plan, &complementary, start_time + duration);
    for (flux, force) in primary.iter_mut().zip(second) {
        *flux -= 0.5 * duration * force;
    }
    (primary, complementary)
}

#[cfg(test)]
fn rebase_packed_temporal_runtime(plan: &mut CanonicalGpuPlan, elapsed: f32) {
    let header_offset = plan.control.runtime_slots.z as usize;
    let header = plan.tables[header_offset].data.to_array();
    let runtime_count = plan.tables[header_offset + 1].data.x as usize;
    let slot = (plan.control.runtime_slots.y & 1) as usize;
    for runtime in 0..runtime_count {
        let root = header[3] as usize + runtime * TEMPORAL_RUNTIME_WORDS_PER_MATERIAL;
        let accepted = root + slot * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
        let mut phases = plan.tables[accepted].data.to_array();
        let frequencies = plan.tables[accepted + 2].data.to_array();
        for lane in 0..4 {
            let phase = f32::from_bits(phases[lane]);
            let frequency = f32::from_bits(frequencies[lane]);
            phases[lane] = (phase + frequency * elapsed)
                .sin()
                .atan2((phase + frequency * elapsed).cos())
                .to_bits();
        }
        let mut switch = plan.tables[accepted + 1].data.to_array();
        switch[2] = (f32::from_bits(switch[2]) - elapsed).to_bits();
        for target in [root, root + TEMPORAL_RUNTIME_WORDS_PER_SLOT] {
            plan.tables[target].data = UVec4::from_array(phases);
            plan.tables[target + 1].data = UVec4::from_array(switch);
            plan.tables[target + 2].data = UVec4::from_array(frequencies);
        }
        for lane in 0..4 {
            let word = root + TEMPORAL_RUNTIME_GATE_WORD + lane;
            let mut window = bits_vec4(plan.tables[word].data);
            if window.z > 0.0 {
                window.x = host_pulse_start_after(window, elapsed);
                plan.tables[word] = float_word(window);
            }
        }
    }
    plan.control.runtime_slots.y = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use funfern_core::TopologyWaveModel;
    use funfern_core::test_scenes::*;
    use funfern_core::{
        CanonicalRateDrive, CanonicalSource, CoefficientLaw, MeshingOptions,
        OuterBoundaryCondition, QuadraticTransferMap, QuadraticWaveOperator, ScalarField,
        TimeDrive, TopologyScene,
    };

    #[test]
    fn retirement_paces_ahead_of_the_readback_but_never_behind_it() {
        let stats = CanonicalGpuStats::default();
        stats.completed_steps.store(10, Ordering::Relaxed);
        assert_eq!(stats.retired_steps(), 10);
        stats.retire(40);
        assert_eq!(stats.retired_steps(), 40);
        // Reports can land out of order; an older one must not pull it back.
        stats.retire(20);
        assert_eq!(stats.retired_steps(), 40);
        stats.completed_steps.store(50, Ordering::Relaxed);
        assert_eq!(stats.retired_steps(), 50);
    }

    proptest::proptest! {
        /// RT-02: a frame encodes no more than is asked and the per-frame
        /// ceiling allows; unfenced that is all it is held to, and fenced it
        /// never takes the lead past the fence's, nor further where it
        /// started past it; and it names the fence exactly when the fence,
        /// not what was asked or the ceiling, set the batch.
        #[test]
        fn a_frame_encodes_within_the_ceiling_and_the_fence(
            asked in 0u64..2000,
            encoded in 0u64..2000,
            behind in 0u64..200,
            unfenced: bool,
        ) {
            let retired = encoded.saturating_sub(behind);
            let lead = encoded - retired;
            let frame = steps_to_encode(encoded + asked, encoded, retired, unfenced);
            let allowed = asked.min(MAX_STEPS_PER_FRAME);
            proptest::prop_assert!(frame.steps <= allowed);
            if unfenced {
                proptest::prop_assert_eq!(frame, EncodedSteps { steps: allowed, fenced: false });
            } else {
                proptest::prop_assert!(lead + frame.steps <= MAX_ENCODED_STEP_LEAD.max(lead));
                proptest::prop_assert_eq!(frame.fenced, frame.steps < allowed);
                proptest::prop_assert_eq!(
                    frame.steps,
                    allowed.min(MAX_ENCODED_STEP_LEAD.saturating_sub(lead))
                );
            }
        }

        /// RT-02: a whole run asked for at once, as the device examples ask,
        /// is encoded in full while the queue retires what it was given
        /// `lag` frames before: unfenced a ceiling a frame, fenced the fence's
        /// lead every `lag + 1` frames, never further ahead of the queue.
        #[test]
        fn a_burst_is_encoded_in_full_under_either_bound(
            steps in 1u64..3000,
            lag in 0usize..5,
            unfenced: bool,
        ) {
            let mut encoded = 0;
            let mut history = vec![0];
            while encoded < steps {
                let retired = history[history.len().saturating_sub(1 + lag)];
                let frame = steps_to_encode(steps, encoded, retired, unfenced);
                proptest::prop_assert!(frame.steps <= MAX_STEPS_PER_FRAME);
                if !unfenced {
                    proptest::prop_assert!(encoded + frame.steps - retired <= MAX_ENCODED_STEP_LEAD);
                }
                encoded += frame.steps;
                history.push(encoded);
            }
            let frames = (history.len() - 1) as u64;
            if unfenced {
                proptest::prop_assert_eq!(frames, steps.div_ceil(MAX_STEPS_PER_FRAME));
            } else {
                proptest::prop_assert!(
                    frames <= (lag as u64 + 1) * steps.div_ceil(MAX_ENCODED_STEP_LEAD)
                );
            }
        }
    }

    /// Reported by the observables fixture on lavapipe: the point recorder's
    /// pipeline was still compiling when the first seven steps ran, and its
    /// trace started at step 8. A recorder bound to the running generation
    /// holds the steps until its pipelines have compiled, and one with no
    /// group for it yet until it has one; one whose group is of another
    /// revision, or one not set up, does not.
    #[test]
    fn the_steps_wait_for_a_bound_recorder_still_compiling() {
        let recorder = |group: Option<(u64, u64)>, compiled: bool| RecorderReadiness {
            configured: true,
            group,
            revision: 4,
            pipelines: if compiled {
                PipelineReadiness::Compiled
            } else {
                PipelineReadiness::Compiling
            },
        };
        assert!(steps_wait_for_recorders(
            1,
            &[recorder(Some((1, 4)), false)]
        ));
        assert!(steps_wait_for_recorders(
            1,
            &[recorder(Some((1, 4)), true), recorder(Some((1, 4)), false)]
        ));
        assert!(!steps_wait_for_recorders(
            1,
            &[recorder(Some((1, 4)), true)]
        ));
        // A probe dragged: its group is a revision behind, a frame at most.
        assert!(!steps_wait_for_recorders(
            1,
            &[recorder(Some((1, 3)), false)]
        ));
        // PR-9 of the 2026-10-20 review: a generation that has just taken
        // over has its recorders' groups built a frame later, the stencils
        // their asset events bring, and its first steps, 48 at 120 Hz behind
        // a backlog, ran unrecorded. They wait for a group of its own.
        assert!(steps_wait_for_recorders(2, &[recorder(Some((1, 4)), true)]));
        assert!(steps_wait_for_recorders(1, &[recorder(None, true)]));
        let unset = RecorderReadiness {
            configured: false,
            ..recorder(Some((1, 4)), false)
        };
        assert!(!steps_wait_for_recorders(1, &[unset]));
        assert!(!steps_wait_for_recorders(1, &[]));
    }

    /// PR-11 of the 2026-10-20 review: a recorder pipeline that failed for
    /// good was waited for as one still compiling, and held every step
    /// forever. Bevy keeps a permanent failure in `Err`, beside the two it
    /// retries; a recorder failed for good holds nothing and is reported.
    #[test]
    fn a_recorder_failed_for_good_holds_no_step_and_is_reported() {
        use bevy::shader::ShaderCacheError;
        assert_eq!(
            PipelineReadiness::of(&CachedPipelineState::Queued),
            PipelineReadiness::Compiling
        );
        assert_eq!(
            PipelineReadiness::of(&CachedPipelineState::Err(
                ShaderCacheError::ShaderImportNotYetAvailable
            )),
            PipelineReadiness::Compiling
        );
        assert_eq!(
            PipelineReadiness::of(&CachedPipelineState::Err(
                ShaderCacheError::CreateShaderModule("refused".into())
            )),
            PipelineReadiness::Failed
        );
        use PipelineReadiness::{Compiled, Compiling, Failed};
        assert_eq!(PipelineReadiness::all([Compiled, Compiled]), Compiled);
        assert_eq!(PipelineReadiness::all([Compiled, Compiling]), Compiling);
        assert_eq!(PipelineReadiness::all([Compiling, Failed]), Failed);

        let failed = RecorderReadiness {
            configured: true,
            group: Some((1, 4)),
            revision: 4,
            pipelines: Failed,
        };
        assert!(!steps_wait_for_recorders(1, &[failed]));
        assert!(recorders_failed(&[failed]));
        assert!(!recorders_failed(&[RecorderReadiness {
            configured: false,
            ..failed
        }]));
    }

    /// Reported: a delayed diagnostic snapshot rewound the painted field. A
    /// snapshot is decoded once the clock has reached its step, so it is never
    /// newer than the live copies, and it went into the picture queue behind
    /// them: after step 100 was painted, the next frame painted step 90.
    #[test]
    fn a_delayed_snapshot_does_not_rewind_the_picture() {
        use bevy::ecs::system::RunSystemOnce;
        let nodes = 3_u32;
        let tag = |full: bool| CanonicalStateReadback {
            generation: 1,
            node_count: nodes,
            sample_count: 0,
            state_count: nodes + 1,
            material_runtime_count: 0,
            integrated_count: 0,
            painted_count: 0,
            full,
        };
        let word = |value: f32| GpuCanonicalStateWord {
            values: Vec4::new(value, 0.0, 0.0, 0.0),
        };
        let mut live = vec![word(100.0); nodes as usize];
        live.push(GpuCanonicalStateWord {
            values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 0.0, 100.0, 0.0),
        });
        let mut request = CanonicalGpuRequest {
            generation: 1,
            ..Default::default()
        };
        let mut display = CanonicalGpuDisplay {
            generation: 1,
            clock: Some(CanonicalGpuDisplayClock {
                epoch: 0,
                epoch_origin_seconds: 0.0,
                absolute_seconds: 0.1,
                step_in_epoch: 100,
                accepted_steps: 100,
                local_seconds: 0.1,
                time_step: 1.0e-3,
                event_serial: 0,
            }),
            ..Default::default()
        };

        // The live stream's copy of step 100, painted.
        apply_canonical_state(
            &tag(false),
            live,
            &request,
            &mut display,
            CanonicalStateCopy::Live,
        );
        display.release_pictures();
        display.release_pictures();
        assert_eq!(display.picture().map(|copy| copy.step), Some(100));

        // A snapshot of step 90, its copy mapped only now.
        let mut snapshot = vec![word(90.0); nodes as usize];
        snapshot.push(GpuCanonicalStateWord {
            values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 0.0, 90.0, 0.0),
        });
        let bytes = snapshot
            .iter()
            .flat_map(|word| word.values.to_array())
            .flat_map(f32::to_le_bytes)
            .collect();
        request.snapshot = Some(CanonicalSnapshotRequest {
            serial: 1,
            tag: tag(true),
            result: Arc::new(Mutex::new(CanonicalSnapshotResult::Ready(bytes))),
        });
        let mut world = World::new();
        world.insert_resource(request);
        world.insert_resource(display);
        world.run_system_once(receive_canonical_snapshot).unwrap();
        let mut display = world.remove_resource::<CanonicalGpuDisplay>().unwrap();
        assert!(world.resource::<CanonicalGpuRequest>().snapshot.is_none());

        // The diagnostics have it.
        assert_eq!(display.full_snapshot_completed_steps(), 90);
        assert_eq!(display.full_readbacks, 1);
        assert_eq!(display.full_readback_at, display.readbacks);
        // The painter does not.
        for _ in 0..4 {
            display.release_pictures();
            assert_eq!(
                display.picture().map(|copy| copy.step),
                Some(100),
                "the picture went back to an older step"
            );
        }
    }

    /// Reported on 2026-11-24: PH-01's device half waited for its snapshot to
    /// be the latest copy, and on lavapipe the live stream's copy of the same
    /// held step always landed after it. A snapshot at a step is held while
    /// the primary lanes are of that step, whichever copy brought them, and
    /// not once a copy of a later step has.
    #[test]
    fn a_snapshot_is_held_while_the_field_is_of_its_step() {
        let nodes = 3_u32;
        let tag = |full: bool| CanonicalStateReadback {
            generation: 1,
            node_count: nodes,
            sample_count: 0,
            state_count: nodes + 1,
            material_runtime_count: 0,
            integrated_count: 0,
            painted_count: 0,
            full,
        };
        let copy = |value: f32, step: f32| {
            let mut words = vec![
                GpuCanonicalStateWord {
                    values: Vec4::new(value, 0.0, 0.0, 0.0),
                };
                nodes as usize
            ];
            words.push(GpuCanonicalStateWord {
                values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 0.0, step, 0.0),
            });
            words
        };
        let request = CanonicalGpuRequest {
            generation: 1,
            ..Default::default()
        };
        let mut display = CanonicalGpuDisplay {
            generation: 1,
            ..Default::default()
        };
        assert!(!display.holds_snapshot_at(0), "no snapshot yet");
        apply_canonical_state(
            &tag(true),
            copy(1.0, 90.0),
            &request,
            &mut display,
            CanonicalStateCopy::Snapshot,
        );
        assert!(display.holds_snapshot_at(90));
        // The live stream's copy of the same held step, after the snapshot.
        apply_canonical_state(
            &tag(false),
            copy(1.0, 90.0),
            &request,
            &mut display,
            CanonicalStateCopy::Live,
        );
        assert_ne!(display.full_readback_at, display.readbacks);
        assert!(
            display.holds_snapshot_at(90),
            "a live copy of the snapshot's own step let go of it"
        );
        // A copy of a later step.
        apply_canonical_state(
            &tag(false),
            copy(2.0, 96.0),
            &request,
            &mut display,
            CanonicalStateCopy::Live,
        );
        assert!(
            !display.holds_snapshot_at(90),
            "a later field was read as the snapshot's"
        );
        assert!(
            !display.holds_snapshot_at(96),
            "a live copy was read as a snapshot"
        );
    }

    /// Reported: a picture could paint the wrong lane. A live copy held both
    /// lanes and was read through the lane of the last control copy, which is
    /// mapped on its own and often landed after the state copy of its frame:
    /// a step flipped the accepted lane to the new field 20, and the picture
    /// queued the old 10 as step 100 while control then read 20. Each copy
    /// now carries the metadata word and is read by it, the integrated
    /// field's as well.
    #[test]
    fn a_live_copy_is_read_in_the_lane_it_names() {
        let nodes = 3_u32;
        let request = CanonicalGpuRequest {
            generation: 1,
            ..Default::default()
        };
        // Control last said lane 0 at step 100; one more step has gone into
        // lane 1 since.
        let mut display = CanonicalGpuDisplay {
            generation: 1,
            clock: Some(CanonicalGpuDisplayClock {
                epoch: 0,
                epoch_origin_seconds: 0.0,
                absolute_seconds: 0.1,
                step_in_epoch: 100,
                accepted_steps: 100,
                local_seconds: 0.1,
                time_step: 1.0e-3,
                event_serial: 0,
            }),
            ..Default::default()
        };
        let lanes = GpuCanonicalStateWord {
            values: Vec4::new(10.0, 20.0, 0.0, 0.0),
        };
        let metadata = GpuCanonicalStateWord {
            values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 1.0, 101.0, 0.0),
        };
        let mut words = vec![lanes; nodes as usize];
        words.push(metadata);
        let tag = CanonicalStateReadback {
            generation: 1,
            node_count: nodes,
            sample_count: 0,
            state_count: nodes + 1,
            material_runtime_count: 0,
            integrated_count: 0,
            painted_count: 0,
            full: false,
        };
        apply_canonical_state(
            &tag,
            words,
            &request,
            &mut display,
            CanonicalStateCopy::Live,
        );
        display.release_pictures();
        display.release_pictures();
        let picture = display.picture().unwrap();
        assert_eq!((picture.values.flux[0], picture.step), (20.0, 101));
        assert_eq!(display.primary_flux[0], 20.0);

        // The integrated field's copy reads its own lane and step too.
        let mut world = World::new();
        let entity = world
            .spawn(CanonicalIntegratedReadback {
                generation: 1,
                integrated_count: 2,
            })
            .id();
        world.insert_resource(request);
        world.insert_resource(display);
        world.add_observer(receive_canonical_integrated);
        let data = [lanes, lanes, metadata]
            .iter()
            .flat_map(|word| word.values.to_array())
            .flat_map(f32::to_le_bytes)
            .collect();
        world.trigger(PacedReadbackComplete { entity, data });
        world.flush();
        let mut display = world.remove_resource::<CanonicalGpuDisplay>().unwrap();
        display.release_pictures();
        display.release_pictures();
        let integrated = display.integrated_picture().unwrap();
        assert_eq!(
            (integrated.values.clone(), integrated.step),
            (vec![20.0; 2], 101)
        );
    }

    /// The painted field a live copy carries is the device's read of the
    /// state the copy names, and nothing where a word names another state:
    /// one never read, one read a step before, or a node whose inverse
    /// failed, for which the host reads the copy itself.
    #[test]
    fn a_live_copy_carries_the_field_read_from_its_own_state() {
        let nodes = 3_u32;
        let request = CanonicalGpuRequest {
            generation: 1,
            ..Default::default()
        };
        let mut display = CanonicalGpuDisplay {
            generation: 1,
            ..Default::default()
        };
        let tag = CanonicalStateReadback {
            generation: 1,
            node_count: nodes,
            sample_count: 0,
            state_count: 2 * nodes + 1,
            material_runtime_count: 0,
            integrated_count: 0,
            painted_count: nodes,
            full: false,
        };
        // Lane 1 at step 101; the field words as `paint_node_fields` leaves
        // them, each `tags` names.
        let copy = |tags: [f32; 3]| {
            let mut words = vec![
                GpuCanonicalStateWord {
                    values: Vec4::new(10.0, 20.0, 0.0, 0.0),
                };
                nodes as usize
            ];
            words.push(GpuCanonicalStateWord {
                values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 1.0, 101.0, 0.0),
            });
            words.extend(
                tags.iter()
                    .enumerate()
                    .map(|(node, tag)| GpuCanonicalStateWord {
                        values: Vec4::new(-1.0, 5.0 + node as f32, -1.0, *tag),
                    }),
            );
            words
        };
        let current = paint_tag(1, 101);
        let painted = |tags: [f32; 3], display: &mut CanonicalGpuDisplay| {
            apply_canonical_state(
                &tag,
                copy(tags),
                &request,
                display,
                CanonicalStateCopy::Live,
            );
            display.release_pictures();
            display.release_pictures();
            let picture = display.picture().unwrap();
            assert_eq!(picture.values.flux, vec![20.0; 3]);
            (
                picture.values.field.clone(),
                display
                    .painted_field()
                    .map(|(step, field)| (step, field.to_vec())),
            )
        };
        assert_eq!(
            painted([current; 3], &mut display),
            (vec![5.0, 6.0, 7.0], Some((101, vec![5.0, 6.0, 7.0])))
        );
        for (stale, what) in [
            (
                [current, 0.0, current],
                "a word never read, or a failed inverse",
            ),
            (
                [current, paint_tag(0, 100), current],
                "a word read a step before",
            ),
            (
                [current, paint_tag(0, 101), current],
                "a word read from the other lane",
            ),
        ] {
            assert_eq!(painted(stale, &mut display), (Vec::new(), None), "{what}");
        }
        // A full snapshot's flux is not the one the field was read from.
        assert!(painted([current; 3], &mut display).1.is_some());
        let mut full = vec![GpuCanonicalStateWord::default(); nodes as usize];
        full.push(GpuCanonicalStateWord {
            values: Vec4::new(SNAPSHOT_METADATA_MAGIC, 1.0, 102.0, 0.0),
        });
        let full_tag = CanonicalStateReadback {
            state_count: nodes + 1,
            painted_count: 0,
            full: true,
            ..tag
        };
        apply_canonical_state(
            &full_tag,
            full,
            &request,
            &mut display,
            CanonicalStateCopy::Snapshot,
        );
        assert_eq!(
            display.painted_field(),
            None,
            "a snapshot painted with a live copy's field"
        );
    }

    /// The bank comes with the state snapshot and the epoch origin with the
    /// control readback, so a decode is trusted only when no clock rebase can
    /// lie between the two readbacks.
    /// RT-12 of the 2026-10-20 review: the device counts accepted steps in a
    /// u32, and past 2^32 of them, some 6.5 days at full speed, the host took
    /// the wrapped count for its own u64 one. `caught_up` never held again,
    /// so an edit's upload waited for good; a live event was scheduled some
    /// 4.29e9 steps ahead; and a snapshot was held for good.
    #[test]
    fn the_step_count_carries_on_past_the_devices_u32() {
        let wrap = 1_u64 << 32;
        let mut request = CanonicalGpuRequest::default();
        let mut display = CanonicalGpuDisplay::default();
        request
            .stats
            .completed_steps
            .store(wrap - 2, Ordering::Relaxed);
        request.desired_steps = wrap + 3;
        let control = |accepted: u32| GpuCanonicalControl {
            clock_u32: UVec4::new(0, 0, 7, accepted),
            ..Default::default()
        };
        read_canonical_control(&request.stats, &mut display, 1, &control(3));
        assert_eq!(request.stats.completed_steps(), wrap + 3);
        assert!(request.caught_up());
        assert_eq!(display.clock.unwrap().accepted_steps, wrap + 3);
        // A snapshot or a receipt from just before the wrap reads before it,
        // and the start of a run reads as itself.
        assert_eq!(unwrap_steps(wrap + 3, u32::MAX), wrap - 1);
        assert_eq!(unwrap_steps(wrap - 1, 2), wrap + 2);
        assert_eq!(unwrap_steps(0, 5), 5);
        assert_eq!(unwrap_steps(5, u32::MAX), u64::from(u32::MAX));
    }

    #[test]
    fn the_accepted_runtime_waits_for_readbacks_that_share_an_epoch() {
        let (_, _, _, operator, _, _) = temporal_plan();
        let authored = operator.initial_runtime();
        let mut display = CanonicalGpuDisplay {
            raw_material_runtime: vec![
                GpuCanonicalStateWord::default();
                authored.records().len() * TEMPORAL_RUNTIME_WORDS_PER_SLOT
            ],
            raw_state_completed_steps: 90,
            raw_state_epoch: 3,
            ..Default::default()
        };
        let clock = |accepted_steps: u64, step_in_epoch: u32| CanonicalGpuDisplayClock {
            epoch: 3,
            epoch_origin_seconds: 12.5,
            absolute_seconds: 12.5,
            step_in_epoch,
            accepted_steps,
            local_seconds: 0.0,
            time_step: 1.0e-3,
            event_serial: 0,
        };
        assert!(
            display.accepted_material_runtime(&authored).is_none(),
            "no clock yet"
        );
        display.clock = Some(clock(100, 50));
        let decoded = display
            .accepted_material_runtime(&authored)
            .expect("the snapshot sits inside the clock's epoch");
        assert_eq!(decoded.records().len(), authored.records().len());
        assert_eq!(
            decoded.records()[0]
                .drive(CanonicalMaterialDrive::MassCoefficient)
                .anchor_time(),
            12.5,
            "decoded carriers are anchored at the clock's epoch origin"
        );
        display.clock = Some(clock(85, 40));
        assert!(
            display.accepted_material_runtime(&authored).is_none(),
            "a snapshot ahead of the clock may have crossed a rebase the clock has not"
        );
        display.clock = Some(clock(100, 5));
        assert!(
            display.accepted_material_runtime(&authored).is_none(),
            "the clock's epoch began after the snapshot was taken"
        );
        // A snapshot at the epoch's first step, as an install or a handoff
        // leaves one, is the epoch's own.
        display.clock = Some(clock(100, 10));
        assert!(display.accepted_material_runtime(&authored).is_some());
        // RT-5 of the 2026-10-20 review: a rebase is encoded with the step
        // after it, so a snapshot on an epoch's last step is the old epoch's
        // while its step reads as the new epoch's first, the same as above.
        // Decoded against the new origin, its carriers stood an epoch's
        // phase off and its Switch an epoch early. Only the epoch it carries
        // tells.
        display.raw_state_epoch = 2;
        assert!(
            display.accepted_material_runtime(&authored).is_none(),
            "a snapshot taken in the epoch before is not decoded against this one's origin"
        );
        // The metadata carries the epoch's low 16 bits.
        display.raw_state_epoch = 3;
        display.clock = Some(CanonicalGpuDisplayClock {
            epoch: 0x1_0003,
            ..clock(100, 10)
        });
        assert!(display.accepted_material_runtime(&authored).is_some());
    }

    /// The metadata word's second lane carries the accepted lane and the
    /// epoch's low 16 bits, as the shader and the packer write it.
    #[test]
    fn a_snapshot_metadata_word_carries_its_lane_step_and_epoch() {
        let word = |slot_and_epoch: f32| GpuCanonicalStateWord {
            values: Vec4::new(SNAPSHOT_METADATA_MAGIC, slot_and_epoch, 7.0, 2.0),
        };
        let step = 7 + (2 << 16);
        assert_eq!(snapshot_metadata(word(0.0)), Some((0, step, 0)));
        assert_eq!(snapshot_metadata(word(1.0)), Some((1, step, 0)));
        assert_eq!(snapshot_metadata(word(7.0)), Some((1, step, 3)));
        assert_eq!(snapshot_metadata(word(131_071.0)), Some((1, step, 0xffff)));
        assert_eq!(snapshot_metadata(word(131_072.0)), None);
        assert_eq!(snapshot_metadata(word(-1.0)), None);
        assert_eq!(snapshot_metadata(word(2.5)), None);
    }

    /// Cleared with steps still outstanding, as a scene replacement drops a
    /// running generation, the request is caught up: the next generation's
    /// upload waits on that and would otherwise wait forever.
    #[test]
    fn a_cleared_request_owes_no_steps() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            request.install(
                &mut assets,
                &mut commands,
                plan(OuterBoundaryCondition::Reflecting),
            );
            request.request_steps(40);
            assert!(!request.caught_up());
            request.clear(&mut assets, &mut commands);
            assert!(request.caught_up());
            assert!(request.buffer_handles().is_none());
        });
    }

    /// Found with the protocol model beside the runtime: a request cleared
    /// after its generation failed still read as failed, and the scene opened
    /// next took the failure for its own.
    #[test]
    fn a_cleared_request_forgets_its_failure() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            request.install(
                &mut assets,
                &mut commands,
                plan(OuterBoundaryCondition::Reflecting),
            );
            // As the status readback reports a latched failure.
            request
                .stats
                .failure
                .store(CANONICAL_FAILURE_NON_FINITE, Ordering::Relaxed);
            request
                .stats
                .status
                .store(GPU_STATUS_FAILED, Ordering::Relaxed);
            assert!(request.failed());
            request.clear(&mut assets, &mut commands);
            assert!(!request.failed(), "the dropped generation's failure stayed");
            assert!(request.caught_up());
        });
    }

    #[test]
    fn a_cleared_failure_resumes_from_the_accepted_clock() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            request.install(
                &mut assets,
                &mut commands,
                plan(OuterBoundaryCondition::Reflecting),
            );
            let accepted = request.stats().completed_steps();
            // Three steps encoded and reported retired, the first of them
            // failed; none committed.
            request.request_steps(3);
            request.stats().retire(accepted + 3);
            request
                .stats()
                .failure
                .store(CANONICAL_FAILURE_NON_FINITE, Ordering::Relaxed);
            let cleared = request.cleared_failures;
            request.clear_failure(&mut assets, &mut commands).unwrap();
            assert_eq!(request.requested_steps(), accepted);
            assert_eq!(request.stats().retired_steps(), accepted);
            assert_ne!(
                request.cleared_failures, cleared,
                "the render world must rewind too"
            );
        });
    }

    #[test]
    fn a_report_for_a_replaced_generation_paces_nothing() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut request = CanonicalGpuRequest::default();
        let replaced = request.stats().clone();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            request.install(
                &mut assets,
                &mut commands,
                plan(OuterBoundaryCondition::Reflecting),
            );
        });
        let installed = request.stats().retired_steps();
        assert_eq!(installed, request.stats().completed_steps());
        replaced.retire(installed + 1_000);
        assert_eq!(request.stats().retired_steps(), installed);
    }

    fn plan(boundary: OuterBoundaryCondition) -> CanonicalGpuPlan {
        plan_with_trace_lane(boundary, true)
    }

    /// GPU-7 of the 2026-10-20 review: a plan with a buffer past what the
    /// device binds or allocates is refused before any buffer is made, the
    /// buffer named; one that fits is admitted, and so is every plan where no
    /// device's limits are known.
    #[test]
    fn a_plan_past_the_device_limits_is_refused() {
        let plan = plan(OuterBoundaryCondition::SecondOrderOutgoing);
        let (largest_name, largest) = plan
            .buffer_bytes()
            .into_iter()
            .max_by_key(|(_, bytes)| *bytes)
            .unwrap();
        let limits = |binding: usize, buffer: usize| {
            Some(CanonicalGpuLimits {
                max_storage_buffer_binding_size: binding as u64,
                max_buffer_size: buffer as u64,
                max_compute_workgroups_per_dimension: 65_535,
            })
        };
        let upload = CanonicalGpuUpload::from(plan);
        let mut request = CanonicalGpuRequest::default();
        assert_eq!(request.admit(&upload, None), Ok(()));
        request.set_limits(limits(largest, largest));
        assert_eq!(request.admit(&upload, None), Ok(()));
        for (binding, buffer) in [(largest - 1, 1 << 40), (1 << 40, largest - 1)] {
            request.set_limits(limits(binding, buffer));
            let refusal = request.admit(&upload, None).unwrap_err();
            assert!(
                refusal.contains(&format!("{largest_name} buffer"))
                    && refusal.contains("this device binds"),
                "{refusal}"
            );
        }
    }

    /// C8.2: a pass needing more workgroups than a dimension holds is refused
    /// before any buffer is made, as a buffer past the binding limit is. At
    /// the device's 65,535 a pass of 128-wide groups takes 8,388,480 items
    /// and not one more; a plan's widest pass is its scratch clear's; the
    /// wall's passes, a workgroup a trace node, are held to the same limit.
    #[test]
    fn a_plan_past_the_workgroups_a_dimension_holds_is_refused() {
        let limits = |groups: u32| CanonicalGpuLimits {
            max_storage_buffer_binding_size: 1 << 40,
            max_buffer_size: 1 << 40,
            max_compute_workgroups_per_dimension: groups,
        };
        let width = CANONICAL_GPU_WORKGROUP_SIZE;
        assert_eq!(
            limits(65_535).admit_dispatch("pass", 8_388_480, width),
            Ok(())
        );
        let refusal = limits(65_535)
            .admit_dispatch("pass", 8_388_481, width)
            .unwrap_err();
        assert!(
            refusal.contains("65536 workgroups") && refusal.contains("65535"),
            "{refusal}"
        );

        let plan = plan(OuterBoundaryCondition::SecondOrderOutgoing);
        assert_eq!(plan.widest_dispatch(), plan.scratch.len());
        let widest = plan.widest_dispatch().div_ceil(width as usize) as u32;
        let trace = plan.trace_count as u32;
        assert!(trace < widest, "a trace of {trace} against {widest}");
        let upload = CanonicalGpuUpload::from(plan);
        let mut request = CanonicalGpuRequest::default();
        request.set_limits(Some(limits(widest)));
        assert_eq!(request.admit(&upload, None), Ok(()));
        for (limit, pass) in [(widest - 1, "widest pass"), (trace - 1, "wall passes")] {
            request.set_limits(Some(limits(limit)));
            let refusal = request.admit(&upload, None).unwrap_err();
            assert!(refusal.contains(pass), "{limit}: {refusal}");
        }
    }

    /// C8.2: a live event's upload is walked by a pass of its own length,
    /// which the plan cannot bound; past the limit the event is refused.
    #[test]
    fn a_live_event_past_the_workgroups_a_dimension_holds_is_refused() {
        let plan = plan(OuterBoundaryCondition::Reflecting);
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            let (nodes, samples, step) = (plan.node_count, plan.sample_count, plan.time_step);
            let patch = || {
                CanonicalGpuLiveEvent::linear_loss_patch(
                    step,
                    &vec![0.0; nodes],
                    &vec![0.0; samples],
                    2,
                )
                .unwrap()
            };
            let groups = patch()
                .upload
                .len()
                .div_ceil(CANONICAL_GPU_WORKGROUP_SIZE as usize) as u32;
            for (limit, admitted) in [(groups - 1, false), (groups, true)] {
                let mut request = CanonicalGpuRequest::default();
                request.install(&mut assets, &mut commands, plan.clone());
                request.set_limits(Some(CanonicalGpuLimits {
                    max_storage_buffer_binding_size: 1 << 40,
                    max_buffer_size: 1 << 40,
                    max_compute_workgroups_per_dimension: limit,
                }));
                let outcome = request.queue_live_event(&mut assets, patch());
                assert_eq!(outcome.is_ok(), admitted, "{limit}: {:?}", outcome.err());
            }
        });
    }

    /// C8.2: the wall's per-mode passes are dispatched by the trace's count,
    /// so a boundary with more modes than trace nodes is refused.
    #[test]
    fn a_wall_with_more_modes_than_trace_nodes_is_refused() {
        assert_eq!(modes_within_trace(3, 4), Ok(()));
        assert_eq!(modes_within_trace(4, 4), Ok(()));
        assert!(matches!(
            modes_within_trace(5, 4),
            Err(CanonicalGpuBuildError::InvalidLayout(_))
        ));
    }

    /// The handles take the time-driven path from the bit the shader reads.
    #[test]
    fn the_handles_read_the_time_driven_path_where_the_shader_does() {
        let fixed = plan(OuterBoundaryCondition::Reflecting);
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        let mut assets = world.resource_mut::<Assets<ShaderBuffer>>();
        let mut plan = fixed;
        for temporal in [false, true] {
            plan.control.runtime_slots.w = if temporal { TEMPORAL_ENABLED } else { 0 };
            let handles = add_canonical_buffers(&mut assets, plan.clone().into()).handles;
            assert_eq!(handles.temporal, temporal);
        }
    }

    /// A pulse packs its start against the epoch origin, kept small as the
    /// shader keeps it, and its carrier unanchored, since that counts from the
    /// pulse's centre. A pulsed pin owns a window right after the drives.
    #[test]
    fn a_pulse_packs_its_start_against_the_epoch_and_its_pin_a_window() {
        let flat = PulseEnvelope::FlatTop {
            duration: 0.6,
            edge: 0.2,
        };
        let carrier = [0.0, 1.0, 2.0, 0.5];
        let origin = 40.0;
        let window = |signal| gpu_pulse_window(signal, origin).unwrap().unwrap();
        let ahead = window(TimeSignal::pulsed(carrier, flat, 41.25, 0.0));
        assert_eq!(ahead.window, Vec4::new(1.25, 0.0, 0.3, 0.2));
        assert_eq!(ahead.shape, PULSE_FLAT_TOP);
        // A train that started long ago is carried within one repeat before
        // the origin: -36.9 s is -0.5 s modulo 0.7 s.
        let train = window(TimeSignal::pulsed(carrier, flat, 3.1, 0.7));
        assert!((f64::from(train.window.x) + 0.5).abs() < 1.0e-6);
        // A single pulse long over rests where it cannot come round again.
        let over = window(TimeSignal::pulsed(carrier, flat, 2.0, 0.0));
        assert_eq!(over.window.x, -1.6);
        let gaussian = window(TimeSignal::pulsed(
            carrier,
            PulseEnvelope::Gaussian { width: 0.05 },
            origin,
            0.0,
        ));
        assert_eq!(
            (gaussian.window.z, gaussian.window.w, gaussian.shape),
            (0.2, 0.05, PULSE_GAUSSIAN)
        );
        let sinc = window(TimeSignal::pulsed(
            carrier,
            PulseEnvelope::Sinc {
                bandwidth_hz: 2.0,
                lobes: 3,
            },
            origin,
            0.0,
        ));
        assert_eq!(
            (sinc.window.z, sinc.window.w, sinc.shape),
            (0.75, 2.0, PULSE_SINC)
        );
        assert!(
            gpu_pulse_window(TimeSignal::harmonic(0.0, 1.0, 2.0, 0.5), origin)
                .unwrap()
                .is_none()
        );

        let clock = CanonicalGpuClock {
            epoch: 1,
            epoch_origin_seconds: origin,
            step_in_epoch: 0,
            time_step: 1.0e-3,
        };
        let pulse = TimeSignal::pulsed(carrier, flat, 41.25, 0.0);
        let words = gpu_drive(CanonicalRateDrive::Direct(pulse), clock).unwrap();
        assert_eq!(
            (words[1].data.x, words[1].data.z),
            (DRIVE_PULSE, PULSE_FLAT_TOP)
        );
        assert_eq!(words[2].data, float_word(ahead.window).data);
        assert!(words[..3] == words[3..]);
        // The carrier is not anchored at the origin, as a harmonic's is.
        assert_eq!(f32::from_bits(words[0].data.w), 0.5);
        let harmonic = gpu_drive(
            CanonicalRateDrive::Direct(TimeSignal::harmonic(0.0, 1.0, 2.37, 0.5)),
            clock,
        )
        .unwrap();
        assert_eq!(harmonic[1].data.x, DRIVE_HARMONIC);
        assert_ne!(f32::from_bits(harmonic[0].data.w), 0.5);
        assert_eq!(harmonic[2].data, UVec4::ZERO);
        // A patch's records are relative to t = 0, the start's low half in
        // the runtime word.
        let patch = gpu_drive(
            CanonicalRateDrive::Direct(TimeSignal::pulsed(carrier, flat, 1234.567, 0.0)),
            CanonicalGpuClock::initial(1.0e-3).unwrap(),
        )
        .unwrap();
        let (high, low) = (
            f32::from_bits(patch[2].data.x),
            f32::from_bits(patch[1].data.w),
        );
        assert!(low != 0.0 && (f64::from(high) + f64::from(low) - 1234.567).abs() < 1.0e-9);

        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            7,
        )
        .unwrap();
        let pin = TimeSignal::pulsed(
            [0.1, 0.0, 1.0, 0.0],
            PulseEnvelope::Gaussian { width: 0.05 },
            41.0,
            0.0,
        );
        let mut prescribed = vec![None; operator.degrees_of_freedom()];
        prescribed[0] = Some(pin);
        prescribed[1] = Some(TimeSignal::ZERO);
        let mut forcing = CanonicalForcing::from_prescribed(&operator, prescribed).unwrap();
        forcing
            .push_source(
                CanonicalSource::direct(&operator, operator.primary_mass().to_vec(), pulse)
                    .unwrap(),
            )
            .unwrap();
        let clock = CanonicalGpuClock {
            time_step: 0.8 * operator.maximum_time_step(),
            ..clock
        };
        let state = CanonicalWaveState::zero(&operator, clock.time_step).unwrap();
        let plan = CanonicalGpuPlan::compile(&operator, &state, &forcing, clock).unwrap();
        let flags = plan.nodes[0].boundary.z;
        assert_eq!(flags & 1, 1);
        assert_eq!((flags >> PRESCRIBED_SHAPE_SHIFT) & 3, PULSE_GAUSSIAN);
        assert_eq!(flags >> PRESCRIBED_RECORD_SHIFT, 1);
        assert_eq!(plan.nodes[1].boundary.z, 1);
        assert_eq!(plan.nodes[2].boundary.z, 0);
        let word =
            plan.control.table_offsets.y as usize + DRIVE_WORDS * plan.control.counts_c.z as usize;
        assert_eq!(
            plan.tables[word].data,
            float_word(gpu_pulse_window(pin, origin).unwrap().unwrap().window).data
        );
        assert_eq!(plan.control.table_offsets.x as usize, word + 1);
    }

    /// A node's source rows are compared as they are packed, one entry after
    /// another: read at the force rows' slice stride, every entry past the
    /// first was some other word, so two packers that disagreed on a second
    /// overlapping source agreed (VER-36 of the 2026-10-20 review).
    #[test]
    fn a_differing_second_source_entry_is_found() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            7,
        )
        .unwrap();
        let dt = 0.8 * operator.maximum_time_step();
        let state = CanonicalWaveState::zero(&operator, dt).unwrap();
        let mut forcing = CanonicalForcing::none(&operator);
        for frequency in [1.5, 2.5] {
            forcing
                .push_source(
                    CanonicalSource::direct(
                        &operator,
                        operator.primary_mass().to_vec(),
                        TimeSignal::harmonic(0.1, 0.2, frequency, 0.3),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let plan = CanonicalGpuPlan::compile(
            &operator,
            &state,
            &forcing,
            CanonicalGpuClock::initial(dt).unwrap(),
        )
        .unwrap();
        let node = plan.nodes[0];
        assert_eq!(node.ranges.w, 2, "each node carries both sources");
        assert!(plan.table_differences(&plan.clone()).is_empty());
        let mut edited = plan.clone();
        edited.tables[node.ranges.z as usize + 1].data.z ^= 1;
        assert_eq!(plan.table_differences(&edited), vec!["source rows"]);
    }

    /// `inverted` builds the state a fixed generation packs; without it, the
    /// state a driven one packs, whose trace the device sweeps.
    fn plan_with_trace_lane(boundary: OuterBoundaryCondition, inverted: bool) -> CanonicalGpuPlan {
        plan_with_state(boundary, inverted, |_, state| state)
    }

    /// The same, from the zero state as `adjust` leaves it.
    fn plan_with_state(
        boundary: OuterBoundaryCondition,
        inverted: bool,
        adjust: impl FnOnce(&CanonicalWaveOperator, CanonicalWaveState) -> CanonicalWaveState,
    ) -> CanonicalGpuPlan {
        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, boundary).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            7,
        )
        .unwrap();
        let dt = 0.8 * operator.maximum_time_step();
        let state = if inverted {
            CanonicalWaveState::zero(&operator, dt)
        } else {
            CanonicalWaveState::zero_for_backend(&operator, dt)
        }
        .unwrap();
        let state = adjust(&operator, state);
        let mut forcing = CanonicalForcing::none(&operator);
        forcing
            .push_source(
                CanonicalSource::direct(
                    &operator,
                    operator.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.1, 0.2, 1.5, 0.3),
                )
                .unwrap(),
            )
            .unwrap();
        CanonicalGpuPlan::compile(
            &operator,
            &state,
            &forcing,
            CanonicalGpuClock::initial(dt).unwrap(),
        )
        .unwrap()
    }

    type TemporalFixture = (
        TopologyScene,
        Meshed,
        QuadraticWaveOperator,
        CanonicalTemporalWaveOperator,
        CanonicalTemporalWaveState,
        CanonicalGpuPlan,
    );

    fn temporal_plan() -> TemporalFixture {
        temporal_plan_with(|_| {})
    }

    /// The fixture's travelling mass modulation under a flat-top train and
    /// its time-crystal stiffness under one Gaussian pulse.
    fn gated_temporal_plan() -> TemporalFixture {
        temporal_plan_with(|material| {
            material.mass_law.gate = Some(PulseTrain {
                envelope: PulseEnvelope::FlatTop {
                    duration: 0.6,
                    edge: 0.15,
                },
                start: 0.2,
                repeat: 1.1,
            });
            material.stiffness_law.gate = Some(PulseTrain {
                envelope: PulseEnvelope::Gaussian { width: 0.08 },
                start: 0.35,
                repeat: 0.0,
            });
        })
    }

    fn temporal_plan_with(edit: impl FnOnce(&mut funfern_core::Material)) -> TemporalFixture {
        let mut scene = initial();
        let material = &mut scene.materials[0];
        material.mass_law.drive = TimeDrive::TravellingModulation {
            depth: ScalarField::constant(0.24),
            frequency_hz: ScalarField::constant(0.8),
            phase_radians: ScalarField::constant(0.31),
            wavenumber: ScalarField::constant(2.7),
            angle_radians: ScalarField::constant(-0.4),
        };
        material.mass_law.alternate = Some(ScalarField::constant(1.8));
        material.mass_law.inverted = true;
        material.stiffness_law.drive = TimeDrive::TimeCrystal {
            depth: ScalarField::constant(0.17),
            frequency_hz: ScalarField::constant(0.6),
            phase_radians: ScalarField::constant(-0.23),
            sharpness: ScalarField::constant(3.2),
        };
        material.stiffness_law.alternate = Some(ScalarField::constant(0.75));
        edit(material);

        let mut fixed_scene = scene.clone();
        for material in &mut fixed_scene.materials {
            material.mass_law = CoefficientLaw::linear();
            material.stiffness_law = CoefficientLaw::linear();
            for loss in [&mut material.electric_loss, &mut material.magnetic_loss]
                .into_iter()
                .flatten()
            {
                loss.law = funfern_core::DampingLaw::constant();
            }
        }
        let mesh = meshed(
            &fixed_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &fixed_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            31,
        )
        .unwrap();
        let time_step = 0.4 * operator.maximum_time_step();
        let primary = operator
            .base()
            .primary_mass()
            .iter()
            .enumerate()
            .map(|(index, mass)| mass * (0.04 + 0.03 * (index as f64 * 0.37).sin()))
            .collect();
        let complementary = operator
            .base()
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, _)| {
                Point2::new(
                    0.017 * (index as f64 * 0.13).cos(),
                    -0.012 * (index as f64 * 0.17).sin(),
                )
            })
            .collect();
        let mut state =
            CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary).unwrap();
        state
            .runtime_mut()
            .begin_switch(scene.materials[0].id, true, 0.0, 1.3)
            .unwrap();
        let plan = CanonicalGpuPlan::compile_temporal_bulk(
            &operator,
            &state,
            CanonicalGpuClock::initial(time_step).unwrap(),
        )
        .unwrap();
        (scene, mesh, scalar, operator, state, plan)
    }

    #[test]
    fn manifest_uses_portable_bindings_and_separate_candidate_lanes() {
        let plan = plan(OuterBoundaryCondition::Reflecting);
        assert_eq!(plan.manifest.version, CANONICAL_GPU_LAYOUT_VERSION);
        assert_eq!(plan.manifest.storage_bindings, 8);
        assert_eq!(plan.manifest.state_word_stride, 16);
        assert_eq!(plan.manifest.candidate_primary_lane, 1);
        assert_eq!(plan.manifest.candidate_complementary_lane, 2);
        assert_eq!(plan.manifest.candidate_auxiliary_lane, 1);
        assert_eq!(plan.manifest.temporal, None);
        assert_eq!(plan.control.runtime_slots.z, 0);
        assert_eq!(plan.control.runtime_slots.w, 0);
        assert_eq!(plan.state.len(), plan.control.counts_a.w as usize + 1);
        let metadata = plan.state.last().unwrap().values.to_array();
        assert_eq!(metadata[0], SNAPSHOT_METADATA_MAGIC);
        assert_eq!(metadata[1], 0.0);
        assert_eq!(metadata[2] as u32, plan.control.clock_u32.w & 0xffff);
        assert_eq!(metadata[3] as u32, plan.control.clock_u32.w >> 16);
        assert!(plan.manifest.bytes.steady_bytes() > plan.manifest.bytes.state);
    }

    #[test]
    fn rust_and_wgsl_layout_manifests_match_exactly() {
        let shader = include_str!("canonical_wave.wgsl");
        for declaration in [
            "const LAYOUT_VERSION: u32 = 7u;",
            "const STATE_WORD_STRIDE: u32 = 16u;",
            "const NODE_STRIDE: u32 = 96u;",
            "const SAMPLE_STRIDE: u32 = 112u;",
            "const TABLE_WORD_STRIDE: u32 = 16u;",
            "const SNAPSHOT_METADATA_MAGIC: f32 = 8675309.0;",
        ] {
            assert!(shader.contains(declaration), "missing {declaration}");
        }
        assert_eq!(GpuCanonicalStateWord::min_size().get() as usize, 16);
        assert_eq!(GpuCanonicalNode::min_size().get() as usize, 96);
        assert_eq!(GpuCanonicalSample::min_size().get() as usize, 112);
        assert_eq!(GpuCanonicalTableWord::min_size().get() as usize, 16);
        assert_eq!(size_of::<GpuCanonicalControl>(), 304);
        assert_eq!(GpuCanonicalControl::min_size().get() as usize, 304);
        naga::front::wgsl::parse_str(shader).unwrap();
    }

    #[test]
    fn temporal_tables_match_the_f64_material_maps_at_every_kdk_stage() {
        let (_, _, _, operator, state, mut plan) = temporal_plan();
        let manifest = plan.manifest.temporal.unwrap();
        assert_eq!(
            manifest.primary_record_count,
            operator.base().primary_contributions().len()
        );
        assert_eq!(manifest.complementary_record_count, plan.sample_count);
        assert_eq!(
            manifest.runtime_record_count,
            state.runtime().records().len()
        );
        assert_eq!(manifest.coefficient_words, TEMPORAL_COEFFICIENT_WORDS);
        assert_eq!(plan.control.runtime_slots.w, TEMPORAL_ENABLED);
        assert_eq!(
            plan.control.runtime_slots.z as usize,
            manifest.header_offset
        );
        assert_eq!(
            plan.control.clock_f32.w,
            (state.integrator().ceiling() * operator.maximum_time_step()) as f32
        );

        for time in [0.0, 0.5 * state.time_step(), state.time_step(), 0.73] {
            let expected_mass = operator.primary_mass_at(time, state.runtime()).unwrap();
            for (node, expected) in expected_mass.into_iter().enumerate() {
                let actual = packed_primary_mass(&plan, node, time as f32) as f64;
                assert!((actual - expected).abs() < 3.0e-5 * expected.abs().max(1.0));
            }

            let flux = operator
                .base()
                .constitutive_samples()
                .iter()
                .enumerate()
                .map(|(index, _)| Point2::new(0.1 + index as f64 * 1.0e-4, -0.07))
                .collect::<Vec<_>>();
            let expected = operator
                .complementary_field_at(&flux, time, state.runtime())
                .unwrap();
            let fixed = operator.base().complementary_field(&flux).unwrap();
            for index in 0..plan.sample_count {
                let word = plan.samples[index].nodes_b.w as usize;
                let factor = packed_temporal_factor(&plan, word, time as f32) as f64;
                let actual = fixed[index] / factor;
                assert!((actual.x - expected[index].x).abs() < 3.0e-5);
                assert!((actual.y - expected[index].y).abs() < 3.0e-5);
            }
        }

        plan.stage_grid_filter(0.1, 1).unwrap();
        assert_eq!(plan.manifest.event_dispatches, 9);
    }

    /// Inside and between the pulses of both gates, and in the train's second
    /// pulse, the packed tables give the f64 maps.
    #[test]
    fn gated_tables_match_the_f64_material_maps_in_and_between_pulses() {
        let (_, _, _, operator, state, plan) = gated_temporal_plan();
        let flux = operator
            .base()
            .constitutive_samples()
            .iter()
            .enumerate()
            .map(|(index, _)| Point2::new(0.1 + index as f64 * 1.0e-4, -0.07))
            .collect::<Vec<_>>();
        let fixed = operator.base().complementary_field(&flux).unwrap();
        for time in [0.1, 0.27, 0.41, 0.5, 0.73, 0.95, 1.37, 1.6] {
            let expected_mass = operator.primary_mass_at(time, state.runtime()).unwrap();
            for (node, expected) in expected_mass.into_iter().enumerate() {
                let actual = packed_primary_mass(&plan, node, time as f32) as f64;
                assert!(
                    (actual - expected).abs() < 3.0e-5 * expected.abs().max(1.0),
                    "node {node} at {time}: {actual} against {expected}"
                );
            }
            let expected = operator
                .complementary_field_at(&flux, time, state.runtime())
                .unwrap();
            for index in 0..plan.sample_count {
                let word = plan.samples[index].nodes_b.w as usize;
                let factor = packed_temporal_factor(&plan, word, time as f32) as f64;
                let actual = fixed[index] / factor;
                assert!((actual.x - expected[index].x).abs() < 3.0e-5, "at {time}");
                assert!((actual.y - expected[index].y).abs() < 3.0e-5, "at {time}");
            }
        }
    }

    #[test]
    fn a_gate_packs_one_window_per_lane_and_its_shape_in_its_records() {
        let (_, _, _, _, _, plan) = gated_temporal_plan();
        let header = plan.tables[plan.control.runtime_slots.z as usize].data;
        let shape = plan.tables[plan.control.runtime_slots.z as usize + 1].data;
        assert_eq!(shape.z as usize, TEMPORAL_RUNTIME_WORDS_PER_MATERIAL);
        let root = header.w as usize;
        let window =
            |lane: usize| bits_vec4(plan.tables[root + TEMPORAL_RUNTIME_GATE_WORD + lane].data);
        assert_eq!(window(0), Vec4::new(0.2, 1.1, 0.3, 0.15));
        assert_eq!(window(1), Vec4::new(0.35, 0.0, 0.32, 0.08));
        // Loss lanes carry no drive here, so no gate either.
        assert_eq!(window(2), Vec4::ZERO);
        assert_eq!(window(3), Vec4::ZERO);
        let records = temporal_coefficient_records(&plan, header).unwrap();
        assert!(!records.is_empty());
        for record in records {
            let metadata = record[0].data;
            assert_ne!(metadata.w & TEMPORAL_GATED, 0);
            let expected = if metadata.y == 0 {
                PULSE_FLAT_TOP
            } else {
                PULSE_GAUSSIAN
            };
            assert_eq!((metadata.w >> TEMPORAL_GATE_SHAPE_SHIFT) & 3, expected);
        }
    }

    /// The rebase moves each gate's start with the origin, a train's back
    /// within one repeat of it, so every gated factor keeps its absolute
    /// trajectory, the train's next pulse included.
    #[test]
    fn a_rebase_keeps_every_gate_on_absolute_time() {
        let (_, _, _, _, _, mut plan) = gated_temporal_plan();
        let elapsed = 1.37_f32;
        let probes = [0.03_f32, 0.12, 0.25, 0.4];
        let factors = |plan: &CanonicalGpuPlan, offset: f32| {
            probes
                .iter()
                .flat_map(|probe| {
                    (0..plan.sample_count).map(move |sample| {
                        packed_temporal_factor(
                            plan,
                            plan.samples[sample].nodes_b.w as usize,
                            offset + probe,
                        )
                    })
                })
                .chain(probes.iter().flat_map(|probe| {
                    (0..plan.node_count)
                        .map(move |node| packed_primary_mass(plan, node, offset + probe))
                }))
                .collect::<Vec<_>>()
        };
        let before = factors(&plan, elapsed);
        rebase_packed_temporal_runtime(&mut plan, elapsed);
        let header = plan.tables[plan.control.runtime_slots.z as usize].data;
        let train = bits_vec4(plan.tables[header.w as usize + TEMPORAL_RUNTIME_GATE_WORD].data);
        assert!((-1.1..=0.0).contains(&train.x), "{train}");
        for (actual, expected) in factors(&plan, 0.0).into_iter().zip(before) {
            assert!((actual - expected).abs() < 3.0e-6 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn a_gated_drive_takes_a_generation_rather_than_a_patch() {
        let (_, _, _, _, _, current) = gated_temporal_plan();
        let (_, _, _, _, _, target) = gated_temporal_plan();
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &target, 13).is_err());
        let (_, _, _, _, _, ungated) = temporal_plan();
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&ungated, &current, 13).is_err());
    }

    #[test]
    fn packed_f32_temporal_kdk_matches_the_f64_bulk_reference() {
        let (_, _, _, operator, state, plan) = temporal_plan();
        // The packed mirror steps the leapfrog: it checks what the tables
        // hold, not the integrator, whose fourth-order passes the canonical
        // GPU examples hold to the reference.
        let mut state = state.with_integrator(CanonicalIntegrator::Leapfrog);
        let (actual_primary, actual_complementary) = packed_temporal_step(&plan);
        state.step(&operator).unwrap();
        for (actual, expected) in actual_primary.iter().zip(state.primary_flux()) {
            let scale = expected.abs().max(1.0e-4);
            assert!((*actual as f64 - expected).abs() < 8.0e-5 * scale);
        }
        for (actual, expected) in actual_complementary.iter().zip(state.complementary_flux()) {
            let x_scale = expected.x.abs().max(1.0e-4);
            let y_scale = expected.y.abs().max(1.0e-4);
            assert!((actual[0] as f64 - expected.x).abs() < 8.0e-5 * x_scale);
            assert!((actual[1] as f64 - expected.y).abs() < 8.0e-5 * y_scale);
        }
    }

    #[test]
    fn temporal_runtime_rebase_preserves_drive_and_switch_trajectories() {
        let (_, _, _, _, _, mut plan) = temporal_plan();
        let elapsed = 0.71_f32;
        let probe = 0.19_f32;
        let before = (0..plan.node_count)
            .map(|node| packed_primary_mass(&plan, node, elapsed + probe))
            .collect::<Vec<_>>();
        let complementary_before = (0..plan.sample_count)
            .map(|sample| {
                packed_temporal_factor(
                    &plan,
                    plan.samples[sample].nodes_b.w as usize,
                    elapsed + probe,
                )
            })
            .collect::<Vec<_>>();
        rebase_packed_temporal_runtime(&mut plan, elapsed);
        for (node, expected) in before.into_iter().enumerate() {
            let actual = packed_primary_mass(&plan, node, probe);
            assert!((actual - expected).abs() < 3.0e-6 * expected.abs().max(1.0));
        }
        for (sample, expected) in complementary_before.into_iter().enumerate() {
            let actual =
                packed_temporal_factor(&plan, plan.samples[sample].nodes_b.w as usize, probe);
            assert!((actual - expected).abs() < 3.0e-6 * expected.abs().max(1.0));
        }
    }

    /// A pumped medium's field law, if any: Kerr on the mass row, or a
    /// saturable stiffness, which the fourth-order step takes in its kick
    /// form.
    #[derive(Clone, Copy, Debug)]
    enum MediaLaw {
        Linear,
        Kerr,
        Saturable,
    }

    fn media_plan(boundary: OuterBoundaryCondition, kerr: bool) -> CanonicalGpuPlan {
        let law = if kerr {
            MediaLaw::Kerr
        } else {
            MediaLaw::Linear
        };
        media_plan_stepping(boundary, law, CanonicalWallStep::HalfKicks)
    }

    fn media_plan_stepping(
        boundary: OuterBoundaryCondition,
        law: MediaLaw,
        wall_step: CanonicalWallStep,
    ) -> CanonicalGpuPlan {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(0.9),
            phase_radians: ScalarField::constant(0.1),
        };
        match law {
            MediaLaw::Linear => {}
            MediaLaw::Kerr => {
                scene.materials[0].mass_law.field = funfern_core::FieldLaw::Polynomial {
                    chi1: ScalarField::constant(0.0),
                    chi2: ScalarField::constant(0.8),
                    amplitude_bound: None,
                };
            }
            MediaLaw::Saturable => {
                scene.materials[0].stiffness_law.field = funfern_core::FieldLaw::Saturable {
                    chi: ScalarField::constant(6.0),
                    saturation: ScalarField::constant(0.3),
                };
            }
        }
        let mut fixed_scene = scene.clone();
        fixed_scene.materials[0].mass_law = CoefficientLaw::linear();
        fixed_scene.materials[0].stiffness_law = CoefficientLaw::linear();
        let mesh = meshed(
            &fixed_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &fixed_scene, boundary).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            31,
        )
        .unwrap();
        let time_step = 0.4 * operator.maximum_time_step();
        let state = CanonicalTemporalWaveState::zero(&operator, time_step)
            .unwrap()
            .with_wall_step(wall_step);
        CanonicalGpuPlan::compile_temporal(
            &operator,
            &state,
            &CanonicalForcing::none(operator.base()),
            CanonicalGpuClock::initial(time_step).unwrap(),
        )
        .unwrap()
    }

    /// A driven generation's wall steps by the trapezoid rule as a fixed
    /// one's does, its trace swept at each stage's mass: one solve over the
    /// whole step, its sweeps counted for that duration, where the half kicks
    /// take two over half a step each; on a nonlinear wall the Newton budget
    /// of them where the half kicks take it twice, after a field pass; and
    /// the kick form three passes for the wall's rate before its second
    /// kick. A first-order wall steps in the nodal kicks.
    /// GPU-9 of the 2026-10-20 review: a scene without a wall kicks plainly
    /// whatever its wall step, as the reference does. Flagged for the
    /// trapezoid rule, its pins' work was booked by that rule's kick.
    #[test]
    fn a_scene_without_walls_takes_no_trapezoid_flag() {
        for (boundary, walls) in [
            (OuterBoundaryCondition::Reflecting, false),
            (OuterBoundaryCondition::FirstOrderOutgoing, true),
            (OuterBoundaryCondition::SecondOrderOutgoing, true),
        ] {
            let plan = plan(boundary);
            assert_eq!(
                plan.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG != 0,
                walls,
                "{boundary:?}"
            );
        }
    }

    #[test]
    fn a_driven_wall_takes_one_solve_a_step_under_the_trapezoid_rule() {
        let second_order = OuterBoundaryCondition::SecondOrderOutgoing;
        let first_order = OuterBoundaryCondition::FirstOrderOutgoing;
        let halves =
            media_plan_stepping(second_order, MediaLaw::Linear, CanonicalWallStep::HalfKicks);
        let trapezoid =
            media_plan_stepping(second_order, MediaLaw::Linear, CanonicalWallStep::Trapezoid);
        assert!(!trapezoid.trace_direct);
        assert_ne!(
            trapezoid.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG,
            0
        );
        assert_ne!(trapezoid.control.boundary_offsets.w & FOURTH_ORDER_FLAG, 0);
        assert_eq!(trapezoid.control.boundary_offsets.w & KICK_FORM_FLAG, 0);
        assert!(trapezoid.trace_sweeps >= halves.trace_sweeps);
        assert_eq!(
            trapezoid.manifest.dispatches_per_step,
            halves.manifest.dispatches_per_step - (6 + 4 * halves.trace_sweeps)
                + (2 + 3 + 2 * trapezoid.trace_sweeps + 4)
        );
        let newton = |sweeps: usize| NONLINEAR_TRACE_SOLVES * (3 + 2 * sweeps);
        for (law, form) in [(MediaLaw::Kerr, 4), (MediaLaw::Saturable, 3)] {
            let halves = media_plan_stepping(second_order, law, CanonicalWallStep::HalfKicks);
            let trapezoid = media_plan_stepping(second_order, law, CanonicalWallStep::Trapezoid);
            let flags = trapezoid.control.boundary_offsets.w;
            assert_ne!(flags & NONLINEAR_TRACE_FLAG, 0, "{law:?}");
            assert_eq!(flags & KICK_FORM_FLAG != 0, form == 3, "{law:?}");
            assert_eq!(
                trapezoid.manifest.dispatches_per_step,
                halves.manifest.dispatches_per_step - 2 * (1 + newton(halves.trace_sweeps))
                    + (1 + 2 + newton(trapezoid.trace_sweeps) + 1 + form),
                "{law:?}"
            );
        }
        for law in [MediaLaw::Linear, MediaLaw::Kerr, MediaLaw::Saturable] {
            let first = media_plan_stepping(first_order, law, CanonicalWallStep::Trapezoid);
            assert_ne!(first.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG, 0);
            assert_eq!(
                first.manifest.dispatches_per_step,
                media_plan_stepping(first_order, law, CanonicalWallStep::HalfKicks)
                    .manifest
                    .dispatches_per_step,
                "{law:?}"
            );
        }
    }

    /// A pin on a driven generation's outgoing trace packs as a held row of
    /// the swept trace system; the same pins beside reflecting walls are
    /// interior pins and hold no row.
    #[test]
    fn a_pinned_trace_on_a_driven_generation_packs_a_held_row() {
        let mut scene = initial();
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(0.9),
            phase_radians: ScalarField::constant(0.1),
        };
        let mut fixed_scene = scene.clone();
        fixed_scene.materials[0].mass_law = CoefficientLaw::linear();
        let mesh = meshed(
            &fixed_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        for (boundary, held) in [
            (OuterBoundaryCondition::Reflecting, false),
            (OuterBoundaryCondition::SecondOrderOutgoing, true),
        ] {
            let scalar = assembled(&mesh, &fixed_scene, boundary).unwrap();
            let operator = CanonicalTemporalWaveOperator::compile(
                &mesh,
                &scalar,
                TopologyWaveModel::from_topology_scene(&scene),
                31,
            )
            .unwrap();
            let base = operator.base();
            let prescribed = base
                .node_points()
                .iter()
                .map(|point| (point.x < -0.999).then_some(TimeSignal::harmonic(0.1, 0.1, 1.2, 0.0)))
                .collect();
            let forcing = CanonicalForcing::from_prescribed(base, prescribed).unwrap();
            let time_step = 0.4 * operator.maximum_time_step();
            let state = CanonicalTemporalWaveState::zero(&operator, time_step)
                .unwrap()
                .pinned(&operator, &forcing)
                .unwrap();
            let plan = CanonicalGpuPlan::compile_temporal(
                &operator,
                &state,
                &forcing,
                CanonicalGpuClock::initial(time_step).unwrap(),
            )
            .unwrap();
            assert_eq!(
                plan.control.boundary_offsets.w & 8 != 0,
                held,
                "{boundary:?}"
            );
            assert!(!plan.trace_direct, "{boundary:?}");
        }
    }

    /// Gate O: an oscillator generation packs `r` as the tail of its
    /// auxiliary lanes, both copies seeded from the state, beside one
    /// restoring record per primary coefficient record, and flags it.
    #[test]
    fn an_oscillator_plan_carries_its_integrated_field() {
        let mut scene = initial();
        scene.materials[0].restoring = funfern_core::RestoringLaw::SineGordon {
            omega0: ScalarField::constant(2.0),
        };
        let mut fixed_scene = scene.clone();
        fixed_scene.materials[0].restoring = funfern_core::RestoringLaw::None;
        let mesh = meshed(
            &fixed_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &fixed_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            31,
        )
        .unwrap();
        assert!(operator.has_restoring());
        let base = operator.base();
        let time_step = 0.4 * operator.maximum_time_step();
        let integrated = base
            .node_points()
            .iter()
            .map(|point| 0.5 * point.x)
            .collect::<Vec<_>>();
        let state = CanonicalTemporalWaveState::zero(&operator, time_step)
            .unwrap()
            .with_integrated_field(&operator, integrated.clone())
            .unwrap();
        let plan = CanonicalGpuPlan::compile_temporal(
            &operator,
            &state,
            &CanonicalForcing::none(base),
            CanonicalGpuClock::initial(time_step).unwrap(),
        )
        .unwrap();
        let nodes = base.degrees_of_freedom();
        let samples = base.complementary_degrees_of_freedom();
        assert_eq!(plan.integrated_count, nodes);
        assert_eq!(plan.auxiliary_count, nodes);
        assert_eq!(plan.control.counts_a.z as usize, nodes);
        assert_eq!(plan.control.counts_a.w as usize, 2 * nodes + samples);
        assert_ne!(plan.control.boundary_offsets.w & RESTORING_FLAG, 0);
        for (word, r) in plan.state[nodes + samples..2 * nodes + samples]
            .iter()
            .zip(&integrated)
        {
            assert_eq!(word.values.x, *r as f32);
            assert_eq!(word.values.y, *r as f32);
        }
        // The metadata word still sits right after the physical state.
        assert_eq!(
            plan.state[plan.control.counts_a.w as usize].values.x,
            SNAPSHOT_METADATA_MAGIC
        );
        let header = plan.control.runtime_slots.z as usize;
        let block = plan.tables[header + 2].data.z as usize;
        let records = &plan.tables[block..block + base.primary_contributions().len()];
        assert!(records.iter().all(|record| {
            record.data.x == RESTORING_SINE_GORDON && f32::from_bits(record.data.z) == 4.0
        }));
    }

    /// Van der Pol runs on the device as the exact Bernoulli stage map: its
    /// loss records carry the flag and `1/a²`, and every node it reaches is
    /// marked active, so the reduction charges its energy change to the gain
    /// lane rather than to loss.
    #[test]
    fn a_van_der_pol_plan_marks_its_records_and_nodes() {
        let mut scene = TopologyScene::default();
        scene.materials[0].restoring = funfern_core::RestoringLaw::KleinGordon {
            omega0: ScalarField::constant(3.0),
        };
        scene.materials[0].magnetic_loss = Some(funfern_core::LossChannel {
            base_rate: ScalarField::constant(0.8),
            law: funfern_core::DampingLaw {
                rate: funfern_core::RateLaw::VanDerPol {
                    threshold: ScalarField::constant(0.5),
                    amplitude_bound: ScalarField::constant(10.0),
                },
                drive: funfern_core::TimeDrive::None,
                gate: None,
            },
        });
        let mut fixed_scene = scene.clone();
        fixed_scene.materials[0].restoring = funfern_core::RestoringLaw::None;
        // The static assembly refuses the van der Pol law too; its rate stays.
        fixed_scene.materials[0].magnetic_loss.as_mut().unwrap().law =
            funfern_core::DampingLaw::constant();
        let mesh = meshed(
            &fixed_scene,
            1,
            MeshingOptions {
                target_edge_length: 0.4,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &fixed_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            31,
        )
        .unwrap();
        let time_step = 0.4 * operator.maximum_time_step();
        let state = CanonicalTemporalWaveState::zero(&operator, time_step).unwrap();
        let plan = CanonicalGpuPlan::compile_temporal(
            &operator,
            &state,
            &CanonicalForcing::none(operator.base()),
            CanonicalGpuClock::initial(time_step).unwrap(),
        )
        .unwrap();
        assert!(plan.nodes.iter().all(|node| node.boundary.w == 1));
        let header = plan.control.runtime_slots.z as usize;
        let losses = plan.tables[header + 2].data.x as usize;
        let records = operator.base().primary_contributions().len();
        for record in 0..records {
            let word = losses + record * TEMPORAL_COEFFICIENT_WORDS;
            assert_ne!(plan.tables[word].data.w & TEMPORAL_LOSS_VAN_DER_POL, 0);
            assert_eq!(f32::from_bits(plan.tables[word + 1].data.x), 0.8);
            assert_eq!(f32::from_bits(plan.tables[word + 3].data.x), 4.0);
        }
    }

    /// The filter composes wherever the stepper does, as on the CPU
    /// reference: fixed, driven and field-dependent generations beside either
    /// wall. A field-dependent one solves its sites' tangents in one more pass.
    #[test]
    fn every_composed_generation_admits_the_grid_filter() {
        assert!(plan(OuterBoundaryCondition::SecondOrderOutgoing).grid_filter_admitted);
        for boundary in [
            OuterBoundaryCondition::Reflecting,
            OuterBoundaryCondition::FirstOrderOutgoing,
            OuterBoundaryCondition::SecondOrderOutgoing,
        ] {
            for (kerr, dispatches) in [(false, 9), (true, 9)] {
                let mut admitted = media_plan(boundary, kerr);
                assert!(admitted.grid_filter_admitted, "{boundary:?}, kerr {kerr}");
                admitted.stage_grid_filter(0.5, 1).unwrap();
                assert_eq!(admitted.manifest.event_dispatches, dispatches);
            }
        }
    }

    /// The resident filter commits at the calibrated strength, packed with
    /// each generation, and every node carries its compiled reach: the fixed
    /// one on a fixed generation, the trajectory's on a driven one.
    #[test]
    fn a_plan_packs_the_resident_strength_and_each_nodes_reach() {
        let fixed = plan(OuterBoundaryCondition::SecondOrderOutgoing);
        let (_, _, _, operator, _, driven) = temporal_plan();
        for packed in [&fixed, &driven] {
            assert_eq!(
                packed.control.evolution.x,
                CANONICAL_GRID_FILTER_STRENGTH as f32
            );
        }
        for (node, reach) in driven.nodes.iter().zip(operator.grid_filter_reach()) {
            assert_eq!(node.damping_support.z, *reach as f32);
        }
        assert!(
            driven
                .nodes
                .iter()
                .zip(operator.base().grid_filter_reach())
                .any(|(node, fixed)| node.damping_support.z < *fixed as f32)
        );
    }

    #[test]
    fn the_request_reports_a_filter_its_generation_refuses() {
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        for (installed, refused) in [
            (
                media_plan(OuterBoundaryCondition::SecondOrderOutgoing, true),
                false,
            ),
            (plan(OuterBoundaryCondition::SecondOrderOutgoing), false),
        ] {
            let mut request = CanonicalGpuRequest::default();
            request.set_grid_scale_filter(true);
            world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                request.install(&mut assets, &mut commands, installed);
            });
            assert_eq!(request.grid_scale_filter_refused(), refused);
            request.set_grid_scale_filter(false);
            assert!(
                !request.grid_scale_filter_refused(),
                "nothing asked, nothing refused"
            );
        }
    }

    /// The half kicks' manifest, which apply the trace's solve at each kick;
    /// the default trapezoid step's is
    /// `the_trapezoid_wall_step_takes_one_solve_a_step`.
    #[test]
    fn second_order_manifest_contains_the_parallel_trace_factor() {
        let half_kicks = |operator: &CanonicalWaveOperator, state: CanonicalWaveState| {
            state
                .with_wall_step(operator, CanonicalWallStep::HalfKicks)
                .unwrap()
        };
        let plan = plan_with_state(
            OuterBoundaryCondition::SecondOrderOutgoing,
            true,
            half_kicks,
        );
        assert!(plan.trace_count > 0);
        assert_eq!(plan.trace_count, plan.mode_count);
        assert!(plan.boundary.len() > plan.trace_count + plan.mode_count * MODE_WORDS);
        // A fixed generation applies its packed inverse in one pass a stage,
        // and the inverse follows the transposed trace matrix in full.
        assert!(plan.trace_direct);
        // And the fourth-order drift form's three passes.
        assert_eq!(plan.manifest.dispatches_per_step, 5 + 6 + 2 + 3);
        let square = plan.trace_count * plan.trace_count;
        let swept = plan_with_state(
            OuterBoundaryCondition::SecondOrderOutgoing,
            false,
            half_kicks,
        );
        assert_eq!(
            plan.boundary.len(),
            swept.boundary.len() + square.div_ceil(4)
        );
        // Without the inverse the sweep count comes from the factor's own
        // contraction bound, and the encoder spends one pair of dispatches on
        // each pass of each stage.
        assert!(!swept.trace_direct);
        assert!(swept.trace_sweeps > 0);
        assert_eq!(
            swept.manifest.dispatches_per_step,
            5 + 6 + 4 * swept.trace_sweeps + 3
        );
    }

    /// Under the trapezoid wall step the walls take one solve a step: prepare
    /// and reduce before the first kick, prepare, reduce, the solve and
    /// finalize after the second, and between them the drift form's four
    /// passes of the wall's acceleration. The leapfrog has no drift form, and
    /// a first-order wall steps in the nodal kicks.
    #[test]
    fn the_trapezoid_wall_step_takes_one_solve_a_step() {
        let trapezoid = |operator: &CanonicalWaveOperator, state: CanonicalWaveState| {
            state
                .with_wall_step(operator, CanonicalWallStep::Trapezoid)
                .unwrap()
        };
        let direct = plan_with_state(OuterBoundaryCondition::SecondOrderOutgoing, true, trapezoid);
        assert!(direct.trace_direct);
        assert_ne!(direct.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG, 0);
        assert_eq!(direct.manifest.dispatches_per_step, 5 + 3 + (2 + 3 + 1 + 4));
        let swept = plan_with_state(
            OuterBoundaryCondition::SecondOrderOutgoing,
            false,
            trapezoid,
        );
        assert!(!swept.trace_direct);
        assert_eq!(
            swept.manifest.dispatches_per_step,
            5 + 3 + (2 + 3 + 2 * swept.trace_sweeps + 4)
        );
        let leapfrog = plan_with_state(
            OuterBoundaryCondition::SecondOrderOutgoing,
            true,
            |operator, state| {
                trapezoid(
                    operator,
                    state.with_integrator(CanonicalIntegrator::Leapfrog),
                )
            },
        );
        assert_eq!(leapfrog.manifest.dispatches_per_step, 5 + (2 + 3 + 1));
        let first_order =
            plan_with_state(OuterBoundaryCondition::FirstOrderOutgoing, true, trapezoid);
        assert_eq!(first_order.trace_count, 0);
        assert_ne!(
            first_order.control.boundary_offsets.w & TRAPEZOID_WALL_FLAG,
            0
        );
        assert_eq!(
            first_order.manifest.dispatches_per_step,
            plan(OuterBoundaryCondition::FirstOrderOutgoing)
                .manifest
                .dispatches_per_step
        );
    }

    #[test]
    fn clock_contract_rebases_past_its_epochs_steps() {
        let clock = CanonicalGpuClock {
            epoch: u64::MAX - 1,
            epoch_origin_seconds: 1.0e12,
            step_in_epoch: 16_384,
            time_step: 1.0 / 1024.0,
        };
        assert!(!clock.requires_rebase());
        assert!(
            CanonicalGpuClock {
                step_in_epoch: 16_385,
                ..clock
            }
            .requires_rebase()
        );
        // A step whose 16 s pass 2^16 steps holds 2^16.
        let fine = CanonicalGpuClock {
            step_in_epoch: 1 << 16,
            time_step: 1.0e-5,
            ..clock
        };
        assert!(!fine.requires_rebase());
        assert!(
            CanonicalGpuClock {
                step_in_epoch: (1 << 16) + 1,
                ..fine
            }
            .requires_rebase()
        );
    }

    /// An epoch's time is exact in f32 at any step, and as long as fits in
    /// 16 s; the step the device runs is an f32, at or below the one asked
    /// for (C8.3).
    #[test]
    fn epochs_hold_their_time_exactly_and_steps_round_down() {
        for exponent in -200..=60 {
            let asked = 10.0_f64.powf(f64::from(exponent) / 20.0);
            let step = device_time_step(asked);
            assert!(step <= asked && step > 0.0, "{asked:e}: {step:e}");
            assert_eq!(f64::from(step as f32), step, "{asked:e}");
            assert!(f64::from((step as f32).next_up()) > asked, "{asked:e}");
            let steps = epoch_steps(step);
            assert!(steps.is_power_of_two() && steps <= 1 << 16, "{asked:e}");
            let time = f64::from(steps) * step;
            assert_eq!(f64::from(steps as f32 * step as f32), time, "{asked:e}");
            assert!(time <= EPOCH_SECONDS || steps == 1, "{asked:e}");
            assert!(
                2.0 * time > EPOCH_SECONDS || steps == 1 << 16,
                "{asked:e}: {steps} steps"
            );
        }
        assert_eq!(epoch_steps(device_time_step(1.0 / 120.0)), 1_024);
        assert_eq!(epoch_steps(device_time_step(0.0025)), 4_096);
    }

    #[test]
    fn clock_retime_preserves_time_and_signal_phase_anchor() {
        let clock = CanonicalGpuClock {
            epoch: 9,
            epoch_origin_seconds: 123.5,
            step_in_epoch: 12_345,
            time_step: 0.007,
        };
        let signal = TimeSignal::harmonic(0.3, 0.8, 1.7, -0.4);
        let before = gpu_signal(signal, clock).unwrap();
        let retimed = clock.retimed(0.0025).unwrap();
        let after = gpu_signal(signal, retimed).unwrap();
        assert_eq!(retimed.time(), clock.time());
        assert_eq!(retimed.step_in_epoch, 0);
        let old_value =
            before.x + before.y * (before.w + before.z * clock.local_seconds() as f32).sin();
        let new_value = after.x + after.y * after.w.sin();
        assert!((old_value - new_value).abs() < 2.0e-5);
    }

    #[test]
    fn every_linear_event_declares_a_staged_dispatch_path() {
        let base = plan(OuterBoundaryCondition::Reflecting);
        let mut pulse = base.clone();
        pulse
            .stage_primary_pulse(&vec![0.0; pulse.node_count], 1)
            .unwrap();
        assert_eq!(pulse.manifest.event_dispatches, 4);

        let mut filter = base.clone();
        filter.stage_grid_filter(0.5, 2).unwrap();
        assert_eq!(filter.manifest.event_dispatches, 6);

        let mut patch = base.clone();
        patch
            .stage_linear_loss_patch(
                &vec![0.0; patch.node_count],
                &vec![0.0; patch.sample_count],
                3,
            )
            .unwrap();
        assert_eq!(patch.manifest.event_dispatches, 4);

        let mut maintenance = base;
        maintenance
            .stage_maintenance(&vec![0.0; maintenance.node_count], 4)
            .unwrap();
        assert_eq!(maintenance.manifest.event_dispatches, 4);
    }

    /// The device's commit reads a law patch's loss flags from the event
    /// word, so a staged patch must leave there what a live one uploads.
    /// GPU-11 of the 2026-10-20 review: a live law patch that would switch
    /// the force cache, kept where no complementary loss is, is refused.
    /// Switched on, the cache held the force of whatever state it was last
    /// refreshed at, and from the next step every node felt the difference.
    #[test]
    fn a_live_law_patch_may_not_switch_the_force_cache() {
        let lossless = plan(OuterBoundaryCondition::Reflecting);
        let mut lossy = lossless.clone();
        lossy
            .stage_linear_loss_patch(
                &vec![0.0; lossy.node_count],
                &vec![0.3; lossy.sample_count],
                1,
            )
            .unwrap();
        let mut world = World::new();
        world.init_resource::<Assets<ShaderBuffer>>();
        world.resource_scope(|world, mut assets: Mut<Assets<ShaderBuffer>>| {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, world);
            for (plan, complementary, admitted) in [
                (lossy.clone(), 0.0, false),
                (lossy, 0.2, true),
                (lossless.clone(), 0.3, false),
                (lossless, 0.0, true),
            ] {
                let (nodes, samples, step) = (plan.node_count, plan.sample_count, plan.time_step);
                let mut request = CanonicalGpuRequest::default();
                request.install(&mut assets, &mut commands, plan);
                let patch = CanonicalGpuLiveEvent::linear_loss_patch(
                    step,
                    &vec![0.0; nodes],
                    &vec![complementary; samples],
                    2,
                )
                .unwrap();
                assert_eq!(
                    request.queue_live_event(&mut assets, patch).is_ok(),
                    admitted,
                    "complementary rate {complementary}"
                );
            }
        });
    }

    #[test]
    fn a_staged_law_patch_carries_the_live_patch_flags() {
        let base = plan(OuterBoundaryCondition::Reflecting);
        for (primary, complementary) in [(0.0, 0.0), (0.4, 0.0), (0.0, 0.3), (0.4, 0.3)] {
            let primary_rates = vec![primary; base.node_count];
            let complementary_rates = vec![complementary; base.sample_count];
            let mut staged = base.clone();
            staged
                .stage_linear_loss_patch(&primary_rates, &complementary_rates, 3)
                .unwrap();
            let live = CanonicalGpuLiveEvent::linear_loss_patch(
                base.time_step,
                &primary_rates,
                &complementary_rates,
                3,
            )
            .unwrap();
            assert_eq!(
                staged.control.event.w, live.upload[0].data.w,
                "rates {primary} and {complementary}"
            );
        }
    }

    /// MESH-3 of the 2026-10-20 review: a node prescribed only in the target
    /// takes no donor. A transfer row's empty slots point at node 0 with no
    /// weight; where node 0 was prescribed in the source, as an electric wall
    /// makes it, the newly driven side inherited its carrier and ran
    /// ω·t_handoff out of phase with the reference.
    #[test]
    fn a_newly_prescribed_node_takes_no_donor_from_an_empty_slot() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            9,
            MeshingOptions {
                target_edge_length: 0.25,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            9,
        )
        .unwrap();
        let interpolation =
            QuadraticTransferMap::identity_on_mesh(&mesh, &scalar, &scalar).unwrap();
        let primary =
            CanonicalPrimaryTransferMap::prepare(&interpolation, &operator, &operator).unwrap();
        let wall = TimeSignal::harmonic(0.0, 0.0, 1.0, 0.0);
        let drive = TimeSignal::harmonic(0.0, 0.3, 0.8, 0.0);
        let newly_driven = 5;
        let mut source_pins = vec![None; operator.degrees_of_freedom()];
        source_pins[0] = Some(wall);
        let mut target_pins = source_pins.clone();
        target_pins[newly_driven] = Some(drive);
        let source = CanonicalForcing::from_prescribed(&operator, source_pins).unwrap();
        let target = CanonicalForcing::from_prescribed(&operator, target_pins).unwrap();
        let runtime = CanonicalGpuRuntimeTransfer::from_primary_transfer(
            &operator, &operator, &source, &target, &primary, [0; 4],
        )
        .unwrap();
        assert_eq!(
            runtime.prescribed_sources[0],
            Some(0),
            "the wall carries on"
        );
        assert_eq!(
            runtime.prescribed_sources[newly_driven], None,
            "a newly driven node starts its own carrier"
        );
    }

    #[test]
    fn latest_state_transfer_plan_packs_every_physical_state_class() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            9,
            MeshingOptions {
                target_edge_length: 0.25,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::SecondOrderOutgoing).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            9,
        )
        .unwrap();
        let interpolation =
            QuadraticTransferMap::identity_on_mesh(&mesh, &scalar, &scalar).unwrap();
        let primary =
            CanonicalPrimaryTransferMap::prepare(&interpolation, &operator, &operator).unwrap();
        let vector =
            CanonicalVectorTransferMap::prepare(&mesh, &operator, &mesh, &operator).unwrap();
        let gap = CanonicalThinGapHistoryTransferMap::prepare(
            operator.thin_gap_samples(),
            operator.thin_gap_samples(),
        )
        .unwrap();
        let outgoing =
            CanonicalOutgoingHistoryTransferMap::prepare(&interpolation, &operator, &operator)
                .unwrap();
        let forcing = CanonicalForcing::none(&operator);
        let runtime =
            CanonicalGpuRuntimeTransfer::identity(&operator, &operator, &forcing, &forcing)
                .unwrap();
        let transfer = CanonicalGpuTransferPlan::compile(
            &operator, &operator, &forcing, &forcing, &primary, &vector, &gap, &outgoing, &runtime,
        )
        .unwrap();
        assert_eq!(transfer.manifest.layout_version, TRANSFER_LAYOUT_VERSION);
        assert_eq!(
            transfer.manifest.exact_primary,
            operator.degrees_of_freedom()
        );
        assert_eq!(
            transfer.manifest.exact_complementary,
            operator.complementary_degrees_of_freedom()
        );
        assert_eq!(transfer.manifest.dispatches, 15);
        assert_eq!(transfer.manifest.word_count, TRANSFER_HEADER_WORDS);
        assert!(transfer.words.len() > operator.degrees_of_freedom());
        assert!(
            include_str!("canonical_transfer.wgsl")
                .contains("const HANDOFF_RECEIPT_MAGIC: u32 = 0x48414e44u;")
        );
        // Each transfer shader refuses a table of another layout, so each
        // must name the one the host packs: on 2026-11-01 the vector table's
        // new layout reached one of them and every device handoff refused.
        let version = format!("const TRANSFER_LAYOUT_VERSION: u32 = {TRANSFER_LAYOUT_VERSION}u;");
        for shader in [
            include_str!("canonical_transfer.wgsl"),
            include_str!("canonical_transfer_runtime.wgsl"),
        ] {
            assert!(
                shader.contains(&version),
                "a transfer shader lacks {version}"
            );
        }
        assert_eq!(transfer.words[7].data.y, 1);
        assert_eq!(transfer.words[7].data.z, 1);
        assert_eq!(transfer.words[7].data.w, 1);
    }

    #[test]
    fn temporal_handoff_maps_materials_and_distinguishes_frequency_from_phase_edits() {
        let (_, mesh, scalar, operator, _, source_plan) = temporal_plan();
        let mut target_plan = source_plan.clone();
        let manifest = target_plan.manifest.temporal.unwrap();
        let header = target_plan.tables[manifest.header_offset].data;
        for (start, count) in [
            (header.x as usize, manifest.primary_record_count),
            (header.z as usize, manifest.complementary_record_count),
        ] {
            for record in 0..count {
                let word = start + record * TEMPORAL_COEFFICIENT_WORDS;
                let drive_lane = target_plan.tables[word].data.y;
                if drive_lane == 0 {
                    target_plan.tables[word + 1].data.w = 1.7_f32.to_bits();
                } else if drive_lane == 1 {
                    target_plan.tables[word + 2].data.z = 0.91_f32.to_bits();
                }
            }
        }
        let runtime = header.w as usize;
        for slot in 0..TEMPORAL_RUNTIME_SLOTS {
            let base = runtime + slot * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
            target_plan.tables[base].data.y = 0.91_f32.to_bits();
            target_plan.tables[base + 2].data.x = 1.7_f32.to_bits();
        }

        let interpolation =
            QuadraticTransferMap::identity_on_mesh(&mesh, &scalar, &scalar).unwrap();
        let primary =
            CanonicalPrimaryTransferMap::prepare(&interpolation, operator.base(), operator.base())
                .unwrap();
        let vector =
            CanonicalVectorTransferMap::prepare(&mesh, operator.base(), &mesh, operator.base())
                .unwrap();
        let gap = CanonicalThinGapHistoryTransferMap::prepare(
            operator.base().thin_gap_samples(),
            operator.base().thin_gap_samples(),
        )
        .unwrap();
        let outgoing = CanonicalOutgoingHistoryTransferMap::prepare(
            &interpolation,
            operator.base(),
            operator.base(),
        )
        .unwrap();
        let forcing = CanonicalForcing::none(operator.base());
        let runtime_transfer = CanonicalGpuRuntimeTransfer::identity(
            operator.base(),
            operator.base(),
            &forcing,
            &forcing,
        )
        .unwrap();
        let transfer = CanonicalGpuTransferPlan::compile(
            operator.base(),
            operator.base(),
            &forcing,
            &forcing,
            &primary,
            &vector,
            &gap,
            &outgoing,
            &runtime_transfer,
        )
        .unwrap()
        .with_temporal_material_runtime(&source_plan, &target_plan)
        .unwrap();

        assert_eq!(transfer.source_material_runtime_count, 1);
        assert_eq!(transfer.target_material_runtime_count, 1);
        assert_eq!(transfer.words[8].data.y, 1);
        assert_eq!(transfer.words[8].data.z, 1);
        let mapping = transfer.words[transfer.words[8].data.x as usize].data;
        assert_eq!(mapping.x, 0);
        assert_ne!(mapping.y & 1, 0);
        assert_eq!(mapping.y & 2, 0);
        assert_eq!(transfer.manifest.word_count, TRANSFER_HEADER_WORDS + 1);

        naga::front::wgsl::parse_str(include_str!("canonical_transfer.wgsl")).unwrap();
        naga::front::wgsl::parse_str(include_str!("canonical_transfer_runtime.wgsl")).unwrap();
    }

    /// Reported by the 2026-10-20 review (NUM-13): the layout read off an
    /// operator and the one read back from its packed plan named the two
    /// coefficient lanes only, so a loss channel's drive was carried by
    /// neither side of a handoff. Both name it now, alike; an undriven
    /// channel has no carrier and names no lane.
    #[test]
    fn a_loss_channels_drive_is_in_the_layout_read_from_the_plan() {
        use funfern_core::{DampingLaw, LossChannel, RateLaw};
        let (_, _, _, operator, _, plan) = temporal_plan_with(|material| {
            material.electric_loss = Some(LossChannel {
                base_rate: ScalarField::constant(0.3),
                law: DampingLaw {
                    rate: RateLaw::Constant,
                    drive: TimeDrive::ParametricPump {
                        depth: ScalarField::constant(0.2),
                        frequency_hz: ScalarField::constant(1.3),
                        phase_radians: ScalarField::constant(0.4),
                    },
                    gate: None,
                },
            });
            material.magnetic_loss = Some(LossChannel {
                base_rate: ScalarField::constant(0.1),
                law: DampingLaw::constant(),
            });
        });
        let layout =
            CanonicalGpuGenerationLayout::of_generation(operator.base(), Some(&operator)).unwrap();
        assert_eq!(layout, plan.layout().unwrap());
        let drives = layout.runtime.records()[0].drives;
        assert_eq!(
            drives[temporal_drive_index(CanonicalMaterialDrive::ElectricLoss) as usize]
                .map(CanonicalDriveSignature::kind),
            Some(CanonicalDriveKind::ParametricPump),
            "the pumped electric channel names its lane"
        );
        assert_eq!(
            drives[temporal_drive_index(CanonicalMaterialDrive::MagneticLoss) as usize],
            None,
            "the constant magnetic channel has no carrier"
        );
    }

    /// A physics skin change swaps the mass and stiffness rows, so a drive
    /// changes which runtime lane holds it while remaining the same drive. Its
    /// carrier has to follow it, or the medium's modulation jumps phase the
    /// moment a user switches skins mid-run. This builds both generations the
    /// way the editor does - one scene, its materials converted - and requires
    /// the transfer to preserve both carriers and to name the lane each came
    /// from.
    #[test]
    fn a_skin_change_carries_each_drives_phase_into_its_new_lane() {
        use funfern_core::{ElectromagneticPolarization, PhysicsModel};
        let (scene, mesh, scalar, operator, state, source_plan) = temporal_plan();
        let mechanical = PhysicsModel::Mechanical;
        let target_physics = PhysicsModel::Electromagnetic {
            polarization: ElectromagneticPolarization::Tm,
        };
        let mut converted_scene = scene.clone();
        converted_scene.physics = target_physics;
        converted_scene.materials = scene
            .materials
            .iter()
            .map(|material| {
                mechanical
                    .convert_material(target_physics, material)
                    .unwrap()
            })
            .collect();
        // The conversion moved each drive to the other row, which is the whole
        // reason the lanes have to be matched by signature.
        assert_eq!(
            converted_scene.materials[0].stiffness_law.drive,
            scene.materials[0].mass_law.drive
        );
        assert_eq!(
            converted_scene.materials[0].mass_law.drive,
            scene.materials[0].stiffness_law.drive
        );

        let mut fixed_scene = converted_scene.clone();
        for material in &mut fixed_scene.materials {
            material.mass_law = CoefficientLaw::linear();
            material.stiffness_law = CoefficientLaw::linear();
        }
        let converted_scalar =
            assembled(&mesh, &fixed_scene, OuterBoundaryCondition::Reflecting).unwrap();
        let target_operator = CanonicalTemporalWaveOperator::compile(
            &mesh,
            &converted_scalar,
            TopologyWaveModel::from_topology_scene(&converted_scene),
            32,
        )
        .unwrap();
        let target_state = CanonicalTemporalWaveState::new(
            &target_operator,
            state.time_step(),
            state.primary_flux().to_vec(),
            state.complementary_flux().to_vec(),
        )
        .unwrap();
        let target_plan = CanonicalGpuPlan::compile_temporal_bulk(
            &target_operator,
            &target_state,
            CanonicalGpuClock::initial(state.time_step()).unwrap(),
        )
        .unwrap();

        let interpolation =
            QuadraticTransferMap::identity_on_mesh(&mesh, &scalar, &converted_scalar).unwrap();
        let primary = CanonicalPrimaryTransferMap::prepare(
            &interpolation,
            operator.base(),
            target_operator.base(),
        )
        .unwrap();
        let vector = CanonicalVectorTransferMap::prepare(
            &mesh,
            operator.base(),
            &mesh,
            target_operator.base(),
        )
        .unwrap();
        let gap = CanonicalThinGapHistoryTransferMap::prepare(
            operator.base().thin_gap_samples(),
            target_operator.base().thin_gap_samples(),
        )
        .unwrap();
        let outgoing = CanonicalOutgoingHistoryTransferMap::prepare(
            &interpolation,
            operator.base(),
            target_operator.base(),
        )
        .unwrap();
        let source_forcing = CanonicalForcing::none(operator.base());
        let target_forcing = CanonicalForcing::none(target_operator.base());
        let runtime_transfer = CanonicalGpuRuntimeTransfer::identity(
            operator.base(),
            target_operator.base(),
            &source_forcing,
            &target_forcing,
        )
        .unwrap();
        let transfer = CanonicalGpuTransferPlan::compile(
            operator.base(),
            target_operator.base(),
            &source_forcing,
            &target_forcing,
            &primary,
            &vector,
            &gap,
            &outgoing,
            &runtime_transfer,
        )
        .unwrap()
        .with_temporal_material_runtime(&source_plan, &target_plan)
        .unwrap();
        // A handoff reads the running side's layout off its operator rather
        // than its packed plan; the lanes moved, and the two still agree.
        for (operator, plan) in [(&operator, &source_plan), (&target_operator, &target_plan)] {
            assert_eq!(
                CanonicalGpuGenerationLayout::of_generation(operator.base(), Some(operator))
                    .unwrap(),
                plan.layout().unwrap()
            );
        }

        let mapping = transfer.words[transfer.words[8].data.x as usize].data;
        assert_eq!(mapping.x, 0, "the material itself still maps across");
        assert_eq!(
            mapping.y & 0b11,
            0b11,
            "both carriers must survive the swap"
        );
        assert_eq!(
            mapping.z & 0b11,
            1,
            "the mass lane now reads the old stiffness lane"
        );
        assert_eq!(
            (mapping.z >> 2) & 0b11,
            0,
            "and the stiffness lane the old mass lane"
        );
    }

    /// Reported: a live edit of a continuous source's phase changed nothing.
    /// The device keeps a carrier continuous through an edit, and the phase
    /// it was sent was replaced by that; the patch now sends the edit's step
    /// of authored phase in its place, reduced to (-π, π], and a pulse as
    /// authored.
    #[test]
    fn a_live_patch_carries_the_edits_step_of_phase() {
        let clock = CanonicalGpuClock::initial(1.0e-3).unwrap();
        let harmonic =
            |phase| CanonicalRateDrive::Direct(TimeSignal::harmonic(0.0, 1.0, 2.0, phase));
        let step = |from, to| {
            let words = patched_drive(harmonic(from), harmonic(to), clock).unwrap();
            assert_eq!(words[0].data.w, words[3].data.w);
            f32::from_bits(words[0].data.w)
        };
        assert!((step(0.1, 0.4) - 0.3).abs() < 1.0e-6);
        assert_eq!(step(0.4, 0.4), 0.0);
        let wrapped = step(3.0, -3.0) - (std::f32::consts::TAU - 6.0);
        assert!(wrapped.abs() < 1.0e-6, "{wrapped}");
        let pulse = CanonicalRateDrive::Direct(TimeSignal::pulsed(
            [0.0, 1.0, 2.0, 0.4],
            PulseEnvelope::Gaussian { width: 0.1 },
            0.5,
            0.0,
        ));
        let words = |drive: [GpuCanonicalTableWord; DRIVE_WORDS]| drive.map(|word| word.data);
        assert_eq!(
            words(patched_drive(harmonic(0.1), pulse, clock).unwrap()),
            words(gpu_drive(pulse, clock).unwrap())
        );
        let shader = include_str!("canonical_wave.wgsl");
        assert!(
            shader.contains("current_phase + parameters.w - parameters.z * control.clock_f32.y")
        );
    }

    /// NUM-4 of the 2026-10-20 review: the device stores a reversed Switch's
    /// start blend clamped to [0, 1], as the host does; smootherstep rounds
    /// just past 1 at the end of a ramp in f32 as well.
    #[test]
    fn a_reversed_switch_stores_its_start_clamped_on_the_device() {
        let shader = include_str!("canonical_wave.wgsl");
        assert!(shader.contains(
            "var start = clamp(temporal_switch_blend(accepted, control.clock_f32.y), 0.0, 1.0);"
        ));
    }

    /// NUM-9 of the 2026-10-20 review: the device's grid filter reads the free
    /// nodes' field only, as the host's does, in both of its branches.
    #[test]
    fn the_device_filter_reads_the_free_nodes_field_only() {
        let shader = include_str!("canonical_wave.wgsl");
        assert!(
            shader.contains(
                "scratch[node].values.x = free_stiffness_force(node, control.clock_f32.y);"
            )
        );
        assert!(shader.contains(
            "scratch[node_field_offset() + node].values.y, 0.0, nodes[node].boundary.z != 0u);"
        ));
    }

    #[test]
    fn edited_source_handoff_selects_target_parameters_with_old_runtime_anchor() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            17,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            17,
        )
        .unwrap();
        let interpolation =
            QuadraticTransferMap::identity_on_mesh(&mesh, &scalar, &scalar).unwrap();
        let primary =
            CanonicalPrimaryTransferMap::prepare(&interpolation, &operator, &operator).unwrap();
        let vector =
            CanonicalVectorTransferMap::prepare(&mesh, &operator, &mesh, &operator).unwrap();
        let gap = CanonicalThinGapHistoryTransferMap::prepare(
            operator.thin_gap_samples(),
            operator.thin_gap_samples(),
        )
        .unwrap();
        let outgoing =
            CanonicalOutgoingHistoryTransferMap::prepare(&interpolation, &operator, &operator)
                .unwrap();
        let mut source = CanonicalForcing::none(&operator);
        source
            .push_source(
                CanonicalSource::legacy(
                    &operator,
                    operator.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.0, 1.0, 2.0, 0.1),
                    0.0,
                )
                .unwrap(),
            )
            .unwrap();
        let mut target = CanonicalForcing::none(&operator);
        target
            .push_source(
                CanonicalSource::legacy(
                    &operator,
                    operator.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.2, 0.7, 3.0, 0.4),
                    0.0,
                )
                .unwrap(),
            )
            .unwrap();
        let runtime =
            CanonicalGpuRuntimeTransfer::identity(&operator, &operator, &source, &target).unwrap();
        let transfer = CanonicalGpuTransferPlan::compile(
            &operator, &operator, &source, &target, &primary, &vector, &gap, &outgoing, &runtime,
        )
        .unwrap();
        let drive_offset = transfer.words[4].data.w as usize;
        assert_eq!(transfer.words[drive_offset].data.x, DRIVE_TARGET_PARAMETERS);
        // The edit's step of authored phase travels with it, and nothing for
        // the pinned nodes, which were not edited.
        let steps = transfer.words[10].data;
        assert_ne!(steps.x, 0);
        assert_eq!(steps.y, 0);
        let step = f32::from_bits(transfer.words[steps.x as usize].data.x);
        assert!((step - 0.3).abs() < 1.0e-6, "step {step}");
        let shader = include_str!("canonical_transfer_runtime.wgsl");
        assert!(
            shader.contains("reduced_phase(old_parameters.w + old_parameters.z * old_elapsed)")
        );
        assert!(shader.contains("parameters.w = reduced_phase(old_phase + step);"));
        assert!(shader.contains("phase_step(transfer[10].data.x, i)"));
        assert!(shader.contains("var anchor = old_drive(old_base, old_elapsed);"));
        assert!(
            shader.contains("bitcast<f32>(old_runtime.y), old_parameters, old_phase, old_elapsed)")
        );
        assert!(shader.contains("start_drive(new_base, preparation_delta);"));
    }

    #[test]
    fn live_event_payloads_are_zero_duration_and_revision_ordered() {
        let base = plan(OuterBoundaryCondition::Reflecting);
        let operator_nodes = base.node_count;
        let pulse = CanonicalGpuLiveEvent::maintenance(&vec![0.0; operator_nodes], 7).unwrap();
        assert_eq!(pulse.serial, 7);
        assert_eq!(pulse.kind, EVENT_MAINTENANCE);
        assert_eq!(pulse.upload.len(), operator_nodes + 1);
        assert!(CanonicalGpuLiveEvent::grid_filter(2.1, 8).is_err());
        assert!(CanonicalGpuLiveEvent::maintenance(&[], 0).is_err());
    }

    /// A flux maintenance carries a pair for every complementary sample, and
    /// nothing else: not a sample short, not an unrepresentable value and not
    /// a zero serial.
    #[test]
    fn a_flux_maintenance_covers_every_sample() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            1,
            MeshingOptions {
                target_edge_length: 0.24,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            7,
        )
        .unwrap();
        let samples = operator.complementary_degrees_of_freedom();
        let increment = (0..samples)
            .map(|sample| Point2::new(sample as f64 * 1.0e-3, -0.5))
            .collect::<Vec<_>>();
        let event = CanonicalGpuLiveEvent::flux_maintenance(&operator, &increment, 9).unwrap();
        assert_eq!(event.kind, EVENT_FLUX_MAINTENANCE);
        assert_eq!(event.serial, 9);
        assert_eq!(event.upload.len(), samples + 1);
        assert_eq!(event.upload[0].data.z as usize, samples);
        let last = event.upload[samples].data;
        assert_eq!(
            f32::from_bits(last.x),
            ((samples - 1) as f64 * 1.0e-3) as f32
        );
        assert_eq!(f32::from_bits(last.y), -0.5);
        assert!(CanonicalGpuLiveEvent::flux_maintenance(&operator, &increment[1..], 9).is_err());
        let mut overflowing = increment.clone();
        overflowing[3].y = 1.0e40;
        assert!(CanonicalGpuLiveEvent::flux_maintenance(&operator, &overflowing, 9).is_err());
        assert!(CanonicalGpuLiveEvent::flux_maintenance(&operator, &increment, 0).is_err());
    }

    #[test]
    fn temporal_switch_payload_defers_its_timestamp_to_the_gpu() {
        let (_, _, _, _, state, _) = temporal_plan();
        let material = state.runtime().records()[0].material();
        let event =
            CanonicalGpuLiveEvent::temporal_switch(&state, material, false, 0.75, 11).unwrap();
        assert_eq!(event.kind, EVENT_TEMPORAL_SWITCH);
        assert_eq!(event.serial, 11);
        assert_eq!(event.dispatches, 4);
        assert_eq!(event.upload.len(), 2);
        assert_eq!(event.upload[0].data, UVec4::new(7, 11, 0, 0));
        assert_eq!(f32::from_bits(event.upload[1].data.x), 0.75);
        assert!(
            CanonicalGpuLiveEvent::temporal_switch(&state, MaterialId(u64::MAX), true, 0.1, 12,)
                .is_err()
        );
        assert!(CanonicalGpuLiveEvent::temporal_switch(&state, material, true, -0.1, 12).is_err());
        assert!(CanonicalGpuLiveEvent::temporal_switch(&state, material, true, 0.0, 0).is_err());
    }

    #[test]
    fn temporal_law_patch_requires_one_static_layout_and_drive_kind() {
        let (_, _, _, _, _, current) = temporal_plan();
        let mut target = current.clone();
        let manifest = target.manifest.temporal.unwrap();
        let header = target.tables[manifest.header_offset].data;
        let primary = header.x as usize;
        target.tables[primary + 1].data.z = 0.12_f32.to_bits();
        target.tables[primary + 1].data.w = 1.7_f32.to_bits();
        let runtime = header.w as usize;
        target.tables[runtime + 2].data.x = 1.7_f32.to_bits();
        // A new law has a new trajectory, and its filter reach with it; that
        // is carried, not refused.
        target.nodes[0].damping_support.z *= 0.5;

        let event = CanonicalGpuLiveEvent::temporal_law_patch(&current, &target, 13).unwrap();
        assert_eq!(event.kind, EVENT_TEMPORAL_LAW_PATCH);
        assert_eq!(event.serial, 13);
        assert_eq!(event.dispatches, 5);
        assert_eq!(
            event.upload[0].data.z as usize,
            manifest.primary_record_count
        );
        assert_eq!(
            event.upload[0].data.w as usize,
            manifest.complementary_record_count
        );
        assert_eq!(
            event.upload[1].data.x as usize,
            manifest.runtime_record_count
        );
        let reach_offset = 2
            + TEMPORAL_COEFFICIENT_WORDS
                * (manifest.primary_record_count + manifest.complementary_record_count)
            + manifest.runtime_record_count;
        assert_eq!(event.upload.len(), reach_offset + target.node_count);
        for (word, node) in event.upload[reach_offset..].iter().zip(&target.nodes) {
            assert_eq!(word.data.x, node.damping_support.z.to_bits());
        }

        let mut changed_kind = target.clone();
        changed_kind.tables[primary].data.z = TEMPORAL_DRIVE_PUMP;
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &changed_kind, 14).is_err());
        let mut changed_phase = target.clone();
        changed_phase.tables[primary + 2].data.z = 0.9_f32.to_bits();
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &changed_phase, 14).is_err());
        let mut changed_static = target;
        changed_static.nodes[0].mass_loss.x *= 1.01;
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &changed_static, 14).is_err());
    }

    /// GPU-8 of the 2026-10-20 review: a live patch of a pulse train lands
    /// its start where the running clock has got to, to f32's resolution of
    /// small times. Packed against zero, the device formed the start as one
    /// f32 at the run's age before reducing it by the repeat: 10 hours in,
    /// every later pulse moved by up to 2 ms.
    #[test]
    fn a_live_pulse_patch_starts_on_the_running_clock() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            23,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            23,
        )
        .unwrap();
        let (start, repeat) = (0.37, 0.8);
        let forcing = |amplitude: f64| {
            let mut forcing = CanonicalForcing::none(&operator);
            forcing
                .push_source(
                    CanonicalSource::direct(
                        &operator,
                        operator.primary_mass().to_vec(),
                        TimeSignal::pulsed(
                            [0.0, amplitude, 2.0, 0.0],
                            PulseEnvelope::Gaussian { width: 0.05 },
                            start,
                            repeat,
                        ),
                    )
                    .unwrap(),
                )
                .unwrap();
            forcing
        };
        let time_step = 0.8 * operator.maximum_time_step();
        // The device's origin, and the time the host packs against: that
        // origin, or a time up to an epoch from it where the readback the
        // host has is of another generation.
        for (origin, lag) in [0.0_f64, 37.25, 36_000.687_5, 129_600.312_5]
            .into_iter()
            .flat_map(|origin| [(origin, 0.0), (origin, 100.5)])
        {
            let packed = origin + lag;
            let event = CanonicalGpuLiveEvent::source_patch(
                &forcing(1.0),
                &forcing(1.5),
                time_step,
                packed,
                1,
            )
            .unwrap();
            let (runtime, window) = (event.upload[2].data, bits_vec4(event.upload[3].data));
            // `live_event_stage`'s arithmetic, against the running origin as
            // the clock keeps it, whole seconds and a fraction.
            let (whole, fraction) = (origin.floor() as f32, (origin - origin.floor()) as f32);
            let moved = (window.x - whole) + (f32::from_bits(runtime.w) - fraction);
            let device =
                host_pulse_start_after(Vec4::new(moved, window.y, window.z, window.w), 0.0);
            // The train's latest start not after the time packed against, from
            // the device's origin: the host's readback lags the device, so
            // every later pulse of the train is still to come.
            let reduce = |relative: f64| {
                if relative < 0.0 {
                    relative - repeat * (relative / repeat).ceil()
                } else {
                    relative
                }
            };
            let expected = packed + reduce(start - packed) - origin;
            // f32's spacing at the start's distance from the origin.
            let tolerance = 1.0e-6 + f64::from(f32::EPSILON) * expected.abs();
            assert!(
                (f64::from(device) - expected).abs() < tolerance,
                "{origin} s in, packed at {packed} s, the next start {device} s from the origin \
                 where it is {expected}"
            );
        }
    }

    /// GPU-12 of the 2026-10-20 review: a temporal-law patch may not bring a
    /// field law in, nor change one's parameters. Admitted, the samples read
    /// the new map while the nodes, the filter and the energy stayed linear,
    /// a generation half nonlinear.
    #[test]
    fn a_temporal_law_patch_cannot_change_a_field_law() {
        let (_, _, _, _, _, current) = temporal_plan();
        let manifest = current.manifest.temporal.unwrap();
        let primary = current.tables[manifest.header_offset].data.x as usize;
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &current, 13).is_ok());
        let mut kerr = current.clone();
        kerr.tables[primary].data.w |= TEMPORAL_FIELD_KERR;
        kerr.tables[primary + 3].data = UVec4::new(0.2_f32.to_bits(), 0, 0, 1.0_f32.to_bits());
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &kerr, 13).is_err());
        let mut parameters = current.clone();
        parameters.tables[primary + 3].data.x = 0.2_f32.to_bits();
        assert!(CanonicalGpuLiveEvent::temporal_law_patch(&current, &parameters, 13).is_err());
    }

    #[test]
    fn live_source_weight_patch_rejects_changed_structural_support() {
        let scene = initial();
        let mesh = meshed(
            &scene,
            23,
            MeshingOptions {
                target_edge_length: 0.3,
                ..MeshingOptions::default()
            },
        )
        .unwrap();
        let scalar = assembled(&mesh, &scene, OuterBoundaryCondition::Reflecting).unwrap();
        let operator = CanonicalWaveOperator::compile(
            &mesh,
            &scalar,
            TopologyWaveModel::from_topology_scene(&scene),
            23,
        )
        .unwrap();
        let weights = operator.primary_mass().to_vec();
        let signal = TimeSignal::harmonic(0.0, 1.0, 2.0, 0.0);
        let mut current = CanonicalForcing::none(&operator);
        current
            .push_source(CanonicalSource::direct(&operator, weights.clone(), signal).unwrap())
            .unwrap();

        let mut rescaled = CanonicalForcing::none(&operator);
        rescaled
            .push_source(
                CanonicalSource::direct(
                    &operator,
                    weights.iter().map(|weight| 0.5 * weight).collect(),
                    signal,
                )
                .unwrap(),
            )
            .unwrap();
        let time_step = 0.8 * operator.maximum_time_step();
        assert!(
            CanonicalGpuLiveEvent::source_weight_patch(&current, &rescaled, time_step, 1).is_ok()
        );

        let mut changed_weights = weights;
        let changed = changed_weights
            .iter()
            .position(|weight| *weight != 0.0)
            .unwrap();
        changed_weights[changed] = 0.0;
        let mut reserved_zero = CanonicalForcing::none(&operator);
        reserved_zero
            .push_source(
                CanonicalSource::new_with_support(
                    &operator,
                    changed_weights.clone(),
                    vec![true; operator.degrees_of_freedom()],
                    CanonicalRateDrive::direct(signal).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        assert!(
            CanonicalGpuLiveEvent::source_weight_patch(&current, &reserved_zero, time_step, 2,)
                .is_ok()
        );

        let mut changed_layout = CanonicalForcing::none(&operator);
        changed_layout
            .push_source(CanonicalSource::direct(&operator, changed_weights, signal).unwrap())
            .unwrap();
        assert!(matches!(
            CanonicalGpuLiveEvent::source_weight_patch(&current, &changed_layout, time_step, 3,),
            Err(CanonicalGpuBuildError::InvalidLayout(_))
        ));
    }

    #[test]
    fn resident_filter_toggle_does_not_create_a_host_event_or_revision() {
        let mut request = CanonicalGpuRequest::default();
        let revision = request.revision();
        request.set_grid_scale_filter(true);
        assert!(request.grid_scale_filter());
        assert_eq!(request.revision(), revision);
        assert!(!request.live_event_pending());
    }
}
