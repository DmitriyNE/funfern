// Canonical direct-state f32 solver. Rust layout version 5.
const LAYOUT_VERSION: u32 = 7u;
const STATE_WORD_STRIDE: u32 = 16u;
const NODE_STRIDE: u32 = 96u;
const SAMPLE_STRIDE: u32 = 112u;
const TABLE_WORD_STRIDE: u32 = 16u;
const WORKGROUP_SIZE: u32 = 128u;
const MODE_WORDS: u32 = 12u;
const NO_INDEX: u32 = 0xffffffffu;
const FORCE_KIND_GAP: u32 = 1u;
const TEMPORAL_COEFFICIENT_WORDS: u32 = 4u;
const TEMPORAL_DRIVE_NONE: u32 = 0u;
const TEMPORAL_DRIVE_PUMP: u32 = 1u;
const TEMPORAL_DRIVE_CRYSTAL: u32 = 2u;
const TEMPORAL_DRIVE_TRAVELLING: u32 = 3u;
const TEMPORAL_HAS_ALTERNATE: u32 = 1u;
const TEMPORAL_INVERTED: u32 = 2u;
const TEMPORAL_FIELD_KERR: u32 = 4u;
const TEMPORAL_FIELD_SATURABLE: u32 = 8u;
const TEMPORAL_FIELD_MASK: u32 = 12u;
// Safeguarded Newton for the constitutive inverse. The tolerance is the
// device criterion fixed in Stage 8 (`F32_INVERSE_TOLERANCE`); the cap turns
// a pathological solve into a detected failure, never an accepted guess.
const INVERSE_TOLERANCE: f32 = 4.76837158e-7;
const INVERSE_ITERATIONS: u32 = 40u;
// f32's smallest normal number, the floor under every relative convergence
// test. A device that flushes subnormals to zero - llvmpipe does - turns a
// relative test's tolerance into zero below it while the residual it is
// compared with stays nonzero, so the test can never pass: a run driven from
// rest, its wavefront holding subnormal fluxes, failed a nonlinear inverse at
// its fifth step. A residual, bracket or step under it is as resolved as f32
// holds it.
const F32_MIN_NORMAL: f32 = 1.17549435e-38;
const SNAPSHOT_METADATA_MAGIC: f32 = 8675309.0;

const STATUS_LAYOUT: u32 = 1u;
const STATUS_TIMESTEP: u32 = 2u;
const STATUS_INVERSE_DOMAIN: u32 = 3u;
const STATUS_NON_FINITE: u32 = 4u;
const STATUS_INVERSE_CONVERGENCE: u32 = 5u;
// Gate O: a node's integrated field passed its restoring law's declared bound.
const STATUS_RESTORING_DOMAIN: u32 = 6u;
const TEMPORAL_LOSS_VAN_DER_POL: u32 = 16u;
// A record whose drive runs under its lane's gate window, the envelope's
// shape in the two bits above.
const TEMPORAL_GATED: u32 = 32u;
const TEMPORAL_GATE_SHAPE_SHIFT: u32 = 6u;
const RESTORING_KLEIN_GORDON: u32 = 1u;
const RESTORING_SINE_GORDON: u32 = 2u;
const RESTORING_PHI4: u32 = 3u;
// The exponent bits of an f32 that is infinite or NaN. Finiteness is read
// from them rather than against a float bound: naga writes an f32 constant
// out in full digits, which Safari cannot read past 2^63 and Chrome rejects at
// f32::MAX, and a float comparison is one fast math may assume never meets a
// NaN.
const NON_FINITE_EXPONENT: u32 = 0x7f800000u;

struct Control {
    counts_a: vec4<u32>,
    counts_b: vec4<u32>,
    counts_c: vec4<u32>,
    table_offsets: vec4<u32>,
    boundary_offsets: vec4<u32>,
    clock_u32: vec4<u32>,
    clock_f32: vec4<f32>,
    clock_origin: vec4<f32>,
    event: vec4<u32>,
    event_result: vec4<u32>,
    runtime_serials: vec4<u32>,
    runtime_slots: vec4<u32>,
    accepted_accounting_a: vec4<f32>,
    accepted_accounting_b: vec4<f32>,
    candidate_accounting_a: vec4<f32>,
    candidate_accounting_b: vec4<f32>,
    evolution: vec4<f32>,
    // Gate O: accepted and candidate active gain (x); the rest is reserved.
    accepted_accounting_c: vec4<f32>,
    candidate_accounting_c: vec4<f32>,
}

struct Status {
    candidate: atomic<u32>,
    latch: atomic<u32>,
    injection: atomic<u32>,
    injection_index: atomic<u32>,
    handoff: atomic<u32>,
    transaction_1: atomic<u32>,
    transaction_2: atomic<u32>,
    transaction_3: atomic<u32>,
}

struct StateWord { values: vec4<f32> }

struct Node {
    mass_loss: vec4<f32>,
    ranges: vec4<u32>,
    boundary: vec4<u32>,
    prescribed: vec4<f32>,
    damping_support: vec4<f32>,
    stiffness: vec4<u32>,
}

struct Sample {
    nodes_a: vec4<u32>,
    nodes_b: vec4<u32>,
    curls_01: vec4<f32>,
    curls_23: vec4<f32>,
    curls_45: vec4<f32>,
    curl_6_loss: vec4<f32>,
    constitutive: vec4<f32>,
}

struct TableWord { data: vec4<u32> }
struct ScratchWord { values: vec4<f32> }

@group(0) @binding(0) var<storage, read_write> control: Control;
@group(0) @binding(1) var<storage, read_write> status: Status;
@group(0) @binding(2) var<storage, read_write> state: array<StateWord>;
@group(0) @binding(3) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(4) var<storage, read_write> samples: array<Sample>;
@group(0) @binding(5) var<storage, read_write> tables: array<TableWord>;
@group(0) @binding(6) var<storage, read_write> scratch: array<ScratchWord>;
@group(0) @binding(7) var<storage, read_write> boundary: array<TableWord>;

// Only the accounting reduction needs workgroup memory. Boundary transforms
// use globally ordered dispatches so large traces occupy the whole device.
var<workgroup> mode_values: array<vec2<f32>, 128>;
var<workgroup> reduced_values: array<f32, 128>;
var<workgroup> solved_values: array<f32, 128>;
// A control flag a workgroup branches on around a barrier. `control` is
// read-write storage, so WGSL's uniformity analysis takes anything loaded
// from it as possibly different per invocation, and a barrier under such a
// branch fails the whole module in the browser, though naga accepts it.
// `workgroupUniformLoad` of this copy is uniform by definition.
var<workgroup> uniform_flag: u32;

fn stopped() -> bool {
    return atomicLoad(&status.latch) != 0u || atomicLoad(&status.candidate) != 0u;
}

fn reject(reason: u32) {
    atomicMax(&status.candidate, reason);
}

fn finite_scalar(value: f32) -> bool {
    return (bitcast<u32>(value) & NON_FINITE_EXPONENT) != NON_FINITE_EXPONENT;
}

fn finite_vec2(value: vec2<f32>) -> bool {
    return all((bitcast<vec2<u32>>(value) & vec2<u32>(NON_FINITE_EXPONENT))
        != vec2<u32>(NON_FINITE_EXPONENT));
}

fn finite_vec3(value: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(value) & vec3<u32>(NON_FINITE_EXPONENT))
        != vec3<u32>(NON_FINITE_EXPONENT));
}

fn finite_vector(value: vec4<f32>) -> bool {
    return all((bitcast<vec4<u32>>(value) & vec4<u32>(NON_FINITE_EXPONENT))
        != vec4<u32>(NON_FINITE_EXPONENT));
}

fn primary_offset() -> u32 { return 0u; }
fn complementary_offset() -> u32 { return control.counts_a.x; }
fn auxiliary_offset() -> u32 { return control.counts_a.x + control.counts_a.y; }
fn mode_temporary_offset() -> u32 { return control.counts_a.w; }
fn mode_accounting_offset() -> u32 { return control.counts_a.w + control.counts_b.z; }
fn mode_modal_offset() -> u32 {
    return control.counts_a.w + 2u * control.counts_b.z;
}
fn trace_solution_offset() -> u32 {
    return control.counts_a.w + 3u * control.counts_b.z;
}
fn scratch_count() -> u32 {
    return trace_solution_offset() + control.counts_b.y;
}
fn accounting_item_count() -> u32 {
    return control.counts_a.x + control.counts_a.y + control.counts_b.z;
}
fn accounting_bank_offset(slot: u32) -> u32 {
    return scratch_count() + slot * accounting_item_count();
}
// One word per trace, after both accounting banks, on a generation whose wall
// carries a field law: `(Q_k, ū_k, 2g_k, last Newton step)`.
fn nonlinear_trace_offset() -> u32 {
    return scratch_count() + 2u * accounting_item_count();
}
fn nonlinear_trace() -> bool { return (control.boundary_offsets.w & 16u) != 0u; }
// Any record carries a field law.
fn field_laws() -> bool { return (control.boundary_offsets.w & 32u) != 0u; }
// Per-site words of every time-driven generation. Each caches in them each
// sample's secant at the kick's instant, `1/factor` for a linear record and
// `r/(j|b|)` for a field law, so every node reads it once an entry without
// evaluating the drive or solving again; a field-dependent one also caches
// the nodal field at the drift's midpoint, one solve a node. The grid filter borrows the other lanes for its
// frozen maps at the event instant.
fn node_field_offset() -> u32 { return nonlinear_trace_offset() + control.counts_b.y; }
fn sample_secant_offset() -> u32 { return node_field_offset() + control.counts_a.x; }
// The fourth-order step's words, after the secants: one per node (`ũ` in x,
// the kick form's `u̇` in y and its force in w, the drift form's midpoint
// field `u` in z) and one per sample (the drift form's `J η C u` in xy, the
// kick form's `J_b η C u̇` in zw).
fn fourth_order_node_offset() -> u32 { return sample_secant_offset() + control.counts_a.y; }
fn fourth_order_sample_offset() -> u32 {
    return fourth_order_node_offset() + control.counts_a.x;
}
// Gate O: the short-wave words, after the fourth-order ones, one per node: the
// field the short-wave stress reads, in x.
fn short_wave_node_offset() -> u32 {
    return fourth_order_sample_offset() + control.counts_a.y;
}
// A node's force entries (`ranges.xy`) and stiffness row (`stiffness.xy`)
// sit in slices of `ENTRY_SLICE` nodes, entry `k` of each node side by side,
// so the threads of a SIMD group read one contiguous stretch an iteration
// where a node's own range would have them read 32: a range is the node's
// first word and its count, and its next entry is `ENTRY_SLICE` words on.
// Each node still visits its entries in order (`pack_entry_slices`).
const ENTRY_SLICE: u32 = 32u;
fn entry_end(range: vec2<u32>) -> u32 { return range.x + range.y * ENTRY_SLICE; }
fn has_loss_stages() -> bool { return (control.boundary_offsets.w & 1u) != 0u; }
// A time-driven generation carrying loss reads its rates from loss records.
fn loss_records() -> bool { return (control.boundary_offsets.w & 64u) != 0u; }
// Gate O: the generation carries the integrated field `r`, one auxiliary lane
// per node at the tail of the auxiliary block.
fn restoring() -> bool { return (control.boundary_offsets.w & 128u) != 0u; }
fn integrated_index(node: u32) -> u32 {
    return control.counts_a.z - control.counts_a.x + node;
}
fn use_force_cache() -> bool { return (control.boundary_offsets.w & 4u) != 0u; }
// M0's fourth-order step (`docs/spikes/funfern-fourth-order-step.md`) and,
// beside a stiffness-side field law, its kick form.
fn fourth_order() -> bool { return (control.boundary_offsets.w & 256u) != 0u; }
fn fourth_order_kick_form() -> bool { return (control.boundary_offsets.w & 512u) != 0u; }
fn has_prescribed_trace() -> bool { return (control.boundary_offsets.w & 8u) != 0u; }
// The walls step by the trapezoid rule around the kicks
// (`docs/spikes/funfern-outgoing-wall-step-spike.md`): the first kick takes
// their explicit half beside the bulk's plain kick, the second the plain kick
// and then their implicit half over the whole step.
fn trapezoid_walls() -> bool { return (control.boundary_offsets.w & 1024u) != 0u; }
// The half-duration the wall's implicit solve runs over: half a kick under the
// half kicks, half the step under the trapezoid rule.
fn wall_solve_half() -> f32 {
    return select(control.evolution.w, control.evolution.z, trapezoid_walls());
}
fn accepted_slot() -> u32 { return control.event.z & 1u; }
fn event_operation() -> u32 { return control.event.z >> 8u; }
fn live_event() -> bool { return (control.event.z & 2u) != 0u; }
// Set where an event is refused, or a filter not taken, after `event_begin`
// folded the accepted lane's accounting bank into the totals the candidate
// starts from. That bank then reads as empty until the next commit replaces
// it; read as it stands, every later step counted it again (GPU-4 of the
// 2026-10-20 review).
const BANK_FOLDED: u32 = 4u;
fn accepted_bank(item: u32) -> vec4<f32> {
    if (control.event.z & BANK_FOLDED) != 0u { return vec4<f32>(0.0); }
    return scratch[accounting_bank_offset(accepted_slot()) + item].values;
}

// An event refused, or a filter not taken: the accepted lane stays, and the
// candidate's totals go back to the accepted ones, which hold its bank.
fn refuse_event() {
    control.event.z = accepted_slot() | BANK_FOLDED;
    control.candidate_accounting_a = control.accepted_accounting_a;
    control.candidate_accounting_b = control.accepted_accounting_b;
    control.candidate_accounting_c = control.accepted_accounting_c;
    atomicStore(&status.candidate, 0u);
}

const TEMPORAL_RUNTIME_WORDS_PER_SLOT: u32 = 3u;
// A material's runtime record: two slots, then one gate window per lane. A
// gate is authored rather than stamped, so it has one copy, moved in place.
const TEMPORAL_RUNTIME_GATE_WORD: u32 = 6u;
const TEMPORAL_RUNTIME_WORDS_PER_MATERIAL: u32 = 10u;

// The accepted material runtime travels in the state buffer, after the
// metadata word, rather than beside it. A Switch origin is stamped at a
// commit boundary and a carrier is re-anchored at one, so a consumer needs
// them from the same copy as the fields they explain; a separately arriving
// runtime copy would be status, not snapshot identity.
fn publish_snapshot_metadata() {
    // The accepted lane and the epoch's low 16 bits share a lane, exact in an
    // f32: a snapshot names its own epoch, which its step alone cannot at an
    // epoch's boundary (RT-5 of the 2026-10-20 review).
    state[control.counts_a.w].values = vec4<f32>(
        SNAPSHOT_METADATA_MAGIC,
        f32(accepted_slot() + 2u * (control.clock_u32.x & 0xffffu)),
        f32(control.clock_u32.w & 0xffffu),
        f32(control.clock_u32.w >> 16u));
    if !temporal_enabled() { return; }
    let header = tables[control.runtime_slots.z].data;
    let shape = tables[control.runtime_slots.z + 1u].data;
    let slot = control.runtime_slots.y & 1u;
    for (var record = 0u; record < shape.x; record += 1u) {
        let from_word = header.w + record * shape.z
            + slot * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
        let into_word = control.counts_a.w + 1u
            + record * TEMPORAL_RUNTIME_WORDS_PER_SLOT;
        for (var word = 0u; word < TEMPORAL_RUNTIME_WORDS_PER_SLOT; word += 1u) {
            state[into_word + word].values =
                bitcast<vec4<f32>>(tables[from_word + word].data);
        }
    }
}

fn inject_at(state_word: u32) {
    let injection = atomicLoad(&status.injection);
    if injection != 0u && state_word == atomicLoad(&status.injection_index) {
        reject(injection);
    }
}

fn accepted_q(node: u32) -> f32 {
    return select(state[node].values.x, state[node].values.y, accepted_slot() != 0u);
}
fn candidate_q(node: u32) -> f32 {
    return select(state[node].values.y, state[node].values.x, accepted_slot() != 0u);
}
fn set_candidate_q(node: u32, value: f32) {
    if accepted_slot() == 0u { state[node].values.y = value; }
    else { state[node].values.x = value; }
}
fn accepted_force(node: u32) -> f32 {
    return select(state[node].values.z, state[node].values.w, accepted_slot() != 0u);
}
fn candidate_force(node: u32) -> f32 {
    return select(state[node].values.w, state[node].values.z, accepted_slot() != 0u);
}
fn set_candidate_force(node: u32, value: f32) {
    if accepted_slot() == 0u { state[node].values.w = value; }
    else { state[node].values.z = value; }
}
fn accepted_b(sample: u32) -> vec2<f32> {
    return select(
        state[complementary_offset() + sample].values.xy,
        state[complementary_offset() + sample].values.zw,
        accepted_slot() != 0u);
}
fn candidate_b(sample: u32) -> vec2<f32> {
    return select(
        state[complementary_offset() + sample].values.zw,
        state[complementary_offset() + sample].values.xy,
        accepted_slot() != 0u);
}
fn set_candidate_b(sample: u32, value: vec2<f32>) {
    let word = complementary_offset() + sample;
    if accepted_slot() == 0u {
        state[word].values.z = value.x;
        state[word].values.w = value.y;
    } else {
        state[word].values.x = value.x;
        state[word].values.y = value.y;
    }
}
fn accepted_auxiliary(index: u32) -> f32 {
    let value = state[auxiliary_offset() + index].values;
    return select(value.x, value.y, accepted_slot() != 0u);
}
fn candidate_auxiliary(index: u32) -> f32 {
    let value = state[auxiliary_offset() + index].values;
    return select(value.y, value.x, accepted_slot() != 0u);
}
fn set_candidate_auxiliary(index: u32, value: f32) {
    let word = auxiliary_offset() + index;
    if accepted_slot() == 0u { state[word].values.y = value; }
    else { state[word].values.x = value; }
}

fn harmonic_value(signal: vec4<f32>, local_time: f32) -> f32 {
    return signal.x + signal.y * portable_sin(signal.w + signal.z * local_time);
}

// A drive record holds, for each of the two runtime slots, the carrier, the
// runtime word (kind, integrated-rate anchor, pulse shape, and in a patch
// upload the low half of a pulse's start) and a pulse window.
const DRIVE_WORDS: u32 = 6u;
const DRIVE_SLOT_WORDS: u32 = 3u;
const DRIVE_HARMONIC: u32 = 0u;
const DRIVE_INTEGRATED: u32 = 1u;
const DRIVE_PULSE: u32 = 2u;
const PULSE_FLAT_TOP: u32 = 0u;
const PULSE_GAUSSIAN: u32 = 1u;
// A prescribed node's `boundary.z` is one bit for the pin, two for a pulse's
// shape and, above them, one plus the index of its own pulse window.
const PRESCRIBED_SHAPE_SHIFT: u32 = 1u;
const PRESCRIBED_RECORD_SHIFT: u32 = 3u;
const PI: f32 = 3.14159265;
// e^-8: what a Gaussian envelope cut at four widths subtracts everywhere.
const GAUSSIAN_FLOOR: f32 = 3.3546262e-4;

// A pulse window is its start relative to the epoch origin, its repeat (zero
// for once), its half duration and its shape's own parameter: the edge of a
// flat top, the width of a Gaussian, the bandwidth of a sinc. This gives the
// seconds from the centre of the pulse under way at `local_time`, which lie
// in [-half, half) during a pulse and outside it between pulses.
fn pulse_offset(window: vec4<f32>, local_time: f32) -> f32 {
    var since = local_time - window.x;
    if window.y > 0.0 && since >= 0.0 {
        since -= window.y * floor(since / window.y);
    }
    return since - window.z;
}

// `funfern_core::PulseEnvelope::value_and_rate`, without the rate.
fn pulse_envelope(shape: u32, window: vec4<f32>, offset: f32) -> f32 {
    let half = window.z;
    if abs(offset) >= half { return 0.0; }
    if shape == PULSE_FLAT_TOP {
        let inside = half - abs(offset);
        if inside >= window.w { return 1.0; }
        return 0.5 - 0.5 * portable_cos(PI * inside / window.w);
    }
    if shape == PULSE_GAUSSIAN {
        let ratio = offset / window.w;
        return (exp(-0.5 * ratio * ratio) - GAUSSIAN_FLOOR) / (1.0 - GAUSSIAN_FLOOR);
    }
    let angle = 2.0 * PI * window.w * offset;
    var sinc_value = 1.0 - angle * angle / 6.0;
    if abs(angle) >= 1.0e-3 { sinc_value = portable_sin(angle) / angle; }
    return sinc_value * (0.5 + 0.5 * portable_cos(PI * offset / half));
}

// A pulse's carrier counts from the centre of the pulse, not from the epoch.
fn pulse_value(carrier: vec4<f32>, window: vec4<f32>, shape: u32, local_time: f32) -> f32 {
    let offset = pulse_offset(window, local_time);
    let envelope = pulse_envelope(shape, window, offset);
    if envelope == 0.0 { return 0.0; }
    return envelope * (carrier.x + carrier.y * portable_sin(carrier.z * offset + carrier.w));
}

// A pulse's start once the epoch origin moves `elapsed` later, kept small: a
// train's within one repeat before the origin, and a single pulse's, once it
// is over, where it cannot come round again.
fn pulse_start_after(window: vec4<f32>, elapsed: f32) -> f32 {
    var start = window.x - elapsed;
    if window.y > 0.0 {
        if start < 0.0 { start -= window.y * ceil(start / window.y); }
    } else {
        start = max(start, -(2.0 * window.z + 1.0));
    }
    return start;
}

fn prescribed_pulse_word(node: u32) -> u32 {
    return control.table_offsets.y + DRIVE_WORDS * control.counts_c.z
        + (nodes[node].boundary.z >> PRESCRIBED_RECORD_SHIFT) - 1u;
}

// A pinned node's field at `local_time`.
fn prescribed_value(node: u32, local_time: f32) -> f32 {
    let flags = nodes[node].boundary.z;
    if (flags >> PRESCRIBED_RECORD_SHIFT) == 0u {
        return harmonic_value(nodes[node].prescribed, local_time);
    }
    let window = bitcast<vec4<f32>>(tables[prescribed_pulse_word(node)].data);
    return pulse_value(
        nodes[node].prescribed, window, (flags >> PRESCRIBED_SHAPE_SHIFT) & 3u, local_time);
}

fn sinc(value: f32) -> f32 {
    if abs(value) < 0.0005 {
        let square = value * value;
        return 1.0 - square / 6.0 + square * square / 120.0;
    }
    return portable_sin(value) / value;
}

// An integrated drive's rate anchor carried `elapsed` on, to where its
// carrier's phase is already reduced to `phase`. Formed from that phase, the
// drive's mean rate, anchor + (b/ω) cos φ, carries over to f32's rounding of
// the sum: the drive evaluated at `elapsed` rounds its own phase apart from
// the reduced one at the magnitude of ω·elapsed, which moved the mean rate
// at every rebase and handoff for good (GPU-6 and GPU-10 of the 2026-10-20
// review). A carrier that has turned less than half a cycle keeps its phase
// to f32's resolution, and is read at `elapsed` directly, which stays exact
// as ω goes to zero.
fn carried_rate_anchor(
    anchor: f32, parameters: vec4<f32>, phase: f32, elapsed: f32,
) -> f32 {
    let turned = parameters.z * elapsed;
    if abs(turned) < PI {
        let half_phase = 0.5 * turned;
        return anchor + parameters.x * elapsed
            + parameters.y * elapsed * sinc(half_phase)
                * portable_sin(parameters.w + half_phase);
    }
    return anchor + parameters.x * elapsed
        + parameters.y / parameters.z * (portable_cos(parameters.w) - portable_cos(phase));
}

// Portable trigonometry: this block is the same in every shader that needs
// it, which `every_shader_carries_the_same_portable_trigonometry` holds.
// WGSL promises its own sin and cos only to 2^-11 absolute, and SwiftShader's
// are 1.9e-4 off everywhere, which carried a harmonic drive's field 2e-4 off
// the reference. These are 9e-8 off from multiply-adds alone: the argument
// loses its multiple of pi/2 in three parts, the first two short enough that
// their products with it are exact, through fma - Metal's fast math folded
// the plain differences back into one rounded pi/2 - and Cephes'
// single-precision polynomials take the rest on [-pi/4, pi/4].
//
// They give up the GPU's special-function units on purpose. A builtin is one
// or two of their instructions and this about twenty multiply-adds, but the
// step is bound by memory, not arithmetic: on the M1 Max the driven step costs
// 0.3% more for it and the sine-Gordon step, two calls a node a stage, 1.9%.
// Calls that repeat across nodes - a pump's carrier is its material's - are
// still made in place rather than once a stage, since handing the values on
// through memory would add to the traffic the step is bound by. The same
// arithmetic everywhere is the point: Metal and SwiftShader read the same
// errors at the same arguments.
const TRIG_TWO_OVER_PI: f32 = 0.63661975;
const TRIG_HALF_PI_1: f32 = 1.5703125;
const TRIG_HALF_PI_2: f32 = 4.837512969970703e-4;
const TRIG_HALF_PI_3: f32 = 7.549790126404332e-8;

// Past about 1e6 the product `x * 2/pi` rounds `k` off by more than one, and
// the polynomials, read outside [-pi/4, pi/4], came back as large as 81 by
// 1e7 and 4e18 by 1e10 (C8.2, 2026-11-11). What is left over then loses its
// own multiple again, each pass shrinking it by about 1e7, so six bring any
// finite f32 in; below 1e6 none runs and the bits are as they were. Out there
// it is the sine of the rounded argument, which holds no phase, but a sine.
// The quadrant is `k` mod 4 taken in f32, exact for every integer `k` holds,
// where `i32(k)` would leave i32's range past 3.4e9.
fn portable_sin_cos(x: f32) -> vec2<f32> {
    let k = round(x * TRIG_TWO_OVER_PI);
    var r = fma(-k, TRIG_HALF_PI_3, fma(-k, TRIG_HALF_PI_2, fma(-k, TRIG_HALF_PI_1, x)));
    var turns = k - 4.0 * floor(0.25 * k);
    for (var again = 0; again < 6 && abs(r) > 1.0; again += 1) {
        let more = round(r * TRIG_TWO_OVER_PI);
        r = fma(-more, TRIG_HALF_PI_3, fma(-more, TRIG_HALF_PI_2, fma(-more, TRIG_HALF_PI_1, r)));
        turns += more - 4.0 * floor(0.25 * more);
    }
    let z = r * r;
    let s = r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4));
    let c = 1.0 - 0.5 * z
        + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5));
    let quadrant = i32(turns) & 3;
    let swap = (quadrant & 1) != 0;
    let sine = select(s, c, swap);
    let cosine = select(c, s, swap);
    return vec2<f32>(
        select(sine, -sine, (quadrant & 2) != 0),
        select(cosine, -cosine, ((quadrant + 1) & 2) != 0),
    );
}

fn portable_sin(x: f32) -> f32 { return portable_sin_cos(x).x; }

fn portable_cos(x: f32) -> f32 { return portable_sin_cos(x).y; }

// The angle `value` names, in [-pi, pi]: its multiple of 2 pi taken out as
// above.
fn reduced_phase(value: f32) -> f32 {
    let k = round(value * (0.25 * TRIG_TWO_OVER_PI));
    return fma(-k, 4.0 * TRIG_HALF_PI_3,
        fma(-k, 4.0 * TRIG_HALF_PI_2, fma(-k, 4.0 * TRIG_HALF_PI_1, value)));
}
// End of the portable trigonometry.

// The clock's origin moved on by `increment`, as the clock keeps it: whole
// seconds in the first part and the fraction, in [0, 1), in the second. The
// whole seconds add exactly and the fractions stay under two, so nothing here
// rounds at the absolute time, and nothing recovers a rounding that a compiler
// could fold away. A compensated sum did that before 2026-10-18: Metal's fast
// math folded its rounding to zero, and a rebase 36 hours into a run kept only
// the rounded sum, 3.5e-3 s short; in Chrome's transfer even a guarded one lost
// it.
fn advance_origin(high: f32, low: f32, increment: f32) -> vec2<f32> {
    let whole = floor(increment);
    let fraction = low + (increment - whole);
    let carry = floor(fraction);
    return vec2<f32>(high + (whole + carry), fraction - carry);
}
// The square of the solver's orientation, which is ±1: exactly 1, and a value
// the compiler reads from the control buffer rather than knows. A difference
// of two times passes its coarse part through it, so that fast math cannot sum
// the parts first and round at the absolute time.
fn opaque_one() -> f32 {
    return control.evolution.y * control.evolution.y;
}

fn table_float(word: u32, lane: u32) -> f32 {
    return bitcast<f32>(tables[word].data[lane]);
}

fn temporal_enabled() -> bool {
    return (control.runtime_slots.w & 1u) != 0u;
}

fn smootherstep(value: f32) -> f32 {
    return value * value * value
        * (value * (value * 6.0 - 15.0) + 10.0);
}

fn temporal_switch_blend(runtime_word: u32, local_time: f32) -> f32 {
    let start_blend = table_float(runtime_word + 1u, 0u);
    let target_blend = table_float(runtime_word + 1u, 1u);
    let start_time = table_float(runtime_word + 1u, 2u);
    let duration = table_float(runtime_word + 1u, 3u);
    if duration == 0.0 { return target_blend; }
    let z = clamp((local_time - start_time) / duration, 0.0, 1.0);
    return start_blend + (target_blend - start_blend) * smootherstep(z);
}

// A record's carrier phase and gate at `local_time`. Ungated, the carrier
// runs on from its lane's runtime phase and the gate is one. Under a gate it
// counts from the pulse's centre from the authored phase, as a pulsed
// signal's does, and the gate is the envelope there, zero between pulses.
fn temporal_carrier(
    metadata: vec4<u32>, runtime_root: u32, runtime_word: u32,
    angular_frequency: f32, authored_phase: f32, local_time: f32,
) -> vec2<f32> {
    if (metadata.w & TEMPORAL_GATED) == 0u {
        return vec2<f32>(reduced_phase(
            table_float(runtime_word, metadata.y) + angular_frequency * local_time), 1.0);
    }
    let window = bitcast<vec4<f32>>(
        tables[runtime_root + TEMPORAL_RUNTIME_GATE_WORD + metadata.y].data);
    let offset = pulse_offset(window, local_time);
    return vec2<f32>(
        reduced_phase(authored_phase + angular_frequency * offset),
        pulse_envelope((metadata.w >> TEMPORAL_GATE_SHAPE_SHIFT) & 3u, window, offset));
}

fn temporal_factor(coefficient_word: u32, local_time: f32) -> f32 {
    let metadata = tables[coefficient_word].data;
    let runtime_header = tables[control.runtime_slots.z].data;
    let runtime_root = runtime_header.w + TEMPORAL_RUNTIME_WORDS_PER_MATERIAL * metadata.x;
    let runtime_word = runtime_root
        + TEMPORAL_RUNTIME_WORDS_PER_SLOT * (control.runtime_slots.y & 1u);
    let timing = temporal_carrier(metadata, runtime_root, runtime_word,
        table_float(coefficient_word + 1u, 3u), table_float(coefficient_word + 2u, 2u),
        local_time);
    let carrier = timing.x;
    let depth = table_float(coefficient_word + 1u, 2u);
    let shape = table_float(coefficient_word + 2u, 0u);
    let spatial_phase = table_float(coefficient_word + 2u, 1u);
    var swing = 0.0;
    switch metadata.z {
        case TEMPORAL_DRIVE_NONE: {}
        case TEMPORAL_DRIVE_PUMP: {
            swing = depth * portable_cos(carrier);
        }
        case TEMPORAL_DRIVE_CRYSTAL: {
            let cosine = portable_cos(carrier);
            var square: f32;
            if abs(shape) < 0.001 {
                square = cosine * (1.0
                    + shape * shape * (1.0 - cosine * cosine) / 3.0);
            } else {
                square = tanh(shape * cosine) / tanh(shape);
            }
            swing = depth * square;
        }
        case TEMPORAL_DRIVE_TRAVELLING: {
            swing = depth * portable_cos(carrier - spatial_phase);
        }
        // Packed metadata admits only the four cases above. Zero makes any
        // corrupted record fail the subsequent positive-factor/non-finite
        // candidate validation without embedding a NaN constant, which WebGPU
        // shader modules reject even in an unreachable branch.
        default: { return 0.0; }
    }
    let drive = 1.0 + timing.y * swing;
    let blend = temporal_switch_blend(runtime_word, local_time);
    var switch_factor = 1.0;
    if (metadata.w & TEMPORAL_HAS_ALTERNATE) != 0u {
        let alternate = table_float(coefficient_word + 1u, 1u);
        switch_factor += blend * (alternate - 1.0);
    }
    let factor = drive * switch_factor;
    return select(factor, 1.0 / factor, (metadata.w & TEMPORAL_INVERTED) != 0u);
}

fn temporal_primary_mass(node: u32, local_time: f32) -> f32 {
    let range = nodes[node].stiffness.zw;
    var mass = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let word = range.x + record * TEMPORAL_COEFFICIENT_WORDS;
        mass += table_float(word + 1u, 0u) * temporal_factor(word, local_time);
    }
    return mass;
}

fn temporal_inverse_primary_mass(node: u32, local_time: f32) -> f32 {
    return 1.0 / temporal_primary_mass(node, local_time);
}

// `1 − e^{−x}`, kept accurate as `x → 0`, where f32 would cancel it away.
// The share multiplies the flux every stage, so what matters is its absolute
// error, and the direct form's is half an f32 unit of one whatever `x` is,
// with the same sign stage after stage. Its series therefore runs up to
// 0.5, as its siblings' do: switching at 1e-3 left a common half-step rate
// such as 3.3e-3 (1/s at h = 6.6e-3) biased by 2e-8 a stage, a linear drift
// of 4e-5 in 1000 steps against the reference, and switching at 0.02 left
// the self-sustained emitter's gain, 0.046 a half step, biased by 6e-8.
fn one_minus_exp_neg(x: f32) -> f32 {
    return -exp_minus_one(-x);
}

// A node's loss rate at `local_time`: its materials' rates weighed by the
// masses in force, `Σ c_r(t) γ_r(t) / Σ c_r(t)`. A node shared by a pumped
// lossy material and a still one is not the rate either has alone, and the
// weight moves with the pump. Each loss record sits as far into the loss
// block as its coefficient record sits into the coefficient block.
fn node_loss_rate(node: u32, local_time: f32) -> f32 {
    let header = tables[control.runtime_slots.z].data;
    let losses = tables[control.runtime_slots.z + 2u].data;
    let range = nodes[node].stiffness.zw;
    var mass = 0.0;
    var weighted = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let word = range.x + record * TEMPORAL_COEFFICIENT_WORDS;
        let loss = losses.x + (word - header.x);
        let coefficient = table_float(word + 1u, 0u) * temporal_factor(word, local_time);
        mass += coefficient;
        weighted += coefficient * table_float(loss + 1u, 0u) * temporal_factor(loss, local_time);
    }
    return weighted / mass;
}

fn sample_loss_rate(sample: u32, local_time: f32) -> f32 {
    let header = tables[control.runtime_slots.z].data;
    let losses = tables[control.runtime_slots.z + 2u].data;
    let loss = losses.y + (samples[sample].nodes_b.w - header.z);
    return table_float(loss + 1u, 0u) * temporal_factor(loss, local_time);
}

// Gate O: a node carrying van der Pol, whose loss stage is the exact
// Bernoulli map and whose energy change is active gain.
fn node_is_active(node: u32) -> bool { return nodes[node].boundary.w != 0u; }

// Gate O: where each sample's short-wave viscosity `τ` sits, four to a word,
// or 0 when no self-oscillating law or short-wave loss acts. The short-wave
// passes leave `τ η C u` in each sample's scratch `zw` and gather it at the
// nodes; see `short_wave_viscosity` on the reference.
fn short_wave_offset() -> u32 {
    if !temporal_enabled() { return 0u; }
    return tables[control.runtime_slots.z + 2u].data.w;
}

// `e^{−x}`'s complement over `x`, `(1 − e^{−x})/x`, by its degree-8 series
// below |x| = 0.5 and the direct form above. The direct form divides its
// cancellation by `x`: against f64 it is off by 3.1e-6 between 0.02 and 0.1,
// 6.4e-7 to 0.3 and 2.6e-7 to 0.5, where the series holds 6.6e-8, 8.3e-8 and
// 1.0e-7, an f32 unit of a value near one. It keeps a series of its own
// rather than dividing `exp_minus_one` by `x`, which a flushed denormal `x`
// would make 0/0.
fn one_minus_exp_neg_over(x: f32) -> f32 {
    if abs(x) < 0.5 {
        return 1.0
            - x * (0.5
                - x * (1.0 / 6.0
                    - x * (1.0 / 24.0
                        - x * (1.0 / 120.0
                            - x * (1.0 / 720.0
                                - x * (1.0 / 5040.0 - x * (1.0 / 40320.0 - x / 362880.0)))))));
    }
    return (1.0 - exp(-x)) / x;
}

// A van der Pol node over one half step, exactly: `Q̇ = −(β + kQ²)Q` is the
// Bernoulli equation `ẏ = −2(β + ky)y` in `y = Q²`, whose solution keeps
// `Q`'s sign. `β` and `k = α/M²` weigh the node's materials by the masses in
// force at the half interval's midpoint, as the reference does. A node whose
// map follows its field takes `k = α (u/Q)²`, its secant, at the stage's
// midpoint flux in two passes, as the reference's `active_node_map` does.
fn active_loss_map(node: u32, flux: f32, second: bool) -> f32 {
    let header = tables[control.runtime_slots.z].data;
    let losses = tables[control.runtime_slots.z + 2u].data;
    let range = nodes[node].stiffness.zw;
    let duration = 0.5 * control.clock_f32.x;
    let rate_time = control.clock_f32.y + select(0.25, 0.75, second) * control.clock_f32.x;
    var mass = 0.0;
    var beta = 0.0;
    var alpha = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let word = range.x + record * TEMPORAL_COEFFICIENT_WORDS;
        let loss = losses.x + (word - header.x);
        let coefficient = table_float(word + 1u, 0u) * temporal_factor(word, rate_time);
        let rate = table_float(loss + 1u, 0u);
        mass += coefficient;
        if (tables[loss].data.w & TEMPORAL_LOSS_VAN_DER_POL) != 0u {
            beta -= coefficient * rate;
            alpha += coefficient * rate * table_float(loss + 3u, 0u);
        } else {
            beta += coefficient * rate * temporal_factor(loss, rate_time);
        }
    }
    beta /= mass;
    if !(temporal_enabled() && node_is_nonlinear(node)) {
        return bernoulli_step(flux, beta, alpha / (mass * mass * mass), duration);
    }
    let rate = alpha / mass;
    let predictor = bernoulli_step(
        flux, beta, active_secant(node, flux, rate, rate_time), duration);
    return bernoulli_step(
        flux, beta, active_secant(node, 0.5 * (flux + predictor), rate, rate_time), duration);
}

// `α (u/Q)²` at `flux`, through the node's own map at `local_time`.
fn active_secant(node: u32, flux: f32, alpha: f32, local_time: f32) -> f32 {
    if flux == 0.0 { return 0.0; }
    let ratio = temporal_primary_field(node, flux, local_time) / flux;
    return alpha * ratio * ratio;
}

// The exact Bernoulli map at a fixed `k` over `duration`.
fn bernoulli_step(flux: f32, beta: f32, k: f32, duration: f32) -> f32 {
    let x = 2.0 * beta * duration;
    let s = k * flux * flux * 2.0 * duration * one_minus_exp_neg_over(x);
    // A field far past the threshold is damped to a small share of itself in
    // one stage, where the departures below cancel: `d₂` nears −1, and the
    // multiplier kept only its f32 unit of one, 6e-8·√s of itself. A pulse
    // whose field peaked at 5.7e7 ended 118% off the reference, and its f64
    // twins a part in 1e9 apart (C8.2, 2026-11-11). Far from one the
    // multiplier is formed whole.
    if s >= 1.0 || abs(x) >= 1.0 {
        return flux * exp(-0.5 * x) / sqrt(1.0 + s);
    }
    // `Q·e^{−x/2}/√(1 + s)` as `Q + Q·(d₁ + d₂ + d₁d₂)`: the multiplier sits
    // within a few parts in a thousand of one and rounds the same way every
    // stage, so it is formed as its small departures, as the passive map is.
    let d1 = exp_minus_one(-0.5 * x);
    let root = sqrt(1.0 + s);
    let d2 = -s / (root * (1.0 + root));
    return flux + flux * (d1 + d2 + d1 * d2);
}

// `e^{z} − 1`, by its degree-9 series below |z| = 0.5 and the direct form
// above. The direct form is off by up to half an f32 unit of one whatever `z`
// is, with the same sign every stage, and the series by an f32 unit of the
// result: against f64 the series reads 1.4e-8 at worst up to 0.1, 5.4e-8 up
// to 0.3 and 9.3e-8 up to 0.5, where the direct form's 6.1e-8 to 8.5e-8 meets
// it; a shorter series falls behind the direct form before 0.5, degree 7
// past 0.3 and degree 5 past 0.1. Until 2026-10-11 the series stopped at
// 0.02, and a rate past it drifted from the reference by up to 1.2e-7 a step
// while a field grew, a rate error of a few 1e-5/s.
fn exp_minus_one(z: f32) -> f32 {
    if abs(z) < 0.5 {
        return z
            * (1.0
                + z * (0.5
                    + z * (1.0 / 6.0
                        + z * (1.0 / 24.0
                            + z * (1.0 / 120.0
                                + z * (1.0 / 720.0
                                    + z * (1.0 / 5040.0 + z * (1.0 / 40320.0 + z / 362880.0))))))));
    }
    return exp(z) - 1.0;
}

// The share one half-step of loss takes away. Each half map stands for its
// own half interval, so its rate is read at that interval's midpoint, as the
// reference reads it; packed fractions serve generations whose rates cannot
// move.
fn node_loss_fraction(node: u32, second: bool) -> f32 {
    if !loss_records() { return nodes[node].mass_loss.z; }
    let rate_time = control.clock_f32.y + select(0.25, 0.75, second) * control.clock_f32.x;
    return one_minus_exp_neg(0.5 * control.clock_f32.x * node_loss_rate(node, rate_time));
}

fn sample_loss_fraction(sample: u32, second: bool) -> f32 {
    if !loss_records() { return samples[sample].curl_6_loss.z; }
    let rate_time = control.clock_f32.y + select(0.25, 0.75, second) * control.clock_f32.x;
    return one_minus_exp_neg(0.5 * control.clock_f32.x * sample_loss_rate(sample, rate_time));
}

// Stored energy of a node and of a sample at `local_time`, through the maps
// in force: what a loss stage takes away is charged at those, not at the
// authored linear stores.
fn stage_primary_energy(node: u32, flux: f32, local_time: f32) -> f32 {
    if temporal_enabled() { return temporal_primary_energy(node, flux, local_time); }
    return 0.5 * flux * flux * nodes[node].mass_loss.y;
}

fn stage_complementary_energy(sample: u32, flux: vec2<f32>, local_time: f32) -> f32 {
    if temporal_enabled() { return temporal_complementary_energy(sample, flux, local_time); }
    return b_energy(sample, flux);
}

fn temporal_complementary_factor(sample: u32, local_time: f32) -> f32 {
    return temporal_factor(samples[sample].nodes_b.w, local_time);
}

// ---------------------------------------------------------------------------
// Field-dependent response: the executed Kerr and saturable maps
// ---------------------------------------------------------------------------
//
// A record's field law sits in its flag bits; its fourth word holds
// `(χ, saturation, amplitude bound or 0, minimum ḡ)`. Every executed law is
// even, so it reads `r = |field|`. These mirror `FieldLawValues` in the core.

fn field_kind(word: u32) -> u32 {
    return tables[word].data.w & TEMPORAL_FIELD_MASK;
}

// `ḡ(r)`, `ḡ + rḡ′` and the co-energy `∫₀ʳ ḡ(s)s ds`, as one vector.
fn field_response(word: u32, r: f32) -> vec3<f32> {
    let chi = table_float(word + 3u, 0u);
    let square = r * r;
    switch field_kind(word) {
        case TEMPORAL_FIELD_KERR: {
            return vec3<f32>(
                1.0 + chi * square,
                1.0 + 3.0 * chi * square,
                0.5 * square + 0.25 * chi * square * square);
        }
        case TEMPORAL_FIELD_SATURABLE: {
            let saturation = table_float(word + 3u, 1u);
            let sigma2 = saturation * saturation;
            let x = square / sigma2;
            let denominator = 1.0 + x;
            // `x − ln(1 + x)` cancels for small `x`; its series takes over
            // well before f32 loses the difference.
            var excess: f32;
            if x < 0.03 {
                excess = x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - x * 0.2)));
            } else {
                excess = x - log(denominator);
            }
            return vec3<f32>(
                1.0 + chi * square / denominator,
                1.0 + chi * square * (x + 3.0) / (denominator * denominator),
                0.5 * square + 0.5 * chi * sigma2 * sigma2 * excess);
        }
        default: { return vec3<f32>(1.0, 1.0, 0.5 * square); }
    }
}

fn node_is_nonlinear(node: u32) -> bool {
    if !field_laws() { return false; }
    let range = nodes[node].stiffness.zw;
    for (var record = 0u; record < range.y; record += 1u) {
        if field_kind(range.x + record * TEMPORAL_COEFFICIENT_WORDS) != 0u {
            return true;
        }
    }
    return false;
}

// The node's assembled map at `r`: `(P(r), P′(r), ∫₀ʳ P)`, summed over every
// material that meets there.
fn primary_site(node: u32, local_time: f32, r: f32) -> vec3<f32> {
    let range = nodes[node].stiffness.zw;
    var total = vec3<f32>(0.0);
    for (var record = 0u; record < range.y; record += 1u) {
        let word = range.x + record * TEMPORAL_COEFFICIENT_WORDS;
        let coefficient = table_float(word + 1u, 0u) * temporal_factor(word, local_time);
        let response = field_response(word, r);
        total += coefficient * vec3<f32>(response.x * r, response.y, response.z);
    }
    return total;
}

// `(Σ c ḡ_min, tightest amplitude bound or 0, Σ c χ over focusing Kerr)`:
// the solve's bracket.
fn primary_bracket(node: u32, local_time: f32) -> vec3<f32> {
    let range = nodes[node].stiffness.zw;
    var floor_value = 0.0;
    var bound = 0.0;
    var cubic = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let word = range.x + record * TEMPORAL_COEFFICIENT_WORDS;
        let coefficient = table_float(word + 1u, 0u) * temporal_factor(word, local_time);
        var minimum = 1.0;
        if field_kind(word) != 0u {
            minimum = table_float(word + 3u, 3u);
            let own = table_float(word + 3u, 2u);
            if own > 0.0 && (bound == 0.0 || own < bound) { bound = own; }
            let chi = table_float(word + 3u, 0u);
            if field_kind(word) == TEMPORAL_FIELD_KERR && chi > 0.0 {
                cubic += coefficient * chi;
            }
        }
        floor_value += coefficient * minimum;
    }
    return vec3<f32>(floor_value, bound, cubic);
}

// The bracket's top `goal/floor`, cut to the cube root a focusing Kerr term
// sets: every term of the map is at least zero and a focusing one at least
// `c χ r³`, so the root lies below `∛(goal/Σ c χ)`. From the linear top alone
// Newton walked down a cubic by a third a step, and 40 steps no longer
// reached the root once the drive passed about 1e10, where the CPU, from its
// cached field and with 200, did (C8.2, 2026-11-11). `pow` is widened by a
// part in 1e4, far past its rounding, which costs Newton one step.
fn cubic_top(goal: f32, linear_top: f32, cubic: f32) -> f32 {
    if !(cubic > 0.0) { return linear_top; }
    return min(linear_top, 1.0001 * pow(goal / cubic, 1.0 / 3.0));
}

// `r` solving `value(r) = goal` on `[0, high]` for an increasing map
// whose value, tangent and bound the caller supplies through `primary_site`
// or the single-record complementary form below. Returns -1 on failure, with
// the status already raised.
fn solve_primary_radius(node: u32, local_time: f32, goal: f32) -> f32 {
    let r = primary_radius_or_status(node, local_time, goal);
    if r < 0.0 {
        reject(u32(-r));
        return -1.0;
    }
    return r;
}

// The radius `solve_primary_radius` finds, or minus the status it raises,
// raising none: the painter reads a failed node as one it could not paint
// rather than stopping the run over a picture.
fn primary_radius_or_status(node: u32, local_time: f32, goal: f32) -> f32 {
    let bracket = primary_bracket(node, local_time);
    if !(bracket.x > 0.0) {
        return -f32(STATUS_INVERSE_DOMAIN);
    }
    var high = cubic_top(goal, goal / bracket.x, bracket.z);
    if bracket.y > 0.0 && high > bracket.y {
        if primary_site(node, local_time, bracket.y).x < goal * (1.0 - INVERSE_TOLERANCE) {
            return -f32(STATUS_INVERSE_DOMAIN);
        }
        high = bracket.y;
    }
    var low = 0.0;
    var r = 0.5 * high;
    for (var iteration = 0u; iteration < INVERSE_ITERATIONS; iteration += 1u) {
        let site = primary_site(node, local_time, r);
        let residual = site.x - goal;
        if abs(residual) <= max(INVERSE_TOLERANCE * goal, F32_MIN_NORMAL) { return r; }
        if residual < 0.0 { low = r; } else { high = r; }
        if high - low <= max(2.0 * 1.1920929e-7 * high, F32_MIN_NORMAL) {
            return 0.5 * (low + high);
        }
        let newton = r - residual / site.y;
        r = select(0.5 * (low + high), newton, newton > low && newton < high);
    }
    return -f32(STATUS_INVERSE_CONVERGENCE);
}

// The primary field `U = P⁻¹(Q)` at `local_time`. A node without a field law
// keeps the linear division, arithmetic unchanged.
fn temporal_primary_field(node: u32, flux: f32, local_time: f32) -> f32 {
    if !node_is_nonlinear(node) {
        return flux * temporal_inverse_primary_mass(node, local_time);
    }
    let goal = abs(flux);
    if goal == 0.0 { return 0.0; }
    let r = solve_primary_radius(node, local_time, goal);
    if r < 0.0 { return 0.0; }
    return select(-r, r, flux >= 0.0);
}

// The flux a node holds at `field`: `sign·P(|field|)`. A field past a declared
// bound has no flux on this branch of the map and is refused, as the inverse
// refuses the flux that would hold it.
fn temporal_primary_flux_of_field(node: u32, field: f32, local_time: f32) -> f32 {
    if !node_is_nonlinear(node) {
        return temporal_primary_mass(node, local_time) * field;
    }
    let bound = primary_bracket(node, local_time).y;
    if bound > 0.0 && abs(field) > bound {
        reject(STATUS_INVERSE_DOMAIN);
        return 0.0;
    }
    let magnitude = primary_site(node, local_time, abs(field)).x;
    return select(-magnitude, magnitude, field >= 0.0);
}

// `(ū, dū/dQ)` for the kick from `old` to `flux` at one node: the mean of
// `U` over the interval by two-point Gauss-Legendre, which is the reference's
// discrete gradient `ΔT/ΔQ` to an error of the fourth power of the step, and
// its exact derivative in `flux`. The quotient itself would lose to f32
// cancellation what the rule does not.
fn trace_gradient(node: u32, old: f32, flux: f32, local_time: f32) -> vec2<f32> {
    let middle = 0.5 * (old + flux);
    let half = 0.5 * (flux - old) * 0.57735027;
    let left = temporal_primary_field(node, middle - half, local_time);
    let right = temporal_primary_field(node, middle + half, local_time);
    let left_slope = 1.0 / primary_site(node, local_time, abs(left)).y;
    let right_slope = 1.0 / primary_site(node, local_time, abs(right)).y;
    let inner = 0.5 - 0.5 * 0.57735027;
    let outer = 0.5 + 0.5 * 0.57735027;
    return vec2<f32>(
        0.5 * (left + right),
        0.5 * (left_slope * inner + right_slope * outer));
}

// Stored energy of one node holding `flux`: `|Q|·r − ∫₀ʳ P`, and the linear
// `Q²/2m` where no law follows the field.
fn temporal_primary_energy(node: u32, flux: f32, local_time: f32) -> f32 {
    if !node_is_nonlinear(node) {
        return 0.5 * flux * flux * temporal_inverse_primary_mass(node, local_time);
    }
    let r = abs(temporal_primary_field(node, flux, local_time));
    return abs(flux) * r - primary_site(node, local_time, r).z;
}

// `r/(j|b|)` at one sample: the scalar that turns the force entry's folded
// `W curlᵀ J b` into `W curlᵀ v(b)`. For a linear record it is `1/factor`,
// exactly the division it replaces.
fn temporal_complementary_secant(sample: u32, flux: vec2<f32>, local_time: f32) -> f32 {
    let word = samples[sample].nodes_b.w;
    let factor = temporal_factor(word, local_time);
    if field_kind(word) == 0u { return 1.0 / factor; }
    let magnitude = length(flux);
    if magnitude == 0.0 { return 1.0 / factor; }
    let reference = samples[sample].constitutive.x;
    let coefficient = factor / reference;
    let r = solve_complementary_radius(word, coefficient, magnitude);
    if r < 0.0 { return 0.0; }
    return r / (reference * magnitude);
}

// The single-record radial solve `c ḡ(r) r = |b|`.
fn solve_complementary_radius(word: u32, coefficient: f32, goal: f32) -> f32 {
    let floor_value = coefficient * table_float(word + 3u, 3u);
    if !(floor_value > 0.0) {
        reject(STATUS_INVERSE_DOMAIN);
        return -1.0;
    }
    var high = goal / floor_value;
    let chi = table_float(word + 3u, 0u);
    if field_kind(word) == TEMPORAL_FIELD_KERR && chi > 0.0 {
        high = cubic_top(goal, high, coefficient * chi);
    }
    let bound = table_float(word + 3u, 2u);
    if bound > 0.0 && high > bound {
        if coefficient * field_response(word, bound).x * bound
            < goal * (1.0 - INVERSE_TOLERANCE) {
            reject(STATUS_INVERSE_DOMAIN);
            return -1.0;
        }
        high = bound;
    }
    var low = 0.0;
    var r = 0.5 * high;
    for (var iteration = 0u; iteration < INVERSE_ITERATIONS; iteration += 1u) {
        let response = field_response(word, r);
        let residual = coefficient * response.x * r - goal;
        if abs(residual) <= max(INVERSE_TOLERANCE * goal, F32_MIN_NORMAL) { return r; }
        if residual < 0.0 { low = r; } else { high = r; }
        if high - low <= max(2.0 * 1.1920929e-7 * high, F32_MIN_NORMAL) {
            return 0.5 * (low + high);
        }
        let newton = r - residual / (coefficient * response.y);
        r = select(0.5 * (low + high), newton, newton > low && newton < high);
    }
    reject(STATUS_INVERSE_CONVERGENCE);
    return -1.0;
}

// Stored energy of one sample holding `flux`, its weight included:
// `W(|b| r − c G(r))`, and the linear `½W b·Jb / factor` otherwise.
fn temporal_complementary_energy(sample: u32, flux: vec2<f32>, local_time: f32) -> f32 {
    let word = samples[sample].nodes_b.w;
    if field_kind(word) == 0u {
        return b_energy(sample, flux) / temporal_factor(word, local_time);
    }
    let magnitude = length(flux);
    if magnitude == 0.0 { return 0.0; }
    let reference = samples[sample].constitutive.x;
    let coefficient = temporal_factor(word, local_time) / reference;
    let r = solve_complementary_radius(word, coefficient, magnitude);
    if r < 0.0 { return 0.0; }
    let response = field_response(word, r);
    return samples[sample].constitutive.w * (magnitude * r - coefficient * response.z);
}

fn boundary_float(word: u32, lane: u32) -> f32 {
    return bitcast<f32>(boundary[word].data[lane]);
}

fn uploaded_temporal_factor(coefficient_word: u32, local_time: f32) -> f32 {
    let metadata = boundary[coefficient_word].data;
    let runtime_header = tables[control.runtime_slots.z].data;
    let runtime_root = runtime_header.w + TEMPORAL_RUNTIME_WORDS_PER_MATERIAL * metadata.x;
    let runtime_word = runtime_root
        + TEMPORAL_RUNTIME_WORDS_PER_SLOT * ((control.runtime_slots.y & 1u) ^ 1u);
    let timing = temporal_carrier(metadata, runtime_root, runtime_word,
        boundary_float(coefficient_word + 1u, 3u), boundary_float(coefficient_word + 2u, 2u),
        local_time);
    let carrier = timing.x;
    let depth = boundary_float(coefficient_word + 1u, 2u);
    let shape = boundary_float(coefficient_word + 2u, 0u);
    let spatial_phase = boundary_float(coefficient_word + 2u, 1u);
    var swing = 0.0;
    switch metadata.z {
        case TEMPORAL_DRIVE_NONE: {}
        case TEMPORAL_DRIVE_PUMP: { swing = depth * portable_cos(carrier); }
        case TEMPORAL_DRIVE_CRYSTAL: {
            let cosine = portable_cos(carrier);
            var square: f32;
            if abs(shape) < 0.001 {
                square = cosine * (1.0
                    + shape * shape * (1.0 - cosine * cosine) / 3.0);
            } else {
                square = tanh(shape * cosine) / tanh(shape);
            }
            swing = depth * square;
        }
        case TEMPORAL_DRIVE_TRAVELLING: {
            swing = depth * portable_cos(carrier - spatial_phase);
        }
        default: { return 0.0; }
    }
    let drive = 1.0 + timing.y * swing;
    let blend = temporal_switch_blend(runtime_word, local_time);
    var switch_factor = 1.0;
    if (metadata.w & TEMPORAL_HAS_ALTERNATE) != 0u {
        switch_factor += blend
            * (boundary_float(coefficient_word + 1u, 1u) - 1.0);
    }
    let factor = drive * switch_factor;
    return select(factor, 1.0 / factor,
        (metadata.w & TEMPORAL_INVERTED) != 0u);
}

fn packed_boundary_scalar(word_offset: u32, scalar_index: u32) -> f32 {
    return boundary_float(word_offset + scalar_index / 4u, scalar_index % 4u);
}

fn source_drive(drive: u32, local_time: f32) -> f32 {
    let base = control.table_offsets.y + DRIVE_WORDS * drive
        + DRIVE_SLOT_WORDS * (control.runtime_slots.x & 1u);
    let signal = vec4<f32>(
        table_float(base, 0u), table_float(base, 1u),
        table_float(base, 2u), table_float(base, 3u));
    let runtime = tables[base + 1u].data;
    if runtime.x == DRIVE_HARMONIC {
        return harmonic_value(signal, local_time);
    }
    if runtime.x == DRIVE_PULSE {
        return pulse_value(
            signal, bitcast<vec4<f32>>(tables[base + 2u].data), runtime.z, local_time);
    }
    let rate_anchor = table_float(base + 1u, 1u);
    let half_phase = 0.5 * signal.z * local_time;
    return rate_anchor + signal.x * local_time
        + signal.y * local_time * sinc(half_phase) * portable_sin(signal.w + half_phase);
}

fn source_rate(node: u32, local_time: f32) -> f32 {
    let range = nodes[node].ranges.zw;
    var result = 0.0;
    for (var entry = range.x; entry < range.x + range.y; entry += 1u) {
        let drive = tables[entry].data.x;
        result += table_float(entry, 2u) * source_drive(drive, local_time);
    }
    return result;
}

fn gathered_force(node: u32, second: bool) -> f32 {
    let range = nodes[node].ranges.xy;
    let driven = temporal_enabled();
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let index = tables[entry].data.x;
        let kind = tables[entry].data.y;
        let coefficient_x = table_float(entry, 2u);
        if kind == FORCE_KIND_GAP {
            let auxiliary = index - auxiliary_offset();
            result += coefficient_x * select(
                accepted_auxiliary(auxiliary), candidate_auxiliary(auxiliary),
                second || has_loss_stages());
        } else {
            let flux = select(
                accepted_b(index), candidate_b(index), second || has_loss_stages());
            // A time-driven generation's secant pass left `1/factor` at this
            // kick's instant, or a field law's `r/(j|b|)`, once a sample.
            var inverse_factor = 1.0;
            if driven {
                inverse_factor = scratch[sample_secant_offset() + index].values.x;
            }
            let coefficient = vec2<f32>(coefficient_x, table_float(entry, 3u));
            result += inverse_factor * dot(coefficient, flux);
        }
    }
    return result;
}

// The thin-gap springs among a node's entries. Without any the walk finds
// nothing and would return the same zero, so it is skipped.
fn gap_force(node: u32, second: bool) -> f32 {
    if control.counts_b.x == 0u { return 0.0; }
    let range = nodes[node].ranges.xy;
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y == FORCE_KIND_GAP {
            let auxiliary = tables[entry].data.x - auxiliary_offset();
            result += table_float(entry, 2u) * select(
                accepted_auxiliary(auxiliary), candidate_auxiliary(auxiliary),
                second || has_loss_stages());
        }
    }
    return result;
}

// The node's restoring record for its coefficient record at `word`: each sits
// a quarter as far into its block as the coefficient sits into its own.
fn restoring_record(word: u32) -> vec4<u32> {
    let header = tables[control.runtime_slots.z].data;
    let block = tables[control.runtime_slots.z + 2u].data.z;
    return tables[block + (word - header.x) / TEMPORAL_COEFFICIENT_WORDS].data;
}

// `Σ m₀ V′(r)` over the node's materials, at their authored lumped masses.
// A φ⁴ node past its declared bound fails the step, and a sine-Gordon node
// past the phase f32 holds, `SINE_GORDON_PHASE_BOUND` in the core; nothing
// is clipped.
fn restoring_force_at(node: u32, r: f32) -> f32 {
    let range = nodes[node].stiffness.zw;
    var result = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let entry = restoring_record(range.x + record * TEMPORAL_COEFFICIENT_WORDS);
        let mass = bitcast<f32>(entry.y);
        let coefficient = bitcast<f32>(entry.z);
        if entry.x == RESTORING_KLEIN_GORDON {
            result += mass * coefficient * r;
        } else if entry.x == RESTORING_SINE_GORDON {
            if abs(r) > bitcast<f32>(entry.w) { reject(STATUS_RESTORING_DOMAIN); }
            result += mass * coefficient * portable_sin(r);
        } else if entry.x == RESTORING_PHI4 {
            if abs(r) > bitcast<f32>(entry.w) { reject(STATUS_RESTORING_DOMAIN); }
            result += mass * coefficient * (r * r - 1.0) * r;
        }
    }
    return result;
}

// `Σ m₀ V(r)`. Sine-Gordon's `1 − cos r` is formed as `2 sin²(r/2)`, which f32
// would otherwise cancel away near the vacuum.
fn restoring_potential_at(node: u32, r: f32) -> f32 {
    let range = nodes[node].stiffness.zw;
    var result = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let entry = restoring_record(range.x + record * TEMPORAL_COEFFICIENT_WORDS);
        let mass = bitcast<f32>(entry.y);
        let coefficient = bitcast<f32>(entry.z);
        if entry.x == RESTORING_KLEIN_GORDON {
            result += 0.5 * mass * coefficient * r * r;
        } else if entry.x == RESTORING_SINE_GORDON {
            let half = portable_sin(0.5 * r);
            result += 2.0 * mass * coefficient * half * half;
        } else if entry.x == RESTORING_PHI4 {
            let well = r * r - 1.0;
            result += 0.25 * mass * coefficient * well * well;
        }
    }
    return result;
}

// The restoring force a kick holds: at the accepted `r` in the first, at the
// drifted candidate in the second. A loss stage has copied the accepted lane
// into the candidate before the first kick, as it does for the gaps.
fn restoring_force(node: u32, second: bool) -> f32 {
    if !restoring() { return 0.0; }
    let index = integrated_index(node);
    return restoring_force_at(node, select(
        accepted_auxiliary(index), candidate_auxiliary(index),
        second || has_loss_stages()));
}

// `Σ m₀ V″(r)`, the restoring law's stiffness on the integrated field, read at
// the `r` the kick at `second` holds.
fn restoring_curvature(node: u32, second: bool) -> f32 {
    if !restoring() { return 0.0; }
    let index = integrated_index(node);
    let r = select(
        accepted_auxiliary(index), candidate_auxiliary(index),
        second || has_loss_stages());
    let range = nodes[node].stiffness.zw;
    var result = 0.0;
    for (var record = 0u; record < range.y; record += 1u) {
        let entry = restoring_record(range.x + record * TEMPORAL_COEFFICIENT_WORDS);
        let mass = bitcast<f32>(entry.y);
        let coefficient = bitcast<f32>(entry.z);
        if entry.x == RESTORING_KLEIN_GORDON {
            result += mass * coefficient;
        } else if entry.x == RESTORING_SINE_GORDON {
            result += mass * coefficient * portable_cos(r);
        } else if entry.x == RESTORING_PHI4 {
            result += mass * coefficient * (3.0 * r * r - 1.0);
        }
    }
    return result;
}

// The source rate a kick integrates. The fourth-order step takes a twelfth
// of the rate's second difference over the step off each end, so a step's
// two kicks integrate it as Simpson's rule does.
fn step_source(node: u32, time: f32) -> f32 {
    let rate = source_rate(node, time);
    if !fourth_order() { return rate; }
    let h = control.clock_f32.x;
    return rate
        - (source_rate(node, time + h) - 2.0 * rate + source_rate(node, time - h)) / 12.0;
}

// A pinned node's signal less `1/divisor` of its second difference over the
// step: the offset a free node's drift field carries, `h²/24 · ü` in the
// drift form and the predictor's `h²/8 · ü` in the kick form.
fn expanded_signal(node: u32, time: f32, divisor: f32) -> f32 {
    let h = control.clock_f32.x;
    let value = prescribed_value(node, time);
    return value
        - (prescribed_value(node, time + h) - 2.0 * value + prescribed_value(node, time - h))
            / divisor;
}

// The kick form's force correction `h²/12 · L_b u̇` at a node, gathered from
// the tangent pass's sample words, the gap springs and the restoring law.
fn fourth_order_kick_correction(node: u32, second: bool) -> f32 {
    let range = nodes[node].ranges.xy;
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let coefficient = vec2<f32>(table_float(entry, 2u), table_float(entry, 3u));
        if tables[entry].data.y == FORCE_KIND_GAP {
            let gap = tables[control.table_offsets.x
                + tables[entry].data.x - auxiliary_offset()].data;
            result += coefficient.x * (
                scratch[fourth_order_node_offset() + gap.x].values.y
                - scratch[fourth_order_node_offset() + gap.y].values.y);
        } else {
            let sample = tables[entry].data.x;
            result += dot(coefficient, scratch[fourth_order_sample_offset() + sample].values.zw);
        }
    }
    result += restoring_curvature(node, second)
        * scratch[fourth_order_node_offset() + node].values.y;
    let h = control.clock_f32.x;
    return h * h / 12.0 * result;
}

// The force a kick holds: the medium's, and under the fourth-order kick form
// its `h²/12 · L_b u̇` correction.
fn kick_force(node: u32, second: bool) -> f32 {
    if fourth_order() && fourth_order_kick_form() {
        // The rate pass gathered this kick's force already.
        return scratch[fourth_order_node_offset() + node].values.w
            + fourth_order_kick_correction(node, second);
    }
    return force(node, second);
}

fn force(node: u32, second: bool) -> f32 {
    if use_force_cache() {
        let cached = select(accepted_force(node), candidate_force(node), second);
        return cached + gap_force(node, second) + restoring_force(node, second);
    }
    return gathered_force(node, second) + restoring_force(node, second);
}

// `time` is the instant whose nodal mass converts `Q` into a field. A driven
// medium's mass moves, so a caller inside the drift passes that stage's own
// midpoint; on a fixed generation the authored inverse mass is the same thing
// at every instant and the branch costs nothing.
fn stiffness_force(node: u32, time: f32) -> f32 {
    let range = nodes[node].stiffness.xy;
    var inverse_mass = nodes[node].mass_loss.y;
    if temporal_enabled() {
        inverse_mass = temporal_inverse_primary_mass(node, time);
    }
    let row_field = candidate_q(node) * inverse_mass;
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let column = tables[entry].data.x;
        var column_inverse_mass = nodes[column].mass_loss.y;
        if temporal_enabled() {
            column_inverse_mass = temporal_inverse_primary_mass(column, time);
        }
        let column_field = candidate_q(column) * column_inverse_mass;
        result += table_float(entry, 2u) * (column_field - row_field);
    }
    return result;
}

// `stiffness_force` on the free nodes' field, a pinned node's read as zero:
// the grid filter's update lands on the free nodes only, and read beside a
// pin its second difference coupled the pinned field in (NUM-9 of the
// 2026-10-20 review).
fn free_stiffness_force(node: u32, time: f32) -> f32 {
    let range = nodes[node].stiffness.xy;
    var row_field = 0.0;
    if nodes[node].boundary.z == 0u {
        row_field = candidate_q(node) * nodes[node].mass_loss.y;
    }
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let column = tables[entry].data.x;
        var column_field = 0.0;
        if nodes[column].boundary.z == 0u {
            column_field = candidate_q(column) * nodes[column].mass_loss.y;
        }
        result += table_float(entry, 2u) * (column_field - row_field);
    }
    return result;
}

fn constitutive_force(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    let driven = temporal_enabled();
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let sample = tables[entry].data.x;
            let coefficient = vec2<f32>(
                table_float(entry, 2u), table_float(entry, 3u));
            var inverse_factor = 1.0;
            if driven {
                inverse_factor = 1.0 / temporal_complementary_factor(
                    sample, control.clock_f32.y);
            }
            result += inverse_factor * dot(coefficient, accepted_b(sample));
        }
    }
    return result;
}

fn candidate_constitutive_force(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    let driven = temporal_enabled();
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let sample = tables[entry].data.x;
            let coefficient = vec2<f32>(
                table_float(entry, 2u), table_float(entry, 3u));
            var inverse_factor = 1.0;
            if driven {
                inverse_factor = 1.0 / temporal_complementary_factor(
                    sample, control.clock_f32.y);
            }
            result += inverse_factor * dot(coefficient, candidate_b(sample));
        }
    }
    return result;
}

// The force a flux maintenance's increment adds at a node, gathered as
// `candidate_constitutive_force` gathers the flux's, from the increment the
// samples' rows of scratch hold.
fn increment_force(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    let driven = temporal_enabled();
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let sample = tables[entry].data.x;
            let coefficient = vec2<f32>(
                table_float(entry, 2u), table_float(entry, 3u));
            var inverse_factor = 1.0;
            if driven {
                inverse_factor = 1.0 / temporal_complementary_factor(
                    sample, control.clock_f32.y);
            }
            result += inverse_factor
                * dot(coefficient, scratch[complementary_offset() + sample].values.xy);
        }
    }
    return result;
}

// `K (Sᵖ M⁻¹ x)` of one scratch lane, `p` the power of each node's reach the
// filter weighs that pass with: `K S² M⁻¹ K M⁻¹ Q` on `Q`, `S M⁻¹ K M⁻¹ S` on
// the force.
fn stiffness_of_scratch(node: u32, lane: u32, reach_power: u32) -> f32 {
    let range = nodes[node].stiffness.xy;
    let row_field = scratch[node].values[lane] * filter_static_weight(node, reach_power);
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let column = tables[entry].data.x;
        let column_field = scratch[column].values[lane] * filter_static_weight(column, reach_power);
        result += table_float(entry, 2u) * (column_field - row_field);
    }
    return result;
}

// The grid filter's reach `1/Λ̃` at a node, which stands where the global
// bound's `1/Λ` did; `CanonicalWaveOperator::grid_filter_reach`.
fn filter_node_reach(node: u32) -> f32 {
    return nodes[node].damping_support.z;
}

fn filter_static_weight(node: u32, reach_power: u32) -> f32 {
    let reach = filter_node_reach(node);
    return nodes[node].mass_loss.y * select(reach, reach * reach, reach_power == 2u);
}

fn b_energy(sample_index: u32, value: vec2<f32>) -> f32 {
    let constitutive = samples[sample_index].constitutive;
    let field = vec2<f32>(
        constitutive.x * value.x + constitutive.y * value.y,
        constitutive.y * value.x + constitutive.z * value.y);
    return 0.5 * constitutive.w * dot(value, field);
}

fn instantaneous_b_energy(sample_index: u32, value: vec2<f32>) -> f32 {
    let reference = b_energy(sample_index, value);
    if temporal_enabled() {
        return reference / temporal_complementary_factor(
            sample_index, control.clock_f32.y);
    }
    return reference;
}

// The filter's inner map at a node, cached by its site pass: `m⁻¹(t)`, or
// on a field-dependent node the tangent inverse `A = 1/P′(U)`, weighed by
// `reach_power` powers of the node's reach. Zero takes the lane as it is.
fn filter_node_weight(node: u32, reach_power: u32) -> f32 {
    if reach_power == 0u { return 1.0; }
    let reach = filter_node_reach(node);
    return scratch[node_field_offset() + node].values.z
        * select(reach, reach * reach, reach_power == 2u);
}

fn filter_compatible_flux(sample_index: u32, lane: u32, reach_power: u32) -> vec2<f32> {
    let sample = samples[sample_index];
    let reference_node = sample_node(sample, 0u);
    let reference = scratch[reference_node].values[lane]
        * filter_node_weight(reference_node, reach_power);
    var result = vec2<f32>(0.0);
    for (var local = 1u; local < 7u; local += 1u) {
        let node = sample_node(sample, local);
        let field = scratch[node].values[lane] * filter_node_weight(node, reach_power);
        result += sample_curl(sample, local) * (field - reference);
    }
    return control.evolution.y * result;
}

// `J_b x` in the folded units the force entries carry: `σx + (τ−σ)(n·x)n`,
// with the secant `σ = r/(j|b|)` and the radial tangent `τ` cached by the
// site pass at the accepted flux. A linear record has `σ = τ = 1/factor`,
// which is the frozen-time filter's division.
fn filter_tangent(sample: u32, flux: vec2<f32>) -> vec2<f32> {
    let cached = scratch[sample_secant_offset() + sample].values;
    let b = accepted_b(sample);
    let magnitude = length(b);
    if magnitude == 0.0 { return cached.y * flux; }
    let n = b / magnitude;
    return cached.y * flux + (cached.z - cached.y) * dot(n, flux) * n;
}

fn filter_gather(node: u32, second_pair: bool) -> f32 {
    let range = nodes[node].ranges.xy;
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let sample = tables[entry].data.x;
            let value = scratch[control.counts_a.x + sample].values;
            let flux = select(value.xy, value.zw, second_pair);
            let coefficient = vec2<f32>(
                table_float(entry, 2u), table_float(entry, 3u));
            result += dot(coefficient, flux);
        }
    }
    return result;
}

// `Cᵀ W v(b)` at the accepted flux, through the secants the site pass cached.
fn filter_temporal_force(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let sample = tables[entry].data.x;
            let coefficient = vec2<f32>(
                table_float(entry, 2u), table_float(entry, 3u));
            result += scratch[sample_secant_offset() + sample].values.y
                * dot(coefficient, accepted_b(sample));
        }
    }
    return result;
}

fn sample_node(sample: Sample, local: u32) -> u32 {
    if local < 4u { return sample.nodes_a[local]; }
    return sample.nodes_b[local - 4u];
}

fn sample_curl(sample: Sample, local: u32) -> vec2<f32> {
    switch local {
        case 0u: { return sample.curls_01.xy; }
        case 1u: { return sample.curls_01.zw; }
        case 2u: { return sample.curls_23.xy; }
        case 3u: { return sample.curls_23.zw; }
        case 4u: { return sample.curls_45.xy; }
        case 5u: { return sample.curls_45.zw; }
        default: { return sample.curl_6_loss.xy; }
    }
}

// In this entry point binding 7 is the transient upload buffer rather than
// the immutable outgoing-boundary table. Subsequent event stages do not read
// boundary data, so the same eight-binding layout remains portable.
@compute @workgroup_size(128)
fn live_event_stage(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let upload = boundary[0u].data;
    let operation = upload.x;
    // The header is staged even behind a failure, so that the commit answers
    // this event refused by its own serial. Behind a latch it once returned
    // first, and the commit answered the event before it: the host waited on
    // a pulse nothing would answer (C8.2, 2026-11-11).
    if i == 0u {
        control.event.y = upload.y;
        control.event.z = accepted_slot() | (control.event.z & BANK_FOLDED) | 2u
            | (operation << 8u);
        control.event.w = upload.w;
    }
    if stopped() { return; }
    if operation == 1u || operation == 4u {
        if i < control.counts_a.x && i < upload.z {
            scratch[i].values.x = bitcast<f32>(boundary[1u + i].data.x);
        }
        return;
    }
    // A flux maintenance: an increment for each complementary sample, held
    // where the samples' rows of scratch begin.
    if operation == 9u {
        if i < control.counts_a.y && i < upload.z {
            let word = boundary[1u + i].data;
            scratch[control.counts_a.x + i].values.x = bitcast<f32>(word.x);
            scratch[control.counts_a.x + i].values.y = bitcast<f32>(word.y);
        }
        return;
    }
    if operation == 3u {
        if i < control.counts_a.x {
            nodes[i].mass_loss.w = bitcast<f32>(boundary[1u + i].data.x);
        } else if i < control.counts_a.x + control.counts_a.y {
            let sample = i - control.counts_a.x;
            samples[sample].curl_6_loss.w = bitcast<f32>(
                boundary[1u + control.counts_a.x + sample].data.x);
        }
        return;
    }
    if (operation == 5u || operation == 6u) && i < control.counts_c.z {
        let source_slot = control.runtime_slots.x & 1u;
        let accepted_base = control.table_offsets.y + DRIVE_WORDS * i
            + DRIVE_SLOT_WORDS * source_slot;
        let candidate_base = control.table_offsets.y + DRIVE_WORDS * i
            + DRIVE_SLOT_WORDS * (source_slot ^ 1u);
        let upload_base = 1u + DRIVE_WORDS * i;
        var parameters = bitcast<vec4<f32>>(boundary[upload_base].data);
        var runtime = boundary[upload_base + 1u].data;
        var window = bitcast<vec4<f32>>(boundary[upload_base + 2u].data);
        // A patch rewrites a drive's numbers, never whether it is a pulse: the
        // two carry different runtime, so that change takes a new generation.
        if (runtime.x == DRIVE_PULSE) != (tables[accepted_base + 1u].data.x == DRIVE_PULSE) {
            reject(STATUS_LAYOUT);
        }
        if runtime.x == DRIVE_PULSE {
            // A pulse is a function of absolute time alone and takes effect as
            // authored. The upload is relative to t = 0 with the start as a
            // pair, which moves here onto the running epoch part by part.
            let start = (window.x - control.clock_origin.x) * opaque_one()
                + (bitcast<f32>(runtime.w) - control.clock_origin.y);
            window.x = pulse_start_after(vec4<f32>(start, window.yzw), 0.0);
            runtime.w = 0u;
        } else {
            let old_parameters = vec4<f32>(
                table_float(accepted_base, 0u), table_float(accepted_base, 1u),
                table_float(accepted_base, 2u), table_float(accepted_base, 3u));
            // The carrier runs on through the edit, from the phase it has
            // reached, and then steps by as much as the authored phase did,
            // which the upload carries in the phase's place. Kept continuous
            // alone, a phase edit changed nothing.
            let current_phase = reduced_phase(
                old_parameters.w + old_parameters.z * control.clock_f32.y);
            parameters.w = reduced_phase(
                current_phase + parameters.w - parameters.z * control.clock_f32.y);
            if runtime.x == DRIVE_INTEGRATED {
                let elapsed = control.clock_f32.y;
                let half_phase = 0.5 * parameters.z * elapsed;
                let new_integral = parameters.x * elapsed
                    + parameters.y * elapsed * sinc(half_phase)
                        * portable_sin(parameters.w + half_phase);
                runtime.y = bitcast<u32>(
                    source_drive(i, control.clock_f32.y) - new_integral);
            }
        }
        tables[candidate_base].data = bitcast<vec4<u32>>(parameters);
        tables[candidate_base + 1u].data = runtime;
        tables[candidate_base + 2u].data = bitcast<vec4<u32>>(window);
        if !finite_vector(parameters) || !finite_vector(window) { reject(STATUS_NON_FINITE); }
    }
    if operation == 6u && i < control.counts_a.x {
        let drive_words = DRIVE_WORDS * control.counts_c.z;
        let start = nodes[i].ranges.z;
        let count = nodes[i].ranges.w;
        for (var slot = 0u; slot < count; slot += 1u) {
            let entry = start + slot;
            let source_index = entry - control.counts_c.x;
            let weight = bitcast<f32>(boundary[1u + drive_words + source_index].data.x);
            tables[entry].data.w = bitcast<u32>(weight);
            if !finite_scalar(weight) { reject(STATUS_NON_FINITE); }
        }
    }
    if operation == 7u {
        if !temporal_enabled() { reject(STATUS_LAYOUT); return; }
        let header = tables[control.runtime_slots.z].data;
        let runtime_count = tables[control.runtime_slots.z + 1u].data.x;
        if upload.z >= runtime_count || upload.w > 1u {
            reject(STATUS_LAYOUT);
            return;
        }
        if i < runtime_count {
            let root = header.w + TEMPORAL_RUNTIME_WORDS_PER_MATERIAL * i;
            let accepted = root
                + TEMPORAL_RUNTIME_WORDS_PER_SLOT * (control.runtime_slots.y & 1u);
            let candidate = root
                + TEMPORAL_RUNTIME_WORDS_PER_SLOT * ((control.runtime_slots.y & 1u) ^ 1u);
            tables[candidate].data = tables[accepted].data;
            tables[candidate + 1u].data = tables[accepted + 1u].data;
            tables[candidate + 2u].data = tables[accepted + 2u].data;
            if i == upload.z {
                let target_blend = f32(upload.w);
                let duration = boundary_float(1u, 0u);
                // Clamped as the host clamps it: smootherstep rounds just past
                // 1 near the end of a ramp (NUM-4 of the 2026-10-20 review).
                var start = clamp(temporal_switch_blend(accepted, control.clock_f32.y), 0.0, 1.0);
                if duration == 0.0 { start = target_blend; }
                tables[candidate + 1u].data = bitcast<vec4<u32>>(vec4<f32>(
                    start, target_blend, control.clock_f32.y, duration));
                if !finite_scalar(start) || !finite_scalar(duration)
                    || duration < 0.0 {
                    reject(STATUS_LAYOUT);
                }
            }
        }
    }
    if operation == 8u {
        if !temporal_enabled() { reject(STATUS_LAYOUT); return; }
        let header = tables[control.runtime_slots.z].data;
        let table_metadata = tables[control.runtime_slots.z + 1u].data;
        let event_metadata = boundary[1u].data;
        if upload.z != header.y || upload.w != control.counts_a.y
            || event_metadata.x != table_metadata.x
            || event_metadata.y != TEMPORAL_COEFFICIENT_WORDS {
            reject(STATUS_LAYOUT);
            return;
        }
        if i < table_metadata.x {
            let frequency_offset = 2u
                + TEMPORAL_COEFFICIENT_WORDS * (upload.z + upload.w);
            let target_frequency = bitcast<vec4<f32>>(
                boundary[frequency_offset + i].data);
            let root = header.w + TEMPORAL_RUNTIME_WORDS_PER_MATERIAL * i;
            let accepted = root
                + TEMPORAL_RUNTIME_WORDS_PER_SLOT * (control.runtime_slots.y & 1u);
            let candidate = root
                + TEMPORAL_RUNTIME_WORDS_PER_SLOT * ((control.runtime_slots.y & 1u) ^ 1u);
            let old_phase = bitcast<vec4<f32>>(tables[accepted].data);
            let old_frequency = bitcast<vec4<f32>>(tables[accepted + 2u].data);
            var next_phase: vec4<f32>;
            for (var lane = 0u; lane < 4u; lane += 1u) {
                let current = reduced_phase(
                    old_phase[lane] + old_frequency[lane] * control.clock_f32.y);
                next_phase[lane] = reduced_phase(
                    current - target_frequency[lane] * control.clock_f32.y);
            }
            tables[candidate].data = bitcast<vec4<u32>>(next_phase);
            tables[candidate + 1u].data = tables[accepted + 1u].data;
            tables[candidate + 2u].data = bitcast<vec4<u32>>(target_frequency);
            if !finite_vector(next_phase) || !finite_vector(target_frequency)
                || any(target_frequency < vec4<f32>(0.0)) {
                reject(STATUS_LAYOUT);
            }
        }
    }
}

// Periodic grid damping is resident solver maintenance, not a host-authored
// event. Start the same staged paired filter without touching event serials or
// runtime ownership; the matching commit below accepts it atomically on the
// GPU before the next ordinary step in this command buffer.
@compute @workgroup_size(1)
fn resident_filter_begin() {
    if stopped() { return; }
    control.event.z = accepted_slot() | (control.event.z & BANK_FOLDED) | (2u << 8u);
    // `CANONICAL_GRID_FILTER_STRENGTH`, packed with the generation.
    control.event.w = bitcast<u32>(control.evolution.x);
}

@compute @workgroup_size(128)
fn event_begin(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() || event_operation() == 0u { return; }
    if i == 0u {
        control.candidate_accounting_a = control.accepted_accounting_a;
        control.candidate_accounting_b = control.accepted_accounting_b;
        control.candidate_accounting_c = control.accepted_accounting_c;
    }
    // State and the cumulative step-accounting bank share the accepted lane.
    // A zero-duration event flips that lane, so begin a fresh contribution
    // bank from the consolidated control totals rather than exposing the
    // previous candidate bank as accepted.
    if i < accounting_item_count() {
        let candidate = accounting_bank_offset(accepted_slot() ^ 1u) + i;
        scratch[candidate].values = vec4<f32>(0.0);
    }
    if i < control.counts_a.x {
        set_candidate_q(i, accepted_q(i));
        set_candidate_force(i, accepted_force(i));
    } else if i < control.counts_a.x + control.counts_a.y {
        let sample = i - complementary_offset();
        set_candidate_b(sample, accepted_b(sample));
    } else if i < control.counts_a.w {
        let auxiliary = i - auxiliary_offset();
        set_candidate_auxiliary(auxiliary, accepted_auxiliary(auxiliary));
    }
    if i < control.counts_c.z
        && event_operation() != 5u
        && event_operation() != 6u {
        let source_slot = control.runtime_slots.x & 1u;
        let accepted_base = control.table_offsets.y + DRIVE_WORDS * i
            + DRIVE_SLOT_WORDS * source_slot;
        let candidate_base = control.table_offsets.y + DRIVE_WORDS * i
            + DRIVE_SLOT_WORDS * (source_slot ^ 1u);
        for (var word = 0u; word < DRIVE_SLOT_WORDS; word += 1u) {
            tables[candidate_base + word].data = tables[accepted_base + word].data;
        }
    }
    inject_at(i);
}

@compute @workgroup_size(128)
fn event_simple_stage(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    let operation = event_operation();
    if operation == 8u {
        let upload = boundary[0u].data;
        let event_metadata = boundary[1u].data;
        if i == 0u {
            let maximum_dt = bitcast<f32>(event_metadata.z);
            if !finite_scalar(maximum_dt) || maximum_dt <= 0.0
                || control.clock_f32.x > maximum_dt {
                reject(STATUS_TIMESTEP);
            }
        }
        if i < control.counts_a.x {
            let header = tables[control.runtime_slots.z].data;
            let range = nodes[i].stiffness.zw;
            var mass = 0.0;
            for (var record = 0u; record < range.y; record += 1u) {
                let source = 2u + (range.x - header.x)
                    + record * TEMPORAL_COEFFICIENT_WORDS;
                mass += boundary_float(source + 1u, 0u)
                    * uploaded_temporal_factor(source, control.clock_f32.y);
            }
            if !finite_scalar(mass) || mass <= 0.0 { reject(STATUS_INVERSE_DOMAIN); }
        } else if i < control.counts_a.x + control.counts_a.y {
            let sample = i - control.counts_a.x;
            let source = 2u + TEMPORAL_COEFFICIENT_WORDS
                * (upload.z + sample);
            let factor = uploaded_temporal_factor(source, control.clock_f32.y);
            if !finite_scalar(factor) || factor <= 0.0 {
                reject(STATUS_INVERSE_DOMAIN);
            }
        }
        return;
    }
    if i < control.counts_a.x {
        if operation == 1u || operation == 4u {
            // A pulse is authored as a field increment, and the canonical state
            // is the integrated nodal flux, so it is scaled by the nodal mass
            // here rather than by the host. The event lands at a complete-step
            // boundary that the host cannot see ahead to, and a driven medium's
            // mass has moved by then: on a pump whose factor bottoms near a
            // fifth, an amplitude scaled by the authored mass arrives several
            // times too large or too small depending on the phase it meets.
            // A maintenance correction is already integrated and is added as is.
            var increment = scratch[i].values.x;
            if operation == 1u {
                var mass = nodes[i].mass_loss.x;
                if temporal_enabled() {
                    mass = temporal_primary_mass(i, control.clock_f32.y);
                }
                if !finite_scalar(mass) || mass <= 0.0 {
                    reject(STATUS_INVERSE_DOMAIN);
                }
                increment = mass * increment;
            }
            var next = accepted_q(i) + increment;
            if nodes[i].boundary.z != 0u {
                next = accepted_q(i);
            }
            set_candidate_q(i, next);
            if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
        } else if operation == 3u {
            let fraction = nodes[i].mass_loss.w;
            if !finite_scalar(fraction) || fraction < 0.0 || fraction > 1.0 {
                reject(STATUS_LAYOUT);
            }
        } else if operation == 9u && use_force_cache() {
            // The cache moves by the increment's force, as it moves by the
            // grid filter's correction. A stationary part pushes no node,
            // but what a solve leaves beside it does, as the reference's
            // gathered force has it; missed, the cache stood apart from the
            // flux for the rest of the generation (RT-01, 2026-11-10).
            let next_force = accepted_force(i) + increment_force(i);
            set_candidate_force(i, next_force);
            if !finite_scalar(next_force) { reject(STATUS_NON_FINITE); }
        }
    } else if operation == 3u && i < control.counts_a.x + control.counts_a.y {
        let sample = i - complementary_offset();
        let fraction = samples[sample].curl_6_loss.w;
        if !finite_scalar(fraction) || fraction < 0.0 || fraction > 1.0 {
            reject(STATUS_LAYOUT);
        }
    } else if operation == 9u && i < control.counts_a.x + control.counts_a.y {
        let sample = i - complementary_offset();
        let next = accepted_b(sample) + scratch[i].values.xy;
        set_candidate_b(sample, next);
        if !finite_vec2(next) { reject(STATUS_NON_FINITE); }
    }
}

// `(accepted, candidate)` stored energy of one node and one sample at the
// event instant, through the nonlinear maps on a field-dependent generation.
fn filter_node_energies(node: u32, candidate: f32) -> vec2<f32> {
    let time = control.clock_f32.y;
    let accepted = accepted_q(node);
    if field_laws() {
        return vec2<f32>(
            temporal_primary_energy(node, accepted, time),
            temporal_primary_energy(node, candidate, time));
    }
    let inverse_mass = temporal_inverse_primary_mass(node, time);
    return 0.5 * inverse_mass * vec2<f32>(accepted * accepted, candidate * candidate);
}

fn filter_sample_energies(sample: u32, candidate: vec2<f32>) -> vec2<f32> {
    if field_laws() {
        let time = control.clock_f32.y;
        return vec2<f32>(
            temporal_complementary_energy(sample, accepted_b(sample), time),
            temporal_complementary_energy(sample, candidate, time));
    }
    return vec2<f32>(
        instantaneous_b_energy(sample, accepted_b(sample)),
        instantaneous_b_energy(sample, candidate));
}

// The filter's maps frozen at the event instant, evaluated once per site:
// each node's field and inverse mass or tangent inverse, and each sample's
// secant and radial tangent (gate F on a field-dependent medium, the plain
// time-driven factors otherwise). The step caches share these words but
// refill them before they are read, so borrowing them between steps costs
// nothing.
@compute @workgroup_size(128)
fn filter_temporal_sites(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() || !temporal_enabled() { return; }
    let time = control.clock_f32.y;
    if i < control.counts_a.x {
        let field = temporal_primary_field(i, accepted_q(i), time);
        var weight = temporal_inverse_primary_mass(i, time);
        if node_is_nonlinear(i) {
            weight = 1.0 / primary_site(i, time, abs(field)).y;
        }
        scratch[node_field_offset() + i].values.y = field;
        scratch[node_field_offset() + i].values.z = weight;
        return;
    }
    let sample = i - control.counts_a.x;
    if sample >= control.counts_a.y { return; }
    let word = samples[sample].nodes_b.w;
    let factor = temporal_factor(word, time);
    var secant = 1.0 / factor;
    var tangent = secant;
    let magnitude = length(accepted_b(sample));
    if field_kind(word) != 0u && magnitude > 0.0 {
        let reference = samples[sample].constitutive.x;
        let r = solve_complementary_radius(word, factor / reference, magnitude);
        if r >= 0.0 {
            secant = r / (reference * magnitude);
            tangent = 1.0 / (factor * field_response(word, r).y);
        }
    }
    scratch[sample_secant_offset() + sample].values.y = secant;
    scratch[sample_secant_offset() + sample].values.z = tangent;
}

@compute @workgroup_size(128)
fn filter_first(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || node >= control.counts_a.x { return; }
    if temporal_enabled() {
        // The free nodes' field, as `free_stiffness_force` reads it.
        scratch[node].values.x = select(
            scratch[node_field_offset() + node].values.y, 0.0, nodes[node].boundary.z != 0u);
        // Gate O: the total force on the integrated field, `F + R`.
        var total = filter_temporal_force(node);
        if restoring() {
            total += restoring_force_at(node, accepted_auxiliary(integrated_index(node)));
        }
        scratch[node].values.y = total;
        return;
    }
    scratch[node].values.x = free_stiffness_force(node, control.clock_f32.y);
    scratch[node].values.y = constitutive_force(node);
}

@compute @workgroup_size(128)
fn filter_second(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    if temporal_enabled() {
        if i >= control.counts_a.y { return; }
        let first = filter_tangent(i, filter_compatible_flux(i, 0u, 0u));
        let second = filter_tangent(i, filter_compatible_flux(i, 1u, 1u));
        scratch[control.counts_a.x + i].values = vec4<f32>(first, second);
        return;
    }
    if i >= control.counts_a.x { return; }
    let node = i;
    scratch[node].values.z = stiffness_of_scratch(node, 0u, 2u);
    scratch[node].values.w = stiffness_of_scratch(node, 1u, 1u);
}

@compute @workgroup_size(128)
fn filter_temporal_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || !temporal_enabled() || node >= control.counts_a.x { return; }
    scratch[node].values.z = filter_gather(node, false);
    scratch[node].values.w = filter_gather(node, true);
}

@compute @workgroup_size(128)
fn filter_temporal_samples(@builtin(global_invocation_id) id: vec3<u32>) {
    let sample = id.x;
    if stopped() || !temporal_enabled() || sample >= control.counts_a.y { return; }
    let primary_flux = filter_tangent(sample, filter_compatible_flux(sample, 2u, 2u));
    let correction = filter_compatible_flux(sample, 3u, 1u);
    let next = accepted_b(sample) - bitcast<f32>(control.event.w) * correction;
    // The commit test's two energies of this sample, formed here in parallel
    // so the single-workgroup validation only sums them. The pair lanes are
    // free again: the finalize reads only the primary flux beside them.
    scratch[control.counts_a.x + sample].values =
        vec4<f32>(primary_flux, filter_sample_energies(sample, next));
    set_candidate_b(sample, next);
    if !finite_vec2(next) {
        reject(STATUS_NON_FINITE);
    }
}

@compute @workgroup_size(128)
fn filter_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    let scale = bitcast<f32>(control.event.w);
    if temporal_enabled() {
        if i >= control.counts_a.x { return; }
        // A pin holds its data at this endpoint; there is nothing to filter
        // and no exchange to account.
        var next = accepted_q(i) - scale * filter_gather(i, false);
        if nodes[i].boundary.z != 0u { next = accepted_q(i); }
        set_candidate_q(i, next);
        var energies = filter_node_energies(i, next);
        // Gate O: `r` takes the correction `b` takes through `ηC`,
        // `δψ = −α S A K A S (F + R)`, read from the gathered lane before the
        // energies overwrite it; its store joins the commit test.
        if restoring() {
            let index = integrated_index(i);
            let old_r = accepted_auxiliary(index);
            let next_r = old_r - scale * filter_node_weight(i, 1u) * scratch[i].values.w;
            set_candidate_auxiliary(index, next_r);
            energies += vec2<f32>(
                restoring_potential_at(i, old_r), restoring_potential_at(i, next_r));
            if !finite_scalar(next_r) { reject(STATUS_NON_FINITE); }
        }
        scratch[i].values.z = energies.x;
        scratch[i].values.w = energies.y;
        let next_force = candidate_constitutive_force(i);
        set_candidate_force(i, next_force);
        if !finite_scalar(next) || !finite_scalar(next_force) {
            reject(STATUS_NON_FINITE);
        }
        return;
    }
    if i < control.counts_a.x {
        var next = accepted_q(i) - scale * scratch[i].values.z;
        if nodes[i].boundary.z != 0u { next = accepted_q(i); }
        set_candidate_q(i, next);
        let next_force = accepted_force(i) - scale * stiffness_of_scratch(i, 3u, 1u);
        set_candidate_force(i, next_force);
        if !finite_scalar(next) || !finite_scalar(next_force) {
            reject(STATUS_NON_FINITE);
        }
        return;
    }
    if i < control.counts_a.x + control.counts_a.y {
        let sample_index = i - complementary_offset();
        let sample = samples[sample_index];
        let reference = scratch[sample.nodes_a.x].values.w
            * filter_static_weight(sample.nodes_a.x, 1u);
        var correction = vec2<f32>(0.0);
        for (var local = 1u; local < 7u; local += 1u) {
            let node = sample_node(sample, local);
            let field = scratch[node].values.w * filter_static_weight(node, 1u);
            correction += sample_curl(sample, local) * (field - reference);
        }
        let next = accepted_b(sample_index) - scale * control.evolution.y * correction;
        set_candidate_b(sample_index, next);
        if !finite_vec2(next) {
            reject(STATUS_NON_FINITE);
        }
    }
}

@compute @workgroup_size(128)
fn event_validate(@builtin(local_invocation_id) id: vec3<u32>) {
    let local = id.x;
    let participating = !stopped();
    // A time-driven filter formed every site's energies in its own parallel
    // passes; the rest are cheap enough to form here.
    let precomputed = temporal_enabled() && event_operation() == 2u;
    var energies = vec2<f32>(0.0);
    if participating {
        for (var node = local; node < control.counts_a.x; node += WORKGROUP_SIZE) {
            if precomputed {
                energies += scratch[node].values.zw;
                continue;
            }
            var inverse_mass = nodes[node].mass_loss.y;
            if temporal_enabled() {
                inverse_mass = temporal_inverse_primary_mass(node, control.clock_f32.y);
            }
            let accepted = accepted_q(node);
            let candidate = candidate_q(node);
            energies += 0.5 * inverse_mass * vec2<f32>(accepted * accepted, candidate * candidate);
        }
        for (var sample = local; sample < control.counts_a.y; sample += WORKGROUP_SIZE) {
            if precomputed {
                energies += scratch[control.counts_a.x + sample].values.zw;
                continue;
            }
            energies.x += instantaneous_b_energy(sample, accepted_b(sample));
            energies.y += instantaneous_b_energy(sample, candidate_b(sample));
        }
    }
    let total = reduce_boundary_vector(local, energies);
    if !participating || local != 0u { return; }
    if !finite_vec2(total) {
        reject(STATUS_NON_FINITE);
        return;
    }
    let change = total.y - total.x;
    switch event_operation() {
        case 1u: { control.candidate_accounting_a.x += change; }
        case 2u: {
            let tolerance = 5.0e-6 * max(total.x, 1.0);
            if change > tolerance { reject(STATUS_TIMESTEP); }
            control.candidate_accounting_b.y += max(-change, 0.0);
        }
        case 4u, 9u: { control.candidate_accounting_b.z += change; }
        default: {}
    }
}

@compute @workgroup_size(128)
fn event_accept_tables(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if atomicLoad(&status.candidate) != 0u || atomicLoad(&status.latch) != 0u { return; }
    if event_operation() == 8u {
        let upload = boundary[0u].data;
        let header = tables[control.runtime_slots.z].data;
        let primary_words = TEMPORAL_COEFFICIENT_WORDS * upload.z;
        let coefficient_words = primary_words
            + TEMPORAL_COEFFICIENT_WORDS * upload.w;
        if i < coefficient_words {
            var target_word = header.x + i;
            if i >= primary_words {
                target_word = header.z + i - primary_words;
            }
            tables[target_word].data = boundary[2u + i].data;
        }
        // The target's filter reach, after its runtime words: it bounds the
        // patched trajectory, not the one the generation compiled.
        if i < control.counts_a.x {
            nodes[i].damping_support.z = bitcast<f32>(
                boundary[2u + coefficient_words + boundary[1u].data.x + i].data.x);
        }
        return;
    }
    if event_operation() == 6u {
        if i < control.counts_a.x {
            let start = nodes[i].ranges.z;
            let count = nodes[i].ranges.w;
            for (var slot = 0u; slot < count; slot += 1u) {
                let entry = start + slot;
                tables[entry].data.z = tables[entry].data.w;
            }
        }
        return;
    }
    if event_operation() != 3u { return; }
    if i < control.counts_a.x {
        nodes[i].mass_loss.z = nodes[i].mass_loss.w;
    } else if i < control.counts_a.x + control.counts_a.y {
        let sample = i - complementary_offset();
        samples[sample].curl_6_loss.z = samples[sample].curl_6_loss.w;
    }
}

@compute @workgroup_size(1)
fn commit_event() {
    // A latched failure holds every later event as it holds every later step:
    // their stages returned on `stopped()`, computed nothing and folded no
    // bank. Refusing one cleared the candidate code, so a second event before
    // the host read the latch found none and committed, taking the failed
    // step's lane for accepted (C8.2, 2026-11-11). A live event is answered
    // refused with the latch's code; nothing else moves.
    let latched = atomicLoad(&status.latch);
    if latched != 0u {
        if live_event() {
            control.event_result = vec4<u32>(
                control.event.y, event_operation(), control.event.y, latched);
        }
        return;
    }
    let failure = atomicLoad(&status.candidate);
    if failure != 0u {
        if live_event() {
            control.event_result = vec4<u32>(
                control.event.y, event_operation(), control.event.y, failure);
            refuse_event();
        } else {
            atomicMax(&status.latch, failure);
        }
        return;
    }
    let operation = event_operation();
    control.event.z = accepted_slot() ^ 1u;
    control.event.x = control.event.y;
    control.accepted_accounting_a = control.candidate_accounting_a;
    control.accepted_accounting_b = control.candidate_accounting_b;
    control.accepted_accounting_c = control.candidate_accounting_c;
    if operation == 3u {
        // A law patch rewrites the loss flags; the trace's pins, the
        // integrator and the wall step stay as compiled.
        var flags = control.boundary_offsets.w & (8u | 256u | 512u | 1024u);
        flags |= control.event.w & 1u;
        flags |= 2u;
        flags |= control.event.w & 4u;
        control.boundary_offsets.w = flags;
        control.runtime_serials.y = control.event.y;
    } else if operation == 1u {
        control.runtime_serials.z = control.event.y;
    } else if operation == 4u || operation == 9u {
        control.runtime_serials.w = control.event.y;
    } else if operation == 5u || operation == 6u {
        control.runtime_serials.x = control.event.y;
        control.runtime_slots.x ^= 1u;
    } else if operation == 7u {
        control.runtime_serials.y = control.event.y;
        control.runtime_slots.y ^= 1u;
    } else if operation == 8u {
        control.runtime_serials.y = control.event.y;
        control.runtime_slots.y ^= 1u;
        control.clock_f32.w = bitcast<f32>(boundary[1u].data.z);
    }
    control.event_result = vec4<u32>(
        control.event.y, operation, control.event.y, 0u);
    publish_snapshot_metadata();
}

@compute @workgroup_size(1)
fn resident_filter_commit() {
    // A filter encoded after a latched failure did not run - its stages
    // return on `stopped()` - and the code it would judge is the failed
    // step's. Taken for a filter not taken, it was cleared, and every step
    // after committed with nothing computed (GPU-1 of the 2026-10-20 review).
    if atomicLoad(&status.latch) != 0u {
        return;
    }
    let failure = atomicLoad(&status.candidate);
    // On a field-dependent medium the tangent polynomial is dissipative only
    // to first order, and so is the total-force correction on a nonlinear
    // restoring law, so a candidate that gains energy, or leaves the map's
    // domain, is a filter not taken rather than a fault: the accepted lane
    // stays and stepping continues. A linear filter cannot gain energy, and
    // anything non-finite is a fault on either.
    if failure != 0u && (field_laws() || restoring()) && (failure == STATUS_TIMESTEP
        || failure == STATUS_INVERSE_DOMAIN || failure == STATUS_INVERSE_CONVERGENCE) {
        refuse_event();
        return;
    }
    if failure != 0u {
        atomicMax(&status.latch, failure);
        return;
    }
    control.event.z = accepted_slot() ^ 1u;
    control.accepted_accounting_a = control.candidate_accounting_a;
    control.accepted_accounting_b = control.candidate_accounting_b;
    control.accepted_accounting_c = control.candidate_accounting_c;
    publish_snapshot_metadata();
}

// The store a handoff carries, valued by the generation that holds it: the
// bulk through the maps in force at `local_time` - a pumped or switched
// coefficient's own value, a field law's store - and the restoring law's
// potential. The gaps and the walls' memory the transfer values, the same on
// either side. A handoff's edit is the target's less the source's; valued by
// the authored quadratic stores, which are neither side's on a time-driven
// generation, it booked nothing for a pumped medium's edit and missed the
// potential `r` holds (found 2026-10-15).
fn handoff_stored_energy(local: u32, accepted: bool, local_time: f32) -> f32 {
    var energy = 0.0;
    for (var node = local; node < control.counts_a.x; node += WORKGROUP_SIZE) {
        energy += stage_primary_energy(
            node, select(candidate_q(node), accepted_q(node), accepted), local_time);
        if restoring() {
            let index = integrated_index(node);
            energy += restoring_potential_at(node, select(
                candidate_auxiliary(index), accepted_auxiliary(index), accepted));
        }
    }
    for (var sample = local; sample < control.counts_a.y; sample += WORKGROUP_SIZE) {
        energy += stage_complementary_energy(
            sample, select(candidate_b(sample), accepted_b(sample), accepted), local_time);
    }
    reduced_values[local] = energy;
    workgroupBarrier();
    var width = WORKGROUP_SIZE / 2u;
    loop {
        if width == 0u { break; }
        if local < width {
            reduced_values[local] += reduced_values[local + width];
        }
        workgroupBarrier();
        width /= 2u;
    }
    return reduced_values[0];
}

// The source's store at the state it hands over, at its accepted instant, in
// its reserved accounting word; `account_handoff` reads it there.
@compute @workgroup_size(128)
fn handoff_source_energy(@builtin(local_invocation_id) id: vec3<u32>) {
    let energy = handoff_stored_energy(id.x, true, control.clock_f32.y);
    if id.x == 0u {
        control.accepted_accounting_c.y = energy;
    }
}

// The target's store at the state it was handed, its pins set, at its epoch's
// start where `handoff_finalize` pinned it; `account_handoff` reads it and
// clears the word.
@compute @workgroup_size(128)
fn handoff_target_energy(@builtin(local_invocation_id) id: vec3<u32>) {
    let energy = handoff_stored_energy(id.x, false, 0.0);
    if id.x == 0u {
        control.candidate_accounting_c.z = energy;
    }
}

@compute @workgroup_size(128)
fn handoff_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    if i < control.counts_a.x {
        let before = candidate_q(i);
        var next = before;
        var exchange = 0.0;
        let nonlinear = temporal_enabled() && node_is_nonlinear(i);
        if nodes[i].boundary.z != 0u {
            // Through the map in force at the handoff, as the steps pin: on a
            // driven generation a linear node's mass is not the authored one
            // (GPU-3 of the 2026-10-20 review). Valued as
            // `handoff_target_energy` values the node, so the edit the
            // handoff books is the store's change before the pin.
            next = pinned_trace_flux(i, 0.0);
            exchange = stage_primary_energy(i, next, 0.0)
                - stage_primary_energy(i, before, 0.0);
            set_candidate_q(i, next);
        }
        // A generation whose map follows its field admits the transferred
        // flux only where the map can hold it. A node past its declared
        // bound rejects the handoff here, and the running generation stays;
        // left to the first step, it would fail after the old one was gone.
        if nonlinear {
            temporal_primary_field(i, next, 0.0);
        }
        let next_force = candidate_constitutive_force(i);
        set_candidate_force(i, next_force);
        scratch[i].values.y = exchange;
        if !finite_scalar(next) || !finite_scalar(next_force) {
            reject(STATUS_NON_FINITE);
        }
        inject_at(i);
        return;
    }
    if i < control.counts_a.x + control.counts_a.y {
        let sample = i - control.counts_a.x;
        let value = candidate_b(sample);
        if !finite_vec2(value) {
            reject(STATUS_NON_FINITE);
        }
        if temporal_enabled() && field_kind(samples[sample].nodes_b.w) != 0u {
            temporal_complementary_secant(sample, value, 0.0);
        }
        inject_at(i);
        return;
    }
    if i < control.counts_a.w {
        let auxiliary = i - auxiliary_offset();
        let value = candidate_auxiliary(auxiliary);
        if !finite_scalar(value) {
            reject(STATUS_NON_FINITE);
        }
        // Gate O: a transferred `r` past a φ⁴ bound rejects the handoff here,
        // and the running generation stays.
        let first_integrated = control.counts_a.z - control.counts_a.x;
        if restoring() && auxiliary >= first_integrated {
            restoring_force_at(auxiliary - first_integrated, value);
        }
        inject_at(i);
    }
}

@compute @workgroup_size(128)
fn handoff_reduce_prescribed(@builtin(local_invocation_id) id: vec3<u32>) {
    let local = id.x;
    let participating = !stopped();
    var exchange = 0.0;
    if participating {
        for (var node = local; node < control.counts_a.x; node += WORKGROUP_SIZE) {
            exchange += scratch[node].values.y;
        }
    }
    let total = reduce_boundary_scalar(local, exchange);
    if participating && local == 0u {
        control.candidate_accounting_a.y += total;
    }
}

@compute @workgroup_size(128)
fn handoff_clear_scratch(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&scratch) { scratch[id.x].values = vec4<f32>(0.0); }
}

@compute @workgroup_size(1)
fn handoff_commit() {
    var failure = atomicLoad(&status.candidate);
    if !finite_vector(control.candidate_accounting_a)
        || !finite_vector(control.candidate_accounting_b)
        || !finite_vector(control.candidate_accounting_c) {
        failure = max(failure, STATUS_NON_FINITE);
    }
    if failure != 0u {
        atomicMax(&status.latch, failure);
        atomicStore(&status.handoff, 0u);
        return;
    }
    control.event.z = accepted_slot() ^ 1u;
    control.accepted_accounting_a = control.candidate_accounting_a;
    control.accepted_accounting_b = control.candidate_accounting_b;
    control.accepted_accounting_c = control.candidate_accounting_c;
    atomicStore(&status.transaction_1, control.clock_u32.w);
    atomicStore(&status.transaction_2, control.clock_u32.z);
    atomicStore(&status.handoff, 0u);
    publish_snapshot_metadata();
}

@compute @workgroup_size(128)
fn rebase_clock_records(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    let elapsed = control.clock_f32.y;
    if i < control.counts_a.x && nodes[i].boundary.z != 0u {
        if (nodes[i].boundary.z >> PRESCRIBED_RECORD_SHIFT) == 0u {
            nodes[i].prescribed.w = reduced_phase(
                nodes[i].prescribed.w + nodes[i].prescribed.z * elapsed);
        } else {
            // A pulse's carrier counts from its own centre; only its start
            // moves with the origin.
            let word = prescribed_pulse_word(i);
            var window = bitcast<vec4<f32>>(tables[word].data);
            window.x = pulse_start_after(window, elapsed);
            tables[word].data = bitcast<vec4<u32>>(window);
        }
    }
    if i < control.counts_c.z {
        let root = control.table_offsets.y + DRIVE_WORDS * i;
        let base = root + DRIVE_SLOT_WORDS * (control.runtime_slots.x & 1u);
        var parameters = tables[base].data;
        var runtime = tables[base + 1u].data;
        var window = tables[base + 2u].data;
        if runtime.x == DRIVE_PULSE {
            window.x = bitcast<u32>(
                pulse_start_after(bitcast<vec4<f32>>(window), elapsed));
        } else {
            let signal = vec4<f32>(
                table_float(base, 0u), table_float(base, 1u),
                table_float(base, 2u), table_float(base, 3u));
            let phase = reduced_phase(signal.w + signal.z * elapsed);
            if runtime.x == DRIVE_INTEGRATED {
                runtime.y = bitcast<u32>(carried_rate_anchor(
                    table_float(base + 1u, 1u), signal, phase, elapsed));
            }
            parameters.w = bitcast<u32>(phase);
        }
        for (var slot = 0u; slot < 2u; slot += 1u) {
            let slot_base = root + DRIVE_SLOT_WORDS * slot;
            tables[slot_base].data = parameters;
            tables[slot_base + 1u].data = runtime;
            tables[slot_base + 2u].data = window;
        }
    }
    if temporal_enabled() {
        let header = tables[control.runtime_slots.z].data;
        let runtime_count = tables[control.runtime_slots.z + 1u].data.x;
        if i < runtime_count {
            let root = header.w + TEMPORAL_RUNTIME_WORDS_PER_MATERIAL * i;
            let accepted = root
                + TEMPORAL_RUNTIME_WORDS_PER_SLOT * (control.runtime_slots.y & 1u);
            var phase = tables[accepted].data;
            let frequency = tables[accepted + 2u].data;
            for (var lane = 0u; lane < 4u; lane += 1u) {
                phase[lane] = bitcast<u32>(reduced_phase(
                    bitcast<f32>(phase[lane])
                    + bitcast<f32>(frequency[lane]) * elapsed));
            }
            var switch_runtime = tables[accepted + 1u].data;
            switch_runtime.z = bitcast<u32>(
                bitcast<f32>(switch_runtime.z) - elapsed);
            tables[root].data = phase;
            tables[root + 1u].data = switch_runtime;
            tables[root + 2u].data = frequency;
            tables[root + 3u].data = phase;
            tables[root + 4u].data = switch_runtime;
            tables[root + 5u].data = frequency;
            // A gate's carrier counts from its own centre; only its start
            // moves with the origin.
            for (var lane = 0u; lane < 4u; lane += 1u) {
                let word = root + TEMPORAL_RUNTIME_GATE_WORD + lane;
                var window = bitcast<vec4<f32>>(tables[word].data);
                if window.z > 0.0 {
                    window.x = pulse_start_after(window, elapsed);
                    tables[word].data = bitcast<vec4<u32>>(window);
                }
            }
        }
    }
}

@compute @workgroup_size(1)
fn commit_clock_rebase() {
    if stopped() { return; }
    let origin = advance_origin(
        control.clock_origin.x, control.clock_origin.y, control.clock_f32.y);
    let low = control.clock_u32.x + 1u;
    if low == 0u { control.clock_u32.y += 1u; }
    control.clock_u32.x = low;
    control.clock_u32.z = 0u;
    control.clock_origin = vec4<f32>(origin, origin);
    control.clock_f32.y = 0.0;
    control.clock_f32.z = 0.0;
    if temporal_enabled() { control.runtime_slots.y = 0u; }
    publish_snapshot_metadata();
}

@compute @workgroup_size(128)
fn start_loss(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    if i < scratch_count() {
        scratch[i].values = vec4<f32>(0.0);
    }
    if i >= control.counts_a.w { return; }
    let node_count = control.counts_a.x;
    let sample_count = control.counts_a.y;
    if i < node_count {
        let old = accepted_q(i);
        var owned = old;
        var exchange = 0.0;
        // The fixed path holds a pin at both ends of its dissipation, as its
        // reference does. A driven generation's reference pins only in its
        // kicks, at their own stage instants and through the map in force
        // there, and decays the pinned flux with everything else; pinning here
        // at the authored mass would disagree with it at every pinned node.
        if nodes[i].boundary.z != 0u && !temporal_enabled() {
            owned = nodes[i].mass_loss.x
                * prescribed_value(i, control.clock_f32.y);
            exchange = 0.5 * (owned * owned - old * old) * nodes[i].mass_loss.y;
        }
        var next = owned - owned * node_loss_fraction(i, false);
        if node_is_active(i) { next = active_loss_map(i, owned, false); }
        let stage_time = control.clock_f32.y;
        let lost = stage_primary_energy(i, owned, stage_time)
            - stage_primary_energy(i, next, stage_time);
        // The stage decays a fixed pin's flux with every other node's; the
        // pin holds its signal through it, giving back what the stage took,
        // since the first kick's wall reads a pinned trace node's field from
        // its flux. The reference re-pins after its loss stage.
        var held = next;
        if nodes[i].boundary.z != 0u && !temporal_enabled() {
            held = owned;
            exchange += lost;
        }
        set_candidate_q(i, held);
        if use_force_cache() {
            set_candidate_force(i, accepted_force(i));
        }
        scratch[i].values.y = exchange;
        scratch[i].values.z = lost;
    } else if i < node_count + sample_count {
        let sample_index = i - node_count;
        let old = accepted_b(sample_index);
        let next = old - old * sample_loss_fraction(sample_index, false);
        set_candidate_b(sample_index, next);
        let stage_time = control.clock_f32.y;
        scratch[i].values.x = stage_complementary_energy(sample_index, old, stage_time)
            - stage_complementary_energy(sample_index, next, stage_time);
    } else {
        let auxiliary = i - auxiliary_offset();
        set_candidate_auxiliary(auxiliary, accepted_auxiliary(auxiliary));
    }
}

fn kick_node(node: u32, second: bool) {
    if stopped() || node >= control.counts_a.x { return; }
    if !second && !has_loss_stages() {
        scratch[node].values = vec4<f32>(0.0);
    }
    let duration = control.evolution.z;
    let source_time = control.clock_f32.y + select(0.0, control.clock_f32.x, second);
    // A driven stage pins and reads its mass at its own endpoint, which is
    // where the temporal-work quadrature has an integration point. The fixed
    // path pins the first kick half a step in, which is free to choose when
    // the mass is constant and is not free when it moves.
    let target_time = control.clock_f32.y
        + select(select(duration, 0.0, temporal_enabled()), control.clock_f32.x, second);
    let source = step_source(node, source_time);
    let held_force = kick_force(node, second);
    let net = source - held_force;
    // A trace node is the wall's under the half kicks; under the trapezoid
    // rule it takes the plain kick here and the wall's halves around it.
    let on_trace = nodes[node].boundary.x != NO_INDEX;
    if on_trace && !trapezoid_walls() {
        return;
    }
    var old = select(
        accepted_q(node), candidate_q(node), second || has_loss_stages());
    // Gate O: the short-wave split's first half, applied to the flux this
    // kick starts from; its stresses were left on that flux before the kick.
    if !second && short_wave_offset() != 0u && !on_trace {
        old = short_wave_applied(node, old, false);
    }
    if temporal_enabled() && node_is_nonlinear(node) {
        if trapezoid_walls() && (on_trace || nodes[node].damping_support.x != 0.0) {
            kick_trapezoid_nonlinear_node(
                node, second, old, net, source, held_force, target_time, on_trace);
            return;
        }
        kick_nonlinear_node(node, old, net, source, held_force, duration, target_time);
        if second { inject_at(node); }
        return;
    }
    // The wall's admittance, the prescribed pin and both energy lanes divide
    // by the nodal mass, and a driven medium's mass moves. The damping itself
    // stays as assembled: that is the frozen reference impedance, which is a
    // documented approximation rather than an oversight.
    var mass = nodes[node].mass_loss.x;
    var inverse_mass = nodes[node].mass_loss.y;
    if temporal_enabled() {
        mass = temporal_primary_mass(node, target_time);
        inverse_mass = 1.0 / mass;
    }
    if trapezoid_walls() {
        kick_trapezoid_node(
            node, second, old, net, source, held_force, mass, inverse_mass, target_time, on_trace);
        return;
    }
    let damping = nodes[node].damping_support.x;
    let ratio = 0.5 * duration * damping * inverse_mass;
    var next = ((1.0 - ratio) * old + duration * net) / (1.0 + ratio);
    if nodes[node].boundary.z != 0u {
        next = mass * prescribed_value(node, target_time);
    }
    var midpoint = 0.5 * (old + next) * inverse_mass;
    // A driven pin's field at its stage is its signal, so its work into the
    // bulk is the trapezoid of `g·F` the midpoint drift exchanges. The flux
    // jump's quotient would mix in the other endpoint's mass.
    if temporal_enabled() && nodes[node].boundary.z != 0u {
        midpoint = prescribed_value(node, target_time);
    }
    let source_work = duration * midpoint * source;
    let force_work = duration * midpoint * held_force;
    let boundary_loss = duration * damping * midpoint * midpoint;
    let energy_change = 0.5 * (next * next - old * old) * inverse_mass;
    scratch[node].values.x += source_work;
    scratch[node].values.w += boundary_loss;
    if nodes[node].boundary.z != 0u {
        scratch[node].values.y += energy_change - source_work + force_work + boundary_loss;
    }
    set_candidate_q(node, next);
    if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
    if second { inject_at(node); }
}

// A node's kick under the trapezoid wall step. Every node takes the bulk's
// plain kick. The first adds the walls' explicit half `dt/2 · G X` of the state
// the step starts from - the trace's rate as the wall's passes left it, a
// first-order wall's `−D u` here - and the second divides a first-order
// wall's node by `1 + dt/2 · D/M`, the implicit half; the trace's is the solve
// that follows. Each books its end's half of the walls' dissipation,
// `dt/2 · D u²`, the trace's second end in the solve's finalize, and a pin
// gives its node's share back: the reference's `trapezoid_wall_dissipation`.
fn kick_trapezoid_node(
    node: u32,
    second: bool,
    old: f32,
    net: f32,
    source: f32,
    held_force: f32,
    mass: f32,
    inverse_mass: f32,
    target_time: f32,
    on_trace: bool,
) {
    let duration = control.evolution.z;
    let h = control.clock_f32.x;
    let pinned = nodes[node].boundary.z != 0u;
    var damping = nodes[node].damping_support.x;
    var wall_rate = 0.0;
    if on_trace {
        let trace = nodes[node].boundary.x;
        damping = bitcast<f32>(boundary[control.table_offsets.z + trace].data.z);
        if !second {
            wall_rate = scratch[trace_solution_offset() + trace].values.x;
        }
    } else if !second {
        wall_rate = -damping * old * inverse_mass;
    }
    var kicked = old + duration * (net + wall_rate);
    if pinned {
        kicked = mass * prescribed_value(node, target_time);
    }
    var next = kicked;
    if second && !on_trace && !pinned {
        next = kicked / (1.0 + duration * damping * inverse_mass);
    }
    var midpoint = 0.5 * (old + kicked) * inverse_mass;
    // The source works over the whole kick, to the flux the node ends it
    // with: a first-order wall's implicit half moves it on after the plain
    // kick here, and a trace node's solve does in the finalize, which charges
    // its share there (the reference's `wall_moved_source_work`).
    var source_field = 0.5 * (old + next) * inverse_mass;
    // A driven pin's field at its stage is its signal, as the plain kick
    // books it: the flux jump's quotient mixes in the other end's mass
    // (GPU-9 of the 2026-10-20 review).
    if pinned && temporal_enabled() {
        midpoint = prescribed_value(node, target_time);
        source_field = midpoint;
    }
    let source_work = duration * source_field * source;
    let force_work = duration * midpoint * held_force;
    // The walls' dissipation at this kick's end of the step: the start's
    // field on the first, the end's on the second. A driven pin's is its
    // signal, as the walls read it: the flux it carries in was pinned at
    // the other stage and decayed by any loss stage since.
    var field = old * inverse_mass;
    if second {
        field = next * inverse_mass;
    }
    if pinned && temporal_enabled() {
        field = prescribed_value(node, target_time);
    }
    var dissipation = 0.0;
    if !second || !on_trace {
        dissipation = 0.5 * h * damping * field * field;
    }
    scratch[node].values.x += source_work;
    scratch[node].values.w += dissipation;
    if pinned {
        let energy_change = 0.5 * (kicked * kicked - old * old) * inverse_mass;
        var share = dissipation;
        if !second {
            share = -0.5 * h * field * wall_rate;
        }
        scratch[node].values.y += energy_change - source_work + force_work + share;
    }
    set_candidate_q(node, next);
    if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
    // The second kick's injection at a trace node comes after the solve.
    if second && !on_trace { inject_at(node); }
}

// `kick_trapezoid_node` at a node whose map follows its field: the walls'
// halves read the field `U(Q)`, not `Q/M`. The trace's start field is the one
// its field pass left in the trace word; a first-order wall's implicit half
// solves `Q′ + dt/2 · D U(Q′) = Q` by the safeguarded Newton of the
// discrete-gradient kick below, the reference's `implicit_damped_site`. The
// lanes charge the plain kick's work at the field of its mean flux, as that
// kick does.
fn kick_trapezoid_nonlinear_node(
    node: u32,
    second: bool,
    old: f32,
    net: f32,
    source: f32,
    held_force: f32,
    target_time: f32,
    on_trace: bool,
) {
    let duration = control.evolution.z;
    let h = control.clock_f32.x;
    let pinned = nodes[node].boundary.z != 0u;
    var damping = nodes[node].damping_support.x;
    var wall_rate = 0.0;
    var start_field = 0.0;
    if on_trace {
        let trace_word = boundary[control.table_offsets.z + nodes[node].boundary.x].data;
        damping = bitcast<f32>(trace_word.z);
        if !second {
            wall_rate = scratch[trace_solution_offset() + nodes[node].boundary.x].values.x;
            start_field = bitcast<f32>(trace_word.y);
        }
    } else if !second {
        // A pin's field is its signal, as the walls read it.
        if pinned {
            start_field = prescribed_value(node, target_time);
        } else {
            start_field = temporal_primary_field(node, old, target_time);
        }
        wall_rate = -damping * start_field;
    }
    var kicked = old + duration * (net + wall_rate);
    if pinned {
        kicked = temporal_primary_flux_of_field(
            node, prescribed_value(node, target_time), target_time);
    }
    var next = kicked;
    var end_field = 0.0;
    if second && !on_trace {
        if pinned {
            end_field = prescribed_value(node, target_time);
        } else {
            // `f(Q) = Q − kicked + τD·U(Q)` rises with slope at least one, so
            // a trial point `x` and `x − f(x)` bracket the root.
            let admittance = duration * damping;
            end_field = temporal_primary_field(node, next, target_time);
            let first = admittance * end_field;
            var low = min(next, next - first);
            var high = max(next, next - first);
            var converged = first == 0.0;
            for (var iteration = 0u; iteration < INVERSE_ITERATIONS && !converged; iteration += 1u) {
                let residual = next - kicked + admittance * end_field;
                if residual > 0.0 { high = min(high, next); } else { low = max(low, next); }
                let slope = 1.0 / primary_site(node, target_time, abs(end_field)).y;
                var candidate = next - residual / (1.0 + admittance * slope);
                if !(candidate >= low && candidate <= high) { candidate = 0.5 * (low + high); }
                let step = abs(candidate - next);
                next = candidate;
                end_field = temporal_primary_field(node, next, target_time);
                converged = step <= max(4.0 * 1.1920929e-7 * max(abs(next), abs(kicked)), F32_MIN_NORMAL);
            }
            if !converged { reject(STATUS_INVERSE_CONVERGENCE); }
        }
    }
    var work_field = 0.0;
    if pinned {
        work_field = prescribed_value(node, target_time);
    } else if source != 0.0 {
        // To the flux the node ends the kick with, as the linear kick: a
        // first-order wall's half has moved it here, a trace's solve charges
        // its share in the finalize.
        work_field = temporal_primary_field(node, 0.5 * (old + next), target_time);
    }
    let source_work = duration * work_field * source;
    let force_work = duration * work_field * held_force;
    var dissipation = 0.0;
    if !second {
        dissipation = 0.5 * h * damping * start_field * start_field;
    } else if !on_trace {
        dissipation = 0.5 * h * damping * end_field * end_field;
    }
    scratch[node].values.x += source_work;
    scratch[node].values.w += dissipation;
    if pinned {
        let energy_change = temporal_primary_energy(node, kicked, target_time)
            - temporal_primary_energy(node, old, target_time);
        var share = dissipation;
        if !second {
            share = -0.5 * h * start_field * wall_rate;
        }
        scratch[node].values.y += energy_change - source_work + force_work + share;
    }
    set_candidate_q(node, next);
    if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
    if second && !on_trace { inject_at(node); }
}

// The kick at a node whose map follows its field. It is explicit in the bulk
// and implicit in the discrete gradient on an absorbing wall; a pin is
// written through the forward map, `Q = P(g)`. The energy lanes charge source and force work at the field of
// the kick's mean flux, a second-order stand-in for the reference's exact
// discrete gradient: these lanes are diagnostics, and an f32 energy quotient
// would lose more to cancellation than the midpoint rule does.
fn kick_nonlinear_node(
    node: u32, old: f32, net: f32, source: f32, held_force: f32,
    duration: f32, target_time: f32,
) {
    let pinned = nodes[node].boundary.z != 0u;
    let damping = nodes[node].damping_support.x;
    var next = old + duration * net;
    var field: f32;
    if pinned {
        field = prescribed_value(node, target_time);
        next = temporal_primary_flux_of_field(node, field, target_time);
    } else if damping != 0.0 {
        // An absorbing wall makes the kick implicit in the discrete gradient:
        // `f(Q) = Q − old − τ·net + τd·ū(old, Q) = 0`. `f` rises with slope at
        // least one, so a trial point `x` and `x − f(x)` bracket the root.
        let admittance = duration * damping;
        let first = next - old - duration * net
            + admittance * trace_gradient(node, old, next, target_time).x;
        var low = min(next, next - first);
        var high = max(next, next - first);
        var converged = first == 0.0;
        for (var iteration = 0u; iteration < INVERSE_ITERATIONS && !converged; iteration += 1u) {
            let gradient = trace_gradient(node, old, next, target_time);
            let residual = next - old - duration * net + admittance * gradient.x;
            if residual > 0.0 { high = min(high, next); } else { low = max(low, next); }
            var candidate = next - residual / (1.0 + admittance * gradient.y);
            if !(candidate >= low && candidate <= high) { candidate = 0.5 * (low + high); }
            let step = abs(candidate - next);
            next = candidate;
            converged = step <= max(4.0 * 1.1920929e-7 * max(abs(next), abs(old)), F32_MIN_NORMAL);
        }
        if !converged { reject(STATUS_INVERSE_CONVERGENCE); }
        field = trace_gradient(node, old, next, target_time).x;
    } else if source != 0.0 {
        field = temporal_primary_field(node, 0.5 * (old + next), target_time);
    } else {
        // Nothing to charge: the field would only weight a zero source, so
        // the solve that finds it is skipped.
        field = 0.0;
    }
    let source_work = duration * field * source;
    let force_work = duration * field * held_force;
    scratch[node].values.x += source_work;
    scratch[node].values.w += duration * damping * field * field;
    if pinned {
        let energy_change = temporal_primary_energy(node, next, target_time)
            - temporal_primary_energy(node, old, target_time);
        scratch[node].values.y += energy_change - source_work + force_work
            + duration * damping * field * field;
    }
    set_candidate_q(node, next);
    if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
}

@compute @workgroup_size(128)
fn kick_first(@builtin(global_invocation_id) id: vec3<u32>) {
    kick_node(id.x, false);
}

@compute @workgroup_size(128)
fn kick_second(@builtin(global_invocation_id) id: vec3<u32>) {
    kick_node(id.x, true);
}

fn mode_word(mode: u32, word: u32) -> u32 {
    return control.table_offsets.w + mode * MODE_WORDS + word;
}

fn trace_coefficient(mode: u32, trace: u32) -> f32 {
    return packed_boundary_scalar(
        control.boundary_offsets.x,
        mode * control.counts_b.y + trace);
}

fn trace_coefficient_transposed(trace: u32, mode: u32) -> f32 {
    let scalar_count = control.counts_b.y + control.counts_b.z;
    let transposed_offset = control.boundary_offsets.y + (scalar_count + 3u) / 4u;
    return packed_boundary_scalar(
        transposed_offset,
        trace * control.counts_b.z + mode);
}

// `D + Gamma` for a trace row: the mass-free diagonal of the trace system. The
// stage divides it by its own nodal mass, which is what lets one preparation
// serve a moving one.
fn trace_diagonal(trace: u32) -> f32 {
    return packed_boundary_scalar(control.boundary_offsets.y, trace);
}

// `a_k - 1` for a mode: everything the trace system holds beyond its diagonal.
// Zero on modes with no pole block, and of order `(h decay)^2` on the rest,
// because the three-pole residues sum to zero.
fn modal_correction(mode: u32) -> f32 {
    return packed_boundary_scalar(
        control.boundary_offsets.y, control.counts_b.y + mode);
}

// The instant a boundary stage reads its nodal mass at, which is the one the
// local kick pins and divides by at the same stage.
fn boundary_instant(second: bool) -> f32 {
    return control.clock_f32.y
        + select(
            select(control.evolution.z, 0.0, temporal_enabled()),
            control.clock_f32.x,
            second);
}

fn trace_inverse_mass(trace_word: vec4<u32>, instant: f32) -> f32 {
    if temporal_enabled() {
        return temporal_inverse_primary_mass(trace_word.x, instant);
    }
    return bitcast<f32>(trace_word.y);
}

// A pinned trace node's flux at a boundary stage: its authored mass times its
// signal on the fixed path, and on a driven or nonlinear generation the flux
// the map in force at the stage gives the signal, as the local kick pins.
fn pinned_trace_flux(node: u32, instant: f32) -> f32 {
    let field = prescribed_value(node, instant);
    if temporal_enabled() {
        return temporal_primary_flux_of_field(node, field, instant);
    }
    return nodes[node].mass_loss.x * field;
}

// The flux a trace node enters a boundary stage with. A driven or nonlinear
// generation's pin enters at its pinned flux, so that its field through the
// kick is its signal at the stage: the reference's `TracePinField::Staged`.
// The flux it carries in was pinned against the other stage's map. Every
// other node, and the fixed path's pins, enter at the flux carried in.
fn trace_entry_flux(node: u32, second: bool) -> f32 {
    if temporal_enabled() && nodes[node].boundary.z != 0u {
        return pinned_trace_flux(node, boundary_instant(second));
    }
    return select(accepted_q(node), candidate_q(node), second || has_loss_stages());
}

fn reduce_boundary_scalar(local: u32, value: f32) -> f32 {
    reduced_values[local] = value;
    workgroupBarrier();
    var width = WORKGROUP_SIZE / 2u;
    loop {
        if width == 0u { break; }
        if local < width {
            reduced_values[local] += reduced_values[local + width];
        }
        workgroupBarrier();
        width /= 2u;
    }
    return reduced_values[0];
}

fn reduce_boundary_max(local: u32, value: f32) -> f32 {
    reduced_values[local] = value;
    workgroupBarrier();
    var width = WORKGROUP_SIZE / 2u;
    loop {
        if width == 0u { break; }
        if local < width {
            reduced_values[local] = max(reduced_values[local], reduced_values[local + width]);
        }
        workgroupBarrier();
        width /= 2u;
    }
    return reduced_values[0];
}

fn reduce_boundary_vector(local: u32, value: vec2<f32>) -> vec2<f32> {
    mode_values[local] = value;
    workgroupBarrier();
    var width = WORKGROUP_SIZE / 2u;
    loop {
        if width == 0u { break; }
        if local < width {
            mode_values[local] += mode_values[local + width];
        }
        workgroupBarrier();
        width /= 2u;
    }
    return mode_values[0];
}

fn boundary_prepare(mode: u32, local: u32, second: bool) {
    let participating = !stopped() && mode < control.counts_b.z;
    let trace_count = control.counts_b.y;
    var partial_modal = 0.0;
    if participating {
        let instant = boundary_instant(second);
        for (var trace = local; trace < trace_count; trace += WORKGROUP_SIZE) {
            let trace_word = boundary[control.table_offsets.z + trace].data;
            let node = trace_word.x;
            let current = trace_entry_flux(node, second);
            var old_field = current * trace_inverse_mass(trace_word, instant);
            if nonlinear_trace() {
                old_field = bitcast<f32>(trace_word.y);
            }
            partial_modal += trace_coefficient(mode, trace) * old_field;
        }
    }
    let modal = reduce_boundary_scalar(local, partial_modal);
    if !participating || local != 0u { return; }
    let mode_header = boundary[mode_word(mode, 0u)].data;
    if !second && !has_loss_stages() {
        scratch[mode_accounting_offset() + mode].values = vec4<f32>(0.0);
    }
    var memory = 0.0;
    var loss_memory = 0.0;
    var solved = vec3<f32>(0.0);
    var coupling = 0.0;
    if mode_header.z != 0u {
        let auxiliary = mode_header.y;
        let old_z = vec3<f32>(
            select(accepted_auxiliary(auxiliary), candidate_auxiliary(auxiliary), second || has_loss_stages()),
            select(accepted_auxiliary(auxiliary + 1u), candidate_auxiliary(auxiliary + 1u), second || has_loss_stages()),
            select(accepted_auxiliary(auxiliary + 2u), candidate_auxiliary(auxiliary + 2u), second || has_loss_stages()));
        let residue = vec3<f32>(
            boundary_float(mode_word(mode, 1u), 0u),
            boundary_float(mode_word(mode, 1u), 1u),
            boundary_float(mode_word(mode, 1u), 2u));
        // A nonlinear wall's Newton under the trapezoid rule carries its
        // offset `U_k − U′_k Q_k` through the generator, and the offset has
        // no pole currents: it enters by the input column alone.
        let newton = trapezoid_walls() && second && nonlinear_trace();
        memory = select(dot(residue, old_z), 0.0, newton);
        let loss_coefficient = vec3<f32>(
            boundary_float(mode_word(mode, 11u), 0u),
            boundary_float(mode_word(mode, 11u), 1u),
            boundary_float(mode_word(mode, 11u), 2u));
        // Read before the trapezoid rule's first kick writes the candidate
        // currents below, which a loss stage has this kick read from.
        loss_memory = dot(loss_coefficient, old_z);
        let input_gain = vec3<f32>(
            boundary_float(mode_word(mode, 2u), 0u),
            boundary_float(mode_word(mode, 2u), 1u),
            boundary_float(mode_word(mode, 2u), 2u));
        // The half kicks' Cayley holds `h/2` of the generator on its right.
        // Under the trapezoid rule the first kick's explicit half, `dt/2` of
        // it, is the whole update the pole currents take there, and the
        // second kick's right holds none: the implicit half solves from the
        // state the plain kick left.
        var explicit_part = control.evolution.w;
        var input_part = control.evolution.w;
        if trapezoid_walls() {
            explicit_part = select(control.evolution.z, 0.0, second);
            input_part = select(explicit_part, control.evolution.z, newton);
        }
        var right_z = old_z + input_part * input_gain * modal;
        for (var row = 0u; row < 3u; row += 1u) {
            let generator = vec3<f32>(
                boundary_float(mode_word(mode, 3u + row), 0u),
                boundary_float(mode_word(mode, 3u + row), 1u),
                boundary_float(mode_word(mode, 3u + row), 2u));
            right_z[row] += explicit_part * dot(generator, old_z);
        }
        if trapezoid_walls() && !second {
            set_candidate_auxiliary(auxiliary, right_z.x);
            set_candidate_auxiliary(auxiliary + 1u, right_z.y);
            set_candidate_auxiliary(auxiliary + 2u, right_z.z);
            if !finite_vec3(right_z) {
                reject(STATUS_NON_FINITE);
            }
        }
        for (var row = 0u; row < 3u; row += 1u) {
            let inverse = vec3<f32>(
                boundary_float(mode_word(mode, 6u + row), 0u),
                boundary_float(mode_word(mode, 6u + row), 1u),
                boundary_float(mode_word(mode, 6u + row), 2u));
            solved[row] = dot(inverse, right_z);
        }
        let aqz = vec3<f32>(
            boundary_float(mode_word(mode, 9u), 0u),
            boundary_float(mode_word(mode, 9u), 1u),
            boundary_float(mode_word(mode, 9u), 2u));
        coupling = dot(aqz, solved);
    }
    // The trapezoid rule's first end of the walls' dissipation, from the
    // state the step starts from; its second end is the finalize's.
    if trapezoid_walls() && !second {
        let at_start = modal + loss_memory;
        scratch[mode_accounting_offset() + mode].values.w +=
            0.5 * control.clock_f32.x * at_start * at_start;
    }
    scratch[mode_temporary_offset() + mode].values = vec4<f32>(solved, coupling);
    scratch[mode_modal_offset() + mode].values = vec4<f32>(modal, memory, 0.0, 0.0);
}

fn boundary_reduce(trace: u32, local: u32, second: bool) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = vec2<f32>(0.0);
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            let modal_memory = scratch[mode_modal_offset() + mode].values.xy;
            let coefficient = trace_coefficient_transposed(trace, mode);
            partial.x += coefficient * (modal_memory.x + modal_memory.y);
            partial.y += coefficient * scratch[mode_temporary_offset() + mode].values.w;
        }
    }
    let coupling = reduce_boundary_vector(local, partial);
    if !participating || local != 0u { return; }
    let trace_word_index = control.table_offsets.z + trace;
    let trace_word = boundary[trace_word_index].data;
    let node = trace_word.x;
    var inverse_mass = trace_inverse_mass(trace_word, boundary_instant(second));
    let damping = bitcast<f32>(trace_word.z);
    let old = trace_entry_flux(node, second);
    var old_field = inverse_mass * old;
    // On a nonlinear wall each Newton iteration is this same linear kick at
    // the per-node mass `1/(2g_k)` with the old field replaced by `2c_k`,
    // `c_k = ū_k − g_k Q_k`: the reference's `nonlinear_outgoing_kick_with`.
    // A linear node has `g = 1/2m` and `c = Q_old/2m`, the values it replaces.
    if nonlinear_trace() {
        inverse_mass = scratch[nonlinear_trace_offset() + trace].values.z;
        old_field = bitcast<f32>(trace_word.y);
    }
    let derivative = -damping * old_field - coupling.x;
    if trapezoid_walls() && !second {
        // The first kick's explicit half: this row's rate, which the plain
        // kick adds. Nothing is solved.
        scratch[trace_solution_offset() + trace].values.x = derivative;
        return;
    }
    let source_time = control.clock_f32.y
        + select(0.0, control.clock_f32.x, second);
    let source = step_source(node, source_time);
    let held_force = kick_force(node, second);
    // Under the trapezoid rule the second kick's plain kick already moved
    // the trace, and the implicit half solves from where it left it.
    var reduced = old;
    if !trapezoid_walls() {
        reduced = old + control.evolution.w * derivative
            + control.evolution.z * (source - held_force);
    } else if nonlinear_trace() {
        // Newton's offset through the generator, `dt/2 · (G (U_k − U′_k Q_k))_Q`.
        reduced = old + control.evolution.z * derivative;
    }
    if nodes[node].boundary.z != 0u {
        reduced = pinned_trace_flux(node, boundary_instant(second));
    } else {
        reduced -= coupling.y;
    }
    boundary[trace_word_index].data.w = bitcast<u32>(reduced);
    // Seed the trace solve while this row's mass is already in hand. A
    // prescribed row owns its own value from the start, which is what replacing
    // its row of the matrix by an identity row meant.
    let held = nodes[node].boundary.z != 0u;
    let scale = select(
        1.0 / (1.0 + wall_solve_half() * trace_diagonal(trace) * inverse_mass),
        1.0,
        held);
    scratch[trace_solution_offset() + trace].values =
        vec4<f32>(select(0.0, reduced, held), inverse_mass, scale, f32(held));
}

// The reduced trace system is `I + (h/2) K M^-1` with
// `K = diag(D + Gamma) + sum_k (a_k - 1) t_k t_k^T`, and none of `K` depends on
// the nodal mass: eliminating the pole blocks only rescales a mode by a number
// built from its decay and the step. So one preparation serves every stage and
// the mass arrives at the solve, which is what lets a driven medium sit behind
// this wall at all.
//
// Solving it is a diagonal-preconditioned sweep rather than a factorization,
// because the three-pole DtN residues `6/7, -8/7, 2/7` sum to zero: that makes
// `a_k - 1` of order `(h decay_k)^2`, so the correction is a small perturbation
// of the diagonal and the sweep contracts by `max_k |a_k - 1|` per pass
// whatever the mass is. The host encoded one pair of dispatches per pass, from
// a count it derived from that bound.
//
// A pass is two reductions with a barrier between them, and the only barrier
// that spans the whole trace is the one between dispatches - so each half is
// its own kernel, and each stays as wide as the boundary is. The two halves
// read and write different arrays, so neither needs a second lane.
fn boundary_sweep_modal(mode: u32, local: u32) {
    let participating = !stopped() && mode < control.counts_b.z;
    var partial = 0.0;
    if participating {
        for (var trace = local; trace < control.counts_b.y; trace += WORKGROUP_SIZE) {
            let slot = scratch[trace_solution_offset() + trace].values;
            partial += trace_coefficient(mode, trace) * slot.x * slot.y;
        }
    }
    let modal = reduce_boundary_scalar(local, partial);
    if participating && local == 0u {
        scratch[mode_modal_offset() + mode].values.z =
            wall_solve_half() * modal_correction(mode) * modal;
    }
}

fn boundary_sweep_trace(trace: u32, local: u32) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = 0.0;
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            partial += trace_coefficient_transposed(trace, mode)
                * scratch[mode_modal_offset() + mode].values.z;
        }
    }
    let coupled = reduce_boundary_scalar(local, partial);
    if participating && local == 0u {
        let slot = scratch[trace_solution_offset() + trace].values;
        let reduced = bitcast<f32>(boundary[control.table_offsets.z + trace].data.w);
        scratch[trace_solution_offset() + trace].values.x =
            select((reduced - coupled) * slot.z, reduced, slot.w != 0.0);
    }
}

// A fixed generation's trace inverse, packed straight after the transposed
// trace matrix. Only a generation whose mass cannot move carries one, and only
// when no trace row is prescribed, so the seeded right-hand side is the whole
// of what it acts on.
fn direct_trace_offset() -> u32 {
    let scalar_count = control.counts_b.y + control.counts_b.z;
    let transposed_offset = control.boundary_offsets.y + (scalar_count + 3u) / 4u;
    return transposed_offset + (control.counts_b.y * control.counts_b.z + 3u) / 4u;
}

// One row of `(I + (h/2) K M^-1)^-1` against the reduced right-hand side that
// `boundary_reduce` left in each trace word: the sweeps' answer in one pass.
fn boundary_direct_trace(trace: u32, local: u32) {
    let trace_count = control.counts_b.y;
    let participating = !stopped() && trace < trace_count;
    var partial = 0.0;
    if participating {
        let row = trace * trace_count;
        for (var column = local; column < trace_count; column += WORKGROUP_SIZE) {
            let reduced = bitcast<f32>(boundary[control.table_offsets.z + column].data.w);
            partial += packed_boundary_scalar(direct_trace_offset(), row + column) * reduced;
        }
    }
    let solved = reduce_boundary_scalar(local, partial);
    if participating && local == 0u {
        scratch[trace_solution_offset() + trace].values.x = solved;
    }
}

fn boundary_finalize(i: u32, local: u32, second: bool) {
    let trace_count = control.counts_b.y;
    let mode_count = control.counts_b.z;
    let participating = !stopped() && i < max(trace_count, mode_count);
    let duration = control.evolution.z;
    var partial_modal = 0.0;
    if participating && i < mode_count {
        for (var trace = local; trace < trace_count; trace += WORKGROUP_SIZE) {
            let slot = scratch[trace_solution_offset() + trace].values;
            partial_modal += trace_coefficient(i, trace) * slot.x * slot.y;
        }
    }
    let new_modal = reduce_boundary_scalar(local, partial_modal);
    // The largest trace flux, which is the scale a Newton step is judged
    // against: a node near zero has no scale of its own, and the sweep's f32
    // floor is set by the whole trace, not by that node.
    var trace_scale = 0.0;
    if local == 0u {
        uniform_flag = u32(nonlinear_trace());
    }
    if workgroupUniformLoad(&uniform_flag) != 0u {
        var partial_scale = 0.0;
        for (var trace = local; trace < trace_count; trace += WORKGROUP_SIZE) {
            partial_scale = max(
                partial_scale, abs(scratch[trace_solution_offset() + trace].values.x));
        }
        trace_scale = reduce_boundary_max(local, partial_scale);
    }
    if !participating || local != 0u { return; }
    if i < trace_count && trapezoid_walls() {
        // The plain kick charged the work; the solve's end books the walls'
        // dissipation there, a pin's share returned by the pins pass.
        let trace_word = boundary[control.table_offsets.z + i].data;
        let node = trace_word.x;
        let inverse_mass = scratch[trace_solution_offset() + i].values.y;
        let damping = bitcast<f32>(trace_word.z);
        let next = scratch[trace_solution_offset() + i].values.x;
        var field = next * inverse_mass;
        if nonlinear_trace() {
            // As under the half kicks, the last Newton step must have settled.
            let iterate = scratch[nonlinear_trace_offset() + i].values.x;
            if abs(next - iterate) > 1.0e-5 * max(trace_scale, 1.0e-30) {
                reject(STATUS_INVERSE_CONVERGENCE);
            }
            field = temporal_primary_field(node, next, boundary_instant(true));
        }
        if second {
            // The plain kick charged the source at the field it left the node
            // with, which the candidate holds until the solve's end is written
            // below; the solve moved it on, and the source works to the end:
            // half the kick's source times the field the solve moved it by. A
            // pin holds its row, and its work is the pins pass's.
            let source = step_source(node, control.clock_f32.y + control.clock_f32.x);
            if source != 0.0 && nodes[node].boundary.z == 0u {
                let entry = trace_entry_flux(node, true);
                var entry_field = entry * inverse_mass;
                if nonlinear_trace() {
                    entry_field = temporal_primary_field(node, entry, boundary_instant(true));
                }
                scratch[node].values.x += 0.5 * duration * source * (field - entry_field);
            }
        }
        set_candidate_q(node, next);
        scratch[node].values.w += 0.5 * control.clock_f32.x * damping * field * field;
        if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
        if second { inject_at(node); }
    } else if i < trace_count {
        let trace = i;
        let trace_word = boundary[control.table_offsets.z + trace].data;
        let node = trace_word.x;
        let inverse_mass = scratch[trace_solution_offset() + trace].values.y;
        let damping = bitcast<f32>(trace_word.z);
        let old = select(
            accepted_q(node), candidate_q(node), second || has_loss_stages());
        let entry = trace_entry_flux(node, second);
        let next = scratch[trace_solution_offset() + trace].values.x;
        let source_time = control.clock_f32.y
            + select(0.0, control.clock_f32.x, second);
        let source = step_source(node, source_time);
        let held_force = kick_force(node, second);
        var midpoint = 0.5 * (entry + next) * inverse_mass;
        if nonlinear_trace() {
            // The last Newton step must have settled: a solve still moving
            // at its cap is a detected failure, not an accepted state.
            let iterate = scratch[nonlinear_trace_offset() + trace].values.x;
            if abs(next - iterate) > 1.0e-5 * max(trace_scale, 1.0e-30) {
                reject(STATUS_INVERSE_CONVERGENCE);
            }
            midpoint = trace_gradient(node, entry, next, boundary_instant(second)).x;
        }
        let source_work = duration * midpoint * source;
        let force_work = duration * midpoint * held_force;
        let boundary_loss = duration * damping * midpoint * midpoint;
        set_candidate_q(node, next);
        scratch[node].values.x += source_work;
        scratch[node].values.w += boundary_loss;
        // With a pin on the trace, what the pins put in is the whole kick's
        // balance: every trace node's own, here, and every mode's, which the
        // reduction adds. Each node's change is measured from the flux it
        // stored, through its map, where Newton's iteration mass is not one.
        if has_prescribed_trace() {
            var energy_change = 0.5 * (next * next - old * old) * inverse_mass;
            if nonlinear_trace() {
                let instant = boundary_instant(second);
                energy_change = temporal_primary_energy(node, next, instant)
                    - temporal_primary_energy(node, old, instant);
            }
            scratch[node].values.y += energy_change - source_work + force_work + boundary_loss;
        }
        if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
        if second { inject_at(node); }
    }

    if i < mode_count {
        let mode = i;
        let mode_header = boundary[mode_word(mode, 0u)].data;
        var auxiliary_change = 0.0;
        var midpoint_memory = 0.0;
        if mode_header.z != 0u {
            let auxiliary = mode_header.y;
            let old_z = vec3<f32>(
                select(accepted_auxiliary(auxiliary), candidate_auxiliary(auxiliary), second || has_loss_stages()),
                select(accepted_auxiliary(auxiliary + 1u), candidate_auxiliary(auxiliary + 1u), second || has_loss_stages()),
                select(accepted_auxiliary(auxiliary + 2u), candidate_auxiliary(auxiliary + 2u), second || has_loss_stages()));
            var new_z = scratch[mode_temporary_offset() + mode].values.xyz;
            let solved_column = vec3<f32>(
                boundary_float(mode_word(mode, 10u), 0u),
                boundary_float(mode_word(mode, 10u), 1u),
                boundary_float(mode_word(mode, 10u), 2u));
            new_z = vec3<f32>(
                fma(-solved_column.x, new_modal, new_z.x),
                fma(-solved_column.y, new_modal, new_z.y),
                fma(-solved_column.z, new_modal, new_z.z));
            set_candidate_auxiliary(auxiliary, new_z.x);
            set_candidate_auxiliary(auxiliary + 1u, new_z.y);
            set_candidate_auxiliary(auxiliary + 2u, new_z.z);
            auxiliary_change = 0.5 * (dot(new_z, new_z) - dot(old_z, old_z));
            let loss_coefficient = vec3<f32>(
                boundary_float(mode_word(mode, 11u), 0u),
                boundary_float(mode_word(mode, 11u), 1u),
                boundary_float(mode_word(mode, 11u), 2u));
            midpoint_memory = dot(loss_coefficient, 0.5 * (old_z + new_z));
            if !finite_vec3(new_z) {
                reject(STATUS_NON_FINITE);
            }
            if second {
                inject_at(auxiliary_offset() + auxiliary);
                inject_at(auxiliary_offset() + auxiliary + 1u);
                inject_at(auxiliary_offset() + auxiliary + 2u);
            }
        }
        if trapezoid_walls() {
            // The trapezoid rule's second end of the walls' dissipation, at
            // the state the step ends with, and that state's `w + memory`,
            // which the pins pass reads.
            // A nonlinear wall's field is the linearization's, its offset's
            // share as the last prepare reduced it.
            var field_modal = new_modal;
            if nonlinear_trace() {
                field_modal += scratch[mode_modal_offset() + mode].values.x;
            }
            var at_end = field_modal;
            var generator_memory = 0.0;
            if mode_header.z != 0u {
                let auxiliary = mode_header.y;
                let new_z = vec3<f32>(
                    candidate_auxiliary(auxiliary),
                    candidate_auxiliary(auxiliary + 1u),
                    candidate_auxiliary(auxiliary + 2u));
                let loss_coefficient = vec3<f32>(
                    boundary_float(mode_word(mode, 11u), 0u),
                    boundary_float(mode_word(mode, 11u), 1u),
                    boundary_float(mode_word(mode, 11u), 2u));
                let residue = vec3<f32>(
                    boundary_float(mode_word(mode, 1u), 0u),
                    boundary_float(mode_word(mode, 1u), 1u),
                    boundary_float(mode_word(mode, 1u), 2u));
                at_end += dot(loss_coefficient, new_z);
                generator_memory = dot(residue, new_z);
            }
            scratch[mode_accounting_offset() + mode].values.w +=
                0.5 * control.clock_f32.x * at_end * at_end;
            scratch[mode_modal_offset() + mode].values.x = field_modal + generator_memory;
            return;
        }
        let old_modal = scratch[mode_modal_offset() + mode].values.x;
        let midpoint_field = 0.5 * (old_modal + new_modal);
        let outgoing_loss = duration
            * (midpoint_field + midpoint_memory) * (midpoint_field + midpoint_memory);
        scratch[mode_accounting_offset() + mode].values.x += auxiliary_change;
        scratch[mode_accounting_offset() + mode].values.w += outgoing_loss;
    }
}

// One Newton linearization of a nonlinear wall's trace: from the iterate
// `Q_k` (the old flux on the first pass, the last solve's after), the
// discrete gradient `ū_k`, its slope `g_k`, the old field `2c_k` the prepare
// and reduce passes read in place of `Q_old/m`, and the step just taken,
// which the finalize checks.
fn boundary_linearize(trace: u32, second: bool, first_iteration: bool) {
    if stopped() || trace >= control.counts_b.y { return; }
    let word_index = control.table_offsets.z + trace;
    let node = boundary[word_index].data.x;
    let old = trace_entry_flux(node, second);
    let region = nonlinear_trace_offset() + trace;
    var iterate = old;
    var step = 0.0;
    if !first_iteration {
        iterate = scratch[trace_solution_offset() + trace].values.x;
        step = abs(iterate - scratch[region].values.x);
    }
    // The trapezoid rule's implicit half reads the field the step ends with:
    // Newton on `U ≈ U_k + U′_k (Q − Q_k)`, the solve at the per-node mass
    // `1/U′_k` with the offset `U_k − U′_k Q_k` in place of the old field,
    // the reference's `trapezoid_trace_implicit_half`. A linear node's offset
    // is zero.
    if trapezoid_walls() {
        let instant = boundary_instant(true);
        let field = temporal_primary_field(node, iterate, instant);
        var slope = temporal_inverse_primary_mass(node, instant);
        if node_is_nonlinear(node) {
            slope = 1.0 / primary_site(node, instant, abs(field)).y;
        }
        boundary[word_index].data.y = bitcast<u32>(field - slope * iterate);
        scratch[region].values = vec4<f32>(iterate, field, slope, step);
        return;
    }
    let gradient = trace_gradient(node, old, iterate, boundary_instant(second));
    boundary[word_index].data.y = bitcast<u32>(2.0 * (gradient.x - gradient.y * iterate));
    scratch[region].values = vec4<f32>(iterate, gradient.x, 2.0 * gradient.y, step);
}

// The trapezoid wall step's field at a trace node, left in the trace word
// where the prepare and reduce passes read a nonlinear wall's field: before
// the first kick `U` of the state the step starts from, at its start; before
// the kick form's second rate `U` of the state the drift left, at the step's
// end; a pin's signal at either, as the reference's `wall_field_at` has it.
fn boundary_wall_field(trace: u32, second: bool) {
    if stopped() || trace >= control.counts_b.y { return; }
    let word_index = control.table_offsets.z + trace;
    let node = boundary[word_index].data.x;
    let flux = trace_entry_flux(node, second);
    let field = temporal_primary_field(node, flux, boundary_instant(second));
    boundary[word_index].data.y = bitcast<u32>(field);
}

@compute @workgroup_size(128)
fn boundary_wall_field_first(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_wall_field(id.x, false);
}

@compute @workgroup_size(128)
fn boundary_wall_field_second(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_wall_field(id.x, true);
}

@compute @workgroup_size(128)
fn boundary_linearize_begin_first(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_linearize(id.x, false, true);
}

@compute @workgroup_size(128)
fn boundary_linearize_first(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_linearize(id.x, false, false);
}

@compute @workgroup_size(128)
fn boundary_linearize_begin_second(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_linearize(id.x, true, true);
}

@compute @workgroup_size(128)
fn boundary_linearize_second(@builtin(global_invocation_id) id: vec3<u32>) {
    boundary_linearize(id.x, true, false);
}

@compute @workgroup_size(128)
fn boundary_prepare_first(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_prepare(group.x, local.x, false);
}

@compute @workgroup_size(128)
fn boundary_reduce_first(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_reduce(group.x, local.x, false);
}

@compute @workgroup_size(128)
fn boundary_sweep_modal_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_sweep_modal(group.x, local.x);
}

@compute @workgroup_size(128)
fn boundary_sweep_trace_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_sweep_trace(group.x, local.x);
}

@compute @workgroup_size(128)
fn boundary_direct_trace_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_direct_trace(group.x, local.x);
}

@compute @workgroup_size(128)
fn boundary_finalize_first(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_finalize(group.x, local.x, false);
}

@compute @workgroup_size(128)
fn boundary_prepare_second(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_prepare(group.x, local.x, true);
}

@compute @workgroup_size(128)
fn boundary_reduce_second(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_reduce(group.x, local.x, true);
}

@compute @workgroup_size(128)
fn boundary_finalize_second(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_finalize(group.x, local.x, true);
}

// The trapezoid wall step's share of the drift form's `ũ` along the trace,
// `h²/12 · A (G Ẋ)_Q` with `Ẋ = G X + E (s − F_mid)` at the state the first
// kick left and `F_mid` that kick's force advanced half a step by the
// drift's own `L u`: two applications of the wall's generator, each a
// reduction over the trace into the modes and one back over the modes. The
// reference's `wall_acceleration`.
fn wall_drift_instant() -> f32 { return control.clock_f32.y + 0.5 * control.clock_f32.x; }

// `A = dU/dQ` at a trace node's drift field on a driven generation: the
// inverse mass in force, or a field law's slope there.
fn wall_drift_slope(node: u32, field: f32, inverse_mass: f32) -> f32 {
    if node_is_nonlinear(node) {
        return 1.0 / primary_site(node, wall_drift_instant(), abs(field)).y;
    }
    return inverse_mass;
}

// First pass, a mode: the state's `w + memory` and its pole currents' rate.
fn wall_rate_modes(mode: u32, local: u32) {
    let participating = !stopped() && mode < control.counts_b.z;
    var partial = 0.0;
    if participating {
        for (var trace = local; trace < control.counts_b.y; trace += WORKGROUP_SIZE) {
            let trace_word = boundary[control.table_offsets.z + trace].data;
            // A driven generation's trace reads the drift's own field, a
            // pin's signal at its instant among it.
            if temporal_enabled() {
                partial += trace_coefficient(mode, trace)
                    * temporal_drift_field(trace_word.x, wall_drift_instant());
            } else {
                partial += trace_coefficient(mode, trace) * candidate_q(trace_word.x)
                    * trace_inverse_mass(trace_word, wall_drift_instant());
            }
        }
    }
    let modal = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let mode_header = boundary[mode_word(mode, 0u)].data;
    var rate_z = vec3<f32>(0.0);
    var memory = 0.0;
    if mode_header.z != 0u {
        let auxiliary = mode_header.y;
        let z = vec3<f32>(
            candidate_auxiliary(auxiliary),
            candidate_auxiliary(auxiliary + 1u),
            candidate_auxiliary(auxiliary + 2u));
        let residue = vec3<f32>(
            boundary_float(mode_word(mode, 1u), 0u),
            boundary_float(mode_word(mode, 1u), 1u),
            boundary_float(mode_word(mode, 1u), 2u));
        memory = dot(residue, z);
        let input_gain = vec3<f32>(
            boundary_float(mode_word(mode, 2u), 0u),
            boundary_float(mode_word(mode, 2u), 1u),
            boundary_float(mode_word(mode, 2u), 2u));
        rate_z = input_gain * modal;
        for (var row = 0u; row < 3u; row += 1u) {
            let generator = vec3<f32>(
                boundary_float(mode_word(mode, 3u + row), 0u),
                boundary_float(mode_word(mode, 3u + row), 1u),
                boundary_float(mode_word(mode, 3u + row), 2u));
            rate_z[row] += dot(generator, z);
        }
    }
    scratch[mode_temporary_offset() + mode].values = vec4<f32>(rate_z, modal + memory);
}

// Second pass, a trace row: `u̇ = A ((G X)_Q + s − F_mid)`; a pin's is its
// signal's.
fn wall_rate_trace(trace: u32, local: u32) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = 0.0;
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            partial += trace_coefficient_transposed(trace, mode)
                * scratch[mode_temporary_offset() + mode].values.w;
        }
    }
    let coupling = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let trace_word = boundary[control.table_offsets.z + trace].data;
    let node = trace_word.x;
    let h = control.clock_f32.x;
    let middle = wall_drift_instant();
    var rate: f32;
    if nodes[node].boundary.z != 0u {
        rate = (prescribed_value(node, middle + 0.5 * h) - prescribed_value(node, middle - 0.5 * h))
            / h;
    } else {
        var inverse_mass = trace_inverse_mass(trace_word, middle);
        let damping = bitcast<f32>(trace_word.z);
        var held = -damping * candidate_q(node) * inverse_mass - coupling;
        if temporal_enabled() {
            let field = temporal_drift_field(node, middle);
            inverse_mass = wall_drift_slope(node, field, inverse_mass);
            held = -damping * field - coupling;
        }
        let force_middle = kick_force(node, false)
            + 0.5 * h * scratch[fourth_order_node_offset() + node].values.w;
        rate = inverse_mass * (held + source_rate(node, middle) - force_middle);
    }
    scratch[trace_solution_offset() + trace].values.z = rate;
    if !finite_scalar(rate) { reject(STATUS_NON_FINITE); }
}

// Third pass, a mode: the rate's `w + memory`, from `u̇` along the trace and
// the pole currents' rate the first pass left.
fn wall_acceleration_modes(mode: u32, local: u32) {
    let participating = !stopped() && mode < control.counts_b.z;
    var partial = 0.0;
    if participating {
        for (var trace = local; trace < control.counts_b.y; trace += WORKGROUP_SIZE) {
            partial += trace_coefficient(mode, trace)
                * scratch[trace_solution_offset() + trace].values.z;
        }
    }
    let modal = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let mode_header = boundary[mode_word(mode, 0u)].data;
    var memory = 0.0;
    if mode_header.z != 0u {
        let residue = vec3<f32>(
            boundary_float(mode_word(mode, 1u), 0u),
            boundary_float(mode_word(mode, 1u), 1u),
            boundary_float(mode_word(mode, 1u), 2u));
        memory = dot(residue, scratch[mode_temporary_offset() + mode].values.xyz);
    }
    scratch[mode_modal_offset() + mode].values.x = modal + memory;
}

// Fourth pass, a trace row: `(G Ẋ)_Q`, and its share of `ũ` at a free row; a
// pin keeps its expanded signal.
fn wall_acceleration_trace(trace: u32, local: u32) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = 0.0;
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            partial += trace_coefficient_transposed(trace, mode)
                * scratch[mode_modal_offset() + mode].values.x;
        }
    }
    let coupling = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let trace_word = boundary[control.table_offsets.z + trace].data;
    let node = trace_word.x;
    if nodes[node].boundary.z != 0u { return; }
    let h = control.clock_f32.x;
    var inverse_mass = trace_inverse_mass(trace_word, wall_drift_instant());
    if temporal_enabled() {
        inverse_mass = wall_drift_slope(
            node, temporal_drift_field(node, wall_drift_instant()), inverse_mass);
    }
    let damping = bitcast<f32>(trace_word.z);
    let acceleration = -damping * scratch[trace_solution_offset() + trace].values.z - coupling;
    let share = h * h / 12.0 * inverse_mass * acceleration;
    scratch[fourth_order_node_offset() + node].values.x += share;
    if !finite_scalar(share) { reject(STATUS_NON_FINITE); }
}

// The trapezoid rule's second end at a pinned trace row, after the solve:
// the pin gives back its share of the walls' dissipation,
// `−dt/2 · u (G X)_Q`, at the state the step ends with, whose `w + memory`
// the finalize left a mode.
fn boundary_trapezoid_pin(trace: u32, local: u32) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = 0.0;
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            partial += trace_coefficient_transposed(trace, mode)
                * scratch[mode_modal_offset() + mode].values.x;
        }
    }
    let coupling = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let trace_word = boundary[control.table_offsets.z + trace].data;
    let node = trace_word.x;
    if nodes[node].boundary.z == 0u { return; }
    var field = candidate_q(node) * trace_inverse_mass(trace_word, boundary_instant(true));
    if temporal_enabled() {
        field = prescribed_value(node, boundary_instant(true));
    }
    let rate = -bitcast<f32>(trace_word.z) * field - coupling;
    scratch[node].values.y -= 0.5 * control.clock_f32.x * field * rate;
}

// The kick form's wall rate before the second kick, `(G X)_Q` of the state
// the drift left at the step's end, from the fields the field pass left in
// the trace words: a mode's `w + memory`, then a trace row's rate, which that
// kick's rate pass adds to `u̇`. The reference's `wall_rate_at`.
fn kick_wall_rate_modes(mode: u32, local: u32) {
    let participating = !stopped() && mode < control.counts_b.z;
    var partial = 0.0;
    if participating {
        for (var trace = local; trace < control.counts_b.y; trace += WORKGROUP_SIZE) {
            partial += trace_coefficient(mode, trace)
                * bitcast<f32>(boundary[control.table_offsets.z + trace].data.y);
        }
    }
    let modal = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let mode_header = boundary[mode_word(mode, 0u)].data;
    var memory = 0.0;
    if mode_header.z != 0u {
        let auxiliary = mode_header.y;
        let z = vec3<f32>(
            candidate_auxiliary(auxiliary),
            candidate_auxiliary(auxiliary + 1u),
            candidate_auxiliary(auxiliary + 2u));
        let residue = vec3<f32>(
            boundary_float(mode_word(mode, 1u), 0u),
            boundary_float(mode_word(mode, 1u), 1u),
            boundary_float(mode_word(mode, 1u), 2u));
        memory = dot(residue, z);
    }
    scratch[mode_modal_offset() + mode].values.x = modal + memory;
}

fn kick_wall_rate_trace(trace: u32, local: u32) {
    let participating = !stopped() && trace < control.counts_b.y;
    var partial = 0.0;
    if participating {
        for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
            partial += trace_coefficient_transposed(trace, mode)
                * scratch[mode_modal_offset() + mode].values.x;
        }
    }
    let coupling = reduce_boundary_scalar(local, partial);
    if !participating || local != 0u { return; }
    let trace_word = boundary[control.table_offsets.z + trace].data;
    let rate = -bitcast<f32>(trace_word.z) * bitcast<f32>(trace_word.y) - coupling;
    scratch[trace_solution_offset() + trace].values.x = rate;
    if !finite_scalar(rate) { reject(STATUS_NON_FINITE); }
}

@compute @workgroup_size(128)
fn kick_wall_rate_modes_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    kick_wall_rate_modes(group.x, local.x);
}

@compute @workgroup_size(128)
fn kick_wall_rate_trace_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    kick_wall_rate_trace(group.x, local.x);
}

@compute @workgroup_size(128)
fn wall_rate_modes_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    wall_rate_modes(group.x, local.x);
}

@compute @workgroup_size(128)
fn wall_rate_trace_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    wall_rate_trace(group.x, local.x);
}

@compute @workgroup_size(128)
fn wall_acceleration_modes_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    wall_acceleration_modes(group.x, local.x);
}

@compute @workgroup_size(128)
fn wall_acceleration_trace_pass(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    wall_acceleration_trace(group.x, local.x);
}

@compute @workgroup_size(128)
fn boundary_trapezoid_pins(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    boundary_trapezoid_pin(group.x, local.x);
}

// The primary field a driven drift reads at its midpoint. A prescribed node's
// flux is pinned at the step endpoints, where the kicks and the work quadrature
// stage, so its field is read from its signal at the drift's own instant;
// dividing the endpoint flux by the midpoint mass would be first order.
fn temporal_drift_field(node: u32, middle_time: f32) -> f32 {
    if nodes[node].boundary.z != 0u {
        return prescribed_value(node, middle_time);
    }
    if field_laws() {
        return scratch[node_field_offset() + node].values.x;
    }
    return candidate_q(node) * temporal_inverse_primary_mass(node, middle_time);
}

// The field the leapfrog's drift reads at its midpoint, on either path.
fn plain_drift_field(node: u32, middle_time: f32) -> f32 {
    if temporal_enabled() { return temporal_drift_field(node, middle_time); }
    return candidate_q(node) * nodes[node].mass_loss.y;
}

// The field the drift, and everything that drifts beside `b`, reads: the
// leapfrog's, the drift form's `ũ`, or under the kick form the leapfrog's
// with a pin expanded by the predictor's offset.
fn drift_field(node: u32, middle_time: f32) -> f32 {
    if fourth_order() {
        if !fourth_order_kick_form() {
            return scratch[fourth_order_node_offset() + node].values.x;
        }
        if nodes[node].boundary.z != 0u {
            return expanded_signal(node, middle_time, 8.0);
        }
    }
    return plain_drift_field(node, middle_time);
}

// `K x` of the drift field through the assembled stiffness row, for the force
// cache's drift.
fn stiffness_of_drift_field(node: u32, middle_time: f32) -> f32 {
    let range = nodes[node].stiffness.xy;
    let row_field = drift_field(node, middle_time);
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        let column = tables[entry].data.x;
        result += table_float(entry, 2u) * (drift_field(column, middle_time) - row_field);
    }
    return result;
}

// Steps between the drift's rebuilds of the force cache from the flux.
const FORCE_CACHE_REBUILD_CADENCE: u32 = 16u;

// Whether this step's drift sets the force cache from the flux rather than
// advancing it. Advanced alone, `F += h K u` beside `b += h ηC u`, the two
// integrations round apart in f32 with nothing pulling the cache back to
// `Cᵀ b`; the sum of `Q` integrates the walk, which in a reflecting box grew
// a uniform offset of 0.4% of the field over a million steps (C9, 2026-11-14).
fn rebuilds_force_cache() -> bool {
    return control.clock_u32.z % FORCE_CACHE_REBUILD_CADENCE == 0u;
}

// `Cᵀ b` at a node from the step's accepted flux, each lane read alone: the
// drift's samples write the candidate lanes of the same words in the same
// dispatch, and `accepted_b`'s select loads all four.
fn force_of_accepted_flux(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    let slot = accepted_slot();
    var result = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y != FORCE_KIND_GAP {
            let word = complementary_offset() + tables[entry].data.x;
            var flux: vec2<f32>;
            if slot == 0u {
                flux = vec2<f32>(state[word].values.x, state[word].values.y);
            } else {
                flux = vec2<f32>(state[word].values.z, state[word].values.w);
            }
            result += dot(vec2<f32>(table_float(entry, 2u), table_float(entry, 3u)), flux);
        }
    }
    return result;
}

// A fixed generation with a force cache takes the drift form's `K u` from its
// assembled row and the field from its flux, so the two passes that build
// them on the samples are skipped there.
fn fourth_order_rows() -> bool { return use_force_cache() && !temporal_enabled(); }

// The drift form's midpoint field `u`, cached once a node: a driven medium's
// mass, or a field law's inverse, is evaluated here and not at each of the
// node's samples.
fn fourth_order_field(node: u32) -> f32 {
    return scratch[fourth_order_node_offset() + node].values.z;
}

// The drift form, first pass: each node's leapfrog midpoint field.
@compute @workgroup_size(128)
fn fourth_order_fields(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || !fourth_order() || fourth_order_rows() || node >= control.counts_a.x {
        return;
    }
    scratch[fourth_order_node_offset() + node].values.z = plain_drift_field(
        node, control.clock_f32.y + 0.5 * control.clock_f32.x);
}

// The drift form, second pass: each sample's `J η C u` on that field, the
// drive's factor at the midpoint divided out.
@compute @workgroup_size(128)
fn fourth_order_samples(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() || !fourth_order() || fourth_order_rows() || i >= control.counts_a.y {
        return;
    }
    let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
    let sample = samples[i];
    let reference = fourth_order_field(sample.nodes_a.x);
    var curl = vec2<f32>(0.0);
    for (var local = 1u; local < 7u; local += 1u) {
        curl += sample_curl(sample, local)
            * (fourth_order_field(sample_node(sample, local)) - reference);
    }
    var value = control.evolution.y * curl;
    if temporal_enabled() {
        value = value / temporal_complementary_factor(i, middle_time);
    }
    scratch[fourth_order_sample_offset() + i].values.x = value.x;
    scratch[fourth_order_sample_offset() + i].values.y = value.y;
}

// The drift form, second pass: `ũ = u − h²/12 · A (L u − ṡ)` at a free node,
// `L` the bulk, the gap springs and the restoring law at the step's `r`, `A`
// the inverse mass or a field law's inverse tangent, `ṡ` the source rate's
// difference over the step; a pin reads its signal less `h²/24` of its second
// difference.
@compute @workgroup_size(128)
fn fourth_order_nodes(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || !fourth_order() || node >= control.counts_a.x { return; }
    let start = control.clock_f32.y;
    let h = control.clock_f32.x;
    let middle_time = start + 0.5 * h;
    var value: f32;
    if nodes[node].boundary.z != 0u {
        value = expanded_signal(node, middle_time, 24.0);
    } else {
        let rows = fourth_order_rows();
        var field: f32;
        var stiffness = 0.0;
        if rows {
            field = plain_drift_field(node, middle_time);
            stiffness = stiffness_force(node, middle_time);
        } else {
            field = fourth_order_field(node);
        }
        // On the rows the entries are visited only for the gap springs.
        let range = nodes[node].ranges.xy;
        if !rows || control.counts_b.x != 0u {
            for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
                let coefficient = vec2<f32>(table_float(entry, 2u), table_float(entry, 3u));
                if tables[entry].data.y == FORCE_KIND_GAP {
                    let gap = tables[control.table_offsets.x
                        + tables[entry].data.x - auxiliary_offset()].data;
                    if rows {
                        stiffness += coefficient.x * (
                            plain_drift_field(gap.x, middle_time)
                            - plain_drift_field(gap.y, middle_time));
                    } else {
                        stiffness += coefficient.x
                            * (fourth_order_field(gap.x) - fourth_order_field(gap.y));
                    }
                } else if !rows {
                    let sample = tables[entry].data.x;
                    stiffness += dot(
                        coefficient, scratch[fourth_order_sample_offset() + sample].values.xy);
                }
            }
        }
        stiffness += restoring_curvature(node, false) * field;
        // The drift's own `L u`, which the trapezoid wall step's rate pass
        // advances the first kick's force by along the trace.
        scratch[fourth_order_node_offset() + node].values.w = stiffness;
        let plain_stiffness = stiffness;
        stiffness -= (source_rate(node, start + h) - source_rate(node, start)) / h;
        var inverse = nodes[node].mass_loss.y;
        if temporal_enabled() {
            if node_is_nonlinear(node) {
                inverse = 1.0 / primary_site(node, middle_time, abs(field)).y;
            } else {
                inverse = temporal_inverse_primary_mass(node, middle_time);
            }
        }
        // A first-order wall's node, under the trapezoid wall step, carries
        // the wall's own share of `h²/12 · ü`, `A (−D u̇)` with
        // `u̇ = A (−D u + s − F_mid)`, here as `D u̇` beside `L u − ṡ`. The
        // trace's is the wall passes'.
        let damping = nodes[node].damping_support.x;
        if trapezoid_walls() && damping > 0.0 && nodes[node].boundary.x == NO_INDEX {
            let force_middle = kick_force(node, false) + 0.5 * h * plain_stiffness;
            let rate = inverse * (-damping * field + source_rate(node, middle_time) - force_middle);
            stiffness += damping * rate;
        }
        value = field - h * h / 12.0 * inverse * stiffness;
    }
    scratch[fourth_order_node_offset() + node].values.x = value;
    if !finite_scalar(value) { reject(STATUS_NON_FINITE); }
}

// The kick form, first pass at a kick: `u̇ = M⁻¹ (s − F)` at the kick's
// instant, a pin's signal's central difference.
fn fourth_order_rate(node: u32, second: bool) {
    if stopped() || !fourth_order() || !fourth_order_kick_form()
        || node >= control.counts_a.x { return; }
    let h = control.clock_f32.x;
    let time = control.clock_f32.y + select(0.0, h, second);
    let held = force(node, second);
    var rate: f32;
    if nodes[node].boundary.z != 0u {
        rate = (prescribed_value(node, time + h) - prescribed_value(node, time - h)) / (2.0 * h);
    } else {
        // Under the trapezoid wall step a wall node's rate carries the
        // wall's own `G X` beside `s − F`: the trace's as the wall's passes
        // left it, a first-order wall's `−D U` here.
        var wall = 0.0;
        if trapezoid_walls() {
            let trace = nodes[node].boundary.x;
            let damping = nodes[node].damping_support.x;
            if trace != NO_INDEX {
                wall = scratch[trace_solution_offset() + trace].values.x;
            } else if damping != 0.0 {
                var flux = select(
                    accepted_q(node), candidate_q(node), second || has_loss_stages());
                // The first kick's flux after the short-wave split's first
                // half, as the kick applies it and the reference reads the
                // wall's rate (GPU-14 of the 2026-10-20 review).
                if !second && short_wave_offset() != 0u && short_wave_moves(node) {
                    flux -= 0.5 * h * short_wave_gather(node);
                }
                wall = -damping * temporal_primary_field(node, flux, time);
            }
        }
        rate = (step_source(node, time) - held + wall)
            * temporal_inverse_primary_mass(node, time);
    }
    scratch[fourth_order_node_offset() + node].values.y = rate;
    scratch[fourth_order_node_offset() + node].values.w = held;
    if !finite_scalar(rate) { reject(STATUS_NON_FINITE); }
}

@compute @workgroup_size(128)
fn fourth_order_rates_first(@builtin(global_invocation_id) id: vec3<u32>) {
    fourth_order_rate(id.x, false);
}

@compute @workgroup_size(128)
fn fourth_order_rates_second(@builtin(global_invocation_id) id: vec3<u32>) {
    fourth_order_rate(id.x, true);
}

// The kick form, second pass: `J_b η C u̇` at each sample, the tangent taken
// at the kick's flux and instant as the grid filter's site pass takes it.
fn fourth_order_tangent(i: u32, second: bool) {
    if stopped() || !fourth_order() || !fourth_order_kick_form()
        || i >= control.counts_a.y { return; }
    let time = control.clock_f32.y + select(0.0, control.clock_f32.x, second);
    let flux = select(accepted_b(i), candidate_b(i), second || has_loss_stages());
    let sample = samples[i];
    let rates = fourth_order_node_offset();
    let reference = scratch[rates + sample.nodes_a.x].values.y;
    var curl = vec2<f32>(0.0);
    for (var local = 1u; local < 7u; local += 1u) {
        curl += sample_curl(sample, local)
            * (scratch[rates + sample_node(sample, local)].values.y - reference);
    }
    let x = control.evolution.y * curl;
    let word = sample.nodes_b.w;
    let factor = temporal_factor(word, time);
    var secant = 1.0 / factor;
    var tangent = secant;
    let magnitude = length(flux);
    if field_kind(word) != 0u && magnitude > 0.0 {
        // The kick's secant pass solved this flux's radius at this instant;
        // its secant `r/(j|b|)` gives it back without a second solve.
        secant = scratch[sample_secant_offset() + i].values.x;
        let r = secant * sample.constitutive.x * magnitude;
        tangent = 1.0 / (factor * field_response(word, r).y);
    }
    var value = secant * x;
    if magnitude > 0.0 {
        let n = flux / magnitude;
        value += (tangent - secant) * dot(n, x) * n;
    }
    scratch[fourth_order_sample_offset() + i].values.z = value.x;
    scratch[fourth_order_sample_offset() + i].values.w = value.y;
}

@compute @workgroup_size(128)
fn fourth_order_tangents_first(@builtin(global_invocation_id) id: vec3<u32>) {
    fourth_order_tangent(id.x, false);
}

@compute @workgroup_size(128)
fn fourth_order_tangents_second(@builtin(global_invocation_id) id: vec3<u32>) {
    fourth_order_tangent(id.x, true);
}

// The short-wave force at a node, `Cᵀ W v(τ η C u)`, gathered from the stresses
// the samples left. The stress reads the complementary map with its drive,
// divided out where it was written, and without a field law's secant, as the
// reference's `short_wave_force` does: it is a viscosity, not the medium's own
// response.
fn short_wave_gather(node: u32) -> f32 {
    let range = nodes[node].ranges.xy;
    var force = 0.0;
    for (var entry = range.x; entry < entry_end(range); entry += ENTRY_SLICE) {
        if tables[entry].data.y == FORCE_KIND_GAP { continue; }
        let coefficient = vec2<f32>(table_float(entry, 2u), table_float(entry, 3u));
        force += dot(
            coefficient, scratch[complementary_offset() + tables[entry].data.x].values.zw);
    }
    return force;
}

// The instant a half of the short-wave split sits at: the step's start for the
// first, its end for the second.
fn short_wave_time(second: bool) -> f32 {
    return control.clock_f32.y + select(0.0, control.clock_f32.x, second);
}

// A pin holds and a trace node is the wall's, so the viscosity moves neither.
fn short_wave_moves(node: u32) -> bool {
    return nodes[node].boundary.x == NO_INDEX && nodes[node].boundary.z == 0u;
}

// The field the short-wave stress reads at a node holding `flux`: a pin's
// signal, otherwise the flux through the node's map.
fn short_wave_node_field(node: u32, flux: f32, time: f32) -> f32 {
    if nodes[node].boundary.z != 0u { return prescribed_value(node, time); }
    return temporal_primary_field(node, flux, time);
}

// Gate O: the short-wave viscosity is split about the conservative core as
// the loss stages are, with the same composition as the reference's
// `short_wave_half`: a forward Euler half before the first kick, and after the
// second kick a half that predicts before it applies. Each half reads the
// field (this pass), the stresses on it, and gathers them; the second half
// does the last two twice. The first half reads the flux the first kick
// would, and the kick applies it before its own update.
fn short_wave_fields(node: u32, second: bool) {
    if stopped() || short_wave_offset() == 0u || node >= control.counts_a.x { return; }
    let flux = select(accepted_q(node), candidate_q(node), second || has_loss_stages());
    let field = short_wave_node_field(node, flux, short_wave_time(second));
    scratch[short_wave_node_offset() + node].values.x = field;
    if !finite_scalar(field) { reject(STATUS_NON_FINITE); }
}

// Each sample's stress `τ η C u` on the fields above, over its drive at the
// half's instant. Written for every sample, zero where `τ` is, since the
// gather sums every entry and the grid filter shares the lanes.
fn short_wave_stresses(i: u32, second: bool) {
    let short_wave = short_wave_offset();
    if stopped() || short_wave == 0u || i >= control.counts_a.y { return; }
    let viscosity = table_float(short_wave + i / 4u, i % 4u);
    var stress = vec2<f32>(0.0);
    if viscosity != 0.0 {
        let sample = samples[i];
        let reference = scratch[short_wave_node_offset() + sample.nodes_a.x].values.x;
        var curl = vec2<f32>(0.0);
        for (var local = 1u; local < 7u; local += 1u) {
            let node = sample_node(sample, local);
            curl += sample_curl(sample, local)
                * (scratch[short_wave_node_offset() + node].values.x - reference);
        }
        stress = viscosity * control.evolution.y * curl
            / temporal_complementary_factor(i, short_wave_time(second));
    }
    scratch[complementary_offset() + i].values.z = stress.x;
    scratch[complementary_offset() + i].values.w = stress.y;
}

// The second half's prediction: the field a forward Euler half would reach.
@compute @workgroup_size(128)
fn short_wave_predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || short_wave_offset() == 0u || node >= control.counts_a.x { return; }
    if !short_wave_moves(node) { return; }
    let force = short_wave_gather(node);
    if force == 0.0 { return; }
    let field = short_wave_node_field(
        node, candidate_q(node) - 0.5 * control.clock_f32.x * force, short_wave_time(true));
    scratch[short_wave_node_offset() + node].values.x = field;
    if !finite_scalar(field) { reject(STATUS_NON_FINITE); }
}

// A half applied to `old`, the flux it returns: the gathered force over half
// a step. What it takes is
// charged to the loss lane, which an active node's reduction books as gain
// and a passive one's as primary loss; a field law's store is charged at the
// field of the mean flux, where the reference takes the exact difference.
fn short_wave_applied(node: u32, old: f32, second: bool) -> f32 {
    if !short_wave_moves(node) { return old; }
    let force = short_wave_gather(node);
    if force == 0.0 { return old; }
    let time = short_wave_time(second);
    let next = old - 0.5 * control.clock_f32.x * force;
    if node_is_nonlinear(node) {
        scratch[node].values.z += temporal_primary_field(node, 0.5 * (old + next), time)
            * (old - next);
    } else {
        scratch[node].values.z += 0.5 * (old * old - next * next)
            * temporal_inverse_primary_mass(node, time);
    }
    if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
    return next;
}

@compute @workgroup_size(128)
fn short_wave_fields_first(@builtin(global_invocation_id) id: vec3<u32>) {
    short_wave_fields(id.x, false);
}

@compute @workgroup_size(128)
fn short_wave_stresses_first(@builtin(global_invocation_id) id: vec3<u32>) {
    short_wave_stresses(id.x, false);
}

@compute @workgroup_size(128)
fn short_wave_fields_second(@builtin(global_invocation_id) id: vec3<u32>) {
    short_wave_fields(id.x, true);
}

@compute @workgroup_size(128)
fn short_wave_stresses_second(@builtin(global_invocation_id) id: vec3<u32>) {
    short_wave_stresses(id.x, true);
}

@compute @workgroup_size(128)
fn short_wave_apply_second(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || short_wave_offset() == 0u || node >= control.counts_a.x { return; }
    set_candidate_q(node, short_wave_applied(node, candidate_q(node), true));
}

// What names the accepted state a painted field was read from: its lane and
// the low 22 bits of its step, as the metadata word beside the live copy
// carries them, offset by one so that a word never painted, zero, names
// none. Exact in an f32.
fn paint_tag() -> f32 {
    return f32(1u + accepted_slot() + 2u * (control.clock_u32.w & 0x3fffffu));
}

// The field the painter shows on a medium whose coefficients vary in time or
// follow their field: each node's accepted flux read through the maps the
// step uses, at the clock's instant, into the lanes of its field word the
// step and the filter leave free between them (`y`, and the state's tag in
// `w`). It runs after a frame's last commit and the live copy carries the
// words out (`copy_canonical_live`), so the host no longer inverts every
// node's map for every picture. A node whose inverse fails is tagged with no
// state and raises nothing: the host then reads that copy itself, as it did
// every copy before, and reports the fallback. It reads a stopped run too,
// whose state the copies still show.
@compute @workgroup_size(128)
fn paint_node_fields(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if node >= control.counts_a.x || !temporal_enabled() { return; }
    let time = control.clock_f32.y;
    let flux = accepted_q(node);
    var field = 0.0;
    var painted = true;
    if !node_is_nonlinear(node) {
        field = flux * temporal_inverse_primary_mass(node, time);
    } else if flux != 0.0 {
        let r = primary_radius_or_status(node, time, abs(flux));
        painted = r >= 0.0;
        field = select(-r, r, flux >= 0.0);
    }
    painted = painted && finite_scalar(field);
    scratch[node_field_offset() + node].values.y = field;
    scratch[node_field_offset() + node].values.w = select(0.0, paint_tag(), painted);
}

@compute @workgroup_size(128)
fn nonlinear_node_fields(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x;
    if stopped() || node >= control.counts_a.x { return; }
    let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
    scratch[node_field_offset() + node].values.x =
        temporal_primary_field(node, candidate_q(node), middle_time);
}

fn cache_sample_secant(sample: u32, second: bool) {
    if stopped() || sample >= control.counts_a.y { return; }
    let local_time = control.clock_f32.y + select(0.0, control.clock_f32.x, second);
    let flux = select(accepted_b(sample), candidate_b(sample), second || has_loss_stages());
    scratch[sample_secant_offset() + sample].values.x =
        temporal_complementary_secant(sample, flux, local_time);
}

@compute @workgroup_size(128)
fn sample_secants_first(@builtin(global_invocation_id) id: vec3<u32>) {
    cache_sample_secant(id.x, false);
}

@compute @workgroup_size(128)
fn sample_secants_second(@builtin(global_invocation_id) id: vec3<u32>) {
    cache_sample_secant(id.x, true);
}

@compute @workgroup_size(128)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    // `ṙ = u` drifts with `b`, on the same midpoint field and interval.
    if i < control.counts_a.x && restoring() {
        let index = integrated_index(i);
        let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
        let next = accepted_auxiliary(index)
            + control.clock_f32.x * drift_field(i, middle_time);
        set_candidate_auxiliary(index, next);
        if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
        inject_at(auxiliary_offset() + index);
    }
    if i < control.counts_a.x && use_force_cache() {
        let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
        var rate = 0.0;
        if fourth_order() {
            rate = stiffness_of_drift_field(i, middle_time);
        } else {
            rate = stiffness_force(i, middle_time);
        }
        var start_force = accepted_force(i);
        if rebuilds_force_cache() {
            start_force = force_of_accepted_flux(i);
        }
        let next_force = start_force + control.clock_f32.x * rate;
        set_candidate_force(i, next_force);
        if !finite_scalar(next_force) { reject(STATUS_NON_FINITE); }
    }
    if i < control.counts_a.y {
        if !has_loss_stages() {
            scratch[complementary_offset() + i].values = vec4<f32>(0.0);
        }
        let sample = samples[i];
        var curl = vec2<f32>(0.0);
        if fourth_order() {
            let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
            let reference = drift_field(sample.nodes_a.x, middle_time);
            for (var local = 1u; local < 7u; local += 1u) {
                let node = sample_node(sample, local);
                curl += sample_curl(sample, local)
                    * (drift_field(node, middle_time) - reference);
            }
        } else if temporal_enabled() {
            let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
            let reference = temporal_drift_field(sample.nodes_a.x, middle_time);
            for (var local = 1u; local < 7u; local += 1u) {
                let node = sample_node(sample, local);
                let field = temporal_drift_field(node, middle_time);
                curl += sample_curl(sample, local) * (field - reference);
            }
        } else {
            let reference = candidate_q(sample.nodes_a.x)
                * nodes[sample.nodes_a.x].mass_loss.y;
            for (var local = 1u; local < 7u; local += 1u) {
                let node = sample_node(sample, local);
                let field = candidate_q(node) * nodes[node].mass_loss.y;
                curl += sample_curl(sample, local) * (field - reference);
            }
        }
        let old = select(accepted_b(i), candidate_b(i), has_loss_stages());
        let next = old + control.evolution.y * control.clock_f32.x * curl;
        set_candidate_b(i, next);
        if !finite_vec2(next) {
            reject(STATUS_NON_FINITE);
        }
        inject_at(complementary_offset() + i);
    }
    if i < control.counts_b.x {
        let record = tables[control.table_offsets.x + i].data;
        let left = record.x;
        let right = record.y;
        let auxiliary_word = record.z;
        // The gap drifts on the same field and over the same interval as the
        // bulk does, so a driven one reads the same midpoint field: dividing
        // by the authored mass under a pump misses by the modulation depth.
        var difference = candidate_q(left) * nodes[left].mass_loss.y
            - candidate_q(right) * nodes[right].mass_loss.y;
        if fourth_order() {
            let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
            difference = drift_field(left, middle_time) - drift_field(right, middle_time);
        } else if temporal_enabled() {
            let middle_time = control.clock_f32.y + 0.5 * control.clock_f32.x;
            difference = temporal_drift_field(left, middle_time)
                - temporal_drift_field(right, middle_time);
        }
        let auxiliary = auxiliary_word - auxiliary_offset();
        let next = accepted_auxiliary(auxiliary) + control.clock_f32.x * difference;
        set_candidate_auxiliary(auxiliary, next);
        if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
        inject_at(auxiliary_word);
    }
}

@compute @workgroup_size(128)
fn finish_loss_validate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() { return; }
    if i >= control.counts_a.w { return; }
    let node_count = control.counts_a.x;
    let sample_count = control.counts_a.y;
    if i < node_count {
        let before = candidate_q(i);
        var next = before - before * node_loss_fraction(i, true);
        if node_is_active(i) { next = active_loss_map(i, before, true); }
        let stage_time = control.clock_f32.y + control.clock_f32.x;
        scratch[i].values.z += stage_primary_energy(i, before, stage_time)
            - stage_primary_energy(i, next, stage_time);
        if nodes[i].boundary.z != 0u && !temporal_enabled() {
            let owned = nodes[i].mass_loss.x
                * prescribed_value(i, control.clock_f32.y + control.clock_f32.x);
            scratch[i].values.y += 0.5 * (owned * owned - next * next) * nodes[i].mass_loss.y;
            next = owned;
        }
        set_candidate_q(i, next);
        if !finite_scalar(next) { reject(STATUS_NON_FINITE); }
    } else if i < node_count + sample_count {
        let sample_index = i - node_count;
        let before = candidate_b(sample_index);
        let next = before - before * sample_loss_fraction(sample_index, true);
        let stage_time = control.clock_f32.y + control.clock_f32.x;
        scratch[i].values.x += stage_complementary_energy(sample_index, before, stage_time)
            - stage_complementary_energy(sample_index, next, stage_time);
        set_candidate_b(sample_index, next);
        if !finite_vec2(next) {
            reject(STATUS_NON_FINITE);
        }
    } else if !finite_scalar(state[i].values.y) {
        reject(STATUS_NON_FINITE);
    }
    let injection = atomicLoad(&status.injection);
    if injection != 0u && i == atomicLoad(&status.injection_index) {
        reject(injection);
    }
}

fn reduce_accounting_half(local: u32, value: vec4<f32>) -> vec4<f32> {
    mode_values[local] = value.xy;
    reduced_values[local] = value.z;
    solved_values[local] = value.w;
    workgroupBarrier();
    var width = WORKGROUP_SIZE / 2u;
    loop {
        if width == 0u { break; }
        if local < width {
            mode_values[local] += mode_values[local + width];
            reduced_values[local] += reduced_values[local + width];
            solved_values[local] += solved_values[local + width];
        }
        workgroupBarrier();
        width /= 2u;
    }
    return vec4<f32>(mode_values[0], reduced_values[0], solved_values[0]);
}

@compute @workgroup_size(128)
fn stage_accounting(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if stopped() || i >= accounting_item_count() { return; }
    var contribution = vec4<f32>(0.0);
    if i < control.counts_a.x {
        contribution = scratch[i].values;
    } else if i < control.counts_a.x + control.counts_a.y {
        let sample = i - control.counts_a.x;
        contribution.x = scratch[complementary_offset() + sample].values.x;
    } else {
        let mode = i - control.counts_a.x - control.counts_a.y;
        contribution = scratch[mode_accounting_offset() + mode].values;
    }
    let candidate = accounting_bank_offset(accepted_slot() ^ 1u) + i;
    let entry = accepted_bank(i) + contribution;
    // The books are f32 like the field, and overflow first: a source at 1e30
    // kept a field of 5.8e25 the reference matched while the books went NaN,
    // and every step after committed until a handoff refused them (C8.2,
    // 2026-11-11). A fold adds the bank to the totals the candidate starts
    // from, so an entry whose share of every item, over the largest of those
    // totals, passes f32's largest fails the step that put it there, and no
    // fold can overflow. The sum is the test, finite exactly below that
    // ceiling: the ceiling itself would be a literal past 2^63, which Safari
    // cannot read.
    let totals = max(
        max(abs(control.candidate_accounting_a), abs(control.candidate_accounting_b)),
        abs(control.candidate_accounting_c));
    let size = abs(entry);
    let reach = max(max(totals.x, totals.y), max(totals.z, totals.w))
        + max(max(size.x, size.y), max(size.z, size.w)) * f32(accounting_item_count());
    if !finite_vector(entry) || !finite_scalar(reach) {
        reject(STATUS_NON_FINITE);
    }
    scratch[candidate].values = entry;
}

@compute @workgroup_size(128)
fn reduce_accounting(@builtin(local_invocation_id) id: vec3<u32>) {
    let local = id.x;
    var accounting_a = vec4<f32>(0.0);
    for (var node = local; node < control.counts_a.x; node += WORKGROUP_SIZE) {
        let item = accepted_bank(node);
        accounting_a.x += item.x;
        if nodes[node].boundary.x == NO_INDEX || has_prescribed_trace() {
            accounting_a.y += item.y;
        }
        // An active node's loss stage is gain of either sign, charged below.
        if !node_is_active(node) { accounting_a.z += item.z; }
    }
    for (var sample = local; sample < control.counts_a.y; sample += WORKGROUP_SIZE) {
        let item = control.counts_a.x + sample;
        accounting_a.w += accepted_bank(item).x;
    }
    for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
        // The half kicks charge a pinned trace's whole balance through its
        // modes; the trapezoid rule's pins return their own shares by node.
        if has_prescribed_trace() && !trapezoid_walls() {
            let item_index = control.counts_a.x + control.counts_a.y + mode;
            let item = accepted_bank(item_index);
            accounting_a.y += item.x + item.w;
        }
    }
    let total_a = reduce_accounting_half(local, accounting_a);
    if local == 0u {
        control.accepted_accounting_a = control.candidate_accounting_a + total_a;
    }
    workgroupBarrier();

    // The step fills only `b.x`; `b.y` carries the active gain through the
    // reduction and lands in `c.x`.
    var accounting_b = vec4<f32>(0.0);
    for (var node = local; node < control.counts_a.x; node += WORKGROUP_SIZE) {
        let item = accepted_bank(node);
        accounting_b.x += item.w;
        if node_is_active(node) { accounting_b.y -= item.z; }
    }
    for (var mode = local; mode < control.counts_b.z; mode += WORKGROUP_SIZE) {
        let item_index = control.counts_a.x + control.counts_a.y + mode;
        accounting_b.x += accepted_bank(item_index).w;
    }
    let total_b = reduce_accounting_half(local, accounting_b);
    if local == 0u {
        control.accepted_accounting_b = control.candidate_accounting_b
            + vec4<f32>(total_b.x, 0.0, 0.0, 0.0);
        control.accepted_accounting_c = control.candidate_accounting_c
            + vec4<f32>(total_b.y, 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(128)
fn commit_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i != 0u { return; }
    let failure = atomicLoad(&status.candidate);
    // A latched failure holds every later step, whatever the candidate reads:
    // their stages returned on `stopped()` and computed nothing.
    if failure != 0u || atomicLoad(&status.latch) != 0u {
        atomicMax(&status.latch, failure);
        return;
    }
    control.event.z = accepted_slot() ^ 1u;
    control.clock_u32.z += 1u;
    control.clock_u32.w += 1u;
    // The epoch-local time is the step count times the step, formed afresh
    // each step. Adding the step to an f32 running time instead rounds at the
    // spacing of `t` every step and keeps the error: 8e-6 s behind by step
    // 400, and 0.12 s behind across a full epoch, which every source, drive
    // and Switch then read.
    control.clock_f32.y = f32(control.clock_u32.z) * control.clock_f32.x;
    control.clock_f32.z = control.clock_f32.y;
    control.event.x = control.event.y;
    publish_snapshot_metadata();
}
