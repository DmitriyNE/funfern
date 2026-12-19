//! Pacing the solver against the display: how many steps a frame asks for,
//! the step it uses, and when a shortfall is worth reporting.

use super::{FRAME_HISTORY, STEP_RATE_WINDOW};
use crate::canonical_gpu::device_time_step;
use bevy::platform::time::Instant;
use std::collections::VecDeque;
use std::time::Duration;

/// Steps a frame may ask for, and steps the solver may owe at once. The
/// requested and completed counters therefore cannot drift apart without
/// limit when the solver cannot keep up with wall-clock time.
pub(super) const MAX_STEPS_PER_FRAME: u64 = 64;

/// Wall-clock seconds a frame is budgeted when deciding how small the solver's
/// step has to be.
///
/// Fixed rather than the measured frame time: a step that moved with the frame
/// rate would jitter, and each jitter costs a republish. A hundred and twentieth
/// keeps every frame of a fast display fed.
pub(super) const PACING_FRAME_SECONDS: f64 = 1.0 / 120.0;

/// How far the wanted step may drift from the one the solver is running before
/// it is worth republishing to change it.
pub(super) const TIME_STEP_HYSTERESIS: f64 = 0.1;

/// The step the solver runs at: the mesh's stability limit, or smaller when the
/// speed ceiling is low enough that pacing by step count alone would leave whole
/// frames without one.
///
/// Above a speed of `recommended / PACING_FRAME_SECONDS` this is the
/// recommendation unchanged and the rate is paced purely by how many steps a
/// frame asks for. Below it that count floors to zero on most frames and the
/// picture judders — measured at 0.53 steps a frame with 52 % of frames
/// advancing at 0.05x, and a coarse mesh crosses the threshold at 0.8x — so the
/// step shrinks instead and every frame gets one. Shrinking is always safe: the
/// stability limit is an upper bound, and this never goes above it.
///
/// The step is the f32 at or below that, the one the device runs, so that
/// the host's clock and the CPU reference step what the device steps (C8.3).
pub(super) fn paced_time_step(recommended: f64, speed: f64) -> f64 {
    if !recommended.is_finite() || recommended <= 0.0 {
        return recommended;
    }
    if !speed.is_finite() || speed <= 0.0 {
        return device_time_step(recommended);
    }
    device_time_step(recommended.min(PACING_FRAME_SECONDS * speed))
}

/// Steps to ask the solver for this frame, spending `accumulator` at
/// `time_step` a step.
///
/// `speed` is the ceiling on simulated seconds per wall second: the wall-clock
/// time a frame took is scaled by it before being spent, so half asks for half
/// the steps. A late frame may spend at most one 60 Hz display interval. Trying
/// to catch up the whole late interval creates a positive feedback loop on a
/// saturated GPU: a long solver batch delays drawing, the delayed frame asks
/// for a still larger batch, and rendering collapses to the step ceiling. The
/// interactive contract is instead to preserve display service and report the
/// simulation-speed shortfall. The fractional remainder is still retained, but
/// is capped at one solver batch so high requested speeds cannot queue an
/// unbounded backlog.
pub(super) fn steps_for_frame(
    accumulator: &mut f64,
    delta: f64,
    speed: f64,
    time_step: f64,
    budget: f64,
) -> FrameBatch {
    if !time_step.is_finite() || time_step <= 0.0 || !speed.is_finite() || speed <= 0.0 {
        return FrameBatch::default();
    }
    const DISPLAY_INTERVAL: f64 = 1.0 / 60.0;
    let ceiling = budget.clamp(1.0, MAX_STEPS_PER_FRAME as f64);
    *accumulator += delta.clamp(0.0, DISPLAY_INTERVAL) * speed;
    let wanted = (*accumulator / time_step).floor().max(0.0);
    let steps = wanted.min(ceiling) as u64;
    *accumulator -= steps as f64 * time_step;
    // Backlog is held only up to what a frame may actually spend. Holding more
    // would saturate every following frame trying to catch up, which is the
    // opposite of the contract: the shortfall is what gives, and it is
    // reported rather than queued.
    *accumulator = accumulator.min(ceiling * time_step);
    FrameBatch {
        steps,
        ceiling_bound: wanted >= ceiling,
    }
}

/// What a frame asked the solver for, and whether the ceiling is what decided
/// it.
#[derive(Clone, Copy, Default)]
pub(super) struct FrameBatch {
    pub(super) steps: u64,
    /// True when the batch ceiling, rather than the simulated time the frame
    /// had accumulated, is what limited the batch.
    ///
    /// The distinction is the difference between a solver that wants more room
    /// and one that has all it needs. Raising a ceiling nothing is pressing
    /// against buys no steps at all - the accumulator still decides - but it
    /// does let a single late frame spend a much larger catch-up burst later,
    /// and that burst is what overruns and takes the cut. Left ungated, the
    /// budget climbed to four times the batch in use and the simulated rate
    /// swung threefold at about 2 Hz, which is visible as the picture speeding
    /// up and slowing down.
    pub(super) ceiling_bound: bool,
}

/// How much longer than the display's own cadence a frame may run before the
/// solver's batch is held responsible.
///
/// Under vsync a frame time is quantized: the batch either fits inside a
/// refresh period or pushes presentation to the next one, so there is no
/// reading between one period and two and a wide band gives nothing away. What
/// the band must clear is the display's own jitter. Measured over 4670 frames
/// with the batch pinned at a single step - so every overrun was the display's,
/// not the solver's - 15.5 % of frames exceeded 1.05x the refresh period, 4.2 %
/// exceeded 1.25x and 1.7 % exceeded 1.5x. At `1.05` that false accusation rate
/// alone pinned the batch near a tenth of what the frame could afford. Anything
/// below `2.0` still catches a genuinely doubled frame.
const FRAME_BUDGET_TOLERANCE: f64 = 1.5;

/// What an overrunning frame multiplies the batch ceiling by.
///
/// Multiplicative, because this is the direction that protects the display:
/// when the cost of a step jumps - a finer mesh, a driven medium - the batch
/// has to come down in a few frames rather than a few hundred.
///
/// Sharp, because whenever the ceiling is the constraint the batch *is* the
/// ceiling, and the display has to be given back its cadence within a few
/// frames rather than a few hundred.
///
/// That sharpness is also the amplitude of the sawtooth the controller leaves
/// in the animation's own clock, so it was measured against a gentler `0.9`.
/// In the harness below, `0.9` is clearly better - the spread of simulated
/// seconds per wall second over eight-frame windows falls from 18.3 % to 7.9 %
/// where the solver has headroom and from 16.6 % to 7.8 % where it has none,
/// at no cost in frame rate in the first case and about nine frames a second in
/// the second. On the machine it could not be told apart from noise: two runs
/// of each build on the reported scene gave a controller-attributable spread of
/// 15.0 % and 20.2 % at `0.75` against 16.6 % and 18.1 % at `0.9`, run to run
/// variation larger than the effect. Left at `0.75` until there is a
/// measurement that can resolve it.
///
/// An earlier version of this comment justified `0.75` on the grounds that the
/// cut was the only thing producing a frame faster than the last, and so the
/// only way the cadence estimate learned what the display could do. That
/// stopped being true when the cadence moved to measuring frames the solver was
/// not loading; see [`DisplayCadence`].
const FRAME_BUDGET_BACKOFF: f64 = 0.75;

/// What a frame inside the cadence adds back to it, while the ceiling is what
/// the batch is pressing against.
///
/// Smaller than the backoff, because the controller can only find the edge by
/// crossing it and every crossing costs a presented frame. But it no longer has
/// to be tiny: growth happens only while [`FrameBatch::ceiling_bound`], so the
/// budget stops climbing the moment it is no longer the constraint, and the
/// probing that used to continue past that point is gone. Raising it from the
/// `0.05` that needed costs nothing where the solver has headroom and recovers
/// the requested rate in full: at the measured operating point the simulated
/// rate goes from 0.76x of what was asked for to 1.00x, at the same 119 fps,
/// with the spread of steps across frames narrowing from 5..11 to 8..12.
///
/// Where the solver genuinely cannot keep up it is a trade rather than a gain -
/// about six frames a second bought for a fifth more simulated speed - and the
/// right answer there is to govern the rate smoothly rather than to clamp it,
/// which this does not yet do.
const FRAME_BUDGET_RECOVERY: f64 = 0.25;

/// The solver's steady share of the display interval from which a late frame
/// is held to be the solver's.
///
/// A late frame used to cut the batch whatever made it late, and on this
/// machine most of them were not the solver: over 60 s runs of the default
/// scene the solver pass took a quarter of the interval and about 80 % of the
/// cuts came with no pass near the frame past 12 ms of 16.7. Each cut costs a
/// third of a second at about half speed, and the wobble followed the cut
/// rate. The pass measured in the late frame itself does not tell the cases
/// apart: whatever stalls a frame stalls the GPU with it, and a late frame
/// often carries one slow pass. The solver's steady share does. Measured as
/// the median of the latest six passes (`docs/spikes/funfern-drawn-pacing.md`):
/// light scenes 0.16 to 0.33 at their cuts, p99 of the steady share 0.55; a
/// scene the solver cannot keep up with 1.02 to 1.26. Anything from 0.6 to
/// 0.9 keeps every cut of the second and drops all but one of 887 of the
/// first; three quarters is a GPU with no slack left.
///
/// The share is roughly independent of the display: a solver that keeps up
/// runs half the steps in half the frame. A solver that has just grown
/// heavier takes three or four frames to move the median, on top of the
/// readings' own three: the first cut comes about seven frames later than it
/// used to. Without readings - no timestamp queries, or none fresh because
/// the GPU has stalled - every late frame is the solver's, as before.
const SOLVER_BLAME_SHARE: f64 = 0.75;

/// How many of the latest solver passes the steady share is the median of.
const SOLVER_SHARE_WINDOW: usize = 6;

/// Fewer readings than this say nothing about the steady share.
const SOLVER_SHARE_MINIMUM: usize = 3;

/// How old a reading may be and still describe the solver as it runs now.
/// Older ones are a GPU that has stopped reporting, which is not a solver
/// with headroom.
pub(super) const SOLVER_SHARE_FRESH_SECONDS: f64 = 0.25;

/// What a step costs the GPU: the median over the latest
/// [`SOLVER_SHARE_WINDOW`] passes of each pass's time over the steps it
/// carried, passes that carried none left out, or nothing under
/// [`SOLVER_SHARE_MINIMUM`] of them.
///
/// The cost is of the state the GPU is in. It clocks down when lightly
/// loaded, so a step measured in a small batch costs more (1.6 ms at four
/// steps against 1.0 at seven on the heavy scene, 2026-10-05), and a pass
/// run while the queue is backed up shares the GPU with the frame before it.
/// Both inflate the cost and shrink the budget, which lightens the queue and
/// brings the cost back down; neither makes it over-promise.
pub(super) fn step_seconds(passes: &[(f64, u64)]) -> Option<f64> {
    let mut recent: Vec<f64> = passes
        .iter()
        .rev()
        .filter(|(pass, steps)| pass.is_finite() && *pass >= 0.0 && *steps > 0)
        .map(|(pass, steps)| pass / *steps as f64)
        .take(SOLVER_SHARE_WINDOW)
        .collect();
    if recent.len() < SOLVER_SHARE_MINIMUM {
        return None;
    }
    recent.sort_by(|left, right| left.total_cmp(right));
    Some(recent[recent.len() / 2])
}

/// The share of the display interval the budget aims the solver pass at when
/// it knows what a step costs. The controller settled at 0.82 on the heavy
/// scene at 120 Hz with 0.4 % of frames late (`docs/spikes/funfern-drawn-pacing.md`,
/// "The budget from the measured cost"); what the GPU does beside the pass,
/// the draws and the readback copies, has to fit in the rest.
const TARGET_SHARE: f64 = 0.8;

/// A late frame the solver is to answer for lowers the target by this factor:
/// the margin was not enough, whatever the GPU spent it on.
const TARGET_SHARE_BACKOFF: f64 = 0.9;

/// Frames in time at the ceiling give the target back this much a frame: a
/// cut's tenth comes back over about thirty frames, a quarter second at 120
/// Hz, so a target that is truly too high costs a late frame that often and
/// not every few frames.
const TARGET_SHARE_RECOVERY: f64 = 0.0025;

/// The target never drops below this. A solver under 0.4 of the interval is
/// not what makes a frame late, and a budget cut further would starve it for
/// nothing.
const TARGET_SHARE_FLOOR: f64 = 0.4;

/// How far under the target the steady share has to read before the ceiling
/// probes a quarter step above the fit. At a fixed batch the share spreads
/// from 0.91 to 1.35 of its median on the heavy scene (p10 and p90,
/// 2026-10-05), so a share within this of the target is the measurement's
/// noise, not room.
const CEILING_PROBE_MARGIN: f64 = 0.15;

/// The batch ceiling and the share of the display interval it aims the
/// solver pass at.
///
/// With the cost of a step known the ceiling is what fits: the target share
/// of the interval over the cost, set each frame from the measurement rather
/// than found by overrunning. The late-frame rule of [`frame_step_budget`]
/// stays as the backstop, acting on the target instead of the steps: a late
/// frame the solver is to answer for lowers the target under the share the
/// pass measured, frames in time at the ceiling bring it back. Without a
/// cost, no timestamp queries or a generation too new to have readings, the
/// ceiling follows [`frame_step_budget`] as it always did.
///
/// A pass has a fixed cost on top of its steps and a lightly loaded GPU
/// clocks down, so a step priced in a small batch is dear and the fit it
/// gives is short of what the GPU could do at a larger one; the integer
/// floor on the steps can then hold a small batch for good. While the
/// GPU's own clock shows room under the target the ceiling also probes a
/// quarter step above the fit, and the next readings, at the larger batch,
/// price the step lower. Measured against the old rule under a loaded host
/// (`docs/spikes/funfern-drawn-pacing.md`, "The budget from the measured
/// cost"): the batch spreads over 4 to 7 steps where the old rule's
/// sawtooth spread it over 3 to 8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StepBudget {
    /// The most steps a frame may carry.
    pub(super) ceiling: f64,
    /// The share of the interval the ceiling aims the pass at.
    pub(super) target: f64,
}

impl Default for StepBudget {
    fn default() -> Self {
        Self {
            ceiling: 1.0,
            target: TARGET_SHARE,
        }
    }
}

impl StepBudget {
    /// Moves the budget on from what the last frame cost: its wall time, the
    /// display's cadence, the batch it carried, the solver's steady share
    /// ([`solver_share`]) and the cost of a step ([`step_seconds`]).
    pub(super) fn update(
        &mut self,
        frame_seconds: f64,
        cadence: f64,
        batch: FrameBatch,
        solver: Option<f64>,
        cost: Option<f64>,
    ) {
        if !frame_seconds.is_finite()
            || frame_seconds <= 0.0
            || !cadence.is_finite()
            || cadence <= 0.0
        {
            return;
        }
        let Some(cost) = cost.filter(|cost| cost.is_finite() && *cost > 0.0) else {
            self.ceiling = frame_step_budget(self.ceiling, frame_seconds, cadence, batch, solver);
            return;
        };
        let late = batch.steps > 0 && frame_seconds > cadence * FRAME_BUDGET_TOLERANCE;
        if late {
            // The blame threshold stays put. Frames late for the host's
            // reasons, a fifth of them under a loaded CPU on 2026-10-05, are
            // blamed while the pass fills the interval and stop being blamed
            // once the target has dropped below the threshold, so the target
            // hovers just under it and the solver keeps most of its room. A
            // threshold that followed the target down took it to the floor.
            // The cut goes to under the share the pass measured, not under
            // the target again: the share is a median that trails by several
            // frames, and the late frames of one spell all read the same
            // share, so they land on the same target rather than compounding.
            let blamed = match solver {
                Some(share) if share >= SOLVER_BLAME_SHARE => {
                    self.target = self.target.min(share * TARGET_SHARE_BACKOFF);
                    true
                }
                Some(_) => false,
                None => {
                    self.target *= TARGET_SHARE_BACKOFF;
                    true
                }
            };
            if blamed {
                self.target = self.target.max(TARGET_SHARE_FLOOR);
            }
        } else if batch.ceiling_bound {
            self.target = (self.target + TARGET_SHARE_RECOVERY).min(TARGET_SHARE);
        }
        let fit = self.target * cadence / cost;
        let room = !late
            && batch.ceiling_bound
            && solver.is_some_and(|share| share < self.target - CEILING_PROBE_MARGIN);
        self.ceiling = if room {
            fit.max(self.ceiling + FRAME_BUDGET_RECOVERY)
        } else {
            fit
        }
        .clamp(1.0, MAX_STEPS_PER_FRAME as f64);
    }
}

/// The solver's steady share of the display interval: the median of the
/// latest [`SOLVER_SHARE_WINDOW`] pass durations over the cadence, or nothing
/// when there are too few readings to say.
pub(super) fn solver_share(passes: &[f64], cadence: f64) -> Option<f64> {
    if !cadence.is_finite() || cadence <= 0.0 {
        return None;
    }
    let mut recent: Vec<f64> = passes
        .iter()
        .rev()
        .filter(|pass| pass.is_finite() && **pass >= 0.0)
        .take(SOLVER_SHARE_WINDOW)
        .copied()
        .collect();
    if recent.len() < SOLVER_SHARE_MINIMUM {
        return None;
    }
    recent.sort_by(|left, right| left.total_cmp(right));
    Some(recent[recent.len() / 2] / cadence)
}

/// How many display-only frames the cadence is the median of.
///
/// Half a second at 120 Hz. Long enough that the median is stable to a tenth of
/// a millisecond, short enough to refill while a handoff withholds stepping.
const CADENCE_WINDOW: usize = 60;

/// The largest batch a frame may carry and still be read as timing the display.
///
/// One, not zero, because the budget floors at one step and a running solver
/// would otherwise never offer a reading. One step is the least load the solver
/// can impose while running, so this is the closest honest look at the display
/// available. Two is already too many: on a mesh costing 9 ms a step the pair
/// overflows a refresh period and the display reads as 24.9 ms rather than
/// 16.7.
const CADENCE_QUIET_STEPS: u64 = 1;

/// The frame interval the display is actually achieving, taken from frames the
/// solver was not loading.
///
/// This is measured rather than assumed because the target depends on hardware
/// nobody announces: 60, 120 and 144 Hz all want different budgets, and an
/// unthrottled window wants whatever it can reach.
///
/// Two things make it hard to measure, and an earlier version of this got both
/// wrong by tracking the fastest frame seen. A stall is followed by a very
/// short frame - 99.9 ms then 2.56 ms, in the trace that exposed this - so the
/// fastest frame is noise, not the display: it read 1.3 ms where the truth was
/// 8.32, after which every real frame looked like a threefold overrun and the
/// batch collapsed to one step and stayed there. But the obvious repair, a
/// median of recent frames, fails the other way: once the batch is large enough
/// to slow every frame, the median is the solver's own slowness and the
/// controller settles for it, at 60 fps of a 120 Hz display.
///
/// Both are avoided by choosing *which* frames to measure rather than how to
/// average them. A frame carrying at most [`CADENCE_QUIET_STEPS`] cannot have
/// been slowed by the solver, so its timing is the display's; a median over a
/// window of those rejects the stalls. Such frames are plentiful: every paused
/// frame, every frame a handoff withholds stepping on, and every frame while
/// the budget is still climbing from its floor. If the display genuinely slows,
/// the batch collapses, the window refills from the floor and the estimate
/// follows.
///
/// A frame that lent a cooperative job past the share rule is no reading
/// either ([`FrameLending`]): its lend fills time the thread had idle, and
/// where that tips it past a refresh, its interval is the lend's.
pub(super) struct DisplayCadence {
    quiet: Vec<f64>,
    pending_batch: u64,
    pending_lent: bool,
    seconds: f64,
}

impl DisplayCadence {
    /// Seeded at 60 Hz: the slowest display worth assuming, so nothing is
    /// accused of overrunning before anything has been measured.
    fn new() -> Self {
        Self {
            quiet: Vec::new(),
            pending_batch: 0,
            pending_lent: false,
            seconds: 1.0 / 60.0,
        }
    }

    /// Take this frame's timing as a reading of the display, if the batch this
    /// frame carried was small enough that it cannot be responsible for it.
    ///
    /// The batch is consumed, so a frame that asked for nothing - paused, or
    /// mid-handoff - reads as the display alone, which is what it is.
    pub(super) fn observe(&mut self, frame_seconds: f64) {
        let batch = core::mem::take(&mut self.pending_batch);
        let lent = core::mem::take(&mut self.pending_lent);
        if !frame_seconds.is_finite() || frame_seconds <= 0.0 || batch > CADENCE_QUIET_STEPS || lent
        {
            return;
        }
        if self.quiet.len() == CADENCE_WINDOW {
            self.quiet.remove(0);
        }
        self.quiet.push(frame_seconds);
        let mut sorted = self.quiet.clone();
        sorted.sort_by(|left, right| left.total_cmp(right));
        self.seconds = sorted[sorted.len() / 2];
    }

    /// Record what the frame in progress asked the solver for.
    pub(super) fn record_batch(&mut self, steps: u64) {
        self.pending_batch = self.pending_batch.saturating_add(steps);
    }

    /// Record that the frame whose timing comes next lent past the share rule.
    pub(super) fn record_lent(&mut self) {
        self.pending_lent = true;
    }

    /// The display's frame interval in seconds.
    pub(super) fn seconds(&self) -> f64 {
        self.seconds
    }

    /// What the frame in progress asked the solver for, as recorded.
    #[cfg(test)]
    pub(super) fn pending_batch(&self) -> u64 {
        self.pending_batch
    }
}

/// The batch ceiling for the next frame, given what this one cost.
///
/// Frame rate must not be a function of solver throughput. A frame that cannot
/// advance the simulation as far as the speed setting asks should still ship on
/// time and draw the latest state - at any batch worth pacing the solver has
/// advanced many steps, so there is always a new configuration to show, and the
/// simulated-speed shortfall is the thing that gives. It is already measured
/// and reported.
///
/// Nothing else bounds this. The step count is capped by accumulated simulated
/// time, by `MAX_STEPS_PER_FRAME` and by outstanding encoded lead, but never by
/// how long the batch will take to execute, and the compute shares the frame's
/// queue with drawing. So the batch sets the frame time, and a driven medium -
/// which runs at a tighter step and therefore asks for proportionally more
/// steps a frame - took the display down with it.
///
/// Multiplicative backoff and additive recovery rather than a cost model: it
/// needs no estimate of what a step costs, and it converges on the largest
/// batch that still ships frames at the cadence.
///
/// `solver` is the solver's steady share of the interval, [`solver_share`],
/// or nothing when it is not known. A late frame is only the solver's to
/// answer for when that share reaches [`SOLVER_BLAME_SHARE`]; otherwise the
/// ceiling holds, neither cut nor grown.
fn frame_step_budget(
    budget: f64,
    frame_seconds: f64,
    cadence: f64,
    batch: FrameBatch,
    solver: Option<f64>,
) -> f64 {
    if !frame_seconds.is_finite() || frame_seconds <= 0.0 || !cadence.is_finite() || cadence <= 0.0
    {
        return budget;
    }
    let late = batch.steps > 0 && frame_seconds > cadence * FRAME_BUDGET_TOLERANCE;
    let next = if late {
        if solver.is_none_or(|share| share >= SOLVER_BLAME_SHARE) {
            // Cut what the frame actually ran, not a ceiling it never reached.
            // A ceiling well above the batch in use would take several cuts
            // before it began to bite, and the display waits through every one
            // of them. A frame that ran no steps is not the solver's to answer
            // for, and nor is one the solver was not filling.
            budget.min(batch.steps as f64) * FRAME_BUDGET_BACKOFF
        } else {
            budget
        }
    } else if batch.ceiling_bound {
        budget + FRAME_BUDGET_RECOVERY
    } else {
        // The simulated time the frame had accumulated, not the ceiling, is
        // what limited the batch. More ceiling buys no steps and costs the
        // oscillation described on [`FrameBatch::ceiling_bound`].
        budget
    };
    next.clamp(1.0, MAX_STEPS_PER_FRAME as f64)
}

/// Keeps the host request clock close to the steps the queue has retired. A
/// render thread can otherwise encode small batches faster than an overloaded
/// or background-throttled GPU executes them, accumulating minutes of stale
/// simulation work without ever violating the per-frame batch ceiling.
///
/// `retired` is the queue's count, not the readback clock: the readback lags
/// several frames, and a fence counting against it clamps on latency rather
/// than on work still queued.
pub(super) fn steps_with_gpu_backpressure(retired: u64, requested: u64, proposed: u64) -> u64 {
    let outstanding = requested.saturating_sub(retired);
    proposed.min(MAX_STEPS_PER_FRAME.saturating_sub(outstanding))
}

/// How close the reached rate has to come to the one asked for before the
/// shortfall is worth mentioning.
const SPEED_SHORTFALL_MARGIN: f64 = 0.8;

/// How close a rate reported short has to come back before it stops being.
/// A scene that runs at about the margin wanders across it - 0.056-0.086 of
/// 0.09 at edge 0.04 on the parametric fiber - and with one threshold the row
/// changed eight times in 37 s.
const SPEED_RECOVERED_MARGIN: f64 = 0.9;

/// How fast the held rate gives up a better reading, as a factor per second.
///
/// The windowed measurement dips to about three quarters of the rate asked for
/// whenever a handoff withholds stepping inside its window — measured at every
/// speed, including ones the solver reaches comfortably — so comparing it
/// directly would flash the note at random. Holding the best reading rides over
/// a dip of a second while still letting a real slowdown through in under two.
const SPEED_HOLD_PER_SECOND: f64 = 1.15;

/// The best rate seen lately: instant to a better reading, slow to give one up.
pub(super) fn hold_rate(held: f64, measured: f64, elapsed: f64) -> f64 {
    if !measured.is_finite() || measured < 0.0 {
        return held;
    }
    measured.max(held * SPEED_HOLD_PER_SECOND.powf(-elapsed.clamp(0.0, 1.0)))
}

/// Whether the rate reached falls meaningfully short of `target`, both in
/// simulated seconds per wall second, given whether it read short before.
///
/// A rate goes short under [`SPEED_SHORTFALL_MARGIN`] of the target and stays
/// short until it is back over [`SPEED_RECOVERED_MARGIN`]. Before any steps
/// have been measured nothing is short.
pub(super) fn speed_short(measured: f64, target: f64, was_short: bool) -> bool {
    if !measured.is_finite() || measured <= 0.0 {
        return false;
    }
    let margin = if was_short {
        SPEED_RECOVERED_MARGIN
    } else {
        SPEED_SHORTFALL_MARGIN
    };
    measured < target * margin
}

/// The share of the thread's wait between frames that a cooperative job may
/// take of the next: the share rule. Taking it lengthens the wait's work and
/// shortens the next wait, so where the GPU or the display sets the pace the
/// job settles at a third of the time the thread had free, and a share past
/// one would ring rather than settle. At 60 Hz, in Chrome and natively in Low
/// Power Mode, a preparation's frames on the M1 Max kept the thread busy 7 ms
/// of their 16.7, 4.7 to 4.8 of it lent, and none was late (2026-12-13):
/// what more the frames have to lend is learned ([`FrameLending`]).
const IDLE_SHARE: f64 = 0.5;

/// The most a frame lends a cooperative job. A wait the GPU did not set, a
/// hidden page or a stall, lends no more than the frame before it waited
/// ([`Pacing::frame_lends`]), so this bounds a steady pace alone. It was
/// 50 ms until 2026-11-27, which on CI's SwiftShader without the worker
/// pool, its frames 16 to 33 s apart, held a handoff's stationary flux, about
/// 4 s of solving, to 20 minutes and more: `preparation` ran out of its act's
/// time in Supersede. At 500 ms that solve takes some eight frames.
const LENT_AT_MOST: Duration = Duration::from_millis(500);

/// How many intervals of frames that lent no more than the share rule the
/// learned lend measures against, their median ([`FrameLending`]). After a
/// late frame Chrome's next frames come early, 9 to 14 ms apart at 60 Hz,
/// and the second shortest of seven, read where one of those fell, took the
/// baseline to 12 ms (2026-12-13). The median passes over three of them, or
/// three stalls, and follows a display gone faster or slower within four
/// readings.
const LEND_BASELINE_WINDOW: usize = 7;

/// The readings the frames need before they lend past the share rule.
const LEND_BASELINE_LEAST: usize = 3;

/// The longest baseline the lend learns over, in seconds. Slower frames, a
/// software adapter's seconds apart or a hidden page's, lend by the share
/// rule alone, which was made for them.
const LEND_BASELINE_MOST: f64 = 0.05;

/// One frame in this many lends by the share rule alone while the lend
/// learns, so the baseline goes on being read: a display that could go
/// faster than the lend lets it shows in those frames.
const LEND_PROBE_EVERY: u32 = 8;

/// An interval past this many baselines is a late frame, a refresh missed.
const LEND_LATE: f64 = 1.5;

/// A late frame past this many baselines is a stall or a hidden page rather
/// than a refresh or two the lend missed: the lend backs off, and the margin
/// stays where it was.
const LEND_MISSED_AT_MOST: f64 = 2.5;

/// Readings in time a late frame needs behind it to widen the margin. Where
/// the share rule's own frames are late too, the GPU's doing or the display's,
/// a wider margin would not have kept the frame in time: natively at 120 Hz a
/// handoff's stationary flux ran frames busy 5 to 7 ms on the thread and 15 to
/// 18 ms apart, and widened the margin to 0.5 (2026-12-13).
const LEND_QUIET_READINGS: u32 = 32;

/// How far a frame's lend moves toward leaving its margin idle, as a share of
/// the way. All of it would ring: the lend lengthens the frame's work and
/// shortens the next wait one for one, as the share rule's does.
const LEND_GAIN: f64 = 0.5;

/// What a late frame's lend keeps of what its jobs used.
const LEND_BACKOFF: f64 = 0.5;

/// The share of the baseline the lend leaves the thread idle: where it starts
/// and narrows back to, its widest, how far a late frame widens it and how
/// far a frame in time narrows it. A quarter of 16.7 ms is 4.2, past the
/// longest unit a preparation runs, the outgoing modes' 3.1 to 3.8 ms at
/// 88,000 nodes (2026-12-06). Narrowing a widening takes some 500 frames in
/// time, so a device whose frames carry a cost the thread cannot see, a
/// browser's own work between them, misses a frame that seldom while its
/// margin finds that cost.
const LEND_MARGIN_START: f64 = 0.25;
const LEND_MARGIN_MOST: f64 = 0.5;
const LEND_MARGIN_STEP: f64 = 0.05;
const LEND_MARGIN_RELAX: f64 = 0.0001;

/// What the frames lend the cooperative jobs past the share rule, learned
/// from how the frames keep time rather than from what a display is assumed
/// to do: any refresh, a browser's frames, or the GPU's pace.
///
/// Each frame's interval is measured against the baseline, the median of the
/// last [`LEND_BASELINE_WINDOW`] intervals of frames that lent no more than
/// the share rule, which is what the frames reach without the learned lend.
/// While a frame keeps to it, the next frame's lend moves [`LEND_GAIN`] of
/// the way toward leaving the thread a margin of the baseline idle. A frame
/// the lend made late, past [`LEND_LATE`] baselines, halves the lend and,
/// short of a stall ([`LEND_MISSED_AT_MOST`]) and where the share rule's own
/// frames keep time ([`LEND_QUIET_READINGS`]), widens the margin; frames in
/// time narrow it back. Without the late frame rule a lend past the refresh
/// would read as room, its missed refresh a longer wait. One frame in
/// [`LEND_PROBE_EVERY`] lends by the share rule alone, so the baseline goes
/// on being read while the lend learns.
///
/// The jobs a frame runs share its lend, and each is lent at least what the
/// share rule gives it, so no job is lent less than before. Frames slower
/// than [`LEND_BASELINE_MOST`] lend by the share rule alone.
pub(super) struct FrameLending {
    /// The frame's learned lend, in seconds.
    lend: f64,
    /// The share of the baseline the lend leaves the thread idle.
    margin: f64,
    /// Intervals of frames that lent no more than the share rule, in seconds,
    /// and the baseline they give when it is one to learn over.
    readings: VecDeque<f64>,
    baseline: Option<f64>,
    /// Frames in a row that lent past the share rule, and readings in a row
    /// in time.
    beyond_in_a_row: u32,
    readings_in_time: u32,
    /// Whether this frame lends by the share rule alone, to read the baseline.
    probe: bool,
    /// What this frame's jobs were lent and used, and what the share rule
    /// alone would have lent them, in seconds; whether any was lent past the
    /// share rule, and whether any was lent while the lend learns.
    lent: f64,
    spent: f64,
    shared: f64,
    beyond: bool,
    learning: bool,
}

impl Default for FrameLending {
    fn default() -> Self {
        Self {
            lend: 0.0,
            margin: LEND_MARGIN_START,
            readings: VecDeque::with_capacity(LEND_BASELINE_WINDOW),
            baseline: None,
            beyond_in_a_row: 0,
            readings_in_time: u32::MAX,
            probe: false,
            lent: 0.0,
            spent: 0.0,
            shared: 0.0,
            beyond: false,
            learning: false,
        }
    }
}

impl FrameLending {
    /// What a job is lent where the share rule gives it `rule`: that, or what
    /// is left of the frame's learned lend, whichever is more.
    fn lends(&self, rule: Duration) -> Duration {
        let learned = match self.baseline {
            Some(_) if !self.probe => (self.lend - self.spent).max(0.0),
            _ => 0.0,
        };
        rule.max(Duration::from_secs_f64(learned))
    }

    /// Books a job that ran this frame, lent `lent` where the share rule gave
    /// it `rule`, and spending `spent`.
    fn book(&mut self, rule: Duration, lent: Duration, spent: Duration) {
        self.beyond |= lent > rule;
        self.learning |= self.baseline.is_some() && !self.probe;
        self.lent += lent.as_secs_f64();
        self.spent += spent.as_secs_f64();
        self.shared += rule.as_secs_f64();
    }

    /// Learns from the frame that ended, `interval` seconds after it began and
    /// `idle` after its work did. Whether it lent past the share rule, and so
    /// is no reading of the display.
    fn frame_ended(&mut self, interval: f64, idle: f64) -> bool {
        let beyond = core::mem::take(&mut self.beyond);
        let learning = core::mem::take(&mut self.learning);
        // A job that finished early left some of its lend unused, and a unit
        // that ran past its lend is the margin's to absorb.
        let used = core::mem::take(&mut self.lent).min(core::mem::take(&mut self.spent));
        let shared = core::mem::take(&mut self.shared);
        if learning && let Some(baseline) = self.baseline {
            if interval > LEND_LATE * baseline {
                // A late frame was not the learned lend's doing where the frame
                // lent by the share rule alone, or where its own work would
                // have overrun the baseline had it lent that: in Chrome's
                // plasma mirror density edit every 16th frame carried 12 ms
                // more of the app's own work (2026-12-13).
                let busy_shared = interval - idle - (used - shared).max(0.0);
                if beyond && busy_shared <= baseline {
                    self.lend = used * LEND_BACKOFF;
                    if interval <= LEND_MISSED_AT_MOST * baseline
                        && self.readings_in_time >= LEND_QUIET_READINGS
                    {
                        self.margin = (self.margin + LEND_MARGIN_STEP).min(LEND_MARGIN_MOST);
                    }
                }
            } else {
                self.lend = used + LEND_GAIN * (idle - self.margin * baseline);
                self.margin = (self.margin - LEND_MARGIN_RELAX).max(LEND_MARGIN_START);
            }
            self.lend = self.lend.clamp(0.0, (1.0 - self.margin) * baseline);
        }
        if beyond {
            self.beyond_in_a_row += 1;
        } else {
            self.read(interval);
            self.beyond_in_a_row = 0;
        }
        self.probe = self.beyond_in_a_row + 1 >= LEND_PROBE_EVERY;
        beyond
    }

    /// Takes the interval of a frame that lent no more than the share rule.
    fn read(&mut self, interval: f64) {
        if !interval.is_finite() || interval <= 0.0 {
            return;
        }
        if self.readings.len() == LEND_BASELINE_WINDOW {
            self.readings.pop_front();
        }
        self.readings.push_back(interval);
        self.readings_in_time = match self.baseline {
            Some(baseline) if interval > LEND_LATE * baseline => 0,
            _ => self.readings_in_time.saturating_add(1),
        };
        self.baseline = (self.readings.len() >= LEND_BASELINE_LEAST)
            .then(|| {
                let mut sorted: Vec<f64> = self.readings.iter().copied().collect();
                sorted.sort_by(f64::total_cmp);
                sorted[sorted.len() / 2]
            })
            .filter(|baseline| *baseline <= LEND_BASELINE_MOST);
    }
}

/// How the frames and the solver's steps are paced, and what was measured of
/// them: the batch a frame asks for, the display's cadence, the speed and
/// step rate reached, the frame times, and the thread's waits between frames.
pub(super) struct Pacing {
    /// Simulated time owed to the solver and not yet asked of it; see
    /// [`steps_for_frame`].
    pub(super) accumulator: f64,
    /// Largest solver batch a frame may ask for, so the display is never held
    /// behind one. Starts at the floor rather than the ceiling so the first
    /// frames are readings of the display rather than of the solver.
    /// See [`frame_step_budget`].
    pub(super) step_budget: StepBudget,
    /// What a solver step costs the GPU, from the frame timer, when known.
    pub(super) step_seconds: Option<f64>,
    /// What the previous frame asked the solver for, which is what the batch
    /// ceiling is steered by. See [`FrameBatch`].
    pub(super) last_batch: FrameBatch,
    /// The solver's steady share of the display interval, when the GPU's
    /// clock on its passes is available.
    pub(super) solver_share: Option<f64>,
    /// Frame interval the display is actually reaching, measured rather than
    /// assumed. See [`DisplayCadence`].
    pub(super) display_cadence: DisplayCadence,
    /// Accepted steps a second over the last window.
    pub(super) steps_per_second: f64,
    /// The best simulated-seconds-per-wall-second seen lately, which is what the
    /// shortfall note reads. The raw measurement dips whenever a handoff
    /// withholds stepping inside its window.
    pub(super) speed_reached: f64,
    /// Whether the speed row reads short, which takes a clear recovery to
    /// undo; see [`speed_short`].
    pub(super) speed_short: bool,
    /// The accepted-step total at the previous observation. Ordinary handovers
    /// preserve it; a fresh install may reset it, so every new generation first
    /// establishes a baseline before its increments are counted.
    pub(super) rate_steps: u64,
    /// The generation `rate_steps` was read from.
    pub(super) rate_generation: u64,
    /// Steps banked since the window opened, across however many generations.
    pub(super) rate_window_steps: u64,
    pub(super) rate_started: Instant,
    /// Wall-clock seconds since the previous frame, which is what the exposures
    /// release against so they behave the same at any frame rate.
    pub(super) frame_delta: f32,
    /// The frame time in milliseconds, smoothed, and its recent history for
    /// the diagnostics.
    pub(super) frame_ms: f32,
    pub(super) frame_history: VecDeque<f32>,
    /// When the last frame's work on this thread ended, and how long the
    /// thread then waited before this frame's began, and before the last
    /// one's: what the cooperative jobs may borrow
    /// ([`Pacing::frame_lends`]).
    pub(super) frame_work_ended: Option<Instant>,
    pub(super) frame_idle: Duration,
    pub(super) previous_frame_idle: Duration,
    /// When this frame began, and what the frames lend past the share rule.
    pub(super) frame_began: Option<Instant>,
    pub(super) lending: FrameLending,
}

impl Default for Pacing {
    fn default() -> Self {
        Self {
            accumulator: 0.0,
            step_budget: StepBudget::default(),
            step_seconds: None,
            last_batch: FrameBatch::default(),
            solver_share: None,
            display_cadence: DisplayCadence::new(),
            steps_per_second: 0.0,
            speed_reached: 0.0,
            speed_short: false,
            rate_steps: 0,
            rate_generation: 0,
            rate_window_steps: 0,
            rate_started: Instant::now(),
            frame_delta: 0.0,
            frame_ms: 16.0,
            frame_history: VecDeque::with_capacity(FRAME_HISTORY),
            frame_work_ended: None,
            frame_idle: Duration::ZERO,
            previous_frame_idle: Duration::ZERO,
            frame_began: None,
            lending: FrameLending::default(),
        }
    }
}

impl Pacing {
    /// Marks the frame's start: how long the thread waited since the last
    /// frame's work ended, and kept, how long it waited before that. The last
    /// frame's interval and wait teach the lend, and one that lent past the
    /// share rule is no reading of the display: its lend may have slowed it.
    pub(super) fn begin_frame(&mut self) {
        let now = Instant::now();
        let idle = self
            .frame_work_ended
            .map_or(Duration::ZERO, |ended| now.saturating_duration_since(ended));
        let interval = self
            .frame_began
            .replace(now)
            .map(|began| now.saturating_duration_since(began));
        self.frame_began_after(interval, idle);
    }

    /// A frame's start, `interval` after the last one's, if there was one,
    /// and `idle` after its work ended.
    fn frame_began_after(&mut self, interval: Option<Duration>, idle: Duration) {
        self.previous_frame_idle = self.frame_idle;
        self.frame_idle = idle;
        if let Some(interval) = interval
            && self
                .lending
                .frame_ended(interval.as_secs_f64(), idle.as_secs_f64())
        {
            self.display_cadence.record_lent();
        }
    }

    /// Marks the end of the frame's work on this thread.
    pub(super) fn end_frame_work(&mut self) {
        self.frame_work_ended = Some(Instant::now());
    }

    /// The share rule's lend to a cooperative job whose own budget is
    /// `floor`: that, or [`IDLE_SHARE`] of the time the thread waited before
    /// the frame began or before the last one, whichever is shorter, up to
    /// [`LENT_AT_MOST`]. Where the frames wait on the GPU, the thread's work
    /// takes none of their time. On SwiftShader, without the worker pool, a
    /// frame kept the main thread busy about 10 ms and came seconds after the
    /// last, and a handoff's stationary flux on 70,000 nodes, about 2,000
    /// frames of its 2 ms, took hours (2026-11-15). The shorter of two waits
    /// is a pace the frames keep: one long wait after a short one, a hidden
    /// page or a stall, lends what the short one did. At 60 frames a second
    /// the waits lend about what the floors do.
    fn share_rule(&self, floor: Duration) -> Duration {
        let steady = self.frame_idle.min(self.previous_frame_idle);
        floor.max(steady.mul_f64(IDLE_SHARE).min(LENT_AT_MOST))
    }

    /// What this frame lends a cooperative job whose own budget is `floor`:
    /// what the share rule gives it ([`Pacing::share_rule`]), or what is left
    /// of the frame's learned lend, which the jobs a frame runs share
    /// ([`FrameLending`]), whichever is more.
    pub(super) fn frame_lends(&self, floor: Duration) -> Duration {
        self.lending.lends(self.share_rule(floor))
    }

    /// Books a cooperative job that ran this frame, lent against `floor`, and
    /// what it spent. Called once the job's slice ends, before another job is
    /// lent, so that the lend is the one the job had.
    pub(super) fn frame_spent(&mut self, floor: Duration, spent: Duration) {
        let rule = self.share_rule(floor);
        let lent = self.lending.lends(rule);
        self.lending.book(rule, lent, spent);
    }

    pub(super) fn accumulate_step_rate(&mut self, generation: u64, completed: u64, elapsed: f64) {
        if self.rate_generation != generation {
            self.rate_generation = generation;
            self.rate_steps = completed;
        } else {
            self.rate_window_steps += completed.saturating_sub(self.rate_steps);
            self.rate_steps = completed;
        }
        if elapsed >= STEP_RATE_WINDOW {
            self.steps_per_second = self.rate_window_steps as f64 / elapsed;
            self.rate_window_steps = 0;
            self.rate_started = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OVERHEAD: f64 = 2.5e-3;

    /// A frame under vsync, driven by frame times this app actually measured.
    ///
    /// Presentation waits for a refresh boundary, so work that overflows a
    /// period is paid for a whole period at a time; but the renderer runs a
    /// frame behind the app, so an isolated spike is absorbed and only a
    /// sustained overrun costs frames. That is the `carry` below - overflow is
    /// banked and spends a period whenever it has earned one. On top of it the
    /// display has a spread of its own, which is what
    /// `measured-frame-deltas.txt` holds.
    ///
    /// An earlier version of this test modelled the frame as a smooth
    /// `overhead + steps x cost`, and that model cannot express either defect
    /// below: with no granularity, probing for the edge looks free, and with no
    /// jitter a cadence estimate cannot be fooled. Both shipped.
    struct Display {
        refresh: f64,
        jitter: Vec<f64>,
        next: usize,
        carry: f64,
    }

    impl Display {
        /// The measured spread, re-centred on `refresh`. The samples are from a
        /// 120 Hz panel; using them at another refresh rate assumes the spread
        /// is the compositor's rather than the panel's, which is what its shape
        /// - a stall and a short frame in pairs - suggests.
        fn measured(refresh: f64) -> Self {
            let samples: Vec<f64> = include_str!("measured-frame-deltas.txt")
                .lines()
                .filter(|line| !line.starts_with('#'))
                .map(|line| line.trim().parse::<f64>().expect("frame delta") * 1.0e-3)
                .collect();
            let mut sorted = samples.clone();
            sorted.sort_by(|left, right| left.total_cmp(right));
            let median = sorted[sorted.len() / 2];
            Self {
                refresh,
                jitter: samples.iter().map(|sample| sample - median).collect(),
                next: 0,
                carry: 0.0,
            }
        }

        /// How long the frame carrying `work` seconds of solver batch takes.
        fn present(&mut self, work: f64) -> f64 {
            self.carry += (work - self.refresh).max(0.0);
            let extra = (self.carry / self.refresh).floor();
            self.carry -= extra * self.refresh;
            let jitter = self.jitter[self.next % self.jitter.len()];
            self.next += 1;
            ((1.0 + extra) * self.refresh + jitter).max(1.0e-3)
        }
    }

    /// What four seconds of paced frames came to.
    struct Paced {
        /// Frames a second.
        fps: f64,
        /// Simulated seconds a wall second, over the whole run.
        speed: f64,
        /// Steps a frame, averaged.
        per_frame: f64,
        /// How unevenly the simulated clock ran, as the relative spread of
        /// simulated seconds per wall second over eight-frame windows.
        ///
        /// This is the one the eye reads. A run can hold its frame rate and
        /// deliver the requested speed on average while still visibly speeding
        /// up and slowing down, which is exactly what was reported.
        wobble: f64,
    }

    /// Frames a pass's reading takes to reach the controller in the app: the
    /// ring maps it a frame later and the main world sees it the frame after.
    const READING_LAG: usize = 3;

    /// Four seconds of paced frames after a second of warm-up.
    fn paced(display: &mut Display, time_step: f64, per_step: f64, budgeted: bool) -> Paced {
        let mut accumulator = 0.0;
        let mut cadence = DisplayCadence::new();
        let mut budget = StepBudget::default();
        let mut frame = display.refresh;
        let mut asked = FrameBatch::default();
        let mut run: Vec<(u64, f64)> = Vec::new();
        // The solver pass each frame carried and its steps, as the GPU timer
        // would report them.
        let mut passes: Vec<(f64, u64)> = Vec::new();
        let (mut frames, mut steps, mut elapsed, mut warm) = (0u32, 0u64, 0.0, 0.0);
        while elapsed < 4.0 {
            cadence.observe(frame);
            if budgeted {
                let known = &passes[..passes.len().saturating_sub(READING_LAG)];
                let times: Vec<f64> = known.iter().map(|(pass, _)| *pass).collect();
                let solver = solver_share(&times, cadence.seconds());
                let cost = step_seconds(known);
                budget.update(frame, cadence.seconds(), asked, solver, cost);
            }
            asked = steps_for_frame(
                &mut accumulator,
                frame,
                1.0,
                time_step,
                if budgeted {
                    budget.ceiling
                } else {
                    MAX_STEPS_PER_FRAME as f64
                },
            );
            cadence.record_batch(asked.steps);
            passes.push((asked.steps as f64 * per_step, asked.steps));
            frame = display.present(OVERHEAD + asked.steps as f64 * per_step);
            if warm < 1.0 {
                warm += frame;
                continue;
            }
            elapsed += frame;
            frames += 1;
            steps += asked.steps;
            run.push((asked.steps, frame));
        }

        // The simulated clock's rate over each eight-frame window - about a
        // fifteenth of a second, which is roughly what the eye integrates.
        const WINDOW: usize = 8;
        let rates: Vec<f64> = run
            .windows(WINDOW)
            .map(|window| {
                let advanced = window.iter().map(|(steps, _)| *steps).sum::<u64>() as f64;
                let wall = window.iter().map(|(_, frame)| *frame).sum::<f64>();
                advanced * time_step / wall
            })
            .collect();
        let mean = rates.iter().sum::<f64>() / rates.len().max(1) as f64;
        let variance =
            rates.iter().map(|rate| (rate - mean).powi(2)).sum::<f64>() / rates.len().max(1) as f64;

        Paced {
            fps: f64::from(frames) / elapsed,
            speed: steps as f64 * time_step / elapsed,
            per_frame: steps as f64 / f64::from(frames).max(1.0),
            wobble: variance.sqrt() / mean.max(f64::MIN_POSITIVE),
        }
    }

    /// The first reported defect: selecting a driven material took the frame
    /// rate from 120 to 65. A driven generation runs at a tighter step, so at
    /// the same requested speed it asks for proportionally more steps a frame,
    /// and the batch shares the frame's queue with drawing. Nothing bounded the
    /// batch by what it would cost, so the solver set the frame time.
    ///
    /// From the reported numbers: 8827 dofs, `dt` 1.34e-3 linear against
    /// 6.27e-4 driven, 0.93 ms a step fitted to both operating points.
    #[test]
    fn a_driven_step_does_not_take_the_display_down_with_it() {
        let refresh = 1.0 / 120.0;

        // Unbudgeted and linear, the step is loose enough that the batch fits:
        // 110 fps and 739 steps a second here against 120 and 750 reported.
        let linear = paced(&mut Display::measured(refresh), 1.34e-3, 0.93e-3, false);
        assert!(
            linear.fps > 105.0,
            "linear was not display-bound: {}",
            linear.fps
        );
        assert!(
            linear.speed > 0.9,
            "linear did not keep up: {}",
            linear.speed
        );

        // Unbudgeted and driven, the reported regression. It lands below the
        // reported 65 fps because nothing here models the GPU backpressure that
        // caps outstanding lead; the direction and the cause are the point.
        let unbudgeted = paced(&mut Display::measured(refresh), 6.27e-4, 0.93e-3, false);
        assert!(
            unbudgeted.fps < 80.0,
            "the reported drop did not reproduce: {}",
            unbudgeted.fps
        );

        // Budgeted, the display is served and the shortfall is what gives.
        let driven = paced(&mut Display::measured(refresh), 6.27e-4, 0.93e-3, true);
        assert!(
            driven.fps > 110.0,
            "the display is still held behind the solver: {}",
            driven.fps
        );
        assert!(
            driven.speed > 0.3,
            "the solver barely advanced: {}",
            driven.speed
        );
        // And it stays a simulation: several steps between one frame and the
        // next, so every frame has a new configuration to draw.
        assert!(
            driven.per_frame > 2.0,
            "the batch collapsed to a step a frame: {}",
            driven.per_frame
        );
    }

    /// How evenly the simulated clock runs, which is not the same question as
    /// whether the frame rate holds or whether the requested speed is reached
    /// on average. A run can do both and still visibly speed up and slow down.
    ///
    /// Whenever the ceiling is the constraint the batch is the ceiling, so
    /// whatever the controller does to the ceiling lands directly in the
    /// animation's clock, against about 1 % for a pacer with no ceiling at all
    /// on the same frames. These bounds are a ratchet on what is currently
    /// reached - 4.0 % with room to spare and 4.9 % without - not a statement
    /// that this is good enough. They were 18.3 % and 16.6 % while every late
    /// frame cut the batch; 3.8 % and 10.9 % once [`SOLVER_BLAME_SHARE`] kept
    /// the display's own late frames from cutting; and without room to spare
    /// the [`StepBudget`] set from the measured cost holds the batch at seven
    /// steps a frame where the old rule's sawtooth transmitted
    /// [`FRAME_BUDGET_BACKOFF`] into the clock.
    #[test]
    fn the_simulated_clock_runs_evenly_in_both_regimes() {
        let refresh = 1.0 / 120.0;

        // Headroom: a step cheap enough that the ceiling sits above demand.
        let easy = paced(&mut Display::measured(refresh), 8.13e-4, 0.4e-3, true);
        assert!(easy.fps > 110.0, "{}", easy.fps);
        assert!(
            easy.speed > 0.9,
            "it did not reach the requested rate: {}",
            easy.speed
        );
        assert!(
            easy.wobble < 0.06,
            "the simulated clock got less even with room to spare: {:.1} %",
            easy.wobble * 100.0
        );

        // And where the solver cannot keep up, falling behind should look like
        // slow motion rather than stutter: a lower rate, but no less even.
        let hard = paced(&mut Display::measured(refresh), 8.13e-4, 0.8e-3, true);
        assert!(hard.fps > 105.0, "{}", hard.fps);
        assert!(
            hard.speed < 0.95,
            "this operating point is meant to fall short: {}",
            hard.speed
        );
        assert!(
            hard.wobble < 0.08,
            "falling behind got stuttery rather than slow: {:.1} %",
            hard.wobble * 100.0
        );
    }

    /// The second reported defect, and the reason the cadence is measured only
    /// from frames the solver was not loading. Tracking the fastest frame seen
    /// latches onto the short frame that follows a stall - 99.9 ms then 2.56 ms
    /// in the trace that exposed this - after which every real frame reads as a
    /// threefold overrun. Measured in the app: the estimate sat at 2.56 ms
    /// against a true 8.32, and 2638 of 2670 frames carried a batch of exactly
    /// one step. The frame rate held; the simulation ran at a tenth of the
    /// speed asked for, which is how it was reported.
    #[test]
    fn the_cadence_is_not_fooled_by_the_frame_that_follows_a_stall() {
        let refresh = 1.0 / 120.0;
        let mut display = Display::measured(refresh);
        let mut cadence = DisplayCadence::new();
        let mut fastest = f64::INFINITY;
        for _ in 0..600 {
            let frame = display.present(OVERHEAD);
            cadence.observe(frame);
            fastest = fastest.min(frame);
        }
        assert!(
            fastest < refresh * 0.6,
            "the recorded trace has no stall recovery in it to be fooled by: {fastest}"
        );
        assert!(
            (cadence.seconds() - refresh).abs() < refresh * 0.05,
            "the cadence is not the refresh period: {} ms",
            cadence.seconds() * 1.0e3
        );
    }

    /// The mirror of it: a solver slow enough to hold every frame must not have
    /// its own slowness taken for the display's, which is how a plain median of
    /// recent frames fails - it settles for 60 fps of a 120 Hz panel.
    #[test]
    fn a_loaded_frame_is_not_a_reading_of_the_display() {
        let mut cadence = DisplayCadence::new();
        for _ in 0..120 {
            cadence.record_batch(40);
            cadence.observe(1.0 / 15.0);
        }
        assert_eq!(
            cadence.seconds(),
            1.0 / 60.0,
            "a slow batch redefined what the display can do"
        );

        // A frame that asked for nothing is the display alone.
        for _ in 0..120 {
            cadence.observe(1.0 / 144.0);
        }
        assert!((cadence.seconds() - 1.0 / 144.0).abs() < 1.0e-12);

        // So is one carrying the single step the budget floors at.
        for _ in 0..120 {
            cadence.record_batch(1);
            cadence.observe(1.0 / 120.0);
        }
        assert!((cadence.seconds() - 1.0 / 120.0).abs() < 1.0e-12);

        // Nonsense leaves the reading alone.
        cadence.observe(f64::NAN);
        cadence.observe(-1.0);
        cadence.observe(0.0);
        assert!((cadence.seconds() - 1.0 / 120.0).abs() < 1.0e-12);
    }

    /// A slower display is believed rather than accused of overrunning a faster
    /// one, which is the failure the fixed estimate had to avoid.
    #[test]
    fn a_slower_display_is_believed_rather_than_accused() {
        let slow = paced(&mut Display::measured(1.0 / 60.0), 6.27e-4, 0.93e-3, true);
        assert!(
            slow.fps > 55.0,
            "a 60 Hz display did not hold its own rate: {}",
            slow.fps
        );
        assert!(
            slow.per_frame > 4.0,
            "the batch collapsed on a slower display: {}",
            slow.per_frame
        );
    }

    /// The budget is an outcome, not a guess: an overrunning frame cuts it and
    /// frames inside the cadence give it back.
    #[test]
    fn the_batch_ceiling_follows_what_frames_actually_cost() {
        let cadence = 1.0 / 120.0;
        let budget = MAX_STEPS_PER_FRAME as f64;
        let pressing = |steps| FrameBatch {
            steps,
            ceiling_bound: true,
        };

        let overran = frame_step_budget(budget, cadence * 2.0, cadence, pressing(64), None);
        assert!(overran < budget, "an overrunning frame kept its batch");
        let recovered = frame_step_budget(overran, cadence, cadence, pressing(48), None);
        assert!(recovered > overran, "a cheap frame did not give any back");

        // It bottoms out at one rather than at zero: a solver that cannot fit
        // a step inside a frame still advances, one step at a time.
        let mut starved = budget;
        for _ in 0..200 {
            starved = frame_step_budget(starved, cadence * 10.0, cadence, pressing(64), None);
        }
        assert_eq!(starved, 1.0);

        // And it climbs back to the ceiling rather than staying shy of it.
        let mut recovering = starved;
        for _ in 0..300 {
            recovering = frame_step_budget(recovering, cadence * 0.5, cadence, pressing(64), None);
        }
        assert_eq!(recovering, MAX_STEPS_PER_FRAME as f64);

        // A frame just inside the tolerance is not held responsible.
        assert!(frame_step_budget(budget, cadence * 1.02, cadence, pressing(64), None) >= budget);

        // Nonsense leaves it alone.
        assert_eq!(
            frame_step_budget(budget, f64::NAN, cadence, pressing(64), None),
            budget
        );
        assert_eq!(
            frame_step_budget(budget, cadence, 0.0, pressing(64), None),
            budget
        );
    }

    /// The reported oscillation: with room to spare the batch is decided by the
    /// simulated time a frame accumulated, not by the ceiling, and a ceiling
    /// nothing is pressing against must stop climbing. Left to climb it banks a
    /// catch-up burst that one late frame then spends all at once, which
    /// overruns, takes the cut, starves the frames after it and bursts again -
    /// measured at a threefold swing in the simulated rate every 0.57 s.
    #[test]
    fn a_ceiling_nothing_is_pressing_against_stops_climbing() {
        let cadence = 1.0 / 120.0;
        let slack = FrameBatch {
            steps: 11,
            ceiling_bound: false,
        };
        let mut budget = 15.0;
        for _ in 0..600 {
            budget = frame_step_budget(budget, cadence, cadence, slack, None);
        }
        assert_eq!(
            budget, 15.0,
            "the ceiling climbed with nothing asking for it"
        );

        // A frame that is pressing on it still moves it.
        let pressed = frame_step_budget(
            budget,
            cadence,
            cadence,
            FrameBatch {
                steps: 15,
                ceiling_bound: true,
            },
            None,
        );
        assert!(pressed > budget);
    }

    /// An overrun is answered by cutting the batch that actually ran. Cutting a
    /// ceiling the batch never reached would take several frames to bite, and
    /// the display waits through all of them.
    #[test]
    fn an_overrun_cuts_the_batch_that_ran_not_the_ceiling_above_it() {
        let cadence = 1.0 / 120.0;
        let cut = frame_step_budget(
            60.0,
            cadence * 2.0,
            cadence,
            FrameBatch {
                steps: 12,
                ceiling_bound: false,
            },
            None,
        );
        assert!(
            cut < 12.0,
            "the cut did not reach the batch that overran: {cut}"
        );

        // A frame that ran nothing is not the solver's to answer for.
        assert_eq!(
            frame_step_budget(60.0, cadence * 4.0, cadence, FrameBatch::default(), None),
            60.0
        );
    }

    /// A late frame is the solver's to answer for only when the solver was
    /// filling the frames: a solver at a quarter of the interval did not make
    /// one twice as long, and cutting it costs a third of a second at half
    /// speed for nothing. Without readings every late frame is the solver's,
    /// as it always was.
    #[test]
    fn a_late_frame_the_solver_was_not_filling_is_not_its_to_answer_for() {
        let cadence = 1.0 / 60.0;
        let pressing = FrameBatch {
            steps: 12,
            ceiling_bound: true,
        };
        let held = frame_step_budget(20.0, cadence * 2.0, cadence, pressing, Some(0.28));
        assert_eq!(held, 20.0, "a light solver was cut for a late frame");
        // Held, not grown: a late frame is no evidence of room.
        let blamed = frame_step_budget(20.0, cadence * 2.0, cadence, pressing, Some(1.05));
        assert!(
            blamed < 12.0,
            "a solver filling the frame was not cut: {blamed}"
        );
        let edge = frame_step_budget(
            20.0,
            cadence * 2.0,
            cadence,
            pressing,
            Some(SOLVER_BLAME_SHARE),
        );
        assert_eq!(edge, blamed, "the threshold is inclusive");
        assert_eq!(
            frame_step_budget(20.0, cadence * 2.0, cadence, pressing, None),
            blamed,
            "an unknown share was not treated as the solver's"
        );
        // A frame in time grows the ceiling whatever the share.
        assert!(frame_step_budget(20.0, cadence, cadence, pressing, Some(0.28)) > 20.0);
    }

    /// With the cost of a step known the ceiling is what fits, set from the
    /// measurement rather than found by overrunning: the target share of the
    /// interval over the cost, following the cost down and back up at once.
    /// Only while the GPU's own clock shows room well under the target does
    /// it probe above the fit, so a small batch on a clocked-down GPU is not
    /// held for good; at the fit it stays put.
    #[test]
    fn the_ceiling_is_what_fits_at_the_measured_cost() {
        let cadence = 1.0 / 120.0;
        let pressing = FrameBatch {
            steps: 6,
            ceiling_bound: true,
        };
        let fit = |target: f64, cost: f64| target * cadence / cost;
        let mut budget = StepBudget::default();
        // From a fresh scene's ceiling of one straight to the fit, probing
        // past it while the share reads well under the target.
        budget.update(cadence, cadence, pressing, Some(0.2), Some(1.0e-3));
        let target = budget.target;
        assert!(
            (budget.ceiling - fit(target, 1.0e-3)).abs() < 1.0e-9,
            "{}",
            budget.ceiling
        );
        // At the fit with the share at the target, a frame in time leaves it.
        let at_fit = budget.ceiling;
        budget.update(cadence, cadence, pressing, Some(0.8), Some(1.0e-3));
        assert!((budget.ceiling - fit(budget.target, 1.0e-3)).abs() < 1.0e-9);
        assert!(
            (budget.ceiling - at_fit).abs() < 1.0e-3,
            "{}",
            budget.ceiling
        );
        // The GPU slows: the ceiling halves on the next reading, and climbs
        // straight back when it recovers, with no ramp to wait through.
        budget.update(cadence, cadence, pressing, Some(0.8), Some(2.0e-3));
        assert!((budget.ceiling - fit(budget.target, 2.0e-3)).abs() < 1.0e-9);
        budget.update(cadence, cadence, pressing, Some(0.8), Some(1.0e-3));
        assert!((budget.ceiling - fit(budget.target, 1.0e-3)).abs() < 1.0e-9);
        // The trap: a small batch prices a step dear and the fit lands on
        // the same batch; the share, well under the target, says the GPU has
        // room, so the ceiling probes above the fit.
        let dear = 2.6e-3;
        let mut trapped = StepBudget {
            ceiling: fit(TARGET_SHARE, dear),
            target: TARGET_SHARE,
        };
        let small = FrameBatch {
            steps: 2,
            ceiling_bound: true,
        };
        trapped.update(cadence, cadence, small, Some(0.6), Some(dear));
        assert!(
            (trapped.ceiling - (fit(TARGET_SHARE, dear) + FRAME_BUDGET_RECOVERY)).abs() < 1.0e-9,
            "{}",
            trapped.ceiling
        );
        // With the share at the target it would have stayed at the fit.
        let mut settled = StepBudget {
            ceiling: fit(TARGET_SHARE, dear),
            target: TARGET_SHARE,
        };
        settled.update(cadence, cadence, small, Some(0.8), Some(dear));
        assert!((settled.ceiling - fit(TARGET_SHARE, dear)).abs() < 1.0e-9);
        // Bounded as the ceiling always was.
        let mut wide = StepBudget::default();
        wide.update(cadence, cadence, pressing, Some(0.8), Some(1.0e-6));
        assert_eq!(wide.ceiling, MAX_STEPS_PER_FRAME as f64);
        wide.update(cadence, cadence, pressing, Some(0.8), Some(1.0));
        assert_eq!(wide.ceiling, 1.0);
    }

    /// Without a cost the ceiling follows the late-frame rule from where it
    /// stands, and the target is left alone.
    #[test]
    fn without_a_cost_the_ceiling_follows_the_late_frame_rule() {
        let cadence = 1.0 / 120.0;
        let pressing = FrameBatch {
            steps: 6,
            ceiling_bound: true,
        };
        let mut budget = StepBudget {
            ceiling: 10.0,
            target: TARGET_SHARE,
        };
        budget.update(cadence, cadence, pressing, None, None);
        assert_eq!(budget.ceiling, 10.0 + FRAME_BUDGET_RECOVERY);
        budget.update(cadence * 2.0, cadence, pressing, None, None);
        assert_eq!(budget.ceiling, 6.0 * FRAME_BUDGET_BACKOFF);
        assert_eq!(budget.target, TARGET_SHARE);
        // Nonsense leaves both alone.
        budget.update(f64::NAN, cadence, pressing, None, Some(1.0e-3));
        assert_eq!(budget.ceiling, 6.0 * FRAME_BUDGET_BACKOFF);
    }

    /// A late frame the solver is to answer for lowers the target rather than
    /// the steps; one at a share below the blame threshold leaves it, so
    /// frames late for the host's reasons can take the target no further than
    /// just under the threshold; frames in time at the ceiling bring it back,
    /// to the nominal and no further; a slack frame says nothing; and the
    /// target never drops below its floor.
    #[test]
    fn a_blamed_late_frame_lowers_the_target_and_frames_in_time_restore_it() {
        let cadence = 1.0 / 120.0;
        let cost = 1.0e-3;
        let pressing = FrameBatch {
            steps: 6,
            ceiling_bound: true,
        };
        let mut budget = StepBudget::default();
        budget.update(cadence * 2.0, cadence, pressing, Some(0.3), Some(cost));
        assert_eq!(budget.target, TARGET_SHARE, "a light solver was blamed");
        budget.update(cadence * 2.0, cadence, pressing, Some(0.8), Some(cost));
        let lowered = budget.target;
        assert!((lowered - 0.8 * TARGET_SHARE_BACKOFF).abs() < 1.0e-12);
        assert!((budget.ceiling - lowered * cadence / cost).abs() < 1.0e-9);
        // The share trails: more late frames on the same reading land on the
        // same target rather than compounding.
        for _ in 0..5 {
            budget.update(cadence * 2.0, cadence, pressing, Some(0.8), Some(cost));
        }
        assert_eq!(budget.target, lowered, "the cuts compounded");
        // Below the blame share now: a late frame at that share is not the
        // solver's, and the target holds there however many come.
        assert!(lowered < SOLVER_BLAME_SHARE);
        for _ in 0..50 {
            budget.update(cadence * 2.0, cadence, pressing, Some(lowered), Some(cost));
        }
        assert_eq!(budget.target, lowered, "the blame followed the target down");
        let cut = budget.target;
        for _ in 0..400 {
            budget.update(cadence, cadence, pressing, Some(0.7), Some(cost));
        }
        assert!(budget.target > cut);
        assert_eq!(budget.target, TARGET_SHARE, "overshot the nominal");
        budget.update(cadence * 2.0, cadence, pressing, Some(0.8), Some(cost));
        let cut = budget.target;
        let slack = FrameBatch {
            steps: 3,
            ceiling_bound: false,
        };
        budget.update(cadence, cadence, slack, Some(0.3), Some(cost));
        assert_eq!(budget.target, cut, "a slack frame is not evidence of room");
        for _ in 0..200 {
            budget.update(cadence * 2.0, cadence, pressing, None, Some(cost));
        }
        assert_eq!(budget.target, TARGET_SHARE_FLOOR);
    }

    /// The cost of a step is the median over the latest six passes of each
    /// pass's time over its steps; a pass that ran none says nothing about
    /// it, and too few readings say nothing at all.
    #[test]
    fn the_step_cost_is_the_median_over_recent_passes() {
        assert_eq!(step_seconds(&[]), None);
        assert_eq!(step_seconds(&[(1.0e-3, 1), (2.0e-3, 2)]), None);
        let cost = step_seconds(&[(5.0e-3, 0), (1.0e-3, 1), (4.0e-3, 2), (9.0e-3, 3)]).unwrap();
        assert!((cost - 2.0e-3).abs() < 1.0e-12, "{cost}");
        let mut passes = vec![(10.0e-3, 1); 6];
        passes.extend(std::iter::repeat_n((1.0e-3, 1), 6));
        let recent = step_seconds(&passes).unwrap();
        assert!(
            (recent - 1.0e-3).abs() < 1.0e-12,
            "an old slow spell lingered: {recent}"
        );
    }

    /// The steady share is the median of the latest six passes, which one
    /// slow pass in a stalled frame does not move; too few readings say
    /// nothing.
    #[test]
    fn the_solver_share_is_the_median_of_recent_passes() {
        let cadence = 1.0 / 60.0;
        let quarter = cadence / 4.0;
        assert_eq!(solver_share(&[], cadence), None);
        assert_eq!(solver_share(&[quarter, quarter], cadence), None);
        let steady = solver_share(&[quarter; 8], cadence).unwrap();
        assert!((steady - 0.25).abs() < 1.0e-12, "{steady}");
        // One stalled pass among the latest six, and an old heavy one outside
        // them, leave the reading where it was.
        let mut passes = vec![cadence * 3.0, cadence * 3.0, cadence * 3.0];
        passes.extend([quarter, quarter, cadence * 2.0, quarter, quarter, quarter]);
        let spiked = solver_share(&passes, cadence).unwrap();
        assert!((spiked - 0.25).abs() < 1.0e-12, "{spiked}");
        // Whereas a solver that has grown heavier moves it within the window.
        let heavier = solver_share(
            &[quarter, quarter, cadence, cadence, cadence, cadence],
            cadence,
        )
        .unwrap();
        assert!((heavier - 1.0).abs() < 1.0e-12, "{heavier}");
        assert_eq!(solver_share(&[quarter; 8], 0.0), None);
        assert_eq!(solver_share(&[f64::NAN, quarter, quarter], cadence), None);
    }

    /// Backlog is held only up to what a frame may spend. Holding a full ceiling
    /// of it while the budget is small would saturate every following frame
    /// trying to catch up, which is the opposite of the contract.
    #[test]
    fn a_small_budget_does_not_queue_a_backlog_it_will_never_spend() {
        let step = 1.0e-3;
        let mut accumulator = 0.0;
        for _ in 0..100 {
            steps_for_frame(&mut accumulator, 1.0, 8.0, step, 4.0);
        }
        assert!(
            accumulator <= 4.0 * step + 1.0e-12,
            "backlog beyond the budget: {accumulator}"
        );
    }

    /// Below a ceiling of `recommended / PACING_FRAME_SECONDS`, pacing by step
    /// count alone leaves whole frames without one. The step shrinks there
    /// instead — always downward, since the mesh's figure is a stability limit.
    #[test]
    fn a_low_ceiling_shrinks_the_step_rather_than_skipping_frames() {
        // The GRIN rod's step at the default mesh, whose threshold is most of
        // the slider.
        let recommended = 6.6e-3;
        let threshold = recommended / PACING_FRAME_SECONDS;
        assert!(
            (0.7..0.85).contains(&threshold),
            "threshold moved: {threshold}"
        );

        // At and above it the mesh keeps its own step, as the device runs
        // it, and the count does the work.
        let device = device_time_step(recommended);
        assert!(device <= recommended && recommended - device < 1.0e-7 * recommended);
        assert_eq!(paced_time_step(recommended, 1.0), device);
        assert_eq!(paced_time_step(recommended, 2.0), device);
        assert!(
            paced_time_step(recommended, 1.0e6) <= recommended,
            "went above the limit"
        );

        // Below it the step follows the ceiling down.
        assert_eq!(
            paced_time_step(recommended, 0.1),
            device_time_step(PACING_FRAME_SECONDS * 0.1)
        );
        assert_eq!(
            paced_time_step(recommended, 0.02),
            device_time_step(PACING_FRAME_SECONDS * 0.02)
        );

        // Nonsense leaves the mesh's own step alone.
        assert_eq!(paced_time_step(recommended, 0.0), device);
        assert_eq!(paced_time_step(recommended, f64::NAN), device);
        assert_eq!(paced_time_step(recommended, -1.0), device);
    }

    /// What the cap is for: a frame's budget buys at least one step at every
    /// ceiling, on coarse meshes and fine. Without it a coarse mesh leaves half
    /// the frames unadvanced below 0.8x and the picture judders.
    #[test]
    fn a_frame_advances_at_every_ceiling() {
        for recommended in [6.6e-3, 8.9e-4, 6.2e-4] {
            for speed in [2.0, 1.0, 0.5, 0.2, 0.05, 0.02] {
                let step = paced_time_step(recommended, speed);
                assert!(step <= recommended, "{recommended:e} {speed}");
                let mut accumulator = 0.0;
                let idle = (0..600)
                    .filter(|_| {
                        steps_for_frame(
                            &mut accumulator,
                            PACING_FRAME_SECONDS,
                            speed,
                            step,
                            MAX_STEPS_PER_FRAME as f64,
                        )
                        .steps
                            == 0
                    })
                    .count();
                assert_eq!(
                    idle, 0,
                    "recommended {recommended:e} at {speed}x left {idle} frames unadvanced"
                );
            }
        }
    }

    /// The ceiling is on simulated seconds per wall second, so half the speed
    /// asks for half the steps out of the same frame.
    #[test]
    fn speed_scales_the_steps_a_frame_asks_for() {
        let step = 1.0e-3;
        let frame = 16.0e-3;
        let mut full = 0.0;
        let mut half = 0.0;
        let mut quiet = 0.0;
        let (mut full_total, mut half_total, mut quiet_total) = (0, 0, 0);
        for _ in 0..60 {
            full_total +=
                steps_for_frame(&mut full, frame, 1.0, step, MAX_STEPS_PER_FRAME as f64).steps;
            half_total +=
                steps_for_frame(&mut half, frame, 0.5, step, MAX_STEPS_PER_FRAME as f64).steps;
            quiet_total +=
                steps_for_frame(&mut quiet, frame, 0.02, step, MAX_STEPS_PER_FRAME as f64).steps;
        }
        // A second of frames at one millisecond a step.
        assert_eq!(full_total, 960);
        assert_eq!(half_total, 480);
        assert_eq!(quiet_total, 19);
    }

    /// A late display frame drops missed wall time instead of asking the GPU to
    /// catch up and making the next frame later still. Very high requested
    /// speeds retain the independent solver-batch ceiling.
    #[test]
    fn late_frames_preserve_the_display_budget_and_cap_the_leftover() {
        let step = 1.0e-3;
        let mut on_time = 0.0;
        let mut late = 0.0;
        let expected = steps_for_frame(
            &mut on_time,
            1.0 / 60.0,
            1.0,
            step,
            MAX_STEPS_PER_FRAME as f64,
        )
        .steps;
        assert_eq!(
            steps_for_frame(&mut late, 1.0, 1.0, step, MAX_STEPS_PER_FRAME as f64).steps,
            expected
        );
        assert!((late - on_time).abs() < 1.0e-12);

        let mut accumulator = 0.0;
        let steps = steps_for_frame(&mut accumulator, 1.0, 8.0, step, MAX_STEPS_PER_FRAME as f64);
        assert_eq!(steps.steps, MAX_STEPS_PER_FRAME);
        assert!(steps.ceiling_bound, "the ceiling was what limited it");
        assert!(
            accumulator <= MAX_STEPS_PER_FRAME as f64 * step + 1.0e-12,
            "the leftover built a backlog: {accumulator}"
        );
        // And it stays capped however long the solver is behind.
        for _ in 0..100 {
            steps_for_frame(&mut accumulator, 1.0, 8.0, step, MAX_STEPS_PER_FRAME as f64);
        }
        assert!(accumulator <= MAX_STEPS_PER_FRAME as f64 * step + 1.0e-12);

        // Nonsense asks for nothing rather than panicking or racing.
        let mut idle = 0.0;
        assert_eq!(
            steps_for_frame(&mut idle, 0.016, 1.0, 0.0, MAX_STEPS_PER_FRAME as f64).steps,
            0
        );
        assert_eq!(
            steps_for_frame(&mut idle, 0.016, 0.0, 1.0e-3, MAX_STEPS_PER_FRAME as f64).steps,
            0
        );
        assert_eq!(
            steps_for_frame(&mut idle, -1.0, 1.0, 1.0e-3, MAX_STEPS_PER_FRAME as f64).steps,
            0
        );
    }

    #[test]
    fn gpu_backpressure_drops_requests_beyond_the_retired_lead() {
        assert_eq!(steps_with_gpu_backpressure(100, 100, 12), 12);
        assert_eq!(
            steps_with_gpu_backpressure(100, 150, 20),
            MAX_STEPS_PER_FRAME - 50
        );
        assert_eq!(steps_with_gpu_backpressure(100, 164, 20), 0);
        assert_eq!(steps_with_gpu_backpressure(100, 200, 20), 0);
    }

    /// RT-02: the app's own frames never meet the render world's lead fence
    /// or its per-frame ceiling. A frame asks for no more than leaves
    /// `MAX_STEPS_PER_FRAME` asked past what the queue has retired, and the
    /// render world, reading a retirement no older, a frame's asks or two
    /// behind, encodes everything asked within the fence's lead and the
    /// ceiling. Only a request for many steps at once, the device examples',
    /// meets either.
    #[test]
    fn the_apps_frames_never_meet_the_encoders_bounds() {
        use crate::canonical_gpu::{MAX_ENCODED_STEP_LEAD, steps_to_encode};
        use proptest::prelude::*;
        const { assert!(MAX_STEPS_PER_FRAME <= MAX_ENCODED_STEP_LEAD) };
        let frame = (
            0..=MAX_STEPS_PER_FRAME,
            any::<bool>(),
            0u64..=100,
            0u64..=100,
        );
        proptest!(|(frames in prop::collection::vec(frame, 1..200))| {
            let (mut requested, mut encoded, mut retired) = (0_u64, 0_u64, 0_u64);
            let mut extracted = 0;
            for (batch, behind, before, after) in frames {
                requested += steps_with_gpu_backpressure(retired, requested, batch);
                // The render world encodes what was asked by this frame, or
                // pipelined, by the last.
                let desired = if behind { extracted } else { requested };
                extracted = requested;
                // The queue retires part of what it holds before the render
                // world reads it, and more before the next frame asks.
                retired += (encoded - retired) * before / 100;
                let frame = steps_to_encode(desired, encoded, retired, false);
                prop_assert!(!frame.fenced);
                prop_assert_eq!(frame.steps, desired - encoded);
                encoded += frame.steps;
                retired += (encoded - retired) * after / 100;
            }
        });
    }

    /// The windowed rate dips whenever a handoff withholds stepping inside its
    /// window, at every speed and including ones the solver reaches easily, so
    /// the note reads a held best rather than the raw measurement.
    #[test]
    fn a_held_rate_rides_over_a_dip_but_not_a_slowdown() {
        let frame = 1.0 / 60.0;
        let mut held = 0.0;
        for _ in 0..120 {
            held = hold_rate(held, 1.0, frame);
        }
        assert_eq!(held, 1.0);

        // A second of the worst dip measured still reads as keeping up.
        let mut dipped = held;
        for _ in 0..60 {
            dipped = hold_rate(dipped, 0.74, frame);
        }
        assert!(
            !speed_short(dipped, 1.0, false),
            "a dip was reported as a shortfall: {dipped}"
        );

        // A real slowdown gets through inside two seconds.
        let mut slow = held;
        for _ in 0..120 {
            slow = hold_rate(slow, 0.5, frame);
        }
        assert!(speed_short(slow, 1.0, false));

        // A better reading is taken at once, and nonsense is ignored.
        assert_eq!(hold_rate(0.5, 2.0, frame), 2.0);
        assert_eq!(hold_rate(0.5, f64::NAN, frame), 0.5);
        assert_eq!(hold_rate(0.5, -1.0, frame), 0.5);
    }

    /// A rate well below the one asked for is short; jitter is not, and
    /// nothing is short before anything has been measured.
    #[test]
    fn a_shortfall_is_a_rate_well_below_the_one_asked_for() {
        assert!(speed_short(0.34, 1.0, false));
        assert!(!speed_short(0.98, 1.0, false), "jitter is not a shortfall");
        assert!(!speed_short(0.19, 0.2, false));
        assert!(speed_short(0.09, 0.2, false));
        assert!(!speed_short(0.0, 1.0, false));
        assert!(!speed_short(f64::NAN, 1.0, true));
    }

    /// A rate that has gone short stays short until it is clearly back, so
    /// one wandering about the margin is not reported on and off: the
    /// parametric fiber at edge 0.04 ran 0.056-0.086 of 0.09, across the
    /// 0.072 margin eight times in 37 s.
    #[test]
    fn a_shortfall_holds_until_the_rate_is_clearly_back() {
        let target = 0.09;
        let mut short = false;
        let mut changes = 0;
        for measured in [
            0.086, 0.071, 0.078, 0.065, 0.080, 0.0719, 0.079, 0.082, 0.085,
        ] {
            let now = speed_short(measured, target, short);
            changes += usize::from(now != short);
            short = now;
        }
        assert_eq!(changes, 2, "short at 0.071, clear again at 0.082");
        assert!(!short);
        assert!(speed_short(0.079, target, true));
        assert!(!speed_short(0.079, target, false));
    }

    /// The floors the app lends its cooperative jobs: a preparation's, and
    /// the stationary flux's and the AMR estimate's.
    const PREPARATION: Duration = Duration::from_millis(4);
    const COOPERATIVE: Duration = Duration::from_millis(2);

    /// A main thread under vsync with cooperative jobs to lend to, in seconds:
    /// its own work a frame, `other`; a cost between frames it cannot see,
    /// `hidden`, a browser's own work; the jobs' units, `unit`; the display's
    /// `refresh`; and the least interval the GPU allows, `gpu`. A frame takes
    /// whole refreshes, and a missed one is paid at once.
    #[derive(Clone, Copy)]
    struct Thread {
        refresh: f64,
        other: f64,
        hidden: f64,
        unit: f64,
        gpu: f64,
    }

    impl Thread {
        fn at(hertz: f64, other_ms: f64) -> Self {
            Self {
                refresh: 1.0 / hertz,
                other: other_ms * 1.0e-3,
                hidden: 0.0,
                unit: 0.2e-3,
                gpu: 0.0,
            }
        }

        /// What a job lent `lent` spends: units until the lend has passed,
        /// one at least.
        fn spends(&self, lent: Duration) -> f64 {
            (lent.as_secs_f64() / self.unit - 1.0e-6).ceil().max(1.0) * self.unit
        }

        /// The interval of a frame whose jobs spent `spent`, and the thread's
        /// wait after its work.
        fn frame(&self, spent: f64) -> (f64, f64) {
            let busy = self.other + spent;
            let refreshes = ((busy + self.hidden).max(self.gpu) / self.refresh - 1.0e-6)
                .ceil()
                .max(1.0);
            let interval = refreshes * self.refresh;
            (interval, interval - busy)
        }
    }

    /// A frame of [`lend_frames`]: what each job spent, the interval, and
    /// whether it was late, past 1.5 of the intervals the thread takes with
    /// no job.
    struct LentFrame {
        spent: Vec<f64>,
        interval: f64,
        late: bool,
    }

    /// Runs `frames` frames, each lending to the jobs `jobs(frame)` names by
    /// their floors on the thread `thread(frame)`: through the learned lend
    /// where `learned`, and otherwise the share rule alone, as before it.
    fn lend_frames(
        pacing: &mut Pacing,
        frames: usize,
        jobs: impl Fn(usize) -> Vec<Duration>,
        thread: impl Fn(usize) -> Thread,
        learned: bool,
    ) -> Vec<LentFrame> {
        let mut run = Vec::with_capacity(frames);
        let mut last: Option<(f64, f64)> = None;
        for frame in 0..frames {
            let interval = last.map(|(interval, _)| Duration::from_secs_f64(interval));
            let idle = last.map_or(Duration::ZERO, |(_, idle)| Duration::from_secs_f64(idle));
            pacing.frame_began_after(interval, idle);
            if let Some(interval) = interval {
                pacing.display_cadence.observe(interval.as_secs_f64());
            }
            let thread = thread(frame);
            let mut spent = Vec::new();
            for floor in jobs(frame) {
                let lent = if learned {
                    pacing.frame_lends(floor)
                } else {
                    pacing.share_rule(floor)
                };
                let used = thread.spends(lent);
                if learned {
                    pacing.frame_spent(floor, Duration::from_secs_f64(used));
                }
                spent.push(used);
            }
            let (interval, idle) = thread.frame(spent.iter().sum());
            last = Some((interval, idle));
            run.push(LentFrame {
                late: interval > 1.5 * thread.frame(0.0).0,
                spent,
                interval,
            });
        }
        run
    }

    /// The seconds the jobs spent over `frames`.
    fn work(frames: &[LentFrame]) -> f64 {
        frames.iter().flat_map(|frame| frame.spent.iter()).sum()
    }

    /// The share rule settles at a third of what a frame leaves idle: 4.8 ms
    /// of a 60 Hz frame whose own work takes 2.2, as measured in Chrome and
    /// natively in Low Power Mode (2026-12-13). The learned lend leaves a
    /// quarter of the refresh idle instead, twice the work a frame, and no
    /// frame is late. At 120 and 144 Hz, where the frames have no time to
    /// spare, and on a thread already busy most of a 60 Hz frame, it lends
    /// what the share rule does, frame for frame.
    #[test]
    fn the_frames_learn_to_lend_what_the_display_leaves_idle() {
        let preparing = |_| vec![PREPARATION];
        let display = Thread::at(60.0, 2.2);
        let learned = lend_frames(&mut Pacing::default(), 600, preparing, |_| display, true);
        let shared = lend_frames(&mut Pacing::default(), 600, preparing, |_| display, false);
        let (learned, shared) = (&learned[60..], &shared[60..]);
        assert!(
            work(learned) > 1.8 * work(shared),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(learned),
            work(shared)
        );
        assert!(learned.iter().all(|frame| !frame.late), "no frame is late");
        let mut lent: Vec<f64> = learned.iter().map(|frame| frame.spent[0]).collect();
        lent.sort_by(f64::total_cmp);
        let median = lent[lent.len() / 2];
        assert!(
            (9.8e-3..10.8e-3).contains(&median),
            "a quarter of 16.7 ms left idle lends about 10.3, not {:.2} ms",
            median * 1.0e3
        );

        for (hertz, other) in [(120.0, 3.0), (144.0, 2.0), (60.0, 12.0)] {
            let display = Thread::at(hertz, other);
            let learned = lend_frames(&mut Pacing::default(), 300, preparing, |_| display, true);
            let shared = lend_frames(&mut Pacing::default(), 300, preparing, |_| display, false);
            for (frame, (learned, shared)) in learned.iter().zip(&shared).enumerate() {
                assert_eq!(
                    learned.spent, shared.spent,
                    "at {hertz} Hz with {other} ms of the thread's own, frame {frame} lends what \
                     the share rule does"
                );
                assert!(!learned.late, "at {hertz} Hz frame {frame} is late");
            }
        }
    }

    /// A browser's work between frames is time the thread reads as its wait,
    /// and frames that lend it miss their refresh. Each miss widens the
    /// margin until the frames keep time, and narrowing it back costs a late
    /// frame in some 500. Here 6 ms of each 16.7 go unseen: the share rule
    /// keeps time, and the learned lend still does a third more work again,
    /// at most six frames late in 2,000.
    #[test]
    fn a_cost_the_thread_cannot_see_widens_the_margin_until_frames_keep_time() {
        let preparing = |_| vec![PREPARATION];
        let browser = Thread {
            hidden: 6.0e-3,
            ..Thread::at(60.0, 2.2)
        };
        let learned = lend_frames(&mut Pacing::default(), 2100, preparing, |_| browser, true);
        let shared = lend_frames(&mut Pacing::default(), 2100, preparing, |_| browser, false);
        let late = learned[100..].iter().filter(|frame| frame.late).count();
        assert!(
            late <= 6,
            "{late} late frames of 2,000 once the margin found the cost"
        );
        assert!(
            shared.iter().all(|frame| !frame.late),
            "the share rule keeps time"
        );
        assert!(
            work(&learned[100..]) > 1.3 * work(&shared[100..]),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(&learned[100..]),
            work(&shared[100..])
        );
    }

    /// A frame whose own work overruns the refresh, every 16th here with 12 ms
    /// more on the thread, as in Chrome's plasma mirror density edit
    /// (2026-12-13), is late under the share rule too. It neither widens the
    /// margin nor cuts the lend: the frames between still lend almost twice
    /// the share rule's, and no frame more is late.
    #[test]
    fn a_frame_its_own_work_made_late_leaves_the_lend_as_it_was() {
        let preparing = |_| vec![PREPARATION];
        let thread =
            |frame: usize| Thread::at(60.0, if frame.is_multiple_of(16) { 14.2 } else { 2.2 });
        let mut pacing = Pacing::default();
        let learned = lend_frames(&mut pacing, 1000, preparing, thread, true);
        let shared = lend_frames(&mut Pacing::default(), 1000, preparing, thread, false);
        assert_eq!(
            pacing.lending.margin, LEND_MARGIN_START,
            "a frame its own work made late widened the margin"
        );
        let late = |frames: &[LentFrame]| frames.iter().filter(|frame| frame.late).count();
        assert_eq!(
            late(&learned[60..]),
            late(&shared[60..]),
            "late frames against the share rule's"
        );
        assert!(
            work(&learned[60..]) > 1.7 * work(&shared[60..]),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(&learned[60..]),
            work(&shared[60..])
        );
    }

    /// Where the GPU makes a frame in three late, the share rule's frames are
    /// late as often, and a wider margin would keep none of them in time: the
    /// margin stays where it started, and the lend adds no late frame.
    #[test]
    fn lateness_the_share_rule_meets_too_does_not_widen_the_margin() {
        let preparing = |_| vec![PREPARATION];
        let thread = |frame: usize| Thread {
            gpu: if frame.is_multiple_of(3) { 0.02 } else { 0.0 },
            ..Thread::at(60.0, 2.2)
        };
        let mut pacing = Pacing::default();
        let learned = lend_frames(&mut pacing, 1000, preparing, thread, true);
        let shared = lend_frames(&mut Pacing::default(), 1000, preparing, thread, false);
        assert_eq!(
            pacing.lending.margin, LEND_MARGIN_START,
            "lateness the share rule meets too widened the margin"
        );
        let late = |frames: &[LentFrame]| frames.iter().filter(|frame| frame.late).count();
        assert_eq!(
            late(&learned[60..]),
            late(&shared[60..]),
            "late frames against the share rule's"
        );
        assert!(
            work(&learned[60..]) > 1.3 * work(&shared[60..]),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(&learned[60..]),
            work(&shared[60..])
        );
    }

    /// A stall is a long wait, and a hidden page's frames a second apart are
    /// long waits too: neither reads as room. The frames after a stall lend
    /// no more than the frames before it, and are back where they were
    /// within a second. Once a hidden page shows again the lend is back
    /// within a few dozen frames, none of them late past the first three,
    /// which the share rule lends from the hidden frames' waits.
    #[test]
    fn a_stall_or_a_hidden_page_does_not_make_the_lend_jump() {
        let display = Thread::at(60.0, 2.2);
        let stall = Thread {
            gpu: 0.1,
            ..display
        };
        let hidden = Thread {
            gpu: 1.0,
            ..display
        };
        let mut pacing = Pacing::default();
        let frames = lend_frames(
            &mut pacing,
            400,
            |_| vec![PREPARATION],
            |frame| match frame {
                120 => stall,
                200..230 => hidden,
                _ => display,
            },
            true,
        );
        let settled = frames[100..120]
            .iter()
            .map(|frame| frame.spent[0])
            .fold(0.0, f64::max);
        assert!(settled > 9.8e-3, "settled at {:.2} ms", settled * 1.0e3);
        for (frame, lent) in frames.iter().enumerate().take(200).skip(121) {
            assert!(
                lent.spent[0] <= settled + 1.0e-9,
                "frame {frame}, after a stall, lends {:.2} ms against {:.2} before it",
                lent.spent[0] * 1.0e3,
                settled * 1.0e3
            );
        }
        let recovered = frames[180..200]
            .iter()
            .map(|frame| frame.spent[0])
            .fold(0.0, f64::max);
        assert!(
            recovered > settled - 0.5e-3,
            "after a stall the lend is back at {:.2} ms",
            recovered * 1.0e3
        );
        for (frame, lent) in frames.iter().enumerate().skip(233) {
            assert!(!lent.late, "frame {frame}, shown again, is late");
        }
        let shown = frames[300..]
            .iter()
            .map(|frame| frame.spent[0])
            .fold(0.0, f64::max);
        assert!(
            shown > settled - 0.5e-3,
            "shown again the lend is back at {:.2} ms against {:.2}",
            shown * 1.0e3,
            settled * 1.0e3
        );
    }

    /// Where the GPU holds a 120 Hz display at 60, the thread's time is free
    /// to lend up to what the GPU leaves, and no frame is later for it. A
    /// software adapter's frames, 20 s apart on CI's SwiftShader without the
    /// worker pool, lend by the share rule alone, its 500 ms.
    #[test]
    fn where_the_gpu_sets_the_pace_the_frames_lend_what_it_leaves() {
        let preparing = |_| vec![PREPARATION];
        let paced = Thread {
            gpu: 1.0 / 60.0,
            ..Thread::at(120.0, 3.0)
        };
        let learned = lend_frames(&mut Pacing::default(), 400, preparing, |_| paced, true);
        let shared = lend_frames(&mut Pacing::default(), 400, preparing, |_| paced, false);
        for (frame, lent) in learned.iter().enumerate().skip(60) {
            assert!(
                lent.interval <= 1.0 / 60.0 + 1.0e-9,
                "frame {frame} took {:.1} ms",
                lent.interval * 1.0e3
            );
        }
        assert!(
            work(&learned[60..]) > 1.6 * work(&shared[60..]),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(&learned[60..]),
            work(&shared[60..])
        );

        let software = Thread {
            gpu: 20.0,
            ..Thread::at(60.0, 10.0)
        };
        let learned = lend_frames(&mut Pacing::default(), 30, preparing, |_| software, true);
        let shared = lend_frames(&mut Pacing::default(), 30, preparing, |_| software, false);
        for (frame, (learned, shared)) in learned.iter().zip(&shared).enumerate() {
            assert_eq!(
                learned.spent, shared.spent,
                "frame {frame} 20 s apart lends what the share rule does"
            );
        }
        assert!(shared[5].spent[0] >= 0.5, "the share rule lends its 500 ms");
    }

    /// A display that goes from 60 Hz to 120, as ProMotion does, leaves the
    /// learned lend's frames at 60, in time against a baseline read at 60.
    /// The frames that lend by the share rule alone run at 120, and within a
    /// few of them the lend is back down and the frames at 120.
    #[test]
    fn a_display_that_could_go_faster_is_found_by_the_frames_that_lend_less() {
        let frames = lend_frames(
            &mut Pacing::default(),
            400,
            |_| vec![PREPARATION],
            |frame| Thread::at(if frame < 200 { 60.0 } else { 120.0 }, 2.2),
            true,
        );
        let fast = frames[240..]
            .iter()
            .filter(|frame| (frame.interval - 1.0 / 120.0).abs() < 1.0e-9)
            .count();
        assert!(
            fast >= 150,
            "{fast} of 160 frames at 120 Hz once the display went faster"
        );
    }

    /// A 120 Hz display the GPU holds at 60 for a dozen frames, on a thread
    /// with 1.5 ms a frame it cannot see, as natively the handover to the
    /// render thread is. The share rule alone then lends half of a 60 Hz
    /// frame's wait, 4.6 ms, and the frame's work and the unseen cost no
    /// longer fit a 120 Hz refresh: its frames stay at 60 for good, as the
    /// handoff's stationary flux did natively before the learned lend
    /// (2026-12-13; held on purpose, 2026-12-19). The learned lend's probe
    /// frames lend the share rule's on the short waits its own lend left,
    /// run at 120 and bring the baseline back: 60 frames past the hold no
    /// frame is late, and the lend is what it was before it.
    #[test]
    fn a_display_held_at_60_comes_back_to_120_where_the_share_rule_stays() {
        let flux = |_| vec![COOPERATIVE];
        let thread = |frame: usize| Thread {
            hidden: 1.5e-3,
            gpu: if (200..212).contains(&frame) {
                16.0e-3
            } else {
                0.0
            },
            ..Thread::at(120.0, 2.8)
        };
        let learned = lend_frames(&mut Pacing::default(), 600, flux, thread, true);
        let shared = lend_frames(&mut Pacing::default(), 600, flux, thread, false);
        for (name, frames) in [("learned", &learned), ("share rule", &shared)] {
            let late = frames[100..200].iter().filter(|frame| frame.late).count();
            assert_eq!(late, 0, "{late} {name} frames late before the hold");
        }
        let held = shared[212..].iter().filter(|frame| frame.late).count();
        assert_eq!(
            held,
            shared.len() - 212,
            "the share rule alone came back to 120 Hz after the hold"
        );
        for (frame, lent) in learned.iter().enumerate().skip(272) {
            assert!(
                !lent.late,
                "frame {frame}, 60 past the hold, is late at {:.1} ms",
                lent.interval * 1.0e3
            );
        }
        let median = |frames: &[LentFrame]| {
            let mut spent: Vec<f64> = frames.iter().map(|frame| frame.spent[0]).collect();
            spent.sort_by(f64::total_cmp);
            spent[spent.len() / 2]
        };
        let (before, after) = (median(&learned[100..200]), median(&learned[300..]));
        assert!(
            (after - before).abs() < 0.25e-3,
            "the lend is {:.2} ms past the hold against {:.2} before it",
            after * 1.0e3,
            before * 1.0e3
        );
    }

    /// Two jobs in one frame share its learned lend rather than take it
    /// each: a frame running both lends the second what the share rule gives
    /// it and keeps time, where every other frame runs one job.
    #[test]
    fn the_jobs_a_frame_runs_share_its_learned_lend() {
        let jobs = |frame: usize| {
            if frame.is_multiple_of(2) {
                vec![PREPARATION, COOPERATIVE]
            } else {
                vec![PREPARATION]
            }
        };
        let display = Thread::at(60.0, 2.2);
        let learned = lend_frames(&mut Pacing::default(), 600, jobs, |_| display, true);
        let shared = lend_frames(&mut Pacing::default(), 600, jobs, |_| display, false);
        let late = learned[60..].iter().filter(|frame| frame.late).count();
        assert_eq!(late, 0, "{late} late frames lending two jobs");
        for (frame, lent) in learned.iter().enumerate().skip(60) {
            if let [_, second] = lent.spent[..] {
                assert!(
                    second >= COOPERATIVE.as_secs_f64() - 1.0e-9,
                    "frame {frame} lent the second job {:.2} ms",
                    second * 1.0e3
                );
            }
        }
        assert!(
            work(&learned[60..]) > 1.6 * work(&shared[60..]),
            "the learned lend spent {:.2} s against the share rule's {:.2}",
            work(&learned[60..]),
            work(&shared[60..])
        );
    }

    /// A frame that lent past the share rule is no reading of the display,
    /// and the frame after it, lending nothing, is one.
    #[test]
    fn a_frame_lent_past_the_share_rule_is_no_reading_of_the_display() {
        let ms = Duration::from_millis;
        let mut pacing = Pacing::default();
        for _ in 0..4 {
            pacing.frame_began_after(Some(ms(17)), ms(10));
        }
        pacing.lending.lend = 0.012;
        let lent = pacing.frame_lends(PREPARATION);
        assert!(lent > pacing.share_rule(PREPARATION), "lent {lent:?}");
        pacing.frame_spent(PREPARATION, lent);
        pacing.frame_began_after(Some(ms(50)), ms(1));
        pacing.display_cadence.observe(0.05);
        assert_eq!(
            pacing.display_cadence.seconds(),
            1.0 / 60.0,
            "a frame lent past the share rule is no reading of the display"
        );
        pacing.frame_began_after(Some(ms(50)), ms(40));
        pacing.display_cadence.observe(0.05);
        assert_eq!(pacing.display_cadence.seconds(), 0.05);
    }
}
