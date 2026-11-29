//! The vector overlay as the view keeps it: the sampling lattice on the
//! device, the arrows' presentation filters, their scale, and the
//! streamlines. None of it reaches the solver, a probe or the energy.

use super::*;
use crate::document::VectorOverlay;

pub(super) struct VectorOverlayView {
    /// Latest sampling lattice submitted to the GPU. Camera changes are
    /// coalesced while this revision is in flight instead of continually
    /// replacing the readback before it can complete.
    pub(super) layout: Option<VectorOverlayLayout>,
    /// World-space lattice corresponding to the last completed readback. It
    /// remains drawable while a camera/remesh replacement is in flight, so
    /// arrows reproject with the view instead of blinking out.
    pub(super) previous_layout: Option<VectorOverlayLayout>,
    /// The lattice whose upload failed, not built again.
    pub(super) failed_layout: Option<VectorOverlayLayoutKey>,
    /// Presentation-only per-arrow filter state: the complementary field's
    /// DC blocker or the energy flow's low-pass, whichever is drawn. It never
    /// feeds the canonical solver or physical consumers.
    pub(super) filter_state: BTreeMap<u64, VectorFilterState>,
    pub(super) filter_owner: Option<VectorOverlayFilterOwner>,
    pub(super) filter_step: u64,
    pub(super) filter: Option<VectorFilter>,
    /// The overlay last drawn, which a change of starts its filter and scale
    /// again.
    pub(super) mode: VectorOverlay,
    pub(super) exposure: AutoExposure,
    /// The streamlines of the last frame, kept for their seeds, which the
    /// next frame places first so the lines stay where they were.
    pub(super) streamlines: Streamlines,
    /// How far the streamlines' dashes have drifted along the flow, in
    /// screen pixels, and the simulated time they were last advanced at.
    pub(super) dash_phase: f64,
    pub(super) dash_time: Option<f64>,
}

impl Default for VectorOverlayView {
    fn default() -> Self {
        Self {
            layout: None,
            previous_layout: None,
            failed_layout: None,
            filter_state: BTreeMap::new(),
            filter_owner: None,
            filter_step: u64::MAX,
            filter: None,
            mode: VectorOverlay::Off,
            exposure: AutoExposure::default(),
            streamlines: Streamlines::default(),
            dash_phase: 0.0,
            dash_time: None,
        }
    }
}

impl VectorOverlayView {
    /// Drops every arrow's filter history and the mesh it belonged to, and
    /// the streamlines' seeds with them.
    pub(super) fn clear_filter(&mut self) {
        self.filter_state.clear();
        self.filter_owner = None;
        self.filter_step = u64::MAX;
        self.streamlines.lines.clear();
        self.dash_time = None;
    }

    /// Keeps the arrows' filter history across a solver handoff on the same
    /// mesh and physics, carries it to the nearest new sample across a
    /// same-physics remesh, and drops it for anything else.
    pub(super) fn retain_filter_owner(
        &mut self,
        filter: VectorFilter,
        owner: VectorOverlayFilterOwner,
        samples: &[(u64, Pos2, Point2, Point2)],
        completed_steps: u64,
        absolute_time: f64,
        remap_radius: f32,
    ) {
        if self.filter_owner != Some(owner) {
            let compatible_remesh = self
                .filter_owner
                .is_some_and(|previous| previous.physics == owner.physics)
                && completed_steps >= self.filter_step
                && absolute_time.is_finite();
            if compatible_remesh {
                let previous = std::mem::take(&mut self.filter_state);
                let grid = OriginGrid::new(previous.values(), remap_radius);
                for (key, origin, value, _) in samples {
                    if let Some(state) = grid.nearest(*origin) {
                        let elapsed = (absolute_time - state.time).max(0.0);
                        // Remeshing is a zero-duration representation change.
                        // The raw input is rebased to the transferred new
                        // sample either way; the visible AC state is carried
                        // through its own decay, and the average is carried
                        // whole, since it is of the same flow on the new mesh.
                        let output = match filter {
                            VectorFilter::AcCoupled => {
                                state.output * (-VECTOR_DC_REJECTION_RATE * elapsed).exp()
                            }
                            VectorFilter::LowPass => state.output,
                        };
                        self.filter_state.insert(
                            *key,
                            VectorFilterState {
                                input: *value,
                                output,
                                inner: state.inner,
                                step: completed_steps,
                                time: absolute_time,
                                origin: *origin,
                            },
                        );
                    }
                }
                self.filter_step = completed_steps;
            } else {
                self.filter_state.clear();
                self.filter_step = u64::MAX;
            }
            self.filter_owner = Some(owner);
        }
    }

    /// Removes only the slowly varying presentation baseline from the sampled
    /// complementary field. The exact pole and trapezoidal input difference
    /// keep the corner stable across solver steps and readback batching without
    /// attenuating ordinary source frequencies.
    pub(super) fn ac_couple(
        &mut self,
        samples: &mut [(u64, Pos2, Point2, Point2)],
        completed_steps: u64,
        absolute_time: f64,
        maintenance_discontinuity: bool,
    ) {
        let restarted = self.filter_step == u64::MAX
            || completed_steps < self.filter_step
            || !absolute_time.is_finite();
        if restarted {
            self.filter_state.clear();
        }
        for (key, origin, value, pre_filter_value) in samples {
            match self.filter_state.entry(*key) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(VectorFilterState {
                        input: *value,
                        output: Point2::default(),
                        inner: Default::default(),
                        step: completed_steps,
                        time: absolute_time,
                        origin: *origin,
                    });
                    // A newly visible physical sample has no temporal history.
                    // Passing its first value through would interpret an
                    // unknown DC baseline as AC and flash whenever the view
                    // moves. Start silent; subsequent accepted samples provide
                    // the temporal difference the high-pass actually knows.
                    *value = Point2::default();
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let state = entry.get_mut();
                    state.origin = *origin;
                    if completed_steps > state.step {
                        // The two-f32 clock is substantially more precise than
                        // one absolute f32, but a clock rebase can still round
                        // its reconstructed value a hair backwards. Step order
                        // is authoritative; clamp only that rounding residue.
                        let elapsed = (absolute_time - state.time).max(0.0);
                        let pole = (-VECTOR_DC_REJECTION_RATE * elapsed).exp();
                        if maintenance_discontinuity {
                            // First advance through the ordinary evolution up
                            // to the pre-filter endpoint, then rebase the input
                            // to the post-filter value without presenting the
                            // zero-duration numerical correction as a wave.
                            let input_gain = 0.5 * (1.0 + pole);
                            state.output = state.output * pole
                                + (*pre_filter_value - state.input) * input_gain;
                        } else {
                            let input_gain = 0.5 * (1.0 + pole);
                            state.output =
                                state.output * pole + (*value - state.input) * input_gain;
                        }
                        state.input = *value;
                        state.step = completed_steps;
                        state.time = absolute_time;
                    }
                    *value = state.output;
                }
            }
        }
        if restarted || completed_steps > self.filter_step {
            self.filter_step = completed_steps;
        }
    }

    /// Averages the sampled energy flow below the corner `rate` (radians per
    /// simulated second), presentation only. `VECTOR_LOW_PASS_STAGES`
    /// identical first-order stages, advanced by the chain's exact response
    /// to the new sample held over the simulated time since the previous
    /// readback, so the corner does not move with readback cadence or
    /// simulation speed.
    ///
    /// A key without history would take the whole settle time to grow in
    /// from silence, and every key is new when the spacing changes, since
    /// the spacing is in the key, so it seeds instead from the nearest arrow
    /// updated at the previous readback within `remap_radius`: a changed
    /// spacing or a pan keeps the picture, and the seed converges from
    /// there. With no such neighbour it starts silent and grows in as the
    /// average forms, which is the honest picture of a first enable. A key
    /// that left the lattice and came back is seeded the same way: its
    /// history is of the flow when it left, and advanced across the gap in
    /// one jump it flashed at nearly the raw flow (UI-22 of the 2026-10-20
    /// review).
    pub(super) fn low_pass(
        &mut self,
        samples: &mut [(u64, Pos2, Point2, Point2)],
        completed_steps: u64,
        absolute_time: f64,
        rate: f64,
        remap_radius: f32,
    ) {
        let restarted = self.filter_step == u64::MAX
            || completed_steps < self.filter_step
            || !absolute_time.is_finite();
        if restarted {
            self.filter_state.clear();
        }
        // Seeds are chosen before any arrow is updated, so the order of the
        // samples does not decide which arrows count as live.
        let previous_step = self.filter_step;
        let live = OriginGrid::new(
            self.filter_state
                .values()
                .filter(|state| state.step == previous_step),
            remap_radius,
        );
        let seeded = samples
            .iter()
            .filter(|(key, ..)| {
                self.filter_state
                    .get(key)
                    .is_none_or(|state| state.step != previous_step)
            })
            .map(|(key, origin, value, _)| {
                let seed = live.nearest(*origin).copied().unwrap_or_default();
                (
                    *key,
                    VectorFilterState {
                        input: *value,
                        step: completed_steps,
                        time: absolute_time,
                        origin: *origin,
                        ..seed
                    },
                )
            })
            .collect::<Vec<_>>();
        self.filter_state.extend(seeded);
        for (key, origin, value, _) in samples {
            let state = self
                .filter_state
                .get_mut(key)
                .expect("every sample was seeded above");
            state.origin = *origin;
            if completed_steps > state.step {
                let elapsed = (absolute_time - state.time).max(0.0);
                low_pass_advance(state, *value, rate * elapsed);
                state.input = *value;
                state.step = completed_steps;
                state.time = absolute_time;
            }
            *value = state.output;
        }
        if restarted || completed_steps > self.filter_step {
            self.filter_step = completed_steps;
        }
    }
}

/// Filter states bucketed by their screen origin in cells of the search
/// radius, so the nearest state within the radius is found among the nine
/// cells around a point rather than by a scan of every state. A lattice of
/// thousands of samples replaces every key on a zoom step or a remesh, and a
/// scan per key there was a hitch of tens of milliseconds.
struct OriginGrid<'a> {
    radius_squared: f32,
    cell: f32,
    buckets: std::collections::HashMap<(i32, i32), Vec<&'a VectorFilterState>>,
}

impl<'a> OriginGrid<'a> {
    fn new(states: impl Iterator<Item = &'a VectorFilterState>, radius: f32) -> Self {
        let cell = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            1.0
        };
        let mut buckets = std::collections::HashMap::<(i32, i32), Vec<_>>::new();
        for state in states {
            if state.origin.x.is_finite() && state.origin.y.is_finite() {
                buckets
                    .entry(Self::bucket(state.origin, cell))
                    .or_default()
                    .push(state);
            }
        }
        Self {
            radius_squared: radius * radius,
            cell,
            buckets,
        }
    }

    fn bucket(origin: Pos2, cell: f32) -> (i32, i32) {
        (
            (origin.x / cell).floor() as i32,
            (origin.y / cell).floor() as i32,
        )
    }

    fn nearest(&self, origin: Pos2) -> Option<&'a VectorFilterState> {
        if !origin.x.is_finite() || !origin.y.is_finite() {
            return None;
        }
        let (column, row) = Self::bucket(origin, self.cell);
        let mut best: Option<(f32, &'a VectorFilterState)> = None;
        for column in column.saturating_sub(1)..=column.saturating_add(1) {
            for row in row.saturating_sub(1)..=row.saturating_add(1) {
                let Some(states) = self.buckets.get(&(column, row)) else {
                    continue;
                };
                for state in states {
                    let distance = state.origin.distance_sq(origin);
                    if distance <= self.radius_squared
                        && best.is_none_or(|(nearest, _)| distance < nearest)
                    {
                        best = Some((distance, state));
                    }
                }
            }
        }
        best.map(|(_, state)| state)
    }
}

/// Advances the low-pass chain by every stage's response to the sample
/// `input` held for `a = rate × elapsed`. With `d` a stage's deviation from
/// the held input, `d₁ → d₁e^{−a}`, `d₂ → (d₂ + a d₁)e^{−a}`,
/// `d₃ → (d₃ + a d₂ + a²d₁/2)e^{−a}`, and so on down the chain: exact for a
/// held input, so the readback cadence is not in the answer.
fn low_pass_advance(state: &mut VectorFilterState, input: Point2, a: f64) {
    let decay = (-a).exp();
    let mut stages = [Point2::default(); VECTOR_LOW_PASS_STAGES];
    stages[..VECTOR_LOW_PASS_STAGES - 1].copy_from_slice(&state.inner);
    stages[VECTOR_LOW_PASS_STAGES - 1] = state.output;
    let deviations = stages.map(|stage| stage - input);
    for (index, stage) in stages.iter_mut().enumerate() {
        let mut sum = Point2::default();
        let mut weight = 1.0;
        for (order, deviation) in deviations[..=index].iter().rev().enumerate() {
            sum = sum + *deviation * weight;
            weight *= a / (order + 1) as f64;
        }
        *stage = input + sum * decay;
    }
    state
        .inner
        .copy_from_slice(&stages[..VECTOR_LOW_PASS_STAGES - 1]);
    state.output = stages[VECTOR_LOW_PASS_STAGES - 1];
}
