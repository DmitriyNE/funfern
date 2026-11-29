//! The run's energy as the diagnostics read it, from the full readbacks.

use bevy::platform::time::Instant;

pub(super) struct EnergyReadout {
    pub(super) total: Option<f64>,
    /// Each field-dependent material's peak response at the last full
    /// readback, beside the energy it was read with.
    pub(super) nonlinear_strength: Vec<funfern_core::CanonicalNonlinearStrength>,
    /// Full-state energy is a diagnostic, not a render input. Recomputing it
    /// over every canonical node and sample at display rate made large meshes
    /// consume a main-thread core even when the diagnostics window was closed.
    pub(super) readback: u64,
    pub(super) updated: Instant,
}

impl Default for EnergyReadout {
    fn default() -> Self {
        Self {
            total: None,
            nonlinear_strength: Vec::new(),
            readback: 0,
            updated: Instant::now(),
        }
    }
}
