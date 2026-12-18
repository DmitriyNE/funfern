//! The run's energy as the diagnostics read it, from the full readbacks.

use crate::topology_runtime::PreparedTopology;
use bevy::platform::time::Instant;
use funfern_core::{
    CanonicalEnergyReading, CanonicalMaterialRuntimeState, CanonicalNonlinearStrength,
    CanonicalReadingMaps, CanonicalSnapshotFields, CanonicalTemporalWaveOperator, Point2,
};
use std::sync::Arc;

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
    /// The newest snapshot's reading, while it runs over frames.
    pub(super) job: Option<EnergyJob>,
}

impl Default for EnergyReadout {
    fn default() -> Self {
        Self {
            total: None,
            nonlinear_strength: Vec::new(),
            readback: 0,
            updated: Instant::now(),
            job: None,
        }
    }
}

/// A full snapshot's energy and field-law strengths, read a unit at a time
/// in the frames' cooperative share. Read in one frame, every quarter
/// second, the Kerr slab's took 48 to 49 ms at 86,979 nodes natively, and a
/// time crystal's 11 to 12 (2026-12-18).
pub(super) struct EnergyJob {
    active: Arc<PreparedTopology>,
    generation: u64,
    maps: Option<(
        Arc<CanonicalTemporalWaveOperator>,
        CanonicalMaterialRuntimeState,
        f64,
    )>,
    primary: Vec<f64>,
    complementary: Vec<Point2>,
    auxiliary: Vec<f64>,
    integrated: Vec<f64>,
    reading: CanonicalEnergyReading,
}

impl EnergyJob {
    /// Nodes, samples or contributions a unit reads: up to 0.25 ms through
    /// the Kerr slab's maps natively, where 1,024 took up to 1 ms.
    pub(super) const UNIT: usize = 256;

    pub(super) fn new(
        active: Arc<PreparedTopology>,
        generation: u64,
        maps: Option<(
            Arc<CanonicalTemporalWaveOperator>,
            CanonicalMaterialRuntimeState,
            f64,
        )>,
        primary: Vec<f64>,
        complementary: Vec<Point2>,
        auxiliary: Vec<f64>,
        integrated: Vec<f64>,
    ) -> Self {
        let fields = CanonicalSnapshotFields {
            primary_flux: &primary,
            complementary_flux: &complementary,
            auxiliary: &auxiliary,
            integrated: &integrated,
        };
        let reading =
            CanonicalEnergyReading::new(&active.canonical_operator, reading_maps(&maps), fields);
        Self {
            active,
            generation,
            maps,
            primary,
            complementary,
            auxiliary,
            integrated,
            reading,
        }
    }

    /// Whether the job reads a snapshot of the generation `active` runs as
    /// `generation`; one of another is dropped, never reported.
    pub(super) fn belongs_to(
        &self,
        active: Option<&Arc<PreparedTopology>>,
        generation: u64,
    ) -> bool {
        active.is_some_and(|active| Arc::ptr_eq(active, &self.active))
            && generation == self.generation
    }

    /// Reads `units` more; true once the reading is done.
    pub(super) fn advance(&mut self, units: usize) -> bool {
        let fields = CanonicalSnapshotFields {
            primary_flux: &self.primary,
            complementary_flux: &self.complementary,
            auxiliary: &self.auxiliary,
            integrated: &self.integrated,
        };
        self.reading.advance(
            &self.active.canonical_operator,
            reading_maps(&self.maps),
            fields,
            units,
        )
    }

    pub(super) fn energy(&self) -> Option<f64> {
        self.reading.energy()
    }

    pub(super) fn strengths(&self) -> Vec<CanonicalNonlinearStrength> {
        self.reading.strengths().to_vec()
    }
}

fn reading_maps(
    maps: &Option<(
        Arc<CanonicalTemporalWaveOperator>,
        CanonicalMaterialRuntimeState,
        f64,
    )>,
) -> Option<CanonicalReadingMaps<'_>> {
    maps.as_ref()
        .map(|(operator, runtime, time)| CanonicalReadingMaps {
            operator,
            runtime,
            time: *time,
        })
}
