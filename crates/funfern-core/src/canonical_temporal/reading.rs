//! A full snapshot's stored energy and its field-law strengths, read a
//! range of nodes and samples at a time, so that a reading over a large
//! mesh can be spread over frames.
//!
//! The sums are those of [`canonical_energy_breakdown`],
//! [`CanonicalTemporalWaveOperator::energy_at`],
//! [`CanonicalTemporalWaveOperator::restoring_energy`] and
//! [`CanonicalTemporalWaveOperator::nonlinear_strength`], term for term and
//! in the same order, so a reading comes out bit for bit as those do
//! however it is cut. A field-law node's map is inverted once for both its
//! energy and its strength, where the two passes inverted it twice.

use super::*;

/// The fields of a full snapshot the reading reads.
#[derive(Clone, Copy, Debug)]
pub struct CanonicalSnapshotFields<'a> {
    pub primary_flux: &'a [f64],
    pub complementary_flux: &'a [Point2],
    /// The thin gaps' jumps and the outgoing boundary's lanes, in that
    /// order; an oscillator's `r` is not among them.
    pub auxiliary: &'a [f64],
    /// The integrated field `r`, which a restoring store needs, or empty.
    pub integrated: &'a [f64],
}

/// The maps a reading reads the bulk through: a generation's temporal
/// operator with the runtime and the time of the snapshot.
#[derive(Clone, Copy)]
pub struct CanonicalReadingMaps<'a> {
    pub operator: &'a CanonicalTemporalWaveOperator,
    pub runtime: &'a CanonicalMaterialRuntimeState,
    pub time: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadingStage {
    FixedPrimary(usize),
    FixedComplementary(usize),
    Mass(usize),
    Primary(usize),
    Complementary(usize),
    Auxiliary,
    Restoring(usize),
    Done,
}

/// One snapshot's reading under way. It holds no operator: each
/// [`advance`](Self::advance) is handed the operator and maps it began with.
#[derive(Clone, Debug)]
pub struct CanonicalEnergyReading {
    stage: ReadingStage,
    /// Whether the bulk is read through the maps: a coefficient varies in
    /// time or follows its field. Otherwise the fixed breakdown's is the
    /// one the maps would read.
    mapped: bool,
    field_laws: bool,
    restoring: bool,
    /// Whether the snapshot can report an energy at all: its lanes match
    /// the operator, and a restoring store has its `r`.
    readable: bool,
    energy_failed: bool,
    strength_failed: bool,
    fixed_primary: f64,
    fixed_complementary: f64,
    thin_gap: f64,
    outgoing: f64,
    mass: Vec<f64>,
    mapped_primary: f64,
    mapped_complementary: f64,
    restoring_energy: f64,
    terms: Vec<ConstitutiveTerm>,
    strengths: Vec<CanonicalNonlinearStrength>,
}

impl CanonicalEnergyReading {
    /// A reading of `fields` on `operator`, through `maps` where the
    /// generation has a temporal operator that departs from the authored
    /// coefficients (a time law, a field law or a restoring law).
    pub fn new(
        operator: &CanonicalWaveOperator,
        maps: Option<CanonicalReadingMaps<'_>>,
        fields: CanonicalSnapshotFields<'_>,
    ) -> Self {
        let temporal = maps.map(|maps| maps.operator);
        let mapped = temporal
            .is_some_and(|temporal| temporal.has_temporal_laws() || temporal.has_field_laws());
        let field_laws = temporal.is_some_and(CanonicalTemporalWaveOperator::has_field_laws);
        let restoring = temporal.is_some_and(CanonicalTemporalWaveOperator::has_restoring);
        let fits = |operator: &CanonicalWaveOperator| {
            fields.primary_flux.len() == operator.degrees_of_freedom()
                && fields.complementary_flux.len() == operator.complementary_degrees_of_freedom()
        };
        let fluxes = fits(operator) && temporal.is_none_or(|temporal| fits(temporal.base()));
        let lanes = operator.thin_gap_samples().len()
            + operator
                .outgoing_boundary()
                .map_or(0, |boundary| boundary.auxiliary_count());
        let readable = fluxes
            && fields.auxiliary.len() == lanes
            && (!restoring || fields.integrated.len() == operator.degrees_of_freedom());
        let stage = if !fluxes || (!readable && !field_laws) {
            ReadingStage::Done
        } else if !mapped {
            ReadingStage::FixedPrimary(0)
        } else if !field_laws {
            ReadingStage::Mass(0)
        } else {
            ReadingStage::Primary(0)
        };
        Self {
            stage,
            mapped,
            field_laws,
            restoring,
            readable,
            energy_failed: false,
            strength_failed: !fluxes,
            fixed_primary: 0.0,
            fixed_complementary: 0.0,
            thin_gap: 0.0,
            outgoing: 0.0,
            mass: if mapped && !field_laws {
                vec![0.0; operator.degrees_of_freedom()]
            } else {
                Vec::new()
            },
            mapped_primary: 0.0,
            mapped_complementary: 0.0,
            restoring_energy: 0.0,
            terms: Vec::new(),
            strengths: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        self.stage == ReadingStage::Done
    }

    /// Reads about `units` more nodes, samples or contributions, the
    /// thin gaps and outgoing lanes as one; true once the reading is done.
    /// `operator`, `maps` and `fields` must be those it began with.
    pub fn advance(
        &mut self,
        operator: &CanonicalWaveOperator,
        maps: Option<CanonicalReadingMaps<'_>>,
        fields: CanonicalSnapshotFields<'_>,
        units: usize,
    ) -> bool {
        let mut left = units.max(1);
        while left > 0 && !self.done() {
            let taken = match self.stage {
                ReadingStage::FixedPrimary(start) => {
                    let end = start
                        .saturating_add(left)
                        .min(operator.degrees_of_freedom());
                    for (flux, mass) in fields.primary_flux[start..end]
                        .iter()
                        .zip(&operator.primary_mass()[start..end])
                    {
                        self.fixed_primary += 0.5 * flux * flux / mass;
                    }
                    self.stage = if end < operator.degrees_of_freedom() {
                        ReadingStage::FixedPrimary(end)
                    } else {
                        ReadingStage::FixedComplementary(0)
                    };
                    end - start
                }
                ReadingStage::FixedComplementary(start) => {
                    let count = operator.complementary_degrees_of_freedom();
                    let end = start.saturating_add(left).min(count);
                    for (flux, sample) in fields.complementary_flux[start..end]
                        .iter()
                        .zip(&operator.constitutive_samples()[start..end])
                    {
                        self.fixed_complementary += 0.5
                            * sample.integration_weight
                            * flux.dot(sample.complementary_inverse.apply(*flux));
                    }
                    self.stage = if end < count {
                        ReadingStage::FixedComplementary(end)
                    } else {
                        ReadingStage::Auxiliary
                    };
                    end - start
                }
                ReadingStage::Mass(start) => {
                    let Some(maps) = maps else {
                        return self.fail_both();
                    };
                    let contributions = maps.operator.base().primary_contributions();
                    let end = start.saturating_add(left).min(contributions.len());
                    for (index, contribution) in
                        contributions.iter().enumerate().take(end).skip(start)
                    {
                        let sample = maps.operator.primary.at(index);
                        let Ok((factor, _)) = coefficient_factor_and_rate(
                            sample.coefficient,
                            maps.time,
                            maps.runtime,
                        ) else {
                            return self.fail_both();
                        };
                        let reference =
                            contribution.geometric_weight * contribution.reference_coefficient;
                        self.mass[contribution.node as usize] += reference * factor;
                    }
                    self.stage = if end < contributions.len() {
                        ReadingStage::Mass(end)
                    } else {
                        ReadingStage::Primary(0)
                    };
                    end - start
                }
                ReadingStage::Primary(start) => {
                    let Some(maps) = maps else {
                        return self.fail_both();
                    };
                    let nodes = maps.operator.base().degrees_of_freedom();
                    let end = start.saturating_add(left).min(nodes);
                    for node in start..end {
                        if self.read_node(maps, node, fields.primary_flux[node]) {
                            return true;
                        }
                    }
                    self.stage = if end < nodes {
                        ReadingStage::Primary(end)
                    } else {
                        ReadingStage::Complementary(0)
                    };
                    end - start
                }
                ReadingStage::Complementary(start) => {
                    let Some(maps) = maps else {
                        return self.fail_both();
                    };
                    let count = maps.operator.base().complementary_degrees_of_freedom();
                    let end = start.saturating_add(left).min(count);
                    for index in start..end {
                        if self.read_sample(maps, index, fields.complementary_flux[index]) {
                            return true;
                        }
                    }
                    self.stage = if end < count {
                        ReadingStage::Complementary(end)
                    } else if self.readable {
                        ReadingStage::Auxiliary
                    } else {
                        ReadingStage::Done
                    };
                    end - start
                }
                ReadingStage::Auxiliary => {
                    let gaps = operator.thin_gap_samples();
                    for (jump, sample) in fields.auxiliary[..gaps.len()].iter().zip(gaps) {
                        self.thin_gap += 0.5 * sample.stiffness * jump * jump;
                    }
                    for value in &fields.auxiliary[gaps.len()..] {
                        self.outgoing += 0.5 * value * value;
                    }
                    self.stage = if self.restoring {
                        ReadingStage::Restoring(0)
                    } else {
                        ReadingStage::Done
                    };
                    fields.auxiliary.len().max(1)
                }
                ReadingStage::Restoring(start) => {
                    let Some(maps) = maps else {
                        return self.fail_both();
                    };
                    let contributions = maps.operator.base().primary_contributions();
                    let end = start.saturating_add(left).min(contributions.len());
                    for (index, contribution) in
                        contributions.iter().enumerate().take(end).skip(start)
                    {
                        self.restoring_energy += contribution.geometric_weight
                            * contribution.reference_coefficient
                            * maps
                                .operator
                                .primary
                                .at(index)
                                .restoring
                                .potential(fields.integrated[contribution.node as usize]);
                    }
                    self.stage = if end < contributions.len() {
                        ReadingStage::Restoring(end)
                    } else {
                        ReadingStage::Done
                    };
                    end - start
                }
                ReadingStage::Done => 0,
            };
            left = left.saturating_sub(taken.max(1));
        }
        self.done()
    }

    /// One node's energy through its map, and where a law follows the field,
    /// each such law's response; true where it failed and the reading is
    /// done.
    fn read_node(&mut self, maps: CanonicalReadingMaps<'_>, node: usize, flux: f64) -> bool {
        let temporal = maps.operator;
        if !self.field_laws {
            let mass = self.mass[node];
            if !(mass.is_finite() && mass > 0.0) {
                return self.fail_energy();
            }
            self.mapped_primary += 0.5 * flux * flux / mass;
            return false;
        }
        let contributions = temporal.base().primary_contributions();
        let range = temporal.primary_range(node);
        self.terms.clear();
        for index in &temporal.node_contributions[range.clone()] {
            let contribution = &contributions[*index as usize];
            let sample = temporal.primary.at(*index as usize);
            let Ok((factor, _)) =
                coefficient_factor_and_rate(sample.coefficient, maps.time, maps.runtime)
            else {
                return self.fail_both();
            };
            let reference = contribution.geometric_weight * contribution.reference_coefficient;
            self.terms.push(ConstitutiveTerm {
                coefficient: reference * factor,
                law: sample.coefficient.law.field,
            });
        }
        let site = ConstitutiveSite::new(&self.terms);
        let Ok(field) = signed_inverse(site, flux) else {
            return self.fail_both();
        };
        self.mapped_primary += site.energy(flux.abs(), field.abs());
        if !field.is_finite() {
            self.strength_failed = true;
        }
        for index in &temporal.node_contributions[range] {
            let coefficient = temporal.primary.at(*index as usize).coefficient;
            if coefficient.law.field == FieldLawValues::Linear {
                continue;
            }
            let response = coefficient.law.field_departure(field.abs());
            let found = strength_slot(&mut self.strengths, coefficient.material);
            if response.abs() > found.primary.abs() {
                found.primary = response;
            }
        }
        false
    }

    /// One sample's energy through its map and its law's response; true
    /// where it failed and the reading is done.
    fn read_sample(&mut self, maps: CanonicalReadingMaps<'_>, index: usize, flux: Point2) -> bool {
        let temporal = maps.operator;
        let base = &temporal.base().constitutive_samples()[index];
        let coefficient = temporal.complementary.at(index).coefficient;
        if coefficient.law.field != FieldLawValues::Linear {
            let Ok((term, _)) = temporal.complementary_term_at(index, maps.time, maps.runtime)
            else {
                return self.fail_both();
            };
            let Ok(field) = radial_inverse(term, flux, coefficient, maps.runtime) else {
                return self.fail_both();
            };
            let site_terms = [term];
            let site = ConstitutiveSite::new(&site_terms);
            self.mapped_complementary +=
                base.integration_weight * site.energy(flux.norm(), field.norm());
            if !field.finite() {
                self.strength_failed = true;
            }
            let response = coefficient.law.field_departure(field.norm());
            let found = strength_slot(&mut self.strengths, coefficient.material);
            if response.abs() > found.complementary.abs() {
                found.complementary = response;
            }
            return false;
        }
        let Ok((factor, _)) = coefficient_factor_and_rate(coefficient, maps.time, maps.runtime)
        else {
            return self.fail_both();
        };
        let applied = base.complementary_inverse.apply(flux);
        let reference = 0.5 * base.integration_weight * flux.dot(applied);
        self.mapped_complementary += reference / factor;
        if self.field_laws && !(applied / factor).finite() {
            self.strength_failed = true;
        }
        false
    }

    fn fail_energy(&mut self) -> bool {
        self.energy_failed = true;
        if !self.field_laws {
            self.stage = ReadingStage::Done;
            return true;
        }
        false
    }

    fn fail_both(&mut self) -> bool {
        self.energy_failed = true;
        self.strength_failed = true;
        self.stage = ReadingStage::Done;
        true
    }

    /// The stored energy, once the reading is done: `None` where the
    /// snapshot cannot report one or its maps failed.
    pub fn energy(&self) -> Option<f64> {
        if !self.done() || !self.readable || self.energy_failed {
            return None;
        }
        let bulk = if self.mapped {
            let (primary, complementary) = (self.mapped_primary, self.mapped_complementary);
            let bulk = primary + complementary;
            if !(primary.is_finite() && complementary.is_finite() && bulk.is_finite()) {
                return None;
            }
            bulk
        } else {
            self.fixed_primary + self.fixed_complementary
        };
        Some(bulk + self.thin_gap + self.outgoing + self.restoring_energy)
    }

    /// Each field-dependent material's peak response, once the reading is
    /// done; empty without a field law or where a map failed.
    pub fn strengths(&self) -> &[CanonicalNonlinearStrength] {
        if !self.done() || !self.field_laws || self.strength_failed {
            return &[];
        }
        &self.strengths
    }
}

/// `material`'s entry among `strengths`, added in the order materials are
/// first met.
fn strength_slot(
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
