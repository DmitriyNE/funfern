//! Real-device validation of a field-dependent medium (Stage 9).
//!
//! The Stage 8 CPU reference inverts the assembled Kerr and saturable maps at
//! every node and quadrature sample; the device now does the same in f32,
//! with a safeguarded Newton under the Stage 8 device tolerance. This gate
//! steps a strong field - both maps tens of percent from linear - on both and
//! compares the canonical state.
//!
//! `NONLINEAR_PUMPED=1` adds a parametric pump on the Kerr row, so the
//! coefficient the inverse divides by also moves in time.
//!
//! `NONLINEAR_FORCED=1` composes a volume source, a harmonic prescribed wall
//! and both loss channels with the pumped medium; `NONLINEAR_GAP=1` a stiff
//! thin gap across it. Each is a stage the device writes through the maps.
//!
//! `NONLINEAR_WALL=1` or `=2` replaces the reflecting walls with a first- or
//! second-order outgoing wall, so the Kerr trace kicks through its discrete
//! gradient: a scalar Newton at an absorbing node, or a budget of Newton
//! linearizations around the linear trace solve, its halves reading the field
//! `U(Q)` under the default trapezoid wall step: the medium's saturable
//! stiffness brings the kick form, whose rate then carries the wall's.
//! `NONLINEAR_WALL_STEP=half-kicks` steps the wall by the half kicks instead,
//! the reference and the device alike. Either way the wall's loss lane is
//! held to the reference's sum.
//!
//! `NONLINEAR_FILTER=1` turns the resident grid filter on, so the device
//! freezes every site's tangent and filters every sixteenth step beside
//! whatever else is composed, against the reference's
//! `apply_grid_filter_with_forcing`. `NONLINEAR_LINEAR=1` drops the field
//! laws and keeps the pump, which is the driven linear filter beside the same
//! compositions. `NONLINEAR_AMPLITUDE` scales the initial field (default 1).
//!
//! `NONLINEAR_SHORT_WAVE=α` gives the medium a short-wave loss, so the
//! viscous stress is applied through the field law's own map, and the primary
//! loss lane, which carries what it takes, is held to the reference's sum.

#[path = "support/check.rs"]
mod check;
use check::within;
use std::time::Instant;

use bevy::{app::AppExit, prelude::*, render::storage::ShaderBuffer};
use funfern_app::canonical_gpu::{
    CanonicalGpuClock, CanonicalGpuDisplay, CanonicalGpuPlan, CanonicalGpuRequest,
    CanonicalWaveGpuPlugin,
};
use funfern_app::wave_gpu::WaveGpuPlugin;
use funfern_core::TopologyWaveModel;
use funfern_core::test_scenes::*;
use funfern_core::{
    CANONICAL_GRID_FILTER_STRENGTH, CanonicalForcing, CanonicalSource,
    CanonicalTemporalWaveOperator, CanonicalTemporalWaveState, CanonicalWallStep, CoefficientLaw,
    DampingLaw, FieldLaw, GRID_SCALE_FILTER_CADENCE, LossChannel, MeshingOptions,
    OuterBoundaryCondition, Point2, RateLaw, ScalarField, TimeDrive, TimeSignal, TopologyScene,
};

const TOTAL_STEPS: u64 = 200;

#[derive(Resource)]
struct Pending {
    plan: Option<CanonicalGpuPlan>,
    filter: bool,
}

#[derive(Resource)]
struct Expected {
    primary: Vec<f64>,
    complementary: Vec<Point2>,
    /// The reference's summed primary and short-wave loss lanes, which the
    /// device books together, when a short-wave loss is authored.
    lost: Option<f64>,
    /// The reference's summed wall loss, behind an outgoing wall.
    escaped: Option<f64>,
    /// The reference's field at the last step, which the device reads from
    /// its own flux for the painter (`paint_node_fields`) where a coefficient
    /// varies in time or follows its field, and the device's error against
    /// it once a live copy of that step carried its read.
    field: Option<Vec<f64>>,
    painted: Option<f64>,
    started: Instant,
    deadline: Instant,
    finished: bool,
    failed: bool,
}

fn main() -> AppExit {
    let flag = |name: &str| std::env::var(name).is_ok_and(|value| value == "1");
    let forced = flag("NONLINEAR_FORCED");
    let gap = flag("NONLINEAR_GAP");
    let filter = flag("NONLINEAR_FILTER");
    let linear_medium = flag("NONLINEAR_LINEAR");
    let pumped = flag("NONLINEAR_PUMPED") || forced || gap || linear_medium;
    let wall = match std::env::var("NONLINEAR_WALL").as_deref() {
        Ok("1") => OuterBoundaryCondition::FirstOrderOutgoing,
        Ok("2") => OuterBoundaryCondition::SecondOrderOutgoing,
        _ => OuterBoundaryCondition::Reflecting,
    };
    let short_wave = std::env::var("NONLINEAR_SHORT_WAVE")
        .ok()
        .map(|alpha| alpha.parse::<f64>().expect("a short-wave loss α"));
    let mut scene = TopologyScene::default();
    if let Some(alpha) = short_wave {
        scene.materials[0].short_wave_loss = alpha;
    }
    if forced {
        let channel = |rate: f64| LossChannel {
            base_rate: ScalarField::constant(rate),
            law: DampingLaw {
                rate: RateLaw::Constant,
                drive: TimeDrive::None,
                gate: None,
            },
        };
        scene.materials[0].electric_loss = Some(channel(0.4));
        scene.materials[0].magnetic_loss = Some(channel(0.25));
    }
    if gap {
        add_baffle(
            &mut scene,
            funfern_core::CurveId(1),
            vec![
                Point2::new(-0.65, 0.0),
                Point2::new(-0.2, 0.0),
                Point2::new(0.2, 0.0),
                Point2::new(0.65, 0.0),
            ],
            funfern_core::test_scenes::thin_gap(120.0),
        );
    }
    if !linear_medium {
        scene.materials[0].mass_law.field = FieldLaw::Polynomial {
            chi1: ScalarField::constant(0.0),
            chi2: ScalarField::constant(0.8),
            amplitude_bound: None,
        };
        scene.materials[0].stiffness_law.field = FieldLaw::Saturable {
            chi: ScalarField::constant(6.0),
            saturation: ScalarField::constant(0.3),
        };
    }
    if pumped {
        scene.materials[0].mass_law.drive = TimeDrive::ParametricPump {
            depth: ScalarField::constant(0.2),
            frequency_hz: ScalarField::constant(1.1),
            phase_radians: ScalarField::constant(0.3),
        };
    }
    let mut fixed_scene = scene.clone();
    for material in &mut fixed_scene.materials {
        material.mass_law = CoefficientLaw::linear();
        material.stiffness_law = CoefficientLaw::linear();
    }
    let mesh = meshed(
        &fixed_scene,
        1,
        MeshingOptions {
            target_edge_length: 0.1,
            ..MeshingOptions::default()
        },
    )
    .expect("nonlinear mesh");
    let scalar = assembled(&mesh, &fixed_scene, wall).expect("nonlinear scalar operator");
    let operator = CanonicalTemporalWaveOperator::compile(
        &mesh,
        &scalar,
        TopologyWaveModel::from_topology_scene(&scene),
        1,
    )
    .expect("nonlinear operator");
    assert_eq!(operator.has_field_laws(), !linear_medium);
    let base = operator.base();
    let mut forcing = CanonicalForcing::none(base);
    if forced {
        let mut prescribed = vec![None; base.degrees_of_freedom()];
        for (node, point) in base.node_points().iter().enumerate() {
            if point.x < -0.999 {
                prescribed[node] = Some(TimeSignal::harmonic(0.2, 0.15, 1.3, 0.2));
            }
        }
        forcing = CanonicalForcing::from_prescribed(base, prescribed).expect("prescribed wall");
        forcing
            .push_source(
                CanonicalSource::direct(
                    base,
                    base.primary_mass().to_vec(),
                    TimeSignal::harmonic(0.0, 0.6, 1.4, 0.35),
                )
                .expect("volume source"),
            )
            .expect("push volume source");
    }

    let time_step = 0.4 * operator.maximum_time_step();
    let scale = std::env::var("NONLINEAR_AMPLITUDE")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(1.0);
    // A field of about 0.5 and a complementary field of about 0.3: Kerr is
    // 20% above linear at the peak, the saturable row well into its knee.
    let primary = base
        .primary_mass()
        .iter()
        .zip(base.node_points())
        .map(|(mass, point)| {
            let u = scale * 0.5 * (1.4 * point.x - 0.9 * point.y).sin();
            mass * (1.0 + 0.8 * u * u) * u
        })
        .collect::<Vec<_>>();
    let potential = base
        .node_points()
        .iter()
        .map(|point| scale * 0.3 * (0.8 * point.x + 1.2 * point.y).cos())
        .collect::<Vec<_>>();
    let complementary = base
        .compatible_flux(&potential)
        .expect("compatible nonlinear flux");
    let wall_step = match std::env::var("NONLINEAR_WALL_STEP").as_deref() {
        Ok("half-kicks") => CanonicalWallStep::HalfKicks,
        Ok(other) => panic!("NONLINEAR_WALL_STEP takes only half-kicks, not {other}"),
        Err(_) => CanonicalWallStep::default(),
    };
    let state = CanonicalTemporalWaveState::new(&operator, time_step, primary, complementary)
        .expect("nonlinear state")
        .pinned(&operator, &forcing)
        .expect("pinned nonlinear state")
        .with_wall_step(wall_step);

    let mut oracle = state.clone();
    let initial = oracle.energy(&operator).expect("initial energy");
    let (mut filters, mut skipped, mut removed) = (0, 0, 0.0);
    let mut lost = 0.0;
    let mut escaped = 0.0;
    for step in 1..=TOTAL_STEPS {
        let accounting = oracle
            .step_with_forcing(&operator, &forcing)
            .expect("f64 nonlinear step");
        lost += accounting.primary_loss + accounting.short_wave_loss;
        escaped += accounting.boundary_loss;
        if filter && step.is_multiple_of(GRID_SCALE_FILTER_CADENCE) {
            filters += 1;
            // A candidate that gains energy is not taken, on either side.
            match oracle.apply_grid_filter_with_forcing(
                &operator,
                &forcing,
                CANONICAL_GRID_FILTER_STRENGTH,
            ) {
                Ok(energy) => removed += energy,
                Err(_) => skipped += 1,
            }
        }
    }
    if filter {
        println!(
            "nonlinear gate: {filters} resident filters, {skipped} not taken, removing \
             {removed:.4e} of {initial:.4e}"
        );
    }
    let linear = operator
        .base()
        .primary_field(oracle.primary_flux())
        .expect("linear read");
    let nonlinear_field = operator
        .primary_field_at(oracle.primary_flux(), oracle.time(), oracle.runtime())
        .expect("nonlinear read");
    let departure = linear
        .iter()
        .zip(&nonlinear_field)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1e-9))
        .fold(0.0_f64, f64::max);

    let clock = CanonicalGpuClock::initial(time_step).expect("nonlinear clock");
    let plan = CanonicalGpuPlan::compile_temporal(&operator, &state, &forcing, clock)
        .expect("nonlinear GPU plan");
    println!(
        "{} gate{}{}{}{}: {} Q, {} b, {TOTAL_STEPS} steps; energy {initial:.4e}; the field sits \
         up to {:.0}% from its linear read",
        if linear_medium {
            "driven linear"
        } else {
            "nonlinear"
        },
        if pumped { " (pumped)" } else { "" },
        if forced { " + source, pins, loss" } else { "" },
        short_wave.map_or(String::new(), |alpha| format!(" + short-wave loss {alpha}")),
        match wall {
            OuterBoundaryCondition::FirstOrderOutgoing => " + first-order wall",
            OuterBoundaryCondition::SecondOrderOutgoing => " + second-order wall",
            _ =>
                if gap {
                    " + thin gap"
                } else {
                    ""
                },
        },
        plan.node_count,
        plan.sample_count,
        100.0 * departure
    );

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "funfern nonlinear validation".into(),
            visible: false,
            resolution: (64, 64).into(),
            ..default()
        }),
        ..default()
    }))
    .add_plugins(WaveGpuPlugin)
    .add_plugins(CanonicalWaveGpuPlugin)
    .insert_resource(Pending {
        plan: Some(plan),
        filter,
    })
    .insert_resource(Expected {
        primary: oracle.primary_flux().to_vec(),
        complementary: oracle.complementary_flux().to_vec(),
        lost: short_wave.map(|_| lost),
        escaped: base.has_walls().then_some(escaped),
        field: (operator.has_temporal_laws() || operator.has_field_laws())
            .then(|| nonlinear_field.clone()),
        painted: None,
        started: Instant::now(),
        deadline: check::deadline(120),
        finished: false,
        failed: false,
    })
    .add_systems(Startup, install)
    .add_systems(Update, drive)
    .run()
}

fn install(
    mut commands: Commands,
    mut pending: ResMut<Pending>,
    mut assets: ResMut<Assets<ShaderBuffer>>,
    mut canonical: ResMut<CanonicalGpuRequest>,
) {
    canonical.set_grid_scale_filter(pending.filter);
    canonical.install(
        &mut assets,
        &mut commands,
        pending.plan.take().expect("one plan"),
    );
    canonical.request_steps(TOTAL_STEPS);
    commands.spawn(Camera2d);
}

fn drive(
    mut request: ResMut<CanonicalGpuRequest>,
    display: Res<CanonicalGpuDisplay>,
    mut expected: ResMut<Expected>,
    mut exit: MessageWriter<AppExit>,
) {
    if expected.finished {
        exit.write(if expected.failed {
            AppExit::error()
        } else {
            AppExit::Success
        });
        return;
    }
    if Instant::now() >= expected.deadline || request.stats().failure() != 0 {
        eprintln!(
            "nonlinear validation timed out or failed: status {}",
            request.stats().failure()
        );
        expected.failed = true;
        expected.finished = true;
        return;
    }
    if request.stats().completed_steps() < TOTAL_STEPS {
        return;
    }
    // The painted field a live copy of the last step carries, read before a
    // snapshot replaces that copy as the latest.
    if expected.painted.is_none()
        && let Some(field) = &expected.field
        && let Some((step, painted)) = display.painted_field()
        && step == TOTAL_STEPS
    {
        let error = relative_l2(
            painted.iter().map(|value| f64::from(*value)),
            field.iter().copied(),
        );
        expected.painted = Some(error);
    }
    if !request.request_full_state_readback() && display.full_readbacks == 0 {
        return;
    }
    if expected.field.is_some() && expected.painted.is_none() {
        return;
    }
    // Both lanes, or the complementary comparison below runs before the
    // readback has populated that lane and passes by measuring nothing.
    if display.primary_flux.len() != expected.primary.len()
        || display.complementary_flux.len() != expected.complementary.len()
    {
        return;
    }
    let primary = relative_l2(
        display.primary_flux.iter().map(|value| f64::from(*value)),
        expected.primary.iter().copied(),
    );
    let complementary = relative_l2(
        display
            .complementary_flux
            .iter()
            .flat_map(|value| value.iter().map(|lane| f64::from(*lane))),
        expected
            .complementary
            .iter()
            .flat_map(|value| [value.x, value.y]),
    );
    println!(
        "nonlinear errors after {:.2} ms: Q {primary:.3e}, b {complementary:.3e}",
        expected.started.elapsed().as_secs_f64() * 1_000.0
    );
    expected.finished = true;
    // The Stage 0 f32 gate. A stage that read a linear map would miss by the
    // departure printed above, which is tens of percent.
    if !within(primary, 3.0e-5) || !within(complementary, 3.0e-5) {
        expected.failed = true;
    }
    // The painted field, read through the same maps from the same flux,
    // under the same gate.
    if let Some(painted) = expected.painted {
        println!("nonlinear painted field: {painted:.3e} against the reference's");
        if !within(painted, 3.0e-5) {
            expected.failed = true;
        }
    }
    // The device charges the viscosity at the field of the mean flux, the
    // reference by the store's exact difference, and an f32 lane accumulates
    // every step's rounding: the M1 Max reads 1.1e-6 at most, held to 1e-5.
    // Beside a first-order wall in the kick form, a wall rate read before
    // the short-wave split's first half read 3.0e-5 (GPU-14 of the
    // 2026-10-20 review).
    if let Some(lost) = expected.lost {
        let error = (f64::from(display.accounting[2]) - lost).abs() / lost.abs().max(1.0e-12);
        println!(
            "nonlinear loss lane: {:.6e} against {lost:.6e} ({error:.2e})",
            display.accounting[2]
        );
        if !within(error, 1.0e-5) {
            expected.failed = true;
        }
    }
    // The wall's lane books what the reference's does, each kick's by the
    // same quadrature: within 5e-7 under either wall step.
    if let Some(escaped) = expected.escaped {
        let error = (f64::from(display.accounting[4]) - escaped).abs() / escaped.abs().max(1.0e-12);
        println!(
            "nonlinear wall lane: {:.6e} against {escaped:.6e} ({error:.2e})",
            display.accounting[4]
        );
        if !within(error, 1.0e-5) {
            expected.failed = true;
        }
    }
}

fn relative_l2(
    actual: impl Iterator<Item = f64>,
    expected: impl Iterator<Item = f64> + Clone,
) -> f64 {
    let scale = expected
        .clone()
        .map(|value| value * value)
        .sum::<f64>()
        .max(1.0e-30);
    let difference = actual
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum::<f64>();
    (difference / scale).sqrt()
}
