//! The app: its document model and file schema, which the examples and the
//! tests reach, and the app itself, which two binaries run: the shipped
//! `funfern-app` (`main.rs`) and `funfern-fixtures` (`bin/funfern-fixtures.rs`),
//! the same app with the end-to-end driver added (`Build::Fixtures`).

// The threaded web build is nightly, for `-Zbuild-std`; an allocation failure
// reaches no panic hook, so it takes its own (`record_worker_aborts`).
#![cfg_attr(
    all(target_arch = "wasm32", feature = "browser-threads"),
    feature(alloc_error_hook)
)]

pub mod adaptation;
pub mod canonical_gpu;
mod capture;
pub mod document;
pub mod drawn_pacing;
mod field_paint;
#[allow(dead_code)]
mod files;
pub mod gpu_frame_timer;
mod live_resources;
mod material_overlay;
mod paced_readback;
pub mod picture_playout;
mod recording;
mod recovery;
#[allow(dead_code)]
mod sharing;
mod stopped;
pub mod topology_editor;
pub mod topology_examples;
pub mod topology_persistence;
pub mod topology_runtime;
pub mod topology_viewport;
mod ui;
pub mod wave_gpu;

use bevy::prelude::*;
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

/// What this build was built from, stamped by `build.rs`: the commit, or what
/// CI named. The page carries it as `data-funfern-build` on its root element,
/// the diagnostics window shows it, and `--version` prints it.
pub(crate) const BUILD_ID: &str = env!("FUNFERN_BUILD_ID");

/// Which binary runs the app: the shipped `funfern-app`, or
/// `funfern-fixtures`, the same app with the end-to-end driver added
/// (`ui::e2e`), chosen by `FUNFERN_E2E=<fixture>` natively and by
/// `?e2e=<fixture>` in the browser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    Shipped,
    Fixtures,
}

/// Bevy's task pools on `cores`, the async compute pool given four threads.
/// Natively, but on macOS, Bevy creates every queued render and compute
/// pipeline on that pool, a quarter of the cores by default: one thread on
/// CI's four-core runner, where lavapipe took 22 s to create the app's ~95
/// pipelines before the field paint's first frame, against 2 to 5 s on four
/// (2026-11-25). The compute pool, which runs the app's systems, keeps the
/// threads Bevy would have given it, and the extra ones idle once the
/// pipelines are made. macOS and the browser create a pipeline as it is
/// queued, and keep Bevy's pools.
#[cfg_attr(any(target_arch = "wasm32", target_os = "macos"), allow(dead_code))]
fn pipeline_task_pools(cores: usize) -> bevy::app::TaskPoolOptions {
    // Bevy's share of the cores at `percent`, rounded as its plugin rounds.
    let share = |percent: f32| {
        let proportion = cores as f32 * percent;
        let whole = proportion as usize;
        if proportion - whole as f32 >= 0.5 {
            whole + 1
        } else {
            whole
        }
    };
    let io = share(0.25).min(cores).clamp(1, 4);
    let remaining = cores.saturating_sub(io);
    let async_compute = share(0.25).min(remaining).clamp(1, 4);
    let compute = share(1.0)
        .min(remaining.saturating_sub(async_compute))
        .max(1);
    let mut options = bevy::app::TaskPoolOptions::default();
    options.async_compute.min_threads = 4;
    options.async_compute.max_threads = 4;
    options.compute.min_threads = compute;
    options
}

/// Runs the app; answers how it exited, which the native build makes its
/// process's status: an end-to-end fixture's verdict, or a render error Bevy
/// quit on.
fn run_app(build: Build) -> AppExit {
    let mut app = App::new();
    let plugins = DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "funfern · wave playground".into(),
            canvas: Some("#funfern".into()),
            fit_canvas_to_parent: true,
            resolution: (1280, 800).into(),
            ..default()
        }),
        ..default()
    });
    #[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
    let plugins = plugins.set(bevy::app::TaskPoolPlugin {
        task_pool_options: pipeline_task_pools(
            std::thread::available_parallelism().map_or(1, |cores| cores.get()),
        ),
    });
    app.add_plugins(plugins);
    #[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
    record_worker_aborts();
    app.add_plugins(EguiPlugin::default())
        .add_plugins(field_paint::FieldPaintPlugin)
        .add_plugins(wave_gpu::WaveGpuPlugin)
        .add_plugins(canonical_gpu::CanonicalWaveGpuPlugin)
        // A lost device or a rendering error stops rendering and is told, in
        // place of Bevy's quit (`stopped`).
        .insert_resource(stopped::handler())
        .init_resource::<ui::Playground>()
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn(Camera2d);
        })
        .add_systems(Update, stopped::announce)
        .add_systems(EguiPrimaryContextPass, ui::frame)
        // What the thread waited between frames, which the cooperative jobs
        // borrow from (`Pacing::frame_lends`).
        .add_systems(First, ui::frame_began)
        .add_systems(Last, ui::frame_work_ended)
        // The autosave's debounce yields to a close, an exit, a quit and a
        // page that leaves (`ui::session`).
        .add_systems(Last, ui::autosave_at_exit.after(bevy::window::ExitSystems));
    let unsaved = app.world().resource::<ui::Playground>().unsaved();
    #[cfg(target_arch = "wasm32")]
    ui::flush_when_the_page_leaves(unsaved.clone());
    app.insert_resource(ui::UnsavedGuard(unsaved));
    if build == Build::Fixtures {
        ui::e2e::add(&mut app);
    }
    app.run()
}

/// The native entry: `--version` prints the build and exits, anything else
/// runs the app. `binary` is the binary's own name, for the version line.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_main(binary: &str, build: Build) -> AppExit {
    if std::env::args().any(|argument| argument == "--version") {
        println!("{binary} {} {BUILD_ID}", env!("CARGO_PKG_VERSION"));
        return AppExit::Success;
    }
    run_app(build)
}

/// Writes the build's identity on the page's root element, for whatever
/// loads the page to hold what it got to what it meant to load.
#[cfg(target_arch = "wasm32")]
fn set_browser_build_id() {
    let Some(root) = web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.document_element())
    else {
        return;
    };
    let _ = root.set_attribute("data-funfern-build", BUILD_ID);
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
fn set_browser_worker_status(attribute: &str, status: &str) {
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Some(root) = document.document_element() else {
        return;
    };
    let _ = root.set_attribute(attribute, status);
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub(crate) fn set_browser_preparation_worker_status(status: &str) {
    set_browser_worker_status("data-funfern-preparation-worker", status);
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub(crate) fn set_browser_amr_worker_status(status: &str) {
    set_browser_worker_status("data-funfern-amr-worker", status);
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub(crate) fn set_browser_amr_job_status(status: &str) {
    set_browser_worker_status("data-funfern-amr-job", status);
}

#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub(crate) fn set_browser_gpu_pack_status(status: &str) {
    set_browser_worker_status("data-funfern-gpu-pack", status);
}

/// Records a background worker's abort where the main thread reads it
/// (`ui::BROWSER_BACKGROUND_FAILURE`). With `panic = "abort"` a pool worker
/// that panics or fails an allocation traps, and nothing outside it hears:
/// the pool's message handler is async, so the trap is only an unhandled
/// rejection inside the worker. Both hooks record before they allocate.
///
/// The panic hook is chained, so it goes in once `DefaultPlugins` have set
/// theirs: on the web Bevy's replaces whatever was there.
#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
fn record_worker_aborts() {
    use std::sync::atomic::Ordering;
    std::alloc::set_alloc_error_hook(|layout| {
        ui::BROWSER_BACKGROUND_FAILURE.store(2, Ordering::Release);
        web_sys::console::error_2(
            &"funfern: an allocation failed, bytes:".into(),
            &(layout.size() as f64).into(),
        );
    });
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = ui::BROWSER_BACKGROUND_FAILURE.compare_exchange(
            0,
            1,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        web_sys::console::error_1(&format!("funfern: {info}").into());
        previous(info);
    }));
}

/// The browser entry with the worker pool.
#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
pub fn browser_main(build: Build) {
    set_browser_build_id();
    set_browser_preparation_worker_status("initializing");
    set_browser_amr_worker_status("initializing");
    set_browser_amr_job_status("waiting");
    set_browser_gpu_pack_status("waiting");
    wasm_bindgen_futures::spawn_local(async move {
        // Topology preparation and AMR each own a permanent receiver loop. A
        // third execution slot gives dependent GPU-plan packing the same
        // off-UI-thread placement it has natively; the two receiver loops do
        // not return to Rayon between jobs and therefore cannot lend it a slot.
        const BACKGROUND_WORKERS: usize = 3;
        let worker_ready = shared_memory_growth_visible().await
            && wasm_bindgen_futures::JsFuture::from(wasm_bindgen_rayon::init_thread_pool(
                BACKGROUND_WORKERS,
            ))
            .await
            .is_ok();
        ui::set_browser_background_pool_ready(worker_ready);
        // The page's startup progress reads the count as the preparation
        // worker's status turns, so it goes first.
        set_browser_worker_status(
            "data-funfern-background-workers",
            &if worker_ready { BACKGROUND_WORKERS } else { 0 }.to_string(),
        );
        set_browser_preparation_worker_status(if worker_ready { "ready" } else { "unavailable" });
        set_browser_amr_worker_status(if worker_ready { "ready" } else { "unavailable" });
        run_app(build);
    });
}

/// The page's check of whether this browser's main thread sees a worker grow a
/// shared memory (see `index.html`). Where it does not, the pool's workers
/// growing the memory as they start make the main thread's next bulk copy trap
/// inside the allocator. The page says on the console why it refuses. A page
/// without the check starts the pool as before.
#[cfg(all(target_arch = "wasm32", feature = "browser-threads"))]
async fn shared_memory_growth_visible() -> bool {
    let Some(window) = web_sys::window() else {
        return true;
    };
    let check = js_sys::Reflect::get(&window, &"funfernSharedMemoryGrowthVisible".into())
        .unwrap_or(wasm_bindgen::JsValue::UNDEFINED);
    if check.is_undefined() {
        return true;
    }
    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&check))
        .await
        .is_ok_and(|visible| visible.as_bool() == Some(true))
}

/// The browser entry without the pool.
#[cfg(all(target_arch = "wasm32", not(feature = "browser-threads")))]
pub fn browser_main(build: Build) {
    set_browser_build_id();
    run_app(build);
}

#[cfg(test)]
mod task_pool_tests {
    use super::pipeline_task_pools;

    /// The async compute pool takes four threads on any machine, and the
    /// compute pool the threads Bevy's defaults give it: 25% to I/O and to
    /// async compute, rounded and within 1 to 4 each, the rest to compute.
    #[test]
    fn pipelines_get_four_threads_and_the_systems_keep_theirs() {
        for (cores, compute) in [(1, 1), (2, 1), (4, 2), (10, 4), (16, 8)] {
            let options = pipeline_task_pools(cores);
            assert_eq!(
                (
                    options.async_compute.min_threads,
                    options.async_compute.max_threads
                ),
                (4, 4),
                "{cores} cores"
            );
            assert_eq!(options.compute.min_threads, compute, "{cores} cores");
        }
    }
}
