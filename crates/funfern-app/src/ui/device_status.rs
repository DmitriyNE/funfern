//! What the device said of itself at the last frame: its status, the passes
//! it dispatched, the memory it holds, the steps it owes, and whether it
//! refused the grid filter.

pub(super) struct DeviceStatus {
    pub(super) status: &'static str,
    /// The grid filter is asked for but the running generation does not admit
    /// it; see [`crate::canonical_gpu::CanonicalGpuRequest::grid_scale_filter_refused`].
    pub(super) grid_filter_refused: bool,
    pub(super) dispatches: u64,
    /// The running generation's steady device memory, in bytes.
    pub(super) steady_bytes: Option<usize>,
    /// Steps asked of the solver and not yet completed.
    pub(super) step_backlog: u64,
}

impl Default for DeviceStatus {
    fn default() -> Self {
        Self {
            status: "loading",
            grid_filter_refused: false,
            dispatches: 0,
            steady_bytes: None,
            step_backlog: 0,
        }
    }
}
