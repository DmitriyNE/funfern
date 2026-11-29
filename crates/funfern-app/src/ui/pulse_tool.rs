//! The pulse tool: whether a click in the viewport sends a pulse, and the
//! pulse it sends.

pub(super) struct PulseTool {
    pub(super) armed: bool,
    pub(super) amplitude: f32,
    pub(super) width: f32,
}

impl Default for PulseTool {
    fn default() -> Self {
        Self {
            armed: false,
            amplitude: 1.0,
            width: 0.06,
        }
    }
}
