//! Snapshots and video recordings of the viewport: where each stands, and
//! what the recording under way has said and dropped.

use super::*;
use crate::recording::{self, VideoRecorder};
use bevy::platform::time::Instant;
use bevy_egui::egui::Color32;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicUsize;

pub(super) struct Capture {
    pub(super) snapshot: SnapshotState,
    pub(super) recorder: VideoRecorder,
    pub(super) recording: RecordingState,
    /// When the recording under way started, what it is written to, and the
    /// frames it dropped.
    pub(super) started: Option<Instant>,
    pub(super) description: String,
    pub(super) dropped_frames: u64,
    pub(super) last_requested_slot: Option<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) readback_in_flight: Arc<AtomicUsize>,
}

impl Default for Capture {
    fn default() -> Self {
        Self {
            snapshot: SnapshotState::Idle,
            recorder: VideoRecorder::default(),
            recording: RecordingState::Idle,
            started: None,
            description: String::new(),
            dropped_frames: 0,
            last_requested_slot: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_in_flight: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Capture {
    /// True while a PNG snapshot or a video frame is being taken. The capture
    /// crops to the viewport, so panels and the status bar are outside it by
    /// construction; what has to go is the chrome drawn inside the crop and the
    /// windows that float over it. `browser-checks.md` sets the rule: the field,
    /// the active View overlays, probes and the logo stay, while readouts,
    /// selection emphasis, gizmos, marquees and tool prompts do not.
    pub(super) fn capturing(&self) -> bool {
        matches!(
            self.snapshot,
            SnapshotState::Armed | SnapshotState::Capturing
        ) || matches!(
            self.recording,
            RecordingState::Preparing | RecordingState::Starting | RecordingState::Recording
        )
    }

    /// What the strip says about a recording or snapshot in progress, and
    /// whether it offers Stop.
    pub(super) fn status(&self) -> (Vec<(Color32, String)>, bool) {
        match self.recording {
            RecordingState::SelectingDestination => (
                vec![(GOLD, "Choosing recording destination…".into())],
                false,
            ),
            RecordingState::Requested | RecordingState::Preparing | RecordingState::Starting => {
                (vec![(GOLD, "Preparing recording…".into())], false)
            }
            RecordingState::Recording => {
                let elapsed = self
                    .started
                    .map(recording::elapsed_label)
                    .unwrap_or_else(|| "00:00".into());
                let mut labels = vec![(RED, format!("● REC {elapsed}"))];
                if self.dropped_frames > 0 {
                    labels.push((GOLD, format!("{} dropped", self.dropped_frames)));
                }
                (labels, true)
            }
            RecordingState::Finalizing => (vec![(GOLD, "Finalizing recording…".into())], false),
            _ if self.snapshot != SnapshotState::Idle => {
                (vec![(GOLD, "Capturing snapshot…".into())], false)
            }
            _ => (vec![], false),
        }
    }

    pub(super) fn stop_video(&mut self) {
        match self.recording {
            RecordingState::Requested | RecordingState::Preparing => {
                self.recording = RecordingState::Idle;
            }
            RecordingState::Starting | RecordingState::Recording => {
                self.recorder.stop();
                self.recording = RecordingState::Finalizing;
            }
            _ => {}
        }
    }

    pub(super) fn begin_frame(&mut self) {
        if self.snapshot == SnapshotState::Requested {
            self.snapshot = SnapshotState::Armed;
        }
        if self.recording == RecordingState::Requested {
            self.recording = RecordingState::Preparing;
        }
    }
}
