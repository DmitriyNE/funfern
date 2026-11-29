//! The diagnostics log: what the transient status channels said before they
//! were overwritten.

use std::collections::VecDeque;

/// How many entries the ring keeps.
pub(super) const EVENT_LOG_ENTRIES: usize = 200;

/// Which transient channel a log entry was caught from, which is also how much
/// it matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EventSource {
    Status,
    Repair,
    Preparation,
    Adaptation,
    /// A browser background worker aborted.
    Worker,
    /// The painted field fell back to the linear `Q/M` because a field-law
    /// map could not be inverted (UI-19 of the 2026-10-20 review).
    Display,
}

impl EventSource {
    const fn tag(self) -> &'static str {
        match self {
            Self::Status => "status",
            Self::Repair => "repair",
            Self::Preparation => "preparation",
            Self::Adaptation => "adaptation",
            Self::Worker => "worker",
            Self::Display => "display",
        }
    }
    /// Whether an entry from here lights the status marker until the
    /// diagnostics are opened. A repair fallback explains a rebuild that
    /// succeeded, so it is worth keeping but not worth interrupting for.
    pub(super) const fn error(self) -> bool {
        matches!(
            self,
            Self::Preparation | Self::Adaptation | Self::Worker | Self::Display
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct EventEntry {
    /// Seconds since the window system started, as egui counts them.
    pub(super) time: f64,
    pub(super) source: EventSource,
    pub(super) text: String,
    /// How many times in a row this same line arrived, so a channel that
    /// clears and returns every frame cannot flood the ring.
    pub(super) repeats: usize,
}

pub(super) fn event_line(entry: &EventEntry) -> String {
    // Rounded to the tenth shown before the minutes are split off: split
    // first, 59.96 s read "0:60.0" (UI-33 of the 2026-10-20 review).
    let tenths = (entry.time * 10.0).round().max(0.0) / 10.0;
    let minutes = (tenths / 60.0).floor();
    let seconds = tenths - minutes * 60.0;
    format!(
        "{minutes:.0}:{seconds:04.1} · {} · {}{}",
        entry.source.tag(),
        entry.text,
        if entry.repeats > 1 {
            format!(" ×{}", entry.repeats)
        } else {
            String::new()
        }
    )
}

/// The log and what feeds it: the entries, the last value taken from each
/// channel, repairs waiting to be stamped, and the flags that light the
/// diagnostics marker or say a failure once.
pub(super) struct EventLog {
    /// What the transient channels said before they were overwritten, newest
    /// last. Entries are appended when a channel's value changes, which is why
    /// the last value logged from each is kept beside them.
    pub(super) entries: VecDeque<EventEntry>,
    pub(super) logged_status: Option<String>,
    pub(super) logged_preparation: Option<String>,
    pub(super) logged_adaptation: Option<String>,
    /// Repair fallbacks a committed transaction reported, waiting for the next
    /// frame to stamp them. A fallback is an event rather than a state, so two
    /// transactions that fall back the same way are two of them.
    pub(super) pending_repairs: Vec<String>,
    /// An error was logged since the diagnostics were last open. Keeps the
    /// status marker lit for an error that clears itself a frame later.
    pub(super) unseen_error: bool,
    /// Whether the diagnostics window, where the log is read, is open.
    pub(super) window_open: bool,
    /// A browser background worker aborted, and the log has it.
    pub(super) background_failed: bool,
    /// A recorder's failed pipeline has been reported, once.
    pub(super) recorder_failure_reported: bool,
}

impl Default for EventLog {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(EVENT_LOG_ENTRIES),
            logged_status: None,
            logged_preparation: None,
            logged_adaptation: None,
            pending_repairs: vec![],
            unseen_error: false,
            window_open: false,
            background_failed: false,
            recorder_failure_reported: false,
        }
    }
}

impl EventLog {
    pub(super) fn push(&mut self, now: f64, source: EventSource, text: String) {
        if let Some(last) = self.entries.back_mut()
            && last.source == source
            && last.text == text
        {
            last.repeats += 1;
            last.time = now;
            // A repeat is the error again: merged into its entry, it left
            // the marker dark (UI-24 of the 2026-10-20 review).
            if source.error() {
                self.unseen_error = true;
            }
            return;
        }
        if self.entries.len() == EVENT_LOG_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(EventEntry {
            time: now,
            source,
            text,
            repeats: 1,
        });
        if source.error() {
            self.unseen_error = true;
        }
    }

    /// A browser background worker that aborted is gone for good: the pool
    /// does not replace it, and only a defect or the page's memory stops
    /// one. It is logged once and keeps the diagnostics warning lit, where
    /// the status line alone showed it as idle (RT-15 of the 2026-10-20
    /// review).
    pub(super) fn note_background_failure(&mut self, now: f64, failure: Option<&'static str>) {
        if let Some(text) = failure
            && !self.background_failed
        {
            self.background_failed = true;
            self.push(now, EventSource::Worker, text.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// UI-33 of the 2026-10-20 review: the seconds were rounded to tenths
    /// after the minutes were split off, so a time just under a minute read
    /// "0:60.0". Rounded first, it reads "1:00.0".
    #[test]
    fn a_time_just_under_a_minute_reads_as_the_minute() {
        let line = |time: f64| {
            event_line(&EventEntry {
                time,
                source: EventSource::Adaptation,
                text: "Invalid adaptation source".into(),
                repeats: 1,
            })
        };
        assert_eq!(
            line(59.96),
            "1:00.0 · adaptation · Invalid adaptation source"
        );
        assert_eq!(
            line(59.94),
            "0:59.9 · adaptation · Invalid adaptation source"
        );
        assert_eq!(line(8.0), "0:08.0 · adaptation · Invalid adaptation source");
        assert_eq!(
            line(119.97),
            "2:00.0 · adaptation · Invalid adaptation source"
        );
    }

    /// The ring drops its oldest rather than growing without bound.
    #[test]
    fn the_log_is_bounded() {
        let mut state = Playground::default();
        for index in 0..EVENT_LOG_ENTRIES + 20 {
            state.message = format!("message {index}");
            state.record_events(index as f64);
        }
        assert_eq!(state.event_log.entries.len(), EVENT_LOG_ENTRIES);
        assert_eq!(state.event_log.entries[0].text, format!("message {}", 20));
        assert_eq!(
            state.event_log.entries[EVENT_LOG_ENTRIES - 1].text,
            format!("message {}", EVENT_LOG_ENTRIES + 19)
        );
    }
}
