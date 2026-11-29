//! The document's ways in and out: the file dialogs' events, a load under
//! way, the autosave, and the scene link in the address.

use super::*;
use crate::files::FileEvent;
use crate::topology_editor::TopologyDocument;
use crate::topology_persistence::TopologyLoadCandidate;
use bevy::platform::time::Instant;
use std::sync::mpsc::{self, Receiver, Sender};

pub(super) struct Files {
    /// A file dialog, a load or a save is under way.
    pub(super) busy: bool,
    pub(super) load: Option<TopologyLoadCandidate>,
    pub(super) sender: Sender<FileEvent>,
    pub(super) receiver: Mutex<Receiver<FileEvent>>,
    /// The document as the autosave last saw it, and when the autosave its
    /// change asked for is due.
    pub(super) autosave_observed: TopologyDocument,
    pub(super) autosave_due: Option<Instant>,
    /// Why the last autosave failed, which it said once.
    pub(super) autosave_failure: Option<String>,
    /// What writes the autosave: [`crate::recovery::save`], but in host
    /// tests, which must not write the real one.
    pub(super) autosave_writer: fn(&TopologyDocument) -> Result<(), String>,
    /// The document an autosave is due for and has not written, shared with
    /// what writes it where no frame is left to.
    pub(super) unsaved: super::session::Unsaved,
    /// The address carries a scene link, opened or copied, which autosave
    /// keeps up with the document.
    pub(super) link_in_address: bool,
}

impl Files {
    /// For a session that opens on `document`.
    pub(super) fn new(document: TopologyDocument) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            busy: false,
            load: None,
            sender,
            receiver: Mutex::new(receiver),
            autosave_observed: document,
            autosave_due: None,
            autosave_failure: None,
            #[cfg(not(test))]
            autosave_writer: crate::recovery::save,
            #[cfg(test)]
            autosave_writer: |_| Ok(()),
            unsaved: Default::default(),
            link_in_address: false,
        }
    }
}
