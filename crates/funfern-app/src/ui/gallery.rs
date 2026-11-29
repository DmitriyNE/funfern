//! The example gallery and the scene card: whether the gallery shows, its
//! thumbnails, the example the document came from, and the card.

use super::scene_card::SceneCard;
use super::*;

pub(super) struct Gallery {
    /// Whether the example gallery is showing. A pick closes it; the scene
    /// card steps through the catalog from there.
    pub(super) open: bool,
    /// One thumbnail per catalog entry, built lazily and at most one per frame.
    pub(super) previews: Vec<Option<ExamplePreview>>,
    /// The catalog entry the document came from, for the gallery's own marker
    /// and the scene card. Any other load clears it.
    pub(super) opened: Option<usize>,
    pub(super) card: SceneCard,
}

impl Default for Gallery {
    fn default() -> Self {
        Self {
            open: false,
            previews: crate::topology_examples::catalog()
                .iter()
                .map(|_| None)
                .collect(),
            opened: Some(0),
            card: SceneCard::default(),
        }
    }
}

impl Gallery {
    /// The catalog entry the card shows, if it shows one.
    pub(super) fn card_example(&self) -> Option<usize> {
        self.opened.filter(|_| !self.card.dismissed)
    }
}
