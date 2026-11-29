//! The chrome around the viewport: the top bar and the side panel that hosts
//! whichever inspector is open.

use crate::files::{self};
use crate::topology_viewport::{TopologySelection, TopologySpanTarget};
use bevy::prelude::*;
use bevy_egui::egui::{self};
use funfern_core::*;

use super::*;

/// How far the top bar has folded to fit its width, least first. Each step
/// keeps what the ones before it did, and the bar takes the first that fits,
/// measured in its own fonts, so no width is hard-coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ToolbarFold {
    /// Every label, and the inspector tabs in the bar.
    Full,
    /// The tabs in a Panels menu.
    Tabs,
    /// Undo, Redo, Fit view and the three run controls as icons.
    Icons,
    /// Redo, Fit view and Step in a … menu at the right end. Reset stays.
    Overflow,
    /// + Draw as +, and Panels as ☰.
    Compact,
    /// Examples as its picture alone.
    Minimal,
}

impl ToolbarFold {
    pub(super) const ALL: [Self; 6] = [
        Self::Full,
        Self::Tabs,
        Self::Icons,
        Self::Overflow,
        Self::Compact,
        Self::Minimal,
    ];

    /// The least folded bar that fits `width` in `ui`'s fonts, or the most
    /// folded when none does.
    pub(super) fn fitting(ui: &egui::Ui, width: f32) -> Self {
        Self::ALL
            .into_iter()
            .find(|fold| fold.width(ui) <= width)
            .unwrap_or(Self::Minimal)
    }

    /// The width the bar takes at this fold with its two ends pushed
    /// together. An item with two labels is counted at the wider, so Run
    /// turning into Pause never changes the fold.
    pub(super) fn width(self, ui: &egui::Ui) -> f32 {
        let (left, right) = self.items();
        let font = egui::TextStyle::Button.resolve(ui.style());
        let padding = 2.0 * ui.spacing().button_padding.x;
        let text = |label: &str| {
            ui.ctx().fonts_mut(|fonts| {
                fonts
                    .layout_no_wrap(label.to_owned(), font.clone(), Color32::WHITE)
                    .size()
                    .x
            })
        };
        let buttons = left
            .iter()
            .chain(&right)
            .map(|item| {
                item.labels(self)
                    .iter()
                    .map(|label| text(label))
                    .fold(0.0, f32::max)
                    + padding
            })
            .sum::<f32>();
        buttons + ui.spacing().item_spacing.x * (left.len() + right.len() - 1) as f32
    }

    /// What the bar holds at this fold: the items from its left end, and
    /// those at its right end, left to right.
    fn items(self) -> (Vec<ToolbarItem>, Vec<ToolbarItem>) {
        use ToolbarItem::*;
        let overflow = self >= Self::Overflow;
        let mut left = vec![Undo];
        if !overflow {
            left.push(Redo);
        }
        left.extend([File, Examples]);
        if !overflow {
            left.push(FitView);
        }
        if self == Self::Full {
            left.extend(InspectorPanel::ALL.map(Tab));
        } else {
            left.push(Panels);
        }
        left.push(Draw);
        let right = if overflow {
            vec![RunPause, Reset, More]
        } else {
            vec![RunPause, Step, Reset]
        };
        (left, right)
    }
}

/// One control in the top bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolbarItem {
    Undo,
    Redo,
    File,
    Examples,
    FitView,
    Tab(InspectorPanel),
    Panels,
    Draw,
    RunPause,
    Step,
    Reset,
    More,
}

impl ToolbarItem {
    /// What it shows at `fold`. Run/Pause has both, Run first.
    fn labels(self, fold: ToolbarFold) -> &'static [&'static str] {
        let icons = fold >= ToolbarFold::Icons;
        let compact = fold >= ToolbarFold::Compact;
        match self {
            Self::Undo if icons => &["⟲"],
            Self::Undo => &["Undo"],
            Self::Redo if icons => &["⟳"],
            Self::Redo => &["Redo"],
            Self::File => &["File"],
            Self::Examples if fold >= ToolbarFold::Minimal => &["🖼"],
            Self::Examples => &["🖼 Examples"],
            Self::FitView if icons => &["⛶"],
            Self::FitView => &["Fit view"],
            Self::Tab(panel) => match panel {
                InspectorPanel::Edit => &["Edit"],
                InspectorPanel::View => &["View"],
                InspectorPanel::Simulation => &["Simulation"],
                InspectorPanel::Materials => &["Materials"],
                InspectorPanel::Probes => &["Probes"],
            },
            Self::Panels if compact => &["☰"],
            Self::Panels => &["Panels"],
            Self::Draw if compact => &["+"],
            Self::Draw => &["+ Draw"],
            Self::RunPause if icons => &["⏵", "⏸"],
            Self::RunPause => &["Run", "Pause"],
            Self::Step if icons => &["⏭"],
            Self::Step => &["Step"],
            Self::Reset if icons => &["⏮"],
            Self::Reset => &["Reset"],
            Self::More => &["…"],
        }
    }
}

/// Below this width the inspector floats over the viewport rather than
/// docking beside it.
pub(super) const FLOATING_INSPECTOR_BELOW: f32 = 700.0;

/// Below this height a screen is a phone's on its side, as one narrower than
/// [`FLOATING_INSPECTOR_BELOW`] is a phone's upright.
pub(super) const SHORT_SCREEN_BELOW: f32 = 500.0;

/// A phone's screen either way up, where the Draw palette floats over much
/// of the scene and so holds only what the moment needs.
pub(super) fn small_screen(ctx: &egui::Context) -> bool {
    let screen = ctx.viewport_rect();
    screen.width() < FLOATING_INSPECTOR_BELOW || screen.height() < SHORT_SCREEN_BELOW
}

/// The Draw palette's window.
pub(super) const DRAW_PALETTE: &str = "draw-palette";

/// Where the top bar's two ends landed, for the tests that hold them apart.
#[derive(Clone, Copy, Debug)]
pub(super) struct ToolbarFit {
    pub(super) fold: ToolbarFold,
    pub(super) bar: egui::Rect,
    pub(super) left: egui::Rect,
    pub(super) right: egui::Rect,
}

impl Playground {
    pub(super) fn top_bar(&mut self, root: &mut egui::Ui) -> ToolbarFit {
        let mut fit = ToolbarFit {
            fold: ToolbarFold::Full,
            bar: egui::Rect::NOTHING,
            left: egui::Rect::NOTHING,
            right: egui::Rect::NOTHING,
        };
        egui::Panel::top("top").exact_size(42.0).show(root, |ui| {
            // Centred in the bar's height: a top panel's frame leaves 2 pt
            // above its first row, and a plain row put the buttons 2 pt
            // from the window's edge with the bar's spare 16 pt below them.
            ui.horizontal_centered(|ui| {
                let fold = ToolbarFold::fitting(ui, ui.available_width());
                let (left, right) = fold.items();
                fit.fold = fold;
                fit.bar = ui.max_rect();
                for item in left {
                    self.toolbar_item(ui, item, fold);
                }
                fit.left = ui.min_rect();
                fit.right = ui
                    .with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        for item in right.into_iter().rev() {
                            self.toolbar_item(ui, item, fold);
                        }
                    })
                    .response
                    .rect;
            });
        });
        // The palette stays up across draws - one primitive after another is the
        // usual way it is used - so it closes only from its own button or the
        // toolbar toggle, and it floats where it was last dragged. While a
        // drawing is under way it carries that drawing's controls, which a
        // keyboard also has but a touchscreen has nowhere else. They go below
        // the tools, so the button a finger has just pressed does not move.
        // On a small screen, where the tools and those controls together
        // cover half the scene, a drawing has the palette to itself: its kind
        // of curve with what that kind takes, and the controls. The tools
        // come back when it ends.
        if self.tools.draw_open && !self.capture.capturing() {
            let ctx = root.ctx().clone();
            let mut open = true;
            let active = self.tools.draw.as_ref().map(|draw| draw.tool);
            let small = small_screen(&ctx);
            let drawing = active.filter(|_| small);
            let closed_tools = drawing.is_none_or(|tool| !tool.draws_open());
            let open_tools = drawing.is_none_or(DrawTool::draws_open);
            egui::Window::new("Draw")
                .id(egui::Id::new(DRAW_PALETTE))
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_pos([300.0, 42.0])
                .show(&ctx, |ui| {
                    if closed_tools {
                        self.closed_curve_tools(ui, active, drawing.is_none());
                    }
                    if drawing.is_none() {
                        ui.separator();
                    }
                    if open_tools {
                        self.open_curve_tools(ui, active, drawing.is_none());
                    }
                    if let Some(draw) = &self.tools.draw {
                        let (tool, points) = (draw.tool, draw.points.len());
                        ui.separator();
                        ui.label(egui::RichText::new(tool.prompt()).strong());
                        ui.horizontal(|ui| {
                            let finish = egui::Button::new("Finish").shortcut_text("Enter");
                            let finishes = tool.finishes_with(points);
                            let response = ui.add_enabled(finishes, finish);
                            if finishes {
                                self.spotlights.record(Spotlight::DrawFinish, response.rect);
                            }
                            if response.clicked() {
                                self.finish_draw();
                            }
                            let undo = egui::Button::new("Undo point").shortcut_text("Backspace");
                            let undo = ui.add_enabled(points > 0, undo);
                            if undo.clicked() {
                                self.tools.undo_draw_point();
                            }
                            let cancel = ui.add(egui::Button::new("Cancel").shortcut_text("Esc"));
                            if cancel.clicked() {
                                self.tools.draw = None;
                            }
                            self.spotlights
                                .record(Spotlight::DrawBack, undo.rect.union(cancel.rect));
                        });
                    }
                    ui.separator();
                    self.tools.snap_checkbox(ui);
                    // A small screen's palette offers the selection's Delete
                    // as well: a keyboard has it in its key, and a touchscreen
                    // otherwise only in the Edit panel, over the scene.
                    if small && let Some(offer) = self.deletion_offer() {
                        ui.separator();
                        let response = ui
                            .add_enabled(offer.refusal.is_none(), egui::Button::new(offer.label))
                            .on_hover_text(offer.hover)
                            .on_disabled_hover_text(offer.refusal.unwrap_or_default());
                        if response.clicked() {
                            self.delete_selection();
                        }
                    }
                });
            if !open {
                self.tools.set_draw_open(false);
            }
        }
        fit
    }

    /// The palette's closed curves: what one drawn is for, the material a
    /// subdomain takes, and, with `tools`, a button per tool, the one
    /// drawing marked.
    fn closed_curve_tools(&mut self, ui: &mut egui::Ui, active: Option<DrawTool>, tools: bool) {
        ui.label("Closed curve");
        ui.horizontal(|ui| {
            ui.radio_value(
                &mut self.tools.closed_purpose,
                ClosedPurpose::Subdomain,
                "Subdomain",
            );
            ui.radio_value(&mut self.tools.closed_purpose, ClosedPurpose::Hole, "Hole");
        });
        if self.tools.closed_purpose == ClosedPurpose::Subdomain {
            let selected = self.resolved_material_selection();
            let materials = self
                .editor
                .document
                .model
                .draft
                .materials
                .iter()
                .map(|material| (material.id, material.name.clone()))
                .collect::<Vec<_>>();
            let selected_name = materials
                .iter()
                .find(|(id, _)| *id == selected)
                .map_or("Missing", |(_, name)| name.as_str());
            // `sized_combo`'s id, with the label beside it.
            egui::ComboBox::new(("Material", materials.len()), "Material")
                .height(combo_list_height(ui, materials.len()))
                .selected_text(selected_name)
                .show_ui(ui, |ui| {
                    for (id, name) in &materials {
                        ui.selectable_value(&mut self.material_session.selection, *id, name);
                    }
                });
        }
        if tools {
            self.tool_buttons(
                ui,
                active,
                &[
                    (DrawTool::Circle, "Circle"),
                    (DrawTool::Rectangle, "Rectangle"),
                    (DrawTool::Polygon, "Polygon"),
                    (DrawTool::ClosedSpline, "Spline"),
                ],
            );
        }
    }

    /// The palette's open curves: what one drawn is for and, with `tools`, a
    /// button per tool, the one drawing marked.
    fn open_curve_tools(&mut self, ui: &mut egui::Ui, active: Option<DrawTool>, tools: bool) {
        ui.label("Open curve");
        ui.horizontal(|ui| {
            ui.radio_value(
                &mut self.tools.open_purpose,
                OpenPurpose::Separator,
                "Subdomain separator",
            );
            ui.radio_value(
                &mut self.tools.open_purpose,
                OpenPurpose::Baffle,
                "BC baffle",
            );
        });
        if tools {
            self.tool_buttons(
                ui,
                active,
                &[
                    (DrawTool::Polyline, "Polyline"),
                    (DrawTool::OpenSpline, "Spline"),
                ],
            );
        }
    }

    fn tool_buttons(
        &mut self,
        ui: &mut egui::Ui,
        active: Option<DrawTool>,
        tools: &[(DrawTool, &str)],
    ) {
        ui.horizontal(|ui| {
            for &(tool, label) in tools {
                let button = egui::Button::new(label).selected(active == Some(tool));
                let response = ui.add(button);
                if tool == DrawTool::Polyline {
                    self.spotlights.record(Spotlight::DrawLine, response.rect);
                }
                if response.clicked() {
                    self.begin_draw(tool);
                }
            }
        });
    }

    /// One control of the top bar as `fold` shows it. An icon names what it
    /// stands for on hover.
    fn toolbar_item(&mut self, ui: &mut egui::Ui, item: ToolbarItem, fold: ToolbarFold) {
        let labels = item.labels(fold);
        let label = labels[usize::from(item == ToolbarItem::RunPause && self.wave_running)];
        let icon = fold >= ToolbarFold::Icons;
        let named = |response: egui::Response, name: &str| {
            if icon {
                response.on_hover_text(name)
            } else {
                response
            }
        };
        match item {
            ToolbarItem::Undo => {
                let shortcut = ui.ctx().format_shortcut(&session::UNDO_SHORTCUT);
                let response = ui.button(label).on_hover_text(format!("Undo ({shortcut})"));
                self.spotlights.record(Spotlight::Undo, response.rect);
                if response.clicked() {
                    self.undo();
                }
            }
            ToolbarItem::Redo => {
                let shortcut = ui.ctx().format_shortcut(&session::REDO_SHORTCUT);
                if ui
                    .button(label)
                    .on_hover_text(format!("Redo ({shortcut})"))
                    .clicked()
                {
                    self.redo();
                }
            }
            ToolbarItem::File => {
                ui.menu_button(label, |ui| self.file_menu(ui));
            }
            // A button like its neighbours, set a little apart by its
            // picture, rather than a panel tab: it opens a window, as
            // + Draw does.
            ToolbarItem::Examples => {
                let response = ui.button(label).on_hover_text("Ready-to-run scenes");
                self.spotlights.record(Spotlight::Examples, response.rect);
                if response.clicked() {
                    self.gallery.open = !self.gallery.open;
                }
            }
            ToolbarItem::FitView => {
                if named(ui.button(label), "Fit view").clicked() {
                    self.camera.fit = true;
                }
            }
            ToolbarItem::Tab(panel) => {
                let selected = self.inspector == Some(panel);
                let response = ui.selectable_label(selected, label);
                self.spotlights.record(Spotlight::Tab(panel), response.rect);
                if response.clicked() {
                    self.inspector = (!selected).then_some(panel);
                }
            }
            ToolbarItem::Panels => {
                let menu = ui.menu_button(label, |ui| {
                    for panel in InspectorPanel::ALL {
                        let selected = self.inspector == Some(panel);
                        if ui.selectable_label(selected, panel.title()).clicked() {
                            self.inspector = (!selected).then_some(panel);
                        }
                    }
                });
                self.spotlights
                    .record(Spotlight::Panels, menu.response.rect);
                if fold >= ToolbarFold::Compact {
                    menu.response.on_hover_text("Panels");
                }
            }
            ToolbarItem::Draw => {
                let button = ui.button(label);
                self.spotlights.record(Spotlight::Draw, button.rect);
                let button = if fold >= ToolbarFold::Compact {
                    button.on_hover_text("Draw")
                } else {
                    button
                };
                if button.clicked() {
                    self.tools.set_draw_open(!self.tools.draw_open);
                }
            }
            ToolbarItem::RunPause => {
                let name = if self.wave_running { "Pause" } else { "Run" };
                let response = named(ui.button(label), name);
                self.spotlights.record(Spotlight::RunPause, response.rect);
                if response.clicked() {
                    self.wave_running = !self.wave_running;
                }
            }
            ToolbarItem::Step => {
                if named(ui.button(label), "Step").clicked() {
                    self.wave_step = true;
                }
            }
            ToolbarItem::Reset => {
                if named(ui.button(label), "Reset").clicked() {
                    self.coordinator.reset_requested = true;
                }
            }
            // What the narrowest bars have no room for, by name. Step keeps
            // the menu open, since stepping is done a step at a time.
            ToolbarItem::More => {
                ui.menu_button(label, |ui| {
                    let redo = ui.ctx().format_shortcut(&session::REDO_SHORTCUT);
                    if ui
                        .add(egui::Button::new("Redo").shortcut_text(redo))
                        .clicked()
                    {
                        self.redo();
                        ui.close();
                    }
                    if ui.button("Fit view").clicked() {
                        self.camera.fit = true;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Step").clicked() {
                        self.wave_step = true;
                    }
                });
            }
        }
    }

    fn file_menu(&mut self, ui: &mut egui::Ui) {
        if ui.button("New").clicked() {
            self.new_scene();
            ui.close();
        }
        if ui.button("Examples…").clicked() {
            self.gallery.open = true;
            ui.close();
        }
        ui.separator();
        if ui.button("Open…").clicked() {
            self.files.busy = true;
            files::load(self.files.sender.clone());
            ui.close();
        }
        if ui.button("Save…").clicked() {
            self.save_scene();
            ui.close();
        }
        if ui.button("Copy scene link").clicked() {
            self.copy_link(ui.ctx());
            ui.close();
        }
        let capture_ready = self.capture.snapshot == SnapshotState::Idle
            && self.capture.recording == RecordingState::Idle;
        if ui
            .add_enabled(capture_ready, egui::Button::new("Export viewport PNG"))
            .clicked()
        {
            self.export_viewport_png();
            ui.close();
        }
        let recording_label = if matches!(
            self.capture.recording,
            RecordingState::Starting | RecordingState::Recording
        ) {
            "Stop recording"
        } else if self.capture.recording != RecordingState::Idle {
            "Preparing recording…"
        } else {
            "Record viewport"
        };
        if ui
            .add_enabled(
                capture_ready
                    || matches!(
                        self.capture.recording,
                        RecordingState::Starting | RecordingState::Recording
                    ),
                egui::Button::new(recording_label),
            )
            .clicked()
        {
            if self.capture.recording == RecordingState::Idle {
                self.request_video_recording();
            } else {
                self.capture.stop_video();
            }
            ui.close();
        }
    }

    /// A launch on a narrow screen opens no inspector: there it would float
    /// over the scene, and over its card, and the scene is what a launch is
    /// for. A panel is a tap away in the top bar.
    pub(super) fn fit_inspector_to_screen(&mut self, width: f32) {
        if width < FLOATING_INSPECTOR_BELOW {
            self.inspector = None;
        }
    }

    pub(super) fn side_panel(&mut self, root: &mut egui::Ui) {
        let Some(panel) = self.inspector else { return };
        let title = panel.title();
        // On a narrow layout the inspector floats over the viewport instead of
        // docking beside it, which would put a panel inside the capture crop.
        if self.capture.capturing() && root.available_width() < FLOATING_INSPECTOR_BELOW {
            return;
        }
        if root.available_width() < FLOATING_INSPECTOR_BELOW {
            let mut open = true;
            let maximum_height = (root.ctx().viewport_rect().height() - 54.0).max(96.0);
            egui::Window::new(title)
                .id(egui::Id::new("mobile-inspector"))
                .open(&mut open)
                .default_width(280.0)
                .max_height(maximum_height)
                .anchor(egui::Align2::RIGHT_TOP, [-6.0, 48.0])
                .show(root.ctx(), |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt(("mobile-inspector-scroll", title))
                        .show(ui, |ui| self.inspector_contents(ui, panel));
                });
            if !open {
                self.inspector = None;
            }
            return;
        }
        egui::Panel::right("inspector")
            .default_size(292.0)
            .show(root, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt(("inspector-scroll", title))
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.inspector_contents(ui, panel));
            });
    }
    pub(super) fn inspector_contents(&mut self, ui: &mut egui::Ui, panel: InspectorPanel) {
        match panel {
            InspectorPanel::Edit => self.edit_panel(ui),
            InspectorPanel::View => self.view_panel(ui),
            InspectorPanel::Simulation => self.simulation_panel(ui),
            InspectorPanel::Materials => self.materials_panel(ui),
            InspectorPanel::Probes => self.probes_panel(ui),
        }
    }
    pub(super) fn edit_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Edit");
        ui.collapsing("Features", |ui| {
            if ui.selectable_label(matches!(self.selection, TopologySelection::Spans(ref s) if s.iter().all(|v| matches!(v, TopologySpanTarget::Outer(_)))), "Outer boundary").clicked() {
                self.probe_panel.selected = None;
                self.selection = TopologySelection::Spans(OuterSide::ALL.into_iter().map(TopologySpanTarget::Outer).collect());
            }
            let curves = self.editor.document.model.draft.geometry.curves.iter().map(|curve| (curve.id, curve.spline.is_open(), curve.spans.iter().map(|span| span.id).collect::<Vec<_>>())).collect::<Vec<_>>();
            for (curve, open, spans) in curves {
                let selected = matches!(&self.selection, TopologySelection::Spans(selection) if spans.iter().all(|span| selection.contains(&TopologySpanTarget::Curve(*span))));
                if ui.selectable_label(selected, format!("{} {}", if open { "Open curve" } else { "Closed curve" }, curve.0)).clicked() {
                    self.probe_panel.selected = None;
                    self.selection = TopologySelection::Spans(spans.into_iter().map(TopologySpanTarget::Curve).collect());
                }
            }
        });
        ui.separator();
        match self.selection.clone() {
            TopologySelection::None => {
                ui.weak("Select a control, junction, span, or face");
            }
            TopologySelection::Handle(handle) => self.handle_inspector(ui, handle),
            TopologySelection::Spans(spans) => self.span_inspector(ui, spans),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::TopologyProbeTarget;
    use crate::topology_viewport::TopologyHandle;

    /// The top bar laid out alone on a screen `width` wide, in the app's look.
    fn bar_at(state: &mut Playground, context: &egui::Context, width: f32) -> ToolbarFit {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width, 800.0),
            )),
            ..egui::RawInput::default()
        };
        let mut fit = None;
        let _ = context.run_ui(input, |ui| fit = Some(state.top_bar(ui)));
        fit.unwrap()
    }

    /// From a phone held upright to a wide desktop, the bar's two ends never
    /// meet and nothing leaves it, and it only ever folds further as the
    /// screen narrows.
    #[test]
    fn the_top_bar_fits_from_a_phone_to_a_desktop() {
        let mut state = Playground::default();
        let context = egui::Context::default();
        theme::apply(&context);
        let spacing = 8.0;
        let mut wider_fold = ToolbarFold::Full;
        for width in (320..=1600).rev().step_by(4) {
            let fit = bar_at(&mut state, &context, width as f32);
            assert!(
                fit.fold >= wider_fold,
                "unfolded to {:?} at {width}",
                fit.fold
            );
            wider_fold = fit.fold;
            assert!(
                fit.left.right() + spacing <= fit.right.left() + 0.5,
                "the ends meet at {width} ({:?}): {:?} against {:?}",
                fit.fold,
                fit.left,
                fit.right
            );
            assert!(fit.left.left() >= fit.bar.left() - 0.5, "{width}");
            assert!(fit.right.right() <= fit.bar.right() + 0.5, "{width}");
        }
        assert_eq!(bar_at(&mut state, &context, 1280.0).fold, ToolbarFold::Full);
        assert_eq!(bar_at(&mut state, &context, 700.0).fold, ToolbarFold::Tabs);
        assert!(bar_at(&mut state, &context, 360.0).fold <= ToolbarFold::Compact);
    }

    /// Pressing Run turns it into Pause, which is wider; the fold was chosen
    /// for the wider already, so nothing else moves.
    #[test]
    fn running_or_pausing_keeps_the_fold() {
        let mut state = Playground::default();
        let context = egui::Context::default();
        theme::apply(&context);
        for width in (320..=1600).step_by(4) {
            state.wave_running = false;
            let paused = bar_at(&mut state, &context, width as f32).fold;
            state.wave_running = true;
            assert_eq!(bar_at(&mut state, &context, width as f32).fold, paused);
        }
    }

    /// One pass of the top bar on a screen of `size` at `time`, with
    /// `events`: the Draw palette's rect and the labelled widgets inside it.
    fn palette_pass(
        state: &mut Playground,
        context: &egui::Context,
        size: egui::Vec2,
        time: f64,
        events: Vec<egui::Event>,
    ) -> (egui::Rect, Vec<LaidOut>) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            time: Some(time),
            events,
            ..egui::RawInput::default()
        };
        let output = context.run_ui(input, |ui| {
            state.top_bar(ui);
        });
        let palette = context
            .memory(|memory| memory.area_rect(egui::Id::new(DRAW_PALETTE)))
            .unwrap_or(egui::Rect::NOTHING);
        let widgets = laid_out(&output)
            .into_iter()
            .filter(|widget| palette.contains_rect(widget.rect))
            .collect();
        (palette, widgets)
    }

    /// A context laying the palette out as the app does, telling AccessKit of
    /// each widget so a test can find it by its label.
    fn palette_context() -> egui::Context {
        let context = egui::Context::default();
        theme::apply(&context);
        context.enable_accesskit();
        context
    }

    /// The widget called `name` among `widgets`, a button's shortcut text
    /// after its name included.
    fn offered<'a>(widgets: &'a [LaidOut], name: &str) -> Option<&'a LaidOut> {
        widgets.iter().find(|widget| {
            widget
                .label
                .strip_prefix(name)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
        })
    }

    /// The palette as it settles on a screen of `size`: three passes, for the
    /// window to size itself to what it holds.
    fn settled_palette(
        state: &mut Playground,
        context: &egui::Context,
        size: egui::Vec2,
    ) -> (egui::Rect, Vec<LaidOut>) {
        for _ in 0..2 {
            palette_pass(state, context, size, 0.0, vec![]);
        }
        palette_pass(state, context, size, 0.0, vec![])
    }

    /// On a phone, upright or on its side, a drawing has the Draw palette to
    /// itself: while it draws the tools go and what its kind of curve takes
    /// stays, and when it ends they come back. A larger screen keeps them.
    #[test]
    fn on_a_small_screen_a_drawing_has_the_draw_palette_to_itself() {
        let tools = ["Circle", "Rectangle", "Polygon", "Polyline"];
        for (width, height) in [(390.0, 844.0), (844.0, 390.0), (1280.0, 800.0)] {
            let size = egui::vec2(width, height);
            let small = width < FLOATING_INSPECTOR_BELOW || height < SHORT_SCREEN_BELOW;
            for tool in [DrawTool::Circle, DrawTool::Polyline] {
                let mut state = Playground {
                    tools: EditTools {
                        draw_open: true,
                        ..EditTools::default()
                    },
                    ..Playground::default()
                };
                let context = palette_context();
                let (idle_palette, idle) = settled_palette(&mut state, &context, size);
                let labels = |widgets: &[LaidOut]| {
                    widgets
                        .iter()
                        .map(|widget| widget.label.clone())
                        .collect::<BTreeSet<_>>()
                };
                assert!(
                    tools.iter().all(|name| offered(&idle, name).is_some()),
                    "{:?}",
                    labels(&idle)
                );

                state.begin_draw(tool);
                let (palette, drawing) = settled_palette(&mut state, &context, size);
                let case = format!("{tool:?} on {width}x{height}: {:?}", labels(&drawing));
                // Nothing placed yet: nothing to finish or take back.
                for (control, enabled) in [
                    ("Finish", false),
                    ("Undo point", false),
                    ("Cancel", true),
                    ("Snap to grid", true),
                ] {
                    let widget = offered(&drawing, control);
                    assert_eq!(widget.map(|widget| widget.enabled), Some(enabled), "{case}");
                }
                assert!(offered(&drawing, tool.prompt()).is_some(), "{case}");
                let (own, other) = if tool.draws_open() {
                    ("BC baffle", "Hole")
                } else {
                    ("Hole", "BC baffle")
                };
                assert!(offered(&drawing, own).is_some(), "{case}");
                assert_eq!(offered(&drawing, other).is_some(), !small, "{case}");
                assert_eq!(
                    tools.iter().any(|name| offered(&drawing, name).is_some()),
                    !small,
                    "{case}"
                );
                if small {
                    assert!(
                        palette.height() < idle_palette.height(),
                        "{case}: {:.0} tall drawing, {:.0} idle",
                        palette.height(),
                        idle_palette.height()
                    );
                }

                state.tools.draw = None;
                let (_, after) = settled_palette(&mut state, &context, size);
                assert_eq!(
                    labels(&after),
                    labels(&idle),
                    "{tool:?} on {width}x{height}"
                );
            }
        }
    }

    /// A small screen's palette offers the selection's Delete, as the command
    /// would answer it, whenever nothing is being drawn: for a control, a
    /// probe and a curve. A tap on it does what the Delete key does. A larger screen leaves it to the key and the
    /// Edit panel.
    #[test]
    fn a_small_screens_palette_deletes_the_selection() {
        for (width, height) in [(390.0, 844.0), (844.0, 390.0), (1280.0, 800.0)] {
            let size = egui::vec2(width, height);
            let small = width < FLOATING_INSPECTOR_BELOW || height < SHORT_SCREEN_BELOW;
            let mut state = with_baffles(&[]);
            state.tools.draw_open = true;
            let context = palette_context();
            let delete = |state: &mut Playground| {
                let (_, widgets) = settled_palette(state, &context, size);
                offered(&widgets, "Delete").cloned()
            };
            assert!(delete(&mut state).is_none(), "nothing selected");

            // A probe, in a scene of its own: adding one leaves the draft to
            // be compiled again before a curve can be deleted.
            let mut probed = with_baffles(&[]);
            probed.tools.draw_open = true;
            let probe = probed
                .editor
                .create_probe(
                    "Spot".into(),
                    [91, 220, 194],
                    TopologyProbeTarget::Point(Point2::new(0.25, 0.25)),
                )
                .unwrap();
            probed.probe_panel.selected = Some(probe);
            assert_eq!(
                delete(&mut probed).map(|button| button.label),
                small.then(|| "Delete probe".to_owned())
            );

            let curve = state.editor.document.model.draft.geometry.curves[0].id;
            state.selection =
                TopologySelection::Handle(TopologyHandle::Control { curve, control: 1 });
            let refusal = state.editor.control_removal_error(curve, 1);
            let control = delete(&mut state);
            assert_eq!(
                control.as_ref().map(|button| button.label.as_str()),
                small.then_some("Delete control")
            );
            assert!(control.is_none_or(|button| button.enabled == refusal.is_none()));

            state.selection = TopologySelection::Spans(every_span(&state));
            let Some(button) = delete(&mut state) else {
                assert!(!small, "{width}x{height}");
                continue;
            };
            assert!(small, "{width}x{height}");
            assert_eq!(
                (button.label.as_str(), button.enabled),
                ("Delete curve", true)
            );

            state.begin_draw(DrawTool::Polyline);
            state.selection = TopologySelection::Spans(every_span(&state));
            assert!(delete(&mut state).is_none(), "offered while drawing");
            state.tools.draw = None;

            // Laid out again with nothing drawing, which the tap lands on.
            let button = delete(&mut state).expect("offered again");
            let at = button.rect.center();
            let press = |pressed| egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            palette_pass(
                &mut state,
                &context,
                size,
                1.0,
                vec![egui::Event::PointerMoved(at), press(true)],
            );
            palette_pass(&mut state, &context, size, 1.05, vec![press(false)]);
            assert!(
                state.editor.document.model.draft.geometry.curves.is_empty(),
                "{width}x{height}"
            );
            assert!(matches!(state.selection, TopologySelection::None));
            assert!(delete(&mut state).is_none(), "nothing left selected");
        }
    }

    #[test]
    fn a_narrow_screen_launches_without_an_inspector() {
        let mut phone = Playground::default();
        phone.fit_inspector_to_screen(390.0);
        assert_eq!(phone.inspector, None);
        let mut desktop = Playground::default();
        desktop.fit_inspector_to_screen(1280.0);
        assert_eq!(desktop.inspector, Some(InspectorPanel::Edit));
    }

    #[test]
    fn every_toolbar_label_is_in_the_fonts() {
        let context = egui::Context::default();
        let _ = context.run_ui(egui::RawInput::default(), |_| {});
        let font = egui::TextStyle::Button.resolve(&context.global_style());
        for fold in ToolbarFold::ALL {
            let (left, right) = fold.items();
            for item in left.into_iter().chain(right) {
                for label in item.labels(fold) {
                    assert!(
                        context.fonts_mut(|fonts| fonts.has_glyphs(&font, label)),
                        "{label} ({item:?} at {fold:?})"
                    );
                }
            }
        }
    }
}
