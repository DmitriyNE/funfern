//! Where the view looks: the camera over the domain, the viewport it was last
//! drawn in, and the draft's curves sampled at its scale for drawing and
//! picking.

use super::*;
use crate::topology_viewport::SampledTopologyGeometry;

pub(super) struct ViewCamera {
    /// The world point at the viewport's centre.
    pub(super) center: Point2,
    /// Pixels per world unit.
    pub(super) scale: f64,
    /// Whether the view frames the domain, which it does each frame until a
    /// gesture takes the camera.
    pub(super) fit: bool,
    /// The viewport the scene was last drawn in.
    pub(super) viewport: Rect,
    /// The draft's curves sampled at `sampled_scale`, as the editor stood at
    /// `sampled_revision`; `u64::MAX` there samples them again.
    pub(super) sampled: Option<SampledTopologyGeometry>,
    pub(super) sampled_revision: u64,
    pub(super) sampled_scale: f64,
}

impl Default for ViewCamera {
    fn default() -> Self {
        Self {
            center: Point2::default(),
            scale: 300.0,
            fit: true,
            viewport: Rect::NOTHING,
            sampled: None,
            sampled_revision: u64::MAX,
            sampled_scale: 0.0,
        }
    }
}

impl ViewCamera {
    pub(super) fn transform(&self, viewport: Rect) -> ViewportTransform {
        ViewportTransform {
            screen_center: ScreenPoint::new(viewport.center().x as f64, viewport.center().y as f64),
            world_center: self.center,
            pixels_per_world: self.scale,
        }
    }

    pub(super) fn screen(&self, point: Point2, viewport: Rect) -> Pos2 {
        let p = self.transform(viewport).world_to_screen(point);
        Pos2::new(p.x as f32, p.y as f32)
    }

    pub(super) fn world(&self, point: Pos2, viewport: Rect) -> Point2 {
        self.transform(viewport)
            .screen_to_world(ScreenPoint::new(point.x as f64, point.y as f64))
    }

    pub(super) fn invalidate_samples(&mut self) {
        self.sampled_revision = u64::MAX;
    }

    /// The spacing and the world coordinates the grid draws at. Both axes walk
    /// upwards from the lower corner of the view: `world` flips y, so the
    /// bottom of the screen is the smaller world coordinate.
    pub(super) fn grid_axes(&self, r: Rect, step: f64) -> (Vec<f64>, Vec<f64>) {
        let minimum = self.world(r.left_bottom(), r);
        let maximum = self.world(r.right_top(), r);
        (
            grid_lines(minimum.x, maximum.x, step),
            grid_lines(minimum.y, maximum.y, step),
        )
    }

    /// The lattice Shift lands on: the grid's own fine step, so what is drawn
    /// is what a snapped position can reach.
    pub(super) fn snap_step(&self) -> f64 {
        grid_steps(self.scale).1
    }

    /// Drawn over the field rather than under it. The field wash is opaque, so
    /// a grid beneath it is only ever visible where nothing is meshed; these
    /// lines tint instead, faint enough not to compete with the wave and light
    /// enough to read on the dark base beside it.
    pub(super) fn draw_grid(&self, painter: &egui::Painter, r: Rect) {
        let (step, fine) = grid_steps(self.scale);
        let (columns, rows) = self.grid_axes(r, fine);
        // The fine lattice is what Shift lands on, so it is drawn - faintly,
        // because it is there to be aimed at rather than read.
        let stroke = |value: f64| {
            if value.abs() < fine * 0.1 {
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 90))
            } else if (value / step - (value / step).round()).abs() < 1.0e-6 {
                Stroke::new(0.5, Color32::from_rgba_unmultiplied(148, 163, 184, 45))
            } else {
                Stroke::new(0.5, Color32::from_rgba_unmultiplied(148, 163, 184, 20))
            }
        };
        for x in columns {
            let sx = self.screen(Point2::new(x, 0.0), r).x;
            painter.line_segment(
                [Pos2::new(sx, r.top()), Pos2::new(sx, r.bottom())],
                stroke(x),
            );
        }
        for y in rows {
            let sy = self.screen(Point2::new(0.0, y), r).y;
            painter.line_segment(
                [Pos2::new(r.left(), sy), Pos2::new(r.right(), sy)],
                stroke(y),
            );
        }
    }
}
