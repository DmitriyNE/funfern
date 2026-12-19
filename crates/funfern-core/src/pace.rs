//! Long computations that stop between units of their work.
//!
//! A computation that must also run where no thread can take it - the
//! static-host page whose worker pool did not start - is written as an
//! `async fn` that counts its work on a [`Pace`]. Once a unit's worth is
//! counted the pace stops it: its future returns `Pending`, and whoever polls
//! it polls it again when there is time. [`finish`] polls one to the end at
//! once, as a thread of its own runs it; [`Stepped`] polls it a unit at a
//! time, as a frame lends it a few milliseconds.
//!
//! Nothing here waits on anything. The futures stop only to be resumed, and
//! never wake a waker, so they must not be handed to an async executor, which
//! would leave them stopped for good.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

/// The work in a unit, in the items a computation counts: roughly one for
/// each value it reads and writes, or each product it adds in. A unit of
/// packing, about 20 ns an item, takes about a millisecond on the M1 Max; a
/// unit of a dense factor's arithmetic, about a nanosecond an item, a tenth
/// of that.
pub const UNIT_ITEMS: usize = 1 << 16;

/// Counts a computation's work and stops it after each unit.
///
/// Atomic only so that a future holding a reference to it can be sent to
/// another thread; one computation counts on it at a time.
#[derive(Debug)]
pub struct Pace {
    counted: AtomicUsize,
    unit: usize,
}

impl Default for Pace {
    fn default() -> Self {
        Self::with_unit(UNIT_ITEMS)
    }
}

impl Pace {
    /// A pace whose unit holds `items` items, one at least: for tests that
    /// cut a computation finer than a frame does.
    pub fn with_unit(items: usize) -> Self {
        Self {
            counted: AtomicUsize::new(0),
            unit: items.max(1),
        }
    }

    /// Counts `items` of work done, and stops the computation once a unit's
    /// worth has been counted since it last stopped. A count of more than a
    /// unit stops it at once.
    pub async fn tick(&self, items: usize) {
        let counted = self.counted.load(Ordering::Relaxed).saturating_add(items);
        if counted < self.unit {
            self.counted.store(counted, Ordering::Relaxed);
            return;
        }
        self.counted.store(0, Ordering::Relaxed);
        Stop::default().await;
    }
}

/// Returns `Pending` once, which ends the poll that met it, and is ready the
/// next time.
#[derive(Default)]
struct Stop {
    stopped: bool,
}

impl Future for Stop {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if std::mem::replace(&mut self.stopped, true) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

/// Runs a paced computation to its end at once.
pub fn finish<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// A paced computation run a unit at a time. It is `Send` and `Sync`, as its
/// computation must be, so that a job holding one can live in the app's
/// state and move to a worker.
pub struct Stepped<T> {
    future: Option<Pin<Box<dyn Future<Output = T> + Send + Sync>>>,
}

impl<T> Stepped<T> {
    pub fn new(future: impl Future<Output = T> + Send + Sync + 'static) -> Self {
        Self {
            future: Some(Box::pin(future)),
        }
    }

    /// Runs the computation's next unit. `Some` carries its result where that
    /// unit was its last; the computation is spent after it, and stepping it
    /// again returns `None`.
    pub fn step(&mut self) -> Option<T> {
        let future = self.future.as_mut()?;
        match future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        {
            Poll::Ready(value) => {
                self.future = None;
                Some(value)
            }
            Poll::Pending => None,
        }
    }

    /// Whether the computation has returned its result.
    pub fn spent(&self) -> bool {
        self.future.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums `0..count`, counting one item an addend.
    async fn sum(count: usize, pace: &Pace) -> usize {
        let mut total = 0;
        for value in 0..count {
            total += value;
            pace.tick(1).await;
        }
        total
    }

    /// A unit holds `UNIT_ITEMS` items: stepped, the sum stops once a unit
    /// and comes out as it does run at once.
    #[test]
    fn a_paced_computation_stops_once_a_unit_and_ends_as_it_does_at_once() {
        let count = 5 * UNIT_ITEMS / 2;
        let pace = Pace::default();
        let whole = finish(sum(count, &pace));
        let mut stepped = Stepped::new(async move {
            let pace = Pace::default();
            sum(count, &pace).await
        });
        let mut steps = 1;
        let stepped_total = loop {
            if let Some(total) = stepped.step() {
                break total;
            }
            steps += 1;
        };
        assert_eq!(stepped_total, whole);
        assert_eq!(whole, count * (count - 1) / 2);
        assert_eq!(steps, 3, "two whole units and a half");
        assert!(stepped.spent());
        assert_eq!(stepped.step(), None, "a spent computation stays spent");
    }

    /// A count past a unit stops the computation at once.
    #[test]
    fn a_count_past_a_unit_stops_at_once() {
        let mut stepped = Stepped::new(async move {
            let pace = Pace::default();
            pace.tick(3 * UNIT_ITEMS).await;
            pace.tick(1).await;
            7
        });
        assert_eq!(stepped.step(), None);
        assert_eq!(stepped.step(), Some(7));
    }
}
