//! Smoothed-aggregation multigrid: the preconditioner the stationary flux's
//! solve takes its conjugate gradients through, built and applied a paced
//! unit at a time.
//!
//! The solve's system is a stiffness matrix, a Laplacian in the medium's
//! tensor, and Jacobi's diagonal left conjugate gradients a count that grows
//! with the mesh: 1,548 iterations on the 85,826 nodes of a remesh of the
//! default box, 4.1 s on the worker and about 1,200 frames without one
//! (2026-12-12). Aggregation lumps strongly coupled nodes into one coarse
//! unknown each, smooths the lumps' indicators once by damped Jacobi into a
//! prolongation `P`, and takes `P^T A P` as the coarse matrix, down to a few
//! hundred unknowns solved densely. A V-cycle, one forward Gauss-Seidel
//! sweep before the coarse correction and one backward after, is symmetric
//! and positive, so conjugate gradients keep their guarantees: the same
//! remesh then took 20 iterations and 0.35 s with the setup (2026-12-12).
//!
//! Everything runs in a fixed order and takes no function past a square
//! root, so a matrix gives the same hierarchy and the same cycles in any
//! slices and on any platform.

use crate::pace::Pace;

/// A coupling counts as strong past this share of the root of the two
/// diagonals' product. On the box at 85,826 nodes, `0.08` coarsened to
/// 10,286, 1,039 and 105 unknowns, 1.40 times the fine matrix's entries in
/// all, in 20 iterations; `0` (every coupling) in 39 and `0.25` stalled on
/// the first level (2026-12-12).
const STRENGTH: f64 = 0.08;

/// The rows a grid may keep and still be the coarsest.
const COARSEST_ROWS: usize = 400;

/// The coarsest grid is factored densely up to this many rows, which only a
/// stalled coarsening leaves past [`COARSEST_ROWS`]; past it, the cycle's
/// coarsest correction is a symmetric Gauss-Seidel sweep, which still
/// preconditions where a dense factor would take gigabytes.
const DENSE_ROWS: usize = 1_000;

/// A coarsening that keeps more than this share of its grid's rows has
/// stalled: its couplings are too weak to lump.
const STALLED: f64 = 0.85;

/// The entries all grids may hold, against the finest grid's.
const COMPLEXITY: usize = 3;

const MAX_GRIDS: usize = 16;

/// Power steps for the radius of `D^-1 A`, which sets the prolongation's
/// damping.
const POWER_STEPS: usize = 15;

/// Rows between paced ticks.
const CHUNK: usize = 256;

/// A sparse matrix by rows, each row's columns ascending.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SparseRows {
    width: usize,
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl SparseRows {
    /// The square matrix of `size` rows summing `matrices`, each an element's
    /// on its `elements` nodes. An entry's terms add in the elements' order.
    pub(crate) async fn assembled<const N: usize>(
        size: usize,
        elements: &[[u32; N]],
        matrices: &[[[f64; N]; N]],
        pace: &Pace,
    ) -> Self {
        // The elements touching each node, in order, with the node's place
        // in each.
        let mut offsets = vec![0usize; size + 1];
        for nodes in elements {
            for node in nodes {
                offsets[*node as usize + 1] += 1;
            }
        }
        for node in 0..size {
            offsets[node + 1] += offsets[node];
        }
        let mut next = offsets.clone();
        let mut touching = vec![(0u32, 0u8); offsets[size]];
        for (element, nodes) in elements.iter().enumerate() {
            for (local, node) in nodes.iter().enumerate() {
                touching[next[*node as usize]] = (element as u32, local as u8);
                next[*node as usize] += 1;
            }
        }
        pace.tick(elements.len() * N).await;
        let mut rows = Rows::new(size);
        for row in 0..size {
            for &(element, local) in &touching[offsets[row]..offsets[row + 1]] {
                let nodes = &elements[element as usize];
                for (node, value) in nodes
                    .iter()
                    .zip(&matrices[element as usize][local as usize])
                {
                    rows.add(*node, *value);
                }
            }
            rows.close();
            pace.tick((offsets[row + 1] - offsets[row]) * N).await;
        }
        rows.finished(size)
    }

    pub(crate) fn rows(&self) -> usize {
        self.starts.len() - 1
    }

    fn nonzeros(&self) -> usize {
        self.values.len()
    }

    fn row(&self, row: usize) -> (&[u32], &[f64]) {
        let range = self.starts[row]..self.starts[row + 1];
        (&self.columns[range.clone()], &self.values[range])
    }

    fn diagonal(&self) -> Vec<f64> {
        (0..self.rows())
            .map(|row| {
                let (columns, values) = self.row(row);
                columns
                    .binary_search(&(row as u32))
                    .map_or(0.0, |index| values[index])
            })
            .collect()
    }

    /// `y = A x`.
    pub(crate) async fn apply(&self, x: &[f64], y: &mut [f64], pace: &Pace) {
        let rows = self.rows();
        for first in (0..rows).step_by(CHUNK) {
            let last = (first + CHUNK).min(rows);
            for (row, value) in y[first..last].iter_mut().enumerate() {
                let (columns, values) = self.row(first + row);
                *value = columns
                    .iter()
                    .zip(values)
                    .map(|(column, value)| value * x[*column as usize])
                    .sum();
            }
            pace.tick(self.starts[last] - self.starts[first]).await;
        }
    }

    /// `y = A^T x`, scattered a row of `A` at a time.
    async fn apply_transposed(&self, x: &[f64], y: &mut [f64], pace: &Pace) {
        y.fill(0.0);
        let rows = self.rows();
        for first in (0..rows).step_by(CHUNK) {
            let last = (first + CHUNK).min(rows);
            for (row, scale) in x[first..last].iter().enumerate() {
                let (columns, values) = self.row(first + row);
                for (column, value) in columns.iter().zip(values) {
                    y[*column as usize] += value * scale;
                }
            }
            pace.tick(self.starts[last] - self.starts[first]).await;
        }
    }

    async fn transposed(&self, pace: &Pace) -> Self {
        let mut starts = vec![0usize; self.width + 1];
        for column in &self.columns {
            starts[*column as usize + 1] += 1;
        }
        for column in 0..self.width {
            starts[column + 1] += starts[column];
        }
        let mut next = starts.clone();
        let mut columns = vec![0u32; self.nonzeros()];
        let mut values = vec![0.0; self.nonzeros()];
        for row in 0..self.rows() {
            let (row_columns, row_values) = self.row(row);
            for (column, value) in row_columns.iter().zip(row_values) {
                let place = &mut next[*column as usize];
                columns[*place] = row as u32;
                values[*place] = *value;
                *place += 1;
            }
            pace.tick(row_columns.len()).await;
        }
        Self {
            width: self.rows(),
            starts,
            columns,
            values,
        }
    }

    /// `A B`, a row of `A` at a time.
    async fn product(&self, other: &Self, pace: &Pace) -> Self {
        let mut rows = Rows::new(other.width);
        for row in 0..self.rows() {
            let (columns, values) = self.row(row);
            let mut products = 0;
            for (middle, left) in columns.iter().zip(values) {
                let (other_columns, other_values) = other.row(*middle as usize);
                for (column, right) in other_columns.iter().zip(other_values) {
                    rows.add(*column, left * right);
                }
                products += other_columns.len();
            }
            rows.close();
            pace.tick(products).await;
        }
        rows.finished(other.width)
    }
}

/// Rows accumulated one at a time: each row's entries summed by column in
/// the order they come, then laid out with their columns ascending.
struct Rows {
    marker: Vec<usize>,
    sums: Vec<f64>,
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl Rows {
    fn new(width: usize) -> Self {
        Self {
            marker: vec![usize::MAX; width],
            sums: vec![0.0; width],
            starts: vec![0],
            columns: Vec::new(),
            values: Vec::new(),
        }
    }

    fn add(&mut self, column: u32, value: f64) {
        let row = self.starts.len() - 1;
        let column_index = column as usize;
        if self.marker[column_index] != row {
            self.marker[column_index] = row;
            self.sums[column_index] = 0.0;
            self.columns.push(column);
        }
        self.sums[column_index] += value;
    }

    fn close(&mut self) {
        let first = *self.starts.last().expect("rows start at zero");
        self.columns[first..].sort_unstable();
        for column in &self.columns[first..] {
            self.values.push(self.sums[*column as usize]);
        }
        self.starts.push(self.columns.len());
    }

    fn finished(self, width: usize) -> SparseRows {
        SparseRows {
            width,
            starts: self.starts,
            columns: self.columns,
            values: self.values,
        }
    }
}

/// One grid of the hierarchy, with its cycle's vectors.
struct Grid {
    matrix: SparseRows,
    diagonal: Vec<f64>,
    right: Vec<f64>,
    solution: Vec<f64>,
    scratch: Vec<f64>,
}

impl Grid {
    fn new(matrix: SparseRows) -> Self {
        let rows = matrix.rows();
        Self {
            diagonal: matrix.diagonal(),
            matrix,
            right: vec![0.0; rows],
            solution: vec![0.0; rows],
            scratch: vec![0.0; rows],
        }
    }

    /// One Gauss-Seidel sweep on `A solution = right`, forward or backward.
    async fn sweep(&mut self, backward: bool, pace: &Pace) {
        let rows = self.matrix.rows();
        for first in (0..rows).step_by(CHUNK) {
            let last = (first + CHUNK).min(rows);
            for index in first..last {
                let row = if backward { rows - 1 - index } else { index };
                let (columns, values) = self.matrix.row(row);
                let mut sum = self.right[row];
                for (column, value) in columns.iter().zip(values) {
                    if *column as usize != row {
                        sum -= value * self.solution[*column as usize];
                    }
                }
                let diagonal = self.diagonal[row];
                self.solution[row] = if diagonal > 0.0 { sum / diagonal } else { 0.0 };
            }
            let (low, high) = if backward {
                (rows - last, rows - first)
            } else {
                (first, last)
            };
            pace.tick(self.matrix.starts[high] - self.matrix.starts[low])
                .await;
        }
    }

    /// `scratch = right - A solution`.
    async fn residual(&mut self, pace: &Pace) {
        self.matrix
            .apply(&self.solution, &mut self.scratch, pace)
            .await;
        for (scratch, right) in self.scratch.iter_mut().zip(&self.right) {
            *scratch = right - *scratch;
        }
    }
}

/// A smoothed-aggregation hierarchy over a symmetric positive semidefinite
/// matrix whose null space, if any, is the constants on each of its
/// connected parts.
pub(crate) struct Multigrid {
    /// Finest first.
    grids: Vec<Grid>,
    /// Each one's onto the grid finer than it.
    prolongations: Vec<SparseRows>,
    /// The coarsest grid's dense Cholesky factor, lower triangle by rows.
    factor: Option<Vec<f64>>,
}

impl Multigrid {
    pub(crate) async fn new(matrix: SparseRows, pace: &Pace) -> Self {
        let allowed = COMPLEXITY * matrix.nonzeros();
        let mut held = matrix.nonzeros();
        let mut grids = vec![Grid::new(matrix)];
        let mut prolongations = Vec::new();
        while grids.len() < MAX_GRIDS {
            let grid = grids.last().expect("the finest grid");
            let rows = grid.matrix.rows();
            if rows <= COARSEST_ROWS {
                break;
            }
            let (aggregates, count) = aggregated(&grid.matrix, &grid.diagonal, pace).await;
            if count as f64 > STALLED * rows as f64 {
                break;
            }
            let radius = spectral_radius(&grid.matrix, &grid.diagonal, pace).await;
            if !radius.is_finite() || radius <= 0.0 {
                break;
            }
            let prolongation = smoothed(
                &grid.matrix,
                &grid.diagonal,
                &aggregates,
                count,
                4.0 / (3.0 * radius),
                pace,
            )
            .await;
            let restriction = prolongation.transposed(pace).await;
            let coarse = restriction
                .product(&grid.matrix.product(&prolongation, pace).await, pace)
                .await;
            held += coarse.nonzeros();
            if held > allowed {
                break;
            }
            grids.push(Grid::new(coarse));
            prolongations.push(prolongation);
        }
        let coarsest = &grids.last().expect("the finest grid").matrix;
        let factor = if coarsest.rows() <= DENSE_ROWS {
            Some(dense_factor(coarsest, pace).await)
        } else {
            None
        };
        Self {
            grids,
            prolongations,
            factor,
        }
    }

    /// The finest grid's matrix, the one the hierarchy was built on.
    pub(crate) fn matrix(&self) -> &SparseRows {
        &self.grids[0].matrix
    }

    /// The grids' row counts, finest first.
    #[cfg(test)]
    pub(crate) fn sizes(&self) -> Vec<usize> {
        self.grids.iter().map(|grid| grid.matrix.rows()).collect()
    }

    /// One V-cycle from zero on `A result = right`.
    pub(crate) async fn precondition(&mut self, right: &[f64], result: &mut [f64], pace: &Pace) {
        self.grids[0].right.copy_from_slice(right);
        let coarsest = self.grids.len() - 1;
        for level in 0..coarsest {
            let (finer, coarser) = self.grids.split_at_mut(level + 1);
            let (fine, coarse) = (&mut finer[level], &mut coarser[0]);
            fine.solution.fill(0.0);
            fine.sweep(false, pace).await;
            fine.residual(pace).await;
            self.prolongations[level]
                .apply_transposed(&fine.scratch, &mut coarse.right, pace)
                .await;
        }
        let grid = &mut self.grids[coarsest];
        if let Some(factor) = &self.factor {
            dense_solve(factor, &grid.right, &mut grid.solution, pace).await;
        } else {
            grid.solution.fill(0.0);
            grid.sweep(false, pace).await;
            grid.sweep(true, pace).await;
        }
        for level in (0..coarsest).rev() {
            let (finer, coarser) = self.grids.split_at_mut(level + 1);
            let (fine, coarse) = (&mut finer[level], &coarser[0]);
            self.prolongations[level]
                .apply(&coarse.solution, &mut fine.scratch, pace)
                .await;
            for (solution, correction) in fine.solution.iter_mut().zip(&fine.scratch) {
                *solution += correction;
            }
            fine.sweep(true, pace).await;
        }
        result.copy_from_slice(&self.grids[0].solution);
    }
}

/// Each row's aggregate, and how many there are: a first pass lumps each
/// node whose strong neighbours are all free with them, a second attaches
/// what is left to the first pass's aggregate it couples to most strongly,
/// and a third lumps the rest with their free strong neighbours.
async fn aggregated(matrix: &SparseRows, diagonal: &[f64], pace: &Pace) -> (Vec<u32>, usize) {
    const FREE: u32 = u32::MAX;
    let rows = matrix.rows();
    let strong = |row: usize, column: u32, value: f64| {
        let column = column as usize;
        column != row
            && diagonal[row] > 0.0
            && diagonal[column] > 0.0
            && value.abs() > STRENGTH * (diagonal[row] * diagonal[column]).sqrt()
    };
    let mut aggregates = vec![FREE; rows];
    let mut count = 0u32;
    for row in 0..rows {
        let (columns, values) = matrix.row(row);
        if aggregates[row] == FREE {
            let mut any = false;
            let mut free = true;
            for (column, value) in columns.iter().zip(values) {
                if strong(row, *column, *value) {
                    any = true;
                    free &= aggregates[*column as usize] == FREE;
                }
            }
            if any && free {
                aggregates[row] = count;
                for (column, value) in columns.iter().zip(values) {
                    if strong(row, *column, *value) {
                        aggregates[*column as usize] = count;
                    }
                }
                count += 1;
            }
        }
        pace.tick(columns.len()).await;
    }
    let first = aggregates.clone();
    for (row, aggregate_of_row) in aggregates.iter_mut().enumerate() {
        let (columns, values) = matrix.row(row);
        if *aggregate_of_row == FREE {
            let mut best: Option<(f64, u32)> = None;
            for (column, value) in columns.iter().zip(values) {
                let aggregate = first[*column as usize];
                if strong(row, *column, *value)
                    && aggregate != FREE
                    && best.is_none_or(|(strongest, _)| value.abs() > strongest)
                {
                    best = Some((value.abs(), aggregate));
                }
            }
            if let Some((_, aggregate)) = best {
                *aggregate_of_row = aggregate;
            }
        }
        pace.tick(columns.len()).await;
    }
    for row in 0..rows {
        let (columns, values) = matrix.row(row);
        if aggregates[row] == FREE {
            aggregates[row] = count;
            for (column, value) in columns.iter().zip(values) {
                if strong(row, *column, *value) && aggregates[*column as usize] == FREE {
                    aggregates[*column as usize] = count;
                }
            }
            count += 1;
        }
        pace.tick(columns.len()).await;
    }
    (aggregates, count as usize)
}

/// The largest eigenvalue of `D^-1 A`, by power steps from a fixed start.
async fn spectral_radius(matrix: &SparseRows, diagonal: &[f64], pace: &Pace) -> f64 {
    let rows = matrix.rows();
    let mut vector = (0..rows)
        .map(|row| ((row * 7_919) % 101) as f64 / 101.0 + 0.1)
        .collect::<Vec<_>>();
    let norm = dot(&vector, &vector).sqrt();
    vector.iter_mut().for_each(|value| *value /= norm);
    let mut image = vec![0.0; rows];
    let mut radius = 0.0;
    for _ in 0..POWER_STEPS {
        matrix.apply(&vector, &mut image, pace).await;
        for (value, diagonal) in image.iter_mut().zip(diagonal) {
            *value = if *diagonal > 0.0 {
                *value / diagonal
            } else {
                0.0
            };
        }
        radius = dot(&image, &image).sqrt();
        if !radius.is_finite() || radius == 0.0 {
            return radius;
        }
        for (value, image) in vector.iter_mut().zip(&image) {
            *value = image / radius;
        }
        pace.tick(3 * rows).await;
    }
    radius
}

/// `P = (I - omega D^-1 A) T`, `T` the aggregates' indicators.
async fn smoothed(
    matrix: &SparseRows,
    diagonal: &[f64],
    aggregates: &[u32],
    count: usize,
    omega: f64,
    pace: &Pace,
) -> SparseRows {
    let tentative = SparseRows {
        width: count,
        starts: (0..=aggregates.len()).collect(),
        columns: aggregates.to_vec(),
        values: vec![1.0; aggregates.len()],
    };
    let mut prolongation = matrix.product(&tentative, pace).await;
    drop(tentative);
    for (row, aggregate) in aggregates.iter().enumerate() {
        let scale = if diagonal[row] > 0.0 {
            -omega / diagonal[row]
        } else {
            0.0
        };
        let range = prolongation.starts[row]..prolongation.starts[row + 1];
        let entries = range.len();
        for index in range {
            prolongation.values[index] *= scale;
            if prolongation.columns[index] == *aggregate {
                prolongation.values[index] += 1.0;
            }
        }
        pace.tick(entries).await;
    }
    prolongation
}

/// The coarsest matrix's Cholesky factor, lower triangle by rows. The matrix
/// is singular along each connected part's constants; a shift of `1e-10` of
/// its mean diagonal, and as much as a floor under every pivot, factors it
/// anyway, and the constants the solve then amplifies are the ones the
/// caller takes away.
async fn dense_factor(matrix: &SparseRows, pace: &Pace) -> Vec<f64> {
    let rows = matrix.rows();
    let mut factor = vec![0.0; rows * rows];
    for row in 0..rows {
        let (columns, values) = matrix.row(row);
        for (column, value) in columns.iter().zip(values) {
            factor[row * rows + *column as usize] = *value;
        }
    }
    let mean = (0..rows).map(|row| factor[row * rows + row]).sum::<f64>() / rows.max(1) as f64;
    let shift = 1.0e-10 * mean.abs().max(f64::MIN_POSITIVE);
    for row in 0..rows {
        factor[row * rows + row] += shift;
    }
    for row in 0..rows {
        let (above, current) = factor.split_at_mut(row * rows);
        for column in 0..=row {
            let prefix = if column == row {
                dot(&current[..column], &current[..column])
            } else {
                dot(
                    &current[..column],
                    &above[column * rows..column * rows + column],
                )
            };
            let value = current[column] - prefix;
            current[column] = if column == row {
                value.max(shift).sqrt()
            } else {
                value / above[column * rows + column]
            };
        }
        current[row + 1..rows].fill(0.0);
        pace.tick(row * (row + 1) / 2 + 1).await;
    }
    factor
}

/// `L L^T x = right` for the lower factor `L`, by rows.
async fn dense_solve(factor: &[f64], right: &[f64], solution: &mut [f64], pace: &Pace) {
    let rows = right.len();
    for row in 0..rows {
        let lower = &factor[row * rows..row * rows + row];
        solution[row] = (right[row] - dot(lower, &solution[..row])) / factor[row * rows + row];
    }
    pace.tick(rows * rows / 2).await;
    for row in (0..rows).rev() {
        solution[row] /= factor[row * rows + row];
        let value = solution[row];
        for (earlier, entry) in solution[..row]
            .iter_mut()
            .zip(&factor[row * rows..row * rows + row])
        {
            *earlier -= entry * value;
        }
    }
    pace.tick(rows * rows / 2).await;
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pace::finish;

    /// The five-point Laplacian on a `side` by `side` grid with no boundary
    /// conditions: singular along the constants, as the flux's system is.
    fn laplacian(side: usize) -> SparseRows {
        let size = side * side;
        let mut rows = Rows::new(size);
        for y in 0..side {
            for x in 0..side {
                let node = (y * side + x) as u32;
                let mut neighbours = Vec::new();
                if x > 0 {
                    neighbours.push(node - 1);
                }
                if x + 1 < side {
                    neighbours.push(node + 1);
                }
                if y > 0 {
                    neighbours.push(node - side as u32);
                }
                if y + 1 < side {
                    neighbours.push(node + side as u32);
                }
                rows.add(node, neighbours.len() as f64);
                for neighbour in neighbours {
                    rows.add(neighbour, -1.0);
                }
                rows.close();
            }
        }
        rows.finished(size)
    }

    /// Two triangles' matrices on four nodes sum where they share an edge,
    /// in the elements' order, with each row's columns ascending.
    #[test]
    fn element_matrices_sum_onto_their_nodes() {
        let elements = [[0u32, 1, 2], [2, 1, 3]];
        let matrices = [
            [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]],
            [[10.0, 20.0, 30.0], [20.0, 40.0, 50.0], [30.0, 50.0, 60.0]],
        ];
        let assembled = finish(SparseRows::assembled(
            4,
            &elements,
            &matrices,
            &Pace::default(),
        ));
        let dense = |row: usize| {
            let (columns, values) = assembled.row(row);
            let mut dense = [0.0; 4];
            for (column, value) in columns.iter().zip(values) {
                dense[*column as usize] = *value;
            }
            dense
        };
        assert_eq!(dense(0), [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(dense(1), [2.0, 4.0 + 40.0, 5.0 + 20.0, 50.0]);
        assert_eq!(dense(2), [3.0, 5.0 + 20.0, 6.0 + 10.0, 30.0]);
        assert_eq!(dense(3), [0.0, 50.0, 30.0, 60.0]);
        for row in 0..4 {
            let (columns, _) = assembled.row(row);
            assert!(columns.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    /// A product and a transpose agree with the dense arithmetic.
    #[test]
    fn products_and_transposes_are_the_dense_ones() {
        let pace = Pace::default();
        let left = laplacian(3);
        let right = SparseRows {
            width: 2,
            starts: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            columns: vec![0, 0, 1, 0, 1, 1, 0, 0, 1],
            values: vec![1.0, 2.0, 0.5, -1.0, 3.0, 1.0, 0.25, 2.0, -2.0],
        };
        let product = finish(left.product(&right, &pace));
        let transposed = finish(product.transposed(&pace));
        for row in 0..9 {
            for column in 0..2 {
                let expected = (0..9)
                    .map(|middle| {
                        let (columns, values) = left.row(row);
                        let left = columns
                            .binary_search(&(middle as u32))
                            .map_or(0.0, |index| values[index]);
                        let right = if right.columns[middle] == column as u32 {
                            right.values[middle]
                        } else {
                            0.0
                        };
                        left * right
                    })
                    .sum::<f64>();
                let find = |matrix: &SparseRows, row: usize, column: usize| {
                    let (columns, values) = matrix.row(row);
                    columns
                        .binary_search(&(column as u32))
                        .map_or(0.0, |index| values[index])
                };
                assert_eq!(find(&product, row, column), expected, "{row},{column}");
                assert_eq!(find(&transposed, column, row), expected, "{row},{column}");
            }
        }
    }

    /// The dense factor solves the matrix it was taken of, to its shift: a
    /// Laplacian made definite by a unit diagonal, to 2.4e-10.
    #[test]
    fn the_dense_factor_solves_its_matrix() {
        let pace = Pace::default();
        let mut matrix = laplacian(9);
        for row in 0..matrix.rows() {
            let index =
                matrix.starts[row] + matrix.row(row).0.binary_search(&(row as u32)).unwrap();
            matrix.values[index] += 1.0;
        }
        let right = (0..matrix.rows())
            .map(|row| ((row * 13) % 7) as f64 - 3.0)
            .collect::<Vec<_>>();
        let factor = finish(dense_factor(&matrix, &pace));
        let mut solution = vec![0.0; matrix.rows()];
        finish(dense_solve(&factor, &right, &mut solution, &pace));
        let mut product = vec![0.0; matrix.rows()];
        finish(matrix.apply(&solution, &mut product, &pace));
        for (row, (product, right)) in product.iter().zip(&right).enumerate() {
            assert!(
                (product - right).abs() < 1.0e-8,
                "{row}: {product} against {right}"
            );
        }
    }

    /// Preconditioned by one V-cycle, conjugate gradients solve a Laplacian
    /// of 16,384 unknowns to 1e-8 in 9 iterations, where Jacobi takes
    /// hundreds, the hierarchy coarsening to 2,752 and 330 unknowns, the
    /// last solved densely (2026-12-12).
    #[test]
    fn a_cycle_preconditions_a_laplacian() {
        let pace = Pace::default();
        let side = 128;
        let matrix = laplacian(side);
        let size = matrix.rows();
        let mut right = (0..size)
            .map(|node| ((node * 37) % 17) as f64 - 8.0)
            .collect::<Vec<_>>();
        let mean = right.iter().sum::<f64>() / size as f64;
        right.iter_mut().for_each(|value| *value -= mean);
        let mut multigrid = finish(Multigrid::new(matrix.clone(), &pace));
        let sizes = multigrid.sizes();
        assert!(sizes.len() >= 3, "coarsened to {sizes:?}");
        assert!(
            *sizes.last().unwrap() <= COARSEST_ROWS,
            "coarsened to {sizes:?}"
        );
        assert!(multigrid.factor.is_some());
        let mean_free = |values: &mut [f64]| {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            values.iter_mut().for_each(|value| *value -= mean);
        };
        let norm = dot(&right, &right).sqrt();
        let mut solution = vec![0.0; size];
        let mut residual = right.clone();
        let mut preconditioned = vec![0.0; size];
        finish(multigrid.precondition(&residual, &mut preconditioned, &pace));
        mean_free(&mut preconditioned);
        let mut direction = preconditioned.clone();
        let mut residual_dot = dot(&residual, &preconditioned);
        let mut product = vec![0.0; size];
        let mut iterations = 0;
        while dot(&residual, &residual).sqrt() > 1.0e-8 * norm {
            iterations += 1;
            assert!(iterations <= 15, "past 15 iterations on {sizes:?}");
            finish(matrix.apply(&direction, &mut product, &pace));
            let step = residual_dot / dot(&direction, &product);
            for node in 0..size {
                solution[node] += step * direction[node];
                residual[node] -= step * product[node];
            }
            finish(multigrid.precondition(&residual, &mut preconditioned, &pace));
            mean_free(&mut preconditioned);
            let next = dot(&residual, &preconditioned);
            for node in 0..size {
                direction[node] = preconditioned[node] + next / residual_dot * direction[node];
            }
            residual_dot = next;
        }
        finish(matrix.apply(&solution, &mut product, &pace));
        let gap = product
            .iter()
            .zip(&right)
            .map(|(left, right)| (left - right) * (left - right))
            .sum::<f64>()
            .sqrt();
        assert!(gap <= 1.0e-8 * norm, "solved to {:e}", gap / norm);
        eprintln!("{iterations} iterations on {sizes:?}");
    }

    /// Couplings too weak to call strong lump nothing: the hierarchy stops
    /// at the fine grid, past the dense limit, and its cycle is a symmetric
    /// sweep, not a factor of the whole.
    #[test]
    fn a_stalled_coarsening_keeps_a_sweep() {
        let pace = Pace::default();
        let side = 40;
        let mut matrix = laplacian(side);
        for row in 0..matrix.rows() {
            let range = matrix.starts[row]..matrix.starts[row + 1];
            for index in range {
                if matrix.columns[index] as usize == row {
                    matrix.values[index] *= 100.0;
                }
            }
        }
        let mut multigrid = finish(Multigrid::new(matrix, &pace));
        assert_eq!(multigrid.sizes(), vec![side * side]);
        assert!(multigrid.factor.is_none());
        let right = vec![1.0; side * side];
        let mut result = vec![0.0; side * side];
        finish(multigrid.precondition(&right, &mut result, &pace));
        assert!(result.iter().all(|value| value.is_finite() && *value > 0.0));
    }
}
