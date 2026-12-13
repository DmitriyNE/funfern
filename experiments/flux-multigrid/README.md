# Root-node and energy-minimizing multigrid for the flux cleanup

The check plan.md's Maintenance item asked for before building an
energy-minimizing hierarchy for the stationary flux's solve: whether PyAMG's
root-node solver beats smoothed aggregation, as `crates/funfern-core/src/multigrid.rs`
builds it (d7bfc25), several times over on the cleanup's own systems. It did
not, and the hierarchy was not built (2026-12-13, the user's call; the
engineering log has the entry). Production code is not modified.

## The systems

`export.diff` adds the anisotropy study `study_stationary_solve` to
`crates/funfern-core/src/canonical_stationary.rs`, with an export of the
solve's system under `STUDY_EXPORT`. It meshes the default box at a coarse
edge and a fine one, carries the compatible flux of a smooth potential from
the coarse mesh to the fine, and solves for its stationary part as the
handoff does, twice, logging the job; then it writes the fine system: `A.mtx`
(the stiffness `C^T W J C` of the 7-node elements, Matrix Market), `b.txt`
(the flux's force, each component's mean taken out), `labels.txt` (each
node's component), `xy.txt` (the nodes) and `meta.json` (with the tolerance
the job stops at). `STUDY_RATIO` sets the medium's axis ratio and turns its
frame 0.5 rad off the mesh's lines.

| System  | Edges        | Nodes  | Elements | Axis ratio | Tolerance |
|---------|--------------|--------|----------|------------|-----------|
| 22k-iso | 0.08 to 0.05 | 22,134 | 7,296    | 1          | 1e-6      |
| 22k-2.4 |              |        |          | 2.4        | 6.45e-7   |
| 22k-64  |              |        |          | 64         | 1.25e-7   |
| 22k-1e4 |              |        |          | 1e4        | 1e-8      |
| 86k-64  | 0.04 to 0.025| 85,826 | 28,456   | 64         | 1.25e-7   |
| 86k-1e4 |              |        |          | 1e4        | 1e-8      |

The 86k systems are a remesh's size in the gallery. Funfern's own solve took
19, 33, 518 and 6,919 iterations on the 22k systems, and 554 (4.3 s) and
15,815 (119 s) on the 86k ones.

## The solve

`amg_study.py` builds each hierarchy and runs funfern's conjugate gradients
on it: one V-cycle a preconditioning, each residual and each preconditioned
residual with its component's mean taken out, stopped at
`|r| <= tolerance |b|`. Every setup takes funfern's cycle, one forward
Gauss-Seidel sweep before the coarse correction and one backward after, the
coarsest grid at 400 rows or fewer solved densely, and the constant per
component as the near-null space. Work is the iterations times the cycle's
complexity plus the matrix product, in fine-matrix products; PyAMG's cycle
complexity leaves extra smoother sweeps out, so the "2 sweeps" rows
understate theirs. Setup and solve times are PyAMG's, C++ kernels driven
from Python, and compare setups with one another only.

`sa (funfern)` is funfern's hierarchy in PyAMG: the symmetric strength at
0.08, standard aggregation, and the prolongation smoothed once by Jacobi at
4/3 over the radius of `D^-1 A`. It took 20, 35, 546 and 7,249 iterations
on the 22k systems against funfern's 19, 33, 518 and 6,919, on the same first
coarse grids and second ones within a few per cent. PyAMG's setup starts from
random vectors, so repeated runs differ by a few iterations.

## Results

`results.txt` holds every run. Funfern's hierarchy against the root-node
setup that did best on the anisotropic systems:

| System  | sa (funfern)            | Root-node                         | Work      | Setup          |
|---------|-------------------------|-----------------------------------|-----------|----------------|
| 22k-iso | 20 it, work 74          | 18 it, work 69 (P 8 x 3)          | 1.1 times | 0.05 to 0.35 s |
| 22k-2.4 | 35 it, work 119         | 19 it, work 74 (P 8 x 3)          | 1.6 times | 0.04 to 0.33 s |
| 22k-64  | 546 it, work 1,822      | 141 it, work 587 (P 8 x 3)        | 3.1 times | 0.04 to 0.38 s |
| 22k-1e4 | 7,249 it, work 24,198   | 1,553 it, work 6,463 (P 8 x 3)    | 3.7 times | 0.04 to 0.37 s |
| 86k-64  | 588 it, work 1,993      | 170 it, work 714 (P 8 x 3)        | 2.8 times | 0.21 to 1.62 s |
| 86k-1e4 | 17,126 it, work 58,050  | 3,853 it, work 16,192 (P 8 x 3)   | 3.6 times | 0.13 to 1.55 s |

"P 8 x 3" is the root-node solver with the evolution measure of strength
(k 2, epsilon 4) and its prolongation energy-minimized by eight steps of
conjugate gradients at degree 3. On the 86k systems, setup counted, it took
3.9 s against 6.0 at 64 and 52 s against 156 at 1e4.

Where the gain comes from, at 22k-1e4: the evolution measure and an
energy-minimizing prolongation in smoothed aggregation took 3,848 iterations,
with the root-node form 3,669; a longer energy minimization, 2,704 and 2,339;
at degree 3, root-node, 1,553. The root-node form itself is worth 1.05 to
1.16 times. PyAMG's evolution measure with Jacobi's prolongation took 348 at
22k-64, where the measure funfern's study tried on 2026-12-13 took 564 at
its best, on first grids of 3,053 and 3,297 unknowns.

## Why it was not built

Root-node cut the work about three times at axis ratios 64 and 1e4, for five
to twelve times smoothed aggregation's setup: end to end 1.5 to 1.9 times at
64 and about 3 at 1e4, with 3,853 iterations still at 1e4 on 85,826 nodes.
On an isotropic medium and at the gallery's only anisotropic ratio, 2.4, its
setup outweighs the iterations it saves, so it would join only behind an
automatic switch on the media's axis ratio. Built, it is about the size of
the smoothed-aggregation commit with an evolution measure and a constrained
energy minimization besides.

## Running it

From the repository root, with a Python that has NumPy, SciPy and PyAMG
(PyAMG had no wheel for Python 3.15; these runs took Python 3.13 with PyAMG
5.4.1, NumPy 2.5.5 and SciPy 1.18.1):

```sh
PYTHON=<python> bash experiments/flux-multigrid/run.sh <output directory> [only=<setup>]...
```

It applies `export.diff` for the build and takes it out on exit, exports the
six systems, and runs every setup on each, the better part of an hour; `only=` keeps the
setups whose names contain it. `export.diff` applies to 20c9b9f.
