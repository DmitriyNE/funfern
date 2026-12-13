#!/usr/bin/env python3
"""PyAMG on the flux cleanup's systems: smoothed aggregation as funfern builds
it against energy-minimizing and root-node hierarchies.

Each system is a folder of A.mtx, b.txt, labels.txt and meta.json, as
`export.diff`'s study writes it. The solve is funfern's: conjugate gradients
preconditioned by one V-cycle, every residual and preconditioned residual
with each component's mean taken out, stopped at |r| <= tolerance |b|.
Work is iterations times the cycle's complexity plus the matrix product, in
fine-matrix products; PyAMG's cycle complexity leaves extra smoother sweeps
out.

    amg_study.py <system folder>... [only=<part of a setup's name>]...
"""

import json
import sys
import time

import numpy as np
import pyamg
import scipy.io
import scipy.sparse as sp

# funfern's cycle: one forward Gauss-Seidel sweep before the coarse
# correction, one backward after.
SMOOTHERS = dict(
    presmoother=("gauss_seidel", {"sweep": "forward", "iterations": 1}),
    postsmoother=("gauss_seidel", {"sweep": "backward", "iterations": 1}),
    max_coarse=400,
    coarse_solver="pinv",
)
EVOLUTION = ("evolution", {"k": 2, "proj_type": "l2", "epsilon": 4.0})
ENERGY = ("energy", {"krylov": "cg", "maxiter": 4, "degree": 1, "weighting": "local"})
ENERGY_STRONG = ("energy", {"krylov": "cg", "maxiter": 8, "degree": 2, "weighting": "local"})
SYMMETRIC = ("symmetric", {"theta": 0.08})


def energy(maxiter, degree):
    return ("energy", {"krylov": "cg", "maxiter": maxiter, "degree": degree, "weighting": "local"})


def setups():
    sa = pyamg.smoothed_aggregation_solver
    rn = pyamg.rootnode_solver
    return {
        # funfern's own hierarchy (multigrid.rs, d7bfc25).
        "sa (funfern)": lambda A, B: sa(
            A, B=B, strength=SYMMETRIC, aggregate="standard",
            smooth=("jacobi", {"omega": 4.0 / 3.0}), improve_candidates=None, **SMOOTHERS),
        "sa, energy P": lambda A, B: sa(
            A, B=B, strength=SYMMETRIC, aggregate="standard", smooth=ENERGY,
            improve_candidates=None, **SMOOTHERS),
        "sa, evolution, energy P": lambda A, B: sa(
            A, B=B, strength=EVOLUTION, aggregate="standard", smooth=ENERGY,
            improve_candidates=None, **SMOOTHERS),
        "rootnode, defaults": lambda A, B: rn(A, B=B, **SMOOTHERS),
        "rootnode, symmetric 0.08": lambda A, B: rn(A, B=B, strength=SYMMETRIC, **SMOOTHERS),
        "rootnode, evolution": lambda A, B: rn(A, B=B, strength=EVOLUTION, **SMOOTHERS),
        "rootnode, evolution, strong P": lambda A, B: rn(
            A, B=B, strength=EVOLUTION, smooth=ENERGY_STRONG, **SMOOTHERS),
        # Which ingredient buys what, and how far the knobs go.
        "sa, evolution, jacobi P": lambda A, B: sa(
            A, B=B, strength=EVOLUTION, aggregate="standard",
            smooth=("jacobi", {"omega": 4.0 / 3.0}), improve_candidates=None, **SMOOTHERS),
        "sa, evolution, strong P": lambda A, B: sa(
            A, B=B, strength=EVOLUTION, aggregate="standard", smooth=ENERGY_STRONG,
            improve_candidates=None, **SMOOTHERS),
        "rootnode, evolution, P 16 x 2": lambda A, B: rn(
            A, B=B, strength=EVOLUTION, smooth=energy(16, 2), **SMOOTHERS),
        "rootnode, evolution, P 8 x 3": lambda A, B: rn(
            A, B=B, strength=EVOLUTION, smooth=energy(8, 3), **SMOOTHERS),
        "rootnode, evolution, P 32 x 3": lambda A, B: rn(
            A, B=B, strength=EVOLUTION, smooth=energy(32, 3), **SMOOTHERS),
        "rootnode, evolution k 4, strong P": lambda A, B: rn(
            A, B=B, strength=("evolution", {"k": 4, "proj_type": "l2", "epsilon": 4.0}),
            smooth=ENERGY_STRONG, **SMOOTHERS),
        "rootnode, evolution eps 2, strong P": lambda A, B: rn(
            A, B=B, strength=("evolution", {"k": 2, "proj_type": "l2", "epsilon": 2.0}),
            smooth=ENERGY_STRONG, **SMOOTHERS),
        "rootnode, evolution eps 8, strong P": lambda A, B: rn(
            A, B=B, strength=("evolution", {"k": 2, "proj_type": "l2", "epsilon": 8.0}),
            smooth=ENERGY_STRONG, **SMOOTHERS),
        "rootnode, evolution, strong P, 2 sweeps": lambda A, B: rn(
            A, B=B, strength=EVOLUTION, smooth=ENERGY_STRONG,
            **{**SMOOTHERS,
               "presmoother": ("gauss_seidel", {"sweep": "forward", "iterations": 2}),
               "postsmoother": ("gauss_seidel", {"sweep": "backward", "iterations": 2})}),
    }


def projector(labels, count):
    sizes = np.bincount(labels, minlength=count).astype(float)

    def project(values):
        means = np.bincount(labels, weights=values, minlength=count) / sizes
        return values - means[labels]

    return project


def pcg(A, b, precondition, project, tolerance, limit):
    """funfern's stationary_part: returns the iterations, or None past the limit."""
    x = np.zeros_like(b)
    r = project(b.copy())
    norm = np.linalg.norm(r)
    z = project(precondition(r))
    p = z.copy()
    rz = r @ z
    for iteration in range(1, limit + 1):
        q = A @ p
        step = rz / (p @ q)
        x += step * p
        r = project(r - step * q)
        if np.linalg.norm(r) <= tolerance * norm:
            return iteration, x
        z = project(precondition(r))
        next_rz = r @ z
        p = z + (next_rz / rz) * p
        rz = next_rz
    return None, x


def study(folder, names):
    folder = folder.rstrip("/") + "/"
    tag = folder.rstrip("/").rsplit("/", 1)[-1]
    meta = json.load(open(folder + "meta.json"))
    A = sp.csr_matrix(scipy.io.mmread(folder + "A.mtx"))
    b = np.loadtxt(folder + "b.txt")
    labels = np.loadtxt(folder + "labels.txt", dtype=np.int64)
    count = meta["components"]
    project = projector(labels, count)
    B = np.zeros((A.shape[0], count))
    B[np.arange(A.shape[0]), labels] = 1.0
    asymmetry = abs(A - A.T).max() / abs(A).max()
    null = np.linalg.norm(A @ B[:, 0]) / np.linalg.norm(A.diagonal())
    print(f"== {tag}: {A.shape[0]} nodes, {A.nnz} entries, tolerance {meta['tolerance']:.3g}, "
          f"asymmetry {asymmetry:.1e}, |A 1| {null:.1e}", flush=True)
    for name, build in setups().items():
        if names and not any(n in name for n in names):
            continue
        started = time.perf_counter()
        try:
            ml = build(A, B)
        except Exception as error:  # a setup that fails is a result too
            print(f"  {name:32} setup failed: {error}", flush=True)
            continue
        setup = time.perf_counter() - started
        M = ml.aspreconditioner(cycle="V")
        started = time.perf_counter()
        iterations, x = pcg(A, b, M.matvec, project, meta["tolerance"], 30_000)
        solve = time.perf_counter() - started
        cycle = ml.cycle_complexity()
        work = None if iterations is None else iterations * (cycle + 1.0)
        sizes = [level.A.shape[0] for level in ml.levels]
        print(f"  {name:32} {str(iterations):>6} it, work {work if work is None else round(work):>7} "
              f"(cycle {cycle:.2f} + matvec), operator {ml.operator_complexity():.2f}, "
              f"setup {setup:6.2f} s, solve {solve:6.2f} s, grids {sizes}", flush=True)


if __name__ == "__main__":
    folders = [arg for arg in sys.argv[1:] if not arg.startswith("only=")]
    names = [arg[5:] for arg in sys.argv[1:] if arg.startswith("only=")]
    for folder in folders:
        study(folder, names)
