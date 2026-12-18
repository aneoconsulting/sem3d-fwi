"""End-to-end evaluation of one source: forward simulation, residual, adjoint simulation, kernels.

This is the unit of work of the backends (local or ArmoniK). Only the traces and the kernels
projected on the parameter grid come out: the strains (several GB per simulation) stay in the
run directories and are deleted at the end.
"""
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import gradient, misfit, sem_io

# Model files the adjoint simulation takes over from the forward simulation
MODEL_FILES = ("Lambda.h5", "Mu.h5", "Rho.h5", "material.spec", "material.input")


class TaskError(RuntimeError):
    """Evaluation failure not caused by the forward simulation (adjoint, kernels, configuration,
    infrastructure): a smaller step in the line search would not help."""


def _kernels(args):
    return gradient.kernels(*args)


def prepare_adjoint(dadj, dfwd):
    """Adjoint directory: same mesh and same model (PMLs included) as the forward simulation."""
    os.makedirs(dadj, exist_ok=True)
    if not os.path.lexists(f"{dadj}/sem"):
        os.symlink(os.path.realpath(f"{dfwd}/sem"), f"{dadj}/sem")
    for fn in MODEL_FILES:
        if os.path.exists(f"{dfwd}/{fn}"):
            shutil.copy(f"{dfwd}/{fn}", dadj)


def run_source(cfg, runner, dfwd, dadj, dobs, grad, source):
    """dfwd: ready forward directory (mesh, model, input.spec with save_strain if grad); source: index
    of the source in cfg.sources (its misfit weights).
    Return dict(u = traces (nsta, nt, 3)) and, if grad, gl and gm (dJ/dlambda, dJ/dmu on the grid),
    plus the PML parts of the gradient if the strains include the PMLs (gradient.kernels_from_sem).
    A forward simulation failure propagates as is (SimulationError), any later failure as
    TaskError; the strains are deleted in all cases."""
    try:
        runner.run(dfwd)
        u = sem_io.read_traces(dfwd, len(cfg.stations))
        if not grad:
            return dict(u=u)
        try:
            g = _adjoint(cfg, runner, dfwd, dadj, dobs, u, misfit.source_weights(cfg.weights, source))
        except Exception as e:
            raise TaskError(f"after the forward simulation of {dfwd}: {type(e).__name__}: {e}") from e
        return dict(u=u, **g)
    finally:
        for d in (dfwd, dadj):
            if not os.environ.get("SEMFWI_KEEP_STRAIN"):  # kept for debugging
                shutil.rmtree(f"{d}/strain", ignore_errors=True)


def _adjoint(cfg, runner, dfwd, dadj, dobs, u, w):
    """Adjoint simulation and kernels projected on the grid: dict(gl, gm, ...); w: misfit weights of the source."""
    prepare_adjoint(dadj, dfwd)
    tau, hist = misfit.adjoint_history(misfit.residual(u, dobs, w, cfg.misfit_quantity, cfg.dt), cfg.dt)
    srcs = sem_io.write_adjoint_sources(dadj, cfg, tau, hist)
    if any(fn.startswith("disp.") for fn in os.listdir(f"{dfwd}/strain")):
        # the forward simulation wrote displacements (strain_mode = 1): SEM3D computes the kernels
        # the adjoint traces are not used: not recorded
        # kernels in the PMLs too if the forward simulation wrote their displacement
        pml = "strain_pml = true;" in open(f"{dfwd}/input.spec").read()
        sem_io.write_input(dadj, cfg, srcs, save_strain=True, strain_mode=2, traces=False, strain_pml=pml)
        link = f"{dadj}/fwd_strain"
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.realpath(f"{dfwd}/strain"), link)
        runner.run(dadj)
        return gradient.kernels_from_sem(cfg, dadj)
    # kernels from the strain files: every point is projected on the grid
    assert cfg.layer_props is None, "layers with constant properties need the kernels computed in SEM3D"
    sem_io.write_input(dadj, cfg, srcs, save_strain=True)
    runner.run(dadj)
    jobs = [(cfg.grid, dfwd, dadj, cfg.dt, 3e7, [r]) for r in range(cfg.nprocs)]
    gl = np.zeros(cfg.grid.shape)
    gm = np.zeros(cfg.grid.shape)
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as ex:
        for kl, km in ex.map(_kernels, jobs):
            gl += kl
            gm += km
    return dict(gl=gl, gm=gm)
