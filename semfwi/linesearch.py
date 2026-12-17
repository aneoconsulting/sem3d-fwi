"""The inversion loop of semfwi.inversion.invert as pure functions on a small state, for a task graph
(semfwi.campaign): the caller evaluates the model the state asks for, then gives the outcome back.

    st, x = start(x0, opts)              # evaluate x (J and gradient)
    st, x = advance(pb, st, outcome)     # outcome: (J, gmis) or an error message (str)
    ...                                   # until x is None: st["x"], st["history"]

Same steps as invert with one stage, no regularization, no bias and precond="none" (the node scaling of
the problem): L-BFGS direction, Armijo line search with backtracking by quadratic interpolation, trials
brought back to the bounds, the step halved after a failed simulation, a non-physical model or a
non-finite J, a second attempt by steepest descent (L-BFGS memory cleared) before giving up.
opts: niter, m (L-BFGS memory), step0 (maximum relative change at the first step), c1 (Armijo).
The state is plain data (numpy arrays, lists, numbers): it can be pickled between tasks.
"""
import numpy as np

from . import model
from .inversion import precond_operator
from .optim import LBFGS

DEFAULTS = dict(niter=10, m=5, step0=0.05, c1=1e-4)


def start(x0, opts=None):
    """Initial state; the model to evaluate is x0."""
    o = dict(DEFAULTS, **(opts or {}))
    st = dict(opts=o, phase="start", x=np.asarray(x0, float), J=None, g=None, S=[], Y=[], k=0,
              history=[], xs=[])
    return st, st["x"]


def resume(pb, st, niter):
    """niter more iterations of an inversion that is done, as if they had been asked for at the start; its x is None
    if its line search had failed."""
    if st["phase"] == "failed":
        return st, None
    assert st["phase"] == "done", st["phase"]
    st = dict(st, opts=dict(st["opts"], niter=st["opts"]["niter"] + niter), history=list(st["history"]),
              xs=list(st["xs"]), log=list(st.get("log", [])))
    return _new_iteration(pb, st)


def _optimizer(pb, st):
    opt = LBFGS(m=st["opts"]["m"])
    M = precond_operator(pb, pb.scaling)
    if M is not None:
        opt.precond = M
    opt.s, opt.y = list(st["S"]), list(st["Y"])
    return opt


def _record(st, alpha, trials):
    st["history"].append(dict(it=st["k"], J=float(st["J"]), alpha=float(alpha), trials=int(trials),
                              gnorm=float(np.linalg.norm(st["g"]))))
    st["xs"].append(st["x"].copy())


def _physical(pb, x):
    """None, or why the model of x is not physical (Problem.evaluate raises it before any simulation)."""
    try:
        model.check_bounds(*pb.to_model(x))
    except model.UnphysicalModel as e:
        return str(e)
    return None


def _new_iteration(pb, st):
    if st["k"] >= st["opts"]["niter"]:
        st["phase"] = "done"
        return st, None
    st["k"] += 1
    opt = _optimizer(pb, st)
    g = st["g"]
    p = opt.direction(g)
    gp = g @ p
    if gp >= 0:
        st.setdefault("log", []).append(f"it {st['k']}: not a descent direction: reset")
        opt.reset()
        p = -opt.precond(g)
        gp = g @ p
    st.update(S=opt.s, Y=opt.y, p=p, gp=float(gp), plain=not opt.s, trial=0, trial0=0, Jt0=float(st["J"]),
              alpha=1. if opt.s else st["opts"]["step0"] / np.max(np.abs(p)))
    return _propose(pb, st)


def _propose(pb, st):
    """Next trial model, or the end of the line search (failure: the inversion stops)."""
    while True:
        if st["trial"] < st["trial0"] + 6:
            xt, _ = pb.bound(st["x"] + st["alpha"] * st["p"])
            why = _physical(pb, xt)
            if why is None:
                st["phase"], st["xt"] = "trial", xt
                return st, xt
            st.setdefault("log", []).append(f"it {st['k']} trial {st['trial']}: {why}")
            st["alpha"] *= 0.5
            st["trial"] += 1
            continue
        if st["trial0"] > 0 or st["plain"]:
            st["phase"] = "failed"
            st.setdefault("log", []).append(f"line search failed at iteration {st['k']}")
            return st, None
        # before giving up: clear L-BFGS memory, steepest descent
        opt = _optimizer(pb, st)
        opt.reset()
        p = -opt.precond(st["g"])
        st.update(S=[], Y=[], p=p, gp=float(st["g"] @ p), trial0=st["trial"],
                  alpha=st["opts"]["step0"] / np.max(np.abs(p)))


def advance(pb, st, outcome):
    """outcome of the evaluation of the last model asked for: (J, gmis), or a str (failed simulation)."""
    if st["phase"] == "start":
        if isinstance(outcome, str):
            raise RuntimeError(f"evaluation of the starting model failed: {outcome}")
        st["J"], st["g"] = float(outcome[0]), outcome[1]
        _record(st, 0., 0)
        return _new_iteration(pb, st)
    assert st["phase"] == "trial", st["phase"]
    alpha, c1 = st["alpha"], st["opts"]["c1"]
    if isinstance(outcome, str) or not np.isfinite(outcome[0]):
        why = outcome if isinstance(outcome, str) else f"J = {outcome[0]}"
        st.setdefault("log", []).append(f"it {st['k']} trial {st['trial']} alpha={alpha:.3e} failed ({why})")
        st["alpha"] *= 0.5
        st["trial"] += 1
        return _propose(pb, st)
    Jt, gt = float(outcome[0]), outcome[1]
    if Jt <= st["Jt0"] + c1 * alpha * st["gp"]:
        opt = _optimizer(pb, st)
        opt.update(st["xt"] - st["x"], gt - st["g"])
        st.update(S=opt.s, Y=opt.y, x=st["xt"], J=Jt, g=gt)
        _record(st, alpha, st["trial"] + 1)
        return _new_iteration(pb, st)
    # minimum of the parabola through Jt0, J'(0) = gp and Jt, clamped to [0.1 alpha, 0.5 alpha]
    a_q = -st["gp"] * alpha ** 2 / (2 * (Jt - st["Jt0"] - st["gp"] * alpha))
    st["alpha"] = min(max(a_q, 0.1 * alpha), 0.5 * alpha)
    st["trial"] += 1
    return _propose(pb, st)
