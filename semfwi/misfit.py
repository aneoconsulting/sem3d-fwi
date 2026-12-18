"""L2 cost function and adjoint sources.

Conventions (plan-inversion-sem3d.md, section 1.3):
  - trace k <-> field at time (k+1) dt;
  - J = 1/2 sum_r sum_k |u_k - d_k|^2 dt (rectangle rule);
  - optional weights w (nsta, 3), one per station and component (0 removes a trace):
    J = 1/2 sum_r sum_k sum_c w_rc (u_k - d_k)_c^2 dt, and the residual is w (u - d);
    or (nsrc, nsta, 3), one set per source (source_weights gives that of a source);
  - quantity "velocity": J and the residual on the time derivative of u - d, (r_k - r_{k-1}) / dt with r_{-1} = 0
    (the traces start at rest); the residual is then D^T w D (u - d), D that difference, so that
    dJ = dt sum residual . du still holds. J in displacement grows with the simulated time when a model leaves the
    wrong permanent offset after the waves; J in velocity does not see that offset;
  - adjoint history at times tau_k = (k + 1/2) dt, value res[N-1-k]: SEM3D evaluates the
    sources at t + dt/2 and therefore lands exactly on the file's samples.
"""
import numpy as np


QUANTITIES = ("displacement", "velocity")


def _diff(r, dt):
    """(r_k - r_{k-1}) / dt along the time axis (-2), r_{-1} = 0."""
    return np.diff(r, axis=-2, prepend=np.zeros_like(r[..., :1, :])) / dt


def _diff_t(y, dt):
    """Transpose of _diff: (y_k - y_{k+1}) / dt, y_nt = 0."""
    return -np.diff(y, axis=-2, append=np.zeros_like(y[..., :1, :])) / dt


def cost(u, dobs, dt, w=None, quantity="displacement"):
    assert quantity in QUANTITIES, quantity
    w = 1. if w is None else np.asarray(w)[..., None, :]
    r = u - dobs
    if quantity == "velocity":
        r = _diff(r, dt)
    return 0.5 * np.sum(w * r ** 2) * dt


def source_weights(w, i):
    """Weights (nsta, 3) of source i, or None: w itself if shared by the sources, else w[i]."""
    if w is None:
        return None
    w = np.asarray(w)
    return w[i] if w.ndim == 3 else w


def residual(u, dobs, w=None, quantity="displacement", dt=None):
    """Adjoint residual of one source (nsta, nt, 3): dJ = dt sum residual . du (dt: needed for "velocity")."""
    assert quantity in QUANTITIES, quantity
    r = u - dobs
    if quantity == "velocity":
        r = _diff(r, dt)
    if w is not None:
        r = np.asarray(w)[:, None, :] * r
    return _diff_t(r, dt) if quantity == "velocity" else r


def adjoint_history(res, dt):
    """res: (nsta, nt, 3). Returns tau (nt) and the time-reversed history (nsta, nt, 3)."""
    nt = res.shape[1]
    tau = dt * (np.arange(nt) + 0.5)
    return tau, res[:, ::-1, :].copy()
