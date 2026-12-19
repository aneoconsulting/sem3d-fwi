"""Choice of stations (optimal experimental design).

The traces of station s change with the model as du_s = G_s dm. With a few directions v_1..v_k of the model
(finite differences of forward simulations, a sketch of the Jacobian: Halko, Martinsson & Tropp 2011), G_s V has
k columns and the information of the station on these directions is (with the inner product of J, misfit.cost)
  F_s = dt (G_s V)^T W_s (G_s V)          (k, k).
A set S of stations is scored by log det(delta I + sum_{s in S} F_s) (D-optimality: the volume of the models the
data of S tell apart; Curtis 1999, Optimal experiment design: cross-borehole tomographic examples, GJI 136; for
waveform inversion, Djikpesse et al. 2012, Bayesian survey design to optimize resolution in waveform inversion,
Geophysics 77(2)), the
log of the posterior precision of a Gaussian prior of precision delta. The score is submodular: the greedy choice,
one station after another, the one that adds the most, is within 1 - 1/e of the best set (Krause, Singh & Guestrin
2008, JMLR 9). Stations that see the model the same way add little after the first of them."""
import numpy as np

from . import misfit


def information(du, dt, w=None):
    """F (nsta, k, k) from du (k, nsrc, nsta, nt, 3): the change of the traces along each of k directions of the model
    (per unit of the direction), summed over the sources; w: misfit weights (nsta, 3) or (nsrc, nsta, 3)."""
    k, nsrc, nsta = du.shape[:3]
    F = np.zeros((nsta, k, k))
    for i in range(nsrc):
        ws = np.ones((nsta, 3)) if w is None else np.asarray(misfit.source_weights(np.asarray(w), i), float)
        g = du[:, i] * np.sqrt(ws)[None, :, None, :]                     # (k, nsta, nt, 3)
        F += dt * np.einsum("asnc,bsnc->sab", g, g, optimize=True)
    return F


def greedy_d_optimal(F, n, delta=None, candidates=None):
    """The n stations chosen one after the other, each the one of candidates (default all) that most increases
    log det(delta I + sum F_s), and that log det after each choice. delta defaults to the mean trace of the F of
    the candidates divided by k: the prior is worth one average station."""
    F = np.asarray(F, float)
    cand = list(range(len(F))) if candidates is None else list(candidates)
    k = F.shape[1]
    if delta is None:
        delta = float(np.mean([np.trace(F[s]) for s in cand])) / k
    M = delta * np.eye(k)
    chosen, logdet = [], []
    for _ in range(n):
        L = np.linalg.cholesky(M)
        best, gain = None, -np.inf
        for s in cand:
            B = np.linalg.solve(L, np.linalg.solve(L, F[s]).T)            # L^-1 F_s L^-T
            g = np.linalg.slogdet(np.eye(k) + B)[1]                        # log det(M + F_s) - log det(M)
            if g > gain:
                best, gain = s, g
        chosen.append(best)
        cand.remove(best)
        M = M + F[best]
        logdet.append(float(np.linalg.slogdet(M)[1]))
    return chosen, logdet
