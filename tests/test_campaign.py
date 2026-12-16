"""The task graph of semfwi.campaign against semfwi.inversion.invert, on a toy problem (no SEM3D):
same iterations (J, step, number of trials) and same model, with and without failed simulations."""
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from semfwi import armonik_io, campaign, inversion, model
from semfwi.runner import SimulationError


class ToyRunner:
    def __init__(self, d):
        self.mesh_dir = os.path.join(d, "mesh")
        os.makedirs(os.path.join(self.mesh_dir, "sem"), exist_ok=True)
        open(os.path.join(self.mesh_dir, "material.input"), "w").close()

    def mesh(self):
        pass

    def prepare(self, d):
        os.makedirs(d, exist_ok=True)


class Toy:
    """J = sum over the sources of 1/2 |A_s x - b_s|^2 + 1/4 sum x^4; a failed simulation above fail;
    non-physical below -0.9 (mu = 1 + x); bounds [-1.5, 1.5]."""

    def __init__(self, workdir, nsrc=3, n=6, fail=None, seed=0):
        rng = np.random.default_rng(seed)
        self.A = rng.standard_normal((nsrc, 4, n))
        self.b = rng.standard_normal((nsrc, 4)) * 3
        self.n, self.size, self.active, self.fail = n, n, ("b",), fail
        self.scaling, self.basis, self.nsim, self.pml = None, None, 0, None
        self.cfg = SimpleNamespace(workdir=workdir, sources=list(range(nsrc)), dt=1.)
        self.runner, self.backend = ToyRunner(workdir), None
        self.dobs = np.zeros((nsrc, 4))

    def bound(self, x):
        y = np.clip(x, -1.5, 1.5)
        return y, int(np.sum(y != x))

    def to_model(self, x):
        one = np.ones_like(x)
        return one, one + x, one

    def write_inputs(self, d, i, grad):
        with open(os.path.join(d, "input.spec"), "w") as f:
            f.write(f"source {i}\n")

    def source(self, x, s):
        if self.fail is not None and np.max(np.abs(x)) > self.fail:
            raise SimulationError("toy simulation diverged")
        r = self.A[s] @ x - self.b[s]
        return dict(u=self.A[s] @ x, J=np.array(0.5 * r @ r + 0.25 * np.sum(x ** 4) / len(self.A)),
                    g=self.A[s].T @ r + x ** 3 / len(self.A))

    def combine(self, x, results, grad=True):
        return float(sum(r["J"] for r in results)), np.stack([r["u"] for r in results]), sum(r["g"] for r in results)

    def evaluate(self, x, tag, grad=True):
        model.check_bounds(*self.to_model(x))
        return self.combine(x, [self.source(x, s) for s in range(len(self.A))])


def toy_eval(ctx):
    p = ctx.payload
    pb = pickle.loads(ctx.get(p["problem"]))
    x = armonik_io.decode_array(ctx.get(p["x"]))
    try:
        r = pb.source(x, p["source"])
    except SimulationError as e:
        r = dict(error=np.array(str(e)))
    ctx.send({ctx.outputs[0]: armonik_io.encode_result(r)})


KINDS = dict(campaign.KINDS, eval=toy_eval)


def run_graph(tmp_path, pbs, x0s, opts, heldout=None):
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g)
    for k, (pb, x0) in enumerate(zip(pbs, x0s)):
        c.add_member(f"m{k}", pb, x0, opts)
    vote = c.add_vote(pbs[0], heldout)
    g.wait([*c.members.values(), vote])
    return c, g, vote


@pytest.mark.parametrize("fail", [None, 0.8])
def test_graph_matches_invert(tmp_path, fail):
    pb = Toy(str(tmp_path / "w"), fail=fail)
    x0 = np.full(pb.n, 0.2)
    opts = dict(niter=8, m=5, step0=0.5)
    x_ref, hist = inversion.invert(str(tmp_path / "inv"), [("toy", opts["niter"])], lambda si, n: pb, x0=x0,
                                   step0=opts["step0"], m=opts["m"], log=lambda s: None)
    c, _, _ = run_graph(tmp_path, [pb], [x0], opts)
    r = c.result("m0")
    assert [h["it"] for h in r["history"]] == [h["it"] for h in hist]
    assert np.allclose([h["J"] for h in r["history"]], [h["J"] for h in hist], rtol=1e-12)
    assert np.allclose([h["alpha"] for h in r["history"]], [h["alpha"] for h in hist], rtol=1e-12)
    assert [h["trials"] for h in r["history"]] == [h["trials"] for h in hist]
    assert np.allclose(r["x"], x_ref, rtol=1e-12, atol=1e-14)
    # exercised: non-physical trials, failed simulations (fail), the steepest-descent retry and the final failure
    assert r["status"] == "failed" and any(h["trials"] > 6 for h in hist)
    assert any("non-physical" in s for s in r["log"])
    assert any("toy simulation diverged" in s for s in r["log"]) == (fail is not None)


def test_vote_ranks_members(tmp_path):
    pb = Toy(str(tmp_path / "w"))
    opts = dict(niter=4, m=5, step0=0.5)
    c, g, vote = run_graph(tmp_path, [pb, pb], [np.zeros(pb.n), np.full(pb.n, 0.5)], opts)
    v = __import__("json").loads(g.get(vote))
    for name in ("m0", "m1"):
        r = c.result(name)
        assert np.isclose(v["scores"][name], 0.5 * np.sum(r["u"] ** 2))  # dobs = 0, dt = 1
    assert v["ranking"] == sorted(v["scores"], key=v["scores"].get)
    # the data and the inputs of the sources are sent once for both members
    p0 = c._base("m0", pb)
    assert p0["dobs"] == c._base("m1", pb)["dobs"]


def test_failed_task_aborts_dependents(tmp_path):
    def broken(ctx):
        raise RuntimeError("worker crash")
    pb = Toy(str(tmp_path / "w"))
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=2, kinds=dict(KINDS, eval=broken))
    c = campaign.Campaign(g)
    out = c.add_member("m0", pb, np.zeros(pb.n), dict(niter=2))
    with pytest.raises(campaign.TaskFailed, match="aborted"):
        g.wait([out])
