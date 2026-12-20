"""The task graph of semfwi.campaign against semfwi.inversion.invert, on a toy problem (no SEM3D):
same iterations (J, step, number of trials) and same model, with and without failed simulations."""
import json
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
        self.cfg = SimpleNamespace(workdir=workdir, sources=list(range(nsrc)), dt=1., misfit_quantity="displacement")
        self.runner, self.backend = ToyRunner(workdir), None
        self.dobs = np.zeros((nsrc, 4))

    def bound(self, x):
        y = np.clip(x, -1.5, 1.5)
        return y, int(np.sum(y != x))

    def to_model(self, x):
        one = np.ones_like(x)
        return one, one + x, one

    def unknowns(self, x):
        return 1. + x

    def from_unknowns(self, v):
        return v - 1.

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
    pb = campaign.problem_of(ctx, p["problem"])
    x = armonik_io.decode_array(ctx.get(p["x"]))
    try:
        r = pb.source(x, p["source"])
    except SimulationError as e:
        r = dict(error=np.array(str(e)))
    if not p["grad"] and "u" in r:  # the traces of a query as those of a simulation, (nsta, nt, 3)
        r = dict(u=np.repeat(r["u"][:, None, None], 3, axis=2))
    ctx.send({ctx.outputs[0]: armonik_io.encode_result(r)})


KINDS = dict(campaign.KINDS, eval=toy_eval)


def run_graph(tmp_path, pbs, x0s, opts, heldout=None, store=None):
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g, store)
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


def test_store(tmp_path):
    """With a store, the mesh, problem, inputs and data are files named by their content, read by the tasks without
    being dependencies; the inversions and the vote are those without it."""
    pb = Toy(str(tmp_path / "w"))
    opts = dict(niter=3, m=5, step0=0.5)
    x0s = [np.zeros(pb.n), np.full(pb.n, 0.5)]
    ref, gref, vref = run_graph(tmp_path / "a", [pb, pb], x0s, opts)
    store = tmp_path / "store"
    c, g, vote = run_graph(tmp_path / "b", [pb, pb], x0s, opts, store=str(store))
    for name in ("m0", "m1"):
        a, b = ref.result(name), c.result(name)
        assert [h["J"] for h in a["history"]] == [h["J"] for h in b["history"]] and np.array_equal(a["x"], b["x"])
    assert json.loads(g.get(vote)) == json.loads(gref.get(vref))
    base = c._base("m0", pb)
    files = [base["problem"], base["mesh"], *base["inputs"], *base["dobs"]]
    assert all(f.startswith(campaign.STORE) and os.path.isfile(f[len(campaign.STORE):]) for f in files)
    assert len(os.listdir(store)) == len(set(files))
    t = campaign.task_def({}, [*files, "x#1"], ["out#2"])
    assert t["deps"] == ["x#1"]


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


def test_elite_mean():
    v = [4., 1., 3., 2.]
    assert campaign.elite_mean(v, 0.5) == 1.5 and campaign.elite_mean(v, 1.) == 2.5
    assert np.isclose(campaign.elite_mean(v, 0.375), (1. + 0.5 * 2.) / 1.5)
    assert [campaign.elite_size(f, 4) for f in (0.1, 0.25, 0.5, 0.6, 1.)] == [1, 1, 2, 3, 4]


def test_selection_continues_the_elite(tmp_path):
    """The best half goes on from its line-search state: the iterations of an inversion asked for at once; a second
    round and the vote bear on the elite, a member whose line search had failed stays as it is."""
    pb = Toy(str(tmp_path / "w"), fail=3.)
    x0s = [np.full(pb.n, v) for v in (0., 0.5, -0.3, 1.2)]
    opts = dict(niter=2, m=5, step0=0.5)
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g)
    first = [c.add_member(f"m{k}", pb, x0, opts) for k, x0 in enumerate(x0s)]
    s1 = c.add_selection(pb, 2, 0.5)
    elite1 = list(c.members.values())
    s2 = c.add_selection(pb, 20, 0.5)
    vote = c.add_vote(pb)
    g.wait([*first, s1, *elite1, s2, *c.members.values(), vote])
    s1, s2 = json.loads(g.get(s1)), json.loads(g.get(s2))
    assert s1["elite"] == s1["ranking"][:2] and len(s2["scores"]) == 2 and set(s2["scores"]) == set(s1["elite"])
    assert np.isclose(s1["elite_mean"], np.mean([s1["scores"][m] for m in s1["elite"]]))
    for name, rid in zip(s1["elite"], elite1):
        r = pickle.loads(g.get(rid))
        h = campaign.Campaign(g)
        ref = h.add_member(name, pb, x0s[int(name[1])], dict(opts, niter=4))
        g.wait([ref])
        ref = pickle.loads(g.get(ref))
        assert r["member"] == name and r["history"] == ref["history"] and np.array_equal(r["x"], ref["x"])
        assert len(r["history"]) == 5 and np.array_equal(r["u"], ref["u"])
    last = c.result("elite2-0")
    assert last["member"] == s2["elite"][0] and last["status"] == "failed"  # 20 more: converged, no further step
    assert list(json.loads(g.get(vote))["scores"]) == s2["elite"]
    s3 = c.add_selection(pb, 5, 1.)
    g.wait([s3, *c.members.values()])
    again = c.result("elite3-0")
    assert again["history"] == last["history"] and np.array_equal(again["x"], last["x"])


def test_query_by_committee(tmp_path):
    """The disagreement of the members on candidate sources against its value from their last models."""
    pb = Toy(str(tmp_path / "w"), n=8)
    cand = Toy(str(tmp_path / "c"), n=8, seed=5)
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=dict(KINDS))
    c = campaign.Campaign(g)
    for k, v in enumerate((0., 0.5, -0.5)):
        c.add_member(f"m{k}", pb, np.full(pb.n, v), dict(niter=2, step0=0.5))
    q = c.add_query(cand)
    g.wait([q])
    q = json.loads(g.get(q))
    xs = [c.result(m)["x"] for m in c.members]
    ref = []
    for s in range(3):
        u = np.stack([pb.A[s] @ x for x in xs])  # toy_eval: the sources of the problem of the member
        ref.append(np.sum(u.var(axis=0)) / np.sum(u.mean(axis=0) ** 2))
    assert q["members"] == ["m0", "m1", "m2"] and np.allclose(q["disagreement"], ref) and not q["failed"]
    assert q["ranking"] == [int(i) for i in np.argsort(-np.array(ref))]
    assert all(np.isclose(sum(v), 1.) for v in q["stations"])
    u = np.zeros((2, 3, 5, 3))
    u[:, 0] = 1.
    u[:, 1] = np.array([1., 3.])[:, None, None]
    d, share = campaign.disagreement(u)
    assert np.isclose(d, 1. / 5.) and np.allclose(share, (0., 1., 0.))
    assert campaign.disagreement(u, np.array([[1.] * 3, [0.] * 3, [1.] * 3]))[0] == 0.


def test_renewal_from_the_elite(tmp_path):
    """New members around the mean of the elite, with its spread and in its span; they run as any member, next to the
    elite in the next selection; a draw that is not physical (x < -0.9) comes back towards the mean."""
    rng = np.random.default_rng(1)
    v = rng.standard_normal((3, 5)) @ np.diag([1., 2., 0.1, 1., 0.]) + 4.
    new, mean = campaign.draw_models(v, 20000, 0.5, np.random.default_rng(0))
    assert np.allclose(mean, v.mean(axis=0)) and np.allclose(new.mean(axis=0), mean, atol=0.03)
    assert np.allclose(np.cov(new.T), 0.25 * np.cov(v.T), atol=0.05)
    assert np.linalg.matrix_rank(new - mean, tol=1e-9) == 2
    pb = Toy(str(tmp_path / "w"))
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g)
    opts = dict(niter=2, m=5, step0=0.5)
    for k, a in enumerate((0., 0.5, -0.3, 1.2)):
        c.add_member(f"m{k}", pb, np.full(pb.n, a), opts)
    c.add_selection(pb, 1, 0.5)
    names = c.add_renewal(3, opts, spread=30., seed=2)
    assert names == ["new2-0", "new2-1", "new2-2"] and len(c.members) == 5
    second = dict(c.members)
    s = c.add_selection(pb, 1, 0.4)
    q = c.add_query(pb)
    g.wait([*second.values(), s, *c.members.values(), q])
    s = json.loads(g.get(s))
    assert set(names) < set(s["scores"]) and len(s["scores"]) == 5 and len(s["elite"]) == 2
    assert json.loads(g.get(q))["members"] == s["elite"]
    elite = np.stack([pickle.loads(g.get(second[f"elite1-{i}"]))["x"] for i in range(2)])
    for n in names:
        r = pickle.loads(g.get(second[n]))
        x0 = r["xs"][0]
        assert r["member"] == n and len(r["history"]) == 3 and r["history"][-1]["J"] < r["history"][0]["J"]
        assert np.all(x0 > -0.9) and not np.allclose(x0, elite.mean(axis=0))
    assert len({pickle.loads(g.get(second[n]))["history"][0]["J"] for n in names}) == 3


def test_failed_start_ends_the_member(tmp_path):
    """A member whose starting model fails (toy simulation above 1) ends there, status failed, without traces; the
    campaign goes on: the vote and the selection rank it last, the renewal and the query leave it out."""
    pb = Toy(str(tmp_path / "w"), fail=1.)
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g)
    opts = dict(niter=2, m=5, step0=0.5)
    for k, a in enumerate((0., 0.5, 1.2)):
        c.add_member(f"m{k}", pb, np.full(pb.n, a), opts)
    first = dict(c.members)
    vote = c.add_vote(pb)
    names = c.add_renewal(2, opts, spread=1., seed=0)
    renewed = {n: c.members[n] for n in names}
    q = c.add_query(pb)
    s = c.add_selection(pb, 1, 0.5)
    g.wait([*first.values(), *renewed.values(), *c.members.values(), vote, q, s])
    r = pickle.loads(g.get(first["m2"]))
    assert r["status"] == "failed" and r["u"] is None and not r["history"]
    assert any("starting model failed" in m and "toy simulation diverged" in m for m in r["log"])
    v = json.loads(g.get(vote))
    assert v["failed"] == ["m2"] and set(v["scores"]) == {"m0", "m1"} and v["ranking"][-1] == "m2"
    assert json.loads(g.get(q))["members"] == ["m0", "m1", *names]
    ends = np.stack([pickle.loads(g.get(first[n]))["x"] for n in ("m0", "m1")])
    for n in names:  # drawn on the line through the ends of the two members that have traces
        x0 = pickle.loads(g.get(renewed[n]))["xs"][0] - ends.mean(axis=0)
        d = ends[0] - ends[1]
        assert np.allclose(x0, (x0 @ d) / (d @ d) * d)
    s = json.loads(g.get(s))
    assert s["ranking"][-1] == "m2" and "m2" not in s["elite"] and len(s["elite"]) == 3
    assert np.isfinite(s["elite_mean"])


@pytest.mark.parametrize("fail", [None, 0.8])
def test_explored_directions(tmp_path, fail):
    """explore: each iteration keeps the lowest J of the trial and of the models explored with it, its model and its
    traces; the state goes through a selection."""
    pb = Toy(str(tmp_path / "w"), fail=fail)
    g = campaign.LocalGraph(str(tmp_path / "scratch"), workers=3, kinds=KINDS)
    c = campaign.Campaign(g)
    first = c.add_member("m0", pb, np.full(pb.n, 0.2), dict(niter=2, m=5, step0=0.02, explore=3))
    s = c.add_selection(pb, 2, 1.)
    g.wait([first, s, *c.members.values()])
    r = c.result("elite1-0")
    h = r["history"]
    assert len(h) == 5 and h[1]["direction"] == "steepest x10" and h[1]["trials"] == 1
    for a, b, x in zip(h, h[1:], r["xs"][1:]):
        assert b["J"] < a["J"] and len(b["explored"]) <= 3
        if b["trials"] == 1:
            assert all(b["J"] <= e["J"] for e in b["explored"])
        assert np.isclose(pb.evaluate(x, "")[0], b["J"])
        chosen = [e for e in b["explored"] if e["direction"] == b["direction"]]
        assert not chosen or (chosen[0]["J"] == b["J"] and chosen[0]["alpha"] == b["alpha"])
    assert np.allclose(r["u"], pb.evaluate(r["x"], "")[1])
    pb.b *= 0.1  # a minimum away from the non-physical models: every direction is explored
    c = campaign.Campaign(g)
    g.wait([c.add_member("m1", pb, np.zeros(pb.n), dict(niter=3, m=5, step0=0.02, explore=3))])
    names = [[e["direction"] for e in v["explored"]] for v in c.result("m1")["history"][1:]]
    assert names == [["steepest x3", "steepest x10", "steepest x0.3"]] + 2 * [["lbfgs x2", "steepest", "cg"]]


def test_worker_accepts_graph_tasks_with_several_outputs(monkeypatch, tmp_path):
    """select sends one output per member of the elite plus one: the worker must not refuse it."""
    pytest.importorskip("armonik")
    from semfwi import armonik_worker
    ran = []
    monkeypatch.setattr(armonik_worker, "SCRATCH", str(tmp_path))
    monkeypatch.setattr(campaign, "run_task", lambda ctx: ran.append(ctx))
    monkeypatch.setattr("semfwi.armonik_graph.ArmoniKContext", lambda handler, scratch: handler)
    graph = SimpleNamespace(payload=json.dumps({"kind": "select"}).encode(), expected_results=["a", "b", "c"], task_id="t")
    assert armonik_worker.process(graph).success and ran == [graph]
    source = SimpleNamespace(payload=b"{}", expected_results=["a", "b", "c"], task_id="t")
    out = armonik_worker.process(source)
    assert not out.success and "one output expected" in out.error
