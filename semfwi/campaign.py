"""Several inversions (members: start model, stations, sources...) and a vote, as one task graph.

Task kinds (payload["kind"]):
  eval : one source x one model: forward simulation, plus adjoint and kernels if grad (task.run_source).
         The worker writes the model from x itself. Output: the result of run_source (.npz), or
         {"error": message} for a failure caused by the model (failed simulation, non-physical model).
  step : the line search of one member (semfwi.linesearch) after the evaluation of a model (and, with its option
         explore, those of models along other directions, at the same time): J and the
         gradient from the eval outputs (Problem.combine), then either the next model to evaluate (it
         submits its evals and the next step, which takes over its output) or the end of the member.
         Output: the member's result (pickle: status, x, J, history, xs, u = traces of x).
  vote : after all members: a score per member (misfit of its last traces on the data of the vote,
         weights given, e.g. stations held out of the inversion), lowest first. Output: JSON.
  select : a round of selection (F. Gatti: on the members that fit best): the same scores, the best
         ceil(fraction n) members (the elite) go on for more iterations from their line-search state, the
         others stop. Outputs: JSON (scores, ranking, elite, elite_mean = mean score of the best fraction), then
         the result of each elite member, best first (given to its next step).
  renew : new members, started from models drawn around the mean of given members (the elite) with their
         spread, as the next generation of the cross-entropy method. Outputs: the result of each. A member whose
         starting model fails ends there (status failed, no traces): the votes and selections rank it last, the
         renewals and queries leave it out.
  query : query by committee, after the members: forward simulations of the candidate sources on the last
         model of each member, then the disagree task (takes over the output).
  disagree : the spread of the members' traces for each candidate source. Output: JSON (disagreement and
         ranking, the source on which the members disagree most first, and the spread per station).

Data, each sent once and shared by every task that reads it: the mesh (per mesh directory), the problem
(pickle of the Problem without its runner, backend and data, per member configuration), the inputs of a
source (input.spec, stations, source files: they do not depend on the model), the data of a source, then per
trial the model x, per iteration the line-search state, per (x, source) the eval output.

With a store (Campaign(graph, store=directory), a directory every worker reads, e.g. on Lustre), these
immutable data are files there, named by the hash of their content, instead of results of the graph: the payloads
hold "store:<path>", the tasks do not depend on them and read them directly, so that ArmoniK does not copy them for
every task. A worker process keeps the problems and data it has decoded, by id, for the tasks that follow.

The graph runs on a Graph: LocalGraph here (a thread pool), armonik_graph.ArmoniKGraph on ArmoniK. A task
sees a context with: payload (dict), outputs (its expected output ids), scratch (a directory), get(id),
create({name: bytes}) -> {name: id}, reserve([names]) -> {name: id} (outputs of subtasks), submit([task]),
send({id: bytes}); a task is dict(payload=dict, deps=[ids], outputs=[ids]). The client uses the same
create/reserve/submit, plus wait(ids) and get(id).
"""
import copy
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

from . import armonik_io, linesearch, misfit, model, task
from .runner import Runner, SimulationError

VERSION = 4
PRIORITY = dict(eval=1, step=2, vote=2, select=2, query=2, renew=2, disagree=2)
# model files of a forward directory, written by the eval task: left out of the inputs of a source
MODEL_FILES = ("Lambda.h5", "Mu.h5", "Rho.h5", "material.spec", "material.input")


# what the payloads of one member have in common (Campaign._base), kept in its result for the tasks that go on from it
BASE = ("version", "member", "problem", "mesh", "inputs", "dobs")


# ---------------------------------------------------------------- data

STORE = "store:"


def task_def(payload, deps, outputs):
    """A task; the data of the store are not dependencies (the task reads them itself)."""
    return dict(payload=payload, deps=list(dict.fromkeys(d for d in deps if not d.startswith(STORE))), outputs=outputs)


def fetch(ctx, rid):
    """Content of rid: a dependency of the task, or a file of the store."""
    if rid.startswith(STORE):
        with open(rid[len(STORE):], "rb") as f:
            return f.read()
    return ctx.get(rid)


_decoded = {}  # (kind, id) -> object: problems and data, immutable, decoded once per worker process


def cached(ctx, rid, decode):
    key = (decode.__name__, rid)
    if key not in _decoded:
        _decoded[key] = decode(fetch(ctx, rid))
    return _decoded[key]


def problem_of(ctx, rid):
    """The problem of rid (a copy: the tasks set its cfg, its dobs)."""
    return copy.copy(cached(ctx, rid, pickle.loads))


def array_of(ctx, rid):
    return cached(ctx, rid, armonik_io.decode_array)


# ---------------------------------------------------------------- tasks

def mesh_dir(ctx, rid, scratch):
    """Mesh directory (sem/ and material.input) of rid, extracted once per id under scratch/mesh (an id has one
    content: the data are immutable; the content is read only to extract it)."""
    d = os.path.join(scratch, "mesh", hashlib.sha1(rid.encode()).hexdigest())
    if not os.path.isdir(d):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = tempfile.mkdtemp(dir=os.path.dirname(d))
        armonik_io.unpack(fetch(ctx, rid), tmp)
        try:
            os.rename(tmp, d)
        except OSError:  # extracted meanwhile by another task
            shutil.rmtree(tmp)
    return d


def eval_task(ctx):
    p = ctx.payload
    pb = problem_of(ctx, p["problem"])
    x = armonik_io.decode_array(ctx.get(p["x"]))
    dobs = array_of(ctx, p["dobs"]) if p["grad"] else None
    mesh = mesh_dir(ctx, p["mesh"], ctx.scratch)
    os.makedirs(ctx.scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ctx.scratch) as w:
        cfg = copy.copy(pb.cfg)
        cfg.workdir = w
        cfg.sem3d_bin = os.environ.get("SEM3D_BIN") or cfg.sem3d_bin
        pb.cfg = cfg
        d = os.path.join(w, "fwd")
        armonik_io.unpack(fetch(ctx, p["inputs"]), d)
        os.symlink(os.path.join(mesh, "sem"), os.path.join(d, "sem"))
        shutil.copy(os.path.join(mesh, "material.input"), d)
        try:
            lam, mu, rho = pb.to_model(x)
            model.check_bounds(lam, mu, rho)
            pb._write_model(d, lam, mu, rho)
            r = task.run_source(cfg, Runner(cfg), d, os.path.join(w, "adj"), dobs, p["grad"], p["source"])
        except (SimulationError, model.UnphysicalModel) as e:
            r = dict(error=np.array(f"{type(e).__name__}: {e}"))
    ctx.send({ctx.outputs[0]: armonik_io.encode_result(r)})


def load_problem(ctx, p):
    pb = problem_of(ctx, p["problem"])
    pb.dobs = np.stack([array_of(ctx, i) for i in p["dobs"]])
    return pb


def step_task(ctx):
    p = ctx.payload
    pb = load_problem(ctx, p)
    st = pickle.loads(ctx.get(p["state"]))
    xe = [st["xt"] if st["phase"] == "trial" else st["x"], *(c["x"] for c in st.get("extra") or [])]
    outcomes, us = [], []
    for x, ids in zip(xe, [p["evals"], *p.get("extra", [])]):
        results = [armonik_io.decode_result(ctx.get(i)) for i in ids]
        errors = [str(r["error"]) for r in results if "error" in r]
        J, u, g = (None, None, None) if errors else pb.combine(x, results)
        outcomes.append("; ".join(errors) if errors else (J, g))
        us.append(u)
    n = len(st["history"])
    st, x = linesearch.advance(pb, st, outcomes[0], outcomes[1:])
    if len(st["history"]) > n:  # the model evaluated was accepted: its traces are those of the member
        st["u"] = us[0 if st["pick"] is None else st["pick"] + 1]
    if x is None:
        out = dict(member=p["member"], status=st["phase"], x=st["x"], J=st["J"], history=st["history"],
                   xs=st["xs"], u=st.get("u"), log=st.get("log", []), state=st, base={k: p[k] for k in BASE})
        ctx.send({ctx.outputs[0]: pickle.dumps(out)})
        return
    submit_evaluation(ctx, p, st, x, ctx.outputs[0])


def evaluated(results):
    """The results of the members that have traces: not those whose starting model failed."""
    return [r for r in results if r["u"] is not None]


def member_scores(ctx, p):
    """Results and scores of the members, by member name: misfit of their last traces on the data of the payload;
    the ranking, lowest first, then the members whose starting model failed (no traces, no score)."""
    pb = load_problem(ctx, p)
    w = None if p["weights"] is None else np.asarray(p["weights"])
    results = {r["member"]: r for r in (pickle.loads(ctx.get(rid)) for rid in p["results"])}
    scores = {r["member"]: float(misfit.cost(r["u"], pb.dobs, pb.cfg.dt, w, pb.cfg.misfit_quantity))
              for r in evaluated(results.values())}
    failed = [n for n in results if n not in scores]
    return results, scores, sorted(scores, key=scores.get) + failed, failed


def vote_task(ctx):
    _, scores, ranking, failed = member_scores(ctx, ctx.payload)
    ctx.send({ctx.outputs[0]: json.dumps(dict(scores=scores, ranking=ranking, failed=failed)).encode()})


def elite_size(fraction, n):
    assert 0. < fraction <= 1., fraction
    return int(np.ceil(fraction * n - 1e-9))


def elite_mean(scores, fraction):
    """Mean of the lowest fraction of the scores (the elite of the cross-entropy method, Rubinstein 1999); the last
    score counts for the part of it inside the fraction. It is -CVaR_{1-fraction}(-scores): the CVaR of
    Rockafellar & Uryasev 2000 is the mean of the worst losses, here the best scores."""
    v = np.sort(np.asarray(scores, float))
    m = np.clip(fraction * len(v) - np.arange(len(v)), 0., 1.)
    k = m > 0  # an infinite score outside the fraction (a failed member) does not count
    return float(m[k] @ v[k] / m.sum())


def select_task(ctx):
    p = ctx.payload
    results, scores, ranking, failed = member_scores(ctx, p)
    elite = ranking[:len(ctx.outputs) - 1]
    # a member whose starting model failed counts as the worst score
    summary = dict(scores=scores, ranking=ranking, elite=elite, failed=failed,
                   elite_mean=elite_mean([*scores.values(), *[np.inf] * len(failed)], p["fraction"]))
    ctx.send({ctx.outputs[0]: json.dumps(summary).encode()})
    for name, out in zip(elite, ctx.outputs[1:]):
        base = results[name]["base"]
        st, x = linesearch.resume(problem_of(ctx, base["problem"]), results[name]["state"], p["niter"])
        if x is None:  # its line search had failed: nothing to continue
            ctx.send({out: pickle.dumps(results[name])})
        else:
            submit_evaluation(ctx, base, st, x, out)


def draw_models(v, n, spread, rng):
    """n vectors around the mean of the rows of v (k, size), with spread times their standard deviation and their
    correlations: mean + spread sum_i xi_i (v_i - mean) / sqrt(k - 1), xi standard normal; in the span of v, so as
    smooth as they are. Return them and the mean."""
    mean = v.mean(axis=0)
    xi = rng.standard_normal((n, len(v)))
    return mean + spread * xi @ (v - mean) / np.sqrt(max(len(v) - 1, 1)), mean


def renew_task(ctx):
    p = ctx.payload
    results = evaluated(pickle.loads(ctx.get(rid)) for rid in p["results"])
    assert results, "no member to draw from: the starting model of every one failed"
    pbs = [problem_of(ctx, r["base"]["problem"]) for r in results]
    v = [pb.unknowns(r["x"]) for pb, r in zip(pbs, results)]
    assert len({len(a) for a in v}) == 1, "members with different unknowns cannot be averaged"
    new, mean = draw_models(np.stack(v), len(ctx.outputs), p["spread"], np.random.default_rng(p["seed"]))
    for j, (name, out) in enumerate(zip(p["names"], ctx.outputs)):
        pb, base = pbs[j % len(pbs)], results[j % len(pbs)]["base"]  # the settings of each parent in turn
        dev = new[j] - mean
        for _ in range(20):  # a draw that is not physical comes back towards the mean
            x, _ = pb.bound(pb.from_unknowns(mean + dev))
            if linesearch.physical(pb, x) is None:
                break
            dev = dev / 2
        st, x = linesearch.start(x, p["opts"])
        submit_evaluation(ctx, dict(base, member=name), st, x, out)


def query_task(ctx):
    p = ctx.payload
    evals, tasks = [], []
    nsrc = len(p["inputs"])
    results = evaluated(pickle.loads(ctx.get(rid)) for rid in p["results"])
    for r in results:
        name, base = r["member"], r["base"]
        x = ctx.create({"x": armonik_io.encode_array(r["x"])})["x"]
        names = [f"{name}-query-{s}" for s in range(nsrc)]
        outs = ctx.reserve(names)
        for s in range(nsrc):
            tasks.append(task_def(dict(version=VERSION, kind="eval", problem=base["problem"], mesh=base["mesh"],
                                       inputs=p["inputs"][s], x=x, source=s, grad=False),
                                  [base["problem"], base["mesh"], p["inputs"][s], x], [outs[names[s]]]))
        evals.append([outs[k] for k in names])
    tasks.append(task_def(dict(version=VERSION, kind="disagree", members=[r["member"] for r in results], evals=evals,
                               weights=p["weights"]),
                          [e for row in evals for e in row], ctx.outputs))
    ctx.submit(tasks)


def disagreement(u, w=None):
    """u (nmember, nsta, nt, 3), the traces of one source: the variance between the members over the energy of their
    mean, sum_m |u_m - mean|^2 / (n |mean|^2), and the share of each station in it (w: weights (nsta, 3))."""
    w = 1. if w is None else np.asarray(w, float)[:, None, :]
    mean = u.mean(axis=0)
    var = np.sum(w * np.mean((u - mean) ** 2, axis=0), axis=(1, 2))
    return float(var.sum() / np.sum(w * mean ** 2)), var / max(var.sum(), np.finfo(float).tiny)


def disagree_task(ctx):
    p = ctx.payload
    scores, stations, failed = [], [], []
    for s in range(len(p["evals"][0])):
        rs = [armonik_io.decode_result(ctx.get(row[s])) for row in p["evals"]]
        failed += [dict(member=m, source=s, error=str(r["error"])) for m, r in zip(p["members"], rs) if "error" in r]
        u = [r["u"] for r in rs if "error" not in r]
        d, share = disagreement(np.stack(u), p["weights"]) if len(u) > 1 else (None, None)
        scores.append(d)
        stations.append(None if share is None else share.tolist())
    ranking = sorted((s for s, d in enumerate(scores) if d is not None), key=lambda s: -scores[s])
    ctx.send({ctx.outputs[0]: json.dumps(dict(members=p["members"], disagreement=scores, ranking=ranking,
                                              stations=stations, failed=failed)).encode()})


KINDS = dict(eval=eval_task, step=step_task, vote=vote_task, select=select_task, query=query_task,
             renew=renew_task, disagree=disagree_task)


def run_task(ctx, kinds=None):
    p = ctx.payload
    if p.get("version") != VERSION:
        raise armonik_io.InvalidPayload(f"unsupported version {p.get('version')} (expected {VERSION})")
    (kinds or KINDS)[p["kind"]](ctx)


# ---------------------------------------------------------------- submission

def submit_evaluation(g, p, st, x, output):
    """Evals of every source of model x, and the step that follows them (output: the member's result)."""
    ids = g.create({"x": armonik_io.encode_array(x), "state": pickle.dumps(st)})
    nsrc = len(p["inputs"])
    xids = [ids["x"], *(g.create({"x": armonik_io.encode_array(c["x"])})["x"] for c in st.get("extra") or [])]
    tasks, evals = [], []
    for k, xid in enumerate(xids):  # the trial, then the models explored with it
        names = [f"{p['member']}-eval-{k}-{s}" for s in range(nsrc)]
        outs = g.reserve(names)
        evals.append([outs[n] for n in names])
        tasks += [task_def(dict(version=VERSION, problem=p["problem"], kind="eval", mesh=p["mesh"], inputs=p["inputs"][s],
                                dobs=p["dobs"][s], x=xid, source=s, grad=True),
                           [p["problem"], p["mesh"], p["inputs"][s], p["dobs"][s], xid], [evals[k][s]])
                  for s in range(nsrc)]
    step = dict(p, kind="step", state=ids["state"], evals=evals[0], extra=evals[1:])
    tasks.append(task_def(step, [p["problem"], ids["state"], *(i for e in evals for i in e), *p["dobs"]], [output]))
    g.submit(tasks)


class Campaign:
    """Client side: blobs (each sent once, by content), members and the vote."""

    def __init__(self, graph, store=None):
        """store: a directory every task can read (see the module), or None: the data go through the graph."""
        self.g, self.store = graph, store
        self._blobs = {}
        self.members = {}  # name -> result id; after a selection: the elite, best first, as "elite<round>-<rank>"
        self.rounds = 0    # selections and renewals
        self.problems = []  # ids of the problems of the members

    def blob(self, data):
        h = hashlib.sha1(data).hexdigest()
        if h not in self._blobs:
            if self.store is None:
                self._blobs[h] = self.g.create({h: data})[h]
            else:
                fn = os.path.join(os.path.abspath(self.store), h)
                if not os.path.exists(fn):
                    os.makedirs(self.store, exist_ok=True)
                    tmp = f"{fn}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.replace(tmp, fn)
                self._blobs[h] = STORE + fn
        return self._blobs[h]

    def _mesh(self, pb):
        pb.runner.mesh()
        d = pb.runner.mesh_dir
        return self.blob(armonik_io.pack(d, ["sem", "material.input"]))

    def _problem(self, pb):
        q = copy.copy(pb)
        q.runner, q.backend, q.dobs = None, None, None
        return self.blob(pickle.dumps(q))

    def _inputs(self, pb, i, grad=True):
        os.makedirs(pb.cfg.workdir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=pb.cfg.workdir) as d:
            pb.runner.prepare(d)
            pb.write_inputs(d, i, grad)
            files = [f for f in Runner.input_files(d) if f not in MODEL_FILES]
            return self.blob(armonik_io.pack(d, files))

    def _base(self, name, pb):
        nsrc = len(pb.cfg.sources)
        return dict(version=VERSION, member=name, problem=self._problem(pb), mesh=self._mesh(pb),
                    inputs=[self._inputs(pb, i) for i in range(nsrc)],
                    dobs=[self.blob(armonik_io.encode_array(pb.dobs[i])) for i in range(nsrc)])

    def add_member(self, name, pb, x0, opts=None):
        """An inversion of pb from x0 (linesearch options opts); its result is self.members[name]."""
        p = self._base(name, pb)
        if p["problem"] not in self.problems:
            self.problems.append(p["problem"])
        st, x = linesearch.start(x0, opts)
        out = self.g.reserve([f"{name}-result"])[f"{name}-result"]
        submit_evaluation(self.g, p, st, x, out)
        self.members[name] = out
        return out

    def _scored(self, kind, pb, weights, **more):
        """Payload and dependencies of a task that scores every member on the data of pb."""
        dobs = [self.blob(armonik_io.encode_array(d)) for d in pb.dobs]
        payload = dict(version=VERSION, kind=kind, problem=self._problem(pb), dobs=dobs,
                       results=list(self.members.values()),
                       weights=None if weights is None else np.asarray(weights).tolist(), **more)
        return payload, [payload["problem"], *dobs, *payload["results"]]

    def add_vote(self, pb, weights=None):
        """Vote of every member added so far: misfit of their last traces on the data of pb (weights:
        per station and component, e.g. the stations held out of the inversions; None: all)."""
        payload, deps = self._scored("vote", pb, weights)
        out = self.g.reserve(["vote"])["vote"]
        self.g.submit([task_def(payload, deps, [out])])
        return out

    def add_selection(self, pb, niter, fraction=0.5, weights=None):
        """The best fraction of the members (their misfit on the data of pb, as add_vote) go on for niter more
        iterations, the others stop. Return the id of the summary. self.members becomes the elite, so that the votes,
        queries and selections added next bear on it; which member each one is, is in the summary and in its
        result ("member"). Use the weights of the inversions: stations held out for a vote would no longer be
        independent of the choice."""
        self.rounds += 1
        names = [f"elite{self.rounds}-{i}" for i in range(elite_size(fraction, len(self.members)))]
        payload, deps = self._scored("select", pb, weights, fraction=fraction, niter=niter)
        outs = self.g.reserve(["selection", *names])
        self.g.submit([task_def(payload, [*deps, *self.problems], [outs["selection"], *(outs[n] for n in names)])])
        self.members = {n: outs[n] for n in names}
        return outs["selection"]

    def add_renewal(self, n, opts=None, spread=1., seed=0):
        """n new inversions (linesearch options opts) started from models drawn around the mean of the members as they
        end, with spread times their standard deviation (renew_task): after add_selection, the next generation from
        the elite. They join self.members as "new<round>-<k>", so that the next selection compares them with the elite.
        The unknowns of the members must be the same (Problem.unknowns), their start models and PMLs may differ."""
        assert len(self.members) > 1, "no spread to draw from with a single member"
        self.rounds += 1
        names = [f"new{self.rounds}-{k}" for k in range(n)]
        results = list(self.members.values())
        outs = self.g.reserve(names)
        payload = dict(version=VERSION, kind="renew", results=results, names=names, opts=opts or {}, spread=spread, seed=seed)
        self.g.submit([task_def(payload, [*results, *self.problems], [outs[k] for k in names])])
        self.members.update(outs)
        return names

    def add_query(self, candidates, weights=None):
        """Query by committee: candidates, a problem on the mesh and stations of the members whose sources are the
        candidate ones (no data needed); which source would the members, as they end, disagree most about."""
        assert len(self.members) > 1, "a committee needs at least two members"
        inputs = [self._inputs(candidates, i, False) for i in range(len(candidates.cfg.sources))]
        results = list(self.members.values())
        payload = dict(version=VERSION, kind="query", results=results,
                       inputs=inputs, weights=None if weights is None else np.asarray(weights).tolist())
        out = self.g.reserve(["query"])["query"]
        self.g.submit([task_def(payload, results, [out])])
        return out

    def result(self, name):
        return pickle.loads(self.g.get(self.members[name]))


# ---------------------------------------------------------------- local execution

class TaskFailed(RuntimeError):
    pass


class LocalGraph:
    """Runs the graph on this machine: workers tasks at a time, highest priority first. A task that raises
    aborts its outputs and the tasks that depend on them, as ArmoniK does."""

    def __init__(self, scratch, workers=2, kinds=None):
        self.scratch, self.workers, self.kinds = scratch, workers, kinds
        self.data = {}      # id -> bytes
        self.aborted = {}   # id -> message
        self.pending = []   # tasks
        self._n = 0
        self._lock = threading.Lock()

    def _id(self, name):
        with self._lock:
            self._n += 1
            return f"{name}#{self._n}"

    # API shared by the client and the tasks
    def create(self, data):
        ids = {}
        for name, b in data.items():
            ids[name] = self._id(name)
            self.data[ids[name]] = bytes(b)
        return ids

    def reserve(self, names):
        return {n: self._id(n) for n in names}

    def submit(self, tasks):
        with self._lock:
            for t in tasks:
                self.pending.append(dict(t, seq=self._n))
                self._n += 1

    def get(self, rid):
        if rid in self.aborted:
            raise TaskFailed(f"{rid}: {self.aborted[rid]}")
        return self.data[rid]

    def _ctx(self, t):
        g = self

        class Ctx:
            payload, outputs, scratch = t["payload"], t["outputs"], g.scratch
            create, reserve, submit = g.create, g.reserve, g.submit

            def get(self, rid):
                assert rid in t["deps"], f"{rid} is not a dependency of the task"
                return g.data[rid]

            def send(self, data):
                for rid, b in data.items():
                    assert rid in t["outputs"], rid
                    g.data[rid] = bytes(b)
        return Ctx()

    def _run(self, t):
        run_task(self._ctx(t), self.kinds)

    def wait(self, ids):
        """Run the tasks until every id has data or is aborted; TaskFailed if one is aborted."""
        running = {}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            while True:
                with self._lock:
                    for t in list(self.pending):
                        bad = [d for d in t["deps"] if d in self.aborted]
                        if bad:
                            self.pending.remove(t)
                            for o in t["outputs"]:
                                self.aborted[o] = f"dependency {bad[0]} aborted"
                    ready = [t for t in self.pending if all(d in self.data for d in t["deps"])]
                    ready.sort(key=lambda t: (-PRIORITY.get(t["payload"].get("kind"), 0), t["seq"]))
                    for t in ready[:max(0, self.workers - len(running))]:
                        self.pending.remove(t)
                        running[ex.submit(self._run, t)] = t
                if all(i in self.data or i in self.aborted for i in ids) and not running:
                    break
                if not running:
                    missing = [i for i in ids if i not in self.data and i not in self.aborted]
                    raise TaskFailed(f"no task can run, outputs never produced: {missing}")
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in done:
                    t = running.pop(f)
                    if f.exception() is not None:
                        e = f.exception()
                        for o in t["outputs"]:
                            if o not in self.data:
                                self.aborted[o] = f"{type(e).__name__}: {e}"
        bad = [i for i in ids if i in self.aborted]
        if bad:
            raise TaskFailed("; ".join(f"{i}: {self.aborted[i]}" for i in bad))

    def close(self):
        pass
