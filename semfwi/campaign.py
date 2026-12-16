"""Several inversions (members: start model, stations, sources...) and a vote, as one task graph.

Task kinds (payload["kind"]):
  eval : one source x one model: forward simulation, plus adjoint and kernels if grad (task.run_source).
         The worker writes the model from x itself. Output: the result of run_source (.npz), or
         {"error": message} for a failure caused by the model (failed simulation, non-physical model).
  step : the line search of one member (semfwi.linesearch) after the evaluation of a model: J and the
         gradient from the eval outputs (Problem.combine), then either the next model to evaluate (it
         submits its evals and the next step, which takes over its output) or the end of the member.
         Output: the member's result (pickle: status, x, J, history, xs, u = traces of x).
  vote : after all members: a score per member (misfit of its last traces on the data of the vote,
         weights given, e.g. stations held out of the inversion), lowest first. Output: JSON.

Data, each sent once and shared by every task that reads it: the mesh (per mesh directory), the problem
(pickle of the Problem without its runner, backend and data, per member configuration), the inputs of a
source (input.spec, stations, source files: they do not depend on the model), the data of a source, then per
trial the model x, per iteration the line-search state, per (x, source) the eval output.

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

VERSION = 3
PRIORITY = dict(eval=1, step=2, vote=2)
# model files of a forward directory, written by the eval task: left out of the inputs of a source
MODEL_FILES = ("Lambda.h5", "Mu.h5", "Rho.h5", "material.spec", "material.input")


# ---------------------------------------------------------------- tasks

def mesh_dir(data, scratch):
    """Mesh directory (sem/ and material.input), extracted once per content under scratch/mesh."""
    d = os.path.join(scratch, "mesh", hashlib.sha1(data).hexdigest())
    if not os.path.isdir(d):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = tempfile.mkdtemp(dir=os.path.dirname(d))
        armonik_io.unpack(data, tmp)
        try:
            os.rename(tmp, d)
        except OSError:  # extracted meanwhile by another task
            shutil.rmtree(tmp)
    return d


def eval_task(ctx):
    p = ctx.payload
    pb = pickle.loads(ctx.get(p["problem"]))
    x = armonik_io.decode_array(ctx.get(p["x"]))
    dobs = armonik_io.decode_array(ctx.get(p["dobs"])) if p["grad"] else None
    mesh = mesh_dir(ctx.get(p["mesh"]), ctx.scratch)
    os.makedirs(ctx.scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ctx.scratch) as w:
        cfg = copy.copy(pb.cfg)
        cfg.workdir = w
        cfg.sem3d_bin = os.environ.get("SEM3D_BIN") or cfg.sem3d_bin
        pb.cfg = cfg
        d = os.path.join(w, "fwd")
        armonik_io.unpack(ctx.get(p["inputs"]), d)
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
    pb = pickle.loads(ctx.get(p["problem"]))
    pb.dobs = np.stack([armonik_io.decode_array(ctx.get(i)) for i in p["dobs"]])
    return pb


def step_task(ctx):
    p = ctx.payload
    pb = load_problem(ctx, p)
    st = pickle.loads(ctx.get(p["state"]))
    results = [armonik_io.decode_result(ctx.get(i)) for i in p["evals"]]
    errors = [str(r["error"]) for r in results if "error" in r]
    xe = st["xt"] if st["phase"] == "trial" else st["x"]
    u = None
    if errors:
        outcome = "; ".join(errors)
    else:
        J, u, g = pb.combine(xe, results)
        outcome = (J, g)
    n = len(st["history"])
    st, x = linesearch.advance(pb, st, outcome)
    if len(st["history"]) > n:  # the model evaluated was accepted: its traces are those of the member
        st["u"] = u
    if x is None:
        out = dict(member=p["member"], status=st["phase"], x=st["x"], J=st["J"], history=st["history"],
                   xs=st["xs"], u=st.get("u"), log=st.get("log", []))
        ctx.send({ctx.outputs[0]: pickle.dumps(out)})
        return
    submit_evaluation(ctx, p, st, x, ctx.outputs[0])


def vote_task(ctx):
    p = ctx.payload
    pb = load_problem(ctx, p)
    w = None if p["weights"] is None else np.asarray(p["weights"])
    scores = {}
    for name, rid in zip(p["members"], p["results"]):
        r = pickle.loads(ctx.get(rid))
        scores[name] = float(misfit.cost(r["u"], pb.dobs, pb.cfg.dt, w)) if r["u"] is not None else float("inf")
    ranking = sorted(scores, key=scores.get)
    ctx.send({ctx.outputs[0]: json.dumps(dict(scores=scores, ranking=ranking)).encode()})


KINDS = dict(eval=eval_task, step=step_task, vote=vote_task)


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
    outs = g.reserve([f"{p['member']}-eval-{s}" for s in range(nsrc)])
    evals = [outs[f"{p['member']}-eval-{s}"] for s in range(nsrc)]
    common = dict(version=VERSION, problem=p["problem"])
    tasks = [dict(payload=dict(common, kind="eval", mesh=p["mesh"], inputs=p["inputs"][s], dobs=p["dobs"][s],
                               x=ids["x"], source=s, grad=True),
                  deps=[p["problem"], p["mesh"], p["inputs"][s], p["dobs"][s], ids["x"]], outputs=[evals[s]])
             for s in range(nsrc)]
    step = dict(p, kind="step", state=ids["state"], evals=evals)
    tasks.append(dict(payload=step, deps=[p["problem"], ids["state"], *evals, *p["dobs"]], outputs=[output]))
    g.submit(tasks)


class Campaign:
    """Client side: blobs (each sent once, by content), members and the vote."""

    def __init__(self, graph):
        self.g = graph
        self._blobs = {}
        self.members = {}  # name -> result id

    def blob(self, data):
        h = hashlib.sha1(data).hexdigest()
        if h not in self._blobs:
            self._blobs[h] = self.g.create({h: data})[h]
        return self._blobs[h]

    def _mesh(self, pb):
        pb.runner.mesh()
        d = pb.runner.mesh_dir
        return self.blob(armonik_io.pack(d, ["sem", "material.input"]))

    def _problem(self, pb):
        q = copy.copy(pb)
        q.runner, q.backend, q.dobs = None, None, None
        return self.blob(pickle.dumps(q))

    def _inputs(self, pb, i):
        os.makedirs(pb.cfg.workdir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=pb.cfg.workdir) as d:
            pb.runner.prepare(d)
            pb.write_inputs(d, i, True)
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
        st, x = linesearch.start(x0, opts)
        out = self.g.reserve([f"{name}-result"])[f"{name}-result"]
        submit_evaluation(self.g, p, st, x, out)
        self.members[name] = out
        return out

    def add_vote(self, pb, weights=None):
        """Vote of every member added so far: misfit of their last traces on the data of pb (weights:
        per station and component, e.g. the stations held out of the inversions; None: all)."""
        dobs = [self.blob(armonik_io.encode_array(d)) for d in pb.dobs]
        problem = self._problem(pb)
        out = self.g.reserve(["vote"])["vote"]
        names = list(self.members)
        payload = dict(version=VERSION, kind="vote", problem=problem, dobs=dobs, members=names,
                       results=[self.members[n] for n in names],
                       weights=None if weights is None else np.asarray(weights).tolist())
        self.g.submit([dict(payload=payload, deps=[problem, *dobs, *payload["results"]], outputs=[out])])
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
