"""Synthetic case of run_synth.py as a task graph (semfwi.campaign): several inversions (members) from
different starting models, on the same stations, then a vote on stations held out of the inversions.

    python run_campaign.py [--graph local|armonik] [--members 2] [--niter 1] [--nsources 2] [--heldout 5]
                           [--elite FRACTION --more 1 [--renew 2]] [--query]

Member k starts from the homogeneous model with Vp and Vs changed by (k - (members - 1) / 2) * --spread
(relative): the true model only builds the test case, as in run_synth. The last --heldout stations (of 25) get a zero
weight in the inversions; the vote scores each member by the misfit of its last traces on them.
--elite: after --niter iterations, the best fraction of the members (misfit of the inversions) go on for --more
others, the vote bears on them. --renew: as many new members, drawn around the elite (Campaign.add_renewal), run for
--niter + --more iterations and join the vote. --query: query by committee, on which of the sources left out of --nsources the
members disagree most. --store DIR: the data that do not change as files of a directory every worker reads. With --graph armonik: ARMONIK_ENDPOINT, ARMONIK_PARTITION, and the semfwi worker image.
"""
import argparse
import dataclasses
import json
import os
import pickle

import numpy as np
from run_synth import make_config, true_model

from semfwi import campaign, problem
from semfwi.config import RUNS_DIR
from semfwi.runner import Runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", choices=("local", "armonik"), default="local")
    ap.add_argument("--workdir", default=os.path.join(RUNS_DIR, "campaign_synth"))
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--niter", type=int, default=1)
    ap.add_argument("--nsources", type=int, default=2)
    ap.add_argument("--heldout", type=int, default=5)
    ap.add_argument("--spread", type=float, default=0.03)
    ap.add_argument("--step0", type=float, default=0.05)
    ap.add_argument("--elite", type=float, default=None, metavar="FRACTION")
    ap.add_argument("--more", type=int, default=1)
    ap.add_argument("--explore", type=int, default=0, metavar="N",
                    help="campaign: N other steps or directions tried with each iteration (semfwi.linesearch)")
    ap.add_argument("--renew", type=int, default=0)
    ap.add_argument("--query", action="store_true")
    ap.add_argument("--store", metavar="DIR", help="mesh, problem, inputs and data as files of DIR, read by every worker "
                    "(a shared file system), instead of data of the graph (semfwi.campaign)")
    args = ap.parse_args()

    cfg = make_config(args.workdir)
    others = cfg.sources[args.nsources:]
    cfg = dataclasses.replace(cfg, sources=cfg.sources[:args.nsources])
    nsta = len(cfg.stations)
    w = np.ones((nsta, 3))
    w[nsta - args.heldout:] = 0.
    os.makedirs(cfg.workdir, exist_ok=True)
    runner = Runner(cfg)
    lam_t, mu_t, rho_t = true_model(cfg)
    dobs = problem.observed(cfg, runner, os.path.join(cfg.workdir, "obs"), lam_t, mu_t, rho_t)
    one = np.ones(cfg.grid.shape)
    refs = (cfg.lam0 * one, cfg.mu0 * one, cfg.rho0 * one)
    pb = problem.Problem(dataclasses.replace(cfg, weights=w.tolist()), Runner(cfg), dobs, *refs, param="vel")

    if args.graph == "armonik":
        from semfwi.armonik_graph import ArmoniKGraph
        g = ArmoniKGraph()
    else:
        g = campaign.LocalGraph(os.path.join(cfg.workdir, "scratch"), workers=cfg.workers)
    try:
        c = campaign.Campaign(g, args.store)
        for k in range(args.members):
            x0 = np.full(pb.size, (k - (args.members - 1) / 2) * args.spread)
            c.add_member(f"m{k}", pb, x0, dict(niter=args.niter, step0=args.step0, explore=args.explore))
        ids = dict(c.members)
        out = {}
        if args.elite is not None:
            out["selection"] = c.add_selection(pb, args.more, args.elite, w)
            if args.renew:
                c.add_renewal(args.renew, dict(niter=args.niter + args.more, step0=args.step0, explore=args.explore))
            ids.update(c.members)
        out["vote"] = c.add_vote(pb, 1. - w)
        if args.query:
            cand = problem.Problem(dataclasses.replace(cfg, sources=others), Runner(cfg), None, *refs, param="vel")
            out["query"] = c.add_query(cand)
        g.wait([*ids.values(), *out.values()])
        for name, rid in ids.items():
            r = pickle.loads(g.get(rid))
            name += "" if name == r["member"] else f" ({r['member']})"
            err = problem.model_errors(pb, r["x"], lam_t, mu_t)
            print(name, r["status"], " ".join(f"it{h['it']} J={h['J']:.4e} a={h['alpha']:.3g} t={h['trials']}"
                                              for h in r["history"]), {k: round(v, 3) for k, v in err.items()})
            for line in r["log"]:
                print("   ", line)
        for k, rid in out.items():
            print(k, json.loads(g.get(rid)))
    finally:
        g.close()


if __name__ == "__main__":
    main()
