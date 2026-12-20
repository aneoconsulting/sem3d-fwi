"""Timestamps of every task of the ArmoniK of the job (ARMONIK_ENDPOINT): python ak_timings.py out.csv writes them,
then prints the statuses, the errors and the medians per kind of task (campaign.sh calls it at the end of the job).
Phases: wait = acquired - submitted, fetch = fetched - acquired (dependencies copied by the agent),
start = started - fetched, run = processed - started (the worker), end = ended - processed (outputs stored)."""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from armonik.client import ArmoniKResults, ArmoniKTasks
from armonik.common.channel import create_channel

out = sys.argv[1]
with create_channel(os.environ.get("ARMONIK_ENDPOINT", "http://localhost:1080")) as ch:
    tasks, results = ArmoniKTasks(ch), ArmoniKResults(ch)
    rows, page = [], 0
    while True:
        total, ts = tasks.list_tasks(page=page, page_size=500, detailed=True)
        for t in ts:
            try:
                kind = json.loads(results.download_result_data(t.payload_id, t.session_id)).get("kind", "?")
            except Exception:
                kind = "?"
            err = (t.output.error if t.output else "") or t.status_message or ""
            rows.append(dict(id=t.id, kind=kind, status=str(t.status), host=t.pod_hostname, error=err[:300],
                             **{k: getattr(t, k) for k in ("submitted_at", "acquired_at", "fetched_at", "started_at",
                                                            "processed_at", "ended_at")}))
        page += 1
        if page * 500 >= total:
            break
phases = dict(wait=("submitted_at", "acquired_at"), fetch=("acquired_at", "fetched_at"), start=("fetched_at", "started_at"),
              run=("started_at", "processed_at"), end=("processed_at", "ended_at"))
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "kind", "status", "host", *phases, "error"])
    for r in rows:
        w.writerow([r["id"], r["kind"], r["status"], r["host"],
                    *[(r[b] - r[a]).total_seconds() if r[a] and r[b] else "" for a, b in phases.values()], r["error"]])
print(f"{len(rows)} tasks -> {out}")
print("status:", dict(Counter((r["kind"], r["status"]) for r in rows)))
for r in rows:
    if r["error"]:
        print("error", r["kind"], r["status"], r["error"][:200])
for kind in sorted({r["kind"] for r in rows}):
    rs = [r for r in rows if r["kind"] == kind]
    med = {p: np.median([(r[b] - r[a]).total_seconds() for r in rs if r[a] and r[b]] or [np.nan]) for p, (a, b) in phases.items()}
    print(f"{kind:9s} n={len(rs):4d} " + " ".join(f"{p}={v:.2f}s" for p, v in med.items()))
