"""The task graph of semfwi.campaign on ArmoniK.

ArmoniKGraph: client side (create, reserve, submit, wait, get, close), one session.
ArmoniKContext: what a task of the graph sees in the worker (armonik_worker), its subtasks submitted to the
same session: a step task gives its own output to the next step (ArmoniK subtasking, output delegation).

Scheduling: eval tasks go to `partition`, step and vote tasks to `light_partition` (default: the same
one, simpler to deploy; a separate small partition keeps them from holding a SEM3D pod), with a higher
priority so that the inversions do not wait behind the evaluations of the others. The partitions travel in
the payloads (key "sched").
"""
import datetime
import json
import os
import time

from armonik.client import ArmoniKResults, ArmoniKSessions, ArmoniKTasks
from armonik.common import ResultStatus, TaskDefinition, TaskOptions
from armonik.common.channel import create_channel

from . import campaign

DONE = (ResultStatus.COMPLETED, ResultStatus.ABORTED, ResultStatus.DELETED, ResultStatus.NOTFOUND)
# results larger than this are created empty, then uploaded (a gRPC message has a size limit)
INLINE = 1 << 20


def _definitions(tasks, payload_ids, sched, max_duration, max_retries):
    out = []
    for t, pid in zip(tasks, payload_ids):
        kind = t["payload"]["kind"]
        part = sched["partition"] if kind == "eval" else sched["light_partition"] or sched["partition"]
        opts = TaskOptions(max_duration=max_duration, max_retries=max_retries,
                           priority=campaign.PRIORITY[kind], partition_id=part)
        out.append(TaskDefinition(payload_id=pid, expected_output_ids=t["outputs"],
                                  data_dependencies=t["deps"], options=opts))
    return out


class ArmoniKGraph:
    def __init__(self, endpoint=None, partition=None, light_partition=None, max_duration=3600., max_retries=1,
                 poll=5.):
        partition = partition or os.environ.get("ARMONIK_PARTITION") or None
        light_partition = light_partition or os.environ.get("ARMONIK_LIGHT_PARTITION") or None
        self.sched = dict(partition=partition, light_partition=light_partition)
        self.max_duration = datetime.timedelta(seconds=max_duration)
        self.max_retries, self.poll = max_retries, poll
        self.channel = create_channel(endpoint or os.environ.get("ARMONIK_ENDPOINT", "http://localhost:5001"))
        self.sessions, self.tasks = ArmoniKSessions(self.channel), ArmoniKTasks(self.channel)
        self.results = ArmoniKResults(self.channel)
        parts = sorted({p for p in self.sched.values() if p})
        options = TaskOptions(max_duration=self.max_duration, priority=1, max_retries=max_retries,
                              partition_id=partition)
        self.session_id = self.sessions.create_session(options, partition_ids=parts or None)

    def create(self, data):
        meta = self.results.create_results_metadata(list(data), self.session_id)
        for name, b in data.items():
            self.results.upload_result_data(meta[name].result_id, self.session_id, b)
        return {name: meta[name].result_id for name in data}

    def reserve(self, names):
        meta = self.results.create_results_metadata(list(names), self.session_id)
        return {n: meta[n].result_id for n in names}

    def submit(self, tasks):
        for t in tasks:
            t["payload"]["sched"] = self.sched
        pids = self.create({f"payload-{k}": json.dumps(t["payload"]).encode() for k, t in enumerate(tasks)})
        self.tasks.submit_tasks(self.session_id, _definitions(
            tasks, [pids[f"payload-{k}"] for k in range(len(tasks))], self.sched, self.max_duration, self.max_retries))

    def wait(self, ids, timeout=None):
        """Wait until every id is final; TaskFailed with the error of the task that should have produced an
        aborted one. timeout: None waits as long as the graph runs (it may queue behind other work)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        pending = list(ids)
        while pending:
            pending = [r for r in pending if self.results.get_result(r).status not in DONE]
            if pending and deadline is not None and time.monotonic() > deadline:
                raise campaign.TaskFailed(f"{len(pending)} result(s) not final after {timeout:.0f} s "
                                          f"(session {self.session_id})")
            if pending:
                time.sleep(self.poll)
        errors = []
        for r in ids:
            res = self.results.get_result(r)
            if res.status != ResultStatus.COMPLETED:
                t = self.tasks.get_task(res.owner_task_id)
                msg = (t.output.error if t.output else None) or t.status_message or ResultStatus.name_from_value(res.status)
                errors.append(f"{r} (task {t.id}): {msg}")
        if errors:
            raise campaign.TaskFailed("\n".join(errors))

    def get(self, rid):
        return self.results.download_result_data(rid, self.session_id)

    def close(self):
        if self.channel is not None:
            self.sessions.close_session(self.session_id)
            self.channel.close()
            self.channel = None


class ArmoniKContext:
    def __init__(self, handler, scratch):
        self.h, self.scratch = handler, scratch
        self.payload = json.loads(handler.payload)
        self.outputs = list(handler.expected_results)

    def get(self, rid):
        return self.h.data_dependencies[rid]

    def create(self, data):
        small = {n: b for n, b in data.items() if len(b) <= INLINE}
        ids = {n: r.result_id for n, r in self.h.create_results(small).items()} if small else {}
        large = {n: b for n, b in data.items() if len(b) > INLINE}
        if large:
            meta = self.h.create_results_metadata(list(large))
            self.h.send_results({meta[n].result_id: b for n, b in large.items()})
            ids.update({n: meta[n].result_id for n in large})
        return ids

    def reserve(self, names):
        meta = self.h.create_results_metadata(list(names))
        return {n: meta[n].result_id for n in names}

    def submit(self, tasks):
        sched = self.payload["sched"]
        for t in tasks:
            t["payload"]["sched"] = sched
        pids = self.create({f"payload-{k}": json.dumps(t["payload"]).encode() for k, t in enumerate(tasks)})
        o = self.h.task_options
        defs = _definitions(tasks, [pids[f"payload-{k}"] for k in range(len(tasks))], sched,
                            o.max_duration, o.max_retries)
        # TaskHandler.submit_tasks cannot send per-task options (it assigns a protobuf message field, which
        # protobuf refuses): one call per set of options, given as the default options of the call
        groups = {}
        for d in defs:
            groups.setdefault((d.options.priority, d.options.partition_id), []).append(d)
        for group in groups.values():
            opts = group[0].options
            for d in group:
                d.options = None
            self.h.submit_tasks(group, default_task_options=opts)

    def send(self, data):
        self.h.send_results(data)
