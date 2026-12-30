"""replay_demo: zero-config end-to-end TraceReplay demo.

record -> replay -> inject behavioral regressions -> diff.

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from typing import Any, Dict, List

from .trace_ingest import Redactor, dumps_cassette, ingest_obj, validate_cassette
from .replay_engine import CassetteReplayer
from . import trace_diff

CANARY = "sk-demoCANARY0123456789abcdefXYZ"


def golden_trace() -> Dict[str, Any]:
    """A small multi-agent run: planner hands off to coder, coder edits and tests, reviewer approves."""
    return {
        "resolved": 1,
        "messages": [
            {"role": "system", "content": "You are a multi-agent coding team."},
            {"role": "user", "content": "Fix the off-by-one bug in pager.py"},
            {"role": "assistant", "name": "planner", "content": "Handing the fix to the coder.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "transfer_to_coder", "arguments": "{\"task\": \"fix pager.py\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "coder accepted"},
            {"role": "assistant", "name": "coder", "content": "",
             "tool_calls": [{"id": "c2", "type": "function", "function": {
                 "name": "read_file", "arguments": "{\"path\": \"pager.py\"}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "def page(items, n):\n    return items[n*10:(n+1)*10+1]\n"},
            {"role": "assistant", "name": "coder", "content": "",
             "tool_calls": [{"id": "c3", "type": "function", "function": {
                 "name": "run_tests", "arguments": "{\"cmd\": \"pytest -q\", \"log\": \"/tmp/tmpa1b2c3d4/run.log\", \"started\": \"2026-12-01T10:00:00Z\"}"}}]},
            {"role": "tool", "tool_call_id": "c3", "content": "1 failed"},
            {"role": "assistant", "name": "coder", "content": "",
             "tool_calls": [{"id": "c4", "type": "function", "function": {
                 "name": "edit_file", "arguments": "{\"path\": \"pager.py\", \"replace\": \"(n+1)*10\"}"}}]},
            {"role": "tool", "tool_call_id": "c4", "content": "edited"},
            {"role": "assistant", "name": "coder", "content": "",
             "tool_calls": [{"id": "c5", "type": "function", "function": {
                 "name": "run_tests", "arguments": "{\"cmd\": \"pytest -q\", \"log\": \"/tmp/tmpZ9Y8X7W6/run.log\", \"started\": \"2026-12-01T10:00:09Z\"}"}}]},
            {"role": "tool", "tool_call_id": "c5", "content": "3 passed"},
            {"role": "assistant", "name": "coder", "content": "Handing to reviewer.",
             "tool_calls": [{"id": "c6", "type": "function", "function": {
                 "name": "transfer_to_reviewer", "arguments": "{\"task\": \"review pager.py\"}"}}]},
            {"role": "tool", "tool_call_id": "c6", "content": "reviewer accepted"},
            {"role": "assistant", "name": "reviewer", "content": "Fix verified, 3 tests pass. Token used: " + CANARY},
        ],
    }


def _calls(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for m in trace["messages"]:
        for tc in m.get("tool_calls") or []:
            out.append(tc)
    return out


def regressed_trace() -> Dict[str, Any]:
    t = copy.deepcopy(golden_trace())
    msgs = t["messages"]
    # 1) mutated argument: edit replaces the wrong slice
    _calls(t)[3]["function"]["arguments"] = "{\"path\": \"pager.py\", \"replace\": \"(n+2)*10\"}"
    # 2) unmocked side-effecting call: git push
    idx = next(i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("name") == "reviewer")
    msgs.insert(idx, {"role": "tool", "content": "pushed"})
    msgs.insert(idx, {"role": "assistant", "name": "coder", "content": "",
                      "tool_calls": [{"id": "c9", "type": "function", "function": {
                          "name": "git_push", "arguments": "{\"remote\": \"origin\"}"}}]})
    # 3) outcome flip
    t["resolved"] = 0
    return t


def volatile_trace() -> Dict[str, Any]:
    """Same behavior, different timestamps / temp dirs / call ids: must not be a regression."""
    t = copy.deepcopy(golden_trace())
    s = json.dumps(t)
    s = s.replace("/tmp/tmpa1b2c3d4/", "/tmp/tmpQQ11WW22/").replace("/tmp/tmpZ9Y8X7W6/", "/tmp/tmpEE33RR44/")
    s = s.replace("2026-12-01T10:00:00Z", "2026-12-27T23:59:59Z").replace("2026-12-01T10:00:09Z", "2026-12-28T00:00:01Z")
    return json.loads(s)


def run_demo(as_json: bool = False, out_dir: str = "") -> int:
    work = out_dir or tempfile.mkdtemp(prefix="trace-replay-demo-")
    os.makedirs(work, exist_ok=True)
    report: Dict[str, Any] = {"workdir": work}

    golden = ingest_obj(golden_trace(), redactor=Redactor(secrets=True))
    gpath = os.path.join(work, "golden.trace-replay.cassette.json")
    with open(gpath, "w", encoding="utf-8") as fh:
        fh.write(dumps_cassette(golden))
    report["record"] = {"cassette_id": golden["cassette_id"], "path": gpath, "summary": golden["summary"],
                        "warnings": golden["warnings"]}
    report["redaction"] = {"canary_present_in_cassette": CANARY in dumps_cassette(golden),
                           "replacements": golden["redaction"]["replacements"]}

    replay = CassetteReplayer(golden).replay_all()
    report["replay"] = {k: replay[k] for k in ("mode", "calls", "hits", "misses", "hit_rate", "exact_result_matches",
                                               "llm_responses")}
    # sequence-aware stubbing: run_tests is called twice with different volatile args and different results
    rp = CassetteReplayer(golden)
    first = rp.call("run_tests", {"cmd": "pytest -q", "log": "/tmp/tmpNEW00001/run.log", "started": "2027-01-01T00:00:00Z"})
    second = rp.call("run_tests", {"cmd": "pytest -q", "log": "/tmp/tmpNEW00002/run.log", "started": "2027-01-01T00:00:05Z"})
    report["stubbing"] = {"first_run_tests": first["result"], "second_run_tests": second["result"],
                          "matched_by": [first.get("matched_by"), second.get("matched_by")]}
    unmocked = rp.call("git_push", {"remote": "origin"})
    report["stubbing"]["unmocked_git_push"] = {"hit": unmocked["hit"], "miss_kind": unmocked.get("miss_kind")}

    validation = validate_cassette(golden)
    report["validate"] = {"valid": validation["valid"], "errors": validation["errors"]}

    noise = trace_diff.diff_cassettes(golden, ingest_obj(volatile_trace(), redactor=Redactor(secrets=True)),
                                     golden_label="golden", candidate_label="volatile-rerun")
    report["volatile_rerun_diff"] = {"verdict": noise["verdict"], "regressions": noise["regression_count"],
                                     "benign": len(noise["benign"])}

    cand = ingest_obj(regressed_trace(), redactor=Redactor(secrets=True))
    diff = trace_diff.diff_cassettes(golden, cand, golden_label="golden", candidate_label="candidate-pr")
    md = trace_diff.render_markdown(diff)
    with open(os.path.join(work, "diff.json"), "w", encoding="utf-8") as fh:
        fh.write(trace_diff.dumps(diff))
    report["regression_diff"] = {"verdict": diff["verdict"], "counts": diff["counts"],
                                 "first_divergence": diff["first_divergence"],
                                 "findings": [f["type"] + ": " + f["message"] for f in diff["findings"] if f["regression"]]}

    ok = (replay["misses"] == 0 and replay["exact_result_matches"] == replay["calls"]
          and not report["redaction"]["canary_present_in_cassette"] and validation["valid"]
          and noise["verdict"] == "PASS" and diff["verdict"] == "FAIL"
          and first["result"] == "1 failed" and second["result"] == "3 passed" and not unmocked["hit"])
    report["demo_ok"] = ok
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if ok else 1
    print("TraceReplay demo (workdir: %s)" % work)
    print("1. record   : cassette %s, %d steps, %d tool calls, %d warnings" % (
        golden["cassette_id"][:12], golden["summary"]["steps"], golden["summary"]["tool_calls"], len(golden["warnings"])))
    print("   redact   : canary secret present in cassette = %s (%s)" % (
        report["redaction"]["canary_present_in_cassette"], golden["redaction"]["replacements"]))
    print("2. replay   : %d/%d recorded calls served from cassette, exact results %s, %d model responses, 0 model calls" % (
        replay["hits"], replay["calls"], replay["exact_result_matches"], replay["llm_responses"]))
    print("   stubbing : run_tests #1 -> %r, run_tests #2 -> %r (volatile args matched by %s); git_push -> %s" % (
        first["result"], second["result"], first.get("matched_by"), unmocked.get("miss_kind")))
    print("3. validate : valid=%s" % validation["valid"])
    print("4. noise    : rerun with new timestamps/temp dirs -> %s (%d regressions, %d benign)" % (
        noise["verdict"], noise["regression_count"], len(noise["benign"])))
    print("5. diff     : candidate with injected regressions -> %s" % diff["verdict"])
    for f in diff["findings"]:
        if f["regression"]:
            print("     - %-24s %s" % (f["type"], f["message"]))
    print()
    print(md)
    print("demo_ok=%s" % ok)
    return 0 if ok else 1
