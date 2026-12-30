"""trace_diff: behavioral and trajectory diff between a golden cassette and a candidate run.

Classifies differences as meaningful regressions or benign noise:

  TOOL_SEQUENCE_DRIFT      tool calls added, removed, or reordered
  TOOL_ARG_DRIFT           semantic argument divergence after volatile-field normalization
  DECISION_DIVERGENCE      branch point where the agent chose a different tool or handoff
  OUTCOME_REGRESSION       exit / test / final status degraded (success -> failure)
  COST_LATENCY_REGRESSION  step count, token, or duration bloat past configurable thresholds
  UNMOCKED_CALL            candidate made a side-effecting call that has no recording
  CACHE_MISS               candidate called a recorded tool with arguments that match nothing

Outputs: deterministic JSON and a Markdown report.

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import difflib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .trace_ingest import (_finite, __version__, canonical_json, hash_value, load_cassette, normalize_volatile, ignore_rules_active,
                          step_result)
from .replay_engine import CassetteReplayer, interactions

FINDING_TYPES = (
    "TOOL_SEQUENCE_DRIFT", "TOOL_ARG_DRIFT", "DECISION_DIVERGENCE", "OUTCOME_REGRESSION",
    "COST_LATENCY_REGRESSION", "UNMOCKED_CALL", "CACHE_MISS", "TOOL_RESULT_DRIFT", "OUTCOME_CHANGED",
)
REGRESSION_TYPES = (
    "TOOL_SEQUENCE_DRIFT", "TOOL_ARG_DRIFT", "DECISION_DIVERGENCE", "OUTCOME_REGRESSION",
    "COST_LATENCY_REGRESSION", "UNMOCKED_CALL", "CACHE_MISS",
)
SEVERITY = {
    "OUTCOME_REGRESSION": "error",
    "UNMOCKED_CALL": "error",
    "CACHE_MISS": "error",
    "DECISION_DIVERGENCE": "error",
    "TOOL_SEQUENCE_DRIFT": "warning",
    "TOOL_ARG_DRIFT": "warning",
    "COST_LATENCY_REGRESSION": "warning",
    "TOOL_RESULT_DRIFT": "note",
    "OUTCOME_CHANGED": "note",
}
PR_MARKER = "<!-- tracereplay-diff -->"

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "step_growth_pct": 20.0,
    "step_growth_abs": 2.0,
    "token_growth_pct": 20.0,
    "token_growth_abs": 500.0,
    "duration_growth_pct": 25.0,
    "duration_growth_abs_ms": 1000.0,
}



_UNSAFE_DISPLAY = None


def safe_display(text: str) -> str:
    """Replace ANSI escapes, C0/C1 controls and bidi control characters with visible
    \\uXXXX / \\xXX escapes so rendered reports cannot reorder or hide text."""
    global _UNSAFE_DISPLAY
    if _UNSAFE_DISPLAY is None:
        import re as _re
        _UNSAFE_DISPLAY = _re.compile(
            "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
    if not isinstance(text, str) or not _UNSAFE_DISPLAY.search(text):
        return text
    return _UNSAFE_DISPLAY.sub(lambda m: ("\\x%02x" if ord(m.group(0)) < 0x100 else "\\u%04x") % ord(m.group(0)), text)


def safe_display_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return safe_display(obj)
    if isinstance(obj, dict):
        return {safe_display(k) if isinstance(k, str) else k: safe_display_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_display_obj(v) for v in obj]
    return obj

def _as_cassette(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) and x.get("schema") == "trace-replay.cassette" else (
        x if isinstance(x, dict) else load_cassette(str(x)))


def load_any(x: Any) -> Dict[str, Any]:
    if isinstance(x, dict):
        if x.get("schema") == "trace-replay.cassette":
            return x
        from .trace_ingest import ingest_obj
        return ingest_obj(x)
    return load_cassette(str(x))


def _decision_key(call: Dict[str, Any]) -> str:
    if call.get("kind") == "handoff":
        return "handoff:%s->%s" % (call.get("agent"), call.get("handoff_to") or "")
    return "%s:%s" % (call.get("agent") or "agent", call.get("tool"))


def _short(v: Any, n: int = 160) -> str:
    s = v if isinstance(v, str) else canonical_json(v)
    s = s.replace("\n", "\\n")
    return s if len(s) <= n else s[: n - 1] + "…"


def _arg_changes(a: Any, b: Any, prefix: str = "") -> List[Dict[str, Any]]:
    changes: List[Dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = "%s.%s" % (prefix, k) if prefix else str(k)
            if k not in a:
                changes.append({"path": p, "change": "added", "candidate": b[k]})
            elif k not in b:
                changes.append({"path": p, "change": "removed", "golden": a[k]})
            else:
                changes.extend(_arg_changes(a[k], b[k], p))
        return changes
    if a != b:
        changes.append({"path": prefix or "$", "change": "changed", "golden": a, "candidate": b})
    return changes


def _lcs_pairs(a: Sequence[Any], b: Sequence[Any]) -> List[Tuple[int, int]]:
    a = list(a)
    b = list(b)
    if a == b:
        return [(i, i) for i in range(len(a))]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    pairs = []
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            pairs.append((i + k, j + k))
    return pairs


def align_calls(golden: List[Dict[str, Any]], candidate: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Align tool calls. Returns matched pairs, moved pairs, added, removed."""
    gk = [_decision_key(c) for c in golden]
    ck = [_decision_key(c) for c in candidate]
    stable = _lcs_pairs(gk, ck)
    g_used = {i for i, _ in stable}
    c_used = {j for _, j in stable}
    # moved: same decision key outside the LCS, preferring equal canonical args
    moved: List[Tuple[int, int]] = []
    g_left = [i for i in range(len(golden)) if i not in g_used]
    c_left = [j for j in range(len(candidate)) if j not in c_used]
    for prefer_args in (True, False):
        for i in list(g_left):
            for j in list(c_left):
                if gk[i] != ck[j]:
                    continue
                if prefer_args and golden[i]["args_canonical_hash"] != candidate[j]["args_canonical_hash"]:
                    continue
                moved.append((i, j))
                g_left.remove(i)
                c_left.remove(j)
                break
    return {"stable": stable, "moved": moved, "removed": g_left, "added": c_left}


def _growth(base: Optional[float], cand: Optional[float]) -> Optional[float]:
    if base is None or cand is None:
        return None
    if base <= 0:
        return None if cand <= 0 else float("inf")
    return (cand - base) / base * 100.0


def diff_cassettes(golden: Any, candidate: Any, thresholds: Optional[Dict[str, float]] = None,
                   check_results: bool = True, replay_mode: str = "canonical",
                   fail_on: Optional[Sequence[str]] = None,
                   golden_label: Optional[str] = None, candidate_label: Optional[str] = None) -> Dict[str, Any]:
    g = load_any(golden)
    c = load_any(candidate)
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items() if v is not None})
    gc = interactions(g)
    cc = interactions(c)
    al = align_calls(gc, cc)
    findings: List[Dict[str, Any]] = []
    benign: List[Dict[str, Any]] = []

    def add(ftype: str, message: str, **kw: Any) -> None:
        f = {"type": ftype, "severity": SEVERITY.get(ftype, "warning"),
             "regression": ftype in REGRESSION_TYPES, "message": message}
        f.update(kw)
        findings.append(f)

    # --- argument drift on aligned calls, volatile-only differences are benign
    volatile_only = 0
    for gi, ci in sorted(al["stable"] + al["moved"]):
        a, b = gc[gi], cc[ci]
        if a["args_hash"] == b["args_hash"]:
            pass
        elif a["args_canonical_hash"] == b["args_canonical_hash"]:
            volatile_only += 1
            benign.append({"type": "VOLATILE_ARG_NOISE", "tool": a["tool"], "golden_call": gi, "candidate_call": ci,
                           "message": "arguments of %s differ only in volatile fields (timestamps/UUIDs/temp paths/ids)" % a["tool"]})
        else:
            changes = _arg_changes(normalize_volatile(a["arguments"]), normalize_volatile(b["arguments"]))
            add("TOOL_ARG_DRIFT", "arguments of %s changed at candidate call %d (golden call %d): %s" % (
                a["tool"], ci, gi, ", ".join(ch["path"] for ch in changes[:5]) or "$"),
                tool=a["tool"], golden_call=gi, candidate_call=ci, golden_step=a["step_index"],
                candidate_step=b["step_index"], changes=changes[:20],
                golden_arguments=a["arguments"], candidate_arguments=b["arguments"])
        if check_results and a["result_recorded"] and b["result_recorded"] and a["result_hash"] != b["result_hash"]:
            ra, rb = a["result"] or "", b["result"] or ""
            if hash_value(normalize_volatile(ra)) == hash_value(normalize_volatile(rb)):
                benign.append({"type": "VOLATILE_RESULT_NOISE", "tool": a["tool"], "golden_call": gi, "candidate_call": ci,
                               "message": "result of %s differs only in volatile fields" % a["tool"]})
            else:
                f = {"type": "TOOL_RESULT_DRIFT", "severity": "note", "regression": False,
                     "message": "recorded result of %s differs at candidate call %d" % (a["tool"], ci),
                     "tool": a["tool"], "golden_call": gi, "candidate_call": ci}
                findings.append(f)

    # --- reorders
    for gi, ci in sorted(al["moved"], key=lambda p: p[1]):
        add("TOOL_SEQUENCE_DRIFT", "tool call %s moved: golden call %d -> candidate call %d" % (gc[gi]["tool"], gi, ci),
            change="reordered", tool=gc[gi]["tool"], golden_call=gi, candidate_call=ci,
            golden_step=gc[gi]["step_index"], candidate_step=cc[ci]["step_index"])

    # --- decision divergence: removed+added calls that overlap in sequence position
    removed = sorted(al["removed"])
    added = sorted(al["added"])
    # map positions relative to stable anchors: pair removed and added that sit in the same gap
    def gap_of(idx: int, stable_side: List[int]) -> int:
        return sum(1 for s in stable_side if s < idx)
    stable_g = sorted(i for i, _ in al["stable"])
    stable_c = sorted(j for _, j in al["stable"])
    paired_removed = set()
    paired_added = set()
    for gi in removed:
        gg = gap_of(gi, stable_g)
        for ci in added:
            if ci in paired_added:
                continue
            if gap_of(ci, stable_c) == gg:
                paired_removed.add(gi)
                paired_added.add(ci)
                gk, ck = _decision_key(gc[gi]), _decision_key(cc[ci])
                what = "handoff" if (gc[gi]["kind"] == "handoff" or cc[ci]["kind"] == "handoff") else "tool"
                add("DECISION_DIVERGENCE", "decision diverged at candidate call %d: golden chose %s, candidate chose %s (%s choice)" % (
                    ci, gk, ck, what), golden_call=gi, candidate_call=ci, golden_step=gc[gi]["step_index"],
                    candidate_step=cc[ci]["step_index"], golden_choice=gk, candidate_choice=ck,
                    golden_arguments=gc[gi]["arguments"], candidate_arguments=cc[ci]["arguments"])
                break
    for gi in removed:
        if gi in paired_removed:
            continue
        add("TOOL_SEQUENCE_DRIFT", "tool call %s (golden call %d) is missing from the candidate" % (gc[gi]["tool"], gi),
            change="removed", tool=gc[gi]["tool"], golden_call=gi, golden_step=gc[gi]["step_index"],
            golden_arguments=gc[gi]["arguments"])
    for ci in added:
        if ci in paired_added:
            continue
        add("TOOL_SEQUENCE_DRIFT", "candidate added tool call %s at candidate call %d" % (cc[ci]["tool"], ci),
            change="added", tool=cc[ci]["tool"], candidate_call=ci, candidate_step=cc[ci]["step_index"],
            candidate_arguments=cc[ci]["arguments"])

    # --- replay candidate calls against the golden cassette: unmocked / cache misses
    replayer = CassetteReplayer(g, mode=replay_mode)
    replay = replayer.replay_all([{"tool": x["tool"], "arguments": x["arguments"], "agent": x["agent"]} for x in cc])
    for ev in replay["events"]:
        if ev["hit"]:
            continue
        ci = ev["n"]
        add(ev["miss_kind"], "candidate call %d (%s) could not be served from the golden cassette: %s" % (
            ci, ev["tool"], ev["reason"]), tool=ev["tool"], candidate_call=ci,
            candidate_step=cc[ci]["step_index"] if ci < len(cc) else None,
            candidate_arguments=ev["arguments"], nearest=ev.get("nearest"))

    # --- outcome
    gs = (g.get("outcome") or {}).get("status", "unknown")
    cs = (c.get("outcome") or {}).get("status", "unknown")
    if gs == "success" and cs == "failure":
        add("OUTCOME_REGRESSION", "outcome degraded: golden success -> candidate failure", golden_status=gs, candidate_status=cs)
    elif gs != cs and "unknown" not in (gs, cs):
        findings.append({"type": "OUTCOME_CHANGED", "severity": "note", "regression": False,
                         "message": "outcome changed: golden %s -> candidate %s" % (gs, cs),
                         "golden_status": gs, "candidate_status": cs})
    elif gs != cs:
        benign.append({"type": "OUTCOME_UNKNOWN", "message": "outcome status unknown on one side (golden %s, candidate %s)" % (gs, cs)})

    # --- cost / latency
    gsum, csum = g.get("summary") or {}, c.get("summary") or {}
    cost: Dict[str, Any] = {}
    metrics = [
        ("tool_calls", gsum.get("tool_calls"), csum.get("tool_calls"), th["step_growth_pct"], th["step_growth_abs"]),
        ("steps", gsum.get("steps"), csum.get("steps"), th["step_growth_pct"], th["step_growth_abs"]),
        ("tokens_total", gsum.get("tokens_total"), csum.get("tokens_total"), th["token_growth_pct"], th["token_growth_abs"]),
        ("duration_ms", gsum.get("duration_ms"), csum.get("duration_ms"), th["duration_growth_pct"], th["duration_growth_abs_ms"]),
    ]
    for name, gv, cv, pct, absol in metrics:
        if gv is None or cv is None:
            continue
        delta = cv - gv
        growth = _growth(gv, cv)
        cost[name] = {"golden": gv, "candidate": cv, "delta": delta,
                      "growth_pct": None if growth is None else (None if growth == float("inf") else round(growth, 3))}
        if delta >= absol and growth is not None and growth > pct:
            add("COST_LATENCY_REGRESSION", "%s grew from %s to %s (+%s, %.1f%% > %.1f%% threshold)" % (
                name, gv, cv, delta, growth if growth != float("inf") else 999.0, pct),
                metric=name, golden_value=gv, candidate_value=cv, delta=delta)

    # first divergence: earliest candidate position among structural findings
    structural = [f for f in findings if f["type"] in ("TOOL_SEQUENCE_DRIFT", "TOOL_ARG_DRIFT", "DECISION_DIVERGENCE")]
    first = None
    if structural:
        def pos(f: Dict[str, Any]) -> Tuple[int, int]:
            cp = f.get("candidate_call")
            if cp is None:
                gp = f.get("golden_call", 0)
                # removed call: candidate position is where it would have been
                after = [cj for gj, cj in al["stable"] if gj > gp]
                cp = min(after) if after else len(cc)
            return (cp, f.get("golden_call", 0) if f.get("golden_call") is not None else 0)
        f0 = min(structural, key=pos)
        first = {"type": f0["type"], "candidate_call": pos(f0)[0], "golden_call": f0.get("golden_call"),
                 "message": f0["message"]}

    findings.sort(key=lambda f: (f.get("candidate_call") if f.get("candidate_call") is not None else
                                 (f.get("golden_call") if f.get("golden_call") is not None else 10 ** 9),
                                 FINDING_TYPES.index(f["type"])))
    regressions = [f for f in findings if f["regression"]]
    fail_set = set(fail_on) if fail_on else set(REGRESSION_TYPES)
    gating = [f for f in regressions if f["type"] in fail_set]
    if fail_on and "TOOL_RESULT_DRIFT" in fail_on:
        gating = gating + [f for f in findings if f["type"] == "TOOL_RESULT_DRIFT"]
    counts: Dict[str, int] = {}
    for f in findings:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    result = {
        "schema": "trace-replay.diff",
        "schema_version": "1.0",
        "generator": "trace-replay " + __version__,
        "golden": {"label": golden_label or (golden if isinstance(golden, str) else None), "cassette_id": g.get("cassette_id"),
                   "tool_calls": len(gc), "status": gs},
        "candidate": {"label": candidate_label or (candidate if isinstance(candidate, str) else None),
                      "cassette_id": c.get("cassette_id"), "tool_calls": len(cc), "status": cs},
        "identical": g.get("cassette_id") == c.get("cassette_id"),
        "verdict": "FAIL" if gating else "PASS",
        "regression_count": len(regressions),
        "counts": dict(sorted(counts.items())),
        "first_divergence": first,
        "alignment": {"matched": len(al["stable"]), "moved": len(al["moved"]), "removed": len(removed),
                      "added": len(added), "volatile_only_arg_differences": volatile_only},
        "replay": {"mode": replay_mode, "calls": replay["calls"], "hits": replay["hits"], "misses": replay["misses"],
                   "args_differ": replay["args_differ"]},
        "cost": cost,
        "thresholds": th,
        "findings": findings,
        "benign": benign,
    }
    return result


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def render_markdown(diff: Dict[str, Any], title: str = "TraceReplay behavioral diff") -> str:
    lines = [PR_MARKER, "### %s: %s" % (title, diff["verdict"]), ""]
    g, c = diff["golden"], diff["candidate"]
    lines.append("| | Golden | Candidate |")
    lines.append("|---|---|---|")
    lines.append("| Trace | %s | %s |" % (g.get("label") or (g.get("cassette_id") or "")[:12], c.get("label") or (c.get("cassette_id") or "")[:12]))
    lines.append("| Tool calls | %s | %s |" % (g.get("tool_calls"), c.get("tool_calls")))
    lines.append("| Outcome | %s | %s |" % (g.get("status"), c.get("status")))
    lines.append("")
    fd = diff.get("first_divergence")
    if fd:
        lines.append("**First divergence:** candidate call %s — %s" % (fd.get("candidate_call"), fd["message"]))
        lines.append("")
    regs = [f for f in diff["findings"] if f["regression"]]
    notes = [f for f in diff["findings"] if not f["regression"]]
    if regs:
        lines.append("| Type | Severity | Detail |")
        lines.append("|---|---|---|")
        for f in regs:
            lines.append("| %s | %s | %s |" % (f["type"], f["severity"], f["message"].replace("|", "\\|")))
    else:
        lines.append("No behavioral regressions against the golden cassette.")
    if notes:
        lines.append("")
        lines.append("Notes: " + "; ".join("%s (%s)" % (f["type"], f["message"]) for f in notes[:10]))
    if diff.get("benign"):
        lines.append("")
        lines.append("Benign noise ignored: %d (%s)" % (len(diff["benign"]), ", ".join(sorted({b["type"] for b in diff["benign"]}))))
    rp = diff.get("replay") or {}
    lines.append("")
    lines.append("Replay against golden cassette (%s mode): %s/%s candidate calls served, %s misses." % (
        rp.get("mode"), rp.get("hits"), rp.get("calls"), rp.get("misses")))
    lines.append("")
    return "\n".join(lines)


def render_markdown_multi(diffs: List[Dict[str, Any]]) -> str:
    if len(diffs) == 1:
        return render_markdown(diffs[0])
    verdict = "FAIL" if any(d["verdict"] == "FAIL" for d in diffs) else "PASS"
    lines = [PR_MARKER, "### TraceReplay behavioral diff: %s" % verdict, "",
             "| Golden | Candidate | Verdict | Regressions | First divergence |", "|---|---|---|---|---|"]
    for d in diffs:
        fd = d.get("first_divergence")
        lines.append("| %s | %s | %s | %d | %s |" % (
            d["golden"].get("label") or (d["golden"].get("cassette_id") or "")[:12],
            d["candidate"].get("label") or (d["candidate"].get("cassette_id") or "")[:12],
            d["verdict"], d["regression_count"],
            ("call %s: %s" % (fd["candidate_call"], fd["type"])) if fd else "—"))
    lines.append("")
    for d in diffs:
        for f in d["findings"]:
            if f["regression"]:
                lines.append("- **%s** (%s → %s): %s" % (f["type"], d["golden"].get("label"), d["candidate"].get("label"), f["message"]))
    lines.append("")
    return "\n".join(lines)



def dumps(obj: Any) -> str:
    return json.dumps(safe_display_obj(_finite(obj)), sort_keys=True, indent=2, ensure_ascii=False, default=str) + "\n"
