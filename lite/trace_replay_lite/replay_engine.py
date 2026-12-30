"""replay_engine: deterministic cassette replay and tool stubbing.

A cassette records every tool input, tool output, and model response of an agent run.
CassetteReplayer answers tool calls from that recording, so an agent or test
suite can replay the run offline with zero model calls, zero API cost, and no flakiness.

Match modes
  strict     tool name + exact arguments (canonical JSON, sorted keys)
  canonical  tool name + arguments after volatile-field normalization
             (timestamps, UUIDs, temp paths, epochs, volatile id keys)
  sequence   canonical match first; otherwise the next unconsumed recording of the
             same tool, reported as a hit with args_match=False

Repeated calls to the same tool with the same arguments are served in recorded order
(sequence-aware stubbing), so the Nth identical call gets the Nth recorded result.

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import copy
import difflib
import json
import threading
from typing import Any, Dict, List, Optional

from .trace_ingest import canonical_json, hash_value, load_cassette, normalize_volatile, step_result, step_text, ignore_rules_active

MATCH_MODES = ("strict", "canonical", "sequence")
FUZZY_THRESHOLD = 0.9

# Exact difflib similarity is kept for short argument texts, where it costs milliseconds.
# Beyond this length difflib.SequenceMatcher(autojunk=False) is quadratic (and worse on
# repetitive text), so longer texts use a linear character 4-gram Dice coefficient.
EXACT_SIMILARITY_MAX_CHARS = 600
_SHINGLE = 4


def _shingles(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if len(text) < _SHINGLE:
        counts[text] = 1
        return counts
    for i in range(len(text) - _SHINGLE + 1):
        g = text[i:i + _SHINGLE]
        counts[g] = counts.get(g, 0) + 1
    return counts


def bounded_similarity(a: str, b: str) -> float:
    """Similarity of two argument texts in [0, 1]; 1.0 means identical.

    Short inputs use difflib's ratio (exact legacy behaviour). When either input is
    longer than EXACT_SIMILARITY_MAX_CHARS the score is the multiset Dice coefficient
    over character 4-grams, which runs in linear time and bounded memory.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) <= EXACT_SIMILARITY_MAX_CHARS and len(b) <= EXACT_SIMILARITY_MAX_CHARS:
        return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    # Cheap length bound: Dice can never exceed 2*min/(len(a)+len(b)) by much.
    sa, sb = _shingles(a), _shingles(b)
    if len(sa) > len(sb):
        sa, sb = sb, sa
    inter = 0
    for g, n in sa.items():
        m = sb.get(g)
        if m:
            inter += n if n < m else m
    total = sum(sa.values()) + sum(sb.values())
    return 2.0 * inter / total if total else 0.0

def _char_counts(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return counts


def _multiset_ratio(ca: Dict[str, int], la: int, cb: Dict[str, int], lb: int) -> float:
    """difflib quick_ratio computed from precomputed character counts: O(alphabet)."""
    if not la or not lb:
        return 1.0 if la == lb else 0.0
    if len(ca) > len(cb):
        ca, cb = cb, ca
    matches = 0
    for ch, n in ca.items():
        m = cb.get(ch)
        if m:
            matches += n if n < m else m
    return 2.0 * matches / (la + lb)


class _Candidates:
    """Re-iterable, lazy view of a tool's unconsumed record indices (recorded order).
    Avoids copying the remaining list on every call, which made long replays quadratic."""
    __slots__ = ("lst", "p", "consumed")

    def __init__(self, lst, p, consumed):
        self.lst, self.p, self.consumed = lst, p, consumed

    def __iter__(self):
        lst, consumed = self.lst, self.consumed
        for k in range(self.p, len(lst)):
            i = lst[k]
            if not consumed[i]:
                yield i

    def __bool__(self):
        for _ in self:
            return True
        return False

    def __getitem__(self, k):
        if k != 0:
            raise IndexError(k)
        for i in self:
            return i
        raise IndexError(k)


class ReplayError(Exception):
    pass


class CacheMiss(ReplayError):
    """Raised by call_or_raise when a tool call has no recording."""

    def __init__(self, miss: Dict[str, Any]) -> None:
        super().__init__(miss.get("reason", "cache miss"))
        self.miss = miss


def _tool_key(tool: Any) -> Any:
    """Tool names match case-insensitively: Claude Code records "Bash"/"Read" while
    OpenCode, SWE-agent and mini-SWE-agent record "bash"/"read" for the same tools."""
    return tool.lower() if isinstance(tool, str) else tool


def interactions(cassette: Dict[str, Any]) -> List[Dict[str, Any]]:
    blobs = cassette.get("blobs") or {}
    out = []
    for s in cassette.get("steps", []):
        if s.get("kind") in ("tool_call", "handoff"):
            out.append({
                "call_index": s.get("call_index"),
                "step_index": s.get("index"),
                "kind": s.get("kind"),
                "agent": s.get("agent", "agent"),
                "tool": _tool_key(s.get("tool")),
                "arguments": s.get("arguments", {}),
                "args_hash": s.get("args_hash") or hash_value(s.get("arguments", {})),
                "args_canonical_hash": (hash_value(normalize_volatile(s.get("arguments", {}))) if ignore_rules_active()
                                        else s.get("args_canonical_hash") or hash_value(normalize_volatile(s.get("arguments", {})))),
                "result": step_result(s, blobs),
                "result_recorded": bool(s.get("result_recorded")),
                "result_hash": s.get("result_hash"),
                "is_error": bool(s.get("is_error", False)),
                "handoff_to": s.get("handoff_to"),
            })
    return out


def llm_responses(cassette: Dict[str, Any]) -> List[Dict[str, Any]]:
    blobs = cassette.get("blobs") or {}
    out = []
    for s in cassette.get("steps", []):
        if s.get("kind") == "llm":
            out.append({"step_index": s.get("index"), "agent": s.get("agent", "agent"),
                        "text": step_text(s, blobs), "reasoning": step_text(s, blobs, "reasoning"),
                        "tool_calls": list(s.get("tool_calls") or []), "finish_reason": s.get("finish_reason"),
                        "tokens_in": s.get("tokens_in", 0), "tokens_out": s.get("tokens_out", 0)})
    return out


class CassetteReplayer:
    """Serve recorded tool results and model responses for one cassette."""

    def __init__(self, cassette: Dict[str, Any], mode: str = "canonical", fuzzy: bool = False,
                 fuzzy_threshold: float = FUZZY_THRESHOLD) -> None:
        if mode not in MATCH_MODES:
            raise ValueError("unknown match mode %r (choose from %s)" % (mode, ", ".join(MATCH_MODES)))
        self.cassette = cassette
        self.mode = mode
        self.fuzzy = fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self.records = interactions(cassette)
        self.consumed = [False] * len(self.records)
        self.llm = llm_responses(cassette)
        self.llm_cursor = 0
        self.log: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._canon_cache: Dict[int, str] = {}
        self._count_cache: Dict[int, Dict[str, int]] = {}

    def reset(self) -> None:
        self.consumed = [False] * len(self.records)
        self.llm_cursor = 0
        self.log = []

    @property
    def hits(self) -> int:
        return sum(1 for e in self.log if e["status"] != "miss")

    @property
    def misses(self) -> List[Dict[str, Any]]:
        return [e for e in self.log if e["status"] == "miss"]

    def unconsumed(self) -> List[Dict[str, Any]]:
        return [r for r, c in zip(self.records, self.consumed) if not c]

    def _candidates(self, tool: str) -> List[int]:
        idx = getattr(self, "_tool_index", None)
        if idx is None:
            idx = self._tool_index = {}
            for i, r in enumerate(self.records):
                idx.setdefault(r["tool"], []).append(i)
            self._tool_pos = {}
        lst = idx.get(tool, [])
        p = self._tool_pos.get(tool, 0)
        while p < len(lst) and self.consumed[lst[p]]:
            p += 1
        self._tool_pos[tool] = p
        return _Candidates(lst, p, self.consumed)

    def call(self, tool: str, arguments: Any = None, agent: Optional[str] = None) -> Dict[str, Any]:
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, RecursionError):
                arguments = {"_raw": arguments}
        with self._lock:
            return self._call(tool, arguments, agent)

    def _call(self, tool: str, arguments: Any, agent: Optional[str]) -> Dict[str, Any]:
        tool = _tool_key(tool)
        strict_h = hash_value(arguments)
        canon_h = hash_value(normalize_volatile(arguments))
        cands = self._candidates(tool)
        chosen: Optional[int] = None
        how = ""
        for i in cands:  # exact first, in recorded order
            if self.records[i]["args_hash"] == strict_h:
                chosen, how = i, "strict"
                break
        if chosen is None and self.mode in ("canonical", "sequence"):
            for i in cands:
                if self.records[i]["args_canonical_hash"] == canon_h:
                    chosen, how = i, "canonical"
                    break
        if chosen is None and self.fuzzy and self.mode != "strict":
            want = canonical_json(normalize_volatile(arguments))
            best, best_ratio = None, 0.0
            for i in cands:
                ratio = bounded_similarity(want, self._canon_text(i))
                if ratio > best_ratio:
                    best, best_ratio = i, ratio
            if best is not None and best_ratio >= self.fuzzy_threshold:
                chosen, how = best, "fuzzy"
        if chosen is None and self.mode == "sequence" and cands:
            chosen, how = cands[0], "sequence"
        entry: Dict[str, Any] = {"n": len(self.log), "tool": tool, "arguments": arguments, "agent": agent}
        if chosen is None:
            known = any(r["tool"] == tool for r in self.records)
            if not known:
                reason = "tool %r is not recorded in the cassette" % tool
                kind = "UNMOCKED_CALL"
            elif not cands:
                reason = "all recorded calls of %r are already consumed (extra call)" % tool
                kind = "UNMOCKED_CALL"
            else:
                reason = "no recorded call of %r matches these arguments" % tool
                kind = "CACHE_MISS"
            entry.update({"status": "miss", "miss_kind": kind, "reason": reason, "result": None,
                          "nearest": self._nearest(tool, arguments)})
            self.log.append(entry)
            return dict(entry, hit=False)
        rec = self.records[chosen]
        self.consumed[chosen] = True
        args_match = rec["args_hash"] == strict_h or rec["args_canonical_hash"] == canon_h
        entry.update({"status": "hit" if args_match else "hit_args_differ", "matched_by": how,
                      "call_index": rec["call_index"], "step_index": rec["step_index"],
                      "args_match": args_match, "result": rec["result"],
                      "result_recorded": rec["result_recorded"], "is_error": rec["is_error"]})
        if not args_match:
            entry["recorded_arguments"] = rec["arguments"]
        self.log.append(entry)
        return dict(entry, hit=True)

    def _canon_text(self, i: int) -> str:
        """Canonical argument text of record i, normalized once and cached."""
        cached = self._canon_cache.get(i)
        if cached is None:
            cached = canonical_json(normalize_volatile(self.records[i]["arguments"]))
            self._canon_cache[i] = cached
        return cached

    def _char_counts(self, i: int) -> Dict[str, int]:
        cached = self._count_cache.get(i)
        if cached is None:
            cached = _char_counts(self._canon_text(i))
            self._count_cache[i] = cached
        return cached

    def _nearest(self, tool: str, arguments: Any) -> Optional[Dict[str, Any]]:
        want = canonical_json(normalize_volatile(arguments))
        want_counts = _char_counts(want)
        best, best_i, ratio = None, None, -1.0
        for i, r in enumerate(self.records):
            if r["tool"] != tool:
                continue
            x = _multiset_ratio(want_counts, len(want), self._char_counts(i), len(self._canon_text(i)))
            if x > ratio:
                best, best_i, ratio = r, i, x
        if best is None:
            return None
        return {"call_index": best["call_index"], "arguments": best["arguments"], "similarity": round(ratio, 4)}

    def call_or_raise(self, tool: str, arguments: Any = None) -> Any:
        res = self.call(tool, arguments)
        if not res["hit"]:
            raise CacheMiss(res)
        return res["result"]

    def next_llm(self) -> Optional[Dict[str, Any]]:
        if self.llm_cursor >= len(self.llm):
            return None
        r = self.llm[self.llm_cursor]
        self.llm_cursor += 1
        return copy.deepcopy(r)

    def replay_all(self, calls: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Replay the cassette's own recorded calls (default) or a candidate call list."""
        self.reset()
        source: List[Dict[str, Any]] = self.records if calls is None else calls
        results = []
        for c in source:
            results.append(self.call(str(c.get("tool")), c.get("arguments", c.get("args", {})), c.get("agent")))
        hits = sum(1 for r in results if r["hit"])
        unverified = 0
        for r in results:
            if r["hit"] and not r.get("result_recorded", True):
                r["status"] = "unverified"
                unverified += 1
        exact_results = 0
        if calls is None:
            for r, rec in zip(results, self.records):
                if r["hit"] and r.get("result_recorded", True) and r.get("call_index") == rec["call_index"] and r.get("result") == rec["result"]:
                    exact_results += 1
        return {
            "mode": self.mode,
            "calls": len(results),
            "hits": hits,
            "misses": len(results) - hits,
            "args_differ": sum(1 for r in results if r["status"] == "hit_args_differ"),
            "hit_rate": round(hits / len(results), 6) if results else 1.0,
            "exact_result_matches": exact_results if calls is None else None,
            "unverified": unverified,
            "unconsumed": len(self.unconsumed()),
            "llm_responses": len(self.llm),
            "events": results,
        }


def replay_cassette(path_or_cassette: Any, mode: str = "canonical",
                    calls: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    cassette = path_or_cassette if isinstance(path_or_cassette, dict) else load_cassette(path_or_cassette)
    return CassetteReplayer(cassette, mode=mode).replay_all(calls)




