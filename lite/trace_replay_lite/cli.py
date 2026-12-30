"""trace-replay command line interface (free Lite edition)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .trace_ingest import (_atomic_write_text, __version__, FORMATS, IngestError, Redactor, dumps_cassette, ingest, load_cassette, set_ignore_rules,
                          validate_cassette, validate_file, write_cassette)
from .replay_engine import MATCH_MODES, CassetteReplayer, interactions
from . import trace_diff

EXIT_OK = 0

UPGRADE = ("TraceReplay Lite is free and MIT licensed. Team features (MCP server, mock replay server, trace forking, "
           "replay history, SARIF, PR comments, GitHub Actions template and CI reporting): "
           "https://meitzcraft7.gumroad.com/l/pqxldu")
PAID_COMMANDS = {
    "serve": "the mock replay server",
    "fork": "trace forking",
    "history": "replay history",
    "mcp": "the MCP server",
}
PAID_OPTIONS = {
    "--sarif-out": "SARIF output",
    "--comment-out": "PR comment output",
    "--existing-comment": "PR comment output",
    "--history-dir": "replay history",
}
EXIT_FAIL = 1
EXIT_ERROR = 2


def _redactor(a: argparse.Namespace) -> Optional[Redactor]:
    if getattr(a, "redact", False) or getattr(a, "redact_paths", False) or getattr(a, "redact_emails", False):
        return Redactor(secrets=True, paths=bool(getattr(a, "redact_paths", False)),
                        emails=bool(getattr(a, "redact_emails", False)))
    return None


def _emit(text: str, out: Optional[str]) -> None:
    if out:
        parent = os.path.dirname(os.path.abspath(out))
        os.makedirs(parent, exist_ok=True)
        _atomic_write_text(out, text)
    else:
        sys.stdout.write(text)


def _skipped_lines(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [w for w in (c.get("warnings") or []) if "invalid JSON line skipped" in str(w.get("message", ""))]


def _apply_ignore(a: argparse.Namespace) -> Optional[int]:
    fields = list(getattr(a, "ignore_field", None) or [])
    patterns = list(getattr(a, "ignore_pattern", None) or [])
    try:
        if getattr(a, "ignore_file", None):
            f_fields, f_patterns = _load_ignore_file(a.ignore_file)
            fields += f_fields
            patterns += f_patterns
        set_ignore_rules(fields, patterns)
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        print("trace-replay: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    return None


def _missing_result_warnings(cassette: Dict[str, Any], label: str) -> List[Dict[str, Any]]:
    out = []
    for it in interactions(cassette):
        if not it.get("result_recorded"):
            out.append({"kind": "missing_result", "trace": label, "call_index": it.get("call_index"),
                        "tool": it.get("tool"), "message": "no recorded result for %s call %s" % (it.get("tool"), it.get("call_index"))})
    return out


def _load_ignore_file(path: str):
    """Read ignore rules from a text file (one key or glob per line, '#' comments) or a JSON list,
    or a JSON object with "fields"/"keys" and "patterns"/"globs". Returns (fields, patterns)."""
    if not os.path.isfile(path):
        raise ValueError("--ignore-file %s: not a readable file" % path)
    if os.path.getsize(path) > 1024 * 1024:
        raise ValueError("--ignore-file %s: larger than 1 MiB" % path)
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    fields, patterns = [], []
    stripped = text.strip()
    if stripped[:1] in ("[", "{"):
        try:
            data = json.loads(stripped)
        except (ValueError, RecursionError):
            raise ValueError("--ignore-file %s: invalid JSON" % path)
        if isinstance(data, dict):
            known = {"fields", "keys", "patterns", "globs"}
            if set(data) - known:
                raise ValueError("--ignore-file %s: unknown keys %s" % (path, ", ".join(sorted(set(data) - known))))
            for k in ("fields", "keys"):
                v = data.get(k, [])
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError("--ignore-file %s: %r must be a list of strings" % (path, k))
                fields.extend(v)
            for k in ("patterns", "globs"):
                v = data.get(k, [])
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError("--ignore-file %s: %r must be a list of strings" % (path, k))
                patterns.extend(v)
        elif isinstance(data, list) and all(isinstance(x, str) for x in data):
            entries = data
            for x in entries:
                (patterns if ("*" in x or "?" in x) else fields).append(x)
        else:
            raise ValueError("--ignore-file %s: expected a JSON list of strings or an object" % path)
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("glob:") or line.startswith("pattern:"):
                patterns.append(line.split(":", 1)[1].strip())
            elif line.startswith("field:") or line.startswith("key:"):
                fields.append(line.split(":", 1)[1].strip())
            elif "*" in line or "?" in line:
                patterns.append(line)
            else:
                fields.append(line)
    if any(not x for x in fields + patterns):
        raise ValueError("--ignore-file %s: empty key or pattern" % path)
    return fields, patterns


def _strict_inputs(a: argparse.Namespace, paths) -> Optional[int]:
    if not getattr(a, "strict", False):
        return None
    for path in paths:
        if not path or os.path.isdir(path):
            continue
        try:
            c = ingest(path)
        except (IngestError, OSError, ValueError):
            continue
        skipped = _skipped_lines(c)
        if skipped:
            print("trace-replay: error: --strict: %d JSONL line(s) skipped in %s (%s)" % (
                len(skipped), path, "; ".join(str(w.get("location")) for w in skipped[:3])), file=sys.stderr)
            return EXIT_ERROR
    return None


def cmd_record(a: argparse.Namespace) -> int:
    c = ingest(a.trace, fmt=a.format, redactor=_redactor(a))
    if not c["steps"] and c.get("warnings"):
        why = "; ".join(str(w.get("message", w)) for w in c["warnings"][:3])
        print("trace-replay: error: no trace steps could be read from %s (%s)" % (a.trace, why), file=sys.stderr)
        return EXIT_ERROR
    if getattr(a, "strict", False) and _skipped_lines(c):
        skipped = _skipped_lines(c)
        print("trace-replay: error: --strict: %d JSONL line(s) skipped in %s (%s)" % (
            len(skipped), a.trace, "; ".join(str(w.get("location")) for w in skipped[:3])), file=sys.stderr)
        return EXIT_ERROR
    if a.output:
        path = write_cassette(c, a.output)
        if a.json:
            print(json.dumps({"written": path, "cassette_id": c["cassette_id"], "source_format": c["source_format"],
                              "summary": c["summary"], "warnings": c["warnings"]}, indent=2, sort_keys=True))
        else:
            print("wrote %s (cassette %s, format %s, %d steps, %d tool calls, %d warnings)" % (
                path, c["cassette_id"][:12], c["source_format"], c["summary"]["steps"], c["summary"]["tool_calls"],
                len(c["warnings"])))
        for w in c["warnings"][:10]:
            if isinstance(w, dict):
                sys.stderr.write("trace-replay: warning: %s: %s\n" % (w.get("location", ""), w.get("message", "")))
            else:
                sys.stderr.write("trace-replay: warning: %s\n" % w)
    else:
        sys.stdout.write(dumps_cassette(c))
    return EXIT_OK


def _reject_unreadable(path: str) -> None:
    """Fail clearly when a file has no readable trace content (empty, malformed or non-UTF-8 input).

    Without this, such a file became an empty cassette and replay/diff reported a clean PASS.
    """
    if os.path.isdir(path):
        return
    c = ingest(path)
    summary = c.get("summary") or {}
    if c.get("warnings") and not summary.get("steps") and not summary.get("tool_calls"):
        w = c["warnings"][0]
        detail = w.get("message", "") if isinstance(w, dict) else str(w)
        raise IngestError("could not read any trace steps from %s (%s)" % (path, detail or "unreadable input"))


def cmd_replay(a: argparse.Namespace) -> int:
    bad = _apply_ignore(a)
    if bad is not None:
        return bad
    bad = _strict_inputs(a, [a.cassette, a.candidate])
    if bad is not None:
        return bad
    _reject_unreadable(a.cassette)
    if a.candidate:
        _reject_unreadable(a.candidate)
    golden = load_cassette(a.cassette)
    calls = None
    if a.candidate:
        calls = [{"tool": i["tool"], "arguments": i["arguments"], "agent": i["agent"]}
                 for i in interactions(load_cassette(a.candidate))]
    cand_cassette = load_cassette(a.candidate) if a.candidate else None
    res = CassetteReplayer(golden, mode=a.mode, fuzzy=a.fuzzy).replay_all(calls)
    warn = []
    for label, cc in ((a.cassette, golden), (a.candidate, cand_cassette)):
        if cc is None:
            continue
        for w in cc.get("warnings") or []:
            warn.append(dict(w, kind=w.get("kind") or ("skipped_line" if "invalid JSON line skipped" in str(w.get("message", "")) else "ingest"), trace=label))
        warn.extend(_missing_result_warnings(cc, label))
    res["warnings"] = warn
    if not a.verbose:
        res["events"] = [{k: v for k, v in e.items() if k not in ("result", "arguments")} for e in res["events"]]
    if a.json:
        print(json.dumps(trace_diff.safe_display_obj(res), indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print("replay (%s): %d/%d calls served, %d misses, %d hits with differing args, %d recorded calls left unconsumed" % (
            res["mode"], res["hits"], res["calls"], res["misses"], res["args_differ"], res["unconsumed"]))
        for e in res["events"]:
            if not e["hit"]:
                print(trace_diff.safe_display("  miss #%d %s: %s [%s]" % (e["n"], e["tool"], e["reason"], e["miss_kind"])))
            elif e.get("status") == "unverified":
                print(trace_diff.safe_display("  unverified #%d %s: the recorded result is missing" % (e["n"], e["tool"])))
        if res.get("unverified"):
            print("  %d call(s) unverified" % res["unverified"])
        for w in res.get("warnings") or []:
            print(trace_diff.safe_display("  warning [%s] %s: %s" % (w.get("kind", "ingest"), w.get("location", w.get("trace", "")), w.get("message", ""))))
    if a.fail_on_miss and res["misses"]:
        return EXIT_FAIL
    if getattr(a, "fail_on_unverified", False) and res.get("unverified"):
        print("trace-replay: %d call(s) unverified: the recorded result is missing" % res["unverified"], file=sys.stderr)
        return EXIT_FAIL
    return EXIT_OK


def _thresholds(a: argparse.Namespace) -> Dict[str, float]:
    out = {}
    for k in trace_diff.DEFAULT_THRESHOLDS:
        v = getattr(a, k, None)
        if v is not None:
            out[k] = v
    return out


def _pairs(a: argparse.Namespace) -> List[Any]:
    if a.pairs:
        pairs = []
        with open(a.pairs, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("\t") if "\t" in line else line.split()
                    if len(parts) != 2:
                        raise ValueError("pair lines must be 'golden candidate': %r" % line)
                    pairs.append((parts[0], parts[1]))
        return pairs
    if not a.golden or not a.candidate:
        raise ValueError("diff needs GOLDEN and CANDIDATE (or --pairs FILE)")
    return [(a.golden, a.candidate)]


def cmd_diff(a: argparse.Namespace) -> int:
    bad = _apply_ignore(a)
    if bad is not None:
        return bad
    try:
        strict_paths = [p for pair in _pairs(a) for p in pair]
    except (ValueError, OSError):
        strict_paths = []
    bad = _strict_inputs(a, strict_paths)
    if bad is not None:
        return bad
    diffs = []
    diff_warnings: List[List[Dict[str, Any]]] = []
    for g, c in _pairs(a):
        _reject_unreadable(g)
        _reject_unreadable(c)
        d = trace_diff.diff_cassettes(g, c, thresholds=_thresholds(a), check_results=not a.ignore_results,
                                     replay_mode=a.mode, fail_on=a.fail_on or None, golden_label=g, candidate_label=c)
        diffs.append(d)
        warn = []
        for label in (g, c):
            try:
                cc = load_cassette(label)
            except Exception:
                continue
            for w in cc.get("warnings") or []:
                warn.append(dict(w, kind=w.get("kind") or ("skipped_line" if "invalid JSON line skipped" in str(w.get("message", "")) else "ingest"), trace=label))
            warn.extend(_missing_result_warnings(cc, label))
        diff_warnings.append(warn)
        d["warnings"] = warn
    if a.json_out:
        _emit(trace_diff.dumps(diffs[0] if len(diffs) == 1 else diffs), a.json_out)
    md = trace_diff.safe_display(trace_diff.render_markdown_multi(diffs))
    if a.json:
        print(trace_diff.dumps(diffs[0] if len(diffs) == 1 else diffs), end="")
    else:
        sys.stdout.write(md)
    if a.no_fail:
        return EXIT_OK
    return EXIT_FAIL if any(d["verdict"] == "FAIL" for d in diffs) else EXIT_OK


def cmd_validate(a: argparse.Namespace) -> int:
    results = []
    for p in a.paths:
        if os.path.isdir(p):
            p = os.path.join(p, "trace-replay.cassette.json")
        results.append(dict(validate_file(p), path=p))
    if a.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2, sort_keys=True))
    else:
        for r in results:
            print("%s: %s%s" % (r["path"], "valid" if r["valid"] else "INVALID",
                                "" if r["valid"] else " - " + "; ".join(r["errors"])))
    return EXIT_OK if all(r["valid"] for r in results) else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="trace-replay",
                                 description="Local-first deterministic agent-trace recorder, cassette replay, and behavioral diff.")
    ap.add_argument("--version", action="version", version="trace-replay " + __version__ + " (lite)")
    ap.epilog = UPGRADE
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("record", help="normalize a trace into a deterministic cassette")
    p.add_argument("trace")
    p.add_argument("-o", "--output", help="cassette path (default: stdout)")
    p.add_argument("--format", choices=list(FORMATS))
    p.add_argument("--redact", action="store_true", help="redact secrets")
    p.add_argument("--redact-paths", action="store_true", help="redact secrets and home-directory user names")
    p.add_argument("--redact-emails", action="store_true", help="redact secrets and email addresses")
    p.add_argument("--strict", action="store_true", help="exit 2 if any JSONL line is skipped")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_record)
    p = sub.add_parser("import", help="alias of record")
    p.add_argument("trace")
    p.add_argument("-o", "--output")
    p.add_argument("--format", choices=list(FORMATS))
    p.add_argument("--redact", action="store_true")
    p.add_argument("--redact-paths", action="store_true")
    p.add_argument("--redact-emails", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 2 if any JSONL line is skipped")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("replay", help="replay a cassette offline from recorded tool results")
    p.add_argument("cassette")
    p.add_argument("--candidate", help="replay this trace's tool calls against the cassette instead of its own")
    p.add_argument("--mode", choices=list(MATCH_MODES), default="canonical")
    p.add_argument("--fuzzy", action="store_true", help="allow similarity-based argument matching")
    p.add_argument("--fail-on-miss", action="store_true")
    p.add_argument("--fail-on-unverified", action="store_true",
                   help="exit 1 if a served call has no recorded result")
    p.add_argument("--ignore-field", action="append", metavar="KEY", help="ignore this argument key when matching")
    p.add_argument("--ignore-pattern", action="append", metavar="GLOB",
                   help="ignore argument keys matching this literal or glob (* and ?), max 128 chars")
    p.add_argument("--ignore-file", metavar="PATH",
                   help="file of ignored argument keys and globs (text lines or JSON)")
    p.add_argument("--verbose", action="store_true", help="include results and arguments in JSON events")
    p.add_argument("--json", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 2 if any JSONL line in an input is skipped")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("diff", help="diff a candidate run against a golden cassette (exit 1 on regression)")
    p.add_argument("golden", nargs="?")
    p.add_argument("candidate", nargs="?")
    p.add_argument("--pairs", help="file of 'golden<TAB>candidate' pairs")
    p.add_argument("--mode", choices=list(MATCH_MODES), default="canonical")
    p.add_argument("--ignore-results", action="store_true")
    p.add_argument("--fail-on", action="append", choices=list(trace_diff.REGRESSION_TYPES) + ["TOOL_RESULT_DRIFT"],
                   help="only these finding types fail the gate (repeatable)")
    for k, v in sorted(trace_diff.DEFAULT_THRESHOLDS.items()):
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=float, help="default %s" % v)
    p.add_argument("--json", action="store_true")
    p.add_argument("--ignore-field", action="append", metavar="KEY", help="ignore this argument key when comparing")
    p.add_argument("--ignore-pattern", action="append", metavar="GLOB",
                   help="ignore argument keys matching this literal or glob (* and ?), max 128 chars")
    p.add_argument("--ignore-file", metavar="PATH",
                   help="file of ignored argument keys and globs (text lines or JSON)")
    p.add_argument("--json-out")
    p.add_argument("--no-fail", action="store_true", help="always exit 0")
    p.add_argument("--strict", action="store_true", help="exit 2 if any JSONL line in an input is skipped")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("validate", help="validate cassette integrity")
    p.add_argument("paths", nargs="+")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("demo", help="record -> replay -> inject regression -> diff")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out-dir", default="")
    p.set_defaults(func=lambda a: __import__(__package__ + ".demo", fromlist=["x"]).run_demo(a.json, a.out_dir))

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in PAID_COMMANDS:
        print("'%s' (%s) is part of the paid TraceReplay edition: https://meitzcraft7.gumroad.com/l/pqxldu"
              % (args_list[0], PAID_COMMANDS[args_list[0]]), file=sys.stderr)
        return EXIT_ERROR
    for arg in args_list[1:]:
        opt = arg.split("=", 1)[0]
        if opt in PAID_OPTIONS:
            print("'%s' (%s) is part of the paid TraceReplay edition: https://meitzcraft7.gumroad.com/l/pqxldu"
                  % (opt, PAID_OPTIONS[opt]), file=sys.stderr)
            return EXIT_ERROR
    ap = build_parser()
    a = ap.parse_args(args_list)
    if not getattr(a, "cmd", None):
        ap.print_help()
        return EXIT_ERROR
    try:
        return int(a.func(a))
    except RecursionError:
        print("trace-replay: error: input is nested too deeply to parse", file=sys.stderr)
        return EXIT_ERROR
    except RecursionError:
        print("trace-replay: error: input is nested too deeply to parse", file=sys.stderr)
        return EXIT_ERROR
    except (IngestError, FileNotFoundError, ValueError, OSError) as exc:
        print("trace-replay: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
