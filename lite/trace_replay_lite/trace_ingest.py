"""trace_ingest: multi-format agent-trace ingestion into the canonical TraceReplay cassette.

Supported inputs (auto-detected):
  - cassette            an existing trace-replay cassette (schema v1.0), re-canonicalized
  - open_swe_traces     nvidia/Open-SWE-Traces rows ({"messages": [...], "tools": [...]})
  - chat_messages       OpenAI-style chat logs with tool_calls / role=tool (JSON or JSONL)
  - anthropic_messages  Anthropic Messages API logs (tool_use / tool_result blocks)
  - sweagent_traj       SWE-agent .traj files ({"trajectory": [{"action", "observation"}]})
  - openhands_events    OpenHands event streams (action / observation pairs)
  - framework_jsonl     LangGraph / CrewAI / AutoGen style event or message JSONL
  - mcp_jsonrpc         MCP JSON-RPC logs (tools/call requests and responses)
  - generic_steps       generic step JSONL ({"tool", "args", "result"} per line)

Malformed input never raises from ingest(): problems are collected as warnings.
Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

__version__ = "1.0.2"

SCHEMA = "trace-replay.cassette"
SCHEMA_VERSION = "1.0"
CASSETTE_FILENAME = "trace-replay.cassette.json"

FORMATS = (
    "cassette", "open_swe_traces", "chat_messages", "anthropic_messages", "sweagent_traj",
    "openhands_events", "framework_jsonl", "mcp_jsonrpc", "generic_steps",
)

CHARS_PER_TOKEN = 4  # documented heuristic, used only when a trace reports no usage

TERMINAL_TOOLS = {"finish", "submit", "final_answer", "done", "task_complete", "end_task"}
HANDOFF_RE = re.compile(r"^(?:transfer_to_|handoff_to_|delegate_to_|hand_off_to_|send_to_agent_?)(.+)$", re.I)
HANDOFF_NAMES = {"handoff", "transfer", "delegate", "transfer_to_agent", "ask_agent", "send_message_to_agent"}


class IngestError(ValueError):
    """Raised for inputs that cannot be read at all (missing file, unknown forced format)."""


_NONFINITE_SEEN = [0]


def _finite(obj: Any) -> Any:
    """Replace NaN/Infinity floats (accepted by Python's JSON parser but not valid JSON)
    with the strings "NaN", "Infinity" and "-Infinity" so written output is strict JSON."""
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        _NONFINITE_SEEN[0] += 1
        return "NaN" if obj != obj else ("Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, UTF-8 preserved."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def pretty_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, default=str) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_value(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
VOLATILE_PATTERNS: List[Tuple[str, "re.Pattern[str]", str]] = [
    ("uuid", re.compile(_UUID), "<UUID>"),
    ("iso_timestamp", re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?\b"), "<TIMESTAMP>"),
    ("clock_time", re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9})?\b"), "<TIME>"),
    ("temp_path", re.compile(
        r"(?:/private)?(?:/var/folders/[A-Za-z0-9_+-]+/[A-Za-z0-9_+-]+/T|/tmp|/var/tmp|/dev/shm)"
        r"/(?:pytest-of-[^/\s'\"]+|pytest-\d+|tmp[A-Za-z0-9_.-]{4,}|[A-Za-z0-9_.-]*[A-Za-z0-9_-]{6,})"), "<TMP>"),
    ("windows_temp", re.compile(r"[A-Za-z]:\\+(?:Users\\+[^\\\s]+\\+)?AppData\\+Local\\+Temp\\+[^\\\s'\"]+", re.I),
     "<TMP>"),
    ("epoch_ms", re.compile(r"(?<![\d.])1[5-9]\d{11}(?![\d.])"), "<EPOCH_MS>"),
    ("epoch_s", re.compile(r"(?<![\d.])1[5-9]\d{8}(?![\d.])"), "<EPOCH>"),
    ("object_address", re.compile(r"\b0x[0-9a-fA-F]{6,16}\b"), "<ADDR>"),
]

VOLATILE_KEYS = {
    "timestamp", "time", "ts", "created", "created_at", "updated_at", "started_at", "finished_at",
    "request_id", "requestid", "trace_id", "span_id", "run_id", "session_id", "nonce", "uuid",
    "tool_call_id", "call_id", "x-request-id",
    # Claude Code adds a free-text "description" label to Bash calls; it is not executed.
    "description",
}


# A generated temporary *directory* (tmpXXXXXXXX/) directly under a temp root is volatile:
# the same scratch file may be written as /tmp/repro.py in one run and
# /tmp/tmp1a2b3c4d/repro.py in another. Drop such directory segments first so the
# existing temp-path rule below sees the same path in both runs.
_GENERATED_TMP_DIR_RE = re.compile(
    r"(?P<root>(?:/private)?(?:/var/folders/[A-Za-z0-9_+-]+/[A-Za-z0-9_+-]+/T|/tmp|/var/tmp|/dev/shm)/)"
    r"(?:tmp[A-Za-z0-9_.-]{4,}/)+")


def normalize_volatile_text(text: str) -> str:
    if "tmp" in text:
        text = _GENERATED_TMP_DIR_RE.sub(lambda m: m.group("root"), text)
    for _name, pat, repl in VOLATILE_PATTERNS:
        text = pat.sub(repl, text)
    return text


# --- user-configured volatile fields (--ignore-field / --ignore-pattern) -------------
# Patterns are literals or simple globs ('*' and '?' only). They are matched with a
# linear two-pointer glob matcher, never compiled as regular expressions, so no
# pattern can cause catastrophic backtracking. Length and count are capped.
IGNORE_PATTERN_MAX_LEN = 128
IGNORE_PATTERN_MAX_COUNT = 64
_IGNORE_FIELDS: set = set()
_IGNORE_PATTERNS: List[str] = []


def glob_match(pattern: str, text: str) -> bool:
    """Match *text* against a glob with '*' and '?'. Iterative, O(len(pattern)*len(text))."""
    p = t = 0
    star = -1
    mark = 0
    while t < len(text):
        if p < len(pattern) and (pattern[p] == "?" or pattern[p] == text[t]):
            p += 1
            t += 1
        elif p < len(pattern) and pattern[p] == "*":
            star = p
            mark = t
            p += 1
        elif star >= 0:
            p = star + 1
            mark += 1
            t = mark
        else:
            return False
    while p < len(pattern) and pattern[p] == "*":
        p += 1
    return p == len(pattern)


def set_ignore_rules(fields: Any = (), patterns: Any = ()) -> None:
    """Configure argument keys that are ignored when comparing tool calls."""
    fields = list(fields or [])
    patterns = list(patterns or [])
    if len(patterns) > IGNORE_PATTERN_MAX_COUNT:
        raise ValueError("too many --ignore-pattern values (max %d)" % IGNORE_PATTERN_MAX_COUNT)
    for pat in patterns:
        if not isinstance(pat, str) or not pat:
            raise ValueError("--ignore-pattern must be a non-empty glob")
        if len(pat) > IGNORE_PATTERN_MAX_LEN:
            raise ValueError("--ignore-pattern longer than %d characters" % IGNORE_PATTERN_MAX_LEN)
    _IGNORE_FIELDS.clear()
    _IGNORE_FIELDS.update(f for f in fields if isinstance(f, str))
    _IGNORE_PATTERNS[:] = patterns


def ignore_rules_active() -> bool:
    return bool(_IGNORE_FIELDS or _IGNORE_PATTERNS)


def key_ignored(key: Any) -> bool:
    if not isinstance(key, str) or not (_IGNORE_FIELDS or _IGNORE_PATTERNS):
        return False
    if key in _IGNORE_FIELDS:
        return True
    return any(glob_match(p, key) for p in _IGNORE_PATTERNS)


def normalize_volatile(value: Any, drop_volatile_keys: bool = True) -> Any:
    """Copy of *value* with volatile timestamps/UUIDs/temp paths/epochs replaced.

    Dict keys that are themselves volatile identifiers (timestamp, request_id, ...) are
    dropped when drop_volatile_keys is true, because their values carry no semantics.
    """
    if isinstance(value, int) and not isinstance(value, bool) and 1_500_000_000 <= value < 2_000_000_000:
        return "<EPOCH>"
    if isinstance(value, int) and not isinstance(value, bool) and 1_500_000_000_000 <= value < 2_000_000_000_000:
        return "<EPOCH_MS>"
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "[") and len(stripped) > 1:
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                return canonical_json(normalize_volatile(parsed, drop_volatile_keys))
        return normalize_volatile_text(value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if drop_volatile_keys and isinstance(k, str) and k.lower() in VOLATILE_KEYS:
                continue
            if key_ignored(k):
                continue
            out[k] = normalize_volatile(v, drop_volatile_keys)
        return out
    if isinstance(value, list):
        return [normalize_volatile(v, drop_volatile_keys) for v in value]
    return value


SECRET_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    ("assignment", re.compile(
        r"(?i)\b((?:api[_-]?key|apikey|secret|password|passwd|token|access[_-]?key)\b\s*[:=]\s*['\"]?)"
        r"([^\s'\",;]{6,})")),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HOME_PATH_RE = re.compile(r"(?:/Users/|/home/)([^/\s'\":]+)")
WIN_HOME_RE = re.compile(r"([A-Za-z]:\\+Users\\+)([^\\\s'\"]+)")


class Redactor:
    """Stable redaction: the same secret always maps to the same placeholder, so
    equality comparisons between cassettes survive redaction."""

    def __init__(self, secrets: bool = True, paths: bool = False, emails: bool = False,
                 salt: str = "trace-replay", extra_patterns: Optional[Iterable[str]] = None) -> None:
        self.secrets = secrets
        self.paths = paths
        self.emails = emails
        self.salt = salt
        self.extra = [re.compile(p) for p in (extra_patterns or [])]
        self.counts: Dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return self.secrets or self.paths or self.emails or bool(self.extra)

    def _tag(self, kind: str, value: str) -> str:
        self.counts[kind] = self.counts.get(kind, 0) + 1
        digest = sha256_text(self.salt + "\x00" + value)[:10]
        return "[REDACTED:%s:%s]" % (kind, digest)

    def text(self, s: str) -> str:
        if not isinstance(s, str) or not s:
            return s
        if self.secrets:
            for kind, pat in SECRET_PATTERNS:
                if kind == "assignment":
                    s = pat.sub(lambda m: m.group(1) + self._tag(kind, m.group(2)), s)
                elif kind == "bearer":
                    s = pat.sub(lambda m: "Bearer " + self._tag(kind, m.group(0)), s)
                else:
                    s = pat.sub(lambda m, k=kind: self._tag(k, m.group(0)), s)
        for pat in self.extra:
            s = pat.sub(lambda m: self._tag("custom", m.group(0)), s)
        if self.emails:
            s = EMAIL_RE.sub(lambda m: self._tag("email", m.group(0)), s)
        if self.paths:
            s = HOME_PATH_RE.sub(lambda m: m.group(0)[:m.group(0).index(m.group(1))] + self._tag("user", m.group(1)), s)
            s = WIN_HOME_RE.sub(lambda m: m.group(1) + self._tag("user", m.group(2)), s)
        return s

    def value(self, v: Any) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, dict):
            return {k: self.value(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self.value(x) for x in v]
        return v


def read_text(path: str) -> str:
    if not os.path.isfile(path):
        raise IngestError("file not found: %s" % path)
    with open(path, "rb") as fh:
        data = fh.read()
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.decode("utf-8", errors="replace")


def load_json_or_jsonl(text: str, warnings: List[Dict[str, str]], location: str = "input") -> Any:
    """Parse a JSON document, or fall back to JSON Lines (returning a list)."""
    stripped = text.strip()
    if not stripped:
        warnings.append({"location": location, "message": "empty input"})
        return []
    try:
        return json.loads(stripped)
    except RecursionError:
        raise
    except ValueError:
        pass
    rows = []
    for n, line in enumerate(stripped.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (ValueError, RecursionError) as exc:
            warnings.append({"location": "%s:line %d" % (location, n), "message": "invalid JSON line skipped: %s" % exc})
    return rows


def content_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block and block.get("type") in (None, "text", "output_text", "input_text"):
                    parts.append(content_text(block.get("text")))
                elif block.get("type") in ("thinking", "reasoning"):
                    parts.append(content_text(block.get("thinking") or block.get("text")))
                elif block.get("type") == "tool_result":
                    parts.append(content_text(block.get("content")))
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
                else:
                    parts.append(canonical_json(block))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if "text" in value:
            return content_text(value["text"])
        return canonical_json(value)
    return str(value)


def parse_arguments(raw: Any, warnings: List[Dict[str, str]], location: str) -> Any:
    if raw is None:
        return {}
    if isinstance(raw, (dict, list)):
        before = _NONFINITE_SEEN[0]
        raw = _finite(raw)
        if _NONFINITE_SEEN[0] != before:
            warnings.append({"location": location, "kind": "nonfinite_sanitized",
                             "message": "%d NaN/Infinity value(s) in tool arguments replaced by strings" % (_NONFINITE_SEEN[0] - before)})
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            before = _NONFINITE_SEEN[0]
            parsed = _finite(parsed)
            if _NONFINITE_SEEN[0] != before:
                warnings.append({"location": location, "kind": "nonfinite_sanitized",
                                 "message": "%d NaN/Infinity value(s) in tool arguments replaced by strings" % (_NONFINITE_SEEN[0] - before)})
            return parsed
        except (ValueError, RecursionError):
            warnings.append({"location": location, "message": "tool arguments are not valid JSON; kept as raw string"})
            return {"_raw": raw}
    return {"_raw": raw}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def usage_of(msg: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    u = msg.get("usage") or msg.get("token_usage")
    if not isinstance(u, dict):
        extra = msg.get("extra")
        if isinstance(extra, dict):
            u = extra.get("response", {}).get("usage") if isinstance(extra.get("response"), dict) else None
    if not isinstance(u, dict):
        return None
    tin = u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
    tout = u.get("completion_tokens", u.get("output_tokens", 0)) or 0
    try:
        return int(tin), int(tout)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# intermediate event model
# ---------------------------------------------------------------------------
# An event is a dict:
#   kind: system | user | llm | tool_call | handoff | final
#   agent, role, text, reasoning
#   tool, arguments, call_id            (tool_call / handoff)
#   result, result_recorded, is_error   (tool_call)
#   tokens_in, tokens_out, tokens_estimated, duration_ms
#   handoff_to

def _ev(kind: str, **kw: Any) -> Dict[str, Any]:
    e: Dict[str, Any] = {"kind": kind, "agent": kw.pop("agent", "agent"), "role": kw.pop("role", "assistant")}
    e.update(kw)
    return e


def _is_handoff(tool: Optional[str]) -> Optional[str]:
    if not tool:
        return None
    m = HANDOFF_RE.match(tool)
    if m:
        return m.group(1)
    if tool.lower() in HANDOFF_NAMES:
        return ""
    return None


def _agent_of(msg: Dict[str, Any], default: str = "agent") -> str:
    for key in ("agent", "sender", "name", "source"):
        v = msg.get(key)
        if isinstance(v, str) and v and v not in ("user", "assistant", "system", "tool"):
            return v
    return default


# ---------------------------------------------------------------------------
# format detection
# ---------------------------------------------------------------------------

def _looks_anthropic(messages: List[Any]) -> bool:
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result"):
                    return True
    return False


def detect_format(obj: Any) -> str:
    if isinstance(obj, dict):
        if obj.get("schema") == SCHEMA and isinstance(obj.get("steps"), list):
            return "cassette"
        if isinstance(obj.get("messages"), list):
            msgs = obj["messages"]
            if _looks_anthropic(msgs):
                return "anthropic_messages"
            if "trajectory_id" in obj or "instance_id" in obj or "tools" in obj:
                return "open_swe_traces"
            return "chat_messages"
        if isinstance(obj.get("trajectory"), list):
            return "sweagent_traj"
        hist = obj.get("history")
        if isinstance(hist, list) and hist and isinstance(hist[0], dict) and ("action" in hist[0] or "observation" in hist[0]):
            return "sweagent_traj"
        if isinstance(obj.get("events"), list):
            return _detect_list_format(obj["events"])
        if obj.get("jsonrpc") == "2.0" or ("method" in obj and "role" not in obj):
            return "mcp_jsonrpc"
        return "generic_steps"
    if isinstance(obj, list):
        return _detect_list_format(obj)
    return "generic_steps"


def _detect_list_format(items: List[Any]) -> str:
    dicts = [x for x in items if isinstance(x, dict)]
    if not dicts:
        return "generic_steps"
    if any(x.get("schema") == SCHEMA for x in dicts):
        return "cassette"
    if any(x.get("jsonrpc") == "2.0" or ("method" in x and "role" not in x) for x in dicts):
        return "mcp_jsonrpc"
    if any(isinstance(x.get("message"), dict) and ("direction" in x or "server" in x) for x in dicts):
        return "mcp_jsonrpc"
    if any("observation" in x and "action" in x for x in dicts):
        return "sweagent_traj"
    if any(("action" in x or "observation" in x) and "role" not in x and ("source" in x or "id" in x) for x in dicts):
        return "openhands_events"
    if any(x.get("type") in ("tool_call", "tool_result", "llm", "handoff", "ai", "human") and "role" not in x for x in dicts):
        return "framework_jsonl"
    if any(x.get("event") in ("tool_call", "tool_result", "llm_call", "llm_response", "handoff", "agent_start", "on_tool_start", "on_tool_end") for x in dicts):
        return "framework_jsonl"
    if _looks_anthropic(dicts):
        return "anthropic_messages"
    if any("role" in x for x in dicts):
        if any(("sender" in x or "recipient" in x or "agent" in x) for x in dicts):
            return "framework_jsonl"
        return "chat_messages"
    return "generic_steps"


# ---------------------------------------------------------------------------
# chat-style messages (OpenAI tool_calls, Open-SWE-Traces, AutoGen chat)
# ---------------------------------------------------------------------------

def _tool_calls_of(msg: Dict[str, Any], warnings: List[Dict[str, str]], loc: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    raw = msg.get("tool_calls")
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, list):
        for j, tc in enumerate(raw):
            tloc = "%s.tool_calls[%d]" % (loc, j)
            if not isinstance(tc, dict):
                warnings.append({"location": tloc, "message": "tool call is not an object; skipped"})
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name") or tc.get("name")
            if not isinstance(name, str) or not name:
                warnings.append({"location": tloc, "message": "tool call without a name; skipped"})
                continue
            args = fn.get("arguments", fn.get("args", tc.get("arguments", tc.get("args"))))
            calls.append({"name": name, "arguments": parse_arguments(args, warnings, tloc),
                          "call_id": tc.get("id") if isinstance(tc.get("id"), str) else None})
    fc = msg.get("function_call")
    if isinstance(fc, dict) and isinstance(fc.get("name"), str):
        calls.append({"name": fc["name"], "arguments": parse_arguments(fc.get("arguments"), warnings, loc + ".function_call"),
                      "call_id": None})
    return calls


def parse_chat_messages(messages: List[Any], warnings: List[Dict[str, str]],
                        default_agent: str = "agent") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []  # tool_call events awaiting results, in order
    by_id: Dict[str, Dict[str, Any]] = {}
    info: Dict[str, Any] = {"final_text": None}
    last_agent = default_agent

    def attach(result_text: str, call_id: Optional[str], is_error: Optional[bool], loc: str) -> None:
        target = None
        if call_id and call_id in by_id and not by_id[call_id].get("result_recorded"):
            target = by_id[call_id]
            if target in pending:
                pending.remove(target)
        elif pending:
            target = pending.pop(0)
        if target is None:
            warnings.append({"location": loc, "message": "tool result without a matching tool call; kept as observation"})
            events.append(_ev("user", role="tool", agent=last_agent, text=result_text))
            return
        target["result"] = result_text
        target["result_recorded"] = True
        if is_error is not None:
            target["is_error"] = bool(is_error)

    for i, msg in enumerate(messages):
        loc = "messages[%d]" % i
        if not isinstance(msg, dict):
            warnings.append({"location": loc, "message": "message is not an object; skipped"})
            continue
        role = msg.get("role")
        if role is None and msg.get("type") in ("human", "ai", "system", "tool", "function"):
            role = {"human": "user", "ai": "assistant", "function": "tool"}.get(msg["type"], msg["type"])
        if not isinstance(role, str):
            warnings.append({"location": loc, "message": "message without role; skipped"})
            continue
        agent = _agent_of(msg, last_agent if role in ("assistant", "tool") else default_agent)
        text = content_text(msg.get("content"))
        if role == "system":
            events.append(_ev("system", role="system", agent=agent, text=text))
            continue
        if role in ("user", "human"):
            # AutoGen group chat: a user proxy relaying to agents keeps sender names
            events.append(_ev("user", role="user", agent=agent, text=text))
            recipient = msg.get("recipient")
            if isinstance(recipient, str) and recipient and agent != default_agent and recipient != agent:
                events.append(_ev("handoff", role="user", agent=agent, tool="send", arguments={}, handoff_to=recipient,
                                  result=None, result_recorded=False, is_error=False, text=text))
            continue
        if role in ("tool", "function"):
            cid = msg.get("tool_call_id")
            attach(text, cid if isinstance(cid, str) else None, msg.get("is_error") if "is_error" in msg else None, loc)
            continue
        if role != "assistant":
            warnings.append({"location": loc, "message": "unknown role %r treated as assistant" % role})
        last_agent = agent
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = content_text(reasoning)
        calls = _tool_calls_of(msg, warnings, loc)
        usage = usage_of(msg)
        llm = _ev("llm", role="assistant", agent=agent, text=text, reasoning=reasoning,
                  tool_calls=[c["name"] for c in calls], finish_reason=msg.get("finish_reason") or msg.get("stop_reason"))
        if usage:
            llm["tokens_in"], llm["tokens_out"], llm["tokens_estimated"] = usage[0], usage[1], False
        else:
            llm["tokens_in"] = 0
            llm["tokens_out"] = estimate_tokens(text + reasoning + "".join(canonical_json(c["arguments"]) + c["name"] for c in calls))
            llm["tokens_estimated"] = True
        events.append(llm)
        recipient = msg.get("recipient")
        if isinstance(recipient, str) and recipient and recipient != agent and not calls:
            events.append(_ev("handoff", role="assistant", agent=agent, tool="send", arguments={}, handoff_to=recipient,
                              result=None, result_recorded=False, is_error=False, text=text))
        for c in calls:
            target = _is_handoff(c["name"])
            ev = _ev("tool_call", role="assistant", agent=agent, tool=c["name"], arguments=c["arguments"],
                     call_id=c["call_id"], result=None, result_recorded=False, is_error=False)
            if target is not None:
                ev["kind"] = "handoff"
                if not target and isinstance(c["arguments"], dict):
                    target = str(c["arguments"].get("agent") or c["arguments"].get("to") or c["arguments"].get("recipient") or "")
                ev["handoff_to"] = target
            events.append(ev)
            pending.append(ev)
            if c["call_id"]:
                by_id[c["call_id"]] = ev
        if not calls and text:
            info["final_text"] = text
    return events, info


# ---------------------------------------------------------------------------
# Anthropic Messages API (tool_use / tool_result content blocks)
# ---------------------------------------------------------------------------

def parse_anthropic_messages(messages: List[Any], warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    pending: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    for i, msg in enumerate(messages):
        loc = "messages[%d]" % i
        if not isinstance(msg, dict):
            warnings.append({"location": loc, "message": "message is not an object; skipped"})
            continue
        role = msg.get("role", "user")
        content = msg.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content_text(content)}]
        if role == "system":
            events.append(_ev("system", role="system", text=content_text(content)))
            continue
        if role == "assistant":
            texts, reasoning, calls = [], [], []
            for b in blocks:
                if not isinstance(b, dict):
                    texts.append(content_text(b))
                    continue
                bt = b.get("type")
                if bt == "tool_use":
                    calls.append(b)
                elif bt in ("thinking", "reasoning"):
                    reasoning.append(content_text(b.get("thinking") or b.get("text")))
                elif bt in (None, "text"):
                    texts.append(content_text(b.get("text")))
            text = "\n".join(t for t in texts if t)
            usage = usage_of(msg)
            llm = _ev("llm", role="assistant", text=text, reasoning="\n".join(reasoning),
                      tool_calls=[c.get("name") for c in calls], finish_reason=msg.get("stop_reason"))
            if usage:
                llm["tokens_in"], llm["tokens_out"], llm["tokens_estimated"] = usage[0], usage[1], False
            else:
                llm["tokens_in"] = 0
                llm["tokens_out"] = estimate_tokens(text + "".join(reasoning))
                llm["tokens_estimated"] = True
            events.append(llm)
            for j, c in enumerate(calls):
                name = c.get("name")
                if not isinstance(name, str):
                    warnings.append({"location": "%s.tool_use[%d]" % (loc, j), "message": "tool_use without name; skipped"})
                    continue
                args = c.get("input", {})
                if not isinstance(args, (dict, list)):
                    args = parse_arguments(args, warnings, loc)
                ev = _ev("tool_call", tool=name, arguments=args, call_id=c.get("id"), result=None,
                         result_recorded=False, is_error=False)
                target = _is_handoff(name)
                if target is not None:
                    ev["kind"] = "handoff"
                    ev["handoff_to"] = target or (str(args.get("agent") or args.get("to") or "") if isinstance(args, dict) else "")
                events.append(ev)
                pending.append(ev)
                if isinstance(c.get("id"), str):
                    by_id[c["id"]] = ev
            if not calls and text:
                info["final_text"] = text
            continue
        # user role: may carry tool_result blocks and/or plain text
        plain = []
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                cid = b.get("tool_use_id")
                target_ev = None
                if isinstance(cid, str) and cid in by_id and not by_id[cid].get("result_recorded"):
                    target_ev = by_id[cid]
                    if target_ev in pending:
                        pending.remove(target_ev)
                elif pending:
                    target_ev = pending.pop(0)
                rtext = content_text(b.get("content"))
                if target_ev is None:
                    warnings.append({"location": loc, "message": "tool_result without matching tool_use; kept as observation"})
                    plain.append(rtext)
                    continue
                target_ev["result"] = rtext
                target_ev["result_recorded"] = True
                target_ev["is_error"] = bool(b.get("is_error", False))
            else:
                t = content_text(b if not isinstance(b, dict) else b.get("text", b))
                if t:
                    plain.append(t)
        if plain:
            events.append(_ev("user", role="user", text="\n".join(plain)))
    return events, info


# ---------------------------------------------------------------------------
# SWE-agent .traj and OpenHands event streams
# ---------------------------------------------------------------------------

_SWE_CMD_RE = re.compile(r"^\s*([^\s]+)")


def parse_sweagent_traj(obj: Any, warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    traj = obj.get("trajectory", obj.get("history")) if isinstance(obj, dict) else obj
    events: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    if not isinstance(traj, list):
        warnings.append({"location": "trajectory", "message": "trajectory is not a list"})
        return events, info
    for i, step in enumerate(traj):
        loc = "trajectory[%d]" % i
        if not isinstance(step, dict):
            warnings.append({"location": loc, "message": "trajectory step is not an object; skipped"})
            continue
        thought = content_text(step.get("thought") or step.get("response"))
        action = step.get("action")
        observation = step.get("observation")
        if thought:
            events.append(_ev("llm", text=thought, reasoning="", tool_calls=[]))
        if action not in (None, ""):
            if isinstance(action, dict):
                name = str(action.get("name") or action.get("tool") or "action")
                args = action.get("arguments", action.get("args", {}))
            else:
                atext = content_text(action)
                m = _SWE_CMD_RE.match(atext)
                name = m.group(1) if m else "action"
                args = {"command": atext}
            recorded = observation is not None
            events.append(_ev("tool_call", tool=name, arguments=args, call_id=None,
                              result=content_text(observation) if recorded else None,
                              result_recorded=recorded, is_error=False))
        elif observation not in (None, ""):
            events.append(_ev("user", role="tool", text=content_text(observation)))
    return events, info


def parse_openhands_events(items: List[Any], warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    pending: Dict[Any, Dict[str, Any]] = {}
    order: List[Dict[str, Any]] = []
    for i, e in enumerate(items):
        loc = "events[%d]" % i
        if not isinstance(e, dict):
            warnings.append({"location": loc, "message": "event is not an object; skipped"})
            continue
        source = e.get("source")
        if "action" in e and e.get("action") not in (None, ""):
            action = str(e.get("action"))
            args = e.get("args") if isinstance(e.get("args"), (dict, list)) else {}
            message = content_text(e.get("message"))
            if source == "user" or action in ("system",):
                events.append(_ev("system" if action == "system" else "user", role="user", text=message or canonical_json(args)))
                continue
            if action == "message":
                events.append(_ev("llm", text=message, reasoning="", tool_calls=[]))
                if message:
                    info["final_text"] = message
                continue
            if message:
                events.append(_ev("llm", text=message, reasoning="", tool_calls=[]))
            kind = "tool_call"
            ev = _ev(kind, tool=action, arguments=args, call_id=e.get("id"), result=None, result_recorded=False, is_error=False)
            if action == "finish":
                ev["kind"] = "tool_call"
                outputs = args.get("outputs") if isinstance(args, dict) else None
                if outputs:
                    info["final_text"] = content_text(outputs)
            events.append(ev)
            order.append(ev)
            if e.get("id") is not None:
                pending[e.get("id")] = ev
            continue
        if "observation" in e:
            obs = content_text(e.get("content") if e.get("content") is not None else e.get("message"))
            cause = e.get("cause")
            target = pending.pop(cause, None) if cause is not None else None
            if target is None:
                for ev in order:
                    if not ev.get("result_recorded"):
                        target = ev
                        break
            if target is None:
                if source == "user":
                    events.append(_ev("user", role="user", text=obs))
                else:
                    warnings.append({"location": loc, "message": "observation without matching action; kept as observation"})
                    events.append(_ev("user", role="tool", text=obs))
                continue
            target["result"] = obs
            target["result_recorded"] = True
            extras = e.get("extras")
            if isinstance(extras, dict) and extras.get("error"):
                target["is_error"] = True
            continue
    return events, info


# ---------------------------------------------------------------------------
# framework JSONL: LangGraph / CrewAI / AutoGen events
# ---------------------------------------------------------------------------

def parse_framework_jsonl(items: List[Any], warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dicts = [x for x in items if isinstance(x, dict)]
    if dicts and all("role" in x or x.get("type") in ("human", "ai", "system", "tool") for x in dicts) \
            and not any("event" in x for x in dicts):
        return parse_chat_messages(items, warnings)
    events: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    open_calls: Dict[Any, Dict[str, Any]] = {}
    order: List[Dict[str, Any]] = []
    for i, e in enumerate(items):
        loc = "events[%d]" % i
        if not isinstance(e, dict):
            warnings.append({"location": loc, "message": "event is not an object; skipped"})
            continue
        et = e.get("event") or e.get("type") or e.get("kind")
        agent = _agent_of(e, str(e.get("node") or e.get("agent") or "agent"))
        if et in ("on_tool_start", "tool_start", "tool_call", "tool"):
            name = e.get("name") or e.get("tool") or e.get("tool_name")
            if not isinstance(name, str):
                warnings.append({"location": loc, "message": "tool event without a tool name; skipped"})
                continue
            args = e.get("input", e.get("args", e.get("arguments", e.get("tool_input", {}))))
            args = parse_arguments(args, warnings, loc) if not isinstance(args, (dict, list)) else args
            has_result = any(k in e for k in ("result", "output", "tool_output"))
            ev = _ev("tool_call", agent=agent, tool=name, arguments=args, call_id=e.get("run_id") or e.get("id"),
                     result=content_text(e.get("result", e.get("output", e.get("tool_output")))) if has_result else None,
                     result_recorded=has_result, is_error=bool(e.get("is_error", False)))
            target = _is_handoff(name)
            if target is not None or et == "handoff":
                ev["kind"] = "handoff"
                ev["handoff_to"] = target or str(e.get("to") or e.get("target") or "")
            dur = e.get("duration_ms")
            if isinstance(dur, (int, float)):
                ev["duration_ms"] = float(dur)
            events.append(ev)
            order.append(ev)
            key = e.get("run_id") or e.get("id") or e.get("call_id")
            if key is not None and not has_result:
                open_calls[key] = ev
            continue
        if et in ("on_tool_end", "tool_end", "tool_result"):
            key = e.get("run_id") or e.get("id") or e.get("call_id")
            target_ev = open_calls.pop(key, None) if key is not None else None
            if target_ev is None:
                for ev in order:
                    if not ev.get("result_recorded"):
                        target_ev = ev
                        break
            res = content_text(e.get("output", e.get("result", e.get("tool_output", e.get("content")))))
            if target_ev is None:
                name = e.get("name") or e.get("tool")
                if isinstance(name, str):
                    events.append(_ev("tool_call", agent=agent, tool=name, arguments=e.get("input", {}), call_id=key,
                                      result=res, result_recorded=True, is_error=bool(e.get("is_error", False))))
                else:
                    warnings.append({"location": loc, "message": "tool result without matching call; kept as observation"})
                    events.append(_ev("user", role="tool", agent=agent, text=res))
                continue
            target_ev["result"] = res
            target_ev["result_recorded"] = True
            if e.get("is_error") or e.get("error"):
                target_ev["is_error"] = True
            continue
        if et in ("handoff", "agent_handoff"):
            events.append(_ev("handoff", agent=agent, tool="handoff", arguments={}, call_id=None,
                              handoff_to=str(e.get("to") or e.get("target") or e.get("recipient") or ""),
                              result=None, result_recorded=False, is_error=False, text=content_text(e.get("content"))))
            continue
        if et in ("on_chat_model_end", "on_llm_end", "llm_response", "llm", "ai", "assistant", "llm_call", "on_llm_start", "message"):
            out = e.get("output", e.get("content", e.get("text", e.get("response"))))
            if isinstance(out, dict) and "generations" in out:
                try:
                    out = out["generations"][0][0].get("text", "")
                except (IndexError, KeyError, TypeError, AttributeError):
                    out = canonical_json(out)
            text = content_text(out)
            if et == "on_llm_start":
                continue
            llm = _ev("llm", agent=agent, text=text, reasoning="", tool_calls=[])
            usage = usage_of(e)
            if usage:
                llm["tokens_in"], llm["tokens_out"], llm["tokens_estimated"] = usage[0], usage[1], False
            else:
                llm["tokens_in"], llm["tokens_out"], llm["tokens_estimated"] = 0, estimate_tokens(text), True
            events.append(llm)
            if text:
                info["final_text"] = text
            continue
        if et in ("human", "user", "input", "agent_start", "task_start"):
            events.append(_ev("user", role="user", agent=agent, text=content_text(e.get("content", e.get("input", e.get("text"))))))
            continue
        if et in ("system",):
            events.append(_ev("system", role="system", text=content_text(e.get("content"))))
            continue
        if "tool" in e or "tool_name" in e:
            sub, _ = parse_generic_steps([e], warnings)
            events.extend(sub)
            continue
        warnings.append({"location": loc, "message": "unrecognized event type %r; skipped" % (et,)})
    return events, info


# ---------------------------------------------------------------------------
# MCP JSON-RPC logs
# ---------------------------------------------------------------------------

def _mcp_payload(x: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    if isinstance(x.get("message"), dict):
        return x["message"], x.get("direction") if isinstance(x.get("direction"), str) else None
    return x, x.get("direction") if isinstance(x.get("direction"), str) else None


def parse_mcp_jsonrpc(items: List[Any], warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    requests: Dict[str, Dict[str, Any]] = {}
    for i, raw in enumerate(items):
        loc = "log[%d]" % i
        if not isinstance(raw, dict):
            warnings.append({"location": loc, "message": "log entry is not an object; skipped"})
            continue
        msg, _direction = _mcp_payload(raw)
        method = msg.get("method")
        mid = msg.get("id")
        key = canonical_json(mid) if mid is not None else None
        if method == "tools/call":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            name = params.get("name")
            if not isinstance(name, str):
                warnings.append({"location": loc, "message": "tools/call without params.name; skipped"})
                continue
            args = params.get("arguments", {})
            if not isinstance(args, (dict, list)):
                args = parse_arguments(args, warnings, loc)
            ev = _ev("tool_call", tool=name, arguments=args, call_id=str(mid) if mid is not None else None,
                     result=None, result_recorded=False, is_error=False, agent=str(raw.get("client") or "agent"))
            events.append(ev)
            if key is not None:
                requests[key] = ev
            continue
        if method is not None:
            continue  # initialize, tools/list, notifications: not replayable tool interactions
        if ("result" in msg or "error" in msg) and key is not None and key in requests:
            ev = requests.pop(key)
            if "error" in msg:
                err = msg["error"]
                ev["result"] = content_text(err.get("message")) if isinstance(err, dict) else content_text(err)
                ev["is_error"] = True
            else:
                res = msg.get("result")
                if isinstance(res, dict) and isinstance(res.get("content"), (list, str)):
                    ev["result"] = content_text(res["content"])
                    ev["is_error"] = bool(res.get("isError", False))
                else:
                    ev["result"] = res if isinstance(res, str) else content_text(res)
            ev["result_recorded"] = True
    return events, info


# ---------------------------------------------------------------------------
# generic step JSONL
# ---------------------------------------------------------------------------

def parse_generic_steps(items: List[Any], warnings: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"final_text": None}
    for i, s in enumerate(items):
        loc = "steps[%d]" % i
        if not isinstance(s, dict):
            warnings.append({"location": loc, "message": "step is not an object; skipped"})
            continue
        tool = s.get("tool", s.get("tool_name", s.get("action")))
        kind = s.get("kind") or s.get("type")
        agent = _agent_of(s)
        if isinstance(tool, str) and tool:
            args = s.get("args", s.get("arguments", s.get("tool_args", s.get("input", {}))))
            if not isinstance(args, (dict, list)):
                args = parse_arguments(args, warnings, loc)
            has_result = any(k in s and s.get(k) is not None for k in ("result", "output", "tool_result", "observation"))
            res = s.get("result", s.get("output", s.get("tool_result", s.get("observation"))))
            ev = _ev("tool_call", agent=agent, tool=tool, arguments=args, call_id=s.get("call_id") or s.get("id"),
                     result=content_text(res) if has_result else None, result_recorded=has_result,
                     is_error=bool(s.get("is_error", s.get("error", False))) if not isinstance(s.get("error"), str) else True)
            target = _is_handoff(tool) if not s.get("handoff_to") else str(s.get("handoff_to"))
            if target is not None or kind == "handoff" or s.get("handoff_to"):
                ev["kind"] = "handoff"
                ev["handoff_to"] = str(s.get("handoff_to") or target or "")
            for k_src, k_dst in (("duration_ms", "duration_ms"), ("tokens", "tokens_out")):
                if isinstance(s.get(k_src), (int, float)):
                    ev[k_dst] = s[k_src]
            events.append(ev)
            continue
        text = content_text(s.get("content", s.get("text", s.get("message", s.get("response")))))
        role = s.get("role", "assistant")
        if kind in ("user", "human") or role == "user":
            events.append(_ev("user", role="user", agent=agent, text=text))
        elif kind == "system" or role == "system":
            events.append(_ev("system", role="system", text=text))
        elif kind == "handoff" or s.get("handoff_to"):
            events.append(_ev("handoff", agent=agent, tool="handoff", arguments={}, handoff_to=str(s.get("handoff_to") or s.get("to") or ""),
                              result=None, result_recorded=False, is_error=False, text=text))
        else:
            llm = _ev("llm", agent=agent, text=text, reasoning="", tool_calls=[])
            if isinstance(s.get("tokens"), (int, float)):
                llm["tokens_in"], llm["tokens_out"], llm["tokens_estimated"] = 0, int(s["tokens"]), False
            events.append(llm)
            if text:
                info["final_text"] = text
    return events, info


# ---------------------------------------------------------------------------
# cassette assembly
# ---------------------------------------------------------------------------

STEP_KINDS = ("system", "user", "llm", "tool_call", "handoff", "final")


def _blob_put(blobs: Dict[str, str], text: Optional[str], threshold: int) -> Optional[str]:
    if text is None:
        return None
    if len(text) < threshold:
        return None
    h = sha256_text(text)
    blobs[h] = text
    return h



def _clean_tool_name(name: str) -> str:
    """Tool name with ANSI escapes, control characters and bidi controls removed."""
    import re as _re
    return _re.sub("[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", name)

def build_cassette(events: List[Dict[str, Any]], source_format: str, metadata: Optional[Dict[str, Any]] = None,
                   outcome: Optional[Dict[str, Any]] = None, warnings: Optional[List[Dict[str, str]]] = None,
                   redactor: Optional[Redactor] = None, blob_threshold: int = 512,
                   info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    metadata = dict(metadata or {})
    warnings = list(warnings or [])
    info = info or {}
    blobs: Dict[str, str] = {}
    steps: List[Dict[str, Any]] = []
    red = redactor if redactor is not None and redactor.enabled else None

    def R(v: Any) -> Any:
        return red.value(v) if red is not None else v

    call_index = 0
    for ev in events:
        kind = ev["kind"]
        step: Dict[str, Any] = {"index": len(steps), "kind": kind, "agent": str(ev.get("agent") or "agent"),
                                "role": str(ev.get("role") or "assistant")}
        if kind in ("system", "user", "llm", "final"):
            text = R(ev.get("text") or "")
            ref = _blob_put(blobs, text, blob_threshold)
            if ref:
                step["text_ref"] = ref
            else:
                step["text"] = text
            if kind == "llm":
                reasoning = R(ev.get("reasoning") or "")
                if reasoning:
                    rref = _blob_put(blobs, reasoning, blob_threshold)
                    if rref:
                        step["reasoning_ref"] = rref
                    else:
                        step["reasoning"] = reasoning
                step["tool_calls"] = list(ev.get("tool_calls") or [])
                if ev.get("finish_reason") is not None:
                    step["finish_reason"] = ev.get("finish_reason")
                step["tokens_in"] = int(ev.get("tokens_in") or 0)
                step["tokens_out"] = int(ev.get("tokens_out") or 0)
                step["tokens_estimated"] = bool(ev.get("tokens_estimated", True))
        if kind in ("tool_call", "handoff"):
            tool = ev.get("tool")
            args = R(ev.get("arguments", {}))
            step["call_index"] = call_index
            call_index += 1
            step["tool"] = str(tool) if tool is not None else "handoff"
            _disp = _clean_tool_name(step["tool"])
            if _disp != step["tool"]:
                step["display_name"] = _disp
            step["arguments"] = args
            step["args_hash"] = hash_value(args)
            step["args_canonical_hash"] = hash_value(normalize_volatile(args))
            if ev.get("call_id") is not None:
                step["call_id"] = str(ev.get("call_id"))
            if kind == "handoff":
                step["handoff_to"] = str(ev.get("handoff_to") or "")
                if ev.get("text"):
                    step["text"] = R(ev.get("text"))
            recorded = bool(ev.get("result_recorded"))
            step["result_recorded"] = recorded
            if recorded:
                result = R(ev.get("result") if ev.get("result") is not None else "")
                step["result_hash"] = sha256_text(result)
                ref = _blob_put(blobs, result, blob_threshold)
                if ref:
                    step["result_ref"] = ref
                else:
                    step["result"] = result
            step["is_error"] = bool(ev.get("is_error", False))
            if isinstance(ev.get("duration_ms"), (int, float)):
                step["duration_ms"] = float(ev["duration_ms"])
            if isinstance(ev.get("tokens_out"), (int, float)) and kind == "tool_call" and "tokens_out" not in step:
                step["tokens_out"] = int(ev["tokens_out"])
        steps.append(step)

    calls = [s for s in steps if s["kind"] in ("tool_call", "handoff")]
    llm_steps = [s for s in steps if s["kind"] == "llm"]
    tokens_in = sum(int(s.get("tokens_in") or 0) for s in llm_steps)
    tokens_out = sum(int(s.get("tokens_out") or 0) for s in llm_steps)
    estimated = any(s.get("tokens_estimated") for s in llm_steps) if llm_steps else True
    durations = [s["duration_ms"] for s in steps if isinstance(s.get("duration_ms"), (int, float))]

    out_outcome: Dict[str, Any] = {"status": "unknown", "final_text": "", "terminal_tool": None}
    if outcome:
        out_outcome.update(outcome)
    final_text = out_outcome.get("final_text") or info.get("final_text") or ""
    # terminal tool (finish/submit) marks completion; its arguments may carry the final answer
    terminal = None
    for s in reversed(calls):
        if s["tool"].lower() in TERMINAL_TOOLS:
            terminal = s["tool"]
            if not final_text and isinstance(s.get("arguments"), dict):
                for k in ("message", "final_thought", "answer", "output", "result"):
                    if isinstance(s["arguments"].get(k), str) and s["arguments"][k]:
                        final_text = s["arguments"][k]
                        break
            break
    if not final_text:
        for s in reversed(steps):
            if s["kind"] == "llm":
                final_text = step_text(s, blobs)
                break
    out_outcome["terminal_tool"] = terminal
    out_outcome["final_text"] = R(final_text)
    if out_outcome.get("status") not in ("success", "failure", "unknown"):
        out_outcome["status"] = "unknown"

    summary = {
        "steps": len(steps),
        "llm_turns": len(llm_steps),
        "tool_calls": len(calls),
        "tool_results_recorded": sum(1 for s in calls if s.get("result_recorded")),
        "handoffs": sum(1 for s in steps if s["kind"] == "handoff"),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_total": tokens_in + tokens_out,
        "tokens_estimated": estimated,
        "duration_ms": round(sum(durations), 3) if durations else None,
        "tools": sorted({s["tool"] for s in calls}),
        "agents": sorted({s["agent"] for s in steps}),
    }
    cassette: Dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "generator": "trace-replay " + __version__,
        "source_format": source_format,
        "metadata": R(metadata),
        "outcome": out_outcome,
        "summary": summary,
        "steps": steps,
        "blobs": blobs,
        "warnings": warnings,
        "redaction": {"applied": red is not None,
                      "secrets": bool(red.secrets) if red else False,
                      "paths": bool(red.paths) if red else False,
                      "emails": bool(red.emails) if red else False,
                      "replacements": dict(sorted(red.counts.items())) if red else {}},
    }
    cassette["cassette_id"] = cassette_digest(cassette)
    return cassette


def step_text(step: Dict[str, Any], blobs: Dict[str, str], field: str = "text") -> str:
    if field + "_ref" in step:
        return blobs.get(step[field + "_ref"], "")
    v = step.get(field)
    return v if isinstance(v, str) else ""


def step_result(step: Dict[str, Any], blobs: Dict[str, str]) -> Optional[str]:
    if not step.get("result_recorded"):
        return None
    if "result_ref" in step:
        return blobs.get(step["result_ref"], "")
    v = step.get("result")
    return v if isinstance(v, str) else ("" if v is None else canonical_json(v))


def cassette_digest(cassette: Dict[str, Any]) -> str:
    body = {k: v for k, v in cassette.items() if k != "cassette_id"}
    return sha256_text(canonical_json(body))


def dumps_cassette(cassette: Dict[str, Any]) -> str:
    return pretty_json(_finite(cassette))


def write_cassette(cassette: Dict[str, Any], path: str) -> str:
    if os.path.isdir(path):
        path = os.path.join(path, CASSETTE_FILENAME)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    _atomic_write_text(path, dumps_cassette(cassette))
    return path


def _status_from_resolved(v: Any) -> str:
    if v is True or v == 1 or (isinstance(v, str) and v.lower() in ("true", "1", "resolved", "success", "passed", "pass")):
        return "success"
    if v is False or v == 0 or (isinstance(v, str) and v.lower() in ("false", "0", "unresolved", "failure", "failed", "fail")):
        return "failure"
    return "unknown"


def _outcome_from_obj(obj: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(obj, dict):
        return out
    for key in ("resolved", "success", "passed", "status", "outcome"):
        if key in obj and not isinstance(obj[key], (dict, list)):
            st = _status_from_resolved(obj[key])
            if st != "unknown":
                out["status"] = st
                break
    if isinstance(obj.get("outcome"), dict):
        o = obj["outcome"]
        if o.get("status") in ("success", "failure", "unknown"):
            out["status"] = o["status"]
    return out


def _metadata_from_obj(obj: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    if not isinstance(obj, dict):
        return meta
    for key in ("instance_id", "trajectory_id", "repo", "language", "license", "resolved", "hf_dataset_name", "model", "task"):
        if key in obj and not isinstance(obj[key], (dict, list)):
            meta[key] = obj[key]
    m = obj.get("metadata")
    if isinstance(m, dict):
        if isinstance(m.get("category"), str):
            meta["category"] = m["category"]
        tm = m.get("teacher_model")
        if isinstance(tm, dict) and isinstance(tm.get("name"), str):
            meta["model"] = tm["name"]
        elif isinstance(tm, str):
            meta["model"] = tm
    if isinstance(obj.get("tools"), list):
        names = []
        for t in obj["tools"]:
            try:
                td = json.loads(t) if isinstance(t, str) else t
            except (ValueError, RecursionError):
                continue
            if isinstance(td, dict):
                fn = td.get("function") if isinstance(td.get("function"), dict) else td
                if isinstance(fn.get("name"), str):
                    names.append(fn["name"])
        meta["declared_tools"] = sorted(names)
    return meta


def recanonicalize_cassette(obj: Dict[str, Any], redactor: Optional[Redactor] = None) -> Dict[str, Any]:
    """Re-derive hashes of an existing cassette from its content (used for round-trips)."""
    blobs = obj.get("blobs") if isinstance(obj.get("blobs"), dict) else {}
    events: List[Dict[str, Any]] = []
    for s in obj.get("steps", []):
        if not isinstance(s, dict):
            continue
        kind = s.get("kind")
        ev: Dict[str, Any] = {"kind": kind, "agent": s.get("agent", "agent"), "role": s.get("role", "assistant")}
        if kind in ("tool_call", "handoff"):
            ev.update({"tool": s.get("tool"), "arguments": s.get("arguments", {}), "call_id": s.get("call_id"),
                       "result": step_result(s, blobs), "result_recorded": bool(s.get("result_recorded")),
                       "is_error": bool(s.get("is_error", False))})
            if "handoff_to" in s:
                ev["handoff_to"] = s.get("handoff_to")
            if "text" in s:
                ev["text"] = s.get("text")
            if "duration_ms" in s:
                ev["duration_ms"] = s.get("duration_ms")
        else:
            ev["text"] = step_text(s, blobs)
            if kind == "llm":
                ev["reasoning"] = step_text(s, blobs, "reasoning")
                ev["tool_calls"] = s.get("tool_calls", [])
                ev["finish_reason"] = s.get("finish_reason")
                ev["tokens_in"] = s.get("tokens_in", 0)
                ev["tokens_out"] = s.get("tokens_out", 0)
                ev["tokens_estimated"] = s.get("tokens_estimated", True)
        events.append(ev)
    outcome = dict(obj.get("outcome") or {})
    threshold = 512
    # preserve blob threshold behaviour: reuse default
    red_prev = obj.get("redaction") or {}
    c = build_cassette(events, obj.get("source_format", "cassette"), metadata=obj.get("metadata") or {},
                       outcome={"status": outcome.get("status", "unknown"), "final_text": outcome.get("final_text", "")},
                       warnings=list(obj.get("warnings") or []), redactor=redactor, blob_threshold=threshold)
    if redactor is None and red_prev:
        c["redaction"] = red_prev
        c["cassette_id"] = cassette_digest(c)
    return c


def ingest_obj(obj: Any, fmt: Optional[str] = None, warnings: Optional[List[Dict[str, str]]] = None,
               redactor: Optional[Redactor] = None, source: Optional[str] = None,
               blob_threshold: int = 512) -> Dict[str, Any]:
    warnings = warnings if warnings is not None else []
    if fmt is not None and fmt not in FORMATS:
        raise IngestError("unknown format %r (choose from %s)" % (fmt, ", ".join(FORMATS)))
    detected = fmt or detect_format(obj)
    metadata: Dict[str, Any] = {}
    outcome: Dict[str, Any] = {}
    info: Dict[str, Any] = {}
    if detected == "cassette":
        if isinstance(obj, list):
            obj = next((x for x in obj if isinstance(x, dict) and x.get("schema") == SCHEMA), {})
        c = recanonicalize_cassette(obj, redactor)
        if warnings:
            c["warnings"] = list(c.get("warnings") or []) + warnings
            c["cassette_id"] = cassette_digest(c)
        return c
    if isinstance(obj, dict) and detected in ("open_swe_traces", "chat_messages", "anthropic_messages"):
        messages = obj.get("messages") or []
        metadata = _metadata_from_obj(obj)
        outcome = _outcome_from_obj(obj)
    elif isinstance(obj, dict) and detected == "sweagent_traj":
        messages = obj
        metadata = _metadata_from_obj(obj)
        outcome = _outcome_from_obj(obj)
        if isinstance(obj.get("info"), dict):
            outcome.update(_outcome_from_obj(obj["info"]))
            if isinstance(obj["info"].get("submission"), str):
                outcome["final_text"] = obj["info"]["submission"]
    elif isinstance(obj, dict) and isinstance(obj.get("events"), list):
        messages = obj["events"]
        metadata = _metadata_from_obj(obj)
        outcome = _outcome_from_obj(obj)
    elif isinstance(obj, dict) and detected == "generic_steps" and isinstance(obj.get("steps"), list):
        messages = obj["steps"]
        metadata = _metadata_from_obj(obj)
        outcome = _outcome_from_obj(obj)
    elif isinstance(obj, list):
        messages = obj
    elif isinstance(obj, dict):
        messages = [obj]
    else:
        warnings.append({"location": "input", "message": "input is neither an object nor a list"})
        messages = []
    if not isinstance(messages, list) and not (detected == "sweagent_traj" and isinstance(messages, dict)):
        warnings.append({"location": "input", "message": "messages/steps is not a list"})
        messages = []

    if detected in ("open_swe_traces", "chat_messages"):
        events, info = parse_chat_messages(messages, warnings)
    elif detected == "anthropic_messages":
        events, info = parse_anthropic_messages(messages, warnings)
    elif detected == "sweagent_traj":
        events, info = parse_sweagent_traj(messages, warnings)
    elif detected == "openhands_events":
        events, info = parse_openhands_events(messages, warnings)
    elif detected == "framework_jsonl":
        events, info = parse_framework_jsonl(messages, warnings)
    elif detected == "mcp_jsonrpc":
        events, info = parse_mcp_jsonrpc(messages, warnings)
    else:
        events, info = parse_generic_steps(messages, warnings)
    if source:
        metadata.setdefault("source", os.path.basename(source))
    return build_cassette(events, detected, metadata=metadata, outcome=outcome, warnings=warnings,
                          redactor=redactor, blob_threshold=blob_threshold, info=info)


def ingest_text(text: str, fmt: Optional[str] = None, redactor: Optional[Redactor] = None,
                source: Optional[str] = None, blob_threshold: int = 512) -> Dict[str, Any]:
    warnings: List[Dict[str, str]] = []
    obj = load_json_or_jsonl(text, warnings, source or "input")
    _NONFINITE_SEEN[0] = 0
    obj = _finite(obj)
    if _NONFINITE_SEEN[0]:
        warnings.append({"location": source or "input", "kind": "nonfinite_sanitized",
                         "message": "%d NaN/Infinity value(s) replaced by strings so the cassette is strict JSON" % _NONFINITE_SEEN[0]})
    return ingest_obj(obj, fmt=fmt, warnings=warnings, redactor=redactor, source=source, blob_threshold=blob_threshold)


def ingest(path: str, fmt: Optional[str] = None, redactor: Optional[Redactor] = None,
           blob_threshold: int = 512) -> Dict[str, Any]:
    return ingest_text(read_text(path), fmt=fmt, redactor=redactor, source=path, blob_threshold=blob_threshold)


_LOAD_CACHE: Dict[Any, Dict[str, Any]] = {}


def load_cassette(path: str) -> Dict[str, Any]:
    """Load a cassette file, or ingest any supported trace file into a cassette.

    Results are cached per process and keyed by path, size and modification time, so a
    command that reads the same trace several times (diff, warnings, strict checks)
    parses it once. Callers must treat the returned cassette as read-only."""
    if os.path.isdir(path):
        path = os.path.join(path, CASSETTE_FILENAME)
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, ignore_rules_active())
    except OSError:
        key = None
    if key is not None and key in _LOAD_CACHE:
        return _LOAD_CACHE[key]
    c = ingest(path)
    if key is not None:
        if len(_LOAD_CACHE) > 64:
            _LOAD_CACHE.clear()
        _LOAD_CACHE[key] = c
    return c


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_cassette(cassette: Any) -> Dict[str, Any]:
    errors: List[str] = []
    notes: List[str] = []
    if not isinstance(cassette, dict):
        return {"valid": False, "errors": ["cassette is not a JSON object"], "notes": []}
    if cassette.get("schema") != SCHEMA:
        errors.append("schema must be %r" % SCHEMA)
    if cassette.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported schema_version %r (expected %r)" % (cassette.get("schema_version"), SCHEMA_VERSION))
    steps = cassette.get("steps")
    blobs = cassette.get("blobs", {})
    if not isinstance(blobs, dict):
        errors.append("blobs must be an object")
        blobs = {}
    if not isinstance(steps, list):
        errors.append("steps must be a list")
        steps = []
    call_index = 0
    for i, s in enumerate(steps):
        if not isinstance(s, dict):
            errors.append("steps[%d] is not an object" % i)
            continue
        if s.get("index") != i:
            errors.append("steps[%d].index is %r" % (i, s.get("index")))
        kind = s.get("kind")
        if kind not in STEP_KINDS:
            errors.append("steps[%d].kind %r is invalid" % (i, kind))
            continue
        for ref_field in ("text_ref", "reasoning_ref", "result_ref"):
            if ref_field in s:
                ref = s[ref_field]
                if ref not in blobs:
                    errors.append("steps[%d].%s points to a missing blob" % (i, ref_field))
                elif sha256_text(blobs[ref]) != ref:
                    errors.append("blob %s does not match its content hash" % ref)
        if kind in ("tool_call", "handoff"):
            if s.get("call_index") != call_index:
                errors.append("steps[%d].call_index is %r, expected %d" % (i, s.get("call_index"), call_index))
            call_index += 1
            if not isinstance(s.get("tool"), str):
                errors.append("steps[%d].tool must be a string" % i)
            if s.get("args_hash") != hash_value(s.get("arguments", {})):
                errors.append("steps[%d].args_hash does not match arguments" % i)
            if s.get("args_canonical_hash") != hash_value(normalize_volatile(s.get("arguments", {}))):
                errors.append("steps[%d].args_canonical_hash does not match arguments" % i)
            if s.get("result_recorded"):
                res = step_result(s, blobs)
                if s.get("result_hash") != sha256_text(res or ""):
                    errors.append("steps[%d].result_hash does not match result" % i)
    for h, text in blobs.items():
        if not isinstance(text, str) or sha256_text(text) != h:
            errors.append("blob %s does not match its content hash" % h)
    expected = cassette_digest(cassette)
    if cassette.get("cassette_id") != expected:
        errors.append("cassette_id mismatch: stored %s, computed %s" % (cassette.get("cassette_id"), expected))
    if not steps:
        notes.append("cassette has no steps")
    return {"valid": not errors, "errors": errors, "notes": notes, "cassette_id": cassette.get("cassette_id"),
            "steps": len(steps), "tool_calls": call_index}


def validate_file(path: str) -> Dict[str, Any]:
    if os.path.isdir(path):
        path = os.path.join(path, CASSETTE_FILENAME)
    text = read_text(path)
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return {"valid": False, "errors": ["not valid JSON: %s" % exc], "notes": []}
    if not (isinstance(obj, dict) and obj.get("schema") == SCHEMA):
        return {"valid": False, "errors": ["file is not a trace-replay cassette (record it first)"], "notes": []}
    return validate_cassette(obj)


def _guard_output_path(path):
    """Refuse a relative output path that leaves the current directory, either through
    '..' or through a symlinked directory, so a hostile name cannot write outside the
    output directory. Absolute paths are an explicit choice by the caller and allowed."""
    p = os.fspath(path)
    if os.path.isabs(p):
        return
    root = os.path.realpath(os.getcwd())
    target = os.path.realpath(os.path.abspath(p))
    if target != root and not target.startswith(root + os.sep):
        raise OSError("output path %r resolves outside the current directory %r (use an absolute path to write elsewhere)" % (p, root))

def _atomic_write_text(path: str, text: str) -> None:
    """Write text to a temp file in the same directory, then os.replace it into place,
    so a failed write (disk full, I/O error, permission) never leaves a partial file.
    The temp file is removed on failure."""
    _guard_output_path(path)
    import tempfile
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".%s." % os.path.basename(path), suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            mode = os.stat(path).st_mode & 0o777
        except OSError:
            cur = os.umask(0)
            os.umask(cur)
            mode = 0o666 & ~cur
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
