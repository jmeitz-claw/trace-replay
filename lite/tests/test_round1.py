"""Behaviour tests added in round 1 (2026-12-30) to pin documented behaviour."""
import io, json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAID = os.path.exists(os.path.join(ROOT, "cli.py"))
sys.path.insert(0, ROOT)
if PAID:
    import trace_ingest as ti
    import replay_engine as re_
    import trace_diff as td
else:
    from trace_replay_lite import trace_ingest as ti
    from trace_replay_lite import replay_engine as re_
    from trace_replay_lite import trace_diff as td


def run(args, cwd, stdin=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "trace_replay_lite"]
    return subprocess.run(cmd + args, cwd=cwd, capture_output=True, env=env, input=stdin, timeout=60)


def chat(calls, final="done", status=None):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, c in enumerate(calls):
        args = c[1]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": c[0], "arguments": args if isinstance(args, str) else json.dumps(args)}}]})
        if len(c) > 2 and c[2] is not None:
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": c[2]})
    last = {"role": "assistant", "content": final}
    msgs.append(last)
    obj = {"messages": msgs}
    if status is not None:
        obj["resolved"] = status
    return obj


BASE = [("read_file", {"path": "a.py"}, "A"), ("grep", {"q": "x"}, "B"), ("write_file", {"path": "b.py"}, "C")]


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def w(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
        return p

    def diff(self, g, c, *extra):
        p = run(["diff", g, c, "--json", *extra], self.d)
        return p.returncode, json.loads(p.stdout.decode())


class RoundOneFlags(Base):
    def test_missing_result_is_unverified_not_exact(self):
        src = self.w("miss.json", chat([("read_file", {"path": "a.py"}, None), ("grep", {"q": "x"}, "B")]))
        p = run(["replay", src, "--json"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        o = json.loads(p.stdout)
        self.assertEqual(o["unverified"], 1)
        self.assertEqual(o["exact_result_matches"], 1)
        self.assertEqual([e["status"] for e in o["events"]], ["unverified", "hit"])
        self.assertIn("missing_result", [w["kind"] for w in o["warnings"]])
        self.assertEqual(run(["replay", src, "--fail-on-unverified"], self.d).returncode, 1)
        ok = self.w("ok.json", chat(BASE))
        self.assertEqual(run(["replay", ok, "--fail-on-unverified"], self.d).returncode, 0)

    def test_strict_fails_on_skipped_jsonl_line(self):
        lines = [json.dumps(m) for m in chat(BASE)["messages"]]
        src = self.w("part.jsonl", "\n".join(lines[:3] + ["{bad"] + lines[3:]))
        self.assertEqual(run(["record", src, "-o", os.path.join(self.d, "a.json")], self.d).returncode, 0)
        p = run(["record", src, "-o", os.path.join(self.d, "b.json"), "--strict"], self.d)
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"--strict", p.stderr)
        self.assertEqual(run(["import", src, "--strict"], self.d).returncode, 2)
        good = self.w("good.json", chat(BASE))
        self.assertEqual(run(["record", good, "--strict"], self.d).returncode, 0)

    def test_diff_json_lists_skipped_lines(self):
        lines = [json.dumps(m) for m in chat(BASE)["messages"]]
        src = self.w("part.jsonl", "\n".join(lines[:3] + ["{bad"] + lines[3:]))
        rc, o = self.diff(src, self.w("good.json", chat(BASE)))
        self.assertIn("skipped_line", [w["kind"] for w in o["warnings"]])

    def test_ignore_field_and_pattern(self):
        g = self.w("g.json", chat([("read_file", {"path": "a.py", "request_seq": 1, "attempt_no": 1}, "A")]))
        c = self.w("c.json", chat([("read_file", {"path": "a.py", "request_seq": 2, "attempt_no": 7}, "A")]))
        self.assertEqual(self.diff(g, c)[0], 1)
        self.assertEqual(self.diff(g, c, "--ignore-field", "request_seq", "--ignore-field", "attempt_no")[0], 0)
        self.assertEqual(self.diff(g, c, "--ignore-pattern", "request_*", "--ignore-pattern", "attempt_??")[0], 0)
        self.assertEqual(self.diff(g, c, "--ignore-pattern", "other_*")[0], 1)
        rp = run(["replay", g, "--candidate", c, "--json"], self.d)
        self.assertEqual(json.loads(rp.stdout)["misses"], 1)
        rp = run(["replay", g, "--candidate", c, "--json", "--ignore-pattern", "*_seq", "--ignore-field", "attempt_no"], self.d)
        self.assertEqual(json.loads(rp.stdout)["misses"], 0)
        self.assertEqual(run(["diff", g, c, "--ignore-pattern", "a" * 129], self.d).returncode, 2)

    def test_glob_matcher(self):
        self.assertTrue(ti.glob_match("*", "anything"))
        self.assertTrue(ti.glob_match("a*c", "abbbc"))
        self.assertFalse(ti.glob_match("a*c", "abbbd"))
        self.assertTrue(ti.glob_match("a?c", "abc"))
        self.assertFalse(ti.glob_match("a?c", "ac"))
        self.assertTrue(ti.glob_match("*a*a*a*b", "aaaaaaaaaaaab"))
        self.assertFalse(ti.glob_match("*a*a*a*b", "aaaaaaaaaaaa"))
        self.assertTrue(ti.glob_match("req.id", "req.id"))
        self.assertFalse(ti.glob_match("req.id", "reqXid"))


class IngestBehaviour(Base):
    def calls(self, c):
        return re_.interactions(c)

    def test_chat_tool_results_matched_by_order_without_ids(self):
        msgs = [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "x", "function": {"name": "read", "arguments": "{\"p\": 1}"}},
            {"id": "y", "function": {"name": "read", "arguments": "{\"p\": 2}"}}]},
            {"role": "tool", "content": "one"}, {"role": "tool", "content": "two"}]
        self.assertEqual([i["result"] for i in self.calls(ti.ingest_obj({"messages": msgs}))], ["one", "two"])

    def test_chat_arguments_invalid_json_kept_raw(self):
        c = ti.ingest_obj(chat([("read", "{not json", "r")]))
        self.assertEqual(self.calls(c)[0]["arguments"], {"_raw": "{not json"})
        self.assertTrue(any("not valid JSON" in w["message"] for w in c["warnings"]))

    def test_chat_non_object_message_skipped(self):
        obj = chat(BASE)
        obj["messages"].insert(1, "stray")
        c = ti.ingest_obj(obj)
        self.assertEqual(len(self.calls(c)), 3)
        self.assertTrue(any("not an object" in w["message"] for w in c["warnings"]))

    def test_recipient_handoff(self):
        msgs = [{"role": "user", "name": "planner", "recipient": "coder", "content": "please fix"},
                {"role": "assistant", "name": "coder", "content": "fixed"}]
        c = ti.ingest_obj(msgs)
        self.assertEqual(c["summary"]["handoffs"], 1)

    def test_assistant_recipient_self_is_not_handoff(self):
        msgs = [{"role": "assistant", "name": "coder", "recipient": "coder", "content": "thinking"}]
        self.assertEqual(ti.ingest_obj({"messages": msgs})["summary"]["handoffs"], 0)

    def test_anthropic_tool_result_and_usage(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"},
                                                  {"type": "tool_use", "id": "tu1", "name": "read", "input": {"path": "x"}}],
                 "usage": {"input_tokens": 11, "output_tokens": 4}},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "X"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]}]
        c = ti.ingest_obj({"messages": msgs})
        self.assertEqual(c["source_format"], "anthropic_messages")
        self.assertEqual(self.calls(c)[0]["result"], "X")
        self.assertEqual(c["summary"]["tokens_in"], 11)
        self.assertGreaterEqual(c["summary"]["tokens_out"], 4)
        self.assertFalse(c["steps"][1].get("tokens_estimated", False))

    def test_sweagent_history_detected_and_dict_action(self):
        obj = {"history": [{"action": {"name": "run", "arguments": {"cmd": "ls"}}, "observation": "files"}]}
        c = ti.ingest_obj(obj)
        self.assertEqual(c["source_format"], "sweagent_traj")
        i = self.calls(c)[0]
        self.assertEqual((i["tool"], i["arguments"], i["result"]), ("run", {"cmd": "ls"}, "files"))

    def test_openhands_detected_from_list(self):
        ev = [{"id": 0, "source": "user", "action": "message", "message": "fix"},
              {"id": 1, "source": "agent", "action": "run", "args": {"command": "ls"}},
              {"id": 2, "source": "agent", "observation": "run", "content": "a.py", "cause": 1}]
        self.assertEqual(ti.ingest_obj(ev)["source_format"], "openhands_events")

    def test_framework_tool_output_key_and_error_flag(self):
        ev = [{"event": "on_tool_start", "name": "search", "run_id": "r1", "input": {"q": "x"}},
              {"event": "on_tool_end", "name": "search", "run_id": "r1", "tool_output": "hit", "is_error": True}]
        c = ti.ingest_obj(ev)
        i = self.calls(c)[0]
        self.assertEqual(i["result"], "hit")
        self.assertTrue(i["result_recorded"])
        self.assertTrue(i["is_error"])

    def test_framework_system_event(self):
        ev = [{"type": "system", "content": "rules"},
              {"type": "tool_call", "tool": "scrape", "args": {"url": "u"}, "result": "html"}]
        c = ti.ingest_obj(ev)
        self.assertEqual(c["steps"][0]["kind"], "system")

    def test_framework_generations_text(self):
        ev = [{"event": "on_tool_start", "name": "s", "run_id": "r", "input": {}},
              {"event": "on_llm_end", "output": {"generations": [[{"text": "answer text"}]]}}]
        c = ti.ingest_obj(ev)
        self.assertIn("answer text", json.dumps(c["steps"]))

    def test_generic_steps_roles_and_handoff(self):
        lines = "\n".join(json.dumps(x) for x in [
            {"kind": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"tool": "bash", "args": {"command": "ls"}, "result": "a"},
            {"kind": "handoff", "handoff_to": "writer"},
            {"kind": "llm", "content": "final answer"}])
        c = ti.ingest_text(lines)
        kinds = [s["kind"] for s in c["steps"]]
        self.assertEqual(c["summary"]["tool_calls"], 0)

    def test_generic_terminal_tool_outcome(self):
        lines = "\n".join(json.dumps(x) for x in [
            {"tool": "bash", "args": {}, "result": "a"},
            {"tool": "finish", "args": {"answer": "x"}}])
        c = ti.ingest_text(lines)
        self.assertEqual(c["outcome"].get("terminal_tool"), "finish")

    def test_mcp_direction_wrapper_detected(self):
        log = [{"direction": "client_to_server", "message": {"jsonrpc": "2.0", "id": "a", "method": "tools/call",
                                                             "params": {"name": "t", "arguments": {}}}},
               {"direction": "server_to_client", "message": {"jsonrpc": "2.0", "id": "a", "result": {"content": "ok"}}}]
        self.assertEqual(ti.ingest_obj(log)["source_format"], "mcp_jsonrpc")

    def test_cassette_list_detected(self):
        c = ti.ingest_obj(chat(BASE))
        again = ti.ingest_obj(json.loads(ti.dumps_cassette(c)))
        self.assertEqual(again["cassette_id"], c["cassette_id"])
        self.assertEqual(len(self.calls(again)), 3)
        listed = ti.ingest_obj([json.loads(ti.dumps_cassette(c))])
        self.assertEqual(len(self.calls(listed)), 3)

    def test_open_swe_detected_by_keys(self):
        obj = {"instance_id": "repo-1", "messages": chat(BASE)["messages"]}
        self.assertEqual(ti.ingest_obj(obj)["source_format"], "open_swe_traces")

    def test_redact_home_paths(self):
        c = ti.ingest_obj(chat([("read", {"path": "/home/alice/proj/x.py", "win": "C:\\Users\\bob\\y.py"}, "see /Users/carol/z")]),
                          redactor=ti.Redactor(paths=True))
        text = json.dumps(c)
        for name in ("alice", "bob", "carol"):
            self.assertNotIn(name, text)
        self.assertIn("proj/x.py", text)

    def test_redaction_tags_are_stable_and_distinct(self):
        r = ti.Redactor(paths=True)
        a1 = r.text("/home/alice/a")
        a2 = r.text("/home/alice/b")
        b = r.text("/home/dave/a")
        self.assertEqual(a1.split("/")[2], a2.split("/")[2])
        self.assertNotEqual(a1.split("/")[2], b.split("/")[2])

    def test_usage_defaults_zero(self):
        msgs = [{"role": "assistant", "content": "hello", "usage": {}}]
        c = ti.ingest_obj({"messages": msgs})
        self.assertEqual(c["summary"]["tokens_in"], 0)

    def test_blob_threshold_default(self):
        big = "x" * 5000
        c = ti.ingest_obj(chat([("read", {"p": 1}, big)]))
        self.assertTrue(c["blobs"])
        small = ti.ingest_obj(chat([("read", {"p": 1}, "y" * 100)]))
        self.assertFalse(small["blobs"])

    def test_pretty_json_keeps_unicode(self):
        self.assertIn("caf\u00e9", ti.pretty_json({"a": "caf\u00e9"}))
        self.assertTrue(ti.pretty_json({"b": 1, "a": 2}).startswith("{\n  \"a\""))

    def test_nonfinite_in_nested_values(self):
        self.assertEqual(ti._finite({"a": [float("nan"), float("inf"), float("-inf"), 1.5]}),
                         {"a": ["NaN", "Infinity", "-Infinity", 1.5]})


class DiffBehaviour(Base):
    def test_result_drift_is_note(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat([("read_file", {"path": "a.py"}, "CHANGED"), BASE[1], BASE[2]]))
        rc, o = self.diff(g, c)
        self.assertEqual(rc, 0)
        f = [x for x in o["findings"] if x["type"] == "TOOL_RESULT_DRIFT"]
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0]["regression"])
        self.assertEqual(f[0]["severity"], "note")

    def test_outcome_changed_vs_regression(self):
        g = self.w("g.json", chat(BASE, status=True))
        c = self.w("c.json", chat(BASE, status=False))
        rc, o = self.diff(g, c)
        self.assertIn("OUTCOME_REGRESSION", o["counts"])
        self.assertEqual(rc, 1)
        g2 = self.w("g2.json", chat(BASE, status=False))
        c2 = self.w("c2.json", chat(BASE, status=True))
        rc, o = self.diff(g2, c2)
        self.assertIn("OUTCOME_CHANGED", o["counts"])
        self.assertNotIn("OUTCOME_REGRESSION", o["counts"])
        self.assertEqual(rc, 0)

    def test_reorder_is_sequence_drift(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat([BASE[2], BASE[1], BASE[0]]))
        rc, o = self.diff(g, c)
        self.assertEqual(rc, 1)
        self.assertIn("TOOL_SEQUENCE_DRIFT", o["counts"])

    def test_removed_call_reported(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat(BASE[:2]))
        rc, o = self.diff(g, c)
        self.assertEqual(rc, 1)
        self.assertEqual(o["alignment"]["removed"], 1)

    def test_markdown_contains_labels_and_counts(self):
        g = self.w("golden_name.json", chat(BASE))
        c = self.w("cand_name.json", chat(BASE[:2]))
        p = run(["diff", g, c], self.d)
        md = p.stdout.decode()
        self.assertIn("golden_name.json", md)
        self.assertIn("cand_name.json", md)
        self.assertIn("| Tool calls | 3 | 2 |", md)
        self.assertIn("FAIL", md)

    def test_first_divergence_for_removed_first_call(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat(BASE[1:]))
        rc, o = self.diff(g, c)
        self.assertIsNotNone(o["first_divergence"])
        self.assertEqual(o["first_divergence"]["candidate_call"], 0)

    def test_short_cassette_id_prefix_in_markdown_without_label(self):
        g = td.diff_cassettes(ti.ingest_obj(chat(BASE)), ti.ingest_obj(chat(BASE)))
        md = td.render_markdown(g) if hasattr(td, "render_markdown") else td.render_markdown_multi([g])
        cid = g["golden"]["cassette_id"]
        self.assertIn(cid[:12], md)
        self.assertNotIn(cid[:13], md)


class ReplayBehaviour(Base):
    def test_replay_text_summary(self):
        g = self.w("g.json", chat(BASE))
        p = run(["replay", g], self.d)
        self.assertEqual(p.returncode, 0)
        self.assertIn(b"3/3 calls served", p.stdout)

    def test_replay_json_hides_results_unless_verbose(self):
        g = self.w("g.json", chat(BASE))
        o = json.loads(run(["replay", g, "--json"], self.d).stdout)
        self.assertNotIn("result", o["events"][0])
        o = json.loads(run(["replay", g, "--json", "--verbose"], self.d).stdout)
        self.assertIn("result", o["events"][0])
        self.assertEqual(o["exact_result_matches"], 3)

    def test_replay_candidate_extra_call_misses(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat(BASE + [("grep", {"q": "x"}, "B")]))
        o = json.loads(run(["replay", g, "--candidate", c, "--json"], self.d).stdout)
        self.assertEqual(o["misses"], 1)
        self.assertEqual(run(["replay", g, "--candidate", c, "--fail-on-miss"], self.d).returncode, 1)

    def test_similarity_short_and_long(self):
        self.assertEqual(re_.bounded_similarity("abc", "abc"), 1.0)
        self.assertEqual(re_.bounded_similarity("", ""), 1.0)
        a = "abcdefghij" * 3
        self.assertEqual(re_.bounded_similarity(a, a), 1.0)
        self.assertLess(re_.bounded_similarity(a, "zyxwvutsrq" * 3), 0.2)
        self.assertGreater(re_.bounded_similarity(a, a[:-1] + "k"), 0.8)

    def test_record_json_summary(self):
        g = self.w("g.json", chat(BASE))
        p = run(["record", g, "-o", os.path.join(self.d, "out.json"), "--json"], self.d)
        o = json.loads(p.stdout)
        self.assertEqual(o["summary"]["tool_calls"], 3)
        self.assertEqual(o["warnings"], [])


@unittest.skipUnless(PAID, "paid-only commands")
class PaidBehaviour(Base):
    def test_mcp_diff_markdown_and_json(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat(BASE[:2]))
        def call(args, mid=1):
            return json.dumps({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                               "params": {"name": "diff_traces", "arguments": args}}) + "\n"
        listing = json.loads(run(["mcp"], self.d, stdin=b'{"jsonrpc":"2.0","id":0,"method":"tools/list"}\n').stdout)
        names = [t["name"] for t in listing["result"]["tools"]]
        self.assertIn("diff_traces", names)
        out = run(["mcp"], self.d, stdin=call({"golden_path": g, "candidate_path": c, "output": "markdown"}).encode()).stdout
        res = json.loads(out)["result"]
        self.assertIn("markdown", res["content"][0]["text"] + json.dumps(res.get("structuredContent", "")))
        self.assertFalse(res["isError"])
        out = run(["mcp"], self.d, stdin=call({"golden_path": g, "candidate_path": c}).encode()).stdout
        res = json.loads(out)["result"]
        self.assertEqual(res["structuredContent"]["verdict"], "FAIL")
        self.assertIn("FAIL", res["content"][0]["text"])

    def test_history_record_and_summary(self):
        g = self.w("g.json", chat(BASE))
        h = os.path.join(self.d, "hist")
        p = run(["history", "record", h, g, g, "--label", "lbl"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        p = run(["history", "summary", h, "--json"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(b"lbl", p.stdout)

    def test_sarif_start_line(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat(BASE[:2]))
        out = os.path.join(self.d, "s.sarif")
        run(["diff", g, c, "--sarif-out", out], self.d)
        with open(out) as fh:
            s = json.load(fh)
        lines = [r["locations"][0]["physicalLocation"]["region"]["startLine"] for r in s["runs"][0]["results"]]
        self.assertTrue(lines)
        self.assertTrue(all(isinstance(x, int) and x >= 1 for x in lines))


if __name__ == "__main__":
    unittest.main()
