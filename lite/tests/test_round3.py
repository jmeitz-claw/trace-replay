"""Round 3 behaviour tests across categories of logic (formats, tokens, outcomes, diff details, reports)."""
import json, os, sys, unittest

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

sys.path.insert(0, HERE)
from test_round1 import Base, chat, run  # noqa: E402


def calls(c):
    return re_.interactions(c)


class Formats(Base):
    def test_anthropic_thinking_and_tool_result_blocks(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "pondering"},
                                                  {"type": "text", "text": "reading"},
                                                  {"type": "tool_use", "id": "t1", "name": "read", "input": {"p": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "R1"}]}]
        c = ti.ingest_obj({"messages": msgs})
        self.assertEqual(calls(c)[0]["result"], "R1")
        self.assertIn("pondering", json.dumps(c["steps"]) + json.dumps(c.get("blobs", {})))

    def test_content_block_tool_result_text(self):
        msgs = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                              "content": [{"type": "text", "text": "block text"}]}]}]
        self.assertEqual(calls(ti.ingest_obj({"messages": msgs}))[0]["result"], "block text")

    def test_sweagent_thought_preferred_over_response(self):
        obj = {"trajectory": [{"action": "ls", "observation": "files", "thought": "think", "response": "resp"}]}
        c = ti.ingest_obj(obj)
        self.assertIn("think", json.dumps(c["steps"]) + json.dumps(c.get("blobs", {})))

    def test_openhands_user_message_and_system(self):
        ev = [{"id": 0, "source": "user", "action": "system", "message": "rules"},
              {"id": 1, "source": "user", "action": "message", "message": "fix it"},
              {"id": 2, "source": "agent", "action": "run", "args": {"command": "ls"}}]
        c = ti.ingest_obj(ev)
        kinds = [s["kind"] for s in c["steps"]]
        self.assertEqual(kinds[0], "system")
        self.assertIn("user", kinds)

    def test_framework_event_with_tool_key(self):
        ev = [{"event": "custom", "tool": "scrape", "args": {"u": 1}, "result": "html"},
              {"event": "custom", "tool_name": "parse", "args": {}, "result": "ok"}]
        c = ti.ingest_obj(ev)
        self.assertEqual([i["tool"] for i in calls(c)], ["scrape", "parse"])

    def test_mcp_response_matches_request_and_error_flag(self):
        log = [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "a", "arguments": {}}},
               {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "b", "arguments": {}}},
               {"jsonrpc": "2.0", "id": 2, "result": {"content": "B", "isError": True}},
               {"jsonrpc": "2.0", "id": 1, "result": {"content": "A"}}]
        ints = calls(ti.ingest_obj(log))
        self.assertEqual([(i["tool"], i["result"], i["is_error"]) for i in ints], [("a", "A", False), ("b", "B", True)])

    def test_generic_steps_object_form(self):
        obj = {"steps": [{"tool": "bash", "args": {"c": 1}, "result": "a"}, {"kind": "llm", "content": "done"}]}
        c = ti.ingest_obj(obj)
        self.assertEqual(calls(c)[0]["tool"], "bash")

    def test_llm_reasoning_and_finish_reason_roundtrip(self):
        msgs = [{"role": "assistant", "content": "answer", "reasoning_content": "why", "finish_reason": "stop"}]
        c = ti.ingest_obj({"messages": msgs})
        again = ti.ingest_obj(json.loads(ti.dumps_cassette(c)))
        self.assertEqual(again["cassette_id"], c["cassette_id"])
        self.assertIn("why", ti.dumps_cassette(again))

    def test_tool_result_non_string_serialized(self):
        c = ti.ingest_obj(chat([("read", {"p": 1}, "x")]))
        for s in c["steps"]:
            if s["kind"] == "tool_call":
                s["result"] = {"k": 1}
                s.pop("result_hash", None)
        # structured results are rendered as canonical JSON
        txt = [re_.step_result(s, {}) for s in c["steps"] if s["kind"] == "tool_call"]
        self.assertEqual(txt, ['{"k":1}'])

    def test_outcome_status_values(self):
        for v, want in ((True, "success"), ("passed", "success"), (False, "failure"), ("failed", "failure"),
                        (0, "failure"), ("weird", "unknown")):
            c = ti.ingest_obj({"messages": chat([("a", {}, "r")])["messages"], "resolved": v})
            self.assertEqual(c["outcome"]["status"], want, v)

    def test_unknown_format_rejected(self):
        with self.assertRaises(ti.IngestError):
            ti.ingest_obj({"messages": []}, fmt="no_such_format")

    def test_token_estimates(self):
        self.assertEqual(ti.estimate_tokens(""), 0)
        self.assertGreaterEqual(ti.estimate_tokens("a"), 1)
        self.assertGreater(ti.estimate_tokens("x" * 400), ti.estimate_tokens("x" * 40))
        c = ti.ingest_obj({"messages": [{"role": "assistant", "content": "hello world, this is text"}]})
        self.assertTrue(c["summary"]["tokens_estimated"])
        self.assertGreater(c["summary"]["tokens_out"], 0)

    def test_redactor_default_salt_stable(self):
        a = ti.Redactor(secrets=True)
        b = ti.Redactor(secrets=True)
        s = "token sk-abcdefghijklmnopqrstuvwxyz123456"
        self.assertEqual(a.text(s), b.text(s))

    def test_tool_display_name_added_only_when_needed(self):
        c = ti.ingest_obj(chat([("\u202eevil", {}, "r"), ("plain", {}, "r")]))
        steps = [s for s in c["steps"] if s["kind"] == "tool_call"]
        self.assertEqual(steps[0]["tool"], "\u202eevil")
        self.assertEqual(steps[0]["display_name"], "evil")
        self.assertNotIn("display_name", steps[1])


class DiffDetails(Base):
    def test_list_and_scalar_argument_changes(self):
        g = self.w("g.json", chat([("read", {"tags": ["a", "b"], "n": 1}, "A")]))
        c = self.w("c.json", chat([("read", {"tags": ["a", "c"], "n": 2}, "A")]))
        o = json.loads(run(["diff", g, c, "--json"], self.d).stdout)
        f = [x for x in o["findings"] if x["type"] == "TOOL_ARG_DRIFT"][0]
        paths = sorted(ch["path"] for ch in f["changes"])
        self.assertTrue(any(p.startswith("tags") for p in paths), paths)
        self.assertIn("n", paths)

    def test_findings_sorted_by_candidate_call(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B"), ("c", {"p": 3}, "C")]))
        c = self.w("c.json", chat([("a", {"p": 9}, "A"), ("b", {"p": 2}, "B"), ("c", {"p": 8}, "C")]))
        o = json.loads(run(["diff", g, c, "--json"], self.d).stdout)
        pos = [f.get("candidate_call") for f in o["findings"] if f.get("candidate_call") is not None]
        self.assertEqual(pos, sorted(pos))

    def test_json_output_is_indented_two_spaces(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A")]))
        out = run(["diff", g, g, "--json"], self.d).stdout.decode()
        self.assertIn('\n  "alignment"', out)
        self.assertTrue(out.endswith("\n"))

    def test_markdown_replay_and_benign_sections(self):
        g = self.w("g.json", chat([("a", {"p": 1, "request_id": "123e4567-e89b-12d3-a456-426614174000"}, "A")]))
        c = self.w("c.json", chat([("a", {"p": 1, "request_id": "123e4567-e89b-12d3-a456-426614174001"}, "A")]))
        md = run(["diff", g, c], self.d).stdout.decode()
        self.assertIn("PASS", md)
        self.assertIn("Benign", md)

    def test_pairs_strict(self):
        lines = [json.dumps(m) for m in chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B")])["messages"]]
        part = self.w("part.jsonl", "\n".join(lines[:3] + ["{bad"] + lines[3:]))
        g = self.w("g.json", chat([("a", {"p": 1}, "A")]))
        pairs = self.w("pairs.txt", "%s\t%s\n" % (part, g))
        self.assertEqual(run(["diff", "--pairs", pairs, "--strict"], self.d).returncode, 2)
        self.assertNotEqual(run(["diff", "--pairs", pairs], self.d).returncode, 2)

    def test_ignore_file_prefixes(self):
        g = self.w("g.json", chat([("a", {"request_seq": 1, "attempt": 1}, "A")]))
        c = self.w("c.json", chat([("a", {"request_seq": 2, "attempt": 5}, "A")]))
        f = self.w("ign.txt", "glob: request_*\nfield: attempt\n")
        self.assertEqual(run(["diff", g, c, "--ignore-file", f], self.d).returncode, 0)
        f2 = self.w("ign2.txt", "key: request_seq\npattern: attemp?\n")
        self.assertEqual(run(["diff", g, c, "--ignore-file", f2], self.d).returncode, 0)

    def test_sequence_mode_replay(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B")]))
        c = self.w("c.json", chat([("a", {"p": 7}, "A"), ("b", {"p": 8}, "B")]))
        o = json.loads(run(["replay", g, "--candidate", c, "--mode", "sequence", "--json"], self.d).stdout)
        self.assertEqual(o["hits"], 2)
        o = json.loads(run(["replay", g, "--candidate", c, "--mode", "strict", "--json"], self.d).stdout)
        self.assertEqual(o["misses"], 2)

    def test_nearest_similarity_rounded(self):
        g = self.w("g.json", chat([("a", {"p": "abcdef"}, "A")]))
        c = self.w("c.json", chat([("a", {"p": "abcxyz"}, "A")]))
        o = json.loads(run(["replay", g, "--candidate", c, "--json"], self.d).stdout)
        near = [e.get("nearest") for e in o["events"] if e.get("nearest")]
        if near:
            s = near[0]["similarity"]
            self.assertEqual(round(s, 4), s)

    def test_shingle_similarity_short_boundary(self):
        sim = re_.bounded_similarity
        self.assertEqual(sim("abc", "abc"), 1.0)
        self.assertAlmostEqual(sim("abc", "abd"), 2.0 / 3.0, places=6)


@unittest.skipUnless(PAID, "paid only")
class PaidExtras(Base):
    def test_fork_output(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B")]))
        p = run(["fork", g, "--at", "1"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        o = json.loads(p.stdout)
        self.assertEqual(o["forked_at_call"], 1)
        self.assertIn("messages", o)

    def test_history_summary_counts(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A")]))
        c = self.w("c.json", chat([("a", {"p": 2}, "A")]))
        h = os.path.join(self.d, "h")
        run(["history", "record", h, g, c, "--label", "x"], self.d)
        run(["history", "record", h, g, c, "--label", "x"], self.d)
        p = run(["history", "summary", h, "--json"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(b"TOOL_ARG_DRIFT", p.stdout)

    def test_sarif_step_lines(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B")]))
        c = self.w("c.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 3}, "B")]))
        out = os.path.join(self.d, "s.sarif")
        run(["diff", g, c, "--sarif-out", out], self.d)
        with open(out) as fh:
            s = json.load(fh)
        lines = [r["locations"][0]["physicalLocation"]["region"]["startLine"] for r in s["runs"][0]["results"]]
        self.assertTrue(lines and all(x >= 2 for x in lines), lines)


if __name__ == "__main__":
    unittest.main()
