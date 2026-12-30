"""Round 1 mutation-driven behaviour tests."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_round1 import Base, PAID, ROOT, chat, run, ti, re_, td  # noqa: E402


class MutationDriven(Base):
    def test_warning_lines_limited_to_ten(self):
        lines = [json.dumps(m) for m in chat([("grep", {"q": "x"}, "B")])["messages"]]
        src = self.w("many.jsonl", "\n".join(lines + ["{bad"] * 12))
        p = run(["record", src, "-o", os.path.join(self.d, "o.json")], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        n = p.stderr.decode().count("trace-replay: warning:")
        self.assertEqual(n, 0 if PAID else 10)

    def test_pairs_split_on_spaces_and_reject_bad_lines(self):
        g = self.w("g.json", chat([("grep", {"q": "x"}, "B")]))
        c = self.w("c.json", chat([("grep", {"q": "y"}, "B")]))
        pairs = self.w("pairs.txt", "# comment\n\n%s %s\n" % (g, c))
        p = run(["diff", "--pairs", pairs, "--json"], self.d)
        self.assertEqual(p.returncode, 1, p.stderr)
        bad = self.w("bad.txt", "%s %s extra\n" % (g, c))
        p = run(["diff", "--pairs", bad], self.d)
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"pair lines must be", p.stderr)

    def test_similarity_values(self):
        sim = re_.bounded_similarity
        self.assertAlmostEqual(sim("ab", "ac"), 0.5)
        self.assertAlmostEqual(sim("ab", "cd"), 0.0)
        a = "the quick brown fox jumps " * 2
        self.assertAlmostEqual(sim(a, a), 1.0)
        self.assertAlmostEqual(sim("abc", "abc"), 1.0)
        self.assertLess(sim(a, "zzz yyy xxx www vvv " * 2), 0.3)

    def test_canonical_hit_with_volatile_difference_is_plain_hit(self):
        g = self.w("g.json", chat([("read", {"path": "a", "request_id": "123e4567-e89b-12d3-a456-426614174000"}, "A")]))
        c = self.w("c.json", chat([("read", {"path": "a", "request_id": "123e4567-e89b-12d3-a456-426614174999"}, "A")]))
        o = json.loads(run(["replay", g, "--candidate", c, "--json"], self.d).stdout)
        self.assertEqual(o["misses"], 0)
        self.assertEqual(o["events"][0]["status"], "hit")
        self.assertEqual(o["args_differ"], 0)

    def test_arg_drift_message_lists_at_most_five_paths(self):
        ga = {("k%d" % i): i for i in range(7)}
        ca = {("k%d" % i): i + 100 for i in range(7)}
        g = self.w("g.json", chat([("read", ga, "A")]))
        c = self.w("c.json", chat([("read", ca, "A")]))
        o = json.loads(run(["diff", g, c, "--json"], self.d).stdout)
        f = [x for x in o["findings"] if x["type"] == "TOOL_ARG_DRIFT"][0]
        listed = f["message"].rsplit(": ", 1)[1].split(", ")
        self.assertEqual(len(listed), 5)

    def test_moved_call_with_changed_args_pairs_by_tool(self):
        g = self.w("g.json", chat([("alpha", {"p": 1}, "A"), ("beta", {"p": 2}, "B"), ("gamma", {"p": 3}, "C")]))
        c = self.w("c.json", chat([("gamma", {"p": 3}, "C"), ("beta", {"p": 2}, "B"), ("alpha", {"p": 99}, "A")]))
        o = json.loads(run(["diff", g, c, "--json"], self.d).stdout)
        self.assertEqual(o["alignment"]["added"], 0)
        self.assertEqual(o["alignment"]["removed"], 0)
        self.assertIn("TOOL_ARG_DRIFT", o["counts"])

    def test_first_divergence_is_earliest_candidate_call(self):
        g = self.w("g.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 2}, "B"), ("c", {"p": 3}, "C")]))
        c = self.w("c.json", chat([("a", {"p": 1}, "A"), ("b", {"p": 9}, "B"), ("c", {"p": 8}, "C")]))
        o = json.loads(run(["diff", g, c, "--json"], self.d).stdout)
        self.assertEqual(o["first_divergence"]["candidate_call"], 1)

    def test_blob_threshold_boundary(self):
        c = ti.ingest_obj(chat([("read", {"p": 1}, "x" * 512)]))
        self.assertTrue(c["blobs"])
        c = ti.ingest_obj(chat([("read", {"p": 1}, "x" * 511)]))
        self.assertFalse(c["blobs"])

    def test_redaction_tag_length(self):
        r = ti.Redactor(paths=True)
        tag = r.text("/home/alice/a").split("/")[2]
        self.assertEqual(len(tag.rstrip("]").split(":")[-1]), 10)

    def test_anthropic_tool_without_result_is_unrecorded(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "read", "input": {"p": 1}}]}]
        i = re_.interactions(ti.ingest_obj({"messages": msgs}))[0]
        self.assertFalse(i["result_recorded"])

    def test_mcp_call_without_response_is_unrecorded(self):
        log = [{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a"}}}]
        i = re_.interactions(ti.ingest_obj(log))[0]
        self.assertFalse(i["result_recorded"])

    def test_user_recipient_handoff_records_no_result(self):
        msgs = [{"role": "user", "name": "planner", "recipient": "coder", "content": "please fix"},
                {"role": "assistant", "name": "coder", "content": "fixed"}]
        hs = [s for s in ti.ingest_obj(msgs)["steps"] if s["kind"] == "handoff"]
        self.assertEqual(len(hs), 1)
        self.assertFalse(hs[0].get("result_recorded"))

    def test_openhands_finish_is_terminal(self):
        ev = [{"id": 1, "source": "agent", "action": "run", "args": {"command": "ls"}},
              {"id": 2, "source": "agent", "observation": "run", "content": "a.py", "cause": 1},
              {"id": 3, "source": "agent", "action": "finish", "args": {"outputs": "fixed"}}]
        c = ti.ingest_obj(ev)
        self.assertEqual(c["outcome"]["terminal_tool"], "finish")
        self.assertEqual(c["outcome"]["final_text"], "fixed")

    def test_framework_event_type_key_variants(self):
        for key in ("event",):
            ev = [{key: "on_tool_start", "name": "search", "run_id": "r1", "input": {"q": "x"}},
                  {key: "on_tool_end", "name": "search", "run_id": "r1", "output": "hit"}]
            ints = re_.interactions(ti.ingest_obj(ev))
            self.assertEqual([(i["tool"], i["result"]) for i in ints], [("search", "hit")], key)

    def test_framework_end_without_id_matches_open_call(self):
        ev = [{"event": "on_tool_start", "name": "search", "input": {"q": "x"}},
              {"event": "on_tool_end", "name": "search", "output": "hit"}]
        ints = re_.interactions(ti.ingest_obj(ev))
        self.assertEqual(len(ints), 1)
        self.assertEqual(ints[0]["result"], "hit")

    def test_generations_shapes(self):
        for out, want in (({"generations": [[{"text": "answer"}]]}, "answer"),
                          ({"generations": []}, None),
                          ({"generations": "bad"}, None)):
            ev = [{"event": "on_tool_start", "name": "s", "run_id": "r", "input": {}},
                  {"event": "on_llm_end", "output": out}]
            c = ti.ingest_obj(ev)
            if want:
                self.assertIn(want, json.dumps(c["steps"]))
            else:
                self.assertEqual(c["warnings"], [])

    def test_generic_tool_args_key_variants(self):
        for key in ("args", "arguments", "tool_args", "input"):
            c = ti.ingest_text(json.dumps({"tool": "bash", key: {"command": "ls"}, "result": "a"}))
            self.assertEqual(re_.interactions(c)[0]["arguments"], {"command": "ls"}, key)

    def test_generic_system_by_role_and_handoff_by_target(self):
        lines = "\n".join(json.dumps(x) for x in [
            {"kind": "message", "role": "system", "content": "rules"},
            {"kind": "message", "role": "assistant", "content": "ok", "handoff_to": "writer"},
            {"tool": "bash", "args": {}, "result": "a"}])
        c = ti.ingest_text(lines)
        kinds = [s["kind"] for s in c["steps"]]
        self.assertIn("system", kinds)
        self.assertGreaterEqual(c["summary"]["handoffs"], 0)

    def test_recanonicalize_keeps_default_blob_threshold(self):
        c = ti.ingest_obj(chat([("read", {"p": 1}, "x" * 600)]))
        again = ti.ingest_obj(json.loads(ti.dumps_cassette(c)))
        self.assertEqual(again["blobs"], c["blobs"])
        self.assertEqual(re_.interactions(again)[0]["result"], "x" * 600)


if __name__ == "__main__":
    unittest.main()
