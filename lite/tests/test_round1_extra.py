"""Round 1 extra mutation-driven tests."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_round1 import Base, PAID, chat, run, ti, re_  # noqa: E402


class Extra(Base):
    def test_replay_json_keeps_unicode(self):
        g = self.w("g.json", chat([("read", {"path": "caf\u00e9.txt"}, "ok")]))
        p = run(["replay", g, "--json", "--verbose"], self.d)
        self.assertIn("caf\u00e9".encode("utf-8"), p.stdout)
        self.assertNotIn(b"\\u00e9", p.stdout)

    def test_generic_human_kind_is_user(self):
        c = ti.ingest_text(json.dumps({"kind": "human", "content": "hello"}) + "\n" +
                           json.dumps({"tool": "bash", "args": {}, "result": "a"}))
        self.assertEqual(c["steps"][0]["kind"], "user")

    def test_final_text_comes_from_last_llm_step(self):
        obj = chat([("grep", {"q": "x"}, "B")], final="the final answer")
        c = ti.ingest_obj(obj)
        self.assertEqual(c["outcome"]["final_text"], "the final answer")

    def test_mcp_server_wrapper_detected(self):
        log = [{"server": "fs", "message": {"jsonrpc": "2.0", "id": "a", "method": "tools/call",
                                            "params": {"name": "t", "arguments": {}}}},
               {"server": "fs", "message": {"jsonrpc": "2.0", "id": "a", "result": {"content": "ok"}}}]
        self.assertEqual(ti.ingest_obj(log)["source_format"], "mcp_jsonrpc")

    def test_short_text_similarity(self):
        self.assertEqual(re_.bounded_similarity("a", "a"), 1.0)
        self.assertEqual(re_.bounded_similarity("a", "b"), 0.0)
        self.assertEqual(re_.bounded_similarity("", "abc"), 0.0)


@unittest.skipUnless(PAID, "paid only")
class ExtraPaid(Base):
    def test_mcp_success_is_not_error_and_keeps_unicode(self):
        g = self.w("g.json", chat([("read", {"path": "caf\u00e9.txt"}, "ok")]))
        msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "validate_cassette", "arguments": {"cassette_path": g}}}) + "\n"
        p = run(["mcp"], self.d, stdin=msg.encode())
        res = json.loads(p.stdout.decode("utf-8"))["result"]
        self.assertFalse(res["isError"])
        msg2 = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                           "params": {"name": "record_cassette", "arguments": {"trace_path": g}}}) + "\n"
        p = run(["mcp"], self.d, stdin=msg2.encode())
        self.assertIn("caf\u00e9".encode("utf-8"), p.stdout)

    def test_history_default_timestamp(self):
        g = self.w("g.json", chat([("grep", {"q": "x"}, "B")]))
        h = os.path.join(self.d, "h")
        p = run(["history", "record", h, g, g], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        files = [os.path.join(dp, f) for dp, _, fs in os.walk(h) for f in fs]
        text = ""
        for f in files:
            with open(f, encoding="utf-8") as fh:
                text += fh.read()
        self.assertRegex(text, r'"timestamp": "20\d\d-')


if __name__ == "__main__":
    unittest.main()
