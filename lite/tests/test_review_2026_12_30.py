"""Regression tests for the 2026-12-30 robustness review."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(os.path.dirname(HERE), "cli.py"))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "trace_replay_lite"]
    return subprocess.run(cmd + args, cwd=cwd, capture_output=True, env=env)


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, c in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": c[0], "arguments": json.dumps(c[1])}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": c[2] if len(c) > 2 else "ok"})
    return {"messages": msgs}


BASE = chat([("read_file", {"path": "a.py", "at": 1798000000}, "A"), ("grep", {"q": "x"}, "B")])


class Review(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def w(self, name, data, d=None):
        p = os.path.join(d or self.d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data))
        return p

    def test_unreadable_trace_is_error(self):
        for name, data in [("garbage.json", "not json at all\n"), ("empty.json", ""),
                           ("trunc.json", json.dumps(BASE)[:40])]:
            p = run(["record", self.w(name, data), "-o", os.path.join(self.d, name + ".cassette.json")], self.d)
            self.assertEqual(p.returncode, 2, (name, p.stderr))
            self.assertNotIn(b"Traceback", p.stderr)

    def test_deeply_nested_is_clean_error(self):
        p = run(["record", self.w("deep.json", "[" * 100000 + "]" * 100000)], self.d)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn(b"Traceback", p.stderr)
        self.assertIn(b"nested too deeply", p.stderr)

    def test_numeric_epoch_arguments_are_not_drift(self):
        other = chat([("read_file", {"path": "a.py", "at": 1798000999}, "A"), ("grep", {"q": "x"}, "B")])
        p = run(["diff", self.w("g.json", BASE), self.w("c.json", other), "--json"], self.d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(json.loads(p.stdout.decode())["findings"], [])

    def test_relative_output_cannot_escape_cwd(self):
        sub = os.path.join(self.d, "sub")
        os.makedirs(sub)
        src = self.w("base.json", BASE)
        p = run(["record", src, "-o", "../escape.json"], sub)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(self.d, "escape.json")))
        p = run(["diff", src, src, "--json-out", "../escape2.json"], sub)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(self.d, "escape2.json")))

    def test_absolute_output_outside_cwd_still_allowed(self):
        out = os.path.join(tempfile.mkdtemp(), "c.json")
        p = run(["record", self.w("base.json", BASE), "-o", out], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(os.path.exists(out))

    def test_nan_argument_records_strict_json(self):
        raw = json.dumps(BASE).replace("1798000000", "NaN")
        p = run(["record", self.w("nan.json", raw), "-o", os.path.join(self.d, "nan.cassette.json")], self.d)
        self.assertNotIn(b"Traceback", p.stderr)
        if p.returncode == 0:
            with open(os.path.join(self.d, "nan.cassette.json")) as fh:
                text = fh.read()
            json.loads(text, parse_constant=lambda c: self.fail("non-strict JSON constant " + c))
        q = run(["diff", os.path.join(self.d, "nan.cassette.json"), self.w("base.json", BASE), "--json"], self.d)
        json.loads(q.stdout.decode(), parse_constant=lambda c: self.fail("non-strict JSON constant " + c))

    @unittest.skipUnless(PAID, "MCP server is a paid feature")
    def test_mcp_non_object_params_is_invalid_params(self):
        msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": "x"}) + "\n"
        p = subprocess.run([sys.executable, os.path.join(ROOT, "cli.py"), "mcp"], input=msg.encode(),
                           capture_output=True, cwd=self.d)
        self.assertNotIn(b"Traceback", p.stderr)
        self.assertIn(b"-32602", p.stdout)


if __name__ == "__main__":
    unittest.main()
