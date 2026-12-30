"""Round 2 regression tests (2026-12-30)."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAID = os.path.exists(os.path.join(ROOT, "cli.py"))
sys.path.insert(0, ROOT)


def run(args, cwd, stdin=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "trace_replay_lite"]
    return subprocess.run(cmd + args, cwd=cwd, capture_output=True, env=env, input=stdin, timeout=60)


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, c in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": c[0], "arguments": json.dumps(c[1], ensure_ascii=False)}}]})
        if len(c) > 2 and c[2] is not None:
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": c[2]})
    msgs.append({"role": "assistant", "content": "done"})
    return {"messages": msgs}


BASE = [("read_file", {"path": "a.py", "request_seq": 1}, "A"), ("grep", {"q": "x"}, "B")]
RAW = ("\u202e", "\u200f", "\x1b")


class Round2(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def w(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
        return p

    def partial(self):
        lines = [json.dumps(m) for m in chat(BASE)["messages"]]
        return self.w("part.jsonl", "\n".join(lines[:3] + ["{bad"] + lines[3:]))

    def test_fail_on_result_drift(self):
        g = self.w("g.json", chat([("grep", {"q": "x"}, "B")]))
        c = self.w("c.json", chat([("grep", {"q": "x"}, "OTHER")]))
        self.assertEqual(run(["diff", g, c], self.d).returncode, 0)
        self.assertEqual(run(["diff", g, c, "--fail-on", "TOOL_RESULT_DRIFT"], self.d).returncode, 1)
        self.assertEqual(run(["diff", g, g, "--fail-on", "TOOL_RESULT_DRIFT"], self.d).returncode, 0)

    def test_strict_on_diff_and_replay(self):
        p = self.partial()
        g = self.w("g.json", chat(BASE))
        self.assertEqual(run(["diff", p, g, "--strict"], self.d).returncode, 2)
        self.assertEqual(run(["diff", g, p, "--strict"], self.d).returncode, 2)
        self.assertEqual(run(["replay", p, "--strict"], self.d).returncode, 2)
        self.assertEqual(run(["replay", g, "--candidate", p, "--strict"], self.d).returncode, 2)
        self.assertEqual(run(["diff", g, g, "--strict"], self.d).returncode, 0)
        self.assertEqual(run(["replay", g, "--strict"], self.d).returncode, 0)
        self.assertNotEqual(run(["diff", p, g], self.d).returncode, 2)

    def test_replay_text_shows_unverified_and_warnings(self):
        m = self.w("miss.json", chat([("read_file", {"path": "a.py"}, None), ("grep", {"q": "x"}, "B")]))
        p = run(["replay", m], self.d)
        self.assertEqual(p.returncode, 0)
        self.assertIn(b"unverified #0 read_file", p.stdout)
        self.assertIn(b"missing_result", p.stdout)

    def test_ignore_file(self):
        g = self.w("g.json", chat(BASE))
        c = self.w("c.json", chat([("read_file", {"path": "a.py", "request_seq": 2}, "A"), BASE[1]]))
        self.assertEqual(run(["diff", g, c], self.d).returncode, 1)
        txt = self.w("ign.txt", "# rules\nrequest_seq\n")
        js = self.w("ign.json", {"patterns": ["request_*"]})
        lst = self.w("ignlist.json", ["request_seq"])
        for f in (txt, js, lst):
            self.assertEqual(run(["diff", g, c, "--ignore-file", f], self.d).returncode, 0, f)
        self.assertEqual(run(["replay", g, "--candidate", c, "--json", "--ignore-file", txt], self.d).returncode, 0)
        o = json.loads(run(["replay", g, "--candidate", c, "--json", "--ignore-file", txt], self.d).stdout)
        self.assertEqual(o["misses"], 0)
        for bad in (self.w("bad.json", "{nope"), os.path.join(self.d, "missing.txt"), self.d,
                    self.w("badobj.json", {"fields": "request_seq"}), self.w("unknown.json", {"nope": []})):
            p = run(["diff", g, c, "--ignore-file", bad], self.d)
            self.assertEqual(p.returncode, 2, bad)
            self.assertNotIn(b"Traceback", p.stderr)
        longp = self.w("long.txt", "a*" + "b" * 200)
        self.assertEqual(run(["diff", g, c, "--ignore-file", longp], self.d).returncode, 2)

    def test_bidi_and_ansi_escaped_in_outputs(self):
        g = self.w("bg.json", chat([("\u202egnp.exe", {"path": "a"}, "A"), ("read\x1b[31m", {"p": 1}, "B"), ("\u200fx", {}, "C")]))
        c = self.w("bc.json", chat([("\u202egnp.exe", {"path": "b"}, "A"), ("other", {"p": 1}, "B")]))
        outs = [run(["diff", g, c], self.d).stdout, run(["diff", g, c, "--json"], self.d).stdout,
                run(["replay", c, "--candidate", g], self.d).stdout, run(["replay", c, "--candidate", g, "--json"], self.d).stdout]
        md = os.path.join(self.d, "c.md")
        run(["diff", g, c, "--comment-out", md], self.d)
        if os.path.exists(md):
            with open(md, "rb") as fh:
                outs.append(fh.read())
        if PAID:
            sf = os.path.join(self.d, "c.sarif")
            run(["diff", g, c, "--sarif-out", sf], self.d)
            with open(sf, "rb") as fh:
                outs.append(fh.read())
        for o in outs:
            text = o.decode("utf-8")
            for ch in RAW:
                self.assertNotIn(ch, text)
        self.assertIn("\\u202e", outs[0].decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
