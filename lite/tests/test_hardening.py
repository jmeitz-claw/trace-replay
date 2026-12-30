import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_replay_lite.cli import main
from trace_replay_lite import demo
from common_checks import run
import json


class TestTraceReplayHardening(unittest.TestCase):
    def test_unreadable_replay_and_diff_fail(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "wb") as fh:
                fh.write(b"{oops")
            code, out, err = run(main, ["replay", bad])
            self.assertEqual(code, 2)
            self.assertIn("could not read any trace steps", err)
            code, out, err = run(main, ["diff", bad, bad])
            self.assertEqual(code, 2)
            self.assertNotIn("PASS", out)

    def test_record_reports_warnings(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "wb") as fh:
                fh.write(b"{oops")
            code, out, err = run(main, ["record", bad, "-o", os.path.join(d, "c.json")])
            # 1.0.1: a trace from which no steps can be read is an error (exit 2), not a silent empty cassette
            self.assertEqual(code, 2)
            self.assertIn("no trace steps", err)

    def test_deeply_nested_is_clean_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "deep.json")
            with open(p, "wb") as fh:
                fh.write(b"[" * 100000 + b"]" * 100000)
            code, out, err = run(main, ["record", p, "-o", os.path.join(d, "c.json")])
            self.assertEqual(code, 2)
            self.assertIn("nested too deeply", err)

    def test_valid_trace_still_diffs(self):
        with tempfile.TemporaryDirectory() as d:
            g = os.path.join(d, "g.json")
            with open(g, "w") as fh:
                json.dump(demo.golden_trace(), fh)
            code, out, err = run(main, ["diff", g, g])
            self.assertEqual(code, 0, out + err)
