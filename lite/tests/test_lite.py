import json, os, shutil, sys, tempfile, unittest
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from trace_replay_lite.cli import main
from trace_replay_lite import demo
from common_checks import LiteChecks, PaidSymbolChecks, run


class TestTraceReplayLite(PaidSymbolChecks, LiteChecks, unittest.TestCase):
    main = staticmethod(main)
    gum = "https://meitzcraft7.gumroad.com/l/pqxldu"
    paid = [["mcp"], ["serve", "x"], ["fork", "x"], ["history"], ["diff", "a", "b", "--sarif-out", "x"],
            ["diff", "a", "b", "--comment-out", "x"]]
    package = "trace_replay_lite"
    allowed_modules = {"__init__.py", "__main__.py", "cli.py", "demo.py", "trace_ingest.py", "replay_engine.py",
                       "trace_diff.py"}

    def _traces(self, d):
        g = os.path.join(d, "golden.json")
        c = os.path.join(d, "candidate.json")
        with open(g, "w") as fh:
            json.dump(demo.golden_trace(), fh)
        with open(c, "w") as fh:
            json.dump(demo.regressed_trace(), fh)
        return g, c

    def test_demo(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, err = run(main, ["demo", "--out-dir", d])
            self.assertEqual(code, 0, out + err)
            self.assertIn("demo_ok=True", out)
            self.assertNotIn("SARIF", out)
            self.assertFalse(os.path.exists(os.path.join(d, "diff.sarif")))

    def test_record_replay_diff_validate(self):
        with tempfile.TemporaryDirectory() as d:
            g, c = self._traces(d)
            cassette = os.path.join(d, "golden.cassette.json")
            code, out, err = run(main, ["record", g, "-o", cassette, "--redact"])
            self.assertEqual(code, 0, out + err)
            code, out, err = run(main, ["validate", cassette])
            self.assertEqual(code, 0, out + err)
            code, out, err = run(main, ["replay", cassette, "--json"])
            self.assertEqual(code, 0, out + err)
            self.assertEqual(json.loads(out)["misses"], 0)
            code, out, err = run(main, ["diff", cassette, cassette])
            self.assertEqual(code, 0, out + err)
            cand = os.path.join(d, "cand.cassette.json")
            code, out, err = run(main, ["import", c, "-o", cand])
            self.assertEqual(code, 0, out + err)
            code, out, err = run(main, ["diff", cassette, cand, "--json"])
            self.assertEqual(code, 1, out + err)
            self.assertEqual(json.loads(out)["verdict"], "FAIL")
