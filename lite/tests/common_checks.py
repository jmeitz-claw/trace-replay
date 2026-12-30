import io
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(main, argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


class LiteChecks:
    main = None
    gum = ""
    paid = []
    allowed_modules = set()
    package = ""

    def test_help_has_upgrade_link(self):
        code, out, err = run(self.main, ["--help"])
        self.assertEqual(code, 0)
        self.assertIn(self.gum, out)
        self.assertIn("MIT", out)

    def test_paid_commands_point_to_upgrade(self):
        for argv in self.paid:
            code, out, err = run(self.main, argv)
            self.assertNotEqual(code, 0, argv)
            self.assertIn(self.gum, err, argv)
            self.assertIn("paid", (err + out).lower().replace("pro:", "paid:"), argv)

    def test_no_paid_modules_shipped(self):
        import importlib
        pkg = importlib.import_module(self.package)
        root = os.path.dirname(pkg.__file__)
        found = set()
        for base, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    rel = os.path.relpath(os.path.join(base, f), root)
                    found.add(rel)
        self.assertEqual(found, set(self.allowed_modules), found)

    def test_built_artifacts_have_no_paid_files(self):
        import importlib
        import re
        dist = os.path.join(HERE, "dist")
        if not os.path.isdir(dist):
            self.skipTest("dist not built")
        pkg = importlib.import_module(self.package)
        version = pkg.__version__
        with open(os.path.join(HERE, "pyproject.toml"), encoding="utf-8") as fh:
            project = fh.read()
        match = re.search(r'^version\s*=\s*"([^"]+)"\s*$', project, re.M)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), version)
        match = re.search(r'^name\s*=\s*"([^"]+)"\s*$', project, re.M)
        self.assertIsNotNone(match)
        sdist_root = re.sub(r"[-_.]+", "_", match.group(1)) + "-" + version

        names = []
        for fn in sorted(os.listdir(dist)):
            p = os.path.join(dist, fn)
            if fn.endswith(".whl"):
                self.assertTrue(fn.startswith(sdist_root + "-"), fn)
                with zipfile.ZipFile(p) as z:
                    names += z.namelist()
            elif fn.endswith(".tar.gz"):
                self.assertEqual(fn, sdist_root + ".tar.gz")
                with tarfile.open(p) as t:
                    members = t.getnames()
                for n in members:
                    self.assertTrue(n == sdist_root or n.startswith(sdist_root + "/"), n)
                names += members
        self.assertTrue(names)
        bad = [n for n in names if any(k in os.path.basename(n) for k in (
            "mcp_server", "_mcp.", "_ci.", "history", "sarif", "pr_comment", "proof_gate", "rca", "telemetry",
            "ci-templates", ".yml", "domain_packs", "perf_memory"))]
        bad = [n for n in bad if not n.endswith("/")]
        self.assertEqual(bad, [])
        tops = set()
        for n in names:
            parts = n.split("/")
            if ".dist-info/" in n or ".egg-info/" in n:
                continue
            if len(parts) == 1 and parts[0].endswith(".py"):
                tops.add(parts[0])  # top-level module in a wheel
            if len(parts) >= 2 and parts[0] == sdist_root and parts[1].endswith(".py"):
                tops.add(parts[1])  # top-level module in an sdist
        self.assertEqual(tops, set(), names)
        pkgs = {n.split("/")[0] for n in names if "/" in n and not n.split("/")[0].endswith((".dist-info", ".egg-info"))}
        pkgs = {x for x in pkgs if x != sdist_root and x != "tests"}
        self.assertEqual(pkgs, {self.package}, names)


# Paid-only symbols that must never be importable from a Lite package.
PAID_SYMBOL_PATTERNS = (
    r"sarif",            # to_sarif and any other SARIF writer
    r"pr_comment",       # PR comment generators
    r"comment_out",
    r"step_summary",
    r"proof_alignment",  # v2.4 user proof vs swarm test comparison
    r"proof_mismatch",
    r"effective_user_proof",
    r"^mcp_server",
    r"_mcp$",
    r"proof_gate",
    r"^rca",
    r"telemetry",
    r"perf_memory",
    r"attach_history",
)
PAID_MODULE_PATTERNS = (r"mcp_server", r"swarm_mcp", r"sarif", r"pr_comment", r"history", r"memory", r"proof_gate", r"rca",
                       r"telemetry", r"ci$", r"_ci_", r"fork", r"mock_server", r"domain_pack")


class PaidSymbolChecks:
    package = ""

    def _lite_modules(self):
        import importlib
        import pkgutil
        pkg = importlib.import_module(self.package)
        mods = [pkg]
        for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            if info.name.endswith(".__main__"):
                continue  # importing __main__ would execute the CLI
            mods.append(importlib.import_module(info.name))
            if info.ispkg:
                self._subpackages = getattr(self, "_subpackages", []) + [info.name]
        return mods

    def test_no_paid_only_symbols_importable(self):
        import re
        pats = [re.compile(p, re.I) for p in PAID_SYMBOL_PATTERNS]
        leaks = []
        for mod in self._lite_modules():
            for name in dir(mod):
                if name.startswith("__"):
                    continue
                if any(p.search(name) for p in pats):
                    leaks.append("%s.%s" % (mod.__name__, name))
        self.assertEqual(leaks, [], "paid-only symbols importable from Lite: %s" % leaks)

    def test_no_paid_only_modules_importable(self):
        import importlib
        import pkgutil
        import re
        pkg = importlib.import_module(self.package)
        names = [i.name for i in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]
        bad = [n for n in names if any(re.search(p, n.rsplit(".", 1)[-1], re.I) for p in PAID_MODULE_PATTERNS)]
        self.assertEqual(bad, [], bad)
        for suffix in ("mcp_server", "swarm_mcp", "proof_gate", "rca", "telemetry", "sarif", "pr_comment",
                       "history", "perf_memory", "ci"):
            with self.assertRaises(ImportError, msg=suffix):
                importlib.import_module(self.package + "." + suffix)

    def test_paid_symbols_not_importable_by_name(self):
        import importlib
        for mod in self._lite_modules():
            for sym in ("to_sarif", "proof_alignment", "render_pr_comment", "pr_comment"):
                self.assertFalse(hasattr(mod, sym), "%s.%s" % (mod.__name__, sym))
