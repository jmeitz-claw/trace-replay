# TraceReplay Lite

Record what an AI agent did, replay it offline without calling the model, and diff a new run against the recording.

Free and MIT licensed. Runs locally on your computer with Python 3.9+ and no dependencies. No account, no telemetry.

## Quickstart

```bash
pip install trace-replay-cli
trace-replay demo
trace-replay record run.json -o golden.json --redact
trace-replay replay golden.json
trace-replay diff golden.json new-run.json
```

## What's included

- `trace-replay record TRACE -o golden.json` (or `import`) normalizes a trace into a cassette, with optional secret redaction.
- `trace-replay replay golden.json` replays recorded tool results offline.
- `trace-replay diff golden.json candidate.json` prints a readable diff and exits 1 on regression; `--json` gives JSON.
- `trace-replay validate` checks cassette integrity.
- `trace-replay demo` records, replays, injects a regression and diffs it.

## Upgrade

The paid edition adds the MCP server, the mock replay server, trace forking, replay history, SARIF, PR comment files, the GitHub Actions template and CI reporting: [TraceReplay on Gumroad](https://meitzcraft7.gumroad.com/l/pqxldu).

Source and docs: [https://github.com/jmeitz-claw/trace-replay](https://github.com/jmeitz-claw/trace-replay)
