# TraceReplay v1.0.0: benchmark on real public traces

Dataset: `nvidia/Open-SWE-Traces` v2.0. The corpus is 120 trajectories, 24 each from the claudecode, minisweagent, opencode, openhands, and sweagent splits. The cross-harness set is 55 trajectories covering 12 instances solved by up to 5 harnesses, which gives 101 cross-run pairs. Every corpus file matched its manifest SHA-256 (120/120).

Command: `PYTHONUNBUFFERED=1 python3 scripts/run_benchmark.py --label final`. Raw results are in `run-output/benchmark_final.json`. Earlier stages are in `benchmark_v1.json` through `benchmark_v4.json`.

## 1. The CPU hang

The first run (`--label v0`) spun at about 100% CPU for 26+ minutes and wrote 0 bytes. `v0_stdout.txt` and `v0_stderr.txt` are empty.

`faulthandler.dump_traceback_later(6, repeat=True)` captured the stack within 6 seconds (`run-output/hang_faulthandler_stack.txt`):

```
File "/usr/lib/python3.13/difflib.py", line 381 in find_longest_match
File "/usr/lib/python3.13/difflib.py", line 454 in get_matching_blocks
File "/usr/lib/python3.13/difflib.py", line 619 in ratio
File "/workspace/trace-replay/replay_engine.py", line 191 in _nearest
File "/workspace/trace-replay/replay_engine.py", line 170 in _call
File "/workspace/trace-replay/replay_engine.py", line 128 in call
File "/workspace/trace-replay/replay_engine.py", line 217 in replay_all
File "scripts/run_benchmark.py", line 88 in part1
```

**Root cause.** This was not regex backtracking. Whenever a replayed call missed, `CassetteReplayer._nearest` built a diagnostic "nearest recorded call" hint. For that hint it compared the requested arguments with every recorded call of the same tool using `difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()`. That comparison is quadratic, and worse on repetitive text. Real coding-agent arguments are large: 415 recorded calls in the corpus and cross set have arguments over 2 KB, and the largest is 15 KB. The benchmark's volatile perturbation makes strict replay miss on every call, and canonical replay miss often. So thousands of misses each triggered dozens of multi-KB quadratic comparisons. One trace alone (`claudecode_004`) took about 20 seconds just for its perturbed strict replay.

**Fix.**
- The nearest hint now uses a character-multiset similarity, equivalent to difflib's `quick_ratio`. It is computed from character counts that are cached per record, so each comparison costs O(alphabet) after a linear count. The hint is informational only, and no match decision depends on it.
- `--fuzzy` matching keeps the exact difflib ratio when both argument texts are at most 600 characters. Above that it uses a linear character 4-gram Dice coefficient.
- Canonical argument text is normalized once per record and cached.
- Regression guard: `PerformanceGuardTests` in `tests/test_trace_replay.py` replays 12 misses against 20 KB repetitive arguments, checks a 120 KB similarity input, and fails if the run takes more than a few seconds.

**Runtime.**

| Measurement | Before | After |
| --- | --- | --- |
| Full benchmark, `run_benchmark.py --label v0` | killed after 26+ min, 0 bytes output | **23.75 s** (`final`) |
| Strict replay of volatile-perturbed calls, first 14 corpus traces | 224.0 s, and the 240 s timeout hit before trace 15 | included in 3.7 s for all 120 traces |
| Strict replay of volatile-perturbed calls, all 120 traces | not reached | **3.7 s** |

## 2. Part 1: ingest, round trip, and deterministic replay (120 traces)

| Metric | Result |
| --- | --- |
| Traces parsed | 120/120, format `open_swe_traces`, 0 warnings |
| Cassettes valid | 120/120 |
| Cassette round trip identical | 120/120 |
| Steps in cassettes | 9,643 |
| Tool calls replayed per mode | 4,979 |
| Self-replay hits, strict / canonical / sequence | 4,979 / 4,979 / 4,979 (**100% hit rate**) |
| Exact recorded result returned at the same call index | 4,979 / 4,979 in every mode |
| Self-diff clean (no findings) | 120/120 |
| Outcomes | 72 success, 48 failure |

Every split is 24/24 on each of these checks.

## 3. Volatile-field perturbation false positives

Each trace was re-recorded with volatile noise: `/tmp/` rewritten to `/tmp/tmpXXXXXXXX/`, timestamps changed, and `timestamp`, `request_id`, and tool-call ids injected or changed.

| Metric | Before hardening (`v1`, after the hang fix) | After hardening (`final`) |
| --- | --- | --- |
| Part 1: perturbed diff PASS | 39/120 | **120/120** |
| Part 1: traces falsely flagged | **81/120** | **0/120** |
| Part 1: perturbed canonical replay hits | 4,350 / 4,979 (87.4%) | **4,979 / 4,979 (100%)** |
| Part 2: `control_volatile` flagged | **81/120** (CACHE_MISS + TOOL_ARG_DRIFT) | **0/120** |

**Cause.** The perturbation inserts a generated directory under `/tmp/`. The old temp-path rule replaced `/tmp/<generated dir>` with `<TMP>` but left a plain `/tmp/repro.py` unchanged. It also cut `/tmp/test_logical_id_validation.py` to `<TMP>.py`, while the inserted-directory form became `<TMP>/test_logical_id_validation.py`. **Fix:** generated `tmpXXXX/` directory segments directly under a temp root are dropped before the existing temp-path rule runs. Distinct stable scratch files such as `/tmp/foo` and `/tmp/bar` are still kept distinct.

Strict-mode perturbed hits are 0/4,979 both before and after. That is expected: strict mode compares exact arguments, and the injected `timestamp` and `request_id` keys change them.

## 4. Part 2: planted regressions (647 planted cases + 240 controls)

| Kind | Cases | Skipped | Detected | Recall |
| --- | --- | --- | --- | --- |
| dropped_tool_call | 120 | 0 | 120 | 1.00 |
| reordered_calls | 95 | 25 (no adjacent distinct single-call pair) | 95 | 1.00 |
| mutated_argument | 120 | 0 | 120 | 1.00 |
| unmocked_side_effect (git_push) | 120 | 0 | 120 | 1.00 |
| step_token_bloat | 120 | 0 | 120 | 1.00 |
| outcome_flip | 72 | 48 (golden not resolved) | 72 | 1.00 |
| control_identical | 120 | | 0 flagged | |
| control_volatile | 120 | | 0 flagged | |

**Precision 1.00, recall 1.00** (TP 647, FP 0, FN 0, TN 240). Before hardening, precision was 0.8887 because of the 81 volatile-control false positives, with recall 1.00.

## 5. Part 3: cross-harness divergence (12 instances, 55 traces, 101 pairs)

| Metric | Before (`v1`) | After (`final`) |
| --- | --- | --- |
| Pairs with a divergence | 101/101 | 101/101 |
| First divergence at candidate call 0 | 99 | 97 |
| Median / min / max first-divergence call | 0 / 0 / 2 | 0 / 0 / 2 |
| First-divergence types | DECISION_DIVERGENCE 69, TOOL_ARG_DRIFT 22, TOOL_SEQUENCE_DRIFT 10 | DECISION_DIVERGENCE 37, TOOL_ARG_DRIFT 38, TOOL_SEQUENCE_DRIFT 26 |
| Median aligned (matched) calls per pair | 0 | 11 |
| Same-outcome / mixed-outcome pairs | 97 / 4 | 97 / 4 |
| Warnings | 0 | 0 |

Findings from manual review:
- **Tool-name case (fixed).** Claude Code records `Bash`, `Read`, and `Edit`. The other harnesses record `bash`, `read`, and `edit`. Before the fix, every pair involving Claude Code was reported as a DECISION_DIVERGENCE at call 0 ("golden chose agent:Bash, candidate chose agent:bash"), and those pairs aligned 0 calls. Tool names now match case-insensitively. The median aligned calls per pair rose from 0 to 11.
- **Claude Code `description` label (fixed).** In 2 pairs (claudecode vs sweagent on flask-login pr403 and pip-licenses pr64), the first calls ran the identical command, but Claude Code's extra `description` label was reported as TOOL_ARG_DRIFT. `description` is now a volatile key.
- **Remaining divergences are real harness differences.** OpenHands uses `execute_bash` and `str_replace_editor` and works under `/workspace/<repo>__1.0`, while the others use `bash` under `/testbed`. So all 35 pairs involving OpenHands start with DECISION_DIVERGENCE. mini-SWE-agent and SWE-agent have no separate read tool, so Claude Code or OpenCode `read` calls show up as missing. Different harnesses also start with different exploration commands. All 101 pairs are correctly reported as different runs (verdict FAIL).

## 6. Hardening fixes applied to `/workspace/trace-replay/`

1. `replay_engine.py`: bounded nearest-match similarity, with cached canonical text and character counts. This fixes the hang.
2. `replay_engine.py`: bounded fuzzy similarity for large arguments.
3. `trace_ingest.py`: generated temp directories under temp roots are dropped during volatile normalization.
4. `replay_engine.py`: case-insensitive tool-name matching in replay and diff.
5. `trace_ingest.py`: `description` added to the volatile argument keys.
6. `tests/__init__.py` added, so `python3 -m unittest discover -v` from the project root finds the suite. Before this, it ran 0 tests.

## 7. Verification

- `python3 -W error -m unittest discover -v`: 72/72 pass on Python 3.13.5 and 72/72 pass on Python 3.9.25.
- Fresh venv, `pip install . && trace-replay demo`: exit 0 and `demo_ok=True` on both Python 3.13 and Python 3.9.
