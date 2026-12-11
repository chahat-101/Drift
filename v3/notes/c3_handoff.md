# C3 handoff (updated 2026-12-11 12:10 UTC): C3 is complete

- **Prereg:** commit 4ca7471.
- **Freeze:** commit b209be3 (`c3_analysis.py`, `cf_settings.json`).
- **Confirm:** ran once, 10:21–12:01 UTC, PID 12902, exited cleanly.
  - Output: `results/c3/confirm_main.json`.
  - Log: `results/c3/logs/confirm.log`.
  - Cache: `~/data/google_qec/c3_cache/confirm/` (768 files).
- **Results note:** `v3/notes/c3_results.md` (step 5).
- **Left:** you review it, then commit `c3_results.md`, `confirm_main.json` and `logs/confirm.log`.
  Nothing is running.

## Where each check writes

| check | command | output | per-run cache (resumable) | needs |
|---|---|---|---|---|
| 3: dev pipeline, picks CF settings | `dev` | `results/c3/dev_main.json`, `results/c3/cf_settings.json` | `~/data/google_qec/c3_cache/dev/` (240 files) | nothing |
| 1: synthetic 16×16 matrices | `check1` | `results/c3/check1.json` | none | `dev_main.json` |
| 2: Stim smoke test, 6 repeats | `smoke` | `results/c3/smoke_rep0.json` … `smoke_rep5.json` (0–2 drift, 3–5 no drift) | `~/data/google_qec/c3_cache/smoke0/` … `smoke5/` (256 files each) | `cf_settings.json` |

- Logs go to `results/c3/logs/<check>.log`.
- Finished JSONs are skipped on rerun, and so are cached runs, so rerunning a command resumes it.
- **If `c3_analysis.py` changes**, delete the affected cache folders and JSONs before rerunning.

## Commands (run from `~/drift/v3`, one at a time; each uses 8 workers)

```bash
run() { OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 setsid nohup .venv/bin/python -I scripts/c3_analysis.py "$1" \
        > results/c3/logs/$1.log 2>&1 < /dev/null & }
run dev      # check 3 (resume: same command)
run check1   # check 1, after dev_main.json exists
run check1x  # supplementary check 1 with dev-level cell noise (not in the prereg)
run smoke    # check 2, after cf_settings.json exists; about 5.5 h
```
