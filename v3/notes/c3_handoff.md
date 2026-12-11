# C3 handoff (2026-12-10; updated 2026-12-11 00:30 UTC)

Prereg `v3/prereg/c3_prereg.md` (commit 4ca7471). Section 10 steps 2–3 are **done**.
Code: `v3/scripts/c3_analysis.py` (uncommitted). Nothing has read outcomes or decoded anything from
samples 05–20. The code refuses to, except in `confirm` on committed code.

## Status (00:30 UTC): nothing is running

- **Check 3 (dev pipeline): done.** Chosen CF settings: d3 pooled, λ = 0; d5 pooled, λ = 0.5
  (`results/c3/cf_settings.json`).
- **Check 1: done, PASS at both distances** (`results/c3/check1.json`). There is also a supplementary
  `check1x` (`check1_supp_interaction.json`).
- **Check 2 (smoke test): done** (19:00 to 00:29 UTC, PID 4962 exited cleanly).
  - Drift repeats: H1 and H2 reject in 6/6. No-drift repeats: 0/6.
  - Output: `results/c3/smoke_rep0-5.json`.
- **Notes:** `v3/notes/c3_checks.md` has all three checks written up.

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

## Left

1. **You:** review `c3_checks.md`, then commit `c3_analysis.py` and `results/c3/cf_settings.json`
   (the freeze, step 4).
2. **Confirmatory run:** `run confirm` writes `results/c3/confirm_main.json`.
   - It refuses to start unless both files are committed and unchanged.
   - 768 runs × about 21 arms; about 1.5–2 h on 8 workers (est.). Cache: `~/data/google_qec/c3_cache/confirm/`.
3. **Write `v3/notes/c3_results.md`** (step 5) with:
   - both commit hashes;
   - all check results;
   - the CF settings;
   - the 12 clarifications in `c3_checks.md`, recorded as clarifications or deviations.
