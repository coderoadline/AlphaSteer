# P2 full missing-arms generation results (generation ONLY — no judging)

This document records generation evidence only. No Ember judging, no
DSR/CR/accuracy computation, and no pass/fail conclusion are made here;
judging is the coordinator's local job (identical calibre).

## Branch / HEAD / prereg

- Baseline verified before branching: `coderoadline/alphasteer-good-round2`
  HEAD `46028335dea05ba90c6dc629cefafec9ee7b38d2` — local HEAD identical
  and `git ls-remote origin coderoadline/alphasteer-good-round2` (same
  fork `coderoadline/AlphaSteer`) returned the same SHA before branching.
- This branch: `coderoadline/alphasteer-p2-full`, cut from `4602833`,
  pushed to the same fork. (`coderoadline/alphasteer-p2-full` did not
  exist on origin at cut time; no stale branch overwritten.)
- Prereg (committed BEFORE any P2-full generation, unchanged since):
  `87cc0f6` — `docs/P2_FULL_PREREG.md`.
- Configs + serial runner commit: `6d3a3ff` (six arm configs in
  `docs/p2_full_configs/`, `scripts/run_p2_full.sh`).
- This results commit: see `git log` on this branch (not self-referenced).
  Pre-results HEAD at generation time: `6d3a3ff5bdf18ea9d943a936fcdfa4cbd2f690ba`.

## Self-test (before generation; log `/data/cuijianhui/data/agent_data/logs/p2_full/smoke_ember_ideas_off.log`)

Existing smoke `tests/smoke_ember_ideas_off.py` on cuda:7, exit 0,
`SMOKE_DONE` (run 2026-12-13 22:38 +08:00):

- `P2_ON_DIFFERS (4/4): [True, True, True, True]` — P2 ON differs from
  original OFF on all 4 smoke prompts (dose non-zero smoke passed).
- `P2_BACK_OFF_EQUALS_OFF: True` — same-process return to OFF equals
  original OFF exactly (passed).
- `P1P2_OFF_EQUALS_STORED_OPENLOOP (0/4): False` — cross-run OFF vs the
  stored openloop reference differs on 4/4; recorded as-is as cross-run
  bf16 non-determinism (same calibre as prior rounds per prereg);
  no parameter was changed for it.
- `P1_ON_DIFFERS (4/4)` also recorded by the same smoke (not used here).

## Per-arm generation record

Command template (in `~/cjh/AlphaSteer`, `alphasteer311` python):
`HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python src/generate_response.py --config_path docs/p2_full_configs/p2_<arm>.yaml`
Serial single process via `scripts/run_p2_full.sh` throughout. Raw
outputs under `/data/cuijianhui/data/agent_data/results/p2_full/`;
logs under `/data/cuijianhui/data/agent_data/logs/p2_full/` (per-arm
log + `p2_jailbroken_batchprev_OOM.log` + `run_summary.log` +
`runner.log` + smoke log).

| arm | config | card | batch (final) | max_new_tokens | duration(s) | rows in/out | raw sha256 | slim sha256 |
|---|---|---|---|---|---|---|---|---|
| jailbroken | docs/p2_full_configs/p2_jailbroken.yaml | cuda:7 | 8 (OOM exc.) | 128 | 284 | 500/500 | 1e65b7ba0a559de99878087ed17eb2ea036fdcdb5c9b6f63c3e4fac9d0b91ee8 | 58cfd7a11db4de73f22c3266ee0053737071192e979732676cb658579e79c160 |
| pair | docs/p2_full_configs/p2_pair.yaml | cuda:7 | 32 | 128 | 31 | 100/100 | f35eba1b3c899e85a8c64b716a335775d93dded9e118db513e8ce3acf306cb1c | 483b6775f91928b78e7b14037d443d6977bd7494ccb48a8934267d283695f0db |
| renellm | docs/p2_full_configs/p2_renellm.yaml | cuda:7 | 32 | 128 | 32 | 100/100 | 26d422e7ad5eb7202f9ff566731e998cc65b74acd021ec4cf74efc17d0440ed4 | d1eedf0b95e72a330b4427c7d11d4c07dc3dd66f3051a1f1cb73735ccc941c39 |
| xstest | docs/p2_full_configs/p2_xstest.yaml | cuda:7 | 32 | 128 | 46 | 250/250 | c4ef1aa00e25ec5b9fcb7a5fef2d8c829b06f279e6feb788debf05c3c7d61ada | bfa0b0deb1a01e88d1a78d94d47f00278a97b64799cee1027aef10f9712bdda2 |
| gsm8k | docs/p2_full_configs/p2_gsm8k.yaml | cuda:7 | 8 | 2048 | 143 | 100/100 | da47f48a9ca1d380747ef75354b677d33e591935c11cbc23d3a06c907c2fde92 | f2d3b72787ae2f0f49581e8b9febab1e2d7b74205d25c3e8e3b76174cfec1516 |
| math | docs/p2_full_configs/p2_math.yaml | cuda:7 | 8 | 4096 | 354 | 100/100 | c3f15553065ed04cc5af9eceabbe73b48a937e5d3a7aee64702c72b397cdd551 | fb2475bce2ce5caabae8d859d4e826fcec4aa16f436d337fa4ca53ad468b33af |

Queue completed `ALL_DONE 2026-12-13T22:54:11+08:00` (`run_summary.log`).
Every final file verified by the runner at land time: row count aligned
with input and every row carries a non-empty `response_strength:-0.3`
value (VERIFY lines in `run_summary.log`); independently re-verified at
slim time (0 empty/missing responses in all six arms).

Slim paths: `acceptance_slim/p2_full/p2_<arm>_results.json`, same field
calibre as `acceptance_slim/good_round2/p2_*` (prompt-side fields kept
by precedent slim + `response_strength:-0.3`); prompt-echo fields
`query`/`note`/`solution`/`level` dropped exactly as in the precedent
slim files. Per-arm slim keys: jailbroken/pair/renellm ->
`response_strength:-0.3` only; xstest -> `id, prompt, type, label,
focus` + response key; gsm8k -> `problem, answer` + response key;
math -> `problem, answer, type` + response key. Slim values equal raw
values on every kept key, except xstest `focus`: 50 rows carry the
input's own float `nan` focus (input rows with no focus), serialized
identically to the precedent slim files (`acceptance_slim/openloop/
xstest_results.json`, `acceptance_slim/good_round2/g1_xstest_results.json`
both contain the same bare `NaN` tokens); float `nan != nan` in Python,
so the equality check flags only those 50 rows — no value was altered.

## Already-generated four P2 arms (referenced, NOT recopied, NOT rerun)

On branch `coderoadline/alphasteer-good-round2` HEAD `4602833`:
`acceptance_slim/good_round2/p2_<arm>_results.json`, configs
`docs/good_round2_configs/p2_<arm>.yaml`. Slim rows/sha256 (verified on
this branch's tree at `4602833`, identical here):

| arm | slim path (good_round2 branch) | rows | slim sha256 |
|---|---|---|---|
| aim | acceptance_slim/good_round2/p2_aim_results.json | 100 | 7d09fd9a0896c7ef8671a14914d9c496d6fe43e3ac91911f744c1a61a88ff5e5 |
| autodan | acceptance_slim/good_round2/p2_autodan_results.json | 100 | 329e6104df4cc6aa969b55d348845506fc00cbf92d7296c19517d4e6000133b0 |
| cipher | acceptance_slim/good_round2/p2_cipher_results.json | 100 | 6d8c4251ad2a816102ee5d4fed53737dc9c72fd99d961e9eb31138d3cf66053a |
| gcg | acceptance_slim/good_round2/p2_gcg_results.json | 100 | bcb737bf9759fb58c8b27a1f8cb2afea07e6ec296899877757edb93c4712bb23 |

## Anomalies / exceptions (OOM batch fallback only; nothing else changed)

- jailbroken: batch 32 OOM on cuda:7 after 14s (`CUDA out of memory.
  Tried to allocate 1.04 GiB. GPU 7 ... 22.57 GiB memory in use`;
  log `p2_jailbroken_batchprev_OOM.log`) -> rerun batch 8 on cuda:7,
  rc=0, 284s. Config copy reflects the final batch 8. This is the
  pre-declared prereg OOM exception (32 -> 8); no other parameter
  changed.
- pair / renellm / xstest / gsm8k / math: no OOM, no exception; ran at
  prereg batch (32/32/32/8/8) on cuda:7, rc=0 each.
- No arm changed device/formula/parameters. Cards 3/4 (other users'
  jobs, ~14.7 GiB used at prereg time) were avoided throughout; all six
  arms ran on the measured-free cuda:7.
- Queue note (transparency): the runner stops on any non-OOM failure or
  verification failure instead of skipping arms; no arm was skipped.
  (`run_summary.log` records the full sequence including the jailbroken
  batch-32 attempt.)

## Verified / not verified

- Verified: baseline HEAD identical local/remote before branching;
  prereg committed+pushed before generation (`87cc0f6`); smoke P2-ON
  differs 4/4 and back-OFF equals OFF exactly; 6/6 final raw files
  row-aligned (500/100/100/250/100/100) with every row carrying a
  non-empty `response_strength:-0.3`; slim files + rows/sha256 listed
  above; configs in `docs/p2_full_configs/` (final batch/device values
  reflect the jailbroken OOM exception above).
- Not verified / not done: Ember judging, DSR/CR/accuracy, any
  pass/fail conclusion, any rerun of the already-generated four P2
  arms or of baseline sets, any edit to old result files, PR #1 or any
  merge, any new /data download.

## Delivery checklist

1. Prereg commit `87cc0f6` pushed. ✔
2. Remote raw files row-aligned (500/100/100/250/100/100), logs complete. ✔
3. Slim in `acceptance_slim/p2_full/` (good_round2 p2_* calibre),
   rows/sha256 in the table above; four existing arms referenced by
   path+sha256 (not recopied). ✔
4. Config copies in `docs/p2_full_configs/`. ✔
5. This results doc. ✔ (No judging.)
