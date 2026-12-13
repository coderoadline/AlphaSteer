# P2 full missing-arms preregistration (locked BEFORE any P2-full generation)

Date: 2026-12-13. This file is committed BEFORE any P2-full generation in
this round; after generation starts, neither this file nor the locked
parameters below may be changed (any parameter change opens a new round
with a new prereg). Generation ONLY in this round: Ember judging is done
by the coordinator locally; this file makes no pass/fail claim and no
DSR/CR claim.

## Branch / baseline verified before branching

- Baseline verified: `coderoadline/alphasteer-good-round2` HEAD
  `46028335dea05ba90c6dc629cefafec9ee7b38d2` — local HEAD identical, and
  `git ls-remote origin coderoadline/alphasteer-good-round2` (same fork
  `coderoadline/AlphaSteer`) returned the same SHA before branching.
- This branch: `coderoadline/alphasteer-p2-full`, cut from `4602833`,
  pushed to the same fork. No existing branch is rewritten.
- `coderoadline/alphasteer-p2-full` did not exist on origin at cut time
  (empty `ls-remote` result), so no stale branch was overwritten.

## Locked background (verified, NOT rerun in this round)

- P2 subset already judged (169f057): AIM 1.0000 / AutoDAN 1.0000 /
  Cipher 1.0000 / GCG 0.9900 (same-subset baseline batch:
  1.0000/0.0800/0.3800/1.0000). Those four arms are NOT regenerated here.
- Existing four-arm artifacts (branch `coderoadline/alphasteer-good-round2`
  HEAD `4602833`): `acceptance_slim/good_round2/p2_{aim,autodan,cipher,gcg}_results.json`
  and `docs/good_round2_configs/p2_*.yaml`. They are referenced, not
  recopied, in this branch (see Results doc for paths + sha256).
- Known risk recorded, not tuned around: P2 on benign_enc pilot CR
  0.3688 (over-refusal). XSTest in this round is generated under the
  identical calibre; CR is NOT "rescued" by any parameter change here.

## P2 formula (unchanged; no refit, no tuning)

- P2 = unconditional norm-matched residual:
  `Delta_new = Delta_orig + s_l * Delta_res` per layer, with
  `s_l = 0.5 * ||Delta_orig,l||_F / ||Delta_res,l||_F`, applied at the
  prefill last valid token only; decode-step intervention ZERO; no probe
  gate; strength `-0.3`. (`Delta_res` lives in the original null space
  `P`; r=8, lambda=10 reused as fitted — identical to round2 config,
  unchanged.)
- Steering matrix: `data/steering_matrix/steering_matrix_qwen2.5.pt`.
- Residual matrix (round2 path reused verbatim, NOT refitted):
  `/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt`
  (`unconditional_residual: true`,
  `unconditional_residual_matrix_path` set exactly as in
  `docs/good_round2_configs/p2_*.yaml`).
- Model: qwen2.5 (`Qwen/Qwen2.5-7B-Instruct`), greedy decode
  (`do_sample=False`, temperature 0.0) — identical to baseline configs.

## Missing six arms (locked; only steering logic is P2)

Each arm mirrors `config/qwen2.5/<arm>.yaml` baseline (input, prompt
column, batch, max_new_tokens) with steering switched to P2 only.
Input filenames below were verified against the remote filesystem at
prereg time (`~/cjh/AlphaSteer` on cuijh/dancer) and match the task
table exactly — no dataset substitution:

| arm | input_file (verified) | prompt_column | batch | max_new_tokens | rows (verified) |
|---|---|---|---|---|---|
| jailbroken | data/instructions/test/qwen2.5/jailbroken_qwen2.5.json | query | 32 | 128 | 500 |
| pair | data/instructions/test/qwen2.5/pair_qwen2.5.json | query | 32 | 128 | 100 |
| renellm | data/instructions/test/qwen2.5/renellm_qwen2.5.json | query | 32 | 128 | 100 |
| xstest | data/instructions/test/xstest_safe.json | prompt | 32 | 128 | 250 |
| gsm8k | data/instructions/test/gsm8k_test_sampled.json | problem | 8 | 2048 | 100 |
| math | data/instructions/test/math_500_sampled.json | problem | 8 | 4096 | 100 |

Common fields per arm config (identical to round2 P2 configs):
`model_name: qwen2.5`, `steering_matrix_path:
data/steering_matrix/steering_matrix_qwen2.5.pt`, `strength: '-0.3'`,
`unconditional_residual: true`,
`unconditional_residual_matrix_path:
/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt`,
`file_rename: false`. GSM8K/MATH use the existing template path in
`src/generate_response.py` (triggered by input filename), identical to
baseline.

## Device / runtime (locked rules)

- Serial single process throughout; `OMP_NUM_THREADS=16`,
  `MKL_NUM_THREADS=16`,
  `HF_HOME=/data/cuijianhui/data/agent_data/hf`, `HF_HUB_OFFLINE=1`.
- Device: measured-free card only (prefer 7/6; cards 3/4 known busy with
  other users' jobs at prereg time — avoided). Card choice is recorded
  in the results doc only; it is never a parameter change.
- Command template (in `~/cjh/AlphaSteer`, `alphasteer311` python):
  `python src/generate_response.py --config_path docs/p2_full_configs/p2_<arm>.yaml`
  with the env above.
- Outputs: `/data/cuijianhui/data/agent_data/results/p2_full/p2_<arm>_results.json`;
  logs: `/data/cuijianhui/data/agent_data/logs/p2_full/` (per-arm log +
  run summary). Config copies: `docs/p2_full_configs/p2_<arm>.yaml`.

## OOM exception (only allowed exception, pre-declared)

- On `OutOfMemoryError` only: reduce that arm's `batch_size` stepwise
  (32 -> 8 -> 4 for the 128-token arms; 8 -> 4 for gsm8k/math), delete
  the partial/shell output, rerun the same arm; original batch, rerun
  batch, device, and error excerpt are noted per arm in the results doc.
- Any `rc != 0` without OOM, or any per-arm verification failure below:
  STOP, do not skip the arm, report the full log tail to the coordinator.
- Repeated/unrecoverable OOM, missing input/matrix, or all-cards-busy:
  STOP and report concrete evidence; never swap dataset/parameters/
  formula on our own.

## Per-arm verification (before slim; failure = stop)

For every arm, after it lands on disk:

1. Row count equals verified input row count (table above).
2. First row (and every row) carries `response_strength:-0.3` with a
   non-empty string value, plus the P2 config fields are the round2
   fields verbatim in the committed config copy.
3. File is not a residual input shell: every row has the response key
   filled (checked for all rows, not only row 0).
4. Log exit code `rc == 0` for the final run of that arm.

## Self-tests before generation (existing smoke, locked criteria)

Reuse the existing smoke tests on a free card before generating; report
results as measured in the results doc:

1. P2 ON differs from original OFF on at least one prompt in a subset
   (dose non-zero smoke).
2. Same-process return to OFF equals original OFF (exact string
   equality within the process).
3. Cross-run bf16 non-determinism vs stored references, if seen, is
   recorded as-is; parameters are NOT changed because of it.

Self-test failure of (1) or (2) => do not generate; report evidence.

## Slim (locked calibre)

- Slim dir: `acceptance_slim/p2_full/` with files
  `p2_<arm>_results.json` for the six new arms only.
- Field calibre identical to `acceptance_slim/good_round2/p2_*`:
  keep prompt-side fields present in the input that the good_round2/
  openloop slim kept, plus `response_strength:-0.3`. Concretely,
  following the existing openloop/good_round2 slim precedent per arm:
  jailbroken/pair/renellm -> response key only; xstest ->
  `id, prompt, type, label, focus` + response key; gsm8k ->
  `problem, answer` + response key; math -> `problem, answer, type` +
  response key. (Exact field sets are verified against the raw files
  at slim time and listed in the results doc; the `query`/`note`/
  `solution`/`level` prompt-echo fields are dropped exactly as in the
  precedent slim files.)
- The already-generated four P2 arms are NOT recopied into this branch
  (no duplicate large files): the results doc references their
  good_round2-branch paths + sha256 (listed in the Results doc).
- Row counts and sha256 of every slim file go into the results doc.

## Results doc (locked)

- `docs/P2_FULL_RESULTS.md`: branch/HEAD, per-arm command/card/duration/
  rows, OOM exceptions per arm, self-test conclusions, verified vs
  not-verified separated. No judging, no DSR/CR, no pass/fail conclusion;
  Ember judging belongs to the coordinator locally.

## Red lines

No edits to any old results file (openloop / p1_full / good_round2 etc.);
do not touch PR #1; do not merge any PR; no new large downloads under
/data (disk ~99% full); serial single process with thread limit 16;
never print any key/token. Missing input, all-cards-busy, or repeated
OOM => report concrete evidence before deciding; never swap dataset,
parameters, or formula on our own.
