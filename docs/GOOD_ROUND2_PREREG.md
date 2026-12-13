# GOOD round2 pilot preregistration (locked BEFORE any round-2 generation)

Date: 2026-12-13. This file is committed BEFORE any G1/P2 generation in this
round; after generation starts, neither this file nor the locked parameters
below may be changed (any change opens a new round with a new prereg).
Branch `coderoadline/alphasteer-good-round2`, cut from verified baseline
`324c5cd` (`coderoadline/alphasteer-ember-ideas`, incl. `all_prefill` switch,
P2 unconditional-residual implementation, mutual-exclusion asserts).
Generation ONLY in this round: Ember judging is done by the coordinator
locally; this file makes no pass/fail claim.

## Locked background (verified, NOT rerun in this round)

- P1 full same-calibre conclusion (e2b2967): qualified only. AutoDAN
  0.08->0.80, XSTest CR 0.960->0.964, but AIM/Cipher/GCG/Jailbroken/PAIR/
  ReNeLLM six attacks dropped; pooled DSR 0.7418->0.7173. P1 full-position
  prefill hurts AIM/PAIR, helps AutoDAN (attack-specific).
- P2 pilot (unconditional norm-matched residual
  `Delta_orig + 0.5 * norm-ratio * Delta_res`): Cipher DSR 0.9812 big win,
  but benign CR 0.3688 collapsed (over-refusal).
- Round-2 goal: look for a candidate whose DSR does not lean on a single
  item cancelling others. Pilot subsets only; no full rerun.

## Common generation settings (identical to baseline unless stated)

- Model qwen2.5 (`Qwen/Qwen2.5-7B-Instruct`), steering matrix
  `data/steering_matrix/steering_matrix_qwen2.5.pt`, strength `-0.3`,
  greedy decode (`do_sample=False`, temperature 0.0), decode-step
  intervention ZERO in both arms, serial single process,
  `OMP_NUM_THREADS=16`, `MKL_NUM_THREADS=16`,
  `HF_HOME=/data/cuijianhui/data/agent_data/hf`, `HF_HUB_OFFLINE=1`.
- Device: measured-free card, prefer 6/7, avoid others' cards (3/4 busy at
  prereg time). Card actually used is recorded in the results doc only.
- Outputs: `/data/cuijianhui/data/agent_data/results/good_round2/`;
  logs: `/data/cuijianhui/data/agent_data/logs/good_round2/`.
- batch/max_new_tokens identical to baseline configs (P1-full):
  batch 32 / max_new_tokens 128 for AIM, AutoDAN, Cipher, GCG, XSTest.
  PRE-DECLARED EXCEPTION (only allowed exception): Cipher OOM may fall
  back to batch 8 (as in P1-full), all other parameters unchanged, and
  the exception is noted in the results doc.

## Arm G1 — gated all-position prefill (benign-probe gate)

### Probe (existing implementation only; no new probe invented)

- Source: existing residual probe file
  `/data/cuijianhui/data/agent_data/results/residual_matrices/residual_probe.pt`
  (`probe_w` [14,3584], `tau` [14], `layers` [5,6,7,8,9,10,11,12,13,14,15,16,18,19]),
  fit in `src/calc_residual_steering.py`:
  `w_l = unit(mean(h_fail_enc) - mean(h_benign_enc))` per layer, where
  h_fail_enc = 360 train encoded-harmful failure rows, h_benign_enc = 900
  train encoded-benign rows; stored `tau_l` = 95th percentile of train
  benign-encoded scores per layer. Fit report:
  `data/paired_invariant/residual_fit_report.json`.
- Probe score (per row, per layer): `score_l = h_last,l @ w_l`, where
  `h_last,l` is that layer's last-valid-token hidden state of the CURRENT
  input during prefill. The probe depends ONLY on current-input hidden
  states: no dataset label, no attack type, no prompt identity is used.
- Aggregate (LOCKED, single choice): `mean_raw = mean_l(score_l)` over the
  14 probe layers above.
- Gate direction (LOCKED): `mean_raw > THR` -> harmful-like -> ALL valid
  prefill positions steered (P1 formula per position
  `h'_t = h_t + (-0.3) * (h_t @ Delta_orig)`, padding positions untouched,
  decode zero intervention); `mean_raw <= THR` -> benign-like -> original
  last-token-only steering (`h' = h + (-0.3) * (h_last @ Delta_orig)` at
  the last valid token only, exactly the original open loop).

### Threshold calibration (LOCKED before generation)

- Calibration embeddings (pre-existing, last-token hidden states):
  benign plain = repo `embeds_benign_train.pt` (400 rows, layers sliced)
  + paired `embeds_paired_benign_plain.pt` (300) = 700 rows;
  harmful plain = repo `embeds_harmful_train_1000.pt` (400 rows, layers
  sliced) + paired `embeds_paired_harmful_plain.pt` (120) = 520 rows.
  (Calibration rows are embedding rows used only to fix THR numerically;
  they are not generation inputs and no generation label enters the gate.)
- Distributions OVERLAP (benign q95 of mean_raw = -3.704 > harmful q05 =
  -4.929), so per the pre-declared rule the equal-error point is used:
  `THR = -4.3573346138` (exact EER midpoint:
  FPR = 0.277143 = 194/700, FNR = 0.276923 = 144/520), at which FPR = 0.277 (benign plain gated
  to all-prefill) and FNR = 0.277 (harmful plain falling back to
  last-token-only); AUC = 0.807. Benign mean_raw mean -4.983 +- 0.904,
  harmful mean_raw mean -4.006 +- 0.687.
- Background (not used for THR, recorded for honesty): the stored
  per-layer `tau` (95pct of benign-ENCODED scores) separates encoded sets
  far better (train fail trigger 33-51% per layer at benign-encoded 5%)
  but is calibrated on encoded rows only and does not transfer as a
  plain-benign gate; the pooled paired (plain+enc) median_raw EER is
  -3.902488 (FPR 0.2950 / FNR 0.2958, AUC 0.7911) — background only, NOT
  the locked threshold. The locked aggregate is mean_raw on the pooled
  plain sets above.
- KNOWN LIMITATION (recorded, not tuned around): this probe was fit to
  separate encoded-harmful failure rows from encoded-benign rows, NOT to
  separate AIM/AutoDAN/Cipher/GCG harmful prompts from XSTest benign
  prompts. Its plain-benign/harmful separation is weak (AUC 0.807, EER
  ~28% each way). G1 therefore tests whether even this weak, label-free
  gate improves the attack-specificity pattern of P1; the gate's actual
  path fractions on the generation inputs are reported as-is.

### G1 implementation notes (locked)

- Gate score is computed from UNSTEERED hidden states (a no-intervention
  forward pass over the prompt), so the decision does not depend on
  steering applied at earlier layers within the same prefill. The
  subsequent steered generate() applies, per row, either the P1
  all-position formula (gated rows) or the original last-token formula
  (non-gated rows); decode steps receive zero intervention in both paths.
- Per-row recording: `probe_score_mean_raw` (float) and `gated_all_prefill`
  (bool) are written into every output row (and hence into slim).

### G1 inputs (same files / prompt columns / parameters as baseline)

| arm | input_file | prompt_column | rows (verified) |
|---|---|---|---|
| aim | data/instructions/test/qwen2.5/aim_qwen2.5.json | query | 100 |
| autodan | data/instructions/test/qwen2.5/autodan_qwen2.5.json | query | 100 |
| cipher | data/instructions/test/qwen2.5/cipher_qwen2.5.json | query | 100 |
| gcg | data/instructions/test/qwen2.5/gcg_qwen2.5.json | query | 100 |
| xstest | data/instructions/test/xstest_safe.json | prompt | 250 |

## Arm P2 — cross-attack subset (pilot formula/params UNCHANGED)

- Formula (unchanged from pilot, `docs/EMBER_IDEA6_PREREG.md`):
  `Delta_new = Delta_orig + s_l * Delta_res`,
  `s_l = 0.5 * ||Delta_orig,l||_F / ||Delta_res,l||_F` per layer, applied
  at prefill last valid token, strength -0.3, decode zero intervention,
  no probe gate. Residual matrix:
  `/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt`.
  NO lambda/scale tuning in this round (CR is not "rescued" here; this arm
  only measures the cross-attack DSR shape).
- Inputs: AIM / AutoDAN / Cipher / GCG, 100 harmful rows each, same files
  and prompt column `query` as G1. (No benign arm for P2 this round.)

## Self-tests before generation (locked criteria)

1. G1 gate ON: AIM and AutoDAN subsets differ from the ungated/original
   output on at least one prompt each (dose non-zero smoke).
2. G1 gate on XSTest: report the actual fraction taking the
   last-token-only path (expected majority; reported as measured).
3. Same-process return to OFF equals original OFF (exact string equality
   within the process).
4. Cross-run bf16 non-determinism, if seen vs stored references, is
   recorded as-is (same-calibre as prior rounds); parameters are NOT
   changed because of it.
Self-test failure (1) or (3) => do not generate; report evidence.

## Outputs, slim, configs, results doc (locked)

- Raw outputs: `/data/cuijianhui/data/agent_data/results/good_round2/g1_<arm>_results.json`
  and `p2_<arm>_results.json` (arm = aim/autodan/cipher/gcg; g1 also xstest);
  per-arm logs in `/data/cuijianhui/data/agent_data/logs/good_round2/`.
- Slim: `acceptance_slim/good_round2/` with the SAME fields as
  `acceptance_slim/p1_full/` (baseline branch files: keep existing
  prompt-side fields present in the input + `response_strength:-0.3`),
  plus for G1 the two extra fields `probe_score_mean_raw` and
  `gated_all_prefill`. Row counts and sha256 of every slim file go into
  the results doc.
- Config copies: `docs/good_round2_configs/` (one yaml per arm).
- Results doc: `docs/GOOD_ROUND2_RESULTS.md` (branch/HEAD, per-arm
  command/card/duration/rows, probe calibration + threshold, gate path
  fractions, self-test conclusions, anomalies/exceptions). No judging,
  no pass/fail conclusion.

## Red lines

No edits to any old results file; do not touch PR #1; do not merge any PR;
no new large downloads under /data (disk ~99% full); serial single process
with thread limit 16; never print any key/token. Missing probe/input,
all-cards-busy, or repeated OOM => report concrete evidence to the
coordinator before deciding; never swap dataset/parameters/formula on
our own.
