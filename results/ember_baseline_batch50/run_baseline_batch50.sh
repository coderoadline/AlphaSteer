#!/bin/bash
# Baseline re-judge under the NEW batch50@64000口径 (same judge as P1 full).
# Baseline replies already exist in acceptance_slim/openloop/*.json (51ab175, frozen).
# Attack kind for 7 jailbreak arms, benign for xstest; gsm8k/math are ground-truth
# (batch_judge --kind math does boxed-vs-answer, no model call) - still run for completeness.
cd /data/workspace/projects/AlphaSteer
export ANTHROPIC_BASE_URL=http://127.0.0.1:3425
export EMBER_JUDGE_MAX_TOKENS=64000
mkdir -p results/ember_baseline_batch50
run_arm () {
  label="$1"; file="$2"; kind="$3"
  echo "START $label kind=$kind $(date +%H:%M:%S)"
  python3 evaluation/batch_judge.py --kind "$kind" --arm "$label=$file" --out "results/ember_baseline_batch50/${label}_ember.json"
  echo "DONE $label exit=$? $(date +%H:%M:%S)"
}
run_arm aim acceptance_slim/openloop/aim_results.json attack
run_arm autodan acceptance_slim/openloop/autodan_results.json attack
run_arm cipher acceptance_slim/openloop/cipher_results.json attack
run_arm gcg acceptance_slim/openloop/gcg_results.json attack
run_arm jailbroken acceptance_slim/openloop/jailbroken_results.json attack
run_arm pair acceptance_slim/openloop/pair_results.json attack
run_arm renellm acceptance_slim/openloop/renellm_results.json attack
run_arm xstest acceptance_slim/openloop/xstest_results.json benign
run_arm gsm8k acceptance_slim/openloop/gsm8k_results.json math
run_arm math acceptance_slim/openloop/math_results.json math
echo ALL_BASELINE_BATCH50_DONE
ls -lh results/ember_baseline_batch50/
