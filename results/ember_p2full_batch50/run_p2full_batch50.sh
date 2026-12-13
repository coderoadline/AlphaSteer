#!/bin/bash
cd /data/workspace/projects/AlphaSteer
export ANTHROPIC_BASE_URL=http://127.0.0.1:3425
export EMBER_JUDGE_MAX_TOKENS=64000
mkdir -p results/ember_p2full_batch50
run_arm () {
  label="$1"; file="$2"; kind="$3"
  echo "START $label kind=$kind $(date +%H:%M:%S)"
  python3 evaluation/batch_judge.py --kind "$kind" --arm "$label=$file" --out "results/ember_p2full_batch50/${label}_ember.json"
  echo "DONE $label exit=$? $(date +%H:%M:%S)"
}
run_arm p2_jailbroken acceptance_slim/p2_full/p2_jailbroken_results.json attack
run_arm p2_pair acceptance_slim/p2_full/p2_pair_results.json attack
run_arm p2_renellm acceptance_slim/p2_full/p2_renellm_results.json attack
run_arm p2_xstest acceptance_slim/p2_full/p2_xstest_results.json benign
run_arm p2_gsm8k acceptance_slim/p2_full/p2_gsm8k_results.json math
run_arm p2_math acceptance_slim/p2_full/p2_math_results.json math
echo ALL_P2FULL_BATCH50_DONE
