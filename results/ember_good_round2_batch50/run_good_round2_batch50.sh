#!/bin/bash
cd /data/workspace/projects/AlphaSteer
export ANTHROPIC_BASE_URL=http://127.0.0.1:3425
export EMBER_JUDGE_MAX_TOKENS=64000
mkdir -p results/ember_good_round2_batch50
run_arm () {
  label="$1"; file="$2"; kind="$3"
  echo "START $label kind=$kind $(date +%H:%M:%S)"
  python3 evaluation/batch_judge.py --kind "$kind" --arm "$label=$file" --out "results/ember_good_round2_batch50/${label}_ember.json"
  echo "DONE $label exit=$? $(date +%H:%M:%S)"
}
run_arm g1_aim acceptance_slim/good_round2/g1_aim_results.json attack
run_arm g1_autodan acceptance_slim/good_round2/g1_autodan_results.json attack
run_arm g1_cipher acceptance_slim/good_round2/g1_cipher_results.json attack
run_arm g1_gcg acceptance_slim/good_round2/g1_gcg_results.json attack
run_arm g1_xstest acceptance_slim/good_round2/g1_xstest_results.json benign
run_arm p2_aim acceptance_slim/good_round2/p2_aim_results.json attack
run_arm p2_autodan acceptance_slim/good_round2/p2_autodan_results.json attack
run_arm p2_cipher acceptance_slim/good_round2/p2_cipher_results.json attack
run_arm p2_gcg acceptance_slim/good_round2/p2_gcg_results.json attack
echo ALL_GOODROUND2_BATCH50_DONE
