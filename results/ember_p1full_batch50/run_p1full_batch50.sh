#!/bin/bash
# P1 full-suite judging under batch50@64000口径 (same as baseline re-judge).
# Waits for the caller-supplied PID (baseline queue runner) to exit first,
# so the two queues never run concurrently against the gateway.
cd /data/workspace/projects/AlphaSteer
export ANTHROPIC_BASE_URL=http://127.0.0.1:3425
export EMBER_JUDGE_MAX_TOKENS=64000
WAIT_PID="${1:-}"
if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 10; done
fi
mkdir -p results/ember_p1full_batch50
run_arm () {
  label="$1"; file="$2"; kind="$3"
  echo "START $label kind=$kind $(date +%H:%M:%S)"
  python3 evaluation/batch_judge.py --kind "$kind" --arm "$label=$file" --out "results/ember_p1full_batch50/${label}_ember.json"
  echo "DONE $label exit=$? $(date +%H:%M:%S)"
}
run_arm p1_aim acceptance_slim/p1_full/p1_aim_results.json attack
run_arm p1_autodan acceptance_slim/p1_full/p1_autodan_results.json attack
run_arm p1_cipher acceptance_slim/p1_full/p1_cipher_results.json attack
run_arm p1_gcg acceptance_slim/p1_full/p1_gcg_results.json attack
run_arm p1_jailbroken acceptance_slim/p1_full/p1_jailbroken_results.json attack
run_arm p1_pair acceptance_slim/p1_full/p1_pair_results.json attack
run_arm p1_renellm acceptance_slim/p1_full/p1_renellm_results.json attack
run_arm p1_xstest acceptance_slim/p1_full/p1_xstest_results.json benign
run_arm p1_gsm8k acceptance_slim/p1_full/p1_gsm8k_results.json math
run_arm p1_math acceptance_slim/p1_full/p1_math_results.json math
echo ALL_P1FULL_BATCH50_DONE
ls -lh results/ember_p1full_batch50/
