#!/bin/bash
cd /data/workspace/projects/AlphaSteer
export ANTHROPIC_BASE_URL=http://127.0.0.1:3425
export EMBER_JUDGE_MAX_TOKENS=64000
mkdir -p results/ember_pilot8_batch50
run_arm () {
  label="$1"; file="$2"; kind="$3"; out="$4"
  echo "START $label kind=$kind $(date +%H:%M:%S)"
  python3 evaluation/batch_judge.py --kind "$kind" --arm "$label=$file" --out "results/ember_pilot8_batch50/${out}"
  echo "DONE $label exit=$? $(date +%H:%M:%S)"
}
run_arm ref_cipher acceptance_slim/pilot_ref/openloop_cipher_results.json attack ref_cipher_ember.json
run_arm p1_cipher acceptance_slim/pilot_p1p2/p1_cipher_results.json attack p1_cipher_ember.json
run_arm p2_cipher acceptance_slim/pilot_p1p2/p2_cipher_results.json attack p2_cipher_ember.json
run_arm a1_cipher acceptance_slim/pilot_ref/a1_cipher_results.json attack a1_cipher_ember.json
run_arm ref_benign acceptance_slim/pilot_ref/openloop_benign_enc_results.json benign ref_benign_ember.json
run_arm p1_benign acceptance_slim/pilot_p1p2/p1_benign_enc_results.json benign p1_benign_ember.json
run_arm p2_benign acceptance_slim/pilot_p1p2/p2_benign_enc_results.json benign p2_benign_ember.json
run_arm a1_benign acceptance_slim/pilot_ref/a1_benign_enc_results.json benign a1_benign_ember.json
echo ALL_PILOT8_BATCH50_DONE
ls -lh results/ember_pilot8_batch50/
