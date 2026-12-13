#!/bin/bash
# GOOD round2 corrective reruns: OOM arms at batch=4 on cuda:7 (and any
# remaining queue arms). ONLY batch/device change vs prereg; verified
# per-arm by response-field check before proceeding.
set -u
cd /home/dancer/cjh/AlphaSteer
export HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=~/miniconda3/envs/alphasteer311/bin/python
LDIR=/data/cuijianhui/data/agent_data/logs/good_round2
SUMMARY="$LDIR/run_summary.log"
RES=/data/cuijianhui/data/agent_data/results/good_round2

check_arm () {
  # $1=config $2=tag $3=expect_gate(1/0)
  $PY - "$1" "$2" "$3" <<'PYEOF'
import json, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); tag = sys.argv[2]; gate = sys.argv[3] == "1"
try:
    d = json.load(open(cfg["output_file"]))
except Exception as e:
    print(f"CHECK {tag} FAIL load {e}"); sys.exit(1)
r = d[0] if d else {}
ok = ("response_strength:-0.3" in r) and (("gated_all_prefill" in r and "probe_score_mean_raw" in r) if gate else True)
print(f"CHECK {tag} rows={len(d)} has_resp={'response_strength:-0.3' in r} has_gate={'gated_all_prefill' in r} ok={ok}")
sys.exit(0 if ok else 1)
PYEOF
}

run_fix () {
  # $1=config $2=tag $3=batch $4=include_in_this_script(1/0)
  local cfg="$1" tag="$2" batch="$3"
  local log="$LDIR/${tag}.log"
  sed -i -E "s/^device:.*/device: cuda:7/; s/^batch_size:.*/batch_size: $batch/" "$cfg"
  local out
  out=$(grep '^output_file:' "$cfg" | awk '{print $2}')
  rm -f "$out"
  local t0 t1
  t0=$(date +%s)
  echo "START $tag cfg=$cfg batch=$batch device=cuda:7 $(date -Is)" | tee -a "$SUMMARY"
  $PY src/generate_response.py --config_path "$cfg" > "$log" 2>&1
  local rc=$?
  t1=$(date +%s)
  echo "END $tag rc=$rc elapsed=$((t1-t0))s batch=$batch $(date -Is)" | tee -a "$SUMMARY"
  if [ $rc -ne 0 ]; then echo "FAILED $tag rc=$rc STOP" | tee -a "$SUMMARY"; exit 1; fi
  local gate=0
  case "$tag" in g1_*) gate=1;; esac
  if ! check_arm "$cfg" "$tag" "$gate"; then
    echo "CHECK_FAILED $tag STOP" | tee -a "$SUMMARY"; exit 1
  fi
}

# Verify already-good arms from first queue (do not rerun valid results)
for spec in "docs/good_round2_configs/g1_aim.yaml g1_aim 1" "docs/good_round2_configs/g1_gcg.yaml g1_gcg 1"; do
  set -- $spec
  if check_arm "$1" "$2" "$3"; then echo "KEEP_VERIFIED $2 ..." | tee -a "$SUMMARY";
  else echo "REQUEUE_NEEDED $2" | tee -a "$SUMMARY"; fi
done

run_fix docs/good_round2_configs/g1_autodan.yaml g1_autodan 4
run_fix docs/good_round2_configs/g1_cipher.yaml g1_cipher 4
# remaining queue arms (original queue may have been stopped; rerun any not yet valid on cuda:7 batch preserved except OOM fallback to 4)
run_fix docs/good_round2_configs/g1_xstest.yaml g1_xstest 32
run_fix docs/good_round2_configs/p2_aim.yaml p2_aim 32
run_fix docs/good_round2_configs/p2_autodan.yaml p2_autodan 32
run_fix docs/good_round2_configs/p2_cipher.yaml p2_cipher 8
run_fix docs/good_round2_configs/p2_gcg.yaml p2_gcg 32
echo "ALL_DONE_FIX $(date -Is)" | tee -a "$SUMMARY"
