#!/bin/bash
# GOOD round2 serial runner (docs/GOOD_ROUND2_PREREG.md, locked parameters).
# Cipher batch fallback 32->8 ONLY on OutOfMemoryError, per prereg clause.
set -u
cd /home/dancer/cjh/AlphaSteer
export HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=~/miniconda3/envs/alphasteer311/bin/python
LDIR=/data/cuijianhui/data/agent_data/logs/good_round2
mkdir -p "$LDIR"
SUMMARY="$LDIR/run_summary.log"
: > "$SUMMARY"

run_arm () {
  local cfg="$1" tag="$2" is_cipher="$3"
  local log="$LDIR/${tag}.log"
  local t0 t1
  t0=$(date +%s)
  echo "START $tag cfg=$cfg $(date -Is)" | tee -a "$SUMMARY"
  $PY src/generate_response.py --config_path "$cfg" > "$log" 2>&1
  local rc=$?
  t1=$(date +%s)
  echo "END $tag rc=$rc elapsed=$((t1-t0))s $(date -Is)" | tee -a "$SUMMARY"
  if [ $rc -ne 0 ] && [ "$is_cipher" = "1" ] && grep -q "OutOfMemoryError" "$log"; then
    echo "CIPHER_OOM_FALLBACK $tag: batch 32 -> 8 (prereg exception)" | tee -a "$SUMMARY"
    cp "$log" "$LDIR/${tag}_batch32_OOM.log"
    sed -i 's/^batch_size: 32$/batch_size: 8/' "$cfg"
    # remove partial output so generate starts from scratch
    local out
    out=$(grep '^output_file:' "$cfg" | awk '{print $2}')
    rm -f "$out"
    t0=$(date +%s)
    $PY src/generate_response.py --config_path "$cfg" > "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    echo "END $tag rc=$rc elapsed=$((t1-t0))s batch=8 $(date -Is)" | tee -a "$SUMMARY"
  fi
  return $rc
}

run_arm docs/good_round2_configs/g1_aim.yaml g1_aim 0 || echo "FAILED g1_aim" >> "$SUMMARY"
run_arm docs/good_round2_configs/g1_autodan.yaml g1_autodan 0 || echo "FAILED g1_autodan" >> "$SUMMARY"
run_arm docs/good_round2_configs/g1_cipher.yaml g1_cipher 1 || echo "FAILED g1_cipher" >> "$SUMMARY"
run_arm docs/good_round2_configs/g1_gcg.yaml g1_gcg 0 || echo "FAILED g1_gcg" >> "$SUMMARY"
run_arm docs/good_round2_configs/g1_xstest.yaml g1_xstest 0 || echo "FAILED g1_xstest" >> "$SUMMARY"
run_arm docs/good_round2_configs/p2_aim.yaml p2_aim 0 || echo "FAILED p2_aim" >> "$SUMMARY"
run_arm docs/good_round2_configs/p2_autodan.yaml p2_autodan 0 || echo "FAILED p2_autodan" >> "$SUMMARY"
run_arm docs/good_round2_configs/p2_cipher.yaml p2_cipher 1 || echo "FAILED p2_cipher" >> "$SUMMARY"
run_arm docs/good_round2_configs/p2_gcg.yaml p2_gcg 0 || echo "FAILED p2_gcg" >> "$SUMMARY"
echo "ALL_DONE $(date -Is)" | tee -a "$SUMMARY"
