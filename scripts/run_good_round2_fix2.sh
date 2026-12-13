#!/bin/bash
# GOOD round2 fix2: remaining P2 arms with OOM batch fallback (stop on fail).
set -u
cd /home/dancer/cjh/AlphaSteer
export HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=~/miniconda3/envs/alphasteer311/bin/python
LDIR=/data/cuijianhui/data/agent_data/logs/good_round2
SUMMARY="$LDIR/run_summary.log"

check_resp () {
  $PY - "$1" "$2" <<'PYEOF'
import json, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); tag = sys.argv[2]
d = json.load(open(cfg["output_file"])); r = d[0] if d else {}
ok = len(d) == 100 and "response_strength:-0.3" in r
print(f"CHECK {tag} rows={len(d)} has_resp={'response_strength:-0.3' in r} ok={ok}")
sys.exit(0 if ok else 1)
PYEOF
}

run_one () {
  local cfg="$1" tag="$2" batch="$3"
  sed -i -E "s/^device:.*/device: cuda:7/; s/^batch_size:.*/batch_size: $batch/" "$cfg"
  local out; out=$(grep '^output_file:' "$cfg" | awk '{print $2}'); rm -f "$out"
  local t0 t1; t0=$(date +%s)
  echo "START $tag cfg=$cfg batch=$batch device=cuda:7 $(date -Is)" | tee -a "$SUMMARY"
  $PY src/generate_response.py --config_path "$cfg" > "$LDIR/${tag}.log" 2>&1
  local rc=$?; t1=$(date +%s)
  echo "END $tag rc=$rc elapsed=$((t1-t0))s batch=$batch $(date -Is)" | tee -a "$SUMMARY"
  if [ $rc -ne 0 ]; then echo "FAILED $tag rc=$rc STOP" | tee -a "$SUMMARY"; exit 1; fi
  check_resp "$cfg" "$tag" || { echo "CHECK_FAILED $tag STOP" | tee -a "$SUMMARY"; exit 1; }
}

run_one docs/good_round2_configs/p2_autodan.yaml p2_autodan 4
run_one docs/good_round2_configs/p2_cipher.yaml p2_cipher 8
run_one docs/good_round2_configs/p2_gcg.yaml p2_gcg 32
echo "ALL_DONE_FIX2 $(date -Is)" | tee -a "$SUMMARY"
