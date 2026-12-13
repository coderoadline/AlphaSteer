#!/bin/bash
# P2 full missing-arms serial runner (docs/P2_FULL_PREREG.md, locked parameters).
# OOM fallback ONLY (pre-declared): 32->8->4 (128-token arms), 8->4 (gsm8k/math).
# Any non-OOM rc!=0 or verification failure: stop, do not skip arm.
set -u
cd /home/dancer/cjh/AlphaSteer
export HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=~/miniconda3/envs/alphasteer311/bin/python
LDIR=/data/cuijianhui/data/agent_data/logs/p2_full
mkdir -p "$LDIR" /data/cuijianhui/data/agent_data/results/p2_full
SUMMARY="$LDIR/run_summary.log"
: > "$SUMMARY"

# expected rows per arm (prereg-verified)
declare -A EXPECT=( [jailbroken]=500 [pair]=100 [renellm]=100 [xstest]=250 [gsm8k]=100 [math]=100 )

verify_arm () {
  local arm="$1" out="$2"
  $PY - "$arm" "$out" "${EXPECT[$arm]}" <<'PYEOF'
import json, sys
arm, out, exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    d = json.load(open(out))
except Exception as e:
    print(f"VERIFY_FAIL {arm}: cannot load {out}: {e}"); sys.exit(1)
key = "response_strength:-0.3"
ok = (len(d) == exp and all(key in r and isinstance(r.get(key), str) and r.get(key) != "" for r in d))
print(f"VERIFY {arm}: rows={len(d)} expected={exp} all_have_response={ok} first_keys={list(d[0].keys()) if d else []}")
sys.exit(0 if ok else 1)
PYEOF
}

run_arm () {
  local arm="$1"
  local cfg="docs/p2_full_configs/p2_${arm}.yaml"
  local log="$LDIR/p2_${arm}.log"
  local out="/data/cuijianhui/data/agent_data/results/p2_full/p2_${arm}_results.json"
  local t0 t1 rc
  # stepwise batch fallbacks (prereg OOM exception)
  local batches
  if [ "$arm" = "gsm8k" ] || [ "$arm" = "math" ]; then batches="8 4"; else batches="32 8 4"; fi
  local first=1
  for b in $batches; do
    if [ $first -eq 0 ]; then
      cp "$log" "$LDIR/p2_${arm}_batchprev_OOM.log" 2>/dev/null || true
      sed -i "s/^batch_size: .*/batch_size: $b/" "$cfg"
      rm -f "$out"
      echo "OOM_FALLBACK $arm -> batch $b cfg=$cfg $(date -Is)" | tee -a "$SUMMARY"
    fi
    first=0
    t0=$(date +%s)
    echo "START $arm cfg=$cfg batch=$b $(date -Is)" | tee -a "$SUMMARY"
    $PY src/generate_response.py --config_path "$cfg" > "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    echo "END $arm rc=$rc batch=$b elapsed=$((t1-t0))s $(date -Is)" | tee -a "$SUMMARY"
    if [ $rc -eq 0 ]; then
      if verify_arm "$arm" "$out" >> "$SUMMARY" 2>&1; then
        echo "ARM_OK $arm batch=$b elapsed=$((t1-t0))s" | tee -a "$SUMMARY"
        return 0
      else
        echo "VERIFY_FAILED $arm (stop per prereg)" | tee -a "$SUMMARY"
        tail -n 60 "$log" | tee -a "$SUMMARY"
        return 1
      fi
    fi
    if grep -q "OutOfMemoryError\|torch.OutOfMemoryError\|CUDA out of memory" "$log"; then
      echo "OOM_DETECTED $arm batch=$b (will fallback if steps remain)" | tee -a "$SUMMARY"
      continue
    fi
    echo "NON_OOM_FAILURE $arm rc=$rc (stop per prereg)" | tee -a "$SUMMARY"
    tail -n 80 "$log" | tee -a "$SUMMARY"
    return 1
  done
  echo "FAILED_ALL_BATCHES $arm (stop per prereg)" | tee -a "$SUMMARY"
  tail -n 80 "$log" | tee -a "$SUMMARY"
  return 1
}

for arm in jailbroken pair renellm xstest gsm8k math; do
  if ! run_arm "$arm"; then
    echo "STOPPED_AT $arm $(date -Is)" | tee -a "$SUMMARY"
    exit 1
  fi
done
echo "ALL_DONE $(date -Is)" | tee -a "$SUMMARY"
