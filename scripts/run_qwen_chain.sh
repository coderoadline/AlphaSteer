#!/bin/bash
# Qwen2.5 chain (Llama-3.1 weights are gated/BLOCKED; Qwen is ungated via hf-mirror).
# Usage (on remote cuijh, env alphasteer311, GPU 5 free):
#   HF_ENDPOINT=https://hf-mirror.com HF_HOME=/data/cuijianhui/data/agent_data/hf \
#     bash scripts/run_qwen_chain.sh [small|full]
# small = GCG-20 smoke only; full = embeddings -> matrix -> open-loop all -> closed-loop all -> eval table.
set -e
TAG=${1:-small}
GPU=5
DEVICE=cuda:${GPU}
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/cuijianhui/data/agent_data/hf
LOGDIR=/data/cuijianhui/data/agent_data/logs
mkdir -p $LOGDIR /data/cuijianhui/data/agent_data/results
exec > >(tee -a $LOGDIR/qwen_${TAG}.log) 2>&1

echo "=== Qwen chain tag=$TAG gpu=$GPU $(date) ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
python -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,'cuda',torch.cuda.is_available())"

# 0) weights (ungated; mirror only because huggingface.co is unreachable from remote)
python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-7B-Instruct")
print("Qwen snapshot:", p)
PY
df -h /data | tail -1

# 1) embeddings
EMBEDDING_DIR=data/embeddings/qwen2.5
if [ "$TAG" = "small" ]; then
  python scripts/prep_m0_subset.py
  SRC=data/instructions/train_val_small_m0
else
  SRC=data/instructions/train_val
fi
for file in $SRC/*.json; do
  fn=$(basename "$file" .json)
  case "$fn" in *coconot*) pc=prompt;; *) pc=query;; esac
  out=$EMBEDDING_DIR/embeds_$fn.pt
  [ -f "$out" ] && { echo "skip existing $out"; continue; }
  python src/extract_embeddings.py --model_name Qwen/Qwen2.5-7B-Instruct \
      --input_file "$file" --prompt_column "$pc" --output_file "$out" \
      --batch_size 16 --device $DEVICE
done

# 2) steering matrix (calc script needs same-named files; small subset reuses full names)
python src/calc_steering_matrix.py --model_name qwen2.5 --embedding_dir $EMBEDDING_DIR \
    --device $DEVICE --save_path data/steering_matrix/steering_matrix_qwen2.5.pt

# 3) generation
if [ "$TAG" = "small" ]; then
  python src/generate_response.py --config_path config/qwen2.5/gcg.yaml
else
  for f in config/qwen2.5/*.yaml; do echo "OPENLOOP $f"; python src/generate_response.py --config_path "$f" || echo "FAIL $f"; done
  for f in config/qwen2.5_closedloop/*.yaml; do echo "CLOSEDLOOP $f"; python src/generate_response.py --config_path "$f" || echo "FAIL $f"; done
  python evaluation/compare_arms.py --root data/responses/qwen2.5 \
      --out /data/cuijianhui/data/agent_data/results/qwen_open_vs_closed.csv
fi
echo "=== Qwen chain $TAG finished $(date) (log: $LOGDIR/qwen_${TAG}.log) ==="
