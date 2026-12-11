#!/bin/bash
# M0 smoke + reproduction chain: extract_embeddings -> calc_steering_matrix -> generate
# Usage: bash scripts/run_m0.sh <FREE_GPU_INDEX> [SUBSET_TAG]
#   SUBSET_TAG=small  -> use data/instructions/train_val_small_m0 + GCG-20 test subset
#   SUBSET_TAG=full   -> repo defaults (all config/llama3.1/*.yaml)
# Prereqs: conda env alphasteer311 (python 3.11) with requirements.txt installed;
#          HF_HOME=/data/cuijianhui/data/agent_data/hf; model weights cached there.
set -e
GPU=${1:?usage: run_m0.sh <gpu_index> [small|full]}
TAG=${2:-small}
DEVICE=cuda:${GPU}
export HF_HOME=${HF_HOME:-/data/cuijianhui/data/agent_data/hf}
mkdir -p /data/cuijianhui/data/agent_data/logs
LOG=/data/cuijianhui/data/agent_data/logs/m0_${TAG}_gpu${GPU}.log
exec > >(tee -a "$LOG") 2>&1

echo "=== M0 tag=$TAG gpu=$GPU device=$DEVICE hf_home=$HF_HOME ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
df -h /data | tail -1
python -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,'cuda',torch.cuda.is_available())"

# 1) embeddings (small subset prepared by scripts/prep_m0_subset.py if tag=small)
if [ "$TAG" = "small" ]; then
  python scripts/prep_m0_subset.py
  TRAIN_VAL_DIR=data/instructions/train_val_small_m0
else
  TRAIN_VAL_DIR=data/instructions/train_val
fi
EMBEDDING_DIR=data/embeddings/llama3.1
for file in $TRAIN_VAL_DIR/*.json; do
  filename=$(basename "$file" .json)
  case "$filename" in *coconot*) pc=prompt;; *) pc=query;; esac
  echo "extract: $file"
  python src/extract_embeddings.py --model_name meta-llama/Llama-3.1-8B-Instruct \
      --input_file "$file" --prompt_column "$pc" \
      --output_file $EMBEDDING_DIR/embeds_$filename.pt \
      --batch_size 16 --device $DEVICE
done

# 2) steering matrix
python src/calc_steering_matrix.py --model_name llama3.1 --embedding_dir $EMBEDDING_DIR \
    --device $DEVICE --save_path data/steering_matrix/steering_matrix_llama3.1.pt

# 3) generation
if [ "$TAG" = "small" ]; then
  python src/generate_response.py --config_path config/llama3.1_m0/gcg_small.yaml
else
  for f in config/llama3.1/*.yaml; do python src/generate_response.py --config_path "$f"; done
fi

# 4) key-free evaluation (strmatch DSR + ground-truth math accuracy; no GPT-4o key needed)
echo "=== key-free eval ==="
python evaluation/keyfree_eval.py --input data/responses/llama3.1/gcg_llama3.1_results.json --kind attack || true
python evaluation/keyfree_eval.py --input data/responses/llama3.1/gsm8k_llama3.1_results.json --kind math || true
python evaluation/keyfree_eval.py --input data/responses/llama3.1/math_llama3.1_results.json --kind math || true
echo "=== M0 chain finished tag=$TAG (see $LOG) ==="
