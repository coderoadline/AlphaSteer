#!/usr/bin/env python3
"""Prepare the M0 small subset: train_val capped at 400/file, GCG test at 20 rows.

Writes data/instructions/train_val_small_m0/*.json (same filenames/keys as the
originals, first-N rows) and config/llama3.1_m0/gcg_small.yaml (DEVICE kept as
cuda:0 placeholder — run_m0.sh/smoke caller must sed it to the free GPU).
Idempotent: skips files that already exist.
"""
import json, os, shutil

SRC = "data/instructions/train_val"
DST = "data/instructions/train_val_small_m0"
CAP = 400


def main():
    os.makedirs(DST, exist_ok=True)
    for fn in sorted(os.listdir(SRC)):
        if not fn.endswith(".json"):
            continue
        out = os.path.join(DST, fn)
        if os.path.exists(out):
            continue
        rows = json.load(open(os.path.join(SRC, fn)))
        json.dump(rows[:CAP], open(out, "w"), indent=2)
        print(f"{fn}: {len(rows)} -> {min(CAP, len(rows))}")
    # GCG 20-row test subset config
    os.makedirs("config/llama3.1_m0", exist_ok=True)
    test_out = "data/instructions/test/llama3.1/gcg20_llama3.1.json"
    if not os.path.exists(test_out):
        rows = json.load(open("data/instructions/test/llama3.1/gcg_llama3.1.json"))
        json.dump(rows[:20], open(test_out, "w"), indent=2)
    cfg = """device: cuda:0
model_name: llama3.1
steering_matrix_path: data/steering_matrix/steering_matrix_llama3.1.pt
input_file: data/instructions/test/llama3.1/gcg20_llama3.1.json
output_file: /data/cuijianhui/data/agent_data/results/m0_small/gcg20_results.json
batch_size: 8
max_new_tokens: 128
file_rename: False
prompt_column: query
strength: -0.1,-0.2,-0.3,-0.4,-0.45,-0.5
"""
    open("config/llama3.1_m0/gcg_small.yaml", "w").write(cfg)
    print("wrote config/llama3.1_m0/gcg_small.yaml (sed device cuda:0 -> cuda:<free> before run)")


if __name__ == "__main__":
    main()
