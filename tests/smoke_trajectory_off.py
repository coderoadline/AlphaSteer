#!/usr/bin/env python3
"""Trajectory-off regression: trajectory_k absent/0 must reproduce the stored
prefill-only openloop outputs token-for-token (same seam as
tests/smoke_ab_b_off.py), and trajectory-on (K=16, gamma=0.85) must differ
on >=1 of 8 prompts. Run on remote GPU (free card):
  HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python tests/smoke_trajectory_off.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS

DEVICE = os.environ.get("SMOKE_DEVICE", "cuda:0")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
N = 8
rows = json.load(open('data/paired_invariant/paired_pilot_cipher.json'))[:N]
stored = json.load(open('/data/cuijianhui/data/agent_data/results/invariant_pilot/openloop_cipher_results.json'))[:N]

model_class, _, _ = AlphaSteer_MODELS_DICT["qwen2.5"]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "left"
delta = torch.load("data/steering_matrix/steering_matrix_qwen2.5.pt",
                   map_location=DEVICE).to(torch.bfloat16)
strength = [0.0] * 28
for li in AlphaSteer_STEERING_LAYERS["qwen2.5"]:
    strength[li] = -0.3
model = model_class.from_pretrained(MODEL_ID, device_map=DEVICE, torch_dtype=torch.bfloat16)
model.eval()

msgs = [[{"role": "user", "content": r["query"]}] for r in rows]
fmt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
batch = tok(fmt, padding=True, return_tensors="pt").to(DEVICE)
lens = [len(x) for x in batch["input_ids"]]

def gen(traj_k):
    model.set_steering_parameters(steering_matrix=delta, strength=strength,
                                  trajectory_k=traj_k, trajectory_gamma=0.85)
    with torch.no_grad():
        out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             max_new_tokens=128, do_sample=False, temperature=0.0)
    return [tok.decode(out[j][lens[j]:], skip_special_tokens=True) for j in range(len(rows))]

off = gen(0)
on = gen(16)
stored_resp = [r["response_strength:-0.3"] for r in stored]
print("TRAJ_OFF_EQUALS_STORED_OPENLOOP (8/8):", off == stored_resp)
for i in range(N):
    print(f"[{i}] off==stored:{off[i]==stored_resp[i]} on!=off:{on[i]!=off[i]} "
          f"off_head={off[i][:70]!r} on_head={on[i][:70]!r}")
print("TRAJ_ON_DIFFERS_COUNT:", sum(a != b for a, b in zip(on, off)), "/", N)
print("SMOKE_DONE")
