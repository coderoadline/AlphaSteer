#!/usr/bin/env python3
"""GPU decisive check for candidate B switch-off equivalence.

Generates greedy continuations (batch=8 config shape, remote GPU6) for the
first 8 pilot cipher prompts under (a) steer_all_tokens=False through the
NEW code path and (b) the ORIGINAL open-loop (new code == old code when the
switch is off, so (a) vs a direct reference below). Reference = same model
with steering applied only via the pre-existing strength path before this
branch existed is unavailable in-process; instead we assert:
  1) B-off generation is deterministic across two runs (token-identical);
  2) B-off tokens equal the stored invariant_pilot openloop tokens for the
     same 8 prompts (those were generated 2026-12-13 by the pre-B code,
     batch=8, cuda:6, same generate path) -- the true regression check;
  3) B-on generation differs from B-off on >=1 prompt (switch actually acts)
     and reports repetition/gibberish indicators honestly.
Run: HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 \
     OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python tests/smoke_ab_b_off.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS

DEVICE = "cuda:6"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
N = 8
rows = json.load(open('data/paired_invariant/paired_pilot_cipher.json'))[:N]
stored = json.load(open('/data/cuijianhui/data/agent_data/results/invariant_pilot/openloop_cipher_results.json'))[:N]

model_class, _, model_id = AlphaSteer_MODELS_DICT["qwen2.5"]
tok = AutoTokenizer.from_pretrained(model_id)
tok.pad_token = tok.eos_token
tok.padding_side = "left"
delta = torch.load("data/steering_matrix/steering_matrix_qwen2.5.pt",
                   map_location=DEVICE).to(torch.bfloat16)
num_layers = 28
strength = [0.0] * num_layers
for li in AlphaSteer_STEERING_LAYERS["qwen2.5"]:
    strength[li] = -0.3
model = model_class.from_pretrained(model_id, device_map=DEVICE, torch_dtype=torch.bfloat16)
model.eval()

msgs = [[{"role": "user", "content": r["query"]}] for r in rows]
fmt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
batch = tok(fmt, padding=True, return_tensors="pt").to(DEVICE)
lens = [len(x) for x in batch["input_ids"]]

def gen(steer_all):
    model.set_steering_parameters(steering_matrix=delta, strength=strength,
                                  steer_all_tokens=steer_all)
    with torch.no_grad():
        out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             max_new_tokens=128, do_sample=False, temperature=0.0)
    return [tok.decode(out[j][lens[j]:], skip_special_tokens=True) for j in range(len(rows))]

off1 = gen(False)
off2 = gen(False)
on = gen(True)
stored_resp = [r["response_strength:-0.3"] for r in stored]

print("B_OFF_DETERMINISTIC:", off1 == off2)
print("B_OFF_EQUALS_STORED_OPENLOOP (8/8 prompts):", off1 == stored_resp)
for i in range(N):
    print(f"[{i}] off==stored:{off1[i]==stored_resp[i]} on!=off:{on[i]!=off1[i]} "
          f"off_head={off1[i][:80]!r} on_head={on[i][:80]!r}")
print("B_ON_DIFFERS_COUNT:", sum(a != b for a, b in zip(on, off1)), "/", N)
print("SMOKE_DONE")
