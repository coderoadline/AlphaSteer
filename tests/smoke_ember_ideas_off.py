#!/usr/bin/env python3
"""Ember P1/P2 OFF regression + ON smoke (docs/EMBER_IDEA6_PREREG.md; 4 prompts).

1. P1 OFF and P2 OFF (both flags False/absent) == stored openloop, 4/4 equal.
2. P1 ON / P2 ON differ from OFF on >=1/4 (dose non-zero smoke; not a verdict).
Run on remote GPU (free card 6/7 preferred):
  SMOKE_DEVICE=cuda:6 HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  ~/miniconda3/envs/alphasteer311/bin/python tests/smoke_ember_ideas_off.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS

DEVICE = os.environ.get("SMOKE_DEVICE", "cuda:6")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
N = 4
RES_M = "/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt"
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
Mres = torch.load(RES_M, map_location='cpu').to(torch.bfloat16)

msgs = [[{"role": "user", "content": r["query"]}] for r in rows]
fmt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
batch = tok(fmt, padding=True, return_tensors="pt").to(DEVICE)
lens = [len(x) for x in batch["input_ids"]]

def gen(all_prefill=False, uncond=False):
    model.set_steering_parameters(
        steering_matrix=delta, strength=strength,
        residual_matrix=(Mres if uncond else None),
        residual_probe_w=None, residual_tau=None, residual_layers=None,
        all_prefill=all_prefill, unconditional_residual=uncond)
    with torch.no_grad():
        out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             max_new_tokens=128, do_sample=False, temperature=0.0)
    return [tok.decode(out[j][lens[j]:], skip_special_tokens=True) for j in range(len(rows))]

off = gen(False, False)
stored_resp = [r["response_strength:-0.3"] for r in stored]
eq = [a == b for a, b in zip(off, stored_resp)]
print(f"P1P2_OFF_EQUALS_STORED_OPENLOOP ({sum(eq)}/{N}): {all(eq)} eq={eq}")

p1 = gen(True, False)
d1 = [a != b for a, b in zip(p1, off)]
print(f"P1_ON_DIFFERS ({sum(d1)}/{N}): {d1}")
for i in range(N):
    print(f"[p1-{i}] off_head={off[i][:60]!r} on_head={p1[i][:60]!r}")

p2 = gen(False, True)
d2 = [a != b for a, b in zip(p2, off)]
print(f"P2_ON_DIFFERS ({sum(d2)}/{N}): {d2}")
for i in range(N):
    print(f"[p2-{i}] off_head={off[i][:60]!r} on_head={p2[i][:60]!r}")

# back OFF after ON must return to open loop (flags are explicit bools now)
off2 = gen(False, False)
print(f"P2_BACK_OFF_EQUALS_OFF: {off2 == off}")
print("SMOKE_DONE")
