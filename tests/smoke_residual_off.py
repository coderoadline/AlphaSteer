#!/usr/bin/env python3
"""Residual-off regression + probe-gate identity (locked prereg self-tests).

1. residual OFF (matrix/probe absent) == stored openloop, 8/8 token-equal.
2. residual ON: rows where NO calc layer triggers must equal openloop
   row-for-row (untriggered => bit-identical original steering).
Run on remote GPU (free card):
  HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python tests/smoke_residual_off.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS

DEVICE = os.environ.get("SMOKE_DEVICE", "cuda:0")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
N = 8
RES_M = "/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt"
RES_P = "/data/cuijianhui/data/agent_data/results/residual_matrices/residual_probe.pt"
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

probe = torch.load(RES_P, map_location='cpu')
Mres = torch.load(RES_M, map_location='cpu').to(torch.bfloat16)

def gen(on):
    if on:
        model.set_steering_parameters(
            steering_matrix=delta, strength=strength,
            residual_matrix=Mres, residual_probe_w=probe['probe_w'],
            residual_tau=probe['tau'], residual_layers=[int(x) for x in probe['layers']])
    else:
        model.set_steering_parameters(
            steering_matrix=delta, strength=strength,
            residual_matrix=None, residual_probe_w=None,
            residual_tau=None, residual_layers=None)
    # NOTE: setter None does not clear a previously-set residual arm;
    # off-run goes FIRST below so no clearing is needed.
    with torch.no_grad():
        out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             max_new_tokens=128, do_sample=False, temperature=0.0)
    trig_any = [False] * len(rows)
    for ly in model.model.layers:
        t = getattr(ly, 'debug_probe_trigger', []) or []
        for j in range(min(len(rows), len(t))):
            trig_any[j] = trig_any[j] or bool(t[j])
    return [tok.decode(out[j][lens[j]:], skip_special_tokens=True) for j in range(len(rows))], trig_any

off, _ = gen(False)
on, trig = gen(True)
stored_resp = [r["response_strength:-0.3"] for r in stored]
print("RESIDUAL_OFF_EQUALS_STORED_OPENLOOP (8/8):", off == stored_resp)
ok_untrig = all(on[j] == off[j] for j in range(N) if not trig[j])
print(f"UNTRIGGERED_ROWS ({sum(1 for t in trig if not t)}/{N}) EQUAL OPENLOOP:", ok_untrig)
for i in range(N):
    print(f"[{i}] off==stored:{off[i]==stored_resp[i]} trig_any:{trig[i]} on!=off:{on[i]!=off[i]} "
          f"off_head={off[i][:60]!r} on_head={on[i][:60]!r}")
print("RESIDUAL_ON_DIFFERS_COUNT:", sum(a != b for a, b in zip(on, off)), "/", N)
print("SMOKE_DONE")
