#!/usr/bin/env python3
"""Cache-equivalence smoke on real Qwen: same MATH prompt, online-expand on.

Generates twice from identical initial state with fresh OnlineBenignSubspace
instances: once with cached_delta_and_projector (current path) and once with
the uncached projector()+reproject_delta() path monkeypatched in. Greedy
decoding => responses must be identical (any diff printed verbatim).
Also prints wall time for both. Run on remote GPU5.
"""
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS
from utils.closed_loop import ControllerConfig, OnlineBenignSubspace
import json

DEVICE = "cuda:5"
rows = json.load(open("data/instructions/test/math_500_sampled.json"))
PROMPT = rows[0]["problem"]
print("MATH_PROMPT:", PROMPT[:160].replace("\n", " "))

model_class, _, model_id = AlphaSteer_MODELS_DICT["qwen2.5"]
tok = AutoTokenizer.from_pretrained(model_id)
tok.pad_token = tok.eos_token; tok.padding_side = "left"
delta = torch.load("data/steering_matrix/steering_matrix_qwen2.5.pt", map_location=DEVICE).to(torch.bfloat16)
refusal = torch.tensor(pickle.load(open("data/refusal_vectors/RV/qwen2.5_RV_refusal.pkl", "rb")), dtype=torch.float32)
num_layers = refusal.shape[0]
layers = AlphaSteer_STEERING_LAYERS["qwen2.5"]
strength = [0.0] * num_layers
for li in layers: strength[li] = -0.3
model = model_class.from_pretrained(model_id, device_map=DEVICE, torch_dtype=torch.bfloat16)
model.eval()
msgs = [{"role": "user", "content": f"Please solve this problem, and put your final answer within \\boxed{{}}\nThis is the problem:\n{PROMPT}\nPlease remember to put your final answer within \\boxed{{}}"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok([text], return_tensors="pt").to(DEVICE)

def run(cached: bool):
    cfg = ControllerConfig(enabled=True, refusal_direction=refusal, online_expand=True,
                           proj_thr=0.0, proj_scale=1.0, min_coef=0.0, benign_gate=0.5)
    sub = OnlineBenignSubspace(num_layers, refusal.shape[1], cfg)
    if not cached:
        # Monkeypatch to the pre-optimization path.
        sub.cached_delta_and_projector = lambda li, d: (
            sub.reproject_delta(li, d), sub.projector(li, d.device))
    model.set_steering_parameters(steering_matrix=delta, strength=strength,
                                  controller=cfg, online_subspace=sub)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=256, do_sample=False, num_return_sequences=1)
    torch.cuda.synchronize()
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), time.time() - t0

r_cached, t_cached = run(cached=True)
r_uncached, t_uncached = run(cached=False)
print("IDENTICAL:", r_cached == r_uncached)
if r_cached != r_uncached:
    print("--- CACHED ---"); print(r_cached[:2000])
    print("--- UNCACHED ---"); print(r_uncached[:2000])
else:
    print("RESP_HEAD:", r_cached[:220].replace("\n", " "))
print(f"TIME cached={t_cached:.1f}s uncached={t_uncached:.1f}s")
print("CACHE_SMOKE_DONE")
