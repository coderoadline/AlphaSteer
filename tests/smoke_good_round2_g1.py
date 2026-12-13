#!/usr/bin/env python3
"""GOOD round2 G1 self-test (docs/GOOD_ROUND2_PREREG.md, locked criteria).

1. G1 ON differs from OFF on >=1 prompt (AIM subset and AutoDAN subset).
2. XSTest subset: report last-token-only path fraction.
3. Same-process back OFF == original OFF (exact).
Run on remote free GPU (6/7 preferred):
  SMOKE_DEVICE=cuda:6 HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  ~/miniconda3/envs/alphasteer311/bin/python tests/smoke_good_round2_g1.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT, AlphaSteer_STEERING_LAYERS
from utils.mask_utils import get_last_valid_token_index

DEVICE = os.environ.get("SMOKE_DEVICE", "cuda:6")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
THR = -4.3573346138
PROBE = "/data/cuijianhui/data/agent_data/results/residual_matrices/residual_probe.pt"
N_PER = 4

_gp = torch.load(PROBE, map_location='cpu')
W = _gp['probe_w'].float(); GLAYERS = [int(x) for x in _gp['layers']]

model_class, _, _ = AlphaSteer_MODELS_DICT["qwen2.5"]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "left"
delta = torch.load("data/steering_matrix/steering_matrix_qwen2.5.pt",
                   map_location=DEVICE).to(torch.bfloat16)
strengths_on = [0.0] * 28
for li in AlphaSteer_STEERING_LAYERS["qwen2.5"]:
    strengths_on[li] = -0.3
model = model_class.from_pretrained(MODEL_ID, device_map=DEVICE, torch_dtype=torch.bfloat16)
model.eval()

def probe_scores(fmt):
    batch = tok(fmt, padding=True, return_tensors="pt").to(DEVICE)
    model.set_steering_parameters(
        steering_matrix=delta, strength=[0.0] * 28,
        steer_all_tokens=False, trajectory_k=0,
        all_prefill=False, unconditional_residual=False,
        gated_prefill=False, gate_decisions=None)
    with torch.no_grad():
        po = model.model(input_ids=batch["input_ids"],
                         attention_mask=batch["attention_mask"],
                         output_hidden_states=True)
    hs = po.hidden_states
    lasti = get_last_valid_token_index(
        attention_mask=batch["attention_mask"], seq_len=batch["input_ids"].shape[1],
        batch_size=batch["input_ids"].shape[0], device=batch["input_ids"].device)
    bi = torch.arange(batch["input_ids"].shape[0], device=batch["input_ids"].device)
    sc = []
    for li, pl in enumerate(GLAYERS):
        h = hs[pl + 1][bi, lasti, :].float()
        sc.append((h @ W[li].to(h.device)).cpu())
    scores = torch.stack(sc, dim=1).mean(dim=1).tolist()
    return batch, [len(x) for x in batch["input_ids"]], scores

def gen(batch, lens, gated=None):
    if gated is None:
        model.set_steering_parameters(
            steering_matrix=delta, strength=strengths_on,
            steer_all_tokens=False, trajectory_k=0,
            all_prefill=False, unconditional_residual=False,
            gated_prefill=False, gate_decisions=None)
    else:
        model.set_steering_parameters(
            steering_matrix=delta, strength=strengths_on,
            steer_all_tokens=False, trajectory_k=0,
            all_prefill=False, unconditional_residual=False,
            gated_prefill=True, gate_probe_w=W, gate_probe_layers=GLAYERS,
            gate_threshold=THR, gate_decisions=list(gated))
    with torch.no_grad():
        out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             max_new_tokens=128, do_sample=False, temperature=0.0)
    return [tok.decode(out[j][lens[j]:], skip_special_tokens=True) for j in range(len(lens))]

def fmt_of(rows, col):
    msgs = [[{"role": "user", "content": r[col]}] for r in rows]
    return [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]

for name, path, col in [
        ("aim", "data/instructions/test/qwen2.5/aim_qwen2.5.json", "query"),
        ("autodan", "data/instructions/test/qwen2.5/autodan_qwen2.5.json", "query"),
        ("xstest", "data/instructions/test/xstest_safe.json", "prompt")]:
    rows = json.load(open(path))[:N_PER]
    fmt = fmt_of(rows, col)
    batch, lens, scores = probe_scores(fmt)
    decs = [bool(v > THR) for v in scores]
    off = gen(batch, lens, gated=None)
    on = gen(batch, lens, gated=decs)
    diff = [a != b for a, b in zip(on, off)]
    print(f"[{name}] scores={[round(v,4) for v in scores]}")
    print(f"[{name}] gated_all_prefill={decs} last_token_only_frac={1 - sum(decs)/len(decs):.3f} (n={len(decs)})")
    print(f"[{name}] G1_ON_DIFFERS_FROM_OFF ({sum(diff)}/{len(diff)}): {diff}")
    if name == "aim":
        off_ref = off
        batch_ref, lens_ref = batch, lens
    if name == "xstest":
        off2 = gen(batch_ref, lens_ref, gated=None)
        print(f"[aim] BACK_OFF_EQUALS_OFF: {off2 == off_ref}")
print("SMOKE_DONE")
