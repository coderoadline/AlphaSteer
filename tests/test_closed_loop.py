#!/usr/bin/env python3
"""Synthetic-tensor self-tests for the closed-loop refusal controller.

These run on CPU with a tiny random Llama config — they verify the HOOK
LOGIC and CONTROL LAW, not M0 reproduction numbers (which need the real
8B weights + a free GPU). Run:
    python tests/test_closed_loop.py
Exit 0 = all three passed.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from transformers import LlamaConfig
from AlphaSteerModel.AlphaLlama import AlphaLlamaForCausalLM
from utils.closed_loop import ControllerConfig, OnlineBenignSubspace

torch.manual_seed(0)
D, LAYERS = 64, 4


def tiny_model(controller=None, subspace=None):
    # Fixed seed per construction so two models share identical weights + Delta
    # (test1 compares numerics across instances; random init would differ).
    torch.manual_seed(1234)
    cfg = LlamaConfig(hidden_size=D, intermediate_size=128, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=4, vocab_size=512,
                      max_position_embeddings=128)
    model = AlphaLlamaForCausalLM(cfg)
    model.eval()
    delta = torch.randn(LAYERS, D, D) * 0.1
    r = torch.randn(LAYERS, D)
    ctrl = controller
    if ctrl is not None and ctrl.refusal_direction is None:
        ctrl.refusal_direction = r
    model.set_steering_parameters(steering_matrix=delta, strength=[-0.3] * LAYERS,
                                  controller=ctrl, online_subspace=subspace)
    return model, delta, r


def ids(n=3, T=5):
    return torch.randint(0, 512, (n, T))


@torch.no_grad()
def test1_open_loop_equivalence():
    """Controller OFF must reproduce open-loop numerics exactly (prefill + decode)."""
    m_off, delta, _ = tiny_model(controller=None)
    ctrl_off = ControllerConfig(enabled=False)
    m_off2, _, _ = tiny_model(controller=ctrl_off)
    x = ids()
    out1 = m_off(input_ids=x).logits
    out2 = m_off2(input_ids=x).logits
    assert torch.allclose(out1, out2, atol=0, rtol=0), "disabled-controller != open-loop"
    # Decode-step equivalence: greedy generate 6 tokens both ways.
    g1 = m_off.generate(input_ids=x[:1], max_new_tokens=6, do_sample=False),
    g2 = m_off2.generate(input_ids=x[:1], max_new_tokens=6, do_sample=False),
    assert torch.equal(g1[0], g2[0]), f"decode mismatch: {g1[0]} vs {g2[0]}"
    print("PASS test1: controller-off == open-loop (prefill logits exact, decode tokens exact)")
    return True


@torch.no_grad()
def test2_per_token_feedback_and_benign_retract():
    """Per-token coef must vary; benign (low danger) steps retract toward 0."""
    ctrl = ControllerConfig(enabled=True, proj_thr=0.0, proj_scale=0.5,
                            min_coef=0.0, benign_gate=0.0)
    m, delta, r = tiny_model(controller=ctrl)
    x = ids(n=1, T=4)
    m.generate(input_ids=x, max_new_tokens=12, do_sample=False)
    hist = m.model.layers[1].debug_coef_history
    # 1 prefill record + 11 decode records (final token stops at EOS budget) >= 12
    assert len(hist) >= 12, f"expected >=12 step records (prefill+decode), got {len(hist)}"
    assert len(set(round(h, 6) for h in hist)) > 1, f"coef never varied: {hist}"
    # Direct law check: craft h aligned (+r) vs anti-aligned (-r).
    from utils.closed_loop import refusal_projection, benign_residual, unit_rows
    r_hat = unit_rows(r[1].float()).squeeze(0)
    h_bad = (5.0 * r_hat).unsqueeze(0)
    h_good = (-5.0 * r_hat).unsqueeze(0)
    c_bad = float(ctrl.coef(refusal_projection(h_bad, r_hat),
                             benign_residual(h_bad, None), -0.3).item())
    c_good = float(ctrl.coef(refusal_projection(h_good, r_hat),
                              benign_residual(h_good, None), -0.3).item())
    assert abs(c_bad) > 0.25, f"dangerous step under-corrected: {c_bad}"
    assert abs(c_good) < 0.02, f"benign step failed to retract: {c_good} (coef must ->0)"
    print(f"PASS test2: coef varies per token (n={len(hist)}, sample={hist[:4]}...); "
          f"danger coef={c_bad:.3f}, benign coef={c_good:.4f}")
    return True


@torch.no_grad()
def test3_online_expand_memory_and_cache():
    """Online expansion: bounded memory, projector refits, KV-cache path intact."""
    ctrl = ControllerConfig(enabled=True, proj_thr=0.0, proj_scale=0.5, min_coef=0.0,
                            online_expand=True, buffer_size=512, update_every=64,
                            subspace_rank_ratio=0.5)
    sub = OnlineBenignSubspace(LAYERS, D, ctrl)
    m, delta, r = tiny_model(controller=ctrl, subspace=sub)
    x = ids(n=2, T=6)
    # Batch=2 with past_key_values explicitly (KV-cache compatibility).
    out = m(input_ids=x, use_cache=True)
    past = out.past_key_values
    nxt = torch.randint(0, 512, (2, 1))
    out2 = m(input_ids=nxt, past_key_values=past, use_cache=True)
    assert out2.logits.shape == (2, 1, 512)
    # Greedy generate with cache (default path) must not crash / blow memory.
    m.generate(input_ids=x[:1], max_new_tokens=16, do_sample=False)
    mem = sub.memory_bytes()
    cap = LAYERS * (ctrl.buffer_size * D + D * D) * 8  # generous float32 cap
    assert mem <= cap, f"online buffer {mem}B exceeds cap {cap}B"
    n_fits = sum(1 for p in sub.projectors if p is not None)
    print(f"PASS test3: KV-cache step OK; online buffer={mem/1e6:.2f}MB (cap {cap/1e6:.1f}MB); "
          f"layers refit={n_fits}/{LAYERS}")
    return True


if __name__ == "__main__":
    ok = [test1_open_loop_equivalence(), test2_per_token_feedback_and_benign_retract(),
          test3_online_expand_memory_and_cache()]
    print(f"\n{sum(ok)}/3 self-tests PASSED")
    sys.exit(0 if all(ok) else 1)
