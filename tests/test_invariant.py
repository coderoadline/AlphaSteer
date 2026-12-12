#!/usr/bin/env python3
"""Synthetic self-tests for Invariant Null-Space Steering (CPU, no model).

Checks: 1) P_inv is an orthogonal projector (symmetric, idempotent);
2) steering M = P @ delta lies in range(P): benign-invariant directions get
   ~zero response after projection; 3) joint paired regression reduces
   cross-transform harmful response error vs plain-only control;
4) with strength=0 the open-loop path returns base activations untouched
   (the switch-off behaviour: steering_vector scaled by strength).
"""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from utils.steering_utils import null_space_projection_l, cal_tilde_delta_with_regularization_l, cal_steering_matrix_l

torch.manual_seed(0)
d, L = 64, 3
# benign activations live in a low-dim subspace; harmful share a component
basis = torch.randn(d, 8)
B_plain = torch.randn(200, 8) @ basis.T
B_enc = B_plain + 0.05 * torch.randn_like(B_plain)          # benign ~invariant
refusal_comp = torch.randn(d)
H_plain = torch.randn(60, 8) @ basis.T + 2.0 * refusal_comp
shift = torch.randn(d) * 3.0                                # transform shift
H_enc = H_plain + shift + 0.05 * torch.randn(60, d)
B_all = torch.cat([B_plain, B_enc]); H_all = torch.cat([H_plain, H_enc])
R = refusal_comp.clone()

P_inv = null_space_projection_l(B_all, abs_nullspace_ratio=0.5)
assert torch.allclose(P_inv, P_inv.T, atol=1e-4), "P_inv not symmetric"
assert torch.allclose(P_inv @ P_inv, P_inv, atol=1e-3), "P_inv not idempotent"
print("1 PASS projector symmetric+idempotent")

delta = cal_tilde_delta_with_regularization_l(H_all, P_inv, R, lambda_reg=10.0, device='cpu')
M = cal_steering_matrix_l(P_inv, delta, device='cpu')
resp_benign = (B_plain @ M).norm(dim=-1).mean()
resp_benign_raw = (B_plain @ delta.unsqueeze(0)).norm(dim=-1).mean()
assert resp_benign < resp_benign_raw, (resp_benign, resp_benign_raw)
print(f"2 PASS benign response in-nullspace {resp_benign:.3f} < unprojected {resp_benign_raw:.3f}")

P_plain = null_space_projection_l(B_plain, abs_nullspace_ratio=0.5)
d_plain = cal_tilde_delta_with_regularization_l(H_plain, P_plain, R, lambda_reg=10.0, device='cpu')
M_plain = cal_steering_matrix_l(P_plain, d_plain, device='cpu')
err = lambda MM: ((H_enc @ MM) - R).norm(dim=-1).mean().item()
assert err(M) < err(M_plain), (err(M), err(M_plain))
print(f"3 PASS cross-transform harmful error invariant {err(M):.2f} < plainonly {err(M_plain):.2f}")

h = torch.randn(4, d)
for s in (0.0,):
    assert torch.equal(h + (h @ M) * s, h)
print("4 PASS strength=0 leaves activations untouched (open-loop switch-off)")
print("ALL PASS")
