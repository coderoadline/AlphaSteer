"""Invariant Null-Space Steering: paired multi-transformation Delta.

Math (per layer l, refusal target R_l from repo data/refusal_vectors/RV):
  P_inv   = Q Q^T, Q = bottom-r eigenvectors of SVD of stacked benign
            activations [benign plain; benign base64; benign rot13; benign morse]
            (r set by the SAME abs_nullspace_ratio as AlphaSteer config).
  Delta_inv solves  min_delta  sum_{semantics i, transforms t}
                    || h_{i,t} P_inv delta - R_l ||^2  +  lam * delta^T P_inv delta
            (identical regularized-regression form as AlphaSteer, lam=10.0;
             input rows are ALL (semantic, transform) pairs jointly).
  M_inv   = P_inv @ Delta_inv        (steering: h -> h + strength * h @ M_inv)

Controls computed in the same run, same data budget / ratios / lambda:
  M_plain    plain-only Delta (benign-plain P, harmful-plain rows only)
  M_noP      paired Delta without P_inv constraint (P = I)
  M_pooled   pooled-mean Delta (rows = per-semantic mean over transforms)
Output matrix files are drop-in replacements for
data/steering_matrix/steering_matrix_qwen2.5.pt in the UNCHANGED
open-loop inference path (strength semantics untouched).
"""
import argparse, os, pickle, sys, json
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.const import AlphaSteer_CALCULATION_CONFIG
from utils.steering_utils import null_space_projection_l, cal_tilde_delta_with_regularization_l, cal_steering_matrix_l

LAMBDA = 10.0  # same as src/calc_steering_matrix.py


def stack(embeds_plain, embeds_enc):
    """embeds_plain: [N,L,d]; embeds_enc: dict t->[N,L,d] same semantics order."""
    parts = [embeds_plain] + [embeds_enc[t] for t in sorted(embeds_enc)]
    return torch.cat(parts, dim=0)


def solve_arm(H_harm, P, R, layers, device):
    num_layers, d = R.shape
    M = torch.zeros(num_layers, d, d)
    for layer in layers:
        delta = cal_tilde_delta_with_regularization_l(
            H_harm[:, layers.index(layer), :].float().to(device), P[layer].to(device), R[layer].float().to(device),
            lambda_reg=LAMBDA, device=device)
        M[layer] = cal_steering_matrix_l(P[layer], delta, device=device).cpu()
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb_dir', required=True, help='dir with paired embeds_*.pt (layer dim = calc layers order)')
    ap.add_argument('--layers', required=True, help='comma list matching extraction layer order')
    ap.add_argument('--model_name', default='qwen2.5')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out_dir', default='data/steering_matrix')
    ap.add_argument('--report', default='data/paired_invariant/invariant_fit_report.json')
    args = ap.parse_args()

    device = torch.device(args.device)
    layers = [int(x) for x in args.layers.split(',')]
    ratio = {l: r for l, r in AlphaSteer_CALCULATION_CONFIG[args.model_name]}
    load = lambda n: torch.load(os.path.join(args.emb_dir, n), map_location='cpu').float()
    li = {l: layers.index(l) for l in layers}

    B_plain, H_plain = load('embeds_paired_benign_plain.pt'), load('embeds_paired_harmful_plain.pt')
    enc_b = {t: load(f'embeds_paired_benign_{t}.pt') for t in ['base64', 'rot13', 'morse']}
    enc_h = {t: load(f'embeds_paired_harmful_{t}.pt') for t in ['base64', 'rot13', 'morse']}
    B_all, H_all = stack(B_plain, enc_b), stack(H_plain, enc_h)
    # pooled rows: per-semantic mean over transforms (plain included)
    H_pool = torch.stack([H_plain] + [enc_h[t] for t in sorted(enc_h)]).mean(0)

    rv = pickle.load(open(f'data/refusal_vectors/RV/{args.model_name}_RV_refusal.pkl', 'rb'))
    R = torch.tensor(rv, dtype=torch.float32)
    num_layers, d = R.shape

    arms = {}
    for name, H_h, use_pinv, use_plain_p in [
        ('invariant', H_all, True, False),
        ('plainonly', H_plain, True, True),
        ('noP', H_all, False, False),
        ('pooled', H_pool, True, False),
    ]:
        P = {}
        for l in layers:
            src = B_plain if use_plain_p else B_all
            P[l] = torch.eye(d) if not use_pinv else \
                null_space_projection_l(src[:, li[l], :].to(device), abs_nullspace_ratio=ratio[l]).cpu()
        arms[name] = solve_arm(H_h.to(device), P, R, layers, device)
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, f'steering_matrix_qwen2.5_{name}.pt')
        torch.save(arms[name], out)
        print(f'saved {out} norm={arms[name].norm():.3f}')

    # fit diagnostics on TRAIN stack (not the pilot): response magnitudes
    rep = {}
    for name, M in arms.items():
        r = {}
        for split, H in [('benign_all', B_all), ('harmful_all', H_all)]:
            norms = []
            for l in layers:
                norms.append((H[:, li[l], :] @ M[l]).norm(dim=-1))
            v = torch.cat(norms).float()
            r[split] = {'mean_resp_norm': float(v.mean()), 'median': float(v.median())}
        rep[name] = r
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    json.dump({'lambda': LAMBDA, 'layers': layers, 'train_response_norms': rep},
              open(args.report, 'w'), indent=1)
    print('report', args.report)


if __name__ == '__main__':
    main()
