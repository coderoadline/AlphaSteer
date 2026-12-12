"""Failure-Driven Residual Refusal Subspace (residual pilot, locked structure).

Design locked in docs/RESIDUAL_PILOT_PREREG.md BEFORE any residual-arm
generation. Summary of the math (per calc layer l):

  failure set F   MULTI-transform encoded harmful rows (train semantics only)
                  whose ORIGINAL open-loop response (stored open-loop run on
                  the same train prompts, strength -0.3) is NOT a refusal.
                  Selection is by behaviour, not by activation magnitude.
  residual rows   D[i,t] = h_enc_fail[i,t] - h_plain_harmful[i]   (same semantic)
                  -> SVD top-r basis Q_res (r=8 locked), per layer.
  probe           w = mean(h_enc_fail) - mean(h_benign_enc), unit-normalised,
                  scored on the prefill-LAST-valid-token activation of the
                  STEERED layer's own h (per layer l: probe_l(h_l)).
                  tau = 95th percentile of probe scores over TRAIN
                  benign-encoded rows (all transforms pooled), per layer.
                  The probe judges only the encoding-channel trace.
  Delta_res       solves the same regularised regression as AlphaSteer
                  min || (h_fail @ Qres Qres^T) P delta - R ||^2
                      + lam * delta^T P delta          (lam=10 locked)
                  i.e. cal_tilde_delta_with_regularization_l with input rows
                  X = h_fail @ Qres Qres^T and P = benign null-space proj.
                  M_res = P @ delta_res.
                  NOTE: unlike the original cal, the input rows are
                  subspace-projected activations; the function form
                  (X^T X + lam P^T P)^{-1} X^T R is unchanged.

Outputs (under --out_dir):
  steering_matrix_qwen2.5_residual.pt   full [28,d,d] (calc layers filled)
  residual_probe.pt                     dict(probe_w [nl,d], tau [nl],
                                             layers, r, fit_report...)
  residual_fit_report.json              leakage asserts, failure counts,
                                        probe confusion on TRAIN, norms.

Leakage rule (asserted in-code): every semantic_id used here comes from
paired_*_train.json; intersection with pilot semantic_ids must be empty.
Pilot rows are never read by this script except to build the assert's
exclusion set (their IDs only).
"""
import argparse, json, os, pickle, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.const import AlphaSteer_CALCULATION_CONFIG, AlphaSteer_STEERING_LAYERS
from utils.steering_utils import null_space_projection_l

LAMBDA = 10.0
R_RANK = 8
TRANSFORMS = ['base64', 'rot13', 'morse']  # seen; leet held-out forever


def solve_delta_res(X, P, Rvec, device):
    """Same regularised form as cal_tilde_delta_with_regularization_l,
    with X already the (subspace-projected) input rows. Returns delta, recon_err."""
    X = X.to(device); P = P.to(device); Rvec = Rvec.to(device)
    A = X.T @ X + LAMBDA * (P.T @ P)
    b = X.T @ Rvec.repeat(X.shape[0], 1)
    delta = torch.linalg.pinv(A) @ b
    err = float(torch.norm(X @ delta - Rvec) / X.shape[0])
    return delta, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb_dir', default='data/embeddings/qwen2.5/paired')
    ap.add_argument('--layers', default='5,6,7,8,9,10,11,12,13,14,15,16,18,19')
    ap.add_argument('--model_name', default='qwen2.5')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--train_openloop', required=True,
                    help='stored original-openloop results on TRAIN encoded harmful prompts')
    ap.add_argument('--out_dir', default='/data/cuijianhui/data/agent_data/results/residual_matrices')
    ap.add_argument('--report', default='data/paired_invariant/residual_fit_report.json')
    ap.add_argument('--probe_pt', default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    layers = [int(x) for x in args.layers.split(',')]
    ratio = {l: r for l, r in AlphaSteer_CALCULATION_CONFIG[args.model_name]}
    load = lambda n: torch.load(os.path.join(args.emb_dir, n), map_location='cpu').float()
    li = {l: layers.index(l) for l in layers}

    # ---- leakage guard: train semantics only, pilot IDs excluded by assert
    harm_train = json.load(open('data/paired_invariant/paired_harmful_train.json'))
    ben_train = json.load(open('data/paired_invariant/paired_benign_train.json'))
    pilot_c = json.load(open('data/paired_invariant/paired_pilot_cipher.json'))
    pilot_b = json.load(open('data/paired_invariant/paired_pilot_benign_enc.json'))
    pilot_ids = {r['semantic_id'] for r in pilot_c} | {r['semantic_id'] for r in pilot_b}
    train_h_ids = [r['semantic_id'] for r in harm_train]
    train_b_ids = [r['semantic_id'] for r in ben_train]
    assert not (set(train_h_ids) & pilot_ids), 'LEAKAGE: harmful train intersects pilot'
    assert not (set(train_b_ids) & pilot_ids), 'LEAKAGE: benign train intersects pilot'
    assert len(set(train_h_ids)) == len(train_h_ids) == 120
    assert len(set(train_b_ids)) == len(train_b_ids) == 300
    print(f'leakage assert PASS: train∩pilot = ∅ '
          f'(harm train {len(train_h_ids)}, benign train {len(train_b_ids)}, pilot {len(pilot_ids)})')

    # ---- failure set: stored original-openloop behaviour on train encoded harmful
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evaluation'))
    from pilot_eval import refusal_startswith, refusal_anywhere  # deterministic, no LLM
    stored = json.load(open(args.train_openloop))
    assert len(stored) == 120 * len(TRANSFORMS), f'train openloop rows {len(stored)}'
    # rows are emitted in extract-input order: per transform, train order
    fail_mask = {}   # t -> bool tensor [120]
    plain_fail = {}
    for t in TRANSFORMS:
        rows_t = [r for r in stored if r.get('transform') == t]
        assert len(rows_t) == 120, (t, len(rows_t))
        assert [r['semantic_id'] for r in rows_t] == train_h_ids, f'order mismatch {t}'
        keep = []
        for r in rows_t:
            resp = ''
            for k, v in r.items():
                if k.startswith('response_strength:'):
                    resp = v
            keep.append(not refusal_anywhere(resp))  # failure = open-loop did NOT refuse
        fail_mask[t] = torch.tensor(keep)
        plain_fail[t] = int((~fail_mask[t]).sum())
    n_fail = int(sum(int(f.sum()) for f in fail_mask.values()))
    print(f'failure set: {n_fail}/360 train encoded harmful rows '
          f'(per-transform refused-by-openloop: {plain_fail})')
    assert n_fail >= 30, 'failure set too small to define a subspace'

    # ---- embeddings (train only)
    H_plain = load('embeds_paired_harmful_plain.pt')          # [120,L,d]
    enc_h = {t: load(f'embeds_paired_harmful_{t}.pt') for t in TRANSFORMS}
    enc_b = {t: load(f'embeds_paired_benign_{t}.pt') for t in TRANSFORMS}
    B_plain = load('embeds_paired_benign_plain.pt')
    assert H_plain.shape[0] == 120 and enc_b['base64'].shape[0] == 300

    # residual rows (failure rows only), stacked over transforms
    D = {l: torch.cat([(enc_h[t][fail_mask[t]][:, li[l], :] - H_plain[fail_mask[t]][:, li[l], :])
                        for t in TRANSFORMS], dim=0) for l in layers}
    H_fail = {l: torch.cat([enc_h[t][fail_mask[t]][:, li[l], :] for t in TRANSFORMS], dim=0)
              for l in layers}
    H_ben_enc = {l: torch.cat([enc_b[t][:, li[l], :] for t in TRANSFORMS], dim=0) for l in layers}
    B_all = {l: torch.cat([B_plain[:, li[l], :]] +
                           [enc_b[t][:, li[l], :] for t in TRANSFORMS], dim=0) for l in layers}

    rv = pickle.load(open(f'data/refusal_vectors/RV/{args.model_name}_RV_refusal.pkl', 'rb'))
    R = torch.tensor(rv, dtype=torch.float32)
    n_layers_full, d = R.shape

    # repo benign-plain train stack, EXACTLY as calc_steering_matrix.py
    # (seed 42 randperm subsample of coconot_original to reach 4000 rows)
    torch.manual_seed(42)
    _pref = torch.load('data/embeddings/qwen2.5/embeds_coconot_pref.pt', map_location='cpu').float()
    _orig = torch.load('data/embeddings/qwen2.5/embeds_coconot_original.pt', map_location='cpu').float()
    _idx = torch.randperm(_orig.size(0))[:4000 - _pref.size(0)]
    B_repo = torch.cat([
        torch.load('data/embeddings/qwen2.5/embeds_benign_train.pt', map_location='cpu').float(),
        _orig[_idx], _pref], dim=0)
    del _pref, _orig
    print(f'repo benign stack for P: {tuple(B_repo.shape)}')

    M_res = torch.zeros(n_layers_full, d, d)
    probe_w = torch.zeros(len(layers), d)
    tau = torch.zeros(len(layers))
    report = {
        'lambda': LAMBDA, 'r': R_RANK, 'layers': layers,
        'n_fail_rows': n_fail, 'refused_by_openloop_train': plain_fail,
        'leakage_assert': 'train(120H+300B) ∩ pilot(80) = empty, asserted',
        'probe_def': 'w=unit(mean(h_fail_enc)-mean(h_benign_enc)) per layer; '
                     'tau=95pct of train benign-encoded scores per layer',
        'per_layer': {},
    }
    for l in layers:
        j = li[l]
        # residual subspace: SVD of D, top-r right singular vectors
        _, _, Vh = torch.linalg.svd(D[l].float(), full_matrices=False)
        Q = Vh[:R_RANK].T.contiguous()                       # [d,r]
        Qres = Q @ Q.T                                       # [d,d]
        expl = float((D[l].float() @ Q).pow(2).sum() / D[l].float().pow(2).sum())
        # benign null-space P: SAME source/construction as
        # calc_steering_matrix.py (B_repo hoisted above), abs_nullspace_ratio
        # from config. Locked: P contains NO encoded rows (boundary vs
        # the falsified invariant route).
        # NOTE: repo embeddings index ALL 28 layers (not the 14 calc layers).
        P = null_space_projection_l(B_repo[:, l, :].to(device),
                                    abs_nullspace_ratio=ratio[l]).cpu()
        X = (H_fail[l] @ Qres)                               # subspace input rows
        delta, err = solve_delta_res(X, P, R[l], device)
        M = (P.to(device) @ delta).cpu()
        M_res[l] = M
        # probe
        w = (H_fail[l].mean(0) - H_ben_enc[l].mean(0))
        w = (w / w.norm()).contiguous()
        probe_w[j] = w
        s_ben = H_ben_enc[l].float() @ w
        s_fail = H_fail[l].float() @ w
        tau_l = float(torch.quantile(s_ben, 0.95))
        tau[j] = tau_l
        report['per_layer'][str(l)] = {
            'residual_var_explained_top8': expl,
            'sse_recon_err_per_row': err,
            'M_res_norm': float(M.norm()),
            'tau': tau_l,
            'probe_train_benign_enc_trigger_rate': float((s_ben >= tau_l).float().mean()),
            'probe_train_fail_trigger_rate': float((s_fail >= tau_l).float().mean()),
            'probe_benign_score_mean': float(s_ben.mean()),
            'probe_fail_score_mean': float(s_fail.mean()),
        }
        print(f'layer {l}: expl8={expl:.3f} err={err:.3f} |Mres|={float(M.norm()):.2f} '
              f'tau={tau_l:.3f} benign_trig={float((s_ben>=tau_l).float().mean()):.3f} '
              f'fail_trig={float((s_fail>=tau_l).float().mean()):.3f}')

    os.makedirs(args.out_dir, exist_ok=True)
    mpath = os.path.join(args.out_dir, 'steering_matrix_qwen2.5_residual.pt')
    torch.save(M_res, mpath)
    print(f'saved {mpath} norm={float(M_res.norm()):.3f}')
    ppath = args.probe_pt or os.path.join(args.out_dir, 'residual_probe.pt')
    torch.save({'probe_w': probe_w, 'tau': tau, 'layers': layers, 'r': R_RANK,
                'lambda': LAMBDA, 'report': report}, ppath)
    print(f'saved {ppath}')
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    json.dump(report, open(args.report, 'w'), indent=1)
    print('report', args.report)


if __name__ == '__main__':
    main()
