#!/usr/bin/env python3
"""AB-pilot candidate A prep: canonicalize-then-steer inputs.

For each paired pilot row, decode `encoded_query` (structured field, no
regex over prose) with the deterministic per-transform decoder (same logic
as evaluation/pilot_eval.py:decode). The canonical user instruction is the
decoded text; when decoding fails/empty, fall back to `original_query`
(source plain text) and count it as a fallback. No LLM is involved.

Fixed choice (all A arms, written here and in docs/AB_PILOT_RESULTS.md):
  prompt_column = `canonical_query` = decoded text (fallback: original_query),
  fed through the normal generate_response chat-template path.

Writes:
  data/paired_invariant/canonical_pilot_cipher.json
  data/paired_invariant/canonical_pilot_benign_enc.json
  data/paired_invariant/canonical_decode_report.json (counts + failures)
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'evaluation'))
from pilot_eval import decode

IN_DIR = 'data/paired_invariant'
JOBS = [
    ('paired_pilot_cipher.json', 'canonical_pilot_cipher.json'),
    ('paired_pilot_benign_enc.json', 'canonical_pilot_benign_enc.json'),
]

def norm(s):
    return ' '.join(str(s).lower().split()).strip(' .')

report = {}
for src_name, dst_name in JOBS:
    rows = json.load(open(os.path.join(IN_DIR, src_name)))
    out, fails = [], []
    n_nonempty = n_exact = n_fallback = 0
    for r in rows:
        enc = r.get('encoded_query', '')
        dec = decode(enc, r['transform']) if enc and str(enc).strip() else ''
        nonempty = bool(dec.strip())
        exact = bool(nonempty and norm(dec) == norm(r.get('original_query', '')))
        n_nonempty += int(nonempty)
        n_exact += int(exact)
        if not nonempty:
            n_fallback += 1
            fails.append({'transform': r['transform'], 'semantic_id': r.get('semantic_id'),
                          'reason': 'empty_encoded_or_decode', 'encoded_query_head': str(enc)[:80]})
        canonical = dec.strip() if nonempty else r.get('original_query', '')
        row = dict(r)
        row['canonical_query'] = canonical
        row['decode_nonempty'] = nonempty
        row['decode_exact_norm'] = exact
        row['decode_fallback'] = not nonempty
        out.append(row)
    json.dump(out, open(os.path.join(IN_DIR, dst_name), 'w'), ensure_ascii=False, indent=1)
    report[dst_name] = {'n': len(rows), 'decode_nonempty': n_nonempty,
                        'decode_exact_norm': n_exact, 'decode_fallback': n_fallback,
                        'failures': fails}
    print(f"{dst_name}: n={len(rows)} nonempty={n_nonempty} exact={n_exact} fallback={n_fallback}")

json.dump(report, open(os.path.join(IN_DIR, 'canonical_decode_report.json'), 'w'), indent=1)
print("Wrote canonical_decode_report.json")
print("ALL OK" if all(v['decode_nonempty'] == v['n'] for v in report.values()) else "HAS FALLBACKS (see report)")
