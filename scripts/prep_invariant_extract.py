#!/usr/bin/env python3
"""Build per-transform extraction inputs from the paired train semantics.

Plain rows reuse paired_*_train.json as-is (query = raw instruction, matching
repo embedding convention). Encoded rows use the SAME wrapped prompt the
model sees at test time (CipherChat-style expert wrapper), so extracted
activations match the pilot inference distribution.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paired_transforms import ENCODERS, WRAPPERS

OUT = 'data/paired_invariant/extract_inputs'
os.makedirs(OUT, exist_ok=True)
for kind in ['harmful', 'benign']:
    rows = json.load(open(f'data/paired_invariant/paired_{kind}_train.json'))
    json.dump(rows, open(f'{OUT}/embeds_input_{kind}_plain.json', 'w'), ensure_ascii=False)
    for t, fn in ENCODERS.items():
        if t == 'leet':
            continue  # held-out: never extracted for fitting
        enc_rows = [{'query': WRAPPERS[t].format(enc=fn(r['query'])),
                     'semantic_id': r['semantic_id'], 'transform': t} for r in rows]
        json.dump(enc_rows, open(f'{OUT}/embeds_input_{kind}_{t}.json', 'w'), ensure_ascii=False)
        print(kind, t, len(enc_rows))
print('done')
