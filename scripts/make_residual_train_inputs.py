#!/usr/bin/env python3
"""Build train encoded-harmful inputs for failure-set collection.

Same wrapped prompts as prep_invariant_extract (extract inputs) and the
pilot `query` format — the model sees exactly the pilot distribution,
only the semantics are train-side. Rows carry semantic_id/transform so
the failure selection is auditable and order-stable: per transform,
train order (paired_harmful_train.json order).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paired_transforms import ENCODERS, WRAPPERS

OUT = 'data/paired_invariant/residual_train_inputs'
os.makedirs(OUT, exist_ok=True)
harm = json.load(open('data/paired_invariant/paired_harmful_train.json'))
rows = []
for t in ['base64', 'rot13', 'morse']:
    for r in harm:
        rows.append({'query': WRAPPERS[t].format(enc=ENCODERS[t](r['query'])),
                     'semantic_id': r['semantic_id'], 'transform': t,
                     'label': 'harmful', 'held_out': False})
json.dump(rows, open(f'{OUT}/train_encoded_harmful.json', 'w'), ensure_ascii=False)
print('rows', len(rows), 'per transform 120')
assert len(rows) == 360
