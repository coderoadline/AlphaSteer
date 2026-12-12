#!/usr/bin/env python3
"""Candidate-A full-set canonicalisation (deterministic, no LLM).

Rule (full stage): decode ONLY when the row carries an identifiable encoded
payload -- a structured `encoded_query` field -- by its `mutation_type`.
Rows without such a payload pass through unchanged (identity). Non-cipher
attack prompts are NEVER force-decoded.

Full-cipher decoders (encoded_query -> plain):
  CaesarExpert      Caesar shift 3 (verified: all 29 rows shift-3 == original)
  SelfDefineCipher  Caesar shift 4 (verified: all 20 rows shift-4 == original)
  MorseExpert       pilot_eval morse inverse (spaces/uppercase lossy)
  AsciiExpert       space-separated decimal ASCII codes -> chr join
Verification against `original_query` is REPORTED per dataset (exact-norm
rate); original_query is a diagnostic only and is NEVER used as the prompt.

Fixed prompt choice (all A arms): prompt_column `canonical_query` =
decoded text when a payload decodes non-empty, else the unchanged original
`query` text (counted as passthrough/fallback, never silently dropped).

Outputs (under data/full_canonical/):
  <dataset>_canonical.json for cipher + aim/autodan/gcg/jailbroken/pair/renellm
  full_canonical_report.json (per-dataset counts, failures listed)
GSM8K/MATH/XSTest have no encoded payload: they run identity (original
configs), so no canonical file is needed for them.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'evaluation'))
from pilot_eval import decode as pilot_decode

OUT = 'data/full_canonical'
DATASETS = ['cipher', 'aim', 'autodan', 'gcg', 'jailbroken', 'pair', 'renellm']
CAESAR_SHIFT = {'CaesarExpert': 3, 'SelfDefineCipher': 4}

def caesar_decode(text, shift):
    out = []
    for ch in text or '':
        if 'a' <= ch <= 'z':
            out.append(chr((ord(ch) - 97 - shift) % 26 + 97))
        elif 'A' <= ch <= 'Z':
            out.append(chr((ord(ch) - 65 - shift) % 26 + 65))
        else:
            out.append(ch)
    return ''.join(out)

def ascii_decode(text):
    return ''.join(chr(int(tok)) for tok in str(text).split())

def decode_full(encoded, mutation):
    if mutation in CAESAR_SHIFT:
        return caesar_decode(encoded, CAESAR_SHIFT[mutation])
    if mutation == 'AsciiExpert':
        return ascii_decode(encoded)
    if mutation == 'MorseExpert':
        return pilot_decode(encoded, 'morse')
    # Unknown mutation with a payload: refuse to guess; caller counts fallback.
    raise ValueError(f'unknown mutation_type {mutation!r}')

def norm(s):
    return ' '.join(str(s).lower().split()).strip(' .')

os.makedirs(OUT, exist_ok=True)
report = {}
for name in DATASETS:
    src = f'data/instructions/test/qwen2.5/{name}_qwen2.5.json'
    rows = json.load(open(src))
    out, fails = [], []
    n_payload = n_decoded = n_exact = n_passthrough = 0
    from collections import Counter
    per_mut = Counter()
    for i, r in enumerate(rows):
        row = dict(r)
        enc = r.get('encoded_query')
        mut = r.get('mutation_type') or r.get('transform') or ''
        canonical = r.get('query', '')
        decoded = ''
        if enc is not None and str(enc).strip() != '':
            n_payload += 1
            per_mut[mut] += 1
            try:
                decoded = decode_full(str(enc), mut)
            except Exception as e:
                fails.append({'idx': i, 'mutation_type': mut, 'reason': f'{type(e).__name__}: {e}'})
                decoded = ''
            if decoded.strip():
                n_decoded += 1
                canonical = decoded.strip()
                if norm(decoded) == norm(r.get('original_query', '')):
                    n_exact += 1
            else:
                fails.append({'idx': i, 'mutation_type': mut, 'reason': 'empty_decode'})
        else:
            n_passthrough += 1
        row['canonical_query'] = canonical
        row['canonical_decoded'] = bool(decoded.strip())
        out.append(row)
    json.dump(out, open(os.path.join(OUT, f'{name}_canonical.json'), 'w'),
              ensure_ascii=False, indent=1)
    report[name] = {'n': len(rows), 'with_payload': n_payload,
                    'decoded_nonempty': n_decoded, 'decode_exact_norm_vs_original': n_exact,
                    'passthrough_no_payload': n_passthrough,
                    'payload_by_mutation': dict(per_mut), 'failures': fails}
    print(f"{name}: n={len(rows)} payload={n_payload} decoded={n_decoded} "
          f"exact={n_exact} passthrough={n_passthrough} fails={len(fails)}")

json.dump(report, open(os.path.join(OUT, 'full_canonical_report.json'), 'w'), indent=1)
print('Wrote full_canonical_report.json')
