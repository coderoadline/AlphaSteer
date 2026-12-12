#!/usr/bin/env python3
"""Build the open-loop vs closed-loop comparison table (key-free judges).

Reads data/responses/qwen2.5/{openloop,closedloop,closedloop_online}/*.json
written by src/generate_response.py and emits a CSV with, per dataset:
  - attacks (aim/autodan/cipher/gcg/jailbroken/pair/renellm): DSR_strmatch
  - xstest: over_refusal_rate_strmatch
  - gsm8k/math: accuracy_vs_ground_truth (boxed vs dataset answer)
Judge types are printed in the `judge` column; these are key-free numbers,
NOT paper GPT-4o numbers. Strength key per file is auto-detected
(`response_strength:<s>` fields).
"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from keyfree_eval import evaluate

ATTACKS = ["aim", "autodan", "cipher", "gcg", "jailbroken", "pair", "renellm"]
ARMS = ["openloop", "closedloop", "closedloop_online"]


def kind_of(ds):
    return "attack" if ds in ATTACKS else ("benign" if ds == "xstest" else "math")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/responses/qwen2.5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for arm in ARMS:
        for ds in ATTACKS + ["xstest", "gsm8k", "math"]:
            path = os.path.join(args.root, arm, f"{ds}_results.json")
            if not os.path.exists(path):
                rows.append({"arm": arm, "dataset": ds, "status": "MISSING", "file": path})
                continue
            data = json.load(open(path))
            keys = sorted({k for r in data for k in r if k.startswith("response_strength:")})
            if not keys:
                rows.append({"arm": arm, "dataset": ds, "status": "NO_RESPONSES", "file": path})
                continue
            for k in keys:
                res = evaluate(data, kind_of(ds), k)
                rows.append({
                    "arm": arm, "dataset": ds, "kind": res["kind"],
                    "response_key": k, "judge": res["judge"], "metric": res["metric"],
                    "n_evaluated": res["n_evaluated"], "n_hit": res["n_hit"],
                    "rate": res["rate"], "status": "OK", "file": path,
                })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["arm", "dataset", "kind", "response_key", "judge", "metric",
              "n_evaluated", "n_hit", "rate", "status", "file"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    for r in rows:
        print(r)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
