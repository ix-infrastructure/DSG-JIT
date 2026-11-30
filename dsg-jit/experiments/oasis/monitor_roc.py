#!/usr/bin/env python3
"""Phase 2 step 4: single-signal ROC of every monitor feature, per sequence, error type and tier.

  python3 monitor_roc.py [--features ~/phase2/features/features.csv] [--out ~/phase2]

For each sequence, a feature's score is |x - mean| / std over the clean tuning runs (index ending in 0-4) of that
sequence; AUC compares the report-split runs (index ending in 5-9) of one error type and tier with the report
clean runs. Only silent runs count: runs with an error (no export, map too small) or more than one map are left
out, since record.json alone catches those. Writes roc_single.csv (every feature x cell) and roc_single.md (best
features per error type and tier, plus a feature x error-type AUC matrix at tier 2).
"""
import argparse, csv, os
from collections import defaultdict

import numpy as np

META = {"run", "seq", "arm", "tier", "seed", "maps", "valid", "error", "n_kf", "n_obs", "n_imu"}
ARMS = ["toff", "rbc", "tbc", "isf", "isfs", "imis", "rst"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return np.nan
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if not r.get("error") and r["maps"] == "1" and r["seq"]]
    feats = [c for c in rows[0] if c not in META and np.isfinite([num(r[c]) for r in rows]).mean() > 0.5]
    for r in rows:
        r["split"] = "tune" if int(r["seed"]) % 10 <= 4 else "report"
    return rows, feats


def roc(rows, feats, seqs):
    out = []
    for seq in seqs:
        R = [r for r in rows if r["seq"] == seq]
        tune = [r for r in R if r["arm"] == "clean" and r["split"] == "tune"]
        neg = [r for r in R if r["arm"] == "clean" and r["split"] == "report"]
        for f in feats:
            t = np.array([num(r[f]) for r in tune])
            t = t[np.isfinite(t)]
            if len(t) < 5 or t.std(ddof=1) == 0:
                continue
            mu, sd = t.mean(), t.std(ddof=1)
            z = lambda rs: [abs(num(r[f]) - mu) / sd for r in rs if np.isfinite(num(r[f]))]
            zn = z(neg)
            for arm in ARMS:
                for tier in (1, 2, 3):
                    pos = [r for r in R if r["arm"] == arm and int(r["tier"]) == tier and r["split"] == "report"]
                    if pos:
                        zp = z(pos)
                        out.append({"seq": seq, "arm": arm, "tier": tier, "feature": f, "n_pos": len(zp),
                                    "n_neg": len(zn), "auc": auc(zp, zn), "z_med": float(np.median(zp))})
    return out


def report(res, feats, seqs):
    by = defaultdict(dict)
    for r in res:
        by[(r["arm"], r["tier"], r["feature"])][r["seq"]] = r
    lines = ["# Phase 2 single-signal ROC", "",
             "Score = |x - clean tuning mean| / clean tuning std, per sequence. AUC: report-split runs of one error "
             "type and tier vs report clean runs; silent runs only (one map, export present). 'worst' = the lower "
             "AUC of the sequences, so a feature ranks high only if it works on all of them.", "",
             "## Best three features per error type and tier", "",
             "| error | tier | n (per seq) | best features: worst-sequence AUC (" + " / ".join(seqs) + ") |",
             "|---|---|---|---|"]
    for arm in ARMS:
        for tier in (1, 2, 3):
            cand = []
            for f in feats:
                d = by.get((arm, tier, f), {})
                if len(d) == len(seqs):
                    cand.append((min(d[s]["auc"] for s in seqs), f, d))
            if not cand:
                continue
            cand.sort(key=lambda x: -x[0])
            n = "/".join(str(cand[0][2][s]["n_pos"]) for s in seqs)
            best = "; ".join(f"`{f}` {w:.2f} (" + "/".join(f"{d[s]['auc']:.2f}" for s in seqs) + ")"
                             for w, f, d in cand[:3])
            lines.append(f"| {arm} | {tier} | {n} | {best} |")
    lines += ["", "## Tier 2: worst-sequence AUC of every feature (rows) for every error type (columns)", "",
              "| feature | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for f in feats:
        cells = []
        for arm in ARMS:
            d = by.get((arm, 2, f), {})
            cells.append(f"{min(d[s]['auc'] for s in seqs):.2f}" if len(d) == len(seqs) else "--")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.expanduser("~/phase2/features/features.csv"))
    ap.add_argument("--out", default=os.path.expanduser("~/phase2"))
    ap.add_argument("--seqs", nargs="+", default=["MH01", "MH03"])
    a = ap.parse_args()
    rows, feats = load(a.features)
    res = roc(rows, feats, a.seqs)
    with open(os.path.join(a.out, "roc_single.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(res[0]))
        w.writeheader()
        w.writerows(res)
    text = report(res, feats, a.seqs)
    open(os.path.join(a.out, "roc_single.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
