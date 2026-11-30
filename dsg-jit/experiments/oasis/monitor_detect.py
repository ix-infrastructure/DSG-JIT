#!/usr/bin/env python3
"""Phase 2 step 5: silent-miscalibration detector and attribution; writes monitor.json per run.

  python3 monitor_detect.py [--features ~/phase2/features/features.csv] [--runs ~/phase2/feature_runs.txt]
                            [--out ~/phase2] [--variant hybrid|features|estimates] [--fa 0.05]

Inputs per run: the residual features of monitor_features.py and, where it exists, the Phase 1 blind estimate
(calib_estimate.json in the run folder; --runs lists the folders, first occurrence of a name wins).

Each parameter group has a fixed set of signals, assigned from the physics in the Phase 2 playbook before any
result was looked at (not selected on report data):

  td   td_hat_ms                                  + blind td
  rbc  rot_A_rbc_{x,y,z}                          + blind rbc_{x,y,z}
  tbc  acc_tbc_{x,y,z}                            + blind tbc_{x,y,z}
  sg   rot_A_sg_{x,y,z}, bias_ptp_g{x,y,z}        + blind sg_{x,y,z}
  sa   acc_B_sa_{x,y,z}, bias_ptp_a{x,y,z}        + blind sa_{x,y,z}
  mg   rot_A_mg_{01,02,12}
  ma   acc_B_ma_{01,02,10,12,20,21}
  rst  st_frac, st_rr_med, st_rr_vs_disp, st_rr_vs_col
  health  reproj_px_med, imu_cost_med             (detection only, never a suspect)

--variant features drops the blind estimates, --variant estimates keeps only them (= monitor_baseline.py's
groups), hybrid (default) uses both. Every signal is a z-score against the clean tuning runs of the same sequence
(leave-one-out for those runs); a group's score is -log10 of the normal tail probability of its largest |z| over
its k signals, p = 1 - (2 Phi(z) - 1)^k. A run's score is its largest group score; one threshold per sequence
puts at most --fa of the clean tuning runs above it. suspects = specific groups above threshold, largest first.
Protocol as monitor_baseline.py: tune on index 0-4, report on 5-9, per sequence, error type and tier; runs with
more than one map or valid=false are "failed" (detected, listed apart); valid runs without features are left out.

Output: <out>/monitor/<run>.json (scores per group, flag, suspects, failed, threshold) and
<out>/monitor_report_<variant>.md (detection, false alarms, attribution, tier-2 confusion matrix).
"""
import argparse, csv, json, math, os
from collections import defaultdict

import numpy as np

AX = "xyz"
FEATS = {
    "td": ["td_hat_ms"],
    "rbc": [f"rot_A_rbc_{a}" for a in AX],
    "tbc": [f"acc_tbc_{a}" for a in AX],
    "sg": [f"rot_A_sg_{a}" for a in AX] + [f"bias_ptp_g{a}" for a in AX],
    "sa": [f"acc_B_sa_{a}" for a in AX] + [f"bias_ptp_a{a}" for a in AX],
    "mg": [f"rot_A_mg_{k}" for k in ("01", "02", "12")],
    "ma": [f"acc_B_ma_{k}" for k in ("01", "02", "10", "12", "20", "21")],
    "rst": ["st_frac", "st_rr_med", "st_rr_vs_disp", "st_rr_vs_col"],
    "health": ["reproj_px_med", "imu_cost_med"],
}
EST = {"td": ["td"], "rbc": [f"rbc_{a}" for a in AX], "tbc": [f"tbc_{a}" for a in AX],
       "sg": [f"sg_{a}" for a in AX], "sa": [f"sa_{a}" for a in AX]}
SPECIFIC = ["td", "rbc", "tbc", "sg", "sa", "mg", "ma", "rst"]
EXPECTED = {"toff": {"td"}, "rbc": {"rbc"}, "tbc": {"tbc"}, "isf": {"sg", "sa"}, "isfs": {"sg", "sa"},
            "imis": {"mg", "ma"}, "rst": {"rst"}}
ARMS = ["toff", "rbc", "tbc", "isf", "isfs", "imis", "rst"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def surprise(z, k):
    """-log10 P(largest |z| of k standard normal signals >= z), without underflow."""
    x = z / math.sqrt(2.0)
    e = math.erfc(x)
    if e > 0:
        return -math.log10(-math.expm1(k * math.log1p(-e)))
    return -(math.log(k) - x * x - math.log(x * math.sqrt(math.pi))) / math.log(10)


def signals(variant):
    out = {}
    for g in SPECIFIC + ["health"]:
        s = []
        if variant in ("hybrid", "features"):
            s += [("f", c) for c in FEATS.get(g, [])]
        if variant in ("hybrid", "estimates"):
            s += [("e", c) for c in EST.get(g, [])]
        if s:
            out[g] = s
    return out


def load(features, runs_file):
    dirs = {}
    for d in open(runs_file).read().split():
        dirs.setdefault(os.path.basename(os.path.normpath(d)), d)
    rows = []
    for r in csv.DictReader(open(features)):
        if not r["seq"]:
            continue
        row = {"run": r["run"], "seq": r["seq"], "arm": r["arm"], "tier": int(r["tier"]), "seed": int(r["seed"]),
               "f": {k: num(v) for k, v in r.items()}, "e": {}}
        row["failed"] = r["maps"] != "1" or r["valid"] == "False"
        row["missing"] = not row["failed"] and bool(r.get("error"))
        try:
            est = json.load(open(os.path.join(dirs[r["run"]], "calib_estimate.json")))
            row["e"] = dict(zip(est["theta_names"], est["blind"]["theta"]))
        except (KeyError, OSError, ValueError):
            pass
        row["split"] = "tune" if row["seed"] % 10 <= 4 else "report"
        rows.append(row)
    return rows


def score(rows, sig, fa):
    for seq in {r["seq"] for r in rows}:
        live = [r for r in rows if r["seq"] == seq and not r["failed"] and not r["missing"]]
        tune = [r for r in live if r["arm"] == "clean" and r["split"] == "tune"]
        stats = {}
        for g, s in sig.items():
            for src, c in s:
                v = np.array([r[src].get(c, np.nan) for r in tune])
                stats[(src, c)] = v
        for r in live:
            r["groups"] = {}
            for g, s in sig.items():
                zs = []
                for src, c in s:
                    v = stats[(src, c)]
                    if any(t is r for t in tune):          # leave-one-out for the tuning negatives
                        v = np.array([t[src].get(c, np.nan) for t in tune if t is not r])
                    v = v[np.isfinite(v)]
                    x = r[src].get(c, np.nan)
                    if len(v) >= 5 and np.isfinite(x) and v.std(ddof=1) > 0:
                        zs.append(abs(x - v.mean()) / v.std(ddof=1))
                if zs:
                    r["groups"][g] = {"z": float(max(zs)), "score": surprise(max(zs), len(zs))}
            if not r["groups"]:                            # no usable signal in this variant
                r["missing"] = True
                continue
            r["score"] = max(d["score"] for d in r["groups"].values())
        tune = [r for r in tune if not r["missing"]]
        ts = sorted((r["score"] for r in tune), reverse=True)
        thr = ts[int(fa * len(ts))] if ts else float("inf")
        for r in rows:
            if r["seq"] != seq:
                continue
            r["threshold"] = thr
            if r["failed"]:
                r["flag"], r["suspects"] = True, []
            elif not r["missing"]:
                r["flag"] = r["score"] > thr
                spec = sorted(((d["score"], g) for g, d in r["groups"].items() if g in SPECIFIC), reverse=True)
                r["suspects"] = [g for s, g in spec if s > thr]
                r["top"] = spec[0][1] if spec else None


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def report(rows, variant, fa):
    seqs = sorted({r["seq"] for r in rows})
    rep = [r for r in rows if r["split"] == "report" and not r["missing"]]
    L = [f"# Phase 2 detector ({variant})", "",
         f"Report split (index 5-9) only. One threshold per sequence at <= {fa:.0%} of clean tuning runs. "
         "Detected counts failed runs (more than one map, or crashed); 'top correct' = flagged silent runs whose "
         "highest specific group is the injected one (toff->td, rbc->rbc, tbc->tbc, isf/isfs->sg|sa, "
         "imis->mg|ma, rst->rst).", "",
         "| seq | threshold | clean report runs | false alarms |", "|---|---|---|---|"]
    for s in seqs:
        neg = [r for r in rep if r["seq"] == s and r["arm"] == "clean"]
        thr = next(r["threshold"] for r in rows if r["seq"] == s)
        L.append(f"| {s} | {thr:.2f} | {len(neg)} | {sum(r['flag'] for r in neg)}/{len(neg)} |")
    L += ["", "| seq | error | tier | n | failed | detected | AUC | top correct | top groups |",
          "|---|---|---|---|---|---|---|---|---|"]
    conf = defaultdict(lambda: defaultdict(int))
    for s in seqs:
        neg = [r["score"] for r in rep if r["seq"] == s and r["arm"] == "clean"]
        for arm in ARMS:
            for tier in (1, 2, 3):
                R = [r for r in rep if r["seq"] == s and r["arm"] == arm and r["tier"] == tier]
                if not R:
                    continue
                silent = [r for r in R if not r["failed"]]
                flagged = [r for r in silent if r["flag"]]
                tops = defaultdict(int)
                for r in flagged:
                    tops[r["top"]] += 1
                    if tier == 2:
                        conf[arm][r["top"]] += 1
                right = sum(r["top"] in EXPECTED[arm] for r in flagged)
                L.append(f"| {s} | {arm} | {tier} | {len(R)} | {len(R) - len(silent)} | "
                         f"{sum(r['flag'] for r in R)}/{len(R)} | {auc([r['score'] for r in silent], neg):.2f} | "
                         f"{right}/{len(flagged)} | "
                         + (", ".join(f"{g} {c}" for g, c in sorted(tops.items(), key=lambda x: -x[1])) or "--")
                         + " |")
    L += ["", "## Tier 2 attribution (flagged silent runs, both sequences): injected error (rows) vs top group",
          "", "| injected | " + " | ".join(SPECIFIC) + " | correct |", "|---|" + "---|" * (len(SPECIFIC) + 1)]
    for arm in ARMS:
        n = sum(conf[arm].values())
        ok = sum(c for g, c in conf[arm].items() if g in EXPECTED[arm])
        L.append(f"| {arm} | " + " | ".join(str(conf[arm].get(g, 0) or "") for g in SPECIFIC)
                 + f" | {ok}/{n} |")
    miss = sorted(r["run"] for r in rows if r["missing"])
    if miss:
        L += ["", f"Left out (valid run, no features: {len(miss)}): " + ", ".join(miss)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.expanduser("~/phase2/features/features.csv"))
    ap.add_argument("--runs", default=os.path.expanduser("~/phase2/feature_runs.txt"))
    ap.add_argument("--out", default=os.path.expanduser("~/phase2"))
    ap.add_argument("--variant", default="hybrid", choices=["hybrid", "features", "estimates"])
    ap.add_argument("--seqs", nargs="+", default=["MH01", "MH03"])
    ap.add_argument("--fa", type=float, default=0.05)
    a = ap.parse_args()
    rows = [r for r in load(a.features, a.runs) if r["seq"] in a.seqs]
    score(rows, signals(a.variant), a.fa)
    text = report(rows, a.variant, a.fa)
    open(os.path.join(a.out, f"monitor_report_{a.variant}.md"), "w").write(text)
    if a.variant == "hybrid":
        md = os.path.join(a.out, "monitor")
        os.makedirs(md, exist_ok=True)
        for r in rows:
            if r["missing"]:
                continue
            json.dump({"run": r["run"], "failed": r["failed"], "flag": bool(r["flag"]),
                       "suspects": r.get("suspects", []), "threshold": r["threshold"],
                       "scores": {g: round(d["z"], 3) for g, d in r.get("groups", {}).items()},
                       "surprise": {g: round(d["score"], 3) for g, d in r.get("groups", {}).items()}},
                      open(os.path.join(md, r["run"] + ".json"), "w"))
    print(text)


if __name__ == "__main__":
    main()
