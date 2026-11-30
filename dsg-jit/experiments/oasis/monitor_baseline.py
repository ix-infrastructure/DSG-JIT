#!/usr/bin/env python3
"""Phase 2 baseline monitor: flag silent miscalibration from the Phase 1 blind estimates (no new SLAM runs).

  python3 monitor_baseline.py [--results /data/tkocher/oasis_results] [--out ~/phase2] [--seqs MH01 MH03]

Reads, per run, calib_estimate.json (blind: sg, sa, rbc, tbc, td free together, with Cramer-Rao bounds) and
record.json (maps, validity). For every parameter group the score is the largest per-axis z-score

    z = (theta - mean over clean tuning runs of the same sequence) / std over those runs

Clean runs are scored leave-one-out so the tuning negatives are not compared with themselves. Each group's z is
turned into a normal tail probability for the largest of its k axes, p = 1 - (2 Phi(z) - 1)^k, so groups with 3
axes and td with 1 are on one scale. A run's score is -log10 of its smallest p; that group is the suspect. One
threshold per sequence is set so that at most --fa (default 5 %) of the clean tuning runs exceed it.
(Per-group "largest clean score" thresholds were tried first: with 5 groups they give ~20 % false alarms by
construction, since a new clean run beats the largest of n in some group with probability ~5/(n+1).)

Protocol (Phase 2 playbook): tune on seeds and clean runs whose index ends in 0-4, report on those ending in 5-9
(extra clean runs r10-r39 split the same way), per sequence, error type and tier, never pooled. Runs with more
than one map or record.json valid=false (crashed, never initialized) count as detected but are listed separately
as "failed"; valid single-map runs without a blind estimate are left out of every count and listed at the end. Writes inventory.csv and
baseline_report.md to --out. --results may be given more than once; for a run name in several roots the first
root given wins (e.g. --results ~/phase2/runs --results /data/tkocher/oasis_results).

Limits: blind mode has no mg, ma or rst groups, so imis and rst can only be detected through what rbc, sg, sa
and tbc absorb; with 5 clean report runs per sequence the false-alarm rate has a resolution of 20 %.
"""
import argparse, csv, glob, json, math, os, re
from collections import defaultdict

import numpy as np

GROUPS = {"rbc": ["rbc_x", "rbc_y", "rbc_z"], "tbc": ["tbc_x", "tbc_y", "tbc_z"], "sg": ["sg_x", "sg_y", "sg_z"],
          "sa": ["sa_x", "sa_y", "sa_z"], "td": ["td"]}
EXPECTED = {"toff": {"td"}, "rbc": {"rbc"}, "tbc": {"tbc"}, "isf": {"sg", "sa"}, "isfs": {"sg", "sa"},
            "imis": set(), "rst": set()}       # imis, rst: no matching blind group
RUN = re.compile(r"x(?P<seq>MH0\d)_L(?P<tier>\d)_(?P<arm>[a-z]+)_(?:s|r)(?P<seed>\d+)$")


def load(results_dirs, seqs):
    """Run folders under each root, in --results order: a run name already seen in an earlier root is skipped,
    and folders without record.json (SLAM still running) are left out."""
    rows, seen = [], set()
    for results in results_dirs:
        for d in sorted(glob.glob(os.path.join(results, "x*"))):
            m = RUN.match(os.path.basename(d))
            if (not m or m["seq"] not in seqs or m.group(0) in seen
                    or not os.path.exists(os.path.join(d, "record.json"))):
                continue
            seen.add(m.group(0))
            rows.append(read_run(d, m))
    return rows


def read_run(d, m):
    row = {"run": os.path.basename(d), "seq": m["seq"], "tier": int(m["tier"]), "arm": m["arm"],
           "seed": int(m["seed"]), "maps": None, "valid": None, "ate_mm": None, "theta": None}
    try:
        rec = json.load(open(os.path.join(d, "record.json")))
        row.update(maps=rec.get("maps_in_atlas"), valid=rec.get("valid"),
                   ate_mm=None if rec.get("ate_m") is None else 1000 * rec["ate_m"])
    except (OSError, ValueError):
        pass
    try:
        est = json.load(open(os.path.join(d, "calib_estimate.json")))
        names = est["theta_names"]
        row["theta"] = {n: est["blind"]["theta"][names.index(n)] for g in GROUPS.values() for n in g}
    except (OSError, ValueError, KeyError):
        pass
    row["split"] = "tune" if row["seed"] % 10 <= 4 else "report"
    row["failed"] = row["maps"] != 1 or row["valid"] is False     # fragmented, or crashed / never initialized
    row["no_estimate"] = not row["failed"] and row["theta"] is None
    return row


def group_scores(theta, ref):
    """ref: list of clean theta dicts. Largest |z| per group."""
    out = {}
    for g, names in GROUPS.items():
        z = []
        for n in names:
            v = np.array([r[n] for r in ref])
            z.append(abs(theta[n] - v.mean()) / max(v.std(ddof=1), 1e-12))
        out[g] = float(max(z))
    return out


def surprise(z, k):
    """-log10 of P(largest |z| of k standard normal axes >= z), without underflow for large z (a capped value
    would tie several groups and make the suspect arbitrary)."""
    x = z / math.sqrt(2.0)
    e = math.erfc(x)                                   # P(|z_axis| >= z)
    if e > 0:
        return -math.log10(-math.expm1(k * math.log1p(-e)))
    # erfc underflows beyond x ~ 26; there p ~ k erfc(x) and log erfc(x) ~ -x^2 - log(x sqrt(pi))
    return -(math.log(k) - x * x - math.log(x * math.sqrt(math.pi))) / math.log(10)


def score(rows, fa):
    for seq in {r["seq"] for r in rows}:
        tune_clean = [r for r in rows if r["seq"] == seq and r["arm"] == "clean" and r["split"] == "tune"
                      and not r["failed"]]
        ref = [r["theta"] for r in tune_clean]
        for r in rows:
            if r["seq"] != seq or r["failed"]:
                continue
            own = [c["theta"] for c in tune_clean if c is not r] if any(c is r for c in tune_clean) else ref
            r["groups"] = group_scores(r["theta"], own)
            s = {g: surprise(r["groups"][g], len(GROUPS[g])) for g in GROUPS}
            r["suspect"] = max(s, key=s.get)
            r["score"] = s[r["suspect"]]
        tune = sorted((c["score"] for c in tune_clean), reverse=True)
        thr = tune[int(fa * len(tune))] if tune else float("inf")     # at most fa of tuning negatives above
        for r in rows:
            if r["seq"] == seq:
                r["threshold"] = thr
                r["flag"] = True if r["failed"] else r["score"] > thr


def auc(pos, neg):
    """Probability a positive outscores a negative (ties count half)."""
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def report(rows):
    out = ["# Phase 2 baseline monitor (Phase 1 blind estimates)", "",
           "Report split only (seed or clean index ending in 5-9). Score = -log10 of the smallest per-group tail "
           "probability; one threshold per sequence, set so that at most 5 % of the clean tuning runs (index ending "
           "in 0-4) exceed it. Detected counts failed runs (more than one map or no estimate) as detected; they are "
           "also shown on their own.", ""]
    rep = [r for r in rows if r["split"] == "report"]
    out += ["| seq | clean tune runs | threshold (-log10 p) | clean report runs | false alarms |",
            "|---|---|---|---|---|"]
    for seq in sorted({r["seq"] for r in rows}):
        neg = [r for r in rep if r["seq"] == seq and r["arm"] == "clean"]
        n_tune = sum(r["seq"] == seq and r["arm"] == "clean" and r["split"] == "tune" for r in rows)
        thr = next(r["threshold"] for r in rows if r["seq"] == seq)
        out.append(f"| {seq} | {n_tune} | {thr:.2f} | {len(neg)} | {sum(r['flag'] for r in neg)}/{len(neg)} |")
    out += ["", "| seq | error | tier | n | failed | detected | AUC vs clean | suspect correct | top suspects |",
            "|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rep:
        if r["arm"] != "clean":
            by[(r["seq"], r["arm"], r["tier"])].append(r)
    for (seq, arm, tier) in sorted(by):
        R = by[(seq, arm, tier)]
        neg = [r["score"] for r in rep if r["seq"] == seq and r["arm"] == "clean" and not r["failed"]]
        pos = [r["score"] for r in R if not r["failed"]]
        flagged = [r for r in R if r["flag"] and not r["failed"]]
        exp = EXPECTED.get(arm, set())
        right = f"{sum(r['suspect'] in exp for r in flagged)}/{len(flagged)}" if exp and flagged else "--"
        tops = defaultdict(int)
        for r in flagged:
            tops[r["suspect"]] += 1
        top = ", ".join(f"{g} {c}" for g, c in sorted(tops.items(), key=lambda x: -x[1])) or "--"
        out.append(f"| {seq} | {arm} | {tier} | {len(R)} | {sum(r['failed'] for r in R)} | "
                   f"{sum(r['flag'] for r in R)}/{len(R)} | {auc(pos, neg):.2f} | {right} | {top} |")
    out += ["", "Suspect correct: share of flagged, non-failed runs whose top group matches the injected error "
            "(toff->td, rbc->rbc, tbc->tbc, isf/isfs->sg or sa). imis and rst have no matching blind group.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", action="append", default=None,
                    help="run folder root; repeatable (default /data/tkocher/oasis_results)")
    ap.add_argument("--out", default=os.path.expanduser("~/phase2"))
    ap.add_argument("--seqs", nargs="+", default=["MH01", "MH03"])
    ap.add_argument("--fa", type=float, default=0.05, help="target false-alarm rate on clean tuning runs")
    a = ap.parse_args()
    loaded = load(a.results or ["/data/tkocher/oasis_results"], set(a.seqs))
    rows = [r for r in loaded if not r["no_estimate"]]
    score(rows, a.fa)
    os.makedirs(a.out, exist_ok=True)
    cols = ["run", "seq", "arm", "tier", "seed", "split", "maps", "valid", "ate_mm", "failed", "score", "suspect",
            "flag"] + list(GROUPS)
    with open(os.path.join(a.out, "inventory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            g = r.get("groups", {})
            w.writerow([r.get(c, "") if c not in GROUPS else g.get(c, "") for c in cols])
    skipped = sorted(r["run"] for r in loaded if r["no_estimate"])
    text = report(rows) + (f"\nLeft out, single map but no blind estimate ({len(skipped)}): {', '.join(skipped)}\n"
                           if skipped else "")
    open(os.path.join(a.out, "baseline_report.md"), "w").write(text)
    print(text)
    print(f"{len(rows)} runs -> {a.out}/inventory.csv, baseline_report.md")


if __name__ == "__main__":
    main()
