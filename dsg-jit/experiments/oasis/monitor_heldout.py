#!/usr/bin/env python3
"""Phase 2 step 6: held-out check of the frozen detector (monitor_detect.py, hybrid signals by default).

  python3 monitor_heldout.py [--features ...] [--runs ...] [--out ~/phase2] [--variant hybrid] [--fa 0.05]

Nothing here is tuned on held-out data. Two protocols:

  transfer   reference = the pooled clean tuning runs of MH01 and MH03 (index 0-4; leave-one-out for themselves),
             threshold = the --fa quantile of their scores. Applied unchanged to the clean runs of MH04, MH05,
             V101, V103, V201, V203 (false alarms; same rig, other motion), to the MH01/MH03 report split (the
             development numbers under pooled normalization, for comparison), and to TUM-VI (other rig): cal =
             negatives, nos / raw = real factory IMU miscalibration (scale + misalignment; raw adds turn-on bias).
  platform   TUM-VI only, as on a new robot: reference and threshold from TUM-VI cal runs of the other rooms
             (leave-one-room-out), no error labels used. cal = negatives, nos / raw = positives.

Attribution on TUM-VI counts a flagged run as correct when its top specific group is an IMU intrinsic group
(sg, sa, mg, ma). Runs with more than one map or valid=false are "failed" (detected, listed apart). Writes
monitor_heldout_<variant>.md.
"""
import argparse, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitor_detect import SPECIFIC, load, signals, surprise  # noqa: E402

DEV = ["MH01", "MH03"]
HELD = ["MH04", "MH05", "V101", "V103", "V201", "V203"]
INTRINSIC = {"sg", "sa", "mg", "ma"}


def group_scores(r, ref, sig):
    """Group scores of run r against reference runs ref (r itself excluded)."""
    out = {}
    for g, s in sig.items():
        zs = []
        for src, c in s:
            v = np.array([t[src].get(c, np.nan) for t in ref if t is not r])
            v = v[np.isfinite(v)]
            x = r[src].get(c, np.nan)
            if len(v) >= 5 and np.isfinite(x) and v.std(ddof=1) > 0:
                zs.append(abs(x - v.mean()) / v.std(ddof=1))
        if zs:
            out[g] = surprise(max(zs), len(zs))
    return out


def judge(runs, ref, sig, thr):
    for r in runs:
        if r["failed"]:
            r.update(flag=True, top=None, score=np.inf)
            continue
        g = group_scores(r, ref, sig)
        if not g:
            r.update(flag=None, top=None, score=np.nan)
            continue
        spec = sorted(((v, k) for k, v in g.items() if k in SPECIFIC), reverse=True)
        r.update(score=max(g.values()), top=spec[0][1] if spec else None)
        r["flag"] = r["score"] > thr


def threshold(ref, sig, fa):
    s = sorted((max(group_scores(r, ref, sig).values(), default=-np.inf) for r in ref), reverse=True)
    return s[int(fa * len(s))]


def transfer_table(rows, ref, sig):
    """Per signal: share of clean silent runs with |z| > 3 against the pooled transfer reference."""
    ok = [r for r in rows if not r["failed"] and r["arm"] == "clean"]
    sets = [("dev report", [r for r in ok if r["seq"] in DEV and r["split"] == "report"]),
            ("held-out EuRoC", [r for r in ok if r["seq"] in HELD]),
            ("TUM-VI cal", [r for r in ok if r["seq"].startswith("tv")])]
    L = ["", "## Per-signal transfer (clean runs only)", "",
         "Share of clean runs whose |z| against the pooled MH01+MH03 tuning reference exceeds 3 (a signal that "
         "transfers stays near 0 %). Diagnostic only: choosing signals from this table would contaminate the "
         "held-out sets.", "",
         "| group | signal | " + " | ".join(f"{n} (n={len(R)})" for n, R in sets) + " | held-out median abs z |",
         "|---|---|" + "---|" * len(sets) + "---|"]
    for g, s in sig.items():
        for src, c in s:
            v = np.array([r[src].get(c, np.nan) for r in ref])
            v = v[np.isfinite(v)]
            if len(v) < 5 or v.std(ddof=1) == 0:
                continue
            mu, sd = v.mean(), v.std(ddof=1)
            z = [np.array([abs(r[src].get(c, np.nan) - mu) / sd for r in R if np.isfinite(r[src].get(c, np.nan))])
                 for _, R in sets]
            name = ("blind estimate " if src == "e" else "") + c
            med = f"{np.median(z[1]):.1f}" if len(z[1]) else "--"
            L.append(f"| {g} | {name} | " + " | ".join(f"{(a > 3).mean():.0%}" if len(a) else "--" for a in z)
                     + f" | {med} |")
    return L


def line(name, R, intrinsic=False):
    silent = [r for r in R if not r["failed"] and r["flag"] is not None]
    flagged = [r for r in silent if r["flag"]]
    tops = defaultdict(int)
    for r in flagged:
        tops[r["top"]] += 1
    cell = f"{sum(INTRINSIC.__contains__(r['top']) for r in flagged)}/{len(flagged)}" if intrinsic else ""
    return (f"| {name} | {len(R)} | {len(R) - len(silent)} | {sum(bool(r['flag']) for r in R)}/{len(R)} | "
            + (f"{cell} | " if intrinsic else "")
            + (", ".join(f"{g} {c}" for g, c in sorted(tops.items(), key=lambda x: -x[1])) or "--") + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.expanduser("~/phase2/features/features.csv"))
    ap.add_argument("--runs", default=os.path.expanduser("~/phase2/feature_runs.txt"))
    ap.add_argument("--out", default=os.path.expanduser("~/phase2"))
    ap.add_argument("--variant", default="hybrid", choices=["hybrid", "features", "estimates"])
    ap.add_argument("--fa", type=float, default=0.05)
    a = ap.parse_args()
    rows = [r for r in load(a.features, a.runs) if not r["missing"]]
    sig = signals(a.variant)
    ref = [r for r in rows if r["seq"] in DEV and r["arm"] == "clean" and r["split"] == "tune" and not r["failed"]]
    thr = threshold(ref, sig, a.fa)
    tv = [r for r in rows if r["seq"].startswith("tv")]
    L = [f"# Phase 2 held-out check ({a.variant}, frozen)", "",
         f"Transfer reference: {len(ref)} pooled clean tuning runs of MH01+MH03; threshold {thr:.2f} "
         f"(at most {a.fa:.0%} of them above). Detected = flagged; failed runs count as detected and are also "
         "listed on their own.", "",
         "## EuRoC clean runs (false alarms)", "", "| set | runs | failed | flagged | top groups of flags |",
         "|---|---|---|---|---|"]
    dev_rep = [r for r in rows if r["seq"] in DEV and r["split"] == "report"]
    judge(dev_rep + [r for r in rows if r["seq"] in HELD] + tv, ref, sig, thr)
    for s in DEV:
        L.append(line(f"{s} clean, report split (development)", [r for r in dev_rep if r["seq"] == s
                                                                  and r["arm"] == "clean"]))
    for s in HELD:
        L.append(line(f"{s} clean (held out)", [r for r in rows if r["seq"] == s and r["arm"] == "clean"]))
    held = [r for r in rows if r["seq"] in HELD and r["arm"] == "clean"]
    L.append(line("**all held-out EuRoC clean**", held))
    L += ["", "Development tier 2 under the pooled reference (for comparison with the per-sequence report):", "",
          "| set | runs | failed | flagged | top groups of flags |", "|---|---|---|---|---|"]
    for arm in ("toff", "rbc", "tbc", "isf", "isfs", "imis", "rst"):
        L.append(line(f"MH01+MH03 {arm} tier 2", [r for r in dev_rep if r["arm"] == arm and r["tier"] == 2]))

    L += ["", "## TUM-VI (other rig), transfer reference", "",
          "| set | runs | failed | flagged | top is IMU intrinsic | top groups of flags |", "|---|---|---|---|---|---|"]
    for arm, name in (("clean", "cal (negatives)"), ("tumvi_nos", "nos: scale + misalignment"),
                      ("tumvi_raw", "raw: + turn-on bias")):
        L.append(line(name, [r for r in tv if r["arm"] == arm], intrinsic=True))

    L += ["", "## TUM-VI, platform reference (cal runs of the other rooms; threshold from them)", "",
          "| set | runs | failed | flagged | top is IMU intrinsic | top groups of flags |", "|---|---|---|---|---|---|"]
    thrs = []
    for room in sorted({r["seq"] for r in tv}):
        pref = [r for r in tv if r["arm"] == "clean" and r["seq"] != room and not r["failed"]]
        t = threshold(pref, sig, a.fa)
        thrs.append(t)
        judge([r for r in tv if r["seq"] == room], pref, sig, t)
    for arm, name in (("clean", "cal (negatives)"), ("tumvi_nos", "nos: scale + misalignment"),
                      ("tumvi_raw", "raw: + turn-on bias")):
        L.append(line(name, [r for r in tv if r["arm"] == arm], intrinsic=True))
    L += ["", f"Platform thresholds per held-out room: {', '.join(f'{t:.2f}' for t in thrs)}."]
    L += transfer_table(rows, ref, sig)
    text = "\n".join(L) + "\n"
    open(os.path.join(a.out, f"monitor_heldout_{a.variant}.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
