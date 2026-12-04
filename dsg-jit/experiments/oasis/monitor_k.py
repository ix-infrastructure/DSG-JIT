#!/usr/bin/env python3
"""Phase 2 redesign, step 1: CRLB inflation factor k per parameter group (pre-registration 2026-12-04).

  python3 monitor_k.py [--runs ~/phase2/feature_runs.txt] [--out ~/phase2/redesign]

Self-normalized score of a Phase 1 blind estimate, per axis i:  z_i = theta_i / (k_g * CRLB_i)
(expected value 0 for a correct calibration; CRLB from the same run, so a weakly excited route gets a wide bound).
k_g is learned on the development clean TUNING runs only (MH01 + MH03, index ending 0-4, pooled = per rig).
Two estimators are reported: k_rms = sqrt(mean u^2) (makes E[z^2] = 1) and k_mad = median|u| / 0.6745 (robust).

Then, with k frozen from the tuning runs, the share of clean runs with |z| > 3 on any axis of a group, on:
  dev report split (MH01/MH03 index 5-9), previously seen EuRoC held-out (MH04 MH05 V101 V103 V201 V203),
  TUM-VI cal (other rig; k from EuRoC, so this is the hard transfer case).
and tier-2 detection power on the dev TUNING seeds only (0-4): share of runs whose injected group has
max |z| > 3. Never reads the fresh held-out h2* runs. Writes k_factors.json and k_report.md to --out.

Amendment 1: gyro and accel misalignment (mg, ma) come from the fixed-hypothesis IMU-intrinsics fit
(monitor_misfit.py, --misfit dir), all other groups from the blind fit. The imis arm counts as detected when
mg or ma exceeds the threshold.
"""
import argparse, json, os, re
from collections import defaultdict

import numpy as np

GROUPS = {"td": ["td"], "rbc": ["rbc_x", "rbc_y", "rbc_z"], "tbc": ["tbc_x", "tbc_y", "tbc_z"],
          "sg": ["sg_x", "sg_y", "sg_z"], "sa": ["sa_x", "sa_y", "sa_z"],
          "mg": ["mg_01", "mg_02", "mg_10", "mg_12", "mg_20", "mg_21"],
          "ma": ["ma_01", "ma_02", "ma_10", "ma_12", "ma_20", "ma_21"]}
FROM_MISFIT = {"mg", "ma"}
EXPECTED = {"toff": ("td",), "rbc": ("rbc",), "tbc": ("tbc",), "isf": ("sg",), "isfs": ("sa",),
            "imis": ("mg", "ma")}                                  # rst: no estimated group
MISFIT = os.path.expanduser("~/phase2/misfit")
DEV, HELD = ["MH01", "MH03"], ["MH04", "MH05", "V101", "V103", "V201", "V203"]
EUROC = re.compile(r"x(?P<seq>MH0\d|V\d{3})_L(?P<tier>\d)_(?P<arm>[a-z]+)_(?:s|r)(?P<seed>\d+)$")
TUMVI = re.compile(r"xtv(?P<room>\d)_(?P<arm>cal|nos|raw)_s(?P<seed>\d+)$")


def read(d):
    name = os.path.basename(os.path.normpath(d))
    m, t = EUROC.match(name), TUMVI.match(name)
    if name.startswith("h2"):
        raise SystemExit("refusing to read fresh held-out runs (h2*) before the monitor is frozen")
    if m:
        row = dict(run=name, seq=m["seq"], tier=int(m["tier"]), arm=m["arm"], seed=int(m["seed"]))
    elif t:
        row = dict(run=name, seq=f"TV{t['room']}", tier=0, arm="clean" if t["arm"] == "cal" else t["arm"],
                   seed=int(t["seed"]))
    else:
        return None
    try:
        rec = json.load(open(os.path.join(d, "record.json")))
        est = json.load(open(os.path.join(d, "calib_estimate.json")))
    except (OSError, ValueError):
        return None
    row["failed"] = rec.get("maps_in_atlas") != 1 or rec.get("valid") is False
    b = est.get("blind", {})
    if row["failed"] or not b.get("crlb"):
        return None
    th = dict(zip(est["theta_names"], b["theta"]))
    row["u"] = {n: th[n] / b["crlb"][n] for g, ns in GROUPS.items() if g not in FROM_MISFIT
                for n in ns if b["crlb"].get(n, 0) > 0}
    try:
        mf = json.load(open(os.path.join(MISFIT, name + ".json")))
        if mf.get("crlb"):
            mth = dict(zip(mf["theta_names"], mf["theta"]))
            row["u"].update({n: mth[n] / mf["crlb"][n] for g in FROM_MISFIT for n in GROUPS[g]
                             if mf["crlb"].get(n, 0) > 0})
    except (OSError, ValueError):
        pass
    row["split"] = "tune" if row["seed"] % 10 <= 4 else "report"
    return row


def load(runs_file):
    rows, seen = [], set()
    for d in open(runs_file).read().split():
        name = os.path.basename(os.path.normpath(d))
        if name in seen:
            continue
        seen.add(name)
        r = read(d)
        if r:
            rows.append(r)
    return rows


def kfit(us):
    us = np.asarray(us)
    return dict(n=len(us), mean=float(us.mean()), med_abs=float(np.median(np.abs(us))),
                p90_abs=float(np.percentile(np.abs(us), 90)),
                k_rms=float(np.sqrt(np.mean(us ** 2))), k_mad=float(np.median(np.abs(us)) / 0.6745))


def zmax(r, g, k):
    v = [abs(r["u"][n]) / k for n in GROUPS[g] if n in r["u"]]
    return max(v) if v else np.nan


def share(rows, g, k, thr=3.0):
    """g: one group with its k, or a tuple of groups with a dict of k."""
    if isinstance(g, tuple):
        z = np.array([np.nanmax([zmax(r, x, k[x]) for x in g]) if any(n in r["u"] for x in g for n in GROUPS[x])
                      else np.nan for r in rows])
    else:
        z = np.array([zmax(r, g, k) for r in rows])
    z = z[np.isfinite(z)]
    return (int((z > thr).sum()), len(z), float(np.median(z)) if len(z) else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.expanduser("~/phase2/feature_runs.txt"))
    ap.add_argument("--extra", nargs="*", default=[], help="more run-list files (e.g. TUM-VI / held-out folders)")
    ap.add_argument("--out", default=os.path.expanduser("~/phase2/redesign"))
    ap.add_argument("--misfit", default=MISFIT, help="monitor_misfit.py output folder (mg, ma)")
    a = ap.parse_args()
    globals()["MISFIT"] = a.misfit
    rows = load(a.runs)
    for f in a.extra:
        rows += [r for r in load(f) if r["run"] not in {x["run"] for x in rows}]
    clean = [r for r in rows if r["arm"] == "clean"]
    tune = [r for r in clean if r["seq"] in DEV and r["split"] == "tune"]
    out = ["# Phase 2 redesign step 1: CRLB inflation factor k", "",
           f"Blind estimates, u = theta / CRLB. k learned on {len(tune)} pooled MH01+MH03 clean tuning runs "
           "(index 0-4). Fresh held-out runs (h2*) not read.", "",
           "## u on the clean tuning runs, by axis", "",
           "| group | axis | n | mean u | median abs | p90 abs | MH01 median abs | MH03 median abs |",
           "|---|---|---|---|---|---|---|---|"]
    ks = {}
    for g, names in GROUPS.items():
        for n in names:
            f = kfit([r["u"][n] for r in tune if n in r["u"]])
            s = {q: np.median([abs(r["u"][n]) for r in tune if r["seq"] == q and n in r["u"]]) for q in DEV}
            out.append(f"| {g} | {n} | {f['n']} | {f['mean']:+.2f} | {f['med_abs']:.2f} | {f['p90_abs']:.2f} | "
                       f"{s['MH01']:.2f} | {s['MH03']:.2f} |")
        ks[g] = kfit([r["u"][n] for r in tune for n in names if n in r["u"]])
    out += ["", "## k per group (pooled axes)", "", "| group | k_rms | k_mad | mean u |", "|---|---|---|---|"]
    out += [f"| {g} | {f['k_rms']:.2f} | {f['k_mad']:.2f} | {f['mean']:+.2f} |" for g, f in ks.items()]
    sets = [("dev report MH01/MH03", [r for r in clean if r["seq"] in DEV and r["split"] == "report"]),
            ("dev tune (in-sample)", tune)]
    sets += [(f"held-out (seen) {q}", [r for r in clean if r["seq"] == q]) for q in HELD]
    sets += [("held-out (seen) EuRoC all", [r for r in clean if r["seq"] in HELD]),
             ("TUM-VI cal (other rig)", [r for r in clean if r["seq"].startswith("TV")])]
    for kname in ("k_rms", "k_mad"):
        out += ["", f"## Clean runs with group max |z| > 3, k = {kname}  (count/n, median max|z|)", "",
                "| set | " + " | ".join(GROUPS) + " | any group |", "|---|" + "---|" * (len(GROUPS) + 1)]
        for label, S in sets:
            cells = []
            for g in GROUPS:
                c, n, med = share(S, g, ks[g][kname])
                cells.append(f"{c}/{n} ({med:.1f})" if n else "--")
            anyg = [np.nanmax([zmax(r, g, ks[g][kname]) for g in GROUPS]) for r in S]
            cells.append(f"{sum(z > 3 for z in anyg)}/{len(anyg)}" if anyg else "--")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out += ["", f"Tier-2 detection power, dev TUNING seeds 0-4 only, injected group max |z| > 3 ({kname}):", "",
                "| seq | arm | group | detected | median z |", "|---|---|---|---|---|"]
        for q in DEV:
            for arm, g in EXPECTED.items():
                P = [r for r in rows if r["seq"] == q and r["arm"] == arm and r["tier"] == 2 and r["split"] == "tune"]
                c, n, med = share(P, g, {x: ks[x][kname] for x in g})
                out.append(f"| {q} | {arm} | {'+'.join(g)} | {c}/{n} | {med:.1f} |")
    os.makedirs(a.out, exist_ok=True)
    json.dump({g: f for g, f in ks.items()}, open(os.path.join(a.out, "k_factors.json"), "w"), indent=1)
    open(os.path.join(a.out, "k_report.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    counts = defaultdict(int)
    for r in rows:
        counts[(r["seq"], r["arm"] == "clean")] += 1
    print("\nloaded (seq, clean): n ->", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
