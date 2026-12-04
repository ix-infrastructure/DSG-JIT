#!/usr/bin/env python3
"""Phase 2 redesign: self-normalized monitor, one score per parameter group, one score per run.
(reports/Phase 2 redesign pre-registration.md, incl. amendment 1)

  python3 monitor_redesign.py fit   [--runs ~/phase2/feature_runs_dedup.txt] [--out ~/phase2/redesign]
  python3 monitor_redesign.py apply --model ~/phase2/redesign/model.json --runs RUNLIST --out DIR

fit    learns everything from the development clean TUNING runs (MH01 + MH03, index ending 0-4, pooled = one
       reference for the EuRoC rig), writes model.json, then scores every development run and writes
       redesign_dev.md (report split, previously seen held-out EuRoC, TUM-VI). Refuses h2* runs.
apply  scores any runs with a frozen model.json and writes per-run scores (redesign_apply.csv) and a summary.
       This is the one-shot evaluation on the fresh held-out set.

Components, each a z-score with expected value 0 on a correctly calibrated run:
  estimate axes   theta / (k_g CRLB), blind fit (td, rbc, tbc, sg, sa) and IMU-intrinsics fit (mg)
  residual slopes slope / (k_g SE), monitor_features.py (rot_A_sg, rot_A_rbc, rot_A_mg, acc_B_sa, acc_tbc)
  td_hat_ms       (x - mean) / sd over the pooled clean tuning runs (kept as is: physical zero, transfers)
  st_frac         same
  k_g = sqrt(mean u^2) over all axes of the sub-group on the clean tuning runs. Accel misalignment (ma, acc_B_ma)
  is not used (no detection on the tuning seeds, false alarms on seen held-out routes).
Groups (= suspects):  td | rot (camera-IMU rotation, gyro scale, gyro misalignment: merged) | tbc | sa | rst
Group score = -log10 P(largest |z| of its m components >= observed) under independent standard normals;
run score = largest group score, suspect = that group. Threshold = the score that at most 5 % of the clean tuning
runs exceed (leave-one-out for the td_hat_ms / st_frac reference on those runs). Runs with more than one map or
valid=false are "failed": flagged, no suspect, listed apart.
Correct suspect: toff->td; rbc, isf, imis->rot; tbc->tbc; isfs->rot or sa (gyro and accel scale both injected;
same rule as the 2026-11-30 write-up); rst->rst.
"""
import argparse, csv, json, math, os, re, subprocess, sys
from collections import defaultdict

import numpy as np

EST = {"td": ["td"], "rbc": ["rbc_x", "rbc_y", "rbc_z"], "tbc": ["tbc_x", "tbc_y", "tbc_z"],
       "sg": ["sg_x", "sg_y", "sg_z"], "sa": ["sa_x", "sa_y", "sa_z"],
       "mg": ["mg_01", "mg_02", "mg_10", "mg_12", "mg_20", "mg_21"]}
FIT = {"f_sg": ["rot_A_sg_x", "rot_A_sg_y", "rot_A_sg_z"], "f_rbc": ["rot_A_rbc_x", "rot_A_rbc_y", "rot_A_rbc_z"],
       "f_mg": ["rot_A_mg_01", "rot_A_mg_02", "rot_A_mg_12"], "f_sa": ["acc_B_sa_x", "acc_B_sa_y", "acc_B_sa_z"],
       "f_tbc": ["acc_tbc_x", "acc_tbc_y", "acc_tbc_z"]}
REF = ["td_hat_ms", "st_frac"]
GROUPS = {"td": ["td", "td_hat_ms"], "rot": ["rbc", "sg", "mg", "f_rbc", "f_sg", "f_mg"],
          "tbc": ["tbc", "f_tbc"], "sa": ["sa", "f_sa"], "rst": ["st_frac"]}
CORRECT = {"toff": {"td"}, "rbc": {"rot"}, "isf": {"rot"}, "imis": {"rot"}, "tbc": {"tbc"}, "isfs": {"rot", "sa"},
           "rst": {"rst"}}
DEV, HELD = ["MH01", "MH03"], ["MH04", "MH05", "V101", "V103", "V201", "V203"]
EUROC = re.compile(r"(?:x|h2)(?P<seq>MH0\d|V\d{3})_L(?P<tier>\d)_(?P<arm>[a-z]+)_(?:s|r)(?P<seed>\d+)$")
TUMVI = re.compile(r"xtv(?P<room>\d)_(?P<arm>cal|nos|raw)_s(?P<seed>\d+)$")
HOME = os.path.expanduser("~/phase2")


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def read(d, misfit, feats):
    name = os.path.basename(os.path.normpath(d))
    m, t = EUROC.match(name), TUMVI.match(name)
    if m:
        row = dict(run=name, seq=m["seq"], tier=int(m["tier"]), arm=m["arm"], seed=int(m["seed"]))
    elif t:
        row = dict(run=name, seq=f"TV{t['room']}", tier=0, arm="clean" if t["arm"] == "cal" else "tumvi_" + t["arm"],
                   seed=int(t["seed"]))
    else:
        return None
    rec = jload(os.path.join(d, "record.json"))
    if rec is None:
        return None
    row["split"] = "tune" if row["seed"] % 10 <= 4 else "report"
    row["failed"] = rec.get("maps_in_atlas") != 1 or rec.get("valid") is False
    u = {}
    est = jload(os.path.join(d, "calib_estimate.json")) or {}
    b = est.get("blind") or {}
    if b.get("crlb"):
        th = dict(zip(est["theta_names"], b["theta"]))
        u.update({n: th[n] / b["crlb"][n] for g in ("td", "rbc", "tbc", "sg", "sa") for n in EST[g]
                  if (b["crlb"].get(n) or 0) > 0})
    mf = jload(os.path.join(misfit, name + ".json")) or {}
    if mf.get("crlb"):
        th = dict(zip(mf["theta_names"], mf["theta"]))
        u.update({n: th[n] / mf["crlb"][n] for n in EST["mg"] if (mf["crlb"].get(n) or 0) > 0})
    ft = jload(os.path.join(feats, name + ".json")) or {}
    u.update({n: ft[n] / ft[n + "_se"] for ns in FIT.values() for n in ns
              if ft.get(n) is not None and (ft.get(n + "_se") or 0) > 0})
    row["u"] = u
    row["raw"] = {n: ft[n] for n in REF if ft.get(n) is not None}
    return row


def load(runs_file, misfit, feats, allow_h2):
    rows, seen = [], set()
    for d in open(runs_file).read().split():
        name = os.path.basename(os.path.normpath(d))
        if name in seen:
            continue
        if name.startswith("h2") and not allow_h2:
            raise SystemExit("fit mode never reads the fresh held-out runs (h2*)")
        seen.add(name)
        r = read(d, misfit, feats)
        if r:
            rows.append(r)
    return rows


def surprise(z, m):
    """-log10 P(max |z_i| of m independent standard normals >= z), stable for large z."""
    x = z / math.sqrt(2.0)
    e = math.erfc(x)
    if e > 0:
        return -math.log10(-math.expm1(m * math.log1p(-e)))
    return -(math.log(m) - x * x - math.log(x * math.sqrt(math.pi))) / math.log(10)


def components(r, model, exclude_self=False):
    """z of every available component, by sub-group."""
    out = defaultdict(list)
    for sub, names in {**EST, **FIT}.items():
        k = model["k"][sub]
        out[sub] = [abs(r["u"][n]) / k for n in names if n in r["u"]]
    for n in REF:
        if n in r["raw"]:
            mu, sd = model["ref"][n]
            if exclude_self and r["run"] in model["ref_runs"]:        # leave-one-out on the tuning negatives
                v = [x for run, x in model["ref_vals"][n] if run != r["run"]]
                mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
            out[n] = [abs(r["raw"][n] - mu) / sd]
    return out


def score(r, model, exclude_self=False):
    if r["failed"]:
        r.update(flag=True, suspect=None, score=math.inf, groups={})
        return r
    c = components(r, model, exclude_self)
    g = {}
    for grp, subs in GROUPS.items():
        z = [v for s in subs for v in c.get(s, [])]
        if z:
            g[grp] = surprise(max(z), len(z))
    if not g:
        r.update(flag=None, suspect=None, score=math.nan, groups={})
        return r
    sus = max(g, key=g.get)
    r.update(groups=g, suspect=sus, score=g[sus])
    if "threshold" in model:
        r["flag"] = r["score"] > model["threshold"]
    return r


def fit(rows, fa):
    tune = [r for r in rows if r["seq"] in DEV and r["arm"] == "clean" and r["split"] == "tune" and not r["failed"]]
    model = {"k": {}, "ref": {}, "ref_vals": {}, "ref_runs": [r["run"] for r in tune], "n_tune": len(tune), "fa": fa}
    for sub, names in {**EST, **FIT}.items():
        u = np.array([r["u"][n] for r in tune for n in names if n in r["u"]])
        model["k"][sub] = float(np.sqrt(np.mean(u ** 2)))
    for n in REF:
        v = [(r["run"], r["raw"][n]) for r in tune if n in r["raw"]]
        model["ref_vals"][n] = v
        model["ref"][n] = (float(np.mean([x for _, x in v])), float(np.std([x for _, x in v], ddof=1)))
    s = sorted((score(r, model, exclude_self=True)["score"] for r in tune), reverse=True)
    model["threshold"] = float(s[int(fa * len(s))])
    return model


def frac(rs, key="flag"):
    return f"{sum(bool(r.get(key)) for r in rs)}/{len(rs)}"


def summarize(rows, title, sets):
    out = [f"# {title}", ""]
    out += ["| clean set | flagged | failed (counted as flagged) | top groups of flagged |", "|---|---|---|---|"]
    for label, S in sets:
        C = [r for r in S if r["arm"] == "clean" and r.get("flag") is not None]
        tops = defaultdict(int)
        for r in C:
            if r["flag"] and r["suspect"]:
                tops[r["suspect"]] += 1
        out.append(f"| {label} | {frac(C)} | {sum(r['failed'] for r in C)} | "
                   f"{', '.join(f'{g} {n}' for g, n in sorted(tops.items(), key=lambda x: -x[1])) or '--'} |")
    for label, S in sets:
        P = [r for r in S if r["arm"] in CORRECT and r.get("flag") is not None]
        if not P:
            continue
        out += ["", f"## Positives: {label}", "",
                "| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |",
                "|---|---|---|---|---|---|---|"]
        tot = defaultdict(lambda: [0, 0, 0, 0])
        for tier in sorted({r["tier"] for r in P}):
            for arm in CORRECT:
                R = [r for r in P if r["tier"] == tier and r["arm"] == arm]
                if not R:
                    continue
                det = [r for r in R if r["flag"]]
                ok = [r for r in det if not r["failed"]]
                right = sum(r["suspect"] in CORRECT[arm] for r in ok)
                tops = defaultdict(int)
                for r in ok:
                    tops[r["suspect"]] += 1
                out.append(f"| {tier} | {arm} | {len(R)} | {sum(r['failed'] for r in R)} | {len(det)}/{len(R)} | "
                           f"{right}/{len(ok)} | {', '.join(f'{g} {n}' for g, n in sorted(tops.items(), key=lambda x: -x[1]))} |")
                t = tot[tier]
                t[0] += len(R); t[1] += len(det); t[2] += right; t[3] += len(ok)
        for tier, (n, d, ri, o) in sorted(tot.items()):
            out.append(f"| {tier} | **all** | {n} | | **{d}/{n} ({100 * d / n:.0f} %)** | "
                       f"**{ri}/{o} ({100 * ri / max(o, 1):.0f} %)** | |")
    return out


def write_csv(rows, path):
    cols = ["run", "seq", "arm", "tier", "seed", "split", "failed", "flag", "score", "suspect"] + list(GROUPS)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c) for c in cols[:10]] + [r.get("groups", {}).get(g) for g in GROUPS])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "apply"])
    ap.add_argument("--runs", default=os.path.join(HOME, "feature_runs_dedup.txt"))
    ap.add_argument("--misfit", default=os.path.join(HOME, "misfit"))
    ap.add_argument("--features", default=os.path.join(HOME, "features2"))
    ap.add_argument("--model", default=os.path.join(HOME, "redesign", "model.json"))
    ap.add_argument("--out", default=os.path.join(HOME, "redesign"))
    ap.add_argument("--fa", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = load(a.runs, a.misfit, a.features, allow_h2=a.mode == "apply")
    if a.mode == "fit":
        model = fit(rows, a.fa)
        try:
            model["code"] = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse",
                                            "HEAD"], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
        json.dump(model, open(a.model, "w"), indent=1)
        for r in rows:
            score(r, model, exclude_self=True)
        sets = [("dev report MH01/MH03", [r for r in rows if r["seq"] in DEV and r["split"] == "report"]),
                ("dev tune MH01/MH03 (in-sample)", [r for r in rows if r["seq"] in DEV and r["split"] == "tune"])]
        sets += [(f"seen held-out {q}", [r for r in rows if r["seq"] == q]) for q in HELD]
        sets += [("seen held-out EuRoC all", [r for r in rows if r["seq"] in HELD]),
                 ("TUM-VI cal (other rig, EuRoC model)", [r for r in rows if r["seq"].startswith("TV")])]
        out = summarize(rows, "Phase 2 redesign: development results", sets)
        out += ["", "## Model", "", f"threshold {model['threshold']:.2f} (-log10 p), {model['n_tune']} clean tuning "
                f"runs, fa {model['fa']}", "", "| sub-group | k |", "|---|---|"]
        out += [f"| {s} | {k:.2f} |" for s, k in model["k"].items()]
        out += [f"| {n} reference | mean {mu:.4g}, sd {sd:.3g} |" for n, (mu, sd) in model["ref"].items()]
        tv = [r for r in rows if r["arm"] in ("tumvi_nos", "tumvi_raw")]
        out += ["", f"TUM-VI factory miscalibration (nos/raw): flagged {frac(tv)}, failed "
                f"{sum(r['failed'] for r in tv)}; suspects of silent flagged: "
                f"{dict(defaultdict(int, {g: sum(r['suspect'] == g for r in tv if r['flag'] and not r['failed']) for g in GROUPS}))}"]
        name = "redesign_dev"
    else:
        model = json.load(open(a.model))
        for r in rows:
            score(r, model)
        seqs = sorted({r["seq"] for r in rows})
        out = summarize(rows, f"Phase 2 redesign: frozen model applied ({a.model})",
                        [(f"{q}", [r for r in rows if r["seq"] == q]) for q in seqs] + [("all", rows)])
        name = "redesign_apply"
    write_csv(rows, os.path.join(a.out, name + ".csv"))
    open(os.path.join(a.out, name + ".md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
