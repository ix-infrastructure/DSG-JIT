#!/usr/bin/env python3
"""Phase 2 follow-up: where does the route-dependent bias of the blind calibration estimate come from?

  python3 calib_gt_test.py RUN_DIR [...] [--out ~/phase2/gttest] [--force]      one JSON per run
  python3 calib_gt_test.py --table [--out ~/phase2/gttest]                       gt_test.md

On clean runs (correct calibration, so every estimate should be ~0) the blind fit (sg, sa, rbc, tbc, td free)
is solved four ways on the same ORB-SLAM3 export, with the same IMU gate:
  orb        as Phase 1 / 2: every state starts at ORB-SLAM3's export and is optimized with theta
  gt_init    every keyframe state (pose, velocity, biases) starts at EuRoC ground truth, all still free
  gt_fix_pos keyframe positions and velocities held at ground truth; orientations start at ORB-SLAM3's and stay
             free with biases, points and theta (the main test: ground-truth trajectory shape)
  gt_fix_pv  positions, velocities AND orientations held at ground truth (kept for the record; see below)
Ground-truth orientation is not usable as a fixed reference: on the Vicon rooms the ground-truth body frame
differs from the IMU frame by a constant ~5 deg (V101), and on the machine hall the heading differs from
ORB-SLAM3's by a drifting 0.6-1.5 deg (tilt agrees within 0.1 deg), so holding it fixed pushes that gap into the
camera-IMU rotation. Positions on the machine hall come from the Leica tracker; use MH runs for gt_fix_pos.
Ground truth = mav0/state_groundtruth_estimate0 (body = IMU frame, like ORB-SLAM3's Twb), interpolated at the
keyframe times (linear; rotation by slerp), moved into ORB-SLAM3's world by the 4-DoF (yaw + translation) fit of
the keyframe positions: both worlds are gravity-aligned with z up. Keyframes outside the ground-truth time range
keep their ORB-SLAM3 state and stay free. Every estimate is reported in units of the orb variant's CRLB, so the
four variants share one scale. Caveat: EuRoC's ground truth is itself an estimate (Leica position + IMU on MH,
Vicon on V), computed with the published calibration; its own errors enter the fixed variants.
"""
import argparse, glob, json, os, re, sys, time
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dsg_jit.calib import CalibBA, THETA_NAMES, load_problem  # noqa: E402

BLIND = ["sg", "sa", "rbc", "tbc", "td"]
GROUP_AXES = {"td": ["td"], "rbc": ["rbc_x", "rbc_y", "rbc_z"], "tbc": ["tbc_x", "tbc_y", "tbc_z"],
              "sg": ["sg_x", "sg_y", "sg_z"], "sa": ["sa_x", "sa_y", "sa_z"]}
VARIANTS = ["orb", "gt_init", "gt_fix_pos", "gt_fix_pv"]
SEQDIR = {"MH01": "MH_01_easy", "MH02": "MH_02_easy", "MH03": "MH_03_medium", "MH04": "MH_04_difficult",
          "MH05": "MH_05_difficult", "V101": "V1_01_easy", "V102": "V1_02_medium", "V103": "V1_03_difficult",
          "V201": "V2_01_easy", "V202": "V2_02_medium", "V203": "V2_03_difficult"}
ROOTS = ["/data/tkocher/datasets/euroc", os.path.expanduser("~/phase2/datasets")]
RUN = re.compile(r"(?:x|h2)(?P<seq>MH0\d|V\d{3})_L0_clean_r(?P<k>\d+)$")


class FixedBA(CalibBA):
    """CalibBA with chosen keyframe state dimensions held at their current values (removed from the system
    the same way the gauge dimensions are)."""

    def __init__(self, P, free, fixed_dims, **kw):
        super().__init__(P, free=free, **kw)
        self.fixed_dims = np.asarray(fixed_dims, dtype=int)

    def _gauge_basis(self):
        Q, fixed = super()._gauge_basis()
        return Q, np.unique(np.concatenate([fixed, self.fixed_dims]))


def gt_dir(seq):
    for r in ROOTS:
        d = os.path.join(r, SEQDIR[seq], "mav0", "state_groundtruth_estimate0", "data.csv")
        if os.path.exists(d):
            return d
    raise FileNotFoundError(f"no ground truth for {seq}")


def gt_at(path, t):
    g = np.loadtxt(path, delimiter=",", comments="#")
    tg = g[:, 0] * 1e-9
    ok = (t >= tg[0]) & (t <= tg[-1])
    ti = np.clip(t, tg[0], tg[-1])
    lin = lambda c: np.stack([np.interp(ti, tg, g[:, k]) for k in c], -1)
    q = g[:, [5, 6, 7, 4]]                                  # w,x,y,z -> x,y,z,w
    R = Slerp(tg, Rotation.from_quat(q))(ti).as_matrix()
    return ok, R, lin([1, 2, 3]), lin([8, 9, 10]), lin([11, 12, 13, 14, 15, 16])


def align_4dof(src, dst):
    """yaw psi, translation tau with Rz(psi) src + tau ~ dst (least squares)."""
    a, b = src - src.mean(0), dst - dst.mean(0)
    psi = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    return Rz, dst.mean(0) - Rz @ src.mean(0)


def solve(P, variant, gt, max_iter):
    ok, Rg, pg, vg, bg = gt
    dims = []
    if variant in ("gt_fix_pos", "gt_fix_pv"):
        per = list(range(3, 9)) if variant == "gt_fix_pos" else list(range(9))
        dims = [15 * k + d for k in np.flatnonzero(ok) for d in per]
    ba = FixedBA(P, BLIND, dims)
    if variant in ("gt_init", "gt_fix_pv"):
        ba.Rwb[ok], ba.pwb[ok], ba.v[ok], ba.bias[ok] = Rg[ok], pg[ok], vg[ok], bg[ok]
    elif variant == "gt_fix_pos":
        ba.pwb[ok], ba.v[ok] = pg[ok], vg[ok]
    c0, parts0 = ba.evaluate()
    r = ba.solve(max_iter=max_iter)
    out = {"theta": r.theta.tolist(), "cost0": c0, "parts0": parts0, "cost": r.cost, "parts": ba.evaluate()[1],
           "iterations": r.iterations, "seconds": round(r.seconds, 1)}
    try:
        I, idx = ba.marginal_information(BLIND)
        out["crlb"] = dict(zip([THETA_NAMES[k] for k in idx], np.sqrt(np.diag(np.linalg.inv(I))).tolist()))
    except np.linalg.LinAlgError:
        out["crlb"] = None
    return out


def run(d, max_iter):
    name = os.path.basename(os.path.normpath(d))
    m = RUN.match(name)
    rec = {"run": name, "seq": m["seq"] if m else None, "theta_names": THETA_NAMES}
    if not m:
        return dict(rec, error="not a clean EuRoC run")
    P = load_problem(os.path.join(d, "export"))
    ok, Rg, pg, vg, bg = gt_at(gt_dir(m["seq"]), P.t)
    if ok.sum() < 10:
        return dict(rec, error="too few keyframes inside ground truth")
    Rz, tau = align_4dof(pg[ok], P.pwb[ok])
    Rg, pg, vg = Rz @ Rg, pg @ Rz.T + tau, vg @ Rz.T
    rot_err = np.degrees(np.linalg.norm(Rotation.from_matrix(np.swapaxes(P.Rwb[ok], 1, 2) @ Rg[ok]).as_rotvec(), axis=1))
    rec.update(n_kf=P.n_kf, n_kf_gt=int(ok.sum()), align_rmse_m=float(np.sqrt(np.mean(np.sum((pg[ok] - P.pwb[ok]) ** 2, 1)))),
               rot_err_med_deg=float(np.median(rot_err)), vel_err_med=float(np.median(np.linalg.norm(vg[ok] - P.v[ok], axis=1))))
    for v in VARIANTS:
        rec[v] = solve(P, v, (ok, Rg, pg, vg, bg), max_iter)
    return rec


def table(out):
    recs = [r for r in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, "*.json")))) if "orb" in r]
    lines = ["# Blind estimate on clean runs: ORB-SLAM3 states vs ground-truth states", "",
             f"{len(recs)} clean runs. u = theta / CRLB of the orb variant (same scale for all four). Route offset = mean "
             "u of a route's runs; the RMS over routes and axes of a group is the size of the route bias.", "",
             "| run set | n | align RMSE (cm) | rot diff (deg) |", "|---|---|---|---|"]
    by = defaultdict(list)
    for r in recs:
        by[r["seq"]].append(r)
    for s in sorted(by):
        R = by[s]
        lines.append(f"| {s} | {len(R)} | {100 * np.median([r['align_rmse_m'] for r in R]):.1f} | "
                     f"{np.median([r['rot_err_med_deg'] for r in R]):.2f} |")

    def u(r, v, n):
        th = dict(zip(r["theta_names"], r[v]["theta"]))
        return th[n] / r["orb"]["crlb"][n]

    lines += ["", "## Size of the route bias (RMS over routes and axes of the route-mean u)", "",
              "| group | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for g, axes in GROUP_AXES.items():
        cells = []
        for v in VARIANTS:
            means = [np.mean([u(r, v, n) for r in R]) for R in by.values() for n in axes]
            cells.append(f"{np.sqrt(np.mean(np.square(means))):.1f}")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines += ["", "## Within-route scatter (RMS of sd over routes with >= 3 runs)", "",
              "| group | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for g, axes in GROUP_AXES.items():
        cells = []
        for v in VARIANTS:
            sds = [np.std([u(r, v, n) for r in R], ddof=1) for R in by.values() if len(R) >= 3 for n in axes]
            cells.append(f"{np.sqrt(np.mean(np.square(sds))):.1f}")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines += ["", "## Route-mean u per axis", ""]
    for v in VARIANTS:
        lines += [f"### {v}", "", "| axis | " + " | ".join(sorted(by)) + " |", "|---|" + "---|" * len(by)]
        for g, axes in GROUP_AXES.items():
            for n in axes:
                lines.append(f"| {n} | " + " | ".join(f"{np.mean([u(r, v, n) for r in by[s]]):+.1f}" for s in sorted(by)) + " |")
        lines.append("")
    lines += ["## Fit costs (median over runs)", "", "| variant | start cost | final cost | final reproj | final imu | final bias |",
              "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        med = lambda f: np.median([f(r[v]) for r in recs])
        lines.append(f"| {v} | {med(lambda x: x['cost0']):.4g} | {med(lambda x: x['cost']):.4g} | "
                     f"{med(lambda x: x['parts']['reproj']):.4g} | {med(lambda x: x['parts'].get('imu', 0)):.4g} | "
                     f"{med(lambda x: x['parts'].get('bias', 0)):.4g} |")
    path = os.path.join(out, "gt_test.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=os.path.expanduser("~/phase2/gttest"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.table:
        return table(a.out)
    for d in a.runs:
        name = os.path.basename(os.path.normpath(d))
        dst = os.path.join(a.out, name + ".json")
        if os.path.exists(dst) and not a.force:
            continue
        t = time.time()
        try:
            rec = run(d, a.max_iter)
        except Exception as e:              # noqa: BLE001
            rec = {"run": name, "error": f"{type(e).__name__}: {e}"}
        json.dump(rec, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print(f"{time.strftime('%H:%M:%S')} {name}: {rec.get('error', 'ok')} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
