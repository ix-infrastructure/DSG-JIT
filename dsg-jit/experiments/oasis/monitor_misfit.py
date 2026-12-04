#!/usr/bin/env python3
"""Phase 2 redesign, amendment 1: fixed-hypothesis IMU-intrinsics fit on every run (sg, mg, sa, ma free).

  python3 monitor_misfit.py RUN_DIR [RUN_DIR ...] [--out ~/phase2/misfit] [--force]

Same free set and solver call as Phase 1's `imis` oracle fit (calib_reestimate.py: CalibBA(P, free=groups),
solve(max_iter=40), CRLB = sqrt diag of the inverse marginal information), but run identically on every run
regardless of the injected error, so it is deployable. Writes <out>/<run>.json:
  {run, free, theta (25, THETA_NAMES order), crlb {name: value}, cost0, cost, iterations, seconds, imu_gated}
or {run, error}. Skips runs whose output exists unless --force. Does not read results of other runs.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dsg_jit.calib import CalibBA, THETA_NAMES, load_problem  # noqa: E402

FREE = ["sg", "mg", "sa", "ma"]           # = calib_reestimate.ORACLE["imis"]


def fit(run_dir):
    run = os.path.basename(os.path.normpath(run_dir))
    rec = {"run": run, "free": FREE, "theta_names": THETA_NAMES}
    exp = os.path.join(run_dir, "export")
    if not any(os.path.exists(os.path.join(exp, f)) for f in ("meta.txt", "meta.txt.gz")):
        return dict(rec, error="no export")
    P = load_problem(exp)
    if P.n_kf < 10:
        return dict(rec, error="map too small")
    ba = CalibBA(P, free=FREE)
    r = ba.solve(max_iter=40)
    rec.update(theta=r.theta.tolist(), cost0=r.cost0, cost=r.cost, iterations=r.iterations,
               seconds=round(r.seconds, 2), imu_gated=int(ba.imu_gated.sum()), n_kf=P.n_kf)
    try:
        I, idx = ba.marginal_information(FREE)
        rec["crlb"] = dict(zip([THETA_NAMES[k] for k in idx], np.sqrt(np.diag(np.linalg.inv(I))).tolist()))
    except np.linalg.LinAlgError:
        rec["crlb"] = None
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=os.path.expanduser("~/phase2/misfit"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d in a.runs:
        run = os.path.basename(os.path.normpath(d))
        dst = os.path.join(a.out, run + ".json")
        if os.path.exists(dst) and not a.force:
            continue
        t = time.time()
        try:
            rec = fit(d)
        except Exception as e:              # noqa: BLE001 -- one bad map must not drop the batch
            rec = {"run": run, "error": f"{type(e).__name__}: {e}"}
        json.dump(rec, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print(f"{time.strftime('%H:%M:%S')} {run}: {rec.get('error', 'ok')} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
