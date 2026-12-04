#!/usr/bin/env python3
"""Phase 2 step 3: per-run residual features for the silent-miscalibration monitor (no ground truth).

  python3 monitor_features.py <run_dir> [...] [--out ~/phase2/features] [--force]     one JSON per run
  python3 monitor_features.py --table [--out ~/phase2/features]                       merge into features.csv

Each run directory needs export/ (OASIS_EXPORT=1) and record.json. Features are computed at the exported states
(what ORB-SLAM3 optimized under its own, possibly wrong, calibration), from the largest map. IMU intervals whose
whitened 9-dof cost exceeds IMU_GATE x the median are dropped first (they span a tracking reset; see
dsg_jit/calib/solver.py). Signals, following the Phase 2 playbook:

  td_hat_ms        time offset: shift of the gyro window (same convention as Phase 1's td) that best aligns the
                   gyro-integrated rotation of every interval with the keyframe rotation Ri^T Rj (grid +-50 ms,
                   parabolic refinement)
  rot_A_*          gyro block: eR ~ A theta + c T over intervals, theta = log(gyro dR), eR = log(dR^T Ri^T Rj).
                   diag(A) responds to gyro scale (sg_*, %), the antisymmetric part to a camera-IMU rotation
                   (rbc_*, deg), the symmetric off-diagonal to gyro misalignment (mg_*, deg)
  acc_B_*          accel block, fitted jointly with the lever arm: eV ~ B dV + c T + (Rij [wj]x - [wi]x) dt,
                   eV = Ri^T (vj - vi - g T) - dV. diag(B) -> accel scale (sa_*, %), off-diagonal -> accel
                   misalignment (ma_*, deg); dt -> camera-IMU translation (tbc_*, cm)
  bias_ptp_*       range of the gyro / accel bias over the map (ORB-SLAM3 partly absorbs scale into bias)
  st_*             stereo: share of stereo observations, median right-column residual, its slope against
                   disparity and against image column, and the vertical residual against image row (stereo
                   rotation is not in Phase 1's model)
  health           reprojection median, IMU whitened cost median, gated intervals, maps / resets / coverage

The "deg" and "%" labels are first-order readings of the fitted matrices; the monitor only uses them as
z-scores against clean runs of the same sequence.

Redesign (2026-12-04): every rot_A_* and acc_* slope also gets <name>_se, its ordinary least-squares standard
error from the same fit (sigma^2 (X^T X)^-1, sigma^2 = RSS / (n - p); per residual axis for the gyro block,
joint for the accel block; combinations of matrix entries add variances as if independent). OLS ignores
correlated and uneven residuals, so the SE is optimistic; the monitor scales it by a factor k learned on clean
runs (monitor_k.py).
"""
import argparse, csv, glob, json, os, re, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dsg_jit.calib.export import load_problem  # noqa: E402
from dsg_jit.calib.solver import IMU_GATE, _sqrt_info  # noqa: E402

GRAVITY = np.array([0.0, 0.0, -9.81])
TAU_MS = np.arange(-50, 51, 1.0)
RUN = re.compile(r"x(?P<seq>MH0\d|V\d{3})_L(?P<tier>\d)_(?P<arm>[a-z]+)_(?:s|r)(?P<seed>\d+)$")
TV = re.compile(r"x(?P<seq>tv\d)_(?P<arm>cal|nos|raw)_s(?P<seed>\d+)$")


def skew(v):
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return K - np.swapaxes(K, -1, -2)


def so3_exp(w):
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    ths = np.where(th < 1e-9, 1.0, th)
    A = np.where(th < 1e-9, 1.0, np.sin(ths) / ths)
    B = np.where(th < 1e-9, 0.5, (1 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + A * K + B * K @ K


def so3_log(R):
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)[..., None]
    v = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    return np.where(th < 1e-7, v, v * th / np.where(s < 1e-12, 1.0, s))


def integrate(P, tau, bias, with_acc=False):
    """Re-integrate every interval over [t_i + tau, t_j + tau) at the bias of keyframe i, as ORB-SLAM3's
    recursion does (dP, dV with the previous dR, then dR). tau: (T,) seconds. Returns dR (T, M, 3, 3) and,
    with_acc, dV and dP (T, M, 3)."""
    T0 = P.t[P.imu_i][None, :] + tau[:, None]
    T1 = P.t[P.imu_j][None, :] + tau[:, None]
    s, dt = P.win_s[None], P.win_dt[None]
    shape = (len(tau), len(P.imu_i))
    dR = np.broadcast_to(np.eye(3), shape + (3, 3)).copy()
    dV, dP = np.zeros(shape + (3,)), np.zeros(shape + (3,))
    gyr = P.win_w - bias[:, None, :3]
    acc = P.win_a - bias[:, None, 3:]
    for k in range(P.win_s.shape[1]):
        te = np.clip(np.minimum(s[..., k] + dt[..., k], T1) - np.maximum(s[..., k], T0), 0.0, None) * (dt[..., k] > 0)
        if not te.any():
            continue
        if with_acc:
            a = np.einsum("tmij,mj->tmi", dR, acc[:, k])
            dP = dP + dV * te[..., None] + 0.5 * a * te[..., None] ** 2
            dV = dV + a * te[..., None]
        dR = dR @ so3_exp(gyr[None, :, k] * te[..., None])
    return (dR, dV, dP) if with_acc else dR


def lstsq(X, y):
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    return sol


def ols_var(X, resid):
    """Variance of OLS coefficients. resid (n,) -> (p,) ; resid (n, c) -> (p, c), one column per residual axis."""
    n, p = X.shape
    XtXi = np.diag(np.linalg.pinv(X.T @ X))
    s2 = np.sum(resid ** 2, axis=0) / max(n - p, 1)
    return np.multiply.outer(XtXi, s2) if resid.ndim == 2 else XtXi * s2


def gyro_at(P, t, bias_g):
    """Mean bias-corrected gyro over +-10 ms around each time t (from the windows that start there)."""
    out = np.zeros((len(t), 3))
    for r, tr in enumerate(t):
        m = (np.abs(P.win_s[r] - tr) <= 0.01) & (P.win_dt[r] > 0)
        out[r] = P.win_w[r][m].mean(0) - bias_g[r] if m.any() else np.nan
    return out


def features(run_dir):
    rec = json.load(open(os.path.join(run_dir, "record.json")))
    f = {"run": os.path.basename(os.path.normpath(run_dir)), "maps": rec.get("maps_in_atlas"),
         "valid": rec.get("valid"), "frac_tracked": rec.get("frac_tracked"), "new_map": rec.get("new_map"),
         "reset_bad_imu": rec.get("reset_bad_imu")}
    exp = os.path.join(run_dir, "export")
    if not any(os.path.exists(os.path.join(exp, n)) for n in ("meta.txt", "meta.txt.gz")):
        return {**f, "error": "no export"}
    P = load_problem(exp)
    if P.n_kf < 10:
        return {**f, "error": "map too small", "n_kf": P.n_kf}
    f.update(n_kf=P.n_kf, n_obs=int(len(P.obs_kf)), n_imu=int(len(P.imu_i)))
    Rbc, tbc = P.Tbc[:3, :3], P.Tbc[:3, 3]

    # ---- stereo and reprojection
    k, m = P.obs_kf, P.obs_mp
    Rwc = P.Rwb[k] @ Rbc
    pwc = P.pwb[k] + np.einsum("nij,j->ni", P.Rwb[k], tbc)
    Pc = np.einsum("nji,nj->ni", Rwc, P.X[m] - pwc)
    z = Pc[:, 2]
    ok = z > 0
    u = P.fx * Pc[:, 0] / np.where(ok, z, 1) + P.cx
    v = P.fy * Pc[:, 1] / np.where(ok, z, 1) + P.cy
    ru, rv = u - P.obs_uv[:, 0], v - P.obs_uv[:, 1]
    st = ok & (P.obs_ur >= 0)
    rr = (u - P.bf / np.where(ok, z, 1)) - P.obs_ur
    f["reproj_px_med"] = float(np.median(np.hypot(ru, rv)[ok]))
    f["st_frac"] = float(st.mean())
    g = st & (np.abs(rr) < 5)
    if g.sum() > 100:
        disp = P.bf / z[g]
        col = (P.obs_uv[g, 0] - P.cx) / P.fx
        f["st_rr_med"] = float(np.median(rr[g]))
        f["st_rr_vs_disp"] = float(lstsq(np.column_stack([np.ones(g.sum()), disp]), rr[g])[1])
        f["st_rr_vs_col"] = float(lstsq(np.column_stack([np.ones(g.sum()), col]), rr[g])[1])
    gv = ok & (np.abs(rv) < 5)
    f["st_rv_vs_row"] = float(lstsq(np.column_stack([np.ones(gv.sum()), (P.obs_uv[gv, 1] - P.cy) / P.fy]), rv[gv])[1])

    if len(P.imu_i) < 20:
        return {**f, "error": "too few imu intervals"}
    i, j = P.imu_i, P.imu_j
    bias = P.bias[i]
    Ri, Rj, Tij = P.Rwb[i], P.Rwb[j], P.t[j] - P.t[i]
    Rij = np.swapaxes(Ri, -1, -2) @ Rj

    # ---- gate (as the Phase 1 estimator) and health
    dR0, dV0, dP0 = (x[0] for x in integrate(P, np.zeros(1), bias, with_acc=True))
    eR = so3_log(np.swapaxes(dR0, -1, -2) @ Rij)
    RiT = np.swapaxes(Ri, -1, -2)
    eV = np.einsum("mij,mj->mi", RiT, P.v[j] - P.v[i] - GRAVITY * Tij[:, None]) - dV0
    eP = np.einsum("mij,mj->mi", RiT, P.pwb[j] - P.pwb[i] - P.v[i] * Tij[:, None]
                   - 0.5 * GRAVITY * Tij[:, None] ** 2) - dP0
    e2 = np.sum(np.einsum("mij,mj->mi", _sqrt_info(P.imu_C[:, :9, :9]), np.hstack([eR, eV, eP])) ** 2, 1)
    keep = e2 <= IMU_GATE * np.median(e2)
    f.update(imu_cost_med=float(np.median(e2[keep])), imu_gated=int((~keep).sum()))

    # ---- time offset: gyro shift that best explains the keyframe rotations
    dRt = integrate(P, TAU_MS / 1000.0, bias)
    cost = np.array([np.sum(so3_log(np.swapaxes(dRt[t], -1, -2) @ Rij)[keep] ** 2) for t in range(len(TAU_MS))])
    b = int(np.argmin(cost))
    off = 0.0
    if 0 < b < len(TAU_MS) - 1:
        c0, c1, c2 = cost[b - 1], cost[b], cost[b + 1]
        den = c0 - 2 * c1 + c2
        off = 0.5 * (c0 - c2) / den if den > 0 else 0.0
    f["td_hat_ms"] = float(TAU_MS[b] + off * (TAU_MS[1] - TAU_MS[0]))
    f["td_cost_ratio"] = float(cost[len(TAU_MS) // 2] / max(cost[b], 1e-300))

    # ---- gyro block: eR ~ A theta + c T
    th = so3_log(dR0)[keep]
    X = np.column_stack([th, Tij[keep]])
    sol = lstsq(X, eR[keep])                 # (4, 3): rows = regressors, cols = residual axes
    A = sol[:3].T
    VA = ols_var(X, eR[keep] - X @ sol)[:3].T     # VA[a, b] = var(A[a, b])
    asym = 0.5 * (A - A.T)
    sym = 0.5 * (A + A.T)
    pair_se = lambda p, q: float(np.sqrt(0.25 * (VA[p, q] + VA[q, p])))
    for a, n in enumerate("xyz"):
        f[f"rot_A_sg_{n}"] = float(100 * A[a, a])
        f[f"rot_A_sg_{n}_se"] = float(100 * np.sqrt(VA[a, a]))
        p, q = [(2, 1), (0, 2), (1, 0)][a]
        f[f"rot_A_rbc_{n}"] = float(np.degrees(asym[p, q]))
        f[f"rot_A_rbc_{n}_se"] = float(np.degrees(pair_se(p, q)))
    for (p, q) in ((0, 1), (0, 2), (1, 2)):
        f[f"rot_A_mg_{p}{q}"] = float(np.degrees(sym[p, q]))
        f[f"rot_A_mg_{p}{q}_se"] = float(np.degrees(pair_se(p, q)))

    # ---- accel block with lever arm: eV ~ B dV + c T + (Rij [wj]x - [wi]x) dt
    wi = gyro_at(P, P.t[i], bias[:, :3])
    wj = gyro_at(P, P.t[j], P.bias[j][:, :3])
    lev = Rij @ skew(wj) - skew(wi)
    good = keep & np.isfinite(lev).all((1, 2))
    rows, ys = [], []
    for r in np.flatnonzero(good):
        for a in range(3):
            row = np.zeros(15)
            row[3 * a:3 * a + 3] = dV0[r]
            row[9 + a] = Tij[r]
            row[12:15] = lev[r, a]
            rows.append(row)
            ys.append(eV[r, a])
    M, yv = np.array(rows), np.array(ys)
    u_ = lstsq(M, yv)
    su = np.sqrt(ols_var(M, yv - M @ u_))
    B = u_[:9].reshape(3, 3)
    for a, n in enumerate("xyz"):
        f[f"acc_B_sa_{n}"] = float(100 * B[a, a])
        f[f"acc_B_sa_{n}_se"] = float(100 * su[4 * a])
        f[f"acc_tbc_{n}"] = float(100 * u_[12 + a])
        f[f"acc_tbc_{n}_se"] = float(100 * su[12 + a])
    for (p, q) in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)):
        f[f"acc_B_ma_{p}{q}"] = float(np.degrees(B[p, q]))
        f[f"acc_B_ma_{p}{q}_se"] = float(np.degrees(su[3 * p + q]))

    # ---- bias excursions
    for a, n in enumerate(("gx", "gy", "gz", "ax", "ay", "az")):
        f[f"bias_ptp_{n}"] = float(np.ptp(P.bias[:, a]))
    return f


def label(run):
    m = RUN.match(run)
    if m:
        return {"seq": m["seq"], "arm": m["arm"], "tier": int(m["tier"]), "seed": int(m["seed"])}
    m = TV.match(run)
    if m:
        return {"seq": m["seq"], "arm": "tumvi_" + m["arm"] if m["arm"] != "cal" else "clean", "tier": 0,
                "seed": int(m["seed"])}
    return {"seq": "", "arm": "", "tier": "", "seed": ""}


def table(out):
    rows = []
    for fn in sorted(glob.glob(os.path.join(out, "*.json"))):
        try:
            r = json.load(open(fn))
        except ValueError:
            continue
        rows.append({**label(r["run"]), **r})
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    path = os.path.join(out, "features.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs, {len(cols)} columns -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=os.path.expanduser("~/phase2/features"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--table", action="store_true", help="merge the per-run JSON files into features.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.table:
        return table(a.out)
    for r in a.runs:
        name = os.path.basename(os.path.normpath(r))
        dst = os.path.join(a.out, name + ".json")
        if os.path.exists(dst) and not a.force:
            continue
        t = time.time()
        try:
            f = features(r)
        except Exception as e:                       # noqa: BLE001 -- record and move on
            f = {"run": name, "error": f"{type(e).__name__}: {e}"}
        json.dump(f, open(dst, "w"))
        print(f"{name}: {f.get('error') or 'ok'} ({time.time() - t:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
