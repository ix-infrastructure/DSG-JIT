# Phase 2 redesign: pre-registration

Rica Calubaquib, 2026-12-04. Fixed before any redesign code is written or run, as Tanner's reply of 2026-12-01 ("Phase 2 reply: next steps for the monitor") asks. Nothing below changes after development starts; any deviation is reported as a deviation next to the result.

## Decision being tested

Option B: one time-boxed redesign of the silent-miscalibration monitor that scores each signal against **that run's own uncertainty** instead of against clean runs of one route. Time box: 2 weeks from 2026-12-04, i.e. frozen by **2026-12-18**. If it misses the false-alarm target below, Phase 2 closes with the 2026-11-30 write-up as it stands (Option A).

## Redesign (scope, fixed now)

1. Phase 1 blind estimates: `z_i = theta_hat_i / (k_g * CRLB_i)` from `calib_estimate.json`, one inflation factor `k_g` per parameter group, learned on development clean tuning runs only.
2. Residual fits (`rot_A_*`, `acc_B_*`, `acc_tbc_*`): fitted slope divided by its standard error from the same fit.
3. `td_hat_ms` and `st_frac` unchanged.
4. One score per parameter group (about 6), not 51 separate signals.
5. Reference: pooled over the development rig (EuRoC), never per route.
6. Camera-IMU rotation (`rbc`), gyro scale (`isf`) and gyro misalignment (`imis`) are reported as one suspect, "gyro / extrinsic rotation".

Development may use MH01, MH03 and the previously seen held-out sequences (MH04, MH05, V101, V103, V201, V203, TUM-VI).

## Fresh held-out set

| Item | Value |
|---|---|
| Sequences | EuRoC MH02 (MH_02_easy), V102 (V1_02_medium), V202 (V2_02_medium). Never run by anyone on Lambda before 2026-12-04. |
| Clean runs | 10 per sequence (30) |
| Positives | 7 error types (`toff`, `rbc`, `tbc`, `rst`, `isf`, `imis`, `isfs`) at tier 2, seeds 0-4, per sequence (105) |
| Generation | same as the Phase 1 S2 sweep: `phase2_suite.py` + `calib_perturb.py`, stock `EuRoC.yaml`, export image `oasis-orbslam3:24.04-p1export`, concurrency 3, then `orb_export.py` check and blind `calib_reestimate.py` |
| Run names | `h2{MH02,V102,V202}_L2_<arm>_s0X`, `h2{...}_L0_clean_rXX` in `~ricacalu/phase2/h2runs` |

The held-out runs are generated before development but not looked at: no monitor features, scores or per-run outputs are computed on them until the monitor is frozen. Only run completion and export-check pass counts are inspected while they run.

## Evaluation (run once)

One run of the frozen monitor on the 135 held-out runs, pooled EuRoC reference, no changes afterwards.

| Measure | Target | Counting rule |
|---|---|---|
| False alarms on held-out clean runs | at most 3 of 30 (10 %) | a clean run that fails outright (more than one map or `valid=false`) counts as an alarm, listed apart |
| Detection at tier 2 | at least 90 % (at least 95 of 105) | a positive that fails outright counts as detected, listed apart (same rule as the 2026-11-30 write-up) |
| Top suspect correct | at least 80 % | over detected positives that did not fail outright; `rbc`, `isf`, `imis` share the merged rotation suspect |

If a held-out run cannot be produced (download, harness or export-check failure), it is rerun with the same name; runs still missing after that are reported as missing, not replaced.

**Outcome rule.** False-alarm target missed: stop and close with Option A. False-alarm target met but detection or attribution missed: report the redesign as is, with the shortfall, for Tanner to decide.

## Amendment 1 (2026-12-04, before any held-out result was computed)

Redesign item 1 names "Phase 1 blind estimates". Blind mode frees only `sg, sa, rbc, tbc, td`, so it gives no estimate (and no CRLB) for IMU misalignment, one of the seven pre-registered error types. Added: a second fixed-hypothesis fit on **every** run, with the same free set as Phase 1's `imis` oracle fit (`sg, mg, sa, ma`; `monitor_misfit.py`, output `~/phase2/misfit/<run>.json`). It is run the same way on every run whatever the error, so it uses no knowledge of the injected error and is deployable. Its misalignment axes (`mg`, `ma`) are scored as `theta / (k * CRLB)` like the blind groups, with k learned on the development clean tuning runs only.

Status when this was written: the step-1 k analysis (`monitor_k.py`, blind groups only) had been run on development data. The fresh held-out runs (`h2*`) were still being generated; no monitor feature, score, estimate or ATE from them had been read beyond one pipeline smoke test (deleted). Held-out set, counting rules and pass criterion are unchanged.

## Freeze (2026-12-04)

Frozen before any held-out feature, score or misalignment fit was computed. Nothing below changes after this.

| Item | Value |
|---|---|
| Code | `dsg-jit/experiments/oasis/monitor_redesign.py`, `monitor_features.py`, `monitor_misfit.py` at commit `db621a8` |
| Model | `reports/phase2_results/redesign/model.json`, sha256 `a8a758a993e7bf26539dfd9c8925a0a24981627d56b839d51c328731e0c56d7d` (threshold 1.69 = -log10 p, from 40 pooled MH01+MH03 clean tuning runs) |
| Development results | `reports/phase2_results/redesign/redesign_dev.md`, `k_report.md` |
| Evaluation | `monitor_redesign.py apply --model <that file>` on the 135 `h2*` runs, after `monitor_misfit.py` and `monitor_features.py` on them; run once |

Design choices made during development, on development data only (MH01/MH03 and the previously seen held-out sequences): k = root-mean-square estimator (not median-based); accel misalignment (blind-free `ma`, `acc_B_ma`) left out; groups td / rot (merged `rbc`, `sg`, `mg` and their fits) / tbc / sa / rst; `isfs` counts as correct when the suspect is rot or sa (gyro and accel scale are both injected; same rule as the 2026-11-30 write-up, not stated earlier in this document).

Development expectation, written down before evaluation: false alarms near the 10 % line, tier-2 detection likely below 90 % (development report split 60/70, misses are camera-IMU translation 8/10 and rotation 2/10), attribution above 80 % (57/60).

## Result (2026-12-04, one evaluation, frozen model; `reports/phase2_results/redesign/h2_eval/`)

| Measure | Target | Held out (MH02, V102, V202) | Met |
|---|---|---|---|
| False alarms on clean runs | at most 3/30 | **14/30** (MH02 2/10, V102 3/10, V202 9/10); no clean run failed | **no** |
| Detection at tier 2 | at least 95/105 | 98/105 (93 %) | yes, but V202's 35/35 is not meaningful with 9/10 of its clean runs flagged |
| Top suspect correct | at least 80 % | 87/98 (89 %) | yes |

**Outcome (pre-registered rule): false-alarm target missed, so Phase 2 closes with Option A.** No change was made to the model after this evaluation.

Post-hoc reading of the false alarms (diagnostic only, not used to change anything): V202's alarms come from the blind accel-scale estimate (`sa` at 4-5 k CRLB on 8 of 10 clean runs), the same route-dependent offset seen on the development routes. The MH02 and V102 alarms come from `td_hat_ms` (0.3-0.6 ms against a reference sd of 0.13 ms from repeat runs of MH01/MH03): this signal has a physical zero but was kept as a z-score against repeat runs, so a sub-millisecond route shift is enough. Camera-IMU translation was the weakest error type (9/15 detected, 3/9 named correctly).
