# Phase 2: silent-miscalibration monitor

Rica Calubaquib, 2026-11-30. Follows the Phase 2 playbook (2026-11-17) and the Phase 2 section of `Degradation framework roadmap.md`. Code: `dsg-jit/experiments/oasis/monitor_*.py`, `monitor_clean_runs.sh`. Results: `reports/phase2_results/`.

## Summary

- A ground-truth-free monitor reads one finished ORB-SLAM3 export, flags a wrong calibration and names the parameter group. On the development sequences (MH01, MH03; tuned on seeds 0-4, reported on 5-9) the hybrid monitor detects 69/70 tier-2 runs with 0/20 and 3/20 false alarms on clean runs, and its top suspect is right in 55/69 (79.7 %). It names stereo rotation correctly in 10/10 tier-2 runs, an error the Phase 1 estimator cannot model.
- **It does not transfer.** Frozen, with "normal" taken from MH01+MH03, it flags 15/15 silent clean runs of MH04, MH05, V101, V103, V201 and 18/18 calibrated TUM-VI runs. The playbook's held-out success criterion is not met.
- The cause is that most signals' clean values depend on the route and the rig. Two signals transfer cleanly, with no clean held-out run beyond |z| = 3 on EuRoC or TUM-VI: the gyro-to-camera lag (`td_hat_ms`, time offset) and the share of stereo observations (`st_frac`, stereo rotation).

## Setup

| Item | Value |
|---|---|
| Positives | Phase 1 sweep exports `x{MH01,MH03}_L{1,2,3}_{toff,rbc,tbc,isf,isfs,imis,rst}_s00-s09` (Tanner's runs) |
| Development negatives | 40 clean runs per sequence: `r00-r09` (Tanner) + `r10-r39` (new, `monitor_clean_runs.sh`, same image and `EuRoC.yaml`, all export checks PASS) |
| Split | index ending in 0-4 = tune, 5-9 = report, for seeds and clean runs alike |
| Held out | clean runs of MH04, MH05, V101, V103, V201, V203 (3 each); TUM-VI rooms 1-6 cal / nos / raw (3 each) |
| Not used | 4Seasons (maps about 25x larger), corrected runs `xc*`/`xd*`/`xe*` |
| Failed runs | more than one map or `valid=false`: counted as detected, listed apart (`record.json` already catches them) |
| Left out | 5 valid runs with no Phase 1 estimate (`xMH01_L2_isfs_s05-07`, `xMH01_L3_rst_s08-09`) from the estimate-only baseline; the hybrid covers them through features |

## Signals (step 3, `monitor_features.py`)

51 numbers per run, computed at the exported states after dropping IMU intervals above 100x the median whitened cost (the Phase 1 gate):

| Group | Signals | What responds |
|---|---|---|
| td | `td_hat_ms`: shift of the gyro window (+-50 ms) that best explains the keyframe rotations | time offset |
| rbc, sg, mg | 3x3 fit `eR ~ A theta + c T` of the rotation residual on the gyro rotation: antisymmetric part, diagonal, symmetric off-diagonal; gyro-bias range | camera-IMU rotation, gyro scale, gyro misalignment |
| sa, ma, tbc | joint fit `eV ~ B dV + c T + (Rij [wj]x - [wi]x) dt`: diagonal, off-diagonal, lever arm; accel-bias range | accel scale and misalignment, camera-IMU translation |
| rst | stereo share, right-column residual (median, vs disparity, vs column), vertical residual vs row | stereo rotation |
| health | reprojection median, IMU whitened cost median | anything |

Detector inputs also include the Phase 1 blind estimates (`td`, `rbc`, `tbc`, `sg`, `sa`) where they exist. Each group's signals were fixed from the playbook's physics before results were seen. Each signal is a z-score against the clean tuning runs of the same sequence (leave-one-out for those runs). A group scores -log10 of the tail probability of its largest |z| over k signals, and a run scores its largest group. One threshold per sequence puts at most 5 % of the clean tuning runs above it.

Note on the threshold rule: the first baseline used a per-group threshold at the largest clean score. With 5 groups that gives about 20 % false alarms by construction, since a new clean run beats the largest of n in some group with probability about 5/(n+1). The 0/5 seen with 5 clean runs was a small-sample artifact, so the rule was replaced after the report runs had been seen (see Caveats).

## Development results (steps 4-5)

Single signals, tier 2, worst of MH01/MH03 AUC (`roc_single.md`): `td_hat_ms` 1.00 for time offset (0.36-0.80 on the other errors); `st_frac` 1.00 for stereo rotation (0.32-0.58 on the others); `rot_A_sg_y/z` 1.00 for gyro scale; `rot_A_mg_02` 1.00 for misalignment. Best for camera-IMU rotation 0.93 (`bias_ptp_gz`), for translation 0.70.

Detector, report split, tier 2 (`monitor_report_{estimates,features,hybrid}.md`):

| | Estimates only (baseline) | Features only | Hybrid |
|---|---|---|---|
| Detected | 67/67 | 61/70 | **69/70** |
| False alarms MH01 / MH03 | 2/20, 4/20 | 0/20, 2/20 | **0/20, 3/20** |
| Top suspect correct | 47/67 | 44/61 | **55/69** |

Hybrid top suspect at tier 2, by injected error: time offset 10/10, gyro/IMU scale 20/20, stereo rotation 10/10, translation 8/9, camera-IMU rotation 7/10 (3 named gyro scale), misalignment 0/10 (named gyro scale 7, camera-IMU rotation 3; a confusion the playbook anticipates, since camera-IMU rotation and the antisymmetric gyro misalignment are nearly the same direction in the data). Tier 1 detected: time offset, isf, isfs, stereo rotation 10/10 each; camera-IMU rotation 8/10; misalignment 3/10; translation 1/10.

Against the playbook targets on the development sequences: detection at tier 2 met (99 %); attribution about 80 %, met at the proposed 80 %; false alarms 3/40 pooled (7.5 %), MH03 alone 15 %, above the 5 % target.

## Held-out results (step 6, `monitor_heldout_hybrid.md`)

Everything frozen. Transfer protocol: reference and threshold (3.07) from the 40 pooled MH01+MH03 clean tuning runs.

| Clean runs | Flagged |
|---|---|
| MH01 / MH03 report split (development, pooled reference) | 1/20, 1/20 |
| MH04, MH05, V101, V103, V201 | 15/15 (top groups: sa 7, sg 4, rst 3, mg 1) |
| V203 | 3/3, all three clean runs fragmented into several maps (an ORB-SLAM3 failure on clean data) |
| TUM-VI cal | 18/18 (all rst) |

Under the pooled reference the development tier-2 runs are still detected 68/70, so the loss is in transfer, not in pooling.

TUM-VI with its own reference (cal runs of the other rooms, threshold from them, no error labels): cal 6/18 flagged. Real factory miscalibration is mostly not silent: nos 18/18 and raw 14/18 runs fail outright, consistent with Phase 0.2 (0/60 good). The 4 silent raw runs are flagged with an IMU intrinsic group on top (4/4), too few to read much into.

Per-signal transfer (share of clean runs with |z| > 3 against the pooled reference; held-out EuRoC n = 15, TUM-VI n = 18):

| Transfers (held-out EuRoC and TUM-VI about 0 %) | Does not transfer |
|---|---|
| `td_hat_ms` 0 % / 0 % | blind `sg_z` 60 %, blind `sa_z` 40 %, `acc_B_sa_y` 53 % |
| `st_frac` 0 % / 0 % | accel-bias ranges 20-47 % (TUM-VI 83-100 %) |
| lever-arm fits `acc_tbc_*` 0 % / 0 % | `reproj_px_med` 47 % (TUM-VI 100 %) |
| gyro-bias ranges, `rot_A_mg_02`, `rot_A_sg_x`, `rot_A_rbc_y` 0 % / 0 % | stereo residual median and disparity slope (TUM-VI 72-100 %) |

The signals that transfer are alignments and ratios (a lag in milliseconds, a share of observations, fitted slopes); the ones that do not are mostly raw magnitudes that scale with how hard the route excites the sensors, and the accelerometer terms that ORB-SLAM3 absorbs into its bias.

## Caveats

- Report-split numbers are development results. Signal groups were fixed in advance, but two design choices were made after report results had been seen: combining features with estimates (step 4 showed estimates were better for camera-IMU rotation and translation) and the single-threshold rule. Leakage is mild but not zero; the held-out sets were not used for any choice.
- The per-signal transfer table must not be used to select signals and then re-test on the same held-out runs. A redesign needs a fresh held-out set.
- n is small: 5 positives per sequence, error type and tier; 15 held-out EuRoC clean runs; 4 silent TUM-VI positives.
- Held-out normalization: the playbook normalizes per sequence. The held-out sequences have only 3 clean runs each, so the transfer protocol uses the pooled development reference instead. Normalizing each held-out sequence by its own 3 clean runs is the other reading; it is statistically weak and assumes clean runs of the same route exist at deployment.

## Infrastructure notes (Lambda, 2026-11-30)

- Lambda rebooted on 2026-11-21 03:04. System `python3` is now 3.14 and 3.12 is gone, so `/data/tkocher/venv-p1` no longer starts. A replacement environment at `~ricacalu/venvs/p2` (numpy 2.5.5, scipy 1.18.1, jax 0.12.1) reproduces a Phase 1 blind estimate to 1e-8.
- The reboot stopped `p1clean.sh` partway through MH01 (left `xMH01_L0_clean_r10-r36` in `oasis_results`, r14-r36 empty). `p1tv.sh` (Phase 1.6) and `p1r3.sh` (Phase 1.7) were waiting on it and never ran.
- Phase 2 outputs live in `~ricacalu/phase2/` (`runs/`, `features/`, `monitor/<run>.json`); `/` is at 100 %, so they should move to a folder on `/data`.

## Reproduce

```bash
export PYTHONPATH=~/DSG-JIT/dsg-jit OMP_NUM_THREADS=1
cd ~/DSG-JIT/dsg-jit/experiments/oasis
VENV=~/venvs/p2 ./monitor_clean_runs.sh 10 39                                   # step 2 (~80 min)
xargs -P 8 -n 10 ~/venvs/p2/bin/python monitor_features.py < ~/phase2/feature_runs.txt   # step 3
~/venvs/p2/bin/python monitor_features.py --table
~/venvs/p2/bin/python monitor_roc.py                                            # step 4
for v in estimates features hybrid; do ~/venvs/p2/bin/python monitor_detect.py --variant $v; done   # step 5
~/venvs/p2/bin/python monitor_heldout.py                                        # step 6
python3 monitor_baseline.py --results ~/phase2/runs --results /data/tkocher/oasis_results
```

`feature_runs.txt` lists the run folders, your own clean runs first (the first occurrence of a name wins).

## Open questions

1. Held-out normalization: pooled development reference (used here) or each held-out sequence's own clean runs?
2. Continue Phase 2 with a motion-normalized redesign (alignments, ratios, residuals scaled by excitation), evaluated on a fresh held-out set (new EuRoC sequences or another dataset)? That is a new round of steps 3-6, about 1-2 weeks.
3. Accept reporting camera-IMU rotation, gyro scale and gyro misalignment as one "gyro / extrinsic rotation" suspect, as the playbook suggests for confused pairs?
4. Phase 2 storage on `/data` (e.g. `/data/tkocher/phase2` with an ACL for ricacalu), and whether Tanner's partial `xMH01_L0_clean_r10-r36` folders can go.
