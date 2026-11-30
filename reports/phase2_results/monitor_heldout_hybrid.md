# Phase 2 held-out check (hybrid, frozen)

Transfer reference: 40 pooled clean tuning runs of MH01+MH03; threshold 3.07 (at most 5% of them above). Detected = flagged; failed runs count as detected and are also listed on their own.

## EuRoC clean runs (false alarms)

| set | runs | failed | flagged | top groups of flags |
|---|---|---|---|---|
| MH01 clean, report split (development) | 20 | 0 | 1/20 | sa 1 |
| MH03 clean, report split (development) | 20 | 0 | 1/20 | ma 1 |
| MH04 clean (held out) | 3 | 0 | 3/3 | sa 3 |
| MH05 clean (held out) | 3 | 0 | 3/3 | sa 1, sg 1, mg 1 |
| V101 clean (held out) | 3 | 0 | 3/3 | sg 3 |
| V103 clean (held out) | 3 | 0 | 3/3 | sa 3 |
| V201 clean (held out) | 3 | 0 | 3/3 | rst 3 |
| V203 clean (held out) | 3 | 3 | 3/3 | -- |
| **all held-out EuRoC clean** | 18 | 3 | 18/18 | sa 7, sg 4, rst 3, mg 1 |

Development tier 2 under the pooled reference (for comparison with the per-sequence report):

| set | runs | failed | flagged | top groups of flags |
|---|---|---|---|---|
| MH01+MH03 toff tier 2 | 10 | 0 | 10/10 | td 10 |
| MH01+MH03 rbc tier 2 | 10 | 0 | 10/10 | rbc 10 |
| MH01+MH03 tbc tier 2 | 10 | 0 | 8/10 | tbc 7, sa 1 |
| MH01+MH03 isf tier 2 | 10 | 0 | 10/10 | sg 10 |
| MH01+MH03 isfs tier 2 | 10 | 0 | 10/10 | sg 7, sa 2, rst 1 |
| MH01+MH03 imis tier 2 | 10 | 0 | 10/10 | sg 5, rbc 3, mg 1, tbc 1 |
| MH01+MH03 rst tier 2 | 10 | 0 | 10/10 | rst 10 |

## TUM-VI (other rig), transfer reference

| set | runs | failed | flagged | top is IMU intrinsic | top groups of flags |
|---|---|---|---|---|---|
| cal (negatives) | 18 | 0 | 18/18 | 0/18 | rst 18 |
| nos: scale + misalignment | 18 | 18 | 18/18 | 0/0 | -- |
| raw: + turn-on bias | 18 | 14 | 18/18 | 0/4 | rst 4 |

## TUM-VI, platform reference (cal runs of the other rooms; threshold from them)

| set | runs | failed | flagged | top is IMU intrinsic | top groups of flags |
|---|---|---|---|---|---|
| cal (negatives) | 18 | 0 | 6/18 | 5/6 | sg 3, ma 2, rbc 1 |
| nos: scale + misalignment | 18 | 18 | 18/18 | 0/0 | -- |
| raw: + turn-on bias | 18 | 14 | 18/18 | 4/4 | sg 2, sa 1, ma 1 |

Platform thresholds per held-out room: 7.50, 8.26, 6.74, 6.65, 10.40, 9.54.

## Per-signal transfer (clean runs only)

Share of clean runs whose |z| against the pooled MH01+MH03 tuning reference exceeds 3 (a signal that transfers stays near 0 %). Diagnostic only: choosing signals from this table would contaminate the held-out sets.

| group | signal | dev report (n=40) | held-out EuRoC (n=15) | TUM-VI cal (n=18) | held-out median abs z |
|---|---|---|---|---|---|
| td | td_hat_ms | 0% | 0% | 0% | 0.6 |
| td | blind estimate td | 2% | 7% | 0% | 1.1 |
| rbc | rot_A_rbc_x | 0% | 33% | 6% | 2.2 |
| rbc | rot_A_rbc_y | 0% | 0% | 0% | 1.1 |
| rbc | rot_A_rbc_z | 0% | 20% | 6% | 0.9 |
| rbc | blind estimate rbc_x | 0% | 7% | 0% | 1.0 |
| rbc | blind estimate rbc_y | 0% | 27% | 0% | 2.2 |
| rbc | blind estimate rbc_z | 0% | 7% | 9% | 1.2 |
| tbc | acc_tbc_x | 0% | 0% | 0% | 0.5 |
| tbc | acc_tbc_y | 0% | 0% | 0% | 0.6 |
| tbc | acc_tbc_z | 0% | 0% | 0% | 0.8 |
| tbc | blind estimate tbc_x | 0% | 0% | 27% | 0.7 |
| tbc | blind estimate tbc_y | 0% | 13% | 0% | 0.6 |
| tbc | blind estimate tbc_z | 0% | 0% | 0% | 0.6 |
| sg | rot_A_sg_x | 0% | 0% | 0% | 1.1 |
| sg | rot_A_sg_y | 0% | 7% | 0% | 0.9 |
| sg | rot_A_sg_z | 0% | 20% | 0% | 1.1 |
| sg | bias_ptp_gx | 0% | 0% | 0% | 0.5 |
| sg | bias_ptp_gy | 0% | 0% | 0% | 0.6 |
| sg | bias_ptp_gz | 0% | 0% | 0% | 0.9 |
| sg | blind estimate sg_x | 0% | 7% | 36% | 1.6 |
| sg | blind estimate sg_y | 0% | 20% | 0% | 1.2 |
| sg | blind estimate sg_z | 0% | 60% | 0% | 3.6 |
| sa | acc_B_sa_x | 2% | 7% | 0% | 0.7 |
| sa | acc_B_sa_y | 0% | 53% | 0% | 3.6 |
| sa | acc_B_sa_z | 0% | 0% | 0% | 0.8 |
| sa | bias_ptp_ax | 0% | 20% | 94% | 1.4 |
| sa | bias_ptp_ay | 2% | 47% | 83% | 2.8 |
| sa | bias_ptp_az | 0% | 27% | 100% | 1.6 |
| sa | blind estimate sa_x | 0% | 7% | 0% | 1.9 |
| sa | blind estimate sa_y | 0% | 27% | 0% | 2.3 |
| sa | blind estimate sa_z | 0% | 40% | 0% | 2.7 |
| mg | rot_A_mg_01 | 0% | 40% | 11% | 2.0 |
| mg | rot_A_mg_02 | 0% | 0% | 0% | 0.8 |
| mg | rot_A_mg_12 | 0% | 27% | 0% | 1.9 |
| ma | acc_B_ma_01 | 0% | 7% | 0% | 1.5 |
| ma | acc_B_ma_02 | 0% | 0% | 0% | 0.9 |
| ma | acc_B_ma_10 | 0% | 13% | 0% | 1.2 |
| ma | acc_B_ma_12 | 2% | 20% | 28% | 0.8 |
| ma | acc_B_ma_20 | 0% | 7% | 0% | 0.6 |
| ma | acc_B_ma_21 | 0% | 7% | 0% | 1.1 |
| rst | st_frac | 0% | 0% | 0% | 1.0 |
| rst | st_rr_med | 0% | 27% | 72% | 1.2 |
| rst | st_rr_vs_disp | 0% | 13% | 100% | 1.7 |
| rst | st_rr_vs_col | 0% | 20% | 0% | 0.7 |
| health | reproj_px_med | 0% | 47% | 100% | 3.0 |
| health | imu_cost_med | 0% | 0% | 39% | 0.9 |
