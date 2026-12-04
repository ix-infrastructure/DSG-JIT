# Phase 2 redesign: development results

| clean set | flagged | failed (counted as flagged) | top groups of flagged |
|---|---|---|---|
| dev report MH01/MH03 | 3/40 | 0 | sa 2, td 1 |
| dev tune MH01/MH03 (in-sample) | 2/40 | 0 | tbc 1, td 1 |
| seen held-out MH04 | 0/3 | 0 | -- |
| seen held-out MH05 | 1/3 | 0 | tbc 1 |
| seen held-out V101 | 0/3 | 0 | -- |
| seen held-out V103 | 1/3 | 0 | td 1 |
| seen held-out V201 | 0/3 | 0 | -- |
| seen held-out V203 | 3/3 | 3 | -- |
| seen held-out EuRoC all | 5/18 | 3 | tbc 1, td 1 |
| TUM-VI cal (other rig, EuRoC model) | 16/18 | 0 | rot 7, rst 3, sa 3, tbc 3 |

## Positives: dev report MH01/MH03

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 1 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 1 | rbc | 10 | 0 | 1/10 | 1/1 | rot 1 |
| 1 | isf | 10 | 0 | 9/10 | 8/9 | rot 8, td 1 |
| 1 | imis | 10 | 0 | 1/10 | 0/1 | tbc 1 |
| 1 | tbc | 10 | 0 | 0/10 | 0/0 |  |
| 1 | isfs | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 1 | rst | 10 | 0 | 8/10 | 0/8 | sa 6, tbc 1, rot 1 |
| 2 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 2 | rbc | 10 | 0 | 8/10 | 8/8 | rot 8 |
| 2 | isf | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 2 | imis | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 2 | tbc | 10 | 0 | 2/10 | 2/2 | tbc 2 |
| 2 | isfs | 10 | 0 | 10/10 | 8/10 | rot 7, td 2, sa 1 |
| 2 | rst | 10 | 0 | 10/10 | 9/10 | rst 9, sa 1 |
| 3 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 3 | rbc | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | isf | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | imis | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | tbc | 10 | 0 | 10/10 | 10/10 | tbc 10 |
| 3 | isfs | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | rst | 10 | 5 | 10/10 | 5/5 | rst 5 |
| 1 | **all** | 70 | | **39/70 (56 %)** | **29/39 (74 %)** | |
| 2 | **all** | 70 | | **60/70 (86 %)** | **57/60 (95 %)** | |
| 3 | **all** | 70 | | **70/70 (100 %)** | **65/65 (100 %)** | |

## Positives: dev tune MH01/MH03 (in-sample)

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 1 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 1 | rbc | 10 | 0 | 1/10 | 1/1 | rot 1 |
| 1 | isf | 10 | 0 | 4/10 | 4/4 | rot 4 |
| 1 | imis | 10 | 0 | 0/10 | 0/0 |  |
| 1 | tbc | 10 | 0 | 1/10 | 1/1 | tbc 1 |
| 1 | isfs | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 1 | rst | 10 | 0 | 5/10 | 0/5 | sa 3, td 1, tbc 1 |
| 2 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 2 | rbc | 10 | 0 | 9/10 | 8/9 | rot 8, sa 1 |
| 2 | isf | 10 | 0 | 10/10 | 9/10 | rot 9, tbc 1 |
| 2 | imis | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 2 | tbc | 10 | 0 | 1/10 | 0/1 | td 1 |
| 2 | isfs | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 2 | rst | 10 | 0 | 10/10 | 9/10 | rst 9, sa 1 |
| 3 | toff | 10 | 0 | 10/10 | 10/10 | td 10 |
| 3 | rbc | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | isf | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | imis | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | tbc | 10 | 0 | 10/10 | 10/10 | tbc 10 |
| 3 | isfs | 10 | 0 | 10/10 | 10/10 | rot 10 |
| 3 | rst | 10 | 6 | 10/10 | 4/4 | rst 4 |
| 1 | **all** | 70 | | **31/70 (44 %)** | **26/31 (84 %)** | |
| 2 | **all** | 70 | | **60/70 (86 %)** | **56/60 (93 %)** | |
| 3 | **all** | 70 | | **70/70 (100 %)** | **64/64 (100 %)** | |

## Model

threshold 1.69 (-log10 p), 40 clean tuning runs, fa 0.05

| sub-group | k |
|---|---|
| td | 2.90 |
| rbc | 6.36 |
| tbc | 6.11 |
| sg | 4.88 |
| sa | 5.06 |
| mg | 5.34 |
| f_sg | 3.20 |
| f_rbc | 1.88 |
| f_mg | 1.85 |
| f_sa | 1.35 |
| f_tbc | 1.05 |
| td_hat_ms reference | mean -0.0007228, sd 0.128 |
| st_frac reference | mean 0.7533, sd 0.0267 |

TUM-VI factory miscalibration (nos/raw): flagged 36/36, failed 32; suspects of silent flagged: {'td': 0, 'rot': 1, 'tbc': 1, 'sa': 0, 'rst': 2}
