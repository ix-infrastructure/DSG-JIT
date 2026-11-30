# Phase 2 baseline monitor (Phase 1 blind estimates)

Report split only (seed or clean index ending in 5-9). Score = -log10 of the smallest per-group tail probability; one threshold per sequence, set so that at most 5 % of the clean tuning runs (index ending in 0-4) exceed it. Detected counts failed runs (more than one map or no estimate) as detected; they are also shown on their own.

| seq | clean tune runs | threshold (-log10 p) | clean report runs | false alarms |
|---|---|---|---|---|
| MH01 | 20 | 2.94 | 20 | 2/20 |
| MH03 | 20 | 2.10 | 20 | 4/20 |

| seq | error | tier | n | failed | detected | AUC vs clean | suspect correct | top suspects |
|---|---|---|---|---|---|---|---|---|
| MH01 | imis | 1 | 5 | 0 | 0/5 | 0.74 | -- | -- |
| MH01 | imis | 2 | 5 | 0 | 5/5 | 1.00 | -- | sg 3, rbc 2 |
| MH01 | imis | 3 | 5 | 0 | 5/5 | 1.00 | -- | rbc 3, sg 2 |
| MH01 | isf | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isfs | 2 | 2 | 0 | 2/2 | 1.00 | 2/2 | sg 2 |
| MH01 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | rbc | 1 | 5 | 0 | 5/5 | 0.98 | 5/5 | rbc 5 |
| MH01 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH01 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH01 | rst | 1 | 5 | 0 | 4/5 | 0.91 | -- | sg 4 |
| MH01 | rst | 2 | 5 | 0 | 5/5 | 0.99 | -- | sa 4, rbc 1 |
| MH01 | rst | 3 | 3 | 2 | 3/3 | 1.00 | -- | sa 1 |
| MH01 | tbc | 1 | 5 | 0 | 0/5 | 0.76 | -- | -- |
| MH01 | tbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH01 | tbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH01 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 4/5 | td 4, rbc 1 |
| MH03 | imis | 1 | 5 | 0 | 2/5 | 0.77 | -- | sg 1, rbc 1 |
| MH03 | imis | 2 | 5 | 0 | 5/5 | 1.00 | -- | sg 4, rbc 1 |
| MH03 | imis | 3 | 5 | 0 | 5/5 | 1.00 | -- | sg 4, rbc 1 |
| MH03 | isf | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | rbc | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | rst | 1 | 5 | 0 | 3/5 | 0.81 | -- | sg 3 |
| MH03 | rst | 2 | 5 | 0 | 5/5 | 1.00 | -- | sg 3, rbc 1, tbc 1 |
| MH03 | rst | 3 | 5 | 3 | 5/5 | 1.00 | -- | tbc 1, rbc 1 |
| MH03 | tbc | 1 | 5 | 0 | 0/5 | 0.26 | -- | -- |
| MH03 | tbc | 2 | 5 | 0 | 5/5 | 0.99 | 5/5 | tbc 5 |
| MH03 | tbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH03 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |

Suspect correct: share of flagged, non-failed runs whose top group matches the injected error (toff->td, rbc->rbc, tbc->tbc, isf/isfs->sg or sa). imis and rst have no matching blind group.

Left out, single map but no blind estimate (5): xMH01_L2_isfs_s05, xMH01_L2_isfs_s06, xMH01_L2_isfs_s07, xMH01_L3_rst_s08, xMH01_L3_rst_s09
