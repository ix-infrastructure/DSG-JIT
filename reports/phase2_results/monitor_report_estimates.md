# Phase 2 detector (estimates)

Report split (index 5-9) only. One threshold per sequence at <= 5% of clean tuning runs. Detected counts failed runs (more than one map, or crashed); 'top correct' = flagged silent runs whose highest specific group is the injected one (toff->td, rbc->rbc, tbc->tbc, isf/isfs->sg|sa, imis->mg|ma, rst->rst).

| seq | threshold | clean report runs | false alarms |
|---|---|---|---|
| MH01 | 2.94 | 20 | 2/20 |
| MH03 | 2.10 | 20 | 4/20 |

| seq | error | tier | n | failed | detected | AUC | top correct | top groups |
|---|---|---|---|---|---|---|---|---|
| MH01 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 4/5 | td 4, rbc 1 |
| MH01 | rbc | 1 | 5 | 0 | 5/5 | 0.98 | 5/5 | rbc 5 |
| MH01 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH01 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH01 | tbc | 1 | 5 | 0 | 0/5 | 0.76 | 0/0 | -- |
| MH01 | tbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH01 | tbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH01 | isf | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isfs | 2 | 2 | 0 | 2/2 | 1.00 | 2/2 | sg 2 |
| MH01 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | imis | 1 | 5 | 0 | 0/5 | 0.74 | 0/0 | -- |
| MH01 | imis | 2 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 3, rbc 2 |
| MH01 | imis | 3 | 5 | 0 | 5/5 | 1.00 | 0/5 | rbc 3, sg 2 |
| MH01 | rst | 1 | 5 | 0 | 4/5 | 0.91 | 0/4 | sg 4 |
| MH01 | rst | 2 | 5 | 0 | 5/5 | 0.99 | 0/5 | sa 4, rbc 1 |
| MH01 | rst | 3 | 3 | 2 | 3/3 | 1.00 | 0/1 | sa 1 |
| MH03 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | rbc | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | rbc 5 |
| MH03 | tbc | 1 | 5 | 0 | 0/5 | 0.26 | 0/0 | -- |
| MH03 | tbc | 2 | 5 | 0 | 5/5 | 0.99 | 5/5 | tbc 5 |
| MH03 | tbc | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | tbc 5 |
| MH03 | isf | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | imis | 1 | 5 | 0 | 2/5 | 0.77 | 0/2 | sg 1, rbc 1 |
| MH03 | imis | 2 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 4, rbc 1 |
| MH03 | imis | 3 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 4, rbc 1 |
| MH03 | rst | 1 | 5 | 0 | 3/5 | 0.81 | 0/3 | sg 3 |
| MH03 | rst | 2 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 3, rbc 1, tbc 1 |
| MH03 | rst | 3 | 5 | 3 | 5/5 | 1.00 | 0/2 | tbc 1, rbc 1 |

## Tier 2 attribution (flagged silent runs, both sequences): injected error (rows) vs top group

| injected | td | rbc | tbc | sg | sa | mg | ma | rst | correct |
|---|---|---|---|---|---|---|---|---|---|
| toff | 10 |  |  |  |  |  |  |  | 10/10 |
| rbc |  | 10 |  |  |  |  |  |  | 10/10 |
| tbc |  |  | 10 |  |  |  |  |  | 10/10 |
| isf |  |  |  | 10 |  |  |  |  | 10/10 |
| isfs |  |  |  | 7 |  |  |  |  | 7/7 |
| imis |  | 3 |  | 7 |  |  |  |  | 0/10 |
| rst |  | 2 | 1 | 3 | 4 |  |  |  | 0/10 |

Left out (valid run, no features: 5): xMH01_L2_isfs_s05, xMH01_L2_isfs_s06, xMH01_L2_isfs_s07, xMH01_L3_rst_s08, xMH01_L3_rst_s09
