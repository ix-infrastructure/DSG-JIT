# Phase 2 detector (features)

Report split (index 5-9) only. One threshold per sequence at <= 5% of clean tuning runs. Detected counts failed runs (more than one map, or crashed); 'top correct' = flagged silent runs whose highest specific group is the injected one (toff->td, rbc->rbc, tbc->tbc, isf/isfs->sg|sa, imis->mg|ma, rst->rst).

| seq | threshold | clean report runs | false alarms |
|---|---|---|---|
| MH01 | 5.20 | 20 | 0/20 |
| MH03 | 2.79 | 20 | 2/20 |

| seq | error | tier | n | failed | detected | AUC | top correct | top groups |
|---|---|---|---|---|---|---|---|---|
| MH01 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH01 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 4/5 | td 4, sg 1 |
| MH01 | rbc | 1 | 5 | 0 | 0/5 | 0.75 | 0/0 | -- |
| MH01 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 4/5 | rbc 4, sa 1 |
| MH01 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 2/5 | sa 3, rbc 2 |
| MH01 | tbc | 1 | 5 | 0 | 1/5 | 0.63 | 0/1 | sa 1 |
| MH01 | tbc | 2 | 5 | 0 | 1/5 | 0.85 | 0/1 | sa 1 |
| MH01 | tbc | 3 | 5 | 0 | 4/5 | 0.95 | 0/4 | sa 4 |
| MH01 | isf | 1 | 5 | 0 | 1/5 | 0.93 | 1/1 | sa 1 |
| MH01 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 3, sa 2 |
| MH01 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 4, sa 1 |
| MH01 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 4, sa 1 |
| MH01 | isfs | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH01 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 3, sa 2 |
| MH01 | imis | 1 | 5 | 0 | 0/5 | 0.49 | 0/0 | -- |
| MH01 | imis | 2 | 5 | 0 | 5/5 | 1.00 | 2/5 | mg 2, sg 2, rbc 1 |
| MH01 | imis | 3 | 5 | 0 | 5/5 | 1.00 | 1/5 | sg 3, mg 1, rbc 1 |
| MH01 | rst | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | rst 5 |
| MH01 | rst | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rst 5 |
| MH01 | rst | 3 | 5 | 2 | 5/5 | 1.00 | 3/3 | rst 3 |
| MH03 | toff | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | td 5 |
| MH03 | toff | 2 | 5 | 0 | 5/5 | 1.00 | 2/5 | sg 3, td 2 |
| MH03 | toff | 3 | 5 | 0 | 5/5 | 1.00 | 1/5 | sg 3, mg 1, td 1 |
| MH03 | rbc | 1 | 5 | 0 | 4/5 | 0.95 | 0/4 | sg 4 |
| MH03 | rbc | 2 | 5 | 0 | 5/5 | 1.00 | 1/5 | sg 4, rbc 1 |
| MH03 | rbc | 3 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 5 |
| MH03 | tbc | 1 | 5 | 0 | 0/5 | 0.57 | 0/0 | -- |
| MH03 | tbc | 2 | 5 | 0 | 0/5 | 0.65 | 0/0 | -- |
| MH03 | tbc | 3 | 5 | 0 | 2/5 | 0.84 | 0/2 | mg 1, rst 1 |
| MH03 | isf | 1 | 5 | 0 | 5/5 | 0.99 | 4/5 | sg 4, mg 1 |
| MH03 | isf | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isf | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | isfs | 3 | 5 | 0 | 5/5 | 1.00 | 5/5 | sg 5 |
| MH03 | imis | 1 | 5 | 0 | 1/5 | 0.37 | 0/1 | sg 1 |
| MH03 | imis | 2 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 5 |
| MH03 | imis | 3 | 5 | 0 | 5/5 | 1.00 | 0/5 | sg 5 |
| MH03 | rst | 1 | 5 | 0 | 5/5 | 1.00 | 5/5 | rst 5 |
| MH03 | rst | 2 | 5 | 0 | 5/5 | 1.00 | 5/5 | rst 5 |
| MH03 | rst | 3 | 5 | 3 | 5/5 | 1.00 | 2/2 | rst 2 |

## Tier 2 attribution (flagged silent runs, both sequences): injected error (rows) vs top group

| injected | td | rbc | tbc | sg | sa | mg | ma | rst | correct |
|---|---|---|---|---|---|---|---|---|---|
| toff | 7 |  |  | 3 |  |  |  |  | 7/10 |
| rbc |  | 5 |  | 4 | 1 |  |  |  | 5/10 |
| tbc |  |  |  |  | 1 |  |  |  | 0/1 |
| isf |  |  |  | 8 | 2 |  |  |  | 10/10 |
| isfs |  |  |  | 10 |  |  |  |  | 10/10 |
| imis |  | 1 |  | 7 |  | 2 |  |  | 2/10 |
| rst |  |  |  |  |  |  |  | 10 | 10/10 |
