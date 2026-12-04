# Phase 2 redesign: frozen model applied (/home/ricacalu/DSG-JIT/reports/phase2_results/redesign/model.json)

| clean set | flagged | failed (counted as flagged) | top groups of flagged |
|---|---|---|---|
| MH02 | 2/10 | 0 | td 2 |
| V102 | 3/10 | 0 | td 2, sa 1 |
| V202 | 9/10 | 0 | sa 8, td 1 |
| all | 14/30 | 0 | sa 9, td 5 |

## Positives: MH02

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 2 | toff | 5 | 0 | 5/5 | 5/5 | td 5 |
| 2 | rbc | 5 | 0 | 4/5 | 2/4 | rot 2, td 2 |
| 2 | isf | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | imis | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | tbc | 5 | 0 | 1/5 | 0/1 | td 1 |
| 2 | isfs | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | rst | 5 | 0 | 5/5 | 5/5 | rst 5 |
| 2 | **all** | 35 | | **30/35 (86 %)** | **27/30 (90 %)** | |

## Positives: V102

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 2 | toff | 5 | 0 | 5/5 | 5/5 | td 5 |
| 2 | rbc | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | isf | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | imis | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | tbc | 5 | 0 | 3/5 | 3/3 | tbc 3 |
| 2 | isfs | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | rst | 5 | 0 | 5/5 | 4/5 | rst 4, sa 1 |
| 2 | **all** | 35 | | **33/35 (94 %)** | **32/33 (97 %)** | |

## Positives: V202

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 2 | toff | 5 | 0 | 5/5 | 5/5 | td 5 |
| 2 | rbc | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | isf | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | imis | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | tbc | 5 | 0 | 5/5 | 0/5 | sa 5 |
| 2 | isfs | 5 | 0 | 5/5 | 5/5 | rot 5 |
| 2 | rst | 5 | 0 | 5/5 | 3/5 | rst 3, sa 2 |
| 2 | **all** | 35 | | **35/35 (100 %)** | **28/35 (80 %)** | |

## Positives: all

| tier | error | n | failed | detected | top suspect correct | top suspects (flagged, not failed) |
|---|---|---|---|---|---|---|
| 2 | toff | 15 | 0 | 15/15 | 15/15 | td 15 |
| 2 | rbc | 15 | 0 | 14/15 | 12/14 | rot 12, td 2 |
| 2 | isf | 15 | 0 | 15/15 | 15/15 | rot 15 |
| 2 | imis | 15 | 0 | 15/15 | 15/15 | rot 15 |
| 2 | tbc | 15 | 0 | 9/15 | 3/9 | sa 5, tbc 3, td 1 |
| 2 | isfs | 15 | 0 | 15/15 | 15/15 | rot 15 |
| 2 | rst | 15 | 0 | 15/15 | 12/15 | rst 12, sa 3 |
| 2 | **all** | 105 | | **98/105 (93 %)** | **87/98 (89 %)** | |
