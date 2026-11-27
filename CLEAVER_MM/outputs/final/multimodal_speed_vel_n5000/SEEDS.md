# Seeds and confidence intervals - task `speed` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 79.6 | 89.3 ± 7.7 | 79.6 - 100.0 |
| false_alarms | 0.0 | 1.9 ± 2.6 | 0.0 - 5.6 |
| alarm_fast | 35.0 | 25.0 ± 6.1 | 20.0 - 35.0 |
| acc10 | 49.1 | 49.6 ± 3.2 | 45.4 - 53.7 |
| acc20 | 91.7 | 92.4 ± 1.8 | 89.8 - 94.4 |
| acc45 | 94.4 | 96.9 ± 1.8 | 94.4 - 99.1 |
| speed_mae20 | 0.4 | 0.4 ± 0.0 | 0.3 - 0.4 |

95% CI, seed 42: stopped 70.4-88.9%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 84.4-93.7%, false alarms 0.0-4.4%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| false_alarms | 0.0 | 0.0 ± 0.0 | 0.0 - 0.0 |
| alarm_fast | 10.0 | 8.6 ± 0.9 | 8.0 - 10.0 |
| acc10 | 98.1 | 97.8 ± 0.5 | 97.2 - 98.1 |
| acc20 | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| acc45 | 97.2 | 99.1 ± 1.3 | 97.2 - 100.0 |
| speed_mae20 | 0.3 | 0.3 ± 0.0 | 0.3 - 0.3 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 100.0-100.0%, false alarms 0.0-0.0%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| false_alarms | 0.0 | 1.9 ± 4.1 | 0.0 - 9.3 |
| alarm_fast | 9.0 | 9.5 ± 1.1 | 8.0 - 11.0 |
| acc10 | 97.2 | 97.2 ± 0.7 | 96.3 - 98.1 |
| acc20 | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| acc45 | 99.1 | 99.8 ± 0.4 | 99.1 - 100.0 |
| speed_mae20 | 0.3 | 0.3 ± 0.0 | 0.2 - 0.3 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 100.0-100.0%, false alarms 0.7-3.3%

