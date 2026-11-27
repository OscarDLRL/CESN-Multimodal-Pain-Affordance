# Seeds and confidence intervals - task `dense` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 63.0 | 60.4 ± 9.5 | 53.7 - 75.9 |
| false_alarms | 1.9 | 2.2 ± 2.4 | 0.0 - 5.6 |
| alarm_fast | 20.0 | 24.0 ± 4.2 | 20.0 - 30.0 |
| acc10 | 44.4 | 50.2 ± 3.5 | 44.4 - 53.7 |
| acc20 | 70.4 | 72.2 ± 1.5 | 70.4 - 74.1 |
| acc45 | 68.5 | 74.3 ± 5.1 | 68.5 - 81.5 |

95% CI, seed 42: stopped 53.7-72.2%, false alarms 0.0-5.6%
95% CI, mean over seeds: stopped 54.1-66.3%, false alarms 0.4-4.4%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 98.1 | 96.3 ± 3.7 | 90.7 - 100.0 |
| false_alarms | 3.7 | 0.7 ± 1.7 | 0.0 - 3.7 |
| alarm_fast | 7.0 | 6.8 ± 0.8 | 6.0 - 8.0 |
| acc10 | 75.9 | 75.2 ± 1.4 | 73.1 - 76.9 |
| acc20 | 94.4 | 92.4 ± 2.0 | 89.8 - 94.4 |
| acc45 | 97.2 | 97.4 ± 1.5 | 96.3 - 100.0 |

95% CI, seed 42: stopped 94.4-100.0%, false alarms 0.0-9.3%
95% CI, mean over seeds: stopped 93.3-98.9%, false alarms 0.0-1.9%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 98.9 ± 1.7 | 96.3 - 100.0 |
| false_alarms | 3.7 | 0.7 ± 1.7 | 0.0 - 3.7 |
| alarm_fast | 10.0 | 7.9 ± 1.5 | 6.5 - 10.0 |
| acc10 | 75.9 | 73.5 ± 2.5 | 69.4 - 75.9 |
| acc20 | 94.4 | 92.0 ± 2.4 | 88.9 - 94.4 |
| acc45 | 99.1 | 99.1 ± 0.7 | 98.1 - 100.0 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-9.3%
95% CI, mean over seeds: stopped 97.0-100.0%, false alarms 0.0-1.9%

