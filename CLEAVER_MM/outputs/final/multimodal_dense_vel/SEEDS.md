# Seeds and confidence intervals - task `dense` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 59.3 | 74.8 ± 10.7 | 59.3 - 87.0 |
| false_alarms | 0.0 | 1.5 ± 1.5 | 0.0 - 3.7 |
| alarm_fast | 40.0 | 36.0 ± 4.2 | 30.0 - 40.0 |
| acc10 | 44.4 | 45.6 ± 1.5 | 43.5 - 47.2 |
| acc20 | 65.7 | 65.2 ± 2.3 | 62.0 - 68.5 |
| acc45 | 84.3 | 81.5 ± 2.5 | 77.8 - 84.3 |

95% CI, seed 42: stopped 50.0-68.5%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 68.9-80.4%, false alarms 0.4-3.0%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 98.1 | 93.3 ± 4.3 | 87.0 - 98.1 |
| false_alarms | 0.0 | 0.0 ± 0.0 | 0.0 - 0.0 |
| alarm_fast | 7.0 | 9.2 ± 1.8 | 7.0 - 12.0 |
| acc10 | 70.4 | 69.3 ± 1.2 | 67.6 - 70.4 |
| acc20 | 84.3 | 79.8 ± 2.7 | 77.8 - 84.3 |
| acc45 | 96.3 | 94.4 ± 3.2 | 88.9 - 96.3 |

95% CI, seed 42: stopped 94.4-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 90.0-96.7%, false alarms 0.0-0.0%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 98.5 ± 2.4 | 94.4 - 100.0 |
| false_alarms | 0.0 | 0.4 ± 0.8 | 0.0 - 1.9 |
| alarm_fast | 10.0 | 9.6 ± 1.5 | 8.0 - 12.0 |
| acc10 | 69.4 | 68.7 ± 0.8 | 67.6 - 69.4 |
| acc20 | 84.3 | 79.8 ± 2.8 | 76.9 - 84.3 |
| acc45 | 99.1 | 96.3 ± 3.1 | 91.7 - 99.1 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 96.7-100.0%, false alarms 0.0-1.1%

