# Seeds and confidence intervals - task `dense` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 70.4 | 68.5 ± 8.7 | 55.6 - 79.6 |
| false_alarms | 7.4 | 1.5 ± 3.3 | 0.0 - 7.4 |
| alarm_fast | 25.0 | 24.0 ± 6.5 | 20.0 - 35.0 |
| acc10 | 54.6 | 53.9 ± 1.2 | 52.8 - 55.6 |
| acc20 | 80.6 | 81.9 ± 2.2 | 78.7 - 84.3 |
| acc45 | 85.2 | 82.8 ± 2.5 | 78.7 - 85.2 |

95% CI, seed 42: stopped 63.0-77.8%, false alarms 1.9-14.8%
95% CI, mean over seeds: stopped 63.0-73.7%, false alarms 0.4-3.0%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 98.9 ± 1.7 | 96.3 - 100.0 |
| false_alarms | 0.0 | 1.5 ± 3.3 | 0.0 - 7.4 |
| alarm_fast | 9.0 | 7.2 ± 1.3 | 6.0 - 9.0 |
| acc10 | 73.1 | 75.7 ± 1.8 | 73.1 - 77.8 |
| acc20 | 90.7 | 91.5 ± 2.2 | 89.8 - 95.4 |
| acc45 | 99.1 | 98.0 ± 1.2 | 96.3 - 99.1 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 97.8-100.0%, false alarms 0.0-3.3%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 99.3 ± 1.7 | 96.3 - 100.0 |
| false_alarms | 0.0 | 1.1 ± 2.5 | 0.0 - 5.6 |
| alarm_fast | 7.0 | 7.3 ± 1.1 | 6.0 - 9.0 |
| acc10 | 74.1 | 76.1 ± 3.8 | 73.1 - 82.4 |
| acc20 | 91.7 | 92.0 ± 1.4 | 90.7 - 94.4 |
| acc45 | 99.1 | 99.6 ± 0.5 | 99.1 - 100.0 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 98.1-100.0%, false alarms 0.0-3.0%

