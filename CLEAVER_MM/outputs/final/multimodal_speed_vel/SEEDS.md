# Seeds and confidence intervals - task `speed` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 68.5 | 70.0 ± 15.8 | 44.4 - 87.0 |
| false_alarms | 3.7 | 3.3 ± 3.6 | 0.0 - 9.3 |
| alarm_fast | 40.0 | 34.0 ± 10.8 | 20.0 - 45.0 |
| acc10 | 35.2 | 39.6 ± 3.0 | 35.2 - 43.5 |
| acc20 | 74.1 | 76.1 ± 1.8 | 74.1 - 78.7 |
| acc45 | 91.7 | 92.8 ± 3.6 | 88.0 - 97.2 |
| speed_mae20 | 0.7 | 0.6 ± 0.1 | 0.6 - 0.7 |

95% CI, seed 42: stopped 55.6-81.5%, false alarms 0.0-9.3%
95% CI, mean over seeds: stopped 60.4-78.5%, false alarms 0.7-6.3%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 79.6 | 93.7 ± 8.3 | 79.6 - 100.0 |
| false_alarms | 0.0 | 2.6 ± 5.8 | 0.0 - 13.0 |
| alarm_fast | 13.0 | 12.1 ± 1.0 | 11.0 - 13.0 |
| acc10 | 92.6 | 93.1 ± 2.3 | 91.7 - 97.2 |
| acc20 | 98.1 | 99.3 ± 1.0 | 98.1 - 100.0 |
| acc45 | 95.4 | 97.4 ± 1.4 | 95.4 - 99.1 |
| speed_mae20 | 0.4 | 0.4 ± 0.1 | 0.3 - 0.5 |

95% CI, seed 42: stopped 70.4-88.9%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 91.1-96.3%, false alarms 1.1-4.1%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| false_alarms | 0.0 | 0.7 ± 1.7 | 0.0 - 3.7 |
| alarm_fast | 15.0 | 12.5 ± 1.4 | 11.5 - 15.0 |
| acc10 | 90.7 | 91.1 ± 3.1 | 88.0 - 96.3 |
| acc20 | 98.1 | 99.3 ± 1.0 | 98.1 - 100.0 |
| acc45 | 100.0 | 99.4 ± 0.8 | 98.1 - 100.0 |
| speed_mae20 | 0.4 | 0.4 ± 0.0 | 0.3 - 0.4 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 100.0-100.0%, false alarms 0.0-1.9%

