# Seeds and confidence intervals - task `speed` (test set)

Reservoir seeds [1, 2, 3, 4, 42]; the detector is re-selected by layout CV for each seed (leak/gain fixed). Bootstrap: 5000 resamples of the 18 (layout, robot start) groups of the test set.

## vision
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 96.7 ± 3.8 | 90.7 - 100.0 |
| false_alarms | 11.1 | 5.9 ± 4.4 | 0.0 - 11.1 |
| alarm_fast | 30.0 | 32.5 ± 6.6 | 22.5 - 40.0 |
| acc10 | 50.0 | 42.2 ± 5.2 | 37.0 - 50.0 |
| acc20 | 79.6 | 79.4 ± 2.2 | 76.9 - 82.4 |
| acc45 | 96.3 | 96.7 ± 1.1 | 95.4 - 98.1 |
| speed_mae20 | 0.5 | 0.5 ± 0.0 | 0.5 - 0.6 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 3.7-20.4%
95% CI, mean over seeds: stopped 93.0-99.3%, false alarms 2.6-10.4%

## proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 98.9 ± 2.5 | 94.4 - 100.0 |
| false_alarms | 0.0 | 0.4 ± 0.8 | 0.0 - 1.9 |
| alarm_fast | 10.0 | 11.0 ± 1.2 | 10.0 - 13.0 |
| acc10 | 89.8 | 88.7 ± 3.7 | 85.2 - 94.4 |
| acc20 | 100.0 | 99.4 ± 0.8 | 98.1 - 100.0 |
| acc45 | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| speed_mae20 | 0.4 | 0.4 ± 0.0 | 0.3 - 0.4 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-0.0%
95% CI, mean over seeds: stopped 97.8-100.0%, false alarms 0.0-1.1%

## vision+proprio
| metric | seed 42 | mean ± sd over seeds | min - max |
|---|---|---|---|
| stopped | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| false_alarms | 1.9 | 0.7 ± 1.0 | 0.0 - 1.9 |
| alarm_fast | 12.0 | 11.8 ± 0.4 | 11.0 - 12.0 |
| acc10 | 80.6 | 83.5 ± 7.1 | 73.1 - 91.7 |
| acc20 | 98.1 | 98.5 ± 1.1 | 97.2 - 100.0 |
| acc45 | 100.0 | 100.0 ± 0.0 | 100.0 - 100.0 |
| speed_mae20 | 0.3 | 0.3 ± 0.0 | 0.3 - 0.4 |

95% CI, seed 42: stopped 100.0-100.0%, false alarms 0.0-5.6%
95% CI, mean over seeds: stopped 100.0-100.0%, false alarms 0.0-1.9%

