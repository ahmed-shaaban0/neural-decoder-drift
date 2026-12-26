# Lab log

## 2026-12-24: milestone 1, data and decoders

### Done

- Reader, local cache (38 sessions, 33 MB, under a minute to fill), trial selection, ridge and Kalman decoders, tests and continuous integration.
- Settings chosen on the 13 development days, then frozen (`results/settings.json`).
- Same-day results for the main set, the second animal and the development days (`results/same_day.csv`).
- Drift curve without repair for the main set and the second animal (`results/drift_pairs.csv`, `results/drift_summary.csv`, `figures/drift.png`).

### Main numbers

Mean R² on the last 30 % of the trials. Intervals are 95 %, by bootstrap over days.

| Days between | Monkey C, ridge | Monkey C, Kalman | Monkey M, ridge | Monkey M, Kalman |
|---|---|---|---|---|
| same day | 0.83 [0.82, 0.84] | 0.80 [0.79, 0.81] | 0.69 [0.67, 0.70] | 0.65 [0.62, 0.67] |
| 1 to 3 | 0.44 [0.21, 0.63] | 0.46 [0.25, 0.64] | 0.43 [0.26, 0.53] | 0.42 [0.24, 0.55] |
| 4 to 7 | 0.36 [0.08, 0.55] | 0.27 [-0.02, 0.52] | 0.43 [0.16, 0.55] | 0.20 [-0.36, 0.49] |
| 8 to 14 | -0.01 [-0.73, 0.47] | 0.04 [-0.43, 0.45] | 0.46 [0.33, 0.54] | 0.37 [0.23, 0.49] |
| 15 to 28 | -0.39 [-1.08, 0.04] | -0.28 [-0.72, 0.05] | 0.55 [0.54, 0.57] | 0.47 [0.35, 0.55] |
| 29 or more | -0.44 [-1.01, -0.03] | -0.24 [-0.63, 0.05] | 0.31 [0.17, 0.42] | 0.27 [0.14, 0.37] |

Median angle error of the reach direction in monkey C (ridge) rises from 8 degrees on the same day to 79 degrees after 29 days or more. Chance is 90.

Monkey M loses less than monkey C, and its curve does not fall steadily. The 15 to 28 day group has only 3 pairs of days.

### Data problems found

- **Cursor scale in the first seven main sessions (9 to 23 September 2016).** Each file description starts a warning that is cut off in the file after "This session with Monkey". Targets are 8 cm from the centre in all sessions, but in these seven a rewarded reach moves the cursor only about 4.2 cm, against about 7.6 cm later. Decision: rescale the velocity of each flagged session by one factor, so that the median reach of its training trials is 7.6 cm. The test trials do not enter the factor. The full warning was not found, so the cause is not confirmed.
- The correction changes the long gaps most, because those pairs cross the two periods. Without it the decoders of the first period predict velocities that are too small, and R² stays near 0 instead of going negative. Both versions are stored and drawn. Angle errors do not depend on the scale.
- A few trials contain jumps of the cursor (up to 534 cm/s). Trials with a speed above 60 cm/s are dropped.
- The development sessions have only the 96 electrodes of M1. The other two sets have 192 (M1 and PMd).

### Decisions

- A trial runs from the go cue to the end of a rewarded trial. It includes the reaction time and the hold at the target.
- R² pools both velocity axes and compares with the mean of the test data.
- The first 70 % of the trials of a day are for fitting, the last 30 % for testing, also on the same day.
- Settings are chosen by same-day R² on the development days. Settings within 0.001 count as equal, and the largest floor of the spread wins. The chosen floor of 1 spike per bin leaves almost every electrode unscaled.
- Ridge: penalty 300, 8 bins of history, raw counts. Kalman: state of position, velocity and acceleration, activity 100 ms ahead of the movement, no shrinkage of the noise covariance.
- The Kalman filter restarts at every go cue.

### Open problems

- Some pairs of days inside the same period still score far below zero (ridge down to -3.2 in the first period, Kalman down to -1.8 in the second). So the scale problem does not explain all of the loss. What differs between those days is a question for milestone 3.
- The next step is milestone 2, the repairs.

## 2026-12-26: milestone 2, repairs

### Done

- Unlabelled repairs (rescaling, covariance alignment, factor alignment, self-training, dropping changed electrodes), recalibration with and without the old decoder as a prior, and tests on simulated drift where the true change is known.
- Settings of every repair chosen on the development days (`scripts/tune_repairs.py`, `results/repair_settings.json`, all scores in `results/repair_tuning.csv`). Repairs are tuned on the 78 ordered pairs of days, a new decoder on the 13 single days, separately for each number of labelled trials.

### Main numbers

Mean R² on the development days (pairs of days, ridge / Kalman): rescaling 0.54 / 0.57, covariance alignment 0.54 / 0.56, factor alignment 0.53 / 0.55, dropping electrodes 0.55 / 0.58, self-training 0.54 / 0.57. A new decoder on 5 labelled trials reaches 0.34 / 0.36, on 160 (or all training trials) 0.66 / 0.66.

### Decisions

- Factor alignment does best on the development days when all electrodes take part in the rotation (fraction of stable electrodes 1.0) and after rescaling.
- Self-training chooses one round with a very strong or very weak pull to the old decoder, depending on the decoder, and gains little.
- Some choices sit at the edge of their range (30 factors, a few penalties); the scores are flat there.

### Open problems

- The development days have only the 96 electrodes of M1, the other sets 192.
