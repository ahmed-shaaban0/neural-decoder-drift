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

## 2026-12-26: milestone 3, experiments

### Done

- Recurrent decoder (a GRU in NumPy), tuned on the development days (`results/recurrent_tuning.csv`), three seeds in the experiments.
- All repairs on all ordered pairs of days in both monkeys, with and without the scale correction, and two controls (`results/pairs.csv`).
- Summaries, worth in trials and paired comparisons with intervals by bootstrap over days (`results/summary.csv`, `worth.csv`, `differences.csv`).
- What drifts (`results/what_drifts.csv`, `drift_relation.csv`), `figures/repairs.png`, `figures/what_drifts.png`.

### Main numbers

Ridge regression, 8 days or more, monkey C / monkey M: no repair -0.28 / 0.39, rescaling 0.34 / 0.53, new decoder on 5 labelled trials 0.50 / 0.39, on 20 trials 0.73 / 0.58. Recurrent network with rescaling 0.61 / 0.83. On the same day the network reaches 0.94 / 0.93, ridge regression 0.83 / 0.69.

Paired differences in R², ridge, 8 days or more, with 95 % intervals:

| | Monkey C | Monkey M |
|---|---|---|
| covariance alignment - rescaling | 0.01 [-0.01, 0.04] | -0.01 [-0.02, 0.00] |
| factor alignment - rescaling | 0.00 [-0.04, 0.05] | -0.02 [-0.03, -0.01] |
| dropping electrodes - rescaling | 0.08 [0.06, 0.11] | 0.01 [-0.00, 0.02] |
| prior - new decoder, 5 trials | -0.04 [-0.10, 0.04] | 0.11 [0.03, 0.18] |
| prior - new decoder, 20 trials | 0.01 [-0.00, 0.01] | 0.02 [0.01, 0.03] |

The verdicts on H1 to H4 are in the README.

### Controls

- Electrodes of the new day shuffled: every alignment fails. The scores stay near or below 0.
- One day in two halves: rescaling, covariance alignment, dropping and self-training change R² by at most about 0.01. Factor alignment does a little harm, -0.02 to -0.03.

### What drifts

- Electrodes with spikes on only one of two days: 31 to 44 % in monkey C, 49 to 63 % in monkey M, by days between. The files hold sorted units, so this mixes spike sorting with real change.
- Median change of preferred direction of electrodes tuned on both days, monkey C: 9 degrees between odd and even trials of one day, 17 within a week, 48 after 29 days or more. Monkey M: 9, 11 and 17.
- In monkey C the rank correlation over pairs of days between the loss of the ridge decoder and the change is 0.66 (preferred direction), 0.69 (correlations) and 0.48 (firing rate). All grow with the days between, so this is a description, not a cause.

### Open problems answered

- The pairs inside one period that scored far below zero (milestone 1): after rescaling the lowest pair of the main set is 0.05 with ridge regression (0.10 with the Kalman filter), without repair ridge goes down to -3.2. The cause is mostly a change of the level and spread of single electrodes.

### Limits

- The recurrent network starts at the go cue of each trial and can learn the usual time course of a reach. Its chosen settings sit at the upper edge of units, epochs and weight decay, so a larger search might do better.
- Without the scale correction the scores of monkey C are lower (8 days or more: rescaling 0.29, network 0.48).

### Next

Milestone 4: the report, the final README and a script that checks every number against the result files.

## 2026-12-27: milestone 4, report and README

### Done

- Four-page report (`paper/report.typ`, `paper/report.pdf`). Its results are read from `results/` when it is compiled (`paper/results.typ`).
- Final README, and `scripts/check_numbers.py`, which checks every number in the README and the report and the statements made in words. It runs in continuous integration.
- The whole pipeline run again from an empty cache, on a copy of the repository: about 52 minutes on 4 cores.

### Second run

- All chosen settings came out the same, and so did the scores of every method except factor alignment, apart from one value of the drift curve that moved by 0.0001.
- Factor alignment did not come out the same. Without a control, single pairs of days moved by up to 0.03 in R² (mean 0.001), with shuffled electrodes by up to 0.26, and worth in trials by at most 1. The check of numbers and statements also passes on the second set of results. The committed results are those of the first run.
- The likely cause is that the rotation between two sets of 30 factors is poorly determined in some directions, so that rounding decides it. This was not tested.

### Corrections

- The recurrent network starts 8 bins (400 ms) before the go cue, not at it, as the entry of 26 December says.

### Open problems

- How well the unlabelled repairs work with only a few trials of the new day was not measured.
- Online stabilisers and adversarial alignment were not run.

## 2026-12-28: data version corrected

- All 111 links in `data/sessions.csv` lead to the files of 24 January 2025 in the draft of DANDI 000688. The README, the plans and the report cited only the published version 0.250122.1735, whose files date from 29 February 2024.
- Three pairs of files were compared field by field (monkey J, CO, 2016-04-07; monkey T, RT, 2013-08-20 and 2013-08-30). Spikes, cursor, electrodes and all shared trial fields are identical. The draft differs in the session name, identifier, creation date and a format description, and its two RT files also hold the target positions.
- In all 84 CO files, the only task used so far, the two versions differ in size by 32 or 64 bytes. This fits a change in the same short text fields, which the code does not use, so the results were left as they are.

## 2026-12-30: milestone 5, less data, no timing, another task

### Done

- Reader and trial selection for the random-target task (27 sessions). As a check, the cursor path between go cues was compared with the target positions: correlation 0.99 in most sessions, 0.87 to 0.94 in three.
- Rescaling from the first trials with the old day as a prior, and as a running estimate (`bcidrift/causal.py`). Tests change the future spikes and check that nothing before them moves.
- Decoders that run through a whole session without resets (`bcidrift/stream.py`), and one evaluation for both timings (`bcidrift/chain.py`).
- Settings chosen on the development days (`scripts/tune_part2.py`), then all pairs of days in five sets (`scripts/causal.py`).
- `scripts/repeat_rows.py`: 24 random rows computed again in fresh processes, largest difference 0.0000.

### Main numbers

8 days or more after fitting, rescaled with all training trials, mean R² with 95 % intervals.

| | Ridge, go cue | Network, go cue | Ridge, stream | Network, stream |
|---|---|---|---|---|
| C, centre-out | 0.33 [0.26, 0.40] | 0.61 [0.53, 0.69] | 0.32 [0.26, 0.40] | 0.45 [0.36, 0.54] |
| M, centre-out | 0.55 [0.49, 0.61] | 0.83 [0.80, 0.86] | 0.54 [0.48, 0.60] | 0.65 [0.47, 0.80] |
| C, random targets | 0.32 [0.29, 0.36] | 0.54 [0.50, 0.58] | 0.31 [0.27, 0.35] | 0.55 [0.50, 0.60] |
| M, random targets | 0.52 [0.47, 0.56] | 0.70 [0.68, 0.73] | 0.52 [0.47, 0.57] | 0.68 [0.66, 0.71] |
| T, random targets | 0.35 [0.26, 0.46] | 0.57 [0.46, 0.69] | 0.35 [0.26, 0.46] | 0.57 [0.43, 0.70] |

- **H5, partly.** Share of the gain with 20 trials, ridge regression: 97, 86, 100, 102 and 98 % in the order of the table. Monkey M in the centre-out task misses the 90 %. The running estimate gives 98 % or more everywhere. The network needs more trials in the centre-out task of monkey C (82 % with 20).
- **H6, wrong for the centre-out task, not for random targets.** The network keeps 47 % [32, 58] of its lead in monkey C and 37 % [-18, 87] in monkey M, but 111, 88 and 100 % with random targets. In monkey C with random targets it gains, so it does not "lose a part" there. On the day of fitting the stream costs nothing.
- **Why.** `results/part2/timing_parts.csv`: with the rescaling restricted to the bins of trials, the same network on the same stream keeps 91 % and 80 %. So most of the loss comes from the breaks between trials in the mean and spread. The lowest scores in monkey M start from 12 May 2015, a session in which only 8 % of the bins belong to trials.
- A network trained from the go cue on and then run without it falls from 0.93 to 0.79 in monkey M on the same day, but not in monkey C. Training on random starts repairs this.

### Checks and corrections

- The go cue network gives exactly the R² stored in part 1 for the same pairs of days.
- Ridge regression had a fixed history of 400 ms in part 1. On the development days 800 ms is better, so part 2 uses it and its baseline is a little stronger.
- A test found an error in the running estimate: with fading weights, bins outside the trials were counted as seen. The tuning was started again after the fix, before any result of the five sets.
- The memory of the running estimate was first chosen with ridge regression for all decoders. For random targets it chose 5 s, which does not suit the network, so every decoder now has its own. This too was before any result of the five sets.

### Limits

- Few pairs of 8 days or more with random targets: 10 in monkey M, 9 in monkey T. The interval for monkey M on the centre-out stream is very wide.
- The network has 80 passes over the data and 96 units, the upper edge of what was tried.
- The first trials are rewarded trials, so the reward is assumed to be known. The stream is scored on the bins of trials only, not on how still the cursor is in the breaks.

### Next

Milestone 6. A rescaling that ignores breaks without knowing the trials should come first.

## 2026-12-31: milestone 6, many days

### Done

- Training trials of several days joined, each day rescaled to the last one (`bcidrift/manydays.py`). The network can leave whole electrodes out of a sequence in training. Tests check that one day joined with itself trains the same network and that nothing of the test trials is read.
- Settings for one and for four days chosen on the development days (`scripts/tune_manydays.py`), then five sets (`scripts/many_days.py`, `scripts/analyse_many.py`). The NumPy network was fast enough, so PyTorch was not used.
- How H7 is judged was written into the plan before any network saw more than one day.

### Main numbers

Mean R², go cue, 8 days or more after the last training day, with 95 % intervals in `results/part2/many_summary.csv`.

| | Pairs | Network, 1 day | Network, 6 days | Ridge, 6 days | New ridge, up to 160 trials |
|---|---|---|---|---|---|
| C, centre-out | 23 | 0.81 | 0.84 | 0.54 | 0.84 |
| M, centre-out | 7 | 0.87 | 0.92 | 0.68 | 0.73 |
| C, random targets | 3 | 0.63 | 0.73 | 0.42 | 0.47 |

- **H7, partly.** Six days minus one day: 0.03 [-0.00, 0.06] in monkey C, 0.06 [0.03, 0.08] in monkey M. Six days minus the new decoder: -0.006 [-0.07, 0.07] and 0.19 [0.16, 0.21].
- Electrodes left out: on the development days it helps one day (0.882 to 0.888) and not four days (0.912 either way).
- With as many trials as one day, six days gain about 0.02 in both animals.

### Checks and corrections

- The network of one day with no electrode left out gives the R² of `causal.csv` on all 102 shared scores.
- The control with as many trials as one day was first trained with the settings for several days, so with half the steps of the one-day network. It looked worse than one day. It is now trained like one day, and only these rows were computed again. The first version was not committed.
- The controls and the stream were cut to the centre-out sets while the first run was going, to save computing. The plan says so.
- `scripts/repeat_rows.py many_days`: 24 random rows and 10 rows of the random-day and new-day decoders computed again in fresh processes, largest difference 0.0000.

### Limits

- The pairs are late in each set and share test days. The random-target comparison of monkey C has 3 pairs.
- Monkeys M and T with random targets have six days, so at most four days of training, with one pair and none 8 days or more apart. Their scores for 1 to 7 days are in the tables.
- The control takes the first trials of each day, not a random draw.
- The network of six days has 160 units, the upper edge of what was tried, although 96 did nearly as well.

### Next

Milestone 7. The rescaling that is not disturbed by breaks and needs no trial times is still open.

## 2027-01-01: milestone 7, weeks alone

### Done

- A decoder that recalibrates itself (`bcidrift/selfcal.py`) and an alarm with five features without labels (`bcidrift/alarm.py`). Tests check that no velocity of a later day is read.
- How H8 and H9 are judged went into the plan before any chain was run. The variant was chosen on the development days (`results/part2/chains_tuning.csv`): output as label, labelled day kept, no day skipped.

### Main numbers

- **H8 holds for the network.** Days 1 to 14, self minus fixed: 0.038 [0.026, 0.050] in monkey C, 0.016 [0.009, 0.025] in monkey M. Last day, against four labelled days: 0.092 [0.036, 0.152] in C, -0.027 [-0.042, -0.015] in M.
- Ridge regression gains nothing from its own output (differences below 0.001), with or without weeks passing.
- Keeping the labelled day matters: without it the network falls from 0.881 to 0.826 on the development days. Skipping bad days never changed the network.
- **H9 does not hold.** Rank correlation 0.90 in monkey C and 0.40 [-0.15, 0.76] in monkey M. The rule saves 94 % and 100 % of sessions but loses 0.055 and 0.068, more than 0.05.
- The disagreement of two seeds alone ranks the pairs of monkey C better (0.94) than the predictor with five features (0.90).

### Limits

- The idea that errors add up was not tested by itself; in monkey C the recalibrated network stays far above the fixed one to the end.
- Chains share days, the last-day comparison uses one test day per animal, and the intervals over chains are too narrow for that.
- Random targets were left for the final runs.

### Next

Milestone 8, the closed-loop simulator. The rescaling that is not disturbed by breaks is still open.
