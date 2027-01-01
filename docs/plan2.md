# Research plan, part 2: a decoder that looks after itself

The first part ([plan.md](plan.md)) measured how much accuracy a repair without labels brings back, one pair of days at a time. A user does not live in pairs of days. This part asks whether a decoder can run for weeks without a calibration session, know when it is failing, and still work when the task changes.

## What the first part left open

- The repairs without labels saw more than 100 trials of the new day. Fewer were not tried.
- The recurrent network was best, but it read every trial from shortly before the go cue, so it could learn the usual time course of a reach. A user may not give it that.
- Every decoder was trained on one day.
- Nothing told the user that the decoder had failed.
- One task, and an offline analysis: the animals did not see the decoder's output.

## Data

[DANDI 000688](https://doi.org/10.48324/dandi.000688/0.250122.1735) as before, now with more of it. [`data/sessions.csv`](../data/sessions.csv) lists all 111 sessions with direct links: monkeys C, J, M and T, the centre-out task (CO) and the random-target task (RT), in which targets follow each other without a fixed time course. The links lead to the draft files of 24 January 2025: in the RT sessions compared, these hold the target positions, which the files of the published version lack.

- **Main and second set:** as in the first part (monkey C 2016, monkey M 2015, centre-out).
- **Random targets:** monkey C (15 sessions, October 2013 to March 2015), monkey M (6 sessions, January and February 2014), monkey T (6 sessions, August and September 2013).
- **Settings** still come only from the development sessions, monkey C in June and July 2015, and from random-target sessions set aside for that before any result is looked at.

The hypotheses were written before any random-target session was opened.

## Questions and hypotheses

Written on 28 December 2026, after the results of the first part and before any experiment of this one. A hypothesis that turns out wrong is reported as wrong.

- **H5, how much unlabelled data.** Twenty trials of unlabelled activity give at least 90 % of what rescaling gains with all of it, and a running estimate that uses only the past is as good from then on.
- **H6, timing.** Without the fixed start of a trial the recurrent network loses a part of its lead over ridge regression, but keeps more than half of it. The same holds for random targets.
- **H7, many days.** A recurrent network trained on several earlier days, each rescaled, beats the one trained on a single day eight and more days later. With six days it reaches the score of a new linear decoder with 160 labelled trials.
- **H8, weeks alone.** A decoder that recalibrates itself every day on its own output is better than a fixed one in the first two weeks. Its errors add up, and in at least one animal it ends below the fixed decoder with many training days.
- **H9, an alarm.** The score of a day can be predicted without labels well enough (rank correlation at least 0.7 on unseen days) that asking for calibration only when the prediction is low saves at least half of the sessions, for a loss of at most 0.05 in mean R².
- **H10, closed loop.** With a simulated user who sees the cursor and corrects it, differences between decoders shrink: the order of the decoders by offline R² and by time to target agree only in part.

## Methods

1. **Causal rescaling.** Mean and spread of each electrode from 1, 2, 5, 10, 20, 50 and all trials, with the old day's values as a prior, and as a running estimate. No future bin may be used; a test checks it.
2. **Timing.** Trials cut at random starts and joined to a continuous stream, for training and for testing. All decoders are scored again this way.
3. **Many days.** The recurrent network on 1, 2, 4, 6 and more earlier days, with electrodes left out at random during training (Sussillo et al., 2016, trained on many days for the same reason). PyTorch may be used on the CPU. Controls: one day with the same number of trials, and the days in shuffled order.
4. **Self-recalibration.** Every day the decoder's output becomes the label for the next version, either smoothed or with the target guessed from the end of the movement (Wilson et al., 2023, and Fan et al., 2023, in simple forms). With and without a check that rejects bad days, with the first day's data kept in the training set or not.
5. **Alarm.** Features without labels: shift of the rates, change of the correlations, disagreement between decoders trained on different days, likelihood under a simple model of the activity. The predictor is fitted on other days and tested on days and animals left out. The rule is judged by its cost: calibration sessions asked for against R² lost.
6. **Closed loop.** A simulator after Cunningham et al. (2011): spikes come from encoding models fitted to real days, with the real change between two days as the drift, the user aims at the target from the cursor seen with a delay (Willett et al., 2019, for the user model), and the decoder moves the cursor. Measured: share of targets reached, time to target, path length. Checked first: with no drift the simulated user reaches the targets about as fast as the animal.
7. **Speed.** Time per 50 ms bin for the whole causal chain on one core.

### Fixed before the experiments of milestone 5 (30 December 2026)

Written after the random-target files were read and their trials counted, and before any decoder was fitted to them.

- **Sets.** The four random-target sessions of March 2015 (monkey C) are set aside for settings. The other sets are monkey C from October to December 2013 (11 sessions), monkey M (6) and monkey T (6). The sessions set aside are more than twice as long as the others, so only their first 170 trials are used.
- **Trials.** A random-target trial runs from the first of its four go cues to its end. Rewarded trials without all four go cues are left out.
- **Stream.** The random starts are made with the real recording and not with trials glued together. The network is trained on windows that start at a random moment, and at test time it runs through the whole session, breaks and failed trials included, and is never reset. The scores use the bins of the same test trials as before. Ridge regression has no start, but it may also be trained on the bins between trials. The Kalman filter restarted at every go cue too, so it also gets a version without resets. All versions are tuned on the development days.
- **H5 is judged** on the last 30 % of the trials, ridge regression, eight days or more, with part 1's rescaling (all trials, no prior) as the reference. The running estimate counts as "as good" if it reaches at least 90 % of the same gain.
- **H6 is judged** by the lead of the network over ridge regression in mean R² (rescaled, eight days or more), on the stream divided by with go cue. It holds if this ratio lies between 0.5 and 1. The same day is reported beside it.

Added after the first results (30 December 2026), and not part of the judging: `scripts/timing_parts.py`, which separates training windows, resets and rescaling, because the network lost more on the centre-out stream than expected.

**Open after milestone 5, for milestones 6 and 7:** a rescaling that is not disturbed by the breaks between trials and does not need the trial times.

### Fixed before the experiments of milestone 6 (31 December 2026)

Written before any network was fitted on more than one day.

- **Training days.** The k most recent days up to the last training day, each rescaled to the electrodes of that last day with all its training trials. k is 1, 2, 4 and 6 (4 at most in monkeys M and T with random targets, which have six days). All k are scored on the same pairs of days.
- **H7 is judged** with the go cue, on the later days 8 or more days after the last training day, rescaled with all their training trials. "Beats": the network of six days minus the network of one day has a 95 % interval above zero. "Reaches": the mean R² of the network of six days is at least that of ridge regression fitted on the first 160 training trials of the test day itself (all of them on a day with fewer). Both parts are judged in monkeys C and M, centre-out. Random targets and the stream are reported beside. (Changed during the first run, before any score was looked at: the controls and the stream are run for the centre-out sets only, because the run was longer than planned.)
- **Controls.** As many trials as one day has, taken in equal parts from k days; k days drawn at random from all days but the test day, so partly later than it; ridge regression on the same k days.
- **Settings.** Share of electrodes left out, passes and units of the network, and the penalty of ridge regression, chosen for one day and for four days separately on the development days, 8 days or more. Random targets and the stream take the same choice.

### Fixed before the experiments of milestone 7 (1 January 2027)

Written before any chain was run and before any feature of the alarm was computed.

- **Chains.** One starts at every day of a set but the last, fitted on the labelled training trials of that day. On each later day, in order, the decoder labels the training trials of that day itself, is fitted again and is then scored on the test trials of the day. Days are rescaled without labels to the first day. Go cue, centre-out, monkeys C and M; random targets are left for the final runs.
- **Variants,** chosen on the development days by the mean R² of days 1 to 14, for ridge regression and the network separately: the label is the output itself or the output turned to the direction of the whole reach (a simple form of guessing the target); the labelled trials of the first day are kept or not; a day is skipped when the current decoder agrees with the first one by an R² below 0.5, or never.
- **H8 is judged** with the network. "Better in the first two weeks": the difference to the fixed decoder (the first one, with the same daily rescaling) on days 1 to 14, averaged per chain, has a 95 % interval over chains above zero. "Ends below": on the last day of the set, the chains that started on the fourth day or later minus a fixed network of the four days up to their start have an interval below zero.
- **Alarm.** Features from the spikes of the training trials of the new day only. A linear predictor of the network's R² is fitted on all pairs of development days. **H9 is judged** on monkeys C (main days) and M: the rank correlation between predicted and true R² over all pairs of days is at least 0.7, and the rule "calibrate when the prediction is below a threshold" saves at least half of the sessions for a loss of at most 0.05 in mean R² against calibrating every day. The threshold is the one that saves most on the development days within that loss. A rule that calibrates every n days is reported beside it.

## Evaluation

- Same test trials, metrics and bootstrap over days as in the first part. In chains of days the unit is the chain, started on different days.
- The random-target scores are given beside the centre-out scores and never averaged with them.
- **Judging:** by the numbers in the hypotheses, with 95 % intervals, separately for each animal. A hypothesis holds if it holds in every animal that has the data, and partly if in one of them.

## Milestones

- [x] **5. Less data, no timing, another task.** Causal rescaling with few trials, random starts, reader and trial selection for the random-target task, tests, first answers to H5 and H6.
- [x] **6. Many days.** Training on several days, electrodes left out, controls, tests, first answer to H7.
- [ ] **7. Weeks alone.** Chains of days with self-recalibration, the alarm and its cost, tests, first answers to H8 and H9.
- [ ] **8. Closed loop.** Simulator, checks against the real reaches, all decoders with and without drift, time per bin, an animation of one session, first answer to H10.
- [ ] **9. Final runs and second report.** Everything on all animals, statistics, a six-page report `paper/report2.typ` and `paper/report2.pdf`, README with both parts, every number checked against the result files.

## Working rules

The rules of [plan.md](plan.md) stay in force. Added after the first part:

- `scripts/repeat_rows.py` draws stored result rows at random, computes them again in a fresh process and compares them. It is run before a result is reported, and its outcome goes into the log.
- No function changes a setting that another run can see. Settings are passed as arguments.
- New results get their own files (`results/part2/`). The files of the first part are not overwritten.
