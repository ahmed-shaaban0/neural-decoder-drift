# Research plan: a movement decoder that still works tomorrow

## Question

A brain-computer interface reads movement intention from electrodes in motor cortex. The decoder is fitted in the morning, and days later it fails, because the electrodes no longer hear the same neurons in the same way. Today the user has to repeat a calibration session. **How much of the lost accuracy can be recovered without any labelled data from the new day, and how many labelled trials is that worth?**

The second half is the point of the project. "Alignment improves R²" is hard to act on. "Alignment saves 20 calibration trials, up to two weeks" is not.

## Hypotheses (written after a first look at the data and before the experiments)

- **H1.** Rescaling each electrode to the new day's mean and spread is worth fewer than 10 labelled trials after the first week.
- **H2.** Aligning the population activity (low-dimensional factors or covariance) is worth more than rescaling, and its advantage grows with the number of days.
- **H3.** Combining both kinds of information, the old decoder as a prior and a few new trials, beats a decoder fitted on the new trials alone up to about 40 trials.
- **H4.** Electrodes whose tuning changed can be found without labels, from the change of their correlations with the other electrodes, and dropping them helps.

A hypothesis that turns out wrong is reported as wrong.

## Data

[DANDI 000688](https://doi.org/10.48324/dandi.000688/0.250122.1735) (Perich, Miller, Azabou and Dyer, CC BY 4.0): spikes from motor (M1) and premotor (PMd) cortex of macaques that move a cursor to targets. `data/sessions.csv` lists every session with a direct link to its file.

- **Main set:** monkey C, centre-out task, 14 sessions from 9 September to 21 October 2016.
- **Second animal:** monkey M, centre-out task, 11 sessions from 11 May to 26 June 2015. It has far fewer neurons, so it is a hard test.
- **Development set:** monkey C in June and July 2015. All settings are chosen here and then frozen.

Only spike times, cursor velocity and trial times are read, with range requests, so the large waveform arrays are never downloaded. All 192 electrodes have the same labels on every day, and the spikes of all units on one electrode are added up, because sorted units cannot be followed across days but electrodes can. Spikes are counted in 50 ms bins.

A first look at the main set, before the hypotheses were fixed: a linear decoder fitted and tested on the same day reaches an R² between 0.57 and 0.83. The decoder of 9 September scores between -0.37 and 0.44 on the later days. With electrodes rescaled to each day it scores about 0.5 in the first week and 0.15 after a month. So there is something to repair.

**Changes after reading all sessions (24 December 2026).** The first seven sessions of the main set carry a warning in their files and record the cursor at about half the usual scale. Their velocity is rescaled by one factor per session, taken from the training trials, and results without the correction are kept beside it. Trials with a cursor speed above 60 cm/s are dropped. The development sessions have only the 96 electrodes of M1. The numbers of the first look above were computed before the scale problem was known.

## Decoders

1. **Ridge regression** on 400 ms of history.
2. **Kalman filter** (Wu et al., 2006), the standard in clinical trials.
3. **A small recurrent network**, to see whether a stronger decoder drifts more or less.

## Repairs

| | Uses from the new day |
|---|---|
| Nothing | nothing |
| Rescaling per electrode | unlabelled activity |
| Covariance alignment (CORAL, Sun et al., 2016) | unlabelled activity |
| Factor alignment with stable electrodes (Degenhart et al., 2020) | unlabelled activity |
| Self-training on the decoder's own output | unlabelled activity |
| Dropping electrodes that changed (H4) | unlabelled activity |
| New decoder, 5 to 160 trials | labelled trials |
| Old decoder as a prior, 5 to 160 trials | labelled trials |

## Evaluation

- Every ordered pair of days (first day earlier), the last 30 % of the trials of the new day for testing. The unlabelled repairs see only the first 70 %, without velocities.
- Main metric: R² of cursor velocity during reaches. Also the angle error of the reach direction.
- **Worth in trials:** the number of labelled trials at which a new decoder reaches the same R², read from its learning curve, with an interval.
- Results as a function of the days between fitting and use. Intervals by bootstrap over days, not over bins, because bins of one day are not independent.
- **What drifts?** Preferred directions, firing rates and correlations of each electrode over time, to connect the engineering result with the physiology.
- Controls: shuffled electrodes (alignment must fail), and the same day cut in two halves (alignment must do no harm).

**Changes made with the experiments (26 December 2026).** Not every day has 160 trials for fitting, so the largest step of recalibration is "up to 160". A new decoder is tuned separately for each number of labelled trials. The control with one day cut in two halves fits on the first half of its training trials and adapts with the second. The recurrent decoder is run without repair, with rescaling and with covariance alignment, not with labelled trials, so it has no worth in trials.

## Milestones

- [x] **1. Data and decoders.** Reader with a small local cache, binning, trial selection, ridge and Kalman decoders, same-day results for all sessions, the drift curve without repair, tests (known tuning is recovered from simulated spikes, no test data leaks into fitting), continuous integration.
- [x] **2. Repairs.** All unlabelled repairs, recalibration with and without a prior, tests on simulated drift where the true change is known, settings chosen on the development set.
- [x] **3. Experiments.** All pairs of days in both monkeys, worth in trials, the recurrent decoder, controls, what drifts, figures, hypotheses checked one by one.
- [x] **4. Report.** Four-page report in `paper/`, final README, every number checked against the result files.

The second part, milestones 5 to 9, is planned in [plan2.md](plan2.md).

## Working rules

- Every number in the README and the report comes from a script in this repository. Raw results are stored in `results/` as CSV or JSON, with seeds and settings.
- Settings are chosen on training or development conditions, never on test conditions, and baselines are tuned with the same care as the proposed method.
- Negative results and wrong hypotheses are reported like any other result. If the plan has to change, it is changed here, with the reason.
- `docs/log.md` is the lab log: short dated entries with what was done, the main numbers, decisions and open problems.
- `ruff` and the tests pass on every commit. Large jobs save partial results and can resume.
- The report is written in Typst (`paper/report.typ`, `paper/report.pdf`), four pages in two columns: abstract, question, related work, method, experiments, results with intervals, the hypotheses one by one, limits. It cites the works in `docs/references.bib`, each only for what it says.
- The final README starts with the main result and figure, followed by the results table, how it works, how to run it, limits and a link to the report. A script checks every number in the README and the report against the result files.

## Known limits

Offline analysis: the animals did not see the decoder's output, and in real use the brain adapts to it. Two animals, one task.
