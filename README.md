# A Movement Decoder That Still Works Tomorrow

Repairing brain-computer interface decoders after the recordings drift.

A brain-computer interface reads movement intention from electrodes in motor cortex. A decoder fitted today fails within days, because the electrodes no longer hear the same neurons in the same way, and the user has to calibrate again. This project measures how much of the lost accuracy can be recovered without labelled data from the new day, and expresses the answer in a unit that matters to the user: calibration trials saved.

The full account is the four-page [report](paper/report.pdf). The hypotheses and methods were planned in [docs/plan.md](docs/plan.md), the next parts in [docs/plan2.md](docs/plan2.md) and [docs/plan3.md](docs/plan3.md), and the lab log is [docs/log.md](docs/log.md).

## Main result

![R² by days between fitting and testing and by labelled trials of the new day, for two monkeys](figures/repairs.png)

Eight or more days after calibration, rescaling each electrode to the new day, without any labels, lifts a linear decoder in monkey C from a mean R² of -0.28 to 0.34. That is still less than a new decoder reaches with 5 labelled trials (0.50). In monkey M the same repair is worth 12 labelled trials (95 % interval 8 to 17). Aligning the population activity was not better than rescaling in either animal. A small recurrent network did best without labels. With rescaled electrodes it reaches 0.61 in monkey C and 0.83 in monkey M.

Mean R² of cursor velocity over all pairs of days. "Worth" is the number of labelled trials at which a new decoder of the same kind reaches the score of 8 days or more.

| Ridge regression unless named | C, 1 to 7 days | C, 8 or more | C, worth | M, 1 to 7 days | M, 8 or more | M, worth |
|---|---|---|---|---|---|---|
| No repair | 0.39 | -0.28 | <5 | 0.43 | 0.39 | 5 |
| *Unlabelled activity of the new day* | | | | | | |
| Rescaling per electrode | 0.61 | 0.34 | <5 | 0.56 | 0.53 | 12 |
| Covariance alignment | 0.61 | 0.36 | <5 | 0.56 | 0.52 | 11 |
| Factor alignment | 0.61 | 0.35 | <5 | 0.55 | 0.51 | 10 |
| Self-training | 0.61 | 0.35 | <5 | 0.56 | 0.53 | 12 |
| Dropping changed electrodes, then rescaling | 0.67 | 0.43 | <5 | 0.57 | 0.53 | 13 |
| Recurrent network, no repair | 0.46 | 0.11 | | 0.71 | 0.61 | |
| Recurrent network, rescaled | 0.85 | 0.61 | | 0.84 | 0.83 | |
| *Labelled trials of the new day* | | | | | | |
| New decoder, 5 trials | 0.53 | 0.50 | | 0.39 | 0.39 | |
| New decoder, 20 trials | 0.73 | 0.73 | | 0.56 | 0.58 | |
| Old decoder as prior, 20 trials | 0.76 | 0.74 | 22 | 0.58 | 0.60 | 25 |

The unlabelled repairs see the spikes of the first 70 % of the trials of the new day, more than 100 trials. All settings were chosen on 13 other days. Intervals are in [`results/summary.csv`](results/summary.csv), [`results/worth.csv`](results/worth.csv) and [`results/differences.csv`](results/differences.csv).

The recurrent network has an advantage that a real user may not give it: it reads each trial from shortly before the go cue, so it can learn the usual time course of a reach. The first results of [part 2](#part-2-first-results) test this.

## How it works

1. **Data.** Spikes of all units on one electrode are added and counted in 50 ms bins. A trial runs from the go cue to the end of a rewarded reach.
2. **Decoders.** Ridge regression on 400 ms of history, a Kalman filter and a small recurrent network, all written in NumPy. Each is fitted on the first 70 % of the trials of one day.
3. **Repairs without labels** see only the spikes of the new day. Rescaling gives each electrode its old mean and spread. Covariance alignment and factor alignment map the activity of all electrodes back to the old day. Self-training refits on the decoder's own output. Dropping removes the electrodes whose correlations with the others changed most.
4. **Recalibration** uses a few labelled trials of the new day, alone or with the old decoder as a prior.
5. **Evaluation.** Every ordered pair of days, tested on the last 30 % of the later day. The worth of a repair is read from the learning curve of a new decoder. Intervals are 95 %, by bootstrap over days.

## Hypotheses

| Written after a first look at the data, before the experiments | Result |
|---|---|
| H1. Rescaling is worth fewer than 10 labelled trials after the first week. | Holds in monkey C (under 5), not in monkey M (12, interval 8 to 17). |
| H2. Aligning the population activity is worth more than rescaling, more so with more days. | Wrong. Covariance and factor alignment gain at most about 0.01 over rescaling, sometimes lose, and no advantage grows with the days. |
| H3. The old decoder as a prior beats new trials alone up to about 40 trials. | Partly. True in monkey M and in the first week in monkey C. Not in monkey C after the first week. |
| H4. Changed electrodes can be found without labels, and dropping them helps. | Mostly. The electrodes found changed their preferred direction far more than the others. Dropping them gains 0.08 in monkey C and about 0.01 in monkey M. |

## What drifts

![Change of the electrodes against the days between, for two monkeys](figures/what_drifts.png)

The public files hold sorted units. An electrode without a sorted unit on a day has no spikes at all, and this happens often: of the electrodes with spikes on either of two days, about a third (monkey C) to more than half (monkey M) have them on one day only. So part of the drift measured here comes from spike sorting and not from the brain or the implant. In monkey C the preferred direction of the electrodes that stay tuned also turns more and more, from 17 degrees within a week to 48 degrees after a month.

## Without repair

![R² of two decoders against the days between fitting and testing, for two monkeys](figures/drift.png)

Each decoder is fitted on the first 70 % of the trials of one day and tested on the last 30 % of the same or a later day. The table shows the mean R² of cursor velocity.

| Days between | Monkey C, ridge | Monkey C, Kalman | Monkey M, ridge | Monkey M, Kalman |
|---|---|---|---|---|
| same day | 0.83 | 0.80 | 0.69 | 0.65 |
| 1 to 3 | 0.44 | 0.46 | 0.43 | 0.42 |
| 8 to 14 | -0.01 | 0.04 | 0.46 | 0.37 |
| 29 or more | -0.44 | -0.24 | 0.31 | 0.27 |

In monkey C the decoders lose about half of their accuracy within three days, and after a week the mean R² is near or below zero. Monkey M loses less. The intervals are wide, see the [lab log](docs/log.md).

Seven of the 14 sessions of monkey C carry a warning in their files and record the cursor at about half the usual scale. Their velocity is rescaled. The dashed lines in the figure show the result without this correction.

## Part 2, first results

The [second part](docs/plan2.md) asks whether a decoder can run for weeks on its own. Its first milestone removes two aids of part 1: the more than 100 unlabelled trials, and the go cue that tells the decoder when a trial starts. It adds a task in which random targets follow each other, and a third animal, monkey T. Everything below is for 8 days or more after fitting.

![R² by the number of unlabelled trials used for rescaling, for five sets of sessions](figures/few_trials.png)

| | Gain with 20 trials | Gain with a running estimate | Go cue, ridge | Go cue, network | Stream, ridge | Stream, network | Lead kept |
|---|---|---|---|---|---|---|---|
| C, centre-out | 97 % | 100 % | 0.33 | 0.61 | 0.32 | 0.45 | 47 % |
| M, centre-out | 86 % | 98 % | 0.55 | 0.83 | 0.54 | 0.65 | 37 % |
| C, random targets | 100 % | 109 % | 0.32 | 0.54 | 0.31 | 0.55 | 111 % |
| M, random targets | 102 % | 98 % | 0.52 | 0.70 | 0.52 | 0.68 | 88 % |
| T, random targets | 98 % | 100 % | 0.35 | 0.57 | 0.35 | 0.57 | 100 % |

"Gain" is the share of what rescaling gains with all training trials, for ridge regression with the go cue. The figure above shows the stream. On the "stream" a decoder runs through the whole session without knowing when a trial starts. "Lead kept" is the lead of the network over ridge regression on the stream, divided by its lead with the go cue. Ridge regression reads 800 ms of history here, chosen on the development days, so it differs slightly from part 1.

| Written before the experiments | Result |
|---|---|
| H5. Twenty unlabelled trials give at least 90 % of the gain of rescaling, and a running estimate is as good. | Partly. The running estimate holds in every set. Twenty trials are enough in all sets but the centre-out task of monkey M (86 %, interval 74 to 96). The network needs more: 82 % in the centre-out task of monkey C. |
| H6. Without the start of a trial the network keeps more than half of its lead. | Wrong for the centre-out task, where it keeps 47 % (monkey C) and 37 % (monkey M). For random targets it keeps 88 % or more. |

![R² with the go cue and on the stream, for five sets of sessions](figures/timing.png)

The loss in the centre-out task comes mostly from the rescaling and not from the missing start. On the stream the breaks between trials also count for the mean and spread of each electrode, and days differ in how much of them is a break. If the rescaling looks at the trials only, the same network on the same stream keeps 91 % and 80 % of its lead. A user has no such list of trials, so this is still to be solved. On the day of fitting the stream costs the network nothing, if it was trained on random starts.

### Training on several days

The same decoders were fitted on the last 1, 2, 4 or 6 days, each rescaled to the last of them, and scored 8 days or more later, rescaled without labels, with the go cue.

![R² eight days or more after the last training day, by the number of training days, for three sets of sessions](figures/many_days.png)

| 8 days or more | Pairs | Network, 1 day | Network, 6 days | 6 days, trials of one | Ridge, 6 days | New ridge |
|---|---|---|---|---|---|---|
| C, centre-out | 23 | 0.81 | 0.84 | 0.82 | 0.54 | 0.84 |
| M, centre-out | 7 | 0.87 | 0.92 | 0.88 | 0.68 | 0.73 |
| C, random targets | 3 | 0.63 | 0.73 | | 0.42 | 0.47 |

"New ridge" is ridge regression fitted on up to 160 labelled trials of the test day. "Trials of one" takes as many trials as one day has, spread over the 6 days. A pair is a last training day and a test day. All numbers of training days are scored on the same pairs, which start later in the sets than those above, so these scores are higher than in the first table of part 2.

| Written before the experiments | Result |
|---|---|
| H7. A network trained on several days beats the one trained on a single day, and with six days reaches a new linear decoder with 160 labelled trials. | Partly. Both hold in monkey M. In monkey C the gain of 0.03 has an interval of -0.00 to 0.06, and 0.839 does not quite reach 0.844. |

- On the stream the gain from 6 days is larger: from 0.67 to 0.76 in monkey C and from 0.82 to 0.90 in monkey M.
- With the trials of one day, 6 days gain 0.02 in both animals, and only in monkey M is the interval above zero. Much of the full gain in monkey M comes from having more trials.
- A network trained on 6 days drawn at random, some of them after the test day, scores 0.93 and 0.94. Nearness in time still matters.
- Leaving electrodes out in training was chosen on the development days for one day of training and not for several. On the test days it would have helped 6 days in monkey C (0.87 instead of 0.84). This is reported, not used.

### Weeks alone

![Mean R² by days since the labelled day, with and without self-recalibration, for two monkeys](figures/chains.png)

One day is labelled. On every later day the decoder labels the first trials with its own output, is fitted again on them and on the labelled day, and is scored on the rest.

| Network, difference in mean R² | Monkey C | Monkey M |
|---|---|---|
| Against the unchanged decoder, days 1 to 14 | 0.038 (0.026 to 0.050) | 0.016 (0.009 to 0.025) |
| Last day, against a network of four labelled days | 0.092 (0.036 to 0.152) | -0.027 (-0.042 to -0.015) |

| Written before the experiments | Result |
|---|---|
| H8. A decoder that recalibrates itself beats a fixed one in the first two weeks, and in at least one animal ends below a fixed one with many training days. | Holds for the network. Ridge regression gains nothing from its own labels. |
| H9. The score of a day can be predicted without labels (rank correlation at least 0.7), and asking for calibration only then saves half of the sessions for a loss of at most 0.05. | Does not hold. In monkey C the correlation is 0.90, but the rule loses 0.055. In monkey M the correlation is 0.40 and the rule never asks, losing 0.068. |

The alarm was fitted on the development days. In monkey C, calibrating every 14 days lost 0.049 and saved 81 % of the sessions, which is within the limit that the alarm misses.

## How to run

Python 3.11 or newer.

```
pip install -e ".[dev]"
python scripts/download.py       # fills data/cache with 65 sessions
pytest
python scripts/tune.py           # settings, from the development days only
python scripts/same_day.py
python scripts/drift.py
python scripts/tune_repairs.py
python scripts/tune_recurrent.py
python scripts/experiments.py
python scripts/what_drifts.py
python scripts/analyse.py
python scripts/figures.py
python scripts/report.py         # paper/report.pdf
python scripts/tune_part2.py
python scripts/causal.py
python scripts/timing_parts.py
python scripts/analyse_part2.py
python scripts/figures_part2.py
python scripts/tune_manydays.py
python scripts/many_days.py
python scripts/analyse_many.py
python scripts/figures_many.py
python scripts/chains.py tune
python scripts/chains.py run
python scripts/analyse_chains.py
python scripts/alarm.py
python scripts/repeat_rows.py chains
python scripts/repeat_rows.py    # computes random rows again
python scripts/repeat_rows.py many_days
python scripts/check_numbers.py  # README and report against results/
```

Part 1 takes about an hour on 4 CPU cores, part 2 so far about three hours. Set `OMP_NUM_THREADS=1`, so that the parallel processes do not compete for cores.

## Limits

- The analysis is offline. The animals did not see the output of these decoders, and in real use the brain adapts to the decoder.
- Part 1 has two animals and one task. Pairs of days share days, and the intervals are wide.
- The public files hold sorted units, so part of the drift comes from spike sorting.
- Seven sessions of monkey C record the cursor at a different scale. The cause is not confirmed and the correction is an estimate.
- Settings were chosen on one animal and on the primary motor cortex (M1) only, and some lie at the edge of their range.
- The unlabelled repairs of part 1 use more than 100 trials of the new day. Rescaling with fewer is tested in part 2, the other repairs are not.
- In part 2 the 1 to 50 first trials are rewarded ones, as everywhere in this study.
- Factor alignment is sensitive to rounding. A second run of the whole pipeline moved its scores slightly, without changing a conclusion.
- The published alignment methods are used in simple forms. Online stabilisers and adversarial alignment were not run.

## Report

[paper/report.pdf](paper/report.pdf), written in [Typst](paper/report.typ): question, related work, method, experiments, results with intervals, the hypotheses one by one and the limits.

## Data

Recordings from [DANDI 000688](https://doi.org/10.48324/dandi.000688/0.250122.1735) by Perich, Miller, Azabou and Dyer, under CC BY 4.0. They are read directly from the archive and are not copied into this repository. [`data/sessions.csv`](data/sessions.csv) lists the sessions. Its links lead to the draft files of this data set, which are newer than those of the cited version; the [log](docs/log.md) says what differs.

## License

[MIT](LICENSE) for the code. The recordings keep their own license.
