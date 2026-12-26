# A Movement Decoder That Still Works Tomorrow

Repairing brain-computer interface decoders after the recordings drift.

A brain-computer interface reads movement intention from electrodes in motor cortex. A decoder fitted today fails within days, because the electrodes no longer hear the same neurons in the same way, and the user has to calibrate again. This project measures how much of the lost accuracy can be recovered without labelled data from the new day, and expresses the answer in a unit that matters to the user: calibration trials saved.

**Status:** in progress. Three of four milestones are finished: data and decoders, repairs, and the experiments. The report is still to be written. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md), and the lab log is [docs/log.md](docs/log.md).

## Main result

![R² by days between fitting and testing and by labelled trials of the new day, for two monkeys](figures/repairs.png)

Eight or more days after calibration, rescaling each electrode to the new day, without any labels, lifts a linear decoder in monkey C from a mean R² of -0.28 to 0.34. That is still less than a new decoder reaches with 5 labelled trials (0.50). In monkey M the same repair is worth 12 labelled trials (95 % interval 8 to 17). Aligning the population activity was not better than rescaling in either animal. A small recurrent network with rescaled electrodes did best without labels: 0.61 in monkey C and 0.83 in monkey M.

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

The recurrent network has an advantage that a real user may not give it: it starts at the go cue of each trial, so it can learn the usual time course of a reach.

## Hypotheses

| Written before the experiments | Result |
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

## Data

Recordings from [DANDI 000688](https://doi.org/10.48324/dandi.000688/0.250122.1735) by Perich, Miller, Azabou and Dyer, under CC BY 4.0. They are read directly from the archive and are not copied into this repository. [`data/sessions.csv`](data/sessions.csv) lists the sessions.

## How to run

Python 3.11 or newer.

```
pip install -e ".[dev]"
python scripts/download.py   # fills data/cache with 38 sessions
pytest
python scripts/tune.py       # settings, from the development days only
python scripts/same_day.py
python scripts/drift.py
python scripts/tune_repairs.py
python scripts/tune_recurrent.py
python scripts/experiments.py
python scripts/what_drifts.py
python scripts/analyse.py
python scripts/figures.py
```

The whole run takes about an hour on 4 CPU cores. Set `OMP_NUM_THREADS=1`, so that the parallel processes do not compete for cores.

## License

[MIT](LICENSE) for the code. The recordings keep their own license.
