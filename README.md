# A Movement Decoder That Still Works Tomorrow

Repairing brain-computer interface decoders after the recordings drift.

A brain-computer interface reads movement intention from electrodes in motor cortex. A decoder fitted today fails within days, because the electrodes no longer hear the same neurons in the same way, and the user has to calibrate again. This project measures how much of the lost accuracy can be recovered without labelled data from the new day, and expresses the answer in a unit that matters to the user: calibration trials saved.

**Status:** in progress. The first of four milestones is finished: data, decoders and the loss of accuracy without any repair. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md), and the lab log is [docs/log.md](docs/log.md).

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
python scripts/figures.py
```

## License

[MIT](LICENSE) for the code. The recordings keep their own license.
