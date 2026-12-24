# A Movement Decoder That Still Works Tomorrow

Repairing brain-computer interface decoders after the recordings drift.

A brain-computer interface reads movement intention from electrodes in motor cortex. A decoder fitted today fails within days, because the electrodes no longer hear the same neurons in the same way, and the user has to calibrate again. This project measures how much of the lost accuracy can be recovered without labelled data from the new day, and expresses the answer in a unit that matters to the user: calibration trials saved.

**Status:** in progress. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md). Results are added here as the milestones are finished.

## Data

Recordings from [DANDI 000688](https://doi.org/10.48324/dandi.000688/0.250122.1735) by Perich, Miller, Azabou and Dyer, under CC BY 4.0. They are read directly from the archive and are not copied into this repository. [`data/sessions.csv`](data/sessions.csv) lists the sessions.

## How to run

Python 3.11 or newer.

```
pip install -e ".[dev]"
python scripts/download.py   # fills data/cache with 38 sessions
pytest
```

## License

[MIT](LICENSE) for the code. The recordings keep their own license.
