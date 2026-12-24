"""Writing result tables."""

import csv

from bcidrift.sessions import ROOT

RESULTS = ROOT / "results"


def write_csv(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with open(RESULTS / name, newline="") as handle:
        return list(csv.DictReader(handle))
