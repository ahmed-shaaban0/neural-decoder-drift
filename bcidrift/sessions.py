"""The session list and the sets of days used in the study."""

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION_LIST = ROOT / "data" / "sessions.csv"

# Set name: (monkey, first day, last day), centre-out task.
SETS = {
    "main": ("C", "2016-09-09", "2016-10-21"),
    "second": ("M", "2015-05-11", "2015-06-26"),
    "dev": ("C", "2015-06-29", "2015-07-16"),
}

# The same for the random-target task. Settings come from rt_dev only.
RANDOM_TARGET_SETS = {
    "rt_c": ("C", "2013-10-09", "2013-12-18"),
    "rt_m": ("M", "2014-01-14", "2014-02-24"),
    "rt_t": ("T", "2013-08-20", "2013-09-10"),
    "rt_dev": ("C", "2015-03-16", "2015-03-20"),
}


@dataclass(frozen=True)
class Session:
    subject: str
    task: str
    date: str
    url: str

    @property
    def name(self):
        return f"{self.subject}_{self.task}_{self.date}"


def session_set(set_name, path=SESSION_LIST):
    """Sessions of one set, ordered by date."""
    task = "CO" if set_name in SETS else "RT"
    subject, first, last = (SETS | RANDOM_TARGET_SETS)[set_name]
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = [
        Session(r["subject"], r["task"], r["date"], r["url"])
        for r in rows
        if r["subject"] == subject and r["task"] == task and first <= r["date"] <= last
    ]
    return sorted(chosen, key=lambda s: s.date)
