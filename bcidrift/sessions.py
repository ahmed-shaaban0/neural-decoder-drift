"""The session list and the three sets of days used in the study."""

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION_LIST = ROOT / "data" / "sessions.csv"

# Set name: (monkey, first day, last day). All use the centre-out task.
SETS = {
    "main": ("C", "2016-09-09", "2016-10-21"),
    "second": ("M", "2015-05-11", "2015-06-26"),
    "dev": ("C", "2015-06-29", "2015-07-16"),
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
    subject, first, last = SETS[set_name]
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = [
        Session(r["subject"], r["task"], r["date"], r["url"])
        for r in rows
        if r["subject"] == subject and r["task"] == "CO" and first <= r["date"] <= last
    ]
    return sorted(chosen, key=lambda s: s.date)
