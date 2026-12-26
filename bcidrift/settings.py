"""The decoder settings chosen on the development days by scripts/tune.py."""

import json

from bcidrift.decoders import Kalman, Ridge
from bcidrift.sessions import ROOT

SETTINGS_FILE = ROOT / "results" / "settings.json"
REPAIR_FILE = ROOT / "results" / "repair_settings.json"
RECURRENT_FILE = ROOT / "results" / "recurrent_settings.json"
DECODERS = {"ridge": Ridge, "kalman": Kalman}
LABELLED = [5, 10, 20, 40, 80, 160]  # labelled trials of a new day, fewer if it has fewer


def frozen_settings():
    return json.loads(SETTINGS_FILE.read_text())


def decoder(name):
    """A new, unfitted decoder with the frozen settings."""
    return DECODERS[name](**frozen_settings()[name])


def repair_settings():
    """The settings chosen on the development days by scripts/tune_repairs.py."""
    return json.loads(REPAIR_FILE.read_text())


def recurrent_settings():
    """The settings chosen on the development days by scripts/tune_recurrent.py."""
    return json.loads(RECURRENT_FILE.read_text())
