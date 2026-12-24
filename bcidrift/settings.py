"""The decoder settings chosen on the development days by scripts/tune.py."""

import json

from bcidrift.decoders import Kalman, Ridge
from bcidrift.sessions import ROOT

SETTINGS_FILE = ROOT / "results" / "settings.json"
DECODERS = {"ridge": Ridge, "kalman": Kalman}


def frozen_settings():
    return json.loads(SETTINGS_FILE.read_text())


def decoder(name):
    """A new, unfitted decoder with the frozen settings."""
    return DECODERS[name](**frozen_settings()[name])
