"""Read sessions from the archive, bin them and keep a small local cache.

Only spike times, cursor velocity and trial times are fetched, with range
requests, so the waveforms in the files are never downloaded.
"""

import os
from dataclasses import dataclass, fields

import numpy as np

from bcidrift.sessions import ROOT

BIN_S = 0.05
CACHE_DIR = ROOT / "data" / "cache"


@dataclass
class Recording:
    """One session in 50 ms bins. Bin k covers [k, k + 1) * BIN_S seconds."""

    counts: np.ndarray  # (bins, electrodes) spikes per bin, all units of an electrode added
    velocity: np.ndarray  # (bins, 2) mean cursor velocity in cm/s, NaN without samples
    electrodes: np.ndarray  # (electrodes,) labels
    go_cue: np.ndarray  # (trials,) seconds of the first one, NaN if the trial never got one
    stop: np.ndarray  # (trials,) seconds
    result: np.ndarray  # (trials,) R reward, A abort, F fail, I incomplete
    flagged: np.ndarray  # () True if the file's description carries a warning
    # Random-target task only, one column per target of a trial. None in the centre-out task.
    cues: np.ndarray | None = None  # (trials, targets) go cues in seconds
    targets: np.ndarray | None = None  # (trials, targets, 2) positions in cm


def bin_index(times):
    """Bin of each time. The small offset keeps samples on an edge in the later bin."""
    return np.floor(np.asarray(times) / BIN_S + 1e-6).astype(np.int64)


def bin_spikes(spike_times, spike_ends, unit_electrode, n_electrodes, n_bins):
    """Count spikes per bin and electrode.

    `spike_times` holds all units one after another and `spike_ends[i]` is the
    end of unit i in it, as in the NWB format.
    """
    electrode = np.repeat(unit_electrode, np.diff(spike_ends, prepend=0))
    bins = bin_index(spike_times)
    keep = (bins >= 0) & (bins < n_bins)
    flat = bins[keep] * n_electrodes + electrode[keep]
    counts = np.bincount(flat, minlength=n_bins * n_electrodes)
    return counts.reshape(n_bins, n_electrodes).astype(np.uint16)


def bin_mean(times, values, n_bins):
    """Mean of the samples in each bin, NaN for a bin without samples."""
    bins = bin_index(times)
    keep = (bins >= 0) & (bins < n_bins)
    number = np.bincount(bins[keep], minlength=n_bins)
    total = np.stack(
        [np.bincount(bins[keep], weights=v, minlength=n_bins) for v in values[keep].T], axis=1
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / number[:, None]).astype(np.float32)


def read_targets(trials):
    """Go cues and target positions of the random-target task."""
    cues = trials["go_cue_time_array"][:]
    axes = [
        [trials[f"target_{k}_{axis}_position"][:] for k in range(1, cues.shape[1] + 1)]
        for axis in "xy"
    ]
    return cues, np.array(axes, dtype=np.float64).transpose(2, 1, 0)


def read_recording(source):
    """Read an NWB file from a URL, a path or an open file object."""
    import h5py
    import remfile

    if isinstance(source, str) and source.startswith("http"):
        source = remfile.File(source)
    with h5py.File(source, "r") as nwb:
        cursor = nwb["processing/behavior/Velocity/cursor_vel"]
        times = cursor["timestamps"][:]
        velocity = cursor["data"][:]
        labels = nwb["general/extracellular_ephys/electrodes/label"].asstr()[:]
        units = nwb["units"]
        # Every unit must sit on exactly one electrode.
        n_units = len(units["spike_times_index"])
        if not np.array_equal(units["electrodes_index"][:], np.arange(1, n_units + 1)):
            raise ValueError("expected one electrode per unit")
        n_bins = int(bin_index(times[-1])) + 1
        trials = nwb["intervals/trials"]
        cues = targets = None
        if "go_cue_time_array" in trials:
            cues, targets = read_targets(trials)
        return Recording(
            counts=bin_spikes(
                units["spike_times"][:],
                units["spike_times_index"][:].astype(np.int64),
                units["electrodes"][:],
                len(labels),
                n_bins,
            ),
            velocity=bin_mean(times, velocity, n_bins),
            electrodes=labels.astype(str),
            go_cue=trials["go_cue_time"][:] if cues is None else cues[:, 0],
            stop=trials["stop_time"][:],
            result=trials["result"].asstr()[:].astype(str),
            flagged=np.array("Warning" in nwb["session_description"].asstr()[()]),
            cues=cues,
            targets=targets,
        )


def cache_path(session, cache_dir=CACHE_DIR):
    return cache_dir / f"{session.name}.npz"


def save(recording, path):
    """Write atomically, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part.npz")
    arrays = {f.name: getattr(recording, f.name) for f in fields(Recording)}
    np.savez_compressed(partial, **{k: v for k, v in arrays.items() if v is not None})
    os.replace(partial, path)


def load(session, cache_dir=CACHE_DIR):
    """Load a cached session. Fill the cache with scripts/download.py first."""
    path = cache_path(session, cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is not cached, run: python scripts/download.py")
    with np.load(path) as stored:
        return Recording(**{f.name: stored[f.name] for f in fields(Recording) if f.name in stored})
