import h5py
import numpy as np
from helpers import simulate

from bcidrift.data import bin_mean, bin_spikes, load, read_recording, save
from bcidrift.sessions import session_set
from bcidrift.trials import REACH_CM, correct_scale, reach_distance, select_trials, split


def test_spikes_of_one_electrode_are_added_up():
    spike_times = np.array([0.01, 0.07, 0.02, 0.05, 9.0])
    counts = bin_spikes(spike_times, np.array([2, 4, 5]), np.array([1, 1, 0]), 2, 2)
    # Units 0 and 1 share electrode 1. The spike at 9 s lies outside the recording.
    assert counts.tolist() == [[0, 2], [0, 2]]


def test_bin_mean_keeps_edge_samples_in_the_later_bin():
    times = np.arange(10) * 0.01
    means = bin_mean(times, np.stack([times, times], axis=1), 3)
    assert np.allclose(means[:2, 0], [0.02, 0.07])
    assert np.isnan(means[2]).all()


def write_nwb(path, targets=False):
    with h5py.File(path, "w") as nwb:
        cursor = nwb.create_group("processing/behavior/Velocity/cursor_vel")
        cursor["timestamps"] = np.arange(1, 100) * 0.01
        cursor["data"] = np.ones((99, 2))
        nwb["general/extracellular_ephys/electrodes/label"] = np.array([b"a", b"b"])
        nwb["units/spike_times"] = np.array([0.01, 0.51, 0.52])
        nwb["units/spike_times_index"] = np.array([1, 3], dtype=np.uint8)
        nwb["units/electrodes"] = np.array([1, 0])
        nwb["units/electrodes_index"] = np.array([1, 2], dtype=np.uint8)
        if targets:
            nwb["intervals/trials/go_cue_time_array"] = np.array([[0.1, 0.3], [0.7, np.nan]])
            for k in (1, 2):
                nwb[f"intervals/trials/target_{k}_x_position"] = np.array([k, 10 + k])
                nwb[f"intervals/trials/target_{k}_y_position"] = np.array([-k, -10 - k])
        else:
            nwb["intervals/trials/go_cue_time"] = np.array([0.1, np.nan])
        nwb["intervals/trials/stop_time"] = np.array([0.6, 0.9])
        nwb["intervals/trials/result"] = np.array([b"R", b"A"])
        nwb["session_description"] = "reaching task"


def test_read_save_and_load(tmp_path):
    write_nwb(tmp_path / "toy.nwb")
    recording = read_recording(tmp_path / "toy.nwb")
    assert recording.counts.shape == (20, 2)
    assert recording.counts[0].tolist() == [0, 1]
    assert recording.counts[10].tolist() == [2, 0]
    assert not recording.flagged
    session = session_set("main")[0]
    save(recording, tmp_path / f"{session.name}.npz")
    again = load(session, tmp_path)
    assert np.array_equal(again.counts, recording.counts)
    assert list(again.result) == ["R", "A"]


def test_random_target_session(tmp_path):
    write_nwb(tmp_path / "toy.nwb", targets=True)
    session = session_set("rt_c")[0]
    save(read_recording(tmp_path / "toy.nwb"), tmp_path / f"{session.name}.npz")
    recording = load(session, tmp_path)
    assert recording.go_cue.tolist() == [0.1, 0.7]
    assert recording.targets.tolist() == [[[1, -1], [2, -2]], [[11, -11], [12, -12]]]
    recording.result[:] = "R"
    # The second trial misses the go cue of its second target.
    assert select_trials(recording).tolist() == [[2, 12]]


def test_only_rewarded_and_plausible_trials_are_used():
    recording, trials, _ = simulate(n_trials=6)
    recording.result[0] = "A"
    recording.go_cue[1] = np.nan
    recording.velocity[trials[2, 0] + 3] = [500, 0]
    recording.velocity[trials[3, 0] + 3] = np.nan
    assert select_trials(recording).tolist() == trials[4:].tolist()


def test_split_is_in_time_order_without_overlap():
    _, trials, _ = simulate(n_trials=20)
    train, test = split(trials)
    assert len(train) == 14 and len(test) == 6
    assert train[-1, 1] <= test[0, 0]


def test_scale_correction_uses_training_trials_only():
    recording, trials, _ = simulate(n_trials=20)
    recording.velocity *= 0.5
    assert correct_scale(recording, trials) is recording
    recording.flagged = np.array(True)
    fixed = correct_scale(recording, trials)
    assert np.isclose(reach_distance(fixed, trials), REACH_CM, rtol=1e-4)
    for a, b in split(trials)[1]:
        recording.velocity[a:b] *= 3
    assert np.array_equal(
        correct_scale(recording, trials).velocity[: trials[13, 1]],
        fixed.velocity[: trials[13, 1]],
    )


def test_session_sets():
    assert [len(session_set(n)) for n in ("main", "second", "dev")] == [14, 11, 13]
    names = ("rt_c", "rt_m", "rt_t", "rt_dev")
    assert [len(session_set(n)) for n in names] == [11, 6, 6, 4]
    assert not {s.name for s in session_set("rt_c")} & {s.name for s in session_set("rt_dev")}
