import numpy as np
import pytest
from helpers import simulate

from bcidrift.decoders import Kalman, Ridge, Scaler, trial_bins
from bcidrift.evaluate import score
from bcidrift.metrics import angle_error, r2
from bcidrift.trials import split

DECODERS = [Ridge(alpha=100), Kalman(lag=1), Kalman(lag=1, kinematics=False)]


@pytest.mark.parametrize("decoder", DECODERS)
def test_movement_is_decoded_from_simulated_spikes(decoder):
    recording, trials, _ = simulate()
    train, test = split(trials)
    result = score(decoder.fit(recording, train), recording, test)
    assert result["r2"] > 0.7
    assert result["angle_deg"] < 20


def test_known_tuning_is_recovered():
    recording, trials, preferred = simulate(n_trials=400)
    decoder = Kalman(lag=1, kinematics=False, sqrt=False).fit(recording, trials)
    found = np.arctan2(decoder.H[:, 1], decoder.H[:, 0])
    error = np.degrees(np.angle(np.exp(1j * (found - preferred))))
    assert np.median(np.abs(error)) < 5


def test_observation_model_fits_best_at_the_true_lag():
    recording, trials, _ = simulate(n_trials=200)
    noise = [np.trace(Kalman(lag=k, kinematics=False).fit(recording, trials).Q) for k in range(4)]
    assert int(np.argmin(noise)) == 1


@pytest.mark.parametrize("decoder", DECODERS)
def test_no_test_data_reaches_the_fit(decoder):
    recording, trials, _ = simulate()
    train, _ = split(trials)
    before = decoder.fit(recording, train).predict(recording, train)

    # Spoil everything that lies after the last training trial.
    spoiled, _, _ = simulate()
    spoiled.velocity[train[-1, 1] :] = 1000
    spoiled.counts[train[-1, 1] :] = 50
    after = decoder.fit(spoiled, train).predict(recording, train)
    assert np.array_equal(before, after)


@pytest.mark.parametrize("decoder", DECODERS)
def test_prediction_does_not_read_the_velocity(decoder):
    recording, trials, _ = simulate()
    train, test = split(trials)
    decoder.fit(recording, train)
    expected = decoder.predict(recording, test)
    recording.velocity[:] = np.nan
    assert np.array_equal(decoder.predict(recording, test), expected)


@pytest.mark.parametrize("decoder", DECODERS)
def test_prediction_is_causal(decoder):
    recording, trials, _ = simulate()
    train, test = split(trials)
    decoder.fit(recording, train)
    expected = decoder.predict(recording, test[:1])
    recording.counts[test[0, 1] :] = 50
    recording.counts[test[0, 0] + 10 :] = 50
    assert np.array_equal(decoder.predict(recording, test[:1])[:10], expected[:10])


def test_silent_electrode_does_not_blow_up():
    scaler = Scaler(sqrt=False, floor=0.1).fit(np.zeros((100, 1)))
    assert scaler(np.ones((1, 1)))[0, 0] == 10


def test_trial_bins():
    assert trial_bins(np.array([[1, 3], [7, 9]])).tolist() == [1, 2, 7, 8]


def test_metrics():
    true = np.array([[1.0, 0], [2, 0], [0, 1], [0, 2]])
    trials = np.array([[0, 2], [2, 4]])
    assert r2(true, true) == 1
    assert r2(true, np.tile(true.mean(axis=0), (4, 1))) == 0
    turned = true @ np.array([[0, 1], [-1, 0]])
    assert angle_error(true, turned, trials) == pytest.approx(90)
