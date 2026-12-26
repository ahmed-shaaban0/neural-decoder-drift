import numpy as np
from helpers import simulate

from bcidrift.evaluate import score
from bcidrift.recurrent import Recurrent, backward, forward, initial_weights
from bcidrift.trials import split


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    weights = {k: v.astype(np.float64) for k, v in initial_weights(5, 4, rng).items()}
    x = rng.standard_normal((6, 3, 5)).astype(np.float32)
    target = rng.standard_normal((6, 3, 2))

    def loss():
        out, _ = forward(weights, x)
        return 0.5 * np.sum((out - target) ** 2)

    out, cache = forward(weights, x)
    grads = backward(weights, x, cache, (out - target).astype(np.float32))
    for key, value in weights.items():
        index = tuple(rng.integers(n) for n in value.shape)
        kept = value[index]
        value[index] = kept + 1e-3
        above = loss()
        value[index] = kept - 1e-3
        below = loss()
        value[index] = kept
        assert np.isclose(grads[key][index], (above - below) / 2e-3, rtol=0.02, atol=2e-3), key


def test_the_network_learns_simulated_tuning():
    recording, trials, _ = simulate()
    train, test = split(trials)
    fitted = Recurrent(units=16, epochs=30).fit(recording, train)
    assert score(fitted, recording, test)["r2"] > 0.6
    expected = fitted.predict(recording, test)
    recording.velocity[:] = np.nan
    assert np.allclose(fitted.predict(recording, test), expected)
