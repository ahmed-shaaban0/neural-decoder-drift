import numpy as np
from helpers import simulate

from bcidrift import repairs
from bcidrift.decoders import Ridge, trial_bins
from bcidrift.factors import fit_factors, procrustes, stable_electrodes
from bcidrift.trials import split


def two_days():
    old, trials, _ = simulate(seed=0)
    new, _, _ = simulate(seed=1)
    return old, trials, new


def test_factor_analysis_recovers_a_known_model():
    rng = np.random.default_rng(0)
    loadings = rng.normal(size=(20, 3))
    noise = rng.uniform(0.2, 0.5, 20)
    activity = rng.normal(size=(20000, 3)) @ loadings.T + rng.normal(size=(20000, 20)) * np.sqrt(
        noise
    )
    model = fit_factors(activity, 3, iterations=1000)
    assert np.allclose(
        model.loadings @ model.loadings.T, loadings @ loadings.T, rtol=0.1, atol=0.15
    )
    assert np.allclose(model.noise, noise, atol=0.05)


def test_stable_electrodes_leave_out_the_changed_ones():
    rng = np.random.default_rng(0)
    old = rng.normal(size=(30, 4))
    turn = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    new = old @ turn.T
    new[:6] = rng.normal(size=(6, 4))
    chosen = stable_electrodes(old, new, 0.8)
    assert chosen.tolist() == list(range(6, 30))
    assert np.allclose(procrustes(new[chosen], old[chosen]), turn)


def test_rescaling_undoes_gain_and_offset():
    old, trials, _ = simulate()
    new, _, _ = simulate()
    rng = np.random.default_rng(3)
    new.counts = old.counts * rng.uniform(0.5, 2, 40) + rng.uniform(0, 3, 40)
    _, view = repairs.rescale(old, trials, new, trials, floor=0.01)
    assert np.allclose(view.counts, old.counts)


def test_coral_gives_the_new_day_the_covariance_of_the_old():
    old, trials, new = two_days()
    _, view = repairs.coral(old, trials, new, trials, ridge=1e-9)
    bins = trial_bins(trials)
    assert np.allclose(np.cov(view.counts[bins].T), np.cov(old.counts[bins].T.astype(float)))
    assert np.allclose(view.counts[bins].mean(axis=0), old.counts[bins].mean(axis=0))


def test_replaced_electrodes_are_found_without_labels():
    old, trials, new = two_days()
    other, _, _ = simulate(seed=1, tuning_seed=7)
    bad = [3, 11, 27, 35]
    new.counts[:, bad] = other.counts[:, bad]
    bins = trial_bins(trials)
    for score in ("profile", "difference"):
        found = repairs.changed_electrodes(
            old.counts[bins].astype(float), new.counts[bins].astype(float), 0.1, score
        )
        assert sorted(found) == bad


def test_repairs_do_not_read_velocity_or_test_trials():
    settings = {
        "rescale": {"floor": 0.1},
        "coral": {"ridge": 0.1},
        "factors": {"n_factors": 4, "stable": 0.8},
        "drop": {"fraction": 0.1, "score": "profile", "floor": 0.1},
    }
    for name, chosen in settings.items():
        old, trials, new = two_days()
        train, test = split(trials)
        first, view = repairs.VIEWS[name](old, train, new, train, **chosen)
        expected = Ridge(sqrt=False).fit(first, train).predict(view, test)

        new.velocity[:] = np.nan
        old.velocity[train[-1, 1] :] = 1000
        old.counts[train[-1, 1] :] = 9
        # Test spikes change the new view only at the test bins themselves.
        again, changed = repairs.VIEWS[name](old, train, new, train, **chosen)
        assert np.allclose(Ridge(sqrt=False).fit(again, train).predict(changed, test), expected), (
            name
        )


def test_a_strong_prior_keeps_the_old_decoder_and_a_weak_one_does_not():
    from bcidrift.decoders import Kalman

    old, trials, _ = simulate()
    new, _, _ = simulate(seed=1, tuning_seed=7)
    train, test = split(trials)
    for make in (lambda: Ridge(alpha=10), lambda: Kalman(lag=1, shrink=0.3)):
        prior = make().fit(old, train)
        fresh = make().fit(new, train).predict(new, test)
        strong = make().fit(new, train[:5], prior, 1e9)
        weak = make().fit(new, train, prior, 1e-9)
        old_weights = prior.weights if hasattr(prior, "weights") else prior.H
        weights = strong.weights if hasattr(strong, "weights") else strong.H
        assert np.allclose(weights, old_weights, atol=1e-3)
        assert np.mean((weak.predict(new, test) - fresh) ** 2) < 4
