"""A small recurrent network decoder (GRU, Cho et al., 2014) in NumPy.

The network reads the spikes of each trial bin by bin, starting `warmup` bins
before the go cue, and gives the velocity of every bin of the trial. It has the
same `fit` and `predict` as the other decoders.
"""

from dataclasses import dataclass

import numpy as np

from bcidrift.decoders import Scaler, trial_bins


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def initial_weights(n_inputs, units, rng):
    def normal(rows, columns):
        return (rng.standard_normal((rows, columns)) / np.sqrt(rows)).astype(np.float32)

    recurrent = np.linalg.qr(rng.standard_normal((units, units)))[0].astype(np.float32)
    return {
        "input": normal(n_inputs, 3 * units),  # gates z, r and the candidate
        "gates": normal(units, 2 * units),
        "recurrent": recurrent,
        "bias": np.zeros(3 * units, dtype=np.float32),
        "output": normal(units, 2),
        "offset": np.zeros(2, dtype=np.float32),
    }


def forward(weights, x):
    """Outputs (time, trials, 2) for inputs x (time, trials, inputs), and what
    the backward pass needs."""
    steps, trials, _ = x.shape
    units = len(weights["recurrent"])
    drive = x @ weights["input"] + weights["bias"]
    states = np.zeros((steps + 1, trials, units), dtype=np.float32)
    gates = np.zeros((steps, trials, 2 * units), dtype=np.float32)
    candidates = np.zeros((steps, trials, units), dtype=np.float32)
    for t in range(steps):
        h = states[t]
        gates[t] = _sigmoid(drive[t, :, : 2 * units] + h @ weights["gates"])
        z, r = gates[t, :, :units], gates[t, :, units:]
        candidates[t] = np.tanh(drive[t, :, 2 * units :] + (r * h) @ weights["recurrent"])
        states[t + 1] = h + z * (candidates[t] - h)
    out = states[1:] @ weights["output"] + weights["offset"]
    return out, (states, gates, candidates)


def backward(weights, x, cache, d_out):
    """Gradients of the loss, given its derivative with respect to the outputs."""
    states, gates, candidates = cache
    steps, trials, units = candidates.shape
    d_drive = np.zeros((steps, trials, 3 * units), dtype=np.float32)
    d_states = d_out @ weights["output"].T
    grads = {key: np.zeros_like(value) for key, value in weights.items()}
    later = np.zeros((trials, units), dtype=np.float32)
    for t in range(steps - 1, -1, -1):
        h = states[t]
        z, r = gates[t, :, :units], gates[t, :, units:]
        total = d_states[t] + later
        d_candidate = total * z * (1 - candidates[t] ** 2)
        d_reset = d_candidate @ weights["recurrent"].T
        d_z = total * (candidates[t] - h) * z * (1 - z)
        d_r = d_reset * h * r * (1 - r)
        d_gates = np.concatenate([d_z, d_r], axis=1)
        d_drive[t] = np.concatenate([d_gates, d_candidate], axis=1)
        grads["gates"] += h.T @ d_gates
        grads["recurrent"] += (r * h).T @ d_candidate
        later = total * (1 - z) + d_gates @ weights["gates"].T + d_reset * r
    grads["input"] = np.einsum("tbi,tbj->ij", x, d_drive, optimize=True)
    grads["bias"] = d_drive.sum(axis=(0, 1))
    grads["output"] = np.einsum("tbi,tbj->ij", states[1:], d_out, optimize=True)
    grads["offset"] = d_out.sum(axis=(0, 1))
    return grads


@dataclass
class Recurrent:
    units: int = 48
    epochs: int = 40
    rate: float = 0.01
    decay: float = 0.1  # weight decay
    dropout: float = 0.3  # share of the inputs silenced in training
    floor: float = 0.3
    batch: int = 16
    warmup: int = 8
    seed: int = 0
    drop_electrodes: float = 0.0  # share left out of a whole sequence in training

    def _sequences(self, counts, trials):
        """Inputs (time, trials, electrodes) padded at the end, and the length of
        each sequence with its warm-up."""
        starts = np.maximum(trials[:, 0] - self.warmup, 0)
        lengths = trials[:, 1] - starts
        x = np.zeros((lengths.max(), len(trials), counts.shape[1]), dtype=np.float32)
        for k, (start, (_, end)) in enumerate(zip(starts, trials, strict=True)):
            x[: end - start, k] = self.scaler(counts[start:end])
        return x, lengths

    def fit(self, recording, trials):
        rng = np.random.default_rng(self.seed)
        counts = recording.counts[trial_bins(trials)]
        self.scaler = Scaler(False, self.floor).fit(counts)
        velocity = recording.velocity[trial_bins(trials)].astype(np.float64)
        self.y_mean, self.y_spread = velocity.mean(axis=0), velocity.std()
        x, lengths = self._sequences(recording.counts, trials)
        target = np.zeros((len(x), len(trials), 2), dtype=np.float32)
        mask = np.zeros((len(x), len(trials), 1), dtype=np.float32)
        for k, (a, b) in enumerate(trials):
            part = slice(lengths[k] - (b - a), lengths[k])
            target[part, k] = (recording.velocity[a:b] - self.y_mean) / self.y_spread
            mask[part, k] = 1

        self._start(x.shape[2], rng)
        for epoch in range(self.epochs):
            order = rng.permutation(len(trials))
            for i in range(0, len(order), self.batch):
                chosen = order[i : i + self.batch]
                steps = lengths[chosen].max()
                part = slice(steps), chosen
                self._step(x[part], target[part], mask[part], epoch, rng)
        return self

    def _start(self, n_inputs, rng):
        self.weights = initial_weights(n_inputs, self.units, rng)
        self._first = {k: np.zeros_like(v) for k, v in self.weights.items()}
        self._second = {k: np.zeros_like(v) for k, v in self.weights.items()}
        self._steps = 0

    def _step(self, x, target, mask, epoch, rng):
        """One step of Adam with weight decay on a batch (time, sequences, values)."""
        rate = self.rate * 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))
        kept = rng.random(x.shape) >= self.dropout
        inputs = x * kept.astype(np.float32) / (1 - self.dropout)
        if self.drop_electrodes:
            # One draw per sequence and electrode, the same in all its bins.
            kept = rng.random(x.shape[1:]) >= self.drop_electrodes
            inputs = inputs * kept.astype(np.float32) / (1 - self.drop_electrodes)
        out, cache = forward(self.weights, inputs)
        d_out = mask * (out - target) / max(mask.sum(), 1)
        grads = backward(self.weights, inputs, cache, d_out.astype(np.float32))
        norm = np.sqrt(sum(float(np.sum(g**2)) for g in grads.values()))
        self._steps += 1
        for key, grad in grads.items():
            grad = grad * min(1.0, 1.0 / (norm + 1e-9))
            self._first[key] = 0.9 * self._first[key] + 0.1 * grad
            self._second[key] = 0.999 * self._second[key] + 0.001 * grad**2
            update = (self._first[key] / (1 - 0.9**self._steps)) / (
                np.sqrt(self._second[key] / (1 - 0.999**self._steps)) + 1e-8
            )
            if self.weights[key].ndim > 1:
                update = update + self.decay * self.weights[key]
            self.weights[key] -= np.float32(rate) * update

    def predict(self, recording, trials):
        x, lengths = self._sequences(recording.counts, trials)
        out, _ = forward(self.weights, x)
        decoded = [
            out[n - (b - a) : n, k]
            for k, (n, (a, b)) in enumerate(zip(lengths, trials, strict=True))
        ]
        return np.concatenate(decoded) * self.y_spread + self.y_mean
