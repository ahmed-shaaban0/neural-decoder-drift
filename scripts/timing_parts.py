"""Why the network loses on the stream: training, resets or rescaling?

Every combination of three parts, each with ("cue") or without ("stream") the
trial times: the windows the network was trained on, whether it is reset before
every go cue, and which bins the rescaling looks at. All ordered pairs of
different days, rescaled with all training trials. Writes
results/part2/timing_parts.csv (means over the seeds).
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from itertools import product

import numpy as np
from causal import RUNS, SEEDS, fit, settings_of
from common import RESULTS, write_csv

from bcidrift.chain import TIMINGS, open_day, reference, rescaled, scores
from bcidrift.sessions import session_set


def job(set_name, i):
    settings, sessions = settings_of(set_name), session_set(set_name)
    label = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:8]
    path = RESULTS / "cache" / f"parts_{set_name}_{i}_{label}.json"
    if path.exists():
        return json.loads(path.read_text())
    old = open_day(sessions[i])
    networks = {t: [fit(t, "recurrent", s, old, settings) for s in SEEDS] for t in TIMINGS}
    rows = []
    for later in sessions[i + 1 :]:
        new = open_day(later)
        for looked_at in TIMINGS:
            view = rescaled(
                looked_at, new, reference(looked_at, old), "all",
                settings[looked_at]["rescale"]["recurrent"],
            )  # fmt: skip
            for trained, run in product(TIMINGS, TIMINGS):
                r2 = [scores(run, network, view, new)["r2"] for network in networks[trained]]
                gap = date.fromisoformat(later.date) - date.fromisoformat(sessions[i].date)
                rows.append(
                    {
                        "set": set_name, "trained": trained, "run": run, "rescaled": looked_at,
                        "fit_date": sessions[i].date, "test_date": later.date,
                        "days": gap.days, "r2": round(float(np.mean(r2)), 4),
                    }
                )  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def main():
    jobs = [(s, i) for s in RUNS for i in range(len(session_set(s)) - 1)]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        running = [pool.submit(job, *args) for args in jobs]
        for done, future in enumerate(as_completed(running), 1):
            rows += future.result()
            print(f"{done}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: list(r.values())[:6])
    write_csv("part2/timing_parts.csv", rows)


if __name__ == "__main__":
    main()
