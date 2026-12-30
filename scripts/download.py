"""Fill data/cache with every session of the study, several in parallel."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from bcidrift.data import cache_path, read_recording, save
from bcidrift.sessions import RANDOM_TARGET_SETS, SETS, session_set


def fetch(session, attempts=3):
    path = cache_path(session)
    if path.exists():
        return "cached"
    for attempt in range(attempts):
        try:
            start = time.time()
            save(read_recording(session.url), path)
            return f"read in {time.time() - start:.0f} s"
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    every = [*SETS, *RANDOM_TARGET_SETS]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", help=f"any of {every}, default all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sessions = [s for name in args.sets or every for s in session_set(name)]
    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch, s): s for s in sessions}
        for done, job in enumerate(as_completed(jobs), 1):
            name = jobs[job].name
            error = job.exception()
            if error:
                failed.append(name)
            print(f"{done}/{len(sessions)} {name}: {error or job.result()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()
