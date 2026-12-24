"""Fit and test each decoder within every session, writes results/same_day.csv."""

from common import write_csv

from bcidrift.evaluate import score
from bcidrift.sessions import SETS, session_set
from bcidrift.settings import DECODERS, decoder
from bcidrift.trials import load_day, split


def main():
    rows = []
    for set_name in SETS:
        for session in session_set(set_name):
            recording, trials = load_day(session)
            train, test = split(trials)
            for name in DECODERS:
                result = score(decoder(name).fit(recording, train), recording, test)
                rows.append(
                    {
                        "set": set_name,
                        "date": session.date,
                        "decoder": name,
                        "train_trials": len(train),
                        "test_trials": len(test),
                        "rescaled": int(recording.flagged),
                        "r2": round(result["r2"], 4),
                        "angle_deg": round(result["angle_deg"], 2),
                    }
                )
    write_csv("same_day.csv", rows)
    for set_name in SETS:
        for name in DECODERS:
            values = [r["r2"] for r in rows if r["set"] == set_name and r["decoder"] == name]
            print(
                f"{set_name:7s} {name:7s} R² {min(values):.2f} to {max(values):.2f}, "
                f"mean {sum(values) / len(values):.3f}"
            )


if __name__ == "__main__":
    main()
