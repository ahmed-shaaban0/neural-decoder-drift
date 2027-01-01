"""Check every number in README.md and paper/report.typ against the result files.

The README holds its numbers as text. Every sentence or table row with a result
is rebuilt here from results/ and must be found in it. The report takes its
results from results/ when it is compiled (paper/results.typ), so its source may
only hold numbers that describe the method. In both files, a number that none of
the phrases below accounts for is an error. Statements made in words, such as
"about a third", are tested as well.
"""

import json
import re
from datetime import date

from analyse import DRAWS, GROUPS
from common import RESULTS, read_csv

from bcidrift.data import BIN_S
from bcidrift.decoders import Ridge
from bcidrift.recurrent import Recurrent
from bcidrift.sessions import RANDOM_TARGET_SETS, ROOT, SETS, session_set
from bcidrift.settings import LABELLED
from bcidrift.trials import MAX_SPEED, REACH_CM, TRAIN_FRACTION

MONKEYS = ("main", "second")  # monkey C, monkey M
# Calls in the report that fetch a result, and layout settings. Their digits are not text.
LOOKUPS = ("r2", "r2i", "angle", "worth", "worth-range", "diff", "diffi", "drift", "same-day")
ELECTRODES = (96, 192)  # development sessions and the other sets, as read from the files


def one(name, **wanted):
    """The only row of a result file with all the wanted values."""
    rows = [r for r in read_csv(name) if all(r[k] == str(v) for k, v in wanted.items())]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows in {name} for {wanted}")
    return rows[0]


def r2(set_name, method, days="8+", decoder="ridge", labelled=0, control="none", rescaled=1):
    row = one(
        "summary.csv", set=set_name, method=method, days=days, decoder=decoder,
        labelled=labelled, control=control, rescaled=rescaled,
    )  # fmt: skip
    return float(row["r2"])


def worth(set_name, method, days="8+", labelled=0):
    return one(
        "worth.csv", set=set_name, method=method, days=days, labelled=labelled,
        decoder="ridge", rescaled=1,
    )  # fmt: skip


def difference(set_name, comparison, days="8+"):
    row = one("differences.csv", set=set_name, comparison=comparison, days=days, decoder="ridge")
    return float(row["difference"]), float(row["low"]), float(row["high"])


def drift(set_name, measure, column):
    return float(one("drift_relation.csv", set=set_name, measure=measure)[column])


def curve(set_name, low, high, decoder, column="r2"):
    row = one(
        "drift_summary.csv", set=set_name, rescaled=1, decoder=decoder,
        min_days=low, max_days=high,
    )  # fmt: skip
    return float(row[column])


def same_day(set_name, decoder):
    """Mean over the days of a set."""
    if decoder == "recurrent":
        values = [
            float(r["r2"])
            for r in read_csv("pairs.csv")
            if (r["set"], r["rescaled"], r["control"], r["decoder"], r["method"], r["days"])
            == (set_name, "1", "none", decoder, "nothing", "0")
        ]
    else:
        values = [
            float(r["r2"])
            for r in read_csv("same_day.csv")
            if (r["set"], r["decoder"]) == (set_name, decoder)
        ]
    return sum(values) / len(values)


def check_words():
    """What the two texts say in words about the results."""
    trials = [int(r["train_trials"]) for r in read_csv("same_day.csv") if r["set"] in MONKEYS]
    assert min(trials) > 100, "more than 100 unlabelled trials"
    flagged = [
        r for r in read_csv("same_day.csv") if r["decoder"] == "ridge" and r["set"] == "main"
    ]
    assert sum(int(r["rescaled"]) for r in flagged) == 7, "seven flagged sessions"
    for s in MONKEYS:
        for days in ("1-7", "8+"):
            assert r2(s, "rescale", days) > r2(s, "nothing", days)
            for method in ("coral", "factors"):
                assert difference(s, f"{method} - rescale", days)[0] < 0.015, "H2"
        for method in ("coral", "factors"):
            assert difference(s, f"growth of {method} - rescale", "29+ minus 1-7")[1] <= 0, "H2"
        others = ("rescale", "coral", "factors", "self_training")
        assert r2(s, "drop") >= max(r2(s, m) for m in others), "dropping does best"
        for method in ("rescale", "coral", "factors", "drop"):
            assert r2(s, method, control="shuffled") <= 0, "shuffled electrodes"
        network = [r2(s, m, decoder="recurrent") for m in ("rescale", "coral")]
        assert abs(network[0] - network[1]) < 0.01, "network: both repairs about the same"
        assert drift(s, "named minus other direction change", "1+") > 0, "H4"
    assert difference("second", "factors - rescale")[2] < 0, "factors lose in monkey M"
    assert all(worth("main", m)["worth"] == "<5" for m in (*others, "drop"))
    assert r2("second", "rescale", decoder="recurrent") > r2("second", "new", labelled=160)

    # H3: where the prior helps and where not.
    for n in (5, 10, 20, 40):
        comparison = f"prior - new, {n} trials"
        assert difference("main", comparison, "1-7")[1] > 0
        assert difference("second", comparison, "1-7")[0] > 0
        assert difference("second", comparison)[0] > 0
    assert all(difference("main", f"prior - new, {n} trials")[0] <= 0 for n in (5, 10))
    assert all(difference("main", f"prior - new, {n} trials")[0] < 0.01 for n in (40, 80, 160))

    # What drifts, and the drift without repair.
    assert 0.3 <= drift("main", "silent_on_one_day", "1+") <= 0.4, "about a third"
    assert drift("second", "silent_on_one_day", "1+") > 0.5, "more than half"
    lost = 1 - curve("main", 1, 3, "ridge") / curve("main", 0, 0, "ridge")
    assert 0.4 <= lost <= 0.6, "about half of the accuracy within three days"
    assert all(curve("main", a, b, "ridge") < 0.05 for a, b in ((8, 14), (15, 28), (29, 60)))


def readme_phrases():
    c, m = MONKEYS
    twelve = worth(m, "rescale")
    phrases = [
        "Eight or more days after calibration",
        f"from a mean R² of {r2(c, 'nothing'):.2f} to {r2(c, 'rescale'):.2f}",
        f"a new decoder reaches with 5 labelled trials ({r2(c, 'new', labelled=5):.2f})",
        f"worth {twelve['worth']} labelled trials (95 % interval {twelve['worth_low']} to "
        f"{twelve['worth_high']})",
        f"it reaches {r2(c, 'rescale', decoder='recurrent'):.2f} in monkey C and "
        f"{r2(m, 'rescale', decoder='recurrent'):.2f} in monkey M",
        "score of 8 days or more",
        "| C, 1 to 7 days | C, 8 or more | C, worth | M, 1 to 7 days | M, 8 or more |",
    ]

    def row(name, method, decoder="ridge", labelled=0, with_worth=True):
        cells = [name]
        for s in MONKEYS:
            cells += [f"{r2(s, method, d, decoder, labelled):.2f}" for d in ("1-7", "8+")]
            cells.append(worth(s, method, labelled=labelled)["worth"] if with_worth else "")
        return "|" + "|".join(f" {x} " if x else " " for x in cells) + "|"

    phrases += [
        row(name, method)
        for name, method in (
            ("No repair", "nothing"),
            ("Rescaling per electrode", "rescale"),
            ("Covariance alignment", "coral"),
            ("Factor alignment", "factors"),
            ("Self-training", "self_training"),
            ("Dropping changed electrodes, then rescaling", "drop"),
        )
    ]
    phrases += [
        row("Recurrent network, no repair", "nothing", "recurrent", with_worth=False),
        row("Recurrent network, rescaled", "rescale", "recurrent", with_worth=False),
        row("New decoder, 5 trials", "new", labelled=5, with_worth=False),
        row("New decoder, 20 trials", "new", labelled=20, with_worth=False),
        row("Old decoder as prior, 20 trials", "prior", labelled=20),
        f"first {TRAIN_FRACTION:.0%} of the trials".replace("%", " %"),
        "more than 100 trials",
        f"chosen on {len(session_set('dev'))} other days",
        # Hypotheses.
        "fewer than 10 labelled trials",
        f"(under 5), not in monkey M ({twelve['worth']}, interval {twelve['worth_low']} to "
        f"{twelve['worth_high']})",
        "at most about 0.01",
        "up to about 40 trials",
        f"Dropping them gains {difference(c, 'drop - rescale')[0]:.2f} in monkey C and about "
        f"{difference(m, 'drop - rescale')[0]:.2f} in monkey M",
        # What drifts.
        f"from {drift(c, 'direction_change_deg', '1-7'):.0f} degrees within a week to "
        f"{drift(c, 'direction_change_deg', '29+'):.0f} degrees after a month",
        # Without repair.
        f"first {TRAIN_FRACTION * 100:.0f} % of the trials of one day",
        f"last {100 - TRAIN_FRACTION * 100:.0f} %",
        "of the 14 sessions of monkey C",
        # How it works, how to run, limits.
        f"{BIN_S * 1000:.0f} ms bins",
        f"{Ridge().history * BIN_S * 1000:.0f} ms of history",
        "Intervals are 95 %",
        "Python 3.11 or newer",
        f"with {sum(len(session_set(name)) for name in [*SETS, *RANDOM_TARGET_SETS])} sessions",
        "on 4 CPU cores",
        "OMP_NUM_THREADS=1",
        "(M1) only",
        "DANDI 000688",
        "CC BY 4.0",
    ]
    for low, high, name in (
        (0, 0, "same day"),
        (1, 3, "1 to 3"),
        (8, 14, "8 to 14"),
        (29, 60, "29 or more"),
    ):
        values = [curve(s, low, high, d) for s in MONKEYS for d in ("ridge", "kalman")]
        phrases.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    return phrases


PART_TWO = {
    "main": "C, centre-out",
    "second": "M, centre-out",
    "rt_c": "C, random targets",
    "rt_m": "M, random targets",
    "rt_t": "T, random targets",
}


def percent(row, key="share"):
    return f"{100 * float(row[key]):.0f}"


def part_two_phrases():
    def few(set_name, estimate, decoder="ridge"):
        return one("part2/few_trials.csv", set=set_name, timing="cue", decoder=decoder,
                   estimate=estimate, days="8+")  # fmt: skip

    def score(set_name, timing, decoder, estimate="all", days="8+"):
        return float(one("part2/summary.csv", set=set_name, timing=timing, decoder=decoder,
                         estimate=estimate, days=days)["r2"])  # fmt: skip

    def kept(set_name):
        return one("part2/timing.csv", set=set_name, against="ridge", days="8+", estimate="all")

    def trials_only(set_name):
        return one("part2/parts_summary.csv", set=set_name, trained="stream", run="stream",
                   rescaled="cue")  # fmt: skip

    phrases = []
    for s, name in PART_TWO.items():
        cells = [name, f"{percent(few(s, '20'))} %", f"{percent(few(s, 'running'))} %"]
        cells += [
            f"{score(s, t, d):.2f}" for t in ("cue", "stream") for d in ("ridge", "recurrent")
        ]
        phrases.append("| " + " | ".join([*cells, f"{percent(kept(s))} %"]) + " |")
        # What the text says in words.
        assert float(few(s, "running")["share"]) >= 0.9, "H5, running estimate"
        assert (float(few(s, "20")["share"]) >= 0.9) == (s != "second"), "H5, 20 trials"
        assert (float(kept(s)["share"]) > 0.5) == s.startswith("rt"), "H6"
        same = [score(s, t, "recurrent", "nothing", "0") for t in ("cue", "stream")]
        assert abs(same[0] - same[1]) < 0.02, "same day: the stream costs nothing"
        if s.startswith("rt"):
            assert score(s, "cue", "recurrent") - score(s, "stream", "recurrent") < 0.025
    settings = json.loads((RESULTS / "part2" / "settings.json").read_text())
    (history,) = {t["ridge"]["history"] for task in settings.values() for t in task.values()}
    m = few("second", "20")
    return phrases + [
        "Part 2, first results",
        "## Part 2",
        "for 8 days or more after fitting",
        "Gain with 20 trials",
        "at least 90 % of the gain",
        f"reads {history * BIN_S * 1000:.0f} ms of history",
        f"({percent(m)} %, interval {percent(m, 'share_low')} to {percent(m, 'share_high')})",
        f"The network needs more: {percent(few('main', '20', 'recurrent'))} % in the centre-out",
        f"keeps {percent(kept('main'))} % (monkey C) and {percent(kept('second'))} % (monkey M)",
        f"keeps {percent(trials_only('main'))} % and {percent(trials_only('second'))} % of its",
        "the more than 100 unlabelled trials",
        f"it keeps {min(int(percent(kept(s))) for s in PART_TWO if s.startswith('rt'))} % or more",
        "from part 1", "aids of part 1", "[part 2]", "of part 1 use more than", "tested in part 2",
        "In part 2 the 1 to 50 first trials", "Part 1 takes", "part 2 so far", "Part 1 has",
    ]  # fmt: skip


def many_days_phrases():
    def h7(set_name):
        return one("part2/h7.csv", set=set_name)

    def summary(set_name, training, k, dropped, timing="cue", decoder="recurrent"):
        estimate = "nothing" if training == "new_day" else "all"
        return one("part2/many_summary.csv", set=set_name, timing=timing, decoder=decoder,
                   training=training, k=str(k), dropped=str(dropped), estimate=estimate,
                   days="8+")  # fmt: skip

    def r2_of(*args, **more):
        return float(summary(*args, **more)["r2"])

    def spread(set_name):
        return one("part2/many_differences.csv", set=set_name, timing="cue", estimate="all",
                   of="as many trials, most days", days="8+")  # fmt: skip

    chosen = json.loads((RESULTS / "part2" / "manydays_settings.json").read_text())["recurrent"]
    one_drop, many_drop = (chosen[k]["drop_electrodes"] for k in ("1", "4"))
    assert one_drop > 0 and many_drop == 0, "electrodes are left out for one day only"
    phrases = []
    for s in ("main", "second", "rt_c"):
        same = "" if s == "rt_c" else f"{r2_of(s, 'same_count', 6, one_drop):.2f}"
        six = summary(s, "latest", 6, many_drop)
        cells = [
            PART_TWO[s], six["pairs"], f"{r2_of(s, 'latest', 1, one_drop):.2f}",
            f"{float(six['r2']):.2f}", same,
            f"{r2_of(s, 'latest', 6, 0.0, decoder='ridge'):.2f}",
            f"{r2_of(s, 'new_day', 0, 0.0, decoder='ridge'):.2f}",
        ]  # fmt: skip
        phrases.append("| " + " | ".join(cells).replace("|  |", "| |") + " |")
    c, m = h7("main"), h7("second")
    assert (c["beats"], c["reaches"], m["beats"], m["reaches"]) == ("False",) * 2 + ("True",) * 2
    assert float(spread("main")["difference_low"]) < 0 < float(spread("second")["difference_low"])
    stream = [
        f"from {r2_of(s, 'latest', 1, one_drop, 'stream'):.2f} to "
        f"{r2_of(s, 'latest', 6, many_drop, 'stream'):.2f} in monkey"
        for s in ("main", "second")
    ]
    drawn = [r2_of(s, "random", 6, many_drop) for s in ("main", "second")]
    assert (
        f"{float(spread('main')['difference']):.2f}"
        == f"{float(spread('second')['difference']):.2f}"
    )
    return phrases + [
        f"In monkey C the gain of {float(c['gain']):.2f} has an interval of "
        f"{float(c['gain_low']):.2f} to {float(c['gain_high']):.2f}, and "
        f"{float(c['most_days']):.3f} does not quite reach {float(c['new_ridge']):.3f}",
        *stream,
        f"6 days gain {float(spread('main')['difference']):.2f} in both animals",
        f"scores {drawn[0]:.2f} and {drawn[1]:.2f}",
        f"({r2_of('main', 'latest', 6, 0.2):.2f} instead of {float(c['most_days']):.2f})",
        "1, 2, 4 or 6 days", "up to 160 labelled trials", "scored 8 days or more",
        "| 8 days or more | Pairs | Network, 1 day | Network, 6 days | 6 days, trials of one | "
        "Ridge, 6 days |",
        "spread over the 6 days", "table of part 2", "H7.", "with six days",
        "with 160 labelled trials", "gain from 6 days", "6 days gain",
        "trained on 6 days drawn", "helped 6 days",
    ]  # fmt: skip


def report_phrases():
    """Numbers of the report that do not come from a lookup: the method."""
    main, second, dev = (session_set(name) for name in ("main", "second", "dev"))

    def day(session, year=False):
        d = date.fromisoformat(session.date)
        return f"{d.day} {d:%B}" + (f" {d.year}" if year else "")

    seeds = json.loads((RESULTS / "pairs_info.json").read_text())["recurrent_seeds"]
    counts = ", ".join(str(n) for n in LABELLED[:-1])
    train = f"{TRAIN_FRACTION * 100:.0f}~%"
    test = f"{100 - TRAIN_FRACTION * 100:.0f}~%"
    phrases = [
        "fewer than 10 labelled trials",
        "up to about 40 trials",
        "DANDI set 000688",
        "(M1)",
        f"{len(main)} sessions of monkey C from {day(main[0])} to {day(main[-1], True)}",
        f"{len(second)} sessions of monkey M from {day(second[0])} to {day(second[-1], True)}",
        f"{len(dev)} other sessions of monkey C from June and July 2015",
        f"the {ELECTRODES[0]} electrodes of M1, the other sets {ELECTRODES[1]}",
        f"{BIN_S * 1000:.0f} ms bins",
        f"above {MAX_SPEED:.0f} cm/s",
        f"is {REACH_CM} cm",
        f"maps {Ridge().history * BIN_S * 1000:.0f} ms",
        f"from {Recurrent().warmup * BIN_S * 1000:.0f} ms before the go cue",
        f"mean of {len(seeds)} seeds",
        f"first {train}",
        f"last {test}",
        f"on {counts} and up to {LABELLED[-1]} labelled trials",
        "95~%",
        f"with {DRAWS} draws",
        "(chance is 90)",
        "as much as 5 labelled trials",
        "about 0.01",
        "with 5 or 10 trials",
        "from 40 trials on its gain is below 0.01",
        "more than 100 trials",
        '"\\<5"',
    ]
    phrases += ["5 trials, 1 to 7"] + [f"{n} trials, 8 or more" for n in (5, 20, 40)]
    phrases += [f'"prior - new, {n} trials"' for n in (5, 20, 40)]
    for low, high in (GROUPS["1-7"], GROUPS["29+"]):
        phrases.append(f"{low} to {high} days" if high < 60 else f"{low} days or more")
    phrases += ["rescaling, 1 to 7 days", "rescaling, 8 or more", "8 or more days"]
    return phrases


def chain_phrases():
    """The section on weeks alone."""
    network = {}
    for comparison in ("first_two_weeks", "last_day"):
        cells = []
        for s in MONKEYS:
            row = one("part2/h8.csv", set=s, decoder="recurrent", comparison=comparison)
            d, low, high = (float(row[k]) for k in ("difference", "low", "high"))
            cells.append(f"{d:.3f} ({low:.3f} to {high:.3f})")
        network[comparison] = " | ".join(cells)

    def alarm(s):
        found = one("part2/alarm_summary.csv", set=s, predictor="predictor")
        rule = one("part2/alarm_rules.csv", set=s, rule="alarm")
        return float(found["spearman"]), float(rule["lost"])

    every = one("part2/alarm_rules.csv", set="main", rule="every", limit=14)
    return [
        f"days 1 to 14 | {network['first_two_weeks']}",
        f"four labelled days | {network['last_day']}",
        "correlation at least 0.7",
        "[docs/plan2.md] and [docs/plan3.md]",
        "at most 0.05",
        f"correlation is {alarm('main')[0]:.2f}, but the rule loses {alarm('main')[1]:.3f}",
        f"correlation is {alarm('second')[0]:.2f} and the rule never asks, "
        f"losing {alarm('second')[1]:.3f}",
        f"every 14 days lost {float(every['lost']):.3f} and saved "
        f"{100 * float(every['saved']):.0f} %",
    ]


def without_calls(text, names):
    """The text without the calls of these functions, brackets balanced."""
    pattern = re.compile(rf"(?<![\w-])({'|'.join(names)})\(")
    while match := pattern.search(text):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        text = text[: match.start()] + " " + text[end:]
    return text


def unaccounted(text, phrases):
    """Phrases that are missing, and numbers that no phrase accounts for."""
    text = " ".join(text.split())
    problems = []
    found = []
    for phrase in phrases:
        phrase = " ".join(phrase.split())
        spans = [m.span() for m in re.finditer(re.escape(phrase), text)]
        if not spans:
            problems.append(f"not found: {phrase}")
        found += spans
    covered = {i for a, b in found for i in range(a, b)}
    for number in re.finditer(r"\d+(\.\d+)?", text):
        if number.start() not in covered:
            around = text[max(0, number.start() - 40) : number.end() + 20]
            problems.append(f"unchecked number {number.group()} in: {around}")
    return problems


def readme_text():
    text = (ROOT / "README.md").read_text()
    text = re.sub(r"```.*?```", lambda m: "\n".join(re.findall("#.*", m[0])), text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    text = re.sub(r"^\d\. ", "", text, flags=re.M)  # list numbers
    return re.sub(r"\bH[1-689]\b", "", text)


def report_text():
    text = (ROOT / "paper" / "report.typ").read_text()
    text = re.sub(r"#link\([^)]*\)\[[^\]]*\]", "", text)
    text = without_calls(text, LOOKUPS)
    text = re.sub(r"@[\w-]+", "", text)  # citations
    text = re.sub(r"\bH[1-4]\b", "", text)
    # Layout and the loops over labelled trials in the tables.
    text = re.sub(r"columns: \([^)]*\)|width: \d+%|stroke: [\d.]+pt|colspan: \d", "", text)
    text = re.sub(r"for count in \([\d, ]*\)|count == 160 \[up to \]", "", text)
    return text


def main():
    check_words()
    problems = [
        f"README.md: {p}"
        for p in unaccounted(
            readme_text(),
            [*readme_phrases(), *part_two_phrases(), *many_days_phrases(), *chain_phrases()],
        )
    ]
    problems += [f"report.typ: {p}" for p in unaccounted(report_text(), report_phrases())]
    if problems:
        raise SystemExit("\n".join(problems))
    print("all numbers agree with the result files")


if __name__ == "__main__":
    main()
