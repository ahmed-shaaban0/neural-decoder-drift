# Research plan, part 3: other brains, and what really drifts

Written on 31 December 2026, before any experiment of this part. Part 1 is in [plan.md](plan.md), part 2 in [plan2.md](plan2.md). Milestones 7 to 9 of part 2 come first. Papers read for this part are in [papers.md](papers.md).

## What is left open

- **One laboratory.** All recordings so far come from monkeys of one group, and the decoded quantity is always the velocity of the hand. Do the answers hold for muscles, for fingers and for a person?
- **Why.** Rescaling repairs much of the loss, but nobody asked what changed in the recordings: the strength of a signal, its preferred direction, or the cells that the electrode sees.
- **Learning from many brains.** Large models trained on many recordings (Azabou et al., 2023; Ye et al., 2025; Ryoo et al., 2025) promise calibration with little data. Whether that already works at a small size has not been tested here.

## Data

- **FALCON** (Karpowicz et al., 2024), a public benchmark for exactly this problem, licence CC BY 4.0, on the storage of the DANDI archive. Each set has training days, and later days with only a few minutes for calibration. File lists: `https://dandiarchive.s3.amazonaws.com/dandisets/<id>/draft/assets.jsonld`.
  - M1, `000941`, 0.3 GB: a monkey reaches and grasps, 16 muscles are decoded.
  - H1, `000954`, 0.1 GB: a person controls a robot arm with seven degrees of freedom.
  - M2, `000953`, 16 GB: a monkey moves two finger groups. Read only spikes and behaviour with HTTP ranges.
- The official test data are private. Our scores use parts of the public files and are **not comparable with the leaderboard**. This is said wherever they appear.
- **The two latest days of each set stay closed until milestone 16.**
- All recordings of parts 1 and 2.

## Questions and hypotheses

- **H11, other brains.** The order found in monkeys C and M holds for muscles, fingers and a person: the recurrent network before ridge regression on the same day, and rescaling without labels closes at least a third of the gap between the old decoder and one fitted on the day.
- **H12, aligned spaces.** Aligning a low-dimensional space between days (Degenhart et al., 2020; Gallego et al., 2020) adds less than 0.03 in mean R² to rescaling in the first four weeks, and more later.
- **H13, learning from many recordings.** A small transformer on binned spikes, trained first on all other recordings, needs at most half of the labelled trials of a recurrent network trained from nothing to reach the same R² on a new day. Most of the gain comes from recordings of the same animal.
- **H14, what drifts.** In the first two weeks changes of rate and gain explain more than half of the lost R². Later most of the loss comes from cells that appear and disappear. Changes of the preferred direction of the same cell matter least.
- **H15, a decoder that knows when it is unsure.** In the closed-loop simulator, a cursor that slows down when the decoder is unsure reaches more targets on drifted days and no fewer on good days.
- **H16, fast enough.** The best chain, exported and run on one core, needs less than 5 ms for a step of 20 ms and loses at most 0.01 in R².

How each hypothesis is decided is added here, with the date, before its test runs.

## Methods

1. **One reader for all sets.** Spikes in bins, behaviour, trial marks, day, animal. Splits by time inside a day, checksums, tests with small made-up files.
2. **Alignment.** Factor analysis with a Procrustes step on stable electrodes, canonical correlation (which needs matching movements, and that is said), correlation alignment, and the adversarial method if time allows (Ma et al., 2023).
3. **Pretraining.** Tokens are electrodes or groups of electrodes with a learned vector per recording. First task: predict masked bins. Then the decoder. New day: only the vector of the recording is fitted, or everything. Controls: the same network from nothing, other animals only, the same animal only. Long runs are split by seed.
4. **What drifts.** Encoding models per electrode (rate from velocity) for each day; the change is split into rate, gain, direction, and lost or new cells. Then spikes are simulated with one kind of change at a time, and the old decoder is scored. The parts need not add up; the rest is reported.
5. **Uncertainty.** Several networks and conformal intervals around the velocity; coverage per day; the simulator of part 2.
6. **Speed.** ONNX, 8-bit weights, time per step with its largest values, not only the mean.

## Milestones

- [ ] **10. A public benchmark.** Reader for the three sets, splits, simple decoders and rescaling, first answer to H11.
- [ ] **11. Aligned spaces.** Four methods on old and new recordings, first answer to H12.
- [ ] **12. What drifts.** Encoding models, the split, simulated single changes, first answer to H14.
- [ ] **13. Many recordings.** Pretraining and its controls, first answer to H13.
- [ ] **14. Knowing when it is unsure.** Intervals, slower cursor, simulator, first answer to H15.
- [ ] **15. Real time.** Export, time per step, first answer to H16, one command that decodes a file as if it were live.
- [ ] **16. Final runs and paper.** Closed days opened once, statistics per animal and person, a paper of about eight pages (`paper/paper.typ`, `paper/paper.pdf`) on all three parts, README that a stranger understands in two minutes, every number checked against the result files.

## Small steps

- a paper from [papers.md](papers.md) read and noted, with one of its claims checked on stored results
- the encoding model of one electrode over all days as a figure; the share of electrodes that keep their direction
- repeated runs with other seeds for the result with the widest interval; one ablation of the best chain
- one more animal or day for a table that has a gap; a table that shows how much data every set has
- a simulated reach as a short animation; decoded against true velocity for a good and a bad day
- faster or simpler code for the slowest module, with a test that the results stay the same
- a figure or table of the README redrawn so that its message is clear without the text

## Working rules

As in [plan2.md](plan2.md).
