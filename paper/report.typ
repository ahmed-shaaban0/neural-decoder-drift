#import "results.typ": *
#import "style.typ": paper

#show: paper.with(
  title: [A movement decoder that still works tomorrow],
  subtitle: [Repairing brain-computer interface decoders after the recordings drift],
  author: "Ahmed Shaaban",
  abstract: [
    A decoder that reads cursor movement from motor cortex fails within days, because the
    electrodes no longer hear the same neurons in the same way. We measure how much of the lost
    accuracy can be recovered without labelled data from the new day, and express the answer as
    the number of labelled calibration trials a new decoder would need to do as well. In public
    recordings of two monkeys, eight or more days after calibration, rescaling each electrode
    lifts a linear decoder from a mean R² of #r2("main", "nothing") to
    #r2("main", "rescale") in monkey C and from #r2("second", "nothing") to
    #r2("second", "rescale") in monkey M. This is worth
    #in-words(worth("main", "rescale")) labelled calibration trials in monkey C and
    #in-words(worth("second", "rescale")) in monkey M. Aligning the population activity was not better
    than rescaling. A small recurrent network with rescaled electrodes reaches
    #r2("main", "rescale", decoder: "recurrent") and
    #r2("second", "rescale", decoder: "recurrent") without labels.
  ],
)

= Question

A brain-computer interface (BCI) reads movement intention from electrodes in motor cortex. The
decoder is fitted on a calibration session, and days later it predicts badly. Today the user has
to calibrate again. Our question is how much of the lost accuracy can be recovered without any
labelled data from the new day, and how many labelled trials that recovery is worth. A gain in
R² is hard to act on. A number of calibration trials saved is something a user can weigh.

Four hypotheses were written after a first look at the data and before the experiments.
*H1:* after the first week, rescaling each electrode is worth fewer than 10 labelled trials.
*H2:* aligning the population activity is worth more than rescaling, and more so with more days.
*H3:* the old decoder, used as a prior for a few new trials, beats a decoder fitted on those
trials alone up to about 40 trials. *H4:* electrodes whose tuning changed can be found without
labels, and dropping them helps.

= Related work

The Kalman filter is an established way to decode movement from motor cortex @wu2006, and
neural networks can decode more accurately than such linear methods @glaser2020. Jarosiewicz
et al. kept a typing interface of people with tetraplegia calibrated during use, among other
means by refitting the decoder on the targets the user selected @jarosiewicz2015. For
handwriting decoding, Fan et al. recalibrated without supervision by correcting the decoder's
output with a language model @fan2023.

A second line of work maps the new recordings back onto the old ones. In motor cortex the
low-dimensional dynamics of the population stay stable over long periods of a consistent
behaviour once they are aligned @gallego2020. Degenhart et al. stabilised an interface by
aligning low-dimensional factor spaces on the electrodes that had stayed stable
@degenhart2020. Adversarial networks have been trained for the same purpose
@farshchian2019 @ma2023. Covariance alignment (CORAL) is a general method for domain adaptation
that matches second-order statistics @sun2016. We compare simple forms of these ideas on equal
terms and price them in calibration trials.

= Method

== Data

The recordings are from DANDI set 000688 @perich2025data: spikes from motor (M1) and premotor
(PMd) cortex of macaques that move a cursor to targets in a centre-out task, of the kind used to
study motor learning @perich2018. The main set is 14 sessions of monkey C from 9 September to
21 October 2016. The second set is 11 sessions of monkey M from 11 May to 26 June 2015, with far
fewer neurons. All settings were chosen on 13 other sessions of monkey C from June and July 2015
and then frozen. These development sessions have only the 96 electrodes of M1, the other sets 192.

The spikes of all units on one electrode are added, because sorted units cannot be followed
across days but electrodes can. Spikes are counted in 50 ms bins. A trial runs from the go cue
to the end of a rewarded reach, and trials with a cursor speed above 60 cm/s are dropped. Seven
sessions of monkey C carry a warning in their files and record the cursor at about half the
usual scale. The velocity of each is multiplied by one factor, taken from its training trials,
so that the median reach is 7.6 cm.

== Decoders

*Ridge regression* maps 400 ms of spike counts of all electrodes to the cursor velocity. It is
the decoder of all results unless another is named. The *Kalman filter* @wu2006 has position,
velocity and acceleration as its state and restarts at every go cue. The *recurrent network* is
a small gated recurrent unit network. It reads each trial from 400 ms before the go cue, so it
can learn the usual time course of a reach. We report the mean of 3 seeds.

== Repairs

The unlabelled repairs see the spikes, but not the velocities, of the first 70~% of the trials
of the new day.

- *Rescaling:* each electrode gets the mean and spread it had on the old day.
- *Covariance alignment* @sun2016: whiten the activity of the new day and colour it with the
  covariance of the old day.
- *Factor alignment* @degenhart2020: factor analysis on each day, then a rotation of the new
  factors onto the old ones. The development sessions chose to use all electrodes for the
  rotation, after rescaling, so the selection of stable electrodes of the original method
  has no effect here.
- *Self-training:* refit on the new day with the decoder's own output as the velocity.
- *Dropping:* remove the electrodes whose correlations with the other electrodes changed most,
  then rescale the rest.

Two further methods use labelled trials of the new day: a *new decoder* fitted on them alone,
and a fit with the *old decoder as a prior*, which pulls the new weights towards the old ones.

= Experiments

Every ordered pair of days of a set is evaluated: the decoder is fitted on the first 70~% of the
trials of the earlier day, adapted with the same part of the later day, and tested on the last
30~% of the later day. The main measure is R² of cursor velocity, pooled over both axes. It is
negative when a decoder is worse than the mean velocity of the test data. We also report the
median angle between the true and the decoded reach direction.

A new decoder is fitted on 5, 10, 20, 40, 80 and up to 160 labelled trials, with settings chosen
separately for each number. The *worth* of a method is the number of labelled trials at which
this learning curve reaches the score of the method, read between its points on a logarithmic
axis. Intervals are 95~% and come from a bootstrap over days with 2000 draws, because pairs that
share a day are not independent.

Two controls check the alignment methods. With the electrodes of the new day shuffled, alignment
must fail. With the training trials of one day cut in two halves, one to fit and one to adapt,
it must do no harm.

#place(top, scope: "parent", float: true)[
  #figure(
    image("/figures/repairs.png", width: 88%),
    caption: [R² by the days between fitting and testing (left, with 95~% intervals) and by the
      number of labelled trials of the new day, 8 or more days after fitting (right). All lines
      but the network are ridge regression.],
  ) <fig-repairs>
]

= Results

== Drift without repair

On the same day ridge regression reaches a mean R² of #same-day("main", "ridge") in monkey C
and #same-day("second", "ridge") in monkey M, the Kalman filter #same-day("main", "kalman") and
#same-day("second", "kalman"), and the network #same-day("main", "recurrent") and
#same-day("second", "recurrent"). Without repair, ridge regression falls to
#r2("main", "nothing", days: early) within a week and to #r2("main", "nothing") after that in
monkey C, where the median angle error of the reach direction is then
#angle("main", "nothing") degrees (chance is 90). Monkey M loses less
(#r2("second", "nothing", days: early) and #r2("second", "nothing")). The Kalman filter drifts
in a similar way (#r2("main", "nothing", decoder: "kalman") and
#r2("second", "nothing", decoder: "kalman") after the first week).

== Repairs without labels

@tab-main gives the scores after the first week. Rescaling brings the angle error in monkey C
from #angle("main", "nothing") to #angle("main", "rescale") degrees. Covariance alignment,
factor alignment and self-training stay close to rescaling with ridge regression. Dropping the
changed electrodes does best among the linear methods, clearly so in monkey C. Even so, no
unlabelled linear repair in monkey C is worth as much as 5 labelled trials after the first week.
Within the first week rescaling is worth #worth("main", "rescale", days: early) trials in monkey
C and #worth("second", "rescale", days: early) in monkey M.

#place(top, scope: "parent", float: true)[
  #figure(
    table(
      columns: (2.3fr, 1.45fr, 1fr, 1.45fr, 1fr),
      align: (left, right, right, right, right),
      table.header(
        [], table.cell(colspan: 2, align: center)[*Monkey C*],
        table.cell(colspan: 2, align: center)[*Monkey M*],
        [*Ridge regression unless named*], [R²], [worth], [R²], [worth],
      ),
      table.hline(stroke: 0.5pt),
      ..for (name, method) in (
        ("No repair", "nothing"),
        ("Rescaling per electrode", "rescale"),
        ("Covariance alignment", "coral"),
        ("Factor alignment", "factors"),
        ("Self-training", "self_training"),
        ("Dropping changed electrodes", "drop"),
      ) {
        (name, r2i("main", method), worth-range("main", method),
          r2i("second", method), worth-range("second", method))
      },
      table.hline(stroke: 0.3pt),
      ..for (name, method) in (
        ("Network, no repair", "nothing"),
        ("Network, covariance aligned", "coral"),
        ("Network, rescaled", "rescale"),
      ) {
        (name, r2i("main", method, decoder: "recurrent"), [],
          r2i("second", method, decoder: "recurrent"), [])
      },
      table.hline(stroke: 0.3pt),
      ..for count in (5, 20, 160) {
        ([New decoder, #if count == 160 [up to ] #count trials],
          r2i("main", "new", labelled: count), [], r2i("second", "new", labelled: count), [])
      },
      ..for count in (5, 20) {
        ([Old decoder as prior, #count trials],
          r2i("main", "prior", labelled: count), worth-range("main", "prior", labelled: count),
          r2i("second", "prior", labelled: count), worth-range("second", "prior", labelled: count))
      },
    ),
    caption: [Mean R² of cursor velocity and worth in labelled trials, 8 or more days after
      fitting, with 95~% intervals. "\<5" lies below the learning curve.],
  ) <tab-main>
]

== The recurrent network

Without repair the network also drifts (#r2("main", "nothing", decoder: "recurrent") in monkey C
and #r2("second", "nothing", decoder: "recurrent") in monkey M after the first week). With
rescaled electrodes it reaches #r2("main", "rescale", decoder: "recurrent") and
#r2("second", "rescale", decoder: "recurrent"), and covariance alignment gives about the same.
In monkey M this is above a new linear decoder on all labelled trials
(#r2("second", "new", labelled: 160)). The comparison is not one of equals: only the network sees
where a trial starts and can learn the time course of a reach, which a user who moves freely
would not offer. It was run without labelled trials, so it has no worth in trials.

== What drifts

#place(top, scope: "parent", float: true)[
  #figure(
    image("/figures/what_drifts.png", width: 84%),
    caption: [Change of the electrodes by the days between: median over electrodes, mean over
      pairs of days, 95~% intervals. Open marks compare odd with even trials of one day.],
  ) <fig-drifts>
]

@fig-drifts shows three measures. Of the electrodes with spikes on either of two days,
#drift("main", "silent_on_one_day", "1+", factor: 100)~% (monkey C) and
#drift("second", "silent_on_one_day", "1+", factor: 100)~% (monkey M) have them on one day only.
The files hold sorted units, so this mixes spike sorting with change in the brain or implant.
Among electrodes tuned on both days, the median change of preferred direction in monkey C grows
from #drift("main", "direction_change_deg", "1-7") degrees within a week to
#drift("main", "direction_change_deg", "29+") degrees after 29 days or more, against
#drift("main", "direction_change_deg", "same_day") between halves of one day. In monkey M it
stays smaller (#drift("second", "direction_change_deg", "29+") degrees after 29 days or more).
In monkey C the loss of the ridge decoder over pairs of days has a rank correlation of
#drift("main", "direction_change_deg", "rank_correlation_with_loss", digits: 2) with the change
of direction and #drift("main", "profile_change", "rank_correlation_with_loss", digits: 2) with
the change of correlations. All of these grow with time, so this is a description and not a
cause.

== Controls

With shuffled electrodes every alignment fails: after the first week rescaling gives
#r2("main", "rescale", control: "shuffled") in monkey C and
#r2("second", "rescale", control: "shuffled") in monkey M, factor alignment
#r2("main", "factors", control: "shuffled") and
#r2("second", "factors", control: "shuffled"). On one day cut in two halves, rescaling changes
R² by #diff("main", "halves rescale - nothing", days: "0") and
#diff("second", "halves rescale - nothing", days: "0"). Factor alignment does a little harm,
#diff("main", "halves factors - nothing", days: "0") and
#diff("second", "halves factors - nothing", days: "0").

The cursor correction matters for long gaps in monkey C. Without it, the scores after the first
week are #r2("main", "nothing", rescaled: 0) without repair,
#r2("main", "rescale", rescaled: 0) with rescaling and
#r2("main", "rescale", rescaled: 0, decoder: "recurrent") for the rescaled network.

= The hypotheses, one by one

#figure(
  table(
    columns: (1.7fr, 1fr, 1fr),
    align: (left, right, right),
    table.header([*Difference in R²*], [*Monkey C*], [*Monkey M*]),
    table.hline(stroke: 0.5pt),
    ..for (name, comparison, days) in (
      ([Covariance − rescaling, 1 to 7 days], "coral - rescale", early),
      ([Covariance − rescaling, 8 or more], "coral - rescale", late),
      ([Factors − rescaling, 1 to 7 days], "factors - rescale", early),
      ([Factors − rescaling, 8 or more], "factors - rescale", late),
      ([Prior − new, 5 trials, 1 to 7], "prior - new, 5 trials", early),
      ([Prior − new, 5 trials, 8 or more], "prior - new, 5 trials", late),
      ([Prior − new, 20 trials, 8 or more], "prior - new, 20 trials", late),
      ([Prior − new, 40 trials, 8 or more], "prior - new, 40 trials", late),
      ([Dropping − rescaling, 8 or more], "drop - rescale", late),
    ) {
      (name, diffi("main", comparison, days: days), diffi("second", comparison, days: days))
    },
  ),
  caption: [Paired differences over pairs of days, ridge regression, 95~% intervals.],
) <tab-diff>

*H1 holds in one animal only.* After the first week rescaling is worth
#in-words(worth("main", "rescale")) trials in monkey C, but #worth-range("second", "rescale") in monkey M.
In monkey M the old decoder keeps much of its accuracy without any repair, and the new linear
decoder learns slowly there, so the same small gain in R² buys more trials.

*H2 is wrong.* Neither alignment gains more than about 0.01 over rescaling with ridge
regression, and factor alignment loses slightly in monkey M (@tab-diff). No advantage grows with
the days: from the first week to 29 days or more, the gain of covariance alignment changes by
#diffi("main", "growth of coral - rescale", days: "29+ minus 1-7") in monkey C and
#diffi("second", "growth of coral - rescale", days: "29+ minus 1-7") in monkey M. With the Kalman
filter alignment is no better either: covariance alignment minus rescaling after the first week is
#diffi("main", "coral - rescale", decoder: "kalman") and
#diffi("second", "coral - rescale", decoder: "kalman").

*H3 holds in part.* The prior helps in monkey M and, in the first week, in monkey C. After the
first week in monkey C it does not help with 5 or 10 trials, when the old decoder has drifted
far, and from 40 trials on its gain is below 0.01.

*H4 mostly holds.* Among electrodes tuned on both days, those named without labels changed their
preferred direction more than the others, by
#drift("main", "named minus other direction change", "1+") degrees in monkey C and
#drift("second", "named minus other direction change", "1+") in monkey M. Dropping them gains
#diff("main", "drop - rescale") in monkey C but only #diff("second", "drop - rescale") in
monkey M.

= Limits

- The analysis is offline. The animals did not see the output of these decoders, and in real use
  the brain adapts to the decoder.
- Two animals and one task. The pairs of days share days, so there is less information than
  their number suggests, and the intervals are wide.
- The public files hold sorted units. Part of the drift measured here comes from spike sorting,
  and threshold crossings, as used in many interfaces, may drift differently.
- The cause of the half scale of seven sessions of monkey C is not confirmed, and the
  correction is our estimate.
- The development sessions come from one animal and lack the PMd electrodes. Some chosen
  settings lie at the edge of their range, among them those of the network, so a wider search
  might do better.
- Unlabelled repairs use more than 100 trials of the new day. How they do with a few trials was
  not measured.
- Factor alignment is sensitive to rounding. A second run of the whole pipeline moved its
  scores slightly, without changing a conclusion.
- Our versions of the published methods are simple ones. Online stabilisers and adversarial
  alignment were not run.

The code and the result files are at
#link("https://github.com/ahmed-shaaban0/neural-decoder-drift")[github.com/ahmed-shaaban0/neural-decoder-drift].

#bibliography("/docs/references.bib", title: "References", style: "ieee")
