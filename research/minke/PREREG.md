# Do minke whales answer each other's boings? Written before any between-whale timing was computed

Data: 223,727 localized boings off Kauai, 2012 to 2017 (doi.org/10.82144/505c7146, CC BY-NC 4.0).
Seen so far: track counts, call gaps, separations, and closest approaches. Splitting by file order gives
522 focal tracks against 509 published, and gaps of 0.60 and 6.33 min against 0.63 and 6.85.

Already published on these data, so not claimed: faster calling near callers (Martin 2022), faster
and straighter swimming near callers, fewer close neighbours than random placement (Helble 2023).

## Split
- Discovery: seasons ending 2013, 2014, 2015. Explored freely; nothing there counts as a finding.
- Confirmation: seasons ending 2016 and 2017. Not opened for any between-whale outcome until one
  exact test per question is added below.

## Questions
- MK1, reply timing: is whale A more or less likely to call in the seconds after B's boing reaches
  it? Arrival is B's call time plus distance / 1.5 km/s. Null: B's calls slid by 2 to 15 min, either
  sign, wrapped inside the pair's shared time.
- MK2, contagion: when B turns to rapid calling, does A follow within 10 min?
- MK3, giving way: does A fall silent more often when a caller is close, while that caller goes on?

## Traps fixed now
- Simultaneous boings may hide each other, so lags within 10 s of arrival never count as evidence.
- Shared noise or detector dropouts act at the same clock time. A real reply is locked to arrival, so
  its delay from B's call must grow with distance. MK1 needs that to be called a reply.
- Split tracks: pairs whose median separation is under 3 km are left out.
- Whether the recorded time is emission or first arrival is unknown (error up to about 3 s).
- Falling silent can mean leaving the range: MK3 uses only calls inside the published focal area.
- Controls use a cut-off from the same null the planted data get.

## Discovery outcome, and the locked confirmation test (written before seasons 2016 and 2017 were opened)
Discovery (1,179 tracks, 2,345 pairs): calls are about 17% rarer 10 to 30 s after another whale's
boing arrives, then slightly more common. The dip moves later with distance. A separate dip at zero
clock lag does not move, and looks like missed overlapping calls. MK2 and MK3 showed nothing clear in
discovery and are dropped, not confirmed.

Confirmation, `confirm.py`, run once on seasons ending 2016 and 2017. All four must hold:
1. **Dip.** Calls 10 to 40 s after arrival, pairs 3 to 60 km apart, against 1,000 slides of 2 to 15 min.
   One-sided p under 0.001 pooled, and under 0.01 in each season alone.
2. **Locked to sound.** For separations of 15 to 60 km, find the 30 s window with the lowest
   observed/slid ratio over start delay (0 to 60 s) and slowness (0 to 1.5 s per km). The 95% interval
   for slowness, resampling days, must exclude 0 and include 0.67 (sound in water).
3. **Delayed, not missed.** In steady cycles, when a boing lands 10 to 40 s before A is due, the share
   of skipped cycles must not exceed the share at other times by 5 points (upper 95% day bound).
   Missed calls would raise it by roughly the size of the dip.
4. **Lateness.** In those same cycles, A's mean lateness must exceed the slid-data mean, p under 0.01.
If 1 holds but 2 or 3 fails, the result is reported as a recording artefact or unresolved.
What a pass would mean: whales time calls around calls they hear. It would not show meaning.

## Repaired test (replaces the four rules above; written with seasons 2016 and 2017 still sealed)
Controls and an independent review on discovery data showed the first rules were too lenient. Rule 3
could not fail: losing 15% of calls adds only 3.3 points. Slide p-values were too confident, since
days cluster, so all intervals now resample days. The dip is in slow callers (last gap 2 min or
more: ratio 0.79), hardly in fast ones (0.98), so slow listeners are now the primary group. That
choice comes from discovery data. `confirm2.py`, run once. All must hold, slow listeners:
1. **Dip after arrival, not before.** Pairs 30 to 60 km apart. Ratio (seen/slid) 10 to 40 s after arrival,
   divided by the ratio from 10 s after emission to 3 s before arrival. Upper 97.5% bound under 1, and
   under 1 as a point estimate in each season.
2. **Moves with distance.** Slowness interval (as before) has its lower bound at 0.2 s/km or more and its
   upper bound at 1.2 or less. Whether it includes 0.67 is reported, not required.
3. **Not missed calls.** Extra skipped cycles, minus the slid value, have an upper 97.5% bound under
   1.5 points, for listeners and, as a mirror test, for callers.
4. **Later calls.** Lateness when a boing lands 10 to 40 s before due, minus lateness when one lands 60
   to 150 s before, has a lower 2.5% bound above 0.
Also reported: the dip at all distances, fast listeners, each season.
Still open even after a pass: the time stamp is undocumented, and how the localizer treats nearly
simultaneous calls is unknown. Early calls (advancing) are as possible as delays.

## Last change before opening (seasons 2016 and 2017 still sealed)
Rehearsal on discovery: rules 1 to 3 passed (after/before 0.863, 95% 0.828 to 0.895; slowness 0.55, 0.40
to 0.70; extra skipped -0.1 points for listeners and 0.6 for callers). Rule 4 failed (1.2 s later, 95% -0.5
to 3.0). Planted delays barely move that measure, so it can't settle the question either way. Rule 4 is
now reported only. The claim is narrowed to match: calls are rarer 10 to 40 s after a boing arrives.
Delaying and advancing are not separated, so "holds its call back" is not claimed.
Pass = rules 1, 2 and 3 on the sealed seasons, one run, no further changes.
