# Minke whales time their calls around calls they hear, 2026-12-22

**Status: confirmed on held-out seasons, same range and same detector. Not peer reviewed.**
Data: doi.org/10.82144/505c7146 (Guazzo, NIWC Pacific; Martin et al. 2022), CC BY-NC 4.0.

## Result
A slow-calling minke whale (last gap 2 min or more) calls less often 10 to 40 s after another whale's
boing reaches it. Separations run from 3 to 60 km.

| | Discovery, 2013 to 2015 | Sealed, 2016 to 2017 |
|---|---|---|
| Tracks, days | 1,179, 158 | 1,377, 154 |
| Calls against chance, 10 to 40 s after arrival | 0.790 (0.754 to 0.825) | **0.841 (0.812 to 0.870)** |
| Same, over the time before arrival, 30 to 60 km pairs | 0.863 (0.828 to 0.895) | **0.868 (0.838 to 0.895)** |
| Before arrival alone | 0.993 | 1.025 |
| Delay per km (sound in water: 0.67 s) | 0.55 (0.40 to 0.70) | **0.60 (0.32 to 0.80)** |
| Extra skipped cycles, listener, points | -0.1 | **0.0 (-0.4 to 0.5)** |
| Extra skipped cycles, caller, points | 0.6 | **0.3 (-0.1 to 0.8)** |
| Fast callers, same window | 0.980 | 0.994 |

Brackets are 95% intervals from resampling days. Losing 15% of calls would add 3.3 points of skipped
cycles. Every season points the same way.

## Follow-ups (rules in PREREG2.md, written first; all seasons already open)
- **Closer callers, bigger dip: supported.** Tested on 2013 to 2015: 0.73 at 3 to 20 km, 0.76 at 20 to 40,
  0.88 at 40 to 60. Far minus near 0.06 to 0.26. The later seasons, seen beforehand, agree (0.74, 0.83, 0.91).
- **Fin whales: no effect.** 0.991 (0.975 to 1.010), 172 directed pairs, 37 days. Narrow enough to count.
- **Wind noise: no effect found.** Calm 0.841, windy 0.832, difference -0.04 to 0.02.

Exploratory, no rules set beforehand (`followups2.py`):
- Skipped cycles do not rise at any distance (3 to 20 km: -0.7 points, -1.5 to 0.3).
- When a boing lands before the next call, that call comes 1 to 5 s later than in slid data, in all 12
  timing bins, 11 with intervals above 0. This fits a short pause. Rule 4 also counted cycles where the
  call had already been made, which weakened it. This needs new data to confirm.

## Visual
`whale-calls-visual.html`, built by `visual_data.py` from the sealed seasons.

## What was changed along the way
- The first four rules were replaced before opening the sealed seasons, after controls and review.
- Slow callers became the main group because of discovery data.
- Rule 4 (later calls) failed in rehearsal and was made report-only before opening. It failed again on
  the sealed seasons (-0.1 s, -1.3 to 1.0), so **holding back is not shown**. The script prints "ALL
  False" because it still counts rule 4. The locked text requires rules 1 to 3.
- `LOCK.txt` holds hashes and a local time. The first commit came after the result, so outsiders cannot
  verify the order.

## Other leads tried the same day
Sperm whale codas (depth, timing, dive history) and humpback call exchange were tested first and dropped
as already reported, null or uninformative. They used other data, and are not included here.

## Limits
- The sealed seasons use the same hydrophones, detector and tracker, so a flaw they share would repeat.
- The time stamp (emission or first arrival) is undocumented. The localizer also drops nearly
  simultaneous calls by a mechanism we could not reproduce.
- Whale identity comes from file order. Cropped to the published area it gives 522 tracks against 509.
- This shows whales are sensitive to calls they hear. It does not show meaning or intent.

## Already known, not claimed
Faster calling near callers (Martin 2022), and faster, straighter swimming near callers (Helble 2023).
Kang et al. 2026 (arXiv 2603.05938) found excitation, not inhibition, in unlocalized whale calls. A
limited search found no earlier call-by-call timing locked to sound arrival in baleen whales.

## Independent rating (Fable, before unsealing)
7 of 10 if it passed, 5 or 6 until the time stamp and overlap handling are confirmed by the data owners.
