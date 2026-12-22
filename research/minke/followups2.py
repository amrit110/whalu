"""Exploratory, after PREREG2.md: missed calls at close range, and early or late calling."""

from collections import defaultdict

import numpy as np
from confirm import directed, slid
from confirm2 import contrast, cycles, skip_sums
from explore import C, get_tracks, pairs

SLIDES = 20
EDGES = np.array([-120, -90, -70, -55, -40, -30, -20, -10, 0, 10, 20, 40, 70])


def phase(t, ev, lo, hi):
    """Steady cycles: each boing's landing time from due, and how late the next call was."""
    gap, ev, out = np.diff(t), np.sort(ev), []
    for k in range(3, len(gap)):
        past = gap[k - 3 : k]
        if (
            not lo <= t[k] <= hi
            or past.min() < 180
            or past.max() > 720
            or np.ptp(past) > 90
        ):
            continue
        due = t[k] + float(np.median(past))
        late = t[k + 1] - due
        if abs(late) > 150:
            continue
        # Only boings landing before the call can have influenced it.
        e = ev[(ev > t[k] + 20) & (ev < t[k + 1])]
        out += [(x - due, late) for x in e if -120 <= x - due < 70]
    return out


def main() -> None:
    rng = np.random.default_rng(9)
    tr = get_tracks((2013, 2014, 2015, 2016, 2017))
    items = list(directed(tr, pairs(tr)))
    days = sorted({x[5] for x in items})
    ix = {d: i for i, d in enumerate(days)}
    s, z = np.zeros((3, len(days), 4)), np.zeros((3, len(days), 4))
    real, null = defaultdict(list), defaultdict(list)
    for _, b, km, lo, hi, day, _, ta in items:
        for r in range(SLIDES + 1):
            bt = slid(b, lo, hi, rng) if r else b
            for v in range(3):
                q = (km >= 20 * v) & (km < 20 * (v + 1)) & (km >= 3)
                if not q.any():
                    continue
                c = skip_sums(cycles(ta, bt[q] + km[q] / C, lo, hi, (-40, -10)))
                if r:
                    z[v, ix[day]] += c / SLIDES
                else:
                    s[v, ix[day]] += c
            q = km < 40
            if q.any():
                for x, late in phase(ta, bt[q] + km[q] / C, lo, hi):
                    k = int(np.searchsorted(EDGES, x, "right")) - 1
                    if 0 <= k < len(EDGES) - 1:
                        (null if r else real)[k].append((late, ix[day]))
    p = rng.integers(0, len(days), (2000, len(days)))
    print(
        "Extra skipped cycles, real minus slid (losing 15% of calls would add about 0.033)"
    )
    for v, name in enumerate(("3-20 km", "20-40 km", "40-60 km")):
        d = contrast(s[v].sum(0)) - contrast(z[v].sum(0))
        b = contrast(s[v][p].sum(1)) - contrast(z[v][p].sum(1))
        print(
            f"  {name}: {d:.4f} 95% {np.nanpercentile(b, [2.5, 97.5]).round(4)} cycles {int(s[v][:, 1].sum())}"
        )
    print(
        "Next call against due time, by when the boing lands (under 40 km), real minus slid, s"
    )
    for k in range(len(EDGES) - 1):
        a, b = np.array(real[k]), np.array(null[k])
        boot = []
        na, sa = (
            np.bincount(a[:, 1].astype(int), w, len(days)) for w in (None, a[:, 0])
        )
        nb, sb = (
            np.bincount(b[:, 1].astype(int), w, len(days)) for w in (None, b[:, 0])
        )
        boot = sa[p].sum(1) / na[p].sum(1) - sb[p].sum(1) / nb[p].sum(1)
        print(f"  {EDGES[k]:>5} to {EDGES[k + 1]:>4}: n {len(a)} ratio {len(a) / (len(b) / SLIDES):.2f}",
              f"shift {a[:, 0].mean() - b[:, 0].mean():+.1f} 95% {np.percentile(boot, [2.5, 97.5]).round(1)}")  # fmt: skip


if __name__ == "__main__":
    main()
