"""Do our track splits recover single whales, as in Martin et al. 2022? No outcomes here."""

from datetime import datetime, timezone

import numpy as np
from tracks import load, split


def crop_counts(tr: list[np.ndarray]) -> None:
    """Best 16 by 39 km box (any rotation of 0 to 175 degrees) against 36,033 calls in 509 tracks."""
    allp = np.concatenate(tr)
    for deg in range(0, 180, 15):
        a = np.radians(deg)
        u = allp[:, 1] * np.cos(a) + allp[:, 2] * np.sin(a)
        v = -allp[:, 1] * np.sin(a) + allp[:, 2] * np.cos(a)
        cu, cv = np.median(u), np.median(v)
        print(deg, int(((abs(u - cu) < 8) & (abs(v - cv) < 19.5)).sum()), end=" | ")
    print()


def main() -> None:
    rows = load()
    tr = [t for t in split(rows) if len(t) >= 10]
    crop_counts(tr)
    days = {datetime.fromtimestamp(t, timezone.utc).date() for t in rows[:, 0]}
    print("days with calls", len(days))
    gap = np.concatenate([np.diff(t[:, 0]) for t in tr]) / 60
    fast, slow = gap[gap < 2], gap[(gap >= 2) & (gap < 15)]
    print("fast mean, sd", fast.mean().round(2), fast.std().round(2), "slow", slow.mean().round(2), slow.std().round(2),
          "share fast", (gap < 2).mean().round(2))  # fmt: skip
    print(
        "gap histogram, min",
        np.histogram(gap, [0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 40])[0],
    )
    # One whale split in two: pairs close all the time they overlap.
    tr.sort(key=lambda t: t[0, 0])
    med = []
    for i, a in enumerate(tr):
        for b in tr[i + 1 :]:
            if b[0, 0] > a[-1, 0]:
                break
            lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
            if hi - lo < 600:
                continue
            s = np.arange(lo, hi, 60)
            g = np.hypot(
                *(
                    np.interp(s, a[:, 0], a[:, k]) - np.interp(s, b[:, 0], b[:, k])
                    for k in (1, 2)
                )
            )
            med.append((np.median(g), g.min(), (hi - lo) / 3600))
    med = np.array(med)
    print("overlapping pairs", len(med), "by median separation km",
          np.histogram(med[:, 0], [0, 0.5, 1, 2, 3, 5, 10, 20, 50, 200])[0])  # fmt: skip
    # Position scatter around a 5-call running median, by distance from the array centre.
    c = np.median(rows[:, 1:], axis=0)
    res = []
    for t in tr:
        for k in range(2, len(t) - 2):
            m = np.median(t[k - 2 : k + 3, 1:], axis=0)
            res.append((np.hypot(*(t[k, 1:] - m)), np.hypot(*(t[k, 1:] - c))))
    res = np.array(res)
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50), (50, 200)):
        q = res[(res[:, 1] >= lo) & (res[:, 1] < hi), 0]
        if len(q):
            print(
                f"{lo}-{hi} km out: n {len(q)} scatter km 50/90",
                np.percentile(q, [50, 90]).round(2),
            )


if __name__ == "__main__":
    main()
