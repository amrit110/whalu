"""FU1 to FU3 in PREREG2.md. Run: PYTHONPATH=. .venv/bin/python research/minke/followups.py"""

import gzip
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from confirm import directed
from controls import slow_at
from explore import C, get_tracks, pairs
from tracks import load, split

WIND = Path(__file__).parents[2] / "data" / "pmrf" / "wind"
SLIDES = 30


def slid(b, lo, hi, rng, near=120.0, far=900.0):
    return lo + (b - lo + rng.uniform(near, far) * rng.choice([-1, 1])) % (hi - lo)


def between(a, lo, hi):
    return (np.searchsorted(a, hi) - np.searchsorted(a, lo)).clip(0)


def dips(items, groups, rng, win=(10, 40), slow=True, near=120.0, far=900.0):
    """Seen and slid counts by day and group. groups(b, km) gives one label per event, -1 to skip."""
    days = sorted({x[5] for x in items})
    ix = {d: i for i, d in enumerate(days)}
    k = 1 + max(int(groups(x[1], x[2]).max(initial=-1)) for x in items)
    seen, null = np.zeros((len(days), k)), np.zeros((len(days), k))
    for a, b, km, lo, hi, day, _, ta in items:
        for r in range(SLIDES + 1):
            bt = slid(b, lo, hi, rng, near, far) if r else b
            lab = groups(bt, km)
            ok = lab >= 0
            if slow:
                ok &= slow_at(ta, bt)
            arr = bt[ok] + km[ok] / C
            n = np.bincount(lab[ok], between(a, arr + win[0], arr + win[1]), k)
            if r:
                null[ix[day]] += n / SLIDES
            else:
                seen[ix[day]] += n
    return seen, null


def ci(seen, null, rng, f):
    p = rng.integers(0, len(seen), (3000, len(seen)))
    v = f(seen[p].sum(1) / null[p].sum(1))
    return np.nanpercentile(v, [2.5, 97.5]).round(3).tolist()


def show(name, seen, null, rng, labels):
    for i, lab in enumerate(labels):
        print(f"  {name} {lab}: dip {seen[:, i].sum() / null[:, i].sum():.3f}",
              f"95% {ci(seen, null, rng, lambda r, i=i: r[:, i])} expected {null[:, i].sum():.0f}")  # fmt: skip


def wind_table():
    """Hourly wind, m/s, buoy 51001 first, then 51101."""
    WIND.mkdir(parents=True, exist_ok=True)
    out: dict[int, float] = {}
    for buoy in ("51101", "51001"):
        for y in range(2012, 2018):
            p = WIND / f"{buoy}h{y}.txt.gz"
            if not p.exists():
                url = f"https://www.ndbc.noaa.gov/data/historical/stdmet/{p.name}"
                try:
                    with urllib.request.urlopen(url, timeout=60) as r:
                        p.write_bytes(r.read())
                except Exception as e:
                    print("  no file", p.name, e)
                    continue
            for line in gzip.decompress(p.read_bytes()).decode().splitlines():
                q = line.split()
                if line.startswith("#") or not q[0].isdigit() or float(q[6]) > 90:
                    continue
                t = datetime(*(int(v) for v in q[:5]), tzinfo=timezone.utc).timestamp()
                out[round(t / 3600)] = float(q[6])
    return out


def main() -> None:
    rng = np.random.default_rng(3)
    print("FU1 distance")
    for name, seasons in (
        ("2013 to 2015 (test)", (2013, 2014, 2015)),
        ("2016 to 2017 (seen before)", (2016, 2017)),
    ):
        tr = get_tracks(seasons)
        items = list(directed(tr, pairs(tr)))
        s, z = dips(
            items,
            lambda b, km: np.where((km < 3) | (km >= 60), -1, (km // 20).astype(int)),
            rng,
        )
        show(name, s, z, rng, ("3-20 km", "20-40 km", "40-60 km"))
        print("  far minus near 95%", ci(s, z, rng, lambda r: r[:, 2] - r[:, 0]))

    print("FU2 fin whales")
    tr = sorted((t for t in split(load("fin")) if len(t) >= 20), key=lambda t: t[0, 0])
    ps = []
    for i, j, lo, hi, d in pairs(tr):
        ps.append((i, j, lo, hi, d))
    items = list(directed(tr, ps))
    print("  directed pairs", len(items), "days", len({x[5] for x in items}))
    if items:
        s, z = dips(
            items,
            lambda b, km: np.where((km >= 3) & (km < 60), 0, -1),
            rng,
            (2, 12),
            False,
            60,
            300,
        )
        show("fin", s, z, rng, ("2 to 12 s after arrival",))
        for w in ((-8, 2), (12, 22), (22, 32), (32, 42)):
            s, z = dips(
                items,
                lambda b, km: np.where((km >= 20) & (km < 60), 0, -1),
                rng,
                w,
                False,
                60,
                300,
            )
            show("fin, 20+ km", s, z, rng, (f"{w} s from arrival",))

    print("FU3 wind")
    wind = wind_table()
    print("  hours of wind", len(wind))
    tr = get_tracks((2013, 2014, 2015, 2016, 2017))
    items = list(directed(tr, pairs(tr)))

    def speed(b):
        return np.array([wind.get(round(x / 3600), np.nan) for x in b])

    med = float(np.nanmedian(np.concatenate([speed(x[1]) for x in items])))
    print("  median wind m/s", med)

    def windy(b, km):
        v = speed(b)
        return np.where(np.isnan(v) | (km < 20) | (km >= 60), -1, (v > med).astype(int))

    s, z = dips(items, windy, rng)
    show("wind", s, z, rng, ("calm", "windy"))
    print("  windy minus calm 95%", ci(s, z, rng, lambda r: r[:, 1] - r[:, 0]))


if __name__ == "__main__":
    main()
