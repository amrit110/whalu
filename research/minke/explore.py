"""Discovery seasons only: reply timing, contagion and giving way (PREREG.md)."""

import sys
from datetime import datetime, timezone

import numpy as np
from tracks import LAT0, LON0, load, split

DISCOVERY = (2013, 2014, 2015)
C = 1.5
BINS = np.arange(-300, 301, 10)
DIST = ((3, 10), (10, 20), (20, 35), (35, 60))


def season(t: float) -> int:
    d = datetime.fromtimestamp(t, timezone.utc)
    return d.year + (d.month >= 8)


def get_tracks(seasons: tuple[int, ...]) -> list[np.ndarray]:
    tr = [t for t in split(load()) if len(t) >= 10 and season(t[0, 0]) in seasons]
    return sorted(tr, key=lambda t: t[0, 0])


def at(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(s, t[:, 0], t[:, k]) for k in (1, 2)], 1)


def pairs(tr: list[np.ndarray]) -> list[tuple]:
    """Index pairs with 40+ min shared, median separation 3 to 60 km."""
    out = []
    for i, a in enumerate(tr):
        for j in range(i + 1, len(tr)):
            b = tr[j]
            if b[0, 0] > a[-1, 0]:
                break
            lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
            if hi - lo < 2400:
                continue
            s = np.arange(lo, hi, 120)
            d = float(np.median(np.hypot(*(at(a, s) - at(b, s)).T)))
            if 3 <= d < 60:
                out.append((i, j, lo, hi, d))
    return out


def hist(a: np.ndarray, b: np.ndarray, tt: np.ndarray) -> np.ndarray:
    """A's calls relative to the arrival of each of B's calls."""
    arr = b + tt
    lag = (a[:, None] - arr[None, :]).ravel()
    return np.histogram(lag, BINS)[0]


def timing(
    tr: list[np.ndarray], ps: list[tuple], rng: np.random.Generator, draws: int = 200
):
    """Observed and null lag histograms per distance band, both directions."""
    obs = np.zeros((len(DIST), len(BINS) - 1))
    null = np.zeros((draws, len(DIST), len(BINS) - 1))
    for i, j, lo, hi, d in ps:
        k = next(q for q, (u, v) in enumerate(DIST) if u <= d < v)
        x, y = (t[(t[:, 0] >= lo) & (t[:, 0] <= hi)] for t in (tr[i], tr[j]))
        if len(x) < 5 or len(y) < 5:
            continue
        for a, b, tb in ((x, y, tr[i]), (y, x, tr[j])):
            tt = np.hypot(*(at(tb, b[:, 0]) - b[:, 1:]).T) / C
            obs[k] += hist(a[:, 0], b[:, 0], tt)
            for r in range(draws):
                s = rng.uniform(120, 900) * rng.choice([-1, 1])
                null[r, k] += hist(a[:, 0], lo + (b[:, 0] - lo + s) % (hi - lo), tt)
    return obs, null


def rapid(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """More than 3 calls in the last 5 min, as in Helble 2023."""
    return np.searchsorted(t[:, 0], s, "right") - np.searchsorted(t[:, 0], s - 300) > 3


def contagion(tr: list[np.ndarray], ps: list[tuple], rng: np.random.Generator) -> None:
    hits = {k: [] for k in DIST}
    base = {k: [] for k in DIST}
    for i, j, lo, hi, _ in ps:
        for a, b in ((tr[i], tr[j]), (tr[j], tr[i])):
            s = np.arange(lo + 1200, hi - 600, 60)
            if len(s) < 5:
                continue
            rb, ra = rapid(b, s), rapid(a, s)
            on = np.flatnonzero(rb[1:] & ~rb[:-1]) + 1
            on = [
                o
                for o in on
                if not rb[max(0, o - 15) : o].any()
                and not ra[max(0, o - 5) : o + 1].any()
            ]
            for o in on:
                d = float(np.hypot(*(at(a, s[o : o + 1]) - at(b, s[o : o + 1])).T)[0])
                k = next((q for q in DIST if q[0] <= d < q[1]), None)
                if k is None:
                    continue
                hits[k].append(ra[o + 1 : o + 11].any())
                calm = [c for c in range(15, len(s)) if abs(c - o) >= 20 and not rb[c - 15 : c + 1].any()
                        and not ra[c - 5 : c + 1].any()]  # fmt: skip
                if calm:
                    base[k].append(np.mean([ra[c + 1 : c + 11].any() for c in calm]))
    for k in DIST:
        print("  ", k, "km: B turns rapid", len(hits[k]), "A follows in 10 min", np.mean(hits[k]).round(3) if hits[k] else None,
              "| same pair, calm times", np.mean(base[k]).round(3) if base[k] else None, "n", len(base[k]))  # fmt: skip


def silence(tr: list[np.ndarray]) -> None:
    """Chance per 5 min that a focal-area whale makes its last call, by nearest caller."""
    x0, x1 = (
        (v - LON0) * 111.32 * np.cos(np.radians(LAT0)) for v in (-160.02, -159.87)
    )
    y0, y1 = ((v - LAT0) * 110.75 for v in (22.38, 22.74))
    bands = ((1, 5), (5, 10), (10, 15), (15, 25), (25, 60))
    n = np.zeros((2, len(bands)))
    e = np.zeros((2, len(bands)))
    start = np.array([t[0, 0] for t in tr])
    end = np.array([t[-1, 0] for t in tr])
    for i, a in enumerate(tr):
        for s in np.arange(a[0, 0] + 1800, a[-1, 0] + 300, 300):
            u = min(s, a[-1, 0])
            p = at(a, np.array([u]))[0]
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            live = [j for j in np.flatnonzero((start < u) & (end > u + 1800)) if j != i]
            if not live:
                continue
            d = min(float(np.hypot(*(at(tr[j], np.array([u]))[0] - p))) for j in live)
            k = next((q for q, (lo, hi) in enumerate(bands) if lo <= d < hi), None)
            if k is None:
                continue
            r = int(rapid(a, np.array([u]))[0])
            n[r, k] += 1
            e[r, k] += s > a[-1, 0]
    for r, name in enumerate(("nominal", "rapid")):
        print("  ", name, [(b, int(n[r, q]), int(e[r, q]), round(float(e[r, q] / max(n[r, q], 1)), 4))
                           for q, b in enumerate(bands)])  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(0)
    tr = get_tracks(DISCOVERY)
    ps = pairs(tr)
    print(
        "tracks",
        len(tr),
        "pairs",
        len(ps),
        "by km",
        [sum(u <= p[4] < v for p in ps) for u, v in DIST],
    )
    obs, null = timing(tr, ps, rng)
    np.set_printoptions(linewidth=170)
    for k, band in enumerate([*DIST, "all"]):
        o = obs[k] if k < len(DIST) else obs.sum(0)
        z = null[:, k] if k < len(DIST) else null.sum(1)
        m, s = z.mean(0), z.std(0) + 1e-9
        print("\n", band, "km, lag of A's call after B's boing arrives, 10 s bins")
        half = len(BINS) // 2
        for name, sl in (
            ("0 to 300 s", slice(half, None)),
            ("-300 to 0 s", slice(0, half)),
        ):
            print("  ", name, "ratio", (o[sl] / np.maximum(m[sl], 1)).round(2))
            print("  ", name, "z    ", ((o[sl] - m[sl]) / s[sl]).round(1))
    print("\nContagion of rapid calling")
    contagion(tr, ps, rng)
    print(
        "\nLast call per 5 min, nearest caller still calling 30 min later (band, bins, ends, rate)"
    )
    silence(tr)


if __name__ == "__main__":
    sys.exit(main())
