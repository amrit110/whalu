"""Locked confirmation of MK1 in PREREG.md. Usage: confirm.py discovery | confirmation"""

import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from explore import C, DISCOVERY, at, get_tracks, pairs, season

WINDOW = (10.0, 40.0)
SLOW = np.arange(0, 1.51, 0.05)
START = np.arange(0, 61, 5)
KM = np.arange(15, 61, 3)
LAGS = np.arange(0, 201, 5)


def slid(b: np.ndarray, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    s = rng.uniform(120, 900) * rng.choice([-1, 1])
    return lo + (b - lo + s) % (hi - lo)


def directed(tr, ps):
    """Each listener A and caller B: A's times, B's times, travel times, km, limits, day, season."""
    for i, j, lo, hi, _ in ps:
        x, y = (t[(t[:, 0] >= lo) & (t[:, 0] <= hi)] for t in (tr[i], tr[j]))
        if len(x) < 5 or len(y) < 5:
            continue
        day = datetime.fromtimestamp(lo, timezone.utc).date()
        for a, b, ta in ((x, y, tr[i]), (y, x, tr[j])):
            km = np.hypot(*(at(ta, b[:, 0]) - b[:, 1:]).T)
            yield a[:, 0], b[:, 0], km, lo, hi, day, season(lo), ta[:, 0]


def in_window(a: np.ndarray, arr: np.ndarray) -> int:
    arr = np.sort(arr)
    return int(
        (
            np.searchsorted(arr, a - WINDOW[0], "right")
            - np.searchsorted(arr, a - WINDOW[1], "right")
        ).sum()
    )


def grid(a: np.ndarray, bt: np.ndarray, km: np.ndarray) -> np.ndarray:
    lag = a[:, None] - bt[None, :]
    m = (lag >= 0) & (lag < LAGS[-1])
    return np.histogram2d(np.broadcast_to(km, lag.shape)[m], lag[m], [KM, LAGS])[0]


def best(real: np.ndarray, null: np.ndarray) -> tuple[float, float, float]:
    """Slowness and start delay of the deepest 30 s window."""
    mid = (KM[:-1] + KM[1:]) / 2
    cr, cn = (np.pad(np.cumsum(x, 1), ((0, 0), (1, 0))) for x in (real, null))
    top = (9.0, 0.0, 0.0)
    for s in SLOW:
        for q in START:
            lo = mid * s + q
            r = n = 0.0
            for k in range(len(mid)):
                u = np.interp([lo[k], lo[k] + 30], LAGS, cr[k])
                v = np.interp([lo[k], lo[k] + 30], LAGS, cn[k])
                r, n = r + u[1] - u[0], n + v[1] - v[0]
            top = min(top, (r / n, float(s), float(q)))
    return top


def cycles(ta: np.ndarray, arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Steady cycles: when a boing landed relative to due time, lateness, usual gap."""
    gap = np.diff(ta)
    arr = np.sort(arr)
    out = []
    for k in range(3, len(gap)):
        past = gap[k - 3 : k]
        if (
            not lo <= ta[k] <= hi
            or past.min() < 180
            or past.max() > 720
            or np.ptp(past) > 90
        ):
            continue
        g = float(np.median(past))
        due = ta[k] + g
        near = arr[(arr > ta[k] + 20) & (arr < due + 150)] - due
        near = near[near > -150]
        if len(near):
            hit = ((near >= -40) & (near < -10)).any()
            out.append((float(hit), ta[k + 1] - due, g))
    return np.array(out).reshape(-1, 3)


def main() -> None:
    which = sys.argv[1]
    seasons = DISCOVERY if which == "discovery" else (2016, 2017)
    draws = 200 if which == "discovery" else 1000
    rng = np.random.default_rng(7)
    tr = get_tracks(seasons)
    items = list(directed(tr, pairs(tr)))
    print(
        which,
        "tracks",
        len(tr),
        "directed pairs",
        len(items),
        "days",
        len({x[5] for x in items}),
    )

    # 1. Dip.
    seen, null = defaultdict(int), defaultdict(lambda: np.zeros(draws))
    for a, b, km, lo, hi, _, yr, _ in items:
        n = in_window(a, b + km / C)
        z = np.array(
            [in_window(a, slid(b, lo, hi, rng) + km / C) for _ in range(draws)]
        )
        for key in ("all", yr):
            seen[key] += n
            null[key] += z
    for key in seen:
        z = null[key]
        print("1 dip", key, "seen", seen[key], "expected", round(z.mean()), "ratio", round(seen[key] / z.mean(), 3),
              "z", round((seen[key] - z.mean()) / z.std(), 1), "p", (1 + (z <= seen[key]).sum()) / (draws + 1))  # fmt: skip

    # 2. Locked to sound.
    real_d, null_d = defaultdict(lambda: 0), defaultdict(lambda: 0)
    for a, b, km, lo, hi, day, _, _ in items:
        real_d[day] = real_d[day] + grid(a, b, km)
        null_d[day] = (
            null_d[day] + sum(grid(a, slid(b, lo, hi, rng), km) for _ in range(20)) / 20
        )
    days = list(real_d)
    r, n = np.array([real_d[d] for d in days]), np.array([null_d[d] for d in days])
    fit = best(r.sum(0), n.sum(0))
    boot = []
    for _ in range(300):
        q = rng.integers(0, len(days), len(days))
        boot.append(best(r[q].sum(0), n[q].sum(0)))
    print("2 deepest ratio", round(fit[0], 3), "slowness s/km", round(fit[1], 2), "start s", fit[2],
          "slowness 95%", np.percentile([b[1] for b in boot], [2.5, 97.5]).round(2),
          "start 95%", np.percentile([b[2] for b in boot], [2.5, 97.5]))  # fmt: skip

    # 3 and 4. Delayed, not missed.
    by_day = defaultdict(list)
    for _, b, km, lo, hi, day, _, ta in items:
        by_day[day].append(cycles(ta, b + km / C, lo, hi))
    blocks = [np.concatenate(v) for v in by_day.values()]

    def skipped(q: np.ndarray) -> float:
        s = (q[:, 1] > 0.7 * q[:, 2]) & (q[:, 1] < 1.4 * q[:, 2])
        return float(s[q[:, 0] == 1].mean() - s[q[:, 0] == 0].mean())

    def late(q: np.ndarray) -> float:
        k = (q[:, 0] == 1) & (np.abs(q[:, 1]) < 0.5 * q[:, 2])
        return float(q[k, 1].mean())

    full = np.concatenate(blocks)
    bs = [
        skipped(
            np.concatenate(
                [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
            )
        )
        for _ in range(1000)
    ]
    print("3 cycles", len(full), "with boing just before due", int(full[:, 0].sum()),
          "extra skipped share", round(skipped(full), 4), "95%", np.percentile(bs, [2.5, 97.5]).round(4))  # fmt: skip
    m = 100
    z = np.array([
        late(np.concatenate([cycles(ta, slid(b, lo, hi, rng) + km / C, lo, hi) for _, b, km, lo, hi, _, _, ta in items]))
        for _ in range(m)
    ])  # fmt: skip
    print("4 lateness s", round(late(full), 2), "slid", z.mean().round(2), "sd", z.std().round(2),
          "p", (1 + (z >= late(full)).sum()) / (m + 1))  # fmt: skip


if __name__ == "__main__":
    main()
