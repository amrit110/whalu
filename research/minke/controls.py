"""Discovery only: is the dip there in slow callers, near the array, and can the test spot missed calls?"""

import numpy as np
from confirm import KM, LAGS, WINDOW, best, cycles, directed, slid
from explore import C, DISCOVERY, get_tracks, pairs
from tracks import LAT0, LON0

X = [(v - LON0) * 111.32 * np.cos(np.radians(LAT0)) for v in (-160.02, -159.87)]
Y = [(v - LAT0) * 110.75 for v in (22.38, 22.74)]


def slow_at(ta: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Was the listener's last finished gap 2 min or longer at time s?"""
    k = np.searchsorted(ta, s, "right") - 1
    ok = k >= 1
    k = np.clip(k, 1, len(ta) - 1)
    return ok & (ta[k] - ta[k - 1] >= 120)


def hits(a: np.ndarray, arr: np.ndarray) -> int:
    lo = np.searchsorted(a, arr + WINDOW[0])
    return int((np.searchsorted(a, arr + WINDOW[1]) - lo).sum())


def grid(a: np.ndarray, bt: np.ndarray, km: np.ndarray) -> np.ndarray:
    lag = a[:, None] - bt[None, :]
    m = (lag >= 0) & (lag < LAGS[-1])
    return np.histogram2d(np.broadcast_to(km, lag.shape)[m], lag[m], [KM, LAGS])[0]


def main() -> None:
    rng = np.random.default_rng(11)
    tr = get_tracks(DISCOVERY)
    ps = pairs(tr)
    items = list(directed(tr, ps))
    where = []
    for i, j, lo, hi, _ in ps:
        x, y = (t[(t[:, 0] >= lo) & (t[:, 0] <= hi)] for t in (tr[i], tr[j]))
        if len(x) < 5 or len(y) < 5:
            continue
        for t in (x, y):
            m = np.median(t[:, 1:], 0)
            dx = max(X[0] - m[0], 0, m[0] - X[1])
            dy = max(Y[0] - m[1], 0, m[1] - Y[1])
            where.append(float(np.hypot(dx, dy)))
    where = np.array(where)
    print(
        "listener km outside focal box, quartiles",
        np.percentile(where, [25, 50, 75]).round(1),
    )

    groups = {
        "slow listener": lambda n, s: s,
        "fast listener": lambda n, s: ~s,
        "slow, listener in box": lambda n, s: s & (where[n] == 0),
        "slow, 0 to 10 km out": lambda n, s: s & (0 < where[n] < 10),
        "slow, 10+ km out": lambda n, s: s & (where[n] >= 10),
    }
    draws = 60
    for name, keep in groups.items():
        seen, null = 0, np.zeros(draws)
        g, h = 0, 0
        for n, (a, b, km, lo, hi, _, _, ta) in enumerate(items):
            for r in range(draws + 1):
                bt = slid(b, lo, hi, rng) if r else b
                q = keep(n, slow_at(ta, bt + km / C))
                if not q.any():
                    continue
                v = hits(a, bt[q] + km[q] / C)
                if r:
                    null[r - 1] += v
                    if r <= 15:
                        h = h + grid(a, bt[q], km[q]) / 15
                else:
                    seen += v
                    g = g + grid(a, bt[q], km[q])
        f = best(g, h)
        print(f"{name}: seen {seen} expected {null.mean():.0f} ratio {seen / null.mean():.3f}",
              f"z {(seen - null.mean()) / null.std():.1f} | deepest {f[0]:.3f} slowness {f[1]:.2f} start {f[2]:.0f}")  # fmt: skip

    # Plant missed calls, or delays, into uncoupled data; then ask criteria 3 and 4.
    def report(name: str, change) -> None:
        extra, late = [], []
        for _ in range(12):
            rows = []
            for a, b, km, lo, hi, _, _, ta in items:
                arr = (
                    slid(b, lo, hi, rng) + km / C if name != "real data" else b + km / C
                )
                rows.append(cycles(change(ta, arr), arr, lo, hi))
            q = np.concatenate(rows)
            s = (q[:, 1] > 0.7 * q[:, 2]) & (q[:, 1] < 1.4 * q[:, 2])
            extra.append(s[q[:, 0] == 1].mean() - s[q[:, 0] == 0].mean())
            k = np.abs(q[:, 1]) < 0.5 * q[:, 2]
            late.append(
                q[k & (q[:, 0] == 1), 1].mean() - q[k & (q[:, 0] == 0), 1].mean()
            )
        print(f"{name}: extra skipped {np.mean(extra):.4f} sd {np.std(extra):.4f} | extra lateness s",
              f"{np.mean(late):.2f} sd {np.std(late):.2f}")  # fmt: skip

    def chosen(ta: np.ndarray, arr: np.ndarray, p: float) -> np.ndarray:
        s = np.sort(arr)
        inside = np.searchsorted(s, ta - WINDOW[0], "right") > np.searchsorted(
            s, ta - WINDOW[1]
        )
        return inside & (rng.random(len(ta)) < p)

    report("real data", lambda ta, arr: ta)
    report("uncoupled", lambda ta, arr: ta)
    for p in (0.15, 0.25):
        report(f"{p:.0%} of calls missed", lambda ta, arr, p=p: ta[~chosen(ta, arr, p)])
        report(
            f"{p:.0%} of calls delayed 30 s",
            lambda ta, arr, p=p: np.sort(ta + 30 * chosen(ta, arr, p)),
        )


if __name__ == "__main__":
    main()
