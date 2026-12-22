"""Repaired, locked test of MK1 in PREREG.md. Usage: confirm2.py discovery | confirmation"""

import sys
from collections import defaultdict

import numpy as np
from confirm import best, directed, grid, slid
from controls import slow_at
from explore import C, DISCOVERY, get_tracks, pairs

SLIDES = 40
BOOTS = 2000


def between(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> int:
    return int((np.searchsorted(a, hi) - np.searchsorted(a, lo)).clip(0).sum())


def windows(
    a: np.ndarray, bt: np.ndarray, km: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    """After arrival and before arrival (far pairs), then after arrival (all pairs)."""
    b, d = bt[keep], km[keep]
    arr = b + d / C
    f = (d >= 30) & (d < 60)
    return np.array([
        between(a, arr[f] + 10, arr[f] + 40),
        between(a, b[f] + 10, arr[f] - 3),
        between(a, arr + 10, arr + 40),
    ], float)  # fmt: skip


def cycles(
    t: np.ndarray, ev: np.ndarray, lo: float, hi: float, near: tuple[float, float]
) -> np.ndarray:
    """Steady cycles: event near due time (1), event 60 to 150 s before (2), other (0); lateness; gap."""
    gap = np.diff(t)
    ev = np.sort(ev)
    out = []
    for k in range(3, len(gap)):
        past = gap[k - 3 : k]
        if (
            not lo <= t[k] <= hi
            or past.min() < 180
            or past.max() > 720
            or np.ptp(past) > 90
        ):
            continue
        g = float(np.median(past))
        due = t[k] + g
        e = ev[(ev > max(t[k] + 20, due - 150)) & (ev < due + 150)] - due
        if len(e):
            kind = (
                1
                if ((e >= near[0]) & (e < near[1])).any()
                else 2
                if ((e < -60).any() and not ((e >= -60) & (e < 0)).any())
                else 0
            )
            out.append((kind, t[k + 1] - due, g))
    return np.array(out).reshape(-1, 3)


def skip_sums(q: np.ndarray) -> np.ndarray:
    s = (q[:, 1] > 0.7 * q[:, 2]) & (q[:, 1] < 1.4 * q[:, 2])
    n = q[:, 0] == 1
    return np.array([s[n].sum(), n.sum(), s[~n].sum(), (~n).sum()], float)


def late_sums(q: np.ndarray) -> np.ndarray:
    k = np.abs(q[:, 1]) < 0.5 * q[:, 2]
    u, v = k & (q[:, 0] == 1), k & (q[:, 0] == 2)
    return np.array([q[u, 1].sum(), u.sum(), q[v, 1].sum(), v.sum()], float)


def contrast(x: np.ndarray) -> np.ndarray:
    return x[..., 0] / x[..., 1] - x[..., 2] / x[..., 3]


def main() -> None:
    which = sys.argv[1]
    seasons = DISCOVERY if which == "discovery" else (2016, 2017)
    rng = np.random.default_rng(23)
    tr = get_tracks(seasons)
    items = list(directed(tr, pairs(tr)))
    days = sorted({x[5] for x in items})
    ix = {d: n for n, d in enumerate(days)}
    yr = np.array([next(x[6] for x in items if x[5] == d) for d in days])
    nd = len(days)
    print(which, "tracks", len(tr), "directed pairs", len(items), "days", nd)
    seen, null = np.zeros((2, nd, 3)), np.zeros((2, nd, 3))
    gr, gn = defaultdict(lambda: 0), defaultdict(lambda: 0)
    sk, sk0 = np.zeros((2, nd, 4)), np.zeros((2, nd, 4))
    lt = np.zeros((nd, 4))
    for a, b, km, lo, hi, day, _, ta in items:
        n = ix[day]
        for r in range(SLIDES + 1):
            bt = slid(b, lo, hi, rng) if r else b
            slow = slow_at(ta, bt)
            for g, keep in enumerate((slow, ~slow)):
                w = windows(a, bt, km, keep)
                if r:
                    null[g, n] += w / SLIDES
                else:
                    seen[g, n] += w
            h = grid(a, bt[slow], km[slow])
            if r:
                gn[n] = gn[n] + h / SLIDES
            else:
                gr[n] = gr[n] + h
            if r <= 10:
                tt = km / C
                q = cycles(ta, bt + tt, lo, hi, (-40, -10))
                # Mirror: the listener's calls, moved back by travel time, against the caller's cycles.
                shift = 0.0 if not r else rng.uniform(120, 900) * rng.choice([-1, 1])
                back = lo + (a - lo + shift) % (hi - lo) - np.interp(a, b, tt)
                m = cycles(b, back, lo, hi, (10, 40))
                for v, z in enumerate((q, m)):
                    if r:
                        sk0[v, n] += skip_sums(z) / 10
                    else:
                        sk[v, n] += skip_sums(z)
                if not r:
                    lt[n] += late_sums(q)
    picks = rng.integers(0, nd, (BOOTS, nd))

    def ci(v: np.ndarray) -> list[float]:
        return np.nanpercentile(v, [2.5, 97.5]).round(4).tolist()

    ok = []
    for g, name in enumerate(("slow", "fast")):
        s, z = seen[g], null[g]

        def rel(p, s=s, z=z):
            u, v = s[p].sum(-2), z[p].sum(-2)
            return (u[..., 0] / v[..., 0]) / (u[..., 1] / v[..., 1])

        def dip(p, s=s, z=z):
            return s[p].sum(-2)[..., 2] / z[p].sum(-2)[..., 2]

        every = np.arange(nd)
        by = {
            int(y): round(float(rel(np.flatnonzero(yr == y))), 3)
            for y in sorted(set(yr))
        }
        byd = {
            int(y): round(float(dip(np.flatnonzero(yr == y))), 3)
            for y in sorted(set(yr))
        }
        c = ci(rel(picks))
        print(f"1 {name}: after/before arrival {rel(every):.3f} 95% {c} by season {by}")
        print(f"  {name}: before arrival alone {s[:, 1].sum() / z[:, 1].sum():.3f} | dip, all distances {dip(every):.3f}",
              f"95% {ci(dip(picks))} by season {byd} counts {int(s[:, 2].sum())} of {z[:, 2].sum():.0f}")  # fmt: skip
        if name == "slow":
            ok.append(c[1] < 1 and max(by.values()) < 1)
    zero = np.zeros_like(next(iter(gr.values())))
    r = np.array([gr[n] if n in gr else zero for n in range(nd)])
    z = np.array([gn[n] if n in gn else zero for n in range(nd)])
    f = best(r.sum(0), z.sum(0))
    bt = [best(r[p].sum(0), z[p].sum(0)) for p in picks[:300]]
    c = ci(np.array([x[1] for x in bt]))
    print(
        f"2 slowness {f[1]:.2f} s/km 95% {c} start {f[2]:.0f} s, deepest ratio {f[0]:.3f}, includes 0.67: {c[0] <= 0.67 <= c[1]}"
    )
    ok.append(c[0] >= 0.2 and c[1] <= 1.2)
    good = []
    for v, name in enumerate(("listener", "caller")):
        base = contrast(sk0[v].sum(0))
        c = ci(contrast(sk[v][picks].sum(1)) - contrast(sk0[v][picks].sum(1)))
        print(
            f"3 {name}: extra skipped {contrast(sk[v].sum(0)) - base:.4f} 95% {c} cycles near {int(sk[v][:, 1].sum())}"
        )
        good.append(c[1] < 0.015)
    ok.append(all(good))
    c = ci(contrast(lt[picks].sum(1)))
    print(f"4 later by {contrast(lt.sum(0)):.2f} s 95% {c}")
    ok.append(c[0] > 0)
    print(
        "RULES PASSED",
        dict(zip((1, 2, 3, 4), [bool(o) for o in ok], strict=True)),
        "ALL",
        all(ok),
    )


if __name__ == "__main__":
    main()
