"""Discovery seasons only: is the dip after a boing arrives real waiting, or missed detections?"""

from pathlib import Path

import matplotlib
import numpy as np
from explore import C, DISCOVERY, at, get_tracks, pairs

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parents[2] / "data" / "pmrf"
LAG = np.arange(-120, 121, 4)
KM = np.arange(5, 61, 5)


def gather(tr, ps, rng, draws=40):
    """Counts by distance and emission lag (A's call time minus B's), real and slid."""
    real = np.zeros((len(KM) - 1, len(LAG) - 1))
    null = np.zeros((draws, *real.shape))
    for i, j, lo, hi, _ in ps:
        x, y = (t[(t[:, 0] >= lo) & (t[:, 0] <= hi)] for t in (tr[i], tr[j]))
        if len(x) < 5 or len(y) < 5:
            continue
        for a, b, tb in ((x, y, tr[i]), (y, x, tr[j])):
            d = np.hypot(*(at(tb, b[:, 0]) - b[:, 1:]).T)
            for r in range(draws + 1):
                bt = b[:, 0]
                if r:
                    s = rng.uniform(120, 900) * rng.choice([-1, 1])
                    bt = lo + (bt - lo + s) % (hi - lo)
                lag = a[:, 0][:, None] - bt[None, :]
                m = np.abs(lag) < 120
                h = np.histogram2d(np.broadcast_to(d, lag.shape)[m], lag[m], [KM, LAG])[
                    0
                ]
                if r:
                    null[r - 1] += h
                else:
                    real += h
    return real, null


def waits(tr, ps) -> None:
    """When B's boing lands just before A is due, does A call late, or skip a whole cycle?"""
    rows = []
    for i, j, lo, hi, _ in ps:
        for a, b in ((tr[i], tr[j]), (tr[j], tr[i])):
            t = a[:, 0]
            arr = b[:, 0] + np.hypot(*(at(a, b[:, 0]) - b[:, 1:]).T) / C
            gap = np.diff(t)
            for k in range(3, len(gap)):
                if not lo <= t[k] <= hi:
                    continue
                past = gap[k - 3 : k]
                if past.min() < 180 or past.max() > 720 or np.ptp(past) > 90:
                    continue
                due = t[k] + np.median(past)
                near = arr[(arr > t[k] + 20) & (arr < due + 200)]
                if len(near) == 0:
                    continue
                rel = near - due
                rel = rel[np.argmin(np.abs(rel + 10))]
                rows.append((rel, (t[k + 1] - due), np.median(past)))
    r = np.array(rows)
    print("steady cycles", len(r))
    for lo, hi in (
        (-150, -100),
        (-100, -60),
        (-60, -40),
        (-40, -20),
        (-20, 0),
        (0, 20),
        (20, 60),
        (60, 150),
    ):
        q = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        late = q[:, 1]
        skip = (late > 0.7 * q[:, 2]) & (late < 1.4 * q[:, 2])
        ok = np.abs(late) < 0.5 * q[:, 2]
        print(f"  boing lands {lo} to {hi} s from due time: n {len(q)}",
              "median lateness", np.median(late[ok]).round(1), "mean", late[ok].mean().round(1),
              "se", (late[ok].std() / np.sqrt(ok.sum())).round(1), "skipped a cycle", skip.mean().round(3))  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(1)
    tr = get_tracks(DISCOVERY)
    ps = pairs(tr)
    real, null = gather(tr, ps, rng)
    m = null.mean(0)
    ratio = real / np.maximum(m, 1)
    np.set_printoptions(linewidth=220, suppress=True)
    mid = (LAG[:-1] + LAG[1:]) / 2
    print("lag mid", mid[30:].astype(int))
    for k in range(len(KM) - 1):
        print(
            KM[k],
            "-",
            KM[k + 1],
            "travel s",
            round((KM[k] + 2.5) / C),
            "n/bin",
            m[k].mean().round(0),
            ratio[k, 30:].round(2),
        )
    # Deepest 20 s dip after zero, per distance, against travel time.
    w = np.ones(5) / 5
    dip = []
    for k in range(len(KM) - 1):
        sm = np.convolve(real[k, 30:], w, "valid") / np.convolve(m[k, 30:], w, "valid")
        dip.append(mid[30:][2:-2][sm.argmin()])
    print(
        "centre of deepest dip, s",
        dict(zip(KM[:-1].tolist(), np.array(dip).tolist(), strict=False)),
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.pcolormesh(LAG, KM, ratio, cmap="RdBu_r", vmin=0.7, vmax=1.3)
    y = np.array([5, 60])
    for sign in (-1, 1):
        ax.plot(sign * y / C, y, "k--", lw=1)
        ax.plot(sign * (y / C + 20), y, "k:", lw=1)
    ax.set(xlabel="A calls this many s after B calls", ylabel="km apart",
           title="Discovery seasons: calls relative to chance. Dashed: sound arrives. Dotted: 20 s later")  # fmt: skip
    fig.colorbar(im)
    fig.savefig(OUT / "attack.png", dpi=110)
    waits(tr, ps)


if __name__ == "__main__":
    main()
