"""Build whale-calls-visual.html from measured values, slow listeners only.

Run: PYTHONPATH=. .venv/bin/python research/minke/visual_data.py
"""

import json
from pathlib import Path

import numpy as np
from confirm import directed, slid
from controls import slow_at
from explore import C, get_tracks, pairs

KM = np.arange(0, 61, 5)
LAG = np.arange(0, 141, 4)
REL = np.arange(-12, 91, 3)
SLIDES = 40
FIN = [0.991, 0.975, 1.010]  # followups.py, FU2


def spread(s: np.ndarray, z: np.ndarray, p: np.ndarray) -> list:
    """Ratio with a 95% interval from resampled days, along the last axis."""
    with np.errstate(invalid="ignore", divide="ignore"):
        b = s[p].sum(1) / z[p].sum(1)
        mid = s.sum(0) / z.sum(0)
    lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
    return np.stack([mid, lo, hi]).round(4).tolist()


def measure(seasons: tuple[int, ...], rng: np.random.Generator) -> dict:
    tr = get_tracks(seasons)
    items = list(directed(tr, pairs(tr)))
    days = sorted({x[5] for x in items})
    ix = {d: i for i, d in enumerate(days)}
    curve = np.zeros((2, 4, len(days), len(REL) - 1))
    field = np.zeros((2, len(KM) - 1, len(LAG) - 1))
    dose = np.zeros((2, len(days), 3))
    sparks: list[tuple[float, float]] = []
    for a, b, km, lo, hi, day, _, ta in items:
        for r in range(SLIDES + 1):
            bt = slid(b, lo, hi, rng) if r else b
            q = slow_at(ta, bt)
            lag = a[:, None] - bt[q][None, :]
            d = np.broadcast_to(km[q], lag.shape)
            k, w = int(r > 0), 1 / SLIDES if r else 1.0
            m = (lag >= 0) & (lag < LAG[-1])
            field[k] += w * np.histogram2d(d[m], lag[m], [KM, LAG])[0]
            # Recorders can miss calls that overlap, so the first 10 s after a call are left out.
            m = (lag >= 10) & (lag < 200) & (d < 60)
            rel, dist = lag[m] - d[m] / C, d[m]
            for v in range(4):
                g = np.ones(len(rel), bool) if v == 0 else (dist // 20 == v - 1)
                curve[k, v, ix[day]] += w * np.histogram(rel[g], REL)[0]
            g = (rel >= 10) & (rel < 40) & (dist >= 3)
            dose[k, ix[day]] += w * np.bincount(
                (dist[g] // 20).astype(int), minlength=3
            )
            if not r:
                u = (lag >= 10) & (lag < LAG[-1]) & (d < 60)
                sparks += [
                    (float(x), float(y)) for x, y in zip(d[u], lag[u], strict=True)
                ]
    p = rng.integers(0, len(days), (2000, len(days)))
    return {
        "tracks": len(tr), "days": len(days), "field": field, "sparks": sparks,
        "curve": spread(curve[0, 0], curve[1, 0], p),
        "bands": [spread(curve[0, v], curve[1, v], p)[0] for v in (1, 2, 3)],
        "dose": spread(dose[0], dose[1], p),
        "all": spread(dose[0].sum(1, keepdims=True), dose[1].sum(1, keepdims=True), p),
    }  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(5)
    late, early = measure((2016, 2017), rng), measure((2013, 2014, 2015), rng)
    seen, null = late["field"]
    s = late["sparks"]
    pick = rng.choice(len(s), 6000, replace=False)
    out = {
        "km": KM.tolist(), "lag": LAG.tolist(), "rel": REL.tolist(), "fin": FIN,
        "field": (seen / np.maximum(null, 1)).round(3).tolist(), "n": null.round(0).tolist(),
        "late": {k: late[k] for k in ("tracks", "days", "curve", "bands", "dose", "all")},
        "early": {k: early[k] for k in ("tracks", "days", "curve", "dose", "all")},
        "sparks": [[round(s[i][0], 1), round(s[i][1]), round(float(g), 3)]
                   for i, g in zip(pick, rng.random(len(pick)), strict=True)],
    }  # fmt: skip
    here = Path(__file__).parent
    page = (here / "visual_template.html").read_text()
    page = page.replace("__DATA__", json.dumps(out, separators=(",", ":")))
    (here / "whale-calls-visual.html").write_text(page)
    for name, x in (("late", late), ("early", early)):
        print(name, x["tracks"], x["days"], "all", x["all"], "dose", x["dose"])


if __name__ == "__main__":
    main()
