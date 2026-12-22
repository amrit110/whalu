"""Build whale-calls-visual.html from the sealed seasons, slow listeners only.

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


def main() -> None:
    rng = np.random.default_rng(5)
    tr = get_tracks((2016, 2017))
    shape = (len(KM) - 1, len(LAG) - 1)
    seen, null = np.zeros(shape), np.zeros(shape)
    cs, cn = np.zeros(len(REL) - 1), np.zeros(len(REL) - 1)
    sparks = []
    for n, (a, b, km, lo, hi, _, _, ta) in enumerate(directed(tr, pairs(tr))):
        for r in range(SLIDES + 1):
            bt = slid(b, lo, hi, rng) if r else b
            q = slow_at(ta, bt)
            lag = a[:, None] - bt[q][None, :]
            d = np.broadcast_to(km[q], lag.shape)
            m = (lag >= 0) & (lag < LAG[-1])
            h = np.histogram2d(d[m], lag[m], [KM, LAG])[0]
            m = (lag >= 10) & (lag < 200)
            c = np.histogram(lag[m] - d[m] / C, REL)[0]
            if r:
                null += h / SLIDES
                cn += c / SLIDES
            else:
                seen += h
                cs += c
                u = (lag >= 0) & (lag < LAG[-1]) & (d < 60)
                sparks += [
                    (float(x), float(y), n) for x, y in zip(d[u], lag[u], strict=True)
                ]
    pick = rng.choice(len(sparks), min(7000, len(sparks)), replace=False)
    ang = rng.uniform(0, 360, len(pick))
    out = {
        "km": KM.tolist(), "lag": LAG.tolist(), "rel": REL.tolist(),
        "field": (seen / np.maximum(null, 1)).round(3).tolist(),
        "n": null.round(0).tolist(),
        "curve": (cs / cn).round(4).tolist(),
        "total": len(sparks),
        "sparks": [[round(sparks[i][0], 1), round(sparks[i][1]), round(float(g))] for i, g in zip(pick, ang, strict=True)],
    }  # fmt: skip
    here = Path(__file__).parent
    page = (here / "visual_template.html").read_text()
    page = page.replace("__DATA__", json.dumps(out, separators=(",", ":")))
    page = page.replace("__TOTAL__", f"{len(sparks):,}")
    (here / "whale-calls-visual.html").write_text(page)
    k = (REL[:-1] >= 10) & (REL[1:] <= 40)
    print("sparks", len(sparks), "dip 10 to 40", cs[k].sum() / cn[k].sum())
    print(dict(zip(REL[:-1].tolist(), out["curve"], strict=True)))
    print(np.array(out["field"]).round(2))


if __name__ == "__main__":
    main()
