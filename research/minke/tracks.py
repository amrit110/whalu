"""Split the published minke table into whale tracks and count encounters. No outcomes here."""

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DATA = Path(__file__).parents[2] / "data" / "pmrf"
LAT0, LON0 = 22.5, -159.9
GAP_S = 40 * 60


def load(name: str = "minke") -> np.ndarray:
    """Rows in file order: unix time, east km, north km."""
    out = []
    with (DATA / f"{name}.csv").open() as fh:
        for r in csv.DictReader(fh):
            t = datetime.fromisoformat(r["time"].rstrip("Z")).replace(
                tzinfo=timezone.utc
            )
            out.append((
                t.timestamp(),
                (float(r["lon"]) - LON0) * 111.32 * np.cos(np.radians(LAT0)),
                (float(r["lat"]) - LAT0) * 110.75,
            ))  # fmt: skip
    return np.array(out)


def split(rows: np.ndarray, jump_km: float = 3.0) -> list[np.ndarray]:
    """Cut where file order goes back in time, waits over 40 min, or jumps in space."""
    d = np.diff(rows, axis=0)
    far = np.hypot(d[:, 1], d[:, 2]) > jump_km + 0.005 * np.clip(d[:, 0], 0, None)
    cut = np.flatnonzero((d[:, 0] < 0) | (d[:, 0] > GAP_S) | far) + 1
    return np.split(rows, cut)


def main() -> None:
    for name in ("minke", "fin"):
        rows = load(name)
        d = np.diff(rows, axis=0)
        km = np.hypot(d[:, 1], d[:, 2])
        print("\n==", name, len(rows))
        print(
            "steps back in time",
            int((d[:, 0] < 0).sum()),
            "waits over 40 min",
            int((d[:, 0] > GAP_S).sum()),
        )
        ok = (d[:, 0] >= 0) & (d[:, 0] <= GAP_S)
        print(
            "forward steps, km percentiles 50 90 99 99.9",
            np.percentile(km[ok], [50, 90, 99, 99.9]).round(2),
        )
        print(
            "gap s percentiles",
            np.percentile(d[ok, 0], [1, 5, 25, 50, 75, 95]).round(0),
        )
        tr = split(rows)
        n = np.array([len(t) for t in tr])
        print(
            "tracks",
            len(tr),
            "with 10+",
            (n >= 10).sum(),
            "20+",
            (n >= 20).sum(),
            "calls in 10+",
            n[n >= 10].sum(),
        )
        big = [t for t in tr if len(t) >= 10]
        speed = [
            np.hypot(*(t[-1, 1:] - t[0, 1:])) / max(t[-1, 0] - t[0, 0], 1) * 1000
            for t in big
        ]
        print("net speed m/s 5 50 95", np.percentile(speed, [5, 50, 95]).round(2),
              "hours 5 50 95", np.percentile([(t[-1, 0] - t[0, 0]) / 3600 for t in big], [5, 50, 95]).round(1))  # fmt: skip
        big.sort(key=lambda t: t[0, 0])
        near = {2: 0, 5: 0, 10: 0, 20: 0}
        pairs, seasons = 0, {}
        for i, a in enumerate(big):
            for b in big[i + 1 :]:
                if b[0, 0] > a[-1, 0]:
                    break
                lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
                if hi - lo < 1200:
                    continue
                pairs += 1
                s = np.arange(lo, hi, 60)
                gap = np.hypot(
                    *(
                        np.interp(s, a[:, 0], a[:, k]) - np.interp(s, b[:, 0], b[:, k])
                        for k in (1, 2)
                    )
                )
                for k in near:
                    near[k] += int(gap.min() < k)
                y = datetime.fromtimestamp(lo, timezone.utc)
                y = y.year + (y.month >= 8)
                if gap.min() < 10:
                    seasons[y] = seasons.get(y, 0) + 1
        print(
            "pairs calling together 20+ min", pairs, "closest approach under km", near
        )
        print("pairs under 10 km by season", dict(sorted(seasons.items())))


if __name__ == "__main__":
    main()
