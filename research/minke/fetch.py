"""Fetch Kauai minke and fin whale call positions from the public OBIS API (CC BY-NC 4.0).

Sources: doi.org/10.82144/505c7146 (minke), doi.org/10.82144/bc1e1512 (fin).
Run: .venv/bin/python research/minke/fetch.py
"""

import csv
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.obis.org/v3/occurrence"
BOX = "POLYGON((-161.5 21,-158.5 21,-158.5 24,-161.5 24,-161.5 21))"
SETS = {
    "minke": ("Balaenoptera acutorostrata", "2190"),
    "fin": ("Balaenoptera physalus", "2324"),
}
OUT = Path(__file__).parents[2] / "data" / "pmrf"


def get(params: dict) -> dict:
    """One API page, retried with growing waits."""
    url = f"{API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
                zipped = r.headers.get("Content-Encoding") == "gzip"
                return json.loads(gzip.decompress(raw) if zipped else raw)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * 2**attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (species, code) in SETS.items():
        params = {
            "scientificname": species,
            "geometry": BOX,
            "size": 5000,
            "fields": "id,catalogNumber,eventDate,decimalLatitude,decimalLongitude",
        }
        rows: dict = {}
        while True:
            page = get(params)["results"]
            if not page:
                break
            for r in page:
                num = str(r.get("catalogNumber", ""))
                if num.startswith(code + "_"):
                    rows[num] = (
                        r["eventDate"],
                        r["decimalLatitude"],
                        r["decimalLongitude"],
                    )
            params["after"] = page[-1]["id"]
        print(name, len(rows), flush=True)
        with (OUT / f"{name}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "time", "lat", "lon"])
            for k in sorted(rows, key=lambda k: int(k.split("_")[1])):
                w.writerow([k, *rows[k]])


if __name__ == "__main__":
    main()
