#!/usr/bin/env python
"""Distance error of `vidquery locate` on the demo videos with known locations.

    python scripts/geo_demo_report.py --manifest data/geo_demo_videos.json \
        --results $SCRATCH/vidquery/results/geo-demo --md results/geo-demo.md

Reads <id>.json written by `vidquery locate --out` for each video in the manifest. Errors are
great-circle distances from the estimate as the CLI returns it (rounded to its radius) to the
coordinates on the file's Commons page.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vidquery.geo.geometry import haversine_km


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", type=Path, default=Path("data/geo_demo_videos.json"))
    p.add_argument("--results", type=Path, required=True, help="Directory with <id>.json")
    p.add_argument("--md", type=Path, default=Path("results/geo-demo.md"))
    args = p.parse_args()
    videos = json.loads(args.manifest.read_text())["videos"]
    lines = [
        "# Geolocation demo: Wikimedia Commons videos with known locations",
        "",
        "| video | true location | estimate (lat, lon) | radius km | error km | in radius | "
        "VLM country / city | license, author |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in videos:
        res = json.loads((args.results / f"{v['id']}.json").read_text())
        est = res.get("estimate")
        vlm = res.get("vlm") or {}
        vlm_txt = " / ".join(str(vlm.get(k) or "–") for k in ("country", "city")) if vlm else "–"
        credit = f"[{v['license']}]({v['license_url']}), {v['author']}"
        name = f"[{v['id']}]({v['page']})"
        if est is None:
            lines.append(f"| {name} | {v['location']} | none | – | – | – | {vlm_txt} | {credit} |")
            continue
        err = float(haversine_km(est["lat"], est["lon"], v["lat"], v["lon"]))
        inside = "yes" if err <= est["radius_km"] else "no"
        lines.append(
            f"| {name} | {v['location']} | {est['lat']}, {est['lon']} | {est['radius_km']:g} | "
            f"{err:,.0f} | {inside} | {vlm_txt} | {credit} |"
        )
    lines += [
        "",
        "Error: great-circle distance from the returned (rounded) estimate to the coordinates on "
        "the Commons file page. Frames dominated by people are skipped by `vidquery locate`.",
    ]
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
