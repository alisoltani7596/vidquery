#!/usr/bin/env python
"""Print current list prices for the SKUs the GCP demo uses, from the Cloud Billing Catalog API
(authoritative, unlike scraped pricing pages). Uses Application Default Credentials.

    python scripts/gcp_prices.py --region us-central1 --json prices.json

Prints a markdown table (service, SKU description, unit, tiered USD rates). Prices are public
list prices; they ignore free tiers unless a SKU's first tier is $0.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

API = "https://cloudbilling.googleapis.com/v1"

# service display name -> regex on SKU description
WANTED: dict[str, str] = {
    "Cloud Run": r"CPU|Memory|Requests|L4|GPU|Idle|Min Instance",
    "Artifact Registry": r"Storage",
    "Cloud Storage": r"^Standard Storage|Download Worldwide|Class A|Class B",
    "Cloud Logging": r"Log Storage|Ingest",
    "Cloud Monitoring": r"Uptime|Metric Volume|Monitoring API|Alert|Condition|Time Series",
    "Cloud Trace": r"Spans",
    "Cloud Pub/Sub": r"Message Delivery|Throughput",
    "Cloud Build": r"Build time|e2-standard-2|default",
}


def money(price: dict[str, Any]) -> float:
    return int(price.get("units") or 0) + (price.get("nanos") or 0) / 1e9


def list_all(session: Any, url: str, key: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    token = None
    while True:
        q = dict(params, pageSize=5000)
        if token:
            q["pageToken"] = token
        resp = session.get(url, params=q, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        out.extend(data.get(key, []))
        token = data.get("nextPageToken")
        if not token:
            return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", default="us-central1")
    p.add_argument("--json")
    args = p.parse_args()

    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-billing.readonly"]
    )
    session = AuthorizedSession(creds)
    services = list_all(session, f"{API}/services", "services", {})
    by_name = {s["displayName"]: s for s in services}
    rows: list[dict[str, Any]] = []
    for name, pattern in WANTED.items():
        svc = by_name.get(name)
        if svc is None:
            print(f"(service {name!r} not found in the catalog)")
            continue
        skus = list_all(session, f"{API}/{svc['name']}/skus", "skus", {"currencyCode": "USD"})
        for sku in skus:
            regions = sku.get("serviceRegions") or []
            if regions and args.region not in regions and "global" not in regions:
                continue
            desc = sku.get("description", "")
            if not re.search(pattern, desc):
                continue
            for info in sku.get("pricingInfo", [])[:1]:
                expr = info.get("pricingExpression", {})
                tiers = [
                    {"from": t.get("startUsageAmount", 0), "usd": money(t.get("unitPrice", {}))}
                    for t in expr.get("tieredRates", [])
                ]
                rows.append(
                    {
                        "service": name,
                        "sku": desc,
                        "sku_id": sku.get("skuId"),
                        "unit": expr.get("usageUnitDescription", expr.get("usageUnit")),
                        "regions": regions,
                        "tiers": tiers,
                    }
                )
    print("| service | SKU | unit | rates (from: USD) |\n|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["service"], r["sku"])):
        rates = "; ".join(f"{t['from']:g}: {t['usd']:.10g}" for t in r["tiers"])
        print(f"| {r['service']} | {r['sku']} | {r['unit']} | {rates} |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
