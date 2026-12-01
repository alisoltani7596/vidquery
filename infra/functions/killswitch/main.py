"""Budget kill switch: when spend reaches the budget, stop the llm Cloud Run service.

Triggered by every budget notification on the budget-alerts Pub/Sub topic. When
costAmount >= budgetAmount, the llm service is switched to manual scaling with 0 instances,
which is Cloud Run's documented way to stop a service (a service-level *max instances* of 0
would instead remove the cap). Re-enable by hand (docs/runbook.md):
    gcloud run services update vidquery-llm --region us-central1 --scaling=auto
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any

import functions_framework
import google.auth
from google.auth.transport.requests import AuthorizedSession

PROJECT = os.environ.get("PROJECT_ID", "")
REGION = os.environ.get("REGION", "us-central1")
SERVICE = os.environ.get("SERVICE", "vidquery-llm")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("killswitch")


def decide(notification: dict[str, Any]) -> bool:
    cost = float(notification.get("costAmount", 0.0))
    budget = float(notification.get("budgetAmount", 0.0))
    return budget > 0 and cost >= budget


def stop_service(session: Any, name: str) -> dict[str, Any]:
    url = f"https://run.googleapis.com/v2/{name}"
    current = session.get(url, timeout=30)
    if current.status_code == 404:
        return {"status": "absent"}
    current.raise_for_status()
    scaling = current.json().get("scaling") or {}
    if scaling.get("scalingMode") == "MANUAL" and int(scaling.get("manualInstanceCount", 0)) == 0:
        return {"status": "already-stopped"}
    resp = session.patch(
        url,
        params={"updateMask": "scaling"},
        json={"scaling": {"scalingMode": "MANUAL", "manualInstanceCount": 0}},
        timeout=60,
    )
    resp.raise_for_status()
    return {"status": "stopped", "operation": resp.json().get("name")}


@functions_framework.cloud_event
def on_budget(event: Any) -> None:
    raw = base64.b64decode(event.data["message"]["data"]).decode("utf-8")
    notification = json.loads(raw)
    log.info(json.dumps({"event": "budget", **notification}))
    if not decide(notification):
        return
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    name = f"projects/{PROJECT}/locations/{REGION}/services/{SERVICE}"
    result = stop_service(AuthorizedSession(creds), name)
    log.warning(json.dumps({"event": "killswitch", "service": name, **result}))
