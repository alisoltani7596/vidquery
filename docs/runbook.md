# vidquery demo on GCP: runbook

Everything is in project `vidquery-demo`, region `us-central1`. Infrastructure is Terraform
(`infra/terraform`, state in `gs://vidquery-demo-tfstate`); deploys run from GitHub Actions
through Workload Identity Federation (no service account keys exist).

| Piece | Where |
|---|---|
| api (public) | Cloud Run `vidquery-api`: FastAPI, CPU, 0-2 instances |
| llm (private) | Cloud Run `vidquery-llm`: vLLM + L4 (gpu mode) or llama.cpp (cpu mode), 0-1 instance |
| kill switch | Cloud Run function `vidquery-killswitch` on Pub/Sub topic `budget-alerts` |
| library bundle, models, Lance table, agent counter | `gs://vidquery-demo-library` (private) |
| demo media (mp4s, thumbnails) | `gs://vidquery-demo-media` (public read) |
| images | Artifact Registry `us-central1-docker.pkg.dev/vidquery-demo/vidquery` |
| dashboard, alerts, uptime check | Cloud Monitoring, "vidquery demo" |

Workflow settings live in `infra/deploy.env` (committed, non-secret IDs and switches, read by
`infra/load-config.sh`): project, WIF provider, deployer service account, buckets, and the
switches `DEPLOY_ENABLED`, `ENABLE_API`, `LLM_MODE` (`off`/`cpu`/`gpu`), `TEXT_ENCODER_VARIANT`,
`API_CPU`, `API_MEMORY`, plus `LLAMACPP_TAG` (the llama.cpp server image, pinned by digest).
Changing a switch is a commit to `main`. The alert email is the repository secret `ALERT_EMAIL`;
without it the alert policies exist but notify nobody (the **Ops checks** `status` row
"notification channels" shows this). The billing account, its currency and the project number
are looked up by Terraform.

## Deploy

Normal path: push to `main`. CI (`ci.yml`) runs lint, types, tests and the CPU image build; on
success `deploy.yml` builds and pushes the api image (deployed by digest), runs
`terraform apply`, then smoke-tests `GET /health` and one `GET /search`.

The api image is tagged `api:in-<hash>`, a hash of everything that goes into it (`src/`,
`docker/Dockerfile.api`, `docker/requirements-api.txt`, `pyproject.toml`, `README.md`). When a
push leaves those unchanged, the deploy reuses the existing image, Terraform sees the same
digest, and no new revision rolls out, so a docs or workflow commit does not cold-start the api.
In cpu mode the llama.cpp image is mirrored into Artifact Registry once per `LLAMACPP_TAG`
(the amd64 image, deployed by the digest the registry reports). llama.cpp renames server flags
between builds (`--no-mmap` became `--load-mode none`), so change `LLAMACPP_TAG` deliberately
and watch the first llm start in the **Service logs** workflow.

By hand: Actions → Deploy → Run workflow (main). To change the llm backend, set `LLM_MODE` in
`infra/deploy.env` and push.

One-time steps, in order (already done for the live demo):

1. `bash infra/bootstrap.sh` from a logged-in gcloud (state bucket, library bucket + upload,
   deployer service account, WIF pool/provider).
2. Put the IDs printed by the bootstrap in `infra/deploy.env`; add the `ALERT_EMAIL` secret.
3. Run **Text encoder study** (publishes the smallest text encoder that keeps >= 95% of the
   FP32 top-10 hits on the val queries) and set `TEXT_ENCODER_VARIANT`, `API_CPU`, `API_MEMORY` in `infra/deploy.env`.
4. Set `DEPLOY_ENABLED=true` and push (or run **Deploy**) (creates the foundation: buckets, registry, IAM,
   budget, kill switch, monitoring).
5. Run **Publish library** (Lance table + public media) and **LLM weights**.
6. Set `ENABLE_API=true` and `LLM_MODE=cpu` (or `gpu`) and push.

## Rollback

The api and llm keep their previous revisions.

```bash
gcloud run revisions list --service vidquery-api --region us-central1
gcloud run services update-traffic vidquery-api --region us-central1 --to-revisions REVISION=100
```

That pins traffic to an older revision until the next deploy. To make it stick, revert the
commit on `main` (the next Deploy rebuilds from it), or re-run Deploy on the older commit.
Terraform state is versioned in the state bucket if a bad apply has to be undone:
`gsutil ls -a gs://vidquery-demo-tfstate/vidquery/`.

## Rotate

* **Credentials:** there are no keys. GitHub Actions gets short-lived tokens through WIF,
  restricted to `alisoltani7596/vidquery` on `refs/heads/main`. To revoke CI access instantly,
  disable the provider:
  `gcloud iam workload-identity-pools providers update-oidc github --location=global --workload-identity-pool=github --disabled`.
* **Runtime identities:** `vidquery-api`, `vidquery-llm`, `vidquery-killswitch` service
  accounts use the metadata server (no keys). The api calls the llm with Google-signed ID tokens
  that expire after an hour.
* **Models:** re-run **LLM weights** (records the Hugging Face revision) or **Text encoder
  study**; then Deploy. Both read from the private library bucket at startup.
* **Library bundle:** re-upload with `bootstrap.sh` (it rsyncs), re-run **Publish library**,
  then Deploy (a new revision reloads the catalog).

## Operations workflows

All are manual (Actions → workflow → Run workflow) and print only names, counts, statuses and
paths: the repository is public, so its Action logs must not show client IPs, user agents or
query text.

| Workflow | What it does |
|---|---|
| **Ops checks** `status` | one row per guardrail: uptime pass rate, data in the log-based metrics, traces, alert policies and channels, dashboard, budget and thresholds, kill switch, llm scaling mode |
| **Ops checks** `coldstart` | three forced cold starts of the api: service scaling set to manual 0 for 15 s, then back to automatic, and `/health` timed from that switch with no pause (Cloud Run may start an instance as soon as the switch lands), then the first `/search`. A run counts as cold only if the answering process started after the switch was requested. Takes about 5 minutes; the api is unavailable during each stop |
| **Ops checks** `loadtest` | 4 minutes of Locust traffic under the per-IP limit, split into repeated queries (served from the per-instance embedding cache) and new text (encoder runs) |
| **Ops checks** `agenteval` | the 20-question agent eval against the live api (`agent_only` runs a subset); answers are printed truncated |
| **Service logs** | platform events and errors, the llm container's own output, and requests at or above a status code (path only), for either service over a chosen window |
| **Cost estimate** | current catalog list prices for the SKUs in use |

Locally, the same scripts run with your own gcloud login: `scripts/ops_status.py`,
`scripts/coldstart.py`, `scripts/agent_eval.py --url ...`, `scripts/cost_estimate.py`.

## Alerts: what they mean and what to do

### api-down
*vidquery api is down*: `/health` failed from several uptime-check regions for 20 minutes.

1. `gcloud run services describe vidquery-api --region us-central1` (ready condition, latest
   revision).
2. Logs: `gcloud logging read 'resource.labels.service_name="vidquery-api" severity>=ERROR' --limit 50 --freshness 1h`.
3. A failing startup probe usually means the text encoder or Lance table could not be read
   from `gs://vidquery-demo-library` (permissions, deleted objects). Roll back (above) if a
   deploy caused it.

### errors
*vidquery api 5xx errors*: more than five 5xx in 10 minutes. Check the error logs (above), or
run **Service logs** with `min_status` 500. A 500 that is in no request log came from the Cloud
Run front end, typically for a few seconds after a scaling change (a cold-start probe or the
kill switch).
`503 no llm configured` is expected when `LLM_MODE=off`; LLM timeouts show up as agent answers
with `error` set, not 5xx. Roll back if a new revision introduced it.

### slow
*vidquery api slow (p95)*: search p95 above 5 s for 15 minutes. Usually a burst of cold starts
(each loads the text encoder) or CPU contention. Check the dashboard's instance count and
`timings_ms` in `/search` responses (encode vs vector search). Raising `API_CPU`, or setting a
min instance (costs money), are the levers.

### gpu-cost
*vidquery llm has been running for over an hour*: something keeps the llm instance alive
(traffic, a stuck request, or a min instance set by hand). Check the agent call volume on the
dashboard and the daily cap. To stop it now:

```bash
gcloud run services update vidquery-llm --region us-central1 --scaling=0   # stop
gcloud run services update vidquery-llm --region us-central1 --scaling=auto # re-enable later
```

### Budget emails (50%, 90%, 100% of 20 per month)
The budget is set in the billing account's currency, which is CAD here (`terraform output
billing_currency`), so 20 means CAD 20, about US$14.50: stricter than the $20 target. Credits
are excluded, so free-trial credit does not hide spend. Emails go to billing admins, and to the
alert email when `ALERT_EMAIL` is set. Billing data lags usage by hours.
At 100% the kill switch stops the llm service (manual scaling, 0 instances); the api keeps
serving search, and `/agent` answers that the model is unavailable. Check:
`gcloud logging read 'resource.labels.service_name="vidquery-killswitch"' --limit 20`.
Re-enable after the budget resets (or deliberately raising it) with `--scaling=auto` as above.
Terraform ignores the llm's service-level scaling, so a deploy will not undo the kill switch.

## Daily agent cap and rate limits

`/agent` allows 4 questions per minute per IP (burst 2) and 200 per day in total (counter in
`gs://vidquery-demo-library/state/agent-calls-<UTC date>.json`, compare-and-swap updates).
`/search` allows 30 per minute per IP. To reset today's agent counter:
`gcloud storage rm gs://vidquery-demo-library/state/agent-calls-$(date -u +%F).json`.

The api also keeps its own estimate of what the llm costs, without waiting for billing data, in
`gs://vidquery-demo-library/state/llm-usage-<YYYY-MM>.json`, and refuses `/agent` (429, no
`Retry-After`) when either limit is hit:

* **Monthly llm budget:** $5 in cpu mode, $12 in gpu mode (`VQ_LLM_BUDGET_USD`). Billed time is
  the union of each call's [start, end + idle tail], plus start-up time on each cold start
  (cpu: no tail, 45 s start-up at $0.76/h; gpu: 15 min tail, 3 min start-up at $1.05/h).
* **Cold starts per UTC day:** 50 in cpu mode, 1 in gpu mode (`VQ_LLM_DAILY_WAKES`). A call is a
  cold start when no call ended within the last 15 minutes (`VQ_LLM_WARM_S`, Cloud Run's idle
  window). Once the day's cold starts are used up, the agent works only while the llm is still
  warm.

`GET /agent/status` shows both (`budget.spent_usd`, `budget.wakes_today`, `budget.asleep`).
Deleting the month's document resets the estimate; the real spend is still capped by the
billing budget and the kill switch.
