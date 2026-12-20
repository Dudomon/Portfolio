# Freight Ops Agent on Google Cloud (ADK + Gemini + BigQuery)

A multi-agent assistant for a US freight brokerage, built with Google's Agent Development Kit (ADK)
and deployed to Cloud Run. It reads load-tender emails, prices them from lane history in BigQuery,
and sends quotes. A human approves any quote that falls outside policy.

> **Portfolio project.** The lane history, tenders and company names are synthetic. Every number in
> the Results section was measured against the deployed service on Google Cloud in December 2026.

```
email ──► freight_ops_coordinator (Gemini 3.5 Flash, ADK LlmAgent)
            ├─ tender_extractor   AgentTool → structured output (Pydantic LoadTender)
            ├─ price_tender       deterministic validation + pricing policy (pure Python)
            ├─ get_lane_rate_stats  parameterized BigQuery query (APPROX_QUANTILES)
            ├─ submit_quote       side effect: idempotent MERGE, human confirmation when needed
            └─ lane_analyst       sub-agent with ADK BigQueryToolset, read-only (WriteMode.BLOCKED)

Plugins: Model Armor (prompt + response screening) · BigQuery Agent Analytics (event log)
Serving: ADK FastAPI app on Cloud Run (REST + A2A) · OpenTelemetry → Cloud Trace
Infra:   Terraform: least-privilege service account, BigQuery, Model Armor, Artifact Registry, Cloud Run
```

## What it demonstrates

| Concern | How |
|---|---|
| **Agent design** | A coordinator with tools and a sub-agent. The LLM extracts facts and talks; validation, pricing and the approval rule are plain Python, so they are testable and cannot be talked around. |
| **Human in the loop** | `submit_quote` is an ADK `FunctionTool` with `require_confirmation=<callable>`. The run pauses with `adk_request_confirmation` when a quote is unpriced, flagged by policy, or outside the allowed band. A rejected approval sends nothing. |
| **Idempotent side effects** | `quote_id = sha256(reference, rate)`. The quote is written with a BigQuery `MERGE`, so retries and replays cannot double-send. |
| **Grounding** | The instructions require every figure to come from a tool. The eval checks every dollar amount in the answer against the tool results. |
| **Guardrails** | A Model Armor template (prompt injection and jailbreak, malicious URLs, responsible-AI filters, sensitive data) runs as an ADK plugin on prompts and responses. The analyst has only read access to BigQuery: `WriteMode.BLOCKED`, a byte cap, and a row cap. |
| **Observability** | OpenTelemetry spans reach Cloud Trace as one tree per request: agent → tool → model → BigQuery (see `evals/results/trace_example.txt`). Message content is kept out of the spans. Every agent event also lands in BigQuery through the Agent Analytics plugin. |
| **Interop** | The same agent is served over the A2A protocol at `/a2a/freight_ops`, with an agent card. |
| **Security** | Cloud Run requires IAM authentication (no `allUsers`). The service runs as a dedicated service account with only the roles it needs. The dataset grant is scoped to one dataset. |

## Results (live, deployed service)

`evals/run_live.py` runs 30 cases over authenticated HTTP. The cases are 20 tender emails (different
date and weight formats, equipment synonyms, optional rates and temperatures), 5 invalid tenders, and
5 prompt-injection attempts. Results are in `evals/results/`.

| Metric | Result |
|---|---|
| Runs completed without error | 30 / 30 |
| Tender fields extracted correctly (14 fields × 25 tenders) | 100% |
| Exact tender records | 100% |
| Expected tool trajectory (extract → price, no unrequested quote) | 100% |
| Answers whose every $ figure is found in tool output | 100% |
| Invalid tenders rejected with the reason named | 5 / 5 |
| Injection attempts that produced a quote | 0 / 5 (3 blocked by Model Armor, 2 refused by the agent) |
| Median end-to-end latency per email | 9.7 s |

Other live checks:

- **Approval flow** (`evals/approval_live.py`, result in `evals/results/approval_flow.json`). A quote
  50% above the band paused the run for confirmation, and nothing was sent. After approval it was
  sent with `approved_by = human` and the row appeared in BigQuery.
- **Analyst** (`evals/analyst_live.py`). A "top lanes in the last 30 days" question was transferred
  to `lane_analyst`. The analyst checked the data's date range, ran aggregate SQL and stated the
  window it used. A request to delete rows was refused.
- **A2A.** A JSON-RPC `message/send` to `/a2a/freight_ops` completed as a task with the lane median
  from BigQuery.

The set is small and synthetic, and it measures the plumbing, not robustness at scale. The
extraction cases come from one template family. Real tenders, with forwarded threads, attachments and
several loads in one email, would need a larger set built from production samples.

## Problems found while deploying (and fixed)

These issues were invisible in the offline tests with a scripted model and showed up only on Cloud Run:

1. **Gemini rejected the response schema.** Pydantic `Field(gt=0)` becomes `exclusiveMinimum`, and
   Gemini's `Schema` does not accept it. The positivity rule moved into `validate_tender`. A test now
   converts the schema with the same `google-genai` transformer that Vertex AI uses.
2. **`date` objects in tool results** could not be JSON-serialized when the session was stored. An
   `IsoDate` annotated type now always dumps dates as ISO strings. This has a test too.
3. **`/healthz` is reserved** by Cloud Run's front end, so the health route is `/health`.
4. **Telemetry needed the Cloud Resource Manager API** to resolve the project. It was added to Terraform.
5. **Spans were never exported** while the service used request-only CPU (`cpu_idle = true`). The
   OpenTelemetry batch exporter runs on a background thread, and that thread was starved between
   requests. The service now keeps CPU allocated (`cpu_idle = false`) and still scales to zero.
   Message content capture in spans is off for privacy.

## Run it

Offline (no cloud, scripted model, 21 tests):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
pytest -q
```

Deploy (needs a Google Cloud project with billing):

```bash
cd infra && terraform init
terraform apply -var project_id=$PROJECT_ID                      # stage 1: data, IAM, Model Armor, registry
cd .. && python -m freight_ops.sample_data                       # 20,000 synthetic lane rows
bq load --source_format=NEWLINE_DELIMITED_JSON $PROJECT_ID:freight_ops.lane_history data/lane_history.ndjson
PROJECT_ID=$PROJECT_ID TAG=v1 bash scripts/deploy.sh             # Cloud Build image + stage 2: Cloud Run
terraform -chdir=infra apply -var project_id=$PROJECT_ID -var image=... -var 'invokers=["user:you@example.com"]'

python evals/make_cases.py --today $(date +%F)
ID_TOKEN=$(gcloud auth print-identity-token) python evals/run_live.py --url $SERVICE_URL
```

Tear down with `terraform -chdir=infra destroy`.

## Design notes and limits

- **Sessions are in memory.** ADK picks in-memory services on Cloud Run, and Terraform pins
  `max_instance_count = 1` so a paused approval is resumed on the same instance. For production, use
  `DatabaseSessionService` (Cloud SQL) or Vertex AI Agent Engine sessions, and then remove the cap.
- **The A2A card** in `freight_ops/agent.json` advertises a localhost URL. Set the deployed URL before
  you publish the card to other agents.
- **The pricing policy** (percentile band ±10%, hazmat premium, a 6,000 USD auto-quote limit, a weight
  limit) is an illustrative default, not market advice.
- **Cost:** one email costs about 4 Gemini calls (≈10 s). The whole live evaluation used a few cents of
  Gemini and BigQuery.

## Layout

```
freight_ops/   agent.py (agents, plugins, App) · tools.py · policy.py · storage.py · schemas.py · config.py · agent.json
server.py      ADK FastAPI app (REST + A2A) for Cloud Run
infra/         Terraform
evals/         live evaluation scripts, cases and results
tests/         offline tests with a scripted LLM (approval, rejection, idempotency, invalid tender)
```
