# Event-Driven Document Extraction on Google Cloud (Gemini + Pub/Sub + Cloud Run + BigQuery)

This pipeline turns freight rate-confirmation PDFs into validated rows in BigQuery. A PDF dropped in a
bucket is read by Gemini on Vertex AI directly, with no OCR step, and comes back as schema-constrained
JSON. Deterministic checks then run on the result, and the row is written exactly once. The pipeline
also covers retries, a dead-letter queue, replay, backfill and per-document cost tracking.

> **Portfolio project.** The PDFs are synthetic, with random company names and MC numbers. Every
> number in the Results section was measured on Google Cloud in December 2026.

```
Cloud Storage (versioned)  ──OBJECT_FINALIZE──►  Pub/Sub topic  ──push (OIDC)──►  Cloud Run worker
   in/*.pdf                                        │                                   │ Gemini 3.5 Flash
                                                   │ 5 failed deliveries               │   (PDF → RateConfirmation JSON)
                                                   ▼                                   │ validate.check()
                                            dead-letter topic ──► hold subscription    ▼
                                                   ▲                             BigQuery docpipe.documents
                                    scripts/replay_dead_letters.py               (MERGE on doc_id) + daily_quality view
                                    scripts/backfill.py (bucket vs table reconciliation)
```

## Design

| Concern | How |
|---|---|
| **Extraction** | `google-genai` sends the PDF bytes with `response_schema=RateConfirmation` (Pydantic) at temperature 0. The output is validated again with Pydantic. Output that does not match the schema is a *permanent* failure, so it is not retried forever. |
| **Validation** | Plain Python: charges must add up to the printed total (±$1), delivery cannot be before pickup, MC numbers must be 5–8 digits, states must be US states, and weight and payment terms must be in range. Failing documents are stored as `needs_review` instead of `accepted`. |
| **Exactly-once rows** | `doc_id = bucket/object#generation`. The worker skips a doc_id it has already stored, and the insert is a `MERGE … WHEN NOT MATCHED`. Redelivery, replay and backfill can never duplicate a row. Bucket versioning makes an overwritten file a new generation, so it gets processed again. |
| **Delivery semantics** | `204` means done (processed, duplicate, ignored or permanently failed). `500` means transient, and Pub/Sub retries with backoff from 10 to 300 s. After 5 attempts the message moves to a dead-letter topic with a 7-day hold subscription. |
| **Security** | Push requests carry an OIDC token from a dedicated `docpipe-pusher` account, the only principal with `run.invoker`. The worker's account can read one bucket, edit one dataset and call Vertex AI. The bucket has public access prevention on and a 30-day lifecycle rule. |
| **Operations** | Logs are JSON, one line per document (outcome, attempt, problems, processing time). The `daily_quality` view reports volume, accepted / review / failed counts, p50 and p95 latency and tokens per day and model. |
| **Recovery tools** | `replay_dead_letters.py` moves messages from the DLQ back to the topic: publish, then ack. `backfill.py` republishes notifications for any PDF in the bucket that has no row. Both use the REST APIs, so payloads are copied byte for byte. |

## Results

Gemini extracted 13 fields, including nested stops and a variable list of accessorial charges, from
three different layouts: a key-value sheet, a two-table document and a prose letter.

| Metric | Batch 1 (60 PDFs) | Batch 2 (30 PDFs, clean run) |
|---|---|---|
| Rows in BigQuery / duplicates | 60 / 0 | 30 / 0 |
| Field accuracy (17 checked fields per doc) | 100% | 100% |
| Exact records, per layout | 100% / 100% / 100% | 100% / 100% / 100% |
| Planted errors routed to `needs_review` | 2 / 2 | 4 / 4 |
| Clean documents wrongly flagged | 0 | 0 |
| Upload → row latency p50 / p95 | (incident, see below) | 30 s / 55 s |
| Gemini tokens per document (in / out) | ≈1,430 / 260 | ≈1,430 / 270 |
| Estimated model cost per 1,000 documents | ≈ $4.5 | ≈ $4.5 |

The cost uses $1.50 / $9.00 per 1M input / output tokens for gemini-3.5-flash. These are third-party
listed prices from December 2026; check Google's pricing page.

Batch 2 arrived as a burst of 30 files against a cap of 3 instances × 4 concurrent requests. Cloud
Run turned away the overflow, and Pub/Sub redelivered it: 16 documents succeeded on the first
attempt, 13 on the second and 1 on the third. That backpressure accounts for most of the p50 latency. The
worker itself needs 4.9 s p50 and 6.2 s p95 per document (84 documents, mostly the Gemini call).

Limits: the documents are clean, machine-generated PDFs. Scans, handwriting, multi-page loads and
real broker templates are harder, and an evaluation on real samples would be the next step.

## Incident on the first run (kept on purpose)

1. **Push deliveries got 403** for about 3 minutes after deployment. The `run.invoker` binding had
   not propagated yet, so 27 of the 60 messages used up their 5 attempts and **landed in the DLQ**,
   as designed.
2. The first replay script shelled out to `gcloud pubsub topics publish`. On Windows, `gcloud.cmd`
   mangled the JSON quoting. The worker correctly treated those messages as malformed and acked
   them, so they left both the topic and the DLQ.
3. Recovery: `backfill.py` compared the bucket with BigQuery and found 27 missing generations. It
   republished them, and all 60 rows landed with no duplicates. The replay script was rewritten to
   use the Pub/Sub REST API. It was verified by seeding the DLQ with a copy of an already processed
   notification: the copy was replayed and the worker logged it as `duplicate`.

Lessons that are now in the code: reconciliation against the source of truth (`backfill.py`)
matters more than any single retry path. Also, apply IAM before the first event can arrive: create
the subscription after the invoker binding, or start with the push endpoint paused.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
pytest -q                                   # 16 offline tests (delivery semantics, idempotency, validation, schema)

terraform -chdir=infra init
terraform -chdir=infra apply -var project_id=$PROJECT_ID                 # bucket, topics, DLQ, dataset, IAM
gcloud builds submit --tag $REGION-docker.pkg.dev/$PROJECT_ID/docpipe/worker:v1 .
terraform -chdir=infra apply -var project_id=$PROJECT_ID -var image=...  # worker + push subscription

python -m docpipe.synth --out data/batch -n 30
gcloud storage cp "data/batch/*.pdf" gs://$PROJECT_ID-docpipe-inbox/in/batch/
bq query --format=json --use_legacy_sql=false "SELECT doc_id, status, problems, TO_JSON_STRING(record) AS record,
  input_tokens, output_tokens, latency_seconds, attempt FROM docpipe.documents" > rows.json
python evals/score.py --rows rows.json --truth data/batch/truth.jsonl
```

Tear down with `terraform -chdir=infra destroy`.

## Layout

```
docpipe/   app.py (push handler) · extract.py (Gemini) · validate.py · store.py (BigQuery MERGE) · schemas.py · synth.py
infra/     Terraform: GCS + notification, Pub/Sub + DLQ, Cloud Run, BigQuery table and quality view, IAM
scripts/   replay_dead_letters.py · backfill.py
evals/     score.py and results for both batches
tests/     offline tests
```
