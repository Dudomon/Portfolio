"""Re-publish upload notifications for PDFs in the bucket that have no row in BigQuery.

The reconciliation path for anything the event flow lost (messages acked by a
bug, notifications sent before the subscription existed, a purged DLQ). Uses
REST APIs with an OAuth token from `gcloud auth print-access-token`; the
worker's doc_id idempotency makes it safe to run repeatedly.

    python scripts/backfill.py --project my-project --bucket my-bucket [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.parse
import urllib.request

from replay_dead_letters import access_token, call


def get(url: str, token: str, project: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "x-goog-user-project": project})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def list_pdfs(bucket: str, prefix: str, token: str, project: str) -> list[dict]:
    items, page = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,generation,timeCreated),nextPageToken"}
        if page:
            q["pageToken"] = page
        data = get(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(q)}", token, project)
        items += [o for o in data.get("items", []) if o["name"].lower().endswith(".pdf")]
        page = data.get("nextPageToken")
        if not page:
            return items


def processed_ids(project: str, dataset: str, token: str) -> set[str]:
    body = {"query": f"SELECT doc_id FROM `{project}.{dataset}.documents`", "useLegacySql": False, "maxResults": 100000}
    data = call(f"https://bigquery.googleapis.com/bigquery/v2/projects/{project}/queries", body, token, project)
    return {r["f"][0]["v"] for r in data.get("rows", [])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="in/")
    ap.add_argument("--dataset", default="docpipe")
    ap.add_argument("--topic", default="docpipe-uploads")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    token = access_token()
    done = processed_ids(args.project, args.dataset, token)
    missing = [o for o in list_pdfs(args.bucket, args.prefix, token, args.project)
               if f"{args.bucket}/{o['name']}#{o['generation']}" not in done]
    for o in missing:
        print(f"{'would publish' if args.dry_run else 'publish'} {o['name']} gen {o['generation']}")
        if args.dry_run:
            continue
        attrs = {"bucketId": args.bucket, "objectId": o["name"], "objectGeneration": o["generation"],
                 "eventType": "OBJECT_FINALIZE", "eventTime": o["timeCreated"], "payloadFormat": "JSON_API_V1"}
        data = base64.b64encode(json.dumps({"bucket": args.bucket, "name": o["name"],
                                            "generation": o["generation"]}).encode()).decode()
        call(f"https://pubsub.googleapis.com/v1/projects/{args.project}/topics/{args.topic}:publish",
             {"messages": [{"data": data, "attributes": attrs}]}, token, args.project)
    print(f"{len(missing)} missing of {len(done) + len(missing)} expected")


if __name__ == "__main__":
    main()
