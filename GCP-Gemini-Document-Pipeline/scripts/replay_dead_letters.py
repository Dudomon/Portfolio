"""Move messages from the dead-letter hold subscription back to the uploads topic.

Talks to the Pub/Sub REST API directly with an OAuth token (from
`gcloud auth print-access-token` or $ACCESS_TOKEN), so payloads and attributes
are copied byte for byte. Each message is republished with its original data
and Cloud Storage attributes and acked only after the publish succeeds: a crash
mid-run can duplicate a message but never lose one, and the worker's doc_id
idempotency absorbs duplicates.

    python scripts/replay_dead_letters.py --project my-project [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request

API = "https://pubsub.googleapis.com/v1"


def access_token() -> str:
    if os.environ.get("ACCESS_TOKEN"):
        return os.environ["ACCESS_TOKEN"]
    gcloud = os.environ.get("GCLOUD") or shutil.which("gcloud") or "gcloud"
    return subprocess.run([gcloud, "auth", "print-access-token"], check=True, capture_output=True,
                          text=True).stdout.strip()


def call(url: str, body: dict, token: str, project: str) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json", "x-goog-user-project": project})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read() or b"{}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--hold", default="docpipe-dead-letter-hold")
    ap.add_argument("--topic", default="docpipe-uploads")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    token = access_token()
    sub = f"{API}/projects/{args.project}/subscriptions/{args.hold}"
    topic = f"{API}/projects/{args.project}/topics/{args.topic}"
    replayed = 0
    while True:
        batch = call(f"{sub}:pull", {"maxMessages": 100}, token, args.project).get("receivedMessages", [])
        if not batch:
            break
        for item in batch:
            msg = item["message"]
            # Drop Pub/Sub's dead-letter bookkeeping; keep the Cloud Storage notification attributes.
            attrs = {k: v for k, v in (msg.get("attributes") or {}).items()
                     if not k.startswith("CloudPubSubDeadLetter")}
            print(f"{'would replay' if args.dry_run else 'replay'} {attrs.get('objectId')} gen {attrs.get('objectGeneration')}")
            if args.dry_run:
                continue
            call(f"{topic}:publish", {"messages": [{"data": msg.get("data", ""), "attributes": attrs}]}, token, args.project)
            call(f"{sub}:acknowledge", {"ackIds": [item["ackId"]]}, token, args.project)
            replayed += 1
        if args.dry_run:
            break
    print(f"replayed {replayed}")


if __name__ == "__main__":
    main()
