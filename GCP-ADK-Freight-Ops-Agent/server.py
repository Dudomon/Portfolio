"""HTTP entry point for Cloud Run: ADK REST API plus an A2A endpoint at /a2a/freight_ops."""

import os

import uvicorn
from google.adk.cli.fast_api import get_fast_api_app

AGENTS_DIR = os.path.dirname(os.path.abspath(__file__))

app = get_fast_api_app(
    agents_dir=AGENTS_DIR,
    web=False,
    a2a=True,
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 8080)),
    otel_to_cloud=os.environ.get("FREIGHT_OPS_OTEL_TO_CLOUD", "false").lower() == "true",
    max_llm_calls=int(os.environ.get("FREIGHT_OPS_MAX_LLM_CALLS", "25")),
)


@app.get("/health")  # Cloud Run's front end reserves /healthz
def healthz() -> dict:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
