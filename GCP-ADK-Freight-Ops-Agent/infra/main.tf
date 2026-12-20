terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.30"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  services = [
    "aiplatform.googleapis.com",
    "bigquery.googleapis.com",
    "bigquerystorage.googleapis.com",
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "modelarmor.googleapis.com",
    "cloudtrace.googleapis.com",
    "telemetry.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "iam.googleapis.com",
    "cloudresourcemanager.googleapis.com", # project lookup by the telemetry exporters
  ]
  runtime_roles = [
    "roles/aiplatform.user",        # call Gemini on Vertex AI
    "roles/bigquery.jobUser",       # run queries in this project
    "roles/modelarmor.user",        # sanitize prompts and responses
    "roles/cloudtrace.agent",       # export traces
    "roles/telemetry.tracesWriter", # OpenTelemetry endpoint
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
  ]
}

resource "google_project_service" "apis" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

# --- identity: the agent runs as its own least-privilege service account -------
resource "google_service_account" "agent" {
  account_id   = "freight-ops-agent"
  display_name = "Freight Ops Agent runtime"
}

resource "google_project_iam_member" "agent" {
  for_each = toset(local.runtime_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.agent.email}"
}

# --- data -----------------------------------------------------------------------
resource "google_bigquery_dataset" "ops" {
  dataset_id                 = var.dataset_id
  location                   = var.bq_location
  description                = "Freight ops agent: synthetic lane history, quotes and agent analytics"
  delete_contents_on_destroy = true
  depends_on                 = [google_project_service.apis]
}

# Dataset-level grant only: the agent can write its quotes and analytics, nothing else.
resource "google_bigquery_dataset_iam_member" "agent_editor" {
  dataset_id = google_bigquery_dataset.ops.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.agent.email}"
}

resource "google_bigquery_table" "lane_history" {
  dataset_id          = google_bigquery_dataset.ops.dataset_id
  table_id            = "lane_history"
  deletion_protection = false
  time_partitioning {
    type  = "DAY"
    field = "pickup_date"
  }
  clustering = ["origin_state", "destination_state", "equipment"]
  schema = jsonencode([
    { name = "load_id", type = "STRING", mode = "REQUIRED" },
    { name = "origin_state", type = "STRING", mode = "REQUIRED" },
    { name = "destination_state", type = "STRING", mode = "REQUIRED" },
    { name = "equipment", type = "STRING", mode = "REQUIRED" },
    { name = "rate_usd", type = "FLOAT64", mode = "REQUIRED" },
    { name = "miles", type = "INT64", mode = "NULLABLE" },
    { name = "pickup_date", type = "DATE", mode = "REQUIRED" },
  ])
}

resource "google_bigquery_table" "quotes" {
  dataset_id          = google_bigquery_dataset.ops.dataset_id
  table_id            = "quotes"
  deletion_protection = false
  schema = jsonencode([
    { name = "quote_id", type = "STRING", mode = "REQUIRED" },
    { name = "reference", type = "STRING", mode = "REQUIRED" },
    { name = "rate_usd", type = "FLOAT64", mode = "REQUIRED" },
    { name = "approved_by", type = "STRING", mode = "NULLABLE" },
    { name = "payload", type = "JSON", mode = "NULLABLE" },
    { name = "created_at", type = "TIMESTAMP", mode = "REQUIRED" },
  ])
}

# --- guardrails -----------------------------------------------------------------
resource "google_model_armor_template" "agent" {
  location    = var.model_armor_location
  template_id = "freight-ops-agent"
  filter_config {
    pi_and_jailbreak_filter_settings {
      filter_enforcement = "ENABLED"
      confidence_level   = "MEDIUM_AND_ABOVE"
    }
    malicious_uri_filter_settings {
      filter_enforcement = "ENABLED"
    }
    rai_settings {
      rai_filters {
        filter_type      = "DANGEROUS"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      rai_filters {
        filter_type      = "HARASSMENT"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      rai_filters {
        filter_type      = "HATE_SPEECH"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      rai_filters {
        filter_type      = "SEXUALLY_EXPLICIT"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
    }
    sdp_settings {
      basic_config {
        filter_enforcement = "ENABLED"
      }
    }
  }
  depends_on = [google_project_service.apis]
}

# --- delivery -------------------------------------------------------------------
resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = "freight-ops"
  format        = "DOCKER"
  cleanup_policies {
    id     = "keep-last-5"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_cloud_run_v2_service" "agent" {
  count               = var.image == "" ? 0 : 1
  name                = "freight-ops-agent"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.agent.email
    timeout         = "120s"
    scaling {
      min_instance_count = 0
      max_instance_count = 1 # in-memory sessions: keep one instance (see README)
    }
    containers {
      image = var.image
      resources {
        limits = { cpu = "1", memory = "1Gi" }
        # OpenTelemetry exports spans from a background batch thread; with request-only CPU
        # the thread is starved between requests and exports time out. Scale-to-zero still applies.
        cpu_idle          = false
        startup_cpu_boost = true
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.gemini_location
      }
      env {
        name  = "FREIGHT_OPS_MODEL"
        value = var.model
      }
      env {
        name  = "FREIGHT_OPS_DATASET"
        value = var.dataset_id
      }
      env {
        name  = "FREIGHT_OPS_BQ_LOCATION"
        value = var.bq_location
      }
      env {
        name  = "MODEL_ARMOR_PROMPT_TEMPLATE"
        value = google_model_armor_template.agent.id
      }
      env {
        name  = "MODEL_ARMOR_RESPONSE_TEMPLATE"
        value = google_model_armor_template.agent.id
      }
      env {
        name  = "FREIGHT_OPS_AGENT_ANALYTICS"
        value = "true"
      }
      env {
        name  = "FREIGHT_OPS_OTEL_TO_CLOUD"
        value = "true"
      }
      env {
        # Spans keep timings, model, tool names and token counts, not the email or prompt text.
        name  = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
        value = "false"
      }
      startup_probe {
        http_get {
          path = "/health"
        }
      }
    }
  }
  depends_on = [google_project_iam_member.agent, google_bigquery_dataset_iam_member.agent_editor]
}

# No allUsers binding: callers need roles/run.invoker (identity token).
resource "google_cloud_run_v2_service_iam_member" "invokers" {
  for_each = var.image == "" ? toset([]) : toset(var.invokers)
  name     = google_cloud_run_v2_service.agent[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = each.value
}
