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

data "google_project" "this" {}

data "google_storage_project_service_account" "gcs" {}

locals {
  services = ["aiplatform.googleapis.com", "bigquery.googleapis.com", "run.googleapis.com", "pubsub.googleapis.com",
    "storage.googleapis.com", "cloudbuild.googleapis.com", "artifactregistry.googleapis.com", "logging.googleapis.com",
  "monitoring.googleapis.com", "iam.googleapis.com"]
  pubsub_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_project_service" "apis" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

# --- identities -----------------------------------------------------------------
resource "google_service_account" "worker" {
  account_id   = "docpipe-worker"
  display_name = "docpipe Cloud Run worker"
}

resource "google_service_account" "pusher" {
  account_id   = "docpipe-pusher"
  display_name = "Pub/Sub push identity for docpipe"
}

resource "google_project_iam_member" "worker" {
  for_each = toset(["roles/aiplatform.user", "roles/bigquery.jobUser", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.worker.email}"
}

# --- storage --------------------------------------------------------------------
resource "google_storage_bucket" "inbox" {
  name                        = "${var.project_id}-docpipe-inbox"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true
  versioning { enabled = true } # every overwrite is a new generation -> a new doc_id
  lifecycle_rule {
    condition { age = 30 }
    action { type = "Delete" }
  }
}

resource "google_storage_bucket_iam_member" "worker_reads" {
  bucket = google_storage_bucket.inbox.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_bigquery_dataset" "docpipe" {
  dataset_id                 = "docpipe"
  location                   = var.bq_location
  delete_contents_on_destroy = true
  depends_on                 = [google_project_service.apis]
}

resource "google_bigquery_dataset_iam_member" "worker" {
  dataset_id = google_bigquery_dataset.docpipe.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_bigquery_table" "documents" {
  dataset_id          = google_bigquery_dataset.docpipe.dataset_id
  table_id            = "documents"
  deletion_protection = false
  time_partitioning {
    type  = "DAY"
    field = "processed_at"
  }
  clustering = ["status"]
  schema = jsonencode([
    { name = "doc_id", type = "STRING", mode = "REQUIRED", description = "bucket/object#generation" },
    { name = "gcs_uri", type = "STRING", mode = "REQUIRED" },
    { name = "status", type = "STRING", mode = "REQUIRED", description = "accepted | needs_review | failed" },
    { name = "problems", type = "STRING", mode = "REPEATED" },
    { name = "record", type = "JSON", mode = "NULLABLE" },
    { name = "model", type = "STRING", mode = "NULLABLE" },
    { name = "input_tokens", type = "INT64", mode = "NULLABLE" },
    { name = "output_tokens", type = "INT64", mode = "NULLABLE" },
    { name = "event_time", type = "TIMESTAMP", mode = "NULLABLE" },
    { name = "processed_at", type = "TIMESTAMP", mode = "REQUIRED" },
    { name = "latency_seconds", type = "FLOAT64", mode = "NULLABLE" },
    { name = "attempt", type = "INT64", mode = "NULLABLE" },
  ])
}

resource "google_bigquery_table" "daily_quality" {
  dataset_id          = google_bigquery_dataset.docpipe.dataset_id
  table_id            = "daily_quality"
  deletion_protection = false
  view {
    use_legacy_sql = false
    query          = <<-SQL
      SELECT DATE(processed_at) AS day, model, COUNT(*) AS documents,
        COUNTIF(status = 'accepted') AS accepted, COUNTIF(status = 'needs_review') AS needs_review,
        COUNTIF(status = 'failed') AS failed,
        ROUND(APPROX_QUANTILES(latency_seconds, 100)[OFFSET(50)], 1) AS p50_latency_s,
        ROUND(APPROX_QUANTILES(latency_seconds, 100)[OFFSET(95)], 1) AS p95_latency_s,
        SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens
      FROM `${var.project_id}.docpipe.documents`
      GROUP BY day, model
    SQL
  }
  depends_on = [google_bigquery_table.documents]
}

# --- events ---------------------------------------------------------------------
resource "google_pubsub_topic" "uploads" {
  name       = "docpipe-uploads"
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_topic" "dead_letter" {
  name = "docpipe-dead-letter"
}

resource "google_pubsub_subscription" "dead_letter_hold" {
  name                       = "docpipe-dead-letter-hold"
  topic                      = google_pubsub_topic.dead_letter.id
  message_retention_duration = "604800s"
}

resource "google_pubsub_topic_iam_member" "gcs_publishes" {
  topic  = google_pubsub_topic.uploads.id
  role   = "roles/pubsub.publisher"
  member = "serviceAccount:${data.google_storage_project_service_account.gcs.email_address}"
}

resource "google_storage_notification" "uploads" {
  bucket             = google_storage_bucket.inbox.name
  topic              = google_pubsub_topic.uploads.id
  payload_format     = "JSON_API_V1"
  event_types        = ["OBJECT_FINALIZE"]
  object_name_prefix = "in/"
  depends_on         = [google_pubsub_topic_iam_member.gcs_publishes]
}

# The Pub/Sub service agent must be able to forward to the DLQ and ack the source.
resource "google_pubsub_topic_iam_member" "dlq_publisher" {
  topic  = google_pubsub_topic.dead_letter.id
  role   = "roles/pubsub.publisher"
  member = local.pubsub_agent
}

# --- worker ---------------------------------------------------------------------
resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = "docpipe"
  format        = "DOCKER"
  depends_on    = [google_project_service.apis]
}

resource "google_cloud_run_v2_service" "worker" {
  count               = var.image == "" ? 0 : 1
  name                = "docpipe-worker"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  template {
    service_account                  = google_service_account.worker.email
    timeout                          = "300s"
    max_instance_request_concurrency = 4
    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }
    containers {
      image = var.image
      resources {
        limits   = { cpu = "1", memory = "512Mi" }
        cpu_idle = true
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
        name  = "DOCPIPE_MODEL"
        value = var.model
      }
      startup_probe {
        http_get { path = "/health" }
      }
    }
  }
  depends_on = [google_project_iam_member.worker, google_bigquery_dataset_iam_member.worker]
}

resource "google_cloud_run_v2_service_iam_member" "pusher_invokes" {
  count    = var.image == "" ? 0 : 1
  name     = google_cloud_run_v2_service.worker[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.pusher.email}"
}

# Pub/Sub mints OIDC tokens as the pusher account.
resource "google_service_account_iam_member" "pubsub_mints_tokens" {
  service_account_id = google_service_account.pusher.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = local.pubsub_agent
}

resource "google_pubsub_subscription" "push" {
  count                      = var.image == "" ? 0 : 1
  name                       = "docpipe-worker-push"
  topic                      = google_pubsub_topic.uploads.id
  ack_deadline_seconds       = 300
  message_retention_duration = "86400s"
  push_config {
    push_endpoint = "${google_cloud_run_v2_service.worker[0].uri}/pubsub"
    oidc_token {
      service_account_email = google_service_account.pusher.email
      audience              = google_cloud_run_v2_service.worker[0].uri
    }
  }
  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "300s"
  }
  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.dead_letter.id
    max_delivery_attempts = 5
  }
  depends_on = [google_pubsub_topic_iam_member.dlq_publisher, google_cloud_run_v2_service_iam_member.pusher_invokes]
}

resource "google_pubsub_subscription_iam_member" "dlq_subscriber" {
  count        = var.image == "" ? 0 : 1
  subscription = google_pubsub_subscription.push[0].id
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_agent
}
