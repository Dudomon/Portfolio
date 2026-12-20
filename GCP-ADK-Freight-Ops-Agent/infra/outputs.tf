output "service_account" { value = google_service_account.agent.email }
output "image_repo" { value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}" }
output "model_armor_template" { value = google_model_armor_template.agent.id }
output "service_url" { value = var.image == "" ? null : google_cloud_run_v2_service.agent[0].uri }
