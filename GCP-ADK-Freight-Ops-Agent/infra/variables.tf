variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "bq_location" {
  type    = string
  default = "US"
}
variable "dataset_id" {
  type    = string
  default = "freight_ops"
}
variable "model" {
  type    = string
  default = "gemini-3.5-flash"
}
variable "gemini_location" {
  type    = string
  default = "global"
}
variable "model_armor_location" {
  type    = string
  default = "us-central1"
}
variable "image" {
  description = "Container image for Cloud Run; empty on the first apply (before the image is built)."
  type        = string
  default     = ""
}
variable "invokers" {
  description = "Principals allowed to call the service, e.g. [\"user:me@example.com\"]."
  type        = list(string)
  default     = []
}
