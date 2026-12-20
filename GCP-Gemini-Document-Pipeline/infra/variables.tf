variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "bq_location" {
  type    = string
  default = "US"
}
variable "model" {
  type    = string
  default = "gemini-3.5-flash"
}
variable "gemini_location" {
  type    = string
  default = "global"
}
variable "max_instances" {
  type    = number
  default = 3
}
variable "image" {
  description = "Worker image; empty on the first apply, before the image is built."
  type        = string
  default     = ""
}
