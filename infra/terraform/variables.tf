variable "project_id" {
  type    = string
  default = "vidquery-demo"
}

variable "project_number" {
  type = string
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "billing_account" {
  description = "Billing account ID (XXXXXX-XXXXXX-XXXXXX) the budget is attached to."
  type        = string
  sensitive   = true
}

variable "github_repo" {
  type    = string
  default = "alisoltani7596/vidquery"
}

variable "alert_email" {
  description = "Where budget, uptime and error alerts go. Sensitive so plans in public CI logs redact it."
  type        = string
  sensitive   = true
}

variable "state_bucket" {
  type = string
}

variable "library_bucket" {
  description = "Private bucket with the library bundle (uploaded by infra/bootstrap.sh) and model files."
  type        = string
}

variable "monthly_budget_usd" {
  type    = number
  default = 20
}
