variable "project_id" {
  type    = string
  default = "vidquery-demo"
}

variable "project_number" {
  description = "Defaults to the project's own number (looked up)."
  type        = string
  default     = ""
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "billing_account" {
  description = "Billing account ID for the budget. Defaults to the account linked to the project."
  type        = string
  default     = ""
  sensitive   = true
}

variable "github_repo" {
  type    = string
  default = "alisoltani7596/vidquery"
}

variable "alert_email" {
  description = "Where budget, uptime and error alerts go (repository secret ALERT_EMAIL). Sensitive so plans in public CI logs redact it; empty means no email channel."
  type        = string
  default     = ""
  sensitive   = true
}

variable "state_bucket" {
  type = string
}

variable "library_bucket" {
  description = "Private bucket with the library bundle (uploaded by infra/bootstrap.sh) and model files."
  type        = string
}

variable "monthly_budget" {
  description = <<-EOT
    Monthly budget in the billing account's own currency (the Budgets API refuses any other).
    20 is at most US$20 for USD, CAD, AUD and similar; check the billing_currency output.
  EOT
  type        = number
  default     = 20
}

variable "library_uri" {
  description = "gs:// root of the uploaded bundle (the directory holding manifest.json)."
  type        = string
}

variable "text_encoder_variant" {
  description = "Winner of the text-encoder study, under gs://<library>/models/text-encoder/."
  type        = string
  default     = "fp16"
}

variable "api_image" {
  description = "api image (digest) built by CI. The placeholder only exists for the very first apply."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "api_cpu" {
  description = "vCPUs per api instance (sized from the text-encoder study)."
  type        = string
  default     = "2"
}

variable "api_memory" {
  description = "Memory per api instance (sized from the text-encoder study: FP16 peaks at 4.6 GB)."
  type        = string
  default     = "6Gi"
}

variable "api_max_instances" {
  type    = number
  default = 2
}

variable "enable_api" {
  description = "Create the api service. Off for the first apply, until the Lance table, media and text encoder are published."
  type        = bool
  default     = false
}

variable "llm_mode" {
  description = "off: no llm service; cpu: llama.cpp with a quantized Qwen3.5-2B (fallback); gpu: vLLM with Qwen3.5-4B on one L4."
  type        = string
  default     = "off"
  validation {
    condition     = contains(["off", "cpu", "gpu"], var.llm_mode)
    error_message = "llm_mode must be off, cpu or gpu."
  }
}

variable "llm_cpu_image" {
  description = "llama.cpp server image mirrored into Artifact Registry by the deploy workflow."
  type        = string
  default     = ""
}

variable "vllm_image" {
  type    = string
  default = "docker.io/vllm/vllm-openai:v0.17.1"
}
