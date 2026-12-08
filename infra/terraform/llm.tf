# The llm service: an OpenAI-compatible chat endpoint with tool calling, thinking disabled per
# request. Private: only the api's service account may invoke it (no public invoker binding).
#   gpu: vLLM + Qwen3.5-4B (bf16) on one NVIDIA L4, us-central1, no zonal redundancy,
#        min 0 / max 1 instances (GPU services use instance-based billing).
#   cpu: llama.cpp + Qwen3.5-2B Q4_K_M with its vision projector; request-based billing.
# Weights live in the library bucket (models/llm/, synced by llm-weights.yml) and are read
# through a read-only Cloud Storage FUSE mount, not baked into an image.
# The budget kill switch (killswitch.tf) sets manual scaling to 0 instances; Terraform ignores
# the service-level scaling block so a later apply cannot silently undo it.

locals {
  llm_enabled = var.llm_mode != "off"
  llm_model   = var.llm_mode == "gpu" ? "Qwen/Qwen3.5-4B" : "Qwen/Qwen3.5-2B"
  vllm_args = [
    "serve", "/models/qwen3.5-4b",
    "--served-model-name", "Qwen/Qwen3.5-4B",
    "--host", "0.0.0.0", "--port", "8080",
    "--max-model-len", "16384",
    "--gpu-memory-utilization", "0.90",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
    "--reasoning-parser", "qwen3",
    "--limit-mm-per-prompt", "{\"image\": 1}",
    "--enforce-eager", # skips CUDA graph capture: a shorter cold start matters more here
  ]
  llamacpp_args = [
    "-m", "/models/gguf/Qwen3.5-2B-Q4_K_M.gguf",
    "--mmproj", "/models/gguf/mmproj-F16.gguf",
    "--alias", "Qwen/Qwen3.5-2B",
    "--host", "0.0.0.0", "--port", "8080",
    "--jinja", "--reasoning-budget", "0",
    "-c", "16384", "-np", "2", "-t", "8",
    "--load-mode", "none", # no mmap: read the GGUF from the FUSE mount once, sequentially
  ]
}

resource "google_cloud_run_v2_service" "llm" {
  count               = local.llm_enabled ? 1 : 0
  name                = "vidquery-llm"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL" # reachable, but every call needs the invoker role
  deletion_protection = false

  template {
    service_account                  = google_service_account.llm.email
    timeout                          = "600s"
    max_instance_request_concurrency = var.llm_mode == "gpu" ? 8 : 2
    gpu_zonal_redundancy_disabled    = var.llm_mode == "gpu" ? true : null
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2"

    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    dynamic "node_selector" {
      for_each = var.llm_mode == "gpu" ? [1] : []
      content {
        accelerator = "nvidia-l4"
      }
    }

    volumes {
      name = "models"
      gcs {
        bucket        = var.library_bucket
        read_only     = true
        mount_options = ["only-dir=models/llm"]
      }
    }

    containers {
      image   = var.llm_mode == "gpu" ? var.vllm_image : var.llm_cpu_image
      command = var.llm_mode == "gpu" ? ["vllm"] : ["/app/llama-server"]
      args    = var.llm_mode == "gpu" ? local.vllm_args : local.llamacpp_args
      ports {
        container_port = 8080
      }
      resources {
        limits = var.llm_mode == "gpu" ? {
          cpu              = "4"
          memory           = "16Gi"
          "nvidia.com/gpu" = "1"
          } : {
          cpu    = "8"
          memory = "8Gi"
        }
        cpu_idle          = var.llm_mode == "gpu" ? false : true
        startup_cpu_boost = true
      }
      volume_mounts {
        name       = "models"
        mount_path = "/models"
      }
      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 10
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 60 # model load from GCS can take a few minutes
      }
    }
  }

  lifecycle {
    ignore_changes = [scaling] # the budget kill switch owns service-level scaling
  }

  depends_on = [
    google_project_service.enabled,
    google_storage_bucket_iam_member.llm_reads_library,
  ]
}

# Only the api may call the llm.
resource "google_cloud_run_v2_service_iam_member" "api_invokes_llm" {
  count    = local.llm_enabled ? 1 : 0
  name     = google_cloud_run_v2_service.llm[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.api.email}"
}

output "llm_url" {
  value = local.llm_enabled ? google_cloud_run_v2_service.llm[0].uri : ""
}
