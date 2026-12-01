# The public api: FastAPI on Cloud Run, CPU only, scale to zero, at most 2 instances.
# Request-based billing (cpu_idle): CPU is billed only while a request is being served.
# Models and data are loaded from GCS at startup, never baked into the image.

locals {
  media_base_url = "https://storage.googleapis.com/${google_storage_bucket.media.name}"
}

resource "google_cloud_run_v2_service" "api" {
  count               = var.enable_api ? 1 : 0
  name                = "vidquery-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account                  = google_service_account.api.email
    timeout                          = "300s"
    max_instance_request_concurrency = 16
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2"

    # The text encoder is read through a read-only Cloud Storage FUSE mount: downloading it would
    # also hold the file in Cloud Run's in-memory filesystem on top of the loaded model.
    volumes {
      name = "text-encoder"
      gcs {
        bucket        = var.library_bucket
        read_only     = true
        mount_options = ["only-dir=models/text-encoder/${var.text_encoder_variant}"]
      }
    }

    scaling {
      min_instance_count = 0
      max_instance_count = var.api_max_instances
    }

    containers {
      image = var.api_image
      ports {
        container_port = 8080
      }
      resources {
        limits = {
          cpu    = var.api_cpu
          memory = var.api_memory
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "VQ_LIBRARY_URI"
        value = var.library_uri
      }
      env {
        name  = "VQ_TEXT_ENCODER_URI"
        value = "/models/text-encoder"
      }
      env {
        name  = "VQ_VECTOR_BACKEND"
        value = "lancedb"
      }
      env {
        name  = "VQ_LANCEDB_URI"
        value = "gs://${var.library_bucket}/lancedb"
      }
      env {
        name  = "VQ_MEDIA_BASE_URL"
        value = local.media_base_url
      }
      env {
        name  = "VQ_THREADS"
        value = var.api_cpu
      }
      env {
        name  = "VQ_TRACE_EXPORTER"
        value = "gcp"
      }
      env {
        name  = "VQ_AGENT_COUNTER_URI"
        value = "gs://${var.library_bucket}/state"
      }
      dynamic "env" {
        for_each = local.llm_enabled ? merge(
          {
            VQ_LLM_URL   = "${google_cloud_run_v2_service.llm[0].uri}/v1"
            VQ_LLM_MODEL = local.llm_model
            VQ_LLM_AUTH  = "google-id-token"
          },
          # Cost guard (LlmBudget). GPU: instance-based billing ($/h from the catalog: L4 +
          # 4 vCPU + 16 GiB), ~15 min idle tail, ~3 min start-up, one wake-up a day.
          # CPU: request-based billing (8 vCPU + 8 GiB), no idle tail.
          var.llm_mode == "gpu" ? {
            VQ_LLM_COST_PER_HOUR = "1.05"
            VQ_LLM_IDLE_TAIL_S   = "900"
            VQ_LLM_STARTUP_S     = "180"
            VQ_LLM_BUDGET_USD    = "12"
            VQ_LLM_DAILY_WAKES   = "1"
            } : {
            VQ_LLM_COST_PER_HOUR = "0.76"
            VQ_LLM_IDLE_TAIL_S   = "0"
            VQ_LLM_STARTUP_S     = "45"
            VQ_LLM_BUDGET_USD    = "5"
            VQ_LLM_DAILY_WAKES   = "50"
          },
        ) : {}
        content {
          name  = env.key
          value = env.value
        }
      }
      volume_mounts {
        name       = "text-encoder"
        mount_path = "/models/text-encoder"
      }
      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 5
        period_seconds        = 5
        timeout_seconds       = 3
        failure_threshold     = 48 # up to ~4 min for the model download + load
      }
      liveness_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 30
        timeout_seconds   = 5
        failure_threshold = 3
      }
    }
  }

  depends_on = [
    google_project_service.enabled,
    google_storage_bucket_iam_member.api_reads_library,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "api_public" {
  count    = var.enable_api ? 1 : 0
  name     = google_cloud_run_v2_service.api[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# The durable daily agent-call counter lives under gs://<library>/state/ (read-write there only).
resource "google_storage_bucket_iam_member" "api_state_rw" {
  bucket = var.library_bucket
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.api.email}"
  condition {
    title      = "state-prefix-only"
    expression = "resource.name.startsWith(\"projects/_/buckets/${var.library_bucket}/objects/state/\")"
  }
}

output "api_url" {
  value = var.enable_api ? google_cloud_run_v2_service.api[0].uri : ""
}
