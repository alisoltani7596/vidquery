# Budget kill switch: a Cloud Run function on the budget Pub/Sub topic. At >= 100% of the
# budget it stops the llm service (manual scaling, 0 instances). See functions/killswitch.

data "archive_file" "killswitch" {
  type        = "zip"
  source_dir  = "${path.module}/../functions/killswitch"
  output_path = "${path.module}/.build/killswitch.zip"
}

resource "google_storage_bucket" "functions_src" {
  name                        = "${var.project_id}-functions-src"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true
  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_storage_bucket_object" "killswitch" {
  name   = "killswitch-${data.archive_file.killswitch.output_md5}.zip"
  bucket = google_storage_bucket.functions_src.name
  source = data.archive_file.killswitch.output_path
}

resource "google_service_account" "fnbuild" {
  account_id   = "vidquery-fnbuild"
  display_name = "Builds Cloud Run functions"
}

resource "google_project_iam_member" "fnbuild" {
  for_each = toset(["roles/cloudbuild.builds.builder", "roles/logging.logWriter",
  "roles/artifactregistry.writer", "roles/storage.objectViewer"])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.fnbuild.email}"
}

# The kill switch may update (stop) the llm service and act as its runtime identity.
resource "google_cloud_run_v2_service_iam_member" "killswitch_updates_llm" {
  count    = local.llm_enabled ? 1 : 0
  name     = google_cloud_run_v2_service.llm[0].name
  location = var.region
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.killswitch.email}"
}

resource "google_service_account_iam_member" "killswitch_acts_as_llm" {
  service_account_id = google_service_account.llm.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.killswitch.email}"
}

resource "google_project_iam_member" "killswitch_events" {
  for_each = toset(["roles/eventarc.eventReceiver", "roles/run.invoker", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.killswitch.email}"
}

resource "google_cloudfunctions2_function" "killswitch" {
  name     = "vidquery-killswitch"
  location = var.region

  build_config {
    runtime         = "python312"
    entry_point     = "on_budget"
    service_account = google_service_account.fnbuild.id
    source {
      storage_source {
        bucket = google_storage_bucket.functions_src.name
        object = google_storage_bucket_object.killswitch.name
      }
    }
  }

  service_config {
    max_instance_count    = 1
    available_memory      = "256M"
    timeout_seconds       = 120
    service_account_email = google_service_account.killswitch.email
    environment_variables = {
      PROJECT_ID = var.project_id
      REGION     = var.region
      SERVICE    = "vidquery-llm"
    }
  }

  event_trigger {
    trigger_region        = var.region
    event_type            = "google.cloud.pubsub.topic.v1.messagePublished"
    pubsub_topic          = google_pubsub_topic.budget.id
    retry_policy          = "RETRY_POLICY_RETRY"
    service_account_email = google_service_account.killswitch.email
  }

  depends_on = [google_project_service.enabled, google_project_iam_member.fnbuild]
}
