data "google_project" "this" {
  project_id = var.project_id
}

locals {
  project_number  = var.project_number != "" ? var.project_number : data.google_project.this.number
  billing_account = var.billing_account != "" ? var.billing_account : data.google_project.this.billing_account
  alert_channels  = [for c in google_monitoring_notification_channel.email : c.id]
  services = [
    "artifactregistry.googleapis.com",
    "billingbudgets.googleapis.com",
    "cloudbilling.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudfunctions.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "cloudtrace.googleapis.com",
    "eventarc.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "pubsub.googleapis.com",
    "run.googleapis.com",
    "serviceusage.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com",
  ]
  deployer_email = "github-deployer@${var.project_id}.iam.gserviceaccount.com"
}

resource "google_project_service" "enabled" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

# ------------------------------------------------------------------ images
resource "google_artifact_registry_repository" "images" {
  repository_id = "vidquery"
  location      = var.region
  format        = "DOCKER"
  description   = "vidquery api and llm images"

  # Storage is billed per GB-month: keep the 3 newest versions of each image, drop the rest.
  cleanup_policy_dry_run = false
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 3
    }
  }
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "604800s" # 7 days; the KEEP rule above wins for the 3 newest
    }
  }
  depends_on = [google_project_service.enabled]
}

# ----------------------------------------------------------------- buckets
# Public, read-only, demo media only (library mp4s and thumbnails). Nothing else goes here.
resource "google_storage_bucket" "media" {
  name                        = "${var.project_id}-media"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = true
  cors {
    origin          = ["*"]
    method          = ["GET", "HEAD"]
    response_header = ["Content-Type", "Range", "Accept-Ranges", "Content-Length"]
    max_age_seconds = 3600
  }
  depends_on = [google_project_service.enabled]
}

resource "google_storage_bucket_iam_member" "media_public" {
  bucket = google_storage_bucket.media.name
  role   = "roles/storage.objectViewer"
  member = "allUsers"
}

# --------------------------------------------------------- runtime identities
resource "google_service_account" "api" {
  account_id   = "vidquery-api"
  display_name = "vidquery api (Cloud Run)"
}

resource "google_service_account" "llm" {
  account_id   = "vidquery-llm"
  display_name = "vidquery llm (Cloud Run)"
}

resource "google_service_account" "killswitch" {
  account_id   = "vidquery-killswitch"
  display_name = "Budget kill switch (scales the llm service to zero)"
}

resource "google_storage_bucket_iam_member" "api_reads_library" {
  bucket = var.library_bucket
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.api.email}"
}

resource "google_storage_bucket_iam_member" "llm_reads_library" {
  bucket = var.library_bucket
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.llm.email}"
}

resource "google_project_iam_member" "api_telemetry" {
  for_each = toset(["roles/cloudtrace.agent", "roles/monitoring.metricWriter", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.api.email}"
}

resource "google_project_iam_member" "llm_telemetry" {
  for_each = toset(["roles/monitoring.metricWriter", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.llm.email}"
}
