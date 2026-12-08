# 20/month budget on this project, in the billing account's currency (see variables.tf). Credits are EXCLUDED so the budget tracks real usage even on
# a free-trial account (with credits included, net spend stays at $0 and nothing would fire).
# Alerts at 50/90/100% go to the email channel; every update is also published to Pub/Sub, where
# the kill switch (killswitch.tf) scales the llm service to zero once spend reaches 100%.
# Budget data lags actual usage by hours, so this is a backstop, not a hard cap.

resource "google_pubsub_topic" "budget" {
  name       = "budget-alerts"
  depends_on = [google_project_service.enabled]
}

resource "google_monitoring_notification_channel" "email" {
  count        = nonsensitive(var.alert_email != "") ? 1 : 0
  display_name = "vidquery owner email"
  type         = "email"
  labels = {
    email_address = var.alert_email
  }
  depends_on = [google_project_service.enabled]
}

# The budget amount must be in the billing account's currency, so read it instead of assuming USD.
data "google_billing_account" "this" {
  billing_account = local.billing_account
  lookup_projects = false
}

resource "google_billing_budget" "monthly" {
  billing_account = local.billing_account
  display_name    = "vidquery-demo monthly"

  budget_filter {
    projects               = ["projects/${local.project_number}"]
    calendar_period        = "MONTH"
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      currency_code = data.google_billing_account.this.currency_code
      units         = tostring(var.monthly_budget)
    }
  }

  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 0.9
  }
  threshold_rules {
    threshold_percent = 1.0
  }

  all_updates_rule {
    pubsub_topic                     = google_pubsub_topic.budget.id
    schema_version                   = "1.0"
    monitoring_notification_channels = local.alert_channels
    disable_default_iam_recipients   = false
  }
  depends_on = [google_project_service.enabled]
}

# The Billing service publishes budget notifications with this Google-managed identity.
resource "google_pubsub_topic_iam_member" "billing_publishes" {
  topic  = google_pubsub_topic.budget.id
  role   = "roles/pubsub.publisher"
  member = "serviceAccount:billing-budget-alert@system.gserviceaccount.com"
}
