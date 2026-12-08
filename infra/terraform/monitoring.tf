# Observability: log-based metrics from the api's JSON logs, an uptime check, alert policies
# (email) and one dashboard. Request latency and error rates come from Cloud Run's built-in
# metrics; agent and GPU metrics come from the structured "agent" log lines.

locals {
  api_filter = "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"vidquery-api\""
  api_host   = var.enable_api ? trimprefix(google_cloud_run_v2_service.api[0].uri, "https://") : ""
}

resource "google_logging_metric" "agent_questions" {
  name   = "vidquery/agent_questions"
  filter = "${local.api_filter} AND jsonPayload.event=\"agent\""
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    unit        = "1"
  }
}

resource "google_logging_metric" "llm_cold_starts" {
  name   = "vidquery/llm_cold_starts"
  filter = "${local.api_filter} AND jsonPayload.event=\"agent\" AND jsonPayload.cold_start=true"
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    unit        = "1"
  }
}

resource "google_logging_metric" "agent_steps" {
  name            = "vidquery/agent_steps"
  filter          = "${local.api_filter} AND jsonPayload.event=\"agent\""
  value_extractor = "EXTRACT(jsonPayload.steps)"
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "DISTRIBUTION"
    unit        = "1"
  }
  bucket_options {
    linear_buckets {
      num_finite_buckets = 7
      width              = 1
      offset             = 0
    }
  }
}

resource "google_logging_metric" "search_latency" {
  name            = "vidquery/search_latency"
  filter          = "${local.api_filter} AND jsonPayload.event=\"request\" AND jsonPayload.route=\"/search\""
  value_extractor = "EXTRACT(jsonPayload.latency_ms)"
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "DISTRIBUTION"
    unit        = "ms"
  }
  bucket_options {
    exponential_buckets {
      num_finite_buckets = 20
      growth_factor      = 1.5
      scale              = 5
    }
  }
}

# ------------------------------------------------------------------- uptime
resource "google_monitoring_uptime_check_config" "api_health" {
  count        = var.enable_api ? 1 : 0
  display_name = "vidquery api /health"
  timeout      = "60s" # covers an api cold start
  period       = "900s"

  http_check {
    path         = "/health"
    port         = 443
    use_ssl      = true
    validate_ssl = true
    accepted_response_status_codes {
      status_class = "STATUS_CLASS_2XX"
    }
  }
  content_matchers {
    content = "\"status\":\"ok\""
    matcher = "CONTAINS_STRING"
  }
  monitored_resource {
    type = "uptime_url"
    labels = {
      project_id = var.project_id
      host       = local.api_host
    }
  }
}

# ------------------------------------------------------------------- alerts
resource "google_monitoring_alert_policy" "uptime" {
  count        = var.enable_api ? 1 : 0
  display_name = "vidquery api is down"
  combiner     = "OR"
  conditions {
    display_name = "/health failing"
    condition_threshold {
      filter          = "metric.type=\"monitoring.googleapis.com/uptime_check/check_passed\" AND resource.type=\"uptime_url\" AND metric.label.check_id=\"${google_monitoring_uptime_check_config.api_health[0].uptime_check_id}\""
      comparison      = "COMPARISON_GT"
      threshold_value = 1
      duration        = "1200s"
      aggregations {
        alignment_period     = "1200s"
        per_series_aligner   = "ALIGN_NEXT_OLDER"
        cross_series_reducer = "REDUCE_COUNT_FALSE"
        group_by_fields      = ["resource.label.host"]
      }
    }
  }
  notification_channels = local.alert_channels
  documentation {
    content   = "The api's /health check failed from more than one region. See docs/runbook.md#api-down."
    mime_type = "text/markdown"
  }
}

resource "google_monitoring_alert_policy" "errors" {
  display_name = "vidquery api 5xx errors"
  combiner     = "OR"
  conditions {
    display_name = "5xx responses"
    condition_threshold {
      filter          = "metric.type=\"run.googleapis.com/request_count\" AND resource.type=\"cloud_run_revision\" AND resource.label.service_name=\"vidquery-api\" AND metric.label.response_code_class=\"5xx\""
      comparison      = "COMPARISON_GT"
      threshold_value = 5
      duration        = "0s"
      aggregations {
        alignment_period     = "600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }
  notification_channels = local.alert_channels
  documentation {
    content   = "More than 5 server errors in 10 minutes. See docs/runbook.md#errors."
    mime_type = "text/markdown"
  }
  depends_on = [google_project_service.enabled]
}

resource "google_monitoring_alert_policy" "latency" {
  display_name = "vidquery api slow (p95)"
  combiner     = "OR"
  conditions {
    display_name = "p95 request latency > 5 s"
    condition_threshold {
      filter          = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.search_latency.name}\" AND resource.type=\"cloud_run_revision\""
      comparison      = "COMPARISON_GT"
      threshold_value = 5000
      duration        = "900s"
      aggregations {
        alignment_period     = "300s"
        per_series_aligner   = "ALIGN_PERCENTILE_95"
        cross_series_reducer = "REDUCE_MAX"
      }
    }
  }
  notification_channels = local.alert_channels
  documentation {
    content   = "Search p95 above 5 s for 15 minutes. See docs/runbook.md#slow."
    mime_type = "text/markdown"
  }
}

# Cost guard: the GPU instance should come and go; an hour of continuous uptime means something
# keeps it busy (or a min instance was set by hand).
resource "google_monitoring_alert_policy" "llm_long_running" {
  display_name = "vidquery llm has been running for over an hour"
  combiner     = "OR"
  conditions {
    display_name = "llm instances > 0 for 60 min"
    condition_threshold {
      filter          = "metric.type=\"run.googleapis.com/container/instance_count\" AND resource.type=\"cloud_run_revision\" AND resource.label.service_name=\"vidquery-llm\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "3600s"
      aggregations {
        alignment_period     = "300s"
        per_series_aligner   = "ALIGN_MAX"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }
  notification_channels = local.alert_channels
  documentation {
    content   = "The llm service (GPU in gpu mode) has had an instance for an hour. Check traffic and the agent cap; see docs/runbook.md#gpu-cost."
    mime_type = "text/markdown"
  }
  depends_on = [google_project_service.enabled]
}

# ---------------------------------------------------------------- dashboard
# Written the way the API stores it (targetAxis set, zero positions omitted) so plans stay empty.
resource "google_monitoring_dashboard" "main" {
  dashboard_json = jsonencode({
    displayName = "vidquery demo"
    mosaicLayout = {
      columns = 12
      tiles = [
        { width = 6, height = 4, widget = {
          title = "api request latency p50 / p95 (ms)"
          xyChart = { dataSets = [
            for p in ["ALIGN_PERCENTILE_50", "ALIGN_PERCENTILE_95"] : {
              plotType = "LINE", targetAxis = "Y1"
              timeSeriesQuery = { timeSeriesFilter = {
                filter      = "metric.type=\"run.googleapis.com/request_latencies\" AND resource.type=\"cloud_run_revision\" AND resource.label.service_name=\"vidquery-api\""
                aggregation = { alignmentPeriod = "300s", perSeriesAligner = p, crossSeriesReducer = "REDUCE_MAX" }
              } }
            }
          ] }
        } },
        { xPos = 6, width = 6, height = 4, widget = {
          title = "api requests by response class"
          xyChart = { dataSets = [{
            plotType = "STACKED_BAR", targetAxis = "Y1"
            timeSeriesQuery = { timeSeriesFilter = {
              filter      = "metric.type=\"run.googleapis.com/request_count\" AND resource.type=\"cloud_run_revision\" AND resource.label.service_name=\"vidquery-api\""
              aggregation = { alignmentPeriod = "300s", perSeriesAligner = "ALIGN_SUM", crossSeriesReducer = "REDUCE_SUM", groupByFields = ["metric.label.response_code_class"] }
            } }
          }] }
        } },
        { yPos = 4, width = 6, height = 4, widget = {
          title = "search latency p50 / p95 (ms, from JSON logs)"
          xyChart = { dataSets = [
            for p in ["ALIGN_PERCENTILE_50", "ALIGN_PERCENTILE_95"] : {
              plotType = "LINE", targetAxis = "Y1"
              timeSeriesQuery = { timeSeriesFilter = {
                filter      = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.search_latency.name}\" AND resource.type=\"cloud_run_revision\""
                aggregation = { alignmentPeriod = "300s", perSeriesAligner = p, crossSeriesReducer = "REDUCE_MAX" }
              } }
            }
          ] }
        } },
        { xPos = 6, yPos = 4, width = 6, height = 4, widget = {
          title = "instances (api, llm)"
          xyChart = { dataSets = [{
            plotType = "LINE", targetAxis = "Y1"
            timeSeriesQuery = { timeSeriesFilter = {
              filter      = "metric.type=\"run.googleapis.com/container/instance_count\" AND resource.type=\"cloud_run_revision\""
              aggregation = { alignmentPeriod = "60s", perSeriesAligner = "ALIGN_MAX", crossSeriesReducer = "REDUCE_SUM", groupByFields = ["resource.label.service_name"] }
            } }
          }] }
        } },
        { yPos = 8, width = 4, height = 4, widget = {
          title = "agent questions"
          xyChart = { dataSets = [{
            plotType = "STACKED_BAR", targetAxis = "Y1"
            timeSeriesQuery = { timeSeriesFilter = {
              filter      = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.agent_questions.name}\" AND resource.type=\"cloud_run_revision\""
              aggregation = { alignmentPeriod = "3600s", perSeriesAligner = "ALIGN_SUM", crossSeriesReducer = "REDUCE_SUM" }
            } }
          }] }
        } },
        { xPos = 4, yPos = 8, width = 4, height = 4, widget = {
          title = "GPU / llm cold starts"
          xyChart = { dataSets = [{
            plotType = "STACKED_BAR", targetAxis = "Y1"
            timeSeriesQuery = { timeSeriesFilter = {
              filter      = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.llm_cold_starts.name}\" AND resource.type=\"cloud_run_revision\""
              aggregation = { alignmentPeriod = "3600s", perSeriesAligner = "ALIGN_SUM", crossSeriesReducer = "REDUCE_SUM" }
            } }
          }] }
        } },
        { xPos = 8, yPos = 8, width = 4, height = 4, widget = {
          title = "agent steps per question (p50 / p95)"
          xyChart = { dataSets = [
            for p in ["ALIGN_PERCENTILE_50", "ALIGN_PERCENTILE_95"] : {
              plotType = "LINE", targetAxis = "Y1"
              timeSeriesQuery = { timeSeriesFilter = {
                filter      = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.agent_steps.name}\" AND resource.type=\"cloud_run_revision\""
                aggregation = { alignmentPeriod = "3600s", perSeriesAligner = p, crossSeriesReducer = "REDUCE_MAX" }
              } }
            }
          ] }
        } },
      ]
    }
  })
  depends_on = [google_project_service.enabled]
}
