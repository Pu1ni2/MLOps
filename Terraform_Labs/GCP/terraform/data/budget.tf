# One budget for both projects. Billing admins get an email at 50% and 100% of it, and when Google forecasts
# the month will go over. It counts the cost before credits: with education credits the cost after credits
# stays at $0, and the budget would never warn you that the credits are being used up.

data "google_project" "serving" {
  project_id = var.serving_project_id
}

resource "google_billing_budget" "lab" {
  billing_account = var.billing_account
  display_name    = "Lab 6 (data and serving projects)"

  budget_filter {
    projects               = ["projects/${data.google_project.data.number}", "projects/${data.google_project.serving.number}"]
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.budget_usd)
    }
  }

  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 1.0
  }
  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "FORECASTED_SPEND"
  }

  depends_on = [google_project_service.data]
}
