# The VM runs only around the daily DAG run: on at 17:30, off at 19:00 (New York time). The rest of the day
# it is stopped, and a stopped VM costs only its disk. Google may start or stop it a few minutes late.

resource "google_compute_resource_policy" "daily_window" {
  name        = "airflow-daily-window"
  region      = var.region
  description = "Turns the Airflow VM on before the daily DAG run and off after it"

  instance_schedule_policy {
    vm_start_schedule {
      schedule = var.vm_start_cron
    }
    vm_stop_schedule {
      schedule = var.vm_stop_cron
    }
    time_zone = var.time_zone
  }

  depends_on = [google_project_service.data]
}
