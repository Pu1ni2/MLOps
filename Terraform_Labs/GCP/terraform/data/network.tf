# A private network for the VM. The VM gets no public IP address, so nothing on the internet can reach it:
#   - you reach it through Identity-Aware Proxy (IAP): SSH and the Airflow UI, after Google checks your login
#   - it reaches Google's APIs (Cloud Storage, Secret Manager) through Private Google Access
#   - it reaches the internet (Ubuntu packages, Docker Hub, Cloud Run) through Cloud NAT, outbound only

resource "google_compute_network" "lab" {
  name                    = "lab-vpc"
  description             = "Private network for the Airflow VM"
  auto_create_subnetworks = false

  depends_on = [google_project_service.data]
}

resource "google_compute_subnetwork" "lab" {
  name                     = "lab-subnet"
  network                  = google_compute_network.lab.id
  region                   = var.region
  ip_cidr_range            = "10.10.0.0/24"
  private_ip_google_access = true
}

# The only way in: Google's IAP range, on SSH (22) and the Airflow UI (8080). Everything else is blocked by
# the network's built-in "deny all incoming" rule.
resource "google_compute_firewall" "iap_in" {
  name          = "allow-iap-ssh-and-airflow-ui"
  network       = google_compute_network.lab.name
  description   = "Only Identity-Aware Proxy may reach the Airflow VM, on SSH and the Airflow UI"
  direction     = "INGRESS"
  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["airflow"]

  allow {
    protocol = "tcp"
    ports    = ["22", "8080"]
  }
}

resource "google_compute_router" "lab" {
  name    = "lab-router"
  network = google_compute_network.lab.id
  region  = var.region
}

resource "google_compute_router_nat" "lab" {
  name                               = "lab-nat"
  router                             = google_compute_router.lab.name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}
