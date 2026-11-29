"""
The load study: how many requests one API container (1 CPU) answers, and how fast, when the same model is served
four ways. Run it with the API up:

    docker compose --profile tools run --rm loadtest                                           (about 7 minutes)
    docker compose --profile tools run --rm loadtest python study.py --rounds 1 --seconds 5    (a quick look)
    docker compose --profile tools run --rm loadtest python study.py --charts-only             (redraw the charts)

For each number of users (1, 4, 16, 64) it runs Locust against each route in turn for --seconds, and repeats it all
--rounds times. The tables and charts use the median of the rounds: running the routes in turn, round after round,
keeps them comparable even if the computer speeds up or slows down between runs.

Writes to results/:
    load_study_runs.csv   every run
    load_study.csv        per route and number of users: the median of the rounds
    throughput.png, latency.png, health.png
"""
import argparse
import csv
import os
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import plots

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "/results"))
MAX_WAIT_MS = os.environ.get("MAX_WAIT_MS", "5")

STYLES = [
    {"label": f"Batched, {MAX_WAIT_MS} ms wait", "route": "/v1/predict", "batcher": "main",
     "about": f"micro-batched, waiting up to {MAX_WAIT_MS} ms for more requests (the API's real route)"},
    {"label": "Batched, no wait", "route": "/study/batched-no-wait", "batcher": "no-wait",
     "about": "micro-batched, taking only the requests already queued"},
    {"label": "Threadpool", "route": "/study/threadpool", "batcher": None,
     "about": "a plain def endpoint: one call to the model per request, in FastAPI's worker threads"},
    {"label": "Original style", "route": "/study/original-style", "batcher": None,
     "about": "an async def endpoint calling the model directly, as the original lab did"},
]
NUMBERS = ["requests_per_s", "answered", "p50_ms", "p95_ms", "p99_ms", "failures", "health_answered",
           "health_p50_ms", "health_p95_ms", "average_batch"]
# Locust only times the requests that finish during a run. With fewer answers than this, their times say little
# (the slowest requests never finished), so no time is reported for that run.
MIN_ANSWERS = 20
MIN_HEALTH_ANSWERS = 5


def get(path):
    with urllib.request.urlopen(API_URL + path, timeout=10) as response:
        return response.read().decode()


def metric(text, name, labels=""):
    """A value from the API's /metrics, e.g. metric(text, "penguin_batch_size_sum", '{batcher="main"}')."""
    for line in text.splitlines():
        if line.startswith(name + labels + " "):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def wait_until_ready(timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            get("/ready")
            return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"The API at {API_URL} isn't ready. Start it with: docker compose up -d")


def wait_until_idle(timeout=120):
    """Waits until the API has finished the requests left over from the last run (only the /metrics call itself)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if metric(get("/metrics"), "http_requests_in_progress") <= 1:
            return
        time.sleep(0.5)


def warm_up(penguin):
    for style in STYLES:
        for _ in range(10):
            request = urllib.request.Request(API_URL + style["route"], data=penguin,
                                             headers={"Content-Type": "application/json"})
            urllib.request.urlopen(request, timeout=30).read()


def run(style, users, seconds):
    """One Locust run: `users` prediction users plus one /health probe, for `seconds`."""
    batcher_labels = f'{{batcher="{style["batcher"]}"}}'
    before = get("/metrics")
    with tempfile.TemporaryDirectory() as folder:
        command = ["locust", "-f", "/loadtest/locustfile.py", "--headless", "--host", API_URL,
                   "--users", str(users + 1), "--spawn-rate", str(users + 1), "--run-time", f"{seconds}s",
                   "--reset-stats", "--route", style["route"], "--csv", f"{folder}/run", "--only-summary",
                   "--loglevel", "WARNING", "--exit-code-on-error", "0"]
        subprocess.run(command, check=True, capture_output=True, text=True)
        with open(f"{folder}/run_stats.csv", newline="") as file:
            rows = {row["Name"]: row for row in csv.DictReader(file)}
    after = get("/metrics")
    predict, health = rows.get(style["route"], {}), rows.get("/health", {})
    batches = metric(after, "penguin_batch_size_count", batcher_labels) - metric(before, "penguin_batch_size_count", batcher_labels)
    penguins = metric(after, "penguin_batch_size_sum", batcher_labels) - metric(before, "penguin_batch_size_sum", batcher_labels)
    answered = int(predict.get("Request Count", 0) or 0)
    health_answered = int(health.get("Request Count", 0) or 0)

    def time_ms(row, column, enough):
        return float(row[column]) if enough else None

    return {
        "requests_per_s": round(float(predict.get("Requests/s", 0) or 0), 1),
        "answered": answered,
        "p50_ms": time_ms(predict, "50%", answered >= MIN_ANSWERS),
        "p95_ms": time_ms(predict, "95%", answered >= MIN_ANSWERS),
        "p99_ms": time_ms(predict, "99%", answered >= MIN_ANSWERS),
        "failures": int(predict.get("Failure Count", 0) or 0),
        "health_answered": health_answered,
        "health_p50_ms": time_ms(health, "50%", health_answered >= MIN_HEALTH_ANSWERS),
        "health_p95_ms": time_ms(health, "95%", health_answered >= MIN_HEALTH_ANSWERS),
        "average_batch": round(penguins / batches, 1) if style["batcher"] and batches else None,
    }


def median(values):
    """The median, or None when most runs had no value (too few answers to time)."""
    present = [value for value in values if value is not None]
    return round(statistics.median(present), 1) if len(present) > len(values) / 2 else None


def shown(value, unit=""):
    return "-" if value is None else f"{value:g}{unit}"


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_summary(path):
    """load_study.csv as written by main(): numbers back to numbers, empty cells back to None."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["users"] = int(row["users"])
        for field in NUMBERS:
            row[field] = float(row[field]) if row[field] else None
    return rows


def charts(summary, levels, seconds):
    def series(field):
        return [(style["label"], [next(row[field] for row in summary if row["route"] == style["route"]
                                       and row["users"] == users) for users in levels]) for style in STYLES]

    def missing_note(field, minimum):
        gaps = any(value is None for _, values in series(field) for value in values)
        return f" A missing point: fewer than {minimum} answers came back during the run." if gaps else ""

    setup = f"One API container limited to 1 CPU; each run {seconds} s, median of the rounds."
    figures = {
        "throughput.png": plots.line_chart(
            "Requests answered per second", f"{setup} Each user sends its next request as soon as the answer arrives.",
            levels, series("requests_per_s"), "Requests per second"),
        "latency.png": plots.line_chart(
            "Time to answer a prediction (95th percentile)",
            f"{setup} 95% of requests were answered within this time (log scale)."
            + missing_note("p95_ms", MIN_ANSWERS),
            levels, series("p95_ms"), "Time to answer", log_y=True),
        "health.png": plots.line_chart(
            "Time to answer /health under load (95th percentile)",
            f"{setup} A probe asked /health every 0.1 s during each run (log scale)."
            + missing_note("health_p95_ms", MIN_HEALTH_ANSWERS),
            levels, series("health_p95_ms"), "Time to answer /health", log_y=True),
    }
    for name, figure in figures.items():
        figure.savefig(RESULTS_DIR / name, dpi=150)
        plots.plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Load-test four ways of serving the model.")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--users", default="1,4,16,64", help="comma-separated numbers of users")
    parser.add_argument("--charts-only", action="store_true",
                        help="redraw the charts from results/load_study.csv, without running Locust")
    options = parser.parse_args()
    levels = [int(number) for number in options.users.split(",")]

    if options.charts_only:
        summary = read_summary(RESULTS_DIR / "load_study.csv")
        charts(summary, sorted({row["users"] for row in summary}), options.seconds)
        print(f"Charts redrawn in {RESULTS_DIR}: throughput.png, latency.png, health.png")
        return

    wait_until_ready()
    if not Path("/data/penguins.csv").exists():
        raise SystemExit("The penguin data isn't mounted at /data: run this through docker compose.")
    warm_up(b'{"bill_length_mm": 46.4, "bill_depth_mm": 15.0, "flipper_length_mm": 216, "body_mass_g": 4700, '
            b'"island": "Biscoe", "sex": "female"}')
    runs_total = options.rounds * len(levels) * len(STYLES)
    print(f"{runs_total} runs of {options.seconds} s: about {round(runs_total * (options.seconds + 4) / 60)} minutes",
          flush=True)

    runs = []
    for round_number in range(1, options.rounds + 1):
        for users in levels:
            for style in STYLES:
                wait_until_idle()
                result = run(style, users, options.seconds)
                runs.append({"round": round_number, "route": style["route"], "label": style["label"],
                             "users": users, **result})
                batch = f", average batch {result['average_batch']}" if result["average_batch"] else ""
                print(f"round {round_number}, {users:2d} users, {style['label']:18s}: {result['requests_per_s']:7.1f}"
                      f" req/s ({result['answered']} answered), p95 {shown(result['p95_ms'], ' ms')}, /health p95 "
                      f"{shown(result['health_p95_ms'], ' ms')} ({result['health_answered']} answered){batch}",
                      flush=True)

    summary = []
    for style in STYLES:
        for users in levels:
            same = [run_ for run_ in runs if run_["route"] == style["route"] and run_["users"] == users]
            summary.append({"route": style["route"], "label": style["label"], "about": style["about"], "users": users,
                            **{field: median([run_[field] for run_ in same]) for field in NUMBERS}})

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(RESULTS_DIR / "load_study_runs.csv", runs)
    write_csv(RESULTS_DIR / "load_study.csv", summary)
    charts(summary, levels, options.seconds)

    load_seconds = metric(get("/metrics"), "penguin_model_load_seconds")
    print(f"\nLoading the model took {load_seconds * 1000:.0f} ms when the API started. The original lab reloaded its "
          f"model on every request: with this model, that would add about {load_seconds * 1000:.0f} ms to each one.")
    print(f"\nMedian of the rounds (- : fewer than {MIN_ANSWERS} answers to time):")
    print(f"{'route':24s} {'users':>5s} {'req/s':>8s} {'p50 ms':>8s} {'p95 ms':>8s} {'/health p95':>12s} {'batch':>6s}")
    for row in summary:
        print(f"{row['route']:24s} {row['users']:5d} {row['requests_per_s']:8.1f} {shown(row['p50_ms']):>8s} "
              f"{shown(row['p95_ms']):>8s} {shown(row['health_p95_ms']):>12s} {shown(row['average_batch']):>6s}")
    print(f"\nWritten to {RESULTS_DIR}: load_study_runs.csv, load_study.csv, throughput.png, latency.png, health.png")


if __name__ == "__main__":
    main()
