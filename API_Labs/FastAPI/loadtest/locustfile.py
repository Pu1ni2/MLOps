"""
Locust users for the load study (study.py) and for Locust's web UI (the "locust" service in docker-compose.yaml).

    PredictUser   sends a random real penguin to the route being tested, then the next one as soon as the answer
                  arrives (so N users means N requests in flight at all times)
    HealthProbe   one of them: asks /health every 0.1 s, to see whether the API stays responsive under load

The route is a command-line option (--route), also shown in the web UI:
    /v1/predict              micro-batched, waiting up to MAX_WAIT_MS for more requests (the API's real route)
    /study/batched-no-wait   micro-batched, never waiting
    /study/threadpool        a plain def endpoint: one call to the model per request, in FastAPI's worker threads
    /study/original-style    an async def endpoint calling the model directly, as the original lab did
"""
import csv
import random

from locust import FastHttpUser, constant, events, task

MEASUREMENTS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def load_penguins(path="/data/penguins.csv"):
    """The 342 penguins with all four measurements, as API requests (sex left out when it isn't known)."""
    penguins = []
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if "NA" in (row[column] for column in MEASUREMENTS):
                continue
            penguin = {column: float(row[column]) for column in MEASUREMENTS} | {"island": row["island"]}
            if row["sex"] != "NA":
                penguin["sex"] = row["sex"]
            penguins.append(penguin)
    return penguins


PENGUINS = load_penguins()


@events.init_command_line_parser.add_listener
def add_route_option(parser):
    parser.add_argument("--route", default="/v1/predict", include_in_web_ui=True,
                        help="the prediction route to load: /v1/predict, /study/batched-no-wait, /study/threadpool "
                             "or /study/original-style")


class PredictUser(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        route = self.environment.parsed_options.route
        self.client.post(route, json=random.choice(PENGUINS), name=route)


class HealthProbe(FastHttpUser):
    fixed_count = 1
    wait_time = constant(0.1)

    @task
    def health(self):
        self.client.get("/health", name="/health")
