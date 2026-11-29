# FastAPI Lab: Serving a Model as a Production-Style API

A prediction API for penguin species (Adelie, Chinstrap or Gentoo), built with FastAPI and uvicorn and run in Docker.

**It checks everything it is sent.**
- Impossible values, such as a negative weight, an island that doesn't exist or a misspelled field name, are rejected with an error that names each wrong field.
- Unusual values, outside what the model saw in training, are answered with a warning.
- Every error has the same shape, and every response carries a request ID.

**It handles the model safely.** The model is:
- trained when the image is built;
- saved with skops instead of pickle;
- checked against its model card's SHA-256;
- loaded once, when the API starts. The API refuses to start with a model file that doesn't match its card.

**It's built for load.** Requests that arrive together share one call to the model (micro-batching), made in a thread of its own, so the API keeps answering while the model works. A load study with Locust compares it with the original lab's approach. At 64 users it answers **11× more requests per second**, and its health check stays fast instead of stalling.

**It reports on itself:**
- one JSON log line per request;
- Prometheus metrics;
- liveness and readiness checks.

![The API's interactive documentation](screenshots/01_docs.png)

## How it works

```
docker compose
  api       FastAPI + uvicorn, limited to 1 CPU; the model is trained into the image when it is built
  tests     pytest                                                (on demand)
  loadtest  the load study with Locust, writes results/           (on demand)
  locust    Locust's web UI at http://localhost:8089              (on demand)

POST /v1/predict, step by step
  1. middleware       gives the request an ID and starts a timer
  2. schema check     impossible values -> 422 error (problem details); unusual values -> warnings
  3. micro-batcher    waits up to 5 ms for other requests, then answers all of them with one call to the
                      model, in the model's own thread (the event loop stays free)
  4. response         species, chance of each species, warnings, model version, request ID
  5. middleware       writes one JSON log line and updates the metrics
```

| Endpoint | What it does |
|----------|--------------|
| `POST /v1/predict` | One penguin: its species, the chance of each species and any warnings |
| `POST /v1/predict/batch` | Up to 1,000 penguins, answered with one call to the model |
| `GET /v1/model` | The model card: version, SHA-256, classes, training ranges, test scores, library versions |
| `GET /health` | Liveness: the process is up and its event loop answers |
| `GET /ready` | Readiness: the model is loaded and the batcher is running (503 until then) |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Interactive documentation, with ready-made examples |

## Results

### The model

A random forest (300 trees) trained on 273 penguins and scored on the 69 it never saw: **accuracy 1.0, macro F1 1.0, log loss 0.034**. These measurements tell the three species apart easily. The lab is about serving the model, not about the model itself.

### Why micro-batching pays off

One call to the model takes about the same time for 1 penguin as for 256, because most of the time goes into running the pipeline and walking 300 trees. Measured in the API's container (1 CPU) with `python -m penguin_api.benchmark`:

| Penguins per call | Time per call | Most penguins per second |
|------------------:|--------------:|-------------------------:|
| 1 | 11.2 ms | 89 |
| 4 | 10.6 ms | 377 |
| 16 | 10.6 ms | 1,513 |
| 64 | 11.3 ms | 5,669 |
| 256 | 12.1 ms | 21,204 |

Answered one at a time, the model caps the API at about 90 predictions per second.

### The load study

Four ways of serving the same model, each loaded by 1 to 64 Locust users. Each user sends its next request as soon as the answer arrives. All four give identical answers; the tests check it.

| Style | How it calls the model |
|-------|------------------------|
| **Batched, 5 ms wait** | The API's real route, `/v1/predict`. Micro-batched, waiting up to 5 ms for more requests |
| Batched, no wait | Micro-batched, but taking only the requests already queued |
| Threadpool | A plain `def` endpoint: FastAPI runs it in a worker thread, one model call per request |
| Original style | An `async def` endpoint that calls the model directly, as the original lab did |

Requests per second (median of 2 rounds, 10 s each; one API container with 1 CPU):

| Users | Batched, 5 ms wait | Batched, no wait | Threadpool | Original style |
|------:|-------------------:|-----------------:|-----------:|---------------:|
| 1 | 44 | 62 | 65 | 76 |
| 4 | **174** | 63 | 16 | 80 |
| 16 | **606** | 196 | 15 | 82 |
| 64 | **901** | 595 | 0.3 | 81 |

![Requests answered per second](results/throughput.png)

How long `/health` took to answer while the predictions ran (95th percentile). A probe asked every 0.1 s:

![Time to answer /health under load](results/health.png)

What it shows:

- **Original style: every request waits in line, and so does `/health`.**
  - The model runs on the event loop, so nothing else happens while it works: about 80 requests per second, whether 1 user asks or 64.
  - At 64 users, `/health` took 800 ms (95th percentile) and answered only 16 times in 10 s instead of about 90.
  - A container platform that restarts an API whose health check takes over 1 second would restart this one under load.
- **Threadpool: `/health` stays fast, but the predictions collapse.** From 65 requests per second with 1 user, it falls to 16 with 4 users. At 64 users only 3 requests finished in each 10 s run.
  - The threads run the model at the same time and take turns on Python's GIL. The forest releases and re-takes the GIL for each of its 300 trees, so the threads keep handing it back and forth instead of working.
  - It also flooded the log with a scikit-learn warning. Around every tree, scikit-learn resets Python's warning filters, which all threads share by default. The image now sets `PYTHON_CONTEXT_AWARE_WARNINGS=1` (Python 3.14), which gives each thread its own filters.
- **Micro-batching: 901 requests per second at 64 users, 11× the original style.**
  - On average 31.9 penguins shared each model call.
  - `/health` kept answering within about 50 ms.
  - The model runs in one thread of its own, one call after another, so the threads never fight over the GIL.
- **Waiting 5 ms for more requests matters.**
  - Without the wait, each call takes only the requests already queued. With 4 users that was mostly 1 or 2 (1.9 on average), so they got only 63 requests per second.
  - With the wait, all 4 share one call: 174 requests per second.
  - The cost: a user alone waits about 6 ms longer (44 instead of 62 requests per second).
- **Loading the model takes about 150 ms.** The original lab reloaded its model from disk on every request. This API loads it once, at start-up.

Two runs of the study agreed within 8% for every style, except the collapsing threadpool (12%). The numbers still depend on the computer: on battery, this laptop ran every style about 3 times slower, though the ranking stayed the same. Compare the styles with each other rather than with these numbers.

## Data

The [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/) data, made as an alternative to the Iris data the original lab used. It has 344 penguins of three species from three islands in Antarctica, with bill length and depth, flipper length, body mass and sex.

- The 2 penguins with no measurements are left out. The 9 whose sex wasn't recorded are kept, and the API also accepts a request without a sex.
- Training uses 273 penguins and testing 69, with the same mix of species in both.

Unlike Iris, the data has text categories (island, sex) and missing values. A real API has to check and handle both.

## Requirements

**On your computer** (nothing else is needed; there is no `pip install` on your machine):

| Tool | Version tested | Notes |
|------|----------------|-------|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, macOS) or Docker Engine (Linux) | Docker 29.4.0 | Docker Desktop must be running |
| Docker Compose | v5.1.2 (included with Docker Desktop) | Any version that supports `docker compose` (with a space) |
| [Git](https://git-scm.com/downloads) | 2.50 | To download the repository |

**Inside the containers** (downloaded and installed automatically by the setup steps below):

| Component | Version |
|-----------|---------|
| Python | 3.14.10 (image `python:3.14-slim`) |
| fastapi, starlette, uvicorn (+ uvloop, httptools) | 0.165.0, 1.10.0, 0.54.0 (+ 0.23.0, 0.9.0) |
| pydantic, pydantic-settings | 2.14.4, 2.16.3 |
| scikit-learn, numpy, pandas, skops | 1.9.1, 2.5.5, 3.1.1, 0.16.0 |
| prometheus-client | 0.26.0 |
| pytest, httpx2 (tests) | 9.2.0, 2.16.2 |
| locust, matplotlib (load study) | 2.47.0, 3.11.2 |

The packages are pinned in [requirements.txt](requirements.txt), [requirements-dev.txt](requirements-dev.txt) and [loadtest/requirements.txt](loadtest/requirements.txt).

## Setup (first time only)

1. **Download the repository** and open the lab folder:

   ```
   git clone https://github.com/Pu1ni2/MLOps.git
   cd MLOps/API_Labs/FastAPI
   ```

2. **Build the image and start the API.** The first build downloads Python and the packages (1 to 2 minutes), then trains the model in a few seconds:

   ```
   docker compose up -d --build
   ```

3. **Check it:**

   ```
   docker compose ps
   ```

   After about 5 seconds, `api` shows `(healthy)`. The interactive documentation is at **http://localhost:8000/docs**.

## Run the lab

1. **Ask the API about a penguin.** The example requests are in [examples/](examples/). The same commands work in PowerShell, Git Bash, macOS and Linux (on macOS and Linux, type `curl` instead of `curl.exe`):

   ```
   curl.exe -s -X POST http://localhost:8000/v1/predict -H "Content-Type: application/json" --data "@examples/penguin.json"
   curl.exe -s -X POST http://localhost:8000/v1/predict -H "Content-Type: application/json" --data "@examples/unusual.json"
   curl.exe -s -X POST http://localhost:8000/v1/predict -H "Content-Type: application/json" --data "@examples/invalid.json"
   curl.exe -s -X POST http://localhost:8000/v1/predict/batch -H "Content-Type: application/json" --data "@examples/batch.json"
   ```

   Add `-i` to see the response headers too (`X-Request-ID`, `X-Model-Version`).

2. **Try it in the browser.** Open http://localhost:8000/docs, then **POST /v1/predict → Try it out**. The **Examples** list has a penguin of each species, a penguin without its sex, an unusually heavy penguin, and two invalid requests. Pick one and press **Execute**.

3. **The model card and the metrics:**

   ```
   curl.exe -s http://localhost:8000/v1/model
   curl.exe -s http://localhost:8000/metrics
   ```

4. **The logs**, one JSON line per request (press Ctrl+C to stop following them):

   ```
   docker compose logs -f api
   ```

5. **The load study** (about 6 minutes). It writes `results/load_study.csv`, `results/load_study_runs.csv` and the three charts, replacing the ones in the repository with your own numbers:

   ```
   docker compose --profile tools run --rm loadtest
   ```

   - For a quick look (about 2 minutes): `docker compose --profile tools run --rm loadtest python study.py --rounds 1 --seconds 5`.
   - To redraw the charts from `results/load_study.csv` without running Locust: `docker compose --profile tools run --rm loadtest python study.py --charts-only`.

6. **Locust's web UI**, to send load by hand and watch it live:

   ```
   docker compose --profile tools up -d locust
   ```

   Open http://localhost:8089. Set the number of users (for example 64) and a ramp-up (64). The **Route** field takes one of the four styles: `/v1/predict`, `/study/batched-no-wait`, `/study/threadpool` or `/study/original-style`. Then press **Start**. Stop Locust with `docker compose stop locust`.

7. **The model-call benchmark** (the table in Results):

   ```
   docker compose run --rm api python -m penguin_api.benchmark
   ```

## What a successful run looks like

**A prediction** (`examples/penguin.json`):

```
{"species":"Gentoo","probabilities":{"Adelie":0.0,"Chinstrap":0.0,"Gentoo":1.0},"warnings":[],
 "model_version":"79f508fc618a","request_id":"0b7b46e248534c13a318227a181e2c20"}
```

**An unusual penguin** (`examples/unusual.json`: 6,800 g, no sex) is answered with warnings:

```
"warnings":["body_mass_g 6800 is outside the range the model was trained on (2700 to 6300), so this prediction is less reliable",
            "sex was not given, so the model treated it as unknown"]
```

**An invalid request** (`examples/invalid.json`) gets a 422 error that names every problem:

```
{"type":"about:blank","title":"Unprocessable Content","status":422,
 "detail":"The request doesn't match the API's schema: see errors for each field.","request_id":"...",
 "errors":[{"field":"flipper_length_mm","message":"Field required"},
           {"field":"body_mass_g","message":"Input should be greater than 0"},
           {"field":"island","message":"Input should be 'Biscoe', 'Dream' or 'Torgersen'"},
           {"field":"flipper_lenght_mm","message":"Extra inputs are not permitted"}]}
```

**The load study** ends with the median of its rounds (shortened; `-` means too few answers to time):

```
Loading the model took 162 ms when the API started. ...

route                    users    req/s   p50 ms   p95 ms  /health p95  batch
/v1/predict                  4    174.2       20       38           30      4
/v1/predict                 64    901.3     66.5      105         51.5   31.9
/study/batched-no-wait       4     63.3       61       99           32    1.9
/study/threadpool            4     16.1      240      345         28.5      -
/study/threadpool           64      0.3        -        -         38.5      -
/study/original-style       64     80.9      345      695          800      -
```

**A log line:**

```
{"time": "2026-11-29T04:24:12.024+00:00", "level": "info", "logger": "penguin_api.access", "message": "POST /v1/predict 200 19.6 ms",
 "request_id": "f0858b5a8afa4769897b01e482d42e08", "method": "POST", "path": "/v1/predict", "route": "/v1/predict",
 "status": 200, "duration_ms": 19.6, "model_version": "79f508fc618a"}
```

**In /docs** (http://localhost:8000/docs):

- The **unusually heavy penguin** example (6,800 g) is answered with a warning, the model version and the request ID. The last two also come back as headers:

  ![A prediction with a warning](screenshots/02_prediction_warning.png)

- The **invalid** example (a negative weight and the island "Mars") is rejected with a 422 error that names both fields, sent as `application/problem+json`:

  ![A 422 error in problem-details format](screenshots/03_validation_error.png)

**In Locust's web UI** (http://localhost:8089), 64 users on `/v1/predict`: about 880 requests per second with no failures, half the answers within about 70 ms and 95% within about 130 ms:

![Locust charts](screenshots/04_locust.png)

## Tests

```
docker compose --profile tools run --rm tests
```

Expected result: `47 passed`, in under 10 seconds. The tests train their own small model in a temporary folder, so they don't depend on the model in the image.

The tests were also run against five deliberately broken versions of the code, and each one made tests fail:
- no fixed column types;
- unknown fields allowed;
- no checksum check;
- the model run on the event loop;
- any request ID kept.

| File | What it checks |
|------|----------------|
| `test_training.py` | Data counts; the stratified split; training repeats exactly; the model card; the version doesn't change with Windows line endings |
| `test_artifacts.py` | A tampered model file, a missing one, and untrusted types are refused; the API doesn't start with a tampered model |
| `test_api.py` | Valid and impossible requests, a misspelled field, warnings, a missing sex, the error shape, request IDs, the batch limits and answers, health, readiness and /docs |
| `test_batching.py` | 342 requests at once each get their own answer and are batched; all four styles agree; a missing sex is encoded the same alone and in a batch; batch-size limits; one bad penguin doesn't fail its batch; /health answers while the model works, but not in the original style |
| `test_observability.py` | The metrics count requests, predictions and warnings; one JSON log line per request; bad settings are rejected; settings come from environment variables |

## Stop and clean up

| Goal | Command |
|------|---------|
| Stop the API (and Locust's UI) | `docker compose --profile tools down` |
| Also delete the lab's images | `docker image rm fastapi-lab-api fastapi-lab-tests fastapi-lab-loadtest` |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ports are not available` (port 8000 or 8089 is already in use) | Create a `.env` file containing `API_PORT=8001` (or `LOCUST_PORT=8090`), then run `docker compose up -d` again. PowerShell: `Set-Content -Path .env -Encoding ascii -Value "API_PORT=8001"` |
| `no such service: tests` (or `loadtest`, `locust`) | Those run only on demand: add `--profile tools`, as in the commands above |
| The page doesn't open at localhost on Windows | Use http://127.0.0.1:8000. The ports are bound to 127.0.0.1 so they aren't reachable from your network, and some WSL setups forward `localhost` (IPv6) elsewhere |
| `api` stops at start with `doesn't match its model card` | The model file was changed after it was trained. Rebuild the image: `docker compose up -d --build` |
| Your load study's numbers differ from these | Speed depends on the computer and its power mode. Compare the four styles with each other: their ranking is what the study shows |

## Project structure

```
API_Labs/FastAPI/
├── docker-compose.yaml        # the API, plus the tests, the load study and Locust's UI (profile "tools")
├── Dockerfile                 # test stage, and the api stage, which trains the model during the build
├── requirements.txt           # pinned packages for the API and training
├── requirements-dev.txt       # + pytest and httpx2 for the tests
├── pytest.ini
├── data/penguins.csv          # Palmer penguins (CC0)
├── examples/                  # example requests: a penguin, an unusual one, an invalid one, a batch
├── src/penguin_api/
│   ├── main.py                # the routes and the start-up (model, model thread, batchers)
│   ├── schemas.py             # the request and response contract, and the /docs examples
│   ├── model.py               # the model behind the API: predictions and warnings
│   ├── batching.py            # micro-batching
│   ├── artifacts.py           # saving and loading the model safely (skops, SHA-256)
│   ├── train.py               # training and the model card
│   ├── data.py                # loading and splitting the data
│   ├── errors.py              # one error shape (problem details)
│   ├── observability.py       # request IDs, JSON logs, Prometheus metrics
│   ├── settings.py            # settings from environment variables
│   └── benchmark.py           # time per model call for 1 to 256 penguins
├── loadtest/
│   ├── locustfile.py          # Locust's users: predictions and a /health probe
│   ├── study.py               # the load study
│   ├── plots.py               # the charts' style
│   ├── Dockerfile, requirements.txt
├── results/                   # the load study's tables and charts
├── tests/                     # 47 pytest tests
└── screenshots/

Created while running (ignored by git): models/ (when training outside Docker), .env
```

## My changes

Compared with the [original lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs), which trains a 3-level decision tree on Iris and serves it from one `async` endpoint:

**The API's contract**
- **Strict, documented inputs.**
  - Units are in the field names, and island and sex are fixed choices.
  - Unknown fields are rejected, so a misspelled field can't be silently ignored.
  - Two levels of checks: impossible values get a 422 error, and unusual ones get a warning.
  - The original accepted any number (a negative petal length got a prediction) and ignored unknown fields.
- **Useful answers:** the species name and the chance of each species, plus warnings, the model version and the request ID. The original returned a class number (0, 1 or 2).
- **One error shape** (RFC 9457 problem details) that names each wrong field and never shows internal details. The original returned the exception's text with a 500 error.
- **A batch endpoint** (up to 1,000 penguins in one model call), versioned routes (`/v1`), and ready-made examples in `/docs`.

**The model's lifecycle**
- **Loaded once at start-up.** The original reloaded the model file on every request, and loading this model takes about 150 ms.
- **Saved with skops instead of pickle**, with a reviewed list of trusted types, so loading it can't run code from the file.
- **A model card with the file's SHA-256.** The API refuses to start with a model that doesn't match it. The card also holds the training ranges the warnings use, the test scores and the library versions.
- **Liveness and readiness checks.** The container counts as healthy only once the model is loaded.
- **Trained during the image build**, so the image holds the code and the model it serves. The model version changes only when the data, the settings or scikit-learn change.

**Serving under load**
- **Micro-batching:** requests that arrive together share one model call, which costs about the same for 1 penguin as for 256.
- **All model calls run in one thread of their own**, never on the event loop.
- **A load study** with Locust, against the original's style and a plain `def` endpoint. Micro-batching answers 11× more requests per second than the original's style at 64 users, and `/health` keeps answering.
- **Two concurrency bugs found and fixed along the way:**
  - A missing sex was encoded differently when a penguin was alone (None) than when it was in a batch (NaN), so its answer could depend on the other requests in its batch.
  - scikit-learn's warning filters were shared between threads, so threads running the model at once flooded the log.

**Observability**
- **Request IDs:** the caller's own ID is kept if it's safe, otherwise a new one is made.
- **One JSON log line per request.**
- **Prometheus metrics:**
  - requests, latency, predictions per species, input warnings per field and batch sizes;
  - the model's version and how long it took to load.

**Engineering**
- **Docker:** a two-stage image, a non-root user and a 1-CPU limit.
- **Pinned, current versions:** FastAPI 0.165 instead of 0.111, Python 3.14.
- **47 tests;** the original had none.
- **Working commands.** The original README's run command (`uvicorn app:main`) doesn't start the app. Every command in this README was run.

**The data**
- **Palmer penguins instead of Iris.** The dataset was made as an alternative to Iris, and its text categories and missing values are what a real API has to check and handle.

## Dataset credit

Horst, A. M., Hill, A. P. and Gorman, K. B. (2020). [palmerpenguins: Palmer Archipelago (Antarctica) penguin data](https://allisonhorst.github.io/palmerpenguins/). R package version 0.1.0. [doi:10.5281/zenodo.3960218](https://doi.org/10.5281/zenodo.3960218). Released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The data were collected and made available by Dr. Kristen Gorman and the Palmer Station, Antarctica LTER, a member of the Long Term Ecological Research Network.
