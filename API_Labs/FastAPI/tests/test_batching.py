"""
Micro-batching and concurrency: every request gets its own answer, a penguin's answer doesn't depend on its batch,
failures stay contained, and the event loop stays free while the model works (unlike the original lab's style).
"""
import asyncio
import random
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest

from penguin_api.artifacts import load
from penguin_api.batching import BatcherStopped, MicroBatcher
from penguin_api.main import create_app
from penguin_api.model import PenguinModel

from conftest import GENTOO, metric


def asgi_client(app):
    """An HTTP client that calls the app directly, in the test's own event loop (no network)."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test")


def test_concurrent_requests_get_their_own_answers(settings, model_dir, penguins):
    """342 requests at once: each answer matches the model's answer for that penguin, and they were batched."""
    expected = PenguinModel(*load(model_dir)).predict(penguins)
    app = create_app(settings)

    async def scenario():
        async with app.router.lifespan_context(app), asgi_client(app) as client:
            responses = await asyncio.gather(*(client.post("/v1/predict", json=penguin) for penguin in penguins))
            return responses, (await client.get("/metrics")).text

    responses, metrics = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200] * len(penguins)
    assert [r.json()["probabilities"] for r in responses] == [e["probabilities"] for e in expected]
    assert metric(metrics, 'penguin_batch_size_sum{batcher="main"}') == len(penguins)
    assert metric(metrics, 'penguin_batch_size_count{batcher="main"}') <= len(penguins) / 10  # batched


def test_all_routes_give_the_same_answer(client, penguins):
    routes = ["/v1/predict", "/study/batched-no-wait", "/study/threadpool", "/study/original-style"]
    for penguin in random.Random(0).sample(penguins, 20):
        answers = [client.post(route, json=penguin).json() for route in routes]
        assert all(answer["probabilities"] == answers[0]["probabilities"] for answer in answers)


def test_answer_does_not_depend_on_the_batch(model_dir):
    """
    A missing sex must reach the model as the "unknown" category whether the penguin is alone or in a batch with
    others. Without the fixed column types, alone it arrived as None (no category at all), in a batch as NaN.
    """
    model = PenguinModel(*load(model_dir))
    without_sex = {key: value for key, value in GENTOO.items() if key != "sex"} | {"sex": None}
    encoder = model.model.named_steps["features"]
    names = list(encoder.get_feature_names_out())
    for batch in ([without_sex], [without_sex, GENTOO]):
        encoded = dict(zip(names, encoder.transform(model.table(batch))[0]))
        assert (encoded["categories__sex_unknown"], encoded["categories__sex_female"]) == (1, 0)
    assert model.predict([without_sex])[0] == model.predict([without_sex, GENTOO])[0]


def run_batcher(predict, penguins, max_batch_size=64, max_wait_ms=0):
    """Submits the penguins at once to a fresh batcher; returns each one's result (or error) and the batch sizes."""
    sizes = []

    async def scenario():
        batcher = MicroBatcher(predict, ThreadPoolExecutor(1), max_batch_size, max_wait_ms, on_batch=sizes.append)
        await batcher.start()
        results = await asyncio.gather(*(batcher.submit(penguin) for penguin in penguins), return_exceptions=True)
        await batcher.stop()
        return results

    return asyncio.run(scenario()), sizes


def test_batches_respect_the_maximum_size():
    def slow_double(rows):
        time.sleep(0.01)
        return [row * 2 for row in rows]

    results, sizes = run_batcher(slow_double, list(range(10)), max_batch_size=4)
    assert results == [n * 2 for n in range(10)]
    assert max(sizes) <= 4 and sum(sizes) == 10


def test_one_bad_penguin_does_not_fail_its_batch():
    def picky(rows):
        if "bad" in rows:
            raise ValueError("can't predict this one")
        return [f"ok {row}" for row in rows]

    results, sizes = run_batcher(picky, ["a", "bad", "b"])
    assert results[0] == "ok a" and results[2] == "ok b"
    assert isinstance(results[1], ValueError)


def test_stopped_batcher_refuses_new_work():
    async def scenario():
        batcher = MicroBatcher(lambda rows: rows, ThreadPoolExecutor(1), 8, 0)
        await batcher.start()
        await batcher.stop()
        with pytest.raises(BatcherStopped):
            await batcher.submit("late")

    asyncio.run(scenario())


def health_wait_while_predicting(settings, route):
    """
    Starts a prediction on `route` whose model call takes 0.5 s, asks /health 0.05 s later, and returns how long after
    the start /health was answered.
    """
    app = create_app(settings)

    async def scenario():
        async with app.router.lifespan_context(app), asgi_client(app) as client:
            original = app.state.model.predict

            def slow_predict(rows):
                time.sleep(0.5)
                return original(rows)

            app.state.model.predict = slow_predict  # used by /study/original-style
            app.state.batcher.predict = slow_predict  # used by /v1/predict
            start = time.perf_counter()

            async def health():
                await asyncio.sleep(0.05)
                await client.get("/health")
                return time.perf_counter() - start

            _, answered_after = await asyncio.gather(client.post(route, json=GENTOO), health())
            return answered_after

    return asyncio.run(scenario())


def test_health_answers_while_the_model_works(settings):
    assert health_wait_while_predicting(settings, "/v1/predict") < 0.25


def test_original_style_blocks_health_until_the_model_is_done(settings):
    assert health_wait_while_predicting(settings, "/study/original-style") > 0.4
