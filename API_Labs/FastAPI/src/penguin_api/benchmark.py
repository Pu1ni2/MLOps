"""
How long one call to the model takes for different numbers of penguins: the reason micro-batching pays off.

    docker compose run --rm api python -m penguin_api.benchmark

It runs in the API's container, with the same 1-CPU limit as the API.
"""
import statistics
import time

from penguin_api.data import FEATURES, load_penguins
from penguin_api.model import PenguinModel
from penguin_api.settings import Settings

SIZES = [1, 4, 16, 64, 256]


def time_per_call(model, penguins, repeats):
    """The median time of `repeats` calls to the model with these penguins, in seconds."""
    for _ in range(5):  # warm-up: the first calls are slower while the processor speeds up
        model.predict(penguins)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(penguins)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main():
    model = PenguinModel.load(Settings().model_dir)
    penguins = load_penguins()[FEATURES].to_dict("records") * 2  # 684 rows, enough for the largest call
    print(f"{'penguins per call':>17s} | {'time per call':>13s} | {'time per penguin':>16s} | {'most penguins per second':>24s}")
    for size in SIZES:
        seconds = time_per_call(model, penguins[:size], repeats=30 if size <= 64 else 10)
        print(f"{size:>17,} | {seconds * 1000:>10.1f} ms | {seconds * 1000 / size:>13.2f} ms | {size / seconds:>24,.0f}")


if __name__ == "__main__":
    main()
