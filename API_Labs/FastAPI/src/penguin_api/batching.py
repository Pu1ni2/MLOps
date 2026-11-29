"""
Micro-batching: answering many single-penguin requests with one call to the model.

A call to the model takes about the same time for 1 penguin as for 256: most of it goes into running the pipeline
and walking 300 trees, not into each penguin. So while the model is busy, new requests wait in a queue, and the next
call answers all of them together. When requests are few, nobody waits for anybody: a request that arrives while the
model is idle is answered straight away (unless MAX_WAIT_MS asks the batcher to wait a little for company).

The model runs in the API's model thread, so the event loop stays free to accept requests and to answer /health.
"""
import asyncio
import contextlib
import logging

logger = logging.getLogger("penguin_api")


class BatcherStopped(RuntimeError):
    """The batcher isn't running (the API is starting or shutting down)."""


class MicroBatcher:
    def __init__(self, predict, executor, max_batch_size, max_wait_ms, on_batch=None):
        """
        predict:        list of penguins -> list of results, in the same order (PenguinModel.predict)
        executor:       the thread the model runs in (main.py gives every model call the same single thread)
        max_batch_size: most penguins in one call to the model
        max_wait_ms:    how long a call may wait for more requests once it has one (0: never wait)
        on_batch:       called with the size of each batch (for the metrics)
        """
        self.predict = predict
        self.executor = executor
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_ms / 1000
        self.on_batch = on_batch
        self.queue = asyncio.Queue()
        self.task = None

    @property
    def running(self):
        return self.task is not None and not self.task.done()

    async def start(self):
        self.task = asyncio.create_task(self._run(), name="micro-batcher")
        self.task.add_done_callback(self._report_crash)

    async def stop(self):
        """Stops the batcher. Requests still queued (uvicorn lets the in-flight ones finish first) get an error."""
        if self.task is not None:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        while not self.queue.empty():
            _, future = self.queue.get_nowait()
            if not future.done():
                future.set_exception(BatcherStopped("The API is shutting down"))

    async def submit(self, penguin):
        """Queues one penguin and waits for its result."""
        if not self.running:
            raise BatcherStopped("The batcher isn't running")
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((penguin, future))
        return await future

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_batch_size:
                if not self.queue.empty():
                    batch.append(self.queue.get_nowait())
                    continue
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except TimeoutError:
                    break
            await self._answer(batch)

    async def _answer(self, batch):
        batch = [(penguin, future) for penguin, future in batch if not future.done()]  # skip callers that gave up
        if not batch:
            return
        penguins = [penguin for penguin, _ in batch]
        try:
            results = await self._in_model_thread(penguins)
        except Exception:
            # One bad penguin shouldn't fail the others in its batch: answer each one on its own
            logger.warning("A batch of %d failed; answering its penguins one by one", len(batch), exc_info=True)
            results = [await self._answer_alone(penguin) for penguin in penguins]
        for (_, future), result in zip(batch, results):
            if future.done():
                continue
            if isinstance(result, Exception):
                future.set_exception(result)
            else:
                future.set_result(result)
        if self.on_batch is not None:
            self.on_batch(len(batch))

    async def _answer_alone(self, penguin):
        try:
            [result] = await self._in_model_thread([penguin])
            return result
        except Exception as error:
            return error

    def _in_model_thread(self, penguins):
        return asyncio.get_running_loop().run_in_executor(self.executor, self.predict, penguins)

    def _report_crash(self, task):
        if not task.cancelled() and task.exception() is not None:
            logger.error("The micro-batcher stopped unexpectedly", exc_info=task.exception())
