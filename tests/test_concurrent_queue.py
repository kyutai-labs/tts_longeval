# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for concurrent queue push and job execution."""

import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest

from tts_longeval.loadable import Closable, Loadable
from tts_longeval.task import BatchedTask, MultiTasker, Tasker


@dataclass
class MockQueue:
    """A simple in-memory queue for testing."""

    items: deque = field(default_factory=deque)
    lock: threading.Lock = field(default_factory=threading.Lock)
    finished: bool = False  # When True, puller returns empty immediately if queue is empty

    def mark_finished(self):
        """Signal that no more items will be pushed."""
        with self.lock:
            self.finished = True

    @contextmanager
    def pusher(self):
        yield MockPusher(self)

    @contextmanager
    def puller(self):
        yield MockPuller(self)


@dataclass
class MockPusher:
    queue: MockQueue

    def push(self, item):
        with self.queue.lock:
            self.queue.items.append(item)


@dataclass
class MockPuller:
    queue: MockQueue
    name: str = "test_queue"

    def pull(self, num_items: int) -> list:
        with self.queue.lock:
            items = []
            for _ in range(num_items):
                if not self.queue.items:
                    break
                items.append(self.queue.items.popleft())
            return items


class MockLoaded(Closable):
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class MockLoadable(Loadable[MockLoaded]):
    def __init__(self):
        self.loaded_instance: MockLoaded | None = None

    def get(self) -> MockLoaded:
        self.loaded_instance = MockLoaded()
        return self.loaded_instance


class MockTask(BatchedTask[MockLoaded, int]):
    def __init__(self):
        self.processed_items: list[int] = []

    def __call__(self, loaded: MockLoaded, args: list[int]) -> None:
        self.processed_items.extend(args)


class TestTaskerRetryLogic:
    """Test that Tasker.run() properly waits for items when queue is initially empty."""

    def test_tasker_exits_after_max_retries_on_empty_queue(self):
        """Tasker should exit after max_empty_retries when queue stays empty."""
        queue = MockQueue()
        loadable = MockLoadable()
        task = MockTask()
        tasker = Tasker(max_batch_size=10, task=task, loadable=loadable, queue=queue)

        # Run with very short retry settings
        tasker.run(max_empty_retries=3, empty_retry_delay=0.01)

        # Should have exited without processing anything
        assert task.processed_items == []
        # Loadable should never have been called since no items were processed
        assert loadable.loaded_instance is None

    def test_tasker_waits_for_items_pushed_later(self):
        """Tasker should wait and process items that are pushed after it starts."""
        queue = MockQueue()
        loadable = MockLoadable()
        task = MockTask()
        tasker = Tasker(max_batch_size=10, task=task, loadable=loadable, queue=queue)

        items_to_push = [1, 2, 3, 4, 5]

        def delayed_push():
            time.sleep(0.05)  # Small delay to ensure tasker starts first
            with queue.pusher() as pusher:
                for item in items_to_push:
                    pusher.push(item)

        push_thread = threading.Thread(target=delayed_push)
        push_thread.start()

        # Run tasker with enough retries to wait for items
        tasker.run(max_empty_retries=20, empty_retry_delay=0.02)
        push_thread.join()

        # All items should have been processed
        assert sorted(task.processed_items) == sorted(items_to_push)
        # Loadable should have been loaded and closed
        assert loadable.loaded_instance is not None
        assert loadable.loaded_instance.closed

    def test_tasker_resets_retry_count_on_successful_pull(self):
        """Retry count should reset after successfully pulling items."""
        queue = MockQueue()
        loadable = MockLoadable()
        task = MockTask()
        tasker = Tasker(max_batch_size=2, task=task, loadable=loadable, queue=queue)

        # Push initial items
        with queue.pusher() as pusher:
            pusher.push(1)
            pusher.push(2)

        items_pushed_later = [3, 4]

        def delayed_push():
            time.sleep(0.05)  # Wait for first batch to be processed
            with queue.pusher() as pusher:
                for item in items_pushed_later:
                    pusher.push(item)

        push_thread = threading.Thread(target=delayed_push)
        push_thread.start()

        tasker.run(max_empty_retries=20, empty_retry_delay=0.02)
        push_thread.join()

        # All items should have been processed (both initial and delayed)
        assert sorted(task.processed_items) == [1, 2, 3, 4]


class TestConcurrentPushPattern:
    """Test the concurrent push pattern used in __main__.py gen stage."""

    def test_concurrent_push_and_consume(self):
        """Items should be consumed as they are pushed concurrently."""
        queue = MockQueue()
        loadable = MockLoadable()
        task = MockTask()
        tasker = Tasker(max_batch_size=2, task=task, loadable=loadable, queue=queue)

        items_to_push = list(range(10))
        push_started = threading.Event()
        consume_started = threading.Event()

        def push_items():
            push_started.set()
            consume_started.wait()  # Wait for consumer to start
            with queue.pusher() as pusher:
                for item in items_to_push:
                    pusher.push(item)
                    time.sleep(0.01)  # Simulate slow pushing

        def consume_items():
            consume_started.set()
            push_started.wait()  # Wait for pusher to start
            tasker.run(max_empty_retries=50, empty_retry_delay=0.02)

        push_thread = threading.Thread(target=push_items)
        consume_thread = threading.Thread(target=consume_items)

        push_thread.start()
        consume_thread.start()

        push_thread.join()
        consume_thread.join()

        assert sorted(task.processed_items) == items_to_push

    def test_multiple_queues_concurrent_push(self):
        """Multiple queues can be pushed to concurrently (simulating gen stage with multiple models)."""
        queues = {"model_a": MockQueue(), "model_b": MockQueue()}
        tasks = {"model_a": MockTask(), "model_b": MockTask()}
        loadables = {"model_a": MockLoadable(), "model_b": MockLoadable()}
        items_per_queue = {"model_a": [1, 2, 3], "model_b": [4, 5, 6]}

        taskers = [
            Tasker(max_batch_size=10, task=tasks[name], loadable=loadables[name], queue=queues[name])
            for name in queues
        ]

        def push_all():
            for name, items in items_per_queue.items():
                with queues[name].pusher() as pusher:
                    for item in items:
                        pusher.push(item)

        push_thread = threading.Thread(target=push_all, daemon=True)
        push_thread.start()

        # Simulate what MultiTasker does
        for tasker in taskers:
            tasker.run(max_empty_retries=20, empty_retry_delay=0.02)

        push_thread.join()

        assert sorted(tasks["model_a"].processed_items) == [1, 2, 3]
        assert sorted(tasks["model_b"].processed_items) == [4, 5, 6]


class TestMultiTasker:
    """Test MultiTasker behavior with the new retry logic."""

    def test_multi_tasker_bool(self):
        """MultiTasker should be falsy when empty."""
        empty_multi = MultiTasker([], should_init_logging=False)
        assert not empty_multi

        queue = MockQueue()
        loadable = MockLoadable()
        task = MockTask()
        tasker = Tasker(max_batch_size=10, task=task, loadable=loadable, queue=queue)
        non_empty_multi = MultiTasker([tasker], should_init_logging=False)
        assert non_empty_multi

    def test_multi_tasker_processes_sequentially(self):
        """Test that multiple taskers process items sequentially (with direct run calls)."""
        # Note: We test this by calling tasker.run() directly with short retry settings
        # since MultiTasker.run() uses default retry settings (120s) which is too slow for tests
        queue1 = MockQueue()
        queue2 = MockQueue()
        loadable1 = MockLoadable()
        loadable2 = MockLoadable()
        task1 = MockTask()
        task2 = MockTask()

        tasker1 = Tasker(max_batch_size=10, task=task1, loadable=loadable1, queue=queue1)
        tasker2 = Tasker(max_batch_size=10, task=task2, loadable=loadable2, queue=queue2)

        # Pre-populate queues
        with queue1.pusher() as pusher:
            for i in [1, 2, 3]:
                pusher.push(i)
        with queue2.pusher() as pusher:
            for i in [4, 5, 6]:
                pusher.push(i)

        # Simulate what MultiTasker does but with short retry settings
        for tasker in [tasker1, tasker2]:
            tasker.run(max_empty_retries=3, empty_retry_delay=0.01)

        # Both tasks should have processed their items
        assert sorted(task1.processed_items) == [1, 2, 3]
        assert sorted(task2.processed_items) == [4, 5, 6]
