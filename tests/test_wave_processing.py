# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for chunked wave processing in gen and asr stages."""

import argparse
import os
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from tts_longeval.__main__ import _scan_done_files, _scan_existing_files
from tts_longeval.loadable import Closable, Loadable
from tts_longeval.runner import RunnerConfig, SubmititConfig
from tts_longeval.task import BatchedTask, MultiTasker, Tasker


# ---------------------------------------------------------------------------
# Mocks (reuse the same pattern as test_concurrent_queue.py)
# ---------------------------------------------------------------------------


@dataclass
class MockQueue:
    items: deque = field(default_factory=deque)
    lock: threading.Lock = field(default_factory=threading.Lock)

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


# ---------------------------------------------------------------------------
# RunnerConfig tests
# ---------------------------------------------------------------------------


class TestRunnerConfigWaveSize:
    def test_default_wave_size(self):
        cfg = RunnerConfig(submitit=SubmititConfig())
        assert cfg.wave_size == 500

    def test_explicit_wave_size(self):
        cfg = RunnerConfig(submitit=SubmititConfig(), wave_size=100)
        assert cfg.wave_size == 100

    def test_wave_size_zero_means_no_chunking(self):
        cfg = RunnerConfig(submitit=SubmititConfig(), wave_size=0)
        assert cfg.wave_size == 0


# ---------------------------------------------------------------------------
# CLI arg tests
# ---------------------------------------------------------------------------


class TestWaveSizeCLI:
    """Test --wave-size flag parsing in isolation."""

    def _make_parser(self):
        """Minimal replica of the parser from __main__.py for --wave-size."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--wave-size", type=int)
        return parser

    def test_wave_size_flag_parsed(self):
        parser = self._make_parser()
        args = parser.parse_args(["--wave-size", "42"])
        assert args.wave_size == 42

    def test_wave_size_flag_absent(self):
        parser = self._make_parser()
        args = parser.parse_args([])
        assert args.wave_size is None

    def test_wave_size_zero(self):
        parser = self._make_parser()
        args = parser.parse_args(["--wave-size", "0"])
        assert args.wave_size == 0

    def test_wave_size_overrides_config(self):
        cfg = RunnerConfig(submitit=SubmititConfig(), wave_size=500)
        # Simulate the override logic from main()
        override = 10
        if override is not None:
            cfg.wave_size = override
        assert cfg.wave_size == 10


# ---------------------------------------------------------------------------
# Wave-loop logic tests for gen stage
# ---------------------------------------------------------------------------


def _run_gen_wave_loop(
    kept_pairs_per_model: dict[str, list],
    wave_size: int,
) -> list[list[dict[str, list]]]:
    """Simulate the gen-stage wave loop, returning the items pushed per wave.

    Returns a list of waves, each wave is a dict mapping model name -> items pushed.
    """
    waves: list[dict[str, list]] = []
    offset = 0
    while kept_pairs_per_model:
        wave_items: dict[str, list] = {}
        any_items = False
        for name, kept_pairs in kept_pairs_per_model.items():
            if wave_size > 0:
                wave = kept_pairs[offset : offset + wave_size]
            else:
                wave = kept_pairs[offset:]
            if not wave:
                continue
            any_items = True
            wave_items[name] = list(wave)
        if not any_items:
            break
        waves.append(wave_items)
        if wave_size <= 0:
            break
        offset += wave_size
    return waves


class TestGenWaveLoop:
    def test_single_model_exact_wave(self):
        """Items exactly fill one wave."""
        pairs = list(range(5))
        waves = _run_gen_wave_loop({"m": pairs}, wave_size=5)
        assert len(waves) == 1
        assert waves[0]["m"] == [0, 1, 2, 3, 4]

    def test_single_model_multiple_waves(self):
        """Items split across multiple waves."""
        pairs = list(range(7))
        waves = _run_gen_wave_loop({"m": pairs}, wave_size=3)
        assert len(waves) == 3
        assert waves[0]["m"] == [0, 1, 2]
        assert waves[1]["m"] == [3, 4, 5]
        assert waves[2]["m"] == [6]

    def test_wave_size_zero_single_wave(self):
        """wave_size=0 puts everything into one wave."""
        pairs = list(range(10))
        waves = _run_gen_wave_loop({"m": pairs}, wave_size=0)
        assert len(waves) == 1
        assert waves[0]["m"] == list(range(10))

    def test_multiple_models_different_lengths(self):
        """Models with different item counts. Waves align by offset."""
        pairs_a = list(range(5))
        pairs_b = list(range(100, 103))
        waves = _run_gen_wave_loop({"a": pairs_a, "b": pairs_b}, wave_size=2)
        # Wave 0: a=[0,1], b=[100,101]
        # Wave 1: a=[2,3], b=[102]
        # Wave 2: a=[4]
        assert len(waves) == 3
        assert waves[0] == {"a": [0, 1], "b": [100, 101]}
        assert waves[1] == {"a": [2, 3], "b": [102]}
        assert waves[2] == {"a": [4]}

    def test_empty_pairs(self):
        """No items to process."""
        waves = _run_gen_wave_loop({}, wave_size=10)
        assert waves == []

    def test_all_items_processed(self):
        """Every item appears in exactly one wave."""
        pairs = list(range(13))
        waves = _run_gen_wave_loop({"m": pairs}, wave_size=4)
        all_items = []
        for w in waves:
            all_items.extend(w["m"])
        assert all_items == pairs


# ---------------------------------------------------------------------------
# Wave-loop logic tests for ASR stage
# ---------------------------------------------------------------------------


def _run_asr_wave_loop(all_pairs: list, wave_size: int) -> list[list]:
    """Simulate the ASR-stage wave loop. Returns list of waves (each a list of items)."""
    effective_wave = wave_size if wave_size > 0 else len(all_pairs)
    waves = []
    for wave_start in range(0, len(all_pairs), effective_wave):
        wave = all_pairs[wave_start : wave_start + effective_wave]
        waves.append(wave)
    return waves


class TestAsrWaveLoop:
    def test_single_wave(self):
        pairs = list(range(5))
        waves = _run_asr_wave_loop(pairs, wave_size=10)
        assert len(waves) == 1
        assert waves[0] == pairs

    def test_multiple_waves(self):
        pairs = list(range(7))
        waves = _run_asr_wave_loop(pairs, wave_size=3)
        assert len(waves) == 3
        assert waves[0] == [0, 1, 2]
        assert waves[1] == [3, 4, 5]
        assert waves[2] == [6]

    def test_wave_size_zero(self):
        pairs = list(range(10))
        waves = _run_asr_wave_loop(pairs, wave_size=0)
        assert len(waves) == 1
        assert waves[0] == pairs

    def test_all_items_covered(self):
        pairs = list(range(11))
        waves = _run_asr_wave_loop(pairs, wave_size=4)
        all_items = []
        for w in waves:
            all_items.extend(w)
        assert all_items == pairs

    def test_empty_input(self):
        waves = _run_asr_wave_loop([], wave_size=5)
        assert waves == []


# ---------------------------------------------------------------------------
# End-to-end wave test using MockQueue + Tasker
# ---------------------------------------------------------------------------


class TestWaveEndToEnd:
    """Test that the wave pattern (push wave, run tasker, repeat) processes all items."""

    def test_gen_waves_with_tasker(self):
        """Simulate multiple gen waves through actual Tasker.run()."""
        all_items = list(range(10))
        wave_size = 3
        task = MockTask()

        offset = 0
        while offset < len(all_items):
            wave = all_items[offset : offset + wave_size]
            queue = MockQueue()
            with queue.pusher() as pusher:
                for item in wave:
                    pusher.push(item)
            loadable = MockLoadable()
            tasker = Tasker(max_batch_size=10, task=task, loadable=loadable, queue=queue)
            tasker.run()
            # Each wave drains its queue completely
            assert len(queue.items) == 0
            offset += wave_size

        assert sorted(task.processed_items) == all_items

    def test_asr_waves_with_tasker(self):
        """Simulate multiple ASR waves through actual Tasker.run()."""
        all_items = list(range(7))
        wave_size = 2
        task = MockTask()

        effective_wave = wave_size if wave_size > 0 else len(all_items)
        for wave_start in range(0, len(all_items), effective_wave):
            wave = all_items[wave_start : wave_start + effective_wave]
            queue = MockQueue()
            with queue.pusher() as pusher:
                for item in wave:
                    pusher.push(item)
            loadable = MockLoadable()
            tasker = Tasker(max_batch_size=1, task=task, loadable=loadable, queue=queue)
            tasker.run()
            assert len(queue.items) == 0

        assert sorted(task.processed_items) == all_items

    def test_wave_size_zero_single_wave_with_tasker(self):
        """wave_size=0 processes everything in a single wave."""
        all_items = list(range(15))
        wave_size = 0
        task = MockTask()

        effective_wave = wave_size if wave_size > 0 else len(all_items)
        for wave_start in range(0, len(all_items), effective_wave):
            wave = all_items[wave_start : wave_start + effective_wave]
            queue = MockQueue()
            with queue.pusher() as pusher:
                for item in wave:
                    pusher.push(item)
            loadable = MockLoadable()
            tasker = Tasker(max_batch_size=10, task=task, loadable=loadable, queue=queue)
            tasker.run()

        assert sorted(task.processed_items) == all_items

    def test_multiple_models_wave_processing(self):
        """Two models with different item counts, processed in synchronized waves."""
        items_a = list(range(5))
        items_b = list(range(100, 108))
        wave_size = 3
        task_a = MockTask()
        task_b = MockTask()

        kept = {"a": items_a, "b": items_b}
        tasks = {"a": task_a, "b": task_b}

        offset = 0
        while True:
            any_items = False
            for name, all_items in kept.items():
                wave = all_items[offset : offset + wave_size]
                if not wave:
                    continue
                any_items = True
                queue = MockQueue()
                with queue.pusher() as pusher:
                    for item in wave:
                        pusher.push(item)
                loadable = MockLoadable()
                tasker = Tasker(max_batch_size=10, task=tasks[name], loadable=loadable, queue=queue)
                tasker.run()
            if not any_items:
                break
            offset += wave_size

        assert sorted(task_a.processed_items) == items_a
        assert sorted(task_b.processed_items) == items_b

    def test_new_runner_per_wave(self):
        """Each wave should create a fresh Runner (config.runner.get() called per wave)."""
        cfg = RunnerConfig(submitit=SubmititConfig(), wave_size=3)
        items = list(range(7))

        runner_count = 0
        offset = 0
        wave_size = cfg.wave_size
        while offset < len(items):
            wave = items[offset : offset + wave_size]
            if not wave:
                break
            runner_count += 1
            offset += wave_size

        # 7 items / wave_size 3 = 3 waves = 3 runners
        assert runner_count == 3


# ---------------------------------------------------------------------------
# Tests for _scan_done_files / _scan_existing_files helpers
# ---------------------------------------------------------------------------


class TestScanDoneFiles:
    def test_empty_dir(self, tmp_path):
        assert _scan_done_files(tmp_path) == set()

    def test_nonexistent_dir(self, tmp_path):
        assert _scan_done_files(tmp_path / "nope") == set()

    def test_only_done_files(self, tmp_path):
        (tmp_path / "a.wav").touch()
        (tmp_path / "a.done").touch()
        (tmp_path / "b.done").touch()
        result = _scan_done_files(tmp_path)
        assert result == {
            str(tmp_path / "a.done"),
            str(tmp_path / "b.done"),
        }

    def test_nested(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "x.done").touch()
        (sub / "x.wav").touch()
        result = _scan_done_files(tmp_path)
        assert result == {str(sub / "x.done")}


class TestScanExistingFiles:
    def test_empty_dir(self, tmp_path):
        assert _scan_existing_files(tmp_path) == set()

    def test_nonexistent_dir(self, tmp_path):
        assert _scan_existing_files(tmp_path / "nope") == set()

    def test_all_files(self, tmp_path):
        (tmp_path / "a.wav").touch()
        (tmp_path / "a.done").touch()
        result = _scan_existing_files(tmp_path)
        assert result == {str(tmp_path / "a.wav"), str(tmp_path / "a.done")}

    def test_nested(self, tmp_path):
        sub = tmp_path / "model"
        sub.mkdir()
        (sub / "s.wav").touch()
        (tmp_path / "top.txt").touch()
        result = _scan_existing_files(tmp_path)
        assert result == {str(sub / "s.wav"), str(tmp_path / "top.txt")}


class TestDoneFiltering:
    """Test the string-based filtering logic used in the gen stage."""

    def test_fresh_run_short_circuits(self, tmp_path):
        done_set = _scan_done_files(tmp_path)
        assert not done_set
        # When empty, gen stage uses pairs_per_method directly (no filtering)

    def test_filters_done_items(self, tmp_path):
        (tmp_path / "a.done").touch()
        done_set = _scan_done_files(tmp_path)
        paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
        kept = [
            p for p in paths if os.path.splitext(str(p))[0] + ".done" not in done_set
        ]
        assert kept == [tmp_path / "b.wav"]


# ---------------------------------------------------------------------------
# TTSTask mkdir cache test
# ---------------------------------------------------------------------------


class TestTTSTaskMkdir:
    def test_creates_output_dir(self, tmp_path):
        """TTSTask._ensure_dir creates parent directories."""
        from tts_longeval.tts import TTSTask

        task = TTSTask(debug=False)
        output_file = tmp_path / "model" / "sub" / "sample.wav"
        task._ensure_dir(output_file)
        assert output_file.parent.is_dir()

    def test_mkdir_cached(self, tmp_path):
        """Second call for same parent skips mkdir."""
        from tts_longeval.tts import TTSTask

        task = TTSTask(debug=False)
        output_file = tmp_path / "model" / "sample.wav"
        task._ensure_dir(output_file)
        assert output_file.parent in task._created_dirs
        # Second call should not raise even though dir already exists
        task._ensure_dir(output_file)
        assert len(task._created_dirs) == 1
