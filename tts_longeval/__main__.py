# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import json
import logging
import os
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from tts_longeval.asr import ASRTask
from tts_longeval.config import Config
from tts_longeval.data import DatasetConfig
from tts_longeval.metrics import print_results_for_dataset
from tts_longeval.speakersim import SpeakerSimilarityTask
from tts_longeval.task import MultiTasker, Tasker
from tts_longeval.tts import LoadableTTS, TTSTask
from tts_longeval.utils import init_logging
from tts_longeval.zmqueue import ZMQueue

logger = logging.getLogger(__name__)


def _scan_done_files(base_dir: Path) -> set[str]:
    """Walk base_dir and return the set of full paths for .done files."""
    done: set[str] = set()
    if not base_dir.is_dir():
        return done
    for dirpath, _dirnames, filenames in os.walk(base_dir):
        for fn in filenames:
            if fn.endswith(".done"):
                done.add(os.path.join(dirpath, fn))
    return done


def _scan_existing_files(base_dir: Path) -> set[str]:
    """Walk base_dir and return the set of all full paths."""
    existing: set[str] = set()
    if not base_dir.is_dir():
        return existing
    for dirpath, _dirnames, filenames in os.walk(base_dir):
        for fn in filenames:
            existing.add(os.path.join(dirpath, fn))
    return existing


def _load_dataset(
    dataset: str,
    dataset_config: DatasetConfig,
    model_info: dict[str, tuple[list[str], list[str]]],
    tags: list[str],
    output_folder: Path,
    output_format: str,
):
    """Load one dataset and build its pairs (runs in a subprocess)."""
    samples = dataset_config.get(dataset)
    samples.sort(key=lambda x: sum(len(turn.split(" ")) for turn in x.turns))
    logger.info(f"Found {len(samples)} samples for dataset {dataset}")
    local_pairs: dict[str, list] = defaultdict(list)
    for tts_name, (supported_languages, need_tags) in model_info.items():
        this_output_folder = output_folder / tts_name
        for sample in samples:
            if sample.language not in supported_languages:
                continue
            missing_tag = False
            for needed_tag in need_tags + tags:
                if needed_tag not in sample.tags:
                    missing_tag = True
                    break
            if missing_tag:
                continue
            output_file = this_output_folder / (sample.id + f".{output_format}")
            local_pairs[tts_name].append((sample, output_file))
    return dataset, dict(local_pairs)


def any_is_prefix(name: str, prefixes: list[str]) -> bool:
    for prefix in prefixes:
        if name.startswith(prefix):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="TTS Long Eval.")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default="tts_longeval.toml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "-D",
        "--debug",
        action="store_true",
        help="Debug mode, errors will be fatal, logs will be tailed.",
    )
    parser.add_argument(
        "-g",
        "--gpus",
        type=int,
        help="Override the number of gpus.",
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        help="Override the number of threads.",
    )
    parser.add_argument(
        "-T",
        "--tags",
        action="append",
        default=[],
        help="Required tags.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        dest="datasets",
        type=str,
        action="append",
        help="Select a subset of datasets.",
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="models",
        type=str,
        action="append",
        help="Select a subset of models.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="More verbose logging.",
    )

    STAGES = ["gen", "asr", "spk", "met"]
    parser.add_argument(
        "-s",
        "--stages",
        dest="stages",
        type=str,
        action="append",
        choices=STAGES,
        help="Select which steps to run. Repeat the flag to select multiples.",
    )
    parser.add_argument(
        "--wave-size",
        type=int,
        help="Override wave size (max items per model per wave). 0 = no chunking.",
    )
    parser.add_argument(
        "--save-metrics",
        type=Path,
        help="Path to a JSON file where to save the metrics.",
    )

    args = parser.parse_args()
    init_logging(args.verbose)
    if args.verbose:
        os.environ["_TTS_LONGEVAL_VERBOSE"] = "1"
    raw = tomllib.load(args.config.open("rb"))
    config = Config.model_validate(raw)
    if args.gpus is not None:
        config.runner.submitit.max_gpus = args.gpus
    if args.threads is not None:
        config.runner.threads = args.threads
    if args.debug is not None:
        config.main.debug = args.debug
    if args.wave_size is not None:
        config.runner.wave_size = args.wave_size
    if not args.stages:
        args.stages = STAGES

    queue_root = config.main.output_folder / "queues"
    queue_root.mkdir(exist_ok=True, parents=True)
    output_folder = config.main.output_folder / "outputs"
    output_folder.mkdir(exist_ok=True, parents=True)

    tts_models: dict[str, LoadableTTS] = {}
    to_load = list(config.tts.items())
    to_load += list(config.tts11.items())
    to_load += list(config.ttscartesia.items())
    to_load += list(config.ttsgradium.items())
    for name, tts_config in to_load:
        tts_model = tts_config.get(name)
        if tts_model is None:
            continue
        if args.models and not any_is_prefix(name, args.models):
            logger.debug(f"Skipping model {name}")
            continue

        tts_models[name] = tts_model

    # Create model output directories upfront (one per model, negligible).
    for tts_name in tts_models:
        (output_folder / tts_name).mkdir(exist_ok=True, parents=True)

    # Extract only what _load_dataset needs (must be picklable for ProcessPoolExecutor).
    model_info = {
        name: (model.supported_languages, model.need_tags) for name, model in tts_models.items()
    }
    loader = partial(
        _load_dataset,
        dataset_config=config.dataset,
        model_info=model_info,
        tags=args.tags,
        output_folder=output_folder,
        output_format=config.main.output_format,
    )

    datasets_to_load = list(dict.fromkeys(
        d for d in config.dataset.datasets if not args.datasets or any_is_prefix(d, args.datasets)
    ))
    for d in config.dataset.datasets:
        if args.datasets and not any_is_prefix(d, args.datasets):
            logger.debug(f"Skipping dataset {d}")

    all_pairs = []
    pairs_per_dataset_per_method = defaultdict(lambda: defaultdict(list))
    pairs_per_method = defaultdict(list)

    num_workers = min(32, len(datasets_to_load)) if datasets_to_load else 1
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        for dataset, local_pairs in pool.map(loader, datasets_to_load):
            for tts_name, pairs in local_pairs.items():
                all_pairs.extend(pairs)
                pairs_per_dataset_per_method[dataset][tts_name].extend(pairs)
                pairs_per_method[tts_name].extend(pairs)

    with ZMQueue(pull_address=config.main.queue_addr) as zmqueue:
        if "gen" in args.stages:
            wave_size = config.runner.wave_size
            # Filter pairs per model (skip already done).
            kept_pairs_per_model: dict[str, list] = {}
            for name, tts_model in tts_models.items():
                model_dir = output_folder / name
                done_set = _scan_done_files(model_dir)
                if not done_set:
                    kept = pairs_per_method[name]
                else:
                    kept = [
                        (s, f)
                        for s, f in pairs_per_method[name]
                        if os.path.splitext(str(f))[0] + ".done" not in done_set
                    ]
                if kept:
                    kept_pairs_per_model[name] = kept
                    logger.info(f"Will generate {len(kept)} audio files for {name}.")

            offset = 0
            while kept_pairs_per_model:
                gpu_taskers = []
                cpu_taskers = []
                any_items = False
                for name, kept_pairs in kept_pairs_per_model.items():
                    if wave_size > 0:
                        wave = kept_pairs[offset : offset + wave_size]
                    else:
                        wave = kept_pairs[offset:]
                    if not wave:
                        continue
                    any_items = True
                    tts_model = tts_models[name]
                    queue = zmqueue.new_queue(name)
                    for pair in wave:
                        zmqueue.push_local(name, pair)
                    tasker = Tasker(tts_model.max_batch_size, TTSTask(debug=config.main.debug), tts_model, queue)
                    if tts_model.is_api:
                        cpu_taskers.append(tasker)
                    else:
                        gpu_taskers.append(tasker)
                if not any_items:
                    break
                logger.info(f"Gen wave at offset {offset}, wave_size={wave_size}.")
                runner = config.runner.get(config.main.output_folder / "submitit", config.main.debug)
                runner.run(MultiTasker(gpu_taskers), MultiTasker(cpu_taskers, should_init_logging=False))
                if wave_size <= 0:
                    break
                offset += wave_size
        if "asr" in args.stages or "spk" in args.stages:
            existing_files = _scan_existing_files(output_folder)
        if "asr" in args.stages:
            wave_size = config.runner.wave_size
            all_pairs_for_asr = [
                pair
                for pair in all_pairs
                if os.path.splitext(str(pair[1]))[0] + ".asr.json" not in existing_files
                and str(pair[1]) in existing_files
            ]
            if all_pairs_for_asr:
                logger.info(f"All samples are generated, will now transcribe {len(all_pairs_for_asr)} files.")
                asr_model = config.asr.get()
                effective_wave = wave_size if wave_size > 0 else len(all_pairs_for_asr)
                for wave_start in range(0, len(all_pairs_for_asr), effective_wave):
                    wave = all_pairs_for_asr[wave_start : wave_start + effective_wave]
                    logger.info(f"ASR wave at offset {wave_start}, {len(wave)} items.")
                    queue = zmqueue.new_queue("__asr")
                    tasker = Tasker(1, ASRTask(debug=config.main.debug), asr_model, queue)
                    for pair in wave:
                        zmqueue.push_local("__asr", pair)
                    runner = config.runner.get(config.main.output_folder / "submitit", config.main.debug)
                    runner.run(MultiTasker([tasker]), MultiTasker([]))
                logger.info("All transcripts are in.")
        if "spk" in args.stages:
            all_pairs_for_spk = [
                pair
                for pair in all_pairs
                if os.path.splitext(str(pair[1]))[0] + ".speaker.json" not in existing_files
                and str(pair[1]) in existing_files
            ]
            if all_pairs_for_spk:
                logger.info(f"Will compute speaker similarity over {len(all_pairs_for_spk)} files.")
                queue = zmqueue.new_queue("__spk")
                tasker = Tasker(1, SpeakerSimilarityTask(debug=config.main.debug), config.speakersim, queue)
                for pair in all_pairs_for_spk:
                    zmqueue.push_local("__spk", pair)
                runner = config.runner.get(config.main.output_folder / "submitit", config.main.debug)
                runner.run(MultiTasker([tasker]), MultiTasker([]))
                logger.info("All speaker sims are in.")

    if "met" in args.stages:
        with config.metrics.get_pool() as pool:
            all_metrics = {}
            for dataset, pairs_per_method in pairs_per_dataset_per_method.items():
                print("=" * 64)
                print(f"Results for dataset: {dataset}")
                lines = print_results_for_dataset(pool, config.metrics, pairs_per_method)
                all_metrics[dataset] = lines
                print("\n" + "-" * 64 + "\n")
            if args.save_metrics is not None:
                args.save_metrics.write_text(json.dumps(all_metrics))


if __name__ == "__main__":
    main()
