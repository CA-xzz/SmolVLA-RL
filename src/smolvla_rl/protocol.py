"""Deterministic manifests and file identities for the public reproduction workflow."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .config import load_config


PROTOCOL_FIELDS = ("image_size", "max_episode_steps", "settle_steps", "action_steps",
                   "denoise_steps", "fresh_reset")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_protocol(path):
    path = Path(path).resolve()
    settings = yaml.safe_load(path.read_text())
    config = load_config(path.parent / settings["ppo_config"])
    tasks, gpus = settings["tasks"], settings["gpus"]
    if not tasks or len(set(tasks)) != len(tasks) or any(type(t) is not int or not 0 <= t < 10 for t in tasks):
        raise ValueError("tasks must contain unique LIBERO-10 task IDs")
    if len(gpus) != config.world_size or len(set(gpus)) != len(gpus) or any(type(g) is not int or g < 0 for g in gpus):
        raise ValueError("gpus must contain world_size distinct physical GPU IDs")
    for key in ("validation_trials", "evaluation_trials", "parents_per_task", "collection_shards",
                "evaluation_shards", "value_members", "value_hidden", "pretrain_epochs", "ranking_epochs"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if settings["candidates"] != 4:
        raise ValueError("The paired collection protocol uses four candidates")
    rounds = settings["selection_iterations"]
    if not rounds or len(set(rounds)) != len(rounds) or any(type(i) is not int or not 1 <= i <= config.max_iterations for i in rounds):
        raise ValueError("selection_iterations must identify existing PPO rounds")
    if min(rounds) < config.max_iterations - config.checkpoint_keep + 1:
        raise ValueError("checkpoint_keep must retain every requested selection iteration")
    if config.max_episode_steps != 520 or config.action_steps != 10 or not config.fresh_reset:
        raise ValueError("The final collection protocol requires 520 steps, action_steps=10 and fresh_reset=true")
    if config.likelihood_mode != "flow_sde" or config.training_backend != "ddp":
        raise ValueError("The final training protocol uses DDP and Flow-SDE")
    return settings, config


def evaluation_manifest(config, states, initial_ids, trials, seed, prefix="", task_seed_stride=10000):
    if not initial_ids or any(not 0 <= i < len(states) for i in initial_ids):
        raise ValueError("Invalid initial-state pool")
    task = config.task_id
    entries = []
    for trial in range(trials):
        initial = initial_ids[trial % len(initial_ids)]
        entries.append({"id": f"{prefix}{task}-{trial}", "task_id": task, "trial": trial,
                        "init_id": initial, "seed": seed + task * task_seed_stride + trial,
                        "state_sha256": hashlib.sha256(np.asarray(states[initial]).tobytes()).hexdigest()})
    return {"suite": config.suite, "seed": seed, "trials_per_task": trials,
            "protocol": {key: getattr(config, key) for key in PROTOCOL_FIELDS}, "episodes": entries}


def collection_manifest(config, settings, states, selected):
    heldout = min(50, len(states) // 2)
    test = list(range(heldout))
    pool = list(range(heldout, len(states)))
    validation = sorted(settings["value_validation_init_ids"])
    if not validation or len(set(validation)) != len(validation) or not set(validation) < set(pool):
        raise ValueError("value_validation_init_ids must be a nonempty proper subset of the training state pool")
    task = config.task_id
    entries = []
    for index in range(settings["parents_per_task"]):
        initial = pool[index % len(pool)]
        entries.append({"id": f"task{task}-parent{index:06d}", "task_id": task, "parent_index": index,
                        "init_id": initial, "seed": settings["collection_seed"] + task * 100000 + index,
                        "state_sha256": hashlib.sha256(np.asarray(states[initial]).tobytes()).hexdigest(),
                        "split": "validation" if initial in validation else "train"})
    if {entry["split"] for entry in entries} != {"train", "validation"}:
        raise ValueError("The collection budget must cover both training and validation states")
    return {"task_id": task, "model_seed": settings["collection_model_seed"],
            "checkpoint_iteration": selected["iteration"], "checkpoint_sha256": selected["sha256"],
            "train_init_ids": [i for i in pool if i not in validation],
            "validation_init_ids": validation, "excluded_test_init_ids": test,
            "action_bounds_sha256": digest(Path(config.model) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"),
            "episodes": entries}


def completed_evaluation(directory, manifest_path):
    directory = Path(directory)
    protocol = read(manifest_path)
    expected = {row["id"]: row for row in protocol["episodes"]}
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
    summary = read(directory / "summary.json")
    if (read(directory / "status.json")["status"] != "complete"
            or len(expected) != len(protocol["episodes"])
            or len(rows) != len(expected) or {row["id"] for row in rows} != set(expected)
            or summary["episodes"] != len(rows)
            or summary["manifest_sha256"] != digest(manifest_path)
            or summary["successes"] != sum(bool(row["success"]) for row in rows)):
        raise ValueError(f"Incomplete evaluation: {directory}")
    for row in rows:
        if any(row.get(key) != value for key, value in expected[row["id"]].items()):
            raise ValueError(f"Evaluation differs from its manifest: {directory}")
    return rows, summary
